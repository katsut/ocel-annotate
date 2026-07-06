//! The annotation pass: classify target events in batches, write label
//! attributes with provenance, and report honestly what happened.

use std::collections::{BTreeMap, HashMap};

use ocel::{AttrValue, Ocel, Violation};
use ocel_etl::StagingLog;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::client::{ChatClient, ClientError, HttpPost};
use crate::task::{Method, Task};

#[derive(Debug, thiserror::Error)]
pub enum AnnotateError {
    #[error("task {0:?} has no labels")]
    NoLabels(String),

    #[error("task {0:?} has no stages")]
    NoStages(String),

    #[error("task {0:?} lists the same stage twice")]
    DuplicateStage(String),

    #[error("task {0:?}: the chat stage needs an `instruction`")]
    MissingInstruction(String),

    #[error("task {0:?}: the embedding stage needs non-empty `examples`")]
    MissingExamples(String),

    #[error("task {0:?}: the rules stage needs non-empty `patterns`")]
    MissingPatterns(String),

    #[error("task {task:?}: example label {label:?} is not in `labels`")]
    UnknownExampleLabel { task: String, label: String },

    #[error("task {task:?}: pattern label {label:?} is not in `labels`")]
    UnknownPatternLabel { task: String, label: String },

    #[error("task {task:?}: bad pattern {pattern:?}: {source}")]
    BadPattern {
        task: String,
        pattern: String,
        source: regex::Error,
    },

    #[error(transparent)]
    Client(#[from] ClientError),

    #[error("the annotated log failed validation: {0:?}")]
    Invalid(Vec<Violation>),
}

/// What one annotation run did.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnnotateReport {
    /// Events matching the target (type + attribute present).
    pub targeted: usize,
    /// Events that received a label this run or from the cache.
    pub labeled: usize,
    /// Distinct texts answered from the cache.
    pub cache_hits: usize,
    /// Events left without a label after every stage — the human's queue.
    pub unlabeled: usize,
    /// Events per label.
    pub label_counts: BTreeMap<String, usize>,
    /// Events per deciding stage (`rules` / `embedding:<model>` /
    /// `llm:<model>`), cache answers included under their original stage.
    pub stage_counts: BTreeMap<String, usize>,
}

/// A resolved label and the stage that decided it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub label: String,
    /// Provenance tag: `rules`, `embedding:<model>`, or `llm:<model>`.
    pub by: String,
}

/// Content-addressed label cache: sha256(model, task context, text) → entry.
/// Re-runs and incremental syncs only pay for new texts.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Cache {
    pub labels: BTreeMap<String, CacheEntry>,
}

fn cache_key(model: &str, instruction: &str, text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(model.as_bytes());
    hasher.update([0]);
    hasher.update(instruction.as_bytes());
    hasher.update([0]);
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// The strict batch protocol: numbered texts in, a JSON array of
/// `{"id": n, "label": "..."}` out. Answers outside the label set are
/// dropped (counted as unlabeled), never coerced.
fn batch_prompt(task: &Task, batch: &[(usize, &str)]) -> String {
    use std::fmt::Write;
    let mut prompt = String::new();
    for (index, text) in batch {
        let _ = writeln!(prompt, "--- item {index} ---\n{text}");
    }
    let _ = write!(
        prompt,
        "\nRespond with ONLY a JSON array, one entry per item: \
         [{{\"id\": <item number>, \"label\": \"<one of: {}>\"}}]",
        task.labels.join(", ")
    );
    prompt
}

fn system_prompt(task: &Task) -> String {
    format!(
        "You classify short texts. {} Allowed labels: {}. \
         Answer with JSON only — no prose.",
        task.instruction.as_deref().unwrap_or(""),
        task.labels.join(", ")
    )
}

/// Pull the first JSON array out of a possibly chatty response.
fn extract_array(raw: &str) -> Option<&str> {
    let start = raw.find('[')?;
    let end = raw.rfind(']')?;
    (end > start).then(|| &raw[start..=end])
}

#[derive(Deserialize)]
struct Answer {
    id: usize,
    label: String,
}

fn parse_answers(raw: &str, labels: &[String]) -> Vec<(usize, String)> {
    let Some(array) = extract_array(raw) else {
        return Vec::new();
    };
    let Ok(answers) = serde_json::from_str::<Vec<Answer>>(array) else {
        return Vec::new();
    };
    answers
        .into_iter()
        .filter(|a| labels.contains(&a.label))
        .map(|a| (a.id, a.label))
        .collect()
}

/// The cache context: everything besides the text that determines a label.
/// Changing any stage, pattern, instruction, or example invalidates old
/// entries.
fn task_context(task: &Task) -> String {
    let stages: Vec<String> = task
        .stages
        .iter()
        .map(|stage| match stage {
            Method::Rules => format!(
                "rules\u{0}{}",
                serde_json::to_string(&task.patterns).unwrap_or_default()
            ),
            Method::Chat => format!("chat\u{0}{}", task.instruction.as_deref().unwrap_or("")),
            Method::Embedding => format!(
                "embedding\u{0}{}\u{0}{}",
                serde_json::to_string(&task.examples).unwrap_or_default(),
                task.min_similarity.unwrap_or(DEFAULT_MIN_SIMILARITY)
            ),
        })
        .collect();
    stages.join("\u{1}")
}

/// Below this cosine similarity to the nearest example, a text stays
/// unlabeled.
pub const DEFAULT_MIN_SIMILARITY: f32 = 0.7;

fn validate(task: &Task) -> Result<(), AnnotateError> {
    if task.labels.is_empty() {
        return Err(AnnotateError::NoLabels(task.name.clone()));
    }
    if task.stages.is_empty() {
        return Err(AnnotateError::NoStages(task.name.clone()));
    }
    let mut seen: Vec<Method> = Vec::new();
    for &stage in &task.stages {
        if seen.contains(&stage) {
            return Err(AnnotateError::DuplicateStage(task.name.clone()));
        }
        seen.push(stage);
        match stage {
            Method::Chat => {
                if task.instruction.is_none() {
                    return Err(AnnotateError::MissingInstruction(task.name.clone()));
                }
            }
            Method::Embedding => {
                if task.examples.values().all(Vec::is_empty) {
                    return Err(AnnotateError::MissingExamples(task.name.clone()));
                }
                for label in task.examples.keys() {
                    if !task.labels.contains(label) {
                        return Err(AnnotateError::UnknownExampleLabel {
                            task: task.name.clone(),
                            label: label.clone(),
                        });
                    }
                }
            }
            Method::Rules => {
                if task.patterns.values().all(Vec::is_empty) {
                    return Err(AnnotateError::MissingPatterns(task.name.clone()));
                }
                for (label, patterns) in &task.patterns {
                    if !task.labels.contains(label) {
                        return Err(AnnotateError::UnknownPatternLabel {
                            task: task.name.clone(),
                            label: label.clone(),
                        });
                    }
                    for pattern in patterns {
                        regex::Regex::new(pattern).map_err(|source| AnnotateError::BadPattern {
                            task: task.name.clone(),
                            pattern: pattern.clone(),
                            source,
                        })?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Rules stage: a text matching patterns of exactly one label gets it;
/// matching several different labels is ambiguous and falls through.
fn resolve_rules(
    task: &Task,
    texts: &[String],
    pending: &[usize],
    labels: &mut [Option<CacheEntry>],
) {
    let compiled: Vec<(&str, regex::Regex)> = task
        .patterns
        .iter()
        .flat_map(|(label, patterns)| {
            patterns.iter().map(move |pattern| {
                let regex = regex::Regex::new(pattern).expect("validated");
                (label.as_str(), regex)
            })
        })
        .collect();
    for &index in pending {
        let mut matched: Option<&str> = None;
        let mut ambiguous = false;
        for (label, regex) in &compiled {
            if regex.is_match(&texts[index]) {
                if matched.is_some_and(|m| m != *label) {
                    ambiguous = true;
                    break;
                }
                matched = Some(label);
            }
        }
        if let (Some(label), false) = (matched, ambiguous) {
            labels[index] = Some(CacheEntry {
                label: label.to_owned(),
                by: "rules".to_owned(),
            });
        }
    }
}

/// Chat backend: prompted batches, one retry, off-label answers dropped.
fn resolve_chat<H: HttpPost>(
    task: &Task,
    client: &ChatClient<H>,
    texts: &[String],
    pending: &[usize],
    labels: &mut [Option<CacheEntry>],
    batch_size: usize,
    progress: &mut impl FnMut(usize, usize),
) -> Result<(), AnnotateError> {
    let system = system_prompt(task);
    let by = format!("llm:{}", client.model());
    let total_batches = pending.len().div_ceil(batch_size.max(1));
    for (batch_number, chunk) in pending.chunks(batch_size.max(1)).enumerate() {
        let batch: Vec<(usize, &str)> = chunk.iter().map(|&i| (i, texts[i].as_str())).collect();
        let ask = || -> Result<Vec<(usize, String)>, ClientError> {
            let raw = client.complete(&system, &batch_prompt(task, &batch))?;
            Ok(parse_answers(&raw, &task.labels))
        };
        // one retry on an unparseable/empty answer, then move on unlabeled
        let mut answers = ask()?;
        if answers.is_empty() {
            answers = ask()?;
        }
        for (index, label) in answers {
            if index < labels.len() && labels[index].is_none() {
                labels[index] = Some(CacheEntry {
                    label,
                    by: by.clone(),
                });
            }
        }
        progress(batch_number + 1, total_batches);
    }
    Ok(())
}

/// Embedding backend: nearest labeled example, threshold below → unlabeled.
/// One vector call per batch — built for bulk runs.
fn resolve_embedding<H: HttpPost>(
    task: &Task,
    client: &ChatClient<H>,
    texts: &[String],
    pending: &[usize],
    labels: &mut [Option<CacheEntry>],
    batch_size: usize,
    progress: &mut impl FnMut(usize, usize),
) -> Result<(), AnnotateError> {
    if pending.is_empty() {
        return Ok(());
    }
    let mut example_labels: Vec<&str> = Vec::new();
    let mut example_texts: Vec<&str> = Vec::new();
    for (label, examples) in &task.examples {
        for example in examples {
            example_labels.push(label);
            example_texts.push(example);
        }
    }
    let prototypes = client.embed(&example_texts)?;
    let threshold = task.min_similarity.unwrap_or(DEFAULT_MIN_SIMILARITY);
    let by = format!("embedding:{}", client.model());

    let total_batches = pending.len().div_ceil(batch_size.max(1));
    for (batch_number, chunk) in pending.chunks(batch_size.max(1)).enumerate() {
        let batch: Vec<&str> = chunk.iter().map(|&i| texts[i].as_str()).collect();
        let vectors = client.embed(&batch)?;
        for (&index, vector) in chunk.iter().zip(&vectors) {
            let best = prototypes
                .iter()
                .enumerate()
                .map(|(p, proto)| (cosine(vector, proto), p))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((similarity, p)) = best {
                if similarity >= threshold {
                    labels[index] = Some(CacheEntry {
                        label: example_labels[p].to_owned(),
                        by: by.clone(),
                    });
                }
            }
        }
        progress(batch_number + 1, total_batches);
    }
    Ok(())
}

/// Distinct texts across the target events, with an index for re-lookup and
/// the count of targeted events.
fn collect_texts(task: &Task, log: &Ocel) -> (Vec<String>, HashMap<String, usize>, usize) {
    let mut texts: Vec<String> = Vec::new();
    let mut text_index: HashMap<String, usize> = HashMap::new();
    let mut targeted = 0usize;
    for event in &log.events {
        if event.event_type != task.target.event_type {
            continue;
        }
        let Some(attr) = event.attributes.iter().find(|a| a.name == task.target.attr) else {
            continue;
        };
        targeted += 1;
        let text = attr.value.to_text();
        if !text_index.contains_key(&text) {
            text_index.insert(text.clone(), texts.len());
            texts.push(text);
        }
    }
    (texts, text_index, targeted)
}

/// Classify every distinct target text (cache first, then each cascade stage
/// on whatever the previous stages left) and write `writeAttr` /
/// `writeAttrBy` onto the matching events. `progress` is called after each
/// batch with (done, total) batches of the current stage.
pub fn annotate<H: HttpPost>(
    task: &Task,
    client: &ChatClient<H>,
    cache: &mut Cache,
    log: Ocel,
    batch_size: usize,
    mut progress: impl FnMut(usize, usize),
) -> Result<(Ocel, AnnotateReport), AnnotateError> {
    validate(task)?;
    let (texts, text_index, targeted) = collect_texts(task, &log);

    // resolve labels: cache first, then the cascade
    let context = task_context(task);
    let mut labels: Vec<Option<CacheEntry>> = vec![None; texts.len()];
    let mut cache_hits = 0usize;
    for (index, text) in texts.iter().enumerate() {
        let key = cache_key(client.model(), &context, text);
        if let Some(entry) = cache.labels.get(&key) {
            labels[index] = Some(entry.clone());
            cache_hits += 1;
        }
    }

    for stage in &task.stages {
        let pending: Vec<usize> = (0..texts.len()).filter(|&i| labels[i].is_none()).collect();
        if pending.is_empty() {
            break;
        }
        match stage {
            Method::Rules => resolve_rules(task, &texts, &pending, &mut labels),
            Method::Chat => resolve_chat(
                task,
                client,
                &texts,
                &pending,
                &mut labels,
                batch_size,
                &mut progress,
            )?,
            Method::Embedding => resolve_embedding(
                task,
                client,
                &texts,
                &pending,
                &mut labels,
                batch_size,
                &mut progress,
            )?,
        }
    }
    for (index, entry) in labels.iter().enumerate() {
        if let Some(entry) = entry {
            let key = cache_key(client.model(), &context, &texts[index]);
            cache.labels.entry(key).or_insert_with(|| entry.clone());
        }
    }

    // write attributes through the staging gate
    let mut labeled = 0usize;
    let mut unlabeled = 0usize;
    let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut staging = StagingLog::from_ocel(log);
    staging.map_events(|event| {
        if event.event_type != task.target.event_type {
            return;
        }
        let Some((_, value)) = event
            .attributes
            .iter()
            .find(|(n, _)| *n == task.target.attr)
        else {
            return;
        };
        let text = value.to_text();
        match text_index.get(&text).and_then(|&i| labels[i].clone()) {
            Some(entry) => {
                labeled += 1;
                *label_counts.entry(entry.label.clone()).or_insert(0) += 1;
                *stage_counts.entry(entry.by.clone()).or_insert(0) += 1;
                event
                    .attributes
                    .push((task.write_attr.clone(), AttrValue::String(entry.label)));
                event.attributes.push((
                    format!("{}By", task.write_attr),
                    AttrValue::String(entry.by),
                ));
            }
            None => unlabeled += 1,
        }
    });
    let log = staging.into_ocel().map_err(AnnotateError::Invalid)?;

    Ok((
        log,
        AnnotateReport {
            targeted,
            labeled,
            cache_hits,
            unlabeled,
            label_counts,
            stage_counts,
        },
    ))
}
