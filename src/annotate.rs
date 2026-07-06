//! The annotation pass: classify target events in batches, write label
//! attributes with provenance, and report honestly what happened.

use std::collections::{BTreeMap, HashMap};

use ocel::{AttrValue, Ocel, Violation};
use ocel_etl::StagingLog;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::client::{ChatClient, ClientError, HttpPost};
use crate::task::Task;

#[derive(Debug, thiserror::Error)]
pub enum AnnotateError {
    #[error("task {0:?} has no labels")]
    NoLabels(String),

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
    /// Events left without a label (parse failures, off-label answers).
    pub unlabeled: usize,
    /// Events per label.
    pub label_counts: BTreeMap<String, usize>,
}

/// Content-addressed label cache: sha256(model, instruction, text) → label.
/// Re-runs and incremental syncs only pay for new texts.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Cache {
    pub labels: BTreeMap<String, String>,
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
        task.instruction,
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

/// Classify every distinct target text (cache first, then batched LLM calls)
/// and write `writeAttr` / `writeAttrBy` onto the matching events.
/// `progress` is called after each batch with (done, total) batches.
pub fn annotate<H: HttpPost>(
    task: &Task,
    client: &ChatClient<H>,
    cache: &mut Cache,
    log: Ocel,
    batch_size: usize,
    mut progress: impl FnMut(usize, usize),
) -> Result<(Ocel, AnnotateReport), AnnotateError> {
    if task.labels.is_empty() {
        return Err(AnnotateError::NoLabels(task.name.clone()));
    }

    // distinct texts across the target events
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

    // resolve labels: cache first, then the endpoint in batches
    let mut labels: Vec<Option<String>> = vec![None; texts.len()];
    let mut cache_hits = 0usize;
    let mut pending: Vec<usize> = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        let key = cache_key(client.model(), &task.instruction, text);
        if let Some(label) = cache.labels.get(&key) {
            labels[index] = Some(label.clone());
            cache_hits += 1;
        } else {
            pending.push(index);
        }
    }

    let system = system_prompt(task);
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
                let key = cache_key(client.model(), &task.instruction, &texts[index]);
                cache.labels.insert(key, label.clone());
                labels[index] = Some(label);
            }
        }
        progress(batch_number + 1, total_batches);
    }

    // write attributes through the staging gate
    let provenance = format!("llm:{}", client.model());
    let mut labeled = 0usize;
    let mut unlabeled = 0usize;
    let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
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
            Some(label) => {
                labeled += 1;
                *label_counts.entry(label.clone()).or_insert(0) += 1;
                event
                    .attributes
                    .push((task.write_attr.clone(), AttrValue::String(label)));
                event.attributes.push((
                    format!("{}By", task.write_attr),
                    AttrValue::String(provenance.clone()),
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
        },
    ))
}
