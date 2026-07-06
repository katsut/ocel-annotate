//! Identity-resolution proposals: "these object ids probably name the same
//! entity".
//!
//! The handoff is three explicit steps, and only the last one touches the
//! log: (1) `propose` surfaces candidate groups with evidence and
//! `approved: false`, (2) a human reviews the file — flips `approved`,
//! adjusts the canonical id, deletes bad groups, (3) `to_recipe` turns the
//! approved rows into an [ocel-transform] `mapObjectIds` recipe. Proposals
//! are suggestions as data; nothing merges without a human's yes.
//!
//! [ocel-transform]: https://github.com/katsut/ocel-transform

use std::collections::{BTreeMap, HashMap, HashSet};

use ocel::Ocel;
use serde::{Deserialize, Serialize};

use crate::client::{ChatClient, ClientError, HttpPost};

/// A reviewable proposal file for one object type.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AliasProposals {
    pub object_type: String,
    pub proposals: Vec<Proposal>,
}

/// One candidate group. `canonical` is pre-filled with the busiest id;
/// the reviewer may pick another member or delete the group.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Proposal {
    /// Only approved groups make it into the recipe.
    pub approved: bool,
    /// The id the others are rewritten to.
    pub canonical: String,
    /// All ids in the group, canonical included.
    pub ids: Vec<String>,
    /// Why the proposer thinks these belong together.
    pub evidence: Vec<String>,
}

/// Ids whose Jaro-Winkler similarity reaches this are proposed as pairs.
pub const DEFAULT_SIMILARITY: f64 = 0.92;

/// Ids whose embedding cosine similarity reaches this are proposed as pairs.
pub const DEFAULT_MIN_COSINE: f32 = 0.9;

/// Lowercased alphanumeric tokens, sorted — `renovate[bot]` and
/// `bot:renovate` share the key `bot renovate`.
fn token_key(id: &str) -> String {
    let mut tokens: Vec<String> = id
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect();
    tokens.sort_unstable();
    tokens.dedup();
    tokens.join(" ")
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn new(len: usize) -> Self {
        Self((0..len).collect())
    }

    fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.0[root] != root {
            root = self.0[root];
        }
        let mut cursor = x;
        while self.0[cursor] != root {
            let next = self.0[cursor];
            self.0[cursor] = root;
            cursor = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Ids of the type (sorted for determinism) and how many events touch each.
fn collect_ids(log: &Ocel, object_type: &str) -> (Vec<String>, HashMap<String, usize>) {
    let mut ids: Vec<String> = log
        .objects
        .iter()
        .filter(|object| object.object_type == object_type)
        .map(|object| object.id.clone())
        .collect();
    ids.sort_unstable();
    ids.dedup();

    let member: HashSet<&str> = ids.iter().map(String::as_str).collect();
    let mut event_counts: HashMap<String, usize> = HashMap::new();
    for event in &log.events {
        for relation in &event.relationships {
            if member.contains(relation.object_id.as_str()) {
                *event_counts.entry(relation.object_id.clone()).or_insert(0) += 1;
            }
        }
    }
    (ids, event_counts)
}

/// String-derived candidate pairs: shared token key, or Jaro-Winkler above
/// the threshold.
fn string_pairs(ids: &[String], similarity: f64) -> Vec<(usize, usize, String)> {
    let mut pairs: Vec<(usize, usize, String)> = Vec::new();

    let mut by_key: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (index, id) in ids.iter().enumerate() {
        let key = token_key(id);
        if !key.is_empty() {
            by_key.entry(key).or_default().push(index);
        }
    }
    for (key, members) in &by_key {
        for window in members.windows(2) {
            pairs.push((
                window[0],
                window[1],
                format!(
                    "same tokens \"{key}\": {} ~ {}",
                    ids[window[0]], ids[window[1]]
                ),
            ));
        }
    }

    for a in 0..ids.len() {
        for b in (a + 1)..ids.len() {
            let score = strsim::jaro_winkler(&ids[a].to_lowercase(), &ids[b].to_lowercase());
            if score >= similarity {
                pairs.push((
                    a,
                    b,
                    format!("name similarity {score:.2}: {} ~ {}", ids[a], ids[b]),
                ));
            }
        }
    }
    pairs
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

fn assemble(
    object_type: &str,
    ids: &[String],
    event_counts: &HashMap<String, usize>,
    pairs: Vec<(usize, usize, String)>,
) -> AliasProposals {
    let mut groups = UnionFind::new(ids.len());
    for (a, b, _) in &pairs {
        groups.union(*a, *b);
    }

    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for index in 0..ids.len() {
        members.entry(groups.find(index)).or_default().push(index);
    }
    let mut evidence_of: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (a, _, evidence) in pairs {
        evidence_of
            .entry(groups.find(a))
            .or_default()
            .push(evidence);
    }

    let mut proposals: Vec<Proposal> = members
        .into_values()
        .filter(|group| group.len() >= 2)
        .map(|group| {
            let root = group[0];
            let canonical = group
                .iter()
                .map(|&index| &ids[index])
                .max_by_key(|id| (event_counts.get(id.as_str()).copied().unwrap_or(0), *id))
                .expect("non-empty group")
                .clone();
            let mut evidence = evidence_of.remove(&root).unwrap_or_default();
            evidence.sort_unstable();
            evidence.dedup();
            Proposal {
                approved: false,
                canonical,
                ids: group.iter().map(|&index| ids[index].clone()).collect(),
                evidence,
            }
        })
        .collect();
    proposals.sort_by(|a, b| a.canonical.cmp(&b.canonical));

    AliasProposals {
        object_type: object_type.to_owned(),
        proposals,
    }
}

/// Propose alias groups from string evidence alone (local, deterministic).
#[must_use]
pub fn propose(log: &Ocel, object_type: &str, similarity: f64) -> AliasProposals {
    let (ids, event_counts) = collect_ids(log, object_type);
    let pairs = string_pairs(&ids, similarity);
    assemble(object_type, &ids, &event_counts, pairs)
}

/// Propose alias groups from string evidence plus embedding similarity of
/// the raw ids (one `/embeddings` call for the whole type).
pub fn propose_with_embeddings<H: HttpPost>(
    log: &Ocel,
    object_type: &str,
    similarity: f64,
    client: &ChatClient<H>,
    min_cosine: f32,
) -> Result<AliasProposals, ClientError> {
    let (ids, event_counts) = collect_ids(log, object_type);
    let mut pairs = string_pairs(&ids, similarity);

    let texts: Vec<&str> = ids.iter().map(String::as_str).collect();
    let vectors = client.embed(&texts)?;
    for a in 0..ids.len() {
        for b in (a + 1)..ids.len() {
            let score = cosine(&vectors[a], &vectors[b]);
            if score >= min_cosine {
                pairs.push((
                    a,
                    b,
                    format!("embedding similarity {score:.2}: {} ~ {}", ids[a], ids[b]),
                ));
            }
        }
    }
    Ok(assemble(object_type, &ids, &event_counts, pairs))
}

/// Approved proposals → a ready-to-run ocel-transform recipe with one
/// `mapObjectIds` step. Unapproved groups are skipped, canonicals map to
/// themselves implicitly (identity), so the table holds aliases only.
#[must_use]
pub fn to_recipe(proposals: &AliasProposals, name: &str) -> serde_json::Value {
    let mut aliases: BTreeMap<&str, &str> = BTreeMap::new();
    for proposal in &proposals.proposals {
        if !proposal.approved {
            continue;
        }
        for id in &proposal.ids {
            if id != &proposal.canonical {
                aliases.insert(id, &proposal.canonical);
            }
        }
    }
    serde_json::json!({
        "name": name,
        "steps": [ { "mapObjectIds": { "aliases": aliases } } ],
    })
}
