//! The annotation task: what to classify, into which labels, onto which
//! attribute. Declarative data, like transform recipes and CSV mappings.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A text-classification task over one event type's attribute.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Task {
    pub name: String,
    pub target: Target,
    /// The closed label set the model must choose from.
    pub labels: Vec<String>,
    /// How texts are classified.
    #[serde(default)]
    pub method: Method,
    /// Chat method: domain instruction prepended to every batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    /// Embedding method: labeled prototype texts. Classification picks the
    /// label of the most similar example — correcting a mistake means adding
    /// the misclassified text as an example of the right label.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub examples: BTreeMap<String, Vec<String>>,
    /// Embedding method: below this cosine similarity the event stays
    /// unlabeled (safe side).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_similarity: Option<f32>,
    /// Attribute written onto classified events; `<writeAttr>By` carries the
    /// provenance (`llm:<model>` / `embedding:<model>`).
    pub write_attr: String,
}

/// The classification backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Method {
    /// Prompted chat completions — flexible, but each batch costs a full
    /// LLM generation; fine for thousands of texts, not for millions.
    #[default]
    Chat,
    /// Nearest labeled example by embedding similarity — one cheap vector
    /// call per batch of texts, built for bulk runs.
    Embedding,
}

/// Which events to classify and which attribute holds the text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Target {
    pub event_type: String,
    pub attr: String,
}
