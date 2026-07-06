//! The annotation task: what to classify, into which labels, onto which
//! attribute. Declarative data, like transform recipes and CSV mappings.

use serde::{Deserialize, Serialize};

/// A text-classification task over one event type's attribute.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Task {
    pub name: String,
    pub target: Target,
    /// The closed label set the model must choose from.
    pub labels: Vec<String>,
    /// Domain instruction prepended to every batch.
    pub instruction: String,
    /// Attribute written onto classified events; `<writeAttr>By` carries the
    /// provenance (`llm:<model>`).
    pub write_attr: String,
}

/// Which events to classify and which attribute holds the text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Target {
    pub event_type: String,
    pub attr: String,
}
