//! LLM-assisted annotation for OCEL 2.0 logs.
//!
//! Annotation writes attributes; it never adds, drops, or rewrites events —
//! interpretation gets its own layer with its own provenance labels, and the
//! deterministic recipe layer (ocel-transform) acts on the attributes.

pub mod aliases;
pub mod annotate;
pub mod client;
pub mod task;

pub use annotate::{annotate, AnnotateError, AnnotateReport};
pub use client::{ChatClient, HttpPost, LlmConfig};
pub use task::Task;
