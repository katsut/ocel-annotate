//! OpenAI-compatible chat client behind a testable transport.
//!
//! The default endpoint is local (Ollama at `http://localhost:11434/v1`), so
//! event text does not leave the machine unless the user points
//! `OCEL_LLM_BASE_URL` somewhere else — the CLI prints the target either way.

use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ClientError {
    #[error("OCEL_LLM_MODEL is not set (e.g. gemma3:12b)")]
    ModelUnset,

    #[error("http transport error: {0}")]
    Transport(String),

    #[error("LLM endpoint returned status {status}: {body}")]
    Status { status: u16, body: String },

    #[error("cannot parse LLM response: {0}")]
    Parse(String),
}

/// Endpoint configuration, from the environment (connector contract).
#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
}

pub const DEFAULT_BASE_URL: &str = "http://localhost:11434/v1";

impl LlmConfig {
    pub fn from_env() -> Result<Self, ClientError> {
        let model = std::env::var("OCEL_LLM_MODEL")
            .ok()
            .filter(|m| !m.is_empty())
            .ok_or(ClientError::ModelUnset)?;
        Ok(Self {
            base_url: std::env::var("OCEL_LLM_BASE_URL")
                .ok()
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()),
            model,
            api_key: std::env::var("OCEL_LLM_API_KEY")
                .ok()
                .filter(|k| !k.is_empty()),
        })
    }
}

/// The transport abstraction: POST a JSON body, get (status, body) back.
pub trait HttpPost {
    fn post(&self, url: &str, body: &serde_json::Value) -> Result<(u16, String), ClientError>;
}

/// `reqwest`-based transport (blocking, rustls).
pub struct ReqwestHttp {
    client: reqwest::blocking::Client,
    api_key: Option<String>,
}

impl ReqwestHttp {
    #[must_use]
    pub fn new(api_key: Option<String>) -> Self {
        // local models can take minutes on a large batch
        let timeout = std::time::Duration::from_mins(5);
        Self {
            client: reqwest::blocking::Client::builder()
                .timeout(timeout)
                .build()
                .expect("client builds"),
            api_key,
        }
    }
}

impl HttpPost for ReqwestHttp {
    fn post(&self, url: &str, body: &serde_json::Value) -> Result<(u16, String), ClientError> {
        let mut request = self.client.post(url).json(body);
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let response = request
            .send()
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        let status = response.status().as_u16();
        let text = response
            .text()
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        Ok((status, text))
    }
}

#[derive(Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingRow>,
}

#[derive(Deserialize)]
struct EmbeddingRow {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct Message {
    content: String,
}

/// Minimal chat-completions client over an [`HttpPost`] transport.
pub struct ChatClient<H> {
    http: H,
    base_url: String,
    model: String,
}

impl ChatClient<ReqwestHttp> {
    #[must_use]
    pub fn from_config(config: &LlmConfig) -> Self {
        Self::new(
            ReqwestHttp::new(config.api_key.clone()),
            &config.base_url,
            &config.model,
        )
    }
}

impl<H: HttpPost> ChatClient<H> {
    pub fn new(http: H, base_url: &str, model: &str) -> Self {
        Self {
            http,
            base_url: base_url.trim_end_matches('/').to_owned(),
            model: model.to_owned(),
        }
    }

    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Embed a batch of texts (`/embeddings`, OpenAI-compatible; Ollama
    /// serves embedding models the same way). Returns one vector per input,
    /// in input order.
    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, ClientError> {
        let body = serde_json::json!({
            "model": self.model,
            "input": texts,
        });
        let url = format!("{}/embeddings", self.base_url);
        let (status, text) = self.http.post(&url, &body)?;
        if status != 200 {
            return Err(ClientError::Status { status, body: text });
        }
        let parsed: EmbeddingsResponse =
            serde_json::from_str(&text).map_err(|e| ClientError::Parse(e.to_string()))?;
        if parsed.data.len() != texts.len() {
            return Err(ClientError::Parse(format!(
                "expected {} embeddings, got {}",
                texts.len(),
                parsed.data.len()
            )));
        }
        let mut rows: Vec<EmbeddingRow> = parsed.data;
        rows.sort_by_key(|r| r.index);
        Ok(rows.into_iter().map(|r| r.embedding).collect())
    }

    /// One chat turn at temperature 0; returns the assistant text.
    pub fn complete(&self, system: &str, user: &str) -> Result<String, ClientError> {
        let body = serde_json::json!({
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        });
        let url = format!("{}/chat/completions", self.base_url);
        let (status, text) = self.http.post(&url, &body)?;
        if status != 200 {
            return Err(ClientError::Status { status, body: text });
        }
        let parsed: ChatResponse =
            serde_json::from_str(&text).map_err(|e| ClientError::Parse(e.to_string()))?;
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or_else(|| ClientError::Parse("no choices in response".to_owned()))
    }
}
