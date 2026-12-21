//! Contract shared by the Ebbi core and every module.
//!
//! A module is a separate small service. The core talks to it over HTTP:
//!   GET  {base}/manifest -> Manifest
//!   POST {base}/call     <- CallRequest, -> CallResponse
//! Built-in core tools use the same `ToolSpec`, so the model sees one flat tool list and a module can be
//! updated or replaced without touching the core.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One tool as shown to the model. `parameters` is a JSON Schema object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolSpec {
    pub fn new(name: &str, description: &str, parameters: Value) -> Self {
        Self { name: name.into(), description: description.into(), parameters }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub version: String,
    pub tools: Vec<ToolSpec>,
}

/// Where the call comes from: lets a module keep per-topic state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CallContext {
    pub chat_id: i64,
    pub thread_id: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallRequest {
    pub tool: String,
    pub args: Value,
    #[serde(default)]
    pub context: CallContext,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallResponse {
    pub ok: bool,
    /// Text returned to the model (result or error description).
    pub output: String,
}
