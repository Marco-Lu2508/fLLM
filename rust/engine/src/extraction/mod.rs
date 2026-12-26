//! GLiNER2 span-architecture extraction (entities, typed structures, relations, classifications).
//! CPU only for now; the encoder keeps a `set_device` hook like `BertEncoder` so a
//! device path can follow without changing the API.
pub mod deberta;
pub mod heads;
pub mod pipeline;
mod queue;
pub mod schema;
pub mod server;
pub mod types;

#[cfg(test)]
mod tests;

pub use server::{is_extraction_dir, reference_kind, resolve_extraction_dir, Kind};

use serde_json::Value;
use std::path::Path;

/// Loads a span GLiNER2 checkpoint (local directory or Hub repo id) directly from safetensors.
pub fn load(reference: &str, threads: usize, revision: Option<&str>, offline: bool) -> Result<types::ExtractionModel, String> {
    let dir = resolve_extraction_dir(reference, revision, offline)?;
    types::ExtractionModel::load_dir(&dir, threads)
}

/// Whether `path` looks like a GLiNER2 span checkpoint directory (config + safetensors present).
pub fn looks_like_extraction(path: &Path) -> bool {
    is_extraction_dir(path)
}

/// Reads the top-level `config.json` of a checkpoint directory (for detection before loading).
pub fn dir_config(path: &Path) -> Result<Value, String> {
    let raw = std::fs::read_to_string(path.join("config.json"))
        .map_err(|e| format!("read {}: {e}", path.join("config.json").display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid config.json in {}: {e}", path.display()))
}
