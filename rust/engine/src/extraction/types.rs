//! Checkpoint loading (safetensors directory) and shared value types for GLiNER2 span models.
//!
//! Tensor names and shapes follow the public checkpoints
//! (`fastino/gliner2-base-v1`, `fastino/GLiNER2.5-Decide`): both are span
//! architecture models on a DeBERTa-v2 encoder. The base checkpoint uses the
//! `count_lstm_v2` counting layer; Decide uses plain `count_lstm`. Both are
//! supported. Boundary-architecture checkpoints are rejected by name.
use super::deberta::DebertaEncoder;
use super::heads::{f32_tensor, linear_from, packed_linear, CountHead, SpanHeads};
use crate::compute::Linear;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const MAX_COUNT: usize = 20;

#[derive(Clone, Debug, PartialEq)]
pub struct SpanHit {
    pub text: String,
    pub confidence: f32,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug)]
pub struct TaskOutcome {
    pub name: String,
    pub task_type: String,
    /// Entities: keys are entity names. Structures: keys are field names.
    /// Relations: name is the relation name (task holds the display name).
    /// Classifications: empty (see `classification`).
    pub spans: HashMap<String, Vec<SpanHit>>,
    pub classification: Option<ClassOutcome>,
    /// Relation instances in prediction order (head, tail) field-data pairs.
    pub relations: Vec<Vec<Option<SpanHit>>>,
    /// Structure instances (field name -> hits) in prediction order.
    pub structures: Vec<HashMap<String, Vec<SpanHit>>>,
    /// Choice-field values per structure instance: field -> chosen text.
    pub choices: Vec<HashMap<String, Option<(String, f32)>>>,
}

#[derive(Clone, Debug)]
pub struct ClassOutcome {
    pub labels: Vec<String>,
    pub probs: Vec<f32>,
    pub multi_label: bool,
    pub threshold: f32,
    pub top_k: Option<usize>,
}

pub struct ExtractionModel {
    pub encoder: DebertaEncoder,
    pub span_heads: SpanHeads,
    pub classifier: Linear,
    pub classifier2: Linear,
    pub count_pred0: Linear,
    pub count_pred2: Linear,
    pub count_head: CountHead,
    pub max_width: usize,
    pub counting_layer: String,
    pub token_pooling: String,
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub pool: std::sync::Arc<rayon::ThreadPool>,
    /// Special token ids resolved from tokenizer.json added_tokens.
    pub special: HashMap<String, u32>,
    pub tokenizer: tokenizers::Tokenizer,
    pub architecture: String,
}

pub fn read_json(path: &Path) -> Result<Value, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid {}: {e}", path.display()))
}

pub fn is_span_config(cfg: &Value) -> bool {
    let arch = cfg.get("architecture").and_then(Value::as_str).unwrap_or("span");
    matches!(cfg.get("model_type").and_then(Value::as_str), Some("extractor" | "gliner2")) && arch == "span"
}

impl ExtractionModel {
    pub fn load_dir(dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg = read_json(&dir.join("config.json"))?;
        if !is_span_config(&cfg) {
            let arch = cfg.get("architecture").and_then(Value::as_str).unwrap_or("span");
            let mt = cfg.get("model_type").and_then(Value::as_str).unwrap_or("?");
            return Err(format!(
                "unsupported extraction architecture {arch} (model_type {mt}): only the span architecture is supported"
            ));
        }
        let enc_cfg = if dir.join("encoder_config/config.json").is_file() {
            read_json(&dir.join("encoder_config/config.json"))?
        } else if let Some(c) = cfg.get("encoder_config") {
            c.clone()
        } else {
            return Err("missing encoder_config/config.json and no encoder_config in config.json".into());
        };
        let max_width = cfg.get("span_head").and_then(|s| s.get("max_width")).and_then(Value::as_u64)
            .or_else(|| cfg.get("max_width").and_then(Value::as_u64)).unwrap_or(8) as usize;
        let counting_layer = cfg.get("counting_layer").and_then(Value::as_str).unwrap_or("count_lstm").to_owned();
        let token_pooling = cfg.get("token_pooling").and_then(Value::as_str).unwrap_or("first").to_owned();
        let hidden = enc_cfg.get("hidden_size").and_then(Value::as_u64).ok_or("encoder hidden_size missing")? as usize;
        let _inter = enc_cfg.get("intermediate_size").and_then(Value::as_u64).ok_or("encoder intermediate_size missing")? as usize;

        let tensors = fllm_checkpoint::safetensors::read_checkpoint(dir)
            .map_err(|e| format!("read safetensors in {}: {e}", dir.display()))?;
        let mut store: HashMap<String, fllm_checkpoint::safetensors::Tensor> = HashMap::new();
        for t in tensors {
            if store.contains_key(&t.name) {
                return Err(format!("duplicate tensor {}", t.name));
            }
            store.insert(t.name.clone(), t);
        }

        let encoder = DebertaEncoder::load(&store, &enc_cfg, threads)?;
        let span_heads = SpanHeads::load(&store, hidden)?;

        let classifier = linear_from(&store, "classifier.0", hidden * 2, hidden)?;
        let classifier_out = f32_tensor(&store, "classifier.2.weight", &[1, hidden * 2])?;
        let classifier_bias = f32_tensor(&store, "classifier.2.bias", &[1])?;
        let classifier2 = packed_linear(classifier_out, 1, hidden * 2, Some(classifier_bias))?;

        let count_pred0 = linear_from(&store, "count_pred.0", hidden * 2, hidden)?;
        let count_pred_out = f32_tensor(&store, "count_pred.2.weight", &[MAX_COUNT, hidden * 2])?;
        let count_pred_bias = f32_tensor(&store, "count_pred.2.bias", &[MAX_COUNT])?;
        let count_pred2 = packed_linear(count_pred_out, MAX_COUNT, hidden * 2, Some(count_pred_bias))?;

        let count_head = CountHead::load(&store, &counting_layer, hidden)?;

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("load {}: {e}", tok_path.display()))?;
        let vocab = tokenizer.get_vocab_size(true);
        let head = enc_cfg.get("vocab_size").and_then(Value::as_u64).unwrap_or(vocab as u64) as usize;
        let vocab = if head > 0 { head } else { vocab };

        let mut special: HashMap<String, u32> = HashMap::new();
        for name in ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[SEP_STRUCT]", "[SEP_TEXT]", "[P]", "[C]", "[E]", "[R]", "[L]", "[EXAMPLE]", "[OUTPUT]", "[DESCRIPTION]"] {
            if let Some(id) = tokenizer.token_to_id(name) {
                special.insert(name.to_owned(), id);
            }
        }
        for name in ["[PAD]", "[CLS]", "[SEP]", "[SEP_STRUCT]", "[SEP_TEXT]", "[P]", "[C]", "[E]", "[R]", "[L]"] {
            if !special.contains_key(name) {
                return Err(format!("tokenizer is missing special token {name}"));
            }
        }

        let pool = encoder.pool();
        Ok(Self {
            encoder,
            span_heads,
            classifier,
            classifier2,
            count_pred0,
            count_pred2,
            count_head,
            max_width,
            counting_layer,
            token_pooling,
            hidden,
            vocab,
            context: enc_cfg.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(512) as usize,
            pool,
            special,
            tokenizer,
            architecture: "span".to_owned(),
        })
    }
}


