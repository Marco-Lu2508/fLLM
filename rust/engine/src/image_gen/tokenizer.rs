//! Hugging Face `tokenizer.json` + Jinja2 chat template renderer for image pipelines.

use std::path::Path;

use serde_json::{json, Value};
use tokenizers::Tokenizer;

use super::loader::read_json;

/// Encoded prompt tokens and boolean validity mask.
#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<bool>,
    pub rendered_text: String,
}

/// Pure-Rust tokenizer loaded from a diffusers `tokenizer/` subdirectory.
pub struct DiffusersTokenizer {
    tokenizer: Tokenizer,
    chat_template: Option<String>,
    pad_token_id: u32,
}

impl DiffusersTokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let tok_path = dir.join("tokenizer.json");
        if !tok_path.is_file() {
            return Err(format!("missing tokenizer file '{}'", tok_path.display()));
        }
        let tokenizer =
            Tokenizer::from_file(&tok_path).map_err(|e| format!("load {}: {e}", tok_path.display()))?;
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg = if cfg_path.is_file() {
            Some(read_json(&cfg_path)?)
        } else {
            None
        };
        let chat_template = cfg
            .as_ref()
            .and_then(|c| c.get("chat_template"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let pad_token_id = cfg
            .as_ref()
            .and_then(|c| c.get("pad_token"))
            .and_then(|p| p.as_str().or_else(|| p.get("content").and_then(Value::as_str)))
            .and_then(|tok| tokenizer.token_to_id(tok))
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(0);
        Ok(Self {
            tokenizer,
            chat_template,
            pad_token_id,
        })
    }

    /// Renders a single user message with the tokenizer's Jinja2 `chat_template`
    /// (`add_generation_prompt=true`, `enable_thinking=true` matching `ZImagePipeline._encode_prompt`).
    pub fn apply_chat_template(&self, prompt: &str, enable_thinking: bool) -> Result<String, String> {
        let Some(tpl) = self.chat_template.as_deref() else {
            return Ok(prompt.to_owned());
        };
        let mut env = crate::chat_template::environment();
        env.set_fuel(Some(500_000));
        env.render_str(
            tpl,
            json!({
                "messages": [{"role": "user", "content": prompt}],
                "add_generation_prompt": true,
                "enable_thinking": enable_thinking,
            }),
        )
        .map_err(|e| format!("render tokenizer chat_template: {e}"))
    }

    /// Encodes `prompt` with chat template, right-pads to `max_sequence_length`, and returns `(ids, mask)`.
    pub fn encode_prompt(
        &self,
        prompt: &str,
        max_sequence_length: usize,
        enable_thinking: bool,
    ) -> Result<EncodedPrompt, String> {
        let rendered_text = self.apply_chat_template(prompt, enable_thinking)?;
        let encoding = self
            .tokenizer
            .encode(rendered_text.as_str(), true)
            .map_err(|e| format!("tokenize prompt: {e}"))?;
        let mut ids: Vec<u32> = encoding.get_ids().to_vec();
        if ids.len() > max_sequence_length {
            ids.truncate(max_sequence_length);
        }
        let valid_len = ids.len();
        let mut mask = vec![true; valid_len];
        if valid_len < max_sequence_length {
            ids.resize(max_sequence_length, self.pad_token_id);
            mask.resize(max_sequence_length, false);
        }
        Ok(EncodedPrompt {
            input_ids: ids,
            attention_mask: mask,
            rendered_text,
        })
    }
}
