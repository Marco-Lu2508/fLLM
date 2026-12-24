//! Hugging Face `tokenizer.json` + Jinja2 chat template renderer for image pipelines.

use std::fs;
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

fn extract_template_from_config(cfg: &Value) -> Option<String> {
    let val = cfg.get("chat_template")?;
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(s.to_owned());
        }
    }
    // Some Hugging Face tokenizer_config.json files store `chat_template` as `[{name, template}, ...]`.
    if let Some(arr) = val.as_array() {
        for name_pref in ["default", ""] {
            for item in arr {
                let tpl = item.get("template").and_then(Value::as_str);
                let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                if (name_pref.is_empty() || name == name_pref) && tpl.is_some_and(|t| !t.trim().is_empty()) {
                    return tpl.map(str::to_owned);
                }
            }
        }
    }
    None
}

/// The fast tokenizer of CLIP out of `vocab.json` and `merges.txt`, as `CLIPTokenizerFast` builds it.
fn clip_from_vocab(dir: &Path) -> Result<Tokenizer, String> {
    let vocab = read_json(&dir.join("vocab.json"))?;
    let path = dir.join("merges.txt");
    let merges = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let merges: Vec<&str> = merges.lines().filter(|l| !l.is_empty() && !l.starts_with("#version")).collect();
    let (start, end) = ("<|startoftext|>", "<|endoftext|>");
    let id = |token: &str| vocab.get(token).and_then(Value::as_u64).ok_or_else(|| format!("{}: no '{token}', not a CLIP vocabulary", dir.display()));
    let (start_id, end_id) = (id(start)?, id(end)?);
    let special = |id: u64, token: &str| json!({"id": id, "content": token, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true});
    let whole = json!({
        "version": "1.0",
        "added_tokens": [special(start_id, start), special(end_id, end)],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "NFC"},
            {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            {"type": "Lowercase"},
        ]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"}, "behavior": "Removed", "invert": true},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
        ]},
        "post_processor": {"type": "RobertaProcessing", "sep": [end, end_id], "cls": [start, start_id], "trim_offsets": false, "add_prefix_space": false},
        "decoder": null,
        "model": {"type": "BPE", "unk_token": end, "continuing_subword_prefix": "", "end_of_word_suffix": "</w>", "fuse_unk": false, "vocab": vocab, "merges": merges},
    });
    Tokenizer::from_bytes(whole.to_string()).map_err(|e| format!("{}: {e}", dir.display()))
}

impl DiffusersTokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_options(dir, false)
    }

    pub fn load_with_options(dir: &Path, require_chat_template: bool) -> Result<Self, String> {
        let tok_path = dir.join("tokenizer.json");
        let fast = tok_path.is_file();
        let tokenizer = if fast {
            Tokenizer::from_file(&tok_path).map_err(|e| format!("load {}: {e}", tok_path.display()))?
        } else if dir.join("merges.txt").is_file() && dir.join("vocab.json").is_file() {
            clip_from_vocab(dir)?
        } else {
            return Err(format!("missing tokenizer file '{}'", tok_path.display()));
        };
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg = if cfg_path.is_file() {
            Some(read_json(&cfg_path)?)
        } else {
            None
        };

        // Read `chat_template` from `tokenizer_config.json` OR `chat_template.jinja`.
        let mut chat_template = cfg.as_ref().and_then(extract_template_from_config);
        if chat_template.is_none() {
            let jinja_path = dir.join("chat_template.jinja");
            if jinja_path.is_file() {
                let raw = fs::read_to_string(&jinja_path)
                    .map_err(|e| format!("read {}: {e}", jinja_path.display()))?;
                if !raw.trim().is_empty() {
                    chat_template = Some(raw);
                }
            }
        }
        if require_chat_template && chat_template.is_none() {
            return Err(format!(
                "tokenizer directory '{}' is missing a chat template (expected 'chat_template' in tokenizer_config.json or chat_template.jinja)",
                dir.display()
            ));
        }

        let pad_token_id = cfg
            .as_ref()
            .and_then(|c| c.get("pad_token"))
            .and_then(|p| p.as_str().or_else(|| p.get("content").and_then(Value::as_str)))
            .and_then(|tok| tokenizer.token_to_id(tok))
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(0);
        let mut loaded = Self {
            tokenizer,
            chat_template,
            pad_token_id,
        };
        if !fast {
            loaded.pad_is_special();
        }
        Ok(loaded)
    }

    /// The same vocabulary with another padding token (the second text encoder of SDXL is padded with `!`, id 0).
    pub fn padded_with(mut self, id: u32) -> Self {
        self.pad_token_id = id;
        self.pad_is_special();
        self
    }

    /// `transformers` finds the padding token of a CLIP tokenizer in the text as well: a `!` in a prompt is the padding token.
    fn pad_is_special(&mut self) {
        if let Some(token) = self.tokenizer.id_to_token(self.pad_token_id) {
            let _ = self.tokenizer.add_special_tokens([tokenizers::AddedToken::from(token, true).normalized(false)]);
        }
    }

    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// Renders a single user message with the tokenizer's Jinja2 `chat_template`
    /// (`add_generation_prompt=true`, `enable_thinking=true` matching `ZImagePipeline._encode_prompt`).
    pub fn apply_chat_template(&self, prompt: &str, enable_thinking: bool) -> Result<String, String> {
        self.apply_chat_template_checked(prompt, enable_thinking, false)
    }

    pub fn apply_chat_template_checked(
        &self,
        prompt: &str,
        enable_thinking: bool,
        required: bool,
    ) -> Result<String, String> {
        let Some(tpl) = self.chat_template.as_deref() else {
            if required {
                return Err(
                    "this image pipeline requires a tokenizer chat_template (tokenizer_config.json or chat_template.jinja), but none was found"
                        .to_owned(),
                );
            }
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

    /// Token ids of a CLIP text encoder: start, prompt, end, padding. A prompt that is too long loses its last words, not the end token
    /// (the encoder takes the picture's summary from there).
    pub fn encode_clip(&self, prompt: &str, max_len: usize) -> Result<Vec<u32>, String> {
        let encoding = self.tokenizer.encode(prompt, true).map_err(|e| format!("tokenize prompt: {e}"))?;
        let mut ids = encoding.get_ids().to_vec();
        if ids.len() > max_len {
            let end = ids[ids.len() - 1];
            ids.truncate(max_len);
            ids[max_len - 1] = end;
        }
        ids.resize(max_len, self.pad_token_id);
        Ok(ids)
    }

    /// Encodes `prompt` with chat template, right-pads to `max_sequence_length`, and returns `(ids, mask)`.
    pub fn encode_prompt(
        &self,
        prompt: &str,
        max_sequence_length: usize,
        enable_thinking: bool,
    ) -> Result<EncodedPrompt, String> {
        self.encode_prompt_checked(prompt, max_sequence_length, enable_thinking, false)
    }

    pub fn encode_prompt_checked(
        &self,
        prompt: &str,
        max_sequence_length: usize,
        enable_thinking: bool,
        require_chat_template: bool,
    ) -> Result<EncodedPrompt, String> {
        let rendered_text =
            self.apply_chat_template_checked(prompt, enable_thinking, require_chat_template)?;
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
