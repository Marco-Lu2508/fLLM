//! Wan UMT5-XXL tokenizer loader (SentencePiece Unigram `tokenizer.json`).
//!
//! Uses the `tokenizers` crate already linked into `fllm-engine`. Matches Wan's `tokenizer.json`
//! pipeline (`Replace(" {2,}" -> " ")` + `Metaspace("▁")` + `Unigram` + append `</s>`), then
//! pads with `<pad>` (id `0`) up to `max_sequence_length`.

use std::path::Path;

use tokenizers::Tokenizer;

pub struct WanTokenizer {
    inner: Tokenizer,
    pub pad_id: u32,
    pub eos_id: u32,
}

impl WanTokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let tok_json = dir.join("tokenizer.json");
        if !tok_json.is_file() {
            return Err(format!(
                "wan tokenizer: missing '{}' (SentencePiece Unigram tokenizer.json required)",
                tok_json.display()
            ));
        }
        let inner = Tokenizer::from_file(&tok_json)
            .map_err(|e| format!("wan tokenizer: failed to load '{}': {e}", tok_json.display()))?;
        let pad_id = inner.token_to_id("<pad>").unwrap_or(0);
        let eos_id = inner.token_to_id("</s>").unwrap_or(1);
        Ok(Self {
            inner,
            pad_id,
            eos_id,
        })
    }

    /// Cleans whitespace matching `WanPipeline`'s `whitespace_clean` helper.
    pub fn clean_prompt(prompt: &str) -> String {
        prompt.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Encodes a prompt into `(input_ids, attention_mask)` of exact length `max_seq_len`.
    pub fn encode(&self, prompt: &str, max_seq_len: usize) -> Result<(Vec<u32>, Vec<bool>), String> {
        if max_seq_len == 0 {
            return Err("wan tokenizer: max_seq_len must be >= 1".into());
        }
        let cleaned = Self::clean_prompt(prompt);
        let enc = self
            .inner
            .encode(cleaned, true)
            .map_err(|e| format!("wan tokenizer: encode failed: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.is_empty() || *ids.last().unwrap() != self.eos_id {
            if ids.len() >= max_seq_len {
                ids.truncate(max_seq_len - 1);
            }
            ids.push(self.eos_id);
        } else if ids.len() > max_seq_len {
            ids.truncate(max_seq_len);
            ids[max_seq_len - 1] = self.eos_id;
        }
        let valid_len = ids.len();
        ids.resize(max_seq_len, self.pad_id);
        let mut mask = vec![false; max_seq_len];
        for m in &mut mask[..valid_len] {
            *m = true;
        }
        Ok((ids, mask))
    }
}
