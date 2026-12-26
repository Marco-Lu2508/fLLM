//! Block diffusion language models: generation that fills a whole block of tokens in a few forward passes.
//!
//! Three families are covered (see `docs/diffusion-language-models.md`):
//! * Nemotron-Labs-Diffusion (`nemotron_labs_diffusion`): a Ministral3 backbone with three modes - autoregressive,
//!   diffusion (masked block, LLaDA-style confidence commits) and self-speculation (diffusion draft verified by the
//!   same weights autoregressively).
//! * SDAR (`sdar`, `sdar_moe`): a Qwen3-style backbone trained for both modes; the diffusion loop is the masked-block
//!   loop with the JetEngine defaults (block 4, 4 denoising steps, greedy).
//!
//! The generation loops here are self-contained: they drive `RustDecoder::forward` (or the scheduler runtime) with
//! explicit row batches and block attention masks, rather than going through the one-token-per-step scheduler.
//! Sampler math lives in `sampler.rs` and needs no model.

pub mod sampler;
pub mod generate;
pub mod runtime_hook;
#[cfg(test)]
pub(crate) mod tiny_tests;


/// How a block diffusion model is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffusionMode {
    /// One token per pass (the ordinary causal path).
    Autoregressive,
    /// Masked-block parallel decoding.
    Diffusion,
    /// Diffusion draft verified autoregressively by the same weights (Nemotron-Labs-Diffusion only).
    SelfSpeculation,
}

impl DiffusionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            DiffusionMode::Autoregressive => "autoregressive",
            DiffusionMode::Diffusion => "diffusion",
            DiffusionMode::SelfSpeculation => "self_speculation",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "autoregressive" | "ar" => Some(DiffusionMode::Autoregressive),
            "diffusion" => Some(DiffusionMode::Diffusion),
            "self_speculation" | "self-speculation" | "linear_speculation" | "speculative" => {
                Some(DiffusionMode::SelfSpeculation)
            }
            _ => None,
        }
    }
}

/// Per-model diffusion settings, read from the GGUF metadata (with the reference defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct DiffusionConfig {
    /// Model family: `nemotron`, `sdar` or `sdar_moe`.
    pub family: &'static str,
    /// Tokens per block (`block_size` for Nemotron, SDAR block length).
    pub block_size: usize,
    /// Mask token for masked blocks.
    pub mask_token_id: i64,
    /// Default confidence threshold for a pass (Nemotron `generate(threshold=...)`, SDAR dynamic threshold).
    pub threshold: Option<f32>,
    /// Default maximum passes per block when the schedule is threshold driven.
    pub max_passes: usize,
    /// Decoding mode a request without a mode gets. Nemotron: autoregressive, the only mode with every
    /// sampler feature and the same speed for every text (measured speeds of the modes:
    /// docs/diffusion-language-models.md). SDAR publishes only the diffusion loop.
    pub default_mode: DiffusionMode,
}

impl DiffusionConfig {
    fn masked(family: &'static str, block_size: usize, mask_token_id: i64) -> Self {
        DiffusionConfig {
            family,
            block_size,
            mask_token_id,
            threshold: None,
            max_passes: block_size,
            default_mode: DiffusionMode::Diffusion,
        }
    }

    pub fn nemotron() -> Self {
        let mut c = Self::masked("nemotron", 32, 100);
        c.threshold = Some(0.9);
        c.default_mode = DiffusionMode::Autoregressive;
        c
    }

    pub fn sdar() -> Self {
        // JetEngine defaults: block_length 4, denoising_steps 4, greedy, dynamic threshold 0.9, mask 151669.
        let mut c = Self::masked("sdar", 4, 151669);
        c.threshold = Some(0.9);
        c.max_passes = 4;
        c
    }

    pub fn sdar_moe() -> Self {
        let mut c = Self::sdar();
        c.family = "sdar_moe";
        c
    }

    /// Settings from GGUF metadata of a diffusion model. `None` for an ordinary causal model.
    pub fn from_gguf(mapping: &fllm_gguf_probe::MappedGguf) -> Option<Self> {
        let meta = &mapping.index().metadata;
        let get = |name: &str| meta.get(name);
        let arch = meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        let num = |name: &str| -> Option<usize> {
            meta.get(&format!("{arch}.{name}"))
                .or_else(|| get(name))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let dnum = |name: &str| -> Option<f32> {
            meta.get(&format!("{arch}.{name}"))
                .or_else(|| get(name))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };
        let mut cfg = match arch {
            "nemotron_labs_diffusion" | "nemotron-labs-diffusion" => Self::nemotron(),
            "sdar" => Self::sdar(),
            "sdar_moe" | "sdar-moe" => Self::sdar_moe(),
            _ => match meta.get("general.architecture").and_then(|v| v.as_str()) {
                Some("ministral3") if num("diffusion.block_size").is_some() => Self::nemotron(),
                _ => return None,
            },
        };
        if let Some(b) = num("diffusion.block_size").or_else(|| num("block_size")) {
            if b > 0 {
                cfg.block_size = b;
            }
        }
        if let Some(m) = num("diffusion.mask_token_id").or_else(|| num("mask_token_id")).or_else(|| get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).map(|v| v as usize)) {
            cfg.mask_token_id = m as i64;
        }
        if let Some(v) = dnum("diffusion.threshold") {
            cfg.threshold = Some(v);
        }
        if let Some(v) = num("diffusion.max_passes").or_else(|| num("diffusion.denoising_steps")) {
            if v > 0 {
                cfg.max_passes = v;
            }
        }
        Some(cfg)
    }

    /// Why image input is refused for this family: every block-diffusion family here is text only.
    pub fn refuses_images(&self) -> &'static str {
        "image input is not supported for this diffusion model (text only)"
    }
}

/// Request-time diffusion settings: mode, passes per block and the confidence threshold. `None` fields fall back to
/// the model defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiffusionRequest {
    pub mode: Option<DiffusionMode>,
    pub max_passes: Option<usize>,
    pub threshold: Option<f32>,
    /// Per-position sampler filters (top-k 0 = off, top-p 1.0 = off), applied to every open position of a pass.
    pub top_k: usize,
    pub top_p: f32,
}

impl DiffusionRequest {
    pub fn resolved(&self, cfg: &DiffusionConfig) -> (DiffusionMode, usize, Option<f32>) {
        let mode = self.mode.unwrap_or(cfg.default_mode);
        let passes = self.max_passes.unwrap_or(cfg.max_passes).max(1);
        // The official `linear_spec_generate` drafts with threshold 0.0 by default: one
        // bidirectional pass fills the whole draft, then one causal pass verifies. An explicit
        // request (or start flag) threshold is honoured for self-speculation too.
        let threshold = match (mode, self.threshold) {
            (DiffusionMode::SelfSpeculation, None) => Some(0.0),
            (_, t) => t.or(cfg.threshold),
        };
        (mode, passes, threshold)
    }

    /// Reject settings the model cannot honour, with the reason named.
    pub fn validate(&self, cfg: &DiffusionConfig) -> Result<(), String> {
        if let Some(m) = self.mode {
            match (m, cfg.family) {
                (DiffusionMode::SelfSpeculation, "nemotron") => {}
                (DiffusionMode::SelfSpeculation, fam) => {
                    return Err(format!(
                        "self_speculation decoding is only defined for Nemotron-Labs-Diffusion, not for {fam}"
                    ));
                }
                (DiffusionMode::Autoregressive, "sdar" | "sdar_moe") => {
                    return Err(format!(
                        "autoregressive decoding is not defined for SDAR ({}): the authors publish only the block-diffusion loop; use diffusion mode", cfg.family
                    ));
                }
                _ => {}
            }
        }
        if let Some(p) = self.max_passes {
            if p > cfg.block_size * 4 {
                return Err(format!("max passes per block {p} is unreasonably large for this model"));
            }
        }
        if let Some(t) = self.threshold {
            if !(0.0..=1.0).contains(&t) {
                return Err(format!("diffusion threshold {t} must be between 0 and 1"));
            }
        }
        if !(self.top_p == 0.0 || (self.top_p > 0.0 && self.top_p <= 1.0)) {
            return Err(format!("top_p {} must be in (0, 1]", self.top_p));
        }
        Ok(())
    }
}

/// Counters for one generation: forward passes, committed tokens and tokens per pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DiffusionStats {
    pub passes: usize,
    pub committed_tokens: usize,
    pub blocks: usize,
    /// Greedy pass trace (argmax + plain-softmax confidence per pass), for the reference comparison.
    pub trace: Vec<(usize, Vec<i64>, Vec<f32>)>,
}

impl DiffusionStats {
    pub fn tokens_per_pass(&self) -> f64 {
        if self.passes == 0 {
            0.0
        } else {
            self.committed_tokens as f64 / self.passes as f64
        }
    }
}

/// State of one masked block being denoised: its tokens and which positions are still open.
#[derive(Clone, Debug)]
pub struct BlockState {
    pub tokens: Vec<i64>,
    /// Positions still holding the mask token.
    pub open: Vec<bool>,
}

impl BlockState {
    pub fn masked(block_size: usize, mask_token_id: i64) -> Self {
        BlockState {
            tokens: vec![mask_token_id; block_size],
            open: vec![true; block_size],
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn open_count(&self) -> usize {
        self.open.iter().filter(|&&o| o).count()
    }

    pub fn is_done(&self) -> bool {
        self.open_count() == 0
    }

    /// Commit `tokens[i]` at every committed position (masked-block pass).
    pub fn commit(&mut self, tokens: &[i64], commit: &[bool]) {
        for (i, &c) in commit.iter().enumerate() {
            if c {
                if let (Some(slot), Some(&tok)) = (self.tokens.get_mut(i), tokens.get(i)) {
                    *slot = tok;
                }
                if let Some(open) = self.open.get_mut(i) {
                    *open = false;
                }
            }
        }
    }
}

/// One block-attention row set: for a pass over `rows` query positions at absolute positions `positions[r]`, which
/// key positions each row may attend to. `block_start` is the first absolute position of the current block and
/// `block_end` its (exclusive) end; finished context is `[0, block_start)`, the block is `[block_start, block_end)`.
pub fn block_attention_allows(
    query_pos: usize,
    key_pos: usize,
    block_start: usize,
    block_end: usize,
    causal: bool,
) -> bool {
    if causal || !block_attention_row_sees_block(query_pos, block_start, block_end) {
        return key_pos <= query_pos;
    }
    key_pos < block_end
}

/// Whether the query row at `query_pos` is a current-block row (it sees the whole block, not only its prefix).
pub fn block_attention_row_sees_block(query_pos: usize, block_start: usize, block_end: usize) -> bool {
    block_start <= query_pos && query_pos < block_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_block_state_commits_in_place() {
        let mut s = BlockState::masked(4, 100);
        assert_eq!(s.open_count(), 4);
        s.commit(&[1, 2, 3, 4], &[true, false, true, false]);
        assert_eq!(s.tokens, vec![1, 100, 3, 100]);
        assert_eq!(s.open_count(), 2);
        assert!(!s.is_done());
        s.commit(&[9, 2, 9, 4], &[false, true, false, true]);
        assert!(s.is_done());
    }

    #[test]
    fn mode_parsing_and_validation() {
        assert_eq!(DiffusionMode::parse("diffusion"), Some(DiffusionMode::Diffusion));
        assert_eq!(DiffusionMode::parse("Self-Speculation"), Some(DiffusionMode::SelfSpeculation));
        assert_eq!(DiffusionMode::parse("nope"), None);
        let sdar = DiffusionConfig::sdar();
        let req = DiffusionRequest { mode: Some(DiffusionMode::SelfSpeculation), ..Default::default() };
        assert!(req.validate(&sdar).is_err());
        let nem = DiffusionConfig::nemotron();
        assert!(req.validate(&nem).is_ok());
        assert!(DiffusionRequest::default().validate(&sdar).is_ok());
        // AR is refused for SDAR (no such mode in the reference), allowed for Nemotron.
        let ar = DiffusionRequest { mode: Some(DiffusionMode::Autoregressive), ..Default::default() };
        assert!(ar.validate(&sdar).is_err(), "SDAR autoregressive must be refused");
        assert!(ar.validate(&nem).is_ok());
        // a short top_p from the model generation_config (0.95, top_k 20) must never refuse.
        let dflt = DiffusionRequest { top_k: 20, top_p: 0.95, ..Default::default() };
        assert!(dflt.validate(&sdar).is_ok(), "model sampling defaults must not refuse");
    }

    #[test]
    fn config_defaults_match_references() {
        let n = DiffusionConfig::nemotron();
        assert_eq!((n.block_size, n.mask_token_id), (32, 100));
        let s = DiffusionConfig::sdar();
        assert_eq!((s.block_size, s.mask_token_id, s.max_passes), (4, 151669, 4));
    }

}
