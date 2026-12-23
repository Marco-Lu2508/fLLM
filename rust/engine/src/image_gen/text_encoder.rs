//! Pure-Rust Qwen3 text encoder for diffusion pipelines (`text_encoder/` in diffusers layout).
//!
//! Consumes and validates EVERY tensor in `text_encoder/` (`embed_tokens`, all transformer
//! layers including Q/K RMSNorm, and `model.norm.weight`).
//!
//! Matches `ZImagePipeline._encode_prompt`, which extracts `hidden_states[-2]` — the output
//! of layer `num_hidden_layers - 2` (before the final layer and before `model.norm`), filtered
//! to tokens where `attention_mask == true`.

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::backend::Backend;

use super::loader::{read_json, TensorStore};
use super::ops::{
    apply_complex_rope, multihead_attention, rms_norm, silu, DeviceTracker, Linear,
};
use super::WeightQuant;

#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl Qwen3Config {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("text_encoder/config.json missing integer '{k}'"))
        };
        let hidden_size = req_u("hidden_size")?;
        let num_attention_heads = req_u("num_attention_heads")?;
        let head_dim = v
            .get("head_dim")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(hidden_size / num_attention_heads);
        Ok(Self {
            vocab_size: req_u("vocab_size")?,
            hidden_size,
            intermediate_size: req_u("intermediate_size")?,
            num_hidden_layers: req_u("num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads: req_u("num_key_value_heads")?,
            head_dim,
            rms_norm_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            rope_theta: v.get("rope_theta").and_then(Value::as_f64).unwrap_or(1_000_000.0) as f32,
        })
    }
}

struct Qwen3Layer {
    input_layernorm: Vec<f32>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

/// Pure-Rust Qwen3 encoder with all weights strictly loaded and verified.
pub struct Qwen3TextEncoder {
    pub config: Qwen3Config,
    embed_tokens: Vec<f32>,
    layers: Vec<Qwen3Layer>,
    /// Loaded and validated even when `hidden_states[-2]` stops before the final norm.
    #[allow(dead_code)]
    final_norm: Vec<f32>,
    pub tensors_loaded: usize,
}

impl Qwen3TextEncoder {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = Qwen3Config::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "text_encoder")?;
        let (_, embed_tokens) =
            store.take_f32("model.embed_tokens.weight", Some(&[cfg.vocab_size, cfg.hidden_size]))?;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(Qwen3Layer {
                input_layernorm: store.take_vec(&format!("{p}.input_layernorm.weight"), cfg.hidden_size)?,
                q_proj: store.take_linear(&format!("{p}.self_attn.q_proj"), q_dim, cfg.hidden_size, false, quant)?,
                k_proj: store.take_linear(&format!("{p}.self_attn.k_proj"), kv_dim, cfg.hidden_size, false, quant)?,
                v_proj: store.take_linear(&format!("{p}.self_attn.v_proj"), kv_dim, cfg.hidden_size, false, quant)?,
                o_proj: store.take_linear(&format!("{p}.self_attn.o_proj"), cfg.hidden_size, q_dim, false, quant)?,
                q_norm: store.take_vec(&format!("{p}.self_attn.q_norm.weight"), cfg.head_dim)?,
                k_norm: store.take_vec(&format!("{p}.self_attn.k_norm.weight"), cfg.head_dim)?,
                post_attention_layernorm: store.take_vec(
                    &format!("{p}.post_attention_layernorm.weight"),
                    cfg.hidden_size,
                )?,
                gate_proj: store.take_linear(
                    &format!("{p}.mlp.gate_proj"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    false,
                    quant,
                )?,
                up_proj: store.take_linear(
                    &format!("{p}.mlp.up_proj"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    false,
                    quant,
                )?,
                down_proj: store.take_linear(
                    &format!("{p}.mlp.down_proj"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    false,
                    quant,
                )?,
            });
        }
        let final_norm = store.take_vec("model.norm.weight", cfg.hidden_size)?;
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            embed_tokens,
            layers,
            final_norm,
            tensors_loaded,
        })
    }

    /// Runs Qwen3 in NeoX (split-half) RoPE layout and returns `hidden_states[-2]`
    /// filtered to the valid (masked-in) positions, shaped `[valid_len, hidden_size]`.
    pub fn encode_penultimate(
        &self,
        input_ids: &[u32],
        attention_mask: &[bool],
        backend: Option<&Arc<dyn Backend>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<(usize, Vec<f32>), String> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        if attention_mask.len() != seq_len {
            return Err(format!(
                "text_encoder: attention_mask length {} != input_ids length {seq_len}",
                attention_mask.len()
            ));
        }
        let mut hidden = vec![0.0f32; seq_len * cfg.hidden_size];
        for (t, &id) in input_ids.iter().enumerate() {
            let idx = id as usize;
            if idx >= cfg.vocab_size {
                return Err(format!(
                    "text_encoder: token id {idx} >= vocab_size {}",
                    cfg.vocab_size
                ));
            }
            let src = &self.embed_tokens[idx * cfg.hidden_size..(idx + 1) * cfg.hidden_size];
            hidden[t * cfg.hidden_size..(t + 1) * cfg.hidden_size].copy_from_slice(src);
        }

        // Precompute split-half NeoX RoPE (cos, sin) matching HF Qwen3RotaryEmbedding.
        let half = cfg.head_dim / 2;
        let mut cos = vec![0.0f32; seq_len * half];
        let mut sin = vec![0.0f32; seq_len * half];
        for pos in 0..seq_len {
            for i in 0..half {
                let inv_freq = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / (cfg.head_dim as f32));
                let angle = (pos as f32) * inv_freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }

        if let Ok(mut tr) = tracker.lock() {
            tr.record_cpu_fallback("text_encoder.norm_rope_attn_silu");
        }

        // `hidden_states[-2]` is the output of layer `num_hidden_layers - 2` (before last layer and model.norm).
        let stop_after = cfg.num_hidden_layers.saturating_sub(1);
        for layer in &self.layers[..stop_after] {
            let norm1 = rms_norm(&hidden, seq_len, cfg.hidden_size, Some(&layer.input_layernorm), cfg.rms_norm_eps);
            let mut q = layer.q_proj.forward_device(&norm1, seq_len, backend, tracker)?;
            let mut k = layer.k_proj.forward_device(&norm1, seq_len, backend, tracker)?;
            let v = layer.v_proj.forward_device(&norm1, seq_len, backend, tracker)?;

            q = rms_norm(&q, seq_len * cfg.num_attention_heads, cfg.head_dim, Some(&layer.q_norm), cfg.rms_norm_eps);
            k = rms_norm(&k, seq_len * cfg.num_key_value_heads, cfg.head_dim, Some(&layer.k_norm), cfg.rms_norm_eps);

            apply_neox_rope(&mut q, seq_len, cfg.num_attention_heads, cfg.head_dim, &cos, &sin);
            apply_neox_rope(&mut k, seq_len, cfg.num_key_value_heads, cfg.head_dim, &cos, &sin);

            let attn = multihead_attention(
                &q,
                &k,
                &v,
                seq_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                Some(attention_mask),
                true,
            );
            let attn_out = layer.o_proj.forward_device(&attn, seq_len, backend, tracker)?;
            for (h, a) in hidden.iter_mut().zip(attn_out.iter()) {
                *h += *a;
            }

            let norm2 = rms_norm(
                &hidden,
                seq_len,
                cfg.hidden_size,
                Some(&layer.post_attention_layernorm),
                cfg.rms_norm_eps,
            );
            let gate = layer.gate_proj.forward_device(&norm2, seq_len, backend, tracker)?;
            let up = layer.up_proj.forward_device(&norm2, seq_len, backend, tracker)?;
            let inter: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect();
            let mlp_out = layer.down_proj.forward_device(&inter, seq_len, backend, tracker)?;
            for (h, m) in hidden.iter_mut().zip(mlp_out.iter()) {
                *h += *m;
            }
        }

        // Select only unmasked tokens (`prompt_embeds[i][prompt_masks[i]]`).
        let mut filtered = Vec::new();
        let mut valid_len = 0usize;
        for (t, &keep) in attention_mask.iter().enumerate() {
            if keep {
                filtered.extend_from_slice(&hidden[t * cfg.hidden_size..(t + 1) * cfg.hidden_size]);
                valid_len += 1;
            }
        }
        let _ = apply_complex_rope;
        Ok((valid_len, filtered))
    }
}

/// Applies split-half (NeoX) rotary embeddings matching Hugging Face `Qwen3Model`.
fn apply_neox_rope(
    x: &mut [f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for s in 0..seq_len {
        let c = &cos[s * half..(s + 1) * half];
        let sn = &sin[s * half..(s + 1) * half];
        for h in 0..heads {
            let base = (s * heads + h) * head_dim;
            for i in 0..half {
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                x[base + i] = x0 * c[i] - x1 * sn[i];
                x[base + i + half] = x1 * c[i] + x0 * sn[i];
            }
        }
    }
}
