//! Pure-Rust Qwen3 text encoder for diffusion pipelines (`text_encoder/` in diffusers layout).
//!
//! Consumes and validates EVERY tensor in `text_encoder/` (`embed_tokens`, all transformer
//! layers including Q/K RMSNorm, and `norm.weight` / `model.norm.weight`).
//!
//! Matches `ZImagePipeline._encode_prompt`, which extracts `hidden_states[-2]` — the output
//! of layer `num_hidden_layers - 2` (before the final layer and before final norm), filtered
//! to tokens where `attention_mask == true`.
//!
//! With right padding (`[true..., false...]`) and causal masking, valid tokens never attend
//! to trailing padding positions, so only the valid prefix is evaluated.
//!
//! On the device path, activations stay on the device across all layers: zero float uploads
//! and exactly one download at the end of prompt encoding.

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::backend::Backend;

use super::loader::{read_json, TensorStore};
use super::ops::{
    apply_neox_rope, multihead_attention, rms_norm, BackendSession, DeviceState, DeviceTracker,
    Linear, WeightMatrix,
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
    embed_tokens: WeightMatrix,
    layers: Vec<Qwen3Layer>,
    /// Loaded and validated even when `hidden_states[-2]` stops before the final norm.
    #[allow(dead_code)]
    final_norm: Vec<f32>,
    pub tensors_loaded: usize,
}

fn infer_qwen3_config(
    store: &super::formats::UnifiedTensorStore,
    is_gguf_layout: bool,
) -> Result<Qwen3Config, String> {
    let (emb_key, q_key, k_key, qn_key, gate_key, layer_prefix, layer_suffix) = if is_gguf_layout {
        (
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk",
            "attn_norm.weight",
        )
    } else if store.contains("model.embed_tokens.weight") {
        (
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers",
            "input_layernorm.weight",
        )
    } else {
        (
            "embed_tokens.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers",
            "input_layernorm.weight",
        )
    };
    let emb = store.shape_of(emb_key).ok_or_else(|| format!("text_encoder: missing '{emb_key}'"))?;
    let q = store.shape_of(q_key).ok_or_else(|| format!("text_encoder: missing '{q_key}'"))?;
    let k = store.shape_of(k_key).ok_or_else(|| format!("text_encoder: missing '{k_key}'"))?;
    let qn = store.shape_of(qn_key).ok_or_else(|| format!("text_encoder: missing '{qn_key}'"))?;
    let gate = store.shape_of(gate_key).ok_or_else(|| format!("text_encoder: missing '{gate_key}'"))?;
    let vocab_size = emb[0];
    let hidden_size = emb[1];
    let head_dim = qn[0];
    let num_attention_heads = q[0] / head_dim;
    let num_key_value_heads = k[0] / head_dim;
    let intermediate_size = gate[0];
    let num_hidden_layers = store.count_indexed_blocks(layer_prefix, layer_suffix);
    if num_hidden_layers == 0 {
        return Err("text_encoder: found 0 Qwen3 layers".into());
    }
    Ok(Qwen3Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
    })
}

impl Qwen3TextEncoder {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = Qwen3Config::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "text_encoder")?;
        let root_prefix = if store.contains("model.embed_tokens.weight") {
            "model."
        } else if store.contains("embed_tokens.weight") {
            ""
        } else {
            return Err(
                "text_encoder: missing required tensor 'model.embed_tokens.weight' (or 'embed_tokens.weight')"
                    .to_owned(),
            );
        };
        let embed_quant = if quant == WeightQuant::BF16 {
            WeightQuant::BF16
        } else {
            WeightQuant::F32
        };
        let embed_tokens = store.take_weight_matrix(
            &format!("{root_prefix}embed_tokens.weight"),
            cfg.vocab_size,
            cfg.hidden_size,
            embed_quant,
        )?;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root_prefix}layers.{i}");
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
        let final_norm = store.take_vec(&format!("{root_prefix}norm.weight"), cfg.hidden_size)?;
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            embed_tokens,
            layers,
            final_norm,
            tensors_loaded,
        })
    }

    /// Loads a Qwen3 text encoder from a single `.safetensors` (BF16/F16/F32/FP8/scaled FP8) or
    /// `.gguf` file (`token_embd.weight`, `blk.{i}.*`, `output_norm.weight`).
    /// GGUF quantized tensors stay in their exact native format.
    pub fn load_single_file(
        path: &Path,
        quant: WeightQuant,
        cfg_override: Option<&Qwen3Config>,
    ) -> Result<Self, String> {
        let mut store = super::formats::UnifiedTensorStore::open_file(path, "text_encoder")?;
        let preserve_native = true;
        let is_gguf_layout = store.contains("token_embd.weight") && store.contains("blk.0.attn_q.weight");

        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_qwen3_config(&store, is_gguf_layout)?,
        };
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        if is_gguf_layout {
            let embed_tokens = store.take_weight_matrix(
                "token_embd.weight",
                cfg.vocab_size,
                cfg.hidden_size,
                quant,
                preserve_native,
            )?;
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                let p = format!("blk.{i}");
                layers.push(Qwen3Layer {
                    input_layernorm: store.take_vec(&format!("{p}.attn_norm.weight"), cfg.hidden_size)?,
                    q_proj: store.take_linear(&format!("{p}.attn_q"), q_dim, cfg.hidden_size, false, quant, preserve_native)?,
                    k_proj: store.take_linear(&format!("{p}.attn_k"), kv_dim, cfg.hidden_size, false, quant, preserve_native)?,
                    v_proj: store.take_linear(&format!("{p}.attn_v"), kv_dim, cfg.hidden_size, false, quant, preserve_native)?,
                    o_proj: store.take_linear(&format!("{p}.attn_output"), cfg.hidden_size, q_dim, false, quant, preserve_native)?,
                    q_norm: store.take_vec(&format!("{p}.attn_q_norm.weight"), cfg.head_dim)?,
                    k_norm: store.take_vec(&format!("{p}.attn_k_norm.weight"), cfg.head_dim)?,
                    post_attention_layernorm: store.take_vec(&format!("{p}.ffn_norm.weight"), cfg.hidden_size)?,
                    gate_proj: store.take_linear(&format!("{p}.ffn_gate"), cfg.intermediate_size, cfg.hidden_size, false, quant, preserve_native)?,
                    up_proj: store.take_linear(&format!("{p}.ffn_up"), cfg.intermediate_size, cfg.hidden_size, false, quant, preserve_native)?,
                    down_proj: store.take_linear(&format!("{p}.ffn_down"), cfg.hidden_size, cfg.intermediate_size, false, quant, preserve_native)?,
                });
            }
            let final_norm = store.take_vec("output_norm.weight", cfg.hidden_size)?;
            // Optional tied lm_head / output.weight present in some standalone LLM GGUFs.
            let _ = store.remove_optional("output.weight");
            let tensors_loaded = store.finish_strict()?;
            return Ok(Self {
                config: cfg,
                embed_tokens,
                layers,
                final_norm,
                tensors_loaded,
            });
        }

        let root_prefix = if store.contains("model.embed_tokens.weight") {
            "model."
        } else if store.contains("embed_tokens.weight") {
            ""
        } else {
            return Err(format!(
                "text_encoder '{}': missing 'model.embed_tokens.weight', 'embed_tokens.weight', or GGUF 'token_embd.weight'",
                path.display()
            ));
        };
        let embed_tokens = store.take_weight_matrix(
            &format!("{root_prefix}embed_tokens.weight"),
            cfg.vocab_size,
            cfg.hidden_size,
            quant,
            preserve_native,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root_prefix}layers.{i}");
            layers.push(Qwen3Layer {
                input_layernorm: store.take_vec(&format!("{p}.input_layernorm.weight"), cfg.hidden_size)?,
                q_proj: store.take_linear(&format!("{p}.self_attn.q_proj"), q_dim, cfg.hidden_size, false, quant, preserve_native)?,
                k_proj: store.take_linear(&format!("{p}.self_attn.k_proj"), kv_dim, cfg.hidden_size, false, quant, preserve_native)?,
                v_proj: store.take_linear(&format!("{p}.self_attn.v_proj"), kv_dim, cfg.hidden_size, false, quant, preserve_native)?,
                o_proj: store.take_linear(&format!("{p}.self_attn.o_proj"), cfg.hidden_size, q_dim, false, quant, preserve_native)?,
                q_norm: store.take_vec(&format!("{p}.self_attn.q_norm.weight"), cfg.head_dim)?,
                k_norm: store.take_vec(&format!("{p}.self_attn.k_norm.weight"), cfg.head_dim)?,
                post_attention_layernorm: store.take_vec(&format!("{p}.post_attention_layernorm.weight"), cfg.hidden_size)?,
                gate_proj: store.take_linear(&format!("{p}.mlp.gate_proj"), cfg.intermediate_size, cfg.hidden_size, false, quant, preserve_native)?,
                up_proj: store.take_linear(&format!("{p}.mlp.up_proj"), cfg.intermediate_size, cfg.hidden_size, false, quant, preserve_native)?,
                down_proj: store.take_linear(&format!("{p}.mlp.down_proj"), cfg.hidden_size, cfg.intermediate_size, false, quant, preserve_native)?,
            });
        }
        let final_norm = store.take_vec(&format!("{root_prefix}norm.weight"), cfg.hidden_size)?;
        let _ = store.remove_optional("lm_head.weight");
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            embed_tokens,
            layers,
            final_norm,
            tensors_loaded,
        })
    }

    /// Drops host copies of all linear & embedding weight matrices (returns bytes freed).
    /// Only call after the weights are resident on a non-host-sharing device.
    pub fn release_host_weights(&self) -> usize {
        let mut freed = self.embed_tokens.release_host();
        for l in &self.layers {
            freed += l.q_proj.weight.release_host();
            freed += l.k_proj.weight.release_host();
            freed += l.v_proj.weight.release_host();
            freed += l.o_proj.weight.release_host();
            freed += l.gate_proj.weight.release_host();
            freed += l.up_proj.weight.release_host();
            freed += l.down_proj.weight.release_host();
        }
        freed
    }

    pub fn is_host_released(&self) -> bool {
        self.embed_tokens.is_host_released()
            && self.layers.iter().all(|l| {
                l.q_proj.weight.is_host_released()
                    && l.k_proj.weight.is_host_released()
                    && l.v_proj.weight.is_host_released()
                    && l.o_proj.weight.is_host_released()
                    && l.gate_proj.weight.is_host_released()
                    && l.up_proj.weight.is_host_released()
                    && l.down_proj.weight.is_host_released()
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
        let mut dev = match backend {
            Some(b) => Some(DeviceState::open(Arc::clone(b), "device")?),
            None => None,
        };
        let mut session = dev.as_mut().map(|s| BackendSession::new(s, tracker));
        self.encode_penultimate_with_session(input_ids, attention_mask, session.as_mut())
    }

    pub fn encode_penultimate_with_session(
        &self,
        input_ids: &[u32],
        attention_mask: &[bool],
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<(usize, Vec<f32>), String> {
        let cfg = &self.config;
        let full_len = input_ids.len();
        if attention_mask.len() != full_len {
            return Err(format!(
                "text_encoder: attention_mask length {} != input_ids length {full_len}",
                attention_mask.len()
            ));
        }

        // Trim trailing padding positions: under causal masking, valid tokens never attend to them.
        let active_len = attention_mask
            .iter()
            .rposition(|&keep| keep)
            .map_or(0, |idx| idx + 1);
        if active_len == 0 {
            return Ok((0, Vec::new()));
        }
        let active_ids = &input_ids[..active_len];
        let active_mask = &attention_mask[..active_len];
        let all_valid = active_mask.iter().all(|&keep| keep);
        let mask_opt = if all_valid { None } else { Some(active_mask) };

        // Precompute split-half NeoX RoPE (cos, sin) matching HF Qwen3RotaryEmbedding.
        let half = cfg.head_dim / 2;
        let mut cos = vec![0.0f32; active_len * half];
        let mut sin = vec![0.0f32; active_len * half];
        for pos in 0..active_len {
            for i in 0..half {
                let inv_freq = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / (cfg.head_dim as f32));
                let angle = (pos as f32) * inv_freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }

        let stop_after = cfg.num_hidden_layers.saturating_sub(1);

        let hidden = if let Some(s) = session {
            // Fully device-resident path: 0 float uploads, 1 download at the end.
            let mut h_dev =
                s.embedding_lookup_dev("text_encoder.embed_tokens", &self.embed_tokens, active_ids)?;
            if let Err(e) = s.layer_done("text_encoder.embed_tokens") {
                s.free_buf(h_dev);
                return Err(e);
            }
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            let rope_key = format!("text_encoder.rope.{active_len}.{}", cfg.head_dim);

            let mut norm_dev = None;
            let mut q_dev = None;
            let mut k_dev = None;
            let mut v_dev = None;
            let mut attn_dev = None;
            let mut proj_dev = None;
            let mut gate_dev = None;
            let mut up_dev = None;
            let mut inter_dev = None;

            let run = (|| -> Result<Vec<f32>, String> {
                norm_dev = Some(s.scratch_buf("te_norm", active_len * cfg.hidden_size)?);
                q_dev = Some(s.scratch_buf("te_q", active_len * q_dim)?);
                k_dev = Some(s.scratch_buf("te_k", active_len * kv_dim)?);
                v_dev = Some(s.scratch_buf("te_v", active_len * kv_dim)?);
                attn_dev = Some(s.scratch_buf("te_attn", active_len * q_dim)?);
                proj_dev = Some(s.scratch_buf("te_proj", active_len * cfg.hidden_size)?);
                gate_dev = Some(s.scratch_buf("te_gate", active_len * cfg.intermediate_size)?);
                up_dev = Some(s.scratch_buf("te_up", active_len * cfg.intermediate_size)?);
                inter_dev = Some(s.scratch_buf("te_inter", active_len * cfg.intermediate_size)?);
                let norm_dev = norm_dev.as_mut().unwrap();
                let q_dev = q_dev.as_mut().unwrap();
                let k_dev = k_dev.as_mut().unwrap();
                let v_dev = v_dev.as_mut().unwrap();
                let attn_dev = attn_dev.as_mut().unwrap();
                let proj_dev = proj_dev.as_mut().unwrap();
                let gate_dev = gate_dev.as_mut().unwrap();
                let up_dev = up_dev.as_mut().unwrap();
                let inter_dev = inter_dev.as_mut().unwrap();

                for (li, layer) in self.layers[..stop_after].iter().enumerate() {
                    let p = format!("text_encoder.layer.{li}");
                    s.rms_norm_dev(
                        &format!("{p}.input_layernorm"),
                        &layer.input_layernorm,
                        &h_dev,
                        active_len,
                        cfg.hidden_size,
                        cfg.rms_norm_eps,
                        norm_dev,
                    )?;
                    let (qk, kk, vk) = (
                        format!("{p}.q_proj"),
                        format!("{p}.k_proj"),
                        format!("{p}.v_proj"),
                    );
                    s.linear_group_dev(
                        norm_dev,
                        active_len,
                        &mut [
                            (qk.as_str(), &layer.q_proj, q_dev),
                            (kk.as_str(), &layer.k_proj, k_dev),
                            (vk.as_str(), &layer.v_proj, v_dev),
                        ],
                    )?;

                    let mut q_normed = s.scratch_buf("te_qn", active_len * q_dim)?;
                    let mut k_normed = match s.scratch_buf("te_kn", active_len * kv_dim) {
                        Ok(b) => b,
                        Err(e) => {
                            s.return_scratch("te_qn", q_normed);
                            return Err(e);
                        }
                    };
                    let qk_norm_res = s
                        .rms_norm_dev(
                            &format!("{p}.q_norm"),
                            &layer.q_norm,
                            q_dev,
                            active_len * cfg.num_attention_heads,
                            cfg.head_dim,
                            cfg.rms_norm_eps,
                            &mut q_normed,
                        )
                        .and_then(|()| {
                            s.rms_norm_dev(
                                &format!("{p}.k_norm"),
                                &layer.k_norm,
                                k_dev,
                                active_len * cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.rms_norm_eps,
                                &mut k_normed,
                            )
                        });
                    if let Err(e) = qk_norm_res {
                        s.return_scratch("te_qn", q_normed);
                        s.return_scratch("te_kn", k_normed);
                        return Err(e);
                    }
                    std::mem::swap(q_dev, &mut q_normed);
                    std::mem::swap(k_dev, &mut k_normed);
                    s.return_scratch("te_qn", q_normed);
                    s.return_scratch("te_kn", k_normed);

                    s.rope_qk_dev(
                        &rope_key,
                        &cos,
                        &sin,
                        q_dev,
                        k_dev,
                        active_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        true,
                    )?;
                    s.attn_causal_dev(
                        q_dev,
                        k_dev,
                        v_dev,
                        active_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        mask_opt,
                        attn_dev,
                    )?;
                    layer
                        .o_proj
                        .forward_dev(&format!("{p}.o_proj"), attn_dev, active_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, active_len * cfg.hidden_size, 1.0)?;

                    s.rms_norm_dev(
                        &format!("{p}.post_attention_layernorm"),
                        &layer.post_attention_layernorm,
                        &h_dev,
                        active_len,
                        cfg.hidden_size,
                        cfg.rms_norm_eps,
                        norm_dev,
                    )?;
                    let (gk, uk) = (format!("{p}.gate_proj"), format!("{p}.up_proj"));
                    s.linear_group_dev(
                        norm_dev,
                        active_len,
                        &mut [
                            (gk.as_str(), &layer.gate_proj, gate_dev),
                            (uk.as_str(), &layer.up_proj, up_dev),
                        ],
                    )?;
                    s.swiglu_dev(
                        gate_dev,
                        up_dev,
                        active_len * cfg.intermediate_size,
                        inter_dev,
                    )?;
                    layer.down_proj.forward_dev(
                        &format!("{p}.down_proj"),
                        inter_dev,
                        active_len,
                        proj_dev,
                        s,
                    )?;
                    s.residual_add_dev(&mut h_dev, proj_dev, active_len * cfg.hidden_size, 1.0)?;
                    s.layer_done(&format!("{p}."))?;
                }
                s.download_f32(&h_dev, active_len * cfg.hidden_size)
            })();

            s.free_buf(h_dev);
            if let Some(b) = norm_dev {
                s.return_scratch("te_norm", b);
            }
            if let Some(b) = q_dev {
                s.return_scratch("te_q", b);
            }
            if let Some(b) = k_dev {
                s.return_scratch("te_k", b);
            }
            if let Some(b) = v_dev {
                s.return_scratch("te_v", b);
            }
            if let Some(b) = attn_dev {
                s.return_scratch("te_attn", b);
            }
            if let Some(b) = proj_dev {
                s.return_scratch("te_proj", b);
            }
            if let Some(b) = gate_dev {
                s.return_scratch("te_gate", b);
            }
            if let Some(b) = up_dev {
                s.return_scratch("te_up", b);
            }
            if let Some(b) = inter_dev {
                s.return_scratch("te_inter", b);
            }
            run?
        } else {
            // Pure CPU reference path.
            let mut h = vec![0.0f32; active_len * cfg.hidden_size];
            for (t, &id) in active_ids.iter().enumerate() {
                let idx = id as usize;
                if idx >= cfg.vocab_size {
                    return Err(format!(
                        "text_encoder: token id {idx} >= vocab_size {}",
                        cfg.vocab_size
                    ));
                }
                self.embed_tokens
                    .row_f32(idx, &mut h[t * cfg.hidden_size..(t + 1) * cfg.hidden_size])?;
            }
            for layer in &self.layers[..stop_after] {
                let norm1 = rms_norm(&h, active_len, cfg.hidden_size, Some(&layer.input_layernorm), cfg.rms_norm_eps);
                let mut q = layer.q_proj.forward(&norm1, active_len)?;
                let mut k = layer.k_proj.forward(&norm1, active_len)?;
                let v = layer.v_proj.forward(&norm1, active_len)?;

                q = rms_norm(&q, active_len * cfg.num_attention_heads, cfg.head_dim, Some(&layer.q_norm), cfg.rms_norm_eps);
                k = rms_norm(&k, active_len * cfg.num_key_value_heads, cfg.head_dim, Some(&layer.k_norm), cfg.rms_norm_eps);

                apply_neox_rope(&mut q, active_len, cfg.num_attention_heads, cfg.head_dim, &cos, &sin);
                apply_neox_rope(&mut k, active_len, cfg.num_key_value_heads, cfg.head_dim, &cos, &sin);

                let attn = multihead_attention(
                    &q,
                    &k,
                    &v,
                    active_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    mask_opt,
                    true,
                );
                let attn_out = layer.o_proj.forward(&attn, active_len)?;
                for (dst, a) in h.iter_mut().zip(attn_out.iter()) {
                    *dst += *a;
                }

                let norm2 = rms_norm(
                    &h,
                    active_len,
                    cfg.hidden_size,
                    Some(&layer.post_attention_layernorm),
                    cfg.rms_norm_eps,
                );
                let mut gate = layer.gate_proj.forward(&norm2, active_len)?;
                let up = layer.up_proj.forward(&norm2, active_len)?;
                crate::cpu_elementwise::swiglu(&mut gate, &up);
                let mlp_out = layer.down_proj.forward(&gate, active_len)?;
                for (dst, m) in h.iter_mut().zip(mlp_out.iter()) {
                    *dst += *m;
                }
            }
            h
        };

        if all_valid {
            return Ok((active_len, hidden));
        }

        let mut filtered = Vec::new();
        let mut valid_len = 0usize;
        for (t, &keep) in active_mask.iter().enumerate() {
            if keep {
                filtered.extend_from_slice(&hidden[t * cfg.hidden_size..(t + 1) * cfg.hidden_size]);
                valid_len += 1;
            }
        }
        Ok((valid_len, filtered))
    }

    /// Runs Qwen3 over ALL `input_ids.len()` positions with `attention_mask` (without dropping
    /// trailing padding, matching `Flux2KleinPipeline._get_qwen3_prompt_embeds`), collecting
    /// `hidden_states[k]` for each `k` in `out_layers` (where `k = 0` is the embedding output and
    /// `k = i + 1` is the output after layer `i`), and returns `[seq_len, out_layers.len() * hidden_size]`
    /// with channels concatenated per token (`permute(0, 2, 1, 3).reshape(B, seq_len, L * H)`).
    ///
    /// On the device path: 0 float uploads, and 1 download per requested output layer.
    pub fn encode_hidden_layers_with_session(
        &self,
        input_ids: &[u32],
        attention_mask: &[bool],
        out_layers: &[usize],
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<(usize, Vec<f32>), String> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        if attention_mask.len() != seq_len {
            return Err(format!(
                "text_encoder: attention_mask length {} != input_ids length {seq_len}",
                attention_mask.len()
            ));
        }
        if out_layers.is_empty() {
            return Err("text_encoder: out_layers must not be empty".to_owned());
        }
        let max_layer = *out_layers.iter().max().unwrap();
        if max_layer > self.layers.len() {
            return Err(format!(
                "text_encoder: requested hidden_states[{max_layer}] exceeds num_hidden_layers={}",
                self.layers.len()
            ));
        }
        if seq_len == 0 {
            return Ok((0, Vec::new()));
        }
        let all_valid = attention_mask.iter().all(|&keep| keep);
        let mask_opt = if all_valid { None } else { Some(attention_mask) };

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

        let mut collected: std::collections::HashMap<usize, Vec<f32>> =
            std::collections::HashMap::with_capacity(out_layers.len());
        let need_layer = |k: usize| out_layers.contains(&k);

        if let Some(s) = session {
            let mut h_dev =
                s.embedding_lookup_dev("text_encoder.embed_tokens", &self.embed_tokens, input_ids)?;
            if let Err(e) = s.layer_done("text_encoder.embed_tokens") {
                s.free_buf(h_dev);
                return Err(e);
            }
            if need_layer(0) {
                collected.insert(0, s.download_f32(&h_dev, seq_len * cfg.hidden_size)?);
            }
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            let rope_key = format!("text_encoder.rope.{seq_len}.{}", cfg.head_dim);

            let mut norm_dev = None;
            let mut q_dev = None;
            let mut k_dev = None;
            let mut v_dev = None;
            let mut attn_dev = None;
            let mut proj_dev = None;
            let mut gate_dev = None;
            let mut up_dev = None;
            let mut inter_dev = None;

            let run = (|| -> Result<(), String> {
                norm_dev = Some(s.scratch_buf("te_norm", seq_len * cfg.hidden_size)?);
                q_dev = Some(s.scratch_buf("te_q", seq_len * q_dim)?);
                k_dev = Some(s.scratch_buf("te_k", seq_len * kv_dim)?);
                v_dev = Some(s.scratch_buf("te_v", seq_len * kv_dim)?);
                attn_dev = Some(s.scratch_buf("te_attn", seq_len * q_dim)?);
                proj_dev = Some(s.scratch_buf("te_proj", seq_len * cfg.hidden_size)?);
                gate_dev = Some(s.scratch_buf("te_gate", seq_len * cfg.intermediate_size)?);
                up_dev = Some(s.scratch_buf("te_up", seq_len * cfg.intermediate_size)?);
                inter_dev = Some(s.scratch_buf("te_inter", seq_len * cfg.intermediate_size)?);
                let norm_dev = norm_dev.as_mut().unwrap();
                let q_dev = q_dev.as_mut().unwrap();
                let k_dev = k_dev.as_mut().unwrap();
                let v_dev = v_dev.as_mut().unwrap();
                let attn_dev = attn_dev.as_mut().unwrap();
                let proj_dev = proj_dev.as_mut().unwrap();
                let gate_dev = gate_dev.as_mut().unwrap();
                let up_dev = up_dev.as_mut().unwrap();
                let inter_dev = inter_dev.as_mut().unwrap();

                for (li, layer) in self.layers[..max_layer].iter().enumerate() {
                    let p = format!("text_encoder.layer.{li}");
                    s.rms_norm_dev(
                        &format!("{p}.input_layernorm"),
                        &layer.input_layernorm,
                        &h_dev,
                        seq_len,
                        cfg.hidden_size,
                        cfg.rms_norm_eps,
                        norm_dev,
                    )?;
                    let (qk, kk, vk) = (
                        format!("{p}.q_proj"),
                        format!("{p}.k_proj"),
                        format!("{p}.v_proj"),
                    );
                    s.linear_group_dev(
                        norm_dev,
                        seq_len,
                        &mut [
                            (qk.as_str(), &layer.q_proj, q_dev),
                            (kk.as_str(), &layer.k_proj, k_dev),
                            (vk.as_str(), &layer.v_proj, v_dev),
                        ],
                    )?;
                    let mut q_normed = s.scratch_buf("te_qn", seq_len * q_dim)?;
                    let mut k_normed = match s.scratch_buf("te_kn", seq_len * kv_dim) {
                        Ok(b) => b,
                        Err(e) => {
                            s.return_scratch("te_qn", q_normed);
                            return Err(e);
                        }
                    };
                    let qk_res = s
                        .rms_norm_dev(
                            &format!("{p}.q_norm"),
                            &layer.q_norm,
                            q_dev,
                            seq_len * cfg.num_attention_heads,
                            cfg.head_dim,
                            cfg.rms_norm_eps,
                            &mut q_normed,
                        )
                        .and_then(|()| {
                            s.rms_norm_dev(
                                &format!("{p}.k_norm"),
                                &layer.k_norm,
                                k_dev,
                                seq_len * cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.rms_norm_eps,
                                &mut k_normed,
                            )
                        });
                    if let Err(e) = qk_res {
                        s.return_scratch("te_qn", q_normed);
                        s.return_scratch("te_kn", k_normed);
                        return Err(e);
                    }
                    std::mem::swap(q_dev, &mut q_normed);
                    std::mem::swap(k_dev, &mut k_normed);
                    s.return_scratch("te_qn", q_normed);
                    s.return_scratch("te_kn", k_normed);

                    s.rope_qk_dev(
                        &rope_key,
                        &cos,
                        &sin,
                        q_dev,
                        k_dev,
                        seq_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        true,
                    )?;
                    s.attn_causal_dev(
                        q_dev,
                        k_dev,
                        v_dev,
                        seq_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        mask_opt,
                        attn_dev,
                    )?;
                    layer
                        .o_proj
                        .forward_dev(&format!("{p}.o_proj"), attn_dev, seq_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, seq_len * cfg.hidden_size, 1.0)?;

                    s.rms_norm_dev(
                        &format!("{p}.post_attention_layernorm"),
                        &layer.post_attention_layernorm,
                        &h_dev,
                        seq_len,
                        cfg.hidden_size,
                        cfg.rms_norm_eps,
                        norm_dev,
                    )?;
                    let (gk, uk) = (format!("{p}.gate_proj"), format!("{p}.up_proj"));
                    s.linear_group_dev(
                        norm_dev,
                        seq_len,
                        &mut [
                            (gk.as_str(), &layer.gate_proj, gate_dev),
                            (uk.as_str(), &layer.up_proj, up_dev),
                        ],
                    )?;
                    s.swiglu_dev(gate_dev, up_dev, seq_len * cfg.intermediate_size, inter_dev)?;
                    layer
                        .down_proj
                        .forward_dev(&format!("{p}.down_proj"), inter_dev, seq_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, seq_len * cfg.hidden_size, 1.0)?;
                    let hs_idx = li + 1;
                    if need_layer(hs_idx) {
                        collected.insert(hs_idx, s.download_f32(&h_dev, seq_len * cfg.hidden_size)?);
                    }
                    s.layer_done(&format!("{p}."))?;
                }
                Ok(())
            })();

            s.free_buf(h_dev);
            if let Some(b) = norm_dev {
                s.return_scratch("te_norm", b);
            }
            if let Some(b) = q_dev {
                s.return_scratch("te_q", b);
            }
            if let Some(b) = k_dev {
                s.return_scratch("te_k", b);
            }
            if let Some(b) = v_dev {
                s.return_scratch("te_v", b);
            }
            if let Some(b) = attn_dev {
                s.return_scratch("te_attn", b);
            }
            if let Some(b) = proj_dev {
                s.return_scratch("te_proj", b);
            }
            if let Some(b) = gate_dev {
                s.return_scratch("te_gate", b);
            }
            if let Some(b) = up_dev {
                s.return_scratch("te_up", b);
            }
            if let Some(b) = inter_dev {
                s.return_scratch("te_inter", b);
            }
            run?;
        } else {
            let mut h = vec![0.0f32; seq_len * cfg.hidden_size];
            for (t, &id) in input_ids.iter().enumerate() {
                let idx = id as usize;
                if idx >= cfg.vocab_size {
                    return Err(format!(
                        "text_encoder: token id {idx} >= vocab_size {}",
                        cfg.vocab_size
                    ));
                }
                self.embed_tokens
                    .row_f32(idx, &mut h[t * cfg.hidden_size..(t + 1) * cfg.hidden_size])?;
            }
            if need_layer(0) {
                collected.insert(0, h.clone());
            }
            for (li, layer) in self.layers[..max_layer].iter().enumerate() {
                let norm1 = rms_norm(&h, seq_len, cfg.hidden_size, Some(&layer.input_layernorm), cfg.rms_norm_eps);
                let mut q = layer.q_proj.forward(&norm1, seq_len)?;
                let mut k = layer.k_proj.forward(&norm1, seq_len)?;
                let v = layer.v_proj.forward(&norm1, seq_len)?;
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
                    mask_opt,
                    true,
                );
                let attn_out = layer.o_proj.forward(&attn, seq_len)?;
                for (dst, a) in h.iter_mut().zip(attn_out.iter()) {
                    *dst += *a;
                }
                let norm2 = rms_norm(
                    &h,
                    seq_len,
                    cfg.hidden_size,
                    Some(&layer.post_attention_layernorm),
                    cfg.rms_norm_eps,
                );
                let mut gate = layer.gate_proj.forward(&norm2, seq_len)?;
                let up = layer.up_proj.forward(&norm2, seq_len)?;
                crate::cpu_elementwise::swiglu(&mut gate, &up);
                let mlp_out = layer.down_proj.forward(&gate, seq_len)?;
                for (dst, m) in h.iter_mut().zip(mlp_out.iter()) {
                    *dst += *m;
                }
                let hs_idx = li + 1;
                if need_layer(hs_idx) {
                    collected.insert(hs_idx, h.clone());
                }
            }
        }

        // Concatenate requested hidden layers per token: [seq_len, out_layers.len() * hidden_size].
        let h_dim = cfg.hidden_size;
        let out_dim = out_layers.len() * h_dim;
        let mut out = vec![0.0f32; seq_len * out_dim];
        for t in 0..seq_len {
            for (li, &k) in out_layers.iter().enumerate() {
                let src = &collected[&k][t * h_dim..(t + 1) * h_dim];
                let dst = &mut out[t * out_dim + li * h_dim..t * out_dim + (li + 1) * h_dim];
                dst.copy_from_slice(src);
            }
        }
        Ok((seq_len, out))
    }
}
