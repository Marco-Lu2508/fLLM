// Copyright 2018 Mesh TensorFlow authors, T5 Authors and HuggingFace Inc. team.
// Ported to pure Rust for fLLM from huggingface/transformers
// `src/transformers/models/t5/modeling_t5.py` (Apache-2.0).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

//! Pure-Rust `T5EncoderModel` (`text_encoder_2/` in FLUX.1 diffusers layout).
//!
//! Consumes and validates EVERY tensor (`shared.weight` or `encoder.embed_tokens.weight`, all
//! encoder blocks including `relative_attention_bias`, and `encoder.final_layer_norm.weight`).
//! Matches `T5Attention`: unscaled dot product (`scaling = 1.0`), relative position bias computed
//! once in block 0 and reused across all layers, and `gated-gelu` (`gelu_tanh(wi_0) * wi_1`).

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::backend::Backend;

use super::loader::{read_json, TensorStore};
use super::ops::{
    gelu_tanh, multihead_attention_bias, rms_norm, BackendSession, DeviceState, DeviceTracker,
    Linear, WeightMatrix,
};
use super::WeightQuant;

#[derive(Debug, Clone)]
pub struct T5EncoderConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub d_kv: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub relative_attention_num_buckets: usize,
    pub relative_attention_max_distance: usize,
    pub layer_norm_epsilon: f32,
    pub is_gated_act: bool,
}

impl T5EncoderConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("text_encoder_2/config.json missing integer '{k}'"))
        };
        let is_gated_act = v.get("is_gated_act").and_then(Value::as_bool).unwrap_or(true);
        if !is_gated_act {
            return Err("text_encoder_2 (T5): only gated-gelu (is_gated_act=true) is supported".to_owned());
        }
        Ok(Self {
            vocab_size: req_u("vocab_size")?,
            d_model: req_u("d_model")?,
            d_ff: req_u("d_ff")?,
            d_kv: req_u("d_kv")?,
            num_heads: req_u("num_heads")?,
            num_layers: req_u("num_layers")?,
            relative_attention_num_buckets: v
                .get("relative_attention_num_buckets")
                .and_then(Value::as_u64)
                .unwrap_or(32) as usize,
            relative_attention_max_distance: v
                .get("relative_attention_max_distance")
                .and_then(Value::as_u64)
                .unwrap_or(128) as usize,
            layer_norm_epsilon: v
                .get("layer_norm_epsilon")
                .and_then(Value::as_f64)
                .unwrap_or(1e-6) as f32,
            is_gated_act,
        })
    }
}

struct T5Block {
    attn_ln: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ffn_ln: Vec<f32>,
    wi_0: Linear,
    wi_1: Linear,
    wo: Linear,
}

/// Pure-Rust `T5EncoderModel` / `UMT5EncoderModel` with strict safetensors validation and device-resident execution.
pub struct T5Encoder {
    pub config: T5EncoderConfig,
    embed_tokens: WeightMatrix,
    /// `[num_buckets, num_heads]` from block 0 (shared across layers for T5).
    rel_attn_bias: Vec<f32>,
    /// Optional per-layer `[num_buckets, num_heads]` tables (non-empty for UMT5).
    layer_rel_attn_bias: Vec<Vec<f32>>,
    blocks: Vec<T5Block>,
    final_ln: Vec<f32>,
    pub tensors_loaded: usize,
}

fn infer_t5_config(
    store: &super::formats::UnifiedTensorStore,
    is_gguf_layout: bool,
) -> Result<T5EncoderConfig, String> {
    let (emb_key, q_key, rel_key, wi0_key, block_prefix, block_suffix) = if is_gguf_layout {
        (
            "token_embd.weight",
            "enc.blk.0.attn_q.weight",
            "enc.blk.0.attn_rel_b.weight",
            "enc.blk.0.ffn_gate.weight",
            "enc.blk",
            "attn_norm.weight",
        )
    } else {
        (
            if store.contains("shared.weight") {
                "shared.weight"
            } else {
                "encoder.embed_tokens.weight"
            },
            "encoder.block.0.layer.0.SelfAttention.q.weight",
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            "encoder.block.0.layer.1.DenseReluDense.wi_0.weight",
            "encoder.block",
            "layer.0.layer_norm.weight",
        )
    };
    let emb = store.shape_of(emb_key).ok_or_else(|| format!("text_encoder_2: missing '{emb_key}'"))?;
    let q = store.shape_of(q_key).ok_or_else(|| format!("text_encoder_2: missing '{q_key}'"))?;
    let rel = store.shape_of(rel_key).ok_or_else(|| format!("text_encoder_2: missing '{rel_key}'"))?;
    let wi0 = store.shape_of(wi0_key).ok_or_else(|| format!("text_encoder_2: missing '{wi0_key}'"))?;
    let vocab_size = emb[0];
    let d_model = emb[1];
    let d_ff = wi0[0];
    let relative_attention_num_buckets = rel[0];
    let num_heads = rel[1];
    let d_kv = q[0] / num_heads;
    let num_layers = store.count_indexed_blocks(block_prefix, block_suffix);
    if num_layers == 0 {
        return Err("text_encoder_2: found 0 T5 encoder blocks".into());
    }
    Ok(T5EncoderConfig {
        vocab_size,
        d_model,
        d_ff,
        d_kv,
        num_heads,
        num_layers,
        relative_attention_num_buckets,
        relative_attention_max_distance: 128,
        layer_norm_epsilon: 1e-6,
        is_gated_act: true,
    })
}

impl T5Encoder {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = T5EncoderConfig::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "text_encoder_2")?;
        let embed_key = if store.contains("shared.weight") {
            "shared.weight"
        } else if store.contains("encoder.embed_tokens.weight") {
            "encoder.embed_tokens.weight"
        } else {
            return Err(
                "text_encoder_2: missing required tensor 'shared.weight' (or 'encoder.embed_tokens.weight')"
                    .to_owned(),
            );
        };
        let embed_quant = if quant == WeightQuant::BF16 {
            WeightQuant::BF16
        } else {
            WeightQuant::F32
        };
        let embed_tokens = store.take_weight_matrix(embed_key, cfg.vocab_size, cfg.d_model, embed_quant)?;
        // Some T5 exports store both `shared.weight` and a tied copy `encoder.embed_tokens.weight`.
        if embed_key == "shared.weight" && store.contains("encoder.embed_tokens.weight") {
            let _ = store.take_weight_matrix(
                "encoder.embed_tokens.weight",
                cfg.vocab_size,
                cfg.d_model,
                embed_quant,
            )?;
        }

        let inner_dim = cfg.num_heads * cfg.d_kv;
        let mut rel_attn_bias = Vec::new();
        let mut layer_rel_attn_bias = Vec::new();
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("encoder.block.{i}");
            let attn_ln = store.take_vec(&format!("{p}.layer.0.layer_norm.weight"), cfg.d_model)?;
            let q = store.take_linear(
                &format!("{p}.layer.0.SelfAttention.q"),
                inner_dim,
                cfg.d_model,
                false,
                quant,
            )?;
            let k = store.take_linear(
                &format!("{p}.layer.0.SelfAttention.k"),
                inner_dim,
                cfg.d_model,
                false,
                quant,
            )?;
            let v = store.take_linear(
                &format!("{p}.layer.0.SelfAttention.v"),
                inner_dim,
                cfg.d_model,
                false,
                quant,
            )?;
            let o = store.take_linear(
                &format!("{p}.layer.0.SelfAttention.o"),
                cfg.d_model,
                inner_dim,
                false,
                quant,
            )?;
            let bias_key = format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight");
            if i == 0 {
                let (_, data) = store.take_f32(
                    &bias_key,
                    Some(&[cfg.relative_attention_num_buckets, cfg.num_heads]),
                )?;
                rel_attn_bias = data;
            } else if store.contains(&bias_key) {
                let (_, data) = store.take_f32(
                    &bias_key,
                    Some(&[cfg.relative_attention_num_buckets, cfg.num_heads]),
                )?;
                if layer_rel_attn_bias.is_empty() {
                    layer_rel_attn_bias.push(rel_attn_bias.clone());
                }
                layer_rel_attn_bias.push(data);
            }
            let ffn_ln = store.take_vec(&format!("{p}.layer.1.layer_norm.weight"), cfg.d_model)?;
            let wi_0 = store.take_linear(
                &format!("{p}.layer.1.DenseReluDense.wi_0"),
                cfg.d_ff,
                cfg.d_model,
                false,
                quant,
            )?;
            let wi_1 = store.take_linear(
                &format!("{p}.layer.1.DenseReluDense.wi_1"),
                cfg.d_ff,
                cfg.d_model,
                false,
                quant,
            )?;
            let wo = store.take_linear(
                &format!("{p}.layer.1.DenseReluDense.wo"),
                cfg.d_model,
                cfg.d_ff,
                false,
                quant,
            )?;
            blocks.push(T5Block {
                attn_ln,
                q,
                k,
                v,
                o,
                ffn_ln,
                wi_0,
                wi_1,
                wo,
            });
        }
        let final_ln = store.take_vec("encoder.final_layer_norm.weight", cfg.d_model)?;
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            embed_tokens,
            rel_attn_bias,
            layer_rel_attn_bias,
            blocks,
            final_ln,
            tensors_loaded,
        })
    }

    /// Loads a `T5EncoderModel` from a single `.safetensors` (FP16/BF16/F32/FP8/scaled FP8, e.g.
    /// `t5xxl_fp8_e4m3fn_scaled.safetensors`) or `city96` `.gguf` file (`token_embd.weight`,
    /// `enc.blk.{i}.*`, `enc.output_norm.weight`). GGUF quantized tensors stay in their native format.
    pub fn load_single_file(
        path: &Path,
        quant: WeightQuant,
        cfg_override: Option<&T5EncoderConfig>,
    ) -> Result<Self, String> {
        let mut store = super::formats::UnifiedTensorStore::open_file(path, "text_encoder_2")?;
        let preserve_native = true;
        let is_gguf_layout = store.contains("token_embd.weight") && store.contains("enc.blk.0.attn_q.weight");
        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_t5_config(&store, is_gguf_layout)?,
        };
        let inner_dim = cfg.num_heads * cfg.d_kv;

        if is_gguf_layout {
            let embed_tokens = store.take_weight_matrix(
                "token_embd.weight",
                cfg.vocab_size,
                cfg.d_model,
                quant,
                preserve_native,
            )?;
            let mut rel_attn_bias = Vec::new();
            let mut layer_rel_attn_bias = Vec::new();
            let mut blocks = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                let p = format!("enc.blk.{i}");
                let attn_ln = store.take_vec(&format!("{p}.attn_norm.weight"), cfg.d_model)?;
                let q = store.take_linear(&format!("{p}.attn_q"), inner_dim, cfg.d_model, false, quant, preserve_native)?;
                let k = store.take_linear(&format!("{p}.attn_k"), inner_dim, cfg.d_model, false, quant, preserve_native)?;
                let v = store.take_linear(&format!("{p}.attn_v"), inner_dim, cfg.d_model, false, quant, preserve_native)?;
                let o = store.take_linear(&format!("{p}.attn_o"), cfg.d_model, inner_dim, false, quant, preserve_native)?;
                let bias_key = format!("{p}.attn_rel_b.weight");
                if i == 0 {
                    let (_, data) = store.take_f32(
                        &bias_key,
                        Some(&[cfg.relative_attention_num_buckets, cfg.num_heads]),
                    )?;
                    rel_attn_bias = data;
                } else if store.contains(&bias_key) {
                    let (_, data) = store.take_f32(
                        &bias_key,
                        Some(&[cfg.relative_attention_num_buckets, cfg.num_heads]),
                    )?;
                    if layer_rel_attn_bias.is_empty() {
                        layer_rel_attn_bias.push(rel_attn_bias.clone());
                    }
                    layer_rel_attn_bias.push(data);
                }
                let ffn_ln = store.take_vec(&format!("{p}.ffn_norm.weight"), cfg.d_model)?;
                let wi_0 = store.take_linear(&format!("{p}.ffn_gate"), cfg.d_ff, cfg.d_model, false, quant, preserve_native)?;
                let wi_1 = store.take_linear(&format!("{p}.ffn_up"), cfg.d_ff, cfg.d_model, false, quant, preserve_native)?;
                let wo = store.take_linear(&format!("{p}.ffn_down"), cfg.d_model, cfg.d_ff, false, quant, preserve_native)?;
                blocks.push(T5Block {
                    attn_ln,
                    q,
                    k,
                    v,
                    o,
                    ffn_ln,
                    wi_0,
                    wi_1,
                    wo,
                });
            }
            let final_ln = store.take_vec("enc.output_norm.weight", cfg.d_model)?;
            let tensors_loaded = store.finish_strict()?;
            return Ok(Self {
                config: cfg,
                embed_tokens,
                rel_attn_bias,
                layer_rel_attn_bias,
                blocks,
                final_ln,
                tensors_loaded,
            });
        }

        let embed_key = if store.contains("shared.weight") {
            "shared.weight"
        } else if store.contains("encoder.embed_tokens.weight") {
            "encoder.embed_tokens.weight"
        } else {
            return Err(format!(
                "text_encoder_2 '{}': missing 'shared.weight', 'encoder.embed_tokens.weight', or GGUF 'token_embd.weight'",
                path.display()
            ));
        };
        let embed_tokens = store.take_weight_matrix(embed_key, cfg.vocab_size, cfg.d_model, quant, preserve_native)?;
        if embed_key == "shared.weight" && store.contains("encoder.embed_tokens.weight") {
            let _ = store.take_weight_matrix(
                "encoder.embed_tokens.weight",
                cfg.vocab_size,
                cfg.d_model,
                quant,
                preserve_native,
            )?;
        }
        let mut rel_attn_bias = Vec::new();
        let mut layer_rel_attn_bias = Vec::new();
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("encoder.block.{i}");
            let attn_ln = store.take_vec(&format!("{p}.layer.0.layer_norm.weight"), cfg.d_model)?;
            let q = store.take_linear(&format!("{p}.layer.0.SelfAttention.q"), inner_dim, cfg.d_model, false, quant, preserve_native)?;
            let k = store.take_linear(&format!("{p}.layer.0.SelfAttention.k"), inner_dim, cfg.d_model, false, quant, preserve_native)?;
            let v = store.take_linear(&format!("{p}.layer.0.SelfAttention.v"), inner_dim, cfg.d_model, false, quant, preserve_native)?;
            let o = store.take_linear(&format!("{p}.layer.0.SelfAttention.o"), cfg.d_model, inner_dim, false, quant, preserve_native)?;
            let bias_key = format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight");
            if i == 0 {
                let (_, data) = store.take_f32(
                    &bias_key,
                    Some(&[cfg.relative_attention_num_buckets, cfg.num_heads]),
                )?;
                rel_attn_bias = data;
            } else if store.contains(&bias_key) {
                let (_, data) = store.take_f32(
                    &bias_key,
                    Some(&[cfg.relative_attention_num_buckets, cfg.num_heads]),
                )?;
                if layer_rel_attn_bias.is_empty() {
                    layer_rel_attn_bias.push(rel_attn_bias.clone());
                }
                layer_rel_attn_bias.push(data);
            }
            let ffn_ln = store.take_vec(&format!("{p}.layer.1.layer_norm.weight"), cfg.d_model)?;
            let wi_0 = store.take_linear(&format!("{p}.layer.1.DenseReluDense.wi_0"), cfg.d_ff, cfg.d_model, false, quant, preserve_native)?;
            let wi_1 = store.take_linear(&format!("{p}.layer.1.DenseReluDense.wi_1"), cfg.d_ff, cfg.d_model, false, quant, preserve_native)?;
            let wo = store.take_linear(&format!("{p}.layer.1.DenseReluDense.wo"), cfg.d_model, cfg.d_ff, false, quant, preserve_native)?;
            blocks.push(T5Block {
                attn_ln,
                q,
                k,
                v,
                o,
                ffn_ln,
                wi_0,
                wi_1,
                wo,
            });
        }
        let final_ln = store.take_vec("encoder.final_layer_norm.weight", cfg.d_model)?;
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            embed_tokens,
            rel_attn_bias,
            layer_rel_attn_bias,
            blocks,
            final_ln,
            tensors_loaded,
        })
    }

    pub fn release_host_weights(&self) -> usize {
        let mut freed = self.embed_tokens.release_host();
        for b in &self.blocks {
            freed += b.q.weight.release_host()
                + b.k.weight.release_host()
                + b.v.weight.release_host()
                + b.o.weight.release_host()
                + b.wi_0.weight.release_host()
                + b.wi_1.weight.release_host()
                + b.wo.weight.release_host();
        }
        freed
    }

    pub fn is_host_released(&self) -> bool {
        self.embed_tokens.is_host_released()
            && self.blocks.iter().all(|b| {
                b.q.weight.is_host_released()
                    && b.wi_0.weight.is_host_released()
                    && b.wo.weight.is_host_released()
            })
    }

    /// Computes bidirectional T5 relative position bucket matching `T5Attention._relative_position_bucket`.
    fn relative_position_bucket(rel_pos: i64, num_buckets: usize, max_distance: usize) -> usize {
        let half = (num_buckets / 2) as i64;
        let mut bucket = if rel_pos > 0 { half } else { 0 };
        let abs_pos = rel_pos.abs();
        let max_exact = half / 2;
        if abs_pos < max_exact {
            bucket += abs_pos;
        } else {
            let max_d = max_distance as f64;
            let me = max_exact as f64;
            let scaled = me + ((abs_pos as f64) / me).ln() / (max_d / me).ln() * ((half - max_exact) as f64);
            let idx = (scaled as i64).min(half - 1);
            bucket += idx;
        }
        bucket as usize
    }

    /// Builds `[num_heads, seq_len, seq_len]` additive attention bias from a `[num_buckets, num_heads]` table.
    fn compute_position_bias_from(&self, table: &[f32], seq_len: usize) -> Vec<f32> {
        let heads = self.config.num_heads;
        let nb = self.config.relative_attention_num_buckets;
        let md = self.config.relative_attention_max_distance;
        let mut bias = vec![0.0f32; heads * seq_len * seq_len];
        for q in 0..seq_len {
            for k in 0..seq_len {
                let rel = (k as i64) - (q as i64);
                let bucket = Self::relative_position_bucket(rel, nb, md);
                let row = &table[bucket * heads..(bucket + 1) * heads];
                for (h, &val) in row.iter().enumerate() {
                    bias[(h * seq_len + q) * seq_len + k] = val;
                }
            }
        }
        bias
    }

    fn compute_position_bias(&self, seq_len: usize) -> Vec<f32> {
        self.compute_position_bias_from(&self.rel_attn_bias, seq_len)
    }

    pub fn is_umt5(&self) -> bool {
        !self.layer_rel_attn_bias.is_empty()
    }

    pub fn encode(
        &self,
        input_ids: &[u32],
        backend: Option<&Arc<dyn Backend>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<Vec<f32>, String> {
        let mut dev = match backend {
            Some(b) => Some(DeviceState::open(Arc::clone(b), "device")?),
            None => None,
        };
        let mut session = dev.as_mut().map(|s| BackendSession::new(s, tracker));
        self.encode_with_session(input_ids, session.as_mut())
    }

    /// Encodes `input_ids` with a trailing `attention_mask` matching `WanPipeline._get_t5_prompt_embeds`:
    /// trims trailing padding so padded tokens do not attend, runs on valid tokens, and zero-pads back
    /// to `[input_ids.len(), d_model]`.
    pub fn encode_masked_with_session(
        &self,
        input_ids: &[u32],
        attention_mask: &[bool],
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<Vec<f32>, String> {
        let full_len = input_ids.len();
        if attention_mask.len() != full_len {
            return Err(format!(
                "UMT5: attention_mask length {} != input_ids length {full_len}",
                attention_mask.len()
            ));
        }
        let d = self.config.d_model;
        let active_len = attention_mask.iter().rposition(|&keep| keep).map_or(0, |i| i + 1);
        if active_len == 0 {
            return Ok(vec![0.0f32; full_len * d]);
        }
        let valid = self.encode_with_session(&input_ids[..active_len], session)?;
        if active_len == full_len {
            return Ok(valid);
        }
        let mut out = vec![0.0f32; full_len * d];
        out[..active_len * d].copy_from_slice(&valid);
        Ok(out)
    }

    /// Returns T5 / UMT5 encoder hidden states `[seq_len, d_model]`.
    /// On device: 0 float uploads, 1 download at the end (relative position bias is cached once).
    pub fn encode_with_session(
        &self,
        input_ids: &[u32],
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        let d = cfg.d_model;
        let inner = cfg.num_heads * cfg.d_kv;
        let per_layer = self.is_umt5();

        if let Some(s) = session {
            let shared_bias_key = format!("text_encoder_2.rel_bias.{seq_len}");
            let shared_bias_host = if !per_layer && !s.has_vec(&shared_bias_key) {
                self.compute_position_bias(seq_len)
            } else {
                Vec::new()
            };
            let mut h_dev =
                s.embedding_lookup_dev("text_encoder_2.embed_tokens", &self.embed_tokens, input_ids)?;
            if let Err(e) = s.layer_done("text_encoder_2.embed_tokens") {
                s.free_buf(h_dev);
                return Err(e);
            }
            let mut norm_dev = None;
            let mut q_dev = None;
            let mut k_dev = None;
            let mut v_dev = None;
            let mut attn_dev = None;
            let mut proj_dev = None;
            let mut wi0_dev = None;
            let mut wi1_dev = None;
            let mut inter_dev = None;

            let run = (|| -> Result<Vec<f32>, String> {
                norm_dev = Some(s.scratch_buf("t5_norm", seq_len * d)?);
                q_dev = Some(s.scratch_buf("t5_q", seq_len * inner)?);
                k_dev = Some(s.scratch_buf("t5_k", seq_len * inner)?);
                v_dev = Some(s.scratch_buf("t5_v", seq_len * inner)?);
                attn_dev = Some(s.scratch_buf("t5_attn", seq_len * inner)?);
                proj_dev = Some(s.scratch_buf("t5_proj", seq_len * d)?);
                wi0_dev = Some(s.scratch_buf("t5_wi0", seq_len * cfg.d_ff)?);
                wi1_dev = Some(s.scratch_buf("t5_wi1", seq_len * cfg.d_ff)?);
                inter_dev = Some(s.scratch_buf("t5_inter", seq_len * cfg.d_ff)?);
                let norm_dev = norm_dev.as_mut().unwrap();
                let q_dev = q_dev.as_mut().unwrap();
                let k_dev = k_dev.as_mut().unwrap();
                let v_dev = v_dev.as_mut().unwrap();
                let attn_dev = attn_dev.as_mut().unwrap();
                let proj_dev = proj_dev.as_mut().unwrap();
                let wi0_dev = wi0_dev.as_mut().unwrap();
                let wi1_dev = wi1_dev.as_mut().unwrap();
                let inter_dev = inter_dev.as_mut().unwrap();

                if !shared_bias_host.is_empty() {
                    s.ensure_vec(&shared_bias_key, &shared_bias_host)?;
                }
                for (li, b) in self.blocks.iter().enumerate() {
                    let p = format!("text_encoder_2.block.{li}");
                    s.rms_norm_dev(
                        &format!("{p}.attn_ln"),
                        &b.attn_ln,
                        &h_dev,
                        seq_len,
                        d,
                        cfg.layer_norm_epsilon,
                        norm_dev,
                    )?;
                    let (qk, kk, vk) = (format!("{p}.q"), format!("{p}.k"), format!("{p}.v"));
                    s.linear_group_dev(
                        norm_dev,
                        seq_len,
                        &mut [
                            (qk.as_str(), &b.q, q_dev),
                            (kk.as_str(), &b.k, k_dev),
                            (vk.as_str(), &b.v, v_dev),
                        ],
                    )?;
                    let (bias_key, bias_host) = if per_layer {
                        let k = format!("text_encoder_2.rel_bias.l{li}.{seq_len}");
                        let h = if s.has_vec(&k) {
                            Vec::new()
                        } else {
                            let tbl = self.layer_rel_attn_bias.get(li).unwrap_or(&self.rel_attn_bias);
                            self.compute_position_bias_from(tbl, seq_len)
                        };
                        if !h.is_empty() {
                            s.ensure_vec(&k, &h)?;
                        }
                        (k, h)
                    } else {
                        (shared_bias_key.clone(), shared_bias_host.clone())
                    };
                    // T5Attention / UMT5Attention use unscaled dot products (`scaling = 1.0`).
                    s.attn_bias_dev(
                        &bias_key,
                        &bias_host,
                        q_dev,
                        k_dev,
                        v_dev,
                        seq_len,
                        cfg.num_heads,
                        cfg.num_heads,
                        cfg.d_kv,
                        1.0,
                        attn_dev,
                    )?;
                    b.o.forward_dev(&format!("{p}.o"), attn_dev, seq_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, seq_len * d, 1.0)?;

                    s.rms_norm_dev(
                        &format!("{p}.ffn_ln"),
                        &b.ffn_ln,
                        &h_dev,
                        seq_len,
                        d,
                        cfg.layer_norm_epsilon,
                        norm_dev,
                    )?;
                    let (w0k, w1k) = (format!("{p}.wi_0"), format!("{p}.wi_1"));
                    s.linear_group_dev(
                        norm_dev,
                        seq_len,
                        &mut [
                            (w0k.as_str(), &b.wi_0, wi0_dev),
                            (w1k.as_str(), &b.wi_1, wi1_dev),
                        ],
                    )?;
                    s.geglu_dev(wi0_dev, wi1_dev, seq_len * cfg.d_ff, inter_dev)?;
                    b.wo.forward_dev(&format!("{p}.wo"), inter_dev, seq_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, seq_len * d, 1.0)?;
                    s.layer_done(&format!("{p}."))?;
                }
                s.rms_norm_dev(
                    "text_encoder_2.final_ln",
                    &self.final_ln,
                    &h_dev,
                    seq_len,
                    d,
                    cfg.layer_norm_epsilon,
                    norm_dev,
                )?;
                s.download_f32(norm_dev, seq_len * d)
            })();

            s.free_buf(h_dev);
            if let Some(b) = norm_dev {
                s.return_scratch("t5_norm", b);
            }
            if let Some(b) = q_dev {
                s.return_scratch("t5_q", b);
            }
            if let Some(b) = k_dev {
                s.return_scratch("t5_k", b);
            }
            if let Some(b) = v_dev {
                s.return_scratch("t5_v", b);
            }
            if let Some(b) = attn_dev {
                s.return_scratch("t5_attn", b);
            }
            if let Some(b) = proj_dev {
                s.return_scratch("t5_proj", b);
            }
            if let Some(b) = wi0_dev {
                s.return_scratch("t5_wi0", b);
            }
            if let Some(b) = wi1_dev {
                s.return_scratch("t5_wi1", b);
            }
            if let Some(b) = inter_dev {
                s.return_scratch("t5_inter", b);
            }
            return run;
        }

        // Pure CPU reference path.
        let shared_bias = if per_layer {
            Vec::new()
        } else {
            self.compute_position_bias(seq_len)
        };
        let mut h = vec![0.0f32; seq_len * d];
        for (t, &id) in input_ids.iter().enumerate() {
            if (id as usize) >= cfg.vocab_size {
                return Err(format!(
                    "text_encoder_2 (T5): token id {id} >= vocab_size {}",
                    cfg.vocab_size
                ));
            }
            self.embed_tokens
                .row_f32(id as usize, &mut h[t * d..(t + 1) * d])?;
        }
        for (li, b) in self.blocks.iter().enumerate() {
            let bias_owned;
            let bias = if per_layer {
                let tbl = self.layer_rel_attn_bias.get(li).unwrap_or(&self.rel_attn_bias);
                bias_owned = self.compute_position_bias_from(tbl, seq_len);
                &bias_owned
            } else {
                &shared_bias
            };
            let n1 = rms_norm(&h, seq_len, d, Some(&b.attn_ln), cfg.layer_norm_epsilon);
            let q = b.q.forward(&n1, seq_len)?;
            let k = b.k.forward(&n1, seq_len)?;
            let v = b.v.forward(&n1, seq_len)?;
            let attn = multihead_attention_bias(
                &q,
                &k,
                &v,
                bias,
                seq_len,
                cfg.num_heads,
                cfg.num_heads,
                cfg.d_kv,
                1.0,
            );
            let ao = b.o.forward(&attn, seq_len)?;
            for (dst, &a) in h.iter_mut().zip(ao.iter()) {
                *dst += a;
            }

            let n2 = rms_norm(&h, seq_len, d, Some(&b.ffn_ln), cfg.layer_norm_epsilon);
            let wi0 = b.wi_0.forward(&n2, seq_len)?;
            let wi1 = b.wi_1.forward(&n2, seq_len)?;
            let gated: Vec<f32> = wi0
                .iter()
                .zip(wi1.iter())
                .map(|(&g, &u)| gelu_tanh(g) * u)
                .collect();
            let fo = b.wo.forward(&gated, seq_len)?;
            for (dst, &fv) in h.iter_mut().zip(fo.iter()) {
                *dst += fv;
            }
        }
        Ok(rms_norm(
            &h,
            seq_len,
            d,
            Some(&self.final_ln),
            cfg.layer_norm_epsilon,
        ))
    }
}
