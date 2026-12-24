// Copyright 2024 The HuggingFace Team. All rights reserved.
// Ported to pure Rust for fLLM from huggingface/transformers
// `src/transformers/models/clip/modeling_clip.py` (Apache-2.0).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

//! Pure-Rust `CLIPTextModel` encoder (`text_encoder/` in FLUX.1 diffusers layout).
//!
//! Consumes and validates EVERY tensor (`text_model.embeddings.*`, all encoder layers, and
//! `text_model.final_layer_norm.*`). Computes causal self-attention with `quick_gelu` and
//! returns the pooled EOS representation matching `CLIPTextModel.forward`.

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::backend::Backend;

use super::loader::{read_json, TensorStore};
use super::ops::{
    layer_norm_affine, multihead_attention, quick_gelu, BackendSession, DeviceState, DeviceTracker,
    Linear, WeightMatrix,
};
use super::WeightQuant;

#[derive(Debug, Clone)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub eos_token_id: u32,
    pub hidden_act: String,
}

impl ClipTextConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("text_encoder/config.json missing integer '{k}'"))
        };
        Ok(Self {
            vocab_size: req_u("vocab_size")?,
            hidden_size: req_u("hidden_size")?,
            intermediate_size: req_u("intermediate_size")?,
            num_hidden_layers: req_u("num_hidden_layers")?,
            num_attention_heads: req_u("num_attention_heads")?,
            max_position_embeddings: req_u("max_position_embeddings")?,
            layer_norm_eps: v.get("layer_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            eos_token_id: v.get("eos_token_id").and_then(Value::as_u64).unwrap_or(2) as u32,
            hidden_act: v
                .get("hidden_act")
                .and_then(Value::as_str)
                .unwrap_or("quick_gelu")
                .to_owned(),
        })
    }
}

struct ClipLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
}

/// Pure-Rust `CLIPTextModel` with strict safetensors validation and device-resident execution.
pub struct ClipTextEncoder {
    pub config: ClipTextConfig,
    token_embedding: WeightMatrix,
    position_embedding: WeightMatrix,
    layers: Vec<ClipLayer>,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
    text_projection: Option<Linear>,
    pub tensors_loaded: usize,
}

fn infer_clip_config(
    store: &super::formats::UnifiedTensorStore,
    root_prefix: &str,
) -> Result<ClipTextConfig, String> {
    let tok_emb = store
        .shape_of(&format!("{root_prefix}embeddings.token_embedding.weight"))
        .ok_or("text_encoder (CLIP): missing token_embedding.weight")?;
    let pos_emb = store
        .shape_of(&format!("{root_prefix}embeddings.position_embedding.weight"))
        .ok_or("text_encoder (CLIP): missing position_embedding.weight")?;
    let fc1 = store
        .shape_of(&format!("{root_prefix}encoder.layers.0.mlp.fc1.weight"))
        .ok_or("text_encoder (CLIP): missing encoder.layers.0.mlp.fc1.weight")?;
    let vocab_size = tok_emb[0];
    let hidden_size = tok_emb[1];
    let max_position_embeddings = pos_emb[0];
    let intermediate_size = fc1[0];
    let layer_prefix = format!("{root_prefix}encoder.layers");
    let num_hidden_layers = store.count_indexed_blocks(&layer_prefix, "layer_norm1.weight");
    if num_hidden_layers == 0 {
        return Err("text_encoder (CLIP): found 0 encoder layers".into());
    }
    let num_attention_heads = if hidden_size.is_multiple_of(64) {
        hidden_size / 64
    } else if hidden_size.is_multiple_of(16) {
        hidden_size / 16
    } else {
        1
    };
    Ok(ClipTextConfig {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        max_position_embeddings,
        layer_norm_eps: 1e-5,
        eos_token_id: 49407,
        // (CLIP-L of OpenAI, or the OpenCLIP bigG of SDXL)
        hidden_act: if hidden_size == 1280 { "gelu" } else { "quick_gelu" }.to_owned(),
    })
}

impl ClipTextEncoder {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = ClipTextConfig::from_json(&read_json(&dir.join("config.json"))?)?;
        if cfg.hidden_act != "quick_gelu" && cfg.hidden_act != "gelu_pytorch_tanh" && cfg.hidden_act != "gelu" {
            return Err(format!(
                "text_encoder (CLIP): unsupported hidden_act '{}'",
                cfg.hidden_act
            ));
        }
        let mut store = TensorStore::open_component(dir, "text_encoder")?;
        let root_prefix = if store.contains("text_model.embeddings.token_embedding.weight") {
            "text_model."
        } else if store.contains("embeddings.token_embedding.weight") {
            ""
        } else {
            return Err(
                "text_encoder: missing required tensor 'text_model.embeddings.token_embedding.weight' (or 'embeddings.token_embedding.weight')"
                    .to_owned(),
            );
        };
        let d = cfg.hidden_size;
        let embed_quant = if quant == WeightQuant::BF16 {
            WeightQuant::BF16
        } else {
            WeightQuant::F32
        };
        let token_embedding = store.take_weight_matrix(
            &format!("{root_prefix}embeddings.token_embedding.weight"),
            cfg.vocab_size,
            d,
            embed_quant,
        )?;
        let position_embedding = store.take_weight_matrix(
            &format!("{root_prefix}embeddings.position_embedding.weight"),
            cfg.max_position_embeddings,
            d,
            embed_quant,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root_prefix}encoder.layers.{i}");
            layers.push(ClipLayer {
                ln1_w: store.take_vec(&format!("{p}.layer_norm1.weight"), d)?,
                ln1_b: store.take_vec(&format!("{p}.layer_norm1.bias"), d)?,
                q_proj: store.take_linear(&format!("{p}.self_attn.q_proj"), d, d, true, quant)?,
                k_proj: store.take_linear(&format!("{p}.self_attn.k_proj"), d, d, true, quant)?,
                v_proj: store.take_linear(&format!("{p}.self_attn.v_proj"), d, d, true, quant)?,
                out_proj: store.take_linear(&format!("{p}.self_attn.out_proj"), d, d, true, quant)?,
                ln2_w: store.take_vec(&format!("{p}.layer_norm2.weight"), d)?,
                ln2_b: store.take_vec(&format!("{p}.layer_norm2.bias"), d)?,
                fc1: store.take_linear(
                    &format!("{p}.mlp.fc1"),
                    cfg.intermediate_size,
                    d,
                    true,
                    quant,
                )?,
                fc2: store.take_linear(
                    &format!("{p}.mlp.fc2"),
                    d,
                    cfg.intermediate_size,
                    true,
                    quant,
                )?,
            });
        }
        let final_ln_w = store.take_vec(&format!("{root_prefix}final_layer_norm.weight"), d)?;
        let final_ln_b = store.take_vec(&format!("{root_prefix}final_layer_norm.bias"), d)?;
        // Some older CLIP exports include a constant `position_ids` buffer.
        let pos_ids_key = format!("{root_prefix}embeddings.position_ids");
        if store.contains(&pos_ids_key) {
            let _ = store.take_raw(&pos_ids_key, None)?;
        }
        let text_projection = if store.contains("text_projection.weight") {
            let w = store.take_weight_matrix("text_projection.weight", d, d, quant)?;
            Some(Linear { weight: w, bias: None })
        } else {
            None
        };
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
            text_projection,
            tensors_loaded,
        })
    }

    /// Loads a `CLIPTextModel` from a single `.safetensors` (e.g. `clip_l.safetensors`) or `.gguf` file.
    pub fn load_single_file(
        path: &Path,
        quant: WeightQuant,
        cfg_override: Option<&ClipTextConfig>,
    ) -> Result<Self, String> {
        let mut store = super::formats::UnifiedTensorStore::open_file(path, "text_encoder")?;
        let preserve_native = true;
        let root_prefix = if store.contains("text_model.embeddings.token_embedding.weight") {
            "text_model."
        } else if store.contains("embeddings.token_embedding.weight") {
            ""
        } else {
            return Err(format!(
                "text_encoder (CLIP) '{}': missing 'text_model.embeddings.token_embedding.weight'",
                path.display()
            ));
        };
        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_clip_config(&store, root_prefix)?,
        };
        let d = cfg.hidden_size;
        let token_embedding = store.take_weight_matrix(
            &format!("{root_prefix}embeddings.token_embedding.weight"),
            cfg.vocab_size,
            d,
            quant,
            preserve_native,
        )?;
        let position_embedding = store.take_weight_matrix(
            &format!("{root_prefix}embeddings.position_embedding.weight"),
            cfg.max_position_embeddings,
            d,
            quant,
            preserve_native,
        )?;
        let _ = store.remove_optional(&format!("{root_prefix}embeddings.position_ids"));
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root_prefix}encoder.layers.{i}");
            layers.push(ClipLayer {
                ln1_w: store.take_vec(&format!("{p}.layer_norm1.weight"), d)?,
                ln1_b: store.take_vec(&format!("{p}.layer_norm1.bias"), d)?,
                q_proj: store.take_linear(&format!("{p}.self_attn.q_proj"), d, d, true, quant, preserve_native)?,
                k_proj: store.take_linear(&format!("{p}.self_attn.k_proj"), d, d, true, quant, preserve_native)?,
                v_proj: store.take_linear(&format!("{p}.self_attn.v_proj"), d, d, true, quant, preserve_native)?,
                out_proj: store.take_linear(&format!("{p}.self_attn.out_proj"), d, d, true, quant, preserve_native)?,
                ln2_w: store.take_vec(&format!("{p}.layer_norm2.weight"), d)?,
                ln2_b: store.take_vec(&format!("{p}.layer_norm2.bias"), d)?,
                fc1: store.take_linear(&format!("{p}.mlp.fc1"), cfg.intermediate_size, d, true, quant, preserve_native)?,
                fc2: store.take_linear(&format!("{p}.mlp.fc2"), d, cfg.intermediate_size, true, quant, preserve_native)?,
            });
        }
        let final_ln_w = store.take_vec(&format!("{root_prefix}final_layer_norm.weight"), d)?;
        let final_ln_b = store.take_vec(&format!("{root_prefix}final_layer_norm.bias"), d)?;
        let text_projection = if store.contains("text_projection.weight") {
            let w = store.take_weight_matrix("text_projection.weight", d, d, quant, preserve_native)?;
            Some(Linear { weight: w, bias: None })
        } else {
            None
        };
        let _ = store.remove_optional("logit_scale");
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
            text_projection,
            tensors_loaded,
        })
    }

    /// Consumes an HF-layout CLIP encoder stored inside an SDXL LDM checkpoint at `prefix`
    /// (e.g. `conditioner.embedders.0.transformer.text_model.`).
    pub fn load_ldm_hf(
        store: &mut super::formats::UnifiedTensorStore,
        prefix: &str,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Self, String> {
        let cfg = infer_clip_config(store, prefix)?;
        let d = cfg.hidden_size;
        let token_embedding = store.take_weight_matrix(
            &format!("{prefix}embeddings.token_embedding.weight"),
            cfg.vocab_size,
            d,
            quant,
            preserve_native,
        )?;
        let position_embedding = store.take_weight_matrix(
            &format!("{prefix}embeddings.position_embedding.weight"),
            cfg.max_position_embeddings,
            d,
            quant,
            preserve_native,
        )?;
        let _ = store.remove_optional(&format!("{prefix}embeddings.position_ids"));
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{prefix}encoder.layers.{i}");
            layers.push(ClipLayer {
                ln1_w: store.take_vec(&format!("{p}.layer_norm1.weight"), d)?,
                ln1_b: store.take_vec(&format!("{p}.layer_norm1.bias"), d)?,
                q_proj: store.take_linear(&format!("{p}.self_attn.q_proj"), d, d, true, quant, preserve_native)?,
                k_proj: store.take_linear(&format!("{p}.self_attn.k_proj"), d, d, true, quant, preserve_native)?,
                v_proj: store.take_linear(&format!("{p}.self_attn.v_proj"), d, d, true, quant, preserve_native)?,
                out_proj: store.take_linear(&format!("{p}.self_attn.out_proj"), d, d, true, quant, preserve_native)?,
                ln2_w: store.take_vec(&format!("{p}.layer_norm2.weight"), d)?,
                ln2_b: store.take_vec(&format!("{p}.layer_norm2.bias"), d)?,
                fc1: store.take_linear(&format!("{p}.mlp.fc1"), cfg.intermediate_size, d, true, quant, preserve_native)?,
                fc2: store.take_linear(&format!("{p}.mlp.fc2"), d, cfg.intermediate_size, true, quant, preserve_native)?,
            });
        }
        let final_ln_w = store.take_vec(&format!("{prefix}final_layer_norm.weight"), d)?;
        let final_ln_b = store.take_vec(&format!("{prefix}final_layer_norm.bias"), d)?;
        Ok(Self {
            config: cfg,
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
            text_projection: None,
            tensors_loaded: 0,
        })
    }

    /// Consumes an OpenCLIP encoder stored inside an SDXL LDM checkpoint at `prefix`
    /// (e.g. `conditioner.embedders.1.model.`), transposing `text_projection` to match
    /// `transformers` `CLIPTextModelWithProjection`.
    pub fn load_ldm_openclip(
        store: &mut super::formats::UnifiedTensorStore,
        prefix: &str,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Self, String> {
        let tok_emb = store
            .shape_of(&format!("{prefix}token_embedding.weight"))
            .ok_or("OpenCLIP: missing token_embedding.weight")?;
        let pos_emb = store
            .shape_of(&format!("{prefix}positional_embedding"))
            .ok_or("OpenCLIP: missing positional_embedding")?;
        let fc1 = store
            .shape_of(&format!("{prefix}transformer.resblocks.0.mlp.c_fc.weight"))
            .ok_or("OpenCLIP: missing transformer.resblocks.0.mlp.c_fc.weight")?;
        let vocab_size = tok_emb[0];
        let d = tok_emb[1];
        let max_position_embeddings = pos_emb[0];
        let intermediate_size = fc1[0];
        let num_hidden_layers =
            store.count_indexed_blocks(&format!("{prefix}transformer.resblocks"), "ln_1.weight");
        if num_hidden_layers == 0 {
            return Err("OpenCLIP: found 0 transformer resblocks".to_owned());
        }
        let num_attention_heads = if d.is_multiple_of(64) {
            d / 64
        } else if d.is_multiple_of(16) {
            d / 16
        } else {
            1
        };
        let cfg = ClipTextConfig {
            vocab_size,
            hidden_size: d,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            max_position_embeddings,
            layer_norm_eps: 1e-5,
            eos_token_id: 2,
            hidden_act: "gelu".to_owned(),
        };
        let token_embedding = store.take_weight_matrix(
            &format!("{prefix}token_embedding.weight"),
            vocab_size,
            d,
            quant,
            preserve_native,
        )?;
        let position_embedding = store.take_weight_matrix(
            &format!("{prefix}positional_embedding"),
            max_position_embeddings,
            d,
            quant,
            preserve_native,
        )?;
        let mut layers = Vec::with_capacity(num_hidden_layers);
        for i in 0..num_hidden_layers {
            let p = format!("{prefix}transformer.resblocks.{i}");
            let in_w = store.take_weight_matrix(
                &format!("{p}.attn.in_proj_weight"),
                3 * d,
                d,
                quant,
                preserve_native,
            )?;
            let in_b = store.take_vec(&format!("{p}.attn.in_proj_bias"), 3 * d)?;
            let q_proj = Linear {
                weight: in_w.slice_rows(&format!("{p}.attn.q_proj"), 0, d)?,
                bias: Some(in_b[0..d].to_vec()),
            };
            let k_proj = Linear {
                weight: in_w.slice_rows(&format!("{p}.attn.k_proj"), d, d)?,
                bias: Some(in_b[d..2 * d].to_vec()),
            };
            let v_proj = Linear {
                weight: in_w.slice_rows(&format!("{p}.attn.v_proj"), 2 * d, d)?,
                bias: Some(in_b[2 * d..3 * d].to_vec()),
            };
            layers.push(ClipLayer {
                ln1_w: store.take_vec(&format!("{p}.ln_1.weight"), d)?,
                ln1_b: store.take_vec(&format!("{p}.ln_1.bias"), d)?,
                q_proj,
                k_proj,
                v_proj,
                out_proj: store.take_linear(&format!("{p}.attn.out_proj"), d, d, true, quant, preserve_native)?,
                ln2_w: store.take_vec(&format!("{p}.ln_2.weight"), d)?,
                ln2_b: store.take_vec(&format!("{p}.ln_2.bias"), d)?,
                fc1: store.take_linear(&format!("{p}.mlp.c_fc"), intermediate_size, d, true, quant, preserve_native)?,
                fc2: store.take_linear(&format!("{p}.mlp.c_proj"), d, intermediate_size, true, quant, preserve_native)?,
            });
        }
        let final_ln_w = store.take_vec(&format!("{prefix}ln_final.weight"), d)?;
        let final_ln_b = store.take_vec(&format!("{prefix}ln_final.bias"), d)?;
        // OpenCLIP stores `text_projection` transposed [in, out] relative to HF Linear [out, in].
        let (_, tp_raw) = store.take_f32(&format!("{prefix}text_projection"), Some(&[d, d]))?;
        let mut tp_t = vec![0.0f32; d * d];
        for r in 0..d {
            for c in 0..d {
                tp_t[c * d + r] = tp_raw[r * d + c];
            }
        }
        let text_projection = Some(Linear {
            weight: WeightMatrix::from_f32("text_projection.weight", tp_t, d, d, quant),
            bias: None,
        });
        let _ = store.remove_optional(&format!("{prefix}logit_scale"));
        Ok(Self {
            config: cfg,
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
            text_projection,
            tensors_loaded: 0,
        })
    }

    pub fn release_host_weights(&self) -> usize {
        let mut freed = self.token_embedding.release_host() + self.position_embedding.release_host();
        if let Some(tp) = &self.text_projection {
            freed += tp.weight.release_host();
        }
        for l in &self.layers {
            freed += l.q_proj.weight.release_host()
                + l.k_proj.weight.release_host()
                + l.v_proj.weight.release_host()
                + l.out_proj.weight.release_host()
                + l.fc1.weight.release_host()
                + l.fc2.weight.release_host();
        }
        freed
    }

    pub fn is_host_released(&self) -> bool {
        self.token_embedding.is_host_released()
            && self.position_embedding.is_host_released()
            && self.layers.iter().all(|l| {
                l.q_proj.weight.is_host_released()
                    && l.fc1.weight.is_host_released()
                    && l.fc2.weight.is_host_released()
            })
    }

    fn pooled_index(&self, input_ids: &[u32]) -> usize {
        if self.config.eos_token_id == 2 {
            // Matches transformers CLIPTextModel: argmax(input_ids) when eos_token_id == 2.
            let mut best_i = 0usize;
            let mut best_v = input_ids[0];
            for (i, &id) in input_ids.iter().enumerate().skip(1) {
                if id > best_v {
                    best_v = id;
                    best_i = i;
                }
            }
            best_i
        } else {
            input_ids
                .iter()
                .position(|&id| id == self.config.eos_token_id)
                .unwrap_or(0)
        }
    }

    pub fn encode_pooled(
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
        self.encode_pooled_with_session(input_ids, session.as_mut())
    }

    /// Returns pooled CLIP text embedding `[hidden_size]`.
    /// On device: 0 float uploads, 1 download of `hidden_size` floats.
    pub fn encode_pooled_with_session(
        &self,
        input_ids: &[u32],
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > cfg.max_position_embeddings {
            return Err(format!(
                "text_encoder (CLIP): invalid seq_len {seq_len} (max {})",
                cfg.max_position_embeddings
            ));
        }
        let d = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = d / heads;
        let pool_idx = self.pooled_index(input_ids);
        let pos_ids: Vec<u32> = (0..seq_len as u32).collect();

        if let Some(s) = session {
            let mut h_dev =
                s.embedding_lookup_dev("text_encoder.token_embedding", &self.token_embedding, input_ids)?;
            let pos_dev = match s.embedding_lookup_dev(
                "text_encoder.position_embedding",
                &self.position_embedding,
                &pos_ids,
            ) {
                Ok(p) => p,
                Err(e) => {
                    s.free_buf(h_dev);
                    return Err(e);
                }
            };
            let add_res = s.residual_add_dev(&mut h_dev, &pos_dev, seq_len * d, 1.0);
            s.free_buf(pos_dev);
            if let Err(e) = add_res {
                s.free_buf(h_dev);
                return Err(e);
            }

            let mut norm_dev = None;
            let mut q_dev = None;
            let mut k_dev = None;
            let mut v_dev = None;
            let mut attn_dev = None;
            let mut proj_dev = None;
            let mut mlp_dev = None;
            let mut act_dev = None;
            let mut pooled_dev = None;

            let run = (|| -> Result<Vec<f32>, String> {
                norm_dev = Some(s.scratch_buf("clip_norm", seq_len * d)?);
                q_dev = Some(s.scratch_buf("clip_q", seq_len * d)?);
                k_dev = Some(s.scratch_buf("clip_k", seq_len * d)?);
                v_dev = Some(s.scratch_buf("clip_v", seq_len * d)?);
                attn_dev = Some(s.scratch_buf("clip_attn", seq_len * d)?);
                proj_dev = Some(s.scratch_buf("clip_proj", seq_len * d)?);
                mlp_dev = Some(s.scratch_buf("clip_mlp", seq_len * cfg.intermediate_size)?);
                act_dev = Some(s.scratch_buf("clip_act", seq_len * cfg.intermediate_size)?);
                pooled_dev = Some(s.scratch_buf("clip_pooled", d)?);
                let norm_dev = norm_dev.as_mut().unwrap();
                let q_dev = q_dev.as_mut().unwrap();
                let k_dev = k_dev.as_mut().unwrap();
                let v_dev = v_dev.as_mut().unwrap();
                let attn_dev = attn_dev.as_mut().unwrap();
                let proj_dev = proj_dev.as_mut().unwrap();
                let mlp_dev = mlp_dev.as_mut().unwrap();
                let act_dev = act_dev.as_mut().unwrap();
                let pooled_dev = pooled_dev.as_mut().unwrap();

                for (li, layer) in self.layers.iter().enumerate() {
                    let p = format!("text_encoder.layer.{li}");
                    s.layer_norm_affine_dev(
                        &format!("{p}.ln1_w"),
                        &layer.ln1_w,
                        &format!("{p}.ln1_b"),
                        &layer.ln1_b,
                        &h_dev,
                        seq_len,
                        d,
                        cfg.layer_norm_eps,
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
                    s.attn_causal_dev(
                        q_dev,
                        k_dev,
                        v_dev,
                        seq_len,
                        heads,
                        heads,
                        head_dim,
                        None,
                        attn_dev,
                    )?;
                    layer
                        .out_proj
                        .forward_dev(&format!("{p}.out_proj"), attn_dev, seq_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, seq_len * d, 1.0)?;

                    s.layer_norm_affine_dev(
                        &format!("{p}.ln2_w"),
                        &layer.ln2_w,
                        &format!("{p}.ln2_b"),
                        &layer.ln2_b,
                        &h_dev,
                        seq_len,
                        d,
                        cfg.layer_norm_eps,
                        norm_dev,
                    )?;
                    layer.fc1.forward_dev(&format!("{p}.fc1"), norm_dev, seq_len, mlp_dev, s)?;
                    if cfg.hidden_act == "quick_gelu" {
                        s.quick_gelu_dev(mlp_dev, seq_len * cfg.intermediate_size, act_dev)?;
                    } else if cfg.hidden_act == "gelu" {
                        s.gelu_erf_dev(mlp_dev, seq_len * cfg.intermediate_size, act_dev)?;
                    } else {
                        s.gelu_tanh_dev(mlp_dev, seq_len * cfg.intermediate_size, act_dev)?;
                    }
                    layer.fc2.forward_dev(&format!("{p}.fc2"), act_dev, seq_len, proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, proj_dev, seq_len * d, 1.0)?;
                }
                s.layer_norm_affine_dev(
                    "text_encoder.final_ln_w",
                    &self.final_ln_w,
                    "text_encoder.final_ln_b",
                    &self.final_ln_b,
                    &h_dev,
                    seq_len,
                    d,
                    cfg.layer_norm_eps,
                    norm_dev,
                )?;
                s.slice_vec_dev(norm_dev, pool_idx * d, d, pooled_dev)?;
                s.download_f32(pooled_dev, d)
            })();

            s.free_buf(h_dev);
            if let Some(b) = norm_dev {
                s.return_scratch("clip_norm", b);
            }
            if let Some(b) = q_dev {
                s.return_scratch("clip_q", b);
            }
            if let Some(b) = k_dev {
                s.return_scratch("clip_k", b);
            }
            if let Some(b) = v_dev {
                s.return_scratch("clip_v", b);
            }
            if let Some(b) = attn_dev {
                s.return_scratch("clip_attn", b);
            }
            if let Some(b) = proj_dev {
                s.return_scratch("clip_proj", b);
            }
            if let Some(b) = mlp_dev {
                s.return_scratch("clip_mlp", b);
            }
            if let Some(b) = act_dev {
                s.return_scratch("clip_act", b);
            }
            if let Some(b) = pooled_dev {
                s.return_scratch("clip_pooled", b);
            }
            return run;
        }

        // Pure CPU reference path.
        let mut h = vec![0.0f32; seq_len * d];
        let mut pos_row = vec![0.0f32; d];
        for (t, &id) in input_ids.iter().enumerate() {
            if (id as usize) >= cfg.vocab_size {
                return Err(format!(
                    "text_encoder (CLIP): token id {id} >= vocab_size {}",
                    cfg.vocab_size
                ));
            }
            self.token_embedding
                .row_f32(id as usize, &mut h[t * d..(t + 1) * d])?;
            self.position_embedding.row_f32(t, &mut pos_row)?;
            for (dst, &pv) in h[t * d..(t + 1) * d].iter_mut().zip(pos_row.iter()) {
                *dst += pv;
            }
        }
        for layer in &self.layers {
            let n1 = layer_norm_affine(&h, seq_len, d, &layer.ln1_w, &layer.ln1_b, cfg.layer_norm_eps);
            let q = layer.q_proj.forward(&n1, seq_len)?;
            let k = layer.k_proj.forward(&n1, seq_len)?;
            let v = layer.v_proj.forward(&n1, seq_len)?;
            let attn = multihead_attention(&q, &k, &v, seq_len, heads, heads, head_dim, None, true);
            let ao = layer.out_proj.forward(&attn, seq_len)?;
            for (dst, &a) in h.iter_mut().zip(ao.iter()) {
                *dst += a;
            }

            let n2 = layer_norm_affine(&h, seq_len, d, &layer.ln2_w, &layer.ln2_b, cfg.layer_norm_eps);
            let mut m = layer.fc1.forward(&n2, seq_len)?;
            if cfg.hidden_act == "quick_gelu" {
                for val in &mut m {
                    *val = quick_gelu(*val);
                }
            } else if cfg.hidden_act == "gelu" {
                for val in &mut m {
                    *val = super::ops::gelu_erf(*val);
                }
            } else {
                for val in &mut m {
                    *val = super::ops::gelu_tanh(*val);
                }
            }
            let mo = layer.fc2.forward(&m, seq_len)?;
            for (dst, &mv) in h.iter_mut().zip(mo.iter()) {
                *dst += mv;
            }
        }
        let normed = layer_norm_affine(
            &h,
            seq_len,
            d,
            &self.final_ln_w,
            &self.final_ln_b,
            cfg.layer_norm_eps,
        );
        Ok(normed[pool_idx * d..(pool_idx + 1) * d].to_vec())
    }

    /// Runs CLIP returning `(hidden_states[-(clip_skip + 2)], pooled_output)` matching
    /// `StableDiffusionXLPipeline.encode_prompt` (`clip_skip = 0` -> penultimate layer).
    /// When `text_projection` is present (`CLIPTextModelWithProjection`), `pooled_output` is
    /// projected via `text_projection(final_ln(h)[eos_idx])`.
    /// On device: 0 float uploads, 1 download of sequence states + 1 download of pooled vector.
    pub fn encode_sdxl_with_session(
        &self,
        input_ids: &[u32],
        clip_skip: usize,
        key_prefix: &str,
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > cfg.max_position_embeddings {
            return Err(format!(
                "{key_prefix}: invalid seq_len {seq_len} (max {})",
                cfg.max_position_embeddings
            ));
        }
        let n_layers = self.layers.len();
        let target_layer_out = n_layers.saturating_sub(clip_skip + 1);
        let d = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = d / heads;
        let pool_idx = self.pooled_index(input_ids);
        let pos_ids: Vec<u32> = (0..seq_len as u32).collect();

        if let Some(s) = session {
            let mut h_dev =
                s.embedding_lookup_dev(&format!("{key_prefix}.token_embedding"), &self.token_embedding, input_ids)?;
            let pos_dev = match s.embedding_lookup_dev(
                &format!("{key_prefix}.position_embedding"),
                &self.position_embedding,
                &pos_ids,
            ) {
                Ok(p) => p,
                Err(e) => {
                    s.free_buf(h_dev);
                    return Err(e);
                }
            };
            let add_res = s.residual_add_dev(&mut h_dev, &pos_dev, seq_len * d, 1.0);
            s.free_buf(pos_dev);
            if let Err(e) = add_res {
                s.free_buf(h_dev);
                return Err(e);
            }

            let mut norm_dev = s.scratch_buf("clip_norm", seq_len * d)?;
            let mut q_dev = s.scratch_buf("clip_q", seq_len * d)?;
            let mut k_dev = s.scratch_buf("clip_k", seq_len * d)?;
            let mut v_dev = s.scratch_buf("clip_v", seq_len * d)?;
            let mut attn_dev = s.scratch_buf("clip_attn", seq_len * d)?;
            let mut proj_dev = s.scratch_buf("clip_proj", seq_len * d)?;
            let mut mlp_dev = s.scratch_buf("clip_mlp", seq_len * cfg.intermediate_size)?;
            let mut act_dev = s.scratch_buf("clip_act", seq_len * cfg.intermediate_size)?;
            let mut pooled_dev = s.scratch_buf("clip_pooled", d)?;
            let mut p_out = s.scratch_buf("clip_pout", d)?;

            let run = (|| -> Result<(Vec<f32>, Vec<f32>), String> {
                let mut penult = if target_layer_out == 0 {
                    Some(s.download_f32(&h_dev, seq_len * d)?)
                } else {
                    None
                };
                for (li, layer) in self.layers.iter().enumerate() {
                    let p = format!("{key_prefix}.layer.{li}");
                    s.layer_norm_affine_dev(
                        &format!("{p}.ln1_w"), &layer.ln1_w, &format!("{p}.ln1_b"), &layer.ln1_b,
                        &h_dev, seq_len, d, cfg.layer_norm_eps, &mut norm_dev,
                    )?;
                    let (qk, kk, vk) = (format!("{p}.q_proj"), format!("{p}.k_proj"), format!("{p}.v_proj"));
                    s.linear_group_dev(
                        &norm_dev, seq_len,
                        &mut [(qk.as_str(), &layer.q_proj, &mut q_dev), (kk.as_str(), &layer.k_proj, &mut k_dev), (vk.as_str(), &layer.v_proj, &mut v_dev)],
                    )?;
                    s.attn_causal_dev(&q_dev, &k_dev, &v_dev, seq_len, heads, heads, head_dim, None, &mut attn_dev)?;
                    layer.out_proj.forward_dev(&format!("{p}.out_proj"), &attn_dev, seq_len, &mut proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, &proj_dev, seq_len * d, 1.0)?;

                    s.layer_norm_affine_dev(
                        &format!("{p}.ln2_w"), &layer.ln2_w, &format!("{p}.ln2_b"), &layer.ln2_b,
                        &h_dev, seq_len, d, cfg.layer_norm_eps, &mut norm_dev,
                    )?;
                    layer.fc1.forward_dev(&format!("{p}.fc1"), &norm_dev, seq_len, &mut mlp_dev, s)?;
                    if cfg.hidden_act == "quick_gelu" {
                        s.quick_gelu_dev(&mlp_dev, seq_len * cfg.intermediate_size, &mut act_dev)?;
                    } else if cfg.hidden_act == "gelu" {
                        s.gelu_erf_dev(&mlp_dev, seq_len * cfg.intermediate_size, &mut act_dev)?;
                    } else {
                        s.gelu_tanh_dev(&mlp_dev, seq_len * cfg.intermediate_size, &mut act_dev)?;
                    }
                    layer.fc2.forward_dev(&format!("{p}.fc2"), &act_dev, seq_len, &mut proj_dev, s)?;
                    s.residual_add_dev(&mut h_dev, &proj_dev, seq_len * d, 1.0)?;
                    if li + 1 == target_layer_out {
                        penult = Some(s.download_f32(&h_dev, seq_len * d)?);
                    }
                    s.layer_done(&format!("{p}."))?;
                }
                s.layer_norm_affine_dev(
                    &format!("{key_prefix}.final_ln_w"), &self.final_ln_w,
                    &format!("{key_prefix}.final_ln_b"), &self.final_ln_b,
                    &h_dev, seq_len, d, cfg.layer_norm_eps, &mut norm_dev,
                )?;
                s.slice_vec_dev(&norm_dev, pool_idx * d, d, &mut pooled_dev)?;
                let pooled = if let Some(tp) = &self.text_projection {
                    tp.forward_dev(&format!("{key_prefix}.text_projection"), &pooled_dev, 1, &mut p_out, s)?;
                    s.download_f32(&p_out, d)?
                } else {
                    s.download_f32(&pooled_dev, d)?
                };
                Ok((penult.unwrap_or_default(), pooled))
            })();

            s.free_buf(h_dev);
            s.return_scratch("clip_norm", norm_dev);
            s.return_scratch("clip_q", q_dev);
            s.return_scratch("clip_k", k_dev);
            s.return_scratch("clip_v", v_dev);
            s.return_scratch("clip_attn", attn_dev);
            s.return_scratch("clip_proj", proj_dev);
            s.return_scratch("clip_mlp", mlp_dev);
            s.return_scratch("clip_act", act_dev);
            s.return_scratch("clip_pooled", pooled_dev);
            s.return_scratch("clip_pout", p_out);
            return run;
        }

        // Pure CPU reference path.
        let mut h = vec![0.0f32; seq_len * d];
        let mut pos_row = vec![0.0f32; d];
        for (t, &id) in input_ids.iter().enumerate() {
            if (id as usize) >= cfg.vocab_size {
                return Err(format!("{key_prefix}: token id {id} >= vocab_size {}", cfg.vocab_size));
            }
            self.token_embedding.row_f32(id as usize, &mut h[t * d..(t + 1) * d])?;
            self.position_embedding.row_f32(t, &mut pos_row)?;
            for (dst, &pv) in h[t * d..(t + 1) * d].iter_mut().zip(pos_row.iter()) {
                *dst += pv;
            }
        }
        let mut penult = if target_layer_out == 0 { Some(h.clone()) } else { None };
        for (li, layer) in self.layers.iter().enumerate() {
            let n1 = layer_norm_affine(&h, seq_len, d, &layer.ln1_w, &layer.ln1_b, cfg.layer_norm_eps);
            let q = layer.q_proj.forward(&n1, seq_len)?;
            let k = layer.k_proj.forward(&n1, seq_len)?;
            let v = layer.v_proj.forward(&n1, seq_len)?;
            let attn = multihead_attention(&q, &k, &v, seq_len, heads, heads, head_dim, None, true);
            let ao = layer.out_proj.forward(&attn, seq_len)?;
            for (dst, &a) in h.iter_mut().zip(ao.iter()) {
                *dst += a;
            }
            let n2 = layer_norm_affine(&h, seq_len, d, &layer.ln2_w, &layer.ln2_b, cfg.layer_norm_eps);
            let mut m = layer.fc1.forward(&n2, seq_len)?;
            if cfg.hidden_act == "quick_gelu" {
                for val in &mut m {
                    *val = quick_gelu(*val);
                }
            } else if cfg.hidden_act == "gelu" {
                for val in &mut m {
                    *val = super::ops::gelu_erf(*val);
                }
            } else {
                for val in &mut m {
                    *val = super::ops::gelu_tanh(*val);
                }
            }
            let mo = layer.fc2.forward(&m, seq_len)?;
            for (dst, &mv) in h.iter_mut().zip(mo.iter()) {
                *dst += mv;
            }
            if li + 1 == target_layer_out {
                penult = Some(h.clone());
            }
        }
        let normed = layer_norm_affine(&h, seq_len, d, &self.final_ln_w, &self.final_ln_b, cfg.layer_norm_eps);
        let raw_pooled = normed[pool_idx * d..(pool_idx + 1) * d].to_vec();
        let pooled = if let Some(tp) = &self.text_projection {
            tp.forward(&raw_pooled, 1)?
        } else {
            raw_pooled
        };
        Ok((penult.unwrap_or_default(), pooled))
    }
}
