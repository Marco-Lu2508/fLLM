// Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team. All rights reserved.
// Ported to pure Rust for fLLM from huggingface/diffusers
// `src/diffusers/pipelines/z_image/pipeline_z_image.py` and
// `src/diffusers/models/transformers/transformer_z_image.py` (Apache-2.0).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

//! Pure-Rust `Tongyi-MAI/Z-Image-Turbo` (`ZImagePipeline`) implementation.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};
use serde_json::Value;

use crate::backend::Backend;

use super::loader::{read_json, ModelIndex, TensorStore};
use super::ops::{
    apply_complex_rope, layer_norm_no_affine, multihead_attention, rms_norm, silu, BackendSession,
    DeviceState, DeviceTracker, Linear,
};
use super::scheduler::{calculate_shift, default_z_image_sigmas, FlowMatchEulerConfig, FlowMatchEulerScheduler};
use super::text_encoder::Qwen3TextEncoder;
use super::tokenizer::DiffusersTokenizer;
use super::vae::AutoencoderKl;
use super::{random_seed, ImageOutput, ImagePipeline, ImageRequest, StageTimings, WeightQuant};

const ADALN_EMBED_DIM: usize = 256;
const SEQ_MULTI_OF: usize = 32;

#[derive(Debug, Clone)]
pub struct ZImageTransformerConfig {
    pub patch_size: usize,
    pub f_patch_size: usize,
    pub in_channels: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub qk_norm: bool,
    pub cap_feat_dim: usize,
    pub rope_theta: f64,
    pub t_scale: f32,
    pub axes_dims: [usize; 3],
    pub axes_lens: [usize; 3],
}

impl ZImageTransformerConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("transformer/config.json missing integer '{k}'"))
        };
        let first_arr_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("transformer/config.json missing non-empty array '{k}'"))
        };
        let arr3 = |k: &str| -> Result<[usize; 3], String> {
            let a = v
                .get(k)
                .and_then(Value::as_array)
                .ok_or_else(|| format!("transformer/config.json missing array '{k}'"))?;
            if a.len() != 3 {
                return Err(format!("transformer/config.json '{k}' must have length 3, got {}", a.len()));
            }
            Ok([
                a[0].as_u64().ok_or("invalid int")? as usize,
                a[1].as_u64().ok_or("invalid int")? as usize,
                a[2].as_u64().ok_or("invalid int")? as usize,
            ])
        };
        let dim = req_u("dim")?;
        let n_heads = req_u("n_heads")?;
        let axes_dims = arr3("axes_dims")?;
        let head_dim = dim / n_heads;
        if axes_dims.iter().sum::<usize>() != head_dim {
            return Err(format!(
                "transformer/config.json: sum(axes_dims)={} != dim/n_heads={head_dim}",
                axes_dims.iter().sum::<usize>()
            ));
        }
        let n_kv_heads = v
            .get("n_kv_heads")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(n_heads);
        if n_kv_heads != n_heads {
            return Err(format!(
                "transformer/config.json: n_kv_heads ({n_kv_heads}) != n_heads ({n_heads}); ZImageTransformer2DModel only supports n_kv_heads == n_heads"
            ));
        }
        Ok(Self {
            patch_size: first_arr_u("all_patch_size")?,
            f_patch_size: first_arr_u("all_f_patch_size")?,
            in_channels: req_u("in_channels")?,
            dim,
            n_layers: req_u("n_layers")?,
            n_refiner_layers: req_u("n_refiner_layers")?,
            n_heads,
            n_kv_heads,
            norm_eps: v.get("norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            qk_norm: v.get("qk_norm").and_then(Value::as_bool).unwrap_or(true),
            cap_feat_dim: req_u("cap_feat_dim")?,
            rope_theta: v.get("rope_theta").and_then(Value::as_f64).unwrap_or(256.0),
            t_scale: v.get("t_scale").and_then(Value::as_f64).unwrap_or(1000.0) as f32,
            axes_dims,
            axes_lens: arr3("axes_lens")?,
        })
    }
}

struct TimestepEmbedder {
    freq_dim: usize,
    mlp0: Linear,
    mlp2: Linear,
}

impl TimestepEmbedder {
    fn take(store: &mut TensorStore, dim: usize, quant: WeightQuant) -> Result<Self, String> {
        let out_size = dim.min(ADALN_EMBED_DIM);
        let (s0, w0) = store.take_f32("t_embedder.mlp.0.weight", None)?;
        if s0.len() != 2 {
            return Err(format!("t_embedder.mlp.0.weight must be 2D, got {s0:?}"));
        }
        let mid_size = s0[0];
        let freq_dim = s0[1];
        let b0 = store.take_vec("t_embedder.mlp.0.bias", mid_size)?;
        let mlp0 = Linear {
            weight: super::ops::WeightMatrix::from_f32("t_embedder.mlp.0.weight", w0, mid_size, freq_dim, quant),
            bias: Some(b0),
        };
        let mlp2 = store.take_linear("t_embedder.mlp.2", out_size, mid_size, true, quant)?;
        Ok(Self { freq_dim, mlp0, mlp2 })
    }

    fn forward(&self, t: f32, mut session: Option<&mut BackendSession<'_>>) -> Result<Vec<f32>, String> {
        let half = self.freq_dim / 2;
        let ln_max = 10000.0f32.ln();
        let mut emb = vec![0.0f32; self.freq_dim];
        for i in 0..half {
            let freq = (-ln_max * (i as f32) / (half as f32)).exp();
            let arg = t * freq;
            emb[i] = arg.cos();
            emb[half + i] = arg.sin();
        }
        let h = self
            .mlp0
            .forward_session("transformer.t_embedder.mlp.0", &emb, 1, session.as_deref_mut())?;
        let h = match session.as_deref_mut() {
            Some(s) => s.silu_vec(&h)?,
            None => h.into_iter().map(silu).collect(),
        };
        self.mlp2
            .forward_session("transformer.t_embedder.mlp.2", &h, 1, session)
    }
}

struct ZImageBlock {
    key_prefix: String,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: Option<Vec<f32>>,
    norm_k: Option<Vec<f32>>,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    attention_norm1: Vec<f32>,
    attention_norm2: Vec<f32>,
    ffn_norm1: Vec<f32>,
    ffn_norm2: Vec<f32>,
    adaln: Option<Linear>,
}

impl ZImageBlock {
    fn take(
        store: &mut TensorStore,
        prefix: &str,
        cfg: &ZImageTransformerConfig,
        modulation: bool,
        quant: WeightQuant,
    ) -> Result<Self, String> {
        let d = cfg.dim;
        let head_dim = d / cfg.n_heads;
        let hidden_dim = (d as f64 / 3.0 * 8.0) as usize;
        let to_q = store.take_linear(&format!("{prefix}.attention.to_q"), d, d, false, quant)?;
        let to_k = store.take_linear(&format!("{prefix}.attention.to_k"), d, d, false, quant)?;
        let to_v = store.take_linear(&format!("{prefix}.attention.to_v"), d, d, false, quant)?;
        let to_out = store.take_linear(&format!("{prefix}.attention.to_out.0"), d, d, false, quant)?;
        let (norm_q, norm_k) = if cfg.qk_norm {
            (
                Some(store.take_vec(&format!("{prefix}.attention.norm_q.weight"), head_dim)?),
                Some(store.take_vec(&format!("{prefix}.attention.norm_k.weight"), head_dim)?),
            )
        } else {
            (None, None)
        };
        let w1 = store.take_linear(&format!("{prefix}.feed_forward.w1"), hidden_dim, d, false, quant)?;
        let w2 = store.take_linear(&format!("{prefix}.feed_forward.w2"), d, hidden_dim, false, quant)?;
        let w3 = store.take_linear(&format!("{prefix}.feed_forward.w3"), hidden_dim, d, false, quant)?;
        let attention_norm1 = store.take_vec(&format!("{prefix}.attention_norm1.weight"), d)?;
        let attention_norm2 = store.take_vec(&format!("{prefix}.attention_norm2.weight"), d)?;
        let ffn_norm1 = store.take_vec(&format!("{prefix}.ffn_norm1.weight"), d)?;
        let ffn_norm2 = store.take_vec(&format!("{prefix}.ffn_norm2.weight"), d)?;
        let adaln = if modulation {
            Some(store.take_linear(
                &format!("{prefix}.adaLN_modulation.0"),
                4 * d,
                d.min(ADALN_EMBED_DIM),
                true,
                quant,
            )?)
        } else {
            None
        };
        Ok(Self {
            key_prefix: format!("transformer.{prefix}"),
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q,
            norm_k,
            w1,
            w2,
            w3,
            attention_norm1,
            attention_norm2,
            ffn_norm1,
            ffn_norm2,
            adaln,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &mut [f32],
        seq_len: usize,
        cfg: &ZImageTransformerConfig,
        cos: &[f32],
        sin: &[f32],
        adaln_input: Option<&[f32]>,
        mut session: Option<&mut BackendSession<'_>>,
    ) -> Result<(), String> {
        let d = cfg.dim;
        let head_dim = d / cfg.n_heads;
        let p = &self.key_prefix;

        let mod_vals = match (&self.adaln, adaln_input) {
            (Some(lin), Some(c)) => {
                Some(lin.forward_session(&format!("{p}.adaln"), c, 1, session.as_deref_mut())?)
            }
            _ => None,
        };

        // Attention block
        let mut h = match session.as_deref_mut() {
            Some(s) => s.rms_norm(x, seq_len, d, Some(&self.attention_norm1), cfg.norm_eps)?,
            None => rms_norm(x, seq_len, d, Some(&self.attention_norm1), cfg.norm_eps),
        };
        if let Some(m) = &mod_vals {
            let scale_msa = &m[0..d];
            for s in 0..seq_len {
                for i in 0..d {
                    h[s * d + i] *= 1.0 + scale_msa[i];
                }
            }
        }
        let mut q = self.to_q.forward_session(&format!("{p}.to_q"), &h, seq_len, session.as_deref_mut())?;
        let mut k = self.to_k.forward_session(&format!("{p}.to_k"), &h, seq_len, session.as_deref_mut())?;
        let v = self.to_v.forward_session(&format!("{p}.to_v"), &h, seq_len, session.as_deref_mut())?;
        if let Some(nq) = &self.norm_q {
            q = match session.as_deref_mut() {
                Some(s) => s.rms_norm(&q, seq_len * cfg.n_heads, head_dim, Some(nq), 1e-5)?,
                None => rms_norm(&q, seq_len * cfg.n_heads, head_dim, Some(nq), 1e-5),
            };
        }
        if let Some(nk) = &self.norm_k {
            k = match session.as_deref_mut() {
                Some(s) => s.rms_norm(&k, seq_len * cfg.n_heads, head_dim, Some(nk), 1e-5)?,
                None => rms_norm(&k, seq_len * cfg.n_heads, head_dim, Some(nk), 1e-5),
            };
        }
        match session.as_deref_mut() {
            Some(s) => s.rope_qk(
                &mut q,
                &mut k,
                seq_len,
                cfg.n_heads,
                cfg.n_heads,
                head_dim,
                false,
                cos,
                sin,
            )?,
            None => {
                apply_complex_rope(&mut q, seq_len, cfg.n_heads, head_dim, cos, sin);
                apply_complex_rope(&mut k, seq_len, cfg.n_heads, head_dim, cos, sin);
            }
        }
        let attn = match session.as_deref_mut() {
            Some(s) => s.attn_bidirectional(&q, &k, &v, seq_len, cfg.n_heads, cfg.n_heads, head_dim)?,
            None => multihead_attention(&q, &k, &v, seq_len, cfg.n_heads, cfg.n_heads, head_dim, None, false),
        };
        let attn_out = self.to_out.forward_session(&format!("{p}.to_out"), &attn, seq_len, session.as_deref_mut())?;
        let attn_normed = match session.as_deref_mut() {
            Some(s) => s.rms_norm(&attn_out, seq_len, d, Some(&self.attention_norm2), cfg.norm_eps)?,
            None => rms_norm(&attn_out, seq_len, d, Some(&self.attention_norm2), cfg.norm_eps),
        };
        if let Some(m) = &mod_vals {
            let gate_msa = &m[d..2 * d];
            for s in 0..seq_len {
                for i in 0..d {
                    x[s * d + i] += gate_msa[i].tanh() * attn_normed[s * d + i];
                }
            }
        } else {
            match session.as_deref_mut() {
                Some(s) => s.residual_add(x, &attn_normed, 1.0)?,
                None => {
                    for (dst, a) in x.iter_mut().zip(attn_normed.iter()) {
                        *dst += *a;
                    }
                }
            }
        }

        // FFN block
        let mut f = match session.as_deref_mut() {
            Some(s) => s.rms_norm(x, seq_len, d, Some(&self.ffn_norm1), cfg.norm_eps)?,
            None => rms_norm(x, seq_len, d, Some(&self.ffn_norm1), cfg.norm_eps),
        };
        if let Some(m) = &mod_vals {
            let scale_mlp = &m[2 * d..3 * d];
            for s in 0..seq_len {
                for i in 0..d {
                    f[s * d + i] *= 1.0 + scale_mlp[i];
                }
            }
        }
        let g1 = self.w1.forward_session(&format!("{p}.w1"), &f, seq_len, session.as_deref_mut())?;
        let g3 = self.w3.forward_session(&format!("{p}.w3"), &f, seq_len, session.as_deref_mut())?;
        let gated = match session.as_deref_mut() {
            Some(s) => s.swiglu(&g1, &g3)?,
            None => {
                let mut g = g1;
                crate::cpu_elementwise::swiglu(&mut g, &g3);
                g
            }
        };
        let ffn_out = self.w2.forward_session(&format!("{p}.w2"), &gated, seq_len, session.as_deref_mut())?;
        let ffn_normed = match session.as_deref_mut() {
            Some(s) => s.rms_norm(&ffn_out, seq_len, d, Some(&self.ffn_norm2), cfg.norm_eps)?,
            None => rms_norm(&ffn_out, seq_len, d, Some(&self.ffn_norm2), cfg.norm_eps),
        };
        if let Some(m) = &mod_vals {
            let gate_mlp = &m[3 * d..4 * d];
            for s in 0..seq_len {
                for i in 0..d {
                    x[s * d + i] += gate_mlp[i].tanh() * ffn_normed[s * d + i];
                }
            }
        } else {
            match session {
                Some(s) => s.residual_add(x, &ffn_normed, 1.0)?,
                None => {
                    for (dst, a) in x.iter_mut().zip(ffn_normed.iter()) {
                        *dst += *a;
                    }
                }
            }
        }
        Ok(())
    }
}

struct FinalLayer {
    adaln_lin: Linear,
    linear: Linear,
}

impl FinalLayer {
    fn take(store: &mut TensorStore, key: &str, dim: usize, out_dim: usize, quant: WeightQuant) -> Result<Self, String> {
        let adaln_lin = store.take_linear(
            &format!("all_final_layer.{key}.adaLN_modulation.1"),
            dim,
            dim.min(ADALN_EMBED_DIM),
            true,
            quant,
        )?;
        let linear = store.take_linear(&format!("all_final_layer.{key}.linear"), out_dim, dim, true, quant)?;
        Ok(Self { adaln_lin, linear })
    }

    fn forward(
        &self,
        x: &[f32],
        seq_len: usize,
        dim: usize,
        c: &[f32],
        mut session: Option<&mut BackendSession<'_>>,
    ) -> Result<Vec<f32>, String> {
        let sc = match session.as_deref_mut() {
            Some(s) => s.silu_vec(c)?,
            None => c.iter().map(|&v| silu(v)).collect(),
        };
        let scale = self.adaln_lin.forward_session(
            "transformer.final_layer.adaln",
            &sc,
            1,
            session.as_deref_mut(),
        )?;
        let mut h = match session.as_deref_mut() {
            Some(s) => s.layer_norm_no_affine(x, seq_len, dim, 1e-6)?,
            None => layer_norm_no_affine(x, seq_len, dim, 1e-6),
        };
        for s in 0..seq_len {
            for i in 0..dim {
                h[s * dim + i] *= 1.0 + scale[i];
            }
        }
        self.linear
            .forward_session("transformer.final_layer.linear", &h, seq_len, session)
    }
}

struct RopeTables {
    cos: [Vec<f32>; 3],
    sin: [Vec<f32>; 3],
    halves: [usize; 3],
}

impl RopeTables {
    fn new(theta: f64, axes_dims: [usize; 3], axes_lens: [usize; 3]) -> Self {
        let mut cos = [Vec::new(), Vec::new(), Vec::new()];
        let mut sin = [Vec::new(), Vec::new(), Vec::new()];
        let mut halves = [0usize; 3];
        for ax in 0..3 {
            let d = axes_dims[ax];
            let end = axes_lens[ax];
            let half = d / 2;
            halves[ax] = half;
            let mut c = Vec::with_capacity(end * half);
            let mut s = Vec::with_capacity(end * half);
            let freqs: Vec<f64> = (0..half)
                .map(|i| 1.0f64 / theta.powf((2 * i) as f64 / (d as f64)))
                .collect();
            for pos in 0..end {
                let p = pos as f64;
                for &f in &freqs {
                    let ang = (p * f) as f32;
                    c.push(ang.cos());
                    s.push(ang.sin());
                }
            }
            cos[ax] = c;
            sin[ax] = s;
        }
        Self { cos, sin, halves }
    }

    fn gather(&self, pos_ids: &[[usize; 3]]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let total_half: usize = self.halves.iter().sum();
        let mut out_c = Vec::with_capacity(pos_ids.len() * total_half);
        let mut out_s = Vec::with_capacity(pos_ids.len() * total_half);
        for &[p0, p1, p2] in pos_ids {
            let idx = [p0, p1, p2];
            for ax in 0..3 {
                let h = self.halves[ax];
                let off = idx[ax] * h;
                if off + h > self.cos[ax].len() {
                    return Err(format!("rope axis {ax} index {} out of bounds (max {})", idx[ax], self.cos[ax].len() / h));
                }
                out_c.extend_from_slice(&self.cos[ax][off..off + h]);
                out_s.extend_from_slice(&self.sin[ax][off..off + h]);
            }
        }
        Ok((out_c, out_s))
    }
}

/// Loaded `ZImageTransformer2DModel`.
pub struct ZImageTransformer {
    pub config: ZImageTransformerConfig,
    x_embedder: Linear,
    final_layer: FinalLayer,
    t_embedder: TimestepEmbedder,
    cap_norm: Vec<f32>,
    cap_proj: Linear,
    x_pad_token: Vec<f32>,
    cap_pad_token: Vec<f32>,
    noise_refiner: Vec<ZImageBlock>,
    context_refiner: Vec<ZImageBlock>,
    layers: Vec<ZImageBlock>,
    rope: RopeTables,
    pub tensors_loaded: usize,
}

impl ZImageTransformer {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = ZImageTransformerConfig::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "transformer")?;
        let key = format!("{}-{}", cfg.patch_size, cfg.f_patch_size);
        let patch_dim = cfg.f_patch_size * cfg.patch_size * cfg.patch_size * cfg.in_channels;
        let x_embedder = store.take_linear(&format!("all_x_embedder.{key}"), cfg.dim, patch_dim, true, quant)?;
        let final_layer = FinalLayer::take(&mut store, &key, cfg.dim, patch_dim, quant)?;
        let t_embedder = TimestepEmbedder::take(&mut store, cfg.dim, quant)?;
        let cap_norm = store.take_vec("cap_embedder.0.weight", cfg.cap_feat_dim)?;
        let cap_proj = store.take_linear("cap_embedder.1", cfg.dim, cfg.cap_feat_dim, true, quant)?;
        let (_, x_pad_token) = store.take_f32("x_pad_token", Some(&[1, cfg.dim]))?;
        let (_, cap_pad_token) = store.take_f32("cap_pad_token", Some(&[1, cfg.dim]))?;

        let mut noise_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            noise_refiner.push(ZImageBlock::take(&mut store, &format!("noise_refiner.{i}"), &cfg, true, quant)?);
        }
        let mut context_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            context_refiner.push(ZImageBlock::take(&mut store, &format!("context_refiner.{i}"), &cfg, false, quant)?);
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(ZImageBlock::take(&mut store, &format!("layers.{i}"), &cfg, true, quant)?);
        }
        let tensors_loaded = store.finish_strict()?;
        let rope = RopeTables::new(cfg.rope_theta, cfg.axes_dims, cfg.axes_lens);
        Ok(Self {
            config: cfg,
            x_embedder,
            final_layer,
            t_embedder,
            cap_norm,
            cap_proj,
            x_pad_token,
            cap_pad_token,
            noise_refiner,
            context_refiner,
            layers,
            rope,
            tensors_loaded,
        })
    }

    /// Runs one single-image forward pass matching `ZImageTransformer2DModel.forward` (basic mode).
    /// `latent`: `[in_channels, h_lat, w_lat]`, `cap_feats`: `[cap_tokens, cap_feat_dim]`,
    /// `t_norm`: `(1000 - t) / 1000`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        t_norm: f32,
        cap_feats: &[f32],
        cap_tokens: usize,
        backend: Option<&Arc<dyn Backend>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<Vec<f32>, String> {
        let mut dev = match backend {
            Some(b) => Some(DeviceState::open(Arc::clone(b), "device")?),
            None => None,
        };
        let mut session = dev.as_mut().map(|s| BackendSession::new(s, tracker));
        self.forward_single_with_session(
            latent,
            h_lat,
            w_lat,
            t_norm,
            cap_feats,
            cap_tokens,
            session.as_mut(),
            tracker,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_with_session(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        t_norm: f32,
        cap_feats: &[f32],
        cap_tokens: usize,
        mut session: Option<&mut BackendSession<'_>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let c = cfg.in_channels;
        let p = cfg.patch_size;
        let pf = cfg.f_patch_size;
        if !h_lat.is_multiple_of(p) || !w_lat.is_multiple_of(p) {
            return Err(format!(
                "latent spatial dims ({h_lat}x{w_lat}) must be divisible by patch_size {p}"
            ));
        }
        if latent.len() != c * h_lat * w_lat {
            return Err(format!(
                "latent length {} != {c}*{h_lat}*{w_lat}",
                latent.len()
            ));
        }
        if cap_feats.len() != cap_tokens * cfg.cap_feat_dim || cap_tokens == 0 {
            return Err(format!(
                "cap_feats length {} invalid for cap_tokens={cap_tokens}, cap_feat_dim={}",
                cap_feats.len(),
                cfg.cap_feat_dim
            ));
        }

        // `Backend::Stream` lacks broadcast row AdaLN scale `h * (1 + scale)` and
        // `x += tanh(gate) * branch`.
        if let Ok(mut tr) = tracker.lock() {
            tr.record_cpu_fallback("transformer.adaln_modulate");
            tr.record_cpu_fallback("transformer.tanh_gate_residual");
        }

        let adaln_input = self.t_embedder.forward(t_norm * cfg.t_scale, session.as_deref_mut())?;

        // Caption padding & pos IDs (`_pad_with_ids` starting at (1, 0, 0)).
        let cap_pad = (SEQ_MULTI_OF - (cap_tokens % SEQ_MULTI_OF)) % SEQ_MULTI_OF;
        let cap_len = cap_tokens + cap_pad;
        let mut cap_pos_ids = Vec::with_capacity(cap_len);
        for i in 0..cap_len {
            cap_pos_ids.push([1 + i, 0, 0]);
        }
        let mut cap_padded = vec![0.0f32; cap_len * cfg.cap_feat_dim];
        cap_padded[..cap_tokens * cfg.cap_feat_dim].copy_from_slice(cap_feats);
        let last_cap = &cap_feats[(cap_tokens - 1) * cfg.cap_feat_dim..];
        for i in cap_tokens..cap_len {
            cap_padded[i * cfg.cap_feat_dim..(i + 1) * cfg.cap_feat_dim].copy_from_slice(last_cap);
        }

        // Image patchify `(C, F=1, H, W) -> (H_t*W_t, pf*p*p*C)` matching `_patchify_image`.
        let h_t = h_lat / p;
        let w_t = w_lat / p;
        let f_t = 1 / pf;
        let patch_dim = pf * p * p * c;
        let ori_x_len = f_t * h_t * w_t;
        let x_pad = (SEQ_MULTI_OF - (ori_x_len % SEQ_MULTI_OF)) % SEQ_MULTI_OF;
        let x_len = ori_x_len + x_pad;

        let mut x_patches = vec![0.0f32; ori_x_len * patch_dim];
        for hy in 0..h_t {
            for wx in 0..w_t {
                let tok = hy * w_t + wx;
                let mut col = 0usize;
                for ph in 0..p {
                    for pw in 0..p {
                        let y = hy * p + ph;
                        let x = wx * p + pw;
                        for ch in 0..c {
                            x_patches[tok * patch_dim + col] = latent[ch * h_lat * w_lat + y * w_lat + x];
                            col += 1;
                        }
                    }
                }
            }
        }
        let mut x_padded = vec![0.0f32; x_len * patch_dim];
        x_padded[..ori_x_len * patch_dim].copy_from_slice(&x_patches);
        let last_x = &x_patches[(ori_x_len - 1) * patch_dim..];
        for i in ori_x_len..x_len {
            x_padded[i * patch_dim..(i + 1) * patch_dim].copy_from_slice(last_x);
        }
        let mut x_pos_ids = Vec::with_capacity(x_len);
        for hy in 0..h_t {
            for wx in 0..w_t {
                x_pos_ids.push([cap_len + 1, hy, wx]);
            }
        }
        for _ in ori_x_len..x_len {
            x_pos_ids.push([0, 0, 0]);
        }

        // X embed, apply pad token, refine
        let mut x = self.x_embedder.forward_session(
            "transformer.x_embedder",
            &x_padded,
            x_len,
            session.as_deref_mut(),
        )?;
        for i in ori_x_len..x_len {
            x[i * cfg.dim..(i + 1) * cfg.dim].copy_from_slice(&self.x_pad_token);
        }
        let (x_cos, x_sin) = self.rope.gather(&x_pos_ids)?;
        for layer in &self.noise_refiner {
            layer.forward(&mut x, x_len, cfg, &x_cos, &x_sin, Some(&adaln_input), session.as_deref_mut())?;
        }

        // Cap embed, apply pad token, refine
        let cap_normed = match session.as_deref_mut() {
            Some(s) => s.rms_norm(&cap_padded, cap_len, cfg.cap_feat_dim, Some(&self.cap_norm), cfg.norm_eps)?,
            None => rms_norm(&cap_padded, cap_len, cfg.cap_feat_dim, Some(&self.cap_norm), cfg.norm_eps),
        };
        let mut cap = self.cap_proj.forward_session(
            "transformer.cap_proj",
            &cap_normed,
            cap_len,
            session.as_deref_mut(),
        )?;
        for i in cap_tokens..cap_len {
            cap[i * cfg.dim..(i + 1) * cfg.dim].copy_from_slice(&self.cap_pad_token);
        }
        let (cap_cos, cap_sin) = self.rope.gather(&cap_pos_ids)?;
        for layer in &self.context_refiner {
            layer.forward(&mut cap, cap_len, cfg, &cap_cos, &cap_sin, None, session.as_deref_mut())?;
        }

        // Build unified sequence: Basic mode order is [x, cap].
        let u_len = x_len + cap_len;
        let mut unified = Vec::with_capacity(u_len * cfg.dim);
        unified.extend_from_slice(&x);
        unified.extend_from_slice(&cap);
        let mut u_pos = Vec::with_capacity(u_len);
        u_pos.extend_from_slice(&x_pos_ids);
        u_pos.extend_from_slice(&cap_pos_ids);
        let (u_cos, u_sin) = self.rope.gather(&u_pos)?;

        for layer in &self.layers {
            layer.forward(&mut unified, u_len, cfg, &u_cos, &u_sin, Some(&adaln_input), session.as_deref_mut())?;
        }

        let projected = self.final_layer.forward(&unified, u_len, cfg.dim, &adaln_input, session)?;

        // Unpatchify first `ori_x_len` tokens back to `(C, H_lat, W_lat)`.
        let mut out = vec![0.0f32; c * h_lat * w_lat];
        for hy in 0..h_t {
            for wx in 0..w_t {
                let tok = hy * w_t + wx;
                let mut col = 0usize;
                for ph in 0..p {
                    for pw in 0..p {
                        let y = hy * p + ph;
                        let x = wx * p + pw;
                        for ch in 0..c {
                            out[ch * h_lat * w_lat + y * w_lat + x] = projected[tok * patch_dim + col];
                            col += 1;
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Complete pure-Rust `ZImagePipeline` holding persistent device weights/stream across steps.
pub struct ZImagePipeline {
    source_label: String,
    model_id: String,
    weight_quant: WeightQuant,
    offload_text_encoder: bool,
    pub tokenizer: DiffusersTokenizer,
    pub text_encoder: Qwen3TextEncoder,
    pub transformer: ZImageTransformer,
    pub vae: AutoencoderKl,
    pub scheduler_config: FlowMatchEulerConfig,
    device_state: Mutex<Option<DeviceState>>,
    total_tensors: usize,
}

impl ZImagePipeline {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        Self::load_with_offload(dir, quant, false)
    }

    pub fn load_with_offload(
        dir: &Path,
        quant: WeightQuant,
        offload_text_encoder: bool,
    ) -> Result<Self, String> {
        let index = ModelIndex::load(dir)?;
        index.require_component("transformer", Some("ZImageTransformer2DModel"))?;
        index.require_component("text_encoder", Some("Qwen3Model"))?;
        index.require_component("vae", Some("AutoencoderKL"))?;
        index.require_component("scheduler", Some("FlowMatchEulerDiscreteScheduler"))?;

        let tokenizer = DiffusersTokenizer::load_with_options(&dir.join("tokenizer"), true)?;
        let text_encoder = Qwen3TextEncoder::load(&dir.join("text_encoder"), quant)?;
        let transformer = ZImageTransformer::load(&dir.join("transformer"), quant)?;
        let vae = AutoencoderKl::load(&dir.join("vae"))?;
        let scheduler_config = FlowMatchEulerConfig::load(&dir.join("scheduler/scheduler_config.json"))?;
        let total_tensors = text_encoder.tensors_loaded + transformer.tensors_loaded + vae.tensors_loaded;
        let model_id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("z-image-turbo")
            .to_owned();
        Ok(Self {
            source_label: dir.display().to_string(),
            model_id,
            weight_quant: quant,
            offload_text_encoder,
            tokenizer,
            text_encoder,
            transformer,
            vae,
            scheduler_config,
            device_state: Mutex::new(None),
            total_tensors,
        })
    }

    /// Runs the full pipeline returning `(width, height, pixels_nchw, seed, fallbacks, stage_ms)`.
    #[allow(clippy::type_complexity)]
    pub fn generate_pixels_detailed(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<(u32, u32, Vec<f32>, u64, Vec<String>, StageTimings), String> {
        let t_total = Instant::now();
        let vae_scale = self.vae.config.scale_factor() * self.transformer.config.patch_size;
        let w = req.width as usize;
        let h = req.height as usize;
        if !w.is_multiple_of(vae_scale) || !h.is_multiple_of(vae_scale) {
            return Err(format!(
                "width ({w}) and height ({h}) must be divisible by {vae_scale}"
            ));
        }
        let h_lat = h / self.vae.config.scale_factor();
        let w_lat = w / self.vae.config.scale_factor();
        let lat_len = self.transformer.config.in_channels * h_lat * w_lat;

        let tracker = Mutex::new(DeviceTracker::new(device_label));
        let mut dev_guard = self
            .device_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match backend {
            Some(b) => {
                let needs_open = dev_guard
                    .as_ref()
                    .is_none_or(|st| !st.matches(b, device_label));
                if needs_open {
                    *dev_guard = Some(DeviceState::open(Arc::clone(b), device_label)?);
                }
            }
            None => {
                // Keep previously cached weights? No, drop only if explicitly switching to CPU.
                if dev_guard.is_some() {
                    *dev_guard = None;
                }
            }
        }
        let mut session = dev_guard.as_mut().map(|st| BackendSession::new(st, &tracker));

        // 1. Tokenize
        let t_tok = Instant::now();
        let pos_tok =
            self.tokenizer
                .encode_prompt_checked(&req.prompt, req.max_sequence_length, true, true)?;
        let do_cfg = req.cfg_scale > 0.0;
        let neg_tok = if do_cfg {
            Some(self.tokenizer.encode_prompt_checked(
                &req.negative_prompt,
                req.max_sequence_length,
                true,
                true,
            )?)
        } else {
            None
        };
        let tokenize_ms = t_tok.elapsed().as_millis() as u64;

        // 2. Text encoder (offloaded / released right after encoding when memory is tight)
        let t_te = Instant::now();
        let (pos_len, pos_emb) = self.text_encoder.encode_penultimate_with_session(
            &pos_tok.input_ids,
            &pos_tok.attention_mask,
            session.as_mut(),
            &tracker,
        )?;
        let neg_encoded = if let Some(nt) = &neg_tok {
            Some(self.text_encoder.encode_penultimate_with_session(
                &nt.input_ids,
                &nt.attention_mask,
                session.as_mut(),
                &tracker,
            )?)
        } else {
            None
        };
        if self.offload_text_encoder {
            if let Some(s) = session.as_mut() {
                let _ = s.release_prefix("text_encoder.");
            }
        }
        let text_encoder_ms = t_te.elapsed().as_millis() as u64;

        // 3. Initial latents (random OS seed when none specified)
        let seed = req.seed.unwrap_or_else(random_seed);
        let mut latents = match &req.initial_latents {
            Some(fixed) => {
                if fixed.len() != lat_len {
                    return Err(format!(
                        "initial_latents length {} != expected {lat_len}",
                        fixed.len()
                    ));
                }
                fixed.clone()
            }
            None => gaussian_latents(seed, lat_len),
        };

        // 4. Scheduler & denoising loop
        let t_tr = Instant::now();
        let image_seq_len = (h_lat / self.transformer.config.patch_size) * (w_lat / self.transformer.config.patch_size);
        let mu = calculate_shift(
            image_seq_len,
            self.scheduler_config.base_image_seq_len,
            self.scheduler_config.max_image_seq_len,
            self.scheduler_config.base_shift,
            self.scheduler_config.max_shift,
        );
        let mut scheduler = FlowMatchEulerScheduler::new(self.scheduler_config.clone());
        let raw_sigmas = default_z_image_sigmas(req.steps as usize);
        scheduler.set_timesteps(&raw_sigmas, Some(mu))?;

        let timesteps = scheduler.timesteps.clone();
        for (step_idx, &t) in timesteps.iter().enumerate() {
            let t_norm = (1000.0 - t) / 1000.0;
            let pos_out = self.transformer.forward_single_with_session(
                &latents,
                h_lat,
                w_lat,
                t_norm,
                &pos_emb,
                pos_len,
                session.as_mut(),
                &tracker,
            )?;
            let mut pred = if let Some((neg_len, neg_emb)) = &neg_encoded {
                let neg_out = self.transformer.forward_single_with_session(
                    &latents,
                    h_lat,
                    w_lat,
                    t_norm,
                    neg_emb,
                    *neg_len,
                    session.as_mut(),
                    &tracker,
                )?;
                pos_out
                    .iter()
                    .zip(neg_out.iter())
                    .map(|(&p, &n)| p + req.cfg_scale * (p - n))
                    .collect()
            } else {
                pos_out
            };
            for v in &mut pred {
                *v = -*v;
            }
            latents = scheduler.step(&pred, step_idx, &latents)?;
        }
        let transformer_ms = t_tr.elapsed().as_millis() as u64;

        // 5. VAE decode (auto-tiled for large latent grids)
        let t_vae = Instant::now();
        let (out_h, out_w, pixels) =
            self.vae
                .decode_scaled_with_session(&latents, h_lat, w_lat, session.as_mut(), &tracker)?;
        let vae_ms = t_vae.elapsed().as_millis() as u64;

        drop(dev_guard);
        let fallbacks = tracker.into_inner().unwrap_or_default().into_fallbacks();
        let stage_ms = StageTimings {
            tokenize_ms,
            text_encoder_ms,
            transformer_ms,
            vae_ms,
            total_ms: t_total.elapsed().as_millis() as u64,
        };
        Ok((out_w as u32, out_h as u32, pixels, seed, fallbacks, stage_ms))
    }

    /// Runs the full pipeline returning decoded NCHW pixels `[3, H, W]` in `[-1, 1]` plus fallback list.
    pub fn generate_pixels(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<(u32, u32, Vec<f32>, Vec<String>), String> {
        let (w, h, px, _seed, fb, _stages) =
            self.generate_pixels_detailed(req, backend, device_label)?;
        Ok((w, h, px, fb))
    }
}

impl ImagePipeline for ZImagePipeline {
    fn family(&self) -> &str {
        "z-image"
    }

    fn source_label(&self) -> &str {
        &self.source_label
    }

    fn tensors_loaded(&self) -> usize {
        self.total_tensors
    }

    fn generate(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<ImageOutput, String> {
        let (w, h, pixels, seed, cpu_fallbacks, stage_ms) =
            self.generate_pixels_detailed(req, backend, device_label)?;
        let png_bytes = pixels_nchw_to_png(&pixels, w, h)?;
        Ok(ImageOutput {
            png_bytes,
            width: w,
            height: h,
            steps: req.steps,
            seed,
            family: self.family().to_owned(),
            model_id: self.model_id.clone(),
            weight_source: self.source_label.clone(),
            weight_quant: self.weight_quant.as_str().to_owned(),
            device_used: device_label.to_owned(),
            cpu_fallbacks,
            text_encoder_offloaded: self.offload_text_encoder,
            elapsed_ms: stage_ms.total_ms,
            stage_ms,
            tensors_loaded: self.total_tensors,
        })
    }
}

/// Converts NCHW RGB pixels in `[-1, 1]` to PNG bytes.
pub fn pixels_nchw_to_png(pixels: &[f32], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let w = width as usize;
    let h = height as usize;
    let hw = w * h;
    if pixels.len() != 3 * hw {
        return Err(format!("pixels length {} != 3*{w}*{h}", pixels.len()));
    }
    let mut rgb = vec![0u8; 3 * hw];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            for ch in 0..3 {
                let v = (pixels[ch * hw + idx] * 0.5 + 0.5).clamp(0.0, 1.0);
                rgb[idx * 3 + ch] = (v * 255.0).round() as u8;
            }
        }
    }
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("encode PNG: {e}"))?;
    Ok(png)
}

/// Deterministic Box-Muller Gaussian samples seeded from `seed`.
pub fn gaussian_latents(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = (((next_u64() >> 11) as f64) + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}
