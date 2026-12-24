// Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.
// Ported to pure Rust for fLLM from huggingface/diffusers
// `src/diffusers/pipelines/flux2/pipeline_flux2_klein.py` and
// `src/diffusers/models/transformers/transformer_flux2.py` (Apache-2.0).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

//! Pure-Rust FLUX.2 Klein (`Flux2KleinPipeline`, e.g. `black-forest-labs/FLUX.2-klein-4B`) implementation.
//!
//! Reuses the shared diffusers loader, tensor ops, `Qwen3TextEncoder` (multi-layer hidden states
//! `(9, 18, 27)` for the 36-layer 4B encoder), `DiffusersTokenizer` (with chat template),
//! `FlowMatchEulerDiscreteScheduler` (`compute_empirical_mu`), `AutoencoderKL` (with `bn` stats),
//! `PromptCache`, `StepCache`, and LoRA overlay.
//!
//! On the device path every operation runs through `BackendSession`: no `*_cpu` function is
//! reachable when a device backend is active, prompt embeddings and latents stay on the device
//! across all denoising steps (1 latent upload and 1 latent download for the whole loop), and
//! fused projections (`ff.linear_in`, `single_transformer_blocks.*.attn.to_qkv_mlp_proj`, and
//! `single_transformer_blocks.*.attn.to_out`) are split at load time into zero-copy slices so
//! `linear_group_dev` and `swiglu_dev` execute without concat/split kernels or CPU fallbacks.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;

use crate::backend::{Backend, DeviceBuffer};

use super::formats::{infer_flux2_axes_dims, TensorFormat, UnifiedTensorStore};
use super::loader::{read_json, ModelIndex, TensorStore};
use super::ops::{
    apply_complex_rope, layer_norm_no_affine, multihead_attention, rms_norm, silu,
    BackendSession, BlockNorm, DeviceState, DeviceTracker, Linear,
};
use super::prompt_cache::PromptCache;
use super::scheduler::{compute_empirical_mu, FlowMatchEulerConfig, FlowMatchEulerScheduler};
use super::step_cache::{StepCache, FLUX2_SLOTS};
use super::text_encoder::Qwen3TextEncoder;
use super::tokenizer::DiffusersTokenizer;
use super::vae::AutoencoderKl;
use super::z_image::{gaussian_latents, pixels_nchw_to_png};
use super::{random_seed, ImageOutput, ImagePipeline, ImageRequest, StageTimings, WeightQuant};

const FLUX2_NORM: BlockNorm<'static> = BlockNorm::Layer { ones_key: "flux2.ln_ones" };
const DEFAULT_GUIDANCE_BASE: f32 = 4.0;
const DEFAULT_OUT_LAYERS: [usize; 3] = [9, 18, 27];
const DEFAULT_MAX_SEQ_LEN: usize = 512;

#[derive(Debug, Clone)]
pub struct Flux2TransformerConfig {
    pub patch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub attention_head_dim: usize,
    pub num_attention_heads: usize,
    pub joint_attention_dim: usize,
    pub timestep_guidance_channels: usize,
    pub mlp_ratio: f64,
    pub axes_dims_rope: [usize; 4],
    pub rope_theta: f64,
    pub eps: f32,
    pub guidance_embeds: bool,
}

impl Flux2TransformerConfig {
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        ((self.inner_dim() as f64) * self.mlp_ratio) as usize
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("transformer/config.json missing integer '{k}'"))
        };
        let in_channels = req_u("in_channels")?;
        let out_channels = v
            .get("out_channels")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(in_channels);
        let attention_head_dim = req_u("attention_head_dim")?;
        let axes_dims_rope = if let Some(arr) = v.get("axes_dims_rope").and_then(Value::as_array) {
            if arr.len() != 4 {
                return Err(format!(
                    "transformer/config.json 'axes_dims_rope' must have length 4, got {}",
                    arr.len()
                ));
            }
            [
                arr[0].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
                arr[1].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
                arr[2].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
                arr[3].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
            ]
        } else {
            [32, 32, 32, 32]
        };
        let rope_sum: usize = axes_dims_rope.iter().sum();
        if rope_sum != attention_head_dim {
            return Err(format!(
                "transformer/config.json: sum(axes_dims_rope)={rope_sum} != attention_head_dim={attention_head_dim}"
            ));
        }
        Ok(Self {
            patch_size: v.get("patch_size").and_then(Value::as_u64).unwrap_or(1) as usize,
            in_channels,
            out_channels,
            num_layers: req_u("num_layers")?,
            num_single_layers: req_u("num_single_layers")?,
            attention_head_dim,
            num_attention_heads: req_u("num_attention_heads")?,
            joint_attention_dim: req_u("joint_attention_dim")?,
            timestep_guidance_channels: v
                .get("timestep_guidance_channels")
                .and_then(Value::as_u64)
                .unwrap_or(256) as usize,
            mlp_ratio: v.get("mlp_ratio").and_then(Value::as_f64).unwrap_or(3.0),
            axes_dims_rope,
            rope_theta: v.get("rope_theta").and_then(Value::as_f64).unwrap_or(2000.0),
            eps: v.get("eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            guidance_embeds: v.get("guidance_embeds").and_then(Value::as_bool).unwrap_or(false),
        })
    }
}

/// Default `text_encoder_out_layers` for Qwen3: `(9, 18, 27)` for the real 36-layer 4B model,
/// or evenly spaced 1-based indices for smaller test fixtures matching `joint_attention_dim`.
pub fn resolve_out_layers(num_hidden_layers: usize, hidden_size: usize, joint_attention_dim: usize) -> Result<Vec<usize>, String> {
    if hidden_size == 0 || !joint_attention_dim.is_multiple_of(hidden_size) {
        return Err(format!(
            "FLUX.2: joint_attention_dim={joint_attention_dim} not divisible by text_encoder hidden_size={hidden_size}"
        ));
    }
    let count = joint_attention_dim / hidden_size;
    if count == 3 && num_hidden_layers >= 27 {
        return Ok(DEFAULT_OUT_LAYERS.to_vec());
    }
    if count > num_hidden_layers {
        return Err(format!(
            "FLUX.2: need {count} hidden layers from text_encoder, but model only has {num_hidden_layers}"
        ));
    }
    // Evenly spaced 1-based layers matching tiny fixtures (e.g. 4 layers & count=3 -> [1, 2, 3]).
    Ok((1..=count)
        .map(|i| (i * num_hidden_layers / (count + 1)).max(1).min(num_hidden_layers))
        .collect())
}

/// Sinusoidal timestep/guidance projection (`Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)`).
fn sinusoidal_embedding(val: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let ln_max = 10_000.0f32.ln();
    let mut emb = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-ln_max * (i as f32) / (half as f32)).exp();
        let arg = val * freq;
        emb[i] = arg.cos();
        emb[half + i] = arg.sin();
    }
    emb
}

/// Builds interleaved 4D RoPE `(cos, sin)` tables matching `Flux2PosEmbed` (`freqs_dtype=float64`).
pub fn build_flux2_rope(ids: &[[usize; 4]], theta: f64, axes_dims: [usize; 4]) -> (Vec<f32>, Vec<f32>) {
    let total_half: usize = axes_dims.iter().map(|d| d / 2).sum();
    let mut out_c = Vec::with_capacity(ids.len() * total_half);
    let mut out_s = Vec::with_capacity(ids.len() * total_half);
    let freqs: [Vec<f64>; 4] = std::array::from_fn(|ax| {
        let d = axes_dims[ax];
        (0..d / 2)
            .map(|i| 1.0f64 / theta.powf((2 * i) as f64 / (d as f64)))
            .collect()
    });
    for &[t, h, w, l] in ids {
        let coords = [t as f64, h as f64, w as f64, l as f64];
        for ax in 0..4 {
            let p = coords[ax];
            for &f in &freqs[ax] {
                let ang = p * f;
                out_c.push(ang.cos() as f32);
                out_s.push(ang.sin() as f32);
            }
        }
    }
    (out_c, out_s)
}

/// Builds 4D `[txt_ids, img_ids]` matching `Flux2KleinPipeline._prepare_text_ids` and `_prepare_latent_ids`.
pub fn build_flux2_ids(txt_len: usize, h_p: usize, w_p: usize) -> Vec<[usize; 4]> {
    let mut ids = Vec::with_capacity(txt_len + h_p * w_p);
    for l in 0..txt_len {
        ids.push([0, 0, 0, l]);
    }
    for hy in 0..h_p {
        for wx in 0..w_p {
            ids.push([0, hy, wx, 0]);
        }
    }
    ids
}

/// Patchifies & packs `[C, H, W]` -> `[H/2 * W/2, C * 4]` matching `Flux2KleinPipeline._patchify_latents` + `_pack_latents`.
pub fn pack_latents_flux2(latents: &[f32], c: usize, h_lat: usize, w_lat: usize) -> Result<Vec<f32>, String> {
    if !h_lat.is_multiple_of(2) || !w_lat.is_multiple_of(2) {
        return Err(format!("FLUX.2 latent dims ({h_lat}x{w_lat}) must be divisible by 2"));
    }
    if latents.len() != c * h_lat * w_lat {
        return Err(format!(
            "FLUX.2 pack_latents: length {} != {c}*{h_lat}*{w_lat}",
            latents.len()
        ));
    }
    let hp = h_lat / 2;
    let wp = w_lat / 2;
    let patch_c = c * 4;
    let mut out = vec![0.0f32; hp * wp * patch_c];
    for hy in 0..hp {
        for wx in 0..wp {
            let tok = hy * wp + wx;
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let dst_c = (ch * 2 + dy) * 2 + dx;
                        out[tok * patch_c + dst_c] =
                            latents[ch * h_lat * w_lat + (hy * 2 + dy) * w_lat + (wx * 2 + dx)];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Unpacks `[H/2 * W/2, C_bn]` into patchified NCHW `[C_bn, H/2, W/2]` matching `_unpack_latents_with_ids`.
pub fn unpack_latents_flux2_nchw(packed: &[f32], c_bn: usize, hp: usize, wp: usize) -> Result<Vec<f32>, String> {
    let hw = hp * wp;
    if packed.len() != hw * c_bn {
        return Err(format!(
            "FLUX.2 unpack_latents_nchw: length {} != {hp}*{wp}*{c_bn}",
            packed.len()
        ));
    }
    let mut out = vec![0.0f32; c_bn * hw];
    for tok in 0..hw {
        for ch in 0..c_bn {
            out[ch * hw + tok] = packed[tok * c_bn + ch];
        }
    }
    Ok(out)
}

/// Unpatchifies NCHW `[C * 4, H/2, W/2]` -> `[C, H, W]` matching `Flux2KleinPipeline._unpatchify_latents`.
pub fn unpatchify_latents_flux2(patchified: &[f32], c: usize, hp: usize, wp: usize) -> Result<Vec<f32>, String> {
    let c_bn = c * 4;
    let hw = hp * wp;
    if patchified.len() != c_bn * hw {
        return Err(format!(
            "FLUX.2 unpatchify_latents: length {} != {c_bn}*{hp}*{wp}",
            patchified.len()
        ));
    }
    let h_lat = hp * 2;
    let w_lat = wp * 2;
    let mut out = vec![0.0f32; c * h_lat * w_lat];
    for ch in 0..c {
        for dy in 0..2 {
            for dx in 0..2 {
                let src_c = (ch * 2 + dy) * 2 + dx;
                let src = &patchified[src_c * hw..(src_c + 1) * hw];
                for hy in 0..hp {
                    for wx in 0..wp {
                        let y = hy * 2 + dy;
                        let x = wx * 2 + dx;
                        out[ch * h_lat * w_lat + y * w_lat + x] = src[hy * wp + wx];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `linspace(1.0, 1.0 / steps, steps)` matching `Flux2KleinPipeline`.
pub fn default_flux2_sigmas(num_inference_steps: usize) -> Vec<f32> {
    if num_inference_steps == 0 {
        return Vec::new();
    }
    if num_inference_steps == 1 {
        return vec![1.0];
    }
    let end = 1.0f64 / (num_inference_steps as f64);
    (0..num_inference_steps)
        .map(|i| {
            let t = (i as f64) / ((num_inference_steps - 1) as f64);
            (1.0 + t * (end - 1.0)) as f32
        })
        .collect()
}

struct Mlp2NoBias {
    key_prefix: String,
    linear_1: Linear,
    linear_2: Linear,
}

impl Mlp2NoBias {
    fn take(
        store: &mut TensorStore,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        quant: WeightQuant,
    ) -> Result<Self, String> {
        Ok(Self {
            key_prefix: format!("flux2.{prefix}"),
            linear_1: store.take_linear(&format!("{prefix}.linear_1"), out_dim, in_dim, false, quant)?,
            linear_2: store.take_linear(&format!("{prefix}.linear_2"), out_dim, out_dim, false, quant)?,
        })
    }

    fn take_bfl(
        store: &mut UnifiedTensorStore,
        prefix: &str,
        canonical_prefix: &str,
        in_dim: usize,
        out_dim: usize,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            key_prefix: format!("flux2.{canonical_prefix}"),
            linear_1: store.take_linear_named(
                &format!("{prefix}.in_layer"),
                &format!("{canonical_prefix}.linear_1.weight"),
                out_dim,
                in_dim,
                false,
                quant,
                preserve_native,
            )?,
            linear_2: store.take_linear_named(
                &format!("{prefix}.out_layer"),
                &format!("{canonical_prefix}.linear_2.weight"),
                out_dim,
                out_dim,
                false,
                quant,
                preserve_native,
            )?,
        })
    }

    fn forward_dev(
        &self,
        x_dev: &DeviceBuffer,
        dim: usize,
        out_dev: &mut DeviceBuffer,
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let mut h = s.scratch_buf("fl2_mlp_h", dim)?;
        let mut a = match s.scratch_buf("fl2_mlp_a", dim) {
            Ok(b) => b,
            Err(e) => {
                s.return_scratch("fl2_mlp_h", h);
                return Err(e);
            }
        };
        let run = self
            .linear_1
            .forward_dev(&format!("{}.l1", self.key_prefix), x_dev, 1, &mut h, s)
            .and_then(|()| s.silu_dev(&h, dim, &mut a))
            .and_then(|()| {
                self.linear_2
                    .forward_dev(&format!("{}.l2", self.key_prefix), &a, 1, out_dev, s)
            });
        s.return_scratch("fl2_mlp_h", h);
        s.return_scratch("fl2_mlp_a", a);
        run
    }

    fn forward_host(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut h = self.linear_1.forward(x, 1)?;
        for v in &mut h {
            *v = silu(*v);
        }
        self.linear_2.forward(&h, 1)
    }

    fn release_host(&self) -> usize {
        self.linear_1.weight.release_host() + self.linear_2.weight.release_host()
    }
}

struct Flux2DoubleBlock {
    key_prefix: String,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    add_q: Linear,
    add_k: Linear,
    add_v: Linear,
    to_add_out: Linear,
    norm_added_q: Vec<f32>,
    norm_added_k: Vec<f32>,
    ff_gate: Linear,
    ff_up: Linear,
    ff_out: Linear,
    ff_ctx_gate: Linear,
    ff_ctx_up: Linear,
    ff_ctx_out: Linear,
}

impl Flux2DoubleBlock {
    fn take_diffusers(store: &mut TensorStore, idx: usize, cfg: &Flux2TransformerConfig, quant: WeightQuant) -> Result<Self, String> {
        let dp = format!("transformer_blocks.{idx}");
        let d = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let mlp_h = cfg.mlp_hidden_dim();

        let ff_in = store.take_weight_matrix(&format!("{dp}.ff.linear_in.weight"), 2 * mlp_h, d, quant)?;
        let ff_gate = Linear {
            weight: ff_in.slice_rows(&format!("{dp}.ff.linear_in.gate"), 0, mlp_h)?,
            bias: None,
        };
        let ff_up = Linear {
            weight: ff_in.slice_rows(&format!("{dp}.ff.linear_in.up"), mlp_h, mlp_h)?,
            bias: None,
        };
        let ffc_in = store.take_weight_matrix(&format!("{dp}.ff_context.linear_in.weight"), 2 * mlp_h, d, quant)?;
        let ff_ctx_gate = Linear {
            weight: ffc_in.slice_rows(&format!("{dp}.ff_context.linear_in.gate"), 0, mlp_h)?,
            bias: None,
        };
        let ff_ctx_up = Linear {
            weight: ffc_in.slice_rows(&format!("{dp}.ff_context.linear_in.up"), mlp_h, mlp_h)?,
            bias: None,
        };

        Ok(Self {
            key_prefix: format!("flux2.{dp}"),
            to_q: store.take_linear(&format!("{dp}.attn.to_q"), d, d, false, quant)?,
            to_k: store.take_linear(&format!("{dp}.attn.to_k"), d, d, false, quant)?,
            to_v: store.take_linear(&format!("{dp}.attn.to_v"), d, d, false, quant)?,
            to_out: store.take_linear(&format!("{dp}.attn.to_out.0"), d, d, false, quant)?,
            norm_q: store.take_vec(&format!("{dp}.attn.norm_q.weight"), hd)?,
            norm_k: store.take_vec(&format!("{dp}.attn.norm_k.weight"), hd)?,
            add_q: store.take_linear(&format!("{dp}.attn.add_q_proj"), d, d, false, quant)?,
            add_k: store.take_linear(&format!("{dp}.attn.add_k_proj"), d, d, false, quant)?,
            add_v: store.take_linear(&format!("{dp}.attn.add_v_proj"), d, d, false, quant)?,
            to_add_out: store.take_linear(&format!("{dp}.attn.to_add_out"), d, d, false, quant)?,
            norm_added_q: store.take_vec(&format!("{dp}.attn.norm_added_q.weight"), hd)?,
            norm_added_k: store.take_vec(&format!("{dp}.attn.norm_added_k.weight"), hd)?,
            ff_gate,
            ff_up,
            ff_out: store.take_linear(&format!("{dp}.ff.linear_out"), d, mlp_h, false, quant)?,
            ff_ctx_gate,
            ff_ctx_up,
            ff_ctx_out: store.take_linear(&format!("{dp}.ff_context.linear_out"), d, mlp_h, false, quant)?,
        })
    }

    fn take_bfl(
        store: &mut UnifiedTensorStore,
        idx: usize,
        cfg: &Flux2TransformerConfig,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Self, String> {
        let p = format!("double_blocks.{idx}");
        let dp = format!("transformer_blocks.{idx}");
        let d = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let mlp_h = cfg.mlp_hidden_dim();

        let (to_q, to_k, to_v) = store.take_fused_qkv(
            &format!("{p}.img_attn.qkv"),
            d,
            false,
            quant,
            preserve_native,
            (
                &format!("{dp}.attn.to_q.weight"),
                &format!("{dp}.attn.to_k.weight"),
                &format!("{dp}.attn.to_v.weight"),
            ),
        )?;
        let (add_q, add_k, add_v) = store.take_fused_qkv(
            &format!("{p}.txt_attn.qkv"),
            d,
            false,
            quant,
            preserve_native,
            (
                &format!("{dp}.attn.add_q_proj.weight"),
                &format!("{dp}.attn.add_k_proj.weight"),
                &format!("{dp}.attn.add_v_proj.weight"),
            ),
        )?;
        let ff_in = store.take_weight_matrix(&format!("{p}.img_mlp.0.weight"), 2 * mlp_h, d, quant, preserve_native)?;
        let ff_gate = Linear {
            weight: ff_in.slice_rows(&format!("{dp}.ff.linear_in.gate"), 0, mlp_h)?,
            bias: None,
        };
        let ff_up = Linear {
            weight: ff_in.slice_rows(&format!("{dp}.ff.linear_in.up"), mlp_h, mlp_h)?,
            bias: None,
        };
        let ffc_in = store.take_weight_matrix(&format!("{p}.txt_mlp.0.weight"), 2 * mlp_h, d, quant, preserve_native)?;
        let ff_ctx_gate = Linear {
            weight: ffc_in.slice_rows(&format!("{dp}.ff_context.linear_in.gate"), 0, mlp_h)?,
            bias: None,
        };
        let ff_ctx_up = Linear {
            weight: ffc_in.slice_rows(&format!("{dp}.ff_context.linear_in.up"), mlp_h, mlp_h)?,
            bias: None,
        };

        Ok(Self {
            key_prefix: format!("flux2.{dp}"),
            to_q,
            to_k,
            to_v,
            to_out: store.take_linear_named(
                &format!("{p}.img_attn.proj"),
                &format!("{dp}.attn.to_out.0.weight"),
                d,
                d,
                false,
                quant,
                preserve_native,
            )?,
            norm_q: store.take_vec(&format!("{p}.img_attn.norm.query_norm.scale"), hd)?,
            norm_k: store.take_vec(&format!("{p}.img_attn.norm.key_norm.scale"), hd)?,
            add_q,
            add_k,
            add_v,
            to_add_out: store.take_linear_named(
                &format!("{p}.txt_attn.proj"),
                &format!("{dp}.attn.to_add_out.weight"),
                d,
                d,
                false,
                quant,
                preserve_native,
            )?,
            norm_added_q: store.take_vec(&format!("{p}.txt_attn.norm.query_norm.scale"), hd)?,
            norm_added_k: store.take_vec(&format!("{p}.txt_attn.norm.key_norm.scale"), hd)?,
            ff_gate,
            ff_up,
            ff_out: store.take_linear_named(
                &format!("{p}.img_mlp.2"),
                &format!("{dp}.ff.linear_out.weight"),
                d,
                mlp_h,
                false,
                quant,
                preserve_native,
            )?,
            ff_ctx_gate,
            ff_ctx_up,
            ff_ctx_out: store.take_linear_named(
                &format!("{p}.txt_mlp.2"),
                &format!("{dp}.ff_context.linear_out.weight"),
                d,
                mlp_h,
                false,
                quant,
                preserve_native,
            )?,
        })
    }

    fn release_host(&self) -> usize {
        self.to_q.weight.release_host()
            + self.to_k.weight.release_host()
            + self.to_v.weight.release_host()
            + self.to_out.weight.release_host()
            + self.add_q.weight.release_host()
            + self.add_k.weight.release_host()
            + self.add_v.weight.release_host()
            + self.to_add_out.weight.release_host()
            + self.ff_gate.weight.release_host()
            + self.ff_up.weight.release_host()
            + self.ff_out.weight.release_host()
            + self.ff_ctx_gate.weight.release_host()
            + self.ff_ctx_up.weight.release_host()
            + self.ff_ctx_out.weight.release_host()
    }

    fn push_linear_layers(&self, out: &mut Vec<(String, usize, usize)>) {
        for lin in [
            &self.to_q,
            &self.to_k,
            &self.to_v,
            &self.to_out,
            &self.add_q,
            &self.add_k,
            &self.add_v,
            &self.to_add_out,
            &self.ff_gate,
            &self.ff_up,
            &self.ff_out,
            &self.ff_ctx_gate,
            &self.ff_ctx_up,
            &self.ff_ctx_out,
        ] {
            out.push((lin.weight.name().to_owned(), lin.weight.cols(), lin.weight.rows()));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &self,
        img: &mut DeviceBuffer,
        txt: &mut DeviceBuffer,
        img_len: usize,
        txt_len: usize,
        mod_img: &DeviceBuffer,
        mod_txt: &DeviceBuffer,
        cfg: &Flux2TransformerConfig,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let half = hd / 2;
        let eps = cfg.eps;
        let mlp_h = cfg.mlp_hidden_dim();
        let u_len = txt_len + img_len;
        let p = &self.key_prefix;

        let mut sb = s.scratch_buf("fl2_db_slice", d)?;
        let mut ln_img = s.scratch_buf("fl2_db_lni", img_len * d)?;
        let mut nx_img = s.scratch_buf("fl2_db_nxi", img_len * d)?;
        let mut ln_txt = s.scratch_buf("fl2_db_lnt", txt_len * d)?;
        let mut nx_txt = s.scratch_buf("fl2_db_nxt", txt_len * d)?;
        let mut iq = s.scratch_buf("fl2_db_iq", img_len * d)?;
        let mut ik = s.scratch_buf("fl2_db_ik", img_len * d)?;
        let mut iv = s.scratch_buf("fl2_db_iv", img_len * d)?;
        let mut tq = s.scratch_buf("fl2_db_tq", txt_len * d)?;
        let mut tk = s.scratch_buf("fl2_db_tk", txt_len * d)?;
        let mut tv = s.scratch_buf("fl2_db_tv", txt_len * d)?;
        let mut jq = s.scratch_buf("fl2_db_jq", u_len * d)?;
        let mut jk = s.scratch_buf("fl2_db_jk", u_len * d)?;
        let mut jv = s.scratch_buf("fl2_db_jv", u_len * d)?;
        let mut jattn = s.scratch_buf("fl2_db_jattn", u_len * d)?;
        let mut out_img = s.scratch_buf("fl2_db_oi", img_len * d)?;
        let mut out_txt = s.scratch_buf("fl2_db_ot", txt_len * d)?;
        let mut ffg_i = s.scratch_buf("fl2_db_ffgi", img_len * mlp_h)?;
        let mut ffu_i = s.scratch_buf("fl2_db_ffui", img_len * mlp_h)?;
        let mut ffa_i = s.scratch_buf("fl2_db_ffai", img_len * mlp_h)?;
        let mut ffg_t = s.scratch_buf("fl2_db_ffgt", txt_len * mlp_h)?;
        let mut ffu_t = s.scratch_buf("fl2_db_ffut", txt_len * mlp_h)?;
        let mut ffa_t = s.scratch_buf("fl2_db_ffat", txt_len * mlp_h)?;

        let run = (|| -> Result<(), String> {
            // Flux2Modulation order: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp).
            s.norm_modulate_dev(FLUX2_NORM, img, mod_img, d, Some(0), img_len, d, eps, &mut ln_img, &mut nx_img)?;
            s.norm_modulate_dev(FLUX2_NORM, txt, mod_txt, d, Some(0), txt_len, d, eps, &mut ln_txt, &mut nx_txt)?;

            let (qk, kk, vk) = (format!("{p}.to_q"), format!("{p}.to_k"), format!("{p}.to_v"));
            s.linear_group_dev(&nx_img, img_len, &mut [(qk.as_str(), &self.to_q, &mut iq), (kk.as_str(), &self.to_k, &mut ik), (vk.as_str(), &self.to_v, &mut iv)])?;
            let (aqk, akk, avk) = (format!("{p}.add_q"), format!("{p}.add_k"), format!("{p}.add_v"));
            s.linear_group_dev(&nx_txt, txt_len, &mut [(aqk.as_str(), &self.add_q, &mut tq), (akk.as_str(), &self.add_k, &mut tk), (avk.as_str(), &self.add_v, &mut tv)])?;

            // Apply separate QK RMSNorm + RoPE directly into joint [txt, img] buffers `jq`/`jk`.
            let txt_norms = (
                format!("{p}.norm_added_q"), self.norm_added_q.as_slice(),
                format!("{p}.norm_added_k"), self.norm_added_k.as_slice(),
            );
            let tdone = s.norm_rope_dev(
                [(txt_norms.0.as_str(), txt_norms.1), (txt_norms.2.as_str(), txt_norms.3)],
                &tq, &tk, (rope_key, cos, sin), 0, txt_len, h, hd, eps, &mut jq, &mut jk,
            )?;
            if !tdone {
                let mut tmp = s.scratch_buf("fl2_db_tqk", txt_len * d)?;
                let r1 = s.rms_norm_dev(&txt_norms.0, txt_norms.1, &tq, txt_len * h, hd, eps, &mut tmp);
                if r1.is_ok() { std::mem::swap(&mut tq, &mut tmp); }
                let r2 = r1.and_then(|()| s.rms_norm_dev(&txt_norms.2, txt_norms.3, &tk, txt_len * h, hd, eps, &mut tmp));
                if r2.is_ok() { std::mem::swap(&mut tk, &mut tmp); }
                s.return_scratch("fl2_db_tqk", tmp);
                r2?;
                let rk_t = format!("{rope_key}.txt.{txt_len}");
                s.rope_qk_dev(&rk_t, &cos[..txt_len * half], &sin[..txt_len * half], &mut tq, &mut tk, txt_len, h, h, hd, false)?;
                s.copy_f32_range(&mut jq, 0, &tq, 0, txt_len * d)?;
                s.copy_f32_range(&mut jk, 0, &tk, 0, txt_len * d)?;
            }

            let img_norms = (
                format!("{p}.norm_q"), self.norm_q.as_slice(),
                format!("{p}.norm_k"), self.norm_k.as_slice(),
            );
            let idone = s.norm_rope_dev(
                [(img_norms.0.as_str(), img_norms.1), (img_norms.2.as_str(), img_norms.3)],
                &iq, &ik, (rope_key, cos, sin), txt_len, img_len, h, hd, eps, &mut jq, &mut jk,
            )?;
            if !idone {
                let mut tmp = s.scratch_buf("fl2_db_iqk", img_len * d)?;
                let r1 = s.rms_norm_dev(&img_norms.0, img_norms.1, &iq, img_len * h, hd, eps, &mut tmp);
                if r1.is_ok() { std::mem::swap(&mut iq, &mut tmp); }
                let r2 = r1.and_then(|()| s.rms_norm_dev(&img_norms.2, img_norms.3, &ik, img_len * h, hd, eps, &mut tmp));
                if r2.is_ok() { std::mem::swap(&mut ik, &mut tmp); }
                s.return_scratch("fl2_db_iqk", tmp);
                r2?;
                let rk_i = format!("{rope_key}.img.{img_len}");
                s.rope_qk_dev(&rk_i, &cos[txt_len * half..], &sin[txt_len * half..], &mut iq, &mut ik, img_len, h, h, hd, false)?;
                s.copy_f32_range(&mut jq, txt_len * d, &iq, 0, img_len * d)?;
                s.copy_f32_range(&mut jk, txt_len * d, &ik, 0, img_len * d)?;
            }

            // Concatenate values [txt, img] for joint attention.
            s.copy_f32_range(&mut jv, 0, &tv, 0, txt_len * d)?;
            s.copy_f32_range(&mut jv, txt_len * d, &iv, 0, img_len * d)?;

            s.attn_bidirectional_dev(&jq, &jk, &jv, u_len, h, h, hd, &mut jattn)?;
            s.slice_vec_dev(&jattn, 0, txt_len * d, &mut out_txt)?;
            s.slice_vec_dev(&jattn, txt_len * d, img_len * d, &mut out_img)?;

            // Image attention output + gated residual.
            self.to_out.forward_dev(&format!("{p}.to_out"), &out_img, img_len, &mut nx_img, s)?;
            s.slice_vec_dev(mod_img, 2 * d, d, &mut sb)?;
            s.row_gate_residual_dev(img, &nx_img, &sb, img_len, d)?;

            // Text attention output + gated residual.
            self.to_add_out.forward_dev(&format!("{p}.to_add_out"), &out_txt, txt_len, &mut nx_txt, s)?;
            s.slice_vec_dev(mod_txt, 2 * d, d, &mut sb)?;
            s.row_gate_residual_dev(txt, &nx_txt, &sb, txt_len, d)?;

            // Image SwiGLU FFN.
            s.norm_modulate_dev(FLUX2_NORM, img, mod_img, 4 * d, Some(3 * d), img_len, d, eps, &mut ln_img, &mut nx_img)?;
            let (fgk, fuk) = (format!("{p}.ff_gate"), format!("{p}.ff_up"));
            s.linear_group_dev(&nx_img, img_len, &mut [(fgk.as_str(), &self.ff_gate, &mut ffg_i), (fuk.as_str(), &self.ff_up, &mut ffu_i)])?;
            s.swiglu_dev(&ffg_i, &ffu_i, img_len * mlp_h, &mut ffa_i)?;
            self.ff_out.forward_dev(&format!("{p}.ff_out"), &ffa_i, img_len, &mut out_img, s)?;
            s.slice_vec_dev(mod_img, 5 * d, d, &mut sb)?;
            s.row_gate_residual_dev(img, &out_img, &sb, img_len, d)?;

            // Text SwiGLU FFN.
            s.norm_modulate_dev(FLUX2_NORM, txt, mod_txt, 4 * d, Some(3 * d), txt_len, d, eps, &mut ln_txt, &mut nx_txt)?;
            let (cgk, cuk) = (format!("{p}.ff_ctx_gate"), format!("{p}.ff_ctx_up"));
            s.linear_group_dev(&nx_txt, txt_len, &mut [(cgk.as_str(), &self.ff_ctx_gate, &mut ffg_t), (cuk.as_str(), &self.ff_ctx_up, &mut ffu_t)])?;
            s.swiglu_dev(&ffg_t, &ffu_t, txt_len * mlp_h, &mut ffa_t)?;
            self.ff_ctx_out.forward_dev(&format!("{p}.ff_ctx_out"), &ffa_t, txt_len, &mut out_txt, s)?;
            s.slice_vec_dev(mod_txt, 5 * d, d, &mut sb)?;
            s.row_gate_residual_dev(txt, &out_txt, &sb, txt_len, d)
        })();

        s.return_scratch("fl2_db_slice", sb);
        s.return_scratch("fl2_db_lni", ln_img);
        s.return_scratch("fl2_db_nxi", nx_img);
        s.return_scratch("fl2_db_lnt", ln_txt);
        s.return_scratch("fl2_db_nxt", nx_txt);
        s.return_scratch("fl2_db_iq", iq);
        s.return_scratch("fl2_db_ik", ik);
        s.return_scratch("fl2_db_iv", iv);
        s.return_scratch("fl2_db_tq", tq);
        s.return_scratch("fl2_db_tk", tk);
        s.return_scratch("fl2_db_tv", tv);
        s.return_scratch("fl2_db_jq", jq);
        s.return_scratch("fl2_db_jk", jk);
        s.return_scratch("fl2_db_jv", jv);
        s.return_scratch("fl2_db_jattn", jattn);
        s.return_scratch("fl2_db_oi", out_img);
        s.return_scratch("fl2_db_ot", out_txt);
        s.return_scratch("fl2_db_ffgi", ffg_i);
        s.return_scratch("fl2_db_ffui", ffu_i);
        s.return_scratch("fl2_db_ffai", ffa_i);
        s.return_scratch("fl2_db_ffgt", ffg_t);
        s.return_scratch("fl2_db_ffut", ffu_t);
        s.return_scratch("fl2_db_ffat", ffa_t);
        run
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_host(
        &self,
        img: &mut [f32],
        txt: &mut [f32],
        img_len: usize,
        txt_len: usize,
        mod_img: &[f32],
        mod_txt: &[f32],
        cfg: &Flux2TransformerConfig,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let half = hd / 2;
        let eps = cfg.eps;
        let u_len = txt_len + img_len;

        let mut nx_i = layer_norm_no_affine(img, img_len, d, eps);
        apply_shift_scale(&mut nx_i, img_len, d, &mod_img[0..d], &mod_img[d..2 * d]);
        let mut nx_t = layer_norm_no_affine(txt, txt_len, d, eps);
        apply_shift_scale(&mut nx_t, txt_len, d, &mod_txt[0..d], &mod_txt[d..2 * d]);

        let mut iq = rms_norm(&self.to_q.forward(&nx_i, img_len)?, img_len * h, hd, Some(&self.norm_q), eps);
        let mut ik = rms_norm(&self.to_k.forward(&nx_i, img_len)?, img_len * h, hd, Some(&self.norm_k), eps);
        let iv = self.to_v.forward(&nx_i, img_len)?;
        let mut tq = rms_norm(&self.add_q.forward(&nx_t, txt_len)?, txt_len * h, hd, Some(&self.norm_added_q), eps);
        let mut tk = rms_norm(&self.add_k.forward(&nx_t, txt_len)?, txt_len * h, hd, Some(&self.norm_added_k), eps);
        let tv = self.add_v.forward(&nx_t, txt_len)?;

        apply_complex_rope(&mut tq, txt_len, h, hd, &cos[..txt_len * half], &sin[..txt_len * half]);
        apply_complex_rope(&mut tk, txt_len, h, hd, &cos[..txt_len * half], &sin[..txt_len * half]);
        apply_complex_rope(&mut iq, img_len, h, hd, &cos[txt_len * half..], &sin[txt_len * half..]);
        apply_complex_rope(&mut ik, img_len, h, hd, &cos[txt_len * half..], &sin[txt_len * half..]);

        let mut jq = Vec::with_capacity(u_len * d);
        jq.extend_from_slice(&tq);
        jq.extend_from_slice(&iq);
        let mut jk = Vec::with_capacity(u_len * d);
        jk.extend_from_slice(&tk);
        jk.extend_from_slice(&ik);
        let mut jv = Vec::with_capacity(u_len * d);
        jv.extend_from_slice(&tv);
        jv.extend_from_slice(&iv);

        let attn = multihead_attention(&jq, &jk, &jv, u_len, h, h, hd, None, false);
        let t_out = self.to_add_out.forward(&attn[..txt_len * d], txt_len)?;
        let i_out = self.to_out.forward(&attn[txt_len * d..], img_len)?;
        apply_gate_res(img, &i_out, &mod_img[2 * d..3 * d], img_len, d);
        apply_gate_res(txt, &t_out, &mod_txt[2 * d..3 * d], txt_len, d);

        let mut f_i = layer_norm_no_affine(img, img_len, d, eps);
        apply_shift_scale(&mut f_i, img_len, d, &mod_img[3 * d..4 * d], &mod_img[4 * d..5 * d]);
        let mut g_i = self.ff_gate.forward(&f_i, img_len)?;
        let u_i = self.ff_up.forward(&f_i, img_len)?;
        crate::cpu_elementwise::swiglu(&mut g_i, &u_i);
        let fo_i = self.ff_out.forward(&g_i, img_len)?;
        apply_gate_res(img, &fo_i, &mod_img[5 * d..6 * d], img_len, d);

        let mut f_t = layer_norm_no_affine(txt, txt_len, d, eps);
        apply_shift_scale(&mut f_t, txt_len, d, &mod_txt[3 * d..4 * d], &mod_txt[4 * d..5 * d]);
        let mut g_t = self.ff_ctx_gate.forward(&f_t, txt_len)?;
        let u_t = self.ff_ctx_up.forward(&f_t, txt_len)?;
        crate::cpu_elementwise::swiglu(&mut g_t, &u_t);
        let fo_t = self.ff_ctx_out.forward(&g_t, txt_len)?;
        apply_gate_res(txt, &fo_t, &mod_txt[5 * d..6 * d], txt_len, d);
        Ok(())
    }
}

struct Flux2SingleBlock {
    key_prefix: String,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    mlp_gate: Linear,
    mlp_up: Linear,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    out_attn: Linear,
    out_mlp: Linear,
    mlp_dim: usize,
}

impl Flux2SingleBlock {
    fn from_fused_weights(
        dp: &str,
        qkv_mlp: &super::ops::WeightMatrix,
        to_out: &super::ops::WeightMatrix,
        norm_q: Vec<f32>,
        norm_k: Vec<f32>,
        d: usize,
        mlp_dim: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            key_prefix: format!("flux2.{dp}"),
            to_q: Linear { weight: qkv_mlp.slice_rows(&format!("{dp}.attn.to_q"), 0, d)?, bias: None },
            to_k: Linear { weight: qkv_mlp.slice_rows(&format!("{dp}.attn.to_k"), d, d)?, bias: None },
            to_v: Linear { weight: qkv_mlp.slice_rows(&format!("{dp}.attn.to_v"), 2 * d, d)?, bias: None },
            mlp_gate: Linear { weight: qkv_mlp.slice_rows(&format!("{dp}.attn.mlp_gate"), 3 * d, mlp_dim)?, bias: None },
            mlp_up: Linear { weight: qkv_mlp.slice_rows(&format!("{dp}.attn.mlp_up"), 3 * d + mlp_dim, mlp_dim)?, bias: None },
            norm_q,
            norm_k,
            out_attn: Linear { weight: to_out.slice_cols(&format!("{dp}.attn.to_out.attn"), 0, d)?, bias: None },
            out_mlp: Linear { weight: to_out.slice_cols(&format!("{dp}.attn.to_out.mlp"), d, mlp_dim)?, bias: None },
            mlp_dim,
        })
    }

    fn take_diffusers(store: &mut TensorStore, idx: usize, cfg: &Flux2TransformerConfig, quant: WeightQuant) -> Result<Self, String> {
        let dp = format!("single_transformer_blocks.{idx}");
        let d = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let mlp_dim = cfg.mlp_hidden_dim();
        let qkv_mlp = store.take_weight_matrix(
            &format!("{dp}.attn.to_qkv_mlp_proj.weight"),
            3 * d + 2 * mlp_dim,
            d,
            quant,
        )?;
        let to_out = store.take_weight_matrix(
            &format!("{dp}.attn.to_out.weight"),
            d,
            d + mlp_dim,
            quant,
        )?;
        let norm_q = store.take_vec(&format!("{dp}.attn.norm_q.weight"), hd)?;
        let norm_k = store.take_vec(&format!("{dp}.attn.norm_k.weight"), hd)?;
        Self::from_fused_weights(&dp, &qkv_mlp, &to_out, norm_q, norm_k, d, mlp_dim)
    }

    fn take_bfl(
        store: &mut UnifiedTensorStore,
        idx: usize,
        cfg: &Flux2TransformerConfig,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Self, String> {
        let p = format!("single_blocks.{idx}");
        let dp = format!("single_transformer_blocks.{idx}");
        let d = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let mlp_dim = cfg.mlp_hidden_dim();
        let qkv_mlp = store.take_weight_matrix(
            &format!("{p}.linear1.weight"),
            3 * d + 2 * mlp_dim,
            d,
            quant,
            preserve_native,
        )?;
        let to_out = store.take_weight_matrix(
            &format!("{p}.linear2.weight"),
            d,
            d + mlp_dim,
            quant,
            preserve_native,
        )?;
        let norm_q = store.take_vec(&format!("{p}.norm.query_norm.scale"), hd)?;
        let norm_k = store.take_vec(&format!("{p}.norm.key_norm.scale"), hd)?;
        Self::from_fused_weights(&dp, &qkv_mlp, &to_out, norm_q, norm_k, d, mlp_dim)
    }

    fn release_host(&self) -> usize {
        self.to_q.weight.release_host()
            + self.to_k.weight.release_host()
            + self.to_v.weight.release_host()
            + self.mlp_gate.weight.release_host()
            + self.mlp_up.weight.release_host()
            + self.out_attn.weight.release_host()
            + self.out_mlp.weight.release_host()
    }

    fn push_linear_layers(&self, out: &mut Vec<(String, usize, usize)>) {
        for lin in [
            &self.to_q,
            &self.to_k,
            &self.to_v,
            &self.mlp_gate,
            &self.mlp_up,
            &self.out_attn,
            &self.out_mlp,
        ] {
            out.push((lin.weight.name().to_owned(), lin.weight.cols(), lin.weight.rows()));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &self,
        x: &mut DeviceBuffer,
        u_len: usize,
        mod_single: &DeviceBuffer,
        cfg: &Flux2TransformerConfig,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let eps = cfg.eps;
        let p = &self.key_prefix;

        let mut sb = s.scratch_buf("fl2_sb_slice", d)?;
        let mut ln = s.scratch_buf("fl2_sb_ln", u_len * d)?;
        let mut nx = s.scratch_buf("fl2_sb_nx", u_len * d)?;
        let mut q = s.scratch_buf("fl2_sb_q", u_len * d)?;
        let mut k = s.scratch_buf("fl2_sb_k", u_len * d)?;
        let mut v = s.scratch_buf("fl2_sb_v", u_len * d)?;
        let mut mg = s.scratch_buf("fl2_sb_mg", u_len * self.mlp_dim)?;
        let mut mu = s.scratch_buf("fl2_sb_mu", u_len * self.mlp_dim)?;
        let mut ma = s.scratch_buf("fl2_sb_ma", u_len * self.mlp_dim)?;
        let mut attn = s.scratch_buf("fl2_sb_attn", u_len * d)?;
        let mut out_a = s.scratch_buf("fl2_sb_outa", u_len * d)?;
        let mut out_m = s.scratch_buf("fl2_sb_outm", u_len * d)?;

        let run = (|| -> Result<(), String> {
            // Single stream modulation order: (shift, scale, gate).
            s.norm_modulate_dev(FLUX2_NORM, x, mod_single, d, Some(0), u_len, d, eps, &mut ln, &mut nx)?;
            let (qk, kk, vk, gk, uk) = (
                format!("{p}.to_q"), format!("{p}.to_k"), format!("{p}.to_v"),
                format!("{p}.mlp_gate"), format!("{p}.mlp_up"),
            );
            s.linear_group_dev(
                &nx,
                u_len,
                &mut [
                    (qk.as_str(), &self.to_q, &mut q),
                    (kk.as_str(), &self.to_k, &mut k),
                    (vk.as_str(), &self.to_v, &mut v),
                    (gk.as_str(), &self.mlp_gate, &mut mg),
                    (uk.as_str(), &self.mlp_up, &mut mu),
                ],
            )?;

            let nqk = format!("{p}.norm_q");
            let nkk = format!("{p}.norm_k");
            let mut rq = s.scratch_buf("fl2_sb_rq", u_len * d)?;
            let mut rk = match s.scratch_buf("fl2_sb_rk", u_len * d) {
                Ok(b) => b,
                Err(e) => {
                    s.return_scratch("fl2_sb_rq", rq);
                    return Err(e);
                }
            };
            let done = s.norm_rope_dev(
                [(nqk.as_str(), self.norm_q.as_slice()), (nkk.as_str(), self.norm_k.as_slice())],
                &q, &k, (rope_key, cos, sin), 0, u_len, h, hd, eps, &mut rq, &mut rk,
            );
            if done == Ok(true) {
                std::mem::swap(&mut q, &mut rq);
                std::mem::swap(&mut k, &mut rk);
            }
            s.return_scratch("fl2_sb_rq", rq);
            s.return_scratch("fl2_sb_rk", rk);
            if !done? {
                let mut tmp = s.scratch_buf("fl2_sb_qk", u_len * d)?;
                let r1 = s.rms_norm_dev(&nqk, &self.norm_q, &q, u_len * h, hd, eps, &mut tmp);
                if r1.is_ok() { std::mem::swap(&mut q, &mut tmp); }
                let r2 = r1.and_then(|()| s.rms_norm_dev(&nkk, &self.norm_k, &k, u_len * h, hd, eps, &mut tmp));
                if r2.is_ok() { std::mem::swap(&mut k, &mut tmp); }
                s.return_scratch("fl2_sb_qk", tmp);
                r2?;
                s.rope_qk_dev(rope_key, cos, sin, &mut q, &mut k, u_len, h, h, hd, false)?;
            }

            s.attn_bidirectional_dev(&q, &k, &v, u_len, h, h, hd, &mut attn)?;
            s.swiglu_dev(&mg, &mu, u_len * self.mlp_dim, &mut ma)?;
            // Exact split output projection: [W_attn, W_mlp] @ [attn; mlp] = W_attn @ attn + W_mlp @ mlp.
            self.out_attn.forward_dev(&format!("{p}.out_attn"), &attn, u_len, &mut out_a, s)?;
            self.out_mlp.forward_dev(&format!("{p}.out_mlp"), &ma, u_len, &mut out_m, s)?;
            s.residual_add_dev(&mut out_a, &out_m, u_len * d, 1.0)?;
            s.slice_vec_dev(mod_single, 2 * d, d, &mut sb)?;
            s.row_gate_residual_dev(x, &out_a, &sb, u_len, d)
        })();

        s.return_scratch("fl2_sb_slice", sb);
        s.return_scratch("fl2_sb_ln", ln);
        s.return_scratch("fl2_sb_nx", nx);
        s.return_scratch("fl2_sb_q", q);
        s.return_scratch("fl2_sb_k", k);
        s.return_scratch("fl2_sb_v", v);
        s.return_scratch("fl2_sb_mg", mg);
        s.return_scratch("fl2_sb_mu", mu);
        s.return_scratch("fl2_sb_ma", ma);
        s.return_scratch("fl2_sb_attn", attn);
        s.return_scratch("fl2_sb_outa", out_a);
        s.return_scratch("fl2_sb_outm", out_m);
        run
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_host(
        &self,
        x: &mut [f32],
        u_len: usize,
        mod_single: &[f32],
        cfg: &Flux2TransformerConfig,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let eps = cfg.eps;

        let mut nx = layer_norm_no_affine(x, u_len, d, eps);
        apply_shift_scale(&mut nx, u_len, d, &mod_single[0..d], &mod_single[d..2 * d]);

        let mut q = rms_norm(&self.to_q.forward(&nx, u_len)?, u_len * h, hd, Some(&self.norm_q), eps);
        let mut k = rms_norm(&self.to_k.forward(&nx, u_len)?, u_len * h, hd, Some(&self.norm_k), eps);
        let v = self.to_v.forward(&nx, u_len)?;
        apply_complex_rope(&mut q, u_len, h, hd, cos, sin);
        apply_complex_rope(&mut k, u_len, h, hd, cos, sin);
        let attn = multihead_attention(&q, &k, &v, u_len, h, h, hd, None, false);

        let mut mg = self.mlp_gate.forward(&nx, u_len)?;
        let mu = self.mlp_up.forward(&nx, u_len)?;
        crate::cpu_elementwise::swiglu(&mut mg, &mu);

        let mut out = self.out_attn.forward(&attn, u_len)?;
        let out_m = self.out_mlp.forward(&mg, u_len)?;
        for (a, b) in out.iter_mut().zip(out_m.iter()) {
            *a += *b;
        }
        apply_gate_res(x, &out, &mod_single[2 * d..3 * d], u_len, d);
        Ok(())
    }
}

#[inline]
fn apply_shift_scale(x: &mut [f32], rows: usize, dim: usize, shift: &[f32], scale: &[f32]) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        for i in 0..dim {
            row[i] = row[i] * (1.0 + scale[i]) + shift[i];
        }
    }
}

#[inline]
fn apply_gate_res(x: &mut [f32], branch: &[f32], gate: &[f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let dst = &mut x[r * dim..(r + 1) * dim];
        let src = &branch[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dst[i] += gate[i] * src[i];
        }
    }
}

/// Loaded `Flux2Transformer2DModel` (`FLUX.2-klein-4B`, `FLUX.2-klein-9B`, and base variants).
pub struct Flux2Transformer {
    pub config: Flux2TransformerConfig,
    x_embedder: Linear,
    context_embedder: Linear,
    timestep_embedder: Mlp2NoBias,
    guidance_embedder: Option<Mlp2NoBias>,
    double_mod_img: Linear,
    double_mod_txt: Linear,
    single_mod: Linear,
    transformer_blocks: Vec<Flux2DoubleBlock>,
    single_transformer_blocks: Vec<Flux2SingleBlock>,
    norm_out_lin: Linear,
    proj_out: Linear,
    pub tensors_loaded: usize,
}

fn infer_flux2_config(
    store: &UnifiedTensorStore,
    format: TensorFormat,
) -> Result<Flux2TransformerConfig, String> {
    let is_bfl = format == TensorFormat::Flux2Bfl;
    let img_in = store
        .shape_of(if is_bfl { "img_in.weight" } else { "x_embedder.weight" })
        .ok_or("transformer: missing img_in / x_embedder weight")?;
    let txt_in = store
        .shape_of(if is_bfl { "txt_in.weight" } else { "context_embedder.weight" })
        .ok_or("transformer: missing txt_in / context_embedder weight")?;
    let time_in = store
        .shape_of(if is_bfl {
            "time_in.in_layer.weight"
        } else {
            "time_guidance_embed.timestep_embedder.linear_1.weight"
        })
        .ok_or("transformer: missing time_in / timestep_embedder weight")?;
    let out_proj = store
        .shape_of(if is_bfl { "final_layer.linear.weight" } else { "proj_out.weight" })
        .ok_or("transformer: missing final_layer.linear / proj_out weight")?;
    let qn = store
        .shape_of(if is_bfl {
            "double_blocks.0.img_attn.norm.query_norm.scale"
        } else {
            "transformer_blocks.0.attn.norm_q.weight"
        })
        .ok_or("transformer: missing double-block query norm weight")?;
    let mlp0 = store
        .shape_of(if is_bfl {
            "double_blocks.0.img_mlp.0.weight"
        } else {
            "transformer_blocks.0.ff.linear_in.weight"
        })
        .ok_or("transformer: missing double-block mlp input weight")?;
    let d = img_in[0];
    let in_channels = img_in[1];
    let out_channels = out_proj[0];
    let joint_attention_dim = txt_in[1];
    let timestep_guidance_channels = time_in[1];
    let attention_head_dim = qn[0];
    if attention_head_dim == 0 || !d.is_multiple_of(attention_head_dim) {
        return Err(format!(
            "transformer: inner_dim={d} not divisible by attention_head_dim={attention_head_dim}"
        ));
    }
    let num_attention_heads = d / attention_head_dim;
    let mlp_ratio = ((mlp0[0] / 2) as f64) / (d as f64);
    let num_layers = if is_bfl {
        store.count_indexed_blocks("double_blocks", "img_attn.qkv.weight")
    } else {
        store.count_indexed_blocks("transformer_blocks", "attn.to_q.weight")
    };
    let num_single_layers = if is_bfl {
        store.count_indexed_blocks("single_blocks", "linear1.weight")
    } else {
        store.count_indexed_blocks("single_transformer_blocks", "attn.to_qkv_mlp_proj.weight")
    };
    let guidance_embeds = if is_bfl {
        store.contains("guidance_in.in_layer.weight")
    } else {
        store.contains("time_guidance_embed.guidance_embedder.linear_1.weight")
    };
    let axes_dims_rope = infer_flux2_axes_dims(attention_head_dim)?;
    Ok(Flux2TransformerConfig {
        patch_size: 1,
        in_channels,
        out_channels,
        num_layers,
        num_single_layers,
        attention_head_dim,
        num_attention_heads,
        joint_attention_dim,
        timestep_guidance_channels,
        mlp_ratio,
        axes_dims_rope,
        rope_theta: 2000.0,
        eps: 1e-6,
        guidance_embeds,
    })
}

impl Flux2Transformer {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = Flux2TransformerConfig::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "transformer")?;
        let d = cfg.inner_dim();
        let x_embedder = store.take_linear("x_embedder", d, cfg.in_channels, false, quant)?;
        let context_embedder = store.take_linear("context_embedder", d, cfg.joint_attention_dim, false, quant)?;
        let timestep_embedder = Mlp2NoBias::take(
            &mut store,
            "time_guidance_embed.timestep_embedder",
            cfg.timestep_guidance_channels,
            d,
            quant,
        )?;
        let guidance_embedder = if cfg.guidance_embeds {
            Some(Mlp2NoBias::take(
                &mut store,
                "time_guidance_embed.guidance_embedder",
                cfg.timestep_guidance_channels,
                d,
                quant,
            )?)
        } else {
            None
        };
        let double_mod_img = store.take_linear("double_stream_modulation_img.linear", 6 * d, d, false, quant)?;
        let double_mod_txt = store.take_linear("double_stream_modulation_txt.linear", 6 * d, d, false, quant)?;
        let single_mod = store.take_linear("single_stream_modulation.linear", 3 * d, d, false, quant)?;

        let mut transformer_blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            transformer_blocks.push(Flux2DoubleBlock::take_diffusers(&mut store, i, &cfg, quant)?);
        }
        let mut single_transformer_blocks = Vec::with_capacity(cfg.num_single_layers);
        for i in 0..cfg.num_single_layers {
            single_transformer_blocks.push(Flux2SingleBlock::take_diffusers(&mut store, i, &cfg, quant)?);
        }
        let norm_out_lin = store.take_linear("norm_out.linear", 2 * d, d, false, quant)?;
        let proj_out = store.take_linear("proj_out", cfg.out_channels, d, false, quant)?;
        let tensors_loaded = store.finish_strict()?;

        Ok(Self {
            config: cfg,
            x_embedder,
            context_embedder,
            timestep_embedder,
            guidance_embedder,
            double_mod_img,
            double_mod_txt,
            single_mod,
            transformer_blocks,
            single_transformer_blocks,
            norm_out_lin,
            proj_out,
            tensors_loaded,
        })
    }

    /// Loads a FLUX.2 transformer from a single `.safetensors` or `.gguf` file (BFL/ComfyUI/unsloth layout).
    pub fn load_single_file(
        path: &Path,
        quant: WeightQuant,
        cfg_override: Option<&Flux2TransformerConfig>,
    ) -> Result<Self, String> {
        let mut store = UnifiedTensorStore::open_file(path, "transformer")?;
        let preserve_native = true;
        let shapes = store.tensor_shapes();
        let (family, format) = super::formats::detect_family(&shapes)?;
        if !family.is_flux2() {
            return Err(format!("expected FLUX.2 transformer file, detected {}", family.as_str()));
        }
        if format != TensorFormat::Flux2Bfl {
            return Err(format!("single-file FLUX.2 loader expects BFL/ComfyUI layout, got {}", format.as_str()));
        }
        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_flux2_config(&store, format)?,
        };
        let d = cfg.inner_dim();
        let x_embedder = store.take_linear_named("img_in", "x_embedder.weight", d, cfg.in_channels, false, quant, preserve_native)?;
        let context_embedder = store.take_linear_named("txt_in", "context_embedder.weight", d, cfg.joint_attention_dim, false, quant, preserve_native)?;
        let timestep_embedder = Mlp2NoBias::take_bfl(
            &mut store,
            "time_in",
            "time_guidance_embed.timestep_embedder",
            cfg.timestep_guidance_channels,
            d,
            quant,
            preserve_native,
        )?;
        let guidance_embedder = if cfg.guidance_embeds {
            Some(Mlp2NoBias::take_bfl(
                &mut store,
                "guidance_in",
                "time_guidance_embed.guidance_embedder",
                cfg.timestep_guidance_channels,
                d,
                quant,
                preserve_native,
            )?)
        } else {
            None
        };
        let double_mod_img = store.take_linear_named(
            "double_stream_modulation_img.lin",
            "double_stream_modulation_img.linear.weight",
            6 * d,
            d,
            false,
            quant,
            preserve_native,
        )?;
        let double_mod_txt = store.take_linear_named(
            "double_stream_modulation_txt.lin",
            "double_stream_modulation_txt.linear.weight",
            6 * d,
            d,
            false,
            quant,
            preserve_native,
        )?;
        let single_mod = store.take_linear_named(
            "single_stream_modulation.lin",
            "single_stream_modulation.linear.weight",
            3 * d,
            d,
            false,
            quant,
            preserve_native,
        )?;
        let mut transformer_blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            transformer_blocks.push(Flux2DoubleBlock::take_bfl(&mut store, i, &cfg, quant, preserve_native)?);
        }
        let mut single_transformer_blocks = Vec::with_capacity(cfg.num_single_layers);
        for i in 0..cfg.num_single_layers {
            single_transformer_blocks.push(Flux2SingleBlock::take_bfl(&mut store, i, &cfg, quant, preserve_native)?);
        }
        let norm_out_lin = store.take_swapped_halves_linear_no_bias(
            "final_layer.adaLN_modulation.1",
            "norm_out.linear.weight",
            2 * d,
            d,
            quant,
            preserve_native,
        )?;
        let proj_out = store.take_linear_named("final_layer.linear", "proj_out.weight", cfg.out_channels, d, false, quant, preserve_native)?;
        let tensors_loaded = store.finish_strict()?;

        Ok(Self {
            config: cfg,
            x_embedder,
            context_embedder,
            timestep_embedder,
            guidance_embedder,
            double_mod_img,
            double_mod_txt,
            single_mod,
            transformer_blocks,
            single_transformer_blocks,
            norm_out_lin,
            proj_out,
            tensors_loaded,
        })
    }

    pub fn release_host_weights(&self) -> usize {
        let mut freed = self.x_embedder.weight.release_host()
            + self.context_embedder.weight.release_host()
            + self.timestep_embedder.release_host()
            + self.double_mod_img.weight.release_host()
            + self.double_mod_txt.weight.release_host()
            + self.single_mod.weight.release_host()
            + self.norm_out_lin.weight.release_host()
            + self.proj_out.weight.release_host();
        if let Some(g) = &self.guidance_embedder {
            freed += g.release_host();
        }
        for b in &self.transformer_blocks {
            freed += b.release_host();
        }
        for b in &self.single_transformer_blocks {
            freed += b.release_host();
        }
        freed
    }

    pub fn linear_layers(&self) -> Vec<(String, usize, usize)> {
        let mut out = Vec::new();
        for lin in [
            &self.x_embedder,
            &self.context_embedder,
            &self.timestep_embedder.linear_1,
            &self.timestep_embedder.linear_2,
            &self.double_mod_img,
            &self.double_mod_txt,
            &self.single_mod,
            &self.norm_out_lin,
            &self.proj_out,
        ] {
            out.push((lin.weight.name().to_owned(), lin.weight.cols(), lin.weight.rows()));
        }
        if let Some(g) = &self.guidance_embedder {
            out.push((g.linear_1.weight.name().to_owned(), g.linear_1.weight.cols(), g.linear_1.weight.rows()));
            out.push((g.linear_2.weight.name().to_owned(), g.linear_2.weight.cols(), g.linear_2.weight.rows()));
        }
        for b in &self.transformer_blocks {
            b.push_linear_layers(&mut out);
        }
        for b in &self.single_transformer_blocks {
            b.push_linear_layers(&mut out);
        }
        out
    }

    /// Fully device-resident forward pass operating directly on device buffers for `latents_dev` and `prompt_dev`.
    /// Uploads only the tiny sinusoidal timestep embedding vector once per call (zero latent uploads/downloads).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_dev_resident(
        &self,
        latents_dev: &DeviceBuffer,
        prompt_dev: &DeviceBuffer,
        out_dev: &mut DeviceBuffer,
        img_len: usize,
        txt_len: usize,
        timestep_scaled: f32,
        guidance_scaled: Option<f32>,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        mut cache: Option<&mut StepCache>,
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let d = cfg.inner_dim();
        let u_len = txt_len + img_len;
        let t_sin = sinusoidal_embedding(timestep_scaled * 1000.0, cfg.timestep_guidance_channels);
        let g_sin = match (&self.guidance_embedder, guidance_scaled) {
            (Some(_), Some(g)) => Some(sinusoidal_embedding(g * 1000.0, cfg.timestep_guidance_channels)),
            _ => None,
        };

        let t_in = s.upload_new(&t_sin)?;
        let g_in = match g_sin {
            Some(ref gv) => Some(s.upload_new(gv)?),
            None => None,
        };
        let mut temb = s.scratch_buf("fl2_temb", d)?;
        let mut gemb = s.scratch_buf("fl2_gemb", d)?;
        let mut temb_silu = s.scratch_buf("fl2_tsilu", d)?;
        let mut mod_img = s.scratch_buf("fl2_modi", 6 * d)?;
        let mut mod_txt = s.scratch_buf("fl2_modt", 6 * d)?;
        let mut mod_single = s.scratch_buf("fl2_mods", 3 * d)?;
        let mut mod_out = s.scratch_buf("fl2_modo", 2 * d)?;
        let mut img_dev = s.scratch_buf("fl2_img", img_len * d)?;
        let mut txt_dev = s.scratch_buf("fl2_txt", txt_len * d)?;
        let mut u_dev = s.scratch_buf("fl2_u", u_len * d)?;
        let mut final_img = s.scratch_buf("fl2_fimg", img_len * d)?;
        let mut ln_out = s.scratch_buf("fl2_lno", img_len * d)?;
        let mut out_h = s.scratch_buf("fl2_outh", img_len * d)?;

        let run = (|| -> Result<(), String> {
            self.timestep_embedder.forward_dev(&t_in, d, &mut temb, s)?;
            if let (Some(ge), Some(gi)) = (&self.guidance_embedder, &g_in) {
                ge.forward_dev(gi, d, &mut gemb, s)?;
                s.residual_add_dev(&mut temb, &gemb, d, 1.0)?;
            }
            s.silu_dev(&temb, d, &mut temb_silu)?;

            self.double_mod_img.forward_dev("flux2.double_mod_img", &temb_silu, 1, &mut mod_img, s)?;
            self.double_mod_txt.forward_dev("flux2.double_mod_txt", &temb_silu, 1, &mut mod_txt, s)?;
            self.single_mod.forward_dev("flux2.single_mod", &temb_silu, 1, &mut mod_single, s)?;
            self.norm_out_lin.forward_dev("flux2.norm_out", &temb_silu, 1, &mut mod_out, s)?;

            self.x_embedder.forward_dev("flux2.x_embedder", latents_dev, img_len, &mut img_dev, s)?;
            self.context_embedder.forward_dev("flux2.context_embedder", prompt_dev, txt_len, &mut txt_dev, s)?;

            let mut reuse = false;
            for (i, block) in self.transformer_blocks.iter().enumerate() {
                if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                    c.before_first_block(s, &img_dev, img_len * d)?;
                }
                block.forward_dev(&mut img_dev, &mut txt_dev, img_len, txt_len, &mod_img, &mod_txt, cfg, rope_key, cos, sin, s)?;
                if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                    reuse = c.after_first_block(s, &img_dev, img_len * d, img_len * d)?;
                    if reuse {
                        break;
                    }
                }
            }

            if reuse {
                s.copy_f32_range(&mut final_img, 0, &img_dev, 0, img_len * d)?;
            } else {
                s.copy_f32_range(&mut u_dev, 0, &txt_dev, 0, txt_len * d)?;
                s.copy_f32_range(&mut u_dev, txt_len * d, &img_dev, 0, img_len * d)?;
                for block in &self.single_transformer_blocks {
                    block.forward_dev(&mut u_dev, u_len, &mod_single, cfg, rope_key, cos, sin, s)?;
                }
                s.slice_vec_dev(&u_dev, txt_len * d, img_len * d, &mut final_img)?;
            }
            if let Some(c) = cache {
                c.finish(s, &mut final_img, img_len * d, reuse)?;
            }

            // AdaLayerNormContinuous order: (scale, shift).
            s.norm_modulate_dev(FLUX2_NORM, &final_img, &mod_out, 0, Some(d), img_len, d, cfg.eps, &mut ln_out, &mut out_h)?;
            self.proj_out.forward_dev("flux2.proj_out", &out_h, img_len, out_dev, s)
        })();

        s.free_buf(t_in);
        if let Some(g) = g_in {
            s.free_buf(g);
        }
        s.return_scratch("fl2_temb", temb);
        s.return_scratch("fl2_gemb", gemb);
        s.return_scratch("fl2_tsilu", temb_silu);
        s.return_scratch("fl2_modi", mod_img);
        s.return_scratch("fl2_modt", mod_txt);
        s.return_scratch("fl2_mods", mod_single);
        s.return_scratch("fl2_modo", mod_out);
        s.return_scratch("fl2_img", img_dev);
        s.return_scratch("fl2_txt", txt_dev);
        s.return_scratch("fl2_u", u_dev);
        s.return_scratch("fl2_fimg", final_img);
        s.return_scratch("fl2_lno", ln_out);
        s.return_scratch("fl2_outh", out_h);
        run
    }

    /// Reference CPU forward pass (used only when no device backend is provided).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cpu(
        &self,
        latents_packed: &[f32],
        prompt_embeds: &[f32],
        img_len: usize,
        txt_len: usize,
        timestep_scaled: f32,
        guidance_scaled: Option<f32>,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let d = cfg.inner_dim();
        let u_len = txt_len + img_len;
        let t_sin = sinusoidal_embedding(timestep_scaled * 1000.0, cfg.timestep_guidance_channels);
        let mut temb = self.timestep_embedder.forward_host(&t_sin)?;
        if let (Some(ge), Some(g)) = (&self.guidance_embedder, guidance_scaled) {
            let g_sin = sinusoidal_embedding(g * 1000.0, cfg.timestep_guidance_channels);
            let gemb = ge.forward_host(&g_sin)?;
            for (a, b) in temb.iter_mut().zip(gemb.iter()) {
                *a += *b;
            }
        }
        let temb_silu: Vec<f32> = temb.iter().map(|&v| silu(v)).collect();
        let mod_img = self.double_mod_img.forward(&temb_silu, 1)?;
        let mod_txt = self.double_mod_txt.forward(&temb_silu, 1)?;
        let mod_single = self.single_mod.forward(&temb_silu, 1)?;
        let mod_out = self.norm_out_lin.forward(&temb_silu, 1)?;

        let mut img = self.x_embedder.forward(latents_packed, img_len)?;
        let mut txt = self.context_embedder.forward(prompt_embeds, txt_len)?;
        for block in &self.transformer_blocks {
            block.forward_host(&mut img, &mut txt, img_len, txt_len, &mod_img, &mod_txt, cfg, cos, sin)?;
        }
        let mut u = Vec::with_capacity(u_len * d);
        u.extend_from_slice(&txt);
        u.extend_from_slice(&img);
        for block in &self.single_transformer_blocks {
            block.forward_host(&mut u, u_len, &mod_single, cfg, cos, sin)?;
        }
        let mut final_img = layer_norm_no_affine(&u[txt_len * d..], img_len, d, cfg.eps);
        apply_shift_scale(&mut final_img, img_len, d, &mod_out[d..2 * d], &mod_out[0..d]);
        self.proj_out.forward(&final_img, img_len)
    }

    /// Runs one step through a device session (convenience helper for tests).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dev(
        &self,
        latents_packed: &[f32],
        prompt_embeds: &[f32],
        img_len: usize,
        txt_len: usize,
        timestep_scaled: f32,
        guidance_scaled: Option<f32>,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        s: &mut BackendSession<'_>,
    ) -> Result<Vec<f32>, String> {
        let lat_dev = s.upload_new(latents_packed)?;
        let p_dev = match s.upload_new(prompt_embeds) {
            Ok(b) => b,
            Err(e) => {
                s.free_buf(lat_dev);
                return Err(e);
            }
        };
        let mut out_dev = match s.alloc_buf(img_len * self.config.out_channels) {
            Ok(b) => b,
            Err(e) => {
                s.free_buf(lat_dev);
                s.free_buf(p_dev);
                return Err(e);
            }
        };
        let r = self
            .forward_dev_resident(
                &lat_dev,
                &p_dev,
                &mut out_dev,
                img_len,
                txt_len,
                timestep_scaled,
                guidance_scaled,
                rope_key,
                cos,
                sin,
                None,
                s,
            )
            .and_then(|()| s.download_f32(&out_dev, img_len * self.config.out_channels));
        s.free_buf(lat_dev);
        s.free_buf(p_dev);
        s.free_buf(out_dev);
        r
    }
}

/// Complete pure-Rust `Flux2KleinPipeline` (`FLUX.2-klein-4B`, distilled & base).
pub struct Flux2Pipeline {
    source_label: String,
    model_id: String,
    weight_quant: WeightQuant,
    is_distilled: bool,
    offload_text_encoder: bool,
    keep_image_model: AtomicBool,
    out_layers: Vec<usize>,
    prompts: PromptCache<(usize, Vec<f32>)>,
    pub tokenizer: DiffusersTokenizer,
    pub text_encoder: Qwen3TextEncoder,
    pub transformer: Flux2Transformer,
    pub vae: AutoencoderKl,
    pub scheduler_config: FlowMatchEulerConfig,
    device_state: Mutex<Option<DeviceState>>,
    total_tensors: usize,
    files_used: Vec<String>,
}

impl Flux2Pipeline {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        Self::load_with_offload(dir, quant, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_components(
        source_label: String,
        model_id: String,
        weight_quant: WeightQuant,
        is_distilled: bool,
        offload_text_encoder: bool,
        tokenizer: DiffusersTokenizer,
        text_encoder: Qwen3TextEncoder,
        transformer: Flux2Transformer,
        vae: AutoencoderKl,
        scheduler_config: FlowMatchEulerConfig,
        files_used: Vec<String>,
    ) -> Result<Self, String> {
        if !vae.has_batch_norm() {
            return Err("FLUX.2 VAE is missing required BatchNorm2d stats (bn.running_mean / bn.running_var)".to_owned());
        }
        let out_layers = resolve_out_layers(
            text_encoder.config.num_hidden_layers,
            text_encoder.config.hidden_size,
            transformer.config.joint_attention_dim,
        )?;
        let total_tensors = text_encoder.tensors_loaded + transformer.tensors_loaded + vae.tensors_loaded;
        Ok(Self {
            source_label,
            model_id,
            weight_quant,
            is_distilled,
            offload_text_encoder,
            keep_image_model: AtomicBool::new(false),
            out_layers,
            prompts: PromptCache::new(),
            tokenizer,
            text_encoder,
            transformer,
            vae,
            scheduler_config,
            device_state: Mutex::new(None),
            total_tensors,
            files_used,
        })
    }

    pub fn load_with_offload(
        dir: &Path,
        quant: WeightQuant,
        offload_text_encoder: bool,
    ) -> Result<Self, String> {
        let index = ModelIndex::load(dir)?;
        index.require_component("transformer", Some("Flux2Transformer2DModel"))?;
        index.require_component("text_encoder", Some("Qwen3ForCausalLM"))?;
        index.require_component("vae", Some("AutoencoderKLFlux2"))?;
        index.require_component("scheduler", Some("FlowMatchEulerDiscreteScheduler"))?;
        let index_json = read_json(&dir.join("model_index.json"))?;
        let is_distilled = index_json.get("is_distilled").and_then(Value::as_bool).unwrap_or(false);

        let tokenizer = DiffusersTokenizer::load_with_options(&dir.join("tokenizer"), true)?;
        let text_encoder = Qwen3TextEncoder::load(&dir.join("text_encoder"), quant)?;
        let transformer = Flux2Transformer::load(&dir.join("transformer"), quant)?;
        let vae = AutoencoderKl::load(&dir.join("vae"))?;
        let scheduler_config = FlowMatchEulerConfig::load(&dir.join("scheduler/scheduler_config.json"))?;
        let model_id = dir.file_name().and_then(|n| n.to_str()).unwrap_or("flux2-klein").to_owned();
        let src = dir.display().to_string();
        Self::from_components(
            src.clone(),
            model_id,
            quant,
            is_distilled,
            offload_text_encoder,
            tokenizer,
            text_encoder,
            transformer,
            vae,
            scheduler_config,
            vec![
                format!("{src}/transformer"),
                format!("{src}/text_encoder"),
                format!("{src}/vae"),
                format!("{src}/tokenizer"),
            ],
        )
    }

    pub fn out_layers(&self) -> &[usize] {
        &self.out_layers
    }

    fn encode_prompt_cached(
        &self,
        prompt: &str,
        max_seq_len: usize,
        device_label: &str,
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<(usize, Vec<f32>), String> {
        let encoded = self.tokenizer.encode_prompt(prompt, max_seq_len, false)?;
        let ids_ref: [&[u32]; 1] = [&encoded.input_ids];
        if let Some(hit) = self.prompts.get(device_label, &ids_ref) {
            return Ok((*hit).clone());
        }
        let (seq_len, embeds) = self.text_encoder.encode_hidden_layers_with_session(
            &encoded.input_ids,
            &encoded.attention_mask,
            &self.out_layers,
            session,
        )?;
        let bytes = embeds.len() * std::mem::size_of::<f32>();
        let val = Arc::new((seq_len, embeds));
        self.prompts.put(device_label, &ids_ref, Arc::clone(&val), bytes);
        Ok((*val).clone())
    }

    #[allow(clippy::type_complexity)]
    pub fn generate_pixels_detailed(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<(u32, u32, Vec<f32>, u64, Vec<String>, StageTimings), String> {
        let t_total = Instant::now();
        let vae_scale = self.vae.config.scale_factor();
        let mult = vae_scale * 2;
        let w = req.width as usize;
        let h = req.height as usize;
        if !w.is_multiple_of(mult) || !h.is_multiple_of(mult) {
            return Err(format!("width ({w}) and height ({h}) must be divisible by {mult}"));
        }
        let h_lat = h / vae_scale;
        let w_lat = w / vae_scale;
        let h_p = h_lat / 2;
        let w_p = w_lat / 2;
        let c_lat = self.vae.config.latent_channels;
        let c_bn = c_lat * 4;
        let img_len = h_p * w_p;
        let steps = req.steps.max(1) as usize;
        let max_seq = if req.max_sequence_length == 0 {
            DEFAULT_MAX_SEQ_LEN
        } else {
            req.max_sequence_length
        };
        let seed = req.seed.unwrap_or_else(random_seed);
        let guidance = if self.is_distilled {
            0.0
        } else if req.cfg_scale > 0.0 {
            req.cfg_scale
        } else {
            DEFAULT_GUIDANCE_BASE
        };
        let use_cfg = !self.is_distilled && guidance > 1.0;

        let mut scheduler = FlowMatchEulerScheduler::new(self.scheduler_config.clone());
        let raw_sigmas = default_flux2_sigmas(steps);
        let mu = compute_empirical_mu(img_len, steps);
        scheduler.set_timesteps(&raw_sigmas, Some(mu))?;

        let init_nchw = match req.initial_latents.as_deref() {
            Some(buf) => {
                if buf.len() != c_lat * h_lat * w_lat {
                    return Err(format!(
                        "initial_latents len {} != {c_lat}*{h_lat}*{w_lat}",
                        buf.len()
                    ));
                }
                buf.to_vec()
            }
            None => gaussian_latents(seed, c_lat * h_lat * w_lat),
        };
        let mut latents_packed = pack_latents_flux2(&init_nchw, c_lat, h_lat, w_lat)?;

        let tracker = Mutex::new(DeviceTracker::new(device_label));
        let mut state_guard = self.device_state.lock().map_err(|_| "flux2 device lock poisoned")?;
        if let Some(b) = backend {
            let need_open = state_guard.as_ref().is_none_or(|st| !st.matches(b, device_label));
            if need_open {
                *state_guard = Some(DeviceState::open(Arc::clone(b), device_label)?);
            }
        } else {
            *state_guard = None;
        }

        let mut timings = StageTimings::default();
        let t_te = Instant::now();
        let (pos_len, pos_emb, neg_pair) = if let Some(st) = state_guard.as_mut() {
            st.begin_request();
            let mut s = BackendSession::new(st, &tracker);
            s.set_pass_through(self.offload_text_encoder);
            let (pl, pe) = self.encode_prompt_cached(&req.prompt, max_seq, device_label, Some(&mut s))?;
            let neg = if use_cfg {
                Some(self.encode_prompt_cached(&req.negative_prompt, max_seq, device_label, Some(&mut s))?)
            } else {
                None
            };
            s.release_prefix("text_encoder.");
            s.release_scratch_prefix("te_");
            (pl, pe, neg)
        } else {
            let (pl, pe) = self.encode_prompt_cached(&req.prompt, max_seq, device_label, None)?;
            let neg = if use_cfg {
                Some(self.encode_prompt_cached(&req.negative_prompt, max_seq, device_label, None)?)
            } else {
                None
            };
            (pl, pe, neg)
        };
        timings.text_encoder_ms = t_te.elapsed().as_millis() as u64;

        let ids = build_flux2_ids(pos_len, h_p, w_p);
        let (cos, sin) = build_flux2_rope(&ids, self.transformer.config.rope_theta, self.transformer.config.axes_dims_rope);
        let rope_key = format!("flux2.rope.{pos_len}.{h_p}.{w_p}");

        let t_tr = Instant::now();
        let guidance_arg = if self.transformer.config.guidance_embeds { Some(guidance) } else { None };
        let final_packed = if let Some(st) = state_guard.as_mut() {
            let mut s = BackendSession::new(st, &tracker);
            let mut sc = StepCache::new(req.step_cache, FLUX2_SLOTS);
            // Keep latents and prompt embeddings resident on the device across all steps:
            // exactly 1 latent upload and 1 latent download for the whole denoising loop.
            let mut lat_dev = s.upload_new(&latents_packed)?;
            let pos_dev = match s.upload_new(&pos_emb) {
                Ok(b) => b,
                Err(e) => {
                    s.free_buf(lat_dev);
                    return Err(e);
                }
            };
            let neg_dev = match neg_pair.as_ref() {
                Some((_, ne)) => match s.upload_new(ne) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        s.free_buf(lat_dev);
                        s.free_buf(pos_dev);
                        return Err(e);
                    }
                },
                None => None,
            };
            let mut vel_pos = match s.alloc_buf(img_len * c_bn) {
                Ok(b) => b,
                Err(e) => {
                    s.free_buf(lat_dev);
                    s.free_buf(pos_dev);
                    if let Some(nb) = neg_dev { s.free_buf(nb); }
                    return Err(e);
                }
            };
            let mut vel_neg = if neg_dev.is_some() {
                match s.alloc_buf(img_len * c_bn) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        s.free_buf(lat_dev);
                        s.free_buf(pos_dev);
                        if let Some(nb) = neg_dev { s.free_buf(nb); }
                        s.free_buf(vel_pos);
                        return Err(e);
                    }
                }
            } else {
                None
            };

            let res = (|| -> Result<Vec<f32>, String> {
                for (si, &t_val) in scheduler.timesteps.iter().enumerate() {
                    let t_scaled = t_val / self.scheduler_config.num_train_timesteps;
                    self.transformer.forward_dev_resident(
                        &lat_dev,
                        &pos_dev,
                        &mut vel_pos,
                        img_len,
                        pos_len,
                        t_scaled,
                        guidance_arg,
                        &rope_key,
                        &cos,
                        &sin,
                        sc.as_mut(),
                        &mut s,
                    )?;
                    let dt = scheduler.sigmas[si + 1] - scheduler.sigmas[si];
                    if let (Some(nd), Some(vn)) = (&neg_dev, &mut vel_neg) {
                        let neg_len = neg_pair.as_ref().unwrap().0;
                        let n_ids = build_flux2_ids(neg_len, h_p, w_p);
                        let (nc, ns) = build_flux2_rope(&n_ids, self.transformer.config.rope_theta, self.transformer.config.axes_dims_rope);
                        let n_rk = format!("flux2.rope.{neg_len}.{h_p}.{w_p}");
                        self.transformer.forward_dev_resident(
                            &lat_dev,
                            nd,
                            vn,
                            img_len,
                            neg_len,
                            t_scaled,
                            guidance_arg,
                            &n_rk,
                            &nc,
                            &ns,
                            None,
                            &mut s,
                        )?;
                        // cfg: v = v_neg + g * (v_pos - v_neg) = (1 - g) * v_neg + g * v_pos
                        s.residual_add_dev(&mut lat_dev, vn, img_len * c_bn, dt * (1.0 - guidance))?;
                        s.residual_add_dev(&mut lat_dev, &vel_pos, img_len * c_bn, dt * guidance)?;
                    } else {
                        s.residual_add_dev(&mut lat_dev, &vel_pos, img_len * c_bn, dt)?;
                    }
                }
                s.download_f32(&lat_dev, img_len * c_bn)
            })();
            s.free_buf(lat_dev);
            s.free_buf(pos_dev);
            if let Some(nb) = neg_dev { s.free_buf(nb); }
            s.free_buf(vel_pos);
            if let Some(vn) = vel_neg { s.free_buf(vn); }
            if let Some(c) = sc {
                timings.steps_reused = c.reused();
            }
            if self.offload_text_encoder && !self.keep_image_model.load(Ordering::Relaxed) {
                s.release_prefix("flux2.");
            }
            s.release_scratch_prefix("fl2_");
            res?
        } else {
            for (si, &t_val) in scheduler.timesteps.iter().enumerate() {
                let t_scaled = t_val / self.scheduler_config.num_train_timesteps;
                let mut v = self.transformer.forward_cpu(&latents_packed, &pos_emb, img_len, pos_len, t_scaled, guidance_arg, &cos, &sin)?;
                if let Some((neg_len, neg_emb)) = neg_pair.as_ref() {
                    let n_ids = build_flux2_ids(*neg_len, h_p, w_p);
                    let (nc, ns) = build_flux2_rope(&n_ids, self.transformer.config.rope_theta, self.transformer.config.axes_dims_rope);
                    let v_neg = self.transformer.forward_cpu(&latents_packed, neg_emb, img_len, *neg_len, t_scaled, guidance_arg, &nc, &ns)?;
                    for (vp, vn) in v.iter_mut().zip(v_neg.iter()) {
                        *vp = *vn + guidance * (*vp - *vn);
                    }
                }
                latents_packed = scheduler.step(&v, si, &latents_packed)?;
            }
            latents_packed
        };
        timings.transformer_ms = t_tr.elapsed().as_millis() as u64;

        let t_vae = Instant::now();
        let patchified = unpack_latents_flux2_nchw(&final_packed, c_bn, h_p, w_p)?;
        let denorm = self.vae.bn_denormalize(&patchified, h_p, w_p)?;
        let unpatch = unpatchify_latents_flux2(&denorm, c_lat, h_p, w_p)?;
        let (h_out, w_out, pixels) = if let Some(st) = state_guard.as_mut() {
            let mut s = BackendSession::new(st, &tracker);
            let res = self.vae.decode_with_session(&unpatch, h_lat, w_lat, Some(&mut s), &tracker)?;
            s.release_scratch_prefix("vae_");
            st.end_request();
            res
        } else {
            self.vae.decode(&unpatch, h_lat, w_lat)?
        };
        timings.vae_ms = t_vae.elapsed().as_millis() as u64;
        timings.total_ms = t_total.elapsed().as_millis() as u64;

        let fallbacks = tracker.into_inner().unwrap().into_fallbacks();
        Ok((w_out as u32, h_out as u32, pixels, seed, fallbacks, timings))
    }
}

impl ImagePipeline for Flux2Pipeline {
    fn family(&self) -> &str {
        if self.is_distilled { "flux2-klein" } else { "flux2-klein-base" }
    }

    fn source_label(&self) -> &str {
        &self.source_label
    }

    fn tensors_loaded(&self) -> usize {
        self.total_tensors
    }

    fn lora_family(&self) -> super::lora::LoraFamily {
        super::lora::LoraFamily::Flux2
    }

    fn linear_layers(&self) -> Vec<(String, usize, usize)> {
        self.transformer.linear_layers()
    }

    fn device_bytes_held(&self) -> u64 {
        self.device_state
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(DeviceState::allocated_bytes))
            .unwrap_or(0)
    }

    fn set_keep_image_model(&self, keep: bool) {
        self.keep_image_model.store(keep, Ordering::Relaxed);
    }

    fn release_device_state(&self) {
        if let Ok(mut g) = self.device_state.lock() {
            *g = None;
        }
    }

    fn generate(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<ImageOutput, String> {
        let (width, height, pixels, seed, cpu_fallbacks, stage_ms) =
            self.generate_pixels_detailed(req, backend, device_label)?;
        let png_bytes = pixels_nchw_to_png(&pixels, width, height)?;
        Ok(ImageOutput {
            png_bytes,
            width,
            height,
            steps: req.steps.max(1),
            seed,
            family: self.family().to_owned(),
            model_id: self.model_id.clone(),
            weight_source: self.source_label.clone(),
            weight_quant: self.weight_quant.as_str().to_owned(),
            device_used: device_label.to_owned(),
            cpu_fallbacks,
            text_encoder_offloaded: self.offload_text_encoder,
            steps_reused: stage_ms.steps_reused,
            elapsed_ms: stage_ms.total_ms,
            stage_ms,
            tensors_loaded: self.total_tensors,
            files_used: self.files_used.clone(),
            lora_applied: 0,
            lora_skipped: Vec::new(),
        })
    }
}
