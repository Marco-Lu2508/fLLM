// Copyright 2024 Black Forest Labs and The HuggingFace Team. All rights reserved.
// Ported to pure Rust for fLLM from huggingface/diffusers
// `src/diffusers/pipelines/flux/pipeline_flux.py` and
// `src/diffusers/models/transformers/transformer_flux.py` (Apache-2.0).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

//! Pure-Rust FLUX.1 (`FluxPipeline`: `dev` and `schnell`) implementation.
//!
//! Reuses the shared diffusers loader, tensor ops, `FlowMatchEulerDiscreteScheduler`,
//! `DiffusersTokenizer`, and `AutoencoderKL` decoder. Adds `ClipTextEncoder` (`text_encoder/`),
//! `T5Encoder` (`text_encoder_2/`), and `FluxTransformer2DModel` (`transformer/`).

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;

use crate::backend::{Backend, DeviceBuffer};

use super::clip_encoder::ClipTextEncoder;
use super::loader::{read_json, ModelIndex, TensorStore};
use super::ops::{
    apply_complex_rope, gelu_tanh, layer_norm_no_affine, multihead_attention, rms_norm, silu,
    BackendSession, BlockNorm, DeviceState, DeviceTracker, Linear,
};
use super::prompt_cache::PromptCache;
use super::scheduler::{calculate_shift, default_z_image_sigmas, FlowMatchEulerConfig, FlowMatchEulerScheduler};
use super::step_cache::{StepCache, FLUX_SLOTS};
use super::t5_encoder::T5Encoder;
use super::tokenizer::DiffusersTokenizer;
use super::vae::AutoencoderKl;
use super::z_image::{gaussian_latents, pixels_nchw_to_png};
use super::{random_seed, ImageOutput, ImagePipeline, ImageRequest, StageTimings, WeightQuant};

const TIMESTEP_FREQ_DIM: usize = 256;
const FLUX_NORM_EPS: f32 = 1e-6;
const FLUX_NORM: BlockNorm<'static> = BlockNorm::Layer { ones_key: "flux.ln_ones" };
const FLUX_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_GUIDANCE_DEV: f32 = 3.5;

#[derive(Debug, Clone)]
pub struct FluxTransformerConfig {
    pub patch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub attention_head_dim: usize,
    pub num_attention_heads: usize,
    pub joint_attention_dim: usize,
    pub pooled_projection_dim: usize,
    pub guidance_embeds: bool,
    pub axes_dims_rope: [usize; 3],
}

impl FluxTransformerConfig {
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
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
            if arr.len() != 3 {
                return Err(format!(
                    "transformer/config.json 'axes_dims_rope' must have length 3, got {}",
                    arr.len()
                ));
            }
            [
                arr[0].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
                arr[1].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
                arr[2].as_u64().ok_or("invalid int in axes_dims_rope")? as usize,
            ]
        } else {
            [16, 56, 56]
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
            pooled_projection_dim: req_u("pooled_projection_dim")?,
            guidance_embeds: v.get("guidance_embeds").and_then(Value::as_bool).unwrap_or(false),
            axes_dims_rope,
        })
    }
}

/// Sinusoidal timestep/guidance projection matching `diffusers.models.embeddings.Timesteps`
/// (`flip_sin_to_cos=True`, `downscale_freq_shift=0`).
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

/// Builds interleaved 3D RoPE `(cos, sin)` tables matching `FluxPosEmbed`.
fn build_flux_rope(ids: &[[usize; 3]], theta: f64, axes_dims: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
    let total_half: usize = axes_dims.iter().map(|d| d / 2).sum();
    let mut out_c = Vec::with_capacity(ids.len() * total_half);
    let mut out_s = Vec::with_capacity(ids.len() * total_half);
    let freqs: [Vec<f64>; 3] = std::array::from_fn(|ax| {
        let d = axes_dims[ax];
        (0..d / 2)
            .map(|i| 1.0f64 / theta.powf((2 * i) as f64 / (d as f64)))
            .collect()
    });
    for &[p0, p1, p2] in ids {
        let coords = [p0 as f64, p1 as f64, p2 as f64];
        for ax in 0..3 {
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

/// Packs NCHW `[C, H, W]` latents into `[H/2 * W/2, C * 4]` matching `FluxPipeline._pack_latents`.
pub fn pack_latents(latents: &[f32], c: usize, h_lat: usize, w_lat: usize) -> Result<Vec<f32>, String> {
    if !h_lat.is_multiple_of(2) || !w_lat.is_multiple_of(2) {
        return Err(format!("FLUX latent dims ({h_lat}x{w_lat}) must be divisible by 2"));
    }
    if latents.len() != c * h_lat * w_lat {
        return Err(format!(
            "FLUX pack_latents: length {} != {c}*{h_lat}*{w_lat}",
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
                        let y = hy * 2 + dy;
                        let x = wx * 2 + dx;
                        let dst_c = (ch * 2 + dy) * 2 + dx;
                        out[tok * patch_c + dst_c] = latents[ch * h_lat * w_lat + y * w_lat + x];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Unpacks `[H/2 * W/2, C * 4]` latents into NCHW `[C, H, W]` matching `FluxPipeline._unpack_latents`.
pub fn unpack_latents(packed: &[f32], c: usize, h_lat: usize, w_lat: usize) -> Result<Vec<f32>, String> {
    let hp = h_lat / 2;
    let wp = w_lat / 2;
    let patch_c = c * 4;
    if packed.len() != hp * wp * patch_c {
        return Err(format!(
            "FLUX unpack_latents: length {} != {hp}*{wp}*{patch_c}",
            packed.len()
        ));
    }
    let mut out = vec![0.0f32; c * h_lat * w_lat];
    for hy in 0..hp {
        for wx in 0..wp {
            let tok = hy * wp + wx;
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let y = hy * 2 + dy;
                        let x = wx * 2 + dx;
                        let src_c = (ch * 2 + dy) * 2 + dx;
                        out[ch * h_lat * w_lat + y * w_lat + x] = packed[tok * patch_c + src_c];
                    }
                }
            }
        }
    }
    Ok(out)
}

fn build_flux_ids(txt_len: usize, h_p: usize, w_p: usize) -> Vec<[usize; 3]> {
    let mut ids = Vec::with_capacity(txt_len + h_p * w_p);
    for _ in 0..txt_len {
        ids.push([0, 0, 0]);
    }
    for hy in 0..h_p {
        for wx in 0..w_p {
            ids.push([0, hy, wx]);
        }
    }
    ids
}

struct Mlp2 {
    key_prefix: String,
    linear_1: Linear,
    linear_2: Linear,
}

impl Mlp2 {
    fn take(
        store: &mut TensorStore,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        quant: WeightQuant,
    ) -> Result<Self, String> {
        let linear_1 = store.take_linear(&format!("{prefix}.linear_1"), out_dim, in_dim, true, quant)?;
        let linear_2 = store.take_linear(&format!("{prefix}.linear_2"), out_dim, out_dim, true, quant)?;
        Ok(Self {
            key_prefix: format!("flux.{prefix}"),
            linear_1,
            linear_2,
        })
    }

    fn release_host_weights(&self) -> usize {
        self.linear_1.weight.release_host() + self.linear_2.weight.release_host()
    }

    fn forward_cpu(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut h = self.linear_1.forward(x, 1)?;
        for v in &mut h {
            *v = silu(*v);
        }
        self.linear_2.forward(&h, 1)
    }

    fn forward_dev(&self, x: &DeviceBuffer, s: &mut BackendSession<'_>) -> Result<DeviceBuffer, String> {
        let d = self.linear_1.weight.rows();
        let mut h = s.scratch_buf("fl_mlp_h", d)?;
        let mut act = s.scratch_buf("fl_mlp_act", d)?;
        let mut out = s.alloc_buf(d)?;
        let res = (|| -> Result<(), String> {
            self.linear_1
                .forward_dev(&format!("{}.linear_1", self.key_prefix), x, 1, &mut h, s)?;
            s.silu_dev(&h, d, &mut act)?;
            self.linear_2
                .forward_dev(&format!("{}.linear_2", self.key_prefix), &act, 1, &mut out, s)
        })();
        s.return_scratch("fl_mlp_h", h);
        s.return_scratch("fl_mlp_act", act);
        if let Err(e) = res {
            s.free_buf(out);
            return Err(e);
        }
        Ok(out)
    }
}

struct FluxDoubleBlock {
    key_prefix: String,
    norm1_lin: Linear,
    norm1_ctx_lin: Linear,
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
    ff0: Linear,
    ff2: Linear,
    ff_ctx0: Linear,
    ff_ctx2: Linear,
}

impl FluxDoubleBlock {
    fn take(store: &mut TensorStore, idx: usize, cfg: &FluxTransformerConfig, quant: WeightQuant) -> Result<Self, String> {
        let p = format!("transformer_blocks.{idx}");
        let d = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let ffd = d * 4;
        Ok(Self {
            key_prefix: format!("flux.{p}"),
            norm1_lin: store.take_linear(&format!("{p}.norm1.linear"), 6 * d, d, true, quant)?,
            norm1_ctx_lin: store.take_linear(&format!("{p}.norm1_context.linear"), 6 * d, d, true, quant)?,
            to_q: store.take_linear(&format!("{p}.attn.to_q"), d, d, true, quant)?,
            to_k: store.take_linear(&format!("{p}.attn.to_k"), d, d, true, quant)?,
            to_v: store.take_linear(&format!("{p}.attn.to_v"), d, d, true, quant)?,
            to_out: store.take_linear(&format!("{p}.attn.to_out.0"), d, d, true, quant)?,
            norm_q: store.take_vec(&format!("{p}.attn.norm_q.weight"), hd)?,
            norm_k: store.take_vec(&format!("{p}.attn.norm_k.weight"), hd)?,
            add_q: store.take_linear(&format!("{p}.attn.add_q_proj"), d, d, true, quant)?,
            add_k: store.take_linear(&format!("{p}.attn.add_k_proj"), d, d, true, quant)?,
            add_v: store.take_linear(&format!("{p}.attn.add_v_proj"), d, d, true, quant)?,
            to_add_out: store.take_linear(&format!("{p}.attn.to_add_out"), d, d, true, quant)?,
            norm_added_q: store.take_vec(&format!("{p}.attn.norm_added_q.weight"), hd)?,
            norm_added_k: store.take_vec(&format!("{p}.attn.norm_added_k.weight"), hd)?,
            ff0: store.take_linear(&format!("{p}.ff.net.0.proj"), ffd, d, true, quant)?,
            ff2: store.take_linear(&format!("{p}.ff.net.2"), d, ffd, true, quant)?,
            ff_ctx0: store.take_linear(&format!("{p}.ff_context.net.0.proj"), ffd, d, true, quant)?,
            ff_ctx2: store.take_linear(&format!("{p}.ff_context.net.2"), d, ffd, true, quant)?,
        })
    }

    fn release_host_weights(&self) -> usize {
        self.norm1_lin.weight.release_host()
            + self.norm1_ctx_lin.weight.release_host()
            + self.to_q.weight.release_host()
            + self.to_k.weight.release_host()
            + self.to_v.weight.release_host()
            + self.to_out.weight.release_host()
            + self.add_q.weight.release_host()
            + self.add_k.weight.release_host()
            + self.add_v.weight.release_host()
            + self.to_add_out.weight.release_host()
            + self.ff0.weight.release_host()
            + self.ff2.weight.release_host()
            + self.ff_ctx0.weight.release_host()
            + self.ff_ctx2.weight.release_host()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_cpu(
        &self,
        img: &mut [f32],
        txt: &mut [f32],
        img_len: usize,
        txt_len: usize,
        temb_silu: &[f32],
        cfg: &FluxTransformerConfig,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let u_len = txt_len + img_len;

        let m_img = self.norm1_lin.forward(temb_silu, 1)?;
        let m_txt = self.norm1_ctx_lin.forward(temb_silu, 1)?;
        // AdaLayerNormZero order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp.
        let mut n_img = layer_norm_no_affine(img, img_len, d, FLUX_NORM_EPS);
        apply_shift_scale_cpu(&mut n_img, img_len, d, &m_img[0..d], &m_img[d..2 * d]);
        let mut n_txt = layer_norm_no_affine(txt, txt_len, d, FLUX_NORM_EPS);
        apply_shift_scale_cpu(&mut n_txt, txt_len, d, &m_txt[0..d], &m_txt[d..2 * d]);

        let iq = rms_norm(&self.to_q.forward(&n_img, img_len)?, img_len * h, hd, Some(&self.norm_q), FLUX_NORM_EPS);
        let ik = rms_norm(&self.to_k.forward(&n_img, img_len)?, img_len * h, hd, Some(&self.norm_k), FLUX_NORM_EPS);
        let iv = self.to_v.forward(&n_img, img_len)?;
        let tq = rms_norm(&self.add_q.forward(&n_txt, txt_len)?, txt_len * h, hd, Some(&self.norm_added_q), FLUX_NORM_EPS);
        let tk = rms_norm(&self.add_k.forward(&n_txt, txt_len)?, txt_len * h, hd, Some(&self.norm_added_k), FLUX_NORM_EPS);
        let tv = self.add_v.forward(&n_txt, txt_len)?;

        let mut jq = Vec::with_capacity(u_len * d);
        jq.extend_from_slice(&tq);
        jq.extend_from_slice(&iq);
        let mut jk = Vec::with_capacity(u_len * d);
        jk.extend_from_slice(&tk);
        jk.extend_from_slice(&ik);
        let mut jv = Vec::with_capacity(u_len * d);
        jv.extend_from_slice(&tv);
        jv.extend_from_slice(&iv);

        apply_complex_rope(&mut jq, u_len, h, hd, cos, sin);
        apply_complex_rope(&mut jk, u_len, h, hd, cos, sin);

        let j_attn = multihead_attention(&jq, &jk, &jv, u_len, h, h, hd, None, false);
        let txt_attn = &j_attn[..txt_len * d];
        let img_attn = &j_attn[txt_len * d..];

        let img_ao = self.to_out.forward(img_attn, img_len)?;
        apply_gate_res_cpu(img, &img_ao, &m_img[2 * d..3 * d], img_len, d);
        let mut img_f = layer_norm_no_affine(img, img_len, d, FLUX_NORM_EPS);
        apply_shift_scale_cpu(&mut img_f, img_len, d, &m_img[3 * d..4 * d], &m_img[4 * d..5 * d]);
        let mut img_fh = self.ff0.forward(&img_f, img_len)?;
        for v in &mut img_fh {
            *v = gelu_tanh(*v);
        }
        let img_fo = self.ff2.forward(&img_fh, img_len)?;
        apply_gate_res_cpu(img, &img_fo, &m_img[5 * d..6 * d], img_len, d);

        let txt_ao = self.to_add_out.forward(txt_attn, txt_len)?;
        apply_gate_res_cpu(txt, &txt_ao, &m_txt[2 * d..3 * d], txt_len, d);
        let mut txt_f = layer_norm_no_affine(txt, txt_len, d, FLUX_NORM_EPS);
        apply_shift_scale_cpu(&mut txt_f, txt_len, d, &m_txt[3 * d..4 * d], &m_txt[4 * d..5 * d]);
        let mut txt_fh = self.ff_ctx0.forward(&txt_f, txt_len)?;
        for v in &mut txt_fh {
            *v = gelu_tanh(*v);
        }
        let txt_fo = self.ff_ctx2.forward(&txt_fh, txt_len)?;
        apply_gate_res_cpu(txt, &txt_fo, &m_txt[5 * d..6 * d], txt_len, d);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &self,
        img: &mut DeviceBuffer,
        txt: &mut DeviceBuffer,
        img_len: usize,
        txt_len: usize,
        temb_silu: &DeviceBuffer,
        cfg: &FluxTransformerConfig,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let ffd = d * 4;
        let u_len = txt_len + img_len;
        let p = &self.key_prefix;

        let mut m_img = s.scratch_buf("fl_db_mi", 6 * d)?;
        let mut m_txt = s.scratch_buf("fl_db_mt", 6 * d)?;
        let mut sb = s.scratch_buf("fl_db_slice", d)?;
        let mut ln_img = s.scratch_buf("fl_db_lni", img_len * d)?;
        let mut n_img = s.scratch_buf("fl_db_ni", img_len * d)?;
        let mut ln_txt = s.scratch_buf("fl_db_lnt", txt_len * d)?;
        let mut n_txt = s.scratch_buf("fl_db_nt", txt_len * d)?;
        let mut iq = s.scratch_buf("fl_db_iq", img_len * d)?;
        let mut ik = s.scratch_buf("fl_db_ik", img_len * d)?;
        let mut iv = s.scratch_buf("fl_db_iv", img_len * d)?;
        let mut tq = s.scratch_buf("fl_db_tq", txt_len * d)?;
        let mut tk = s.scratch_buf("fl_db_tk", txt_len * d)?;
        let mut tv = s.scratch_buf("fl_db_tv", txt_len * d)?;
        let mut jq = s.scratch_buf("fl_db_jq", u_len * d)?;
        let mut jk = s.scratch_buf("fl_db_jk", u_len * d)?;
        let mut jv = s.scratch_buf("fl_db_jv", u_len * d)?;
        let mut j_attn = s.scratch_buf("fl_db_ja", u_len * d)?;
        let mut i_attn = s.scratch_buf("fl_db_ia", img_len * d)?;
        let mut t_attn = s.scratch_buf("fl_db_ta", txt_len * d)?;
        let mut i_out = s.scratch_buf("fl_db_io", img_len * d)?;
        let mut t_out = s.scratch_buf("fl_db_to", txt_len * d)?;
        let mut i_ff = s.scratch_buf("fl_db_iff", img_len * ffd)?;
        let mut i_ffa = s.scratch_buf("fl_db_iffa", img_len * ffd)?;
        let mut t_ff = s.scratch_buf("fl_db_tff", txt_len * ffd)?;
        let mut t_ffa = s.scratch_buf("fl_db_tffa", txt_len * ffd)?;

        let run = (|| -> Result<(), String> {
            self.norm1_lin.forward_dev(&format!("{p}.norm1"), temb_silu, 1, &mut m_img, s)?;
            self.norm1_ctx_lin
                .forward_dev(&format!("{p}.norm1_ctx"), temb_silu, 1, &mut m_txt, s)?;

            // AdaLayerNormZero for image
            s.norm_modulate_dev(FLUX_NORM, img, &m_img, d, Some(0), img_len, d, FLUX_NORM_EPS, &mut ln_img, &mut n_img)?;

            // AdaLayerNormZero for text
            s.norm_modulate_dev(FLUX_NORM, txt, &m_txt, d, Some(0), txt_len, d, FLUX_NORM_EPS, &mut ln_txt, &mut n_txt)?;

            let (iq_k, ik_k, iv_k) = (format!("{p}.to_q"), format!("{p}.to_k"), format!("{p}.to_v"));
            s.linear_group_dev(
                &n_img,
                img_len,
                &mut [
                    (iq_k.as_str(), &self.to_q, &mut iq),
                    (ik_k.as_str(), &self.to_k, &mut ik),
                    (iv_k.as_str(), &self.to_v, &mut iv),
                ],
            )?;
            let (tq_k, tk_k, tv_k) = (format!("{p}.add_q"), format!("{p}.add_k"), format!("{p}.add_v"));
            s.linear_group_dev(
                &n_txt,
                txt_len,
                &mut [
                    (tq_k.as_str(), &self.add_q, &mut tq),
                    (tk_k.as_str(), &self.add_k, &mut tk),
                    (tv_k.as_str(), &self.add_v, &mut tv),
                ],
            )?;
            // One sequence [txt, img]; without the kernel for it the parts are normed, joined and rotated one after the other.
            s.copy_f32_range(&mut jv, 0, &tv, 0, txt_len * d)?;
            s.copy_f32_range(&mut jv, txt_len * d, &iv, 0, img_len * d)?;
            let keys = ["norm_added_q", "norm_added_k", "norm_q", "norm_k"].map(|n| format!("{p}.{n}"));
            let rope = (rope_key, cos, sin);
            let t_norms = [(keys[0].as_str(), self.norm_added_q.as_slice()), (keys[1].as_str(), self.norm_added_k.as_slice())];
            let i_norms = [(keys[2].as_str(), self.norm_q.as_slice()), (keys[3].as_str(), self.norm_k.as_slice())];
            let joined = s.norm_rope_dev(t_norms, &tq, &tk, rope, 0, txt_len, h, hd, FLUX_NORM_EPS, &mut jq, &mut jk)?
                && s.norm_rope_dev(i_norms, &iq, &ik, rope, txt_len, img_len, h, hd, FLUX_NORM_EPS, &mut jq, &mut jk)?;
            if !joined {
                let mut tmp_i = s.scratch_buf("fl_db_qki", img_len * d)?;
                let r1 = s.rms_norm_dev(&format!("{p}.norm_q"), &self.norm_q, &iq, img_len * h, hd, FLUX_NORM_EPS, &mut tmp_i);
                if r1.is_ok() {
                    std::mem::swap(&mut iq, &mut tmp_i);
                }
                let r2 = r1.and_then(|()| s.rms_norm_dev(&format!("{p}.norm_k"), &self.norm_k, &ik, img_len * h, hd, FLUX_NORM_EPS, &mut tmp_i));
                if r2.is_ok() {
                    std::mem::swap(&mut ik, &mut tmp_i);
                }
                s.return_scratch("fl_db_qki", tmp_i);
                r2?;

                let mut tmp_t = s.scratch_buf("fl_db_qkt", txt_len * d)?;
                let rt1 = s.rms_norm_dev(&format!("{p}.norm_added_q"), &self.norm_added_q, &tq, txt_len * h, hd, FLUX_NORM_EPS, &mut tmp_t);
                if rt1.is_ok() {
                    std::mem::swap(&mut tq, &mut tmp_t);
                }
                let rt2 = rt1.and_then(|()| s.rms_norm_dev(&format!("{p}.norm_added_k"), &self.norm_added_k, &tk, txt_len * h, hd, FLUX_NORM_EPS, &mut tmp_t));
                if rt2.is_ok() {
                    std::mem::swap(&mut tk, &mut tmp_t);
                }
                s.return_scratch("fl_db_qkt", tmp_t);
                rt2?;
                s.copy_f32_range(&mut jq, 0, &tq, 0, txt_len * d)?;
                s.copy_f32_range(&mut jq, txt_len * d, &iq, 0, img_len * d)?;
                s.copy_f32_range(&mut jk, 0, &tk, 0, txt_len * d)?;
                s.copy_f32_range(&mut jk, txt_len * d, &ik, 0, img_len * d)?;
                s.rope_qk_dev(rope_key, cos, sin, &mut jq, &mut jk, u_len, h, h, hd, false)?;
            }
            s.attn_bidirectional_dev(&jq, &jk, &jv, u_len, h, h, hd, &mut j_attn)?;

            // Split [txt, img]
            s.slice_vec_dev(&j_attn, 0, txt_len * d, &mut t_attn)?;
            s.slice_vec_dev(&j_attn, txt_len * d, img_len * d, &mut i_attn)?;

            // Image residual + FFN
            self.to_out.forward_dev(&format!("{p}.to_out"), &i_attn, img_len, &mut i_out, s)?;
            s.slice_vec_dev(&m_img, 2 * d, d, &mut sb)?;
            s.row_gate_residual_dev(img, &i_out, &sb, img_len, d)?;
            s.norm_modulate_dev(FLUX_NORM, img, &m_img, 4 * d, Some(3 * d), img_len, d, FLUX_NORM_EPS, &mut ln_img, &mut n_img)?;
            self.ff0.forward_dev(&format!("{p}.ff0"), &n_img, img_len, &mut i_ff, s)?;
            s.gelu_tanh_dev(&i_ff, img_len * ffd, &mut i_ffa)?;
            self.ff2.forward_dev(&format!("{p}.ff2"), &i_ffa, img_len, &mut i_out, s)?;
            s.slice_vec_dev(&m_img, 5 * d, d, &mut sb)?;
            s.row_gate_residual_dev(img, &i_out, &sb, img_len, d)?;

            // Text residual + FFN
            self.to_add_out
                .forward_dev(&format!("{p}.to_add_out"), &t_attn, txt_len, &mut t_out, s)?;
            s.slice_vec_dev(&m_txt, 2 * d, d, &mut sb)?;
            s.row_gate_residual_dev(txt, &t_out, &sb, txt_len, d)?;
            s.norm_modulate_dev(FLUX_NORM, txt, &m_txt, 4 * d, Some(3 * d), txt_len, d, FLUX_NORM_EPS, &mut ln_txt, &mut n_txt)?;
            self.ff_ctx0
                .forward_dev(&format!("{p}.ff_ctx0"), &n_txt, txt_len, &mut t_ff, s)?;
            s.gelu_tanh_dev(&t_ff, txt_len * ffd, &mut t_ffa)?;
            self.ff_ctx2
                .forward_dev(&format!("{p}.ff_ctx2"), &t_ffa, txt_len, &mut t_out, s)?;
            s.slice_vec_dev(&m_txt, 5 * d, d, &mut sb)?;
            s.row_gate_residual_dev(txt, &t_out, &sb, txt_len, d)?;
            Ok(())
        })();

        s.return_scratch("fl_db_mi", m_img);
        s.return_scratch("fl_db_mt", m_txt);
        s.return_scratch("fl_db_slice", sb);
        s.return_scratch("fl_db_lni", ln_img);
        s.return_scratch("fl_db_ni", n_img);
        s.return_scratch("fl_db_lnt", ln_txt);
        s.return_scratch("fl_db_nt", n_txt);
        s.return_scratch("fl_db_iq", iq);
        s.return_scratch("fl_db_ik", ik);
        s.return_scratch("fl_db_iv", iv);
        s.return_scratch("fl_db_tq", tq);
        s.return_scratch("fl_db_tk", tk);
        s.return_scratch("fl_db_tv", tv);
        s.return_scratch("fl_db_jq", jq);
        s.return_scratch("fl_db_jk", jk);
        s.return_scratch("fl_db_jv", jv);
        s.return_scratch("fl_db_ja", j_attn);
        s.return_scratch("fl_db_ia", i_attn);
        s.return_scratch("fl_db_ta", t_attn);
        s.return_scratch("fl_db_io", i_out);
        s.return_scratch("fl_db_to", t_out);
        s.return_scratch("fl_db_iff", i_ff);
        s.return_scratch("fl_db_iffa", i_ffa);
        s.return_scratch("fl_db_tff", t_ff);
        s.return_scratch("fl_db_tffa", t_ffa);
        run
    }
}

struct FluxSingleBlock {
    key_prefix: String,
    mlp_dim: usize,
    norm_lin: Linear,
    proj_mlp: Linear,
    proj_out: Linear,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
}

impl FluxSingleBlock {
    fn take(store: &mut TensorStore, idx: usize, cfg: &FluxTransformerConfig, quant: WeightQuant) -> Result<Self, String> {
        let p = format!("single_transformer_blocks.{idx}");
        let d = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let mlp_dim = d * 4;
        Ok(Self {
            key_prefix: format!("flux.{p}"),
            mlp_dim,
            norm_lin: store.take_linear(&format!("{p}.norm.linear"), 3 * d, d, true, quant)?,
            proj_mlp: store.take_linear(&format!("{p}.proj_mlp"), mlp_dim, d, true, quant)?,
            proj_out: store.take_linear(&format!("{p}.proj_out"), d, d + mlp_dim, true, quant)?,
            to_q: store.take_linear(&format!("{p}.attn.to_q"), d, d, true, quant)?,
            to_k: store.take_linear(&format!("{p}.attn.to_k"), d, d, true, quant)?,
            to_v: store.take_linear(&format!("{p}.attn.to_v"), d, d, true, quant)?,
            norm_q: store.take_vec(&format!("{p}.attn.norm_q.weight"), hd)?,
            norm_k: store.take_vec(&format!("{p}.attn.norm_k.weight"), hd)?,
        })
    }

    fn release_host_weights(&self) -> usize {
        self.norm_lin.weight.release_host()
            + self.proj_mlp.weight.release_host()
            + self.proj_out.weight.release_host()
            + self.to_q.weight.release_host()
            + self.to_k.weight.release_host()
            + self.to_v.weight.release_host()
    }

    fn forward_cpu(
        &self,
        x: &mut [f32],
        u_len: usize,
        temb_silu: &[f32],
        cfg: &FluxTransformerConfig,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let m = self.norm_lin.forward(temb_silu, 1)?;
        // AdaLayerNormZeroSingle order: shift, scale, gate.
        let mut nx = layer_norm_no_affine(x, u_len, d, FLUX_NORM_EPS);
        apply_shift_scale_cpu(&mut nx, u_len, d, &m[0..d], &m[d..2 * d]);

        let mut mlp_h = self.proj_mlp.forward(&nx, u_len)?;
        for v in &mut mlp_h {
            *v = gelu_tanh(*v);
        }
        let mut q = rms_norm(&self.to_q.forward(&nx, u_len)?, u_len * h, hd, Some(&self.norm_q), FLUX_NORM_EPS);
        let mut k = rms_norm(&self.to_k.forward(&nx, u_len)?, u_len * h, hd, Some(&self.norm_k), FLUX_NORM_EPS);
        let v = self.to_v.forward(&nx, u_len)?;
        apply_complex_rope(&mut q, u_len, h, hd, cos, sin);
        apply_complex_rope(&mut k, u_len, h, hd, cos, sin);
        let attn = multihead_attention(&q, &k, &v, u_len, h, h, hd, None, false);

        let cat_dim = d + self.mlp_dim;
        let mut cat = Vec::with_capacity(u_len * cat_dim);
        for r in 0..u_len {
            cat.extend_from_slice(&attn[r * d..(r + 1) * d]);
            cat.extend_from_slice(&mlp_h[r * self.mlp_dim..(r + 1) * self.mlp_dim]);
        }
        let out = self.proj_out.forward(&cat, u_len)?;
        apply_gate_res_cpu(x, &out, &m[2 * d..3 * d], u_len, d);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &self,
        x: &mut DeviceBuffer,
        u_len: usize,
        temb_silu: &DeviceBuffer,
        cfg: &FluxTransformerConfig,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let d = cfg.inner_dim();
        let h = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let cat_dim = d + self.mlp_dim;
        let p = &self.key_prefix;

        let mut mod_buf = s.scratch_buf("fl_sb_mod", 3 * d)?;
        let mut sb = s.scratch_buf("fl_sb_slice", d)?;
        let mut ln = s.scratch_buf("fl_sb_ln", u_len * d)?;
        let mut nx = s.scratch_buf("fl_sb_nx", u_len * d)?;
        let mut mlp = s.scratch_buf("fl_sb_mlp", u_len * self.mlp_dim)?;
        let mut mlp_a = s.scratch_buf("fl_sb_mlpa", u_len * self.mlp_dim)?;
        let mut q = s.scratch_buf("fl_sb_q", u_len * d)?;
        let mut k = s.scratch_buf("fl_sb_k", u_len * d)?;
        let mut v = s.scratch_buf("fl_sb_v", u_len * d)?;
        let mut attn = s.scratch_buf("fl_sb_attn", u_len * d)?;
        let mut cat = s.scratch_buf("fl_sb_cat", u_len * cat_dim)?;
        let mut out = s.scratch_buf("fl_sb_out", u_len * d)?;

        let run = (|| -> Result<(), String> {
            self.norm_lin
                .forward_dev(&format!("{p}.norm"), temb_silu, 1, &mut mod_buf, s)?;
            s.norm_modulate_dev(FLUX_NORM, x, &mod_buf, d, Some(0), u_len, d, FLUX_NORM_EPS, &mut ln, &mut nx)?;

            let (nqk, nkk) = (format!("{p}.norm_q"), format!("{p}.norm_k"));
            let (mlpk, qk, kk, vk) = (
                format!("{p}.proj_mlp"),
                format!("{p}.to_q"),
                format!("{p}.to_k"),
                format!("{p}.to_v"),
            );
            s.linear_group_dev(
                &nx,
                u_len,
                &mut [
                    (mlpk.as_str(), &self.proj_mlp, &mut mlp),
                    (qk.as_str(), &self.to_q, &mut q),
                    (kk.as_str(), &self.to_k, &mut k),
                    (vk.as_str(), &self.to_v, &mut v),
                ],
            )?;
            let norms = [(nqk.as_str(), self.norm_q.as_slice()), (nkk.as_str(), self.norm_k.as_slice())];
            let rope = (rope_key, cos, sin);
            let mut rq = s.scratch_buf("fl_sb_rq", u_len * d)?;
            let mut rk = match s.scratch_buf("fl_sb_rk", u_len * d) {
                Ok(b) => b,
                Err(e) => {
                    s.return_scratch("fl_sb_rq", rq);
                    return Err(e);
                }
            };
            let done = s.norm_rope_dev(norms, &q, &k, rope, 0, u_len, h, hd, FLUX_NORM_EPS, &mut rq, &mut rk);
            if done == Ok(true) {
                std::mem::swap(&mut q, &mut rq);
                std::mem::swap(&mut k, &mut rk);
            }
            s.return_scratch("fl_sb_rq", rq);
            s.return_scratch("fl_sb_rk", rk);
            if !done? {
                let mut tmp = s.scratch_buf("fl_sb_qk", u_len * d)?;
                let r1 = s.rms_norm_dev(&nqk, &self.norm_q, &q, u_len * h, hd, FLUX_NORM_EPS, &mut tmp);
                if r1.is_ok() {
                    std::mem::swap(&mut q, &mut tmp);
                }
                let r2 = r1.and_then(|()| s.rms_norm_dev(&nkk, &self.norm_k, &k, u_len * h, hd, FLUX_NORM_EPS, &mut tmp));
                if r2.is_ok() {
                    std::mem::swap(&mut k, &mut tmp);
                }
                s.return_scratch("fl_sb_qk", tmp);
                r2?;
                s.rope_qk_dev(rope_key, cos, sin, &mut q, &mut k, u_len, h, h, hd, false)?;
            }
            s.attn_bidirectional_dev(&q, &k, &v, u_len, h, h, hd, &mut attn)?;

            s.concat_gelu_dev(&attn, &mlp, u_len, d, self.mlp_dim, &mut mlp_a, &mut cat)?;
            self.proj_out
                .forward_dev(&format!("{p}.proj_out"), &cat, u_len, &mut out, s)?;
            s.slice_vec_dev(&mod_buf, 2 * d, d, &mut sb)?;
            s.row_gate_residual_dev(x, &out, &sb, u_len, d)
        })();

        s.return_scratch("fl_sb_mod", mod_buf);
        s.return_scratch("fl_sb_slice", sb);
        s.return_scratch("fl_sb_ln", ln);
        s.return_scratch("fl_sb_nx", nx);
        s.return_scratch("fl_sb_mlp", mlp);
        s.return_scratch("fl_sb_mlpa", mlp_a);
        s.return_scratch("fl_sb_q", q);
        s.return_scratch("fl_sb_k", k);
        s.return_scratch("fl_sb_v", v);
        s.return_scratch("fl_sb_attn", attn);
        s.return_scratch("fl_sb_cat", cat);
        s.return_scratch("fl_sb_out", out);
        run
    }
}

#[inline]
fn apply_shift_scale_cpu(x: &mut [f32], rows: usize, dim: usize, shift: &[f32], scale: &[f32]) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        for i in 0..dim {
            row[i] = row[i] * (1.0 + scale[i]) + shift[i];
        }
    }
}

#[inline]
fn apply_gate_res_cpu(x: &mut [f32], branch: &[f32], gate: &[f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let dst = &mut x[r * dim..(r + 1) * dim];
        let src = &branch[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dst[i] += gate[i] * src[i];
        }
    }
}

/// Loaded `FluxTransformer2DModel` supporting both `dev` (`guidance_embeds=true`) and `schnell` (`false`).
pub struct FluxTransformer {
    pub config: FluxTransformerConfig,
    x_embedder: Linear,
    context_embedder: Linear,
    timestep_embedder: Mlp2,
    guidance_embedder: Option<Mlp2>,
    text_embedder: Mlp2,
    transformer_blocks: Vec<FluxDoubleBlock>,
    single_transformer_blocks: Vec<FluxSingleBlock>,
    norm_out_lin: Linear,
    proj_out: Linear,
    pub tensors_loaded: usize,
}

fn infer_flux_config(
    store: &super::formats::UnifiedTensorStore,
    format: super::formats::TensorFormat,
    guidance_embeds: bool,
) -> Result<FluxTransformerConfig, String> {
    let is_bfl = format == super::formats::TensorFormat::FluxBfl;
    let img_in = store
        .shape_of(if is_bfl { "img_in.weight" } else { "x_embedder.weight" })
        .ok_or("transformer: missing img_in / x_embedder weight")?;
    let txt_in = store
        .shape_of(if is_bfl { "txt_in.weight" } else { "context_embedder.weight" })
        .ok_or("transformer: missing txt_in / context_embedder weight")?;
    let vec_in = store
        .shape_of(if is_bfl {
            "vector_in.in_layer.weight"
        } else {
            "time_text_embed.text_embedder.linear_1.weight"
        })
        .ok_or("transformer: missing vector_in / text_embedder weight")?;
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
    if img_in.len() != 2 || txt_in.len() != 2 || vec_in.len() != 2 || out_proj.len() != 2 || qn.len() != 1 {
        return Err("transformer: unexpected tensor rank while inferring FLUX config".into());
    }
    let d = img_in[0];
    let in_channels = img_in[1];
    let out_channels = out_proj[0];
    let joint_attention_dim = txt_in[1];
    let pooled_projection_dim = vec_in[1];
    let attention_head_dim = qn[0];
    if attention_head_dim == 0 || !d.is_multiple_of(attention_head_dim) {
        return Err(format!(
            "transformer: inner_dim={d} not divisible by attention_head_dim={attention_head_dim}"
        ));
    }
    let num_attention_heads = d / attention_head_dim;
    let num_layers = if is_bfl {
        store.count_indexed_blocks("double_blocks", "img_attn.qkv.weight")
    } else {
        store.count_indexed_blocks("transformer_blocks", "attn.to_q.weight")
    };
    let num_single_layers = if is_bfl {
        store.count_indexed_blocks("single_blocks", "linear1.weight")
    } else {
        store.count_indexed_blocks("single_transformer_blocks", "attn.to_q.weight")
    };
    if num_layers == 0 && num_single_layers == 0 {
        return Err("transformer: found 0 double and 0 single blocks in FLUX file".into());
    }
    let axes_dims_rope = super::formats::infer_flux_axes_dims(attention_head_dim)?;
    Ok(FluxTransformerConfig {
        patch_size: 1,
        in_channels,
        out_channels,
        num_layers,
        num_single_layers,
        attention_head_dim,
        num_attention_heads,
        joint_attention_dim,
        pooled_projection_dim,
        guidance_embeds,
        axes_dims_rope,
    })
}

fn take_flux_double_bfl(
    store: &mut super::formats::UnifiedTensorStore,
    idx: usize,
    cfg: &FluxTransformerConfig,
    quant: WeightQuant,
    preserve_native: bool,
) -> Result<FluxDoubleBlock, String> {
    let p = format!("double_blocks.{idx}");
    let dp = format!("transformer_blocks.{idx}");
    let d = cfg.inner_dim();
    let hd = cfg.attention_head_dim;
    let ffd = d * 4;
    let (to_q, to_k, to_v) = store.take_fused_qkv(
        &format!("{p}.img_attn.qkv"),
        d,
        true,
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
        true,
        quant,
        preserve_native,
        (
            &format!("{dp}.attn.add_q_proj.weight"),
            &format!("{dp}.attn.add_k_proj.weight"),
            &format!("{dp}.attn.add_v_proj.weight"),
        ),
    )?;
    Ok(FluxDoubleBlock {
        key_prefix: format!("flux.{dp}"),
        norm1_lin: store.take_linear_named(
            &format!("{p}.img_mod.lin"),
            &format!("{dp}.norm1.linear.weight"),
            6 * d,
            d,
            true,
            quant,
            preserve_native,
        )?,
        norm1_ctx_lin: store.take_linear_named(
            &format!("{p}.txt_mod.lin"),
            &format!("{dp}.norm1_context.linear.weight"),
            6 * d,
            d,
            true,
            quant,
            preserve_native,
        )?,
        to_q,
        to_k,
        to_v,
        to_out: store.take_linear_named(
            &format!("{p}.img_attn.proj"),
            &format!("{dp}.attn.to_out.0.weight"),
            d,
            d,
            true,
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
            true,
            quant,
            preserve_native,
        )?,
        norm_added_q: store.take_vec(&format!("{p}.txt_attn.norm.query_norm.scale"), hd)?,
        norm_added_k: store.take_vec(&format!("{p}.txt_attn.norm.key_norm.scale"), hd)?,
        ff0: store.take_linear_named(
            &format!("{p}.img_mlp.0"),
            &format!("{dp}.ff.net.0.proj.weight"),
            ffd,
            d,
            true,
            quant,
            preserve_native,
        )?,
        ff2: store.take_linear_named(
            &format!("{p}.img_mlp.2"),
            &format!("{dp}.ff.net.2.weight"),
            d,
            ffd,
            true,
            quant,
            preserve_native,
        )?,
        ff_ctx0: store.take_linear_named(
            &format!("{p}.txt_mlp.0"),
            &format!("{dp}.ff_context.net.0.proj.weight"),
            ffd,
            d,
            true,
            quant,
            preserve_native,
        )?,
        ff_ctx2: store.take_linear_named(
            &format!("{p}.txt_mlp.2"),
            &format!("{dp}.ff_context.net.2.weight"),
            d,
            ffd,
            true,
            quant,
            preserve_native,
        )?,
    })
}

fn take_flux_single_bfl(
    store: &mut super::formats::UnifiedTensorStore,
    idx: usize,
    cfg: &FluxTransformerConfig,
    quant: WeightQuant,
    preserve_native: bool,
) -> Result<FluxSingleBlock, String> {
    let p = format!("single_blocks.{idx}");
    let dp = format!("single_transformer_blocks.{idx}");
    let d = cfg.inner_dim();
    let hd = cfg.attention_head_dim;
    let mlp_dim = d * 4;
    let (to_q, to_k, to_v, proj_mlp) = store.take_fused_linear1(
        &format!("{p}.linear1"),
        d,
        mlp_dim,
        quant,
        preserve_native,
        (
            &format!("{dp}.attn.to_q.weight"),
            &format!("{dp}.attn.to_k.weight"),
            &format!("{dp}.attn.to_v.weight"),
            &format!("{dp}.proj_mlp.weight"),
        ),
    )?;
    Ok(FluxSingleBlock {
        key_prefix: format!("flux.{dp}"),
        mlp_dim,
        norm_lin: store.take_linear_named(
            &format!("{p}.modulation.lin"),
            &format!("{dp}.norm.linear.weight"),
            3 * d,
            d,
            true,
            quant,
            preserve_native,
        )?,
        proj_mlp,
        proj_out: store.take_linear_named(
            &format!("{p}.linear2"),
            &format!("{dp}.proj_out.weight"),
            d,
            d + mlp_dim,
            true,
            quant,
            preserve_native,
        )?,
        to_q,
        to_k,
        to_v,
        norm_q: store.take_vec(&format!("{p}.norm.query_norm.scale"), hd)?,
        norm_k: store.take_vec(&format!("{p}.norm.key_norm.scale"), hd)?,
    })
}

fn take_flux_double_diffusers(
    store: &mut super::formats::UnifiedTensorStore,
    idx: usize,
    cfg: &FluxTransformerConfig,
    quant: WeightQuant,
    preserve_native: bool,
) -> Result<FluxDoubleBlock, String> {
    let p = format!("transformer_blocks.{idx}");
    let d = cfg.inner_dim();
    let hd = cfg.attention_head_dim;
    let ffd = d * 4;
    Ok(FluxDoubleBlock {
        key_prefix: format!("flux.{p}"),
        norm1_lin: store.take_linear(&format!("{p}.norm1.linear"), 6 * d, d, true, quant, preserve_native)?,
        norm1_ctx_lin: store.take_linear(&format!("{p}.norm1_context.linear"), 6 * d, d, true, quant, preserve_native)?,
        to_q: store.take_linear(&format!("{p}.attn.to_q"), d, d, true, quant, preserve_native)?,
        to_k: store.take_linear(&format!("{p}.attn.to_k"), d, d, true, quant, preserve_native)?,
        to_v: store.take_linear(&format!("{p}.attn.to_v"), d, d, true, quant, preserve_native)?,
        to_out: store.take_linear(&format!("{p}.attn.to_out.0"), d, d, true, quant, preserve_native)?,
        norm_q: store.take_vec(&format!("{p}.attn.norm_q.weight"), hd)?,
        norm_k: store.take_vec(&format!("{p}.attn.norm_k.weight"), hd)?,
        add_q: store.take_linear(&format!("{p}.attn.add_q_proj"), d, d, true, quant, preserve_native)?,
        add_k: store.take_linear(&format!("{p}.attn.add_k_proj"), d, d, true, quant, preserve_native)?,
        add_v: store.take_linear(&format!("{p}.attn.add_v_proj"), d, d, true, quant, preserve_native)?,
        to_add_out: store.take_linear(&format!("{p}.attn.to_add_out"), d, d, true, quant, preserve_native)?,
        norm_added_q: store.take_vec(&format!("{p}.attn.norm_added_q.weight"), hd)?,
        norm_added_k: store.take_vec(&format!("{p}.attn.norm_added_k.weight"), hd)?,
        ff0: store.take_linear(&format!("{p}.ff.net.0.proj"), ffd, d, true, quant, preserve_native)?,
        ff2: store.take_linear(&format!("{p}.ff.net.2"), d, ffd, true, quant, preserve_native)?,
        ff_ctx0: store.take_linear(&format!("{p}.ff_context.net.0.proj"), ffd, d, true, quant, preserve_native)?,
        ff_ctx2: store.take_linear(&format!("{p}.ff_context.net.2"), d, ffd, true, quant, preserve_native)?,
    })
}

fn take_flux_single_diffusers(
    store: &mut super::formats::UnifiedTensorStore,
    idx: usize,
    cfg: &FluxTransformerConfig,
    quant: WeightQuant,
    preserve_native: bool,
) -> Result<FluxSingleBlock, String> {
    let p = format!("single_transformer_blocks.{idx}");
    let d = cfg.inner_dim();
    let hd = cfg.attention_head_dim;
    let mlp_dim = d * 4;
    Ok(FluxSingleBlock {
        key_prefix: format!("flux.{p}"),
        mlp_dim,
        norm_lin: store.take_linear(&format!("{p}.norm.linear"), 3 * d, d, true, quant, preserve_native)?,
        proj_mlp: store.take_linear(&format!("{p}.proj_mlp"), mlp_dim, d, true, quant, preserve_native)?,
        proj_out: store.take_linear(&format!("{p}.proj_out"), d, d + mlp_dim, true, quant, preserve_native)?,
        to_q: store.take_linear(&format!("{p}.attn.to_q"), d, d, true, quant, preserve_native)?,
        to_k: store.take_linear(&format!("{p}.attn.to_k"), d, d, true, quant, preserve_native)?,
        to_v: store.take_linear(&format!("{p}.attn.to_v"), d, d, true, quant, preserve_native)?,
        norm_q: store.take_vec(&format!("{p}.attn.norm_q.weight"), hd)?,
        norm_k: store.take_vec(&format!("{p}.attn.norm_k.weight"), hd)?,
    })
}

impl FluxTransformer {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let cfg = FluxTransformerConfig::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "transformer")?;
        let d = cfg.inner_dim();
        let x_embedder = store.take_linear("x_embedder", d, cfg.in_channels, true, quant)?;
        let context_embedder =
            store.take_linear("context_embedder", d, cfg.joint_attention_dim, true, quant)?;
        let timestep_embedder = Mlp2::take(&mut store, "time_text_embed.timestep_embedder", TIMESTEP_FREQ_DIM, d, quant)?;
        let guidance_embedder = if cfg.guidance_embeds {
            Some(Mlp2::take(
                &mut store,
                "time_text_embed.guidance_embedder",
                TIMESTEP_FREQ_DIM,
                d,
                quant,
            )?)
        } else {
            None
        };
        let text_embedder = Mlp2::take(
            &mut store,
            "time_text_embed.text_embedder",
            cfg.pooled_projection_dim,
            d,
            quant,
        )?;
        let mut transformer_blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            transformer_blocks.push(FluxDoubleBlock::take(&mut store, i, &cfg, quant)?);
        }
        let mut single_transformer_blocks = Vec::with_capacity(cfg.num_single_layers);
        for i in 0..cfg.num_single_layers {
            single_transformer_blocks.push(FluxSingleBlock::take(&mut store, i, &cfg, quant)?);
        }
        let norm_out_lin = store.take_linear("norm_out.linear", 2 * d, d, true, quant)?;
        let proj_out = store.take_linear("proj_out", cfg.out_channels, d, true, quant)?;
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            x_embedder,
            context_embedder,
            timestep_embedder,
            guidance_embedder,
            text_embedder,
            transformer_blocks,
            single_transformer_blocks,
            norm_out_lin,
            proj_out,
            tensors_loaded,
        })
    }

    /// Loads a FLUX.1 transformer (`dev` or `schnell`) from a single `.safetensors`
    /// (BF16/F16/F32/FP8/scaled FP8) or `.gguf` file (BFL/ComfyUI/`city96` keys or diffusers keys,
    /// with or without `model.diffusion_model.`). GGUF quantized tensors stay in their exact native format.
    pub fn load_single_file(
        path: &Path,
        quant: WeightQuant,
        cfg_override: Option<&FluxTransformerConfig>,
    ) -> Result<Self, String> {
        let mut store = super::formats::UnifiedTensorStore::open_file(path, "transformer")?;
        let preserve_native = true;
        let shapes = store.tensor_shapes();
        let (family, format) = super::formats::detect_family(&shapes)?;
        if !family.is_flux() {
            return Err(format!(
                "expected FLUX.1 transformer in '{}', detected '{}'",
                path.display(),
                family.as_str()
            ));
        }

        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_flux_config(&store, format, family.has_guidance_embeds())?,
        };
        let d = cfg.inner_dim();
        let is_bfl = format == super::formats::TensorFormat::FluxBfl;

        if is_bfl {
            let x_embedder = store.take_linear_named(
                "img_in",
                "x_embedder.weight",
                d,
                cfg.in_channels,
                true,
                quant,
                preserve_native,
            )?;
            let context_embedder = store.take_linear_named(
                "txt_in",
                "context_embedder.weight",
                d,
                cfg.joint_attention_dim,
                true,
                quant,
                preserve_native,
            )?;
            let timestep_embedder = Mlp2 {
                key_prefix: "flux.time_text_embed.timestep_embedder".to_owned(),
                linear_1: store.take_linear_named(
                    "time_in.in_layer",
                    "time_text_embed.timestep_embedder.linear_1.weight",
                    d,
                    TIMESTEP_FREQ_DIM,
                    true,
                    quant,
                    preserve_native,
                )?,
                linear_2: store.take_linear_named(
                    "time_in.out_layer",
                    "time_text_embed.timestep_embedder.linear_2.weight",
                    d,
                    d,
                    true,
                    quant,
                    preserve_native,
                )?,
            };
            let guidance_embedder = if cfg.guidance_embeds {
                Some(Mlp2 {
                    key_prefix: "flux.time_text_embed.guidance_embedder".to_owned(),
                    linear_1: store.take_linear_named(
                        "guidance_in.in_layer",
                        "time_text_embed.guidance_embedder.linear_1.weight",
                        d,
                        TIMESTEP_FREQ_DIM,
                        true,
                        quant,
                        preserve_native,
                    )?,
                    linear_2: store.take_linear_named(
                        "guidance_in.out_layer",
                        "time_text_embed.guidance_embedder.linear_2.weight",
                        d,
                        d,
                        true,
                        quant,
                        preserve_native,
                    )?,
                })
            } else {
                None
            };
            let text_embedder = Mlp2 {
                key_prefix: "flux.time_text_embed.text_embedder".to_owned(),
                linear_1: store.take_linear_named(
                    "vector_in.in_layer",
                    "time_text_embed.text_embedder.linear_1.weight",
                    d,
                    cfg.pooled_projection_dim,
                    true,
                    quant,
                    preserve_native,
                )?,
                linear_2: store.take_linear_named(
                    "vector_in.out_layer",
                    "time_text_embed.text_embedder.linear_2.weight",
                    d,
                    d,
                    true,
                    quant,
                    preserve_native,
                )?,
            };

            let mut transformer_blocks = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                transformer_blocks.push(take_flux_double_bfl(&mut store, i, &cfg, quant, preserve_native)?);
            }
            let mut single_transformer_blocks = Vec::with_capacity(cfg.num_single_layers);
            for i in 0..cfg.num_single_layers {
                single_transformer_blocks.push(take_flux_single_bfl(&mut store, i, &cfg, quant, preserve_native)?);
            }
            // BFL `final_layer.adaLN_modulation.1` packs [shift, scale]; diffusers expects [scale, shift].
            let norm_out_lin = store.take_swapped_halves_linear(
                "final_layer.adaLN_modulation.1",
                "norm_out.linear.weight",
                2 * d,
                d,
                quant,
                preserve_native,
            )?;
            let proj_out = store.take_linear_named(
                "final_layer.linear",
                "proj_out.weight",
                cfg.out_channels,
                d,
                true,
                quant,
                preserve_native,
            )?;
            let tensors_loaded = store.finish_strict()?;
            return Ok(Self {
                config: cfg,
                x_embedder,
                context_embedder,
                timestep_embedder,
                guidance_embedder,
                text_embedder,
                transformer_blocks,
                single_transformer_blocks,
                norm_out_lin,
                proj_out,
                tensors_loaded,
            });
        }

        // Single-file diffusers layout
        let x_embedder = store.take_linear("x_embedder", d, cfg.in_channels, true, quant, preserve_native)?;
        let context_embedder =
            store.take_linear("context_embedder", d, cfg.joint_attention_dim, true, quant, preserve_native)?;
        let timestep_embedder = Mlp2 {
            key_prefix: "flux.time_text_embed.timestep_embedder".to_owned(),
            linear_1: store.take_linear("time_text_embed.timestep_embedder.linear_1", d, TIMESTEP_FREQ_DIM, true, quant, preserve_native)?,
            linear_2: store.take_linear("time_text_embed.timestep_embedder.linear_2", d, d, true, quant, preserve_native)?,
        };
        let guidance_embedder = if cfg.guidance_embeds {
            Some(Mlp2 {
                key_prefix: "flux.time_text_embed.guidance_embedder".to_owned(),
                linear_1: store.take_linear("time_text_embed.guidance_embedder.linear_1", d, TIMESTEP_FREQ_DIM, true, quant, preserve_native)?,
                linear_2: store.take_linear("time_text_embed.guidance_embedder.linear_2", d, d, true, quant, preserve_native)?,
            })
        } else {
            None
        };
        let text_embedder = Mlp2 {
            key_prefix: "flux.time_text_embed.text_embedder".to_owned(),
            linear_1: store.take_linear("time_text_embed.text_embedder.linear_1", d, cfg.pooled_projection_dim, true, quant, preserve_native)?,
            linear_2: store.take_linear("time_text_embed.text_embedder.linear_2", d, d, true, quant, preserve_native)?,
        };
        let mut transformer_blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            transformer_blocks.push(take_flux_double_diffusers(&mut store, i, &cfg, quant, preserve_native)?);
        }
        let mut single_transformer_blocks = Vec::with_capacity(cfg.num_single_layers);
        for i in 0..cfg.num_single_layers {
            single_transformer_blocks.push(take_flux_single_diffusers(&mut store, i, &cfg, quant, preserve_native)?);
        }
        let norm_out_lin = store.take_linear("norm_out.linear", 2 * d, d, true, quant, preserve_native)?;
        let proj_out = store.take_linear("proj_out", cfg.out_channels, d, true, quant, preserve_native)?;
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            x_embedder,
            context_embedder,
            timestep_embedder,
            guidance_embedder,
            text_embedder,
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
            + self.timestep_embedder.release_host_weights()
            + self.text_embedder.release_host_weights()
            + self.norm_out_lin.weight.release_host()
            + self.proj_out.weight.release_host();
        if let Some(g) = &self.guidance_embedder {
            freed += g.release_host_weights();
        }
        for b in &self.transformer_blocks {
            freed += b.release_host_weights();
        }
        for b in &self.single_transformer_blocks {
            freed += b.release_host_weights();
        }
        freed
    }

    /// Returns `(canonical_key, in_features, out_features)` for every linear layer in the transformer.
    pub fn linear_layers(&self) -> Vec<(String, usize, usize)> {
        self.linears()
            .into_iter()
            .map(|l| (super::lora::normalize_target_key(l.weight.name()), l.weight.cols(), l.weight.rows()))
            .collect()
    }

    /// Every linear layer of the transformer.
    fn linears(&self) -> Vec<&Linear> {
        let mut out = Vec::new();
        let mut push = |lin| out.push(lin);
        push(&self.x_embedder);
        push(&self.context_embedder);
        push(&self.timestep_embedder.linear_1);
        push(&self.timestep_embedder.linear_2);
        push(&self.text_embedder.linear_1);
        push(&self.text_embedder.linear_2);
        if let Some(g) = &self.guidance_embedder {
            push(&g.linear_1);
            push(&g.linear_2);
        }
        for b in &self.transformer_blocks {
            push(&b.norm1_lin);
            push(&b.norm1_ctx_lin);
            push(&b.to_q);
            push(&b.to_k);
            push(&b.to_v);
            push(&b.to_out);
            push(&b.add_q);
            push(&b.add_k);
            push(&b.add_v);
            push(&b.to_add_out);
            push(&b.ff0);
            push(&b.ff2);
            push(&b.ff_ctx0);
            push(&b.ff_ctx2);
        }
        for b in &self.single_transformer_blocks {
            push(&b.norm_lin);
            push(&b.proj_mlp);
            push(&b.proj_out);
            push(&b.to_q);
            push(&b.to_k);
            push(&b.to_v);
        }
        push(&self.norm_out_lin);
        push(&self.proj_out);
        out
    }

    pub fn is_host_released(&self) -> bool {
        self.x_embedder.weight.is_host_released()
            && self.context_embedder.weight.is_host_released()
            && self.proj_out.weight.is_host_released()
            && self.transformer_blocks.iter().all(|b| b.to_q.weight.is_host_released())
            && self.single_transformer_blocks.iter().all(|b| b.to_q.weight.is_host_released())
    }

    /// Runs one single-image forward pass matching `FluxTransformer2DModel.forward`.
    /// `hidden_states`: `[img_len, in_channels]` (packed), `encoder_hidden_states`: `[txt_len, joint_attention_dim]`,
    /// `pooled_projections`: `[pooled_projection_dim]`, `timestep_norm`: `t / 1000.0`,
    /// `guidance`: `guidance_scale` (when `guidance_embeds=true`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single(
        &self,
        hidden_states: &[f32],
        h_p: usize,
        w_p: usize,
        encoder_hidden_states: &[f32],
        txt_len: usize,
        pooled_projections: &[f32],
        timestep_norm: f32,
        guidance: Option<f32>,
        backend: Option<&Arc<dyn Backend>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<Vec<f32>, String> {
        let mut dev = match backend {
            Some(b) => Some(DeviceState::open(Arc::clone(b), "device")?),
            None => None,
        };
        let mut session = dev.as_mut().map(|s| BackendSession::new(s, tracker));
        if let Some(s) = session.as_mut() {
            let prep = self.prepare_prompt_dev(encoder_hidden_states, txt_len, pooled_projections, guidance, s)?;
            let ids = build_flux_ids(txt_len, h_p, w_p);
            let (cos, sin) = build_flux_rope(&ids, FLUX_ROPE_THETA, self.config.axes_dims_rope);
            let rope_key = format!("flux.rope.{h_p}x{w_p}.t{txt_len}");
            let res = self.forward_step_dev(hidden_states, h_p * w_p, timestep_norm, &prep, &rope_key, &cos, &sin, None, s);
            s.free_buf(prep.txt_dev);
            s.free_buf(prep.base_cond_dev);
            return res;
        }
        self.forward_single_cpu(
            hidden_states,
            h_p,
            w_p,
            encoder_hidden_states,
            txt_len,
            pooled_projections,
            timestep_norm,
            guidance,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_single_cpu(
        &self,
        hidden_states: &[f32],
        h_p: usize,
        w_p: usize,
        encoder_hidden_states: &[f32],
        txt_len: usize,
        pooled_projections: &[f32],
        timestep_norm: f32,
        guidance: Option<f32>,
        mut cache: Option<&mut StepCache>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let d = cfg.inner_dim();
        let img_len = h_p * w_p;
        let u_len = txt_len + img_len;
        let mut img = self.x_embedder.forward(hidden_states, img_len)?;
        let mut txt = self.context_embedder.forward(encoder_hidden_states, txt_len)?;

        let mut temb = self
            .timestep_embedder
            .forward_cpu(&sinusoidal_embedding(timestep_norm * 1000.0, TIMESTEP_FREQ_DIM))?;
        if let Some(ge) = &self.guidance_embedder {
            let g_val = guidance.unwrap_or(DEFAULT_GUIDANCE_DEV);
            let g_emb = ge.forward_cpu(&sinusoidal_embedding(g_val * 1000.0, TIMESTEP_FREQ_DIM))?;
            for (dst, &gv) in temb.iter_mut().zip(g_emb.iter()) {
                *dst += gv;
            }
        }
        let pooled_emb = self.text_embedder.forward_cpu(pooled_projections)?;
        for (dst, &pv) in temb.iter_mut().zip(pooled_emb.iter()) {
            *dst += pv;
        }
        let temb_silu: Vec<f32> = temb.iter().map(|&v| silu(v)).collect();

        let ids = build_flux_ids(txt_len, h_p, w_p);
        let (cos, sin) = build_flux_rope(&ids, FLUX_ROPE_THETA, cfg.axes_dims_rope);

        let mut reuse = false;
        for (i, block) in self.transformer_blocks.iter().enumerate() {
            if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                c.before_first_block_cpu(&img);
            }
            block.forward_cpu(&mut img, &mut txt, img_len, txt_len, &temb_silu, cfg, &cos, &sin)?;
            if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                reuse = c.after_first_block_cpu(&img, img_len * d);
                if reuse {
                    break;
                }
            }
        }

        let mut unified = Vec::with_capacity(u_len * d);
        unified.extend_from_slice(&txt);
        unified.extend_from_slice(&img);
        if !reuse {
            for block in &self.single_transformer_blocks {
                block.forward_cpu(&mut unified, u_len, &temb_silu, cfg, &cos, &sin)?;
            }
        }
        if let Some(c) = cache {
            c.finish_cpu(&mut unified[txt_len * d..], reuse);
        }
        let final_img = &unified[txt_len * d..];
        let norm_m = self.norm_out_lin.forward(&temb_silu, 1)?;
        // AdaLayerNormContinuous order: scale, shift (opposite of AdaLayerNormZero!).
        let mut out_h = layer_norm_no_affine(final_img, img_len, d, FLUX_NORM_EPS);
        apply_shift_scale_cpu(&mut out_h, img_len, d, &norm_m[d..2 * d], &norm_m[0..d]);
        self.proj_out.forward(&out_h, img_len)
    }

    /// Uploads and projects T5 `txt`, CLIP `pooled`, and optional `guidance` ONCE per prompt.
    fn prepare_prompt_dev(
        &self,
        t5_embeds: &[f32],
        txt_len: usize,
        pooled: &[f32],
        guidance: Option<f32>,
        s: &mut BackendSession<'_>,
    ) -> Result<PreparedFluxPromptDev, String> {
        let d = self.config.inner_dim();
        let t5_in = s.upload_new(t5_embeds)?;
        let mut txt_dev = s.alloc_buf(txt_len * d)?;
        let tr = self
            .context_embedder
            .forward_dev("flux.context_embedder", &t5_in, txt_len, &mut txt_dev, s);
        s.free_buf(t5_in);
        if let Err(e) = tr {
            s.free_buf(txt_dev);
            return Err(e);
        }

        let pooled_in = s.upload_new(pooled)?;
        let base_cond_res = self.text_embedder.forward_dev(&pooled_in, s);
        s.free_buf(pooled_in);
        let mut base_cond_dev = match base_cond_res {
            Ok(b) => b,
            Err(e) => {
                s.free_buf(txt_dev);
                return Err(e);
            }
        };

        if let Some(ge) = &self.guidance_embedder {
            let g_val = guidance.unwrap_or(DEFAULT_GUIDANCE_DEV);
            let g_in = match s.upload_new(&sinusoidal_embedding(g_val * 1000.0, TIMESTEP_FREQ_DIM)) {
                Ok(b) => b,
                Err(e) => {
                    s.free_buf(txt_dev);
                    s.free_buf(base_cond_dev);
                    return Err(e);
                }
            };
            let g_res = ge.forward_dev(&g_in, s);
            s.free_buf(g_in);
            let g_dev = match g_res {
                Ok(b) => b,
                Err(e) => {
                    s.free_buf(txt_dev);
                    s.free_buf(base_cond_dev);
                    return Err(e);
                }
            };
            let add_r = s.residual_add_dev(&mut base_cond_dev, &g_dev, d, 1.0);
            s.free_buf(g_dev);
            if let Err(e) = add_r {
                s.free_buf(txt_dev);
                s.free_buf(base_cond_dev);
                return Err(e);
            }
        }

        Ok(PreparedFluxPromptDev {
            txt_dev,
            txt_len,
            base_cond_dev,
        })
    }

    /// Runs one denoising step entirely on device with EXACTLY 2 uploads (`packed_latents` + `t_emb`)
    /// and 1 download (`img_len * out_channels`), independent of `num_layers` / `num_single_layers`.
    #[allow(clippy::too_many_arguments)]
    fn forward_step_dev(
        &self,
        packed_latents: &[f32],
        img_len: usize,
        timestep_norm: f32,
        prep: &PreparedFluxPromptDev,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        mut cache: Option<&mut StepCache>,
        s: &mut BackendSession<'_>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let d = cfg.inner_dim();
        let txt_len = prep.txt_len;
        let u_len = txt_len + img_len;

        let lat_in = s.upload_new(packed_latents)?;
        let t_in = match s.upload_new(&sinusoidal_embedding(timestep_norm * 1000.0, TIMESTEP_FREQ_DIM)) {
            Ok(b) => b,
            Err(e) => {
                s.free_buf(lat_in);
                return Err(e);
            }
        };
        let mut img_dev = s.scratch_buf("fl_img", img_len * d)?;
        let mut txt_dev = s.scratch_buf("fl_txt", txt_len * d)?;
        let mut u_dev = s.scratch_buf("fl_u", u_len * d)?;
        let mut final_img = s.scratch_buf("fl_fimg", img_len * d)?;
        let mut ln_out = s.scratch_buf("fl_lno", img_len * d)?;
        let mut mod_out = s.scratch_buf("fl_modo", 2 * d)?;
        let mut temb_silu = s.scratch_buf("fl_tsilu", d)?;
        let mut out_h = s.scratch_buf("fl_outh", img_len * d)?;
        let mut proj_dev = s.scratch_buf("fl_proj", img_len * cfg.out_channels)?;

        let run = (|| -> Result<Vec<f32>, String> {
            self.x_embedder
                .forward_dev("flux.x_embedder", &lat_in, img_len, &mut img_dev, s)?;
            s.copy_f32_range(&mut txt_dev, 0, &prep.txt_dev, 0, txt_len * d)?;

            let mut temb = self.timestep_embedder.forward_dev(&t_in, s)?;
            let r_add = s.residual_add_dev(&mut temb, &prep.base_cond_dev, d, 1.0);
            let r_silu = r_add.and_then(|()| s.silu_dev(&temb, d, &mut temb_silu));
            s.free_buf(temb);
            r_silu?;

            let mut reuse = false;
            for (i, block) in self.transformer_blocks.iter().enumerate() {
                if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                    c.before_first_block(s, &img_dev, img_len * d)?;
                }
                block.forward_dev(
                    &mut img_dev,
                    &mut txt_dev,
                    img_len,
                    txt_len,
                    &temb_silu,
                    cfg,
                    rope_key,
                    cos,
                    sin,
                    s,
                )?;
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
                    block.forward_dev(&mut u_dev, u_len, &temb_silu, cfg, rope_key, cos, sin, s)?;
                }
                s.slice_vec_dev(&u_dev, txt_len * d, img_len * d, &mut final_img)?;
            }
            if let Some(c) = cache {
                c.finish(s, &mut final_img, img_len * d, reuse)?;
            }
            self.norm_out_lin
                .forward_dev("flux.norm_out", &temb_silu, 1, &mut mod_out, s)?;
            // AdaLayerNormContinuous order: scale, shift.
            s.norm_modulate_dev(FLUX_NORM, &final_img, &mod_out, 0, Some(d), img_len, d, FLUX_NORM_EPS, &mut ln_out, &mut out_h)?;
            self.proj_out
                .forward_dev("flux.proj_out", &out_h, img_len, &mut proj_dev, s)?;
            s.download_f32(&proj_dev, img_len * cfg.out_channels)
        })();

        s.free_buf(lat_in);
        s.free_buf(t_in);
        s.return_scratch("fl_img", img_dev);
        s.return_scratch("fl_txt", txt_dev);
        s.return_scratch("fl_u", u_dev);
        s.return_scratch("fl_fimg", final_img);
        s.return_scratch("fl_lno", ln_out);
        s.return_scratch("fl_modo", mod_out);
        s.return_scratch("fl_tsilu", temb_silu);
        s.return_scratch("fl_outh", out_h);
        s.return_scratch("fl_proj", proj_dev);
        run
    }
}

struct PreparedFluxPromptDev {
    txt_dev: DeviceBuffer,
    txt_len: usize,
    base_cond_dev: DeviceBuffer,
}

fn tracker_needs_host_weights(tracker: &Mutex<DeviceTracker>) -> bool {
    tracker.lock().map_or(true, |tr| {
        tr.cpu_fallbacks.iter().any(|op| {
            op.starts_with("quantized_linear(") || op.starts_with("embedding_lookup(")
        })
    })
}

/// Complete pure-Rust `FluxPipeline` (`FLUX.1-dev` and `FLUX.1-schnell`).
pub struct FluxPipeline {
    source_label: String,
    model_id: String,
    weight_quant: WeightQuant,
    offload_text_encoder: bool,
    keep_image_model: std::sync::atomic::AtomicBool,
    /// Pooled CLIP output and T5 hidden states of the last prompts.
    prompts: PromptCache<(Vec<f32>, Vec<f32>)>,
    pub tokenizer: DiffusersTokenizer,
    pub tokenizer_2: DiffusersTokenizer,
    pub text_encoder: ClipTextEncoder,
    pub text_encoder_2: T5Encoder,
    pub transformer: FluxTransformer,
    pub vae: AutoencoderKl,
    pub scheduler_config: FlowMatchEulerConfig,
    device_state: Mutex<Option<DeviceState>>,
    te_host_released: std::sync::atomic::AtomicBool,
    te2_host_released: std::sync::atomic::AtomicBool,
    tr_host_released: std::sync::atomic::AtomicBool,
    total_tensors: usize,
    files_used: Vec<String>,
}

impl FluxPipeline {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        Self::load_with_offload(dir, quant, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_components(
        source_label: String,
        model_id: String,
        weight_quant: WeightQuant,
        offload_text_encoder: bool,
        tokenizer: DiffusersTokenizer,
        tokenizer_2: DiffusersTokenizer,
        text_encoder: ClipTextEncoder,
        text_encoder_2: T5Encoder,
        transformer: FluxTransformer,
        vae: AutoencoderKl,
        scheduler_config: FlowMatchEulerConfig,
        files_used: Vec<String>,
    ) -> Self {
        let total_tensors = text_encoder.tensors_loaded
            + text_encoder_2.tensors_loaded
            + transformer.tensors_loaded
            + vae.tensors_loaded;
        Self {
            source_label,
            model_id,
            weight_quant,
            offload_text_encoder,
            keep_image_model: std::sync::atomic::AtomicBool::new(false),
            prompts: PromptCache::new(),
            tokenizer,
            tokenizer_2,
            text_encoder,
            text_encoder_2,
            transformer,
            vae,
            scheduler_config,
            device_state: Mutex::new(None),
            te_host_released: std::sync::atomic::AtomicBool::new(false),
            te2_host_released: std::sync::atomic::AtomicBool::new(false),
            tr_host_released: std::sync::atomic::AtomicBool::new(false),
            total_tensors,
            files_used,
        }
    }

    pub fn load_with_offload(
        dir: &Path,
        quant: WeightQuant,
        offload_text_encoder: bool,
    ) -> Result<Self, String> {
        let index = ModelIndex::load(dir)?;
        index.require_component("transformer", Some("FluxTransformer2DModel"))?;
        index.require_component("text_encoder", Some("CLIPTextModel"))?;
        index.require_component("text_encoder_2", Some("T5EncoderModel"))?;
        index.require_component("vae", Some("AutoencoderKL"))?;
        index.require_component("scheduler", Some("FlowMatchEulerDiscreteScheduler"))?;

        let tokenizer = DiffusersTokenizer::load_with_options(&dir.join("tokenizer"), false)?;
        let tokenizer_2 = DiffusersTokenizer::load_with_options(&dir.join("tokenizer_2"), false)?;
        let text_encoder = ClipTextEncoder::load(&dir.join("text_encoder"), quant)?;
        let text_encoder_2 = T5Encoder::load(&dir.join("text_encoder_2"), quant)?;
        let transformer = FluxTransformer::load(&dir.join("transformer"), quant)?;
        let vae = AutoencoderKl::load(&dir.join("vae"))?;
        let scheduler_config = FlowMatchEulerConfig::load(&dir.join("scheduler/scheduler_config.json"))?;
        let model_id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("flux")
            .to_owned();
        let src = dir.display().to_string();
        Ok(Self::from_components(
            src.clone(),
            model_id,
            quant,
            offload_text_encoder,
            tokenizer,
            tokenizer_2,
            text_encoder,
            text_encoder_2,
            transformer,
            vae,
            scheduler_config,
            vec![
                format!("{src}/transformer"),
                format!("{src}/text_encoder"),
                format!("{src}/text_encoder_2"),
                format!("{src}/vae"),
                format!("{src}/tokenizer"),
                format!("{src}/tokenizer_2"),
            ],
        ))
    }

    pub fn release_host_weights(&self) -> usize {
        let mut freed = 0usize;
        if !self.offload_text_encoder {
            freed += self.transformer.release_host_weights();
            self.tr_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
            freed += self.text_encoder.release_host_weights();
            self.te_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
            freed += self.text_encoder_2.release_host_weights();
            self.te2_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        freed
    }

    /// The transformer and the VAE stay on the device while the text encoder passes through layer by layer (only with `offload_text_encoder`).
    fn keeps_image_model(&self) -> bool {
        self.offload_text_encoder && self.keep_image_model.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Runs the full FLUX.1 pipeline returning `(width, height, pixels_nchw, seed, fallbacks, stage_ms)`.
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
        let lat_len = c_lat * h_lat * w_lat;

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
                if dev_guard.is_some() {
                    *dev_guard = None;
                }
            }
        }
        if let Some(st) = dev_guard.as_mut() {
            st.begin_request();
        }
        let mut session = dev_guard.as_mut().map(|st| BackendSession::new(st, &tracker));

        let run = (|| -> Result<(u32, u32, Vec<f32>, u64, StageTimings), String> {
            // 1. Tokenize (CLIP-L max 77, T5-XXL max_sequence_length).
            let t_tok = Instant::now();
            let clip_max = self.text_encoder.config.max_position_embeddings;
            let clip_tok = self.tokenizer.encode_prompt_checked(&req.prompt, clip_max, false, false)?;
            let t5_tok = self
                .tokenizer_2
                .encode_prompt_checked(&req.prompt, req.max_sequence_length, false, false)?;
            let tokenize_ms = t_tok.elapsed().as_millis() as u64;

            // 2. Text encoders (CLIP-L pooled + T5-XXL hidden states), unless the prompt was one of the last. When offloaded, release
            // transformer/vae first so request #2 never holds encoders + transformer together, or pass T5 through beside them.
            let t_te = Instant::now();
            let evict = self.offload_text_encoder && !self.keeps_image_model();
            if let Some(s) = session.as_mut().filter(|_| evict) {
                let _ = s.release_prefix("flux.");
                let _ = s.release_prefix("vae.");
                let _ = s.release_scratch_prefix("vae_");
            }
            let text_device = if session.is_some() { device_label } else { "cpu" };
            let text_key = [&clip_tok.input_ids[..], &t5_tok.input_ids[..]];
            let text = if let Some(known) = self.prompts.get(text_device, &text_key) {
                known
            } else {
                if let Some(s) = session.as_mut() {
                    s.set_pass_through(self.keeps_image_model());
                }
                let pooled = self
                    .text_encoder
                    .encode_pooled_with_session(&clip_tok.input_ids, session.as_mut())?;
                if let Some(s) = session.as_mut() {
                    let _ = s.release_scratch_prefix("clip_");
                    let _ = s.release_scratch_prefix("half_range.");
                    if self.offload_text_encoder {
                        let _ = s.release_prefix("text_encoder.");
                    } else if !s.shares_host_memory() && !tracker_needs_host_weights(&tracker) {
                        let _ = self.text_encoder.release_host_weights();
                        self.te_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let t5_embeds = self
                    .text_encoder_2
                    .encode_with_session(&t5_tok.input_ids, session.as_mut())?;
                if let Some(s) = session.as_mut() {
                    let _ = s.release_scratch_prefix("t5_");
                    let _ = s.release_scratch_prefix("half_range.");
                    if self.offload_text_encoder {
                        let _ = s.release_prefix("text_encoder_2.");
                    } else if !s.shares_host_memory() && !tracker_needs_host_weights(&tracker) {
                        let _ = self.text_encoder_2.release_host_weights();
                        self.te2_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let text = Arc::new((pooled, t5_embeds));
                // (a result that needed the CPU has to be reported again next time)
                if tracker.lock().is_ok_and(|t| t.cpu_fallbacks.is_empty()) {
                    self.prompts.put(text_device, &text_key, Arc::clone(&text), (text.0.len() + text.1.len()) * 4);
                }
                text
            };
            let (pooled, t5_embeds) = (&text.0, &text.1);
            let text_encoder_ms = t_te.elapsed().as_millis() as u64;

            // 3. Initial latents & pack into [H_lat/2 * W_lat/2, C_lat * 4]
            let seed = req.seed.unwrap_or_else(random_seed);
            let raw_latents = match &req.initial_latents {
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
            let mut packed = pack_latents(&raw_latents, c_lat, h_lat, w_lat)?;

            // 4. Scheduler & denoising loop
            let t_tr = Instant::now();
            let image_seq_len = h_p * w_p;
            let mu = if self.scheduler_config.use_dynamic_shifting {
                Some(calculate_shift(
                    image_seq_len,
                    self.scheduler_config.base_image_seq_len,
                    self.scheduler_config.max_image_seq_len,
                    self.scheduler_config.base_shift,
                    self.scheduler_config.max_shift,
                ))
            } else {
                None
            };
            let mut scheduler = FlowMatchEulerScheduler::new(self.scheduler_config.clone());
            let raw_sigmas = default_z_image_sigmas(req.steps as usize);
            scheduler.set_timesteps(&raw_sigmas, mu)?;
            let timesteps = scheduler.timesteps.clone();
            let mut cache = StepCache::new(req.step_cache, FLUX_SLOTS);
            let guidance = if self.transformer.config.guidance_embeds {
                Some(if req.cfg_scale > 0.0 {
                    req.cfg_scale
                } else {
                    DEFAULT_GUIDANCE_DEV
                })
            } else {
                None
            };
            let txt_len = t5_tok.input_ids.len();

            if let Some(s) = session.as_mut() {
                let prep = self
                    .transformer
                    .prepare_prompt_dev(t5_embeds, txt_len, pooled, guidance, s)?;
                let ids = build_flux_ids(txt_len, h_p, w_p);
                let (cos, sin) =
                    build_flux_rope(&ids, FLUX_ROPE_THETA, self.transformer.config.axes_dims_rope);
                let rope_key = format!("flux.rope.{h_p}x{w_p}.t{txt_len}");

                let loop_res = (|| -> Result<(), String> {
                    for (step_idx, &t) in timesteps.iter().enumerate() {
                        let pred = self.transformer.forward_step_dev(
                            &packed,
                            image_seq_len,
                            t / 1000.0,
                            &prep,
                            &rope_key,
                            &cos,
                            &sin,
                            cache.as_mut(),
                            s,
                        )?;
                        if step_idx == 0
                            && !self.offload_text_encoder
                            && !s.shares_host_memory()
                            && !tracker_needs_host_weights(&tracker)
                        {
                            let _ = self.transformer.release_host_weights();
                            self.tr_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        packed = scheduler.step(&pred, step_idx, &packed)?;
                    }
                    Ok(())
                })();
                s.free_buf(prep.txt_dev);
                s.free_buf(prep.base_cond_dev);
                loop_res?;
            } else {
                for (step_idx, &t) in timesteps.iter().enumerate() {
                    let pred = self.transformer.forward_single_cpu(
                        &packed,
                        h_p,
                        w_p,
                        t5_embeds,
                        txt_len,
                        pooled,
                        t / 1000.0,
                        guidance,
                        cache.as_mut(),
                    )?;
                    packed = scheduler.step(&pred, step_idx, &packed)?;
                }
            }
            let transformer_ms = t_tr.elapsed().as_millis() as u64;
            let steps_reused = cache.as_ref().map_or(0, StepCache::reused);

            // 5. Unpack & VAE decode (reusing AutoencoderKL)
            let t_vae = Instant::now();
            if let Some(s) = session.as_mut() {
                let _ = s.release_scratch_prefix("fl_");
                let _ = s.release_scratch_prefix("half_range.");
                if evict {
                    let _ = s.release_prefix("flux.");
                }
            }
            let latents = unpack_latents(&packed, c_lat, h_lat, w_lat)?;
            let (out_h, out_w, pixels) = self.vae.decode_scaled_with_session_tiled(
                &latents,
                h_lat,
                w_lat,
                req.vae_tile_size,
                session.as_mut(),
                &tracker,
            )?;
            if let Some(s) = session.as_mut() {
                let _ = s.release_scratch_prefix("vae_");
            }
            let vae_ms = t_vae.elapsed().as_millis() as u64;

            let stage_ms = StageTimings {
                tokenize_ms,
                text_encoder_ms,
                transformer_ms,
                vae_ms,
                total_ms: t_total.elapsed().as_millis() as u64,
                steps_reused,
            };
            Ok((out_w as u32, out_h as u32, pixels, seed, stage_ms))
        })();

        if let Err(ref err) = run {
            if self.offload_text_encoder {
                *dev_guard = None;
            } else if let Some(st) = dev_guard.as_mut() {
                let _ = st.release_prefix("lora.");
                let _ = st.release_all_scratch();
                st.reclaim_lost();
                st.end_request();
                if super::is_oom_error(err) {
                    let te_gone = self.te_host_released.load(std::sync::atomic::Ordering::Relaxed);
                    let te2_gone = self.te2_host_released.load(std::sync::atomic::Ordering::Relaxed);
                    let tr_gone = self.tr_host_released.load(std::sync::atomic::Ordering::Relaxed);
                    let _ = st.release_prefix("vae.");
                    if !te_gone {
                        let _ = st.release_prefix("text_encoder.");
                    }
                    if !te2_gone {
                        let _ = st.release_prefix("text_encoder_2.");
                    }
                    if !tr_gone {
                        let _ = st.release_prefix("flux.");
                    }
                    if !te_gone && !te2_gone && !tr_gone {
                        *dev_guard = None;
                    }
                }
            }
        } else if let Some(st) = dev_guard.as_mut() {
            let _ = st.release_prefix("lora.");
            let _ = st.release_all_scratch();
            st.end_request();
        }
        drop(dev_guard);
        let (out_w, out_h, pixels, seed, stage_ms) = run?;
        let fallbacks = tracker.into_inner().unwrap_or_default().into_fallbacks();
        Ok((out_w, out_h, pixels, seed, fallbacks, stage_ms))
    }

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

impl ImagePipeline for FluxPipeline {
    fn family(&self) -> &str {
        if self.transformer.config.guidance_embeds {
            "flux-dev"
        } else {
            "flux-schnell"
        }
    }

    fn source_label(&self) -> &str {
        &self.source_label
    }

    fn set_keep_image_model(&self, keep: bool) {
        self.keep_image_model.store(keep, std::sync::atomic::Ordering::Relaxed);
    }

    fn tensors_loaded(&self) -> usize {
        self.total_tensors
    }

    fn lora_family(&self) -> super::lora::LoraFamily {
        super::lora::LoraFamily::Flux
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
            weight_quant: super::ops::weight_format(&self.transformer.linears(), self.weight_quant),
            device_used: device_label.to_owned(),
            cpu_fallbacks,
            text_encoder_offloaded: self.offload_text_encoder,
            elapsed_ms: stage_ms.total_ms,
            steps_reused: stage_ms.steps_reused,
            stage_ms,
            tensors_loaded: self.total_tensors,
            files_used: self.files_used.clone(),
            lora_applied: 0,
            lora_skipped: Vec::new(),
        })
    }
}
