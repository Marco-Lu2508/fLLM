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

use crate::backend::{Backend, DeviceBuffer};

use super::loader::{read_json, ModelIndex, TensorStore};
use super::ops::{
    apply_complex_rope, layer_norm_no_affine, multihead_attention, rms_norm, silu, BackendSession,
    BlockNorm, DeviceState, DeviceTracker, Linear,
};
use super::scheduler::{calculate_shift, default_z_image_sigmas, FlowMatchEulerConfig, FlowMatchEulerScheduler};
use super::step_cache::{StepCache, Z_IMAGE_SLOTS};
use super::text_encoder::Qwen3TextEncoder;
use super::prompt_cache::PromptCache;
use super::tokenizer::{DiffusersTokenizer, EncodedPrompt};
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

    fn release_host_weights(&self) -> usize {
        self.mlp0.weight.release_host() + self.mlp2.weight.release_host()
    }

    fn sinusoidal_embedding(&self, t: f32) -> Vec<f32> {
        let half = self.freq_dim / 2;
        let ln_max = 10000.0f32.ln();
        let mut emb = vec![0.0f32; self.freq_dim];
        for i in 0..half {
            let freq = (-ln_max * (i as f32) / (half as f32)).exp();
            let arg = t * freq;
            emb[i] = arg.cos();
            emb[half + i] = arg.sin();
        }
        emb
    }

    fn forward_cpu(&self, t: f32) -> Result<Vec<f32>, String> {
        let emb = self.sinusoidal_embedding(t);
        let mut h = self.mlp0.forward(&emb, 1)?;
        for v in &mut h {
            *v = silu(*v);
        }
        self.mlp2.forward(&h, 1)
    }

    /// Computes timestep conditioning entirely on device (1 tiny upload of `freq_dim` floats).
    fn forward_dev(&self, t: f32, s: &mut BackendSession<'_>) -> Result<DeviceBuffer, String> {
        let emb = self.sinusoidal_embedding(t);
        let emb_dev = s.upload_new(&emb)?;
        let mid_dim = self.mlp0.weight.rows();
        let out_dim = self.mlp2.weight.rows();
        let mut h_dev = s.scratch_buf("tr_t_h", mid_dim)?;
        let mut act_dev = s.scratch_buf("tr_t_act", mid_dim)?;
        let mut out_dev = s.alloc_buf(out_dim)?;
        let res = (|| -> Result<(), String> {
            self.mlp0
                .forward_dev("transformer.t_embedder.mlp.0", &emb_dev, 1, &mut h_dev, s)?;
            s.silu_dev(&h_dev, mid_dim, &mut act_dev)?;
            self.mlp2
                .forward_dev("transformer.t_embedder.mlp.2", &act_dev, 1, &mut out_dev, s)
        })();
        s.free_buf(emb_dev);
        s.return_scratch("tr_t_h", h_dev);
        s.return_scratch("tr_t_act", act_dev);
        if let Err(e) = res {
            s.free_buf(out_dev);
            return Err(e);
        }
        Ok(out_dev)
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

    fn release_host_weights(&self) -> usize {
        let mut freed = self.to_q.weight.release_host()
            + self.to_k.weight.release_host()
            + self.to_v.weight.release_host()
            + self.to_out.weight.release_host()
            + self.w1.weight.release_host()
            + self.w2.weight.release_host()
            + self.w3.weight.release_host();
        if let Some(a) = &self.adaln {
            freed += a.weight.release_host();
        }
        freed
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_cpu(
        &self,
        x: &mut [f32],
        seq_len: usize,
        cfg: &ZImageTransformerConfig,
        cos: &[f32],
        sin: &[f32],
        adaln_input: Option<&[f32]>,
    ) -> Result<(), String> {
        let d = cfg.dim;
        let head_dim = d / cfg.n_heads;

        let mod_vals = match (&self.adaln, adaln_input) {
            (Some(lin), Some(c)) => Some(lin.forward(c, 1)?),
            _ => None,
        };

        // Attention block
        let mut h = rms_norm(x, seq_len, d, Some(&self.attention_norm1), cfg.norm_eps);
        if let Some(m) = &mod_vals {
            let scale_msa = &m[0..d];
            for s in 0..seq_len {
                for i in 0..d {
                    h[s * d + i] *= 1.0 + scale_msa[i];
                }
            }
        }
        let mut q = self.to_q.forward(&h, seq_len)?;
        let mut k = self.to_k.forward(&h, seq_len)?;
        let v = self.to_v.forward(&h, seq_len)?;
        if let Some(nq) = &self.norm_q {
            q = rms_norm(&q, seq_len * cfg.n_heads, head_dim, Some(nq), 1e-5);
        }
        if let Some(nk) = &self.norm_k {
            k = rms_norm(&k, seq_len * cfg.n_heads, head_dim, Some(nk), 1e-5);
        }
        apply_complex_rope(&mut q, seq_len, cfg.n_heads, head_dim, cos, sin);
        apply_complex_rope(&mut k, seq_len, cfg.n_heads, head_dim, cos, sin);
        let attn = multihead_attention(&q, &k, &v, seq_len, cfg.n_heads, cfg.n_heads, head_dim, None, false);
        let attn_out = self.to_out.forward(&attn, seq_len)?;
        let attn_normed = rms_norm(&attn_out, seq_len, d, Some(&self.attention_norm2), cfg.norm_eps);
        if let Some(m) = &mod_vals {
            let gate_msa = &m[d..2 * d];
            for s in 0..seq_len {
                for i in 0..d {
                    x[s * d + i] += gate_msa[i].tanh() * attn_normed[s * d + i];
                }
            }
        } else {
            for (dst, a) in x.iter_mut().zip(attn_normed.iter()) {
                *dst += *a;
            }
        }

        // FFN block
        let mut f = rms_norm(x, seq_len, d, Some(&self.ffn_norm1), cfg.norm_eps);
        if let Some(m) = &mod_vals {
            let scale_mlp = &m[2 * d..3 * d];
            for s in 0..seq_len {
                for i in 0..d {
                    f[s * d + i] *= 1.0 + scale_mlp[i];
                }
            }
        }
        let mut g1 = self.w1.forward(&f, seq_len)?;
        let g3 = self.w3.forward(&f, seq_len)?;
        crate::cpu_elementwise::swiglu(&mut g1, &g3);
        let ffn_out = self.w2.forward(&g1, seq_len)?;
        let ffn_normed = rms_norm(&ffn_out, seq_len, d, Some(&self.ffn_norm2), cfg.norm_eps);
        if let Some(m) = &mod_vals {
            let gate_mlp = &m[3 * d..4 * d];
            for s in 0..seq_len {
                for i in 0..d {
                    x[s * d + i] += gate_mlp[i].tanh() * ffn_normed[s * d + i];
                }
            }
        } else {
            for (dst, a) in x.iter_mut().zip(ffn_normed.iter()) {
                *dst += *a;
            }
        }
        Ok(())
    }

    /// Runs the transformer block entirely on device with zero activation host↔device copies.
    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &self,
        x: &mut DeviceBuffer,
        seq_len: usize,
        cfg: &ZImageTransformerConfig,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        adaln_input: Option<&DeviceBuffer>,
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let d = cfg.dim;
        let head_dim = d / cfg.n_heads;
        let hidden_dim = self.w1.weight.rows();
        let seq_d = seq_len * d;
        let seq_h = seq_len * hidden_dim;
        let p = &self.key_prefix;

        let mut mod_buf = if self.adaln.is_some() && adaln_input.is_some() {
            Some(s.scratch_buf("tr_mod", 4 * d)?)
        } else {
            None
        };
        let mut norm_buf = s.scratch_buf("tr_norm", seq_d)?;
        let mut h_buf = s.scratch_buf("tr_h", seq_d)?;
        let mut q_buf = s.scratch_buf("tr_q", seq_d)?;
        let mut k_buf = s.scratch_buf("tr_k", seq_d)?;
        let mut v_buf = s.scratch_buf("tr_v", seq_d)?;
        let mut attn_buf = s.scratch_buf("tr_attn", seq_d)?;
        let mut out_buf = s.scratch_buf("tr_out", seq_d)?;
        let mut g1_buf = s.scratch_buf("tr_g1", seq_h)?;
        let mut g3_buf = s.scratch_buf("tr_g3", seq_h)?;
        let mut gated_buf = s.scratch_buf("tr_gated", seq_h)?;

        let run = (|| -> Result<(), String> {
            let modulation = match (&self.adaln, adaln_input, mod_buf.as_mut()) {
                (Some(lin), Some(c), Some(mb)) => {
                    lin.forward_dev(&format!("{p}.adaln"), c, 1, mb, s)?;
                    Some(&*mb)
                }
                _ => None,
            };

            // Attention block
            let key = format!("{p}.attention_norm1");
            let attn_in = if let Some(mb) = modulation {
                let norm = BlockNorm::Rms { key: &key, weight: &self.attention_norm1 };
                s.norm_modulate_dev(norm, x, mb, 0, None, seq_len, d, cfg.norm_eps, &mut norm_buf, &mut h_buf)?;
                &h_buf
            } else {
                s.rms_norm_dev(&key, &self.attention_norm1, x, seq_len, d, cfg.norm_eps, &mut norm_buf)?;
                &norm_buf
            };
            let (q_key, k_key, v_key) = (format!("{p}.to_q"), format!("{p}.to_k"), format!("{p}.to_v"));
            s.linear_group_dev(
                attn_in,
                seq_len,
                &mut [
                    (q_key.as_str(), &self.to_q, &mut q_buf),
                    (k_key.as_str(), &self.to_k, &mut k_buf),
                    (v_key.as_str(), &self.to_v, &mut v_buf),
                ],
            )?;

            let mut rotated = false;
            if let (Some(nq), Some(nk)) = (&self.norm_q, &self.norm_k) {
                let (nq_key, nk_key) = (format!("{p}.norm_q"), format!("{p}.norm_k"));
                let mut qn = s.scratch_buf("tr_qn", seq_d)?;
                let mut kn = match s.scratch_buf("tr_kn", seq_d) {
                    Ok(b) => b,
                    Err(e) => {
                        s.return_scratch("tr_qn", qn);
                        return Err(e);
                    }
                };
                let norms = [(nq_key.as_str(), nq.as_slice()), (nk_key.as_str(), nk.as_slice())];
                let done = s.norm_rope_dev(
                    norms, &q_buf, &k_buf, (rope_key, cos, sin), 0, seq_len, cfg.n_heads, head_dim, 1e-5, &mut qn, &mut kn,
                );
                if done == Ok(true) {
                    std::mem::swap(&mut q_buf, &mut qn);
                    std::mem::swap(&mut k_buf, &mut kn);
                }
                s.return_scratch("tr_qn", qn);
                s.return_scratch("tr_kn", kn);
                rotated = done?;
            }
            if !rotated {
                if let Some(nq) = &self.norm_q {
                    let mut qn = s.scratch_buf("tr_qn", seq_d)?;
                    let nr = s.rms_norm_dev(
                        &format!("{p}.norm_q"),
                        nq,
                        &q_buf,
                        seq_len * cfg.n_heads,
                        head_dim,
                        1e-5,
                        &mut qn,
                    );
                    if let Err(e) = nr {
                        s.return_scratch("tr_qn", qn);
                        return Err(e);
                    }
                    std::mem::swap(&mut q_buf, &mut qn);
                    s.return_scratch("tr_qn", qn);
                }
                if let Some(nk) = &self.norm_k {
                    let mut kn = s.scratch_buf("tr_kn", seq_d)?;
                    let nr = s.rms_norm_dev(
                        &format!("{p}.norm_k"),
                        nk,
                        &k_buf,
                        seq_len * cfg.n_heads,
                        head_dim,
                        1e-5,
                        &mut kn,
                    );
                    if let Err(e) = nr {
                        s.return_scratch("tr_kn", kn);
                        return Err(e);
                    }
                    std::mem::swap(&mut k_buf, &mut kn);
                    s.return_scratch("tr_kn", kn);
                }
                s.rope_qk_dev(
                    rope_key,
                    cos,
                    sin,
                    &mut q_buf,
                    &mut k_buf,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_heads,
                    head_dim,
                    false,
                )?;
            }
            s.attn_bidirectional_dev(
                &q_buf,
                &k_buf,
                &v_buf,
                seq_len,
                cfg.n_heads,
                cfg.n_heads,
                head_dim,
                &mut attn_buf,
            )?;
            self.to_out
                .forward_dev(&format!("{p}.to_out"), &attn_buf, seq_len, &mut out_buf, s)?;
            let key = format!("{p}.attention_norm2");
            if let Some(mb) = modulation {
                let norm = BlockNorm::Rms { key: &key, weight: &self.attention_norm2 };
                s.norm_tanh_gate_dev(norm, x, &out_buf, mb, d, seq_len, d, cfg.norm_eps, &mut norm_buf)?;
            } else {
                s.rms_norm_dev(&key, &self.attention_norm2, &out_buf, seq_len, d, cfg.norm_eps, &mut norm_buf)?;
                s.residual_add_dev(x, &norm_buf, seq_d, 1.0)?;
            }

            // FFN block
            let key = format!("{p}.ffn_norm1");
            let ffn_in = if let Some(mb) = modulation {
                let norm = BlockNorm::Rms { key: &key, weight: &self.ffn_norm1 };
                s.norm_modulate_dev(norm, x, mb, 2 * d, None, seq_len, d, cfg.norm_eps, &mut norm_buf, &mut h_buf)?;
                &h_buf
            } else {
                s.rms_norm_dev(&key, &self.ffn_norm1, x, seq_len, d, cfg.norm_eps, &mut norm_buf)?;
                &norm_buf
            };
            let (w1k, w3k) = (format!("{p}.w1"), format!("{p}.w3"));
            s.linear_group_dev(
                ffn_in,
                seq_len,
                &mut [
                    (w1k.as_str(), &self.w1, &mut g1_buf),
                    (w3k.as_str(), &self.w3, &mut g3_buf),
                ],
            )?;
            s.swiglu_dev(&g1_buf, &g3_buf, seq_h, &mut gated_buf)?;
            self.w2
                .forward_dev(&format!("{p}.w2"), &gated_buf, seq_len, &mut out_buf, s)?;
            let key = format!("{p}.ffn_norm2");
            if let Some(mb) = modulation {
                let norm = BlockNorm::Rms { key: &key, weight: &self.ffn_norm2 };
                s.norm_tanh_gate_dev(norm, x, &out_buf, mb, 3 * d, seq_len, d, cfg.norm_eps, &mut norm_buf)?;
            } else {
                s.rms_norm_dev(&key, &self.ffn_norm2, &out_buf, seq_len, d, cfg.norm_eps, &mut norm_buf)?;
                s.residual_add_dev(x, &norm_buf, seq_d, 1.0)?;
            }
            Ok(())
        })();

        if let Some(mb) = mod_buf {
            s.return_scratch("tr_mod", mb);
        }
        s.return_scratch("tr_norm", norm_buf);
        s.return_scratch("tr_h", h_buf);
        s.return_scratch("tr_q", q_buf);
        s.return_scratch("tr_k", k_buf);
        s.return_scratch("tr_v", v_buf);
        s.return_scratch("tr_attn", attn_buf);
        s.return_scratch("tr_out", out_buf);
        s.return_scratch("tr_g1", g1_buf);
        s.return_scratch("tr_g3", g3_buf);
        s.return_scratch("tr_gated", gated_buf);
        run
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

    fn release_host_weights(&self) -> usize {
        self.adaln_lin.weight.release_host() + self.linear.weight.release_host()
    }

    fn forward_cpu(&self, x: &[f32], seq_len: usize, dim: usize, c: &[f32]) -> Result<Vec<f32>, String> {
        let sc: Vec<f32> = c.iter().map(|&v| silu(v)).collect();
        let scale = self.adaln_lin.forward(&sc, 1)?;
        let mut h = layer_norm_no_affine(x, seq_len, dim, 1e-6);
        for s in 0..seq_len {
            for i in 0..dim {
                h[s * dim + i] *= 1.0 + scale[i];
            }
        }
        self.linear.forward(&h, seq_len)
    }

    fn forward_dev(
        &self,
        x: &DeviceBuffer,
        seq_len: usize,
        dim: usize,
        c: &DeviceBuffer,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let c_dim = c.size / 4;
        let out_dim = self.linear.weight.rows();
        let mut sc_buf = s.scratch_buf("tr_fl_sc", c_dim)?;
        let mut scale_buf = s.scratch_buf("tr_fl_scale", dim)?;
        let mut ln_buf = s.scratch_buf("tr_fl_ln", seq_len * dim)?;
        let mut mod_buf = s.scratch_buf("tr_fl_mod", seq_len * dim)?;
        let mut out_buf = s.alloc_buf(seq_len * out_dim)?;
        let res = (|| -> Result<(), String> {
            s.silu_dev(c, c_dim, &mut sc_buf)?;
            self.adaln_lin
                .forward_dev("transformer.final_layer.adaln", &sc_buf, 1, &mut scale_buf, s)?;
            let norm = BlockNorm::Layer { ones_key: "transformer.final_layer.ln_ones" };
            s.norm_modulate_dev(norm, x, &scale_buf, 0, None, seq_len, dim, 1e-6, &mut ln_buf, &mut mod_buf)?;
            self.linear
                .forward_dev("transformer.final_layer.linear", &mod_buf, seq_len, &mut out_buf, s)
        })();
        s.return_scratch("tr_fl_sc", sc_buf);
        s.return_scratch("tr_fl_scale", scale_buf);
        s.return_scratch("tr_fl_ln", ln_buf);
        s.return_scratch("tr_fl_mod", mod_buf);
        if let Err(e) = res {
            s.free_buf(out_buf);
            return Err(e);
        }
        Ok(out_buf)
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

fn infer_z_image_config(
    store: &super::formats::UnifiedTensorStore,
    format: super::formats::TensorFormat,
) -> Result<ZImageTransformerConfig, String> {
    let x_shape = if format == super::formats::TensorFormat::ZImageComfy {
        store.shape_of("x_embedder.weight")
    } else {
        store
            .tensor_shapes()
            .into_iter()
            .find(|(k, _)| k.starts_with("all_x_embedder.") && k.ends_with(".weight"))
            .map(|(_, s)| s)
    }
    .ok_or("transformer: cannot infer Z-Image config (missing x_embedder / all_x_embedder weight)")?;
    if x_shape.len() != 2 {
        return Err(format!("transformer: x_embedder weight must be 2D, got {x_shape:?}"));
    }
    let dim = x_shape[0];
    let patch_dim = x_shape[1];
    let patch_size = 2usize;
    let f_patch_size = 1usize;
    let denom = f_patch_size * patch_size * patch_size;
    if !patch_dim.is_multiple_of(denom) || patch_dim == 0 {
        return Err(format!(
            "transformer: x_embedder in_features={patch_dim} is not divisible by patch area {denom}"
        ));
    }
    let in_channels = patch_dim / denom;
    let cap_shape = store
        .shape_of("cap_embedder.1.weight")
        .ok_or("transformer: missing cap_embedder.1.weight")?;
    let cap_feat_dim = cap_shape.get(1).copied().ok_or("cap_embedder.1.weight must be 2D")?;
    let qn_shape = store
        .shape_of("noise_refiner.0.attention.q_norm.weight")
        .or_else(|| store.shape_of("noise_refiner.0.attention.norm_q.weight"));
    let (qk_norm, head_dim) = match qn_shape {
        Some(s) if s.len() == 1 && s[0] > 0 => (true, s[0]),
        _ => (false, if dim.is_multiple_of(128) { 128 } else { dim / 4 }),
    };
    if head_dim == 0 || !dim.is_multiple_of(head_dim) {
        return Err(format!("transformer: dim={dim} not divisible by head_dim={head_dim}"));
    }
    let n_heads = dim / head_dim;
    let n_layers = store.count_indexed_blocks("layers", "attention_norm1.weight");
    let n_refiner_layers = store.count_indexed_blocks("noise_refiner", "attention_norm1.weight");
    if n_layers == 0 {
        return Err("transformer: found 0 layers.* blocks in Z-Image file".into());
    }
    let axes_dims = super::formats::infer_z_image_axes_dims(head_dim)?;
    let axes_lens = if head_dim == 128 {
        [1536, 512, 512]
    } else {
        [128, 32, 32]
    };
    Ok(ZImageTransformerConfig {
        patch_size,
        f_patch_size,
        in_channels,
        dim,
        n_layers,
        n_refiner_layers,
        n_heads,
        n_kv_heads: n_heads,
        norm_eps: 1e-5,
        qk_norm,
        cap_feat_dim,
        rope_theta: 256.0,
        t_scale: 1000.0,
        axes_dims,
        axes_lens,
    })
}

fn take_z_image_block_unified(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    cfg: &ZImageTransformerConfig,
    modulation: bool,
    quant: WeightQuant,
    preserve_native: bool,
) -> Result<ZImageBlock, String> {
    let d = cfg.dim;
    let head_dim = d / cfg.n_heads;
    let hidden_dim = (d as f64 / 3.0 * 8.0) as usize;
    let (to_q, to_k, to_v) = if store.contains(&format!("{prefix}.attention.qkv.weight")) {
        let qn = format!("{prefix}.attention.to_q.weight");
        let kn = format!("{prefix}.attention.to_k.weight");
        let vn = format!("{prefix}.attention.to_v.weight");
        store.take_fused_qkv(
            &format!("{prefix}.attention.qkv"),
            d,
            false,
            quant,
            preserve_native,
            (&qn, &kn, &vn),
        )?
    } else {
        (
            store.take_linear(&format!("{prefix}.attention.to_q"), d, d, false, quant, preserve_native)?,
            store.take_linear(&format!("{prefix}.attention.to_k"), d, d, false, quant, preserve_native)?,
            store.take_linear(&format!("{prefix}.attention.to_v"), d, d, false, quant, preserve_native)?,
        )
    };
    let to_out = if store.contains(&format!("{prefix}.attention.out.weight")) {
        store.take_linear_named(
            &format!("{prefix}.attention.out"),
            &format!("{prefix}.attention.to_out.0.weight"),
            d,
            d,
            false,
            quant,
            preserve_native,
        )?
    } else {
        store.take_linear(&format!("{prefix}.attention.to_out.0"), d, d, false, quant, preserve_native)?
    };
    let (norm_q, norm_k) = if cfg.qk_norm {
        let qk = if store.contains(&format!("{prefix}.attention.q_norm.weight")) {
            (
                store.take_vec(&format!("{prefix}.attention.q_norm.weight"), head_dim)?,
                store.take_vec(&format!("{prefix}.attention.k_norm.weight"), head_dim)?,
            )
        } else {
            (
                store.take_vec(&format!("{prefix}.attention.norm_q.weight"), head_dim)?,
                store.take_vec(&format!("{prefix}.attention.norm_k.weight"), head_dim)?,
            )
        };
        (Some(qk.0), Some(qk.1))
    } else {
        (None, None)
    };
    let w1 = store.take_linear(&format!("{prefix}.feed_forward.w1"), hidden_dim, d, false, quant, preserve_native)?;
    let w2 = store.take_linear(&format!("{prefix}.feed_forward.w2"), d, hidden_dim, false, quant, preserve_native)?;
    let w3 = store.take_linear(&format!("{prefix}.feed_forward.w3"), hidden_dim, d, false, quant, preserve_native)?;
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
            preserve_native,
        )?)
    } else {
        None
    };
    Ok(ZImageBlock {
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

    /// Loads a Z-Image transformer from a single `.safetensors` (BF16/F16/F32/FP8/scaled FP8) or
    /// `.gguf` file (ComfyUI / `jayn7` `lumina2` keys or diffusers keys, with or without
    /// `model.diffusion_model.`). GGUF quantized tensors stay in their exact native format.
    pub fn load_single_file(
        path: &Path,
        quant: WeightQuant,
        cfg_override: Option<&ZImageTransformerConfig>,
    ) -> Result<Self, String> {
        let mut store = super::formats::UnifiedTensorStore::open_file(path, "transformer")?;
        let preserve_native = true;
        let shapes = store.tensor_shapes();
        let (family, format) = super::formats::detect_family(&shapes)?;
        if family != super::formats::ImageFamily::ZImage {
            return Err(format!(
                "expected Z-Image transformer in '{}', detected '{}'",
                path.display(),
                family.as_str()
            ));
        }

        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_z_image_config(&store, format)?,
        };
        let key = format!("{}-{}", cfg.patch_size, cfg.f_patch_size);
        let patch_dim = cfg.f_patch_size * cfg.patch_size * cfg.patch_size * cfg.in_channels;
        let is_comfy = format == super::formats::TensorFormat::ZImageComfy;

        let x_embedder = if is_comfy && store.contains("x_embedder.weight") {
            store.take_linear_named(
                "x_embedder",
                &format!("all_x_embedder.{key}.weight"),
                cfg.dim,
                patch_dim,
                true,
                quant,
                preserve_native,
            )?
        } else {
            store.take_linear(
                &format!("all_x_embedder.{key}"),
                cfg.dim,
                patch_dim,
                true,
                quant,
                preserve_native,
            )?
        };
        let final_prefix = if is_comfy && store.contains("final_layer.linear.weight") {
            "final_layer".to_owned()
        } else {
            format!("all_final_layer.{key}")
        };
        let final_layer = FinalLayer {
            adaln_lin: store.take_linear_named(
                &format!("{final_prefix}.adaLN_modulation.1"),
                &format!("all_final_layer.{key}.adaLN_modulation.1.weight"),
                cfg.dim,
                cfg.dim.min(ADALN_EMBED_DIM),
                true,
                quant,
                preserve_native,
            )?,
            linear: store.take_linear_named(
                &format!("{final_prefix}.linear"),
                &format!("all_final_layer.{key}.linear.weight"),
                patch_dim,
                cfg.dim,
                true,
                quant,
                preserve_native,
            )?,
        };

        let out_size = cfg.dim.min(ADALN_EMBED_DIM);
        let mlp0_shape = store
            .shape_of("t_embedder.mlp.0.weight")
            .ok_or("transformer: missing required tensor 't_embedder.mlp.0.weight'")?;
        if mlp0_shape.len() != 2 {
            return Err(format!("t_embedder.mlp.0.weight must be 2D, got {mlp0_shape:?}"));
        }
        let (mid_size, freq_dim) = (mlp0_shape[0], mlp0_shape[1]);
        let t_embedder = TimestepEmbedder {
            freq_dim,
            mlp0: store.take_linear("t_embedder.mlp.0", mid_size, freq_dim, true, quant, preserve_native)?,
            mlp2: store.take_linear("t_embedder.mlp.2", out_size, mid_size, true, quant, preserve_native)?,
        };
        let cap_norm = store.take_vec("cap_embedder.0.weight", cfg.cap_feat_dim)?;
        let cap_proj = store.take_linear("cap_embedder.1", cfg.dim, cfg.cap_feat_dim, true, quant, preserve_native)?;
        let (_, x_pad_token) = store.take_f32("x_pad_token", Some(&[1, cfg.dim]))?;
        let (_, cap_pad_token) = store.take_f32("cap_pad_token", Some(&[1, cfg.dim]))?;

        let mut noise_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            noise_refiner.push(take_z_image_block_unified(
                &mut store,
                &format!("noise_refiner.{i}"),
                &cfg,
                true,
                quant,
                preserve_native,
            )?);
        }
        let mut context_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            context_refiner.push(take_z_image_block_unified(
                &mut store,
                &format!("context_refiner.{i}"),
                &cfg,
                false,
                quant,
                preserve_native,
            )?);
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(take_z_image_block_unified(
                &mut store,
                &format!("layers.{i}"),
                &cfg,
                true,
                quant,
                preserve_native,
            )?);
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

    /// Drops host copies of all linear weight matrices in the transformer (returns bytes freed).
    /// Only call after the weights are resident on a non-host-sharing device.
    pub fn release_host_weights(&self) -> usize {
        let mut freed = self.x_embedder.weight.release_host()
            + self.final_layer.release_host_weights()
            + self.t_embedder.release_host_weights()
            + self.cap_proj.weight.release_host();
        for b in &self.noise_refiner {
            freed += b.release_host_weights();
        }
        for b in &self.context_refiner {
            freed += b.release_host_weights();
        }
        for b in &self.layers {
            freed += b.release_host_weights();
        }
        freed
    }

    pub fn is_host_released(&self) -> bool {
        self.x_embedder.weight.is_host_released()
            && self.cap_proj.weight.is_host_released()
            && self.final_layer.linear.weight.is_host_released()
            && self.layers.iter().all(|b| b.to_q.weight.is_host_released())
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
        push(&self.cap_proj);
        push(&self.t_embedder.mlp0);
        push(&self.t_embedder.mlp2);
        push(&self.final_layer.adaln_lin);
        push(&self.final_layer.linear);
        for b in self
            .noise_refiner
            .iter()
            .chain(self.context_refiner.iter())
            .chain(self.layers.iter())
        {
            push(&b.to_q);
            push(&b.to_k);
            push(&b.to_v);
            push(&b.to_out);
            push(&b.w1);
            push(&b.w2);
            push(&b.w3);
            if let Some(a) = &b.adaln {
                push(a);
            }
        }
        out
    }

    fn patchify_padded(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        ori_x_len: usize,
        x_len: usize,
        patch_dim: usize,
    ) -> Vec<f32> {
        let c = self.config.in_channels;
        let p = self.config.patch_size;
        let h_t = h_lat / p;
        let w_t = w_lat / p;
        let mut x_padded = vec![0.0f32; x_len * patch_dim];
        for hy in 0..h_t {
            for wx in 0..w_t {
                let tok = hy * w_t + wx;
                let mut col = 0usize;
                for ph in 0..p {
                    for pw in 0..p {
                        let y = hy * p + ph;
                        let x = wx * p + pw;
                        for ch in 0..c {
                            x_padded[tok * patch_dim + col] =
                                latent[ch * h_lat * w_lat + y * w_lat + x];
                            col += 1;
                        }
                    }
                }
            }
        }
        let last_off = (ori_x_len - 1) * patch_dim;
        for i in ori_x_len..x_len {
            let dst_off = i * patch_dim;
            x_padded.copy_within(last_off..last_off + patch_dim, dst_off);
        }
        x_padded
    }

    fn unpatchify(
        &self,
        projected: &[f32],
        h_lat: usize,
        w_lat: usize,
        patch_dim: usize,
    ) -> Vec<f32> {
        let c = self.config.in_channels;
        let p = self.config.patch_size;
        let h_t = h_lat / p;
        let w_t = w_lat / p;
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
                            out[ch * h_lat * w_lat + y * w_lat + x] =
                                projected[tok * patch_dim + col];
                            col += 1;
                        }
                    }
                }
            }
        }
        out
    }

    fn build_step_layout(
        &self,
        h_lat: usize,
        w_lat: usize,
        cap_len: usize,
        cap_pos_ids: &[[usize; 3]],
    ) -> Result<StepLayout, String> {
        let cfg = &self.config;
        let p = cfg.patch_size;
        let pf = cfg.f_patch_size;
        let h_t = h_lat / p;
        let w_t = w_lat / p;
        let f_t = 1 / pf;
        let patch_dim = pf * p * p * cfg.in_channels;
        let ori_x_len = f_t * h_t * w_t;
        let x_pad = (SEQ_MULTI_OF - (ori_x_len % SEQ_MULTI_OF)) % SEQ_MULTI_OF;
        let x_len = ori_x_len + x_pad;
        let mut x_pos_ids = Vec::with_capacity(x_len);
        for hy in 0..h_t {
            for wx in 0..w_t {
                x_pos_ids.push([cap_len + 1, hy, wx]);
            }
        }
        for _ in ori_x_len..x_len {
            x_pos_ids.push([0, 0, 0]);
        }
        let (x_cos, x_sin) = self.rope.gather(&x_pos_ids)?;
        let mut u_pos = Vec::with_capacity(x_len + cap_len);
        u_pos.extend_from_slice(&x_pos_ids);
        u_pos.extend_from_slice(cap_pos_ids);
        let (u_cos, u_sin) = self.rope.gather(&u_pos)?;
        Ok(StepLayout {
            h_lat,
            w_lat,
            ori_x_len,
            x_len,
            cap_len,
            patch_dim,
            x_rope_key: format!("transformer.rope.x.{h_lat}x{w_lat}.c{cap_len}"),
            x_cos,
            x_sin,
            u_rope_key: format!("transformer.rope.u.{h_lat}x{w_lat}.c{cap_len}"),
            u_cos,
            u_sin,
        })
    }

    fn build_cap_padded(
        &self,
        cap_feats: &[f32],
        cap_tokens: usize,
    ) -> Result<PaddedCap, String> {
        let cfg = &self.config;
        if cap_feats.len() != cap_tokens * cfg.cap_feat_dim || cap_tokens == 0 {
            return Err(format!(
                "cap_feats length {} invalid for cap_tokens={cap_tokens}, cap_feat_dim={}",
                cap_feats.len(),
                cfg.cap_feat_dim
            ));
        }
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
        Ok((cap_len, cap_pos_ids, cap_padded))
    }

    /// Uploads and refines caption features ONCE per prompt, keeping `cap_dev` resident on device.
    /// Does exactly 1 upload and 0 downloads.
    fn prepare_caption_dev(
        &self,
        cap_feats: &[f32],
        cap_tokens: usize,
        s: &mut BackendSession<'_>,
    ) -> Result<PreparedCaptionDev, String> {
        let cfg = &self.config;
        let (cap_len, cap_pos_ids, cap_padded) = self.build_cap_padded(cap_feats, cap_tokens)?;
        let cap_in = s.upload_new(&cap_padded)?;
        let mut cap_normed = s.scratch_buf("tr_cap_norm", cap_len * cfg.cap_feat_dim)?;
        let mut cap_dev = s.alloc_buf(cap_len * cfg.dim)?;
        let res = (|| -> Result<(), String> {
            s.rms_norm_dev(
                "transformer.cap_norm",
                &self.cap_norm,
                &cap_in,
                cap_len,
                cfg.cap_feat_dim,
                cfg.norm_eps,
                &mut cap_normed,
            )?;
            self.cap_proj
                .forward_dev("transformer.cap_proj", &cap_normed, cap_len, &mut cap_dev, s)?;
            s.fill_rows_from_cached(
                &mut cap_dev,
                cap_tokens,
                cap_len,
                cfg.dim,
                "transformer.cap_pad_token",
                &self.cap_pad_token,
            )?;
            let (cap_cos, cap_sin) = self.rope.gather(&cap_pos_ids)?;
            let cap_rope_key = format!("transformer.rope.cap.{cap_len}");
            for layer in &self.context_refiner {
                layer.forward_dev(&mut cap_dev, cap_len, cfg, &cap_rope_key, &cap_cos, &cap_sin, None, s)?;
            }
            Ok(())
        })();
        s.free_buf(cap_in);
        s.return_scratch("tr_cap_norm", cap_normed);
        if let Err(e) = res {
            s.free_buf(cap_dev);
            return Err(e);
        }
        Ok(PreparedCaptionDev {
            cap_dev,
            cap_len,
            cap_pos_ids,
        })
    }

    /// Runs one denoising branch on device against an already-refined `cap_dev` and `adaln_input`.
    /// Does exactly 1 upload (`x_padded`) and 1 download (`ori_x_len * patch_dim`),
    /// independent of `n_layers` and `n_refiner_layers`.
    fn forward_step_dev(
        &self,
        latent: &[f32],
        layout: &StepLayout,
        adaln_input: &DeviceBuffer,
        cap_dev: &DeviceBuffer,
        mut cache: Option<&mut StepCache>,
        s: &mut BackendSession<'_>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let d = cfg.dim;
        let x_padded = self.patchify_padded(
            latent,
            layout.h_lat,
            layout.w_lat,
            layout.ori_x_len,
            layout.x_len,
            layout.patch_dim,
        );
        let x_in = s.upload_new(&x_padded)?;
        let mut x_dev = s.scratch_buf("tr_x", layout.x_len * d)?;
        let u_len = layout.x_len + layout.cap_len;
        let mut u_dev = s.scratch_buf("tr_unified", u_len * d)?;
        let mut x_final_in = s.scratch_buf("tr_x_final", layout.ori_x_len * d)?;

        let run = (|| -> Result<Vec<f32>, String> {
            self.x_embedder
                .forward_dev("transformer.x_embedder", &x_in, layout.x_len, &mut x_dev, s)?;
            s.fill_rows_from_cached(
                &mut x_dev,
                layout.ori_x_len,
                layout.x_len,
                d,
                "transformer.x_pad_token",
                &self.x_pad_token,
            )?;
            for layer in &self.noise_refiner {
                layer.forward_dev(
                    &mut x_dev,
                    layout.x_len,
                    cfg,
                    &layout.x_rope_key,
                    &layout.x_cos,
                    &layout.x_sin,
                    Some(adaln_input),
                    s,
                )?;
            }

            // Build unified sequence on device: [x, cap].
            s.copy_f32_range(&mut u_dev, 0, &x_dev, 0, layout.x_len * d)?;
            s.copy_f32_range(&mut u_dev, layout.x_len * d, cap_dev, 0, layout.cap_len * d)?;
            let mut reuse = false;
            for (i, layer) in self.layers.iter().enumerate() {
                if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                    c.before_first_block(s, &u_dev, u_len * d)?;
                }
                layer.forward_dev(
                    &mut u_dev,
                    u_len,
                    cfg,
                    &layout.u_rope_key,
                    &layout.u_cos,
                    &layout.u_sin,
                    Some(adaln_input),
                    s,
                )?;
                if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                    reuse = c.after_first_block(s, &u_dev, u_len * d, layout.ori_x_len * d)?;
                    if reuse {
                        break;
                    }
                }
            }

            // Final layer is pointwise per token: slice `ori_x_len` image tokens before projecting.
            s.slice_vec_dev(&u_dev, 0, layout.ori_x_len * d, &mut x_final_in)?;
            if let Some(c) = cache {
                c.finish(s, &mut x_final_in, layout.ori_x_len * d, reuse)?;
            }
            let proj_dev = self
                .final_layer
                .forward_dev(&x_final_in, layout.ori_x_len, d, adaln_input, s)?;
            let dl = s.download_f32(&proj_dev, layout.ori_x_len * layout.patch_dim);
            s.free_buf(proj_dev);
            dl
        })();

        s.free_buf(x_in);
        s.return_scratch("tr_x", x_dev);
        s.return_scratch("tr_unified", u_dev);
        s.return_scratch("tr_x_final", x_final_in);
        let projected = run?;
        Ok(self.unpatchify(&projected, layout.h_lat, layout.w_lat, layout.patch_dim))
    }

    fn validate_inputs(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        cap_feats: &[f32],
        cap_tokens: usize,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let c = cfg.in_channels;
        let p = cfg.patch_size;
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
        Ok(())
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
            None,
            session.as_mut(),
            tracker,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_single_with_session(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        t_norm: f32,
        cap_feats: &[f32],
        cap_tokens: usize,
        mut cache: Option<&mut StepCache>,
        session: Option<&mut BackendSession<'_>>,
        _tracker: &Mutex<DeviceTracker>,
    ) -> Result<Vec<f32>, String> {
        self.validate_inputs(latent, h_lat, w_lat, cap_feats, cap_tokens)?;
        let cfg = &self.config;

        if let Some(s) = session {
            let prep = self.prepare_caption_dev(cap_feats, cap_tokens, s)?;
            let res = (|| -> Result<Vec<f32>, String> {
                let layout = self.build_step_layout(h_lat, w_lat, prep.cap_len, &prep.cap_pos_ids)?;
                let adaln = self.t_embedder.forward_dev(t_norm * cfg.t_scale, s)?;
                let step = self.forward_step_dev(latent, &layout, &adaln, &prep.cap_dev, cache, s);
                s.free_buf(adaln);
                step
            })();
            s.free_buf(prep.cap_dev);
            return res;
        }

        // Pure CPU reference path.
        let adaln_input = self.t_embedder.forward_cpu(t_norm * cfg.t_scale)?;
        let (cap_len, cap_pos_ids, cap_padded) = self.build_cap_padded(cap_feats, cap_tokens)?;
        let layout = self.build_step_layout(h_lat, w_lat, cap_len, &cap_pos_ids)?;
        let x_padded = self.patchify_padded(
            latent,
            h_lat,
            w_lat,
            layout.ori_x_len,
            layout.x_len,
            layout.patch_dim,
        );

        let mut x = self.x_embedder.forward(&x_padded, layout.x_len)?;
        for i in layout.ori_x_len..layout.x_len {
            x[i * cfg.dim..(i + 1) * cfg.dim].copy_from_slice(&self.x_pad_token);
        }
        for layer in &self.noise_refiner {
            layer.forward_cpu(
                &mut x,
                layout.x_len,
                cfg,
                &layout.x_cos,
                &layout.x_sin,
                Some(&adaln_input),
            )?;
        }

        let cap_normed = rms_norm(&cap_padded, cap_len, cfg.cap_feat_dim, Some(&self.cap_norm), cfg.norm_eps);
        let mut cap = self.cap_proj.forward(&cap_normed, cap_len)?;
        for i in cap_tokens..cap_len {
            cap[i * cfg.dim..(i + 1) * cfg.dim].copy_from_slice(&self.cap_pad_token);
        }
        let (cap_cos, cap_sin) = self.rope.gather(&cap_pos_ids)?;
        for layer in &self.context_refiner {
            layer.forward_cpu(&mut cap, cap_len, cfg, &cap_cos, &cap_sin, None)?;
        }

        let u_len = layout.x_len + cap_len;
        let mut unified = Vec::with_capacity(u_len * cfg.dim);
        unified.extend_from_slice(&x);
        unified.extend_from_slice(&cap);
        let tail = layout.ori_x_len * cfg.dim;
        let mut reuse = false;
        for (i, layer) in self.layers.iter().enumerate() {
            if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                c.before_first_block_cpu(&unified);
            }
            layer.forward_cpu(
                &mut unified,
                u_len,
                cfg,
                &layout.u_cos,
                &layout.u_sin,
                Some(&adaln_input),
            )?;
            if let (0, Some(c)) = (i, cache.as_deref_mut()) {
                reuse = c.after_first_block_cpu(&unified, tail);
                if reuse {
                    break;
                }
            }
        }
        if let Some(c) = cache {
            c.finish_cpu(&mut unified[..tail], reuse);
        }

        let projected = self.final_layer.forward_cpu(
            &unified[..layout.ori_x_len * cfg.dim],
            layout.ori_x_len,
            cfg.dim,
            &adaln_input,
        )?;
        Ok(self.unpatchify(&projected, h_lat, w_lat, layout.patch_dim))
    }
}

type PaddedCap = (usize, Vec<[usize; 3]>, Vec<f32>);

struct PreparedCaptionDev {
    cap_dev: DeviceBuffer,
    cap_len: usize,
    cap_pos_ids: Vec<[usize; 3]>,
}

struct StepLayout {
    h_lat: usize,
    w_lat: usize,
    ori_x_len: usize,
    x_len: usize,
    cap_len: usize,
    patch_dim: usize,
    x_rope_key: String,
    x_cos: Vec<f32>,
    x_sin: Vec<f32>,
    u_rope_key: String,
    u_cos: Vec<f32>,
    u_sin: Vec<f32>,
}

fn tracker_needs_host_weights(tracker: &Mutex<DeviceTracker>) -> bool {
    tracker.lock().map_or(true, |tr| {
        tr.cpu_fallbacks.iter().any(|op| {
            op.starts_with("quantized_linear(") || op.starts_with("embedding_lookup(")
        })
    })
}

/// Complete pure-Rust `ZImagePipeline` holding persistent device weights/stream across steps.
pub struct ZImagePipeline {
    source_label: String,
    model_id: String,
    weight_quant: WeightQuant,
    offload_text_encoder: bool,
    keep_image_model: std::sync::atomic::AtomicBool,
    /// Length and hidden states of the last prompts.
    prompts: PromptCache<(usize, Vec<f32>)>,
    pub tokenizer: DiffusersTokenizer,
    pub text_encoder: Qwen3TextEncoder,
    pub transformer: ZImageTransformer,
    pub vae: AutoencoderKl,
    pub scheduler_config: FlowMatchEulerConfig,
    device_state: Mutex<Option<DeviceState>>,
    te_host_released: std::sync::atomic::AtomicBool,
    tr_host_released: std::sync::atomic::AtomicBool,
    total_tensors: usize,
    files_used: Vec<String>,
}

impl ZImagePipeline {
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
        text_encoder: Qwen3TextEncoder,
        transformer: ZImageTransformer,
        vae: AutoencoderKl,
        scheduler_config: FlowMatchEulerConfig,
        files_used: Vec<String>,
    ) -> Self {
        let total_tensors = text_encoder.tensors_loaded + transformer.tensors_loaded + vae.tensors_loaded;
        Self {
            source_label,
            model_id,
            weight_quant,
            offload_text_encoder,
            keep_image_model: std::sync::atomic::AtomicBool::new(false),
            prompts: PromptCache::new(),
            tokenizer,
            text_encoder,
            transformer,
            vae,
            scheduler_config,
            device_state: Mutex::new(None),
            te_host_released: std::sync::atomic::AtomicBool::new(false),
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
        index.require_component("transformer", Some("ZImageTransformer2DModel"))?;
        index.require_component("text_encoder", Some("Qwen3Model"))?;
        index.require_component("vae", Some("AutoencoderKL"))?;
        index.require_component("scheduler", Some("FlowMatchEulerDiscreteScheduler"))?;

        let tokenizer = DiffusersTokenizer::load_with_options(&dir.join("tokenizer"), true)?;
        let text_encoder = Qwen3TextEncoder::load(&dir.join("text_encoder"), quant)?;
        let transformer = ZImageTransformer::load(&dir.join("transformer"), quant)?;
        let vae = AutoencoderKl::load(&dir.join("vae"))?;
        let scheduler_config = FlowMatchEulerConfig::load(&dir.join("scheduler/scheduler_config.json"))?;
        let model_id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("z-image-turbo")
            .to_owned();
        let src = dir.display().to_string();
        Ok(Self::from_components(
            src.clone(),
            model_id,
            quant,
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
        ))
    }

    /// Drops host copies of weights that are safe to release (transformer always; text encoder
    /// only when `offload_text_encoder` is false). Returns total host bytes freed.
    pub fn release_host_weights(&self) -> usize {
        let mut freed = 0usize;
        if !self.offload_text_encoder {
            freed += self.transformer.release_host_weights();
            self.tr_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
            freed += self.text_encoder.release_host_weights();
            self.te_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        freed
    }

    /// The transformer and the VAE stay on the device while the text encoder passes through layer by layer (only with `offload_text_encoder`).
    fn keeps_image_model(&self) -> bool {
        self.offload_text_encoder && self.keep_image_model.load(std::sync::atomic::Ordering::Relaxed)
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

            // 2. Text encoder, unless the prompts were among the last (when offloaded, release transformer/vae first so request #2
            // never holds text_encoder + transformer resident in VRAM at the same time, or pass the encoder through beside them).
            let t_te = Instant::now();
            let evict = self.offload_text_encoder && !self.keeps_image_model();
            if let Some(s) = session.as_mut() {
                if evict {
                    let _ = s.release_prefix("transformer.");
                    let _ = s.release_prefix("vae.");
                    let _ = s.release_scratch_prefix("vae_");
                }
                s.set_pass_through(self.keeps_image_model());
            }
            let text_device = if session.is_some() { device_label } else { "cpu" };
            let mut encoded = false;
            let mut encode = |tok: &EncodedPrompt| -> Result<Arc<(usize, Vec<f32>)>, String> {
                let mask: Vec<u32> = tok.attention_mask.iter().map(|&m| u32::from(m)).collect();
                let key = [&tok.input_ids[..], &mask[..]];
                if let Some(known) = self.prompts.get(text_device, &key) {
                    return Ok(known);
                }
                encoded = true;
                let text = Arc::new(self.text_encoder.encode_penultimate_with_session(&tok.input_ids, &tok.attention_mask, session.as_mut())?);
                // (a result that needed the CPU has to be reported again next time)
                if tracker.lock().is_ok_and(|t| t.cpu_fallbacks.is_empty()) {
                    self.prompts.put(text_device, &key, Arc::clone(&text), text.1.len() * 4);
                }
                Ok(text)
            };
            let pos_text = encode(&pos_tok)?;
            let neg_encoded = neg_tok.as_ref().map(&mut encode).transpose()?;
            let (pos_len, pos_emb) = (pos_text.0, &pos_text.1);
            if let Some(s) = session.as_mut().filter(|_| encoded) {
                let _ = s.release_scratch_prefix("te_");
                let _ = s.release_scratch_prefix("half_range.");
                if self.offload_text_encoder {
                    let _ = s.release_prefix("text_encoder.");
                } else if !s.shares_host_memory() && !tracker_needs_host_weights(&tracker) {
                    let _ = self.text_encoder.release_host_weights();
                    self.te_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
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
            let image_seq_len = (h_lat / self.transformer.config.patch_size)
                * (w_lat / self.transformer.config.patch_size);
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
            let mut pos_cache = StepCache::new(req.step_cache, Z_IMAGE_SLOTS[0]);
            let mut neg_cache = StepCache::new(req.step_cache, Z_IMAGE_SLOTS[1]);

            if let Some(s) = session.as_mut() {
                // Prepare & refine caption(s) ONCE per prompt on device.
                let pos_prep = self.transformer.prepare_caption_dev(pos_emb, pos_len, s)?;
                let pos_layout = self.transformer.build_step_layout(
                    h_lat,
                    w_lat,
                    pos_prep.cap_len,
                    &pos_prep.cap_pos_ids,
                );
                let neg_prep = if let Some((neg_len, neg_emb)) = neg_encoded.as_deref() {
                    match self.transformer.prepare_caption_dev(neg_emb, *neg_len, s) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            s.free_buf(pos_prep.cap_dev);
                            return Err(e);
                        }
                    }
                } else {
                    None
                };
                let neg_layout = neg_prep.as_ref().map(|np| {
                    self.transformer.build_step_layout(
                        h_lat,
                        w_lat,
                        np.cap_len,
                        &np.cap_pos_ids,
                    )
                });

                let loop_res = (|| -> Result<(), String> {
                    let pos_layout = pos_layout?;
                    let neg_layout = match neg_layout {
                        Some(r) => Some(r?),
                        None => None,
                    };
                    for (step_idx, &t) in timesteps.iter().enumerate() {
                        let t_norm = (1000.0 - t) / 1000.0;
                        let adaln = self
                            .transformer
                            .t_embedder
                            .forward_dev(t_norm * self.transformer.config.t_scale, s)?;
                        let step_res = (|| -> Result<Vec<f32>, String> {
                            let pos_out = self.transformer.forward_step_dev(
                                &latents,
                                &pos_layout,
                                &adaln,
                                &pos_prep.cap_dev,
                                pos_cache.as_mut(),
                                s,
                            )?;
                            let pred = if let (Some(np), Some(nl)) = (&neg_prep, &neg_layout) {
                                let neg_out = self.transformer.forward_step_dev(
                                    &latents,
                                    nl,
                                    &adaln,
                                    &np.cap_dev,
                                    neg_cache.as_mut(),
                                    s,
                                )?;
                                pos_out
                                    .iter()
                                    .zip(neg_out.iter())
                                    .map(|(&p, &n)| p + req.cfg_scale * (p - n))
                                    .collect()
                            } else {
                                pos_out
                            };
                            Ok(pred)
                        })();
                        s.free_buf(adaln);
                        let mut pred = step_res?;
                        if step_idx == 0
                            && !self.offload_text_encoder
                            && !s.shares_host_memory()
                            && !tracker_needs_host_weights(&tracker)
                        {
                            let _ = self.transformer.release_host_weights();
                            self.tr_host_released.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        for v in &mut pred {
                            *v = -*v;
                        }
                        latents = scheduler.step(&pred, step_idx, &latents)?;
                    }
                    Ok(())
                })();

                s.free_buf(pos_prep.cap_dev);
                if let Some(np) = neg_prep {
                    s.free_buf(np.cap_dev);
                }
                loop_res?;
            } else {
                for (step_idx, &t) in timesteps.iter().enumerate() {
                    let t_norm = (1000.0 - t) / 1000.0;
                    let pos_out = self.transformer.forward_single_with_session(
                        &latents,
                        h_lat,
                        w_lat,
                        t_norm,
                        pos_emb,
                        pos_len,
                        pos_cache.as_mut(),
                        None,
                        &tracker,
                    )?;
                    let mut pred = if let Some((neg_len, neg_emb)) = neg_encoded.as_deref() {
                        let neg_out = self.transformer.forward_single_with_session(
                            &latents,
                            h_lat,
                            w_lat,
                            t_norm,
                            neg_emb,
                            *neg_len,
                            neg_cache.as_mut(),
                            None,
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
            }
            let transformer_ms = t_tr.elapsed().as_millis() as u64;
            let steps_reused = pos_cache.iter().chain(&neg_cache).map(StepCache::reused).sum();

            // 5. VAE decode (auto-tiled for large latent grids or planner override)
            let t_vae = Instant::now();
            if let Some(s) = session.as_mut() {
                let _ = s.release_scratch_prefix("tr_");
                let _ = s.release_scratch_prefix("half_range.");
                if evict {
                    let _ = s.release_prefix("transformer.");
                }
            }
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
                    let tr_gone = self.tr_host_released.load(std::sync::atomic::Ordering::Relaxed);
                    let _ = st.release_prefix("vae.");
                    if !te_gone {
                        let _ = st.release_prefix("text_encoder.");
                    }
                    if !tr_gone {
                        let _ = st.release_prefix("transformer.");
                    }
                    if !te_gone && !tr_gone {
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

    fn set_keep_image_model(&self, keep: bool) {
        self.keep_image_model.store(keep, std::sync::atomic::Ordering::Relaxed);
    }

    fn tensors_loaded(&self) -> usize {
        self.total_tensors
    }

    fn lora_family(&self) -> super::lora::LoraFamily {
        super::lora::LoraFamily::ZImage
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
