// Copyright 2025 The Wan Team and The HuggingFace Team.
// Rust port for fLLM under the Apache License, Version 2.0 (see THIRD_PARTY.md).
//
// WanTransformer3DModel (Wan2.1-T2V-1.3B, Wan2.2-TI2V-5B, Wan2.2-A14B):
// - 3D pair/complex RoPE (`float64`, `theta=10000.0`, `repeat_interleave_real=True`)
// - `rms_norm_across_heads` on concatenated Q and K in both self-attention and cross-attention
// - Parameter-free FP32LayerNorm for norm1/norm3/norm_out, affine FP32LayerNorm for norm2
// - `scale_shift_table` modulation (per-step `[6, dim]` for Wan2.1/A14B; per-token `[seq, 6, dim]`
//   for Wan2.2 TI2V `expand_timesteps`)
// - Device-resident execution via `BackendSession` with cached 3D RoPE tables and cached projected
//   text K/V per block across all denoising steps (no weight/KV re-uploads per step).

use std::f64::consts::PI;
use std::path::Path;

use serde_json::Value;

use crate::backend::DeviceBuffer;
use crate::image_gen::loader::{read_json, TensorStore};
use crate::image_gen::ops::{
    f32_as_bytes, gelu_tanh, layer_norm_affine, layer_norm_no_affine, multihead_attention,
    rms_norm, silu, BackendSession, Linear,
};
use crate::image_gen::WeightQuant;

/// Configuration parsed directly from `transformer/config.json`.
#[derive(Debug, Clone)]
pub struct WanTransformerConfig {
    pub patch_size: [usize; 3],
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub ffn_dim: usize,
    pub num_layers: usize,
    pub cross_attn_norm: bool,
    pub eps: f32,
    pub rope_max_seq_len: usize,
}

impl WanTransformerConfig {
    pub fn dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn patch_volume(&self) -> usize {
        self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let get_u = |k: &str, def: Option<usize>| -> Result<usize, String> {
            match v.get(k).and_then(Value::as_u64) {
                Some(x) => Ok(x as usize),
                None => def.ok_or_else(|| format!("WanTransformerConfig missing '{k}'")),
            }
        };
        let patch_arr = v
            .get("patch_size")
            .and_then(Value::as_array)
            .ok_or_else(|| "WanTransformerConfig missing 'patch_size'".to_owned())?;
        if patch_arr.len() != 3 {
            return Err("WanTransformerConfig 'patch_size' must have 3 elements".to_owned());
        }
        let patch_size = [
            patch_arr[0].as_u64().ok_or("bad patch_size[0]")? as usize,
            patch_arr[1].as_u64().ok_or("bad patch_size[1]")? as usize,
            patch_arr[2].as_u64().ok_or("bad patch_size[2]")? as usize,
        ];
        Ok(Self {
            patch_size,
            num_attention_heads: get_u("num_attention_heads", None)?,
            attention_head_dim: get_u("attention_head_dim", None)?,
            in_channels: get_u("in_channels", None)?,
            out_channels: get_u("out_channels", None)?,
            text_dim: get_u("text_dim", None)?,
            freq_dim: get_u("freq_dim", Some(256))?,
            ffn_dim: get_u("ffn_dim", None)?,
            num_layers: get_u("num_layers", None)?,
            cross_attn_norm: v
                .get("cross_attn_norm")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            eps: v.get("eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            rope_max_seq_len: get_u("rope_max_seq_len", Some(1024))?,
        })
    }

    pub fn load(dir: &Path) -> Result<Self, String> {
        let v = read_json(&dir.join("config.json"))?;
        Self::from_json(&v)
    }
}

/// Cached 3D rotary position cosine/sine tables for a `(f, h, w)` latent shape.
/// Each table has shape `[tokens, head_dim / 2]` matching pair indices `(2i, 2i+1)`.
#[derive(Debug, Clone)]
pub struct WanRopeTables {
    pub key: String,
    pub tokens: usize,
    pub head_dim: usize,
    pub cos_half: Vec<f32>,
    pub sin_half: Vec<f32>,
}

/// Computes `WanRotaryPosEmbed` in `f64` with `theta=10000.0` and `repeat_interleave_real=True`,
/// returning compacted `[tokens, head_dim / 2]` cosine/sine tables for pair rotation.
pub fn compute_wan_rope_3d(
    cfg: &WanTransformerConfig,
    num_frames: usize,
    height: usize,
    width: usize,
) -> Result<WanRopeTables, String> {
    let [pt, ph, pw] = cfg.patch_size;
    if !num_frames.is_multiple_of(pt) || !height.is_multiple_of(ph) || !width.is_multiple_of(pw) {
        return Err(format!(
            "latent shape ({num_frames}, {height}, {width}) not divisible by patch_size {pt}x{ph}x{pw}"
        ));
    }
    let ppf = num_frames / pt;
    let pph = height / ph;
    let ppw = width / pw;
    let hd = cfg.attention_head_dim;
    if !hd.is_multiple_of(2) {
        return Err(format!("attention_head_dim ({hd}) must be even"));
    }
    let h_dim = 2 * (hd / 6);
    let w_dim = 2 * (hd / 6);
    let t_dim = hd - h_dim - w_dim;
    let ht = t_dim / 2;
    let hh = h_dim / 2;
    let hw = w_dim / 2;
    let half = hd / 2;

    let build_axis = |dim: usize, len: usize| -> (Vec<f32>, Vec<f32>) {
        let pairs = dim / 2;
        let inv: Vec<f64> = (0..pairs)
            .map(|i| 1.0f64 / 10000.0f64.powf((2 * i) as f64 / dim as f64))
            .collect();
        let mut c = Vec::with_capacity(len * pairs);
        let mut s = Vec::with_capacity(len * pairs);
        for p in 0..len {
            let pf = p as f64;
            for &iv in &inv {
                let ang = pf * iv;
                c.push(ang.cos() as f32);
                s.push(ang.sin() as f32);
            }
        }
        (c, s)
    };

    let (cf, sf) = build_axis(t_dim, ppf);
    let (ch, sh) = build_axis(h_dim, pph);
    let (cw, sw) = build_axis(w_dim, ppw);

    let tokens = ppf * pph * ppw;
    let mut cos_half = Vec::with_capacity(tokens * half);
    let mut sin_half = Vec::with_capacity(tokens * half);
    for f in 0..ppf {
        for y in 0..pph {
            for x in 0..ppw {
                cos_half.extend_from_slice(&cf[f * ht..(f + 1) * ht]);
                cos_half.extend_from_slice(&ch[y * hh..(y + 1) * hh]);
                cos_half.extend_from_slice(&cw[x * hw..(x + 1) * hw]);
                sin_half.extend_from_slice(&sf[f * ht..(f + 1) * ht]);
                sin_half.extend_from_slice(&sh[y * hh..(y + 1) * hh]);
                sin_half.extend_from_slice(&sw[x * hw..(x + 1) * hw]);
            }
        }
    }
    Ok(WanRopeTables {
        key: format!("wan_rope_{ppf}_{pph}_{ppw}_{hd}"),
        tokens,
        head_dim: hd,
        cos_half,
        sin_half,
    })
}

/// Diffusers `get_timestep_embedding` with `flip_sin_to_cos=True, downscale_freq_shift=0.0, scale=1.0`.
pub fn sinusoidal_timestep_embedding(timestep: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let log_max = (10000.0f64).ln();
    let mut out = vec![0.0f32; dim];
    let t = f64::from(timestep);
    for i in 0..half {
        let exponent = -log_max * (i as f64) / (half as f64);
        let arg = t * exponent.exp();
        // flip_sin_to_cos=True puts cos first, sin second.
        out[i] = arg.cos() as f32;
        out[half + i] = arg.sin() as f32;
    }
    let _ = PI;
    out
}

/// Cached projected cross-attention text keys/values per block across denoising steps.
/// Each entry holds device buffers `(k_normed, v)` of shape `[kv_len, dim]`.
pub struct WanCrossKvCache {
    pub kv_len: usize,
    pub blocks: Vec<(DeviceBuffer, DeviceBuffer)>,
}

impl WanCrossKvCache {
    pub fn release(self, session: &mut BackendSession<'_>) {
        for (k, v) in self.blocks {
            session.free_buf(k);
            session.free_buf(v);
        }
    }
}

struct WanAttention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
}

struct WanBlock {
    scale_shift_table: Vec<f32>, // [6 * dim]
    attn1: WanAttention,
    norm2_weight: Option<Vec<f32>>,
    norm2_bias: Option<Vec<f32>>,
    attn2: WanAttention,
    ffn_in: Linear,
    ffn_out: Linear,
}

/// Pure-Rust `WanTransformer3DModel`.
pub struct WanTransformer {
    pub config: WanTransformerConfig,
    prefix: String,
    patch_embedding: Linear, // flattened [dim, in_ch * pt * ph * pw] + bias
    time_embed_1: Linear,
    time_embed_2: Linear,
    time_proj: Linear,
    text_embed_1: Linear,
    text_embed_2: Linear,
    blocks: Vec<WanBlock>,
    scale_shift_table: Vec<f32>, // [2 * dim]
    proj_out: Linear,
}

impl WanTransformer {
    pub fn load(dir: &Path, quant: WeightQuant, prefix: &str) -> Result<Self, String> {
        let comp = dir.join("transformer");
        let cfg = WanTransformerConfig::load(&comp)?;
        let mut store = TensorStore::open_component(&comp, "transformer")?;
        let model = Self::from_store(&mut store, cfg, quant, prefix)?;
        store.finish_strict()?;
        Ok(model)
    }

    pub fn from_store(
        store: &mut TensorStore,
        cfg: WanTransformerConfig,
        quant: WeightQuant,
        prefix: &str,
    ) -> Result<Self, String> {
        let dim = cfg.dim();
        let pv = cfg.patch_volume();
        let patch_in = cfg.in_channels * pv;

        // Flatten Conv3d patch_embedding [dim, in_ch, pt, ph, pw] -> Linear [dim, in_ch * pt * ph * pw].
        let (_sh, patch_w_f32) = store.take_f32(
            "patch_embedding.weight",
            Some(&[
                dim,
                cfg.in_channels,
                cfg.patch_size[0],
                cfg.patch_size[1],
                cfg.patch_size[2],
            ]),
        )?;
        let patch_b = store.take_vec("patch_embedding.bias", dim)?;
        let patch_wm = crate::image_gen::ops::WeightMatrix::from_f32(
            "patch_embedding.weight",
            patch_w_f32,
            dim,
            patch_in,
            quant,
        );
        let patch_embedding = Linear {
            weight: patch_wm,
            bias: Some(patch_b),
        };

        // Condition embedder (time & text). Note: time/text embedders stay F32 for exact conditioning.
        let time_embed_1 = store.take_linear(
            "condition_embedder.time_embedder.linear_1",
            dim,
            cfg.freq_dim,
            true,
            WeightQuant::F32,
        )?;
        let time_embed_2 = store.take_linear(
            "condition_embedder.time_embedder.linear_2",
            dim,
            dim,
            true,
            WeightQuant::F32,
        )?;
        let time_proj = store.take_linear(
            "condition_embedder.time_proj",
            dim * 6,
            dim,
            true,
            WeightQuant::F32,
        )?;
        let text_embed_1 = store.take_linear(
            "condition_embedder.text_embedder.linear_1",
            dim,
            cfg.text_dim,
            true,
            quant,
        )?;
        let text_embed_2 = store.take_linear(
            "condition_embedder.text_embedder.linear_2",
            dim,
            dim,
            true,
            quant,
        )?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("blocks.{i}");
            let (_ss, sst) = store.take_f32(&format!("{p}.scale_shift_table"), Some(&[1, 6, dim]))?;

            let load_attn = |s: &mut TensorStore, sub: &str| -> Result<WanAttention, String> {
                let ap = format!("{p}.{sub}");
                Ok(WanAttention {
                    to_q: s.take_linear(&format!("{ap}.to_q"), dim, dim, true, quant)?,
                    to_k: s.take_linear(&format!("{ap}.to_k"), dim, dim, true, quant)?,
                    to_v: s.take_linear(&format!("{ap}.to_v"), dim, dim, true, quant)?,
                    to_out: s.take_linear(&format!("{ap}.to_out.0"), dim, dim, true, quant)?,
                    norm_q: s.take_vec(&format!("{ap}.norm_q.weight"), dim)?,
                    norm_k: s.take_vec(&format!("{ap}.norm_k.weight"), dim)?,
                })
            };

            let attn1 = load_attn(store, "attn1")?;
            let (norm2_weight, norm2_bias) = if cfg.cross_attn_norm {
                (
                    Some(store.take_vec(&format!("{p}.norm2.weight"), dim)?),
                    Some(store.take_vec(&format!("{p}.norm2.bias"), dim)?),
                )
            } else {
                (None, None)
            };
            let attn2 = load_attn(store, "attn2")?;
            let ffn_in = store.take_linear(&format!("{p}.ffn.net.0.proj"), cfg.ffn_dim, dim, true, quant)?;
            let ffn_out = store.take_linear(&format!("{p}.ffn.net.2"), dim, cfg.ffn_dim, true, quant)?;
            blocks.push(WanBlock {
                scale_shift_table: sst,
                attn1,
                norm2_weight,
                norm2_bias,
                attn2,
                ffn_in,
                ffn_out,
            });
        }

        let (_fs, scale_shift_table) = store.take_f32("scale_shift_table", Some(&[1, 2, dim]))?;
        let proj_out = store.take_linear("proj_out", cfg.out_channels * pv, dim, true, WeightQuant::F32)?;

        Ok(Self {
            config: cfg,
            prefix: prefix.to_owned(),
            patch_embedding,
            time_embed_1,
            time_embed_2,
            time_proj,
            text_embed_1,
            text_embed_2,
            blocks,
            scale_shift_table,
            proj_out,
        })
    }

    /// Loads a `WanTransformer` from a single-file `UnifiedTensorStore` (ComfyUI safetensors or
    /// GGUF `city96`/`QuantStack`/`unsloth` layout) using `key_map` (`canonical_name -> raw_name`).
    /// Preserves native quantized tensors (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16) without FP32 roundtrip.
    pub fn from_unified_store_mapped(
        store: &mut crate::image_gen::formats::UnifiedTensorStore,
        key_map: &std::collections::BTreeMap<String, String>,
        cfg: WanTransformerConfig,
        quant: WeightQuant,
        prefix: &str,
    ) -> Result<Self, String> {
        let raw_of = |canon: &str| -> Result<&str, String> {
            key_map
                .get(canon)
                .map(String::as_str)
                .ok_or_else(|| format!("wan single-file checkpoint missing required tensor '{canon}'"))
        };
        let take_lin = |s: &mut crate::image_gen::formats::UnifiedTensorStore,
                        canon_prefix: &str,
                        out_f: usize,
                        in_f: usize,
                        q: WeightQuant,
                        preserve_native: bool|
         -> Result<Linear, String> {
            let w_canon = format!("{canon_prefix}.weight");
            let b_canon = format!("{canon_prefix}.bias");
            let w_raw = raw_of(&w_canon)?;
            let b_raw = raw_of(&b_canon)?;
            let weight = s.take_weight_matrix(w_raw, out_f, in_f, q, preserve_native)?;
            let bias = s.take_vec(b_raw, out_f)?;
            Ok(Linear {
                weight,
                bias: Some(bias),
            })
        };

        let dim = cfg.dim();
        let pv = cfg.patch_volume();
        let patch_in = cfg.in_channels * pv;

        let patch_w_raw = raw_of("patch_embedding.weight")?;
        let (_sh, patch_w_f32) = store.take_f32(
            patch_w_raw,
            Some(&[
                dim,
                cfg.in_channels,
                cfg.patch_size[0],
                cfg.patch_size[1],
                cfg.patch_size[2],
            ]),
        )?;
        let patch_b = store.take_vec(raw_of("patch_embedding.bias")?, dim)?;
        let patch_wm = crate::image_gen::ops::WeightMatrix::from_f32(
            "patch_embedding.weight",
            patch_w_f32,
            dim,
            patch_in,
            quant,
        );
        let patch_embedding = Linear {
            weight: patch_wm,
            bias: Some(patch_b),
        };

        let time_embed_1 = take_lin(store, "condition_embedder.time_embedder.linear_1", dim, cfg.freq_dim, WeightQuant::F32, false)?;
        let time_embed_2 = take_lin(store, "condition_embedder.time_embedder.linear_2", dim, dim, WeightQuant::F32, false)?;
        let time_proj = take_lin(store, "condition_embedder.time_proj", dim * 6, dim, WeightQuant::F32, false)?;
        let text_embed_1 = take_lin(store, "condition_embedder.text_embedder.linear_1", dim, cfg.text_dim, quant, true)?;
        let text_embed_2 = take_lin(store, "condition_embedder.text_embedder.linear_2", dim, dim, quant, true)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("blocks.{i}");
            let (_ss, sst) = store.take_f32(raw_of(&format!("{p}.scale_shift_table"))?, Some(&[1, 6, dim]))?;

            let load_attn = |s: &mut crate::image_gen::formats::UnifiedTensorStore, sub: &str| -> Result<WanAttention, String> {
                let ap = format!("{p}.{sub}");
                Ok(WanAttention {
                    to_q: take_lin(s, &format!("{ap}.to_q"), dim, dim, quant, true)?,
                    to_k: take_lin(s, &format!("{ap}.to_k"), dim, dim, quant, true)?,
                    to_v: take_lin(s, &format!("{ap}.to_v"), dim, dim, quant, true)?,
                    to_out: take_lin(s, &format!("{ap}.to_out.0"), dim, dim, quant, true)?,
                    norm_q: s.take_vec(raw_of(&format!("{ap}.norm_q.weight"))?, dim)?,
                    norm_k: s.take_vec(raw_of(&format!("{ap}.norm_k.weight"))?, dim)?,
                })
            };

            let attn1 = load_attn(store, "attn1")?;
            let (norm2_weight, norm2_bias) = if cfg.cross_attn_norm {
                (
                    Some(store.take_vec(raw_of(&format!("{p}.norm2.weight"))?, dim)?),
                    Some(store.take_vec(raw_of(&format!("{p}.norm2.bias"))?, dim)?),
                )
            } else {
                (None, None)
            };
            let attn2 = load_attn(store, "attn2")?;
            let ffn_in = take_lin(store, &format!("{p}.ffn.net.0.proj"), cfg.ffn_dim, dim, quant, true)?;
            let ffn_out = take_lin(store, &format!("{p}.ffn.net.2"), dim, cfg.ffn_dim, quant, true)?;
            blocks.push(WanBlock {
                scale_shift_table: sst,
                attn1,
                norm2_weight,
                norm2_bias,
                attn2,
                ffn_in,
                ffn_out,
            });
        }

        let (_fs, scale_shift_table) = store.take_f32(raw_of("scale_shift_table")?, Some(&[1, 2, dim]))?;
        let proj_out = take_lin(store, "proj_out", cfg.out_channels * pv, dim, WeightQuant::F32, false)?;

        Ok(Self {
            config: cfg,
            prefix: prefix.to_owned(),
            patch_embedding,
            time_embed_1,
            time_embed_2,
            time_proj,
            text_embed_1,
            text_embed_2,
            blocks,
            scale_shift_table,
            proj_out,
        })
    }

    /// Drops host copies of quantized linear matrices once uploaded to a non-host-sharing GPU.
    pub fn release_host_weights(&self) -> usize {
        let mut freed = 0usize;
        freed += self.patch_embedding.weight.release_host();
        freed += self.time_embed_1.weight.release_host();
        freed += self.time_embed_2.weight.release_host();
        freed += self.time_proj.weight.release_host();
        freed += self.text_embed_1.weight.release_host();
        freed += self.text_embed_2.weight.release_host();
        for blk in &self.blocks {
            for a in [&blk.attn1, &blk.attn2] {
                freed += a.to_q.weight.release_host();
                freed += a.to_k.weight.release_host();
                freed += a.to_v.weight.release_host();
                freed += a.to_out.weight.release_host();
            }
            freed += blk.ffn_in.weight.release_host();
            freed += blk.ffn_out.weight.release_host();
        }
        freed += self.proj_out.weight.release_host();
        freed
    }

    /// Estimates resident device weight bytes queried from the active backend.
    pub fn device_weight_bytes(&self, session: &BackendSession<'_>) -> u64 {
        let mut total = 0u64;
        let add_lin = |acc: &mut u64, l: &Linear| {
            let qt = l.weight.backend_quant_type();
            *acc += session.device_linear_weight_bytes(qt, l.weight.rows(), l.weight.cols());
            if let Some(ref b) = l.bias {
                *acc += (b.len() * 4) as u64;
            }
        };
        add_lin(&mut total, &self.patch_embedding);
        add_lin(&mut total, &self.time_embed_1);
        add_lin(&mut total, &self.time_embed_2);
        add_lin(&mut total, &self.time_proj);
        add_lin(&mut total, &self.text_embed_1);
        add_lin(&mut total, &self.text_embed_2);
        for blk in &self.blocks {
            total += (blk.scale_shift_table.len() * 4) as u64;
            for a in [&blk.attn1, &blk.attn2] {
                add_lin(&mut total, &a.to_q);
                add_lin(&mut total, &a.to_k);
                add_lin(&mut total, &a.to_v);
                add_lin(&mut total, &a.to_out);
                total += ((a.norm_q.len() + a.norm_k.len()) * 4) as u64;
            }
            if let Some(ref w) = blk.norm2_weight {
                total += (w.len() * 4) as u64;
            }
            if let Some(ref b) = blk.norm2_bias {
                total += (b.len() * 4) as u64;
            }
            add_lin(&mut total, &blk.ffn_in);
            add_lin(&mut total, &blk.ffn_out);
        }
        total += (self.scale_shift_table.len() * 4) as u64;
        add_lin(&mut total, &self.proj_out);
        total
    }

    /// Patchifies `[in_ch, T, H, W]` into `[ppf * pph * ppw, in_ch * pt * ph * pw]`.
    fn patchify_latents(&self, latents: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let [pt, ph, pw] = self.config.patch_size;
        let ppf = t / pt;
        let pph = h / ph;
        let ppw = w / pw;
        let c_in = self.config.in_channels;
        let p_dim = c_in * pt * ph * pw;
        let mut out = vec![0.0f32; ppf * pph * ppw * p_dim];
        let hw = h * w;
        let thw = t * hw;
        for pf in 0..ppf {
            for py in 0..pph {
                for px in 0..ppw {
                    let row = &mut out[((pf * pph + py) * ppw + px) * p_dim..][..p_dim];
                    let mut idx = 0usize;
                    for c in 0..c_in {
                        for dt in 0..pt {
                            for dy in 0..ph {
                                for dx in 0..pw {
                                    let off = c * thw
                                        + (pf * pt + dt) * hw
                                        + (py * ph + dy) * w
                                        + (px * pw + dx);
                                    row[idx] = latents[off];
                                    idx += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Unpatchifies `[ppf * pph * ppw, pt * ph * pw * out_ch]` back into `[out_ch, T, H, W]`.
    fn unpatchify_latents(&self, tokens: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let [pt, ph, pw] = self.config.patch_size;
        let ppf = t / pt;
        let pph = h / ph;
        let ppw = w / pw;
        let c_out = self.config.out_channels;
        let tok_dim = pt * ph * pw * c_out;
        let hw = h * w;
        let thw = t * hw;
        let mut out = vec![0.0f32; c_out * thw];
        for pf in 0..ppf {
            for py in 0..pph {
                for px in 0..ppw {
                    let row = &tokens[((pf * pph + py) * ppw + px) * tok_dim..][..tok_dim];
                    for dt in 0..pt {
                        for dy in 0..ph {
                            for dx in 0..pw {
                                let in_base = ((dt * ph + dy) * pw + dx) * c_out;
                                for c in 0..c_out {
                                    let dst = c * thw
                                        + (pf * pt + dt) * hw
                                        + (py * ph + dy) * w
                                        + (px * pw + dx);
                                    out[dst] = row[in_base + c];
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Lists all canonical linear layers `(name, in_features, out_features)` for strict LoRA validation.
    pub fn linear_layers(&self) -> Vec<(String, usize, usize)> {
        let mut out = Vec::with_capacity(self.blocks.len() * 10 + 7);
        let push = |v: &mut Vec<(String, usize, usize)>, name: String, lin: &Linear| {
            v.push((name, lin.weight.cols(), lin.weight.rows()));
        };
        push(&mut out, "patch_embedding".to_owned(), &self.patch_embedding);
        push(&mut out, "condition_embedder.time_embedder.linear_1".to_owned(), &self.time_embed_1);
        push(&mut out, "condition_embedder.time_embedder.linear_2".to_owned(), &self.time_embed_2);
        push(&mut out, "condition_embedder.time_proj".to_owned(), &self.time_proj);
        push(&mut out, "condition_embedder.text_embedder.linear_1".to_owned(), &self.text_embed_1);
        push(&mut out, "condition_embedder.text_embedder.linear_2".to_owned(), &self.text_embed_2);
        for (i, blk) in self.blocks.iter().enumerate() {
            push(&mut out, format!("blocks.{i}.attn1.to_q"), &blk.attn1.to_q);
            push(&mut out, format!("blocks.{i}.attn1.to_k"), &blk.attn1.to_k);
            push(&mut out, format!("blocks.{i}.attn1.to_v"), &blk.attn1.to_v);
            push(&mut out, format!("blocks.{i}.attn1.to_out.0"), &blk.attn1.to_out);
            push(&mut out, format!("blocks.{i}.attn2.to_q"), &blk.attn2.to_q);
            push(&mut out, format!("blocks.{i}.attn2.to_k"), &blk.attn2.to_k);
            push(&mut out, format!("blocks.{i}.attn2.to_v"), &blk.attn2.to_v);
            push(&mut out, format!("blocks.{i}.attn2.to_out.0"), &blk.attn2.to_out);
            push(&mut out, format!("blocks.{i}.ffn.net.0.proj"), &blk.ffn_in);
            push(&mut out, format!("blocks.{i}.ffn.net.2"), &blk.ffn_out);
        }
        push(&mut out, "proj_out".to_owned(), &self.proj_out);
        out
    }

    /// Precomputes projected & RMS-normed text K/V for every transformer block once per prompt,
    /// keeping them resident on the device across all denoising steps.
    pub fn cache_cross_kv_dev(
        &self,
        session: &mut BackendSession<'_>,
        encoder_hidden: &[f32],
        kv_len: usize,
    ) -> Result<WanCrossKvCache, String> {
        let dim = self.config.dim();
        let eps = self.config.eps;
        let pfx = &self.prefix;

        // Project text embeddings once through text_embedder: linear_1 -> gelu_tanh -> linear_2.
        let txt_raw = session.upload_new(encoder_hidden)?;
        let mut txt_h = session.alloc_buf(kv_len * dim)?;
        let mut txt_gelu = session.alloc_buf(kv_len * dim)?;
        let mut txt_emb = session.alloc_buf(kv_len * dim)?;
        let k1 = format!("{pfx}.text_embed_1");
        let k2 = format!("{pfx}.text_embed_2");
        session.linear_dev(&k1, &self.text_embed_1, &txt_raw, kv_len, &mut txt_h)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_dev(
            "condition_embedder.text_embedder.linear_1",
            &txt_raw,
            kv_len,
            &mut txt_h,
            session,
        )?;
        session.free_buf(txt_raw);
        session.gelu_tanh_dev(&txt_h, kv_len * dim, &mut txt_gelu)?;
        session.free_buf(txt_h);
        session.linear_dev(&k2, &self.text_embed_2, &txt_gelu, kv_len, &mut txt_emb)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_dev(
            "condition_embedder.text_embedder.linear_2",
            &txt_gelu,
            kv_len,
            &mut txt_emb,
            session,
        )?;
        session.free_buf(txt_gelu);

        let mut blocks_kv = Vec::with_capacity(self.blocks.len());
        let mut k_raw = session.alloc_buf(kv_len * dim)?;
        for (i, blk) in self.blocks.iter().enumerate() {
            let kk = format!("{pfx}.b{i}.a2.k");
            let kv = format!("{pfx}.b{i}.a2.v");
            let nk = format!("{pfx}.b{i}.a2.nk");
            let mut k_norm = session.alloc_buf(kv_len * dim)?;
            let mut v_buf = session.alloc_buf(kv_len * dim)?;
            session.linear_dev(&kk, &blk.attn2.to_k, &txt_emb, kv_len, &mut k_raw)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(
                &format!("blocks.{i}.attn2.to_k"),
                &txt_emb,
                kv_len,
                &mut k_raw,
                session,
            )?;
            session.rms_norm_dev(&nk, &blk.attn2.norm_k, &k_raw, kv_len, dim, eps, &mut k_norm)?;
            session.linear_dev(&kv, &blk.attn2.to_v, &txt_emb, kv_len, &mut v_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(
                &format!("blocks.{i}.attn2.to_v"),
                &txt_emb,
                kv_len,
                &mut v_buf,
                session,
            )?;
            blocks_kv.push((k_norm, v_buf));
        }
        session.free_buf(k_raw);
        session.free_buf(txt_emb);
        Ok(WanCrossKvCache {
            kv_len,
            blocks: blocks_kv,
        })
    }

    /// Computes `(temb, t_proj)` on host for one scalar timestep (tiny: `[dim]` and `[6*dim]`).
    fn compute_timestep_cond(&self, timestep: f32) -> Result<(Vec<f32>, Vec<f32>), String> {
        let freq = sinusoidal_timestep_embedding(timestep, self.config.freq_dim);
        let mut h1 = self.time_embed_1.forward(&freq, 1)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_cpu(
            "condition_embedder.time_embedder.linear_1",
            &freq,
            1,
            &mut h1,
        )?;
        let h1_silu: Vec<f32> = h1.into_iter().map(silu).collect();
        let mut temb = self.time_embed_2.forward(&h1_silu, 1)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_cpu(
            "condition_embedder.time_embedder.linear_2",
            &h1_silu,
            1,
            &mut temb,
        )?;
        let temb_silu: Vec<f32> = temb.iter().copied().map(silu).collect();
        let mut t_proj = self.time_proj.forward(&temb_silu, 1)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_cpu(
            "condition_embedder.time_proj",
            &temb_silu,
            1,
            &mut t_proj,
        )?;
        Ok((temb, t_proj))
    }

    /// Device-resident forward pass for one denoising step using cached 3D RoPE and cached text K/V.
    /// Uploads patchified latents once, keeps all block activations on device, downloads output once.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_dev_with_cached_kv(
        &self,
        session: &mut BackendSession<'_>,
        latents: &[f32],
        t: usize,
        h: usize,
        w: usize,
        timestep: f32,
        rope: &WanRopeTables,
        cross_kv: &WanCrossKvCache,
        mut step_cache: Option<&mut crate::image_gen::step_cache::StepCache>,
    ) -> Result<Vec<f32>, String> {
        let dim = self.config.dim();
        let heads = self.config.num_attention_heads;
        let hd = self.config.attention_head_dim;
        let eps = self.config.eps;
        let seq = rope.tokens;
        let kv_len = cross_kv.kv_len;
        let pfx = &self.prefix;

        let (temb, t_proj) = self.compute_timestep_cond(timestep)?;
        let patches = self.patchify_latents(latents, t, h, w);
        let patches_dev = session.upload_new(&patches)?;

        // Pack all per-block modulation vectors AND final norm shift/scale into ONE upload per step
        // so host->device transfers stay constant independent of num_layers.
        let n_blk = self.blocks.len();
        let mut mod_packed = Vec::with_capacity((n_blk * 6 + 2) * dim);
        for blk in &self.blocks {
            let ss = &blk.scale_shift_table;
            for j in 0..6 {
                for c in 0..dim {
                    mod_packed.push(ss[j * dim + c] + t_proj[j * dim + c]);
                }
            }
        }
        // Final shift then final scale.
        for c in 0..dim {
            mod_packed.push(self.scale_shift_table[c] + temb[c]);
        }
        for c in 0..dim {
            mod_packed.push(self.scale_shift_table[dim + c] + temb[c]);
        }
        let mod_all_d = session.upload_new(&mod_packed)?;
        let mut s_shift_d = session.alloc_buf(dim)?;
        let mut s_scale_d = session.alloc_buf(dim)?;
        let mut s_gate_d = session.alloc_buf(dim)?;

        let sd = seq * dim;
        let mut hidden = session.alloc_buf(sd)?;
        let kp = format!("{pfx}.patch_emb");
        session.linear_dev(&kp, &self.patch_embedding, &patches_dev, seq, &mut hidden)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_dev("patch_embedding", &patches_dev, seq, &mut hidden, session)?;
        session.free_buf(patches_dev);

        let ones_key = format!("{pfx}.ones_{dim}");
        let mut norm_buf = session.alloc_buf(sd)?;
        let mut mod_buf = session.alloc_buf(sd)?;
        let mut q_buf = session.alloc_buf(sd)?;
        let mut k_buf = session.alloc_buf(sd)?;
        let mut v_buf = session.alloc_buf(sd)?;
        let mut qn_buf = session.alloc_buf(sd)?;
        let mut kn_buf = session.alloc_buf(sd)?;
        let mut attn_buf = session.alloc_buf(sd)?;
        let mut out_buf = session.alloc_buf(sd)?;
        let mut ffn_buf = session.alloc_buf(seq * self.config.ffn_dim)?;
        let mut ffn_act = session.alloc_buf(seq * self.config.ffn_dim)?;

        let cos_key = format!("{}.cos", rope.key);
        let sin_key = format!("{}.sin", rope.key);

        let mut sc_reused = false;
        for (i, blk) in self.blocks.iter().enumerate() {
            if i == 0 {
                if let Some(sc) = step_cache.as_deref_mut() {
                    sc.before_first_block(session, &hidden, sd)?;
                }
            }
            let base = i * 6 * dim;
            session.copy_f32_range(&mut s_shift_d, 0, &mod_all_d, base, dim)?;
            session.copy_f32_range(&mut s_scale_d, 0, &mod_all_d, base + dim, dim)?;
            session.copy_f32_range(&mut s_gate_d, 0, &mod_all_d, base + 2 * dim, dim)?;

            // 1. Self-attention: mod(norm1(x)) -> q,k,v -> qk rms_norm -> 3D rope -> attn1 -> gate residual.
            if !session.norm_then_dev(
                crate::image_gen::ops::BlockNorm::Layer { ones_key: &ones_key },
                &hidden,
                crate::backend::NormThen::Modulate { scale: &s_scale_d, shift: Some(&s_shift_d) },
                seq,
                dim,
                eps,
                &mut mod_buf,
            )? {
                session.layer_norm_no_affine_dev(&ones_key, &hidden, seq, dim, eps, &mut norm_buf)?;
                session.adaln_modulate_dev(&mut mod_buf, &norm_buf, &s_scale_d, seq, dim)?;
                session.row_add_broadcast_dev(&mut mod_buf, &s_shift_d, seq, dim)?;
            }

            let a1q = format!("{pfx}.b{i}.a1.q");
            let a1k = format!("{pfx}.b{i}.a1.k");
            let a1v = format!("{pfx}.b{i}.a1.v");
            let a1o = format!("{pfx}.b{i}.a1.o");
            let a1nq = format!("{pfx}.b{i}.a1.nq");
            let a1nk = format!("{pfx}.b{i}.a1.nk");
            session.linear_group_dev(
                &mod_buf,
                seq,
                &mut [
                    (a1q.as_str(), &blk.attn1.to_q, &mut q_buf),
                    (a1k.as_str(), &blk.attn1.to_k, &mut k_buf),
                    (a1v.as_str(), &blk.attn1.to_v, &mut v_buf),
                ],
            )?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_q"), &mod_buf, seq, &mut q_buf, session)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_k"), &mod_buf, seq, &mut k_buf, session)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_v"), &mod_buf, seq, &mut v_buf, session)?;
            session.rms_norm_dev(&a1nq, &blk.attn1.norm_q, &q_buf, seq, dim, eps, &mut qn_buf)?;
            session.rms_norm_dev(&a1nk, &blk.attn1.norm_k, &k_buf, seq, dim, eps, &mut kn_buf)?;
            session.wan_rope_3d_dev(&cos_key, &sin_key, &rope.cos_half, &rope.sin_half, &mut qn_buf, seq, heads, hd)?;
            session.wan_rope_3d_dev(&cos_key, &sin_key, &rope.cos_half, &rope.sin_half, &mut kn_buf, seq, heads, hd)?;
            session.attn_bidirectional_dev(&qn_buf, &kn_buf, &v_buf, seq, heads, heads, hd, &mut attn_buf)?;
            session.linear_dev(&a1o, &blk.attn1.to_out, &attn_buf, seq, &mut out_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_out.0"), &attn_buf, seq, &mut out_buf, session)?;
            session.row_gate_residual_dev(&mut hidden, &out_buf, &s_gate_d, seq, dim)?;

            // 2. Cross-attention (NO gate): norm2(x) -> to_q -> qk norm -> wan_attn_cross(cached k, v) -> residual add.
            if let (Some(nw), Some(nb)) = (&blk.norm2_weight, &blk.norm2_bias) {
                let n2wk = format!("{pfx}.b{i}.n2.w");
                let n2bk = format!("{pfx}.b{i}.n2.b");
                session.layer_norm_affine_dev(&n2wk, nw, &n2bk, nb, &hidden, seq, dim, eps, &mut norm_buf)?;
            } else {
                session.layer_norm_no_affine_dev(&ones_key, &hidden, seq, dim, eps, &mut norm_buf)?;
            }
            let a2q = format!("{pfx}.b{i}.a2.q");
            let a2o = format!("{pfx}.b{i}.a2.o");
            let a2nq = format!("{pfx}.b{i}.a2.nq");
            session.linear_dev(&a2q, &blk.attn2.to_q, &norm_buf, seq, &mut q_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn2.to_q"), &norm_buf, seq, &mut q_buf, session)?;
            session.rms_norm_dev(&a2nq, &blk.attn2.norm_q, &q_buf, seq, dim, eps, &mut qn_buf)?;
            let (ck_buf, cv_buf) = &cross_kv.blocks[i];
            session.wan_attn_cross_dev(&qn_buf, ck_buf, cv_buf, seq, kv_len, heads, heads, hd, &mut attn_buf)?;
            session.linear_dev(&a2o, &blk.attn2.to_out, &attn_buf, seq, &mut out_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn2.to_out.0"), &attn_buf, seq, &mut out_buf, session)?;
            session.residual_add_dev(&mut hidden, &out_buf, seq * dim, 1.0)?;

            // 3. FFN: c_mod(norm3(x)) -> ffn_in -> gelu_tanh -> ffn_out -> c_gate residual.
            session.copy_f32_range(&mut s_shift_d, 0, &mod_all_d, base + 3 * dim, dim)?;
            session.copy_f32_range(&mut s_scale_d, 0, &mod_all_d, base + 4 * dim, dim)?;
            session.copy_f32_range(&mut s_gate_d, 0, &mod_all_d, base + 5 * dim, dim)?;
            if !session.norm_then_dev(
                crate::image_gen::ops::BlockNorm::Layer { ones_key: &ones_key },
                &hidden,
                crate::backend::NormThen::Modulate { scale: &s_scale_d, shift: Some(&s_shift_d) },
                seq,
                dim,
                eps,
                &mut mod_buf,
            )? {
                session.layer_norm_no_affine_dev(&ones_key, &hidden, seq, dim, eps, &mut norm_buf)?;
                session.adaln_modulate_dev(&mut mod_buf, &norm_buf, &s_scale_d, seq, dim)?;
                session.row_add_broadcast_dev(&mut mod_buf, &s_shift_d, seq, dim)?;
            }
            let fk1 = format!("{pfx}.b{i}.ffn.in");
            let fk2 = format!("{pfx}.b{i}.ffn.out");
            session.linear_dev(&fk1, &blk.ffn_in, &mod_buf, seq, &mut ffn_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.ffn.net.0.proj"), &mod_buf, seq, &mut ffn_buf, session)?;
            session.gelu_tanh_dev(&ffn_buf, seq * self.config.ffn_dim, &mut ffn_act)?;
            session.linear_dev(&fk2, &blk.ffn_out, &ffn_act, seq, &mut out_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.ffn.net.2"), &ffn_act, seq, &mut out_buf, session)?;
            session.row_gate_residual_dev(&mut hidden, &out_buf, &s_gate_d, seq, dim)?;
            if i == 0 {
                if let Some(sc) = step_cache.as_deref_mut() {
                    if sc.after_first_block(session, &hidden, sd, sd)? {
                        sc_reused = true;
                        break;
                    }
                }
            }
        }
        if let Some(sc) = step_cache {
            sc.finish(session, &mut hidden, sd, sc_reused)?;
        }

        // Output norm, modulation, projection & unpatchify.
        let out_base = n_blk * 6 * dim;
        session.copy_f32_range(&mut s_shift_d, 0, &mod_all_d, out_base, dim)?;
        session.copy_f32_range(&mut s_scale_d, 0, &mod_all_d, out_base + dim, dim)?;
        if !session.norm_then_dev(
            crate::image_gen::ops::BlockNorm::Layer { ones_key: &ones_key },
            &hidden,
            crate::backend::NormThen::Modulate { scale: &s_scale_d, shift: Some(&s_shift_d) },
            seq,
            dim,
            eps,
            &mut mod_buf,
        )? {
            session.layer_norm_no_affine_dev(&ones_key, &hidden, seq, dim, eps, &mut norm_buf)?;
            session.adaln_modulate_dev(&mut mod_buf, &norm_buf, &s_scale_d, seq, dim)?;
            session.row_add_broadcast_dev(&mut mod_buf, &s_shift_d, seq, dim)?;
        }
        session.free_buf(s_gate_d);
        session.free_buf(s_scale_d);
        session.free_buf(s_shift_d);
        session.free_buf(mod_all_d);

        let proj_dim = self.config.out_channels * self.config.patch_volume();
        let mut proj_buf = session.alloc_buf(seq * proj_dim)?;
        let kout = format!("{pfx}.proj_out");
        session.linear_dev(&kout, &self.proj_out, &mod_buf, seq, &mut proj_buf)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_dev("proj_out", &mod_buf, seq, &mut proj_buf, session)?;
        let proj_host = session.download_f32(&proj_buf, seq * proj_dim)?;

        for b in [
            proj_buf, ffn_act, ffn_buf, out_buf, attn_buf, kn_buf, qn_buf, v_buf, k_buf, q_buf,
            mod_buf, norm_buf, hidden,
        ] {
            session.free_buf(b);
        }
        let _ = f32_as_bytes(&[]);
        Ok(self.unpatchify_latents(&proj_host, t, h, w))
    }

    /// Reference pure-CPU FP32 forward pass (also accepts per-token `temb_override` for Wan2.2 TI2V).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cpu(
        &self,
        latents: &[f32],
        t: usize,
        h: usize,
        w: usize,
        timestep: f32,
        encoder_hidden: &[f32],
        kv_len: usize,
    ) -> Result<Vec<f32>, String> {
        let dim = self.config.dim();
        let heads = self.config.num_attention_heads;
        let hd = self.config.attention_head_dim;
        let eps = self.config.eps;
        let rope = compute_wan_rope_3d(&self.config, t, h, w)?;
        let seq = rope.tokens;

        let (temb, t_proj) = self.compute_timestep_cond(timestep)?;
        let te1 = self.text_embed_1.forward(encoder_hidden, kv_len)?;
        let te1_g: Vec<f32> = te1.into_iter().map(gelu_tanh).collect();
        let txt_emb = self.text_embed_2.forward(&te1_g, kv_len)?;

        let patches = self.patchify_latents(latents, t, h, w);
        let mut hidden = self.patch_embedding.forward(&patches, seq)?;

        let apply_rope = |x: &mut [f32]| {
            let half = hd / 2;
            for tok in 0..seq {
                for hh in 0..heads {
                    let base = (tok * heads + hh) * hd;
                    for i in 0..half {
                        let c = rope.cos_half[tok * half + i];
                        let s = rope.sin_half[tok * half + i];
                        let x0 = x[base + 2 * i];
                        let x1 = x[base + 2 * i + 1];
                        x[base + 2 * i] = x0 * c - x1 * s;
                        x[base + 2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
        };

        for blk in &self.blocks {
            let ss = &blk.scale_shift_table;
            let shift_msa: Vec<f32> = (0..dim).map(|c| ss[c] + t_proj[c]).collect();
            let scale_msa: Vec<f32> = (0..dim).map(|c| ss[dim + c] + t_proj[dim + c]).collect();
            let gate_msa: Vec<f32> = (0..dim).map(|c| ss[2 * dim + c] + t_proj[2 * dim + c]).collect();
            let c_shift: Vec<f32> = (0..dim).map(|c| ss[3 * dim + c] + t_proj[3 * dim + c]).collect();
            let c_scale: Vec<f32> = (0..dim).map(|c| ss[4 * dim + c] + t_proj[4 * dim + c]).collect();
            let c_gate: Vec<f32> = (0..dim).map(|c| ss[5 * dim + c] + t_proj[5 * dim + c]).collect();

            // Self-attention
            let mut x1 = layer_norm_no_affine(&hidden, seq, dim, eps);
            for r in 0..seq {
                for c in 0..dim {
                    x1[r * dim + c] = x1[r * dim + c] * (1.0 + scale_msa[c]) + shift_msa[c];
                }
            }
            let mut q = rms_norm(&blk.attn1.to_q.forward(&x1, seq)?, seq, dim, Some(&blk.attn1.norm_q), eps);
            let mut k = rms_norm(&blk.attn1.to_k.forward(&x1, seq)?, seq, dim, Some(&blk.attn1.norm_k), eps);
            let v = blk.attn1.to_v.forward(&x1, seq)?;
            apply_rope(&mut q);
            apply_rope(&mut k);
            let a1 = multihead_attention(&q, &k, &v, seq, heads, heads, hd, None, false);
            let o1 = blk.attn1.to_out.forward(&a1, seq)?;
            for r in 0..seq {
                for c in 0..dim {
                    hidden[r * dim + c] += o1[r * dim + c] * gate_msa[c];
                }
            }

            // Cross-attention (no gate)
            let x2 = match (&blk.norm2_weight, &blk.norm2_bias) {
                (Some(nw), Some(nb)) => layer_norm_affine(&hidden, seq, dim, nw, nb, eps),
                _ => layer_norm_no_affine(&hidden, seq, dim, eps),
            };
            let q2 = rms_norm(&blk.attn2.to_q.forward(&x2, seq)?, seq, dim, Some(&blk.attn2.norm_q), eps);
            let k2 = rms_norm(&blk.attn2.to_k.forward(&txt_emb, kv_len)?, kv_len, dim, Some(&blk.attn2.norm_k), eps);
            let v2 = blk.attn2.to_v.forward(&txt_emb, kv_len)?;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut a2 = vec![0.0f32; seq * dim];
            for qi in 0..seq {
                for hh in 0..heads {
                    let qv = &q2[(qi * heads + hh) * hd..(qi * heads + hh + 1) * hd];
                    let dst = &mut a2[(qi * heads + hh) * hd..(qi * heads + hh + 1) * hd];
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    for ki in 0..kv_len {
                        let kv = &k2[(ki * heads + hh) * hd..(ki * heads + hh + 1) * hd];
                        let sc = crate::image_gen::ops::dot_f32(qv, kv) * scale;
                        let vv = &v2[(ki * heads + hh) * hd..(ki * heads + hh + 1) * hd];
                        if sc > m {
                            let alpha = if m.is_finite() { (m - sc).exp() } else { 0.0 };
                            l = l * alpha + 1.0;
                            m = sc;
                            for (d, &val) in dst.iter_mut().zip(vv.iter()) {
                                *d = *d * alpha + val;
                            }
                        } else {
                            let p = (sc - m).exp();
                            l += p;
                            for (d, &val) in dst.iter_mut().zip(vv.iter()) {
                                *d += p * val;
                            }
                        }
                    }
                    let inv = 1.0 / l;
                    for d in dst.iter_mut() {
                        *d *= inv;
                    }
                }
            }
            let o2 = blk.attn2.to_out.forward(&a2, seq)?;
            for (d, &o) in hidden.iter_mut().zip(o2.iter()) {
                *d += o;
            }

            // FFN
            let mut x3 = layer_norm_no_affine(&hidden, seq, dim, eps);
            for r in 0..seq {
                for c in 0..dim {
                    x3[r * dim + c] = x3[r * dim + c] * (1.0 + c_scale[c]) + c_shift[c];
                }
            }
            let fh = blk.ffn_in.forward(&x3, seq)?;
            let fa: Vec<f32> = fh.into_iter().map(gelu_tanh).collect();
            let fo = blk.ffn_out.forward(&fa, seq)?;
            for r in 0..seq {
                for c in 0..dim {
                    hidden[r * dim + c] += fo[r * dim + c] * c_gate[c];
                }
            }
        }

        // Output norm + modulation + proj_out + unpatchify.
        let mut x_out = layer_norm_no_affine(&hidden, seq, dim, eps);
        for r in 0..seq {
            for c in 0..dim {
                let sh = self.scale_shift_table[c] + temb[c];
                let sc = self.scale_shift_table[dim + c] + temb[c];
                x_out[r * dim + c] = x_out[r * dim + c] * (1.0 + sc) + sh;
            }
        }
        let proj = self.proj_out.forward(&x_out, seq)?;
        Ok(self.unpatchify_latents(&proj, t, h, w))
    }

    /// Computes per-token `(temb [seq, dim], t_proj [seq, 6 * dim])` for Wan2.2 TI2V `expand_timesteps`,
    /// running `compute_timestep_cond` at most once per distinct timestep value (never once per token).
    fn compute_timestep_cond_expanded(&self, timesteps: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let seq = timesteps.len();
        let dim = self.config.dim();
        let mut unique: Vec<(u32, Vec<f32>, Vec<f32>)> = Vec::new();
        let mut temb = Vec::with_capacity(seq * dim);
        let mut t_proj = Vec::with_capacity(seq * 6 * dim);
        for &ts in timesteps {
            let bits = ts.to_bits();
            let pos = match unique.iter().position(|(b, _, _)| *b == bits) {
                Some(idx) => idx,
                None => {
                    let (te, tp) = self.compute_timestep_cond(ts)?;
                    unique.push((bits, te, tp));
                    unique.len() - 1
                }
            };
            temb.extend_from_slice(&unique[pos].1);
            t_proj.extend_from_slice(&unique[pos].2);
        }
        debug_assert_eq!(t_proj.len(), seq * 6 * dim);
        Ok((temb, t_proj))
    }

    /// Packs all `(n_blk * 6 + 2) * dim` modulation vectors for one timestep into `out`.
    fn push_packed_modulation(&self, temb: &[f32], t_proj: &[f32], out: &mut Vec<f32>) {
        let dim = self.config.dim();
        for blk in &self.blocks {
            let ss = &blk.scale_shift_table;
            for j in 0..6 {
                for c in 0..dim {
                    out.push(ss[j * dim + c] + t_proj[j * dim + c]);
                }
            }
        }
        for c in 0..dim {
            out.push(self.scale_shift_table[c] + temb[c]);
        }
        for c in 0..dim {
            out.push(self.scale_shift_table[dim + c] + temb[c]);
        }
    }

    /// Reference pure-CPU FP32 forward pass with per-token timesteps (`[seq]`, Wan2.2 TI2V).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cpu_expanded(
        &self,
        latents: &[f32],
        t: usize,
        h: usize,
        w: usize,
        timesteps: &[f32],
        encoder_hidden: &[f32],
        kv_len: usize,
    ) -> Result<Vec<f32>, String> {
        let dim = self.config.dim();
        let heads = self.config.num_attention_heads;
        let hd = self.config.attention_head_dim;
        let eps = self.config.eps;
        let rope = compute_wan_rope_3d(&self.config, t, h, w)?;
        let seq = rope.tokens;
        if timesteps.len() != seq {
            return Err(format!(
                "expand_timesteps: expected {seq} timesteps, got {}",
                timesteps.len()
            ));
        }

        let (temb, t_proj) = self.compute_timestep_cond_expanded(timesteps)?;
        let te1 = self.text_embed_1.forward(encoder_hidden, kv_len)?;
        let te1_g: Vec<f32> = te1.into_iter().map(gelu_tanh).collect();
        let txt_emb = self.text_embed_2.forward(&te1_g, kv_len)?;

        let patches = self.patchify_latents(latents, t, h, w);
        let mut hidden = self.patch_embedding.forward(&patches, seq)?;

        let apply_rope = |x: &mut [f32]| {
            let half = hd / 2;
            for tok in 0..seq {
                for hh in 0..heads {
                    let base = (tok * heads + hh) * hd;
                    for i in 0..half {
                        let c = rope.cos_half[tok * half + i];
                        let s = rope.sin_half[tok * half + i];
                        let x0 = x[base + 2 * i];
                        let x1 = x[base + 2 * i + 1];
                        x[base + 2 * i] = x0 * c - x1 * s;
                        x[base + 2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
        };

        for blk in &self.blocks {
            let ss = &blk.scale_shift_table;
            // Self-attention
            let mut x1 = layer_norm_no_affine(&hidden, seq, dim, eps);
            for r in 0..seq {
                let tp = &t_proj[r * 6 * dim..];
                for c in 0..dim {
                    let sh = ss[c] + tp[c];
                    let sc = ss[dim + c] + tp[dim + c];
                    x1[r * dim + c] = x1[r * dim + c] * (1.0 + sc) + sh;
                }
            }
            let mut q = rms_norm(&blk.attn1.to_q.forward(&x1, seq)?, seq, dim, Some(&blk.attn1.norm_q), eps);
            let mut k = rms_norm(&blk.attn1.to_k.forward(&x1, seq)?, seq, dim, Some(&blk.attn1.norm_k), eps);
            let v = blk.attn1.to_v.forward(&x1, seq)?;
            apply_rope(&mut q);
            apply_rope(&mut k);
            let a1 = multihead_attention(&q, &k, &v, seq, heads, heads, hd, None, false);
            let o1 = blk.attn1.to_out.forward(&a1, seq)?;
            for r in 0..seq {
                let tp = &t_proj[r * 6 * dim..];
                for c in 0..dim {
                    hidden[r * dim + c] += o1[r * dim + c] * (ss[2 * dim + c] + tp[2 * dim + c]);
                }
            }

            // Cross-attention (no gate)
            let x2 = match (&blk.norm2_weight, &blk.norm2_bias) {
                (Some(nw), Some(nb)) => layer_norm_affine(&hidden, seq, dim, nw, nb, eps),
                _ => layer_norm_no_affine(&hidden, seq, dim, eps),
            };
            let q2 = rms_norm(&blk.attn2.to_q.forward(&x2, seq)?, seq, dim, Some(&blk.attn2.norm_q), eps);
            let k2 = rms_norm(&blk.attn2.to_k.forward(&txt_emb, kv_len)?, kv_len, dim, Some(&blk.attn2.norm_k), eps);
            let v2 = blk.attn2.to_v.forward(&txt_emb, kv_len)?;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut a2 = vec![0.0f32; seq * dim];
            for qi in 0..seq {
                for hh in 0..heads {
                    let qv = &q2[(qi * heads + hh) * hd..(qi * heads + hh + 1) * hd];
                    let dst = &mut a2[(qi * heads + hh) * hd..(qi * heads + hh + 1) * hd];
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    for ki in 0..kv_len {
                        let kv = &k2[(ki * heads + hh) * hd..(ki * heads + hh + 1) * hd];
                        let sc = crate::image_gen::ops::dot_f32(qv, kv) * scale;
                        let vv = &v2[(ki * heads + hh) * hd..(ki * heads + hh + 1) * hd];
                        if sc > m {
                            let alpha = if m.is_finite() { (m - sc).exp() } else { 0.0 };
                            l = l * alpha + 1.0;
                            m = sc;
                            for (d, &val) in dst.iter_mut().zip(vv.iter()) {
                                *d = *d * alpha + val;
                            }
                        } else {
                            let p = (sc - m).exp();
                            l += p;
                            for (d, &val) in dst.iter_mut().zip(vv.iter()) {
                                *d += p * val;
                            }
                        }
                    }
                    let inv = 1.0 / l;
                    for d in dst.iter_mut() {
                        *d *= inv;
                    }
                }
            }
            let o2 = blk.attn2.to_out.forward(&a2, seq)?;
            for (d, &o) in hidden.iter_mut().zip(o2.iter()) {
                *d += o;
            }

            // FFN
            let mut x3 = layer_norm_no_affine(&hidden, seq, dim, eps);
            for r in 0..seq {
                let tp = &t_proj[r * 6 * dim..];
                for c in 0..dim {
                    let sh = ss[3 * dim + c] + tp[3 * dim + c];
                    let sc = ss[4 * dim + c] + tp[4 * dim + c];
                    x3[r * dim + c] = x3[r * dim + c] * (1.0 + sc) + sh;
                }
            }
            let fh = blk.ffn_in.forward(&x3, seq)?;
            let fa: Vec<f32> = fh.into_iter().map(gelu_tanh).collect();
            let fo = blk.ffn_out.forward(&fa, seq)?;
            for r in 0..seq {
                let tp = &t_proj[r * 6 * dim..];
                for c in 0..dim {
                    hidden[r * dim + c] += fo[r * dim + c] * (ss[5 * dim + c] + tp[5 * dim + c]);
                }
            }
        }

        // Output norm + per-token modulation + proj_out + unpatchify.
        let mut x_out = layer_norm_no_affine(&hidden, seq, dim, eps);
        for r in 0..seq {
            let te = &temb[r * dim..];
            for c in 0..dim {
                let sh = self.scale_shift_table[c] + te[c];
                let sc = self.scale_shift_table[dim + c] + te[c];
                x_out[r * dim + c] = x_out[r * dim + c] * (1.0 + sc) + sh;
            }
        }
        let proj = self.proj_out.forward(&x_out, seq)?;
        Ok(self.unpatchify_latents(&proj, t, h, w))
    }

    /// Device-resident forward pass with per-token timesteps (`expand_timesteps`, Wan2.2 TI2V).
    ///
    /// Deduplicates timesteps into contiguous runs (at most 2 for I2V: pinned frame 0 at `t = 0` and
    /// the remaining frames at `t = ts`). Uploads ONE packed modulation vector of size
    /// `unique_ts * (n_blk * 6 + 2) * dim` floats (completely independent of token count `seq` —
    /// `4.47 MB` instead of `61 GB` at `1280x704x121`) and applies it via `DeviceBuffer::slice`
    /// views with `norm_then_dev` and `row_gate_residual_dev`.
    /// When all timesteps are equal (no pinned frame), delegates directly to `forward_dev_with_cached_kv`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_dev_expanded_with_cached_kv(
        &self,
        session: &mut BackendSession<'_>,
        latents: &[f32],
        t: usize,
        h: usize,
        w: usize,
        timesteps: &[f32],
        rope: &WanRopeTables,
        cross_kv: &WanCrossKvCache,
        mut step_cache: Option<&mut crate::image_gen::step_cache::StepCache>,
    ) -> Result<Vec<f32>, String> {
        let dim = self.config.dim();
        let heads = self.config.num_attention_heads;
        let hd = self.config.attention_head_dim;
        let eps = self.config.eps;
        let seq = rope.tokens;
        let kv_len = cross_kv.kv_len;
        let pfx = &self.prefix;
        if timesteps.len() != seq {
            return Err(format!(
                "expand_timesteps: expected {seq} timesteps, got {}",
                timesteps.len()
            ));
        }

        // Deduplicate distinct timesteps and group contiguous equal-timestep runs.
        let mut unique_ts: Vec<f32> = Vec::new();
        let mut runs: Vec<(usize, usize, usize)> = Vec::new(); // (start_row, end_row, unique_idx)
        for (row, &ts) in timesteps.iter().enumerate() {
            let bits = ts.to_bits();
            let ti = match unique_ts.iter().position(|u| u.to_bits() == bits) {
                Some(idx) => idx,
                None => {
                    unique_ts.push(ts);
                    unique_ts.len() - 1
                }
            };
            if let Some(last) = runs.last_mut() {
                if last.2 == ti {
                    last.1 = row + 1;
                    continue;
                }
            }
            runs.push((row, row + 1, ti));
        }
        if unique_ts.len() == 1 {
            return self.forward_dev_with_cached_kv(
                session,
                latents,
                t,
                h,
                w,
                unique_ts[0],
                rope,
                cross_kv,
                step_cache,
            );
        }

        let n_blk = self.blocks.len();
        let stride_ts = (n_blk * 6 + 2) * dim;
        let mut mod_packed = Vec::with_capacity(unique_ts.len() * stride_ts);
        for &ts in &unique_ts {
            let (temb, t_proj) = self.compute_timestep_cond(ts)?;
            self.push_packed_modulation(&temb, &t_proj, &mut mod_packed);
        }

        let patches = self.patchify_latents(latents, t, h, w);
        let patches_dev = session.upload_new(&patches)?;
        let mod_all_d = session.upload_new(&mod_packed)?;
        let mut s_shift_d = session.alloc_buf(dim)?;
        let mut s_scale_d = session.alloc_buf(dim)?;
        let mut s_gate_d = session.alloc_buf(dim)?;

        let sd = seq * dim;
        let mut hidden = session.alloc_buf(sd)?;
        let kp = format!("{pfx}.patch_emb");
        session.linear_dev(&kp, &self.patch_embedding, &patches_dev, seq, &mut hidden)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_dev("patch_embedding", &patches_dev, seq, &mut hidden, session)?;
        session.free_buf(patches_dev);

        let ones_key = format!("{pfx}.ones_{dim}");
        let mut norm_buf = session.alloc_buf(sd)?;
        let mod_buf = session.alloc_buf(sd)?;
        let mut q_buf = session.alloc_buf(sd)?;
        let mut k_buf = session.alloc_buf(sd)?;
        let mut v_buf = session.alloc_buf(sd)?;
        let mut qn_buf = session.alloc_buf(sd)?;
        let mut kn_buf = session.alloc_buf(sd)?;
        let mut attn_buf = session.alloc_buf(sd)?;
        let mut out_buf = session.alloc_buf(sd)?;
        let mut ffn_buf = session.alloc_buf(seq * self.config.ffn_dim)?;
        let mut ffn_act = session.alloc_buf(seq * self.config.ffn_dim)?;

        let cos_key = format!("{}.cos", rope.key);
        let sin_key = format!("{}.sin", rope.key);
        let row_bytes = dim * 4;

        let mut sc_reused = false;
        for (i, blk) in self.blocks.iter().enumerate() {
            if i == 0 {
                if let Some(sc) = step_cache.as_deref_mut() {
                    sc.before_first_block(session, &hidden, sd)?;
                }
            }
            // 1. Self-attention: per-run norm + modulate via DeviceBuffer::slice views.
            for &(r0, r1, ti) in &runs {
                let len = r1 - r0;
                let base = ti * stride_ts + i * 6 * dim;
                session.copy_f32_range(&mut s_shift_d, 0, &mod_all_d, base, dim)?;
                session.copy_f32_range(&mut s_scale_d, 0, &mod_all_d, base + dim, dim)?;
                let h_r = hidden.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                let mut m_r = mod_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                if !session.norm_then_dev(
                    crate::image_gen::ops::BlockNorm::Layer { ones_key: &ones_key },
                    &h_r,
                    crate::backend::NormThen::Modulate { scale: &s_scale_d, shift: Some(&s_shift_d) },
                    len,
                    dim,
                    eps,
                    &mut m_r,
                )? {
                    let mut n_r = norm_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                    session.layer_norm_no_affine_dev(&ones_key, &h_r, len, dim, eps, &mut n_r)?;
                    session.adaln_modulate_dev(&mut m_r, &n_r, &s_scale_d, len, dim)?;
                    session.row_add_broadcast_dev(&mut m_r, &s_shift_d, len, dim)?;
                }
            }

            let a1q = format!("{pfx}.b{i}.a1.q");
            let a1k = format!("{pfx}.b{i}.a1.k");
            let a1v = format!("{pfx}.b{i}.a1.v");
            let a1o = format!("{pfx}.b{i}.a1.o");
            let a1nq = format!("{pfx}.b{i}.a1.nq");
            let a1nk = format!("{pfx}.b{i}.a1.nk");
            session.linear_group_dev(
                &mod_buf,
                seq,
                &mut [
                    (a1q.as_str(), &blk.attn1.to_q, &mut q_buf),
                    (a1k.as_str(), &blk.attn1.to_k, &mut k_buf),
                    (a1v.as_str(), &blk.attn1.to_v, &mut v_buf),
                ],
            )?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_q"), &mod_buf, seq, &mut q_buf, session)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_k"), &mod_buf, seq, &mut k_buf, session)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_v"), &mod_buf, seq, &mut v_buf, session)?;
            session.rms_norm_dev(&a1nq, &blk.attn1.norm_q, &q_buf, seq, dim, eps, &mut qn_buf)?;
            session.rms_norm_dev(&a1nk, &blk.attn1.norm_k, &k_buf, seq, dim, eps, &mut kn_buf)?;
            session.wan_rope_3d_dev(&cos_key, &sin_key, &rope.cos_half, &rope.sin_half, &mut qn_buf, seq, heads, hd)?;
            session.wan_rope_3d_dev(&cos_key, &sin_key, &rope.cos_half, &rope.sin_half, &mut kn_buf, seq, heads, hd)?;
            session.attn_bidirectional_dev(&qn_buf, &kn_buf, &v_buf, seq, heads, heads, hd, &mut attn_buf)?;
            session.linear_dev(&a1o, &blk.attn1.to_out, &attn_buf, seq, &mut out_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn1.to_out.0"), &attn_buf, seq, &mut out_buf, session)?;
            for &(r0, r1, ti) in &runs {
                let len = r1 - r0;
                let base = ti * stride_ts + i * 6 * dim;
                session.copy_f32_range(&mut s_gate_d, 0, &mod_all_d, base + 2 * dim, dim)?;
                let mut h_r = hidden.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                let o_r = out_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                session.row_gate_residual_dev(&mut h_r, &o_r, &s_gate_d, len, dim)?;
            }

            // 2. Cross-attention (no gate).
            if let (Some(nw), Some(nb)) = (&blk.norm2_weight, &blk.norm2_bias) {
                let n2wk = format!("{pfx}.b{i}.n2.w");
                let n2bk = format!("{pfx}.b{i}.n2.b");
                session.layer_norm_affine_dev(&n2wk, nw, &n2bk, nb, &hidden, seq, dim, eps, &mut norm_buf)?;
            } else {
                session.layer_norm_no_affine_dev(&ones_key, &hidden, seq, dim, eps, &mut norm_buf)?;
            }
            let a2q = format!("{pfx}.b{i}.a2.q");
            let a2o = format!("{pfx}.b{i}.a2.o");
            let a2nq = format!("{pfx}.b{i}.a2.nq");
            session.linear_dev(&a2q, &blk.attn2.to_q, &norm_buf, seq, &mut q_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn2.to_q"), &norm_buf, seq, &mut q_buf, session)?;
            session.rms_norm_dev(&a2nq, &blk.attn2.norm_q, &q_buf, seq, dim, eps, &mut qn_buf)?;
            let (ck_buf, cv_buf) = &cross_kv.blocks[i];
            session.wan_attn_cross_dev(&qn_buf, ck_buf, cv_buf, seq, kv_len, heads, heads, hd, &mut attn_buf)?;
            session.linear_dev(&a2o, &blk.attn2.to_out, &attn_buf, seq, &mut out_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.attn2.to_out.0"), &attn_buf, seq, &mut out_buf, session)?;
            session.residual_add_dev(&mut hidden, &out_buf, sd, 1.0)?;

            // 3. FFN: per-run norm + modulate + plain gate residual.
            for &(r0, r1, ti) in &runs {
                let len = r1 - r0;
                let base = ti * stride_ts + i * 6 * dim;
                session.copy_f32_range(&mut s_shift_d, 0, &mod_all_d, base + 3 * dim, dim)?;
                session.copy_f32_range(&mut s_scale_d, 0, &mod_all_d, base + 4 * dim, dim)?;
                let h_r = hidden.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                let mut m_r = mod_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                if !session.norm_then_dev(
                    crate::image_gen::ops::BlockNorm::Layer { ones_key: &ones_key },
                    &h_r,
                    crate::backend::NormThen::Modulate { scale: &s_scale_d, shift: Some(&s_shift_d) },
                    len,
                    dim,
                    eps,
                    &mut m_r,
                )? {
                    let mut n_r = norm_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                    session.layer_norm_no_affine_dev(&ones_key, &h_r, len, dim, eps, &mut n_r)?;
                    session.adaln_modulate_dev(&mut m_r, &n_r, &s_scale_d, len, dim)?;
                    session.row_add_broadcast_dev(&mut m_r, &s_shift_d, len, dim)?;
                }
            }
            let fk1 = format!("{pfx}.b{i}.ffn.in");
            let fk2 = format!("{pfx}.b{i}.ffn.out");
            session.linear_dev(&fk1, &blk.ffn_in, &mod_buf, seq, &mut ffn_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.ffn.net.0.proj"), &mod_buf, seq, &mut ffn_buf, session)?;
            session.gelu_tanh_dev(&ffn_buf, seq * self.config.ffn_dim, &mut ffn_act)?;
            session.linear_dev(&fk2, &blk.ffn_out, &ffn_act, seq, &mut out_buf)?;
            crate::video_gen::wan_lora::apply_active_wan_lora_dev(&format!("blocks.{i}.ffn.net.2"), &ffn_act, seq, &mut out_buf, session)?;
            for &(r0, r1, ti) in &runs {
                let len = r1 - r0;
                let base = ti * stride_ts + i * 6 * dim;
                session.copy_f32_range(&mut s_gate_d, 0, &mod_all_d, base + 5 * dim, dim)?;
                let mut h_r = hidden.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                let o_r = out_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                session.row_gate_residual_dev(&mut h_r, &o_r, &s_gate_d, len, dim)?;
            }
            if i == 0 {
                if let Some(sc) = step_cache.as_deref_mut() {
                    if sc.after_first_block(session, &hidden, sd, sd)? {
                        sc_reused = true;
                        break;
                    }
                }
            }
        }
        if let Some(sc) = step_cache {
            sc.finish(session, &mut hidden, sd, sc_reused)?;
        }

        // Output norm + per-run modulation + proj_out + unpatchify.
        for &(r0, r1, ti) in &runs {
            let len = r1 - r0;
            let out_base = ti * stride_ts + n_blk * 6 * dim;
            session.copy_f32_range(&mut s_shift_d, 0, &mod_all_d, out_base, dim)?;
            session.copy_f32_range(&mut s_scale_d, 0, &mod_all_d, out_base + dim, dim)?;
            let h_r = hidden.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
            let mut m_r = mod_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
            if !session.norm_then_dev(
                crate::image_gen::ops::BlockNorm::Layer { ones_key: &ones_key },
                &h_r,
                crate::backend::NormThen::Modulate { scale: &s_scale_d, shift: Some(&s_shift_d) },
                len,
                dim,
                eps,
                &mut m_r,
            )? {
                let mut n_r = norm_buf.slice(r0 * row_bytes, len * row_bytes).map_err(|e| e.to_string())?;
                session.layer_norm_no_affine_dev(&ones_key, &h_r, len, dim, eps, &mut n_r)?;
                session.adaln_modulate_dev(&mut m_r, &n_r, &s_scale_d, len, dim)?;
                session.row_add_broadcast_dev(&mut m_r, &s_shift_d, len, dim)?;
            }
        }
        session.free_buf(s_gate_d);
        session.free_buf(s_scale_d);
        session.free_buf(s_shift_d);
        session.free_buf(mod_all_d);

        let proj_dim = self.config.out_channels * self.config.patch_volume();
        let mut proj_buf = session.alloc_buf(seq * proj_dim)?;
        let kout = format!("{pfx}.proj_out");
        session.linear_dev(&kout, &self.proj_out, &mod_buf, seq, &mut proj_buf)?;
        crate::video_gen::wan_lora::apply_active_wan_lora_dev("proj_out", &mod_buf, seq, &mut proj_buf, session)?;
        let proj_host = session.download_f32(&proj_buf, seq * proj_dim)?;

        for b in [
            proj_buf, ffn_act, ffn_buf, out_buf, attn_buf, kn_buf, qn_buf, v_buf, k_buf, q_buf,
            mod_buf, norm_buf, hidden,
        ] {
            session.free_buf(b);
        }
        Ok(self.unpatchify_latents(&proj_host, t, h, w))
    }
}
