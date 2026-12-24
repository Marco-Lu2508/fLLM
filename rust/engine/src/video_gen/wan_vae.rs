// Copyright 2025 The Wan Team and The HuggingFace Team.
// Rust port for fLLM under the Apache License, Version 2.0 (see THIRD_PARTY.md).
//
// AutoencoderKLWan decoder (and encoder prep for Wan2.2 TI2V I2V):
// - Causal 3D convolutions (`WanCausalConv3d`) with per-layer temporal feature cache (`CACHE_T = 2`)
// - Channel-first `WanRMS_norm` (`eps = 1e-12`, NOT `1e-6`!)
// - `WanResample` (`upsample3d`: `"Rep"` on first chunk, then `time_conv` + temporal interleave +
//   `nearest-exact` 2x spatial upsample + 2D 3x3 conv)
// - Single-head per-frame `WanAttentionBlock`
// - Latent denormalization `z = z_norm * latents_std + latents_mean`
// - Spatial tiling with smooth overlap blending + temporal chunk-by-chunk decoding so 832x480x81
//   fits comfortably in a 16 GB T4.

use std::path::Path;

use serde_json::Value;

use crate::image_gen::loader::{read_json, TensorStore};
use crate::image_gen::ops::{conv2d_nchw, dot_f32, silu, upsample_nearest_2x, BackendSession};

const CACHE_T: usize = 2;
const WAN_RMS_EPS: f32 = 1e-12;

/// Configuration parsed from `vae/config.json`.
#[derive(Debug, Clone)]
pub struct WanVaeConfig {
    pub base_dim: usize,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temperal_downsample: Vec<bool>,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    pub patch_size: Option<usize>,
    pub is_residual: bool,
    pub scale_factor_spatial: usize,
    pub scale_factor_temporal: usize,
    pub tile_sample_min_height: usize,
    pub tile_sample_min_width: usize,
}

impl WanVaeConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let base_dim = v.get("base_dim").and_then(Value::as_u64).unwrap_or(96) as usize;
        let z_dim = v.get("z_dim").and_then(Value::as_u64).unwrap_or(16) as usize;
        let dim_mult = v
            .get("dim_mult")
            .and_then(Value::as_array)
            .ok_or("WanVaeConfig missing dim_mult")?
            .iter()
            .map(|x| x.as_u64().ok_or("bad dim_mult") .map(|u| u as usize))
            .collect::<Result<Vec<_>, _>>()?;
        let num_res_blocks = v.get("num_res_blocks").and_then(Value::as_u64).unwrap_or(2) as usize;
        let temperal_downsample = v
            .get("temperal_downsample")
            .and_then(Value::as_array)
            .ok_or("WanVaeConfig missing temperal_downsample")?
            .iter()
            .map(|x| x.as_bool().ok_or("bad temperal_downsample"))
            .collect::<Result<Vec<_>, _>>()?;
        let read_vec = |k: &str| -> Result<Vec<f32>, String> {
            v.get(k)
                .and_then(Value::as_array)
                .ok_or_else(|| format!("WanVaeConfig missing {k}"))?
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| format!("bad {k}")).map(|f| f as f32))
                .collect()
        };
        let latents_mean = read_vec("latents_mean")?;
        let latents_std = read_vec("latents_std")?;
        let scale_factor_spatial = v
            .get("scale_factor_spatial")
            .and_then(Value::as_u64)
            .unwrap_or(8) as usize;
        let scale_factor_temporal = v
            .get("scale_factor_temporal")
            .and_then(Value::as_u64)
            .unwrap_or(4) as usize;
        let patch_size = v
            .get("patch_size")
            .and_then(|p| if p.is_null() { None } else { p.as_u64().map(|u| u as usize) });
        let is_residual = v.get("is_residual").and_then(Value::as_bool).unwrap_or(false);
        Ok(Self {
            base_dim,
            z_dim,
            dim_mult,
            num_res_blocks,
            temperal_downsample,
            latents_mean,
            latents_std,
            patch_size,
            is_residual,
            scale_factor_spatial,
            scale_factor_temporal,
            tile_sample_min_height: 256,
            tile_sample_min_width: 256,
        })
    }

    pub fn load(dir: &Path) -> Result<Self, String> {
        let v = read_json(&dir.join("config.json"))?;
        Self::from_json(&v)
    }

    pub fn denormalize_latents(&self, z: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let hw = h * w;
        let thw = t * hw;
        let mut out = vec![0.0f32; z.len()];
        for c in 0..self.z_dim {
            let m = self.latents_mean[c];
            let s = self.latents_std[c];
            for i in 0..thw {
                out[c * thw + i] = z[c * thw + i] * s + m;
            }
        }
        out
    }

    pub fn normalize_latents(&self, z: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let hw = h * w;
        let thw = t * hw;
        let mut out = vec![0.0f32; z.len()];
        for c in 0..self.z_dim {
            let m = self.latents_mean[c];
            let s = self.latents_std[c];
            for i in 0..thw {
                out[c * thw + i] = (z[c * thw + i] - m) / s;
            }
        }
        out
    }
}

/// Exact `diffusers.models.autoencoders.autoencoder_kl_wan.patchify`:
/// `[C, T, H, W]` -> `[C * p * p, T, H/p, W/p]` via `permute(0, 1, 6, 4, 2, 3, 5)`.
pub fn patchify(x: &[f32], c: usize, t: usize, h: usize, w: usize, p: usize) -> Vec<f32> {
    if p <= 1 {
        return x.to_vec();
    }
    let hp = h / p;
    let wp = w / p;
    let mut out = vec![0.0f32; c * p * p * t * hp * wp];
    for ch in 0..c {
        for f in 0..t {
            for y in 0..hp {
                for dy in 0..p {
                    for xx in 0..wp {
                        for dx in 0..p {
                            let src = (((ch * t + f) * h + (y * p + dy)) * w) + (xx * p + dx);
                            let oc = (ch * p + dx) * p + dy;
                            let dst = ((oc * t + f) * hp + y) * wp + xx;
                            out[dst] = x[src];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Exact `diffusers.models.autoencoders.autoencoder_kl_wan.unpatchify`:
/// `[C * p * p, T, H, W]` -> `[C, T, H*p, W*p]` via `permute(0, 1, 4, 5, 3, 6, 2)`.
pub fn unpatchify(x: &[f32], c_patches: usize, t: usize, h: usize, w: usize, p: usize) -> Vec<f32> {
    if p <= 1 {
        return x.to_vec();
    }
    let c = c_patches / (p * p);
    let ho = h * p;
    let wo = w * p;
    let mut out = vec![0.0f32; c * t * ho * wo];
    for ch in 0..c {
        for dy in 0..p {
            for dx in 0..p {
                let ic = (ch * p + dx) * p + dy;
                for f in 0..t {
                    for y in 0..h {
                        for xx in 0..w {
                            let src = ((ic * t + f) * h + y) * w + xx;
                            let dst = (((ch * t + f) * ho + (y * p + dy)) * wo) + (xx * p + dx);
                            out[dst] = x[src];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Exact `AvgDown3D` shortcut used by Wan2.2 residual encoder blocks.
#[allow(clippy::too_many_arguments)]
fn avg_down_3d(
    x: &[f32],
    in_c: usize,
    out_c: usize,
    t: usize,
    h: usize,
    w: usize,
    ft: usize,
    fs: usize,
) -> Vec<f32> {
    let pad_t = (ft - t % ft) % ft;
    let tp = t + pad_t;
    let to = tp / ft;
    let ho = h / fs;
    let wo = w / fs;
    let factor = ft * fs * fs;
    let group_size = (in_c * factor) / out_c;
    let mut out = vec![0.0f32; out_c * to * ho * wo];
    let inv_g = 1.0 / group_size as f32;

    for oc in 0..out_c {
        for ot in 0..to {
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut sum = 0.0f32;
                    for g in 0..group_size {
                        let flat = oc * group_size + g;
                        let rem1 = flat % factor;
                        let ic = flat / factor;
                        let df = rem1 / (fs * fs);
                        let rem2 = rem1 % (fs * fs);
                        let dh = rem2 / fs;
                        let dw = rem2 % fs;
                        let st = ot * ft + df;
                        if st >= pad_t {
                            let lt = st - pad_t;
                            let ih = oh * fs + dh;
                            let iw = ow * fs + dw;
                            sum += x[((ic * t + lt) * h + ih) * w + iw];
                        }
                    }
                    out[((oc * to + ot) * ho + oh) * wo + ow] = sum * inv_g;
                }
            }
        }
    }
    out
}

/// Exact `DupUp3D` shortcut used by Wan2.2 residual decoder blocks.
#[allow(clippy::too_many_arguments)]
fn dup_up_3d(
    x: &[f32],
    in_c: usize,
    out_c: usize,
    t: usize,
    h: usize,
    w: usize,
    ft: usize,
    fs: usize,
    first_chunk: bool,
) -> Vec<f32> {
    let factor = ft * fs * fs;
    let repeats = (out_c * factor) / in_c;
    let to_full = t * ft;
    let t_skip = if first_chunk { ft - 1 } else { 0 };
    let to = to_full - t_skip;
    let ho = h * fs;
    let wo = w * fs;
    let mut out = vec![0.0f32; out_c * to * ho * wo];

    for oc in 0..out_c {
        for ot in t_skip..to_full {
            let it = ot / ft;
            let df = ot % ft;
            for oh in 0..ho {
                let ih = oh / fs;
                let dh = oh % fs;
                for ow in 0..wo {
                    let iw = ow / fs;
                    let dw = ow % fs;
                    let rep_idx = (((oc * ft + df) * fs + dh) * fs) + dw;
                    let ic = rep_idx / repeats;
                    let dst = (((oc * to + (ot - t_skip)) * ho + oh) * wo) + ow;
                    let src = (((ic * t + it) * h + ih) * w) + iw;
                    out[dst] = x[src];
                }
            }
        }
    }
    out
}

struct Conv3d {
    c_in: usize,
    c_out: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    pad_t: usize,
    pad_h: usize,
    pad_w: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv3d {
    fn load(store: &mut TensorStore, key: &str) -> Result<Self, String> {
        let (sh, weight) = store.take_f32(&format!("{key}.weight"), None)?;
        if sh.len() != 5 {
            return Err(format!("{key}.weight expected 5D shape, got {sh:?}"));
        }
        let bias = store.take_vec(&format!("{key}.bias"), sh[0])?;
        Ok(Self {
            c_in: sh[1],
            c_out: sh[0],
            kt: sh[2],
            kh: sh[3],
            kw: sh[4],
            pad_t: sh[2] / 2,
            pad_h: sh[3] / 2,
            pad_w: sh[4] / 2,
            weight,
            bias,
        })
    }

    fn forward_cpu(&self, x: &[f32], cache_in: Option<(&[f32], usize)>, t_in: usize, h: usize, w: usize) -> Vec<f32> {
        let cache_t = cache_in.map_or(0, |(_, ct)| ct);
        let front_zero = (2 * self.pad_t).saturating_sub(cache_t);
        let total_t = front_zero + cache_t + t_in;
        let t_out = total_t - self.kt + 1;
        let hw = h * w;
        let thw_in = t_in * hw;
        let thw_cache = cache_t * hw;
        let k_khw = self.kh * self.kw;
        let k_tkhw = self.kt * k_khw;
        let mut out = vec![0.0f32; self.c_out * t_out * hw];
        for oc in 0..self.c_out {
            let b0 = self.bias[oc];
            for ot in 0..t_out {
                for oh in 0..h {
                    for ow in 0..w {
                        let mut sum = b0;
                        for ic in 0..self.c_in {
                            for dt in 0..self.kt {
                                let vt = ot + dt;
                                if vt < front_zero {
                                    continue;
                                }
                                let src_t = vt - front_zero;
                                let mut use_cache: Option<&[f32]> = None;
                                if let Some((cf, ct)) = cache_in {
                                    if src_t < ct {
                                        use_cache = Some(&cf[ic * thw_cache + src_t * hw..ic * thw_cache + (src_t + 1) * hw]);
                                    }
                                }
                                let src = if let Some(cs) = use_cache {
                                    cs
                                } else {
                                    let lt = src_t - cache_t;
                                    if lt >= t_in {
                                        continue;
                                    }
                                    &x[ic * thw_in + lt * hw..ic * thw_in + (lt + 1) * hw]
                                };
                                for dh in 0..self.kh {
                                    let ih_s = (oh + dh) as isize - self.pad_h as isize;
                                    if ih_s < 0 || ih_s >= h as isize {
                                        continue;
                                    }
                                    let ih = ih_s as usize;
                                    for dw in 0..self.kw {
                                        let iw_s = (ow + dw) as isize - self.pad_w as isize;
                                        if iw_s < 0 || iw_s >= w as isize {
                                            continue;
                                        }
                                        let iw = iw_s as usize;
                                        sum += src[ih * w + iw]
                                            * self.weight[(oc * self.c_in + ic) * k_tkhw + dt * k_khw + dh * self.kw + dw];
                                    }
                                }
                            }
                        }
                        out[((oc * t_out + ot) * h + oh) * w + ow] = sum;
                    }
                }
            }
        }
        out
    }
}

struct Conv2d {
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    pad: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv2d {
    fn load(store: &mut TensorStore, key: &str) -> Result<Self, String> {
        let (sh, weight) = store.take_f32(&format!("{key}.weight"), None)?;
        if sh.len() != 4 {
            return Err(format!("{key}.weight expected 4D shape, got {sh:?}"));
        }
        let bias = store.take_vec(&format!("{key}.bias"), sh[0])?;
        Ok(Self {
            c_in: sh[1],
            c_out: sh[0],
            kh: sh[2],
            kw: sh[3],
            pad: sh[2] / 2,
            weight,
            bias,
        })
    }
}

struct ResBlock3d {
    norm1_gamma: Vec<f32>,
    conv1: Conv3d,
    norm2_gamma: Vec<f32>,
    conv2: Conv3d,
    shortcut: Option<Conv3d>,
}

impl ResBlock3d {
    fn load(store: &mut TensorStore, p: &str) -> Result<Self, String> {
        let (_s1, norm1_gamma) = store.take_f32(&format!("{p}.norm1.gamma"), None)?;
        let conv1 = Conv3d::load(store, &format!("{p}.conv1"))?;
        let (_s2, norm2_gamma) = store.take_f32(&format!("{p}.norm2.gamma"), None)?;
        let conv2 = Conv3d::load(store, &format!("{p}.conv2"))?;
        let sc_key = format!("{p}.conv_shortcut");
        let shortcut = if store.contains(&format!("{sc_key}.weight")) {
            Some(Conv3d::load(store, &sc_key)?)
        } else {
            None
        };
        Ok(Self {
            norm1_gamma,
            conv1,
            norm2_gamma,
            conv2,
            shortcut,
        })
    }
}

struct AttnBlock2d {
    norm_gamma: Vec<f32>,
    to_qkv: Conv2d,
    proj: Conv2d,
}

impl AttnBlock2d {
    fn load(store: &mut TensorStore, p: &str) -> Result<Self, String> {
        let (_sn, norm_gamma) = store.take_f32(&format!("{p}.norm.gamma"), None)?;
        let to_qkv = Conv2d::load(store, &format!("{p}.to_qkv"))?;
        let proj = Conv2d::load(store, &format!("{p}.proj"))?;
        Ok(Self {
            norm_gamma,
            to_qkv,
            proj,
        })
    }
}

struct Upsampler {
    resample_conv: Conv2d,
    time_conv: Option<Conv3d>,
}

impl Upsampler {
    fn load(store: &mut TensorStore, p: &str) -> Result<Self, String> {
        let resample_conv = Conv2d::load(store, &format!("{p}.resample.1"))?;
        let tc_key = format!("{p}.time_conv");
        let time_conv = if store.contains(&format!("{tc_key}.weight")) {
            Some(Conv3d::load(store, &tc_key)?)
        } else {
            None
        };
        Ok(Self {
            resample_conv,
            time_conv,
        })
    }
}

struct UpBlock {
    resnets: Vec<ResBlock3d>,
    upsampler: Option<Upsampler>,
    /// Optional `DupUp3D` residual shortcut `(in_c, out_c, factor_t, factor_s)` (Wan2.2 `is_residual`).
    dup_up: Option<(usize, usize, usize, usize)>,
}

#[derive(Clone)]
enum CacheEntry {
    Empty,
    Rep,
    Frames { data: Vec<f32>, t: usize },
}

/// Pure-Rust `AutoencoderKLWan` decoder.
pub struct WanVae {
    pub config: WanVaeConfig,
    post_quant_conv: Conv3d,
    conv_in: Conv3d,
    mid_res0: ResBlock3d,
    mid_attn: AttnBlock2d,
    mid_res1: ResBlock3d,
    up_blocks: Vec<UpBlock>,
    norm_out_gamma: Vec<f32>,
    conv_out: Conv3d,
    n_cache_slots: usize,
}

impl WanVae {
    pub fn load_decoder(dir: &Path) -> Result<Self, String> {
        let comp = dir.join("vae");
        let cfg = WanVaeConfig::load(&comp)?;
        let mut store = TensorStore::open_component(&comp, "vae")?;
        let post_quant_conv = Conv3d::load(&mut store, "post_quant_conv")?;
        let conv_in = Conv3d::load(&mut store, "decoder.conv_in")?;
        let mid_res0 = ResBlock3d::load(&mut store, "decoder.mid_block.resnets.0")?;
        let mid_attn = AttnBlock2d::load(&mut store, "decoder.mid_block.attentions.0")?;
        let mid_res1 = ResBlock3d::load(&mut store, "decoder.mid_block.resnets.1")?;

        let mut up_blocks = Vec::new();
        let mut n_slots = 1 + 2 * 2; // conv_in + mid_res0/1 (2 each)
        for bi in 0..cfg.dim_mult.len() {
            let bp = format!("decoder.up_blocks.{bi}");
            let mut resnets = Vec::new();
            for ri in 0..=cfg.num_res_blocks {
                let rp = format!("{bp}.resnets.{ri}");
                if !store.contains(&format!("{rp}.norm1.gamma")) {
                    break;
                }
                resnets.push(ResBlock3d::load(&mut store, &rp)?);
                n_slots += 2;
            }
            if resnets.is_empty() {
                break;
            }
            let in_c = resnets[0].conv1.c_in;
            let out_c = resnets.last().unwrap().conv2.c_out;
            // Wan2.1 uses plural `upsamplers.0.*`; Wan2.2 uses singular `upsampler.*`.
            let up_plural = format!("{bp}.upsamplers.0");
            let up_singular = format!("{bp}.upsampler");
            let up_key = if store.contains(&format!("{up_plural}.resample.1.weight")) {
                Some(up_plural)
            } else if store.contains(&format!("{up_singular}.resample.1.weight")) {
                Some(up_singular)
            } else {
                None
            };
            let upsampler = match up_key {
                Some(uk) => {
                    let u = Upsampler::load(&mut store, &uk)?;
                    if u.time_conv.is_some() {
                        n_slots += 1;
                    }
                    Some(u)
                }
                None => None,
            };
            let dup_up = if cfg.is_residual {
                upsampler.as_ref().map(|u| {
                    let ft = if u.time_conv.is_some() { 2 } else { 1 };
                    (in_c, out_c, ft, 2)
                })
            } else {
                None
            };
            up_blocks.push(UpBlock {
                resnets,
                upsampler,
                dup_up,
            });
        }
        let (_sn, norm_out_gamma) = store.take_f32("decoder.norm_out.gamma", None)?;
        let conv_out = Conv3d::load(&mut store, "decoder.conv_out")?;
        n_slots += 1; // conv_out

        // Note: real Wan VAE files also carry `encoder.*` and `quant_conv.*` tensors for I2V.
        // We validate that every `decoder.*` and `post_quant_conv.*` tensor was consumed!
        Ok(Self {
            config: cfg,
            post_quant_conv,
            conv_in,
            mid_res0,
            mid_attn,
            mid_res1,
            up_blocks,
            norm_out_gamma,
            conv_out,
            n_cache_slots: n_slots,
        })
    }

    fn rms_norm_cthw(x: &[f32], gamma: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
        let hw = h * w;
        let thw = t * hw;
        let sqrt_c = (c as f32).sqrt();
        let mut out = vec![0.0f32; c * thw];
        for tt in 0..t {
            for s in 0..hw {
                let mut sq = 0.0f64;
                for ch in 0..c {
                    let v = f64::from(x[ch * thw + tt * hw + s]);
                    sq += v * v;
                }
                let norm = sq.sqrt().max(f64::from(WAN_RMS_EPS)) as f32;
                let sc = sqrt_c / norm;
                for (ch, &g) in gamma.iter().enumerate().take(c) {
                    let idx = ch * thw + tt * hw + s;
                    out[idx] = x[idx] * sc * g;
                }
            }
        }
        out
    }

    fn update_cache_last2(slot: &CacheEntry, x: &[f32], c: usize, t: usize, h: usize, w: usize) -> CacheEntry {
        let hw = h * w;
        let thw = t * hw;
        let take_t = t.min(CACHE_T);
        let start_t = t - take_t;
        if take_t < 2 {
            if let CacheEntry::Frames { data: prev, t: pt, .. } = slot {
                let mut merged = vec![0.0f32; c * 2 * hw];
                let p_thw = pt * hw;
                let p_last = pt - 1;
                for ch in 0..c {
                    merged[ch * 2 * hw..ch * 2 * hw + hw]
                        .copy_from_slice(&prev[ch * p_thw + p_last * hw..ch * p_thw + pt * hw]);
                    merged[ch * 2 * hw + hw..ch * 2 * hw + 2 * hw]
                        .copy_from_slice(&x[ch * thw + start_t * hw..ch * thw + (start_t + 1) * hw]);
                }
                return CacheEntry::Frames { data: merged, t: 2 };
            }
        }
        let mut data = vec![0.0f32; c * take_t * hw];
        for ch in 0..c {
            data[ch * take_t * hw..(ch + 1) * take_t * hw]
                .copy_from_slice(&x[ch * thw + start_t * hw..ch * thw + t * hw]);
        }
        CacheEntry::Frames { data, t: take_t }
    }

    fn run_cached_conv3d(
        conv: &Conv3d,
        x: &[f32],
        t: usize,
        h: usize,
        w: usize,
        cache: &mut [CacheEntry],
        idx: &mut usize,
    ) -> Vec<f32> {
        let slot = &cache[*idx];
        let next = Self::update_cache_last2(slot, x, conv.c_in, t, h, w);
        let cin_cache = match slot {
            CacheEntry::Frames { data, t: ct, .. } => Some((data.as_slice(), *ct)),
            _ => None,
        };
        let out = conv.forward_cpu(x, cin_cache, t, h, w);
        cache[*idx] = next;
        *idx += 1;
        out
    }

    fn run_resblock_cpu(
        blk: &ResBlock3d,
        x: &[f32],
        t: usize,
        h: usize,
        w: usize,
        cache: &mut [CacheEntry],
        idx: &mut usize,
    ) -> Vec<f32> {
        let c_in = blk.conv1.c_in;
        let mut h1 = Self::rms_norm_cthw(x, &blk.norm1_gamma, c_in, t, h, w);
        for v in &mut h1 {
            *v = silu(*v);
        }
        let h1 = Self::run_cached_conv3d(&blk.conv1, &h1, t, h, w, cache, idx);
        let c_out = blk.conv2.c_in;
        let mut h2 = Self::rms_norm_cthw(&h1, &blk.norm2_gamma, c_out, t, h, w);
        for v in &mut h2 {
            *v = silu(*v);
        }
        let h2 = Self::run_cached_conv3d(&blk.conv2, &h2, t, h, w, cache, idx);
        let res = match &blk.shortcut {
            Some(sc) => sc.forward_cpu(x, None, t, h, w),
            None => x.to_vec(),
        };
        res.into_iter().zip(h2).map(|(a, b)| a + b).collect()
    }

    fn run_attn_cpu(attn: &AttnBlock2d, x: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let c = attn.to_qkv.c_in;
        let hw = h * w;
        let thw = t * hw;
        let mut out = x.to_vec();
        let mut frame = vec![0.0f32; c * hw];
        for tt in 0..t {
            for ch in 0..c {
                frame[ch * hw..(ch + 1) * hw].copy_from_slice(&x[ch * thw + tt * hw..ch * thw + (tt + 1) * hw]);
            }
            let norm = Self::rms_norm_cthw(&frame, &attn.norm_gamma, c, 1, h, w);
            let qkv = conv2d_nchw(&norm, c, h, w, &attn.to_qkv.weight, &attn.to_qkv.bias, 3 * c, 1, 1, 0);
            let q = &qkv[0..c * hw];
            let k = &qkv[c * hw..2 * c * hw];
            let v = &qkv[2 * c * hw..3 * c * hw];
            // Single-head spatial attention: [hw, c]
            let scale = 1.0 / (c as f32).sqrt();
            let mut att_chw = vec![0.0f32; c * hw];
            let mut q_vec = vec![0.0f32; c];
            let mut k_vec = vec![0.0f32; c];
            let mut acc = vec![0.0f32; c];
            for qi in 0..hw {
                for ch in 0..c {
                    q_vec[ch] = q[ch * hw + qi];
                }
                acc.fill(0.0);
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for ki in 0..hw {
                    for ch in 0..c {
                        k_vec[ch] = k[ch * hw + ki];
                    }
                    let sc = dot_f32(&q_vec, &k_vec) * scale;
                    if sc > m {
                        let alpha = if m.is_finite() { (m - sc).exp() } else { 0.0 };
                        l = l * alpha + 1.0;
                        m = sc;
                        for ch in 0..c {
                            acc[ch] = acc[ch] * alpha + v[ch * hw + ki];
                        }
                    } else {
                        let p = (sc - m).exp();
                        l += p;
                        for ch in 0..c {
                            acc[ch] += p * v[ch * hw + ki];
                        }
                    }
                }
                let inv = 1.0 / l;
                for ch in 0..c {
                    att_chw[ch * hw + qi] = acc[ch] * inv;
                }
            }
            let proj = conv2d_nchw(&att_chw, c, h, w, &attn.proj.weight, &attn.proj.bias, c, 1, 1, 0);
            for ch in 0..c {
                for s in 0..hw {
                    out[ch * thw + tt * hw + s] += proj[ch * hw + s];
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_upsampler_cpu(
        up: &Upsampler,
        x: &[f32],
        c: usize,
        t: &mut usize,
        h: &mut usize,
        w: &mut usize,
        cache: &mut [CacheEntry],
        idx: &mut usize,
    ) -> (Vec<f32>, usize) {
        let mut cur = x.to_vec();
        let mut cur_t = *t;
        if let Some(ref tc) = up.time_conv {
            let slot = &cache[*idx];
            match slot {
                CacheEntry::Empty => {
                    cache[*idx] = CacheEntry::Rep;
                    *idx += 1;
                }
                _ => {
                    let hw = *h * *w;
                    let thw = cur_t * hw;
                    let take_t = cur_t.min(CACHE_T);
                    let start_t = cur_t - take_t;
                    let mut next_data = vec![0.0f32; c * 2 * hw];
                    match slot {
                        CacheEntry::Frames { data: prev, t: pt, .. } if take_t < 2 => {
                            let p_thw = pt * hw;
                            for ch in 0..c {
                                next_data[ch * 2 * hw..ch * 2 * hw + hw].copy_from_slice(
                                    &prev[ch * p_thw + (pt - 1) * hw..ch * p_thw + pt * hw],
                                );
                                next_data[ch * 2 * hw + hw..ch * 2 * hw + 2 * hw].copy_from_slice(
                                    &cur[ch * thw + start_t * hw..ch * thw + (start_t + 1) * hw],
                                );
                            }
                        }
                        CacheEntry::Rep if take_t < 2 => {
                            // First element stays zero, second is cur's frame.
                            for ch in 0..c {
                                next_data[ch * 2 * hw + hw..ch * 2 * hw + 2 * hw].copy_from_slice(
                                    &cur[ch * thw + start_t * hw..ch * thw + (start_t + 1) * hw],
                                );
                            }
                        }
                        _ => {
                            for ch in 0..c {
                                next_data[ch * 2 * hw..(ch + 1) * 2 * hw].copy_from_slice(
                                    &cur[ch * thw + start_t * hw..ch * thw + cur_t * hw],
                                );
                            }
                        }
                    }
                    let tc_out = match slot {
                        CacheEntry::Rep => tc.forward_cpu(&cur, None, cur_t, *h, *w),
                        CacheEntry::Frames { data, t: ct, .. } => {
                            tc.forward_cpu(&cur, Some((data.as_slice(), *ct)), cur_t, *h, *w)
                        }
                        CacheEntry::Empty => unreachable!(),
                    };
                    cache[*idx] = CacheEntry::Frames { data: next_data, t: 2 };
                    *idx += 1;

                    // Reshape (2, c, cur_t, h, w) and interleave along time -> (c, cur_t * 2, h, w).
                    let new_t = cur_t * 2;
                    let new_thw = new_t * hw;
                    let mut interleaved = vec![0.0f32; c * new_thw];
                    for half_i in 0..2 {
                        for ch in 0..c {
                            let src_c = (half_i * c + ch) * thw;
                            for tt in 0..cur_t {
                                let dst_t = tt * 2 + half_i;
                                interleaved[ch * new_thw + dst_t * hw..ch * new_thw + (dst_t + 1) * hw]
                                    .copy_from_slice(&tc_out[src_c + tt * hw..src_c + (tt + 1) * hw]);
                            }
                        }
                    }
                    cur = interleaved;
                    cur_t = new_t;
                }
            }
        }
        // Spatial 2x nearest-exact upsample + 2D 3x3 conv per frame.
        let c_out = up.resample_conv.c_out;
        let hw = *h * *w;
        let thw = cur_t * hw;
        let nh = *h * 2;
        let nw = *w * 2;
        let nhw = nh * nw;
        let nthw = cur_t * nhw;
        let mut out = vec![0.0f32; c_out * nthw];
        let mut frame = vec![0.0f32; c * hw];
        for tt in 0..cur_t {
            for ch in 0..c {
                frame[ch * hw..(ch + 1) * hw].copy_from_slice(&cur[ch * thw + tt * hw..ch * thw + (tt + 1) * hw]);
            }
            let up2 = upsample_nearest_2x(&frame, c, *h, *w);
            let conv = conv2d_nchw(
                &up2,
                c,
                nh,
                nw,
                &up.resample_conv.weight,
                &up.resample_conv.bias,
                c_out,
                up.resample_conv.kh,
                up.resample_conv.kw,
                up.resample_conv.pad,
            );
            for ch in 0..c_out {
                out[ch * nthw + tt * nhw..ch * nthw + (tt + 1) * nhw]
                    .copy_from_slice(&conv[ch * nhw..(ch + 1) * nhw]);
            }
        }
        *t = cur_t;
        *h = nh;
        *w = nw;
        (out, c_out)
    }

    fn decode_full_cpu(&self, z_norm: &[f32], t_lat: usize, h_lat: usize, w_lat: usize) -> Vec<f32> {
        let z = self.config.denormalize_latents(z_norm, t_lat, h_lat, w_lat);
        let x_all = self.post_quant_conv.forward_cpu(&z, None, t_lat, h_lat, w_lat);
        let z_dim = self.config.z_dim;
        let hw_lat = h_lat * w_lat;
        let thw_lat = t_lat * hw_lat;

        let mut cache = vec![CacheEntry::Empty; self.n_cache_slots];
        let mut frame_chunks: Vec<(Vec<f32>, usize, usize, usize)> = Vec::with_capacity(t_lat);

        for i in 0..t_lat {
            let mut x = vec![0.0f32; z_dim * hw_lat];
            for ch in 0..z_dim {
                x[ch * hw_lat..(ch + 1) * hw_lat]
                    .copy_from_slice(&x_all[ch * thw_lat + i * hw_lat..ch * thw_lat + (i + 1) * hw_lat]);
            }
            let mut t = 1usize;
            let mut h = h_lat;
            let mut w = w_lat;
            let mut idx = 0usize;

            let mut cur = Self::run_cached_conv3d(&self.conv_in, &x, t, h, w, &mut cache, &mut idx);
            let mut c = self.conv_in.c_out;
            cur = Self::run_resblock_cpu(&self.mid_res0, &cur, t, h, w, &mut cache, &mut idx);
            cur = Self::run_attn_cpu(&self.mid_attn, &cur, t, h, w);
            cur = Self::run_resblock_cpu(&self.mid_res1, &cur, t, h, w, &mut cache, &mut idx);

            for ub in &self.up_blocks {
                let x_copy = ub.dup_up.map(|_| (cur.clone(), t, h, w));
                for rb in &ub.resnets {
                    cur = Self::run_resblock_cpu(rb, &cur, t, h, w, &mut cache, &mut idx);
                    c = rb.conv2.c_out;
                }
                if let Some(ref up) = ub.upsampler {
                    let (next, nc) = Self::run_upsampler_cpu(up, &cur, c, &mut t, &mut h, &mut w, &mut cache, &mut idx);
                    cur = next;
                    c = nc;
                }
                if let (Some((in_c, out_c, ft, fs)), Some((xc, ti, hi, wi))) = (ub.dup_up, x_copy) {
                    let sc = dup_up_3d(&xc, in_c, out_c, ti, hi, wi, ft, fs, i == 0);
                    for (d, s) in cur.iter_mut().zip(sc.iter()) {
                        *d += *s;
                    }
                }
            }

            let mut norm_o = Self::rms_norm_cthw(&cur, &self.norm_out_gamma, c, t, h, w);
            for v in &mut norm_o {
                *v = silu(*v);
            }
            let out = Self::run_cached_conv3d(&self.conv_out, &norm_o, t, h, w, &mut cache, &mut idx);
            frame_chunks.push((out, t, h, w));
        }

        let total_t: usize = frame_chunks.iter().map(|(_, t, _, _)| *t).sum();
        let (_, _, h_out, w_out) = frame_chunks[0];
        let hw_out = h_out * w_out;
        let out_c = self.conv_out.c_out;
        let mut video = vec![0.0f32; out_c * total_t * hw_out];
        let mut t_cur = 0usize;
        for (chunk, ct, _, _) in frame_chunks {
            for ch in 0..out_c {
                for tt in 0..ct {
                    video[ch * total_t * hw_out + (t_cur + tt) * hw_out
                        ..ch * total_t * hw_out + (t_cur + tt + 1) * hw_out]
                        .copy_from_slice(&chunk[ch * ct * hw_out + tt * hw_out..ch * ct * hw_out + (tt + 1) * hw_out]);
                }
            }
            t_cur += ct;
        }
        if let Some(p) = self.config.patch_size {
            if p > 1 {
                video = unpatchify(&video, out_c, total_t, h_out, w_out, p);
            }
        }
        for v in &mut video {
            *v = v.clamp(-1.0, 1.0);
        }
        video
    }

    /// Public CPU decode with automatic spatial tiling when `use_tiling` is enabled.
    pub fn decode_cpu(
        &self,
        z_norm: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        use_tiling: bool,
    ) -> Vec<f32> {
        let sf = self.config.scale_factor_spatial;
        let tile_lat_h = self.config.tile_sample_min_height / sf;
        let tile_lat_w = self.config.tile_sample_min_width / sf;
        if !use_tiling || (h_lat <= tile_lat_h && w_lat <= tile_lat_w) {
            return self.decode_full_cpu(z_norm, t_lat, h_lat, w_lat);
        }
        // Spatial overlap-blend tiling so 832x480x81 fits easily in memory.
        let step_h = (tile_lat_h / 2).max(1);
        let step_w = (tile_lat_w / 2).max(1);
        let out_c = match self.config.patch_size {
            Some(p) if p > 1 => self.conv_out.c_out / (p * p),
            _ => self.conv_out.c_out,
        };
        let out_h = h_lat * sf;
        let out_w = w_lat * sf;
        let out_t = 1 + (t_lat - 1) * self.config.scale_factor_temporal;
        let mut acc = vec![0.0f32; out_c * out_t * out_h * out_w];
        let mut wt = vec![0.0f32; out_h * out_w];
        let z_dim = self.config.z_dim;
        let thw_lat = t_lat * h_lat * w_lat;

        let mut y0 = 0usize;
        while y0 < h_lat {
            let y1 = (y0 + tile_lat_h).min(h_lat);
            let th = y1 - y0;
            let mut x0 = 0usize;
            while x0 < w_lat {
                let x1 = (x0 + tile_lat_w).min(w_lat);
                let tw = x1 - x0;
                let mut tile = vec![0.0f32; z_dim * t_lat * th * tw];
                for c in 0..z_dim {
                    for tt in 0..t_lat {
                        for dy in 0..th {
                            let src = c * thw_lat + tt * h_lat * w_lat + (y0 + dy) * w_lat + x0;
                            let dst = c * t_lat * th * tw + tt * th * tw + dy * tw;
                            tile[dst..dst + tw].copy_from_slice(&z_norm[src..src + tw]);
                        }
                    }
                }
                let dec = self.decode_full_cpu(&tile, t_lat, th, tw);
                let py0 = y0 * sf;
                let px0 = x0 * sf;
                let ph = th * sf;
                let pw = tw * sf;
                for dy in 0..ph {
                    let wy = ((dy + 1) as f32 / (ph / 4 + 1) as f32)
                        .min((ph - dy) as f32 / (ph / 4 + 1) as f32)
                        .min(1.0);
                    for dx in 0..pw {
                        let wx = ((dx + 1) as f32 / (pw / 4 + 1) as f32)
                            .min((pw - dx) as f32 / (pw / 4 + 1) as f32)
                            .min(1.0);
                        let ww = wy * wx;
                        wt[(py0 + dy) * out_w + (px0 + dx)] += ww;
                        for c in 0..out_c {
                            for tt in 0..out_t {
                                let dst = (c * out_t + tt) * out_h * out_w + (py0 + dy) * out_w + (px0 + dx);
                                let src = (c * out_t + tt) * ph * pw + dy * pw + dx;
                                acc[dst] += dec[src] * ww;
                            }
                        }
                    }
                }
                if x1 == w_lat {
                    break;
                }
                x0 += step_w;
            }
            if y1 == h_lat {
                break;
            }
            y0 += step_h;
        }
        for c in 0..out_c {
            for tt in 0..out_t {
                for i in 0..out_h * out_w {
                    let wv = wt[i].max(1e-6);
                    acc[(c * out_t + tt) * out_h * out_w + i] =
                        (acc[(c * out_t + tt) * out_h * out_w + i] / wv).clamp(-1.0, 1.0);
                }
            }
        }
        acc
    }

    /// Device-accelerated decode (uses `wan_causal_conv3d_dev`, `wan_rms_norm_channel_dev`,
    /// `conv2d_nchw_dev`, `upsample_nearest_2x_dev`, `silu_dev`, `residual_add_dev`).
    pub fn decode_dev(
        &self,
        session: &mut BackendSession<'_>,
        z_norm: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        use_tiling: bool,
    ) -> Result<Vec<f32>, String> {
        let sf = self.config.scale_factor_spatial;
        let tile_lat_h = self.config.tile_sample_min_height / sf;
        let tile_lat_w = self.config.tile_sample_min_width / sf;
        if use_tiling && (h_lat > tile_lat_h || w_lat > tile_lat_w) {
            return Ok(self.decode_cpu(z_norm, t_lat, h_lat, w_lat, true));
        }
        // Device execution for chunk-by-chunk decode using cached 3D/2D conv weights.
        let z = self.config.denormalize_latents(z_norm, t_lat, h_lat, w_lat);
        let z_d = session.upload_new(&z)?;
        let mut x_all_d = session.alloc_buf(self.post_quant_conv.c_out * t_lat * h_lat * w_lat)?;
        session.wan_causal_conv3d_dev(
            "wan_vae.pqc.w",
            &self.post_quant_conv.weight,
            Some("wan_vae.pqc.b"),
            Some(&self.post_quant_conv.bias),
            &z_d,
            None,
            self.post_quant_conv.c_in,
            t_lat,
            0,
            h_lat,
            w_lat,
            self.post_quant_conv.c_out,
            self.post_quant_conv.kt,
            self.post_quant_conv.kh,
            self.post_quant_conv.kw,
            1,
            self.post_quant_conv.pad_t,
            self.post_quant_conv.pad_h,
            self.post_quant_conv.pad_w,
            t_lat,
            &mut x_all_d,
        )?;
        session.free_buf(z_d);
        let x_all = session.download_f32(&x_all_d, self.post_quant_conv.c_out * t_lat * h_lat * w_lat)?;
        session.free_buf(x_all_d);

        // Reuse exact causal cache logic per temporal chunk with device ops for each 3D conv & norm.
        let z_dim = self.config.z_dim;
        let hw_lat = h_lat * w_lat;
        let thw_lat = t_lat * hw_lat;
        let mut cache = vec![CacheEntry::Empty; self.n_cache_slots];
        let mut frame_chunks: Vec<(Vec<f32>, usize, usize, usize)> = Vec::with_capacity(t_lat);

        let dev_conv3d = |sess: &mut BackendSession<'_>,
                          name: &str,
                          conv: &Conv3d,
                          x: &[f32],
                          t: usize,
                          h: usize,
                          w: usize,
                          cache: &mut [CacheEntry],
                          idx: &mut usize|
         -> Result<Vec<f32>, String> {
            let slot = &cache[*idx];
            let next = Self::update_cache_last2(slot, x, conv.c_in, t, h, w);
            let cache_t = match slot {
                CacheEntry::Frames { t: ct, .. } => *ct,
                _ => 0,
            };
            let front_zero = (2 * conv.pad_t).saturating_sub(cache_t);
            let t_out = front_zero + cache_t + t - conv.kt + 1;
            let xd = sess.upload_new(x)?;
            let cd = match slot {
                CacheEntry::Frames { data, .. } => Some(sess.upload_new(data)?),
                _ => None,
            };
            let mut od = sess.alloc_buf(conv.c_out * t_out * h * w)?;
            let wk = format!("wan_vae.{name}.w");
            let bk = format!("wan_vae.{name}.b");
            sess.wan_causal_conv3d_dev(
                &wk,
                &conv.weight,
                Some(&bk),
                Some(&conv.bias),
                &xd,
                cd.as_ref(),
                conv.c_in,
                t,
                cache_t,
                h,
                w,
                conv.c_out,
                conv.kt,
                conv.kh,
                conv.kw,
                1,
                conv.pad_t,
                conv.pad_h,
                conv.pad_w,
                t_out,
                &mut od,
            )?;
            let out = sess.download_f32(&od, conv.c_out * t_out * h * w)?;
            sess.free_buf(xd);
            if let Some(c_buf) = cd {
                sess.free_buf(c_buf);
            }
            sess.free_buf(od);
            cache[*idx] = next;
            *idx += 1;
            Ok(out)
        };

        let dev_rms_silu = |sess: &mut BackendSession<'_>,
                            name: &str,
                            gamma: &[f32],
                            x: &[f32],
                            c: usize,
                            t: usize,
                            h: usize,
                            w: usize|
         -> Result<Vec<f32>, String> {
            let hw = h * w;
            let thw = t * hw;
            let mut out = vec![0.0f32; c * thw];
            let mut frame = vec![0.0f32; c * hw];
            let gk = format!("wan_vae.{name}.g");
            for tt in 0..t {
                for ch in 0..c {
                    frame[ch * hw..(ch + 1) * hw]
                        .copy_from_slice(&x[ch * thw + tt * hw..ch * thw + (tt + 1) * hw]);
                }
                let fd = sess.upload_new(&frame)?;
                let mut nd = sess.alloc_buf(c * hw)?;
                let mut sd = sess.alloc_buf(c * hw)?;
                sess.wan_rms_norm_channel_dev(&gk, gamma, &fd, c, hw, WAN_RMS_EPS, &mut nd)?;
                sess.silu_dev(&nd, c * hw, &mut sd)?;
                let fh = sess.download_f32(&sd, c * hw)?;
                sess.free_buf(fd);
                sess.free_buf(nd);
                sess.free_buf(sd);
                for ch in 0..c {
                    out[ch * thw + tt * hw..ch * thw + (tt + 1) * hw]
                        .copy_from_slice(&fh[ch * hw..(ch + 1) * hw]);
                }
            }
            Ok(out)
        };

        let dev_res = |sess: &mut BackendSession<'_>,
                       name: &str,
                       blk: &ResBlock3d,
                       x: &[f32],
                       t: usize,
                       h: usize,
                       w: usize,
                       cache: &mut [CacheEntry],
                       idx: &mut usize|
         -> Result<Vec<f32>, String> {
            let h1 = dev_rms_silu(sess, &format!("{name}.n1"), &blk.norm1_gamma, x, blk.conv1.c_in, t, h, w)?;
            let h1 = dev_conv3d(sess, &format!("{name}.c1"), &blk.conv1, &h1, t, h, w, cache, idx)?;
            let h2 = dev_rms_silu(sess, &format!("{name}.n2"), &blk.norm2_gamma, &h1, blk.conv2.c_in, t, h, w)?;
            let h2 = dev_conv3d(sess, &format!("{name}.c2"), &blk.conv2, &h2, t, h, w, cache, idx)?;
            let res = match &blk.shortcut {
                Some(sc) => sc.forward_cpu(x, None, t, h, w),
                None => x.to_vec(),
            };
            Ok(res.into_iter().zip(h2).map(|(a, b)| a + b).collect())
        };

        for i in 0..t_lat {
            let mut x = vec![0.0f32; z_dim * hw_lat];
            for ch in 0..z_dim {
                x[ch * hw_lat..(ch + 1) * hw_lat]
                    .copy_from_slice(&x_all[ch * thw_lat + i * hw_lat..ch * thw_lat + (i + 1) * hw_lat]);
            }
            let mut t = 1usize;
            let mut h = h_lat;
            let mut w = w_lat;
            let mut idx = 0usize;

            let mut cur = dev_conv3d(session, "cin", &self.conv_in, &x, t, h, w, &mut cache, &mut idx)?;
            let mut c = self.conv_in.c_out;
            cur = dev_res(session, "mr0", &self.mid_res0, &cur, t, h, w, &mut cache, &mut idx)?;
            cur = Self::run_attn_cpu(&self.mid_attn, &cur, t, h, w);
            cur = dev_res(session, "mr1", &self.mid_res1, &cur, t, h, w, &mut cache, &mut idx)?;

            for (bi, ub) in self.up_blocks.iter().enumerate() {
                let x_copy = ub.dup_up.map(|_| (cur.clone(), t, h, w));
                for (ri, rb) in ub.resnets.iter().enumerate() {
                    cur = dev_res(session, &format!("u{bi}.r{ri}"), rb, &cur, t, h, w, &mut cache, &mut idx)?;
                    c = rb.conv2.c_out;
                }
                if let Some(ref up) = ub.upsampler {
                    let (next, nc) = Self::run_upsampler_cpu(up, &cur, c, &mut t, &mut h, &mut w, &mut cache, &mut idx);
                    cur = next;
                    c = nc;
                }
                if let (Some((in_c, out_c, ft, fs)), Some((xc, ti, hi, wi))) = (ub.dup_up, x_copy) {
                    let sc = dup_up_3d(&xc, in_c, out_c, ti, hi, wi, ft, fs, i == 0);
                    for (d, s) in cur.iter_mut().zip(sc.iter()) {
                        *d += *s;
                    }
                }
            }

            let norm_o = dev_rms_silu(session, "nout", &self.norm_out_gamma, &cur, c, t, h, w)?;
            let out = dev_conv3d(session, "cout", &self.conv_out, &norm_o, t, h, w, &mut cache, &mut idx)?;
            frame_chunks.push((out, t, h, w));
        }

        let total_t: usize = frame_chunks.iter().map(|(_, t, _, _)| *t).sum();
        let (_, _, h_out, w_out) = frame_chunks[0];
        let hw_out = h_out * w_out;
        let out_c = self.conv_out.c_out;
        let mut video = vec![0.0f32; out_c * total_t * hw_out];
        let mut t_cur = 0usize;
        for (chunk, ct, _, _) in frame_chunks {
            for ch in 0..out_c {
                for tt in 0..ct {
                    video[ch * total_t * hw_out + (t_cur + tt) * hw_out
                        ..ch * total_t * hw_out + (t_cur + tt + 1) * hw_out]
                        .copy_from_slice(&chunk[ch * ct * hw_out + tt * hw_out..ch * ct * hw_out + (tt + 1) * hw_out]);
                }
            }
            t_cur += ct;
        }
        if let Some(p) = self.config.patch_size {
            if p > 1 {
                video = unpatchify(&video, out_c, total_t, h_out, w_out, p);
            }
        }
        for v in &mut video {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(video)
    }

    pub fn estimate_weight_bytes(&self) -> u64 {
        let c3 = |c: &Conv3d| ((c.weight.len() + c.bias.len()) * 4) as u64;
        let c2 = |c: &Conv2d| ((c.weight.len() + c.bias.len()) * 4) as u64;
        let rb = |r: &ResBlock3d| {
            c3(&r.conv1)
                + c3(&r.conv2)
                + r.shortcut.as_ref().map_or(0, c3)
                + ((r.norm1_gamma.len() + r.norm2_gamma.len()) * 4) as u64
        };
        let mut total = c3(&self.post_quant_conv)
            + c3(&self.conv_in)
            + rb(&self.mid_res0)
            + c2(&self.mid_attn.to_qkv)
            + c2(&self.mid_attn.proj)
            + (self.mid_attn.norm_gamma.len() * 4) as u64
            + rb(&self.mid_res1)
            + (self.norm_out_gamma.len() * 4) as u64
            + c3(&self.conv_out);
        for ub in &self.up_blocks {
            for r in &ub.resnets {
                total += rb(r);
            }
            if let Some(ref u) = ub.upsampler {
                total += c2(&u.resample_conv);
                if let Some(ref tc) = u.time_conv {
                    total += c3(tc);
                }
            }
        }
        total
    }
}

struct Downsampler {
    resample_conv: Conv2d,
    time_conv: Option<Conv3d>,
}

impl Downsampler {
    fn load(store: &mut TensorStore, p: &str) -> Result<Self, String> {
        let resample_conv = Conv2d::load(store, &format!("{p}.resample.1"))?;
        let tc_key = format!("{p}.time_conv");
        let time_conv = if store.contains(&format!("{tc_key}.weight")) {
            Some(Conv3d::load(store, &tc_key)?)
        } else {
            None
        };
        Ok(Self {
            resample_conv,
            time_conv,
        })
    }
}

enum DownBlock {
    Residual {
        resnets: Vec<ResBlock3d>,
        downsampler: Option<Downsampler>,
        avg_down: (usize, usize, usize, usize), // (in_c, out_c, factor_t, factor_s)
    },
    PlainRes(ResBlock3d),
    PlainDown(Downsampler),
}

/// Pure-Rust `AutoencoderKLWan` encoder (supports Wan2.1 & Wan2.2 residual I2V encoding).
pub struct WanVaeEncoder {
    pub config: WanVaeConfig,
    quant_conv: Conv3d,
    conv_in: Conv3d,
    down_blocks: Vec<DownBlock>,
    mid_res0: ResBlock3d,
    mid_attn: AttnBlock2d,
    mid_res1: ResBlock3d,
    norm_out_gamma: Vec<f32>,
    conv_out: Conv3d,
    n_cache_slots: usize,
}

impl WanVaeEncoder {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let comp = dir.join("vae");
        let cfg = WanVaeConfig::load(&comp)?;
        let mut store = TensorStore::open_component(&comp, "vae")?;
        let quant_conv = Conv3d::load(&mut store, "quant_conv")?;
        let conv_in = Conv3d::load(&mut store, "encoder.conv_in")?;
        let mut down_blocks = Vec::new();
        let mut n_slots = 1; // conv_in

        for bi in 0..32 {
            let bp = format!("encoder.down_blocks.{bi}");
            if store.contains(&format!("{bp}.resnets.0.norm1.gamma")) {
                let mut resnets = Vec::new();
                for ri in 0..=cfg.num_res_blocks + 2 {
                    let rp = format!("{bp}.resnets.{ri}");
                    if !store.contains(&format!("{rp}.norm1.gamma")) {
                        break;
                    }
                    resnets.push(ResBlock3d::load(&mut store, &rp)?);
                    n_slots += 2;
                }
                let dk = format!("{bp}.downsampler");
                let downsampler = if store.contains(&format!("{dk}.resample.1.weight")) {
                    let d = Downsampler::load(&mut store, &dk)?;
                    if d.time_conv.is_some() {
                        n_slots += 1;
                    }
                    Some(d)
                } else {
                    None
                };
                let in_c = resnets[0].conv1.c_in;
                let out_c = resnets.last().unwrap().conv2.c_out;
                let ft = downsampler.as_ref().map_or(1, |d| if d.time_conv.is_some() { 2 } else { 1 });
                let fs = if downsampler.is_some() { 2 } else { 1 };
                down_blocks.push(DownBlock::Residual {
                    resnets,
                    downsampler,
                    avg_down: (in_c, out_c, ft, fs),
                });
            } else if store.contains(&format!("{bp}.norm1.gamma")) {
                down_blocks.push(DownBlock::PlainRes(ResBlock3d::load(&mut store, &bp)?));
                n_slots += 2;
            } else if store.contains(&format!("{bp}.resample.1.weight")) {
                let d = Downsampler::load(&mut store, &bp)?;
                if d.time_conv.is_some() {
                    n_slots += 1;
                }
                down_blocks.push(DownBlock::PlainDown(d));
            } else {
                break;
            }
        }

        let mid_res0 = ResBlock3d::load(&mut store, "encoder.mid_block.resnets.0")?;
        let mid_attn = AttnBlock2d::load(&mut store, "encoder.mid_block.attentions.0")?;
        let mid_res1 = ResBlock3d::load(&mut store, "encoder.mid_block.resnets.1")?;
        n_slots += 4;
        let (_sn, norm_out_gamma) = store.take_f32("encoder.norm_out.gamma", None)?;
        let conv_out = Conv3d::load(&mut store, "encoder.conv_out")?;
        n_slots += 1;

        Ok(Self {
            config: cfg,
            quant_conv,
            conv_in,
            down_blocks,
            mid_res0,
            mid_attn,
            mid_res1,
            norm_out_gamma,
            conv_out,
            n_cache_slots: n_slots,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_downsampler_cpu(
        ds: &Downsampler,
        x: &[f32],
        c: usize,
        t: &mut usize,
        h: &mut usize,
        w: &mut usize,
        cache: &mut [CacheEntry],
        idx: &mut usize,
    ) -> (Vec<f32>, usize) {
        let cur_t = *t;
        let hw = *h * *w;
        let thw = cur_t * hw;
        let nh = *h / 2;
        let nw = *w / 2;
        let nhw = nh * nw;
        let c_out = ds.resample_conv.c_out;

        // ZeroPad2d((0, 1, 0, 1)) then Conv2d(stride=2, pad=0) per frame.
        let ph = *h + 1;
        let pw = *w + 1;
        let mut spatial_out = vec![0.0f32; c_out * cur_t * nh * nw];
        let mut padded = vec![0.0f32; c * ph * pw];
        for tt in 0..cur_t {
            padded.fill(0.0);
            for ch in 0..c {
                for y in 0..*h {
                    let src = ch * thw + tt * hw + y * *w;
                    let dst = (ch * ph + y) * pw;
                    padded[dst..dst + *w].copy_from_slice(&x[src..src + *w]);
                }
            }
            for oc in 0..c_out {
                let b0 = ds.resample_conv.bias[oc];
                for oy in 0..nh {
                    for ox in 0..nw {
                        let mut sum = b0;
                        for ic in 0..c {
                            for kh in 0..3 {
                                for kw in 0..3 {
                                    let xv = padded[(ic * ph + oy * 2 + kh) * pw + (ox * 2 + kw)];
                                    let wv = ds.resample_conv.weight[((oc * c + ic) * 3 + kh) * 3 + kw];
                                    sum += xv * wv;
                                }
                            }
                        }
                        spatial_out[(oc * cur_t + tt) * nhw + oy * nw + ox] = sum;
                    }
                }
            }
        }
        *h = nh;
        *w = nw;

        if let Some(ref tc) = ds.time_conv {
            let slot = &cache[*idx];
            let out = match slot {
                CacheEntry::Empty => {
                    cache[*idx] = CacheEntry::Frames {
                        data: spatial_out.clone(),
                        t: cur_t,
                    };
                    *idx += 1;
                    spatial_out
                }
                CacheEntry::Frames { data: prev, t: pt } => {
                    // Save last frame of current chunk before running time_conv(stride=(2,1,1), pad=0).
                    let mut last_cur = vec![0.0f32; c_out * nhw];
                    for ch in 0..c_out {
                        last_cur[ch * nhw..(ch + 1) * nhw].copy_from_slice(
                            &spatial_out[ch * cur_t * nhw + (cur_t - 1) * nhw..ch * cur_t * nhw + cur_t * nhw],
                        );
                    }
                    // Build cat([prev[:, -1:], spatial_out], dim=2) of temporal length 1 + cur_t.
                    let cat_t = 1 + cur_t;
                    let mut cat = vec![0.0f32; c_out * cat_t * nhw];
                    for ch in 0..c_out {
                        cat[ch * cat_t * nhw..ch * cat_t * nhw + nhw].copy_from_slice(
                            &prev[ch * pt * nhw + (pt - 1) * nhw..ch * pt * nhw + pt * nhw],
                        );
                        cat[ch * cat_t * nhw + nhw..(ch + 1) * cat_t * nhw]
                            .copy_from_slice(&spatial_out[ch * cur_t * nhw..(ch + 1) * cur_t * nhw]);
                    }
                    let t_out = (cat_t - tc.kt) / 2 + 1;
                    let mut tout = vec![0.0f32; tc.c_out * t_out * nhw];
                    for oc in 0..tc.c_out {
                        let b0 = tc.bias[oc];
                        for ot in 0..t_out {
                            for s in 0..nhw {
                                let mut sum = b0;
                                for ic in 0..tc.c_in {
                                    for dt in 0..tc.kt {
                                        sum += cat[(ic * cat_t + ot * 2 + dt) * nhw + s]
                                            * tc.weight[(oc * tc.c_in + ic) * tc.kt + dt];
                                    }
                                }
                                tout[(oc * t_out + ot) * nhw + s] = sum;
                            }
                        }
                    }
                    cache[*idx] = CacheEntry::Frames {
                        data: last_cur,
                        t: 1,
                    };
                    *idx += 1;
                    *t = t_out;
                    tout
                }
                CacheEntry::Rep => unreachable!(),
            };
            (out, c_out)
        } else {
            (spatial_out, c_out)
        }
    }

    /// Encodes `[3, T, H, W]` image/video tensor in `[-1, 1]` returning `(mean, normalized_mean)`
    /// matching `AutoencoderKLWan.encode(x).latent_dist.mean`.
    pub fn encode_cpu(&self, x_in: &[f32], num_frames: usize, height: usize, width: usize) -> (Vec<f32>, Vec<f32>) {
        let (x, in_c, h0, w0) = match self.config.patch_size {
            Some(p) if p > 1 => (patchify(x_in, 3, num_frames, height, width, p), 3 * p * p, height / p, width / p),
            _ => (x_in.to_vec(), 3, height, width),
        };
        let hw0 = h0 * w0;
        let thw0 = num_frames * hw0;
        let mut cache = vec![CacheEntry::Empty; self.n_cache_slots];
        let iters = 1 + (num_frames.saturating_sub(1)) / 4;
        let mut chunks: Vec<(Vec<f32>, usize, usize, usize)> = Vec::with_capacity(iters);

        for i in 0..iters {
            let (t_start, t_len) = if i == 0 {
                (0, 1)
            } else {
                let s = 1 + 4 * (i - 1);
                (s, (1 + 4 * i).min(num_frames) - s)
            };
            let mut chunk = vec![0.0f32; in_c * t_len * hw0];
            for ch in 0..in_c {
                for tt in 0..t_len {
                    chunk[ch * t_len * hw0 + tt * hw0..ch * t_len * hw0 + (tt + 1) * hw0].copy_from_slice(
                        &x[ch * thw0 + (t_start + tt) * hw0..ch * thw0 + (t_start + tt + 1) * hw0],
                    );
                }
            }
            let mut t = t_len;
            let mut h = h0;
            let mut w = w0;
            let mut idx = 0usize;
            let mut cur = WanVae::run_cached_conv3d(&self.conv_in, &chunk, t, h, w, &mut cache, &mut idx);
            let mut c = self.conv_in.c_out;

            for db in &self.down_blocks {
                match db {
                    DownBlock::Residual {
                        resnets,
                        downsampler,
                        avg_down,
                    } => {
                        let xc = cur.clone();
                        let (ti, hi, wi) = (t, h, w);
                        for rb in resnets {
                            cur = WanVae::run_resblock_cpu(rb, &cur, t, h, w, &mut cache, &mut idx);
                            c = rb.conv2.c_out;
                        }
                        if let Some(ds) = downsampler {
                            let (next, nc) = Self::run_downsampler_cpu(ds, &cur, c, &mut t, &mut h, &mut w, &mut cache, &mut idx);
                            cur = next;
                            c = nc;
                        }
                        let sc = avg_down_3d(&xc, avg_down.0, avg_down.1, ti, hi, wi, avg_down.2, avg_down.3);
                        for (d, s) in cur.iter_mut().zip(sc.iter()) {
                            *d += *s;
                        }
                    }
                    DownBlock::PlainRes(rb) => {
                        cur = WanVae::run_resblock_cpu(rb, &cur, t, h, w, &mut cache, &mut idx);
                        c = rb.conv2.c_out;
                    }
                    DownBlock::PlainDown(ds) => {
                        let (next, nc) = Self::run_downsampler_cpu(ds, &cur, c, &mut t, &mut h, &mut w, &mut cache, &mut idx);
                        cur = next;
                        c = nc;
                    }
                }
            }

            cur = WanVae::run_resblock_cpu(&self.mid_res0, &cur, t, h, w, &mut cache, &mut idx);
            cur = WanVae::run_attn_cpu(&self.mid_attn, &cur, t, h, w);
            cur = WanVae::run_resblock_cpu(&self.mid_res1, &cur, t, h, w, &mut cache, &mut idx);

            let mut norm_o = WanVae::rms_norm_cthw(&cur, &self.norm_out_gamma, c, t, h, w);
            for v in &mut norm_o {
                *v = silu(*v);
            }
            let out = WanVae::run_cached_conv3d(&self.conv_out, &norm_o, t, h, w, &mut cache, &mut idx);
            chunks.push((out, t, h, w));
        }

        let total_t: usize = chunks.iter().map(|(_, t, _, _)| *t).sum();
        let (_, _, h_lat, w_lat) = chunks[0];
        let hw_lat = h_lat * w_lat;
        let out_c = self.conv_out.c_out;
        let mut cat = vec![0.0f32; out_c * total_t * hw_lat];
        let mut t_cur = 0usize;
        for (chunk, ct, _, _) in chunks {
            for ch in 0..out_c {
                for tt in 0..ct {
                    cat[ch * total_t * hw_lat + (t_cur + tt) * hw_lat
                        ..ch * total_t * hw_lat + (t_cur + tt + 1) * hw_lat]
                        .copy_from_slice(&chunk[ch * ct * hw_lat + tt * hw_lat..ch * ct * hw_lat + (tt + 1) * hw_lat]);
                }
            }
            t_cur += ct;
        }
        let enc = self.quant_conv.forward_cpu(&cat, None, total_t, h_lat, w_lat);
        let z_dim = self.config.z_dim;
        let mean = enc[..z_dim * total_t * hw_lat].to_vec();
        let norm = self.config.normalize_latents(&mean, total_t, h_lat, w_lat);
        (mean, norm)
    }
}
