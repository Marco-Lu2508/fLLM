//! Pure-Rust diffusers `AutoencoderKL` decoder (strictly validates all encoder & decoder tensors).
//!
//! - Uses parallel SIMD projections and streaming online-softmax `MidAttention` on CPU.
//! - Supports automatic tiled decode with linear overlap feathering for large latent grids.
//! - On the device path, activations stay on the device from `conv_in` to `conv_out`:
//!   1 upload of scaled latents and 1 download of decoded pixels per tile.

use std::path::Path;
use std::sync::Mutex;

use serde_json::Value;

use crate::backend::DeviceBuffer;

use super::loader::{read_json, TensorStore};
use super::ops::{
    conv2d_nchw, group_norm_nchw, linear_f32_cpu, multihead_attention, silu, upsample_nearest_2x,
    BackendSession, DeviceTracker,
};

#[derive(Debug, Clone)]
pub struct VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub mid_block_add_attention: bool,
    pub use_quant_conv: bool,
    pub use_post_quant_conv: bool,
    pub scaling_factor: f32,
    pub shift_factor: f32,
    pub batch_norm_eps: f32,
    pub patch_size: [usize; 2],
}

impl VaeConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_u = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("vae/config.json missing integer '{k}'"))
        };
        let block_out_channels: Vec<usize> = v
            .get("block_out_channels")
            .and_then(Value::as_array)
            .ok_or("vae/config.json missing 'block_out_channels'")?
            .iter()
            .map(|x| x.as_u64().map(|n| n as usize).ok_or("invalid block_out_channels entry"))
            .collect::<Result<_, _>>()?;
        let patch_size = match v.get("patch_size").and_then(Value::as_array) {
            Some(arr) if arr.len() == 2 => [
                arr[0].as_u64().unwrap_or(2) as usize,
                arr[1].as_u64().unwrap_or(2) as usize,
            ],
            _ => [2, 2],
        };
        Ok(Self {
            in_channels: req_u("in_channels")?,
            out_channels: req_u("out_channels")?,
            latent_channels: req_u("latent_channels")?,
            block_out_channels,
            layers_per_block: req_u("layers_per_block")?,
            norm_num_groups: v.get("norm_num_groups").and_then(Value::as_u64).unwrap_or(32) as usize,
            mid_block_add_attention: v.get("mid_block_add_attention").and_then(Value::as_bool).unwrap_or(true),
            use_quant_conv: v.get("use_quant_conv").and_then(Value::as_bool).unwrap_or(true),
            use_post_quant_conv: v.get("use_post_quant_conv").and_then(Value::as_bool).unwrap_or(true),
            scaling_factor: v.get("scaling_factor").and_then(Value::as_f64).unwrap_or(0.18215) as f32,
            shift_factor: v.get("shift_factor").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            batch_norm_eps: v.get("batch_norm_eps").and_then(Value::as_f64).unwrap_or(1e-4) as f32,
            patch_size,
        })
    }

    pub fn scale_factor(&self) -> usize {
        1usize << self.block_out_channels.len().saturating_sub(1)
    }
}

struct Conv2d {
    key: String,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv2d {
    fn take(store: &mut TensorStore, prefix: &str, c_out: usize, c_in: usize, k: usize) -> Result<Self, String> {
        let (_, weight) = store.take_f32(&format!("{prefix}.weight"), Some(&[c_out, c_in, k, k]))?;
        let bias = store.take_vec(&format!("{prefix}.bias"), c_out)?;
        Ok(Self {
            key: format!("vae.{prefix}"),
            c_in,
            c_out,
            kh: k,
            kw: k,
            weight,
            bias,
        })
    }

    fn forward_cpu(&self, x: &[f32], h: usize, w: usize, pad: usize) -> Vec<f32> {
        conv2d_nchw(x, self.c_in, h, w, &self.weight, &self.bias, self.c_out, self.kh, self.kw, pad)
    }

    fn forward_dev(
        &self,
        x: &DeviceBuffer,
        h: usize,
        w: usize,
        pad: usize,
        slot: &'static str,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let h_out = h + 2 * pad - self.kh + 1;
        let w_out = w + 2 * pad - self.kw + 1;
        let mut out = s.scratch_buf(slot, self.c_out * h_out * w_out)?;
        if let Err(e) = s.conv2d_nchw_dev(
            &format!("{}.w", self.key),
            &self.weight,
            &format!("{}.b", self.key),
            &self.bias,
            x,
            self.c_in,
            h,
            w,
            self.c_out,
            self.kh,
            self.kw,
            pad,
            &mut out,
        ) {
            s.return_scratch(slot, out);
            return Err(e);
        }
        Ok(out)
    }
}

struct GroupNorm {
    key: String,
    channels: usize,
    groups: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl GroupNorm {
    fn take(store: &mut TensorStore, prefix: &str, channels: usize, groups: usize) -> Result<Self, String> {
        let weight = store.take_vec(&format!("{prefix}.weight"), channels)?;
        let bias = store.take_vec(&format!("{prefix}.bias"), channels)?;
        Ok(Self {
            key: format!("vae.{prefix}"),
            channels,
            groups,
            weight,
            bias,
        })
    }

    fn forward_cpu(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        group_norm_nchw(x, self.channels, h, w, self.groups, &self.weight, &self.bias, 1e-6)
    }

    fn forward_dev(
        &self,
        x: &DeviceBuffer,
        h: usize,
        w: usize,
        slot: &'static str,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let mut out = s.scratch_buf(slot, self.channels * h * w)?;
        if let Err(e) = s.group_norm_nchw_dev(
            &format!("{}.w", self.key),
            &self.weight,
            &format!("{}.b", self.key),
            &self.bias,
            x,
            self.channels,
            h,
            w,
            self.groups,
            1e-6,
            &mut out,
        ) {
            s.return_scratch(slot, out);
            return Err(e);
        }
        Ok(out)
    }

    /// `silu(norm(x))` in the scratch buffer `slot`; a backend without the joint kernel needs `other` for the step between.
    fn forward_silu_dev(
        &self,
        x: &DeviceBuffer,
        h: usize,
        w: usize,
        slot: &'static str,
        other: &'static str,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let elems = self.channels * h * w;
        let mut out = s.scratch_buf(slot, elems)?;
        let (wk, bk) = (format!("{}.w", self.key), format!("{}.b", self.key));
        let run = s
            .group_norm_silu_dev((&wk, &self.weight), (&bk, &self.bias), x, (self.channels, h, w), self.groups, 1e-6, &mut out)
            .and_then(|done| {
                if done {
                    return Ok(());
                }
                let normed = self.forward_dev(x, h, w, other, s)?;
                let act = s.silu_dev(&normed, elems, &mut out);
                s.return_scratch(other, normed);
                act
            });
        if let Err(e) = run {
            s.return_scratch(slot, out);
            return Err(e);
        }
        Ok(out)
    }
}

impl GroupNorm {
    /// [`Self::forward_silu_dev`] for an input that is not needed afterwards: `x` is a scratch buffer of `x_slot` and goes back there, the result lies in
    /// one of `slot`. Two buffers are enough without the joint kernel as well.
    fn replace_with_silu_dev(
        &self,
        mut x: DeviceBuffer,
        h: usize,
        w: usize,
        x_slot: &'static str,
        slot: &'static str,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let elems = self.channels * h * w;
        let mut out = match s.scratch_buf(slot, elems) {
            Ok(b) => b,
            Err(e) => {
                s.return_scratch(x_slot, x);
                return Err(e);
            }
        };
        let (wk, bk) = (format!("{}.w", self.key), format!("{}.b", self.key));
        let run = s
            .group_norm_silu_dev((&wk, &self.weight), (&bk, &self.bias), &x, (self.channels, h, w), self.groups, 1e-6, &mut out)
            .and_then(|done| {
                if done {
                    return Ok(());
                }
                s.group_norm_nchw_dev(&wk, &self.weight, &bk, &self.bias, &x, self.channels, h, w, self.groups, 1e-6, &mut out)?;
                s.silu_dev(&out, elems, &mut x)?;
                std::mem::swap(&mut out, &mut x);
                Ok(())
            });
        s.return_scratch(x_slot, x);
        if let Err(e) = run {
            s.return_scratch(slot, out);
            return Err(e);
        }
        Ok(out)
    }
}

struct ResnetBlock2D {
    norm1: GroupNorm,
    conv1: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    conv_shortcut: Option<Conv2d>,
}

impl ResnetBlock2D {
    fn take(
        store: &mut TensorStore,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        groups: usize,
    ) -> Result<Self, String> {
        let norm1 = GroupNorm::take(store, &format!("{prefix}.norm1"), c_in, groups)?;
        let conv1 = Conv2d::take(store, &format!("{prefix}.conv1"), c_out, c_in, 3)?;
        let norm2 = GroupNorm::take(store, &format!("{prefix}.norm2"), c_out, groups)?;
        let conv2 = Conv2d::take(store, &format!("{prefix}.conv2"), c_out, c_out, 3)?;
        let conv_shortcut = if c_in != c_out {
            Some(Conv2d::take(store, &format!("{prefix}.conv_shortcut"), c_out, c_in, 1)?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward_cpu(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut hidden = self.norm1.forward_cpu(x, h, w);
        for v in &mut hidden {
            *v = silu(*v);
        }
        hidden = self.conv1.forward_cpu(&hidden, h, w, 1);
        hidden = self.norm2.forward_cpu(&hidden, h, w);
        for v in &mut hidden {
            *v = silu(*v);
        }
        hidden = self.conv2.forward_cpu(&hidden, h, w, 1);
        let residual = match &self.conv_shortcut {
            Some(sc) => sc.forward_cpu(x, h, w, 0),
            None => x.to_vec(),
        };
        for (a, b) in hidden.iter_mut().zip(residual.iter()) {
            *a += *b;
        }
        hidden
    }

    fn forward_dev(
        &self,
        x: &DeviceBuffer,
        h: usize,
        w: usize,
        out_slot: &'static str,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let a1 = self.norm1.forward_silu_dev(x, h, w, "vae_t2", "vae_t1", s)?;
        let c1_res = self.conv1.forward_dev(&a1, h, w, 1, "vae_t1", s);
        s.return_scratch("vae_t2", a1);
        let c1 = c1_res?;

        let a2 = self.norm2.replace_with_silu_dev(c1, h, w, "vae_t1", "vae_t2", s)?;

        let c2_res = self.conv2.forward_dev(&a2, h, w, 1, out_slot, s);
        s.return_scratch("vae_t2", a2);
        let mut c2 = c2_res?;

        let add_res = if let Some(sc) = &self.conv_shortcut {
            match sc.forward_dev(x, h, w, 0, "vae_t1", s) {
                Ok(res) => {
                    let r = s.residual_add_dev(&mut c2, &res, self.conv2.c_out * h * w, 1.0);
                    s.return_scratch("vae_t1", res);
                    r
                }
                Err(e) => Err(e),
            }
        } else {
            s.residual_add_dev(&mut c2, x, self.conv2.c_out * h * w, 1.0)
        };
        if let Err(e) = add_res {
            s.return_scratch(out_slot, c2);
            return Err(e);
        }
        Ok(c2)
    }
}

struct MidAttention {
    key: String,
    group_norm: GroupNorm,
    c: usize,
    to_q_w: Vec<f32>,
    to_q_b: Vec<f32>,
    to_k_w: Vec<f32>,
    to_k_b: Vec<f32>,
    to_v_w: Vec<f32>,
    to_v_b: Vec<f32>,
    to_out_w: Vec<f32>,
    to_out_b: Vec<f32>,
}

impl MidAttention {
    fn take(store: &mut TensorStore, prefix: &str, c: usize, groups: usize) -> Result<Self, String> {
        let group_norm = GroupNorm::take(store, &format!("{prefix}.group_norm"), c, groups)?;
        let (_, to_q_w) = store.take_f32(&format!("{prefix}.to_q.weight"), Some(&[c, c]))?;
        let to_q_b = store.take_vec(&format!("{prefix}.to_q.bias"), c)?;
        let (_, to_k_w) = store.take_f32(&format!("{prefix}.to_k.weight"), Some(&[c, c]))?;
        let to_k_b = store.take_vec(&format!("{prefix}.to_k.bias"), c)?;
        let (_, to_v_w) = store.take_f32(&format!("{prefix}.to_v.weight"), Some(&[c, c]))?;
        let to_v_b = store.take_vec(&format!("{prefix}.to_v.bias"), c)?;
        let (_, to_out_w) = store.take_f32(&format!("{prefix}.to_out.0.weight"), Some(&[c, c]))?;
        let to_out_b = store.take_vec(&format!("{prefix}.to_out.0.bias"), c)?;
        Ok(Self {
            key: format!("vae.{prefix}"),
            group_norm,
            c,
            to_q_w,
            to_q_b,
            to_k_w,
            to_k_b,
            to_v_w,
            to_v_b,
            to_out_w,
            to_out_b,
        })
    }

    fn forward_cpu(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let c = self.c;
        let hw = h * w;
        let normed = self.group_norm.forward_cpu(x, h, w);
        let mut seq_in = vec![0.0f32; hw * c];
        for ch in 0..c {
            for i in 0..hw {
                seq_in[i * c + ch] = normed[ch * hw + i];
            }
        }
        let q = linear_f32_cpu(&seq_in, hw, &self.to_q_w, c, c, Some(&self.to_q_b));
        let k = linear_f32_cpu(&seq_in, hw, &self.to_k_w, c, c, Some(&self.to_k_b));
        let v = linear_f32_cpu(&seq_in, hw, &self.to_v_w, c, c, Some(&self.to_v_b));
        let attn = multihead_attention(&q, &k, &v, hw, 1, 1, c, None, false);
        let out_seq = linear_f32_cpu(&attn, hw, &self.to_out_w, c, c, Some(&self.to_out_b));
        let mut out = x.to_vec();
        for ch in 0..c {
            for i in 0..hw {
                out[ch * hw + i] += out_seq[i * c + ch];
            }
        }
        out
    }

    fn forward_dev(
        &self,
        x: &DeviceBuffer,
        h: usize,
        w: usize,
        out_slot: &'static str,
        s: &mut BackendSession<'_>,
    ) -> Result<DeviceBuffer, String> {
        let c = self.c;
        let hw = h * w;
        let elems = c * hw;
        let normed = self.group_norm.forward_dev(x, h, w, "vae_t1", s)?;
        let mut seq_in = match s.scratch_buf("vae_t2", elems) {
            Ok(b) => b,
            Err(e) => {
                s.return_scratch("vae_t1", normed);
                return Err(e);
            }
        };
        let tr1 = s.transpose_2d_dev(&normed, c, hw, &mut seq_in);
        s.return_scratch("vae_t1", normed);
        if let Err(e) = tr1 {
            s.return_scratch("vae_t2", seq_in);
            return Err(e);
        }

        let qkv_res = (|| -> Result<(DeviceBuffer, DeviceBuffer, DeviceBuffer), String> {
            let mut q = s.scratch_buf("vae_q", elems)?;
            let mut k = match s.scratch_buf("vae_k", elems) {
                Ok(b) => b,
                Err(e) => {
                    s.return_scratch("vae_q", q);
                    return Err(e);
                }
            };
            let mut v = match s.scratch_buf("vae_v", elems) {
                Ok(b) => b,
                Err(e) => {
                    s.return_scratch("vae_q", q);
                    s.return_scratch("vae_k", k);
                    return Err(e);
                }
            };
            let r = s
                .raw_linear_dev(&format!("{}.to_q", self.key), &self.to_q_w, &self.to_q_b, c, c, &seq_in, hw, &mut q)
                .and_then(|()| {
                    s.raw_linear_dev(&format!("{}.to_k", self.key), &self.to_k_w, &self.to_k_b, c, c, &seq_in, hw, &mut k)
                })
                .and_then(|()| {
                    s.raw_linear_dev(&format!("{}.to_v", self.key), &self.to_v_w, &self.to_v_b, c, c, &seq_in, hw, &mut v)
                });
            if let Err(e) = r {
                s.return_scratch("vae_q", q);
                s.return_scratch("vae_k", k);
                s.return_scratch("vae_v", v);
                return Err(e);
            }
            Ok((q, k, v))
        })();
        s.return_scratch("vae_t2", seq_in);
        let (q, k, v) = qkv_res?;

        let attn_res = match s.scratch_buf("vae_t1", elems) {
            Ok(mut attn) => match s.attn_bidirectional_dev(&q, &k, &v, hw, 1, 1, c, &mut attn) {
                Ok(()) => Ok(attn),
                Err(e) => {
                    s.return_scratch("vae_t1", attn);
                    Err(e)
                }
            },
            Err(e) => Err(e),
        };
        s.return_scratch("vae_q", q);
        s.return_scratch("vae_k", k);
        s.return_scratch("vae_v", v);
        let attn = attn_res?;

        let out_seq_res = match s.scratch_buf("vae_t2", elems) {
            Ok(mut out_seq) => match s.raw_linear_dev(
                &format!("{}.to_out", self.key),
                &self.to_out_w,
                &self.to_out_b,
                c,
                c,
                &attn,
                hw,
                &mut out_seq,
            ) {
                Ok(()) => Ok(out_seq),
                Err(e) => {
                    s.return_scratch("vae_t2", out_seq);
                    Err(e)
                }
            },
            Err(e) => Err(e),
        };
        s.return_scratch("vae_t1", attn);
        let out_seq = out_seq_res?;

        let res_r = match s.scratch_buf(out_slot, elems) {
            Ok(mut res) => match s
                .transpose_2d_dev(&out_seq, hw, c, &mut res)
                .and_then(|()| s.residual_add_dev(&mut res, x, elems, 1.0))
            {
                Ok(()) => Ok(res),
                Err(e) => {
                    s.return_scratch(out_slot, res);
                    Err(e)
                }
            },
            Err(e) => Err(e),
        };
        s.return_scratch("vae_t2", out_seq);
        res_r
    }
}

struct UpDecoderBlock {
    resnets: Vec<ResnetBlock2D>,
    upsampler: Option<Conv2d>,
}

/// Pure-Rust `AutoencoderKL` decoder.
pub struct AutoencoderKl {
    pub config: VaeConfig,
    post_quant_conv: Option<Conv2d>,
    conv_in: Conv2d,
    mid_resnets: [ResnetBlock2D; 2],
    mid_attn: Option<MidAttention>,
    up_blocks: Vec<UpDecoderBlock>,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
    /// Optional `BatchNorm2d` running stats from `AutoencoderKLFlux2` (`bn.running_mean`/`running_var`).
    bn_mean: Option<Vec<f32>>,
    bn_var: Option<Vec<f32>>,
    pub tensors_loaded: usize,
}

impl AutoencoderKl {
    /// Default latent-space tile threshold (above `64 * 64 = 4096` latent tokens, tiled decode activates).
    pub const DEFAULT_TILE_SIZE: usize = 64;
    pub const DEFAULT_TILE_OVERLAP: usize = 8;

    /// Number and edge of the tiles along an axis of `total` latents: as few as possible with an edge of at most `tile` and an eighth, spread evenly
    /// with at least `overlap` latents in common. (128 latents: two tiles of 68. Tiles of exactly 64 would need a third one that computes seven eighths of
    /// the second again, so 1024 x 1024 pixels cost twice as much.)
    fn tiles_along(total: usize, tile: usize, overlap: usize) -> (usize, usize) {
        if total <= tile {
            return (1, total);
        }
        let limit = tile + tile / 8;
        let mut n = 2;
        while (total + (n - 1) * overlap).div_ceil(n) > limit {
            n += 1;
        }
        (n, (total + (n - 1) * overlap).div_ceil(n))
    }

    /// Edge of the tiles that a decoder with this tile size uses along an axis of `total` latents (for memory estimates).
    pub fn tile_edge(total: usize, tile: Option<usize>) -> usize {
        Self::tiles_along(total, tile.unwrap_or(Self::DEFAULT_TILE_SIZE).max(4), Self::DEFAULT_TILE_OVERLAP).1
    }

    pub fn load(dir: &Path) -> Result<Self, String> {
        let cfg = VaeConfig::from_json(&read_json(&dir.join("config.json"))?)?;
        let mut store = TensorStore::open_component(dir, "vae")?;
        let g = cfg.norm_num_groups;

        // Strictly consume and verify encoder tensors so no unexpected/corrupt weights slip through.
        consume_encoder(&mut store, &cfg)?;
        if cfg.use_quant_conv {
            let _ = Conv2d::take(&mut store, "quant_conv", 2 * cfg.latent_channels, 2 * cfg.latent_channels, 1)?;
        }
        let post_quant_conv = if cfg.use_post_quant_conv {
            Some(Conv2d::take(&mut store, "post_quant_conv", cfg.latent_channels, cfg.latent_channels, 1)?)
        } else {
            None
        };

        let rev_channels: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let first_c = rev_channels[0];
        let conv_in = Conv2d::take(&mut store, "decoder.conv_in", first_c, cfg.latent_channels, 3)?;
        let mid_r0 = ResnetBlock2D::take(&mut store, "decoder.mid_block.resnets.0", first_c, first_c, g)?;
        let mid_attn = if cfg.mid_block_add_attention {
            Some(MidAttention::take(&mut store, "decoder.mid_block.attentions.0", first_c, g)?)
        } else {
            None
        };
        let mid_r1 = ResnetBlock2D::take(&mut store, "decoder.mid_block.resnets.1", first_c, first_c, g)?;

        let mut prev_c = first_c;
        let mut up_blocks = Vec::with_capacity(rev_channels.len());
        for (bi, &out_c) in rev_channels.iter().enumerate() {
            let mut resnets = Vec::with_capacity(cfg.layers_per_block + 1);
            for ri in 0..=cfg.layers_per_block {
                let c_in = if ri == 0 { prev_c } else { out_c };
                resnets.push(ResnetBlock2D::take(
                    &mut store,
                    &format!("decoder.up_blocks.{bi}.resnets.{ri}"),
                    c_in,
                    out_c,
                    g,
                )?);
            }
            let upsampler = if bi + 1 < rev_channels.len() {
                Some(Conv2d::take(
                    &mut store,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
                    out_c,
                    out_c,
                    3,
                )?)
            } else {
                None
            };
            prev_c = out_c;
            up_blocks.push(UpDecoderBlock { resnets, upsampler });
        }
        let conv_norm_out = GroupNorm::take(&mut store, "decoder.conv_norm_out", prev_c, g)?;
        let conv_out = Conv2d::take(&mut store, "decoder.conv_out", cfg.out_channels, prev_c, 3)?;
        let (bn_mean, bn_var) = if store.contains("bn.running_mean") {
            let bn_ch = cfg.latent_channels * cfg.patch_size[0] * cfg.patch_size[1];
            let mean = store.take_vec("bn.running_mean", bn_ch)?;
            let var = store.take_vec("bn.running_var", bn_ch)?;
            if store.contains("bn.num_batches_tracked") {
                store.consume_scalar("bn.num_batches_tracked")?;
            }
            (Some(mean), Some(var))
        } else {
            (None, None)
        };
        let tensors_loaded = store.finish_strict()?;

        Ok(Self {
            config: cfg,
            post_quant_conv,
            conv_in,
            mid_resnets: [mid_r0, mid_r1],
            mid_attn,
            up_blocks,
            conv_norm_out,
            conv_out,
            bn_mean,
            bn_var,
            tensors_loaded,
        })
    }

    /// Loads an `AutoencoderKL` from a single `.safetensors` file — supporting both original BFL
    /// `ae.safetensors` keys (reversed `decoder.up.{N-1..0}`, `nin_shortcut`, `mid.attn_1`, no
    /// `quant_conv`/`post_quant_conv`) and single-file diffusers keys.
    pub fn load_single_file(
        path: &Path,
        cfg_override: Option<&VaeConfig>,
    ) -> Result<Self, String> {
        Self::from_store(super::formats::UnifiedTensorStore::open_file(path, "vae")?, cfg_override)
    }

    /// [`Self::load_single_file`] for tensors that are open already, e.g. the VAE inside a whole checkpoint.
    pub fn from_store(
        mut store: super::formats::UnifiedTensorStore,
        cfg_override: Option<&VaeConfig>,
    ) -> Result<Self, String> {
        let is_bfl_ae = store.contains("decoder.mid.block_1.norm1.weight")
            || store.contains("decoder.up.0.block.0.conv1.weight");

        let cfg = match cfg_override {
            Some(c) => c.clone(),
            None => infer_vae_config(&store, is_bfl_ae)?,
        };
        let g = cfg.norm_num_groups;

        if is_bfl_ae {
            // Strictly consume encoder tensors when present (ae.safetensors ships both encoder & decoder).
            if store.contains("encoder.conv_in.weight") {
                consume_bfl_encoder(&mut store, &cfg)?;
            }
            if cfg.use_quant_conv {
                let _ = take_conv_u(&mut store, "quant_conv", 2 * cfg.latent_channels, 2 * cfg.latent_channels, 1)?;
            }
            let post_quant_conv = if cfg.use_post_quant_conv {
                Some(take_conv_u(&mut store, "post_quant_conv", cfg.latent_channels, cfg.latent_channels, 1)?)
            } else {
                None
            };
            let rev_channels: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
            let num_levels = rev_channels.len();
            let first_c = rev_channels[0];
            let conv_in = take_conv_u(&mut store, "decoder.conv_in", first_c, cfg.latent_channels, 3)?;
            let mid_r0 = take_resnet_bfl(&mut store, "decoder.mid.block_1", first_c, first_c, g)?;
            let mid_attn = if store.contains("decoder.mid.attn_1.norm.weight") {
                Some(take_mid_attn_bfl(&mut store, "decoder.mid.attn_1", first_c, g)?)
            } else {
                None
            };
            let mid_r1 = take_resnet_bfl(&mut store, "decoder.mid.block_2", first_c, first_c, g)?;

            // CRITICAL: BFL `decoder.up.{i}` is reversed relative to diffusers `decoder.up_blocks.{bi}`:
            //   diffusers bi=0 (latent res, highest ch) == BFL i=num_levels-1
            //   diffusers bi=num_levels-1 (output res, lowest ch) == BFL i=0
            let mut prev_c = first_c;
            let mut up_blocks = Vec::with_capacity(num_levels);
            for (bi, &out_c) in rev_channels.iter().enumerate() {
                let bfl_i = num_levels - 1 - bi;
                let mut resnets = Vec::with_capacity(cfg.layers_per_block + 1);
                for ri in 0..=cfg.layers_per_block {
                    let c_in = if ri == 0 { prev_c } else { out_c };
                    resnets.push(take_resnet_bfl(
                        &mut store,
                        &format!("decoder.up.{bfl_i}.block.{ri}"),
                        c_in,
                        out_c,
                        g,
                    )?);
                }
                let upsampler = if bfl_i > 0 {
                    Some(take_conv_u(
                        &mut store,
                        &format!("decoder.up.{bfl_i}.upsample.conv"),
                        out_c,
                        out_c,
                        3,
                    )?)
                } else {
                    None
                };
                prev_c = out_c;
                up_blocks.push(UpDecoderBlock { resnets, upsampler });
            }
            let conv_norm_out = take_gn_u(&mut store, "decoder.norm_out", prev_c, g)?;
            let conv_out = take_conv_u(&mut store, "decoder.conv_out", cfg.out_channels, prev_c, 3)?;
            let (bn_mean, bn_var) = if store.contains("bn.running_mean") {
                let bn_ch = cfg.latent_channels * cfg.patch_size[0] * cfg.patch_size[1];
                let mean = store.take_vec("bn.running_mean", bn_ch)?;
                let var = store.take_vec("bn.running_var", bn_ch)?;
                if store.contains("bn.num_batches_tracked") {
                    store.consume_scalar("bn.num_batches_tracked")?;
                }
                (Some(mean), Some(var))
            } else {
                (None, None)
            };
            let tensors_loaded = store.finish_strict()?;
            return Ok(Self {
                config: cfg,
                post_quant_conv,
                conv_in,
                mid_resnets: [mid_r0, mid_r1],
                mid_attn,
                up_blocks,
                conv_norm_out,
                conv_out,
                bn_mean,
                bn_var,
                tensors_loaded,
            });
        }

        // Single-file diffusers layout
        if store.contains("encoder.conv_in.weight") {
            consume_encoder_unified(&mut store, &cfg)?;
        }
        if cfg.use_quant_conv {
            let _ = take_conv_u(&mut store, "quant_conv", 2 * cfg.latent_channels, 2 * cfg.latent_channels, 1)?;
        }
        let post_quant_conv = if cfg.use_post_quant_conv {
            Some(take_conv_u(&mut store, "post_quant_conv", cfg.latent_channels, cfg.latent_channels, 1)?)
        } else {
            None
        };
        let rev_channels: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let first_c = rev_channels[0];
        let conv_in = take_conv_u(&mut store, "decoder.conv_in", first_c, cfg.latent_channels, 3)?;
        let mid_r0 = take_resnet_diffusers_u(&mut store, "decoder.mid_block.resnets.0", first_c, first_c, g)?;
        let mid_attn = if cfg.mid_block_add_attention {
            Some(take_mid_attn_diffusers_u(&mut store, "decoder.mid_block.attentions.0", first_c, g)?)
        } else {
            None
        };
        let mid_r1 = take_resnet_diffusers_u(&mut store, "decoder.mid_block.resnets.1", first_c, first_c, g)?;
        let mut prev_c = first_c;
        let mut up_blocks = Vec::with_capacity(rev_channels.len());
        for (bi, &out_c) in rev_channels.iter().enumerate() {
            let mut resnets = Vec::with_capacity(cfg.layers_per_block + 1);
            for ri in 0..=cfg.layers_per_block {
                let c_in = if ri == 0 { prev_c } else { out_c };
                resnets.push(take_resnet_diffusers_u(
                    &mut store,
                    &format!("decoder.up_blocks.{bi}.resnets.{ri}"),
                    c_in,
                    out_c,
                    g,
                )?);
            }
            let upsampler = if bi + 1 < rev_channels.len() {
                Some(take_conv_u(
                    &mut store,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
                    out_c,
                    out_c,
                    3,
                )?)
            } else {
                None
            };
            prev_c = out_c;
            up_blocks.push(UpDecoderBlock { resnets, upsampler });
        }
        let conv_norm_out = take_gn_u(&mut store, "decoder.conv_norm_out", prev_c, g)?;
        let conv_out = take_conv_u(&mut store, "decoder.conv_out", cfg.out_channels, prev_c, 3)?;
        let (bn_mean, bn_var) = if store.contains("bn.running_mean") {
            let bn_ch = cfg.latent_channels * cfg.patch_size[0] * cfg.patch_size[1];
            let mean = store.take_vec("bn.running_mean", bn_ch)?;
            let var = store.take_vec("bn.running_var", bn_ch)?;
            if store.contains("bn.num_batches_tracked") {
                store.consume_scalar("bn.num_batches_tracked")?;
            }
            (Some(mean), Some(var))
        } else {
            (None, None)
        };
        let tensors_loaded = store.finish_strict()?;
        Ok(Self {
            config: cfg,
            post_quant_conv,
            conv_in,
            mid_resnets: [mid_r0, mid_r1],
            mid_attn,
            up_blocks,
            conv_norm_out,
            conv_out,
            bn_mean,
            bn_var,
            tensors_loaded,
        })
    }

    /// Applies `AutoencoderKLFlux2` batch-norm denormalization `x * sqrt(var + eps) + mean` on
    /// patchified NCHW `[C_bn, hp, wp]` latents. Returns an error if the VAE has no BN stats.
    pub fn bn_denormalize(&self, latents: &[f32], hp: usize, wp: usize) -> Result<Vec<f32>, String> {
        let mean = self
            .bn_mean
            .as_deref()
            .ok_or("vae: missing 'bn.running_mean' required by AutoencoderKLFlux2")?;
        let var = self
            .bn_var
            .as_deref()
            .ok_or("vae: missing 'bn.running_var' required by AutoencoderKLFlux2")?;
        let c = mean.len();
        let hw = hp * wp;
        if latents.len() != c * hw {
            return Err(format!("vae bn_denormalize: length {} != {c}*{hp}*{wp}", latents.len()));
        }
        let mut out = vec![0.0f32; latents.len()];
        for ch in 0..c {
            let m = mean[ch];
            let std = (var[ch] + self.config.batch_norm_eps).sqrt();
            let src = &latents[ch * hw..(ch + 1) * hw];
            let dst = &mut out[ch * hw..(ch + 1) * hw];
            for i in 0..hw {
                dst[i] = src[i] * std + m;
            }
        }
        Ok(out)
    }

    /// True if `bn.running_mean`/`running_var` stats were loaded (`AutoencoderKLFlux2`).
    pub fn has_batch_norm(&self) -> bool {
        self.bn_mean.is_some() && self.bn_var.is_some()
    }

    /// Decodes raw latents `[latent_channels, h_lat, w_lat]` (BEFORE `scaling_factor`/`shift_factor` inverse)
    /// into `[out_channels, h_out, w_out]` matching `ZImagePipeline`.
    pub fn decode_scaled(&self, latents: &[f32], h_lat: usize, w_lat: usize) -> Result<(usize, usize, Vec<f32>), String> {
        self.decode(&self.unscaled(latents), h_lat, w_lat)
    }

    /// Automatically switches to tiled decoding for large latent grids (`> 64x64`).
    pub fn decode_scaled_with_session(
        &self,
        latents: &[f32],
        h_lat: usize,
        w_lat: usize,
        session: Option<&mut BackendSession<'_>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        self.decode_scaled_with_session_tiled(latents, h_lat, w_lat, None, session, tracker)
    }

    /// Like [`Self::decode_scaled_with_session`], honoring an optional planner-selected `tile_override`.
    pub fn decode_scaled_with_session_tiled(
        &self,
        latents: &[f32],
        h_lat: usize,
        w_lat: usize,
        tile_override: Option<usize>,
        session: Option<&mut BackendSession<'_>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let tile = tile_override.unwrap_or(Self::DEFAULT_TILE_SIZE);
        let mut session = session;
        if h_lat > tile || w_lat > tile {
            // In one piece when the memory that is free now is enough for it: the normalization of every tile only knows its own part of the picture, so
            // tiles differ slightly from the model as it was trained (and from each other). Not when the plan asks for smaller tiles than usual.
            if let Some(s) = session.as_deref_mut().filter(|_| tile_override.is_none()) {
                let need = self.bytes_for(h_lat, w_lat);
                if s.free_bytes_for_large_buffers().is_some_and(|free| need.saturating_add(need / 8) <= free) {
                    let scaled = self.unscaled(latents);
                    match self.decode_with_session(&scaled, h_lat, w_lat, Some(&mut *s), tracker) {
                        Err(e) if super::is_oom_error(&e) => {
                            let _ = s.release_scratch_prefix("vae_");
                        }
                        done => return done,
                    }
                }
            }
            return self.decode_tiled_scaled_with_session(
                latents,
                h_lat,
                w_lat,
                tile,
                Self::DEFAULT_TILE_OVERLAP,
                session,
                tracker,
            );
        }
        self.decode_with_session(&self.unscaled(latents), h_lat, w_lat, session, tracker)
    }

    /// Latents as the decoder takes them.
    fn unscaled(&self, latents: &[f32]) -> Vec<f32> {
        latents.iter().map(|&v| v / self.config.scaling_factor + self.config.shift_factor).collect()
    }

    /// Device memory for decoding this many latents in one piece, without the weights.
    fn bytes_for(&self, h_lat: usize, w_lat: usize) -> u64 {
        let channels: Vec<u64> = self.config.block_out_channels.iter().map(|&c| c as u64).collect();
        let scale = self.config.scale_factor();
        let edge = |latents: usize| (latents * scale) as u32;
        super::estimate_vae_act_bytes_from_cfg(&channels, self.config.mid_block_add_attention, edge(w_lat), edge(h_lat), Some(h_lat.max(w_lat))).2
    }

    /// Tiled VAE decode in latent space with linear feather blending across overlaps.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_tiled_scaled_with_session(
        &self,
        latents: &[f32],
        h_lat: usize,
        w_lat: usize,
        tile_size: usize,
        overlap: usize,
        mut session: Option<&mut BackendSession<'_>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let c_lat = self.config.latent_channels;
        if latents.len() != c_lat * h_lat * w_lat {
            return Err(format!(
                "vae.decode_tiled: expected {} elements ({c_lat}x{h_lat}x{w_lat}), got {}",
                c_lat * h_lat * w_lat,
                latents.len()
            ));
        }
        let ts = tile_size.max(4);
        let ov = overlap.min(ts / 2);
        let scale = self.config.scale_factor();
        let out_c = self.config.out_channels;
        let out_h = h_lat * scale;
        let out_w = w_lat * scale;

        let mut acc = vec![0.0f32; out_c * out_h * out_w];
        let mut weight_sum = vec![0.0f32; out_h * out_w];

        let starts = |total: usize| -> (Vec<usize>, usize) {
            let (n, edge) = Self::tiles_along(total, ts, ov);
            ((0..n).map(|i| i * (total - edge) / (n - 1).max(1)).collect(), edge)
        };

        let (y_starts, tile_h) = starts(h_lat);
        let (x_starts, tile_w) = starts(w_lat);
        let ov_px = ov * scale;

        for (yi, &y0) in y_starts.iter().enumerate() {
            let th = tile_h;
            let y1 = y0 + th;
            for (xi, &x0) in x_starts.iter().enumerate() {
                let tw = tile_w;
                let x1 = x0 + tw;
                let mut tile = vec![0.0f32; c_lat * th * tw];
                for ch in 0..c_lat {
                    for ry in 0..th {
                        let src_off = ch * h_lat * w_lat + (y0 + ry) * w_lat + x0;
                        let dst_off = ch * th * tw + ry * tw;
                        tile[dst_off..dst_off + tw]
                            .copy_from_slice(&latents[src_off..src_off + tw]);
                    }
                }
                let scaled_tile: Vec<f32> = tile
                    .into_iter()
                    .map(|v| v / self.config.scaling_factor + self.config.shift_factor)
                    .collect();
                let (pth, ptw, decoded) =
                    self.decode_with_session(&scaled_tile, th, tw, session.as_deref_mut(), tracker)?;

                let py0 = y0 * scale;
                let px0 = x0 * scale;
                let has_top = yi > 0 && y0 > 0;
                let has_bot = y1 < h_lat;
                let has_left = xi > 0 && x0 > 0;
                let has_right = x1 < w_lat;

                for py in 0..pth {
                    let wy = if has_top && py < ov_px {
                        (py + 1) as f32 / (ov_px + 1) as f32
                    } else if has_bot && py + ov_px >= pth {
                        (pth - py) as f32 / (ov_px + 1) as f32
                    } else {
                        1.0
                    };
                    for px in 0..ptw {
                        let wx = if has_left && px < ov_px {
                            (px + 1) as f32 / (ov_px + 1) as f32
                        } else if has_right && px + ov_px >= ptw {
                            (ptw - px) as f32 / (ov_px + 1) as f32
                        } else {
                            1.0
                        };
                        let w_blend = wy * wx;
                        let dst_idx = (py0 + py) * out_w + (px0 + px);
                        weight_sum[dst_idx] += w_blend;
                        for ch in 0..out_c {
                            acc[ch * out_h * out_w + dst_idx] +=
                                decoded[ch * pth * ptw + py * ptw + px] * w_blend;
                        }
                    }
                }
            }
        }

        for i in 0..out_h * out_w {
            let ws = weight_sum[i];
            if ws > 0.0 {
                let inv = 1.0 / ws;
                for ch in 0..out_c {
                    acc[ch * out_h * out_w + i] *= inv;
                }
            }
        }
        Ok((out_h, out_w, acc))
    }

    /// Decodes VAE-space latents `[latent_channels, h_lat, w_lat]` into `[out_channels, h_out, w_out]`.
    pub fn decode(&self, latents: &[f32], h_lat: usize, w_lat: usize) -> Result<(usize, usize, Vec<f32>), String> {
        let tracker = Mutex::new(DeviceTracker::new("cpu"));
        self.decode_with_session(latents, h_lat, w_lat, None, &tracker)
    }

    pub fn decode_with_session(
        &self,
        latents: &[f32],
        h_lat: usize,
        w_lat: usize,
        session: Option<&mut BackendSession<'_>>,
        _tracker: &Mutex<DeviceTracker>,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let c_lat = self.config.latent_channels;
        if latents.len() != c_lat * h_lat * w_lat {
            return Err(format!(
                "vae.decode: expected {} elements ({c_lat}x{h_lat}x{w_lat}), got {}",
                c_lat * h_lat * w_lat,
                latents.len()
            ));
        }

        if let Some(s) = session {
            // Fully device-resident VAE decode: 1 upload, 1 download.
            let mut h = h_lat;
            let mut w = w_lat;
            let mut cur_slot: &'static str = "vae_a";
            let next_slot = |c: &'static str| if c == "vae_a" { "vae_b" } else { "vae_a" };
            let z_in = s.upload_new(latents)?;
            let mut x = Some(if let Some(pq) = &self.post_quant_conv {
                let y = pq.forward_dev(&z_in, h, w, 0, cur_slot, s);
                s.free_buf(z_in);
                y?
            } else {
                z_in
            });
            let run = (|| -> Result<Vec<f32>, String> {
                let cur = x.take().unwrap();
                let ns = next_slot(cur_slot);
                let next_r = self.conv_in.forward_dev(&cur, h, w, 1, ns, s);
                if self.post_quant_conv.is_some() {
                    s.return_scratch(cur_slot, cur);
                } else {
                    s.free_buf(cur);
                }
                cur_slot = ns;
                x = Some(next_r?);

                let cur = x.take().unwrap();
                let ns = next_slot(cur_slot);
                let next_r = self.mid_resnets[0].forward_dev(&cur, h, w, ns, s);
                s.return_scratch(cur_slot, cur);
                cur_slot = ns;
                x = Some(next_r?);

                if let Some(attn) = &self.mid_attn {
                    let cur = x.take().unwrap();
                    let ns = next_slot(cur_slot);
                    let next_r = attn.forward_dev(&cur, h, w, ns, s);
                    s.return_scratch(cur_slot, cur);
                    let _ = s.release_scratch_prefix("vae_q");
                    let _ = s.release_scratch_prefix("vae_k");
                    let _ = s.release_scratch_prefix("vae_v");
                    cur_slot = ns;
                    x = Some(next_r?);
                }

                let cur = x.take().unwrap();
                let ns = next_slot(cur_slot);
                let next_r = self.mid_resnets[1].forward_dev(&cur, h, w, ns, s);
                s.return_scratch(cur_slot, cur);
                cur_slot = ns;
                x = Some(next_r?);

                for block in &self.up_blocks {
                    for r in &block.resnets {
                        let cur = x.take().unwrap();
                        let ns = next_slot(cur_slot);
                        let next_r = r.forward_dev(&cur, h, w, ns, s);
                        s.return_scratch(cur_slot, cur);
                        cur_slot = ns;
                        x = Some(next_r?);
                    }
                    if let Some(up) = &block.upsampler {
                        let cur = x.take().unwrap();
                        let ns = next_slot(cur_slot);
                        let mut up_buf = match s.scratch_buf("vae_t1", up.c_in * (h * 2) * (w * 2)) {
                            Ok(b) => b,
                            Err(e) => {
                                s.return_scratch(cur_slot, cur);
                                return Err(e);
                            }
                        };
                        let up_r = s.upsample_nearest_2x_dev(&cur, up.c_in, h, w, &mut up_buf);
                        s.return_scratch(cur_slot, cur);
                        if let Err(e) = up_r {
                            s.return_scratch("vae_t1", up_buf);
                            return Err(e);
                        }
                        h *= 2;
                        w *= 2;
                        let next_r = up.forward_dev(&up_buf, h, w, 1, ns, s);
                        s.return_scratch("vae_t1", up_buf);
                        cur_slot = ns;
                        x = Some(next_r?);
                    }
                }

                let cur = x.take().unwrap();
                let act_r = self.conv_norm_out.forward_silu_dev(&cur, h, w, "vae_t2", "vae_t1", s);
                s.return_scratch(cur_slot, cur);
                let act = act_r?;
                let out_r = self.conv_out.forward_dev(&act, h, w, 1, "vae_t1", s);
                s.return_scratch("vae_t2", act);
                let out_dev = out_r?;
                let pixels = s.download_f32(&out_dev, self.config.out_channels * h * w);
                s.return_scratch("vae_t1", out_dev);
                pixels
            })();
            if let Some(rem) = x.take() {
                s.return_scratch(cur_slot, rem);
            }
            return run.map(|pixels| (h, w, pixels));
        }

        // Pure CPU reference path.
        let z = match &self.post_quant_conv {
            Some(c) => c.forward_cpu(latents, h_lat, w_lat, 0),
            None => latents.to_vec(),
        };
        let mut h = h_lat;
        let mut w = w_lat;
        let mut x = self.conv_in.forward_cpu(&z, h, w, 1);
        x = self.mid_resnets[0].forward_cpu(&x, h, w);
        if let Some(attn) = &self.mid_attn {
            x = attn.forward_cpu(&x, h, w);
        }
        x = self.mid_resnets[1].forward_cpu(&x, h, w);
        for block in &self.up_blocks {
            for r in &block.resnets {
                x = r.forward_cpu(&x, h, w);
            }
            if let Some(up) = &block.upsampler {
                x = upsample_nearest_2x(&x, up.c_in, h, w);
                h *= 2;
                w *= 2;
                x = up.forward_cpu(&x, h, w, 1);
            }
        }
        x = self.conv_norm_out.forward_cpu(&x, h, w);
        for v in &mut x {
            *v = silu(*v);
        }
        x = self.conv_out.forward_cpu(&x, h, w, 1);
        Ok((h, w, x))
    }
}

fn consume_encoder(store: &mut TensorStore, cfg: &VaeConfig) -> Result<(), String> {
    let g = cfg.norm_num_groups;
    let first_c = cfg.block_out_channels[0];
    let _ = Conv2d::take(store, "encoder.conv_in", first_c, cfg.in_channels, 3)?;
    let mut prev_c = first_c;
    for (bi, &out_c) in cfg.block_out_channels.iter().enumerate() {
        for ri in 0..cfg.layers_per_block {
            let c_in = if ri == 0 { prev_c } else { out_c };
            let _ = ResnetBlock2D::take(
                store,
                &format!("encoder.down_blocks.{bi}.resnets.{ri}"),
                c_in,
                out_c,
                g,
            )?;
            prev_c = out_c;
        }
        if bi + 1 < cfg.block_out_channels.len() {
            let _ = Conv2d::take(
                store,
                &format!("encoder.down_blocks.{bi}.downsamplers.0.conv"),
                out_c,
                out_c,
                3,
            )?;
        }
    }
    let last_c = *cfg.block_out_channels.last().unwrap();
    let _ = ResnetBlock2D::take(store, "encoder.mid_block.resnets.0", last_c, last_c, g)?;
    if cfg.mid_block_add_attention {
        let _ = MidAttention::take(store, "encoder.mid_block.attentions.0", last_c, g)?;
    }
    let _ = ResnetBlock2D::take(store, "encoder.mid_block.resnets.1", last_c, last_c, g)?;
    let _ = GroupNorm::take(store, "encoder.conv_norm_out", last_c, g)?;
    let _ = Conv2d::take(store, "encoder.conv_out", 2 * cfg.latent_channels, last_c, 3)?;
    Ok(())
}

fn infer_vae_config(
    store: &super::formats::UnifiedTensorStore,
    is_bfl_ae: bool,
) -> Result<VaeConfig, String> {
    let conv_in = store
        .shape_of("decoder.conv_in.weight")
        .ok_or("vae: missing decoder.conv_in.weight")?;
    let conv_out = store
        .shape_of("decoder.conv_out.weight")
        .ok_or("vae: missing decoder.conv_out.weight")?;
    let latent_channels = conv_in[1];
    let out_channels = conv_out[0];
    let in_channels = store
        .shape_of("encoder.conv_in.weight")
        .map_or(out_channels, |s| s[1]);
    let mut block_out_channels = Vec::new();
    let layers_per_block = if is_bfl_ae {
        let mut levels = 0usize;
        while store.contains(&format!("decoder.up.{levels}.block.0.conv1.weight")) {
            let s = store
                .shape_of(&format!("decoder.up.{levels}.block.0.conv1.weight"))
                .unwrap();
            block_out_channels.push(s[0]);
            levels += 1;
        }
        if levels == 0 {
            return Err("vae (BFL ae): found 0 decoder.up.* levels".into());
        }
        let mut n_res = 0usize;
        while store.contains(&format!("decoder.up.0.block.{n_res}.conv1.weight")) {
            n_res += 1;
        }
        n_res.saturating_sub(1)
    } else {
        let mut levels = 0usize;
        while store.contains(&format!("decoder.up_blocks.{levels}.resnets.0.conv1.weight")) {
            let s = store
                .shape_of(&format!("decoder.up_blocks.{levels}.resnets.0.conv1.weight"))
                .unwrap();
            block_out_channels.push(s[0]);
            levels += 1;
        }
        if levels == 0 {
            return Err("vae: found 0 decoder.up_blocks.* levels".into());
        }
        block_out_channels.reverse();
        let mut n_res = 0usize;
        while store.contains(&format!("decoder.up_blocks.0.resnets.{n_res}.conv1.weight")) {
            n_res += 1;
        }
        n_res.saturating_sub(1)
    };
    let min_c = *block_out_channels.first().unwrap();
    let norm_num_groups = if min_c >= 32 && min_c.is_multiple_of(32) {
        32
    } else if min_c >= 4 && min_c.is_multiple_of(4) {
        4
    } else {
        1
    };
    let mid_block_add_attention = if is_bfl_ae {
        store.contains("decoder.mid.attn_1.norm.weight")
    } else {
        store.contains("decoder.mid_block.attentions.0.group_norm.weight")
    };
    Ok(VaeConfig {
        in_channels,
        out_channels,
        latent_channels,
        block_out_channels,
        layers_per_block,
        norm_num_groups,
        mid_block_add_attention,
        use_quant_conv: store.contains("quant_conv.weight"),
        use_post_quant_conv: store.contains("post_quant_conv.weight"),
        scaling_factor: 0.3611,
        shift_factor: 0.1159,
        batch_norm_eps: 1e-4,
        patch_size: [2, 2],
    })
}

fn take_conv_u(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<Conv2d, String> {
    let (_, weight) = store.take_f32(&format!("{prefix}.weight"), Some(&[c_out, c_in, k, k]))?;
    let bias = store.take_vec(&format!("{prefix}.bias"), c_out)?;
    Ok(Conv2d {
        key: format!("vae.{prefix}"),
        c_in,
        c_out,
        kh: k,
        kw: k,
        weight,
        bias,
    })
}

fn take_gn_u(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    channels: usize,
    groups: usize,
) -> Result<GroupNorm, String> {
    let weight = store.take_vec(&format!("{prefix}.weight"), channels)?;
    let bias = store.take_vec(&format!("{prefix}.bias"), channels)?;
    Ok(GroupNorm {
        key: format!("vae.{prefix}"),
        channels,
        groups,
        weight,
        bias,
    })
}

fn take_resnet_bfl(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    groups: usize,
) -> Result<ResnetBlock2D, String> {
    let norm1 = take_gn_u(store, &format!("{prefix}.norm1"), c_in, groups)?;
    let conv1 = take_conv_u(store, &format!("{prefix}.conv1"), c_out, c_in, 3)?;
    let norm2 = take_gn_u(store, &format!("{prefix}.norm2"), c_out, groups)?;
    let conv2 = take_conv_u(store, &format!("{prefix}.conv2"), c_out, c_out, 3)?;
    let conv_shortcut = if c_in != c_out {
        Some(take_conv_u(store, &format!("{prefix}.nin_shortcut"), c_out, c_in, 1)?)
    } else {
        None
    };
    Ok(ResnetBlock2D {
        norm1,
        conv1,
        norm2,
        conv2,
        conv_shortcut,
    })
}

fn take_mid_attn_bfl(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    c: usize,
    groups: usize,
) -> Result<MidAttention, String> {
    let group_norm = take_gn_u(store, &format!("{prefix}.norm"), c, groups)?;
    // BFL ae.safetensors stores q/k/v/proj_out as 1x1 convs [c, c, 1, 1] (identical memory to [c, c]).
    let (_, to_q_w) = store.take_f32(&format!("{prefix}.q.weight"), Some(&[c, c, 1, 1]))?;
    let to_q_b = store.take_vec(&format!("{prefix}.q.bias"), c)?;
    let (_, to_k_w) = store.take_f32(&format!("{prefix}.k.weight"), Some(&[c, c, 1, 1]))?;
    let to_k_b = store.take_vec(&format!("{prefix}.k.bias"), c)?;
    let (_, to_v_w) = store.take_f32(&format!("{prefix}.v.weight"), Some(&[c, c, 1, 1]))?;
    let to_v_b = store.take_vec(&format!("{prefix}.v.bias"), c)?;
    let (_, to_out_w) = store.take_f32(&format!("{prefix}.proj_out.weight"), Some(&[c, c, 1, 1]))?;
    let to_out_b = store.take_vec(&format!("{prefix}.proj_out.bias"), c)?;
    Ok(MidAttention {
        key: format!("vae.{prefix}"),
        group_norm,
        c,
        to_q_w,
        to_q_b,
        to_k_w,
        to_k_b,
        to_v_w,
        to_v_b,
        to_out_w,
        to_out_b,
    })
}

fn consume_bfl_encoder(
    store: &mut super::formats::UnifiedTensorStore,
    cfg: &VaeConfig,
) -> Result<(), String> {
    let g = cfg.norm_num_groups;
    let first_c = cfg.block_out_channels[0];
    let _ = take_conv_u(store, "encoder.conv_in", first_c, cfg.in_channels, 3)?;
    let mut prev_c = first_c;
    for (bi, &out_c) in cfg.block_out_channels.iter().enumerate() {
        for ri in 0..cfg.layers_per_block {
            let c_in = if ri == 0 { prev_c } else { out_c };
            let _ = take_resnet_bfl(store, &format!("encoder.down.{bi}.block.{ri}"), c_in, out_c, g)?;
            prev_c = out_c;
        }
        if bi + 1 < cfg.block_out_channels.len() {
            let _ = take_conv_u(store, &format!("encoder.down.{bi}.downsample.conv"), out_c, out_c, 3)?;
        }
    }
    let last_c = *cfg.block_out_channels.last().unwrap();
    let _ = take_resnet_bfl(store, "encoder.mid.block_1", last_c, last_c, g)?;
    if store.contains("encoder.mid.attn_1.norm.weight") {
        let _ = take_mid_attn_bfl(store, "encoder.mid.attn_1", last_c, g)?;
    }
    let _ = take_resnet_bfl(store, "encoder.mid.block_2", last_c, last_c, g)?;
    let _ = take_gn_u(store, "encoder.norm_out", last_c, g)?;
    let _ = take_conv_u(store, "encoder.conv_out", 2 * cfg.latent_channels, last_c, 3)?;
    Ok(())
}

fn take_resnet_diffusers_u(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    groups: usize,
) -> Result<ResnetBlock2D, String> {
    let norm1 = take_gn_u(store, &format!("{prefix}.norm1"), c_in, groups)?;
    let conv1 = take_conv_u(store, &format!("{prefix}.conv1"), c_out, c_in, 3)?;
    let norm2 = take_gn_u(store, &format!("{prefix}.norm2"), c_out, groups)?;
    let conv2 = take_conv_u(store, &format!("{prefix}.conv2"), c_out, c_out, 3)?;
    let conv_shortcut = if c_in != c_out {
        Some(take_conv_u(store, &format!("{prefix}.conv_shortcut"), c_out, c_in, 1)?)
    } else {
        None
    };
    Ok(ResnetBlock2D {
        norm1,
        conv1,
        norm2,
        conv2,
        conv_shortcut,
    })
}

fn take_mid_attn_diffusers_u(
    store: &mut super::formats::UnifiedTensorStore,
    prefix: &str,
    c: usize,
    groups: usize,
) -> Result<MidAttention, String> {
    let group_norm = take_gn_u(store, &format!("{prefix}.group_norm"), c, groups)?;
    let (_, to_q_w) = store.take_f32(&format!("{prefix}.to_q.weight"), Some(&[c, c]))?;
    let to_q_b = store.take_vec(&format!("{prefix}.to_q.bias"), c)?;
    let (_, to_k_w) = store.take_f32(&format!("{prefix}.to_k.weight"), Some(&[c, c]))?;
    let to_k_b = store.take_vec(&format!("{prefix}.to_k.bias"), c)?;
    let (_, to_v_w) = store.take_f32(&format!("{prefix}.to_v.weight"), Some(&[c, c]))?;
    let to_v_b = store.take_vec(&format!("{prefix}.to_v.bias"), c)?;
    let (_, to_out_w) = store.take_f32(&format!("{prefix}.to_out.0.weight"), Some(&[c, c]))?;
    let to_out_b = store.take_vec(&format!("{prefix}.to_out.0.bias"), c)?;
    Ok(MidAttention {
        key: format!("vae.{prefix}"),
        group_norm,
        c,
        to_q_w,
        to_q_b,
        to_k_w,
        to_k_b,
        to_v_w,
        to_v_b,
        to_out_w,
        to_out_b,
    })
}

fn consume_encoder_unified(
    store: &mut super::formats::UnifiedTensorStore,
    cfg: &VaeConfig,
) -> Result<(), String> {
    let g = cfg.norm_num_groups;
    let first_c = cfg.block_out_channels[0];
    let _ = take_conv_u(store, "encoder.conv_in", first_c, cfg.in_channels, 3)?;
    let mut prev_c = first_c;
    for (bi, &out_c) in cfg.block_out_channels.iter().enumerate() {
        for ri in 0..cfg.layers_per_block {
            let c_in = if ri == 0 { prev_c } else { out_c };
            let _ = take_resnet_diffusers_u(
                store,
                &format!("encoder.down_blocks.{bi}.resnets.{ri}"),
                c_in,
                out_c,
                g,
            )?;
            prev_c = out_c;
        }
        if bi + 1 < cfg.block_out_channels.len() {
            let _ = take_conv_u(
                store,
                &format!("encoder.down_blocks.{bi}.downsamplers.0.conv"),
                out_c,
                out_c,
                3,
            )?;
        }
    }
    let last_c = *cfg.block_out_channels.last().unwrap();
    let _ = take_resnet_diffusers_u(store, "encoder.mid_block.resnets.0", last_c, last_c, g)?;
    if cfg.mid_block_add_attention {
        let _ = take_mid_attn_diffusers_u(store, "encoder.mid_block.attentions.0", last_c, g)?;
    }
    let _ = take_resnet_diffusers_u(store, "encoder.mid_block.resnets.1", last_c, last_c, g)?;
    let _ = take_gn_u(store, "encoder.conv_norm_out", last_c, g)?;
    let _ = take_conv_u(store, "encoder.conv_out", 2 * cfg.latent_channels, last_c, 3)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::AutoencoderKl;

    #[test]
    fn tiles_cover_the_picture_with_the_overlap_and_without_a_spare_one() {
        let of = |total, tile| AutoencoderKl::tiles_along(total, tile, 8);
        assert_eq!((of(64, 64), of(96, 64), of(128, 64), of(192, 64), of(256, 64)), ((1, 64), (2, 52), (2, 68), (3, 70), (4, 70)));
        for tile in [16, 24, 32, 48, 64] {
            for total in 1..=520 {
                let (n, edge) = of(total, tile);
                assert!(edge <= tile + tile / 8 && edge <= total, "{total} in tiles of {tile}: {edge}");
                let starts: Vec<usize> = (0..n).map(|i| i * (total - edge) / (n - 1).max(1)).collect();
                assert_eq!(starts[n - 1] + edge, total);
                assert!(starts.windows(2).all(|s| s[1] > s[0] && s[1] + 8 <= s[0] + edge), "{total} in tiles of {tile}: {starts:?}");
            }
        }
    }
}
