//! Pure-Rust diffusers `AutoencoderKL` decoder (strictly validates all encoder & decoder tensors).

use std::path::Path;

use serde_json::Value;

use super::loader::{read_json, TensorStore};
use super::ops::{conv2d_nchw, group_norm_nchw, multihead_attention, silu, upsample_nearest_2x};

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
        })
    }

    pub fn scale_factor(&self) -> usize {
        1usize << self.block_out_channels.len().saturating_sub(1)
    }
}

struct Conv2d {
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
            c_in,
            c_out,
            kh: k,
            kw: k,
            weight,
            bias,
        })
    }

    fn forward(&self, x: &[f32], h: usize, w: usize, pad: usize) -> Vec<f32> {
        conv2d_nchw(x, self.c_in, h, w, &self.weight, &self.bias, self.c_out, self.kh, self.kw, pad)
    }
}

struct GroupNorm {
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
            channels,
            groups,
            weight,
            bias,
        })
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        group_norm_nchw(x, self.channels, h, w, self.groups, &self.weight, &self.bias, 1e-6)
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

    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut hidden = self.norm1.forward(x, h, w);
        for v in &mut hidden {
            *v = silu(*v);
        }
        hidden = self.conv1.forward(&hidden, h, w, 1);
        hidden = self.norm2.forward(&hidden, h, w);
        for v in &mut hidden {
            *v = silu(*v);
        }
        hidden = self.conv2.forward(&hidden, h, w, 1);
        let residual = match &self.conv_shortcut {
            Some(sc) => sc.forward(x, h, w, 0),
            None => x.to_vec(),
        };
        hidden
            .into_iter()
            .zip(residual)
            .map(|(a, b)| a + b)
            .collect()
    }
}

struct MidAttention {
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

    fn proj(x: &[f32], seq: usize, c: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * c];
        for s in 0..seq {
            let xs = &x[s * c..(s + 1) * c];
            for r in 0..c {
                let wr = &w[r * c..(r + 1) * c];
                let mut acc = b[r];
                for i in 0..c {
                    acc += xs[i] * wr[i];
                }
                out[s * c + r] = acc;
            }
        }
        out
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let c = self.c;
        let hw = h * w;
        let normed = self.group_norm.forward(x, h, w);
        // Transpose NCHW [c, hw] -> [hw, c]
        let mut seq_in = vec![0.0f32; hw * c];
        for ch in 0..c {
            for i in 0..hw {
                seq_in[i * c + ch] = normed[ch * hw + i];
            }
        }
        let q = Self::proj(&seq_in, hw, c, &self.to_q_w, &self.to_q_b);
        let k = Self::proj(&seq_in, hw, c, &self.to_k_w, &self.to_k_b);
        let v = Self::proj(&seq_in, hw, c, &self.to_v_w, &self.to_v_b);
        let attn = multihead_attention(&q, &k, &v, hw, 1, 1, c, None, false);
        let out_seq = Self::proj(&attn, hw, c, &self.to_out_w, &self.to_out_b);
        // Transpose back to [c, hw] and add residual
        let mut out = x.to_vec();
        for ch in 0..c {
            for i in 0..hw {
                out[ch * hw + i] += out_seq[i * c + ch];
            }
        }
        out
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
    pub tensors_loaded: usize,
}

impl AutoencoderKl {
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
            tensors_loaded,
        })
    }

    /// Decodes raw latents `[latent_channels, h_lat, w_lat]` (BEFORE `scaling_factor`/`shift_factor` inverse)
    /// into `[out_channels, h_out, w_out]` matching `ZImagePipeline` lines 593-595.
    pub fn decode_scaled(&self, latents: &[f32], h_lat: usize, w_lat: usize) -> Result<(usize, usize, Vec<f32>), String> {
        let scaled: Vec<f32> = latents
            .iter()
            .map(|&v| v / self.config.scaling_factor + self.config.shift_factor)
            .collect();
        self.decode(&scaled, h_lat, w_lat)
    }

    /// Decodes VAE-space latents `[latent_channels, h_lat, w_lat]` into `[out_channels, h_out, w_out]`.
    pub fn decode(&self, latents: &[f32], h_lat: usize, w_lat: usize) -> Result<(usize, usize, Vec<f32>), String> {
        let c_lat = self.config.latent_channels;
        if latents.len() != c_lat * h_lat * w_lat {
            return Err(format!(
                "vae.decode: expected {} elements ({c_lat}x{h_lat}x{w_lat}), got {}",
                c_lat * h_lat * w_lat,
                latents.len()
            ));
        }
        let z = match &self.post_quant_conv {
            Some(c) => c.forward(latents, h_lat, w_lat, 0),
            None => latents.to_vec(),
        };
        let mut h = h_lat;
        let mut w = w_lat;
        let mut x = self.conv_in.forward(&z, h, w, 1);
        x = self.mid_resnets[0].forward(&x, h, w);
        if let Some(attn) = &self.mid_attn {
            x = attn.forward(&x, h, w);
        }
        x = self.mid_resnets[1].forward(&x, h, w);
        for block in &self.up_blocks {
            for r in &block.resnets {
                x = r.forward(&x, h, w);
            }
            if let Some(up) = &block.upsampler {
                x = upsample_nearest_2x(&x, up.c_in, h, w);
                h *= 2;
                w *= 2;
                x = up.forward(&x, h, w, 1);
            }
        }
        x = self.conv_norm_out.forward(&x, h, w);
        for v in &mut x {
            *v = silu(*v);
        }
        x = self.conv_out.forward(&x, h, w, 1);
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
