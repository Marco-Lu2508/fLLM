//! `UNet2DConditionModel` of Stable Diffusion XL: residual blocks and cross-attention transformers on three resolutions.
//!
//! Everything runs through [`BackendSession`]; without an accelerator the caller opens one on the CPU backend, so there is one computation, not two.
//! Three things save work compared with the textbook order: keys and values of the prompt are computed once per picture ([`CrossKv`]), the time
//! embedding enters a residual block through the bias of its first convolution, and the bias of that convolution is merged into the projection.

use std::sync::Arc;

use serde_json::Value;

use crate::backend::DeviceBuffer;

use super::formats::UnifiedTensorStore;
use super::loader::TensorStore;
use super::ops::{BackendSession, Linear};
use super::WeightQuant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnetConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    /// Transformer blocks per attention layer of each resolution, 0: no attention there.
    pub transformer_layers: Vec<usize>,
    pub heads: Vec<usize>,
    pub cross_attention_dim: usize,
    pub addition_time_embed_dim: usize,
    pub addition_input_dim: usize,
    pub norm_groups: usize,
}

impl UnetConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let int = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("unet/config.json: '{k}' is missing"));
        let list = |k: &str, n: usize| -> Result<Vec<usize>, String> {
            match &v[k] {
                Value::Number(x) => Ok(vec![x.as_u64().unwrap_or(0) as usize; n]),
                Value::Array(a) if a.len() == n => Ok(a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()),
                other => Err(format!("unet/config.json: '{k}' = {other}, expected one number or {n}")),
            }
        };
        for (key, want) in [("addition_embed_type", "text_time"), ("mid_block_type", "UNetMidBlock2DCrossAttn"), ("act_fn", "silu")] {
            if v[key].as_str() != Some(want) {
                return Err(format!("unet/config.json: '{key}' = {}, only the UNet of Stable Diffusion XL ('{want}') is supported", v[key]));
            }
        }
        if v["use_linear_projection"].as_bool() != Some(true) {
            return Err("unet/config.json: use_linear_projection is not set, only the UNet of Stable Diffusion XL is supported".to_owned());
        }
        let block_out_channels: Vec<usize> =
            v["block_out_channels"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|x| x as usize).collect();
        let n = block_out_channels.len();
        let kinds = |k: &str| -> Vec<String> { v[k].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect() };
        let (down, up) = (kinds("down_block_types"), kinds("up_block_types"));
        let mut transformer_layers = list("transformer_layers_per_block", n)?;
        for (i, depth) in transformer_layers.iter_mut().enumerate() {
            let attention = match down.get(i).map(String::as_str) {
                Some("CrossAttnDownBlock2D") => true,
                Some("DownBlock2D") => false,
                other => return Err(format!("unet/config.json: unknown down block {other:?}")),
            };
            let mirrored = if attention { "CrossAttnUpBlock2D" } else { "UpBlock2D" };
            if up.get(n - 1 - i).map(String::as_str) != Some(mirrored) {
                return Err(format!("unet/config.json: up blocks {up:?} do not mirror the down blocks {down:?}"));
            }
            if !attention {
                *depth = 0;
            }
        }
        // (`attention_head_dim` of these models is the number of heads, a misnomer that diffusers keeps for compatibility)
        let heads = if v["num_attention_heads"].is_null() { list("attention_head_dim", n)? } else { list("num_attention_heads", n)? };
        Self {
            in_channels: int("in_channels")?,
            out_channels: int("out_channels")?,
            block_out_channels,
            layers_per_block: int("layers_per_block")?,
            transformer_layers,
            heads,
            cross_attention_dim: int("cross_attention_dim")?,
            addition_time_embed_dim: int("addition_time_embed_dim")?,
            addition_input_dim: int("projection_class_embeddings_input_dim")?,
            norm_groups: int("norm_num_groups")?,
        }
        .checked()
    }

    /// The configuration of a checkpoint in the original layout, from the shapes of its tensors.
    pub fn from_ldm_shapes(shape: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<Self, String> {
        let dim = |name: &str, at: usize| shape(name).and_then(|s| s.get(at).copied()).ok_or_else(|| format!("SDXL checkpoint: '{name}' is missing"));
        const LAYERS: usize = 2;
        let (mut channels, mut transformer_layers) = (Vec::new(), Vec::new());
        let mut cross_attention_dim = 0;
        while let Some(s) = shape(&format!("input_blocks.{}.0.out_layers.3.weight", 1 + channels.len() * (LAYERS + 1))) {
            let block = format!("input_blocks.{}.1.transformer_blocks", 1 + channels.len() * (LAYERS + 1));
            let depth = (0..).take_while(|i| shape(&format!("{block}.{i}.norm1.weight")).is_some()).count();
            if depth > 0 {
                cross_attention_dim = dim(&format!("{block}.0.attn2.to_k.weight"), 1)?;
            }
            channels.push(s[0]);
            transformer_layers.push(depth);
        }
        Self {
            in_channels: dim("input_blocks.0.0.weight", 1)?,
            out_channels: dim("out.2.weight", 0)?,
            heads: channels.iter().map(|c| (c / 64).max(1)).collect(),
            norm_groups: if channels.first().is_some_and(|c| c.is_multiple_of(32)) { 32 } else { 4 },
            block_out_channels: channels,
            layers_per_block: LAYERS,
            transformer_layers,
            cross_attention_dim,
            addition_time_embed_dim: 256,
            addition_input_dim: dim("label_emb.0.0.weight", 1)?,
        }
        .checked()
    }

    fn checked(self) -> Result<Self, String> {
        let ok = !self.block_out_channels.is_empty()
            && self.layers_per_block > 0
            && self.norm_groups > 0
            && self.transformer_layers.last().is_some_and(|&d| d > 0)
            && self.block_out_channels.iter().zip(&self.heads).all(|(&c, &h)| h > 0 && c.is_multiple_of(h) && c.is_multiple_of(self.norm_groups));
        if ok {
            Ok(self)
        } else {
            Err(format!("not a UNet of Stable Diffusion XL: {self:?}"))
        }
    }

    /// Values that the device holds at the same time while it computes one pass, without the weights (an upper estimate).
    pub fn working_values(&self, h_lat: usize, w_lat: usize, text_len: usize) -> u64 {
        let pixels = (h_lat * w_lat) as u64;
        let level = |i: usize| (pixels >> (2 * i)) * self.block_out_channels[i] as u64;
        let levels = 0..self.block_out_channels.len();
        let skips: u64 = levels.clone().map(|i| level(i) * (self.layers_per_block as u64 + 1)).sum();
        // an up block joins its input and the skip connection: up to three times its width, in five buffers; a transformer block takes 4 + 3 * 4
        let work = levels.clone().map(|i| level(i) * 16).max().unwrap_or(0);
        let blocks = |i: usize| (self.transformer_layers[i] * (2 * self.layers_per_block + 1)) as u64;
        let mid = *self.transformer_layers.last().unwrap_or(&0) as u64 * *self.block_out_channels.last().unwrap_or(&0) as u64;
        let text: u64 = levels.map(|i| blocks(i) * self.block_out_channels[i] as u64).sum::<u64>() + mid;
        // the prompt and the negative prompt go through the UNet together
        2 * (skips + work + 2 * text * text_len as u64)
    }
}

/// The name of a layer in the original layout of Stability AI (`input_blocks.4.1.proj_in`), `None` if `name` is no layer of the UNet.
pub fn ldm_name(name: &str, cfg: &UnetConfig) -> Option<String> {
    let per_level = cfg.layers_per_block + 1;
    let resnet = |tail: &str| {
        Some(match tail {
            "norm1" => "in_layers.0",
            "conv1" => "in_layers.2",
            "time_emb_proj" => "emb_layers.1",
            "norm2" => "out_layers.0",
            "conv2" => "out_layers.3",
            "conv_shortcut" => "skip_connection",
            _ => return None,
        })
    };
    // `kind.index.rest`
    let part = |s: &str| -> Option<(String, usize, String)> {
        let (kind, rest) = s.split_once('.')?;
        let (index, rest) = rest.split_once('.')?;
        Some((kind.to_owned(), index.parse().ok()?, rest.to_owned()))
    };
    let simple = match name {
        "conv_in" => "input_blocks.0.0",
        "time_embedding.linear_1" => "time_embed.0",
        "time_embedding.linear_2" => "time_embed.2",
        "add_embedding.linear_1" => "label_emb.0.0",
        "add_embedding.linear_2" => "label_emb.0.2",
        "conv_norm_out" => "out.0",
        "conv_out" => "out.2",
        _ => "",
    };
    if !simple.is_empty() {
        return Some(simple.to_owned());
    }
    if let Some(rest) = name.strip_prefix("mid_block.") {
        let (kind, j, tail) = part(rest)?;
        return match kind.as_str() {
            "resnets" => Some(format!("middle_block.{}.{}", 2 * j, resnet(&tail)?)),
            "attentions" => Some(format!("middle_block.1.{tail}")),
            _ => None,
        };
    }
    let (side, level, rest) = part(name)?;
    let (kind, j, tail) = part(&rest)?;
    let (blocks, first, sampler) = match side.as_str() {
        "down_blocks" => ("input_blocks", 1 + level * per_level, format!("input_blocks.{}.0.op", (level + 1) * per_level)),
        "up_blocks" => {
            let attention = *cfg.transformer_layers.get(cfg.transformer_layers.len().checked_sub(level + 1)?)? > 0;
            let at = level * per_level;
            ("output_blocks", at, format!("output_blocks.{}.{}.conv", at + per_level - 1, 1 + usize::from(attention)))
        }
        _ => return None,
    };
    match kind.as_str() {
        "resnets" => Some(format!("{blocks}.{}.0.{}", first + j, resnet(&tail)?)),
        "attentions" => Some(format!("{blocks}.{}.1.{tail}", first + j)),
        "downsamplers" | "upsamplers" if tail == "conv" => Some(sampler),
        _ => None,
    }
}

/// Where the tensors come from: a component folder in the diffusers layout, or a checkpoint in the original one.
pub enum UnetSource<'a> {
    Diffusers(&'a mut TensorStore),
    Ldm(&'a mut UnifiedTensorStore),
}

struct Reader<'a, 'b> {
    source: &'b mut UnetSource<'a>,
    cfg: &'b UnetConfig,
    quant: WeightQuant,
}

impl Reader<'_, '_> {
    fn ldm(&self, name: &str) -> Result<String, String> {
        ldm_name(name, self.cfg).ok_or_else(|| format!("unet: no name for '{name}' in the original layout"))
    }

    fn values(&mut self, layer: &str, kind: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let ldm = self.ldm(layer)?;
        match &mut *self.source {
            UnetSource::Diffusers(s) => s.take_f32(&format!("{layer}.{kind}"), Some(shape)),
            UnetSource::Ldm(s) => s.take_f32(&format!("{ldm}.{kind}"), Some(shape)),
        }
        .map(|(_, data)| data)
    }

    fn linear(&mut self, layer: &str, out: usize, input: usize, bias: bool) -> Result<Linear, String> {
        let ldm = self.ldm(layer)?;
        match &mut *self.source {
            UnetSource::Diffusers(s) => s.take_linear(layer, out, input, bias, self.quant),
            UnetSource::Ldm(s) => s.take_linear_named(&ldm, &format!("{layer}.weight"), out, input, bias, self.quant, false),
        }
    }
}

/// `n` pictures of `h x w` latent pixels, one behind the other in every buffer (the prompt and the negative prompt of one step).
#[derive(Clone, Copy, PartialEq)]
struct Size {
    n: usize,
    h: usize,
    w: usize,
}

impl Size {
    /// Pixels of all pictures.
    fn pixels(self) -> usize {
        self.n * self.h * self.w
    }
}

/// Picture `i` of a buffer with `len` values per picture; the memory is shared.
fn part(buf: &DeviceBuffer, i: usize, len: usize) -> Result<DeviceBuffer, String> {
    buf.slice(i * len * 4, len * 4).map_err(|e| format!("unet: {e}"))
}

enum ConvWeight<'a> {
    Model(&'a [f32]),
    Merged(Arc<Vec<f32>>),
}

impl std::ops::Deref for ConvWeight<'_> {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match self {
            Self::Model(w) => w,
            Self::Merged(w) => w,
        }
    }
}

struct Conv {
    key: [String; 2],
    c_in: usize,
    c_out: usize,
    k: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv {
    fn take(r: &mut Reader, layer: &str, c_out: usize, c_in: usize, k: usize) -> Result<Self, String> {
        Ok(Self {
            key: [format!("unet.{layer}.w"), format!("unet.{layer}.b")],
            c_in,
            c_out,
            k,
            weight: r.values(layer, "weight", &[c_out, c_in, k, k])?,
            bias: r.values(layer, "bias", &[c_out])?,
        })
    }

    fn name(&self) -> &str {
        self.key[0].trim_start_matches("unet.").trim_end_matches(".w")
    }

    /// Name and values of the weight for this request: that of the model, or the one with the LoRA adapters added.
    fn weight(&self, s: &mut BackendSession) -> Result<(String, ConvWeight<'_>), String> {
        let base = &self.key[0];
        match super::lora::current_loras().and_then(|set| set.merged(self.name(), &self.weight)) {
            Some(sum) => {
                let key = format!("lora.merged.{base}");
                s.ensure_vec_instead_of(base, &key, &sum)?;
                Ok((key, ConvWeight::Merged(sum)))
            }
            None => Ok((base.clone(), ConvWeight::Model(&self.weight))),
        }
    }

    fn forward(&self, x: &DeviceBuffer, size: Size, slot: &'static str, s: &mut BackendSession) -> Result<DeviceBuffer, String> {
        let mut out = s.scratch_buf(slot, self.c_out * size.pixels())?;
        self.forward_into(x, size, &mut out, s)?;
        Ok(out)
    }

    fn forward_into(&self, x: &DeviceBuffer, size: Size, out: &mut DeviceBuffer, s: &mut BackendSession) -> Result<(), String> {
        let (wk, weight) = self.weight(s)?;
        let Size { n, h, w } = size;
        for i in 0..n {
            let (x, mut y) = (part(x, i, self.c_in * h * w)?, part(out, i, self.c_out * h * w)?);
            s.conv2d_nchw_dev(&wk, &weight, &self.key[1], &self.bias, &x, self.c_in, h, w, self.c_out, self.k, self.k, self.k / 2, &mut y)?;
        }
        Ok(())
    }
}

struct Norm {
    key: [String; 2],
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn take(r: &mut Reader, layer: &str, channels: usize) -> Result<Self, String> {
        Ok(Self {
            key: [format!("unet.{layer}.w"), format!("unet.{layer}.b")],
            weight: r.values(layer, "weight", &[channels])?,
            bias: r.values(layer, "bias", &[channels])?,
        })
    }

    fn group(&self, x: &DeviceBuffer, size: Size, groups: usize, eps: f32, slot: &'static str, s: &mut BackendSession) -> Result<DeviceBuffer, String> {
        let (c, Size { n, h, w }) = (self.weight.len(), size);
        let out = s.scratch_buf(slot, c * size.pixels())?;
        let [wk, bk] = &self.key;
        for i in 0..n {
            let (x, mut y) = (part(x, i, c * h * w)?, part(&out, i, c * h * w)?);
            s.group_norm_nchw_dev(wk, &self.weight, bk, &self.bias, &x, c, h, w, groups, eps, &mut y)?;
        }
        Ok(out)
    }

    /// `silu(norm(x))`; `other` holds the step between on a backend without the joint kernel.
    fn group_silu(
        &self,
        x: &DeviceBuffer,
        size: Size,
        groups: usize,
        [slot, other]: [&'static str; 2],
        s: &mut BackendSession,
    ) -> Result<DeviceBuffer, String> {
        let (c, Size { n, h, w }) = (self.weight.len(), size);
        let mut out = s.scratch_buf(slot, c * size.pixels())?;
        let [wk, bk] = &self.key;
        for i in 0..n {
            let (one, mut y) = (part(x, i, c * h * w)?, part(&out, i, c * h * w)?);
            if !s.group_norm_silu_dev((wk, &self.weight), (bk, &self.bias), &one, (c, h, w), groups, RESNET_EPS, &mut y)? {
                let normed = self.group(x, size, groups, RESNET_EPS, other, s)?;
                s.silu_dev(&normed, c * size.pixels(), &mut out)?;
                s.return_scratch(other, normed);
                break;
            }
        }
        Ok(out)
    }

    fn layer(&self, x: &DeviceBuffer, rows: usize, out: &mut DeviceBuffer, s: &mut BackendSession) -> Result<(), String> {
        let [wk, bk] = &self.key;
        s.layer_norm_affine_dev(wk, &self.weight, bk, &self.bias, x, rows, self.weight.len(), 1e-5, out)
    }
}

const RESNET_EPS: f32 = 1e-5;

struct Resnet {
    norm1: Norm,
    conv1: Conv,
    /// Projection of the time embedding; its bias contains the one of `conv1`.
    time: Linear,
    norm2: Norm,
    conv2: Conv,
    shortcut: Option<Conv>,
    /// Place in [`Conditioning::biases`].
    index: usize,
}

impl Resnet {
    fn take(r: &mut Reader, layer: &str, c_in: usize, c_out: usize, temb: usize) -> Result<Self, String> {
        let conv1 = Conv::take(r, &format!("{layer}.conv1"), c_out, c_in, 3)?;
        let mut time = r.linear(&format!("{layer}.time_emb_proj"), c_out, temb, true)?;
        for (t, c) in time.bias.iter_mut().flatten().zip(&conv1.bias) {
            *t += c;
        }
        Ok(Self {
            norm1: Norm::take(r, &format!("{layer}.norm1"), c_in)?,
            conv1,
            time,
            norm2: Norm::take(r, &format!("{layer}.norm2"), c_out)?,
            conv2: Conv::take(r, &format!("{layer}.conv2"), c_out, c_out, 3)?,
            index: 0,
            shortcut: if c_in == c_out { None } else { Some(Conv::take(r, &format!("{layer}.conv_shortcut"), c_out, c_in, 1)?) },
        })
    }

    /// The time embedding of this step is the bias of the first convolution.
    fn forward(&self, x: &DeviceBuffer, now: &Now, size: Size, slot: &'static str, s: &mut BackendSession) -> Result<DeviceBuffer, String> {
        let Size { n, h, w } = size;
        let (c, groups) = (&self.conv1, now.groups);
        let a = self.norm1.group_silu(x, size, groups, ["un_r1", "un_r2"], s)?;
        let b = s.scratch_buf("un_r2", c.c_out * size.pixels())?;
        let (wk, weight) = c.weight(s)?;
        for i in 0..n {
            let bias = part(&now.cond.biases[self.index], now.step * n + i, c.c_out)?;
            let (a, mut b) = (part(&a, i, c.c_in * h * w)?, part(&b, i, c.c_out * h * w)?);
            s.conv2d_nchw_bias_dev(&wk, &weight, &bias, &a, c.c_in, h, w, c.c_out, 3, 1, &mut b)?;
        }
        s.return_scratch("un_r1", a);
        let a = self.norm2.group_silu(&b, size, groups, ["un_r1", "un_r3"], s)?;
        s.return_scratch("un_r2", b);
        let mut out = self.conv2.forward(&a, size, slot, s)?;
        s.return_scratch("un_r1", a);
        if let Some(sc) = &self.shortcut {
            let b = sc.forward(x, size, "un_r2", s)?;
            s.residual_add_dev(&mut out, &b, c.c_out * size.pixels(), 1.0)?;
            s.return_scratch("un_r2", b);
        } else {
            s.residual_add_dev(&mut out, x, c.c_out * size.pixels(), 1.0)?;
        }
        Ok(out)
    }
}

/// `out = layer(x)`; the weight is kept on the device under its name.
fn linear(l: &Linear, x: &DeviceBuffer, rows: usize, out: &mut DeviceBuffer, s: &mut BackendSession) -> Result<(), String> {
    s.linear_dev(&key(l), l, x, rows, out)
}

fn key(l: &Linear) -> String {
    format!("unet.{}", l.weight.name())
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}

impl Attention {
    fn take(r: &mut Reader, layer: &str, dim: usize, context: usize) -> Result<Self, String> {
        Ok(Self {
            q: r.linear(&format!("{layer}.to_q"), dim, dim, false)?,
            k: r.linear(&format!("{layer}.to_k"), dim, context, false)?,
            v: r.linear(&format!("{layer}.to_v"), dim, context, false)?,
            out: r.linear(&format!("{layer}.to_out.0"), dim, dim, true)?,
        })
    }

    fn linears(&self) -> [&Linear; 4] {
        [&self.q, &self.k, &self.v, &self.out]
    }
}

struct Block {
    norms: [Norm; 3],
    attn1: Attention,
    attn2: Attention,
    /// The two halves of `ff.net.0.proj`: value and gate.
    ff_up: Linear,
    ff_gate: Linear,
    ff_out: Linear,
}

/// Suffixes of the two halves of `ff.net.0.proj`, which adapters name as one layer.
pub const FF_HALVES: [&str; 2] = ["value", "gate"];

impl Block {
    fn take(r: &mut Reader, layer: &str, dim: usize, context: usize) -> Result<Self, String> {
        let proj = format!("{layer}.ff.net.0.proj");
        let both = r.linear(&proj, 8 * dim, dim, true)?;
        let bias = both.bias.unwrap_or_default();
        let half = |i: usize| -> Result<Linear, String> {
            Ok(Linear {
                weight: both.weight.slice_rows(&format!("{proj}.{}.weight", FF_HALVES[i]), i * 4 * dim, 4 * dim)?,
                bias: Some(bias[i * 4 * dim..][..4 * dim].to_vec()),
            })
        };
        Ok(Self {
            norms: [
                Norm::take(r, &format!("{layer}.norm1"), dim)?,
                Norm::take(r, &format!("{layer}.norm2"), dim)?,
                Norm::take(r, &format!("{layer}.norm3"), dim)?,
            ],
            attn1: Attention::take(r, &format!("{layer}.attn1"), dim, dim)?,
            attn2: Attention::take(r, &format!("{layer}.attn2"), dim, context)?,
            ff_up: half(0)?,
            ff_gate: half(1)?,
            ff_out: r.linear(&format!("{layer}.ff.net.2"), dim, 4 * dim, true)?,
        })
    }

    fn linears(&self) -> impl Iterator<Item = &Linear> {
        self.attn1.linears().into_iter().chain(self.attn2.linears()).chain([&self.ff_up, &self.ff_gate, &self.ff_out])
    }

    /// `x`: the tokens of all pictures, `text`: keys and values of the prompt of each. Products take all rows at once, attention one picture.
    fn forward(&self, x: &mut DeviceBuffer, one: usize, heads: usize, text: &[&[DeviceBuffer; 2]], text_len: usize, s: &mut BackendSession) -> Result<(), String> {
        let dim = self.norms[0].weight.len();
        let rows = text.len() * one;
        let (n, head_dim) = (rows * dim, dim / heads);
        let mut normed = s.scratch_buf("un_n", n)?;
        let mut q = s.scratch_buf("un_q", n)?;
        let mut y = s.scratch_buf("un_y", n)?;

        self.norms[0].layer(x, rows, &mut normed, s)?;
        let (mut k, mut v) = (s.scratch_buf("un_k", n)?, s.scratch_buf("un_v", n)?);
        let a = &self.attn1;
        let keys = [key(&a.q), key(&a.k), key(&a.v)];
        s.linear_group_dev(&normed, rows, &mut [(&keys[0], &a.q, &mut q), (&keys[1], &a.k, &mut k), (&keys[2], &a.v, &mut v)])?;
        for i in 0..text.len() {
            let of = |b: &DeviceBuffer| part(b, i, one * dim);
            s.attn_bidirectional_dev(&of(&q)?, &of(&k)?, &of(&v)?, one, heads, heads, head_dim, &mut of(&y)?)?;
        }
        s.return_scratch("un_k", k);
        s.return_scratch("un_v", v);
        linear(&a.out, &y, rows, &mut normed, s)?;
        s.residual_add_dev(x, &normed, n, 1.0)?;

        self.norms[1].layer(x, rows, &mut normed, s)?;
        linear(&self.attn2.q, &normed, rows, &mut q, s)?;
        for (i, [k, v]) in text.iter().enumerate() {
            let of = |b: &DeviceBuffer| part(b, i, one * dim);
            s.wan_attn_cross_dev(&of(&q)?, k, v, one, text_len, heads, heads, head_dim, &mut of(&y)?)?;
        }
        linear(&self.attn2.out, &y, rows, &mut normed, s)?;
        s.residual_add_dev(x, &normed, n, 1.0)?;
        s.return_scratch("un_q", q);

        self.norms[2].layer(x, rows, &mut normed, s)?;
        let (mut up, mut gate, mut glu) = (s.scratch_buf("un_f1", 4 * n)?, s.scratch_buf("un_f2", 4 * n)?, s.scratch_buf("un_f3", 4 * n)?);
        let keys = [key(&self.ff_up), key(&self.ff_gate)];
        s.linear_group_dev(&normed, rows, &mut [(&keys[0], &self.ff_up, &mut up), (&keys[1], &self.ff_gate, &mut gate)])?;
        s.geglu_erf_dev(&gate, &up, 4 * n, &mut glu)?;
        linear(&self.ff_out, &glu, rows, &mut y, s)?;
        s.residual_add_dev(x, &y, n, 1.0)?;
        for (slot, buf) in [("un_n", normed), ("un_y", y), ("un_f1", up), ("un_f2", gate), ("un_f3", glu)] {
            s.return_scratch(slot, buf);
        }
        Ok(())
    }
}

struct Transformer {
    norm: Norm,
    proj_in: Linear,
    blocks: Vec<Block>,
    proj_out: Linear,
    heads: usize,
    /// Number of the first block among all of the UNet, for [`CrossKv`].
    first: usize,
}

impl Transformer {
    fn take(r: &mut Reader, layer: &str, level: usize, count: &mut usize) -> Result<Self, String> {
        let (dim, depth, heads) = (r.cfg.block_out_channels[level], r.cfg.transformer_layers[level], r.cfg.heads[level]);
        let context = r.cfg.cross_attention_dim;
        let first = *count;
        *count += depth;
        Ok(Self {
            norm: Norm::take(r, &format!("{layer}.norm"), dim)?,
            proj_in: r.linear(&format!("{layer}.proj_in"), dim, dim, true)?,
            blocks: (0..depth).map(|i| Block::take(r, &format!("{layer}.transformer_blocks.{i}"), dim, context)).collect::<Result<_, _>>()?,
            proj_out: r.linear(&format!("{layer}.proj_out"), dim, dim, true)?,
            heads,
            first,
        })
    }

    fn forward(&self, x: &mut DeviceBuffer, size: Size, now: &Now, s: &mut BackendSession) -> Result<(), String> {
        let (one, rows, dim) = (size.h * size.w, size.pixels(), self.norm.weight.len());
        let normed = self.norm.group(x, size, now.groups, 1e-6, "un_t1", s)?;
        let mut flat = s.scratch_buf("un_t2", rows * dim)?;
        for i in 0..size.n {
            s.transpose_2d_dev(&part(&normed, i, one * dim)?, dim, one, &mut part(&flat, i, one * dim)?)?;
        }
        let mut tokens = normed;
        linear(&self.proj_in, &flat, rows, &mut tokens, s)?;
        for (i, block) in self.blocks.iter().enumerate() {
            let text: Vec<_> = now.cond.texts.iter().map(|t| &t.blocks[self.first + i]).collect();
            block.forward(&mut tokens, one, self.heads, &text, now.cond.texts[0].len, s)?;
        }
        linear(&self.proj_out, &tokens, rows, &mut flat, s)?;
        for i in 0..size.n {
            s.transpose_2d_dev(&part(&flat, i, one * dim)?, one, dim, &mut part(&tokens, i, one * dim)?)?;
        }
        s.residual_add_dev(x, &tokens, rows * dim, 1.0)?;
        s.return_scratch("un_t1", tokens);
        s.return_scratch("un_t2", flat);
        Ok(())
    }
}

/// Everything that is computed once per request: the prompts, and the time embedding of every step at the places where it enters.
pub struct Conditioning {
    texts: Vec<CrossKv>,
    /// Per resnet `[steps, prompts, c_out]`. As one product of many rows; one row per step and layer cost 3 ms each on a T4.
    biases: Vec<DeviceBuffer>,
}

impl Conditioning {
    pub fn release(self, s: &mut BackendSession) {
        self.texts.into_iter().for_each(|t| t.release(s));
        self.biases.into_iter().for_each(|b| s.free_buf(b));
    }
}

/// What the layers need to know about the current step.
struct Now<'a> {
    cond: &'a Conditioning,
    step: usize,
    groups: usize,
}

/// Keys and values of one prompt for every cross-attention, on the device. They do not depend on the step.
pub struct CrossKv {
    blocks: Vec<[DeviceBuffer; 2]>,
    len: usize,
}

impl CrossKv {
    pub fn release(self, s: &mut BackendSession) {
        self.blocks.into_iter().flatten().for_each(|b| s.free_buf(b));
    }
}

struct Level {
    resnets: Vec<Resnet>,
    attentions: Vec<Transformer>,
    sampler: Option<Conv>,
}

pub struct SdxlUnet {
    pub config: UnetConfig,
    conv_in: Conv,
    time: [Linear; 2],
    add: [Linear; 2],
    down: Vec<Level>,
    mid: ([Resnet; 2], Transformer),
    up: Vec<Level>,
    norm_out: Norm,
    conv_out: Conv,
}

const SKIP_SLOTS: [&str; 16] = [
    "un_s0", "un_s1", "un_s2", "un_s3", "un_s4", "un_s5", "un_s6", "un_s7", "un_s8", "un_s9", "un_s10", "un_s11", "un_s12", "un_s13", "un_s14", "un_s15",
];

impl SdxlUnet {
    pub fn load(mut source: UnetSource, config: UnetConfig, quant: WeightQuant) -> Result<Self, String> {
        let cfg = &config;
        let channels = &cfg.block_out_channels;
        let (n, layers) = (channels.len(), cfg.layers_per_block);
        if n * (layers + 1) > SKIP_SLOTS.len() {
            return Err(format!("unet: {n} resolutions with {layers} layers are more than any known model has"));
        }
        let mut r = Reader { source: &mut source, cfg, quant };
        let r = &mut r;
        let temb = 4 * channels[0];
        let conv_in = Conv::take(r, "conv_in", channels[0], cfg.in_channels, 3)?;
        let time = [r.linear("time_embedding.linear_1", temb, channels[0], true)?, r.linear("time_embedding.linear_2", temb, temb, true)?];
        let add = [r.linear("add_embedding.linear_1", temb, cfg.addition_input_dim, true)?, r.linear("add_embedding.linear_2", temb, temb, true)?];
        let mut count = 0;
        let mut skips = vec![channels[0]];
        let mut c = channels[0];
        let mut down = Vec::with_capacity(n);
        for (i, &out) in channels.iter().enumerate() {
            let mut level = Level { resnets: Vec::new(), attentions: Vec::new(), sampler: None };
            for j in 0..layers {
                level.resnets.push(Resnet::take(r, &format!("down_blocks.{i}.resnets.{j}"), c, out, temb)?);
                if cfg.transformer_layers[i] > 0 {
                    level.attentions.push(Transformer::take(r, &format!("down_blocks.{i}.attentions.{j}"), i, &mut count)?);
                }
                c = out;
                skips.push(c);
            }
            if i + 1 < n {
                level.sampler = Some(Conv::take(r, &format!("down_blocks.{i}.downsamplers.0.conv"), c, c, 3)?);
                skips.push(c);
            }
            down.push(level);
        }
        let mid = (
            [Resnet::take(r, "mid_block.resnets.0", c, c, temb)?, Resnet::take(r, "mid_block.resnets.1", c, c, temb)?],
            Transformer::take(r, "mid_block.attentions.0", n - 1, &mut count)?,
        );
        let mut up = Vec::with_capacity(n);
        for (i, at) in (0..n).rev().enumerate() {
            let mut level = Level { resnets: Vec::new(), attentions: Vec::new(), sampler: None };
            for j in 0..=layers {
                let skip = skips.pop().ok_or("unet: more up than down blocks")?;
                level.resnets.push(Resnet::take(r, &format!("up_blocks.{i}.resnets.{j}"), c + skip, channels[at], temb)?);
                if cfg.transformer_layers[at] > 0 {
                    level.attentions.push(Transformer::take(r, &format!("up_blocks.{i}.attentions.{j}"), at, &mut count)?);
                }
                c = channels[at];
            }
            if at > 0 {
                level.sampler = Some(Conv::take(r, &format!("up_blocks.{i}.upsamplers.0.conv"), c, c, 3)?);
            }
            up.push(level);
        }
        let norm_out = Norm::take(r, "conv_norm_out", c)?;
        let conv_out = Conv::take(r, "conv_out", cfg.out_channels, c, 3)?;
        let mut unet = Self { conv_in, time, add, down, mid, up, norm_out, conv_out, config };
        let resnets = unet.down.iter_mut().chain(&mut unet.up).flat_map(|l| &mut l.resnets).chain(&mut unet.mid.0);
        resnets.enumerate().for_each(|(i, r)| r.index = i);
        Ok(unet)
    }

    fn transformers(&self) -> impl Iterator<Item = &Transformer> {
        self.down.iter().flat_map(|l| &l.attentions).chain([&self.mid.1]).chain(self.up.iter().flat_map(|l| &l.attentions))
    }

    pub fn linears(&self) -> Vec<&Linear> {
        self.time
            .iter()
            .chain(&self.add)
            .chain(self.resnets().map(|r| &r.time))
            .chain(self.transformers().flat_map(|t| [&t.proj_in, &t.proj_out].into_iter().chain(t.blocks.iter().flat_map(Block::linears))))
            .collect()
    }

    /// Name, inputs (`in * k * k`) and outputs of every convolution, for LoRA adapters.
    pub fn conv_layers(&self) -> Vec<(String, usize, usize)> {
        let levels = || self.down.iter().chain(&self.up);
        [&self.conv_in, &self.conv_out]
            .into_iter()
            .chain(levels().filter_map(|l| l.sampler.as_ref()))
            .chain(self.resnets().flat_map(|r| [&r.conv1, &r.conv2].into_iter().chain(&r.shortcut)))
            .map(|c| (c.name().to_owned(), c.c_in * c.k * c.k, c.c_out))
            .collect()
    }

    /// Keys and values of the prompt `context` (`len` rows) for every block.
    pub fn cross_kv(&self, context: &[f32], len: usize, s: &mut BackendSession) -> Result<CrossKv, String> {
        if context.len() != len * self.config.cross_attention_dim {
            return Err(format!("unet: {} prompt values, expected {len} x {}", context.len(), self.config.cross_attention_dim));
        }
        let text = s.upload_new(context)?;
        let mut blocks = Vec::new();
        for block in self.transformers().flat_map(|t| &t.blocks) {
            let a = &block.attn2;
            let elems = len * a.k.weight.rows();
            let mut kv = [s.alloc_buf(elems)?, s.alloc_buf(elems)?];
            let [k, v] = &mut kv;
            let keys = [key(&a.k), key(&a.v)];
            s.linear_group_dev(&text, len, &mut [(&keys[0], &a.k, k), (&keys[1], &a.v, v)])?;
            blocks.push(kv);
        }
        s.free_buf(text);
        Ok(CrossKv { blocks, len })
    }

    /// `prompts`: hidden states (`len` rows) and pooled output of each prompt; `times`: the time steps of the request.
    pub fn condition(&self, prompts: &[(&[f32], &[f32])], len: usize, time_ids: &[f32], times: &[f32], s: &mut BackendSession) -> Result<Conditioning, String> {
        let cfg = &self.config;
        let texts = prompts.iter().map(|(text, _)| self.cross_kv(text, len, s)).collect::<Result<_, _>>()?;
        let sizes: Vec<f32> = time_ids.iter().flat_map(|&t| sinusoidal(t, cfg.addition_time_embed_dim)).collect();
        let mut added = Vec::new();
        for (_, pooled) in prompts {
            if pooled.len() + sizes.len() != cfg.addition_input_dim {
                return Err(format!("unet: {} added values, expected {}", pooled.len() + sizes.len(), cfg.addition_input_dim));
            }
            added.extend(pooled.iter().chain(&sizes));
        }
        let added = mlp(&self.add, &added, prompts.len(), s)?;
        let time: Vec<f32> = times.iter().flat_map(|&t| sinusoidal(t, cfg.block_out_channels[0])).collect();
        let time = mlp(&self.time, &time, times.len(), s)?;
        let dim = 4 * cfg.block_out_channels[0];
        let sums: Vec<f32> = time.chunks_exact(dim).flat_map(|t| added.chunks_exact(dim).flat_map(move |a| t.iter().zip(a).map(|(t, a)| t + a))).collect();
        let (rows, sums) = (times.len() * prompts.len(), s.upload_new(&sums)?);
        let mut temb = s.alloc_buf(rows * dim)?;
        s.silu_dev(&sums, rows * dim, &mut temb)?;
        s.free_buf(sums);
        let mut biases = Vec::new();
        for resnet in self.resnets() {
            let mut bias = s.alloc_buf(rows * resnet.conv1.c_out)?;
            linear(&resnet.time, &temb, rows, &mut bias, s)?;
            biases.push(bias);
        }
        s.free_buf(temb);
        Ok(Conditioning { texts, biases })
    }

    fn resnets(&self) -> impl Iterator<Item = &Resnet> {
        self.down.iter().chain(&self.up).flat_map(|l| &l.resnets).chain(&self.mid.0)
    }

    /// One pass at step number `step`: `out` gets the predictions `[prompts, out_channels, h, w]` for the latents `x` (`[in_channels, h, w]`).
    pub fn forward(&self, x: &DeviceBuffer, (h, w): (usize, usize), step: usize, cond: &Conditioning, out: &mut DeviceBuffer, s: &mut BackendSession) -> Result<(), String> {
        let now = &Now { cond, step, groups: self.config.norm_groups };
        let n = cond.texts.len();

        // Every result of the way down is also a skip connection, so it stays in a buffer of its own.
        let start = Size { n, h, w };
        let mut size = start;
        let first = s.scratch_buf(SKIP_SLOTS[0], self.conv_in.c_out * size.pixels())?;
        let len = self.conv_in.c_out * h * w;
        self.conv_in.forward_into(x, Size { n: 1, h, w }, &mut part(&first, 0, len)?, s)?;
        for i in 1..n {
            s.copy_f32_range(&mut part(&first, i, len)?, 0, &first, 0, len)?;
        }
        let mut skips = vec![(first, self.conv_in.c_out)];
        for level in &self.down {
            for (j, resnet) in level.resnets.iter().enumerate() {
                let mut y = resnet.forward(&skips[skips.len() - 1].0, now, size, SKIP_SLOTS[skips.len()], s)?;
                if let Some(attention) = level.attentions.get(j) {
                    attention.forward(&mut y, size, now, s)?;
                }
                skips.push((y, resnet.conv2.c_out));
            }
            if let Some(c) = &level.sampler {
                let small = Size { n, h: size.h.div_ceil(2), w: size.w.div_ceil(2) };
                let y = s.scratch_buf(SKIP_SLOTS[skips.len()], c.c_out * small.pixels())?;
                let (wk, weight) = c.weight(s)?;
                for i in 0..n {
                    let (from, mut to) = (part(&skips[skips.len() - 1].0, i, c.c_in * size.h * size.w)?, part(&y, i, c.c_out * small.h * small.w)?);
                    s.conv2d_s2_pad1_dev((&wk, &weight), (&c.key[1], &c.bias), &from, c.c_in, size.h, size.w, c.c_out, &mut to)?;
                }
                skips.push((y, c.c_out));
                size = small;
            }
        }

        let ([first, second], attention) = &self.mid;
        let mut y = first.forward(&skips[skips.len() - 1].0, now, size, "un_a", s)?;
        attention.forward(&mut y, size, now, s)?;
        let mut x = second.forward(&y, now, size, "un_b", s)?;
        s.return_scratch("un_a", y);
        let mut channels = second.conv2.c_out;

        for level in &self.up {
            for (j, resnet) in level.resnets.iter().enumerate() {
                let (skip, c_skip) = skips.pop().ok_or("unet: no skip connection left")?;
                let (a, b) = (channels * size.h * size.w, c_skip * size.h * size.w);
                let mut joined = s.scratch_buf("un_join", n * (a + b))?;
                for i in 0..n {
                    s.copy_f32_range(&mut joined, i * (a + b), &x, i * a, a)?;
                    s.copy_f32_range(&mut joined, i * (a + b) + a, &skip, i * b, b)?;
                }
                s.return_scratch(SKIP_SLOTS[skips.len()], skip);
                s.return_scratch("un_b", x);
                x = resnet.forward(&joined, now, size, "un_b", s)?;
                s.return_scratch("un_join", joined);
                channels = resnet.conv2.c_out;
                if let Some(attention) = level.attentions.get(j) {
                    attention.forward(&mut x, size, now, s)?;
                }
            }
            if let Some(c) = &level.sampler {
                let large = Size { n, h: size.h * 2, w: size.w * 2 };
                let mut big = s.scratch_buf("un_join", channels * large.pixels())?;
                s.upsample_nearest_2x_dev(&x, n * channels, size.h, size.w, &mut big)?;
                s.return_scratch("un_b", x);
                x = c.forward(&big, large, "un_b", s)?;
                s.return_scratch("un_join", big);
                size = large;
            }
        }
        if size != start {
            return Err(format!("unet: {h}x{w} latents cannot be halved {} times", self.down.len() - 1));
        }
        let y = self.norm_out.group_silu(&x, size, now.groups, ["un_r1", "un_r2"], s)?;
        s.return_scratch("un_b", x);
        self.conv_out.forward_into(&y, size, out, s)?;
        s.return_scratch("un_r1", y);
        Ok(())
    }
}

/// `layers[1](silu(layers[0](input)))` for `rows` rows.
fn mlp(layers: &[Linear; 2], input: &[f32], rows: usize, s: &mut BackendSession) -> Result<Vec<f32>, String> {
    let n = rows * layers[0].weight.rows();
    let x = s.upload_new(input)?;
    let (mut a, mut b) = (s.alloc_buf(n)?, s.alloc_buf(n)?);
    linear(&layers[0], &x, rows, &mut a, s)?;
    s.silu_dev(&a, n, &mut b)?;
    linear(&layers[1], &b, rows, &mut a, s)?;
    let out = s.download_f32(&a, n)?;
    [x, a, b].into_iter().for_each(|b| s.free_buf(b));
    Ok(out)
}

/// Cosines, then sines (`flip_sin_to_cos`).
fn sinusoidal(value: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let angle = |i: usize| value * (-(10_000f32.ln()) * i as f32 / half as f32).exp();
    (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())).collect()
}
