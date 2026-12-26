//! Decoder forward pass for every architecture a `ModelConfig` can describe, using Rust CPU / WGSL
//! projections. The scheduler and paged KV allocations are shared with the runtime.
use crate::{
    compute::{self, Linear, Tensor},
    config::{Activation, Gating, ModelConfig, NormKind, QkNorm},
    rope::RopeTables,
    GgufModel,
};
#[cfg(target_endian = "big")]
use half::f16;
use fllm_gguf_probe::{MappedGguf, TensorBytes};
use rayon::prelude::*;
use serde_json::Value;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

mod mla_latent;
mod moe_device;
mod hot_experts;
#[cfg(test)]
mod moe_narrow_tests;
mod gemma;
use gemma::{AltupGlobal, GemmaLayer, PleGlobal};
// Tensor / pipeline / expert parallelism: sharding of the loaded layers and the collectives (docs/multi-gpu.md).
#[path = "parallel/decoder_shard.rs"]
mod par_shard;
mod hybrid;
mod kda;
mod rwkv;
mod deepseek4;
mod hc;
mod inkling;
mod inkling2;
mod inkling2_device;
mod inkling_device;
mod minimax3;
mod qwen4;
mod state_api;
mod zamba;
pub use state_api::{CachedSequenceSnapshot, LayerStateSnapshot, RecurrentState, SequenceSnapshot, VerifySnapshot, state_tier_enabled};

/// Learned scale (and, for LayerNorm, shift) of one normalisation.
struct Norm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

struct MtpProjection {
    embedding_norm: Vec<f32>,
    hidden_norm: Vec<f32>,
    projection: Linear,
}

pub(crate) enum Ffn {
    /// `down(act(gate(x)) * up(x))`
    Gated {
        gate: Linear,
        up: Linear,
        down: Linear,
    },
    /// `down(act(up(x)))`
    Plain { up: Linear, down: Linear },
    /// Mixture of experts: a router picks `used` gated FFNs per token.
    Moe(Box<Moe>),
    /// Layers that are a single mixer (state-space models): nothing after the residual add.
    None,
}

pub(crate) struct Expert {
    /// `None` for plain up/down experts (Nemotron-H).
    pub(crate) gate: Option<Linear>,
    pub(crate) up: Linear,
    pub(crate) down: Linear,
}

/// File bytes of one host expert (gate + up + down packed bytes, or the f32 rows when a
/// projection is unpacked): the byte count the host miss price is measured over.
fn expert_bytes_of(expert: &Expert) -> u64 {
    let proj = |l: &Linear| -> u64 {
        match l.packed_storage() {
            Some((_, storage)) => storage.len() as u64,
            None => (l.rows * l.cols * 4) as u64,
        }
    };
    let mut total = proj(&expert.up) + proj(&expert.down);
    if let Some(gate) = &expert.gate {
        total += proj(gate);
    }
    total
}

/// A host-resident projection ready to be streamed to the device: format, raw bytes, rows, cols.
type HostWeight<'a> = (crate::backend::QuantType, &'a [u8], usize, usize, Option<&'a [f32]>);

/// What `streamable` returns: format, raw bytes and bias of a host-resident projection.
type StreamableWeight<'a> = (crate::backend::QuantType, &'a [u8], Option<&'a [f32]>);

/// The gated activation the device implements.
#[derive(Clone, Copy)]
enum GluMode {
    Swiglu,
    Geglu,
    /// gpt-oss: alpha and clamp limit.
    SwigluOai(f32, f32),
    /// Hy4 / GLM-5-Next clamped SwiGLU, Kimi K3 SiTU.
    Clamped(crate::backend::ClampedGlu),
    /// General gated activation (`Stream::activation_glu` code: GeluErf, Relu, ReluSquared).
    Act(i32),
    /// Non-gated plain feed-forward / expert (`down(act(up(x)))`, `Stream::activation` code).
    Plain(i32),
}

/// Where the three projections of a gated FFN / expert come from when it is computed on the device.
enum ExpertSrc<'a> {
    Device(&'a DeviceExpert),
    Host {
        gate: Option<HostWeight<'a>>,
        up: HostWeight<'a>,
        down: HostWeight<'a>,
    },
}

/// K2 Horizon MoVA: each token's values are `sum_k w_k * silu(W_k x)` over routed value experts.
struct ValueMoe {
    router: Linear,
    /// Added to the router scores for the selection only.
    bias: Option<Vec<f32>>,
    experts: Vec<Linear>,
    used: usize,
}

pub(crate) struct Moe {
    router: Linear,
    /// Added to the router scores for the expert selection only (DeepSeek-V3).
    bias: Option<Vec<f32>>,
    pub(crate) experts: Vec<Expert>,
    /// Read-ahead, residency and statistics of the experts in the model file (`expert_cache.rs`); `None` when they are not file data.
    cache: Option<Arc<crate::expert_cache::LayerTable>>,
    /// Always-active expert, optionally scaled by `sigmoid(shared_gate . x)`.
    shared: Option<(Expert, Option<Vec<f32>>)>,
    /// Latent MoE (Nemotron-H): `(down, up)` projections around the routed experts.
    latent: Option<(Linear, Linear)>,
    /// Weights of the RMS norm over the routed output in the latent space (Kimi K3).
    latent_norm: Option<Vec<f32>>,
    /// Hash routing (DeepSeek-V4's first layers): the experts of token id `t` are `table[t * used .. (t + 1) * used]`; the router scores only
    /// weight them.
    tid2eid: Option<Vec<u32>>,
    /// Per-expert RMS norm applied to each selected routed expert output (`[experts * hidden]`, Ergo).
    post_expert_norm: Option<Vec<f32>>,
    /// RMS norm applied to the shared expert output before adding (`[hidden]`, Ergo).
    shared_norm: Option<Vec<f32>>,
}

/// Recurrent state of one Gated DeltaNet layer of one sequence.
struct LayerState {
    /// Tokens already folded into the state.
    len: usize,
    /// Last `kernel - 1` inputs of every convolution channel.
    conv: Vec<f32>,
    /// `v_heads x k_dim x v_dim`
    rec: Vec<f32>,
}

struct SeqState {
    used: u64,
    layers: Vec<Option<LayerState>>,
}

#[derive(Default)]
struct StateStore {
    map: std::collections::HashMap<i64, SeqState>,
    clock: u64,
}

/// Device copy of a Gated DeltaNet layer (projections as quantized device weights, small tensors as FP32 buffers).
struct DeviceDelta {
    qkv: crate::backend::DeviceWeight,
    gate: crate::backend::DeviceWeight,
    beta: crate::backend::DeviceWeight,
    alpha: crate::backend::DeviceWeight,
    conv: crate::backend::DeviceBuffer,
    dt_bias: crate::backend::DeviceBuffer,
    decay: crate::backend::DeviceBuffer,
    norm: crate::backend::DeviceBuffer,
    /// Index among the DeltaNet layers (selects the slice of a sequence's state buffer).
    ordinal: usize,
}

/// Device copy of a multi-head latent attention layer (the projections; the cache holds rebuilt per-head keys and values).
struct DeviceMla {
    q_a: Option<(crate::backend::DeviceWeight, crate::backend::DeviceBuffer)>,
    q: crate::backend::DeviceWeight,
    kv_a: crate::backend::DeviceWeight,
    kv_a_norm: crate::backend::DeviceBuffer,
    /// Expanded cache: the up projection; absent with the latent cache.
    kv_b: Option<crate::backend::DeviceWeight>,
    /// Latent cache (`FLLM_MLA=latent`): the dense FP16 kv_b matrix, `heads * (nope + value)` rows of `kv_lora` values.
    kv_b_dense: Option<crate::backend::DeviceBuffer>,
}

/// Device copy of the weights of one hyper-connection block: the mixing projection of the normalised streams and the learned offsets and scales.
struct DeviceHc {
    mix: crate::backend::DeviceWeight,
    base: crate::backend::DeviceBuffer,
    scale: crate::backend::DeviceBuffer,
}

/// Hyper-connection weights of the model on the device (Hy4, GLM-5-Next).
struct DeviceHcModel {
    attn: Vec<DeviceHc>,
    ffn: Vec<DeviceHc>,
    head: Option<DeviceHc>,
    /// `hc * hidden` ones: the weight of the plain RMS norm over the flattened streams.
    ones: crate::backend::DeviceBuffer,
}

/// The parameters of the hyper-connections of a model.
struct HcParams {
    hc_mult: usize,
    eps: f32,
    iters: usize,
    /// `Some`: independent connections (Hy4).
    magnitude: Option<f32>,
}

/// What a hyper-connection block keeps between reading the streams and writing the branch output back.
struct HcBlock {
    post: crate::backend::DeviceBuffer,
    comb: Option<crate::backend::DeviceBuffer>,
    /// The collapsed block input (the branch adds its output to the residual buffer that started as this).
    base: crate::backend::DeviceBuffer,
}

/// Device copy of the lightning indexer of a sparse-attention layer (DeepSeek-V3.2, GLM-5): its projections, the key norm and the per-slot f32 key store.
struct DeviceDsa {
    q_b: crate::backend::DeviceWeight,
    k: crate::backend::DeviceWeight,
    proj: crate::backend::DeviceWeight,
    k_norm: crate::backend::DeviceBuffer,
    k_norm_bias: crate::backend::DeviceBuffer,
    /// K-pool indexer: the projection of the gate scores of the pooling and the position bias (`kpool x dim`).
    pool: Option<(crate::backend::DeviceWeight, crate::backend::DeviceBuffer)>,
    /// One `store_width`-wide f32 row per cache slot (key, and with pools the gate score).
    store: crate::backend::DeviceBuffer,
}

/// Device copy of the block indexer of a MiniMax-M3 block-sparse attention layer: its two projections, the per-head norms and the per-slot f32 key store.
struct DeviceM3 {
    q: crate::backend::DeviceWeight,
    k: crate::backend::DeviceWeight,
    qn: crate::backend::DeviceBuffer,
    kn: crate::backend::DeviceBuffer,
    /// One `index_head_dim` f32 row per cache slot.
    store: crate::backend::DeviceBuffer,
}

/// Device copy of a Mamba-2 layer (the input projection as a quantized weight, small tensors as FP32 buffers).
struct DeviceMamba {
    input: crate::backend::DeviceWeight,
    conv: crate::backend::DeviceBuffer,
    conv_bias: Option<crate::backend::DeviceBuffer>,
    dt_bias: crate::backend::DeviceBuffer,
    decay: crate::backend::DeviceBuffer,
    skip: crate::backend::DeviceBuffer,
    norm: crate::backend::DeviceBuffer,
    /// Index among the Mamba-2 layers (selects the slice of a sequence's state buffer).
    ordinal: usize,
}

/// Device copy of an LFM2 short-convolution layer.
struct DeviceShortConv {
    input: crate::backend::DeviceWeight,
    conv: crate::backend::DeviceBuffer,
    bias: Option<crate::backend::DeviceBuffer>,
    /// Index among the ShortConv layers (selects the slice of a sequence's state buffer).
    ordinal: usize,
}

/// Device copy of a Mamba-1 layer.
struct DeviceMamba1 {
    input: crate::backend::DeviceWeight,
    conv: crate::backend::DeviceBuffer,
    conv_bias: Option<crate::backend::DeviceBuffer>,
    x_proj: crate::backend::DeviceWeight,
    dt_proj: crate::backend::DeviceWeight,
    decay: crate::backend::DeviceBuffer,
    skip: crate::backend::DeviceBuffer,
    /// Learned weights of the RMS norms behind x_proj for the time step, B and C (Jamba).
    norms: Option<[crate::backend::DeviceBuffer; 3]>,
    /// Index among the Mamba-1 layers (selects the slice of a sequence's state buffer).
    ordinal: usize,
}

/// Device copy of an xLSTM layer.
struct DeviceXlstm {
    q: crate::backend::DeviceWeight,
    k: crate::backend::DeviceWeight,
    v: crate::backend::DeviceWeight,
    o: crate::backend::DeviceWeight,
    i: crate::backend::DeviceWeight,
    f: crate::backend::DeviceWeight,
    norm: crate::backend::DeviceBuffer,
    /// Index among the xLSTM layers (selects the slice of a sequence's state buffer).
    ordinal: usize,
}

/// Device copy of a RecurrentGemma recurrent block.
struct DeviceRgLru {
    x: crate::backend::DeviceWeight,
    y: crate::backend::DeviceWeight,
    /// Convolution, decay logits and gates packed as `RgLruShape::weight_floats` floats.
    weights: crate::backend::DeviceBuffer,
    ordinal: usize,
}

/// Device copy of a Doge layer: the two residual vectors, the decay weights of the dynamic mask (`A` then the dt projection) and the product-key experts.
struct DeviceDoge {
    input_res: crate::backend::DeviceBuffer,
    post_res: crate::backend::DeviceBuffer,
    dt: Arc<Vec<f32>>,
    /// Router, down and up vectors of the routed experts (`None` for a dense layer).
    cdmoe: Option<(crate::backend::DeviceBuffer, crate::backend::DeviceBuffer, crate::backend::DeviceBuffer)>,
}

/// Device copy of a ZAYA layer: the delayed value projection, the packed convolution weights, the four residual vectors of each block and the router MLP.
struct DeviceZaya {
    v_delayed: crate::backend::DeviceWeight,
    /// Depthwise taps and bias, grouped taps and bias, key scales (see `ZayaShape::weight_floats`).
    weights: crate::backend::DeviceBuffer,
    res_attn: [crate::backend::DeviceBuffer; 4],
    res_mlp: [crate::backend::DeviceBuffer; 4],
    router_down: crate::backend::DeviceWeight,
    router_scale: Option<crate::backend::DeviceBuffer>,
    router_norm: crate::backend::DeviceBuffer,
    fc1: crate::backend::DeviceWeight,
    fc2: crate::backend::DeviceWeight,
    ordinal: usize,
}

/// LongCat-Flash-Lite n-gram embeddings: `split` hash tables per extra order, each row projected up to the hidden size.
struct NgramEmb {
    tables: Vec<Embedding>,
    projs: Vec<Linear>,
    /// Rows of each table.
    rows: Vec<i64>,
    /// Per table, `vocab^t mod rows` for `t = 1 .. order - 1`.
    mods: Vec<Vec<i64>>,
}

/// The last `neighbor - 1` token ids of every live sequence (keyed by its first KV block) and the tokens seen so far.
#[derive(Default)]
struct NgramStore {
    clock: u64,
    map: std::collections::HashMap<i64, (u64, usize, Vec<i64>)>,
}

/// `(pointer table, quant type, int8 decode kernels usable, grouped products usable)` over the experts of one projection.
type ExpertTable = (crate::backend::DeviceBuffer, crate::backend::QuantType, bool, bool);

/// JetMoE's mixture of attention heads on the device: the router, the experts' query and output projections as pointer tables and the output bias.
struct DeviceMoa {
    router: crate::backend::DeviceWeight,
    /// `(table, quant type, int8 decode kernels usable, grouped products usable)` over the experts' `hidden -> kv_heads * dk` query projections.
    q_table: ExpertTable,
    /// The same over the `kv_heads * dk -> hidden` output projections.
    out_table: ExpertTable,
    /// Keeps the expert weights the tables point into alive.
    _experts: Vec<crate::backend::DeviceWeight>,
    bias: crate::backend::DeviceBuffer,
    ones: crate::backend::DeviceBuffer,
    route: crate::backend::MoeRoute,
    experts: usize,
    top_k: usize,
    attn_hidden: usize,
}

/// Recurrent state of one live sequence on the device: one buffer for all DeltaNet layers.
struct DeviceSeq {
    used: u64,
    buf: crate::backend::DeviceBuffer,
    /// Tokens already folded into the state, per DeltaNet layer.
    lens: Vec<usize>,
}

#[derive(Default)]
struct DeviceStates {
    map: std::collections::HashMap<i64, DeviceSeq>,
    clock: u64,
    /// Buffers of evicted sequences, reused for new ones.
    free: Vec<crate::backend::DeviceBuffer>,
}

/// One run of consecutive tokens of a sequence in the current batch.
struct DeltaPlanRun {
    first: i64,
    buf: crate::backend::DeviceBuffer,
    start: usize,
    n: usize,
    position: usize,
}

struct DeltaNet {
    qkv: Linear,
    gate: Linear,
    beta: Linear,
    alpha: Linear,
    /// `conv_dim x kernel`
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    /// Negative decay rates (`-exp(A_log)`).
    decay: Vec<f32>,
    norm: Vec<f32>,
}

/// Weights of a Mamba-2 mixer.
struct Mamba {
    input: Linear,
    conv: Vec<f32>,
    conv_bias: Option<Vec<f32>>,
    dt_bias: Vec<f32>,
    /// Negative decay rates (`-exp(A_log)`) per head.
    decay: Vec<f32>,
    skip: Vec<f32>,
    norm: Vec<f32>,
}

/// Weights of a Mamba-1 mixer.
struct Mamba1 {
    input: Linear,
    conv: Vec<f32>,
    conv_bias: Option<Vec<f32>>,
    x_proj: Linear,
    dt_proj: Linear,
    /// `inner x state`, already negated (`-exp(A_log)`).
    decay: Vec<f32>,
    skip: Vec<f32>,
    /// Learned weights of the RMS norms behind `x_proj` for the time step, B and C (Jamba).
    norms: Option<Box<[Vec<f32>; 3]>>,
}

struct ShortConv {
    input: Linear,
    conv: Vec<f32>,
    bias: Option<Vec<f32>>,
}

/// JetMoE's mixture of attention heads: `top_k` of `experts` experts per token each project the token to a query of `kv_heads` heads, all attend over the shared
/// key / value of the token, and the per-expert outputs are mixed by the experts' output projections and the gates (`attn_moa_*`).
/// Step-3 low-rank query: `q` projects to `norm.len()` values, an RMS norm and `wq` give the `heads * head_dim` query.
struct QLow {
    norm: Vec<f32>,
    wq: Linear,
}

struct Moa {
    router: Linear,
    k: Linear,
    v: Linear,
    /// Per expert: `hidden -> kv_heads * head_dim` query projection and `kv_heads * head_dim -> hidden` output projection.
    q: Vec<Linear>,
    out: Vec<Linear>,
    bias: Vec<f32>,
    top_k: usize,
}

/// Routing of JetMoE: the `top_k` largest logits (ties to the lower index) and the softmax over those.
fn moa_route(logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(top_k);
    let max = order.iter().map(|&e| logits[e]).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = order.iter().map(|&e| (logits[e] - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    order.into_iter().zip(exps).map(|(e, x)| (e, x / sum)).collect()
}

/// ZAYA layer: the compressed convolutional attention (`cca`), the four residual vectors of each block (`hidden scale, hidden bias, residual scale,
/// residual bias`) and the router in front of the experts (the final projection to `experts + 1` classes is the `router` of the layer's `Moe`).
struct ZayaLayer {
    v_delayed: Linear,
    conv_dw: Vec<f32>,
    conv_dw_bias: Vec<f32>,
    conv_g: Vec<f32>,
    conv_g_bias: Vec<f32>,
    temp: Vec<f32>,
    res_attn: [Vec<f32>; 4],
    res_mlp: [Vec<f32>; 4],
    router_down: Linear,
    router_scale: Option<Vec<f32>>,
    router_norm: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
    balancing: Vec<f32>,
}

/// `(branch + hidden_bias) * hidden_scale + (x + residual_bias) * residual_scale` on every row.
fn zaya_residual(x: &mut [f32], branch: &[f32], p: &[Vec<f32>; 4]) {
    let width = p[0].len();
    for (row, b) in x.chunks_exact_mut(width).zip(branch.chunks_exact(width)) {
        for c in 0..width {
            row[c] = (b[c] + p[1][c]) * p[0][c] + (row[c] + p[3][c]) * p[2][c];
        }
    }
}

/// Ergo residual gate: `branch_gate = sigmoid(w)`, `residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(w))`.
fn ergo_residual_add(x: &mut [f32], branch: &[f32], weight: &[f32]) {
    let width = weight.len();
    for (row, b) in x.chunks_exact_mut(width).zip(branch.chunks_exact(width)) {
        for c in 0..width {
            let w = weight[c];
            let branch_gate = 1.0 / (1.0 + (-w).exp());
            let softplus_w = if w > 20.0 { w } else { w.exp().ln_1p() };
            let residual_gate = (1.0 + branch_gate).sqrt() * (-0.5 * softplus_w).exp();
            row[c] = branch_gate * b[c] + residual_gate * row[c];
        }
    }
}

/// Doge: dynamic-mask attention (`a`, `dt`: `kv_heads x kv_heads * value_dim`), the two residual-stream vectors, and the product-key experts of the
/// cross-domain mixture (`router`: `2 * keys x hidden`, `down` / `up`: `experts x hidden`; empty without a mixture).
struct DogeLayer {
    a: Vec<f32>,
    dt: Vec<f32>,
    input_res: Vec<f32>,
    post_res: Vec<f32>,
    router: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    keys: usize,
}

/// `softplus` as PyTorch computes it (linear above 20).
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

impl DogeLayer {
    /// The decay bias `exp(A * softplus(dt_proj(value)))` of every key head for one key's values (`kv_heads * value_dim`).
    fn decay(&self, values: &[f32], out: &mut [f32]) {
        let width = values.len();
        for (g, o) in out.iter_mut().enumerate() {
            let logit = compute::dot(&self.dt[g * width..(g + 1) * width], values);
            *o = (self.a[g] * softplus(logit)).exp();
        }
    }

    /// The routed experts of the mixture for every row of `input` (`hidden` per row): the product-key lookup keeps the best `keys` entries of both
    /// halves of the router logits, scores all pairs, picks the `top_k` best, and mixes `act(down . x) * weight` into the up vectors.
    fn experts(&self, input: &[f32], hidden: usize, top_k: usize, norm: bool, act: Activation) -> Vec<f32> {
        let mut out = vec![0.0f32; input.len()];
        let keys = self.keys;
        for (row, o) in input.chunks_exact(hidden).zip(out.chunks_exact_mut(hidden)) {
            let logits: Vec<f32> = (0..2 * keys).map(|j| compute::dot(&self.router[j * hidden..(j + 1) * hidden], row)).collect();
            let best = |half: &[f32]| {
                let mut order: Vec<usize> = (0..keys).collect();
                order.sort_by(|&a, &b| half[b].total_cmp(&half[a]).then(a.cmp(&b)));
                order
            };
            let (x_idx, y_idx) = (best(&logits[..keys]), best(&logits[keys..]));
            let mut pairs: Vec<(f32, usize, usize)> = Vec::with_capacity(keys * keys);
            for (px, &ix) in x_idx.iter().enumerate() {
                for (py, &iy) in y_idx.iter().enumerate() {
                    pairs.push((logits[ix] + logits[keys + iy], ix * keys + iy, px * keys + py));
                }
            }
            // torch.topk over the flattened (sorted-x, sorted-y) grid: ties go to the earlier grid position
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
            pairs.truncate(top_k);
            let max = pairs.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = pairs.iter().map(|p| (p.0 - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut weights: Vec<f32> = exps.iter().map(|e| e / sum).collect();
            if norm {
                let total: f32 = weights.iter().sum();
                weights.iter_mut().for_each(|w| *w /= total);
            }
            for (&(_, expert, _), w) in pairs.iter().zip(&weights) {
                let gate = activate(act, compute::dot(&self.down[expert * hidden..(expert + 1) * hidden], row)) * w;
                for (o, u) in o.iter_mut().zip(&self.up[expert * hidden..(expert + 1) * hidden]) {
                    *o += gate * u;
                }
            }
        }
        out
    }
}

/// RecurrentGemma's recurrent block: `linear_y` (GELU gate), `linear_x` into a depthwise causal convolution and the RG-LRU, their product through `linear_out`
/// (the output projection of the layer). The gates are block-diagonal (`blocks` blocks of `width / blocks` channels).
struct RgLru {
    y: Linear,
    x: Linear,
    /// `width x kernel` convolution taps, the bias of the convolution.
    conv: Vec<f32>,
    conv_bias: Vec<f32>,
    /// `recurrent_param`: the decay logit of every channel.
    a: Vec<f32>,
    /// `blocks x bw x bw` (input index, then output index) and `blocks x bw`.
    input_gate: Vec<f32>,
    input_gate_bias: Vec<f32>,
    recurrent_gate: Vec<f32>,
    recurrent_gate_bias: Vec<f32>,
}

/// xLSTM's mLSTM layer: queries / keys / values / output gate and the two gate pre-activations (one per head), and the weight of the per-head layer norm.
struct Xlstm {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    i: Linear,
    f: Linear,
    norm: Vec<f32>,
    heads: usize,
    dqk: usize,
}

#[allow(clippy::large_enum_variant)]
enum Attn {
    Xlstm(Box<Xlstm>),
    Rglru(Box<RgLru>),
    ShortConv(Box<ShortConv>),
    Mamba1(Box<Mamba1>),
    /// Feed-forward-only layer (Nemotron-H keeps one mixer per layer).
    None,
    Mamba(Box<Mamba>),
    Linear(Box<DeltaNet>),
    /// Kimi Delta Attention (gated delta rule with a decay per key channel).
    Kda(Box<kda::Kda>),
    /// RWKV-6 / RWKV-7: the whole layer (time-mix and channel-mix) is computed by `rwkv_layer`.
    Rwkv(Box<rwkv::Rwkv>),
    Std {
        q: Linear,
        k: Linear,
        v: Linear,
    },
    Mla(Box<Mla>),
}

/// Weights of multi-head latent attention.
struct Mla {
    /// Low-rank query down projection and its norm.
    q_a: Option<(Linear, Vec<f32>)>,
    /// `q_b` with a low-rank query, otherwise the full query projection.
    q: Linear,
    kv_a: Linear,
    kv_a_norm: Vec<f32>,
    kv_b: Linear,
    /// A.X-K2: `q` reads `[normalised, raw]` low-rank query.
    q_gate: bool,
}

/// Score weights of the two attention-residual mixtures of a layer.
struct LayerRes {
    attn: Vec<f32>,
    ffn: Vec<f32>,
}

/// Softmax mixture of the earlier block sums `blocks` (each `rows x hidden`) and the running sum `prefix`: every candidate is
/// normalised by the root mean square over its hidden values and scored with `score` (the norm weight times the projection).
fn apply_attn_res(prefix: &[f32], blocks: &[Vec<f32>], score: &[f32], eps: f32, hidden: usize) -> Vec<f32> {
    let rows = prefix.len() / hidden;
    let mut out = vec![0.0f32; prefix.len()];
    for r in 0..rows {
        let candidates: Vec<&[f32]> = blocks.iter().map(|b| &b[r * hidden..(r + 1) * hidden]).chain(std::iter::once(&prefix[r * hidden..(r + 1) * hidden])).collect();
        let scores: Vec<f32> = candidates
            .iter()
            .map(|v| {
                let inv = (v.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + eps).sqrt().recip();
                v.iter().zip(score).map(|(x, s)| x * inv * s).sum()
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let row = &mut out[r * hidden..(r + 1) * hidden];
        for (c, e) in candidates.iter().zip(&exps) {
            row.iter_mut().zip(*c).for_each(|(o, x)| *o += e / sum * x);
        }
    }
    out
}

/// `weights` times `scale` (a scalar that follows a normalisation is folded into its weights).
fn scaled(mut weights: Vec<f32>, scale: Option<f32>) -> Vec<f32> {
    if let Some(s) = scale {
        weights.iter_mut().for_each(|w| *w *= s);
    }
    weights
}

/// Queries, keys and values of an MLA layer.
type MlaQkv = [Vec<f32>; 3];

/// Lightning indexer of a sparse-attention layer (DeepSeek-V3.2, GLM-5): scores every earlier token and keeps the best `topk`.
struct Indexer {
    /// Queries from the normalized low-rank query of the layer: `heads * dim` rows.
    q_b: Linear,
    /// Key of the token from the layer input: `dim` rows.
    k: Linear,
    k_norm: Vec<f32>,
    k_norm_bias: Vec<f32>,
    /// Per-head score weights from the layer input: `heads` rows.
    proj: Linear,
    /// K-pool indexer (GLM-5-Next): gate scores of the pooling from the layer input (`dim` rows) and the position bias `kpool x dim`.
    pool: Option<(Linear, Vec<f32>)>,
}

/// Indexer keys of the sparse-attention layers, one `dim`-wide row per cache slot (the slot numbering of the KV pools, so a block
/// copy or swap moves them with the block), and the selection of the layer before for the layers that share it.
#[derive(Default)]
struct DsaStore {
    keys: std::sync::Mutex<Vec<Vec<f32>>>,
    selection: std::sync::Mutex<Vec<Option<Vec<u32>>>>,
}

pub(crate) struct Layer {
    attn: Attn,
    /// Sparse-attention indexer of an MLA layer.
    indexer: Option<Box<Indexer>>,
    /// LongCat-Flash: a mixture of experts that reads the input of this layer's feed-forward and joins the residual stream after the
    /// next layer (`takes_shortcut`).
    shortcut: Option<Box<Moe>>,
    takes_shortcut: bool,
    /// Block attention residual weights of this layer: `norm.weight * proj.weight` for the attention and the feed-forward input.
    res: Option<Box<LayerRes>>,
    /// The layer attends to the tokens the last layer with an indexer selected (GLM-5 layers marked `shared`).
    dsa_shared: bool,
    /// DiffLlama differential attention: `(lambda, 1 - lambda_init)` of this layer; the layer attends with two value halves per key head and combines head `h` with head `h + heads / 2`.
    diff: Option<(f32, f32)>,
    /// Doge: dynamic mask attention, residual vectors and product-key experts.
    doge: Option<Box<DogeLayer>>,
    /// A.X-K2: low-rank sigmoid gates behind the input norm and the post-attention norm.
    attn_norm_gate: Option<Box<(Linear, Linear)>>,
    ffn_norm_gate: Option<Box<(Linear, Linear)>>,
    zaya: Option<Box<ZayaLayer>>,
    /// JetMoE mixture of attention heads (the `q`, `k`, `v` of the layer are placeholders).
    moa: Option<Box<Moa>>,
    /// Step-3 low-rank query projection (behind the plain `q`).
    q_low: Option<Box<QLow>>,
    /// Bias added behind the sum of the feed-forward experts (JetMoE).
    ffn_bias: Option<Vec<f32>>,
    /// A second mixer that runs next to the attention of this layer (Falcon-H1: Mamba-2 and attention in parallel).
    parallel: Option<Box<hybrid::ParallelMixer>>,
    /// Zamba2: this layer starts with a call of a shared transformer block whose output joins the input of its Mamba mixer.
    zamba: Option<Box<zamba::ZambaCall>>,
    /// The query projection also yields a sigmoid gate for the attention output.
    output_gate: bool,
    /// Attention is limited to aligned chunks of this many positions (Llama 4).
    chunk: Option<usize>,
    /// Separate projection of the input that gates the attention output (AFMoE).
    attn_gate: Option<Linear>,
    /// `attn_gate` yields one value per head (Laguna) instead of one per output channel.
    gate_per_head: bool,
    value_moe: Option<ValueMoe>,
    /// xIELU parameters `[alpha_p, alpha_n, beta, eps]` of a plain feed-forward (Apertus).
    xielu: Option<[f32; 4]>,
    /// Learned per-head logit that joins the softmax denominator (GPT-OSS).
    sinks: Option<Vec<f32>>,
    /// RMS norm over the attention output in front of the output projection (BitNet).
    attn_sub_norm: Option<Vec<f32>>,
    /// RMS norm over `act(gate) * up` in front of the down projection (BitNet).
    ffn_sub_norm: Option<Vec<f32>>,
    out: Linear,
    pub(crate) ffn: Ffn,
    attn_norm: Option<Norm>,
    ffn_norm: Option<Norm>,
    post_attn_norm: Option<Norm>,
    post_ffn_norm: Option<Norm>,
    /// Learned per-channel residual gate weights after post-attention / post-FFN norms (Ergo).
    attn_res_gate: Option<Vec<f32>>,
    ffn_res_gate: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    /// LayerNorm biases of the per-head query / key norms (Persimmon).
    q_norm_bias: Option<Vec<f32>>,
    k_norm_bias: Option<Vec<f32>>,
    window: Option<usize>,
    /// Index of the rotary table of this layer (see `GgufModel::rope_index`).
    rope_table: usize,
    /// The layer reads the cache of an earlier layer (`ModelConfig::layer_kv_source`) and has no key / value projections.
    kv_shared: bool,
    /// The value projection is the key projection (Gemma 4 global layers).
    k_eq_v: bool,
    /// Gemma 4 / Gemma 3n additions of this layer.
    gemma: Option<Box<GemmaLayer>>,
}

impl Layer {
    #[allow(dead_code)]
    fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut all = Vec::new();
        let has_attention = !matches!(self.attn, Attn::None);
        match &mut self.attn {
            Attn::Std { q, k, v } => all.extend([q, k, v]),
            Attn::Linear(d) => all.extend([&mut d.qkv, &mut d.gate, &mut d.beta, &mut d.alpha]),
            Attn::Kda(k) => all.extend(k.linears_mut()),
            Attn::Rwkv(r) => all.extend(r.linears_mut()),
            Attn::Rglru(m) => all.extend([&mut m.y, &mut m.x]),
            Attn::Xlstm(m) => all.extend([&mut m.q, &mut m.k, &mut m.v, &mut m.o, &mut m.i, &mut m.f]),
            Attn::ShortConv(m) => all.push(&mut m.input),
            Attn::Mamba(m) => all.push(&mut m.input),
            Attn::Mamba1(m) => all.extend([&mut m.input, &mut m.x_proj, &mut m.dt_proj]),
            Attn::None => {}
            Attn::Mla(m) => {
                if let Some((down, _)) = &mut m.q_a {
                    all.push(down);
                }
                all.extend([&mut m.q, &mut m.kv_a, &mut m.kv_b]);
            }
        }
        if let Some(ix) = &mut self.indexer {
            all.extend([&mut ix.q_b, &mut ix.k, &mut ix.proj]);
            all.extend(ix.pool.iter_mut().map(|p| &mut p.0));
        }
        if has_attention {
            all.push(&mut self.out);
        }
        if let Some(p) = &mut self.parallel {
            all.extend([&mut p.mamba.input, &mut p.out]);
        }
        match &mut self.ffn {
            Ffn::None => {}
            Ffn::Gated { gate, up, down } => all.extend([gate, up, down]),
            Ffn::Plain { up, down } => all.extend([up, down]),
            Ffn::Moe(moe) => {
                all.push(&mut moe.router);
                for e in moe
                    .experts
                    .iter_mut()
                    .chain(moe.shared.iter_mut().map(|s| &mut s.0))
                {
                    all.extend(e.gate.as_mut());
                    all.extend([&mut e.up, &mut e.down]);
                }
            }
        }
        all
    }
}

/// MLX affine weights for a backend that has no kernel for them: dequantized on the host and uploaded as f16 (the values the converter
/// used to write), one tensor at a time. The device then holds 16 bits per weight; the CPU backend and CUDA read the packed form.
fn upload_mlx_expanded(
    backend: &dyn crate::backend::Backend,
    name: &str,
    kind: u32,
    bytes: &[u8],
    linear: &Linear,
) -> Result<crate::backend::DeviceWeight, String> {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[fllm-rs] {} has no kernel for MLX affine / 8-bit GPTQ (Q8Z) quantized weights yet; they are expanded to f16 when uploaded (first: {name})",
            backend.name()
        );
    }
    let values = compute::dequantize(bytes, kind, linear.rows * linear.cols)?;
    let halves: Vec<u8> = values.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect();
    backend
        .upload_weight(name, &halves, crate::backend::QuantType::F16, linear.rows, linear.cols, linear.bias.as_deref())
        .map_err(|e| e.to_string())
}

/// Smallest number of rows of a pass for which the experts of a MoE layer run as one batch over all experts the rows chose (the weights
/// of an expert that several rows share are read once). A single row takes the fused decode pass. `FLLM_MOE_BATCH_MIN=N` changes it
/// (16 was the value before verification passes of two to fifteen rows used the batch; for comparisons).
fn moe_batch_min_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| std::env::var("FLLM_MOE_BATCH_MIN").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n >= 2).unwrap_or(2))
}

struct Embedding {
    data: fllm_gguf_probe::TensorBytes,
    kind: u32,
    row_bytes: usize,
    rows: usize,
    cols: usize,
    /// Vocabulary-parallel embedding: this rank stores the rows `first_row..first_row + held` (all rows otherwise).
    first_row: usize,
    held: usize,
    /// Prism files store rotated rows (`prism.hadamard.inverse_weight_names`): turned back after the lookup.
    inverse: Option<Arc<crate::hadamard::InverseTransform>>,
    /// How this table's rows are read from the SSD (page cache, direct, or RAM); `None` means the mapped bytes.
    table: Option<Arc<crate::table_read::TableReader>>,
}
impl Embedding {
    fn load_named(model: &GgufModel, name: &str) -> Result<Self, String> {
        Self::load_with_cols(model, name, model.hidden_size())
    }
    /// Embedding table whose rows are `cols` wide (the per-layer embeddings of Gemma are wider than the hidden size).
    fn load_with_cols(model: &GgufModel, name: &str, cols: usize) -> Result<Self, String> {
        let map = model.mapping();
        let info = map
            .index()
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| format!("missing token embeddings {name}"))?;
        let rows = *info
            .dimensions
            .get(1)
            .ok_or("invalid embedding dimensions")? as usize;
        if info.dimensions.len() != 2 || info.dimensions[0] != cols as u64 {
            return Err("invalid embedding dimensions".into());
        }
        let data = map.owned_tensor_bytes(name)?;
        if rows == 0 || !data.len().is_multiple_of(rows) {
            return Err("invalid embedding byte count".into());
        }
        let row_bytes = data.len() / rows;
        // a tied token embedding is also the output head, which reads all of it for every token
        if name != "token_embd.weight" || map.index().tensors.iter().any(|t| t.name == "output.weight") {
            crate::expert_cache::gather_table(&data);
        }
        // Only the lookup tables beside the token embedding (n-gram, per-layer) get a read mode: a device uploads the token
        // embedding as a whole, and a tied one is read completely for every token.
        let is_gather = name != "token_embd.weight";
        // Validate one full row with the same reader used for lookup.
        compute::dequantize(&data[..row_bytes], info.type_id, cols)?;
        // Decide once how this table is read (reported at load). Only a gather table can be direct or RAM; a tied
        // embedding that is also the output head stays on the mapping, because the head reads all of it per token.
        let table = if is_gather && data.is_mapped() {
            let requested = crate::expert_cache::options().table;
            let (path, offset) = map.tensor_file(name).map(|(p, off)| (Some(p.to_path_buf()), off)).unwrap_or((None, 0));
            let plan = crate::table_read::plan_table(name, path.as_deref(), offset, data.len() as u64, requested);
            let ram = if plan.chosen == crate::expert_cache::TableMode::Ram {
                match &path {
                    Some(p) => Some(crate::table_read::load_ram(p, offset, data.len())?),
                    None => data.as_ref().to_vec().into(),
                }
            } else {
                None
            };
            Some(Arc::new(crate::table_read::TableReader::new(plan, path, offset, row_bytes, ram)))
        } else {
            None
        };
        Ok(Self {
            data,
            kind: info.type_id,
            row_bytes,
            rows,
            cols,
            first_row: 0,
            held: rows,
            inverse: None,
            table,
        })
    }
    /// Finish one raw row: dequantize, refuse non-finite values, undo a prism rotation. Every read mode
    /// (mapping slice, RAM slice, queued bytes) ends here, so the three paths cannot drift apart.
    fn finish_row(&self, raw: &[u8]) -> Result<Vec<f32>, String> {
        let mut values = compute::dequantize(raw, self.kind, self.cols)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err("non-finite token embeddings".into());
        }
        if let Some(inverse) = &self.inverse {
            inverse.apply_row(&mut values)?;
        }
        Ok(values)
    }

    /// One row. A direct table read is a single row (microseconds at queue depth); there is no per-request cancel flag
    /// to connect it to, so the read runs to completion with a fresh, never-set flag. The expert queue's flag is the
    /// whole-cache one and is for background work only.
    fn row(&self, id: usize) -> Result<Vec<f32>, String> {
        if id < self.first_row || id >= self.first_row + self.held {
            // a row another tensor-parallel rank holds: contributes zeros to the sum over the group
            return Ok(vec![0.0; self.cols]);
        }
        let local = id - self.first_row;
        match &self.table {
            Some(t) if t.is_ram() => {
                // RAM: dequantize the resident slice itself, no raw copy of the row first.
                match t.ram_row(local as u64)? {
                    Some(raw) => self.finish_row(raw),
                    None => {
                        let cancel = Arc::new(AtomicBool::new(false));
                        let raw = t.rows(&[local as u64], &cancel)?.into_iter().next().ok_or("table reader returned no row")?;
                        self.finish_row(&raw)
                    }
                }
            }
            Some(t) if t.is_direct() => {
                // Queued: read the raw row through the reader (with the hot-row cache), dequantize the owned bytes.
                // A single row is microseconds at queue depth; there is no per-request flag to connect it to.
                let cancel = Arc::new(AtomicBool::new(false));
                let raw = t.rows(&[local as u64], &cancel)?.into_iter().next().ok_or("table reader returned no row")?;
                self.finish_row(&raw)
            }
            _ => {
                // Cached: dequantize straight from the mapping, no raw copy of the row.
                self.finish_row(&self.data[local * self.row_bytes..(local + 1) * self.row_bytes])
            }
        }
    }

    /// Several rows at once, in one deep queue when the table is read that way (the common case is one token's
    /// rows). Rows another tensor-parallel rank holds contribute zeros, like `row` does, and are never asked of
    /// the table reader (its ids are shard-local; an id of another rank would read a wrong row or run off the end).
    fn rows(&self, ids: &[usize]) -> Result<Vec<Vec<f32>>, String> {
        if let Some(t) = &self.table {
            if t.is_direct() || t.is_ram() {
                let mut wanted: Vec<u64> = Vec::new();
                let mut wanted_at: Vec<usize> = Vec::new();
                for (i, &id) in ids.iter().enumerate() {
                    if id >= self.first_row && id < self.first_row + self.held {
                        wanted_at.push(i);
                        wanted.push((id - self.first_row) as u64);
                    }
                }
                let raw_rows = if wanted.is_empty() { Vec::new() } else {
                    let cancel = Arc::new(AtomicBool::new(false));
                    t.rows(&wanted, &cancel)?
                };
                let mut out: Vec<Vec<f32>> = ids.iter().map(|_| vec![0.0f32; self.cols]).collect();
                for (j, &i) in wanted_at.iter().enumerate() {
                    out[i] = self.finish_row(&raw_rows[j])?;
                }
                return Ok(out);
            }
        }
        ids.iter().map(|&id| self.row(id)).collect()
    }
}

/// From this layer on, the feed-forward weights stay in host memory and the branch runs on the CPU (set by the
/// memory planner when the model does not fit the device). `(layers, first)`: only applied to a decoder with
/// exactly that many layers, so draft models are unaffected.
static FFN_HOST_FROM: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);

/// Forget the host-offload plan (tensor / pipeline parallelism keeps every rank's share on its device). `true` when there was one.
pub fn clear_ffn_host_from() -> bool {
    FFN_HOST_FROM.lock().map(|mut slot| slot.take().is_some()).unwrap_or(false)
}

pub fn set_ffn_host_from(layers: usize, first: usize) {
    if let Ok(mut slot) = FFN_HOST_FROM.lock() {
        *slot = Some((layers, first));
    }
}

/// The slot count the planner computed for this decoder (`--gpu-expert-cache` resolved against the
/// model), or `None` when no slot plan is in force. Set by the server from its memory plan
/// (`set_ffn_host_from` carries the cut of the same plan); a percent or a byte size is resolved here,
/// where the expert sizes of the loaded layers are known exactly.
static GPU_EXPERT_SLOTS: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);

/// Forget the slot plan (a new model load).
pub fn clear_gpu_expert_slots() {
    if let Ok(mut slot) = GPU_EXPERT_SLOTS.lock() {
        *slot = None;
    }
}

/// Set the slot plan of the next device load: `(layers, slots)`, only applied to a decoder with
/// exactly that many layers, like [`set_ffn_host_from`].
pub fn set_gpu_expert_slots(layers: usize, slots: usize) {
    if let Ok(mut slot) = GPU_EXPERT_SLOTS.lock() {
        *slot = Some((layers, slots));
    }
}

fn gpu_expert_slots(layers: usize) -> Option<usize> {
    GPU_EXPERT_SLOTS
        .lock()
        .ok()
        .and_then(|slot| *slot)
        .filter(|(n, _)| *n == layers)
        .map(|(_, slots)| slots)
}

/// One expert of a mixture-of-experts layer whose weights live on the device.
pub struct DeviceExpert {
    pub gate: Option<crate::backend::DeviceWeight>,
    pub up: crate::backend::DeviceWeight,
    pub down: crate::backend::DeviceWeight,
}

/// The experts of a layer kept on the device: decode and prompt processing then need no host work for the weights.
pub struct DeviceMoe {
    pub experts: Vec<Option<DeviceExpert>>,
    pub shared: Option<DeviceExpert>,
    /// Router weights and per-projection pointer tables for the fused decode path (`moe_fast`).
    pub fast: Option<DeviceMoeFast>,
    /// The hot-expert pool tables of this layer (docs/moe-streaming.md): `Some` when only a subset of
    /// the experts is resident and the resident set can change while the model runs. The pointer tables
    /// then hold one entry per expert of the layer, null where the expert is not resident; the resident
    /// weights live in the model's `ExpertPool`.
    pub slots: Option<LayerSlots>,
}

/// The pool tables of one routed layer (docs/moe-streaming.md section 7): one pointer-table entry per
/// expert of the layer, indexed by the expert number, null where the expert is not resident. The grouped
/// and decode kernels read `table[expert]` directly (no remap, no slot numbers in kernels): a null entry
/// contributes a zero row and the sort drops the pair. The weights behind a resident entry live in the
/// global slot pool (`ExpertPool`) at the slot the policy names; `slot_of[expert]` is that slot.
pub struct LayerSlots {
    /// Global pool slot of every expert of the layer (`None`: not resident).
    pub slot_of: std::sync::Mutex<Vec<Option<usize>>>,
    /// Pointer tables over the experts (gate, up, down), one entry per expert, null when missing.
    pub tables: Option<(Option<crate::backend::DeviceBuffer>, crate::backend::DeviceBuffer, crate::backend::DeviceBuffer)>,
    /// Bias tables over the experts (rebuilt for the two changed entries after a promotion).
    pub bias_tables: (Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>),
    /// Per-expert scale tables over the experts (`None` when every scale is 1).
    pub scale_tables: (Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>),
    /// Formats and widths of this layer's experts (the pool is sized from them).
    pub kinds: [crate::backend::QuantType; 3],
    pub ff: usize,
    pub dp4a: bool,
    /// Whether the device MoE operations serve this layer grouped (the resident part runs grouped).
    pub grouped: bool,
    /// Number of resident experts of this layer.
    pub resident_count: usize,
}

/// One preallocated pool slot: the device buffers of one expert (gate, up, down; gate `None` for
/// plain experts), each sized for the packed form once at load, plus the bias buffers when the
/// class has them. A promotion uploads into these existing buffers (stream order) and rewrites two
/// pointer-table entries; nothing is allocated or freed while tokens are generated. The pointer
/// tables point at `gate`/`up`/`down` of the slot, so a resident entry never moves.
pub struct PoolSlot {
    pub gate: Option<crate::backend::DeviceBuffer>,
    pub up: crate::backend::DeviceBuffer,
    pub down: crate::backend::DeviceBuffer,
    pub gate_bias: Option<crate::backend::DeviceBuffer>,
    pub up_bias: Option<crate::backend::DeviceBuffer>,
    pub down_bias: Option<crate::backend::DeviceBuffer>,
    pub gate_extra: Option<crate::backend::DeviceBuffer>,
    pub up_extra: Option<crate::backend::DeviceBuffer>,
    pub down_extra: Option<crate::backend::DeviceBuffer>,
    /// Bias row counts of the class (0 when the projection has no bias), for the upload sizes.
    pub gate_rows: usize,
    pub up_rows: usize,
    pub down_rows: usize,
}

/// The device slot pool of the hot-expert cache: equal slots per size class (one class per distinct
/// expert shape of the model), allocated once at load with the packed bytes of each projection
/// (Marlin and the other upload layouts included: the initial upload measures the packed form, and
/// the slot takes that size). A promotion copies into the victim's slot (in the victim's size
/// class) and changes two pointer-table entries (plus the bias and scale entries); nothing is
/// allocated or freed while tokens are generated, and the bytes on the card never exceed the plan.
/// `slots[class][slot]` is the preallocated buffer set of that slot; `resident[slot]` (global) is
/// its occupant in the policy numbering, mirrored here for the table rewrites.
pub struct ExpertPool {
    /// Preallocated device buffers per (size class, slot).
    pub slots: Vec<Vec<PoolSlot>>,
    /// Size class of every policy slot and the index inside the class.
    pub slot_class: Vec<usize>,
    pub slot_index: Vec<usize>,
    /// Bytes of one slot of each class (gate+up+down device bytes, the class stride with padding).
    pub class_bytes: Vec<u64>,
    /// Total bytes the pool holds on the device (the plan's expert bytes, never exceeded).
    pub total_bytes: u64,
    /// Device kinds of every size class (gate, up, down of its first expert): a promotion may
    /// only overwrite a slot of the same class, never a slot whose kinds differ (a Q4_K_M model
    /// mixes Q4_K and Q5_K experts; their device bytes can coincide while their kinds do not).
    pub class_kinds: Vec<[crate::backend::QuantType; 3]>,
}

impl ExpertPool {
    /// The (class, index) of a global policy slot.
    pub fn locate(&self, global: usize) -> Option<(usize, usize)> {
        Some((self.slot_class.get(global).copied()?, self.slot_index.get(global).copied()?))
    }

    /// The preallocated buffers of a global slot.
    pub fn get(&self, global: usize) -> Option<&PoolSlot> {
        let (class, index) = self.locate(global)?;
        self.slots.get(class).and_then(|c| c.get(index))
    }
}

/// One packed source of an expert projection for the staging thread: its quant kind and the bytes
/// in the file layout (`TensorBytes` is an `Arc` view into the mapping, so cloning it is cheap and
/// reading it is what faults the pages in, on the helper thread).
pub struct StageSource {
    pub kind: u32,
    pub bytes: TensorBytes,
}

/// Shapes of one expert projection for the staging conversion: `(rows, cols, bias rows, scale, input_scale)`.
pub type StageProjShape = (usize, usize, usize, f32, f32);

/// The three projections of one expert.
pub type StageExpertShapes = [StageProjShape; 3];

/// One staged projection: the device bytes a first upload keeps, its device type, the extra
/// bytes (a permutation or an FP32 scale table) and the bias bytes, all produced on the staging
/// thread by the backend's host conversion.
pub struct StagePart {
    pub quant_type: crate::backend::QuantType,
    pub bytes: Vec<u8>,
    pub extra: Option<Vec<u8>>,
    pub bias_bytes: Option<Vec<u8>>,
}

/// Whether an `apply_one_promotion` failure already wrote bytes into the slot (the mixed
/// expert case): the error carries the `emptied:` prefix the upload steps below add. Every
/// other failure (bad kinds, shapes, missing buffers, a failed table rewrite after a full
/// upload is still emptied by the caller through the same prefix on the rewrite) leaves the
/// slot either untouched or mixed; the caller decides by this tag, never by parsing text
/// elsewhere.
fn apply_failure_emptied(reason: &str) -> bool {
    reason.starts_with("emptied:")
}

/// The packed sources of one expert: (gate, up, down), gate `None` for plain experts.
pub type StageExpertSources = (Option<StageSource>, StageSource, StageSource);

/// State shared between the step thread and the staging helper thread.
pub struct StageShared {
    /// Expert identities to stage, in order (the promotions the policy named).
    pub queue: std::sync::Mutex<std::collections::VecDeque<crate::gpu_expert_cache::Promotion>>,
    pub notify: std::sync::Condvar,
    /// Finished promotions waiting to be applied (drained by the step thread between steps).
    pub done: std::sync::Mutex<Vec<StagedPromotion>>,
    /// Staging failed (the identity has no sources, or the backend refused the conversion):
    /// the step thread cancels these in the policy (victim and incoming expert unstaged again).
    pub failed: std::sync::Mutex<Vec<crate::gpu_expert_cache::Promotion>>,
    /// Shapes, biases and scales of every policy expert, for the staging conversion and the
    /// device-kind check: per policy layer and expert, (gate, up, down) of
    /// `(rows, cols, bias rows, scale, input_scale)`.
    pub shapes: std::sync::Mutex<Vec<Vec<StageExpertShapes>>>,
    /// Packed sources per policy (layer, expert): (gate, up, down), gate `None` for plain experts;
    /// for an F32 projection `kind` is 0 and `bytes` hold the f32 rows little-endian.
    pub sources: std::sync::Mutex<Vec<Vec<StageExpertSources>>>,
    /// The backend whose host conversion the staging thread runs (set with the sources).
    pub backend: std::sync::Mutex<Option<std::sync::Arc<dyn crate::backend::Backend>>>,
    /// Slot-eligibility answers per (file kind, rows, cols), shared between the planner probe
    /// (`moe_slots_ok`) and the pool installer: one conversion per distinct projection, not per
    /// layer or per expert.
    pub eligible: std::sync::Mutex<std::collections::HashMap<(crate::backend::QuantType, usize, usize), bool>>,
    /// The shared policy (set with the sources), so the staging thread can report its measured
    /// price to the price gate without the step thread's help.
    pub policy: std::sync::Mutex<Option<std::sync::Arc<crate::gpu_expert_cache::Shared>>>,
    pub stop: std::sync::atomic::AtomicBool,
}

impl StageShared {
    fn new() -> Self {
        Self {
            queue: std::sync::Mutex::new(std::collections::VecDeque::new()),
            notify: std::sync::Condvar::new(),
            done: std::sync::Mutex::new(Vec::new()),
            failed: std::sync::Mutex::new(Vec::new()),
            shapes: std::sync::Mutex::new(Vec::new()),
            sources: std::sync::Mutex::new(Vec::new()),
            backend: std::sync::Mutex::new(None),
            eligible: std::sync::Mutex::new(std::collections::HashMap::new()),
            policy: std::sync::Mutex::new(None),
            stop: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

/// Read the file bytes of one staged expert on the helper thread and run the backend's host
/// conversion over them: the device bytes, device type, extra bytes and bias bytes a first
/// upload would keep. The conversion runs here, never on the step thread, in parallel pieces
/// over the three projections. `None` when the identity is outside the sources (never staged)
/// or the conversion refuses the format.
fn stage_parts(shared: &StageShared, promo: crate::gpu_expert_cache::Promotion) -> Option<Vec<StagePart>> {
    let backend = shared.backend.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    let sources = shared.sources.lock().unwrap_or_else(|e| e.into_inner());
    let shapes = shared.shapes.lock().unwrap_or_else(|e| e.into_inner());
    let row = sources.get(promo.incoming.layer)?;
    let (gate, up, down) = row.get(promo.incoming.expert)?;
    let shape_row = shapes.get(promo.incoming.layer)?;
    let proj_shapes = shape_row.get(promo.incoming.expert)?;
    // Readahead the three tensors together: the conversion reads them sequentially, and a
    // cold page costs a storage round trip per fault without it.
    for source in [gate.as_ref(), Some(up), Some(down)].into_iter().flatten() {
        if source.bytes.is_mapped() {
            crate::expert_cache::will_need(source.bytes.as_ref());
        }
    }
    let convert = |source: &StageSource, (rows, cols, _bias_rows, scale, input_scale): &(usize, usize, usize, f32, f32)| -> Option<StagePart> {
        let kind = crate::backend::QuantType::from_gguf_type_id(source.kind);
        // Bias bytes are not converted (they are f32 in every layout); the step thread uploads
        // the host expert's bias into the slot, exactly what a first upload stores.
        let (device_type, bytes, extra) = backend.expert_device_part("staged-expert", source.bytes.as_ref(), kind, *rows, *cols, None, *scale, *input_scale).ok()?;
        Some(StagePart { quant_type: device_type, bytes, extra, bias_bytes: None })
    };
    // Convert the (up to) three projections in parallel pieces: each conversion is already
    // rayon-parallel internally for the big formats, and running the small projections
    // side by side overlaps their page faults with the large one's arithmetic.
    use rayon::prelude::*;
    let mut slots: Vec<Option<StagePart>> = vec![None, None, None];
    type StageJob<'a> = (usize, &'a StageSource, &'a StageProjShape);
    let jobs: Vec<StageJob<'_>> = {
        let mut v = Vec::with_capacity(3);
        if let Some(g) = gate {
            v.push((0, g, &proj_shapes[0]));
        }
        v.push((1, up, &proj_shapes[1]));
        v.push((2, down, &proj_shapes[2]));
        v
    };
    let results: Vec<Option<StagePart>> = jobs.par_iter().map(|(_, source, shape)| convert(source, shape)).collect::<Vec<_>>();
    for ((idx, _, _), part) in jobs.iter().zip(results) {
        slots[*idx] = Some(part?);
    }
    let parts: Vec<StagePart> = slots.into_iter().flatten().collect();
    Some(parts)
}

/// One staged promotion on its way from the helper thread to the step thread: the converted
/// device parts of the incoming expert (gate, up, down; gate absent for plain experts). `bytes`
/// is the total staged size, which bounds what one token may stage.
pub struct StagedPromotion {
    pub promo: crate::gpu_expert_cache::Promotion,
    pub parts: Vec<StagePart>,
    pub bytes: u64,
}

pub struct DeviceMoeFast {
    pub router: crate::backend::DeviceWeight,
    pub gate: Option<crate::backend::DeviceBuffer>,
    pub up: crate::backend::DeviceBuffer,
    pub down: crate::backend::DeviceBuffer,
    /// Tables of the experts' bias vectors (gpt-oss), when the projections have them.
    pub gate_bias: Option<crate::backend::DeviceBuffer>,
    pub up_bias: Option<crate::backend::DeviceBuffer>,
    pub down_bias: Option<crate::backend::DeviceBuffer>,
    /// Per-expert weight scale vectors (`{stem}.scale`), when non-unit.
    pub gate_scales: Option<crate::backend::DeviceBuffer>,
    pub up_scales: Option<crate::backend::DeviceBuffer>,
    pub down_scales: Option<crate::backend::DeviceBuffer>,
    /// True when fused gate+up can share a single per-expert scale vector.
    pub same_gate_up_scales: bool,
    pub kinds: [crate::backend::QuantType; 3],
    pub ff: usize,
    /// Every expert weight is a format of the int8 dot-product decode kernels (`moe_linear`).
    pub dp4a: bool,
    /// The device MoE operations (`Backend::moe_device_available`) serve this layer: general routing, grouped products for any number
    /// of rows, the shared expert and the combination without host work. `None`: the earlier softmax-only decode path.
    pub device: Option<DeviceMoeDevice>,
}

/// What the device MoE operations need besides the expert tables (see `rust_decoder/moe_device.rs`).
#[derive(Clone)]
pub struct DeviceMoeDevice {
    pub route: crate::backend::MoeRoute,
    /// Selection bias of the router (DeepSeek `e_score_correction_bias`).
    pub bias: Option<crate::backend::DeviceBuffer>,
    /// Gate vector of the shared expert (`sigmoid(g . x)`), when it has one.
    pub shared_gate: Option<crate::backend::DeviceBuffer>,
    /// The grouped GEMM runs the formats and widths of this layer (both pair tiles).
    pub grouped: bool,
    /// Latent-space experts (Nemotron-H, Kimi K3): the projections around the routed experts.
    pub latent: Option<DeviceLatent>,
}

/// `down` / `up` projections (hidden <-> latent width) and the optional RMS norm weights of the routed output in the latent space.
#[derive(Clone)]
pub struct DeviceLatent {
    pub down: crate::backend::DeviceWeight,
    pub up: crate::backend::DeviceWeight,
    pub norm: Option<crate::backend::DeviceBuffer>,
    pub width: usize,
}

/// MoVA routed value experts kept on the device (`K2 Horizon`).
pub struct DeviceValueMoe {
    pub router: crate::backend::DeviceWeight,
    pub bias: Option<crate::backend::DeviceBuffer>,
    pub experts: Vec<crate::backend::DeviceWeight>,
    /// Pointer table over `experts` (`quant_type`, `dp4a`, `grouped`) for fused decode/prefill launches.
    pub table: Option<(crate::backend::DeviceBuffer, crate::backend::QuantType, bool, bool)>,
    pub route: crate::backend::MoeRoute,
    pub used: usize,
    pub width: usize,
}

pub struct DeviceLayerWeights {
    pub attn_norm: Option<crate::backend::DeviceBuffer>,
    pub q: Option<crate::backend::DeviceWeight>,
    pub k: Option<crate::backend::DeviceWeight>,
    pub v: Option<crate::backend::DeviceWeight>,
    /// Output projection of the attention / mixer on the device (`None` for layers that run on the host or have no mixer).
    pub out: Option<crate::backend::DeviceWeight>,
    pub ffn_norm: Option<crate::backend::DeviceBuffer>,
    /// Biases of the four norms (LayerNorm models).
    pub attn_norm_b: Option<crate::backend::DeviceBuffer>,
    pub ffn_norm_b: Option<crate::backend::DeviceBuffer>,
    pub post_attn_norm_b: Option<crate::backend::DeviceBuffer>,
    pub post_ffn_norm_b: Option<crate::backend::DeviceBuffer>,
    /// The whole layer runs on the host (no kernels for its mixer / features): the residual stream goes down and comes back.
    pub host_layer: bool,
    /// The feed-forward runs on the host with the reference code (features without a device implementation).
    pub host_ffn: bool,
    /// Routed value experts (MoVA): the values of this layer come from the host reference, everything else runs on the device.
    pub host_values: bool,
    /// Projection of the separate attention output gate (AFMoE, K2 Horizon).
    pub attn_gate: Option<crate::backend::DeviceWeight>,
    /// A.X-K2: low-rank gates behind the input norm and the post-attention norm (`fc1` then `fc2`).
    pub attn_norm_gate: Option<(crate::backend::DeviceWeight, crate::backend::DeviceWeight)>,
    /// Doge: residual vectors, dynamic mask weights and routed experts on the device.
    doge: Option<DeviceDoge>,
    /// ZAYA: convolutional attention, residual vectors and router on the device.
    zaya: Option<DeviceZaya>,
    /// JetMoE: the mixture of attention heads on the device.
    moa: Option<DeviceMoa>,
    /// Step-3: `(norm, second query projection)`.
    q_low: Option<(crate::backend::DeviceBuffer, crate::backend::DeviceWeight)>,
    /// Kimi K3: score weights of the attention-residual mixtures in front of the attention and the feed-forward branch.
    res: Option<(crate::backend::DeviceBuffer, crate::backend::DeviceBuffer)>,
    /// JetMoE: `(ones, bias)` of the bias added behind the sum of the feed-forward experts.
    ffn_bias: Option<(crate::backend::DeviceBuffer, crate::backend::DeviceBuffer)>,
    pub ffn_norm_gate: Option<(crate::backend::DeviceWeight, crate::backend::DeviceWeight)>,
    /// BitNet sub-norms: over the attention output in front of the output projection / over the activated feed-forward product.
    pub attn_sub_norm: Option<crate::backend::DeviceBuffer>,
    pub ffn_sub_norm: Option<crate::backend::DeviceBuffer>,
    /// Query / key RMS norms (Qwen3, Gemma3 ...), applied over `weight.len()` values.
    pub q_norm: Option<crate::backend::DeviceBuffer>,
    pub k_norm: Option<crate::backend::DeviceBuffer>,
    /// Norms of the attention and feed-forward branch outputs (Gemma 2/3).
    pub post_attn_norm: Option<crate::backend::DeviceBuffer>,
    pub post_ffn_norm: Option<crate::backend::DeviceBuffer>,
    pub ffn_gate: Option<crate::backend::DeviceWeight>,
    pub ffn_up: Option<crate::backend::DeviceWeight>,
    pub ffn_down: Option<crate::backend::DeviceWeight>,
    pub moe: Option<DeviceMoe>,
    /// K2 Horizon MoVA value experts on the device.
    pub value_moe: Option<DeviceValueMoe>,
    /// Gated DeltaNet mixer resident on the device.
    delta: Option<DeviceDelta>,
    /// Multi-head latent attention projections resident on the device.
    mla: Option<DeviceMla>,
    /// Lightning indexer of a sparse-attention layer resident on the device (`Stream::dsa_select`).
    dsa: Option<DeviceDsa>,
    /// Block indexer of a MiniMax-M3 block-sparse attention layer resident on the device (`Stream::block_select`).
    m3: Option<DeviceM3>,
    /// An Inkling layer resident on the device.
    ink: Option<inkling_device::DeviceInk>,
    /// Mamba-2 mixer resident on the device.
    mamba: Option<DeviceMamba>,
    /// Short convolution resident on the device.
    shortconv: Option<DeviceShortConv>,
    /// Mamba-1 mixer resident on the device.
    mamba1: Option<DeviceMamba1>,
    /// xLSTM mLSTM layer resident on the device.
    xlstm: Option<DeviceXlstm>,
    /// RecurrentGemma recurrent block resident on the device.
    rglru: Option<DeviceRgLru>,
    /// The shared transformer block call in front of the Mamba-2 mixer (Zamba2).
    zamba: Option<zamba::DeviceZamba>,
    /// The Mamba-2 branch next to the attention (Falcon-H1) and its output projection.
    par_mamba: Option<(DeviceMamba, crate::backend::DeviceWeight)>,
    /// RWKV-6 / RWKV-7 layer (time mix and channel mix) resident on the device.
    rwkv: Option<rwkv::DeviceRwkv>,
    /// Kimi Delta Attention mixer resident on the device.
    kda: Option<kda::DeviceKda>,
    /// DeepSeek-V4 attention resident on the device.
    v4: Option<deepseek4::DeviceV4Layer>,
    /// Per-head attention sink logits (GPT-OSS).
    pub sinks: Option<Arc<Vec<f32>>>,
    /// q, k and v as one matrix (`FLLM_MERGE_PROJ`, narrow activations, Marlin 4-bit): `q`, `k` and `v` are `None` then.
    pub qkv: Option<DeviceMergedProj>,
    /// gate and up as one matrix: `ffn_gate` and `ffn_up` are `None` then, `ffn_down` is set.
    pub gate_up: Option<DeviceMergedProj>,
    /// Gemma per-layer input path after the feed-forward block: gate (hidden -> per-layer width), projection back and its norm.
    pub ple: Option<(crate::backend::DeviceWeight, crate::backend::DeviceWeight, crate::backend::DeviceBuffer)>,
    /// Gemma LAuReL low-rank residual block (`x + norm(right(left(normed)))`).
    pub laurel: Option<DeviceLaurel>,
    /// Gemma layer output scale (multiplies the residual stream at the end of the layer).
    pub out_scale: Option<f32>,
    /// Weightless RMS norm of every value head (Gemma 4 / 3n): a vector of ones of the value width.
    pub v_norm: Option<crate::backend::DeviceBuffer>,
}

/// Gemma LAuReL low-rank residual projections and norm resident on the device.
pub struct DeviceLaurel {
    pub left: crate::backend::DeviceWeight,
    pub right: crate::backend::DeviceWeight,
    pub norm: crate::backend::DeviceBuffer,
    pub norm_b: Option<crate::backend::DeviceBuffer>,
}

/// Several projections of a layer uploaded as one matrix (`FLLM_MERGE_PROJ`): rows of the parts in `parts` (q, k, v or gate, up, 0).
pub struct DeviceMergedProj {
    pub weight: crate::backend::DeviceWeight,
    pub parts: [usize; 3],
}

impl DeviceLayerWeights {
    /// A layer without device weights: it runs on the host (`host`), or another pipeline stage runs it.
    fn empty(host: bool) -> Self {
        Self {
            attn_norm: None,
            q: None,
            k: None,
            v: None,
            out: None,
            ffn_norm: None,
            attn_norm_b: None,
            ffn_norm_b: None,
            post_attn_norm_b: None,
            post_ffn_norm_b: None,
            host_layer: host,
            host_ffn: host,
            host_values: false,
            attn_gate: None,
            attn_norm_gate: None,
            ffn_norm_gate: None,
            doge: None,
            zaya: None,
            moa: None,
            q_low: None,
            ffn_bias: None,
            res: None,
            attn_sub_norm: None,
            ffn_sub_norm: None,
            q_norm: None,
            k_norm: None,
            post_attn_norm: None,
            post_ffn_norm: None,
            ffn_gate: None,
            ffn_up: None,
            ffn_down: None,
            moe: None,
            value_moe: None,
            delta: None,
            mla: None,
            dsa: None,
            m3: None,
            ink: None,
            mamba: None,
            shortconv: None,
            mamba1: None,
            xlstm: None,
            rglru: None,
            rwkv: None,
            kda: None,
            v4: None,
            zamba: None,
            par_mamba: None,
            sinks: None,
            qkv: None,
            gate_up: None,
            ple: None,
            laurel: None,
            out_scale: None,
            v_norm: None,
        }
    }
}

/// Tells the stream when a forward pass is over (`Stream::end_step`), on every return path of `forward_backend_inner`.
struct StepScope<'a>(&'a std::sync::Mutex<Box<dyn crate::backend::Stream>>);

impl Drop for StepScope<'_> {
    fn drop(&mut self) {
        if let Ok(mut stream) = self.0.lock() {
            stream.end_step();
        }
    }
}

/// Debug aid (`FLLM_DEBUG_SUMS=1`): prints the sum of a device buffer, to compare layer outputs with a reference.
fn debug_sum(stream: &mut dyn crate::backend::Stream, name: &str, buf: &crate::backend::DeviceBuffer) {
    if std::env::var_os("FLLM_DEBUG_SUMS").is_none() {
        return;
    }
    let mut host = vec![0.0f32; buf.size / 4];
    if stream.download(cast_f32_to_u8_mut(&mut host), buf).is_ok() {
        let n = host.len();
        eprintln!(
            "[sum] {name} {:.6} first {:.4} {:.4} {:.4} last {:.4} {:.4} {:.4}",
            host.iter().map(|&v| f64::from(v)).sum::<f64>(),
            host[0],
            host[1.min(n - 1)],
            host[2.min(n - 1)],
            host[n.saturating_sub(3)],
            host[n.saturating_sub(2)],
            host[n - 1]
        );
    }
}

/// RMS-normalizes `buf` in place over `weight.len()` values (through a pooled temporary); no-op without weights.
/// `FLLM_MERGE_PROJ`: q/k/v and gate/up uploaded as one matrix each. Needs narrow activations and a backend with the merged-projection operations (with FP32
/// activations the existing norm / GLU / conversion fusions of the separate projections are better). On by default where it can run (seven GEMMs per layer
/// become four: A100, Qwen2.5-7B AWQ, 40 users 2191 -> 2423 tokens/s); `0` keeps the projections separate. The merged GEMM has another reduction order
/// than the separate ones, so results can differ in the last bits.
fn merge_proj_requested(narrow: bool, supported: bool) -> bool {
    let value = std::env::var("FLLM_MERGE_PROJ").ok().map(|v| v.trim().to_ascii_lowercase());
    match value.as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") if !(narrow && supported) => {
            eprintln!("[fllm-rs] FLLM_MERGE_PROJ=1 needs FLLM_ACT_DTYPE=f16|bf16 and a CUDA GPU; projections stay separate");
            false
        }
        _ => narrow && supported,
    }
}

/// `FLLM_FUSE_QK_NORM_ROPE=1`: per-head RMS norm of q and k, rotary embedding and KV cache write in one kernel (default off until measured).
fn qk_norm_rope_fusion() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("FLLM_FUSE_QK_NORM_ROPE").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes")))
}

/// `FLLM_ACT_CHECK=1`: true for the first two forward passes of the process.
fn act_check_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static PASSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    *ON.get_or_init(|| matches!(std::env::var("FLLM_ACT_CHECK").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes")))
        && PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2
}

/// The per-layer statistics of `FLLM_ACT_CHECK`: largest residual value per layer, first layer with NaN / Inf, and how far the largest value is
/// from the FP16 limit.
fn report_act_check(stream: &mut dyn crate::backend::Stream, rows: usize, stats: &[(f32, u32)]) {
    let dtype = stream.act_dtype();
    if stats.is_empty() {
        eprintln!("[fllm-rs] FLLM_ACT_CHECK: this backend cannot inspect its activations");
        return;
    }
    let (mut worst, mut worst_layer) = (0f32, 0usize);
    for (i, (m, _)) in stats.iter().enumerate() {
        if *m > worst {
            worst = *m;
            worst_layer = i;
        }
    }
    let bad: Vec<(usize, u32)> = stats.iter().enumerate().filter(|(_, (_, b))| *b > 0).map(|(i, (_, b))| (i, *b)).collect();
    let headroom = if worst > 0.0 { 65504.0 / worst } else { f32::INFINITY };
    eprintln!(
        "[fllm-rs] FLLM_ACT_CHECK ({dtype}, {rows} rows, {} layers): largest |residual| {worst:.4e} after layer {worst_layer}; FP16 headroom {headroom:.1}x{}",
        stats.len(),
        match bad.first() {
            Some((layer, count)) => format!("; NaN/Inf first after layer {layer} ({count} values), {} layers affected", bad.len()),
            None => "; no NaN/Inf".to_owned(),
        }
    );
    if headroom < 4.0 || !bad.is_empty() {
        eprintln!("[fllm-rs] FLLM_ACT_CHECK: the residual stream is close to or beyond the FP16 range; use FLLM_ACT_DTYPE=bf16 (or f32) for this model");
    }
    if dtype == crate::backend::act_dtype::ActDtype::F16 && (headroom <= 1.0 || !bad.is_empty()) {
        eprintln!("[fllm-rs] FLLM_ACT_CHECK: FP16 overflow encountered (worst {worst:.4e}); falling back from FP16 to BF16 at runtime");
        let _ = stream.set_act_dtype(crate::backend::act_dtype::ActDtype::Bf16);
    }
}

fn device_rms_inplace(
    stream: &mut dyn crate::backend::Stream,
    scratch: &mut crate::backend::BufferPool,
    buf: &mut crate::backend::DeviceBuffer,
    weight: Option<&crate::backend::DeviceBuffer>,
    eps: f32,
    groups: usize,
) -> Result<(), String> {
    let Some(weight) = weight else {
        return Ok(());
    };
    let mut out = scratch.acquire(buf.size).map_err(|e| e.to_string())?;
    if groups > 1 {
        stream.rms_norm_grouped(&mut out, buf, weight, eps, groups).map_err(|e| e.to_string())?;
    } else {
        stream.rms_norm(&mut out, buf, weight, eps).map_err(|e| e.to_string())?;
    }
    std::mem::swap(buf, &mut out);
    scratch.recycle(out);
    Ok(())
}

/// Q8_0 blocks (`f16` scale, 32 `i8`) of `data`, whose length is a multiple of 32 (ggml's `quantize_row_q8_0`).
fn quantize_q8_0(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 32 * 34);
    for block in data.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend(block.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

/// `out = norm(x)` with the model's norm kind (RMS or LayerNorm).
#[allow(clippy::too_many_arguments)]
fn device_norm(
    stream: &mut dyn crate::backend::Stream,
    kind: NormKind,
    out: &mut crate::backend::DeviceBuffer,
    x: &crate::backend::DeviceBuffer,
    weight: &crate::backend::DeviceBuffer,
    bias: Option<&crate::backend::DeviceBuffer>,
    eps: f32,
    groups: usize,
) -> Result<(), String> {
    match kind {
        NormKind::Rms => {
            if groups > 1 {
                stream.rms_norm_grouped(out, x, weight, eps, groups)
            } else {
                stream.rms_norm(out, x, weight, eps)
            }
        }
        NormKind::Layer => stream.layer_norm(out, x, weight, bias, eps),
    }
    .map_err(|e| e.to_string())
}

/// In-place norm of a branch output (Gemma 2/3 post norms); nothing without a weight.
#[allow(clippy::too_many_arguments)]
fn device_post_norm_inplace(
    stream: &mut dyn crate::backend::Stream,
    scratch: &mut crate::backend::BufferPool,
    kind: NormKind,
    buf: &mut crate::backend::DeviceBuffer,
    weight: Option<&crate::backend::DeviceBuffer>,
    bias: Option<&crate::backend::DeviceBuffer>,
    eps: f32,
    groups: usize,
) -> Result<(), String> {
    let Some(weight) = weight else {
        return Ok(());
    };
    let mut out = scratch.acquire(buf.size).map_err(|e| e.to_string())?;
    device_norm(stream, kind, &mut out, buf, weight, bias, eps, groups)?;
    std::mem::swap(buf, &mut out);
    scratch.recycle(out);
    Ok(())
}

/// Code of an activation for `Stream::activation` / `activation_glu`.
fn act_code(a: Activation) -> i32 {
    match a {
        Activation::Silu => 0,
        Activation::GeluTanh => 1,
        Activation::GeluErf => 2,
        Activation::Relu => 3,
        Activation::ReluSquared => 4,
    }
}

fn device_scale_inplace(
    stream: &mut dyn crate::backend::Stream,
    scratch: &mut crate::backend::BufferPool,
    buf: &mut crate::backend::DeviceBuffer,
    scale: f32,
) -> Result<(), String> {
    if (scale - 1.0).abs() < 1e-7 {
        return Ok(());
    }
    let err = |e: crate::backend::BackendError| e.to_string();
    if stream.supports_value_scale() && !stream.act_dtype().is_narrow() {
        stream.scale_inplace(buf, scale).map_err(err)?;
        return Ok(());
    }
    let mut copy = scratch.acquire(buf.size).map_err(err)?;
    stream.copy_buffer(&mut copy, buf).map_err(err)?;
    stream.residual_add(buf, &copy, scale - 1.0).map_err(err)?;
    scratch.recycle(copy);
    Ok(())
}

pub struct DeviceModelWeights {
    pub layers: Vec<DeviceLayerWeights>,
    pub final_norm: crate::backend::DeviceBuffer,
    pub final_norm_b: Option<crate::backend::DeviceBuffer>,
    /// Kimi K3: score weights of the attention-residual mixture in front of the output norm.
    pub output_res: Option<crate::backend::DeviceBuffer>,
    pub head: crate::backend::DeviceWeight,
    /// (cos, sin) of the global and the sliding-window rotary table, shared with every
    /// `RopeParams` so a step does not copy them.
    pub rope: Vec<SharedRopeTable>,
    pub alibi: Option<Arc<Vec<f32>>>,
    /// Gemma per-layer inputs: the projection of the embeddings to `layers x width` (the rest of the path is cheap and stays on the host).
    pub ple_proj: Option<crate::backend::DeviceWeight>,
    /// Gemma per-layer inputs: the norm weight of one layer's slice (`width` floats); with it the whole path runs on the device.
    pub ple_norm: Option<crate::backend::DeviceBuffer>,
    /// Hyper-connection weights (Hy4, GLM-5-Next, DeepSeek-V4); the streams then live in their own buffer during a pass.
    hc: Option<DeviceHcModel>,
    /// DeepSeek-V4: `head_dim` ones, the weight of the plain RMS norm of every query head.
    v4_ones: Option<crate::backend::DeviceBuffer>,
    /// Gates, n-gram embeddings and token indexers of Qwen3.8-Flash-Next; its streams likewise live in a buffer of their own.
    q4: Option<qwen4::DeviceQwen4>,
    /// Inkling 2 / Inkling2-Loop device weights.
    ink2: Option<inkling2_device::DeviceInk2>,
}

/// Rotary cos/sin tables shared between the decoder and device `RopeParams`.
pub type SharedRopeTable = (Arc<Vec<f32>>, Arc<Vec<f32>>);

/// Batch sizes a decode step is padded to when it runs as a CUDA graph.
const GRAPH_BUCKETS: [usize; 13] = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 256];

/// Block tables of `rows` rows of equal width (`tables.len() / rows`) padded to `stride` entries per row with -1.
fn pad_tables(rows: usize, stride: usize, tables: &[i64]) -> Vec<i64> {
    let width = tables.len() / rows.max(1);
    let mut full = vec![-1i64; rows * stride];
    for r in 0..rows {
        full[r * stride..r * stride + width].copy_from_slice(&tables[r * width..(r + 1) * width]);
    }
    full
}

/// `FLLM_NO_LINEAR_GROUP=1`: q, k and v are separate launches again. (gate and up as one launch were measured slower than two: 267 against 238 us per layer on an A100.)
fn group_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("FLLM_NO_LINEAR_GROUP").is_some())
}

/// Prompt chunks of at least this many rows take their embedding rows from the device (`FLLM_PREFILL_DEVICE_EMBED`).
const DEVICE_EMBED_ROWS: usize = 32;

/// Batches whose block tables hold at least this many entries (rows x stride) are packed to the blocks of their longest row (`compact_stride`).
const COMPACT_TABLE_ENTRIES: usize = 1 << 15;

/// Largest batch a decode step may have to run as a CUDA graph: `FLLM_CUDA_GRAPH_MAX_ROWS` (default 64, at most 256, in the buckets).
fn graph_max_rows() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let asked = std::env::var("FLLM_CUDA_GRAPH_MAX_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
        GRAPH_BUCKETS.iter().copied().filter(|b| *b <= asked.max(1)).max().unwrap_or(1)
    })
}

/// The numbers of decode rows that cover every decode graph a server of `max_seqs` sequences can need: one per bucket, the largest one capped at `max_seqs`.
pub fn graph_warm_sizes(max_seqs: usize) -> Vec<usize> {
    let limit = graph_max_rows();
    let mut sizes = Vec::new();
    for bucket in GRAPH_BUCKETS {
        if bucket > limit {
            break;
        }
        sizes.push(bucket.min(max_seqs.max(1)));
        if bucket >= max_seqs {
            break;
        }
    }
    sizes.dedup();
    sizes
}

/// Buckets for prompt chunk CUDA graphs (`FLLM_CUDA_GRAPH_PREFILL`).
pub const PREFILL_GRAPH_BUCKETS: [usize; 5] = [128, 256, 512, 1024, 2048];

/// `FLLM_CUDA_GRAPH_PREFILL`: piecewise CUDA graphs around attention for prompt chunks (default off).
pub fn graph_prefill_switch() -> bool {
    static SWITCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SWITCH.get_or_init(|| matches!(std::env::var("FLLM_CUDA_GRAPH_PREFILL").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes")))
}

/// A decode step recorded for one padded batch size: the persistent input (residual stream) and output (logits) buffers.
struct DecodeGraph {
    id: usize,
    x_in: crate::backend::DeviceBuffer,
    /// Gemma per-layer inputs: the token-identity part (`rows x layers x width`), filled before every launch like `x_in`.
    ple_in: Option<crate::backend::DeviceBuffer>,
    head_out: crate::backend::DeviceBuffer,
    has_shortconv: bool,
}
/// What `forward_backend_inner` takes from / hands to a graph capture.
struct GraphIo {
    x_in: crate::backend::DeviceBuffer,
    ple_in: Option<crate::backend::DeviceBuffer>,
    head_out: Option<crate::backend::DeviceBuffer>,
}
enum GraphMode<'a> {
    Off,
    Capture(&'a mut GraphIo),
}

/// Set by the runtime right before a decode-only step in which every sequence samples greedily: the next head projection then
/// returns the argmax ids (`take_greedy_ids`) instead of downloading `rows x vocab` logits.
static GREEDY_IDS_REQUEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GREEDY_IDS: std::sync::Mutex<Option<Vec<i32>>> = std::sync::Mutex::new(None);

thread_local! {
    /// Set by the diffusion loop right before a greedy pass: the next head projection of this thread then returns the argmax id and its
    /// plain-softmax probability per requested row (`take_argmax_probs`) instead of `rows x vocab` logits. A backend without the operation
    /// leaves the slot empty and the pass returns its logits.
    static ARGMAX_PROB_REQUEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ARGMAX_PROBS: std::cell::RefCell<Option<Vec<(i32, f32)>>> = const { std::cell::RefCell::new(None) };
}

/// The rows of the next forward pass that the device should sample (`FLLM_DEVICE_SAMPLING`, on by default on CUDA, see docs/speculative-decoding.md), and the
/// result. Like the greedy ids they travel through statics because the decoder is shared by the runtime and the draft engines.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct DeviceSampleJob {
    pub rows: Vec<crate::backend::SampleRowParams>,
    pub pen: Vec<(i32, i32)>,
    pub bias: Vec<(i32, f32)>,
    pub mask: Vec<u32>,
    pub mask_words: usize,
    pub top_stride: usize,
    /// The job of a step launched ahead of time: the token sampled by the step before it is not in the penalty lists yet, the device adds it
    /// (`Stream::sample_rows_async`). `with_appended` gives the job the runtime builds once it has that token.
    pub append_last: bool,
}
impl DeviceSampleJob {
    /// The job with the sampled `ids` (one per row) inside the penalty lists of the rows that have penalties, the way `sampling::penalty_pairs` would
    /// have built them: sorted by token, a token already listed counts once more.
    pub(crate) fn with_appended(&self, ids: &[i64], vocab: usize) -> DeviceSampleJob {
        if !self.append_last {
            return self.clone();
        }
        let mut out = DeviceSampleJob { rows: self.rows.clone(), bias: self.bias.clone(), mask: self.mask.clone(), mask_words: self.mask_words, top_stride: self.top_stride, ..Default::default() };
        for (r, row) in out.rows.iter_mut().enumerate() {
            let start = row.pen_off as usize;
            let mut list: Vec<(i32, i32)> = self.pen[start..start + row.pen_len as usize].to_vec();
            let penalised = (row.repetition_penalty - 1.0).abs() >= 1e-5 || row.presence_penalty != 0.0 || row.frequency_penalty != 0.0;
            if let Some(&t) = ids.get(r).filter(|&&t| penalised && t >= 0 && (t as usize) < vocab) {
                match list.binary_search_by_key(&(t as i32), |e| e.0) {
                    Ok(i) => list[i].1 += 1,
                    Err(i) => list.insert(i, (t as i32, 1)),
                }
            }
            row.pen_off = out.pen.len() as i32;
            row.pen_len = list.len() as i32;
            out.pen.extend(list);
        }
        out
    }
    pub(crate) fn batch(&self) -> crate::backend::SampleBatch<'_> {
        crate::backend::SampleBatch { rows: &self.rows, pen: &self.pen, bias: &self.bias, mask: &self.mask, mask_words: self.mask_words, top_stride: self.top_stride }
    }
}
static SAMPLE_JOB: std::sync::Mutex<Option<DeviceSampleJob>> = std::sync::Mutex::new(None);
static SAMPLE_RESULT: std::sync::Mutex<Option<crate::backend::SampleOutput>> = std::sync::Mutex::new(None);

/// What a decode step returns to the runtime (the ids of an argmax, or the result of a sampler job) and with it the kind of step that can be launched ahead
/// of the runtime's call for it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AheadKind {
    Greedy,
    Sample(DeviceSampleJob),
}
/// Set by the runtime next to a request for greedy ids or a sampler job: what the request of the step after this one will be if no sequence ends and no
/// batch change happens (the same kind, the sampler job with the draw numbers one further). The decoder launches that step as soon as this one is on the
/// device (`AheadStep`).
static AHEAD_REQUEST: std::sync::Mutex<Option<AheadKind>> = std::sync::Mutex::new(None);
static AHEAD_LAUNCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AHEAD_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AHEAD_DISCARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Set after an error in a launch made ahead of time: the steps then run one after the other as before.
static AHEAD_BROKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ASYNC_SCHEDULING_DEFAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Steps launched ahead of the runtime's call, and how many of them it used / threw away.
pub(crate) fn async_scheduling_stats() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (AHEAD_LAUNCHED.load(Relaxed), AHEAD_HITS.load(Relaxed), AHEAD_DISCARDS.load(Relaxed))
}

/// `FLLM_ASYNC_SCHEDULING`: `0`, `off` or `false` run every decode step after the host has the previous one; `1`, `on` or `true` launch the next step of a
/// plain decode batch before the host has processed the previous one (the sampled ids feed it on the device; the step is thrown away when the batch
/// changes). Unset, it is on when the model runs on a CUDA device.
pub(crate) fn async_scheduling_enabled() -> bool {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("FLLM_ASYNC_SCHEDULING").ok());
    device_sampling_choice(env.as_deref(), ASYNC_SCHEDULING_DEFAULT.load(std::sync::atomic::Ordering::Relaxed)) && !AHEAD_BROKEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// The input of a decode step: embedding rows made on the host, or the embedding of the ids the last launch sampled (on the device).
enum StepInput<'a> {
    Host(&'a [f32]),
    Device(&'a AheadEmbed),
}
/// The batch of a decode step as `try_graph_decode` sees it (the rows as given, and padded to the size of the graph).
struct AsyncLaunch<'a> {
    bucket: usize,
    rows: usize,
    lengths: &'a [i64],
    tables: &'a [i64],
    ids_p: &'a [i64],
    lengths_p: &'a [i64],
    tables_p: &'a [i64],
    positions: &'a [usize],
}

/// Do two block tables give the rows of `lengths` the same blocks? Only the blocks that hold the tokens count: the scheduler may append a block for the
/// growth to come between two steps, and the step does not read it. `geometry` is `(entries per table, tokens per block)`.
fn same_blocks((stride, block_size): (usize, usize), lengths: &[i64], a: &[i64], b: &[i64]) -> bool {
    if a.len() != b.len() || a.len() != lengths.len() * stride {
        return false;
    }
    lengths.iter().enumerate().all(|(r, &length)| {
        let used = (length.max(0) as usize).div_ceil(block_size).min(stride);
        a[r * stride..r * stride + used] == b[r * stride..r * stride + used]
    })
}

struct ConvRollbackEntry {
    first: i64,
    buf: crate::backend::DeviceBuffer,
    lens: Vec<usize>,
}
struct ConvRollback {
    conv_count: usize,
    entries: Vec<ConvRollbackEntry>,
}

/// A decode step that was launched before the runtime asked for it, on the assumption that every sequence goes on with the token the previous step sampled.
struct AheadStep {
    bucket: usize,
    /// The lengths and block tables of the rows the step was launched with, and the request it answers.
    lengths: Vec<i64>,
    tables: Vec<i64>,
    kind: AheadKind,
    /// The pinned result slot of the launch.
    slot: usize,
    /// The token ids the step was fed with: the ids the step before returned (known once the host collected them).
    ids: Option<Vec<i64>>,
    /// Pre-step shortconv state backup when this step ran with `has_shortconv`.
    conv_rollback: Option<ConvRollback>,
}
impl AheadStep {
    /// Does the call of the runtime ask for exactly what this step computed? The request it carries is the one this step was launched with, with the
    /// sampled ids in the penalty lists (`DeviceSampleJob::with_appended`). `geometry`: `(entries per block table, tokens per block, vocabulary)`.
    fn answers(&self, geometry: (usize, usize, usize), bucket: usize, ids: &[i64], lengths: &[i64], tables: &[i64], kind: Option<&AheadKind>) -> bool {
        let (stride, block_size, vocab) = geometry;
        if self.bucket != bucket || self.ids.as_deref() != Some(ids) || self.lengths != lengths || !same_blocks((stride, block_size), lengths, &self.tables, tables) {
            return false;
        }
        match (&self.kind, kind) {
            (AheadKind::Greedy, Some(AheadKind::Greedy)) => true,
            (AheadKind::Sample(launched), Some(AheadKind::Sample(asked))) => launched.with_appended(ids, vocab) == *asked,
            _ => false,
        }
    }
}
#[derive(Default)]
struct AheadState {
    step: Option<AheadStep>,
    conv_pool: Vec<crate::backend::DeviceBuffer>,
}
/// The token embedding on the device: the next step reads it with the ids the sampler just produced.
struct AheadEmbed {
    table: crate::backend::DeviceBuffer,
    kind: u32,
    scale: f32,
}

/// `FLLM_DEVICE_SAMPLING`: `0`, `off` or `false` keep the sampler of decode steps on the host, `1`, `on` or `true` ask for the device sampler on any
/// backend (one without the kernel warns once and samples on the host). Unset, it is on when the model runs on a CUDA device (the kernels passed
/// the `sampling` self test on an A100 and sampled requests of 16 users went from 336 to 786 tokens/s there) and off elsewhere.
pub(crate) fn device_sampling_enabled() -> bool {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("FLLM_DEVICE_SAMPLING").ok());
    device_sampling_choice(env.as_deref(), DEVICE_SAMPLING_DEFAULT.load(std::sync::atomic::Ordering::Relaxed))
}

/// The value of `FLLM_DEVICE_SAMPLING` (if set) against the default of the backend.
fn device_sampling_choice(env: Option<&str>, backend_default: bool) -> bool {
    match env.map(str::trim) {
        Some("1" | "on" | "true") => true,
        Some("0" | "off" | "false") => false,
        _ => backend_default,
    }
}

static DEVICE_SAMPLING_DEFAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The backend a model runs on decides the default of [`device_sampling_enabled`] (set when a CUDA backend is initialised).
#[cfg(feature = "cuda")]
pub(crate) fn set_device_sampling_default(on: bool) {
    DEVICE_SAMPLING_DEFAULT.store(on, std::sync::atomic::Ordering::Relaxed);
    ASYNC_SCHEDULING_DEFAULT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Run the job on the device if the backend can; `None` leaves the logits to the caller.
fn run_device_sample(stream: &mut dyn crate::backend::Stream, logits: &crate::backend::DeviceBuffer, vocab: usize, rows: usize) -> bool {
    let mut job_slot = SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(job) = job_slot.take() else { return false };
    if job.rows.len() != rows {
        return false;
    }
    match stream.sample_rows(logits, vocab, &job.batch()) {
        Ok(out) => {
            *SAMPLE_RESULT.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
            true
        }
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| eprintln!("[fllm-rs] device sampling unavailable, sampling on the host: {e}"));
            false
        }
    }
}

/// Snapshot of the KV-resident window counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvResidentStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_copied: u64,
    pub evictions: u64,
    pub calls: u64,
    pub overflows: u64,
    pub resident: usize,
    pub window: usize,
    /// Synchronising downloads/uploads of the write-back and miss copies.
    pub sync_downloads: u64,
    pub sync_uploads: u64,
    /// Row-group splits of over-window unions in this decoder's lifetime.
    pub row_group_splits: u64,
}

pub struct RustDecoder {
    mtp: Option<MtpProjection>,
    /// The hyper-connection NextN block loaded for MTP drafting (Qwen3.8-Flash-Next): when present,
    /// `forward_mtp_hidden` runs it instead of the single-stream block.
    q4_mtp: Option<qwen4::Qwen4Mtp>,
    /// Owner of the expert cache tables of the MoE layers (keeps the read-ahead thread alive).
    expert_cache: Option<crate::expert_cache::ExpertCache>,
    /// The hot-expert pool of the model (docs/moe-streaming.md): the policy (slots, counts, promotions)
    /// shared with the metrics and the Studio status; `None` when the model has no routed layers on a
    /// device, or the slot plan is off.
    gpu_experts: std::sync::Mutex<Option<std::sync::Arc<crate::gpu_expert_cache::Shared>>>,
    /// Identity of the model file for the saved profile (the arch and a fingerprint of its tensor index:
    /// a `GgufModel` does not carry its path, and the profile must follow the file, not the process).
    gpu_expert_model: String,
    /// Last minute the saved profile was written (at most once a minute while running, and on drop).
    gpu_expert_saved: std::sync::Mutex<Option<std::time::Instant>>,
    /// Position of every layer in the hot-expert policy tables (its index in the eligible layers,
    /// `usize::MAX` when the layer is not in the policy). Precomputed when the policy is built, so
    /// routing never rescans all layers (`gpu_expert_policy_pos`).
    gpu_policy_pos: std::sync::Mutex<Vec<usize>>,
    /// State shared with the staging helper thread (work queue, finished list, failed list,
    /// packed byte sources with their shapes and the backend, and the stop flag); see `StageShared`.
    gpu_stage: std::sync::Arc<StageShared>,
    /// The staging helper thread (reads and packs expert bytes off the step thread); `None`
    /// until the first promotion is planned.
    gpu_stager: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Bytes handed to the helper thread but not yet applied (the per-token staging bound).
    gpu_staged_bytes: std::sync::atomic::AtomicU64,
    /// Last layer index seen by the step dispatch (the once-per-token adaptation marker).
    gpu_last_layer: std::sync::Mutex<Option<i64>>,
    /// Wall start of the token step in flight (the round-time report to the policy).
    gpu_round_started: std::sync::Mutex<Option<std::time::Instant>>,
    cfg: ModelConfig,
    profile: bool,
    embedding: Embedding,
    layers: Vec<Layer>,
    head: Linear,
    final_norm: Norm,
    /// Per-layer embeddings (Gemma 4 E2B / E4B).
    ple: Option<PleGlobal>,
    /// Gemma 3n stream projections.
    altup: Option<AltupGlobal>,
    rope: Arc<Vec<RopeTables>>,
    groups: usize,
    stride: usize,
    block_size: usize,
    pool_blocks: usize,
    kv_kind: i32,
    /// The KV cache holds MLA latents (`FLLM_MLA=latent`, `GgufModel::enable_mla_latent`); the layers run `device_mla_latent`.
    mla_latent: bool,
    /// Offsets of every layer's region in the key and value pools.
    kvl: crate::kv_geometry::KvPoolLayout,
    pool: rayon::ThreadPool,
    /// A larger pool for batches of at least [`PREFILL_ROWS`] rows (prompts are compute-bound and use the second hardware thread
    /// of every core, decoding is memory-bound and does not); `None` when it would not differ from `pool`.
    prefill_pool: Option<rayon::ThreadPool>,
    /// Learned absolute position embeddings, `positions x hidden`.
    position_table: Option<Vec<f32>>,
    /// ZAYA: scale and bias of the input embeddings.
    zaya_input: Option<(Vec<f32>, Vec<f32>)>,
    /// LayerNorm applied to the embeddings before the first layer (BLOOM).
    embd_norm: Option<Norm>,
    /// Recurrent state of hybrid layers, per live sequence.
    states: std::sync::Mutex<StateStore>,
    /// Copies of the recurrent state taken inside a verification pass (`state_api::StepCheckpoints`).
    step_ckpts: std::sync::Mutex<state_api::StepCheckpoints>,
    /// Recurrent state of the DeltaNet layers that run on the device.
    device_states: std::sync::Mutex<DeviceStates>,
    state_capacity: usize,
    backend: Option<Arc<dyn crate::backend::Backend>>,
    backend_stream: Option<std::sync::Mutex<Box<dyn crate::backend::Stream>>>,
    backend_stream2: Option<std::sync::Mutex<Box<dyn crate::backend::Stream>>>,
    backend_weights: Option<Arc<DeviceModelWeights>>,
    /// The hot-expert slot pool (docs/moe-streaming.md): the device weights of the resident experts,
    /// behind the per-layer pointer tables. Interior mutability: promotions applied between steps
    /// replace a slot's weights and rewrite two table entries under this lock (the lock is held only
    /// for the table writes, never during a forward pass that reads the tables... the forward reads
    /// the tables through `&self` borrows taken before the lock, and promotions never run during a
    /// forward, so the pool is only written between steps).
    expert_pool: std::sync::Mutex<Option<ExpertPool>>,
    backend_kv: Option<crate::backend::DeviceKvCache>,
    /// KV-resident window (`--kv-resident`): set before `init_backend` attaches
    /// a device; the host copy and map are built when the window pool is allocated.
    kv_resident_request: crate::kv_resident::KvResidentRequest,
    /// Complete-KV-fits-beside-weights verdict from the planner (`true` when
    /// unknown: auto then stays off, which is the safe side).
    kv_resident_complete_fits: bool,
    kv_resident: std::sync::Mutex<Option<crate::kv_resident::KvResidentState>>,
    backend_scratch: Option<std::sync::Mutex<crate::backend::BufferPool>>,
    /// CUDA graphs of decode steps by padded batch size (see `try_graph_decode`).
    graphs: std::sync::Mutex<std::collections::HashMap<usize, DecodeGraph>>,
    graph_ok: std::sync::OnceLock<bool>,
    graph_failed: std::sync::atomic::AtomicBool,
    /// The decode step that is already on the device for the next call (see `AheadStep`), and the device copy of the token embedding it reads.
    ahead: std::sync::Mutex<AheadState>,
    ahead_embed: std::sync::OnceLock<Option<AheadEmbed>>,
    /// The embedding / output tensors of the file are BF16: `FLLM_ACT_DTYPE=auto` then picks BF16 (the GGUF does not record the config dtype).
    act_source_bf16: bool,
    /// This decoder is one rank of a tensor / pipeline / expert parallel group.
    par: Option<Arc<crate::parallel::ParCtx>>,
    /// Embedding output of the current pass (Zamba2's shared blocks read it again at every call).
    embed_stash: hybrid::EmbedStash,
    pub tree_mask: Option<Vec<bool>>,
    pub tree_prefix_len: usize,
    pub tree_num_nodes: usize,
    /// Multimodal rotary layout (Qwen2-VL family): which position axis each rotary lane reads.
    mrope: Option<MropeState>,
    /// Three-axis position ids of the rows of the next forward pass; set by the runtime for batches that hold a sequence with media.
    row_positions3: std::sync::Mutex<Option<Vec<[u32; 3]>>>,
    /// DeepStack features (Qwen3-VL) of the next forward pass: per decoder layer, (row, values) added to the hidden state after that layer.
    row_deepstack: std::sync::Mutex<Option<Arc<DeepstackLevels>>>,
    /// Custom visible lengths per row in attention (bidirectional image attention, prefix-LM mask).
    row_visible_lengths: std::sync::Mutex<Option<Vec<usize>>>,
    /// DeepSeek-V4 attention and hyper-connection weights.
    v4: Option<Box<deepseek4::V4Model>>,
    /// MiniMax-M3 weights.
    minimax3: Option<Box<minimax3::Minimax3Model>>,
    qwen4: Option<Box<qwen4::Qwen4Model>>,
    /// Score weights of the attention residual over the blocks at the end of the model.
    output_res: Option<Vec<f32>>,
    /// LongCat-Flash-Lite n-gram embeddings and the token history they read.
    ngram: Option<Box<NgramEmb>>,
    ngram_store: std::sync::Mutex<NgramStore>,
    /// Inkling weights.
    inkling: Option<Box<inkling::InklingModel>>,
    /// Inkling 2 / Inkling2-Loop weights.
    inkling2: Option<Box<inkling2::Ink2Model>>,
    /// Hyper-connection weights of Hy4 and GLM-5-Next.
    hc: Option<Box<hc::HcModel>>,
    /// Token ids of the rows of the current pass (hash-routed experts).
    row_ids: std::sync::Mutex<Vec<i64>>,
    /// Indexer keys of the sparse-attention layers (host path).
    dsa: DsaStore,
    /// `FLLM_DSA=dense`: attend to every token (exact up to `top_k` tokens of context, an approximation beyond).
    dsa_dense: bool,
    /// `FLLM_DSA=exact`: run the sparse-attention layers on the host also when a device is in use. Without it a device keeps
    /// the dense attention of its own kernels (and says so once).
    dsa_exact_on_device: bool,
    /// The accelerator runs the lightning indexer and the sparse attention of the layers (`Stream::dsa_select`); set when the model is attached.
    dsa_device: bool,
    /// The accelerator runs the hyper-connections (`Stream::hc_mix`, `Stream::hc_combine`); set when the model is attached.
    hc_device: bool,
    /// MiniMax-M3 on the accelerator: the block indexer and the block-sparse attention run on the device (`Stream::block_select`); set when the model is attached.
    m3_device: bool,
    /// MiniMax-M3 runs on the accelerator at all (`m3_device`, or dense attention with `FLLM_DSA=dense`).
    m3_run: bool,
    /// Inkling runs on the accelerator (convolutions, relative-position attention, experts); set when the model is attached.
    ink_device: bool,
    /// Inkling 2 / Inkling2-Loop runs completely on the accelerator; set when the model is attached.
    ink2_device: bool,
    /// Latent-space experts run through the device MoE operations (`moe_device_latent`); false: those layers use the host (`FLLM_LATENT=device` not set, or a backend
    /// without `Backend::moe_device_available`).
    latent_device: bool,
    /// The device has `Stream::xielu` (Apertus' plain feed-forward runs on it).
    xielu_device: bool,
    /// DiffLlama's differential attention runs on the device (value expansion and head mix kernels).
    diff_device: bool,
    /// A.X-K2's gated norms and query gate run on the device (built from existing operations).
    axk2_device: bool,
    /// Doge's dynamic mask attention, residual vectors and routed experts run on the device.
    doge_device: bool,
    /// ZAYA's convolutional attention, residual vectors and router run on the device (the experts need the device MoE path).
    zaya_device: bool,
    /// JetMoE's mixture of attention heads and the bias behind its experts run on the device.
    moa_device: bool,
    /// Kimi K3's attention-residual blocks run on the device.
    attn_res_device: bool,
    /// The accelerator runs DeepSeek-V4 completely (`hc_device` is set with it); set when the model is attached.
    v4_device: bool,
    /// Qwen3.8-Flash-Next runs on the device (streams, n-gram embeddings and token indexer included).
    q4_device: bool,
    /// Multi-layer hidden-state tap `(target_layer_ids, buffer [rows, K * hidden])` for DSpine/DFlash drafts.
    layer_tap: std::sync::Mutex<Option<(Vec<usize>, Vec<f32>)>>,
}

/// DeepStack features: per decoder layer, (row, values) pairs.
type DeepstackLevels = Vec<Vec<(usize, Vec<f32>)>>;
/// Per position axis, the (cos, sin) rotary tables of the device path.
type AxisTables = Vec<(Arc<Vec<f32>>, Arc<Vec<f32>>)>;

/// Multimodal rotary embedding of a model: lane-to-axis map and (built on first use by the device path) one pair of rotary tables per axis
/// that rotate only the lanes of that axis and leave the others unchanged, so three plain rope calls compose to the three-axis rotation.
struct MropeState {
    axes: Vec<u8>,
    axis_tables: std::sync::OnceLock<AxisTables>,
}

/// Selection of the k-pool indexer for a query that sees `n` tokens: the `topk / kpool` best complete pools (a pool is visible once its
/// last token is) and, with `always_tail`, the tokens of the incomplete pool the query is in. `store(p)` is `[key, gate score]` of
/// token `p`.
fn pooled_selection<'a>(ic: &crate::config::IndexerConfig, q: &[f32], weights: &[f32], ape: &[f32], n: usize, store: impl Fn(usize) -> &'a [f32], trace: bool) -> Vec<u32> {
    let (dim, kpool, heads) = (ic.dim, ic.kpool, weights.len());
    let complete = n / kpool;
    let (scale, head_scale) = ((dim as f32).powf(-0.5), (heads as f32).powf(-0.5));
    let scored: Vec<(f32, u32)> = (0..complete)
        .map(|pool| {
            // softmax over the pool of (gate score + position bias), per channel, weighting the keys
            let mut pooled = vec![0.0f32; dim];
            for (c, out) in pooled.iter_mut().enumerate() {
                let logits: Vec<f32> = (0..kpool).map(|j| store(pool * kpool + j)[dim + c] + ape[j * dim + c]).collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                *out = exps.iter().enumerate().map(|(j, e)| e / sum * store(pool * kpool + j)[c]).sum();
            }
            let mut score = 0.0f32;
            for h in 0..heads {
                let dot = compute::dot(&q[h * dim..(h + 1) * dim], &pooled) * scale;
                if dot > 0.0 {
                    score += dot * weights[h] * head_scale;
                }
            }
            (score, pool as u32)
        })
        .collect();
    if trace {
        let mut all = scored.clone();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        eprintln!("[dsa-pools] visible tokens {n}: {:?}", &all[..all.len().min(ic.topk / kpool + 2)]);
    }
    let mut chosen: Vec<u32> = best_positions(scored, ic.topk / kpool).into_iter().flat_map(|pool| (0..kpool as u32).map(move |j| pool * kpool as u32 + j)).collect();
    if ic.always_tail {
        chosen.extend(((n - n % kpool) as u32)..n as u32);
    }
    chosen.sort_unstable();
    chosen
}

/// The positions of the `k` highest scores, ascending. Equal scores keep the lower position (the score of a key whose indexer heads
/// are all in the ReLU's dead zone is exactly 0, so ties are common when a query has fewer than `k` positive keys).
fn best_positions(mut scored: Vec<(f32, u32)>, k: usize) -> Vec<u32> {
    if k == 0 || scored.is_empty() {
        return Vec::new();
    }
    let k = k.min(scored.len());
    scored.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut best: Vec<u32> = scored[..k].iter().map(|s| s.1).collect();
    best.sort_unstable();
    best
}

fn rms(x: &mut [f32], weight: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(weight.len()) {
        let inv = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps)
            .sqrt()
            .recip();
        for (x, w) in row.iter_mut().zip(weight) {
            *x *= inv * w;
        }
    }
}
/// `x += b * scale`, spread over the pool for long vectors (elementwise, so identical results).
fn add_scaled(x: &mut [f32], b: &[f32], scale: f32) {
    let add = |x: &mut [f32], b: &[f32]| {
        for (x, b) in x.iter_mut().zip(b) {
            *x += b * scale;
        }
    };
    if x.len() >= 1 << 16 {
        x.par_chunks_mut(8192)
            .zip(b.par_chunks(8192))
            .for_each(|(x, b)| add(x, b));
    } else {
        add(x, b);
    }
}

/// Rows from which a normalisation is spread over the pool (a row is independent of the others,
/// so the result is the same bit for bit).
const PARALLEL_NORM_ROWS: usize = 8;

fn grouped_rms(x: &mut [f32], weight: &[f32], eps: f32, groups: usize) {
    let size = weight.len() / groups;
    let one = |row: &mut [f32]| {
        for (x, w) in row.chunks_exact_mut(size).zip(weight.chunks_exact(size)) {
            rms(x, w, eps);
        }
    };
    if x.len() >= PARALLEL_NORM_ROWS * weight.len() {
        x.par_chunks_exact_mut(weight.len()).for_each(one);
    } else {
        x.chunks_exact_mut(weight.len()).for_each(one);
    }
}
fn layer_norm(x: &mut [f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) {
    let one = |row: &mut [f32]| {
        let mean = row.iter().sum::<f32>() / row.len() as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / row.len() as f32;
        let inv = (var + eps).sqrt().recip();
        for (i, (x, w)) in row.iter_mut().zip(weight).enumerate() {
            *x = (*x - mean) * inv * w + bias.map_or(0.0, |b| b[i]);
        }
    };
    if x.len() >= PARALLEL_NORM_ROWS * weight.len() {
        x.par_chunks_exact_mut(weight.len()).for_each(one);
    } else {
        x.chunks_exact_mut(weight.len()).for_each(one);
    }
}

/// Applies the per-head query / key norm. Models with a LayerNorm there (Persimmon) carry a bias;
/// everything else uses a weight-only RMSNorm.
fn qk_norm_cpu(x: &mut [f32], weight: Option<&[f32]>, bias: Option<&[f32]>, eps: f32) {
    let Some(weight) = weight else {
        return;
    };
    if bias.is_some() {
        layer_norm(x, weight, bias, eps);
    } else {
        rms(x, weight, eps);
    }
}

/// Splits Persimmon's fused `attn_qkv` projection into separate Q / K / V projections. The HF
/// checkpoint (and the GGUF produced from it) lays the rows out head-interleaved: for every head
/// the three `head_dim`-wide blocks `[q_h, k_h, v_h]` are contiguous, so each part gathers its own
/// blocks instead of taking one contiguous slice.
fn persimmon_qkv(
    mapping: &MappedGguf,
    fused: &str,
    bias: &str,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Attn, String> {
    let tensor = Tensor::load(mapping, fused)?;
    if tensor.shape != [hidden, 3 * hidden] || tensor.data.len() != 3 * hidden * hidden {
        return Err(format!(
            "Persimmon attn_qkv must be an unquantized [{hidden}, {}] tensor",
            3 * hidden
        ));
    }
    let cols = hidden;
    let take = |part: usize, hk: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(hk * head_dim * cols);
        for h in 0..hk {
            let base = (h * 3 + part) * head_dim;
            for r in 0..head_dim {
                let row = (base + r) * cols;
                out.extend_from_slice(&tensor.data[row..row + cols]);
            }
        }
        out
    };
    let bias_full = if has_tensor(mapping, bias) {
        Some(vector(mapping, bias, 3 * hidden)?)
    } else {
        None
    };
    let take_bias = |part: usize, hk: usize| -> Option<Vec<f32>> {
        bias_full.as_ref().map(|b| {
            let mut out = Vec::with_capacity(hk * head_dim);
            for h in 0..hk {
                let base = (h * 3 + part) * head_dim;
                out.extend_from_slice(&b[base..base + head_dim]);
            }
            out
        })
    };
    let build = |part: usize, hk: usize, data: Vec<f32>| -> Result<Linear, String> {
        let mut l = Linear::from_parts(
            Tensor {
                shape: vec![cols, hk * head_dim],
                data,
            },
            hk * head_dim,
            cols,
            take_bias(part, hk),
        )?;
        l.enable_fast_cpu();
        Ok(l)
    };
    Ok(Attn::Std {
        q: build(0, heads, take(0, heads))?,
        k: build(1, kv_heads, take(1, kv_heads))?,
        v: build(2, kv_heads, take(2, kv_heads))?,
    })
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}
fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}
/// Chebyshev fit of erfc (Numerical Recipes), fractional error below 1.2e-7.
fn erf(x: f32) -> f32 {
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let tau = t
        * (-x * x - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    (if x >= 0.0 { 1.0 - tau } else { tau - 1.0 }) as f32
}
fn activate(activation: Activation, x: f32) -> f32 {
    match activation {
        Activation::Silu => x / (1.0 + (-x).exp()),
        Activation::GeluTanh => gelu_tanh(x),
        Activation::GeluErf => gelu_erf(x),
        Activation::Relu => x.max(0.0),
        Activation::ReluSquared => x.max(0.0) * x.max(0.0),
    }
}

/// Rotate the first `rope_dims` values of every head. `positions[r]` is the position of row `r`.
#[allow(clippy::too_many_arguments)]
fn apply_rope(
    x: &mut [f32],
    heads: usize,
    dim: usize,
    rope_dims: usize,
    neox: bool,
    positions: &[usize],
    tables: &RopeTables,
) {
    let half = tables.half;
    debug_assert_eq!(half * 2, rope_dims);
    for (r, &position) in positions.iter().enumerate() {
        let cos = &tables.cos[position * half..(position + 1) * half];
        let sin = &tables.sin[position * half..(position + 1) * half];
        for h in 0..heads {
            let head = &mut x[(r * heads + h) * dim..(r * heads + h) * dim + rope_dims];
            for d in 0..half {
                let (a_index, b_index) = if neox {
                    (d, d + half)
                } else {
                    (2 * d, 2 * d + 1)
                };
                let (a, b) = (head[a_index], head[b_index]);
                head[a_index] = a * cos[d] - b * sin[d];
                head[b_index] = b * cos[d] + a * sin[d];
            }
        }
    }
}

fn write_q8_cache_row(
    q_words: &mut [u16],
    scales: &mut [u16],
    slot: usize,
    kv: usize,
    group: usize,
    row: &[f32],
) {
    debug_assert!(group > 0 && kv.is_multiple_of(group));
    debug_assert_eq!(row.len(), kv);
    let groups_per_slot = kv / group;
    debug_assert!(scales.len().is_multiple_of(groups_per_slot));
    let slots = scales.len() / groups_per_slot;
    debug_assert!(slot < slots);
    debug_assert_eq!(q_words.len(), (slots * kv).div_ceil(2));

    #[cfg(target_endian = "little")]
    {
        // Q bytes and FP16 scales occupy disjoint halves of the cache allocation.
        // The caller split them before creating these slices, and this byte view
        // never reaches the optional pad byte after an odd total Q byte count.
        let q_bytes = unsafe {
            std::slice::from_raw_parts_mut(q_words.as_mut_ptr().cast::<u8>(), q_words.len() * 2)
        };
        for (g, chunk) in row.chunks_exact(group).enumerate() {
            let q_start = slot * kv + g * group;
            let scale_index = slot * groups_per_slot + g;
            crate::cpu_kernels::encode_q8_cache_group(
                chunk,
                &mut q_bytes[q_start..q_start + group],
                &mut scales[scale_index],
            );
        }
    }

    #[cfg(target_endian = "big")]
    {
        for (g, chunk) in row.chunks_exact(group).enumerate() {
            let amax = chunk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let d = amax / 127.0f32;
            scales[slot * groups_per_slot + g] = f16::from_f32(d).to_bits();
            for (j, &x) in chunk.iter().enumerate() {
                let q = if d == 0.0 {
                    0
                } else {
                    (x / d).round().clamp(-127.0, 127.0) as i8
                };
                let index = slot * kv + g * group + j;
                let word = &mut q_words[index / 2];
                let shift = index % 2 * 8;
                *word = (*word & !(255 << shift)) | ((q as u8 as u16) << shift);
            }
        }
    }
}

fn has_tensor(mapping: &MappedGguf, name: &str) -> bool {
    mapping.index().tensors.iter().any(|t| t.name == name)
}

fn tensor_rows(mapping: &MappedGguf, name: &str) -> Option<usize> {
    mapping
        .index()
        .tensors
        .iter()
        .find(|t| t.name == name)
        .map(|t| t.dimensions.iter().skip(1).product::<u64>() as usize)
}

fn vector(mapping: &MappedGguf, name: &str, size: usize) -> Result<Vec<f32>, String> {
    let t = Tensor::load(mapping, name)?;
    if t.data.len() != size {
        return Err(format!(
            "invalid norm {name}: {:?}, expected {size} values",
            t.shape
        ));
    }
    Ok(t.data)
}

fn load_norm(mapping: &MappedGguf, base: &str, size: usize) -> Result<Option<Norm>, String> {
    let weight = format!("{base}.weight");
    if !has_tensor(mapping, &weight) {
        return Ok(None);
    }
    let bias = format!("{base}.bias");
    Ok(Some(Norm {
        weight: vector(mapping, &weight, size)?,
        bias: if has_tensor(mapping, &bias) {
            Some(vector(mapping, &bias, size)?)
        } else {
            None
        },
    }))
}

fn cast_f32_to_u8(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 4) }
}

fn cast_f32_to_u8_mut(slice: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), slice.len() * 4) }
}

fn cast_i32_to_u8(slice: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 4) }
}

fn cast_i64_to_u8(slice: &[i64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 8) }
}

/// Batches of at least this many rows run on the larger prefill pool when there is one.
const PREFILL_ROWS: usize = 8;

impl Drop for RustDecoder {
    fn drop(&mut self) {
        // Stop the staging helper thread first (it only reads the mapping, which the decoder owns).
        self.gpu_stage.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.gpu_stage.notify.notify_all();
        if let Ok(mut slot) = self.gpu_stager.lock() {
            if let Some(handle) = slot.take() {
                let _ = handle.join();
            }
        }
        // Write the saved profile on drop: the last minute of learning is not lost with the process
        // (while running, `save_gpu_expert_profile` writes at most once a minute). Tests write into
        // a folder of their own (`FLLM_GPU_EXPERT_PROFILE` or the scratch profile folder), never
        // into the user's autotune cache.
        if let Some(shared) = self.gpu_experts() {
            if !shared.model_path.is_empty() {
                if let Ok(policy) = shared.policy.lock() {
                    let path = crate::gpu_expert_cache::profile_file_default(&shared.model_path);
                    let _ = crate::gpu_expert_cache::save_profile(&path, &shared.model_path, &policy, &shared.layer_of_pos);
                }
            }
            crate::gpu_expert_cache::unregister(&shared);
        }
    }
}


/// Rows `first..first + count` of an activation array with `width` values per row. A stream with FP16 or BF16 activations packs them into the
/// first half of a buffer that is sized for FP32, so the position follows the stored type; the length stays the FP32 one that the operations check.
fn act_rows(stream: &dyn crate::backend::Stream, buf: &crate::backend::DeviceBuffer, first: usize, count: usize, width: usize) -> Result<crate::backend::DeviceBuffer, String> {
    buf.slice(first * width * stream.act_dtype().bytes(), count * width * 4).map_err(|e| e.to_string())
}

/// Sparse attention callback of `kv_resident_run_groups`:
/// (stream, out, q, kv, remap tables, pool layer, selection, width, params).
#[allow(clippy::type_complexity)]
type KvSparseAttn = dyn Fn(&mut dyn crate::backend::Stream, &mut crate::backend::DeviceBuffer, &crate::backend::DeviceBuffer, &crate::backend::DeviceKvCache, &[i64], usize, &crate::backend::DeviceBuffer, usize, &crate::backend::AttentionParams) -> Result<(), String>;
impl RustDecoder {
    /// The pool for a step of `rows` rows: single rows (decoding) use the decode pool.
    fn pool_for(&self, rows: usize) -> &rayon::ThreadPool {
        match &self.prefill_pool {
            Some(pool) if rows >= PREFILL_ROWS => pool,
            _ => &self.pool,
        }
    }

    pub fn load(model: &GgufModel, device: &str) -> Result<Self, String> {
        Self::load_layers(model, device, None)
    }

    /// Load with the typed `--kv-resident` request set before any device
    /// attaches (see `load_layers_ex_req`).
    pub fn load_with_kv_resident(model: &GgufModel, device: &str, request: crate::kv_resident::KvResidentRequest, complete_fits: bool) -> Result<Self, String> {
        Self::load_layers_ex_req(model, device, None, None, request, complete_fits)
    }

    /// One rank of a parallel group: only this rank's pipeline stage is loaded, and every projection is cut to this rank's share.
    pub(crate) fn load_sharded(model: &GgufModel, device: &str, par: Arc<crate::parallel::ParCtx>) -> Result<Self, String> {
        Self::load_layers_ex(model, device, None, Some(par))
    }

    /// Hybrid architectures whose NextN block is a plain attention layer (no recurrent state of its own).
    pub(crate) fn mtp_supports_stateful(arch: &str) -> bool {
        matches!(arch, "qwen35" | "qwen35moe" | "qwen3next")
    }

    /// The prefix of the NextN block's layer tensors. DeepSeek / GLM files keep them under the NextN prefix
    /// (`blk.N.nextn.attn_norm`); llama.cpp's Qwen3.5 files keep the layer under `blk.N` and only the NextN extras
    /// (`eh_proj`, `enorm`, `hnorm`, `shared_head_norm`) under `blk.N.nextn`.
    fn mtp_layer_prefix(map: &MappedGguf, prefix: &str) -> String {
        match prefix.strip_suffix(".nextn") {
            Some(layer) if !has_tensor(map, &format!("{prefix}.attn_norm.weight")) && has_tensor(map, &format!("{layer}.attn_norm.weight")) => layer.to_owned(),
            _ => prefix.to_owned(),
        }
    }

    /// Load the hyper-connection NextN block (in-file or sidecar `mtp_file`) as the MTP draft decoder.
    pub(crate) fn load_mtp_q4(model: &GgufModel, source: &MappedGguf, device: &str) -> Result<Self, String> {
        let _ = device;
        let (mut decoder, block) = Self::load_q4_mtp(model, source)?;
        decoder.q4_mtp = Some(block);
        Ok(decoder)
    }

    /// Load the MTP draft decoder, taking the NextN block from `source` when given (a separate sidecar file)
    /// and from the model file otherwise.
    pub(crate) fn load_mtp_mapped(model: &GgufModel, source: Option<&MappedGguf>, device: &str) -> Result<Self, String> {
        if let Some(source) = source {
            if Self::q4_mtp_block(source, model.config().layers).is_none() {
                return Err("MTP: the named --mtp-file carries no Qwen3.8 NextN block (no blk.N.nextn.hc_head_down.weight)".into());
            }
            return Self::load_mtp_q4(model, source, device);
        }
        Self::load_mtp(model, device)
    }

    pub(crate) fn load_mtp(model: &GgufModel, device: &str) -> Result<Self, String> {
        let arch = model.config().arch.as_str();
        if model.is_stateful() && !Self::mtp_supports_stateful(arch) {
            return Err(
                "MTP speculative decoding is unavailable for stateful DeltaNet/Mamba models".into(),
            );
        }
        if !matches!(arch, "deepseek2" | "glm4moe" | "qwen35" | "qwen35moe" | "qwen3next") {
            return Err(format!(
                "MTP is supported only for DeepSeek-V2/V3, GLM-4 MoE, Qwen3-Next and Qwen3.5, got {}",
                model.config().arch
            ));
        }
        let map = model.mapping();
        let canonical = "blk.0.nextn";
        // A Qwen3.8-Flash-Next NextN block (in-file after the trunk, or a separate sidecar named with
        // `--mtp-file`) is a hyper-connection layer: run it through the Qwen4 block loader instead of the
        // single-stream path below.
        if Self::q4_mtp_block(map, model.config().layers).is_some() {
            return Self::load_mtp_q4(model, map, device);
        }
        let trunk_nextn = format!("blk.{}.nextn", model.config().layers);
        let phys_nextn = {
            let meta = &map.index().metadata;
            let phys: u64 = meta
                .get(&format!("{arch}.block_count"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(model.config().layers as u64);
            format!("blk.{}.nextn", phys.saturating_sub(1))
        };
        let appended = if has_tensor(map, &format!("{trunk_nextn}.eh_proj.weight")) {
            trunk_nextn.clone()
        } else if has_tensor(map, &format!("{phys_nextn}.eh_proj.weight")) {
            phys_nextn.clone()
        } else {
            trunk_nextn.clone()
        };
        let prefix = if has_tensor(map, &format!("{canonical}.eh_proj.weight")) {
            canonical
        } else {
            &appended
        };
        let layer = Self::mtp_layer_prefix(map, prefix);
        let ffn_norm = if has_tensor(map, &format!("{layer}.post_attention_norm.weight")) { "post_attention_norm" } else { "ffn_norm" };
        for (base, suffix) in [
            (prefix, "eh_proj"),
            (prefix, "enorm"),
            (prefix, "hnorm"),
            (&layer, "attn_norm"),
            (&layer, ffn_norm),
            (&layer, "attn_output"),
        ] {
            let name = format!("{base}.{suffix}.weight");
            if !has_tensor(map, &name) {
                return Err(format!("MTP: missing GGUF tensor {name}; older imports retaining raw HF NextN names must be converted again"));
            }
        }
        if !has_tensor(map, &format!("{layer}.ffn_up.weight"))
            && !has_tensor(map, &format!("{layer}.ffn_gate_inp.weight"))
        {
            return Err(format!(
                "MTP: missing {layer}.ffn_up.weight or {layer}.ffn_gate_inp.weight"
            ));
        }
        Self::load_layers(model, device, Some(prefix))
    }

    fn load_layers(
        model: &GgufModel,
        device: &str,
        mtp_prefix: Option<&str>,
    ) -> Result<Self, String> {
        Self::load_layers_ex(model, device, mtp_prefix, None)
    }

    fn load_layers_ex(
        model: &GgufModel,
        device: &str,
        mtp_prefix: Option<&str>,
        par: Option<Arc<crate::parallel::ParCtx>>,
    ) -> Result<Self, String> {
        Self::load_layers_ex_req(model, device, mtp_prefix, par, crate::kv_resident::KvResidentRequest::Off, true)
    }

    /// As `load_layers_ex`, with the typed `--kv-resident` request set on
    /// the decoder before `set_device` attaches a backend (the request
    /// must arrive before `init_backend` allocates the KV pool).
    fn load_layers_ex_req(
        model: &GgufModel,
        device: &str,
        mtp_prefix: Option<&str>,
        par: Option<Arc<crate::parallel::ParCtx>>,
        kv_req: crate::kv_resident::KvResidentRequest,
        kv_fits: bool,
    ) -> Result<Self, String> {
        if par.is_some() && mtp_prefix.is_some() {
            return Err("MTP speculative decoding is not available with tensor / pipeline parallelism".into());
        }
        let state_capacity = model.max_sequences().max(1) * 2;
        let mapping = model.mapping();
        let mut cfg = model.config().clone();
        if mtp_prefix.is_some() {
            // the NextN block is the decoder's only layer (index 0) and has the model's attention geometry, whatever the per-layer
            // geometry of the trunk says about its layer 0 (a DeltaNet layer without KV heads in Qwen3.5)
            cfg.layer_geoms = None;
            cfg.qwen4 = None;
        }
        let meta = &mapping.index().metadata;
        let hidden = cfg.hidden;
        // the projections of an MLA layer have the per-head widths of the model, also when the cache geometry is the latent one
        let dk = match &cfg.mla {
            Some(m) => m.nope + m.rope,
            None => cfg.head_dim,
        };
        if cfg.v4.is_none() && cfg.inkling.is_none() && cfg.inkling2.is_none() && cfg.minimax3.is_none() && (0..cfg.layers).any(|l| {
            let (d, r) = if cfg.mla.is_some() { (dk, cfg.rope.dims) } else { (cfg.layer_head_dim(l), cfg.layer_rope_dims(l)) };
            !d.is_multiple_of(2) || !r.is_multiple_of(2) || r > d
        }) {
            return Err("the decoder requires even head and rotary dimensions".into());
        }
        if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
            return Err("invalid normalization epsilon".into());
        }
        let groups = meta
            .get(&format!("{}.attention.group_norm_groups", cfg.arch))
            .and_then(Value::as_u64)
            .map_or(1, |n| n as usize);
        if groups == 0 || !hidden.is_multiple_of(groups) {
            return Err("invalid grouped normalization".into());
        }
        // Prism files (Bonsai 2.5) store most projections with rotated inputs; every projection named in the file reads the rotation
        let prism = crate::hadamard::PrismHadamard::from_metadata(meta)?;
        let linear = |name: &str, rows, cols| -> Result<Linear, String> {
            let mut l = Linear::load(mapping, name, rows, cols)?;
            l.replace_weights(model.adapted_projection(&format!("{name}.weight")))?;
            if let Some(p) = &prism {
                l.set_input_transform(p.transform(&format!("{name}.weight"), cols)?)?;
            }
            l.enable_fast_cpu();
            Ok(l)
        };
        let part = |name: &str, bias: &str, first, rows, cols| -> Result<Linear, String> {
            let mut l = Linear::load_rows(mapping, name, Some(bias), first, rows, cols)?;
            if let Some(p) = &prism {
                l.set_input_transform(p.transform(name, cols)?)?;
            }
            l.enable_fast_cpu();
            Ok(l)
        };
        let layer_range = if mtp_prefix.is_some() {
            cfg.layers..cfg.layers + 1
        } else {
            0..cfg.layers
        };
        let expert_cache = if par.is_none() && mtp_prefix.is_none() && cfg.moe.is_some() { crate::expert_cache::ExpertCache::new(&cfg.arch) } else { None };
        let mut layers = Vec::with_capacity(layer_range.len());
        let mut saw_indexer = false;
        for i in layer_range {
            if cfg.inkling2.is_some() || par.as_ref().is_some_and(|ctx| !ctx.layer_range(cfg.layers).contains(&i)) {
                // another pipeline stage runs this layer, or Inkling 2 loads its physical and loop layers directly
                layers.push(par_shard::placeholder_layer());
                continue;
            }
            let p = mtp_prefix.map_or_else(|| format!("blk.{i}"), |pre| Self::mtp_layer_prefix(mapping, pre));
            let (heads, kv_heads, dk, dv) = (cfg.layer_heads(i), cfg.layer_kv_heads(i), cfg.layer_head_dim(i), cfg.layer_value_dim(i));
            let ff_i = cfg.layer_ff(i);
            let kv_shared = mtp_prefix.is_none() && cfg.layer_kv_source(i).is_some();
            let k_eq_v = !kv_shared && has_tensor(mapping, &format!("{p}.attn_k.weight")) && !has_tensor(mapping, &format!("{p}.attn_v.weight")) && cfg.arch == "gemma4";
            // differential attention: v_proj has one value head per key head; the doubled value of the cache is built from it
            let diff_layer = has_tensor(mapping, &format!("{p}.attn_lambda_q1.weight"));
            let (qr, kr, vr) = (heads * dk, kv_heads * dk, if diff_layer { kv_heads * dv / 2 } else { kv_heads * dv });
            let q_rows = tensor_rows(mapping, &format!("{p}.attn_q.weight"));
            let output_gate = q_rows == Some(2 * qr) && cfg.mla.is_none();
            // Step-3: the width of the first query projection (the columns of the second one)
            let q_low_cols = mapping.index().tensors.iter().find(|t| t.name == format!("{p}.attn_q_low.weight")).and_then(|t| t.dimensions.first().map(|&c| c as usize));
            let attn = if has_tensor(mapping, &format!("{p}.xlstm_q.weight")) {
                let heads = cfg.layer_heads(i);
                let dqk = tensor_rows(mapping, &format!("{p}.xlstm_q.weight")).ok_or("xLSTM layer without query projection")? / heads;
                Attn::Xlstm(Box::new(Xlstm {
                    q: linear(&format!("{p}.xlstm_q"), heads * dqk, hidden)?,
                    k: linear(&format!("{p}.xlstm_k"), heads * dqk, hidden)?,
                    v: linear(&format!("{p}.xlstm_v"), hidden, hidden)?,
                    o: linear(&format!("{p}.xlstm_o"), hidden, hidden)?,
                    i: linear(&format!("{p}.xlstm_i"), heads, hidden)?,
                    f: linear(&format!("{p}.xlstm_f"), heads, hidden)?,
                    norm: vector(mapping, &format!("{p}.xlstm_norm.weight"), hidden)?,
                    heads,
                    dqk,
                }))
            } else if let (Some(rg), true) = (cfg.rglru.as_ref(), cfg.rglru.as_ref().is_some_and(|r| r.layers.get(i).copied().unwrap_or(false))) {
                let (w, k, blocks) = (rg.width, rg.kernel, rg.blocks);
                let bw = w / blocks;
                Attn::Rglru(Box::new(RgLru {
                    y: linear(&format!("{p}.rglru_y"), w, hidden)?,
                    x: linear(&format!("{p}.rglru_x"), w, hidden)?,
                    conv: vector(mapping, &format!("{p}.rglru_conv.weight"), w * k)?,
                    conv_bias: vector(mapping, &format!("{p}.rglru_conv.bias"), w)?,
                    a: vector(mapping, &format!("{p}.rglru_a.weight"), w)?,
                    input_gate: vector(mapping, &format!("{p}.rglru_input_gate.weight"), blocks * bw * bw)?,
                    input_gate_bias: vector(mapping, &format!("{p}.rglru_input_gate.bias"), w)?,
                    recurrent_gate: vector(mapping, &format!("{p}.rglru_recurrent_gate.weight"), blocks * bw * bw)?,
                    recurrent_gate_bias: vector(mapping, &format!("{p}.rglru_recurrent_gate.bias"), w)?,
                }))
            } else if cfg
                .shortconv
                .as_ref()
                .is_some_and(|s| s.layers.get(i).copied().unwrap_or(false))
            {
                let sc = cfg
                    .shortconv
                    .as_ref()
                    .ok_or("missing ShortConv configuration")?;
                let count = hidden
                    .checked_mul(sc.kernel)
                    .ok_or("ShortConv weight size overflow")?;
                Attn::ShortConv(Box::new(ShortConv {
                    input: linear(&format!("{p}.shortconv_in"), 3 * hidden, hidden)?,
                    conv: vector(mapping, &format!("{p}.shortconv_conv.weight"), count)?,
                    bias: if has_tensor(mapping, &format!("{p}.shortconv_conv.bias")) {
                        Some(vector(
                            mapping,
                            &format!("{p}.shortconv_conv.bias"),
                            hidden,
                        )?)
                    } else {
                        None
                    },
                }))
            } else if let (Some(m), true) = (
                &cfg.mamba1,
                has_tensor(mapping, &format!("{p}.ssm_x.weight")),
            ) {
                let conv = Tensor::load(mapping, &format!("{p}.ssm_conv1d.weight"))?.data;
                if conv.len() != m.inner * m.conv_kernel {
                    return Err(format!("invalid ssm_conv1d in layer {i}"));
                }
                let bias_name = format!("{p}.ssm_conv1d.bias");
                Attn::Mamba1(Box::new(Mamba1 {
                    input: linear(&format!("{p}.ssm_in"), 2 * m.inner, hidden)?,
                    conv,
                    conv_bias: if has_tensor(mapping, &bias_name) {
                        Some(vector(mapping, &bias_name, m.inner)?)
                    } else {
                        None
                    },
                    x_proj: linear(&format!("{p}.ssm_x"), m.rank + 2 * m.state, m.inner)?,
                    dt_proj: linear(&format!("{p}.ssm_dt"), m.inner, m.rank)?,
                    decay: vector(mapping, &format!("{p}.ssm_a"), m.inner * m.state)?,
                    skip: vector(mapping, &format!("{p}.ssm_d"), m.inner)?,
                    norms: hybrid::load_inner_norms(mapping, &p, m)?,
                }))
            } else if let (Some(m), true) = (
                &cfg.mamba,
                has_tensor(mapping, &format!("{p}.ssm_in.weight")) && !has_tensor(mapping, &format!("{p}.attn_q.weight")),
            ) {
                let conv_dim = m.inner + 2 * m.groups * m.state;
                let conv = Tensor::load(mapping, &format!("{p}.ssm_conv1d.weight"))?.data;
                if conv.len() != conv_dim * m.conv_kernel {
                    return Err(format!("invalid ssm_conv1d in layer {i}"));
                }
                let bias_name = format!("{p}.ssm_conv1d.bias");
                Attn::Mamba(Box::new(Mamba {
                    input: linear(&format!("{p}.ssm_in"), m.inner + conv_dim + m.heads, hidden)?,
                    conv,
                    conv_bias: if has_tensor(mapping, &bias_name) {
                        Some(vector(mapping, &bias_name, conv_dim)?)
                    } else {
                        None
                    },
                    dt_bias: vector(mapping, &format!("{p}.ssm_dt.bias"), m.heads)?,
                    decay: vector(mapping, &format!("{p}.ssm_a"), m.heads)?,
                    skip: vector(mapping, &format!("{p}.ssm_d"), m.heads)?,
                    norm: vector(mapping, &format!("{p}.ssm_norm.weight"), m.inner)?,
                }))
            } else if let (Some(d), true) = (
                &cfg.delta,
                has_tensor(mapping, &format!("{p}.ssm_conv1d.weight")),
            ) {
                let value_dim = d.v_heads * d.v_dim;
                let conv_dim = 2 * d.k_heads * d.k_dim + value_dim;
                let conv = Tensor::load(mapping, &format!("{p}.ssm_conv1d.weight"))?.data;
                if conv.len() != conv_dim * d.conv_kernel {
                    return Err(format!("invalid ssm_conv1d in layer {i}"));
                }
                Attn::Linear(Box::new(DeltaNet {
                    qkv: linear(&format!("{p}.attn_qkv"), conv_dim, hidden)?,
                    gate: linear(&format!("{p}.attn_gate"), value_dim, hidden)?,
                    beta: linear(&format!("{p}.ssm_beta"), d.v_heads, hidden)?,
                    alpha: linear(&format!("{p}.ssm_alpha"), d.v_heads, hidden)?,
                    conv,
                    dt_bias: vector(mapping, &format!("{p}.ssm_dt.bias"), d.v_heads)?,
                    decay: vector(mapping, &format!("{p}.ssm_a"), d.v_heads)?,
                    norm: vector(mapping, &format!("{p}.ssm_norm.weight"), d.v_dim)?,
                }))
            } else if let Some(kda) = kda::Kda::load(&cfg, mapping, &p, i, &linear)? {
                Attn::Kda(Box::new(kda))
            } else if let Some(m) = &cfg.mla {
                let q_a = match m.q_lora {
                    Some(rank) => Some((
                        linear(&format!("{p}.attn_q_a"), rank, hidden)?,
                        scaled(vector(mapping, &format!("{p}.attn_q_a_norm.weight"), rank)?, cfg.mla_scales.map(|s| s.0)),
                    )),
                    None => None,
                };
                let rows_of = |name: &str, first: usize, rows: usize, cols: usize| -> Result<Linear, String> {
                    let mut l = Linear::load_rows(mapping, name, None, first, rows, cols)?;
                    l.replace_weights(model.adapted_projection(&format!("{name}.weight")))?;
                    l.enable_fast_cpu();
                    Ok(l)
                };
                let q = match m.q_lora {
                    Some(rank) if cfg.mla_q_gate => rows_of(&format!("{p}.attn_q_b.weight"), 0, qr, 2 * rank)?,
                    Some(rank) => linear(&format!("{p}.attn_q_b"), qr, rank)?,
                    None => linear(&format!("{p}.attn_q"), qr, hidden)?,
                };
                let kv_rows = heads * (m.nope + m.value);
                let kv_b = if has_tensor(mapping, &format!("{p}.attn_kv_b.weight")) {
                    linear(&format!("{p}.attn_kv_b"), kv_rows, m.kv_lora)?
                } else {
                    // split form: attn_k_b is stored transposed per head
                    let k_b = Tensor::load(mapping, &format!("{p}.attn_k_b.weight"))?.data;
                    let v_b = Tensor::load(mapping, &format!("{p}.attn_v_b.weight"))?.data;
                    if k_b.len() != heads * m.kv_lora * m.nope
                        || v_b.len() != heads * m.value * m.kv_lora
                    {
                        return Err(format!("invalid attn_k_b/attn_v_b shapes in layer {i}"));
                    }
                    let mut data = Vec::with_capacity(kv_rows * m.kv_lora);
                    for h in 0..heads {
                        for j in 0..m.nope {
                            data.extend(
                                (0..m.kv_lora).map(|c| k_b[(h * m.kv_lora + c) * m.nope + j]),
                            );
                        }
                        data.extend_from_slice(
                            &v_b[h * m.value * m.kv_lora..(h + 1) * m.value * m.kv_lora],
                        );
                    }
                    let mut l = Linear::from_parts(
                        Tensor {
                            shape: vec![m.kv_lora, kv_rows],
                            data,
                        },
                        kv_rows,
                        m.kv_lora,
                        None,
                    )?;
                    l.enable_fast_cpu();
                    l
                };
                Attn::Mla(Box::new(Mla {
                    q_a,
                    q,
                    kv_a: linear(&format!("{p}.attn_kv_a_mqa"), m.kv_lora + m.rope, hidden)?,
                    kv_a_norm: scaled(vector(mapping, &format!("{p}.attn_kv_a_norm.weight"), m.kv_lora)?, cfg.mla_scales.map(|s| s.1)),
                    kv_b,
                    q_gate: cfg.mla_q_gate,
                }))
            } else if let Some(rw) = rwkv::Rwkv::load(&cfg, mapping, &p, i, &linear)? {
                Attn::Rwkv(Box::new(rw))
            } else if !has_tensor(mapping, &format!("{p}.attn_q.weight"))
                && !has_tensor(mapping, &format!("{p}.attn_qkv.weight"))
                && !has_tensor(mapping, &format!("{p}.attn_moa_in.weight"))
            {
                Attn::None
            } else if has_tensor(mapping, &format!("{p}.attn_qkv.weight")) {
                let name = format!("{p}.attn_qkv.weight");
                let bias = format!("{p}.attn_qkv.bias");
                if cfg.arch == "persimmon" {
                    // Persimmon stores the fused projection head-interleaved ([q_h, k_h, v_h] per
                    // head), so the rows cannot be sliced as three contiguous blocks.
                    persimmon_qkv(mapping, &name, &bias, hidden, heads, kv_heads, dk)?
                } else {
                    Attn::Std {
                        q: part(&name, &bias, 0, qr, hidden)?,
                        k: part(&name, &bias, qr, kr, hidden)?,
                        v: part(&name, &bias, qr + kr, vr, hidden)?,
                    }
                }
            } else {
                let unused = || Linear::from_parts(Tensor { shape: vec![1, 1], data: vec![0.0] }, 1, 1, None);
                if has_tensor(mapping, &format!("{p}.attn_moa_in.weight")) {
                    Attn::Std { q: unused()?, k: unused()?, v: unused()? }
                } else {
                Attn::Std {
                    q: linear(
                        &format!("{p}.attn_q"),
                        q_low_cols.unwrap_or(if output_gate { 2 * qr } else { qr }),
                        hidden,
                    )?,
                    k: if kv_shared { unused()? } else { linear(&format!("{p}.attn_k"), kr, hidden)? },
                    v: if has_tensor(mapping, &format!("{p}.zaya_v_cur.weight")) {
                        linear(&format!("{p}.zaya_v_cur"), vr / 2, hidden)?
                    } else if kv_shared || k_eq_v {
                        unused()?
                    } else if has_tensor(mapping, &format!("{p}.attn_v_exps.weight")) {
                        // MoVA layers compute their values from routed experts
                        Linear::from_parts(Tensor { shape: vec![1, 1], data: vec![0.0] }, 1, 1, None)?
                    } else {
                        linear(&format!("{p}.attn_v"), vr, hidden)?
                    },
                }
                }
            };
            let ffn = if !has_tensor(mapping, &format!("{p}.ffn_up.weight"))
                && !has_tensor(mapping, &format!("{p}.ffn_gate_inp.weight"))
            {
                Ffn::None
            } else if has_tensor(mapping, &format!("{p}.ffn_gate_inp.weight")) && !has_tensor(mapping, &format!("{p}.pre_ffw_norm_2.weight")) {
                let moe = cfg
                    .moe
                    .as_ref()
                    .ok_or("GGUF has expert tensors but no expert metadata")?;
                let expert =
                    |p: &str, suffix: &str, e: usize, eff: usize| -> Result<Expert, String> {
                        // routed experts of a latent MoE work on the latent projection, shared ones on the hidden state
                        let width = if suffix == "exps" { moe.latent.unwrap_or(hidden) } else { hidden };
                        // Qwen3.5 MoE files store gate and up of every expert in one tensor: [gate; up] rows per expert
                        let fused = suffix == "exps" && has_tensor(mapping, &format!("{p}.ffn_gate_up_exps.weight"));
                        let load = |kind: &str, rows: usize, cols: usize| {
                            let bias = format!("{p}.ffn_{kind}_{suffix}.bias");
                            let mut l = if fused && kind != "down" {
                                Linear::load_rows(
                                    mapping,
                                    &format!("{p}.ffn_gate_up_exps.weight"),
                                    None,
                                    e * 2 * rows + if kind == "up" { rows } else { 0 },
                                    rows,
                                    cols,
                                )?
                            } else {
                                Linear::load_rows(
                                    mapping,
                                    &format!("{p}.ffn_{kind}_{suffix}.weight"),
                                    Some(&bias),
                                    e * rows,
                                    rows,
                                    cols,
                                )?
                            };
                            l.enable_fast_cpu();
                            Ok::<_, String>(l)
                        };
                        let gated = fused || has_tensor(mapping, &format!("{p}.ffn_gate_{suffix}.weight"));
                        Ok(Expert {
                            gate: if gated {
                                Some(load("gate", eff, width)?)
                            } else {
                                None
                            },
                            up: load("up", eff, width)?,
                            down: load("down", width, eff)?,
                        })
                    };
                // ZAYA: the last router class (skip) has no expert
                let loaded = if cfg.zaya.is_some() { moe.experts - moe.zero_experts } else { moe.experts };
                let experts = (0..loaded)
                    .map(|e| {
                        // expert parallelism loads only the experts of this rank
                        if let Some(ctx) = &par {
                            if ctx.cfg.expert_parallel
                                && ctx.tp_size() > 1
                                && !crate::parallel::ParCtx::expert_range(moe.experts, ctx.tp_size(), ctx.tp_rank).contains(&e)
                            {
                                return Ok(par_shard::placeholder_expert());
                            }
                        }
                        expert(&p, "exps", e, moe.expert_ff)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let shared = if has_tensor(mapping, &format!("{p}.ffn_up_shexp.weight")) {
                    let gate_name = format!("{p}.ffn_gate_inp_shexp.weight");
                    let gate = if has_tensor(mapping, &gate_name) {
                        {
                            let t = Tensor::load(mapping, &gate_name)?;
                            if t.data.len() != hidden {
                                return Err(format!("invalid shared expert gate {gate_name}"));
                            }
                            Some(t.data)
                        }
                    } else {
                        None
                    };
                    Some((expert(&p, "shexp", 0, moe.shared_ff)?, gate))
                } else {
                    None
                };
                let bias_name = format!("{p}.exp_probs_b.bias");
                let cache = expert_cache.as_ref().and_then(|c| {
                    let parts: Vec<Vec<fllm_gguf_probe::TensorBytes>> = experts
                        .iter()
                        .map(|e| [e.gate.as_ref(), Some(&e.up), Some(&e.down)].into_iter().flatten().filter_map(|l| l.packed_storage().map(|(_, b)| b.clone())).collect())
                        .collect();
                    c.register_layer(i, moe.used, &parts)
                });
                let tid2eid = if has_tensor(mapping, &format!("{p}.ffn_tid2eid.weight")) {
                    let table = Tensor::load(mapping, &format!("{p}.ffn_tid2eid.weight"))?.data;
                    if table.len() % moe.used != 0 || table.iter().any(|v| *v < 0.0 || *v as usize >= moe.experts) {
                        return Err(format!("invalid hash routing table in {p}"));
                    }
                    Some(table.iter().map(|v| *v as u32).collect())
                } else {
                    None
                };
                Ffn::Moe(Box::new(Moe {
                    tid2eid,
                    cache,
                    bias: if has_tensor(mapping, &bias_name) {
                        Some(vector(mapping, &bias_name, moe.experts)?)
                    } else {
                        None
                    },
                    router: match cfg.zaya.as_ref() {
                        Some(z) => linear(&format!("{p}.ffn_gate_inp"), moe.experts, z.router)?,
                        None => linear(&format!("{p}.ffn_gate_inp"), moe.experts, hidden)?,
                    },
                    experts,
                    shared,
                    latent: match moe.latent {
                        Some(n) => Some((
                            linear(&format!("{p}.ffn_latent_down"), n, hidden)?,
                            linear(&format!("{p}.ffn_latent_up"), hidden, n)?,
                        )),
                        None => None,
                    },
                    latent_norm: match moe.latent {
                        Some(n) if has_tensor(mapping, &format!("{p}.ffn_latent_norm.weight")) => Some(vector(mapping, &format!("{p}.ffn_latent_norm.weight"), n)?),
                        _ => None,
                    },
                    post_expert_norm: if has_tensor(mapping, &format!("{p}.ffn_post_exp_norm.weight")) {
                        Some(vector(mapping, &format!("{p}.ffn_post_exp_norm.weight"), moe.experts * hidden)?)
                    } else {
                        None
                    },
                    shared_norm: if has_tensor(mapping, &format!("{p}.ffn_shexp_norm.weight")) {
                        Some(vector(mapping, &format!("{p}.ffn_shexp_norm.weight"), hidden)?)
                    } else {
                        None
                    },
                }))
            } else if has_tensor(mapping, &format!("{p}.ffn_gate.weight")) {
                Ffn::Gated {
                    gate: linear(&format!("{p}.ffn_gate"), ff_i, hidden)?,
                    up: linear(&format!("{p}.ffn_up"), ff_i, hidden)?,
                    down: linear(&format!("{p}.ffn_down"), hidden, ff_i)?,
                }
            } else if tensor_rows(mapping, &format!("{p}.ffn_up.weight")) == Some(2 * ff_i) {
                // fused [gate; up]
                let name = format!("{p}.ffn_up.weight");
                let bias = format!("{p}.ffn_up.bias");
                Ffn::Gated {
                    gate: part(&name, &bias, 0, ff_i, hidden)?,
                    up: part(&name, &bias, ff_i, ff_i, hidden)?,
                    down: linear(&format!("{p}.ffn_down"), hidden, ff_i)?,
                }
            } else {
                Ffn::Plain {
                    up: linear(&format!("{p}.ffn_up"), ff_i, hidden)?,
                    down: linear(&format!("{p}.ffn_down"), hidden, ff_i)?,
                }
            };
            let qk = |name: &str, width| -> Result<Option<Vec<f32>>, String> {
                let full = format!("{p}.{name}.weight");
                if has_tensor(mapping, &full) {
                    Ok(Some(vector(mapping, &full, width)?))
                } else {
                    Ok(None)
                }
            };
            // Persimmon's query / key normalisation is a LayerNorm (a bias rides along), unlike the
            // RMSNorm used by every other model that carries a query / key norm.
            let qk_bias = |name: &str, width| -> Result<Option<Vec<f32>>, String> {
                let full = format!("{p}.{name}.bias");
                if has_tensor(mapping, &full) {
                    Ok(Some(vector(mapping, &full, width)?))
                } else {
                    Ok(None)
                }
            };
            let (q_width, k_width) = match cfg.qk_norm {
                QkNorm::Full => (heads * dk, kv_heads * dk),
                _ => (dk, dk),
            };
            let sinks_name = format!("{p}.attn_sinks.weight");
            let sinks = if has_tensor(mapping, &sinks_name) {
                Some(vector(mapping, &sinks_name, heads)?)
            } else {
                None
            };
            let diff = if has_tensor(mapping, &format!("{p}.attn_lambda_q1.weight")) {
                let dot = |a: &str, b: &str| -> Result<f32, String> {
                    let (a, b) = (vector(mapping, &format!("{p}.{a}.weight"), dk)?, vector(mapping, &format!("{p}.{b}.weight"), dk)?);
                    Ok(a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>())
                };
                let lambda_init = 0.8 - 0.6 * (-0.3 * i as f32).exp();
                let lambda = dot("attn_lambda_q1", "attn_lambda_k1")?.exp() - dot("attn_lambda_q2", "attn_lambda_k2")?.exp() + lambda_init;
                Some((lambda, 1.0 - lambda_init))
            } else {
                None
            };
            let q_low = if let Some(q_size) = q_low_cols {
                Some(Box::new(QLow { norm: vector(mapping, &format!("{p}.attn_q_inter_norm.weight"), q_size)?, wq: linear(&format!("{p}.attn_q_low"), heads * dk, q_size)? }))
            } else {
                None
            };
            let moa = if has_tensor(mapping, &format!("{p}.attn_moa_in.weight")) {
                let get = |key: &str| meta.get(&format!("{}.attention.{key}", cfg.arch)).and_then(Value::as_u64).map(|n| n as usize);
                let (experts, top_k) = (get("expert_count").ok_or("missing attention.expert_count")?, get("expert_used_count").ok_or("missing attention.expert_used_count")?);
                let attn_hidden = kv_heads * dk;
                let rows = |name: &str, first: usize, rows: usize, cols: usize| -> Result<Linear, String> {
                    let mut l = Linear::load_rows(mapping, &format!("{p}.{name}.weight"), None, first, rows, cols)?;
                    l.enable_fast_cpu();
                    Ok(l)
                };
                Some(Box::new(Moa {
                    router: linear(&format!("{p}.attn_moa_router"), experts, hidden)?,
                    k: rows("attn_kv", 0, attn_hidden, hidden)?,
                    v: rows("attn_kv", attn_hidden, attn_hidden, hidden)?,
                    q: (0..experts).map(|e| rows("attn_moa_in", e * attn_hidden, attn_hidden, hidden)).collect::<Result<_, _>>()?,
                    out: (0..experts).map(|e| rows("attn_moa_out", e * hidden, hidden, attn_hidden)).collect::<Result<_, _>>()?,
                    bias: vector(mapping, &format!("{p}.attn_moa_bias.weight"), hidden)?,
                    top_k,
                }))
            } else {
                None
            };
            let ffn_bias = if has_tensor(mapping, &format!("{p}.ffn_moe_bias.weight")) { Some(vector(mapping, &format!("{p}.ffn_moe_bias.weight"), hidden)?) } else { None };
            let zaya = if let Some(zc) = cfg.zaya.as_ref() {
                let moe_experts = cfg.moe.as_ref().map_or(0, |m| m.experts);
                let (cdw, cg) = ((heads + kv_heads) * dk, (heads + kv_heads) * dk);
                let four = |name: &str| -> Result<[Vec<f32>; 4], String> {
                    Ok([
                        vector(mapping, &format!("{p}.zaya_res_{name}_hs.weight"), hidden)?,
                        vector(mapping, &format!("{p}.zaya_res_{name}_hb.weight"), hidden)?,
                        vector(mapping, &format!("{p}.zaya_res_{name}_rs.weight"), hidden)?,
                        vector(mapping, &format!("{p}.zaya_res_{name}_rb.weight"), hidden)?,
                    ])
                };
                Some(Box::new(ZayaLayer {
                    v_delayed: linear(&format!("{p}.zaya_v_del"), vr / 2, hidden)?,
                    conv_dw: vector(mapping, &format!("{p}.zaya_conv_dw.weight"), cdw * zc.k0)?,
                    conv_dw_bias: vector(mapping, &format!("{p}.zaya_conv_dw.bias"), cdw)?,
                    conv_g: vector(mapping, &format!("{p}.zaya_conv_g.weight"), cg * dk * zc.k1)?,
                    conv_g_bias: vector(mapping, &format!("{p}.zaya_conv_g.bias"), cg)?,
                    temp: vector(mapping, &format!("{p}.zaya_temp.weight"), kv_heads)?,
                    res_attn: four("attn")?,
                    res_mlp: four("mlp")?,
                    router_down: linear(&format!("{p}.zaya_router_down"), zc.router, hidden)?,
                    router_scale: if i > 0 { Some(vector(mapping, &format!("{p}.zaya_router_scale.weight"), zc.router)?) } else { None },
                    router_norm: vector(mapping, &format!("{p}.zaya_router_norm.weight"), zc.router)?,
                    fc1: linear(&format!("{p}.zaya_router_fc1"), zc.router, zc.router)?,
                    fc2: linear(&format!("{p}.zaya_router_fc2"), zc.router, zc.router)?,
                    balancing: vector(mapping, &format!("{p}.exp_probs_b.bias"), moe_experts)?,
                }))
            } else {
                None
            };
            let doge = if let Some(dc) = cfg.doge.as_ref() {
                let moe = dc.experts > 0;
                let keys = (dc.experts as f64).sqrt().floor() as usize;
                Some(Box::new(DogeLayer {
                    a: vector(mapping, &format!("{p}.doge_a.weight"), kv_heads)?,
                    dt: vector(mapping, &format!("{p}.doge_dt.weight"), kv_heads * kv_heads * dv)?,
                    input_res: vector(mapping, &format!("{p}.doge_input_residual.weight"), hidden)?,
                    post_res: vector(mapping, &format!("{p}.doge_post_residual.weight"), hidden)?,
                    router: if moe { vector(mapping, &format!("{p}.doge_router.weight"), 2 * keys * hidden)? } else { Vec::new() },
                    down: if moe { vector(mapping, &format!("{p}.doge_down_embed.weight"), dc.experts * hidden)? } else { Vec::new() },
                    up: if moe { vector(mapping, &format!("{p}.doge_up_embed.weight"), dc.experts * hidden)? } else { Vec::new() },
                    keys,
                }))
            } else {
                None
            };
            let out = match (&attn, &cfg.delta, &cfg.mamba) {
                (Attn::Std { .. }, _, _) if moa.is_some() => Linear::from_parts(Tensor { shape: vec![1, 1], data: vec![0.0] }, 1, 1, None)?,
                (Attn::Rglru(_), _, _) => linear(&format!("{p}.rglru_out"), hidden, cfg.rglru.as_ref().map_or(hidden, |r| r.width))?,
                (Attn::ShortConv(_), _, _) => {
                    linear(&format!("{p}.shortconv_out"), hidden, hidden)?
                }
                (Attn::None, _, _) => Linear::from_parts(
                    Tensor {
                        shape: vec![1, 1],
                        data: vec![0.0],
                    },
                    1,
                    1,
                    None,
                )?,
                (Attn::Linear(_), Some(d), _) => {
                    linear(&format!("{p}.ssm_out"), hidden, d.v_heads * d.v_dim)?
                }
                (Attn::Mamba(_), _, Some(m)) => linear(&format!("{p}.ssm_out"), hidden, m.inner)?,
                (Attn::Rwkv(_), _, _) => linear(&format!("{p}.time_mix_output"), hidden, hidden)?,
                (Attn::Kda(_), _, _) => {
                    let k = cfg.hybrid.kda.as_ref().ok_or("missing KDA configuration")?;
                    linear(&format!("{p}.attn_output"), hidden, k.heads * k.head_dim)?
                }
                (Attn::Mamba1(_), _, _) => {
                    let inner = cfg.mamba1.as_ref().map_or(0, |m| m.inner);
                    linear(&format!("{p}.ssm_out"), hidden, inner)?
                }
                _ => linear(&format!("{p}.attn_output"), hidden, if diff.is_some() { heads * dv / 2 } else { heads * dv })?,
            };
            let gate_rows = tensor_rows(mapping, &format!("{p}.attn_gate.weight"));
            let gate_per_head = !cfg.gate_per_element && gate_rows == Some(heads) && heads != heads * dv;
            let attn_gate = if let (true, Attn::Mla(_), Some(rank)) = (cfg.mla_q_gate, &attn, cfg.mla.as_ref().and_then(|m| m.q_lora)) {
                let mc = cfg.mla.as_ref().ok_or("MLA configuration")?;
                let mut l = Linear::load_rows(mapping, &format!("{p}.attn_q_b.weight"), None, heads * (mc.nope + mc.rope), heads * mc.value, 2 * rank)?;
                l.replace_weights(model.adapted_projection(&format!("{p}.attn_q_b.weight")))?;
                l.enable_fast_cpu();
                Some(l)
            } else if gate_rows.is_some() && matches!(attn, Attn::Std { .. } | Attn::Mla(_)) {
                Some(linear(&format!("{p}.attn_gate"), if gate_per_head { heads } else { heads * dv }, hidden)?)
            } else {
                None
            };
            let value_moe = if has_tensor(mapping, &format!("{p}.attn_v_exps.weight")) {
                let ve = cfg
                    .value_experts
                    .ok_or("GGUF has value-expert tensors but no attention.value_expert_count")?;
                let bias_name = format!("{p}.attn_v_gate.bias");
                let mut experts = Vec::with_capacity(ve.count);
                for e in 0..ve.count {
                    let mut l = Linear::load_rows(
                        mapping,
                        &format!("{p}.attn_v_exps.weight"),
                        None,
                        e * vr,
                        vr,
                        hidden,
                    )?;
                    l.enable_fast_cpu();
                    experts.push(l);
                }
                Some(ValueMoe {
                    router: Linear::load_rows(
                        mapping,
                        &format!("{p}.attn_v_gate.weight"),
                        None,
                        0,
                        ve.count,
                        hidden,
                    )?,
                    bias: if has_tensor(mapping, &bias_name) {
                        Some(vector(mapping, &bias_name, ve.count)?)
                    } else {
                        None
                    },
                    experts,
                    used: ve.used,
                })
            } else {
                None
            };
            let xielu_name = format!("{p}.ffn_xielu.weight");
            let xielu = if has_tensor(mapping, &xielu_name) {
                let data = Tensor::load(mapping, &xielu_name)?.data;
                Some(
                    <[f32; 4]>::try_from(data.as_slice())
                        .map_err(|_| "invalid xIELU parameters")?,
                )
            } else {
                None
            };
            // gpt-oss names the norm in front of the feed-forward `post_attention_norm` (HF: post_attention_layernorm) and
            // has no `ffn_norm`; Gemma-style models have both, and there it normalises the attention output instead.
            let mut ffn_norm = load_norm(mapping, &format!("{p}.ffn_norm"), hidden)?;
            let mut post_attn_norm = load_norm(mapping, &format!("{p}.post_attention_norm"), hidden)?;
            let post_ffn_norm = load_norm(mapping, &format!("{p}.post_ffw_norm"), hidden)?;
            let attn_res_gate = if has_tensor(mapping, &format!("{p}.attn_res_gate.weight")) {
                Some(vector(mapping, &format!("{p}.attn_res_gate.weight"), hidden)?)
            } else {
                None
            };
            let ffn_res_gate = if has_tensor(mapping, &format!("{p}.ffn_res_gate.weight")) {
                Some(vector(mapping, &format!("{p}.ffn_res_gate.weight"), hidden)?)
            } else {
                None
            };
            if ffn_norm.is_none() && post_ffn_norm.is_none() && post_attn_norm.is_some() {
                ffn_norm = post_attn_norm.take();
            }
            let gemma_layer = gemma::load_layer(model, &cfg, &p)?;
            let indexer = match (&cfg.indexer, &cfg.mla) {
                (Some(ic), Some(mc)) if mtp_prefix.is_none() && has_tensor(mapping, &format!("{p}.indexer.attn_k.weight")) => {
                    let q_low = mc.q_lora.ok_or("a sparse-attention indexer needs a low-rank query")?;
                    Some(Box::new(Indexer {
                        q_b: linear(&format!("{p}.indexer.attn_q_b"), ic.heads * ic.dim, q_low)?,
                        k: linear(&format!("{p}.indexer.attn_k"), ic.dim, hidden)?,
                        k_norm: vector(mapping, &format!("{p}.indexer.k_norm.weight"), ic.dim)?,
                        k_norm_bias: if has_tensor(mapping, &format!("{p}.indexer.k_norm.bias")) {
                            vector(mapping, &format!("{p}.indexer.k_norm.bias"), ic.dim)?
                        } else {
                            vec![0.0; ic.dim]
                        },
                        proj: linear(&format!("{p}.indexer.proj"), ic.heads, hidden)?,
                        pool: if ic.kpool > 1 {
                            Some((linear(&format!("{p}.indexer.pool_gate"), ic.dim, hidden)?, vector(mapping, &format!("{p}.indexer.pool_ape.weight"), ic.kpool * ic.dim)?))
                        } else {
                            None
                        },
                    }))
                }
                _ => None,
            };
            // a layer of a model with an indexer that has none of its own reuses the selection of the layer before
            let dsa_shared = indexer.is_none() && cfg.indexer.is_some() && mtp_prefix.is_none() && saw_indexer && matches!(attn, Attn::Mla(_));
            saw_indexer |= indexer.is_some();
            let shortcut = if has_tensor(mapping, &format!("{p}.shortcut_gate_inp.weight")) {
                let moe = cfg.moe.as_ref().ok_or("GGUF has shortcut experts but no expert metadata")?;
                let routed = moe.experts - moe.zero_experts;
                let load = |kind: &str, e: usize, rows: usize, cols: usize| -> Result<Linear, String> {
                    let mut l = Linear::load_rows(mapping, &format!("{p}.shortcut_{kind}_exps.weight"), None, e * rows, rows, cols)?;
                    l.enable_fast_cpu();
                    Ok(l)
                };
                let experts = (0..routed)
                    .map(|e| Ok(Expert { gate: Some(load("gate", e, moe.expert_ff, hidden)?), up: load("up", e, moe.expert_ff, hidden)?, down: load("down", e, hidden, moe.expert_ff)? }))
                    .collect::<Result<Vec<_>, String>>()?;
                Some(Box::new(Moe {
                    router: linear(&format!("{p}.shortcut_gate_inp"), moe.experts, hidden)?,
                    bias: Some(vector(mapping, &format!("{p}.shortcut_exp_probs_b.bias"), moe.experts)?),
                    experts,
                    cache: None,
                    shared: None,
                    latent: None,
                    latent_norm: None,
                    tid2eid: None,
                    post_expert_norm: None,
                    shared_norm: None,
                }))
            } else {
                None
            };
            let takes_shortcut = cfg.arch == "longcat-flash" && i % 2 == 1;
            let mut layer = Layer {
                indexer,
                shortcut,
                takes_shortcut,
                res: if cfg.attn_res.is_some() && has_tensor(mapping, &format!("{p}.attn_res_norm.weight")) {
                    let score = |what: &str| -> Result<Vec<f32>, String> {
                        let norm = vector(mapping, &format!("{p}.{what}_res_norm.weight"), hidden)?;
                        let proj = vector(mapping, &format!("{p}.{what}_res_proj.weight"), hidden)?;
                        Ok(norm.iter().zip(&proj).map(|(n, w)| n * w).collect())
                    };
                    Some(Box::new(LayerRes { attn: score("attn")?, ffn: score("ffn")? }))
                } else {
                    None
                },
                dsa_shared,
                diff,
                doge,
                attn_norm_gate: if cfg.gated_norm_rank > 0 && has_tensor(mapping, &format!("{p}.attn_norm_gate_fc1.weight")) {
                    Some(Box::new((linear(&format!("{p}.attn_norm_gate_fc1"), cfg.gated_norm_rank, hidden)?, linear(&format!("{p}.attn_norm_gate_fc2"), hidden, cfg.gated_norm_rank)?)))
                } else {
                    None
                },
                ffn_norm_gate: if cfg.gated_norm_rank > 0 && has_tensor(mapping, &format!("{p}.ffn_norm_gate_fc1.weight")) {
                    Some(Box::new((linear(&format!("{p}.ffn_norm_gate_fc1"), cfg.gated_norm_rank, hidden)?, linear(&format!("{p}.ffn_norm_gate_fc2"), hidden, cfg.gated_norm_rank)?)))
                } else {
                    None
                },
                zaya,
                moa,
                q_low,
                ffn_bias,
                parallel: hybrid::ParallelMixer::load(&cfg, mapping, &p, i, &linear)?,
                zamba: zamba::ZambaCall::load(&cfg, mapping, i, &linear)?,
                attn,
                chunk: cfg.layer_chunk(i),
                output_gate,
                attn_gate,
                gate_per_head,
                value_moe,
                xielu,
                sinks,
                attn_sub_norm: if has_tensor(mapping, &format!("{p}.attn_sub_norm.weight")) {
                    Some(vector(mapping, &format!("{p}.attn_sub_norm.weight"), cfg.layer_heads(i) * cfg.layer_value_dim(i))?)
                } else {
                    None
                },
                ffn_sub_norm: if has_tensor(mapping, &format!("{p}.ffn_sub_norm.weight")) {
                    Some(vector(mapping, &format!("{p}.ffn_sub_norm.weight"), cfg.layer_ff(i))?)
                } else {
                    None
                },
                out,
                ffn,
                attn_norm: load_norm(mapping, &format!("{p}.attn_norm"), hidden)?,
                ffn_norm,
                post_attn_norm,
                post_ffn_norm,
                attn_res_gate,
                ffn_res_gate,
                q_norm: qk("attn_q_norm", q_width)?,
                k_norm: qk("attn_k_norm", k_width)?,
                q_norm_bias: qk_bias("attn_q_norm", q_width)?,
                k_norm_bias: qk_bias("attn_k_norm", k_width)?,
                window: cfg.layer_window(i),
                rope_table: model.rope_index(i),
                kv_shared,
                k_eq_v,
                gemma: gemma_layer,
            };
            if cfg.minimax3.is_some() {
                minimax3::patch_layer(model, &cfg, i, &mut layer)?;
            }
            if let Some(ctx) = &par {
                par_shard::shard_layer(ctx, &mut layer, i, &cfg)?;
            }
            layers.push(layer);
        }
        let head_name = if has_tensor(mapping, "output.weight") {
            "output"
        } else {
            "token_embd"
        };
        let head_name = mtp_prefix
            .map(|p| format!("{p}.shared_head_head"))
            .filter(|p| has_tensor(mapping, &format!("{p}.weight")))
            .unwrap_or_else(|| head_name.to_owned());
        let final_norm_name = mtp_prefix
            .map(|p| format!("{p}.shared_head_norm"))
            .filter(|p| has_tensor(mapping, &format!("{p}.weight")))
            .unwrap_or_else(|| "output_norm".into());
        let embedding_name = mtp_prefix
            .map(|p| format!("{p}.embed_tokens.weight"))
            .filter(|p| has_tensor(mapping, p))
            .unwrap_or_else(|| "token_embd.weight".into());
        let mut embedding = Embedding::load_named(model, &embedding_name)?;
        if let Some(p) = &prism {
            embedding.inverse = p.inverse(&embedding_name, hidden)?;
        }
        if let Some(ctx) = &par {
            par_shard::shard_embedding(ctx, &mut embedding)?;
        }
        let load_head = || -> Result<Linear, String> {
            if cfg.inkling2.as_ref().is_some_and(|i2| i2.vocab_padded > cfg.vocab) {
                let mut l = Linear::load_rows(mapping, &format!("{head_name}.weight"), None, 0, cfg.vocab, hidden)?;
                l.enable_fast_cpu();
                Ok(l)
            } else {
                linear(&head_name, cfg.vocab, hidden)
            }
        };
        let head = match &par {
            // the output head lives on the last pipeline stage, cut by vocabulary rows over the tensor-parallel group
            Some(ctx) if !ctx.is_last_stage() => par_shard::dummy_linear(),
            Some(ctx) => par_shard::shard_head(ctx, load_head()?, cfg.vocab)?,
            None => load_head()?,
        };
        let cfg = match &par {
            Some(ctx) => par_shard::localize_cfg(ctx, &cfg)?,
            None => cfg,
        };
        let cfg_rope_half = cfg.rope.dims / 2;
        let mrope = match crate::vision::mrope::MropeLayout::from_metadata(meta)? {
            Some(layout) if cfg_rope_half > 0 => {
                layout.check(cfg.rope.dims)?;
                Some(MropeState { axes: layout.axes(cfg_rope_half), axis_tables: std::sync::OnceLock::new() })
            }
            _ => None,
        };
        let mtp = mtp_prefix
            .map(|p| -> Result<MtpProjection, String> {
                Ok(MtpProjection {
                    embedding_norm: vector(mapping, &format!("{p}.enorm.weight"), hidden)?,
                    hidden_norm: vector(mapping, &format!("{p}.hnorm.weight"), hidden)?,
                    projection: linear(&format!("{p}.eh_proj"), hidden, 2 * hidden)?,
                })
            })
            .transpose()?;
        let v4 = if cfg.v4.is_some() { Some(Box::new(deepseek4::V4Model::load(model, &cfg)?)) } else { None };
        let hc = if cfg.hc.is_some() { Some(Box::new(hc::HcModel::load(mapping, &cfg)?)) } else { None };
        let inkling = if cfg.inkling.is_some() { Some(Box::new(inkling::InklingModel::load(model, &cfg)?)) } else { None };
        let inkling2 = if cfg.inkling2.is_some() { Some(Box::new(inkling2::Ink2Model::load(model, &cfg)?)) } else { None };
        let minimax3 = if cfg.minimax3.is_some() { Some(Box::new(minimax3::Minimax3Model::load(model, &cfg)?)) } else { None };
        let qwen4 = if cfg.qwen4.is_some() { Some(Box::new(qwen4::Qwen4Model::load(model, &cfg)?)) } else { None };
        let output_res = if cfg.attn_res.is_some() && has_tensor(mapping, "output_res_norm.weight") {
            let norm = vector(mapping, "output_res_norm.weight", hidden)?;
            let proj = vector(mapping, "output_res_proj.weight", hidden)?;
            Some(norm.iter().zip(&proj).map(|(n, w)| n * w).collect())
        } else {
            None
        };
        let ngram = match cfg.longcat_ngram.as_ref() {
            Some(nc) => {
                let tables_n = nc.split * (nc.neighbor - 1);
                let dim = hidden / tables_n.max(1);
                let base = nc.ratio * model.vocab_size();
                let (mut tables, mut projs, mut rows, mut mods) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for index in 0..tables_n {
                    let m = (base + index * 2 + 1) as i64;
                    tables.push(Embedding::load_with_cols(model, &format!("ngram_embd.{index}.weight"), dim)?);
                    projs.push(Linear::load(mapping, &format!("ngram_proj.{index}"), hidden, dim)?);
                    let order = index / nc.split + 2;
                    let mut power = 1i64;
                    mods.push((1..order).map(|_| { power = (power * model.vocab_size() as i64) % m; power }).collect());
                    rows.push(m);
                }
                Some(Box::new(NgramEmb { tables, projs, rows, mods }))
            }
            None => None,
        };
        let mut decoder = Self {
            ngram,
            ngram_store: std::sync::Mutex::new(NgramStore::default()),
            mtp,
            q4_mtp: None,
            expert_cache,
            gpu_experts: std::sync::Mutex::new(None),
            gpu_expert_model: String::new(),
            gpu_expert_saved: std::sync::Mutex::new(None),
            gpu_policy_pos: std::sync::Mutex::new(Vec::new()),
            gpu_stage: std::sync::Arc::new(StageShared::new()),
            gpu_stager: std::sync::Mutex::new(None),
            gpu_staged_bytes: std::sync::atomic::AtomicU64::new(0),
            gpu_last_layer: std::sync::Mutex::new(None),
            gpu_round_started: std::sync::Mutex::new(None),
            profile: std::env::var_os("FLLM_RUST_PROFILE").is_some(),
            embedding,
            layers,
            head,
            final_norm: match load_norm(mapping, &final_norm_name, hidden)? {
                Some(norm) => norm,
                // Qwen3.8-Flash-Next has no output norm (its last hyper-connection mixer is one); llama.cpp files omit the tensor
                None if cfg.qwen4.is_some() => Norm { weight: vec![1.0; hidden], bias: None },
                None => return Err("missing output_norm.weight".into()),
            },
            ple: gemma::load_global(model, &cfg)?,
            altup: gemma::load_altup(model, &cfg)?,
            rope: model.rope_shared(),
            groups,
            stride: model.table_stride(),
            block_size: model.block_size(),
            pool_blocks: model.pool_blocks(),
            kv_kind: model.kv_kind(),
            mla_latent: model.mla_latent(),
            kvl: {
                // a pipeline stage lays out the cache of its own layers only
                let mut kvl = match &par {
                    Some(ctx) => model.kv_pool_layout_for(&par_shard::stage_local_kv(ctx, &cfg)?),
                    None => model.kv_pool_layout_for(&cfg),
                };
                if mtp_prefix.is_some() {
                    // the MTP block owns one layer of cache
                    kvl.key_offsets.truncate(1);
                    kvl.value_offsets.truncate(1);
                    kvl.key_words.truncate(1);
                    kvl.value_words.truncate(1);
                    kvl.key_total = kvl.key_words[0];
                    kvl.value_total = kvl.value_words[0];
                }
                kvl
            },
            pool: crate::cpu_threads::pinned_pool(model.threads().max(1) as usize, &crate::cpu_placement::current().map_or_else(Vec::new, |p| p.cores))?,
            prefill_pool: if model.prefill_threads() > model.threads() {
                crate::cpu_threads::pinned_pool(model.prefill_threads() as usize, &crate::cpu_placement::current().map_or_else(Vec::new, |p| if p.cores.len() >= model.prefill_threads() as usize { p.cores.clone() } else { Vec::new() })).ok()
            } else {
                None
            },
            zaya_input: if cfg.zaya.is_some() {
                Some((vector(mapping, "zaya_input_scale.weight", hidden)?, vector(mapping, "zaya_input_bias.weight", hidden)?))
            } else {
                None
            },
            position_table: if has_tensor(mapping, "position_embd.weight") {
                Some(Tensor::load(mapping, "position_embd.weight")?.data)
            } else {
                None
            },
            embd_norm: load_norm(mapping, "token_embd_norm", hidden)?,
            states: std::sync::Mutex::new(StateStore::default()),
            step_ckpts: Default::default(),
            device_states: std::sync::Mutex::new(DeviceStates::default()),
            state_capacity,
            cfg,
            backend: None,
            backend_stream: None,
            backend_stream2: None,
            backend_weights: None,
            expert_pool: std::sync::Mutex::new(None),
            backend_kv: None,
            kv_resident_request: kv_req,
            kv_resident_complete_fits: kv_fits,
            kv_resident: std::sync::Mutex::new(None),
            backend_scratch: None,
            graphs: std::sync::Mutex::new(std::collections::HashMap::new()),
            graph_ok: std::sync::OnceLock::new(),
            graph_failed: std::sync::atomic::AtomicBool::new(false),
            ahead: std::sync::Mutex::new(AheadState::default()),
            ahead_embed: std::sync::OnceLock::new(),
            act_source_bf16: mapping.index().tensors.iter().any(|t| matches!(t.name.as_str(), "token_embd.weight" | "output.weight") && t.type_id == 30),
            par,
            embed_stash: Default::default(),
            tree_mask: None,
            tree_prefix_len: 0,
            tree_num_nodes: 0,
            mrope,
            row_positions3: std::sync::Mutex::new(None),
            row_deepstack: std::sync::Mutex::new(None),
            row_visible_lengths: std::sync::Mutex::new(None),
            v4,
            inkling,
            inkling2,
            output_res,
            minimax3,
            qwen4,
            hc,
            row_ids: std::sync::Mutex::new(Vec::new()),
            dsa: DsaStore::default(),
            dsa_dense: std::env::var("FLLM_DSA").is_ok_and(|v| v.eq_ignore_ascii_case("dense")),
            dsa_exact_on_device: std::env::var("FLLM_DSA").is_ok_and(|v| v.eq_ignore_ascii_case("exact") || v.eq_ignore_ascii_case("host")),
            dsa_device: false,
            m3_device: false,
            m3_run: false,
            ink_device: false,
            ink2_device: false,
            latent_device: false,
            xielu_device: false,
            diff_device: false,
            axk2_device: false,
            doge_device: false,
            zaya_device: false,
            moa_device: false,
            attn_res_device: false,
            hc_device: false,
            v4_device: false,
            q4_device: false,
            layer_tap: std::sync::Mutex::new(None),
        };
        // --kv-resident is a typed option now (set_kv_resident before
        // attach); no environment bridge remains.
        decoder.set_device(device)?;
        decoder.gpu_expert_model = decoder.gpu_expert_identity(mapping);
        decoder.plan_expert_cache(mapping);
        Ok(decoder)
    }

    /// The expert cache of a MoE model (statistics, plan); `None` for other models or with `--expert-cache-mb off`.
    pub fn expert_cache(&self) -> Option<&crate::expert_cache::ExpertCache> {
        self.expert_cache.as_ref()
    }

    /// The hot-expert policy of the model (docs/moe-streaming.md); `None` without routed layers on a device.
    pub fn gpu_experts(&self) -> Option<std::sync::Arc<crate::gpu_expert_cache::Shared>> {
        self.gpu_experts.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }


    /// Identity of this model file for the saved profile: the architecture and a fingerprint of its
    /// tensor index (names, shapes and file length). Two files of the same model share a profile; a
    /// different quantization does not (its expert sizes differ, and the ranking is by expert number).
    fn gpu_expert_identity(&self, mapping: &MappedGguf) -> String {
        let index = mapping.index();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            hash ^= v.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(index.file_len);
        mix(index.tensors.len() as u64);
        for t in &index.tensors {
            mix(t.name.len() as u64);
            for b in t.name.bytes() {
                mix(u64::from(b));
            }
            mix(t.type_id as u64);
            for &d in &t.dimensions {
                mix(d);
            }
            mix(t.payload_len);
        }
        format!("{}:{:016x}", self.cfg.arch, hash)
    }

    /// Write the saved profile (at most once a minute while running, and on drop): the resident set
    /// first, then the counted routing, as the small JSON of `gpu_expert_cache`.
    pub fn save_gpu_expert_profile(&self) {
        let Some(shared) = self.gpu_experts() else { return };
        if shared.model_path.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        {
            let mut last = self.gpu_expert_saved.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_some_and(|t| now.duration_since(t) < std::time::Duration::from_secs(60)) {
                return;
            }
            *last = Some(now);
        }
        let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
        let path = crate::gpu_expert_cache::profile_file_default(&shared.model_path);
        let _ = crate::gpu_expert_cache::save_profile(&path, &shared.model_path, &policy, &shared.layer_of_pos);
    }

    /// The resident experts of one layer from the shared hot-expert policy, building the policy when
    /// the first eligible layer is uploaded: the slot budget the planner computed, the expert sizes of
    /// the loaded layers (the packed bytes of the three projections), the start set from the saved
    /// profile of this model file when there is one (written at the end of a run), otherwise an even
    /// fill that then learns. With adaptation off (`FLLM_GPU_EXPERT_CACHE_NO_ADAPT=1`) the set is
    /// fixed from the start: the deterministic choice of docs/moe-streaming.md section 7.
    fn gpu_expert_layer_slots(&self, layer: usize, moe: &Moe) -> Vec<usize> {
        debug_assert_eq!(moe.experts.len(), moe.experts.len(), "policy layer {layer}");
        if self.gpu_experts().is_none() {
            use crate::gpu_expert_cache::{ExpertKey, Policy, Shared};
            let all_layers: Vec<usize> = self
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| match &l.ffn {
                    Ffn::Moe(m) if self.moe_slots_ok(m, i) => Some(i),
                    _ => None,
                })
                .collect();
            // The planner's number is the slot count (one place decides; the decoder uses it as it
            // stands, so plan and pool agree). An explicit percent or byte size was already resolved
            // and checked against the free memory by the planner.
            let total_slots = gpu_expert_slots(self.layers.len()).unwrap_or(0);
            // Device bytes and kind profiles per expert: the sizes are the pool slot sizes
            // (the host conversion's bytes through `device_weight_bytes`, exactly what
            // `install_pool_slots` allocates), and the profiles are the device types the
            // host conversion produces.
            let backend_device_bytes = |dec: &RustDecoder, q: crate::backend::QuantType, rows: usize, cols: usize| -> u64 {
                match dec.backend.as_ref() {
                    Some(b) => b.device_weight_bytes(q, rows, cols),
                    None => crate::backend::default_device_weight_bytes(q, rows, cols),
                }
            };
            let device_kind = |l: &Linear| -> u32 {
                match l.packed_weights() {
                    // The profile names the device type, because the pool constraint is on
                    // kinds. The conversion is only run for eligibility elsewhere; here the
                    // file kind is the profile key, which is at least as fine (a BI16 file
                    // converted to F16 shares the F16 device slot class kinds check, and
                    // the file kinds of a mixed preset differ exactly where the device
                    // kinds differ: Q4_K 12 vs Q6_K 14).
                    Some((kind, _)) => kind,
                    None => 0,
                }
            };
            let sizes: Vec<Vec<u64>> = all_layers
                .iter()
                .map(|&i| {
                    let Ffn::Moe(m) = &self.layers[i].ffn else { unreachable!() };
                    m.experts
                        .iter()
                        .map(|e| {
                            let proj = |l: &Linear| -> u64 {
                                match l.packed_weights() {
                                    Some((kind, b)) => backend_device_bytes(self, crate::backend::QuantType::from_gguf_type_id(kind), l.rows, l.cols).max(b.len() as u64),
                                    None => (l.weight.data.len() as u64) * 4,
                                }
                            };
                            let mut bytes = proj(&e.up) + proj(&e.down);
                            if let Some(g) = &e.gate {
                                bytes += proj(g);
                            }
                            bytes.max(1)
                        })
                        .collect()
                })
                .collect();
            let kind_profiles: Vec<Vec<[u32; 3]>> = all_layers
                .iter()
                .map(|&i| {
                    let Ffn::Moe(m) = &self.layers[i].ffn else { unreachable!() };
                    m.experts
                        .iter()
                        .map(|e| [device_kind(e.gate.as_ref().unwrap_or(&e.up)), device_kind(&e.up), device_kind(&e.down)])
                        .collect()
                })
                .collect();
            let total: usize = sizes.iter().map(|row| row.len()).sum();
            let adapt = crate::gpu_expert_cache::adapt_enabled();
            let model_id = self.gpu_expert_model.clone();
            let path = crate::gpu_expert_cache::profile_file_default(&model_id);
            // The saved profile stores real layer numbers; translate them to policy positions here.
            // A profile of another version or model loads as `None` and the slots fill evenly.
            let initial = crate::gpu_expert_cache::load_profile(&path, &model_id, total_slots).map(|ranking| {
                ranking
                    .into_iter()
                    .filter_map(|k| all_layers.iter().position(|&i| i == k.layer).map(|pos| ExpertKey { layer: pos, expert: k.expert }))
                    .collect::<Vec<_>>()
            });
            let mut policy = Policy::with_kinds(
                &all_layers
                    .iter()
                    .map(|&i| match &self.layers[i].ffn {
                        Ffn::Moe(m) => m.experts.len(),
                        _ => 0,
                    })
                    .collect::<Vec<_>>(),
                &sizes,
                total_slots,
                initial.as_deref(),
                adapt,
                crate::gpu_expert_cache::decoder_policy_config(),
                &kind_profiles,
            );
            if let Some(ranking) = &initial {
                policy.seed_counts(ranking);
            }
            let expert_bytes_total: u64 = sizes.iter().flatten().sum();
            let shared = std::sync::Arc::new(Shared {
                policy: std::sync::Mutex::new(policy),
                label: self.cfg.arch.clone(),
                total_experts: total,
                expert_bytes_total,
                adapt,
                deterministic: !adapt,
                model_path: model_id,
                layer_of_pos: all_layers.clone(),
            });
            crate::gpu_expert_cache::register(std::sync::Arc::clone(&shared));
            self.set_gpu_experts(shared);
            let mut pos_of = vec![usize::MAX; self.layers.len()];
            for (pos, &i) in all_layers.iter().enumerate() {
                pos_of[i] = pos;
            }
            if let Ok(mut slot) = self.gpu_policy_pos.lock() {
                *slot = pos_of;
            }
            // Start the staging helper thread with the policy (it stages the bytes of planned
            // promotions off the step thread; see `ensure_stager`).
            *self.gpu_stage.sources.lock().unwrap_or_else(|e| e.into_inner()) = self.stage_sources();
            *self.gpu_stage.shapes.lock().unwrap_or_else(|e| e.into_inner()) = self.stage_shapes();
            if let Some(shared) = self.gpu_experts() {
                *self.gpu_stage.policy.lock().unwrap_or_else(|e| e.into_inner()) = Some(shared);
            }
            self.ensure_stager();
        }
        let shared = self.gpu_experts().expect("gpu expert policy");
        let Some(pos) = self.gpu_policy_pos_of(layer) else { return Vec::new() };
        let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
        policy.resident_experts(pos)
    }

    /// Start the staging helper thread once (with the first slotted layer): it pops promotions
    /// from `gpu_stage.queue`, reads their file bytes from `gpu_stage.sources` and runs the
    /// backend's host conversion (`Backend::expert_device_part`) on this thread, so the step
    /// thread never converts and never faults mapping pages in. Converted parts go onto
    /// `gpu_stage.done` for the step thread to copy into the slots between steps; a promotion
    /// whose staging fails goes onto `gpu_stage.failed` and the step thread cancels it in the
    /// policy, so victim and incoming expert are never left marked staged. The thread stops on drop.
    fn ensure_stager(&self) {
        let mut slot = self.gpu_stager.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return;
        }
        let shared = std::sync::Arc::clone(&self.gpu_stage);
        let handle = std::thread::Builder::new()
            .name("fllm-expert-stage".to_string())
            // The host conversion of a large expert recurses through rayon; a default 2 MiB
            // stack overflowed in the review7 debug build.
            .stack_size(16 << 20)
            .spawn(move || {
                loop {
                    let promo = {
                        let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(promo) = q.pop_front() {
                                break Some(promo);
                            }
                            if shared.stop.load(std::sync::atomic::Ordering::Relaxed) {
                                break None;
                            }
                            q = shared.notify.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some(promo) = promo else { break };
                    let started = std::time::Instant::now();
                    let parts = stage_parts(&shared, promo);
                    let Some(parts) = parts else {
                        shared.failed.lock().unwrap_or_else(|e| e.into_inner()).push(promo);
                        continue;
                    };
                    let bytes: u64 = parts.iter().map(|part| part.bytes.len() as u64).sum();
                    let staged_s = started.elapsed().as_secs_f64();
                    {
                        let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        if let Some(shared) = policy {
                            shared.policy.lock().unwrap_or_else(|e| e.into_inner()).note_staged(bytes, staged_s);
                        }
                    }
                    eprintln!(
                        "[fllm-rs] hot-expert promotion staged layer {} expert {} in {:.3} ms ({} device bytes)",
                        promo.incoming.layer,
                        promo.incoming.expert,
                        staged_s * 1000.0,
                        bytes
                    );
                    let mut done = shared.done.lock().unwrap_or_else(|e| e.into_inner());
                    done.push(StagedPromotion { promo, parts, bytes });
                }
            });
        if let Ok(handle) = handle {
            *slot = Some(handle);
        }
    }

    /// Shapes and scales of every policy expert for the staging conversion: per policy layer and
    /// expert, (gate, up, down) of `(rows, cols, bias rows, scale, input_scale)`. A plain expert's
    /// gate slot repeats its up shape (never read).
    fn stage_shapes(&self) -> Vec<Vec<StageExpertShapes>> {
        let Some(shared) = self.gpu_experts() else { return Vec::new() };
        let shape = |l: &Linear| (l.rows, l.cols, l.bias.as_ref().map_or(0, |b| b.len()), l.scale, l.input_scale);
        shared
            .layer_of_pos
            .iter()
            .map(|&layer_idx| {
                let Ffn::Moe(moe) = &self.layers[layer_idx].ffn else { return Vec::new() };
                moe.experts
                    .iter()
                    .map(|e| {
                        let up_shape = shape(&e.up);
                        [
                            e.gate.as_ref().map_or(up_shape, shape),
                            up_shape,
                            shape(&e.down),
                        ]
                    })
                    .collect()
            })
            .collect()
    }

    /// The packed sources of every policy expert, for the staging thread: per policy layer and
    /// expert, `(gate, up, down)` with the quant kind and the file-layout bytes (for an F32
    /// projection, kind 0 with the f32 rows little-endian). Built once with the policy from the
    /// host `Linear`s; `TensorBytes` clone is an `Arc` view, so this copies no weight bytes.
    fn stage_sources(&self) -> Vec<Vec<StageExpertSources>> {
        let Some(shared) = self.gpu_experts() else { return Vec::new() };
        let source = |l: &Linear| -> StageSource {
            match l.packed_weights() {
                Some((kind, bytes)) => StageSource { kind, bytes: TensorBytes::from_vec(bytes.to_vec()) },
                None => StageSource { kind: 0, bytes: TensorBytes::from_vec(cast_f32_to_u8(&l.weight.data).to_vec()) },
            }
        };
        // Packed views share the mapping without copying: `packed_storage` hands the same Arc.
        let source_lazy = |l: &Linear| -> StageSource {
            match l.packed_storage() {
                Some((kind, storage)) => StageSource { kind, bytes: storage.clone() },
                None => source(l),
            }
        };
        shared
            .layer_of_pos
            .iter()
            .map(|&layer_idx| {
                let Ffn::Moe(moe) = &self.layers[layer_idx].ffn else { return Vec::new() };
                moe.experts
                    .iter()
                    .map(|e| (e.gate.as_ref().map(source_lazy), source_lazy(&e.up), source_lazy(&e.down)))
                    .collect()
            })
            .collect()
    }

    /// Store the shared policy (built by `gpu_expert_layer_slots` while the device weights upload).
    fn set_gpu_experts(&self, shared: std::sync::Arc<crate::gpu_expert_cache::Shared>) {
        *self.gpu_experts.lock().unwrap_or_else(|e| e.into_inner()) = Some(shared);
    }

    /// The position of `layer` in the hot-expert policy, or `None` when the layer has none.
    fn gpu_policy_pos_of(&self, layer: usize) -> Option<usize> {
        self.gpu_policy_pos.lock().unwrap_or_else(|e| e.into_inner()).get(layer).copied().filter(|&p| p != usize::MAX)
    }

    /// Resident experts of one layer from the policy (authoritative; used by the split reads so a
    /// promotion applied between steps is seen immediately, with no stale per-layer copy).
    fn slots_resident_from_policy(&self, layer_idx: usize, experts: usize) -> Vec<bool> {
        let mut out = vec![false; experts];
        if let (Some(shared), Some(pos)) = (self.gpu_experts(), self.gpu_policy_pos_of(layer_idx)) {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            for (e, cell) in out.iter_mut().enumerate() {
                *cell = policy.slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e }) != crate::gpu_expert_cache::SlotOf::Missing;
            }
        }
        out
    }

    /// The split forward of a slotted layer (docs/moe-streaming.md section 7).
    ///
    /// Decode (few rows): route on the device, fetch ids, weights and a miss flag in one small
    /// download. When nothing is missing, nothing else is transferred and the whole layer runs
    /// grouped on the device (the shared expert joins in `moe_device`'s combination, exactly once).
    /// Otherwise fetch the hidden states, start the grouped kernels for the resident experts, compute
    /// the missing ones on the processor at the same time, upload one sum and add. The shared expert
    /// is added in exactly one place in every branch (the device combination when the resident part
    /// ran through `moe_device`, the host sum when it ran there, with its gate `sigmoid(g . x)`).
    ///
    /// Prompts (many rows): only the missing experts are streamed over PCIe (`moe_on_device` restricted
    /// to the missing set, the resident ones already counted through the pool tables).
    ///
    /// Pending promotions are applied at the start of the step (never during it): the helper thread
    /// stages their bytes off the step thread, and the copy into the slot happens here in stream order.
    #[allow(clippy::too_many_arguments)]
    fn moe_slots_forward(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        // The dispatch widened `x` to FP32 (the grouped kernels and the host downloads read
        // FP32), so the whole slot forward runs with the stream in FP32 and the dispatch
        // narrows the result afterwards. On a narrow stream the router GEMM and
        // `moe_device` would read the FP32 buffer as 16-bit values (garbage output).
        // Restored on every exit, error included.
        let saved_act = stream.act_dtype();
        if saved_act.is_narrow() {
            stream.set_act_dtype(crate::backend::act_dtype::ActDtype::F32);
        }
        let out = self.moe_slots_forward_inner(stream, scratch, layer_idx, moe, dm, x, rows);
        if saved_act.is_narrow() {
            let _ = stream.set_act_dtype(saved_act);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_slots_forward_inner(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let _slots0 = dm.slots.as_ref().expect("one slotted layer");
        let Some(_cfg) = self.cfg.moe.as_ref() else { return Ok(None) };
        let hidden = self.cfg.hidden;
        let err = |e: crate::backend::BackendError| e.to_string();
        let policy_pos = self.gpu_policy_pos_of(layer_idx);
        // Apply staged promotions first (between steps, in stream order). Only at the first
        // MoE layer of the step: applying mid-step would change residency under later layers
        // of the same token (the tables and the policy would disagree with the routing of
        // this token), so the dispatch's round (once per token) gates this too.
        let first_slotted = self.gpu_experts().and_then(|s| s.layer_of_pos.first().copied());
        if first_slotted == Some(layer_idx) {
            self.apply_staged_promotions(stream)?;
        }
        // The resident set of this step, from the policy (the device tables agree with it by
        // construction: promotions update both before the next step reads either).
        let resident_vec0 = self.slots_resident_from_policy(layer_idx, moe.experts.len());
        let resident_of = |e: usize| -> bool { resident_vec0.get(e).copied().unwrap_or(false) };
        let experts = moe.experts.len();
        // --- decode: route on the device, one small download decides the split ---
        let decode_rows = rows <= Self::host_stream_min_tokens();
        let fast = dm.fast.as_ref();
        let device_part = fast.and_then(|f| f.device.as_ref());
        if decode_rows {
            if let (Some(f), Some(dev)) = (fast, device_part) {
                // Route on the device exactly like `moe_device_rows` does, then read ids+weights
                // back in ONE download (their buffers are consecutive in one scratch allocation:
                // ids first, weights right after, one copy on the device, one synchronising
                // download). The hidden states are fetched only when something is missing.
                let route = dev.route;
                let zero = _cfg.zero_experts;
                let mut logits = scratch.acquire(rows * experts * 4).map_err(err)?;
                stream.quantized_linear(&mut logits, x, &f.router, f.router.bias.as_ref()).map_err(err)?;
                let pairs = rows * _cfg.used;
                let both = scratch.acquire(pairs * 8).map_err(err)?;
                let mut ids = both.slice(0, pairs * 4).map_err(err)?;
                let mut weights = both.slice(pairs * 4, pairs * 4).map_err(err)?;
                stream.moe_route_ex(&logits, dev.bias.as_ref(), &mut ids, &mut weights, rows, experts, _cfg.used, &route).map_err(err)?;
                scratch.recycle(logits);
                if zero > 0 {
                    // Zero experts return their input; fold them like `moe_device_rows` does. The
                    // host split below sees the rewritten pairs (expert 0, weight 0) and resolves
                    // the zero contribution from the hidden states, exactly once.
                    let mut zs = scratch.acquire(rows * 4).map_err(err)?;
                    stream.moe_zero_fold(&mut zs, &mut ids, &mut weights, rows, _cfg.used, experts, rows <= 4).map_err(err)?;
                    scratch.recycle(zs);
                }
                let mut both_h = vec![0u8; pairs * 8];
                stream.download(&mut both_h, &both).map_err(err)?;
                let ids_h: Vec<i32> = both_h[..pairs * 4].as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
                let w_h: Vec<f32> = both_h[pairs * 4..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                // Union + miss flag, policy counting.
                let mut chosen_set: Vec<usize> = Vec::new();
                let mut any_missing = false;
                for &e in &ids_h {
                    let e = e as usize;
                    if e < experts && !chosen_set.contains(&e) {
                        chosen_set.push(e);
                        if !resident_of(e) {
                            any_missing = true;
                        }
                    }
                }
                if let (Some(shared), Some(pos)) = (self.gpu_experts(), policy_pos) {
                    let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                    policy.on_route(pos, &chosen_set);
                }
                if !any_missing {
                    // Nothing else is transferred: the whole layer (with its shared expert, joined
                    // once in the device combination) runs on the device. The ids/weights buffers
                    // above hold the routing this chunk needs, but `moe_device` re-routes in its
                    // own buffers (unchanged whole-layer behaviour); the download was the split
                    // decision only.
                    scratch.recycle(both);
                    let out = self.slots_device_whole(stream, scratch, layer_idx, dm, x, rows)?;
                    return Ok(out);
                }
                // Something is missing: fetch the hidden states (the third and last download of
                // this layer, only on this branch), run the resident part grouped on the device
                // from the ids/weights already on the card (`both`, no re-upload), and the
                // missing ones on the processor at the same time.
                let mut host_in = vec![0f32; rows * hidden];
                stream.download(cast_f32_to_u8_mut(&mut host_in), x).map_err(err)?;
                let ids_dev = both.slice(0, pairs * 4).map_err(err)?;
                let weights_dev = both.slice(pairs * 4, pairs * 4).map_err(err)?;
                let resident_out = self.moe_slots_grouped_rows(stream, scratch, layer_idx, dm, f, dev, x, rows, &ids_dev, &weights_dev, &ids_h, false)?;
                // Only the parent buffer goes back to the pool (the slices are views of it;
                // recycling them too would hand the same allocation out twice).
                scratch.recycle(both);
                // Missing part on the processor (all threads), from the mapping, in place.
                let routed = self.routes_from_ids(experts, _cfg.used, &ids_h, &w_h);
                let missing: Vec<usize> = chosen_set.iter().copied().filter(|&e| !resident_of(e)).collect();
                let host_out = self.moe_slots_host(layer_idx, moe, &routed, &missing, &host_in, rows, true)?;
                let mut acc = match resident_out {
                    Some(b) => b,
                    None => {
                        let mut z = scratch.acquire(rows * hidden * 4).map_err(err)?;
                        stream.zero_buffer(&mut z).map_err(err)?;
                        z
                    }
                };
                {
                    let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    stream.upload(&mut buf, cast_f32_to_u8(&host_out)).map_err(err)?;
                    stream.residual_add(&mut acc, &buf, 1.0).map_err(err)?;
                    scratch.recycle(buf);
                }
                if self.par.as_ref().is_some_and(|p| p.tp_size() > 1) {
                    self.device_tp_reduce(stream, &mut acc, rows * hidden)?;
                }
                return Ok(Some(acc));
            }
            // No device routing for this layer: host routing (decode needs the hidden states here).
            let mut host_in = vec![0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut host_in), x).map_err(err)?;
            return self.moe_slots_split_host(stream, scratch, layer_idx, moe, dm, x, &host_in, rows);
        }
        // --- prompt: fetch the hidden states once, split by residency ---
        let mut host_in = vec![0f32; rows * hidden];
        stream.download(cast_f32_to_u8_mut(&mut host_in), x).map_err(err)?;
        self.moe_slots_split_host(stream, scratch, layer_idx, moe, dm, x, &host_in, rows)
    }

    /// The whole layer on the device through the pool tables (every chosen expert resident):
    /// `moe_device` with the pool tables in place of the packed fast tables. The shared expert joins
    /// in the combination there, exactly once.
    #[allow(clippy::too_many_arguments)]
    fn slots_device_whole(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let Some(fast) = dm.fast.as_ref() else { return Ok(None) };
        let Some(dev) = fast.device.as_ref() else { return Ok(None) };
        // `moe_device` reads the slot tables when `dm.slots` is present (see `moe_device_rows`):
        // one entry per expert, null when missing. With nothing missing the nulls are never indexed.
        self.moe_device(stream, scratch, layer_idx, dm, fast, dev, x, rows, None)
    }

    /// Host-routing split used by prompts and by layers without device routing: route on the host
    /// from `host_in`, run the resident experts on the device (grouped where the layer qualifies,
    /// per-expert gated runs otherwise) and the missing ones on the processor (decode-size batches)
    /// or streamed over PCIe (prompt batches, missing experts only). The shared expert is added
    /// exactly once: in the host sum (with its gate) when a host/streamed part ran, in the device
    /// combination when only the device part ran.
    #[allow(clippy::too_many_arguments)]
    fn moe_slots_split_host(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        host_in: &[f32],
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let slots = dm.slots.as_ref().expect("one slotted layer");
        let hidden = self.cfg.hidden;
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut routed = self.moe_route(moe, host_in)?;
        self.par_filter_routes(&mut routed);
        let chosen: Vec<usize> = routed.iter().enumerate().filter(|(_, a)| !a.is_empty()).map(|(e, _)| e).collect();
        let policy_pos = self.gpu_policy_pos_of(layer_idx);
        if let (Some(shared), Some(pos)) = (self.gpu_experts(), policy_pos) {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.on_route(pos, &chosen);
        }
        let resident_vec = self.slots_resident_from_policy(layer_idx, moe.experts.len());
        let resident_expert = |e: usize| resident_vec.get(e).copied().unwrap_or(false);
        let any_missing = chosen.iter().any(|&e| !resident_expert(e));
        let any_resident = chosen.iter().any(|&e| resident_expert(e));
        let mut acc: Option<crate::backend::DeviceBuffer> = None;
        let mut shared_included = false;
        // The grouped resident run joins the shared expert in its combination (with its gate);
        // the plain per-expert run does not. Only the grouped one may claim the single inclusion,
        // otherwise the host sum (or `add_device_shared` below) would skip it and lose it, and the
        // streamed part would add it a second time. The host sum therefore runs with
        // `with_shared = !grouped_ran` below.
        if any_resident {
            acc = self.moe_slots_device(stream, scratch, layer_idx, moe, dm, x, rows, &routed)?;
            shared_included = acc.is_some() && slots.grouped;
        }
        if any_missing {
            if self.gpu_expert_cpu_wants(layer_idx, moe, rows, &chosen) {
                let missing: Vec<usize> = chosen.iter().copied().filter(|&e| !resident_expert(e)).collect();
                let host_out = self.moe_slots_host(layer_idx, moe, &routed, &missing, host_in, rows, !shared_included)?;
                let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.upload(&mut buf, cast_f32_to_u8(&host_out)).map_err(err)?;
                match acc.as_mut() {
                    Some(device_part) => {
                        stream.residual_add(device_part, &buf, 1.0).map_err(err)?;
                        scratch.recycle(buf);
                    }
                    None => acc = Some(buf),
                }
                if !shared_included {
                    shared_included = true;
                }
            } else {
                // Prompt batches: stream ONLY the missing experts over PCIe. Where the backend
                // cannot stream this layer's formats (the CPU backend has no host-linear for the
                // tiny F32 experts), the missing part runs on the processor instead -- same sum,
                // only the placement differs. Never stream the resident ones again (that was the
                // double count of the first version).
                let missing_set: std::collections::BTreeSet<usize> = chosen.iter().copied().filter(|&e| !resident_expert(e)).collect();
                let mut streamed = self.moe_on_device_missing(stream, scratch, layer_idx, moe, dm, x, host_in, rows, &missing_set, !shared_included)?;
                if streamed.is_none() {
                    let missing: Vec<usize> = missing_set.into_iter().collect();
                    let host_out = self.moe_slots_host(layer_idx, moe, &routed, &missing, host_in, rows, !shared_included)?;
                    let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    stream.upload(&mut buf, cast_f32_to_u8(&host_out)).map_err(err)?;
                    streamed = Some(buf);
                }
                shared_included = true;
                match (acc.take(), streamed) {
                    (Some(mut b), Some(missing_part)) => {
                        stream.residual_add(&mut b, &missing_part, 1.0).map_err(err)?;
                        scratch.recycle(missing_part);
                        acc = Some(b);
                    }
                    (Some(b), None) => acc = Some(b),
                    (None, some) => acc = some,
                }
            }
        }
        if !shared_included {
            if let Some(buf) = acc.as_mut() {
                self.add_device_shared(stream, scratch, layer_idx, moe, dm, buf, x, host_in, rows)?;
            }
        }
        if self.par.as_ref().is_some_and(|p| p.tp_size() > 1) {
            if let Some(buf) = acc.as_mut() {
                self.device_tp_reduce(stream, buf, rows * hidden)?;
            }
        }
        if acc.is_none() && dm.shared.is_none() {
            let mut zero = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.zero_buffer(&mut zero).map_err(err)?;
            return Ok(Some(zero));
        }
        // A layer with a shared expert but no routed contribution yet (nothing resident and nothing
        // missing chosen): the shared expert alone is the output.
        if acc.is_none() {
            if dm.shared.is_some() {
                let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.zero_buffer(&mut buf).map_err(err)?;
                self.add_device_shared(stream, scratch, layer_idx, moe, dm, &mut buf, x, host_in, rows)?;
                return Ok(Some(buf));
            }
            let mut zero = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.zero_buffer(&mut zero).map_err(err)?;
            return Ok(Some(zero));
        }
        Ok(acc)
    }

    /// The per-row scales `sigmoid(g . x)` of the shared expert's gate (Qwen2-MoE), computed on the
    /// host from `host_in` (the caller already holds the hidden states there). `None` without a gate.
    fn shared_gate_scales_host(&self, moe: &Moe, host_in: &[f32], rows: usize) -> Option<Vec<f32>> {
        let (_, gate) = moe.shared.as_ref()?;
        let g = gate.as_ref()?;
        let hidden = self.cfg.hidden;
        Some((0..rows).map(|t| {
            let xt = &host_in[t * hidden..(t + 1) * hidden];
            let dot: f32 = g.iter().zip(xt).map(|(a, b)| a * b).sum();
            1.0 / (1.0 + (-dot).exp())
        }).collect())
    }

    #[allow(clippy::too_many_arguments)]
    /// Add the device shared expert to `acc` once, scaled by its gate (host scales, device sum via
    /// a temporary scaled copy is avoided: the scales multiply the gated result on the host side of
    /// the split by downloading is wrong for speed, so use the stream's channel scale when present
    /// and fall back to a weighted residual add with the scales uploaded).
    fn add_device_shared(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        acc: &mut crate::backend::DeviceBuffer,
        x: &crate::backend::DeviceBuffer,
        host_in: &[f32],
        rows: usize,
    ) -> Result<(), String> {
        let Some(shared) = dm.shared.as_ref() else { return Ok(()) };
        let mode = self.dense_glu_mode(layer_idx).unwrap_or_else(|| self.device_glu_mode(layer_idx).expect("glu mode"));
        let mode = if shared.gate.is_some() { mode } else { GluMode::Plain(act_code(self.cfg.activation)) };
        let result = Self::gated_run(stream, scratch, mode, &ExpertSrc::Device(shared), x, rows)?;
        let hidden = self.cfg.hidden;
        let err = |e: crate::backend::BackendError| e.to_string();
        match self.shared_gate_scales_host(moe, host_in, rows) {
            Some(scales) => {
                // Scale the shared result per row on the device (channel_scale over rows*hidden
                // with per-element scales is not available; scatter with row weights is): use
                // weighted residual add through a rows*hidden ones trick is unavailable, so scale
                // by downloading is avoided by using `moe_combine_ex`'s gate path instead: combine
                // a zero routed sum with the shared term. Simpler and exact: upload scales and use
                // scatter_add_rows with identity indices (each row once).
                let mut scaled = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.zero_buffer(&mut scaled).map_err(err)?;
                let idx: Vec<i32> = (0..rows as i32).collect();
                stream.scatter_add_rows(&mut scaled, &result, &idx, Some(&scales), hidden).map_err(err)?;
                stream.residual_add(acc, &scaled, 1.0).map_err(err)?;
                scratch.recycle(scaled);
            }
            None => stream.residual_add(acc, &result, 1.0).map_err(err)?,
        }
        scratch.recycle(result);
        Ok(())
    }

    /// Route `ids`/`weights` from the device into the host `(expert -> (token, weight))` table.
    fn routes_from_ids(&self, experts: usize, k: usize, ids_h: &[i32], w_h: &[f32]) -> Vec<Vec<(usize, f32)>> {
        let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts];
        for (p, &e) in ids_h.iter().enumerate() {
            let e = e as usize;
            if e < experts {
                routed[e].push((p / k.max(1), w_h.get(p).copied().unwrap_or(0.0)));
            }
        }
        routed
    }

    /// Stream only the `missing` experts over PCIe for a prompt batch (the `moe_on_device` plan
    /// restricted to the missing set, the shared expert included exactly when `with_shared`).
    #[allow(clippy::too_many_arguments)]
    fn moe_on_device_missing(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        host_in: &[f32],
        rows: usize,
        missing: &std::collections::BTreeSet<usize>,
        with_shared: bool,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let Some(mode) = self.device_glu_mode(layer_idx) else { return Ok(None) };
        let Some(cfg) = self.cfg.moe.as_ref() else { return Ok(None) };
        let plain_act = act_code(self.cfg.activation);
        let hidden = self.cfg.hidden;
        let mut routed = self.moe_route(moe, host_in)?;
        self.par_filter_routes(&mut routed);
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut acc = scratch.acquire(rows * hidden * 4).map_err(err)?;
        if stream.zero_buffer(&mut acc).is_err() {
            scratch.recycle(acc);
            return Ok(None);
        }
        for (n, expert) in moe.experts.iter().enumerate() {
            if !missing.contains(&n) {
                continue;
            }
            let assigned = &routed[n];
            if assigned.is_empty() {
                continue;
            }
            let Some(src) = Self::expert_src(stream, expert, None) else {
                scratch.recycle(acc);
                return Ok(None);
            };
            let idx: Vec<i32> = assigned.iter().map(|&(t, _)| t as i32).collect();
            let weights: Vec<f32> = assigned.iter().map(|&(_, wt)| wt).collect();
            let cnt = idx.len();
            let direct = cnt == rows && !cfg.input_scaled && idx.iter().enumerate().all(|(i, &t)| t as usize == i);
            let mut gathered = None;
            if !direct {
                let mut xe = scratch.acquire(cnt * hidden * 4).map_err(err)?;
                stream.gather_rows(&mut xe, x, &idx, cfg.input_scaled.then_some(weights.as_slice()), hidden).map_err(err)?;
                gathered = Some(xe);
            }
            let expert_mode = if expert.gate.is_some() { mode } else { GluMode::Plain(plain_act) };
            let result = Self::gated_run(stream, scratch, expert_mode, &src, gathered.as_ref().unwrap_or(x), cnt)?;
            stream.scatter_add_rows(&mut acc, &result, &idx, (!cfg.input_scaled).then_some(weights.as_slice()), hidden).map_err(err)?;
            if let Some(xe) = gathered {
                scratch.recycle(xe);
            }
            scratch.recycle(result);
        }
        if with_shared {
            if let Some((e, gate_vec)) = &moe.shared {
                let Some(src) = Self::expert_src(stream, e, dm.shared.as_ref()) else {
                    scratch.recycle(acc);
                    return Ok(None);
                };
                let sh_mode = if e.gate.is_some() { self.dense_glu_mode(layer_idx).unwrap_or(mode) } else { GluMode::Plain(plain_act) };
                let result = Self::gated_run(stream, scratch, sh_mode, &src, x, rows)?;
                let idx: Vec<i32> = (0..rows as i32).collect();
                let scales: Option<Vec<f32>> = gate_vec.as_ref().map(|g| {
                    (0..rows).map(|t| {
                        let xt = &host_in[t * hidden..(t + 1) * hidden];
                        let dot: f32 = g.iter().zip(xt).map(|(a, b)| a * b).sum();
                        1.0 / (1.0 + (-dot).exp())
                    }).collect()
                });
                stream.scatter_add_rows(&mut acc, &result, &idx, scales.as_deref(), hidden).map_err(err)?;
                scratch.recycle(result);
            }
        }
        if self.par.as_ref().is_some_and(|p| p.tp_size() > 1) {
            self.device_tp_reduce(stream, &mut acc, rows * hidden)?;
        }
        Ok(Some(acc))
    }

    /// Grouped resident run from device ids/weights (the pool tables, one entry per expert):
    /// sort dropping the missing pairs (their output rows stay zero, the host sum adds their part),
    /// fused gate/up with the activation, down, combine. With `with_shared` the combination joins
    /// the shared expert (with its gate); decode passes `false` because the host sum adds it once.
    #[allow(clippy::too_many_arguments)]
    fn moe_slots_grouped_rows(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        fast: &DeviceMoeFast,
        dev: &DeviceMoeDevice,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
        ids: &crate::backend::DeviceBuffer,
        weights: &crate::backend::DeviceBuffer,
        ids_h: &[i32],
        with_shared: bool,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        // The narrow-stream rule (the Q8_0 garbage fix on main, `moe_narrow_tests`): the
        // caller widened `x` to FP32 and the grouped kernels write FP32 (`act`/`y`/`out`
        // are 4-byte buffers), so the grouped products, the shared-expert gate scale and
        // the combination must run with the stream in FP32, not in the narrow type it
        // arrived in. The type is restored on every exit, error included: the stream
        // outlives this layer.
        let saved_act = stream.act_dtype();
        if saved_act.is_narrow() {
            stream.set_act_dtype(crate::backend::act_dtype::ActDtype::F32);
        }
        let out = self.moe_slots_grouped_rows_inner(stream, scratch, layer_idx, dm, fast, dev, x, rows, ids, weights, ids_h, with_shared);
        if saved_act.is_narrow() {
            let _ = stream.set_act_dtype(saved_act);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_slots_grouped_rows_inner(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        fast: &DeviceMoeFast,
        dev: &DeviceMoeDevice,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
        _ids: &crate::backend::DeviceBuffer,
        weights: &crate::backend::DeviceBuffer,
        ids_h: &[i32],
        with_shared: bool,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let slots = dm.slots.as_ref().expect("one slotted layer");
        let resident_mask: Vec<bool> = self.slots_resident_from_policy(layer_idx, dm.experts.len());
        let Some(cfg) = self.cfg.moe.as_ref() else { return Ok(None) };
        let Some(mode) = self.device_glu_mode(layer_idx) else { return Ok(None) };
        if !slots.grouped {
            return Ok(None);
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        let experts = dm.experts.len().max(1);
        let k = cfg.used;
        let hidden = self.cfg.hidden;
        let ff = slots.ff;
        let pairs = rows * k;
        let block = crate::backend::moe::moe_block_for(pairs, experts);
        let (sorted_b, blocks_b, post_b) = crate::backend::moe::moe_sort_bytes(pairs, experts, block);
        let tables = slots.tables.as_ref().expect("grouped slotted layer has tables");
        let (gate_tbl, up_tbl, down_tbl) = (tables.0.as_ref(), &tables.1, &tables.2);
        let sort = crate::backend::MoeSort {
            sorted: scratch.acquire(sorted_b).map_err(err)?,
            block_expert: scratch.acquire(blocks_b).map_err(err)?,
            post: scratch.acquire(post_b).map_err(err)?,
            pairs,
            block,
            max_blocks: blocks_b / 4,
        };
        // Sort through the residency mask: the table with holes is the local expert set, so ids of
        // missing experts are dropped by the sort itself (they are outside the resident set).
        let mut sort = sort;
        stream.moe_align_masked_host(ids_h, &resident_mask, &mut sort).map_err(err)?;
        let mut act = scratch.acquire(pairs * ff * 4).map_err(err)?;
        let mut y = scratch.acquire(pairs * hidden * 4).map_err(err)?;
        stream.zero_buffer(&mut y).map_err(err)?;
        let mut out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        let fuse = gate_tbl.is_some()
            && fast.kinds[0] == fast.kinds[1]
            && slots.bias_tables.0.is_some() == slots.bias_tables.1.is_some()
            && fast.same_gate_up_scales
            && matches!(mode, GluMode::Swiglu | GluMode::Geglu | GluMode::SwigluOai(..) | GluMode::Clamped(crate::backend::ClampedGlu::Situ(..)));
        let glu = match mode {
            GluMode::Swiglu => crate::backend::MoeGlu { mode: 0, alpha: 0.0, limit: 0.0 },
            GluMode::Geglu => crate::backend::MoeGlu { mode: 1, alpha: 0.0, limit: 0.0 },
            GluMode::SwigluOai(alpha, limit) => crate::backend::MoeGlu { mode: 2, alpha, limit },
            GluMode::Clamped(crate::backend::ClampedGlu::Situ(alpha, limit)) => crate::backend::MoeGlu { mode: 3, alpha, limit },
            _ => crate::backend::MoeGlu { mode: 0, alpha: 0.0, limit: 0.0 },
        };
        let mut temps: Vec<crate::backend::DeviceBuffer> = Vec::new();
        if fuse {
            stream
                .moe_grouped_linear(crate::backend::MoeGrouped {
                    out: &mut act,
                    x,
                    table: gate_tbl.expect("gate table"),
                    table_up: Some(up_tbl),
                    bias: slots.bias_tables.0.as_ref(),
                    bias_up: slots.bias_tables.1.as_ref(),
                    w_scales: slots.scale_tables.0.as_ref().or(slots.scale_tables.1.as_ref()),
                    input_weights: cfg.input_scaled.then_some(weights),
                    sort: &sort,
                    quant_type: fast.kinds[0],
                    rows: ff,
                    cols: hidden,
                    x_div: k,
                    glu: Some(glu),
                })
                .map_err(err)?;
        } else if let Some(gt) = gate_tbl {
            let mut gate = scratch.acquire(pairs * ff * 4).map_err(err)?;
            let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
            for (obuf, table, bias, scales, quant) in [
                (&mut gate, gt, &slots.bias_tables.0, &slots.scale_tables.0, fast.kinds[0]),
                (&mut up, up_tbl, &slots.bias_tables.1, &slots.scale_tables.1, fast.kinds[1]),
            ] {
                stream
                    .moe_grouped_linear(crate::backend::MoeGrouped {
                        out: obuf,
                        x,
                        table,
                        table_up: None,
                        bias: bias.as_ref(),
                        bias_up: None,
                        w_scales: scales.as_ref(),
                        input_weights: cfg.input_scaled.then_some(weights),
                        sort: &sort,
                        quant_type: quant,
                        rows: ff,
                        cols: hidden,
                        x_div: k,
                        glu: None,
                    })
                    .map_err(err)?;
            }
            Self::device_glu(stream, mode, &mut act, &gate, &up)?;
            temps.extend([gate, up]);
        } else {
            let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
            stream
                .moe_grouped_linear(crate::backend::MoeGrouped {
                    out: &mut up,
                    x,
                    table: up_tbl,
                    table_up: None,
                    bias: slots.bias_tables.1.as_ref(),
                    bias_up: None,
                    w_scales: slots.scale_tables.1.as_ref(),
                    input_weights: cfg.input_scaled.then_some(weights),
                    sort: &sort,
                    quant_type: fast.kinds[1],
                    rows: ff,
                    cols: hidden,
                    x_div: k,
                    glu: None,
                })
                .map_err(err)?;
            stream.activation(&mut act, &up, act_code(self.cfg.activation)).map_err(err)?;
            temps.push(up);
        }
        stream
            .moe_grouped_linear(crate::backend::MoeGrouped {
                out: &mut y,
                x: &act,
                table: down_tbl,
                table_up: None,
                bias: slots.bias_tables.2.as_ref(),
                bias_up: None,
                w_scales: slots.scale_tables.2.as_ref(),
                input_weights: None,
                sort: &sort,
                quant_type: fast.kinds[2],
                rows: hidden,
                cols: ff,
                x_div: 1,
                glu: None,
            })
            .map_err(err)?;
        temps.extend([act, sort.sorted, sort.block_expert, sort.post]);
        if with_shared {
            match dm.shared.as_ref() {
                Some(sh) => {
                    let sh_mode = if sh.gate.is_some() {
                        self.dense_glu_mode(layer_idx).unwrap_or(mode)
                    } else {
                        GluMode::Plain(act_code(self.cfg.activation))
                    };
                    let shared = Self::gated_run(stream, scratch, sh_mode, &ExpertSrc::Device(sh), x, rows)?;
                    let mut gate_scale = None;
                    if let Some(g) = dev.shared_gate.as_ref() {
                        let mut sc = scratch.acquire(rows * 4).map_err(err)?;
                        stream.moe_gate_scale(&mut sc, x, g, rows, hidden).map_err(err)?;
                        gate_scale = Some(sc);
                    }
                    let gref = gate_scale.as_ref();
                    stream
                        .moe_combine_ex(&mut out, &y, (!cfg.input_scaled).then_some(weights), Some(&shared), gref, rows, k, hidden)
                        .map_err(err)?;
                    temps.push(shared);
                    temps.extend(gate_scale);
                }
                None => {
                    stream.moe_combine_ex(&mut out, &y, (!cfg.input_scaled).then_some(weights), None, None, rows, k, hidden).map_err(err)?;
                }
            }
        } else {
            stream.moe_combine_ex(&mut out, &y, (!cfg.input_scaled).then_some(weights), None, None, rows, k, hidden).map_err(err)?;
        }
        temps.push(y);
        for b in temps {
            scratch.recycle(b);
        }
        Ok(Some(out))
    }

    /// Whether the missing experts of this layer run on the processor (decode, and prompts below the
    /// PCIe streaming threshold) instead of streaming over PCIe: the processor wins for the few rows
    /// of decode, PCIe for the many rows of a prompt (`FLLM_HOST_STREAM_MIN`, the same threshold the
    /// whole-layer path uses).
    fn gpu_expert_cpu_wants(&self, _layer_idx: usize, _moe: &Moe, rows: usize, _chosen: &[usize]) -> bool {
        rows < Self::host_stream_min_tokens()
    }

    /// Apply finished staged promotions between steps (the slot-check command drains the
    /// staging thread after its decode).
    pub fn apply_staged_for_check(&self, stream: &mut dyn crate::backend::Stream) -> Result<(), String> {
        self.apply_staged_promotions(stream)
    }

    /// The expert pool guard for the slot-check command (read back after a decode).
    pub fn expert_pool_for_check(&self) -> std::sync::MutexGuard<'_, Option<ExpertPool>> {
        self.expert_pool.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The host layers for the slot-check command (the expert tensors it compares against).
    pub(crate) fn layers_for_check(&self) -> &[Layer] {
        &self.layers
    }

    /// Whether this dispatch position starts a new token step (the layer index wrapped or jumped
    /// back): the once-per-token adaptation marker. Prompt chunks and decode steps both pass
    /// layers in ascending order, so a non-increasing index means a new step.
    fn gpu_token_boundary(&self, layer_idx: usize) -> bool {
        let mut last = self.gpu_last_layer.lock().unwrap_or_else(|e| e.into_inner());
        let boundary = last.is_some_and(|prev| (layer_idx as i64) <= prev);
        *last = Some(layer_idx as i64);
        drop(last);
        if boundary {
            // The step that just finished took this long; the new one starts now. The policy
            // charges the finished step against its promotion share window in `plan_round`.
            if let Ok(mut started) = self.gpu_round_started.lock() {
                if let Some(prev) = started.replace(std::time::Instant::now()) {
                    if let Some(shared) = self.gpu_experts() {
                        let secs = prev.elapsed().as_secs_f64();
                        shared.policy.lock().unwrap_or_else(|e| e.into_inner()).note_round_time(secs);
                    }
                }
            }
        }
        boundary
    }

    /// The missing experts of a slotted layer on the processor, in place from the mapping: the rows
    /// each token chose, combined with the router weights, exactly like `moe_forward` does for the
    /// whole layer (the same kernels, per expert, over the union of the batch).
    #[allow(clippy::too_many_arguments)]
    /// `moe_slots_host` with the wall time of the missing-expert pass reported to the policy
    /// price gate (bytes of the missing experts over the pass time). The work itself is
    /// `moe_slots_host_inner`.
    fn moe_slots_host(
        &self,
        layer_idx: usize,
        moe: &Moe,
        routed: &[Vec<(usize, f32)>],
        missing: &[usize],
        input: &[f32],
        tokens: usize,
        with_shared: bool,
    ) -> Result<Vec<f32>, String> {
        let started = std::time::Instant::now();
        let out = self.moe_slots_host_inner(layer_idx, moe, routed, missing, input, tokens, with_shared);
        if out.is_ok() && !missing.is_empty() {
            if let Some(shared) = self.gpu_experts() {
                let mut bytes = 0u64;
                for &e in missing {
                    if let Some(expert) = moe.experts.get(e) {
                        bytes += expert_bytes_of(expert);
                    }
                }
                if bytes > 0 {
                    let host_secs = started.elapsed().as_secs_f64();
                    let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                    policy.note_miss(bytes, host_secs);
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_slots_host_inner(
        &self,
        layer_idx: usize,
        moe: &Moe,
        routed: &[Vec<(usize, f32)>],
        missing: &[usize],
        input: &[f32],
        tokens: usize,
        with_shared: bool,
    ) -> Result<Vec<f32>, String> {
        let cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
        let hidden = self.cfg.hidden;
        let mut out = vec![0.0f32; tokens * hidden];
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        // Decode (one token, the hot path of the split): the fused expert queue of
        // `moe_forward` -- all chosen missing experts of the token in one joined pass over the
        // thread pool (`Linear::forward_experts`), instead of one expert at a time with all
        // threads on a single row. Falls back to the per-expert loop when an expert does not
        // qualify for the fused queue (plain experts, post-expert norms, input scaling).
        let fused_ok = tokens == 1 && moe.latent.is_none() && moe.post_expert_norm.is_none() && !cfg.input_scaled;
        if fused_ok {
            let mut members: Vec<(&Linear, &Linear, &Linear)> = Vec::new();
            let mut weights: Vec<f32> = Vec::new();
            let mut qualifies = true;
            for &expert_idx in missing {
                let assigned = &routed[expert_idx];
                let Some(&(_, weight)) = assigned.first() else { continue };
                let expert = &moe.experts[expert_idx];
                let Some(gate) = &expert.gate else { qualifies = false; break };
                members.push((gate, &expert.up, &expert.down));
                weights.push(weight);
            }
            if qualifies && !members.is_empty() {
                let routed_clamp = cfg.routed_clamp(layer_idx);
                let activate = |g: &mut [f32], u: &[f32]| self.gate_activation_clamped(g, u, false, routed_clamp);
                if let Some(results) = Linear::forward_experts(&members, input, &activate, &mut workspace) {
                    if results.iter().all(|r| r.len() == out.len()) {
                        for (r, &w) in results.iter().zip(&weights) {
                            for (d, v) in out.iter_mut().zip(r) {
                                *d += w * v;
                            }
                        }
                        if with_shared {
                            if let Some((shared, gate)) = &moe.shared {
                                let shared_clamp = cfg.shared_clamp(layer_idx);
                                let result = self.expert_forward_clamped(shared, input, &mut workspace, shared_clamp)?;
                                for tok in 0..tokens {
                                    let scale = gate.as_ref().map_or(1.0, |g| {
                                        let xt = &input[tok * hidden..(tok + 1) * hidden];
                                        let dot: f32 = g.iter().zip(xt).map(|(a, b)| a * b).sum();
                                        1.0 / (1.0 + (-dot).exp())
                                    });
                                    for (d, r) in out[tok * hidden..(tok + 1) * hidden].iter_mut().zip(&result[tok * hidden..(tok + 1) * hidden]) {
                                        *d += scale * r;
                                    }
                                }
                            }
                        }
                        return Ok(out);
                    }
                }
            } else if qualifies && members.is_empty() && with_shared {
                // Nothing missing chosen: fall through to the shared-only tail below.
            }
        }
        let routed_clamp = cfg.routed_clamp(layer_idx);
        let batched = tokens >= moe_batch_min_rows() && !crate::cpu_kernels::batch_invariant();
        let mut results: Vec<Vec<f32>> = Vec::new();
        let mut pending: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); if batched { tokens } else { 0 }];
        for &expert_idx in missing {
            let expert = &moe.experts[expert_idx];
            let assigned = &routed[expert_idx];
            if assigned.is_empty() {
                continue;
            }
            let mut gathered = vec![0.0f32; assigned.len() * hidden];
            let fill = |(row, &(tok, w)): (&mut [f32], &(usize, f32))| {
                let source = &input[tok * hidden..(tok + 1) * hidden];
                if cfg.input_scaled {
                    for (d, x) in row.iter_mut().zip(source) {
                        *d = x * w;
                    }
                } else {
                    row.copy_from_slice(source);
                }
            };
            if assigned.len() >= 16 {
                gathered.par_chunks_mut(hidden).zip(assigned.par_iter()).for_each(fill);
            } else {
                gathered.chunks_mut(hidden).zip(assigned.iter()).for_each(fill);
            }
            let mut result = self.expert_forward_clamped(expert, &gathered, &mut workspace, routed_clamp)?;
            if let Some(norms) = &moe.post_expert_norm {
                rms(&mut result, &norms[expert_idx * hidden..(expert_idx + 1) * hidden], self.cfg.eps);
            }
            if batched {
                for (i, &(tok, w)) in assigned.iter().enumerate() {
                    pending[tok].push((results.len(), i, if cfg.input_scaled { 1.0 } else { w }));
                }
                results.push(result);
                continue;
            }
            for (i, &(tok, w)) in assigned.iter().enumerate() {
                let w = if cfg.input_scaled { 1.0 } else { w };
                let dst = &mut out[tok * hidden..(tok + 1) * hidden];
                for (d, r) in dst.iter_mut().zip(&result[i * hidden..(i + 1) * hidden]) {
                    *d += w * r;
                }
            }
        }
        if batched {
            out.par_chunks_mut(hidden)
                .zip(pending.par_iter())
                .for_each(|(dst, parts)| {
                    for &(e, i, w) in parts {
                        for (d, r) in dst.iter_mut().zip(&results[e][i * hidden..(i + 1) * hidden]) {
                            *d += w * r;
                        }
                    }
                });
        }
        if with_shared {
            if let Some((shared, gate)) = &moe.shared {
                let shared_clamp = cfg.shared_clamp(layer_idx);
                let result = self.expert_forward_clamped(shared, input, &mut workspace, shared_clamp)?;
                for tok in 0..tokens {
                    let scale = gate.as_ref().map_or(1.0, |g| {
                        let xt = &input[tok * hidden..(tok + 1) * hidden];
                        let dot: f32 = g.iter().zip(xt).map(|(a, b)| a * b).sum();
                        1.0 / (1.0 + (-dot).exp())
                    });
                    for (d, r) in out[tok * hidden..(tok + 1) * hidden].iter_mut().zip(&result[tok * hidden..(tok + 1) * hidden]) {
                        *d += scale * r;
                    }
                }
            }
        }
        Ok(out)
    }
    /// The resident part of a slotted layer on the device: grouped through the pool tables when
    /// the layer qualifies (the common case), per-expert gated runs over the resident weights
    /// otherwise. The shared expert joins in the combination of the grouped path; the plain path
    /// leaves it to the caller (which adds it exactly once when no host part already did).
    #[allow(clippy::too_many_arguments)]
    fn moe_slots_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
        routed: &[Vec<(usize, f32)>],
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let slots = dm.slots.as_ref().expect("one slotted layer");
        if slots.grouped && dm.fast.as_ref().is_some_and(|f| f.device.is_some()) {
            // ids/weights from the host routing, uploaded once and run through the pool tables
            // (nulls dropped, their output rows stay zero for the caller's host sum).
            let fast = dm.fast.as_ref().expect("grouped fast tables");
            let dev = fast.device.as_ref().expect("grouped device part");
            let cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
            let err = |e: crate::backend::BackendError| e.to_string();
            let mut ids_h: Vec<i32> = Vec::with_capacity(rows * cfg.used);
            let mut w_h: Vec<f32> = Vec::with_capacity(rows * cfg.used);
            let mut by_token: Vec<Vec<(i32, f32)>> = vec![Vec::new(); rows];
            for (e, assigned) in routed.iter().enumerate() {
                for &(tok, w) in assigned {
                    by_token[tok].push((e as i32, w));
                }
            }
            for (tok, row) in by_token.iter_mut().enumerate() {
                row.sort_by_key(|&(e, _)| e);
                for &(e, w) in row.iter() {
                    ids_h.push(e);
                    w_h.push(w);
                }
                while ids_h.len() < (tok + 1) * cfg.used {
                    ids_h.push(0);
                    w_h.push(0.0);
                }
            }
            let pairs = ids_h.len();
            let mut ids = scratch.acquire(pairs * 4).map_err(err)?;
            let id_bytes: Vec<u8> = ids_h.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.upload(&mut ids, &id_bytes).map_err(err)?;
            let mut weights = scratch.acquire(pairs * 4).map_err(err)?;
            stream.upload(&mut weights, cast_f32_to_u8(&w_h)).map_err(err)?;
            let out = self.moe_slots_grouped_rows(stream, scratch, layer_idx, dm, fast, dev, x, rows, &ids, &weights, &ids_h, true);
            scratch.recycle(ids);
            scratch.recycle(weights);
            return out;
        }
        self.moe_slots_device_plain(stream, scratch, layer_idx, moe, dm, x, rows, routed)
    }

    /// The resident part without grouped tables: one gated run per resident expert over the rows that
    /// chose it (the `moe_on_device` plan restricted to the resident experts), accumulated on the
    /// device. No shared expert here (the caller adds it exactly once).
    #[allow(clippy::too_many_arguments)]
    fn moe_slots_device_plain(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        _moe: &Moe,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
        routed: &[Vec<(usize, f32)>],
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let slots = dm.slots.as_ref().expect("one slotted layer");
        let Some(mode) = self.device_glu_mode(layer_idx) else { return Ok(None) };
        let Some(cfg) = self.cfg.moe.as_ref() else { return Ok(None) };
        let plain_act = act_code(self.cfg.activation);
        let hidden = self.cfg.hidden;
        let err = |e: crate::backend::BackendError| e.to_string();
        let backend = self.backend.clone().ok_or("hot-expert plain run without a backend")?;
        let pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_ref() else { return Ok(None) };
        let mut acc = scratch.acquire(rows * hidden * 4).map_err(err)?;
        if stream.zero_buffer(&mut acc).is_err() {
            scratch.recycle(acc);
            return Ok(None);
        }
        let mut any = false;
        for (n, assigned) in routed.iter().enumerate() {
            if assigned.is_empty() {
                continue;
            }
            let Some(slot) = slots.slot_of.lock().unwrap_or_else(|e| e.into_inner()).get(n).copied().flatten() else { continue };
            let Some(dev) = pool.get(slot) else { continue };
            any = true;
            let idx: Vec<i32> = assigned.iter().map(|&(t, _)| t as i32).collect();
            let weights: Vec<f32> = assigned.iter().map(|&(_, wt)| wt).collect();
            let cnt = idx.len();
            let direct = cnt == rows && !cfg.input_scaled && idx.iter().enumerate().all(|(i, &t)| t as usize == i);
            let mut gathered = None;
            if !direct {
                let mut xe = scratch.acquire(cnt * hidden * 4).map_err(err)?;
                stream.gather_rows(&mut xe, x, &idx, cfg.input_scaled.then_some(weights.as_slice()), hidden).map_err(err)?;
                gathered = Some(xe);
            }
            let expert_mode = if dev.gate.is_some() { mode } else { GluMode::Plain(plain_act) };
            // A view of the pool slot as a device expert (buffers shared, nothing allocated).
            // The buffer view is cut to the weight's device size: the slot may be larger (it is
            // sized for the biggest conversion), and a backend that sizes a weight by its buffer
            // (the CPU backend) must read exactly the weight bytes.
            let cut = |b: &crate::backend::DeviceBuffer, rows: usize, cols: usize, kind: crate::backend::QuantType| -> crate::backend::DeviceBuffer {
                let want = (backend.device_weight_bytes(kind, rows, cols) as usize).min(b.size);
                b.slice(0, want.max(1)).unwrap_or_else(|_| b.clone())
            };
            let view = DeviceExpert {
                gate: dev.gate.as_ref().map(|b| crate::backend::DeviceWeight {
                    name: format!("blk.{layer_idx}.pool{n}.gate"),
                    buffer: cut(b, _moe.experts[n].gate.as_ref().map_or(slots.ff, |g| g.rows), _moe.experts[n].up.cols, slots.kinds[0]),
                    quant_type: slots.kinds[0],
                    rows: _moe.experts[n].gate.as_ref().map_or(slots.ff, |g| g.rows),
                    cols: _moe.experts[n].up.cols,
                    bias: dev.gate_bias.clone(),
                    scale: _moe.experts[n].gate.as_ref().map_or(1.0, |g| g.scale),
                    perm: dev.gate_extra.clone(),
                }),
                up: crate::backend::DeviceWeight {
                    name: format!("blk.{layer_idx}.pool{n}.up"),
                    buffer: cut(&dev.up, _moe.experts[n].up.rows, _moe.experts[n].up.cols, slots.kinds[1]),
                    quant_type: slots.kinds[1],
                    rows: _moe.experts[n].up.rows,
                    cols: _moe.experts[n].up.cols,
                    bias: dev.up_bias.clone(),
                    scale: _moe.experts[n].up.scale,
                    perm: dev.up_extra.clone(),
                },
                down: crate::backend::DeviceWeight {
                    name: format!("blk.{layer_idx}.pool{n}.down"),
                    buffer: cut(&dev.down, _moe.experts[n].down.rows, _moe.experts[n].down.cols, slots.kinds[2]),
                    quant_type: slots.kinds[2],
                    rows: _moe.experts[n].down.rows,
                    cols: _moe.experts[n].down.cols,
                    bias: dev.down_bias.clone(),
                    scale: _moe.experts[n].down.scale,
                    perm: dev.down_extra.clone(),
                },
            };
            let result = Self::gated_run(stream, scratch, expert_mode, &ExpertSrc::Device(&view), gathered.as_ref().unwrap_or(x), cnt)?;
            stream.scatter_add_rows(&mut acc, &result, &idx, (!cfg.input_scaled).then_some(weights.as_slice()), hidden).map_err(err)?;
            if let Some(xe) = gathered {
                scratch.recycle(xe);
            }
            scratch.recycle(result);
        }
        if !any {
            scratch.recycle(acc);
            return Ok(None);
        }
        Ok(Some(acc))
    }

    /// Fix the budget of the expert cache once it is known which MoE layers keep their experts in host memory, and report the plan.
    fn plan_expert_cache(&self, mapping: &MappedGguf) {
        let Some(cache) = self.expert_cache.as_ref() else { return };
        let mut tables = 0;
        for (i, layer) in self.layers.iter().enumerate() {
            let Ffn::Moe(moe) = &layer.ffn else { continue };
            let Some(table) = moe.cache.as_ref() else { continue };
            tables += 1;
            // experts that were uploaded to the device are not host memory, and the device layer never routes on the host
            if self.backend_weights.as_ref().and_then(|w| w.layers.get(i)).is_some_and(|l| l.moe.is_some()) {
                table.mark_device_resident();
            }
        }
        if tables == 0 {
            return;
        }
        // Which files the mappings came from, so cold expert ranges can be read directly (one line).
        let files: Vec<(usize, std::path::PathBuf, u64)> = mapping
            .paths()
            .iter()
            .zip(mapping.mapping_bases().iter())
            .map(|(p, &base)| (base, p.clone(), std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)))
            .collect();
        if !files.is_empty() {
            cache.set_files(files);
        }
        // lookup tables (token and n-gram embeddings) are not dense weights: a token reads a few rows of them
        let dense = crate::expert_cache::split_mapped(mapping).dense;
        // the dense weights of a model on an accelerator are on the device; the processor keeps all of them in host memory
        let dense_host = if self.backend.is_some() { 0 } else { dense };
        let plan = cache.finalize(dense_host);
        if plan.layers > 0 {
            eprintln!("[fllm-rs] {}", plan.describe());
            if plan.streaming && dense_host > plan.budget.saturating_add(plan.expert_bytes) / 2 {
                eprintln!("[fllm-rs] warning: the dense weights ({:.1} GiB) are large for this machine's free memory; every token will page them as well", dense_host as f64 / (1u64 << 30) as f64);
            }
        }
    }

    pub fn set_tree_mask(&mut self, mask: Option<Vec<bool>>, prefix_len: usize, num_nodes: usize) {
        self.tree_mask = mask;
        self.tree_prefix_len = prefix_len;
        self.tree_num_nodes = num_nodes;
    }

    /// Number of decoder layers.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The layers this decoder runs: its pipeline stage, or all of them when it is not part of a parallel group.
    fn stage_range(&self) -> std::ops::Range<usize> {
        self.par.as_ref().map_or(0..self.layers.len(), |p| p.layer_range(self.layers.len()))
    }

    /// Sum the partial result of a row-parallel projection over the tensor-parallel group: the buffer goes down to the host, the
    /// group's all-reduce (NCCL for CUDA when present, else host memory) adds the partial sums, and the sum goes back up.
    fn device_tp_reduce(&self, stream: &mut dyn crate::backend::Stream, buf: &mut crate::backend::DeviceBuffer, len: usize) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        // a device-pointer all-reduce (NCCL / RCCL, or the one-shot kernel) on the compute stream: no copy through host memory
        if let Some(par) = self.par.as_ref().filter(|p| p.tp_size() > 1 && p.device_collectives_enabled()) {
            if let Some(group) = par.tp.device() {
                if stream.device_all_reduce(buf, len, group).map_err(err)? {
                    return Ok(());
                }
            }
        }
        let mut host = vec![0.0f32; len];
        stream.download(cast_f32_to_u8_mut(&mut host), buf).map_err(err)?;
        self.par_tp_reduce(&mut host)?;
        stream.upload(buf, cast_f32_to_u8(&host)).map_err(err)
    }

    /// First layer whose cache is the first layer of this decoder's device KV pool: the start of the stage when the model is split into
    /// pipeline stages (each stage allocates cache for its own layers only), else 0.
    fn kv_base(&self) -> usize {
        self.par.as_ref().filter(|p| p.pp_size() > 1).map_or(0, |p| p.layer_range(self.layers.len()).start)
    }

    /// Whether this decoder is one rank of a parallel group (the other ranks hold the rest of the model).
    pub fn is_parallel(&self) -> bool {
        self.par.is_some()
    }

    /// Whether the model carries multimodal rotary sections (`fllm.rope.mrope_sections`).
    pub fn supports_mrope(&self) -> bool {
        self.mrope.is_some()
    }

    /// Three-axis position ids (time, height, width) for the rows of the next forward pass, or `None` for the ordinary positions. The
    /// caller clears them after the pass. Rows of text carry the same id on every axis.
    pub fn set_row_positions3(&self, positions: Option<Vec<[u32; 3]>>) {
        *self.row_positions3.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = positions;
    }

    /// DeepStack features for the next forward pass (see `row_deepstack`); the caller clears them afterwards.
    pub fn set_row_deepstack(&self, features: Option<DeepstackLevels>) {
        *self.row_deepstack.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = features.map(Arc::new);
    }

    /// Visible lengths per row for the next forward pass (see `row_visible_lengths`); the caller clears them afterwards.
    pub fn set_row_visible_lengths(&self, lengths: Option<Vec<usize>>) {
        *self.row_visible_lengths.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = lengths;
    }

    fn row_visible_lengths(&self) -> Option<Vec<usize>> {
        self.row_visible_lengths.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    fn row_deepstack(&self) -> Option<Arc<DeepstackLevels>> {
        self.row_deepstack.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// The DeepStack features after the checks of a batch of `rows` rows.
    fn checked_deepstack(&self, rows: usize) -> Result<Option<Arc<DeepstackLevels>>, String> {
        let Some(levels) = self.row_deepstack() else { return Ok(None) };
        if levels.len() > self.layers.len()
            || levels.iter().flatten().any(|(r, v)| *r >= rows || v.len() != self.cfg.hidden || v.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid DeepStack features".into());
        }
        Ok(Some(levels))
    }

    fn row_positions3(&self) -> Option<Vec<[u32; 3]>> {
        self.row_positions3.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// The batch's three-axis positions after checks: the model must have M-RoPE sections, one entry per row, ids inside the rotary tables.
    fn checked_positions3(&self, rows: usize) -> Result<Option<Vec<[u32; 3]>>, String> {
        let Some(p3) = self.row_positions3() else { return Ok(None) };
        if self.mrope.is_none() {
            return Err("multimodal positions were given to a model without M-RoPE sections".into());
        }
        let max_position = self.max_position();
        if p3.len() != rows || p3.iter().flatten().any(|&p| p as usize >= max_position) {
            return Err("invalid multimodal position ids".into());
        }
        Ok(Some(p3))
    }

    /// Per-axis rotary tables of the device path (see `MropeState`).
    fn mrope_axis_tables(&self) -> Option<&AxisTables> {
        let state = self.mrope.as_ref()?;
        let table = &self.rope[0];
        Some(state.axis_tables.get_or_init(|| {
            (0..3u8)
                .map(|axis| {
                    let (mut cos, mut sin) = (table.cos.clone(), table.sin.clone());
                    for (i, (c, s)) in cos.iter_mut().zip(sin.iter_mut()).enumerate() {
                        if state.axes[i % table.half] != axis {
                            (*c, *s) = (1.0, 0.0);
                        }
                    }
                    (Arc::new(cos), Arc::new(sin))
                })
                .collect()
        }))
    }

    fn norm(&self, x: &mut [f32], norm: &Norm) {
        match self.cfg.norm {
            NormKind::Rms => grouped_rms(x, &norm.weight, self.cfg.eps, self.groups),
            NormKind::Layer => layer_norm(x, &norm.weight, norm.bias.as_deref(), self.cfg.eps),
        }
    }

    /// Norm behind the attention / feed-forward branch (its epsilon can differ from the main one).
    fn post_norm(&self, x: &mut [f32], norm: &Norm) {
        match self.cfg.norm {
            NormKind::Rms => grouped_rms(x, &norm.weight, self.cfg.post_eps, self.groups),
            NormKind::Layer => layer_norm(x, &norm.weight, norm.bias.as_deref(), self.cfg.post_eps),
        }
    }

    /// (key, value) cache formats.
    fn kv_formats(&self) -> (crate::kv_format::KvFormat, crate::kv_format::KvFormat) {
        crate::kv_format::unpack_kind(self.kv_kind)
            .unwrap_or((crate::kv_format::KvFormat::F16, crate::kv_format::KvFormat::F16))
    }
    /// Key cache region of the layer whose cache `layer` uses: `(first word, kv heads, head width)`.
    fn key_region(&self, layer: usize) -> (usize, usize, usize) {
        let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, layer);
        (self.kvl.key_offsets[owner], self.cfg.layer_kv_heads(owner), self.cfg.layer_head_dim(owner))
    }
    /// Value cache region, see `key_region`.
    fn value_region(&self, layer: usize) -> (usize, usize, usize) {
        let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, layer);
        (self.kvl.value_offsets[owner], self.cfg.layer_kv_heads(owner), self.cfg.layer_value_dim(owner))
    }
    /// Write one slot (`kv_heads x dim` values) of the region `(offset, kv_heads, dim)`.
    fn write_cache(
        &self,
        cache: &mut [u16],
        region: (usize, usize, usize),
        slot: usize,
        row: &[f32],
        format: crate::kv_format::KvFormat,
    ) {
        let (offset, kv_heads, dim) = region;
        if format == crate::kv_format::KvFormat::Q8_0 {
            // the original q8_0 writer (also used by the unit tests below)
            let kv = kv_heads * dim;
            let group = if dim.is_multiple_of(32) { 32 } else { dim };
            let slots = self.pool_blocks * self.block_size;
            let words = format.layer_words(slots, kv_heads, dim);
            let q_words = (slots * kv).div_ceil(2);
            let scale_words = slots * (kv / group);
            let (q_cache, cache_scales) = cache[offset..offset + words].split_at_mut(q_words);
            write_q8_cache_row(q_cache, &mut cache_scales[..scale_words], slot, kv, group, row);
            return;
        }
        let layout = crate::kv_format::KvLayout::new(format, self.pool_blocks * self.block_size, kv_heads, dim);
        layout.encode_slot(&mut cache[offset..offset + layout.words], slot, row);
    }
    /// Decode one cache slot (`kv_heads x dim` values) of the region `(offset, kv_heads, dim)` into `out`.
    fn read_slot(
        &self,
        cache: &[u16],
        region: (usize, usize, usize),
        slot: usize,
        format: crate::kv_format::KvFormat,
        out: &mut [f32],
    ) {
        let (offset, kv_heads, dim) = region;
        let layout = crate::kv_format::KvLayout::new(format, self.pool_blocks * self.block_size, kv_heads, dim);
        layout.decode_slot(&cache[offset..offset + layout.words], slot, out);
    }
    /// Pick the compute device for `device` (a `--device` value, see `devices`) and load the model onto it.
    ///
    /// An explicit device that cannot be created is an error; one that cannot run this model leaves it on the CPU. With `auto` every device of the chain (best first, ending in the CPU) is
    /// tried in turn: a device that cannot be created, or that cannot run this model, is reported and skipped.
    pub fn set_device(&mut self, device: &str) -> Result<(), String> {
        let automatic = crate::devices::is_auto(device);
        let mut last_error = String::from("no usable compute device");
        let mut skipped: Option<(String, String, String)> = None;
        for (backend, index) in crate::devices::device_candidates(device)? {
            if backend == "cpu" {
                if let Some((name, kind, why)) = &skipped {
                    eprintln!("[fllm-rs] --device auto: no accelerator could take the model; running on the CPU");
                    if crate::placement::strict() {
                        return Err(crate::placement::strict_error(&format!("{name} ({kind}) could not take the model ({why})")));
                    }
                    crate::placement::note_whole_model_on_cpu(name, kind, why);
                }
                return Ok(());
            }
            match self.attach_accelerator(&backend, index) {
                Ok(()) => return Ok(()),
                Err(error) if automatic => {
                    eprintln!(
                        "[fllm-rs] --device auto: {} is not usable ({error}); trying the next device",
                        crate::devices::describe_choice(&backend, index)
                    );
                    if skipped.is_none() {
                        skipped = Some((Self::device_name(&backend, index), backend.clone(), error.clone()));
                    }
                    last_error = error;
                }
                // an NPU is experimental and often not usable (no runtime, no driver, a model it cannot take): the server must not end
                // because of it, so the model runs on the CPU and the reason is logged and shown on the Hardware page
                Err(error) if backend == "npu" && !crate::placement::strict() => {
                    let message = crate::backend::npu::status::record_fallback(&error);
                    eprintln!("[fllm-rs] --device npu: {message} (details: {error})");
                    crate::placement::note_whole_model_on_cpu(&Self::device_name(&backend, index), &backend, &message);
                    return Ok(());
                }
                // the device works but has no kernels for this model: run it on the CPU rather than refuse to start
                Err(error) if error.contains("cannot run on the") && !crate::placement::strict() => {
                    eprintln!("[fllm-rs] --device {device}: {error}; running on the CPU instead");
                    crate::placement::note_whole_model_on_cpu(&Self::device_name(&backend, index), &backend, &error);
                    return Ok(());
                }
                Err(error) if crate::placement::strict() => return Err(crate::placement::strict_error(&format!("{} could not take the model ({error})", Self::device_name(&backend, index)))),
                Err(error) => return Err(error),
            }
        }
        Err(last_error)
    }

    /// The marketing name of device `index` of `backend` (the backend id when the inventory does not know it).
    fn device_name(backend: &str, index: usize) -> String {
        crate::devices::find_entry(backend, index).map_or_else(|| backend.to_owned(), |e| e.info.name)
    }

    /// Whether an accelerator backend (not the host CPU path) runs the model.
    pub fn uses_accelerator(&self) -> bool {
        self.backend.is_some()
    }

    /// Active accelerator backend handle when running on a GPU / NPU / TPU backend.
    pub fn accelerator_backend(&self) -> Option<Arc<dyn crate::backend::Backend>> {
        self.backend.clone()
    }

    /// Work the accelerator path leaves to the host reference code: `(whole layers, feed-forward blocks of otherwise device layers)`.
    pub fn host_fallbacks(&self) -> (usize, usize) {
        self.backend_weights.as_ref().map_or((0, 0), |w| {
            (
                w.layers.iter().filter(|l| l.host_layer).count(),
                w.layers.iter().filter(|l| !l.host_layer && l.host_ffn).count(),
            )
        })
    }

    /// Create the backend `selected_backend` (number `selected_dev_id` within that backend) and move the model onto it.
    fn attach_accelerator(&mut self, selected_backend: &str, selected_dev_id: usize) -> Result<(), String> {
        if self.head.input_transform().is_some() || self.embedding.inverse.is_some() {
            // the rotations of Prism files (`prism.hadamard`) are applied by the host projections only
            return Err(format!("Prism Hadamard-rotated weights cannot run on the {selected_backend} device yet"));
        }
        crate::placement::begin_load(&Self::device_name(selected_backend, selected_dev_id), selected_backend);
        let (backend, kind_label) = open_accelerator_backend(selected_backend, selected_dev_id)?;
        let is_cuda_native = kind_label == "cuda";
        self.init_backend(backend)?;
        if is_cuda_native {
            #[cfg(feature = "cuda")]
            set_device_sampling_default(true);
            eprintln!("[fllm-rs] Unified accelerator backend enabled: cuda:{selected_dev_id}");
        } else {
            let display_backend = selected_backend.strip_prefix("wgpu-").unwrap_or(selected_backend);
            eprintln!("[fllm-rs] Unified accelerator backend enabled: {display_backend}:{selected_dev_id} ({kind_label})");
        }
        Ok(())
    }

    /// Model features `forward_backend` does not implement. The device path refuses such
    /// models instead of silently computing something else.
    fn backend_unsupported(&self, layer_norm_ok: bool, grouped_rms_norm_ok: bool) -> Vec<&'static str> {
        let cfg = &self.cfg;
        let mut missing = Vec::new();
        if matches!(cfg.norm, NormKind::Layer) && !layer_norm_ok {
            missing.push("LayerNorm");
        }
        if self.groups != 1 && !grouped_rms_norm_ok {
            missing.push("grouped RMSNorm");
        }
        missing
    }

    /// The largest position the rotary tables cover; a model without rotary embeddings (NoPE latent attention) has empty tables, and the
    /// block table bounds the positions instead.
    fn max_position(&self) -> usize {
        match self.rope[0].half {
            0 => self.stride * self.block_size,
            half => self.rope[0].cos.len() / half,
        }
    }

    /// The hyper-connection parameters of the model (Hy4, GLM-5-Next and DeepSeek-V4 have them).
    fn hc_params(&self) -> Option<HcParams> {
        if let Some(h) = self.cfg.hc.as_ref() {
            return Some(HcParams { hc_mult: h.hc_mult, eps: h.eps, iters: h.iters, magnitude: h.magnitude });
        }
        let v = self.cfg.v4.as_ref()?;
        Some(HcParams { hc_mult: v.hc_mult, eps: v.hc_eps, iters: v.hc_iters, magnitude: None })
    }

    /// Mode of the hyper-connection mixing of the blocks of this model.
    fn hc_block_mode(&self) -> Option<crate::backend::HcMode> {
        let h = self.hc_params()?;
        Some(match h.magnitude {
            Some(magnitude) => crate::backend::HcMode::Independent { magnitude },
            None => crate::backend::HcMode::Sinkhorn { iters: h.iters },
        })
    }

    /// Start of a hyper-connection block on the device: normalises the streams, mixes them down to the block input (written to `x_buf`, the
    /// residual buffer the layer's mixer or feed-forward adds its output to) and keeps the weights for `hc_leave`.
    #[allow(clippy::too_many_arguments)]
    fn hc_enter(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        weights: &DeviceHc,
        ones: &crate::backend::DeviceBuffer,
        streams: &crate::backend::DeviceBuffer,
        x_buf: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<HcBlock, String> {
        let (cfg, mode) = (&self.cfg, self.hc_block_mode().ok_or("hyper-connection mode")?);
        let h = self.hc_params().ok_or("hyper-connection configuration missing")?;
        let (hc, hidden) = (h.hc_mult, cfg.hidden);
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut flat = scratch.acquire(rows * hc * hidden * 4).map_err(err)?;
        stream.rms_norm(&mut flat, streams, ones, cfg.eps).map_err(err)?;
        let mut mixes = scratch.acquire(rows * mode.mix_width(hc) * 4).map_err(err)?;
        stream.quantized_linear(&mut mixes, &flat, &weights.mix, weights.mix.bias.as_ref()).map_err(err)?;
        scratch.recycle(flat);
        let sinkhorn = matches!(mode, crate::backend::HcMode::Sinkhorn { .. });
        let mut post = scratch.acquire(rows * hc * 4).map_err(err)?;
        let mut comb = scratch.acquire(if sinkhorn { rows * hc * hc * 4 } else { 16 }).map_err(err)?;
        stream.hc_mix(x_buf, &mut post, &mut comb, streams, Some(&mixes), Some(&weights.base), Some(&weights.scale), rows, hc, hidden, mode, h.eps).map_err(err)?;
        scratch.recycle(mixes);
        let mut base = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.copy_buffer(&mut base, x_buf).map_err(err)?;
        let comb = if sinkhorn {
            Some(comb)
        } else {
            scratch.recycle(comb);
            None
        };
        Ok(HcBlock { post, comb, base })
    }

    /// End of a hyper-connection block: `x_buf` holds the block input plus the branch output, the difference goes into the streams.
    #[allow(clippy::too_many_arguments)]
    fn hc_leave(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        streams: &mut crate::backend::DeviceBuffer,
        x_buf: &mut crate::backend::DeviceBuffer,
        block: HcBlock,
        rows: usize,
        layer: usize,
        after_ffn: bool,
    ) -> Result<(), String> {
        let hc = match (self.hc_params(), &self.cfg.qwen4) {
            (Some(h), _) => h.hc_mult,
            (_, Some(q)) => q.hc,
            _ => return Err("hyper-connection configuration missing".into()),
        };
        let err = |e: crate::backend::BackendError| e.to_string();
        let dump = std::env::var_os("FLLM_DUMP_LAYERS").is_some();
        stream.residual_add(x_buf, &block.base, -1.0).map_err(err)?;
        if dump && !after_ffn {
            let mut host = vec![0.0f32; rows * self.cfg.hidden];
            stream.download(cast_f32_to_u8_mut(&mut host), x_buf).map_err(err)?;
            dump_layer("branch", layer, &host);
        }
        stream.hc_combine(streams, &block.post, block.comb.as_ref(), x_buf, rows, hc, self.cfg.hidden).map_err(err)?;
        if dump && after_ffn {
            let mut host = vec![0.0f32; rows * hc * self.cfg.hidden];
            stream.download(cast_f32_to_u8_mut(&mut host), streams).map_err(err)?;
            dump_layer("ffn", layer, &host);
        }
        scratch.recycle(block.post);
        scratch.recycle(block.base);
        if let Some(comb) = block.comb {
            scratch.recycle(comb);
        }
        Ok(())
    }

    /// The final collapse of the streams into the residual buffer `x_buf`.
    #[allow(clippy::too_many_arguments)]
    fn hc_head(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        model: &DeviceHcModel,
        streams: &crate::backend::DeviceBuffer,
        x_buf: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        use crate::backend::HcMode;
        let h = self.hc_params().ok_or("hyper-connection configuration missing")?;
        let (hc, hidden) = (h.hc_mult, self.cfg.hidden);
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut post = scratch.acquire(rows * hc * 4).map_err(err)?;
        let mut comb = scratch.acquire(16).map_err(err)?;
        match &model.head {
            Some(head) => {
                let mut flat = scratch.acquire(rows * hc * hidden * 4).map_err(err)?;
                stream.rms_norm(&mut flat, streams, &model.ones, self.cfg.eps).map_err(err)?;
                let mut mixes = scratch.acquire(rows * hc * 4).map_err(err)?;
                stream.quantized_linear(&mut mixes, &flat, &head.mix, head.mix.bias.as_ref()).map_err(err)?;
                stream.hc_mix(x_buf, &mut post, &mut comb, streams, Some(&mixes), Some(&head.base), Some(&head.scale), rows, hc, hidden, HcMode::Head, h.eps).map_err(err)?;
                scratch.recycle(flat);
                scratch.recycle(mixes);
            }
            None => stream.hc_mix(x_buf, &mut post, &mut comb, streams, None, None, None, rows, hc, hidden, HcMode::Mean, h.eps).map_err(err)?,
        }
        scratch.recycle(post);
        scratch.recycle(comb);
        Ok(())
    }

    /// Parameters of the lightning indexer of the sparse-attention layers (`None` without one).
    fn dsa_params(&self) -> Option<crate::backend::DsaParams> {
        let ic = self.cfg.indexer.as_ref()?;
        Some(crate::backend::DsaParams {
            heads: ic.heads,
            dim: ic.dim,
            topk: ic.topk,
            stride: self.stride,
            block_size: self.block_size,
            scale: (ic.dim as f32).powf(-0.5),
            head_scale: (ic.heads as f32).powf(-0.5),
            kpool: ic.kpool.max(1),
            always_tail: ic.always_tail,
        })
    }

    /// Can the accelerator run the indexer and the sparse attention of this model? Plain indexers over the expanded MLA cache only (pooled
    /// indexers and the tail rotation of Hy4 have no device kernel); `FLLM_DSA=host` keeps the layers on the host.
    fn dsa_device_possible(&self, backend: &dyn crate::backend::Backend) -> bool {
        let (Some(ic), Some(mc), Some(params)) = (self.cfg.indexer.as_ref(), self.cfg.mla.as_ref(), self.dsa_params()) else { return false };
        if self.dsa_dense || std::env::var("FLLM_DSA").is_ok_and(|v| v.eq_ignore_ascii_case("host")) || self.mla_latent || self.cfg.kv_heads != self.cfg.heads {
            return false;
        }
        let plain = self.layers.iter().all(|l| l.indexer.as_deref().is_none_or(|ix| ix.pool.is_some() == (ic.kpool > 1)) && (l.indexer.is_none() || l.window.is_none()));
        let q_low = self.layers.iter().all(|l| l.indexer.is_none() || matches!(&l.attn, Attn::Mla(m) if m.q_a.is_some()));
        plain && q_low && backend.create_stream().is_ok_and(|s| s.supports_dsa(&params, mc.nope + mc.rope, self.kv_kind) && (!ic.rope_last || s.supports_rotate_heads()))
    }

    /// Why layer `i` cannot run on the device (`None`: it can). Such a layer is computed by the host reference code
    /// (`host_layers`) between device layers: the residual stream is downloaded, the layer runs on the CPU with the host KV
    /// cache, and the stream goes back up. `gate_ok` / `arch_ok` / `head_ok`: the stream has the attention-gate / element-wise /
    /// per-head gate and value-scale kernels.
    #[allow(clippy::too_many_arguments)]
    fn layer_host_reason(&self, _i: usize, layer: &Layer, gate_ok: bool, arch_ok: bool, head_ok: bool, value_ok: bool, conv_ok: bool, dsa_ok: bool, hc_ok: bool, rwkv_ok: bool, kda_ok: bool, mamba_ok: bool, zamba_ok: bool, q4_ok: bool) -> Option<&'static str> {
        let cfg = &self.cfg;
        if (layer.attn_norm_gate.is_some() || layer.ffn_norm_gate.is_some() || cfg.mla_q_gate) && (!self.axk2_device || self.mla_latent) {
            return Some("A.X-K2 gated norms and query gate (no device kernels)");
        }
        if layer.zaya.is_some() && !self.zaya_device {
            return Some("ZAYA convolutional attention, residual vectors and router (no device kernels for this backend or expert format, or FLLM_ZAYA_HOST=1)");
        }
        if layer.doge.is_some() && !self.doge_device {
            return Some("Doge dynamic mask attention, residual vectors and product-key experts (no device kernels for this backend, cache format or context length, or FLLM_DOGE_HOST=1)");
        }
        if cfg.v4.is_some() {
            return if self.v4_device { None } else { Some("DeepSeek-V4 hyper-connections and compressed attention (the backend has no kernels for them, or FLLM_V4=host)") };
        }
        if cfg.inkling.is_some() && !self.ink_device {
            // the host pass of this model is a pass of its own over all layers: one layer that needs it sends them all there
            return Some("Inkling convolutions and relative position bias (no kernels for this backend or shape, or FLLM_INKLING=host)");
        }
        if cfg.inkling2.is_some() {
            return if self.ink2_device {
                None
            } else {
                Some("Inkling 2 convolutions, relative position bias and grouped experts (no kernels for this backend or shape, or FLLM_INKLING=host)")
            };
        }
        if cfg.minimax3.is_some() && !self.m3_run {
            // the host pass of this model is a pass of its own over all layers: one layer that needs it sends them all there
            return Some("MiniMax-M3 block-sparse attention (no kernels for this backend or shape, FLLM_M3=host, or an indexer narrower than the rotary part)");
        }
        if cfg.hc.is_some() && !hc_ok {
            return Some("hyper-connections (the backend has no kernels for them, or FLLM_HC=host)");
        }
        if cfg.attn_res.is_some() && !self.attn_res_device {
            return Some("attention residual blocks (no kernels for this backend, or FLLM_ATTN_RES_HOST=1)");
        }
        if cfg.qwen4.is_some() && !q4_ok {
            return Some("Qwen3.8-Flash-Next streams, n-gram embeddings and token indexer (the backend has no kernels for them, or FLLM_QWEN4=host)");
        }
        // the device pass has no kernels for the Gemma 3n / Gemma 4 extras. They carry state from layer to layer (per-layer inputs,
        // AltUp streams) that only the host pass keeps, so one such layer sends every layer to the host.
        if let Some(gap) = std::iter::once(layer).chain(&self.layers).find_map(|l| l.gemma.as_ref().and_then(|g| g.device_gap())) {
            return Some(gap);
        }
        if layer.parallel.is_some() && !(mamba_ok && layer.post_attn_norm.is_none() && matches!(layer.attn, Attn::Std { .. })) {
            // without the Mamba-2 kernels (or with a norm behind the summed branches) the layer is computed by the host reference code
            return Some("a Mamba-2 branch next to the attention");
        }
        if layer.zamba.is_some() && !zamba_ok {
            return Some("a shared transformer block in front of the Mamba-2 mixer");
        }
        if layer.attn_res_gate.is_some() || layer.ffn_res_gate.is_some() {
            return Some("Ergo residual gate (branch/residual weighting runs on the host)");
        }
        match &layer.attn {
            Attn::Std { .. } if layer.diff.is_some() && !self.diff_device => Some("differential attention (no device kernel for this backend, or FLLM_DIFF_HOST=1)"),
            Attn::Std { .. } if layer.moa.as_ref().is_some_and(|m| !self.moa_device || !Self::moa_experts_ok(m, self.cfg.hidden)) => {
                Some("a mixture of attention heads (needs quantized experts, the device MoE path, or FLLM_MOA_HOST is set)")
            }
            Attn::Std { .. } => {
                // the element-wise gate kernels would read a gate with one value per head (Laguna, Step-3.5) as garbage: that gate and
                // the value scale of MiMo-V2 have their own device operations (`head_gate_mul`, `scale_inplace`)
                if layer.gate_per_head && !head_ok {
                    return Some("a per-head attention output gate");
                }
                if cfg.value_scale != 1.0 && !(head_ok && value_ok) {
                    return Some("a value scale");
                }
                // routed value experts (MoVA) are computed by the host reference inside an otherwise device layer
                let gated = layer.output_gate || (layer.attn_gate.is_some() && !layer.gate_per_head);
                if gated && (!arch_ok || !gate_ok) {
                    return Some("an attention output gate");
                }
                if cfg.qkv_clip.is_some() && !arch_ok {
                    return Some("QKV clipping");
                }
                None
            }
            // the time-mix and channel-mix blocks run on the device when the stream has the RWKV operations for the shape
            Attn::Rwkv(_) if rwkv_ok => None,
            Attn::Rwkv(_) => Some("an RWKV time-mix / channel-mix layer (no device operations for this backend or shape)"),
            // Recurrent mixers keep their state on the host (or in their own device buffers) and handle the residual add themselves.
            Attn::Linear(_) | Attn::Mamba(_) | Attn::Mamba1(_) => {
                if cfg.parallel_residual {
                    Some("parallel residual with a recurrent mixer")
                } else {
                    None
                }
            }
            Attn::None => None,
            Attn::Kda(_) => {
                if kda_ok && !cfg.parallel_residual {
                    None
                } else {
                    Some("Kimi Delta Attention (no device operations for this backend or shape)")
                }
            }
            Attn::Mla(_) => {
                if layer.attn_gate.is_some() {
                    // the gate projection is computed from the normed input like the separate gates of the standard layers; the product with the
                    // attention output is the element-wise sigmoid gate (`sigmoid_gate_mul`) or the per-head gate (`head_gate_mul`)
                    let device_gate = if layer.gate_per_head { head_ok } else { gate_ok && matches!(cfg.attn_gate, crate::config::AttnGate::Sigmoid) };
                    if !device_gate {
                        return Some("a latent attention output gate");
                    }
                }
                if (layer.indexer.is_some() || layer.dsa_shared) && !self.dsa_dense && !dsa_ok {
                    if self.dsa_exact_on_device {
                        return Some("the sparse-attention indexer (host: FLLM_DSA=host, or no indexer kernels for this backend, shape or cache format)");
                    }
                    static NOTE: std::sync::Once = std::sync::Once::new();
                    NOTE.call_once(|| {
                        eprintln!(
                            "[fllm-rs] this model has a sparse-attention indexer; the device layers attend to every token, which equals the sparse result up to {} tokens of context. FLLM_DSA=exact runs those layers on the host instead",
                            cfg.indexer.as_ref().map_or(0, |i| i.topk)
                        );
                    });
                }
                if arch_ok && cfg.mla.is_some() && (cfg.kv_heads == cfg.heads || self.mla_latent) && !cfg.parallel_residual {
                    None
                } else {
                    Some("multi-head latent attention")
                }
            }
            Attn::Rglru(_) => None,
            Attn::Xlstm(_) => None,
            Attn::ShortConv(_) => {
                if conv_ok && !cfg.parallel_residual {
                    None
                } else {
                    Some("the ShortConv mixer")
                }
            }
        }
    }

    /// Why the feed-forward of `layer` has to use the host reference code although the mixer runs on the device.
    fn ffn_host_reason(&self, layer_idx: usize, layer: &Layer, arch_ok: bool, clamp_ok: bool) -> Option<&'static str> {
        let cfg = &self.cfg;
        if layer.ffn_res_gate.is_some() {
            return Some("Ergo feed-forward residual gate");
        }
        if layer.ffn_bias.is_some() && !(self.moa_device && self.cfg.moe.is_some()) {
            return Some("a bias behind the sum of the experts");
        }
        let native = |a: Activation| matches!(a, Activation::Silu | Activation::GeluTanh) || arch_ok;
        // the clamped SwiGLU (Hy4, GLM-5-Next, Step-3.7) and SiTU (Kimi K3) need clamp kernels; earlier unclamped layers run natively
        if !clamp_ok
            && (cfg.situ.is_some() || cfg.moe.as_ref().is_some_and(|m| m.routed_clamp(layer_idx).is_some() || m.shared_clamp(layer_idx).is_some()))
            && matches!(layer.ffn, Ffn::Moe(_) | Ffn::Gated { .. })
        {
            return Some("a clamped SwiGLU or SiTU activation (the backend has no kernel for it)");
        }
        match &layer.ffn {
            // the all-to-all combine of expert parallelism exchanges tokens between the ranks on the host (the other combines run the
            // experts on the device and add the partial results of the group)
            Ffn::Moe(_) if self.par.as_ref().is_some_and(|p| p.tp_size() > 1 && p.cfg.expert_parallel && p.cfg.ep_dispatch == crate::parallel::EpDispatch::AllToAll) => {
                Some("all-to-all expert dispatch of a tensor-parallel group")
            }
            Ffn::Moe(moe) => {
                if moe.post_expert_norm.is_some() || moe.shared_norm.is_some() {
                    Some("per-expert or shared-expert output RMS norm (Ergo)")
                } else if (moe.latent.is_some() || cfg.moe.as_ref().is_some_and(|m| m.latent.is_some())) && !self.latent_device {
                    Some("latent-space expert projections")
                } else {
                    None
                }
            }
            Ffn::Plain { .. } => {
                if layer.xielu.is_some() {
                    if self.xielu_device { None } else { Some("the xIELU activation") }
                } else if !arch_ok || !native(cfg.activation) {
                    Some("an activation without a device kernel")
                } else {
                    None
                }
            }
            Ffn::Gated { .. } => {
                if native(cfg.activation) {
                    None
                } else {
                    Some("an activation without a device kernel")
                }
            }
            Ffn::None => None,
        }
    }

    /// The output projection of NVFP4/BF16/F16 checkpoints is a single 0.5-1 GB matrix that is read for every
    /// generated token. Storing it as Q6_K (what llama.cpp uses for the output tensor of its Q4_K_M files) cuts
    /// that traffic by 60 %; set `FLLM_HEAD_FULL=1` to keep the original precision.
    fn upload_head(
        &self,
        backend: &dyn crate::backend::Backend,
        plain: impl Fn(&Linear) -> Result<crate::backend::DeviceWeight, String>,
    ) -> Result<crate::backend::DeviceWeight, String> {
        use crate::backend::QuantType;
        let head = &self.head;
        let (rows, cols) = (head.rows, head.cols);
        let float_bytes = match head.packed_weights() {
            None => Some(4usize),
            Some((0, _)) => Some(4),
            Some((1 | 30, _)) => Some(2),
            Some(_) => None,
        };
        let eligible = float_bytes.is_some()
            && rows * cols >= 100_000_000
            && cols.is_multiple_of(256)
            && std::env::var_os("FLLM_HEAD_FULL").is_none()
            && backend.capabilities().supported_quants.contains(&QuantType::Q6_K);
        let Some(width) = float_bytes.filter(|_| eligible) else {
            return plain(head);
        };
        let mut out = Vec::with_capacity(rows * cols / 256 * 210);
        let step = 2048;
        for first in (0..rows).step_by(step) {
            let n = step.min(rows - first);
            let values: Vec<f32> = match head.packed_weights() {
                Some((kind, bytes)) => crate::compute::dequantize(
                    &bytes[first * cols * width..(first + n) * cols * width],
                    kind,
                    n * cols,
                )?,
                None => head.weight.data[first * cols..(first + n) * cols].to_vec(),
            };
            for row in values.chunks_exact(cols) {
                fllm_checkpoint::quantize_row(fllm_checkpoint::QType::Q6K, row, &mut out);
            }
        }
        eprintln!("[fllm-rs] output projection stored as Q6_K on the device (set FLLM_HEAD_FULL=1 to keep full precision)");
        backend
            .upload_weight("output_head", &out, QuantType::Q6_K, rows, cols, head.bias.as_deref())
            .map_err(|e| e.to_string())
    }

    /// First reason the narrow-activation pipeline cannot run this model (`act_dtype::eligibility`).
    fn narrow_blocker(&self, backend: &dyn crate::backend::Backend, layer_reasons: &[Option<&'static str>]) -> Option<&'static str> {
        use crate::backend::act_dtype::{eligibility, ModelShape};
        let cfg = &self.cfg;
        if self.par.is_some() {
            // the stages of a parallel group hand each other FP32 activations through host memory
            return Some("tensor / pipeline parallel stages");
        }
        let moe_ok = backend.moe_device_available()
            && !std::env::var_os("FLLM_MOE_DEVICE").is_some_and(|v| v == "0")
            && self.layers.iter().all(|l| match &l.ffn {
                Ffn::Moe(m) => !l.takes_shortcut && l.shortcut.is_none() && self.device_routing_ok(m, true),
                _ => true,
            });
        let shape = ModelShape {
            all_layers_standard_attention: self.layers.iter().all(|l| matches!(l.attn, Attn::Std { .. } | Attn::ShortConv(_))),
            host_layers: layer_reasons.iter().any(Option::is_some)
                || self.layers.iter().enumerate().any(|(i, l)| l.value_moe.is_some() || self.ffn_host_reason(i, l, true, true).is_some())
                || FFN_HOST_FROM.lock().ok().and_then(|slot| *slot).is_some_and(|(layers, _)| layers == self.layers.len()),
            moe: self.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe(_))) && !moe_ok,
            mla: cfg.mla.is_some(),
            gated_attention: self.layers.iter().any(|l| l.output_gate || (l.attn_gate.is_some() && !l.gate_per_head)),
            qkv_clip: cfg.qkv_clip.is_some(),
            parallel_residual: cfg.parallel_residual,
            layer_norm: !matches!(cfg.norm, NormKind::Rms) || self.layers.iter().any(|l| l.q_norm_bias.is_some() || l.k_norm_bias.is_some()),
            mtp: self.mtp.is_some(),
            recurrent: false,
        };
        eligibility(&shape)
            .or_else(|| self.layers.iter().any(|l| l.xielu.is_some()).then_some("xIELU activation"))
            .or_else(|| self.layers.iter().any(|l| matches!(&l.ffn, Ffn::Moe(m) if m.latent.is_some())).then_some("latent-space experts"))
            .or_else(|| (self.groups > 1).then_some("grouped RMS norm"))
            // the clamped activations of a dense layer or a shared expert have FP32 kernels only (routed experts run in FP32 on a narrow stream)
            .or_else(|| {
                self.layers
                    .iter()
                    .enumerate()
                    .any(|(i, l)| {
                        matches!(self.dense_glu_mode(i), Some(GluMode::Clamped(_) | GluMode::SwigluOai(..)))
                            && match &l.ffn {
                                Ffn::Moe(m) => m.shared.is_some(),
                                Ffn::Gated { .. } => true,
                                _ => false,
                            }
                    })
                    .then_some("clamped gated activation")
            })
    }

    /// `FLLM_ACT_DTYPE`: decide the activation type of the device pipeline and tell the backend before any weight is uploaded (BF16 needs BF16 scales
    /// for the 4-bit GEMMs). The default is f32, which leaves everything as it was.
    fn choose_activation_dtype(&self, backend: &dyn crate::backend::Backend, layer_reasons: &[Option<&'static str>]) -> crate::backend::act_dtype::ActDtype {
        use crate::backend::act_dtype::{decide, request_from_env, ActDtype, ModelFacts};
        let supports_q8_marlin = backend.capabilities().supports_quant(crate::backend::QuantType::Other(0x8000_0018));
        let marlin_weights = self.layers.iter().any(|l| {
            matches!(&l.attn, Attn::Std { q, .. } if q.packed_weights().is_some_and(|(kind, _)| {
                let qt = crate::backend::QuantType::from_gguf_type_id(kind);
                qt.q4z_group().is_some_and(|g| g != 16)
                    || qt.q8z_marlin_group().is_some()
                    || (supports_q8_marlin && (qt == crate::backend::QuantType::Q8_0 || qt.q8z_group().is_some()))
            }))
        });
        // dense 16-bit projections of one type in every attention/shortconv layer
        let mut dense_kinds = std::collections::HashSet::new();
        for layer in &self.layers {
            match &layer.attn {
                Attn::Std { q, .. } => {
                    dense_kinds.insert(q.packed_weights().map(|(kind, _)| kind));
                }
                Attn::ShortConv(c) => {
                    dense_kinds.insert(c.input.packed_weights().map(|(kind, _)| kind));
                }
                _ => {}
            }
        }
        let dense_dtype = match (dense_kinds.len(), dense_kinds.iter().next().copied().flatten()) {
            (1, Some(30)) => Some(ActDtype::Bf16),
            (1, Some(1)) => Some(ActDtype::F16),
            _ => None,
        };
        let facts = ModelFacts { arch: self.cfg.arch.clone(), source_bf16: self.act_source_bf16, blocker: self.narrow_blocker(backend, layer_reasons), marlin_weights, dense_dtype };
        let req = request_from_env();
        let decision = decide(req, &facts);
        let mut dtype = decision.dtype;
        if let Some(note) = &decision.note {
            eprintln!("[fllm-rs] {note}");
        }
        if dtype.is_narrow() && !backend.set_activation_dtype(dtype) {
            let try_f16 = dtype == ActDtype::Bf16
                && matches!(req, crate::backend::act_dtype::ActRequest::Auto | crate::backend::act_dtype::ActRequest::Default)
                && dense_dtype == Some(ActDtype::Bf16)
                && !crate::backend::act_dtype::overflow_prone(&self.cfg.arch)
                && !std::env::var("FLLM_BF16_AS_F16").is_ok_and(|v| v.trim() == "0")
                && backend.set_activation_dtype(ActDtype::F16);
            if try_f16 {
                dtype = ActDtype::F16;
            } else {
                eprintln!("[fllm-rs] {} does not support {dtype} activations on this device; activations stay f32", backend.name());
                dtype = ActDtype::F32;
            }
        }
        if !dtype.is_narrow() {
            backend.set_activation_dtype(ActDtype::F32);
        } else {
            eprintln!("[fllm-rs] activations on the device: {dtype} (FLLM_ACT_DTYPE; sums, residual adds and rotations still run in f32 registers)");
        }
        dtype
    }

    /// Ask for host-resident KV (`--kv-resident`) before attaching a device.
    pub fn set_kv_resident(&mut self, request: crate::kv_resident::KvResidentRequest) -> Result<(), String> {
        if self.backend.is_some() || self.backend_stream.is_some() {
            return Err("--kv-resident must be set before the decoder attaches a device (attach_accelerator calls init_backend inside load)".into());
        }
        self.kv_resident_request = request;
        Ok(())
    }

    /// Typed planner verdict for `auto`: whether the complete KV fits beside
    /// the weights on the device. Set by the server before attach.
    pub fn set_kv_resident_complete_fits(&mut self, fits: bool) {
        self.kv_resident_complete_fits = fits;
    }

    /// Whether host-resident KV is active (window pool allocated).
    pub fn kv_resident_active(&self) -> bool {
        self.kv_resident.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Whether the window pool is active (locked check for the graph gate).
    fn kv_resident_on(&self) -> bool {
        self.kv_resident_active()
    }

    /// Test-only handle to the resident state (host-copy comparisons).
    #[cfg(test)]
    pub(crate) fn kv_resident_lock_for_test(&self) -> std::sync::MutexGuard<'_, Option<crate::kv_resident::KvResidentState>> {
        self.kv_resident.lock().unwrap()
    }

    /// Test-only: bytes of one window block of one layer (keys then
    /// values, block pieces), for host-copy comparison.
    #[cfg(test)]
    pub(crate) fn kv_resident_window_block_bytes(&self, layer: usize, window_block: usize) -> Result<Vec<u8>, String> {
        let kv = self.backend_kv.as_ref().ok_or("no device KV in test helper")?;
        let mut stream = self.backend_stream.as_ref().ok_or("no stream in test helper")?.lock().map_err(|_| "stream lock poisoned".to_string())?;
        let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, layer);
        let (fmt_k, fmt_v) = self.kv_formats();
        let heads = self.cfg.layer_kv_heads(owner);
        let kd = self.cfg.layer_head_dim(owner);
        let vd = self.cfg.layer_value_dim(owner);
        let win_slots = {
            let guard = self.kv_resident.lock().map_err(|_| "kv-resident lock poisoned".to_string())?;
            let st = guard.as_ref().ok_or("no resident state in test helper")?;
            st.win_slots()
        };
        let mut out = Vec::new();
        for (pool, fmt, dim) in [(&kv.key_pool, fmt_k, kd), (&kv.value_pool, fmt_v, vd)] {
            let layout = crate::kv_format::KvLayout::new(fmt, win_slots, heads, dim);
            let regions = layout.block_regions(self.block_size).ok_or("block regions missing")?;
            let layer_off = if std::ptr::eq(pool, &kv.key_pool) { kv.layer_key_offset(owner) } else { kv.layer_value_offset(owner) };
            for &(offset, words) in &regions {
                let start = layer_off + offset + window_block * words;
                let part = pool.slice(start * 2, words * 2).map_err(|e| e.to_string())?;
                let mut bytes = vec![0u8; words * 2];
                stream.download(&mut bytes, &part).map_err(|e| e.to_string())?;
                out.extend_from_slice(&bytes);
            }
        }
        Ok(out)
    }

    /// (hits, misses, bytes copied, evictions, calls, overflows) of the window.
    pub fn kv_resident_counters(&self) -> Option<(u64, u64, u64, u64, u64, u64)> {
        let guard = self.kv_resident.lock().ok()?;
        guard.as_ref().map(|st| {
            st.maps.iter().fold((0u64, 0u64, 0u64, 0u64, 0u64, 0u64), |(h, m, b, e, c, o), mp| {
                let (h2, m2, b2, e2, c2, o2) = mp.counters.snapshot();
                (h + h2, m + m2, b + b2, e + e2, c + c2, o + o2)
            })
        })
    }

    /// (hits, misses, bytes copied, evictions, calls, overflows, resident blocks, window blocks)
    pub fn kv_resident_stats(&self) -> Option<KvResidentStats> {
        let guard = self.kv_resident.lock().ok()?;
        let st = guard.as_ref()?;
        let (h, m, b, e, c, o) = st.maps.iter().fold((0u64, 0u64, 0u64, 0u64, 0u64, 0u64), |(h, m, b, e, c, o), mp| {
            let (h2, m2, b2, e2, c2, o2) = mp.counters.snapshot();
            (h + h2, m + m2, b + b2, e + e2, c + c2, o + o2)
        });
        let resident: usize = st.maps.iter().map(|mp| mp.resident_blocks()).sum();
        let window = st.maps.first().map(|mp| mp.window_blocks()).unwrap_or(0);
        Some(KvResidentStats { hits: h, misses: m, bytes_copied: b, evictions: e, calls: c, overflows: o, resident, window, sync_downloads: st.sync_downloads, sync_uploads: st.sync_uploads, row_group_splits: st.row_group_splits })
    }

    /// Indexer flags per layer for the qualifier (Qwen4 keeps its indexers
    /// outside `ModelConfig`).
    fn kv_resident_indexer_flags(&self) -> Vec<bool> {
        let mut flags = vec![false; self.cfg.kv_layers()];
        if let Some(q4) = &self.qwen4 {
            for (i, has) in q4.indexer_layers().iter().enumerate() {
                if *has {
                    if let Some(f) = flags.get_mut(i) {
                        *f = true;
                    }
                }
            }
        }
        for (i, l) in self.layers.iter().enumerate() {
            if l.indexer.is_some() || l.dsa_shared {
                if let Some(f) = flags.get_mut(i) {
                    *f = true;
                }
            }
        }
        flags
    }

    pub fn init_backend(
        &mut self,
        backend: Arc<dyn crate::backend::Backend>,
    ) -> Result<(), String> {
        if self.par.is_some() && (self.ple.is_some() || self.altup.is_some() || self.mtp.is_some() || self.mla_latent) {
            return Err(format!(
                "{} cannot run on the {} backend as a pipeline stage: its per-layer inputs depend on the embeddings of the first stage",
                self.cfg.arch,
                backend.name()
            ));
        }
        let (gate_ok, arch_ok, head_ok, value_ok) = backend
            .create_stream()
            .map(|s| (s.supports_attention_gate(), s.supports_arch_ops(), s.supports_head_gate(), s.supports_value_scale()))
            .unwrap_or((false, false, false, false));
        // The hot-expert slot check (`moe_slots_ok`) and the staging conversion read the backend
        // before the upload finishes; publish it now (it is replaced by the same Arc below).
        *self.gpu_stage.backend.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&backend));
        self.backend = Some(Arc::clone(&backend));
        let caps = backend.capabilities();
        // the lightning indexer and the sparse attention on the device: plain indexers only (no pooling, no tail rotation), the expanded MLA cache
        let dsa_ok = self.dsa_device_possible(&*backend);
        self.dsa_device = dsa_ok && self.cfg.indexer.is_some();
        // MiniMax-M3: the block indexer and the attention over the selected blocks (f16 cache, the indexer queries rotate like the attention heads)
        let (m3_run, m3_device) = match self.cfg.minimax3.as_ref() {
            Some(mc) => {
                let host = std::env::var("FLLM_M3").is_ok_and(|v| v.eq_ignore_ascii_case("host"));
                let params = self.block_sparse_params(mc);
                let supported = !host
                    && self.par.is_none()
                    && mc.idx_dim >= mc.rot
                    && backend.create_stream().is_ok_and(|s| s.supports_block_sparse(&params, self.cfg.heads, mc.kv_heads, mc.head_dim, self.kv_kind));
                // FLLM_DSA=dense: every sparse layer attends to all keys (the plain device attention)
                (!host && self.par.is_none() && (self.dsa_dense || supported), supported && !self.dsa_dense)
            }
            None => (false, false),
        };
        self.m3_run = m3_run;
        self.m3_device = m3_device;
        self.ink_device = self.cfg.inkling.is_some() && self.ink_device_possible(&*backend);
        self.ink2_device = self.cfg.inkling2.is_some() && self.ink2_device_possible(&*backend);
        self.xielu_device = backend.create_stream().is_ok_and(|s| s.supports_xielu()) && !std::env::var_os("FLLM_XIELU_HOST").is_some();
        self.attn_res_device = self.cfg.inkling2.is_none()
            && self.cfg.attn_res.is_some_and(|block| {
            self.layers.len() / block.max(1) < 62
                && self.cfg.hidden > 0
                && backend.create_stream().is_ok_and(|s| s.supports_arch_ops() && s.supports_copy_columns())
                && std::env::var_os("FLLM_ATTN_RES_HOST").is_none()
        });
        self.moa_device = backend.create_stream().is_ok_and(|s| s.supports_arch_ops())
            && backend.moe_device_available()
            && !std::env::var_os("FLLM_MOA_HOST").is_some();
        self.zaya_device = self.zaya_shape().is_some_and(|shape| backend.create_stream().is_ok_and(|s| s.supports_zaya(&shape) && s.supports_arch_ops()))
            && backend.moe_device_available()
            && self.zaya_experts_ok()
            && !std::env::var_os("FLLM_ZAYA_HOST").is_some();
        self.doge_device = self.kv_kind == 1
            && matches!(self.cfg.activation, Activation::Silu | Activation::GeluTanh)
            && self.cfg.doge.as_ref().is_some_and(|d| d.experts == 0 || ((d.experts as f64).sqrt().floor() as usize <= 128 && d.top_k <= 16))
            && backend.create_stream().is_ok_and(|s| s.supports_doge(self.stride * self.block_size))
            && !std::env::var_os("FLLM_DOGE_HOST").is_some();
        self.axk2_device = backend.create_stream().is_ok_and(|s| s.supports_attention_gate() && s.supports_arch_ops() && s.supports_take_columns()) && !std::env::var_os("FLLM_AXK2_HOST").is_some();
        self.diff_device = backend.create_stream().is_ok_and(|s| s.supports_diff_attn()) && !std::env::var_os("FLLM_DIFF_HOST").is_some();
        // checked on a Tesla T4 against the host (`nemotron_h_latent_wide`, Q8_0 and Q4_0: the same distance from the CPU as the host path). Still opt-in: a layer whose experts
        // cannot take the device path (unquantised, widths not a multiple of 32) is a load error here instead of a host layer. FLLM_LATENT=device
        self.latent_device = backend.moe_device_available()
            && !std::env::var_os("FLLM_MOE_DEVICE").is_some_and(|v| v == "0")
            && std::env::var("FLLM_LATENT").is_ok_and(|v| v.eq_ignore_ascii_case("device"));
        // hyper-connections on the device: the streams get their own buffer and the mixing runs in two small kernels per block; the layers' own
        // mixers and feed-forwards are the ordinary device ones (a branch output is the difference of the residual buffer before and after)
        let clamp_ok = backend.create_stream().is_ok_and(|s| s.supports_glu_clamped());
        let hc_ok = self.hc.is_some()
            && self.cfg.residual_scale == 1.0
            && self.par.is_none()
            && !std::env::var("FLLM_HC").is_ok_and(|v| v.eq_ignore_ascii_case("host"))
            && self.cfg.hc.as_ref().is_some_and(|h| backend.create_stream().is_ok_and(|s| s.supports_hc(h.hc_mult)))
            && self.layers.iter().all(|l| l.post_attn_norm.is_none() && l.post_ffn_norm.is_none() && !matches!(l.ffn, Ffn::None));
        self.hc_device = hc_ok;
        self.v4_device = self.v4_device_possible(&*backend, clamp_ok);
        if self.v4_device {
            self.hc_device = true;
        }
        // Qwen3.8-Flash-Next: gated streams, n-gram embeddings and the token indexer on the device (the layers are the ordinary delta / attention / MoE ones)
        let q4_ok = self.qwen4_device_possible(&*backend);
        self.q4_device = q4_ok;
        let mut missing = self.backend_unsupported(caps.supports_layer_norm, caps.supports_grouped_rms_norm);
        // Layers without device kernels run on the host between the device layers (`host_layers`); a model in which no layer can
        // use the device gains nothing from it.
        // the short convolution keeps its history in a device state buffer, like the other recurrent mixers (one kind per model)
        let conv_ok = self.cfg.shortconv.as_ref().is_some_and(|sc| {
            self.delta_shape().is_none()
                && self.mamba_shape().is_none()
                && backend.create_stream().map(|st| st.supports_shortconv(self.cfg.hidden, sc.kernel)).unwrap_or(false)
                && std::env::var_os("FLLM_SHORTCONV_HOST").is_none()
        });
        // RWKV keeps the WKV matrices and the two token-shift vectors in a device state buffer (one kind of recurrent layer per model)
        let rwkv_ok = self.rwkv_shape().is_some_and(|s| {
            backend.create_stream().map(|st| st.supports_rwkv(&s)).unwrap_or(false) && std::env::var_os("FLLM_RWKV_HOST").is_none()
        });
        // Kimi Delta Attention likewise (Kimi-Linear, Ling-3.0): its state sits in a device buffer next to the latent attention's KV cache
        let kda_ok = self.kda_shape().is_some_and(|s| {
            backend.create_stream().map(|st| st.supports_kda(&s)).unwrap_or(false) && std::env::var_os("FLLM_KDA_HOST").is_none()
        });
        // Mamba-2 mixers, also the branch next to the attention of Falcon-H1: the state sits in a device buffer, which excludes DeltaNet layers on the device
        let mamba_ok = self.mamba_shape().is_some_and(|s| {
            self.delta_shape().is_none()
                && backend.create_stream().map(|st| st.supports_mamba2(&s)).unwrap_or(false)
                && std::env::var_os("FLLM_MAMBA_HOST").is_none()
        });
        // Zamba2's shared transformer blocks: attention with the model's KV cache on the device, in front of the device Mamba-2 mixers
        let zamba_ok = mamba_ok
            && self.cfg.hybrid.zamba.is_some()
            && backend.create_stream().map(|st| st.supports_copy_columns()).unwrap_or(false)
            && std::env::var_os("FLLM_ZAMBA_HOST").is_none();
        // FLLM_HOST_LAYERS=all|3,4,5 forces layers onto the host (debugging: the output must match `--device cpu`)
        let forced = std::env::var("FLLM_HOST_LAYERS").ok();
        let stage = self.stage_range();
        let mut layer_reasons: Vec<Option<&'static str>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                // layers of another pipeline stage are placeholders: nothing to decide for them
                if !stage.contains(&i) {
                    return None;
                }
                let on = forced
                    .as_deref()
                    .is_some_and(|f| f == "all" || f.split(',').any(|n| n.trim().parse::<usize>().is_ok_and(|n| n == i)));
                if on {
                    Some("forced by FLLM_HOST_LAYERS")
                } else {
                    self.layer_host_reason(i, l, gate_ok, arch_ok, head_ok, value_ok, conv_ok, dsa_ok, hc_ok, rwkv_ok, kda_ok, mamba_ok, zamba_ok, q4_ok)
                }
            })
            .collect();
        // LongCat-Flash: the shortcut experts of a layer join the stream after the layer that follows. The pending result lives in the pass over the
        // layers (device or host), so the model runs completely on one side; the shortcut MoE itself is computed by the host reference code
        // (routing with zero experts has no device kernel) between the device layers.
        if self.layers.iter().any(|l| l.shortcut.is_some() || l.takes_shortcut) && layer_reasons.iter().any(Option::is_some) {
            layer_reasons.iter_mut().for_each(|r| *r = Some("shortcut experts across layers (a layer of the model has no device kernels)"));
        }
        // the residual streams exist on one side only: a model with hyper-connections runs completely on the device or completely on the host
        if hc_ok && layer_reasons.iter().any(Option::is_some) {
            self.hc_device = false;
            if let Some(first) = layer_reasons.iter().flatten().next() {
                eprintln!("[fllm-rs] hyper-connections stay on the host: a layer of this model needs the host ({first})");
            }
            layer_reasons.iter_mut().for_each(|r| *r = Some("hyper-connections (a layer of the model has no device kernels)"));
        }
        // DeepSeek-V4 likewise: its streams, attention states and the experts of a layer exist on one side only
        if self.v4_device && layer_reasons.iter().any(Option::is_some) {
            self.v4_device = false;
            self.hc_device = false;
            layer_reasons.iter_mut().for_each(|r| *r = Some("DeepSeek-V4 (a layer of the model has no device kernels)"));
        }
        // likewise the streams of Qwen3.8-Flash-Next
        if q4_ok && layer_reasons.iter().any(Option::is_some) {
            self.q4_device = false;
            if let Some(first) = layer_reasons.iter().flatten().next() {
                eprintln!("[fllm-rs] Qwen3.8-Flash-Next stays on the host: a layer of this model needs the host ({first})");
            }
            layer_reasons.iter_mut().for_each(|r| *r = Some("Qwen3.8-Flash-Next streams (a layer of the model has no device kernels)"));
        }
        if self.mla_latent {
            self.check_latent_mla(&*backend, &layer_reasons)?;
        }
        if forced.is_none() && missing.is_empty() && !layer_reasons.is_empty() && layer_reasons.iter().all(Option::is_some) {
            for r in layer_reasons.iter().flatten() {
                if !missing.contains(r) {
                    missing.push(r);
                }
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "{} cannot run on the {} backend yet ({}); use --device cpu",
                self.cfg.arch,
                backend.name(),
                missing.join(", ")
            ));
        }
        let act_dtype = self.choose_activation_dtype(&*backend, &layer_reasons);
        let merge_on = merge_proj_requested(act_dtype.is_narrow(), backend.supports_merged_projections());
        let stream = backend.create_stream().map_err(|e| e.to_string())?;
        let staged = self.par.as_ref().is_some_and(|p| p.pp_size() > 1);
        let (kv_layers, kv_layout, kv_geoms) = if staged {
            // the cache of this stage's layers only, numbered from 0 (`kv_base`)
            (stage.len(), self.kvl.stage(stage.clone()), self.cfg.layer_geoms.as_ref().map(|g| g[stage.clone()].to_vec()))
        } else {
            (self.cfg.kv_layers(), self.kvl.clone(), self.cfg.layer_geoms.clone())
        };
        // Host-resident KV (`--kv-resident`): the device pool becomes the window
        // and the complete copy lives in host RAM. Explicit requests are errors
        // with the reason; auto stays off with the reason printed.
        let kv_resident_plan = match self.kv_resident_request {
            crate::kv_resident::KvResidentRequest::Off => None,
            request => {
                if self.par.is_some() {
                    if request == crate::kv_resident::KvResidentRequest::Auto {
                        eprintln!("[fllm-rs] --kv-resident auto stays off: parallel placement: each stage would need its own residency map and host copy");
                        None
                    } else {
                        return Err("--kv-resident: parallel placement: each stage would need its own residency map and host copy".into());
                    }
                } else {
                let flags = self.kv_resident_indexer_flags();
                // A KV layer the backend cannot run goes through the host
                // reference (caller KV arrays), not the resident window.
                // Refuse (explicit) / stay off (auto) instead of engaging a
                // window no attention reads. This covers the Qwen4 family
                // on backends without its stream kernels (e.g. the CPU
                // stand-in): resident mode needs the device Qwen4 path.
                let host_kv_layer = (0..self.cfg.kv_layers()).find(|&l| {
                    let phys = l % self.layers.len().max(1);
                    layer_reasons.get(phys).is_some_and(|r| r.is_some())
                });
                let refusal = if let Some(l) = host_kv_layer {
                    Err(format!("layer {l} runs on the host on this backend ({}): resident KV needs the device attention path for every KV layer", layer_reasons[l % self.layers.len().max(1)].unwrap_or("no device kernels")))
                } else if !backend.reads_visible_blocks_only() {
                    Err(crate::kv_resident::unchecked_backend(backend.name()))
                } else {
                    crate::kv_resident::refusal_reason(
                        &self.cfg,
                        &flags,
                        self.mla_latent,
                        self.par.is_some(),
                        self.dsa_dense,
                    )
                };
                match &refusal {
                    Err(reason) if request != crate::kv_resident::KvResidentRequest::Auto => {
                        return Err(format!("--kv-resident: {reason}"));
                    }
                    Err(reason) => {
                        eprintln!("[fllm-rs] --kv-resident auto stays off: {reason}");
                        None
                    }
                    Ok(()) => {
                        let (fmt_k, fmt_v) = self.kv_formats();
                        // every block must be copyable as whole-word pieces
                        let mut bad_format = None;
                        for layer in 0..self.cfg.kv_layers() {
                            if self.cfg.layer_kv_source(layer).is_some() {
                                continue;
                            }
                            let kl = crate::kv_format::KvLayout::new(fmt_k, self.pool_blocks * self.block_size, self.cfg.layer_kv_heads(layer), self.cfg.layer_head_dim(layer));
                            let vl = crate::kv_format::KvLayout::new(fmt_v, self.pool_blocks * self.block_size, self.cfg.layer_kv_heads(layer), self.cfg.layer_value_dim(layer));
                            if kl.block_regions(self.block_size).is_none() || vl.block_regions(self.block_size).is_none() {
                                bad_format = Some((fmt_k.name(), fmt_v.name()));
                                break;
                            }
                        }
                        if let Some((kn, vn)) = bad_format {
                            let msg = format!("KV formats {kn}/{vn} do not hold whole blocks (a block is not a whole number of words)");
                            if request == crate::kv_resident::KvResidentRequest::Auto {
                                eprintln!("[fllm-rs] --kv-resident auto stays off: {msg}");
                                None
                            } else {
                                return Err(format!("--kv-resident: {msg}"));
                            }
                        } else {
                            let bytes_per_block = crate::kv_geometry::bytes_per_token(&self.cfg, fmt_k, fmt_v) * self.block_size as u64;
                            match crate::kv_resident::plan_window_sized(
                                request,
                                &self.cfg,
                                &flags,
                                self.pool_blocks,
                                self.block_size,
                                bytes_per_block,
                                crate::kv_resident::host_budget_bytes(0),
                                self.kv_resident_complete_fits,
                            ) {
                                Err(e) => return Err(e),
                                Ok(None) => {
                                    if request == crate::kv_resident::KvResidentRequest::Auto {
                                        eprintln!("[fllm-rs] --kv-resident auto stays off: auto stays off until a card measurement shows a gain for the model family, and the host copy does not fit in the free host RAM (cgroup-aware budget)");
                                    }
                                    None
                                }
                                Ok(Some((plan, how))) => {
                                    eprintln!(
                                        "[fllm-rs] {how}: window {} blocks ({:.3} GB on the device), complete copy {:.3} GB in host RAM, freed {:.3} GB of device memory",
                                        plan.window_blocks,
                                        plan.window_bytes() as f64 / 1e9,
                                        plan.host_bytes() as f64 / 1e9,
                                        plan.freed_bytes() as f64 / 1e9
                                    );
                                    Some(plan)
                                }
                            }
                        }
                    }
                }
                }
            }
        };
        // The device pool holds the window plus one scratch block per layer
        // (the deferred write-back encodes into it; see
        // `kv_resident_defer_write`).
        let kv_pool_blocks = kv_resident_plan.map_or(self.pool_blocks, |plan| plan.window_blocks + 1);
        let kv_win_layout = kv_resident_plan.as_ref().map(|plan| {
            crate::kv_geometry::KvPoolLayout::new(
                &self.cfg,
                self.kv_formats().0,
                self.kv_formats().1,
                (plan.window_blocks + 1) * self.block_size,
            )
        });
        let kv = backend
            .allocate_kv_cache_layered(
                kv_layers,
                kv_pool_blocks,
                self.block_size,
                self.cfg.kv_heads,
                self.cfg.head_dim,
                self.cfg.value_dim,
                self.kv_kind,
                Some(kv_win_layout.unwrap_or(kv_layout)),
                kv_geoms,
            )
            .map_err(|e| e.to_string())?;
        if let Some(plan) = kv_resident_plan {
            let (fmt_k, fmt_v) = self.kv_formats();
            let state = crate::kv_resident::KvResidentState::new(
                &self.cfg, fmt_k, fmt_v, self.pool_blocks, self.block_size, plan.window_blocks, plan.bytes_per_block, plan.min_blocks,
            );
            if let Ok(mut guard) = self.kv_resident.lock() {
                *guard = Some(state);
            }
        }

        // an integrated GPU keeps its weights in the RAM the model file is mapped in: once a weight is copied, its mapped pages are dropped
        // (FLLM_KEEP_HOST_PAGES=1 keeps them) so that the file and the device copy are not both resident
        let release_pages = backend.shares_host_memory() && std::env::var_os("FLLM_KEEP_HOST_PAGES").is_none_or(|v| v.is_empty() || v == "0");
        crate::load_progress::start(backend.name(), self.layers.len(), backend.shares_host_memory());
        let upload_linear =
            |name: &str, linear: &Linear| -> Result<crate::backend::DeviceWeight, String> {
                crate::load_progress::copying(name);
                if let Some((kind, bytes)) = linear.packed_weights() {
                    // packed EXL2 / EXL3 blobs are expanded to F16 here when the backend has no native kernel for them
                    if fllm_gguf_probe::exl::is_exl_type(kind) && !backend.capabilities().supports_quant(crate::backend::QuantType::from_gguf_type_id(kind)) {
                        let half = crate::cpu_exl::expanded_f16(bytes, kind, linear.rows, linear.cols)?;
                        static NOTICE: std::sync::Once = std::sync::Once::new();
                        NOTICE.call_once(|| eprintln!("[fllm-rs] the {} backend has no EXL2/EXL3 kernel: packed weights are expanded to F16 on upload (first: {name})", backend.name()));
                        return backend
                            .upload_weight_scaled(name, &half, crate::backend::QuantType::F16, linear.rows, linear.cols, linear.bias.as_deref(), linear.scale)
                            .map_err(|e| e.to_string());
                    }
                    // MLX affine weights on a backend without a kernel for them: expanded to f16 once, here (documented in docs/gpu-backends.md)
                    let quant = crate::backend::QuantType::from_gguf_type_id(kind);
                    if (quant.mlx_affine().is_some() || quant.q8z_group().is_some()) && !caps.supports_quant(quant) {
                        return upload_mlx_expanded(&*backend, name, kind, bytes, linear);
                    }
                    // NVFP4: the backend stores the checkpoint's static activation scale next to the weight (read inside upload_weight_scaled)
                    crate::backend::set_next_nvfp4_input_scale(linear.input_scale);
                    let uploaded = backend
                        .upload_weight_scaled(
                            name,
                            bytes,
                            crate::backend::QuantType::from_gguf_type_id(kind),
                            linear.rows,
                            linear.cols,
                            linear.bias.as_deref(),
                            linear.scale,
                        )
                        .map_err(|e| e.to_string());
                    crate::backend::set_next_nvfp4_input_scale(0.0);
                    if uploaded.is_ok() {
                        crate::load_progress::note_uploaded(bytes.len());
                        if release_pages {
                            if let Some((_, storage)) = linear.packed_storage() {
                                if crate::expert_cache::release_mapped_pages(storage) {
                                    crate::load_progress::note_released(storage.len());
                                }
                            }
                        }
                    }
                    uploaded
                } else {
                    let bytes = cast_f32_to_u8(&linear.weight.data);
                    backend
                        .upload_weight(
                            name,
                            bytes,
                            crate::backend::QuantType::F32,
                            linear.rows,
                            linear.cols,
                            linear.bias.as_deref(),
                        )
                        .map_err(|e| e.to_string())
                }
            };

        // an unquantized linear as Q8_0 (blocks of 32 weights with an f16 scale): the int8 kernels instead of the f32 one, at a quarter of
        // the memory and a relative error below 0.4 % per weight
        let upload_linear_q8 = |name: &str, linear: &Linear| -> Result<crate::backend::DeviceWeight, String> {
            if !linear.cols.is_multiple_of(32) {
                return upload_linear(name, linear);
            }
            // f16 / bf16 weights stay packed in the linear: unpack them first (other packed formats are quantized already)
            let unpacked;
            let data: &[f32] = match linear.packed_weights() {
                Some((kind @ (1 | 30), bytes)) => {
                    unpacked = crate::compute::dequantize(bytes, kind, linear.rows * linear.cols)?;
                    &unpacked
                }
                Some(_) => return upload_linear(name, linear),
                None if linear.weight.data.len() == linear.rows * linear.cols => &linear.weight.data,
                None => return upload_linear(name, linear),
            };
            let bytes = quantize_q8_0(data);
            backend
                .upload_weight(name, &bytes, crate::backend::QuantType::Q8_0, linear.rows, linear.cols, linear.bias.as_deref())
                .map_err(|e| e.to_string())
                .or_else(|_| upload_linear(name, linear))
        };

        // Linears whose packed rows are one after the other in memory (the Marlin 4-bit formats without activation permutation,
        // NVFP4, and K-quants) as one device matrix: concatenated along the output dimension.
        // `None` when the parts differ in format or width, or have only some biases.
        let upload_merged = |name: &str, parts: &[&Linear]| -> Result<Option<DeviceMergedProj>, String> {
            let Some((kind, _)) = parts[0].packed_weights() else {
                return Ok(None);
            };
            let quant = crate::backend::QuantType::from_gguf_type_id(kind);
            let is_supported = (quant.q4z_group().is_some() && !quant.is_q4zp() && quant != crate::backend::QuantType::Nvfp4Marlin)
                || (quant.q8z_group().is_some() && !quant.is_q8zp())
                || quant == crate::backend::QuantType::NvFp4
                || quant == crate::backend::QuantType::Nvfp4Marlin
                || matches!(quant, crate::backend::QuantType::Q4_K | crate::backend::QuantType::Q5_K | crate::backend::QuantType::Q6_K | crate::backend::QuantType::Q8_0)
                || (act_dtype.is_narrow() && matches!(quant, crate::backend::QuantType::F16 | crate::backend::QuantType::BF16));
            if !is_supported {
                return Ok(None);
            }
            let same = parts.iter().all(|p| p.packed_weights().is_some_and(|(k, _)| k == kind) && p.cols == parts[0].cols && p.scale == 1.0)
                && parts.iter().all(|p| p.bias.is_some() == parts[0].bias.is_some());
            if !same {
                return Ok(None);
            }
            if quant == crate::backend::QuantType::NvFp4 || quant == crate::backend::QuantType::Nvfp4Marlin {
                let s0 = parts[0].input_scale;
                if !parts.iter().all(|p| (p.input_scale - s0).abs() < 1e-6) {
                    return Ok(None);
                }
            }
            let mut bytes = Vec::new();
            let mut bias: Option<Vec<f32>> = parts[0].bias.as_ref().map(|_| Vec::new());
            let mut rows = 0;
            let mut sizes = [0usize; 3];
            for (n, p) in parts.iter().enumerate() {
                bytes.extend_from_slice(p.packed_weights().map(|(_, b)| b).unwrap_or_default());
                if let (Some(all), Some(b)) = (bias.as_mut(), p.bias.as_ref()) {
                    all.extend_from_slice(b);
                }
                rows += p.rows;
                sizes[n] = p.rows;
            }
            if quant == crate::backend::QuantType::NvFp4 || quant == crate::backend::QuantType::Nvfp4Marlin {
                crate::backend::set_next_nvfp4_input_scale(parts[0].input_scale);
            }
            let weight = backend
                .upload_weight_scaled(name, &bytes, quant, rows, parts[0].cols, bias.as_deref(), parts[0].scale)
                .map_err(|e| e.to_string())?;
            if quant == crate::backend::QuantType::NvFp4 || quant == crate::backend::QuantType::Nvfp4Marlin {
                crate::backend::set_next_nvfp4_input_scale(0.0);
            }
            Ok(Some(DeviceMergedProj { weight, parts: sizes }))
        };

        let upload_norm =
            |_name: &str, norm: &Norm| -> Result<crate::backend::DeviceBuffer, String> {
                let mut buf = backend
                    .allocate_buffer(norm.weight.len() * 4)
                    .map_err(|e| e.to_string())?;
                let mut s = backend.create_stream().map_err(|e| e.to_string())?;
                s.upload(&mut buf, cast_f32_to_u8(&norm.weight))
                    .map_err(|e| e.to_string())?;
                s.synchronize().map_err(|e| e.to_string())?;
                Ok(buf)
            };

        // DeltaNet layers run on the device when the stream has the kernels for their shape; otherwise on the host.
        let delta_shape = self.delta_shape().filter(|s| {
            backend.create_stream().map(|st| st.supports_delta(s)).unwrap_or(false)
                && std::env::var_os("FLLM_DELTA_HOST").is_none()
        });
        // Mamba-2 layers likewise (a model with both kinds keeps the Mamba-2 layers on the host: the state buffers are per kind)
        let mamba_shape = self.mamba_shape().filter(|s| {
            delta_shape.is_none()
                && backend.create_stream().map(|st| st.supports_mamba2(s)).unwrap_or(false)
                && std::env::var_os("FLLM_MAMBA_HOST").is_none()
        });
        let mamba1_shape = self.mamba1_shape().filter(|s| {
            delta_shape.is_none()
                && mamba_shape.is_none()
                && !conv_ok
                && backend.create_stream().map(|st| st.supports_mamba1(s)).unwrap_or(false)
                && std::env::var_os("FLLM_MAMBA_HOST").is_none()
        });
        let xlstm_shape = self.xlstm_shape().filter(|s| {
            delta_shape.is_none()
                && mamba_shape.is_none()
                && mamba1_shape.is_none()
                && !conv_ok
                && backend.create_stream().map(|st| st.supports_xlstm(s)).unwrap_or(false)
                && std::env::var_os("FLLM_XLSTM_HOST").is_none()
        });
        let rglru_shape = self.rglru_shape().filter(|s| {
            delta_shape.is_none()
                && mamba_shape.is_none()
                && mamba1_shape.is_none()
                && xlstm_shape.is_none()
                && !conv_ok
                && backend.create_stream().map(|st| st.supports_rglru(s)).unwrap_or(false)
                && std::env::var_os("FLLM_RGLRU_HOST").is_none()
        });
        let mut rglru_layers = 0usize;
        let mut zaya_layers = 0usize;
        let mut xlstm_layers = 0usize;
        let mut mamba_layers = 0usize;
        let mut conv_layers = 0usize;
        let mut mamba1_layers = 0usize;
        let mut rwkv_layers = 0usize;
        let mut kda_layers = 0usize;
        let mut v4_state_floats = 0usize;
        let mut delta_layers = 0usize;
        let mut dev_layers = Vec::with_capacity(self.layers.len());
        let mut host_summary: Vec<&'static str> = Vec::new();
        let mut ffn_host_blocks: (usize, &'static str) = (0, "");
        let mut host_count = 0usize;
        for (i, layer) in self.layers.iter().enumerate() {
            if !stage.contains(&i) {
                // another pipeline stage runs this layer: nothing is uploaded, the forward pass skips it
                dev_layers.push(DeviceLayerWeights::empty(false));
                continue;
            }
            if let Some(reason) = layer_reasons[i] {
                host_count += 1;
                if !host_summary.contains(&reason) {
                    host_summary.push(reason);
                }
                dev_layers.push(DeviceLayerWeights::empty(true));
                continue;
            }
            let ffn_host_exact = self.ffn_host_reason(i, layer, arch_ok, clamp_ok).is_some();
            if let Some(reason) = self.ffn_host_reason(i, layer, arch_ok, clamp_ok) {
                ffn_host_blocks.0 += 1;
                ffn_host_blocks.1 = reason;
            }
            let attn_norm = layer
                .attn_norm
                .as_ref()
                .filter(|_| self.cfg.qwen4.is_none())
                .map(|n| upload_norm(&format!("blk.{i}.attn_norm"), n))
                .transpose()?;
            // FLLM_MERGE_PROJ: q/k/v and gate/up as one Marlin matrix each (instead of seven GEMMs per layer, four)
            let merged_qkv = match &layer.attn {
                Attn::Std { q, k, v } if merge_on && layer.moa.is_none() && layer.q_low.is_none() && layer.diff.is_none() && layer.zaya.is_none() && layer.value_moe.is_none() && !layer.output_gate && self.cfg.qkv_clip.is_none() && !layer.kv_shared && !layer.k_eq_v => {
                    upload_merged(&format!("blk.{i}.attn_qkv"), &[q, k, v])?
                }
                _ => None,
            };
            let (q, k, v) = match &layer.attn {
                Attn::Std { .. } if merged_qkv.is_some() => (None, None, None),
                // the query comes from the experts: a placeholder takes its place, the shared key and value are ordinary projections
                Attn::Std { q, .. } if layer.moa.is_some() => {
                    let moa = layer.moa.as_ref().ok_or("missing mixture of attention heads")?;
                    (
                        Some(upload_linear(&format!("blk.{i}.attn_q"), q)?),
                        Some(upload_linear(&format!("blk.{i}.attn_k"), &moa.k)?),
                        Some(upload_linear(&format!("blk.{i}.attn_v"), &moa.v)?),
                    )
                }
                Attn::Std { q, k, v } => (
                    Some(upload_linear(&format!("blk.{i}.attn_q"), q)?),
                    if layer.kv_shared { None } else { Some(upload_linear(&format!("blk.{i}.attn_k"), k)?) },
                    if layer.value_moe.is_some() || layer.kv_shared || layer.k_eq_v { None } else { Some(upload_linear(&format!("blk.{i}.attn_v"), v)?) },
                ),
                _ => (None, None, None),
            };
            // only attention and the device DeltaNet use the output projection on the device (the other mixers apply it on the host)
            let out = if matches!(layer.attn, Attn::Std { .. } | Attn::Mla(_)) || (matches!(layer.attn, Attn::ShortConv(_)) && conv_ok) || (matches!(layer.attn, Attn::Mamba1(_)) && mamba1_shape.is_some()) || (matches!(layer.attn, Attn::Xlstm(_)) && xlstm_shape.is_some()) || (matches!(layer.attn, Attn::Rglru(_)) && rglru_shape.is_some()) || (matches!(layer.attn, Attn::Linear(_)) && delta_shape.is_some())
                || (matches!(layer.attn, Attn::Rwkv(_)) && rwkv_ok)
                || (matches!(layer.attn, Attn::Kda(_)) && kda_ok)
                || (matches!(layer.attn, Attn::Mamba(_)) && mamba_shape.is_some())
            {
                Some(upload_linear(&format!("blk.{i}.attn_out"), &layer.out)?)
            } else {
                None
            };
            let upload_vec = |v: &Vec<f32>| -> Result<crate::backend::DeviceBuffer, String> {
                let norm = Norm { weight: v.clone(), bias: None };
                upload_norm("", &norm)
            };
            let delta = match (&layer.attn, delta_shape.as_ref()) {
                (Attn::Linear(d), Some(_)) => {
                    delta_layers += 1;
                    Some(DeviceDelta {
                        qkv: upload_linear(&format!("blk.{i}.ssm_qkv"), &d.qkv)?,
                        gate: upload_linear(&format!("blk.{i}.ssm_gate"), &d.gate)?,
                        beta: upload_linear(&format!("blk.{i}.ssm_beta"), &d.beta)?,
                        alpha: upload_linear(&format!("blk.{i}.ssm_alpha"), &d.alpha)?,
                        conv: upload_vec(&d.conv)?,
                        dt_bias: upload_vec(&d.dt_bias)?,
                        decay: upload_vec(&d.decay)?,
                        norm: upload_vec(&d.norm)?,
                        ordinal: delta_layers - 1,
                    })
                }
                _ => None,
            };
            let mamba = match (&layer.attn, mamba_shape.as_ref()) {
                (Attn::Mamba(m), Some(_)) => {
                    mamba_layers += 1;
                    Some(DeviceMamba {
                        input: upload_linear(&format!("blk.{i}.ssm_in"), &m.input)?,
                        conv: upload_vec(&m.conv)?,
                        conv_bias: m.conv_bias.as_ref().map(upload_vec).transpose()?,
                        dt_bias: upload_vec(&m.dt_bias)?,
                        decay: upload_vec(&m.decay)?,
                        skip: upload_vec(&m.skip)?,
                        norm: if m.norm.is_empty() { upload_vec(&vec![1.0; self.cfg.mamba.as_ref().map_or(0, |c| c.inner)])? } else { upload_vec(&m.norm)? },
                        ordinal: mamba_layers - 1,
                    })
                }
                _ => None,
            };
            let zamba_dev = match (&layer.zamba, zamba_ok) {
                (Some(call), true) => Some(call.upload(&format!("blk.{i}.zamba"), &|name: &str, l: &Linear| upload_linear(name, l), &|v: &[f32]| upload_vec(&v.to_vec()))?),
                _ => None,
            };
            let par_mamba = match (&layer.parallel, mamba_shape.as_ref()) {
                (Some(par), Some(_)) if mamba_ok => {
                    mamba_layers += 1;
                    let m = &par.mamba;
                    Some((
                        DeviceMamba {
                            input: upload_linear(&format!("blk.{i}.ssm_in"), &m.input)?,
                            conv: upload_vec(&m.conv)?,
                            conv_bias: m.conv_bias.as_ref().map(upload_vec).transpose()?,
                            dt_bias: upload_vec(&m.dt_bias)?,
                            decay: upload_vec(&m.decay)?,
                            skip: upload_vec(&m.skip)?,
                            norm: if m.norm.is_empty() { upload_vec(&vec![1.0; self.cfg.mamba.as_ref().map_or(0, |c| c.inner)])? } else { upload_vec(&m.norm)? },
                            ordinal: mamba_layers - 1,
                        },
                        upload_linear(&format!("blk.{i}.ssm_out"), &par.out)?,
                    ))
                }
                _ => None,
            };
            let mamba1 = match (&layer.attn, mamba1_shape.as_ref()) {
                (Attn::Mamba1(m), Some(_)) => {
                    mamba1_layers += 1;
                    Some(DeviceMamba1 {
                        input: upload_linear(&format!("blk.{i}.ssm_in"), &m.input)?,
                        conv: upload_vec(&m.conv)?,
                        conv_bias: m.conv_bias.as_ref().map(upload_vec).transpose()?,
                        x_proj: upload_linear(&format!("blk.{i}.ssm_x"), &m.x_proj)?,
                        dt_proj: upload_linear(&format!("blk.{i}.ssm_dt"), &m.dt_proj)?,
                        decay: upload_vec(&m.decay)?,
                        skip: upload_vec(&m.skip)?,
                        norms: match &m.norms {
                            Some(w) => Some([upload_vec(&w[0])?, upload_vec(&w[1])?, upload_vec(&w[2])?]),
                            None => None,
                        },
                        ordinal: mamba1_layers - 1,
                    })
                }
                _ => None,
            };
            let xlstm = match (&layer.attn, xlstm_shape.as_ref()) {
                (Attn::Xlstm(m), Some(_)) => {
                    xlstm_layers += 1;
                    Some(DeviceXlstm {
                        q: upload_linear(&format!("blk.{i}.xlstm_q"), &m.q)?,
                        k: upload_linear(&format!("blk.{i}.xlstm_k"), &m.k)?,
                        v: upload_linear(&format!("blk.{i}.xlstm_v"), &m.v)?,
                        o: upload_linear(&format!("blk.{i}.xlstm_o"), &m.o)?,
                        i: upload_linear(&format!("blk.{i}.xlstm_i"), &m.i)?,
                        f: upload_linear(&format!("blk.{i}.xlstm_f"), &m.f)?,
                        norm: upload_vec(&m.norm)?,
                        ordinal: xlstm_layers - 1,
                    })
                }
                _ => None,
            };
            let rglru = match (&layer.attn, rglru_shape.as_ref()) {
                (Attn::Rglru(m), Some(shape)) => {
                    rglru_layers += 1;
                    let mut packed: Vec<f32> = Vec::with_capacity(shape.weight_floats());
                    for part in [&m.conv, &m.conv_bias, &m.a, &m.input_gate, &m.input_gate_bias, &m.recurrent_gate, &m.recurrent_gate_bias] {
                        packed.extend_from_slice(part);
                    }
                    Some(DeviceRgLru {
                        x: upload_linear(&format!("blk.{i}.rglru_x"), &m.x)?,
                        y: upload_linear(&format!("blk.{i}.rglru_y"), &m.y)?,
                        weights: upload_vec(&packed)?,
                        ordinal: rglru_layers - 1,
                    })
                }
                _ => None,
            };
            let kda = match &layer.attn {
                Attn::Kda(k) if kda_ok => {
                    kda_layers += 1;
                    Some(k.upload(kda_layers - 1, &|name: &str, l: &Linear| upload_linear(name, l), &|v: &[f32]| upload_vec(&v.to_vec()), &format!("blk.{i}.kda"))?)
                }
                _ => None,
            };
            let rwkv = match &layer.attn {
                Attn::Rwkv(rw) if rwkv_ok => {
                    rwkv_layers += 1;
                    Some(rw.upload(&*backend, &format!("blk.{i}.rwkv"), rwkv_layers - 1, &|name: &str, l: &Linear| upload_linear(name, l), &|v: &[f32]| upload_vec(&v.to_vec()))?)
                }
                _ => None,
            };
            let shortconv = match &layer.attn {
                Attn::ShortConv(m) if conv_ok => {
                    conv_layers += 1;
                    Some(DeviceShortConv {
                        input: upload_linear(&format!("blk.{i}.shortconv.in_proj"), &m.input)?,
                        conv: upload_vec(&m.conv)?,
                        bias: m.bias.as_ref().map(upload_vec).transpose()?,
                        ordinal: conv_layers - 1,
                    })
                }
                _ => None,
            };
            let mla = match &layer.attn {
                Attn::Mla(m) => Some(DeviceMla {
                    q_a: match &m.q_a {
                        Some((down, norm)) => Some((upload_linear(&format!("blk.{i}.attn_q_a"), down)?, upload_vec(norm)?)),
                        None => None,
                    },
                    q: upload_linear(&format!("blk.{i}.attn_q_b"), &m.q)?,
                    kv_a: upload_linear(&format!("blk.{i}.attn_kv_a"), &m.kv_a)?,
                    kv_a_norm: upload_vec(&m.kv_a_norm)?,
                    // the latent cache needs the dense FP16 kv_b matrix (absorbed into the queries, applied to the attention output) instead
                    kv_b: if self.mla_latent { None } else { Some(upload_linear(&format!("blk.{i}.attn_kv_b"), &m.kv_b)?) },
                    kv_b_dense: if self.mla_latent {
                        Some(mla_latent::upload_f16(&*backend, &crate::mla_latent::dense_kv_b_f16(&m.kv_b)?)?)
                    } else {
                        None
                    },
                }),
                _ => None,
            };
            let dsa = match (&layer.attn, layer.indexer.as_deref(), self.cfg.indexer.as_ref()) {
                (Attn::Mla(_), Some(ix), Some(ic)) if self.dsa_device => Some(DeviceDsa {
                    q_b: upload_linear(&format!("blk.{i}.indexer.attn_q_b"), &ix.q_b)?,
                    k: upload_linear(&format!("blk.{i}.indexer.attn_k"), &ix.k)?,
                    proj: upload_linear(&format!("blk.{i}.indexer.proj"), &ix.proj)?,
                    k_norm: upload_vec(&ix.k_norm)?,
                    k_norm_bias: upload_vec(&ix.k_norm_bias)?,
                    pool: match &ix.pool {
                        Some((gate, ape)) => Some((upload_linear(&format!("blk.{i}.indexer.pool_gate"), gate)?, upload_vec(ape)?)),
                        None => None,
                    },
                    store: backend.allocate_buffer(self.pool_blocks * self.block_size * ic.store_width() * 4).map_err(|e| e.to_string())?,
                }),
                _ => None,
            };
            let m3 = match (self.minimax3.as_deref().and_then(|m| m.indexers.get(i)).and_then(Option::as_ref), self.cfg.minimax3.as_ref()) {
                (Some(ix), Some(mc)) if self.m3_device => Some(DeviceM3 {
                    q: upload_linear(&format!("blk.{i}.indexer.attn_q"), &ix.q)?,
                    k: upload_linear(&format!("blk.{i}.indexer.attn_k"), &ix.k)?,
                    qn: upload_vec(&ix.qn)?,
                    kn: upload_vec(&ix.kn)?,
                    store: backend.allocate_buffer(self.pool_blocks * self.block_size * mc.idx_dim * 4).map_err(|e| e.to_string())?,
                }),
                _ => None,
            };
            let ink = match (self.inkling.as_deref().and_then(|m| m.layers.get(i)), self.ink_device) {
                (Some(il), true) => {
                    let up_expert = |e: &Expert, tag: &str| -> Result<DeviceExpert, String> {
                        let gate = e.gate.as_ref().ok_or("an Inkling expert without a gate projection")?;
                        Ok(DeviceExpert {
                            gate: Some(upload_linear(&format!("blk.{i}.{tag}.gate"), gate)?),
                            up: upload_linear(&format!("blk.{i}.{tag}.up"), &e.up)?,
                            down: upload_linear(&format!("blk.{i}.{tag}.down"), &e.down)?,
                        })
                    };
                    let (mut experts, mut shared) = (Vec::new(), Vec::new());
                    if let Some(im) = &il.moe {
                        for (n, e) in im.experts.iter().enumerate() {
                            experts.push(up_expert(e, &format!("exp{n}"))?);
                        }
                        for (n, e) in im.shared.iter().enumerate() {
                            shared.push(up_expert(e, &format!("shared{n}"))?);
                        }
                    }
                    Some(inkling_device::DeviceInk {
                        q: upload_linear(&format!("blk.{i}.attn_query"), &il.q)?,
                        k: upload_linear(&format!("blk.{i}.attn_key"), &il.k)?,
                        v: upload_linear(&format!("blk.{i}.attn_value"), &il.v)?,
                        r: upload_linear(&format!("blk.{i}.attn_rel"), &il.r)?,
                        o: upload_linear(&format!("blk.{i}.attn_out"), &il.o)?,
                        qn: upload_vec(&il.qn)?,
                        kn: upload_vec(&il.kn)?,
                        profile: upload_vec(&il.profile)?,
                        k_conv: upload_vec(&il.k_conv.weights)?,
                        v_conv: upload_vec(&il.v_conv.weights)?,
                        attn_conv: upload_vec(&il.attn_conv.weights)?,
                        ffn_conv: upload_vec(&il.ffn_conv.weights)?,
                        experts,
                        shared,
                    })
                }
                _ => None,
            };
            let v4 = match (self.v4_device, self.v4.as_deref(), self.v4_shape(i)) {
                (true, Some(model), Some(shape)) => {
                    let offset = v4_state_floats * 4;
                    v4_state_floats += shape.layout().total;
                    let sinks = layer.sinks.as_deref().filter(|s| s.len() == self.cfg.heads).ok_or("DeepSeek-V4 layer without attention sinks")?;
                    Some(model.layers[i].upload(&format!("blk.{i}"), shape, offset, sinks, &|name: &str, l: &Linear| upload_linear(name, l), &|v: &[f32]| upload_vec(&v.to_vec()))?)
                }
                _ => None,
            };
            let q_norm = layer.q_norm.as_ref().map(upload_vec).transpose()?;
            let k_norm = layer.k_norm.as_ref().map(upload_vec).transpose()?;
            let post_attn_norm = layer.post_attn_norm.as_ref().map(|n| upload_norm("post_attn", n)).transpose()?;
            let post_ffn_norm = layer.post_ffn_norm.as_ref().map(|n| upload_norm("post_ffn", n)).transpose()?;
            let ffn_norm = layer
                .ffn_norm
                .as_ref()
                .filter(|_| self.cfg.qwen4.is_none())
                .map(|n| upload_norm(&format!("blk.{i}.ffn_norm"), n))
                .transpose()?;
            let host_ffn = ffn_host_exact
                || FFN_HOST_FROM
                    .lock()
                    .ok()
                    .and_then(|slot| *slot)
                    .is_some_and(|(layers, first)| layers == self.layers.len() && i >= first && gpu_expert_slots(layers).is_none());
            let merged_gate_up = match &layer.ffn {
                Ffn::Gated { gate, up, .. } if merge_on && !host_ffn && self.cfg.inkling.is_none() && matches!(self.cfg.activation, Activation::Silu | Activation::GeluTanh) && !matches!(self.dense_glu_mode(i), Some(GluMode::Clamped(_) | GluMode::SwigluOai(..))) => {
                    upload_merged(&format!("blk.{i}.ffn_gate_up"), &[gate, up])?
                }
                _ => None,
            };
            let (ffn_gate, ffn_up, ffn_down) = match &layer.ffn {
                Ffn::Gated { .. } | Ffn::Plain { .. } if host_ffn => (None, None, None),
                Ffn::Gated { down, .. } if merged_gate_up.is_some() => (None, None, Some(upload_linear(&format!("blk.{i}.ffn_down"), down)?)),
                Ffn::Gated { gate, up, down } => (
                    Some(upload_linear(&format!("blk.{i}.ffn_gate"), gate)?),
                    Some(upload_linear(&format!("blk.{i}.ffn_up"), up)?),
                    Some(upload_linear(&format!("blk.{i}.ffn_down"), down)?),
                ),
                Ffn::Plain { up, down } => (
                    None,
                    Some(upload_linear(&format!("blk.{i}.ffn_up"), up)?),
                    Some(upload_linear(&format!("blk.{i}.ffn_down"), down)?),
                ),
                _ => (None, None, None),
            };
            // the shortcut experts of LongCat-Flash sit next to a dense feed-forward and are uploaded like the experts of a mixture-of-experts layer
            let moe_src: Option<&Moe> = match &layer.ffn {
                Ffn::Moe(moe) => Some(moe),
                _ => layer.shortcut.as_deref(),
            };
            let upload_expert_linear =
                |name: &str, linear: &Linear| -> Result<crate::backend::DeviceWeight, String> {
                    crate::load_progress::copying(name);
                    if let Some((kind, bytes)) = linear.packed_weights() {
                        let quant = crate::backend::QuantType::from_gguf_type_id(kind);
                        let uploaded = backend
                            .upload_expert_weight(name, bytes, quant, linear.rows, linear.cols, linear.bias.as_deref())
                            .map_err(|e| e.to_string());
                        if uploaded.is_ok() {
                            crate::load_progress::note_uploaded(bytes.len());
                            if release_pages {
                                if let Some((_, storage)) = linear.packed_storage() {
                                    if crate::expert_cache::release_mapped_pages(storage) {
                                        crate::load_progress::note_released(storage.len());
                                    }
                                }
                            }
                        }
                        uploaded
                    } else {
                        upload_linear(name, linear)
                    }
                };
            let moe_dev = match moe_src {
                Some(moe) if !host_ffn && self.device_glu_mode(i).is_some() => {
                    // zero experts need `moe_zero_fold` next to the device routing
                    let device_moe = backend.moe_device_available()
                        && (self.cfg.moe.as_ref().is_none_or(|m| m.zero_experts == 0) || backend.create_stream().is_ok_and(|s| s.supports_moe_zero()));
                    let linear_quant = |l: &Linear| {
                        l.packed_weights()
                            .map_or(crate::backend::QuantType::F32, |(k, _)| crate::backend::QuantType::from_gguf_type_id(k))
                    };
                    let use_grouped_expert_layout = self.device_routing_ok(moe, device_moe)
                        && moe.experts.first().is_some_and(|e0| {
                            let plain = e0.gate.is_none();
                            let ks = [
                                linear_quant(e0.gate.as_ref().unwrap_or(&e0.up)),
                                linear_quant(&e0.up),
                                linear_quant(&e0.down),
                            ];
                            let (ff, hid) = (e0.up.rows, e0.up.cols);
                            moe.experts.iter().all(|e| {
                                e.gate.is_some() == !plain
                                    && e.gate.as_ref().is_none_or(|g| linear_quant(g) == ks[0] && g.rows == ff && g.cols == hid)
                                    && linear_quant(&e.up) == ks[1]
                                    && e.up.rows == ff
                                    && e.up.cols == hid
                                    && linear_quant(&e.down) == ks[2]
                                    && e.down.rows == hid
                                    && e.down.cols == ff
                            }) && [16usize, 64].iter().all(|&b| {
                                (plain || backend.moe_grouped_supported(ks[0], hid, b))
                                    && backend.moe_grouped_supported(ks[1], hid, b)
                                    && backend.moe_grouped_supported(ks[2], ff, b)
                            })
                        });
                    let up_expert = |e: &Expert, tag: &str, routed: bool| -> Result<Option<DeviceExpert>, String> {
                        let up_w = |proj: &str, l: &Linear| {
                            let name = format!("blk.{i}.{tag}.{proj}");
                            if routed { upload_expert_linear(&name, l) } else { upload_linear(&name, l) }
                        };
                        let gate = e.gate.as_ref().map(|g| up_w("gate", g)).transpose()?;
                        Ok(Some(DeviceExpert {
                            gate,
                            up: up_w("up", &e.up)?,
                            down: up_w("down", &e.down)?,
                        }))
                    };
                    let mut packed_experts: Option<Vec<Option<DeviceExpert>>> = None;
                    // The hot-expert slot pool (docs/moe-streaming.md): when the planner computed a slot
                    // budget for this model and the layer is eligible, only the policy's resident experts
                    // are uploaded; the rest stay in the mapping and run on the processor. The selection
                    // must happen before the upload: the packed arena of `upload_expert_projection`
                    // would otherwise hold every expert of the layer, which is the memory the plan did
                    // not budget. The resident set of a layer comes from the shared policy, built once
                    // when the first eligible layer is uploaded (`gpu_expert_layer_slots`).
                    let slot_layer = gpu_expert_slots(self.layers.len()).is_some() && self.moe_slots_ok(moe, i);
                    let slot_resident: Vec<usize> = if slot_layer { self.gpu_expert_layer_slots(i, moe) } else { Vec::new() };
                    let upload_only: &dyn Fn(usize) -> bool = if slot_layer {
                        let set = &slot_resident;
                        &move |e: usize| set.contains(&e)
                    } else {
                        &|_| true
                    };
                    if use_grouped_expert_layout && !moe.experts.is_empty() {
                        let pack_proj = |proj: &str, ls: Vec<&Linear>| -> Result<Option<Vec<crate::backend::DeviceWeight>>, String> {
                            let Some(l0) = ls.first() else {
                                return Ok(None);
                            };
                            let Some((k0, _)) = l0.packed_weights() else {
                                return Ok(None);
                            };
                            let mut slices = Vec::with_capacity(ls.len());
                            for l in &ls {
                                let Some((k, bytes)) = l.packed_weights() else {
                                    return Ok(None);
                                };
                                if k != k0 || l.rows != l0.rows || l.cols != l0.cols {
                                    return Ok(None);
                                }
                                slices.push((bytes, l.bias.as_deref()));
                            }
                            let q = crate::backend::QuantType::from_gguf_type_id(k0);
                            crate::load_progress::copying(&format!("blk.{i}.exp.{proj}"));
                            let res = backend
                                .upload_expert_projection(&format!("blk.{i}.{proj}"), &slices, q, l0.rows, l0.cols)
                                .map_err(|e| e.to_string())?;
                            if res.is_some() {
                                for l in &ls {
                                    if let Some((_, bytes)) = l.packed_weights() {
                                        crate::load_progress::note_uploaded(bytes.len());
                                    }
                                    if release_pages {
                                        if let Some((_, storage)) = l.packed_storage() {
                                            if crate::expert_cache::release_mapped_pages(storage) {
                                                crate::load_progress::note_released(storage.len());
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(res)
                        };
                        let plain = moe.experts[0].gate.is_none();
                        let gates = if plain {
                            Some(Vec::new())
                        } else {
                            let gs: Option<Vec<&Linear>> = moe
                                .experts
                                .iter()
                                .enumerate()
                                .filter(|(n, _)| upload_only(*n))
                                .map(|(_, e)| e.gate.as_ref())
                                .collect();
                            match gs {
                                Some(list) => pack_proj("gate", list)?,
                                None => None,
                            }
                        };
                        let ups = pack_proj(
                            "up",
                            moe.experts
                                .iter()
                                .enumerate()
                                .filter(|(n, _)| upload_only(*n))
                                .map(|(_, e)| &e.up)
                                .collect(),
                        )?;
                        let downs = pack_proj(
                            "down",
                            moe.experts
                                .iter()
                                .enumerate()
                                .filter(|(n, _)| upload_only(*n))
                                .map(|(_, e)| &e.down)
                                .collect(),
                        )?;
                        if let (Some(mut gs), Some(us), Some(ds)) = (gates, ups, downs) {
                            // The packed lists hold only the uploaded experts, in ascending expert
                            // order; map them back onto their experts (all of them, when no slot plan
                            // is in force) and leave a hole for every expert that stayed on the host.
                            let uploaded: Vec<usize> = if slot_layer { slot_resident.clone() } else { (0..moe.experts.len()).collect() };
                            let mut list: Vec<Option<DeviceExpert>> = (0..moe.experts.len()).map(|_| None).collect();
                            let g_iter: Vec<Option<crate::backend::DeviceWeight>> = if plain {
                                uploaded.iter().map(|_| None).collect()
                            } else {
                                gs.drain(..).map(Some).collect()
                            };
                            for (((idx, gate), up), down) in uploaded.iter().copied().zip(g_iter).zip(us).zip(ds) {
                                let mut gate = gate;
                                if let (Some(dw), Some(sw)) = (gate.as_mut(), moe.experts[idx].gate.as_ref()) {
                                    dw.scale = sw.scale;
                                }
                                let mut up = up;
                                up.scale = moe.experts[idx].up.scale;
                                let mut down = down;
                                down.scale = moe.experts[idx].down.scale;
                                list[idx] = Some(DeviceExpert { gate, up, down });
                            }
                            packed_experts = Some(list);
                        }
                    }
                    let experts = match packed_experts {
                        Some(list) => list,
                        None => {
                            let mut list = Vec::with_capacity(moe.experts.len());
                            for (n, e) in moe.experts.iter().enumerate() {
                                list.push(if upload_only(n) { up_expert(e, &format!("exp{n}"), use_grouped_expert_layout)? } else { None });
                            }
                            list
                        }
                    };
                    let shared = match &moe.shared {
                        Some((e, _)) => up_expert(e, "shared", false)?,
                        None => None,
                    };
                    // The slot tables of a slotted layer (`LayerSlots`): built below, once the fast
                    let fast = if self.device_routing_ok(moe, device_moe) && (moe.shared.is_none() || shared.is_some()) {
                        // A slotted layer uploads only its resident experts: the fast tables judge the
                        // present ones (the grouped kernels then skip the null entries of the missing).
                        let all: Option<Vec<&DeviceExpert>> = if slot_layer {
                            let present: Vec<&DeviceExpert> = experts.iter().filter_map(|e| e.as_ref()).collect();
                            if present.is_empty() { None } else { Some(present) }
                        } else {
                            experts.iter().map(|e| e.as_ref()).collect()
                        };
                        match all {
                            Some(list) if !list.is_empty() => {
                                let plain = list[0].gate.is_none();
                                let kinds = [
                                    list[0].gate.as_ref().unwrap_or(&list[0].up).quant_type,
                                    list[0].up.quant_type,
                                    list[0].down.quant_type,
                                ];
                                let same = list.iter().all(|e| {
                                    e.gate.is_some() == !plain
                                        && e.gate.as_ref().is_none_or(|g| g.quant_type == kinds[0])
                                        && e.up.quant_type == kinds[1]
                                        && e.down.quant_type == kinds[2]
                                });
                                let ok_kind = |q: crate::backend::QuantType| matches!(q.to_gguf_type_id(), 1 | 30 | 2 | 3 | 6 | 7 | 8 | 10..=14 | 16..=23 | 29 | 39 | 40 | 0x8000_0010..=0x8000_0012 | 0x8000_0110..=0x8000_0112);
                                let (ff, hid) = (list[0].up.rows, list[0].up.cols);
                                let dims = list.iter().all(|e| e.gate.as_ref().is_none_or(|g| g.rows == ff && g.cols == hid))
                                    && list[0].down.rows == hid
                                    && list[0].down.cols == ff
                                    && hid.is_multiple_of(16)
                                    && ff.is_multiple_of(16)
                                    && kinds.iter().enumerate().all(|(idx, q)| {
                                        let id = q.to_gguf_type_id();
                                        let k = if idx < 2 { hid } else { ff };
                                        if matches!(id, 10..=14 | 16..=19 | 21 | 22 | 29) {
                                            k.is_multiple_of(256)
                                        } else if id == 40 {
                                            k.is_multiple_of(64)
                                        } else {
                                            true
                                        }
                                    })
                                    && {
                                        let ok = |sel: fn(&DeviceExpert) -> bool| list.iter().all(|e| sel(e)) || list.iter().all(|e| !sel(e));
                                        ok(|e| e.gate.as_ref().is_some_and(|g| g.bias.is_some()))
                                            && ok(|e| e.up.bias.is_some())
                                            && ok(|e| e.down.bias.is_some())
                                    };
                                let gate_sc: Vec<f32> = moe.experts.iter().map(|e| e.gate.as_ref().map_or(1.0, |g| g.scale)).collect();
                                let up_sc: Vec<f32> = moe.experts.iter().map(|e| e.up.scale).collect();
                                let down_sc: Vec<f32> = moe.experts.iter().map(|e| e.down.scale).collect();
                                let unscaled = gate_sc.iter().chain(&up_sc).chain(&down_sc).all(|&s| s == 1.0);
                                let dp4a = unscaled
                                    && kinds.iter().all(|&q| ok_kind(q))
                                    && (plain || backend.moe_linear_supported(kinds[0], hid))
                                    && backend.moe_linear_supported(kinds[1], hid)
                                    && backend.moe_linear_supported(kinds[2], ff);
                                let grouped = device_moe
                                    && [16usize, 64].iter().all(|&b| {
                                        (plain || backend.moe_grouped_supported(kinds[0], hid, b))
                                            && backend.moe_grouped_supported(kinds[1], hid, b)
                                            && backend.moe_grouped_supported(kinds[2], ff, b)
                                    });
                                if same && dims && (dp4a || grouped) {
                                    let gates: Vec<&crate::backend::DeviceWeight> = list.iter().filter_map(|e| e.gate.as_ref()).collect();
                                    let ups: Vec<&crate::backend::DeviceWeight> = list.iter().map(|e| &e.up).collect();
                                    let downs: Vec<&crate::backend::DeviceWeight> = list.iter().map(|e| &e.down).collect();
                                    // Slotted layers keep packed tables only as fallbacks: their kernels
                                    // read the per-expert tables of `LayerSlots`. A packed table over the
                                    // present experts would misindex global ids, so build hole tables.
                                    let (hole_gates, hole_ups, hole_downs) = {
                                        let mut gates_o: Vec<Option<&crate::backend::DeviceWeight>> = Vec::with_capacity(moe.experts.len());
                                        let mut ups_o: Vec<Option<&crate::backend::DeviceWeight>> = Vec::with_capacity(moe.experts.len());
                                        let mut downs_o: Vec<Option<&crate::backend::DeviceWeight>> = Vec::with_capacity(moe.experts.len());
                                        for dev in experts.iter() {
                                            gates_o.push(dev.as_ref().and_then(|d| d.gate.as_ref()));
                                            ups_o.push(dev.as_ref().map(|d| &d.up));
                                            downs_o.push(dev.as_ref().map(|d| &d.down));
                                        }
                                        (gates_o, ups_o, downs_o)
                                    };
                                    let gate_tbl = if !plain {
                                        if slot_layer {
                                            backend.upload_pointer_table_opt(&hole_gates).map(Some)
                                        } else {
                                            backend.upload_pointer_table(&gates).map(Some)
                                        }
                                    } else {
                                        Ok(None)
                                    };
                                    let tables = (
                                        gate_tbl,
                                        if slot_layer { backend.upload_pointer_table_opt(&hole_ups) } else { backend.upload_pointer_table(&ups) },
                                        if slot_layer { backend.upload_pointer_table_opt(&hole_downs) } else { backend.upload_pointer_table(&downs) },
                                    );
                                    let bias_table = |ws: &[&crate::backend::DeviceWeight]| {
                                        if !ws.is_empty() && ws.iter().all(|w| w.bias.is_some()) {
                                            backend.upload_bias_table(ws).map(Some)
                                        } else {
                                            Ok(None)
                                        }
                                    };
                                    let biases = if slot_layer {
                                        let hole_bias = |sel: fn(&DeviceExpert) -> Option<&crate::backend::DeviceWeight>| -> Result<Option<crate::backend::DeviceBuffer>, String> {
                                            let entries: Vec<Option<&crate::backend::DeviceWeight>> = experts.iter().map(|e| e.as_ref().and_then(sel)).collect();
                                            if entries.iter().all(|x| x.is_none()) || entries.iter().any(|x| x.is_some_and(|w| w.bias.is_none())) {
                                                return Ok(None);
                                            }
                                            backend.upload_bias_table_opt(&entries).map(Some).map_err(|e| e.to_string())
                                        };
                                        (hole_bias(|e| e.gate.as_ref()), hole_bias(|e| Some(&e.up)), hole_bias(|e| Some(&e.down)))
                                    } else {
                                        (bias_table(&gates).map_err(|e| e.to_string()), bias_table(&ups).map_err(|e| e.to_string()), bias_table(&downs).map_err(|e| e.to_string()))
                                    };
                                    let upload_scales = |sc: &[f32]| -> Result<Option<crate::backend::DeviceBuffer>, String> {
                                        if sc.iter().any(|&s| s != 1.0) {
                                            upload_vec(&sc.to_vec()).map(Some)
                                        } else {
                                            Ok(None)
                                        }
                                    };
                                    let same_gate_up_scales = plain || gate_sc == up_sc;
                                    match (tables, biases) {
                                        ((Ok(gate), Ok(up), Ok(down)), (Ok(gate_bias), Ok(up_bias), Ok(down_bias))) => Some(DeviceMoeFast {
                                            router: upload_linear(&format!("blk.{i}.router"), &moe.router)?,
                                            gate,
                                            up,
                                            down,
                                            gate_bias,
                                            up_bias,
                                            down_bias,
                                            gate_scales: if plain { None } else { upload_scales(&gate_sc)? },
                                            up_scales: upload_scales(&up_sc)?,
                                            down_scales: upload_scales(&down_sc)?,
                                            same_gate_up_scales,
                                            kinds,
                                            ff,
                                            dp4a,
                                            device: if device_moe {
                                                Some(DeviceMoeDevice {
                                                    route: self.device_route(moe),
                                                    bias: moe.bias.as_ref().map(upload_vec).transpose()?,
                                                    shared_gate: moe.shared.as_ref().and_then(|(_, g)| g.as_ref()).map(upload_vec).transpose()?,
                                                    grouped,
                                                    latent: match moe.latent.as_ref() {
                                                        Some((down, up)) => Some(DeviceLatent {
                                                            down: upload_linear(&format!("blk.{i}.ffn_latent_down"), down)?,
                                                            up: upload_linear(&format!("blk.{i}.ffn_latent_up"), up)?,
                                                            norm: moe.latent_norm.as_ref().map(upload_vec).transpose()?,
                                                            width: down.rows,
                                                        }),
                                                        None => None,
                                                    },
                                                })
                                            } else {
                                                None
                                            },
                                        }),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    // A slotted layer that starts with no resident expert gets its fast entry from
                    // the host shapes (kinds, widths, the grouped judgement): its pool tables are
                    // all holes, and a promotion into it later runs the grouped path. The kinds
                    // are the device kinds of a first upload (the host conversion), never the
                    // file kinds: a backend that stores F16 experts as F32 must not stop decode
                    // with an invalid tensor size on this branch.
                    let device_kinds_of = |e: &Expert| -> [crate::backend::QuantType; 3] {
                        let device_kind = |l: &Linear| -> crate::backend::QuantType {
                            match l.packed_weights() {
                                Some((_, bytes)) => {
                                    let file_kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                                    backend
                                        .expert_device_part("slot-kinds", bytes, file_kind, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale)
                                        .map(|(device_type, _, _)| device_type)
                                        .unwrap_or(file_kind)
                                }
                                None => crate::backend::QuantType::F32,
                            }
                        };
                        [
                            device_kind(e.gate.as_ref().unwrap_or(&e.up)),
                            device_kind(&e.up),
                            device_kind(&e.down),
                        ]
                    };
                    let fast = match fast {
                        Some(f) => Some(f),
                        None if slot_layer && moe.experts.first().is_some_and(|e| {
                            let ks = device_kinds_of(e);
                            let (ff, hid) = (e.up.rows, e.up.cols);
                            ff.is_multiple_of(16) && hid.is_multiple_of(16) && [16usize, 64].iter().all(|&b| (e.gate.is_none() || backend.moe_grouped_supported(ks[0], hid, b)) && backend.moe_grouped_supported(ks[1], hid, b) && backend.moe_grouped_supported(ks[2], ff, b))
                        }) => {
                            let e0 = &moe.experts[0];
                            let kinds = device_kinds_of(e0);
                            let grouped = device_moe
                                && [16usize, 64].iter().all(|&b| (e0.gate.is_none() || backend.moe_grouped_supported(kinds[0], e0.up.cols, b)) && backend.moe_grouped_supported(kinds[1], e0.up.cols, b) && backend.moe_grouped_supported(kinds[2], e0.up.rows, b));
                            Some(DeviceMoeFast {
                                router: upload_linear(&format!("blk.{i}.router"), &moe.router)?,
                                gate: None,
                                up: backend.allocate_buffer(4).map_err(|e| e.to_string())?,
                                down: backend.allocate_buffer(4).map_err(|e| e.to_string())?,
                                gate_bias: None,
                                up_bias: None,
                                down_bias: None,
                                gate_scales: None,
                                up_scales: None,
                                down_scales: None,
                                same_gate_up_scales: true,
                                kinds,
                                ff: e0.up.rows,
                                dp4a: false,
                                device: device_moe.then(|| DeviceMoeDevice {
                                    route: self.device_route(moe),
                                    bias: moe.bias.as_ref().map(upload_vec).transpose().ok().flatten(),
                                    shared_gate: moe.shared.as_ref().and_then(|(_, g)| g.as_ref()).map(upload_vec).transpose().ok().flatten(),
                                    grouped,
                                    latent: None,
                                }),
                            })
                        }
                        _ => fast,
                    };
                    // a backend whose expert tables are copies (Vulkan arenas) would hold every expert twice: the experts become slices of the tables
                    let mut experts = experts;
                    if let Some(f) = fast.as_ref() {
                        let mut live: Vec<&mut DeviceExpert> = experts.iter_mut().flatten().collect();
                        if let Some(fg) = f.gate.as_ref() {
                            let mut gates: Vec<&mut crate::backend::DeviceWeight> = live.iter_mut().filter_map(|e| e.gate.as_mut()).collect();
                            let _ = backend.alias_weights_into_table(fg, &mut gates);
                        }
                        let mut ups: Vec<&mut crate::backend::DeviceWeight> = live.iter_mut().map(|e| &mut e.up).collect();
                        let _ = backend.alias_weights_into_table(&f.up, &mut ups);
                        let mut downs: Vec<&mut crate::backend::DeviceWeight> = live.iter_mut().map(|e| &mut e.down).collect();
                        let _ = backend.alias_weights_into_table(&f.down, &mut downs);
                    }
                    if moe.latent.is_some() && !fast.as_ref().is_some_and(|f| f.device.as_ref().is_some_and(|d| d.latent.is_some())) {
                        return Err(format!(
                            "layer {i}: latent-space experts need the device MoE path (grouped expert tables) on this backend; leave FLLM_LATENT unset to run them on the host"
                        ));
                    }
                    // The pool tables of a slotted layer: one entry per expert (null when missing).
                    // The resident weights move into the global slot pool first (allocated once here,
                    // sized from the policy's slot count and this model's expert shapes).
                    let mut experts = experts;
                    if slot_layer {
                        self.install_pool_slots(i, &mut experts, &backend)?;
                    }
                    let slots = if slot_layer {
                        Some(self.build_layer_slots(i, moe, &experts, fast.as_ref(), &backend)?)
                    } else {
                        None
                    };
                    Some(DeviceMoe { experts, shared, fast, slots })
                }
                _ => None,
            };
            let value_moe_dev = match layer.value_moe.as_ref() {
                Some(vm) => {
                    let moe_cfg = self.cfg.moe.as_ref();
                    let softmax = moe_cfg.is_some_and(|m| matches!(m.gating, Gating::Softmax));
                    let normalize = moe_cfg.is_none_or(|m| m.normalize);
                    let scale = moe_cfg.map_or(1.0, |m| m.weight_scale);
                    let route = crate::backend::MoeRoute {
                        sigmoid: !softmax,
                        normalize,
                        scale,
                        eps: 0.0,
                        groups: 0,
                        groups_used: 0,
                        group_top2: false,
                    };
                    let router = upload_linear(&format!("blk.{i}.attn_v_gate"), &vm.router)?;
                    let bias = vm.bias.as_ref().map(upload_vec).transpose()?;
                    let width = self.cfg.kv_heads * self.cfg.value_dim;
                    let linear_quant = |l: &Linear| {
                        l.packed_weights()
                            .map_or(crate::backend::QuantType::F32, |(k, _)| crate::backend::QuantType::from_gguf_type_id(k))
                    };
                    let grouped_precheck = backend.moe_device_available()
                        && vm.experts.first().is_some_and(|e0| {
                            let k0 = linear_quant(e0);
                            vm.experts.iter().all(|e| linear_quant(e) == k0 && e.rows == width && e.cols == self.cfg.hidden && e.bias.is_none())
                                && [16usize, 64].iter().all(|&b| backend.moe_grouped_supported(k0, self.cfg.hidden, b))
                        });
                    let mut v_experts = Vec::with_capacity(vm.experts.len());
                    for (e, w) in vm.experts.iter().enumerate() {
                        let name = format!("blk.{i}.attn_v_exp{e}");
                        v_experts.push(if grouped_precheck { upload_expert_linear(&name, w)? } else { upload_linear(&name, w)? });
                    }
                    let table = if !v_experts.is_empty() {
                        let kind = v_experts[0].quant_type;
                        let same = v_experts.iter().all(|e| e.quant_type == kind && e.rows == width && e.cols == self.cfg.hidden && e.bias.is_none());
                        let ok_kind = matches!(kind.to_gguf_type_id(), 1 | 30 | 2 | 3 | 6 | 7 | 8 | 10..=14 | 16..=23 | 29 | 39 | 40 | 0x8000_0010..=0x8000_0012)
                            && backend.moe_linear_supported(kind, self.cfg.hidden);
                        let id = kind.to_gguf_type_id();
                        let align256 = !matches!(id, 10..=14 | 16..=19 | 21 | 22 | 29) || (self.cfg.hidden.is_multiple_of(256) && width.is_multiple_of(256));
                        let dims_ok = width.is_multiple_of(16) && self.cfg.hidden.is_multiple_of(16) && align256;
                        let grouped = backend.moe_device_available()
                            && [16usize, 64].iter().all(|&b| backend.moe_grouped_supported(kind, self.cfg.hidden, b));
                        let refs: Vec<&crate::backend::DeviceWeight> = v_experts.iter().collect();
                        if same && dims_ok && (ok_kind || grouped) {
                            backend.upload_pointer_table(&refs).ok().map(|tbl| (tbl, kind, ok_kind, grouped))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((ref tbl, ..)) = table {
                        let mut e_mut: Vec<&mut crate::backend::DeviceWeight> = v_experts.iter_mut().collect();
                        let _ = backend.alias_weights_into_table(tbl, &mut e_mut);
                    }
                    Some(DeviceValueMoe {
                        router,
                        bias,
                        experts: v_experts,
                        table,
                        route,
                        used: vm.used,
                        width,
                    })
                }
                None => None,
            };
            let moa_dev = match layer.moa.as_ref() {
                Some(moa) if self.moa_device && Self::moa_experts_ok(moa, self.cfg.hidden) => {
                    let attn_hidden = moa.q[0].rows;
                    let experts = moa.q.len();
                    let upload_set = |tag: &str, ls: &[Linear], rows: usize, cols: usize| -> Result<Option<(ExpertTable, Vec<crate::backend::DeviceWeight>)>, String> {
                        let mut ws = Vec::with_capacity(ls.len());
                        for (e, l) in ls.iter().enumerate() {
                            ws.push(upload_expert_linear(&format!("blk.{i}.attn_moa_{tag}{e}"), l)?);
                        }
                        let kind = ws[0].quant_type;
                        let id = kind.to_gguf_type_id();
                        let ok_kind = matches!(id, 1 | 30 | 2 | 3 | 6 | 7 | 8 | 10..=14 | 16..=23 | 29 | 39 | 40 | 0x8000_0010..=0x8000_0012) && backend.moe_linear_supported(kind, cols);
                        let grouped = backend.moe_device_available() && [16usize, 64].iter().all(|&b| backend.moe_grouped_supported(kind, cols, b));
                        if !ws.iter().all(|w| w.quant_type == kind && w.rows == rows && w.cols == cols && w.bias.is_none()) || !(ok_kind || grouped) {
                            return Ok(None);
                        }
                        let refs: Vec<&crate::backend::DeviceWeight> = ws.iter().collect();
                        let table = backend.upload_pointer_table(&refs).map_err(|e| e.to_string())?;
                        let mut muts: Vec<&mut crate::backend::DeviceWeight> = ws.iter_mut().collect();
                        let _ = backend.alias_weights_into_table(&table, &mut muts);
                        Ok(Some(((table, kind, ok_kind, grouped), ws)))
                    };
                    let q_set = upload_set("q", &moa.q, attn_hidden, self.cfg.hidden)?;
                    let o_set = upload_set("o", &moa.out, self.cfg.hidden, attn_hidden)?;
                    match (q_set, o_set) {
                        (Some((q_table, mut qw)), Some((out_table, ow))) => {
                            qw.extend(ow);
                            Some(DeviceMoa {
                                router: upload_linear(&format!("blk.{i}.attn_moa_router"), &moa.router)?,
                                q_table,
                                out_table,
                                _experts: qw,
                                bias: upload_vec(&moa.bias)?,
                                ones: upload_vec(&vec![1.0f32; self.cfg.hidden])?,
                                route: crate::backend::MoeRoute { sigmoid: false, normalize: true, scale: 1.0, eps: 0.0, groups: 0, groups_used: 0, group_top2: false },
                                experts,
                                top_k: moa.top_k,
                                attn_hidden,
                            })
                        }
                        _ => return Err(format!("layer {i}: the attention experts' formats are not usable by the device kernels on this backend (set FLLM_MOA_HOST=1 to run the layer on the host)")),
                    }
                }
                _ => None,
            };
            let q_low_dev = match layer.q_low.as_ref() {
                Some(ql) => Some((upload_vec(&ql.norm)?, upload_linear(&format!("blk.{i}.attn_q_low"), &ql.wq)?)),
                None => None,
            };
            let ffn_bias_dev = match (&layer.ffn_bias, self.moa_device && self.cfg.moe.is_some()) {
                (Some(b), true) => Some((upload_vec(&vec![1.0f32; self.cfg.hidden])?, upload_vec(b)?)),
                _ => None,
            };
            dev_layers.push(DeviceLayerWeights {
                attn_norm,
                q,
                k,
                v,
                out,
                ffn_norm,
                attn_norm_b: layer.attn_norm.as_ref().and_then(|n| n.bias.as_ref()).map(upload_vec).transpose()?,
                ffn_norm_b: layer.ffn_norm.as_ref().and_then(|n| n.bias.as_ref()).map(upload_vec).transpose()?,
                post_attn_norm_b: layer.post_attn_norm.as_ref().and_then(|n| n.bias.as_ref()).map(upload_vec).transpose()?,
                post_ffn_norm_b: layer.post_ffn_norm.as_ref().and_then(|n| n.bias.as_ref()).map(upload_vec).transpose()?,
                host_layer: false,
                host_ffn: ffn_host_exact,
                host_values: layer.value_moe.is_some() && value_moe_dev.is_none(),
                moa: moa_dev,
                q_low: q_low_dev,
                ffn_bias: ffn_bias_dev,
                res: match (&layer.res, self.attn_res_device) {
                    (Some(r), true) => Some((upload_vec(&r.attn)?, upload_vec(&r.ffn)?)),
                    _ => None,
                },
                attn_gate: layer.attn_gate.as_ref().map(|g| upload_linear(&format!("blk.{i}.attn_gate"), g)).transpose()?,
                zaya: match (&layer.zaya, self.zaya_shape()) {
                    (Some(z), Some(shape)) if self.zaya_device => {
                        zaya_layers += 1;
                        let mut packed: Vec<f32> = Vec::with_capacity(shape.weight_floats());
                        for part in [&z.conv_dw, &z.conv_dw_bias, &z.conv_g, &z.conv_g_bias, &z.temp] {
                            packed.extend_from_slice(part);
                        }
                        let four = |r: &[Vec<f32>; 4]| -> Result<[crate::backend::DeviceBuffer; 4], String> { Ok([upload_vec(&r[0])?, upload_vec(&r[1])?, upload_vec(&r[2])?, upload_vec(&r[3])?]) };
                        Some(DeviceZaya {
                            v_delayed: upload_linear(&format!("blk.{i}.zaya_v_del"), &z.v_delayed)?,
                            weights: upload_vec(&packed)?,
                            res_attn: four(&z.res_attn)?,
                            res_mlp: four(&z.res_mlp)?,
                            router_down: upload_linear(&format!("blk.{i}.zaya_router_down"), &z.router_down)?,
                            router_scale: z.router_scale.as_ref().map(upload_vec).transpose()?,
                            router_norm: upload_vec(&z.router_norm)?,
                            fc1: upload_linear(&format!("blk.{i}.zaya_router_fc1"), &z.fc1)?,
                            fc2: upload_linear(&format!("blk.{i}.zaya_router_fc2"), &z.fc2)?,
                            ordinal: zaya_layers - 1,
                        })
                    }
                    _ => None,
                },
                doge: match (&layer.doge, self.cfg.doge.as_ref()) {
                    (Some(d), Some(_)) if self.doge_device => {
                        let mut dt = d.a.clone();
                        dt.extend_from_slice(&d.dt);
                        Some(DeviceDoge {
                            input_res: upload_vec(&d.input_res)?,
                            post_res: upload_vec(&d.post_res)?,
                            dt: Arc::new(dt),
                            cdmoe: if d.router.is_empty() { None } else { Some((upload_vec(&d.router)?, upload_vec(&d.down)?, upload_vec(&d.up)?)) },
                        })
                    }
                    _ => None,
                },
                attn_norm_gate: match &layer.attn_norm_gate {
                    Some(g) => Some((upload_linear(&format!("blk.{i}.attn_norm_gate_fc1"), &g.0)?, upload_linear(&format!("blk.{i}.attn_norm_gate_fc2"), &g.1)?)),
                    None => None,
                },
                ffn_norm_gate: match &layer.ffn_norm_gate {
                    Some(g) => Some((upload_linear(&format!("blk.{i}.ffn_norm_gate_fc1"), &g.0)?, upload_linear(&format!("blk.{i}.ffn_norm_gate_fc2"), &g.1)?)),
                    None => None,
                },
                attn_sub_norm: layer.attn_sub_norm.as_ref().map(upload_vec).transpose()?,
                ffn_sub_norm: layer.ffn_sub_norm.as_ref().map(upload_vec).transpose()?,
                q_norm,
                k_norm,
                post_attn_norm,
                post_ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                moe: moe_dev,
                value_moe: value_moe_dev,
                delta,
                mla,
                dsa,
                m3,
                ink,
                mamba,
                shortconv,
                mamba1,
                xlstm,
                rglru,
                rwkv,
                kda,
                v4,
                zamba: zamba_dev,
                par_mamba,
                sinks: layer.sinks.clone().map(Arc::new),
                qkv: merged_qkv,
                gate_up: merged_gate_up,
                ple: match layer.gemma.as_ref().and_then(|g| g.ple_parts()) {
                    Some((gate, proj, norm)) => Some((
                        upload_linear_q8(&format!("blk.{i}.inp_gate"), gate)?,
                        upload_linear_q8(&format!("blk.{i}.proj"), proj)?,
                        upload_norm(&format!("blk.{i}.post_norm"), norm)?,
                    )),
                    None => None,
                },
                laurel: match layer.gemma.as_ref().and_then(|g| g.laurel_parts()) {
                    Some((left, right, norm)) => Some(DeviceLaurel {
                        left: upload_linear(&format!("blk.{i}.laurel_l"), left)?,
                        right: upload_linear(&format!("blk.{i}.laurel_r"), right)?,
                        norm: upload_norm(&format!("blk.{i}.laurel_norm"), norm)?,
                        norm_b: norm.bias.as_ref().map(upload_vec).transpose()?,
                    }),
                    None => None,
                },
                out_scale: layer.gemma.as_ref().and_then(|g| g.output_scale()).filter(|&s| s != 1.0),
                v_norm: if self.cfg.value_norm && !layer.kv_shared {
                    Some(upload_vec(&vec![1.0f32; self.cfg.layer_value_dim(i)])?)
                } else {
                    None
                },
            });
            crate::load_progress::layer_done(i + 1, self.layers.len());
        }

        let shortcut_layers = self.layers.iter().filter(|l| l.shortcut.is_some()).count();
        let shortcut_host = self.layers.iter().zip(&dev_layers).filter(|(l, d)| l.shortcut.is_some() && d.moe.is_none()).count();
        if shortcut_host > 0 {
            eprintln!("[fllm-rs] the shortcut experts of {shortcut_host} of {shortcut_layers} layers run on the host (device expert weights are not available for them); the rest of the model runs on the device");
        }
        if ffn_host_blocks.0 > 0 {
            eprintln!("[fllm-rs] the feed-forward blocks of {} of {} layers run on the host: {}", ffn_host_blocks.0, self.layers.len(), ffn_host_blocks.1);
        }
        if host_count > 0 {
            eprintln!(
                "[fllm-rs] {host_count} of {} layers run on the host between the device layers ({})",
                self.layers.len(),
                host_summary.join(", ")
            );
        }
        let final_norm = upload_norm("output_norm", &self.final_norm)?;
        let final_norm_b = self
            .final_norm
            .bias
            .as_ref()
            .map(|b| upload_norm("output_norm_bias", &Norm { weight: b.clone(), bias: None }))
            .transpose()?;
        let head = self.upload_head(&*backend, |l| upload_linear("output_head", l))?;

        // The input rows are built on the host (scaling, image overrides, learned positions),
        // so the token embedding table stays off the device.
        let v4_weights = match (self.v4_device, self.v4.as_deref()) {
            (true, Some(model)) => {
                let vec = |v: &Vec<f32>| upload_norm("", &Norm { weight: v.clone(), bias: None });
                let block = |name: &str, c: &deepseek4::Hc| -> Result<DeviceHc, String> {
                    Ok(DeviceHc { mix: upload_linear(&format!("{name}_fn"), &c.mix)?, base: vec(&c.base)?, scale: vec(&c.scale)? })
                };
                let hc_mult = self.cfg.v4.as_ref().map_or(1, |v| v.hc_mult);
                let attn = model.layers.iter().enumerate().map(|(i, l)| block(&format!("blk.{i}.hc_attn"), &l.hc_attn)).collect::<Result<Vec<_>, _>>()?;
                let ffn = model.layers.iter().enumerate().map(|(i, l)| block(&format!("blk.{i}.hc_ffn"), &l.hc_ffn)).collect::<Result<Vec<_>, _>>()?;
                let head = Some(block("output_hc", &model.head)?);
                let hd = self.cfg.v4.as_ref().map_or(1, |v| v.head_dim);
                Some((DeviceHcModel { attn, ffn, head, ones: vec(&vec![1.0f32; hc_mult * self.cfg.hidden])? }, vec(&vec![1.0f32; hd])?))
            }
            _ => None,
        };
        let (v4_hc, v4_ones) = match v4_weights {
            Some((hc, ones)) => (Some(hc), Some(ones)),
            None => (None, None),
        };
        let hc_weights = match (self.hc_device, self.hc.as_deref(), self.cfg.hc.as_ref()) {
            (true, Some(model), Some(h)) => {
                let vec = |v: &Vec<f32>| upload_norm("", &Norm { weight: v.clone(), bias: None });
                let block = |name: &str, c: &deepseek4::Hc| -> Result<DeviceHc, String> {
                    Ok(DeviceHc { mix: upload_linear(&format!("{name}_fn"), &c.mix)?, base: vec(&c.base)?, scale: vec(&c.scale)? })
                };
                let attn = model.attn.iter().enumerate().map(|(i, c)| block(&format!("blk.{i}.hc_attn"), c)).collect::<Result<Vec<_>, _>>()?;
                let ffn = model.ffn.iter().enumerate().map(|(i, c)| block(&format!("blk.{i}.hc_ffn"), c)).collect::<Result<Vec<_>, _>>()?;
                let head = model.head.as_ref().map(|c| block("output_hc", c)).transpose()?;
                Some(DeviceHcModel { attn, ffn, head, ones: vec(&vec![1.0f32; h.hc_mult * self.cfg.hidden])? })
            }
            _ => v4_hc,
        };
        let q4_weights = match (self.q4_device, self.qwen4.as_deref()) {
            (true, Some(model)) => {
                let vec = |v: &[f32]| upload_norm("", &Norm { weight: v.to_vec(), bias: None });
                let dev = model.upload_device(self, &*backend, &|name: &str, l: &Linear| upload_linear(name, l), &vec)?;
                let table_note = if self.cfg.qwen4.as_ref().is_some_and(|q| q.ple.iter().any(|&f| f)) {
                    "; the hash of the n-gram token ids stays on the host"
                } else {
                    ""
                };
                eprintln!("[fllm-rs] Qwen3.8-Flash-Next runs on the device: streams, gates, n-gram embeddings and token indexer{table_note}");
                Some(dev)
            }
            _ => None,
        };
        let ink2_weights = if self.ink2_device {
            let dev = self.upload_ink2(&*backend)?;
            eprintln!("[fllm-rs] Inkling 2 runs on the device: convolutions, relative-position attention, residual blocks and MoE");
            Some(dev)
        } else {
            None
        };
        let dev_weights = DeviceModelWeights {
            layers: dev_layers,
            final_norm,
            final_norm_b,
            output_res: match (&self.output_res, self.attn_res_device) {
                (Some(score), true) => Some(upload_norm("output_res", &Norm { weight: score.clone(), bias: None })?),
                _ => None,
            },
            head,
            rope: self
                .rope
                .iter()
                .map(|t| (Arc::new(t.cos.clone()), Arc::new(t.sin.clone())))
                .collect(),
            alibi: self.cfg.alibi_slopes.clone().map(Arc::new),
            ple_proj: match self.ple.as_ref() {
                Some(global) => Some(upload_linear_q8("per_layer_model_proj", global.projection())?),
                None => None,
            },
            ple_norm: match self.ple.as_ref() {
                Some(global) => Some(upload_norm("per_layer_proj_norm", &Norm { weight: global.norm().clone(), bias: None })?),
                None => None,
            },
            hc: hc_weights,
            v4_ones,
            q4: q4_weights,
            ink2: ink2_weights,
        };

        // where every layer of this stage runs, for the log, /api/studio/status and the strict device mode (placement.rs)
        {
            use crate::placement::LayerPlace;
            let mut places = Vec::new();
            let mut reasons: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
            let planner_cut = FFN_HOST_FROM.lock().ok().and_then(|slot| *slot).filter(|(layers, _)| *layers == self.layers.len());
            for i in stage.clone() {
                let dl = &dev_weights.layers[i];
                let layer = &self.layers[i];
                if dl.host_layer {
                    *reasons.entry(layer_reasons[i].unwrap_or("no device kernels for this layer").to_owned()).or_default() += 2;
                    places.push(LayerPlace::Host);
                    continue;
                }
                // a recurrent mixer without device kernels for this backend or shape runs on the host while the rest of its layer is on the device
                let mixer_host = match &layer.attn {
                    Attn::Linear(_) => dl.delta.is_none(),
                    Attn::Mamba(_) => dl.mamba.is_none() && dl.par_mamba.is_none(),
                    Attn::Mamba1(_) => dl.mamba1.is_none(),
                    Attn::Xlstm(_) => dl.xlstm.is_none(),
                    Attn::Rglru(_) => dl.rglru.is_none(),
                    _ => false,
                };
                if mixer_host {
                    *reasons.entry("a recurrent (DeltaNet / Mamba) mixer without device kernels for this backend or shape, or FLLM_DELTA_HOST / FLLM_MAMBA_HOST".to_owned()).or_default() += 1;
                }
                // the memory plan keeps the feed-forward weights of the last layers in host memory: the layer has no device feed-forward weights
                let cut = !matches!(layer.ffn, Ffn::None) && dl.ffn_up.is_none() && dl.gate_up.is_none() && dl.moe.is_none();
                if dl.host_ffn || cut {
                    let why = match self.ffn_host_reason(i, layer, arch_ok, clamp_ok) {
                        Some(r) => r.to_owned(),
                        None if planner_cut.is_some_and(|(_, first)| i >= first) => "not enough device memory: the feed-forward weights of these layers stay in host memory; a smaller --ctx or --max-seqs, a smaller quantization or a bigger GPU keeps them on the device".to_owned(),
                        None => "feed-forward block forced to the host".to_owned(),
                    };
                    *reasons.entry(why).or_default() += 1;
                    places.push(if mixer_host { LayerPlace::Host } else { LayerPlace::FfnOnHost });
                } else {
                    places.push(if mixer_host { LayerPlace::MixerOnHost } else { LayerPlace::Device });
                }
            }
            if crate::placement::strict() && !reasons.is_empty() {
                let list = reasons.iter().map(|(r, n)| format!("{r} ({n})")).collect::<Vec<_>>().join("; ");
                return Err(crate::placement::strict_error(&format!("{} of {} operations would run on the CPU: {list}", reasons.values().sum::<usize>(), places.len() * 2)));
            }
            crate::placement::note_layers(places, reasons);
        }

        let mut pool = crate::backend::BufferPool::new(Arc::clone(&backend));
        // FLLM_WORKSPACE_ROWS=N: sizes the buffer pool and CUDA stream scratch upfront so later prefills do not reallocate scratch and invalidate decode graphs
        let env_reserve = std::env::var("FLLM_WORKSPACE_ROWS").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let reserve_rows = env_reserve.unwrap_or(0).min(16384);
        let max_tokens = reserve_rows.max(512);
        let hidden_bytes = max_tokens * self.cfg.hidden * 4;
        let ffn_bytes = max_tokens * self.cfg.ff * 4;
        pool.preallocate(&[
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            ffn_bytes,
            ffn_bytes,
            ffn_bytes,
        ])
        .map_err(|e| e.to_string())?;

        let mut stream = stream;
        if reserve_rows > 0 {
            let wide = self.cfg.hidden.max(self.cfg.ff);
            stream.reserve_workspace(reserve_rows, wide, 2 * wide).map_err(|e| e.to_string())?;
            eprintln!("[fllm-rs] workspace reserved for batches of {reserve_rows} rows (FLLM_WORKSPACE_ROWS)");
        } else if backend.name() == "CUDA" {
            let wide = self.cfg.hidden.max(self.cfg.ff);
            let _ = stream
                .reserve_workspace(2048, wide, wide)
                .or_else(|_| stream.reserve_workspace(512, wide, wide));
        }
        let stream2 = backend.create_stream().ok();
        *self.gpu_stage.backend.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&backend));
        self.backend = Some(backend);
        self.backend_stream = Some(std::sync::Mutex::new(stream));
        self.backend_stream2 = stream2.map(std::sync::Mutex::new);
        self.backend_weights = Some(Arc::new(dev_weights));
        self.backend_kv = Some(kv);
        self.backend_scratch = Some(std::sync::Mutex::new(pool));
        Ok(())
    }

    /// KV-resident: upload every miss of one call in ONE host-to-device
    /// transfer. The host pieces are packed once into the reused staging
    /// Vec (u16 words copied as bytes), uploaded into a scratch device
    /// buffer, then copied piece by piece on the device into the window
    /// pool (stream order, no extra synchronisation). `scratch` is the
    /// per-step BufferPool; the staging buffer is recycled. Returns bytes
    /// uploaded host-to-device (miss bytes, counted once).
    fn kv_resident_upload_copies(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        state: &mut crate::kv_resident::KvResidentState,
        dev_kv: &crate::backend::DeviceKvCache,
        layer: usize,
        copies: &[(usize, usize)],
    ) -> Result<u64, String> {
        if copies.is_empty() {
            return Ok(0);
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        let (fmt_k, fmt_v) = self.kv_formats();
        let kh = self.cfg.layer_kv_heads(layer);
        let kd = self.cfg.layer_head_dim(layer);
        let vd = self.cfg.layer_value_dim(layer);
        let host_off_k = state.host_layout.key_offsets[layer];
        let host_off_v = state.host_layout.value_offsets[layer];
        let win_off_k = state.win_layout.key_offsets[layer];
        let win_off_v = state.win_layout.value_offsets[layer];
        let host_layout_k = crate::kv_format::KvLayout::new(fmt_k, self.pool_blocks * self.block_size, kh, kd);
        let host_layout_v = crate::kv_format::KvLayout::new(fmt_v, self.pool_blocks * self.block_size, kh, vd);
        let win_slots = state.win_slots();
        let win_layout_k = crate::kv_format::KvLayout::new(fmt_k, win_slots, kh, kd);
        let win_layout_v = crate::kv_format::KvLayout::new(fmt_v, win_slots, kh, vd);
        let regions_k = host_layout_k.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
        let regions_v = host_layout_v.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
        let win_regions_k = win_layout_k.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
        let win_regions_v = win_layout_v.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
        let per_copy_bytes: usize = regions_k.iter().chain(regions_v.iter()).map(|&(_, w)| w * 2).sum();
        let need = per_copy_bytes * copies.len();
        if state.staging.len() < need {
            state.staging.resize(need, 0);
        }
        // Pack pieces contiguously; record device destinations.
        let mut pieces: Vec<(bool, usize, usize)> = Vec::with_capacity(copies.len() * (regions_k.len() + regions_v.len()));
        let mut cursor = 0usize;
        for &(logical, slot) in copies {
            for (&(offset, words), &(woff, _)) in regions_k.iter().zip(win_regions_k.iter()) {
                let src = host_off_k + offset + logical * words;
                let dst = &mut state.staging[cursor..cursor + words * 2];
                for (d, w) in dst.chunks_mut(2).zip(&state.host_key[src..src + words]) {
                    d.copy_from_slice(&w.to_le_bytes());
                }
                pieces.push((true, win_off_k + woff + slot * words, words * 2));
                cursor += words * 2;
            }
            for (&(offset, words), &(woff, _)) in regions_v.iter().zip(win_regions_v.iter()) {
                let src = host_off_v + offset + logical * words;
                let dst = &mut state.staging[cursor..cursor + words * 2];
                for (d, w) in dst.chunks_mut(2).zip(&state.host_value[src..src + words]) {
                    d.copy_from_slice(&w.to_le_bytes());
                }
                pieces.push((false, win_off_v + woff + slot * words, words * 2));
                cursor += words * 2;
            }
        }
        // One host-to-device upload into the device staging buffer, then
        // device-to-device copies into the window slots.
        let mut stage_dev = scratch.acquire(need).map_err(err)?;
        stream.upload(&mut stage_dev, &state.staging[..need]).map_err(err)?;
        state.sync_uploads += 1;
        let mut src_off = 0usize;
        for &(is_key, dst_words, len) in &pieces {
            let src = stage_dev.slice(src_off, len).map_err(err)?;
            if is_key {
                let mut dst = dev_kv.key_pool.slice(dst_words * 2, len).map_err(err)?;
                stream.copy_buffer(&mut dst, &src).map_err(err)?;
            } else {
                let mut dst = dev_kv.value_pool.slice(dst_words * 2, len).map_err(err)?;
                stream.copy_buffer(&mut dst, &src).map_err(err)?;
            }
            src_off += len;
        }
        scratch.recycle(stage_dev);
        Ok(need as u64)
    }

    /// KV-resident write-back, deferred: encode this layer's rows with the
    /// device encoder (one encoder for host and window, so a block is byte
    /// identical wherever it lives) and copy the encoded bytes into the
    /// call buffer. Nothing is downloaded here; the call collects once at
    /// its end (`kv_resident_finish_call`), except when a later claim of
    /// this same call evicts a block written here (`kv_resident_prepare`
    /// collects just that layer first).
    ///
    /// The encoder runs into scratch window slots 0..rows of the layer
    /// (chunks of at most the window size), then each row's region pieces
    /// are copied out as whole words. Resident rows are mirrored into
    /// their real slots by the attention path, so the scratch slots never
    /// overwrite live data (slot 0..rows are rewritten by the mirror of
    /// the group that owns them before attention reads them).
    #[allow(clippy::too_many_arguments)]
    fn kv_resident_defer_write(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        state: &mut crate::kv_resident::KvResidentState,
        dev_kv: &crate::backend::DeviceKvCache,
        kvi: usize,
        layer: usize,
        slots: &[usize],
        k_buf: &crate::backend::DeviceBuffer,
        v_buf: &crate::backend::DeviceBuffer,
    ) -> Result<(), String> {
        let rows = slots.len();
        if rows == 0 {
            return Ok(());
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, layer);
        let (fmt_k, fmt_v) = self.kv_formats();
        let kh = self.cfg.layer_kv_heads(owner);
        let kd = self.cfg.layer_head_dim(owner);
        let vd = self.cfg.layer_value_dim(owner);
        let win_k = crate::kv_format::KvLayout::new(fmt_k, state.win_slots(), kh, kd);
        let win_v = crate::kv_format::KvLayout::new(fmt_v, state.win_slots(), kh, vd);
        let rk = win_k.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
        let rv = win_v.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
        let row_kb = rk.iter().map(|&(_, w)| w).sum::<usize>() / self.block_size * 2;
        let row_vb = rv.iter().map(|&(_, w)| w).sum::<usize>() / self.block_size * 2;
        let need = (row_kb + row_vb) * rows;
        state.writeback.resize(state.writeback.len() + need, 0);
        let key_off = state.writeback.len() - need;
        let val_off = key_off + row_kb * rows;
        if state.writeback_dev.as_ref().is_none_or(|b| b.size < state.writeback.len()) {
            // Grow with headroom and carry the rows already copied in this
            // call over (a fresh buffer would lose them).
            let want = state.writeback.len() * 2;
            let fresh = scratch.acquire(want).map_err(err)?;
            if let Some(old) = state.writeback_dev.take() {
                let keep = old.size.min(want);
                let mut dst = fresh.slice(0, keep).map_err(err)?;
                stream.copy_buffer(&mut dst, &old).map_err(err)?;
                scratch.recycle(old);
            }
            state.writeback_dev = Some(fresh);
        }
        let dev = state.writeback_dev.clone().ok_or("kv-resident write-back buffer missing")?;
        let chunk_rows = self.block_size;
        let scratch_base = state.plan.window_blocks * self.block_size;
        // Encode chunk by chunk into scratch slots, copy region pieces out.
        let mut done = 0usize;
        while done < rows {
            let n = (rows - done).min(chunk_rows);
            let scratch_slots: Vec<usize> = (scratch_base..scratch_base + n).collect();
            let k_chunk = act_rows(stream, k_buf, done, n, kh * kd)?;
            let v_chunk = act_rows(stream, v_buf, done, n, kh * vd)?;
            stream.kv_cache_write(dev_kv, kvi, &scratch_slots, &k_chunk, &v_chunk).map_err(err)?;
            // Region-major within the chunk: region i's n pieces are one
            // contiguous run, at chunk_base + (offset of region i in one
            // row) * n. The scatter reads the same layout.
            let mut kcursor = key_off + done * row_kb;
            for &(off, words) in &rk {
                let piece = words / self.block_size * 2;
                let src = dev_kv.key_pool.slice(state.win_layout.key_offsets[owner] * 2 + off * 2 + scratch_base * (words / self.block_size) * 2, piece * n).map_err(err)?;
                let mut dst = dev.slice(kcursor, piece * n).map_err(err)?;
                stream.copy_buffer(&mut dst, &src).map_err(err)?;
                kcursor += piece * n;
            }
            let mut vcursor = val_off + done * row_vb;
            for &(off, words) in &rv {
                let piece = words / self.block_size * 2;
                let src = dev_kv.value_pool.slice(state.win_layout.value_offsets[owner] * 2 + off * 2 + scratch_base * (words / self.block_size) * 2, piece * n).map_err(err)?;
                let mut dst = dev.slice(vcursor, piece * n).map_err(err)?;
                stream.copy_buffer(&mut dst, &src).map_err(err)?;
                vcursor += piece * n;
            }
            done += n;
        }
        state.pending_writes.push(crate::kv_resident::PendingWrite {
            layer,
            slots: slots.to_vec(),
            key_off,
            key_len: row_kb * rows,
            val_off,
            val_len: row_vb * rows,
        });
        Ok(())
    }

    /// KV-resident: collect the deferred write-back of this call: one
    /// download of the whole call buffer (asynchronous where the backend
    /// supports it, one synchronising transfer otherwise), then scatter
    /// the encoded rows into the host copy. `only_layer` restricts the
    /// collect to one layer (the eviction case); `None` collects everything
    /// and recycles the call buffer.
    fn kv_resident_finish_call(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        state: &mut crate::kv_resident::KvResidentState,
        only_layer: Option<usize>,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        if state.pending_writes.is_empty() {
            return Ok(());
        }
        if only_layer.is_none() {
            let total = state.writeback.len();
            if total > 0 {
                if let Some(dev) = &state.writeback_dev.clone() {
                    match stream.download_async(0, &mut state.writeback[..total], dev) {
                        Ok(()) => {
                            state.writeback_slot = Some(0);
                            stream.download_collect(0, &mut state.writeback[..total]).map_err(err)?;
                        }
                        Err(_) => {
                            stream.download(&mut state.writeback[..total], dev).map_err(err)?;
                        }
                    }
                    state.sync_downloads += 1;
                }
            }
            state.writeback_slot = None;
        } else {
            // One layer must become visible now (its block is about to be
            // evicted): download only its rows, synchronising.
            let w = state.pending_writes.iter().find(|w| Some(w.layer) == only_layer).ok_or("kv-resident pending write of the evicting layer missing")?.clone();
            if let Some(dev) = &state.writeback_dev.clone() {
                if state.staging.len() < w.key_len + w.val_len {
                    state.staging.resize(w.key_len + w.val_len, 0);
                }
                let ksrc = dev.slice(w.key_off, w.key_len).map_err(err)?;
                stream.download(&mut state.staging[..w.key_len], &ksrc).map_err(err)?;
                let vsrc = dev.slice(w.val_off, w.val_len).map_err(err)?;
                stream.download(&mut state.staging[w.key_len..w.key_len + w.val_len], &vsrc).map_err(err)?;
                state.sync_downloads += 1;
                state.writeback[w.key_off..w.key_off + w.key_len].copy_from_slice(&state.staging[..w.key_len]);
                state.writeback[w.val_off..w.val_off + w.val_len].copy_from_slice(&state.staging[w.key_len..w.key_len + w.val_len]);
            }
        }
        // Scatter the collected layers into the host copy (encoded words,
        // region by region, as byte slices reinterpreted as words).
        let pending: Vec<crate::kv_resident::PendingWrite> = std::mem::take(&mut state.pending_writes);
        let (fmt_k, fmt_v) = self.kv_formats();
        for w in &pending {
            if only_layer.is_some() && Some(w.layer) != only_layer {
                continue;
            }
            let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, w.layer);
            let kh = self.cfg.layer_kv_heads(owner);
            let kd = self.cfg.layer_head_dim(owner);
            let vd = self.cfg.layer_value_dim(owner);
            let host_off_k = state.host_layout.key_offsets[owner];
            let host_off_v = state.host_layout.value_offsets[owner];
            let host_k = crate::kv_format::KvLayout::new(fmt_k, self.pool_blocks * self.block_size, kh, kd);
            let host_v = crate::kv_format::KvLayout::new(fmt_v, self.pool_blocks * self.block_size, kh, vd);
            let win_k = crate::kv_format::KvLayout::new(fmt_k, state.win_slots(), kh, kd);
            let win_v = crate::kv_format::KvLayout::new(fmt_v, state.win_slots(), kh, vd);
            let rk = host_k.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
            let rv = host_v.block_regions(self.block_size).ok_or("this KV format has blocks that are not whole words")?;
            debug_assert_eq!(Some(rk.iter().map(|&(_, w)| w).sum::<usize>()), win_k.block_regions(self.block_size).map(|r| r.iter().map(|&(_, w)| w).sum::<usize>()));
            debug_assert_eq!(Some(rv.iter().map(|&(_, w)| w).sum::<usize>()), win_v.block_regions(self.block_size).map(|r| r.iter().map(|&(_, w)| w).sum::<usize>()));
            let rows = w.slots.len().max(1);
            for (r, &slot) in w.slots.iter().enumerate() {
                // Region-major within its chunk of one block of rows, as `kv_resident_defer_write` packs them:
                // region i of row r sits at chunk_off + sum_{j<i}(piece_j*chunk_n)
                // + (r - chunk_start)*piece_i, all in bytes.
                let chunk_start = r / self.block_size * self.block_size;
                let chunk_n = (rows - chunk_start).min(self.block_size);
                let within = r - chunk_start;
                let mut kbytes = w.key_off + chunk_start * (w.key_len / rows);
                for &(off, words) in &rk {
                    let piece_b = words / self.block_size * 2;
                    let piece = words / self.block_size;
                    let base = host_off_k + off + (slot / self.block_size) * words + (slot % self.block_size) * piece;
                    let src_b = kbytes + within * piece_b;
                    let src: Vec<u16> = state.writeback[src_b..src_b + piece_b].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                    state.host_key[base..base + piece].copy_from_slice(&src);
                    kbytes += piece_b * chunk_n;
                }
                let mut vbytes = w.val_off + chunk_start * (w.val_len / rows);
                for &(off, words) in &rv {
                    let piece_b = words / self.block_size * 2;
                    let piece = words / self.block_size;
                    let base = host_off_v + off + (slot / self.block_size) * words + (slot % self.block_size) * piece;
                    let src_b = vbytes + within * piece_b;
                    let src: Vec<u16> = state.writeback[src_b..src_b + piece_b].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                    state.host_value[base..base + piece].copy_from_slice(&src);
                    vbytes += piece_b * chunk_n;
                }
            }
        }
        if only_layer.is_some() {
            state.pending_writes = pending.into_iter().filter(|w| Some(w.layer) != only_layer).collect();
        } else {
            state.writeback.clear();
            if let Some(b) = state.writeback_dev.take() {
                scratch.recycle(b);
            }
            state.writeback_slot = None;
        }
        Ok(())
    }

    /// KV-resident: claim `used` blocks for `layer` in its map, copying
    /// misses from the host copy in one staged upload, and rewrite the
    /// block-table rows of `rows_slice` (one row group) into
    /// `remap_scratch`, sized exactly `rows x stride` for this group.
    /// If the claim evicts a block this same call wrote and has not
    /// collected yet, that layer's write-back is collected first (the one
    /// synchronising wait of the eviction case); everything else uploads
    /// from the host copy as it stands.
    #[allow(clippy::too_many_arguments)]
    fn kv_resident_prepare(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        dev_kv: &crate::backend::DeviceKvCache,
        layer: usize,
        used: &[usize],
        outcome: &mut crate::kv_resident::ResolveOutcome,
        remap_scratch: &mut Vec<i64>,
        tables: &[i64],
        tstride: usize,
        rows_slice: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, layer);
        let evicted_written: Vec<usize> = {
            let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
            let state = guard.as_mut().ok_or("kv-resident state missing")?;
            let before = state.maps[owner].resident_set();
            state.maps[owner].resolve(used, outcome).map_err(|e| format!("kv-resident layer {layer}: {e}"))?;
            let after = state.maps[owner].resident_set();
            let mut v = Vec::new();
            for w in &state.pending_writes {
                if w.slots.iter().map(|&sl| sl / self.block_size).any(|b| before.contains(&b) && !after.contains(&b)) {
                    v.push(w.layer);
                }
            }
            v
        };
        for l in evicted_written {
            let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
            let state = guard.as_mut().ok_or("kv-resident state missing")?;
            self.kv_resident_finish_call(stream, scratch, state, Some(l))?;
        }
        {
            let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
            let state = guard.as_mut().ok_or("kv-resident state missing")?;
            let copies: Vec<(usize, usize)> = outcome.copies.clone();
            let bytes = self.kv_resident_upload_copies(stream, scratch, state, dev_kv, layer, &copies)?;
            state.maps[owner].counters.bytes_copied.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            let nrows = rows_slice.end - rows_slice.start;
            remap_scratch.clear();
            remap_scratch.resize(nrows * tstride, -1);
            for (gi, r) in rows_slice.clone().enumerate() {
                let row = &tables[r * tstride..(r + 1) * tstride];
                let dst = &mut remap_scratch[gi * tstride..(gi + 1) * tstride];
                state.maps[owner].remap_row(row, dst);
            }
        }
        // the block table is another one now, for this layer and these rows: the stream must not use the one it staged before
        stream.begin_step();
        Ok(())
    }

    /// Split the row groups of state.per_row (already built by the caller)
    /// into ranges whose unions fit the window, and flatten each group's
    /// union into state.gflat on demand (`kv_resident_group_union`).
    fn kv_resident_row_groups(state: &mut crate::kv_resident::KvResidentState, rows: usize, window_blocks: usize) {
        state.groups.clear();
        if rows == 0 {
            state.groups.push(0..0);
            return;
        }
        let mut serial = state.next_gstamp();
        let mut start = 0usize;
        let mut distinct = 0usize;
        for r in 0..rows {
            let blocks_len = state.per_row[r].len();
            let mut new_blocks = 0usize;
            for i in 0..blocks_len {
                let b = state.per_row[r][i];
                if b < state.gstamp.len() && state.gstamp[b] != serial {
                    new_blocks += 1;
                }
            }
            if distinct + new_blocks > window_blocks && r > start {
                state.groups.push(start..r);
                start = r;
                distinct = 0;
                serial = state.next_gstamp();
            }
            for i in 0..blocks_len {
                let b = state.per_row[r][i];
                if b < state.gstamp.len() && state.gstamp[b] != serial {
                    state.gstamp[b] = serial;
                    distinct += 1;
                }
            }
        }
        if start < rows {
            state.groups.push(start..rows);
        }
        if state.groups.is_empty() {
            state.groups.push(0..0);
        }
    }

    /// Flattened union (first-use order) of `state.per_row[g]` into
    /// `state.gflat` (reused buffer, no allocation per token).
    fn kv_resident_group_union(state: &mut crate::kv_resident::KvResidentState, g: &std::ops::Range<usize>) {
        let serial = state.next_gstamp();
        state.gflat.clear();
        for r in g.clone() {
            for i in 0..state.per_row[r].len() {
                let b = state.per_row[r][i];
                if b < state.gstamp.len() && state.gstamp[b] != serial {
                    state.gstamp[b] = serial;
                    state.gflat.push(b);
                }
            }
        }
    }

    /// Per-row block lists of the standard (non-sparse) read: the read
    /// range of `layer` plus each row's written block, deduped. Reuses the
    /// state's scratch (no per-token allocation).
    #[allow(clippy::too_many_arguments)]
    fn kv_resident_std_per_row(&self, state: &mut crate::kv_resident::KvResidentState, layer: usize, rows: usize, tables: &[i64], stride: usize, lengths: &[i64], slots: &[usize]) {
        state.per_row.clear();
        state.per_row.resize_with(rows, Vec::new);
        for r in 0..rows {
            let serial = state.next_stamp();
            let blocks = &mut state.per_row[r];
            blocks.clear();
            let n = lengths[r] as usize;
            let (start_pos, end_pos) = self.kv_resident_read_range(layer, n);
            if end_pos > 0 {
                for bi in start_pos / self.block_size..=(end_pos - 1) / self.block_size {
                    let b = tables[r * stride + bi];
                    if b >= 0 && (b as usize) < state.stamp.len() && state.stamp[b as usize] != serial {
                        state.stamp[b as usize] = serial;
                        blocks.push(b as usize);
                    }
                }
            }
            let wb = slots[r] / self.block_size;
            if wb < state.stamp.len() && state.stamp[wb] != serial {
                state.stamp[wb] = serial;
                blocks.push(wb);
            }
        }
    }

    /// Per-row block lists of a sparse selection (positions in `ids`,
    /// `width` per row) plus each row's written block. A selected position
    /// without a table block yields `usize::MAX` (the caller errors).
    #[allow(clippy::too_many_arguments)]
    fn kv_resident_selection_blocks(&self, state: &mut crate::kv_resident::KvResidentState, ids: &[i32], width: usize, rows: usize, tables: &[i64], stride: usize, slots: &[usize]) {
        state.per_row.clear();
        state.per_row.resize_with(rows, Vec::new);
        for r in 0..rows {
            let serial = state.next_stamp();
            let blocks = &mut state.per_row[r];
            blocks.clear();
            for &v in &ids[r * width..(r + 1) * width] {
                if v >= 0 {
                    let bi = (v as usize) / self.block_size.max(1);
                    let b = tables.get(r * stride + bi).copied().unwrap_or(-1);
                    if b < 0 {
                        blocks.push(usize::MAX);
                    } else if (b as usize) < state.stamp.len() && state.stamp[b as usize] != serial {
                        state.stamp[b as usize] = serial;
                        blocks.push(b as usize);
                    }
                }
            }
            let wb = slots[r] / self.block_size.max(1);
            if wb < state.stamp.len() && state.stamp[wb] != serial {
                state.stamp[wb] = serial;
                blocks.push(wb);
            }
        }
    }

    /// Mirror one group's resident rows into the window (per-row decision:
    /// a non-resident row keeps only its host copy, which a later claim
    /// copies). Resident rows are written with `kv_cache_write`.
    #[allow(clippy::too_many_arguments)]
    fn kv_resident_mirror(
        &self,
        stream: &mut dyn crate::backend::Stream,
        dev_kv: &crate::backend::DeviceKvCache,
        kvi: usize,
        layer: usize,
        slots: &[usize],
        k_buf: &crate::backend::DeviceBuffer,
        v_buf: &crate::backend::DeviceBuffer,
        layer_kv_heads: usize,
        dk: usize,
        dv: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut mirror: Vec<(usize, usize)> = Vec::new();
        for (r, &logical_slot) in slots.iter().enumerate() {
            if let Some(ws) = self.kv_resident_slot_of(layer, logical_slot) {
                mirror.push((r, ws));
            }
        }
        if mirror.is_empty() {
            return Ok(());
        }
        if mirror.len() == slots.len() {
            let ws: Vec<usize> = mirror.iter().map(|&(_, s)| s).collect();
            stream.kv_cache_write(dev_kv, kvi, &ws, k_buf, v_buf).map_err(err)?;
        } else {
            for &(r, ws) in &mirror {
                let k_row = act_rows(stream, k_buf, r, 1, layer_kv_heads * dk)?;
                let v_row = act_rows(stream, v_buf, r, 1, layer_kv_heads * dv)?;
                stream.kv_cache_write(dev_kv, kvi, &[ws], &k_row, &v_row).map_err(err)?;
            }
        }
        Ok(())
    }

    /// Resident window slot (per layer) of a logical slot, or `None`.
    fn kv_resident_slot_of(&self, layer: usize, logical_slot: usize) -> Option<usize> {
        let owner = crate::kv_geometry::KvPoolLayout::owner(&self.cfg, layer);
        let guard = self.kv_resident.lock().ok()?;
        let state = guard.as_ref()?;
        let block = logical_slot / self.block_size;
        state.maps[owner].slot_of(block).map(|s| s * self.block_size + logical_slot % self.block_size)
    }

    /// Run `attn` per row group of `state.per_row`: claim, upload, remap,
    /// mirror this layer's rows, then attention. Groups whose union fits
    /// the window are claimed in order; a block written in a later layer
    /// of this call can only be evicted here when it is not needed again,
    /// and `kv_resident_prepare` collects its write-back first.
    #[allow(clippy::too_many_arguments)]
    fn kv_resident_run_groups(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        dev_kv: &crate::backend::DeviceKvCache,
        kvi: usize,
        layer: usize,
        rows: usize,
        tables: &[i64],
        stride: usize,
        slots: &[usize],
        lengths: &[i64],
        k_buf: &crate::backend::DeviceBuffer,
        v_buf: &crate::backend::DeviceBuffer,
        q_buf: &crate::backend::DeviceBuffer,
        attn_buf: &mut crate::backend::DeviceBuffer,
        attn_params: &crate::backend::AttentionParams,
        sparse: Option<(&std::sync::Arc<crate::backend::DeviceBuffer>, usize, &KvSparseAttn)>,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut outcome = crate::kv_resident::ResolveOutcome::default();
        let mut remap: Vec<i64> = Vec::new();
        let _ = (rows, lengths);
        let groups: Vec<std::ops::Range<usize>> = {
            let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
            let state = guard.as_mut().ok_or("kv-resident state missing")?;
            Self::kv_resident_row_groups(state, rows, state.plan.window_blocks);
            state.groups.clone()
        };
        let single = groups.len() == 1;
        for g in &groups {
            let gflat: Vec<usize> = {
                let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
                let state = guard.as_mut().ok_or("kv-resident state missing")?;
                Self::kv_resident_group_union(state, g);
                state.gflat.clone()
            };
            self.kv_resident_prepare(stream, scratch, dev_kv, layer, &gflat, &mut outcome, &mut remap, tables, stride, g.clone())?;
            // Mirror this group's rows that are resident now.
            {
                let gslots: Vec<usize> = slots[g.clone()].to_vec();
                let layer_kv_heads = self.cfg.layer_kv_heads(layer);
                let dk = self.cfg.layer_head_dim(layer);
                let dv = self.cfg.layer_value_dim(layer);
                let k_g = act_rows(stream, k_buf, g.start, gslots.len(), layer_kv_heads * dk)?;
                let v_g = act_rows(stream, v_buf, g.start, gslots.len(), layer_kv_heads * dv)?;
                self.kv_resident_mirror(stream, dev_kv, kvi, layer, &gslots, &k_g, &v_g, layer_kv_heads, dk, dv)?;
            }
            if let Some((sel, width, attn)) = &sparse {
                if single {
                    attn(stream, attn_buf, q_buf, dev_kv, &remap, kvi, sel, *width, attn_params)?;
                } else {
                    let start = g.start;
                    let count = g.end - g.start;
                    let q_g = act_rows(stream, q_buf, start, count, attn_params.num_heads * attn_params.head_dim)?;
                    let mut out_g = act_rows(stream, attn_buf, start, count, attn_params.num_heads * attn_params.value_dim)?;
                    let ids_slice: Vec<i32> = {
                        let guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
                        guard.as_ref().map(|st| st.ids[start * width..g.end * width].to_vec()).unwrap_or_default()
                    };
                    let mut sel_buf = scratch.acquire(ids_slice.len() * 4).map_err(err)?;
                    stream.upload(&mut sel_buf, cast_i32_to_u8(&ids_slice)).map_err(err)?;
                    attn(stream, &mut out_g, &q_g, dev_kv, &remap, kvi, &sel_buf, *width, attn_params)?;
                    scratch.recycle(sel_buf);
                }
            } else if single {
                stream.attention_paged(attn_buf, q_buf, dev_kv, &remap, lengths, kvi, attn_params).map_err(err)?;
            } else {
                let glen = lengths[g.clone()].to_vec();
                let q_g = act_rows(stream, q_buf, g.start, g.end - g.start, attn_params.num_heads * attn_params.head_dim)?;
                let mut out_g = act_rows(stream, attn_buf, g.start, g.end - g.start, attn_params.num_heads * attn_params.value_dim)?;
                stream.attention_paged(&mut out_g, &q_g, dev_kv, &remap, &glen, kvi, attn_params).map_err(err)?;
            }
        }
        Ok(())
    }

    /// Read range (start..visible) of one row for `layer` (window/chunk aware),
    /// mirroring `attention_selected`.
    fn kv_resident_read_range(&self, layer: usize, n: usize) -> (usize, usize) {
        let l = &self.layers[layer];
        let start = match l.chunk {
            Some(c) => (n - 1) / c * c,
            None => l.window.map_or(0, |w| n.saturating_sub(w)),
        };
        (start, n)
    }

    /// Forward pass on the accelerator backend. Activations stay on the device from the
    /// embedding upload to the logits download; keys and values are written into the device
    /// KV cache (`kv_cache_write`) and read there by `attention_paged`, so no step moves cache
    /// contents to the host. `key`/`value` (the host cache) are not touched.
    #[allow(clippy::too_many_arguments)]
    fn forward_backend_inner(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        logit_rows: &[usize],
        embeddings: bool,
        overrides: &[(usize, Vec<f32>)],
        capture: Option<&mut Vec<f32>>,
        mut graph: GraphMode<'_>,
    ) -> Result<Vec<f32>, String> {
        use crate::backend::{AttentionParams, RopeParams};
        let rows = ids.len();
        // Visible lengths as i64, built once for this pass: the CUDA library caches host length
        // arrays by their address during a step, so a fresh vector per layer defeats that cache.
        let vis_i64: Option<Vec<i64>> = self
            .row_visible_lengths()
            .filter(|v| v.len() == rows && v.iter().zip(lengths).any(|(&a, &b)| a != b as usize))
            .map(|v| v.iter().map(|&n| n as i64).collect());
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let mtp = usize::from(self.mtp.is_some());
        let max_position = self.max_position();
        // The CPU path's batch checks, minus the host cache sizes.
        // entries per row of the block tables: `stride`, or fewer when the caller packed them (the layers that read them with the full stride are the
        // ones `narrow_tables_ok` rules out)
        let tstride = tables.len().checked_div(rows).unwrap_or(0);
        if rows == 0
            || lengths.len() != rows
            || tables.len() != rows * tstride
            || tstride == 0
            || tstride > self.stride
            || (tstride < self.stride && !self.narrow_tables_ok())
            || ids
                .iter()
                .any(|&id| id < 0 || id as usize >= self.embedding.rows)
            || logit_rows.iter().any(|&row| row >= rows)
        {
            return Err("invalid Rust decoder batch".into());
        }
        if overrides
            .iter()
            .any(|(r, x)| *r >= rows || x.len() != hidden || x.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid image embedding overrides".into());
        }
        let positions3 = self.checked_positions3(rows)?;
        let deepstack = self.checked_deepstack(rows)?;
        let mut positions = Vec::with_capacity(rows);
        let mut slots = Vec::with_capacity(rows);
        for (r, &length) in lengths.iter().enumerate() {
            if length <= 0
                || (length as usize)
                    .checked_add(mtp)
                    .is_none_or(|n| n > max_position)
            {
                return Err("invalid Rust decoder position".into());
            }
            let table = &tables[r * tstride..(r + 1) * tstride];
            let position = length as usize - 1 + mtp;
            let used = (length as usize).div_ceil(self.block_size);
            let current = position / self.block_size;
            if used > tstride || current >= tstride {
                return Err("invalid Rust decoder KV block".into());
            }
            for &block in table[..used].iter().chain(&table[current..=current]) {
                if block < 0 || block as usize >= self.pool_blocks {
                    return Err("invalid Rust decoder KV block".into());
                }
            }
            positions.push(position);
            // Cache slot of this row's current position, written by every attention layer.
            slots.push(table[current] as usize * self.block_size + position % self.block_size);
        }
        // A block table has `self.stride` entries per row, enough for the longest context the server was started with (`--ctx`), and every token row of a
        // prompt chunk carries one: 2000 rows of a 98k-token server are 100 MB of tables to build and upload for each chunk (a 16-user load with 2000-token
        // prompts ran 35 % slower at --ctx 98560 than at 4096, with the same kernels). The batch needs the blocks of its longest row only.
        let compact: Vec<i64>;
        let (tables, stride) = match self.compact_stride(rows, lengths, tstride, &graph) {
            Some(eff) => {
                let mut packed = Vec::with_capacity(rows * eff);
                for r in 0..rows {
                    packed.extend_from_slice(&tables[r * tstride..r * tstride + eff]);
                }
                compact = packed;
                (&compact[..], eff)
            }
            None => (tables, tstride),
        };

        // KV-resident needs full-width tables (remapping rewrites every entry);
        // packed narrow tables would have to be widened per layer. Widen once.
        let kv_widened: Vec<i64>;
        let (tables, stride) = if self.kv_resident_on() {
            if stride < self.stride {
                kv_widened = pad_tables(rows, self.stride, tables);
                (&kv_widened[..], self.stride)
            } else {
                (tables, stride)
            }
        } else {
            (tables, stride)
        };

        let not_ready = "accelerator backend is not initialised";
        let stream_lock = self.backend_stream.as_ref().ok_or(not_ready)?;
        // declared before the lock guard, so that it runs after the guard is released: the stream learns that the pass is over on every way out
        let _step = StepScope(stream_lock);
        let mut stream = stream_lock.lock().map_err(|_| "accelerator stream lock poisoned")?;
        stream.begin_step();
        let dev_weights = self.backend_weights.as_ref().ok_or(not_ready)?;
        let dev_kv = self.backend_kv.as_ref().ok_or(not_ready)?;
        let mut scratch = self
            .backend_scratch
            .as_ref()
            .ok_or(not_ready)?
            .lock()
            .map_err(|_| "accelerator scratch lock poisoned")?;
        let err = |e: crate::backend::BackendError| e.to_string();

        // while a CUDA graph is recorded the residual stream is the graph's own buffer, filled before every launch
        let recording = matches!(graph, GraphMode::Capture(_));
        let mut x_buf = match &graph {
            GraphMode::Capture(io) => io.x_in.clone(),
            GraphMode::Off => scratch.acquire(rows * hidden * 4).map_err(err)?,
        };

        // pipeline stages: the first one embeds, the others continue from the activations of the previous stage
        let first_stage = self.par.as_ref().is_none_or(|p| p.is_first_stage());
        let last_stage = self.par.as_ref().is_none_or(|p| p.is_last_stage());
        // A prompt chunk takes its embedding rows from the copy of the token embedding on the device (the ids are all that is uploaded): gathering, converting and
        // uploading 2000 rows of 3584 floats took 10 ms of host time and a 6 ms copy between two chunks, with the device idle (`FLLM_PREFILL_DEVICE_EMBED=0`
        // keeps the host path). Only where the rows are the plain table rows times a scale: nothing is added to them, no image rows replace them, no
        // layer needs them on the host.
        let embed_dev = if first_stage
            && !recording
            && rows >= DEVICE_EMBED_ROWS
            && overrides.is_empty()
            && dev_weights.hc.is_none()
            && dev_weights.q4.is_none()
            && self.cfg.hybrid.zamba.is_none()
            && self.cfg.zaya.is_none()
            && self.ngram.is_none()
            && stream.async_launches()
            && !std::env::var("FLLM_PREFILL_DEVICE_EMBED").is_ok_and(|v| v == "0")
        {
            self.ahead_embed(&mut **stream)
        } else {
            None
        };
        let mut host_x = if embed_dev.is_some() {
            Vec::new()
        } else if first_stage && self.ngram.is_some() {
            self.ngram_embed(ids, tables, lengths)?
        } else if first_stage {
            self.embed_rows(ids)?
        } else {
            self.par_recv_activations(rows)?
        };
        if first_stage && embed_dev.is_none() {
            if cfg.embedding_scale != 1.0 {
                for v in &mut host_x {
                    *v *= cfg.embedding_scale;
                }
            }
            self.input_affine(&mut host_x);
            for (r, embedding) in overrides {
                host_x[*r * hidden..(*r + 1) * hidden].copy_from_slice(embedding);
            }
            if let Some(table) = &self.position_table {
                let table_rows = table.len() / hidden;
                for (r, &pos) in positions.iter().enumerate() {
                    let idx = pos + cfg.position_offset;
                    if idx >= table_rows {
                        return Err("position is beyond the learned position embeddings".into());
                    }
                    for (v, p) in host_x[r * hidden..(r + 1) * hidden]
                        .iter_mut()
                        .zip(&table[idx * hidden..(idx + 1) * hidden])
                    {
                        *v += p;
                    }
                }
            }
            if let Some(norm) = &self.embd_norm {
                self.norm(&mut host_x, norm);
            }
            if cfg.embedding_norm {
                rms(&mut host_x, &vec![1.0; hidden], cfg.eps);
            }
            self.stash_embeddings(&host_x);
        }
        if let Some(embed) = embed_dev {
            let mut ids_dev = scratch.acquire(rows * 4).map_err(err)?;
            let ids32: Vec<u8> = ids.iter().flat_map(|&id| (id as i32).to_ne_bytes()).collect();
            stream.upload(&mut ids_dev, &ids32).map_err(err)?;
            stream.embed_gather_ids(&embed.table, embed.kind, &ids_dev, &mut x_buf, rows, hidden, embed.scale).map_err(err)?;
            scratch.recycle(ids_dev);
        } else if !recording {
            stream
                .upload_activations(&mut x_buf, &host_x)
                .map_err(err)?;
        }
        // hyper-connections: the residual stream is `hc` copies of the embedding, kept in a buffer of its own (`x_buf` carries the block inputs)
        let hc_dev = dev_weights.hc.as_ref().filter(|_| self.hc_device && !recording);
        let mut hc_streams: Option<crate::backend::DeviceBuffer> = None;
        if let (Some(_), Some(h)) = (hc_dev, self.hc_params()) {
            let mut expanded = Vec::with_capacity(rows * h.hc_mult * hidden);
            for r in 0..rows {
                for _ in 0..h.hc_mult {
                    expanded.extend_from_slice(&host_x[r * hidden..(r + 1) * hidden]);
                }
            }
            let mut buf = scratch.acquire(expanded.len() * 4).map_err(err)?;
            stream.upload(&mut buf, cast_f32_to_u8(&expanded)).map_err(err)?;
            hc_streams = Some(buf);
        }
        let mut hc_block: Option<HcBlock> = None;
        // Qwen3.8-Flash-Next: its streams likewise (the block weights of the layer in flight are kept in `hc_block`)
        let q4_dev = dev_weights.q4.as_ref().filter(|_| self.q4_device && !recording);
        let mut q4_streams: Option<crate::backend::DeviceBuffer> = None;
        let mut q4_block: Option<HcBlock> = None;
        let mut q4_step: Option<qwen4::Q4Step> = None;
        if let (Some(_), Some(qc)) = (q4_dev, cfg.qwen4.as_ref()) {
            let mut expanded = Vec::with_capacity(rows * qc.hc * hidden);
            for r in 0..rows {
                for _ in 0..qc.hc {
                    expanded.extend_from_slice(&host_x[r * hidden..(r + 1) * hidden]);
                }
            }
            let mut buf = scratch.acquire(expanded.len() * 4).map_err(err)?;
            stream.upload(&mut buf, cast_f32_to_u8(&expanded)).map_err(err)?;
            q4_streams = Some(buf);
        }
        // Gemma per-layer inputs (rows x layers x width) from the token ids and the scaled embeddings. On a stream with the operations the whole
        // path runs on the device (no download, one upload of the token part, also inside a recorded graph); otherwise the projection runs on
        // the device and the rest on the host.
        let mut ple_bufs: Vec<Option<crate::backend::DeviceBuffer>> = Vec::new();
        let ple_host = if self.ple_on_device(&**stream, dev_weights) {
            let global = self.ple.as_ref().ok_or("per-layer inputs without a table")?;
            let proj = dev_weights.ple_proj.as_ref().ok_or("per-layer projection is not on the device")?;
            let norm_w = dev_weights.ple_norm.as_ref().ok_or("per-layer norm is not on the device")?;
            let width = global.dim;
            let total = cfg.layers * width;
            let mut projected = scratch.acquire(rows * total * 4).map_err(err)?;
            stream.quantized_linear(&mut projected, &x_buf, proj, proj.bias.as_ref()).map_err(err)?;
            stream.scale_inplace(&mut projected, (cfg.hidden as f32).powf(-0.5)).map_err(err)?;
            // rows x layers slices of `width` values, each normalised with the same weight
            let mut normed = scratch.acquire(rows * total * 4).map_err(err)?;
            stream.rms_norm(&mut normed, &projected, norm_w, cfg.eps).map_err(err)?;
            scratch.recycle(projected);
            stream.scale_inplace(&mut normed, 0.5f32.sqrt()).map_err(err)?;
            // + the token-identity part, already scaled by sqrt(width) * sqrt(1/2) on the host
            let ident = match &graph {
                GraphMode::Capture(io) => io.ple_in.clone().ok_or("the graph has no per-layer input buffer")?,
                GraphMode::Off => {
                    let host = self.ple_identity(ids)?.ok_or("per-layer inputs without a table")?;
                    let mut buf = scratch.acquire(rows * total * 4).map_err(err)?;
                    stream.upload(&mut buf, cast_f32_to_u8(&host)).map_err(err)?;
                    buf
                }
            };
            stream.residual_add(&mut normed, &ident, 1.0).map_err(err)?;
            if !recording {
                scratch.recycle(ident);
            }
            for (i, dev_layer) in dev_weights.layers.iter().enumerate() {
                if dev_layer.ple.is_none() {
                    ple_bufs.push(None);
                    continue;
                }
                let mut buf = scratch.acquire(rows * width * 4).map_err(err)?;
                stream.take_columns(&mut buf, &normed, total, i * width, rows, width).map_err(err)?;
                ple_bufs.push(Some(buf));
            }
            scratch.recycle(normed);
            None
        } else {
            match (self.ple.as_ref(), dev_weights.ple_proj.as_ref()) {
            (Some(global), Some(proj)) if !recording => {
                let total = cfg.layers * global.dim;
                let mut projected_buf = scratch.acquire(rows * total * 4).map_err(err)?;
                stream.quantized_linear(&mut projected_buf, &x_buf, proj, proj.bias.as_ref()).map_err(err)?;
                let mut projected = vec![0.0f32; rows * total];
                stream.download(cast_f32_to_u8_mut(&mut projected), &projected_buf).map_err(err)?;
                scratch.recycle(projected_buf);
                self.ple_inputs_from(ids, projected)?
            }
            (Some(_), _) => self.ple_inputs(ids, &host_x)?,
            _ => None,
            }
        };
        // every layer's slice of them goes up now, while the device has nothing queued: an upload between the layers would wait for the
        // work recorded before it
        if let (Some(inputs), Some(global)) = (ple_host.as_deref(), self.ple.as_ref()) {
            let width = global.dim;
            let total = cfg.layers * width;
            for (i, dev_layer) in dev_weights.layers.iter().enumerate() {
                if dev_layer.ple.is_none() || dev_layer.host_layer {
                    ple_bufs.push(None);
                    continue;
                }
                let mut layer_in = vec![0.0f32; rows * width];
                for r in 0..rows {
                    layer_in[r * width..(r + 1) * width].copy_from_slice(&inputs[r * total + i * width..r * total + (i + 1) * width]);
                }
                let mut buf = scratch.acquire(rows * width * 4).map_err(err)?;
                stream.upload(&mut buf, cast_f32_to_u8(&layer_in)).map_err(err)?;
                ple_bufs.push(Some(buf));
            }
        }
        if !recording {
            debug_sum(&mut **stream, "embd", &x_buf);
        }

        let layer_check = std::env::var_os("FLLM_LAYER_CHECK").is_some() && !recording;
        let delta_shape = self.delta_shape();
        let mamba_shape = self.mamba_shape();
        let mamba1_shape = self.mamba1_shape();
        let xlstm_shape = self.xlstm_shape();
        let rglru_shape = self.rglru_shape();
        let rwkv_shape = self.rwkv_shape();
        let kda_shape = self.kda_shape();
        // RWKV-7: the values of layer 0 of this pass, read by the value residual of every later layer
        let mut rwkv_v_first: Option<crate::backend::DeviceBuffer> = None;
        let mut delta_plan: Option<Vec<DeltaPlanRun>> = None;
        // the norm of the next layer (or the final norm), when the residual add of this layer's feed-forward block already computed it
        let mut carried_norm: Option<crate::backend::DeviceBuffer> = None;
        // Kimi K3 attention residuals: the finished block sums (`res_nb` of up to `res_cap`, each `rows x hidden`) side by side in one buffer
        let res_block = if self.attn_res_device { cfg.attn_res } else { None };
        let res_cap = res_block.map_or(0, |b| self.layers.len() / b.max(1) + 1);
        let mut res_blocks = match res_block {
            Some(_) => Some(scratch.acquire(res_cap * rows * hidden * 4).map_err(err)?),
            None => None,
        };
        let mut res_nb = 0usize;
        // LongCat-Flash: the shortcut experts of the layer before, added after the feed-forward block of the layer that follows
        let mut pending_shortcut_dev: Option<crate::backend::DeviceBuffer> = None;
        // ZAYA: the router state of the layer before
        let mut zaya_prev: Option<crate::backend::DeviceBuffer> = None;
        // FLLM_LAYER_CHECK: the input of the layer that made the shortcut experts, for the host run of the pair
        let mut check_pair: Option<Vec<f32>> = None;
        // selection of the lightning indexer of the last layer that has one (the layers after it without an indexer reuse it)
        let mut dsa_sel: Option<crate::backend::DeviceBuffer> = None;
        // the head GEMM reads the final norm output directly when every row's logits are wanted in order
        let head_direct = head_copy_fused() && logit_rows.len() == rows && logit_rows.iter().enumerate().all(|(j, &r)| j == r);
        // FLLM_ACT_CHECK=1: the residual stream is inspected after every layer of the first passes (largest value, NaN / Inf)
        let act_check = !recording && act_check_pass();
        let mut act_stats: Vec<(f32, u32)> = Vec::new();
        let stage = self.stage_range();
        // a pipeline stage's device cache holds its own layers only: layer `i` is `i - kv_base` there
        let kv_base = self.kv_base();
        // tensor parallelism: the output and down projections give partial sums; the fused residual-add kernels cannot take them
        let tp = self.par.as_ref().is_some_and(|p| p.tp_size() > 1);
        if !recording {
            self.prepare_layer_tap(rows);
        }
        let loop_count = cfg.num_loops.max(1);
        if loop_count > 1 && self.par.as_ref().is_some_and(|p| p.pp_size() > 1) {
            return Err("looped transformers (num_loops > 1) are unsupported with pipeline parallelism".into());
        }
        if self.v4_device {
            let streams = hc_streams.as_mut().ok_or("DeepSeek-V4 needs the residual streams on the device")?;
            self.v4_device_layers(&mut **stream, &mut scratch, dev_weights, streams, &mut x_buf, ids, &positions, tables, lengths)?;
        }
        if self.ink2_device {
            let di = dev_weights.ink2.as_ref().ok_or("Inkling2 device weights missing")?;
            self.ink2_device_layers(&mut **stream, &mut scratch, di, &dev_weights.final_norm, &mut x_buf, &positions, &slots, tables, lengths, dev_kv, recording)?;
        }
        for loop_idx in 0..loop_count {
            let kv_offset = loop_idx * self.layers.len();
        for (i, layer) in self.layers.iter().enumerate().filter(|_| !self.v4_device && !self.ink2_device) {
            if !stage.contains(&i) {
                continue;
            }
            let kvi = kv_offset + i - kv_base;
            let dev_layer = &dev_weights.layers[i];
            let layer_heads = cfg.layer_heads(i);
            let layer_kv_heads = cfg.layer_kv_heads(i);
            let dk = cfg.layer_head_dim(i);
            let dv = cfg.layer_value_dim(i);
            if dev_layer.host_layer {
                // no kernels for this layer: the host reference code runs it (host KV cache, host recurrent state)
                let mut host_x = vec![0.0f32; rows * hidden];
                stream.download(cast_f32_to_u8_mut(&mut host_x), &x_buf).map_err(err)?;
                let mut trace = crate::cpu_profile::Trace::new(false, rows);
                self.host_layers(i..i + 1, kv_offset, &mut host_x, &positions, tables, lengths, key, value, &mut trace, ple_host.as_deref(), &mut Vec::new())?;
                if !recording {
                    self.record_layer_tap_host(i, &host_x, rows);
                }
                stream.upload(&mut x_buf, cast_f32_to_u8(&host_x)).map_err(err)?;
                continue;
            }
            // FLLM_LAYER_CHECK=1: every device layer is also run by the host reference on the same input (debugging)
            let check_in = if layer_check {
                let mut host_x = vec![0.0f32; rows * hidden];
                stream.download(cast_f32_to_u8_mut(&mut host_x), &x_buf).map_err(err)?;
                Some(host_x)
            } else {
                None
            };
            if let Some(ink) = &dev_layer.ink {
                // Inkling: the whole layer (attention with convolutions, feed-forward) is one device function; the convolution histories are recurrent state
                if delta_plan.is_none() {
                    delta_plan = Some(self.state_plan(cfg.layers, self.ink_layer_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.inkling_layer_device(&mut **stream, &mut scratch, i, kvi, dev_layer, ink, &mut x_buf, (&slots, tables, lengths), plan, dev_kv)?;
                if let Some(host_in) = check_in {
                    self.layer_check(&mut **stream, (i, i), kv_offset, &x_buf, host_in, &positions, tables, lengths, key, value)?;
                }
                if !recording {
                    self.record_layer_tap_device(i, &mut **stream, &mut scratch, &x_buf, rows)?;
                }
                continue;
            }
            if let (Some(hcd), Some(streams)) = (hc_dev, hc_streams.as_ref()) {
                hc_block = Some(self.hc_enter(&mut **stream, &mut scratch, &hcd.attn[i], &hcd.ones, streams, &mut x_buf, rows)?);
            }
            if let (Some(q4), Some(streams)) = (q4_dev, q4_streams.as_mut()) {
                let ql = &q4.layers[i];
                if let Some(ple) = &ql.ple {
                    if delta_plan.is_none() {
                        let shape = delta_shape.as_ref().ok_or("an n-gram embedding without DeltaNet layers")?;
                        delta_plan = Some(self.delta_plan(shape, tables, lengths)?);
                    }
                    let plan = delta_plan.as_deref().unwrap_or(&[]);
                    self.q4_ple_device(&mut **stream, &mut scratch, (i, ple), plan, streams, ids, tables, lengths)?;
                }
                q4_block = Some(self.q4_enter(&mut **stream, &mut scratch, &ql.attn, streams, &mut x_buf, rows)?);
            }
            let mut normed_buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
            // parallel residual: the attention branch joins the residual stream only after the feed-forward input is taken from it
            let parallel = cfg.parallel_residual;
            let mut deferred_branch: Option<crate::backend::DeviceBuffer> = None;
            // the feed-forward norm of this layer, when the output projection's residual add already computed it
            let mut ffn_pre: Option<crate::backend::DeviceBuffer> = None;

            // Kimi K3: the attention branch reads a softmax mixture of the earlier block sums and the running sum; a new block starts every `block` layers
            let res_in = match (res_block, &dev_layer.res, res_blocks.as_mut()) {
                (Some(block), Some((attn_score, _)), Some(blocks)) => {
                    let mut mixed = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    if res_nb == 0 {
                        stream.copy_buffer(&mut mixed, &x_buf).map_err(err)?;
                    } else {
                        stream.attn_res_mix(&mut mixed, &x_buf, blocks, attn_score, rows, hidden, res_nb, cfg.eps).map_err(err)?;
                    }
                    if i % block == 0 {
                        stream.copy_columns(blocks, res_cap * rows * hidden, res_nb * rows * hidden, &x_buf, 1, rows * hidden).map_err(err)?;
                        res_nb += 1;
                        stream.zero_buffer(&mut x_buf).map_err(err)?;
                    }
                    Some(mixed)
                }
                _ => None,
            };
            // Zamba2: the shared block's output joins the stream in front of the layer's norm (the residual stream itself stays as it is)
            let zamba_in = match &dev_layer.zamba {
                Some(dz) => {
                    if let Some(carried) = carried_norm.take() {
                        scratch.recycle(carried);
                    }
                    let shared = self.zamba_device(&mut **stream, &mut scratch, dz, (i, kvi), layer, &x_buf, (&positions, &slots, tables, lengths), dev_kv, dev_weights)?;
                    let mut sum = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    stream.copy_buffer(&mut sum, &x_buf).map_err(err)?;
                    stream.residual_add(&mut sum, &shared, 1.0).map_err(err)?;
                    scratch.recycle(shared);
                    Some(sum)
                }
                None => res_in,
            };
            if let Some(carried) = carried_norm.take() {
                scratch.recycle(std::mem::replace(&mut normed_buf, carried));
            } else if let Some(norm_buf) = &dev_layer.attn_norm {
                device_norm(&mut **stream, cfg.norm, &mut normed_buf, zamba_in.as_ref().unwrap_or(&x_buf), norm_buf, dev_layer.attn_norm_b.as_ref(), cfg.eps, self.groups)?;
                if let Some(sum) = zamba_in {
                    scratch.recycle(sum);
                }
            } else {
                stream.copy_buffer(&mut normed_buf, &x_buf).map_err(err)?;
            }

            if let Some(g) = &dev_layer.attn_norm_gate {
                Self::device_norm_gate(&mut **stream, &mut scratch, g, &mut normed_buf, rows)?;
            }
            // Doge: the residual stream is scaled per channel before the attention output joins it
            if let Some(dd) = &dev_layer.doge {
                stream.channel_scale(&mut x_buf, &dd.input_res, rows, hidden).map_err(err)?;
            }
            if i == 0 {
                debug_sum(&mut **stream, "attn_norm-0", &normed_buf);
            }
            let mut laurel_buf = if let Some(dl) = &dev_layer.laurel {
                let mut low = scratch.acquire(rows * dl.left.rows * 4).map_err(err)?;
                stream.quantized_linear(&mut low, &normed_buf, &dl.left, dl.left.bias.as_ref()).map_err(err)?;
                let mut back = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.quantized_linear(&mut back, &low, &dl.right, dl.right.bias.as_ref()).map_err(err)?;
                scratch.recycle(low);
                device_post_norm_inplace(
                    &mut **stream,
                    &mut scratch,
                    cfg.norm,
                    &mut back,
                    Some(&dl.norm),
                    dl.norm_b.as_ref(),
                    cfg.post_eps,
                    self.groups,
                )?;
                stream.residual_add(&mut back, &normed_buf, 1.0).map_err(err)?;
                Some(back)
            } else {
                None
            };
            let std_qkv = match (&dev_layer.q, &dev_layer.k, &dev_layer.v) {
                (Some(q), Some(k), Some(v)) => Some((q, k, Some(v))),
                (Some(q), Some(k), None) if dev_layer.host_values || dev_layer.value_moe.is_some() || layer.k_eq_v => Some((q, k, None)),
                // the layer reads the cache of an earlier layer: only the query is projected (the key weight is a placeholder)
                (Some(q), None, None) if layer.kv_shared => Some((q, q, None)),
                // one matrix for all three: the merged path below replaces the individual projections
                _ if dev_layer.qkv.is_some() => dev_layer.qkv.as_ref().map(|m| (&m.weight, &m.weight, Some(&m.weight))),
                _ => None,
            };
            if std_qkv.is_some() || dev_layer.mla.is_some() {
                // the latent cache has its own buffers (device_mla_latent); these stay placeholders there
                let lat = self.mla_latent && dev_layer.mla.is_some();
                let (q_bytes, k_bytes, v_bytes) = if lat {
                    (4, 4, 4)
                } else {
                    (rows * layer_heads * dk * 4, rows * layer_kv_heads * dk * 4, rows * layer_kv_heads * dv * 4)
                };
                let mut q_buf = scratch.acquire(q_bytes).map_err(err)?;
                let mut k_buf = scratch.acquire(k_bytes).map_err(err)?;
                let mut v_buf = scratch.acquire(v_bytes).map_err(err)?;
                let mut latent_attn: Option<crate::backend::DeviceBuffer> = None;
                // A.X-K2: `[normalised, raw]` low-rank query, the input of the query projection and of the output gate
                let mut axk2_cat: Option<crate::backend::DeviceBuffer> = None;
                // normalized low-rank query of a layer with a lightning indexer (the indexer queries are projected from it)
                let mut q_low_dev: Option<crate::backend::DeviceBuffer> = None;

                let mut gate_buf = None;
                // JetMoE: the experts chosen for each row (ids, gate weights), kept for the output projection
                let mut moa_route: Option<(crate::backend::DeviceBuffer, crate::backend::DeviceBuffer)> = None;
                if let Some((q_w, k_w, v_w)) = std_qkv {
                // 4-bit q/k/v: the three GEMMs leave FP16 and one kernel adds the bias, rotates q and k and writes k and v into the cache
                let mut fused_qkv = false;
                let plain_kv = !layer.kv_shared && !layer.k_eq_v && layer.moa.is_none() && layer.q_low.is_none() && layer.diff.is_none() && layer.zaya.is_none() && dev_layer.v_norm.is_none() && cfg.value_scale == 1.0;
                if plain_kv
                    && !self.kv_resident_on()
                    && positions3.is_none()
                    && cfg.rope.dims > 0
                    && cfg.layer_rotates(i)
                    && self.kv_kind == 1
                    && dev_layer.q_norm.is_none()
                    && dev_layer.k_norm.is_none()
                    && dev_layer.qkv.is_none()
                    && !layer.output_gate
                    && cfg.qkv_clip.is_none()
                    && q_w.quant_type.q4z_group().is_some()
                    && k_w.quant_type.q4z_group().is_some()
                    && v_w.is_some_and(|w| w.quant_type.q4z_group().is_some())
                {
                    let v_w = v_w.ok_or("missing value projection")?;
                    let ok = stream.linear_f16_out(&mut q_buf, &normed_buf, q_w).map_err(err)?
                        && stream.linear_f16_out(&mut k_buf, &normed_buf, k_w).map_err(err)?
                        && stream.linear_f16_out(&mut v_buf, &normed_buf, v_w).map_err(err)?;
                    if ok {
                        let (cos, sin) = &dev_weights.rope[layer.rope_table];
                        let rope_params = RopeParams {
                            heads: layer_heads,
                            kv_heads: layer_kv_heads,
                            dim: dk,
                            rope_dim: cfg.layer_rope_dims(i),
                            neox: cfg.rope.neox,
                            cos: Arc::clone(cos),
                            sin: Arc::clone(sin),
                        };
                        let mut q_rot = scratch.acquire(rows * cfg.heads * dk * 4).map_err(err)?;
                        fused_qkv = stream
                            .rope_kv_write_f16(
                                &mut q_rot,
                                &q_buf,
                                &k_buf,
                                &v_buf,
                                [q_w.bias.as_ref(), k_w.bias.as_ref(), v_w.bias.as_ref()],
                                dev_kv,
                                kvi,
                                &positions,
                                &slots,
                                &rope_params,
                            )
                            .map_err(err)?;
                        if !fused_qkv {
                            return Err("the fused rope and cache write failed after the q/k/v GEMMs left half precision".into());
                        }
                        // q_buf (the half-precision q) is not needed any more; attention reads the rotated q
                        scratch.recycle(std::mem::replace(&mut q_buf, q_rot));
                    }
                }
                // merged q/k/v (FLLM_MERGE_PROJ): one GEMM; the blocks are rotated and cached by one kernel when it covers the layer, else split into dense arrays
                let mut merged_done = false;
                let mut merged_fused = false;
                if let Some(mq) = &dev_layer.qkv {
                    let (nq, nk, nv) = (mq.parts[0], mq.parts[1], mq.parts[2]);
                    let can_fuse = plain_kv
                        && !self.kv_resident_on()
                        && positions3.is_none()
                        && cfg.rope.dims > 0
                        && cfg.layer_rotates(i)
                        && self.kv_kind == 1
                        && !cfg.qk_norm_after_rope
                        && (qk_norm_rope_fusion() || (dev_layer.q_norm.is_none() && dev_layer.k_norm.is_none()))
                        && dev_layer.q_norm.as_ref().is_none_or(|w| w.size == dk * 4)
                        && dev_layer.k_norm.as_ref().is_none_or(|w| w.size == dk * 4)
                        && dev_layer.q_norm.is_some() == dev_layer.k_norm.is_some()
                        && std::env::var_os("FLLM_DEBUG_SUMS").is_none();
                    let mut qkv = scratch.acquire(rows * (nq + nk + nv) * 4).map_err(err)?;
                    stream
                        .quantized_linear(&mut qkv, &normed_buf, &mq.weight, if can_fuse { None } else { mq.weight.bias.as_ref() })
                        .map_err(err)?;
                    if can_fuse {
                        let (cos, sin) = &dev_weights.rope[layer.rope_table];
                        let rope_params = RopeParams {
                            heads: layer_heads,
                            kv_heads: layer_kv_heads,
                            dim: dk,
                            rope_dim: cfg.layer_rope_dims(i),
                            neox: cfg.rope.neox,
                            cos: Arc::clone(cos),
                            sin: Arc::clone(sin),
                        };
                        merged_fused = stream
                            .rope_kv_write_qkv(
                                &mut q_buf,
                                &qkv,
                                [nq, nk, nv],
                                mq.weight.bias.as_ref(),
                                dev_layer.q_norm.as_ref(),
                                dev_layer.k_norm.as_ref(),
                                cfg.eps,
                                dev_kv,
                                kvi,
                                &positions,
                                &slots,
                                &rope_params,
                            )
                            .map_err(err)?;
                        if !merged_fused {
                            return Err("the fused rope and cache write declined after the merged q/k/v GEMM".into());
                        }
                    } else if !stream.split_columns([&mut q_buf, &mut k_buf, &mut v_buf], &qkv, rows, [nq, nk, nv]).map_err(err)? {
                        return Err("the backend cannot split a merged q/k/v result".into());
                    }
                    scratch.recycle(qkv);
                    merged_done = true;
                }
                // q, k and v from one launch of the tensor-core GEMV where the three are dense 16-bit projections of a decode-sized batch
                let mut grouped_done = false;
                if !fused_qkv && !merged_done && !layer.output_gate && !layer.kv_shared && !layer.k_eq_v && layer.value_moe.is_none() && layer.moa.is_none() && layer.q_low.is_none() && rows <= 16 {
                    if let (Some(v_w), false) = (v_w, group_off()) {
                        grouped_done = stream
                            .linear_group(
                                &mut [&mut q_buf, &mut k_buf, &mut v_buf],
                                &normed_buf,
                                &[q_w, k_w, v_w],
                                &[q_w.bias.as_ref(), k_w.bias.as_ref(), v_w.bias.as_ref()],
                            )
                            .map_err(err)?;
                    }
                }
                // gated attention: the projection holds queries and gates; attention runs on the queries
                if !fused_qkv {
                if merged_done || grouped_done {
                    // q, k and v are ready
                } else if layer.output_gate {
                    let mut projected = scratch.acquire(rows * cfg.heads * dk * 8).map_err(err)?;
                    let mut gate = scratch.acquire(rows * cfg.heads * dk * 4).map_err(err)?;
                    stream
                        .quantized_linear(&mut projected, &normed_buf, q_w, q_w.bias.as_ref())
                        .map_err(err)?;
                    stream
                        .split_q_gate(&mut q_buf, &mut gate, &projected, rows, cfg.heads, dk, cfg.arch.starts_with("qwen35"))
                        .map_err(err)?;
                    scratch.recycle(projected);
                    gate_buf = Some(gate);
                } else if let Some((norm, wq)) = &dev_layer.q_low {
                    let width = norm.size / 4;
                    let mut low = scratch.acquire(rows * width * 4).map_err(err)?;
                    stream.quantized_linear(&mut low, &normed_buf, q_w, q_w.bias.as_ref()).map_err(err)?;
                    device_rms_inplace(&mut **stream, &mut scratch, &mut low, Some(norm), cfg.eps, 1)?;
                    stream.quantized_linear(&mut q_buf, &low, wq, wq.bias.as_ref()).map_err(err)?;
                    scratch.recycle(low);
                } else if let Some(mo) = &dev_layer.moa {
                    moa_route = Some(self.moa_query_device(&mut **stream, &mut scratch, mo, &normed_buf, &mut q_buf, rows)?);
                } else {
                stream
                    .quantized_linear(&mut q_buf, &normed_buf, q_w, q_w.bias.as_ref())
                    .map_err(err)?;
                }
                if !merged_done && !grouped_done && !layer.kv_shared {
                stream
                    .quantized_linear(&mut k_buf, &normed_buf, k_w, k_w.bias.as_ref())
                    .map_err(err)?;
                }
                if merged_done || grouped_done {
                } else if let Some(v_w) = v_w {
                    stream
                        .quantized_linear(&mut v_buf, &normed_buf, v_w, v_w.bias.as_ref())
                        .map_err(err)?;
                } else if let (Some(vm_dev), Some(vm)) = (&dev_layer.value_moe, &layer.value_moe) {
                    self.value_moe_device(&mut **stream, &mut scratch, vm_dev, vm, &normed_buf, &mut v_buf, rows)?;
                } else if let Some(vm) = &layer.value_moe {
                    let mut host_normed = vec![0.0f32; rows * hidden];
                    stream.download(cast_f32_to_u8_mut(&mut host_normed), &normed_buf).map_err(err)?;
                    let values = self.value_moe_forward(vm, &host_normed)?;
                    stream.upload(&mut v_buf, cast_f32_to_u8(&values)).map_err(err)?;
                } else if layer.k_eq_v {
                    // the values are the keys before their norm and rotation
                    stream.copy_buffer(&mut v_buf, &k_buf).map_err(err)?;
                }
                if !merged_done {
                    // Gemma 4 / 3n: every value head is RMS-normalised without a weight
                    device_rms_inplace(&mut **stream, &mut scratch, &mut v_buf, dev_layer.v_norm.as_ref(), cfg.eps, 1)?;
                }
                // MiMo-V2: the values are scaled before they enter the cache
                if cfg.value_scale != 1.0 && !layer.kv_shared {
                    stream.scale_inplace(&mut v_buf, cfg.value_scale).map_err(err)?;
                }
                if let Some(clip) = cfg.qkv_clip {
                    for buf in [&mut q_buf, &mut k_buf, &mut v_buf] {
                        stream.clamp(buf, clip).map_err(err)?;
                    }
                }

                // DiffLlama: the cache stores [v[g % m], v[m + g % m]] per key head
                if layer.diff.is_some() {
                    let mut expanded = scratch.acquire(rows * layer_kv_heads * dv * 4).map_err(err)?;
                    stream.diff_expand_v(&mut expanded, &v_buf, rows, layer_kv_heads, dk).map_err(err)?;
                    scratch.recycle(std::mem::replace(&mut v_buf, expanded));
                }
                // ZAYA: convolutions over time, residual paths, L2 norm and the delayed value half replace the plain projections
                if let (Some(dz), Some(shape)) = (&dev_layer.zaya, self.zaya_shape()) {
                    if delta_plan.is_none() {
                        let count = self.layers.iter().filter(|l| l.zaya.is_some()).count();
                        delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                    }
                    let plan = delta_plan.as_deref().unwrap_or(&[]);
                    let resets = self.delta_claim(dz.ordinal, plan)?;
                    let runs: Vec<crate::backend::DeltaRun<'_>> =
                        plan.iter().zip(&resets).map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset }).collect();
                    let half = shape.value_width() / 2;
                    let mut v_delayed = scratch.acquire(rows * half * 4).map_err(err)?;
                    stream.quantized_linear(&mut v_delayed, &normed_buf, &dz.v_delayed, dz.v_delayed.bias.as_ref()).map_err(err)?;
                    let mut q_out = scratch.acquire(rows * shape.heads * shape.head_dim * 4).map_err(err)?;
                    let mut k_out = scratch.acquire(rows * shape.kv_heads * shape.head_dim * 4).map_err(err)?;
                    let mut v_out = scratch.acquire(rows * shape.value_width() * 4).map_err(err)?;
                    let offset = dz.ordinal * shape.layer_state_bytes();
                    stream.zaya_cca(&shape, &dz.weights, &runs, offset, &q_buf, &k_buf, &v_buf, &v_delayed, &mut q_out, &mut k_out, &mut v_out).map_err(err)?;
                    scratch.recycle(v_delayed);
                    scratch.recycle(std::mem::replace(&mut q_buf, q_out));
                    scratch.recycle(std::mem::replace(&mut k_buf, k_out));
                    scratch.recycle(std::mem::replace(&mut v_buf, v_out));
                }
                if i == 0 {
                    debug_sum(&mut **stream, "Qcur-0 (proj+bias)", &q_buf);
                    debug_sum(&mut **stream, "Kcur-0 (proj+bias)", &k_buf);
                    debug_sum(&mut **stream, "Vcur-0 (proj+bias)", &v_buf);
                }
                // QK norm, rotary embedding and cache write in one kernel (FLLM_FUSE_QK_NORM_ROPE; per-head norm weights, norm before the rotation)
                let mut qk_fused = merged_fused;
                if qk_norm_rope_fusion()
                    && !self.kv_resident_on()
                    && positions3.is_none()
                    && !qk_fused
                    && !layer.kv_shared
                    && !cfg.qk_norm_after_rope
                    && cfg.rope.dims > 0
                    && cfg.layer_rotates(i)
                    && (dev_layer.q_norm.is_some() || dev_layer.k_norm.is_some())
                    && dev_layer.q_norm.as_ref().is_none_or(|w| w.size == dk * 4)
                    && dev_layer.k_norm.as_ref().is_none_or(|w| w.size == dk * 4)
                    && dev_layer.q_norm.is_some() == dev_layer.k_norm.is_some()
                    && std::env::var_os("FLLM_DEBUG_SUMS").is_none()
                {
                    let (cos, sin) = &dev_weights.rope[layer.rope_table];
                    let rope_params = RopeParams {
                        heads: layer_heads,
                        kv_heads: layer_kv_heads,
                        dim: dk,
                        rope_dim: cfg.layer_rope_dims(i),
                        neox: cfg.rope.neox,
                        cos: Arc::clone(cos),
                        sin: Arc::clone(sin),
                    };
                    qk_fused = stream
                        .rope_kv_write_qknorm(
                            &mut q_buf,
                            &k_buf,
                            &v_buf,
                            dev_layer.q_norm.as_ref(),
                            dev_layer.k_norm.as_ref(),
                            cfg.eps,
                            dev_kv,
                            kvi,
                            &positions,
                            &slots,
                            &rope_params,
                        )
                        .map_err(err)?;
                }
                if !cfg.qk_norm_after_rope && !qk_fused {
                    device_rms_inplace(&mut **stream, &mut scratch, &mut q_buf, dev_layer.q_norm.as_ref(), cfg.eps, 1)?;
                    device_rms_inplace(&mut **stream, &mut scratch, &mut k_buf, dev_layer.k_norm.as_ref(), cfg.eps, 1)?;
                }
                // rotary embedding and the cache write in one kernel (f16 cache, nothing between them)
                let mut kv_written = qk_fused && !self.kv_resident_on();
                if cfg.rope.dims > 0 && cfg.layer_rotates(i) && !qk_fused {
                    let (cos, sin) = &dev_weights.rope[layer.rope_table];
                    let rope_params = RopeParams {
                        heads: layer_heads,
                        kv_heads: layer_kv_heads,
                        dim: dk,
                        rope_dim: cfg.layer_rope_dims(i),
                        neox: cfg.rope.neox,
                        cos: Arc::clone(cos),
                        sin: Arc::clone(sin),
                    };
                    if let (Some(p3), Some(axis_tables)) = (&positions3, self.mrope_axis_tables()) {
                        // M-RoPE: one rope call per position axis, each rotating only the lanes of its axis
                        for (axis, (cos, sin)) in axis_tables.iter().enumerate() {
                            let axis_positions: Vec<usize> = p3.iter().map(|p| p[axis] as usize).collect();
                            let axis_params = RopeParams { cos: Arc::clone(cos), sin: Arc::clone(sin), ..rope_params.clone() };
                            stream.rope(&mut q_buf, &mut k_buf, &axis_positions, &axis_params).map_err(err)?;
                        }
                    } else {
                        if !self.kv_resident_on() && !cfg.qk_norm_after_rope && !layer.kv_shared && layer.diff.is_none() && layer.zaya.is_none() && std::env::var_os("FLLM_DEBUG_SUMS").is_none() {
                            kv_written = stream
                                .rope_kv_write(&mut q_buf, &k_buf, &v_buf, dev_kv, kvi, &positions, &slots, &rope_params)
                                .map_err(err)?;
                        }
                        if !kv_written {
                            stream
                                .rope(&mut q_buf, &mut k_buf, &positions, &rope_params)
                                .map_err(err)?;
                        }
                    }
                }
                if i == 0 {
                    debug_sum(&mut **stream, "Qcur-0 (rope)", &q_buf);
                    debug_sum(&mut **stream, "Kcur-0 (rope)", &k_buf);
                }
                if cfg.qk_norm_after_rope {
                    device_rms_inplace(&mut **stream, &mut scratch, &mut q_buf, dev_layer.q_norm.as_ref(), cfg.eps, 1)?;
                    device_rms_inplace(&mut **stream, &mut scratch, &mut k_buf, dev_layer.k_norm.as_ref(), cfg.eps, 1)?;
                }
                if self.kv_resident_on() && cfg.layer_kv_source(i).is_none() {
                    // Deferred write-back (encoded once on the device, one
                    // download per call at the end); the attention below
                    // claims+mirs per group. Sparse layers claim their
                    // selection there instead of this read range.
                    let sparse_std = self.dsa_device && (dev_layer.dsa.is_some() || layer.dsa_shared);
                    {
                        let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
                        let state = guard.as_mut().ok_or("kv-resident state missing")?;
                        if !sparse_std {
                            self.kv_resident_std_per_row(state, i, rows, tables, stride, lengths, &slots);
                        } else {
                            state.per_row.clear();
                            state.per_row.resize_with(rows, Vec::new);
                            for r in 0..rows {
                                let wb = slots[r] / self.block_size;
                                state.per_row[r].clear();
                                state.per_row[r].push(wb);
                            }
                        }
                        self.kv_resident_defer_write(&mut **stream, &mut scratch, state, dev_kv, kvi, i, &slots, &k_buf, &v_buf)?;
                    }
                } else if !kv_written && cfg.layer_kv_source(i).is_none() {
                    stream
                        .kv_cache_write(dev_kv, kvi, &slots, &k_buf, &v_buf)
                        .map_err(err)?;
                }
                }
                if let (Some((beta, context)), true) = (
                    cfg.attn_temperature,
                    !cfg.temperature_nope_only || !cfg.layer_rotates(i),
                ) {
                    if rows == 1 {
                        let steps = (positions[0] + cfg.temperature_offset) / context;
                        let scale = 1.0 + beta * (1.0 + steps as f32).ln();
                        device_scale_inplace(&mut **stream, &mut scratch, &mut q_buf, scale)?;
                    } else {
                        let elem_bytes = if stream.act_dtype().is_narrow() { 2 } else { 4 };
                        let row_bytes = layer_heads * dk * elem_bytes;
                        for (r, &position) in positions.iter().enumerate() {
                            let steps = (position + cfg.temperature_offset) / context;
                            let scale = 1.0 + beta * (1.0 + steps as f32).ln();
                            if (scale - 1.0).abs() >= 1e-7 {
                                let mut q_row = q_buf.slice(r * row_bytes, row_bytes).map_err(err)?;
                                device_scale_inplace(&mut **stream, &mut scratch, &mut q_row, scale)?;
                            }
                        }
                    }
                }
                } else if let (true, Some(dm), Some(mc)) = (lat, &dev_layer.mla, cfg.mla.as_ref()) {
                    latent_attn = Some(self.device_mla_latent(
                        &mut **stream,
                        &mut scratch,
                        dm,
                        mc,
                        layer,
                        i,
                        dev_weights,
                        dev_kv,
                        &normed_buf,
                        &positions,
                        &slots,
                        tables,
                        lengths,
                    )?);
                } else if let (Some(dm), Some(mc)) = (&dev_layer.mla, cfg.mla.as_ref()) {
                    // multi-head latent attention, expanded: projections as GEMMs, the data movement in two small kernels, then
                    // rotary embedding, cache write and attention like any other layer
                    let shape = crate::backend::MlaShape { heads: cfg.heads, nope: mc.nope, rope: mc.rope, value: mc.value, kv_lora: mc.kv_lora };
                    let mut q_full = scratch.acquire(rows * cfg.heads * dk * 4).map_err(err)?;
                    if let Some((down, norm)) = &dm.q_a {
                        let mut low = scratch.acquire(rows * down.rows * 4).map_err(err)?;
                        stream.quantized_linear(&mut low, &normed_buf, down, down.bias.as_ref()).map_err(err)?;
                        let raw = if cfg.mla_q_gate {
                            let mut raw = scratch.acquire(rows * down.rows * 4).map_err(err)?;
                            stream.copy_buffer(&mut raw, &low).map_err(err)?;
                            Some(raw)
                        } else {
                            None
                        };
                        device_rms_inplace(&mut **stream, &mut scratch, &mut low, Some(norm), cfg.eps, 1)?;
                        if let Some(raw) = raw {
                            let rank = down.rows;
                            let mut cat = scratch.acquire(rows * 2 * rank * 4).map_err(err)?;
                            stream.copy_columns(&mut cat, 2 * rank, 0, &low, rows, rank).map_err(err)?;
                            stream.copy_columns(&mut cat, 2 * rank, rank, &raw, rows, rank).map_err(err)?;
                            scratch.recycle(raw);
                            stream.quantized_linear(&mut q_full, &cat, &dm.q, dm.q.bias.as_ref()).map_err(err)?;
                            axk2_cat = Some(cat);
                        } else {
                            stream.quantized_linear(&mut q_full, &low, &dm.q, dm.q.bias.as_ref()).map_err(err)?;
                        }
                        if dev_layer.dsa.is_some() {
                            q_low_dev = Some(low);
                        } else {
                            scratch.recycle(low);
                        }
                    } else {
                        stream.quantized_linear(&mut q_full, &normed_buf, &dm.q, dm.q.bias.as_ref()).map_err(err)?;
                    }
                    let width = mc.kv_lora + mc.rope;
                    let mut kv_a = scratch.acquire(rows * width * 4).map_err(err)?;
                    stream.quantized_linear(&mut kv_a, &normed_buf, &dm.kv_a, dm.kv_a.bias.as_ref()).map_err(err)?;
                    let mut latent = scratch.acquire(rows * mc.kv_lora * 4).map_err(err)?;
                    stream.mla_latent(&mut latent, &kv_a, rows, mc.kv_lora, width).map_err(err)?;
                    device_rms_inplace(&mut **stream, &mut scratch, &mut latent, Some(&dm.kv_a_norm), cfg.eps, 1)?;
                    let mut kv = scratch.acquire(rows * cfg.heads * (mc.nope + mc.value) * 4).map_err(err)?;
                    let kv_b = dm.kv_b.as_ref().ok_or("the up projection of the expanded MLA cache is not on the device")?;
                    stream.quantized_linear(&mut kv, &latent, kv_b, kv_b.bias.as_ref()).map_err(err)?;
                    stream.mla_assemble(&mut q_buf, &mut k_buf, &mut v_buf, &q_full, &kv_a, &kv, rows, &shape).map_err(err)?;
                    for buf in [q_full, kv_a, latent, kv] {
                        scratch.recycle(buf);
                    }
                    let (cos, sin) = &dev_weights.rope[layer.rope_table];
                    let rope_params = RopeParams {
                        heads: cfg.heads,
                        kv_heads: cfg.kv_heads,
                        dim: dk,
                        rope_dim: mc.rope,
                        neox: cfg.rope.neox,
                        cos: Arc::clone(cos),
                        sin: Arc::clone(sin),
                    };
                    // a latent attention without rotary values (GLM-5-Next, Kimi-Linear, Kimi K3) stores the keys as assembled
                    if mc.rotary && mc.rope > 0 {
                        stream.rope(&mut q_buf, &mut k_buf, &positions, &rope_params).map_err(err)?;
                    }
                    if self.kv_resident_on() {
                        // Written blocks only; the sparse selection below
                        // claims its blocks per group.
                        let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
                        let state = guard.as_mut().ok_or("kv-resident state missing")?;
                        state.per_row.clear();
                        state.per_row.resize_with(rows, Vec::new);
                        for r in 0..rows {
                            state.per_row[r].clear();
                            state.per_row[r].push(slots[r] / self.block_size);
                        }
                        self.kv_resident_defer_write(&mut **stream, &mut scratch, state, dev_kv, kvi, i, &slots, &k_buf, &v_buf)?;
                    } else {
                        stream.kv_cache_write(dev_kv, kvi, &slots, &k_buf, &v_buf).map_err(err)?;
                    }
                }

                if let Some(g_w) = &dev_layer.attn_gate {
                    let mut gate = scratch.acquire(rows * layer_heads * dv * 4).map_err(err)?;
                    stream.quantized_linear(&mut gate, axk2_cat.as_ref().unwrap_or(&normed_buf), g_w, g_w.bias.as_ref()).map_err(err)?;
                    if let Some(cat) = axk2_cat.take() {
                        scratch.recycle(cat);
                    }
                    gate_buf = Some(gate);
                }
                dump_device(&mut **stream, "q", i, &q_buf, rows * layer_heads * dk);
                let mut attn_buf = match latent_attn.take() {
                    Some(buf) => buf,
                    None => scratch.acquire(rows * layer_heads * dv * 4).map_err(err)?,
                };
                let attn_params = AttentionParams {
                    num_heads: layer_heads,
                    num_kv_heads: layer_kv_heads,
                    head_dim: dk,
                    value_dim: dv,
                    stride,
                    block_size: self.block_size,
                    scale: cfg.layer_attention_scale(i).unwrap_or(1.0 / (dk as f32).sqrt()),
                    softcap: cfg.attention_softcap,
                    window: layer.window,
                    chunk: layer.chunk,
                    sinks: dev_layer.sinks.clone(),
                    alibi_slopes: dev_weights.alibi.clone(),
                    prefix_unresident: self.kv_resident_on(),
                };
                if !lat {
                    let read_layer = kv_offset + crate::kv_geometry::KvPoolLayout::owner(cfg, i) - kv_base;
                    if let Some(m3) = &dev_layer.m3 {
                        self.minimax3_sparse_attention(&mut **stream, &mut scratch, m3, dev_weights, layer.rope_table, &normed_buf, &q_buf, &mut attn_buf, dev_kv, read_layer, &positions, &slots, tables, lengths, &attn_params)?;
                    } else if self.dsa_device && (dev_layer.dsa.is_some() || layer.dsa_shared) {
                        // sparse attention: the lightning indexer picks the positions of every row (its own layer's, or the layer before's), attention reads those only
                        let (ic, mc, dp) = (cfg.indexer.as_ref(), cfg.mla.as_ref(), self.dsa_params());
                        let (Some(ic), Some(mc), Some(dp)) = (ic, mc, dp) else { return Err("sparse attention without an indexer configuration".into()) };
                        if let Some(ds) = &dev_layer.dsa {
                            let low = q_low_dev.take().ok_or("the sparse-attention indexer needs the low-rank query")?;
                            let mut iq = scratch.acquire(rows * ic.heads * ic.dim * 4).map_err(err)?;
                            stream.quantized_linear(&mut iq, &low, &ds.q_b, ds.q_b.bias.as_ref()).map_err(err)?;
                            scratch.recycle(low);
                            let mut ik_raw = scratch.acquire(rows * ic.dim * 4).map_err(err)?;
                            stream.quantized_linear(&mut ik_raw, &normed_buf, &ds.k, ds.k.bias.as_ref()).map_err(err)?;
                            let mut ik = scratch.acquire(rows * ic.dim * 4).map_err(err)?;
                            stream.layer_norm(&mut ik, &ik_raw, &ds.k_norm, Some(&ds.k_norm_bias), ic.norm_eps).map_err(err)?;
                            scratch.recycle(ik_raw);
                            if ic.rope_last {
                                // the rotated values are the last ones of the head: move them to the front of queries and keys alike
                                let mut moved = scratch.acquire(rows * ic.dim * 4).map_err(err)?;
                                stream.rotate_heads(&mut moved, &ik, ic.dim, mc.rope).map_err(err)?;
                                scratch.recycle(std::mem::replace(&mut ik, moved));
                                let mut moved = scratch.acquire(rows * ic.heads * ic.dim * 4).map_err(err)?;
                                stream.rotate_heads(&mut moved, &iq, ic.dim, mc.rope).map_err(err)?;
                                scratch.recycle(std::mem::replace(&mut iq, moved));
                            }
                            let mut iw = scratch.acquire(rows * ic.heads * 4).map_err(err)?;
                            stream.quantized_linear(&mut iw, &normed_buf, &ds.proj, ds.proj.bias.as_ref()).map_err(err)?;
                            let (cos, sin) = &dev_weights.rope[layer.rope_table];
                            let rope_params = RopeParams { heads: ic.heads, kv_heads: 1, dim: ic.dim, rope_dim: mc.rope, neox: ic.neox, cos: Arc::clone(cos), sin: Arc::clone(sin) };
                            if mc.rotary && mc.rope > 0 {
                                stream.rope(&mut iq, &mut ik, &positions, &rope_params).map_err(err)?;
                            }
                            let mut sel = scratch.acquire(rows * dp.sel_width() * 4).map_err(err)?;
                            let mut store = ds.store.clone();
                            let gate = match &ds.pool {
                                Some((gate_w, _)) => {
                                    let mut g = scratch.acquire(rows * ic.dim * 4).map_err(err)?;
                                    stream.quantized_linear(&mut g, &normed_buf, gate_w, gate_w.bias.as_ref()).map_err(err)?;
                                    Some(g)
                                }
                                None => None,
                            };
                            stream.dsa_select(&mut sel, &mut store, &iq, &ik, gate.as_ref(), ds.pool.as_ref().map(|(_, ape)| ape), &iw, &slots, tables, lengths, &dp).map_err(err)?;
                            if let Some(g) = gate {
                                scratch.recycle(g);
                            }
                            for buf in [iq, ik, iw] {
                                scratch.recycle(buf);
                            }
                            if let Some(old) = dsa_sel.replace(sel) {
                                scratch.recycle(old);
                            }
                        }
                        let sel = dsa_sel.as_ref().ok_or_else(|| format!("layer {i} shares the sparse-attention selection of the layer before, which did not run"))?;
                        if self.kv_resident_on() {
                            // `sel` holds POSITIONS. Claim each group's selected
                            // blocks, upload misses, remap only that group's
                            // rows, then run that group's attention.
                            let width = dp.sel_width();
                            {
                                let mut bytes = vec![0u8; sel.size];
                                stream.download(&mut bytes, sel).map_err(err)?;
                                let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
                                let state = guard.as_mut().ok_or("kv-resident state missing")?;
                                state.ids.clear();
                                state.ids.extend(bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)));
                                let ids: Vec<i32> = state.ids.clone();
                                self.kv_resident_selection_blocks(state, &ids, width, rows, tables, stride, &slots);
                                if state.per_row.iter().flatten().any(|&b| b == usize::MAX) {
                                    return Err(format!("kv-resident layer {i}: a selected position has no block in its row table"));
                                }
                            }
                            let read_layer_c = read_layer;
                            let attn = move |stream: &mut dyn crate::backend::Stream, out: &mut crate::backend::DeviceBuffer, q: &crate::backend::DeviceBuffer, kv: &crate::backend::DeviceKvCache, remap: &[i64], _kvi: usize, selb: &crate::backend::DeviceBuffer, w: usize, params: &crate::backend::AttentionParams| -> Result<(), String> {
                                stream.dsa_attention(out, q, kv, remap, read_layer_c, selb, w, params).map_err(|e| e.to_string())
                            };
                            let sel_arc = std::sync::Arc::new(sel.clone());
                            // The helper needs a DeviceBuffer view of the selection; clone the handle.
                            let sel_buf = sel.clone();
                            self.kv_resident_run_groups(&mut **stream, &mut scratch, dev_kv, read_layer, i, rows, tables, stride, &slots, lengths, &k_buf, &v_buf, &q_buf, &mut attn_buf, &attn_params, Some((&sel_arc, width, &attn)))?;
                            let _ = sel_buf;
                            // The helper uploads per-group selections itself; the
                            // single-group case re-uploaded them from state.ids.
                        } else {
                            stream.dsa_attention(&mut attn_buf, &q_buf, dev_kv, tables, read_layer, sel, dp.sel_width(), &attn_params).map_err(err)?;
                        }
                    } else if let Some(ix) = q4_dev.and_then(|q| q.layers[i].index.as_ref()) {
                        // Qwen3.8-Flash-Next: the token indexer picks the best blocks of tokens (and the unfinished last block) of every row
                        if q4_step.is_none() {
                            q4_step = Some(self.q4_step(&mut **stream, &mut scratch, &positions, tables, lengths)?);
                        }
                        let step = q4_step.as_ref().ok_or("token indexer step vanished")?;
                        let width = self.q4_dsa_params().ok_or("token indexer configuration missing")?.sel_width();
                        let sel = self.q4_select_device(&mut **stream, &mut scratch, ix, step, &dev_weights.rope[layer.rope_table], &normed_buf, (i, &positions, &slots, tables, lengths))?;
                        if self.kv_resident_on() {
                            // `sel` holds POSITIONS. Per group: claim, upload,
                            // remap that group's rows, run its attention.
                            {
                                let mut bytes = vec![0u8; sel.size];
                                stream.download(&mut bytes, &sel).map_err(err)?;
                                let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
                                let state = guard.as_mut().ok_or("kv-resident state missing")?;
                                state.ids.clear();
                                state.ids.extend(bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)));
                                let ids: Vec<i32> = state.ids.clone();
                                self.kv_resident_selection_blocks(state, &ids, width, rows, tables, stride, &slots);
                                if state.per_row.iter().flatten().any(|&b| b == usize::MAX) {
                                    return Err(format!("kv-resident layer {i}: a selected position has no block in its row table"));
                                }
                            }
                            let read_layer_c = read_layer;
                            let attn = move |stream: &mut dyn crate::backend::Stream, out: &mut crate::backend::DeviceBuffer, q: &crate::backend::DeviceBuffer, kv: &crate::backend::DeviceKvCache, remap: &[i64], _kvi: usize, selb: &crate::backend::DeviceBuffer, w: usize, params: &crate::backend::AttentionParams| -> Result<(), String> {
                                stream.dsa_attention(out, q, kv, remap, read_layer_c, selb, w, params).map_err(|e| e.to_string())
                            };
                            let sel_arc = std::sync::Arc::new(sel.clone());
                            self.kv_resident_run_groups(&mut **stream, &mut scratch, dev_kv, read_layer, i, rows, tables, stride, &slots, lengths, &k_buf, &v_buf, &q_buf, &mut attn_buf, &attn_params, Some((&sel_arc, width, &attn)))?;
                        }
                        scratch.recycle(sel);
                    } else if let (Some(dd), Some(dc)) = (&dev_layer.doge, cfg.doge.as_ref()) {
                        stream.doge_attention(&mut attn_buf, &q_buf, dev_kv, tables, lengths, read_layer, &attn_params, &dd.dt, dc.keep).map_err(err)?;
                    } else if let Some(vis) = vis_i64.as_deref() {
                        // Block-diffusion pass (and prefix-LM style masks): a row attends `vis[r]`
                        // positions, which may exceed its own length inside the current block.
                        if self.kv_resident_on() {
                            return Err("block diffusion needs the whole KV cache on the device: start without --kv-resident".into());
                        }
                        stream
                            .attention_block(&mut attn_buf, &q_buf, dev_kv, tables, lengths, vis, read_layer, &attn_params)
                            .map_err(err)?;
                    } else if self.kv_resident_on() {
                        // Per group: claim this group's blocks, remap only its
                        // rows, mirror, then run its paged attention. The
                        // per-row read sets survived in the state from the
                        // write block (sparse layers rebuilt theirs above).
                        let sparse_std_here = self.dsa_device && (dev_layer.dsa.is_some() || layer.dsa_shared);
                        if sparse_std_here {
                            // The selection branch above already ran this
                            // layer's groups; nothing to do here.
                        } else {
                            self.kv_resident_run_groups(&mut **stream, &mut scratch, dev_kv, read_layer, i, rows, tables, stride, &slots, lengths, &k_buf, &v_buf, &q_buf, &mut attn_buf, &attn_params, None)?;
                        }
                    } else {
                        stream
                            .attention_paged(&mut attn_buf, &q_buf, dev_kv, tables, lengths, read_layer, &attn_params)
                            .map_err(err)?;
                    }
                }
                dump_device(&mut **stream, "attnout", i, &attn_buf, rows * layer_heads * dv);
                if let Some((lambda, scale)) = layer.diff {
                    let mut mixed = scratch.acquire(rows * (layer_heads / 2) * dv * 4).map_err(err)?;
                    stream.diff_attn_mix(&mut mixed, &attn_buf, rows, layer_heads, dv, lambda, scale, cfg.eps).map_err(err)?;
                    scratch.recycle(std::mem::replace(&mut attn_buf, mixed));
                }
                if let Some(gate) = gate_buf.take() {
                    match (layer.gate_per_head, cfg.attn_gate) {
                        // one gate value per head and row (Laguna, Step-3.5)
                        (true, crate::config::AttnGate::Sigmoid) => stream.head_gate_mul(&mut attn_buf, &gate, dv, None).map_err(err)?,
                        (true, crate::config::AttnGate::Softplus(beta)) => stream.head_gate_mul(&mut attn_buf, &gate, dv, Some(beta)).map_err(err)?,
                        (false, crate::config::AttnGate::Sigmoid) => stream.sigmoid_gate_mul(&mut attn_buf, &gate).map_err(err)?,
                        (false, crate::config::AttnGate::Softplus(beta)) => stream.softplus_gate_mul(&mut attn_buf, &gate, beta).map_err(err)?,
                    }
                    scratch.recycle(gate);
                }
                // BitNet: an RMS norm over all heads of the attention output, in front of the output projection
                device_rms_inplace(&mut **stream, &mut scratch, &mut attn_buf, dev_layer.attn_sub_norm.as_ref(), cfg.eps, 1)?;
                if i == 0 {
                    debug_sum(&mut **stream, "kqv_out-0", &attn_buf);
                }

                let mut out_buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                let out_w = dev_layer.out.as_ref().ok_or("attention layer without a device output projection")?;
                // the feed-forward norm (and the activation format of its first GEMM) can join the residual add of the output projection
                let ffn_target = if cfg.gated_norm_rank == 0 && cfg.attn_res.is_none() && dev_layer.zaya.is_none() && dev_layer.moa.is_none() && !tp && hc_dev.is_none() && q4_dev.is_none() && dev_layer.par_mamba.is_none() && dev_layer.post_attn_norm.is_none() && dev_layer.laurel.is_none() && !parallel && !matches!(layer.ffn, Ffn::None) && matches!(cfg.norm, NormKind::Rms) && dev_layer.ffn_norm_b.is_none() && self.groups == 1 {
                    dev_layer
                        .ffn_norm
                        .as_ref()
                        .map(|w| (w, dev_layer.ffn_gate.as_ref().or(dev_layer.ffn_up.as_ref())))
                } else {
                    None
                };
                let mut fused = false;
                if let Some((norm_w, first)) = ffn_target {
                    let mut pre = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    if stream
                        .quantized_linear_add_norm(&mut x_buf, &attn_buf, out_w, out_w.bias.as_ref(), cfg.residual_scale, norm_w, cfg.eps, &mut pre, first)
                        .map_err(err)?
                    {
                        ffn_pre = Some(pre);
                        fused = true;
                    } else {
                        scratch.recycle(pre);
                    }
                }
                // the output projection is added straight into the residual stream when nothing sits between them
                if !fused {
                    fused = !tp
                        && dev_layer.zaya.is_none()
                        && dev_layer.moa.is_none()
                        && dev_layer.post_attn_norm.is_none()
                        && dev_layer.laurel.is_none()
                        && !parallel
                        && stream
                            .quantized_linear_add(&mut x_buf, &attn_buf, out_w, out_w.bias.as_ref(), cfg.residual_scale)
                            .map_err(err)?;
                }
                if !fused {
                    if let (Some(mo), Some((ids, weights))) = (&dev_layer.moa, moa_route.take()) {
                        self.moa_out_device(&mut **stream, &mut scratch, mo, &attn_buf, &ids, &weights, &mut out_buf, rows)?;
                        scratch.recycle(ids);
                        scratch.recycle(weights);
                    } else {
                    stream
                        .quantized_linear(
                            &mut out_buf,
                            &attn_buf,
                            out_w,
                            out_w.bias.as_ref(),
                        )
                        .map_err(err)?;
                    }
                    if tp {
                        self.device_tp_reduce(&mut **stream, &mut out_buf, rows * hidden)?;
                    }
                    if i == 0 {
                        debug_sum(&mut **stream, "attn_out-0", &out_buf);
                    }
                    device_post_norm_inplace(
                        &mut **stream,
                        &mut scratch,
                        cfg.norm,
                        &mut out_buf,
                        dev_layer.post_attn_norm.as_ref(),
                        dev_layer.post_attn_norm_b.as_ref(),
                        cfg.post_eps,
                        self.groups,
                    )?;
                    dump_device(&mut **stream, "branch", i, &out_buf, rows * hidden);
                    // ZAYA: (branch + bias) * scale + (x + bias) * scale
                    if let Some(dz) = &dev_layer.zaya {
                        stream.channel_affine(&mut out_buf, &dz.res_attn[0], &dz.res_attn[1], rows, hidden).map_err(err)?;
                        stream.channel_affine(&mut x_buf, &dz.res_attn[2], &dz.res_attn[3], rows, hidden).map_err(err)?;
                    }
                    if parallel {
                        deferred_branch = Some(std::mem::replace(
                            &mut out_buf,
                            scratch.acquire(4).map_err(err)?,
                        ));
                    } else {
                        let mut joined = false;
                        if let Some((norm_w, first)) = ffn_target {
                            let mut pre = scratch.acquire(rows * hidden * 4).map_err(err)?;
                            if stream
                                .add_rms_norm(&mut x_buf, &out_buf, cfg.residual_scale, norm_w, cfg.eps, &mut pre, first)
                                .map_err(err)?
                            {
                                ffn_pre = Some(pre);
                                joined = true;
                            } else {
                                scratch.recycle(pre);
                            }
                        }
                        if !joined {
                            stream
                                .residual_add(&mut x_buf, &out_buf, cfg.residual_scale)
                                .map_err(err)?;
                            if let Some(laurel) = laurel_buf.take() {
                                stream.residual_add(&mut x_buf, &laurel, 1.0).map_err(err)?;
                                device_scale_inplace(
                                    &mut **stream,
                                    &mut scratch,
                                    &mut x_buf,
                                    std::f32::consts::FRAC_1_SQRT_2,
                                )?;
                                scratch.recycle(laurel);
                            }
                        }
                    }
                }
                if let Some(laurel) = laurel_buf.take() {
                    scratch.recycle(laurel);
                }
                // Falcon-H1: the Mamba-2 branch reads the same normed input; both branches are added to the residual stream before the feed-forward norm
                if let (Some((dm, out_w)), Some(shape)) = (&dev_layer.par_mamba, &mamba_shape) {
                    if delta_plan.is_none() {
                        let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Mamba(_)) || l.parallel.is_some()).count();
                        delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                    }
                    let plan = delta_plan.as_deref().unwrap_or(&[]);
                    self.mamba_device(&mut **stream, &mut scratch, shape, dm, dev_layer, Some(out_w), plan, &normed_buf, &mut x_buf, rows)?;
                }
                if i == 0 {
                    debug_sum(&mut **stream, "ffn_inp-0", &x_buf);
                }

                scratch.recycle(q_buf);
                scratch.recycle(k_buf);
                scratch.recycle(v_buf);
                scratch.recycle(attn_buf);
                scratch.recycle(out_buf);
            } else if let (Some(dd), Some(shape)) = (&dev_layer.delta, &delta_shape) {
                if delta_plan.is_none() {
                    delta_plan = Some(self.delta_plan(shape, tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.delta_device(&mut **stream, &mut scratch, shape, dd, dev_layer, (i, plan), &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dm), Some(shape)) = (&dev_layer.mamba, &mamba_shape) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Mamba(_)) || l.parallel.is_some()).count();
                    delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.mamba_device(&mut **stream, &mut scratch, shape, dm, dev_layer, None, plan, &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dc), Some(sc)) = (&dev_layer.shortconv, cfg.shortconv.as_ref()) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::ShortConv(_))).count();
                    let bytes = (hidden * (sc.kernel - 1) * 4).next_multiple_of(256);
                    delta_plan = Some(self.state_plan(count, bytes, tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.shortconv_device(&mut **stream, &mut scratch, sc.kernel, dc, dev_layer, plan, &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dm), Some(shape)) = (&dev_layer.mamba1, &mamba1_shape) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Mamba1(_))).count();
                    delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.mamba1_device(&mut **stream, &mut scratch, shape, dm, dev_layer, plan, &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dr), Some(shape)) = (&dev_layer.rglru, &rglru_shape) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Rglru(_))).count();
                    delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.rglru_device(&mut **stream, &mut scratch, shape, dr, dev_layer, plan, &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dx), Some(shape)) = (&dev_layer.xlstm, &xlstm_shape) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Xlstm(_))).count();
                    delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.xlstm_device(&mut **stream, &mut scratch, shape, dx, dev_layer, plan, &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dk), Some(shape)) = (&dev_layer.kda, &kda_shape) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Kda(_))).count();
                    delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.kda_device(&mut **stream, &mut scratch, shape, dk, dev_layer, plan, &normed_buf, &mut x_buf, rows)?;
            } else if let (Some(dr), Some(shape)) = (&dev_layer.rwkv, &rwkv_shape) {
                if delta_plan.is_none() {
                    let count = self.layers.iter().filter(|l| matches!(l.attn, Attn::Rwkv(_))).count();
                    delta_plan = Some(self.state_plan(count, shape.layer_state_bytes(), tables, lengths)?);
                }
                let plan = delta_plan.as_deref().unwrap_or(&[]);
                self.rwkv_device(&mut **stream, &mut scratch, shape, dr, dev_layer, (i, plan), &normed_buf, &mut x_buf, rows, &mut rwkv_v_first)?;
            } else if matches!(layer.attn, Attn::None) {
                // feed-forward-only layer: its norm output is the feed-forward input (below)
            } else {
                // Recurrent mixers keep their state on the host: they get the normed input
                // and return the branch output (not cache contents).
                let mut host_normed = vec![0.0f32; rows * hidden];
                stream
                    .download(cast_f32_to_u8_mut(&mut host_normed), &normed_buf)
                    .map_err(err)?;
                let branch = match &layer.attn {
                    Attn::Linear(d) => {
                        self.delta_forward(d, &layer.out, i, &host_normed, tables, lengths)?
                    }
                    Attn::Mamba(m) => {
                        self.mamba_forward(m, &layer.out, i, &host_normed, tables, lengths)?
                    }
                    Attn::Mamba1(m) => {
                        self.mamba1_forward(m, &layer.out, i, &host_normed, tables, lengths)?
                    }
                    Attn::Xlstm(m) => {
                        self.xlstm_forward(m, &layer.out, i, &host_normed, tables, lengths)?
                    }
                    Attn::Rglru(m) => {
                        self.rglru_forward(m, &layer.out, i, &host_normed, tables, lengths)?
                    }
                    _ => return Err("layer kind is not supported by the accelerator path".into()),
                };
                let mut branch_buf = scratch.acquire(branch.len() * 4).map_err(err)?;
                stream
                    .upload(&mut branch_buf, cast_f32_to_u8(&branch))
                    .map_err(err)?;
                stream
                    .residual_add(&mut x_buf, &branch_buf, cfg.residual_scale)
                    .map_err(err)?;
                scratch.recycle(branch_buf);
            }

            if matches!(layer.ffn, Ffn::None) {
                if let Some(branch) = deferred_branch.take() {
                    stream.residual_add(&mut x_buf, &branch, cfg.residual_scale).map_err(err)?;
                    scratch.recycle(branch);
                }
                if let Some(host_in) = check_in {
                    self.layer_check(&mut **stream, (i, i), kv_offset, &x_buf, host_in, &positions, tables, lengths, key, value)?;
                }
                scratch.recycle(normed_buf);
                if !recording {
                    self.record_layer_tap_device(i, &mut **stream, &mut scratch, &x_buf, rows)?;
                }
                continue;
            }
            if let (Some(hcd), Some(streams), Some(block)) = (hc_dev, hc_streams.as_mut(), hc_block.take()) {
                self.hc_leave(&mut **stream, &mut scratch, streams, &mut x_buf, block, rows, i, false)?;
                hc_block = Some(self.hc_enter(&mut **stream, &mut scratch, &hcd.ffn[i], &hcd.ones, streams, &mut x_buf, rows)?);
            }
            if let (Some(q4), Some(streams), Some(block)) = (q4_dev, q4_streams.as_mut(), q4_block.take()) {
                self.hc_leave(&mut **stream, &mut scratch, streams, &mut x_buf, block, rows, i, false)?;
                q4_block = Some(self.q4_enter(&mut **stream, &mut scratch, &q4.layers[i].ffn, streams, &mut x_buf, rows)?);
            }
            let dev_ffn = match (&dev_layer.ffn_gate, &dev_layer.ffn_up, &dev_layer.ffn_down) {
                (g, Some(u), Some(d)) => Some((g.as_ref(), u, d)),
                // gate and up as one matrix: the merged branch below replaces the two projections
                (None, None, Some(d)) if dev_layer.gate_up.is_some() => dev_layer.gate_up.as_ref().map(|m| (Some(&m.weight), &m.weight, d)),
                _ => None,
            };
            // Kimi K3: the feed-forward branch reads its own mixture of the block sums and the running sum
            let ffn_res_in = match (res_block, &dev_layer.res, res_blocks.as_ref()) {
                (Some(_), Some((_, ffn_score)), Some(blocks)) => {
                    let mut mixed = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    if res_nb == 0 {
                        stream.copy_buffer(&mut mixed, &x_buf).map_err(err)?;
                    } else {
                        stream.attn_res_mix(&mut mixed, &x_buf, blocks, ffn_score, rows, hidden, res_nb, cfg.eps).map_err(err)?;
                    }
                    Some(mixed)
                }
                _ => None,
            };
            let mut ffn_normed = scratch.acquire(rows * hidden * 4).map_err(err)?;
            if matches!(layer.attn, Attn::None) || (parallel && dev_layer.ffn_norm.is_none()) {
                // feed-forward-only layers (Nemotron-H) and parallel-residual models with one shared norm (Cohere)
                stream.copy_buffer(&mut ffn_normed, &normed_buf).map_err(err)?;
            } else if let Some(pre) = ffn_pre.take() {
                scratch.recycle(std::mem::replace(&mut ffn_normed, pre));
            } else if let Some(ffn_norm_buf) = &dev_layer.ffn_norm {
                device_norm(&mut **stream, cfg.norm, &mut ffn_normed, ffn_res_in.as_ref().unwrap_or(&x_buf), ffn_norm_buf, dev_layer.ffn_norm_b.as_ref(), cfg.eps, self.groups)?;
            } else {
                stream.copy_buffer(&mut ffn_normed, ffn_res_in.as_ref().unwrap_or(&x_buf)).map_err(err)?;
            }
            if let Some(mixed) = ffn_res_in {
                scratch.recycle(mixed);
            }
            if let Some(g) = &dev_layer.ffn_norm_gate {
                Self::device_norm_gate(&mut **stream, &mut scratch, g, &mut ffn_normed, rows)?;
            }
            dump_device(&mut **stream, "attn", i, &x_buf, rows * hidden);
            dump_device(&mut **stream, "ffnin", i, &ffn_normed, rows * hidden);
            // Doge: the stream is scaled per channel, then the routed experts join it (the shared expert is added by the down projection below)
            if let (Some(dd), Some(dc)) = (&dev_layer.doge, cfg.doge.as_ref()) {
                stream.channel_scale(&mut x_buf, &dd.post_res, rows, hidden).map_err(err)?;
                if let Some((router, down, up)) = &dd.cdmoe {
                    let keys = (dc.experts as f64).sqrt().floor() as usize;
                    let mut routed = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    let act = u32::from(cfg.activation == Activation::GeluTanh);
                    stream.doge_cdmoe(&mut routed, &ffn_normed, router, down, up, rows, hidden, keys, dc.top_k, dc.norm_topk, act).map_err(err)?;
                    stream.residual_add(&mut x_buf, &routed, 1.0).map_err(err)?;
                    scratch.recycle(routed);
                }
            }
            if let Some(branch) = deferred_branch.take() {
                stream.residual_add(&mut x_buf, &branch, cfg.residual_scale).map_err(err)?;
                scratch.recycle(branch);
            }
            if let Some(moe) = &layer.shortcut {
                let buf = self.shortcut_device(&mut **stream, &mut scratch, i, moe, dev_layer.moe.as_ref(), &ffn_normed, rows)?;
                if let Some(old) = pending_shortcut_dev.replace(buf) {
                    scratch.recycle(old);
                }
            }
            if i == 0 {
                debug_sum(&mut **stream, "attn_post_norm-0 (ffn input)", &ffn_normed);
            }

            if let Some((gate_w, up_w, down_w)) = dev_ffn {
                let ff = dev_layer.gate_up.as_ref().map_or(up_w.rows, |m| m.parts[0]);
                let mut gate_buf = scratch.acquire(rows * ff * 4).map_err(err)?;
                let mut up_buf = scratch.acquire(rows * ff * 4).map_err(err)?;
                let mut act_buf = scratch.acquire(rows * ff * 4).map_err(err)?;
                let act = act_code(cfg.activation);

                if let Some(mg) = &dev_layer.gate_up {
                    // gate and up from one GEMM, the gated activation reads both blocks
                    let mut gu = scratch.acquire(rows * 2 * ff * 4).map_err(err)?;
                    stream.quantized_linear(&mut gu, &ffn_normed, &mg.weight, mg.weight.bias.as_ref()).map_err(err)?;
                    if !stream.glu_merged(&mut act_buf, &gu, rows, ff, cfg.activation == Activation::GeluTanh).map_err(err)? {
                        return Err("the backend cannot apply the gated activation to a merged gate/up result".into());
                    }
                    scratch.recycle(gu);
                } else if let Some(gate_w) = gate_w {
                // NVFP4 prompts and 4-bit Marlin: both GEMMs leave FP16 and the gated activation reads it (folded into the activation
                // quantization / conversion of the down projection)
                let mut half_glu = false;
                let dense_clamped = match self.dense_glu_mode(i) {
                    Some(GluMode::Clamped(kind)) => Some(kind),
                    _ => None,
                };
                // the clamped SwiGLU of gpt-oss and MiniMax-M3 (also in their dense layers)
                let dense_oai = match self.dense_glu_mode(i) {
                    Some(GluMode::SwigluOai(alpha, limit)) => Some((alpha, limit)),
                    _ => None,
                };
                if dense_clamped.is_none() && dense_oai.is_none()
                    && Self::half_out_weight(gate_w)
                    && matches!(cfg.activation, Activation::Silu | Activation::GeluTanh)
                    && !crate::backend::env_flag_once!("FLLM_NO_F16_FFN")
                    && gate_w.bias.is_none()
                    && dev_layer.ffn_sub_norm.is_none()
                    && up_w.bias.is_none()
                    && gate_w.quant_type == up_w.quant_type
                    && gate_w.rows == up_w.rows
                    && gate_w.cols == up_w.cols
                    && stream.linear_f16_out(&mut gate_buf, &ffn_normed, gate_w).map_err(err)?
                {
                    if !stream.linear_f16_out(&mut up_buf, &ffn_normed, up_w).map_err(err)? {
                        return Err("the up projection did not leave half precision like the gate projection".into());
                    }
                    half_glu = stream
                        .glu_f16(&mut act_buf, &gate_buf, &up_buf, cfg.activation == Activation::GeluTanh)
                        .map_err(err)?;
                    if !half_glu {
                        return Err("the gated activation of half-precision gate and up projections failed".into());
                    }
                }
                if !half_glu {
                stream
                    .quantized_linear(&mut gate_buf, &ffn_normed, gate_w, gate_w.bias.as_ref())
                    .map_err(err)?;
                stream
                    .quantized_linear(&mut up_buf, &ffn_normed, up_w, up_w.bias.as_ref())
                    .map_err(err)?;
                if let Some(kind) = dense_clamped {
                    stream.glu_clamped(&mut act_buf, &gate_buf, &up_buf, kind).map_err(err)?;
                } else if let Some((alpha, limit)) = dense_oai {
                    stream.swiglu_oai(&mut act_buf, &gate_buf, &up_buf, alpha, limit).map_err(err)?;
                } else {
                match cfg.activation {
                    Activation::GeluTanh => stream.geglu(&mut act_buf, &gate_buf, &up_buf).map_err(err)?,
                    Activation::Silu => stream.swiglu(&mut act_buf, &gate_buf, &up_buf).map_err(err)?,
                    _ => stream.activation_glu(&mut act_buf, &gate_buf, &up_buf, act).map_err(err)?,
                }
                }
                }
                } else {
                    // plain MLP: down(act(up(x)))
                    stream
                        .quantized_linear(&mut up_buf, &ffn_normed, up_w, up_w.bias.as_ref())
                        .map_err(err)?;
                    match layer.xielu {
                        Some(params) => stream.xielu(&mut act_buf, &up_buf, params).map_err(err)?,
                        None => stream.activation(&mut act_buf, &up_buf, act).map_err(err)?,
                    }
                }

                // BitNet: an RMS norm over the activated product in front of the down projection
                device_rms_inplace(&mut **stream, &mut scratch, &mut act_buf, dev_layer.ffn_sub_norm.as_ref(), cfg.eps, 1)?;
                let mut ffn_out_buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                // the norm of the next layer (or the final norm) can join the residual add of the down projection
                // (a layer that receives DeepStack features adds them after its residual, so the norm cannot join the add)
                let ds_here = deepstack.as_ref().is_some_and(|d| d.get(i).is_some_and(|level| !level.is_empty()));
                // (the shortcut experts of LongCat-Flash are added to the stream after this block: the norm computed in the add would miss them)
                let next_target = if cfg.gated_norm_rank == 0 && cfg.attn_res.is_none() && !tp && hc_dev.is_none() && q4_dev.is_none() && dev_layer.post_ffn_norm.is_none() && !parallel && !ds_here && !layer.takes_shortcut && matches!(cfg.norm, NormKind::Rms) && self.groups == 1 {
                    match dev_weights.layers.get(i + 1) {
                        Some(next) if !next.host_layer && next.attn_norm_b.is_none() => next.attn_norm.as_ref().map(|w| {
                            let first = if self.layers.get(i + 1).is_some_and(|l| matches!(l.attn, Attn::Std { .. })) { next.q.as_ref() } else { None };
                            (w, first)
                        }),
                        Some(_) => None,
                        None if loop_idx + 1 == loop_count && dev_weights.final_norm_b.is_none() => {
                            Some((&dev_weights.final_norm, head_direct.then_some(&dev_weights.head)))
                        }
                        None => None,
                    }
                } else {
                    None
                };
                let mut fused = false;
                if let Some((norm_w, first)) = next_target {
                    let mut pre = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    if stream
                        .quantized_linear_add_norm(&mut x_buf, &act_buf, down_w, down_w.bias.as_ref(), cfg.residual_scale, norm_w, cfg.eps, &mut pre, first)
                        .map_err(err)?
                    {
                        carried_norm = Some(pre);
                        fused = true;
                    } else {
                        scratch.recycle(pre);
                    }
                }
                if !fused {
                    fused = !tp
                        && dev_layer.post_ffn_norm.is_none()
                        && stream
                            .quantized_linear_add(&mut x_buf, &act_buf, down_w, down_w.bias.as_ref(), cfg.residual_scale)
                            .map_err(err)?;
                }
                if !fused {
                    stream
                        .quantized_linear(&mut ffn_out_buf, &act_buf, down_w, down_w.bias.as_ref())
                        .map_err(err)?;
                    if tp {
                        self.device_tp_reduce(&mut **stream, &mut ffn_out_buf, rows * hidden)?;
                    }
                    device_post_norm_inplace(
                        &mut **stream,
                        &mut scratch,
                        cfg.norm,
                        &mut ffn_out_buf,
                        dev_layer.post_ffn_norm.as_ref(),
                        dev_layer.post_ffn_norm_b.as_ref(),
                        cfg.post_eps,
                        self.groups,
                    )?;
                    let mut joined = false;
                    if let Some((norm_w, first)) = next_target {
                        let mut pre = scratch.acquire(rows * hidden * 4).map_err(err)?;
                        if stream
                            .add_rms_norm(&mut x_buf, &ffn_out_buf, cfg.residual_scale, norm_w, cfg.eps, &mut pre, first)
                            .map_err(err)?
                        {
                            carried_norm = Some(pre);
                            joined = true;
                        } else {
                            scratch.recycle(pre);
                        }
                    }
                    if !joined {
                        stream
                            .residual_add(&mut x_buf, &ffn_out_buf, cfg.residual_scale)
                            .map_err(err)?;
                    }
                }

                scratch.recycle(gate_buf);
                scratch.recycle(up_buf);
                scratch.recycle(act_buf);
                scratch.recycle(ffn_out_buf);
            } else {
                // Feed-forward kinds without device kernels (mixture of experts, plain MLPs) or whose weights stay in
                // host memory: large batches stream the weights to the device, the rest runs on the host from the
                // normed input and comes back as one residual contribution.
                let big = rows >= Self::host_stream_min_tokens();
                let mut streamed = None;
                let mut host_in = Vec::new();
                if let (Ffn::Moe(_), Some(dm)) = (&layer.ffn, dev_layer.moe.as_ref()) {
                    if let (Some(dz), Some(fast)) = (&dev_layer.zaya, dm.fast.as_ref()) {
                        // ZAYA's router: down projection (plus the state of the layer before), norm, two GELU layers, then the class scores
                        let zc = cfg.zaya.as_ref().ok_or("missing ZAYA configuration")?;
                        let rh = zc.router;
                        let mut state = scratch.acquire(rows * rh * 4).map_err(err)?;
                        stream.quantized_linear(&mut state, &ffn_normed, &dz.router_down, dz.router_down.bias.as_ref()).map_err(err)?;
                        if let (Some(scale), Some(prev)) = (&dz.router_scale, zaya_prev.as_ref()) {
                            let mut carried = scratch.acquire(rows * rh * 4).map_err(err)?;
                            stream.copy_buffer(&mut carried, prev).map_err(err)?;
                            stream.channel_scale(&mut carried, scale, rows, rh).map_err(err)?;
                            stream.residual_add(&mut state, &carried, 1.0).map_err(err)?;
                            scratch.recycle(carried);
                        }
                        let mut next = scratch.acquire(rows * rh * 4).map_err(err)?;
                        stream.copy_buffer(&mut next, &state).map_err(err)?;
                        if let Some(old) = zaya_prev.replace(next) {
                            scratch.recycle(old);
                        }
                        device_rms_inplace(&mut **stream, &mut scratch, &mut state, Some(&dz.router_norm), cfg.eps, 1)?;
                        let mut h1 = scratch.acquire(rows * rh * 4).map_err(err)?;
                        stream.quantized_linear(&mut h1, &state, &dz.fc1, dz.fc1.bias.as_ref()).map_err(err)?;
                        let mut a1 = scratch.acquire(rows * rh * 4).map_err(err)?;
                        stream.activation(&mut a1, &h1, 2).map_err(err)?;
                        stream.quantized_linear(&mut h1, &a1, &dz.fc2, dz.fc2.bias.as_ref()).map_err(err)?;
                        stream.activation(&mut a1, &h1, 2).map_err(err)?;
                        let classes = cfg.moe.as_ref().map_or(0, |m| m.experts);
                        let mut logits = scratch.acquire(rows * classes * 4).map_err(err)?;
                        stream.quantized_linear(&mut logits, &a1, &fast.router, fast.router.bias.as_ref()).map_err(err)?;
                        streamed = self.moe_fast_ext(&mut **stream, &mut scratch, i, dm, &ffn_normed, rows, Some(&logits))?;
                        for buf in [state, h1, a1, logits] {
                            scratch.recycle(buf);
                        }
                        if streamed.is_none() {
                            return Err(format!("ZAYA layer {i}: the experts need the device MoE path (set FLLM_ZAYA_HOST=1 to run the layer on the host)"));
                        }
                    } else {
                        streamed = self.moe_fast(&mut **stream, &mut scratch, i, dm, &ffn_normed, rows)?;
                    }
                }
                // The hot-expert slot pool (docs/moe-streaming.md): a layer whose experts are only
                // partly resident never takes the whole-layer device path above (`moe_fast` wrote the
                // None fallback into the stream when it declined, and the grouped path reads the slot
                // tables with nulls). Decode routes on the device and fetches one small download; the missing ones run on the processor at the same time, and prompts stream only the missing experts.
                // the missing ones on the processor at the same time, and add the two sums.
                if streamed.is_none() && dev_layer.moe.as_ref().is_some_and(|dm| dm.slots.is_some()) {
                    // Once per token step (the layer index restarted): the adaptation round plans
                    // promotions into staging; `moe_slots_forward` applies the finished ones on
                    // its stream before this layer's work. Per-layer rounds would plan the same
                    // token many times over.
                    if self.gpu_token_boundary(i) {
                        self.gpu_expert_adapt_round();
                    }
                    if let Ffn::Moe(moe) = &layer.ffn {
                        let narrow = stream.act_dtype().is_narrow();
                        let ffn_wide = if narrow {
                            let mut w = scratch.acquire(rows * hidden * 4).map_err(err)?;
                            stream.widen_activations(&mut w, &ffn_normed).map_err(err)?;
                            Some(w)
                        } else {
                            None
                        };
                        let in_f32 = ffn_wide.as_ref().unwrap_or(&ffn_normed);
                        streamed = self.moe_slots_forward(
                            &mut **stream,
                            &mut scratch,
                            i,
                            moe,
                            dev_layer.moe.as_ref().expect("slotted layer"),
                            in_f32,
                            rows,
                        )?;
                        if let Some(w) = ffn_wide {
                            scratch.recycle(w);
                        }
                        if let (true, Some(out_f32)) = (narrow, streamed.as_mut()) {
                            let mut out_n = scratch.acquire(rows * hidden * 4).map_err(err)?;
                            stream.narrow_activations(&mut out_n, out_f32).map_err(err)?;
                            let old = std::mem::replace(out_f32, out_n);
                            scratch.recycle(old);
                        }
                    }
                }
                if streamed.is_none() && (big || dev_layer.moe.is_some()) && !dev_layer.host_ffn {
                    match &layer.ffn {
                        Ffn::Gated { gate, up, down } if big => {
                            if let (Some(mode), Some(w)) =
                                (self.dense_glu_mode(i), Self::gated_weights(&**stream, gate, up, down))
                            {
                                streamed = Some(Self::gated_run(
                                    &mut **stream,
                                    &mut scratch,
                                    mode,
                                    &ExpertSrc::Host { gate: Some(w.0), up: w.1, down: w.2 },
                                    &ffn_normed,
                                    rows,
                                )?);
                            }
                        }
                        Ffn::Moe(moe) => {
                            let narrow = stream.act_dtype().is_narrow();
                            let ffn_wide = if narrow {
                                let mut w = scratch.acquire(rows * hidden * 4).map_err(err)?;
                                stream.widen_activations(&mut w, &ffn_normed).map_err(err)?;
                                Some(w)
                            } else {
                                None
                            };
                            let in_f32 = ffn_wide.as_ref().unwrap_or(&ffn_normed);
                            host_in = vec![0.0f32; rows * hidden];
                            stream
                                .download(cast_f32_to_u8_mut(&mut host_in), in_f32)
                                .map_err(err)?;
                            streamed = self.moe_on_device(
                                &mut **stream,
                                &mut scratch,
                                i,
                                moe,
                                dev_layer.moe.as_ref(),
                                in_f32,
                                &host_in,
                                rows,
                            )?;
                            if let Some(w) = ffn_wide {
                                scratch.recycle(w);
                            }
                            if let (true, Some(out_f32)) = (narrow, streamed.as_mut()) {
                                let mut out_n = scratch.acquire(rows * hidden * 4).map_err(err)?;
                                stream.narrow_activations(&mut out_n, out_f32).map_err(err)?;
                                let old = std::mem::replace(out_f32, out_n);
                                scratch.recycle(old);
                            }
                        }
                        _ => {}
                    }
                }
                let mut ffn_out_buf = match streamed {
                    Some(buf) => buf,
                    None => {
                        let narrow = stream.act_dtype().is_narrow();
                        if host_in.is_empty() {
                            host_in = vec![0.0f32; rows * hidden];
                            if narrow {
                                let mut w = scratch.acquire(rows * hidden * 4).map_err(err)?;
                                stream.widen_activations(&mut w, &ffn_normed).map_err(err)?;
                                stream.download(cast_f32_to_u8_mut(&mut host_in), &w).map_err(err)?;
                                scratch.recycle(w);
                            } else {
                                stream
                                    .download(cast_f32_to_u8_mut(&mut host_in), &ffn_normed)
                                    .map_err(err)?;
                            }
                        }
                        let mut workspace = compute::ProjectionGroupWorkspace::default();
                        let host_out = self.ffn_forward(i, layer, &host_in, &mut workspace)?;
                        let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                        if narrow {
                            let mut wide = scratch.acquire(rows * hidden * 4).map_err(err)?;
                            stream.upload(&mut wide, cast_f32_to_u8(&host_out)).map_err(err)?;
                            stream.narrow_activations(&mut buf, &wide).map_err(err)?;
                            scratch.recycle(wide);
                        } else {
                            stream
                                .upload(&mut buf, cast_f32_to_u8(&host_out))
                                .map_err(err)?;
                        }
                        buf
                    }
                };
                if i == 0 {
                    debug_sum(&mut **stream, "ffn_moe_out-0", &ffn_out_buf);
                }
                device_post_norm_inplace(
                    &mut **stream,
                    &mut scratch,
                    cfg.norm,
                    &mut ffn_out_buf,
                    dev_layer.post_ffn_norm.as_ref(),
                    dev_layer.post_ffn_norm_b.as_ref(),
                    cfg.post_eps,
                    self.groups,
                )?;
                if let Some((ones, bias)) = &dev_layer.ffn_bias {
                    stream.channel_affine(&mut ffn_out_buf, ones, bias, rows, hidden).map_err(err)?;
                }
                dump_device(&mut **stream, "moeout", i, &ffn_out_buf, rows * hidden);
                if let Some(dz) = &dev_layer.zaya {
                    stream.channel_affine(&mut ffn_out_buf, &dz.res_mlp[0], &dz.res_mlp[1], rows, hidden).map_err(err)?;
                    stream.channel_affine(&mut x_buf, &dz.res_mlp[2], &dz.res_mlp[3], rows, hidden).map_err(err)?;
                }
                stream
                    .residual_add(&mut x_buf, &ffn_out_buf, cfg.residual_scale)
                    .map_err(err)?;
                scratch.recycle(ffn_out_buf);
                dump_device(&mut **stream, "ffn", i, &x_buf, rows * hidden);
            }
            if layer.takes_shortcut {
                if let Some(buf) = pending_shortcut_dev.take() {
                    stream.residual_add(&mut x_buf, &buf, 1.0).map_err(err)?;
                    scratch.recycle(buf);
                }
            }
            let leaving = if hc_streams.is_some() { hc_block.take() } else { q4_block.take() };
            if let (Some(streams), Some(block)) = (hc_streams.as_mut().or(q4_streams.as_mut()), leaving) {
                self.hc_leave(&mut **stream, &mut scratch, streams, &mut x_buf, block, rows, i, true)?;
            }
            if let Some(level) = deepstack.as_ref().and_then(|d| d.get(i)).filter(|level| !level.is_empty()) {
                let mut added = vec![0.0f32; rows * hidden];
                for (row, values) in level {
                    added[row * hidden..(row + 1) * hidden].copy_from_slice(values);
                }
                let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.upload(&mut buf, cast_f32_to_u8(&added)).map_err(err)?;
                stream.residual_add(&mut x_buf, &buf, 1.0).map_err(err)?;
                scratch.recycle(buf);
            }
            // Gemma per-layer input path: x += norm(proj(act(gate(x)) * input of this layer)), then the layer output scale
            if let (Some((gate_w, proj_w, norm_w)), Some(input_buf), Some(global)) = (&dev_layer.ple, ple_bufs.get_mut(i).and_then(Option::take), self.ple.as_ref()) {
                let width = global.dim;
                let mut gated = scratch.acquire(rows * width * 4).map_err(err)?;
                stream.quantized_linear(&mut gated, &x_buf, gate_w, gate_w.bias.as_ref()).map_err(err)?;
                let mut act = scratch.acquire(rows * width * 4).map_err(err)?;
                match cfg.activation {
                    Activation::GeluTanh => stream.geglu(&mut act, &gated, &input_buf).map_err(err)?,
                    Activation::Silu => stream.swiglu(&mut act, &gated, &input_buf).map_err(err)?,
                    other => stream.activation_glu(&mut act, &gated, &input_buf, act_code(other)).map_err(err)?,
                }
                let mut back = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.quantized_linear(&mut back, &act, proj_w, proj_w.bias.as_ref()).map_err(err)?;
                device_post_norm_inplace(&mut **stream, &mut scratch, cfg.norm, &mut back, Some(norm_w), None, cfg.post_eps, self.groups)?;
                stream.residual_add(&mut x_buf, &back, 1.0).map_err(err)?;
                for buf in [input_buf, gated, act, back] {
                    scratch.recycle(buf);
                }
            }
            if let Some(scale) = dev_layer.out_scale {
                device_scale_inplace(&mut **stream, &mut scratch, &mut x_buf, scale)?;
            }
            if i == 0 || crate::backend::env_flag_once!("FLLM_DEBUG_LAYERS") {
                debug_sum(&mut **stream, &format!("l_out-{i}"), &x_buf);
            }
            if act_check {
                if let Some(stat) = stream.check_activations(&x_buf, rows * hidden).map_err(err)? {
                    act_stats.push(stat);
                }
            }
            if let Some(host_in) = check_in {
                // LongCat-Flash: the shortcut experts of a layer join the stream after the layer that follows, so that one is checked together with it
                let (first, host_in) = match (layer.takes_shortcut, check_pair.take()) {
                    (true, Some(previous)) => (i - 1, previous),
                    _ => (i, host_in),
                };
                if layer.shortcut.is_some() {
                    check_pair = Some(host_in.clone());
                }
                self.layer_check(&mut **stream, (first, i), kv_offset, &x_buf, host_in, &positions, tables, lengths, key, value)?;
            }
            scratch.recycle(ffn_normed);
            scratch.recycle(normed_buf);
            if !recording {
                self.record_layer_tap_device(i, &mut **stream, &mut scratch, &x_buf, rows)?;
            }
        }
        if loop_idx + 1 < loop_count && !cfg.skip_loop_final_norm {
            if let Some(carried) = carried_norm.take() {
                scratch.recycle(carried);
            }
            let mut loop_normed = scratch.acquire(rows * hidden * 4).map_err(err)?;
            device_norm(
                &mut **stream,
                cfg.norm,
                &mut loop_normed,
                &x_buf,
                &dev_weights.final_norm,
                dev_weights.final_norm_b.as_ref(),
                cfg.eps,
                self.groups,
            )?;
            stream.copy_buffer(&mut x_buf, &loop_normed).map_err(err)?;
            scratch.recycle(loop_normed);
        }
        }
        if act_check {
            report_act_check(&mut **stream, rows, &act_stats);
        }
        if self.kv_resident_on() {
            // One download for the whole call's deferred write-back.
            let mut guard = self.kv_resident.lock().map_err(|_| "kv-resident state lock poisoned".to_string())?;
            let state = guard.as_mut().ok_or("kv-resident state missing")?;
            self.kv_resident_finish_call(&mut **stream, &mut scratch, state, None)?;
        }
        if let Some(sel) = dsa_sel.take() {
            scratch.recycle(sel);
        }
        if let (Some(hcd), Some(streams)) = (hc_dev, hc_streams.take()) {
            self.hc_head(&mut **stream, &mut scratch, hcd, &streams, &mut x_buf, rows)?;
            scratch.recycle(streams);
        }
        if let (Some(q4), Some(streams)) = (q4_dev, q4_streams.take()) {
            self.q4_head(&mut **stream, &mut scratch, q4, &streams, &mut x_buf, rows)?;
            scratch.recycle(streams);
        }
        if let Some(step) = q4_step.take() {
            step.recycle(&mut scratch);
        }

        // Kimi K3: one more mixture of the block sums in front of the output norm
        if let (Some(_), Some(score), Some(blocks)) = (res_block, dev_weights.output_res.as_ref(), res_blocks.take()) {
            let mut mixed = scratch.acquire(rows * hidden * 4).map_err(err)?;
            if res_nb == 0 {
                stream.copy_buffer(&mut mixed, &x_buf).map_err(err)?;
            } else {
                stream.attn_res_mix(&mut mixed, &x_buf, &blocks, score, rows, hidden, res_nb, cfg.eps).map_err(err)?;
            }
            scratch.recycle(std::mem::replace(&mut x_buf, mixed));
            scratch.recycle(blocks);
        }
        if !last_stage {
            // not the last pipeline stage: the residual stream goes down to the host (no peer path between devices of different
            // backends) and on to the next stage, which uploads it to its own device
            if let Some(carried) = carried_norm.take() {
                scratch.recycle(carried);
            }
            let mut handover = vec![0.0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut handover), &x_buf).map_err(err)?;
            scratch.recycle(x_buf);
            self.par_send_activations(&handover)?;
            return Ok(Vec::new());
        }

        let mut final_normed = scratch.acquire(rows * hidden * 4).map_err(err)?;
        if let Some(carried) = carried_norm.take() {
            scratch.recycle(std::mem::replace(&mut final_normed, carried));
        } else if q4_dev.is_some() || self.ink2_device {
            // Qwen3.8-Flash-Next has no output norm: the gate that collapsed the streams normalised them
            stream.copy_buffer(&mut final_normed, &x_buf).map_err(err)?;
        } else {
            device_norm(
                &mut **stream,
                cfg.norm,
                &mut final_normed,
                &x_buf,
                &dev_weights.final_norm,
                dev_weights.final_norm_b.as_ref(),
                cfg.eps,
                self.groups,
            )?;
        }

        // narrow activations: the hidden-state capture, the embeddings API and the output head work on FP32 rows
        if stream.act_dtype().is_narrow() && (capture.is_some() || embeddings || !logit_rows.is_empty()) {
            let mut wide = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.widen_activations(&mut wide, &final_normed).map_err(err)?;
            scratch.recycle(std::mem::replace(&mut final_normed, wide));
        }

        if capture.is_some() || embeddings {
            let mut host_out = vec![0.0f32; rows * hidden];
            stream
                .download(cast_f32_to_u8_mut(&mut host_out), &final_normed)
                .map_err(err)?;
            if let Some(cap) = capture {
                cap.clear();
                cap.extend_from_slice(&host_out);
            }
            if embeddings {
                scratch.recycle(x_buf);
                scratch.recycle(final_normed);
                return Ok(host_out);
            }
        }

        if logit_rows.is_empty() {
            scratch.recycle(x_buf);
            scratch.recycle(final_normed);
            return Ok(Vec::new());
        }

        // Project only the requested rows: gather them into one compact buffer first.
        let selected = logit_rows.len();
        let picked = if head_direct {
            None
        } else {
            let picked = scratch.acquire(selected * hidden * 4).map_err(err)?;
            for (j, &r) in logit_rows.iter().enumerate() {
                let src = final_normed
                    .slice(r * hidden * 4, hidden * 4)
                    .map_err(err)?;
                let mut dst = picked.slice(j * hidden * 4, hidden * 4).map_err(err)?;
                stream.copy_buffer(&mut dst, &src).map_err(err)?;
            }
            Some(picked)
        };
        // a tensor-parallel rank holds a slice of the vocabulary rows
        let head_rows = dev_weights.head.rows;
        let mut head_out = scratch.acquire(selected * head_rows * 4).map_err(err)?;
        let head = &dev_weights.head;
        stream
            .quantized_linear_wide(&mut head_out, picked.as_ref().unwrap_or(&final_normed), head, head.bias.as_ref())
            .map_err(err)?;
        // the final-logit transform (scale, Gemma's soft cap) runs on the device when the stream has it: the device sampler, the greedy argmax
        // and a recorded graph then read the transformed logits, and the host does not repeat it
        let capped = (cfg.logit_scale != 1.0 || cfg.logit_softcap.is_some()) && stream.supports_logit_cap();
        if capped {
            stream.logit_cap_inplace(&mut head_out, cfg.logit_scale, cfg.logit_softcap).map_err(err)?;
        }

        if let GraphMode::Capture(io) = &mut graph {
            // the logits stay in the graph's buffer; the caller downloads them (or takes their argmax) after every launch
            io.head_out = Some(head_out);
            if let Some(picked) = picked {
                scratch.recycle(picked);
            }
            scratch.recycle(final_normed);
            return Ok(Vec::new());
        }
        if self.par.is_none() && (capped || (cfg.logit_scale == 1.0 && cfg.logit_softcap.is_none())) && run_device_sample(&mut **stream, &head_out, cfg.vocab, selected) {
            scratch.recycle(head_out);
            if let Some(picked) = picked {
                scratch.recycle(picked);
            }
            scratch.recycle(x_buf);
            scratch.recycle(final_normed);
            return Ok(Vec::new());
        }
        if self.par.is_none() && GREEDY_IDS_REQUEST.swap(false, std::sync::atomic::Ordering::Relaxed) && (capped || (cfg.logit_scale > 0.0 && cfg.logit_softcap.is_none())) {
            // argmax commutes with a positive scale and with the monotonic soft cap; only the ids travel to the host
            if let Ok(ids) = stream.argmax_rows(&head_out, selected, cfg.vocab) {
                *GREEDY_IDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ids);
                scratch.recycle(head_out);
                if let Some(picked) = picked {
                    scratch.recycle(picked);
                }
                scratch.recycle(x_buf);
                scratch.recycle(final_normed);
                return Ok(Vec::new());
            }
        }
        if self.par.is_none() && ARGMAX_PROB_REQUEST.replace(false) {
            // The probability is taken on the transformed logits (after scale/cap), exactly as the
            // host confidence is taken on the returned logits.
            match stream.argmax_prob_rows(&head_out, selected, cfg.vocab) {
                Ok(choices) => {
                    ARGMAX_PROBS.set(Some(choices));
                    scratch.recycle(head_out);
                    if let Some(picked) = picked {
                        scratch.recycle(picked);
                    }
                    scratch.recycle(x_buf);
                    scratch.recycle(final_normed);
                    return Ok(Vec::new());
                }
                Err(crate::backend::BackendError::UnsupportedOperation(_)) => {}
                Err(e) => {
                    scratch.recycle(head_out);
                    if let Some(picked) = picked {
                        scratch.recycle(picked);
                    }
                    scratch.recycle(x_buf);
                    scratch.recycle(final_normed);
                    return Err(e.to_string());
                }
            }
        }
        let mut logits = vec![0.0f32; selected * head_rows];
        stream
            .download(cast_f32_to_u8_mut(&mut logits), &head_out)
            .map_err(err)?;

        scratch.recycle(head_out);
        if let Some(picked) = picked {
            scratch.recycle(picked);
        }
        scratch.recycle(x_buf);
        scratch.recycle(final_normed);
        let mut logits = self.par_head_gather(logits, selected)?;

        if !capped && cfg.logit_scale != 1.0 {
            for l in &mut logits {
                *l *= cfg.logit_scale;
            }
        }
        if let Some(cap) = cfg.logit_softcap.filter(|_| !capped) {
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(logits)
    }

    /// Attention for configurations the tiled kernel does not cover (sliding window, soft
    /// capping, custom scale, different key/value widths). One row at a time, in parallel.
    #[allow(clippy::too_many_arguments)]
    fn attention_reference(
        &self,
        layer: usize,
        q: &[f32],
        key: &[u16],
        value: &[u16],
        tables: &[i64],
        lengths: &[i64],
    ) -> Vec<f32> {
        self.attention_selected(layer, q, key, value, tables, lengths, None)
    }

    /// `attention_reference` over a chosen set of tokens per row (`select[r]`, sorted positions; `None`: all visible tokens).
    #[allow(clippy::too_many_arguments)]
    fn attention_selected(
        &self,
        layer: usize,
        q: &[f32],
        key: &[u16],
        value: &[u16],
        tables: &[i64],
        lengths: &[i64],
        select: Option<&[Option<Vec<u32>>]>,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let (dk, dv, heads, kv_heads) = (cfg.layer_head_dim(layer), cfg.layer_value_dim(layer), cfg.layer_heads(layer), cfg.layer_kv_heads(layer));
        let group = heads / kv_heads;
        let scale = cfg.layer_attention_scale(layer).unwrap_or(1.0 / (dk as f32).sqrt());
        let (fmt_k, fmt_v) = self.kv_formats();
        let (key_region, value_region) = (self.key_region(layer), self.value_region(layer));
        let window = self.layers[layer].window;
        let chunk = self.layers[layer].chunk;
        let vis_override = self.row_visible_lengths();
        let mut out = vec![0.0f32; lengths.len() * heads * dv];
        out.par_chunks_mut(heads * dv)
            .enumerate()
            .for_each(|(r, output)| {
                let n = vis_override.as_ref().and_then(|v| v.get(r).copied()).unwrap_or(lengths[r] as usize);
                let start = match chunk {
                    Some(c) => (n - 1) / c * c,
                    None => window.map_or(0, |w| n.saturating_sub(w)),
                };
                let chosen: Option<&Vec<u32>> = select.and_then(|s| s.get(r)).and_then(Option::as_ref);
                let visible: Vec<usize> = match chosen {
                    Some(list) => list.iter().map(|&p| p as usize).filter(|&p| p >= start && p < n).collect(),
                    None => (start..n).collect(),
                };
                let count = visible.len();
                let mut k_rows = vec![0.0f32; count * kv_heads * dk];
                let mut v_rows = vec![0.0f32; count * kv_heads * dv];
                for (i, &p) in visible.iter().enumerate() {
                    let block = tables[r * self.stride + p / self.block_size] as usize;
                    let slot = block * self.block_size + p % self.block_size;
                    self.read_slot(
                        key,
                        key_region,
                        slot,
                        fmt_k,
                        &mut k_rows[i * kv_heads * dk..(i + 1) * kv_heads * dk],
                    );
                    self.read_slot(
                        value,
                        value_region,
                        slot,
                        fmt_v,
                        &mut v_rows[i * kv_heads * dv..(i + 1) * kv_heads * dv],
                    );
                }
                let mut scores = vec![0.0f32; count];
                // Doge: decay bias per key and key head, and the keys each key head keeps (the `keep` largest decays)
                let doge_bias: Option<Vec<f32>> = self.layers[layer].doge.as_ref().map(|d| {
                    let mut bias = vec![0.0f32; count * kv_heads];
                    for i in 0..count {
                        d.decay(&v_rows[i * kv_heads * dv..(i + 1) * kv_heads * dv], &mut bias[i * kv_heads..(i + 1) * kv_heads]);
                    }
                    bias
                });
                let doge_keep: Option<Vec<Vec<bool>>> = match (&doge_bias, cfg.doge.as_ref()) {
                    (Some(bias), Some(dc)) if count > dc.keep => Some(
                        (0..kv_heads)
                            .map(|g| {
                                let mut order: Vec<usize> = (0..count).collect();
                                order.sort_by(|&a, &b| bias[b * kv_heads + g].total_cmp(&bias[a * kv_heads + g]).then(a.cmp(&b)));
                                let mut keep = vec![false; count];
                                order.iter().take(dc.keep).for_each(|&i| keep[i] = true);
                                keep
                            })
                            .collect(),
                    ),
                    _ => None,
                };
                for h in 0..heads {
                    let kh = h / group;
                    let query = &q[(r * heads + h) * dk..(r * heads + h + 1) * dk];
                    for (i, score) in scores.iter_mut().enumerate() {
                        let p = visible[i];
                        if let Some(mask) = &self.tree_mask {
                            if p >= self.tree_prefix_len && r >= self.tree_prefix_len {
                                let qi = r - self.tree_prefix_len;
                                let ki = p - self.tree_prefix_len;
                                if qi < self.tree_num_nodes && ki < self.tree_num_nodes && !mask[qi * self.tree_num_nodes + ki] {
                                    *score = f32::NEG_INFINITY;
                                    continue;
                                }
                            }
                        }
                        let k = &k_rows[(i * kv_heads + kh) * dk..(i * kv_heads + kh + 1) * dk];
                        let mut s = compute::dot(query, k) * scale;
                        if let Some(bias) = &doge_bias {
                            s += bias[i * kv_heads + kh];
                            if doge_keep.as_ref().is_some_and(|keep| !keep[kh][i]) {
                                *score = f32::NEG_INFINITY;
                                continue;
                            }
                        }
                        if let Some(slopes) = &cfg.alibi_slopes {
                            s += slopes[h] * (p as f32 - (n - 1) as f32);
                        }
                        if let Some(cap) = cfg.attention_softcap {
                            s = cap * (s / cap).tanh();
                        }
                        *score = s;
                    }
                    let sink = self.layers[layer].sinks.as_ref().map(|s| s[h]);
                    let max = scores
                        .iter()
                        .copied()
                        .fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
                    let mut sum = sink.map_or(0.0, |s| (s - max).exp());
                    for s in &mut scores {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    let head_out = &mut output[h * dv..(h + 1) * dv];
                    for (i, s) in scores.iter().enumerate() {
                        let v = &v_rows[(i * kv_heads + kh) * dv..(i * kv_heads + kh + 1) * dv];
                        let w = s / sum;
                        for (o, x) in head_out.iter_mut().zip(v) {
                            *o += w * x;
                        }
                    }
                }
            });
        out
    }

    /// Queries, keys and values of one MLA layer for a batch of tokens, with rotary embeddings
    /// applied. Each head is laid out `[rotary | content]` for queries and keys; the dot product
    /// does not depend on the order as long as both sides agree.
    /// A.X-K2 on the device: `y * sigmoid(fc2(silu(fc1(y))))` in place on a normalised buffer (`rows x hidden`).
    fn device_norm_gate(
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        gate: &(crate::backend::DeviceWeight, crate::backend::DeviceWeight),
        y: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut low = scratch.acquire(rows * gate.0.rows * 4).map_err(err)?;
        stream.quantized_linear(&mut low, y, &gate.0, gate.0.bias.as_ref()).map_err(err)?;
        let mut act = scratch.acquire(rows * gate.0.rows * 4).map_err(err)?;
        stream.activation(&mut act, &low, 0).map_err(err)?;
        let mut g = scratch.acquire(rows * gate.1.rows * 4).map_err(err)?;
        stream.quantized_linear(&mut g, &act, &gate.1, gate.1.bias.as_ref()).map_err(err)?;
        stream.sigmoid_gate_mul(y, &g).map_err(err)?;
        for buf in [low, act, g] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    /// A.X-K2: `y * sigmoid(fc2(silu(fc1(y))))` on every normalised row.
    fn norm_gate(gate: &(Linear, Linear), y: &mut [f32]) -> Result<(), String> {
        let mut t = gate.0.forward(y)?;
        t.iter_mut().for_each(|v| *v = *v / (1.0 + (-*v).exp()));
        let t = gate.1.forward(&t)?;
        y.iter_mut().zip(&t).for_each(|(v, g)| *v *= 1.0 / (1.0 + (-g).exp()));
        Ok(())
    }

    /// Per row `[normalised, raw]` low-rank query (A.X-K2).
    fn q_gate_input(low: &[f32], raw: &[f32], rank: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(2 * low.len());
        for (a, b) in low.chunks_exact(rank).zip(raw.chunks_exact(rank)) {
            out.extend_from_slice(a);
            out.extend_from_slice(b);
        }
        out
    }

    /// Input of A.X-K2's output gate: the same `[normalised, raw]` low-rank query the query projection reads.
    fn mla_gate_input(m: &Mla, cfg: &ModelConfig, x: &[f32]) -> Result<Vec<f32>, String> {
        let (down, norm) = m.q_a.as_ref().ok_or("A.X-K2 gate without a low-rank query")?;
        let raw = down.forward(x)?;
        let mut low = raw.clone();
        rms(&mut low, norm, cfg.eps);
        Ok(Self::q_gate_input(&low, &raw, norm.len()))
    }

    fn mla_qkv_low(
        &self,
        m: &Mla,
        x: &[f32],
        positions: &[usize],
        table: &RopeTables,
        keep_low: bool,
    ) -> Result<(MlaQkv, Option<Vec<f32>>), String> {
        let cfg = &self.cfg;
        let mc = cfg
            .mla
            .as_ref()
            .ok_or("MLA layer without MLA configuration")?;
        let rows = positions.len();
        let heads = cfg.heads;
        let (nope, rope, value) = (mc.nope, mc.rope, mc.value);
        let dk = nope + rope;
        let mut low_kept = None;
        let q_full = match &m.q_a {
            Some((down, norm)) => {
                let mut low = down.forward(x)?;
                let raw = if m.q_gate { Some(low.clone()) } else { None };
                rms(&mut low, norm, cfg.eps);
                let q = match &raw {
                    Some(raw) => m.q.forward(&Self::q_gate_input(&low, raw, norm.len()))?,
                    None => m.q.forward(&low)?,
                };
                if keep_low {
                    low_kept = Some(low);
                }
                q
            }
            None => m.q.forward(x)?,
        };
        let kv_a = m.kv_a.forward(x)?;
        let width = mc.kv_lora + rope;
        let mut latent = Vec::with_capacity(rows * mc.kv_lora);
        for r in 0..rows {
            latent.extend_from_slice(&kv_a[r * width..r * width + mc.kv_lora]);
        }
        rms(&mut latent, &m.kv_a_norm, cfg.eps);
        let kv = m.kv_b.forward(&latent)?;
        let per_head = nope + value;
        let mut q = vec![0.0f32; rows * heads * dk];
        let mut k = vec![0.0f32; rows * heads * dk];
        let mut v = vec![0.0f32; rows * heads * value];
        for r in 0..rows {
            let pe = &kv_a[r * width + mc.kv_lora..(r + 1) * width];
            for h in 0..heads {
                let at = r * heads + h;
                let source = &q_full[at * dk..(at + 1) * dk];
                q[at * dk..at * dk + rope].copy_from_slice(&source[nope..]);
                q[at * dk + rope..(at + 1) * dk].copy_from_slice(&source[..nope]);
                k[at * dk..at * dk + rope].copy_from_slice(pe);
                let content = &kv[at * per_head..(at + 1) * per_head];
                k[at * dk + rope..(at + 1) * dk].copy_from_slice(&content[..nope]);
                v[at * value..(at + 1) * value].copy_from_slice(&content[nope..]);
            }
        }
        if mc.rotary {
            apply_rope(&mut q, heads, dk, rope, cfg.rope.neox, positions, table);
            apply_rope(&mut k, heads, dk, rope, cfg.rope.neox, positions, table);
        }
        Ok(([q, k, v], low_kept))
    }

    /// The attention tokens of every row of a sparse-attention layer: `None` for a row that attends to all of its `lengths[r]` tokens (at
    /// most `top_k` of them), otherwise the positions the lightning indexer ranks best. A layer without an indexer of its own returns the
    /// selection of the layer before. The keys of the indexer are written to the side store first (they are needed by later tokens).
    #[allow(clippy::too_many_arguments)]
    fn dsa_select(
        &self,
        i: usize,
        layer: &Layer,
        normed: &[f32],
        q_low: Option<&[f32]>,
        positions: &[usize],
        table: &RopeTables,
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<Option<Vec<u32>>>, String> {
        let rows = positions.len();
        let (Some(ic), Some(mc)) = (&self.cfg.indexer, &self.cfg.mla) else {
            return Err("sparse attention without an indexer configuration".into());
        };
        let Some(ix) = layer.indexer.as_deref() else {
            let previous = self.dsa.selection.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            if previous.len() != rows {
                return Err(format!("layer {i} shares the sparse-attention selection of the layer before, which did not run on these tokens"));
            }
            return Ok(previous);
        };
        let q_low = q_low.ok_or("sparse attention needs the low-rank query")?;
        let (heads, dim) = (ic.heads, ic.dim);
        let mut q = ix.q_b.forward(q_low)?;
        let mut k = ix.k.forward(normed)?;
        layer_norm(&mut k, &ix.k_norm, Some(&ix.k_norm_bias), ic.norm_eps);
        let weights = ix.proj.forward(normed)?;
        if ic.rope_last {
            // the rotated values are the last ones of the head: move them to the front of queries and keys alike (dot products do not
            // depend on the order of the values as long as both sides agree)
            for head in q.chunks_exact_mut(dim).chain(k.chunks_exact_mut(dim)) {
                head.rotate_right(mc.rope);
            }
        }
        apply_rope(&mut q, heads, dim, mc.rope, ic.neox, positions, table);
        apply_rope(&mut k, 1, dim, mc.rope, ic.neox, positions, table);
        let slot_of = |r: usize, p: usize| tables[r * self.stride + p / self.block_size] as usize * self.block_size + p % self.block_size;
        let mut store = self.dsa.keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if store.len() < self.cfg.layers {
            store.resize_with(self.cfg.layers, Vec::new);
        }
        if store[i].is_empty() {
            store[i] = vec![0.0; self.pool_blocks * self.block_size * ic.store_width()];
        }
        let width = ic.store_width();
        let gate = match &ix.pool {
            Some((gate, _)) => gate.forward(normed)?,
            None => Vec::new(),
        };
        let keys = &mut store[i];
        for (r, &position) in positions.iter().enumerate() {
            let slot = slot_of(r, position);
            keys[slot * width..slot * width + dim].copy_from_slice(&k[r * dim..(r + 1) * dim]);
            if !gate.is_empty() {
                keys[slot * width + dim..(slot + 1) * width].copy_from_slice(&gate[r * dim..(r + 1) * dim]);
            }
        }
        let keys: &[f32] = keys;
        let (scale, head_scale) = ((dim as f32).powf(-0.5), (heads as f32).powf(-0.5));
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE.get_or_init(|| std::env::var_os("FLLM_DSA_TRACE").is_some());
        let selected: Vec<Option<Vec<u32>>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let n = lengths[r] as usize;
                if n <= ic.topk && ix.pool.is_none() {
                    return None;
                }
                if let Some((_, ape)) = &ix.pool {
                    return Some(pooled_selection(ic, &q[r * heads * dim..(r + 1) * heads * dim], &weights[r * heads..(r + 1) * heads], ape, n, |p| &keys[slot_of(r, p) * width..(slot_of(r, p) + 1) * width], trace));
                }
                let scored: Vec<(f32, u32)> = (0..n)
                    .map(|p| {
                        let slot = slot_of(r, p);
                        let key = &keys[slot * width..slot * width + dim];
                        let mut score = 0.0f32;
                        for h in 0..heads {
                            let dot = compute::dot(&q[(r * heads + h) * dim..(r * heads + h + 1) * dim], key) * scale;
                            if dot > 0.0 {
                                score += dot * weights[r * heads + h] * head_scale;
                            }
                        }
                        (score, p as u32)
                    })
                    .collect();
                if trace {
                    let mut all = scored.clone();
                    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    eprintln!("[dsa-scores] layer {i} position {}: {:?}", positions[r], &all[..all.len().min(ic.topk + 3)]);
                }
                Some(best_positions(scored, ic.topk))
            })
            .collect();
        if trace {
            eprintln!("[dsa] indexer {ic:?}");
            for (r, rows_selection) in selected.iter().enumerate() {
                eprintln!("[dsa] layer {i} position {}: {:?}", positions[r], rows_selection);
            }
        }
        *self.dsa.selection.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = selected.clone();
        Ok(selected)
    }

    /// Bytes one cache block adds to an exported block for the indexer keys (0 without sparse attention).
    pub(crate) fn dsa_block_bytes(&self) -> usize {
        match (&self.cfg.indexer, self.dsa_dense) {
            (Some(ic), false) => self.layers.iter().filter(|l| l.indexer.is_some()).count() * self.block_size * ic.store_width() * 4,
            _ => 0,
        }
    }

    /// Calls `f(layer keys, first value of the block, values per block)` for every layer with an indexer.
    fn dsa_for_blocks(&self, block: usize, mut f: impl FnMut(&mut Vec<f32>, usize, usize)) {
        let Some(ic) = &self.cfg.indexer else { return };
        if self.dsa_device {
            // the keys live in the device stores: the block's rows go down, `f` works on them, and they go back up
            let (Some(weights), Some(stream)) = (self.backend_weights.as_ref(), self.backend_stream.as_ref()) else { return };
            let Ok(mut stream) = stream.lock() else { return };
            let per_block = self.block_size * ic.store_width();
            for dev in &weights.layers {
                let Some(ds) = &dev.dsa else { continue };
                let Ok(mut region) = ds.store.slice(block * per_block * 4, per_block * 4) else { continue };
                let mut bytes = vec![0u8; per_block * 4];
                if stream.download(&mut bytes, &region).is_err() {
                    continue;
                }
                let mut values: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                f(&mut values, 0, per_block);
                let out: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = stream.upload(&mut region, &out);
            }
            return;
        }
        let mut store = self.dsa.keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if store.len() < self.cfg.layers {
            store.resize_with(self.cfg.layers, Vec::new);
        }
        let per_block = self.block_size * ic.store_width();
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.indexer.is_none() {
                continue;
            }
            if store[i].is_empty() {
                store[i] = vec![0.0; self.pool_blocks * per_block];
            }
            f(&mut store[i], block * per_block, per_block);
        }
    }

    /// A copy of a cache block (the fork of `n > 1` choices) takes the indexer keys along.
    pub(crate) fn dsa_copy_block(&self, src: usize, dst: usize) {
        let mut moved: Vec<Vec<f32>> = Vec::new();
        self.dsa_for_blocks(src, |keys, at, n| moved.push(keys[at..at + n].to_vec()));
        let mut it = moved.into_iter();
        self.dsa_for_blocks(dst, |keys, at, n| {
            if let Some(values) = it.next() {
                keys[at..at + n].copy_from_slice(&values);
            }
        });
    }

    /// The indexer keys of a block as little-endian f32 values (appended to an exported block).
    pub(crate) fn dsa_export_block(&self, block: usize, out: &mut Vec<u8>) {
        if self.dsa_dense {
            return;
        }
        self.dsa_for_blocks(block, |keys, at, n| {
            for v in &keys[at..at + n] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        });
    }

    /// Restores the indexer keys of a block from the tail of an exported block.
    pub(crate) fn dsa_import_block(&self, block: usize, data: &[u8]) {
        let mut at = 0;
        self.dsa_for_blocks(block, |keys, first, n| {
            for v in &mut keys[first..first + n] {
                if let Some(b) = data.get(at..at + 4) {
                    *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                at += 4;
            }
        });
    }

    /// Shape of the Gated DeltaNet layers, when the model has any.
    /// `FLLM_LAYER_CHECK=1`: runs layer `i` with the host reference on `host_in` (the residual stream the device layer started
    /// from) and prints how far the device result `x` is from it.
    #[allow(clippy::too_many_arguments)]
    fn layer_check(
        &self,
        stream: &mut dyn crate::backend::Stream,
        (first, i): (usize, usize),
        kv_offset: usize,
        x: &crate::backend::DeviceBuffer,
        mut host_x: Vec<f32>,
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<(), String> {
        let mut trace = crate::cpu_profile::Trace::new(false, positions.len());
        if self.cfg.inkling.is_some() {
            // likewise (its convolution histories are fed step by step like a host run would)
            host_x = self.inkling_layers(&host_x, positions, tables, lengths, first..i + 1)?;
        } else if self.cfg.inkling2.is_some() {
            host_x = self.inkling2_layers(&host_x, positions, tables, lengths)?;
        } else if self.cfg.minimax3.is_some() {
            // the host pass of this model has its own layer loop (and keeps its own per-sequence state, which the check feeds step by step like a host run would)
            host_x = self.minimax3_layers(&host_x, positions, tables, lengths, first..i + 1)?;
        } else {
            self.host_layers(first..i + 1, kv_offset, &mut host_x, positions, tables, lengths, key, value, &mut trace, None, &mut Vec::new())?;
        }
        let mut dev = vec![0.0f32; host_x.len()];
        stream.download(cast_f32_to_u8_mut(&mut dev), x).map_err(|e| e.to_string())?;
        let rms = (host_x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / host_x.len().max(1) as f64).sqrt();
        let worst = dev.iter().zip(&host_x).map(|(a, b)| f64::from((a - b).abs())).fold(0.0, f64::max);
        let mean = dev.iter().zip(&host_x).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>() / host_x.len().max(1) as f64;
        let name = if first < i { format!("{first}..{i}") } else { i.to_string() };
        eprintln!(
            "[layer-check] layer {name} rows {}: max|dev-host| {worst:.5} mean {mean:.6} rms {rms:.4} (max/rms {:.4})",
            positions.len(),
            worst / rms.max(1e-12)
        );
        Ok(())
    }

    /// A short-convolution layer on the device: input projection, gated convolution kernel, output projection added to the residual.
    #[allow(clippy::too_many_arguments)]
    fn shortconv_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        kernel: usize,
        dc: &DeviceShortConv,
        dev_layer: &DeviceLayerWeights,
        plan: &[DeltaPlanRun],
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let resets = self.delta_claim(dc.ordinal, plan)?;
        let mut proj = scratch.acquire(rows * 3 * hidden * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.quantized_linear(&mut proj, normed, &dc.input, dc.input.bias.as_ref()).map_err(err)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();
        let layer_bytes = (hidden * (kernel - 1) * 4).next_multiple_of(256);
        stream
            .shortconv_layer(hidden, kernel, &dc.conv, dc.bias.as_ref(), &runs, dc.ordinal * layer_bytes, &proj, &mut out)
            .map_err(err)?;
        let residual_scale = self.cfg.residual_scale;
        let out_w = dev_layer.out.as_ref().ok_or("ShortConv layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none()
            && stream.quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale).map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref()).map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [proj, out] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    fn mamba1_shape(&self) -> Option<crate::backend::Mamba1Shape> {
        let mc = self.cfg.mamba1.as_ref()?;
        self.layers.iter().any(|l| matches!(l.attn, Attn::Mamba1(_))).then_some(crate::backend::Mamba1Shape {
            inner: mc.inner,
            state: mc.state,
            rank: mc.rank,
            conv_kernel: mc.conv_kernel,
            bc_rms_eps: mc.bc_rms_eps,
        })
    }

    fn zaya_shape(&self) -> Option<crate::backend::ZayaShape> {
        let z = self.cfg.zaya.as_ref()?;
        self.layers.iter().any(|l| l.zaya.is_some()).then(|| crate::backend::ZayaShape { heads: self.cfg.heads, kv_heads: self.cfg.kv_heads, head_dim: self.cfg.layer_head_dim(0), k0: z.k0, k1: z.k1 })
    }

    /// Whether the experts of every ZAYA layer can take the device MoE path (a packed or half-precision format with widths the kernels accept).
    /// Do all the experts of a mixture of attention heads have one packed format the device expert kernels read (widths a multiple of 32, k-quants 256)?
    fn moa_experts_ok(moa: &Moa, hidden: usize) -> bool {
        let Some(first) = moa.q.first() else {
            return false;
        };
        let attn_hidden = first.rows;
        let align = |kind: u32| if matches!(kind, 10..=14 | 16..=19 | 21 | 22 | 29) { 256 } else { 32 };
        let same = |ls: &[Linear], rows: usize, cols: usize| {
            let Some((kind0, _)) = ls.first().and_then(|l| l.packed_weights()) else {
                return false;
            };
            hidden.is_multiple_of(align(kind0))
                && attn_hidden.is_multiple_of(align(kind0))
                && ls.iter().all(|l| l.packed_weights().is_some_and(|(k, _)| k == kind0) && l.rows == rows && l.cols == cols && l.bias.is_none())
        };
        same(&moa.q, attn_hidden, hidden) && same(&moa.out, hidden, attn_hidden)
    }

    fn zaya_experts_ok(&self) -> bool {
        self.layers.iter().all(|l| match &l.ffn {
            Ffn::Moe(moe) => moe.experts.first().is_some_and(|e| {
                let kinds: Vec<i32> = [e.gate.as_ref(), Some(&e.up), Some(&e.down)]
                    .into_iter()
                    .flatten()
                    .map(|lin| lin.packed_weights().map_or(0, |(k, _)| i32::try_from(k).unwrap_or(-1)))
                    .collect();
                let ok = |id: i32| matches!(id, 1 | 30 | 2 | 3 | 6 | 7 | 8 | 10..=14 | 16..=23 | 29 | 39 | 40);
                kinds.iter().all(|&k| ok(k)) && e.up.cols.is_multiple_of(32) && e.up.rows.is_multiple_of(32)
            }),
            _ => true,
        })
    }

    fn rglru_shape(&self) -> Option<crate::backend::RgLruShape> {
        let rg = self.cfg.rglru.as_ref()?;
        self.layers.iter().any(|l| matches!(l.attn, Attn::Rglru(_))).then_some(crate::backend::RgLruShape { width: rg.width, kernel: rg.kernel, blocks: rg.blocks })
    }

    /// A RecurrentGemma recurrent block on the device: the two input projections, the convolution / gate / recurrence kernel, the output projection added to the residual.
    #[allow(clippy::too_many_arguments)]
    fn rglru_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        shape: &crate::backend::RgLruShape,
        dr: &DeviceRgLru,
        dev_layer: &DeviceLayerWeights,
        plan: &[DeltaPlanRun],
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let resets = self.delta_claim(dr.ordinal, plan)?;
        let width = shape.width;
        let mut xin = scratch.acquire(rows * width * 4).map_err(err)?;
        let mut gate_y = scratch.acquire(rows * width * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * width * 4).map_err(err)?;
        stream.quantized_linear(&mut xin, normed, &dr.x, dr.x.bias.as_ref()).map_err(err)?;
        stream.quantized_linear(&mut gate_y, normed, &dr.y, dr.y.bias.as_ref()).map_err(err)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();
        let offset = dr.ordinal * shape.layer_state_bytes();
        stream.rglru_cell(shape, &dr.weights, &runs, offset, &xin, &gate_y, &mut out).map_err(err)?;
        let residual_scale = self.cfg.residual_scale;
        let out_w = dev_layer.out.as_ref().ok_or("RG-LRU layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none() && stream.quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale).map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref()).map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [xin, gate_y, out] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    fn xlstm_shape(&self) -> Option<crate::backend::XlstmShape> {
        let xc = self.cfg.xlstm.as_ref()?;
        self.layers.iter().find_map(|l| match &l.attn {
            Attn::Xlstm(m) => Some(crate::backend::XlstmShape {
                heads: m.heads,
                dqk: m.dqk,
                dv: self.cfg.hidden / m.heads,
                gate_cap: xc.gate_cap,
                eps: xc.eps,
                norm_eps: self.cfg.eps,
            }),
            _ => None,
        })
    }

    /// An xLSTM layer on the device: the six projections, the cell kernel, the output projection added to the residual stream.
    #[allow(clippy::too_many_arguments)]
    fn xlstm_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        shape: &crate::backend::XlstmShape,
        dx: &DeviceXlstm,
        dev_layer: &DeviceLayerWeights,
        plan: &[DeltaPlanRun],
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let resets = self.delta_claim(dx.ordinal, plan)?;
        let (heads, dqk, dv) = (shape.heads, shape.dqk, shape.dv);
        let mut q = scratch.acquire(rows * heads * dqk * 4).map_err(err)?;
        let mut k = scratch.acquire(rows * heads * dqk * 4).map_err(err)?;
        let mut v = scratch.acquire(rows * heads * dv * 4).map_err(err)?;
        let mut o = scratch.acquire(rows * heads * dv * 4).map_err(err)?;
        let mut ig = scratch.acquire(rows * heads * 4).map_err(err)?;
        let mut fg = scratch.acquire(rows * heads * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * heads * dv * 4).map_err(err)?;
        for (dst, weight) in [(&mut q, &dx.q), (&mut k, &dx.k), (&mut v, &dx.v), (&mut o, &dx.o), (&mut ig, &dx.i), (&mut fg, &dx.f)] {
            stream.quantized_linear(dst, normed, weight, weight.bias.as_ref()).map_err(err)?;
        }
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();
        let offset = dx.ordinal * shape.layer_state_bytes();
        stream.xlstm_cell(shape, &dx.norm, &runs, offset, &q, &k, &v, &o, &ig, &fg, &mut out).map_err(err)?;
        let residual_scale = self.cfg.residual_scale;
        let out_w = dev_layer.out.as_ref().ok_or("xLSTM layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none() && stream.quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale).map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref()).map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [q, k, v, o, ig, fg, out] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    /// A Mamba-1 layer on the device: input projection, convolution kernel, x_proj, dt/B/C normalisation, dt_proj, selective scan, output
    /// projection added to the residual stream.
    #[allow(clippy::too_many_arguments)]
    fn mamba1_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        shape: &crate::backend::Mamba1Shape,
        dm: &DeviceMamba1,
        dev_layer: &DeviceLayerWeights,
        plan: &[DeltaPlanRun],
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let resets = self.delta_claim(dm.ordinal, plan)?;
        let (inner, rank, state) = (shape.inner, shape.rank, shape.state);
        let mut proj = scratch.acquire(rows * 2 * inner * 4).map_err(err)?;
        let mut mixed = scratch.acquire(rows * inner * 4).map_err(err)?;
        let mut split = scratch.acquire(rows * (rank + 2 * state) * 4).map_err(err)?;
        let mut dt_in = scratch.acquire(rows * rank * 4).map_err(err)?;
        let mut dt = scratch.acquire(rows * inner * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * inner * 4).map_err(err)?;
        stream.quantized_linear(&mut proj, normed, &dm.input, dm.input.bias.as_ref()).map_err(err)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();
        let offset = dm.ordinal * shape.layer_state_bytes();
        stream.mamba1_conv(shape, &dm.conv, dm.conv_bias.as_ref(), &runs, offset, &proj, &mut mixed).map_err(err)?;
        stream.quantized_linear(&mut split, &mixed, &dm.x_proj, dm.x_proj.bias.as_ref()).map_err(err)?;
        stream.mamba1_prep(shape, &mut split, &mut dt_in, rows, dm.norms.as_ref().map(|w| [&w[0], &w[1], &w[2]])).map_err(err)?;
        stream.quantized_linear(&mut dt, &dt_in, &dm.dt_proj, dm.dt_proj.bias.as_ref()).map_err(err)?;
        stream.mamba1_scan(shape, &dm.decay, &dm.skip, &runs, offset, &split, &dt, &mixed, &proj, &mut out).map_err(err)?;
        let residual_scale = self.cfg.residual_scale;
        let out_w = dev_layer.out.as_ref().ok_or("Mamba layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none()
            && stream.quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale).map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref()).map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [proj, mixed, split, dt_in, dt, out] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    fn mamba_shape(&self) -> Option<crate::backend::MambaShape> {
        let mc = self.cfg.mamba.as_ref()?;
        self.layers.iter().any(|l| matches!(l.attn, Attn::Mamba(_)) || l.parallel.is_some()).then(|| crate::backend::MambaShape {
            inner: mc.inner,
            state: mc.state,
            heads: mc.heads,
            groups: mc.groups,
            conv_kernel: mc.conv_kernel,
            norm_groups: mc.norm_groups.max(1),
            step_min: mc.step_min,
            eps: self.cfg.eps,
            norm_mode: match mc.norm {
                crate::config::MambaNorm::GateThenNorm => 0,
                crate::config::MambaNorm::NoNorm => 1,
                crate::config::MambaNorm::NormThenGate => 2,
            },
        })
    }

    /// A Mamba-2 layer on the device: input projection, convolution + scan + gated norm kernels, output projection added to the
    /// residual stream. The state lives in the sequence's device buffer (see `state_plan`).
    #[allow(clippy::too_many_arguments)]
    fn mamba_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        shape: &crate::backend::MambaShape,
        dm: &DeviceMamba,
        dev_layer: &DeviceLayerWeights,
        out_override: Option<&crate::backend::DeviceWeight>,
        plan: &[DeltaPlanRun],
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let resets = self.delta_claim(dm.ordinal, plan)?;
        let conv_dim = shape.conv_dim();
        let width = shape.inner + conv_dim + shape.heads;
        let mut proj = scratch.acquire(rows * width * 4).map_err(err)?;
        let mut mixed = scratch.acquire(rows * conv_dim * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * shape.inner * 4).map_err(err)?;
        stream.quantized_linear(&mut proj, normed, &dm.input, dm.input.bias.as_ref()).map_err(err)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();
        let weights = crate::backend::MambaWeights {
            conv: &dm.conv,
            conv_bias: dm.conv_bias.as_ref(),
            dt_bias: &dm.dt_bias,
            decay: &dm.decay,
            skip: &dm.skip,
            norm: &dm.norm,
        };
        stream
            .mamba2_layer(shape, &weights, &runs, dm.ordinal * shape.layer_state_bytes(), &proj, &mut mixed, &mut out)
            .map_err(err)?;
        let residual_scale = self.cfg.residual_scale;
        let out_w = out_override.or(dev_layer.out.as_ref()).ok_or("Mamba layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none()
            && stream
                .quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale)
                .map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref()).map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [proj, mixed, out] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    fn kda_shape(&self) -> Option<crate::backend::KdaShape> {
        let kc = self.cfg.hybrid.kda.as_ref()?;
        self.layers.iter().any(|l| matches!(l.attn, Attn::Kda(_))).then_some(crate::backend::KdaShape {
            heads: kc.heads,
            head_dim: kc.head_dim,
            conv_kernel: kc.conv_kernel,
            eps: self.cfg.eps,
            lower_bound: kc.lower_bound,
        })
    }

    fn delta_shape(&self) -> Option<crate::backend::DeltaShape> {
        let dc = self.cfg.delta.as_ref()?;
        self.layers.iter().any(|l| matches!(l.attn, Attn::Linear(_))).then(|| crate::backend::DeltaShape {
            k_heads: dc.k_heads,
            v_heads: dc.v_heads,
            k_dim: dc.k_dim,
            v_dim: dc.v_dim,
            conv_kernel: dc.conv_kernel,
            tiled_heads: dc.tiled_heads,
            sigmoid_gate: dc.sigmoid_gate,
            beta_scale: dc.beta_scale,
            eps: dc.norm_eps.unwrap_or(self.cfg.eps),
        })
    }

    /// Splits the batch into runs of consecutive tokens of one sequence (sequences are identified by their first KV block, as on
    /// the host) and finds or creates each run's state buffer on the device. Least recently used sequences make room beyond
    /// `state_capacity`; a sequence that lost its state fails the position check of `delta_claim` like it does on the host.
    fn delta_plan(
        &self,
        shape: &crate::backend::DeltaShape,
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<DeltaPlanRun>, String> {
        let layers = self.layers.iter().filter(|l| matches!(l.attn, Attn::Linear(_))).count();
        // Qwen3.8-Flash-Next keeps the convolution history of its n-gram embeddings behind the DeltaNet states
        let (extra, extra_bytes) = self.q4_state_extra();
        self.state_plan_sized(layers + extra, layers * shape.layer_state_bytes() + extra * extra_bytes, tables, lengths)
    }

    /// `delta_plan` for any recurrent mixer kept in a device state buffer: `layers` layers of `layer_bytes` bytes each.
    fn state_plan(&self, layers: usize, layer_bytes: usize, tables: &[i64], lengths: &[i64]) -> Result<Vec<DeltaPlanRun>, String> {
        self.state_plan_sized(layers, layers * layer_bytes, tables, lengths)
    }

    /// `state_plan` for a state buffer of `bytes` bytes that tracks `layers` token counts.
    fn state_plan_sized(&self, layers: usize, bytes: usize, tables: &[i64], lengths: &[i64]) -> Result<Vec<DeltaPlanRun>, String> {
        let backend = self.backend.as_ref().ok_or("accelerator backend is not initialised")?;
        let rows = lengths.len();
        let mut store = self
            .device_states
            .lock()
            .map_err(|_| "recurrent state lock poisoned")?;
        let batch_start = store.clock;
        let mut plan: Vec<DeltaPlanRun> = Vec::new();
        let mut start = 0;
        while start < rows {
            let first = tables[start * self.stride];
            let position = lengths[start] as usize - 1;
            let mut end = start + 1;
            while end < rows && tables[end * self.stride] == first && lengths[end] == lengths[end - 1] + 1 {
                end += 1;
            }
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) {
                if store.map.len() >= self.state_capacity {
                    let oldest = store
                        .map
                        .iter()
                        .min_by_key(|(_, s)| s.used)
                        .map(|(k, s)| (*k, s.used));
                    if let Some((key, used)) = oldest {
                        if used > batch_start {
                            return Err("more sequences in one batch than recurrent states".into());
                        }
                        if let Some(old) = store.map.remove(&key) {
                            store.free.push(old.buf);
                        }
                    }
                }
                let buf = match store.free.pop() {
                    Some(buf) => buf,
                    None => backend.allocate_buffer(bytes).map_err(|e| e.to_string())?,
                };
                store.map.insert(first, DeviceSeq { used: clock, buf, lens: vec![0; layers] });
            }
            let seq = store.map.get_mut(&first).ok_or("recurrent state vanished")?;
            seq.used = clock;
            plan.push(DeltaPlanRun { first, buf: seq.buf.clone(), start, n: end - start, position });
            start = end;
        }
        Ok(plan)
    }

    /// Checks that layer `ordinal` holds exactly the tokens before each run and counts the run in; returns whether the run
    /// starts a sequence (the kernels then ignore the old state).
    fn delta_claim(&self, ordinal: usize, plan: &[DeltaPlanRun]) -> Result<Vec<bool>, String> {
        let mut store = self
            .device_states
            .lock()
            .map_err(|_| "recurrent state lock poisoned")?;
        let mut resets = Vec::with_capacity(plan.len());
        for run in plan {
            let seq = store.map.get_mut(&run.first).ok_or("recurrent state vanished")?;
            if run.position == 0 {
                seq.lens[ordinal] = 0;
            }
            if seq.lens[ordinal] != run.position {
                return Err(format!(
                    "recurrent state out of sync (holds {} tokens, got position {})",
                    seq.lens[ordinal], run.position
                ));
            }
            seq.lens[ordinal] += run.n;
            resets.push(run.position == 0);
        }
        Ok(resets)
    }

    /// Debug aid (`FLLM_DELTA_CHECK=1`): runs the host reference (`cpu_delta`) on the projections the device computed and
    /// reports the largest deviation of the kernels' output; the reference keeps its own state per sequence and layer.
    #[allow(clippy::too_many_arguments)]
    fn delta_check(
        &self,
        stream: &mut dyn crate::backend::Stream,
        layer: usize,
        shape: &crate::backend::DeltaShape,
        plan: &[DeltaPlanRun],
        inputs: [&crate::backend::DeviceBuffer; 4],
        out: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        use std::collections::HashMap;
        use std::sync::{LazyLock, Mutex};
        type Shadow = HashMap<(i64, usize), (Vec<f32>, Vec<f32>)>;
        static SHADOW: LazyLock<Mutex<Shadow>> = LazyLock::new(Default::default);
        static WORST: Mutex<f64> = Mutex::new(0.0);
        let Attn::Linear(d) = &self.layers[layer].attn else {
            return Ok(());
        };
        let (conv_dim, value_dim, vh) = (shape.conv_dim(), shape.value_dim(), shape.v_heads);
        let fetch = |stream: &mut dyn crate::backend::Stream, buf: &crate::backend::DeviceBuffer, n: usize| {
            let mut host = vec![0.0f32; n];
            stream.download(cast_f32_to_u8_mut(&mut host), buf).map(|()| host).map_err(|e| e.to_string())
        };
        let qkv = fetch(stream, inputs[0], rows * conv_dim)?;
        let z = fetch(stream, inputs[1], rows * value_dim)?;
        let beta = fetch(stream, inputs[2], rows * vh)?;
        let alpha = fetch(stream, inputs[3], rows * vh)?;
        let got = fetch(stream, out, rows * value_dim)?;
        let params = crate::cpu_delta::Layer {
            k_heads: shape.k_heads,
            v_heads: vh,
            k_dim: shape.k_dim,
            v_dim: shape.v_dim,
            conv_kernel: shape.conv_kernel,
            beta_scale: shape.beta_scale,
            eps: shape.eps,
            tiled_heads: shape.tiled_heads,
            sigmoid_gate: shape.sigmoid_gate,
            conv: &d.conv,
            dt_bias: &d.dt_bias,
            decay: &d.decay,
            norm: &d.norm,
        };
        let mut shadow = SHADOW.lock().map_err(|_| "delta check lock poisoned")?;
        let (mut worst, mut scale) = (0.0f64, 0.0f64);
        for run in plan {
            let entry = shadow.entry((run.first, layer)).or_default();
            if run.position == 0 || entry.0.is_empty() {
                *entry = (vec![0.0; conv_dim * (shape.conv_kernel - 1)], vec![0.0; vh * shape.k_dim * shape.v_dim]);
            }
            let (a, b) = (run.start, run.start + run.n);
            let mut want = vec![0.0f32; run.n * value_dim];
            crate::cpu_delta::run(
                &params,
                &mut entry.0,
                &mut entry.1,
                (&qkv[a * conv_dim..b * conv_dim], &z[a * value_dim..b * value_dim], &beta[a * vh..b * vh], &alpha[a * vh..b * vh]),
                &mut want,
                run.n,
            );
            for (w, g) in want.iter().zip(&got[a * value_dim..b * value_dim]) {
                worst = worst.max(f64::from((w - g).abs()));
                scale = scale.max(f64::from(w.abs()));
            }
        }
        let mut all = WORST.lock().map_err(|_| "delta check lock poisoned")?;
        if worst > *all * 1.5 || worst.is_nan() {
            *all = worst;
            eprintln!("[delta-check] layer {layer}: new largest deviation {worst:.3e} (outputs up to {scale:.3e}, rows {rows})");
        }
        Ok(())
    }

    /// One Gated DeltaNet layer on the device: projections, the recurrence kernels, output projection added to the residual.
    #[allow(clippy::too_many_arguments)]
    fn delta_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        shape: &crate::backend::DeltaShape,
        dd: &DeviceDelta,
        dev_layer: &DeviceLayerWeights,
        (layer, plan): (usize, &[DeltaPlanRun]),
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let resets = self.delta_claim(dd.ordinal, plan)?;
        let (conv_dim, value_dim, vh) = (shape.conv_dim(), shape.value_dim(), shape.v_heads);
        let mut qkv = scratch.acquire(rows * conv_dim * 4).map_err(err)?;
        let mut mixed = scratch.acquire(rows * conv_dim * 4).map_err(err)?;
        let mut z = scratch.acquire(rows * value_dim * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * value_dim * 4).map_err(err)?;
        let mut beta = scratch.acquire(rows * vh * 4).map_err(err)?;
        let mut alpha = scratch.acquire(rows * vh * 4).map_err(err)?;
        stream.quantized_linear(&mut qkv, normed, &dd.qkv, dd.qkv.bias.as_ref()).map_err(err)?;
        stream.quantized_linear(&mut z, normed, &dd.gate, dd.gate.bias.as_ref()).map_err(err)?;
        stream.quantized_linear(&mut beta, normed, &dd.beta, dd.beta.bias.as_ref()).map_err(err)?;
        stream.quantized_linear(&mut alpha, normed, &dd.alpha, dd.alpha.bias.as_ref()).map_err(err)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();
        let weights = crate::backend::DeltaWeights {
            conv: &dd.conv,
            dt_bias: &dd.dt_bias,
            decay: &dd.decay,
            norm: &dd.norm,
        };
        stream
            .delta_layer(
                shape,
                &weights,
                &runs,
                dd.ordinal * shape.layer_state_bytes(),
                &qkv,
                &z,
                &beta,
                &alpha,
                &mut mixed,
                &mut out,
            )
            .map_err(err)?;
        if std::env::var_os("FLLM_DELTA_CHECK").is_some() {
            self.delta_check(stream, layer, shape, plan, [&qkv, &z, &beta, &alpha], &out, rows)?;
        }
        let residual_scale = self.cfg.residual_scale;
        let out_w = dev_layer.out.as_ref().ok_or("DeltaNet layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none()
            && stream
                .quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale)
                .map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream
                .quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref())
                .map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [qkv, mixed, z, out, beta, alpha] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    /// Gated DeltaNet for a batch of tokens, one token at a time per sequence because the state
    /// depends on every earlier token. Sequences are identified by their first KV block.
    fn delta_forward(
        &self,
        d: &DeltaNet,
        out_projection: &Linear,
        layer: usize,
        x: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let dc = cfg.delta.as_ref().ok_or("missing DeltaNet configuration")?;
        let rows = lengths.len();
        let (kh, vh, hk, hv, ksz) = (dc.k_heads, dc.v_heads, dc.k_dim, dc.v_dim, dc.conv_kernel);
        let key_dim = kh * hk;
        let value_dim = vh * hv;
        let conv_dim = 2 * key_dim + value_dim;
        let params = crate::cpu_delta::Layer {
            k_heads: kh,
            v_heads: vh,
            k_dim: hk,
            v_dim: hv,
            conv_kernel: ksz,
            beta_scale: dc.beta_scale,
            eps: dc.norm_eps.unwrap_or(cfg.eps),
            // HF checkpoints (and fLLM's converter) group the value heads consecutively;
            // llama.cpp's Qwen3.5 files store them tiled (value head j belongs to key head
            // j % key heads). `DeltaConfig::tiled_heads` carries the file's grouping.
            tiled_heads: dc.tiled_heads,
            sigmoid_gate: dc.sigmoid_gate,
            conv: &d.conv,
            dt_bias: &d.dt_bias,
            decay: &d.decay,
            norm: &d.norm,
        };
        // Siblings with one input share the activation packing and one work queue.
        let mut wide = Linear::forward_group(&[&d.qkv, &d.gate], x)?.into_iter();
        let (qkv, z) = wide.next().zip(wide.next()).ok_or("DeltaNet projection group")?;
        let mut narrow = Linear::forward_group(&[&d.beta, &d.alpha], x)?.into_iter();
        let (beta, alpha) = narrow.next().zip(narrow.next()).ok_or("DeltaNet gate group")?;
        let mut out = vec![0.0f32; rows * value_dim];
        let mut store = self
            .states
            .lock()
            .map_err(|_| "recurrent state lock poisoned")?;
        // Rows of one sequence with consecutive positions form a run: the state is folded
        // through the whole run at once instead of token by token.
        let mut start = 0;
        while start < rows {
            let first = tables[start * self.stride];
            let position = lengths[start] as usize - 1;
            let mut end = start + 1;
            while end < rows
                && tables[end * self.stride] == first
                && lengths[end] == lengths[end - 1] + 1
            {
                end += 1;
            }
            let n = end - start;
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store
                    .map
                    .iter()
                    .min_by_key(|(_, s)| s.used)
                    .map(|(k, _)| *k)
                {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState {
                used: clock,
                layers: (0..cfg.layers).map(|_| None).collect(),
            });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState {
                len: 0,
                conv: vec![0.0; conv_dim * (ksz - 1)],
                rec: vec![0.0; vh * hk * hv],
            });
            if state.len != position {
                return Err(format!(
                    "recurrent state out of sync (holds {} tokens, got position {position})",
                    state.len
                ));
            }
            state.len += n;
            // copies the caller wants inside this run (the verification of draft tokens): fold up to each point, copy, go on
            let points = self.step_ckpts.lock().map_err(|_| "step checkpoint lock poisoned")?.points(first, position, n);
            let mut done = 0;
            for cut in points.iter().copied().chain([n]) {
                let (a, b) = (start + done, start + cut);
                crate::cpu_delta::run(
                    &params,
                    &mut state.conv,
                    &mut state.rec,
                    (
                        &qkv[a * conv_dim..b * conv_dim],
                        &z[a * value_dim..b * value_dim],
                        &beta[a * vh..b * vh],
                        &alpha[a * vh..b * vh],
                    ),
                    &mut out[a * value_dim..b * value_dim],
                    cut - done,
                );
                if cut < n {
                    self.step_ckpts.lock().map_err(|_| "step checkpoint lock poisoned")?.record(first, position + cut, cfg.layers, layer, &*state);
                }
                done = cut;
            }
            start = end;
        }
        drop(store);
        out_projection.forward(&out)
    }

    /// LFM2: project [B,C,x], convolve B*x causally, then project C*conv(B*x).
    fn shortconv_forward(
        &self,
        m: &ShortConv,
        projection: &Linear,
        layer: usize,
        input: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let kernel = cfg
            .shortconv
            .as_ref()
            .ok_or("missing ShortConv configuration")?
            .kernel;
        let hidden = cfg.hidden;
        let projected = m.input.forward(input)?;
        let mut output = vec![0.0; lengths.len() * hidden];
        let mut store = self
            .states
            .lock()
            .map_err(|_| "recurrent state lock poisoned")?;
        for (row, &length) in lengths.iter().enumerate() {
            let position = usize::try_from(length)
                .ok()
                .and_then(|n| n.checked_sub(1))
                .ok_or("invalid ShortConv sequence position")?;
            let first = tables[row * self.stride];
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store
                    .map
                    .iter()
                    .min_by_key(|(_, s)| s.used)
                    .map(|(key, _)| *key)
                {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState {
                used: clock,
                layers: (0..cfg.layers).map(|_| None).collect(),
            });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState {
                len: 0,
                conv: vec![0.0; hidden * (kernel - 1)],
                rec: Vec::new(),
            });
            if state.len != position {
                return Err(format!(
                    "ShortConv layer {layer} state holds {} tokens, got position {position}",
                    state.len
                ));
            }
            let values = &projected[row * 3 * hidden..(row + 1) * 3 * hidden];
            let (b, rest) = values.split_at(hidden);
            let (c, x) = rest.split_at(hidden);
            for channel in 0..hidden {
                let history = &mut state.conv[channel * (kernel - 1)..(channel + 1) * (kernel - 1)];
                let weights = &m.conv[channel * kernel..(channel + 1) * kernel];
                let current = b[channel] * x[channel];
                let mut value = m.bias.as_ref().map_or(0.0, |bias| bias[channel]);
                for (weight, previous) in weights.iter().zip(history.iter()) {
                    value += weight * previous;
                }
                value += weights[kernel - 1] * current;
                output[row * hidden + channel] = c[channel] * value;
                if kernel > 1 {
                    history.copy_within(1.., 0);
                    history[kernel - 2] = current;
                }
            }
            state.len += 1;
        }
        drop(store);
        projection.forward(&output)
    }

    /// ZAYA: `(embedding + bias) * scale` on every row (no-op for other models).
    fn input_affine(&self, x: &mut [f32]) {
        if let Some((scale, bias)) = &self.zaya_input {
            for row in x.chunks_exact_mut(scale.len()) {
                for ((v, s), b) in row.iter_mut().zip(scale).zip(bias) {
                    *v = (*v + b) * s;
                }
            }
        }
    }

    /// ZAYA's compressed convolutional attention for the rows of one batch (the rows of one sequence in order): queries, keys and values before the rotary embedding.
    /// The state of a sequence holds the last `(k0 - 1) + (k1 - 1)` projected query / key columns and the delayed value half of the token before; it restarts at position 0.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cca_forward(
        &self,
        z: &ZayaLayer,
        layer: usize,
        q_all: &[f32],
        k_all: &[f32],
        v_current: &[f32],
        input: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let zc = self.cfg.zaya.as_ref().ok_or("missing ZAYA configuration")?;
        let (heads, kv_heads, hd) = (self.cfg.layer_heads(layer), self.cfg.layer_kv_heads(layer), self.cfg.layer_head_dim(layer));
        let (qw, kw) = (heads * hd, kv_heads * hd);
        let channels = qw + kw;
        let history = (zc.k0 - 1) + (zc.k1 - 1);
        let groups = heads / kv_heads;
        let half = kw / 2;
        let rows = lengths.len();
        let delayed_all = z.v_delayed.forward(input)?;
        let (mut q_out, mut k_out, mut v_out) = (vec![0.0f32; rows * qw], vec![0.0f32; rows * kw], vec![0.0f32; rows * kw]);
        let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
        for (row, &length) in lengths.iter().enumerate() {
            let position = usize::try_from(length).ok().and_then(|n| n.checked_sub(1)).ok_or("invalid ZAYA sequence position")?;
            let first = tables[row * self.stride];
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(key, _)| *key) {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState { used: clock, layers: (0..self.cfg.layers).map(|_| None).collect() });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState { len: 0, conv: vec![0.0; channels * history], rec: vec![0.0; half] });
            if state.len != position {
                return Err(format!("ZAYA layer {layer} state holds {} tokens, got position {position}", state.len));
            }
            state.len += 1;
            let (q_in, k_in) = (&q_all[row * qw..(row + 1) * qw], &k_all[row * kw..(row + 1) * kw]);
            // padded window of every channel: the history followed by the current column
            let span = history + 1;
            let column = |c: usize, t: usize| -> f32 {
                if t < history {
                    state.conv[c * history + t]
                } else if c < qw {
                    q_in[c]
                } else {
                    k_in[c - qw]
                }
            };
            // depthwise convolution, one value per output position of the grouped convolution
            let mut mid = vec![0.0f32; channels * zc.k1];
            for c in 0..channels {
                for j in 0..zc.k1 {
                    let mut value = z.conv_dw_bias[c];
                    for a in 0..zc.k0 {
                        value += z.conv_dw[c * zc.k0 + a] * column(c, j + a);
                    }
                    mid[c * zc.k1 + j] = value;
                }
            }
            let mut conv = vec![0.0f32; channels];
            for (c, out) in conv.iter_mut().enumerate() {
                let group = c / hd;
                let mut value = z.conv_g_bias[c];
                for ci in 0..hd {
                    for j in 0..zc.k1 {
                        value += z.conv_g[(c * hd + ci) * zc.k1 + j] * mid[(group * hd + ci) * zc.k1 + j];
                    }
                }
                *out = value;
            }
            // the state keeps the last `history` columns
            if history > 0 {
                let mut next = vec![0.0f32; channels * history];
                for c in 0..channels {
                    for t in 0..history {
                        next[c * history + t] = column(c, t + span - history);
                    }
                }
                state.conv = next;
            }
            // residual paths
            let mut query_res = vec![0.0f32; qw];
            for h in 0..heads {
                let g = h / groups;
                for d in 0..hd {
                    query_res[h * hd + d] = (q_in[h * hd + d] + k_in[g * hd + d]) * 0.5;
                }
            }
            let q = &mut q_out[row * qw..(row + 1) * qw];
            for (o, (c, r)) in q.iter_mut().zip(conv[..qw].iter().zip(&query_res)) {
                *o = c + r;
            }
            let k = &mut k_out[row * kw..(row + 1) * kw];
            for g in 0..kv_heads {
                for d in 0..hd {
                    let mean = (0..groups).map(|j| query_res[(g * groups + j) * hd + d]).sum::<f32>() / groups as f32;
                    k[g * hd + d] = conv[qw + g * hd + d] + mean;
                }
            }
            // L2 normalisation to sqrt(head_dim), the learned scale of the keys
            let eps = f32::EPSILON;
            let target = (hd as f32).sqrt();
            for head in q.chunks_exact_mut(hd) {
                let norm = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
                head.iter_mut().for_each(|v| *v *= target / norm);
            }
            for (g, head) in k.chunks_exact_mut(hd).enumerate() {
                let norm = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
                head.iter_mut().for_each(|v| *v *= target / norm * z.temp[g]);
            }
            // values: the current half and the delayed half of the token before
            let v = &mut v_out[row * kw..(row + 1) * kw];
            v[..half].copy_from_slice(&v_current[row * half..(row + 1) * half]);
            v[half..].copy_from_slice(&state.rec);
            state.rec.copy_from_slice(&delayed_all[row * half..(row + 1) * half]);
        }
        Ok((q_out, k_out, v_out))
    }

    /// ZAYA's router and experts for a batch of rows. `previous` is the router state of the layer before (empty for the first layer); the new state replaces it.
    fn zaya_ffn(
        &self,
        layer_idx: usize,
        layer: &Layer,
        z: &ZayaLayer,
        input: &[f32],
        previous: &mut Vec<f32>,
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        let Ffn::Moe(moe) = &layer.ffn else { return Err(format!("ZAYA layer {layer_idx} has no experts")) };
        let zc = self.cfg.zaya.as_ref().ok_or("missing ZAYA configuration")?;
        let (hidden, experts, top_k) = (self.cfg.hidden, moe.experts.len(), self.cfg.moe.as_ref().map_or(1, |m| m.used));
        let rows = input.len() / hidden;
        let mut state = z.router_down.forward(input)?;
        if let (Some(scale), false) = (&z.router_scale, previous.is_empty()) {
            for (row, prev) in state.chunks_exact_mut(zc.router).zip(previous.chunks_exact(zc.router)) {
                for ((v, p), s) in row.iter_mut().zip(prev).zip(scale) {
                    *v += p * s;
                }
            }
        }
        *previous = state.clone();
        let mut h = state;
        rms(&mut h, &z.router_norm, self.cfg.eps);
        let mut h = z.fc1.forward(&h)?;
        h.iter_mut().for_each(|v| *v = gelu_erf(*v));
        let mut h = z.fc2.forward(&h)?;
        h.iter_mut().for_each(|v| *v = gelu_erf(*v));
        let logits = moe.router.forward(&h)?;
        let classes = experts + 1;
        let mut out = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let row = &logits[r * classes..(r + 1) * classes];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();
            let mut order: Vec<usize> = (0..classes).collect();
            order.sort_by(|&a, &b| (probs[b] + z.balancing[b]).total_cmp(&(probs[a] + z.balancing[a])).then(a.cmp(&b)));
            for &e in order.iter().take(top_k) {
                if e == experts {
                    continue;
                }
                let y = self.expert_forward(&moe.experts[e], &input[r * hidden..(r + 1) * hidden], workspace)?;
                for (o, v) in out[r * hidden..(r + 1) * hidden].iter_mut().zip(&y) {
                    *o += probs[e] * v;
                }
            }
        }
        Ok(out)
    }

    /// xLSTM's mLSTM layer for a batch of tokens (the rows of one sequence in order). The state of a sequence holds, per head, the matrix `C` (`dqk x dv`), the
    /// vector `n` (`dqk`) and the stabiliser `m`; it restarts at position 0.
    fn xlstm_forward(&self, m: &Xlstm, projection: &Linear, layer: usize, input: &[f32], tables: &[i64], lengths: &[i64]) -> Result<Vec<f32>, String> {
        let xc = self.cfg.xlstm.as_ref().ok_or("missing xLSTM configuration")?;
        let hidden = self.cfg.hidden;
        let (heads, dqk) = (m.heads, m.dqk);
        let dv = hidden / heads;
        let rows = lengths.len();
        let (q_all, k_all, v_all, o_all, i_all, f_all) = (m.q.forward(input)?, m.k.forward(input)?, m.v.forward(input)?, m.o.forward(input)?, m.i.forward(input)?, m.f.forward(input)?);
        let cap = |x: f32| xc.gate_cap * (x / xc.gate_cap).tanh();
        let per_head = dqk * dv + dqk + 1;
        let mut mixed = vec![0.0f32; rows * hidden];
        let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
        for (row, &length) in lengths.iter().enumerate() {
            let position = usize::try_from(length).ok().and_then(|n| n.checked_sub(1)).ok_or("invalid xLSTM sequence position")?;
            let first = tables[row * self.stride];
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(key, _)| *key) {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState { used: clock, layers: (0..self.cfg.layers).map(|_| None).collect() });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState { len: 0, conv: Vec::new(), rec: vec![0.0; heads * per_head] });
            if state.len != position {
                return Err(format!("xLSTM layer {layer} state holds {} tokens, got position {position}", state.len));
            }
            state.len += 1;
            let out = &mut mixed[row * hidden..(row + 1) * hidden];
            for h in 0..heads {
                let (i_pre, f_pre) = (cap(i_all[row * heads + h]), cap(f_all[row * heads + h]));
                let st = &mut state.rec[h * per_head..(h + 1) * per_head];
                let (c, rest) = st.split_at_mut(dqk * dv);
                let (n, mm) = rest.split_at_mut(dqk);
                let log_f = -(-f_pre).max(0.0) - (-(f_pre.abs())).exp().ln_1p();
                let m_new = (log_f + mm[0]).max(i_pre);
                let f_act = (log_f + mm[0] - m_new).exp();
                let i_act = (i_pre - m_new).exp();
                let q = &q_all[row * heads * dqk + h * dqk..row * heads * dqk + (h + 1) * dqk];
                let k = &k_all[row * heads * dqk + h * dqk..row * heads * dqk + (h + 1) * dqk];
                let v = &v_all[row * hidden + h * dv..row * hidden + (h + 1) * dv];
                let scale = (dqk as f32).powf(-0.5);
                let mut num = vec![0.0f32; dv];
                let mut qn = 0.0f32;
                for a in 0..dqk {
                    n[a] = f_act * n[a] + i_act * k[a];
                    qn += q[a] * scale * n[a];
                    for b in 0..dv {
                        c[a * dv + b] = f_act * c[a * dv + b] + i_act * k[a] * v[b];
                        num[b] += q[a] * scale * c[a * dv + b];
                    }
                }
                mm[0] = m_new;
                let denom = qn.abs().max((-m_new).exp()) + xc.eps;
                // per-head layer norm of the output, then the output gate
                let hv: Vec<f32> = num.iter().map(|x| x / denom).collect();
                let mean = hv.iter().sum::<f32>() / dv as f32;
                let var = hv.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / dv as f32;
                let inv = (var + self.cfg.eps).sqrt().recip();
                for b in 0..dv {
                    let gate = 1.0 / (1.0 + (-o_all[row * hidden + h * dv + b]).exp());
                    out[h * dv + b] = gate * (hv[b] - mean) * inv * m.norm[h * dv + b];
                }
            }
        }
        drop(store);
        projection.forward(&mixed)
    }

    /// RecurrentGemma's recurrent block for a batch of tokens (the rows of one sequence in order): `out(gelu(y(x)) * rglru(conv(x(x))))`. The state of a sequence
    /// holds the last `kernel - 1` convolution inputs and the recurrent state; it restarts at position 0 (the reset of the reference).
    fn rglru_forward(
        &self,
        m: &RgLru,
        projection: &Linear,
        layer: usize,
        input: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let rg = self.cfg.rglru.as_ref().ok_or("missing RG-LRU configuration")?;
        let (w, k, blocks) = (rg.width, rg.kernel, rg.blocks);
        let bw = w / blocks;
        let rows = lengths.len();
        let gate_y = m.y.forward(input)?;
        let xin = m.x.forward(input)?;
        let mut mixed = vec![0.0f32; rows * w];
        let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
        for (row, &length) in lengths.iter().enumerate() {
            let position = usize::try_from(length).ok().and_then(|n| n.checked_sub(1)).ok_or("invalid RG-LRU sequence position")?;
            let first = tables[row * self.stride];
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(key, _)| *key) {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState { used: clock, layers: (0..self.cfg.layers).map(|_| None).collect() });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState { len: 0, conv: vec![0.0; w * (k - 1)], rec: vec![0.0; w] });
            if state.len != position {
                return Err(format!("RG-LRU layer {layer} state holds {} tokens, got position {position}", state.len));
            }
            let reset = position == 0;
            let x = &xin[row * w..(row + 1) * w];
            // depthwise causal convolution
            let mut act = vec![0.0f32; w];
            for c in 0..w {
                let history = &mut state.conv[c * (k - 1)..(c + 1) * (k - 1)];
                let taps = &m.conv[c * k..(c + 1) * k];
                let mut value = m.conv_bias[c];
                for (tap, previous) in taps.iter().zip(history.iter()) {
                    value += tap * previous;
                }
                value += taps[k - 1] * x[c];
                act[c] = value;
                if k > 1 {
                    history.copy_within(1.., 0);
                    history[k - 2] = x[c];
                }
            }
            // gates: block-diagonal matrices, out[j] = sum_k act[k] * W[k][j] + bias[j]
            let out_row = &mut mixed[row * w..(row + 1) * w];
            for b in 0..blocks {
                let block = &act[b * bw..(b + 1) * bw];
                for j in 0..bw {
                    let (mut gi, mut gr) = (m.input_gate_bias[b * bw + j], m.recurrent_gate_bias[b * bw + j]);
                    for (kk, a) in block.iter().enumerate() {
                        gi += a * m.input_gate[(b * bw + kk) * bw + j];
                        gr += a * m.recurrent_gate[(b * bw + kk) * bw + j];
                    }
                    let c = b * bw + j;
                    let input_gate = 1.0 / (1.0 + (-gi).exp());
                    let recurrent_gate = 1.0 / (1.0 + (-gr).exp());
                    let softplus = if m.a[c] > 20.0 { m.a[c] } else { m.a[c].exp().ln_1p() };
                    let log_a = -8.0 * recurrent_gate * softplus;
                    let decay = log_a.exp();
                    let multiplier = if reset { 1.0 } else { (1.0 - (2.0 * log_a).exp()).sqrt() };
                    let h = if reset { 0.0 } else { decay * state.rec[c] } + act[c] * input_gate * multiplier;
                    state.rec[c] = h;
                    out_row[c] = h;
                }
            }
            state.len += 1;
        }
        drop(store);
        for (o, y) in mixed.iter_mut().zip(&gate_y) {
            *o *= activate(Activation::GeluTanh, *y);
        }
        projection.forward(&mixed)
    }

    /// Mamba-1 mixer for a batch of tokens (selective scan with a per-channel state).
    fn mamba1_forward(
        &self,
        m: &Mamba1,
        out_projection: &Linear,
        layer: usize,
        x: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let mc = cfg.mamba1.as_ref().ok_or("missing Mamba configuration")?;
        let rows = lengths.len();
        let (inner, n, rank, ksz) = (mc.inner, mc.state, mc.rank, mc.conv_kernel);
        let projected = m.input.forward(x)?;
        let mut out = vec![0.0f32; rows * inner];
        let mut store = self
            .states
            .lock()
            .map_err(|_| "recurrent state lock poisoned")?;
        for r in 0..rows {
            let position = lengths[r] as usize - 1;
            let first = tables[r * self.stride];
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store
                    .map
                    .iter()
                    .min_by_key(|(_, s)| s.used)
                    .map(|(k, _)| *k)
                {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState {
                used: clock,
                layers: (0..cfg.layers).map(|_| None).collect(),
            });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState {
                len: 0,
                conv: vec![0.0; inner * (ksz - 1)],
                rec: vec![0.0; inner * n],
            });
            if state.len != position {
                return Err(format!(
                    "recurrent state out of sync (holds {} tokens, got position {position})",
                    state.len
                ));
            }
            state.len += 1;
            let row = &projected[r * 2 * inner..(r + 1) * 2 * inner];
            let (xs, gate) = row.split_at(inner);
            let mut mixed = vec![0.0f32; inner];
            for (c, mixed) in mixed.iter_mut().enumerate() {
                let weights = &m.conv[c * ksz..(c + 1) * ksz];
                let history = &mut state.conv[c * (ksz - 1)..(c + 1) * (ksz - 1)];
                let mut acc = weights[ksz - 1] * xs[c] + m.conv_bias.as_ref().map_or(0.0, |b| b[c]);
                for (w, h) in weights.iter().zip(history.iter()) {
                    acc += w * h;
                }
                if ksz > 1 {
                    history.copy_within(1.., 0);
                    history[ksz - 2] = xs[c];
                }
                *mixed = acc / (1.0 + (-acc).exp());
            }
            let mut split = m.x_proj.forward(&mixed)?;
            if let Some(eps) = mc.bc_rms_eps {
                let (dt_part, rest) = split.split_at_mut(rank);
                let (b_part, c_part) = rest.split_at_mut(n);
                for (k, part) in [dt_part, b_part, c_part].into_iter().enumerate() {
                    let inv = (part.iter().map(|v| v * v).sum::<f32>() / part.len() as f32 + eps)
                        .sqrt()
                        .recip();
                    match &m.norms {
                        Some(weights) => part.iter_mut().zip(&weights[k]).for_each(|(v, w)| *v *= inv * w),
                        None => part.iter_mut().for_each(|v| *v *= inv),
                    }
                }
            }
            let dt_input = &split[..rank];
            let b = &split[rank..rank + n];
            let c = &split[rank + n..];
            let dt = m.dt_proj.forward(dt_input)?;
            let scan = &mut out[r * inner..(r + 1) * inner];
            scan.par_iter_mut()
                .zip(state.rec.par_chunks_mut(n))
                .enumerate()
                .for_each(|(channel, (y, s))| {
                    let raw = dt[channel];
                    let step = if raw > 20.0 { raw } else { raw.exp().ln_1p() };
                    let xc = mixed[channel];
                    let mut acc = 0.0f32;
                    for k in 0..n {
                        s[k] = s[k] * (step * m.decay[channel * n + k]).exp() + step * b[k] * xc;
                        acc += s[k] * c[k];
                    }
                    let z = gate[channel];
                    *y = (acc + m.skip[channel] * xc) * (z / (1.0 + (-z).exp()));
                });
        }
        drop(store);
        out_projection.forward(&out)
    }

    /// Mamba-2 mixer for a batch of tokens, one token at a time per sequence (selective state
    /// update); see `delta_forward` for how sequences are identified.
    fn mamba_forward(
        &self,
        m: &Mamba,
        out_projection: &Linear,
        layer: usize,
        x: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let mc = cfg.mamba.as_ref().ok_or("missing Mamba configuration")?;
        let rows = lengths.len();
        let (inner, state_size, heads, groups, ksz) =
            (mc.inner, mc.state, mc.heads, mc.groups, mc.conv_kernel);
        let conv_dim = inner + 2 * groups * state_size;
        let head_dim = inner / heads;
        let per_group = heads / groups;
        let projected = m.input.forward(x)?;
        let width = inner + conv_dim + heads;
        let mut out = vec![0.0f32; rows * inner];
        let mut store = self
            .states
            .lock()
            .map_err(|_| "recurrent state lock poisoned")?;
        for r in 0..rows {
            let position = lengths[r] as usize - 1;
            let first = tables[r * self.stride];
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store
                    .map
                    .iter()
                    .min_by_key(|(_, s)| s.used)
                    .map(|(k, _)| *k)
                {
                    store.map.remove(&oldest);
                }
            }
            let seq = store.map.entry(first).or_insert_with(|| SeqState {
                used: clock,
                layers: (0..cfg.layers).map(|_| None).collect(),
            });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(|| LayerState {
                len: 0,
                conv: vec![0.0; conv_dim * (ksz - 1)],
                rec: vec![0.0; heads * head_dim * state_size],
            });
            if state.len != position {
                return Err(format!(
                    "recurrent state out of sync (holds {} tokens, got position {position})",
                    state.len
                ));
            }
            state.len += 1;
            let row = &projected[r * width..(r + 1) * width];
            let (gate, rest) = row.split_at(inner);
            let (xbc, dt_raw) = rest.split_at(conv_dim);
            let mut mixed = vec![0.0f32; conv_dim];
            for (c, mixed) in mixed.iter_mut().enumerate() {
                let weights = &m.conv[c * ksz..(c + 1) * ksz];
                let history = &mut state.conv[c * (ksz - 1)..(c + 1) * (ksz - 1)];
                let mut acc =
                    weights[ksz - 1] * xbc[c] + m.conv_bias.as_ref().map_or(0.0, |b| b[c]);
                for (w, h) in weights.iter().zip(history.iter()) {
                    acc += w * h;
                }
                if ksz > 1 {
                    history.copy_within(1.., 0);
                    history[ksz - 2] = xbc[c];
                }
                *mixed = acc / (1.0 + (-acc).exp());
            }
            let (xs, bc) = mixed.split_at(inner);
            let (b_all, c_all) = bc.split_at(groups * state_size);
            let step_min = mc.step_min;
            let scan = &mut out[r * inner..(r + 1) * inner];
            scan.par_chunks_mut(head_dim)
                .zip(state.rec.par_chunks_mut(head_dim * state_size))
                .enumerate()
                .for_each(|(h, (y, s))| {
                    let raw = dt_raw[h] + m.dt_bias[h];
                    let dt = (if raw > 20.0 { raw } else { raw.exp().ln_1p() }).max(step_min).min(mc.step_max);
                    let da = (dt * m.decay[h]).exp();
                    let g = h / per_group.max(1);
                    let b = &b_all[g * state_size..(g + 1) * state_size];
                    let c = &c_all[g * state_size..(g + 1) * state_size];
                    for (p, y) in y.iter_mut().enumerate() {
                        let xp = xs[h * head_dim + p];
                        let cell = &mut s[p * state_size..(p + 1) * state_size];
                        let mut acc = 0.0f32;
                        for n in 0..state_size {
                            cell[n] = cell[n] * da + dt * xp * b[n];
                            acc += cell[n] * c[n];
                        }
                        *y = acc + m.skip[h] * xp;
                    }
                });
            // gate and RMS norm over `norm_groups` groups of the inner width (order and presence per `mc.norm`)
            hybrid::gate_and_norm(mc, &m.norm, mc.norm_eps.unwrap_or(cfg.eps), scan, gate);
        }
        drop(store);
        out_projection.forward(&out)
    }

    /// Smallest batch for which weights that stay in host memory are streamed to the device (below it the CPU
    /// kernels are faster than the PCIe transfer). `FLLM_NO_HOST_STREAM=1` turns the feature off.
    fn host_stream_min_tokens() -> usize {
        static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN.get_or_init(|| {
            if std::env::var_os("FLLM_NO_HOST_STREAM").is_some() {
                return usize::MAX;
            }
            std::env::var("FLLM_HOST_STREAM_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32)
        })
    }

    /// The raw weight of a host-resident projection when the stream can multiply with it directly.
    fn streamable<'a>(
        stream: &dyn crate::backend::Stream,
        l: &'a Linear,
    ) -> Option<StreamableWeight<'a>> {
        if l.scale != 1.0 {
            return None;
        }
        let (kind, bytes) = l.packed_weights()?;
        let quant = crate::backend::QuantType::from_gguf_type_id(kind);
        stream.supports_host_linear(quant).then_some((quant, bytes, l.bias.as_deref()))
    }

    /// The gated activation of the device path (SwiGLU, GeGLU, gpt-oss SwiGLU, per-layer Step-3.7 clamps); the others stay on the host.
    fn device_glu_mode(&self, layer: usize) -> Option<GluMode> {
        // routed experts: SiTU, or the clamped SwiGLU (uniform or per-layer)
        if let Some((beta, linear_beta)) = self.cfg.situ {
            return Some(GluMode::Clamped(crate::backend::ClampedGlu::Situ(beta, linear_beta)));
        }
        if let Some(limit) = self.cfg.moe.as_ref().and_then(|m| m.routed_clamp(layer)) {
            return Some(GluMode::Clamped(crate::backend::ClampedGlu::Clamp(limit)));
        }
        self.plain_glu_mode()
    }

    /// The gated activation of the dense feed-forward layers and of the shared expert: like the routed experts' unless only they are clamped.
    fn dense_glu_mode(&self, layer: usize) -> Option<GluMode> {
        if let Some((beta, linear_beta)) = self.cfg.situ {
            return Some(GluMode::Clamped(crate::backend::ClampedGlu::Situ(beta, linear_beta)));
        }
        if let Some(limit) = self.cfg.moe.as_ref().and_then(|m| m.shared_clamp(layer)) {
            return Some(GluMode::Clamped(crate::backend::ClampedGlu::Clamp(limit)));
        }
        self.plain_glu_mode()
    }

    fn plain_glu_mode(&self) -> Option<GluMode> {
        if let Some((alpha, limit)) = self.cfg.moe.as_ref().and_then(|m| m.swiglu_oai) {
            return Some(GluMode::SwigluOai(alpha, limit));
        }
        match self.cfg.activation {
            Activation::Silu => Some(GluMode::Swiglu),
            Activation::GeluTanh => Some(GluMode::Geglu),
            other => Some(GluMode::Act(act_code(other))),
        }
    }

    /// Weights whose GEMM can leave half precision for the gated activation that follows: 4-bit Marlin, or NVFP4 on the CUTLASS path (the
    /// backend checks the batch and declines when it cannot).
    fn half_out_weight(w: &crate::backend::DeviceWeight) -> bool {
        w.quant_type.q4z_group().is_some() || w.quant_type.to_gguf_type_id() == 40
    }

    fn device_glu(
        stream: &mut dyn crate::backend::Stream,
        mode: GluMode,
        out: &mut crate::backend::DeviceBuffer,
        gate: &crate::backend::DeviceBuffer,
        up: &crate::backend::DeviceBuffer,
    ) -> Result<(), String> {
        match mode {
            GluMode::Swiglu => stream.swiglu(out, gate, up),
            GluMode::Geglu => stream.geglu(out, gate, up),
            GluMode::SwigluOai(alpha, limit) => stream.swiglu_oai(out, gate, up, alpha, limit),
            GluMode::Clamped(kind) => stream.glu_clamped(out, gate, up, kind),
            GluMode::Act(code) => stream.activation_glu(out, gate, up, code),
            GluMode::Plain(code) => stream.activation(out, up, code),
        }
        .map_err(|e| e.to_string())
    }

    /// `out = down(act(gate(x)) * up(x))` or `out = down(act(up(x)))` for `rows` rows of `x`: with device-resident
    /// weights, or with every weight streamed over PCIe (`host_linear`).
    fn gated_run(
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        mode: GluMode,
        src: &ExpertSrc<'_>,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<crate::backend::DeviceBuffer, String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let (gr, ur, dr, has_gate) = match src {
            ExpertSrc::Device(e) => (
                e.gate.as_ref().map_or(e.up.rows, |g| g.rows),
                e.up.rows,
                e.down.rows,
                e.gate.is_some(),
            ),
            ExpertSrc::Host { gate, up, down } => (gate.map_or(up.2, |g| g.2), up.2, down.2, gate.is_some()),
        };
        let mut up_buf = scratch.acquire(rows * ur * 4).map_err(err)?;
        let mut act_buf = scratch.acquire(rows * gr * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * dr * 4).map_err(err)?;
        let gate_buf = if has_gate {
            Some(scratch.acquire(rows * gr * 4).map_err(err)?)
        } else {
            None
        };
        match (src, gate_buf) {
            (ExpertSrc::Device(e), Some(mut gate_b)) => {
                let gate_w = e.gate.as_ref().ok_or("missing device gate weight")?;
                stream.quantized_linear(&mut gate_b, x, gate_w, gate_w.bias.as_ref()).map_err(err)?;
                stream.quantized_linear(&mut up_buf, x, &e.up, e.up.bias.as_ref()).map_err(err)?;
                Self::device_glu(stream, mode, &mut act_buf, &gate_b, &up_buf)?;
                scratch.recycle(gate_b);
            }
            (ExpertSrc::Host { gate: Some((gq, gb, g_rows, g_cols, gbias)), up: (uq, ub, u_rows, u_cols, ubias), .. }, Some(mut gate_b)) => {
                stream.host_linear(&mut gate_b, x, gb, *gq, *g_rows, *g_cols, *gbias).map_err(err)?;
                stream.host_linear(&mut up_buf, x, ub, *uq, *u_rows, *u_cols, *ubias).map_err(err)?;
                Self::device_glu(stream, mode, &mut act_buf, &gate_b, &up_buf)?;
                scratch.recycle(gate_b);
            }
            (ExpertSrc::Device(e), None) => {
                stream.quantized_linear(&mut up_buf, x, &e.up, e.up.bias.as_ref()).map_err(err)?;
                let code = match mode {
                    GluMode::Plain(c) | GluMode::Act(c) => c,
                    GluMode::Geglu => 1,
                    GluMode::Swiglu | GluMode::SwigluOai(..) | GluMode::Clamped(_) => 0,
                };
                stream.activation(&mut act_buf, &up_buf, code).map_err(err)?;
            }
            (ExpertSrc::Host { gate: None, up: (uq, ub, u_rows, u_cols, ubias), .. }, None) => {
                stream.host_linear(&mut up_buf, x, ub, *uq, *u_rows, *u_cols, *ubias).map_err(err)?;
                let code = match mode {
                    GluMode::Plain(c) | GluMode::Act(c) => c,
                    GluMode::Geglu => 1,
                    GluMode::Swiglu | GluMode::SwigluOai(..) | GluMode::Clamped(_) => 0,
                };
                stream.activation(&mut act_buf, &up_buf, code).map_err(err)?;
            }
            (_, Some(gate_b)) => {
                scratch.recycle(gate_b);
                return Err("expert gate buffer state mismatch".into());
            }
            (_, None) => return Err("expert gate weight missing".into()),
        }
        match src {
            ExpertSrc::Device(e) => {
                stream.quantized_linear(&mut out, &act_buf, &e.down, e.down.bias.as_ref()).map_err(err)?;
            }
            ExpertSrc::Host { down: (dq, db, d_rows, d_cols, dbias), .. } => {
                stream.host_linear(&mut out, &act_buf, db, *dq, *d_rows, *d_cols, *dbias).map_err(err)?;
            }
        }
        scratch.recycle(up_buf);
        scratch.recycle(act_buf);
        Ok(out)
    }

    /// The three raw weights of a gated FFN / expert when all of them can be streamed.
    fn gated_weights<'a>(
        stream: &dyn crate::backend::Stream,
        gate: &'a Linear,
        up: &'a Linear,
        down: &'a Linear,
    ) -> Option<(HostWeight<'a>, HostWeight<'a>, HostWeight<'a>)> {
        let g = Self::streamable(stream, gate)?;
        let u = Self::streamable(stream, up)?;
        let d = Self::streamable(stream, down)?;
        Some((
            (g.0, g.1, gate.rows, gate.cols, g.2),
            (u.0, u.1, up.rows, up.cols, u.2),
            (d.0, d.1, down.rows, down.cols, d.2),
        ))
    }

    /// The source of one expert: its device copy, else its host weights when the stream can take them.
    fn expert_src<'a>(
        stream: &dyn crate::backend::Stream,
        e: &'a Expert,
        dev: Option<&'a DeviceExpert>,
    ) -> Option<ExpertSrc<'a>> {
        if let Some(d) = dev {
            return Some(ExpertSrc::Device(d));
        }
        let u = Self::streamable(stream, &e.up)?;
        let d = Self::streamable(stream, &e.down)?;
        let up = (u.0, u.1, e.up.rows, e.up.cols, u.2);
        let down = (d.0, d.1, e.down.rows, e.down.cols, d.2);
        let gate = match e.gate.as_ref() {
            Some(g_lin) => {
                let g = Self::streamable(stream, g_lin)?;
                Some((g.0, g.1, g_lin.rows, g_lin.cols, g.2))
            }
            None => None,
        };
        Some(ExpertSrc::Host { gate, up, down })
    }

    /// Whether the routing of this layer is what the device kernels implement. Without `device` (the grouped operations): softmax over all
    /// experts, the best `used`, optionally renormalised, no bias, groups or shared expert. With it: softmax or sigmoid scores, selection
    /// bias, group-limited selection, shared expert, scores applied to the expert input (see `Backend::moe_device_available`).
    fn device_routing_ok(&self, moe: &Moe, device: bool) -> bool {
        let Some(cfg) = self.cfg.moe.as_ref() else {
            return false;
        };
        // the ranks of a tensor-parallel group hold shards (or a subset) of the experts: their routing runs on the host, where the
        // routes to experts of other ranks are dropped
        if self.par.as_ref().is_some_and(|p| p.tp_size() > 1) {
            return false;
        }
        if device {
            return (moe.latent.is_none() || cfg.zero_experts == 0)
                // zero experts (LongCat-Flash) fold into the combination's shared slot: a router with both, or with scaled inputs, keeps the other paths
                && (cfg.zero_experts == 0 || (moe.shared.is_none() && !cfg.input_scaled && cfg.experts > cfg.zero_experts))
                && moe.tid2eid.is_none()
                && moe.post_expert_norm.is_none()
                && moe.shared_norm.is_none()
                && matches!(cfg.gating, Gating::Softmax | Gating::Sigmoid)
                && cfg.weight_norm_p.is_none()
                && (1..=32).contains(&cfg.used)
                && cfg.experts >= cfg.used
                && cfg.experts <= 1024
                && (cfg.groups <= 1 || (cfg.groups <= 64 && cfg.experts.is_multiple_of(cfg.groups)));
        }
        matches!(cfg.gating, Gating::Softmax)
            && !cfg.input_scaled
            && cfg.groups <= 1
            && cfg.weight_norm_p.is_none()
            && moe.bias.is_none()
            && moe.shared.is_none()
            && self.cfg.arch != "lfm2moe"
            && (1..=16).contains(&cfg.used)
            && cfg.experts >= cfg.used
    }

    /// Whether this layer can keep only a slot pool of its experts on the device (docs/moe-streaming.md):
    /// the router runs on the host for the split anyway (the missing experts run there too), the experts
    /// are uniform gated FFNs without device-side extras (no latent space, no per-expert norm, no zero
    /// experts, no input scaling), and the fast tables exist or the grouped kernels do, so the resident
    /// part can run grouped. Everything else keeps the whole-layer behaviour of the planner.
    ///
    /// A format whose first upload needs a repack step on the device (a Marlin shadow) can never be
    /// promoted by copying bytes, so the layer stays unslotted there: the whole-layer path serves it.
    /// The refusal is checked with the backend's host conversion over the first expert, once at load.
    fn moe_slots_ok(&self, moe: &Moe, layer_idx: usize) -> bool {
        let Some(cfg) = self.cfg.moe.as_ref() else { return false };
        if self.par.as_ref().is_some_and(|p| p.tp_size() > 1) || moe.latent.is_some() || moe.tid2eid.is_some() || moe.post_expert_norm.is_some() || moe.shared_norm.is_some() {
            return false;
        }
        if cfg.zero_experts > 0 || cfg.input_scaled || cfg.weight_norm_p.is_some() {
            return false;
        }
        if self.device_glu_mode(layer_idx).is_none() {
            return false;
        }
        let first = moe.experts.first();
        let Some(first) = first else { return false };
        // Refused formats (the host conversion needs a repack kernel, or its device type is not a
        // grouped one) leave the layer unslotted. Checked against the backend when one is set;
        // the planner's own slot gate already requires the slot operations, so a backend without
        // a conversion (the default identity) never refuses here.
        if let Some(backend) = self.backend.as_ref() {
            let refused = moe.experts.iter().take(1).any(|e| {
                [e.gate.as_ref().unwrap_or(&e.up), &e.up, &e.down].iter().any(|l| match l.packed_weights() {
                    Some((_, bytes)) => {
                        let file_kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                        let key = (file_kind, l.rows, l.cols);
                        let mut cache = self.gpu_stage.eligible.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(&ok) = cache.get(&key) {
                            return !ok;
                        }
                        let ok = backend
                            .expert_device_part("slot-check", bytes, file_kind, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale)
                            .is_ok();
                        cache.insert(key, ok);
                        !ok
                    }
                    None => false,
                })
            });
            if refused {
                crate::backend::log_once(
                    "hot-expert-format-refused",
                    "the hot-expert cache is off for this model: an expert format needs a repack step on the device and cannot be promoted by copying bytes (the whole-layer path serves it)",
                );
                return false;
            }
        }
        let plain = first.gate.is_none();
        let (ff, hid) = (first.up.rows, first.up.cols);
        if ff == 0 || hid == 0 || !ff.is_multiple_of(16) || !hid.is_multiple_of(16) {
            return false;
        }
        moe.experts.iter().all(|e| {
            e.gate.is_some() == !plain
                && e.gate.as_ref().is_none_or(|g| g.rows == ff && g.cols == hid)
                && e.up.rows == ff
                && e.up.cols == hid
                && e.down.rows == hid
                && e.down.cols == ff
        })
    }

    /// A whole mixture-of-experts layer for one to four tokens without leaving the device: router, top-k, the selected
    /// experts' projections through pointer tables, and the weighted sum. `None` when the layer does not qualify.
    fn moe_fast(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        self.moe_fast_ext(stream, scratch, layer_idx, dm, x, rows, None)
    }

    /// `moe_fast` with router scores computed by the caller (`external_logits`, `rows x experts`; ZAYA's router MLP).
    #[allow(clippy::too_many_arguments)]
    fn moe_fast_ext(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
        external_logits: Option<&crate::backend::DeviceBuffer>,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        // A slotted layer is never served by the whole-layer path here: its tables hold nulls for the
        // missing experts and the split forward (`moe_slots_forward`) owns the host part.
        if dm.slots.is_some() {
            return Ok(None);
        }
        let (Some(fast), Some(cfg), Some(mode)) = (dm.fast.as_ref(), self.cfg.moe.as_ref(), self.device_glu_mode(layer_idx)) else {
            return Ok(None);
        };
        if let Some(device) = fast.device.as_ref() {
            return self.moe_device(stream, scratch, layer_idx, dm, fast, device, x, rows, external_logits);
        }
        if rows == 0 || rows > 4 || cfg.zero_experts > 0 {
            return Ok(None);
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        let (experts, k, hidden, ff) = (cfg.experts, cfg.used, self.cfg.hidden, fast.ff);
        let slots = rows * k;
        let saved_act = stream.act_dtype();
        let x_f32 = if saved_act.is_narrow() {
            let mut w = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.widen_activations(&mut w, x).map_err(err)?;
            stream.set_act_dtype(crate::backend::act_dtype::ActDtype::F32);
            Some(w)
        } else {
            None
        };
        let x_in = x_f32.as_ref().unwrap_or(x);
        let res = (|| -> Result<crate::backend::DeviceBuffer, String> {
            let mut logits = scratch.acquire(rows * experts * 4).map_err(err)?;
            stream.quantized_linear(&mut logits, x_in, &fast.router, fast.router.bias.as_ref()).map_err(err)?;
            let mut ids = scratch.acquire(slots * 4).map_err(err)?;
            let mut weights = scratch.acquire(slots * 4).map_err(err)?;
            stream
                .moe_topk(&logits, &mut ids, &mut weights, rows, experts, k, cfg.normalize, cfg.weight_scale)
                .map_err(err)?;
            let mut up = scratch.acquire(slots * ff * 4).map_err(err)?;
            let mut act = scratch.acquire(slots * ff * 4).map_err(err)?;
            let mut y = scratch.acquire(slots * hidden * 4).map_err(err)?;
            let mut out = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream
                .moe_linear(&mut up, x_in, &fast.up, fast.up_bias.as_ref(), &ids, fast.kinds[1], ff, hidden, slots, k)
                .map_err(err)?;
            if let Some(gate_tbl) = fast.gate.as_ref() {
                let mut gate = scratch.acquire(slots * ff * 4).map_err(err)?;
                stream
                    .moe_linear(&mut gate, x_in, gate_tbl, fast.gate_bias.as_ref(), &ids, fast.kinds[0], ff, hidden, slots, k)
                    .map_err(err)?;
                Self::device_glu(stream, mode, &mut act, &gate, &up)?;
                scratch.recycle(gate);
            } else {
                stream.activation(&mut act, &up, act_code(self.cfg.activation)).map_err(err)?;
            }
            stream
                .moe_linear(&mut y, &act, &fast.down, fast.down_bias.as_ref(), &ids, fast.kinds[2], hidden, ff, slots, 1)
                .map_err(err)?;
            stream.moe_combine(&mut out, &y, &weights, rows, k, hidden).map_err(err)?;
            for b in [logits, ids, weights, up, act, y] {
                scratch.recycle(b);
            }
            Ok(out)
        })();
        if saved_act.is_narrow() {
            stream.set_act_dtype(saved_act);
        }
        if let Some(w) = x_f32 {
            scratch.recycle(w);
        }
        let out = res?;
        if saved_act.is_narrow() {
            let mut out_n = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.narrow_activations(&mut out_n, &out).map_err(err)?;
            scratch.recycle(out);
            return Ok(Some(out_n));
        }
        Ok(Some(out))
    }

    /// A mixture-of-experts layer on the device: routing on the host from `host_in` (the normed input), the experts of
    /// the batch run one after the other (resident ones directly, the others streamed over PCIe) and accumulate into
    /// one device buffer. `None` (nothing done) when an expert that is needed has neither.
    #[allow(clippy::too_many_arguments)]
    fn moe_on_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dev: Option<&DeviceMoe>,
        x: &crate::backend::DeviceBuffer,
        host_in: &[f32],
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        // A slotted layer is served by the split forward (`moe_slots_forward`), never by the whole-layer
        // streaming here: the device experts of a slotted layer are only the resident subset, and this
        // path would stream the missing ones beside them and double-count the resident ones. Declining
        // here makes the caller fall through to the host reference, which computes the whole layer once.
        if dev.is_some_and(|d| d.slots.is_some()) {
            return Ok(None);
        }
        let Some(mode) = self.device_glu_mode(layer_idx) else {
            return Ok(None);
        };
        let Some(cfg) = self.cfg.moe.as_ref() else {
            return Ok(None);
        };
        let plain_act = act_code(self.cfg.activation);
        let hidden = self.cfg.hidden;
        let mut routed = self.moe_route(moe, host_in)?;
        // expert parallelism: this rank computes the experts it holds; the rest of the group adds its share in `device_tp_reduce`
        self.par_filter_routes(&mut routed);
        let mut plan = Vec::new();
        for (n, (expert, assigned)) in moe.experts.iter().zip(&routed).enumerate() {
            if assigned.is_empty() {
                continue;
            }
            let resident = dev.and_then(|d| d.experts.get(n)).and_then(|e| e.as_ref());
            let Some(src) = Self::expert_src(stream, expert, resident) else {
                return Ok(None);
            };
            plan.push((src, assigned, expert.gate.is_some()));
        }
        let shared = match &moe.shared {
            Some((e, gate_vec)) => {
                let Some(src) = Self::expert_src(stream, e, dev.and_then(|d| d.shared.as_ref())) else {
                    return Ok(None);
                };
                Some((src, gate_vec, e.gate.is_some()))
            }
            None => None,
        };
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut acc = scratch.acquire(rows * hidden * 4).map_err(err)?;
        if stream.zero_buffer(&mut acc).is_err() {
            // a backend without the accumulate kernels: the host computes the layer
            scratch.recycle(acc);
            return Ok(None);
        }
        for (src, assigned, has_gate) in plan {
            let idx: Vec<i32> = assigned.iter().map(|&(t, _)| t as i32).collect();
            let weights: Vec<f32> = assigned.iter().map(|&(_, wt)| wt).collect();
            let n = idx.len();
            // every token goes to this expert, in order (always so for a single token): no gather needed
            let direct = n == rows && !cfg.input_scaled && idx.iter().enumerate().all(|(i, &t)| t as usize == i);
            let mut gathered = None;
            if !direct {
                let mut xe = scratch.acquire(n * hidden * 4).map_err(err)?;
                stream
                    .gather_rows(&mut xe, x, &idx, cfg.input_scaled.then_some(weights.as_slice()), hidden)
                    .map_err(err)?;
                gathered = Some(xe);
            }
            let expert_mode = if has_gate { mode } else { GluMode::Plain(plain_act) };
            let result = Self::gated_run(stream, scratch, expert_mode, &src, gathered.as_ref().unwrap_or(x), n)?;
            stream
                .scatter_add_rows(&mut acc, &result, &idx, (!cfg.input_scaled).then_some(weights.as_slice()), hidden)
                .map_err(err)?;
            if let Some(xe) = gathered {
                scratch.recycle(xe);
            }
            scratch.recycle(result);
        }
        // zero experts (LongCat-Flash): the routes beyond the stored experts return the input, weighted; one pass for all of them
        if cfg.zero_experts > 0 {
            let mut total = vec![0.0f32; rows];
            for assigned in routed.iter().skip(moe.experts.len()) {
                for &(t, wt) in assigned {
                    total[t] += wt;
                }
            }
            let idx: Vec<i32> = (0..rows as i32).filter(|&t| total[t as usize] != 0.0).collect();
            if !idx.is_empty() {
                let weights: Vec<f32> = idx.iter().map(|&t| total[t as usize]).collect();
                let mut xe = scratch.acquire(idx.len() * hidden * 4).map_err(err)?;
                stream.gather_rows(&mut xe, x, &idx, None, hidden).map_err(err)?;
                stream.scatter_add_rows(&mut acc, &xe, &idx, Some(&weights), hidden).map_err(err)?;
                scratch.recycle(xe);
            }
        }
        if let Some((src, gate_vec, has_gate)) = shared {
            let sh_mode = if has_gate { self.dense_glu_mode(layer_idx).unwrap_or(mode) } else { GluMode::Plain(plain_act) };
            let result = Self::gated_run(stream, scratch, sh_mode, &src, x, rows)?;
            let idx: Vec<i32> = (0..rows as i32).collect();
            let scales: Option<Vec<f32>> = gate_vec.as_ref().map(|g| {
                (0..rows)
                    .map(|t| {
                        let xt = &host_in[t * hidden..(t + 1) * hidden];
                        let dot: f32 = g.iter().zip(xt).map(|(a, b)| a * b).sum();
                        1.0 / (1.0 + (-dot).exp())
                    })
                    .collect()
            });
            stream
                .scatter_add_rows(&mut acc, &result, &idx, scales.as_deref(), hidden)
                .map_err(err)?;
            scratch.recycle(result);
        }
        if self.par.as_ref().is_some_and(|p| p.tp_size() > 1) {
            self.device_tp_reduce(stream, &mut acc, rows * hidden)?;
        }
        Ok(Some(acc))
    }

    /// One product per (row, expert) pair of a mixture of attention heads: `out[pair] = W[ids[pair]] x[pair / x_div]`.
    #[allow(clippy::too_many_arguments)]
    fn moa_pairs_linear(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        table: &ExpertTable,
        x: &crate::backend::DeviceBuffer,
        ids: &crate::backend::DeviceBuffer,
        out: &mut crate::backend::DeviceBuffer,
        rows: usize,
        pairs: usize,
        experts: usize,
        out_width: usize,
        in_width: usize,
        x_div: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let (tbl, kind, dp4a, grouped) = (&table.0, table.1, table.2, table.3);
        if dp4a && (rows <= 4 || stream.moe_decode_any_rows() || !grouped) {
            return stream.moe_linear(out, x, tbl, None, ids, kind, out_width, in_width, pairs, x_div).map_err(err);
        }
        if !grouped {
            return Err("the attention experts' format has neither decode nor grouped device kernels here".into());
        }
        let block = crate::backend::moe::moe_block_for(pairs, experts);
        let (sorted, blocks, post) = crate::backend::moe::moe_sort_bytes(pairs, experts, block);
        let mut sort = crate::backend::MoeSort {
            sorted: scratch.acquire(sorted).map_err(err)?,
            block_expert: scratch.acquire(blocks).map_err(err)?,
            post: scratch.acquire(post).map_err(err)?,
            pairs,
            block,
            max_blocks: blocks / 4,
        };
        stream.moe_align(ids, &mut sort, 0, experts).map_err(err)?;
        stream
            .moe_grouped_linear(crate::backend::MoeGrouped {
                out,
                x,
                table: tbl,
                table_up: None,
                bias: None,
                bias_up: None,
                w_scales: None,
                input_weights: None,
                sort: &sort,
                quant_type: kind,
                rows: out_width,
                cols: in_width,
                x_div,
                glu: None,
            })
            .map_err(err)?;
        scratch.recycle(sort.sorted);
        scratch.recycle(sort.block_expert);
        scratch.recycle(sort.post);
        Ok(())
    }

    /// JetMoE: route every row, project it through its experts' query matrices and lay the results out as the attention heads `g * top_k + j`.
    /// Returns the expert ids and gate weights for the output projection.
    fn moa_query_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        mo: &DeviceMoa,
        x: &crate::backend::DeviceBuffer,
        q_buf: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(crate::backend::DeviceBuffer, crate::backend::DeviceBuffer), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let (hidden, kv_heads) = (self.cfg.hidden, self.cfg.kv_heads);
        let pairs = rows * mo.top_k;
        let mut logits = scratch.acquire(rows * mo.experts * 4).map_err(err)?;
        stream.quantized_linear(&mut logits, x, &mo.router, mo.router.bias.as_ref()).map_err(err)?;
        let mut ids = scratch.acquire(pairs * 4).map_err(err)?;
        let mut weights = scratch.acquire(pairs * 4).map_err(err)?;
        stream.moe_route_ex(&logits, None, &mut ids, &mut weights, rows, mo.experts, mo.top_k, &mo.route).map_err(err)?;
        let mut slots = scratch.acquire(pairs * mo.attn_hidden * 4).map_err(err)?;
        self.moa_pairs_linear(stream, scratch, &mo.q_table, x, &ids, &mut slots, rows, pairs, mo.experts, mo.attn_hidden, hidden, mo.top_k)?;
        stream.moa_permute(q_buf, &slots, rows, kv_heads, mo.top_k, mo.attn_hidden / kv_heads, false).map_err(err)?;
        scratch.recycle(logits);
        scratch.recycle(slots);
        Ok((ids, weights))
    }

    /// JetMoE: split the attention output per expert, apply the experts' output projections, mix them with the gates and add the bias.
    #[allow(clippy::too_many_arguments)]
    fn moa_out_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        mo: &DeviceMoa,
        attn: &crate::backend::DeviceBuffer,
        ids: &crate::backend::DeviceBuffer,
        weights: &crate::backend::DeviceBuffer,
        out: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let (hidden, kv_heads) = (self.cfg.hidden, self.cfg.kv_heads);
        let pairs = rows * mo.top_k;
        let mut parts = scratch.acquire(pairs * mo.attn_hidden * 4).map_err(err)?;
        stream.moa_permute(&mut parts, attn, rows, kv_heads, mo.top_k, mo.attn_hidden / kv_heads, true).map_err(err)?;
        let mut y = scratch.acquire(pairs * hidden * 4).map_err(err)?;
        self.moa_pairs_linear(stream, scratch, &mo.out_table, &parts, ids, &mut y, rows, pairs, mo.experts, hidden, mo.attn_hidden, 1)?;
        stream.moe_combine(out, &y, weights, rows, mo.top_k, hidden).map_err(err)?;
        stream.channel_affine(out, &mo.ones, &mo.bias, rows, hidden).map_err(err)?;
        scratch.recycle(parts);
        scratch.recycle(y);
        Ok(())
    }

    /// K2 Horizon MoVA value experts on the device: routes tokens and evaluates `sum_k w_k * silu(W_k x)` directly into `v_buf`.
    #[allow(clippy::too_many_arguments)]
    fn value_moe_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        vm_dev: &DeviceValueMoe,
        vm: &ValueMoe,
        x: &crate::backend::DeviceBuffer,
        v_buf: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        let (count, used, hidden, width) = (vm_dev.experts.len(), vm_dev.used, self.cfg.hidden, vm_dev.width);
        let slots = rows * used;
        let mut logits = scratch.acquire(rows * count * 4).map_err(err)?;
        stream
            .quantized_linear(&mut logits, x, &vm_dev.router, vm_dev.router.bias.as_ref())
            .map_err(err)?;

        if let Some((ref table, kind, dp4a, grouped)) = vm_dev.table {
            let decode = rows <= 4 && dp4a;
            if decode || grouped {
                let mut ids = scratch.acquire(slots * 4).map_err(err)?;
                let mut weights = scratch.acquire(slots * 4).map_err(err)?;
                if stream
                    .moe_route_ex(&logits, vm_dev.bias.as_ref(), &mut ids, &mut weights, rows, count, used, &vm_dev.route)
                    .is_ok()
                {
                    let mut vals = scratch.acquire(slots * width * 4).map_err(err)?;
                    let mut act = scratch.acquire(slots * width * 4).map_err(err)?;
                    if decode {
                        stream
                            .moe_linear(&mut vals, x, table, None, &ids, kind, width, hidden, slots, used)
                            .map_err(err)?;
                    } else {
                        let block = crate::backend::moe::moe_block_for(slots, count);
                        let (sorted, blocks, post) = crate::backend::moe::moe_sort_bytes(slots, count, block);
                        let mut sort = crate::backend::MoeSort {
                            sorted: scratch.acquire(sorted).map_err(err)?,
                            block_expert: scratch.acquire(blocks).map_err(err)?,
                            post: scratch.acquire(post).map_err(err)?,
                            pairs: slots,
                            block,
                            max_blocks: blocks / 4,
                        };
                        stream.moe_align(&ids, &mut sort, 0, count).map_err(err)?;
                        stream
                            .moe_grouped_linear(crate::backend::MoeGrouped {
                                out: &mut vals,
                                x,
                                table,
                                table_up: None,
                                bias: None,
                                bias_up: None,
                                w_scales: None,
                                input_weights: None,
                                sort: &sort,
                                quant_type: kind,
                                rows: width,
                                cols: hidden,
                                x_div: used,
                                glu: None,
                            })
                            .map_err(err)?;
                        scratch.recycle(sort.sorted);
                        scratch.recycle(sort.block_expert);
                        scratch.recycle(sort.post);
                    }
                    stream.activation(&mut act, &vals, 0).map_err(err)?;
                    stream.moe_combine(v_buf, &act, &weights, rows, used, width).map_err(err)?;
                    for b in [logits, ids, weights, vals, act] {
                        scratch.recycle(b);
                    }
                    return Ok(());
                }
                scratch.recycle(ids);
                scratch.recycle(weights);
            }
        }

        // Per-expert GPU path when pointer tables / moe_route_ex are unavailable on the backend: download only the tiny router logits.
        let mut host_logits = vec![0.0f32; rows * count];
        stream.download(cast_f32_to_u8_mut(&mut host_logits), &logits).map_err(err)?;
        scratch.recycle(logits);

        if stream.zero_buffer(v_buf).is_ok() {
            let mut by_expert: Vec<Vec<(i32, f32)>> = vec![Vec::new(); count];
            for t in 0..rows {
                let row = &host_logits[t * count..(t + 1) * count];
                let scores: Vec<f32> = if !vm_dev.route.sigmoid {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    exps.iter().map(|e| e / sum).collect()
                } else {
                    row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()
                };
                let mut order: Vec<usize> = (0..count).collect();
                let sel = |e: usize| scores[e] + vm.bias.as_ref().map_or(0.0, |b| b[e]);
                order.sort_by(|&a, &b| sel(b).total_cmp(&sel(a)).then(a.cmp(&b)));
                order.truncate(used);
                let mut wts: Vec<f32> = order.iter().map(|&e| scores[e]).collect();
                if vm_dev.route.normalize {
                    let sum: f32 = wts.iter().sum::<f32>().max(6.103_515_6e-5);
                    wts.iter_mut().for_each(|w| *w /= sum);
                }
                for (&e, w) in order.iter().zip(wts) {
                    by_expert[e].push((t as i32, w * vm_dev.route.scale));
                }
            }
            for (e, assigned) in by_expert.iter().enumerate() {
                if assigned.is_empty() {
                    continue;
                }
                let n = assigned.len();
                let idx: Vec<i32> = assigned.iter().map(|&(t, _)| t).collect();
                let wts: Vec<f32> = assigned.iter().map(|&(_, w)| w).collect();
                let direct = n == rows && idx.iter().enumerate().all(|(i, &t)| t as usize == i);
                let mut gathered = None;
                if !direct {
                    let mut xe = scratch.acquire(n * hidden * 4).map_err(err)?;
                    stream.gather_rows(&mut xe, x, &idx, None, hidden).map_err(err)?;
                    gathered = Some(xe);
                }
                let mut val = scratch.acquire(n * width * 4).map_err(err)?;
                let mut act = scratch.acquire(n * width * 4).map_err(err)?;
                let ew = &vm_dev.experts[e];
                stream
                    .quantized_linear(&mut val, gathered.as_ref().unwrap_or(x), ew, ew.bias.as_ref())
                    .map_err(err)?;
                stream.activation(&mut act, &val, 0).map_err(err)?;
                stream.scatter_add_rows(v_buf, &act, &idx, Some(&wts), width).map_err(err)?;
                if let Some(xe) = gathered {
                    scratch.recycle(xe);
                }
                scratch.recycle(val);
                scratch.recycle(act);
            }
            return Ok(());
        }

        let mut host_normed = vec![0.0f32; rows * hidden];
        stream.download(cast_f32_to_u8_mut(&mut host_normed), x).map_err(err)?;
        let values = self.value_moe_forward(vm, &host_normed)?;
        stream.upload(v_buf, cast_f32_to_u8(&values)).map_err(err)?;
        Ok(())
    }

    fn expert_forward(
        &self,
        e: &Expert,
        input: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        self.expert_forward_clamped(e, input, workspace, self.cfg.moe.as_ref().and_then(|m| m.swiglu_clamp))
    }

    /// `expert_forward`; `clamp_limit` specifies the optional SwiGLU clamp bound for this layer/expert.
    fn expert_forward_clamped(
        &self,
        e: &Expert,
        input: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
        clamp_limit: Option<f32>,
    ) -> Result<Vec<f32>, String> {
        let Some(gate) = &e.gate else {
            let mut hidden = e.up.forward(input)?;
            let activation = self.cfg.activation;
            hidden
                .par_iter_mut()
                .for_each(|v| *v = activate(activation, *v));
            return e.down.forward(&hidden);
        };
        let projected = Linear::forward_group_with_workspace(&[gate, &e.up], input, workspace)?;
        let [g, u] = projected else {
            return Err("invalid expert projection group".into());
        };
        self.gate_activation_clamped(g, u, true, clamp_limit);
        e.down.forward(g)
    }

    fn gate_activation_clamped(&self, g: &mut [f32], u: &[f32], parallel: bool, clamp_limit: Option<f32>) {
        let activation = self.cfg.activation;
        if let Some((beta, linear_beta)) = self.cfg.situ {
            let apply = |g: &mut f32, u: &f32| {
                let gate = *g;
                let up = if linear_beta > 0.0 { linear_beta * (u / linear_beta).tanh() } else { *u };
                *g = beta * (gate / beta).tanh() / (1.0 + (-gate).exp()) * up;
            };
            if parallel {
                g.par_iter_mut().zip(u.par_iter()).for_each(|(g, u)| apply(g, u));
            } else {
                g.iter_mut().zip(u).for_each(|(g, u)| apply(g, u));
            }
        } else if let Some(limit) = clamp_limit {
            let apply = |g: &mut f32, u: &f32| {
                let gate = g.min(limit);
                *g = gate / (1.0 + (-gate).exp()) * u.clamp(-limit, limit);
            };
            if parallel {
                g.par_iter_mut().zip(u.par_iter()).for_each(|(g, u)| apply(g, u));
            } else {
                g.iter_mut().zip(u).for_each(|(g, u)| apply(g, u));
            }
        } else if let Some((alpha, limit)) = self.cfg.moe.as_ref().and_then(|m| m.swiglu_oai) {
            let apply = |g: &mut f32, u: &f32| {
                let gate = g.min(limit);
                let up = u.clamp(-limit, limit);
                *g = (up + 1.0) * gate / (1.0 + (-alpha * gate).exp());
            };
            if parallel {
                g.par_iter_mut()
                    .zip(u.par_iter())
                    .for_each(|(g, u)| apply(g, u));
            } else {
                g.iter_mut().zip(u).for_each(|(g, u)| apply(g, u));
            }
        } else if activation == Activation::Silu {
            if parallel {
                crate::cpu_elementwise::swiglu(g, u);
            } else {
                crate::cpu_elementwise::swiglu_serial(g, u);
            }
        } else if parallel {
            g.par_iter_mut()
                .zip(u.par_iter())
                .for_each(|(g, u)| *g = activate(activation, *g) * u);
        } else {
            g.iter_mut()
                .zip(u)
                .for_each(|(g, u)| *g = activate(activation, *g) * u);
        }
    }

    /// Decode (one token) through the fused expert passes; `false` (with `out` untouched) when
    /// an active expert does not qualify and the caller has to run the experts one by one.
    /// Experts are accumulated in ascending expert order like the per-expert loop does.
    fn fused_experts(
        &self,
        layer_idx: usize,
        moe: &Moe,
        routed: &[Vec<(usize, f32)>],
        input: &[f32],
        out: &mut [f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> bool {
        let mut members = Vec::with_capacity(self.cfg.moe.as_ref().map_or(8, |m| m.used));
        let mut weights = Vec::with_capacity(members.capacity());
        for (expert, assigned) in moe.experts.iter().zip(routed) {
            let Some(&(_, weight)) = assigned.first() else {
                continue;
            };
            let Some(gate) = &expert.gate else {
                return false;
            };
            members.push((gate, &expert.up, &expert.down));
            weights.push(weight);
        }
        if members.is_empty() {
            return true;
        }
        let routed_clamp = self.cfg.moe.as_ref().and_then(|m| m.routed_clamp(layer_idx));
        let activate = |g: &mut [f32], u: &[f32]| self.gate_activation_clamped(g, u, false, routed_clamp);
        let Some(results) = Linear::forward_experts(&members, input, &activate, workspace) else {
            return false;
        };
        if results.iter().any(|r| r.len() != out.len()) {
            return false;
        }
        for (r, &w) in results.iter().zip(&weights) {
            for (d, r) in out.iter_mut().zip(r) {
                *d += w * r;
            }
        }
        true
    }

    /// The shortcut experts of a LongCat-Flash layer for the normed input `x` on the device: the device routing (`moe_fast`) where the backend has it,
    /// else routing on the host with the experts on the device (`moe_on_device`, as for every other mixture-of-experts layer), else the host reference.
    #[allow(clippy::too_many_arguments)]
    fn shortcut_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        layer_idx: usize,
        moe: &Moe,
        dev: Option<&DeviceMoe>,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<crate::backend::DeviceBuffer, String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let mut host_in = Vec::new();
        if let Some(dm) = dev {
            if let Some(buf) = self.moe_fast(stream, scratch, layer_idx, dm, x, rows)? {
                return Ok(buf);
            }
            host_in = vec![0.0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut host_in), x).map_err(err)?;
            if let Some(buf) = self.moe_on_device(stream, scratch, layer_idx, moe, Some(dm), x, &host_in, rows)? {
                return Ok(buf);
            }
        }
        if host_in.is_empty() {
            host_in = vec![0.0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut host_in), x).map_err(err)?;
        }
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        let out = self.shortcut_forward(moe, &host_in, &mut workspace)?;
        let mut buf = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.upload(&mut buf, cast_f32_to_u8(&out)).map_err(err)?;
        Ok(buf)
    }

    /// LongCat-Flash shortcut experts: the routed experts as usual, a zero expert (index beyond the stored experts) returns its input.
    fn shortcut_forward(&self, moe: &Moe, input: &[f32], workspace: &mut compute::ProjectionGroupWorkspace) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden;
        let routed = self.moe_route(moe, input)?;
        let mut out = vec![0.0f32; input.len()];
        for (e, assigned) in routed.iter().enumerate().filter(|(_, a)| !a.is_empty()) {
            match moe.experts.get(e) {
                Some(expert) => {
                    let mut rows = Vec::with_capacity(assigned.len() * hidden);
                    for &(t, _) in assigned {
                        rows.extend_from_slice(&input[t * hidden..(t + 1) * hidden]);
                    }
                    let result = self.expert_forward(expert, &rows, workspace)?;
                    for (n, &(t, w)) in assigned.iter().enumerate() {
                        out[t * hidden..(t + 1) * hidden].iter_mut().zip(&result[n * hidden..(n + 1) * hidden]).for_each(|(o, r)| *o += w * r);
                    }
                }
                None => {
                    for &(t, w) in assigned {
                        out[t * hidden..(t + 1) * hidden].iter_mut().zip(&input[t * hidden..(t + 1) * hidden]).for_each(|(o, x)| *o += w * x);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Which tokens go to which expert, with their weights: `routed[expert] = [(token, weight)]`.
    fn moe_route(&self, moe: &Moe, input: &[f32]) -> Result<Vec<Vec<(usize, f32)>>, String> {
        let cfg = self
            .cfg
            .moe
            .as_ref()
            .ok_or("MoE layer without MoE configuration")?;
        let hidden = self.cfg.hidden;
        let tokens = input.len() / hidden;
        let mut logits = moe.router.forward(input)?;
        let hashed_ids: Vec<i64> = if moe.tid2eid.is_some() { self.row_ids.lock().map_err(|_| "row id lock poisoned")?.clone() } else { Vec::new() };
        if moe.tid2eid.is_some() && hashed_ids.len() != tokens {
            return Err(format!("hash routing needs the token ids of {tokens} rows, got {}", hashed_ids.len()));
        }
        if let Some(cap) = cfg.router_softcap {
            logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh());
        }
        let experts = cfg.experts;
        // (token, weight) per expert
        let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts];
        let mut order: Vec<usize> = Vec::with_capacity(experts);
        for t in 0..tokens {
            let row = &logits[t * experts..(t + 1) * experts];
            if let Gating::SparseMixer { jitter_eps } = cfg.gating {
                let mut selected = vec![false; experts];
                let mut chosen = Vec::with_capacity(cfg.used);
                for _ in 0..cfg.used {
                    let mut max_val = f32::NEG_INFINITY;
                    let mut max_ind = None;
                    for (i, &score) in row.iter().enumerate() {
                        if !selected[i] && score > max_val {
                            max_val = score;
                            max_ind = Some(i);
                        }
                    }
                    let Some(best_i) = max_ind else { break };
                    selected[best_i] = true;
                    let mut max_masked = f32::NEG_INFINITY;
                    let mut masked = vec![f32::NEG_INFINITY; experts];
                    for i in 0..experts {
                        if !selected[i] || i == best_i {
                            let score = if selected[i] && i != best_i {
                                f32::NEG_INFINITY
                            } else {
                                row[i]
                            };
                            let factor = score.abs().max(max_val);
                            if factor > 0.0 && ((max_val - score) / factor) > 2.0 * jitter_eps {
                                // thresholded out
                            } else {
                                masked[i] = score;
                                if score > max_masked {
                                    max_masked = score;
                                }
                            }
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for &m in &masked {
                        if m != f32::NEG_INFINITY {
                            sum_exp += (m - max_masked).exp();
                        }
                    }
                    let weight = if sum_exp > 0.0 {
                        (masked[best_i] - max_masked).exp() / sum_exp
                    } else {
                        1.0
                    };
                    chosen.push((best_i, weight));
                }
                for (i, w) in chosen {
                    routed[i].push((t, w * cfg.weight_scale));
                }
                continue;
            }
            let scores: Vec<f32> = match cfg.gating {
                Gating::Softmax => {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    exps.iter().map(|x| x / sum).collect()
                }
                Gating::Sigmoid => row.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect(),
                Gating::SqrtSoftplus => row.iter().map(|&x| (if x > 20.0 { x } else { x.exp().ln_1p() }).sqrt()).collect(),
                Gating::SparseMixer { .. } => unreachable!(),
            };
            order.clear();
            order.extend(0..experts);
            let mut selection = match &moe.bias {
                Some(bias) => scores.iter().zip(bias).map(|(s, b)| s + b).collect(),
                None => scores.clone(),
            };
            if cfg.groups > 1 {
                let per = experts / cfg.groups;
                let mut ranked: Vec<(usize, f32)> = (0..cfg.groups)
                    .map(|g| {
                        let mut group = selection[g * per..(g + 1) * per].to_vec();
                        group.sort_by(|a, b| b.total_cmp(a));
                        let value = if moe.bias.is_some() || cfg.group_top2 {
                            group.iter().take(2).sum()
                        } else {
                            group[0]
                        };
                        (g, value)
                    })
                    .collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                for &(g, _) in &ranked[cfg.groups_used.min(cfg.groups)..] {
                    selection[g * per..(g + 1) * per].fill(f32::NEG_INFINITY);
                }
            }
            // The comparator is a strict total order (ties go to the lower index), so selecting
            // the best `used` and sorting only those gives the order a full sort would.
            let rank = |&a: &usize, &b: &usize| selection[b].total_cmp(&selection[a]).then(a.cmp(&b));
            if cfg.used < order.len() {
                order.select_nth_unstable_by(cfg.used - 1, rank);
                order[..cfg.used].sort_by(rank);
            } else {
                order.sort_by(rank);
            }
            let hashed: Option<Vec<usize>> = moe.tid2eid.as_ref().map(|table| {
                let id = (hashed_ids[t].max(0) as usize).min(table.len() / cfg.used - 1);
                table[id * cfg.used..(id + 1) * cfg.used].iter().map(|&e| e as usize).collect()
            });
            let chosen = hashed.as_deref().unwrap_or(&order[..cfg.used]);
            let total: f32 = if let Some(p) = cfg.weight_norm_p {
                chosen
                    .iter()
                    .map(|&i| scores[i].powf(p))
                    .sum::<f32>()
                    .powf(1.0 / p)
            } else {
                chosen.iter().map(|&i| scores[i]).sum()
            };
            // LFM2-MoE's sigmoid router includes epsilon in the selected-weight denominator.
            let total = if self.cfg.arch == "lfm2moe" {
                total + 1e-6
            } else {
                total
            };
            for &i in chosen {
                let w = if cfg.normalize || cfg.weight_norm_p.is_some() {
                    scores[i] / total
                } else {
                    scores[i]
                };
                routed[i].push((t, w * cfg.weight_scale));
            }
        }
        if let Some(cache) = &moe.cache {
            let active: Vec<usize> = routed.iter().enumerate().filter(|(_, r)| !r.is_empty()).map(|(e, _)| e).collect();
            cache.on_route(&active, tokens);
        }
        if std::env::var_os("FLLM_DEBUG_SUMS").is_some() {
            let picks: Vec<(usize, f32)> = routed.iter().enumerate().flat_map(|(e, v)| v.iter().filter(|(t, _)| *t == 0).map(move |&(_, w)| (e, w))).collect();
            eprintln!("[sum] route token0 {:?} logits-sum {:.6}", picks, logits.iter().map(|&v| f64::from(v)).sum::<f64>());
        }
        Ok(routed)
    }

    /// The expert FFNs of a prompt batch through the joined all-expert queues
    /// (`Linear::forward_experts_prompt`): one result matrix per expert in `active`, or `None`
    /// when the layer does not qualify. The caller combines them in ascending expert order.
    fn moe_prompt_experts(
        &self,
        layer_idx: usize,
        moe: &Moe,
        routed: &[Vec<(usize, f32)>],
        active: &[usize],
        input: &[f32],
    ) -> Option<Vec<Vec<f32>>> {
        let cfg = self.cfg.moe.as_ref()?;
        let hidden = self.cfg.hidden;
        let gathered = active
            .iter()
            .map(|&e| {
                let assigned = &routed[e];
                let mut rows = vec![0.0f32; assigned.len() * hidden];
                let fill = |(row, &(t, w)): (&mut [f32], &(usize, f32))| {
                    let source = &input[t * hidden..(t + 1) * hidden];
                    if cfg.input_scaled {
                        for (d, x) in row.iter_mut().zip(source) {
                            *d = x * w;
                        }
                    } else {
                        row.copy_from_slice(source);
                    }
                };
                if assigned.len() >= 16 {
                    rows.par_chunks_mut(hidden).zip(assigned.par_iter()).for_each(fill);
                } else {
                    rows.chunks_mut(hidden).zip(assigned.iter()).for_each(fill);
                }
                rows
            })
            .collect::<Vec<_>>();
        let mut members = Vec::with_capacity(active.len());
        for (&e, rows) in active.iter().zip(&gathered) {
            let expert = &moe.experts[e];
            members.push((expert.gate.as_ref()?, &expert.up, &expert.down, rows.as_slice()));
        }
        let routed_clamp = cfg.routed_clamp(layer_idx);
        let activate = |g: &mut [f32], u: &[f32]| self.gate_activation_clamped(g, u, false, routed_clamp);
        Linear::forward_experts_prompt(&members, &activate)
    }

    fn moe_forward(
        &self,
        layer_idx: usize,
        moe: &Moe,
        input: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        let cfg = self
            .cfg
            .moe
            .as_ref()
            .ok_or("MoE layer without MoE configuration")?;
        let routed_clamp = cfg.routed_clamp(layer_idx);
        let shared_clamp = cfg.shared_clamp(layer_idx);
        let hidden = self.cfg.hidden;
        let tokens = input.len() / hidden;
        // A pass that must give every token the bits of single-token decoding (the verification of draft tokens) runs the experts of
        // one token at a time: the fused decode kernels and the batched expert kernels add the terms in different orders.
        if tokens > 1 && crate::cpu_kernels::batch_invariant() {
            let mut out = Vec::with_capacity(input.len());
            for row in input.chunks_exact(hidden) {
                out.extend(self.moe_forward(layer_idx, moe, row, workspace)?);
            }
            return Ok(out);
        }
        let router_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::ROUTER);
        let mut routed = self.moe_route(moe, input)?;
        self.par_filter_routes(&mut routed);
        // Routing trace for offline replay (`FLLM_TRACE_ROUTING`): the chosen experts of this
        // pass, in layer order. The slotted path reports through the policy instead.
        {
            let chosen: Vec<usize> = routed.iter().enumerate().filter(|(_, a)| !a.is_empty()).map(|(e, _)| e).collect();
            if let Some(shared) = self.gpu_experts() {
                let _ = shared;
            }
            crate::gpu_expert_cache::trace_routing_for_test(layer_idx, &chosen);
        }
        drop(router_span);
        let experts_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::EXPERTS);
        let latent_in;
        let (expert_input, width): (&[f32], usize) = match &moe.latent {
            Some((down, _)) => {
                latent_in = down.forward(input)?;
                let w = latent_in.len() / tokens.max(1);
                (&latent_in[..], w)
            }
            None => (input, hidden),
        };
        let mut out = vec![0.0f32; tokens * width];
        let fused = tokens == 1
            && moe.latent.is_none()
            && moe.post_expert_norm.is_none()
            && !cfg.input_scaled
            && self.fused_experts(layer_idx, moe, &routed, expert_input, &mut out, workspace);
        // A prompt batch keeps every expert's rows and combines them per token afterwards, in
        // ascending expert order like the sequential accumulation, but spread over the pool.
        // Also for a handful of tokens (the verification pass of speculative decoding): the experts the tokens share are then read
        // once for all of them, in two joined work queues, instead of expert by expert.
        // A pass that has to equal single-token decoding (the verification pass of speculative decoding) must not
        // take the cross-expert queues: they read an expert's panels once for several tokens, which adds the terms in
        // another order.
        let batched = !fused && tokens >= moe_batch_min_rows() && !crate::cpu_kernels::batch_invariant();
        let mut results: Vec<Vec<f32>> = Vec::new();
        let mut pending: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); if batched { tokens } else { 0 }];
        // All experts at once when the batch qualifies; `done` then replaces the per-expert loop.
        let done = batched && moe.latent.is_none() && {
            let active: Vec<usize> = (0..routed.len()).filter(|&e| !routed[e].is_empty()).collect();
            match self.moe_prompt_experts(layer_idx, moe, &routed, &active, expert_input) {
                Some(all) => {
                    for (slot, (&expert, mut result)) in active.iter().zip(all).enumerate() {
                        if let Some(norms) = &moe.post_expert_norm {
                            rms(&mut result, &norms[expert * width..(expert + 1) * width], self.cfg.eps);
                        }
                        for (i, &(t, w)) in routed[expert].iter().enumerate() {
                            pending[t].push((slot, i, if cfg.input_scaled { 1.0 } else { w }));
                        }
                        results.push(result);
                    }
                    true
                }
                None => false,
            }
        };
        for (expert_idx, (expert, assigned)) in moe.experts.iter().zip(&routed).enumerate() {
            if fused || done || assigned.is_empty() {
                continue;
            }
            let mut gathered = vec![0.0f32; assigned.len() * width];
            let fill = |(row, &(t, w)): (&mut [f32], &(usize, f32))| {
                let source = &expert_input[t * width..(t + 1) * width];
                if cfg.input_scaled {
                    for (d, x) in row.iter_mut().zip(source) {
                        *d = x * w;
                    }
                } else {
                    row.copy_from_slice(source);
                }
            };
            if assigned.len() >= 16 {
                gathered
                    .par_chunks_mut(width)
                    .zip(assigned.par_iter())
                    .for_each(fill);
            } else {
                gathered.chunks_mut(width).zip(assigned.iter()).for_each(fill);
            }
            let mut result = self.expert_forward_clamped(expert, &gathered, workspace, routed_clamp)?;
            if let Some(norms) = &moe.post_expert_norm {
                rms(&mut result, &norms[expert_idx * width..(expert_idx + 1) * width], self.cfg.eps);
            }
            if batched {
                for (i, &(t, w)) in assigned.iter().enumerate() {
                    pending[t].push((results.len(), i, if cfg.input_scaled { 1.0 } else { w }));
                }
                results.push(result);
                continue;
            }
            for (i, &(t, w)) in assigned.iter().enumerate() {
                let w = if cfg.input_scaled { 1.0 } else { w };
                let dst = &mut out[t * width..(t + 1) * width];
                for (d, r) in dst.iter_mut().zip(&result[i * width..(i + 1) * width]) {
                    *d += w * r;
                }
            }
        }
        if batched {
            out.par_chunks_mut(width)
                .zip(pending.par_iter())
                .for_each(|(dst, parts)| {
                    for &(e, i, w) in parts {
                        for (d, r) in dst.iter_mut().zip(&results[e][i * width..(i + 1) * width]) {
                            *d += w * r;
                        }
                    }
                });
        }
        if let Some((_, up)) = &moe.latent {
            if let Some(norm) = &moe.latent_norm {
                rms(&mut out, norm, self.cfg.eps);
            }
            out = up.forward(&out)?;
        }
        drop(experts_span);
        let _shared_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::SHARED);
        if let Some((shared, gate)) = &moe.shared {
            let mut result = self.expert_forward_clamped(shared, input, workspace, shared_clamp)?;
            if let Some(norm) = &moe.shared_norm {
                rms(&mut result, norm, self.cfg.eps);
            }
            for t in 0..tokens {
                let x = &input[t * hidden..(t + 1) * hidden];
                let scale = gate.as_ref().map_or(1.0, |g| {
                    let dot: f32 = g.iter().zip(x).map(|(a, b)| a * b).sum();
                    1.0 / (1.0 + (-dot).exp())
                });
                for (d, r) in out[t * hidden..(t + 1) * hidden]
                    .iter_mut()
                    .zip(&result[t * hidden..(t + 1) * hidden])
                {
                    *d += scale * r;
                }
            }
        }
        Ok(out)
    }

    /// MoVA values for a batch of tokens: route to `used` of the value experts, `sum_k w_k * silu(W_k x)`.
    fn value_moe_forward(&self, vm: &ValueMoe, input: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let moe = cfg.moe.as_ref();
        let hidden = cfg.hidden;
        let rows = input.len() / hidden;
        let width = cfg.kv_heads * cfg.value_dim;
        let logits = vm.router.forward(input)?;
        let count = vm.experts.len();
        let softmax = moe.is_some_and(|m| matches!(m.gating, crate::config::Gating::Softmax));
        let normalize = moe.is_none_or(|m| m.normalize);
        let scale = moe.map_or(1.0, |m| m.weight_scale);
        let mut out = vec![0.0f32; rows * width];
        for t in 0..rows {
            let row = &logits[t * count..(t + 1) * count];
            let scores: Vec<f32> = if softmax {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                exps.iter().map(|e| e / sum).collect()
            } else {
                row.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect()
            };
            let mut order: Vec<usize> = (0..count).collect();
            let selection = |e: usize| scores[e] + vm.bias.as_ref().map_or(0.0, |b| b[e]);
            order.sort_by(|&a, &b| selection(b).total_cmp(&selection(a)).then(a.cmp(&b)));
            order.truncate(vm.used);
            let mut weights: Vec<f32> = order.iter().map(|&e| scores[e]).collect();
            if normalize {
                let sum: f32 = weights.iter().sum::<f32>().max(6.103_515_6e-5);
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            let x = &input[t * hidden..(t + 1) * hidden];
            let dst = &mut out[t * width..(t + 1) * width];
            for (&e, w) in order.iter().zip(&weights) {
                let value = vm.experts[e].forward(x)?;
                for (d, v) in dst.iter_mut().zip(&value) {
                    *d += w * scale * (v / (1.0 + (-v).exp()));
                }
            }
        }
        Ok(out)
    }

    /// The feed-forward of a layer on this rank's share of the weights (`ffn_forward` in `parallel/decoder_shard.rs` adds the sum
    /// over the tensor-parallel group).
    fn ffn_forward_local(
        &self,
        layer_idx: usize,
        layer: &Layer,
        input: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        match &layer.ffn {
            Ffn::Gated { gate, up, down } => {
                let projected =
                    Linear::forward_group_with_workspace(&[gate, up], input, workspace)?;
                let [g, u] = projected else {
                    return Err("invalid FFN projection group".into());
                };
                if let Some(factor) = layer.gemma.as_ref().map(|g| g.sparsity()).filter(|f| *f != 0.0) {
                    let width = g.len() / (input.len() / self.cfg.hidden).max(1);
                    gemma::gaussian_top_k(g, width, factor);
                }
                let clamp_limit = self.cfg.moe.as_ref().and_then(|m| m.shared_clamp(layer_idx));
                if self.cfg.situ.is_some() || clamp_limit.is_some() {
                    // the dense layers of a model with a clamped SwiGLU clamp like its shared expert (GLM-5-Next, Step-3.7)
                    self.gate_activation_clamped(g, u, true, clamp_limit);
                } else if self.cfg.activation == Activation::Silu {
                    crate::cpu_elementwise::swiglu(g, u);
                } else {
                    let activation = self.cfg.activation;
                    g.par_iter_mut()
                        .zip(u.par_iter())
                        .for_each(|(g, u)| *g = activate(activation, *g) * u);
                }
                if let Some(weight) = &layer.ffn_sub_norm {
                    rms(g, weight, self.cfg.eps);
                }
                let mut shared = down.forward(g)?;
                if let (Some(d), Some(dc)) = (&layer.doge, &self.cfg.doge) {
                    if dc.experts > 0 {
                        let routed = d.experts(input, self.cfg.hidden, dc.top_k, dc.norm_topk, self.cfg.activation);
                        shared.iter_mut().zip(&routed).for_each(|(a, b)| *a += b);
                    }
                }
                Ok(shared)
            }
            Ffn::None => Err("layer without a feed-forward".into()),
            Ffn::Moe(moe) => {
                let mut out = self.moe_forward(layer_idx, moe, input, workspace)?;
                if let Some(bias) = &layer.ffn_bias {
                    for row in out.chunks_exact_mut(bias.len()) {
                        row.iter_mut().zip(bias).for_each(|(o, b)| *o += b);
                    }
                }
                Ok(out)
            }
            Ffn::Plain { up, down } => {
                let mut hidden = up.forward(input)?;
                let activation = self.cfg.activation;
                if let Some([alpha_p, alpha_n, beta, eps]) = layer.xielu {
                    hidden.par_iter_mut().for_each(|x| {
                        *x = if *x > 0.0 {
                            alpha_p * *x * *x + beta * *x
                        } else {
                            ((*x).min(eps).exp_m1() - *x) * alpha_n + beta * *x
                        };
                    });
                } else {
                    hidden
                        .par_iter_mut()
                        .for_each(|x| *x = activate(activation, *x));
                }
                down.forward(&hidden)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        logit_rows: &[usize],
        embeddings: bool,
    ) -> Result<Vec<f32>, String> {
        self.forward_with_embeddings(
            ids,
            lengths,
            tables,
            key,
            value,
            logit_rows,
            embeddings,
            &[],
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_embeddings(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        logit_rows: &[usize],
        embeddings: bool,
        overrides: &[(usize, Vec<f32>)],
    ) -> Result<Vec<f32>, String> {
        self.forward_with_hidden(
            ids, lengths, tables, key, value, logit_rows, embeddings, overrides, None,
        )
    }

    /// Ask the next forward pass for greedy ids instead of logits (see `GREEDY_IDS_REQUEST`).
    pub(crate) fn request_greedy_ids() {
        *GREEDY_IDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        GREEDY_IDS_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Ask the next forward pass for the greedy id and its plain-softmax probability per requested
    /// row instead of the logits (see `ARGMAX_PROB_REQUEST`).
    pub(crate) fn request_argmax_probs() {
        ARGMAX_PROBS.set(None);
        ARGMAX_PROB_REQUEST.set(true);
    }

    /// The result of the last argmax-probability forward pass, if the backend produced it; clears
    /// the request in any case.
    pub(crate) fn take_argmax_probs() -> Option<Vec<(i32, f32)>> {
        ARGMAX_PROB_REQUEST.set(false);
        ARGMAX_PROBS.take()
    }

    /// Whole-block operations on the accelerator's KV pools (`kv_blocks`): `None` when the model runs on the host.
    pub(crate) fn device_kv_copy(&self, src: usize, dst: usize) -> Option<Result<(), String>> {
        if self.par.is_some() {
            // the other stages hold the KV of their layers: a block operation on this rank alone would be wrong
            return None;
        }
        if self.kv_resident_on() {
            // the host copy is authoritative: copy there and drop both map entries
            let mut guard = match self.kv_resident.lock() {
                Ok(g) => g,
                Err(_) => return Some(Err("kv-resident state lock poisoned".into())),
            };
            let state = guard.as_mut()?;
            let result = (|| -> Result<(), String> {
                let pieces = crate::kv_blocks::host_pieces(&self.cfg, self.kv_formats().0, self.kv_formats().1, self.pool_blocks * self.block_size, self.block_size, src)?;
                let dst_pieces = crate::kv_blocks::host_pieces(&self.cfg, self.kv_formats().0, self.kv_formats().1, self.pool_blocks * self.block_size, self.block_size, dst)?;
                    crate::kv_blocks::host_copy(&mut state.host_key, &mut state.host_value, &pieces, &dst_pieces)
            })();
            // A written block invalidates every layer's entry for it: each
            // layer holds its own copy of the block's content.
            for mp in state.maps.iter_mut() {
                mp.invalidate(src);
                mp.invalidate(dst);
            }
            return Some(result);
        }
        let kv = self.backend_kv.as_ref()?;
        let mut stream = self.backend_stream.as_ref()?.lock().ok()?;
        Some(crate::kv_blocks::device_copy(&mut **stream, kv, src, dst))
    }
    pub(crate) fn device_kv_export(&self, block: usize) -> Option<Result<Vec<u8>, String>> {
        self.device_kv_export_inner(block)
    }
    #[cfg(test)]
    pub(crate) fn device_kv_export_pub(&self, block: usize) -> Option<Result<Vec<u8>, String>> {
        self.device_kv_export_inner(block)
    }
    fn device_kv_export_inner(&self, block: usize) -> Option<Result<Vec<u8>, String>> {
        if self.par.is_some() {
            // the other stages hold the KV of their layers: a block operation on this rank alone would be wrong
            return None;
        }
        if self.kv_resident_on() {
            let guard = match self.kv_resident.lock() {
                Ok(g) => g,
                Err(_) => return Some(Err("kv-resident state lock poisoned".into())),
            };
            let state = guard.as_ref()?;
            let result = crate::kv_blocks::host_pieces(&self.cfg, self.kv_formats().0, self.kv_formats().1, self.pool_blocks * self.block_size, self.block_size, block)
                .and_then(|pieces| crate::kv_blocks::host_export(&state.host_key, &state.host_value, &pieces));
            return Some(result);
        }
        let kv = self.backend_kv.as_ref()?;
        let mut stream = self.backend_stream.as_ref()?.lock().ok()?;
        Some(crate::kv_blocks::device_export(&mut **stream, kv, block))
    }
    pub(crate) fn device_kv_import(&self, block: usize, data: &[u8]) -> Option<Result<(), String>> {
        if self.par.is_some() {
            // the other stages hold the KV of their layers: a block operation on this rank alone would be wrong
            return None;
        }
        if self.kv_resident_on() {
            let mut guard = match self.kv_resident.lock() {
                Ok(g) => g,
                Err(_) => return Some(Err("kv-resident state lock poisoned".into())),
            };
            let state = guard.as_mut()?;
            let result = crate::kv_blocks::host_pieces(&self.cfg, self.kv_formats().0, self.kv_formats().1, self.pool_blocks * self.block_size, self.block_size, block)
                .and_then(|pieces| crate::kv_blocks::host_import(&mut state.host_key, &mut state.host_value, &pieces, data));
            for mp in state.maps.iter_mut() {
                mp.invalidate(block);
            }
            return Some(result);
        }
        let kv = self.backend_kv.as_ref()?;
        let mut stream = self.backend_stream.as_ref()?.lock().ok()?;
        Some(crate::kv_blocks::device_import(&mut **stream, kv, block, data))
    }

    /// Ask the next forward pass to sample the rows of `job` on the device (see `DeviceSampleJob`).
    pub(crate) fn request_device_sample(job: DeviceSampleJob) {
        *SAMPLE_RESULT.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(job);
    }

    /// The request of the step after the next one (see `AHEAD_REQUEST`); `clear_ahead_request` drops it once the call is over.
    pub(crate) fn request_ahead(kind: AheadKind) {
        *AHEAD_REQUEST.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(kind);
    }
    pub(crate) fn clear_ahead_request() {
        *AHEAD_REQUEST.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// The result of the last device sampling job, if the backend ran it; clears the request in any case.
    pub(crate) fn take_device_sample() -> Option<crate::backend::SampleOutput> {
        *SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        SAMPLE_RESULT.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }

    /// The ids of the last greedy forward pass, if it produced them; clears the request in any case.
    pub(crate) fn take_greedy_ids() -> Option<Vec<i32>> {
        GREEDY_IDS_REQUEST.store(false, std::sync::atomic::Ordering::Relaxed);
        GREEDY_IDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }

    pub fn set_layer_tap(&self, layers: &[usize]) {
        *self.layer_tap.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some((layers.to_vec(), Vec::new()));
    }

    pub(crate) fn clear_layer_tap(&self) {
        *self.layer_tap.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    pub fn take_layer_tap(&self) -> Vec<f32> {
        let mut guard = self.layer_tap.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_mut().map_or_else(Vec::new, |(_, buf)| std::mem::take(buf))
    }

    fn layer_tap_active(&self) -> bool {
        self.layer_tap
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    fn prepare_layer_tap(&self, rows: usize) {
        let mut guard = self.layer_tap.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((ids, buf)) = guard.as_mut() {
            buf.clear();
            buf.resize(rows * ids.len() * self.cfg.hidden, 0.0);
        }
    }

    fn record_layer_tap_host(&self, layer_idx: usize, x: &[f32], rows: usize) {
        let mut guard = self.layer_tap.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((ids, buf)) = guard.as_mut() else {
            return;
        };
        let k = ids.len();
        let h = self.cfg.hidden;
        if buf.len() != rows * k * h || x.len() < rows * h {
            return;
        }
        for (slot, &target_id) in ids.iter().enumerate() {
            if target_id == layer_idx {
                for r in 0..rows {
                    let src = &x[r * h..(r + 1) * h];
                    let dst = &mut buf[(r * k + slot) * h..(r * k + slot + 1) * h];
                    dst.copy_from_slice(src);
                }
            }
        }
    }

    fn record_layer_tap_device(
        &self,
        layer_idx: usize,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        x_buf: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let needed = {
            let guard = self.layer_tap.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.as_ref().is_some_and(|(ids, _)| ids.contains(&layer_idx))
        };
        if !needed {
            return Ok(());
        }
        let mut host_x = vec![0.0f32; rows * self.cfg.hidden];
        if stream.act_dtype().is_narrow() {
            let err = |e: crate::backend::BackendError| e.to_string();
            let mut wide = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream.widen_activations(&mut wide, x_buf).map_err(err)?;
            stream
                .download(cast_f32_to_u8_mut(&mut host_x), &wide)
                .map_err(|e| format!("layer tap download failed: {e}"))?;
            scratch.recycle(wide);
        } else {
            stream
                .download(cast_f32_to_u8_mut(&mut host_x), x_buf)
                .map_err(|e| format!("layer tap download failed: {e}"))?;
        }
        self.record_layer_tap_host(layer_idx, &host_x, rows);
        Ok(())
    }

    pub(crate) fn embed_tokens(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(ids.len() * self.cfg.hidden);
        for &id in ids {
            if id < 0 || id as usize >= self.embedding.rows {
                return Err(format!("token id {id} out of embedding vocabulary range"));
            }
            out.extend_from_slice(&self.embedding.row(id as usize)?);
        }
        if self.cfg.embedding_scale != 1.0 {
            for v in &mut out {
                *v *= self.cfg.embedding_scale;
            }
        }
        Ok(out)
    }

    pub(crate) fn head_logits(&self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let h = self.cfg.hidden;
        if hidden.is_empty() || !hidden.len().is_multiple_of(h) {
            return Err("invalid hidden input for head_logits".into());
        }
        let rows = hidden.len() / h;
        if let (Some(weights), Some(stream_mtx), Some(scratch_mtx)) = (
            self.backend_weights.as_ref(),
            self.backend_stream.as_ref(),
            self.backend_scratch.as_ref(),
        ) {
            if self.par.is_none() {
                let err = |e: crate::backend::BackendError| e.to_string();
                let mut stream = stream_mtx.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut scratch = scratch_mtx.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut in_buf = scratch.acquire(hidden.len() * 4).map_err(err)?;
                stream.upload(&mut in_buf, cast_f32_to_u8(hidden)).map_err(err)?;
                let mut out_buf = scratch.acquire(rows * weights.head.rows * 4).map_err(err)?;
                stream
                    .quantized_linear_wide(&mut out_buf, &in_buf, &weights.head, weights.head.bias.as_ref())
                    .map_err(err)?;
                let mut logits = vec![0.0f32; rows * weights.head.rows];
                stream.download(cast_f32_to_u8_mut(&mut logits), &out_buf).map_err(err)?;
                scratch.recycle(in_buf);
                scratch.recycle(out_buf);
                return Ok(logits);
            }
        }
        self.head.forward(hidden)
    }

    /// Runs the target LM head directly on a device hidden buffer (`rows x hidden`), returning `Ok(argmax_ids)` when `greedy`
    /// and the stream implements `argmax_rows`, or `Err(logits)` otherwise.
    pub(crate) fn head_logits_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        hidden_buf: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Result<crate::backend::DeviceBuffer, Vec<f32>>, String> {
        let h = self.cfg.hidden;
        if rows == 0 {
            return Ok(Err(Vec::new()));
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        if let Some(weights) = self.backend_weights.as_ref().filter(|_| self.par.is_none()) {
            let mut out_buf = scratch.acquire(rows * weights.head.rows * 4).map_err(err)?;
            stream
                .quantized_linear_wide(&mut out_buf, hidden_buf, &weights.head, weights.head.bias.as_ref())
                .map_err(err)?;
            return Ok(Ok(out_buf));
        }
        let mut host_hidden = vec![0.0f32; rows * h];
        if stream.act_dtype().is_narrow() {
            let mut wide = scratch.acquire(rows * h * 4).map_err(err)?;
            stream.widen_activations(&mut wide, hidden_buf).map_err(err)?;
            stream.download(cast_f32_to_u8_mut(&mut host_hidden), &wide).map_err(err)?;
            scratch.recycle(wide);
        } else {
            stream.download(cast_f32_to_u8_mut(&mut host_hidden), hidden_buf).map_err(err)?;
        }
        let logits = self.head.forward(&host_hidden)?;
        Ok(Err(logits))
    }

    pub(crate) fn head_logits_or_argmax_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        hidden_buf: &crate::backend::DeviceBuffer,
        rows: usize,
        greedy: bool,
    ) -> Result<Result<Vec<i32>, Vec<f32>>, String> {
        let h = self.cfg.hidden;
        if rows == 0 {
            return Ok(if greedy { Ok(Vec::new()) } else { Err(Vec::new()) });
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        if let Some(weights) = self.backend_weights.as_ref().filter(|_| self.par.is_none()) {
            let mut out_buf = scratch.acquire(rows * weights.head.rows * 4).map_err(err)?;
            stream
                .quantized_linear_wide(&mut out_buf, hidden_buf, &weights.head, weights.head.bias.as_ref())
                .map_err(err)?;
            if greedy {
                match stream.argmax_rows(&out_buf, rows, weights.head.rows) {
                    Ok(ids) => {
                        scratch.recycle(out_buf);
                        return Ok(Ok(ids));
                    }
                    Err(crate::backend::BackendError::UnsupportedOperation(_)) => {}
                    Err(e) => {
                        scratch.recycle(out_buf);
                        return Err(e.to_string());
                    }
                }
            }
            let mut logits = vec![0.0f32; rows * weights.head.rows];
            stream.download(cast_f32_to_u8_mut(&mut logits), &out_buf).map_err(err)?;
            scratch.recycle(out_buf);
            return Ok(Err(logits));
        }
        let mut host_hidden = vec![0.0f32; rows * h];
        if stream.act_dtype().is_narrow() {
            let mut wide = scratch.acquire(rows * h * 4).map_err(err)?;
            stream.widen_activations(&mut wide, hidden_buf).map_err(err)?;
            stream.download(cast_f32_to_u8_mut(&mut host_hidden), &wide).map_err(err)?;
            scratch.recycle(wide);
        } else {
            stream.download(cast_f32_to_u8_mut(&mut host_hidden), hidden_buf).map_err(err)?;
        }
        let logits = self.head.forward(&host_hidden)?;
        Ok(Err(logits))
    }

    pub(crate) fn head_rows(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        let h = self.cfg.hidden;
        let mut out = Vec::with_capacity(ids.len() * h);
        for &id in ids {
            if id < 0 {
                return Err(format!("negative token id {id} in head_rows"));
            }
            out.extend_from_slice(&self.head.row_f32(id as usize)?);
        }
        Ok(out)
    }

    /// Capture the main decoder state after its output RMS norm, matching h_nextn.
    /// MTP pairs row p with token p+1; logits still use only the requested rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_hidden(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        logit_rows: &[usize],
        embeddings: bool,
        overrides: &[(usize, Vec<f32>)],
        capture: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>, String> {
        // Block tables may be narrower than `stride` (the runtime packs them to the blocks of the longest row, see `compact_stride`); everything
        // but the plain device path wants the full width
        let widened;
        let tables = if self.is_narrow(ids.len(), tables) && (self.par.is_some() || !self.narrow_tables_ok()) {
            widened = self.widen_tables(ids.len(), tables);
            &widened[..]
        } else {
            tables
        };
        if let Some(par) = self.par.clone() {
            return self.par_forward(&par, ids, lengths, tables, key, value, logit_rows, embeddings, overrides, capture);
        }
        self.forward_batch(ids, lengths, tables, key, value, logit_rows, embeddings, overrides, capture)
    }

    /// Are these block tables narrower than the full `stride` (a whole number of entries per row, fewer than `stride`)?
    fn is_narrow(&self, rows: usize, tables: &[i64]) -> bool {
        rows > 0 && tables.len() != rows * self.stride && tables.len().is_multiple_of(rows) && tables.len() / rows < self.stride && !tables.is_empty()
    }

    /// The tables with every row padded to `stride` entries with -1.
    fn widen_tables(&self, rows: usize, tables: &[i64]) -> Vec<i64> {
        pad_tables(rows, self.stride, tables)
    }

    /// Can the device forward pass read tables narrower than `stride`? Only when every layer is plain paged attention on the device
    /// (see `compact_stride`; the same conditions).
    fn narrow_tables_ok(&self) -> bool {
        let Some(weights) = self.backend_weights.as_ref() else { return false };
        self.backend.is_some()
            && self.mtp.is_none()
            && !self.m3_device
            && self.layers.len() == weights.layers.len()
            && std::env::var_os("FLLM_LAYER_CHECK").is_none()
            && self.layers.iter().zip(&weights.layers).all(|(layer, dev)| matches!(layer.attn, Attn::Std { .. }) && layer.zaya.is_none() && !dev.host_layer)
    }

    /// One batch through this decoder's stage (the whole model when it is not part of a parallel group).
    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        logit_rows: &[usize],
        embeddings: bool,
        overrides: &[(usize, Vec<f32>)],
        mut capture: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>, String> {
        if self.backend.is_some() {
            return self.forward_backend(
                ids, lengths, tables, key, value, logit_rows, embeddings, overrides, capture,
            );
        }
        let cfg = &self.cfg;
        let rows = ids.len();
        let max_position = self.max_position();
        if rows == 0
            || lengths.len() != rows
            || tables.len() != rows * self.stride
            || key.len() < self.kvl.key_total
            || value.len() < self.kvl.value_total
            || ids
                .iter()
                .any(|&id| id < 0 || id as usize >= self.embedding.rows)
            || logit_rows.iter().any(|&row| row >= rows)
        {
            return Err("invalid Rust decoder batch/cache".into());
        }
        for (r, &length) in lengths.iter().enumerate() {
            if length <= 0
                || (length as usize)
                    .checked_add(usize::from(self.mtp.is_some()))
                    .is_none_or(|n| n > max_position)
            {
                return Err("invalid Rust decoder position".into());
            }
            for &block in &tables
                [r * self.stride..r * self.stride + (length as usize).div_ceil(self.block_size)]
            {
                if block < 0 || block as usize >= self.pool_blocks {
                    return Err("invalid Rust decoder KV block".into());
                }
            }
        }
        if overrides
            .iter()
            .any(|(r, x)| *r >= rows || x.len() != cfg.hidden || x.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid image embedding overrides".into());
        }
        self.checked_positions3(rows)?;
        self.checked_deepstack(rows)?;
        let positions: Vec<usize> = lengths
            .iter()
            .map(|&n| n as usize - 1 + usize::from(self.mtp.is_some()))
            .collect();
        // the pool runs the closure on one of its workers: hand the batch-invariant choice of this thread over
        let invariant = crate::cpu_kernels::batch_invariant();
        self.pool_for(rows).install(|| {
            let _invariant = invariant.then(crate::cpu_kernels::BatchInvariant::enter);
            let mut trace = crate::cpu_profile::Trace::new(self.profile, rows);
            let _ops_report = crate::cpu_profile::ops::ReportOnDrop(rows);
            let first_stage = self.par.as_ref().is_none_or(|p| p.is_first_stage());
            let last_stage = self.par.as_ref().is_none_or(|p| p.is_last_stage());
            let mut x = Vec::with_capacity(rows * cfg.hidden);
            if !first_stage {
                // the embedding and the position tables belong to the first stage: continue from its activations
                x = self.par_recv_activations(rows)?;
            }
            let embed_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::EMBED);
            if first_stage && self.ngram.is_some() {
                x.extend_from_slice(&self.ngram_embed(ids, tables, lengths)?);
            } else {
                for &id in ids.iter().filter(|_| first_stage) {
                    x.extend_from_slice(&self.embedding.row(id as usize)?);
                }
            }
            drop(embed_span);
            if first_stage {
                self.par_embed_reduce(&mut x)?;
            }
            if first_stage && cfg.embedding_scale != 1.0 {
                for v in &mut x {
                    *v *= cfg.embedding_scale;
                }
            }
            if first_stage {
                self.input_affine(&mut x);
            }
            for (r, embedding) in overrides.iter().filter(|_| first_stage) {
                x[*r * cfg.hidden..(*r + 1) * cfg.hidden].copy_from_slice(embedding);
            }
            if let Some(table) = self.position_table.as_ref().filter(|_| first_stage) {
                let rows = table.len() / cfg.hidden;
                for (r, &position) in positions.iter().enumerate() {
                    let index = position + cfg.position_offset;
                    if index >= rows {
                        return Err("position is beyond the learned position embeddings".into());
                    }
                    for (v, p) in x[r * cfg.hidden..(r + 1) * cfg.hidden]
                        .iter_mut()
                        .zip(&table[index * cfg.hidden..(index + 1) * cfg.hidden])
                    {
                        *v += p;
                    }
                }
            }
            if let Some(norm) = self.embd_norm.as_ref().filter(|_| first_stage) {
                self.norm(&mut x, norm);
            }
            if first_stage && cfg.embedding_norm {
                rms(&mut x, &vec![1.0; cfg.hidden], cfg.eps);
            }
            trace.mark(0);
            self.prepare_layer_tap(rows);
            let ple_inputs = self.ple_inputs(ids, &x)?;
            let mut streams = self.altup_expand(&x)?;
            self.stash_embeddings(&x);
            let loop_count = cfg.num_loops.max(1);
            if loop_count > 1 && self.par.as_ref().is_some_and(|p| p.pp_size() > 1) {
                return Err("looped transformers (num_loops > 1) are unsupported with pipeline parallelism".into());
            }
            let stage_layers = self.par.as_ref().map_or(0..self.layers.len(), |p| p.layer_range(self.layers.len()));
            if cfg.v4.is_some() {
                x = self.v4_layers(&x, ids, &positions, tables, lengths)?;
            } else if cfg.inkling.is_some() {
                x = self.inkling_layers(&x, &positions, tables, lengths, 0..cfg.layers)?;
            } else if cfg.inkling2.is_some() {
                x = self.inkling2_layers(&x, &positions, tables, lengths)?;
            } else if cfg.minimax3.is_some() {
                x = self.minimax3_layers(&x, &positions, tables, lengths, 0..cfg.layers)?;
            } else if cfg.qwen4.is_some() {
                x = self.qwen4_layers(&x, ids, &positions, tables, lengths, key, value)?;
            } else if cfg.hc.is_some() {
                x = self.hc_layers(&x, &positions, tables, lengths, key, value)?;
            } else {
                for loop_idx in 0..loop_count {
                    self.host_layers(stage_layers.clone(), loop_idx * self.layers.len(), &mut x, &positions, tables, lengths, key, value, &mut trace, ple_inputs.as_deref(), &mut streams)?;
                    if loop_idx + 1 < loop_count && !cfg.skip_loop_final_norm {
                        self.norm(&mut x, &self.final_norm);
                    }
                }
            }
            if !last_stage {
                self.par_send_activations(&x)?;
                return Ok(Vec::new());
            }
            if self.altup.is_some() {
                x = self.altup_merge(&streams)?;
            }
            // Qwen3.8-Flash-Next and Inkling 2 already apply their output norm (with final mix for Inkling 2)
            if cfg.qwen4.is_none() && cfg.inkling2.is_none() {
                self.norm(&mut x, &self.final_norm);
            }
            if let Some(capture) = &mut capture {
                capture.clear();
                capture.extend_from_slice(&x);
            }
            if embeddings {
                return Ok(x);
            }
            let mut selected = Vec::with_capacity(logit_rows.len() * cfg.hidden);
            for &r in logit_rows {
                selected.extend_from_slice(&x[r * cfg.hidden..(r + 1) * cfg.hidden]);
            }
            if selected.is_empty() {
                return Ok(Vec::new());
            }
            let head_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::HEAD);
            let mut logits = self.head.forward(&selected)?;
            drop(head_span);
            logits = self.par_head_gather(logits, logit_rows.len())?;
            trace.mark(9);
            if cfg.logit_scale != 1.0 {
                for l in &mut logits {
                    *l *= cfg.logit_scale;
                }
            }
            if let Some(cap) = cfg.logit_softcap {
                for l in &mut logits {
                    *l = cap * (*l / cap).tanh();
                }
            }
            Ok(logits)
        })
    }

    /// Layers `range` of the host (CPU) path: `x` (rows x hidden) goes in as the residual stream and comes back updated; attention
    /// layers read and write the host KV cache `key` / `value`. The device path calls this for layers it has no kernels for.
    #[allow(clippy::too_many_arguments)]
    fn host_layers(
        &self,
        range: std::ops::Range<usize>,
        kv_offset: usize,
        x_io: &mut Vec<f32>,
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        trace: &mut crate::cpu_profile::Trace,
        ple: Option<&[f32]>,
        streams: &mut Vec<f32>,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let rows = positions.len();
        let positions3 = self.row_positions3().filter(|p| p.len() == rows);
        let deepstack = self.row_deepstack();
        let (fmt_k, fmt_v) = self.kv_formats();
        let mut x = std::mem::take(x_io);
        let invariant = crate::cpu_kernels::batch_invariant();
        let done = self.pool_for(rows).install(|| {
            let _invariant = invariant.then(crate::cpu_kernels::BatchInvariant::enter);
            let mut qkv_workspace = compute::ProjectionGroupWorkspace::default();
            let mut ffn_workspace = compute::ProjectionGroupWorkspace::default();
            let residual = cfg.residual_scale;
            // RWKV-7: the values of layer 0 of this pass, read by the value residual of every later layer
            let mut rwkv_v_first: Vec<f32> = Vec::new();
            // LongCat-Flash: the shortcut experts of a layer join the stream after the layer that follows
            let mut pending_shortcut: Option<Vec<f32>> = None;
            let mut zaya_router: Vec<f32> = Vec::new();
            // Kimi K3: sums of the finished blocks of layers
            let mut block_res: Vec<Vec<f32>> = Vec::new();
            for (i, layer) in self.layers.iter().enumerate().skip(range.start).take(range.len()) {
                let (dk, dv) = (cfg.layer_head_dim(i), cfg.layer_value_dim(i));
                let (heads, kv_heads) = (cfg.layer_heads(i), cfg.layer_kv_heads(i));
                let (kv_k, kv_v) = (kv_heads * dk, kv_heads * dv);
                let rope_dims = cfg.layer_rope_dims(i);
                let mut altup_pred: Option<Vec<f32>> = None;
                if let (Some(alt_layer), Some(alt)) = (layer.gemma.as_ref().and_then(|g| g.altup()), self.altup.as_ref()) {
                    let predictions = self.altup_predict(alt_layer, streams, rows)?;
                    let len = rows * cfg.hidden;
                    x = predictions[alt.active() * len..(alt.active() + 1) * len].to_vec();
                    altup_pred = Some(predictions);
                }
                let mut normed = match (cfg.attn_res, &layer.res) {
                    (Some(block), Some(res)) => {
                        let mixed = if block_res.is_empty() { x.clone() } else { apply_attn_res(&x, &block_res, &res.attn, cfg.eps, cfg.hidden) };
                        if i % block == 0 {
                            // a new block starts: the running sum so far becomes a block of its own
                            block_res.push(std::mem::replace(&mut x, vec![0.0; rows * cfg.hidden]));
                        }
                        mixed
                    }
                    _ => x.clone(),
                };
                if let Some(call) = &layer.zamba {
                    let shared = self.zamba_call(call, i, &x, positions, tables, lengths, key, value)?;
                    normed.iter_mut().zip(&shared).for_each(|(n, s)| *n += s);
                }
                if let Some(norm) = &layer.attn_norm {
                    self.norm(&mut normed, norm);
                }
                if let Some(gate) = &layer.attn_norm_gate {
                    Self::norm_gate(gate, &mut normed)?;
                }
                trace.mark(1);
                let laurel_out = match layer.gemma.as_ref().and_then(|g| g.laurel()) {
                    Some(laurel) => Some(self.laurel_forward(laurel, &normed)?),
                    None => None,
                };
                dump_layer("normed", i, &normed);
                if let Attn::Rwkv(rw) = &layer.attn {
                    self.rwkv_layer(rw, layer, i, &mut x, &normed, tables, lengths, &mut rwkv_v_first)?;
                    self.record_layer_tap_host(i, &x, rows);
                    continue;
                }
                if matches!(layer.attn, Attn::None) {
                    let ffn = self.ffn_forward(i, layer, &normed, &mut ffn_workspace)?;
                    add_scaled(&mut x, &ffn, residual);
                    self.record_layer_tap_host(i, &x, rows);
                    continue;
                }
                let mut branch = if let Attn::Xlstm(xl) = &layer.attn {
                    self.xlstm_forward(xl, &layer.out, i, &normed, tables, lengths)?
                } else if let Attn::Rglru(rg) = &layer.attn {
                    self.rglru_forward(rg, &layer.out, i, &normed, tables, lengths)?
                } else if let Attn::ShortConv(conv) = &layer.attn {
                    self.shortconv_forward(conv, &layer.out, i, &normed, tables, lengths)?
                } else if let Attn::Linear(delta) = &layer.attn {
                    self.delta_forward(delta, &layer.out, i, &normed, tables, lengths)?
                } else if let Attn::Mamba(mixer) = &layer.attn {
                    self.mamba_forward(mixer, &layer.out, i, &normed, tables, lengths)?
                } else if let Attn::Mamba1(mixer) = &layer.attn {
                    self.mamba1_forward(mixer, &layer.out, i, &normed, tables, lengths)?
                } else if let Attn::Kda(mixer) = &layer.attn {
                    self.kda_forward(mixer, &layer.out, i, &normed, tables, lengths)?
                } else {
                    let table = &self.rope[layer.rope_table];
                    let mut gate_values: Option<Vec<f32>> = None;
                    let mut dsa_rows: Option<Vec<Option<Vec<u32>>>> = None;
                    let mut latent_qkv: [Vec<f32>; 3];
                    let mut moe_values: Vec<f32>;
                    let (mut zaya_q, mut zaya_k, mut zaya_v): (Vec<f32>, Vec<f32>, Vec<f32>);
                    let (mut step_q, mut step_k, mut step_v): (Vec<f32>, Vec<f32>, Vec<f32>);
                    let mut moa_q: Vec<f32>;
                    let mut moa_k: Vec<f32>;
                    let mut moa_v: Vec<f32>;
                    let mut moa_gates: Vec<(usize, f32)> = Vec::new();
                    let hidden_size = cfg.hidden;
                    let mut shared_kv: Vec<f32> = Vec::new();
                    let mut shared_v: Vec<f32> = Vec::new();
                    let (q, k, v) = match &layer.attn {
                        Attn::Std { q, k, v } => {
                            let (q, k, v) = if let Some(z) = &layer.zaya {
                                let qkv = Linear::forward_group_with_workspace(&[q, k, v], &normed, &mut qkv_workspace)?;
                                let [q_all, k_all, v_current] = qkv else {
                                    return Err("invalid QKV projection group".into());
                                };
                                let (cq, ck, cv) = self.cca_forward(z, i, q_all, k_all, v_current, &normed, tables, lengths)?;
                                zaya_q = cq;
                                zaya_k = ck;
                                zaya_v = cv;
                                (&mut zaya_q, &mut zaya_k, &mut zaya_v)
                            } else if let Some(ql) = &layer.q_low {
                                // Step-3: the query goes through a norm between its two projections
                                let qkv = Linear::forward_group_with_workspace(&[q, k, v], &normed, &mut qkv_workspace)?;
                                let [q_all, k_all, v_all] = qkv else {
                                    return Err("invalid QKV projection group".into());
                                };
                                for row in q_all.chunks_exact_mut(ql.norm.len()) {
                                    rms(row, &ql.norm, cfg.eps);
                                }
                                step_q = ql.wq.forward(q_all)?;
                                step_k = k_all.clone();
                                step_v = v_all.clone();
                                (&mut step_q, &mut step_k, &mut step_v)
                            } else if let Some(moa) = &layer.moa {
                                // every selected expert gives a query of kv_heads heads; the heads of one key head are made adjacent (key head g, expert j: head g * top_k + j)
                                moa_k = moa.k.forward(&normed)?;
                                moa_v = moa.v.forward(&normed)?;
                                let logits = moa.router.forward(&normed)?;
                                let experts = moa.q.len();
                                let attn_hidden = kv_heads * dk;
                                moa_q = vec![0.0; rows * moa.top_k * attn_hidden];
                                for r in 0..rows {
                                    let route = moa_route(&logits[r * experts..(r + 1) * experts], moa.top_k);
                                    for (j, &(e, gate)) in route.iter().enumerate() {
                                        let qj = moa.q[e].forward(&normed[r * hidden_size..(r + 1) * hidden_size])?;
                                        for g in 0..kv_heads {
                                            let dst = r * moa.top_k * attn_hidden + (g * moa.top_k + j) * dk;
                                            moa_q[dst..dst + dk].copy_from_slice(&qj[g * dk..(g + 1) * dk]);
                                        }
                                        moa_gates.push((e, gate));
                                    }
                                }
                                (&mut moa_q, &mut moa_k, &mut moa_v)
                            } else if let Some(value_moe) = &layer.value_moe {
                                let qk = Linear::forward_group_with_workspace(
                                    &[q, k],
                                    &normed,
                                    &mut qkv_workspace,
                                )?;
                                let [q, k] = qk else {
                                    return Err("invalid QK projection group".into());
                                };
                                moe_values = self.value_moe_forward(value_moe, &normed)?;
                                (q, k, &mut moe_values)
                            } else if layer.kv_shared {
                                let qs = Linear::forward_group_with_workspace(&[q], &normed, &mut qkv_workspace)?;
                                let [q] = qs else {
                                    return Err("invalid query projection".into());
                                };
                                (q, &mut shared_kv, &mut shared_v)
                            } else if layer.k_eq_v {
                                let qk = Linear::forward_group_with_workspace(&[q, k], &normed, &mut qkv_workspace)?;
                                let [q, k] = qk else {
                                    return Err("invalid QK projection group".into());
                                };
                                moe_values = k.clone();
                                (q, k, &mut moe_values)
                            } else {
                                let qkv = Linear::forward_group_with_workspace(
                                    &[q, k, v],
                                    &normed,
                                    &mut qkv_workspace,
                                )?;
                                let [q, k, v] = qkv else {
                                    return Err("invalid QKV projection group".into());
                                };
                                (q, k, v)
                            };
                            if cfg.value_scale != 1.0 && !layer.kv_shared {
                                v.iter_mut().for_each(|x| *x *= cfg.value_scale);
                            }
                            if cfg.value_norm && !layer.kv_shared {
                                rms(v, &vec![1.0; dv], cfg.eps);
                            }
                            trace.mark(2);
                            if let Some(clip) = cfg.qkv_clip {
                                for tensor in [&mut *q, &mut *k, &mut *v] {
                                    tensor.iter_mut().for_each(|x| *x = x.clamp(-clip, clip));
                                }
                            }
                            if let Some(gate) = &layer.attn_gate {
                                gate_values = Some(gate.forward(&normed)?);
                            }
                            if layer.output_gate {
                                let width = heads * dk;
                                let mut plain = Vec::with_capacity(rows * width);
                                let mut gate = Vec::with_capacity(rows * width);
                                // llama.cpp's Qwen3.5 files store each head's query and gate side by side
                                // ([q_h, gate_h] per head); fLLM's own converter writes all queries, then all gates
                                let per_head = cfg.arch.starts_with("qwen35");
                                for r in 0..rows {
                                    let row = &q[r * 2 * width..(r + 1) * 2 * width];
                                    if per_head {
                                        for h in 0..heads {
                                            plain.extend_from_slice(&row[h * 2 * dk..h * 2 * dk + dk]);
                                            gate.extend_from_slice(&row[h * 2 * dk + dk..(h + 1) * 2 * dk]);
                                        }
                                    } else {
                                        plain.extend_from_slice(&row[..width]);
                                        gate.extend_from_slice(&row[width..]);
                                    }
                                }
                                *q = plain;
                                gate_values = Some(gate);
                            }
                            if !cfg.qk_norm_after_rope {
                                qk_norm_cpu(
                                    q,
                                    layer.q_norm.as_deref(),
                                    layer.q_norm_bias.as_deref(),
                                    cfg.eps,
                                );
                                qk_norm_cpu(
                                    k,
                                    layer.k_norm.as_deref(),
                                    layer.k_norm_bias.as_deref(),
                                    cfg.eps,
                                );
                            }
                            if cfg.layer_rotates(i) {
                                if let (Some(p3), Some(state)) = (&positions3, &self.mrope) {
                                    crate::vision::mrope::apply_rope_mrope(q, heads, dk, rope_dims, cfg.rope.neox, p3, &state.axes, table);
                                    if !layer.kv_shared {
                                        crate::vision::mrope::apply_rope_mrope(k, kv_heads, dk, rope_dims, cfg.rope.neox, p3, &state.axes, table);
                                    }
                                } else {
                                    apply_rope(q, heads, dk, rope_dims, cfg.rope.neox, positions, table);
                                    if !layer.kv_shared {
                                        apply_rope(k, kv_heads, dk, rope_dims, cfg.rope.neox, positions, table);
                                    }
                                }
                            }
                            if cfg.qk_norm_after_rope {
                                qk_norm_cpu(
                                    q,
                                    layer.q_norm.as_deref(),
                                    layer.q_norm_bias.as_deref(),
                                    cfg.eps,
                                );
                                qk_norm_cpu(
                                    k,
                                    layer.k_norm.as_deref(),
                                    layer.k_norm_bias.as_deref(),
                                    cfg.eps,
                                );
                            }
                            if let (Some((beta, context)), true) = (
                                cfg.attn_temperature,
                                !cfg.temperature_nope_only || !cfg.layer_rotates(i),
                            ) {
                                for (r, &position) in positions.iter().enumerate() {
                                    let steps = (position + cfg.temperature_offset) / context;
                                    let scale = 1.0 + beta * (1.0 + steps as f32).ln();
                                    for value in
                                        &mut q[r * heads * dk..(r + 1) * heads * dk]
                                    {
                                        *value *= scale;
                                    }
                                }
                            }
                            (q, k, v)
                        }
                        Attn::Rglru(_)
                        | Attn::Xlstm(_)
                        | Attn::ShortConv(_)
                        | Attn::Linear(_)
                        | Attn::Mamba(_)
                        | Attn::Mamba1(_)
                        | Attn::Kda(_)
                        | Attn::Rwkv(_)
                        | Attn::None => {
                            unreachable!("handled above")
                        }
                        Attn::Mla(m) => {
                            let sparse = cfg.indexer.is_some() && !self.dsa_dense && (layer.indexer.is_some() || layer.dsa_shared);
                            let (qkv, q_low) = self.mla_qkv_low(m, &normed, positions, table, sparse && layer.indexer.is_some())?;
                            latent_qkv = qkv;
                            if let Some(gate) = &layer.attn_gate {
                                gate_values = Some(if m.q_gate { gate.forward(&Self::mla_gate_input(m, cfg, &normed)?)? } else { gate.forward(&normed)? });
                            }
                            if sparse {
                                dsa_rows = Some(self.dsa_select(i, layer, &normed, q_low.as_deref(), positions, table, tables, lengths)?);
                            }
                            trace.mark(2);
                            let [q, k, v] = &mut latent_qkv;
                            (q, k, v)
                        }
                    };
                    // differential attention: every key head attends over two value heads; the value of key head `g` is [v[g % m], v[m + g % m]]
                    let mut diff_v: Vec<f32>;
                    let v: &mut Vec<f32> = if layer.diff.is_some() {
                        let d = dk;
                        let m = kv_heads / 2;
                        diff_v = Vec::with_capacity(rows * kv_heads * 2 * d);
                        for row in v.chunks_exact(kv_heads * d) {
                            for g in 0..kv_heads {
                                diff_v.extend_from_slice(&row[(g % m) * d..(g % m + 1) * d]);
                                diff_v.extend_from_slice(&row[(m + g % m) * d..(m + g % m + 1) * d]);
                            }
                        }
                        &mut diff_v
                    } else {
                        v
                    };
                    let kv_layer = kv_offset + i;
                    let (key_region, value_region) = (self.key_region(kv_layer), self.value_region(kv_layer));
                    if !layer.kv_shared {
                        for (r, &position) in positions.iter().enumerate() {
                            // the cache slot of a row is its sequence index (`lengths - 1`); an MTP block rotates with the next position
                            // (`positions` is one ahead there) but stores and reads its cache like any other layer
                            let position = if self.mtp.is_some() { lengths[r] as usize - 1 } else { position };
                            let block = tables[r * self.stride + position / self.block_size] as usize;
                            let slot = block * self.block_size + position % self.block_size;
                            self.write_cache(key, key_region, slot, &k[r * kv_k..(r + 1) * kv_k], fmt_k);
                            self.write_cache(value, value_region, slot, &v[r * kv_v..(r + 1) * kv_v], fmt_v);
                        }
                    }
                    trace.mark(3);
                    dump_layer("q", i, q);
                    dump_layer("k", i, k);
                    dump_layer("v", i, v);
                    // Tiled attention takes a visible length per row (block diffusion): every row of a block
                    // shares it, so the tile grouping stays exact. Rows whose visible length equals their
                    // causal length are unaffected.
                    let tiled = cfg.alibi_slopes.is_none()
                        && layer.doge.is_none()
                        && layer.chunk.is_none()
                        && layer.sinks.is_none()
                        && cfg.attention_softcap.is_none()
                        && dk == dv
                        && dsa_rows.is_none()
                        && matches!(self.kv_kind, 1 | 2);
                    let attn = if tiled {
                        let key_cache = crate::cpu_attention::Cache {
                            data: &key[key_region.0..key_region.0 + self.kvl.key_words[crate::kv_geometry::KvPoolLayout::owner(cfg, kv_layer)]],
                            slots: self.pool_blocks * self.block_size,
                            kv_heads,
                            dim: dk,
                            q8: self.kv_kind == 2,
                        };
                        let value_cache = crate::cpu_attention::Cache {
                            data: &value[value_region.0..value_region.0 + self.kvl.value_words[crate::kv_geometry::KvPoolLayout::owner(cfg, kv_layer)]],
                            ..key_cache
                        };
                        let vis_owned = self.row_visible_lengths();
                        crate::cpu_attention::attention_with(
                            q.as_slice(),
                            key_cache,
                            value_cache,
                            tables,
                            lengths,
                            heads,
                            self.block_size,
                            self.stride,
                            &crate::cpu_attention::Options {
                                scale: cfg.layer_attention_scale(i),
                                window: layer.window,
                                visible: vis_owned.as_deref().filter(|v| v.len() == rows),
                            },
                        )
                    } else {
                        None
                    };
                    let mut attn = match attn {
                        Some(out) => out,
                        None => self.attention_selected(kv_layer, q, key, value, tables, lengths, dsa_rows.as_deref()),
                    };
                    if let Some((lambda, scale)) = layer.diff {
                        // head p minus lambda times head p + heads / 2, an RMS norm over the 2 * head width, times (1 - lambda_init)
                        let half = heads / 2;
                        let width = dv;
                        let mut mixed = Vec::with_capacity(attn.len() / 2);
                        for row in attn.chunks_exact(heads * width) {
                            for p in 0..half {
                                let (a, b) = (&row[p * width..(p + 1) * width], &row[(p + half) * width..(p + half + 1) * width]);
                                let z: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - lambda * y).collect();
                                let inv = (z.iter().map(|v| v * v).sum::<f32>() / width as f32 + cfg.eps).sqrt().recip();
                                mixed.extend(z.iter().map(|v| v * inv * scale));
                            }
                        }
                        attn = mixed;
                    }
                    if let Some(gate) = &gate_values {
                        if layer.gate_per_head {
                            for (r, row) in attn.chunks_mut(heads * dv).enumerate() {
                                for (h, head) in row.chunks_mut(dv).enumerate() {
                                    let scale = cfg.attn_gate.apply(gate[r * heads + h]);
                                    head.iter_mut().for_each(|a| *a *= scale);
                                }
                            }
                        } else {
                            for (a, g) in attn.iter_mut().zip(gate) {
                                *a *= cfg.attn_gate.apply(*g);
                            }
                        }
                    }
                    trace.mark(4);
                    if let Some(weight) = &layer.attn_sub_norm {
                        rms(&mut attn, weight, cfg.eps);
                    }
                    dump_layer("attnout", i, &attn);
                    if let Some(moa) = &layer.moa {
                        // the mixture of attention heads: expert j's output is the heads g * top_k + j of every key head g, through the expert's output projection
                        let attn_hidden = kv_heads * dk;
                        let mut mixed = vec![0.0f32; rows * cfg.hidden];
                        for r in 0..rows {
                            let row = &attn[r * moa.top_k * attn_hidden..(r + 1) * moa.top_k * attn_hidden];
                            for j in 0..moa.top_k {
                                let (e, gate) = moa_gates[r * moa.top_k + j];
                                let mut part = Vec::with_capacity(attn_hidden);
                                for g in 0..kv_heads {
                                    part.extend_from_slice(&row[(g * moa.top_k + j) * dk..(g * moa.top_k + j + 1) * dk]);
                                }
                                let y = moa.out[e].forward(&part)?;
                                for (m, v) in mixed[r * cfg.hidden..(r + 1) * cfg.hidden].iter_mut().zip(&y) {
                                    *m += gate * v;
                                }
                            }
                            for (m, b) in mixed[r * cfg.hidden..(r + 1) * cfg.hidden].iter_mut().zip(&moa.bias) {
                                *m += b;
                            }
                        }
                        mixed
                    } else {
                        layer.out.forward(&attn)?
                    }
                };
                if let Some(parallel) = &layer.parallel {
                    for (b, m) in branch.iter_mut().zip(self.parallel_branch(parallel, i, &normed, tables, lengths)?) {
                        *b += m;
                    }
                }
                trace.mark(5);
                // row-parallel output projection: sum the partial results of the tensor-parallel group
                self.par_tp_reduce(&mut branch)?;
                dump_layer("branch", i, &branch);
                if let Some(norm) = &layer.post_attn_norm {
                    self.post_norm(&mut branch, norm);
                }
                if matches!(layer.ffn, Ffn::None) {
                    add_scaled(&mut x, &branch, residual);
                    self.record_layer_tap_host(i, &x, rows);
                    continue;
                }
                let ffn_input = if cfg.parallel_residual {
                    // GPT-NeoX keeps a second norm for the FFN branch; Cohere shares one
                    match &layer.ffn_norm {
                        Some(norm) => {
                            let mut separate = x.clone();
                            self.norm(&mut separate, norm);
                            separate
                        }
                        None => normed,
                    }
                } else {
                    if let Some(laurel) = &laurel_out {
                        for ((x, b), l) in x.iter_mut().zip(&branch).zip(laurel) {
                            *x = (*x + b + l) * std::f32::consts::FRAC_1_SQRT_2;
                        }
                    } else {
                        if let Some(d) = &layer.doge {
                            for row in x.chunks_exact_mut(cfg.hidden) {
                                row.iter_mut().zip(&d.input_res).for_each(|(v, s)| *v *= s);
                            }
                        }
                        if let Some(gate_w) = &layer.attn_res_gate {
                            ergo_residual_add(&mut x, &branch, gate_w);
                        } else if let Some(z) = &layer.zaya {
                            zaya_residual(&mut x, &branch, &z.res_attn);
                        } else {
                            add_scaled(&mut x, &branch, residual);
                        }
                    }
                    dump_layer("attn", i, &x);
                    let mut next = match (cfg.attn_res, &layer.res) {
                        (Some(_), Some(res)) => apply_attn_res(&x, &block_res, &res.ffn, cfg.eps, cfg.hidden),
                        _ => x.clone(),
                    };
                    if let Some(norm) = &layer.ffn_norm {
                        self.norm(&mut next, norm);
                    }
                    if let Some(gate) = &layer.ffn_norm_gate {
                        Self::norm_gate(gate, &mut next)?;
                    }
                    next
                };
                trace.mark(1);
                if let Some(moe) = &layer.shortcut {
                    pending_shortcut = Some(self.shortcut_forward(moe, &ffn_input, &mut ffn_workspace)?);
                }
                let mut ffn = match &layer.zaya {
                    Some(z) => self.zaya_ffn(i, layer, z, &ffn_input, &mut zaya_router, &mut ffn_workspace)?,
                    None => self.ffn_forward(i, layer, &ffn_input, &mut ffn_workspace)?,
                };
                if let Some(moe) = layer.gemma.as_ref().and_then(|g| g.has_moe()) {
                    self.gemma_moe_branch(moe, &x, &mut ffn, &mut ffn_workspace)?;
                }
                trace.mark(8);
                if let Some(norm) = &layer.post_ffn_norm {
                    self.post_norm(&mut ffn, norm);
                }
                if cfg.parallel_residual {
                    for ((x, b), f) in x.iter_mut().zip(&branch).zip(&ffn) {
                        *x += (b + f) * residual;
                    }
                } else {
                    if let Some(d) = &layer.doge {
                        for row in x.chunks_exact_mut(cfg.hidden) {
                            row.iter_mut().zip(&d.post_res).for_each(|(v, s)| *v *= s);
                        }
                    }
                    if let Some(gate_w) = &layer.ffn_res_gate {
                        ergo_residual_add(&mut x, &ffn, gate_w);
                    } else if let Some(z) = &layer.zaya {
                        zaya_residual(&mut x, &ffn, &z.res_mlp);
                    } else {
                        add_scaled(&mut x, &ffn, residual);
                    }
                    if layer.takes_shortcut {
                        if let Some(shortcut) = pending_shortcut.take() {
                            add_scaled(&mut x, &shortcut, 1.0);
                        }
                    }
                    dump_layer("ffn", i, &x);
                }
                if let Some(g) = &layer.gemma {
                    match &altup_pred {
                        Some(predictions) => self.altup_tail(i, g, &x, predictions, streams, ple)?,
                        None => self.gemma_tail(i, g, &mut x, ple)?,
                    }
                }
                if let Some(level) = deepstack.as_ref().and_then(|d| d.get(i)) {
                    for (row, values) in level {
                        for (a, b) in x[row * cfg.hidden..(row + 1) * cfg.hidden].iter_mut().zip(values) {
                            *a += b;
                        }
                    }
                }
                self.record_layer_tap_host(i, &x, rows);
            }
            if let (Some(_), Some(score)) = (cfg.attn_res, &self.output_res) {
                x = apply_attn_res(&x, &block_res, score, cfg.eps, cfg.hidden);
            }
            Ok::<(), String>(())
        });
        *x_io = x;
        done
    }

    #[allow(clippy::too_many_arguments)]
    /// As `forward_mtp`, plus the output hidden row of the last row (the post-norm state its logits came from): the
    /// hidden input of the next autoregressive MTP draft step.
    pub(crate) fn forward_mtp_hidden(
        &self,
        ids: &[i64],
        hidden: &[f32],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if let Some(block) = &self.q4_mtp {
            // Hyper-connection block: `hidden` carries hc stream rows per token (the block's own output rows of
            // the previous step, flattened); a collapsed row of `hidden` width per token is broadcast to the
            // streams, which is how the warmup starts. The returned rows are the block's streams, so a chain
            // feeds its own streams on, exactly as the single-stream block feeds its hidden row.
            let hc = self.cfg.qwen4.as_ref().map(|q| q.hc).unwrap_or(1);
            let h = self.cfg.hidden;
            if ids.is_empty() || hidden.iter().any(|v| !v.is_finite()) {
                return Err("invalid MTP hidden-state batch".into());
            }
            let streams: Vec<f32> = if hidden.len() == ids.len() * h {
                let mut s = vec![0.0f32; ids.len() * hc * h];
                for (r, row) in hidden.chunks_exact(h).enumerate() {
                    for n in 0..hc {
                        s[(r * hc + n) * h..(r * hc + n + 1) * h].copy_from_slice(row);
                    }
                }
                s
            } else if hidden.len() == ids.len() * hc * h {
                hidden.to_vec()
            } else {
                return Err("invalid MTP hidden-state batch".into());
            };
            let (logits, out) = self.forward_q4_mtp(block, ids, &streams, lengths, tables, key, value)?;
            let last = (ids.len() - 1) * hc * h;
            return Ok((logits, out[last..].to_vec()));
        }
        let mtp = self.mtp.as_ref().ok_or("decoder is not an MTP block")?;
        if ids.is_empty()
            || hidden.len() != ids.len() * self.cfg.hidden
            || hidden.iter().any(|v| !v.is_finite())
        {
            return Err("invalid MTP hidden-state batch".into());
        }
        let mut concatenated = Vec::with_capacity(2 * hidden.len());
        for (&token, previous) in ids.iter().zip(hidden.chunks_exact(self.cfg.hidden)) {
            if token < 0 || token as usize >= self.embedding.rows {
                return Err("MTP token ID out of vocabulary".into());
            }
            let mut embedding = self.embedding.row(token as usize)?;
            let mut previous = previous.to_vec();
            rms(&mut embedding, &mtp.embedding_norm, self.cfg.eps);
            rms(&mut previous, &mtp.hidden_norm, self.cfg.eps);
            concatenated.extend(embedding);
            concatenated.extend(previous);
        }
        let projected = mtp.projection.forward(&concatenated)?;
        let overrides: Vec<_> = projected
            .chunks_exact(self.cfg.hidden)
            .enumerate()
            .map(|(i, x)| (i, x.to_vec()))
            .collect();
        let mut capture = Vec::new();
        let logits = self.forward_with_hidden(
            ids,
            lengths,
            tables,
            key,
            value,
            &[ids.len() - 1],
            false,
            &overrides,
            Some(&mut capture),
        )?;
        let h = self.cfg.hidden;
        let last_hidden = if capture.len() == ids.len() * h {
            capture[(ids.len() - 1) * h..].to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, last_hidden))
    }
}

/// `FLLM_FUSE_HEAD_COPY` (default on; unset it follows `FLLM_FUSE`): the logits of a decode step come from the final norm output as it
/// is instead of a copy of the requested rows (all rows are requested, in order).
fn head_copy_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let value = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty());
        let on = |v: String| !matches!(v.as_str(), "0" | "off" | "false" | "no");
        value("FLLM_FUSE_HEAD_COPY").or_else(|| value("FLLM_FUSE")).is_none_or(on)
    })
}

/// `FLLM_CUDA_GRAPH`: `0`, `off`, `false` or `no` switch the CUDA graphs of decode steps off, `1`, `on` or `true` ask for them (they still
/// need an eligible model and device, see `graph_eligible`), anything else, or no variable, is the default: on whenever eligible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GraphSwitch {
    Auto,
    Off,
    On,
}

fn parse_graph_switch(value: Option<&str>) -> GraphSwitch {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => GraphSwitch::Off,
        Some("1" | "on" | "true") => GraphSwitch::On,
        _ => GraphSwitch::Auto,
    }
}

fn graph_switch() -> GraphSwitch {
    static SWITCH: std::sync::OnceLock<GraphSwitch> = std::sync::OnceLock::new();
    *SWITCH.get_or_init(|| parse_graph_switch(std::env::var("FLLM_CUDA_GRAPH").ok().as_deref()))
}

/// CUDA graphs for decode steps (on by default where the model and the device allow it, `FLLM_CUDA_GRAPH=0` switches them off). vLLM
/// records its whole forward pass once per batch size (padded sizes, fixed input buffers, a null KV block for the padding rows) and
/// replays it; a step of this engine is several hundred small kernel launches. Measured on an RTX PRO 6000 Blackwell (single user,
/// greedy): +10 to +26 % decode speed, so a graph replay is the default. The text is identical to the ordinary path.
impl RustDecoder {
    #[allow(clippy::too_many_arguments)]
    fn forward_backend(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
        logit_rows: &[usize],
        embeddings: bool,
        overrides: &[(usize, Vec<f32>)],
        capture: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>, String> {
        if capture.is_none() && !self.layer_tap_active() && self.par.is_none() && self.row_positions3().is_none() && self.row_deepstack().is_none() && self.row_visible_lengths().is_none() {
            // (a decode step of a few rows: the recorded graph reads full-width tables)
            let widened;
            let graph_tables = if self.is_narrow(ids.len(), tables) && ids.len() <= graph_max_rows() {
                widened = self.widen_tables(ids.len(), tables);
                Some(&widened[..])
            } else if self.is_narrow(ids.len(), tables) {
                None
            } else {
                Some(tables)
            };
            if let Some(out) = graph_tables.map(|t| self.try_graph_decode(ids, lengths, t, logit_rows, embeddings, overrides)).transpose()?.flatten() {
                return Ok(out);
            }
        }
        // whatever else runs now comes after a step that was launched ahead of time: its result is not wanted
        self.drain_ahead()?;
        self.forward_backend_inner(ids, lengths, tables, key, value, logit_rows, embeddings, overrides, capture, GraphMode::Off)
    }

    /// Dense decoders whose every layer runs on the device with plain attention: nothing in a step may touch the host.
    ///
    /// Not eligible, and why: recurrent mixers (Qwen3.5 / DeltaNet, Mamba 1 and 2, short convolutions) stage a per-step table of state
    /// slots (`stage` kind 4) that is not one of the four fixed arrays of a graph; multi-head latent attention (MLA) has no q/k/v
    /// weights and its assemble kernels were never recorded; mixtures of experts download the routed activations to the host
    /// (`moe_on_device`) or stream experts in; layers or feed-forward blocks that run on the host (`host_layer`, `host_ffn`, host
    /// values) read and write host memory in the middle of a step; parallel residual and QKV clipping take scratch buffers in the
    /// middle of a step; MTP speculation runs a second model per step. KV cache formats are not a criterion: the f16 and q8 writes
    /// and the quantized-format kernels (`kv_quant.cu`) read the staged slot, table and length arrays like the f16 ones and size
    /// their split-KV launch for the longest context while recording.
    fn graph_eligible(&self) -> bool {
        if self.kv_resident_on() {
            // resolve decisions and host-device copies happen outside capture
            return false;
        }
        let (Some(weights), Some(stream)) = (self.backend_weights.as_ref(), self.backend_stream.as_ref()) else {
            return false;
        };
        if !stream.lock().map(|s| s.graph_supported()).unwrap_or(false) {
            return false;
        }
        // Gemma per-layer inputs: recordable only when the whole path runs on the device (the host path would freeze the values of one step)
        if self.ple.is_some() && !stream.lock().map(|s| self.ple_on_device(&**s, weights)).unwrap_or(false) {
            return false;
        }
        // parallel residual and QKV clipping take buffers from the pool in the middle of a step: not recordable
        !self.cfg.parallel_residual
            && self.cfg.qkv_clip.is_none()
            && self.cfg.attn_res.is_none()
            && self.ngram.is_none()
            // the block selection stages host arrays (slots, tables, lengths) that a recorded step cannot take
            && !self.m3_device
            // the hot-expert slot pool uploads promoted experts and reads the routing back in the middle of a step
            && weights.layers.iter().all(|l| l.moe.as_ref().is_none_or(|m| m.slots.is_none()))
            && ((self.ink2_device
                && weights.ink2.is_some()
                && std::env::var_os("FLLM_INK2_GRAPH").is_some())
                || (self.layers.len() == weights.layers.len()
                    && self.layers.iter().zip(&weights.layers).all(|(layer, dev)| {
                        matches!(layer.attn, Attn::Std { .. } | Attn::ShortConv(_))
                            // ZAYA stages the recurrent state of the convolutions from host tables each step, a mixture of attention heads keeps its routing in pool buffers
                            && layer.zaya.is_none()
                            && layer.moa.is_none()
                            && layer.q_low.is_none()
                            && (match &layer.attn {
                                Attn::ShortConv(_) => dev.shortconv.is_some() && dev.out.is_some(),
                                Attn::Std { .. } => {
                                    (dev.q.is_some() && dev.k.is_some() && dev.v.is_some())
                                        || dev.qkv.is_some()
                                        // Gemma 4: the values are the keys (global layers), or the layer reads the cache of an earlier one (only q)
                                        || (dev.q.is_some() && dev.k.is_some() && layer.k_eq_v && !dev.host_values)
                                        || (dev.q.is_some() && layer.kv_shared)
                                }
                                _ => false,
                            })
                            && (dev.moe.is_some()
                                || matches!(layer.ffn, Ffn::None)
                                || (dev.ffn_gate.is_some() && dev.ffn_up.is_some() && dev.ffn_down.is_some())
                                || (dev.gate_up.is_some() && dev.ffn_down.is_some()))
                    })))
    }

    /// Can the Gemma per-layer input path run completely on this stream (projection, norm, token part, the slice of every layer)?
    fn ple_on_device(&self, stream: &dyn crate::backend::Stream, weights: &DeviceModelWeights) -> bool {
        self.ple.is_some()
            && weights.ple_proj.is_some()
            && weights.ple_norm.is_some()
            && stream.supports_take_columns()
            && stream.supports_head_gate()
            && !stream.act_dtype().is_narrow()
            && weights.layers.iter().all(|l| l.ple.is_none() || !l.host_layer)
    }

    /// Cache positions and slots of the rows (the validation of `forward_backend_inner`).
    fn step_meta(&self, lengths: &[i64], tables: &[i64]) -> Result<(Vec<usize>, Vec<usize>), String> {
        let max_position = self.max_position();
        let mut positions = Vec::with_capacity(lengths.len());
        let mut slots = Vec::with_capacity(lengths.len());
        for (r, &length) in lengths.iter().enumerate() {
            if length <= 0 || length as usize > max_position {
                return Err("invalid Rust decoder position".into());
            }
            let table = &tables[r * self.stride..(r + 1) * self.stride];
            let position = length as usize - 1;
            let used = (length as usize).div_ceil(self.block_size);
            let current = position / self.block_size;
            if used > self.stride || current >= self.stride {
                return Err("invalid Rust decoder KV block".into());
            }
            for &block in table[..used].iter().chain(&table[current..=current]) {
                if block < 0 || block as usize >= self.pool_blocks {
                    return Err("invalid Rust decoder KV block".into());
                }
            }
            positions.push(position);
            slots.push(table[current] as usize * self.block_size + position % self.block_size);
        }
        Ok((positions, slots))
    }

    /// The embedding rows of `ids` (rows x hidden values). A prompt chunk dequantizes its rows on all cores: this runs before the first kernel is
    /// queued, so the device waits for it (`FLLM_PREFILL_PAR_EMBED=0` keeps the single-threaded loop).
    /// Token embeddings of LongCat-Flash-Lite: the table row plus the projected hashed n-gram rows, divided by `1 + split * (neighbor - 1)`. The hash reads the
    /// previous tokens of the sequence (the store keeps the last `neighbor - 1`); an end-of-sequence token cuts the context.
    fn ngram_embed(&self, ids: &[i64], tables: &[i64], lengths: &[i64]) -> Result<Vec<f32>, String> {
        let (Some(ng), Some(nc)) = (self.ngram.as_deref(), self.cfg.longcat_ngram.as_ref()) else {
            return Err("n-gram embeddings are not loaded".into());
        };
        let hidden = self.cfg.hidden;
        let (n, k, eos) = (nc.neighbor, nc.split, nc.eos);
        let mut out = vec![0.0f32; ids.len() * hidden];
        for (r, &id) in ids.iter().enumerate() {
            if id < 0 || id as usize >= self.embedding.rows {
                return Err(format!("token id {id} out of embedding vocabulary range"));
            }
            out[r * hidden..(r + 1) * hidden].copy_from_slice(&self.embedding.row(id as usize)?);
        }
        let mut wanted: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ng.tables.len()];
        let mut store = self.ngram_store.lock().map_err(|_| "state lock poisoned")?;
        for (start, end, first, position) in self.q4_runs(tables, lengths) {
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store.map.iter().min_by_key(|(_, v)| v.0).map(|(key, _)| *key) {
                    store.map.remove(&oldest);
                }
            }
            let entry = store.map.entry(first).or_insert((clock, 0, Vec::new()));
            if position == 0 {
                *entry = (clock, 0, Vec::new());
            }
            if entry.1 != position {
                return Err(format!("n-gram state out of sync (holds {} tokens, got position {position})", entry.1));
            }
            entry.0 = clock;
            let mut tokens = entry.2.clone();
            let base = tokens.len();
            tokens.extend_from_slice(&ids[start..end]);
            for t in 0..end - start {
                let at = base + t;
                let shifted = |s: usize| if at >= s && !tokens[at - s..at].contains(&eos) { tokens[at - s] } else { 0 };
                for order in 2..=n {
                    for j in 0..k {
                        let index = (order - 2) * k + j;
                        let mut v = tokens[at];
                        for kk in 2..=order {
                            v += shifted(kk - 1) * ng.mods[index][kk - 2];
                        }
                        wanted[index].push((start + t, v.rem_euclid(ng.rows[index]) as usize));
                    }
                }
            }
            entry.1 += end - start;
            entry.2 = tokens[tokens.len().saturating_sub(n - 1)..].to_vec();
        }
        // one projection per table over all the rows of the batch instead of one per token
        for (index, rows) in wanted.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let table = &ng.tables[index];
            let mut gathered = Vec::with_capacity(rows.len() * table.cols);
            for &(_, id) in rows {
                gathered.extend_from_slice(&table.row(id)?);
            }
            let projected = ng.projs[index].forward(&gathered)?;
            for (&(r, _), values) in rows.iter().zip(projected.chunks_exact(hidden)) {
                out[r * hidden..(r + 1) * hidden].iter_mut().zip(values).for_each(|(a, b)| *a += b);
            }
        }
        let scale = 1.0 / (1 + k * (n - 1)) as f32;
        out.iter_mut().for_each(|v| *v *= scale);
        Ok(out)
    }

    fn embed_rows(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden;
        static PARALLEL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let parallel = *PARALLEL.get_or_init(|| std::env::var("FLLM_PREFILL_PAR_EMBED").map_or(true, |v| v != "0"));
        if !parallel || ids.len() < 64 {
            let mut out = Vec::with_capacity(ids.len() * hidden);
            for &id in ids {
                out.extend_from_slice(&self.embedding.row(id as usize)?);
            }
            return Ok(out);
        }
        let mut out = vec![0.0f32; ids.len() * hidden];
        out.par_chunks_mut(hidden).zip(ids.par_iter()).try_for_each(|(dst, &id)| -> Result<(), String> {
            let row = self.embedding.row(id as usize)?;
            if row.len() != dst.len() {
                return Err("embedding row width differs from the hidden size".into());
            }
            dst.copy_from_slice(&row);
            Ok(())
        })?;
        Ok(out)
    }

    /// Embeddings of the tokens on the host (what `forward_backend_inner` uploads as the first residual stream).
    fn embed_host(&self, ids: &[i64], positions: &[usize]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let mut host_x = Vec::with_capacity(ids.len() * hidden);
        for &id in ids {
            host_x.extend_from_slice(&self.embedding.row(id as usize)?);
        }
        if cfg.embedding_scale != 1.0 {
            for v in &mut host_x {
                *v *= cfg.embedding_scale;
            }
        }
        self.input_affine(&mut host_x);
        if let Some(table) = &self.position_table {
            let table_rows = table.len() / hidden;
            for (r, &pos) in positions.iter().enumerate() {
                let idx = pos + cfg.position_offset;
                if idx >= table_rows {
                    return Err("position is beyond the learned position embeddings".into());
                }
                for (v, p) in host_x[r * hidden..(r + 1) * hidden].iter_mut().zip(&table[idx * hidden..(idx + 1) * hidden]) {
                    *v += p;
                }
            }
        }
        if let Some(norm) = &self.embd_norm {
            self.norm(&mut host_x, norm);
        }
        if cfg.embedding_norm {
            rms(&mut host_x, &vec![1.0; hidden], cfg.eps);
        }
        Ok(host_x)
    }

    /// A decode-only step (one token per row, no images, no hidden-state capture) of a dense model as a CUDA graph. Returns `None`
    /// when the step has to take the ordinary path.
    fn try_graph_decode(
        &self,
        ids: &[i64],
        lengths: &[i64],
        tables: &[i64],
        logit_rows: &[usize],
        embeddings: bool,
        overrides: &[(usize, Vec<f32>)],
    ) -> Result<Option<Vec<f32>>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let rows = ids.len();
        let stride = self.stride;
        if embeddings
            || self.kv_resident_on()
            || !overrides.is_empty()
            || self.mtp.is_some()
            || rows == 0
            || rows > graph_max_rows()
            || lengths.len() != rows
            || tables.len() != rows * stride
            || logit_rows.len() != rows
            || logit_rows.iter().enumerate().any(|(i, &r)| i != r)
            || self.pool_blocks < 2
            || self.graph_failed.load(Relaxed)
            || graph_switch() == GraphSwitch::Off
            || ids.iter().any(|&id| id < 0 || id as usize >= self.embedding.rows)
        {
            return Ok(None);
        }
        if !*self.graph_ok.get_or_init(|| {
            let ok = self.graph_eligible();
            let has_pool = self.backend_weights.as_ref().is_some_and(|w| w.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.slots.is_some())));
            let why = if has_pool && !ok {
                "off while a hot-expert slot pool exists (promotions upload and rewrite tables between steps)"
            } else if graph_switch() == GraphSwitch::On {
                "FLLM_CUDA_GRAPH=1 asked for them, but the model or the device is not supported"
            } else {
                "model or device not supported"
            };
            eprintln!(
                "[fllm-rs] CUDA graphs for decode steps: {} (FLLM_CUDA_GRAPH=0 switches them off)",
                if ok { "on" } else { why }
            );
            ok
        }) {
            return Ok(None);
        }
        // consecutive rows of one sequence are served by the prompt kernels: not a plain decode step
        for r in 1..rows {
            if lengths[r] == lengths[r - 1] + 1 && tables[r * stride..(r + 1) * stride] == tables[(r - 1) * stride..r * stride] {
                return Ok(None);
            }
        }
        let bucket = GRAPH_BUCKETS.iter().copied().find(|&b| b >= rows).unwrap_or(rows);
        // rows added to fill the bucket: token 0, length 1, a table of the reserved last block of the KV pool
        let null_block = (self.pool_blocks - 1) as i64;
        let mut ids_p = ids.to_vec();
        ids_p.resize(bucket, 0);
        let mut lengths_p = lengths.to_vec();
        lengths_p.resize(bucket, 1);
        let mut tables_p = tables.to_vec();
        tables_p.resize(bucket * stride, null_block);
        let (positions, slots) = self.step_meta(&lengths_p, &tables_p)?;
        // a step launched ahead of this call is the answer when it computed exactly what is asked for; any other one is thrown away before anything else
        // touches the device
        let wanted = Self::requested_kind(rows);
        let matched = self.take_ahead_match(bucket, ids, lengths, tables, wanted.as_ref())?;

        let mut graphs = self.graphs.lock().map_err(|_| "graph table lock poisoned")?;
        if let std::collections::hash_map::Entry::Vacant(slot) = graphs.entry(bucket) {
            match self.capture_graph(bucket, &ids_p, &lengths_p, &tables_p) {
                Ok(graph) => {
                    eprintln!("[fllm-rs] CUDA graph recorded for {bucket} rows");
                    slot.insert(graph);
                }
                Err(e) => {
                    eprintln!("[fllm-rs] CUDA graph capture failed, decode steps run without graphs: {e}");
                    self.graph_failed.store(true, Relaxed);
                    return Ok(None);
                }
            }
        }
        let graph = graphs.get(&bucket).ok_or("graph disappeared")?;
        let cfg = &self.cfg;
        let err = |e: crate::backend::BackendError| e.to_string();
        let mut stream = self
            .backend_stream
            .as_ref()
            .ok_or("accelerator backend is not initialised")?
            .lock()
            .map_err(|_| "accelerator stream lock poisoned")?;
        // the recorded step ends with the device logit transform when the stream has it (see forward_backend_inner)
        let capped = (cfg.logit_scale != 1.0 || cfg.logit_softcap.is_some()) && stream.supports_logit_cap();
        let sample_ok = capped || (cfg.logit_scale == 1.0 && cfg.logit_softcap.is_none());
        let greedy_ok = capped || (cfg.logit_scale > 0.0 && cfg.logit_softcap.is_none());
        let async_kind = wanted.filter(|kind| match kind {
            AheadKind::Greedy => greedy_ok,
            AheadKind::Sample(job) => sample_ok && job.batch().validate(cfg.vocab).is_ok(),
        });
        if let Some(kind) = async_kind {
            if graph.ple_in.is_none() && async_scheduling_enabled() && stream.async_launches() {
                if let Some(embed) = self.ahead_embed(&mut **stream) {
                    let launch = AsyncLaunch { bucket, rows, lengths, tables, ids_p: &ids_p, lengths_p: &lengths_p, tables_p: &tables_p, positions: &positions };
                    let out = self.decode_async(&mut **stream, graph, embed, matched, kind, &launch)?;
                    if out.is_none() {
                        // a scratch buffer was reallocated since the capture: record this size again on the next step
                        drop(stream);
                        graphs.remove(&bucket);
                    }
                    return Ok(out);
                }
            }
        }
        if let Some(step) = matched {
            self.discard_ahead(step)?;
        }
        let host_x = self.embed_host(&ids_p, &positions)?;
        let mut x_in = graph.x_in.clone();
        stream.upload_activations(&mut x_in, &host_x).map_err(err)?;
        if let Some(ple_in) = graph.ple_in.as_ref() {
            let host = self.ple_identity(&ids_p)?.ok_or("per-layer inputs without a table")?;
            let mut buf = ple_in.clone();
            stream.upload(&mut buf, cast_f32_to_u8(&host)).map_err(err)?;
        }
        let conv_prep = if graph.has_shortconv {
            self.shortconv_graph_prep(&**stream, &tables_p, &lengths_p)?
        } else {
            None
        };
        let mut pos_stack = [0i32; 256];
        let mut slot_stack = [0i32; 256];
        let (pos32_heap, slot32_heap);
        let (pos_i32, slot_i32): (&[i32], &[i32]) = if positions.len() <= pos_stack.len() {
            for (dst, &p) in pos_stack.iter_mut().zip(&positions) {
                *dst = p as i32;
            }
            for (dst, &s) in slot_stack.iter_mut().zip(&slots) {
                *dst = s as i32;
            }
            (&pos_stack[..positions.len()], &slot_stack[..slots.len()])
        } else {
            pos32_heap = positions.iter().map(|&p| p as i32).collect::<Vec<_>>();
            slot32_heap = slots.iter().map(|&p| p as i32).collect::<Vec<_>>();
            (&pos32_heap, &slot32_heap)
        };
        let ink2 = self.ink2_device && self.backend_weights.as_ref().is_some_and(|w| w.ink2.is_some());
        for (array, data) in [
            cast_i32_to_u8(pos_i32),
            cast_i32_to_u8(slot_i32),
            cast_i64_to_u8(&tables_p),
            cast_i64_to_u8(&lengths_p),
        ]
        .into_iter()
        .enumerate()
        {
            if ink2 && array == 0 {
                continue;
            }
            stream.graph_set(graph.id, array, data).map_err(err)?;
        }
        if let Some((_, ref conv_bytes)) = conv_prep {
            stream.graph_set(graph.id, 4, conv_bytes).map_err(err)?;
        }
        if !stream.graph_launch(graph.id).map_err(err)? {
            // a scratch buffer was reallocated since the capture: record this size again on the next step
            drop(stream);
            graphs.remove(&bucket);
            return Ok(None);
        }
        if let Some((conv_count, _)) = conv_prep {
            self.shortconv_graph_commit(conv_count, &tables_p, &lengths_p)?;
        }
        if sample_ok && run_device_sample(&mut **stream, &graph.head_out, cfg.vocab, rows) {
            GREEDY_IDS_REQUEST.store(false, Relaxed);
            return Ok(Some(Vec::new()));
        }
        if GREEDY_IDS_REQUEST.load(Relaxed) && greedy_ok {
            if let Ok(mut picked) = stream.argmax_rows(&graph.head_out, bucket, cfg.vocab) {
                picked.truncate(rows);
                *GREEDY_IDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(picked);
                GREEDY_IDS_REQUEST.store(false, Relaxed);
                return Ok(Some(Vec::new()));
            }
        }
        let mut logits = vec![0.0f32; bucket * cfg.vocab];
        stream.download(cast_f32_to_u8_mut(&mut logits), &graph.head_out).map_err(err)?;
        logits.truncate(rows * cfg.vocab);
        if !capped && cfg.logit_scale != 1.0 {
            for l in &mut logits {
                *l *= cfg.logit_scale;
            }
        }
        if let Some(cap) = cfg.logit_softcap.filter(|_| !capped) {
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(Some(logits))
    }

    /// The width block tables can be packed to for this batch: the blocks of its longest row (`None`: keep the tables as they are, because the batch is
    /// small, the step is recorded as a graph with fixed arrays, or a layer reads the tables with the full stride - host layers, recurrent and sparse
    /// attention layers, the layer check).
    fn compact_stride(&self, rows: usize, lengths: &[i64], tstride: usize, graph: &GraphMode<'_>) -> Option<usize> {
        if !matches!(graph, GraphMode::Off)
            || rows * tstride < COMPACT_TABLE_ENTRIES
            || !self.narrow_tables_ok()
            || std::env::var_os("FLLM_COMPACT_TABLES").is_some_and(|v| matches!(v.to_str(), Some("0" | "off" | "false")))
        {
            return None;
        }
        let eff = lengths.iter().map(|&l| (l.max(1) as usize).div_ceil(self.block_size)).max()?.max(1);
        (eff < tstride).then_some(eff)
    }

    /// What the runtime asked the next decode step to return: the rows of a sampler job (if they are this step's rows) or greedy ids.
    fn requested_kind(rows: usize) -> Option<AheadKind> {
        if let Some(job) = SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            return (job.rows.len() == rows).then(|| AheadKind::Sample(job.clone()));
        }
        GREEDY_IDS_REQUEST.load(std::sync::atomic::Ordering::Relaxed).then_some(AheadKind::Greedy)
    }

    /// The step launched ahead of time, if there is one and it answers this call; otherwise it is waited for and dropped. The token embedding for the
    /// device (the ids of the previous step feed the next one there), if this model and device allow it.
    fn take_ahead_match(&self, bucket: usize, ids: &[i64], lengths: &[i64], tables: &[i64], kind: Option<&AheadKind>) -> Result<Option<AheadStep>, String> {
        let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned")?;
        let Some(mut step) = ahead.step.take() else { return Ok(None) };
        if step.answers((self.stride, self.block_size, self.cfg.vocab), bucket, ids, lengths, tables, kind) {
            if let Some(rb) = step.conv_rollback.take() {
                for entry in rb.entries {
                    ahead.conv_pool.push(entry.buf);
                }
            }
            return Ok(Some(step));
        }
        drop(ahead);
        self.discard_ahead(step)?;
        Ok(None)
    }

    /// Wait for a step launched ahead of time and drop its result. Its writes to the KV cache are harmless: they go to the slot after the last token of
    /// the sequences, which is not read before the sequence's own next step writes it again, and stream order puts them before everything launched later.
    fn discard_ahead(&self, mut step: AheadStep) -> Result<(), String> {
        AHEAD_DISCARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rb = step.conv_rollback.take();
        let Some(stream_arc) = self.backend_stream.as_ref() else { return Ok(()) };
        let mut stream = stream_arc.lock().map_err(|_| "accelerator stream lock poisoned")?;
        stream.async_discard(step.slot).map_err(|e| e.to_string())?;
        if let Some(mut rb) = rb {
            {
                let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
                for entry in &rb.entries {
                    if let Some(seq) = store.map.get_mut(&entry.first) {
                        stream.copy_buffer(&mut seq.buf, &entry.buf).map_err(|e| e.to_string())?;
                        let n = rb.conv_count.min(seq.lens.len()).min(entry.lens.len());
                        seq.lens[..n].copy_from_slice(&entry.lens[..n]);
                    }
                }
            }
            let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned")?;
            for entry in rb.entries.drain(..) {
                ahead.conv_pool.push(entry.buf);
            }
        }
        Ok(())
    }

    fn drain_ahead(&self) -> Result<(), String> {
        let step = self.ahead.lock().map_err(|_| "ahead lock poisoned")?.step.take();
        match step {
            Some(step) => self.discard_ahead(step),
            None => Ok(()),
        }
    }

    /// The device copy of the token embedding for steps launched ahead of time; `None` (with the reason printed once) for models whose embedding is
    /// quantized, scaled by position tables or normalized, split over ranks, or that add per-layer inputs.
    fn ahead_embed(&self, stream: &mut dyn crate::backend::Stream) -> Option<&AheadEmbed> {
        self.ahead_embed
            .get_or_init(|| {
                let cfg = &self.cfg;
                let emb = &self.embedding;
                let width = match emb.kind {
                    0 => 4,
                    1 | 30 => 2,
                    _ => 0,
                };
                let why = if width == 0 {
                    Some("the token embedding is not F32, F16 or BF16")
                } else if self.par.is_some() || emb.first_row != 0 || emb.held != emb.rows {
                    Some("the embedding is split over ranks")
                } else if emb.cols != cfg.hidden || emb.row_bytes != cfg.hidden * width || emb.data.len() != emb.rows * emb.row_bytes {
                    Some("the embedding rows are not plain")
                } else if self.position_table.is_some() || self.zaya_input.is_some() || self.embd_norm.is_some() || cfg.embedding_norm || self.ple.is_some() || self.altup.is_some() {
                    Some("the model adds to or normalizes the embedding")
                } else {
                    None
                };
                if let Some(why) = why {
                    eprintln!("[fllm-rs] asynchronous decode scheduling: off ({why})");
                    return None;
                }
                let mut upload = || -> Result<crate::backend::DeviceBuffer, String> {
                    let backend = self.backend.as_ref().ok_or("no backend")?;
                    let mut table = backend.allocate_buffer(emb.data.len()).map_err(|e| e.to_string())?;
                    stream.upload(&mut table, &emb.data[..]).map_err(|e| e.to_string())?;
                    Ok(table)
                };
                match upload() {
                    Ok(table) => {
                        eprintln!(
                            "[fllm-rs] token embedding of {} MiB on the device (asynchronous decode scheduling and prompt chunks use it; FLLM_ASYNC_SCHEDULING=0 and FLLM_PREFILL_DEVICE_EMBED=0 switch them off)",
                            emb.data.len() >> 20
                        );
                        Some(AheadEmbed { table, kind: emb.kind, scale: cfg.embedding_scale })
                    }
                    Err(e) => {
                        eprintln!("[fllm-rs] asynchronous decode scheduling: off (the embedding does not fit on the device: {e})");
                        None
                    }
                }
            })
            .as_ref()
    }

    fn restore_conv_rollback(&self, stream: &mut dyn crate::backend::Stream, rb: &mut ConvRollback) -> Result<(), String> {
        {
            let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
            for entry in &rb.entries {
                if let Some(seq) = store.map.get_mut(&entry.first) {
                    stream.copy_buffer(&mut seq.buf, &entry.buf).map_err(|e| e.to_string())?;
                    let n = rb.conv_count.min(seq.lens.len()).min(entry.lens.len());
                    seq.lens[..n].copy_from_slice(&entry.lens[..n]);
                }
            }
        }
        let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned")?;
        for entry in rb.entries.drain(..) {
            ahead.conv_pool.push(entry.buf);
        }
        Ok(())
    }

    /// Enqueue one recorded decode step and the answer to the request: the staged arrays, the input (host embedding rows, or the embedding of the ids
    /// the last launch sampled), the graph, and the argmax / sampler with the copy of its result to pinned slot `slot`. `Ok((false, None))`: a scratch buffer
    /// was reallocated since the capture and the graph has to be recorded again (nothing was launched).
    #[allow(clippy::too_many_arguments)]
    fn launch_decode_step(
        &self,
        stream: &mut dyn crate::backend::Stream,
        graph: &DecodeGraph,
        input: StepInput<'_>,
        bucket: usize,
        rows: usize,
        lengths_p: &[i64],
        tables_p: &[i64],
        kind: &AheadKind,
        slot: usize,
        ahead: bool,
    ) -> Result<(bool, Option<ConvRollback>), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let (positions, slots) = self.step_meta(lengths_p, tables_p)?;
        let conv_prep = if graph.has_shortconv {
            self.shortconv_graph_prep(stream, tables_p, lengths_p)?
        } else {
            None
        };
        let mut conv_rollback = if ahead {
            if let Some((conv_count, _)) = &conv_prep {
                let conv_count = *conv_count;
                let mut pool_reuse = std::mem::take(&mut self.ahead.lock().map_err(|_| "ahead lock poisoned")?.conv_pool);
                let mut entries = Vec::with_capacity(rows);
                let mut snap_err = None;
                {
                    let store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
                    for r in 0..rows {
                        let first = tables_p[r * self.stride];
                        if let Some(seq) = store.map.get(&first) {
                            let need = seq.buf.size;
                            let pos = pool_reuse.iter().rposition(|b| b.size >= need);
                            let mut buf = match pos {
                                Some(idx) => pool_reuse.swap_remove(idx),
                                None => match self.backend.as_ref().ok_or("no backend")?.allocate_buffer(need) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        snap_err = Some(e.to_string());
                                        break;
                                    }
                                },
                            };
                            if let Err(e) = stream.copy_buffer(&mut buf, &seq.buf) {
                                pool_reuse.push(buf);
                                snap_err = Some(e.to_string());
                                break;
                            }
                            entries.push(ConvRollbackEntry { first, buf, lens: seq.lens[..conv_count].to_vec() });
                        }
                    }
                }
                if !pool_reuse.is_empty() {
                    self.ahead.lock().map_err(|_| "ahead lock poisoned")?.conv_pool.extend(pool_reuse);
                }
                if let Some(e) = snap_err {
                    let mut ahead_guard = self.ahead.lock().map_err(|_| "ahead lock poisoned")?;
                    for entry in entries {
                        ahead_guard.conv_pool.push(entry.buf);
                    }
                    return Err(e);
                }
                Some(ConvRollback { conv_count, entries })
            } else {
                None
            }
        } else {
            None
        };
        let mut x_in = graph.x_in.clone();
        match input {
            StepInput::Host(x) => stream.upload_activations(&mut x_in, x).map_err(err)?,
            StepInput::Device(embed) => stream
                .embed_gather_sampled(&embed.table, embed.kind, &mut x_in, rows, bucket, self.cfg.hidden, embed.scale)
                .map_err(err)?,
        }
        let mut pos_stack = [0i32; 256];
        let mut slot_stack = [0i32; 256];
        let (pos32_heap, slot32_heap);
        let (pos_i32, slot_i32): (&[i32], &[i32]) = if positions.len() <= pos_stack.len() {
            for (dst, &p) in pos_stack.iter_mut().zip(&positions) {
                *dst = p as i32;
            }
            for (dst, &s) in slot_stack.iter_mut().zip(&slots) {
                *dst = s as i32;
            }
            (&pos_stack[..positions.len()], &slot_stack[..slots.len()])
        } else {
            pos32_heap = positions.iter().map(|&p| p as i32).collect::<Vec<_>>();
            slot32_heap = slots.iter().map(|&p| p as i32).collect::<Vec<_>>();
            (&pos32_heap, &slot32_heap)
        };
        let ink2 = self.ink2_device && self.backend_weights.as_ref().is_some_and(|w| w.ink2.is_some());
        for (array, data) in [
            cast_i32_to_u8(pos_i32),
            cast_i32_to_u8(slot_i32),
            cast_i64_to_u8(tables_p),
            cast_i64_to_u8(lengths_p),
        ]
        .into_iter()
        .enumerate()
        {
            if ink2 && array == 0 {
                continue;
            }
            stream.graph_set(graph.id, array, data).map_err(err)?;
        }
        if let Some((_, ref conv_bytes)) = conv_prep {
            stream.graph_set(graph.id, 4, conv_bytes).map_err(err)?;
        }
        if !stream.graph_launch(graph.id).map_err(err)? {
            if let Some(mut rb) = conv_rollback.take() {
                let mut ahead_guard = self.ahead.lock().map_err(|_| "ahead lock poisoned")?;
                for entry in rb.entries.drain(..) {
                    ahead_guard.conv_pool.push(entry.buf);
                }
            }
            return Ok((false, None));
        }
        if let Some((conv_count, _)) = conv_prep {
            self.shortconv_graph_commit(conv_count, tables_p, lengths_p)?;
        }
        // a launch ahead of time must not grow the sampler's buffers (that waits for the stream and frees the buffer the ids it reads are in)
        let launched = match kind {
            AheadKind::Greedy => stream.argmax_rows_async(&graph.head_out, bucket, self.cfg.vocab, slot, !ahead),
            AheadKind::Sample(job) => stream.sample_rows_async(&graph.head_out, self.cfg.vocab, &job.batch(), slot, !ahead, ahead && job.append_last),
        }
        .map_err(err)?;
        if !launched {
            if let Some(mut rb) = conv_rollback.take() {
                self.restore_conv_rollback(stream, &mut rb)?;
            }
            return Ok((false, None));
        }
        Ok((true, conv_rollback))
    }

    /// A decode step with the answer produced on the device and the next step already queued behind it: the step of this call is the one launched ahead
    /// when there is one, otherwise it is launched now; then the step after it (`AHEAD_REQUEST`) is launched, reading the ids the sampler of this one
    /// writes on the device, and only then does the call wait for its own result. The host work of the runtime between two calls (post-processing,
    /// scheduling, the embedding rows, the staging copies and the 0.6 ms of the graph launch) then overlaps the execution of the next step.
    /// `Ok(None)`: the graph has to be recorded again.
    fn decode_async(
        &self,
        stream: &mut dyn crate::backend::Stream,
        graph: &DecodeGraph,
        embed: &AheadEmbed,
        matched: Option<AheadStep>,
        kind: AheadKind,
        launch: &AsyncLaunch<'_>,
    ) -> Result<Option<Vec<f32>>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let err = |e: crate::backend::BackendError| e.to_string();
        let AsyncLaunch { bucket, rows, lengths_p, tables_p, .. } = *launch;
        let slot = if let Some(step) = &matched {
            AHEAD_HITS.fetch_add(1, Relaxed);
            step.slot
        } else {
            let host_x = self.embed_host(launch.ids_p, launch.positions)?;
            if !self.launch_decode_step(stream, graph, StepInput::Host(&host_x), bucket, rows, lengths_p, tables_p, &kind, 0, false)?.0 {
                return Ok(None);
            }
            0
        };
        let request = AHEAD_REQUEST.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        let next = request.filter(|r| std::mem::discriminant(r) == std::mem::discriminant(&kind)).and_then(|r| self.launch_ahead(stream, graph, embed, launch, r, 1 - slot));
        // registered at once, so that a failure while waiting for this step leaves nothing behind that nobody collects (the next call drops it: the ids
        // it was fed with are unknown)
        let launched_ahead = next.is_some();
        self.ahead.lock().map_err(|_| "ahead lock poisoned")?.step = next;
        let sampled: Vec<i64> = match &kind {
            AheadKind::Greedy => {
                let mut picked = stream.async_collect(slot, bucket, 0, &[]).map_err(err)?.ids;
                picked.truncate(rows);
                let sampled = picked.iter().map(|&v| i64::from(v)).collect();
                *GREEDY_IDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(picked);
                GREEDY_IDS_REQUEST.store(false, Relaxed);
                sampled
            }
            AheadKind::Sample(job) => {
                let out = stream.async_collect(slot, rows, job.top_stride, &job.rows).map_err(err)?;
                let sampled = out.ids.iter().map(|&v| i64::from(v)).collect();
                *SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                *SAMPLE_RESULT.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
                sampled
            }
        };
        if launched_ahead {
            if let Some(step) = self.ahead.lock().map_err(|_| "ahead lock poisoned")?.step.as_mut() {
                step.ids = Some(sampled);
            }
        }
        Ok(Some(Vec::new()))
    }

    /// Launch the step after the one just launched, on the assumption that every sequence goes on with the token that step samples: one position further,
    /// the same block tables, the ids fed from the device. The position lies in the block the current one writes to or in one the table already holds
    /// for the growth of the sequence (`step_meta` finds out: a table entry of -1 is no block); neither is shared. `None` when that does not hold or the
    /// launch is not possible.
    fn launch_ahead(
        &self,
        stream: &mut dyn crate::backend::Stream,
        graph: &DecodeGraph,
        embed: &AheadEmbed,
        launch: &AsyncLaunch<'_>,
        kind: AheadKind,
        slot: usize,
    ) -> Option<AheadStep> {
        let AsyncLaunch { bucket, rows, lengths, tables, lengths_p, tables_p, .. } = *launch;
        if lengths.iter().any(|&l| l <= 0) {
            return None;
        }
        let mut next_p = lengths_p.to_vec();
        for l in &mut next_p[..rows] {
            *l += 1;
        }
        self.step_meta(&next_p, tables_p).ok()?;
        match self.launch_decode_step(stream, graph, StepInput::Device(embed), bucket, rows, &next_p, tables_p, &kind, slot, true) {
            Ok((true, conv_rollback)) => {
                AHEAD_LAUNCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(AheadStep { bucket, lengths: next_p[..rows].to_vec(), tables: tables.to_vec(), kind, slot, ids: None, conv_rollback })
            }
            Ok((false, _)) => None,
            Err(e) => {
                eprintln!("[fllm-rs] asynchronous decode scheduling stopped, steps run one after the other from here: {e}");
                AHEAD_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
                None
            }
        }
    }

    /// Record the decode step of `bucket` rows: one ordinary pass first (it sizes every lazily grown scratch buffer and creates the
    /// device tables), then the recorded pass.
    fn capture_graph(&self, bucket: usize, ids: &[i64], lengths: &[i64], tables: &[i64]) -> Result<DecodeGraph, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let err = |e: crate::backend::BackendError| e.to_string();
        let conv_count = if self.ink2_device {
            self.cfg.layers
        } else {
            self.layers.iter().filter(|l| matches!(l.attn, Attn::ShortConv(_))).count()
        };
        let has_shortconv = (conv_count > 0 && self.cfg.shortconv.is_some()) || self.ink2_device;
        let null_block = (self.pool_blocks - 1) as i64;
        let cap_lengths_vec;
        let cap_tables_vec;
        let (cap_lengths, cap_tables) = if has_shortconv {
            cap_lengths_vec = vec![1i64; bucket];
            cap_tables_vec = vec![null_block; bucket * self.stride];
            (&cap_lengths_vec[..], &cap_tables_vec[..])
        } else {
            (lengths, tables)
        };
        let hidden = self.cfg.hidden;
        let x_in = self
            .backend_scratch
            .as_ref()
            .ok_or("accelerator backend is not initialised")?
            .lock()
            .map_err(|_| "accelerator scratch lock poisoned")?
            .acquire(bucket * hidden * 4)
            .map_err(err)?;
        let ple_in = match self.ple.as_ref() {
            Some(global) => Some(
                self.backend_scratch
                    .as_ref()
                    .ok_or("accelerator backend is not initialised")?
                    .lock()
                    .map_err(|_| "accelerator scratch lock poisoned")?
                    .acquire(bucket * self.cfg.layers * global.dim * 4)
                    .map_err(err)?,
            ),
            None => None,
        };
        let logit_rows: Vec<usize> = (0..bucket).collect();
        // the request for greedy ids belongs to the real step, not to these passes
        let requested = GREEDY_IDS_REQUEST.swap(false, Relaxed);
        // so does the device sampling job
        let sample_job = SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        let result = (|| {
            self.forward_backend_inner(ids, cap_lengths, cap_tables, &mut [], &mut [], &logit_rows, false, &[], None, GraphMode::Off)?;
            let id = bucket;
            let conv_bytes = if has_shortconv { bucket * 24 } else { 0 };
            let sizes = [bucket * 4, bucket * 4, bucket * self.stride * 8, bucket * 8, conv_bytes];
            {
                let mut stream = self.backend_stream.as_ref().ok_or("no stream")?.lock().map_err(|_| "stream lock poisoned")?;
                stream.graph_begin(id, sizes, self.stride * self.block_size).map_err(|e| e.to_string())?;
            }
            let mut io = GraphIo { x_in: x_in.clone(), ple_in: ple_in.clone(), head_out: None };
            let run = self.forward_backend_inner(ids, cap_lengths, cap_tables, &mut [], &mut [], &logit_rows, false, &[], None, GraphMode::Capture(&mut io));
            {
                let mut stream = self.backend_stream.as_ref().ok_or("no stream")?.lock().map_err(|_| "stream lock poisoned")?;
                stream.graph_end(id, run.is_err()).map_err(|e| e.to_string())?;
            }
            run?;
            let head_out = io.head_out.ok_or("the recorded step produced no logits")?;
            Ok::<DecodeGraph, String>(DecodeGraph { id, x_in: x_in.clone(), ple_in: ple_in.clone(), head_out, has_shortconv })
        })();
        GREEDY_IDS_REQUEST.store(requested, Relaxed);
        *SAMPLE_JOB.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = sample_job;
        result
    }

    fn shortconv_graph_prep(
        &self,
        stream: &dyn crate::backend::Stream,
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Option<(usize, Vec<u8>)>, String> {
        let (conv_count, layer_bytes) = if self.ink2_device {
            (self.cfg.layers, self.ink2_layer_bytes())
        } else {
            let Some(sc) = self.cfg.shortconv.as_ref() else {
                return Ok(None);
            };
            let conv_count = self.layers.iter().filter(|l| matches!(l.attn, Attn::ShortConv(_))).count();
            if conv_count == 0 {
                return Ok(None);
            }
            (conv_count, (self.cfg.hidden * (sc.kernel - 1) * 4).next_multiple_of(256))
        };
        let plan = self.state_plan(conv_count, layer_bytes, tables, lengths)?;
        if plan.len() != lengths.len() || plan.iter().any(|p| p.n != 1) {
            return Err("shortconv CUDA graph requires one-token steps".into());
        }
        let store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
        let mut bytes = Vec::with_capacity(plan.len() * 24);
        for p in &plan {
            let seq = store.map.get(&p.first).ok_or("recurrent state vanished")?;
            let reset = p.position == 0;
            if !reset {
                for &len in &seq.lens[..conv_count] {
                    if len != p.position {
                        return Err(format!(
                            "recurrent state out of sync (holds {} tokens, got position {})",
                            len, p.position
                        ));
                    }
                }
            }
            let addr = stream.buffer_device_addr(&p.buf).ok_or("backend missing buffer device address")?;
            bytes.extend_from_slice(&addr.to_ne_bytes());
            bytes.extend_from_slice(&(p.start as i32).to_ne_bytes());
            if self.ink2_device {
                bytes.extend_from_slice(&0i32.to_ne_bytes());
                bytes.extend_from_slice(&(p.n as i32).to_ne_bytes());
                bytes.extend_from_slice(&i32::from(reset).to_ne_bytes());
            } else {
                bytes.extend_from_slice(&(p.n as i32).to_ne_bytes());
                bytes.extend_from_slice(&i32::from(reset).to_ne_bytes());
                bytes.extend_from_slice(&0i32.to_ne_bytes());
            }
        }
        Ok(Some((conv_count, bytes)))
    }

    fn shortconv_graph_commit(&self, conv_count: usize, tables: &[i64], lengths: &[i64]) -> Result<(), String> {
        let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
        for (r, &len) in lengths.iter().enumerate() {
            let first = tables[r * self.stride];
            if let Some(seq) = store.map.get_mut(&first) {
                if len == 1 {
                    for l in &mut seq.lens[..conv_count] {
                        *l = 1;
                    }
                } else {
                    for l in &mut seq.lens[..conv_count] {
                        *l += 1;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Debug aid (`FLLM_DUMP_LAYERS=dir`): appends the hidden state after the attention branch and
/// after the FFN branch of every host layer, and the projection results and attention output of
/// each layer, to `dir/l<layer>_<tag>.f32` (raw little-endian f32). `scripts/cmpdump.py` compares
/// two such directories (two tiers, thread counts or kernel variants).
/// `FLLM_DUMP_LAYERS`: the device buffer `buf` (`floats` values) next to the host dumps of the same tag.
fn dump_device(stream: &mut dyn crate::backend::Stream, tag: &str, layer: usize, buf: &crate::backend::DeviceBuffer, floats: usize) {
    if std::env::var_os("FLLM_DUMP_LAYERS").is_none() || buf.size < floats * 4 {
        return;
    }
    let mut host = vec![0.0f32; floats];
    if stream.download(cast_f32_to_u8_mut(&mut host), buf).is_ok() {
        dump_layer(tag, layer, &host);
    }
}

fn dump_layer(tag: &str, layer: usize, x: &[f32]) {
    use std::io::Write;
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("FLLM_DUMP_LAYERS").map(Into::into)) else {
        return;
    };
    let path = dir.join(format!("l{layer}_{tag}.f32"));
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let _ = file.write_all(&bytes);
    }
}

#[cfg(test)]
mod best_positions_tests {
    use super::{best_positions, pooled_selection};

    #[test]
    fn pool_selection_keeps_the_best_pools_and_the_tail() {
        let ic = crate::config::IndexerConfig { heads: 1, dim: 2, topk: 4, neox: false, rope_last: false, norm_eps: 1e-6, kpool: 2, always_tail: true };
        // token p stores [key, gate]; the keys grow with the pool number so that later pools score higher
        let tokens: Vec<[f32; 4]> = (0..7).map(|p| [(p / 2) as f32 + 1.0, 1.0, 0.0, 0.0]).collect();
        let ape = [0.0f32; 4];
        let pick = |n: usize| pooled_selection(&ic, &[1.0, 1.0], &[1.0], &ape, n, |p| &tokens[p][..], false);
        // 7 visible tokens: three complete pools (0..2, 2..4, 4..6), two are kept (the later ones) and token 6 is the tail
        assert_eq!(pick(7), vec![2, 3, 4, 5, 6]);
        // 3 visible tokens: one complete pool and the tail token 2
        assert_eq!(pick(3), vec![0, 1, 2]);
        // 1 visible token: no pool, only the tail
        assert_eq!(pick(1), vec![0]);
    }

    #[test]
    fn keeps_the_highest_scores_in_position_order() {
        let scored = vec![(0.1, 0), (0.9, 1), (0.3, 2), (0.8, 3), (-0.5, 4), (0.7, 5)];
        assert_eq!(best_positions(scored, 3), vec![1, 3, 5]);
    }

    #[test]
    fn equal_scores_keep_the_lower_position() {
        // three keys score 0 and only two of them fit next to the positive one
        let scored = vec![(0.0, 7), (0.5, 3), (0.0, 1), (0.0, 5), (-0.2, 0)];
        assert_eq!(best_positions(scored, 3), vec![1, 3, 5]);
    }

    #[test]
    fn handles_k_larger_than_the_candidates_and_empty_input() {
        assert_eq!(best_positions(vec![(1.0, 4), (2.0, 2)], 8), vec![2, 4]);
        assert!(best_positions(Vec::new(), 4).is_empty());
        assert!(best_positions(vec![(1.0, 0)], 0).is_empty());
    }
}

#[cfg(test)]
mod attn_res_tests {
    use super::apply_attn_res;

    #[test]
    fn zero_scores_average_the_candidates() {
        let blocks = vec![vec![2.0, 4.0, 6.0, 8.0]];
        let prefix = vec![4.0, 0.0, 2.0, 0.0];
        let out = apply_attn_res(&prefix, &blocks, &[0.0, 0.0], 1e-6, 2);
        assert_eq!(out, [3.0, 2.0, 4.0, 4.0]);
    }

    #[test]
    fn a_dominant_score_selects_one_candidate_per_row() {
        // row 0: the block is (1, 0) and the prefix (0, 1); the score reads the first coordinate, so the block wins
        let blocks = vec![vec![1.0, 0.0, 0.0, 1.0]];
        let prefix = vec![0.0, 1.0, 1.0, 0.0];
        let out = apply_attn_res(&prefix, &blocks, &[200.0, 0.0], 1e-6, 2);
        assert!((out[0] - 1.0).abs() < 1e-4 && out[1].abs() < 1e-4);
        // row 1: the prefix is (1, 0) and wins
        assert!((out[2] - 1.0).abs() < 1e-4 && out[3].abs() < 1e-4);
    }
}

#[cfg(test)]
mod graph_switch_tests {
    use super::{parse_graph_switch, GraphSwitch};

    #[test]
    fn graphs_are_on_by_default_and_the_variable_can_switch_them_off() {
        assert_eq!(parse_graph_switch(None), GraphSwitch::Auto);
        assert_eq!(parse_graph_switch(Some("")), GraphSwitch::Auto);
        assert_eq!(parse_graph_switch(Some("auto")), GraphSwitch::Auto);
        assert_eq!(parse_graph_switch(Some("2")), GraphSwitch::Auto);
        for v in ["0", "off", "OFF", "false", "False", "no", " no "] {
            assert_eq!(parse_graph_switch(Some(v)), GraphSwitch::Off, "{v:?}");
        }
        for v in ["1", "on", "On", "true", "TRUE", " 1 "] {
            assert_eq!(parse_graph_switch(Some(v)), GraphSwitch::On, "{v:?}");
        }
    }

    #[test]
    fn a_step_launched_ahead_answers_only_the_call_it_was_made_for() {
        use super::{AheadKind, AheadStep, DeviceSampleJob};
        let job = |draw: u64| {
            let mut j = DeviceSampleJob { mask_words: 4, ..Default::default() };
            j.rows.push(crate::backend::SampleRowParams { temperature: 0.7, seed: 5, draw, ..Default::default() });
            j
        };
        let step = || AheadStep {
            bucket: 4,
            lengths: vec![10, 20],
            tables: vec![1, 2, -1, 3, 4, -1],
            kind: AheadKind::Sample(job(8)),
            slot: 1,
            ids: Some(vec![100, 200]),
            conv_rollback: None,
        };
        let (ids, lengths, tables) = ([100i64, 200], [10i64, 20], [1i64, 2, -1, 3, 4, -1]);
        let same = AheadKind::Sample(job(8));
        assert!(step().answers((3, 16, 1000), 4, &ids, &lengths, &tables, Some(&same)));
        // each thing the step was computed for decides
        assert!(!step().answers((3, 16, 1000), 8, &ids, &lengths, &tables, Some(&same)), "another graph size");
        assert!(!step().answers((3, 16, 1000), 4, &[100, 201], &lengths, &tables, Some(&same)), "another token fed in");
        assert!(!step().answers((3, 16, 1000), 4, &ids[..1], &lengths, &tables, Some(&same)), "fewer rows");
        assert!(!step().answers((3, 16, 1000), 4, &ids, &[10, 21], &tables, Some(&same)), "another length");
        assert!(!step().answers((3, 16, 1000), 4, &ids, &lengths, &[1, 2, -1, 3, 5, -1], Some(&same)), "another block table");
        assert!(!step().answers((3, 16, 1000), 4, &ids, &lengths, &tables, Some(&AheadKind::Sample(job(9)))), "another draw number");
        assert!(!step().answers((3, 16, 1000), 4, &ids, &lengths, &tables, Some(&AheadKind::Greedy)), "greedy ids instead of a sampler job");
        assert!(!step().answers((3, 16, 1000), 4, &ids, &lengths, &tables, None), "a request for logits");
        // blocks past the tokens do not matter (the scheduler reserves growth), blocks under them do
        assert!(step().answers((3, 16, 1000), 4, &ids, &lengths, &[1, 2, 7, 3, 4, 8], Some(&same)), "an extra block for the growth");
        assert!(!step().answers((3, 16, 1000), 4, &ids, &lengths, &[1, 2, -1, 3, 9, -1], Some(&same)), "another block under the tokens");
        // the ids the step was fed with are known only once the host collected the step before
        let mut unknown = step();
        unknown.ids = None;
        assert!(!unknown.answers((3, 16, 1000), 4, &ids, &lengths, &tables, Some(&same)));
    }

    /// The job launched ahead plus the token the previous step sampled is the job `device_sample_job` builds from the grown history.
    #[test]
    fn the_penalty_lists_of_a_step_launched_ahead_gain_the_sampled_token() {
        use super::DeviceSampleJob;
        use crate::backend::SampleRowParams;
        let vocab = 50;
        for n in [-1i64, 1, 3, 100] {
            for history in [vec![5i64, 7, 5, 9], vec![1, 1, 1], vec![4]] {
                for sampled in [5i64, 6, 49, 50, -1] {
                    // the real job: the penalty pairs of the history with the sampled token at its end
                    let mut grown = history.clone();
                    grown.push(sampled);
                    let penalised = SampleRowParams { repetition_penalty: 1.2, presence_penalty: 0.1, ..Default::default() };
                    let plain = SampleRowParams::default();
                    let mut real = DeviceSampleJob::default();
                    let mut ahead = DeviceSampleJob { append_last: true, ..Default::default() };
                    for (job, h, ahead_job) in [(&mut real, &grown, false), (&mut ahead, &history, true)] {
                        for row in [&penalised, &plain] {
                            let mut row = *row;
                            row.pen_off = job.pen.len() as i32;
                            if row.repetition_penalty != 1.0 {
                                job.pen.extend(if ahead_job { crate::sampling::penalty_pairs_ahead(h, n, vocab) } else { crate::sampling::penalty_pairs(h, n, vocab) });
                            }
                            row.pen_len = job.pen.len() as i32 - row.pen_off;
                            job.rows.push(row);
                        }
                    }
                    // n = 0 keeps the window empty whatever joins it: the runtime refuses to launch ahead then
                    if n == 0 {
                        continue;
                    }
                    assert_eq!(ahead.with_appended(&[sampled, sampled], vocab), real, "window {n}, history {history:?}, sampled {sampled}");
                }
            }
        }
    }

    #[test]
    fn packed_block_tables_are_padded_back_with_minus_one() {
        // two rows of three blocks packed from a stride of five
        assert_eq!(super::pad_tables(2, 5, &[4, 5, 6, 7, 8, -1]), [4, 5, 6, -1, -1, 7, 8, -1, -1, -1]);
        assert_eq!(super::pad_tables(1, 3, &[9, 8, 7]), [9, 8, 7]);
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod q8_cache_tests {
    use super::write_q8_cache_row;
    use half::f16;

    fn scalar_group(src: &[f32]) -> (u16, Vec<u8>) {
        let amax = src.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0f32;
        let q = src
            .iter()
            .map(|&x| {
                if d == 0.0 {
                    0
                } else {
                    (x / d).round().clamp(-127.0, 127.0) as i8 as u8
                }
            })
            .collect();
        (f16::from_f32(d).to_bits(), q)
    }

    fn as_le_bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    #[cfg(target_endian = "little")]
    fn q8_cache_layout_preserves_odd_slot_bytes_and_scale_slots() {
        let slots: usize = 3;
        let kv = 33;
        let group = 33;
        let slot = 1;
        let mut q_words = vec![u16::from_le_bytes([0xa5, 0x5a]); (slots * kv).div_ceil(2)];
        let mut scales = vec![0xdead; slots * (kv / group)];
        let mut expected_q = as_le_bytes(&q_words);
        let mut expected_scales = scales.clone();
        let row = (0..kv)
            .map(|i| match i {
                0 => 127.0,
                1 => -127.0,
                2 => 0.499_999_97,
                3 => -0.5,
                _ => (i as f32 % 17.0) - 8.0,
            })
            .collect::<Vec<_>>();
        let (scale, q) = scalar_group(&row);
        expected_q[slot * kv..(slot + 1) * kv].copy_from_slice(&q);
        expected_scales[slot] = scale;

        write_q8_cache_row(&mut q_words, &mut scales, slot, kv, group, &row);

        assert_eq!(as_le_bytes(&q_words), expected_q);
        assert_eq!(scales, expected_scales);
        assert_eq!(slot * kv % 2, 1, "test must start the slot on an odd byte");
        assert_eq!(q_words.len() * 2, slots * kv + 1, "odd final padding byte");
    }

    #[test]
    #[cfg(target_endian = "little")]
    fn q8_cache_layout_keeps_qkv_head_groups_and_per_head_scales() {
        let slots: usize = 4;
        let kv_heads = 2;
        let dim = 40;
        let kv = kv_heads * dim;
        let group = dim; // Irregular head dimensions use one scale per KV head.
        let slot = 2;
        let mut q_words = vec![u16::from_le_bytes([0x39, 0xc7]); (slots * kv).div_ceil(2)];
        let mut scales = vec![0xbeef; slots * kv_heads];
        let mut expected_q = as_le_bytes(&q_words);
        let mut expected_scales = scales.clone();
        let row = (0..kv)
            .map(|i| {
                if i < dim {
                    (i as f32 - 19.0) / 3.0
                } else {
                    (i as f32 - 60.0) / 5.0
                }
            })
            .collect::<Vec<_>>();
        for head in 0..kv_heads {
            let start = head * group;
            let (scale, q) = scalar_group(&row[start..start + group]);
            expected_q[slot * kv + start..slot * kv + start + group].copy_from_slice(&q);
            expected_scales[slot * kv_heads + head] = scale;
        }

        write_q8_cache_row(&mut q_words, &mut scales, slot, kv, group, &row);

        assert_eq!(as_le_bytes(&q_words), expected_q);
        assert_eq!(scales, expected_scales);
    }
}


#[cfg(test)]
mod grouped_rms_norm_tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::backend::Backend;

    #[test]
    fn test_device_norm_grouped_matches_grouped_rms() {
        let backend = std::sync::Arc::new(CpuBackend::new());
        let mut stream = backend.create_stream().expect("cpu stream");
        let mut pool = crate::backend::BufferPool::new(backend.clone());
        let eps = 1e-5;

        for &(rows, hidden, groups) in &[(1, 256, 4), (3, 1024, 2), (17, 3584, 8)] {
            let mut x_host = vec![0.0f32; rows * hidden];
            for (i, v) in x_host.iter_mut().enumerate() {
                *v = ((i % 100) as f32 - 50.0) * 0.05;
            }
            let mut w_host = vec![0.0f32; hidden];
            for (i, v) in w_host.iter_mut().enumerate() {
                *v = 0.5 + ((i % 50) as f32) * 0.02;
            }

            let mut want = x_host.clone();
            grouped_rms(&mut want, &w_host, eps, groups);

            let mut x_buf = backend.allocate_buffer(rows * hidden * 4).expect("alloc x");
            let mut w_buf = backend.allocate_buffer(hidden * 4).expect("alloc w");
            let mut out_buf = backend.allocate_buffer(rows * hidden * 4).expect("alloc out");

            stream.upload(&mut x_buf, cast_f32_to_u8(&x_host)).expect("upload x");
            stream.upload(&mut w_buf, cast_f32_to_u8(&w_host)).expect("upload w");

            device_norm(
                &mut *stream,
                NormKind::Rms,
                &mut out_buf,
                &x_buf,
                &w_buf,
                None,
                eps,
                groups,
            )
            .expect("device_norm");

            let mut got = vec![0.0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut got), &out_buf).expect("download");

            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-6,
                    "mismatch at row {} col {}: got {g}, want {w}",
                    i / hidden,
                    i % hidden
                );
            }

            // Also test device_rms_inplace
            let mut inplace_buf = backend.allocate_buffer(rows * hidden * 4).expect("alloc inplace");
            stream.upload(&mut inplace_buf, cast_f32_to_u8(&x_host)).expect("upload inplace");
            device_rms_inplace(&mut *stream, &mut pool, &mut inplace_buf, Some(&w_buf), eps, groups)
                .expect("device_rms_inplace");

            let mut got_inplace = vec![0.0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut got_inplace), &inplace_buf).expect("download");
            assert_eq!(got, got_inplace);

            // Also test device_post_norm_inplace
            let mut post_buf = backend.allocate_buffer(rows * hidden * 4).expect("alloc post");
            stream.upload(&mut post_buf, cast_f32_to_u8(&x_host)).expect("upload post");
            device_post_norm_inplace(
                &mut *stream,
                &mut pool,
                NormKind::Rms,
                &mut post_buf,
                Some(&w_buf),
                None,
                eps,
                groups,
            )
            .expect("device_post_norm_inplace");

            let mut got_post = vec![0.0f32; rows * hidden];
            stream.download(cast_f32_to_u8_mut(&mut got_post), &post_buf).expect("download");
            assert_eq!(got, got_post);
        }
    }
}

pub(crate) fn open_accelerator_backend(
    selected_backend: &str,
    selected_dev_id: usize,
) -> Result<(Arc<dyn crate::backend::Backend>, &'static str), String> {
    let wgpu_only = selected_backend.strip_prefix("wgpu-");
    if wgpu_only.is_none() {
        match crate::backend::create_native_backend(selected_backend, selected_dev_id) {
            Ok(Some(backend)) => return Ok((backend, "native")),
            Ok(None) => {}
            Err(error) => {
                if !(cfg!(feature = "rust-gpu") && matches!(selected_backend, "vulkan" | "metal")) || crate::placement::strict() {
                    return Err(error);
                }
                eprintln!("[fllm-rs] native {selected_backend} backend unavailable ({error}); falling back to wgpu");
                crate::placement::note_notice(&format!("The native {selected_backend} backend could not be used ({error}); the slower wgpu path runs the model instead"));
            }
        }
    }
    #[cfg(feature = "cuda")]
    if selected_backend == "cuda" {
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(
            crate::backend::cuda::CudaBackend::new(selected_dev_id).map_err(|e| e.to_string())?,
        );
        return Ok((backend, "cuda"));
    }
    let wgpu_api = wgpu_only.unwrap_or(selected_backend);
    if matches!(wgpu_api, "vulkan" | "metal" | "dx12" | "opengl" | "gl" | "gpu" | "wgpu") {
        #[cfg(feature = "rust-gpu")]
        {
            let gpu_backend = crate::backend::wgpu_backend::WgpuBackend::new(wgpu_api, selected_dev_id)
                .map_err(|e| e.to_string())?;
            let backend: Arc<dyn crate::backend::Backend> = Arc::new(gpu_backend);
            return Ok((backend, "wgpu"));
        }
        #[cfg(not(feature = "rust-gpu"))]
        return Err(format!(
            "the {wgpu_api} backend needs a build with --features rust-gpu (wgpu) or --features {} (native) for GPU projections",
            if wgpu_api == "vulkan" || wgpu_api == "metal" { wgpu_api } else { "rust-gpu" }
        ));
    }
    Err(format!(
        "the {selected_backend} backend is not compiled into this binary (compiled: {})",
        crate::devices::compiled_backends().join(", ")
    ))
}

#[cfg(test)]
mod q8_upload_tests {
    #[test]
    fn q8_0_encoding_round_trips_through_the_gguf_decoder() {
        let data: Vec<f32> = (0..96).map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.013 + if i == 40 { 0.9 } else { 0.0 }).collect();
        let bytes = super::quantize_q8_0(&data);
        assert_eq!(bytes.len(), 3 * 34);
        let back = crate::compute::dequantize(&bytes, 8, data.len()).unwrap();
        for (block, decoded) in data.chunks(32).zip(back.chunks(32)) {
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (a, b) in block.iter().zip(decoded) {
                assert!((a - b).abs() <= amax / 127.0 * 0.51 + 1e-3 * amax, "{a} vs {b}");
            }
        }
        assert!(super::quantize_q8_0(&[0.0; 32]).iter().skip(2).all(|&b| b == 0));
    }
}

#[cfg(test)]
mod device_sampling_default_tests {
    use super::device_sampling_choice;

    #[test]
    fn the_variable_wins_and_an_unknown_value_keeps_the_backend_default() {
        for (env, default, want) in [
            (None, true, true),
            (None, false, false),
            (Some("0"), true, false),
            (Some("off"), true, false),
            (Some("false"), true, false),
            (Some("1"), false, true),
            (Some(" on "), false, true),
            (Some("true"), false, true),
            (Some(""), true, true),
            (Some("maybe"), false, false),
        ] {
            assert_eq!(device_sampling_choice(env, default), want, "{env:?} with default {default}");
        }
    }
}

/// End-to-end checks of the hot-expert slot pool on the CPU backend.
#[cfg(test)]
mod slot_pool_tests {
    use super::*;
    use crate::backend::Backend as _;
    use crate::backend::cpu::CpuBackend;
    use crate::gpu_expert_cache::{ExpertKey, Promotion, SlotOf};
    use crate::tiny_models::{build_gguf, decode, relative_difference, scratch, Arch, Encoding, EXPERTS};

    fn load(model: &GgufModel, slots: usize, adapt: bool) -> RustDecoder {
        set_gpu_expert_slots(model.config().layers, slots);
        crate::gpu_expert_cache::set_adapt_for_test(adapt);
        let mut dec = RustDecoder::load(model, "cpu").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        clear_gpu_expert_slots();
        dec
    }

    /// The processor computes the routed experts with full-precision activations, like the stand-in for the card.
    /// Where an expert runs, which depends on measured times, then no longer moves the result.
    fn exact_host_experts(dec: &mut RustDecoder) {
        for layer in &mut dec.layers {
            let Ffn::Moe(moe) = &mut layer.ffn else { continue };
            for expert in &mut moe.experts {
                for linear in expert.gate.iter_mut().chain([&mut expert.up, &mut expert.down]) {
                    linear.disable_fast_cpu();
                }
            }
        }
    }

    fn compare(arch: Arch, prompt: &[i64], label: &str) {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch(label);
        let gguf = build_gguf(&dir, arch, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let total = model.config().layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want = decode(&host, &model, prompt, 8, None).unwrap();
        let mut bad = Vec::new();
        for slots in [1, total / 4, total / 2, total] {
            let dec = load(&model, slots, false);
            let got = decode(&dec, &model, prompt, 8, Some(&want.tokens)).unwrap();
            let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            let slotted = dec.gpu_experts().is_some();
            eprintln!("{label}: {slots}/{total} slots, pool active {slotted}: worst difference {worst:.3e}");
            if worst > 1e-3 {
                bad.push((slots, worst));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad.is_empty(), "{label}: (slots, difference) {bad:?}");
    }

    #[test]
    fn a_long_prompt_counts_every_expert_once() {
        let prompt: Vec<i64> = (0..48).map(|i| (i * 7 + 3) % 60).collect();
        compare(Arch::Qwen3Moe, &prompt, "long-prompt");
    }

    #[test]
    fn the_shared_expert_is_added_exactly_once() {
        compare(Arch::Deepseek, &[1, 5, 9, 3, 17, 40], "shared-expert");
    }

    /// What the grouped kernels of a card read: `table[remap[expert]]`. The CPU backend never reads it, so its agreement is checked here.
    #[test]
    fn the_device_tables_agree_with_the_policy() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("device-tables");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let mut bad = std::collections::BTreeSet::new();
        for adapt in [false, true] {
            let total = model.config().layers * EXPERTS;
            let dec = load(&model, total / 2, adapt);
            for seed in 0..12i64 {
                let prompt: Vec<i64> = (0..6).map(|i| (i * 11 + seed * 5 + 1) % 60).collect();
                decode(&dec, &model, &prompt, 12, None).unwrap();
            }
            let shared = dec.gpu_experts().unwrap();
            let policy = shared.policy.lock().unwrap();
            let weights = dec.backend_weights.as_ref().unwrap();
            let mut on_device = 0;
            for (i, l) in weights.layers.iter().enumerate() {
                let Some(s) = l.moe.as_ref().and_then(|m| m.slots.as_ref()) else { continue };
                let view = s.slot_of.lock().unwrap_or_else(|e| e.into_inner()).clone();
                on_device += view.iter().filter(|w| w.is_some()).count();
                for (e, cell) in view.iter().enumerate() {
                    // The per-expert tables are indexed by the expert number: the layer's view of
                    // residency is `slot_of`, and it must agree with the policy after every step
                    // (promotions are applied between steps, so the agreement holds here).
                    let known = matches!(policy.slot_of(crate::gpu_expert_cache::ExpertKey { layer: i, expert: e }), crate::gpu_expert_cache::SlotOf::Resident(_));
                    if known != cell.is_some() {
                        bad.insert(format!("adapt {adapt}: the policy and the layer disagree about what is resident"));
                    }
                }
            }
            eprintln!("adapt {adapt}: {on_device} experts on the device for {} slots, {} promotions", total / 2, policy.stats().promotions);
            if on_device > total / 2 {
                bad.insert(format!("adapt {adapt}: {on_device} experts on the device, budget {}", total / 2));
            }
        }
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// The planner's bytes per slot against the bytes one expert really takes (gate + up + down).
    #[test]
    fn the_planner_knows_the_size_of_one_expert() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("planner-size");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 7);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let all: u64 = model.mapping().index().tensors.iter().filter(|t| t.name.contains("_exps.weight")).map(|t| crate::backend::memory::device_tensor_bytes(t, "cuda")).sum();
        let real = all / (model.config().layers * EXPERTS) as u64;
        let mut seen = Vec::new();
        for kib in (1024..3_000_000u64).step_by(512) {
            let Ok(p) = crate::backend::memory::MemoryPlan::plan_for_device(&model, kib << 10, kib << 10, 1.0, None, 128, "cuda") else { continue };
            if p.uses_slots && p.expert_slots > 0 {
                seen.push((kib, p.expert_slots, p.expert_slot_bytes / p.expert_slots as u64));
            }
        }
        eprintln!("real bytes per expert {real}; planner (KiB of memory, slots, bytes per slot): {:?}", &seen[..seen.len().min(4)]);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!seen.is_empty(), "the pool was never planned");
        assert!(seen.iter().all(|s| s.2 >= real), "the planner counts {} bytes per expert, it takes {real}", seen[0].2);
    }


    /// After every token of a randomised decode, the policy, the layer table entries themselves
    /// (read back from the device buffers, not `slot_of`), the pool and the answers agree.
    /// Staged promotions that finish late (the stager is still packing when the next token
    /// starts) or fail (a staged part is dropped below) leave the victim resident and the
    /// incoming expert missing, and a later token stages them again.
    #[test]
    fn randomised_decode_keeps_policy_tables_and_pool_in_agreement() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("random-agree");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x77bb_ccdd_u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let slots = total / 2;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let prompt: Vec<i64> = (0..6).map(|i| (i * 11 + 5) % 60).collect();
        let want = decode(&host, &model, &prompt, 61, None).unwrap();
        let dec = load(&model, slots, true);
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let rows = prompt.len();
        let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (1..=rows as i64).collect();
        let check = |dec: &RustDecoder, step: usize| {
            let shared = dec.gpu_experts().expect("policy");
            let policy = shared.policy.lock().unwrap();
            let weights = dec.backend_weights.as_ref().unwrap();
            let backend = dec.backend.clone().unwrap();
            let mut stream = backend.create_stream().unwrap();
            let mut on_device = 0usize;
            for (layer, wl) in weights.layers.iter().enumerate() {
                let Some(dm) = wl.moe.as_ref() else { continue };
                let Some(slots) = dm.slots.as_ref() else { continue };
                let Some(tables) = slots.tables.as_ref() else { continue };
                let pos = dec.gpu_policy_pos_of(layer).expect("policy position");
                let mut bytes = vec![0u8; EXPERTS * 16];
                stream.download(&mut bytes, &tables.1).unwrap();
                for e in 0..EXPERTS {
                    let present_on_device = bytes[e * 16..e * 16 + 16].iter().any(|&b| b != 0);
                    let resident = policy.slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e }) != crate::gpu_expert_cache::SlotOf::Missing;
                    assert_eq!(present_on_device, resident, "step {step} layer {layer} expert {e}: table entry vs policy");
                    if present_on_device {
                        on_device += 1;
                    }
                }
            }
            assert!(on_device <= slots, "step {step}: {on_device} experts on the device for {slots} slots");
        };
        let first = dec.forward(&prompt, &lengths, &tables, &mut key, &mut value, &[rows - 1], false).unwrap();
        let (d0, _) = relative_difference(&first, &want.logits[0]);
        assert!(d0 < 1e-3, "prompt difference {d0:.3e}");
        check(&dec, 0);
        for step in 0..60 {
            let token = want.tokens[step];
            // A promotion that fails staging: drop one finished staged part before it applies
            // (simulating a failed stage); the victim must stay resident and nothing may wedge.
            if step == 20 {
                let mut done = dec.gpu_stage.done.lock().unwrap();
                done.truncate(1);
            }
            let length = (rows + step + 1) as i64;
            let got = dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let (d, _) = relative_difference(&got, &want.logits[step + 1]);
            assert!(d < 1e-3, "step {step} difference {d:.3e}");
            std::thread::sleep(std::time::Duration::from_millis(1));
            check(&dec, step + 1);
        }
        // Drain late stagings (the stager packs off-thread; a token that starts while it packs
        // simply runs with the old residency, which the checks above already allow).
        std::thread::sleep(std::time::Duration::from_millis(50));
        check(&dec, 61);
        let stats = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
        eprintln!("random-agree: {} promotions, {} fills over 60 tokens", stats.promotions, stats.fills);
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]

fn a_saved_profile_changes_no_answer() {
        let _g = crate::gpu_expert_cache::test_lock();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let mut bad = Vec::new();
        for (arch, label) in [(Arch::Qwen3Moe, "saved-qwen"), (Arch::Deepseek, "saved-deepseek")] {
            let dir = scratch(label);
            let gguf = build_gguf(&dir, arch, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
            std::env::set_var("FLLM_GPU_EXPERT_PROFILE", dir.join("profile.json"));
            let host = RustDecoder::load(&model, "cpu").unwrap();
            let want = decode(&host, &model, &prompt, 40, None).unwrap();
            let places: Vec<usize> = host.layers.iter().enumerate().filter(|(_, l)| matches!(l.ffn, Ffn::Moe(_))).map(|(i, _)| i).collect();
            let slots = places.len() * EXPERTS / 2;
            let mut sets = Vec::new();
            for start in 0..2 {
                let dec = load(&model, slots, true);
                let resident = |d: &RustDecoder| -> Vec<Vec<usize>> {
                    let shared = d.gpu_experts().unwrap();
                    let p = shared.policy.lock().unwrap();
                    (0..places.len()).map(|l| p.resident_experts(l)).collect()
                };
                let first = resident(&dec);
                let got = decode(&dec, &model, &prompt, 40, Some(&want.tokens)).unwrap();
                let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
                let stats = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
                eprintln!("{label} start {start}: moe layers {places:?}, worst {worst:.3e}, fills {}, promotions {}, resident at start {first:?}", stats.fills, stats.promotions);
                if worst > 1e-3 { bad.push(format!("{label} start {start}: difference {worst:.2e}, {} fills", stats.fills)); }
                sets.push((first, resident(&dec)));
            }
            if sets[0].1 != sets[1].0 { bad.push(format!("{label}: resident at the end {:?}, at the next start {:?}", sets[0].1, sets[1].0)); }
            std::env::remove_var("FLLM_GPU_EXPERT_PROFILE");
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]

fn filling_an_empty_slot_changes_no_answer() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("fill-slot");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 40, None).unwrap();
        let file = dir.join("profile.json");
        std::env::set_var("FLLM_GPU_EXPERT_PROFILE", &file);
        drop(load(&model, 6, true)); // writes a profile with the identity of the model
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        v["ranking"] = serde_json::json!([[0, 0], [1, 0]]);
        std::fs::write(&file, v.to_string()).unwrap();
        let dec = load(&model, 6, true);
        let got = decode(&dec, &model, &prompt, 40, Some(&want.tokens)).unwrap();
        let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
        let stats = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
        eprintln!("fill-slot: worst {worst:.3e}, {} fills, {} promotions", stats.fills, stats.promotions);
        std::env::remove_var("FLLM_GPU_EXPERT_PROFILE");
        assert!(stats.fills > 0 && worst < 1e-3, "difference {worst:.3e} after {} fills", stats.fills);
    }

    #[test]

fn plan_and_pool_agree_on_the_number_of_slots() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("plan-pool");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 7);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let mut bad = Vec::new();
        for text in ["100%", "50%", "3M"] {
            crate::gpu_expert_cache::configure(crate::gpu_expert_cache::parse_switch(text).unwrap());
            let plan = crate::backend::memory::MemoryPlan::plan_for_device(&model, 4 << 30, 4 << 30, 1.0, None, 128, "cuda").unwrap();
            let dec = load(&model, plan.expert_slots, false);
            let pool = dec.gpu_experts().map_or(0, |s| s.policy.lock().unwrap().slot_count());
            eprintln!("{text}: plan {} of {}, pool {pool}", plan.expert_slots, plan.expert_total);
            if pool != plan.expert_slots { bad.push(format!("{text}: plan {}, pool {pool}", plan.expert_slots)); }
        }
        crate::gpu_expert_cache::configure(crate::gpu_expert_cache::Switch::Auto);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// The device bytes a first upload of this projection keeps, read back from a fresh CPU
    /// backend upload under the current probe mode. The promotion path must leave these bytes.
    fn first_upload_bytes(backend: &CpuBackend, linear: &Linear) -> (crate::backend::QuantType, Vec<u8>, Vec<u8>) {
        let raw = linear.packed_weights().map_or(bytewise_f32(&linear.weight.data), |(_, b)| b.to_vec());
        let kind = crate::backend::QuantType::from_gguf_type_id(linear.packed_weights().map_or(0, |(k, _)| k));
        let w = backend.upload_expert_weight("first-upload", &raw, kind, linear.rows, linear.cols, linear.bias.as_deref()).unwrap();
        let mut stream = backend.create_stream().unwrap();
        let mut bytes = vec![0u8; w.buffer.size];
        stream.download(&mut bytes, &w.buffer).unwrap();
        let bias: Vec<u8> = match &w.bias {
            Some(b) => {
                let mut v = vec![0u8; b.size];
                stream.download(&mut v, b).unwrap();
                v
            }
            None => Vec::new(),
        };
        (w.quant_type, bytes, bias)
    }

    fn bytewise_f32(data: &[f32]) -> Vec<u8> {
        data.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn probe_mode(mode: u8) {
        crate::backend::cpu::PROBE_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
    }

    /// Compare every occupied pool slot (gate, up, down and each bias) with a first upload of the
    /// same expert. `backend` is a fresh CPU backend whose probe mode matches the load's.
    fn slot_mismatches(dec: &RustDecoder, backend: &CpuBackend) -> Vec<String> {
        let shared = dec.gpu_experts().unwrap();
        let policy = shared.policy.lock().unwrap();
        let pool = dec.expert_pool.lock().unwrap();
        let Some(pool) = pool.as_ref() else { return vec!["no pool".to_string()] };
        let mut stream = backend.create_stream().unwrap();
        let mut bad = Vec::new();
        for slot in 0..policy.slot_count() {
            let Some(key) = policy.resident(slot) else { continue };
            let layer = shared.layer_of_pos[key.layer];
            let Ffn::Moe(m) = &dec.layers[layer].ffn else { continue };
            let expert = &m.experts[key.expert];
            let Some(cell) = pool.get(slot) else {
                bad.push(format!("slot {slot}: missing cell"));
                continue;
            };
            let parts: [(Option<&Linear>, &crate::backend::DeviceBuffer, &Option<crate::backend::DeviceBuffer>, &str); 3] = [
                (expert.gate.as_ref(), cell.gate.as_ref().unwrap_or(&cell.up), &cell.gate_bias, "gate"),
                (Some(&expert.up), &cell.up, &cell.up_bias, "up"),
                (Some(&expert.down), &cell.down, &cell.down_bias, "down"),
            ];
            for (linear, buf, bias_buf, what) in parts {
                let Some(linear) = linear else { continue };
                let (kind, want, want_bias) = first_upload_bytes(backend, linear);
                let mut have = vec![0u8; buf.size];
                stream.download(&mut have, buf).unwrap();
                if have.len() < want.len() || have[..want.len()] != want[..] {
                    bad.push(format!("slot {slot} layer {layer} expert {} {what} ({kind:?}): {} of {} bytes differ", key.expert, have.iter().zip(want.iter()).filter(|(a, b)| a != b).count(), want.len()));
                }
                if let Some(dst) = bias_buf {
                    let mut have_b = vec![0u8; dst.size];
                    stream.download(&mut have_b, dst).unwrap();
                    if have_b.len() < want_bias.len() || have_b[..want_bias.len()] != want_bias[..] {
                        bad.push(format!("slot {slot} layer {layer} expert {} {what} bias: bytes differ", key.expert));
                    }
                } else if !want_bias.is_empty() {
                    // A bias the first upload keeps must live in the slot.
                    bad.push(format!("slot {slot} layer {layer} expert {} {what}: slot has no bias buffer", key.expert));
                }
            }
        }
        bad
    }

    /// A promoted expert carries the device layout, not the file layout. The CPU probe
    /// backend stores F16 experts as BF16 (same size, different bytes and type), like a T4 stores
    /// BF16 files as FP16. After every token of a randomised decode, every occupied slot is compared
    /// byte for byte with a first upload of that expert; the control without promotions bounds
    /// the BF16 rounding.
    #[test]
    fn a_promoted_expert_has_the_layout_of_the_device() {
        use crate::backend::cpu::{CpuBackend, PROBE_F16_AS_BF16, PROBE_OFF};
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("layout-device");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F16, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 60, None).unwrap();
        let slots = model.config().layers * EXPERTS / 2;
        let mut seen = Vec::new();
        for (mode, adapt) in [(PROBE_OFF, false), (PROBE_OFF, true), (PROBE_F16_AS_BF16, false), (PROBE_F16_AS_BF16, true)] {
            probe_mode(mode);
            let dec = load(&model, slots, adapt);
            let got = match decode(&dec, &model, &prompt, 60, Some(&want.tokens)) {
                Ok(g) => g,
                Err(e) => {
                    let st = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
                    eprintln!("mode {mode}, adapt {adapt}: ERROR {e}, {} promotions, {} fills", st.promotions, st.fills);
                    seen.push((mode, adapt, f32::INFINITY, st.promotions));
                    probe_mode(PROBE_OFF);
                    continue;
                }
            };
            let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            let st = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
            eprintln!("mode {mode}, adapt {adapt}: worst {worst:.3e}, {} promotions, {} fills", st.promotions, st.fills);
            seen.push((mode, adapt, worst, st.promotions));
            let bad = slot_mismatches(&dec, &CpuBackend::new());
            eprintln!("mode {mode}, adapt {adapt}: {} slot mismatches", bad.len());
            for b in bad.iter().take(4) {
                eprintln!("  {b}");
            }
            assert!(bad.is_empty(), "mode {mode} adapt {adapt}: {bad:?}");
            probe_mode(PROBE_OFF);
        }
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(seen[2].2 < 0.1, "the control itself is wrong: {seen:?}");
        // The byte comparison above is the exact assertion (every slot equals a first upload).
        // The logit bound only has to stay far below the pre-fix divergence (close to 1.0):
        // BF16 rounding on the tiny fixture moves the worst logit by up to a quarter.
        assert!(seen[3].2 < 0.5, "promoted experts compute with wrong weights: {seen:?}");
        assert!(seen.iter().filter(|s| s.1).all(|s| s.3 > 0), "nothing was promoted: {seen:?}");
    }

    /// Every format the CPU fixtures can build, with a probe device layout: F16 as BF16, and Q8_0
    /// growing by one byte per row (a slot sized from the file bytes is then too small). After each
    /// step of a random decode every occupied slot (gate, up, down, bias) must equal a first upload.
    #[test]
    fn promotions_match_first_upload_for_every_fixture_format() {
        use crate::backend::cpu::{CpuBackend, PROBE_F16_AS_BF16, PROBE_OFF, PROBE_Q8_0_GROWS};
        let _g = crate::gpu_expert_cache::test_lock();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        // (label, encoding, probe mode) - IQ4_XS has no preset that writes it, so it is covered by
        // the CUDA host-conversion tests instead (see `cuda_expert_conversion_tests`).
        let cases: [(&str, Encoding, u8); 8] = [
            ("fixture-f16", Encoding::F16, PROBE_F16_AS_BF16),
            ("fixture-f32", Encoding::F32, PROBE_OFF),
            ("fixture-q4_0", Encoding::Quant("q4_0"), PROBE_OFF),
            ("fixture-q4_k_m", Encoding::Quant("q4_k_m"), PROBE_OFF),
            ("fixture-q5_k_m", Encoding::Quant("q5_k_m"), PROBE_OFF),
            ("fixture-q6_k", Encoding::Quant("q6_k"), PROBE_OFF),
            ("fixture-q8_0", Encoding::Quant("q8_0"), PROBE_OFF),
            ("fixture-q8_0-grows", Encoding::Quant("q8_0"), PROBE_Q8_0_GROWS),
        ];
        let mut bad = Vec::new();
        for (label, encoding, mode) in cases {
            let dir = scratch(label);
            let gguf = build_gguf(&dir, Arch::Qwen3Moe, encoding, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
            let host = RustDecoder::load(&model, "cpu").unwrap();
            let tokens = decode(&host, &model, &prompt, 40, None).unwrap().tokens;
            probe_mode(mode);
            let slots = model.config().layers * EXPERTS / 2;
            // every expert resident and none moved
            let want = decode(&load(&model, slots * 2, false), &model, &prompt, 40, Some(&tokens)).unwrap();
            let mut dec = load(&model, slots, true);
            exact_host_experts(&mut dec);
            let got = match decode(&dec, &model, &prompt, 40, Some(&want.tokens)) {
                Ok(g) => g,
                Err(e) => {
                    bad.push(format!("{label}: decode failed: {e}"));
                    probe_mode(PROBE_OFF);
                    let _ = std::fs::remove_dir_all(&dir);
                    continue;
                }
            };
            let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            let mismatches = slot_mismatches(&dec, &CpuBackend::new());
            let stats = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
            eprintln!("{label}: worst {worst:.3e}, {} promotions, {} slot mismatches", stats.promotions, mismatches.len());
            for m in mismatches.iter().take(6) {
                eprintln!("  {label}: {m}");
            }
            // Both sides compute the same products, so the place of an expert changes only the last bits. With F16
            // as BF16 the card has other weights than the processor: a router tie can fall differently, and only
            // the bytes are compared.
            if mode != PROBE_F16_AS_BF16 && worst > 1e-3 {
                bad.push(format!("{label}: worst difference {worst:.3e}"));
            }
            bad.extend(mismatches.iter().take(3).map(|m| format!("{label}: {m}")));
            probe_mode(PROBE_OFF);
            let _ = std::fs::remove_dir_all(&dir);
        }
        crate::gpu_expert_cache::set_adapt_for_test(true);
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// A layer that starts with no resident expert and a backend that stores F16 experts as F32:
    /// the fast entry's kinds must be the device kinds. With the file kinds the grouped check reads
    /// F16 sizes into F32 buffers and decode stops with an invalid tensor size error.
    #[test]
    fn a_layer_without_residents_uses_the_device_kinds() {
        use crate::backend::cpu::{CpuBackend, PROBE_F16_AS_F32, PROBE_OFF};
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("no-residents");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F16, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 40, None).unwrap();
        // Seed a profile that names only two experts, so the six slots start mostly empty and the
        // second layer starts with none of the profiled set resident beyond the even fill... slots
        // total 6 over 8 experts: layer 0 keeps some, layer 1 may start empty depending on the fill;
        // the assertion is on the kinds, not on the count.
        probe_mode(PROBE_F16_AS_F32);
        let dec = load(&model, 6, true);
        match decode(&dec, &model, &prompt, 40, Some(&want.tokens)) {
            Ok(got) => {
                let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
                eprintln!("no-residents: worst {worst:.3e}");
                assert!(worst < 1e-2, "worst difference {worst:.3e}");
            }
            Err(e) => {
                probe_mode(PROBE_OFF);
                let _ = std::fs::remove_dir_all(&dir);
                panic!("decode with F32 device experts failed: {e}");
            }
        }
        let bad = slot_mismatches(&dec, &CpuBackend::new());
        probe_mode(PROBE_OFF);
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad.is_empty(), "slot mismatches: {bad:?}");
    }

    /// A promotion without source bytes is cancelled: it is counted, its expert is not named again, and nothing stays marked as
    /// staged, so the cache adapts again as soon as the experts are no longer blocked.
    #[test]
    fn a_failed_stage_cancels_the_promotion() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("stage-cancel");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let dec = load(&model, model.config().layers * EXPERTS / 2, true);
        let mut stream = dec.backend.clone().unwrap().create_stream().unwrap();
        let stats = || dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
        // decodes until `done` holds and no promotion is under way; the staging thread works at its own pace
        let mut run_until = |done: &dyn Fn() -> bool| -> bool {
            for _ in 0..60 {
                decode(&dec, &model, &prompt, 12, None).unwrap();
                for _ in 0..200 {
                    dec.apply_staged_promotions(stream.as_mut()).unwrap();
                    if dec.gpu_experts().unwrap().policy.lock().unwrap().staged_count() == 0 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                assert_eq!(dec.gpu_experts().unwrap().policy.lock().unwrap().staged_count(), 0, "a promotion stays staged");
                if done() {
                    return true;
                }
            }
            false
        };
        let sources = std::mem::take(&mut *dec.gpu_stage.sources.lock().unwrap());
        let failed = stats().failures;
        assert!(run_until(&|| stats().failures > failed), "no failed stage was counted");
        *dec.gpu_stage.sources.lock().unwrap() = sources;
        dec.gpu_experts().unwrap().policy.lock().unwrap().unblock_all();
        let before = stats().promotions;
        assert!(run_until(&|| stats().promotions > before), "no promotion after the sources are back");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A format the backend refuses for promotions leaves the layer unslotted (the whole-layer
    /// path serves it), with a countable refusal, instead of promoting file bytes into slots.
    #[test]
    fn a_refused_format_is_not_slotted() {
        use crate::backend::cpu::{PROBE_OFF, PROBE_Q8_0_GROWS};
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("refused-format");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F16, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 10, None).unwrap();
        probe_mode(PROBE_Q8_0_GROWS);
        let dec = load(&model, model.config().layers * EXPERTS / 2, true);
        let got = decode(&dec, &model, &prompt, 10, Some(&want.tokens)).unwrap();
        probe_mode(PROBE_OFF);
        let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
        eprintln!("refused-format: worst {worst:.3e}, slotted {}", dec.gpu_experts().is_some());
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(worst < 1e-2, "worst difference {worst:.3e}");
    }

    /// Load cost: `install_pool_slots` converts each distinct (format, rows, cols) projection
    /// once (the cache), however many resident experts share it. The tiny model has 8 experts
    /// (2 layers x 4) with 3 projections each at 2 shapes: at most 6 conversions for the pool
    /// install, plus the slot-eligibility probe. Before the cache it was 6 per slot.
    #[test]
    fn load_converts_each_distinct_projection_once() {
        use crate::backend::cpu::{PROBE_CONVERSIONS, PROBE_OFF};
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("count-conversions");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F16, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        probe_mode(PROBE_OFF);
        PROBE_CONVERSIONS.store(0, std::sync::atomic::Ordering::Relaxed);
        let dec = load(&model, model.config().layers * EXPERTS / 2, false);
        let n = PROBE_CONVERSIONS.load(std::sync::atomic::Ordering::Relaxed);
        // Distinct projections: gate/up (inter x hidden) and down (hidden x inter), one format.
        // Bound: one per resident expert (4 slots x 3 = 12) plus one eligibility probe;
        // the cache must do strictly fewer than the uncached 6-per-slot (24).
        eprintln!("count-conversions: {n} host conversions at load for {} slots", model.config().layers * EXPERTS / 2);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(dec.gpu_experts().is_some(), "the probe model must slot");
        assert!(n <= 13, "load did {n} host conversions; expected at most one per resident expert plus one probe");
    }

    /// A staged part larger than its slot cancels before the first byte: the victim stays
    /// resident, the slot is not emptied, and the incoming expert is blocked permanently.
    #[test]
    fn an_oversize_part_cancels_with_the_victim_resident() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("oversize-cancel");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 20, None).unwrap();
        let dec = load(&model, model.config().layers * EXPERTS / 2, true);
        let shared = dec.gpu_experts().unwrap();
        let mut stream = dec.backend.clone().unwrap().create_stream().unwrap();
        let (victim, missing) = {
            let policy = shared.policy.lock().unwrap();
            let victim = policy.resident(0).unwrap();
            let missing: Vec<ExpertKey> = (0..EXPERTS).map(|expert| ExpertKey { layer: victim.layer, expert }).filter(|&k| policy.slot_of(k) == SlotOf::Missing).collect();
            (victim, missing)
        };
        assert!(!missing.is_empty(), "the layer needs an expert without a slot");
        let incoming = missing[0];
        let promo = Promotion { incoming, incoming_bytes: 1, victim, victim_slot: 0, victim_bytes: 1, fill: false };
        let mut parts = stage_parts(&dec.gpu_stage, promo).unwrap();
        // Grow the up part beyond its slot: the size check must fire before any upload.
        let grown = parts[1].bytes.len() + 4096;
        parts[1].bytes.resize(grown, 0xA5);
        let bytes: u64 = parts.iter().map(|p| p.bytes.len() as u64).sum();
        dec.gpu_stage.done.lock().unwrap().push(StagedPromotion { promo, parts, bytes });
        dec.apply_staged_promotions(stream.as_mut()).unwrap();
        let policy = shared.policy.lock().unwrap();
        assert_eq!(policy.slot_of(victim), SlotOf::Resident(0), "victim must stay resident");
        assert_eq!(policy.slot_of(incoming), SlotOf::Missing);
        assert!(policy.is_blocked(incoming), "oversize is permanent: the expert must be blocked");
        assert_eq!(policy.stats().emptied, 0, "no slot may be emptied by a size check");
        drop(policy);
        let bad = slot_mismatches(&dec, &CpuBackend::new());
        let got = decode(&dec, &model, &prompt, 20, Some(&want.tokens)).unwrap();
        let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad.is_empty() && worst < 1e-3, "difference {worst:.3e}, slots {bad:?}");
    }

    /// A slot that a failed upload emptied stays free for several rounds, because staging runs on its own thread. Two promotions into it can then
    /// finish together: the second one has to see that the first took the slot, otherwise two experts read the same weights.
    #[test]
    fn two_fills_of_one_slot_in_a_batch_never_share_it() {
        let _g = crate::gpu_expert_cache::test_lock();
        let dir = scratch("two-fills");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 30, None).unwrap();
        let dec = load(&model, model.config().layers * EXPERTS / 2, false);
        let shared = dec.gpu_experts().unwrap();
        let weights = dec.backend_weights.clone().unwrap();
        let mut stream = dec.backend.clone().unwrap().create_stream().unwrap();
        let promotion = |incoming: ExpertKey, victim: ExpertKey, fill: bool| Promotion { incoming, incoming_bytes: 1, victim, victim_slot: 0, victim_bytes: 1, fill };
        let (victim, missing) = {
            let mut policy = shared.policy.lock().unwrap();
            let victim = policy.resident(0).unwrap();
            let missing: Vec<ExpertKey> = (0..EXPERTS).map(|expert| ExpertKey { layer: victim.layer, expert }).filter(|&k| policy.slot_of(k) == SlotOf::Missing).collect();
            policy.empty_slot(&promotion(missing[0], victim, false));
            (victim, missing)
        };
        assert!(missing.len() >= 2, "the layer needs two experts without a slot");
        dec.null_promotion_slot(stream.as_mut(), &weights, &shared, &promotion(missing[0], victim, false)).unwrap();
        for &incoming in &missing[..2] {
            let promo = promotion(incoming, incoming, true);
            let parts = stage_parts(&dec.gpu_stage, promo).unwrap();
            let bytes = parts.iter().map(|p| p.bytes.len() as u64).sum();
            dec.gpu_stage.done.lock().unwrap().push(StagedPromotion { promo, parts, bytes });
        }
        dec.apply_staged_promotions(stream.as_mut()).unwrap();
        let bad = slot_mismatches(&dec, &CpuBackend::new());
        let got = decode(&dec, &model, &prompt, 30, Some(&want.tokens)).unwrap();
        let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad.is_empty() && worst < 1e-3, "difference {worst:.3e}, slots {bad:?}");
        let policy = shared.policy.lock().unwrap();
        assert_eq!(policy.slot_of(missing[0]), SlotOf::Resident(0));
        assert_eq!(policy.slot_of(missing[1]), SlotOf::Missing);
    }

    /// A promotion whose UP or DOWN upload fails after the gate (or
    /// gate+up) already landed must empty the slot: the victim is missing, the table entry
    /// is null, and the next tokens still match the run without the cache (no silent wrong
    /// numbers from a mixed expert). The CPU probe backend fails the Nth promotion upload.
    #[test]
    fn a_failed_upload_empties_the_slot_and_never_poisons_the_output() {
        use crate::backend::cpu::{PROBE_FAIL_UPLOAD, PROBE_OFF, PROBE_UPLOAD_CALLS};
        let _g = crate::gpu_expert_cache::test_lock();
        for fail_at in [2u64, 3] {
            let dir = scratch(&format!("fail-upload{fail_at}"));
            let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
            let prompt = [1i64, 5, 9, 3, 17, 40];
            let want = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 30, None).unwrap();
            probe_mode(PROBE_OFF);
            let dec = load(&model, model.config().layers * EXPERTS / 2, true);
            // Warm up so the stager has staged its first promotions, then arm the failure
            // for the next promotion's `fail_at`-th upload and decode on with forced tokens.
            decode(&dec, &model, &prompt, 8, Some(&want.tokens)).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(100));
            PROBE_UPLOAD_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
            PROBE_FAIL_UPLOAD.store(fail_at, std::sync::atomic::Ordering::Relaxed);
            let got = decode(&dec, &model, &prompt, 30, Some(&want.tokens)).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(100));
            let mut stream = dec.backend.clone().unwrap().create_stream().unwrap();
            // Keep the probe armed while draining: the stager is asynchronous, so the
            // failing promotion may only be applied here, after the decode above.
            for _ in 0..40 {
                let _ = dec.apply_staged_promotions(stream.as_mut());
                if dec.gpu_experts().unwrap().policy.lock().unwrap().stats().emptied >= 1 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            PROBE_FAIL_UPLOAD.store(0, std::sync::atomic::Ordering::Relaxed);
            // And the tokens after the emptying still match the run without the cache.
            let after = decode(&dec, &model, &prompt, 10, Some(&want.tokens)).unwrap();
            let worst_after = after.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            assert!(worst_after < 1e-3, "fail at upload {fail_at}: tokens after the emptying differ by {worst_after:.3e}");
            for (i, (g, w)) in got.logits.iter().zip(&want.logits).enumerate() {
                let (d, at) = relative_difference(g, w);
                if d > 1e-3 {
                    eprintln!("fail-upload{fail_at} step {i}: difference {d:.3e} at logit {at}");
                }
            }
            let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            let stats = dec.gpu_experts().unwrap().policy.lock().unwrap().stats();
            eprintln!("fail-upload{fail_at}: worst {worst:.3e}, emptied {}, failures {}, promotions {}", stats.emptied, stats.failures, stats.promotions);
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let _ = std::fs::remove_dir_all(&dir);
            {
                let bad = slot_mismatches(&dec, &CpuBackend::new());
                assert!(bad.is_empty(), "fail at upload {fail_at}: pool slots disagree with the policy: {bad:?}");
            }
            assert!(worst < 1e-3, "fail at upload {fail_at}: difference {worst:.3e} (a mixed expert computed silently)");
            assert!(stats.emptied >= 1, "fail at upload {fail_at}: the promotion must empty its slot (emptied {})", stats.emptied);
        }
    }
}

#[cfg(test)]
mod embedding_shard_tests {
    use super::*;

    fn shard_table_file(mode: crate::expert_cache::TableMode, tag: &str) -> (std::path::PathBuf, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!("fllm-emb-shard-{tag}-{mode:?}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("table.gguf");
        let mut bytes = Vec::new();
        for r in 0..8u32 {
            let v = r as f32;
            for x in [v, v + 0.5, -v, 2.0 * v] { bytes.extend_from_slice(&x.to_ne_bytes()); }
        }
        // Pad past one aligned block: a queued row read rounds out to whole aligned blocks.
        let mut file_bytes = bytes.clone();
        file_bytes.resize(8192, 0);
        std::fs::write(&path, &file_bytes).unwrap();
        (path, bytes)
    }

    fn shard_embedding_for(path: &std::path::Path, bytes: &[u8], mode: crate::expert_cache::TableMode) -> Embedding {
        let row_bytes = 16usize;
        let plan = crate::table_read::TablePlan { mode, chosen: mode, why: String::new(), table_bytes: bytes.len() as u64, probe_rows_per_sec: None };
        let ram = if mode == crate::expert_cache::TableMode::Ram { Some(bytes.to_vec()) } else { None };
        let table = crate::table_read::TableReader::new(plan, Some(path.to_path_buf()), 0, row_bytes, ram);
        Embedding {
            data: fllm_gguf_probe::TensorBytes::from_vec(bytes.to_vec()),
            kind: 0, row_bytes, rows: 8, cols: 4, first_row: 0, held: 8, inverse: None,
            table: Some(Arc::new(table)),
        }
    }

    #[test]
    fn vocabulary_shard_reads_its_own_rows_in_ram_direct_and_cached() {
        for mode in [crate::expert_cache::TableMode::Ram, crate::expert_cache::TableMode::Direct, crate::expert_cache::TableMode::Cached] {
            let (path, bytes) = shard_table_file(mode, "v1");
            let world = crate::comm::local::LocalComm::world(2);
            let path2 = path.clone();
            let bytes2 = bytes.clone();
            let results = crate::comm::local::run_ranks(&world, |rank, comm| -> Result<Vec<Vec<f32>>, String> {
                let cfg = crate::parallel::config::ParallelConfig { tp: 2, vocab_parallel_embedding: true, ..Default::default() };
                let ctx = crate::parallel::ParCtx::new_host(Arc::new(cfg), rank, comm)?;
                let mut emb = shard_embedding_for(&path2, &bytes2, mode);
                super::par_shard::shard_embedding(&ctx, &mut emb)?;
                // Rank 1 holds rows 4..8, rank 0 rows 0..4. Ask for row 5 (rank 1's own) and row 1.
                // Ask for this rank's second row (global 1 on rank 0, global 5 on rank 1) and the other rank's row.
                let (mine, theirs) = if rank == 0 { (1usize, 5usize) } else { (5usize, 1usize) };
                let own = emb.row(mine)?;
                let other = emb.row(theirs)?;
                let many = emb.rows(&[theirs, mine + 1])?;
                Ok(vec![own, other, many[0].clone(), many[1].clone()])
            }).unwrap();
            let rank1 = &results[1];
            assert_eq!(rank1[0], vec![5.0, 5.5, -5.0, 10.0], "{mode:?} rank 1 row 5 must be its own row, not rank 0's row 1");
            assert_eq!(rank1[1], vec![0.0; 4], "{mode:?} rank 1 row of rank 0 is zeros");
            assert_eq!(rank1[2], vec![0.0; 4], "{mode:?} rows() other-rank entry is zeros, never a read of another rank's row");
            assert_eq!(rank1[3], vec![6.0, 6.5, -6.0, 12.0], "{mode:?} rows() own entry");
            let rank0 = &results[0];
            assert_eq!(rank0[0], vec![1.0, 1.5, -1.0, 2.0], "{mode:?} rank 0 row 1");
            assert_eq!(rank0[3], vec![2.0, 2.5, -2.0, 4.0], "{mode:?} rank 0 rows() own entry");
            let _ = std::fs::remove_file(&path);
        }
    }
}
