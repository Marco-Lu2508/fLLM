//! Qwen3.8-Flash-Next on the host (see `rust/checkpoint/src/qwen4_exp.rs` for the model and the tensor names).
//!
//! The layers are those of Qwen3.5: gated delta layers (`delta_forward`) and gated softmax attention over the ordinary KV pools, and the
//! softmax MoE (`ffn_forward`). Around them this model keeps `hc` residual streams per token. Instead of a norm in front of a block, a gate
//! reads the normalised streams and mixes them into the block input; the block output is added to every stream with its own weight.
//! Delta layers with an n-gram embedding first add a gated, convolved lexical feature to every stream; attention layers attend only to
//! the best blocks of tokens that a small indexer picks (and to the unfinished last block).
//!
//! What a sequence keeps besides the KV pools and the delta states lives in `Qwen4Model::seqs`, keyed like the recurrent states by the first
//! KV block: the last token ids and the convolution history of every n-gram layer, and the indexer keys of every attention layer.
use super::*;
use std::collections::HashMap;

mod device;
pub(super) use device::{DeviceQwen4, Q4Step};
use std::sync::Mutex;

/// Gate of a block: reads the normalised streams, mixes them into one input and weights the injection of the block output.
struct Gate {
    norm: Vec<f32>,
    down: Linear,
    up: Linear,
    inject: Option<Linear>,
}

struct Indexer {
    /// The query projection (`heads x dim` rows) and the key projection (`dim` rows). fLLM's own files fuse them in
    /// `indexer.qk`, llama.cpp's keep `indexer.q_proj` and `indexer.k_proj` apart.
    split: (Linear, Linear),
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// Per-layer hashed n-gram embedding added to the streams.
struct Ple {
    embedding: Embedding,
    /// Head vocabulary sizes and their offsets in the table.
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    multipliers: Vec<i64>,
    key: Linear,
    value: Linear,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `channels x kernel`
    conv: Vec<f32>,
}

struct Q4Layer {
    attn: Gate,
    ffn: Gate,
    indexer: Option<Indexer>,
    ple: Option<Ple>,
}

/// The Qwen3.8-Flash-Next NextN (multi-token prediction) block: a hyper-connection layer like a trunk layer, fed by the
/// concatenation of the normalised embedding of the next token and the normalised hidden streams of the previous token
/// (`eh_proj`, split at run time into its embedding and hidden halves). The streams persist across chained drafts: each
/// step adds the block output to the streams through the gates and collapses them through the head mixer for the logits.
pub(crate) struct Qwen4Mtp {
    projection: Linear,
    embedding_norm: Vec<f32>,
    hidden_norm: Vec<f32>,
    attn_gate: Gate,
    ffn_gate: Gate,
    head_gate: Gate,
    /// The block's attention and MoE live as layer 0 of the one-layer decoder this block was loaded with;
    /// this index names that layer.
    layer_index: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct PleState {
    pub(super) len: usize,
    /// The last `ngram - 1` token ids (the end-of-sequence id before the first token).
    pub(super) ids: Vec<i64>,
    /// The last `(kernel - 1) * dilation` inputs of the convolution, oldest first.
    pub(super) hist: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct IndexState {
    pub(super) len: usize,
    /// Raw indexer key of every token.
    pub(super) raw: Vec<f32>,
    /// Pooled, normalised and rotated key of every finished block.
    pub(super) blocks: Vec<f32>,
}

struct SeqState {
    used: u64,
    ple: Vec<Option<PleState>>,
    index: Vec<Option<IndexState>>,
}

#[derive(Default)]
struct Store {
    clock: u64,
    map: HashMap<i64, SeqState>,
}

/// A copy of what one sequence keeps in [`Qwen4Model::seqs`] (n-gram ids and convolution history per n-gram layer, indexer keys per
/// attention layer), taken before draft tokens are verified and put back when some of them are rejected.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Q4Snapshot {
    pub(super) ple: Vec<Option<PleState>>,
    pub(super) index: Vec<Option<IndexState>>,
}

impl Q4Snapshot {
    /// Memory held by the copy.
    pub(super) fn bytes(&self) -> usize {
        let ple: usize = self.ple.iter().flatten().map(|p| p.ids.len() * 8 + p.hist.len() * 4).sum();
        let index: usize = self.index.iter().flatten().map(|i| (i.raw.len() + i.blocks.len()) * 4).sum();
        ple + index
    }
}

impl Store {
    fn snapshot(&self, first: i64) -> Option<Q4Snapshot> {
        self.map.get(&first).map(|seq| Q4Snapshot { ple: seq.ple.clone(), index: seq.index.clone() })
    }

    /// Makes the entry of `first` equal to `snapshot`, evicting the least recently used sequence when `capacity` is reached.
    fn restore(&mut self, first: i64, snapshot: &Q4Snapshot, capacity: usize) {
        self.clock += 1;
        let clock = self.clock;
        if !self.map.contains_key(&first) && self.map.len() >= capacity {
            if let Some(oldest) = self.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                self.map.remove(&oldest);
            }
        }
        self.map.insert(first, SeqState { used: clock, ple: snapshot.ple.clone(), index: snapshot.index.clone() });
    }
}

pub(super) struct Qwen4Model {
    layers: Vec<Q4Layer>,
    head: Gate,
    seqs: Mutex<Store>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// RMS norm over every group of `group` values of each row of `x` (rows of `weight.len()` values), with the per-value `weight`.
fn group_rms(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    for row in out.chunks_exact_mut(weight.len()) {
        for (g, chunk) in row.chunks_exact_mut(group).enumerate() {
            let inv = (chunk.iter().map(|v| v * v).sum::<f32>() / group as f32 + eps).sqrt().recip();
            for (j, v) in chunk.iter_mut().enumerate() {
                *v *= inv * weight[g * group + j];
            }
        }
    }
    out
}

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The `count`-th prime after `start`.
fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Odd multipliers of the hash of the PLE layer `ordinal` (the position among the PLE layers).
fn layer_multipliers(vocab: u64, ngram: usize, ordinal: u64, seed: u64) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let half_bound = (max_long / vocab.max(1) / 2).max(1);
    let base_seed = seed + 10007 * ordinal;
    (0..ngram as u64)
        .map(|index| {
            let value = base_seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(index + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

impl Gate {
    fn load(model: &GgufModel, p: &str, hc: usize, lowrank: usize, hidden: usize, inject: bool) -> Result<Self, String> {
        let mapping = model.mapping();
        let load = |name: &str, rows: usize, cols: usize| -> Result<Linear, String> {
            let mut l = Linear::load(mapping, name, rows, cols)?;
            l.replace_weights(model.adapted_projection(&format!("{name}.weight")))?;
            l.enable_fast_cpu();
            Ok(l)
        };
        let width = hc * hidden;
        Ok(Self {
            norm: vector(mapping, &format!("{p}_norm.weight"), width)?,
            down: load(&format!("{p}_down"), lowrank, width)?,
            up: load(&format!("{p}_up"), width, lowrank)?,
            inject: if inject { Some(load(&format!("{p}_inject"), hc, width)?) } else { None },
        })
    }

    /// `(block input, injection weights)` for the streams (rows x hc x hidden): the input is the mean over the streams of the normalised
    /// streams times their sigmoid gates (rows x hidden); the injection weights are `2 * sigmoid(...)` per stream (rows x hc).
    fn mix(&self, streams: &[f32], hc: usize, hidden: usize, eps: f32) -> Result<(Vec<f32>, Vec<f32>), String> {
        let rows = streams.len() / (hc * hidden);
        let normed = group_rms(streams, &self.norm, hidden, eps);
        let mut low = self.down.forward(&normed)?;
        low.iter_mut().for_each(|v| *v = silu(*v / hc as f32));
        let mut gates = self.up.forward(&low)?;
        // vector exponential: the scalar sigmoid of 4 x 2560 gates per token was a tenth of a millisecond of every mix
        crate::cpu_elementwise::sigmoid(&mut gates);
        let mut input = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let out = &mut input[r * hidden..(r + 1) * hidden];
            for n in 0..hc {
                let at = (r * hc + n) * hidden;
                for d in 0..hidden {
                    out[d] += gates[at + d] * normed[at + d] / hc as f32;
                }
            }
        }
        let inject = match &self.inject {
            Some(l) => {
                let mut w = l.forward(&normed)?;
                w.iter_mut().for_each(|v| *v = 2.0 * sigmoid(*v / hc as f32));
                w
            }
            None => Vec::new(),
        };
        Ok((input, inject))
    }
}

/// `streams[r][n] += branch[r] * weights[r][n]`
fn inject(streams: &mut [f32], branch: &[f32], weights: &[f32], hc: usize, hidden: usize) {
    for (r, row) in branch.chunks_exact(hidden).enumerate() {
        for n in 0..hc {
            let w = weights[r * hc + n];
            let at = (r * hc + n) * hidden;
            streams[at..at + hidden].iter_mut().zip(row).for_each(|(s, b)| *s += b * w);
        }
    }
}

impl Qwen4Model {
    pub(super) fn load(model: &GgufModel, cfg: &ModelConfig) -> Result<Self, String> {
        let qc = cfg.qwen4.as_ref().ok_or("not a Qwen3.8-Flash-Next model")?;
        let mapping = model.mapping();
        let (hidden, hc) = (cfg.hidden, qc.hc);
        let width = hc * hidden;
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut ordinal = 0u64;
        for i in 0..cfg.layers {
            let p = format!("blk.{i}");
            let load = |name: &str, rows: usize, cols: usize| -> Result<Linear, String> {
                let mut l = Linear::load(mapping, &format!("{p}.{name}"), rows, cols)?;
                l.replace_weights(model.adapted_projection(&format!("{p}.{name}.weight")))?;
                l.enable_fast_cpu();
                Ok(l)
            };
            let indexer = match qc.indexer {
                Some((heads, dim, _, _)) if has_tensor(mapping, &format!("{p}.indexer.qk.weight")) || has_tensor(mapping, &format!("{p}.indexer.q_proj.weight")) => {
                    let split = if has_tensor(mapping, &format!("{p}.indexer.qk.weight")) {
                        let name = format!("{p}.indexer.qk.weight");
                        let adapted = model.adapted_projection(&name);
                        let part = |first: usize, rows: usize| -> Result<Linear, String> {
                            let mut l = Linear::load_rows(mapping, &name, None, first, rows, hidden)?;
                            l.replace_weights(adapted.as_ref().map(|all| all[first * hidden..(first + rows) * hidden].to_vec()))?;
                            l.enable_fast_cpu();
                            Ok(l)
                        };
                        (part(0, heads * dim)?, part(heads * dim, dim)?)
                    } else {
                        (load("indexer.q_proj", heads * dim, hidden)?, load("indexer.k_proj", dim, hidden)?)
                    };
                    Some(Indexer {
                        split,
                        q_norm: vector(mapping, &format!("{p}.indexer.q_norm.weight"), dim)?,
                        k_norm: vector(mapping, &format!("{p}.indexer.k_norm.weight"), dim)?,
                    })
                }
                _ => None,
            };
            let ple = if qc.ple.get(i).copied().unwrap_or(false) {
                let heads = (qc.ngram - 1) * qc.heads_per_ngram;
                let head_dim = qc.ple_embed / heads;
                let (mut sizes, mut offsets, mut total) = (Vec::with_capacity(heads), Vec::with_capacity(heads), 0u64);
                let mut multipliers = None;
                if let Some(tables) = &qc.tables {
                    // llama.cpp files carry the hash constants of their single n-gram table
                    if ordinal > 0 {
                        return Err("the file carries the n-gram hash constants of one layer, but several layers have an n-gram embedding".into());
                    }
                    if tables.sizes.len() < heads || tables.offsets.len() < heads || tables.multipliers.len() < qc.ngram {
                        return Err(format!("the n-gram hash constants are too short for {heads} heads of an n-gram of {}", qc.ngram));
                    }
                    sizes.extend_from_slice(&tables.sizes[..heads]);
                    offsets.extend_from_slice(&tables.offsets[..heads]);
                    total = (0..heads).map(|h| tables.offsets[h] + tables.sizes[h]).max().unwrap_or(0);
                    multipliers = Some(tables.multipliers[..qc.ngram].to_vec());
                } else {
                    for h in 0..heads as u64 {
                        let size = nth_prime_after(qc.vocab_base - 1, ordinal * heads as u64 + h + 1);
                        sizes.push(size);
                        offsets.push(total);
                        total += size;
                    }
                }
                let embedding = Embedding::load_with_cols(model, &format!("{p}.ple_embd.weight"), head_dim)?;
                if (embedding.rows as u64) < total {
                    return Err(format!("layer {i}: the n-gram embedding has {} rows, the hash needs {total}", embedding.rows));
                }
                let state = Ple {
                    embedding,
                    sizes,
                    offsets,
                    multipliers: multipliers.unwrap_or_else(|| layer_multipliers(qc.vocab, qc.ngram, ordinal, qc.seed)),
                    key: load("ple_key", width, qc.ple_embed)?,
                    value: load("ple_value", hidden, qc.ple_embed)?,
                    norm_key: vector(mapping, &format!("{p}.ple_norm_key.weight"), width)?,
                    norm_query: vector(mapping, &format!("{p}.ple_norm_query.weight"), width)?,
                    norm_conv: vector(mapping, &format!("{p}.ple_norm_conv.weight"), width)?,
                    conv: vector(mapping, &format!("{p}.ple_conv.weight"), width * qc.ple_kernel)?,
                };
                ordinal += 1;
                Some(state)
            } else {
                None
            };
            layers.push(Q4Layer {
                attn: Gate::load(model, &format!("{p}.hc_attn"), hc, qc.lowrank, hidden, true)?,
                ffn: Gate::load(model, &format!("{p}.hc_ffn"), hc, qc.lowrank, hidden, true)?,
                indexer,
                ple,
            });
        }
        Ok(Self { layers, head: Gate::load(model, "output_hc", hc, qc.lowrank, hidden, false)?, seqs: Mutex::new(Store::default()) })
    }

    /// Copies what the sequence whose first KV block is `first` keeps. `None`: it holds nothing yet.
    pub(super) fn snapshot(&self, first: i64) -> Result<Option<Q4Snapshot>, String> {
        Ok(self.seqs.lock().map_err(|_| "state lock poisoned")?.snapshot(first))
    }

    /// Puts a copy taken by [`Self::snapshot`] back (`None`: the sequence held nothing then, so it holds nothing now).
    pub(super) fn restore(&self, first: i64, snapshot: Option<&Q4Snapshot>, capacity: usize) -> Result<(), String> {
        let mut store = self.seqs.lock().map_err(|_| "state lock poisoned")?;
        match snapshot {
            Some(snapshot) => store.restore(first, snapshot, capacity),
            None => {
                store.map.remove(&first);
            }
        }
        Ok(())
    }

    /// Per-layer: carries a token indexer (for the KV-resident qualifier).
    pub(super) fn indexer_layers(&self) -> Vec<bool> {
        self.layers.iter().map(|l| l.indexer.is_some()).collect()
    }

    /// Forgets what a finished sequence kept.
    pub(super) fn forget(&self, first: i64) {
        if let Ok(mut store) = self.seqs.lock() {
            store.map.remove(&first);
        }
    }
}

impl RustDecoder {
    /// The runs of consecutive tokens of each sequence: `(first row, end row, first KV block, position of the first row)`.
    pub(super) fn q4_runs(&self, tables: &[i64], lengths: &[i64]) -> Vec<(usize, usize, i64, usize)> {
        let rows = lengths.len();
        let mut out = Vec::new();
        let mut start = 0;
        while start < rows {
            let first = tables[start * self.stride];
            let position = lengths[start] as usize - 1;
            let mut end = start + 1;
            while end < rows && tables[end * self.stride] == first && lengths[end] == lengths[end - 1] + 1 {
                end += 1;
            }
            out.push((start, end, first, position));
            start = end;
        }
        out
    }

    /// The state of a sequence (created on demand, the oldest one is dropped when the store is full).
    fn q4_seq<'a>(&self, store: &'a mut Store, first: i64) -> &'a mut SeqState {
        store.clock += 1;
        let clock = store.clock;
        if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
            if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                store.map.remove(&oldest);
            }
        }
        let layers = self.cfg.layers;
        let seq = store.map.entry(first).or_insert_with(|| SeqState { used: clock, ple: (0..layers).map(|_| None).collect(), index: (0..layers).map(|_| None).collect() });
        seq.used = clock;
        seq
    }

    /// All layers of a Qwen3.8-Flash-Next model for a batch: `x` holds the embeddings (rows x hidden); the result is the collapsed stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qwen4_layers(&self, x: &[f32], ids: &[i64], positions: &[usize], tables: &[i64], lengths: &[i64], key: &mut [u16], value: &mut [u16]) -> Result<Vec<f32>, String> {
        let (cfg, model) = (&self.cfg, self.qwen4.as_deref().ok_or("Qwen3.8-Flash-Next weights missing")?);
        let qc = cfg.qwen4.as_ref().ok_or("Qwen3.8-Flash-Next configuration missing")?;
        let (rows, hidden, hc) = (positions.len(), cfg.hidden, qc.hc);
        let mut streams = Vec::with_capacity(rows * hc * hidden);
        for r in 0..rows {
            for _ in 0..hc {
                streams.extend_from_slice(&x[r * hidden..(r + 1) * hidden]);
            }
        }
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        for (i, (layer, ql)) in self.layers.iter().zip(&model.layers).enumerate() {
            if let Some(ple) = &ql.ple {
                let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PLE);
                let add = self.q4_ple(model, qc, i, ple, &streams, ids, tables, lengths)?;
                dump_layer("ple", i, &add);
                streams.iter_mut().zip(&add).for_each(|(s, a)| *s += a);
            }
            let mixed = {
                let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::MIX);
                ql.attn.mix(&streams, hc, hidden, cfg.eps)?
            };
            let (normed, weights) = mixed;
            let branch = match &layer.attn {
                Attn::Linear(delta) => {
                    let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::DELTA);
                    self.delta_forward(delta, &layer.out, i, &normed, tables, lengths)?
                }
                Attn::Std { .. } => {
                    let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::ATTENTION);
                    self.q4_attention(model, qc, i, layer, ql, &normed, positions, tables, lengths, key, value)?
                }
                _ => return Err("a Qwen3.8-Flash-Next layer that is neither delta nor attention".into()),
            };
            dump_layer("branch", i, &branch);
            {
                let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::INJECT);
                inject(&mut streams, &branch, &weights, hc, hidden);
            }
            let mixed = {
                let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::MIX);
                ql.ffn.mix(&streams, hc, hidden, cfg.eps)?
            };
            let (normed, weights) = mixed;
            let mlp = self.ffn_forward(i, layer, &normed, &mut workspace)?;
            {
                let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::INJECT);
                inject(&mut streams, &mlp, &weights, hc, hidden);
            }
            dump_layer("ffn", i, &streams);
        }
        let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::MIX);
        Ok(model.head.mix(&streams, hc, hidden, cfg.eps)?.0)
    }

    /// Gated softmax attention of one layer over the selected tokens; returns the projected output (rows x hidden).
    #[allow(clippy::too_many_arguments)]
    fn q4_attention(&self, model: &Qwen4Model, qc: &crate::config::Qwen4Config, i: usize, layer: &Layer, ql: &Q4Layer, normed: &[f32], positions: &[usize], tables: &[i64], lengths: &[i64], key: &mut [u16], value: &mut [u16]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let Attn::Std { q: qp, k: kp, v: vp } = &layer.attn else {
            return Err("not an attention layer".into());
        };
        let rows = positions.len();
        let (dk, dv) = (cfg.layer_head_dim(i), cfg.layer_value_dim(i));
        let (heads, kv_heads) = (cfg.layer_heads(i), cfg.layer_kv_heads(i));
        let (kv_k, kv_v) = (kv_heads * dk, kv_heads * dv);
        let rope_dims = cfg.layer_rope_dims(i);
        let table = &self.rope[layer.rope_table];
        let mut qkv = Linear::forward_group(&[qp, kp, vp], normed)?.into_iter();
        let (mut q, mut k, v) = qkv.next().zip(qkv.next()).zip(qkv.next()).map(|((q, k), v)| (q, k, v)).ok_or("attention projection group")?;
        // fLLM's converter writes all queries of a token, then all gates; llama.cpp's files keep each head's query and gate side by side
        let mut gate = Vec::new();
        if layer.output_gate {
            let width = heads * dk;
            let per_head = cfg.arch.starts_with("qwen35");
            let (mut plain, mut gates) = (Vec::with_capacity(rows * width), Vec::with_capacity(rows * width));
            for row in q.chunks_exact(2 * width) {
                if per_head {
                    for h in 0..heads {
                        plain.extend_from_slice(&row[h * 2 * dk..h * 2 * dk + dk]);
                        gates.extend_from_slice(&row[h * 2 * dk + dk..(h + 1) * 2 * dk]);
                    }
                } else {
                    plain.extend_from_slice(&row[..width]);
                    gates.extend_from_slice(&row[width..]);
                }
            }
            q = plain;
            gate = gates;
        }
        qk_norm_cpu(&mut q, layer.q_norm.as_deref(), layer.q_norm_bias.as_deref(), cfg.eps);
        qk_norm_cpu(&mut k, layer.k_norm.as_deref(), layer.k_norm_bias.as_deref(), cfg.eps);
        if cfg.layer_rotates(i) {
            apply_rope(&mut q, heads, dk, rope_dims, cfg.rope.neox, positions, table);
            apply_rope(&mut k, kv_heads, dk, rope_dims, cfg.rope.neox, positions, table);
        }
        let (fmt_k, fmt_v) = self.kv_formats();
        let (key_region, value_region) = (self.key_region(i), self.value_region(i));
        for (r, &position) in positions.iter().enumerate() {
            let block = tables[r * self.stride + position / self.block_size] as usize;
            let slot = block * self.block_size + position % self.block_size;
            self.write_cache(key, key_region, slot, &k[r * kv_k..(r + 1) * kv_k], fmt_k);
            self.write_cache(value, value_region, slot, &v[r * kv_v..(r + 1) * kv_v], fmt_v);
        }
        // `FLLM_DSA=dense` attends to every key (an approximation: the model selects blocks)
        let selection = match (&ql.indexer, qc.indexer) {
            (Some(ix), Some(shape)) if !self.dsa_dense => Some(self.q4_select(model, ix, shape, i, layer, normed, positions, tables, lengths)?),
            _ => None,
        };
        let mut attn = self.attention_selected(i, &q, key, value, tables, lengths, selection.as_deref());
        if !gate.is_empty() {
            attn.iter_mut().zip(&gate).for_each(|(a, g)| *a *= cfg.attn_gate.apply(*g));
        }
        layer.out.forward(&attn)
    }

    /// The tokens every query row attends to: the tokens of the best `budget / ratio` finished blocks (scored by the indexer: the sum over
    /// its heads of `relu(query . block key)`, ties to the earlier block) plus the tokens of the unfinished last block. `None` while all
    /// finished blocks fit.
    #[allow(clippy::too_many_arguments)]
    fn q4_select(&self, model: &Qwen4Model, ix: &Indexer, shape: (usize, usize, usize, usize), i: usize, layer: &Layer, normed: &[f32], positions: &[usize], tables: &[i64], lengths: &[i64]) -> Result<Vec<Option<Vec<u32>>>, String> {
        let cfg = &self.cfg;
        let (heads, dim, budget, ratio) = shape;
        let rows = positions.len();
        let rope_dims = cfg.layer_rope_dims(i);
        let table = &self.rope[layer.rope_table];
        let mut queries = ix.split.0.forward(normed)?;
        let raw = ix.split.1.forward(normed)?;
        rms(&mut queries, &ix.q_norm, cfg.eps);
        apply_rope(&mut queries, heads, dim, rope_dims, cfg.rope.neox, positions, table);
        let topk = budget / ratio;
        let mut selection: Vec<Option<Vec<u32>>> = vec![None; rows];
        let mut store = model.seqs.lock().map_err(|_| "state lock poisoned")?;
        for (start, end, first, position) in self.q4_runs(tables, lengths) {
            let seq = self.q4_seq(&mut store, first);
            if position == 0 {
                seq.index[i] = None;
            }
            let state = seq.index[i].get_or_insert_with(IndexState::default);
            if state.len != position {
                return Err(format!("token indexer state out of sync (holds {} tokens, got position {position})", state.len));
            }
            for t in start..end {
                state.raw.extend_from_slice(&raw[t * dim..(t + 1) * dim]);
                state.len += 1;
                let n = state.len;
                if n.is_multiple_of(ratio) {
                    let mut pooled = vec![0.0f32; dim];
                    for token in n - ratio..n {
                        pooled.iter_mut().zip(&state.raw[token * dim..(token + 1) * dim]).for_each(|(p, v)| *p += v);
                    }
                    pooled.iter_mut().for_each(|p| *p /= ratio as f32);
                    rms(&mut pooled, &ix.k_norm, cfg.eps);
                    apply_rope(&mut pooled, 1, dim, rope_dims, cfg.rope.neox, &[n - ratio], table);
                    state.blocks.extend_from_slice(&pooled);
                }
                let complete = n / ratio;
                if complete <= topk {
                    continue;
                }
                let scale = (dim as f32).sqrt().recip();
                let score: Vec<f32> = (0..complete)
                    .map(|b| {
                        let block = &state.blocks[b * dim..(b + 1) * dim];
                        (0..heads).map(|h| compute::dot(&queries[(t * heads + h) * dim..(t * heads + h + 1) * dim], block).max(0.0)).sum::<f32>() * scale
                    })
                    .collect();
                let mut order: Vec<usize> = (0..complete).collect();
                order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
                order.truncate(topk);
                order.sort_unstable();
                let mut tokens: Vec<u32> = order.iter().flat_map(|&b| (b * ratio..(b + 1) * ratio).map(|p| p as u32)).collect();
                tokens.extend((complete * ratio..n).map(|p| p as u32));
                selection[t] = Some(tokens);
            }
        }
        Ok(selection)
    }

    /// The rows of the n-gram table that every head of every token reads (`rows x heads` ids, token by token), hashed from the last `ngram` token ids of
    /// the sequence; advances the token history of PLE layer `i`. `history`: the state also keeps the convolution history (the host path; the device keeps
    /// that in its state buffers).
    #[allow(clippy::too_many_arguments)]
    fn q4_ple_ids(&self, model: &Qwen4Model, qc: &crate::config::Qwen4Config, i: usize, ple: &Ple, ids: &[i64], tables: &[i64], lengths: &[i64], history: bool) -> Result<Vec<i64>, String> {
        let width = qc.hc * self.cfg.hidden;
        let context = qc.ngram - 1;
        let heads = context * qc.heads_per_ngram;
        let eos = qc.eos;
        let hist_len = if history { (qc.ple_kernel - 1) * qc.ngram * width } else { 0 };
        let mut store = model.seqs.lock().map_err(|_| "state lock poisoned")?;
        let mut rows_of = vec![0i64; lengths.len() * heads];
        for (start, end, first, position) in self.q4_runs(tables, lengths) {
            let seq = self.q4_seq(&mut store, first);
            if position == 0 {
                seq.ple[i] = None;
            }
            let state = seq.ple[i].get_or_insert_with(|| PleState { len: 0, ids: vec![eos; context], hist: vec![0.0; hist_len] });
            if state.len != position {
                return Err(format!("n-gram state out of sync (holds {} tokens, got position {position})", state.len));
            }
            let mut tokens = state.ids.clone();
            tokens.extend_from_slice(&ids[start..end]);
            for t in 0..end - start {
                let at = context + t;
                // a token only sees the ones after the last end-of-sequence token
                let shifted: Vec<i64> = (0..qc.ngram)
                    .map(|s| if s == 0 || !tokens[at - s..at].contains(&eos) { tokens[at - s] } else { eos })
                    .collect();
                for n in 2..=qc.ngram {
                    let mut mixed = shifted[0].wrapping_mul(ple.multipliers[0]);
                    for (token, multiplier) in shifted.iter().zip(&ple.multipliers).take(n).skip(1) {
                        mixed ^= token.wrapping_mul(*multiplier);
                    }
                    for h in 0..qc.heads_per_ngram {
                        let head = (n - 2) * qc.heads_per_ngram + h;
                        rows_of[(start + t) * heads + head] = (mixed.rem_euclid(ple.sizes[head] as i64) as u64 + ple.offsets[head]) as i64;
                    }
                }
            }
            state.len += end - start;
            state.ids = tokens[tokens.len() - context..].to_vec();
        }
        Ok(rows_of)
    }

    /// The feature of the hashed n-gram embedding of PLE layer `i` for every stream (rows x hc x hidden).
    #[allow(clippy::too_many_arguments)]
    fn q4_ple(&self, model: &Qwen4Model, qc: &crate::config::Qwen4Config, i: usize, ple: &Ple, streams: &[f32], ids: &[i64], tables: &[i64], lengths: &[i64]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let (rows, hidden, hc) = (lengths.len(), cfg.hidden, qc.hc);
        let width = hc * hidden;
        let heads = (qc.ngram - 1) * qc.heads_per_ngram;
        let head_dim = qc.ple_embed / heads;
        let dilation = qc.ngram;
        let runs = self.q4_runs(tables, lengths);
        // the hashed embedding rows of every token
        let row_ids = self.q4_ple_ids(model, qc, i, ple, ids, tables, lengths, true)?;
        let mut embeddings = vec![0.0f32; rows * qc.ple_embed];
        // one deep queue for every row of this token's chunk when the table is read directly
        let gathered = ple.embedding.rows(&row_ids.iter().map(|&id| id as usize).collect::<Vec<_>>())?;
        for (slot, row) in gathered.iter().enumerate() {
            embeddings[slot * head_dim..(slot + 1) * head_dim].copy_from_slice(row);
        }
        let mut store = model.seqs.lock().map_err(|_| "state lock poisoned")?;
        let key = group_rms(&ple.key.forward(&embeddings)?, &ple.norm_key, hidden, cfg.eps);
        let value = ple.value.forward(&embeddings)?;
        let query = group_rms(streams, &ple.norm_query, hidden, cfg.eps);
        let mut gated = vec![0.0f32; rows * width];
        for r in 0..rows {
            for n in 0..hc {
                let at = (r * hc + n) * hidden;
                let dot: f32 = key[at..at + hidden].iter().zip(&query[at..at + hidden]).map(|(a, b)| a * b).sum();
                let gate = dot / (hidden as f32).sqrt();
                let gate = gate.abs().max(1e-6).sqrt() * if gate == 0.0 { 0.0 } else { gate.signum() };
                let g = sigmoid(gate);
                for d in 0..hidden {
                    gated[at + d] = g * value[r * hidden + d];
                }
            }
        }
        let normed = group_rms(&gated, &ple.norm_conv, hidden, cfg.eps);
        let kernel = qc.ple_kernel;
        let mut out = gated;
        for &(start, end, first, position) in &runs {
            let seq = self.q4_seq(&mut store, first);
            let state = seq.ple[i].as_mut().ok_or("n-gram state vanished")?;
            // `state.len` was advanced above: the history belongs to the tokens before this run
            let _ = position;
            let n = end - start;
            let mut ext = state.hist.clone();
            ext.extend_from_slice(&normed[start * width..end * width]);
            for t in 0..n {
                for c in 0..width {
                    let mut sum = 0.0f32;
                    for j in 0..kernel {
                        sum += ple.conv[c * kernel + j] * ext[(t + j * dilation) * width + c];
                    }
                    out[(start + t) * width + c] += silu(sum);
                }
            }
            state.hist = ext[n * width..].to_vec();
        }
        Ok(out)
    }
}

impl RustDecoder {
    /// The prefix (`blk.N`) of a Qwen3.8-Flash-Next NextN block in `mapping`, or `None` when the file carries none.
    /// Real files (`qwen4exp`) store the block after the trunk at `blk.<block_count - 1>` with its layer tensors
    /// under that prefix and the NextN extras under `blk.<N>.nextn.*`; a separate sidecar file stores block 0 the
    /// same way. Detection keys on the head mixer (`nextn.hc_head_down`), which only the NextN block carries.
    /// Rank of a sidecar candidate path when several files beside the model could serve as its NextN block.
    /// Lower is tried first. The repository layout puts the block under `MTP/` (the layout
    /// `unsloth/Qwen3.8-Flash-Next-GGUF` publishes); a file in the model's own folder ranks next, then a
    /// `mtp/` folder. A `-shared` file (the shared-expert variant) outranks the plain file of the same
    /// quantization, which outranks a coarser quantization: within the candidates that fit, the most
    /// complete and precise block goes first. The file name breaks the remaining ties, so the choice is
    /// stable. (Names are matched on the path tail, case-insensitively.)
    pub(crate) fn mtp_candidate_rank(path: &str) -> u8 {
        let tail = path.replace('\\', "/").to_lowercase();
        let dir_rank = if tail.contains("/mtp/") {
            0
        } else if tail.rsplit('/').nth(1).is_some_and(|d| !d.is_empty()) {
            1
        } else {
            2
        };
        let name = tail.rsplit('/').next().unwrap_or(&tail);
        let shared_rank = if name.contains("shared") { 0 } else { 1 };
        // Q8_0 first: half the bytes to read per draft of BF16, and a draft needs no more precision. Then the finer ones first.
        let quant_rank = ["q8_0", "q8", "bf16", "f16", "q6_k", "q5_k", "q4_k", "q4_0", "q3_k", "q2_k", "iq"]
            .iter()
            .position(|q| {
                name.trim_end_matches(".gguf").ends_with(q)
                    || name.contains(&format!("-{q}."))
                    || name.contains(&format!("-{q}-"))
                    || name.contains(&format!("/{q}"))
            })
            .map(|i| i as u8)
            .unwrap_or(20);
        dir_rank * 100 + shared_rank * 10 + quant_rank
    }

    /// Whether `mapping` can serve as the NextN sidecar of `model`: it carries a Qwen3.8 block whose layer
    /// number matches the model's trunk, under the model's architecture, at the model's hidden width and
    /// vocabulary. A sidecar file repeats the trunk metadata (the published ones are full model files whose
    /// `blk.N` is the block), so its architecture and width are read from its own header; the vocabulary is
    /// cross-checked against the block's head geometry (`eh_proj` output width and the norms' lengths already
    /// pin the hidden width, `token_embd` pins the vocabulary the block's tokens come from). Returns why not,
    /// in words a user can act on. A file without a block has no fit at all and is rejected here too, so a
    /// discovered candidate that carries no block is simply skipped by the caller.
    pub(crate) fn q4_mtp_fits(mapping: &MappedGguf, model: &GgufModel) -> Result<(), String> {
        let cfg = model.config();
        let meta = &mapping.index().metadata;
        let arch_of = |m: &serde_json::Map<String, serde_json::Value>| {
            m.get("general.architecture").and_then(serde_json::Value::as_str).unwrap_or("").to_owned()
        };
        let want_arch = arch_of(&model.mapping().index().metadata);
        let got_arch = arch_of(meta);
        // The same model is presented under more than one architecture name in the wild (a
        // `qwen4exp` llama.cpp file loads here as `qwen35moe`): the names must agree after that
        // presentation, or the sidecar belongs to another model.
        fn presented(a: &str) -> &str {
            match a {
                "qwen4exp" => "qwen35moe",
                other => other,
            }
        }
        if !want_arch.is_empty() && !got_arch.is_empty() && presented(&got_arch) != presented(&want_arch) {
            return Err(format!("it is a {got_arch} file, this model is {want_arch}"));
        }
        let uint_of = |m: &serde_json::Map<String, serde_json::Value>, arch: &str, key: &str| -> Option<u64> {
            m.get(&format!("{arch}.{key}"))
                .and_then(serde_json::Value::as_u64)
                .or_else(|| {
                    // A sidecar repeats the trunk keys under its own architecture name; fall back to any
                    // architecture-prefixed value of the same key so a renamed arch cannot hide a mismatch.
                    m.iter()
                        .find(|(k, _)| k.ends_with(&format!(".{key}")))
                        .and_then(|(_, v)| v.as_u64())
                })
        };
        if let Some(hidden) = uint_of(meta, &got_arch, "embedding_length") {
            if hidden as usize != cfg.hidden {
                return Err(format!("its hidden width is {hidden}, this model needs {}", cfg.hidden));
            }
        }
        if let Some(vocab) = uint_of(meta, &got_arch, "vocab_size") {
            if vocab as usize != cfg.vocab {
                return Err(format!("its vocabulary is {vocab}, this model needs {}", cfg.vocab));
            }
        }
        // The vocabulary the block's tokens come from, when the sidecar carries its own table: its row
        // count must be the model's vocabulary (the block reads these tokens' embeddings through the trunk).
        if let Some(t) = mapping.index().tensors.iter().find(|t| t.name == "token_embd.weight") {
            if let Some(&rows) = t.dimensions.get(1) {
                if rows as usize != cfg.vocab {
                    return Err(format!("its embedding table has {rows} rows, this model has a vocabulary of {}", cfg.vocab));
                }
            }
        }
        match Self::q4_mtp_block(mapping, cfg.layers) {
            Some(block) => {
                // The standalone sidecar stores its block as layer 0 of a one-block file; an in-file block
                // sits at the trunk's layer number. Both are the same block; any other layer number is a
                // different model's block and must not be taken.
                let layer: usize = block.trim_start_matches("blk.").parse().unwrap_or(usize::MAX);
                if layer != 0 && layer != cfg.layers {
                    return Err(format!("its NextN block is layer {layer}, this trunk has {} layers", cfg.layers));
                }
                Ok(())
            }
            None => Err("it carries no Qwen3.8 NextN block".into()),
        }
    }

    pub(crate) fn q4_mtp_block(mapping: &MappedGguf, trunk_layers: usize) -> Option<String> {
        for n in [trunk_layers, 0] {
            let p = format!("blk.{n}");
            if has_tensor(mapping, &format!("{p}.hc_attn_down.weight"))
                && has_tensor(mapping, &format!("{p}.nextn.hc_head_down.weight"))
            {
                return Some(p);
            }
        }
        None
    }

    /// A one-layer decoder over the trunk's embedding, head, rope and KV geometry, holding `layer` as its only
    /// layer: the state the MTP block's attention and MoE run on (the plain MTP path loads the same shape through
    /// `load_layers_ex` with a NextN prefix).
    fn mtp_skeleton(model: &GgufModel, layer: Layer) -> Result<Self, String> {
        let mapping = model.mapping();
        let mut cfg = model.config().clone();
        cfg.layer_geoms = None;
        // `qwen4` stays: the HC forward reads hc/lowrank from it; the generic layer loader is not used here.
        let hidden = cfg.hidden;
        let mut kvl = model.kv_pool_layout_for(&cfg);
        kvl.key_offsets.truncate(1);
        kvl.value_offsets.truncate(1);
        kvl.key_words.truncate(1);
        kvl.value_words.truncate(1);
        kvl.key_total = kvl.key_words[0];
        kvl.value_total = kvl.value_words[0];
        let expert_count = match &layer.ffn {
            Ffn::Moe(m) => m.experts.len(),
            _ => 0,
        };
        Ok(Self {
            ngram: None,
            ngram_store: std::sync::Mutex::new(NgramStore::default()),
            mtp: None,
            q4_mtp: None,
            expert_cache: None,
            gpu_experts: std::sync::Mutex::new(None),
            gpu_expert_model: String::new(),
            gpu_expert_saved: std::sync::Mutex::new(None),
            gpu_policy_pos: std::sync::Mutex::new(Vec::new()),
            gpu_stage: std::sync::Arc::new(StageShared::new()),
            gpu_stager: std::sync::Mutex::new(None),
            gpu_staged_bytes: std::sync::atomic::AtomicU64::new(0),
            gpu_last_layer: std::sync::Mutex::new(None),
            gpu_round_started: std::sync::Mutex::new(None),
            profile: false,
            embedding: Embedding::load_named(model, "token_embd.weight")?,
            layers: vec![layer],
            head: Linear::load(mapping, "output", cfg.vocab, hidden)?,
            head_scales: None,
            head_scales_dev: std::sync::Mutex::new(None),
            final_norm: Some(Norm { weight: vec![1.0; hidden], bias: None }),
            ple: None,
            altup: None,
            rope: model.rope_shared(),
            groups: 1,
            stride: model.table_stride(),
            block_size: model.block_size(),
            pool_blocks: model.pool_blocks(),
            kv_kind: model.kv_kind(),
            mla_latent: false,
            kvl,
            pool: rayon::ThreadPoolBuilder::new().num_threads(model.threads().max(1) as usize).build().map_err(|e| e.to_string())?,
            prefill_pool: None,
            zaya_input: None,
            position_table: None,
            embd_norm: None,
            states: std::sync::Mutex::new(StateStore::default()),
            step_ckpts: Default::default(),
            device_states: std::sync::Mutex::new(DeviceStates::default()),
            state_capacity: model.max_sequences().max(1) * 2,
            cfg,
            backend: None,
            backend_stream: None,
            backend_stream2: None,
            backend_weights: None,
            helper_backend: None,
            helper_stream: None,
            helper_scratch: None,
            helper_pool: std::sync::Mutex::new(None),
            expert_pool: std::sync::Mutex::new(None),
            elastic_state: std::sync::Mutex::new(crate::rust_decoder::ElasticState::default()),
            backend_kv: None,
            kv_resident_request: crate::kv_resident::KvResidentRequest::Off,
            kv_resident_complete_fits: true,
            kv_resident: std::sync::Mutex::new(None),
            backend_scratch: None,
            graphs: std::sync::Mutex::new(std::collections::HashMap::new()),
            graph_ok: std::sync::OnceLock::new(),
            graph_failed: std::sync::atomic::AtomicBool::new(false),
            ahead: std::sync::Mutex::new(AheadState::default()),
            ahead_embed: std::sync::OnceLock::new(),
            act_source_bf16: false,
            par: None,
            embed_stash: Default::default(),
            tree_mask: None,
            tree_prefix_len: 0,
            tree_num_nodes: 0,
            mrope: None,
            row_positions3: std::sync::Mutex::new(None),
            row_deepstack: std::sync::Mutex::new(None),
            row_visible_lengths: std::sync::Mutex::new(None),
            row_replicas: std::sync::Mutex::new(None),
            expert_placement: std::sync::Mutex::new(None),
            expert_load_window: std::sync::Mutex::new(crate::parallel::eplb::ExpertLoad::new(1, expert_count)),
            expert_window_tokens: std::sync::atomic::AtomicU64::new(0),
            dp_pool_offset: 0,
            v4: None,
            nemo: None,
            inkling: None,
            nanochat: None,
            inkling2: None,
            output_res: None,
            minimax3: None,
            qwen4: None,
            hc: None,
            row_ids: std::sync::Mutex::new(Vec::new()),
            dsa: DsaStore::default(),
            dsa_dense: true,
            dsa_exact_on_device: false,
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
        })
    }

    /// Load the hyper-connection NextN block of a Qwen3.8-Flash-Next model. `model` is the trunk (geometry,
    /// config, embedding and head); `source` carries the block tensors under `blk.{block}` (an in-file appended
    /// block or a separate sidecar file). Returns the one-layer decoder and the block.
    pub(crate) fn load_q4_mtp(model: &GgufModel, source: &MappedGguf) -> Result<(Self, Qwen4Mtp), String> {
        let cfg = model.config();
        let qc = cfg.qwen4.as_ref().ok_or("not a Qwen3.8-Flash-Next model")?;
        let block = Self::q4_mtp_block(source, cfg.layers).ok_or("no Qwen3.8 NextN block in the MTP file")?;
        let p = block.as_str();
        let hidden = cfg.hidden;
        let width = qc.hc * hidden;
        let load = |name: &str, rows: usize, cols: usize| -> Result<Linear, String> {
            let mut l = Linear::load(source, name, rows, cols)?;
            l.enable_fast_cpu();
            Ok(l)
        };
        let gate = |prefix: &str, inject: bool| -> Result<Gate, String> {
            Ok(Gate {
                norm: vector(source, &format!("{prefix}_norm.weight"), width)?,
                down: load(&format!("{prefix}_down"), qc.lowrank, width)?,
                up: load(&format!("{prefix}_up"), width, qc.lowrank)?,
                inject: if inject { Some(load(&format!("{prefix}_inject"), qc.hc, width)?) } else { None },
            })
        };
        let moe = cfg.moe.as_ref().ok_or("the Qwen3.8 model has no MoE configuration")?;
        let expert = |suffix: &str, e: usize, eff: usize| -> Result<Expert, String> {
            let rows = |kind: &str, r: usize, c: usize| -> Result<Linear, String> {
                if suffix == "exps" {
                    let mut l = Linear::load_rows(source, &format!("{p}.ffn_{kind}_exps.weight"), None, e * r, r, c)?;
                    l.enable_fast_cpu();
                    Ok(l)
                } else {
                    load(&format!("{p}.ffn_{kind}_{suffix}"), r, c)
                }
            };
            Ok(Expert {
                gate: Some(rows("gate", eff, hidden)?),
                up: rows("up", eff, hidden)?,
                down: rows("down", hidden, eff)?,
            })
        };
        let experts: Vec<Expert> = (0..moe.experts).map(|e| expert("exps", e, moe.expert_ff)).collect::<Result<_, _>>()?;
        let shared = if has_tensor(source, &format!("{p}.ffn_up_shexp.weight")) {
            let gate_name = format!("{p}.ffn_gate_inp_shexp.weight");
            let gate = if has_tensor(source, &gate_name) {
                let t = Tensor::load(source, &gate_name)?;
                if t.data.len() != hidden {
                    return Err(format!("invalid shared expert gate {gate_name}"));
                }
                Some(t.data)
            } else {
                None
            };
            Some((expert("shexp", 0, moe.shared_ff)?, gate))
        } else {
            None
        };
        let q_rows = cfg.heads * cfg.head_dim;
        let stored_q_rows = source
            .index()
            .tensors
            .iter()
            .find(|t| t.name == format!("{p}.attn_q.weight"))
            .and_then(|t| t.dimensions.get(1).copied())
            .unwrap_or(0) as usize;
        let output_gate = stored_q_rows == 2 * q_rows;
        let q_norm = if has_tensor(source, &format!("{p}.attn_q_norm.weight")) {
            Some(vector(source, &format!("{p}.attn_q_norm.weight"), cfg.head_dim)?)
        } else {
            None
        };
        let k_norm = if has_tensor(source, &format!("{p}.attn_k_norm.weight")) {
            Some(vector(source, &format!("{p}.attn_k_norm.weight"), cfg.head_dim)?)
        } else {
            None
        };
        let dummy = || Linear::from_parts(Tensor { shape: vec![1, 1], data: vec![0.0] }, 1, 1, None);
        let layer = Layer {
            attn: Attn::Std {
                q: load(&format!("{p}.attn_q"), if output_gate { 2 * q_rows } else { q_rows }, hidden)?,
                k: load(&format!("{p}.attn_k"), cfg.kv_heads * cfg.head_dim, hidden)?,
                v: load(&format!("{p}.attn_v"), cfg.kv_heads * cfg.head_dim, hidden)?,
            },
            indexer: None,
            shortcut: None,
            takes_shortcut: false,
            res: None,
            dsa_shared: false,
            diff: None,
            doge: None,
            attn_norm_gate: None,
            ffn_norm_gate: None,
            zaya: None,
            moa: None,
            q_low: None,
            ffn_bias: None,
            output_gate,
            chunk: None,
            attn_gate: None,
            gate_per_head: false,
            value_moe: None,
            xielu: None,
            sinks: None,
            conv_k: None,
            conv_v: None,
            attn_sub_norm: None,
            ffn_sub_norm: None,
            out: load(&format!("{p}.attn_output"), hidden, q_rows)?,
            ffn: Ffn::Moe(Box::new(Moe {
                router: load(&format!("{p}.ffn_gate_inp"), moe.experts, hidden)?,
                bias: None,
                experts,
                cache: None,
                shared,
                latent: None,
                latent_norm: None,
                tid2eid: None,
                post_expert_norm: None,
                shared_norm: None,
            })),
            attn_norm: None,
            ffn_norm: None,
            post_attn_norm: None,
            post_ffn_norm: None,
            attn_res_gate: None,
            ffn_res_gate: None,
            q_norm,
            k_norm,
            q_norm_bias: None,
            k_norm_bias: None,
            window: None,
            rope_table: 0,
            kv_shared: false,
            k_eq_v: false,
            gemma: None,
            parallel: None,
            zamba: None,
        };
        let _ = dummy;
        let decoder = Self::mtp_skeleton(model, layer)?;
        // eh_proj maps [enorm(embedding); hnorm(streams)] (2*hidden) to hidden. Files store it as
        // [2*hidden, hidden] (llama.cpp); a transposed [hidden, 2*hidden] storage is transposed here.
        let eh_name = format!("{p}.nextn.eh_proj.weight");
        let eh_dims: Vec<usize> = source
            .index()
            .tensors
            .iter()
            .find(|t| t.name == eh_name)
            .map(|t| t.dimensions.iter().map(|&d| d as usize).collect())
            .unwrap_or_default();
        let projection = if eh_dims == [2 * hidden, hidden] {
            load(&format!("{p}.nextn.eh_proj"), hidden, 2 * hidden)?
        } else if eh_dims == [hidden, 2 * hidden] {
            let t = Tensor::load(source, &eh_name)?;
            let mut data = vec![0.0f32; t.data.len()];
            for o in 0..hidden {
                for i in 0..2 * hidden {
                    data[i + 2 * hidden * o] = t.data[o + hidden * i];
                }
            }
            let mut l = Linear::from_parts(Tensor { shape: vec![2 * hidden, hidden], data }, hidden, 2 * hidden, None)?;
            l.enable_fast_cpu();
            l
        } else {
            return Err(format!("invalid eh_proj dimensions {eh_dims:?} in {eh_name}"));
        };
        let mtp = Qwen4Mtp {
            projection,
            embedding_norm: vector(source, &format!("{p}.nextn.enorm.weight"), hidden)?,
            hidden_norm: vector(source, &format!("{p}.nextn.hnorm.weight"), width)?,
            attn_gate: gate(&format!("{p}.hc_attn"), true)?,
            ffn_gate: gate(&format!("{p}.hc_ffn"), true)?,
            head_gate: gate(&format!("{p}.nextn.hc_head"), false)?,
            layer_index: 0,
        };
        Ok((decoder, mtp))
    }

    /// One step of the hyper-connection NextN block over `rows` tokens whose hidden rows are `streams_in`
    /// (rows x hc x hidden, the collapsed trunk streams broadcast or the previous block output): returns
    /// `(logits, streams_out)` for the last row. The block's KV lands in `key`/`value` at `lengths`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_q4_mtp(
        &self,
        mtp: &Qwen4Mtp,
        ids: &[i64],
        streams_in: &[f32],
        lengths: &[i64],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let qc = self.cfg.qwen4.as_ref().ok_or("not a Qwen3.8-Flash-Next model")?;
        let (hidden, hc) = (self.cfg.hidden, qc.hc);
        let rows = ids.len();
        if rows == 0 || streams_in.len() != rows * hc * hidden {
            return Err("invalid Qwen3.8 MTP stream batch".into());
        }
        let positions: Vec<usize> = lengths.iter().map(|&l| l.saturating_sub(1) as usize).collect();
        // Input streams: eh_proj(enorm(embedding) ++ hnorm(streams)) per stream, embedding half broadcast.
        let mut concat = vec![0.0f32; rows * hc * 2 * hidden];
        for (r, &token) in ids.iter().enumerate() {
            if token < 0 || token as usize >= self.embedding.rows {
                return Err("MTP token ID out of vocabulary".into());
            }
            let mut emb = self.embedding.row(token as usize)?;
            rms(&mut emb, &mtp.embedding_norm, self.cfg.eps);
            let mut hid = streams_in[r * hc * hidden..(r + 1) * hc * hidden].to_vec();
            rms(&mut hid, &mtp.hidden_norm, self.cfg.eps);
            for n in 0..hc {
                let at = (r * hc + n) * 2 * hidden;
                concat[at..at + hidden].copy_from_slice(&emb);
                concat[at + hidden..at + 2 * hidden].copy_from_slice(&hid[n * hidden..(n + 1) * hidden]);
            }
        }
        let projected = mtp.projection.forward(&concat)?;
        let mut streams = projected;
        let (normed, weights) = mtp.attn_gate.mix(&streams, hc, hidden, self.cfg.eps)?;
        let branch = self.q4_mtp_attention(&self.layers[mtp.layer_index], &normed, &positions, tables, lengths, key, value)?;
        inject(&mut streams, &branch, &weights, hc, hidden);
        let (normed, weights) = mtp.ffn_gate.mix(&streams, hc, hidden, self.cfg.eps)?;
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        let mlp = self.ffn_forward_local(0, &self.layers[mtp.layer_index], &normed, &mut workspace)?;
        inject(&mut streams, &mlp, &weights, hc, hidden);
        let collapsed = mtp.head_gate.mix(&streams, hc, hidden, self.cfg.eps)?.0;
        let logits = self.head.forward(&collapsed)?;
        let last = (rows - 1) * self.cfg.vocab;
        Ok((logits[last..].to_vec(), streams))
    }

    /// Dense gated softmax attention of the MTP block (layer 0 of the skeleton): the indexer of the trunk layer
    /// this block replaces is not run, exactly as in Strata's draft block.
    #[allow(clippy::too_many_arguments)]
    fn q4_mtp_attention(
        &self,
        layer: &Layer,
        normed: &[f32],
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let Attn::Std { q: qp, k: kp, v: vp } = &layer.attn else {
            return Err("the Qwen3.8 MTP block is not an attention layer".into());
        };
        let rows = positions.len();
        let (dk, dv) = (cfg.head_dim, cfg.value_dim);
        let (heads, kv_heads) = (cfg.heads, cfg.kv_heads);
        let (kv_k, kv_v) = (kv_heads * dk, kv_heads * dv);
        let rope_dims = cfg.rope.dims;
        let table = &self.rope[layer.rope_table];
        let mut qkv = Linear::forward_group(&[qp, kp, vp], normed)?.into_iter();
        let (mut q, mut k, v) = qkv.next().zip(qkv.next()).zip(qkv.next()).map(|((q, k), v)| (q, k, v)).ok_or("attention projection group")?;
        let mut gate = Vec::new();
        if layer.output_gate {
            let width = heads * dk;
            let per_head = cfg.arch.starts_with("qwen35");
            let (mut plain, mut gates) = (Vec::with_capacity(rows * width), Vec::with_capacity(rows * width));
            for row in q.chunks_exact(2 * width) {
                if per_head {
                    for h in 0..heads {
                        plain.extend_from_slice(&row[h * 2 * dk..h * 2 * dk + dk]);
                        gates.extend_from_slice(&row[h * 2 * dk + dk..(h + 1) * 2 * dk]);
                    }
                } else {
                    plain.extend_from_slice(&row[..width]);
                    gates.extend_from_slice(&row[width..]);
                }
            }
            q = plain;
            gate = gates;
        }
        qk_norm_cpu(&mut q, layer.q_norm.as_deref(), layer.q_norm_bias.as_deref(), cfg.eps);
        qk_norm_cpu(&mut k, layer.k_norm.as_deref(), layer.k_norm_bias.as_deref(), cfg.eps);
        if cfg.layer_rotates(0) {
            apply_rope(&mut q, heads, dk, rope_dims, cfg.rope.neox, positions, table);
            apply_rope(&mut k, kv_heads, dk, rope_dims, cfg.rope.neox, positions, table);
        }
        let (fmt_k, fmt_v) = self.kv_formats();
        for (r, &position) in positions.iter().enumerate() {
            let block = tables[r * self.stride + position / self.block_size] as usize;
            let slot = block * self.block_size + position % self.block_size;
            self.write_cache(key, self.key_region(0), slot, &k[r * kv_k..(r + 1) * kv_k], fmt_k);
            self.write_cache(value, self.value_region(0), slot, &v[r * kv_v..(r + 1) * kv_v], fmt_v);
        }
        let mut attn = self.attention_selected(0, &q, key, value, tables, lengths, None);
        if !gate.is_empty() {
            attn.iter_mut().zip(&gate).for_each(|(a, g)| *a *= cfg.attn_gate.apply(*g));
        }
        layer.out.forward(&attn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(len: usize) -> SeqState {
        SeqState {
            used: 0,
            ple: vec![None, Some(PleState { len, ids: vec![2, 7], hist: vec![0.5; 6] })],
            index: vec![Some(IndexState { len, raw: vec![1.0; len * 2], blocks: vec![3.0; 4] }), None],
        }
    }

    #[test]
    fn sequence_state_snapshot_rolls_back_ngram_and_indexer_state() {
        let mut store = Store::default();
        assert!(store.snapshot(10).is_none());
        store.map.insert(10, sample(5));
        let saved = store.snapshot(10).unwrap();
        assert_eq!(saved.bytes(), 2 * 8 + 6 * 4 + (10 + 4) * 4);
        // the sequence advances (a verification pass over draft tokens) ...
        let seq = store.map.get_mut(&10).unwrap();
        seq.ple[1].as_mut().unwrap().len = 9;
        seq.ple[1].as_mut().unwrap().ids = vec![8, 8];
        seq.ple[1].as_mut().unwrap().hist.fill(-1.0);
        seq.index[0].as_mut().unwrap().raw.extend_from_slice(&[9.0; 8]);
        assert_ne!(store.snapshot(10).unwrap(), saved);
        // ... and goes back
        store.restore(10, &saved, 8);
        assert_eq!(store.snapshot(10).unwrap(), saved);
        // a copy of a sequence that was evicted meanwhile brings it back, and the capacity is kept
        store.map.remove(&10);
        store.restore(10, &saved, 1);
        assert_eq!(store.snapshot(10).unwrap(), saved);
        store.map.remove(&10);
        store.map.insert(11, sample(2));
        store.restore(10, &saved, 1);
        assert_eq!((store.map.len(), store.map.contains_key(&11)), (1, false), "the least recently used sequence makes room");
    }

    #[test]
    fn primes_follow_the_start_value() {
        assert_eq!(nth_prime_after(99, 1), 101);
        assert_eq!(nth_prime_after(99, 3), 107);
        assert_eq!(nth_prime_after(1, 1), 2);
    }

    #[test]
    fn multipliers_are_odd_and_bounded() {
        let m = layer_multipliers(1000, 3, 2, 1234);
        assert_eq!(m.len(), 3);
        assert!(m.iter().all(|&v| v % 2 == 1 && v > 0 && (v as u128) * 1000 <= i64::MAX as u128));
        assert_ne!(layer_multipliers(1000, 3, 0, 1234), m);
    }

    #[test]
    fn group_norm_scales_each_group_on_its_own() {
        let out = group_rms(&[3.0, 4.0, 0.0, 10.0], &[1.0; 4], 2, 0.0);
        let first = (12.5f32).sqrt().recip();
        assert!((out[0] - 3.0 * first).abs() < 1e-6 && (out[1] - 4.0 * first).abs() < 1e-6);
        assert!((out[3] - std::f32::consts::SQRT_2).abs() < 1e-5 && out[2] == 0.0);
    }

    #[test]
    fn injection_adds_the_weighted_branch_to_every_stream() {
        let mut streams = vec![1.0f32; 4];
        inject(&mut streams, &[2.0, 4.0], &[0.5, 2.0, 1.0, 0.0], 2, 1);
        assert_eq!(streams, [2.0, 5.0, 5.0, 1.0]);
    }
    #[test]
    fn hc_mtp_block_warmup_and_chain_step() {
        // The tiny Qwen4 fixture with the appended HC block: warm the block on collapsed rows, then chain one
        // draft step on its own stream rows. Both must return finite logits of vocab width.
        let dir = crate::tiny_models::scratch("q4mtp-block");
        let base = crate::tiny_models::build_gguf(&dir, crate::tiny_models::Arch::Qwen4, crate::tiny_models::Encoding::F32, 0x51_0041);
        let source = crate::tiny_models::qwen4exp_view_with_hc_nextn(&base);
        let model = crate::GgufModel::from_mapping(crate::tiny_models::qwen4exp_view_with_hc_nextn(&base), 64, 1, 2).unwrap();
        let (dec, block) = RustDecoder::load_q4_mtp(&model, &source).unwrap();
        let hidden = model.config().hidden;
        let vocab = model.config().vocab;
        let rows = [5i64, 9, 3];
        let mut streams = Vec::new();
        for r in 0..rows.len() {
            for _ in 0..2 {
                streams.extend((0..hidden).map(|d| ((r * 31 + d * 7) % 13) as f32 * 0.01 - 0.05));
            }
        }
        let table = vec![0i64; model.table_stride()];
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let (logits, out) = dec.forward_q4_mtp(&block, &rows, &streams, &[1, 2, 3], &table.repeat(3), &mut key, &mut value).unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        let last = out[out.len() - 2 * hidden..].to_vec();
        let (logits2, _) = dec.forward_q4_mtp(&block, &[7], &last, &[4], &table, &mut key, &mut value).unwrap();
        assert_eq!(logits2.len(), vocab);
        assert!(logits2.iter().all(|v| v.is_finite()));
    }
    /// Dumps the tiny Qwen4 HC-MTP fixture's block tensors and one warmup + three-step chain through
    /// `forward_q4_mtp` as JSON for the independent numpy reference (`work-speculation/q4_mtp_ref.py`).
    /// Only runs when `FLLM_Q4_MTP_DUMP` names the output file.
    #[test]
    fn dump_q4_mtp_fixture_for_reference() {
        let Some(out) = std::env::var_os("FLLM_Q4_MTP_DUMP") else { return };
        let dir = crate::tiny_models::scratch("q4mtp-ref");
        let base = crate::tiny_models::build_gguf(&dir, crate::tiny_models::Arch::Qwen4, crate::tiny_models::Encoding::F32, 0x51_0041);
        let source = crate::tiny_models::qwen4exp_view_with_hc_nextn(&base);
        let model = crate::GgufModel::from_mapping(crate::tiny_models::qwen4exp_view_with_hc_nextn(&base), 64, 1, 2).unwrap();
        let (dec, block) = RustDecoder::load_q4_mtp(&model, &source).unwrap();
        let cfg = model.config();
        let hidden = cfg.hidden;
        let vocab = cfg.vocab;
        let rows = [5i64, 9, 3];
        let mut streams = Vec::new();
        for r in 0..rows.len() {
            for _ in 0..2 {
                streams.extend((0..hidden).map(|d| ((r * 31 + d * 7) % 13) as f32 * 0.01 - 0.05));
            }
        }
        let table = vec![0i64; model.table_stride()];
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let (logits, out_streams) = dec.forward_q4_mtp(&block, &rows, &streams, &[1, 2, 3], &table.repeat(3), &mut key, &mut value).unwrap();
        // Proper chain: threads for steps 2 and 3 keep their own logits.
        let mut steps: Vec<(i64, Vec<f32>, Vec<f32>)> = Vec::new();
        steps.push((5, logits.clone(), out_streams.clone()));
        let mut cur = out_streams[out_streams.len() - 2 * hidden..].to_vec();
        let mut k2 = key.clone();
        let mut v2 = value.clone();
        for pos in 4i64..7 {
            let tok = {
                let last_logits = &steps.last().unwrap().1;
                last_logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as i64).unwrap()
            };
            let (l, st) = dec.forward_q4_mtp(&block, &[tok], &cur, &[pos], &table, &mut k2, &mut v2).unwrap();
            steps.push((tok, l, st.clone()));
            cur = st[st.len() - 2 * hidden..].to_vec();
        }
        let take = |name: &str| -> Vec<f32> {
            let t = source.index().tensors.iter().find(|t| t.name == name).unwrap();
            let _ = t;
            crate::rust_decoder::Tensor::load(&source, name).unwrap().data
        };
        let layers = cfg.layers;
        let p = format!("blk.{layers}");
        let mut tensors = serde_json::Map::new();
        for name in [
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
        ] {
            if source.index().tensors.iter().any(|t| t.name == name) {
                tensors.insert(name.to_owned(), serde_json::json!(take(name)));
            }
        }
        for suffix in [
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.hc_head_norm.weight",
            "nextn.hc_head_down.weight",
            "nextn.hc_head_up.weight",
            "hc_attn_norm.weight",
            "hc_attn_down.weight",
            "hc_attn_down_inject.weight",
            "hc_attn_up.weight",
            "hc_attn_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_down.weight",
            "hc_ffn_down_inject.weight",
            "hc_ffn_up.weight",
            "hc_ffn_inject.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let full = format!("{p}.{suffix}");
            if source.index().tensors.iter().any(|t| t.name == full) {
                tensors.insert(full.clone(), serde_json::json!(take(&full)));
            }
        }
        let dims: serde_json::Map<String, serde_json::Value> = source
            .index()
            .tensors
            .iter()
            .filter(|t| tensors.contains_key(&t.name))
            .map(|t| (t.name.clone(), serde_json::json!(t.dimensions)))
            .collect();
        let doc = serde_json::json!({
            "arch": cfg.arch,
            "hidden": hidden,
            "vocab": vocab,
            "layers": cfg.layers,
            "heads": cfg.heads,
            "kv_heads": cfg.kv_heads,
            "head_dim": cfg.head_dim,
            "value_dim": cfg.value_dim,
            "eps": cfg.eps,
            "hc": cfg.qwen4.as_ref().map(|q| q.hc),
            "lowrank": cfg.qwen4.as_ref().map(|q| q.lowrank),
            "moe": cfg.moe.as_ref().map(|m| serde_json::json!({"experts": m.experts, "used": m.used, "expert_ff": m.expert_ff, "shared_ff": m.shared_ff})),
            "rope": {"dims": cfg.rope.dims, "neox": cfg.rope.neox},
            "tensors": tensors,
            "dims": dims,
            "warmup": {"rows": rows, "streams": streams, "logits": logits, "streams_out": out_streams},
            "chain": steps.iter().map(|(tok, l, st)| serde_json::json!({"token": tok, "logits": l, "streams": st})).collect::<Vec<_>>(),
        });
        std::fs::write(&out, serde_json::to_string(&doc).unwrap()).unwrap();
    }

    /// The hyper-connection MTP block against an independent numpy reference (written from Strata's
    /// `core/mtp.cpp` stage order and tensor mapping, `tests/fixtures/q4_mtp_ref.py`): the fixture
    /// `tests/fixtures/q4mtp-reference.json` holds the block's tensors and the Rust block's own
    /// warmup + three-step chain; the reference recomputes every logits row from the tensors alone.
    /// A missing fixture fails the test. Agreement within 1e-4 relative on every row is required:
    /// a wrong sign in the head mixer (reference mutation `sign`) or a missing head gate (mutation
    /// `gate`) each move the logits by far more than that (measured 6e-2 and ~1.0 respectively),
    /// so this test can fail on the faults a same-output check cannot see.
    #[test]
    fn hc_mtp_block_matches_the_independent_reference() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/q4mtp-reference.json");
        assert!(fixture.is_file(), "missing reference fixture {} (regenerate with dump_q4_mtp_fixture_for_reference)", fixture.display());
        let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
        let dir = crate::tiny_models::scratch("q4mtp-refcheck");
        let base = crate::tiny_models::build_gguf(&dir, crate::tiny_models::Arch::Qwen4, crate::tiny_models::Encoding::F32, 0x51_0041);
        let source = crate::tiny_models::qwen4exp_view_with_hc_nextn(&base);
        let model = crate::GgufModel::from_mapping(crate::tiny_models::qwen4exp_view_with_hc_nextn(&base), 64, 1, 2).unwrap();
        let (dec, block) = RustDecoder::load_q4_mtp(&model, &source).unwrap();
        let hidden = model.config().hidden;
        let arr = |v: &serde_json::Value| -> Vec<f32> {
            v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
        };
        let w = &doc["warmup"];
        let rows: Vec<i64> = w["rows"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let table = vec![0i64; model.table_stride()];
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let (logits, streams) = dec.forward_q4_mtp(&block, &rows, &arr(&w["streams"]), &[1, 2, 3], &table.repeat(3), &mut key, &mut value).unwrap();
        fn relerr(a: &[f32], b: &[f32]) -> f64 {
            let scale = b.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(1e-12);
            a.iter().zip(b).fold(0.0f64, |m, (&x, &y)| m.max(f64::from((x - y).abs())) / scale * scale / scale)
                .max(a.iter().zip(b).fold(0.0f64, |m, (&x, &y)| m.max(f64::from((x - y).abs()))) / scale)
        }
        let want_logits = arr(&w["logits"]);
        let e = relerr(&logits, &want_logits);
        assert!(e < 1e-4, "warmup logits relerr {e:.3e} against the independent reference");
        let want_streams = arr(&w["streams_out"]);
        let e = relerr(&streams, &want_streams);
        assert!(e < 1e-4, "warmup streams relerr {e:.3e} against the independent reference");
        // Chain of three draft steps on the persisted streams (argmax tokens from the fixture).
        let mut cur = streams[streams.len() - 2 * hidden..].to_vec();
        let mut k2 = key.clone();
        let mut v2 = value.clone();
        for (i, cs) in doc["chain"].as_array().unwrap().iter().enumerate().skip(1) {
            let tok = cs["token"].as_i64().unwrap();
            let (l, st) = dec.forward_q4_mtp(&block, &[tok], &cur, &[4 + i as i64 - 1], &table, &mut k2, &mut v2).unwrap();
            let e = relerr(&l, &arr(&cs["logits"]));
            assert!(e < 1e-4, "chain step {i} logits relerr {e:.3e}");
            let e = relerr(&st, &arr(&cs["streams"]));
            assert!(e < 1e-4, "chain step {i} streams relerr {e:.3e}");
            cur = st[st.len() - 2 * hidden..].to_vec();
        }
    }
}
