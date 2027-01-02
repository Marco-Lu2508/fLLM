//! The parallel parts of the decoder: cutting the weights of a layer for one rank, and the collectives that join the pieces again.
//! This file is a child module of `rust_decoder` (so it reaches the private layer types); the decoder calls into it at a few places
//! (`load_layers`, `forward_with_hidden`, `host_layers`, `moe_forward`, `ffn_forward`).
use super::*;
use crate::config::QkNorm;
use crate::parallel::config::EpDispatch;
use crate::parallel::ctx::{ParCtx, StepDesc, COMM_ERROR};
use crate::parallel::plan::{attention_split, vocab_chunk, vocab_range};
use crate::parallel::shard::{alignment, even_split, shard_linear, shard_linear_rows_multi, Align, ShardDim, ShardSpec};
use std::ops::Range;

fn comm<T>(result: Result<T, String>) -> Result<T, String> {
    result.map_err(|e| format!("{COMM_ERROR}{e}"))
}

pub(super) fn dummy_linear() -> Linear {
    Linear::from_parts(Tensor { shape: vec![1, 1], data: vec![0.0] }, 1, 1, None).expect("a 1 x 1 projection is valid")
}

fn is_placeholder_expert(expert: &Expert) -> bool {
    expert.gate.is_none() && expert.up.rows == 1 && expert.up.cols == 1 && expert.down.rows == 1 && expert.down.cols == 1 && expert.up.bias.is_none() && expert.down.bias.is_none()
}

fn linear_to_bytes(l: &Linear) -> Vec<u8> {
    if let Some((kind, storage)) = l.packed_storage() {
        let mut out = vec![1u8];
        out.extend_from_slice(&(kind as u64).to_le_bytes());
        out.extend_from_slice(&(l.rows as u64).to_le_bytes());
        out.extend_from_slice(&(l.cols as u64).to_le_bytes());
        out.extend_from_slice(&(storage.len() as u64).to_le_bytes());
        out.extend_from_slice(storage);
        out.extend_from_slice(&(l.scale.to_bits() as u64).to_le_bytes());
        out.extend_from_slice(&(l.input_scale.to_bits() as u64).to_le_bytes());
        match &l.bias {
            Some(bias) => {
                out.push(1);
                out.extend_from_slice(&(bias.len() as u64).to_le_bytes());
                for value in bias {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            None => out.push(0),
        }
        out
    } else {
        let mut out = vec![0u8];
        out.extend_from_slice(&(l.rows as u64).to_le_bytes());
        out.extend_from_slice(&(l.cols as u64).to_le_bytes());
        for value in &l.weight.data {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&(l.scale.to_bits() as u64).to_le_bytes());
        out.extend_from_slice(&(l.input_scale.to_bits() as u64).to_le_bytes());
        match &l.bias {
            Some(bias) => {
                out.push(1);
                out.extend_from_slice(&(bias.len() as u64).to_le_bytes());
                for value in bias {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            None => out.push(0),
        }
        out
    }
}

fn linear_from_bytes(bytes: &[u8]) -> Result<(Linear, usize), String> {
    let take_u64 = |at: usize| -> Result<(u64, usize), String> {
        let raw = bytes.get(at..at + 8).ok_or("truncated expert weights")?;
        Ok((u64::from_le_bytes(raw.try_into().unwrap()), at + 8))
    };
    let (tag, mut at) = (*bytes.first().ok_or("empty expert projection")?, 1usize);
    // the encoder writes packed projections as [kind][rows][cols][len][bytes] and plain ones as
    // [rows][cols][f32 data]; read in the encoder's order per tag
    let (kind, rows, cols) = if tag == 1 {
        let (kind, next) = take_u64(at)?;
        at = next;
        let (rows, next) = take_u64(at)?;
        at = next;
        let (cols, next) = take_u64(at)?;
        at = next;
        (kind, rows, cols)
    } else if tag == 0 {
        let (rows, next) = take_u64(at)?;
        at = next;
        let (cols, next) = take_u64(at)?;
        at = next;
        (0, rows, cols)
    } else {
        return Err(format!("unknown expert projection tag {tag}"));
    };
    let rows = usize::try_from(rows).map_err(|_| "expert projection rows out of range".to_owned())?;
    let cols = usize::try_from(cols).map_err(|_| "expert projection cols out of range".to_owned())?;
    let count = rows.checked_mul(cols).filter(|n| *n > 0).ok_or("expert projection has no weights")?;
    let (mut linear, scale, input_scale) = if tag == 1 {
        let (len, next) = take_u64(at)?;
        at = next;
        let len = usize::try_from(len).map_err(|_| "expert projection byte length out of range".to_owned())?;
        let raw = bytes.get(at..at + len).ok_or("truncated packed expert weights")?;
        at += len;
        let kind = u32::try_from(kind).map_err(|_| "expert projection kind out of range".to_owned())?;
        let packed = Linear::from_packed(kind, TensorBytes::from_vec(raw.to_vec()), rows, cols, None, 1.0, 0.0)?;
        (packed, 0u64, 0u64)
    } else if tag == 0 {
        let bytes_len = count.checked_mul(4).ok_or("expert projection size overflow")?;
        let raw = bytes.get(at..at + bytes_len).ok_or("truncated expert weights")?;
        at += bytes_len;
        let data = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        (Linear::from_parts(Tensor { shape: vec![cols, rows], data }, rows, cols, None)?, 0u64, 0u64)
    } else {
        return Err(format!("unknown expert projection tag {tag}"));
    };
    let (scale_bits, next) = take_u64(at)?;
    at = next;
    let (input_scale_bits, next) = take_u64(at)?;
    at = next;
    let _ = (scale, input_scale);
    linear.scale = f32::from_bits(scale_bits as u32);
    linear.input_scale = f32::from_bits(input_scale_bits as u32);
    let flag = *bytes.get(at).ok_or("truncated expert bias")?;
    at += 1;
    if flag == 1 {
        let (len, next) = take_u64(at)?;
        at = next;
        let len = usize::try_from(len).map_err(|_| "expert bias length out of range".to_owned())?;
        if len != rows {
            return Err(format!("expert bias has {len} values for {rows} rows"));
        }
        let raw = bytes.get(at..at + len * 4).ok_or("truncated expert bias")?;
        linear.bias = Some(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
        at += len * 4;
    } else if flag != 0 {
        return Err(format!("unknown expert bias flag {flag}"));
    }
    linear.enable_fast_cpu();
    Ok((linear, at))
}

fn expert_to_bytes(expert: &Expert) -> Vec<u8> {
    let mut out = Vec::new();
    match &expert.gate {
        Some(gate) => {
            out.push(1);
            out.extend_from_slice(&linear_to_bytes(gate));
        }
        None => out.push(0),
    }
    out.extend_from_slice(&linear_to_bytes(&expert.up));
    out.extend_from_slice(&linear_to_bytes(&expert.down));
    out
}

fn expert_from_bytes(bytes: &[u8]) -> Result<Expert, String> {
    let flag = *bytes.first().ok_or("empty expert")?;
    let (gate, at) = if flag == 1 {
        let (gate, next) = linear_from_bytes(&bytes[1..])?;
        (Some(gate), next + 1)
    } else if flag == 0 {
        (None, 1)
    } else {
        return Err(format!("unknown expert gate flag {flag}"));
    };
    let (up, next) = linear_from_bytes(&bytes[at..])?;
    let at = at + next;
    let (down, next) = linear_from_bytes(&bytes[at..])?;
    if at + next != bytes.len() {
        return Err("trailing bytes in transferred expert".into());
    }
    Ok(Expert { gate, up, down })
}

/// An exact deep copy of a whole expert, used by the placement install (the fetched bytes are already a copy;
/// this clones the decoded value into the layer slot without sharing the packed storage).
impl Expert {
    fn clone_expert(&self) -> Expert {
        expert_from_bytes(&expert_to_bytes(self)).expect("an expert's own bytes decode")
    }
}

/// Whole-row norm statistics over the whole stage group, applied to each rank's slice. The weight and bias slices
/// are this rank's part of the joined norm; the bias lands once because every slice adds only its own part and the
/// slices are joined by the group sum afterwards. Used by the feed-forward sub-norm of a tensor-parallel rank.
pub(crate) fn par_row_norm_tp(
    par: &ParCtx,
    x: &mut [f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    slice: usize,
) -> Result<(), String> {
    if par.tp_size() == 1 {
        if bias.is_some() {
            crate::rust_decoder::layer_norm(x, weight, bias, eps);
        } else {
            for row in x.chunks_exact_mut(weight.len()) {
                let inv = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps).sqrt().recip();
                for (v, w) in row.iter_mut().zip(weight) {
                    *v *= inv * w;
                }
            }
        }
        return Ok(());
    }
    let rows = x.len() / slice.max(1);
    let mut stats = vec![0.0f32; rows * 2];
    for (r, row) in x.chunks_exact(slice).enumerate() {
        stats[r * 2] = row.iter().map(|v| v * v).sum();
        stats[r * 2 + 1] = row.iter().sum();
    }
    comm(par.tp_reduce(&mut stats))?;
    let n = (slice * par.tp_size()) as f64;
    for (r, row) in x.chunks_exact_mut(slice).enumerate() {
        let sumsq = stats[r * 2] as f64;
        let sum = stats[r * 2 + 1] as f64;
        if bias.is_some() {
            let mean = (sum / n) as f32;
            let var = (sumsq / n - (sum / n) * (sum / n)) as f32;
            let inv = (var.max(0.0) + eps).sqrt().recip();
            for (i, (v, w)) in row.iter_mut().zip(weight).enumerate() {
                *v = (*v - mean) * inv * w + bias.map_or(0.0, |b| b[i]);
            }
        } else {
            let inv = ((sumsq / n) as f32 + eps).sqrt().recip();
            for (v, w) in row.iter_mut().zip(weight) {
                *v *= inv * w;
            }
        }
    }
    Ok(())
}

/// Whole-row norm statistics over the attention ranks of one replica, applied to each rank's slice. The weight
/// and bias slices are this rank's part of the joined norm; the bias lands once because every slice adds only its
/// own part and the slices are joined by the attention sum afterwards. Used by the joined query/key norm and the
/// attention sub-norm of a tensor-parallel rank, where the norm is over the whole row.
pub(crate) fn par_row_norm(
    par: &ParCtx,
    x: &mut [f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    slice: usize,
) -> Result<(), String> {
    if par.attn_tp() == 1 {
        if bias.is_some() {
            crate::rust_decoder::layer_norm(x, weight, bias, eps);
        } else {
            for row in x.chunks_exact_mut(weight.len()) {
                let inv = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps).sqrt().recip();
                for (v, w) in row.iter_mut().zip(weight) {
                    *v *= inv * w;
                }
            }
        }
        return Ok(());
    }
    let rows = x.len() / slice.max(1);
    let mut stats = vec![0.0f32; rows * 2];
    for (r, row) in x.chunks_exact(slice).enumerate() {
        stats[r * 2] = row.iter().map(|v| v * v).sum();
        stats[r * 2 + 1] = row.iter().sum();
    }
    comm(par.attn_reduce(&mut stats))?;
    let n = (slice * par.attn_tp()) as f64;
    for (r, row) in x.chunks_exact_mut(slice).enumerate() {
        let sumsq = stats[r * 2] as f64;
        let sum = stats[r * 2 + 1] as f64;
        if bias.is_some() {
            let mean = (sum / n) as f32;
            let var = (sumsq / n - (sum / n) * (sum / n)) as f32;
            let inv = (var.max(0.0) + eps).sqrt().recip();
            for (i, (v, w)) in row.iter_mut().zip(weight).enumerate() {
                *v = (*v - mean) * inv * w + bias.map_or(0.0, |b| b[i]);
            }
        } else {
            let inv = ((sumsq / n) as f32 + eps).sqrt().recip();
            for (v, w) in row.iter_mut().zip(weight) {
                *v *= inv * w;
            }
        }
    }
    Ok(())
}

pub(super) fn placeholder_expert() -> Expert {
    Expert { gate: None, up: dummy_linear(), down: dummy_linear() }
}

/// A layer that another pipeline stage runs: nothing loaded, never executed here.
pub(super) fn placeholder_layer() -> Layer {
    Layer {
        attn: Attn::None,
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
        output_gate: false,
        chunk: None,
        attn_gate: None,
        value_moe: None,
        xielu: None,
        sinks: None,
        conv_k: None,
        conv_v: None,
        attn_sub_norm: None,
        ffn_sub_norm: None,
        out: dummy_linear(),
        ffn: Ffn::None,
        attn_norm: None,
        ffn_norm: None,
        post_attn_norm: None,
        post_ffn_norm: None,
        attn_res_gate: None,
        ffn_res_gate: None,
        q_norm: None,
        k_norm: None,
        q_norm_bias: None,
        k_norm_bias: None,
        window: None,
        gate_per_head: false,
        rope_table: 0,
        kv_shared: false,
        k_eq_v: false,
        gemma: None,
        parallel: None,
        zamba: None,
    }
}

fn align_of(l: &Linear, gpu: bool) -> Result<Align, String> {
    match l.packed_storage() {
        Some((kind, _)) => alignment(kind, gpu),
        None => Ok(Align { k: 1, n: 1 }),
    }
}

/// Output rows `range` of `l` (column-parallel).
fn rows_part(l: &Linear, what: &str, range: Range<usize>, gpu: bool) -> Result<Linear, String> {
    let align = align_of(l, gpu).map_err(|e| format!("{what}: {e}"))?;
    if !range.len().is_multiple_of(align.n) {
        return Err(format!("{what}: a piece of {} output rows is not a multiple of {} (tile of the GPU kernels)", range.len(), align.n));
    }
    shard_linear(l, ShardSpec::from_range(ShardDim::Rows, range), true, what)
}

/// Input columns `range` of `l` (row-parallel); only the first tensor rank keeps the bias.
fn cols_part(l: &Linear, what: &str, range: Range<usize>, par: &ParCtx) -> Result<Linear, String> {
    let align = align_of(l, par.gpu).map_err(|e| format!("{what}: {e}"))?;
    let expected = even_split(what, l.cols, align.k, par.tp_size(), par.tp_rank)?;
    if expected != range {
        return Err(format!("{what}: internal error, column range {range:?} differs from an even split {expected:?}"));
    }
    shard_linear(l, ShardSpec::from_range(ShardDim::Cols, range), par.tp_rank == 0, what)
}

/// Input columns `range` of `l` cut over `parts` ranks (the attention ranks of one replica under attention data
/// parallelism); rank `part_index` keeps the bias only when it is the first rank of the whole stage group.
fn cols_part_parts(l: &Linear, what: &str, range: Range<usize>, parts: usize, part_index: usize, keep_bias: bool) -> Result<Linear, String> {
    let align = align_of(l, false).map_err(|e| format!("{what}: {e}"))?;
    let expected = even_split(what, l.cols, align.k, parts, part_index)?;
    if expected != range {
        return Err(format!("{what}: internal error, column range {range:?} differs from an even split {expected:?}"));
    }
    shard_linear(l, ShardSpec::from_range(ShardDim::Cols, range), keep_bias, what)
}

/// gate / up by rows, down by columns: one gated or plain feed-forward (a layer, an expert, or the shared expert).
fn shard_triplet(
    par: &ParCtx,
    gate: Option<&Linear>,
    up: &Linear,
    down: &Linear,
    what: &str,
) -> Result<(Option<Linear>, Linear, Linear), String> {
    let tp = par.tp_size();
    let align = align_of(down, par.gpu).map_err(|e| format!("{what}.down: {e}"))?;
    let range = even_split(&format!("{what}_down.weight"), down.cols, align.k, tp, par.tp_rank)?;
    if up.rows != down.cols {
        return Err(format!("{what}: up has {} rows but down has {} columns", up.rows, down.cols));
    }
    let g = match gate {
        Some(g) => Some(rows_part(g, &format!("{what}_gate.weight"), range.clone(), par.gpu)?),
        None => None,
    };
    let u = rows_part(up, &format!("{what}_up.weight"), range.clone(), par.gpu)?;
    let d = cols_part(down, &format!("{what}_down.weight"), range, par)?;
    Ok((g, u, d))
}

/// Cut layer `index` for this rank (tensor parallelism and expert parallelism). Called right after the layer was loaded, so that
/// only one layer's unsplit data is ever alive.
///
/// What each layer type does under a tensor-parallel group (`tp` ranks), with attention data parallelism splitting the group
/// into `attn_tp = tp / attention_dp` attention ranks per replica:
///
/// * standard attention: heads are split over the attention ranks; every data-parallel replica holds the same heads
///   (the weights are replicated over replicas, the KV cache and the requests are partitioned over them). The query/key
///   norm over all heads, value experts and the sub-norms are replicated (see below).
/// * MLA (multi-head latent attention): the down projections and the latent KV are replicated on every rank; only the
///   head-wise up projections (`q`, `kv_b`) and the output projection are cut over the attention ranks. The indexer
///   joins the attention ranks (its scores are a sum over heads).
/// * state-space, short convolution, recurrent and gated-delta layers: the mixer weights are replicated and run on
///   every rank; the output projection is row-parallel, so the branch is summed afterwards. A layer whose output
///   projection does not divide by the group, or whose mixer cannot be replicated (a shared KV cache of another
///   layer), is refused by name.
/// * feed-forward: gate/up by rows, down by columns over the whole stage group. Latent MoE keeps its down/up pair
///   replicated and cuts only the experts inside the latent space. Value experts pick their experts over the group
///   and join with a sum over the whole group. A joined query/key norm is applied after an all-reduce of the squared
///   sum (and the mean, with a bias) over the group. The sub-norms after the attention output and after the gated
///   activation are the same whole-row norms applied to the joined rows, so they read the joined branch.
pub(super) fn shard_layer(par: &ParCtx, layer: &mut Layer, index: usize, cfg: &ModelConfig) -> Result<(), String> {
    let tp = par.tp_size();
    if tp == 1 {
        return Ok(());
    }
    let r = par.tp_rank;
    let p = format!("blk.{index}");
    let attn_tp = par.attn_tp();
    let ar = par.attn_rank();
    match &mut layer.attn {
        Attn::None => {}
        Attn::Std { q, k, v } => {
            let split = attention_split(cfg.heads, cfg.kv_heads, attn_tp)?;
            let (qh, kh) = (split.q_range(ar), split.kv_range(ar));
            let (dk, dv) = (cfg.head_dim, cfg.value_dim);
            let q_name = format!("{p}.attn_q.weight");
            let new_q = if layer.output_gate {
                if cfg.arch.starts_with("qwen35") {
                    // [query_h, gate_h] stored side by side for every head
                    rows_part(q, &q_name, qh.start * 2 * dk..qh.end * 2 * dk, par.gpu)?
                } else {
                    let width = cfg.heads * dk;
                    shard_linear_rows_multi(q, &[qh.start * dk..qh.end * dk, width + qh.start * dk..width + qh.end * dk], &q_name)?
                }
            } else {
                rows_part(q, &q_name, qh.start * dk..qh.end * dk, par.gpu)?
            };
            let new_k = rows_part(k, &format!("{p}.attn_k.weight"), kh.start * dk..kh.end * dk, par.gpu)?;
            // a value-MoE layer carries a 1x1 placeholder `v` (its values come from the routed experts), and a
            // KV-shared layer carries one too: neither is cut, the placeholder stays
            let new_v = if v.rows == 1 && v.cols == 1 { dummy_linear() } else { rows_part(v, &format!("{p}.attn_v.weight"), kh.start * dv..kh.end * dv, par.gpu)? };
            *q = new_q;
            *k = new_k;
            *v = new_v;
            layer.out = cols_part_parts(&layer.out, &format!("{p}.attn_output.weight"), qh.start * dv..qh.end * dv, attn_tp, ar, par.tp_rank == 0)?;
            if let Some(g) = &layer.attn_gate {
                layer.attn_gate = Some(rows_part(g, &format!("{p}.attn_gate.weight"), qh.start * dv..qh.end * dv, par.gpu)?);
            }
            if let Some(s) = &layer.sinks {
                layer.sinks = Some(s[qh.clone()].to_vec());
            }
            if cfg.qk_norm == QkNorm::Full {
                // the joined norm weight (and bias) span the whole projected vector: every rank keeps its slice
                if let Some(w) = &layer.q_norm {
                    let slice = qh.start * dk..qh.end * dk;
                    layer.q_norm = Some(w[slice.clone()].to_vec());
                    if let Some(b) = &layer.q_norm_bias {
                        layer.q_norm_bias = Some(b[slice].to_vec());
                    }
                }
                if let Some(w) = &layer.k_norm {
                    let slice = kh.start * dk..kh.end * dk;
                    layer.k_norm = Some(w[slice.clone()].to_vec());
                    if let Some(b) = &layer.k_norm_bias {
                        layer.k_norm_bias = Some(b[slice].to_vec());
                    }
                }
            }
            if let Some(w) = &layer.attn_sub_norm {
                // the sub-norm over the attention output spans the whole row: keep this rank's slice
                let slice = (qh.start * dv)..(qh.end * dv);
                layer.attn_sub_norm = Some(w[slice].to_vec());
            }
            if layer.ffn_sub_norm.is_some() {
                let ff = layer.ffn_sub_norm.as_ref().expect("sub-norm").len();
                if ff.is_multiple_of(tp) {
                    let part = ff / tp;
                    let w = layer.ffn_sub_norm.take().expect("sub-norm");
                    layer.ffn_sub_norm = Some(w[r * part..(r + 1) * part].to_vec());
                }
            }
            if let Some(vm) = &mut layer.value_moe {
                for (e, expert) in vm.experts.iter_mut().enumerate() {
                    // every rank computes every chosen expert, but only its slice of the value width: the row
                    // shard keeps this rank's output rows and the values are summed over the group afterwards
                    // (see `value_moe_forward` in the decoder)
                    *expert = cols_part_tp(expert, &format!("{p}.attn_v_exps.{e}"), par, tp)?;
                }
            }
        }
        Attn::Mla(m) => {
            // Replicated latent KV: the down projections stay whole on every rank; the head-wise up projections and
            // the output projection are cut over the attention ranks, exactly like standard attention heads.
            let mc = cfg.mla.as_ref().ok_or("MLA layer without an MLA configuration")?;
            let split = attention_split(cfg.heads, cfg.heads, attn_tp)?;
            let qh = split.q_range(ar);
            let (dk, dv) = (mc.nope + mc.rope, mc.value);
            if let Some((down, _norm)) = &m.q_a {
                if down.cols / attn_tp < 1 {
                    return Err(format!("{p}.attn_q_a.weight: the low-rank query cannot be cut {attn_tp} ways"));
                }
            }
            // q: [heads * dk x q_in] (full query or the up projection behind q_a)
            m.q = rows_part(&m.q, &format!("{p}.attn_q.weight"), qh.start * dk..qh.end * dk, par.gpu)?;
            // kv_b: [heads * (nope + value) x kv_lora]
            m.kv_b = rows_part(&m.kv_b, &format!("{p}.attn_kv_b.weight"), qh.start * (mc.nope + mc.value)..qh.end * (mc.nope + mc.value), par.gpu)?;
            layer.out = cols_part_parts(&layer.out, &format!("{p}.attn_output.weight"), qh.start * dv..qh.end * dv, attn_tp, ar, par.tp_rank == 0)?;
            if let Some(g) = &layer.attn_gate {
                layer.attn_gate = Some(rows_part(g, &format!("{p}.attn_gate.weight"), qh.start * dv..qh.end * dv, par.gpu)?);
            }
        }
        Attn::ShortConv(m) => {
            // replicated mixer: the input projection and the convolution stay whole; the output projection is
            // row-parallel and its partial sums are joined after the branch (the host pass already sums there).
            let out_cols = layer.out.cols;
            if !out_cols.is_multiple_of(tp) {
                return Err(format!(
                    "{p}.shortconv_out.weight: input width {out_cols} split {tp} ways is {} values per rank; use --tensor-parallel {}, or pipeline parallelism",
                    out_cols / tp,
                    crate::parallel::shard::valid_parts(out_cols, 1, 64).iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
                ));
            }
            layer.out = cols_part(&layer.out, &format!("{p}.shortconv_out.weight"), (r * out_cols / tp)..((r + 1) * out_cols / tp), par)?;
            let _ = m;
        }
        Attn::Mamba(m) => {
            let out_cols = layer.out.cols;
            if !out_cols.is_multiple_of(tp) {
                return Err(format!("{p}.ssm_out.weight: input width {out_cols} split {tp} ways is {} values per rank; use pipeline parallelism", out_cols / tp));
            }
            layer.out = cols_part(&layer.out, &format!("{p}.ssm_out.weight"), (r * out_cols / tp)..((r + 1) * out_cols / tp), par)?;
            let _ = m;
        }
        Attn::Mamba1(m) => {
            let out_cols = layer.out.cols;
            if !out_cols.is_multiple_of(tp) {
                return Err(format!("{p}.ssm_out.weight: input width {out_cols} split {tp} ways is {} values per rank; use pipeline parallelism", out_cols / tp));
            }
            layer.out = cols_part(&layer.out, &format!("{p}.ssm_out.weight"), (r * out_cols / tp)..((r + 1) * out_cols / tp), par)?;
            let _ = m;
        }
        Attn::Linear(d) => {
            // Gated DeltaNet: the recurrent mixer is replicated; the output gate and the output projection are cut
            // over the attention ranks and joined after the branch.
            let mc = cfg
                .delta
                .as_ref()
                .ok_or("DeltaNet layer without a delta configuration")?;
            let width = mc.v_heads * mc.v_dim;
            if width % attn_tp != 0 {
                return Err(format!("{p}: the gated-delta output width {width} cannot be split {attn_tp} ways"));
            }
            let part = width / attn_tp;
            let range = ar * part..(ar + 1) * part;
            layer.out = cols_part_parts(&layer.out, &format!("{p}.attn_output.weight"), range.clone(), attn_tp, ar, par.tp_rank == 0)?;
            d.gate = rows_part(&d.gate, &format!("{p}.attn_gate.weight"), range.clone(), par.gpu)?;
            let _ = d;
        }
        Attn::Kda(_) | Attn::Rwkv(_) | Attn::Rglru(_) | Attn::Xlstm(_) => {
            // These mixers keep per-sequence recurrent state and their output projection is the whole residual width
            // times an inner width that does not divide by the group in general. Replicating the mixer and cutting
            // only the output projection would need the branch sum of the host pass, which exists, but the state of
            // one sequence would have to advance on every rank with the same tokens (it does, through the step
            // descriptor) and the checkpoint and snapshot operations of the group already cover it. What is missing
            // is a cut rule for the output projection of each of these families by a proven width, so they stay
            // pipeline-only for now, with the reason named.
            return Err(format!(
                "{p}: this recurrent layer type (KDA/RWKV/RG-LRU/xLSTM) is replicated under tensor parallelism only behind --pipeline-parallel-size today; its output projection has no proven cut rule for {tp} ranks"
            ));
        }
    }
    let ep = par.cfg.expert_parallel;
    match &mut layer.ffn {
        Ffn::None => {}
        Ffn::Gated { gate, up, down } => {
            let (g, u, d) = shard_triplet(par, Some(gate), up, down, &format!("{p}.ffn"))?;
            *gate = g.ok_or("gate lost")?;
            *up = u;
            *down = d;
        }
        Ffn::Plain { up, down } => {
            let (_, u, d) = shard_triplet(par, None, up, down, &format!("{p}.ffn"))?;
            *up = u;
            *down = d;
        }
        Ffn::Moe(moe) => {
            let experts = moe.experts.len();
            if moe.latent.is_some() {
                // Latent MoE: the down/up pair around the experts stays replicated; the experts inside the latent
                // space are dealt over the group (expert-parallel) or cut by the latent width (tensor-parallel).
                // The latent norm runs after the join in the host pass, so the per-rank partials add up there.
                if ep {
                    let mine = par.my_experts(experts);
                    for (e, expert) in moe.experts.iter_mut().enumerate() {
                        if !mine.contains(&e) {
                            *expert = placeholder_expert();
                        } else if par.ep_tp_size() > 1 {
                            // hybrid: the experts of my group are cut inside the group, like the non-latent arm
                            let (g, u, d) = shard_triplet_ep(par, expert.gate.as_ref(), &expert.up, &expert.down, &format!("{p}.ffn_exps.{e}"))?;
                            *expert = Expert { gate: g, up: u, down: d };
                        }
                    }
                } else {
                    for (e, expert) in moe.experts.iter_mut().enumerate() {
                        let (g, u, d) = shard_triplet(par, expert.gate.as_ref(), &expert.up, &expert.down, &format!("{p}.ffn_exps.{e}"))?;
                        *expert = Expert { gate: g, up: u, down: d };
                    }
                }
            } else if ep {
                let mine = par.my_experts(experts);
                let hybrid = par.ep_tp_size();
                for (e, expert) in moe.experts.iter_mut().enumerate() {
                    if !mine.contains(&e) {
                        *expert = placeholder_expert();
                    } else if hybrid > 1 {
                        let (g, u, d) = shard_triplet_ep(par, expert.gate.as_ref(), &expert.up, &expert.down, &format!("{p}.ffn_exps.{e}"))?;
                        *expert = Expert { gate: g, up: u, down: d };
                    }
                }
            } else {
                for (e, expert) in moe.experts.iter_mut().enumerate() {
                    let (g, u, d) = shard_triplet(par, expert.gate.as_ref(), &expert.up, &expert.down, &format!("{p}.ffn_exps.{e}"))?;
                    *expert = Expert { gate: g, up: u, down: d };
                }
            }
            // the shared expert is replicated only when the all-to-all dispatch actually runs (it computes the
            // shared expert once, on the token owner); under hybrid expert parallelism the local path runs it on
            // every rank, so it must be cut like under the all-reduce combine
            let replicate_shared = ep && par.cfg.ep_dispatch == EpDispatch::AllToAll && par.ep_tp_size() == 1;
            if !replicate_shared {
                if let Some((shared, gate_vector)) = moe.shared.take() {
                    let fits = shared.down.cols.is_multiple_of(tp)
                        && align_of(&shared.down, par.gpu).is_ok_and(|a| (shared.down.cols / tp).is_multiple_of(a.k) && (shared.down.cols / tp).is_multiple_of(a.n));
                    if fits {
                        let (g, u, d) = shard_triplet(par, shared.gate.as_ref(), &shared.up, &shared.down, &format!("{p}.ffn_shexp"))?;
                        moe.shared = Some((Expert { gate: g, up: u, down: d }, gate_vector));
                    } else if r == 0 {
                        // does not divide: rank 0 computes the whole shared expert, the sum over ranks adds it once
                        moe.shared = Some((shared, gate_vector));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Row shard of one value expert: the expert projects to the whole value width, so every rank keeps the rows of
/// its slice of the value width and the values are summed over the group.
fn cols_part_tp(l: &Linear, what: &str, par: &ParCtx, tp: usize) -> Result<Linear, String> {
    let align = align_of(l, par.gpu).map_err(|e| format!("{what}: {e}"))?;
    let range = even_split(what, l.rows, align.n, tp, par.tp_rank)?;
    shard_linear(l, ShardSpec::from_range(ShardDim::Rows, range), true, what)
}

/// Feed-forward of one expert under hybrid expert parallelism: gate/up by rows and down by columns over the expert
/// tensor ranks of one expert-parallel group (not over the whole stage group).
fn shard_triplet_ep(
    par: &ParCtx,
    gate: Option<&Linear>,
    up: &Linear,
    down: &Linear,
    what: &str,
) -> Result<(Option<Linear>, Linear, Linear), String> {
    let etp = par.ep_tp_size();
    let er = par.ep_rank();
    let align = align_of(down, par.gpu).map_err(|e| format!("{what}.down: {e}"))?;
    let range = even_split(&format!("{what}_down.weight"), down.cols, align.k, etp, er)?;
    if up.rows != down.cols {
        return Err(format!("{what}: up has {} rows but down has {} columns", up.rows, down.cols));
    }
    let g = match gate {
        Some(g) => Some(rows_part(g, &format!("{what}_gate.weight"), range.clone(), par.gpu)?),
        None => None,
    };
    let u = rows_part(up, &format!("{what}_up.weight"), range.clone(), par.gpu)?;
    let d = shard_linear(down, ShardSpec::from_range(ShardDim::Cols, range), er == 0, &format!("{what}_down.weight"))?;
    Ok((g, u, d))
}

/// The configuration seen by one rank's decoder: its share of the heads and of the feed-forward width.
pub(super) fn localize_cfg(par: &ParCtx, cfg: &ModelConfig) -> Result<ModelConfig, String> {
    let mut out = cfg.clone();
    let tp = par.tp_size();
    if tp == 1 {
        return Ok(out);
    }
    if !cfg.uniform_geometry() {
        return Err("tensor parallelism is not supported for models with per-layer attention geometry".into());
    }
    // Attention heads are cut over the attention ranks; every data-parallel replica holds the same heads, so the
    // local geometry names one replica's share. For MLA the expanded per-head cache of the host pass is per local
    // head as well, so its kv_heads localizes the same way (the latent cache itself is replicated, see `shard_layer`).
    let attn_tp = par.attn_tp();
    let split = attention_split(cfg.heads, cfg.kv_heads, attn_tp)?;
    out.heads = split.heads_local;
    out.kv_heads = split.kv_local;
    out.ff = cfg.ff / tp;
    if let Some(slopes) = &cfg.alibi_slopes {
        out.alibi_slopes = Some(slopes[split.q_range(par.attn_rank())].to_vec());
    }
    if let Some(moe) = &mut out.moe {
        if !par.cfg.expert_parallel {
            moe.expert_ff /= tp;
        } else if par.ep_tp_size() > 1 {
            moe.expert_ff /= par.ep_tp_size();
        }
        moe.shared_ff /= tp;
    }
    Ok(out)
}

/// Pipeline stages keep a KV cache only for their own layers: in the returned configuration the other layers get no KV heads, so the
/// KV pool layout (host buffers; the device pools are cut from it) is as big as the stage's share of the layers. Layers that read the cache of an earlier layer have to find
/// it on the same stage.
pub(super) fn stage_local_kv(par: &ParCtx, cfg: &ModelConfig) -> Result<ModelConfig, String> {
    let mut cfg = cfg.clone();
    if par.pp_size() == 1 {
        return Ok(cfg);
    }
    let range = par.layer_range(cfg.layers);
    for layer in range.clone() {
        if let Some(source) = cfg.layer_kv_source(layer) {
            if !range.contains(&source) {
                return Err(format!(
                    "layer {layer} reads the KV cache of layer {source}, which another pipeline stage holds; this model cannot be split at that point (use fewer devices)"
                ));
            }
        }
    }
    let mut geoms = cfg.layer_geoms.take().unwrap_or_else(|| {
        (0..cfg.layers)
            .map(|_| crate::config::LayerGeom {
                heads: cfg.heads,
                kv_heads: cfg.kv_heads,
                head_dim: cfg.head_dim,
                value_dim: cfg.value_dim,
                kv_source: None,
                ff: cfg.ff,
            })
            .collect()
    });
    for (layer, geom) in geoms.iter_mut().enumerate() {
        if !range.contains(&layer) {
            geom.kv_heads = 0;
            geom.kv_source = None;
        }
    }
    cfg.layer_geoms = Some(geoms);
    Ok(cfg)
}

/// The output head: this rank's slice of the vocabulary.
pub(super) fn shard_head(par: &ParCtx, head: Linear, vocab: usize) -> Result<Linear, String> {
    let tp = par.tp_size();
    if tp == 1 {
        return Ok(head);
    }
    let n = align_of(&head, par.gpu)?.n;
    let range = vocab_range(vocab, tp, n, par.tp_rank);
    if range.is_empty() {
        return Err(format!("the vocabulary of {vocab} rows is too small for {tp} tensor-parallel ranks"));
    }
    shard_linear(&head, ShardSpec::from_range(ShardDim::Rows, range), true, "output.weight")
}

/// The row alignment `shard_head` cuts a packed head by (1 for an unpacked head).
pub(super) fn head_align_n(kind: u32, gpu: bool) -> usize {
    alignment(kind, gpu).map(|a| a.n).unwrap_or(1)
}

/// Vocabulary-parallel embedding: this rank keeps the rows `first..first+held`; the other rows read as zeros and the lookups are summed.
/// The table reader keeps the same slice: its file offset moves by the dropped rows, a RAM copy is rebased to the
/// shard (built from the whole table above), and its hot-row cache is emptied, because its ids now name shard-local
/// rows. Without this, rank 1 would read rank 0's rows through the reader while the mapping slice is correct.
pub(super) fn shard_embedding(par: &ParCtx, embedding: &mut Embedding) -> Result<(), String> {
    let tp = par.tp_size();
    if tp == 1 || !par.cfg.vocab_parallel_embedding {
        return Ok(());
    }
    let chunk = embedding.rows.div_ceil(tp);
    let first = (par.tp_rank * chunk).min(embedding.rows);
    let held = chunk.min(embedding.rows - first);
    embedding.data = embedding.data.slice(first * embedding.row_bytes, held * embedding.row_bytes)?;
    embedding.first_row = first;
    embedding.held = held;
    if embedding.table.is_some() {
        // `table` is behind an Arc shared for the decoder; sharding happens once at load, before any read.
        let table = embedding.table.as_mut().and_then(|t| Arc::get_mut(t)).ok_or("embedding table is shared before sharding (internal error)")?;
        table.keep_rows(first, held)?;
    }
    Ok(())
}

/// Row groups of a batch that belong to one sequence (consecutive rows with the same block table), then packed into at most
/// `want` contiguous micro-batches of similar size.
pub(super) fn microbatch_ranges(tables: &[i64], stride: usize, rows: usize, want: usize) -> Vec<Range<usize>> {
    if rows == 0 || want <= 1 || stride == 0 {
        return std::iter::once(0..rows).collect();
    }
    let mut groups: Vec<Range<usize>> = Vec::new();
    let mut start = 0;
    for r in 1..=rows {
        if r == rows || tables[r * stride..(r + 1) * stride] != tables[(r - 1) * stride..r * stride] {
            groups.push(start..r);
            start = r;
        }
    }
    if groups.len() < 2 {
        return std::iter::once(0..rows).collect();
    }
    let target = rows.div_ceil(want.min(groups.len()));
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut current = groups[0].clone();
    for g in &groups[1..] {
        if current.len() >= target {
            out.push(current);
            current = g.clone();
        } else {
            current.end = g.end;
        }
    }
    out.push(current);
    out
}

impl RustDecoder {
    /// Rank 0 keeps the handles of the other ranks' threads so that dropping the decoder ends them.
    pub(crate) fn attach_group_threads(&self, handles: Vec<std::thread::JoinHandle<()>>) {
        if let Some(par) = &self.par {
            par.attach_workers(handles);
        }
    }

    pub(super) fn par_tp_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        match &self.par {
            Some(par) => comm(par.tp_reduce(data)),
            None => Ok(()),
        }
    }

    /// The embedding rows are split by vocabulary: sum the lookups of the tensor-parallel group.
    pub(super) fn par_embed_reduce(&self, x: &mut [f32]) -> Result<(), String> {
        match &self.par {
            Some(par) if par.cfg.vocab_parallel_embedding && par.tp_size() > 1 => comm(par.tp_reduce(x)),
            _ => Ok(()),
        }
    }

    /// Expert parallelism: drop the routes to experts that another rank holds. With `--expert-rebalance` the
    /// held set is the installed placement (replicas included): a rank keeps only the experts in its placement
    /// list. Otherwise it is the contiguous range (`my_experts`).
    pub(super) fn par_filter_routes(&self, routed: &mut [Vec<(usize, f32)>]) {
        if let Some(par) = &self.par {
            if par.cfg.expert_parallel && par.tp_size() > 1 {
                if par.cfg.expert_rebalance {
                    let held: Vec<bool> = match &*self.expert_placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                        Some(placement) => {
                            let mut held = vec![false; routed.len()];
                            if let Some(list) = placement.get(par.tp_rank) {
                                for &e in list {
                                    if (e as usize) < held.len() {
                                        held[e as usize] = true;
                                    }
                                }
                            }
                            held
                        }
                        None => par.my_experts(routed.len()).fold(vec![false; routed.len()], |mut v, e| {
                            v[e] = true;
                            v
                        }),
                    };
                    for (e, route) in routed.iter_mut().enumerate() {
                        if !held[e] {
                            route.clear();
                        }
                    }
                } else {
                    let mine = par.my_experts(routed.len());
                    for (e, route) in routed.iter_mut().enumerate() {
                        if !mine.contains(&e) {
                            route.clear();
                        }
                    }
                }
            }
        }
    }

    /// Sum the attention branch over the attention ranks of one replica (no-op without attention tensor parallelism).
    pub(super) fn par_attn_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        match &self.par {
            Some(par) => comm(par.attn_reduce(data)),
            None => Ok(()),
        }
    }

    /// Attention data parallelism: after the replica-local attention sum, every rank holds the branch values of
    /// its own replica's rows only. Gather the branch rows over the data-parallel group and pick, per row, the
    /// copy its owner computed. `data` is rows x width in place; `replicas[row]` is the owning replica.
    pub(super) fn par_dp_gather(&self, data: &mut [f32], replicas: &[u32], width: usize) -> Result<(), String> {
        let Some(par) = &self.par else { return Ok(()) };
        let dp = par.attn_dp();
        if dp <= 1 || replicas.is_empty() {
            return Ok(());
        }
        let rows = data.len() / width.max(1);
        let mut gathered = vec![0.0f32; dp * data.len()];
        let started = std::time::Instant::now();
        comm(par.dp.all_gather(data, &mut gathered))?;
        par.timings.add_collective(started);
        for r in 0..rows {
            let owner = replicas[r] as usize;
            if owner != par.dp_rank() {
                let src = owner * data.len() + r * width;
                data[r * width..(r + 1) * width].copy_from_slice(&gathered[src..src + width]);
            }
        }
        Ok(())
    }

    /// The feed-forward of a layer including the sum over the tensor-parallel group.
    pub(super) fn ffn_forward(
        &self,
        layer_idx: usize,
        layer: &Layer,
        input: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        let Some(par) = &self.par else {
            return self.ffn_forward_local(layer_idx, layer, input, workspace);
        };
        if par.tp_size() == 1 {
            return self.ffn_forward_local(layer_idx, layer, input, workspace);
        }
        if let (Ffn::Moe(moe), true, EpDispatch::AllToAll) = (&layer.ffn, par.cfg.expert_parallel && par.ep_tp_size() == 1, par.cfg.ep_dispatch) {
            return self.moe_alltoall(layer_idx, par, moe, input, workspace);
        }
        // Under attention data parallelism every rank computes the feed-forward on its own column shard and the
        // group sum joins the shards, so every row is complete on every rank (the replica partition applies to
        // the attention branch and its KV cache, not to the feed-forward).
        let mut out = self.ffn_forward_local(layer_idx, layer, input, workspace)?;
        // hybrid expert parallelism: an expert's partial output is summed inside its group first, then the groups
        // are summed; the shared expert and a dense feed-forward are summed over the whole stage group
        if par.cfg.expert_parallel && par.ep_tp_size() > 1 && matches!(layer.ffn, Ffn::Moe(_)) {
            comm(par.ep_tp_reduce(&mut out))?;
            comm(par.ep_group_reduce(&mut out))?;
        } else {
            comm(par.tp_reduce(&mut out))?;
        }
        Ok(out)
    }

    /// Mixture of experts with token dispatch and combine by all-to-all (`--expert-parallel --ep-dispatch alltoall`). Every rank
    /// owns a contiguous block of the tokens: it sends each of its tokens to the ranks that hold the chosen experts, receives the
    /// tokens that chose its experts, computes them, and sends the results back; the block is then gathered on all ranks. The
    /// per-token sum runs over the experts in ascending order, like the single-device code.
    fn moe_alltoall(
        &self,
        layer_idx: usize,
        par: &ParCtx,
        moe: &Moe,
        input: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        let cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
        let (tp, rank) = (par.tp_size(), par.tp_rank);
        let hidden = self.cfg.hidden;
        let tokens = input.len() / hidden;
        if tokens >= 1 << 24 {
            return Err("too many tokens for the all-to-all dispatch".into());
        }
        let routed = self.moe_route_inner(moe, input)?;
        self.count_expert_route(layer_idx, &routed);
        let experts = routed.len();
        let block = tokens.div_ceil(tp);
        let mine = (rank * block).min(tokens)..((rank + 1) * block).min(tokens);
        let owner = |e: usize, t: usize| self.expert_owner_for_token(e, t);
        // latent-space experts read the down-projection, not the hidden state: dispatch in the expert width and
        // project back on the sender (the down/up pair and the latent norm are replicated, applied once there)
        let latent_in;
        let (expert_input, width): (&[f32], usize) = match &moe.latent {
            Some((down, _)) => {
                latent_in = down.forward(input)?;
                let w = latent_in.len() / tokens.max(1);
                (&latent_in[..], w)
            }
            None => (input, hidden),
        };
        let entry = 3 + width;
        let mut parts: Vec<Vec<f32>> = vec![Vec::new(); tp];
        for (e, route) in routed.iter().enumerate() {
            for &(t, w) in route {
                if !mine.contains(&t) {
                    continue;
                }
                let part = &mut parts[owner(e, t)];
                let x = &expert_input[t * width..(t + 1) * width];
                if cfg.input_scaled {
                    part.extend([t as f32, e as f32, 1.0]);
                    part.extend(x.iter().map(|v| v * w));
                } else {
                    part.extend([t as f32, e as f32, w]);
                    part.extend_from_slice(x);
                }
            }
        }
        let send_counts: Vec<usize> = parts.iter().map(Vec::len).collect();
        let send: Vec<f32> = parts.concat();
        let recv_counts = comm(par.tp.exchange_counts(&send_counts))?;
        let mut recv = vec![0.0f32; recv_counts.iter().sum()];
        comm(par.tp.all_to_all(&send, &send_counts, &mut recv, &recv_counts))?;
        // compute the received tokens expert by expert
        let total_entries = recv.len() / entry;
        let mut by_expert: Vec<Vec<usize>> = vec![Vec::new(); experts];
        for i in 0..total_entries {
            by_expert[recv[i * entry + 1] as usize].push(i);
        }
        let mut results = vec![0.0f32; total_entries * width];
        for (e, list) in by_expert.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let mut gathered = Vec::with_capacity(list.len() * width);
            for &i in list {
                gathered.extend_from_slice(&recv[i * entry + 3..(i + 1) * entry]);
            }
            let out = self.expert_forward_clamped(&moe.experts[e], &gathered, workspace, cfg.routed_clamp(layer_idx))?;
            for (slot, &i) in list.iter().enumerate() {
                results[i * width..(i + 1) * width].copy_from_slice(&out[slot * width..(slot + 1) * width]);
            }
        }
        // send [token, weight, result...] back to the rank the entry came from, in the order it was received
        let reply_width = 2 + width;
        let mut reply = Vec::with_capacity(total_entries * reply_width);
        let mut reply_counts = Vec::with_capacity(tp);
        for &count in &recv_counts {
            reply_counts.push(count / entry * reply_width);
        }
        for i in 0..total_entries {
            reply.extend([recv[i * entry], recv[i * entry + 2]]);
            reply.extend_from_slice(&results[i * width..(i + 1) * width]);
        }
        let back_counts: Vec<usize> = send_counts.iter().map(|c| c / entry * reply_width).collect();
        let mut back = vec![0.0f32; back_counts.iter().sum()];
        comm(par.tp.all_to_all(&reply, &reply_counts, &mut back, &back_counts))?;
        // sum the returned expert outputs in the expert width, then (latent) norm + up-project once per token
        let mut own_latent = vec![0.0f32; block * width];
        for i in 0..back.len() / reply_width {
            let row = &back[i * reply_width..(i + 1) * reply_width];
            let t = row[0] as usize - mine.start;
            let w = row[1];
            for (d, v) in own_latent[t * width..(t + 1) * width].iter_mut().zip(&row[2..]) {
                *d += w * v;
            }
        }
        let mut own = match &moe.latent {
            Some((_, up)) => {
                if let Some(norm) = &moe.latent_norm {
                    rms(&mut own_latent, norm, self.cfg.eps);
                }
                up.forward(&own_latent)?
            }
            None => own_latent,
        };
        if let Some((shared, gate)) = &moe.shared {
            if !mine.is_empty() {
                let x = &input[mine.start * hidden..mine.end * hidden];
                let result = self.expert_forward_clamped(shared, x, workspace, cfg.shared_clamp(layer_idx))?;
                for (local, t) in mine.clone().enumerate() {
                    let xt = &input[t * hidden..(t + 1) * hidden];
                    let scale = gate.as_ref().map_or(1.0, |g| {
                        let dot: f32 = g.iter().zip(xt).map(|(a, b)| a * b).sum();
                        1.0 / (1.0 + (-dot).exp())
                    });
                    for (d, r) in own[local * hidden..(local + 1) * hidden].iter_mut().zip(&result[local * hidden..(local + 1) * hidden]) {
                        *d += scale * r;
                    }
                }
            }
        }
        let mut gathered = vec![0.0f32; tp * block * hidden];
        comm(par.tp.all_gather(&own, &mut gathered))?;
        gathered.truncate(tokens * hidden);
        Ok(gathered)
    }

    /// Logits of this rank's vocabulary slice (`rows x local`) to the full `rows x vocab` on every rank of the group.
    pub(super) fn par_head_gather(&self, local: Vec<f32>, rows: usize) -> Result<Vec<f32>, String> {
        let Some(par) = &self.par else { return Ok(local) };
        let tp = par.tp_size();
        if tp == 1 {
            return Ok(local);
        }
        let vocab = self.cfg.vocab;
        let align = align_of(&self.head, par.gpu)?.n;
        let chunk = vocab_chunk(vocab, tp, align);
        let mine = vocab_range(vocab, tp, align, par.tp_rank);
        if local.len() != rows * mine.len() {
            return Err(format!("{} local logits for {rows} rows of {} vocabulary entries", local.len(), mine.len()));
        }
        let mut send = vec![0.0f32; rows * chunk];
        for row in 0..rows {
            send[row * chunk..row * chunk + mine.len()].copy_from_slice(&local[row * mine.len()..(row + 1) * mine.len()]);
        }
        let mut recv = vec![0.0f32; tp * rows * chunk];
        comm(par.tp.all_gather(&send, &mut recv))?;
        let mut full = vec![0.0f32; rows * vocab];
        for r in 0..tp {
            let range = vocab_range(vocab, tp, align, r);
            for row in 0..rows {
                full[row * vocab + range.start..row * vocab + range.end]
                    .copy_from_slice(&recv[(r * rows + row) * chunk..(r * rows + row) * chunk + range.len()]);
            }
        }
        Ok(full)
    }

    /// Greedy ids from the vocabulary slices without moving the logits: every rank finds the largest entry of its slice, the
    /// `(value, index)` pairs are gathered and the largest wins (the lowest index on a tie, like the single-device argmax).
    #[allow(dead_code)] // used by the tests; the device path will call it once logits are sampled on the GPU
    pub(crate) fn par_argmax(&self, local: &[f32], rows: usize) -> Result<Vec<i32>, String> {
        let Some(par) = &self.par else { return Err("not a parallel decoder".into()) };
        let tp = par.tp_size();
        let vocab = self.cfg.vocab;
        let align = align_of(&self.head, par.gpu)?.n;
        let mine = vocab_range(vocab, tp, align, par.tp_rank);
        let mut pairs = vec![0.0f32; rows * 2];
        for row in 0..rows {
            let slice = &local[row * mine.len()..(row + 1) * mine.len()];
            let mut best = 0;
            for (i, v) in slice.iter().enumerate() {
                if *v > slice[best] {
                    best = i;
                }
            }
            pairs[row * 2] = slice[best];
            pairs[row * 2 + 1] = f32::from_bits((mine.start + best) as u32);
        }
        let mut all = vec![0.0f32; tp * rows * 2];
        if tp > 1 {
            comm(par.tp.all_gather(&pairs, &mut all))?;
        } else {
            all.copy_from_slice(&pairs);
        }
        let mut ids = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut best_value = f32::NEG_INFINITY;
            let mut best_index = u32::MAX;
            for r in 0..tp {
                let value = all[(r * rows + row) * 2];
                let index = all[(r * rows + row) * 2 + 1].to_bits();
                if value > best_value || (value == best_value && index < best_index) {
                    best_value = value;
                    best_index = index;
                }
            }
            ids.push(best_index as i32);
        }
        Ok(ids)
    }

    /// Sizes of the key and value buffers one rank needs for the host path (after its heads were localised).
    pub(crate) fn kv_buffer_lens(&self) -> (usize, usize) {
        (self.kvl.key_total, self.kvl.value_total)
    }

    /// Forward step of a parallel decoder: rank 0 announces the step, every rank runs its stage on micro-batches, the logits end
    /// up on rank 0.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn par_forward(
        &self,
        par: &Arc<ParCtx>,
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
        let result = self.par_forward_inner(par, ids, lengths, tables, key, value, logit_rows, embeddings, overrides, capture);
        if result.is_err() && par.is_leader() {
            // the step was broadcast (or a state op answered): a leader error of its
            // own (device OOM, refused shape) must not leave the workers waiting
            // for activations of a step that failed — abort the group at once
            par.control.abort();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn par_forward_inner(
        &self,
        par: &Arc<ParCtx>,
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
        if embeddings {
            return Err("embedding output is not available with tensor / pipeline parallelism (it belongs to the first stage)".into());
        }
        // EPLB (`--expert-rebalance`): before a new step is announced, the leader may plan a fresh placement
        // from the counted window and install it on every rank between steps. Workers apply it in their
        // between-step wait when the broadcast arrives. The token stream is untouched (same experts, same
        // weights, possibly another replica).
        if par.is_leader() && par.cfg.expert_rebalance {
            self.maybe_rebalance_experts(par)?;
        }
        // The hidden state the MTP block reads is the last stage's output rows: the capture rides the step and the
        // last stage fills it (see `forward_batch`), so a parallel group can serve an MTP draft step.
        // From the broadcast on, any error on the leader aborts the group: the
        // workers have taken the step and would otherwise wait for activations
        // of a step that will never come (and take the next step's for it).
        if par.is_leader() {
            let settings = self.row_settings();
            let desc = StepDesc {
                ids: ids.to_vec(),
                lengths: lengths.to_vec(),
                tables: tables.to_vec(),
                logit_rows: logit_rows.to_vec(),
                embeddings,
                overrides: overrides.to_vec(),
                batch_invariant: crate::cpu_kernels::batch_invariant(),
                row_positions3: settings.positions3,
                row_deepstack: settings.deepstack,
                row_visible_lengths: settings.visible_lengths,
                layer_tap: settings.layer_tap,
                row_replicas: settings.replicas,
            };
            let mut bytes = desc.encode();
            comm(par.control.broadcast_bytes(&mut bytes, 0))?;
        }
        let rows = ids.len();
        // attention data parallelism: rebase this rank's segment of the global block ids to local pool ids
        // (foreign rows map to block 0 — they are skipped below and never read it)
        let rebased;
        let tables: &[i64] = if par.attn_dp() > 1 {
            let reps = self.row_replicas().filter(|r| r.len() == rows);
            match reps {
                Some(reps) => {
                    let me = par.dp_rank() as u32;
                    let offset = self.dp_pool_offset as i64;
                    let mut t = tables.to_vec();
                    for r in 0..rows {
                        let row = &mut t[r * self.stride..(r + 1) * self.stride];
                        if reps[r] == me {
                            for b in row.iter_mut() {
                                if *b >= 0 {
                                    *b -= offset;
                                    if *b < 0 || *b as usize >= self.pool_blocks {
                                        return Err(format!("block {b} of replica {me} is outside this rank's KV segment of {} blocks (placement bug)", self.pool_blocks));
                                    }
                                }
                            }
                        } else {
                            row.fill(0);
                        }
                    }
                    rebased = t;
                    &rebased[..]
                }
                None => tables,
            }
        } else {
            tables
        };
        let vocab = self.cfg.vocab;
        let wanted = if par.pp_size() > 1 {
            if par.cfg.microbatches > 0 {
                par.cfg.microbatches
            } else {
                par.pp_size()
            }
        } else {
            1
        };
        let ranges = microbatch_ranges(tables, self.stride, rows, wanted);
        // The MTP capture is the hidden rows of the last stage (all rows, in batch order). Every rank of the last
        // stage holds the same rows after its attention sum, but only the output rank gathers them for the leader.
        let capture_rows = if capture.is_some() { rows } else { 0 };
        let mut captured: Vec<f32> = Vec::new();
        let mut logits = vec![0.0f32; if par.is_last_stage() { logit_rows.len() * vocab } else { 0 }];
        for range in &ranges {
            let mut positions = Vec::new();
            let mut local_rows = Vec::new();
            for (position, &row) in logit_rows.iter().enumerate() {
                if range.contains(&row) {
                    positions.push(position);
                    local_rows.push(row - range.start);
                }
            }
            let sub_overrides: Vec<(usize, Vec<f32>)> =
                overrides.iter().filter(|(row, _)| range.contains(row)).map(|(row, x)| (*row - range.start, x.clone())).collect();
            let mut sub_capture: Vec<f32> = Vec::new();
            let out = self.forward_batch(
                &ids[range.clone()],
                &lengths[range.clone()],
                &tables[range.start * self.stride..range.end * self.stride],
                key,
                value,
                &local_rows,
                false,
                &sub_overrides,
                if capture.is_some() { Some(&mut sub_capture) } else { None },
            )?;
            if capture.is_some() && par.is_last_stage() {
                // rows of this micro-batch, in order; padding rows of an empty range contribute nothing
                if sub_capture.len() == (range.end - range.start) * self.cfg.hidden {
                    captured.extend_from_slice(&sub_capture);
                } else if !range.is_empty() {
                    return Err(format!("the last stage captured {} hidden values for {} rows", sub_capture.len(), range.len()));
                }
            }
            if par.is_last_stage() {
                if out.len() != positions.len() * vocab {
                    return Err(format!("the last stage produced {} logits for {} rows", out.len(), positions.len()));
                }
                for (slot, &position) in positions.iter().enumerate() {
                    logits[position * vocab..(position + 1) * vocab].copy_from_slice(&out[slot * vocab..(slot + 1) * vocab]);
                }
            }
        }
        let output = par.output_rank();
        if par.is_leader() {
            if par.rank == output {
                if let Some(cap) = capture {
                    // capture holds the rows of this rank (the leader is on the last stage only when pp == 1, where
                    // its captured rows are the step's rows)
                    cap.clear();
                    cap.extend_from_slice(&captured);
                }
                return Ok(logits);
            }
            let mut received = vec![0.0f32; logit_rows.len() * vocab];
            comm(par.control.recv(&mut received, output))?;
            if let Some(cap) = capture.as_deref_mut() {
                let mut got = vec![0.0f32; capture_rows * self.cfg.hidden];
                comm(par.control.recv(&mut got, output))?;
                cap.clear();
                cap.extend_from_slice(&got);
            }
            return Ok(received);
        }
        if par.rank == output {
            comm(par.control.send(&logits, 0))?;
            if capture.is_some() {
                comm(par.control.send(&captured, 0))?;
            }
        }
        Ok(Vec::new())
    }

    /// Stage input of a micro-batch: the activations of the previous stage.
    pub(super) fn par_recv_activations(&self, rows: usize) -> Result<Vec<f32>, String> {
        let Some(par) = &self.par else { return Err("not a pipeline stage".into()) };
        let mut x = vec![0.0f32; rows * self.cfg.hidden];
        comm(par.pp.recv(&mut x, par.stage - 1))?;
        Ok(x)
    }

    /// Perform one group state operation on this rank's decoder: snapshot,
    /// restore, release and step checkpoints of one sequence's recurrent state.
    /// `RestoreCheckpoint` returns whether this rank had the copy; the caller
    /// (`worker_loop`) reports it to the leader.
    pub(crate) fn apply_state_op(&self, op: &crate::parallel::ctx::StateOp) -> Result<bool, String> {
        use crate::parallel::ctx::StateOp;
        match op {
            StateOp::Snapshot { first } => {
                let snap = self.snapshot_verify_state(*first)?;
                let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned".to_owned())?;
                ahead.held_snaps.insert(*first, snap);
                Ok(true)
            }
            StateOp::Restore { first } => {
                let snap = {
                    let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned".to_owned())?;
                    ahead.held_snaps.remove(first)
                };
                match snap {
                    Some(Some(snap)) => {
                        self.restore_verify_state(*first, &snap)?;
                        self.release_verify_state(snap);
                    }
                    // Held `None` is right only on a rank without recurrent layers
                    // (nothing was folded there). A rank with recurrent layers whose
                    // state is missing at this point has lost the sequence's state:
                    // putting back "nothing" after the verify pass folded rows would
                    // silently keep a wrong state — an error (the group aborts).
                    Some(None) if !self.has_recurrent_state() => {}
                    Some(None) => {
                        return Err(format!(
                            "sequence at block {first} has recurrent layers here but no state to roll back to (a missing copy is an error)"
                        ));
                    }
                    None => return Err(format!("no held snapshot for sequence at block {first}")),
                }
                Ok(true)
            }
            StateOp::Release { first } => {
                let snap = {
                    let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned".to_owned())?;
                    ahead.held_snaps.remove(first)
                };
                if let Some(Some(snap)) = snap {
                    self.release_verify_state(snap);
                }
                Ok(true)
            }
            StateOp::WantCheckpoints { first, points } => {
                self.want_step_checkpoints(*first, points.clone())?;
                Ok(true)
            }
            StateOp::RestoreCheckpoint { first, tokens } => self.restore_step_checkpoint(*first, *tokens),
            StateOp::ClearCheckpoints { first } => {
                self.clear_step_checkpoints(*first);
                Ok(true)
            }
            StateOp::SnapshotState { first } => {
                let snap = self.snapshot_state(*first)?;
                let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned".to_owned())?;
                ahead.held_state_snaps.insert(*first, snap);
                Ok(true)
            }
            StateOp::RestoreState { first } => {
                let snap = {
                    let mut ahead = self.ahead.lock().map_err(|_| "ahead lock poisoned".to_owned())?;
                    ahead.held_state_snaps.remove(first)
                };
                match snap {
                    Some(Some(snap)) => self.restore_state(*first, &snap)?,
                    Some(None) if !self.has_recurrent_state() => {}
                    Some(None) => {
                        return Err(format!(
                            "sequence at block {first} has recurrent layers here but no state to restore (a missing copy is an error)"
                        ));
                    }
                    None => return Err(format!("no held sequence snapshot for block {first}")),
                }
                Ok(true)
            }
            StateOp::ReleaseState { first } => {
                if let Ok(mut ahead) = self.ahead.lock() {
                    // dropping the snapshot frees its buffers (device bytes are plain Vec<u8>)
                    ahead.held_state_snaps.remove(first);
                }
                Ok(true)
            }
            StateOp::ExpertPlacement { placement } => {
                self.apply_expert_placement_group(placement)?;
                // routing reads the installed placement: store it here too, so the descriptor path can
                // never disagree with the slots the install just moved
                if let Ok(mut held) = self.expert_placement.lock() {
                    *held = Some(placement.clone());
                }
                Ok(true)
            }
            StateOp::PlanExpertPlacement => {
                self.plan_and_install_expert_placement()?;
                Ok(true)
            }
        }
    }

    /// Install one expert placement on this rank (between steps, `--expert-rebalance`): for every expert this
    /// rank lacks, the lowest current holder broadcasts the whole expert's bytes over the tensor group (the
    /// broadcast is the synchronisation: every rank hears every transfer in the same order), then this rank
    /// clears the experts it should no longer hold. Refuses, by name, layouts a whole expert cannot move in:
    /// hybrid cuts, latent experts, and an uploaded device expert pool (its tables hold the old placement).
    pub(crate) fn apply_expert_placement_group(&self, placement: &[Vec<u32>]) -> Result<(), String> {
        let Some(par) = &self.par else { return Err("an expert placement needs a parallel decoder".into()) };
        if !par.cfg.expert_rebalance || !par.cfg.expert_parallel || par.cfg.ep_dispatch != EpDispatch::AllToAll || par.ep_tp_size() != 1 || par.tp_size() < 2 {
            return Err("--expert-rebalance install: the group is not running whole experts with --ep-dispatch alltoall (refusing to move experts in a layout that cannot move them)".into());
        }
        if placement.len() != par.tp_size() {
            return Err(format!("expert placement lists {} ranks, this stage group has {}", placement.len(), par.tp_size()));
        }
        let mut experts = 0usize;
        for (rank, list) in placement.iter().enumerate() {
            if !list.windows(2).all(|w| w[0] < w[1]) {
                return Err(format!("expert placement of rank {rank} is not strictly increasing"));
            }
            for &e in list {
                experts = experts.max(e as usize + 1);
            }
        }
        if experts == 0 {
            return Err("expert placement lists no experts".into());
        }
        // every expert index below the maximum must be placed at least once
        {
            let mut seen = vec![false; experts];
            for list in placement {
                for &e in list {
                    seen[e as usize] = true;
                }
            }
            if seen.iter().any(|s| !s) {
                return Err("expert placement leaves an expert without a rank".into());
            }
        }
        let mine: Vec<usize> = placement[par.tp_rank].iter().map(|&e| e as usize).collect();
        // first pass over the layers (immutable): validate, gather the current holders, and fetch the experts
        // this rank lacks. Transfers are broadcasts over the tensor group in expert order, so every rank takes
        // part in every transfer of every layer in the same sequence.
        struct LayerMove {
            fetched: Vec<(usize, Expert)>,
            drop: Vec<usize>,
        }
        let mut moves: Vec<Option<LayerMove>> = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let Ffn::Moe(moe) = &layer.ffn else {
                moves.push(None);
                continue;
            };
            if moe.experts.len() != experts {
                return Err(format!("layer {layer_idx}: the placement covers {experts} experts but the layer has {}", moe.experts.len()));
            }
            if moe.latent.is_some() {
                return Err(format!("layer {layer_idx}: --expert-rebalance refuses latent MoE layers (their experts live in the latent width, which this layout does not move)"));
            }
            if self.backend_weights.as_ref().is_some_and(|w| layer_idx < w.layers.len() && w.layers[layer_idx].moe.is_some()) {
                return Err(format!("layer {layer_idx}: --expert-rebalance refuses to move experts under an uploaded device expert pool (the device tables hold the old placement); run the group on the host expert path"));
            }
            // The transfer bytes carry weights, bias and scales, not a Hadamard input rotation; moving a rotated
            // expert would silently install the unrotated weights. Refuse by name instead (the group aborts loudly).
            for (e, expert) in moe.experts.iter().enumerate() {
                let rotated = expert.gate.as_ref().is_some_and(|g| g.input_transform().is_some()) || expert.up.input_transform().is_some() || expert.down.input_transform().is_some();
                if rotated && !is_placeholder_expert(expert) {
                    return Err(format!("layer {layer_idx}: expert {e} carries a Hadamard input rotation, which the placement transfer does not move; --expert-rebalance refuses rotated experts"));
                }
            }
            let held: Vec<f32> = moe.experts.iter().map(|e| f32::from(!is_placeholder_expert(e))).collect();
            let mut all = vec![0.0f32; par.tp_size() * held.len()];
            comm(par.tp.all_gather(&held, &mut all))?;
            let holders: Vec<Option<usize>> = (0..experts).map(|e| (0..par.tp_size()).find(|&r| all[r * experts + e] != 0.0)).collect();
            if holders.iter().any(|h| h.is_none()) {
                return Err(format!("layer {layer_idx}: an expert has no current holder (placement bug)"));
            }
            // Transfers are group broadcasts: every rank must call them in the same order, so the transfer
            // set is the union over ranks — every expert some rank lacks but must hold after the move — in
            // expert order, each broadcast by its current holder. A rank that already holds the expert (or
            // does not need it) receives and discards.
            let need: Vec<bool> = (0..experts)
                .map(|e| {
                    let lacking_here = !placement[par.tp_rank].contains(&(e as u32)) || is_placeholder_expert(&moe.experts[e]);
                    let wanted_somewhere = placement.iter().any(|l| l.contains(&(e as u32)));
                    lacking_here && wanted_somewhere
                })
                .collect();
            let mut fetched: Vec<(usize, Expert)> = Vec::new();
            for e in 0..experts {
                // only experts that at least one rank must fetch move; every rank joins every such broadcast
                let someone_fetches = (0..par.tp_size()).any(|r| {
                    // a rank fetches e when its placement lists e and some other rank is the (only) holder it lacks:
                    // approximated conservatively by "placement lists e and e is not held by r" — the holder check
                    // below uses the gathered masks, which every rank has identically
                    placement[r].contains(&(e as u32)) && all[r * experts + e] == 0.0
                });
                if !someone_fetches {
                    continue;
                }
                let source = holders[e].expect("checked above");
                let mut bytes: Vec<u8> = if source == par.tp_rank { expert_to_bytes(&moe.experts[e]) } else { Vec::new() };
                comm(par.tp.broadcast_bytes(&mut bytes, source))?;
                if need[e] && placement[par.tp_rank].contains(&(e as u32)) && is_placeholder_expert(&moe.experts[e]) {
                    fetched.push((e, expert_from_bytes(&bytes)?));
                }
            }
            let drop: Vec<usize> = moe
                .experts
                .iter()
                .enumerate()
                .filter(|(e, expert)| !is_placeholder_expert(expert) && !mine.contains(e))
                .map(|(e, _)| e)
                .collect();
            moves.push(Some(LayerMove { fetched, drop }));
        }
        // second pass: install the fetched experts and clear the ones this rank no longer holds. The layer
        // list is borrowed through `&self` everywhere (the forward pass reads it), and a placement install
        // runs only between steps on this rank's own thread, when no forward pass of this decoder can be in
        // flight: the leader broadcasts it between steps and workers apply it in their between-step wait.
        // The mutation therefore goes through the raw field pointer, with that invariant stated here.
        // NOTE: `addr_of!(self.layers)` — the address of the Vec field itself. `Vec::as_ptr` would be
        // the address of the first *element*, and treating that as a `Vec<Layer>` writes into garbage
        // (that bug silently lost every install: the trace showed placeholders still present next install).
        let layers = std::ptr::addr_of!(self.layers) as *mut Vec<Layer>;
        // SAFETY: see above — between steps, this decoder's thread only; no other thread reads `layers` of this
        // decoder while a placement install runs (workers are in the between-step wait, the leader is here).
        let layers = unsafe { &mut *layers };
        for (layer_idx, layer) in layers.iter_mut().enumerate() {
            let Some(mv) = &moves[layer_idx] else { continue };
            let Ffn::Moe(moe) = &mut layer.ffn else { continue };
            for (e, expert) in mv.fetched.iter() {
                moe.experts[*e] = expert.clone_expert();
            }
            for &e in &mv.drop {
                moe.experts[e] = placeholder_expert();
            }
        }
        Ok(())
    }

    /// Snapshot a whole sequence state on every rank (shared-prefix reads): the
    /// leader returns its copy (for the caller's `is_none` check), workers hold theirs.
    pub(crate) fn snapshot_state_group(&self, first: i64) -> Result<Option<crate::rust_decoder::SequenceSnapshot>, String> {
        use crate::parallel::ctx::StateOp;
        let local = self.snapshot_state(first)?;
        if local.is_none() && self.has_recurrent_state() {
            return Err(format!("sequence at block {first} has no recurrent state to share (a missing copy is an error)"));
        }
        if self.is_parallel() {
            self.par_broadcast_state_op(&StateOp::SnapshotState { first })?;
        }
        Ok(local)
    }

    /// Restore a held whole-sequence snapshot on every rank: the leader restores
    /// from `snap` when it has one; workers restore theirs from the broadcast.
    pub(crate) fn restore_state_group(&self, first: i64, snap: Option<&crate::rust_decoder::SequenceSnapshot>) -> Result<(), String> {
        use crate::parallel::ctx::StateOp;
        if let Some(snap) = snap {
            self.restore_state(first, snap)?;
        } else if self.has_recurrent_state() {
            return Err(format!("sequence at block {first} has recurrent layers here but no snapshot to restore (a missing copy is an error)"));
        }
        if self.is_parallel() {
            self.par_broadcast_state_op(&StateOp::RestoreState { first })?;
        }
        Ok(())
    }

    /// Release a held whole-sequence snapshot on every rank (shared-prefix done).
    pub(crate) fn release_state_group(&self, first: i64) {
        use crate::parallel::ctx::StateOp;
        if self.is_parallel() {
            let _ = self.par_broadcast_state_op(&StateOp::ReleaseState { first });
        }
        if let Ok(mut ahead) = self.ahead.lock() {
            ahead.held_state_snaps.remove(&first);
        }
    }

    /// Broadcast one state operation to every rank (leader only; the operation runs
    /// between steps, so all ranks are receive-ready).
    pub(crate) fn par_broadcast_state_op(&self, op: &crate::parallel::ctx::StateOp) -> Result<(), String> {
        let par = self.par.clone().ok_or("state operation needs a parallel decoder")?;
        if !par.is_leader() {
            return Err("state operations are broadcast by the leader".into());
        }
        let mut bytes = op.encode();
        comm(par.control.broadcast_bytes(&mut bytes, 0))
    }

    /// The installed expert placement (`--expert-rebalance`), if one was installed on this rank (test access).
    #[cfg(test)]
    pub(crate) fn expert_placement(&self) -> Option<Vec<Vec<u32>>> {
        self.expert_placement.lock().map(|g| g.clone()).unwrap_or(None)
    }

    /// Fingerprint of every expert slot of this rank: FNV-1a over the expert's transfer bytes, 0 for a
    /// placeholder. Two ranks holding the same expert agree; a moved copy agrees with its source (test access).
    #[cfg(test)]
    pub(crate) fn expert_slot_fingerprints(&self) -> Vec<Vec<u64>> {
        self.layers
            .iter()
            .map(|layer| match &layer.ffn {
                Ffn::Moe(moe) => moe
                    .experts
                    .iter()
                    .map(|e| {
                        if is_placeholder_expert(e) {
                            0
                        } else {
                            expert_to_bytes(e).iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
                        }
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect()
    }

    /// Leader trigger between steps (`--expert-rebalance`): when this rank's counted window is ripe, broadcast
    /// `PlanExpertPlacement`; every rank (this one included) then plans and installs the same placement from
    /// the summed counts. The counts all-reduce inside the install is group-aligned because every rank runs
    /// it after the same broadcast — a leader-only collective here would deadlock against the workers'
    /// between-step wait. The leader's own check uses only its local counter, no collective.
    pub(crate) fn maybe_rebalance_experts(&self, par: &ParCtx) -> Result<(), String> {
        const MIN_WINDOW: u64 = 1024;
        if !par.is_leader() || self.expert_window_tokens.load(std::sync::atomic::Ordering::Relaxed) < MIN_WINDOW {
            return Ok(());
        }
        self.par_broadcast_state_op(&crate::parallel::ctx::StateOp::PlanExpertPlacement)?;
        self.plan_and_install_expert_placement()
    }

    /// Sum the counted windows over the tensor group, plan deterministically, and install the placement on
    /// this rank. Every rank runs this after the same broadcast, so the all-reduce and the plan agree.
    /// A summed window below the threshold, or a plan equal to the installed one, installs nothing.
    pub(crate) fn plan_and_install_expert_placement(&self) -> Result<(), String> {
        const MIN_WINDOW: u64 = 1024;
        let Some(par) = &self.par else { return Err("expert placement needs a parallel decoder".into()) };
        let Some(cfg) = self.cfg.moe.as_ref() else { return Ok(()) };
        let (tp, experts) = (par.tp_size(), cfg.experts);
        if experts == 0 || tp < 2 {
            return Ok(());
        }
        // sum this rank's window (all layers) and all-reduce it over the stage group: counts are metadata
        let local: Vec<f32> = {
            let window = self.expert_load_window.lock().map_err(|_| "expert load window lock poisoned".to_owned())?;
            let mut counts = vec![0.0f32; experts];
            for layer in 0..window.layers() {
                for (e, c) in window.layer_counts(layer).iter().enumerate().take(experts) {
                    counts[e] += *c as f32;
                }
            }
            counts
        };
        let mut summed = local.clone();
        comm(par.tp.all_reduce(&mut summed))?;
        if summed.iter().sum::<f32>() < MIN_WINDOW as f32 {
            return Ok(());
        }
        let counts: Vec<u64> = summed.iter().map(|v| v.round() as u64).collect();
        let slots = experts.div_ceil(tp);
        let plan = crate::parallel::eplb::plan_placement(&counts, tp, slots)?;
        let placement: Vec<Vec<u32>> = plan.ranks.iter().map(|list| list.iter().map(|&e| e as u32).collect()).collect();
        let current = self.expert_placement.lock().map_err(|_| "expert placement lock poisoned".to_owned())?.clone();
        if current.as_ref() == Some(&placement) {
            return Ok(());
        }
        if par.is_leader() {
            eprintln!(
                "[fllm-rs] expert rebalance: {} imbalance {:.2}x -> {:.2}x ({} routed tokens counted)",
                crate::parallel::eplb::describe(&counts, tp, slots).unwrap_or_default(),
                crate::parallel::eplb::imbalance(&crate::parallel::eplb::contiguous_placement(experts, tp).rank_loads(&counts)),
                crate::parallel::eplb::imbalance(&plan.rank_loads(&counts)),
                counts.iter().sum::<u64>()
            );
        }
        self.apply_expert_placement_group(&placement)?;
        *self.expert_placement.lock().map_err(|_| "expert placement lock poisoned".to_owned())? = Some(placement);
        if let Ok(window) = self.expert_load_window.lock() {
            window.decay();
        }
        self.expert_window_tokens.store(0, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Snapshot one sequence's recurrent state on every rank: the leader takes
    /// its copy (returned), the workers take and hold theirs from the broadcast.
    pub(crate) fn snapshot_verify_group(&self, first: i64) -> Result<Option<crate::rust_decoder::VerifySnapshot>, String> {
        use crate::parallel::ctx::StateOp;
        let local = self.snapshot_verify_state(first)?;
        if local.is_none() && self.has_recurrent_state() {
            // this rank's layers are recurrent but the sequence holds no state yet:
            // after the verify pass there would be nothing correct to roll back to
            return Err(format!("sequence at block {first} has no recurrent state to roll back to (a missing copy is an error)"));
        }
        if self.is_parallel() {
            self.par_broadcast_state_op(&StateOp::Snapshot { first })?;
        }
        Ok(local)
    }

    /// Restore a verify snapshot on every rank: the leader restores its copy
    /// from `snap` when it has one (a stage without recurrent layers has none —
    /// the workers still restore theirs from the broadcast).
    pub(crate) fn restore_verify_group(&self, first: i64, snap: Option<&crate::rust_decoder::VerifySnapshot>) -> Result<(), String> {
        use crate::parallel::ctx::StateOp;
        if let Some(snap) = snap {
            self.restore_verify_state(first, snap)?;
        } else if self.has_recurrent_state() {
            return Err(format!("sequence at block {first} has recurrent layers here but no snapshot to restore (a missing copy is an error)"));
        }
        if self.is_parallel() {
            self.par_broadcast_state_op(&StateOp::Restore { first })?;
        }
        Ok(())
    }

    /// Release a verify snapshot on every rank.
    pub(crate) fn release_verify_group(&self, first: i64, snap: Option<crate::rust_decoder::VerifySnapshot>) {
        use crate::parallel::ctx::StateOp;
        if let Some(snap) = snap {
            self.release_verify_state(snap);
        }
        if self.is_parallel() {
            let _ = self.par_broadcast_state_op(&StateOp::Release { first });
        }
    }

    /// Release a sequence's held snapshot on every rank without a snapshot value
    /// (cancel, finish, preemption: no rollback will ever name it again).
    pub(crate) fn release_sequence_state_group(&self, first: i64) {
        use crate::parallel::ctx::StateOp;
        if self.is_parallel() {
            let _ = self.par_broadcast_state_op(&StateOp::Release { first });
        }
        if let Ok(mut ahead) = self.ahead.lock() {
            if let Some(Some(snap)) = ahead.held_snaps.remove(&first) {
                self.release_verify_state(snap);
            }
        }
    }

    /// Step checkpoints on every rank: want / restore-at / clear fan out the
    /// same way. A restore every rank must answer: any `false` (a rank without the
    /// copy) aborts the group and errors here — a partial rollback is a wrong state.
    pub(crate) fn restore_checkpoint_group(&self, first: i64, tokens: usize) -> Result<bool, String> {
        use crate::parallel::ctx::StateOp;
        let local = self.restore_step_checkpoint(first, tokens)?;
        if !self.is_parallel() {
            return Ok(local);
        }
        let par = self.par.clone().expect("parallel decoder");
        self.par_broadcast_state_op(&StateOp::RestoreCheckpoint { first, tokens })?;
        let world = par.control.size();
        let mut every = local;
        for r in 1..world {
            let mut reply = [0.0f32; 1];
            comm(par.control.recv(&mut reply, r))?;
            every = every && reply[0] != 0.0;
        }
        if !every {
            par.control.abort();
            return Err(format!("a rank has no step checkpoint copy at {tokens} tokens for the sequence at block {first}: the group cannot roll back"));
        }
        Ok(true)
    }

    /// Whether the RWKV-7 layer-0 values travel with the hand-off in this group
    /// (decided from the exchanged capabilities — for every other model the
    /// hand-off stays exactly the activations, no extra message per pass).
    pub(crate) fn wants_rwkv7_handoff(&self) -> bool {
        self.par.as_ref().and_then(|par| par.caps()).is_some_and(|caps| caps.any_rwkv7)
    }

    /// Send the RWKV-7 values of layer 0 with the hand-off: a one-float header with
    /// the count, then the values. Only called when `wants_rwkv7_handoff`.
    pub(super) fn par_send_v_first(&self, v_first: &[f32]) -> Result<(), String> {
        let Some(par) = &self.par else { return Err("not a pipeline stage".into()) };
        let header = [v_first.len() as f32];
        comm(par.pp.send(&header, par.stage + 1))?;
        if !v_first.is_empty() {
            comm(par.pp.send(v_first, par.stage + 1))?;
        }
        Ok(())
    }

    /// Receive the RWKV-7 values of layer 0 sent with this stage's hand-off.
    pub(super) fn par_take_v_first(&self) -> Result<Vec<f32>, String> {
        let Some(par) = &self.par else { return Err("not a pipeline stage".into()) };
        let mut header = [0.0f32; 1];
        comm(par.pp.recv(&mut header, par.stage - 1))?;
        let count = header[0] as usize;
        let mut buf = vec![0.0f32; count];
        if count > 0 {
            comm(par.pp.recv(&mut buf, par.stage - 1))?;
        }
        Ok(buf)
    }

    pub(super) fn par_send_activations(&self, x: &[f32]) -> Result<(), String> {
        let Some(par) = &self.par else { return Err("not a pipeline stage".into()) };
        comm(par.pp.send(x, par.stage + 1))
    }
}

#[cfg(test)]
mod codec_tests {
    use super::*;

    fn same_linear(a: &Linear, b: &Linear) -> bool {
        a.rows == b.rows && a.cols == b.cols && a.scale == b.scale && a.input_scale == b.input_scale && a.bias == b.bias && a.weight.data == b.weight.data && a.packed_storage().map(|(k, s)| (k, s.to_vec())) == b.packed_storage().map(|(k, s)| (k, s.to_vec()))
    }

    #[test]
    fn an_expert_survives_the_transfer_bytes() {
        // plain F32 with bias, plus a packed Q8_0 projection (the fixture's expert formats)
        let plain = Linear::from_parts(Tensor { shape: vec![4, 3], data: (0..12).map(|i| i as f32 * 0.25 - 1.0).collect() }, 3, 4, Some(vec![0.1, -0.2, 0.3])).unwrap();
        let (decoded_plain, used) = linear_from_bytes(&linear_to_bytes(&plain)).unwrap();
        assert_eq!(used, linear_to_bytes(&plain).len());
        assert!(same_linear(&plain, &decoded_plain), "plain round trip differs");
        let bytes = crate::cpu_selftest::random_weights(6, 32, 128, &mut crate::cpu_selftest::Lcg(7));
        let packed = Linear::from_packed(6, TensorBytes::from_vec(bytes), 32, 128, Some(vec![0.5; 32]), 1.5, 0.25).unwrap();
        let decoded = expert_from_bytes(&expert_to_bytes(&Expert { gate: Some(Linear::from_parts(Tensor { shape: vec![4, 3], data: vec![0.0; 12] }, 3, 4, None).unwrap()), up: packed, down: Linear::from_parts(Tensor { shape: vec![4, 3], data: vec![0.0; 12] }, 3, 4, None).unwrap() })).unwrap();
        assert!(decoded.gate.is_some());
        assert_eq!(decoded.up.rows, 32);
        assert_eq!(decoded.up.scale, 1.5);
    }

    /// Every expert of a real fixture layer survives the transfer bytes with identical outputs (this is the
    /// exact path a placement install moves weights through).
    #[test]
    fn fixture_experts_survive_the_transfer_bytes() {
        let recipe = crate::parallel::fixture::TinySpec::named("moe-shared-f32").unwrap();
        let path = crate::parallel::fixture::scratch_path("codec-fixture-experts");
        recipe.write(&path).unwrap();
        let model = crate::GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let decoder = crate::rust_decoder::RustDecoder::load(&model, "cpu").unwrap();
        let hidden = decoder.cfg.hidden;
        let layer = decoder.layers.iter().find(|l| matches!(l.ffn, Ffn::Moe(_))).expect("a MoE layer");
        let Ffn::Moe(moe) = &layer.ffn else { unreachable!() };
        let x: Vec<f32> = (0..hidden * 2).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.05).collect();
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        for (e, expert) in moe.experts.iter().enumerate() {
            if is_placeholder_expert(expert) {
                continue;
            }
            let moved = expert_from_bytes(&expert_to_bytes(expert)).unwrap();
            let before = decoder.expert_forward_clamped(expert, &x, &mut workspace, None).unwrap();
            let after = decoder.expert_forward_clamped(&moved, &x, &mut workspace, None).unwrap();
            let worst = before.iter().zip(&after).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(worst, 0.0, "expert {e} changed through the transfer bytes (worst {worst})");
        }
    }
}
