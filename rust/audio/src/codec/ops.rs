//! Adam-optimized causal 1-D convolution primitives for the Qwen3-TTS 12 Hz
//! codec, laid out as `[channels][time]` row-major (PyTorch Conv1d order).
//!
//! Two PyTorch quirks are reproduced exactly:
//! - `CausalConvNet` left-pads by `kernel_eff - stride` and right-pads by the
//!   amount that makes the output length `ceil((L - K_eff + pad)/stride)`,
//!   then trims nothing. For stride 1 this is plain causal convolution.
//! - `CausalTransConvNet` is a transposed convolution whose output is trimmed
//!   on the right by `kernel - stride` samples (the `right_pad` cut in the
//!   reference), giving a strictly causal upsampler.
//!
//! All ops are parallel over output channels (rayon) when the thread count
//! allows; small tensors run single-threaded to avoid pool overhead.

use crate::codec::gemm::{kernel_4x16, kernel_6x16, kernel_rx16, PackedConv, PackedLinear};
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

/// One persistent rayon pool per thread count, shared by every codec call
/// in the process. Spawning scoped threads per call dominated streaming
/// (one 80 ms frame); the pool is built once and reused thereafter.
pub fn pool_for(threads: usize) -> Arc<rayon::ThreadPool> {
    static POOLS: OnceLock<Mutex<std::collections::HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let mut g = pools.lock().unwrap();
    g.entry(threads)
        .or_insert_with(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads.max(1))
                    .build()
                    .expect("codec thread pool"),
            )
        })
        .clone()
}

/// A [C][T] tensor.
pub type Ct = Vec<f32>;

pub fn zeros(c: usize, t: usize) -> Ct {
    vec![0.0; c * t]
}

/// Causal conv1d matching `CausalConvNet`: weight `[Cout][Cin/groups][K]`,
/// dilation `d`, stride `s`. Left pad = K_eff - s, right pad extends to the
/// PyTorch `_get_extra_padding_for_conv1d` length. `history` (state kept by
/// the streaming form) replaces the left zero pad: it must hold the last
/// `K_eff - s` input frames per channel, or be empty for a cold start.
pub fn causal_conv(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    dilation: usize,
    stride: usize,
    groups: usize,
    history: Option<&Ct>,
    threads: usize,
) -> (Ct, usize) {
    let k_eff = (kernel - 1) * dilation + 1;
    let left_pad = k_eff.saturating_sub(stride);
    // PyTorch extra right padding (float math, mirrored exactly):
    let n_frames = (t_in as f64 - k_eff as f64 + left_pad as f64) / stride as f64 + 1.0;
    let ideal = (n_frames.ceil() - 1.0) * stride as f64 + (k_eff - left_pad) as f64;
    // PyTorch: extra_padding = ideal - length; padded length = length + left + extra.
    let extra_right = (ideal.round() as i64 - t_in as i64).max(0) as usize;
    let total_len = t_in + left_pad + extra_right;
    let t_out = if t_in == 0 {
        0
    } else {
        (total_len - k_eff) / stride + 1
    };
    let cin_g = c_in / groups;
    let cout_g = c_out / groups;
    if t_out == 0 {
        return (Vec::new(), 0);
    }
    // Fast path (stride 1, the decoder tower): weights transposed once to
    // [Cin][K][Cout] so the inner loop over output channels is contiguous for
    // both weights and the [T][Cout] accumulator. Same arithmetic, different
    // summation order (rounding differences ~1e-7 vs the reference).
    if stride == 1 && groups == 1 {
        let mut wt = vec![0.0f32; c_in * kernel * c_out];
        for oc in 0..c_out {
            for ic in 0..c_in {
                for k in 0..kernel {
                    wt[(ic * kernel + k) * c_out + oc] = w[(oc * c_in + ic) * kernel + k];
                }
            }
        }
        let hist_len = if left_pad > 0 { history.map(|h| h.len() / c_in.max(1)).unwrap_or(0) } else { 0 };
        let mut out = vec![0.0f32; c_out * t_out];
        let mut acc = vec![0.0f32; t_out * c_out];
        if let Some(b) = bias {
            for t in 0..t_out {
                acc[t * c_out..(t + 1) * c_out].copy_from_slice(b);
            }
        }
        let run_rows = |acc: &mut [f32], t0: usize, t1: usize, wt: &[f32], x: &Ct, history: Option<&Ct>| {
            for ic in 0..c_in {
                let xrow = &x[ic * t_in..(ic + 1) * t_in];
                let hrow: &[f32] = match history {
                    Some(h) if hist_len > 0 && h.len() >= c_in * hist_len => &h[ic * hist_len..(ic + 1) * hist_len],
                    _ => &[],
                };
                let wbase = ic * kernel * c_out;
                for k in 0..kernel {
                    let shift = (k * dilation) as i64 - left_pad as i64;
                    let wrow = &wt[wbase + k * c_out..wbase + (k + 1) * c_out];
                    for t in t0..t1 {
                        let sidx = t as i64 + shift;
                        let v = if sidx < 0 {
                            let hi = (sidx + left_pad as i64) as usize;
                            if hi < hrow.len() { hrow[hi] } else { 0.0 }
                        } else if (sidx as usize) < t_in {
                            xrow[sidx as usize]
                        } else {
                            0.0
                        };
                        if v == 0.0 {
                            continue;
                        }
                        let orow = &mut acc[(t - t0) * c_out..(t - t0 + 1) * c_out];
                        for (o, &wv) in orow.iter_mut().zip(wrow.iter()) {
                            *o += v * wv;
                        }
                    }
                }
            }
        };
        if threads > 1 && t_out >= 4096 {
            let nblocks = threads.min(16);
            let chunk = t_out.div_ceil(nblocks).max(1);
            acc.par_chunks_mut(chunk * c_out).enumerate().for_each(|(bi, slice)| {
                let t0 = bi * chunk;
                let t1 = (t0 + chunk).min(t_out);
                run_rows(slice, t0, t1, &wt, x, history);
            });
        } else {
            run_rows(&mut acc, 0, t_out, &wt, x, history);
        }
        // transpose [T][Cout] -> [Cout][T]
        for oc in 0..c_out {
            for t in 0..t_out {
                out[oc * t_out + t] = acc[t * c_out + oc];
            }
        }
        return (out, t_out);
    }
    let at = |c: usize, t: isize, x: &Ct, history: Option<&Ct>| -> f32 {
        if t < 0 {
            match history {
                Some(h) => {
                    let idx = t + left_pad as isize;
                    if idx >= 0 && (idx as usize) < left_pad && c * left_pad + (idx as usize) < h.len() {
                        h[c * left_pad + idx as usize]
                    } else {
                        0.0
                    }
                }
                None => 0.0,
            }
        } else if (t as usize) < t_in {
            x[c * t_in + t as usize]
        } else {
            0.0
        }
    };
    let mut out = zeros(c_out, t_out);
    let row = |oc: usize| -> Vec<f32> {
        let g = oc / cout_g.max(1);
        let mut r = vec![bias.map(|b| b[oc]).unwrap_or(0.0); t_out];
        for ic in 0..cin_g {
            let c = g * cin_g + ic;
            let w_base = (oc * cin_g + ic) * kernel;
            for t in 0..t_out {
                let start = t * stride;
                let mut acc = 0.0f32;
                for k in 0..kernel {
                    let src = start as isize + (k * dilation) as isize - left_pad as isize;
                    acc += at(c, src, x, history) * w[w_base + k];
                }
                r[t] += acc;
            }
        }
        r
    };
    if threads > 1 && c_out >= 64 {
        let rows: Vec<Vec<f32>> = (0..c_out).into_par_iter().map(row).collect();
        for (oc, r) in rows.into_iter().enumerate() {
            out[oc * t_out..(oc + 1) * t_out].copy_from_slice(&r);
        }
    } else {
        for oc in 0..c_out {
            let r = row(oc);
            out[oc * t_out..(oc + 1) * t_out].copy_from_slice(&r);
        }
    }
    (out, t_out)
}

/// Causal conv where the right pad (extra_padding) replicates the last input
/// frame instead of zeros (MimiConv1d with pad_mode="replicate" on the right;
/// used by the encoder downsample layer). Implemented by extending the input
/// with replicated frames and truncating to the standard output length.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv_replicate_right(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    dilation: usize,
    stride: usize,
    groups: usize,
    history: Option<&Ct>,
    threads: usize,
) -> (Ct, usize) {
    if t_in == 0 {
        return (Vec::new(), 0);
    }
    let k_eff = (kernel - 1) * dilation + 1;
    let left_pad = k_eff.saturating_sub(stride);
    let n_frames = (t_in as f64 - k_eff as f64 + left_pad as f64) / stride as f64 + 1.0;
    let ideal = (n_frames.ceil() - 1.0) * stride as f64 + (k_eff - left_pad) as f64;
    let extra_right = (ideal.round() as i64 - t_in as i64).max(0) as usize;
    let want_out = (t_in + left_pad + extra_right - k_eff) / stride + 1;
    let mut ext = Vec::with_capacity(c_in * (t_in + extra_right));
    for c in 0..c_in {
        ext.extend_from_slice(&x[c * t_in..(c + 1) * t_in]);
        let last = x[c * t_in + t_in - 1];
        ext.resize(ext.len() + extra_right, last);
    }
    // NOTE: extending changes causal_conv's own extra_right computation; its
    // output length for the extended input is want_out + something when
    // extra_right crosses a stride boundary. Compute directly: run conv on
    // extended input and truncate each channel row to want_out.
    let (full, _t_full) = causal_conv(&ext, c_in, t_in + extra_right, w, bias, c_out, kernel, dilation, stride, groups, history, threads);
    let t_full = if t_in + extra_right == 0 { 0 } else { _t_full };
    let mut out = Vec::with_capacity(c_out * want_out);
    for oc in 0..c_out {
        out.extend_from_slice(&full[oc * t_full..oc * t_full + want_out.min(t_full)]);
        out.resize((oc + 1) * want_out, 0.0);
    }
    (out, want_out)
}

/// Transposed causal conv (`CausalTransConvNet`): weight `[Cin][Cout/g][K]`
/// (PyTorch ConvTranspose1d layout), stride `s`, output trimmed on the right
/// by `K - s`. Streaming state: `history` carries, per output channel, the
/// pending `K - s` tail samples produced by previous chunks (see decoder).
pub fn causal_trans_conv(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    threads: usize,
) -> (Ct, usize) {
    let t_full = if t_in == 0 { 0 } else { (t_in - 1) * stride + kernel };
    let right_pad = kernel - stride;
    let t_out = t_full.saturating_sub(right_pad);
    let cin_g = c_in / groups;
    let cout_g = c_out / groups;
    // PyTorch ConvTranspose1d groups: input channel ic in group g pairs with
    // weight slice [ic][og] for og in 0..cout_g, writing output channel
    // g*cout_g + og.
    let row_for_input = |ic: usize| -> (usize, usize) {
        let g = ic / cin_g.max(1);
        (g, ic % cin_g.max(1))
    };
    let mut out = zeros(c_out, t_out);
    if let Some(b) = bias {
        for oc in 0..c_out {
            for t in 0..t_out {
                out[oc * t_out + t] = b[oc];
            }
        }
    }
    let add_input_channel = |ic: usize, out: &mut Ct| {
        let (g, _) = row_for_input(ic);
        for og in 0..cout_g {
            let oc = g * cout_g + og;
            let w_base = (ic * cout_g + og) * kernel;
            for t in 0..t_in {
                let v = x[ic * t_in + t];
                if v == 0.0 {
                    continue;
                }
                let base = t * stride;
                for k in 0..kernel {
                    let dst = base + k;
                    if dst < t_out {
                        out[oc * t_out + dst] += v * w[w_base + k];
                    }
                }
            }
        }
    };
    if threads > 1 && c_in >= 64 && t_out > 0 {
        // Accumulate per output channel in parallel-safe slices: each task
        // owns whole output channels.
        let mut chunks: Vec<&mut [f32]> = out.chunks_mut(t_out).collect();
        let bias_ref = bias;
        chunks.par_iter_mut().enumerate().for_each(|(idx, chunk)| {
            // This channel's contributing input channels:
            let g = idx / cout_g.max(1);
            let og = idx % cout_g.max(1);
            let mut r = vec![bias_ref.map(|b| b[idx]).unwrap_or(0.0); t_out];
            for ic_local in 0..cin_g {
                let ic = g * cin_g + ic_local;
                let w_base = (ic * cout_g + og) * kernel;
                for t in 0..t_in {
                    let v = x[ic * t_in + t];
                    let base = t * stride;
                    for k in 0..kernel {
                        let dst = base + k;
                        if dst < t_out {
                            r[dst] += v * w[w_base + k];
                        }
                    }
                }
            }
            chunk.copy_from_slice(&r);
        });
        drop(chunks);
    } else {
        for ic in 0..c_in {
            add_input_channel(ic, &mut out);
        }
    }
    (out, t_out)
}


/// Packed-weight causal conv (groups == 1): `x` is [Cin][T], weights packed
/// once by the caller. The [T][Cout] accumulator lives in a caller-owned
/// scratch vector (reused across layers/chunks), activations are gathered
/// into [4][Cin] panels per tap. History replaces the left zero pad.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv_packed(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    dilation: usize,
    stride: usize,
    history: Option<&Ct>,
    threads: usize,
    ws: &mut Vec<f32>,
) -> (Ct, usize) {
    let kernel = pw.kernel;
    let c_out = pw.cout;
    debug_assert_eq!(pw.cin, c_in);
    let k_eff = (kernel - 1) * dilation + 1;
    let left_pad = k_eff.saturating_sub(stride);
    let n_frames = (t_in as f64 - k_eff as f64 + left_pad as f64) / stride as f64 + 1.0;
    let ideal = (n_frames.ceil() - 1.0) * stride as f64 + (k_eff - left_pad) as f64;
    let extra_right = (ideal.round() as i64 - t_in as i64).max(0) as usize;
    let total_len = t_in + left_pad + extra_right;
    let t_out = if t_in == 0 { 0 } else { (total_len - k_eff) / stride + 1 };
    if t_out == 0 {
        return (Vec::new(), 0);
    }
    let hist_len = if left_pad > 0 { history.map(|h| h.len() / c_in.max(1)).unwrap_or(0) } else { 0 };
    ws.clear();
    ws.resize(t_out * c_out, 0.0);
    if let Some(b) = bias {
        for t in 0..t_out {
            ws[t * c_out..(t + 1) * c_out].copy_from_slice(b);
        }
    }
    let at = |c: usize, sidx: i64| -> f32 {
        if sidx < 0 {
            match history {
                Some(h) if hist_len > 0 => {
                    let hi = (sidx + left_pad as i64) as usize;
                    if hi < hist_len && c * hist_len + hi < h.len() { h[c * hist_len + hi] } else { 0.0 }
                }
                _ => 0.0,
            }
        } else if (sidx as usize) < t_in {
            x[c * t_in + sidx as usize]
        } else {
            0.0
        }
    };
    let blocks = c_out.div_ceil(16);
    let mut panel = vec![0.0f32; 4 * c_in];
    let run_block = |acc: &mut [f32], t0: usize, t1: usize, panel: &mut [f32]| {
        for k in 0..kernel {
            let shift = (k * dilation) as i64 - left_pad as i64;
            // gather A panels for rows t0..t1 (groups of 4)
            let mut t = t0;
            while t < t1 {
                let rows = (t1 - t).min(4);
                for r in 0..rows {
                    let src_t = (t + r) as i64 * stride as i64 + shift;
                    for c in 0..c_in {
                        panel[r * c_in + c] = at(c, src_t);
                    }
                }
                for b in 0..blocks {
                    let oc0 = b * 16;
                    let lanes = (c_out - oc0).min(16);
                    let wtap = pw.tap_block(k, b);
                    if lanes == 16 {
                        let off = (t - t0) * c_out + oc0;
                        if rows == 4 {
                            kernel_4x16(&mut acc[off..], c_out, &panel[..4 * c_in], wtap, c_in);
                        } else {
                            kernel_rx16(&mut acc[off..], c_out, rows, &panel[..rows * c_in], wtap, c_in);
                        }
                    } else {
                        for i in 0..c_in {
                            for r in 0..rows {
                                let a = panel[r * c_in + i];
                                if a == 0.0 { continue; }
                                let base = ((t + r - t0) * c_out) + oc0;
                                for lane in 0..lanes {
                                    acc[base + lane] += a * wtap[i * 16 + lane];
                                }
                            }
                        }
                    }
                }
                t += rows;
            }
        }
    };
    if threads > 1 && t_out >= 4096 {
        let nblocks = threads.min(16);
        let chunk = t_out.div_ceil(nblocks).max(1);
        ws.par_chunks_mut(chunk * c_out).enumerate().for_each(|(bi, slice)| {
            let t0 = bi * chunk;
            let t1 = (t0 + chunk).min(t_out);
            let mut panel = vec![0.0f32; 4 * c_in];
            run_block(slice, t0, t1, &mut panel);
        });
    } else {
        run_block(ws, 0, t_out, &mut panel);
    }
    // transpose [T][Cout] -> [Cout][T]
    let mut out = vec![0.0f32; c_out * t_out];
    for oc in 0..c_out {
        for t in 0..t_out {
            out[oc * t_out + t] = ws[t * c_out + oc];
        }
    }
    (out, t_out)
}

/// Packed-weight transposed causal conv (groups == 1): weight layout is the
/// PyTorch ConvTranspose1d `[Cin][Cout][K]`; packed panels per tap [K][block][Cin][16].
/// `pw` must be built with PackedConv::pack_transposed (cin/cout swapped roles).
/// Output trimmed on the right by `K - stride` (CausalTransConvNet).
#[allow(clippy::too_many_arguments)]
pub fn causal_trans_conv_packed(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    stride: usize,
    threads: usize,
    ws: &mut Vec<f32>,
) -> (Ct, usize) {
    causal_trans_conv_packed_inner(x, c_in, t_in, pw, bias, stride, threads, ws, false)
}

/// Same but without the right trim (streaming tails in the decoder tower).
#[allow(clippy::too_many_arguments)]
pub fn causal_trans_conv_full_packed(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    stride: usize,
    threads: usize,
    ws: &mut Vec<f32>,
) -> (Ct, usize) {
    causal_trans_conv_packed_inner(x, c_in, t_in, pw, bias, stride, threads, ws, true)
}

#[allow(clippy::too_many_arguments)]
fn causal_trans_conv_packed_inner(
    x: &Ct,
    c_in: usize,
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    stride: usize,
    threads: usize,
    ws: &mut Vec<f32>,
    full: bool,
) -> (Ct, usize) {
    let kernel = pw.kernel;
    let c_out = pw.cout;
    debug_assert_eq!(pw.cin, c_in);
    let t_full = if t_in == 0 { 0 } else { (t_in - 1) * stride + kernel };
    let t_out = if full { t_full } else { t_full.saturating_sub(kernel - stride) };
    if t_out == 0 {
        return (Vec::new(), 0);
    }
    ws.clear();
    ws.resize(t_out * c_out, 0.0);
    if let Some(b) = bias {
        for t in 0..t_out {
            ws[t * c_out..(t + 1) * c_out].copy_from_slice(b);
        }
    }
    let blocks = c_out.div_ceil(16);
    // For each tap k: out[s*t + k] += x[t] @ Wk. Gather x panels [4][Cin].
    let mut panel = vec![0.0f32; 4 * c_in];
    // Parallelism over input-time chunks would race on shared output rows for
    // kernel > stride taps; parallelize over output-channel blocks instead.
    let work = |acc: &mut [f32], b: usize, oc0: usize, lanes: usize, panel: &mut [f32]| {
        for k in 0..kernel {
            let wtap = pw.tap_block(k, b);
            let mut t = 0usize;
            while t < t_in {
                let rows = (t_in - t).min(4);
                for r in 0..rows {
                    for c in 0..c_in {
                        panel[r * c_in + c] = x[c * t_in + t + r];
                    }
                }
                if lanes == 16 {
                    // Output rows are s*(t+r)+k: stride s apart. Kernel handles
                    // row-stride via ld = s*c_out on a window starting at the
                    // first row when s rows fit; do it one tap-row at a time
                    // through rx16 with ld = stride*c_out (rows may exceed t_out
                    // on the last tap: filter by rows that land inside).
                    let first = t * stride + k;
                    if first < t_out {
                        let off = first * c_out + oc0;
                        let rem_rows = (t_out - first).div_ceil(stride);
                        let use_rows = rows.min(rem_rows);
                        if use_rows == 4 {
                            kernel_4x16(&mut acc[off..], stride * c_out, &panel[..4 * c_in], wtap, c_in);
                        } else {
                            kernel_rx16(&mut acc[off..], stride * c_out, use_rows, &panel[..use_rows * c_in], wtap, c_in);
                        }
                    }
                } else {
                    for r in 0..rows {
                        let dst = (t + r) * stride + k;
                        if dst >= t_out { continue; }
                        for i in 0..c_in {
                            let a = panel[r * c_in + i];
                            if a == 0.0 { continue; }
                            let base = dst * c_out + oc0;
                            for lane in 0..lanes {
                                acc[base + lane] += a * wtap[i * 16 + lane];
                            }
                        }
                    }
                }
                t += rows;
            }
        }
    };
    // Parallelism note: output rows for one tap are stride-apart, so time
    // chunking would race. Channels are the parallel axis but [T][C] rows
    // interleave them; keep serial (transposed convs are <15% of decoder
    // FLOPs) — threads still help the dominant causal convs.
    let _threads_unused = threads;
    for b in 0..blocks {
        let oc0 = b * 16;
        let lanes = (c_out - oc0).min(16);
        work(ws, b, oc0, lanes, &mut panel);
    }
    let mut out = vec![0.0f32; c_out * t_out];
    for oc in 0..c_out {
        for t in 0..t_out {
            out[oc * t_out + t] = ws[t * c_out + oc];
        }
    }
    (out, t_out)
}

/// Packed linear: x [rows][inp] -> y [rows][out].
pub fn matmul_packed(x: &[f32], rows: usize, w: &PackedLinear, bias: Option<&[f32]>, threads: usize) -> Vec<f32> {
    let out = w.out;
    let mut y = vec![0.0f32; rows * out];
    if threads > 1 && rows >= 32 {
        let chunk = (rows.div_ceil(threads.min(16))).max(4);
        pool_for(threads).install(|| {
            y.par_chunks_mut(chunk * out).enumerate().for_each(|(bi, slice)| {
                let t0 = bi * chunk;
                let r = (rows - t0).min(chunk);
                crate::codec::gemm::linear_packed(&x[t0 * w.inp..], r, w, bias, slice);
            });
        });
    } else {
        crate::codec::gemm::linear_packed(x, rows, w, bias, &mut y);
    }
    y
}


/// Vectorized sin(x) in f32: range reduction x = k*(pi/2) + r with
/// |r| <= pi/4, degree-7 odd polynomial, quadrant sign/swap fixup.
/// Max error ~1e-6; SnakeBeta only needs sin^2.
pub fn sin_vec(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::codec::gemm::has_avx2_fma() {
        unsafe { sin_avx2(x) };
        return;
    }
    for v in x.iter_mut() {
        *v = sin_scalar(*v);
    }
}

pub fn sin_scalar(x: f32) -> f32 {
    let (r, quadrant) = reduce_pi2(x);
    let s = poly_sin(r);
    let c = poly_cos(r);
    match quadrant & 3 {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    }
}

fn reduce_pi2(x: f32) -> (f32, i32) {
    // k*(pi/2) in two parts (Cody-Waite) for accuracy at large |x|.
    const PIO2_HI: f32 = 1.570_796_4; // pi/2 high bits (f32)
    const PIO2_LO: f32 = -4.897e-9; // pi/2 remainder approx (f32 precision)
    let k = (x * std::f32::consts::FRAC_2_PI).round();
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    (r, k as i32)
}

fn poly_sin(r: f32) -> f32 {
    let r2 = r * r;
    r * (1.0 + r2 * (-0.16666667 + r2 * (0.008333333 + r2 * (-0.0001984127 + r2 * 0.0000027557319))))
}

fn poly_cos(r: f32) -> f32 {
    let r2 = r * r;
    1.0 + r2 * (-0.5 + r2 * (0.041666667 + r2 * (-0.0013888889 + r2 * 0.000024801587)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut i = 0;
    let inv_2pi2 = _mm256_set1_ps(std::f32::consts::FRAC_2_PI);
    let pio2_hi = _mm256_set1_ps(1.570_796_4);
    let pio2_lo = _mm256_set1_ps(-4.897e-9);
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let k = _mm256_round_ps(_mm256_mul_ps(v, inv_2pi2), _MM_FROUND_TO_NEAREST_INT);
        let r = _mm256_sub_ps(_mm256_fnmadd_ps(k, pio2_hi, v), _mm256_mul_ps(k, pio2_lo));
        let r2 = _mm256_mul_ps(r, r);
        let sin_r = poly_sin_avx2(r, r2);
        let cos_r = poly_cos_avx2(r2);
        // quadrant = k mod 4: 0:+sin, 1:+cos, 2:-sin, 3:-cos
        let ki = _mm256_cvtps_epi32(k);
        let is_odd = _mm256_cmpeq_epi32(_mm256_and_si256(ki, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));
        let bit1 = _mm256_and_si256(ki, _mm256_set1_epi32(2));
        let neg_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(bit1, _mm256_setzero_si256()));
        let neg_mask = _mm256_xor_ps(neg_mask, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
        let mut res = _mm256_blendv_ps(sin_r, cos_r, _mm256_castsi256_ps(is_odd));
        res = _mm256_blendv_ps(res, _mm256_mul_ps(res, _mm256_set1_ps(-1.0)), neg_mask);
        _mm256_storeu_ps(x.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        x[i] = sin_scalar(x[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn poly_sin_avx2(r: std::arch::x86_64::__m256, r2: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // r * (1 + r2*(-1/6 + r2*(1/120 + r2*(-1/5040 + r2*(1/362880)))))
    let p = _mm256_fmadd_ps(_mm256_set1_ps(2.7557319e-6), r2, _mm256_set1_ps(-0.0001984127));
    let p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(0.008333333));
    let p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-0.16666667));
    let p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.0));
    _mm256_mul_ps(r, p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn poly_cos_avx2(r2: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let p = _mm256_fmadd_ps(_mm256_set1_ps(2.4801587e-5), r2, _mm256_set1_ps(-0.0013888889));
    let p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(0.041666667));
    let p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-0.5));
    _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.0))
}

/// In-place GELU (exact erf form) over a slice; scalar fallback uses the
/// same Abramowitz-Stegun 7.1.26 approximation as `gelu`.
pub fn gelu_slice(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu(*v);
    }
}

/// Applies SnakeBeta per channel: x + sin^2(x * exp(alpha)) / exp(beta), with
/// the reference epsilon 1e-9 added to the denominator.
pub fn snake_beta(x: &Ct, c: usize, t: usize, alpha: &[f32], beta: &[f32]) -> Ct {
    let mut out = x.to_vec();
    // Work per channel row on the scaled values in place, then combine.
    for ch in 0..c {
        let a = alpha[ch].exp();
        let b = beta[ch].exp();
        let row = &mut out[ch * t..(ch + 1) * t];
        let orig: Vec<f32> = row.to_vec();
        for v in row.iter_mut() {
            *v *= a;
        }
        sin_vec(row);
        for i in 0..t {
            let s = row[i];
            row[i] = orig[i] + (s * s) / (b + 1e-9);
        }
    }
    out
}

/// GELU (exact erf form, as `nn.GELU()` default).
pub fn gelu(v: f32) -> f32 {
    let x = v as f64;
    let erf = erf_approx(x / std::f64::consts::SQRT_2);
    (0.5 * x * (1.0 + erf)) as f32
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26 (|error| <= 1.5e-7) applied to the signed value.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// ELU with alpha 1 (encoder residual blocks).
pub fn elu(v: f32) -> f32 {
    if v > 0.0 { v } else { v.exp() - 1.0 }
}

/// SiLU (Swish with beta 1).
pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}


// ---------- time-major [T][C] ops (decoder tower) ----------

/// One row of a [T][C] tensor is `C` contiguous floats (time-major).
/// Causal conv on [T][Cin] rows with packed weights. `hist_rows` are
/// prepended input rows (streaming state); returns ([T'][Cout], T') where
/// T' counts only outputs for the new rows (history outputs dropped).
/// Padding semantics match `causal_conv` (left pad K_eff-stride, right pad
/// to the PyTorch ceil length); stride 1 in the decoder tower.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv_tt(
    x: &[f32],
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    dilation: usize,
    stride: usize,
    hist_rows: &[f32],
    threads: usize,
    ws: &mut Vec<f32>,
) -> (Vec<f32>, usize) {
    let (cin, cout, kernel) = (pw.cin, pw.cout, pw.kernel);
    let hist_t = hist_rows.len().checked_div(cin).unwrap_or(0);
    let t_all = hist_t + t_in;
    let k_eff = (kernel - 1) * dilation + 1;
    let left_pad = k_eff.saturating_sub(stride);
    let n_frames = (t_all as f64 - k_eff as f64 + left_pad as f64) / stride as f64 + 1.0;
    let ideal = (n_frames.ceil() - 1.0) * stride as f64 + (k_eff - left_pad) as f64;
    let extra_right = (ideal.round() as i64 - t_all as i64).max(0) as usize;
    let total_len = t_all + left_pad + extra_right;
    let t_out_all = if t_all == 0 { 0 } else { (total_len - k_eff) / stride + 1 };
    if t_out_all == 0 {
        return (Vec::new(), 0);
    }
    // Outputs for the new rows only: history outputs are never computed.
    let hist_out = if stride == 1 {
        hist_t.min(t_out_all)
    } else {
        ((hist_t + left_pad + extra_right).saturating_sub(k_eff)) / stride + 1
    };
    let t_out = t_out_all.saturating_sub(hist_out);
    ws.clear();
    ws.resize(t_out * cout, 0.0);
    if let Some(b) = bias {
        for t in 0..t_out {
            ws[t * cout..(t + 1) * cout].copy_from_slice(b);
        }
    }
    let at_row = |idx: i64| -> &[f32] {
        if idx < 0 {
            &[]
        } else if (idx as usize) < hist_t {
            &hist_rows[idx as usize * cin..(idx as usize + 1) * cin]
        } else if (idx as usize) < t_all {
            let r = idx as usize - hist_t;
            &x[r * cin..(r + 1) * cin]
        } else {
            &[]
        }
    };
    let blocks = cout.div_ceil(16);
    let run = |acc: &mut [f32], t0: usize, t1: usize| {
        // Weight-stationary: 36-row chunks; each output block's weights are
        // read once per chunk and run over all rows (6-row register tiles).
        const ROWS: usize = 36;
        const GROUPS: usize = ROWS / 6;
        let mut panels = vec![0.0f32; GROUPS * kernel * 6 * cin];
        let mut c0 = t0;
        while c0 < t1 {
            let c1 = (c0 + ROWS).min(t1);
            for (g, t) in (c0..c1).step_by(6).enumerate() {
                let rows = (c1 - t).min(6);
                for k in 0..kernel {
                    let shift = (k * dilation) as i64 - left_pad as i64;
                    let dst = &mut panels[(g * kernel + k) * 6 * cin..(g * kernel + k + 1) * 6 * cin];
                    for r in 0..rows {
                        let src = (hist_out + t + r) as i64 * stride as i64 + shift;
                        let row = at_row(src);
                        if row.is_empty() {
                            dst[r * cin..(r + 1) * cin].fill(0.0);
                        } else {
                            dst[r * cin..(r + 1) * cin].copy_from_slice(row);
                        }
                    }
                }
            }
            for b in 0..blocks {
                let oc0 = b * 16;
                let lanes = (cout - oc0).min(16);
                let mut tiles = [[0.0f32; 96]; GROUPS];
                for k in 0..kernel {
                    let wtap = pw.tap_block(k, b);
                    for (g, t) in (c0..c1).step_by(6).enumerate() {
                        let rows = (c1 - t).min(6);
                        let p = &panels[(g * kernel + k) * 6 * cin..];
                        if rows == 6 && lanes == 16 {
                            kernel_6x16(&mut tiles[g], 16, &p[..6 * cin], wtap, cin);
                        } else if rows >= 4 && lanes == 16 {
                            kernel_4x16(&mut tiles[g], 16, &p[..4 * cin], wtap, cin);
                            if rows > 4 {
                                kernel_rx16(&mut tiles[g][4 * 16..], 16, rows - 4, &p[4 * cin..], wtap, cin);
                            }
                        } else {
                            kernel_rx16(&mut tiles[g], 16, rows, &p[..rows * cin], wtap, cin);
                        }
                    }
                }
                for (g, t) in (c0..c1).step_by(6).enumerate() {
                    for r in 0..(c1 - t).min(6) {
                        let o = &mut acc[(t + r - t0) * cout + oc0..][..lanes];
                        for l in 0..lanes {
                            o[l] += tiles[g][r * 16 + l];
                        }
                    }
                }
            }
            c0 = c1;
        }
    };
    // Thread by work, not rows: wide layers at low rates have few rows but
    // many FLOPs.
    let work = t_out.saturating_mul(cin).saturating_mul(cout).saturating_mul(kernel);
    if threads > 1 && t_out >= 4 && work >= 500_000 {
        let nblocks = threads.min(16);
        let chunk = t_out.div_ceil(nblocks).max(4).next_multiple_of(4);
        pool_for(threads).install(|| {
            ws.par_chunks_mut(chunk * cout).enumerate().for_each(|(bi, slice)| {
                let t0 = bi * chunk;
                let t1 = (t0 + chunk).min(t_out);
                run(slice, t0, t1);
            });
        });
    } else {
        run(ws, 0, t_out);
    }
    let out: Vec<f32> = ws.drain(..t_out * cout).collect();
    (out, t_out)
}

/// Transposed conv on [T][Cin] rows (no right trim when `full`, else trim
/// `kernel - stride` rows). Packed transposed panels expected.
#[allow(clippy::too_many_arguments)]
pub fn trans_conv_tt(
    x: &[f32],
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    stride: usize,
    full: bool,
    ws: &mut Vec<f32>,
) -> (Vec<f32>, usize) {
    trans_conv_tt_th(x, t_in, pw, bias, stride, full, ws, 1)
}

/// Parallelism: output-channel blocks over scoped threads; each block owns
/// disjoint columns of the [T][Cout] accumulator (distinct elements).
#[allow(clippy::too_many_arguments)]
pub fn trans_conv_tt_th(
    x: &[f32],
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    stride: usize,
    full: bool,
    ws: &mut Vec<f32>,
    threads: usize,
) -> (Vec<f32>, usize) {
    let (cin, cout, kernel) = (pw.cin, pw.cout, pw.kernel);
    let t_full = if t_in == 0 { 0 } else { (t_in - 1) * stride + kernel };
    let t_out = if full { t_full } else { t_full.saturating_sub(kernel - stride) };
    if t_out == 0 {
        return (Vec::new(), 0);
    }
    ws.clear();
    ws.resize(t_out * cout, 0.0);
    if let Some(b) = bias {
        for t in 0..t_out {
            ws[t * cout..(t + 1) * cout].copy_from_slice(b);
        }
    }
    let blocks = cout.div_ceil(16);
    let work_block = |acc: *mut f32, b: usize| {
        let oc0 = b * 16;
        let lanes = (cout - oc0).min(16);
        for k in 0..kernel {
            let wtap = pw.tap_block(k, b);
            let mut t = 0usize;
            while t < t_in {
                let rows = (t_in - t).min(4);
                let first = t * stride + k;
                if first < t_out {
                    let rem_rows = (t_out - first).div_ceil(stride);
                    let use_rows = rows.min(rem_rows);
                    if lanes == 16 {
                        let off = first * cout + oc0;
                        // SAFETY: this block writes only columns oc0..oc0+16 of
                        // rows < t_out; other blocks write disjoint columns.
                        let slice = unsafe { std::slice::from_raw_parts_mut(acc.add(off), (t_out - first) * cout - oc0) };
                        if use_rows == 4 {
                            kernel_4x16(slice, stride * cout, &x[t * cin..(t + 4) * cin], wtap, cin);
                        } else {
                            kernel_rx16(slice, stride * cout, use_rows, &x[t * cin..(t + use_rows) * cin], wtap, cin);
                        }
                    } else {
                        for r in 0..use_rows {
                            let dst = (t + r) * stride + k;
                            for i in 0..cin {
                                let a = x[(t + r) * cin + i];
                                if a == 0.0 {
                                    continue;
                                }
                                let base = dst * cout + oc0;
                                for lane in 0..lanes {
                                    unsafe { *acc.add(base + lane) += a * wtap[i * 16 + lane] };
                                }
                            }
                        }
                    }
                }
                t += rows;
            }
        }
    };
    if threads > 1 && blocks >= 2 && t_out * cout >= 4096 {
        let base = ws.as_mut_ptr() as usize;
        let work_ref = &work_block;
        pool_for(threads).install(|| {
            (0..blocks).into_par_iter().for_each(|b| {
                let acc = base as *mut f32;
                work_ref(acc, b);
            });
        });
    } else {
        let acc = ws.as_mut_ptr();
        for b in 0..blocks {
            work_block(acc, b);
        }
    }
    let out: Vec<f32> = ws.drain(..t_out * cout).collect();
    (out, t_out)
}

/// SnakeBeta on [T][C] rows: per-channel alpha/beta (exp computed here).
pub fn snake_tt(x: &[f32], t: usize, c: usize, alpha: &[f32], beta: &[f32]) -> Vec<f32> {
    let ae: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
    let be: Vec<f32> = beta.iter().map(|v| (*v).exp() + 1e-9).collect();
    snake_tt_exp(x, t, c, &ae, &be)
}

/// SnakeBeta on [T][C] rows with precomputed exp(alpha), exp(beta).
/// Callers pass the exp values (computed once at load in the fast path).
pub fn snake_tt_exp(x: &[f32], t: usize, c: usize, ae: &[f32], be: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    let mut scaled = vec![0.0f32; c];
    for row in 0..t {
        let r = &x[row * c..(row + 1) * c];
        for ch in 0..c {
            scaled[ch] = r[ch] * ae[ch];
        }
        sin_vec(&mut scaled);
        let orow = &mut out[row * c..(row + 1) * c];
        for ch in 0..c {
            let s = scaled[ch];
            orow[ch] = r[ch] + (s * s) / be[ch];
        }
    }
    out
}

/// Depthwise causal conv on [T][C] rows (groups = C), K=7 stride 1 style:
/// weight layout [C][1][K], history rows prepended. Returns [T'][C].
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_tt(
    x: &[f32],
    t_in: usize,
    c: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    dilation: usize,
    hist_rows: &[f32],
) -> (Vec<f32>, usize) {
    let kernel = 7usize;
    let k_eff = (kernel - 1) * dilation + 1;
    let left_pad = k_eff - 1;
    let hist_t = hist_rows.len().checked_div(c).unwrap_or(0);
    let mut out = vec![0.0f32; t_in * c];
    // Row-major loop (was channel-major with a closure per sample): each
    // output row accumulates 7 shifted input rows, contiguous in C.
    let row_at = |r: i64| -> &[f32] {
        if r < 0 {
            let h = hist_t as i64 + r;
            if h >= 0 && (h as usize) < hist_t {
                &hist_rows[h as usize * c..(h as usize + 1) * c]
            } else {
                &[]
            }
        } else if (r as usize) < t_in {
            &x[r as usize * c..(r as usize + 1) * c]
        } else {
            &[]
        }
    };
    if let Some(b) = bias {
        for t in 0..t_in {
            out[t * c..(t + 1) * c].copy_from_slice(b);
        }
    }
    for t in 0..t_in {
        let orow = &mut out[t * c..(t + 1) * c];
        for k in 0..kernel {
            let src = t as i64 + (k * dilation) as i64 - left_pad as i64;
            let srow = row_at(src);
            if srow.is_empty() {
                continue;
            }
            // w layout [C][K]: weight for channel ch, tap k is w[ch*7+k].
            for ch in 0..c {
                orow[ch] += srow[ch] * w[ch * kernel + k];
            }
        }
    }
    (out, t_in)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_conv_matches_manual() {
        // Cin=Cout=1, K=3, stride 1, dilation 1: y[t] = w0*x[t-2]+w1*x[t-1]+w2*x[t] + b
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let w = vec![0.5, -1.0, 2.0];
        let (y, t) = causal_conv(&x, 1, 4, &w, Some(&[0.25]), 1, 3, 1, 1, 1, None, 1);
        assert_eq!(t, 4);
        let expect = [2.25, 3.25, 4.75, 6.25]; // y[t] = 0.5*x[t-2] - x[t-1] + 2*x[t] + 0.25, x=[1,2,3,4], zero pad
        for i in 0..4 {
            assert!((y[i] - expect[i]).abs() < 1e-6, "y[{i}]={} want {}", y[i], expect[i]);
        }
    }

    #[test]
    fn sin_vec_matches_libm() {
        let mut v: Vec<f32> = (-1000..1000).map(|i| i as f32 * 0.37).collect();
        let orig = v.clone();
        sin_vec(&mut v);
        for (i, &x) in orig.iter().enumerate() {
            let want = x.sin();
            assert!((v[i] - want).abs() < 2e-5, "sin({x})={} want {want}", v[i]);
        }
    }

    #[test]
    fn trans_conv_trims_right() {
        // K=4, stride 2, single channel: full length (3-1)*2+4=8, trim 2 -> 6.
        let x = vec![1.0, 0.0, 0.0];
        let w = vec![1.0, 2.0, 3.0, 4.0];
        let (y, t) = causal_trans_conv(&x, 1, 3, &w, None, 1, 4, 2, 1, 1);
        assert_eq!(t, 6);
        assert_eq!(&y[..], &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    }
}
