//! Reference CPU tensor operations and optional `Backend`-trait linear acceleration
//! with explicit CPU fallback tracking.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use fllm_checkpoint::quantize::{quantize_row, QType};
use rayon::prelude::*;

use crate::backend::{Backend, DeviceWeight, QuantType};

use super::WeightQuant;

/// Records which device was used and every operation that executed on CPU instead of the backend.
#[derive(Debug, Default)]
pub struct DeviceTracker {
    pub device_label: String,
    pub cpu_fallbacks: BTreeSet<String>,
}

impl DeviceTracker {
    pub fn new(device_label: &str) -> Self {
        Self {
            device_label: device_label.to_owned(),
            cpu_fallbacks: BTreeSet::new(),
        }
    }

    pub fn record_cpu_fallback(&mut self, op: &str) {
        if !self.device_label.eq_ignore_ascii_case("cpu") {
            self.cpu_fallbacks.insert(op.to_owned());
        }
    }

    pub fn into_fallbacks(self) -> Vec<String> {
        self.cpu_fallbacks.into_iter().collect()
    }
}

/// Matrix storage in either exact `F32` or GGML block-quantized `Q8_0` / `Q4_K`.
pub enum WeightMatrix {
    F32 {
        name: String,
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Quantized {
        name: String,
        rows: usize,
        cols: usize,
        qtype: QType,
        raw: Vec<u8>,
    },
}

impl WeightMatrix {
    /// Builds a `WeightMatrix`, quantizing rows when `quant != WeightQuant::F32` and `cols`
    /// is divisible by the format's block size (otherwise keeps `F32` so small fixtures stay exact).
    pub fn from_f32(name: &str, data: Vec<f32>, rows: usize, cols: usize, quant: WeightQuant) -> Self {
        assert_eq!(data.len(), rows * cols);
        let target = match quant {
            WeightQuant::F32 => None,
            WeightQuant::Q8_0 => Some(QType::Q8_0),
            WeightQuant::Q4K => Some(QType::Q4K),
        };
        if let Some(qtype) = target {
            if cols.is_multiple_of(qtype.block_elements()) {
                let mut raw = Vec::with_capacity(rows * qtype.row_bytes(cols));
                for r in 0..rows {
                    quantize_row(qtype, &data[r * cols..(r + 1) * cols], &mut raw);
                }
                return Self::Quantized {
                    name: name.to_owned(),
                    rows,
                    cols,
                    qtype,
                    raw,
                };
            }
        }
        Self::F32 {
            name: name.to_owned(),
            rows,
            cols,
            data,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Quantized { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Quantized { cols, .. } => *cols,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::F32 { name, .. } | Self::Quantized { name, .. } => name,
        }
    }

    pub fn backend_quant_type(&self) -> QuantType {
        match self {
            Self::F32 { .. } => QuantType::F32,
            Self::Quantized {
                qtype: QType::Q8_0, ..
            } => QuantType::Q8_0,
            Self::Quantized {
                qtype: QType::Q4K, ..
            } => QuantType::Q4K,
            Self::Quantized { qtype, .. } => match qtype {
                QType::Q4_0 => QuantType::Q4_0,
                QType::Q4_1 => QuantType::Q4_1,
                QType::Q5_0 => QuantType::Q5_0,
                QType::Q5_1 => QuantType::Q5_1,
                QType::Q2K => QuantType::Q2K,
                QType::Q3K => QuantType::Q3K,
                QType::Q5K => QuantType::Q5K,
                QType::Q6K => QuantType::Q6K,
                QType::Mxfp4 => QuantType::MXFP4,
                QType::Nvfp4 => QuantType::NVFP4,
                QType::Q8_0 | QType::Q4K => unreachable!(),
            },
        }
    }

    pub fn raw_bytes(&self) -> &[u8] {
        match self {
            Self::F32 { data, .. } => f32_as_bytes(data),
            Self::Quantized { raw, .. } => raw,
        }
    }

    /// Dequantizes row `r` into `dst` (length `self.cols()`).
    pub fn row_f32(&self, r: usize, dst: &mut [f32]) -> Result<(), String> {
        match self {
            Self::F32 { cols, data, .. } => {
                dst.copy_from_slice(&data[r * cols..(r + 1) * cols]);
                Ok(())
            }
            Self::Quantized {
                cols, qtype, raw, ..
            } => {
                let rb = qtype.row_bytes(*cols);
                let slice = &raw[r * rb..(r + 1) * rb];
                let decoded = crate::compute::dequantize(slice, qtype.ggml_id(), *cols)?;
                dst.copy_from_slice(&decoded);
                Ok(())
            }
        }
    }

    /// Computes `out[b, r] = dot(x[b], W[r]) + bias[r]` for `x` shaped `[batch, cols]`.
    pub fn linear_cpu(&self, x: &[f32], batch: usize, bias: Option<&[f32]>) -> Result<Vec<f32>, String> {
        let rows = self.rows();
        let cols = self.cols();
        if x.len() != batch * cols {
            return Err(format!(
                "linear '{}': input length {} != batch({batch}) * cols({cols})",
                self.name(),
                x.len()
            ));
        }
        let mut out = vec![0.0f32; batch * rows];
        match self {
            Self::F32 { data, .. } => {
                out.par_chunks_mut(rows).enumerate().for_each(|(b, out_row)| {
                    let xb = &x[b * cols..(b + 1) * cols];
                    for (r, o) in out_row.iter_mut().enumerate() {
                        let wr = &data[r * cols..(r + 1) * cols];
                        let mut acc = 0.0f32;
                        for (a, w) in xb.iter().zip(wr.iter()) {
                            acc += a * w;
                        }
                        if let Some(bs) = bias {
                            acc += bs[r];
                        }
                        *o = acc;
                    }
                });
            }
            Self::Quantized { qtype, raw, .. } => {
                let rb = qtype.row_bytes(cols);
                let gid = qtype.ggml_id();
                let res: Result<(), String> = (0..rows)
                    .into_par_iter()
                    .map(|r| {
                        let _ = r;
                        Ok(())
                    })
                    .collect();
                res?;
                // Dequantize one row at a time into thread-local buffer and dot with every batch row.
                let row_results: Result<Vec<Vec<f32>>, String> = (0..rows)
                    .into_par_iter()
                    .map(|r| {
                        let wr = crate::compute::dequantize(&raw[r * rb..(r + 1) * rb], gid, cols)?;
                        let bval = bias.map_or(0.0f32, |bs| bs[r]);
                        let mut vals = Vec::with_capacity(batch);
                        for b in 0..batch {
                            let xb = &x[b * cols..(b + 1) * cols];
                            let mut acc = bval;
                            for (a, w) in xb.iter().zip(wr.iter()) {
                                acc += a * w;
                            }
                            vals.push(acc);
                        }
                        Ok(vals)
                    })
                    .collect();
                let row_results = row_results?;
                for (r, vals) in row_results.into_iter().enumerate() {
                    for (b, v) in vals.into_iter().enumerate() {
                        out[b * rows + r] = v;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Linear layer with optional additive bias.
pub struct Linear {
    pub weight: WeightMatrix,
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    pub fn forward(&self, x: &[f32], batch: usize) -> Result<Vec<f32>, String> {
        self.weight.linear_cpu(x, batch, self.bias.as_deref())
    }

    /// Runs linear projection on `backend` when available, otherwise falls back to CPU and records the fallback.
    pub fn forward_device(
        &self,
        x: &[f32],
        batch: usize,
        backend: Option<&Arc<dyn Backend>>,
        tracker: &Mutex<DeviceTracker>,
    ) -> Result<Vec<f32>, String> {
        let Some(backend) = backend else {
            return self.forward(x, batch);
        };
        match run_backend_linear(backend.as_ref(), self, x, batch) {
            Ok(y) => Ok(y),
            Err(reason) => {
                if let Ok(mut tr) = tracker.lock() {
                    tr.record_cpu_fallback(&format!("linear({reason})"));
                }
                self.forward(x, batch)
            }
        }
    }
}

fn run_backend_linear(
    backend: &dyn Backend,
    linear: &Linear,
    x: &[f32],
    batch: usize,
) -> Result<Vec<f32>, String> {
    let rows = linear.weight.rows();
    let cols = linear.weight.cols();
    let qtype = linear.weight.backend_quant_type();
    let dw: DeviceWeight = backend
        .upload_weight(
            linear.weight.name(),
            linear.weight.raw_bytes(),
            qtype,
            rows,
            cols,
            linear.bias.as_deref(),
        )
        .map_err(|e| format!("upload_weight: {e}"))?;
    let res = (|| -> Result<Vec<f32>, String> {
        let mut x_buf = backend
            .allocate_buffer(x.len() * 4)
            .map_err(|e| format!("alloc x: {e}"))?;
        let mut out_buf = backend
            .allocate_buffer(batch * rows * 4)
            .map_err(|e| format!("alloc out: {e}"))?;
        let r = (|| -> Result<Vec<f32>, String> {
            let mut stream = backend.create_stream().map_err(|e| format!("stream: {e}"))?;
            stream
                .upload(&mut x_buf, f32_as_bytes(x))
                .map_err(|e| format!("upload x: {e}"))?;
            stream
                .quantized_linear(&mut out_buf, &x_buf, &dw, dw.bias.as_ref())
                .map_err(|e| format!("quantized_linear: {e}"))?;
            let mut out = vec![0.0f32; batch * rows];
            stream
                .download(f32_as_bytes_mut(&mut out), &out_buf)
                .map_err(|e| format!("download out: {e}"))?;
            Ok(out)
        })();
        let _ = backend.free_buffer(x_buf);
        let _ = backend.free_buffer(out_buf);
        r
    })();
    if let Some(b) = dw.bias {
        let _ = backend.free_buffer(b);
    }
    let _ = backend.free_buffer(dw.buffer);
    res
}

#[inline]
pub fn f32_as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
pub fn f32_as_bytes_mut(slice: &mut [f32]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// RMSNorm across the last dimension (`dim`), with optional learned weight.
pub fn rms_norm(x: &[f32], rows: usize, dim: usize, weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    out.par_chunks_mut(dim).enumerate().for_each(|(r, dst)| {
        let src = &x[r * dim..(r + 1) * dim];
        let mean_sq = src.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        match weight {
            Some(w) => {
                for i in 0..dim {
                    dst[i] = src[i] * inv * w[i];
                }
            }
            None => {
                for i in 0..dim {
                    dst[i] = src[i] * inv;
                }
            }
        }
    });
    out
}

/// LayerNorm without affine parameters across the last dimension (`dim`).
pub fn layer_norm_no_affine(x: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    out.par_chunks_mut(dim).enumerate().for_each(|(r, dst)| {
        let src = &x[r * dim..(r + 1) * dim];
        let mean = src.iter().sum::<f32>() / (dim as f32);
        let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            dst[i] = (src[i] - mean) * inv;
        }
    });
    out
}

/// GroupNorm on NCHW `[c, h, w]` (batch=1) matching PyTorch `nn.GroupNorm`.
pub fn group_norm_nchw(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    num_groups: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Vec<f32> {
    let hw = h * w;
    let cpg = c / num_groups;
    let group_elems = cpg * hw;
    let mut out = vec![0.0f32; c * hw];
    for g in 0..num_groups {
        let c0 = g * cpg;
        let c1 = c0 + cpg;
        let mut sum = 0.0f64;
        for ch in c0..c1 {
            let base = ch * hw;
            for i in 0..hw {
                sum += x[base + i] as f64;
            }
        }
        let mean = (sum / (group_elems as f64)) as f32;
        let mut var_sum = 0.0f64;
        for ch in c0..c1 {
            let base = ch * hw;
            for i in 0..hw {
                let d = (x[base + i] - mean) as f64;
                var_sum += d * d;
            }
        }
        let inv = 1.0 / ((var_sum / (group_elems as f64)) as f32 + eps).sqrt();
        for ch in c0..c1 {
            let base = ch * hw;
            let gam = weight[ch];
            let bet = bias[ch];
            for i in 0..hw {
                out[base + i] = (x[base + i] - mean) * inv * gam + bet;
            }
        }
    }
    out
}

/// 2D convolution on NCHW `[c_in, h, w]` (batch=1, stride=1, symmetric padding).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_nchw(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    kh: usize,
    kw: usize,
    pad: usize,
) -> Vec<f32> {
    let h_out = h + 2 * pad - kh + 1;
    let w_out = w + 2 * pad - kw + 1;
    let hw_in = h * w;
    let hw_out = h_out * w_out;
    let mut out = vec![0.0f32; c_out * hw_out];
    out.par_chunks_mut(hw_out).enumerate().for_each(|(oc, dst)| {
        let b = bias[oc];
        let w_oc = &weight[oc * c_in * kh * kw..];
        for oy in 0..h_out {
            for ox in 0..w_out {
                let mut acc = b;
                for ic in 0..c_in {
                    let x_ic = &x[ic * hw_in..];
                    let w_ic = &w_oc[ic * kh * kw..];
                    for ky in 0..kh {
                        let iy = oy as isize + ky as isize - pad as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let y_off = (iy as usize) * w;
                        let wk_off = ky * kw;
                        for kx in 0..kw {
                            let ix = ox as isize + kx as isize - pad as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            acc += x_ic[y_off + ix as usize] * w_ic[wk_off + kx];
                        }
                    }
                }
                dst[oy * w_out + ox] = acc;
            }
        }
    });
    out
}

/// Nearest-neighbor 2x spatial upsampling on NCHW `[c, h, w]`.
pub fn upsample_nearest_2x(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let h2 = h * 2;
    let w2 = w * 2;
    let mut out = vec![0.0f32; c * h2 * w2];
    for ch in 0..c {
        let src = &x[ch * h * w..];
        let dst = &mut out[ch * h2 * w2..];
        for y in 0..h {
            for px in 0..w {
                let v = src[y * w + px];
                let dy0 = (y * 2) * w2 + px * 2;
                let dy1 = dy0 + w2;
                dst[dy0] = v;
                dst[dy0 + 1] = v;
                dst[dy1] = v;
                dst[dy1 + 1] = v;
            }
        }
    }
    out
}

/// Applies interleaved complex RoPE `(cos, sin)` of shape `[seq, head_dim/2]` to `[seq, heads, head_dim]`.
pub fn apply_complex_rope(
    x: &mut [f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for s in 0..seq_len {
        let c = &cos[s * half..(s + 1) * half];
        let sn = &sin[s * half..(s + 1) * half];
        for h in 0..heads {
            let base = (s * heads + h) * head_dim;
            for i in 0..half {
                let re = x[base + 2 * i];
                let im = x[base + 2 * i + 1];
                x[base + 2 * i] = re * c[i] - im * sn[i];
                x[base + 2 * i + 1] = re * sn[i] + im * c[i];
            }
        }
    }
}

/// Multi-head scaled dot-product attention with optional key validity mask and causal mode.
/// `q`: `[seq, n_heads, head_dim]`, `k`/`v`: `[seq, n_kv_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn multihead_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    valid_mask: Option<&[bool]>,
    causal: bool,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; seq_len * n_heads * head_dim];
    out.par_chunks_mut(n_heads * head_dim)
        .enumerate()
        .for_each(|(qi, out_tok)| {
            let mut scores = vec![0.0f32; seq_len];
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_vec = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    if (causal && ki > qi) || valid_mask.is_some_and(|m| !m[ki]) {
                        *sc = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_vec = &k[(ki * n_kv_heads + kvh) * head_dim..(ki * n_kv_heads + kvh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let s = dot * scale;
                    *sc = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let dst = &mut out_tok[h * head_dim..(h + 1) * head_dim];
                if !max_s.is_finite() {
                    dst.fill(0.0);
                    continue;
                }
                let mut denom = 0.0f32;
                for sc in &mut scores {
                    if sc.is_finite() {
                        *sc = (*sc - max_s).exp();
                        denom += *sc;
                    } else {
                        *sc = 0.0;
                    }
                }
                let inv = 1.0 / denom;
                dst.fill(0.0);
                for (ki, &w) in scores.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let ww = w * inv;
                    let v_vec = &v[(ki * n_kv_heads + kvh) * head_dim..(ki * n_kv_heads + kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        dst[d] += ww * v_vec[d];
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_and_q4k_linear_approximate_f32_reference() {
        let rows = 8;
        let cols = 256;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.173).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.091).cos()).collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.01).collect();

        let f32_w = WeightMatrix::from_f32("w", data.clone(), rows, cols, WeightQuant::F32);
        let q8_w = WeightMatrix::from_f32("w", data.clone(), rows, cols, WeightQuant::Q8_0);
        let q4_w = WeightMatrix::from_f32("w", data, rows, cols, WeightQuant::Q4K);

        let y_f32 = f32_w.linear_cpu(&x, 1, Some(&bias)).unwrap();
        let y_q8 = q8_w.linear_cpu(&x, 1, Some(&bias)).unwrap();
        let y_q4 = q4_w.linear_cpu(&x, 1, Some(&bias)).unwrap();

        let max_q8 = y_f32
            .iter()
            .zip(y_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_q4 = y_f32
            .iter()
            .zip(y_q4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q8 < 0.05, "Q8_0 max abs err too large: {max_q8}");
        assert!(max_q4 < 0.5, "Q4_K max abs err too large: {max_q4}");
    }
}
