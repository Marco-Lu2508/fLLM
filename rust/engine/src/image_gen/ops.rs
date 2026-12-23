//! Reference CPU tensor operations (SIMD + Rayon, online-softmax attention) and persistent
//! `Backend`-trait execution state that uploads each weight once, reuses one stream and scratch
//! buffers across steps/requests, frees everything on drop, and explicitly reports missing ops.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use fllm_checkpoint::{quantize_row, QType};
use half::bf16;
use rayon::prelude::*;

use crate::backend::{Backend, DeviceBuffer, DeviceWeight, QuantType, RopeParams, Stream};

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

/// Persistent device state owned by a loaded pipeline so weights are uploaded once,
/// a single stream and growable scratch buffers are reused across steps/requests, and
/// every device allocation is freed cleanly on drop.
pub struct DeviceState {
    backend: Arc<dyn Backend>,
    device_label: String,
    stream: Box<dyn Stream>,
    weights: HashMap<String, DeviceWeight>,
    /// Keyed by `(slot, exact_bytes)` so `Backend::Stream` ops that infer tensor width/count
    /// from `DeviceBuffer::size` (e.g. `rms_norm`, `layer_norm`, `swiglu`) always see the exact shape.
    scratch: HashMap<(&'static str, usize), DeviceBuffer>,
    /// Tracks whether `embedding_lookup` / `quantized_linear` fell back to F32 for BF16 weights.
    cached_f32_fallbacks: HashMap<String, DeviceWeight>,
}

impl DeviceState {
    pub fn open(backend: Arc<dyn Backend>, device_label: &str) -> Result<Self, String> {
        let stream = backend
            .create_stream()
            .map_err(|e| format!("create_stream: {e}"))?;
        Ok(Self {
            backend,
            device_label: device_label.to_owned(),
            stream,
            weights: HashMap::new(),
            scratch: HashMap::new(),
            cached_f32_fallbacks: HashMap::new(),
        })
    }

    pub fn matches(&self, backend: &Arc<dyn Backend>, device_label: &str) -> bool {
        self.device_label == device_label && Arc::ptr_eq(&self.backend, backend)
    }

    /// Returns a reusable scratch buffer of the exact byte size `bytes`.
    fn scratch_buf(&mut self, slot: &'static str, bytes: usize) -> Result<DeviceBuffer, String> {
        let need = bytes.max(4);
        if let Some(existing) = self.scratch.remove(&(slot, need)) {
            return Ok(existing);
        }
        self.backend
            .allocate_buffer(need)
            .map_err(|e| format!("alloc({slot}): {e}"))
    }

    fn return_scratch(&mut self, slot: &'static str, buf: DeviceBuffer) {
        self.scratch.insert((slot, buf.size), buf);
    }

    fn free_device_weight(&self, w: DeviceWeight) {
        if let Some(b) = w.bias {
            let _ = self.backend.free_buffer(b);
        }
        let _ = self.backend.free_buffer(w.buffer);
    }

    /// Frees every cached weight whose key starts with `prefix` (e.g. `"text_encoder."`).
    pub fn release_prefix(&mut self, prefix: &str) -> usize {
        let mut freed = 0usize;
        let keys: Vec<String> = self
            .weights
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        for k in keys {
            if let Some(w) = self.weights.remove(&k) {
                self.free_device_weight(w);
                freed += 1;
            }
        }
        let fkeys: Vec<String> = self
            .cached_f32_fallbacks
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        for k in fkeys {
            if let Some(w) = self.cached_f32_fallbacks.remove(&k) {
                self.free_device_weight(w);
                freed += 1;
            }
        }
        freed
    }

    pub fn cached_weight_count(&self) -> usize {
        self.weights.len() + self.cached_f32_fallbacks.len()
    }

    /// Ensures a weight is uploaded once and returns its cached handle key.
    fn ensure_weight(
        &mut self,
        cache_key: &str,
        raw_bytes: &[u8],
        qtype: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<(), String> {
        if self.weights.contains_key(cache_key) {
            return Ok(());
        }
        let dw = self
            .backend
            .upload_weight(cache_key, raw_bytes, qtype, rows, cols, bias)
            .map_err(|e| format!("upload_weight({cache_key}): {e}"))?;
        self.weights.insert(cache_key.to_owned(), dw);
        Ok(())
    }

    /// Uploads a raw float buffer into a reusable scratch slot.
    fn upload_scratch(&mut self, slot: &'static str, data: &[f32]) -> Result<DeviceBuffer, String> {
        let mut buf = self.scratch_buf(slot, data.len() * 4)?;
        if let Err(e) = self.stream.upload(&mut buf, f32_as_bytes(data)) {
            let _ = self.backend.free_buffer(buf);
            return Err(format!("upload({slot}): {e}"));
        }
        Ok(buf)
    }

    fn download_scratch(&mut self, buf: &DeviceBuffer, elems: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; elems];
        self.stream
            .download(f32_as_bytes_mut(&mut out), buf)
            .map_err(|e| format!("download: {e}"))?;
        Ok(out)
    }
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        let weights: Vec<DeviceWeight> = self.weights.drain().map(|(_, w)| w).collect();
        for w in weights {
            self.free_device_weight(w);
        }
        let fweights: Vec<DeviceWeight> = self
            .cached_f32_fallbacks
            .drain()
            .map(|(_, w)| w)
            .collect();
        for w in fweights {
            self.free_device_weight(w);
        }
        let bufs: Vec<DeviceBuffer> = self.scratch.drain().map(|(_, b)| b).collect();
        for b in bufs {
            let _ = self.backend.free_buffer(b);
        }
    }
}

/// Borrowed execution session backed by a persistent [`DeviceState`].
pub struct BackendSession<'a> {
    state: &'a mut DeviceState,
    tracker: &'a Mutex<DeviceTracker>,
}

impl<'a> BackendSession<'a> {
    pub fn new(state: &'a mut DeviceState, tracker: &'a Mutex<DeviceTracker>) -> Self {
        Self { state, tracker }
    }

    pub fn release_prefix(&mut self, prefix: &str) -> usize {
        self.state.release_prefix(prefix)
    }

    fn record_fallback(&self, op: &str) {
        if let Ok(mut tr) = self.tracker.lock() {
            tr.record_cpu_fallback(op);
        }
    }

    pub fn linear(
        &mut self,
        cache_key: &str,
        linear: &Linear,
        x: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        let rows = linear.weight.rows();
        let cols = linear.weight.cols();
        let qtype = linear.weight.backend_quant_type();
        let res = (|| -> Result<Vec<f32>, String> {
            self.state.ensure_weight(
                cache_key,
                linear.weight.raw_bytes(),
                qtype,
                rows,
                cols,
                linear.bias.as_deref(),
            )?;
            let x_buf = self.state.upload_scratch("x", x)?;
            let mut out_buf = match self.state.scratch_buf("out", batch * rows * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    return Err(e);
                }
            };
            let dw = self.state.weights.get(cache_key).unwrap();
            let inner = self
                .state
                .stream
                .quantized_linear(&mut out_buf, &x_buf, dw, dw.bias.as_ref())
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, batch * rows));
            self.state.return_scratch("x", x_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(y) => Ok(y),
            Err(reason) => {
                self.record_fallback(&format!("quantized_linear({reason})"));
                linear.forward(x, batch)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn raw_linear(
        &mut self,
        cache_key: &str,
        weight: &[f32],
        bias: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        let res = (|| -> Result<Vec<f32>, String> {
            self.state.ensure_weight(
                cache_key,
                f32_as_bytes(weight),
                QuantType::F32,
                rows,
                cols,
                Some(bias),
            )?;
            let x_buf = self.state.upload_scratch("x", x)?;
            let mut out_buf = match self.state.scratch_buf("out", batch * rows * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    return Err(e);
                }
            };
            let dw = self.state.weights.get(cache_key).unwrap();
            let inner = self
                .state
                .stream
                .quantized_linear(&mut out_buf, &x_buf, dw, dw.bias.as_ref())
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, batch * rows));
            self.state.return_scratch("x", x_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(y) => Ok(y),
            Err(reason) => {
                self.record_fallback(&format!("quantized_linear({reason})"));
                Ok(linear_f32_cpu(x, batch, weight, rows, cols, Some(bias)))
            }
        }
    }

    pub fn embedding_lookup(
        &mut self,
        cache_key: &str,
        table: &WeightMatrix,
        ids: &[u32],
    ) -> Result<Vec<f32>, String> {
        let vocab_size = table.rows();
        let hidden = table.cols();
        let ids_i64: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
        let res = (|| -> Result<Vec<f32>, String> {
            self.state.ensure_weight(
                cache_key,
                table.raw_bytes(),
                table.backend_quant_type(),
                vocab_size,
                hidden,
                None,
            )?;
            let mut out_buf = self.state.scratch_buf("out", ids.len() * hidden * 4)?;
            let dw = self.state.weights.get(cache_key).unwrap();
            let inner = self
                .state
                .stream
                .embedding_lookup(&mut out_buf, &ids_i64, dw)
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, ids.len() * hidden));
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(out) => Ok(out),
            Err(reason) => {
                self.record_fallback(&format!("embedding_lookup({reason})"));
                let mut out = vec![0.0f32; ids.len() * hidden];
                for (t, &id) in ids.iter().enumerate() {
                    let idx = id as usize;
                    if idx >= vocab_size {
                        return Err(format!(
                            "text_encoder: token id {idx} >= vocab_size {vocab_size}"
                        ));
                    }
                    table.row_f32(idx, &mut out[t * hidden..(t + 1) * hidden])?;
                }
                Ok(out)
            }
        }
    }

    pub fn rms_norm(
        &mut self,
        x: &[f32],
        rows: usize,
        dim: usize,
        weight: Option<&[f32]>,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let ones;
        let w = match weight {
            Some(w) => w,
            None => {
                ones = vec![1.0f32; dim];
                &ones
            }
        };
        let res = (|| -> Result<Vec<f32>, String> {
            let x_buf = self.state.upload_scratch("x", x)?;
            let w_buf = match self.state.upload_scratch("norm_w", w) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    return Err(e);
                }
            };
            let mut out_buf = match self.state.scratch_buf("out", rows * dim * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    self.state.return_scratch("norm_w", w_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .rms_norm(&mut out_buf, &x_buf, &w_buf, eps)
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, rows * dim));
            self.state.return_scratch("x", x_buf);
            self.state.return_scratch("norm_w", w_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(out) => Ok(out),
            Err(reason) => {
                self.record_fallback(&format!("rms_norm({reason})"));
                Ok(rms_norm(x, rows, dim, weight, eps))
            }
        }
    }

    pub fn layer_norm_no_affine(
        &mut self,
        x: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let ones = vec![1.0f32; dim];
        let res = (|| -> Result<Vec<f32>, String> {
            let x_buf = self.state.upload_scratch("x", x)?;
            let w_buf = match self.state.upload_scratch("ones", &ones) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    return Err(e);
                }
            };
            let mut out_buf = match self.state.scratch_buf("out", rows * dim * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    self.state.return_scratch("ones", w_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .layer_norm(&mut out_buf, &x_buf, &w_buf, None, eps)
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, rows * dim));
            self.state.return_scratch("x", x_buf);
            self.state.return_scratch("ones", w_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(out) => Ok(out),
            Err(reason) => {
                self.record_fallback(&format!("layer_norm({reason})"));
                Ok(layer_norm_no_affine(x, rows, dim, eps))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_qk(
        &mut self,
        q: &mut [f32],
        k: &mut [f32],
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        neox: bool,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), String> {
        let positions: Vec<usize> = (0..seq_len).collect();
        let params = RopeParams {
            heads,
            kv_heads,
            dim: head_dim,
            rope_dim: head_dim,
            neox,
            cos: Arc::new(cos.to_vec()),
            sin: Arc::new(sin.to_vec()),
        };
        let res = (|| -> Result<(Vec<f32>, Vec<f32>), String> {
            let mut q_buf = self.state.upload_scratch("q", q)?;
            let mut k_buf = match self.state.upload_scratch("k", k) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("q", q_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .rope(&mut q_buf, &mut k_buf, &positions, &params)
                .map_err(|e| format!("{e}"))
                .and_then(|()| {
                    let q_out = self.state.download_scratch(&q_buf, q.len())?;
                    let k_out = self.state.download_scratch(&k_buf, k.len())?;
                    Ok((q_out, k_out))
                });
            self.state.return_scratch("q", q_buf);
            self.state.return_scratch("k", k_buf);
            inner
        })();
        match res {
            Ok((q_out, k_out)) => {
                q.copy_from_slice(&q_out);
                k.copy_from_slice(&k_out);
                Ok(())
            }
            Err(reason) => {
                self.record_fallback(&format!("rope({reason})"));
                if neox {
                    apply_neox_rope(q, seq_len, heads, head_dim, cos, sin);
                    apply_neox_rope(k, seq_len, kv_heads, head_dim, cos, sin);
                } else {
                    apply_complex_rope(q, seq_len, heads, head_dim, cos, sin);
                    apply_complex_rope(k, seq_len, kv_heads, head_dim, cos, sin);
                }
                Ok(())
            }
        }
    }

    pub fn swiglu(&mut self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
        let n = gate.len();
        let res = (|| -> Result<Vec<f32>, String> {
            let g_buf = self.state.upload_scratch("gate", gate)?;
            let u_buf = match self.state.upload_scratch("up", up) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("gate", g_buf);
                    return Err(e);
                }
            };
            let mut out_buf = match self.state.scratch_buf("out", n * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("gate", g_buf);
                    self.state.return_scratch("up", u_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .swiglu(&mut out_buf, &g_buf, &u_buf)
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, n));
            self.state.return_scratch("gate", g_buf);
            self.state.return_scratch("up", u_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(out) => Ok(out),
            Err(reason) => {
                self.record_fallback(&format!("swiglu({reason})"));
                let mut g = gate.to_vec();
                crate::cpu_elementwise::swiglu(&mut g, up);
                Ok(g)
            }
        }
    }

    pub fn silu_vec(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        if !self.state.stream.supports_arch_ops() {
            self.record_fallback("activation.silu(supports_arch_ops=false)");
            return Ok(x.iter().map(|&v| silu(v)).collect());
        }
        let n = x.len();
        let res = (|| -> Result<Vec<f32>, String> {
            let x_buf = self.state.upload_scratch("x", x)?;
            let mut out_buf = match self.state.scratch_buf("out", n * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .activation(&mut out_buf, &x_buf, 0)
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, n));
            self.state.return_scratch("x", x_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(out) => Ok(out),
            Err(reason) => {
                self.record_fallback(&format!("activation.silu({reason})"));
                Ok(x.iter().map(|&v| silu(v)).collect())
            }
        }
    }

    pub fn residual_add(&mut self, x: &mut [f32], residual: &[f32], scale: f32) -> Result<(), String> {
        let n = x.len();
        let res = (|| -> Result<Vec<f32>, String> {
            let mut x_buf = self.state.upload_scratch("x", x)?;
            let r_buf = match self.state.upload_scratch("res", residual) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("x", x_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .residual_add(&mut x_buf, &r_buf, scale)
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&x_buf, n));
            self.state.return_scratch("x", x_buf);
            self.state.return_scratch("res", r_buf);
            inner
        })();
        match res {
            Ok(out) => {
                x.copy_from_slice(&out);
                Ok(())
            }
            Err(reason) => {
                self.record_fallback(&format!("residual_add({reason})"));
                for (dst, &r) in x.iter_mut().zip(residual.iter()) {
                    *dst += r * scale;
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_bidirectional(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let cu = [0i32, seq_len as i32];
        let elems = seq_len * n_heads * head_dim;
        let res = (|| -> Result<Vec<f32>, String> {
            let q_buf = self.state.upload_scratch("q", q)?;
            let k_buf = match self.state.upload_scratch("k", k) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("q", q_buf);
                    return Err(e);
                }
            };
            let v_buf = match self.state.upload_scratch("v", v) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("q", q_buf);
                    self.state.return_scratch("k", k_buf);
                    return Err(e);
                }
            };
            let mut out_buf = match self.state.scratch_buf("out", elems * 4) {
                Ok(b) => b,
                Err(e) => {
                    self.state.return_scratch("q", q_buf);
                    self.state.return_scratch("k", k_buf);
                    self.state.return_scratch("v", v_buf);
                    return Err(e);
                }
            };
            let inner = self
                .state
                .stream
                .attn_encoder(
                    &mut out_buf,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    &cu,
                    1,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                    None,
                    None,
                )
                .map_err(|e| format!("{e}"))
                .and_then(|()| self.state.download_scratch(&out_buf, elems));
            self.state.return_scratch("q", q_buf);
            self.state.return_scratch("k", k_buf);
            self.state.return_scratch("v", v_buf);
            self.state.return_scratch("out", out_buf);
            inner
        })();
        match res {
            Ok(out) => Ok(out),
            Err(reason) => {
                self.record_fallback(&format!("attn_encoder({reason})"));
                Ok(multihead_attention(
                    q, k, v, seq_len, n_heads, n_kv_heads, head_dim, None, false,
                ))
            }
        }
    }
}

/// Matrix storage in exact `F32`, `BF16`, or GGML block-quantized `Q8_0` / `Q4_K`.
pub enum WeightMatrix {
    F32 {
        name: String,
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    BF16 {
        name: String,
        rows: usize,
        cols: usize,
        data: Vec<u16>,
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
    pub fn from_bf16_bits(name: &str, data: Vec<u16>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self::BF16 {
            name: name.to_owned(),
            rows,
            cols,
            data,
        }
    }

    /// Builds a `WeightMatrix`, keeping `BF16` or quantizing rows when `cols`
    /// is divisible by the format's block size (otherwise keeps `F32` so small fixtures stay exact).
    pub fn from_f32(name: &str, data: Vec<f32>, rows: usize, cols: usize, quant: WeightQuant) -> Self {
        assert_eq!(data.len(), rows * cols);
        if quant == WeightQuant::BF16 {
            let bits = data.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect();
            return Self::BF16 {
                name: name.to_owned(),
                rows,
                cols,
                data: bits,
            };
        }
        let target = match quant {
            WeightQuant::F32 | WeightQuant::BF16 => None,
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
            Self::F32 { rows, .. } | Self::BF16 { rows, .. } | Self::Quantized { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::BF16 { cols, .. } | Self::Quantized { cols, .. } => *cols,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::F32 { name, .. } | Self::BF16 { name, .. } | Self::Quantized { name, .. } => name,
        }
    }

    pub fn backend_quant_type(&self) -> QuantType {
        match self {
            Self::F32 { .. } => QuantType::F32,
            Self::BF16 { .. } => QuantType::BF16,
            Self::Quantized {
                qtype: QType::Q8_0, ..
            } => QuantType::Q8_0,
            Self::Quantized {
                qtype: QType::Q4K, ..
            } => QuantType::Q4_K,
            Self::Quantized { qtype, .. } => match qtype {
                QType::Q4_0 => QuantType::Q4_0,
                QType::Q4_1 => QuantType::Q4_1,
                QType::Q5_0 => QuantType::Q5_0,
                QType::Q5_1 => QuantType::Q5_1,
                QType::Q2K => QuantType::Q2_K,
                QType::Q3K => QuantType::Q3_K,
                QType::Q5K => QuantType::Q5_K,
                QType::Q6K => QuantType::Q6_K,
                QType::Mxfp4 => QuantType::Mxfp4,
                QType::Nvfp4 => QuantType::NvFp4,
                QType::Q8_0 | QType::Q4K => unreachable!(),
            },
        }
    }

    pub fn raw_bytes(&self) -> &[u8] {
        match self {
            Self::F32 { data, .. } => f32_as_bytes(data),
            Self::BF16 { data, .. } => u16_as_bytes(data),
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
            Self::BF16 { cols, data, .. } => {
                let src = &data[r * cols..(r + 1) * cols];
                for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                    *d = bf16::from_bits(bits).to_f32();
                }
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
        match self {
            Self::F32 { data, .. } => Ok(linear_f32_cpu(x, batch, data, rows, cols, bias)),
            Self::BF16 { data, .. } => {
                let mut out = vec![0.0f32; batch * rows];
                out.par_chunks_mut(rows).enumerate().for_each(|(b, out_row)| {
                    let xb = &x[b * cols..(b + 1) * cols];
                    for (r, o) in out_row.iter_mut().enumerate() {
                        let wr = &data[r * cols..(r + 1) * cols];
                        let mut acc = dot_bf16_f32(wr, xb);
                        if let Some(bs) = bias {
                            acc += bs[r];
                        }
                        *o = acc;
                    }
                });
                Ok(out)
            }
            Self::Quantized { qtype, raw, .. } => {
                let rb = qtype.row_bytes(cols);
                let gid = qtype.ggml_id();
                let row_results: Result<Vec<Vec<f32>>, String> = (0..rows)
                    .into_par_iter()
                    .map(|r| {
                        let wr = crate::compute::dequantize(&raw[r * rb..(r + 1) * rb], gid, cols)?;
                        let bval = bias.map_or(0.0f32, |bs| bs[r]);
                        let mut vals = Vec::with_capacity(batch);
                        for b in 0..batch {
                            let xb = &x[b * cols..(b + 1) * cols];
                            vals.push(bval + dot_f32(xb, &wr));
                        }
                        Ok(vals)
                    })
                    .collect();
                let row_results = row_results?;
                let mut out = vec![0.0f32; batch * rows];
                for (r, vals) in row_results.into_iter().enumerate() {
                    for (b, v) in vals.into_iter().enumerate() {
                        out[b * rows + r] = v;
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Parallel SIMD f32 matrix-vector / matrix-matrix multiply: `out[b, r] = dot(x[b], W[r]) + bias[r]`.
pub fn linear_f32_cpu(
    x: &[f32],
    batch: usize,
    w: &[f32],
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    out.par_chunks_mut(rows).enumerate().for_each(|(b, out_row)| {
        let xb = &x[b * cols..(b + 1) * cols];
        for (r, o) in out_row.iter_mut().enumerate() {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut acc = dot_f32(xb, wr);
            if let Some(bs) = bias {
                acc += bs[r];
            }
            *o = acc;
        }
    });
    out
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

    /// Runs linear projection using the persistent [`BackendSession`] cache key when present.
    pub fn forward_session(
        &self,
        cache_key: &str,
        x: &[f32],
        batch: usize,
        session: Option<&mut BackendSession<'_>>,
    ) -> Result<Vec<f32>, String> {
        match session {
            Some(s) => s.linear(cache_key, self, x, batch),
            None => self.forward(x, batch),
        }
    }
}

/// Runtime-dispatched SIMD dot product (`AVX2+FMA` on x86_64, `NEON` on aarch64, unrolled scalar fallback).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature check above confirms AVX2 + FMA.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if crate::cpu_kernels::neon() {
            // SAFETY: runtime check confirms NEON.
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    crate::compute::dot(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let av = _mm256_loadu_ps(a.as_ptr().add(i));
        let bv = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(av, bv, acc0);
        i += 8;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let v = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(v);
    let s1 = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s1);
    let mut total = _mm_cvtss_f32(_mm_add_ss(s1, shuf2));
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let a0 = vld1q_f32(a.as_ptr().add(i));
        let b0 = vld1q_f32(b.as_ptr().add(i));
        acc0 = vfmaq_f32(acc0, a0, b0);
        let a1 = vld1q_f32(a.as_ptr().add(i + 4));
        let b1 = vld1q_f32(b.as_ptr().add(i + 4));
        acc1 = vfmaq_f32(acc1, a1, b1);
        i += 8;
    }
    while i + 4 <= n {
        let av = vld1q_f32(a.as_ptr().add(i));
        let bv = vld1q_f32(b.as_ptr().add(i));
        acc0 = vfmaq_f32(acc0, av, bv);
        i += 4;
    }
    let mut total = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

/// SIMD dot product between a `BF16` row (`u16` bits) and an `f32` activation vector.
#[inline]
pub fn dot_bf16_f32(w_bf16: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bf16.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature check above confirms AVX2 + FMA.
            return unsafe { dot_bf16_f32_avx2(w_bf16, x) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if crate::cpu_kernels::neon() {
            // SAFETY: runtime check confirms NEON.
            return unsafe { dot_bf16_f32_neon(w_bf16, x) };
        }
    }
    let mut acc = 0.0f32;
    for (&bits, &xv) in w_bf16.iter().zip(x.iter()) {
        acc += f32::from_bits(u32::from(bits) << 16) * xv;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_f32_avx2(w_bf16: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(w_bf16.as_ptr().add(i).cast());
        let w32 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        acc = _mm256_fmadd_ps(w32, xv, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let v = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(v);
    let s1 = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s1);
    let mut total = _mm_cvtss_f32(_mm_add_ss(s1, shuf2));
    while i < n {
        total += f32::from_bits(u32::from(*w_bf16.get_unchecked(i)) << 16) * *x.get_unchecked(i);
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_f32_neon(w_bf16: &[u16], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let h = vld1_u16(w_bf16.as_ptr().add(i));
        let w32 = vreinterpretq_f32_u32(vshll_n_u16(h, 16));
        let xv = vld1q_f32(x.as_ptr().add(i));
        acc = vfmaq_f32(acc, w32, xv);
        i += 4;
    }
    let mut total = vaddvq_f32(acc);
    while i < n {
        total += f32::from_bits(u32::from(*w_bf16.get_unchecked(i)) << 16) * *x.get_unchecked(i);
        i += 1;
    }
    total
}

#[inline]
pub fn f32_as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
pub fn u16_as_bytes(slice: &[u16]) -> &[u8] {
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
        let mean_sq = dot_f32(src, src) / (dim as f32);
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
#[allow(clippy::too_many_arguments)]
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

/// Applies split-half (NeoX) rotary embeddings matching Hugging Face `Qwen3Model`.
pub fn apply_neox_rope(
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
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                x[base + i] = x0 * c[i] - x1 * sn[i];
                x[base + i + half] = x1 * c[i] + x0 * sn[i];
            }
        }
    }
}

/// Streaming online-softmax multi-head scaled dot-product attention (`O(head_dim)` memory per
/// query — never allocates the `O(seq_len^2)` attention matrix or an `O(seq_len)` score buffer).
/// Parallelized with Rayon and accelerated via SIMD [`dot_f32`].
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
            let k_limit = if causal { qi + 1 } else { seq_len };
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_vec = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                let dst = &mut out_tok[h * head_dim..(h + 1) * head_dim];
                dst.fill(0.0);

                // Online softmax recurrence: maintains running max `m` and normalizer `l`.
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for ki in 0..k_limit {
                    if valid_mask.is_some_and(|mask| !mask[ki]) {
                        continue;
                    }
                    let k_vec = &k[(ki * n_kv_heads + kvh) * head_dim..(ki * n_kv_heads + kvh + 1) * head_dim];
                    let score = dot_f32(q_vec, k_vec) * scale;
                    let v_vec = &v[(ki * n_kv_heads + kvh) * head_dim..(ki * n_kv_heads + kvh + 1) * head_dim];
                    if score > m {
                        let alpha = if m.is_finite() { (m - score).exp() } else { 0.0 };
                        l = l * alpha + 1.0;
                        m = score;
                        for (d, &vv) in dst.iter_mut().zip(v_vec.iter()) {
                            *d = *d * alpha + vv;
                        }
                    } else {
                        let p = (score - m).exp();
                        l += p;
                        for (d, &vv) in dst.iter_mut().zip(v_vec.iter()) {
                            *d += p * vv;
                        }
                    }
                }
                if l > 0.0 {
                    let inv = 1.0 / l;
                    for d in dst.iter_mut() {
                        *d *= inv;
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
    fn bf16_q8_0_and_q4k_linear_approximate_f32_reference() {
        let rows = 8;
        let cols = 256;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.173).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.091).cos()).collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.01).collect();

        let f32_w = WeightMatrix::from_f32("w", data.clone(), rows, cols, WeightQuant::F32);
        let bf16_w = WeightMatrix::from_f32("w", data.clone(), rows, cols, WeightQuant::BF16);
        let q8_w = WeightMatrix::from_f32("w", data.clone(), rows, cols, WeightQuant::Q8_0);
        let q4_w = WeightMatrix::from_f32("w", data, rows, cols, WeightQuant::Q4K);

        let y_f32 = f32_w.linear_cpu(&x, 1, Some(&bias)).unwrap();
        let y_bf16 = bf16_w.linear_cpu(&x, 1, Some(&bias)).unwrap();
        let y_q8 = q8_w.linear_cpu(&x, 1, Some(&bias)).unwrap();
        let y_q4 = q4_w.linear_cpu(&x, 1, Some(&bias)).unwrap();

        let max_err = |b: &[f32]| {
            y_f32
                .iter()
                .zip(b.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(max_err(&y_bf16) < 0.05, "BF16 max abs err too large: {}", max_err(&y_bf16));
        assert!(max_err(&y_q8) < 0.05, "Q8_0 max abs err too large: {}", max_err(&y_q8));
        assert!(max_err(&y_q4) < 0.5, "Q4_K max abs err too large: {}", max_err(&y_q4));
    }

    #[test]
    fn online_softmax_attention_matches_naive_two_pass() {
        let seq = 17;
        let heads = 4;
        let kv_heads = 2;
        let dim = 12;
        let q: Vec<f32> = (0..seq * heads * dim).map(|i| (i as f32 * 0.13).sin()).collect();
        let k: Vec<f32> = (0..seq * kv_heads * dim).map(|i| (i as f32 * 0.19).cos()).collect();
        let v: Vec<f32> = (0..seq * kv_heads * dim).map(|i| (i as f32 * 0.07).sin() * 2.0).collect();

        let fast = multihead_attention(&q, &k, &v, seq, heads, kv_heads, dim, None, false);

        // Two-pass naive reference
        let scale = 1.0 / (dim as f32).sqrt();
        let mut naive = vec![0.0f32; seq * heads * dim];
        for qi in 0..seq {
            for h in 0..heads {
                let kh = h / (heads / kv_heads);
                let qv = &q[(qi * heads + h) * dim..(qi * heads + h + 1) * dim];
                let mut s = vec![0.0f32; seq];
                let mut m = f32::NEG_INFINITY;
                for ki in 0..seq {
                    let kv = &k[(ki * kv_heads + kh) * dim..(ki * kv_heads + kh + 1) * dim];
                    let sc: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    s[ki] = sc;
                    m = m.max(sc);
                }
                let exps: Vec<f32> = s.iter().map(|&x| (x - m).exp()).collect();
                let denom: f32 = exps.iter().sum();
                let dst = &mut naive[(qi * heads + h) * dim..(qi * heads + h + 1) * dim];
                for ki in 0..seq {
                    let w = exps[ki] / denom;
                    let vv = &v[(ki * kv_heads + kh) * dim..(ki * kv_heads + kh + 1) * dim];
                    for d in 0..dim {
                        dst[d] += w * vv[d];
                    }
                }
            }
        }
        let max_diff = fast
            .iter()
            .zip(naive.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "online softmax attention mismatch: {max_diff}");
    }
}
