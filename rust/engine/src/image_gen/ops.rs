//! Reference CPU tensor operations (SIMD + Rayon, online-softmax attention) and persistent
//! device-resident `Backend`-trait execution state:
//! - Uploads each weight, norm vector, pad token, and RoPE table ONCE per pipeline.
//! - Reuses a single `Stream` and exact-size scratch `DeviceBuffer`s across layers and steps.
//! - Keeps activations resident on the device across entire forward passes (constant uploads/downloads
//!   per step, independent of layer count).
//! - Allows dropping host copies of weights once resident on a non-host-sharing device.
//! - Frees every device allocation cleanly on `Drop` (or `release_prefix`).
//! - Falls back to CPU per op only if the active backend lacks that primitive, reporting it explicitly.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use fllm_checkpoint::{quantize_row, QType};
use half::{bf16, f16};
use rayon::prelude::*;

use crate::backend::{Backend, BackendError, DeviceBuffer, DeviceWeight, NormThen, QuantType, RopeParams, Stream};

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

/// Factor between the activations and what a half precision kernel sees, see [`BackendSession::linear_half_range_dev`]: values up to 4 million fit,
/// and values are rounded more coarsely than FP16 does anyway only below 0.004.
const HALF_RANGE: f32 = 64.0;

/// Weight formats whose GPU kernels convert the activations to FP16 (BF16 weights keep the exponent range of FP32; `F16` is also what a
/// BF16 weight becomes on a card without BF16 tensor cores).
fn runs_in_half_precision(quant: QuantType) -> bool {
    !matches!(quant, QuantType::F32 | QuantType::BF16)
}

/// The format that holds most of the weights of `linears`. A GGUF file keeps its own format whatever was `requested`; matrices left in
/// FP32 (row length no multiple of the block) do not count.
pub(super) fn weight_format(linears: &[&Linear], requested: WeightQuant) -> String {
    let mut sizes: Vec<(QuantType, usize)> = Vec::new();
    for w in linears.iter().map(|l| &l.weight).filter(|w| w.qtype != QuantType::F32) {
        match sizes.iter_mut().find(|(q, _)| *q == w.qtype) {
            Some((_, n)) => *n += w.rows * w.cols,
            None => sizes.push((w.qtype, w.rows * w.cols)),
        }
    }
    match sizes.into_iter().max_by_key(|(_, n)| *n) {
        Some((q, _)) => format!("{q:?}").to_ascii_lowercase(),
        None => requested.as_str().to_owned(),
    }
}

/// Quantizes a row-major matrix on all cores; `read(from, out)` gives the values from index `from` on. Rows are independent, so the bytes do not depend on
/// the number of threads.
fn quantize_rows(qt: QType, rows: usize, cols: usize, read: impl Fn(usize, &mut [f32]) + Sync) -> Vec<u8> {
    const ROWS_PER_TASK: usize = 16;
    let row_bytes = qt.row_bytes(cols);
    let mut raw = vec![0u8; rows * row_bytes];
    raw.par_chunks_mut(row_bytes * ROWS_PER_TASK).enumerate().for_each_init(
        || (vec![0.0f32; cols], Vec::with_capacity(row_bytes)),
        |(row, bytes), (task, out)| {
            for (r, out) in out.chunks_exact_mut(row_bytes).enumerate() {
                read((task * ROWS_PER_TASK + r) * cols, row);
                bytes.clear();
                quantize_row(qt, row, bytes);
                out.copy_from_slice(bytes);
            }
        },
    );
    raw
}

type RopeTablePair = (Arc<Vec<f32>>, Arc<Vec<f32>>);

/// Persistent device state owned by a loaded pipeline so weights, norm vectors, pad tokens,
/// and RoPE tables are uploaded once, a single stream and scratch buffers are reused across
/// steps/requests, unused scratch/RoPE entries are pruned after every request (even on error),
/// and every device allocation is freed cleanly on drop.
pub struct DeviceState {
    backend: Arc<dyn Backend>,
    device_label: String,
    stream: Box<dyn Stream>,
    weights: HashMap<String, DeviceWeight>,
    vectors: HashMap<String, DeviceBuffer>,
    rope_tables: HashMap<String, (RopeTablePair, u64)>,
    /// One reusable allocation per slot (`existing.capacity >= need` returns a view with `size = need`;
    /// smaller buffers are freed *before* allocating the larger replacement).
    scratch: HashMap<&'static str, (DeviceBuffer, u64)>,
    request_gen: u64,
    /// Every buffer of [`Self::alloc_exact`] that was not released yet.
    live: RefCell<HashMap<u64, DeviceBuffer>>,
}

fn restore_buf_capacity(buf: &mut DeviceBuffer) {
    let cap = buf.capacity.max(buf.size);
    buf.capacity = cap;
    buf.size = cap;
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
            vectors: HashMap::new(),
            rope_tables: HashMap::new(),
            scratch: HashMap::new(),
            request_gen: 0,
            live: RefCell::default(),
        })
    }

    /// Marks the start of a new generation request so scratch/RoPE entries not touched by
    /// this request can be reclaimed by [`Self::end_request`].
    pub fn begin_request(&mut self) {
        self.request_gen = self.request_gen.wrapping_add(1);
    }

    /// Frees every scratch buffer and RoPE table not used during the current request.
    /// Safe to call on both `Ok` and `Err` exit paths. Returns `(scratch_freed, rope_freed)`.
    pub fn end_request(&mut self) -> (usize, usize) {
        let cur = self.request_gen;
        let stale_keys: Vec<&'static str> = self
            .scratch
            .iter()
            .filter(|(_, (_, g))| *g != cur)
            .map(|(k, _)| *k)
            .collect();
        let mut scratch_freed = 0usize;
        for k in stale_keys {
            if let Some((mut buf, _)) = self.scratch.remove(k) {
                restore_buf_capacity(&mut buf);
                self.release(buf);
                scratch_freed += 1;
            }
        }
        let rope_before = self.rope_tables.len();
        self.rope_tables.retain(|_, (_, g)| *g == cur);
        let rope_freed = rope_before - self.rope_tables.len();
        (scratch_freed, rope_freed)
    }

    pub fn scratch_count(&self) -> usize {
        self.scratch.len()
    }

    pub fn rope_table_count(&self) -> usize {
        self.rope_tables.len()
    }

    /// Total bytes currently held by this `DeviceState` (weights + biases + vectors + scratch).
    pub fn allocated_bytes(&self) -> u64 {
        let w_bytes: u64 = self
            .weights
            .values()
            .map(|w| {
                let b = w.buffer.capacity.max(w.buffer.size) as u64;
                let bi = w
                    .bias
                    .as_ref()
                    .map_or(0, |x| x.capacity.max(x.size) as u64);
                b.saturating_add(bi)
            })
            .sum();
        let v_bytes: u64 = self
            .vectors
            .values()
            .map(|b| b.capacity.max(b.size) as u64)
            .sum();
        let s_bytes: u64 = self
            .scratch
            .values()
            .map(|(b, _)| b.capacity.max(b.size) as u64)
            .sum();
        w_bytes.saturating_add(v_bytes).saturating_add(s_bytes)
    }

    pub fn matches(&self, backend: &Arc<dyn Backend>, device_label: &str) -> bool {
        self.device_label == device_label && Arc::ptr_eq(&self.backend, backend)
    }

    pub fn shares_host_memory(&self) -> bool {
        self.backend.shares_host_memory()
    }

    pub fn alloc_exact(&self, bytes: usize) -> Result<DeviceBuffer, String> {
        let buf = self
            .backend
            .allocate_buffer(bytes.max(4))
            .map_err(|e| format!("alloc({bytes}): {e}"))?;
        self.live.borrow_mut().insert(buf.id, buf.clone());
        Ok(buf)
    }

    /// Every buffer goes back to the backend through here.
    fn release(&self, buf: DeviceBuffer) {
        self.live.borrow_mut().remove(&buf.id);
        let _ = self.backend.free_buffer(buf);
    }

    /// Frees the buffers that a failed request had in its hands: an error in the middle of a step returns past the code that gives
    /// them back. Call it when no buffer of a request is in use. Returns their number.
    pub fn reclaim_lost(&mut self) -> usize {
        let kept: HashSet<u64> = self.vectors.values().chain(self.scratch.values().map(|(b, _)| b)).map(|b| b.id).collect();
        let lost: Vec<DeviceBuffer> = self.live.borrow().values().filter(|b| !kept.contains(&b.id)).cloned().collect();
        let count = lost.len();
        for buf in lost {
            self.release(buf);
        }
        count
    }

    pub fn free_buf(&self, mut buf: DeviceBuffer) {
        restore_buf_capacity(&mut buf);
        self.release(buf);
    }

    fn scratch_buf(&mut self, slot: &'static str, bytes: usize) -> Result<DeviceBuffer, String> {
        let need = bytes.max(4);
        if let Some((mut existing, _)) = self.scratch.remove(slot) {
            let cap = existing.capacity.max(existing.size);
            if cap >= need {
                // Keep exact logical size so CUDA kernels deriving batch from `buf.size` stay exact.
                existing.capacity = cap;
                existing.size = need;
                return Ok(existing);
            }
            // Free the undersized buffer *before* allocating the larger replacement so both never coexist.
            existing.capacity = cap;
            existing.size = cap;
            self.release(existing);
        }
        self.alloc_exact(need)
    }

    fn return_scratch(&mut self, slot: &'static str, mut buf: DeviceBuffer) {
        restore_buf_capacity(&mut buf);
        let g = self.request_gen;
        if let Some((prev, _)) = self.scratch.get(slot) {
            if prev.capacity.max(prev.size) > buf.capacity.max(buf.size) {
                self.release(buf);
                return;
            }
        }
        if let Some((mut prev, _)) = self.scratch.insert(slot, (buf, g)) {
            restore_buf_capacity(&mut prev);
            self.release(prev);
        }
    }

    fn free_device_weight(&self, mut w: DeviceWeight) {
        if let Some(mut b) = w.bias {
            restore_buf_capacity(&mut b);
            self.release(b);
        }
        restore_buf_capacity(&mut w.buffer);
        self.release(w.buffer);
    }

    /// Frees every cached weight, vector, and RoPE table whose key starts with `prefix`.
    pub fn release_prefix(&mut self, prefix: &str) -> usize {
        let mut freed = 0usize;
        let wkeys: Vec<String> = self
            .weights
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        for k in wkeys {
            if let Some(w) = self.weights.remove(&k) {
                self.free_device_weight(w);
                freed += 1;
            }
        }
        let vkeys: Vec<String> = self
            .vectors
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        for k in vkeys {
            if let Some(mut b) = self.vectors.remove(&k) {
                restore_buf_capacity(&mut b);
                self.release(b);
                freed += 1;
            }
        }
        self.rope_tables.retain(|k, _| !k.starts_with(prefix));
        freed
    }

    /// Frees every cached scratch buffer whose slot name starts with `prefix`.
    pub fn release_scratch_prefix(&mut self, prefix: &str) -> usize {
        let keys: Vec<&'static str> = self
            .scratch
            .keys()
            .filter(|slot| slot.starts_with(prefix))
            .copied()
            .collect();
        let mut freed = 0usize;
        for k in keys {
            if let Some((mut buf, _)) = self.scratch.remove(k) {
                restore_buf_capacity(&mut buf);
                self.release(buf);
                freed += 1;
            }
        }
        if prefix.starts_with("vae") || prefix.is_empty() {
            self.backend.release_conv_scratch();
        }
        freed
    }

    /// Frees all scratch buffers and conv2d `im2col` scratch immediately.
    pub fn release_all_scratch(&mut self) -> usize {
        self.release_scratch_prefix("")
    }

    pub fn cached_weight_count(&self) -> usize {
        self.weights.len()
    }

    pub fn cached_vector_count(&self) -> usize {
        self.vectors.len()
    }

    pub fn has_weight(&self, key: &str) -> bool {
        self.weights.contains_key(key)
    }

    pub fn has_vector(&self, key: &str) -> bool {
        self.vectors.contains_key(key)
    }

    /// Uploads a weight that only matrix products read, once.
    fn ensure_weight(
        &mut self,
        cache_key: &str,
        raw_bytes: &[u8],
        qtype: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<(), String> {
        if !self.weights.contains_key(cache_key) {
            let uploaded = self.backend.upload_linear_weight(cache_key, raw_bytes, qtype, rows, cols, bias);
            self.keep_weight(cache_key, uploaded)?;
        }
        Ok(())
    }

    /// Uploads an embedding table, once. Its rows are read one by one, which needs the plain layout of the format.
    fn ensure_embedding(&mut self, cache_key: &str, raw_bytes: &[u8], qtype: QuantType, rows: usize, cols: usize) -> Result<(), String> {
        if !self.weights.contains_key(cache_key) {
            // (`upload_weight` may repack for products, and then no row can be read)
            let uploaded = self.backend.upload_embedding_weight(cache_key, raw_bytes, qtype, rows, cols, None);
            self.keep_weight(cache_key, uploaded)?;
        }
        Ok(())
    }

    fn keep_weight(&mut self, cache_key: &str, uploaded: Result<DeviceWeight, BackendError>) -> Result<(), String> {
        let weight = uploaded.map_err(|e| format!("upload_weight({cache_key}): {e}"))?;
        self.weights.insert(cache_key.to_owned(), weight);
        Ok(())
    }

    fn ensure_vector(&mut self, cache_key: &str, data: &[f32]) -> Result<(), String> {
        if self.vectors.contains_key(cache_key) {
            return Ok(());
        }
        let mut buf = self.alloc_exact(data.len() * 4)?;
        if let Err(e) = self.stream.upload(&mut buf, f32_as_bytes(data)) {
            self.release(buf);
            return Err(format!("upload_vector({cache_key}): {e}"));
        }
        self.vectors.insert(cache_key.to_owned(), buf);
        Ok(())
    }

    fn ensure_rope_tables(
        &mut self,
        cache_key: &str,
        cos: &[f32],
        sin: &[f32],
    ) -> (Arc<Vec<f32>>, Arc<Vec<f32>>) {
        let g = self.request_gen;
        if let Some((pair, gen)) = self.rope_tables.get_mut(cache_key) {
            *gen = g;
            return (Arc::clone(&pair.0), Arc::clone(&pair.1));
        }
        let pair = (Arc::new(cos.to_vec()), Arc::new(sin.to_vec()));
        self.rope_tables.insert(
            cache_key.to_owned(),
            ((Arc::clone(&pair.0), Arc::clone(&pair.1)), g),
        );
        pair
    }
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        self.backend.release_conv_scratch();
        self.reclaim_lost();
        let weights: Vec<DeviceWeight> = self.weights.drain().map(|(_, w)| w).collect();
        for w in weights {
            self.free_device_weight(w);
        }
        let vecs: Vec<DeviceBuffer> = self.vectors.drain().map(|(_, b)| b).collect();
        for mut b in vecs {
            restore_buf_capacity(&mut b);
            self.release(b);
        }
        let bufs: Vec<DeviceBuffer> = self.scratch.drain().map(|(_, (b, _))| b).collect();
        for mut b in bufs {
            restore_buf_capacity(&mut b);
            self.release(b);
        }
    }
}

/// The norm at the start of a block step.
#[derive(Clone, Copy)]
pub enum BlockNorm<'a> {
    /// RMS norm with a weight vector, cached on the device under `key`.
    Rms { key: &'a str, weight: &'a [f32] },
    /// LayerNorm without weights; `ones_key` names the vector of ones for backends that need one.
    Layer { ones_key: &'a str },
}

/// `len` values of `buf` from `at` on, without a copy.
fn column_vector(buf: &DeviceBuffer, at: usize, len: usize) -> Result<DeviceBuffer, String> {
    buf.slice(at * 4, len * 4).map_err(|e| e.to_string())
}

/// Borrowed execution session backed by a persistent [`DeviceState`].
/// Provides device-resident tensor operations that avoid host↔device round trips.
pub struct BackendSession<'a> {
    state: &'a mut DeviceState,
    tracker: &'a Mutex<DeviceTracker>,
    pass_through: bool,
}

impl<'a> BackendSession<'a> {
    pub fn new(state: &'a mut DeviceState, tracker: &'a Mutex<DeviceTracker>) -> Self {
        Self { state, tracker, pass_through: false }
    }

    /// Text encoders give every layer back as soon as it has run ([`Self::layer_done`]), so that the image model can stay on the device beside them.
    pub fn set_pass_through(&mut self, on: bool) {
        self.pass_through = on;
    }

    /// The weights under `prefix` are not needed again for this prompt.
    pub fn layer_done(&mut self, prefix: &str) -> Result<(), String> {
        if self.pass_through {
            // the kernels that read them may still be queued
            self.state.stream.synchronize().map_err(|e| format!("{prefix}: {e}"))?;
            self.state.release_prefix(prefix);
        }
        Ok(())
    }

    pub fn shares_host_memory(&self) -> bool {
        self.state.shares_host_memory()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.state.allocated_bytes()
    }

    pub fn release_prefix(&mut self, prefix: &str) -> usize {
        self.state.release_prefix(prefix)
    }

    pub fn release_scratch_prefix(&mut self, prefix: &str) -> usize {
        self.state.release_scratch_prefix(prefix)
    }

    pub fn release_all_scratch(&mut self) -> usize {
        self.state.release_all_scratch()
    }

    /// Bytes that are free on the device of this session now; `None` for backends whose largest buffer is far smaller than their memory.
    pub fn free_bytes_for_large_buffers(&self) -> Option<u64> {
        if !self.state.stream.supports_block_fusions() {
            return None;
        }
        let label = self.tracker.lock().ok()?.device_label.clone();
        super::device_free_bytes_for_label(&label)
    }

    pub fn record_fallback(&self, op: &str) {
        if let Ok(mut tr) = self.tracker.lock() {
            tr.record_cpu_fallback(op);
        }
    }

    pub fn alloc_buf(&mut self, elems: usize) -> Result<DeviceBuffer, String> {
        self.state.alloc_exact(elems * 4)
    }

    pub fn free_buf(&mut self, buf: DeviceBuffer) {
        self.state.free_buf(buf);
    }

    pub fn scratch_buf(&mut self, slot: &'static str, elems: usize) -> Result<DeviceBuffer, String> {
        self.state.scratch_buf(slot, elems * 4)
    }

    pub fn return_scratch(&mut self, slot: &'static str, buf: DeviceBuffer) {
        self.state.return_scratch(slot, buf);
    }

    /// Uploads a host `f32` slice into a newly allocated device buffer (use once per stage input).
    pub fn upload_new(&mut self, data: &[f32]) -> Result<DeviceBuffer, String> {
        let mut buf = self.state.alloc_exact(data.len() * 4)?;
        if let Err(e) = self.state.stream.upload(&mut buf, f32_as_bytes(data)) {
            self.state.free_buf(buf);
            return Err(format!("upload: {e}"));
        }
        Ok(buf)
    }

    pub fn zero_dev(&mut self, buf: &mut DeviceBuffer) -> Result<(), String> {
        if self.state.stream.zero_buffer(buf).is_ok() {
            return Ok(());
        }
        self.upload_f32(buf, &vec![0.0; buf.size / 4])
    }

    /// Uploads a host `f32` slice into an existing device buffer.
    pub fn upload_f32(&mut self, dst: &mut DeviceBuffer, data: &[f32]) -> Result<(), String> {
        self.state
            .stream
            .upload(dst, f32_as_bytes(data))
            .map_err(|e| format!("upload: {e}"))
    }

    /// Downloads `elems` floats from a device buffer to host (use once per stage output).
    pub fn download_f32(&mut self, buf: &DeviceBuffer, elems: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; elems];
        self.state
            .stream
            .download(f32_as_bytes_mut(&mut out), buf)
            .map_err(|e| format!("download: {e}"))?;
        Ok(out)
    }

    /// Ensures a static weight vector (norm weight, conv weight/bias, pad token, ones) is uploaded once.
    pub fn ensure_vec(&mut self, key: &str, data: &[f32]) -> Result<(), String> {
        self.state.ensure_vector(key, data)
    }

    /// [`Self::ensure_vec`] under the name `key` for a changed version of the weight `base`, which leaves the device: both are never held together.
    pub fn ensure_vec_instead_of(&mut self, base: &str, key: &str, data: &[f32]) -> Result<(), String> {
        if !self.state.vectors.contains_key(key) {
            if let Some(mut old) = self.state.vectors.remove(base) {
                restore_buf_capacity(&mut old);
                self.state.release(old);
            }
        }
        self.state.ensure_vector(key, data)
    }

    /// Ensures a static `Linear` weight is uploaded once (works even if host bytes were already dropped).
    pub fn ensure_linear(&mut self, key: &str, linear: &Linear) -> Result<(), String> {
        if self.state.has_weight(key) {
            return Ok(());
        }
        let rows = linear.weight.rows();
        let cols = linear.weight.cols();
        let qtype = linear.weight.backend_quant_type();
        linear.weight.with_raw_bytes(|bytes| {
            self.state
                .ensure_weight(key, bytes, qtype, rows, cols, linear.bias.as_deref())
        })?
    }

    /// Ensures an embedding table weight is uploaded once.
    pub fn ensure_weight_matrix(&mut self, key: &str, mat: &WeightMatrix) -> Result<(), String> {
        if self.state.has_weight(key) {
            return Ok(());
        }
        let rows = mat.rows();
        let cols = mat.cols();
        let qtype = mat.backend_quant_type();
        mat.with_raw_bytes(|bytes| self.state.ensure_embedding(key, bytes, qtype, rows, cols))?
    }

    /// Uploads a raw `f32` matrix `[rows, cols]` once into the persistent weight cache and runs
    /// `out = x @ W^T` on the device stream. Records a CPU fallback if the backend lacks the op.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_f32_weight_and_linear_dev(
        &mut self,
        key: &str,
        data: &[f32],
        rows: usize,
        cols: usize,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        if !self.state.has_weight(key) {
            self.state
                .ensure_weight(key, f32_as_bytes(data), QuantType::F32, rows, cols, None)?;
        }
        let dw = self.state.weights.get(key).unwrap();
        match self.state.stream.quantized_linear(out, x, dw, None) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("lora_linear({e})"));
                let x_host = self.download_f32(x, batch * cols)?;
                let y_host = linear_f32_cpu(&x_host, batch, data, rows, cols, None);
                self.upload_f32(out, &y_host)
            }
        }
    }

    pub fn ensure_rope_tables(
        &mut self,
        key: &str,
        cos: &[f32],
        sin: &[f32],
    ) -> (Arc<Vec<f32>>, Arc<Vec<f32>>) {
        self.state.ensure_rope_tables(key, cos, sin)
    }

    /// Device-resident embedding lookup (zero float activation upload).
    pub fn embedding_lookup_dev(
        &mut self,
        weight_key: &str,
        table: &WeightMatrix,
        ids: &[u32],
    ) -> Result<DeviceBuffer, String> {
        let hidden = table.cols();
        let ids_i64: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
        self.ensure_weight_matrix(weight_key, table)?;
        let mut out_buf = self.alloc_buf(ids.len() * hidden)?;
        let dw = self.state.weights.get(weight_key).unwrap();
        let res = self
            .state
            .stream
            .embedding_lookup(&mut out_buf, &ids_i64, dw);
        match res {
            Ok(()) => Ok(out_buf),
            Err(e) => {
                self.record_fallback(&format!("embedding_lookup({e})"));
                let mut host = vec![0.0f32; ids.len() * hidden];
                for (t, &id) in ids.iter().enumerate() {
                    table.row_f32(id as usize, &mut host[t * hidden..(t + 1) * hidden])?;
                }
                self.state
                    .stream
                    .upload(&mut out_buf, f32_as_bytes(&host))
                    .map_err(|ue| format!("embedding_lookup fallback upload: {ue}"))?;
                Ok(out_buf)
            }
        }
    }

    /// Device-resident linear projection: `out = x * W^T + b`.
    pub fn linear_dev(
        &mut self,
        weight_key: &str,
        linear: &Linear,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_linear(weight_key, linear)?;
        let dw = self.state.weights.get(weight_key).unwrap();
        let half_done =
            runs_in_half_precision(dw.quant_type) && self.linear_half_range_dev(weight_key, x, batch, out)?;
        if !half_done {
            let dw = self.state.weights.get(weight_key).unwrap();
            match self
                .state
                .stream
                .quantized_linear(out, x, dw, dw.bias.as_ref())
            {
                Ok(()) => {}
                Err(e) => {
                    self.record_fallback(&format!("quantized_linear({e})"));
                    let x_host = self.download_f32(x, batch * linear.weight.cols())?;
                    let y_host = linear.weight.linear_cpu(&x_host, batch, linear.bias.as_deref())?;
                    self.state
                        .stream
                        .upload(out, f32_as_bytes(&y_host))
                        .map_err(|ue| format!("upload fallback: {ue}"))?;
                }
            }
        }
        if let Some(ls) = super::lora::current_loras() {
            if ls.adapters_for(linear.weight.name()).is_some() {
                ls.apply_dev(linear.weight.name(), x, batch, out, self)?;
            }
        }
        Ok(())
    }

    /// `out = x * W^T + b` for weights whose fast GPU kernels take and return FP16 activations: the values of a diffusion transformer leave
    /// that range (above 65504 they become infinite and the picture black). The product is linear, so it is computed on `x / HALF_RANGE`
    /// and multiplied back in FP32; a power of two costs no precision. `false`: the backend lacks an operation, nothing was computed.
    fn linear_half_range_dev(
        &mut self,
        weight_key: &str,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
    ) -> Result<bool, String> {
        {
            let state = &mut *self.state;
            let dw = &state.weights[weight_key];
            match state.stream.linear_half_scaled(
                out,
                x,
                dw,
                dw.bias.as_ref(),
                1.0 / HALF_RANGE,
                HALF_RANGE,
            ) {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                Err(BackendError::UnsupportedOperation(_) | BackendError::UnsupportedQuant(_)) => {}
                Err(e) => return Err(format!("linear {weight_key}: {e}")),
            }
        }
        let dw = self.state.weights.get(weight_key).unwrap();
        let (rows, cols) = (dw.rows, dw.cols);
        // `adaln_modulate` multiplies by 1 + scale
        let down_key = format!("half_range.down.{cols}");
        let up_key = format!("half_range.up.{rows}");
        self.ensure_vec(&down_key, &vec![1.0 / HALF_RANGE - 1.0; cols])?;
        self.ensure_vec(&up_key, &vec![HALF_RANGE - 1.0; rows])?;
        let mut small = self.scratch_buf("half_range.x", batch * cols)?;
        let state = &mut *self.state;
        let dw = &state.weights[weight_key];
        let res = (|| {
            state.stream.adaln_modulate(&mut small, x, &state.vectors[&down_key], batch, cols)?;
            state.stream.quantized_linear(out, &small, dw, None)?;
            let product = out.clone();
            state.stream.adaln_modulate(out, &product, &state.vectors[&up_key], batch, rows)?;
            match &dw.bias {
                Some(bias) => state.stream.row_add_broadcast(out, bias, batch, rows),
                None => Ok(()),
            }
        })();
        self.return_scratch("half_range.x", small);
        match res {
            Ok(()) => Ok(true),
            Err(BackendError::UnsupportedOperation(_) | BackendError::UnsupportedQuant(_)) => Ok(false),
            Err(e) => Err(format!("linear {weight_key}: {e}")),
        }
    }

    /// Runs multiple linear projections sharing the exact same input buffer `x` (`batch x cols`).
    /// When the projections run in half-precision quantized kernels (`Q4_K`/`Q8_0`), `x / HALF_RANGE`
    /// is computed ONCE instead of once per projection (eliminating 2 extra conversions for Q/K/V
    /// and 1 extra conversion for gate/up).
    pub fn linear_group_dev(
        &mut self,
        x: &DeviceBuffer,
        batch: usize,
        projs: &mut [(&str, &Linear, &mut DeviceBuffer)],
    ) -> Result<(), String> {
        if projs.is_empty() {
            return Ok(());
        }
        if projs.len() == 1 {
            let (k, lin, out) = &mut projs[0];
            return self.linear_dev(k, lin, x, batch, out);
        }
        for (k, lin, _) in projs.iter() {
            self.ensure_linear(k, lin)?;
        }
        let cols = projs[0].1.weight.cols();
        let all_half = projs.iter().all(|(k, lin, _)| {
            lin.weight.cols() == cols
                && self
                    .state
                    .weights
                    .get(*k)
                    .is_some_and(|dw| runs_in_half_precision(dw.quant_type))
        });
        if all_half {
            let mut done = 0usize;
            let mut failed: Option<String> = None;
            {
                let state = &mut *self.state;
                for (k, _, out) in projs.iter_mut() {
                    let dw = &state.weights[*k];
                    match state.stream.linear_half_scaled(
                        out,
                        x,
                        dw,
                        dw.bias.as_ref(),
                        1.0 / HALF_RANGE,
                        HALF_RANGE,
                    ) {
                        Ok(true) => done += 1,
                        Ok(false)
                        | Err(BackendError::UnsupportedOperation(_) | BackendError::UnsupportedQuant(_)) => {
                            break;
                        }
                        Err(e) => {
                            failed = Some(format!("linear {k}: {e}"));
                            break;
                        }
                    }
                }
            }
            if let Some(err) = failed {
                return Err(err);
            }
            if done == projs.len() {
                if let Some(ls) = super::lora::current_loras() {
                    if projs.iter().any(|(_, lin, _)| ls.adapters_for(lin.weight.name()).is_some()) {
                        for (_, lin, out) in projs.iter_mut() {
                            ls.apply_dev(lin.weight.name(), x, batch, out, self)?;
                        }
                    }
                }
                return Ok(());
            }
            // If an earlier projection succeeded and a later one declined, apply LoRA to the
            // completed prefix and finish the rest individually.
            if done > 0 {
                if let Some(ls) = super::lora::current_loras() {
                    if projs[..done].iter().any(|(_, lin, _)| ls.adapters_for(lin.weight.name()).is_some()) {
                        for (_, lin, out) in projs.iter_mut().take(done) {
                            ls.apply_dev(lin.weight.name(), x, batch, out, self)?;
                        }
                    }
                }
                for (k, lin, out) in projs.iter_mut().skip(done) {
                    self.linear_dev(k, lin, x, batch, out)?;
                }
                return Ok(());
            }
            let down_key = format!("half_range.down.{cols}");
            self.ensure_vec(&down_key, &vec![1.0 / HALF_RANGE - 1.0; cols])?;
            for (k, _, _) in projs.iter() {
                let rows = self.state.weights[*k].rows;
                let up_key = format!("half_range.up.{rows}");
                self.ensure_vec(&up_key, &vec![HALF_RANGE - 1.0; rows])?;
            }
            let mut small = self.scratch_buf("half_range.x", batch * cols)?;
            let state = &mut *self.state;
            let res = (|| -> Result<(), BackendError> {
                state
                    .stream
                    .adaln_modulate(&mut small, x, &state.vectors[&down_key], batch, cols)?;
                for (k, _, out) in projs.iter_mut() {
                    let dw = &state.weights[*k];
                    let rows = dw.rows;
                    let up_key = format!("half_range.up.{rows}");
                    state.stream.quantized_linear(out, &small, dw, None)?;
                    let product = out.clone();
                    state
                        .stream
                        .adaln_modulate(out, &product, &state.vectors[&up_key], batch, rows)?;
                    if let Some(bias) = &dw.bias {
                        state.stream.row_add_broadcast(out, bias, batch, rows)?;
                    }
                }
                Ok(())
            })();
            self.return_scratch("half_range.x", small);
            match res {
                Ok(()) => {
                    if let Some(ls) = super::lora::current_loras() {
                        if projs.iter().any(|(_, lin, _)| ls.adapters_for(lin.weight.name()).is_some()) {
                            for (_, lin, out) in projs.iter_mut() {
                                ls.apply_dev(lin.weight.name(), x, batch, out, self)?;
                            }
                        }
                    }
                    return Ok(());
                }
                Err(BackendError::UnsupportedOperation(_) | BackendError::UnsupportedQuant(_)) => {}
                Err(e) => return Err(format!("linear_group_dev: {e}")),
            }
        }
        for (k, lin, out) in projs.iter_mut() {
            self.linear_dev(k, lin, x, batch, out)?;
        }
        Ok(())
    }

    /// Device-resident linear projection using raw `f32` weight/bias slices cached under `weight_key`.
    #[allow(clippy::too_many_arguments)]
    pub fn raw_linear_dev(
        &mut self,
        weight_key: &str,
        weight: &[f32],
        bias: &[f32],
        rows: usize,
        cols: usize,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        if !self.state.has_weight(weight_key) {
            self.state.ensure_weight(
                weight_key,
                f32_as_bytes(weight),
                QuantType::F32,
                rows,
                cols,
                Some(bias),
            )?;
        }
        let dw = self.state.weights.get(weight_key).unwrap();
        match self
            .state
            .stream
            .quantized_linear(out, x, dw, dw.bias.as_ref())
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("quantized_linear({e})"));
                let x_host = self.download_f32(x, batch * cols)?;
                let y_host = linear_f32_cpu(&x_host, batch, weight, rows, cols, Some(bias));
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&y_host))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident RMSNorm with cached weight vector.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_dev(
        &mut self,
        w_key: &str,
        weight: &[f32],
        x: &DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w_key, weight)?;
        let w_buf = self.state.vectors.get(w_key).unwrap();
        match self.state.stream.rms_norm(out, x, w_buf, eps) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("rms_norm({e})"));
                let x_host = self.download_f32(x, rows * dim)?;
                let y_host = rms_norm(&x_host, rows, dim, Some(weight), eps);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&y_host))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// `out = norm(x) * (1 + scale) + shift`; scale and shift are the values of `modulation` from these positions on. `tmp` holds `rows * dim` values.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_modulate_dev(
        &mut self,
        norm: BlockNorm<'_>,
        x: &DeviceBuffer,
        modulation: &DeviceBuffer,
        scale_at: usize,
        shift_at: Option<usize>,
        rows: usize,
        dim: usize,
        eps: f32,
        tmp: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        let scale = column_vector(modulation, scale_at, dim)?;
        let shift = shift_at.map(|at| column_vector(modulation, at, dim)).transpose()?;
        let then = NormThen::Modulate { scale: &scale, shift: shift.as_ref() };
        if self.norm_then_dev(norm, x, then, rows, dim, eps, out)? {
            return Ok(());
        }
        self.block_norm_dev(norm, x, rows, dim, eps, tmp)?;
        let mut vector = self.scratch_buf("block_vector", dim)?;
        let run = (|| {
            self.slice_vec_dev(modulation, scale_at, dim, &mut vector)?;
            self.adaln_modulate_dev(out, tmp, &vector, rows, dim)?;
            if let Some(at) = shift_at {
                self.slice_vec_dev(modulation, at, dim, &mut vector)?;
                self.row_add_broadcast_dev(out, &vector, rows, dim)?;
            }
            Ok(())
        })();
        self.return_scratch("block_vector", vector);
        run
    }

    /// `x += tanh(gate) * norm(branch)`; the gate is the values of `modulation` from `gate_at` on. `tmp` holds `rows * dim` values.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_tanh_gate_dev(
        &mut self,
        norm: BlockNorm<'_>,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        modulation: &DeviceBuffer,
        gate_at: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        tmp: &mut DeviceBuffer,
    ) -> Result<(), String> {
        let gate = column_vector(modulation, gate_at, dim)?;
        if self.norm_then_dev(norm, branch, NormThen::TanhGate(&gate), rows, dim, eps, x)? {
            return Ok(());
        }
        self.block_norm_dev(norm, branch, rows, dim, eps, tmp)?;
        let mut vector = self.scratch_buf("block_vector", dim)?;
        let run = self
            .slice_vec_dev(modulation, gate_at, dim, &mut vector)
            .and_then(|()| self.tanh_gate_residual_dev(x, tmp, &vector, rows, dim));
        self.return_scratch("block_vector", vector);
        run
    }

    fn block_norm_dev(
        &mut self,
        norm: BlockNorm<'_>,
        x: &DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match norm {
            BlockNorm::Rms { key, weight } => self.rms_norm_dev(key, weight, x, rows, dim, eps, out),
            BlockNorm::Layer { ones_key } => self.layer_norm_no_affine_dev(ones_key, x, rows, dim, eps, out),
        }
    }

    /// `false`: the backend has no kernel for this, nothing was computed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_then_dev(
        &mut self,
        norm: BlockNorm<'_>,
        x: &DeviceBuffer,
        then: NormThen<'_>,
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<bool, String> {
        let weight = match norm {
            BlockNorm::Rms { key, weight } => {
                self.ensure_vec(key, weight)?;
                self.state.vectors.get(key)
            }
            BlockNorm::Layer { .. } => None,
        };
        self.state
            .stream
            .norm_then(out, x, weight, then, rows, dim, eps)
            .map_err(|e| format!("norm_then: {e}"))
    }

    /// RMS norm of the head vectors of `q` and `k` and their rotation, written to `out_q` and `out_k` from row `first` on; the rows have the positions
    /// `first..first + rows`. `false`: the backend has no kernel for this, nothing was computed.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_dev(
        &mut self,
        norms: [(&str, &[f32]); 2],
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        rope: (&str, &[f32], &[f32]),
        first: usize,
        rows: usize,
        heads: usize,
        head_dim: usize,
        eps: f32,
        out_q: &mut DeviceBuffer,
        out_k: &mut DeviceBuffer,
    ) -> Result<bool, String> {
        for (key, weight) in norms {
            self.ensure_vec(key, weight)?;
        }
        let (cos, sin) = self.ensure_rope_tables(rope.0, rope.1, rope.2);
        let params = RopeParams { heads, kv_heads: heads, dim: head_dim, rope_dim: head_dim, neox: false, cos, sin };
        let positions: Vec<usize> = (first..first + rows).collect();
        let width = heads * head_dim;
        let mut to_q = column_vector(out_q, first * width, rows * width)?;
        let mut to_k = column_vector(out_k, first * width, rows * width)?;
        let state = &mut *self.state;
        let weights = (&state.vectors[norms[0].0], &state.vectors[norms[1].0]);
        state
            .stream
            .norm_rope((&mut to_q, &mut to_k), q, k, weights, &positions, &params, eps)
            .map_err(|e| format!("norm_rope: {e}"))
    }

    /// `out[r] = [a[r], gelu_tanh(b[r])]`; `tmp` has the size of `b`.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_gelu_dev(
        &mut self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        rows: usize,
        a_dim: usize,
        b_dim: usize,
        tmp: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        if self.state.stream.concat_gelu(out, a, b, rows, a_dim, b_dim).map_err(|e| format!("concat_gelu: {e}"))? {
            return Ok(());
        }
        self.gelu_tanh_dev(b, rows * b_dim, tmp)?;
        let width = a_dim + b_dim;
        for r in 0..rows {
            self.copy_f32_range(out, r * width, a, r * a_dim, a_dim)?;
            self.copy_f32_range(out, r * width + a_dim, tmp, r * b_dim, b_dim)?;
        }
        Ok(())
    }

    /// Device-resident non-affine LayerNorm using a cached ones vector.
    pub fn layer_norm_no_affine_dev(
        &mut self,
        ones_key: &str,
        x: &DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        if !self.state.has_vector(ones_key) {
            let ones = vec![1.0f32; dim];
            self.ensure_vec(ones_key, &ones)?;
        }
        let w_buf = self.state.vectors.get(ones_key).unwrap();
        match self.state.stream.layer_norm(out, x, w_buf, None, eps) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("layer_norm({e})"));
                let x_host = self.download_f32(x, rows * dim)?;
                let y_host = layer_norm_no_affine(&x_host, rows, dim, eps);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&y_host))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident RoPE on `q` and `k` in-place with cached `(cos, sin)` tables.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_qk_dev(
        &mut self,
        rope_key: &str,
        cos: &[f32],
        sin: &[f32],
        q: &mut DeviceBuffer,
        k: &mut DeviceBuffer,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        neox: bool,
    ) -> Result<(), String> {
        let (cos_arc, sin_arc) = self.ensure_rope_tables(rope_key, cos, sin);
        let positions: Vec<usize> = (0..seq_len).collect();
        let params = RopeParams {
            heads,
            kv_heads,
            dim: head_dim,
            rope_dim: head_dim,
            neox,
            cos: cos_arc,
            sin: sin_arc,
        };
        match self.state.stream.rope(q, k, &positions, &params) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("rope({e})"));
                let mut qh = self.download_f32(q, seq_len * heads * head_dim)?;
                let mut kh = self.download_f32(k, seq_len * kv_heads * head_dim)?;
                if neox {
                    apply_neox_rope(&mut qh, seq_len, heads, head_dim, cos, sin);
                    apply_neox_rope(&mut kh, seq_len, kv_heads, head_dim, cos, sin);
                } else {
                    apply_complex_rope(&mut qh, seq_len, heads, head_dim, cos, sin);
                    apply_complex_rope(&mut kh, seq_len, kv_heads, head_dim, cos, sin);
                }
                self.state
                    .stream
                    .upload(q, f32_as_bytes(&qh))
                    .map_err(|ue| format!("upload fallback: {ue}"))?;
                self.state
                    .stream
                    .upload(k, f32_as_bytes(&kh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_bidirectional_dev(
        &mut self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let cu = [0i32, seq_len as i32];
        match self.state.stream.attn_encoder(
            out, q, k, v, &cu, 1, seq_len, n_heads, n_kv_heads, head_dim, scale, None, None,
        ) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("attn_encoder({e})"));
                let qh = self.download_f32(q, seq_len * n_heads * head_dim)?;
                let kh = self.download_f32(k, seq_len * n_kv_heads * head_dim)?;
                let vh = self.download_f32(v, seq_len * n_kv_heads * head_dim)?;
                let yh = multihead_attention(&qh, &kh, &vh, seq_len, n_heads, n_kv_heads, head_dim, None, false);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_causal_dev(
        &mut self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        valid_mask: Option<&[bool]>,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mask_u8: Option<Vec<u8>> = valid_mask.map(|m| m.iter().map(|&b| u8::from(b)).collect());
        match self.state.stream.attn_encoder_causal(
            out,
            q,
            k,
            v,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            mask_u8.as_deref(),
        ) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("attn_encoder_causal({e})"));
                let qh = self.download_f32(q, seq_len * n_heads * head_dim)?;
                let kh = self.download_f32(k, seq_len * n_kv_heads * head_dim)?;
                let vh = self.download_f32(v, seq_len * n_kv_heads * head_dim)?;
                let yh = multihead_attention(
                    &qh, &kh, &vh, seq_len, n_heads, n_kv_heads, head_dim, valid_mask, true,
                );
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    pub fn swiglu_dev(
        &mut self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        elems: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self.state.stream.swiglu(out, gate, up) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("swiglu({e})"));
                let mut g = self.download_f32(gate, elems)?;
                let u = self.download_f32(up, elems)?;
                crate::cpu_elementwise::swiglu(&mut g, &u);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&g))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    pub fn silu_dev(
        &mut self,
        x: &DeviceBuffer,
        elems: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        if self.state.stream.supports_arch_ops() {
            match self.state.stream.activation(out, x, 0) {
                Ok(()) => return Ok(()),
                Err(e) => self.record_fallback(&format!("activation.silu({e})")),
            }
        } else {
            self.record_fallback("activation.silu(supports_arch_ops=false)");
        }
        let mut h = self.download_f32(x, elems)?;
        for v in &mut h {
            *v = silu(*v);
        }
        self.state
            .stream
            .upload(out, f32_as_bytes(&h))
            .map_err(|ue| format!("upload fallback: {ue}"))
    }

    pub fn residual_add_dev(
        &mut self,
        x: &mut DeviceBuffer,
        residual: &DeviceBuffer,
        elems: usize,
        scale: f32,
    ) -> Result<(), String> {
        match self.state.stream.residual_add(x, residual, scale) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("residual_add({e})"));
                let mut xh = self.download_f32(x, elems)?;
                let rh = self.download_f32(residual, elems)?;
                for (a, &b) in xh.iter_mut().zip(rh.iter()) {
                    *a += b * scale;
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// `sum |a - b| / sum |b|` over the first `elems` values, NaN when both sums are 0.
    pub fn relative_l1_dev(&mut self, a: &DeviceBuffer, b: &DeviceBuffer, elems: usize) -> Result<f32, String> {
        match self.state.stream.relative_l1(a, b, elems) {
            Ok(d) => Ok(d),
            Err(e) => {
                self.record_fallback(&format!("relative_l1({e})"));
                let ah = self.download_f32(a, elems)?;
                let bh = self.download_f32(b, elems)?;
                Ok(super::step_cache::relative_l1(&ah, &bh))
            }
        }
    }

    /// Device-resident AdaLN row modulation: `out[r, c] = x[r, c] * (1.0 + scale[c])`.
    pub fn adaln_modulate_dev(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        match self.state.stream.adaln_modulate(out, x, scale, rows, dim) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("adaln_modulate({e})"));
                let mut xh = self.download_f32(x, rows * dim)?;
                let sh = self.download_f32(scale, dim)?;
                for r in 0..rows {
                    for c in 0..dim {
                        xh[r * dim + c] *= 1.0 + sh[c];
                    }
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident in-place AdaLN gated residual: `x[r, c] += tanh(gate[c]) * branch[r, c]`.
    pub fn tanh_gate_residual_dev(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        match self
            .state
            .stream
            .tanh_gate_residual(x, branch, gate, rows, dim)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("tanh_gate_residual({e})"));
                let mut xh = self.download_f32(x, rows * dim)?;
                let bh = self.download_f32(branch, rows * dim)?;
                let gh = self.download_f32(gate, dim)?;
                for r in 0..rows {
                    for c in 0..dim {
                        xh[r * dim + c] += gh[c].tanh() * bh[r * dim + c];
                    }
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident 2D convolution on NCHW `[c_in, h, w]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_dev(
        &mut self,
        w_key: &str,
        weight: &[f32],
        b_key: &str,
        bias: &[f32],
        x: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        pad: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w_key, weight)?;
        self.ensure_vec(b_key, bias)?;
        let wb = self.state.vectors.get(w_key).unwrap();
        let bb = self.state.vectors.get(b_key).unwrap();
        match self
            .state
            .stream
            .conv2d_nchw(out, x, wb, bb, c_in, h, w, c_out, kh, kw, pad)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("conv2d_nchw({e})"));
                let xh = self.download_f32(x, c_in * h * w)?;
                let yh = conv2d_nchw(&xh, c_in, h, w, weight, bias, c_out, kh, kw, pad);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// [`Self::conv2d_nchw_dev`] whose bias was computed on the device: one value per output channel.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_bias_dev(
        &mut self,
        w_key: &str,
        weight: &[f32],
        bias: &DeviceBuffer,
        x: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        k: usize,
        pad: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w_key, weight)?;
        let state = &mut *self.state;
        let Err(e) = state.stream.conv2d_nchw(out, x, &state.vectors[w_key], bias, c_in, h, w, c_out, k, k, pad) else {
            return Ok(());
        };
        self.record_fallback(&format!("conv2d_nchw({e})"));
        let xh = self.download_f32(x, c_in * h * w)?;
        let bh = self.download_f32(bias, c_out)?;
        let yh = conv2d_nchw(&xh, c_in, h, w, weight, &bh, c_out, k, k, pad);
        self.upload_f32(out, &yh)
    }

    /// `Conv2d(k=3, stride=2, pad=1)`, the downsampler of a UNet.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_s2_pad1_dev(
        &mut self,
        w: (&str, &[f32]),
        b: (&str, &[f32]),
        x: &DeviceBuffer,
        c_in: usize,
        height: usize,
        width: usize,
        c_out: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w.0, w.1)?;
        self.ensure_vec(b.0, b.1)?;
        let state = &mut *self.state;
        let Err(e) = state.stream.conv2d_s2_pad1(out, x, &state.vectors[w.0], &state.vectors[b.0], c_in, height, width, c_out) else {
            return Ok(());
        };
        self.record_fallback(&format!("conv2d_s2_pad1({e})"));
        let xh = self.download_f32(x, c_in * height * width)?;
        self.upload_f32(out, &conv2d_s2_pad1(&xh, c_in, height, width, w.1, b.1, c_out))
    }

    /// Device-resident GroupNorm on NCHW `[c, h, w]`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_nchw_dev(
        &mut self,
        w_key: &str,
        weight: &[f32],
        b_key: &str,
        bias: &[f32],
        x: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
        num_groups: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w_key, weight)?;
        self.ensure_vec(b_key, bias)?;
        let wb = self.state.vectors.get(w_key).unwrap();
        let bb = self.state.vectors.get(b_key).unwrap();
        match self
            .state
            .stream
            .group_norm_nchw(out, x, wb, bb, c, h, w, num_groups, eps)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("group_norm_nchw({e})"));
                let xh = self.download_f32(x, c * h * w)?;
                let yh = group_norm_nchw(&xh, c, h, w, num_groups, weight, bias, eps);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// GroupNorm and SiLU in one pass. `false`: the backend has no kernel for this, nothing was computed.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_silu_dev(
        &mut self,
        w: (&str, &[f32]),
        b: (&str, &[f32]),
        x: &DeviceBuffer,
        shape: (usize, usize, usize),
        num_groups: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<bool, String> {
        self.ensure_vec(w.0, w.1)?;
        self.ensure_vec(b.0, b.1)?;
        let state = &mut *self.state;
        state
            .stream
            .group_norm_silu_nchw(out, x, &state.vectors[w.0], &state.vectors[b.0], shape, num_groups, eps)
            .map_err(|e| format!("group_norm_silu: {e}"))
    }

    /// Device-resident nearest-neighbor 2x upsampling on NCHW `[c, h, w]`.
    pub fn upsample_nearest_2x_dev(
        &mut self,
        x: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self.state.stream.upsample_nearest_2x(out, x, c, h, w) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("upsample_nearest_2x({e})"));
                let xh = self.download_f32(x, c * h * w)?;
                let yh = upsample_nearest_2x(&xh, c, h, w);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident copy of a float range (`dst[dst_elem..dst_elem+count] = src[src_elem..src_elem+count]`).
    pub fn copy_f32_range(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_elem: usize,
        src: &DeviceBuffer,
        src_elem: usize,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        match self
            .state
            .stream
            .copy_range(dst, dst_elem * 4, src, src_elem * 4, count * 4)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("copy_range({e})"));
                let mut dst_h = self.download_f32(dst, dst.size / 4)?;
                let src_h = self.download_f32(src, src.size / 4)?;
                dst_h[dst_elem..dst_elem + count]
                    .copy_from_slice(&src_h[src_elem..src_elem + count]);
                self.state
                    .stream
                    .upload(dst, f32_as_bytes(&dst_h))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Overwrites rows `start_row..end_row` of `dst` with a cached device vector `vec_key`.
    pub fn fill_rows_from_cached(
        &mut self,
        dst: &mut DeviceBuffer,
        start_row: usize,
        end_row: usize,
        row_dim: usize,
        vec_key: &str,
        vec_data: &[f32],
    ) -> Result<(), String> {
        if start_row >= end_row {
            return Ok(());
        }
        self.ensure_vec(vec_key, vec_data)?;
        let src = self.state.vectors.get(vec_key).unwrap();
        for r in start_row..end_row {
            match self
                .state
                .stream
                .copy_range(dst, r * row_dim * 4, src, 0, row_dim * 4)
            {
                Ok(()) => {}
                Err(e) => {
                    self.record_fallback(&format!("copy_range({e})"));
                    let mut dst_h = self.download_f32(dst, dst.size / 4)?;
                    for rr in start_row..end_row {
                        dst_h[rr * row_dim..(rr + 1) * row_dim].copy_from_slice(vec_data);
                    }
                    return self
                        .state
                        .stream
                        .upload(dst, f32_as_bytes(&dst_h))
                        .map_err(|ue| format!("upload fallback: {ue}"));
                }
            }
        }
        Ok(())
    }

    /// Device-resident 2D float matrix transpose: `out[c, r] = x[r, c]`.
    pub fn transpose_2d_dev(
        &mut self,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self.state.stream.transpose_2d(out, x, rows, cols) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("transpose_2d({e})"));
                let xh = self.download_f32(x, rows * cols)?;
                let mut yh = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        yh[c * rows + r] = xh[r * cols + c];
                    }
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident slice of `rows` rows from `src` starting at row `row_off`, width `dim`.
    /// Note: uses `copy_range` with zero host bounce.
    pub fn slice_vec_dev(
        &mut self,
        src: &DeviceBuffer,
        elem_off: usize,
        count: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.copy_f32_range(out, 0, src, elem_off, count)
    }

    pub fn has_vec(&self, key: &str) -> bool {
        self.state.has_vector(key)
    }

    /// Device-resident affine LayerNorm with cached weight and bias vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_affine_dev(
        &mut self,
        w_key: &str,
        weight: &[f32],
        b_key: &str,
        bias: &[f32],
        x: &DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w_key, weight)?;
        self.ensure_vec(b_key, bias)?;
        let w_buf = self.state.vectors.get(w_key).unwrap();
        let b_buf = self.state.vectors.get(b_key).unwrap();
        match self.state.stream.layer_norm(out, x, w_buf, Some(b_buf), eps) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("layer_norm({e})"));
                let x_host = self.download_f32(x, rows * dim)?;
                let y_host = layer_norm_affine(&x_host, rows, dim, weight, bias, eps);
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&y_host))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident GELU (tanh approximation, `Stream::activation` mode 1).
    pub fn gelu_tanh_dev(
        &mut self,
        x: &DeviceBuffer,
        elems: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        if self.state.stream.supports_arch_ops() {
            match self.state.stream.activation(out, x, 1) {
                Ok(()) => return Ok(()),
                Err(e) => self.record_fallback(&format!("activation.gelu_tanh({e})")),
            }
        } else {
            self.record_fallback("activation.gelu_tanh(supports_arch_ops=false)");
        }
        let mut h = self.download_f32(x, elems)?;
        for v in &mut h {
            *v = gelu_tanh(*v);
        }
        self.state
            .stream
            .upload(out, f32_as_bytes(&h))
            .map_err(|ue| format!("upload fallback: {ue}"))
    }

    /// Device-resident GELU with the error function (`Stream::activation` mode 2).
    pub fn gelu_erf_dev(&mut self, x: &DeviceBuffer, elems: usize, out: &mut DeviceBuffer) -> Result<(), String> {
        let Err(e) = self.state.stream.activation(out, x, 2) else { return Ok(()) };
        self.record_fallback(&format!("activation.gelu_erf({e})"));
        let h: Vec<f32> = self.download_f32(x, elems)?.into_iter().map(gelu_erf).collect();
        self.upload_f32(out, &h)
    }

    /// Device-resident GeGLU with the error function: `gelu(gate) * up`.
    pub fn geglu_erf_dev(&mut self, gate: &DeviceBuffer, up: &DeviceBuffer, elems: usize, out: &mut DeviceBuffer) -> Result<(), String> {
        let Err(e) = self.state.stream.activation_glu(out, gate, up, 2) else { return Ok(()) };
        self.record_fallback(&format!("activation_glu.gelu_erf({e})"));
        let g = self.download_f32(gate, elems)?;
        let u = self.download_f32(up, elems)?;
        self.upload_f32(out, &g.iter().zip(&u).map(|(&g, &u)| gelu_erf(g) * u).collect::<Vec<_>>())
    }

    /// Device-resident GeGLU (`gelu_tanh(gate) * up`).
    pub fn geglu_dev(
        &mut self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        elems: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self.state.stream.geglu(out, gate, up) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("geglu({e})"));
                let g = self.download_f32(gate, elems)?;
                let u = self.download_f32(up, elems)?;
                let y: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| gelu_tanh(a) * b).collect();
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&y))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident QuickGELU (`x * sigmoid(1.702 * x)`).
    pub fn quick_gelu_dev(
        &mut self,
        x: &DeviceBuffer,
        elems: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self.state.stream.quick_gelu(out, x) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("quick_gelu({e})"));
                let mut h = self.download_f32(x, elems)?;
                for v in &mut h {
                    *v = quick_gelu(*v);
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&h))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident in-place broadcast row add: `x[r, c] += bias[c]`.
    pub fn row_add_broadcast_dev(
        &mut self,
        x: &mut DeviceBuffer,
        bias: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        match self.state.stream.row_add_broadcast(x, bias, rows, dim) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("row_add_broadcast({e})"));
                let mut xh = self.download_f32(x, rows * dim)?;
                let bh = self.download_f32(bias, dim)?;
                for r in 0..rows {
                    for (dst, &b) in xh[r * dim..(r + 1) * dim].iter_mut().zip(bh.iter()) {
                        *dst += b;
                    }
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident in-place un-tanh'd gated residual: `x[r, c] += gate[c] * branch[r, c]`.
    pub fn row_gate_residual_dev(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        match self
            .state
            .stream
            .row_gate_residual(x, branch, gate, rows, dim)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("row_gate_residual({e})"));
                let mut xh = self.download_f32(x, rows * dim)?;
                let bh = self.download_f32(branch, rows * dim)?;
                let gh = self.download_f32(gate, dim)?;
                for r in 0..rows {
                    for c in 0..dim {
                        xh[r * dim + c] += gh[c] * bh[r * dim + c];
                    }
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident bidirectional self-attention with cached per-head additive bias `[heads, seq_len, seq_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_bias_dev(
        &mut self,
        bias_key: &str,
        bias_host: &[f32],
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(bias_key, bias_host)?;
        let b_buf = self.state.vectors.get(bias_key).unwrap();
        match self
            .state
            .stream
            .attn_bias(out, q, k, v, b_buf, seq_len, n_heads, n_kv_heads, head_dim, scale)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("attn_bias({e})"));
                let qh = self.download_f32(q, seq_len * n_heads * head_dim)?;
                let kh = self.download_f32(k, seq_len * n_kv_heads * head_dim)?;
                let vh = self.download_f32(v, seq_len * n_kv_heads * head_dim)?;
                let yh = multihead_attention_bias(
                    &qh, &kh, &vh, bias_host, seq_len, n_heads, n_kv_heads, head_dim, scale,
                );
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Drops host copies of `linear`'s weight bytes once uploaded into `DeviceState` on a non-host-sharing device.
    pub fn maybe_drop_host_linear(&self, key: &str, linear: &Linear) {
        if !self.shares_host_memory() && self.state.has_weight(key) {
            linear.weight.release_host();
        }
    }

    /// Queries the backend's actual device memory footprint for a linear weight matrix.
    pub fn device_linear_weight_bytes(&self, qt: QuantType, rows: usize, cols: usize) -> u64 {
        self.state.backend.device_linear_weight_bytes(qt, rows, cols)
    }

    /// Device-resident in-place 3D pair/complex RoPE using cached `(cos, sin)` device vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn wan_rope_3d_dev(
        &mut self,
        cos_key: &str,
        sin_key: &str,
        cos_host: &[f32],
        sin_host: &[f32],
        x: &mut DeviceBuffer,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        self.ensure_vec(cos_key, cos_host)?;
        self.ensure_vec(sin_key, sin_host)?;
        let c_buf = self.state.vectors.get(cos_key).unwrap();
        let s_buf = self.state.vectors.get(sin_key).unwrap();
        match self
            .state
            .stream
            .wan_rope_3d(x, c_buf, s_buf, tokens, heads, head_dim)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_rope_3d({e})"));
                let mut xh = self.download_f32(x, tokens * heads * head_dim)?;
                let half = head_dim / 2;
                for tok in 0..tokens {
                    for h in 0..heads {
                        let base = (tok * heads + h) * head_dim;
                        for i in 0..half {
                            let c = cos_host[tok * half + i];
                            let s = sin_host[tok * half + i];
                            let x0 = xh[base + 2 * i];
                            let x1 = xh[base + 2 * i + 1];
                            xh[base + 2 * i] = x0 * c - x1 * s;
                            xh[base + 2 * i + 1] = x0 * s + x1 * c;
                        }
                    }
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident bidirectional cross-attention (`q_len != kv_len`).
    #[allow(clippy::too_many_arguments)]
    pub fn wan_attn_cross_dev(
        &mut self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        q_len: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        let scale = 1.0 / (head_dim as f32).sqrt();
        match self.state.stream.wan_attn_cross(
            out, q, k, v, q_len, kv_len, heads, kv_heads, head_dim, scale,
        ) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_attn_cross({e})"));
                let qh = self.download_f32(q, q_len * heads * head_dim)?;
                let kh = self.download_f32(k, kv_len * kv_heads * head_dim)?;
                let vh = self.download_f32(v, kv_len * kv_heads * head_dim)?;
                let gqa = heads / kv_heads;
                let mut yh = vec![0.0f32; q_len * heads * head_dim];
                for qi in 0..q_len {
                    for h in 0..heads {
                        let kh_i = h / gqa;
                        let qv = &qh[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                        let dst = &mut yh[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                        let mut m = f32::NEG_INFINITY;
                        let mut l = 0.0f32;
                        for ki in 0..kv_len {
                            let kv = &kh[(ki * kv_heads + kh_i) * head_dim..(ki * kv_heads + kh_i + 1) * head_dim];
                            let score = dot_f32(qv, kv) * scale;
                            let vv = &vh[(ki * kv_heads + kh_i) * head_dim..(ki * kv_heads + kh_i + 1) * head_dim];
                            if score > m {
                                let alpha = if m.is_finite() { (m - score).exp() } else { 0.0 };
                                l = l * alpha + 1.0;
                                m = score;
                                for (d, &val) in dst.iter_mut().zip(vv.iter()) {
                                    *d = *d * alpha + val;
                                }
                            } else {
                                let p = (score - m).exp();
                                l += p;
                                for (d, &val) in dst.iter_mut().zip(vv.iter()) {
                                    *d += p * val;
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
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident channel-first `WanRMS_norm` with cached `gamma`.
    #[allow(clippy::too_many_arguments)]
    pub fn wan_rms_norm_channel_dev(
        &mut self,
        gamma_key: &str,
        gamma_host: &[f32],
        x: &DeviceBuffer,
        channels: usize,
        spatial: usize,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(gamma_key, gamma_host)?;
        let g_buf = self.state.vectors.get(gamma_key).unwrap();
        match self
            .state
            .stream
            .wan_rms_norm_channel(out, x, g_buf, channels, spatial, eps)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_rms_norm_channel({e})"));
                let xh = self.download_f32(x, channels * spatial)?;
                let mut yh = vec![0.0f32; channels * spatial];
                let sqrt_c = (channels as f32).sqrt();
                for s in 0..spatial {
                    let mut sq = 0.0f64;
                    for c in 0..channels {
                        let v = f64::from(xh[c * spatial + s]);
                        sq += v * v;
                    }
                    let norm = sq.sqrt().max(f64::from(eps)) as f32;
                    let scale = sqrt_c / norm;
                    for c in 0..channels {
                        yh[c * spatial + s] = xh[c * spatial + s] * scale * gamma_host[c];
                    }
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident per-token AdaLN modulation: `out[i] = x[i] * (1 + scale[i]) + shift[i]`.
    pub fn wan_modulate_token_dev(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        shift: &DeviceBuffer,
        count: usize,
    ) -> Result<(), String> {
        match self
            .state
            .stream
            .wan_modulate_token(out, x, scale, shift, count)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_modulate_token({e})"));
                let xh = self.download_f32(x, count)?;
                let sch = self.download_f32(scale, count)?;
                let shh = self.download_f32(shift, count)?;
                let yh: Vec<f32> = (0..count).map(|i| xh[i] * (1.0 + sch[i]) + shh[i]).collect();
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident per-token gated residual: `x[i] += branch[i] * gate[i]`.
    pub fn wan_gate_residual_token_dev(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        count: usize,
    ) -> Result<(), String> {
        match self
            .state
            .stream
            .wan_gate_residual_token(x, branch, gate, count)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_gate_residual_token({e})"));
                let mut xh = self.download_f32(x, count)?;
                let bh = self.download_f32(branch, count)?;
                let gh = self.download_f32(gate, count)?;
                for i in 0..count {
                    xh[i] += bh[i] * gh[i];
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Downsampler spatial conv2d: `ZeroPad2d((0, 1, 0, 1))` followed by `Conv2d(k=3, stride=2, pad=0)`.
    /// Weights and bias are uploaded once per key and cached on device.
    #[allow(clippy::too_many_arguments)]
    pub fn wan_conv2d_s2_pad0101_dev(
        &mut self,
        w_key: &str,
        w_host: &[f32],
        b_key: &str,
        b_host: &[f32],
        x: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.ensure_vec(w_key, w_host)?;
        let has_bias = !b_host.is_empty();
        if has_bias {
            self.ensure_vec(b_key, b_host)?;
        }
        let w_buf = self.state.vectors.get(w_key).unwrap();
        let b_buf = has_bias.then(|| self.state.vectors.get(b_key).unwrap());
        match self
            .state
            .stream
            .wan_conv2d_s2_pad0101(out, x, w_buf, b_buf, c_in, h, w, c_out)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_conv2d_s2_pad0101({e})"));
                let h_out = (h + 1 - 3) / 2 + 1;
                let w_out = (w + 1 - 3) / 2 + 1;
                let xh = self.download_f32(x, c_in * h * w)?;
                let hw = h * w;
                let mut yh = vec![0.0f32; c_out * h_out * w_out];
                for oc in 0..c_out {
                    let b0 = if has_bias { b_host[oc] } else { 0.0 };
                    for oy in 0..h_out {
                        for ox in 0..w_out {
                            let mut sum = b0;
                            for ic in 0..c_in {
                                for kh in 0..3 {
                                    let iy = oy * 2 + kh;
                                    if iy < h {
                                        for kw in 0..3 {
                                            let ix = ox * 2 + kw;
                                            if ix < w {
                                                sum += xh[ic * hw + iy * w + ix]
                                                    * w_host[((oc * c_in + ic) * 3 + kh) * 3 + kw];
                                            }
                                        }
                                    }
                                }
                            }
                            yh[(oc * h_out + oy) * w_out + ox] = sum;
                        }
                    }
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Wan2.2 residual upsampler shortcut gather for one output frame `df` in `0..ft` (input `t = 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn wan_dup_up_3d_dev(
        &mut self,
        x: &DeviceBuffer,
        in_c: usize,
        out_c: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
        df: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self
            .state
            .stream
            .wan_dup_up_3d(out, x, in_c, out_c, h, w, ft, fs, df)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_dup_up_3d({e})"));
                let factor = ft * fs * fs;
                let repeats = (out_c * factor) / in_c;
                let ho = h * fs;
                let wo = w * fs;
                let xh = self.download_f32(x, in_c * h * w)?;
                let mut yh = vec![0.0f32; out_c * ho * wo];
                for oc in 0..out_c {
                    for oh in 0..ho {
                        let ih = oh / fs;
                        let dh = oh - ih * fs;
                        for ow in 0..wo {
                            let iw = ow / fs;
                            let dw = ow - iw * fs;
                            let rep_idx = (((oc * ft + df) * fs + dh) * fs) + dw;
                            let ic = rep_idx / repeats;
                            yh[(oc * ho + oh) * wo + ow] = xh[(ic * h + ih) * w + iw];
                        }
                    }
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Wan2.2 residual downsampler shortcut gather-average across `[in_c, t, h, w]`.
    #[allow(clippy::too_many_arguments)]
    pub fn wan_avg_down_3d_dev(
        &mut self,
        x: &DeviceBuffer,
        in_c: usize,
        out_c: usize,
        t: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        match self
            .state
            .stream
            .wan_avg_down_3d(out, x, in_c, out_c, t, h, w, ft, fs)
        {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("wan_avg_down_3d({e})"));
                let factor = ft * fs * fs;
                let pad_t = (ft - (t % ft)) % ft;
                let to = (t + pad_t) / ft;
                let ho = h / fs;
                let wo = w / fs;
                let group_size = (in_c * factor) / out_c;
                let inv_g = 1.0 / group_size as f32;
                let fs2 = fs * fs;
                let xh = self.download_f32(x, in_c * t * h * w)?;
                let mut yh = vec![0.0f32; out_c * to * ho * wo];
                for oc in 0..out_c {
                    let base_flat = oc * group_size;
                    for ot in 0..to {
                        for oh in 0..ho {
                            for ow in 0..wo {
                                let mut sum = 0.0f32;
                                for g in 0..group_size {
                                    let flat = base_flat + g;
                                    let ic = flat / factor;
                                    let rem1 = flat - ic * factor;
                                    let df = rem1 / fs2;
                                    let rem2 = rem1 - df * fs2;
                                    let dh = rem2 / fs;
                                    let dw = rem2 - dh * fs;
                                    let st = ot * ft + df;
                                    if st >= pad_t {
                                        let lt = st - pad_t;
                                        sum += xh[((ic * t + lt) * h + oh * fs + dh) * w + ow * fs + dw];
                                    }
                                }
                                yh[((oc * to + ot) * ho + oh) * wo + ow] = sum * inv_g;
                            }
                        }
                    }
                }
                self.state
                    .stream
                    .upload(out, f32_as_bytes(&yh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }

    /// Device-resident in-place broadcast row add using a cached host vector.
    pub fn row_add_cached_dev(
        &mut self,
        b_key: &str,
        b_host: &[f32],
        x: &mut DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        self.ensure_vec(b_key, b_host)?;
        let b_buf = self.state.vectors.get(b_key).unwrap();
        match self.state.stream.row_add_broadcast(x, b_buf, rows, dim) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record_fallback(&format!("row_add_broadcast({e})"));
                let mut xh = self.download_f32(x, rows * dim)?;
                for r in 0..rows {
                    for (dst, &b) in xh[r * dim..(r + 1) * dim].iter_mut().zip(b_host.iter()) {
                        *dst += b;
                    }
                }
                self.state
                    .stream
                    .upload(x, f32_as_bytes(&xh))
                    .map_err(|ue| format!("upload fallback: {ue}"))
            }
        }
    }
}

/// Host payload storage that can be freed once a weight is resident on a non-host-sharing device.
enum HostWeightData {
    F32(Vec<f32>),
    F16(Vec<u16>),
    BF16(Vec<u16>),
    Quantized { qtype: QuantType, raw: Vec<u8> },
    Released,
}

/// Matrix storage in exact `F32`, `F16`, `BF16`, or any GGML block-quantized format (`Q4_K`, `Q8_0`, etc.).
/// Host bytes live inside a `Mutex` so they can be dropped cleanly once uploaded to a discrete GPU.
pub struct WeightMatrix {
    name: String,
    rows: usize,
    cols: usize,
    qtype: QuantType,
    host: Mutex<HostWeightData>,
}

impl WeightMatrix {
    pub fn from_bf16_bits(name: &str, data: Vec<u16>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self {
            name: name.to_owned(),
            rows,
            cols,
            qtype: QuantType::BF16,
            host: Mutex::new(HostWeightData::BF16(data)),
        }
    }

    pub fn from_f16_bits(name: &str, data: Vec<u16>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self {
            name: name.to_owned(),
            rows,
            cols,
            qtype: QuantType::F16,
            host: Mutex::new(HostWeightData::F16(data)),
        }
    }

    /// Wraps raw on-disk weight bytes in their exact native format (`F32`, `F16`, `BF16`, or any
    /// GGML block-quantized format) without converting through FP32.
    pub fn from_raw_quant(
        name: &str,
        qtype: QuantType,
        raw: Vec<u8>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let count = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("weight '{name}': shape [{rows}, {cols}] overflows usize"))?;
        match qtype {
            QuantType::F32 => {
                let expected = count * 4;
                if raw.len() != expected {
                    return Err(format!(
                        "weight '{name}': F32 byte length {} != expected {expected}",
                        raw.len()
                    ));
                }
                let data: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok(Self {
                    name: name.to_owned(),
                    rows,
                    cols,
                    qtype: QuantType::F32,
                    host: Mutex::new(HostWeightData::F32(data)),
                })
            }
            QuantType::F16 => {
                let expected = count * 2;
                if raw.len() != expected {
                    return Err(format!(
                        "weight '{name}': F16 byte length {} != expected {expected}",
                        raw.len()
                    ));
                }
                let data: Vec<u16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                Ok(Self::from_f16_bits(name, data, rows, cols))
            }
            QuantType::BF16 => {
                let expected = count * 2;
                if raw.len() != expected {
                    return Err(format!(
                        "weight '{name}': BF16 byte length {} != expected {expected}",
                        raw.len()
                    ));
                }
                let data: Vec<u16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                Ok(Self::from_bf16_bits(name, data, rows, cols))
            }
            other => {
                let bs = other.block_size();
                let bb = other.block_bytes();
                if bs == 0 || bb == 0 || !cols.is_multiple_of(bs) {
                    return Err(format!(
                        "weight '{name}': cols={cols} is not divisible by {other:?} block_size={bs}"
                    ));
                }
                let row_bytes = (cols / bs) * bb;
                let expected = rows
                    .checked_mul(row_bytes)
                    .ok_or_else(|| format!("weight '{name}': byte length overflows usize"))?;
                if raw.len() != expected {
                    return Err(format!(
                        "weight '{name}': {other:?} byte length {} != expected {expected} ({rows}x{cols})",
                        raw.len()
                    ));
                }
                Ok(Self {
                    name: name.to_owned(),
                    rows,
                    cols,
                    qtype: other,
                    host: Mutex::new(HostWeightData::Quantized { qtype: other, raw }),
                })
            }
        }
    }

    /// Bytes occupied by one contiguous row of length `self.cols()`.
    pub fn row_bytes(&self) -> Result<usize, String> {
        match self.qtype {
            QuantType::F32 => Ok(self.cols * 4),
            QuantType::F16 | QuantType::BF16 => Ok(self.cols * 2),
            other => {
                let bs = other.block_size();
                let bb = other.block_bytes();
                if bs == 0 || !self.cols.is_multiple_of(bs) {
                    return Err(format!(
                        "weight '{}': cols={} not divisible by {other:?} block_size={bs}",
                        self.name, self.cols
                    ));
                }
                Ok((self.cols / bs) * bb)
            }
        }
    }

    /// Zero-dequantization contiguous row slice `[start_row..start_row + row_count]` for splitting
    /// fused `qkv` / `linear1` tensors in their native float or GGML quantized bytes.
    pub fn slice_rows(
        &self,
        new_name: &str,
        start_row: usize,
        row_count: usize,
    ) -> Result<Self, String> {
        let end_row = start_row
            .checked_add(row_count)
            .ok_or_else(|| format!("weight '{}': row slice overflow", self.name))?;
        if end_row > self.rows {
            return Err(format!(
                "weight '{}': row slice {start_row}..{end_row} exceeds rows={}",
                self.name, self.rows
            ));
        }
        let guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cols = self.cols;
        match &*guard {
            HostWeightData::F32(data) => Ok(Self {
                name: new_name.to_owned(),
                rows: row_count,
                cols,
                qtype: QuantType::F32,
                host: Mutex::new(HostWeightData::F32(
                    data[start_row * cols..end_row * cols].to_vec(),
                )),
            }),
            HostWeightData::F16(data) => Ok(Self {
                name: new_name.to_owned(),
                rows: row_count,
                cols,
                qtype: QuantType::F16,
                host: Mutex::new(HostWeightData::F16(
                    data[start_row * cols..end_row * cols].to_vec(),
                )),
            }),
            HostWeightData::BF16(data) => Ok(Self {
                name: new_name.to_owned(),
                rows: row_count,
                cols,
                qtype: QuantType::BF16,
                host: Mutex::new(HostWeightData::BF16(
                    data[start_row * cols..end_row * cols].to_vec(),
                )),
            }),
            HostWeightData::Quantized { qtype, raw } => {
                let rb = (cols / qtype.block_size()) * qtype.block_bytes();
                Ok(Self {
                    name: new_name.to_owned(),
                    rows: row_count,
                    cols,
                    qtype: *qtype,
                    host: Mutex::new(HostWeightData::Quantized {
                        qtype: *qtype,
                        raw: raw[start_row * rb..end_row * rb].to_vec(),
                    }),
                })
            }
            HostWeightData::Released => Err(format!(
                "weight '{}': cannot slice rows after host copy was released",
                self.name
            )),
        }
    }

    /// Zero-dequantization contiguous column slice `[start_col..start_col + col_count]` for splitting
    /// fused output projections (such as FLUX.2 single-block `attn.to_out`) in their native float or
    /// block-aligned GGML quantized bytes.
    pub fn slice_cols(
        &self,
        new_name: &str,
        start_col: usize,
        col_count: usize,
    ) -> Result<Self, String> {
        let end_col = start_col
            .checked_add(col_count)
            .ok_or_else(|| format!("weight '{}': column slice overflow", self.name))?;
        if end_col > self.cols {
            return Err(format!(
                "weight '{}': column slice {start_col}..{end_col} exceeds cols={}",
                self.name, self.cols
            ));
        }
        let guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (rows, cols) = (self.rows, self.cols);
        match &*guard {
            HostWeightData::F32(data) => {
                let mut out = Vec::with_capacity(rows * col_count);
                for r in 0..rows {
                    out.extend_from_slice(&data[r * cols + start_col..r * cols + end_col]);
                }
                Ok(Self {
                    name: new_name.to_owned(),
                    rows,
                    cols: col_count,
                    qtype: QuantType::F32,
                    host: Mutex::new(HostWeightData::F32(out)),
                })
            }
            HostWeightData::F16(data) => {
                let mut out = Vec::with_capacity(rows * col_count);
                for r in 0..rows {
                    out.extend_from_slice(&data[r * cols + start_col..r * cols + end_col]);
                }
                Ok(Self {
                    name: new_name.to_owned(),
                    rows,
                    cols: col_count,
                    qtype: QuantType::F16,
                    host: Mutex::new(HostWeightData::F16(out)),
                })
            }
            HostWeightData::BF16(data) => {
                let mut out = Vec::with_capacity(rows * col_count);
                for r in 0..rows {
                    out.extend_from_slice(&data[r * cols + start_col..r * cols + end_col]);
                }
                Ok(Self {
                    name: new_name.to_owned(),
                    rows,
                    cols: col_count,
                    qtype: QuantType::BF16,
                    host: Mutex::new(HostWeightData::BF16(out)),
                })
            }
            HostWeightData::Quantized { qtype, raw } => {
                let bs = qtype.block_size();
                let bb = qtype.block_bytes();
                if bs == 0 || !start_col.is_multiple_of(bs) || !col_count.is_multiple_of(bs) {
                    return Err(format!(
                        "weight '{}': column slice {start_col}..{end_col} not aligned to {qtype:?} block_size={bs}",
                        self.name
                    ));
                }
                let rb = (cols / bs) * bb;
                let sb = (start_col / bs) * bb;
                let nb = (col_count / bs) * bb;
                let mut out = Vec::with_capacity(rows * nb);
                for r in 0..rows {
                    out.extend_from_slice(&raw[r * rb + sb..r * rb + sb + nb]);
                }
                Ok(Self {
                    name: new_name.to_owned(),
                    rows,
                    cols: col_count,
                    qtype: *qtype,
                    host: Mutex::new(HostWeightData::Quantized { qtype: *qtype, raw: out }),
                })
            }
            HostWeightData::Released => Err(format!(
                "weight '{}': cannot slice cols after host copy was released",
                self.name
            )),
        }
    }

    /// Zero-dequantization swap of row halves `[0..half]` and `[half..rows]` (used to convert
    /// BFL/ComfyUI FLUX `final_layer.adaLN_modulation.1` `[shift, scale]` to diffusers
    /// `norm_out.linear` `[scale, shift]`).
    pub fn swap_row_halves(&self, new_name: &str) -> Result<Self, String> {
        if !self.rows.is_multiple_of(2) {
            return Err(format!(
                "weight '{}': cannot swap row halves with odd rows={}",
                self.name, self.rows
            ));
        }
        let half = self.rows / 2;
        let guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cols = self.cols;
        match &*guard {
            HostWeightData::F32(data) => {
                let mid = half * cols;
                let mut out = Vec::with_capacity(data.len());
                out.extend_from_slice(&data[mid..]);
                out.extend_from_slice(&data[..mid]);
                Ok(Self {
                    name: new_name.to_owned(),
                    rows: self.rows,
                    cols,
                    qtype: QuantType::F32,
                    host: Mutex::new(HostWeightData::F32(out)),
                })
            }
            HostWeightData::F16(data) => {
                let mid = half * cols;
                let mut out = Vec::with_capacity(data.len());
                out.extend_from_slice(&data[mid..]);
                out.extend_from_slice(&data[..mid]);
                Ok(Self {
                    name: new_name.to_owned(),
                    rows: self.rows,
                    cols,
                    qtype: QuantType::F16,
                    host: Mutex::new(HostWeightData::F16(out)),
                })
            }
            HostWeightData::BF16(data) => {
                let mid = half * cols;
                let mut out = Vec::with_capacity(data.len());
                out.extend_from_slice(&data[mid..]);
                out.extend_from_slice(&data[..mid]);
                Ok(Self {
                    name: new_name.to_owned(),
                    rows: self.rows,
                    cols,
                    qtype: QuantType::BF16,
                    host: Mutex::new(HostWeightData::BF16(out)),
                })
            }
            HostWeightData::Quantized { qtype, raw } => {
                let rb = (cols / qtype.block_size()) * qtype.block_bytes();
                let mid = half * rb;
                let mut out = Vec::with_capacity(raw.len());
                out.extend_from_slice(&raw[mid..]);
                out.extend_from_slice(&raw[..mid]);
                Ok(Self {
                    name: new_name.to_owned(),
                    rows: self.rows,
                    cols,
                    qtype: *qtype,
                    host: Mutex::new(HostWeightData::Quantized {
                        qtype: *qtype,
                        raw: out,
                    }),
                })
            }
            HostWeightData::Released => Err(format!(
                "weight '{}': cannot swap row halves after host copy was released",
                self.name
            )),
        }
    }

    /// Quantizes a matrix to `quant` without holding all its values; `read(from, out)` gives them from index `from` on. `None`: `quant` is no block format,
    /// or the rows are no multiple of its blocks.
    pub(super) fn quantized_from(
        name: &str,
        rows: usize,
        cols: usize,
        quant: WeightQuant,
        read: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Option<Self> {
        let (qt, qtype) = match quant {
            WeightQuant::F32 | WeightQuant::BF16 => return None,
            WeightQuant::Q8_0 => (QType::Q8_0, QuantType::Q8_0),
            WeightQuant::Q4K => (QType::Q4K, QuantType::Q4_K),
        };
        if cols == 0 || !cols.is_multiple_of(qt.block_elements()) {
            return None;
        }
        let raw = quantize_rows(qt, rows, cols, read);
        Some(Self { name: name.to_owned(), rows, cols, qtype, host: Mutex::new(HostWeightData::Quantized { qtype, raw }) })
    }

    /// Builds a `WeightMatrix`, keeping `BF16` or quantizing rows when `cols`
    /// is divisible by the format's block size (otherwise keeps `F32` so small fixtures stay exact).
    pub fn from_f32(name: &str, data: Vec<f32>, rows: usize, cols: usize, quant: WeightQuant) -> Self {
        assert_eq!(data.len(), rows * cols);
        if quant == WeightQuant::BF16 {
            let bits = data.par_iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            return Self::from_bf16_bits(name, bits, rows, cols);
        }
        if let Some(m) = Self::quantized_from(name, rows, cols, quant, |from, out| out.copy_from_slice(&data[from..from + out.len()])) {
            return m;
        }
        Self {
            name: name.to_owned(),
            rows,
            cols,
            qtype: QuantType::F32,
            host: Mutex::new(HostWeightData::F32(data)),
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_owned();
    }

    pub fn backend_quant_type(&self) -> QuantType {
        self.qtype
    }

    /// Drops the host copy of this matrix (returns bytes freed). Returns 0 if already released.
    pub fn release_host(&self) -> usize {
        let mut guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bytes = match &*guard {
            HostWeightData::F32(v) => v.len() * 4,
            HostWeightData::F16(v) | HostWeightData::BF16(v) => v.len() * 2,
            HostWeightData::Quantized { raw, .. } => raw.len(),
            HostWeightData::Released => 0,
        };
        *guard = HostWeightData::Released;
        bytes
    }

    pub fn is_host_released(&self) -> bool {
        matches!(
            *self
                .host
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            HostWeightData::Released
        )
    }

    pub fn with_raw_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Result<R, String> {
        let guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*guard {
            HostWeightData::F32(data) => Ok(f(f32_as_bytes(data))),
            HostWeightData::F16(data) | HostWeightData::BF16(data) => Ok(f(u16_as_bytes(data))),
            HostWeightData::Quantized { raw, .. } => Ok(f(raw)),
            HostWeightData::Released => Err(format!(
                "weight '{}': host copy was already released after device upload",
                self.name
            )),
        }
    }

    /// Dequantizes row `r` into `dst` (length `self.cols()`).
    pub fn row_f32(&self, r: usize, dst: &mut [f32]) -> Result<(), String> {
        let guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*guard {
            HostWeightData::F32(data) => {
                dst.copy_from_slice(&data[r * self.cols..(r + 1) * self.cols]);
                Ok(())
            }
            HostWeightData::F16(data) => {
                let src = &data[r * self.cols..(r + 1) * self.cols];
                for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                    *d = f16::from_bits(bits).to_f32();
                }
                Ok(())
            }
            HostWeightData::BF16(data) => {
                let src = &data[r * self.cols..(r + 1) * self.cols];
                for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                    *d = bf16::from_bits(bits).to_f32();
                }
                Ok(())
            }
            HostWeightData::Quantized { qtype, raw } => {
                let rb = (self.cols / qtype.block_size()) * qtype.block_bytes();
                let slice = &raw[r * rb..(r + 1) * rb];
                let decoded = crate::compute::dequantize(slice, qtype.to_gguf_type_id(), self.cols)?;
                dst.copy_from_slice(&decoded);
                Ok(())
            }
            HostWeightData::Released => Err(format!(
                "weight '{}': host copy was already released after device upload",
                self.name
            )),
        }
    }

    /// Computes `out[b, r] = dot(x[b], W[r]) + bias[r]` for `x` shaped `[batch, cols]`.
    pub fn linear_cpu(&self, x: &[f32], batch: usize, bias: Option<&[f32]>) -> Result<Vec<f32>, String> {
        let rows = self.rows;
        let cols = self.cols;
        if x.len() != batch * cols {
            return Err(format!(
                "linear '{}': input length {} != batch({batch}) * cols({cols})",
                self.name,
                x.len()
            ));
        }
        let guard = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*guard {
            HostWeightData::F32(data) => Ok(linear_f32_cpu(x, batch, data, rows, cols, bias)),
            HostWeightData::F16(data) => {
                let mut out = vec![0.0f32; batch * rows];
                out.par_chunks_mut(rows).enumerate().for_each(|(b, out_row)| {
                    let xb = &x[b * cols..(b + 1) * cols];
                    for (r, o) in out_row.iter_mut().enumerate() {
                        let wr = &data[r * cols..(r + 1) * cols];
                        let mut acc = 0.0f32;
                        for (&w, &xv) in wr.iter().zip(xb.iter()) {
                            acc += f16::from_bits(w).to_f32() * xv;
                        }
                        if let Some(bs) = bias {
                            acc += bs[r];
                        }
                        *o = acc;
                    }
                });
                Ok(out)
            }
            HostWeightData::BF16(data) => {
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
            HostWeightData::Quantized { qtype, raw } => {
                let rb = (cols / qtype.block_size()) * qtype.block_bytes();
                let gid = qtype.to_gguf_type_id();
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
            HostWeightData::Released => Err(format!(
                "linear '{}': host copy was already released after device upload",
                self.name
            )),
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
        let mut out = self.weight.linear_cpu(x, batch, self.bias.as_deref())?;
        super::lora::with_current_loras(|ls| {
            if let Some(l) = ls {
                l.apply_cpu(self.weight.name(), x, batch, &mut out)
            } else {
                Ok(())
            }
        })?;
        Ok(out)
    }

    pub fn forward_dev(
        &self,
        cache_key: &str,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
        session: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        session.linear_dev(cache_key, self, x, batch, out)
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

#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    crate::backend::cpu::cpu_activate_code(2, x).unwrap_or(f32::NAN)
}

pub fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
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

/// Affine LayerNorm across the last dimension (`dim`).
pub fn layer_norm_affine(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    out.par_chunks_mut(dim).enumerate().for_each(|(r, dst)| {
        let src = &x[r * dim..(r + 1) * dim];
        let mean = src.iter().sum::<f32>() / (dim as f32);
        let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            dst[i] = (src[i] - mean) * inv * weight[i] + bias[i];
        }
    });
    out
}

/// Online-softmax bidirectional multi-head attention with per-head additive bias `[heads, seq_len, seq_len]`.
#[allow(clippy::too_many_arguments)]
pub fn multihead_attention_bias(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bias: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let gqa = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let mut out = vec![0.0f32; seq_len * q_stride];
    out.par_chunks_mut(q_stride).enumerate().for_each(|(qi, out_row)| {
        let q_row = &q[qi * q_stride..(qi + 1) * q_stride];
        for h in 0..n_heads {
            let kh = h / gqa;
            let q_vec = &q_row[h * head_dim..(h + 1) * head_dim];
            let dst = &mut out_row[h * head_dim..(h + 1) * head_dim];
            let b_row = &bias[(h * seq_len + qi) * seq_len..(h * seq_len + qi + 1) * seq_len];
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            for (ki, &b) in b_row.iter().enumerate() {
                let k_vec = &k[ki * kv_stride + kh * head_dim..ki * kv_stride + (kh + 1) * head_dim];
                let score = dot_f32(q_vec, k_vec) * scale + b;
                let v_vec = &v[ki * kv_stride + kh * head_dim..ki * kv_stride + (kh + 1) * head_dim];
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
/// `Conv2d(k=3, stride=2, pad=1)` on NCHW `[c_in, h, w]`.
pub fn conv2d_s2_pad1(x: &[f32], c_in: usize, h: usize, w: usize, weight: &[f32], bias: &[f32], c_out: usize) -> Vec<f32> {
    let (h_out, w_out) = (h.div_ceil(2), w.div_ceil(2));
    let mut out = vec![0.0f32; c_out * h_out * w_out];
    out.par_chunks_mut(h_out * w_out).enumerate().for_each(|(oc, plane)| {
        plane.fill(bias[oc]);
        for ic in 0..c_in {
            let k = &weight[(oc * c_in + ic) * 9..][..9];
            let src = &x[ic * h * w..][..h * w];
            for (i, dst) in plane.iter_mut().enumerate() {
                let (oy, ox) = (i / w_out * 2, i % w_out * 2);
                for (ky, row) in k.as_chunks::<3>().0.iter().enumerate().filter(|(ky, _)| (1..=h).contains(&(oy + ky))) {
                    for (kx, &v) in row.iter().enumerate().filter(|(kx, _)| (1..=w).contains(&(ox + kx))) {
                        *dst += src[(oy + ky - 1) * w + ox + kx - 1] * v;
                    }
                }
            }
        }
    });
    out
}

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
    use super::super::stage_tests::CountingBackend;
    use super::*;

    #[test]
    fn the_reported_format_is_the_one_of_most_weights() {
        let linear = |rows: usize, quant| Linear { weight: WeightMatrix::from_f32("w", vec![0.1; rows * 256], rows, 256, quant), bias: None };
        let (big, small, plain) = (linear(64, WeightQuant::Q4K), linear(8, WeightQuant::Q8_0), linear(512, WeightQuant::F32));
        assert_eq!(weight_format(&[&small, &plain, &big], WeightQuant::BF16), "q4_k");
        assert_eq!(weight_format(&[&small, &plain], WeightQuant::BF16), "q8_0");
        assert_eq!(weight_format(&[&plain], WeightQuant::Q8_0), "q8_0");
        assert_eq!(weight_format(&[&linear(1, WeightQuant::BF16)], WeightQuant::BF16), "bf16");
    }

    #[test]
    fn rows_quantized_on_all_cores_equal_rows_quantized_one_by_one() {
        let (rows, cols) = (53, 512);
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.31).sin() * (1.0 + (i / cols) as f32)).collect();
        for (quant, qt) in [(WeightQuant::Q8_0, QType::Q8_0), (WeightQuant::Q4K, QType::Q4K)] {
            let mut want = Vec::new();
            for row in data.chunks_exact(cols) {
                quantize_row(qt, row, &mut want);
            }
            let got = WeightMatrix::from_f32("w", data.clone(), rows, cols, quant).with_raw_bytes(<[u8]>::to_vec).unwrap();
            assert!(got == want, "{quant:?}");
        }
    }

    /// A device whose linear kernels take and return FP16, like the fast CUDA kernels for quantized weights.
    #[test]
    fn values_beyond_the_fp16_range_survive_a_half_precision_kernel() {
        let (rows, cols, batch) = (64, 256, 3);
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.173).sin() * 0.5).collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 - 20.0).collect();
        for peak in [1.0f32, 900.0, 30_000.0] {
            // correlated with the first rows of the matrix, so the products are 64 times larger than the inputs (1.9 million for the last peak)
            let x: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.173).sin() * peak).collect();
            for quant in [WeightQuant::Q8_0, WeightQuant::Q4K] {
                let linear = Linear { weight: WeightMatrix::from_f32("w", data.clone(), rows, cols, quant), bias: Some(bias.clone()) };
                let want = linear.forward(&x, batch).unwrap();
                let biggest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let backend: Arc<dyn Backend> = Arc::new(CountingBackend::with_fp16_linear());
                let tracker = Mutex::new(DeviceTracker::new("cuda:0"));
                let mut state = DeviceState::open(backend, "cuda:0").unwrap();
                let mut session = BackendSession::new(&mut state, &tracker);
                let xb = session.upload_new(&x).unwrap();
                let mut out = session.alloc_buf(batch * rows).unwrap();
                session.linear_dev("w", &linear, &xb, batch, &mut out).unwrap();
                let got = session.download_f32(&out, batch * rows).unwrap();
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() <= 2e-3 * biggest, "{quant:?}, inputs up to {peak}: {g} instead of {w}");
                }
                assert!(tracker.lock().unwrap().cpu_fallbacks.is_empty());
            }
        }
    }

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
