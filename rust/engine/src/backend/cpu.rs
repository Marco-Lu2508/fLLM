//! Reference CPU implementation of the backend traits.
//!
//! Serves as the fallback for unimplemented device operations and as the baseline reference
//! for `fllm-rs selftest-gpu`. Every operation copies its inputs out of the buffers first, so
//! an output may alias an input and no two buffer locks are ever held at once.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

mod moe;

static CPU_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

/// Internal CPU buffer backing store. The bytes live in `u64` words so every 2-, 4- and
/// 8-byte aligned window of the buffer can be viewed as `u16`/`f32` without misaligned reads.
pub struct CpuBufferInner {
    words: Mutex<Vec<u64>>,
    len: usize,
}

impl CpuBufferInner {
    fn new(len: usize) -> Self {
        Self {
            words: Mutex::new(vec![0u64; len.div_ceil(8)]),
            len,
        }
    }
}

fn inner(buf: &DeviceBuffer) -> Result<&CpuBufferInner, BackendError> {
    buf.handle
        .downcast_ref::<CpuBufferInner>()
        .ok_or_else(|| BackendError::BufferError("invalid CPU buffer handle".into()))
}

fn lock(inner: &CpuBufferInner) -> Result<MutexGuard<'_, Vec<u64>>, BackendError> {
    inner
        .words
        .lock()
        .map_err(|_| BackendError::BufferError("CPU buffer lock poisoned".into()))
}

fn bytes_of(words: &[u64], len: usize) -> &[u8] {
    debug_assert!(len <= words.len() * 8);
    // SAFETY: `words` owns at least `len` initialised bytes; u8 has no alignment requirement
    // and every bit pattern is valid. The view borrows `words` immutably.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len) }
}

fn bytes_of_mut(words: &mut [u64], len: usize) -> &mut [u8] {
    debug_assert!(len <= words.len() * 8);
    // SAFETY: as in `bytes_of`, with the unique borrow of `words` carried over to the view.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) }
}

fn window(buf: &DeviceBuffer, len: usize) -> Result<std::ops::Range<usize>, BackendError> {
    let end = buf
        .offset
        .checked_add(buf.size)
        .filter(|&end| end <= len)
        .ok_or_else(|| BackendError::BufferError("buffer slice out of range".into()))?;
    Ok(buf.offset..end)
}

fn with_buffer_slice<R>(buf: &DeviceBuffer, f: impl FnOnce(&[u8]) -> R) -> Result<R, BackendError> {
    let inner = inner(buf)?;
    let words = lock(inner)?;
    let range = window(buf, inner.len)?;
    Ok(f(&bytes_of(&words, inner.len)[range]))
}

fn with_buffer_slice_mut<R>(
    buf: &DeviceBuffer,
    f: impl FnOnce(&mut [u8]) -> R,
) -> Result<R, BackendError> {
    let inner = inner(buf)?;
    let mut words = lock(inner)?;
    let range = window(buf, inner.len)?;
    Ok(f(&mut bytes_of_mut(&mut words, inner.len)[range]))
}

/// Run `f` on the buffer viewed as `T` values (`f32`, `u16`, `u32`). The window must start
/// and end on a `T` boundary; the allocation itself is 8-byte aligned.
fn with_typed_mut<T: Copy, R>(
    buf: &DeviceBuffer,
    f: impl FnOnce(&mut [T]) -> R,
) -> Result<R, BackendError> {
    let width = std::mem::size_of::<T>();
    if !buf.offset.is_multiple_of(width) || !buf.size.is_multiple_of(width) {
        return Err(BackendError::BufferError(format!(
            "buffer window {}+{} is not aligned to {width} bytes",
            buf.offset, buf.size
        )));
    }
    with_buffer_slice_mut(buf, |bytes| {
        // SAFETY: the allocation is u64-aligned and the window starts at a multiple of
        // `size_of::<T>()`, so the pointer is aligned for `T` (alignment <= 8); the length is
        // a whole number of `T`. `T` is only instantiated with plain number types, for which
        // every bit pattern is valid. The view keeps the unique borrow of `bytes`.
        let values = unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<T>(), bytes.len() / width)
        };
        f(values)
    })
}

fn read_f32(buf: &DeviceBuffer) -> Result<Vec<f32>, BackendError> {
    with_typed_mut::<f32, _>(buf, |s| s.to_vec())
}

fn read_bytes(buf: &DeviceBuffer) -> Result<Vec<u8>, BackendError> {
    with_buffer_slice(buf, <[u8]>::to_vec)
}

fn read_f32_range(buf: &DeviceBuffer, offset_bytes: usize, count: usize) -> Result<Vec<f32>, BackendError> {
    with_typed_mut::<f32, _>(buf, |dst| {
        let start = offset_bytes / 4;
        if dst.len() < start + count {
            return Err(BackendError::InvalidShape("read_f32_range out of bounds".into()));
        }
        Ok(dst[start..start + count].to_vec())
    })?
}

fn write_f32_range(buf: &DeviceBuffer, offset_bytes: usize, src: &[f32]) -> Result<(), BackendError> {
    with_typed_mut::<f32, _>(buf, |dst| {
        let start = offset_bytes / 4;
        if dst.len() < start + src.len() {
            return Err(BackendError::InvalidShape("write_f32_range out of bounds".into()));
        }
        dst[start..start + src.len()].copy_from_slice(src);
        Ok(())
    })?
}

/// Copy `src` to the front of `buf`, which must be large enough.
fn write_f32(buf: &DeviceBuffer, src: &[f32], op: &str) -> Result<(), BackendError> {
    with_typed_mut::<f32, _>(buf, |dst| {
        if dst.len() < src.len() {
            return Err(BackendError::InvalidShape(format!(
                "{op}: output holds {} values, needs {}",
                dst.len(),
                src.len()
            )));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    })?
}

fn invalid(msg: impl Into<String>) -> BackendError {
    BackendError::InvalidShape(msg.into())
}

fn cpu_erf(x: f32) -> f32 {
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

pub(crate) fn cpu_activate_code(mode: i32, x: f32) -> Result<f32, BackendError> {
    match mode {
        0 => Ok(x / (1.0 + (-x).exp())),
        1 => Ok(0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())),
        2 => Ok(0.5 * x * (1.0 + cpu_erf(x * std::f32::consts::FRAC_1_SQRT_2))),
        3 => Ok(x.max(0.0)),
        4 => {
            let r = x.max(0.0);
            Ok(r * r)
        }
        _ => Err(invalid(format!("unsupported activation mode {mode}"))),
    }
}

#[cfg(test)]
thread_local! {
    /// Epsilons seen by the fused add-norm ops on the CPU stream since the last take
    /// (test proof that the joined device path ran, and with which epsilon).
    static FUSED_NORM_EPS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn record_fused_norm_eps(eps: f32) {
    FUSED_NORM_EPS.with(|v| v.borrow_mut().push(eps));
}

#[cfg(test)]
pub(crate) fn take_fused_norm_eps() -> Vec<f32> {
    FUSED_NORM_EPS.with(|v| std::mem::take(&mut *v.borrow_mut()))
}

/// Host CPU backend device.
pub struct CpuBackend {
    capabilities: BackendCapabilities,
    /// Identity of a stand-in device (two CPU stand-ins with different budgets
    /// and storage types pass through here: expert uploads are converted by the
    /// owning backend's `expert_device_part`, so a stand-in that stores a
    /// different type converts differently and the helper path must compare by
    /// content after every promotion). 0 for the real CPU backend.
    #[cfg(test)]
    pub(crate) device_id_override: usize,
    /// Free-memory figure for `free_device_bytes` (`None` in production: the stand-in
    /// answers 0, unknown, like every backend that cannot report it). Tests set it to
    /// a small device-like figure, never the host RAM, so a grow-back sized from it
    /// proves the backend was asked.
    #[cfg(test)]
    free_bytes: std::sync::Mutex<Option<u64>>,
    /// Test switch (see `set_sync_failure_for_test`): makes `synchronize_device` fail, as a card
    /// backend whose synchronization breaks would. Production code never sets it.
    #[cfg(test)]
    sync_failure: std::sync::Mutex<Option<String>>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        let mut all_quants = vec![
            QuantType::F32,
            QuantType::F16,
            QuantType::BF16,
            QuantType::Q4_0,
            QuantType::Q4_1,
            QuantType::Q5_0,
            QuantType::Q5_1,
            QuantType::Q8_0,
            QuantType::Q8_1,
            QuantType::Q2_K,
            QuantType::Q3_K,
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
            QuantType::Q8_K,
            QuantType::IQ1_S,
            QuantType::Tq1_0,
            QuantType::Tq2_0,
            QuantType::IQ2_XXS,
            QuantType::IQ2_XS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ3_S,
            QuantType::IQ4_NL,
            QuantType::IQ4_XS,
            QuantType::Fp8E4m3,
            QuantType::Fp8E5m2,
            QuantType::Fp8Block,
            QuantType::NvFp4,
            QuantType::Q4Z32,
            QuantType::Q4Z64,
            QuantType::Q4Z128,
            QuantType::Nf4B64,
            QuantType::Nf4B128,
            QuantType::Fp4B64,
            QuantType::Fp4B128,
            QuantType::Int8Row,
            QuantType::Exl2,
            QuantType::Exl3,
        ];
        all_quants.extend(QuantType::mlx_affine_common());
        Self {
            #[cfg(test)]
            device_id_override: 0,
            capabilities: BackendCapabilities {
                name: "CPU".to_string(),
                supported_quants: all_quants,
                supports_rms_norm: true,
                supports_grouped_rms_norm: true,
                supports_layer_norm: true,
                supports_rope: true,
                supports_swiglu: true,
                supports_geglu: true,
                supports_paged_attention: true,
                supports_kv_cache_write: true,
                supports_embedding_lookup: true,
                supports_device_sampling: true,
                sample_on_device: true,
                supports_residual_add: true,
                supports_moe: true,
                max_batch_size: 1024,
                max_context: 131072,
            },
            #[cfg(test)]
            free_bytes: std::sync::Mutex::new(None),
            #[cfg(test)]
            sync_failure: std::sync::Mutex::new(None),
        }
    }

    /// Test switch: make every `synchronize_device` fail with this reason until cleared
    /// with `None` (the elastic shrink must then roll the segment back, never free it).
    #[cfg(test)]
    pub fn set_sync_failure_for_test(&self, reason: Option<&str>) {
        *self.sync_failure.lock().unwrap_or_else(|e| e.into_inner()) = reason.map(str::to_owned);
    }

    /// Test switch: the figure `free_device_bytes` answers (`None` = unknown, 0):
    /// proves an elastic grow-back asks the backend, never an inventory row.
    #[cfg(test)]
    pub fn set_free_bytes_for_test(&self, bytes: Option<u64>) {
        *self.free_bytes.lock().unwrap_or_else(|e| e.into_inner()) = bytes;
    }
}

impl Backend for CpuBackend {
    fn reads_visible_blocks_only(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn device_id(&self) -> usize {
        #[cfg(test)]
        {
            self.device_id_override
        }
        #[cfg(not(test))]
        {
            0
        }
    }

    fn free_device_bytes(&self) -> u64 {
        #[cfg(test)]
        {
            self.free_bytes.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or(0)
        }
        #[cfg(not(test))]
        {
            0
        }
    }

    fn capabilities(&self) -> &BackendCapabilities {
        &self.capabilities
    }

    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        Ok(Box::new(CpuStream::default()))
    }

    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        let id = CPU_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer::new(
            id,
            size,
            0,
            Arc::new(CpuBufferInner::new(size)),
        ))
    }

    fn free_buffer(&self, _buffer: DeviceBuffer) -> Result<(), BackendError> {
        // Drop cleans up memory automatically
        Ok(())
    }

    fn synchronize_device(&self) -> Result<(), BackendError> {
        // The CPU streams run their work synchronously on the calling thread, so
        // nothing is queued: every kernel that read a buffer has already finished.
        #[cfg(test)]
        if let Some(reason) = self.sync_failure.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Err(BackendError::DriverError(reason));
        }
        Ok(())
    }

    fn upload_pointer_table(&self, weights: &[&DeviceWeight]) -> Result<DeviceBuffer, BackendError> {
        let buffers: Vec<&DeviceBuffer> = weights.iter().map(|w| &w.buffer).collect();
        moe::buffer_table(self, &buffers)
    }

    fn moe_device_available(&self) -> bool {
        // The CPU backend stands in for the card in the tests: with `FLLM_CPU_MOE_GROUPED=1` (and
        // only `1`; `0` counts as off) the decoder takes exactly the grouped device path (routing
        // on the device, grouped kernels, per-expert tables), so the slot split is exercised
        // against the host reference. Off by default the CPU backend keeps its earlier behaviour
        // (no device MoE operations).
        std::env::var_os("FLLM_CPU_MOE_GROUPED").is_some_and(|v| v == "1")
    }

    fn moe_slot_ops_supported(&self) -> bool {
        // Every operation the slot path calls is implemented here; the env gate
        // above selects the grouped kernels, not the slot operations (the plain
        // per-expert path serves a slotted layer without them).
        true
    }

    fn moe_grouped_supported(&self, _quant_type: QuantType, _cols: usize, _block: usize) -> bool {
        true
    }

    fn moe_linear_supported(&self, _quant_type: QuantType, _cols: usize) -> bool {
        true
    }

    fn upload_pointer_table_opt(&self, entries: &[Option<&DeviceWeight>]) -> Result<DeviceBuffer, BackendError> {
        let buffers: Vec<Option<&DeviceBuffer>> = entries.iter().map(|w| w.map(|x| &x.buffer)).collect();
        moe::buffer_table_opt(self, &buffers)
    }

    fn upload_bias_table_opt(&self, entries: &[Option<&DeviceWeight>]) -> Result<DeviceBuffer, BackendError> {
        let mut buffers: Vec<Option<&DeviceBuffer>> = Vec::with_capacity(entries.len());
        for w in entries {
            buffers.push(match w {
                Some(x) => Some(x.bias.as_ref().ok_or_else(|| invalid("upload_bias_table_opt: weight without a bias"))?),
                None => None,
            });
        }
        moe::buffer_table_opt(self, &buffers)
    }

    fn write_pool_entry(&self, table: &DeviceBuffer, index: usize, buffer: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        let (id, offset) = match buffer {
            Some(b) => {
                // Keep the handle reachable through the registry, like `buffer_table_opt` does.
                if let Ok(mut map) = moe::registry_lock() {
                    map.insert(b.id, Arc::downgrade(&b.handle));
                }
                (b.id, b.offset as u64)
            }
            None => (0, 0),
        };
        self.write_table_entry16(table, index, id, offset)
    }

    fn write_table_entry16(&self, dst: &DeviceBuffer, index: usize, id: u64, offset: u64) -> Result<(), BackendError> {
        with_buffer_slice_mut(dst, |d| {
            let at = index * 16;
            let end = at + 16;
            if end > d.len() {
                return Err(invalid("write_table_entry16: past the end of the table"));
            }
            d[at..at + 8].copy_from_slice(&id.to_le_bytes());
            d[at + 8..end].copy_from_slice(&offset.to_le_bytes());
            Ok(())
        })?
    }

    fn write_table_entries(&self, dst: &DeviceBuffer, offset: usize, bytes: &[u8]) -> Result<(), BackendError> {
        with_buffer_slice_mut(dst, |d| {
            let end = offset.checked_add(bytes.len()).ok_or_else(|| invalid("write_table_entries: overflow"))?;
            if end > d.len() {
                return Err(invalid("write_table_entries: past the end of the table"));
            }
            d[offset..end].copy_from_slice(bytes);
            Ok(())
        })?
    }

    fn device_sync(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn upload_bias_table(&self, weights: &[&DeviceWeight]) -> Result<DeviceBuffer, BackendError> {
        let buffers: Vec<&DeviceBuffer> = weights
            .iter()
            .map(|w| w.bias.as_ref().ok_or_else(|| invalid("upload_bias_table: weight without a bias")))
            .collect::<Result<_, _>>()?;
        moe::buffer_table(self, &buffers)
    }

    #[cfg(test)]
    fn expert_device_part(
        &self,
        _name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        _cols: usize,
        _bias: Option<&[f32]>,
        _scale: f32,
        _input_scale: f32,
    ) -> Result<crate::backend::ExpertDevicePart, BackendError> {
        #[cfg(test)]
        PROBE_CONVERSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match PROBE_MODE.load(std::sync::atomic::Ordering::Relaxed) {
            PROBE_F16_AS_BF16 if quant_type == QuantType::F16 => {
                let other: Vec<u8> = raw_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|b| half::bf16::from_f32(half::f16::from_le_bytes([b[0], b[1]]).to_f32()).to_le_bytes())
                    .collect();
                Ok((QuantType::BF16, other, None))
            }
            PROBE_F16_AS_F32 if quant_type == QuantType::F16 => {
                let other: Vec<u8> = raw_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32().to_le_bytes())
                    .collect();
                Ok((QuantType::F32, other, None))
            }
            PROBE_Q8_0_GROWS if quant_type == QuantType::Q8_0 => {
                let mut other = raw_bytes.to_vec();
                other.resize(raw_bytes.len() + rows, 0);
                Ok((QuantType::Q8_0, other, None))
            }
            PROBE_Q8_0_EXTRA_SCALES if quant_type == QuantType::Q8_0 => {
                let scales: Vec<u8> = (0..rows).flat_map(|r| (1.0f32 + (r % 3) as f32 * 0.25).to_le_bytes()).collect();
                Ok((QuantType::Q8_0, raw_bytes.to_vec(), Some(scales)))
            }
            _ => Ok((quant_type, raw_bytes.to_vec(), None)),
        }
    }

    #[cfg(test)]
    fn upload_expert_device_part(
        &self,
        stream: &mut dyn crate::backend::Stream,
        dst: &mut crate::backend::DeviceBuffer,
        device_bytes: &[u8],
        extra: Option<&mut crate::backend::DeviceBuffer>,
        extra_bytes: Option<&[u8]>,
    ) -> Result<(), crate::backend::BackendError> {
        probe_upload_expert_device_part(stream, dst, device_bytes, extra, extra_bytes)
    }

    #[cfg(test)]
    fn upload_expert_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        // a device layout of the same size that differs from the file layout (a T4 stores
        // BF16 files as FP16; here the other way round). The host part is `expert_device_part`
        // above; the upload goes through it so both paths share the conversion.
        if PROBE_MODE.load(std::sync::atomic::Ordering::Relaxed) != PROBE_OFF {
            let (device_type, bytes, extra) = self.expert_device_part(name, raw_bytes, quant_type, rows, cols, bias, 1.0, 0.0)?;
            let mut weight = self.upload_weight(name, &bytes, device_type, rows, cols, bias)?;
            // Like the CUDA upload: the conversion's extra bytes ride
            // as the weight's `perm` buffer, so a load-time resident expert
            // carries them into its pool slot.
            if let Some(extra) = extra {
                let buf = self.allocate_buffer(extra.len().max(4))?;
                with_buffer_slice_mut(&buf, |dst| dst[..extra.len()].copy_from_slice(&extra))?;
                weight.perm = Some(buf);
            }
            return Ok(weight);
        }
        self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
    }

    fn upload_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        if crate::cpu_exl::handles(quant_type.to_gguf_type_id()) {
            crate::cpu_exl::validate(raw_bytes, quant_type.to_gguf_type_id(), rows, cols).map_err(|e| invalid(format!("{name}: {e}")))?;
        }
        let buffer = self.allocate_buffer(raw_bytes.len())?;
        with_buffer_slice_mut(&buffer, |dst| dst.copy_from_slice(raw_bytes))?;

        let bias_buf = if let Some(b) = bias {
            if b.len() != rows {
                return Err(invalid(format!(
                    "{name}: bias has {} values for {rows} rows",
                    b.len()
                )));
            }
            let buf = self.allocate_buffer(b.len() * 4)?;
            write_f32(&buf, b, "upload_weight")?;
            Some(buf)
        } else {
            None
        };

        Ok(DeviceWeight {
            name: name.to_string(),
            buffer,
            quant_type,
            rows,
            cols,
            bias: bias_buf,
            scale: 1.0,
            perm: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_kv_cache(
        &self,
        layers: usize,
        pool_blocks: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        kv_kind: i32,
    ) -> Result<DeviceKvCache, BackendError> {
        let (words_per_layer_k, words_per_layer_v) = DeviceKvCache::geometry(
            layers,
            pool_blocks,
            block_size,
            kv_heads,
            head_dim,
            value_dim,
            kv_kind,
        )?;
        let key_pool = self.allocate_buffer(layers * words_per_layer_k * 2)?;
        let value_pool = self.allocate_buffer(layers * words_per_layer_v * 2)?;

        Ok(DeviceKvCache {
            key_pool,
            value_pool,
            kv_kind,
            layers,
            pool_blocks,
            block_size,
            kv_heads,
            head_dim,
            value_dim,
            words_per_layer_k,
            words_per_layer_v,
            layout: None,
            layer_geoms: None,
        })
    }

    fn allocate_kv_cache_layered(
        &self,
        layers: usize,
        pool_blocks: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        kv_kind: i32,
        layout: Option<crate::kv_geometry::KvPoolLayout>,
        layer_geoms: Option<Vec<crate::config::LayerGeom>>,
    ) -> Result<DeviceKvCache, BackendError> {
        let (words_per_layer_k, words_per_layer_v) = DeviceKvCache::geometry(
            layers,
            pool_blocks,
            block_size,
            kv_heads,
            head_dim,
            value_dim,
            kv_kind,
        )?;
        let key_words = layout.as_ref().map_or(layers * words_per_layer_k, |l| l.key_total);
        let value_words = layout.as_ref().map_or(layers * words_per_layer_v, |l| l.value_total);
        let key_pool = self.allocate_buffer(key_words * 2)?;
        let value_pool = self.allocate_buffer(value_words * 2)?;

        Ok(DeviceKvCache {
            key_pool,
            value_pool,
            kv_kind,
            layers,
            pool_blocks,
            block_size,
            kv_heads,
            head_dim,
            value_dim,
            words_per_layer_k,
            words_per_layer_v,
            layout,
            layer_geoms,
        })
    }
}

/// One layer of a KV pool, addressed like `rust_decoder.rs` (see [`DeviceKvCache`]).
struct LayerCache<'a> {
    words: &'a [u16],
    layout: crate::kv_format::KvLayout,
}

impl<'a> LayerCache<'a> {
    fn new(words: &'a [u16], kv: &DeviceKvCache, key: bool) -> Self {
        let (k, v) = kv.layouts();
        Self { words, layout: if key { k } else { v } }
    }

    /// Value `c` (`head * dim + d`) of `slot`.
    fn value(&self, slot: usize, c: usize) -> f32 {
        self.layout.value(self.words, slot, c)
    }
}

/// Scalar paged attention covering every option of [`AttentionParams`]; the reference for
/// configurations the tiled kernel does not take (any head width, scale, soft cap, window,
/// chunk, sinks, ALiBi, key width != value width). Mirrors `attention_reference` in the decoder.
fn attention_scalar(
    q: &[f32],
    key: &LayerCache<'_>,
    value: &LayerCache<'_>,
    block_tables: &[i64],
    lengths: &[i64],
    p: &AttentionParams,
) -> Vec<f32> {
    let (dk, dv, heads) = (p.head_dim, p.value_dim, p.num_heads);
    let group = heads / p.num_kv_heads;
    let mut out = vec![0.0f32; lengths.len() * heads * dv];
    let mut scores = Vec::new();
    for (r, &len) in lengths.iter().enumerate() {
        let n = (len as usize).max(1);
        let start = match (p.chunk, p.window) {
            (Some(c), _) => (n - 1) / c * c,
            (None, Some(w)) => n.saturating_sub(w),
            (None, None) => 0,
        };
        let slot_of = |pos: usize| {
            block_tables[r * p.stride + pos / p.block_size] as usize * p.block_size
                + pos % p.block_size
        };
        for h in 0..heads {
            let kh = h / group;
            let query = &q[(r * heads + h) * dk..(r * heads + h + 1) * dk];
            scores.clear();
            for pos in start..n {
                let slot = slot_of(pos);
                let mut s = 0.0f32;
                for (d, &qv) in query.iter().enumerate() {
                    s += qv * key.value(slot, kh * dk + d);
                }
                s *= p.scale;
                if let Some(slopes) = &p.alibi_slopes {
                    s += slopes[h] * (pos as f32 - (n - 1) as f32);
                }
                if let Some(cap) = p.softcap {
                    s = cap * (s / cap).tanh();
                }
                scores.push(s);
            }
            let sink = p.sinks.as_ref().map(|s| s[h]);
            let max = scores
                .iter()
                .copied()
                .fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
            let mut sum = sink.map_or(0.0, |s| (s - max).exp());
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            let head_out = &mut out[(r * heads + h) * dv..(r * heads + h + 1) * dv];
            for (i, &w) in scores.iter().enumerate() {
                let slot = slot_of(start + i);
                let w = w / sum;
                for (d, o) in head_out.iter_mut().enumerate() {
                    *o += w * value.value(slot, kh * dv + d);
                }
            }
        }
    }
    out
}

/// Execution stream for host CPU.
#[derive(Default)]
pub struct CpuStream {
    /// Bytes of the asynchronous downloads queued in slots 0 and 1, waiting
    /// for `download_collect` (the stand-in copies at queue time, so the
    /// host bytes are already final; the slot only tracks what is pending).
    pub pending: [usize; 2],
    /// Test builds: host copies counted on this stream, so a test can prove a path stayed on the "device"
    /// (no download/upload between kernels) instead of staging through host memory.
    #[cfg(test)]
    pub copies: CopyCounters,
    /// Test builds: the block tables and lengths seen since `begin_step`, by address and length, with their contents.
    #[cfg(test)]
    step_arrays: Option<Vec<(usize, Vec<i64>)>>,
}

/// Host copies of one CPU stand-in stream (test builds only).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CopyCounters {
    pub uploads: usize,
    pub upload_bytes: usize,
    pub downloads: usize,
    pub download_bytes: usize,
}

#[cfg(test)]
impl CpuStream {
    /// CUDA and HIP stage a host array once per `begin_step` and know it by its address and size: an array that is written again within a
    /// step would be read in its old state there.
    fn check_step_array(&mut self, array: &[i64]) {
        let Some(seen) = self.step_arrays.as_mut() else { return };
        match seen.iter().find(|(at, old)| *at == array.as_ptr() as usize && old.len() == array.len()) {
            Some((_, old)) => assert!(old == array, "a block table changed within a step without a new begin_step"),
            None => seen.push((array.as_ptr() as usize, array.to_vec())),
        }
    }
}

impl Stream for CpuStream {
    #[cfg(test)]
    fn begin_step(&mut self) {
        self.step_arrays = Some(Vec::new());
    }

    #[cfg(test)]
    fn end_step(&mut self) {
        self.step_arrays = None;
    }

    fn synchronize(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    /// The stand-in's buffers live in host memory, so a device-pointer all-reduce is a direct call into the group
    /// over the buffer's own address: no download, no upload, exactly the shape the CUDA/HIP streams take. Only
    /// FP32 activations are reduced here (the stand-in's default); a narrow stream answers `Ok(false)` and the
    /// caller keeps its host path.
    fn device_all_reduce(&mut self, buf: &mut DeviceBuffer, len: usize, group: &dyn crate::comm::DeviceCollectives) -> Result<bool, BackendError> {
        if self.act_dtype() != crate::backend::act_dtype::ActDtype::F32 {
            return Ok(false);
        }
        if len * 4 > buf.size {
            return Err(BackendError::BufferError(format!("all-reduce of {len} values on a {} byte buffer", buf.size)));
        }
        with_buffer_slice_mut(buf, |bytes| -> Result<bool, BackendError> {
            let ptr = bytes.as_mut_ptr() as u64;
            group
                .all_reduce(ptr, len, crate::comm::DType::F32, 0)
                .map_err(BackendError::BufferError)?;
            Ok(true)
        })?
    }

    /// The stand-in's MLA latent slice: `latent[r] = kv_a[r][..kv_lora]` per row (the same data movement the
    /// CUDA kernel does; the CPU decoder's expanded MLA path runs on this stand-in in the parallel tests).
    fn mla_latent(&mut self, latent: &mut DeviceBuffer, kv_a: &DeviceBuffer, rows: usize, kv_lora: usize, width: usize) -> Result<(), BackendError> {
        if self.act_dtype() != crate::backend::act_dtype::ActDtype::F32 {
            return Err(BackendError::UnsupportedOperation("mla_latent (cpu stand-in is f32)".into()));
        }
        if kv_lora > width || latent.size < rows * kv_lora * 4 || kv_a.size < rows * width * 4 {
            return Err(BackendError::BufferError(format!("MLA latent copy: {rows} rows of width {width} into {} byte buffers", latent.size)));
        }
        with_typed_mut::<f32, _>(latent, |l| {
            with_typed_mut::<f32, _>(kv_a, |k| {
                for r in 0..rows {
                    l[r * kv_lora..(r + 1) * kv_lora].copy_from_slice(&k[r * width..r * width + kv_lora]);
                }
                Ok::<(), BackendError>(())
            })?
        })?
    }

    /// The stand-in's MLA assembly, mirroring the host layout (`mla_qkv_low`): queries and keys are
    /// `[rotary | content]`, the shared rotary part of every key is `kv_a[r][kv_lora..]`, and the value is
    /// the tail of the up-projection row.
    fn mla_assemble(
        &mut self,
        q: &mut DeviceBuffer,
        k: &mut DeviceBuffer,
        v: &mut DeviceBuffer,
        q_full: &DeviceBuffer,
        kv_a: &DeviceBuffer,
        kv: &DeviceBuffer,
        rows: usize,
        s: &crate::backend::MlaShape,
    ) -> Result<(), BackendError> {
        if self.act_dtype() != crate::backend::act_dtype::ActDtype::F32 {
            return Err(BackendError::UnsupportedOperation("mla_assemble (cpu stand-in is f32)".into()));
        }
        let dk = s.nope + s.rope;
        let per_head = s.nope + s.value;
        let width = s.kv_lora + s.rope;
        if q.size < rows * s.heads * dk * 4 || k.size < rows * s.heads * dk * 4 || v.size < rows * s.heads * s.value * 4 || q_full.size < rows * s.heads * dk * 4 || kv_a.size < rows * width * 4 || kv.size < rows * s.heads * per_head * 4 {
            return Err(BackendError::BufferError("MLA assembly: buffers smaller than the layer needs".into()));
        }
        with_typed_mut::<f32, _>(q, |qq| {
            with_typed_mut::<f32, _>(k, |kk| {
                with_typed_mut::<f32, _>(v, |vv| {
                    with_typed_mut::<f32, _>(q_full, |qf| {
                        with_typed_mut::<f32, _>(kv_a, |ka| {
                            with_typed_mut::<f32, _>(kv, |kvv| {
                                for r in 0..rows {
                                    let pe = &ka[r * width + s.kv_lora..(r + 1) * width];
                                    for h in 0..s.heads {
                                        let at = r * s.heads + h;
                                        let source = &qf[at * dk..(at + 1) * dk];
                                        qq[at * dk..at * dk + s.rope].copy_from_slice(&source[s.nope..]);
                                        qq[at * dk + s.rope..(at + 1) * dk].copy_from_slice(&source[..s.nope]);
                                        kk[at * dk..at * dk + s.rope].copy_from_slice(pe);
                                        let content = &kvv[at * per_head..(at + 1) * per_head];
                                        kk[at * dk + s.rope..(at + 1) * dk].copy_from_slice(&content[..s.nope]);
                                        vv[at * s.value..(at + 1) * s.value].copy_from_slice(&content[s.nope..]);
                                    }
                                }
                                Ok::<(), BackendError>(())
                            })?
                        })?
                    })?
                })?
            })?
        })?
    }

    /// The stand-in's all-gather over the buffers' own addresses (same shape as the all-reduce above).
    fn device_all_gather(
        &mut self,
        buf: &DeviceBuffer,
        len: usize,
        recv: &mut DeviceBuffer,
        group: &dyn crate::comm::DeviceCollectives,
    ) -> Result<bool, BackendError> {
        if self.act_dtype() != crate::backend::act_dtype::ActDtype::F32 {
            return Ok(false);
        }
        // the group size is read off the exactly-sized recv buffer (the trait carries no size query)
        let recv_values = recv.size / 4;
        if len == 0 {
            return Ok(true);
        }
        if !recv_values.is_multiple_of(len) {
            return Err(BackendError::BufferError(format!("all-gather recv buffer of {} values is not a whole multiple of the per-rank count {len}", recv_values)));
        }
        if len * 4 > buf.size {
            return Err(BackendError::BufferError(format!(
                "all-gather of {len} values per rank on {} / {} byte buffers",
                buf.size, recv.size
            )));
        }
        with_buffer_slice_mut(recv, |rbytes| {
            with_buffer_slice(buf, |sbytes| -> Result<bool, BackendError> {
                group
                    .all_gather(sbytes.as_ptr() as u64, rbytes.as_mut_ptr() as u64, len, crate::comm::DType::F32, 0)
                    .map_err(BackendError::BufferError)?;
                Ok(true)
            })
        })??
    }

    /// The stand-in's all-to-all over the buffers' own addresses (same shape as the all-reduce above).
    fn device_all_to_all(
        &mut self,
        send: &DeviceBuffer,
        send_counts: &[usize],
        recv: &mut DeviceBuffer,
        recv_counts: &[usize],
        group: &dyn crate::comm::DeviceCollectives,
    ) -> Result<bool, BackendError> {
        if self.act_dtype() != crate::backend::act_dtype::ActDtype::F32 {
            return Ok(false);
        }
        let send_total: usize = send_counts.iter().sum();
        let recv_total: usize = recv_counts.iter().sum();
        if send_total * 4 > send.size || recv_total * 4 > recv.size {
            return Err(BackendError::BufferError(format!(
                "all-to-all of {send_total} sent / {recv_total} received values on {} / {} byte buffers",
                send.size, recv.size
            )));
        }
        with_buffer_slice_mut(recv, |rbytes| {
            with_buffer_slice(send, |sbytes| -> Result<bool, BackendError> {
                group
                    .all_to_all(sbytes.as_ptr() as u64, send_counts, rbytes.as_mut_ptr() as u64, recv_counts, crate::comm::DType::F32, 0)
                    .map_err(BackendError::BufferError)?;
                Ok(true)
            })
        })??
    }

    fn upload(&mut self, dst: &mut DeviceBuffer, src: &[u8]) -> Result<(), BackendError> {
        #[cfg(test)]
        {
            self.copies.uploads += 1;
            self.copies.upload_bytes += src.len();
        }
        if src.len() > dst.size {
            return Err(BackendError::BufferError(format!(
                "upload overflow: src {} > dst {}",
                src.len(),
                dst.size
            )));
        }
        with_buffer_slice_mut(dst, |d| d[..src.len()].copy_from_slice(src))
    }

    fn download(&mut self, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError> {
        #[cfg(test)]
        {
            self.copies.downloads += 1;
            self.copies.download_bytes += dst.len();
        }
        if dst.len() > src.size {
            return Err(BackendError::BufferError(format!(
                "download overflow: dst {} > src {}",
                dst.len(),
                src.size
            )));
        }
        with_buffer_slice(src, |s| dst.copy_from_slice(&s[..dst.len()]))
    }

    fn download_async(&mut self, slot: usize, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError> {
        if slot > 1 {
            return Err(BackendError::BufferError(format!("download slot {slot} out of range (0 or 1)")));
        }
        if self.pending[slot] > 0 {
            return Err(BackendError::BufferError(format!("download slot {slot} still pending")));
        }
        self.download(dst, src)?;
        self.pending[slot] = dst.len();
        Ok(())
    }

    fn download_collect(&mut self, slot: usize, dst: &mut [u8]) -> Result<(), BackendError> {
        if slot > 1 {
            return Err(BackendError::BufferError(format!("download slot {slot} out of range (0 or 1)")));
        }
        if dst.len() < self.pending[slot] {
            return Err(BackendError::BufferError(format!(
                "download collect of {} bytes into a {} byte buffer",
                self.pending[slot],
                dst.len()
            )));
        }
        self.pending[slot] = 0;
        Ok(())
    }

    fn copy_buffer(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        let copy_len = dst.size.min(src.size);
        let src_data = with_buffer_slice(src, |s| s[..copy_len].to_vec())?;
        with_buffer_slice_mut(dst, |d| d[..copy_len].copy_from_slice(&src_data))
    }

    fn embedding_lookup(
        &mut self,
        out: &mut DeviceBuffer,
        ids: &[i64],
        weight: &DeviceWeight,
    ) -> Result<(), BackendError> {
        let hidden = weight.cols;
        if weight.rows == 0 || !weight.buffer.size.is_multiple_of(weight.rows) {
            return Err(invalid("embedding table size is not rows x row bytes"));
        }
        let row_bytes = weight.buffer.size / weight.rows;
        let kind_id = weight.quant_type.to_gguf_type_id();
        let weight_bytes = read_bytes(&weight.buffer)?;

        let mut values = Vec::with_capacity(ids.len() * hidden);
        for &id in ids {
            if id < 0 || id as usize >= weight.rows {
                return Err(invalid(format!("embedding token id {id} out of bounds")));
            }
            let row = &weight_bytes[id as usize * row_bytes..(id as usize + 1) * row_bytes];
            values.extend(
                crate::compute::dequantize(row, kind_id, hidden)
                    .map_err(BackendError::DriverError)?,
            );
        }
        write_f32(out, &values, "embedding_lookup")
    }

    fn rms_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
    ) -> Result<(), BackendError> {
        let w = read_f32(weight)?;
        let width = w.len();
        let mut values = read_f32(x)?;
        if width == 0 || !values.len().is_multiple_of(width) {
            return Err(invalid("rms_norm input is not rows of the weight width"));
        }
        for row in values.chunks_exact_mut(width) {
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps)
                .sqrt()
                .recip();
            for (val, &weight_val) in row.iter_mut().zip(&w) {
                *val *= inv * weight_val;
            }
        }
        write_f32(out, &values, "rms_norm")
    }

    fn rms_norm_grouped(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        groups: usize,
    ) -> Result<(), BackendError> {
        if groups == 0 {
            return Err(invalid("rms_norm_grouped requires groups > 0"));
        }
        let w = read_f32(weight)?;
        let width = w.len();
        if width == 0 || !width.is_multiple_of(groups) {
            return Err(invalid("rms_norm_grouped weight width is not divisible by groups"));
        }
        let mut values = read_f32(x)?;
        if !values.len().is_multiple_of(width) {
            return Err(invalid("rms_norm_grouped input is not rows of the weight width"));
        }
        let size = width / groups;
        for row in values.chunks_exact_mut(width) {
            for (chunk_x, chunk_w) in row.chunks_exact_mut(size).zip(w.chunks_exact(size)) {
                let inv = (chunk_x.iter().map(|v| v * v).sum::<f32>() / size as f32 + eps)
                    .sqrt()
                    .recip();
                for (val, &weight_val) in chunk_x.iter_mut().zip(chunk_w) {
                    *val *= inv * weight_val;
                }
            }
        }
        write_f32(out, &values, "rms_norm_grouped")
    }

    fn layer_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        eps: f32,
    ) -> Result<(), BackendError> {
        let w = read_f32(weight)?;
        let width = w.len();
        let b = bias.map(read_f32).transpose()?;
        if b.as_ref().is_some_and(|b| b.len() != width) {
            return Err(invalid("layer_norm bias width differs from weight"));
        }
        let mut values = read_f32(x)?;
        if width == 0 || !values.len().is_multiple_of(width) {
            return Err(invalid("layer_norm input is not rows of the weight width"));
        }
        for row in values.chunks_exact_mut(width) {
            let mean = row.iter().sum::<f32>() / width as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
            let inv = (var + eps).sqrt().recip();
            for (i, (val, &weight_val)) in row.iter_mut().zip(&w).enumerate() {
                let bias_val = b.as_ref().map_or(0.0, |bv| bv[i]);
                *val = (*val - mean) * inv * weight_val + bias_val;
            }
        }
        write_f32(out, &values, "layer_norm")
    }

    fn rope(
        &mut self,
        q: &mut DeviceBuffer,
        k: &mut DeviceBuffer,
        positions: &[usize],
        params: &RopeParams,
    ) -> Result<(), BackendError> {
        params.validate(positions, q.size, k.size)?;
        let half = params.rope_dim / 2;
        let rotate = |values: &mut [f32], heads: usize| {
            for (r, &pos) in positions.iter().enumerate() {
                let cos = &params.cos[pos * half..(pos + 1) * half];
                let sin = &params.sin[pos * half..(pos + 1) * half];
                for h in 0..heads {
                    let head = &mut values[(r * heads + h) * params.dim..][..params.rope_dim];
                    for d in 0..half {
                        let (a_idx, b_idx) = if params.neox {
                            (d, d + half)
                        } else {
                            (2 * d, 2 * d + 1)
                        };
                        let (a, b) = (head[a_idx], head[b_idx]);
                        head[a_idx] = a * cos[d] - b * sin[d];
                        head[b_idx] = b * cos[d] + a * sin[d];
                    }
                }
            }
        };
        with_typed_mut::<f32, _>(q, |values| rotate(values, params.heads))?;
        with_typed_mut::<f32, _>(k, |values| rotate(values, params.kv_heads))?;
        Ok(())
    }

    fn quantized_linear(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
    ) -> Result<(), BackendError> {
        let x_data = read_f32(x)?;
        let b_data = bias.map(read_f32).transpose()?;
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x_data.len().is_multiple_of(cols) {
            return Err(invalid("linear input dimensions do not match"));
        }
        if b_data.as_ref().is_some_and(|b| b.len() < rows) {
            return Err(invalid("linear bias shorter than the output rows"));
        }
        if fllm_gguf_probe::fp8b_type(weight.quant_type.to_gguf_type_id()) {
            // block-wise FP8: the CPU kernel decodes the codes with the scales of their tiles (the weights stay 8-bit)
            let w_bytes = read_bytes(&weight.buffer)?;
            let out_data = crate::cpu_fp8::linear(weight.quant_type.to_gguf_type_id(), &w_bytes, &x_data, rows, cols, b_data.as_deref())
                .map_err(BackendError::DriverError)?;
            return write_f32(out, &out_data, "quantized_linear");
        }
        let exl_kind = weight.quant_type.to_gguf_type_id();
        if crate::cpu_exl::handles(exl_kind) {
            // packed EXL2 / EXL3 blob: decoded group by group / tile by tile while multiplying, never expanded
            let result = with_buffer_slice(&weight.buffer, |blob| crate::cpu_exl::linear(blob, exl_kind, &x_data, rows, cols, b_data.as_deref()))?;
            return write_f32(out, &result.map_err(BackendError::DriverError)?, "quantized_linear");
        }
        if weight.quant_type == QuantType::Fp8Marlin {
            let w_bytes = read_bytes(&weight.buffer)?;
            let batch = x_data.len() / cols;
            if w_bytes.len() != rows * cols + rows * 2 {
                return Err(invalid(format!("FP8M weight size mismatch: {} vs {}", w_bytes.len(), rows * cols + rows * 2)));
            }
            let (weight_bytes, scale_bytes) = w_bytes.split_at(rows * cols);
            let mut out_data = vec![0.0f32; batch * rows];
            for r in 0..rows {
                let s_bytes = [scale_bytes[r * 2], scale_bytes[r * 2 + 1]];
                let scale = half::f16::from_le_bytes(s_bytes).to_f32();
                let r_w = &weight_bytes[r * cols..(r + 1) * cols];
                let w_row: Vec<f32> = r_w.iter().map(|&b| {
                    let sign = if b & 0x80 == 0 { 1.0 } else { -1.0 };
                    let exp = (b >> 3) & 0x0f;
                    let mant = b & 0x07;
                    let f = if exp == 0 {
                        sign * (mant as f32) * 2f32.powi(-9)
                    } else if exp == 0x0f && mant == 0x07 {
                        f32::NAN
                    } else {
                        sign * (1.0 + mant as f32 / 8.0) * 2f32.powi(exp as i32 - 7)
                    };
                    f * scale
                }).collect();
                for b in 0..batch {
                    let mut sum = 0.0f32;
                    let x_row = &x_data[b * cols..(b + 1) * cols];
                    for (&xv, &wv) in x_row.iter().zip(&w_row) {
                        sum += xv * wv;
                    }
                    if let Some(bias_vec) = &b_data {
                        sum += bias_vec[r];
                    }
                    out_data[b * rows + r] = sum;
                }
            }
            return write_f32(out, &out_data, "quantized_linear");
        }
        let has_perm = weight.quant_type.is_q4zp() || weight.quant_type.is_q8zp();
        let perm_bytes = if has_perm { cols * 4 } else { 0 };
        if weight.buffer.size < perm_bytes || !(weight.buffer.size - perm_bytes).is_multiple_of(rows) {
            return Err(invalid("linear weight size is not rows x row bytes (+ perm)"));
        }
        let batch = x_data.len() / cols;
        let row_bytes = (weight.buffer.size - perm_bytes) / rows;
        let kind = match weight.quant_type {
            QuantType::Q4ZP32 => 0x8000_0010,
            QuantType::Q4ZP64 => 0x8000_0011,
            QuantType::Q4ZP128 => 0x8000_0012,
            QuantType::Other(0x8000_001C) => 0x8000_0018,
            QuantType::Other(0x8000_001D) => 0x8000_0019,
            QuantType::Other(0x8000_001E) => 0x8000_001A,
            _ => weight.quant_type.to_gguf_type_id(),
        };
        let w_bytes = read_bytes(&weight.buffer)?;
        if weight.quant_type.is_bnb() {
            // NF4 / FP4 / int8 blocks: the packed-weight kernel (f32 activations), the dequantizing loop below when the shape does not fit
            let bias = b_data.as_deref().map(|b| &b[..rows]);
            if let Some(values) = crate::cpu_bnb::linear(&w_bytes, kind, &x_data, rows, cols, bias) {
                return write_f32(out, &values, "quantized_linear");
            }
        }
        let perm: Option<Vec<usize>> = if has_perm {
            let p_bytes = &w_bytes[rows * row_bytes..];
            Some((0..cols).map(|c| u32::from_le_bytes(p_bytes[c * 4..(c + 1) * 4].try_into().unwrap()) as usize).collect())
        } else {
            None
        };

        // Probe extras: a `perm` buffer of per-row f32 scales (the
        // FP8M stand-in shape) scales each output row. Production kinds carry
        // their perm in the weight buffer (`has_perm` below), never here, and
        // the probe mode is off outside tests.
        #[cfg(test)]
        let probe_scales: Option<Vec<f32>> = if PROBE_MODE.load(std::sync::atomic::Ordering::Relaxed) == PROBE_Q8_0_EXTRA_SCALES {
            match weight.perm.as_ref() {
                Some(p) => Some(read_f32(p)?),
                None => None,
            }
        } else {
            None
        };
        #[cfg(not(test))]
        let probe_scales: Option<Vec<f32>> = None;
        // One weight row at a time keeps the dequantized copy at cols values.
        let mut out_data = vec![0.0f32; batch * rows];
        for r in 0..rows {
            let w_row = crate::compute::dequantize(
                &w_bytes[r * row_bytes..(r + 1) * row_bytes],
                kind,
                cols,
            )
            .map_err(BackendError::DriverError)?;
            for b in 0..batch {
                let mut sum = 0.0f32;
                if let Some(p) = &perm {
                    for (c, &wv) in w_row.iter().enumerate() {
                        sum += x_data[b * cols + p[c]] * wv;
                    }
                } else {
                    for (xv, wv) in x_data[b * cols..(b + 1) * cols].iter().zip(&w_row) {
                        sum += xv * wv;
                    }
                }
                if let Some(bias_vec) = &b_data {
                    sum += bias_vec[r];
                }
                if let Some(scales) = &probe_scales {
                    sum *= scales.get(r).copied().unwrap_or(1.0);
                }
                out_data[b * rows + r] = sum;
            }
        }
        write_f32(out, &out_data, "quantized_linear")
    }

    fn swiglu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        let g = read_f32(gate)?;
        let u = read_f32(up)?;
        if g.len() != u.len() {
            return Err(invalid("swiglu gate and up dimensions mismatch"));
        }
        let values: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        write_f32(out, &values, "swiglu")
    }

    fn geglu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        let g = read_f32(gate)?;
        let u = read_f32(up)?;
        if g.len() != u.len() {
            return Err(invalid("geglu gate and up dimensions mismatch"));
        }
        // Tanh approximation, identical to the decoder's `gelu_tanh`.
        let values: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&g, &u)| {
                0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044_715 * g * g * g)).tanh()) * u
            })
            .collect();
        write_f32(out, &values, "geglu")
    }

    fn supports_arch_ops(&self) -> bool {
        true
    }

    fn activation(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        mode: i32,
    ) -> Result<(), BackendError> {
        let src = read_f32(x)?;
        let values: Vec<f32> = src
            .iter()
            .map(|&v| cpu_activate_code(mode, v))
            .collect::<Result<Vec<_>, _>>()?;
        write_f32(out, &values, "activation")
    }

    fn supports_xielu(&self) -> bool {
        true
    }

    fn xielu(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, params: [f32; 4]) -> Result<(), BackendError> {
        let [alpha_p, alpha_n, beta, eps] = params;
        let values: Vec<f32> = read_f32(x)?
            .iter()
            .map(|&v| if v > 0.0 { alpha_p * v * v + beta * v } else { (v.min(eps).exp_m1() - v) * alpha_n + beta * v })
            .collect();
        write_f32(out, &values, "xielu")
    }

    fn activation_glu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        mode: i32,
    ) -> Result<(), BackendError> {
        let g = read_f32(gate)?;
        let u = read_f32(up)?;
        if g.len() != u.len() {
            return Err(invalid("activation_glu gate and up dimensions mismatch"));
        }
        let values: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&g, &u)| cpu_activate_code(mode, g).map(|a| a * u))
            .collect::<Result<Vec<_>, _>>()?;
        write_f32(out, &values, "activation_glu")
    }

    fn clamp(&mut self, x: &mut DeviceBuffer, limit: f32) -> Result<(), BackendError> {
        with_typed_mut::<f32, _>(x, |vals| {
            for v in vals {
                *v = v.clamp(-limit, limit);
            }
        })
    }

    fn supports_head_gate(&self) -> bool {
        true
    }

    fn head_gate_mul(
        &mut self,
        x: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        dv: usize,
        softplus_beta: Option<f32>,
    ) -> Result<(), BackendError> {
        let g = read_f32(gate)?;
        if dv == 0 {
            return Err(invalid("head_gate_mul dv must be positive"));
        }
        let gates: Vec<f32> = g
            .iter()
            .map(|&v| match softplus_beta {
                None => 1.0 / (1.0 + (-v).exp()),
                Some(beta) => {
                    let bv = beta * v;
                    let sp = if bv > 20.0 { bv } else { bv.exp().ln_1p() };
                    sp / beta
                }
            })
            .collect();
        with_typed_mut::<f32, _>(x, |vals| {
            for (i, v) in vals.iter_mut().enumerate() {
                if let Some(&w) = gates.get(i / dv) {
                    *v *= w;
                }
            }
        })
    }

    fn scale_inplace(&mut self, x: &mut DeviceBuffer, factor: f32) -> Result<(), BackendError> {
        with_typed_mut::<f32, _>(x, |vals| {
            for v in vals {
                *v *= factor;
            }
        })
    }

    fn logit_row_scale_inplace(&mut self, x: &mut DeviceBuffer, scales: &DeviceBuffer, rows: usize, cols: usize) -> Result<(), BackendError> {
        if x.size != rows * cols * 4 || scales.size != cols * 4 {
            return Err(crate::backend::BackendError::InvalidShape("logit row scale shape mismatch".into()));
        }
        let s = read_f32(scales)?;
        with_typed_mut::<f32, _>(x, |vals| {
            for row in vals.chunks_exact_mut(cols) {
                for (v, &f) in row.iter_mut().zip(s.iter()) {
                    *v *= f;
                }
            }
        })
    }

    fn supports_logit_row_scale(&self) -> bool {
        true
    }

    fn supports_glu_clamped(&self) -> bool {
        true
    }

    fn glu_clamped(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        kind: crate::backend::ClampedGlu,
    ) -> Result<(), BackendError> {
        let g = read_f32(gate)?;
        let u = read_f32(up)?;
        if g.len() != u.len() {
            return Err(invalid("glu_clamped gate and up dimensions mismatch"));
        }
        let values: Vec<f32> = match kind {
            crate::backend::ClampedGlu::Clamp(limit) => g
                .iter()
                .zip(&u)
                .map(|(&gv, &uv)| {
                    let gc = gv.min(limit);
                    gc / (1.0 + (-gc).exp()) * uv.clamp(-limit, limit)
                })
                .collect(),
            crate::backend::ClampedGlu::Situ(beta, linear_beta) => g
                .iter()
                .zip(&u)
                .map(|(&gv, &uv)| {
                    let up = if linear_beta > 0.0 { linear_beta * (uv / linear_beta).tanh() } else { uv };
                    beta * (gv / beta).tanh() / (1.0 + (-gv).exp()) * up
                })
                .collect(),
        };
        write_f32(out, &values, "glu_clamped")
    }

    fn zero_buffer(&mut self, buf: &mut DeviceBuffer) -> Result<(), BackendError> {
        with_buffer_slice_mut(buf, |bytes| bytes.fill(0))
    }

    fn gather_rows(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        idx: &[i32],
        weights: Option<&[f32]>,
        row_len: usize,
    ) -> Result<(), BackendError> {
        let s = read_f32(src)?;
        let mut out = Vec::with_capacity(idx.len() * row_len);
        for (i, &row) in idx.iter().enumerate() {
            if row < 0 {
                return Err(invalid("gather_rows negative index"));
            }
            let start = row as usize * row_len;
            let slice = s.get(start..start + row_len).ok_or_else(|| invalid("gather_rows index out of bounds"))?;
            if let Some(ws) = weights {
                let w = ws.get(i).copied().unwrap_or(1.0);
                out.extend(slice.iter().map(|&v| v * w));
            } else {
                out.extend_from_slice(slice);
            }
        }
        write_f32(dst, &out, "gather_rows")
    }

    fn scatter_add_rows(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        idx: &[i32],
        weights: Option<&[f32]>,
        row_len: usize,
    ) -> Result<(), BackendError> {
        let s = read_f32(src)?;
        with_typed_mut::<f32, _>(dst, |out| {
            for (i, &row) in idx.iter().enumerate() {
                if row < 0 {
                    return Err(invalid("scatter_add_rows negative index"));
                }
                let src_start = i * row_len;
                let dst_start = row as usize * row_len;
                let s_slice = s.get(src_start..src_start + row_len).ok_or_else(|| invalid("scatter_add_rows src out of range"))?;
                let d_slice = out.get_mut(dst_start..dst_start + row_len).ok_or_else(|| invalid("scatter_add_rows dst out of range"))?;
                let w = weights.and_then(|ws| ws.get(i).copied()).unwrap_or(1.0);
                for (d, &sv) in d_slice.iter_mut().zip(s_slice) {
                    *d += sv * w;
                }
            }
            Ok(())
        })?
    }

    fn supports_kda(&self, s: &crate::backend::KdaShape) -> bool {
        s.heads > 0 && s.head_dim > 0 && s.conv_kernel >= 2
    }

    fn kda_layer(
        &mut self,
        s: &crate::backend::KdaShape,
        w: &crate::backend::KdaWeights<'_>,
        runs: &[crate::backend::DeltaRun<'_>],
        state_offset: usize,
        qkv: &DeviceBuffer,
        forget: &DeviceBuffer,
        beta: &DeviceBuffer,
        gate: &DeviceBuffer,
        _mixed: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let width = s.heads * s.head_dim;
        let conv_dim = s.conv_dim();
        let conv_f32 = read_f32(w.conv)?;
        let dt_bias_f32 = read_f32(w.dt_bias)?;
        let rate_f32 = read_f32(w.rate)?;
        let norm_f32 = read_f32(w.norm)?;
        let qkv_f32 = read_f32(qkv)?;
        let forget_f32 = read_f32(forget)?;
        let beta_f32 = read_f32(beta)?;
        let gate_f32 = read_f32(gate)?;
        let layer_params = crate::cpu_kda::Layer {
            heads: s.heads,
            k_dim: s.head_dim,
            v_dim: s.head_dim,
            conv_kernel: s.conv_kernel,
            eps: s.eps,
            lower_bound: s.lower_bound,
            conv: &conv_f32,
            dt_bias: &dt_bias_f32,
            rate: &rate_f32,
            norm: &norm_f32,
        };
        let mut out_f32 = vec![0.0f32; rows * width];
        let rec_len = s.heads * s.head_dim * s.head_dim;
        let conv_len = conv_dim * (s.conv_kernel.saturating_sub(1));
        for run in runs {
            if run.rows == 0 {
                continue;
            }
            let start = run.first_row;
            let end = start + run.rows;
            let mut state_floats = read_f32_range(run.state, state_offset, rec_len + conv_len)?;
            if run.reset {
                state_floats.fill(0.0);
            }
            let (rec_state, conv_history) = state_floats.split_at_mut(rec_len);
            crate::cpu_kda::run(
                &layer_params,
                conv_history,
                rec_state,
                (
                    &qkv_f32[start * conv_dim..end * conv_dim],
                    &forget_f32[start * width..end * width],
                    &beta_f32[start * s.heads..end * s.heads],
                    &gate_f32[start * width..end * width],
                ),
                &mut out_f32[start * width..end * width],
                run.rows,
            );
            write_f32_range(run.state, state_offset, &state_floats)?;
        }
        write_f32(out, &out_f32, "kda_layer out")?;
        Ok(())
    }

    fn supports_copy_columns(&self) -> bool {
        true
    }

    fn copy_columns(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_stride: usize,
        dst_col: usize,
        src: &DeviceBuffer,
        rows: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        let values = read_f32(src)?;
        if dst_col + width > dst_stride || values.len() < rows * width {
            return Err(invalid("copy_columns operands do not fit"));
        }
        with_typed_mut::<f32, _>(dst, |out| {
            if out.len() < rows * dst_stride {
                return Err(invalid("copy_columns destination is too small"));
            }
            for r in 0..rows {
                out[r * dst_stride + dst_col..r * dst_stride + dst_col + width].copy_from_slice(&values[r * width..(r + 1) * width]);
            }
            Ok(())
        })?
    }

    fn supports_take_columns(&self) -> bool {
        true
    }

    fn take_columns(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        src_stride: usize,
        src_col: usize,
        rows: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        let values = read_f32(src)?;
        if src_col + width > src_stride || values.len() < rows * src_stride {
            return Err(invalid("take_columns operands do not fit"));
        }
        with_typed_mut::<f32, _>(dst, |out| {
            if out.len() < rows * width {
                return Err(invalid("take_columns destination is too small"));
            }
            for r in 0..rows {
                out[r * width..(r + 1) * width].copy_from_slice(&values[r * src_stride + src_col..r * src_stride + src_col + width]);
            }
            Ok(())
        })?
    }

    fn supports_rwkv(&self, s: &crate::backend::RwkvShape) -> bool {
        s.head_size > 0 && s.hidden.is_multiple_of(s.head_size)
    }

    fn rwkv_shift(
        &mut self,
        hidden: usize,
        runs: &[crate::backend::DeltaRun<'_>],
        shift_offset: usize,
        x: &DeviceBuffer,
        shift: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let x_f32 = read_f32(x)?;
        let mut out = read_f32(shift)?;
        for run in runs.iter().filter(|r| r.rows > 0) {
            let (a, b) = (run.first_row * hidden, (run.first_row + run.rows) * hidden);
            let mut previous = if run.reset { vec![0.0; hidden] } else { read_f32_range(run.state, shift_offset, hidden)? };
            crate::cpu_rwkv::shift(hidden, run.rows, &x_f32[a..b], &mut previous, &mut out[a..b]);
            write_f32_range(run.state, shift_offset, &previous)?;
        }
        write_f32(shift, &out, "rwkv_shift out")
    }

    fn rwkv_lerp(
        &mut self,
        hidden: usize,
        x: &DeviceBuffer,
        shift: &DeviceBuffer,
        mix: &DeviceBuffer,
        delta: Option<&DeviceBuffer>,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let (x, shift, mix) = (read_f32(x)?, read_f32(shift)?, read_f32(mix)?);
        let delta = delta.map(read_f32).transpose()?;
        let values: Vec<f32> = (0..x.len())
            .map(|i| x[i] + (shift[i] - x[i]) * (mix[i % hidden] + delta.as_ref().map_or(0.0, |d| d[i])))
            .collect();
        write_f32(out, &values, "rwkv_lerp out")
    }

    fn rwkv_act(&mut self, x: &mut DeviceBuffer, gate: Option<&DeviceBuffer>, mode: i32) -> Result<(), BackendError> {
        let gate = gate.map(read_f32).transpose()?;
        if mode == 4 && gate.is_none() {
            return Err(invalid("rwkv_act mode 4 needs a gate"));
        }
        with_typed_mut::<f32, _>(x, |xs| {
            for (i, v) in xs.iter_mut().enumerate() {
                *v = if mode == 4 { *v / (1.0 + (-gate.as_ref().map_or(0.0, |g| g[i])).exp()) } else { crate::cpu_rwkv::activate(mode, *v, 0.0) };
            }
        })
    }

    fn rwkv7_wkv(
        &mut self,
        s: &crate::backend::RwkvShape,
        w: &crate::backend::RwkvWeights<'_>,
        runs: &[crate::backend::DeltaRun<'_>],
        state_offset: usize,
        inputs: &crate::backend::Rwkv7Inputs<'_>,
        v_first: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let (norm_weight, norm_bias, k_k) = (read_f32(w.norm_weight)?, read_f32(w.norm_bias)?, read_f32(w.k_k)?);
        let k_a = read_f32(w.k_a.ok_or_else(|| invalid("rwkv7_wkv needs k_a"))?)?;
        let r_k = read_f32(w.r_k.ok_or_else(|| invalid("rwkv7_wkv needs r_k"))?)?;
        let p = crate::cpu_rwkv::Wkv { heads: s.heads(), n: s.head_size, eps: s.group_eps, norm_weight: &norm_weight, norm_bias: &norm_bias, k_k: &k_k, k_a: &k_a, r_k: &r_k };
        let (r, k, v, wd, a, gate) = (read_f32(inputs.r)?, read_f32(inputs.k)?, read_f32(inputs.v)?, read_f32(inputs.w)?, read_f32(inputs.a)?, read_f32(inputs.gate)?);
        let v_res = inputs.v_res.map(read_f32).transpose()?;
        let mut first = read_f32(v_first)?;
        let mut out_f32 = read_f32(out)?;
        let rec_len = s.heads() * s.head_size * s.head_size;
        let c = s.hidden;
        for run in runs.iter().filter(|r| r.rows > 0) {
            let (lo, hi) = (run.first_row * c, (run.first_row + run.rows) * c);
            let mut state = if run.reset { vec![0.0; rec_len] } else { read_f32_range(run.state, state_offset, rec_len)? };
            let rows = crate::cpu_rwkv::Inputs7 { r: &r[lo..hi], k: &k[lo..hi], v: &v[lo..hi], w: &wd[lo..hi], a: &a[lo..hi], v_res: v_res.as_ref().map(|t| &t[lo..hi]), gate: &gate[lo..hi] };
            crate::cpu_rwkv::wkv7(&p, &mut state, run.rows, &rows, &mut first[lo..hi], &mut out_f32[lo..hi]);
            write_f32_range(run.state, state_offset, &state)?;
        }
        write_f32(v_first, &first, "rwkv7_wkv v_first")?;
        write_f32(out, &out_f32, "rwkv7_wkv out")
    }

    fn rwkv6_wkv(
        &mut self,
        s: &crate::backend::RwkvShape,
        w: &crate::backend::RwkvWeights<'_>,
        runs: &[crate::backend::DeltaRun<'_>],
        state_offset: usize,
        r: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        decay: &DeviceBuffer,
        gate: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let (norm_weight, norm_bias, first) = (read_f32(w.norm_weight)?, read_f32(w.norm_bias)?, read_f32(w.k_k)?);
        let p = crate::cpu_rwkv::Wkv { heads: s.heads(), n: s.head_size, eps: s.group_eps, norm_weight: &norm_weight, norm_bias: &norm_bias, k_k: &first, k_a: &[], r_k: &[] };
        let (r, k, v, decay, gate) = (read_f32(r)?, read_f32(k)?, read_f32(v)?, read_f32(decay)?, read_f32(gate)?);
        let mut out_f32 = read_f32(out)?;
        let rec_len = s.heads() * s.head_size * s.head_size;
        let c = s.hidden;
        for run in runs.iter().filter(|r| r.rows > 0) {
            let (lo, hi) = (run.first_row * c, (run.first_row + run.rows) * c);
            let mut state = if run.reset { vec![0.0; rec_len] } else { read_f32_range(run.state, state_offset, rec_len)? };
            let rows = crate::cpu_rwkv::Inputs6 { r: &r[lo..hi], k: &k[lo..hi], v: &v[lo..hi], w: &decay[lo..hi], gate: &gate[lo..hi] };
            crate::cpu_rwkv::wkv6(&p, &mut state, run.rows, &rows, &mut out_f32[lo..hi]);
            write_f32_range(run.state, state_offset, &state)?;
        }
        write_f32(out, &out_f32, "rwkv6_wkv out")
    }

    fn residual_add(
        &mut self,
        x: &mut DeviceBuffer,
        residual: &DeviceBuffer,
        scale: f32,
    ) -> Result<(), BackendError> {
        let res = read_f32(residual)?;
        with_typed_mut::<f32, _>(x, |xv| {
            if res.len() < xv.len() {
                return Err(invalid("residual shorter than its target"));
            }
            for (x_val, &r_val) in xv.iter_mut().zip(&res) {
                *x_val += r_val * scale;
            }
            Ok(())
        })?
    }

    /// Fused residual add + RMSNorm on the CPU stream: the same two passes in one call, so the
    /// joined device path the decoder prefers runs here too (the activation format of `next` is
    /// F32 on this stream, so no conversion is owed).
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        scale: f32,
        weight: &DeviceBuffer,
        eps: f32,
        out: &mut DeviceBuffer,
        _next: Option<&DeviceWeight>,
    ) -> Result<bool, BackendError> {
        #[cfg(test)]
        crate::backend::cpu::record_fused_norm_eps(eps);
        self.residual_add(x, branch, scale)?;
        self.rms_norm(out, x, weight, eps)?;
        Ok(true)
    }

    /// `quantized_linear_add_norm` on the CPU stream, composed from its own GEMM, residual add
    /// and norm (see `add_rms_norm`).
    #[allow(clippy::too_many_arguments)]
    fn quantized_linear_add_norm(
        &mut self,
        residual: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
        scale: f32,
        norm: &DeviceBuffer,
        eps: f32,
        out: &mut DeviceBuffer,
        _next: Option<&DeviceWeight>,
    ) -> Result<bool, BackendError> {
        #[cfg(test)]
        crate::backend::cpu::record_fused_norm_eps(eps);
        let rows = read_f32(x)?.len() / weight.cols.max(1);
        let mut branch = DeviceBuffer::new(
            0,
            weight.rows * rows * 4,
            0,
            std::sync::Arc::new(CpuBufferInner::new(weight.rows * rows * 4)),
        );
        self.quantized_linear(&mut branch, x, weight, bias)?;
        self.residual_add(residual, &branch, scale)?;
        self.rms_norm(out, residual, norm, eps)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_encoder(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        cu_seqlens: &[i32],
        batch_size: usize,
        total_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window: Option<usize>,
        global_tokens: Option<&[i32]>,
    ) -> Result<(), BackendError> {
        let q_f32 = read_f32(q)?;
        let k_f32 = read_f32(k)?;
        let v_f32 = read_f32(v)?;
        let mut out_f32 = vec![0.0f32; total_tokens * heads * head_dim];

        let gqa_ratio = heads / kv_heads;
        for b in 0..batch_size {
            let start = cu_seqlens[b] as usize;
            let end = cu_seqlens[b + 1] as usize;
            let seq_len = end - start;
            for i in 0..seq_len {
                let token_idx = start + i;
                let i_global = global_tokens.is_some_and(|g| g.contains(&(token_idx as i32)));
                for h in 0..heads {
                    let kh = h / gqa_ratio;
                    let q_vec = &q_f32[token_idx * heads * head_dim + h * head_dim..token_idx * heads * head_dim + (h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(seq_len);
                    let mut max_score = -1e38f32;
                    for j in 0..seq_len {
                        let key_idx = start + j;
                        let mut visible = true;
                        if let Some(win) = window {
                            if win > 0 && win < seq_len {
                                let j_global = global_tokens.is_some_and(|g| g.contains(&(key_idx as i32)));
                                if !i_global && !j_global {
                                    let dist = (i as isize - j as isize).unsigned_abs();
                                    if dist > (win / 2) {
                                        visible = false;
                                    }
                                }
                            }
                        }
                        if visible {
                            let k_vec = &k_f32[key_idx * kv_heads * head_dim + kh * head_dim..key_idx * kv_heads * head_dim + (kh + 1) * head_dim];
                            let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &b)| a * b).sum();
                            let s = dot * scale;
                            scores.push((j, s));
                            if s > max_score {
                                max_score = s;
                            }
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    let mut exps = Vec::with_capacity(scores.len());
                    for &(j, s) in &scores {
                        let e = (s - max_score).exp();
                        exps.push((j, e));
                        sum_exp += e;
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    let out_slice = &mut out_f32[token_idx * heads * head_dim + h * head_dim..token_idx * heads * head_dim + (h + 1) * head_dim];
                    for &(j, e) in &exps {
                        let weight = e * inv_sum;
                        let key_idx = start + j;
                        let v_vec = &v_f32[key_idx * kv_heads * head_dim + kh * head_dim..key_idx * kv_heads * head_dim + (kh + 1) * head_dim];
                        for d in 0..head_dim {
                            out_slice[d] += weight * v_vec[d];
                        }
                    }
                }
            }
        }
        write_f32(out, &out_f32, "attn_encoder")
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_encoder_causal(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        valid_mask: Option<&[u8]>,
    ) -> Result<(), BackendError> {
        let q_f32 = read_f32(q)?;
        let k_f32 = read_f32(k)?;
        let v_f32 = read_f32(v)?;
        let gqa = heads / kv_heads;
        let mut out_f32 = vec![0.0f32; seq_len * heads * head_dim];
        for qi in 0..seq_len {
            for h in 0..heads {
                let kh = h / gqa;
                let q_vec = &q_f32[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                let dst = &mut out_f32[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for ki in 0..=qi {
                    if valid_mask.is_some_and(|mask| mask[ki] == 0) {
                        continue;
                    }
                    let k_vec = &k_f32[(ki * kv_heads + kh) * head_dim..(ki * kv_heads + kh + 1) * head_dim];
                    let score = crate::image_gen::ops::dot_f32(q_vec, k_vec) * scale;
                    let v_vec = &v_f32[(ki * kv_heads + kh) * head_dim..(ki * kv_heads + kh + 1) * head_dim];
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
        }
        write_f32(out, &out_f32, "attn_encoder_causal")
    }

    fn adaln_modulate(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        let xv = read_f32(x)?;
        let sv = read_f32(scale)?;
        if xv.len() < rows * dim || sv.len() < dim {
            return Err(invalid("adaln_modulate buffer smaller than rows x dim / dim"));
        }
        let mut out_f32 = vec![0.0f32; rows * dim];
        for r in 0..rows {
            for c in 0..dim {
                out_f32[r * dim + c] = xv[r * dim + c] * (1.0 + sv[c]);
            }
        }
        write_f32(out, &out_f32, "adaln_modulate")
    }

    fn tanh_gate_residual(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        let bv = read_f32(branch)?;
        let gv = read_f32(gate)?;
        if bv.len() < rows * dim || gv.len() < dim {
            return Err(invalid("tanh_gate_residual buffer smaller than rows x dim / dim"));
        }
        with_typed_mut::<f32, _>(x, |xv| {
            if xv.len() < rows * dim {
                return Err(invalid("tanh_gate_residual target smaller than rows x dim"));
            }
            for r in 0..rows {
                for c in 0..dim {
                    xv[r * dim + c] += gv[c].tanh() * bv[r * dim + c];
                }
            }
            Ok(())
        })?
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_nchw(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        pad: usize,
    ) -> Result<(), BackendError> {
        let xv = read_f32(x)?;
        let wv = read_f32(weight)?;
        let bv = read_f32(bias)?;
        let res = crate::image_gen::ops::conv2d_nchw(&xv, c_in, h, w, &wv, &bv, c_out, kh, kw, pad);
        write_f32(out, &res, "conv2d_nchw")
    }

    #[allow(clippy::too_many_arguments)]
    fn group_norm_nchw(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
        num_groups: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let xv = read_f32(x)?;
        let wv = read_f32(weight)?;
        let bv = read_f32(bias)?;
        let res = crate::image_gen::ops::group_norm_nchw(&xv, c, h, w, num_groups, &wv, &bv, eps);
        write_f32(out, &res, "group_norm_nchw")
    }

    fn upsample_nearest_2x(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), BackendError> {
        let xv = read_f32(x)?;
        let res = crate::image_gen::ops::upsample_nearest_2x(&xv, c, h, w);
        write_f32(out, &res, "upsample_nearest_2x")
    }

    fn copy_range(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_off: usize,
        src: &DeviceBuffer,
        src_off: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        if src_off.checked_add(len).is_none_or(|e| e > src.size)
            || dst_off.checked_add(len).is_none_or(|e| e > dst.size)
        {
            return Err(invalid("copy_range out of bounds"));
        }
        let s = read_bytes(src)?;
        with_typed_mut::<u8, _>(dst, |d| {
            d[dst_off..dst_off + len].copy_from_slice(&s[src_off..src_off + len]);
            Ok(())
        })?
    }

    fn transpose_2d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let xv = read_f32(x)?;
        if xv.len() < rows * cols {
            return Err(invalid("transpose_2d input smaller than rows x cols"));
        }
        let mut out_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out_f32[c * rows + r] = xv[r * cols + c];
            }
        }
        write_f32(out, &out_f32, "transpose_2d")
    }

    fn relative_l1(&mut self, a: &DeviceBuffer, b: &DeviceBuffer, elems: usize) -> Result<f32, BackendError> {
        let (av, bv) = (read_f32(a)?, read_f32(b)?);
        if av.len() < elems || bv.len() < elems {
            return Err(invalid("relative_l1 buffer smaller than elems"));
        }
        Ok(crate::image_gen::step_cache::relative_l1(&av[..elems], &bv[..elems]))
    }

    fn row_add_broadcast(
        &mut self,
        x: &mut DeviceBuffer,
        bias: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        let bv = read_f32(bias)?;
        if bv.len() < dim {
            return Err(invalid("row_add_broadcast bias smaller than dim"));
        }
        with_typed_mut::<f32, _>(x, |xv| {
            if xv.len() < rows * dim {
                return Err(invalid("row_add_broadcast target smaller than rows x dim"));
            }
            for r in 0..rows {
                for c in 0..dim {
                    xv[r * dim + c] += bv[c];
                }
            }
            Ok(())
        })?
    }

    fn row_gate_residual(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        let bv = read_f32(branch)?;
        let gv = read_f32(gate)?;
        if bv.len() < rows * dim || gv.len() < dim {
            return Err(invalid("row_gate_residual buffer smaller than rows x dim / dim"));
        }
        with_typed_mut::<f32, _>(x, |xv| {
            if xv.len() < rows * dim {
                return Err(invalid("row_gate_residual target smaller than rows x dim"));
            }
            for r in 0..rows {
                for c in 0..dim {
                    xv[r * dim + c] += gv[c] * bv[r * dim + c];
                }
            }
            Ok(())
        })?
    }

    fn quick_gelu(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        let xv = read_f32(x)?;
        let y: Vec<f32> = xv.iter().map(|&v| v / (1.0 + (-1.702 * v).exp())).collect();
        write_f32(out, &y, "quick_gelu")
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_bias(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        bias: &DeviceBuffer,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let qf = read_f32(q)?;
        let kf = read_f32(k)?;
        let vf = read_f32(v)?;
        let bf = read_f32(bias)?;
        if bf.len() < heads * seq_len * seq_len {
            return Err(invalid("attn_bias bias smaller than heads x seq_len x seq_len"));
        }
        let gqa = heads / kv_heads;
        let mut out_f32 = vec![0.0f32; seq_len * heads * head_dim];
        for qi in 0..seq_len {
            for h in 0..heads {
                let kh = h / gqa;
                let q_vec = &qf[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                let dst = &mut out_f32[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                let b_row = &bf[(h * seq_len + qi) * seq_len..(h * seq_len + qi + 1) * seq_len];
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for ki in 0..seq_len {
                    let k_vec = &kf[(ki * kv_heads + kh) * head_dim..(ki * kv_heads + kh + 1) * head_dim];
                    let score = crate::image_gen::ops::dot_f32(q_vec, k_vec) * scale + b_row[ki];
                    let v_vec = &vf[(ki * kv_heads + kh) * head_dim..(ki * kv_heads + kh + 1) * head_dim];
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
        }
        write_f32(out, &out_f32, "attn_bias")
    }

    fn wan_rope_3d(
        &mut self,
        x: &mut DeviceBuffer,
        cos_t: &DeviceBuffer,
        sin_t: &DeviceBuffer,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        if tokens == 0 || heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(invalid("wan_rope_3d: invalid dimensions"));
        }
        let half = head_dim / 2;
        let cf = read_f32(cos_t)?;
        let sf = read_f32(sin_t)?;
        if cf.len() < tokens * half || sf.len() < tokens * half {
            return Err(invalid("wan_rope_3d: cos/sin buffer too small"));
        }
        let mut xf = read_f32(x)?;
        if xf.len() < tokens * heads * head_dim {
            return Err(invalid("wan_rope_3d: x buffer too small"));
        }
        for tok in 0..tokens {
            let cs_base = tok * half;
            for h in 0..heads {
                let base = (tok * heads + h) * head_dim;
                for i in 0..half {
                    let c = cf[cs_base + i];
                    let s = sf[cs_base + i];
                    let x0 = xf[base + 2 * i];
                    let x1 = xf[base + 2 * i + 1];
                    xf[base + 2 * i] = x0 * c - x1 * s;
                    xf[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
        write_f32(x, &xf, "wan_rope_3d")
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_attn_cross(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        q_len: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        if q_len == 0 || kv_len == 0 || heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || head_dim == 0 {
            return Err(invalid("wan_attn_cross: invalid dimensions"));
        }
        let qf = read_f32(q)?;
        let kf = read_f32(k)?;
        let vf = read_f32(v)?;
        let total_q = q_len * heads * head_dim;
        let total_kv = kv_len * kv_heads * head_dim;
        if qf.len() < total_q || kf.len() < total_kv || vf.len() < total_kv {
            return Err(invalid("wan_attn_cross: input buffer too small"));
        }
        let mut out_f32 = vec![0.0f32; total_q];
        let gqa = heads / kv_heads;
        for qi in 0..q_len {
            for h in 0..heads {
                let kh = h / gqa;
                let q_vec = &qf[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                let dst = &mut out_f32[(qi * heads + h) * head_dim..(qi * heads + h + 1) * head_dim];
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for ki in 0..kv_len {
                    let k_vec = &kf[(ki * kv_heads + kh) * head_dim..(ki * kv_heads + kh + 1) * head_dim];
                    let score = crate::image_gen::ops::dot_f32(q_vec, k_vec) * scale;
                    let v_vec = &vf[(ki * kv_heads + kh) * head_dim..(ki * kv_heads + kh + 1) * head_dim];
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
        }
        write_f32(out, &out_f32, "wan_attn_cross")
    }

    fn wan_rms_norm_channel(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        channels: usize,
        spatial: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if channels == 0 || spatial == 0 {
            return Err(invalid("wan_rms_norm_channel: invalid dimensions"));
        }
        let xf = read_f32(x)?;
        let gf = read_f32(gamma)?;
        if xf.len() < channels * spatial || gf.len() < channels {
            return Err(invalid("wan_rms_norm_channel: buffer too small"));
        }
        let mut out_f32 = vec![0.0f32; channels * spatial];
        let sqrt_c = (channels as f32).sqrt();
        for s in 0..spatial {
            let mut sq = 0.0f64;
            for c in 0..channels {
                let v = f64::from(xf[c * spatial + s]);
                sq += v * v;
            }
            let norm = (sq.sqrt().max(f64::from(eps))) as f32;
            let scale = sqrt_c / norm;
            for c in 0..channels {
                out_f32[c * spatial + s] = xf[c * spatial + s] * scale * gf[c];
            }
        }
        write_f32(out, &out_f32, "wan_rms_norm_channel")
    }

    fn wan_modulate_token(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        shift: &DeviceBuffer,
        count: usize,
    ) -> Result<(), BackendError> {
        if count == 0 {
            return Ok(());
        }
        let xf = read_f32(x)?;
        let sc = read_f32(scale)?;
        let sh = read_f32(shift)?;
        if xf.len() < count || sc.len() < count || sh.len() < count {
            return Err(invalid("wan_modulate_token: buffer too small"));
        }
        let mut out_f32 = vec![0.0f32; count];
        for i in 0..count {
            out_f32[i] = xf[i] * (1.0 + sc[i]) + sh[i];
        }
        write_f32(out, &out_f32, "wan_modulate_token")
    }

    fn wan_gate_residual_token(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        count: usize,
    ) -> Result<(), BackendError> {
        if count == 0 {
            return Ok(());
        }
        let mut xf = read_f32(x)?;
        let bf = read_f32(branch)?;
        let gf = read_f32(gate)?;
        if xf.len() < count || bf.len() < count || gf.len() < count {
            return Err(invalid("wan_gate_residual_token: buffer too small"));
        }
        for i in 0..count {
            xf[i] += bf[i] * gf[i];
        }
        write_f32(x, &xf, "wan_gate_residual_token")
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_s2_pad1(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
    ) -> Result<(), BackendError> {
        let (xv, wv, bv) = (read_f32(x)?, read_f32(weight)?, read_f32(bias)?);
        if xv.len() < c_in * h * w || wv.len() < c_out * c_in * 9 || bv.len() < c_out {
            return Err(invalid("conv2d_s2_pad1: buffer too small"));
        }
        let res = crate::image_gen::ops::conv2d_s2_pad1(&xv, c_in, h, w, &wv, &bv, c_out);
        write_f32(out, &res, "conv2d_s2_pad1")
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_conv2d_s2_pad0101(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
    ) -> Result<(), BackendError> {
        if c_in == 0 || c_out == 0 || h < 2 || w < 2 {
            return Err(invalid("wan_conv2d_s2_pad0101: invalid dimensions"));
        }
        let h_out = (h + 1 - 3) / 2 + 1;
        let w_out = (w + 1 - 3) / 2 + 1;
        let xf = read_f32(x)?;
        let wf = read_f32(weight)?;
        let bf = match bias {
            Some(b) => Some(read_f32(b)?),
            None => None,
        };
        if xf.len() < c_in * h * w || wf.len() < c_out * c_in * 9 {
            return Err(invalid("wan_conv2d_s2_pad0101: buffer too small"));
        }
        if let Some(ref b) = bf {
            if b.len() < c_out {
                return Err(invalid("wan_conv2d_s2_pad0101: bias buffer too small"));
            }
        }
        let hw = h * w;
        let mut out_f32 = vec![0.0f32; c_out * h_out * w_out];
        for oc in 0..c_out {
            let b0 = bf.as_ref().map_or(0.0, |b| b[oc]);
            let w_oc = oc * c_in * 9;
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let mut sum = b0;
                    for ic in 0..c_in {
                        let x_ic = ic * hw;
                        let w_ic = w_oc + ic * 9;
                        for kh in 0..3 {
                            let iy = oy * 2 + kh;
                            if iy < h {
                                for kw in 0..3 {
                                    let ix = ox * 2 + kw;
                                    if ix < w {
                                        sum += xf[x_ic + iy * w + ix] * wf[w_ic + kh * 3 + kw];
                                    }
                                }
                            }
                        }
                    }
                    out_f32[(oc * h_out + oy) * w_out + ox] = sum;
                }
            }
        }
        write_f32(out, &out_f32, "wan_conv2d_s2_pad0101")
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_dup_up_3d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        in_c: usize,
        out_c: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
        df: usize,
    ) -> Result<(), BackendError> {
        if in_c == 0 || out_c == 0 || h == 0 || w == 0 || ft == 0 || fs == 0 || df >= ft {
            return Err(invalid("wan_dup_up_3d: invalid dimensions"));
        }
        let factor = ft * fs * fs;
        if !(out_c * factor).is_multiple_of(in_c) {
            return Err(invalid("wan_dup_up_3d: out_c * ft * fs * fs must be divisible by in_c"));
        }
        let repeats = (out_c * factor) / in_c;
        let ho = h * fs;
        let wo = w * fs;
        let xf = read_f32(x)?;
        if xf.len() < in_c * h * w {
            return Err(invalid("wan_dup_up_3d: input buffer too small"));
        }
        let mut out_f32 = vec![0.0f32; out_c * ho * wo];
        for oc in 0..out_c {
            for oh in 0..ho {
                let ih = oh / fs;
                let dh = oh - ih * fs;
                for ow in 0..wo {
                    let iw = ow / fs;
                    let dw = ow - iw * fs;
                    let rep_idx = (((oc * ft + df) * fs + dh) * fs) + dw;
                    let ic = rep_idx / repeats;
                    out_f32[(oc * ho + oh) * wo + ow] = xf[(ic * h + ih) * w + iw];
                }
            }
        }
        write_f32(out, &out_f32, "wan_dup_up_3d")
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_avg_down_3d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        in_c: usize,
        out_c: usize,
        t: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
    ) -> Result<(), BackendError> {
        if in_c == 0 || out_c == 0 || t == 0 || h == 0 || w == 0 || ft == 0 || fs == 0
            || !h.is_multiple_of(fs) || !w.is_multiple_of(fs)
        {
            return Err(invalid("wan_avg_down_3d: invalid dimensions"));
        }
        let factor = ft * fs * fs;
        if !(in_c * factor).is_multiple_of(out_c) {
            return Err(invalid("wan_avg_down_3d: in_c * ft * fs * fs must be divisible by out_c"));
        }
        let pad_t = (ft - (t % ft)) % ft;
        let to = (t + pad_t) / ft;
        let ho = h / fs;
        let wo = w / fs;
        let group_size = (in_c * factor) / out_c;
        let inv_g = 1.0 / group_size as f32;
        let fs2 = fs * fs;
        let xf = read_f32(x)?;
        if xf.len() < in_c * t * h * w {
            return Err(invalid("wan_avg_down_3d: input buffer too small"));
        }
        let mut out_f32 = vec![0.0f32; out_c * to * ho * wo];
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
                                let ih = oh * fs + dh;
                                let iw = ow * fs + dw;
                                sum += xf[((ic * t + lt) * h + ih) * w + iw];
                            }
                        }
                        out_f32[((oc * to + ot) * ho + oh) * wo + ow] = sum * inv_g;
                    }
                }
            }
        }
        write_f32(out, &out_f32, "wan_avg_down_3d")
    }

fn attention_paged(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        #[cfg(test)]
        {
            self.check_step_array(block_tables);
            self.check_step_array(lengths);
        }
        params.validate(kv, block_tables, lengths, layer_idx)?;
        let (dk, dv, heads) = (params.head_dim, params.value_dim, params.num_heads);
        let rows = lengths.len();
        let q_data = read_f32(q)?;
        if q_data.len() < rows * heads * dk {
            return Err(invalid(
                "attention query smaller than rows x heads x head_dim",
            ));
        }
        let q_data = &q_data[..rows * heads * dk];
        let key_words = with_typed_mut::<u16, _>(&kv.key_pool, |s| s.to_vec())?;
        let value_words = with_typed_mut::<u16, _>(&kv.value_pool, |s| s.to_vec())?;
        let (k_off, v_off) = (kv.layer_key_offset(layer_idx), kv.layer_value_offset(layer_idx));
        let (words_k, words_v) = (kv.layer_key_words(layer_idx), kv.layer_value_words(layer_idx));
        if key_words.len() < k_off + words_k || value_words.len() < v_off + words_v {
            return Err(invalid("KV pools smaller than their layer geometry"));
        }
        let key_layer = &key_words[k_off..k_off + words_k];
        let value_layer = &value_words[v_off..v_off + words_v];

        // The tiled kernel computes exactly softmax(q k / sqrt(dk)) v; it declines (None)
        // head widths it has no tiles for, which then take the scalar path.
        let plain = params.window.is_none()
            && params.chunk.is_none()
            && params.softcap.is_none()
            && params.sinks.is_none()
            && params.alibi_slopes.is_none()
            && params.scale == 1.0 / (dk as f32).sqrt()
            && dk == dv
            && matches!(kv.kv_kind, 1 | 2);
        let tiled = if plain {
            let key_cache = crate::cpu_attention::Cache {
                data: key_layer,
                slots: kv.slots(),
                kv_heads: params.num_kv_heads,
                dim: dk,
                q8: kv.kv_kind == 2,
            };
            let value_cache = crate::cpu_attention::Cache {
                data: value_layer,
                ..key_cache
            };
            crate::cpu_attention::attention(
                q_data,
                key_cache,
                value_cache,
                block_tables,
                lengths,
                heads,
                params.block_size,
                params.stride,
            )
        } else {
            None
        };
        let attn_out = match tiled {
            Some(out) => out,
            None => attention_scalar(
                q_data,
                &LayerCache::new(key_layer, kv, true),
                &LayerCache::new(value_layer, kv, false),
                block_tables,
                lengths,
                params,
            ),
        };
        write_f32(out, &attn_out, "attention_paged")
    }

    /// Doge's dynamic mask attention on the CPU backend (the reference the selftest compares
    /// devices against): `dt` packs `A` (one decay per query head) and the dt projection
    /// (`heads x kv_heads * value_dim`). The decay of a key for query head `h` is
    /// `exp(A[h] * softplus(w[h] . value row of all key heads))`; it is added to the score and
    /// a query keeps only the `keep` keys with the largest decay (ties: the lower position).
    /// `supports_doge` stays false here, so the decoder keeps its host path; this exists so the
    /// CPU reference in the backend selftest is a real computation, not an unsupported error.
    #[allow(clippy::too_many_arguments)]
    fn doge_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
        dt: &std::sync::Arc<Vec<f32>>,
        keep: usize,
    ) -> Result<(), BackendError> {
        params.validate(kv, block_tables, lengths, layer_idx)?;
        let (dk, dv, heads, kv_heads) = (params.head_dim, params.value_dim, params.num_heads, params.num_kv_heads);
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        if keep == 0 || kv_heads == 0 || heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(invalid("Doge attention needs a keep window and heads that are a multiple of the key heads"));
        }
        if dt.len() < heads + heads * kv_heads * dv {
            return Err(invalid("Doge decay weights shorter than the layer needs"));
        }
        let q_data = read_f32(q)?;
        if q_data.len() < rows * heads * dk {
            return Err(invalid("Doge attention query smaller than rows x heads x head_dim"));
        }
        let key_words = with_typed_mut::<u16, _>(&kv.key_pool, |s| s.to_vec())?;
        let value_words = with_typed_mut::<u16, _>(&kv.value_pool, |s| s.to_vec())?;
        let (k_off, v_off) = (kv.layer_key_offset(layer_idx), kv.layer_value_offset(layer_idx));
        let (words_k, words_v) = (kv.layer_key_words(layer_idx), kv.layer_value_words(layer_idx));
        if key_words.len() < k_off + words_k || value_words.len() < v_off + words_v {
            return Err(invalid("KV pools smaller than their layer geometry"));
        }
        let key = LayerCache::new(&key_words[k_off..k_off + words_k], kv, true);
        let value = LayerCache::new(&value_words[v_off..v_off + words_v], kv, false);
        let kvdv = kv_heads * dv;
        let group = heads / kv_heads;
        let mut result = vec![0.0f32; rows * heads * dv];
        let mut decays = Vec::new();
        let mut scores = Vec::new();
        for (r, &len) in lengths.iter().enumerate() {
            let n = (len as usize).max(1);
            let slot_of = |pos: usize| {
                block_tables[r * params.stride + pos / params.block_size] as usize * params.block_size + pos % params.block_size
            };
            for h in 0..heads {
                let kh = h / group;
                decays.clear();
                for pos in 0..n {
                    let slot = slot_of(pos);
                    let mut logit = 0.0f32;
                    for c in 0..kvdv {
                        logit += dt[heads + h * kvdv + c] * value.value(slot, c);
                    }
                    let sp = if logit > 20.0 { logit } else { (1.0 + logit.exp()).ln() };
                    decays.push((dt[h] * sp).exp());
                }
                scores.clear();
                for (pos, &decay) in decays.iter().enumerate() {
                    let slot = slot_of(pos);
                    let mut s = 0.0f32;
                    for (d, &qv) in q_data[(r * heads + h) * dk..(r * heads + h + 1) * dk].iter().enumerate() {
                        s += qv * key.value(slot, kh * dk + d);
                    }
                    scores.push(s * params.scale + decay);
                }
                if n > keep {
                    let mut order: Vec<usize> = (0..n).collect();
                    order.sort_by(|&a, &b| decays[b].total_cmp(&decays[a]).then(a.cmp(&b)));
                    let kept: Vec<bool> = {
                        let mut kept = vec![false; n];
                        for &i in &order[..keep] {
                            kept[i] = true;
                        }
                        kept
                    };
                    for (pos, s) in scores.iter_mut().enumerate() {
                        if !kept[pos] {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let head_out = &mut result[(r * heads + h) * dv..(r * heads + h + 1) * dv];
                for (pos, &w) in scores.iter().enumerate() {
                    let slot = slot_of(pos);
                    let w = w / sum;
                    for (d, o) in head_out.iter_mut().enumerate() {
                        *o += w * value.value(slot, kh * dv + d);
                    }
                }
            }
        }
        write_f32(out, &result, "doge_attention")
    }

    fn supports_dsa(&self, _params: &DsaParams, _key_dim: usize, _kv_kind: i32) -> bool {
        true
    }

    /// CPU stand-in for `dsa.cu`: writes indexer keys to the store, scores
    /// every visible position through the block table (slot =
    /// table[p/block] * block + p%block, exactly as the kernel), and keeps
    /// the best `topk` positions ascending (-1 padded). Pooled mode pools
    /// per-channel softmax(gate+ape) over each pool first (as
    /// `dsa_pool_scores_kernel`), then expands kept pools to tokens plus
    /// the always-tail unfinished pool (as `dsa_expand_kernel`).
    #[allow(clippy::too_many_arguments)]
    fn dsa_select(
        &mut self,
        sel: &mut DeviceBuffer,
        store: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        gate: Option<&DeviceBuffer>,
        ape: Option<&DeviceBuffer>,
        w: &DeviceBuffer,
        slots: &[usize],
        block_tables: &[i64],
        lengths: &[i64],
        params: &DsaParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        let (dim, heads) = (params.dim, params.heads);
        let width = params.store_width();
        let slot_of = |r: usize, p: usize| -> usize {
            block_tables[r * params.stride + p / params.block_size] as usize * params.block_size + p % params.block_size
        };
        let q_data = read_f32(q)?;
        let k_data = read_f32(k)?;
        let w_data = read_f32(w)?;
        let gate_data: Vec<f32> = match gate {
            Some(g) => read_f32(g)?,
            None => Vec::new(),
        };
        let ape_data: Vec<f32> = match ape {
            Some(a) => read_f32(a)?,
            None => Vec::new(),
        };
        // Write new keys (and gate scores) into the store.
        let mut store_data = read_f32(store)?;
        for r in 0..rows {
            let slot = slots[r];
            for d in 0..dim {
                store_data[slot * width + d] = k_data[r * dim + d];
                if params.kpool > 1 {
                    store_data[slot * width + dim + d] = gate_data[r * dim + d];
                }
            }
        }
        write_f32(store, &store_data, "dsa_select")?;
        let sel_width = params.sel_width();
        let mut out: Vec<i32> = vec![-1; rows * sel_width];
        for r in 0..rows {
            let n = lengths[r] as usize;
            let qw = &q_data[r * heads * dim..(r + 1) * heads * dim];
            let ws = &w_data[r * heads..(r + 1) * heads];
            let list: Vec<u32> = if params.kpool > 1 {
                let kpool = params.kpool;
                let complete = n / kpool;
                let mut scored: Vec<(f32, u32)> = (0..complete)
                    .map(|pool| {
                        let mut pooled = vec![0.0f32; dim];
                        for c in 0..dim {
                            let mut mx = f32::NEG_INFINITY;
                            let mut lg = vec![0.0f32; kpool];
                            for j in 0..kpool {
                                let p = pool * kpool + j;
                                let sl = slot_of(r, p);
                                lg[j] = store_data[sl * width + dim + c] + ape_data[j * dim + c];
                                if lg[j] > mx { mx = lg[j]; }
                            }
                            let ex: Vec<f32> = lg.iter().map(|&v| (v - mx).exp()).collect();
                            let sum: f32 = ex.iter().sum();
                            let acc: f32 = ex.iter().enumerate().map(|(j, &e)| {
                                let sl = slot_of(r, pool * kpool + j);
                                e / sum * store_data[sl * width + c]
                            }).sum();
                            pooled[c] = acc;
                        }
                        let mut score = 0.0f32;
                        for h in 0..heads {
                            let mut dot = 0.0f32;
                            for d in 0..dim {
                                dot += qw[h * dim + d] * pooled[d];
                            }
                            dot *= params.scale;
                            if dot > 0.0 {
                                score += dot * ws[h] * params.head_scale;
                            }
                        }
                        (score, pool as u32)
                    })
                    .collect();
                let keep = (params.topk / kpool).min(scored.len());
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut pools: Vec<u32> = scored[..keep].iter().map(|s| s.1).collect();
                pools.sort_unstable();
                let mut v: Vec<u32> = pools.iter().flat_map(|&pool| (0..kpool as u32).map(move |j| pool * kpool as u32 + j)).collect();
                if params.always_tail {
                    v.extend((n - n % kpool) as u32..n as u32);
                }
                v.sort_unstable();
                v
            } else {
                let mut scored: Vec<(f32, u32)> = (0..n)
                    .map(|p| {
                        let sl = slot_of(r, p);
                        let key = &store_data[sl * width..sl * width + dim];
                        let mut score = 0.0f32;
                        for h in 0..heads {
                            let mut dot = 0.0f32;
                            for d in 0..dim {
                                dot += qw[h * dim + d] * key[d];
                            }
                            dot *= params.scale;
                            if dot > 0.0 {
                                score += dot * ws[h] * params.head_scale;
                            }
                        }
                        (score, p as u32)
                    })
                    .collect();
                if n <= params.topk {
                    scored.iter().map(|s| s.1).collect()
                } else {
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    let mut best: Vec<u32> = scored[..params.topk].iter().map(|s| s.1).collect();
                    best.sort_unstable();
                    best
                }
            };
            for (j, &pos) in list.iter().enumerate() {
                if j < sel_width {
                    out[r * sel_width + j] = pos as i32;
                }
            }
        }
        with_typed_mut::<i32, _>(sel, |dst| {
            if dst.len() < out.len() {
                return Err(invalid("dsa_select output too small"));
            }
            dst[..out.len()].copy_from_slice(&out);
            Ok(())
        })??;
        Ok(())
    }

    /// CPU stand-in for `dsa_attn_kernel`: attention over the POSITIONS in
    /// `sel`, translated through `block_tables` exactly as the kernel does
    /// (slot = tables[row][p/block_size] * block_size + p%block_size), so a
    /// remapped (window) table works with unchanged positions.
    fn dsa_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        layer_idx: usize,
        sel: &DeviceBuffer,
        topk: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        #[cfg(test)]
        self.check_step_array(block_tables);
        let rows = sel.size / (topk.max(1) * 4);
        #[allow(clippy::items_after_statements)]
        let read_i32 = |buf: &DeviceBuffer| -> Result<Vec<i32>, BackendError> {
            with_buffer_slice(buf, |b| b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect())
        };
        let ids = read_i32(sel)?;
        let q_data = read_f32(q)?;
        let key_words = with_typed_mut::<u16, _>(&kv.key_pool, |s| s.to_vec())?;
        let value_words = with_typed_mut::<u16, _>(&kv.value_pool, |s| s.to_vec())?;
        let (k_off, v_off) = (kv.layer_key_offset(layer_idx), kv.layer_value_offset(layer_idx));
        let (words_k, words_v) = (kv.layer_key_words(layer_idx), kv.layer_value_words(layer_idx));
        let key_layer = &key_words[k_off..k_off + words_k];
        let value_layer = &value_words[v_off..v_off + words_v];
        let key_cache = LayerCache::new(key_layer, kv, true);
        let value_cache = LayerCache::new(value_layer, kv, false);
        let (dk, dv, heads) = (params.head_dim, params.value_dim, params.num_heads);
        let group = heads / params.num_kv_heads.max(1);
        let mut attn_out = vec![0.0f32; rows * heads * dv];
        for r in 0..rows {
            let list = &ids[r * topk..(r + 1) * topk];
            let positions: Vec<usize> = list.iter().filter(|&&p| p >= 0).map(|&p| p as usize).collect();
            if positions.is_empty() {
                continue;
            }
            let slots: Vec<usize> = positions
                .iter()
                .map(|&p| {
                    block_tables[r * params.stride + p / params.block_size] as usize * params.block_size + p % params.block_size
                })
                .collect();
            for h in 0..heads {
                let kh = h / group;
                let query = &q_data[(r * heads + h) * dk..(r * heads + h + 1) * dk];
                let mut scores: Vec<f32> = slots
                    .iter()
                    .map(|&slot| {
                        let s: f32 = query.iter().enumerate().map(|(d, &qv)| qv * key_cache.value(slot, kh * dk + d)).sum();
                        s * params.scale
                    })
                    .collect();
                let sink = params.sinks.as_ref().map(|s| s[h]);
                let max = scores.iter().copied().fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
                let mut sum = sink.map_or(0.0, |s| (s - max).exp());
                for s in &mut scores {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let head_out = &mut attn_out[(r * heads + h) * dv..(r * heads + h + 1) * dv];
                for (i, &slot) in slots.iter().enumerate() {
                    let wgt = scores[i] / sum;
                    for (d, o) in head_out.iter_mut().enumerate() {
                        *o += wgt * value_cache.value(slot, kh * dv + d);
                    }
                }
            }
        }
        write_f32(out, &attn_out, "dsa_attention")
    }

    fn kv_cache_write(
        &mut self,
        kv: &DeviceKvCache,
        layer_idx: usize,
        slots: &[usize],
        k: &DeviceBuffer,
        v: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        validate_kv_write(kv, layer_idx, slots, k.size, v.size)?;
        let k_data = read_f32(k)?;
        let v_data = read_f32(v)?;
        let kh = kv.layer_kv_heads(layer_idx);
        let kd = kv.layer_head_dim(layer_idx);
        let vd = kv.layer_value_dim(layer_idx);
        let (fmt_k, fmt_v) = kv.formats();
        let key_layout = crate::kv_format::KvLayout::new(fmt_k, kv.slots(), kh, kd);
        let value_layout = crate::kv_format::KvLayout::new(fmt_v, kv.slots(), kh, vd);
        for (pool, data, dim, off, words, layout) in [
            (&kv.key_pool, &k_data, kd, kv.layer_key_offset(layer_idx), kv.layer_key_words(layer_idx), key_layout),
            (&kv.value_pool, &v_data, vd, kv.layer_value_offset(layer_idx), kv.layer_value_words(layer_idx), value_layout),
        ] {
            let width = kh * dim;
            with_typed_mut::<u16, _>(pool, |all| {
                let layer = all
                    .get_mut(off..off + words)
                    .ok_or_else(|| invalid("KV pool smaller than its layer geometry"))?;
                for (r, &slot) in slots.iter().enumerate() {
                    layout.encode_slot(layer, slot, &data[r * width..(r + 1) * width]);
                }
                Ok::<(), BackendError>(())
            })??;
        }
        Ok(())
    }

    fn moe_route_ex(
        &mut self,
        logits: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        ids: &mut DeviceBuffer,
        weights: &mut DeviceBuffer,
        rows: usize,
        experts: usize,
        k: usize,
        route: &MoeRoute,
    ) -> Result<(), BackendError> {
        moe::route_ex(logits, bias, ids, weights, rows, experts, k, route)
    }

    fn moe_align(&mut self, ids: &DeviceBuffer, sort: &mut MoeSort, expert_offset: usize, num_local: usize) -> Result<(), BackendError> {
        moe::align(ids, sort, expert_offset, num_local)
    }

    fn moe_align_masked_host(&mut self, ids_h: &[i32], resident_mask: &[bool], sort: &mut MoeSort) -> Result<(), BackendError> {
        moe::align_masked_host(ids_h, resident_mask, sort)
    }

    fn moe_combine(
        &mut self,
        out: &mut DeviceBuffer,
        y: &DeviceBuffer,
        weights: &DeviceBuffer,
        tokens: usize,
        k: usize,
        hidden: usize,
    ) -> Result<(), BackendError> {
        if out.size < tokens * hidden * 4 || y.size < tokens * k * hidden * 4 || weights.size < tokens * k * 4 {
            return Err(invalid("moe_combine: buffers too small"));
        }
        let yv = read_f32(y)?;
        let wv = read_f32(weights)?;
        let mut o = vec![0.0f32; tokens * hidden];
        for t in 0..tokens {
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += wv[t * k + j] * yv[(t * k + j) * hidden + h];
                }
                o[t * hidden + h] = acc;
            }
        }
        write_f32(out, &o, "moe_combine")
    }

    fn moe_grouped_linear(&mut self, call: MoeGrouped<'_>) -> Result<(), BackendError> {
        moe::grouped(call)
    }

    fn moe_combine_ex(
        &mut self,
        out: &mut DeviceBuffer,
        y: &DeviceBuffer,
        weights: Option<&DeviceBuffer>,
        shared: Option<&DeviceBuffer>,
        gate: Option<&DeviceBuffer>,
        tokens: usize,
        k: usize,
        hidden: usize,
    ) -> Result<(), BackendError> {
        moe::combine_ex(out, y, weights, shared, gate, tokens, k, hidden)
    }

    fn moe_gate_scale(&mut self, gate: &mut DeviceBuffer, x: &DeviceBuffer, g: &DeviceBuffer, tokens: usize, hidden: usize) -> Result<(), BackendError> {
        moe::gate_scale(gate, x, g, tokens, hidden)
    }

    fn moe_route(
        &mut self,
        weights_out: &mut DeviceBuffer,
        indices_out: &mut DeviceBuffer,
        router_logits: &DeviceBuffer,
        num_experts: usize,
        top_k: usize,
    ) -> Result<(), BackendError> {
        let logits = read_f32(router_logits)?;
        if num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(invalid("moe_route expert counts invalid"));
        }
        let rows = logits.len() / num_experts;

        let mut chosen_indices = Vec::with_capacity(rows * top_k);
        let mut chosen_weights = Vec::with_capacity(rows * top_k);

        for r in 0..rows {
            let row = &logits[r * num_experts..(r + 1) * num_experts];
            let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_val).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&v| v / sum).collect();

            let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut top_sum = 0.0f32;
            for (idx, w) in indexed.iter().take(top_k) {
                chosen_indices.push(*idx as u32);
                top_sum += *w;
            }
            for (_, w) in indexed.iter().take(top_k) {
                chosen_weights.push(*w / top_sum.max(1e-8));
            }
        }

        write_f32(weights_out, &chosen_weights, "moe_route")?;
        with_typed_mut::<u32, _>(indices_out, |dst| {
            if dst.len() < chosen_indices.len() {
                return Err(invalid("moe_route index output too small"));
            }
            dst[..chosen_indices.len()].copy_from_slice(&chosen_indices);
            Ok(())
        })?
    }

    fn moe_expert_gemm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        expert_weights: &[DeviceWeight],
        expert_indices: &DeviceBuffer,
        expert_weights_buf: &DeviceBuffer,
        top_k: usize,
    ) -> Result<(), BackendError> {
        let x_data = read_f32(x)?;
        let first = expert_weights
            .first()
            .ok_or_else(|| invalid("moe_expert_gemm without experts"))?;
        let hidden = first.cols;
        if hidden == 0 || !x_data.len().is_multiple_of(hidden) {
            return Err(invalid(
                "moe_expert_gemm input is not rows of the expert width",
            ));
        }
        let rows = x_data.len() / hidden;
        let out_width = first.rows;
        if expert_weights
            .iter()
            .any(|e| e.cols != hidden || e.rows != out_width)
        {
            return Err(invalid("moe experts differ in shape"));
        }
        let indices = with_typed_mut::<u32, _>(expert_indices, |s| s.to_vec())?;
        let weights = read_f32(expert_weights_buf)?;
        if indices.len() < rows * top_k || weights.len() < rows * top_k {
            return Err(invalid("moe routing buffers smaller than rows x top_k"));
        }

        let mut out_data = vec![0.0f32; rows * out_width];
        for r in 0..rows {
            let x_row = &x_data[r * hidden..(r + 1) * hidden];
            for k in 0..top_k {
                let exp_idx = indices[r * top_k + k] as usize;
                let exp_weight = weights[r * top_k + k];
                let Some(exp) = expert_weights.get(exp_idx) else {
                    continue;
                };
                let dequantized = crate::compute::dequantize(
                    &read_bytes(&exp.buffer)?,
                    exp.quant_type.to_gguf_type_id(),
                    exp.rows * exp.cols,
                )
                .map_err(BackendError::DriverError)?;
                for row_i in 0..exp.rows {
                    let w_slice = &dequantized[row_i * hidden..(row_i + 1) * hidden];
                    let dot: f32 = x_row.iter().zip(w_slice).map(|(a, b)| a * b).sum();
                    out_data[r * out_width + row_i] += dot * exp_weight;
                }
            }
        }
        write_f32(out, &out_data, "moe_expert_gemm")
    }

    fn argmax_prob_rows(&mut self, logits: &DeviceBuffer, rows: usize, vocab: usize) -> Result<Vec<(i32, f32)>, BackendError> {
        if rows == 0 || vocab == 0 {
            return Err(invalid("argmax_prob_rows: empty input"));
        }
        let data = read_f32(logits)?;
        if data.len() < rows * vocab {
            return Err(invalid("argmax_prob_rows: the logits buffer is smaller than rows x vocab"));
        }
        use rayon::prelude::*;
        let out: Vec<(i32, f32)> = data
            .par_chunks_exact(vocab)
            .take(rows)
            .map(|row| {
                let mut best = 0usize;
                let mut peak = f32::NEG_INFINITY;
                for (i, &v) in row.iter().enumerate() {
                    if v > peak {
                        peak = v;
                        best = i;
                    }
                }
                // Plain softmax of the maximum in f32, summed in row order: the same value the
                // host sampler computes for its confidence.
                let mut sum = 0.0f32;
                for &v in row {
                    sum += (v - peak).exp();
                }
                let prob = if sum > 0.0 && sum.is_finite() { 1.0 / sum } else { 0.0 };
                (best as i32, prob)
            })
            .collect();
        Ok(out)
    }

    fn sample_rows(&mut self, logits: &DeviceBuffer, vocab: usize, batch: &SampleBatch) -> Result<SampleOutput, BackendError> {
        batch.validate(vocab)?;
        let data = read_f32(logits)?;
        let rows = batch.rows.len();
        if vocab == 0 || data.len() < rows * vocab {
            return Err(invalid("sample_rows: the logits buffer is smaller than rows x vocab"));
        }
        let stride = batch.top_stride;
        let mut out = SampleOutput {
            ids: vec![0; rows],
            logprobs: vec![0.0; rows],
            top_ids: vec![-1; rows * stride],
            top_logprobs: vec![f32::NEG_INFINITY; rows * stride],
        };
        for (r, p) in batch.rows.iter().enumerate() {
            let pens = &batch.pen[p.pen_off as usize..(p.pen_off + p.pen_len) as usize];
            let bias = &batch.bias[p.bias_off as usize..(p.bias_off + p.bias_len) as usize];
            let mask = (p.mask_row >= 0).then(|| &batch.mask[p.mask_row as usize * batch.mask_words..(p.mask_row as usize + 1) * batch.mask_words]);
            let sample = crate::sampling::device_sample_reference(&data[r * vocab..(r + 1) * vocab], p, pens, bias, mask, stride);
            out.ids[r] = sample.id;
            out.logprobs[r] = sample.logprob;
            for (j, (id, lp)) in sample.top.iter().enumerate() {
                out.top_ids[r * stride + j] = *id;
                out.top_logprobs[r * stride + j] = *lp;
            }
        }
        Ok(out)
    }

    fn sampling_logits(
        &mut self,
        token_ids_out: &mut [u32],
        logits: &DeviceBuffer,
        params: &SamplingParams,
    ) -> Result<(), BackendError> {
        let logits_data = read_f32(logits)?;
        let (vocab, rows) = (params.vocab_size, params.rows);
        if vocab == 0 || logits_data.len() < rows * vocab || token_ids_out.len() < rows {
            return Err(invalid("sampling buffers smaller than rows x vocab"));
        }

        for r in 0..rows {
            let row = &logits_data[r * vocab..(r + 1) * vocab];
            if params.temperature <= 0.0 {
                // Argmax
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (idx, &v) in row.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = idx;
                    }
                }
                token_ids_out[r] = best_idx as u32;
            } else {
                // Temperature + Top-P/Top-K
                let mut indexed: Vec<(usize, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, v / params.temperature))
                    .collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                if params.top_k > 0 && params.top_k < indexed.len() {
                    indexed.truncate(params.top_k);
                }
                let max_l = indexed[0].1;
                let mut sum = 0.0f32;
                for (_, l) in indexed.iter_mut() {
                    *l = (*l - max_l).exp();
                    sum += *l;
                }
                for (_, l) in indexed.iter_mut() {
                    *l /= sum;
                }
                if params.top_p < 1.0 {
                    let mut cum = 0.0f32;
                    let mut cut = indexed.len();
                    for (i, (_, p)) in indexed.iter().enumerate() {
                        cum += *p;
                        if cum >= params.top_p {
                            cut = i + 1;
                            break;
                        }
                    }
                    indexed.truncate(cut);
                }
                token_ids_out[r] = indexed[0].0 as u32;
            }
        }
        Ok(())
    }

    fn supports_inkling2(&self) -> bool {
        true
    }

    fn conv_resid2(
        &mut self,
        channels: usize,
        taps: usize,
        weights: &DeviceBuffer,
        dyn_weights: Option<&DeviceBuffer>,
        dyn_heads: usize,
        out_scale: f32,
        runs: &[super::DeltaRun<'_>],
        state_offset: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if runs.is_empty() || channels == 0 {
            return Ok(());
        }
        let x_data = read_f32(x)?;
        let w_data = read_f32(weights)?;
        let d_data = dyn_weights.map(read_f32).transpose()?;
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if x_data.len() < rows * channels || w_data.len() < channels * taps {
            return Err(invalid("cpu conv_resid2: buffers too small"));
        }
        let mut y = vec![0.0f32; rows * channels];
        let ch_per_head = channels.checked_div(dyn_heads).unwrap_or(channels);
        for run in runs {
            let mut h = vec![0.0f32; channels * (taps - 1)];
            if !run.reset {
                with_typed_mut::<u8, _>(run.state, |bytes| {
                    let slice = &bytes[state_offset..state_offset + h.len() * 4];
                    for (dst, ch) in h.iter_mut().zip(slice.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(*ch);
                    }
                    Ok::<(), BackendError>(())
                })??;
            }
            for i in 0..run.rows {
                let row = run.first_row + i;
                for c in 0..channels {
                    let xi = x_data[row * channels + c];
                    let hc = &mut h[c * (taps - 1)..(c + 1) * (taps - 1)];
                    let dyn_p = d_data.as_ref().map(|dv| {
                        let head = c / ch_per_head;
                        &dv[(row * dyn_heads + head) * taps..(row * dyn_heads + head + 1) * taps]
                    });
                    let mut acc = 0.0f32;
                    for d in 0..taps {
                        let s_val = if d == 0 { xi } else { hc[d - 1] };
                        let w_stat = w_data[c * taps + (taps - 1 - d)];
                        let w_dyn = dyn_p.map_or(0.0, |p| p[d]);
                        acc += s_val * (w_stat + w_dyn);
                    }
                    for d in (1..taps - 1).rev() {
                        hc[d] = hc[d - 1];
                    }
                    if taps > 1 {
                        hc[0] = xi;
                    }
                    y[row * channels + c] = (xi + acc) * out_scale;
                }
            }
            with_typed_mut::<u8, _>(run.state, |bytes| {
                let slice = &mut bytes[state_offset..state_offset + h.len() * 4];
                for (src, dst) in h.iter().zip(slice.as_chunks_mut::<4>().0) {
                    *dst = src.to_le_bytes();
                }
                Ok::<(), BackendError>(())
            })??;
        }
        write_f32(out, &y, "conv_resid2")
    }

    fn rel_attention2(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        rel: &DeviceBuffer,
        profile: &DeviceBuffer,
        sinks: Option<&DeviceBuffer>,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        p: &super::RelAttnParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        let qd = read_f32(q)?;
        let rd = read_f32(rel)?;
        let pd = read_f32(profile)?;
        let sd = sinks.map(read_f32).transpose()?;
        let key_words = with_typed_mut::<u16, _>(&kv.key_pool, |s| s.to_vec())?;
        let val_words = with_typed_mut::<u16, _>(&kv.value_pool, |s| s.to_vec())?;
        let (k_off, v_off) = (kv.layer_key_offset(layer_idx), kv.layer_value_offset(layer_idx));
        let k_layer = &key_words[k_off..k_off + kv.layer_key_words(layer_idx)];
        let v_layer = &val_words[v_off..v_off + kv.layer_value_words(layer_idx)];
        let kv_dim = p.kv_heads * p.head_dim;
        let group = p.heads / p.kv_heads;
        let mut y = vec![0.0f32; rows * p.heads * p.head_dim];
        for r in 0..rows {
            let l = lengths[r].max(0) as usize;
            if l == 0 {
                continue;
            }
            let pos_q = l - 1;
            let start = if p.window > 0 && l > p.window { l - p.window } else { 0 };
            let tau = if p.log_alpha > 0.0 && p.log_floor > 0 {
                1.0 + p.log_alpha * ((l as f32 / p.log_floor as f32).max(1.0)).ln()
            } else {
                1.0
            };
            let tab = &block_tables[r * p.stride..];
            for h in 0..p.heads {
                let kh = h / group;
                let qv = &qd[(r * p.heads + h) * p.head_dim..(r * p.heads + h + 1) * p.head_dim];
                let rv = &rd[(r * p.heads + h) * p.d_rel..(r * p.heads + h + 1) * p.d_rel];
                let mut scores = Vec::with_capacity(l - start);
                let mut max_s = sd.as_ref().map_or(f32::NEG_INFINITY, |v| v[r * p.heads + h]);
                for kp in start..l {
                    let blk = tab[kp / p.block_size] as usize;
                    let off = (blk * p.block_size + (kp % p.block_size)) * kv_dim + kh * p.head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..p.head_dim {
                        dot += (qv[d] * tau) * crate::quant_iq::f16_to_f32(k_layer[off + d]);
                    }
                    let dist = pos_q - kp;
                    let mut rb = 0.0f32;
                    if dist < p.extent {
                        for d in 0..p.d_rel {
                            rb += (rv[d] * tau) * pd[d * p.extent + dist];
                        }
                    }
                    let z = p.scale * dot + rb;
                    max_s = max_s.max(z);
                    scores.push((off, z));
                }
                let mut sum = sd.as_ref().map_or(0.0f32, |v| (v[r * p.heads + h] - max_s).exp());
                let out_h = &mut y[(r * p.heads + h) * p.head_dim..(r * p.heads + h + 1) * p.head_dim];
                for &(off, z) in &scores {
                    let w = (z - max_s).exp();
                    sum += w;
                    for d in 0..p.head_dim {
                        out_h[d] += w * crate::quant_iq::f16_to_f32(v_layer[off + d]);
                    }
                }
                if sum > 0.0 {
                    for x in out_h.iter_mut() {
                        *x /= sum;
                    }
                }
            }
        }
        write_f32(out, &y, "rel_attention2")
    }

    fn ink2_clip(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: Option<&DeviceBuffer>,
        n_vecs: usize,
        dim: usize,
        scale_len: usize,
        threshold: f32,
    ) -> Result<(), BackendError> {
        let xd = read_f32(x)?;
        let sd = scale.map(read_f32).transpose()?;
        let mut y = vec![0.0f32; n_vecs * dim];
        for v in 0..n_vecs {
            let base = if sd.is_some() { (v * dim) % scale_len } else { 0 };
            let mut ssq = 0.0f32;
            for d in 0..dim {
                let val = xd[v * dim + d] * sd.as_ref().map_or(1.0, |s| s[base + d]);
                y[v * dim + d] = val;
                ssq += val * val;
            }
            let norm = ssq.sqrt();
            if norm > threshold && norm > 0.0 {
                let f = threshold / norm;
                for d in 0..dim {
                    y[v * dim + d] *= f;
                }
            }
        }
        write_f32(out, &y, "ink2_clip")
    }

    fn ink2_mix(
        &mut self,
        out: &mut DeviceBuffer,
        states: &[&DeviceBuffer],
        query: &DeviceBuffer,
        rows: usize,
        n_queries: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let qd = read_f32(query)?;
        let st: Vec<Vec<f32>> = states.iter().map(|s| read_f32(s)).collect::<Result<_, _>>()?;
        let mut y = vec![0.0f32; n_queries * rows * hidden];
        let inv_sqrt_h = (hidden as f32).sqrt().recip();
        for r in 0..rows {
            let mut invs = Vec::with_capacity(st.len());
            for s in &st {
                let row = &s[r * hidden..(r + 1) * hidden];
                let inv = (row.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + eps).sqrt().recip();
                invs.push(inv);
            }
            for q in 0..n_queries {
                let qv = &qd[q * hidden..(q + 1) * hidden];
                let mut scores: Vec<f32> = st
                    .iter()
                    .zip(&invs)
                    .map(|(s, &inv)| {
                        s[r * hidden..(r + 1) * hidden]
                            .iter()
                            .zip(qv)
                            .map(|(a, b)| (a * inv) * b)
                            .sum::<f32>()
                            * inv_sqrt_h
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                let dst = &mut y[(q * rows + r) * hidden..(q * rows + r + 1) * hidden];
                for ((s, &inv), &w) in st.iter().zip(&invs).zip(&scores) {
                    let fac = (w / sum) * inv;
                    for h in 0..hidden {
                        dst[h] += fac * s[r * hidden + h];
                    }
                }
            }
        }
        write_f32(out, &y, "ink2_mix")
    }

    fn ink2_pair_norm(
        &mut self,
        out: &mut DeviceBuffer,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let ad = read_f32(a)?;
        let bd = read_f32(b)?;
        let mut y = vec![0.0f32; rows * 2 * hidden];
        for r in 0..rows {
            for (p, src) in [&ad, &bd].iter().enumerate() {
                let row = &src[r * hidden..(r + 1) * hidden];
                let inv = (row.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + eps).sqrt().recip();
                let dst = &mut y[r * 2 * hidden + p * hidden..r * 2 * hidden + (p + 1) * hidden];
                for h in 0..hidden {
                    dst[h] = row[h] * inv;
                }
            }
        }
        write_f32(out, &y, "ink2_pair_norm")
    }

    fn ink2_blend(
        &mut self,
        out: &mut DeviceBuffer,
        cur: &DeviceBuffer,
        msg: &DeviceBuffer,
        forget: &DeviceBuffer,
        gain: &DeviceBuffer,
        count: usize,
    ) -> Result<(), BackendError> {
        let cd = read_f32(cur)?;
        let md = read_f32(msg)?;
        let fd = read_f32(forget)?;
        let gd = read_f32(gain)?;
        let y: Vec<f32> = (0..count).map(|i| (cd[i] - fd[i].tanh() * cd[i]) + gd[i].tanh() * md[i]).collect();
        write_f32(out, &y, "ink2_blend")
    }

    fn sigmoid_gate_mul(&mut self, x: &mut DeviceBuffer, gate: &DeviceBuffer) -> Result<(), BackendError> {
        let xd = read_f32(x)?;
        let gd = read_f32(gate)?;
        let count = xd.len().min(gd.len());
        let y: Vec<f32> = (0..count).map(|i| xd[i] / (1.0f32 + (-gd[i]).exp())).collect();
        write_f32(x, &y, "sigmoid_gate_mul")
    }
}

// Probe device layouts for the hot-expert promotion tests: the mode the next
// `upload_expert_weight` behaves with. A test that sets a mode, and one that uploads experts and
// expects the layout of the file, holds `gpu_expert_cache::test_lock`.
#[cfg(test)]
pub(crate) const PROBE_OFF: u8 = 0;
#[cfg(test)]
pub(crate) const PROBE_F16_AS_BF16: u8 = 1;
#[cfg(test)]
pub(crate) const PROBE_F16_AS_F32: u8 = 2;
#[cfg(test)]
pub(crate) const PROBE_Q8_0_GROWS: u8 = 3;
/// Q8_0 conversions carry per-row f32 scales in the extra buffer (`perm` on the
/// device weight), and `quantized_linear` applies them - the stand-in shape of
/// CUDA's FP8M row scales / Q4ZP permutation extras.
#[cfg(test)]
pub(crate) const PROBE_Q8_0_EXTRA_SCALES: u8 = 4;
#[cfg(test)]
pub(crate) static PROBE_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(PROBE_OFF);
/// Fail the Nth `upload_expert_device_part` call (1-based; 0 disables). The
/// promotion test sets it after decoding warmup so the second (up) or third (down) upload of
/// the next promotion fails mid-apply, with the new gate already in the slot.
#[cfg(test)]
pub(crate) static PROBE_FAIL_UPLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
pub(crate) static PROBE_UPLOAD_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn probe_upload_expert_device_part(
    stream: &mut dyn crate::backend::Stream,
    dst: &mut crate::backend::DeviceBuffer,
    device_bytes: &[u8],
    extra: Option<&mut crate::backend::DeviceBuffer>,
    extra_bytes: Option<&[u8]>,
) -> Result<(), BackendError> {
    let call = PROBE_UPLOAD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let fail_at = PROBE_FAIL_UPLOAD.load(std::sync::atomic::Ordering::Relaxed);
    if fail_at != 0 && call == fail_at {
        return Err(BackendError::DriverError(format!("probe: injected failure at promotion upload {call}")));
    }
    // The trait default copy (size checks, then the stream upload), without recursing here.
    if extra_bytes.is_some_and(|b| !b.is_empty()) && extra.is_none() {
        return Err(BackendError::UnsupportedOperation("expert upload keeps an extra buffer the slot does not have".into()));
    }
    if device_bytes.len() > dst.size {
        return Err(BackendError::InvalidShape(format!("expert device bytes ({} bytes) do not fit its slot ({} bytes)", device_bytes.len(), dst.size)));
    }
    if let Some(extra_buf) = extra {
        let extra_bytes = extra_bytes.unwrap_or(&[]);
        if extra_bytes.len() > extra_buf.size {
            return Err(BackendError::InvalidShape(format!("expert extra bytes ({} bytes) do not fit their slot ({} bytes)", extra_bytes.len(), extra_buf.size)));
        }
        let mut extra_view = extra_buf.clone();
        stream.upload(&mut extra_view, extra_bytes)?;
    }
    stream.upload(dst, device_bytes)
}
/// Number of host conversions the probe backend performed (load-cost counting test).
#[cfg(test)]
pub(crate) static PROBE_CONVERSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
