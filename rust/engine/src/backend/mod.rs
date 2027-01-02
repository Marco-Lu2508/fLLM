//! Unified accelerator backend abstraction for fLLM.
//!
//! Designed for hardware devices with their own memory domains (CUDA, Vulkan, Metal, wgpu)
//! with non-blocking stream execution, device-resident quantized weights, paged KV caching,
//! and layer-level operator fusion.

pub mod act_dtype;
pub mod cpu;
pub mod memory;
pub mod moe;
pub mod mlx;
pub mod q4z;
pub mod selftest;
pub mod stub;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
#[cfg(feature = "hip")]
pub mod hip;
// DLL search order and delay-load hooks of the HIP runtime (Windows); the pure parts are tested without the feature
#[cfg(any(feature = "hip", test))]
pub mod hip_arch;
#[cfg(any(feature = "hip", test))]
pub mod hip_runtime;
#[cfg(feature = "sycl")]
pub mod sycl;
// always compiled: the detection and the runtime setup of the NPU work without any NPU feature (the providers are behind their features)
pub mod npu;
#[cfg(feature = "tpu-pjrt")]
pub mod tpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "rust-gpu")]
pub mod wgpu_backend;

/// `std::env::var_os(name).is_some()`, looked up once per call site: the per-layer paths ask for several switches per layer and step, and every lookup
/// takes the environment lock. (The value is fixed at the first use; the switches are meant for process start.)
macro_rules! env_flag_once {
    ($name:literal) => {{
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::env::var_os($name).is_some())
    }};
}
pub(crate) use env_flag_once;

pub use moe::{MoeGlu, MoeGrouped, MoeRoute, MoeSort};
use std::any::Any;
use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex};

/// Global registry of operations that fell back to CPU, to warn only once per operation.
static FALLBACK_WARNED: Mutex<Option<HashSet<String>>> = Mutex::new(None);

thread_local! {
    /// `(weight_scale_2, input_scale)` of the NVFP4 weight that is about to be uploaded (see `set_next_nvfp4_scales`).
    static NEXT_NVFP4_SCALES: std::cell::Cell<(f32, f32)> = const { std::cell::Cell::new((1.0, 0.0)) };
}

/// The checkpoint's static activation scale (`<name>.input_scale`, ModelOpt) of the NVFP4 weight a backend is asked to upload next on this
/// thread; 0 = the checkpoint has none. Set by the caller of `Backend::upload_weight_scaled` right before the call and cleared after it, so that
/// the trait does not grow a parameter only the CUDA backend reads.
pub fn set_next_nvfp4_input_scale(input_scale: f32) {
    NEXT_NVFP4_SCALES.with(|c| c.set((c.get().0, input_scale)));
}

/// Read by the CUDA backend inside `upload_weight_scaled`.
#[cfg(feature = "cuda")]
pub(crate) fn take_next_nvfp4_input_scale() -> f32 {
    NEXT_NVFP4_SCALES.with(|c| c.get().1)
}

/// Remembers `weight_scale_2` and `input_scale` for the device layout of the weight that `upload_weight` converts next.
#[cfg(feature = "cuda")]
pub(crate) fn set_next_nvfp4_scales(weight_scale: f32, input_scale: f32) {
    NEXT_NVFP4_SCALES.with(|c| c.set((weight_scale, input_scale)));
}

/// `(weight_scale_2, input_scale)` for the device layout, reset to `(1, 0)` (an unscaled upload) afterwards.
#[cfg(feature = "cuda")]
pub(crate) fn take_next_nvfp4_scales() -> (f32, f32) {
    NEXT_NVFP4_SCALES.with(|c| c.replace((1.0, 0.0)))
}

/// Warn the user once when an operation or quant type is unsupported by the native backend
/// and falls back to CPU execution.
pub fn warn_fallback_once(op_name: &str) {
    warn_fallback_reason(op_name, "not natively supported by the active backend");
}

/// Warn once per `op_name` that it runs on the host instead of the device, and why.
pub fn warn_fallback_reason(op_name: &str, reason: &str) {
    crate::placement::note_op(op_name, reason);
    log_once(
        op_name,
        &format!("'{op_name}' falls back to the CPU: {reason}."),
    );
}

/// [`warn_fallback_reason`] for a fallback that can be refused: with `FLLM_STRICT_DEVICE=1` the caller gets the error to return instead of a
/// silent hand-over to the CPU.
pub fn fallback_checked(op_name: &str, reason: &str) -> Result<(), BackendError> {
    crate::placement::op_fallback(op_name, reason).map_err(BackendError::UnsupportedOperation)?;
    log_once(op_name, &format!("'{op_name}' falls back to the CPU: {reason}."));
    Ok(())
}

/// Print `message` to stderr the first time `key` is seen in this process.
/// Set by one-shot commands (plan, launch) that probe the device inventory: a missing optional
/// backend is not news there, and the line would precede the command's own output.
pub static QUIET_BACKEND_PROBES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn log_once(key: &str, message: &str) {
    // A panic while holding the lock cannot leave the set inconsistent; keep using it.
    let mut lock = FALLBACK_WARNED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let set = lock.get_or_insert_with(HashSet::new);
    if QUIET_BACKEND_PROBES.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if set.insert(key.to_string()) {
        eprintln!("[fllm-backend] {message}");
    }
}

/// Errors produced by backend operations and allocations.
#[derive(Debug, Clone)]
pub enum BackendError {
    DeviceNotFound(String),
    OutOfMemory { requested: usize, available: usize },
    UnsupportedQuant(QuantType),
    UnsupportedOperation(String),
    DriverError(String),
    BufferError(String),
    InvalidShape(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceNotFound(msg) => write!(f, "Device not found: {msg}"),
            Self::OutOfMemory { requested, available } => {
                write!(
                    f,
                    "Out of memory: requested {requested} bytes, available {available} bytes"
                )
            }
            Self::UnsupportedQuant(q) => write!(f, "Unsupported quantization format: {q:?}"),
            Self::UnsupportedOperation(op) => write!(f, "Unsupported operation: {op}"),
            Self::DriverError(msg) => write!(f, "Driver error: {msg}"),
            Self::BufferError(msg) => write!(f, "Buffer error: {msg}"),
            Self::InvalidShape(msg) => write!(f, "Invalid shape: {msg}"),
        }
    }
}

impl std::error::Error for BackendError {}

impl From<String> for BackendError {
    fn from(s: String) -> Self {
        Self::DriverError(s)
    }
}

impl From<&str> for BackendError {
    fn from(s: &str) -> Self {
        Self::DriverError(s.to_string())
    }
}

/// Shape and constants of a Mamba-2 layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MambaShape {
    pub inner: usize,
    pub state: usize,
    pub heads: usize,
    pub groups: usize,
    pub conv_kernel: usize,
    pub norm_groups: usize,
    pub step_min: f32,
    pub eps: f32,
    /// Order of the gate and the RMS norm behind the scan: 0 `norm(y * silu(z))` (Mamba-2, Bamba, Nemotron-H), 1 `y * silu(z)` without a norm
    /// (Falcon-H1 default), 2 `norm(y) * silu(z)`.
    pub norm_mode: u8,
}

impl MambaShape {
    /// Channels of the convolution: `[x | B | C]`.
    pub fn conv_dim(&self) -> usize {
        self.inner + 2 * self.groups * self.state
    }

    /// Bytes of the recurrent state of one layer of one sequence (`heads x head_dim x state`, FP32).
    pub fn rec_bytes(&self) -> usize {
        self.inner * self.state * 4
    }

    /// Bytes one layer of one sequence occupies in a state buffer: the recurrent state, then the convolution history
    /// (`conv_dim x (kernel - 1)`), rounded up to 256 bytes.
    pub fn layer_state_bytes(&self) -> usize {
        (self.rec_bytes() + self.conv_dim() * (self.conv_kernel - 1) * 4).next_multiple_of(256)
    }
}

/// Shape and constants of a Mamba-1 layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mamba1Shape {
    pub inner: usize,
    pub state: usize,
    /// Rank of the time step projection.
    pub rank: usize,
    pub conv_kernel: usize,
    /// Falcon-Mamba normalises the dt / B / C parts of x_proj's output with this epsilon.
    pub bc_rms_eps: Option<f32>,
}

impl Mamba1Shape {
    /// Bytes of the recurrent state of one layer of one sequence (`inner x state`, FP32).
    pub fn rec_bytes(&self) -> usize {
        self.inner * self.state * 4
    }

    /// Bytes one layer of one sequence occupies in a state buffer: the recurrent state, then the convolution history
    /// (`inner x (kernel - 1)`), rounded up to 256 bytes.
    pub fn layer_state_bytes(&self) -> usize {
        (self.rec_bytes() + self.inner * (self.conv_kernel - 1) * 4).next_multiple_of(256)
    }
}

/// Shape and constants of an xLSTM (mLSTM) layer: `heads` cells, each a matrix memory `dqk x dv`, a normaliser vector `dqk` and a stabiliser.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XlstmShape {
    pub heads: usize,
    pub dqk: usize,
    pub dv: usize,
    /// Soft cap of the gate pre-activations (`cap * tanh(x / cap)`).
    pub gate_cap: f32,
    /// Epsilon behind the normaliser of the cell output.
    pub eps: f32,
    /// Epsilon of the per-head layer norm.
    pub norm_eps: f32,
}

impl XlstmShape {
    /// Floats of the recurrent state of one head: the matrix, the normaliser vector and the stabiliser.
    pub fn head_floats(&self) -> usize {
        self.dqk * self.dv + self.dqk + 1
    }

    /// Bytes one layer of one sequence occupies in a state buffer (FP32, rounded up to 256 bytes).
    pub fn layer_state_bytes(&self) -> usize {
        (self.heads * self.head_floats() * 4).next_multiple_of(256)
    }
}

/// Shape of a RecurrentGemma recurrent block (RG-LRU): `width` channels, a depthwise causal convolution of `kernel` taps and block-diagonal gates in `blocks` blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgLruShape {
    pub width: usize,
    pub kernel: usize,
    pub blocks: usize,
}

impl RgLruShape {
    /// Channels of one gate block.
    pub fn block_width(&self) -> usize {
        self.width / self.blocks
    }

    /// Floats of the packed weight buffer of one layer: the convolution (`width x kernel`), its bias, the decay logits, the input gate matrices
    /// (`blocks x bw x bw`, input index first) and bias, the recurrent gate matrices and bias.
    pub fn weight_floats(&self) -> usize {
        let gate = self.blocks * self.block_width() * self.block_width();
        self.width * self.kernel + 2 * self.width + 2 * gate + 2 * self.width
    }

    /// Bytes one layer of one sequence occupies in a state buffer: the convolution history (`width x (kernel - 1)`), then the recurrent state (`width`), FP32.
    pub fn layer_state_bytes(&self) -> usize {
        (self.width * self.kernel * 4).next_multiple_of(256)
    }
}

/// Shape of ZAYA's compressed convolutional attention (see [`Stream::zaya_cca`]): `heads` query and `kv_heads` key heads of width `head_dim`, a depthwise
/// convolution of `k0` taps and a grouped convolution (one group per head) of `k1` taps over time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZayaShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub k0: usize,
    pub k1: usize,
}

impl ZayaShape {
    /// Convolution channels: the query and key columns.
    pub fn channels(&self) -> usize {
        (self.heads + self.kv_heads) * self.head_dim
    }

    /// Columns of history of every channel: the convolutions look `(k0 - 1) + (k1 - 1)` tokens back.
    pub fn history(&self) -> usize {
        (self.k0 - 1) + (self.k1 - 1)
    }

    /// Floats of the packed weight buffer: the depthwise taps (`channels x k0`) and bias, the grouped taps (`channels x head_dim x k1`) and bias, the key scales.
    pub fn weight_floats(&self) -> usize {
        let c = self.channels();
        c * self.k0 + c + c * self.head_dim * self.k1 + c + self.kv_heads
    }

    /// Width of one value row (half is the value of this token, half the delayed value of the token before).
    pub fn value_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Bytes one layer of one sequence occupies in a state buffer: the history of every channel, then the delayed value half (FP32, rounded up to 256 bytes).
    pub fn layer_state_bytes(&self) -> usize {
        ((self.channels() * self.history() + self.value_width() / 2) * 4).next_multiple_of(256)
    }
}

/// Device-resident parameters of a Mamba-2 layer (all FP32).
pub struct MambaWeights<'a> {
    /// `conv_dim x conv_kernel`
    pub conv: &'a DeviceBuffer,
    pub conv_bias: Option<&'a DeviceBuffer>,
    pub dt_bias: &'a DeviceBuffer,
    /// Negative decay rates (`-exp(A_log)`) per head.
    pub decay: &'a DeviceBuffer,
    pub skip: &'a DeviceBuffer,
    pub norm: &'a DeviceBuffer,
}

/// Dimensions of a multi-head latent attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaShape {
    pub heads: usize,
    pub nope: usize,
    pub rope: usize,
    pub value: usize,
    pub kv_lora: usize,
}

/// Shape and constants of a Gated DeltaNet layer (Qwen3.5 / Qwen3.6 / Qwen3-Next).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaShape {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    /// Value head `j` belongs to key head `j % k_heads` (llama.cpp files) instead of `j / (v_heads / k_heads)`.
    pub tiled_heads: bool,
    /// The head output is gated by `sigmoid(z)` instead of `silu(z)` (Qwen3.8-Flash-Next).
    pub sigmoid_gate: bool,
    pub beta_scale: f32,
    pub eps: f32,
}

impl DeltaShape {
    /// Channels of the convolution: `[q | k | v]`.
    pub fn conv_dim(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
    }

    pub fn value_dim(&self) -> usize {
        self.v_heads * self.v_dim
    }

    /// Bytes of the recurrent matrices of one layer of one sequence (`v_heads x k_dim x v_dim`, FP32).
    pub fn rec_bytes(&self) -> usize {
        self.v_heads * self.k_dim * self.v_dim * 4
    }

    /// Bytes one layer of one sequence occupies in a state buffer: the recurrent matrices, then the convolution history
    /// (`conv_dim x (kernel - 1)`), rounded up to 256 bytes.
    pub fn layer_state_bytes(&self) -> usize {
        (self.rec_bytes() + self.conv_dim() * (self.conv_kernel - 1) * 4).next_multiple_of(256)
    }
}

/// Consecutive rows of one sequence handed to [`Stream::delta_layer`].
pub struct DeltaRun<'a> {
    /// State buffer of the sequence (all DeltaNet layers, `layer_state_bytes` each).
    pub state: &'a DeviceBuffer,
    pub first_row: usize,
    pub rows: usize,
    /// The sequence starts with this run: whatever the state holds is ignored.
    pub reset: bool,
}

/// The lightning indexer of a DeepSeek-V4 layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct V4Index {
    pub heads: usize,
    pub dim: usize,
    pub topk: usize,
}

/// Shape of the attention of one DeepSeek-V4 layer (see [`Stream::v4_compress`], [`Stream::v4_attention`], [`Stream::v4_ring_write`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct V4Shape {
    pub heads: usize,
    /// Width of the one key / value head; the trailing `rope` values are rotated.
    pub head_dim: usize,
    pub rope: usize,
    /// Keys of the sliding window.
    pub window: usize,
    /// Tokens per compressed entry (0: the layer attends to the window only).
    pub ratio: usize,
    pub index: Option<V4Index>,
    /// Entries a sequence can hold per store (the context length divided by `ratio`).
    pub max_entries: usize,
    /// Groups of the output projection: the attention output is written group-major, `[group][row][heads / groups * head_dim]`.
    pub o_groups: usize,
}

/// Float offsets of the regions of one layer's state inside the sequence's state buffer (see [`V4Shape::layout`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V4Layout {
    /// Compressed entries of the indexer (`max_entries x index.dim`).
    pub index_entries: usize,
    /// Compressed entries of the attention (`max_entries x head_dim`).
    pub entries: usize,
    /// Ring of the last `window` key vectors, slot `position % window`.
    pub ring: usize,
    /// Projections of the last `ratio` tokens before they are pooled, slot `position % ratio` (kv, gate; `coff * dim` wide).
    pub buf_kv: usize,
    pub buf_gate: usize,
    /// Overlap series of the last pooled window (`ratio x dim`) of a two-series compressor.
    pub ov_kv: usize,
    pub ov_gate: usize,
    pub index_buf_kv: usize,
    pub index_buf_gate: usize,
    pub index_ov_kv: usize,
    pub index_ov_gate: usize,
    /// Floats of the layer's state.
    pub total: usize,
}

impl V4Shape {
    /// 2 for a compressed sparse layer (two series with overlapping windows), 1 otherwise.
    pub fn coff(&self) -> usize {
        if self.index.is_some() { 2 } else { 1 }
    }

    /// Entries of the largest sequence per store, at least 1.
    pub fn entry_cap(&self) -> usize {
        self.max_entries.max(1)
    }

    /// The regions of the layer's state, each starting at a multiple of 1024 floats (4 KiB, so that a region is a valid storage-buffer view on every device).
    pub fn layout(&self) -> V4Layout {
        let mut at = 0usize;
        let mut take = |n: usize| -> usize {
            let start = at;
            at += n.div_ceil(1024) * 1024;
            start
        };
        let (hd, ratio) = (self.head_dim, self.ratio);
        let idim = self.index.map_or(0, |i| i.dim);
        let compressed = ratio > 0;
        let cap = self.entry_cap();
        let w = self.coff() * hd;
        let iw = 2 * idim;
        let index_entries = take(if self.index.is_some() { cap * idim } else { 0 });
        let entries = take(if compressed { cap * hd } else { 0 });
        let ring = take(self.window * hd);
        let buf_kv = take(if compressed { ratio * w } else { 0 });
        let buf_gate = take(if compressed { ratio * w } else { 0 });
        let ov_kv = take(if compressed && self.coff() == 2 { ratio * hd } else { 0 });
        let ov_gate = take(if compressed && self.coff() == 2 { ratio * hd } else { 0 });
        let index_buf_kv = take(ratio * iw);
        let index_buf_gate = take(ratio * iw);
        let index_ov_kv = take(ratio * idim);
        let index_ov_gate = take(ratio * idim);
        V4Layout { index_entries, entries, ring, buf_kv, buf_gate, ov_kv, ov_gate, index_buf_kv, index_buf_gate, index_ov_kv, index_ov_gate, total: at }
    }
}

/// Which compressor of a layer [`Stream::v4_compress`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V4Pool {
    /// The compressor of the attention (`head_dim` wide entries).
    Attention,
    /// The compressor of the indexer (`index.dim` wide entries, two series).
    Index,
}

/// Consecutive rows of one sequence handed to the DeepSeek-V4 operations.
pub struct V4Run<'a> {
    /// State buffer of the sequence (all layers; the layer starts at the byte offset given to the operation).
    pub state: &'a DeviceBuffer,
    pub first_row: usize,
    pub rows: usize,
    /// Position of the first row of the run.
    pub position: usize,
}

/// Device-resident parameters of a DeltaNet layer (all FP32).
pub struct DeltaWeights<'a> {
    /// `conv_dim x conv_kernel`
    pub conv: &'a DeviceBuffer,
    pub dt_bias: &'a DeviceBuffer,
    /// Negative decay rates (`-exp(A_log)`).
    pub decay: &'a DeviceBuffer,
    pub norm: &'a DeviceBuffer,
}

/// Shape and constants of a Kimi Delta Attention (KDA) layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaShape {
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
    pub lower_bound: Option<f32>,
}

impl KdaShape {
    /// Channels of the convolution: `[q | k | v]`.
    pub fn conv_dim(&self) -> usize {
        3 * self.heads * self.head_dim
    }

    /// Bytes of the recurrent matrices of one layer of one sequence (`heads x head_dim x head_dim`, FP32).
    pub fn rec_bytes(&self) -> usize {
        self.heads * self.head_dim * self.head_dim * 4
    }

    /// Bytes one layer of one sequence occupies in a state buffer: recurrent matrices, then convolution history,
    /// rounded up to 256 bytes.
    pub fn layer_state_bytes(&self) -> usize {
        (self.rec_bytes() + self.conv_dim() * (self.conv_kernel.saturating_sub(1)) * 4).next_multiple_of(256)
    }
}

/// Device-resident parameters of a KDA layer (all FP32).
pub struct KdaWeights<'a> {
    pub conv: &'a DeviceBuffer,
    pub dt_bias: &'a DeviceBuffer,
    /// Decay rate `rate` per head (`exp(A_log)`).
    pub rate: &'a DeviceBuffer,
    pub norm: &'a DeviceBuffer,
}

/// Shape and constants of an RWKV-6 or RWKV-7 layer (time-mix plus channel-mix block).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RwkvShape {
    pub hidden: usize,
    pub head_size: usize,
    /// Epsilon of the group norm over the heads of the time-mix output.
    pub group_eps: f32,
    pub v7: bool,
}

impl RwkvShape {
    pub fn heads(&self) -> usize {
        self.hidden / self.head_size.max(1)
    }

    /// Bytes of the WKV matrices of one layer of one sequence (`heads x head_size x head_size`, FP32).
    pub fn rec_bytes(&self) -> usize {
        self.heads() * self.head_size * self.head_size * 4
    }

    /// Byte offset of the token-shift vector of the time-mix block (`hidden` floats) inside the state of a layer; the one of the
    /// channel-mix block follows it.
    pub fn shift_offset(&self) -> usize {
        self.rec_bytes()
    }

    /// Bytes one layer of one sequence occupies in a state buffer: the WKV matrices, then the two token-shift vectors, rounded up to 256 bytes.
    pub fn layer_state_bytes(&self) -> usize {
        (self.rec_bytes() + 2 * self.hidden * 4).next_multiple_of(256)
    }
}

/// Device-resident per-layer vectors of an RWKV layer (all FP32).
pub struct RwkvWeights<'a> {
    /// Weight and bias of the group norm over the heads of the time-mix output.
    pub norm_weight: &'a DeviceBuffer,
    pub norm_bias: &'a DeviceBuffer,
    /// RWKV-7: `k_k`; RWKV-6: the bonus `u` (`time_mix_first`).
    pub k_k: &'a DeviceBuffer,
    /// RWKV-7 only: `k_a` and `r_k`.
    pub k_a: Option<&'a DeviceBuffer>,
    pub r_k: Option<&'a DeviceBuffer>,
}

/// The per-row inputs of [`Stream::rwkv7_wkv`] (`rows x hidden` floats each).
pub struct Rwkv7Inputs<'a> {
    pub r: &'a DeviceBuffer,
    pub k: &'a DeviceBuffer,
    pub v: &'a DeviceBuffer,
    /// Pre-activation decay (`w` adapter output).
    pub w: &'a DeviceBuffer,
    /// Pre-activation in-context learning rate (`a` adapter output).
    pub a: &'a DeviceBuffer,
    /// Pre-activation value mix (`v` adapter output); `None` stores the values in `v_first` instead of blending with it.
    pub v_res: Option<&'a DeviceBuffer>,
    /// Output gate (the `g` adapter output, already through its sigmoid).
    pub gate: &'a DeviceBuffer,
}

/// Quantization format of weights stored resident on the device.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
    Fp8E4m3,
    Fp8E5m2,
    NvFp4,
    /// OCP microscaling FP4 (GGUF type 39): 32 E2M1 values and one E8M0 scale per block.
    Mxfp4,
    /// GGML Q2_0 (GGUF type 42): 64 values per block, an f16 scale and 2-bit codes; value = (code - 1) * scale, so -1, 0, 1 or 2 times the scale.
    Q2_0,
    /// GGML TQ1_0 (GGUF type 34): 256 ternary values per block in base-3 digits (5 per byte) and an f16 scale at the end; value = (digit - 1) * scale.
    Tq1_0,
    /// GGML TQ2_0 (GGUF type 35): 256 ternary values per block as 2-bit codes and an f16 scale at the end; value = (code - 1) * scale.
    Tq2_0,
    /// fLLM 4-bit group format for AWQ / GPTQ weights (GGUF type 0x8000_0010 + log2(group / 32)): per group of 32, 64 or 128 values
    /// `group / 2` code bytes (value `2j` in the low nibble), an f16 scale and a zero-point byte; weight = (code - zero) * scale.
    Q4Z32,
    Q4Z64,
    Q4Z128,
    Q4ZP32,
    Q4ZP64,
    Q4ZP128,
    /// Device-only: NVFP4 weights in the Marlin W4A16 layout (CUDA, GPUs without FP4 tensor cores); never stored in a file.
    Nvfp4Marlin,
    Q4_K_Marlin,
    Fp8Marlin,
    Fp8Block,
    /// bitsandbytes NF4 (16-entry NormalFloat code book), 64 values per block: `[f32 absmax][32 code bytes]` (`fllm_gguf_probe::bnb`).
    Nf4B64,
    /// NF4, 128 values per block: `[f32 absmax][64 code bytes]`.
    Nf4B128,
    /// bitsandbytes FP4 (16-entry floating-point code book), 64 values per block.
    Fp4B64,
    /// FP4, 128 values per block.
    Fp4B128,
    /// LLM.int8() weights, 64 values per block: `[f32 row scale][64 i8]`.
    Int8Row,
    /// fLLM-specific packed ExLlamaV2 / ExLlamaV3 matrices (GGUF types 0x8000_0030 / 0x8000_0031): one self-describing blob per tensor,
    /// layout in `fllm_gguf_probe::exl`. They have no fixed block size; backends without a kernel get them expanded at upload.
    Exl2,
    Exl3,
    Other(u32),
}

impl QuantType {
    pub fn from_gguf_type_id(kind: u32) -> Self {
        match kind {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            29 => Self::IQ1_M,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            30 => Self::BF16,
            0x8000_0001 => Self::Fp8E4m3,
            0x8000_0002 => Self::Fp8E5m2,
            39 => Self::Mxfp4,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            42 => Self::Q2_0,
            40 => Self::NvFp4,
            41 => Self::Q4_K_Marlin,
            0x8000_0010 => Self::Q4Z32,
            0x8000_0011 => Self::Q4Z64,
            0x8000_0012 => Self::Q4Z128,
            0x8000_0014 => Self::Q4ZP32,
            0x8000_0015 => Self::Q4ZP64,
            0x8000_0016 => Self::Q4ZP128,
            0x8000_0020 => Self::Fp8Marlin,
            0x8000_0021 => Self::Fp8Block,
            fllm_gguf_probe::bnb::NF4_B64 => Self::Nf4B64,
            fllm_gguf_probe::bnb::NF4_B128 => Self::Nf4B128,
            fllm_gguf_probe::bnb::FP4_B64 => Self::Fp4B64,
            fllm_gguf_probe::bnb::FP4_B128 => Self::Fp4B128,
            fllm_gguf_probe::bnb::INT8_ROW => Self::Int8Row,
            0x8000_0030 => Self::Exl2,
            0x8000_0031 => Self::Exl3,
            other => Self::Other(other),
        }
    }

    pub fn to_gguf_type_id(&self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::Q8_K => 15,
            Self::IQ2_XXS => 16,
            Self::IQ2_XS => 17,
            Self::IQ3_XXS => 18,
            Self::IQ1_S => 19,
            Self::IQ1_M => 29,
            Self::IQ4_NL => 20,
            Self::IQ3_S => 21,
            Self::IQ2_S => 22,
            Self::IQ4_XS => 23,
            Self::BF16 => 30,
            Self::Fp8E4m3 => 0x8000_0001,
            Self::Fp8E5m2 => 0x8000_0002,
            Self::Mxfp4 => 39,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Q2_0 => 42,
            Self::NvFp4 => 40,
            Self::Q4_K_Marlin => 41,
            Self::Q4Z32 => 0x8000_0010,
            Self::Q4Z64 => 0x8000_0011,
            Self::Q4Z128 => 0x8000_0012,
            Self::Q4ZP32 => 0x8000_0014,
            Self::Q4ZP64 => 0x8000_0015,
            Self::Q4ZP128 => 0x8000_0016,
            Self::Nvfp4Marlin => 0x8000_0013,
            Self::Fp8Marlin => 0x8000_0020,
            Self::Fp8Block => 0x8000_0021,
            Self::Nf4B64 => fllm_gguf_probe::bnb::NF4_B64,
            Self::Nf4B128 => fllm_gguf_probe::bnb::NF4_B128,
            Self::Fp4B64 => fllm_gguf_probe::bnb::FP4_B64,
            Self::Fp4B128 => fllm_gguf_probe::bnb::FP4_B128,
            Self::Int8Row => fllm_gguf_probe::bnb::INT8_ROW,
            Self::Exl2 => 0x8000_0030,
            Self::Exl3 => 0x8000_0031,
            Self::Other(other) => *other,
        }
    }

    /// Group size of the 4-bit AWQ / GPTQ formats (`Q4Z*`).
    pub fn q4z_group(&self) -> Option<usize> {
        match self {
            Self::Q4Z32 | Self::Q4ZP32 => Some(32),
            Self::Q4Z64 | Self::Q4ZP64 => Some(64),
            Self::Q4Z128 | Self::Q4ZP128 => Some(128),
            Self::Nvfp4Marlin => Some(16),
            _ => None,
        }
    }

    /// MLX affine group-quantized weights (`MLXA` types, ids from `fllm_gguf_probe::MLX_AFFINE_BASE`): the packed words, scales and biases of an
    /// `mlx-community` checkpoint as they are. They travel as `Other(id)`; this decodes the id.
    pub fn mlx_affine(&self) -> Option<fllm_gguf_probe::MlxAffine> {
        match self {
            Self::Other(id) => fllm_gguf_probe::mlx_affine(*id),
            _ => None,
        }
    }

    /// Every MLX affine type with a group size of 32, 64 or 128 (the ones the native kernels of a backend cover; a backend lists them in
    /// `BackendCapabilities::supported_quants`).
    pub fn mlx_affine_common() -> Vec<QuantType> {
        let mut all = Vec::new();
        for bits in [2u32, 3, 4, 5, 6, 8] {
            for group in [32u32, 64, 128] {
                for bf16 in [false, true] {
                    all.push(Self::Other(fllm_gguf_probe::MlxAffine { bits, group, bf16 }.type_id()));
                }
            }
        }
        all
    }

    /// Group size of the 8-bit GPTQ format `Q8Z` / `Q8ZP` (GGUF types 0x8000_0018..=0x8000_001E; they travel as `Other(id)`).
    pub fn q8z_group(&self) -> Option<usize> {
        match self {
            Self::Other(id) => fllm_gguf_probe::q8z_group(*id).map(|g| g as usize),
            _ => None,
        }
    }

    /// Group size when this is the device-only 8-bit Marlin `uint8b128` weight (`0x8000_0028 + log2(group / 32)`).
    pub fn q8z_marlin_group(&self) -> Option<usize> {
        match self {
            Self::Other(0x8000_0028) => Some(32),
            Self::Other(0x8000_0029) => Some(64),
            Self::Other(0x8000_002A) => Some(128),
            _ => None,
        }
    }

    pub fn q8z_marlin_quant(group: usize) -> Self {
        match group {
            32 => Self::Other(0x8000_0028),
            64 => Self::Other(0x8000_0029),
            128 => Self::Other(0x8000_002A),
            _ => panic!("invalid Q8Z Marlin group size {group}"),
        }
    }

    /// The group argument of the Marlin entry points of the CUDA library: the group size of a `Q4Z` weight, and for a `Q8Z` Marlin weight the group size with bit 8 set
    /// (8-bit codes). `None` for raw non-Marlin `Q8Z` and every other format.
    pub fn marlin_group_arg(&self) -> Option<usize> {
        self.q4z_group().or_else(|| self.q8z_marlin_group().map(|g| g | 256))
    }

    /// Every `Q8Z` and `Q8ZP` type (the ones a backend with a native 8-bit group kernel lists in `BackendCapabilities::supported_quants`).
    pub fn q8z_common() -> Vec<QuantType> {
        vec![
            Self::Other(0x8000_0018),
            Self::Other(0x8000_0019),
            Self::Other(0x8000_001A),
            Self::Other(0x8000_001C),
            Self::Other(0x8000_001D),
            Self::Other(0x8000_001E),
        ]
    }

    pub fn is_q4zp(&self) -> bool {
        matches!(self, Self::Q4ZP32 | Self::Q4ZP64 | Self::Q4ZP128)
    }

    pub fn is_q8zp(&self) -> bool {
        matches!(self, Self::Other(id) if fllm_gguf_probe::q8zp_group(*id).is_some())
    }

    /// Geometry of the bitsandbytes types (`Nf4B64` ... `Int8Row`).
    pub fn bnb_layout(&self) -> Option<fllm_gguf_probe::bnb::Layout> {
        fllm_gguf_probe::bnb::layout(self.to_gguf_type_id())
    }

    pub fn is_bnb(&self) -> bool {
        self.bnb_layout().is_some()
    }

    /// Block size: number of values represented by one quant block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q4_K_Marlin | Self::Q5_K | Self::Q6_K | Self::Q8_K => 256,
            Self::IQ1_S | Self::IQ1_M | Self::IQ2_XXS | Self::IQ2_XS | Self::IQ2_S | Self::IQ3_XXS | Self::IQ3_S => {
                256
            }
            Self::IQ4_NL => 32,
            Self::IQ4_XS | Self::Tq1_0 | Self::Tq2_0 => 256,
            Self::Fp8E4m3 | Self::Fp8E5m2 | Self::Fp8Marlin | Self::Fp8Block | Self::Exl2 | Self::Exl3 => 1,
            Self::Mxfp4 => 32,
            Self::NvFp4 | Self::Q2_0 => 64,
            Self::Q4Z32 | Self::Q4ZP32 => 32,
            Self::Q4Z64 | Self::Q4ZP64 => 64,
            Self::Q4Z128 | Self::Q4ZP128 => 128,
            Self::Nvfp4Marlin => 16,
            Self::Nf4B64 | Self::Fp4B64 | Self::Int8Row => 64,
            Self::Nf4B128 | Self::Fp4B128 => 128,
            Self::Other(id) => fllm_gguf_probe::q8z_group(*id)
                .map(|g| g as usize)
                .or_else(|| self.q8z_marlin_group())
                .unwrap_or_else(|| fllm_gguf_probe::mlx_affine(*id).map_or(32, |m| m.group as usize)),
        }
    }

    /// Bytes consumed by one quant block.
    pub fn block_bytes(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K | Self::Q4_K_Marlin => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ2_S => 82,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ1_M => 56,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ4_XS => 136,
            Self::Fp8E4m3 | Self::Fp8E5m2 | Self::Fp8Marlin | Self::Fp8Block | Self::Exl2 | Self::Exl3 => 1,
            Self::Mxfp4 => 17,
            Self::Q2_0 => 18,
            Self::Tq1_0 => 54,
            Self::Tq2_0 => 66,
            Self::NvFp4 => 36,
            Self::Q4Z32 | Self::Q4ZP32 => 19,
            Self::Q4Z64 | Self::Q4ZP64 => 35,
            Self::Q4Z128 | Self::Q4ZP128 => 67,
            Self::Nf4B64 | Self::Fp4B64 => 36,
            Self::Nf4B128 | Self::Fp4B128 | Self::Int8Row => 68,
            Self::Other(id) => fllm_gguf_probe::q8z_group(*id)
                .map(|g| g as usize + 3)
                .or_else(|| self.q8z_marlin_group().map(|g| g + 3))
                .unwrap_or_else(|| fllm_gguf_probe::mlx_affine(*id).map_or(32, |m| m.block_bytes() as usize)),
            _ => 32,
        }
    }
}

/// Opaque handle to a buffer in device memory.
///
/// `offset..offset + size` is the visible window; `capacity` is the size of the whole
/// allocation, so a pooled sub-slice can be widened again when it is recycled.
#[derive(Clone)]
pub struct DeviceBuffer {
    pub id: u64,
    pub offset: usize,
    pub size: usize,
    pub capacity: usize,
    pub device_id: usize,
    pub handle: Arc<dyn Any + Send + Sync>,
}

impl DeviceBuffer {
    pub fn new(
        id: u64,
        size: usize,
        device_id: usize,
        handle: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            id,
            offset: 0,
            size,
            capacity: size,
            device_id,
            handle,
        }
    }

    /// An empty stand-in buffer that owns no allocation (size 0, no device handle):
    /// used where a released pool slot must keep a `DeviceBuffer` field without holding
    /// memory (elastic VRAM, `docs/vram-elastic.md`). No kernel may read it; the slot's
    /// policy and table entries agree that the expert is missing while it stands there.
    pub fn empty() -> Self {
        Self { id: 0, offset: 0, size: 0, capacity: 0, device_id: 0, handle: Arc::new(()) }
    }

    /// Whether this buffer owns no allocation (see [`DeviceBuffer::empty`]).
    pub fn is_empty_alloc(&self) -> bool {
        self.id == 0 && self.size == 0
    }

    /// Create a sub-slice of this buffer without performing an allocation.
    pub fn slice(&self, offset: usize, len: usize) -> Result<Self, BackendError> {
        if offset.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(BackendError::BufferError(format!(
                "buffer sub-slice out of bounds: offset {offset} + len {len} > size {}",
                self.size
            )));
        }
        Ok(Self {
            id: self.id,
            offset: self.offset + offset,
            size: len,
            capacity: self.capacity,
            device_id: self.device_id,
            handle: Arc::clone(&self.handle),
        })
    }
}

/// Pre-allocated buffer pool preventing device allocations during decode steps.
///
/// After the first step of a given shape every `acquire` is served from the pool; the pool
/// itself never reallocates its `Vec` once it holds every buffer a step uses.
pub struct BufferPool {
    backend: Arc<dyn Backend>,
    pool: Vec<DeviceBuffer>,
    allocated_total: usize,
}

impl BufferPool {
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        Self {
            backend,
            pool: Vec::new(),
            allocated_total: 0,
        }
    }

    /// Preallocate a set of scratch buffers of given sizes.
    pub fn preallocate(&mut self, sizes: &[usize]) -> Result<(), BackendError> {
        self.pool.reserve(sizes.len());
        for &sz in sizes {
            let buf = self.backend.allocate_buffer(sz)?;
            self.allocated_total += sz;
            self.pool.push(buf);
        }
        Ok(())
    }

    /// Acquire a buffer of at least `size` bytes from the pool: the smallest free buffer that
    /// fits, so a small request does not take the buffer a later large request needs.
    pub fn acquire(&mut self, size: usize) -> Result<DeviceBuffer, BackendError> {
        let best = self
            .pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity >= size)
            .min_by_key(|(_, b)| b.capacity)
            .map(|(pos, _)| pos);
        if let Some(pos) = best {
            let buf = self.pool.swap_remove(pos);
            buf.slice(0, size)
        } else {
            let buf = self.backend.allocate_buffer(size)?;
            self.allocated_total += size;
            Ok(buf)
        }
    }

    /// Return a buffer to the pool for reuse, widened to its whole allocation.
    pub fn recycle(&mut self, buffer: DeviceBuffer) {
        self.pool.push(DeviceBuffer {
            offset: 0,
            size: buffer.capacity,
            ..buffer
        });
    }

    pub fn total_allocated_bytes(&self) -> usize {
        self.allocated_total
    }
}

/// Resident model weight stored on the device in native quantized representation.
#[derive(Clone)]
pub struct DeviceWeight {
    pub name: String,
    pub buffer: DeviceBuffer,
    pub quant_type: QuantType,
    pub rows: usize,
    pub cols: usize,
    pub bias: Option<DeviceBuffer>,
    /// Per-tensor factor applied to every output of this weight (NVFP4 checkpoints); 1.0 otherwise.
    pub scale: f32,
    pub perm: Option<DeviceBuffer>,
}

/// Device-resident Paged KV Cache block pool.
///
/// Layout, shared with the CPU decoder (`rust_decoder.rs`, `write_cache`/`read_slot`), per
/// pool and per layer `l` starting at 16-bit word `l * words_per_layer_*`, with
/// `slots = pool_blocks * block_size` and `kv = kv_heads * dim`:
/// - f16 (`kv_kind == 1`): `slots * kv` IEEE half words; value `(slot, head, d)` is word
///   `slot * kv + head * dim + d`.
/// - q8 (`kv_kind == 2`): `(slots * kv).div_ceil(2)` words holding one signed byte per value
///   (little endian, byte `slot * kv + c`), followed by `slots * (kv / group)` f16 scales,
///   scale `slot * (kv / group) + c / group`, with `group = kv_quant_group(dim)`. A value is
///   `byte as i8 * scale`.
///
/// A layer may start at an odd word, so device kernels address the pools in 16-bit units.
#[derive(Clone)]
pub struct DeviceKvCache {
    pub key_pool: DeviceBuffer,
    pub value_pool: DeviceBuffer,
    /// Packed key/value formats (`crate::kv_format::pack_kind`); 1 = f16, 2 = q8_0 for both.
    pub kv_kind: i32,
    pub layers: usize,
    pub pool_blocks: usize,
    pub block_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub words_per_layer_k: usize,
    pub words_per_layer_v: usize,
    pub layout: Option<crate::kv_geometry::KvPoolLayout>,
    pub layer_geoms: Option<Vec<crate::config::LayerGeom>>,
}

/// Values sharing one f16 scale in a q8 KV cache: 32 when `dim` is a multiple of 32,
/// otherwise the whole head.
pub fn kv_quant_group(dim: usize) -> usize {
    if dim.is_multiple_of(32) {
        32
    } else {
        dim
    }
}

/// 16-bit words of one layer of a KV pool holding `kv_heads x dim` values per slot.
pub fn kv_layer_words(kv_kind: i32, slots: usize, kv_heads: usize, dim: usize) -> usize {
    let format = crate::kv_format::KvFormat::from_code(kv_kind).unwrap_or(crate::kv_format::KvFormat::F16);
    format.layer_words(slots, kv_heads, dim)
}

impl DeviceKvCache {
    /// (key, value) formats of the pools.
    pub fn formats(&self) -> (crate::kv_format::KvFormat, crate::kv_format::KvFormat) {
        crate::kv_format::unpack_kind(self.kv_kind)
            .unwrap_or((crate::kv_format::KvFormat::F16, crate::kv_format::KvFormat::F16))
    }

    /// Region layout of the key pool (`dim = head_dim`) and the value pool (`dim = value_dim`).
    pub fn layouts(&self) -> (crate::kv_format::KvLayout, crate::kv_format::KvLayout) {
        let (k, v) = self.formats();
        (
            crate::kv_format::KvLayout::new(k, self.slots(), self.kv_heads, self.head_dim),
            crate::kv_format::KvLayout::new(v, self.slots(), self.kv_heads, self.value_dim),
        )
    }

    pub fn slots(&self) -> usize {
        self.pool_blocks * self.block_size
    }

    pub fn layer_key_offset(&self, layer: usize) -> usize {
        self.layout.as_ref().map_or(layer * self.words_per_layer_k, |l| {
            l.key_offsets.get(layer).copied().unwrap_or(layer * self.words_per_layer_k)
        })
    }

    pub fn layer_value_offset(&self, layer: usize) -> usize {
        self.layout.as_ref().map_or(layer * self.words_per_layer_v, |l| {
            l.value_offsets.get(layer).copied().unwrap_or(layer * self.words_per_layer_v)
        })
    }

    pub fn layer_key_words(&self, layer: usize) -> usize {
        self.layout.as_ref().map_or(self.words_per_layer_k, |l| {
            l.key_words.get(layer).copied().unwrap_or(self.words_per_layer_k)
        })
    }

    pub fn layer_value_words(&self, layer: usize) -> usize {
        self.layout.as_ref().map_or(self.words_per_layer_v, |l| {
            l.value_words.get(layer).copied().unwrap_or(self.words_per_layer_v)
        })
    }

    pub fn layer_kv_heads(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.kv_heads, |g| g.kv_heads)
    }

    pub fn layer_head_dim(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.head_dim, |g| g.head_dim)
    }

    pub fn layer_value_dim(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.value_dim, |g| g.value_dim)
    }

    /// Validate the geometry and compute the per-layer sizes; pools are allocated by the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn geometry(
        layers: usize,
        pool_blocks: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        kv_kind: i32,
    ) -> Result<(usize, usize), BackendError> {
        let Some((key_format, value_format)) = crate::kv_format::unpack_kind(kv_kind) else {
            return Err(BackendError::UnsupportedOperation(format!("unknown KV cache kind {kv_kind}")));
        };
        key_format.check_dim(head_dim).map_err(BackendError::UnsupportedOperation)?;
        value_format.check_dim(value_dim).map_err(BackendError::UnsupportedOperation)?;
        if layers == 0 || pool_blocks == 0 || block_size == 0 || kv_heads == 0 {
            return Err(BackendError::InvalidShape("empty KV cache".into()));
        }
        if head_dim == 0 || value_dim == 0 {
            return Err(BackendError::InvalidShape("zero KV head width".into()));
        }
        let slots = pool_blocks
            .checked_mul(block_size)
            .ok_or_else(|| BackendError::InvalidShape("KV slot count overflows".into()))?;
        Ok((
            key_format.layer_words(slots, kv_heads, head_dim),
            value_format.layer_words(slots, kv_heads, value_dim),
        ))
    }
}

/// RoPE configuration passed to rotary kernels.
///
/// `cos`/`sin` are `positions x rope_dim / 2` tables. They are shared (`Arc`) so a decode step
/// does not copy them; device backends upload each table once and recognise it by pointer.
#[derive(Debug, Clone)]
pub struct RopeParams {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub rope_dim: usize,
    pub neox: bool,
    pub cos: Arc<Vec<f32>>,
    pub sin: Arc<Vec<f32>>,
}

impl RopeParams {
    /// Check table coverage and buffer sizes (`q_bytes`/`k_bytes`) for `positions`.
    pub fn validate(
        &self,
        positions: &[usize],
        q_bytes: usize,
        k_bytes: usize,
    ) -> Result<(), BackendError> {
        let half = self.rope_dim / 2;
        let shape = |msg: String| Err(BackendError::InvalidShape(msg));
        if !self.rope_dim.is_multiple_of(2) || self.rope_dim > self.dim || half == 0 {
            return shape(format!(
                "rope width {} invalid for head width {}",
                self.rope_dim, self.dim
            ));
        }
        if self.cos.len() != self.sin.len() || !self.cos.len().is_multiple_of(half) {
            return shape("rope cos/sin tables differ or are not rows of rope_dim/2".into());
        }
        let max_position = self.cos.len() / half;
        if let Some(&p) = positions.iter().find(|&&p| p >= max_position) {
            return shape(format!("rope position {p} >= table length {max_position}"));
        }
        let rows = positions.len();
        if q_bytes < rows * self.heads * self.dim * 4 || k_bytes < rows * self.kv_heads * self.dim * 4
        {
            return shape("rope q/k buffers smaller than rows x heads x dim".into());
        }
        Ok(())
    }
}

/// Check a `kv_cache_write` batch: `slots.len()` rows of `kv_heads x dim` keys and values.
pub fn validate_kv_write(
    kv: &DeviceKvCache,
    layer_idx: usize,
    slots: &[usize],
    k_bytes: usize,
    v_bytes: usize,
) -> Result<(), BackendError> {
    let shape = |msg: String| Err(BackendError::InvalidShape(msg));
    if layer_idx >= kv.layers {
        return shape(format!("layer {layer_idx} >= {} cached layers", kv.layers));
    }
    if let Some(&s) = slots.iter().find(|&&s| s >= kv.slots()) {
        return shape(format!("KV slot {s} >= {} pool slots", kv.slots()));
    }
    let rows = slots.len();
    let kh = kv.layer_kv_heads(layer_idx);
    let kd = kv.layer_head_dim(layer_idx);
    let vd = kv.layer_value_dim(layer_idx);
    if k_bytes < rows * kh * kd * 4
        || v_bytes < rows * kh * vd * 4
    {
        return shape("kv_cache_write sources smaller than rows x kv_heads x dim".into());
    }
    Ok(())
}

/// A gated activation with a clamp, for the feed-forward blocks of Hy4, GLM-5-Next and Kimi K3 (see [`Stream::glu_clamped`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClampedGlu {
    /// `g = min(gate, limit); out = g * sigmoid(g) * clamp(up, -limit, limit)`.
    Clamp(f32),
    /// SiTU: `out = beta * tanh(gate / beta) * sigmoid(gate) * u`, `u = linear_beta * tanh(up / linear_beta)` (`up` itself when `linear_beta` is 0).
    Situ(f32, f32),
}

/// How a hyper-connection block turns its learned mixes into weights (see [`Stream::hc_mix`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HcMode {
    /// Hy4: `pre = sigmoid(..) + eps`, `post = magnitude * sigmoid(..) + eps`, no mixing matrix.
    Independent { magnitude: f32 },
    /// GLM-5-Next, DeepSeek-V4: `post = 2 * sigmoid(..)`, a row-softmax mixing matrix projected towards doubly stochastic with `iters` Sinkhorn steps.
    Sinkhorn { iters: usize },
    /// The final collapse of the streams: `pre` only.
    Head,
    /// The final collapse as the mean of the streams (no weights).
    Mean,
}

impl HcMode {
    /// Width of one row of the learned mixes for `hc` streams.
    pub fn mix_width(&self, hc: usize) -> usize {
        match self {
            HcMode::Independent { .. } => 2 * hc,
            HcMode::Sinkhorn { .. } => (2 + hc) * hc,
            HcMode::Head => hc,
            HcMode::Mean => 0,
        }
    }
}

/// Shape of the lightning indexer of a sparse-attention layer (DeepSeek-V3.2, GLM-5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsaParams {
    /// Indexer heads and the width of a query / key.
    pub heads: usize,
    pub dim: usize,
    /// Positions kept per row.
    pub topk: usize,
    /// Block table stride and tokens per cache block of the batch.
    pub stride: usize,
    pub block_size: usize,
    /// `dim^-0.5` and `heads^-0.5`.
    pub scale: f32,
    pub head_scale: f32,
    /// K-pool indexer (GLM-5-Next): tokens per pool (1: no pools). The store then holds `2 * dim` floats per slot (key, gate score), the selection keeps
    /// `topk / kpool` pools and, with `always_tail`, the tokens of the incomplete last pool.
    pub kpool: usize,
    pub always_tail: bool,
}

impl DsaParams {
    /// Floats the key store keeps per cache slot.
    pub fn store_width(&self) -> usize {
        if self.kpool > 1 { 2 * self.dim } else { self.dim }
    }

    /// Entries per row of the selection written by [`Stream::dsa_select`].
    pub fn sel_width(&self) -> usize {
        if self.kpool > 1 { self.topk / self.kpool * self.kpool + if self.always_tail { self.kpool - 1 } else { 0 } } else { self.topk }
    }
}

/// Block-sparse attention of MiniMax-M3 (see [`Stream::block_select`], [`Stream::block_attention`]): a small indexer with `heads` query heads and one key
/// per token scores the keys of a sequence, pools the scores per `block` keys (their maximum), keeps the newest `local` blocks and the best `topk` blocks in all
/// (ties: the lower block) for every indexer head; attention head `h` reads the blocks of indexer head `h / (attention heads / heads)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockSparseParams {
    pub heads: usize,
    pub dim: usize,
    pub block: usize,
    pub topk: usize,
    pub local: usize,
    /// Block table stride and page size of the KV cache.
    pub stride: usize,
    pub block_size: usize,
}

/// Attention of Inkling (see [`Stream::rel_attention`]): no rotary embeddings; the score of a key at distance `d` is `dot(q * tau, k) * scale + tau * sum_c rel[c] *
/// profile[c][d]` (the bias exists for `d < extent`), with `tau = 1 + log_alpha * ln(max(1, (position + 1) / log_floor))` when `log_floor > 0` (else 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelAttnParams {
    pub heads: usize,
    pub kv_heads: usize,
    /// Key and value width.
    pub head_dim: usize,
    /// Channels of the relative bias (`rel` has `d_rel` values per head and row; `profile` is `d_rel x extent`).
    pub d_rel: usize,
    pub extent: usize,
    /// Keys visible to a row: the newest `window` (0: all).
    pub window: usize,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub scale: f32,
    /// Block table stride and page size of the KV cache.
    pub stride: usize,
    pub block_size: usize,
}

/// Paged Attention parameters.
///
/// Row `r` of a batch attends to positions `start..lengths[r]` of its block table, where
/// `start` is `(n - 1) / chunk * chunk` with `chunk`, otherwise `n - min(n, window)` with
/// `window`, otherwise 0. A score is `dot(q, k) * scale`, plus `alibi_slopes[h] * (p - (n-1))`,
/// then soft-capped as `cap * tanh(s / cap)`. A sink adds `exp(sinks[h])` to the softmax
/// denominator without a value.
#[derive(Debug, Clone)]
pub struct AttentionParams {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub stride: usize,
    pub block_size: usize,
    pub scale: f32,
    pub softcap: Option<f32>,
    pub window: Option<usize>,
    pub chunk: Option<usize>,
    pub sinks: Option<Arc<Vec<f32>>>,
    pub alibi_slopes: Option<Arc<Vec<f32>>>,
    /// Host-resident window mode only: blocks before the visible range may
    /// hold -1 (non-resident). Kernels that honour `window`/`chunk` start
    /// at the visible range and never read them; dense kernels validate
    /// the full range. Set only by the resident decoder path.
    pub prefix_unresident: bool,
}

impl AttentionParams {
    /// Check the batch against the cache geometry: shapes, positive lengths and every block a
    /// row reads lies inside the pool. Devices read the cache unchecked, so this runs first.
    pub fn validate(
        &self,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
    ) -> Result<(), BackendError> {
        self.validate_blocks(kv, block_tables, lengths, layer_idx, true)
    }

    /// [`validate`](Self::validate), with the walk over every row's blocks (cost: rows x blocks per call) only when `check_blocks`. The blocks
    /// of one forward pass are the same for all its layers, so a stream that knows it has checked them once may skip them.
    pub fn validate_blocks(
        &self,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        check_blocks: bool,
    ) -> Result<(), BackendError> {
        let shape = |msg: String| Err(BackendError::InvalidShape(msg));
        if self.num_kv_heads == 0
            || self.num_heads == 0
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
        {
            return shape(format!(
                "attention heads {} not a multiple of kv heads {}",
                self.num_heads, self.num_kv_heads
            ));
        }
        let kh = kv.layer_kv_heads(layer_idx);
        let kd = kv.layer_head_dim(layer_idx);
        let vd = kv.layer_value_dim(layer_idx);
        if kh != self.num_kv_heads
            || kd != self.head_dim
            || vd != self.value_dim
            || kv.block_size != self.block_size
        {
            return shape("attention parameters do not match the KV cache".into());
        }
        if layer_idx >= kv.layers {
            return shape(format!("layer {layer_idx} >= {} cached layers", kv.layers));
        }
        if self.stride == 0 || block_tables.len() != lengths.len() * self.stride {
            return shape(format!(
                "block tables hold {} entries, expected {} rows x stride {}",
                block_tables.len(),
                lengths.len(),
                self.stride
            ));
        }
        for (name, values) in [("sinks", &self.sinks), ("alibi slopes", &self.alibi_slopes)] {
            if values.as_ref().is_some_and(|v| v.len() < self.num_heads) {
                return shape(format!("{name} shorter than {} heads", self.num_heads));
            }
        }
        if self.chunk == Some(0) || self.window == Some(0) {
            return shape("zero attention chunk or window".into());
        }
        if !check_blocks {
            return Ok(());
        }
        for (r, &n) in lengths.iter().enumerate() {
            if n <= 0 || (n as usize).div_ceil(self.block_size) > self.stride {
                return shape(format!("row {r}: length {n} does not fit its block table"));
            }
            // Only the blocks this call reads need to be inside the pool,
            // and only in window mode (`prefix_unresident`, set only by the
            // host-resident decoder): sliding-window/chunked kernels start
            // at the visible range and never read earlier blocks, which the
            // resident remap marks -1. Every other caller validates the
            // full visible range, so a stray -1 is an error as before.
            // Kernels verified to start at the visible range: CPU scalar
            // and tiled (`cpu_attention`), CUDA decode/prefill kernels
            // (window/chunk arguments), Vulkan decode/prefill plans
            // (`start_of`). Packed prefill and prefix-sharing paths run
            // only through `attention_paged` with these params.
            let start = if self.prefix_unresident {
                match (self.chunk, self.window) {
                    (Some(c), _) => (n as usize - 1) / c * c,
                    (None, Some(w)) => (n as usize).saturating_sub(w),
                    (None, None) => 0,
                }
            } else {
                0
            };
            let first_block = start / self.block_size.max(1);
            let blocks = &block_tables[r * self.stride..][first_block..(n as usize).div_ceil(self.block_size)];
            if blocks
                .iter()
                .any(|&b| b < 0 || b as usize >= kv.pool_blocks)
            {
                return shape(format!("row {r}: KV block outside the pool"));
            }
        }
        Ok(())
    }
}

/// Logit sampling parameters for device-side sampling.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub rows: usize,
    pub vocab_size: usize,
}

/// One row of a `Stream::sample_rows` batch: what the sampler does to the logits of one sequence. The layout is shared with the CUDA
/// kernel (`FllmSampleRow` in cuda/sampling.cu): 80 bytes, 8-byte aligned.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleRowParams {
    /// At most 1e-5: greedy.
    pub temperature: f32,
    /// 0 or 1: off.
    pub top_p: f32,
    pub min_p: f32,
    /// 1: off.
    pub typical_p: f32,
    /// 0: off.
    pub top_k: i32,
    /// 1: off.
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Philox key of the request and the number of the draw (see `sampling::philox_uniform`).
    pub seed: u64,
    pub draw: u64,
    /// Slice `pen_off .. pen_off + pen_len` of `SampleBatch::pen`: the distinct tokens of the penalty window and their counts.
    pub pen_off: i32,
    pub pen_len: i32,
    /// Slice of `SampleBatch::bias`.
    pub bias_off: i32,
    pub bias_len: i32,
    /// Row of `SampleBatch::mask` (a bit per token, set = allowed), -1: no grammar mask.
    pub mask_row: i32,
    /// 0: no log-probabilities, 1: of the raw logits (before bias, penalties and temperature), 2: of the sampled distribution.
    pub logprobs_mode: i32,
    /// Alternatives to report (at most 20; at most `SampleBatch::top_stride`).
    pub top_n: i32,
    pub pad: i32,
}

impl Default for SampleRowParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            draw: 0,
            pen_off: 0,
            pen_len: 0,
            bias_off: 0,
            bias_len: 0,
            mask_row: -1,
            logprobs_mode: 0,
            top_n: 0,
            pad: 0,
        }
    }
}

/// The rows to sample and the per-row lists they point into.
#[derive(Debug, Clone, Copy)]
pub struct SampleBatch<'a> {
    pub rows: &'a [SampleRowParams],
    /// `(token, count)` pairs of the penalty windows.
    pub pen: &'a [(i32, i32)],
    pub bias: &'a [(i32, f32)],
    /// `mask_rows x mask_words` words, a bit per token.
    pub mask: &'a [u32],
    pub mask_words: usize,
    /// Alternatives stored per row in `SampleOutput::top_*` (0 = none, at most 20).
    pub top_stride: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SampleOutput {
    /// The sampled token of each row; -1 when the controls left no token.
    pub ids: Vec<i32>,
    /// Log-probability of the sampled token (0 without `logprobs_mode`).
    pub logprobs: Vec<f32>,
    /// `rows x top_stride` alternatives, best first; id -1 and -inf where there are fewer.
    pub top_ids: Vec<i32>,
    pub top_logprobs: Vec<f32>,
}

impl SampleBatch<'_> {
    /// Check the offsets, lengths and sizes that both the CUDA kernel and the host reference rely on.
    pub fn validate(&self, vocab: usize) -> Result<(), BackendError> {
        let bad = |what: String| Err(BackendError::InvalidShape(what));
        if self.top_stride > 20 {
            return bad(format!("sample_rows: top_stride {} exceeds 20", self.top_stride));
        }
        for (r, p) in self.rows.iter().enumerate() {
            let pen_end = p.pen_off.checked_add(p.pen_len);
            let bias_end = p.bias_off.checked_add(p.bias_len);
            if p.pen_off < 0 || p.pen_len < 0 || pen_end.is_none_or(|e| e as usize > self.pen.len()) {
                return bad(format!("sample_rows: row {r} penalty range outside the list"));
            }
            if p.bias_off < 0 || p.bias_len < 0 || bias_end.is_none_or(|e| e as usize > self.bias.len()) {
                return bad(format!("sample_rows: row {r} bias range outside the list"));
            }
            if p.mask_row >= 0 && ((p.mask_row as usize + 1) * self.mask_words > self.mask.len() || self.mask_words < vocab.div_ceil(32)) {
                return bad(format!("sample_rows: row {r} mask row outside the bitmask"));
            }
            if !(0..=2).contains(&p.logprobs_mode) || p.top_n < 0 || (p.logprobs_mode != 0 && p.top_n as usize > self.top_stride) {
                return bad(format!("sample_rows: row {r} logprobs mode or top_n invalid"));
            }
        }
        Ok(())
    }
}

/// Capabilities and hardware features advertised by a backend.
#[derive(Debug, Clone)]
pub struct BackendCapabilities {
    pub name: String,
    pub supported_quants: Vec<QuantType>,
    pub supports_rms_norm: bool,
    pub supports_grouped_rms_norm: bool,
    pub supports_layer_norm: bool,
    pub supports_rope: bool,
    pub supports_swiglu: bool,
    pub supports_geglu: bool,
    pub supports_paged_attention: bool,
    pub supports_kv_cache_write: bool,
    pub supports_embedding_lookup: bool,
    pub supports_device_sampling: bool,
    /// `Stream::sample_rows` runs the whole sampler (penalties, bias, grammar mask, temperature, top-k / min-p / typical-p / top-p, a seeded
    /// draw, log-probabilities) on the device; backends without it return logits to the host.
    pub sample_on_device: bool,
    pub supports_residual_add: bool,
    pub supports_moe: bool,
    pub max_batch_size: usize,
    pub max_context: usize,
}

impl BackendCapabilities {
    pub fn supports_quant(&self, quant: QuantType) -> bool {
        // block-wise FP8 tile shapes other than 128 x 128 are `Other` types: a backend that lists `Fp8Block` runs every tile shape of the format
        if let QuantType::Other(id) = quant {
            if fllm_gguf_probe::fp8b_type(id) {
                return self.supported_quants.contains(&QuantType::Fp8Block);
            }
        }
        self.supported_quants.contains(&quant)
    }
}

/// The step behind the norm in [`Stream::norm_then`]; the vectors have one value per column.
#[derive(Clone, Copy)]
pub enum NormThen<'a> {
    /// `out = norm * (1 + scale) + shift`
    Modulate {
        scale: &'a DeviceBuffer,
        shift: Option<&'a DeviceBuffer>,
    },
    /// `out += tanh(gate) * norm`
    TanhGate(&'a DeviceBuffer),
    /// `out += gate * norm` (plain gate used by Wan blocks)
    PlainGate(&'a DeviceBuffer),
}

/// Asynchronous stream/command queue for enqueuing operations on a device.
pub trait Stream: Send {
    /// Type of the activation buffers of this stream (`FLLM_ACT_DTYPE`, see `act_dtype`). Buffers are still sized for FP32; a narrow stream
    /// fills the first half. Backends without narrow activations are FP32.
    fn act_dtype(&self) -> act_dtype::ActDtype {
        act_dtype::ActDtype::F32
    }

    /// Host FP32 activations (the embeddings of a step) into an activation buffer of the stream's type.
    fn upload_activations(&mut self, dst: &mut DeviceBuffer, src: &[f32]) -> Result<(), BackendError> {
        // SAFETY: an f32 slice is plain bytes.
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) };
        self.upload(dst, bytes)
    }

    /// `FLLM_WORKSPACE_ROWS`: size the persistent scratch of the stream once for batches of up to `rows` rows (layers up to `cols` wide at the input,
    /// `out_cols` at the output), so that nothing is allocated later in a run of that size. Backends without such scratch ignore it.
    fn reserve_workspace(&mut self, _rows: usize, _cols: usize, _out_cols: usize) -> Result<(), BackendError> {
        Ok(())
    }

    /// `quantized_linear` for an input and output that are FP32 whatever the stream's activation type (the logits head reads the widened final
    /// norm output and writes the logits).
    fn quantized_linear_wide(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        self.quantized_linear(out, x, weight, bias)
    }

    /// Per-head RMS norm of q and k (weights of the head width; `None` = no norm of that tensor), rotary embedding and f16 KV-cache write in one kernel
    /// (`FLLM_FUSE_QK_NORM_ROPE`, norm before the rotation). Returns `false` when it did nothing.
    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write_qknorm(
        &mut self,
        _q: &mut DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _q_norm: Option<&DeviceBuffer>,
        _k_norm: Option<&DeviceBuffer>,
        _eps: f32,
        _kv: &DeviceKvCache,
        _layer_idx: usize,
        _positions: &[usize],
        _slots: &[usize],
        _params: &RopeParams,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// The three column blocks (`widths`) of the row-major activation array `src` (`rows` rows) into three dense arrays. Returns `false` when unsupported.
    fn split_columns(&mut self, _dst: [&mut DeviceBuffer; 3], _src: &DeviceBuffer, _rows: usize, _widths: [usize; 3]) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out = glu(gu[:, :ff], gu[:, ff:])` for the merged gate/up result `gu` (`rows x 2 ff`). Returns `false` when unsupported.
    fn glu_merged(&mut self, _out: &mut DeviceBuffer, _gu: &DeviceBuffer, _rows: usize, _ff: usize, _geglu: bool) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Bias, optional per-head norm of q and k, rotary embedding and f16 KV-cache write for the merged q/k/v result `qkv` (`rows x (q + k + v)`, widths in
    /// `widths`): the rotated queries go to the dense `q_out`. Returns `false` when it did nothing.
    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write_qkv(
        &mut self,
        _q_out: &mut DeviceBuffer,
        _qkv: &DeviceBuffer,
        _widths: [usize; 3],
        _bias: Option<&DeviceBuffer>,
        _q_norm: Option<&DeviceBuffer>,
        _k_norm: Option<&DeviceBuffer>,
        _eps: f32,
        _kv: &DeviceKvCache,
        _layer_idx: usize,
        _positions: &[usize],
        _slots: &[usize],
        _params: &RopeParams,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `dst` (FP32, same element count) = the activation buffer `src` of the stream's type. For FP32 streams a copy.
    fn widen_activations(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        self.copy_buffer(dst, src)
    }

    /// The activation buffer `dst` (stream's type) = `src` (FP32, same element count). For FP32 streams a copy.
    fn narrow_activations(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        self.copy_buffer(dst, src)
    }

    /// `FLLM_ACT_CHECK`: largest finite |value| and the number of NaN / Inf values among the first `count` values of an activation buffer.
    /// `None` when the backend cannot say.
    fn check_activations(&mut self, _buf: &DeviceBuffer, _count: usize) -> Result<Option<(f32, u32)>, BackendError> {
        Ok(None)
    }

    /// Sum `len` activation values of `buf` over the ranks of a tensor-parallel group with a device-pointer collective that is ordered on this
    /// stream (no round trip through host memory). `Ok(false)`: this stream cannot do it and the caller uses the host path.
    fn device_all_reduce(&mut self, _buf: &mut DeviceBuffer, _len: usize, _group: &dyn crate::comm::DeviceCollectives) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Gather `len` values of `buf` from every rank of a group into `recv` (rank order, `group.size() * len`
    /// values) with a device-pointer collective ordered on this stream. `Ok(false)`: this stream cannot do it
    /// and the caller refuses loudly instead of staging through host memory.
    fn device_all_gather(
        &mut self,
        _buf: &DeviceBuffer,
        _len: usize,
        _recv: &mut DeviceBuffer,
        _group: &dyn crate::comm::DeviceCollectives,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Exchange per-rank segments of `send` for those of `recv` over a device-pointer all-to-all ordered on this
    /// stream (the expert dispatch): `send_counts`/`recv_counts` are element counts per rank. `Ok(false)`: this
    /// stream cannot do it; the caller refuses loudly instead of staging through host memory.
    fn device_all_to_all(
        &mut self,
        _send: &DeviceBuffer,
        _send_counts: &[usize],
        _recv: &mut DeviceBuffer,
        _recv_counts: &[usize],
        _group: &dyn crate::comm::DeviceCollectives,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Raw backend pointer of the underlying stream, if any.
    fn raw_stream_ptr(&mut self) -> *mut std::ffi::c_void {
        std::ptr::null_mut()
    }

    /// Wait for another stream's enqueued operations to complete before proceeding on this stream.
    fn wait_stream(&mut self, _other: &mut dyn Stream) -> Result<(), BackendError> {
        Ok(())
    }

    /// Dynamically update activation dtype (e.g. on overflow fallback).
    fn set_act_dtype(&mut self, _dtype: act_dtype::ActDtype) -> bool {
        false
    }

    /// A forward pass of the decoder begins / ends on this stream. Between the two the host arrays of its attention calls (block tables, lengths)
    /// stay unchanged, so a backend may stage and check them once instead of once per layer. Backends without such caches ignore it.
    fn begin_step(&mut self) {}
    fn end_step(&mut self) {}

    /// Greedy sampling on the device: the index of the largest value of each of `rows` rows of `vocab` f32 logits (first index on a
    /// tie). Backends without it return `UnsupportedOperation` and the caller downloads the logits instead.
    fn argmax_rows(&mut self, _logits: &DeviceBuffer, _rows: usize, _vocab: usize) -> Result<Vec<i32>, BackendError> {
        Err(BackendError::UnsupportedOperation("argmax_rows".into()))
    }

    /// Greedy choice with its plain-softmax probability: for each of `rows` rows of `vocab` f32 logits, the index of the
    /// largest value (first index on a tie, NaN never wins) and that value softmaxed over the row, 0 when the row holds
    /// a NaN. The f32 sum is reduced in the order of the backend, so the probability can differ in the last bits
    /// between backends. Backends without it return `UnsupportedOperation` and the caller downloads the logits instead.
    fn argmax_prob_rows(&mut self, _logits: &DeviceBuffer, _rows: usize, _vocab: usize) -> Result<Vec<(i32, f32)>, BackendError> {
        Err(BackendError::UnsupportedOperation("argmax_prob_rows".into()))
    }

    /// The whole sampler on the device for `batch.rows.len()` rows of `vocab` f32 logits (see `SampleRowParams`). The logits buffer is
    /// left unchanged. Backends without it return `UnsupportedOperation` (`BackendCapabilities::sample_on_device` says which).
    fn sample_rows(&mut self, _logits: &DeviceBuffer, _vocab: usize, _batch: &SampleBatch) -> Result<SampleOutput, BackendError> {
        Err(BackendError::UnsupportedOperation("sample_rows".into()))
    }

    /// Decode steps launched ahead of time: the argmax / sampler variants below enqueue their kernels and the copy of the ids into pinned memory slot
    /// `slot` (0 or 1) and return at once; `async_collect` waits for them and returns the results. With `allow_grow` false they return `Ok(false)`
    /// without doing anything when a device buffer would have to grow (that waits for the stream and frees the old one, which the ids read by
    /// `embed_gather_sampled` live in). `embed_gather_sampled` writes the embedding rows of the ids of the last launch into `x` (F32 `rows x hidden`, token 0
    /// beyond `real_rows`), enqueued behind it, from a table of `kind` 0 (F32), 1 (F16) or 30 (BF16) on the device.
    fn async_launches(&self) -> bool {
        false
    }
    fn argmax_rows_async(&mut self, _logits: &DeviceBuffer, _rows: usize, _vocab: usize, _slot: usize, _allow_grow: bool) -> Result<bool, BackendError> {
        Err(BackendError::UnsupportedOperation("argmax_rows_async".into()))
    }
    /// `append_last`: the ids the launch before this one produced are not in the penalty lists of `batch` yet; each row with penalties counts its id once
    /// more (the kernel adds it, exactly as if the list had held it).
    fn sample_rows_async(
        &mut self,
        _logits: &DeviceBuffer,
        _vocab: usize,
        _batch: &SampleBatch,
        _slot: usize,
        _allow_grow: bool,
        _append_last: bool,
    ) -> Result<bool, BackendError> {
        Err(BackendError::UnsupportedOperation("sample_rows_async".into()))
    }
    fn async_collect(&mut self, _slot: usize, _rows: usize, _top_stride: usize, _params: &[SampleRowParams]) -> Result<SampleOutput, BackendError> {
        Err(BackendError::UnsupportedOperation("async_collect".into()))
    }
    fn async_discard(&mut self, _slot: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("async_discard".into()))
    }
    #[allow(clippy::too_many_arguments)]
    fn embed_gather_sampled(
        &mut self,
        _table: &DeviceBuffer,
        _kind: u32,
        _x: &mut DeviceBuffer,
        _real_rows: usize,
        _rows: usize,
        _hidden: usize,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("embed_gather_sampled".into()))
    }
    /// Two or three projections of the same activations `x` (q, k and v; gate and up) in one launch. `Ok(true)`: all of them were computed into `outs`; `Ok(false)`:
    /// nothing was launched (the weights are not dense 16-bit, the batch is not one the tensor-core GEMV takes, ...) and the caller runs them one by one.
    fn linear_group(
        &mut self,
        _outs: &mut [&mut DeviceBuffer],
        _x: &DeviceBuffer,
        _weights: &[&DeviceWeight],
        _biases: &[Option<&DeviceBuffer>],
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// The embedding rows of the `rows` token ids in `ids` (int32, on the device) into `x`, from a table of `kind` 0 (F32), 1 (F16) or 30 (BF16) on the
    /// device, in the activation format (`scale` applied, an id outside the table reads row 0): the input of a prompt chunk without the host gathering
    /// and uploading `rows x hidden` values. Backends without it return `UnsupportedOperation`.
    #[allow(clippy::too_many_arguments)]
    fn embed_gather_ids(
        &mut self,
        _table: &DeviceBuffer,
        _kind: u32,
        _ids: &DeviceBuffer,
        _x: &mut DeviceBuffer,
        _rows: usize,
        _hidden: usize,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("embed_gather_ids".into()))
    }

    /// CUDA graphs of whole decode steps. `graph_begin` starts recording the operations issued on this stream into graph `id`:
    /// `sizes` are the byte sizes of the four per-step arrays (positions, cache slots, block tables, lengths) that the operations stage
    /// and that `graph_set` replaces before each `graph_launch`; `max_len` is the context length attention is sized for. Operations
    /// that synchronize or copy from pageable memory are not allowed while recording. `graph_end(.., abort)` finishes or drops the
    /// recording. `graph_launch` returns `false` when a buffer the graph points to was reallocated since (record it again).
    fn graph_supported(&self) -> bool {
        false
    }

    /// `residual += scale * (x * weight + bias)` in one pass for backends that can fold the add into the GEMM's output conversion
    /// (4-bit Marlin on CUDA). Returns `false` when it did nothing and the caller has to run the linear and the add separately.
    /// `out16` (FP16, `batch x rows` halves in a buffer sized for FP32) = `x * weight` without bias, left in half precision for a fused
    /// consumer. Returns `false` when the weight or the backend cannot do it.
    fn linear_f16_out(&mut self, _out16: &mut DeviceBuffer, _x: &DeviceBuffer, _weight: &DeviceWeight) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out = glu(gate, up)` (SwiGLU, or GeGLU when `geglu`) of the FP16 results `gate16` and `up16` of two `linear_f16_out` calls (same
    /// geometry as `out`). Returns `false` when unsupported.
    fn glu_f16(&mut self, _out: &mut DeviceBuffer, _gate16: &DeviceBuffer, _up16: &DeviceBuffer, _geglu: bool) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Bias, rotary embedding and KV-cache write of the FP16 q/k/v of `linear_f16_out`, in one pass: `q_out` gets the rotated queries
    /// (FP32, for attention), the rotated keys and the values go into layer `layer_idx` of the FP16 cache. Returns `false` when
    /// unsupported (the caller then converts and runs `rope` / `kv_cache_write`).
    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write_f16(
        &mut self,
        _q_out: &mut DeviceBuffer,
        _q16: &DeviceBuffer,
        _k16: &DeviceBuffer,
        _v16: &DeviceBuffer,
        _biases: [Option<&DeviceBuffer>; 3],
        _kv: &DeviceKvCache,
        _layer_idx: usize,
        _positions: &[usize],
        _slots: &[usize],
        _params: &RopeParams,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    fn quantized_linear_add(
        &mut self,
        _residual: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceWeight,
        _bias: Option<&DeviceBuffer>,
        _scale: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Fused residual add and RMSNorm (vLLM's `fused_add_rms_norm`): `x += scale * branch`, then `out = rms_norm(x) * weight`, in one
    /// pass over the rows of `x`. When `next` is the weight of the GEMM that reads `out` first, the activations are also left in the
    /// format that GEMM wants (FP16 for Marlin, NVFP4 or int8 blocks), so it skips its own conversion. The result is bit-identical to
    /// `residual_add` followed by `rms_norm` and the GEMM. Returns `false` (nothing done) when unsupported or switched off
    /// (`FLLM_FUSE_ADD_NORM=0`).
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm(
        &mut self,
        _x: &mut DeviceBuffer,
        _branch: &DeviceBuffer,
        _scale: f32,
        _weight: &DeviceBuffer,
        _eps: f32,
        _out: &mut DeviceBuffer,
        _next: Option<&DeviceWeight>,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `quantized_linear_add` and `add_rms_norm` in two kernels for weights whose GEMM leaves a half-precision result (4-bit Marlin): the
    /// GEMM's result, the residual update, the norm and the conversion for `next` are one kernel. `norm` must be as wide as the weight has
    /// rows. Returns `false` (nothing done) when unsupported or switched off.
    #[allow(clippy::too_many_arguments)]
    fn quantized_linear_add_norm(
        &mut self,
        _residual: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceWeight,
        _bias: Option<&DeviceBuffer>,
        _scale: f32,
        _norm: &DeviceBuffer,
        _eps: f32,
        _out: &mut DeviceBuffer,
        _next: Option<&DeviceWeight>,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Rotary embedding of `q` (in place) and the cache write of the rotated `k` and of `v`, in one kernel (vLLM runs `rotary_embedding` and
    /// `reshape_and_cache`, FlashInfer `apply_rope_pos_ids` and an append). FP32 inputs, f16 cache only; bit-identical to `rope`
    /// followed by `kv_cache_write`. Returns `false` (nothing done) when unsupported or switched off (`FLLM_FUSE_ROPE_KV=0`).
    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write(
        &mut self,
        _q: &mut DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _kv: &DeviceKvCache,
        _layer_idx: usize,
        _positions: &[usize],
        _slots: &[usize],
        _params: &RopeParams,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }
    fn graph_begin(&mut self, _id: usize, _sizes: [usize; 5], _max_len: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("graph_begin".into()))
    }
    fn buffer_device_addr(&self, _buf: &DeviceBuffer) -> Option<u64> {
        None
    }
    fn graph_capturing(&self) -> bool {
        false
    }
    fn graph_end(&mut self, _id: usize, _abort: bool) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("graph_end".into()))
    }
    fn graph_set(&mut self, _id: usize, _array: usize, _data: &[u8]) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("graph_set".into()))
    }
    fn graph_launch(&mut self, _id: usize) -> Result<bool, BackendError> {
        Err(BackendError::UnsupportedOperation("graph_launch".into()))
    }

    /// Wait for all operations previously enqueued on this stream to complete.
    fn synchronize(&mut self) -> Result<(), BackendError>;

    /// Asynchronously upload data from host slice to device buffer.
    fn upload(&mut self, dst: &mut DeviceBuffer, src: &[u8]) -> Result<(), BackendError>;

    /// Download data from device buffer to host slice, synchronizing.
    fn download(&mut self, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError>;

    /// Enqueue a download into host slot `slot` (0 or 1) and return at once: the copy runs
    /// behind everything already on the stream, and [`Stream::download_collect`] waits for
    /// its event and copies the bytes out. `dst` MUST be pinned host memory (the copy may
    /// still be in flight when this returns). Backends without an asynchronous download
    /// return `UnsupportedOperation`; callers that need a copy may fall back to `download`
    /// (still counted as one synchronising transfer). The default keeps the old contract:
    /// with no async path the copy simply happens now and `download_collect` finds nothing.
    fn download_async(&mut self, _slot: usize, _dst: &mut [u8], _src: &DeviceBuffer) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("download_async".into()))
    }

    /// Wait for the asynchronous download enqueued in `slot` and copy its bytes into `dst`.
    /// A slot with a finished (or never enqueued) download is a no-op success.
    fn download_collect(&mut self, _slot: usize, _dst: &mut [u8]) -> Result<(), BackendError> {
        Ok(())
    }

    /// Copy buffer on device.
    fn copy_buffer(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
    ) -> Result<(), BackendError>;

    /// Embedding lookup: out[i] = weight[token_ids[i]]
    fn embedding_lookup(
        &mut self,
        out: &mut DeviceBuffer,
        ids: &[i64],
        weight: &DeviceWeight,
    ) -> Result<(), BackendError>;

    /// RMSNorm: out = x * weight / sqrt(mean(x^2) + eps)
    fn rms_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
    ) -> Result<(), BackendError>;

    /// Grouped RMSNorm: the row is divided into `groups` independent chunks of size `H / groups`.
    /// Each group is normalized against its own mean-square and multiplied with its slice of `weight`.
    fn rms_norm_grouped(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        groups: usize,
    ) -> Result<(), BackendError> {
        if groups == 1 {
            return self.rms_norm(out, x, weight, eps);
        }
        let _ = (out, x, weight, eps, groups);
        Err(BackendError::UnsupportedOperation(
            "grouped RMSNorm is not supported by this backend".to_string(),
        ))
    }

    /// LayerNorm: out = (x - mean) / sqrt(var + eps) * weight + bias
    fn layer_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        eps: f32,
    ) -> Result<(), BackendError>;

    /// Rotary Position Embedding on Q and K buffers in-place.
    fn rope(
        &mut self,
        q: &mut DeviceBuffer,
        k: &mut DeviceBuffer,
        positions: &[usize],
        params: &RopeParams,
    ) -> Result<(), BackendError>;

    /// Quantized or float linear projection: `out[b][r] = dot(x[b], weight[r]) + bias[r]` for
    /// every batch row `b` (`x.size / (4 * cols)` rows). `bias` holds `rows` f32 values; pass
    /// `weight.bias.as_ref()` to apply the weight's own bias.
    fn quantized_linear(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
    ) -> Result<(), BackendError>;

    /// Optional fused scaled linear projection on FP16 tensor cores (dense 16-bit weights, and GGUF blocks that are unpacked first):
    /// `out = y_scale * (x * x_scale) * weight^T + bias`.
    /// Returns `Ok(true)` if executed, `Ok(false)` if declined (caller falls back to unfused scaling).
    #[allow(clippy::too_many_arguments)]
    fn linear_half_scaled(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceWeight,
        _bias: Option<&DeviceBuffer>,
        _x_scale: f32,
        _y_scale: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Whether [`Stream::host_linear`] handles weights of this format.
    fn supports_host_linear(&self, _quant_type: QuantType) -> bool {
        false
    }

    /// Like [`Stream::quantized_linear`] for a weight that stays in host memory: `raw` holds the GGUF bytes of a
    /// `rows` x `cols` matrix of `quant_type`. The backend streams it to the device for this one product, which
    /// makes large batches (prompt processing) of models that do not fit in device memory fast.
    #[allow(clippy::too_many_arguments)]
    fn host_linear(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _raw: &[u8],
        quant_type: QuantType,
        _rows: usize,
        _cols: usize,
        _bias: Option<&[f32]>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedQuant(quant_type))
    }

    /// Softmax routing of mixture-of-experts layers: for every row of `logits` (`rows` x `experts`) the `k` best experts
    /// (ties to the lower index) as `ids` (i32) with their softmax scores as `weights`, renormalised over the selected
    /// ones when `normalize` is set and multiplied by `scale`.
    #[allow(clippy::too_many_arguments)]
    fn moe_topk(
        &mut self,
        _logits: &DeviceBuffer,
        _ids: &mut DeviceBuffer,
        _weights: &mut DeviceBuffer,
        _rows: usize,
        _experts: usize,
        _k: usize,
        _normalize: bool,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_topk".into()))
    }

    /// `out[slot] = W[ids[slot]] x[slot / x_div]` for `slots` slots: `table` holds the device addresses of the experts'
    /// weights (`upload_pointer_table`), `quant_type` is the format of all of them.
    #[allow(clippy::too_many_arguments)]
    fn moe_linear(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _table: &DeviceBuffer,
        _bias_table: Option<&DeviceBuffer>,
        _ids: &DeviceBuffer,
        quant_type: QuantType,
        _rows: usize,
        _cols: usize,
        _slots: usize,
        _x_div: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedQuant(quant_type))
    }

    /// `moe_linear` with optional per-expert weight scales `[experts]`.
    #[allow(clippy::too_many_arguments)]
    fn moe_linear_scaled(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        table: &DeviceBuffer,
        bias_table: Option<&DeviceBuffer>,
        w_scales: Option<&DeviceBuffer>,
        ids: &DeviceBuffer,
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        slots: usize,
        x_div: usize,
    ) -> Result<(), BackendError> {
        if w_scales.is_some() {
            return Err(BackendError::UnsupportedOperation("moe_linear_scaled".into()));
        }
        self.moe_linear(out, x, table, bias_table, ids, quant_type, rows, cols, slots, x_div)
    }

    /// Fused `out[s] = glu(W_gate[e(s)] * x[s / x_div], W_up[e(s)] * x[s / x_div])` for small-batch decode (`Ok(false)` when unsupported).
    #[allow(clippy::too_many_arguments)]
    fn moe_linear_glu(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _table_gate: &DeviceBuffer,
        _table_up: &DeviceBuffer,
        _bias_gate: Option<&DeviceBuffer>,
        _bias_up: Option<&DeviceBuffer>,
        _ids: &DeviceBuffer,
        _quant_type: QuantType,
        _rows: usize,
        _cols: usize,
        _slots: usize,
        _x_div: usize,
        _glu: MoeGlu,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `moe_linear_glu` with optional per-expert weight scales `[experts]` shared by gate and up.
    #[allow(clippy::too_many_arguments)]
    fn moe_linear_glu_scaled(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        table_gate: &DeviceBuffer,
        table_up: &DeviceBuffer,
        bias_gate: Option<&DeviceBuffer>,
        bias_up: Option<&DeviceBuffer>,
        w_scales: Option<&DeviceBuffer>,
        ids: &DeviceBuffer,
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        slots: usize,
        x_div: usize,
        glu: MoeGlu,
    ) -> Result<bool, BackendError> {
        if w_scales.is_some() {
            return Ok(false);
        }
        self.moe_linear_glu(out, x, table_gate, table_up, bias_gate, bias_up, ids, quant_type, rows, cols, slots, x_div, glu)
    }

    /// `out[t] = sum_j weights[t * k + j] * y[t * k + j]` over rows of `hidden` floats.
    fn moe_combine(
        &mut self,
        _out: &mut DeviceBuffer,
        _y: &DeviceBuffer,
        _weights: &DeviceBuffer,
        _tokens: usize,
        _k: usize,
        _hidden: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_combine".into()))
    }

    /// Routing of a mixture-of-experts layer with every gating variant (`MoeRoute`): softmax or sigmoid scores, optional selection
    /// `bias` (one f32 per expert), group-limited selection, renormalisation and scale. Writes `ids` (i32) and `weights` (f32), `k` per row.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_ex(
        &mut self,
        _logits: &DeviceBuffer,
        _bias: Option<&DeviceBuffer>,
        _ids: &mut DeviceBuffer,
        _weights: &mut DeviceBuffer,
        _rows: usize,
        _experts: usize,
        _k: usize,
        _route: &MoeRoute,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_route_ex".into()))
    }

    /// Sort the `pairs` token-expert pairs of `ids` by expert (local experts `expert_offset..expert_offset + num_local`), every expert
    /// padded to a multiple of `block` (see `MoeSort`; the buffers have the sizes of `moe_sort_bytes`). Nothing is read back.
    #[allow(clippy::too_many_arguments)]
    fn moe_align(
        &mut self,
        _ids: &DeviceBuffer,
        _sort: &mut MoeSort,
        _expert_offset: usize,
        _num_local: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_align".into()))
    }

    /// Resident-mask sort with the host ids already known (decode took ids down for the split):
    /// builds the sort dropping the pairs of missing experts, so the grouped kernels run without
    /// another pass. The default writes the same buffers `moe_align` writes.
    fn moe_align_masked_host(&mut self, _ids_h: &[i32], _resident_mask: &[bool], _sort: &mut MoeSort) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_align_masked_host".into()))
    }

    /// One product of all experts in one launch (see `MoeGrouped`).
    fn moe_grouped_linear(&mut self, _call: MoeGrouped<'_>) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_grouped_linear".into()))
    }

    /// `out[t] = sum_j weights[t * k + j] * y[t * k + j] + gate[t] * shared[t]` over rows of `hidden` floats; `weights` and `gate` are
    /// optional (1), `shared` is the output of the shared expert.
    #[allow(clippy::too_many_arguments)]
    fn moe_combine_ex(
        &mut self,
        _out: &mut DeviceBuffer,
        _y: &DeviceBuffer,
        _weights: Option<&DeviceBuffer>,
        _shared: Option<&DeviceBuffer>,
        _gate: Option<&DeviceBuffer>,
        _tokens: usize,
        _k: usize,
        _hidden: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_combine_ex".into()))
    }

    /// `gate[t] = sigmoid(g . x[t])` for the gated shared expert.
    fn moe_gate_scale(
        &mut self,
        _gate: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _g: &DeviceBuffer,
        _tokens: usize,
        _hidden: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_gate_scale".into()))
    }

    /// Zero experts of a router (LongCat-Flash): an expert id of at least `routed` returns its input. For every row `zero_scale[r]` receives the sum of the
    /// weights `weights[r * k + j]` of the pairs whose `ids[r * k + j] >= routed` (the caller adds `zero_scale[r] * x[r]` to the row, e.g. as the
    /// "shared" term of [`Stream::moe_combine_ex`]). With `rewrite` those pairs are then redirected to expert 0 with weight 0, so that a kernel that indexes
    /// the expert tables by id (`moe_linear`) stays inside them; without it the ids stay for `moe_align`, which skips ids outside the local experts.
    #[allow(clippy::too_many_arguments)]
    fn moe_zero_fold(
        &mut self,
        _zero_scale: &mut DeviceBuffer,
        _ids: &mut DeviceBuffer,
        _weights: &mut DeviceBuffer,
        _rows: usize,
        _k: usize,
        _routed: usize,
        _rewrite: bool,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moe_zero_fold".into()))
    }

    /// The per-pair decode kernels (`moe_linear`, one expert per slot) are the device path of a mixture-of-experts layer for batches of any size, because the
    /// backend has no grouped products (Vulkan); the default is the decode path for the first few rows only.
    fn moe_decode_any_rows(&self) -> bool {
        false
    }

    /// Does this stream implement [`Stream::moe_zero_fold`]?
    fn supports_moe_zero(&self) -> bool {
        false
    }

    /// `dst[i] = src[idx[i]] * weights[i]` for `idx.len()` rows of `row_len` floats (weights optional).
    fn gather_rows(
        &mut self,
        _dst: &mut DeviceBuffer,
        _src: &DeviceBuffer,
        _idx: &[i32],
        _weights: Option<&[f32]>,
        _row_len: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("gather_rows".into()))
    }

    /// `dst[idx[i]] += src[i] * weights[i]` (weights optional); the indices of one call are distinct.
    fn scatter_add_rows(
        &mut self,
        _dst: &mut DeviceBuffer,
        _src: &DeviceBuffer,
        _idx: &[i32],
        _weights: Option<&[f32]>,
        _row_len: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("scatter_add_rows".into()))
    }

    /// Fill the buffer with zeros.
    fn zero_buffer(&mut self, _buf: &mut DeviceBuffer) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("zero_buffer".into()))
    }

    /// gpt-oss SwiGLU: `out = min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + 1)`.
    fn swiglu_oai(
        &mut self,
        _out: &mut DeviceBuffer,
        _gate: &DeviceBuffer,
        _up: &DeviceBuffer,
        _alpha: f32,
        _limit: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("swiglu_oai".into()))
    }

    /// SwiGLU: out = (gate * sigmoid(gate)) * up
    fn swiglu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
    ) -> Result<(), BackendError>;

    /// GeGLU: out = (gate * gelu(gate)) * up
    fn geglu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
    ) -> Result<(), BackendError>;

    /// Gated attention: splits the `rows x heads x 2*dk` query projection into queries and gates (`per_head`: [q_h, gate_h] side by
    /// side for every head, otherwise all queries, then all gates).
    #[allow(clippy::too_many_arguments)]
    fn split_q_gate(
        &mut self,
        _q: &mut DeviceBuffer,
        _gate: &mut DeviceBuffer,
        _projected: &DeviceBuffer,
        _rows: usize,
        _heads: usize,
        _dk: usize,
        _per_head: bool,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("split_q_gate".into()))
    }

    /// In-place x = x * sigmoid(gate) (gated attention output).
    fn sigmoid_gate_mul(&mut self, _x: &mut DeviceBuffer, _gate: &DeviceBuffer) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("sigmoid_gate_mul".into()))
    }

    /// Does this stream implement `split_q_gate` and `sigmoid_gate_mul`?
    fn supports_attention_gate(&self) -> bool {
        false
    }

    /// Does this stream implement [`Stream::activation`], [`Stream::activation_glu`] and [`Stream::clamp`]?
    fn supports_arch_ops(&self) -> bool {
        false
    }

    /// `out = act(x)` element-wise. `mode`: 0 SiLU, 1 GELU (tanh), 2 GELU (erf), 3 ReLU, 4 ReLU squared.
    fn activation(&mut self, _out: &mut DeviceBuffer, _x: &DeviceBuffer, _mode: i32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("activation".into()))
    }

    /// `out = act(gate) * up` element-wise (`mode` as in [`Stream::activation`]).
    fn activation_glu(
        &mut self,
        _out: &mut DeviceBuffer,
        _gate: &DeviceBuffer,
        _up: &DeviceBuffer,
        _mode: i32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("activation_glu".into()))
    }

    /// In-place `x = x * softplus(beta * gate) / beta` (K2 Horizon attention output gate).
    fn softplus_gate_mul(&mut self, _x: &mut DeviceBuffer, _gate: &DeviceBuffer, _beta: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("softplus_gate_mul".into()))
    }

    /// In-place per-head attention output gate: `x[i] *= act(gate[i / dv])` for every output value `i`, `dv` values per head and
    /// one gate value per head and row (Laguna, Step-3.5). `softplus_beta`: `None` is the sigmoid, `Some(beta)` is
    /// `softplus(beta * g) / beta`.
    fn head_gate_mul(
        &mut self,
        _x: &mut DeviceBuffer,
        _gate: &DeviceBuffer,
        _dv: usize,
        _softplus_beta: Option<f32>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("head_gate_mul".into()))
    }

    /// In-place `x = x * factor` (the value scale of MiMo-V2-Flash).
    fn scale_inplace(&mut self, _x: &mut DeviceBuffer, _factor: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("scale_inplace".into()))
    }

    /// In-place final-logit transform in the order of the host path: `x = x * scale`, then `cap * tanh(x / cap)` with a cap (Gemma's
    /// `final_logit_softcapping`). With it the device sampler and the greedy argmax read the capped logits without a download.
    fn logit_cap_inplace(&mut self, _x: &mut DeviceBuffer, _scale: f32, _cap: Option<f32>) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("logit_cap_inplace".into()))
    }

    /// xIELU (Apertus) of a plain feed-forward: `out = alpha_p * x * x + beta * x` for `x > 0`, else `alpha_n * (expm1(min(x, eps)) - x) + beta * x`;
    /// `params = [alpha_p, alpha_n, beta, eps]` (the values of the layer, already through their softplus).
    fn xielu(&mut self, _out: &mut DeviceBuffer, _x: &DeviceBuffer, _params: [f32; 4]) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("xielu".into()))
    }

    /// Does this stream implement [`Stream::xielu`]?
    fn supports_xielu(&self) -> bool {
        false
    }

    /// Does this stream implement [`Stream::logit_cap_inplace`]?
    fn supports_logit_cap(&self) -> bool {
        false
    }

    /// In-place per-row scaling of a logit matrix (`rows x cols` floats, row-major):
    /// `x[r * cols + c] *= scales[c]` (Baichuan2's NormHead factors 1/|w_i|). With it the
    /// device sampler and the greedy argmax read the scaled logits without a download.
    fn logit_row_scale_inplace(
        &mut self,
        _x: &mut DeviceBuffer,
        _scales: &DeviceBuffer,
        _rows: usize,
        _cols: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("logit_row_scale_inplace".into()))
    }

    /// Does this stream implement [`Stream::logit_row_scale_inplace`]?
    fn supports_logit_row_scale(&self) -> bool {
        false
    }

    /// Does this stream implement [`Stream::head_gate_mul`] and [`Stream::scale_inplace`]?
    fn supports_head_gate(&self) -> bool {
        false
    }

    /// May attention layers with a value scale (MiMo-V2) run on the device? Normally the same as [`Stream::supports_head_gate`]; a
    /// backend whose attention path is known to differ from the host reference for such models says no.
    fn supports_value_scale(&self) -> bool {
        self.supports_head_gate()
    }

    /// `out[g][(d + shift) % dim] = x[g][d]` for every group `g` of `dim` floats: the last `shift` values of each group move to the front (the
    /// tail rotation of the Hy4 indexer heads before the rotary embedding).
    fn rotate_heads(&mut self, _out: &mut DeviceBuffer, _x: &DeviceBuffer, _dim: usize, _shift: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rotate_heads".into()))
    }

    /// Does this stream implement [`Stream::rotate_heads`]?
    fn supports_rotate_heads(&self) -> bool {
        false
    }

    /// `out = act(gate, up)` element-wise for a clamped gated activation ([`ClampedGlu`]).
    fn glu_clamped(&mut self, _out: &mut DeviceBuffer, _gate: &DeviceBuffer, _up: &DeviceBuffer, _kind: ClampedGlu) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("glu_clamped".into()))
    }

    /// Does this stream implement [`Stream::glu_clamped`]?
    fn supports_glu_clamped(&self) -> bool {
        false
    }

    /// Can this stream run hyper-connections of `hc` residual streams ([`Stream::hc_mix`], [`Stream::hc_combine`])?
    fn supports_hc(&self, _hc: usize) -> bool {
        false
    }

    /// Hyper-connection weights of a block and the collapsed block input. `streams` is `rows x hc x hidden`; `mixes` (`rows x mode.mix_width(hc)`)
    /// is the linear output of the RMS-normalised streams, `base` and `scale` the learned offsets and scales (`None` for [`HcMode::Mean`]).
    /// Writes `post` (`rows x hc`), `comb` (`rows x hc x hc`, Sinkhorn only; untouched otherwise) and `collapsed = sum_n pre[n] * streams[n]`
    /// (`rows x hidden`).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &mut self,
        _collapsed: &mut DeviceBuffer,
        _post: &mut DeviceBuffer,
        _comb: &mut DeviceBuffer,
        _streams: &DeviceBuffer,
        _mixes: Option<&DeviceBuffer>,
        _base: Option<&DeviceBuffer>,
        _scale: Option<&DeviceBuffer>,
        _rows: usize,
        _hc: usize,
        _hidden: usize,
        _mode: HcMode,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("hc_mix".into()))
    }

    /// Hyper-connection update in place: `streams[k] = post[k] * block + sum_j comb[j][k] * old[j]` per row (`comb` is `None`: `+ old[k]`).
    #[allow(clippy::too_many_arguments)]
    fn hc_combine(
        &mut self,
        _streams: &mut DeviceBuffer,
        _post: &DeviceBuffer,
        _comb: Option<&DeviceBuffer>,
        _block: &DeviceBuffer,
        _rows: usize,
        _hc: usize,
        _hidden: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("hc_combine".into()))
    }

    /// Can this stream run the lightning indexer and the sparse attention of DeepSeek-V3.2 / GLM-5 ([`Stream::dsa_select`],
    /// [`Stream::dsa_attention`]) for these shapes and this KV cache format (`kv_kind`, see [`DeviceKvCache`])?
    fn supports_dsa(&self, _params: &DsaParams, _key_dim: usize, _kv_kind: i32) -> bool {
        false
    }

    /// Lightning indexer. Writes the indexer keys `k` (`rows x dim`) of the new tokens into `store` (one `store_width`-wide f32 row per cache slot,
    /// `slots[r]` for row `r`), scores the `lengths[r]` visible tokens of every row (`sum_h relu(q_h . key * scale) * w_h * head_scale`;
    /// `q` is `rows x heads x dim`, `w` is `rows x heads`) and writes the best `topk` positions of the row, ascending, to `sel`
    /// (`rows x sel_width` i32). Ties go to the lower position. A row with at most `topk` tokens lists all of them; unused entries are -1. With the k-pool
    /// indexer (`params.kpool > 1`) `gate` (`rows x dim` gate scores of the pooling) and `ape` (`kpool x dim` position bias) are given and the best pools are
    /// selected (after the key store held `[key, gate]` per slot).
    #[allow(clippy::too_many_arguments)]
    fn dsa_select(
        &mut self,
        _sel: &mut DeviceBuffer,
        _store: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _gate: Option<&DeviceBuffer>,
        _ape: Option<&DeviceBuffer>,
        _w: &DeviceBuffer,
        _slots: &[usize],
        _block_tables: &[i64],
        _lengths: &[i64],
        _params: &DsaParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("dsa_select".into()))
    }

    /// Attention of every (row, head) over the positions listed in `sel` (`rows x topk` i32 as written by [`Stream::dsa_select`]); `params`
    /// describe the attention like [`Stream::attention_paged`] (no window, sinks, ALiBi or soft cap).
    #[allow(clippy::too_many_arguments)]
    fn dsa_attention(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _kv: &DeviceKvCache,
        _block_tables: &[i64],
        _layer_idx: usize,
        _sel: &DeviceBuffer,
        _topk: usize,
        _params: &AttentionParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("dsa_attention".into()))
    }

    /// Can this stream run the block-sparse attention of MiniMax-M3 ([`Stream::block_select`], [`Stream::block_attention`]) for these shapes and this KV cache
    /// format (`kv_kind`, see [`DeviceKvCache`])?
    fn supports_block_sparse(&self, _params: &BlockSparseParams, _heads: usize, _kv_heads: usize, _head_dim: usize, _kv_kind: i32) -> bool {
        false
    }

    /// Block indexer of MiniMax-M3. Writes the indexer keys `k` (`rows x dim`) of the new tokens into `store` (one `dim`-wide f32 row per cache slot, `slots[r]`
    /// for row `r`), scores the `lengths[r]` visible tokens of every row for every indexer head (`q` is `rows x heads x dim`, the score of a key is the plain dot
    /// product), pools the scores per block (maximum) and writes the selected blocks of every (row, head), ascending, to `sel` (`rows x heads x topk` i32, -1 after
    /// the last): the newest `local` blocks first, then the best by score, `topk` in all; a row with at most `topk` blocks lists all of them.
    #[allow(clippy::too_many_arguments)]
    fn block_select(
        &mut self,
        _sel: &mut DeviceBuffer,
        _store: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _slots: &[usize],
        _block_tables: &[i64],
        _lengths: &[i64],
        _params: &BlockSparseParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("block_select".into()))
    }

    /// Attention of every (row, head) over the keys of the blocks listed in `sel` (as written by [`Stream::block_select`]; keys beyond `lengths[r]` are
    /// skipped); `attn` describes the attention like [`Stream::attention_paged`] (no window, sinks, ALiBi or soft cap).
    #[allow(clippy::too_many_arguments)]
    fn block_attention(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _kv: &DeviceKvCache,
        _block_tables: &[i64],
        _lengths: &[i64],
        _layer_idx: usize,
        _sel: &DeviceBuffer,
        _params: &BlockSparseParams,
        _attn: &AttentionParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("block_attention".into()))
    }

    /// Can this stream run [`Stream::conv_resid`] for `channels` channels and `taps` taps?
    fn supports_conv_resid(&self, _channels: usize, _taps: usize) -> bool {
        false
    }

    /// Inkling convolution on the rows of consecutive runs: `out = x + c(x)` where `c` is the depthwise causal convolution `c(x)[t][ch] = sum_{j < taps} w[ch][j] *
    /// x[t - (taps - 1) + j][ch]` over the sequence (inputs before the run come from the state, zeros at its start). The state of a run is the last `taps - 1`
    /// inputs of every channel at `state_offset` bytes in the run's state buffer (rewritten by the call; ignored when the run is `reset`). `x` and `out` are
    /// `rows x channels`; `weights` is `channels x taps`.
    #[allow(clippy::too_many_arguments)]
    fn conv_resid(
        &mut self,
        _channels: usize,
        _taps: usize,
        _weights: &DeviceBuffer,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _x: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("conv_resid".into()))
    }

    /// Can this stream run [`Stream::rel_attention`] for these shapes and this KV cache format (`kv_kind`)?
    fn supports_rel_attention(&self, _params: &RelAttnParams, _kv_kind: i32) -> bool {
        false
    }

    /// Inkling attention for every (row, head) over the f16 KV cache of layer `layer_idx`: `q` is `rows x heads x head_dim`, `rel` is `rows x heads x d_rel`,
    /// `profile` is `d_rel x extent`; the row's position is `lengths[r] - 1`.
    #[allow(clippy::too_many_arguments)]
    fn rel_attention(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _rel: &DeviceBuffer,
        _profile: &DeviceBuffer,
        _kv: &DeviceKvCache,
        _block_tables: &[i64],
        _lengths: &[i64],
        _layer_idx: usize,
        _params: &RelAttnParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rel_attention".into()))
    }

    /// Inkling 2 primitives: dynamic convolution with output scale, relative-position attention with per-head sink logits,
    /// L2 norm clipping, softmax depth mixing over normalised block sums, pairwise RMS norm and loop control blending.
    fn supports_inkling2(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_resid2(
        &mut self,
        _channels: usize,
        _taps: usize,
        _weights: &DeviceBuffer,
        _dyn_weights: Option<&DeviceBuffer>,
        _dyn_heads: usize,
        _out_scale: f32,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _x: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("conv_resid2".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_resid2_ckpt(
        &mut self,
        channels: usize,
        taps: usize,
        weights: &DeviceBuffer,
        dyn_weights: Option<&DeviceBuffer>,
        dyn_heads: usize,
        out_scale: f32,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        ckpt_ptrs: &[u64],
        ckpt_stride: usize,
    ) -> Result<(), BackendError> {
        if ckpt_stride == 0 || ckpt_ptrs.is_empty() {
            return self.conv_resid2(channels, taps, weights, dyn_weights, dyn_heads, out_scale, runs, state_offset, x, out);
        }
        Err(BackendError::UnsupportedOperation("conv_resid2_ckpt".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn rel_attention2(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _rel: &DeviceBuffer,
        _profile: &DeviceBuffer,
        _sinks: Option<&DeviceBuffer>,
        _kv: &DeviceKvCache,
        _block_tables: &[i64],
        _lengths: &[i64],
        _layer_idx: usize,
        _params: &RelAttnParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rel_attention2".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn ink2_clip(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _scale: Option<&DeviceBuffer>,
        _n_vecs: usize,
        _dim: usize,
        _scale_len: usize,
        _threshold: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("ink2_clip".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn ink2_mix(
        &mut self,
        _out: &mut DeviceBuffer,
        _states: &[&DeviceBuffer],
        _query: &DeviceBuffer,
        _rows: usize,
        _n_queries: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("ink2_mix".into()))
    }

    fn ink2_pair_norm(
        &mut self,
        _out: &mut DeviceBuffer,
        _a: &DeviceBuffer,
        _b: &DeviceBuffer,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("ink2_pair_norm".into()))
    }

    fn ink2_blend(
        &mut self,
        _out: &mut DeviceBuffer,
        _cur: &DeviceBuffer,
        _msg: &DeviceBuffer,
        _forget: &DeviceBuffer,
        _gain: &DeviceBuffer,
        _count: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("ink2_blend".into()))
    }

    fn supports_ink2_loop_ctrl(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn ink2_loop_ctrl(
        &mut self,
        _out: &mut DeviceBuffer,
        _cur: &DeviceBuffer,
        _msg: &DeviceBuffer,
        _w_down: &DeviceWeight,
        _w_gain: &DeviceWeight,
        _w_forget: &DeviceWeight,
        _work: &mut DeviceBuffer,
        _rows: usize,
        _hidden: usize,
        _rank: usize,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("ink2_loop_ctrl".into()))
    }

    fn supports_dspark_device(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn dspark_prep(
        &mut self,
        _state: &DeviceBuffer,
        _w1: &DeviceWeight,
        _tok_dev: &DeviceBuffer,
        _tok_offset_bytes: usize,
        _tail_row: &DeviceBuffer,
        _f_rnn: &DeviceBuffer,
        _jp_in: &mut DeviceBuffer,
        _rank: usize,
        _hidden: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("dspark_prep".into()))
    }

    fn dspark_gru_step(
        &mut self,
        _jp_out: &DeviceBuffer,
        _state: &mut DeviceBuffer,
        _markov: &mut DeviceBuffer,
        _rank: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("dspark_gru_step".into()))
    }

    fn dspark_pick_token(
        &mut self,
        _w2_logits: &DeviceBuffer,
        _base_logits: Option<&DeviceBuffer>,
        _vocab: usize,
        _out_tok_dev: &mut DeviceBuffer,
        _out_offset_bytes: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("dspark_pick_token".into()))
    }

    /// The scoring and the top-k selection of [`Stream::dsa_select`] over keys that are already in `store` (`params.block_size` keys of `dim` floats per
    /// block of the table; the keys of the indexer of DeepSeek-V4 are written by [`Stream::v4_compress`]). `block_tables` and `lengths` are as there.
    #[allow(clippy::too_many_arguments)]
    fn dsa_score_select(
        &mut self,
        _sel: &mut DeviceBuffer,
        _store: &DeviceBuffer,
        _q: &DeviceBuffer,
        _w: &DeviceBuffer,
        _block_tables: &[i64],
        _lengths: &[i64],
        _params: &DsaParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("dsa_score_select".into()))
    }

    /// Can this stream run the DeepSeek-V4 attention operations ([`Stream::v4_rope`], [`Stream::v4_compress`], [`Stream::v4_attention`],
    /// [`Stream::v4_ring_write`], and for a layer with an indexer [`Stream::dsa_score_select`]) for layers of this shape?
    fn supports_v4(&self, _shape: &V4Shape) -> bool {
        false
    }

    /// Rotary embedding of the trailing `rope` values of every `dim`-wide group of `x` (`rows x groups x dim`, in place): pairs `(2i, 2i + 1)`,
    /// `x0' = x0 c - x1 s`, `x1' = x1 c + x0 s` with `c`, `s` = `cs[row][i]` (`rows x rope / 2` pairs of cosine, sine; the sine is multiplied by `sign`,
    /// -1 undoes the rotation).
    #[allow(clippy::too_many_arguments)]
    fn v4_rope(&mut self, _x: &mut DeviceBuffer, _cs: &DeviceBuffer, _rows: usize, _groups: usize, _dim: usize, _rope: usize, _sign: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("v4_rope".into()))
    }

    /// Feeds the projections of the rows of every run into a compressor of the layer and pools every complete window of `ratio` tokens into an entry
    /// (softmax over the window of `gate + pos` weighting `kv`, with the first series of the previous window in front for a two-series compressor,
    /// RMS-normalised with `norm`, rotated at the position of the window's first token): `kv` and `gate` are `rows x coff * dim`, `pos` is
    /// `ratio x coff * dim`, `cs_entry[row]` holds the rotation (as for [`Stream::v4_rope`]) for the window a row completes. The state of the layer
    /// (offset `state_offset` bytes in every run's buffer, regions of [`V4Shape::layout`]) takes the buffered projections, the overlap and the entries.
    #[allow(clippy::too_many_arguments)]
    fn v4_compress(
        &mut self,
        _which: V4Pool,
        _shape: &V4Shape,
        _runs: &[V4Run<'_>],
        _state_offset: usize,
        _kv: &DeviceBuffer,
        _gate: &DeviceBuffer,
        _pos: &DeviceBuffer,
        _norm: &DeviceBuffer,
        _cs_entry: &DeviceBuffer,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("v4_compress".into()))
    }

    /// Attention of every (row, head) of the runs over the last `window` key vectors (`kv`, `rows x head_dim`, already rotated; earlier ones come from the
    /// ring of the state), the compressed entries the row sees (`sel` is `None`: all `(position + 1) / ratio` of them; else the entries listed in the
    /// row of `sel`, `rows x topk` i32 as written by [`Stream::dsa_score_select`], ascending, -1 padded, entries the row does not see ignored) and a
    /// per-head sink (`sinks`, `heads` floats). Key and value are the same vectors. The rotation of the trailing values is undone with `cs` (as
    /// [`Stream::v4_rope`] with sign -1) and the result is written group-major (`[o_groups][rows][heads / o_groups * head_dim]`). Run before
    /// [`Stream::v4_ring_write`] of the same rows.
    #[allow(clippy::too_many_arguments)]
    fn v4_attention(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _kv: &DeviceBuffer,
        _shape: &V4Shape,
        _runs: &[V4Run<'_>],
        _state_offset: usize,
        _sinks: &DeviceBuffer,
        _sel: Option<&DeviceBuffer>,
        _cs: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("v4_attention".into()))
    }

    /// Stores the last `window` key vectors of every run into the ring of the layer's state (slot `position % window`).
    fn v4_ring_write(&mut self, _shape: &V4Shape, _runs: &[V4Run<'_>], _state_offset: usize, _kv: &DeviceBuffer) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("v4_ring_write".into()))
    }

    /// Can this stream run the operations of Qwen3.8-Flash-Next ([`Stream::q4_act`], [`Stream::q4_gate_mix`], [`Stream::q4_ple_gate`],
    /// [`Stream::q4_ple_conv`], [`Stream::q4_pool_keys`]) for `hc` residual streams and an n-gram convolution of `kernel` taps `dilation` rows apart?
    fn supports_qwen4(&self, _hc: usize, _kernel: usize, _dilation: usize) -> bool {
        false
    }

    /// In place `x = factor * act(x * scale)`; `mode` 0 SiLU, 1 sigmoid (the gate projections of the residual streams).
    fn q4_act(&mut self, _x: &mut DeviceBuffer, _mode: i32, _scale: f32, _factor: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("q4_act".into()))
    }

    /// Block input of a gated residual-stream block: `out[r][d] = sum_n sigmoid(gates[r][n][d]) * normed[r][n][d] / hc` (`normed`, `gates`:
    /// `rows x hc x hidden`; `out`: `rows x hidden`).
    fn q4_gate_mix(&mut self, _out: &mut DeviceBuffer, _normed: &DeviceBuffer, _gates: &DeviceBuffer, _rows: usize, _hc: usize, _hidden: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("q4_gate_mix".into()))
    }

    /// Gate of the hashed n-gram embedding: `out[r][n][d] = sigmoid(g) * value[r][d]` with `s = dot(key[r][n], query[r][n]) / sqrt(hidden)` and
    /// `g = sign(s) * sqrt(max(|s|, 1e-6))` (0 for `s = 0`). `key`, `query`, `out`: `rows x hc x hidden`; `value`: `rows x hidden`.
    #[allow(clippy::too_many_arguments)]
    fn q4_ple_gate(&mut self, _out: &mut DeviceBuffer, _key: &DeviceBuffer, _query: &DeviceBuffer, _value: &DeviceBuffer, _rows: usize, _hc: usize, _hidden: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("q4_ple_gate".into()))
    }

    /// Dilated causal depthwise convolution of the n-gram embedding: for every channel `c` of `width` and token `t` of a run,
    /// `out[t][c] = gated[t][c] + silu(sum_j conv[c][j] * ext[t + j * dilation][c])`, where `ext` is the channel's history (`(kernel - 1) * dilation`
    /// values, oldest first, kept from `state_offset` bytes on in each run's state buffer and updated in place; ignored when the run resets)
    /// followed by the run's `normed` values.
    #[allow(clippy::too_many_arguments)]
    fn q4_ple_conv(
        &mut self,
        _out: &mut DeviceBuffer,
        _gated: &DeviceBuffer,
        _normed: &DeviceBuffer,
        _conv: &DeviceBuffer,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _width: usize,
        _kernel: usize,
        _dilation: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("q4_ple_conv".into()))
    }

    /// Token indexer of Qwen3.8-Flash-Next: the key a row hands to the store. `meta` holds `ratio + 1` ints per row: the rotary position of
    /// the first token of the block the row completes (-1: the row only keeps its raw key), then the `ratio` sources of that block's keys
    /// (`>= 0`: row of `k`; `< 0`: store slot `-1 - value`, `store_width` floats per slot). A completing row gets the mean of its block's keys, RMS-normalised with
    /// `norm` and rotated by `rope` (`rope.dim` is the key width); every other row gets its `k` row. `out`, `k`: `rows x dim`.
    #[allow(clippy::too_many_arguments)]
    fn q4_pool_keys(
        &mut self,
        _out: &mut DeviceBuffer,
        _k: &DeviceBuffer,
        _store: &DeviceBuffer,
        _store_width: usize,
        _norm: &DeviceBuffer,
        _rope: &RopeParams,
        _meta: &[i32],
        _ratio: usize,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("q4_pool_keys".into()))
    }

    /// In-place `x = clamp(x, -limit, limit)`.
    fn clamp(&mut self, _x: &mut DeviceBuffer, _limit: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("clamp".into()))
    }

    /// MLA data movement: `latent[r] = kv_a[r][..kv_lora]` for `rows` rows of `width` floats.
    fn mla_latent(
        &mut self,
        _latent: &mut DeviceBuffer,
        _kv_a: &DeviceBuffer,
        _rows: usize,
        _kv_lora: usize,
        _width: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mla_latent".into()))
    }

    /// MLA data movement: builds the per-head queries (`[rotary | content]`), keys (`[shared rotary | content]`) and values of the
    /// expanded cache from the query projection `q_full`, the key-value down projection `kv_a` and the up projection `kv`.
    #[allow(clippy::too_many_arguments)]
    fn mla_assemble(
        &mut self,
        _q: &mut DeviceBuffer,
        _k: &mut DeviceBuffer,
        _v: &mut DeviceBuffer,
        _q_full: &DeviceBuffer,
        _kv_a: &DeviceBuffer,
        _kv: &DeviceBuffer,
        _rows: usize,
        _shape: &MlaShape,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mla_assemble".into()))
    }

    /// Can this stream run multi-head latent attention with the latent cache (`FLLM_MLA=latent`) for these dimensions and cache format?
    fn supports_mla_latent(&self, _shape: &MlaShape, _key_format: crate::kv_format::KvFormat) -> bool {
        false
    }

    /// Latent-cache MLA, step 1 (CUDA only, `FLLM_MLA=latent`): the row the cache stores for each token, `k_row[r] = [latent[r] | rotary(kv_a[r][kv_lora..])]`
    /// (`latent` is the normalized latent, `kv_a` the output of the down projection, `rope` the rotary tables of the layer).
    fn mla_latent_kv(
        &mut self,
        _k_row: &mut DeviceBuffer,
        _kv_a: &DeviceBuffer,
        _latent: &DeviceBuffer,
        _positions: &[usize],
        _shape: &MlaShape,
        _rope: &RopeParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mla_latent_kv".into()))
    }

    /// Latent-cache MLA, step 2: the absorbed queries `q_lat[r][h] = [q_nope[r][h] W_UK[h] | rotary(q_pe[r][h])]` as FP16 (`kv_lora + rope` per head) from the
    /// query projection `q_full` ([content | rotary] per head) and the dense FP16 kv_b matrix `w_kvb`.
    fn mla_latent_query(
        &mut self,
        _q_lat: &mut DeviceBuffer,
        _q_full: &DeviceBuffer,
        _w_kvb: &DeviceBuffer,
        _positions: &[usize],
        _shape: &MlaShape,
        _rope: &RopeParams,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mla_latent_query".into()))
    }

    /// Latent-cache MLA, step 3: attention of every row over the latent cache of `layer_idx` (`params`: heads = query heads, one KV head, key width
    /// `kv_lora + rope`); `o_lat` receives FP16 `kv_lora` values per head. `reference` runs the CUDA-core reference kernel instead of the tensor cores.
    #[allow(clippy::too_many_arguments)]
    fn mla_latent_attention(
        &mut self,
        _o_lat: &mut DeviceBuffer,
        _q_lat: &DeviceBuffer,
        _kv: &DeviceKvCache,
        _block_tables: &[i64],
        _lengths: &[i64],
        _layer_idx: usize,
        _params: &AttentionParams,
        _shape: &MlaShape,
        _reference: bool,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mla_latent_attention".into()))
    }

    /// Latent-cache MLA, step 4: `out[r][h * value + v] = sum_c o_lat[r][h][c] W_UV[h][v][c]` (FP32), the input of the output projection.
    fn mla_latent_output(
        &mut self,
        _out: &mut DeviceBuffer,
        _o_lat: &DeviceBuffer,
        _w_kvb: &DeviceBuffer,
        _rows: usize,
        _shape: &MlaShape,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mla_latent_output".into()))
    }

    /// Does this stream implement the Mamba-1 steps ([`Stream::mamba1_conv`], [`Stream::mamba1_prep`], [`Stream::mamba1_scan`])?
    fn supports_mamba1(&self, _shape: &Mamba1Shape) -> bool {
        false
    }

    /// Mamba-1 step 1: causal convolution + SiLU of the first half of `proj` (`rows x 2 inner`: `[x | gate]`) into `mixed`
    /// (`rows x inner`); the history lives `state_offset + rec_bytes` bytes into each run's state buffer.
    #[allow(clippy::too_many_arguments)]
    fn mamba1_conv(
        &mut self,
        _shape: &Mamba1Shape,
        _conv: &DeviceBuffer,
        _conv_bias: Option<&DeviceBuffer>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _proj: &DeviceBuffer,
        _mixed: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mamba1_conv".into()))
    }

    /// Mamba-1 step 2: on the output `split` (`rows x (rank + 2 state)`) of x_proj, normalise the dt / B / C parts (RMS, `shape.bc_rms_eps`)
    /// and copy the dt part into `dt_in` (`rows x rank`), the input of dt_proj.
    /// `norms` are the learned weights of those three norms (Jamba: `rank`, `state` and `state` floats), `None` for a norm without a weight.
    fn mamba1_prep(
        &mut self,
        _shape: &Mamba1Shape,
        _split: &mut DeviceBuffer,
        _dt_in: &mut DeviceBuffer,
        _rows: usize,
        _norms: Option<[&DeviceBuffer; 3]>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mamba1_prep".into()))
    }

    /// Mamba-1 step 3: the selective scan; `dt` is the output of dt_proj (`rows x inner`), `out` receives the gated scan output
    /// (`rows x inner`). The recurrent state (`inner x state` floats) starts `state_offset` bytes into each run's state buffer.
    #[allow(clippy::too_many_arguments)]
    fn mamba1_scan(
        &mut self,
        _shape: &Mamba1Shape,
        _decay: &DeviceBuffer,
        _skip: &DeviceBuffer,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _split: &DeviceBuffer,
        _dt: &DeviceBuffer,
        _mixed: &DeviceBuffer,
        _proj: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mamba1_scan".into()))
    }

    /// Does this stream implement [`Stream::xlstm_cell`] for this shape?
    fn supports_xlstm(&self, _shape: &XlstmShape) -> bool {
        false
    }

    /// The mLSTM cell of one xLSTM layer for `runs`: `q`, `k` (`rows x heads x dqk`), `v`, `o` (`rows x heads x dv`), the gate pre-activations `i`, `f`
    /// (`rows x heads`, before the soft cap), the weight `norm` of the per-head layer norm (`heads x dv`). `out` (`rows x heads x dv`) receives
    /// `sigmoid(o) * layer_norm(cell output)` (the caller applies the output projection). The state of a layer (`heads` blocks of `dqk x dv` matrix,
    /// `dqk` normaliser, one stabiliser) starts `state_offset` bytes into each run's state buffer.
    #[allow(clippy::too_many_arguments)]
    fn xlstm_cell(
        &mut self,
        _shape: &XlstmShape,
        _norm: &DeviceBuffer,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _o: &DeviceBuffer,
        _i: &DeviceBuffer,
        _f: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("xlstm_cell".into()))
    }

    /// Does this stream implement [`Stream::zaya_cca`] for this shape?
    fn supports_zaya(&self, _shape: &ZayaShape) -> bool {
        false
    }

    /// ZAYA's compressed convolutional attention in front of the rotary embedding, for `runs`. `q_in` / `k_in` are the query and key projections
    /// (`rows x heads x head_dim`, `rows x kv_heads x head_dim`), `v_current` / `v_delayed` the two value projections (`rows x value_width / 2`); `weights` is the packed
    /// buffer of [`ZayaShape::weight_floats`] floats (depthwise taps and bias, grouped taps and bias, key scales). The convolved, residual-mixed and L2-normalised
    /// (`sqrt(head_dim)`, keys times their scale) queries and keys go to `q_out` / `k_out`, the values (`[current | delayed of the token before]`) to `v_out`.
    /// The state (history of every channel, then the delayed half) starts `state_offset` bytes into each run's state buffer; a run that `reset`s starts from zero.
    #[allow(clippy::too_many_arguments)]
    fn zaya_cca(
        &mut self,
        _shape: &ZayaShape,
        _weights: &DeviceBuffer,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _q_in: &DeviceBuffer,
        _k_in: &DeviceBuffer,
        _v_current: &DeviceBuffer,
        _v_delayed: &DeviceBuffer,
        _q_out: &mut DeviceBuffer,
        _k_out: &mut DeviceBuffer,
        _v_out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("zaya_cca".into()))
    }

    /// `x[r][c] = (x[r][c] + bias[c]) * scale[c]` for `rows x width` floats (ZAYA's residual scaling).
    fn channel_affine(&mut self, _x: &mut DeviceBuffer, _scale: &DeviceBuffer, _bias: &DeviceBuffer, _rows: usize, _width: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("channel_affine".into()))
    }

    /// Does this stream implement [`Stream::doge_attention`], [`Stream::doge_cdmoe`] and [`Stream::channel_scale`] for contexts of up to `max_context` tokens?
    fn supports_doge(&self, _max_context: usize) -> bool {
        false
    }

    /// `x[r][c] *= scale[c]` for `rows x width` floats: a learned scale per channel (Doge's residual vectors).
    fn channel_scale(&mut self, _x: &mut DeviceBuffer, _scale: &DeviceBuffer, _rows: usize, _width: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("channel_scale".into()))
    }

    /// Doge's dynamic mask attention over the paged cache (f16 or q8_0 keys and values, no sliding window). `dt` packs `A` (`num_heads` floats, one per query
    /// head) and the dt projection (`num_heads x num_kv_heads * value_dim`): the decay of a key for query head `h` is
    /// `exp(A[h] * softplus(w[h] . value row of all key heads))`, it is added to the score, and a query keeps only the `keep` keys with the largest decay
    /// (ties: the lower position).
    #[allow(clippy::too_many_arguments)]
    fn doge_attention(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _kv: &DeviceKvCache,
        _block_tables: &[i64],
        _lengths: &[i64],
        _layer_idx: usize,
        _params: &AttentionParams,
        _dt: &Arc<Vec<f32>>,
        _keep: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("doge_attention".into()))
    }

    /// Doge's routed experts (product-key lookup): `x` is `rows x hidden`, `router` `2 * keys x hidden`, `down` / `up` `keys * keys x hidden`; `out` receives
    /// `sum_j act(down[e_j] . x) * w_j * up[e_j]` over the `top_k` best expert pairs (weights: softmax of their scores, renormalised when `norm`). `act`: 0 SiLU, 1 GELU (tanh).
    #[allow(clippy::too_many_arguments)]
    fn doge_cdmoe(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _router: &DeviceBuffer,
        _down: &DeviceBuffer,
        _up: &DeviceBuffer,
        _rows: usize,
        _hidden: usize,
        _keys: usize,
        _top_k: usize,
        _norm: bool,
        _act: u32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("doge_cdmoe".into()))
    }

    /// NVFP4 W4A4 emulation: `out` holds `x` (`count` floats, a multiple of 16) as the FP4 tensor cores see it after the per-tensor factor `gs`:
    /// per block of 16 a UE4M3 scale `round(gs * amax / 6)` and E2M1 values (see the CUDA fast path), returned as `q * scale`.
    fn supports_nvfp4_act_quant(&self) -> bool {
        false
    }

    /// See [`Stream::supports_nvfp4_act_quant`].
    fn nvfp4_act_quant(&mut self, _out: &mut DeviceBuffer, _x: &DeviceBuffer, _count: usize, _gs: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("nvfp4_act_quant".into()))
    }

    /// Kimi K3 attention residuals: `out[r]` is the softmax-weighted sum of the `nb` block sums (`blocks`, `nb x rows x hidden`) and the running sum `prefix`
    /// (`rows x hidden`), every candidate scored with `dot(candidate * rsqrt(mean(candidate^2) + eps), score)`. At most 63 blocks.
    #[allow(clippy::too_many_arguments)]
    fn attn_res_mix(&mut self, _out: &mut DeviceBuffer, _prefix: &DeviceBuffer, _blocks: &DeviceBuffer, _score: &DeviceBuffer, _rows: usize, _hidden: usize, _nb: usize, _eps: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("attn_res_mix".into()))
    }

    /// JetMoE: the queries of the `top_k` experts of each row (`[r][j][g][c]`, `kv_heads x d` per expert) become the attention heads `g * top_k + j`
    /// (`[r][g][j][c]`); with `inverse` the attention output is split back per expert.
    #[allow(clippy::too_many_arguments)]
    fn moa_permute(&mut self, _out: &mut DeviceBuffer, _src: &DeviceBuffer, _rows: usize, _kv_heads: usize, _top_k: usize, _d: usize, _inverse: bool) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("moa_permute".into()))
    }

    /// Does this stream implement [`Stream::diff_expand_v`] and [`Stream::diff_attn_mix`] (DiffLlama's differential attention)?
    fn supports_diff_attn(&self) -> bool {
        false
    }

    /// DiffLlama: the value of key head `g` is `[v[g % m], v[m + g % m]]` (`m = kv_heads / 2` value heads of width `d`): `v` (`rows x kv_heads x d`) is
    /// expanded into `out` (`rows x kv_heads x 2d`), the layout the cache stores.
    fn diff_expand_v(&mut self, _out: &mut DeviceBuffer, _v: &DeviceBuffer, _rows: usize, _kv_heads: usize, _d: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("diff_expand_v".into()))
    }

    /// DiffLlama: head `p` minus `lambda` times head `p + heads / 2` of the attention output `attn` (`rows x heads x width`), an RMS norm over `width`
    /// (`eps`), times `scale`: `out` receives `rows x heads / 2 x width`.
    #[allow(clippy::too_many_arguments)]
    fn diff_attn_mix(&mut self, _out: &mut DeviceBuffer, _attn: &DeviceBuffer, _rows: usize, _heads: usize, _width: usize, _lambda: f32, _scale: f32, _eps: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("diff_attn_mix".into()))
    }

    /// Does this stream implement [`Stream::rglru_cell`] for this shape?
    fn supports_rglru(&self, _shape: &RgLruShape) -> bool {
        false
    }

    /// The recurrent core of a RecurrentGemma block for `runs`: `xin` (`rows x width`) is the output of the `linear_x` projection, `gate_y` the output of
    /// `linear_y`; `weights` is the packed buffer of [`RgLruShape::weight_floats`] floats (`conv`, `conv_bias`, `a`, `input_gate`, `input_gate_bias`,
    /// `recurrent_gate`, `recurrent_gate_bias`). `out` (`rows x width`) receives `gelu_tanh(gate_y) * h` (the caller applies `linear_out`). The state of a layer
    /// (convolution history `width x (kernel - 1)`, then the recurrence `width`) starts `state_offset` bytes into each run's state buffer; a run that
    /// `reset`s starts its first token from zero (and without the input scaling of the recurrence).
    #[allow(clippy::too_many_arguments)]
    fn rglru_cell(
        &mut self,
        _shape: &RgLruShape,
        _weights: &DeviceBuffer,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _xin: &DeviceBuffer,
        _gate_y: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rglru_cell".into()))
    }

    /// Does this stream implement [`Stream::shortconv_layer`] for this width and kernel size?
    fn supports_shortconv(&self, _hidden: usize, _kernel: usize) -> bool {
        false
    }

    /// LFM2 gated short convolution of one layer for `runs`. `projected` (`rows x 3 hidden`: `[b | c | x]`) is the input projection of
    /// the normed input; `out` (`rows x hidden`) receives `c * conv(b * x)` (the caller applies the output projection). The layer's
    /// history (`hidden x (kernel - 1)` floats) starts `state_offset` bytes into each run's state buffer and is updated in place.
    #[allow(clippy::too_many_arguments)]
    fn shortconv_layer(
        &mut self,
        _hidden: usize,
        _kernel: usize,
        _conv: &DeviceBuffer,
        _bias: Option<&DeviceBuffer>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _projected: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("shortconv_layer".into()))
    }

    /// Does this stream implement [`Stream::mamba2_layer`] for layers of this shape?
    fn supports_mamba2(&self, _shape: &MambaShape) -> bool {
        false
    }

    /// Mamba-2 mixer of one layer for `runs` (each: consecutive tokens of one sequence). `projected` (`rows x (inner + conv_dim + heads)`:
    /// gate, convolution input, time steps) is the input projection of the normed input; `out` (`rows x inner`) receives the gated,
    /// normalised scan output (the caller applies the output projection). `mixed` is scratch of `rows x conv_dim` floats. The layer's
    /// state starts `state_offset` bytes into each run's state buffer and is updated in place.
    #[allow(clippy::too_many_arguments)]
    fn mamba2_layer(
        &mut self,
        _shape: &MambaShape,
        _weights: &MambaWeights<'_>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _projected: &DeviceBuffer,
        _mixed: &mut DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("mamba2_layer".into()))
    }

    /// Does this stream implement [`Stream::delta_layer`] for layers of this shape?
    fn supports_delta(&self, _shape: &DeltaShape) -> bool {
        false
    }

    /// Gated DeltaNet mixer of one layer for `runs` (each: consecutive tokens of one sequence). `qkv` (`rows x conv_dim`), `z`
    /// (`rows x value_dim`), `beta` and `alpha` (`rows x v_heads`) are the projections of the normed input; `out`
    /// (`rows x value_dim`) receives the gated, normalised head outputs (the caller applies the output projection). `mixed` is
    /// scratch of `rows x conv_dim` floats. The layer's state starts `state_offset` bytes into each run's state buffer and is
    /// updated in place.
    #[allow(clippy::too_many_arguments)]
    fn delta_layer(
        &mut self,
        _shape: &DeltaShape,
        _weights: &DeltaWeights<'_>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _qkv: &DeviceBuffer,
        _z: &DeviceBuffer,
        _beta: &DeviceBuffer,
        _alpha: &DeviceBuffer,
        _mixed: &mut DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("delta_layer".into()))
    }

    /// Does this stream implement [`Stream::kda_layer`] for layers of this shape?
    fn supports_kda(&self, _shape: &KdaShape) -> bool {
        false
    }

    /// Kimi Delta Attention (KDA) mixer of one layer for `runs`.
    #[allow(clippy::too_many_arguments)]
    fn kda_layer(
        &mut self,
        _shape: &KdaShape,
        _weights: &KdaWeights<'_>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _qkv: &DeviceBuffer,
        _forget: &DeviceBuffer,
        _beta: &DeviceBuffer,
        _gate: &DeviceBuffer,
        _mixed: &mut DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("kda_layer".into()))
    }

    /// `dst[r * dst_stride + dst_col + c] = src[r * width + c]` for `rows` rows: packs separately projected blocks into the wider rows of a layer
    /// (the `[q | k | v]` rows of [`Stream::kda_layer`]). Implemented by every stream that reports [`Stream::supports_kda`].
    fn copy_columns(
        &mut self,
        _dst: &mut DeviceBuffer,
        _dst_stride: usize,
        _dst_col: usize,
        _src: &DeviceBuffer,
        _rows: usize,
        _width: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("copy_columns".into()))
    }

    /// Does this stream implement [`Stream::copy_columns`]?
    fn supports_copy_columns(&self) -> bool {
        false
    }

    /// `dst[r * width + c] = src[r * src_stride + src_col + c]` for `rows` rows: the inverse of [`Stream::copy_columns`], takes one column
    /// block out of wider rows (the slice of one layer from the Gemma per-layer inputs). Implemented by every stream that reports
    /// [`Stream::supports_take_columns`].
    fn take_columns(
        &mut self,
        _dst: &mut DeviceBuffer,
        _src: &DeviceBuffer,
        _src_stride: usize,
        _src_col: usize,
        _rows: usize,
        _width: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("take_columns".into()))
    }

    /// Does this stream implement [`Stream::take_columns`]?
    fn supports_take_columns(&self) -> bool {
        false
    }

    /// Does this stream implement the RWKV operations ([`Stream::rwkv_shift`], [`Stream::rwkv_lerp`], [`Stream::rwkv_act`],
    /// [`Stream::rwkv7_wkv`], [`Stream::rwkv6_wkv`]) for layers of this shape?
    fn supports_rwkv(&self, _shape: &RwkvShape) -> bool {
        false
    }

    /// RWKV token shift of one block over `runs`: `shift[r]` is the previous row of `x` in the same sequence, for the first row of a run the
    /// vector `hidden` floats long at `shift_offset` bytes into the run's state buffer (zeros when the run is `reset`); afterwards that vector
    /// holds the last row of the run.
    fn rwkv_shift(
        &mut self,
        _hidden: usize,
        _runs: &[DeltaRun<'_>],
        _shift_offset: usize,
        _x: &DeviceBuffer,
        _shift: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rwkv_shift".into()))
    }

    /// `out[r] = x[r] + (shift[r] - x[r]) * (mix + delta[r])` for every row (`hidden` floats): the interpolation of the RWKV blocks with a
    /// mixing vector and an optional per-row correction (RWKV-6).
    fn rwkv_lerp(
        &mut self,
        _hidden: usize,
        _x: &DeviceBuffer,
        _shift: &DeviceBuffer,
        _mix: &DeviceBuffer,
        _delta: Option<&DeviceBuffer>,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rwkv_lerp".into()))
    }

    /// In-place activation of the RWKV blocks. `mode`: 0 tanh, 1 sigmoid, 2 SiLU, 3 ReLU squared, 4 `x *= sigmoid(gate)` (needs `gate`), 5 `x *= 0.5` (the rescale of RWKV files that fold it into the weights).
    fn rwkv_act(&mut self, _x: &mut DeviceBuffer, _gate: Option<&DeviceBuffer>, _mode: i32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rwkv_act".into()))
    }

    /// RWKV-7 recurrence of one layer over `runs`: value residual, key normalisation, the delta-rule update of the WKV matrices (at
    /// `state_offset` bytes into each run's state buffer, updated in place), the group norm, the `r k r_k` bonus and the output gate.
    /// `v_first` receives the values of the run (`inputs.v_res` is `None`) or supplies them for the blend. `out` is `rows x hidden`.
    #[allow(clippy::too_many_arguments)]
    fn rwkv7_wkv(
        &mut self,
        _shape: &RwkvShape,
        _weights: &RwkvWeights<'_>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _inputs: &Rwkv7Inputs<'_>,
        _v_first: &mut DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rwkv7_wkv".into()))
    }

    /// RWKV-6 recurrence of one layer over `runs` (`w` is the pre-exponential decay, `gate` the SiLU of the gate projection); `out` is
    /// `rows x hidden`, the group-normed output times the gate.
    #[allow(clippy::too_many_arguments)]
    fn rwkv6_wkv(
        &mut self,
        _shape: &RwkvShape,
        _weights: &RwkvWeights<'_>,
        _runs: &[DeltaRun<'_>],
        _state_offset: usize,
        _r: &DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _w: &DeviceBuffer,
        _gate: &DeviceBuffer,
        _out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("rwkv6_wkv".into()))
    }

    /// In-place residual addition: x = x + residual * scale
    fn residual_add(
        &mut self,
        x: &mut DeviceBuffer,
        residual: &DeviceBuffer,
        scale: f32,
    ) -> Result<(), BackendError>;

    /// Paged Attention across multiple ragged sequences in a continuous batch.
    ///
    /// Bidirectional variable-length encoder attention with sequence packing.
    #[allow(clippy::too_many_arguments)]
    fn attn_encoder(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _cu_seqlens: &[i32],
        _batch_size: usize,
        _total_tokens: usize,
        _heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _scale: f32,
        _window: Option<usize>,
        _global_tokens: Option<&[i32]>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("attn_encoder".into()))
    }

    /// Causal self-attention without a KV cache, with optional per-key validity mask (`1` = valid, `0` = masked).
    /// `q`: `[seq_len, heads, head_dim]`, `k`/`v`: `[seq_len, kv_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_encoder_causal(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _seq_len: usize,
        _heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _scale: f32,
        _valid_mask: Option<&[u8]>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("attn_encoder_causal".into()))
    }

    /// Broadcast AdaLN row modulation: `out[r, c] = x[r, c] * (1.0 + scale[c])` for `[rows, dim]`.
    fn adaln_modulate(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _scale: &DeviceBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("adaln_modulate".into()))
    }

    /// Does this stream run [`Stream::norm_then`], [`Stream::norm_rope`], [`Stream::concat_gelu`] and [`Stream::group_norm_silu_nchw`] for the shapes of the image models?
    fn supports_block_fusions(&self) -> bool {
        false
    }

    /// The norm of an image block and the step behind it in one pass. `weight` present: RMS norm with it, absent: LayerNorm without weights.
    /// [`NormThen::Modulate`]: `out = norm(x) * (1 + scale) + shift`; [`NormThen::TanhGate`]: `out += tanh(gate) * norm(x)`.
    /// `Ok(false)`: not supported for these operands, nothing was computed (the caller runs the separate operations).
    #[allow(clippy::too_many_arguments)]
    fn norm_then(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: Option<&DeviceBuffer>,
        _then: NormThen<'_>,
        _rows: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// RMS norm of every head vector of `q` and `k` (weights `norms`) and their rotary embedding in one pass, into `out`. `Ok(false)` as in
    /// [`Stream::norm_then`].
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(
        &mut self,
        _out: (&mut DeviceBuffer, &mut DeviceBuffer),
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _norms: (&DeviceBuffer, &DeviceBuffer),
        _positions: &[usize],
        _params: &RopeParams,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// GroupNorm of a picture `[c, h, w]` and SiLU in one pass. `Ok(false)` as in [`Stream::norm_then`].
    #[allow(clippy::too_many_arguments)]
    fn group_norm_silu_nchw(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceBuffer,
        _bias: &DeviceBuffer,
        _shape: (usize, usize, usize),
        _num_groups: usize,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out[r] = [a[r], gelu_tanh(b[r])]`. `Ok(false)` as in [`Stream::norm_then`].
    fn concat_gelu(
        &mut self,
        _out: &mut DeviceBuffer,
        _a: &DeviceBuffer,
        _b: &DeviceBuffer,
        _rows: usize,
        _a_dim: usize,
        _b_dim: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// In-place AdaLN gated residual: `x[r, c] += tanh(gate[c]) * branch[r, c]` for `[rows, dim]`.
    fn tanh_gate_residual(
        &mut self,
        _x: &mut DeviceBuffer,
        _branch: &DeviceBuffer,
        _gate: &DeviceBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("tanh_gate_residual".into()))
    }

    /// 2D convolution on NCHW `[c_in, h, w]` (batch=1, stride=1, symmetric padding).
    #[allow(clippy::too_many_arguments)]
    fn conv2d_nchw(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceBuffer,
        _bias: &DeviceBuffer,
        _c_in: usize,
        _h: usize,
        _w: usize,
        _c_out: usize,
        _kh: usize,
        _kw: usize,
        _pad: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("conv2d_nchw".into()))
    }

    /// Spatial GroupNorm on NCHW `[c, h, w]` (batch=1) with affine `weight` and `bias`.
    #[allow(clippy::too_many_arguments)]
    fn group_norm_nchw(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceBuffer,
        _bias: &DeviceBuffer,
        _c: usize,
        _h: usize,
        _w: usize,
        _num_groups: usize,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("group_norm_nchw".into()))
    }

    /// Nearest-neighbor 2x spatial upsampling on NCHW `[c, h, w]` -> `[c, 2*h, 2*w]`.
    fn upsample_nearest_2x(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _c: usize,
        _h: usize,
        _w: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("upsample_nearest_2x".into()))
    }

    /// Device-to-device byte range copy: `dst[dst_off..dst_off+len] = src[src_off..src_off+len]`.
    fn copy_range(
        &mut self,
        _dst: &mut DeviceBuffer,
        _dst_off: usize,
        _src: &DeviceBuffer,
        _src_off: usize,
        _len: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("copy_range".into()))
    }

    /// 2D f32 matrix transpose: `out[c, r] = x[r, c]` for `[rows, cols]`.
    fn transpose_2d(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _rows: usize,
        _cols: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("transpose_2d".into()))
    }

    /// `sum |a - b| / sum |b|` over the first `elems` FP32 values, NaN when both sums are 0. Waits for the result.
    fn relative_l1(&mut self, _a: &DeviceBuffer, _b: &DeviceBuffer, _elems: usize) -> Result<f32, BackendError> {
        Err(BackendError::UnsupportedOperation("relative_l1".into()))
    }

    /// In-place broadcast row addition: `x[r, c] += bias[c]` for `[rows, dim]`.
    fn row_add_broadcast(
        &mut self,
        _x: &mut DeviceBuffer,
        _bias: &DeviceBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("row_add_broadcast".into()))
    }

    /// In-place un-tanh'd broadcast gated residual: `x[r, c] += gate[c] * branch[r, c]` for `[rows, dim]`.
    fn row_gate_residual(
        &mut self,
        _x: &mut DeviceBuffer,
        _branch: &DeviceBuffer,
        _gate: &DeviceBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("row_gate_residual".into()))
    }

    /// Elementwise QuickGELU: `out[i] = x[i] / (1 + exp(-1.702 * x[i]))`.
    fn quick_gelu(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("quick_gelu".into()))
    }

    /// Bidirectional self-attention with per-head additive bias `[heads, seq_len, seq_len]`
    /// (used by T5-XXL relative attention bias).
    #[allow(clippy::too_many_arguments)]
    fn attn_bias(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _bias: &DeviceBuffer,
        _seq_len: usize,
        _heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("attn_bias".into()))
    }

    /// In-place 3D pair/complex RoPE used by Wan transformers:
    /// `x: [tokens, heads * head_dim]`, `cos_t / sin_t: [tokens, head_dim / 2]`.
    fn wan_rope_3d(
        &mut self,
        _x: &mut DeviceBuffer,
        _cos_t: &DeviceBuffer,
        _sin_t: &DeviceBuffer,
        _tokens: usize,
        _heads: usize,
        _head_dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_rope_3d".into()))
    }

    /// Bidirectional cross-attention with separate query and key/value sequence lengths.
    #[allow(clippy::too_many_arguments)]
    fn wan_attn_cross(
        &mut self,
        _out: &mut DeviceBuffer,
        _q: &DeviceBuffer,
        _k: &DeviceBuffer,
        _v: &DeviceBuffer,
        _q_len: usize,
        _kv_len: usize,
        _heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_attn_cross".into()))
    }

    /// Channel-first `WanRMS_norm`: `F.normalize(x, dim=0, eps) * sqrt(C) * gamma[c]`.
    fn wan_rms_norm_channel(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _gamma: &DeviceBuffer,
        _channels: usize,
        _spatial: usize,
        _eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_rms_norm_channel".into()))
    }

    /// Per-token AdaLN modulation: `out[i] = x[i] * (1 + scale[i]) + shift[i]`.
    fn wan_modulate_token(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _scale: &DeviceBuffer,
        _shift: &DeviceBuffer,
        _count: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_modulate_token".into()))
    }

    /// Per-token gated residual: `x[i] += branch[i] * gate[i]`.
    fn wan_gate_residual_token(
        &mut self,
        _x: &mut DeviceBuffer,
        _branch: &DeviceBuffer,
        _gate: &DeviceBuffer,
        _count: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_gate_residual_token".into()))
    }

    /// Downsampler spatial conv2d: `ZeroPad2d((0, 1, 0, 1))` followed by `Conv2d(k=3, stride=2, pad=0)`.
    #[allow(clippy::too_many_arguments)]
    fn wan_conv2d_s2_pad0101(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceBuffer,
        _bias: Option<&DeviceBuffer>,
        _c_in: usize,
        _h: usize,
        _w: usize,
        _c_out: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_conv2d_s2_pad0101".into()))
    }

    /// `Conv2d(k=3, stride=2, pad=1)` on NCHW `[c_in, h, w]`: the downsampler of a UNet. The result has `h.div_ceil(2) x w.div_ceil(2)` pixels.
    #[allow(clippy::too_many_arguments)]
    fn conv2d_s2_pad1(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _weight: &DeviceBuffer,
        _bias: &DeviceBuffer,
        _c_in: usize,
        _h: usize,
        _w: usize,
        _c_out: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("conv2d_s2_pad1".into()))
    }

    /// Wan2.2 residual upsampler shortcut gather for one output frame `df` in `0..ft` (input `t = 1`).
    #[allow(clippy::too_many_arguments)]
    fn wan_dup_up_3d(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _in_c: usize,
        _out_c: usize,
        _h: usize,
        _w: usize,
        _ft: usize,
        _fs: usize,
        _df: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_dup_up_3d".into()))
    }

    /// Wan2.2 residual downsampler shortcut gather-average across `[in_c, t, h, w]`.
    #[allow(clippy::too_many_arguments)]
    fn wan_avg_down_3d(
        &mut self,
        _out: &mut DeviceBuffer,
        _x: &DeviceBuffer,
        _in_c: usize,
        _out_c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _ft: usize,
        _fs: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("wan_avg_down_3d".into()))
    }

    /// Row `r` reads the keys and values of positions `..lengths[r]` through block table row
    /// `r` of `block_tables`; the caller has already stored the current position with
    /// [`Stream::kv_cache_write`]. Prefill passes one row per token with increasing lengths.
    #[allow(clippy::too_many_arguments)]
    fn attention_paged(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError>;

    /// Attention with a visible length per row: row `r` reads the first `visible_lengths[r]` key
    /// positions of its sequence through block table row `r` (`visible_lengths[r] > lengths[r]`
    /// inside a diffusion block, `<= lengths[r]` for image tokens, which attend backwards only).
    /// `attention_paged` needs only a key count per row, so the default runs it with the visible
    /// lengths; that covers every backend whose paged planners take any lengths (CPU, CUDA, Vulkan,
    /// Metal, wgpu, SYCL). ALiBi refuses instead: its offset depends on the row's own position
    /// (`lengths[r] - 1`), which the visible count alone cannot express.
    #[allow(clippy::too_many_arguments)]
    fn attention_block(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        _lengths: &[i64],
        visible_lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        if params.alibi_slopes.is_some() {
            return Err(BackendError::UnsupportedOperation(
                "visible-length attention with ALiBi is not implemented: the ALiBi offset depends on the row position, not only on the number of visible keys".into(),
            ));
        }
        if visible_lengths.len() != _lengths.len() {
            return Err(BackendError::InvalidShape(
                "visible-length attention: visible lengths must match the rows".into(),
            ));
        }
        self.attention_paged(out, q, kv, block_tables, visible_lengths, layer_idx, params)
    }

    /// Store row `r` of `k` (`kv_heads x head_dim` f32) and `v` (`kv_heads x value_dim` f32)
    /// into cache slot `slots[r]` of layer `layer_idx`, encoded as the cache's `kv_kind`.
    /// Slots of one call must be distinct.
    fn kv_cache_write(
        &mut self,
        kv: &DeviceKvCache,
        layer_idx: usize,
        slots: &[usize],
        k: &DeviceBuffer,
        v: &DeviceBuffer,
    ) -> Result<(), BackendError>;

    /// Device-side MoE routing computation.
    fn moe_route(
        &mut self,
        weights_out: &mut DeviceBuffer,
        indices_out: &mut DeviceBuffer,
        router_logits: &DeviceBuffer,
        num_experts: usize,
        top_k: usize,
    ) -> Result<(), BackendError>;

    /// Device-side MoE expert execution.
    fn moe_expert_gemm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        expert_weights: &[DeviceWeight],
        expert_indices: &DeviceBuffer,
        expert_weights_buf: &DeviceBuffer,
        top_k: usize,
    ) -> Result<(), BackendError>;

    /// Device-side sampling: sample directly into token IDs without host logit transfer.
    fn sampling_logits(
        &mut self,
        token_ids_out: &mut [u32],
        logits: &DeviceBuffer,
        params: &SamplingParams,
    ) -> Result<(), BackendError>;
}

/// Default device byte estimate for a `rows x cols` weight matrix stored in `quant_type`.
pub fn default_device_weight_bytes(quant_type: QuantType, rows: usize, cols: usize) -> u64 {
    let block = quant_type.block_size();
    let width = quant_type.block_bytes();
    if block == 0 || width == 0 {
        return (rows as u64).saturating_mul(cols as u64).saturating_mul(4);
    }
    (rows as u64)
        .saturating_mul(cols.div_ceil(block) as u64)
        .saturating_mul(width as u64)
}

/// Exact device byte count `CudaBackend::upload_weight` allocates for a `rows x cols` matrix,
/// including dual Marlin shadow buffers (`Q4_K` holds raw + Marlin = `1.1875 * rows * cols`),
/// `Q8_0` Marlin (`align256(rows * cols) + (cols / 32) * rows * 2`), `Q8_0`/legacy padded
/// 256-value row blocks, and `Q6_K` 224-byte padded super-blocks.
#[allow(clippy::too_many_arguments)]
pub fn cuda_device_weight_bytes(
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    cc: u32,
    rocm: bool,
    bf16_act: bool,
    marlin_q4k: bool,
    marlin_q8: bool,
) -> u64 {
    let r = rows as u64;
    let c = cols as u64;
    let padded_blocks = |width: usize| -> u64 { (width.div_ceil(256) * 8) as u64 };
    match quant_type {
        QuantType::F32 => r.saturating_mul(c).saturating_mul(4),
        QuantType::F16 | QuantType::BF16 => r.saturating_mul(c).saturating_mul(2),
        QuantType::Q4_K => {
            let raw = r
                .saturating_mul((cols.div_ceil(256)) as u64)
                .saturating_mul(144);
            if cols.is_multiple_of(64) && rows.is_multiple_of(256) && cc >= 75 && marlin_q4k {
                // q4_k_marlin_device_layout: w_bytes (rc/2) + s_bytes (rc/16) + m_bytes (rc/16) = 5/8 * rc
                let marlin = r.saturating_mul(c).saturating_mul(5) / 8;
                raw.saturating_add(marlin)
            } else {
                raw
            }
        }
        QuantType::Q8_0 => {
            let shape_ok = cc >= 75
                && cols.is_multiple_of(128)
                && rows.is_multiple_of(128)
                && (cols / 32) > 1;
            if !rocm && !bf16_act && marlin_q8 && shape_ok {
                let qbytes = r.saturating_mul(c);
                let scale_at = qbytes.div_ceil(256).saturating_mul(256);
                let scales = ((cols / 32) as u64).saturating_mul(r).saturating_mul(2);
                scale_at.saturating_add(scales)
            } else if cols.is_multiple_of(32) {
                r.saturating_mul(padded_blocks(cols)).saturating_mul(34)
            } else {
                default_device_weight_bytes(quant_type, rows, cols)
            }
        }
        QuantType::Q6_K if cols.is_multiple_of(256) => {
            r.saturating_mul((cols / 256) as u64).saturating_mul(224)
        }
        QuantType::Q4_0 | QuantType::Q4_1 | QuantType::Q5_0 | QuantType::Q5_1
            if cols.is_multiple_of(32) =>
        {
            r.saturating_mul(padded_blocks(cols))
                .saturating_mul(quant_type.block_bytes() as u64)
        }
        _ => default_device_weight_bytes(quant_type, rows, cols),
    }
}

/// The host part of one expert upload: device type, device bytes and any extra bytes.
pub type ExpertDevicePart = (QuantType, Vec<u8>, Option<Vec<u8>>);

/// Compute device abstraction representing a physical device or adapter.
pub trait Backend: Send + Sync {
    /// Friendly name of this backend.
    fn name(&self) -> &str;

    /// Whether the attention kernels start at the visible range of a sliding window or chunk and never read the
    /// blocks before it. The window of `--kv-resident` needs that; it is stated only where it was checked.
    fn reads_visible_blocks_only(&self) -> bool {
        false
    }

    /// Unique index of this device.
    fn device_id(&self) -> usize;

    /// Advertise capabilities and supported formats.
    fn capabilities(&self) -> &BackendCapabilities;

    /// Create an asynchronous execution stream for this device.
    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError>;

    /// Switch the activation type of the streams created from now on (and of the weights uploaded from now on: BF16 needs BF16 scales for the 4-bit
    /// GEMMs). Returns whether the backend supports it; the default (FP32 only) answers `false`.
    fn set_activation_dtype(&self, _dtype: act_dtype::ActDtype) -> bool {
        false
    }

    /// The device draws its memory from the same RAM as the host (an integrated GPU, an APU): weights uploaded to it are a second copy in
    /// system memory, so the host copy (the memory-mapped model file) is released after the upload and the memory plan counts against RAM.
    fn shares_host_memory(&self) -> bool {
        false
    }

    /// Whether the streams of this backend implement the merged-projection operations (`split_columns`, `rope_kv_write_qkv`, `glu_merged`):
    /// q/k/v and gate/up uploaded as one matrix each (`FLLM_MERGE_PROJ`).
    fn supports_merged_projections(&self) -> bool {
        false
    }

    /// Exact (or conservative upper-bound) device bytes `upload_weight` keeps resident for a
    /// `rows x cols` matrix of `quant_type`. Backends that repack or keep dual layouts (such as
    /// CUDA's `Q4_K` Marlin shadow buffer or `Q8_0` Marlin/padded blocks) override this so memory
    /// planning matches real device usage instead of file sizes.
    fn device_weight_bytes(&self, quant_type: QuantType, rows: usize, cols: usize) -> u64 {
        default_device_weight_bytes(quant_type, rows, cols)
    }

    /// [`Self::device_weight_bytes`] of a weight uploaded with [`Self::upload_linear_weight`].
    fn device_linear_weight_bytes(&self, quant_type: QuantType, rows: usize, cols: usize) -> u64 {
        self.device_weight_bytes(quant_type, rows, cols)
    }

    /// Allocate raw memory on the device.
    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError>;

    /// Free allocated memory.
    fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError>;

    /// Wait until every queued kernel of this device is done (elastic VRAM frees
    /// released segments' buffers only after this, so no kernel can read freed
    /// memory). The default refuses: a backend that cannot order frees after its
    /// kernels (`UnsupportedOperation`) never releases a segment.
    fn synchronize_device(&self) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation(
            "elastic VRAM needs a backend that can synchronize the device before freeing".into(),
        ))
    }

    /// Free memory of this device right now (`0` when unknown): sizes an elastic
    /// grow-back. The default answers 0 (a grow-back then maps nothing).
    fn free_device_bytes(&self) -> u64 {
        0
    }

    /// Release any backend-owned convolution scratch buffers (e.g. CUDA/HIP `im2col` workspace)
    /// when a diffusion pipeline drops or offloads its VAE.
    fn release_conv_scratch(&self) {}

    /// Upload resident weights onto device memory in native quantized format.
    fn upload_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError>;

    /// Like `upload_weight` for a weight that only `quantized_linear` reads, mostly with many rows at once (diffusion transformers). A backend
    /// that keeps a second copy of the weight for single tokens or other operations leaves it out.
    fn upload_linear_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
    }

    /// Like `upload_weight` for a weight whose outputs are multiplied by `scale` (the per-tensor scale
    /// of NVFP4 checkpoints). The default folds the scale into F32 weights; backends with native
    /// support keep the quantized bytes and apply the scale in the kernel.
    #[allow(clippy::too_many_arguments)]
    fn upload_weight_scaled(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
        scale: f32,
    ) -> Result<DeviceWeight, BackendError> {
        if scale == 1.0 {
            return self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias);
        }
        let values = crate::compute::dequantize(raw_bytes, quant_type.to_gguf_type_id(), rows * cols)
            .map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| (v * scale).to_le_bytes()).collect();
        self.upload_weight(name, &bytes, QuantType::F32, rows, cols, bias)
    }

    /// Upload one weight tensor of a routed mixture-of-experts expert. Backends whose `moe_grouped_linear` reads raw block layouts while
    /// dense `quantized_linear` repacks into tensor-core tiles override this to keep the grouped layout without duplicating weights.
    fn upload_expert_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
    }

    /// The host part of one expert upload: the device bytes and device type a first upload of
    /// these file bytes keeps, computed without any device call, plus an optional extra buffer
    /// (a permutation or a scale table the upload keeps beside the weight bytes). The hot-expert
    /// promotion stages exactly this part on the staging thread and copies the bytes into the
    /// slot, so a promoted expert cannot differ from a resident one. The default is the identity
    /// (the file bytes are the device bytes), which is what a backend without a conversion does.
    #[allow(clippy::too_many_arguments)]
    fn expert_device_part(
        &self,
        _name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        _rows: usize,
        _cols: usize,
        _bias: Option<&[f32]>,
        _scale: f32,
        _input_scale: f32,
    ) -> Result<ExpertDevicePart, BackendError> {
        Ok((quant_type, raw_bytes.to_vec(), None))
    }

    /// Device bytes of one promotion upload through a stream: copies `device_bytes` into `dst`
    /// (and `extra_bytes` into `extra` when a slot has an extra buffer), in stream order. A
    /// format whose upload needs a step on the device (a Marlin repack) keeps the default:
    /// [`Self::expert_device_part`] refuses it for promotions and the decoder leaves that format
    /// unslotted. Backends whose device step only reshapes bytes already queued in stream order
    /// override this.
    fn upload_expert_device_part(
        &self,
        _stream: &mut dyn Stream,
        dst: &mut DeviceBuffer,
        device_bytes: &[u8],
        extra: Option<&mut DeviceBuffer>,
        extra_bytes: Option<&[u8]>,
    ) -> Result<(), BackendError> {
        if extra_bytes.is_some_and(|b| !b.is_empty()) && extra.is_none() {
            return Err(BackendError::UnsupportedOperation(
                "expert upload keeps an extra buffer the slot does not have".into(),
            ));
        }
        if device_bytes.len() > dst.size {
            return Err(BackendError::InvalidShape(format!(
                "expert device bytes ({} bytes) do not fit its slot ({} bytes)",
                device_bytes.len(),
                dst.size
            )));
        }
        if let Some(extra_buf) = extra {
            let extra_bytes = extra_bytes.unwrap_or(&[]);
            if extra_bytes.len() > extra_buf.size {
                return Err(BackendError::InvalidShape(format!(
                    "expert extra bytes ({} bytes) do not fit their slot ({} bytes)",
                    extra_bytes.len(),
                    extra_buf.size
                )));
            }
            let mut extra_view = extra_buf.clone();
            _stream.upload(&mut extra_view, extra_bytes)?;
        }
        _stream.upload(dst, device_bytes)
    }

    /// Upload an embedding table that `Stream::embedding_lookup` indexes by row. Defaults to `upload_weight`; backends that repack linear weights
    /// into tiled tensor-core layouts override this so embedding rows keep their native row-major layout.
    fn upload_embedding_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
    }

    /// Pack all `experts` of one grouped MoE projection (`rows x cols` of `quant_type`) into one device allocation when supported,
    /// avoiding thousands of separate driver allocations. Returns `Ok(None)` to fall back to per-expert `upload_expert_weight`.
    fn upload_expert_projection(
        &self,
        _name: &str,
        _experts: &[(&[u8], Option<&[f32]>)],
        _quant_type: QuantType,
        _rows: usize,
        _cols: usize,
    ) -> Result<Option<Vec<DeviceWeight>>, BackendError> {
        Ok(None)
    }

    /// Whether the device mixture-of-experts operations (`moe_route_ex`, `moe_align`, `moe_grouped_linear`, `moe_combine_ex`,
    /// `moe_gate_scale`) are available on this device.
    fn moe_device_available(&self) -> bool {
        false
    }

    /// Whether every operation the hot-expert slot path calls is implemented by this backend
    /// (`moe_route_ex`, `moe_align_masked_host`, `moe_grouped_linear`, `moe_combine_ex`,
    /// `moe_gate_scale`, `upload_pointer_table_opt`, `upload_bias_table_opt`, `write_pool_entry`,
    /// `write_table_entries`, `allocate_buffer`, `upload_weight`/`upload_expert_weight`):
    /// the slot plan is off with a message where this is false, never a failure at the first token.
    fn moe_slot_ops_supported(&self) -> bool {
        false
    }

    /// Whether `Stream::moe_linear` (the small-batch per-expert decode kernel) supports `quant_type` weights with `cols` inputs.
    fn moe_linear_supported(&self, _quant_type: QuantType, _cols: usize) -> bool {
        true
    }

    /// Whether `Stream::moe_linear_scaled` supports per-expert `w_scales`.
    fn moe_linear_scales_supported(&self) -> bool {
        false
    }

    /// Whether `Stream::moe_grouped_linear` runs weights of `quant_type` with `cols` inputs in tiles of `block` pairs.
    fn moe_grouped_supported(&self, _quant_type: QuantType, _cols: usize, _block: usize) -> bool {
        false
    }

    /// After `upload_pointer_table(weights)` returned `table`: a backend whose table holds a copy of the weights (an arena) makes `weights`
    /// slices of that copy, so the memory of the originals is freed. The default leaves them alone (the table points at them).
    fn alias_weights_into_table(&self, _table: &DeviceBuffer, _weights: &mut [&mut DeviceWeight]) -> Result<(), BackendError> {
        Ok(())
    }

    /// A device array holding the device addresses of `weights` (the experts of one mixture-of-experts projection) for
    /// kernels that pick their weights by expert index. The weights must outlive the table.
    fn upload_pointer_table(&self, _weights: &[&DeviceWeight]) -> Result<DeviceBuffer, BackendError> {
        Err(BackendError::UnsupportedOperation("upload_pointer_table".into()))
    }

    /// Like [`Backend::upload_pointer_table`] for the device bias vectors of `weights` (all must have one).
    fn upload_bias_table(&self, _weights: &[&DeviceWeight]) -> Result<DeviceBuffer, BackendError> {
        Err(BackendError::UnsupportedOperation("upload_bias_table".into()))
    }

    /// Pointer/bias tables with holes: one entry per expert of the layer, `None` where the expert is
    /// not resident (a null pointer on the card, a zero entry on the CPU backend). The grouped and
    /// decode kernels skip a null entry (their output row is zero); the default refuses so a backend
    /// without the hole semantics never runs a partial layer through a packed table.
    fn upload_pointer_table_opt(&self, _entries: &[Option<&DeviceWeight>]) -> Result<DeviceBuffer, BackendError> {
        Err(BackendError::UnsupportedOperation("upload_pointer_table_opt".into()))
    }

    /// Bias twin of [`Backend::upload_pointer_table_opt`] (all present entries must have a bias).
    fn upload_bias_table_opt(&self, _entries: &[Option<&DeviceWeight>]) -> Result<DeviceBuffer, BackendError> {
        Err(BackendError::UnsupportedOperation("upload_bias_table_opt".into()))
    }

    /// The device address of a buffer allocation (for pointer tables). Backends whose tables hold
    /// handles instead of addresses (the CPU backend) override this to encode the handle.
    fn device_address(&self, _buffer: &DeviceBuffer) -> u64 {
        0
    }

    /// Write one pointer-table entry (the buffer of a resident expert, or a hole when `None`):
    /// address-table backends write the device address (8 bytes), handle-table backends write
    /// (id, offset) (16 bytes). The hot-expert pool uses it after a promotion.
    fn write_pool_entry(&self, _table: &DeviceBuffer, _index: usize, _buffer: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("write_pool_entry".into()))
    }

    fn write_table_entry16(&self, _dst: &DeviceBuffer, _index: usize, _id: u64, _offset: u64) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("write_table_entry16".into()))
    }

    fn write_table_entries(&self, _dst: &DeviceBuffer, _offset: usize, _bytes: &[u8]) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("write_table_entries".into()))
    }

    /// Synchronize the whole device (all streams of this backend). The hot-expert pool uses it
    /// before a promotion overwrites a slot: queued work that reads the victim must be done.
    fn device_sync(&self) -> Result<(), BackendError> {
        Ok(())
    }

    /// Allocate resident Paged KV cache blocks on device.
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
    ) -> Result<DeviceKvCache, BackendError>;

    #[allow(clippy::too_many_arguments)]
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
        let mut cache = self.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)?;
        cache.layout = layout;
        cache.layer_geoms = layer_geoms;
        Ok(cache)
    }
}

/// Names of the native backends compiled into this binary (`--device <name>`).
pub fn native_backend_names() -> Vec<&'static str> {
    let names: &[&'static str] = &[
        #[cfg(feature = "vulkan")]
        "vulkan-native",
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal-native",
        #[cfg(feature = "hip")]
        "hip",
        #[cfg(feature = "sycl")]
        "sycl",
        #[cfg(any(feature = "npu-openvino", feature = "npu-xdna", feature = "npu-qnn", feature = "npu-ane"))]
        "npu",
        #[cfg(feature = "tpu-pjrt")]
        "tpu",
    ];
    names.to_vec()
}

/// Devices of the native backends, numbered from `first_index` in the global inventory.
pub fn native_list_devices(first_index: usize) -> Vec<crate::devices::DeviceInfo> {
    native_list_devices_tagged(first_index).into_iter().map(|(_, device)| device).collect()
}

/// Like [`native_list_devices`], each device with the name of the backend that lists it (`vulkan`, `metal`, `hip`, `sycl`, `npu`, `tpu`):
/// the inventory (`devices::inventory`) numbers the devices within each backend from these tags.
pub fn native_list_devices_tagged(first_index: usize) -> Vec<(&'static str, crate::devices::DeviceInfo)> {
    #[allow(unused_mut)]
    let mut devices: Vec<(&'static str, crate::devices::DeviceInfo)> = Vec::new();
    let _ = first_index;
    #[cfg(feature = "vulkan")]
    devices.extend(vulkan::list_devices(first_index + devices.len()).into_iter().map(|d| ("vulkan", d)));
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    devices.extend(metal::list_devices(first_index + devices.len()).into_iter().map(|d| ("metal", d)));
    #[cfg(feature = "hip")]
    devices.extend(hip::list_devices(first_index + devices.len()).into_iter().map(|d| ("hip", d)));
    #[cfg(feature = "sycl")]
    devices.extend(sycl::list_devices(first_index + devices.len()).into_iter().map(|d| ("sycl", d)));
    #[cfg(any(feature = "npu-openvino", feature = "npu-xdna", feature = "npu-qnn", feature = "npu-ane"))]
    devices.extend(npu::list_devices(first_index + devices.len()).into_iter().map(|d| ("npu", d)));
    #[cfg(feature = "tpu-pjrt")]
    devices.extend(tpu::list_devices(first_index + devices.len()).into_iter().map(|d| ("tpu", d)));
    devices
}

/// The one factory for native backends (used by `Decoder::set_device`, `selftest-gpu` and the benchmarks).
///
/// `Ok(None)`: `name` is not a native backend compiled into this binary (the caller tries CUDA / wgpu). `Err`: it is, but it cannot be
/// created (the caller may fall back, e.g. to wgpu for `vulkan` and `metal`).
pub fn create_native_backend(name: &str, index: usize) -> Result<Option<Arc<dyn Backend>>, String> {
    let _ = index;
    match name {
        #[cfg(feature = "vulkan")]
        "vulkan" | "vulkan-native" => vulkan::create(index).map(Some),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" | "metal-native" => metal::create(index).map(Some),
        #[cfg(feature = "hip")]
        "hip" | "rocm" => hip::create(index).map(Some),
        #[cfg(feature = "sycl")]
        "sycl" | "xpu" => sycl::create(index).map(Some),
        #[cfg(any(feature = "npu-openvino", feature = "npu-xdna", feature = "npu-qnn", feature = "npu-ane"))]
        "npu" | "openvino" => npu::create(index).map(Some),
        #[cfg(feature = "tpu-pjrt")]
        "tpu" => tpu::create(index).map(Some),
        _ => Ok(None),
    }
}

/// Whether the SSM / DeltaNet / Mamba-1/2 / ShortConv device paths are enabled on HIP/ROCm given `FLLM_HIP_SSM` and `FLLM_HIP_NO_SSM`.
/// On by default on HIP since the kernels passed `selftest-gpu` and the tiny-model texts on a gfx1153 GPU; `FLLM_HIP_SSM=0` or `FLLM_HIP_NO_SSM=1` turns them off (`FLLM_HIP_NO_SSM=1` wins).
pub fn hip_ssm_enabled_for_env(hip_ssm: Option<&str>, hip_no_ssm: Option<&str>) -> bool {
    if hip_no_ssm.is_some_and(|v| v.starts_with('1')) {
        return false;
    }
    hip_ssm.is_none_or(|v| !v.starts_with('0'))
}

/// Little-endian BF16 values as FP16: round to nearest, saturating at +-65504. One table entry per possible value, on all cores: image models
/// that are offloaded between their stages convert billions of weights for every picture.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn bf16_bytes_as_f16(raw: &[u8]) -> Vec<u8> {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 20;
    let mut out = vec![0u8; raw.len() / 2 * 2];
    out.par_chunks_mut(CHUNK).zip(raw.par_chunks(CHUNK)).for_each(|(out, raw)| bf16_piece_as_f16(raw, out));
    out
}

/// [`bf16_bytes_as_f16`] for one piece on the current thread.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn bf16_piece_as_f16(raw: &[u8], out: &mut [u8]) {
    // AVX2 vector path (8 values at a time): BF16 -> F32 is a 16-bit shift, then the hardware
    // F32 -> F16 conversion with saturation. The result is not the nearest for every value:
    // the table path rounds to nearest, the hardware converter rounds to nearest even, which
    // is the same rounding `half::f16::from_f32` uses, so the two agree on every input except
    // values past 65504, where the table clamps to +-65504 and the hardware converter returns
    // infinity. Weights of language models are far inside that range, and `bf16_bytes_as_f16`
    // is only used for them, but the equivalence is kept exact here: the vector path handles a
    // value whose magnitude exceeds 65504 through the table. NaN payloads are preserved by the
    // table; the hardware converter quiets them, which the table path here also does through
    // the same fallback for the top exponent range. The scalar loop below is the fallback on
    // hosts without AVX2 (and the tail of the vector loop).
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            // SAFETY: the feature check above; the slices cover whole u16 pairs.
            unsafe { bf16_piece_as_f16_avx2(raw, out) };
            return;
        }
    }
    bf16_piece_as_f16_scalar(raw, out);
}

/// The table conversion of [`bf16_piece_as_f16`]: one table entry per possible value, round to
/// nearest, saturating at +-65504. Used on hosts without the vector converter and for the
/// values the vector path hands back (magnitudes past the FP16 range, and the tail).
#[cfg(any(feature = "cuda", test))]
pub(crate) fn bf16_piece_as_f16_scalar(raw: &[u8], out: &mut [u8]) {
    static TABLE: std::sync::LazyLock<Vec<[u8; 2]>> = std::sync::LazyLock::new(|| {
        (0..=u16::MAX)
            .map(|bits| {
                let v = half::bf16::from_bits(bits).to_f32().clamp(-65504.0, 65504.0);
                half::f16::from_f32(v).to_le_bytes()
            })
            .collect()
    });
    let table: &[[u8; 2]] = &TABLE;
    for (o, r) in out.as_chunks_mut::<2>().0.iter_mut().zip(raw.as_chunks::<2>().0) {
        *o = table[usize::from(u16::from_le_bytes(*r))];
    }
}

#[cfg(all(target_arch = "x86_64", any(feature = "cuda", test)))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn bf16_piece_as_f16_avx2(raw: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = out.len() / 2;
    let mut i = 0usize;
    // 16 values per iteration: low/high 128-bit loads, widened to F32 (a 16-bit shift), then
    // the hardware F32 -> F16 conversion. Values past 65504 or NaN saturate/quiet through the
    // hardware converter, so they are detected afterwards (infinite result from a finite or
    // NaN input) and redone through the table.
    while i + 16 <= n {
        let mut redo = [false; 16];
        for half in 0..2 {
            let base = i + half * 8;
            // SAFETY: 16 pairs remain in both slices, so each half load/store is in bounds.
            let lo = unsafe { _mm_loadu_si128(raw.as_ptr().add(base * 2).cast()) };
            let widened = _mm256_cvtepu16_epi32(lo);
            let f32v = _mm256_castsi256_ps(_mm256_slli_epi32(widened, 16));
            let conv = _mm256_cvtps_ph(f32v, 0);
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(base * 2).cast(), conv) };
            // A value needs the table iff |v| > 65504 or v is NaN (the hardware converter
            // saturates the first to infinity and quiets the second).
            let huge = _mm256_cmp_ps(_mm256_and_ps(f32v, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff))), _mm256_set1_ps(65504.0), _CMP_GT_OQ);
            let nan = _mm256_cmp_ps(f32v, f32v, _CMP_UNORD_Q);
            let bad = _mm256_movemask_ps(_mm256_or_ps(huge, nan));
            for lane in 0..8 {
                if bad & (1 << lane) != 0 {
                    redo[half * 8 + lane] = true;
                }
            }
        }
        for (k, &r) in redo.iter().enumerate() {
            if r {
                let idx = i + k;
                // SAFETY: idx names a pair inside both slices.
                let src = unsafe { std::ptr::read_unaligned(raw.as_ptr().add(idx * 2).cast::<[u8; 2]>()) };
                let dst = unsafe { out.as_mut_ptr().add(idx * 2).cast::<[u8; 2]>() };
                let v = half::bf16::from_le_bytes(src).to_f32().clamp(-65504.0, 65504.0);
                // SAFETY: the destination pair is inside `out`.
                unsafe { std::ptr::write(dst, half::f16::from_f32(v).to_le_bytes()) };
            }
        }
        i += 16;
    }
    if i < n {
        bf16_piece_as_f16_scalar(&raw[i * 2..], &mut out[i * 2..]);
    }
}

#[cfg(test)]
mod bf16_as_f16_tests {
    #[test]
    fn every_bf16_value_becomes_the_nearest_f16() {
        // several parallel chunks, each value more than once
        let raw: Vec<u8> = (0..20u32).flat_map(|_| 0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let got = super::bf16_bytes_as_f16(&raw);
        assert_eq!(got.len(), raw.len());
        for (g, r) in got.as_chunks::<2>().0.iter().zip(raw.as_chunks::<2>().0) {
            let v = half::bf16::from_le_bytes(*r).to_f32();
            let want = half::f16::from_f32(v.clamp(-65504.0, 65504.0));
            assert_eq!(u16::from_le_bytes(*g), want.to_bits(), "{v}");
        }
        assert!(super::bf16_bytes_as_f16(&[]).is_empty());
    }
}

#[cfg(test)]
mod hip_ssm_tests {
    use super::hip_ssm_enabled_for_env;

    #[test]
    fn hip_ssm_default_is_on_and_respects_overrides() {
        assert!(hip_ssm_enabled_for_env(None, None));
        assert!(!hip_ssm_enabled_for_env(Some("0"), None));
        assert!(hip_ssm_enabled_for_env(Some("1"), None));
        assert!(!hip_ssm_enabled_for_env(Some("1"), Some("1")));
        assert!(!hip_ssm_enabled_for_env(None, Some("1")));
    }
}
