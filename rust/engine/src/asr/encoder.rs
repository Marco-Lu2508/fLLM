//! Qwen3-ASR audio tower (`qwen3_asr`): log-mel frames in, language-model
//! embeddings out. The text decoder is the ordinary Qwen3 path of the engine;
//! this module only produces the embeddings that replace the audio placeholder
//! tokens (the same contract as the vision towers in `vision/`).
//!
//! Architecture, from the upstream `Qwen3ASRAudioEncoder` (QwenLM/Qwen3-ASR,
//! Apache-2.0; see `THIRD_PARTY.md`):
//! - The mel stream is cut into chunks of `2 * n_window` frames (100 by
//!   default). Each chunk is zero-padded at the end to the full chunk length
//!   and runs the three stride-2 3x3 convolutions independently: conv1 sees
//!   one channel, conv2/conv3 see `downsample_hidden_size` channels. Every conv
//!   is followed by GELU. A chunk of length `L` leaves the convs with
//!   `output_len(L)` positions and `freq_after_convs` frequency bins.
//! - `conv_out` (no bias in the checkpoint) maps the flattened
//!   `[downsample_hidden, freq]` block of one position to `d_model`. The
//!   sinusoidal position embedding (`max_source_positions` rows, `[sin; cos]`
//!   halves, timescale 10000) is added with the row index restarting at every
//!   chunk.
//! - `encoder_layers` pre-norm transformer layers: LayerNorm, multi-head
//!   self-attention with biases and no rotary positions, then LayerNorm, a
//!   GELU MLP (`fc1`, `fc2`, both with biases) and residual adds. Attention is
//!   restricted to windows: the concatenated stream of every chunk is cut at
//!   multiples of `window_aftercnn` positions inside each chunk
//!   (`n_window_infer / (2 * n_window)` times the padded chunk length), so a
//!   position never attends across a window boundary. With the shipped
//!   configuration a 100-frame chunk yields 13 positions, the padded chunk
//!   length is 13, and the window is 13 * (800 / 100) = 104 positions.
//! - `ln_post`, then the projector `proj1 -> gelu -> proj2` (both with biases)
//!   into the decoder hidden size.
//!
//! Weights come either from the `v.hf.*` tensors of an fLLM GGUF written by
//! `fllm-rs convert` (family `qwen3_asr`, see `fllm_checkpoint::vision_plan`)
//! or from a llama.cpp `mmproj` file for this model
//! (`ggml-org/Qwen3-ASR-0.6B-GGUF`: `mmproj-Qwen3-ASR-0.6B-BF16.gguf` and the
//! Q8_0 twin), translated in [`Qwen3AsrEncoder::load_mmproj`]. Sizes are read
//! from the config, so the 0.6B (896 wide, 18 layers, output 1024) and the 1.7B
//! (1024 wide, 24 layers, output 2048) towers share this code.
use crate::vision::mrope::MropePositions;
use crate::compute::{self, LayerNorm, Linear, Tensor};
use crate::vision::{EncodedMedia, MediaKind, MediaSpan, MultimodalEncoder};
use fllm_gguf_probe::MappedGguf;
use std::sync::atomic::{AtomicBool, Ordering};
use serde_json::Value;

const HF_PREFIX: &str = "v.hf.";
/// Default mel frames per conv chunk (`2 * n_window` upstream).
pub const CHUNK_FRAMES: usize = 100;

fn uint(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|n| n as usize)
}
fn need(v: &Value, key: &str) -> Result<usize, String> {
    uint(v, key).filter(|&n| n > 0).ok_or_else(|| format!("qwen3_asr audio_config.{key} missing"))
}

/// Output length of the conv stack for a chunk of `len` mel frames: three
/// stride-2 stages, each `x -> (x - 1) // 2 + 1` (zero stays zero), which is
/// `ceil(x / 2)` for `x > 0`. The QwenLM reference's
/// `_get_feat_extract_output_lengths` writes the same three stages for the
/// remainder but adds one extra position whenever a full 100-frame block is
/// followed by a tail (`101 -> 14` where the convs produce 13); current
/// transformers (`_post_cnn_length`) follows the convs. This implementation
/// follows the convs, which is also what the padded-batch path emits: for a
/// remainder chunk the extra position would be a padding row that the valid
/// mask drops.
pub fn output_len(len: usize) -> usize {
    // Three conv stages over the whole length; each stage maps
    // `x -> (x - 1) / 2 + 1` (zero stays zero), which is `ceil(x / 2)` for x > 0.
    let mut t = len;
    for _ in 0..3 {
        t = if t == 0 { 0 } else { (t - 1) / 2 + 1 };
    }
    t
}

/// Sinusoidal positions, upstream `SinusoidsPositionEmbedding`: row `t` is
/// `[sin(t*w_0)..sin(t*w_{h-1}), cos(t*w_0)..cos(t*w_{h-1})]` with
/// `w_i = exp(-ln(10000) * i / (h - 1))`, `h = channels / 2`.
pub fn sinusoidal_positions(length: usize, channels: usize) -> Vec<f32> {
    if !channels.is_multiple_of(2) {
        return Vec::new();
    }
    let half = channels / 2;
    let step = if half > 1 { (10_000f64).ln() / (half - 1) as f64 } else { 0.0 };
    let mut out = vec![0.0f32; length * channels];
    for t in 0..length {
        for i in 0..half {
            let a = t as f64 * (-step * i as f64).exp();
            out[t * channels + i] = a.sin() as f32;
            out[t * channels + half + i] = a.cos() as f32;
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct Qwen3AsrConfig {
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub n_mels: usize,
    pub downsample_hidden: usize,
    pub output_dim: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_source_positions: usize,
    pub audio_start_token: i64,
    pub audio_end_token: i64,
    pub audio_token: i64,
    /// The tower came from an mmproj file (its position table is stored).
    pub stored_positions: bool,
}

impl Qwen3AsrConfig {
    fn build(audio: &Value, tokens: &Value, stored_positions: bool) -> Result<Self, String> {
        let tok = |key: &str| tokens.get(key).and_then(Value::as_i64).ok_or_else(|| format!("qwen3_asr token {key} missing"));
        let cfg = Qwen3AsrConfig {
            d_model: need(audio, "d_model")?,
            layers: need(audio, "encoder_layers")?,
            heads: need(audio, "encoder_attention_heads")?,
            ffn: need(audio, "encoder_ffn_dim")?,
            n_mels: uint(audio, "num_mel_bins").unwrap_or(128),
            downsample_hidden: need(audio, "downsample_hidden_size")?,
            output_dim: need(audio, "output_dim")?,
            n_window: uint(audio, "n_window").unwrap_or(CHUNK_FRAMES / 2),
            n_window_infer: uint(audio, "n_window_infer").unwrap_or(800),
            max_source_positions: uint(audio, "max_source_positions").unwrap_or(1500),
            audio_start_token: tok("audio_start_token_id")?,
            audio_end_token: tok("audio_end_token_id")?,
            audio_token: tok("audio_token_id")?,
            stored_positions,
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// Parses the `audio` section stored in `fllm.vision.config`:
    /// `{"audio": {...audio_config fields...}, "tokens": {...}}`.
    pub fn from_stored(config: &Value) -> Result<Self, String> {
        let audio = config.get("audio").ok_or("fllm.vision.config has no audio section")?;
        let tokens = config.get("tokens").unwrap_or(&Value::Null);
        Self::build(audio, tokens, false)
    }

    /// Parses a raw checkpoint `audio_config` plus the thinker token ids.
    pub fn from_checkpoint(audio: &Value, tokens: &Value) -> Result<Self, String> {
        Self::build(audio, tokens, false)
    }

    pub fn check(&self) -> Result<(), String> {
        if self.d_model == 0
            || !self.d_model.is_multiple_of(2)
            || self.heads == 0
            || !self.d_model.is_multiple_of(self.heads)
            || self.layers > 128
            || self.n_mels == 0
            || self.downsample_hidden == 0
            || self.n_window == 0
            || self.n_window_infer == 0
            || !self.n_window_infer.is_multiple_of(2 * self.n_window)
            || self.chunk_frames() != CHUNK_FRAMES
        {
            return Err("unsupported qwen3_asr audio tower dimensions".into());
        }
        Ok(())
    }

    /// Mel frames in one conv chunk (`2 * n_window`).
    pub fn chunk_frames(&self) -> usize {
        2 * self.n_window
    }

    /// Frequency bins after the three stride-2 convs (128 -> 64 -> 32 -> 16).
    pub fn freq_after_convs(&self) -> usize {
        let mut f = self.n_mels;
        for _ in 0..3 {
            f = f.div_ceil(2);
        }
        f
    }

    /// Tower positions of one full chunk (100 -> 50 -> 25 -> 13).
    pub fn full_chunk_positions(&self) -> usize {
        let mut t = self.chunk_frames();
        for _ in 0..3 {
            t = t.div_ceil(2);
        }
        t
    }

    /// `conv_out` input width: `downsample_hidden * freq_after_convs`.
    pub fn conv_out_cols(&self) -> usize {
        self.downsample_hidden * self.freq_after_convs()
    }

    /// Attention window length in tower positions:
    /// `full_chunk_positions * (n_window_infer / chunk_frames)`.
    pub fn window_positions(&self) -> usize {
        self.full_chunk_positions() * (self.n_window_infer / self.chunk_frames())
    }
}

struct AsrLayer {
    ln1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

/// One 3x3 stride-2 conv as a projection: weights packed once at load in
/// im2col order `[out][in*9]` (channel, then kernel row, then kernel
/// column), bias per output channel.
struct Conv3x3 {
    proj: Linear,
}

/// True when `cancel` is set. Checked between chunks, convolutions and
/// tower layers; the flag is a per-request parameter, never tower state,
/// so one cancelled request cannot stop another.
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

pub struct Qwen3AsrEncoder {
    pub cfg: Qwen3AsrConfig,
    conv1: Conv3x3,
    conv2: Conv3x3,
    conv3: Conv3x3,
    conv_out: Linear,
    layers: Vec<AsrLayer>,
    ln_post: LayerNorm,
    proj1: Linear,
    proj2: Linear,
    /// Sinusoidal table, computed once at load; an mmproj file stores the
    /// same table and its rows are used instead.
    positions: Vec<f32>,
    /// Bounded pool for the tower kernels (like the other vision towers):
    /// the convolutions and layers run at the `--threads` count the
    /// encoder was loaded with, not the process-wide rayon default.
    pool: rayon::ThreadPool,
}

/// (out_channels, in_channels) of a conv weight tensor in either stored
/// layout ([3, 3, in, out] or the flattened [in*9, out]).
fn conv_dims(w: &Tensor) -> Option<(usize, usize)> {
    match w.shape.as_slice() {
        [3, 3, cin, cout] => Some((*cout, *cin)),
        [rest, cout] if rest % 9 == 0 => Some((*cout, rest / 9)),
        _ => None,
    }
}

fn load_conv(mapping: &MappedGguf, base: &str, out_ch: usize, in_ch: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    let w = Tensor::load(mapping, &format!("{base}.weight"))?;
    // Both stored layouts carry the payload in checkpoint order
    // `[oc][ic][kh][kw]`, which is the im2col order, so the data passes
    // through unchanged in both cases:
    // - `[in*9, out]` (this engine's converter): payload copied verbatim.
    // - `[3, 3, in, out]` (a raw mmproj): GGUF dimensions are stored
    //   innermost-first (ne = [kw, kh, in, out]), so the flat file index
    //   of (oc, ic, kh, kw) is `((oc*in + ic)*3 + kh)*3 + kw` -- exactly
    //   the checkpoint order. (An earlier reading that took the output
    //   channel as the fastest axis permuted the kernel and transcribed
    //   audio as the wrong language; the real ggml-org mmproj settles
    //   this: its dims are [3, 3, in, out] with type F16.)
    let want = out_ch * in_ch * 9;
    if w.data.len() != want {
        return Err(format!("invalid conv size for {base}: {} elements, expected {want}", w.data.len()));
    }
    let flat = if w.shape == [3, 3, in_ch, out_ch] || w.shape == [in_ch * 9, out_ch] {
        w.data.clone()
    } else {
        return Err(format!("invalid conv shape for {base}: {:?}, expected [3, 3, {in_ch}, {out_ch}] or [{}, {out_ch}]", w.shape, in_ch * 9));
    };
    let b = Tensor::load(mapping, &format!("{base}.bias"))?;
    // The converter stores `[out]`; the real mmproj stores `[1, 1, out]`
    // (verified on ggml-org/Qwen3-ASR-0.6B-GGUF). Only the element count
    // and order matter.
    if b.data.len() != out_ch {
        return Err(format!("invalid conv bias size for {base}: {} elements, expected {out_ch}", b.data.len()));
    }
    Ok((flat, b.data))
}

struct TowerParts {
    pool: rayon::ThreadPool,
    conv1: Conv3x3,
    conv2: Conv3x3,
    conv3: Conv3x3,
    conv_out: Linear,
    layers: Vec<AsrLayer>,
    ln_post: LayerNorm,
    proj1: Linear,
    proj2: Linear,
    positions: Vec<f32>,
}

fn make_conv(weight: Vec<f32>, bias: Vec<f32>, out_ch: usize, in_ch: usize) -> Result<Conv3x3, String> {
    let cols = in_ch * 9;
    // `weight` is the im2col matrix [out][in*9]: output row o is the
    // kernel of output channel o, read by `Linear` (fast float kernels
    // and scalar fallback alike) as payload row o. The tensor shape
    // [cols, rows] is the GGUF declaration of that same matrix. (Measured:
    // fast path, scalar path and a hand dot all agree on this order;
    // transposing the payload transposes every kernel.)
    let tensor = Tensor { shape: vec![cols, out_ch], data: weight };
    let mut proj = Linear::from_parts(tensor, out_ch, cols, Some(bias))?;
    proj.enable_fast_cpu();
    Ok(Conv3x3 { proj })
}

impl Qwen3AsrEncoder {
    fn finish(cfg: Qwen3AsrConfig, parts: TowerParts, device: &str) -> Result<Self, String> {
        let mut enc = Qwen3AsrEncoder {
            pool: parts.pool,
            cfg,
            conv1: parts.conv1,
            conv2: parts.conv2,
            conv3: parts.conv3,
            conv_out: parts.conv_out,
            layers: parts.layers,
            ln_post: parts.ln_post,
            proj1: parts.proj1,
            proj2: parts.proj2,
            positions: parts.positions,
        };
        enc.set_device(device)?;
        Ok(enc)
    }

    fn set_device(&mut self, device: &str) -> Result<(), String> {
        if matches!(device, "cpu" | "auto") {
            return Ok(());
        }
        if !crate::encoder::helper_model_uses_gpu(device) {
            eprintln!("[fllm-rs] this model part runs on the CPU ({device} is used for the language model only)");
            return Ok(());
        }
        #[cfg(feature = "rust-gpu")]
        {
            let gpu = crate::gpu::GpuContext::new(device)?;
            self.conv_out.enable_gpu(&gpu)?;
            self.proj1.enable_gpu(&gpu)?;
            self.proj2.enable_gpu(&gpu)?;
            for l in &mut self.layers {
                for linear in [&mut l.q, &mut l.k, &mut l.v, &mut l.out, &mut l.fc1, &mut l.fc2] {
                    linear.enable_gpu(&gpu)?;
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "rust-gpu"))]
        Err("qwen3_asr GPU projections require --features rust-gpu".into())
    }

    /// Builds the tower from the `v.hf.*` tensors of an fLLM GGUF; `config` is
    /// the parsed `fllm.vision.config`.
    pub fn load(mapping: &MappedGguf, config: &Value, threads: usize, device: &str) -> Result<Self, String> {
        let pool = tower_pool(threads, device)?;
        let cfg = Qwen3AsrConfig::from_stored(config)?;
        let n = |name: &str| format!("{HF_PREFIX}{name}");
        let d = cfg.d_model;
        let down = cfg.downsample_hidden;
        let (w1, b1) = load_conv(mapping, &n("conv2d1"), down, 1)?;
        let (w2, b2) = load_conv(mapping, &n("conv2d2"), down, down)?;
        let (w3, b3) = load_conv(mapping, &n("conv2d3"), down, down)?;
        let conv_out = load_linear(mapping, &n("conv_out"), d, cfg.conv_out_cols())?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = n(&format!("layers.{i}"));
            layers.push(AsrLayer {
                ln1: load_norm(mapping, &format!("{p}.self_attn_layer_norm"), d)?,
                q: load_linear(mapping, &format!("{p}.self_attn.q_proj"), d, d)?,
                k: load_linear(mapping, &format!("{p}.self_attn.k_proj"), d, d)?,
                v: load_linear(mapping, &format!("{p}.self_attn.v_proj"), d, d)?,
                out: load_linear(mapping, &format!("{p}.self_attn.out_proj"), d, d)?,
                ln2: load_norm(mapping, &format!("{p}.final_layer_norm"), d)?,
                fc1: load_linear(mapping, &format!("{p}.fc1"), cfg.ffn, d)?,
                fc2: load_linear(mapping, &format!("{p}.fc2"), d, cfg.ffn)?,
            });
        }
        let ln_post = load_norm(mapping, &n("ln_post"), d)?;
        // The projector is `proj1`/`proj2` in the QwenLM checkpoint and
        // `multi_modal_projector.linear_1/2` in current transformers.
        let (proj1, proj2) = match (
            load_linear(mapping, &n("proj1"), d, d),
            load_linear(mapping, &n("proj2"), cfg.output_dim, d),
        ) {
            (Ok(a), Ok(b)) => (a, b),
            _ => (
                load_linear(mapping, &n("projector.linear_1"), d, d)?,
                load_linear(mapping, &n("projector.linear_2"), cfg.output_dim, d)?,
            ),
        };
        let positions = sinusoidal_positions(cfg.max_source_positions, cfg.d_model);
        Self::finish(cfg, TowerParts { pool, conv1: make_conv(w1, b1, down, 1)?, conv2: make_conv(w2, b2, down, down)?, conv3: make_conv(w3, b3, down, down)?, conv_out, layers, ln_post, proj1, proj2, positions }, device)
    }

    /// Builds the tower from a llama.cpp mmproj GGUF for this model
    /// (`ggml-org/Qwen3-ASR-*-GGUF`, `mmproj-Qwen3-ASR-*-BF16.gguf` / `Q8_0`).
    /// Tensor names follow the clip audio layout; the dimensions come from the
    /// `clip.audio.*` metadata. The token ids are those of the text model file
    /// (they are not stored in the mmproj).
    pub fn load_mmproj(path: &str, threads: usize, device: &str, audio_token: i64, audio_start_token: i64, audio_end_token: i64) -> Result<Self, String> {
        let pool = tower_pool(threads, device)?;
        let mapping = MappedGguf::open(path).map_err(|e| e.to_string())?;
        let mapping = &mapping;
        let meta = &mapping.index().metadata;
        let u = |key: &str| -> Result<usize, String> {
            meta.get(key).and_then(Value::as_u64).map(|n| n as usize).filter(|&n| n > 0).ok_or_else(|| format!("mmproj has no usable {key}"))
        };
        // The real ggml-org mmproj stores `clip.audio.projector_type =
        // "qwen3a"` (verified on the file); accept `clip.projector_type`
        // too so a file written either way loads.
        let projector_type = meta.get("clip.audio.projector_type").or_else(|| meta.get("clip.projector_type"));
        if projector_type.and_then(Value::as_str) != Some("qwen3a") {
            return Err(format!("not a Qwen3-ASR mmproj file: clip.audio.projector_type is {:?}, expected \"qwen3a\"", projector_type));
        }
        // downsample_hidden is the conv output channel count of the file and
        // max_source_positions is the stored position table length; both are
        // read from the file. n_window and n_window_infer are the upstream
        // chunk geometry (50 and 800), which the mmproj does not store.
        let conv1 = Tensor::load(mapping, "a.conv2d.1.weight")?;
        let (down, _) = conv_dims(&conv1).ok_or("mmproj has no usable a.conv2d.1.weight shape")?;
        let pos_table = Tensor::load(mapping, "a.position_embd.weight")?;
        let max_source_positions = pos_table.shape.get(1).copied().filter(|&n| n > 0).ok_or("mmproj position table has no length")?;
        let cfg = Qwen3AsrConfig {
            d_model: u("clip.audio.embedding_length")?,
            layers: u("clip.audio.block_count")?,
            heads: u("clip.audio.attention.head_count")?,
            ffn: u("clip.audio.feed_forward_length")?,
            n_mels: u("clip.audio.num_mel_bins")?,
            downsample_hidden: down,
            output_dim: u("clip.audio.projection_dim")?,
            n_window: 50,
            n_window_infer: 800,
            max_source_positions,
            audio_start_token,
            audio_end_token,
            audio_token,
            stored_positions: true,
        };
        cfg.check()?;
        let d = cfg.d_model;
        let down = cfg.downsample_hidden;
        let (w1, b1) = load_conv(mapping, "a.conv2d.1", down, 1)?;
        let (w2, b2) = load_conv(mapping, "a.conv2d.2", down, down)?;
        let (w3, b3) = load_conv(mapping, "a.conv2d.3", down, down)?;
        let conv_out = load_linear(mapping, "a.conv_out", d, cfg.conv_out_cols())?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("a.blk.{i}");
            layers.push(AsrLayer {
                ln1: load_norm(mapping, &format!("{p}.ln1"), d)?,
                q: load_linear(mapping, &format!("{p}.attn_q"), d, d)?,
                k: load_linear(mapping, &format!("{p}.attn_k"), d, d)?,
                v: load_linear(mapping, &format!("{p}.attn_v"), d, d)?,
                out: load_linear(mapping, &format!("{p}.attn_out"), d, d)?,
                ln2: load_norm(mapping, &format!("{p}.ln2"), d)?,
                fc1: load_linear(mapping, &format!("{p}.ffn_up"), cfg.ffn, d)?,
                fc2: load_linear(mapping, &format!("{p}.ffn_down"), d, cfg.ffn)?,
            });
        }
        let ln_post = load_norm(mapping, "a.post_ln", d)?;
        let proj1 = load_linear(mapping, "mm.a.mlp.1", d, d)?;
        let proj2 = load_linear(mapping, "mm.a.mlp.2", cfg.output_dim, d)?;
        if pos_table.shape != [d, cfg.max_source_positions] {
            return Err(format!("invalid mmproj position table shape {:?}", pos_table.shape));
        }
        // The stored table is [d, T] in GGUF order: entry (channel, t) at
        // t*d + channel, so its rows are the per-position rows directly.
        Self::finish(cfg, TowerParts { pool, conv1: make_conv(w1, b1, down, 1)?, conv2: make_conv(w2, b2, down, down)?, conv3: make_conv(w3, b3, down, down)?, conv_out, layers, ln_post, proj1, proj2, positions: pos_table.data }, device)
    }
}

/// The tower pool: the encoder's thread count (the vision towers' rule:
/// a count of 1 or less on CPU means the machine width, capped at 16).
fn tower_pool(threads: usize, device: &str) -> Result<rayon::ThreadPool, String> {
    let cpu_threads = if !crate::encoder::helper_model_uses_gpu(device) && threads <= 1 {
        std::thread::available_parallelism().map_or(threads, usize::from).min(16)
    } else {
        threads
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(cpu_threads.clamp(1, 256))
        .build()
        .map_err(|e| e.to_string())
}

fn load_linear(mapping: &MappedGguf, base: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    // The packed float kernels are exact for F32 weights and round
    // F16/BF16 inputs the same way the reference path does; quantized
    // weights keep their integer kernels. The decoder linears enable the
    // same path.
    let mut linear = Linear::load(mapping, base, rows, cols)?;
    linear.enable_fast_cpu();
    Ok(linear)
}

fn load_norm(mapping: &MappedGguf, base: &str, hidden: usize) -> Result<LayerNorm, String> {
    LayerNorm::load(mapping, base, hidden, 1e-5)
}

/// One 2D conv (kernel 3, stride 2, padding 1, GELU after) over
/// `[in_ch][freq][time]` in channel-major layout, batched over `batch`
/// inputs of the same shape. Rows (im2col patches) are built in tiles of
/// at most `TILE_ROWS` rows that fit the cache, each tile is multiplied
/// with the packed conv projection in parallel over the tiles, and the
/// GELU runs over the product. The weights enter the projection once at
/// load; nothing is transposed per call. Output is
/// `[batch][out_ch][ceil(freq/2)][ceil(time/2)]`.
const TILE_ROWS: usize = 4096;
fn conv2d_gelu_batch(inputs: &[Vec<f32>], in_ch: usize, freq: usize, time: usize, conv: &Conv3x3, out_ch: usize) -> Result<Vec<Vec<f32>>, String> {
    let of = freq.div_ceil(2);
    let ot = time.div_ceil(2);
    let cols = in_ch * 9;
    let rows_per = of * ot;
    // One chunk at a time: the patch matrix of every chunk at once would
    // be hundreds of megabytes for a long recording (25 s of conv2 is
    // 20000 rows x 4320 floats). Tiles of rows go through the packed
    // projection in parallel inside `forward`.
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        let mut patches = vec![0.0f32; rows_per * cols];
        for fy in 0..of {
            for ty in 0..ot {
                let row = &mut patches[(fy * ot + ty) * cols..][..cols];
                for ic in 0..in_ch {
                    let src = ic * freq * time;
                    let base = ic * 9;
                    for kh in 0..3isize {
                        let iy = fy as isize * 2 + kh - 1;
                        if iy < 0 || iy as usize >= freq {
                            continue;
                        }
                        let src_row = src + iy as usize * time;
                        for kw in 0..3isize {
                            let ix = ty as isize * 2 + kw - 1;
                            if ix < 0 || ix as usize >= time {
                                continue;
                            }
                            row[base + kh as usize * 3 + kw as usize] = input[src_row + ix as usize];
                        }
                    }
                }
            }
        }
        let mut prod = vec![0.0f32; rows_per * out_ch];
        for tile_start in (0..rows_per).step_by(TILE_ROWS) {
            let tile_rows = TILE_ROWS.min(rows_per - tile_start);
            let tile_in = &patches[tile_start * cols..(tile_start + tile_rows) * cols];
            let tile_out = conv.proj.forward(tile_in)?;
            prod[tile_start * out_ch..(tile_start + tile_rows) * out_ch].copy_from_slice(&tile_out);
        }
        crate::cpu_elementwise::gelu(&mut prod);
        // [position][out] -> [out][freq][time]
        let mut one = vec![0.0f32; out_ch * of * ot];
        for oc in 0..out_ch {
            let dst = &mut one[oc * of * ot..(oc + 1) * of * ot];
            for pos in 0..rows_per {
                dst[pos] = prod[pos * out_ch + oc];
            }
        }
        out.push(one);
    }
    Ok(out)
}

impl Qwen3AsrEncoder {
    /// Encodes mel frames `[n_mels][frames]` (the layout of
    /// `fllm_audio::mel::qwen3_asr_features`, before the processor padding)
    /// into one embedding per tower position. Chunking, padding, positions
    /// and windows follow the upstream encoder exactly; a frame count of
    /// zero is an error, never an empty success.
    pub fn encode_mel(&self, mel: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        let flat = self.encode_mel_flat(mel)?;
        Ok(flat.chunks_exact(self.cfg.output_dim).map(<[f32]>::to_vec).collect())
    }

    /// [`Self::encode_mel`] without the row split (the server path reads the
    /// flat rows); `encode_audio_mel` splits once, with no clone of the rows.
    pub fn encode_mel_flat(&self, mel: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        self.encode_mel_flat_cancel(mel, None)
    }

    /// [`Self::encode_mel_flat`] with a per-request cancel flag: checked
    /// between chunks, convolutions and layers, so a client that has gone
    /// stops the tower promptly. The flag is a parameter, never tower
    /// state: the tower is shared (`Arc`), and a flag stored inside it
    /// would stop other requests too.
    pub fn encode_mel_flat_cancel(&self, mel: &[Vec<f32>], cancel: Option<&AtomicBool>) -> Result<Vec<f32>, String> {
        self.pool.install(|| self.encode_mel_flat_inner(mel, cancel))
    }

    fn encode_mel_flat_inner(&self, mel: &[Vec<f32>], cancel: Option<&AtomicBool>) -> Result<Vec<f32>, String> {
        if mel.len() != self.cfg.n_mels {
            return Err(format!("qwen3_asr mel has {} bins, the tower expects {}", mel.len(), self.cfg.n_mels));
        }
        let frames = mel.first().map_or(0, Vec::len);
        if frames == 0 || mel.iter().any(|r| r.len() != frames || r.iter().any(|v| !v.is_finite())) {
            return Err("qwen3_asr mel is empty or invalid".into());
        }
        let chunk = self.cfg.chunk_frames();
        let down = self.cfg.downsample_hidden;
        let freq = self.cfg.n_mels;
        let n_chunks = frames.div_ceil(chunk);
        // Every chunk runs padded to the full chunk length, exactly like the
        // upstream padded batch; the extra positions the padding creates in
        // the last chunk are dropped below by `output_len(take)`.
        let mut inputs: Vec<Vec<f32>> = Vec::with_capacity(n_chunks);
        let mut chunk_lens: Vec<usize> = Vec::with_capacity(n_chunks);
        let mut t0 = 0usize;
        while t0 < frames {
            let take = chunk.min(frames - t0);
            let mut input = vec![0.0f32; freq * chunk];
            for m in 0..freq {
                input[m * chunk..m * chunk + take].copy_from_slice(&mel[m][t0..t0 + take]);
            }
            inputs.push(input);
            chunk_lens.push(output_len(take));
            t0 += take;
            if cancelled(cancel) {
                return Err("cancelled".into());
            }
        }
        if cancelled(cancel) {
            return Err("cancelled".into());
        }
        let f1 = freq.div_ceil(2);
        let t1 = chunk.div_ceil(2);
        let c1 = {
            let timer = crate::asr::profile::span("conv1");
            let out = conv2d_gelu_batch(&inputs, 1, freq, chunk, &self.conv1, down)?;
            drop(timer);
            out
        };
        if cancelled(cancel) {
            return Err("cancelled".into());
        }
        let f2 = f1.div_ceil(2);
        let t2 = t1.div_ceil(2);
        let c2 = {
            let timer = crate::asr::profile::span("conv2");
            let out = conv2d_gelu_batch(&c1, down, f1, t1, &self.conv2, down)?;
            drop(timer);
            out
        };
        if cancelled(cancel) {
            return Err("cancelled".into());
        }
        let f3 = f2.div_ceil(2);
        let t3 = t2.div_ceil(2);
        let c3 = {
            let timer = crate::asr::profile::span("conv3");
            let out = conv2d_gelu_batch(&c2, down, f2, t2, &self.conv3, down)?;
            drop(timer);
            out
        };
        if cancelled(cancel) {
            return Err("cancelled".into());
        }
        // Rows [time][down*f3] per chunk (channel-major then frequency, the
        // upstream `permute(0,3,1,2).view(t, c*f)` order), kept to the valid
        // positions of each chunk.
        let cols = down * f3;
        let d = self.cfg.d_model;
        let mut rows: Vec<f32> = Vec::new();
        for (b, chunk_out) in c3.iter().enumerate() {
            let valid = chunk_lens[b];
            if valid > t3 {
                return Err("qwen3_asr conv output shorter than the length formula".into());
            }
            let base = rows.len();
            rows.resize(base + valid * cols, 0.0);
            for ty in 0..valid {
                for ic in 0..down {
                    let dst = base + ty * cols + ic * f3;
                    let chan_base = ic * f3 * t3;
                    for fy in 0..f3 {
                        rows[dst + fy] = chunk_out[chan_base + fy * t3 + ty];
                    }
                }
            }
        }
        let timer = crate::asr::profile::span("conv_out");
        let mut stream = self.conv_out.forward(&rows)?;
        drop(timer);
        // The sinusoidal row of a chunk restarts at every chunk; the table
        // was built once at load.
        let mut offset = 0usize;
        for &valid in &chunk_lens {
            let pos = &self.positions[..valid * d];
            for j in 0..valid * d {
                stream[offset + j] += pos[j];
            }
            offset += valid * d;
        }
        let total = stream.len() / d;
        if total == 0 {
            return Err("qwen3_asr produced no positions".into());
        }
        let mut hidden = self.transformer_windows(stream, &chunk_lens, cancel)?;
        self.ln_post.apply(&mut hidden);
        let timer = crate::asr::profile::span("projector");
        let mut mid = self.proj1.forward(&hidden)?;
        crate::cpu_elementwise::gelu(&mut mid);
        let out = self.proj2.forward(&mid)?;
        drop(timer);
        if out.iter().any(|v| !v.is_finite()) {
            return Err("non-finite qwen3_asr projection".into());
        }
        // Embedding dump for parity checks against a reference tower
        // (FLLM_ASR_EMB_DUMP=/path/file.bin): raw f32 rows, one file per run.
        if let Ok(path) = std::env::var("FLLM_ASR_EMB_DUMP") {
            if !path.is_empty() {
                let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(&path, bytes);
            }
        }
        Ok(out)
    }

    /// The transformer layers with the upstream window mask: windows are
    /// `window_positions` long over the concatenated stream of every chunk.
    fn transformer_windows(&self, stream: Vec<f32>, chunk_lens: &[usize], cancel: Option<&AtomicBool>) -> Result<Vec<f32>, String> {
        let d = self.cfg.d_model;
        let heads = self.cfg.heads;
        let window = self.cfg.window_positions();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        let total: usize = chunk_lens.iter().sum();
        while start < total {
            let take = window.min(total - start);
            spans.push((start, take));
            start += take;
        }
        let mut x = stream;
        for layer in &self.layers {
            if cancelled(cancel) {
                return Err("cancelled".into());
            }
            let timer = crate::asr::profile::span("attention");
            let mut n = x.clone();
            layer.ln1.apply(&mut n);
            let parts = Linear::forward_group(&[&layer.q, &layer.k, &layer.v], &n)?;
            let (q, k, v) = (&parts[0], &parts[1], &parts[2]);
            let mut a = vec![0.0f32; x.len()];
            windows_attention_into(&mut a, q, k, v, d, heads, &spans);
            compute::add(&mut x, &layer.out.forward(&a)?);
            drop(timer);
            let timer = crate::asr::profile::span("mlp");
            let mut n = x.clone();
            layer.ln2.apply(&mut n);
            let mut fc1 = layer.fc1.forward(&n)?;
            crate::cpu_elementwise::gelu(&mut fc1);
            compute::add(&mut x, &layer.fc2.forward(&fc1)?);
            drop(timer);
        }
        Ok(x)
    }

    /// Embeddings of mel frames `[n_mels][frames]`; the `MultimodalEncoder`
    /// audio entry point. The flat rows are split once, with no clone.
    pub fn encode_audio_mel(&self, mel: &[Vec<f32>]) -> Result<EncodedMedia, String> {
        let flat = self.encode_mel_flat(mel)?;
        let frames = mel.first().map_or(0, Vec::len);
        let rows = flat.len() / self.cfg.output_dim;
        let embeddings: Vec<Vec<f32>> = flat.chunks_exact(self.cfg.output_dim).map(<[f32]>::to_vec).collect();
        let mut media = EncodedMedia::new(embeddings, [rows, 1, 1], MediaKind::Audio);
        media.audio_frames = frames;
        Ok(media)
    }
}

/// Attention of every window of one layer into `out`: heads x windows run
/// in parallel, each with the single-threaded kernels (`matmul_serial`,
/// vector exp), so the outer parallel loop is the only one. Scores are one
/// matrix product per head and window; the softmax rows are serial.
fn windows_attention_into(out: &mut [f32], q: &[f32], k: &[f32], v: &[f32], hidden: usize, heads: usize, spans: &[(usize, usize)]) {
    let dim = hidden / heads;
    let scale = (dim as f32).sqrt().recip();
    // (window index, head) jobs over disjoint out slices: (row, head slice).
    let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(spans.len() * heads);
    for (wi, &(start, len)) in spans.iter().enumerate() {
        for h in 0..heads {
            jobs.push((wi, h));
            let _ = (start, len);
        }
    }
    // `out` rows are addressed by (window start + row); disjoint windows x
    // heads write disjoint slices, so parallel chunks over jobs are unsafe
    // to split by hand: use rayon over the job list with an indexed
    // splitter on the flat output through `par_chunks_mut` per window is
    // not possible across windows. Instead each job writes its head slice
    // of its window rows through a shared slice with disjoint ranges
    // checked by construction (rayon `join` tree over jobs).
    struct AttnCtx<'a> {
        spans: &'a [(usize, usize)],
        q: &'a [f32],
        k: &'a [f32],
        v: &'a [f32],
        hidden: usize,
        dim: usize,
        scale: f32,
    }
    fn run(jobs: &[(usize, usize)], ctx: &AttnCtx<'_>, out: &mut [f32]) {
        let (spans, q, k, v, hidden, dim, scale) = (ctx.spans, ctx.q, ctx.k, ctx.v, ctx.hidden, ctx.dim, ctx.scale);
        if jobs.len() <= 1 {
            for &(wi, h) in jobs {
                let (start, len) = spans[wi];
                let off = h * dim;
                let mut qh = vec![0.0f32; len * dim];
                let mut kh = vec![0.0f32; len * dim];
                let mut vh = vec![0.0f32; len * dim];
                for j in 0..len {
                    qh[j * dim..(j + 1) * dim].copy_from_slice(&q[(start + j) * hidden + off..(start + j) * hidden + off + dim]);
                    kh[j * dim..(j + 1) * dim].copy_from_slice(&k[(start + j) * hidden + off..(start + j) * hidden + off + dim]);
                    vh[j * dim..(j + 1) * dim].copy_from_slice(&v[(start + j) * hidden + off..(start + j) * hidden + off + dim]);
                }
                // scores = qh [len, dim] x kh^T [dim, len]: transpose kh
                // into [dim, len] rows for the [m,k]x[k,n] kernel. (The
                // pre-parallel code did this transpose; dropping it
                // computed qh * kh as if kh were already transposed.)
                let mut kh_t = vec![0.0f32; dim * len];
                for r in 0..len {
                    for c in 0..dim {
                        kh_t[c * len + r] = kh[r * dim + c];
                    }
                }
                let mut scores = crate::cpu_float::matmul_serial(&qh, &kh_t, len, dim, len);
                for s in &mut scores {
                    *s *= scale;
                }
                for row in scores.chunks_exact_mut(len) {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum = crate::cpu_elementwise::exp_shifted(row, max);
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    for s2 in row.iter_mut() {
                        *s2 *= inv;
                    }
                }
                let weighted = crate::cpu_float::matmul_serial(&scores, &vh, len, len, dim);
                for j in 0..len {
                    out[(start + j) * hidden + off..(start + j) * hidden + off + dim].copy_from_slice(&weighted[j * dim..(j + 1) * dim]);
                }
            }
            return;
        }
        let mid = jobs.len() / 2;
        let (left, right) = jobs.split_at(mid);
        // SAFETY of the split: jobs in `left` and `right` touch disjoint
        // (window slice, head sub-slice) ranges of `out` by construction:
        // distinct windows own disjoint row ranges, distinct heads own
        // disjoint column ranges. The pointer travels as a usize so both
        // closures can rebuild the slice without sharing a raw pointer.
        let ptr = out.as_mut_ptr() as usize;
        let len_out = out.len();
        rayon::join(
            || run(left, ctx, unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, len_out) }),
            || run(right, ctx, unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, len_out) }),
        );
    }
    run(&jobs, &AttnCtx { spans, q, k, v, hidden, dim, scale }, out);
}


impl MultimodalEncoder for Qwen3AsrEncoder {
    fn family(&self) -> &'static str {
        "qwen3_asr"
    }
    fn output_hidden(&self) -> usize {
        self.cfg.output_dim
    }
    fn marker(&self, kind: MediaKind) -> Option<&str> {
        match kind {
            // The shipped chat template renders one
            // `<|audio_start|><|audio_pad|><|audio_end|>` triple per audio
            // part; the whole triple is the marker the pipeline replaces.
            MediaKind::Audio => Some("<|audio_start|><|audio_pad|><|audio_end|>"),
            _ => None,
        }
    }
    fn expand(&self, media: &EncodedMedia) -> String {
        "<|audio_pad|>".repeat(media.embeddings.len())
    }
    fn token_id(&self, kind: MediaKind) -> Option<i64> {
        (kind == MediaKind::Audio).then_some(self.cfg.audio_token)
    }
    fn as_qwen3_asr(&self) -> Option<&Qwen3AsrEncoder> {
        Some(self)
    }
    fn encode_image(&self, _bytes: &[u8]) -> Result<EncodedMedia, String> {
        Err("qwen3_asr is an audio model; images are not accepted".into())
    }
    fn encode_audio(&self, _bytes: &[u8]) -> Result<EncodedMedia, String> {
        Err("qwen3_asr encodes mel frames; decode the audio file first (see asr::decode_audio)".into())
    }
    fn mrope_layout(&self) -> bool {
        true
    }
    fn positions(&self, total: usize, spans: &[(usize, [usize; 3], &EncodedMedia)]) -> Result<Option<MropePositions>, String> {
        if spans.is_empty() {
            return Ok(None);
        }
        // The upstream rule: audio placeholders count as flat positions on
        // every axis (time steps of one), so the whole run advances like
        // text. `qwen_positions` with grid [t,1,1] raises the time axis by
        // one per placeholder and resumes text after the maximum, which is
        // the placeholder count: exactly the sequential rule.
        let mut ms: Vec<MediaSpan> = Vec::with_capacity(spans.len());
        for &(start, grid, _) in spans {
            let [t, h, w] = grid;
            if h != 1 || w != 1 || t == 0 {
                return Err("qwen3_asr media span is not a flat audio run".into());
            }
            ms.push(MediaSpan { start, grid: [t, 1, 1], time_interval: 1.0 });
        }
        crate::vision::mrope::qwen_positions(total, &ms).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_len_matches_upstream_formula() {
        // (len, expected): three (x-1)//2+1 stages over the whole length,
        // the conv rule current transformers `_post_cnn_length` follows.
        for (len, want) in [(1usize, 1usize), (2, 1), (3, 1), (4, 1), (5, 1), (8, 1), (9, 2), (16, 2), (17, 3), (32, 4), (33, 5), (99, 13), (100, 13), (101, 13), (108, 14), (199, 25), (200, 25), (300, 38)] {
            assert_eq!(output_len(len), want, "len {len}");
        }
    }

    #[test]
    fn sinusoidal_table_shape_and_values() {
        let p = sinusoidal_positions(3, 4);
        assert_eq!(p.len(), 12);
        // t=0: sin = 0, cos = 1
        assert_eq!(&p[0..4], &[0.0, 0.0, 1.0, 1.0]);
        // t=1, channels 4: w = [1, 10000^(-1)] -> sin(1), sin(0.0001), cos(1), cos(0.0001)
        assert!((p[4] - 1.0f64.sin() as f32).abs() < 1e-6);
        assert!((p[6] - 1.0f64.cos() as f32).abs() < 1e-6);
    }


    #[test]
    fn batched_convs_match_the_scalar_conv() {
        // One chunk by hand: a 1-channel 5x6 input, 2 output channels.
        let input = vec![(0..30).map(|i| (i as f32 - 15.0) / 7.0).collect::<Vec<f32>>()];
        let weight: Vec<f32> = (0..2 * 9).map(|i| ((i * 13 % 17) as f32 - 8.0) / 5.0).collect();
        let bias = vec![0.25f32, -0.5];
        let conv = make_conv(weight.clone(), bias.clone(), 2, 1).unwrap();
        let got = conv2d_gelu_batch(&input, 1, 5, 6, &conv, 2).unwrap();
        // Scalar reference over the same layout.
        let (of, ot) = (3usize, 3usize);
        for oc in 0..2 {
            for fy in 0..of {
                for ty in 0..ot {
                    let mut sum = bias[oc];
                    for kh in 0..3isize {
                        let iy = fy as isize * 2 + kh - 1;
                        if iy < 0 || iy as usize >= 5 { continue; }
                        for kw in 0..3isize {
                            let ix = ty as isize * 2 + kw - 1;
                            if ix < 0 || ix as usize >= 6 { continue; }
                            sum += input[0][iy as usize * 6 + ix as usize] * weight[oc * 9 + kh as usize * 3 + kw as usize];
                        }
                    }
                    let want = crate::compute::gelu(sum);
                    let have = got[0][oc * of * ot + fy * ot + ty];
                    assert!((have - want).abs() < 1e-5, "oc {oc} fy {fy} ty {ty}: {have} vs {want}");
                }
            }
        }
    }

    #[test]
    fn windows_attention_matches_the_scalar_reference() {
        // Two windows, two heads, hand-checked against the definition:
        // softmax(qh kh^T / sqrt(dim)) vh per head and window.
        let (hidden, heads) = (4usize, 2usize);
        let dim = hidden / heads;
        let total = 6usize;
        let q: Vec<f32> = (0..total * hidden).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.13).collect();
        let k: Vec<f32> = (0..total * hidden).map(|i| ((i * 5 % 9) as f32 - 4.0) * 0.17).collect();
        let v: Vec<f32> = (0..total * hidden).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.19).collect();
        let spans = [(0usize, 4usize), (4, 2)];
        let mut out = vec![0.0f32; total * hidden];
        windows_attention_into(&mut out, &q, &k, &v, hidden, heads, &spans);
        let scale = (dim as f32).sqrt().recip();
        for &(start, len) in &spans {
            for h in 0..heads {
                let off = h * dim;
                for i in 0..len {
                    let mut scores = vec![0.0f32; len];
                    for j in 0..len {
                        let mut s = 0.0f32;
                        for d in 0..dim {
                            s += q[(start + i) * hidden + off + d] * k[(start + j) * hidden + off + d];
                        }
                        scores[j] = s * scale;
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..dim {
                        let want: f32 = (0..len).map(|j| exps[j] / sum * v[(start + j) * hidden + off + d]).sum();
                        let have = out[(start + i) * hidden + off + d];
                        assert!((have - want).abs() < 1e-5, "start {start} head {h} row {i} d {d}: {have} vs {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn conv_dims_read_both_stored_layouts() {
        assert_eq!(conv_dims(&Tensor { shape: vec![3, 3, 1, 480], data: vec![] }), Some((480, 1)));
        assert_eq!(conv_dims(&Tensor { shape: vec![9, 480], data: vec![] }), Some((480, 1)));
        assert_eq!(conv_dims(&Tensor { shape: vec![7, 7], data: vec![] }), None);
    }

    #[test]
    fn config_from_checkpoint_reads_the_real_fields() {
        let audio = serde_json::json!({"d_model": 896, "encoder_layers": 18, "encoder_attention_heads": 14,
            "encoder_ffn_dim": 3584, "num_mel_bins": 128, "downsample_hidden_size": 480, "output_dim": 1024,
            "n_window": 50, "n_window_infer": 800, "max_source_positions": 1500});
        let tokens = serde_json::json!({"audio_start_token_id": 151669, "audio_end_token_id": 151670, "audio_token_id": 151676});
        let cfg = Qwen3AsrConfig::from_checkpoint(&audio, &tokens).unwrap();
        assert_eq!(cfg.conv_out_cols(), 480 * 16);
        assert_eq!(cfg.full_chunk_positions(), 13);
        assert_eq!(cfg.window_positions(), 104);
    }
}
