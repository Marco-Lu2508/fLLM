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
use rayon::prelude::*;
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
/// stride-2 stages, each `ceil((ceil(x/2))/2)`... per stage `x -> (x-1)//2 + 1`
/// (zero stays zero). The QwenLM reference's
/// `_get_feat_extract_output_lengths` writes the same three stages for the
/// remainder but adds one extra position whenever a full 100-frame block is
/// followed by a tail (`101 -> 14` where the convs produce 13); current
/// transformers (`_post_cnn_length`) follows the convs. This implementation
/// follows the convs, which is also what the padded-batch path emits: for a
/// remainder chunk the extra position would be a padding row that the valid
/// mask drops.
pub fn output_len(len: usize) -> usize {
    // Three conv stages over the whole length: each stage maps
    // `x -> (x - 1) / 2 + 1` (zero stays zero), which is `ceil(x / 2)` for
    // `x > 0`. For the chunk lengths the encoder passes (`take <= 100`) this
    // is the remainder rule; for longer inputs it follows the convs, which
    // is also what the padded-batch path emits (a full block followed by a
    // tail leaves no extra padding row: `101 -> 13`).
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

struct Convs {
    // [out][in][3][3] flattened, row-major in the checkpoint order.
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

pub struct Qwen3AsrEncoder {
    pub cfg: Qwen3AsrConfig,
    convs: Convs,
    conv_out: Linear,
    layers: Vec<AsrLayer>,
    ln_post: LayerNorm,
    proj1: Linear,
    proj2: Linear,
    /// Stored sinusoidal table (mmproj) or `None` (computed per chunk).
    positions: Option<Vec<f32>>,
}

fn load_conv(mapping: &MappedGguf, base: &str, out_ch: usize, in_ch: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    let w = Tensor::load(mapping, &format!("{base}.weight"))?;
    // The converter flattens rank>=3 tensors to [rest, out] (GGUF order:
    // dims reversed, storage row-major over the flattened checkpoint layout
    // [out][in][kh][kw] read backwards). A raw mmproj keeps [3, 3, in, out].
    // Both describe the same flat order; normalize by element count.
    let want = out_ch * in_ch * 9;
    if w.data.len() != want {
        return Err(format!("invalid conv size for {base}: {} elements, expected {want}", w.data.len()));
    }
    let flat = if w.shape == [3, 3, in_ch, out_ch] {
        // GGUF flat index: ((kh*3 + kw)*in_ch + ic)*out_ch + oc.
        let mut f = vec![0.0f32; want];
        for oc in 0..out_ch {
            for ic in 0..in_ch {
                for kh in 0..3 {
                    for kw in 0..3 {
                        let gguf_idx = ((kh * 3 + kw) * in_ch + ic) * out_ch + oc;
                        f[((oc * in_ch + ic) * 3 + kh) * 3 + kw] = w.data[gguf_idx];
                    }
                }
            }
        }
        f
    } else if w.shape == [in_ch * 9, out_ch] {
        // Converter layout `[rest, out]` with the checkpoint payload copied
        // verbatim: flat index `(oc * in_ch + ic) * 9 + kh * 3 + kw` over
        // `[out][in][kh][kw]`, which is already the order `conv2d_gelu`
        // reads, so the data passes through unchanged.
        w.data.clone()
    } else {
        return Err(format!("invalid conv shape for {base}: {:?}, expected [3, 3, {in_ch}, {out_ch}] or [{}, {out_ch}]", w.shape, in_ch * 9));
    };
    let b = Tensor::load(mapping, &format!("{base}.bias"))?;
    if b.shape != [out_ch] {
        return Err(format!("invalid conv bias shape for {base}"));
    }
    Ok((flat, b.data))
}

struct TowerParts {
    convs: Convs,
    conv_out: Linear,
    layers: Vec<AsrLayer>,
    ln_post: LayerNorm,
    proj1: Linear,
    proj2: Linear,
    positions: Option<Vec<f32>>,
}

impl Qwen3AsrEncoder {
    fn finish(cfg: Qwen3AsrConfig, parts: TowerParts, device: &str) -> Result<Self, String> {
        let mut enc = Qwen3AsrEncoder {
            cfg,
            convs: parts.convs,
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
    pub fn load(mapping: &MappedGguf, config: &Value, _threads: usize, device: &str) -> Result<Self, String> {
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
        Self::finish(cfg, TowerParts { convs: Convs { w1, b1, w2, b2, w3, b3 }, conv_out, layers, ln_post, proj1, proj2, positions: None }, device)
    }

    /// Builds the tower from a llama.cpp mmproj GGUF for this model
    /// (`ggml-org/Qwen3-ASR-*-GGUF`, `mmproj-Qwen3-ASR-*-BF16.gguf` / `Q8_0`).
    /// Tensor names follow the clip audio layout; the dimensions come from the
    /// `clip.audio.*` metadata. The token ids are those of the text model file
    /// (they are not stored in the mmproj).
    pub fn load_mmproj(path: &str, _threads: usize, device: &str, audio_token: i64, audio_start_token: i64, audio_end_token: i64) -> Result<Self, String> {
        let mapping = MappedGguf::open(path).map_err(|e| e.to_string())?;
        let mapping = &mapping;
        let meta = &mapping.index().metadata;
        let u = |key: &str| -> Result<usize, String> {
            meta.get(key).and_then(Value::as_u64).map(|n| n as usize).filter(|&n| n > 0).ok_or_else(|| format!("mmproj has no usable {key}"))
        };
        if meta.get("clip.projector_type").and_then(Value::as_str) != Some("qwen3a") {
            return Err(format!("not a Qwen3-ASR mmproj file: clip.projector_type is {:?}, expected \"qwen3a\"", meta.get("clip.projector_type")));
        }
        let cfg = Qwen3AsrConfig {
            d_model: u("clip.audio.embedding_length")?,
            layers: u("clip.audio.block_count")?,
            heads: u("clip.audio.attention.head_count")?,
            ffn: u("clip.audio.feed_forward_length")?,
            n_mels: u("clip.audio.num_mel_bins")?,
            downsample_hidden: 480,
            output_dim: u("clip.audio.projection_dim")?,
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 1500,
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
        let table = Tensor::load(mapping, "a.position_embd.weight")?;
        if table.shape != [d, cfg.max_source_positions] {
            return Err(format!("invalid mmproj position table shape {:?}", table.shape));
        }
        // GGUF [d, T] row-major in memory order: entry (channel, t) at t*d + channel.
        Self::finish(cfg, TowerParts { convs: Convs { w1, b1, w2, b2, w3, b3 }, conv_out, layers, ln_post, proj1, proj2, positions: Some(table.data) }, device)
    }
}

fn load_linear(mapping: &MappedGguf, base: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    // No fast-CPU fast path: it quantizes activations (Q8), which is the
    // vision towers' speed/accuracy trade. The audio tower keeps the plain
    // F32 reference path so its outputs track the upstream model to rounding.
    Linear::load(mapping, base, rows, cols)
}

fn load_norm(mapping: &MappedGguf, base: &str, hidden: usize) -> Result<LayerNorm, String> {
    LayerNorm::load(mapping, base, hidden, 1e-5)
}

/// One 2D conv (kernel 3, stride 2, padding 1, GELU after) over
/// `[in_ch][freq][time]` in channel-major layout. Output is
/// `[out_ch][ceil(freq/2)][ceil(time/2)]`.
fn conv2d_gelu(input: &[f32], in_ch: usize, freq: usize, time: usize, weight: &[f32], bias: &[f32], out_ch: usize) -> Vec<f32> {
    let of = freq.div_ceil(2);
    let ot = time.div_ceil(2);
    let mut out = vec![0.0f32; out_ch * of * ot];
    let stride_time = ot;
    out.par_chunks_mut(of * ot).enumerate().for_each(|(oc, dst)| {
        let b = bias[oc];
        let w_base = oc * in_ch * 9;
        for fy in 0..of {
            for ty in 0..ot {
                let iy0 = fy * 2;
                let ix0 = ty * 2;
                let mut sum = b;
                for ic in 0..in_ch {
                    let src = ic * freq * time;
                    let wb = w_base + ic * 9;
                    for kh in 0..3isize {
                        let iy = iy0 as isize + kh - 1;
                        if iy < 0 || iy as usize >= freq {
                            continue;
                        }
                        let row = src + iy as usize * time;
                        for kw in 0..3isize {
                            let ix = ix0 as isize + kw - 1;
                            if ix < 0 || ix as usize >= time {
                                continue;
                            }
                            sum += input[row + ix as usize] * weight[wb + (kh as usize) * 3 + kw as usize];
                        }
                    }
                }
                dst[fy * stride_time + ty] = compute::gelu(sum);
            }
        }
        let _ = stride_time;
    });
    out
}

impl Qwen3AsrEncoder {
    /// Encodes mel frames `[n_mels][frames]` (the layout of
    /// `fllm_audio::mel::qwen3_asr_features`, before the processor padding)
    /// into one embedding per tower position. Chunking, padding, positions
    /// and windows follow the upstream encoder exactly; a frame count of zero
    /// is an error, never an empty success.
    pub fn encode_mel(&self, mel: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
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
        let mut stream: Vec<f32> = Vec::new();
        let mut chunk_lens: Vec<usize> = Vec::new();
        let mut t0 = 0usize;
        while t0 < frames {
            let take = chunk.min(frames - t0);
            // The convs run on the zero-padded full chunk, exactly like the
            // upstream padded batch: the last valid position of a remainder
            // chunk depends on it (its receptive field extends past the true
            // end, where padding zeros sit instead of the conv's own edge).
            // The extra positions the padding creates are dropped below by
            // `output_len(take)`.
            let mut input = vec![0.0f32; freq * chunk];
            for m in 0..freq {
                input[m * chunk..m * chunk + take].copy_from_slice(&mel[m][t0..t0 + take]);
            }
            let c1 = conv2d_gelu(&input, 1, freq, chunk, &self.convs.w1, &self.convs.b1, down);
            let f1 = freq.div_ceil(2);
            let t1 = chunk.div_ceil(2);
            let c2 = conv2d_gelu(&c1, down, f1, t1, &self.convs.w2, &self.convs.b2, down);
            let f2 = f1.div_ceil(2);
            let t2 = t1.div_ceil(2);
            let c3 = conv2d_gelu(&c2, down, f2, t2, &self.convs.w3, &self.convs.b3, down);
            let f3 = f2.div_ceil(2);
            let t3 = t2.div_ceil(2);
            // Valid positions of this chunk, in [time][channel][freq] order.
            let valid = output_len(take);
            if valid > t3 {
                return Err("qwen3_asr conv output shorter than the length formula".into());
            }
            // Flatten [down][f3][t3] -> rows [t][down*f3]: one row per time
            // step, entries ordered channel-major then frequency (the
            // upstream `permute(0,3,1,2).view(t, c*f)` order).
            let cols = down * f3;
            let mut rows = vec![0.0f32; t3 * cols];
            for ty in 0..t3 {
                for ic in 0..down {
                    let dst = ty * cols + ic * f3;
                    let chan_base = ic * f3 * t3;
                    for fy in 0..f3 {
                        rows[dst + fy] = c3[chan_base + fy * t3 + ty];
                    }
                }
            }
            let projected = self.conv_out.forward(&rows)?;
            let base = stream.len() / self.cfg.d_model;
            let _ = base;
            // Add the chunk-local sinusoidal positions, then keep `valid` rows.
            let pos = self.positions_for(valid);
            let mut kept = projected;
            kept.truncate(valid * self.cfg.d_model);
            compute::add(&mut kept, &pos);
            stream.extend_from_slice(&kept);
            chunk_lens.push(valid);
            t0 += take;
        }
        let total = stream.len() / self.cfg.d_model;
        if total == 0 {
            return Err("qwen3_asr produced no positions".into());
        }
        let mut hidden = self.transformer_windows(stream, &chunk_lens)?;
        self.ln_post.apply(&mut hidden);
        let mut mid = self.proj1.forward(&hidden)?;
        mid.par_iter_mut().for_each(|v| *v = compute::gelu(*v));
        let out = self.proj2.forward(&mid)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err("non-finite qwen3_asr projection".into());
        }
        Ok(out.chunks_exact(self.cfg.output_dim).map(<[f32]>::to_vec).collect())
    }

    fn positions_for(&self, length: usize) -> Vec<f32> {
        match &self.positions {
            Some(table) => {
                let d = self.cfg.d_model;
                let mut out = vec![0.0f32; length * d];
                for t in 0..length {
                    out[t * d..(t + 1) * d].copy_from_slice(&table[t * d..(t + 1) * d]);
                }
                out
            }
            None => sinusoidal_positions(length, self.cfg.d_model),
        }
    }

    /// The transformer layers with the upstream window mask: windows never
    /// cross a chunk boundary and are `window_positions` long inside a chunk.
    fn transformer_windows(&self, stream: Vec<f32>, chunk_lens: &[usize]) -> Result<Vec<f32>, String> {
        let d = self.cfg.d_model;
        let heads = self.cfg.heads;
        let window = self.cfg.window_positions();
        // Upstream windows (`get_audio_cu_seqlens`): the sample's whole
        // post-CNN length is cut every `window` positions, where `window`
        // is the padded chunk length times `n_window_infer / chunk_frames`
        // (104 for the shipped config). Chunk boundaries do not restart
        // windows; a remainder below one window is its own last window.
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
            let mut n = x.clone();
            layer.ln1.apply(&mut n);
            let q = layer.q.forward(&n)?;
            let k = layer.k.forward(&n)?;
            let v = layer.v.forward(&n)?;
            let mut a = vec![0.0f32; x.len()];
            for &(s, len) in &spans {
                let part = window_attention(&q, &k, &v, d, heads, s, len);
                a[s * d..(s + len) * d].copy_from_slice(&part);
            }
            compute::add(&mut x, &layer.out.forward(&a)?);
            let mut n = x.clone();
            layer.ln2.apply(&mut n);
            let mut fc1 = layer.fc1.forward(&n)?;
            fc1.par_iter_mut().for_each(|v| *v = compute::gelu(*v));
            compute::add(&mut x, &layer.fc2.forward(&fc1)?);
        }
        Ok(x)
    }

    /// Embeddings of mel frames `[n_mels][frames]`; the `MultimodalEncoder`
    /// audio entry point.
    pub fn encode_audio_mel(&self, mel: &[Vec<f32>]) -> Result<EncodedMedia, String> {
        let embeddings = self.encode_mel(mel)?;
        let frames = mel.first().map_or(0, Vec::len);
        let mut media = EncodedMedia::new(embeddings.clone(), [embeddings.len(), 1, 1], MediaKind::Audio);
        media.audio_frames = frames;
        Ok(media)
    }
}

/// Bidirectional attention of one window (rows `start..start+len` of q/k/v).
fn window_attention(q: &[f32], k: &[f32], v: &[f32], hidden: usize, heads: usize, start: usize, len: usize) -> Vec<f32> {
    let dim = hidden / heads;
    let scale = (dim as f32).sqrt().recip();
    let mut out = vec![0.0f32; len * hidden];
    out.par_chunks_mut(hidden).enumerate().for_each(|(i, row)| {
        let gi = start + i;
        for h in 0..heads {
            let offset = h * dim;
            let mut scores = vec![0.0f32; len];
            for (j, s) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for dd in 0..dim {
                    dot += q[gi * hidden + offset + dd] * k[(start + j) * hidden + offset + dd];
                }
                *s = dot * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            for j in 0..len {
                let w = scores[j] / sum;
                if w == 0.0 {
                    continue;
                }
                for dd in 0..dim {
                    row[offset + dd] += w * v[(start + j) * hidden + offset + dd];
                }
            }
        }
    });
    out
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
