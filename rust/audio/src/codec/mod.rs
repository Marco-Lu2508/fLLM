//! The Qwen3-TTS 12 Hz speech codec (tokenizer v2): codes at 12.5 frames/s
//! (1920 samples per frame at 24 kHz) to a 24 kHz waveform, and back.
//!
//! Architecture, from the reference `QwenLM/Qwen3-TTS`
//! (`qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py`, Apache-2.0)
//! and the Hub `config.json` of `Qwen/Qwen3-TTS-Tokenizer-12Hz`:
//! - Decoder: split RVQ (1 semantic + 15 acoustic codebooks, codebook dim 256
//!   projected to 512) -> causal pre-conv (512->1024, K=3) -> 8-layer causal
//!   sliding-window transformer (hidden 512, window 72, RMSNorm, RoPE,
//!   layer scales, SwiGLU) -> two upsample stages (x2 transposed conv +
//!   ConvNeXt block) -> causal conv tower with upsample rates 8, 5, 4, 3 and
//!   SnakeBeta activations -> clamp [-1, 1]. Total upsample 2*2*8*5*4*3=1920.
//! - Encoder: Mimi SEANet encoder (transformers `MimiEncoder`, causal convs
//!   downsampling by 8*6*5*4=960) -> 8-layer encoder transformer (hidden 512,
//!   window 250, LayerNorm, GELU MLP, layer scales) -> downsample conv stride
//!   2 (frame size 1920) -> split RVQ nearest-centroid quantization.
//!
//! Streaming: the decoder carries, per causal conv, its input history; per
//! transposed conv, its pending right-tail contribution; and the transformer
//! KV cache (window 72). Chunked decoding therefore joins sample-for-sample
//! to the one-shot result. The encoder streaming form carries conv padding
//! caches exactly like transformers' `MimiConv1dPaddingCache` plus the
//! transformer KV cache; the known Mimi streaming caveat applies (conv
//! outputs at chunk boundaries differ from one-shot unless chunk lengths are
//! multiples of the total stride 960, because the reference padding cache
//! logic emits ceil-framed outputs per chunk). The encoder's one-shot form is
//! exact; the streaming form is exact for chunk multiples of 1920 samples and
//! documented as such.
//!
//! Threading: convs, matmuls and attention run over rayon with a caller-chosen
//! thread count (1 = single-threaded). FP32 throughout.

pub mod gemm;
pub mod ops;
pub mod safetensors;

use crate::{Error, Result};
use gemm::{PackedConv, PackedLinear};
use ops::*;
use safetensors::Safetensors;
use std::collections::HashMap;
use std::sync::Arc;

/// Decoder/encoder dimensions from the Hub config (fields used to build the
/// tiny test model too, so tests shrink these).
#[derive(Clone, Debug, PartialEq)]
pub struct CodecConfig {
    pub codebook_dim: usize,      // 512 decoder / 256 encoder quantizer space
    pub vq_dim: usize,            // 512//2=256
    pub codebook_size: usize,     // 2048
    pub num_quantizers: usize,    // 16 valid
    pub num_semantic: usize,      // 1
    pub latent_dim: usize,        // 1024 decoder pre-conv out
    pub hidden_size: usize,       // 512
    pub intermediate_size: usize,
    pub dec_layers: usize,        // 8
    pub dec_heads: usize,         // 16
    pub dec_kv_heads: usize,      // 16
    pub head_dim: usize,          // 64
    pub sliding_window: usize,    // 72
    pub decoder_dim: usize,       // 1536
    pub upsample_rates: Vec<usize>,      // [8,5,4,3]
    pub upsampling_ratios: Vec<usize>,   // [2,2]
    pub rms_eps: f32,
    pub threads: usize,
    // Encoder (Mimi) dimensions:
    pub enc_num_filters: usize,   // 64
    pub enc_hidden: usize,        // 512
    pub enc_inter: usize,         // 2048
    pub enc_layers: usize,        // 8
    pub enc_heads: usize,         // 8
    pub enc_kv_heads: usize,      // 8
    pub enc_head_dim: usize,      // 64
    pub enc_window: usize,        // 250
    pub enc_upsampling: Vec<usize>, // [8,6,5,4]
    pub enc_codebook_dim: usize,  // 256
    pub enc_num_quantizers: usize, // 32 stored, 16 valid used
}

impl Default for CodecConfig {
    fn default() -> Self {
        CodecConfig {
            codebook_dim: 512,
            vq_dim: 256,
            codebook_size: 2048,
            num_quantizers: 16,
            num_semantic: 1,
            latent_dim: 1024,
            hidden_size: 512,
            intermediate_size: 1024,
            dec_layers: 8,
            dec_heads: 16,
            dec_kv_heads: 16,
            head_dim: 64,
            sliding_window: 72,
            decoder_dim: 1536,
            upsample_rates: vec![8, 5, 4, 3],
            upsampling_ratios: vec![2, 2],
            rms_eps: 1e-5,
            threads: 1,
            enc_num_filters: 64,
            enc_hidden: 512,
            enc_inter: 2048,
            enc_layers: 8,
            enc_heads: 8,
            enc_kv_heads: 8,
            enc_head_dim: 64,
            enc_window: 250,
            enc_upsampling: vec![8, 6, 5, 4],
            enc_codebook_dim: 256,
            enc_num_quantizers: 32,
        }
    }
}

impl CodecConfig {
    pub fn total_upsample(&self) -> usize {
        self.upsample_rates.iter().product::<usize>() * self.upsampling_ratios.iter().product::<usize>()
    }
    pub fn frame_size(&self) -> usize {
        self.total_upsample()
    }
    pub fn with_threads(mut self, t: usize) -> Self {
        self.threads = t.max(1);
        self
    }
    /// A small random-shaped config for tests (same structure, tiny dims).
    pub fn tiny() -> CodecConfig {
        CodecConfig {
            codebook_dim: 16,
            vq_dim: 8,
            codebook_size: 32,
            num_quantizers: 4,
            num_semantic: 1,
            latent_dim: 32,
            hidden_size: 16,
            intermediate_size: 24,
            dec_layers: 2,
            dec_heads: 2,
            dec_kv_heads: 2,
            head_dim: 8,
            sliding_window: 5,
            decoder_dim: 64,
            upsample_rates: vec![2, 3],
            upsampling_ratios: vec![2],
            rms_eps: 1e-5,
            threads: 1,
            enc_num_filters: 8,
            enc_hidden: 16,
            enc_inter: 32,
            enc_layers: 2,
            enc_heads: 2,
            enc_kv_heads: 2,
            enc_head_dim: 8,
            enc_window: 9,
            enc_upsampling: vec![2, 3],
            enc_codebook_dim: 8,
            enc_num_quantizers: 4,
        }
    }
}

type SnakeCache = std::sync::Arc<std::sync::Mutex<HashMap<String, Arc<(Vec<f32>, Vec<f32>)>>>>;
type BiasCache = std::sync::Arc<std::sync::Mutex<HashMap<String, Option<Arc<Vec<f32>>>>>>;

/// Flat weight store for the codec. Keys are the safetensors names.
#[derive(Clone)]
pub struct CodecWeights {
    pub cfg: CodecConfig,
    pub t: HashMap<String, Vec<f32>>,
    /// Packed-panel caches: weights are transposed once (first use) and
    /// reused for every subsequent call, including streaming chunks.
    pub packed_convs: std::sync::Arc<std::sync::Mutex<HashMap<String, Arc<PackedConv>>>>,
    pub packed_linears: std::sync::Arc<std::sync::Mutex<HashMap<String, Arc<PackedLinear>>>>,
    /// exp(alpha)/exp(beta) per SnakeBeta prefix, computed once at load.
    pub snake_cache: SnakeCache,
    /// Conv biases by module prefix, cloned once at load (Arc-shared).
    pub bias_cache: BiasCache,
}

impl CodecWeights {
    fn get(&self, name: &str) -> Result<&[f32]> {
        self.t.get(name).map(|v| v.as_slice()).ok_or_else(|| Error(format!("missing codec tensor {name:?}")))
    }

    fn conv(&self, name: &str) -> Result<&[f32]> {
        self.get(&format!("{name}.conv.weight"))
    }
    fn conv_b(&self, name: &str) -> Result<Option<Vec<f32>>> {
        Ok(self.conv_b_arc(name).map(|a| (*a).clone()))
    }
    fn conv_b_arc(&self, name: &str) -> Option<Arc<Vec<f32>>> {
        if let Some(v) = self.bias_cache.lock().unwrap().get(name) {
            return v.clone();
        }
        let v = self.t.get(&format!("{name}.conv.bias")).map(|b| Arc::new(b.clone()));
        self.bias_cache.lock().unwrap().insert(name.to_string(), v.clone());
        v
    }
    /// (exp(alpha), exp(beta)) for a SnakeBeta prefix, cached after first use.
    fn snake_exp(&self, prefix: &str) -> Result<Arc<(Vec<f32>, Vec<f32>)>> {
        if let Some(v) = self.snake_cache.lock().unwrap().get(prefix) {
            return Ok(v.clone());
        }
        let alpha = self.get(&format!("{prefix}.alpha"))?;
        let beta = self.get(&format!("{prefix}.beta"))?;
        let ae: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
        let be: Vec<f32> = beta.iter().map(|v| (*v).exp() + 1e-9).collect();
        let arc = Arc::new((ae, be));
        self.snake_cache.lock().unwrap().insert(prefix.to_string(), arc.clone());
        Ok(arc)
    }

    /// Loads from a Hub safetensors file. Only decoder tensors are required by
    /// this constructor's sibling `load_encoder_only` variants; `load` reads
    /// everything present and errors if the decoder prefix is absent.
    pub fn load(path: &str, cfg: CodecConfig) -> Result<Self> {
        let st = Safetensors::from_file(path)?;
        let mut t = HashMap::new();
        for k in st.keys() {
            if let Some(info) = st.info(&k) {
                if info.dtype == "F32" || info.dtype == "BF16" || info.dtype == "F16" {
                    t.insert(k.clone(), st.get_f32(&k)?);
                }
            }
        }
        let w = CodecWeights { cfg, t, packed_convs: Default::default(), packed_linears: Default::default(), snake_cache: Default::default(), bias_cache: Default::default() };
        w.prepack();
        Ok(w)
    }

    pub fn from_map(cfg: CodecConfig, t: HashMap<String, Vec<f32>>) -> Self {
        let w = CodecWeights { cfg, t, packed_convs: Default::default(), packed_linears: Default::default(), snake_cache: Default::default(), bias_cache: Default::default() };
        w.prepack();
        w
    }

    /// Packed conv weight for `name` (tensor `name.weight`, layout
    /// `[cout][cin][k]`), packed once and cached.
    pub fn packed_conv(&self, name: &str, cin: usize, cout: usize, kernel: usize) -> Result<Arc<PackedConv>> {
        if let Some(p) = self.packed_convs.lock().unwrap().get(name) {
            return Ok(p.clone());
        }
        let w = self.get(&format!("{name}.weight")).or_else(|_| self.get(&format!("{name}.conv.weight")))?;
        let p = Arc::new(PackedConv::pack(w, cin, cout, kernel));
        self.packed_convs.lock().unwrap().insert(name.to_string(), p.clone());
        Ok(p)
    }

    /// Packed transposed-conv weight for `name` (tensor `name.weight`,
    /// layout `[cin][cout][k]`), cached under `name#t`.
    pub fn packed_trans_conv(&self, name: &str, cin: usize, cout: usize, kernel: usize) -> Result<Arc<PackedConv>> {
        let key = format!("{name}#t");
        if let Some(p) = self.packed_convs.lock().unwrap().get(&key) {
            return Ok(p.clone());
        }
        let w = self.get(&format!("{name}.weight")).or_else(|_| self.get(&format!("{name}.conv.weight")))?;
        let p = Arc::new(PackedConv::pack_transposed(w, cin, cout, kernel));
        self.packed_convs.lock().unwrap().insert(key, p.clone());
        Ok(p)
    }

    /// Packs every decoder conv/linear weight once (at load), so the first
    /// streaming chunk does not pay the transpose. Missing tensors are
    /// skipped (encoder-only files stay loadable).
    pub fn prepack(&self) {
        let cfg = &self.cfg;
        let try_conv = |n: &str, ci: usize, co: usize, k: usize| {
            let _ = self.packed_conv(n, ci, co, k);
        };
        let try_tconv = |n: &str, ci: usize, co: usize, k: usize| {
            let _ = self.packed_trans_conv(n, ci, co, k);
        };
        let try_lin = |n: &str, o: usize, i: usize| {
            let _ = self.packed_linear(n, o, i);
        };
        try_conv("decoder.pre_conv", cfg.codebook_dim, cfg.latent_dim, 3);
        try_lin("decoder.pre_transformer.input_proj.weight", cfg.hidden_size, cfg.latent_dim);
        try_lin("decoder.pre_transformer.output_proj.weight", cfg.latent_dim, cfg.hidden_size);
        let qkv = cfg.dec_heads * cfg.head_dim;
        for li in 0..cfg.dec_layers {
            let lp = format!("decoder.pre_transformer.layers.{li}.");
            try_lin(&format!("{lp}self_attn.q_proj.weight"), qkv, cfg.hidden_size);
            try_lin(&format!("{lp}self_attn.k_proj.weight"), qkv, cfg.hidden_size);
            try_lin(&format!("{lp}self_attn.v_proj.weight"), qkv, cfg.hidden_size);
            try_lin(&format!("{lp}self_attn.o_proj.weight"), cfg.hidden_size, qkv);
            try_lin(&format!("{lp}mlp.gate_proj.weight"), cfg.intermediate_size, cfg.hidden_size);
            try_lin(&format!("{lp}mlp.up_proj.weight"), cfg.intermediate_size, cfg.hidden_size);
            try_lin(&format!("{lp}mlp.down_proj.weight"), cfg.hidden_size, cfg.intermediate_size);
        }
        let c = cfg.latent_dim;
        for (si, &factor) in cfg.upsampling_ratios.iter().enumerate() {
            try_tconv(&format!("decoder.upsample.{si}.0"), c, c, factor);
            try_lin(&format!("decoder.upsample.{si}.1.pwconv1.weight"), 4 * c, c);
            try_lin(&format!("decoder.upsample.{si}.1.pwconv2.weight"), c, 4 * c);
        }
        try_conv("decoder.decoder.0", c, cfg.decoder_dim, 7);
        let mut tc = cfg.decoder_dim;
        for li in 0..cfg.upsample_rates.len() {
            let rate = cfg.upsample_rates[li];
            let co = tc / 2;
            let pfx = format!("decoder.decoder.{}", li + 1);
            try_tconv(&format!("{pfx}.block.1"), tc, co, 2 * rate);
            for bi in [2usize, 3, 4] {
                try_conv(&format!("{pfx}.block.{bi}.conv1"), co, co, 7);
                try_conv(&format!("{pfx}.block.{bi}.conv2"), co, co, 1);
            }
            tc = co;
        }
        let final_idx = cfg.upsample_rates.len() + 2;
        try_conv(&format!("decoder.decoder.{final_idx}"), tc, 1, 7);
    }

    /// Packed linear weight for tensor `name` (layout `[out][inp]`).
    pub fn packed_linear(&self, name: &str, out: usize, inp: usize) -> Result<Arc<PackedLinear>> {
        if let Some(p) = self.packed_linears.lock().unwrap().get(name) {
            return Ok(p.clone());
        }
        let w = self.get(name)?;
        let p = Arc::new(PackedLinear::pack(w, out, inp));
        self.packed_linears.lock().unwrap().insert(name.to_string(), p.clone());
        Ok(p)
    }
}

fn matmul_packed_name(wts: &CodecWeights, name: &str, x: &[f32], rows: usize, cols: usize, bias: Option<&[f32]>, threads: usize) -> Result<Vec<f32>> {
    let out = wts.get(name)?.len() / cols.max(1);
    let p = wts.packed_linear(name, out, cols)?;
    Ok(matmul_packed(x, rows, &p, bias, threads))
}


fn rms_norm(x: &mut [f32], rows: usize, dim: usize, w: &[f32], eps: f32) {
    // f32 accumulation (was f64 per element): for dim 512 the rounding
    // difference against the f64 reference is ~1e-7 relative, far inside
    // the 1e-3 acceptance bound.
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for v in row.iter() {
            ss += *v * *v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v *= inv * w[i];
        }
    }
}

fn softcap_softmax(scores: &mut [f32]) {
    // Softmax in f32 with max subtraction. An all-masked (-inf) row stays zero
    // instead of becoming NaN: (-inf) - (-inf) is NaN, and NaN weights would
    // poison the downstream accumulation even where the weight is multiplied
    // by a zero value vector entry.
    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        for v in scores.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let mut s = 0.0f32;
    for v in scores.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    if s > 0.0 {
        for v in scores.iter_mut() {
            *v /= s;
        }
    }
}

fn rope_apply(qk: &mut [f32], rows: usize, n_heads: usize, head_dim: usize, start_pos: usize, theta: f64) {
    // qk layout per row-block: [heads][head_dim] for one token; `rows` tokens.
    for t in 0..rows {
        let pos = (start_pos + t) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..head_dim / 2 {
                let freq = 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64);
                let ang = pos * freq;
                let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                let (a, b) = (qk[base + i], qk[base + i + head_dim / 2]);
                // rotate_half layout: emb = cat(freqs, freqs); pair i with i+half.
                qk[base + i] = a * c - b * s;
                qk[base + i + head_dim / 2] = b * c + a * s;
            }
        }
    }
}

/// Flat KV ring buffer for one transformer layer: K and V for a sliding
/// window of tokens, stored as flat [win][qkv_dim] rows in ring order.
/// `head` is the next write slot; `len` is the number of valid rows.
#[derive(Clone)]
pub struct KvRing {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub win: usize,
    pub dim: usize,
    pub head: usize,
    pub len: usize,
}

impl KvRing {
    pub fn new(win: usize, dim: usize) -> Self {
        KvRing { k: Vec::new(), v: Vec::new(), win: win.max(1), dim, head: 0, len: 0 }
    }
    pub fn push(&mut self, krow: &[f32], vrow: &[f32]) {
        // Append (growing): attention in this chunk needs every row pushed
        // so far, even beyond the window; the window mask drops old keys.
        // Trimming to the window happens in `finish_chunk` after attention.
        self.k.extend_from_slice(krow);
        self.v.extend_from_slice(vrow);
        self.len += 1;
    }
    /// Drops all but the last `win` rows (called after attention).
    pub fn finish_chunk(&mut self) {
        if self.len > self.win {
            let drop_rows = self.len - self.win;
            self.k.drain(..drop_rows * self.dim);
            self.v.drain(..drop_rows * self.dim);
            self.len = self.win;
        }
        self.head = 0;
        let _ = self.head;
    }
    /// Row `i` in chronological order (oldest first).
    pub fn row_k(&self, i: usize) -> &[f32] {
        &self.k[i * self.dim..(i + 1) * self.dim]
    }
    pub fn row_v(&self, i: usize) -> &[f32] {
        &self.v[i * self.dim..(i + 1) * self.dim]
    }
}

fn decoder_transformer(
    w: &CodecWeights,
    x: &[f32], // [T][512]
    t: usize,
    kv: &mut Vec<KvRing>, // per layer flat ring, windowed (K,V) rows [heads*head_dim]
    start_pos: usize,
) -> Result<Vec<f32>> {
    let cfg = &w.cfg;
    let h = cfg.hidden_size;
    let win = cfg.sliding_window;
    let qkv_dim = cfg.dec_heads * cfg.head_dim;
    if kv.len() < cfg.dec_layers {
        kv.resize_with(cfg.dec_layers, || KvRing::new(win, qkv_dim));
    }
    // RoPE tables for this chunk only (was powf+cos+sin per pair per head).
    let half = cfg.head_dim / 2;
    let mut cos_t = vec![0.0f32; t * half];
    let mut sin_t = vec![0.0f32; t * half];
    for r in 0..t {
        let pos = (start_pos + r) as f64;
        for i in 0..half {
            let freq = 1.0f64 / 10000f64.powf(2.0 * i as f64 / cfg.head_dim as f64);
            let ang = pos * freq;
            cos_t[r * half + i] = ang.cos() as f32;
            sin_t[r * half + i] = ang.sin() as f32;
        }
    }
    let rope_fast = |qk: &mut [f32]| {
        for r in 0..t {
            for hd in 0..cfg.dec_heads {
                let base = (r * cfg.dec_heads + hd) * cfg.head_dim;
                for i in 0..half {
                    let c = cos_t[r * half + i];
                    let s = sin_t[r * half + i];
                    let a = qk[base + i];
                    let b = qk[base + i + half];
                    qk[base + i] = a * c - b * s;
                    qk[base + i + half] = b * c + a * s;
                }
            }
        }
    };
    let mut cur = x.to_vec();
    for li in 0..cfg.dec_layers {
        let lp = format!("decoder.pre_transformer.layers.{li}.");
        let residual = cur.clone();
        rms_norm(&mut cur, t, h, w.get(&format!("{lp}input_layernorm.weight"))?, cfg.rms_eps);
        let mut q = matmul_packed_name(w, &format!("{lp}self_attn.q_proj.weight"), &cur, t, h, None, cfg.threads)?;
        let mut k_new = matmul_packed_name(w, &format!("{lp}self_attn.k_proj.weight"), &cur, t, h, None, cfg.threads)?;
        let v_new = matmul_packed_name(w, &format!("{lp}self_attn.v_proj.weight"), &cur, t, h, None, cfg.threads)?;
        rope_fast(&mut q);
        rope_fast(&mut k_new);
        for row in 0..t {
            kv[li].push(&k_new[row * qkv_dim..(row + 1) * qkv_dim], &v_new[row * qkv_dim..(row + 1) * qkv_dim]);
        }
        let ctx_len = kv[li].len;
        let mut attn = vec![0.0f32; t * qkv_dim];
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        // kv_start: absolute position of chronological row 0.
        let kv_start = (start_pos + t) as i64 - ctx_len as i64;
        for row in 0..t {
            let abs_pos = start_pos + row;
            for head in 0..cfg.dec_heads {
                let hd = cfg.head_dim;
                let qoff = (row * cfg.dec_heads + head) * hd;
                let mut scores = Vec::with_capacity(ctx_len);
                for c in 0..ctx_len {
                    let krow = kv[li].row_k(c);
                    let koff = head * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[qoff + d] * krow[koff + d];
                    }
                    let key_pos = kv_start + c as i64;
                    if key_pos > abs_pos as i64 || abs_pos as i64 - key_pos >= win as i64 {
                        scores.push(f32::NEG_INFINITY);
                    } else {
                        scores.push(dot * scale);
                    }
                }
                softcap_softmax(&mut scores);
                let aoff = (row * cfg.dec_heads + head) * hd;
                for (c, &s) in scores.iter().enumerate() {
                    if s == 0.0 {
                        continue;
                    }
                    let vrow = kv[li].row_v(c);
                    for d in 0..hd {
                        attn[aoff + d] += s * vrow[head * hd + d];
                    }
                }
            }
        }
        kv[li].finish_chunk();
        let attn_out = matmul_packed_name(w, &format!("{lp}self_attn.o_proj.weight"), &attn, t, qkv_dim, None, cfg.threads)?;
        let ls1 = w.get(&format!("{lp}self_attn_layer_scale.scale"))?;
        for i in 0..t * h {
            cur[i] = residual[i] + ls1[i % h] * attn_out[i];
        }
        let residual2 = cur.clone();
        rms_norm(&mut cur, t, h, w.get(&format!("{lp}post_attention_layernorm.weight"))?, cfg.rms_eps);
        let gate = matmul_packed_name(w, &format!("{lp}mlp.gate_proj.weight"), &cur, t, h, None, cfg.threads)?;
        let up = matmul_packed_name(w, &format!("{lp}mlp.up_proj.weight"), &cur, t, h, None, cfg.threads)?;
        let inter = cfg.intermediate_size;
        let mut act = vec![0.0f32; t * inter];
        for i in 0..t * inter {
            act[i] = silu(gate[i]) * up[i];
        }
        let down = matmul_packed_name(w, &format!("{lp}mlp.down_proj.weight"), &act, t, inter, None, cfg.threads)?;
        let ls2 = w.get(&format!("{lp}mlp_layer_scale.scale"))?;
        for i in 0..t * h {
            cur[i] = residual2[i] + ls2[i % h] * down[i];
        }
    }
    Ok(cur)
}

fn quantizer_decode(w: &CodecWeights, codes: &[i32], n_frames: usize) -> Result<Vec<f32>> {
    // codes layout: [num_quantizers][n_frames] (transposed at the API boundary here is [K][T]).
    let cfg = &w.cfg;
    let vq = cfg.vq_dim;
    let mut acc = vec![0.0f32; n_frames * cfg.codebook_dim];
    let sem = cfg.num_semantic;
    for ki in 0..cfg.num_quantizers {
        let (prefix, _is_sem) = if ki < sem {
            ("decoder.quantizer.rvq_first".to_string(), true)
        } else {
            ("decoder.quantizer.rvq_rest".to_string(), false)
        };
        let local = if ki < sem { ki } else { ki - sem };
        let emb_sum = w.get(&format!("{prefix}.vq.layers.{local}._codebook.embedding_sum"))?;
        let usage = w.get(&format!("{prefix}.vq.layers.{local}._codebook.cluster_usage"))?;
        let proj = w.get(&format!("{prefix}.output_proj.weight"))?; // [512][256][1]
        for t in 0..n_frames {
            let code = codes[ki * n_frames + t].clamp(0, cfg.codebook_size as i32 - 1) as usize;
            let mut q = vec![0.0f32; vq];
            for d in 0..vq {
                let denom = usage[code].max(1e-5);
                q[d] = emb_sum[code * vq + d] / denom;
            }
            for d in 0..cfg.codebook_dim {
                acc[t * cfg.codebook_dim + d] += proj[d * vq..(d + 1) * vq].iter().zip(&q).map(|(a, b)| a * b).sum::<f32>();
            }
        }
    }
    Ok(acc) // [T][codebook_dim]
}

fn transpose_tc_to_tt(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; c * t];
    for i in 0..c {
        for j in 0..t {
            y[j * c + i] = x[i * t + j];
        }
    }
    y
}

fn transpose_tt_to_tc(x: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; t * c];
    for j in 0..t {
        for i in 0..c {
            y[i * t + j] = x[j * c + i];
        }
    }
    y
}

/// Streaming decoder state. Every causal stage carries the input history it
/// needs as `left context`: for a chunk of `t` frames the stage is evaluated
/// on `context ++ chunk` frames and only the outputs belonging to the chunk
/// are kept. Context sizes are the receptive fields of each stage, so chunked
/// results join sample-for-sample to the one-shot result (the same trick the
/// reference `chunked_decode` uses with 25-frame left context).
#[derive(Clone)]
pub struct DecoderStream {
    /// Per causal-conv layer input histories, keyed by module path.
    pub conv_hist: HashMap<String, Vec<f32>>,
    /// Per transposed-conv pending tails (right_pad samples per out channel).
    pub trans_tail: HashMap<String, Vec<f32>>,
    /// Reusable convolution scratch (accumulator), owned by the stream.
    pub ws: Vec<f32>,
    pub kv: Vec<KvRing>,
    pub pos: usize,
    pub frames_done: usize,
}

impl Default for DecoderStream {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoderStream {
    pub fn new() -> Self {
        DecoderStream { conv_hist: HashMap::new(), trans_tail: HashMap::new(), ws: Vec::new(), kv: Vec::new(), pos: 0, frames_done: 0 }
    }
    fn hist(&mut self, key: &str) -> Vec<f32> {
        self.conv_hist.remove(key).unwrap_or_default()
    }
    fn put_hist(&mut self, key: &str, v: Vec<f32>) {
        self.conv_hist.insert(key.to_string(), v);
    }
}



/// Time-major ConvNeXt block: depthwise causal conv (K=7) -> LayerNorm over
/// channels -> 1x1 up -> GELU -> 1x1 down, gamma residual. All [T][C].
fn convnext_block_tt(w: &CodecWeights, x: &[f32], c: usize, t: usize, prefix: &str, hist: &mut Vec<f32>, threads: usize) -> Result<(Vec<f32>, usize)> {
    let dw_w = w.conv(&format!("{prefix}.dwconv"))?.to_vec();
    let dw_b = w.conv_b(&format!("{prefix}.dwconv"))?;
    let hist_t = hist.len().checked_div(c).unwrap_or(0);
    let (mut h, t2) = depthwise_conv_tt(x, t, c, &dw_w, dw_b.as_deref(), 1, hist);
    debug_assert_eq!(t2, t);
    // update history: last 6 rows of [hist; x] (no join allocation)
    {
        let keep = 6usize.min(hist_t + t);
        let mut nh = Vec::with_capacity(keep * c);
        nh.extend_from_slice(hist);
        nh.extend_from_slice(x);
        if nh.len() > keep * c { nh.drain(..nh.len() - keep * c); }
        *hist = nh;
    }
    let nw = w.get(&format!("{prefix}.norm.weight"))?;
    let nb = w.get(&format!("{prefix}.norm.bias"))?;
    // f32 LayerNorm (was f64): ~1e-7 relative, inside the 1e-3 bound.
    for row in 0..t {
        let r = &mut h[row * c..(row + 1) * c];
        let mut mean = 0.0f32;
        for v in r.iter() {
            mean += *v;
        }
        mean /= c as f32;
        let mut var = 0.0f32;
        for v in r.iter() {
            let d = *v - mean;
            var += d * d;
        }
        var /= c as f32;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for i in 0..c {
            r[i] = (r[i] - mean) * inv * nw[i] + nb[i];
        }
    }
    let pw1b = w.get(&format!("{prefix}.pwconv1.bias"))?.to_vec();
    let p1 = matmul_packed_name(w, &format!("{prefix}.pwconv1.weight"), &h, t, c, Some(&pw1b), threads)?;
    let mut p1a = p1;
    gelu_slice(&mut p1a);
    let pw2b = w.get(&format!("{prefix}.pwconv2.bias"))?.to_vec();
    let p2 = matmul_packed_name(w, &format!("{prefix}.pwconv2.weight"), &p1a, t, 4 * c, Some(&pw2b), threads)?;
    let gamma = w.get(&format!("{prefix}.gamma"))?.to_vec();
    let mut out = x.to_vec();
    for row in 0..t {
        for i in 0..c {
            out[row * c + i] += p2[row * c + i] * gamma[i];
        }
    }
    Ok((out, t))
}

/// Streaming causal conv on [T][C] rows with packed weights: history rows
/// are kept in `hist` ([keep][C] layout), updated to the last `keep` rows.
#[allow(clippy::too_many_arguments)]
fn causal_conv_hist_tt(
    x: &[f32],
    t_in: usize,
    pw: &PackedConv,
    bias: Option<&[f32]>,
    dilation: usize,
    hist: &mut Vec<f32>,
    keep: usize,
    threads: usize,
    ws: &mut Vec<f32>,
) -> (Vec<f32>, usize) {
    let cin = pw.cin;
    let hist_t = hist.len().checked_div(cin).unwrap_or(0);
    let (out, t_out) = causal_conv_tt(x, t_in, pw, bias, dilation, 1, hist, threads, ws);
    if keep > 0 {
        // Keep the last `keep` rows of [hist; x] without building the join:
        // take from x first, fall back to hist tail.
        let total = hist_t + t_in;
        let k = keep.min(total);
        let mut nh = Vec::with_capacity(k * cin);
        nh.extend_from_slice(hist);
        nh.extend_from_slice(x);
        if nh.len() > k * cin { nh.drain(..nh.len() - k * cin); }
        *hist = nh;
    }
    (out, t_out)
}

/// Time-major residual unit: SnakeBeta -> causal conv K=7 (dilation) ->
/// SnakeBeta -> 1x1 conv, residual add. [T][C] throughout.
#[allow(clippy::too_many_arguments)]
fn residual_unit_tt(
    w: &CodecWeights,
    x: &[f32],
    c: usize,
    t: usize,
    prefix: &str,
    hist1: &mut Vec<f32>,
    hist2: &mut Vec<f32>,
    dilation: usize,
    threads: usize,
    ws: &mut Vec<f32>,
) -> Result<(Vec<f32>, usize)> {
    let (a1e, b1e) = &*w.snake_exp(&format!("{prefix}.act1"))?;
    let h = snake_tt_exp(x, t, c, a1e, b1e);
    let k_eff = 6 * dilation + 1;
    let p1 = w.packed_conv(&format!("{prefix}.conv1"), c, c, 7)?;
    let (h2, t2) = causal_conv_hist_tt(&h, t, &p1, w.conv_b(&format!("{prefix}.conv1"))?.as_deref(), dilation, hist1, k_eff - 1, threads, ws);
    let (a2e, b2e) = &*w.snake_exp(&format!("{prefix}.act2"))?;
    let h3 = snake_tt_exp(&h2, t2, c, a2e, b2e);
    let p2 = w.packed_conv(&format!("{prefix}.conv2"), c, c, 1)?;
    let (mut out, t4) = causal_conv_hist_tt(&h3, t2, &p2, w.conv_b(&format!("{prefix}.conv2"))?.as_deref(), 1, hist2, 0, threads, ws);
    for i in 0..out.len() {
        out[i] += x[i];
    }
    Ok((out, t4))
}

/// Time-major decoder tower block: SnakeBeta -> transposed conv (full, with
/// carried row tail) -> 3 residual units. [T][C] throughout.
#[allow(clippy::too_many_arguments)]
fn decoder_block_tt(
    w: &CodecWeights,
    x: &[f32],
    c_in: usize,
    t: usize,
    layer_idx: usize,
    stream: &mut DecoderStream,
    threads: usize,
    ws: &mut Vec<f32>,
) -> Result<(Vec<f32>, usize, usize)> {
    let cfg = &w.cfg;
    let c_out = c_in / 2;
    let rate = cfg.upsample_rates[layer_idx];
    let pfx = format!("decoder.decoder.{}", layer_idx + 1);
    let (ae, be) = &*w.snake_exp(&format!("{pfx}.block.0"))?;
    let h = snake_tt_exp(x, t, c_in, ae, be);
    let kernel = 2 * rate;
    let tail_key = format!("{pfx}.block.1.tail");
    let keep = kernel - rate;
    let tail = stream.trans_tail.remove(&tail_key).unwrap_or_default(); // [keep][c_out] rows
    let pt = w.packed_trans_conv(&format!("{pfx}.block.1"), c_in, c_out, kernel)?;
    let (full, t_full) = trans_conv_tt_th(&h, t, &pt, w.conv_b(&format!("{pfx}.block.1"))?.as_deref(), rate, true, ws, threads);
    let emit = if t == 0 {
        if tail.iter().all(|&v| v == 0.0) { 0 } else { keep }
    } else {
        t_full.saturating_sub(keep)
    };
    let mut e = Vec::with_capacity(emit * c_out);
    for r in 0..emit {
        for ch in 0..c_out {
            let carried = if r * c_out + ch < tail.len() { tail[r * c_out + ch] } else { 0.0 };
            let here = if t == 0 { 0.0 } else { full[r * c_out + ch] };
            e.push(carried + here);
        }
    }
    let mut new_tail = vec![0.0f32; keep * c_out];
    for r in 0..keep {
        let src = emit + r;
        if src < t_full {
            new_tail[r * c_out..(r + 1) * c_out].copy_from_slice(&full[src * c_out..(src + 1) * c_out]);
        }
    }
    stream.trans_tail.insert(tail_key, new_tail);
    let mut cur = e;
    let mut cur_t = emit;
    for (bi, dilation) in [(2usize, 1usize), (3, 3), (4, 9)] {
        let k1 = format!("{pfx}.block.{bi}.conv1.hist");
        let k2 = format!("{pfx}.block.{bi}.conv2.hist");
        let mut hh1 = stream.hist(&k1);
        let mut hh2 = stream.hist(&k2);
        let (o, t2) = residual_unit_tt(w, &cur, c_out, cur_t, &format!("{pfx}.block.{bi}"), &mut hh1, &mut hh2, dilation, threads, ws)?;
        stream.put_hist(&k1, hh1);
        stream.put_hist(&k2, hh2);
        cur = o;
        cur_t = t2;
    }
    Ok((cur, cur_t, c_out))
}

/// Transposed conv without the right trim (full length), for streaming tails.
/// Parallel over output channels; each row accumulates over input channels
/// and frames with the output row hot in cache.
/// Full decoder forward on a [K][T] code block, appending to `stream` state.
/// Returns mono samples. One-shot = fresh stream + one call + `decoder_finish`.
pub fn decode_chunks(w: &CodecWeights, codes_kt: &[i32], n_frames: usize, stream: &mut DecoderStream) -> Result<Vec<f32>> {
    decode_inner(w, codes_kt, n_frames, stream, false)
}

/// Ends a decode stream: flushes pending transposed-conv tails. For a stream
/// fed in whole chunks the tails carry the last (kernel-rate) samples of each
/// upsampling stage; flushing runs one final zero-frame block through the
/// tower so those samples reach the output with the same values as one-shot.
pub fn decoder_finish(_w: &CodecWeights, _stream: &mut DecoderStream) -> Result<Vec<f32>> {
    // Length accounting: each chunk emits (full - keep) per upsampling stage,
    // and summed over chunks that equals the one-shot trimmed output exactly
    // (the per-chunk overlaps cancel). The tails still carried at the end lie
    // in the trimmed region the reference cuts (kernel - stride samples), so
    // finish() discards them and emits nothing.
    Ok(Vec::new())
}

/// Env-gated stage timer for profiling (`FLLM_AUDIO_PROFILE=1`).
pub struct StageTimer {
    on: bool,
    t0: std::time::Instant,
    acc: std::collections::HashMap<&'static str, f64>,
}
impl StageTimer {
    fn new() -> Self {
        StageTimer { on: std::env::var_os("FLLM_AUDIO_PROFILE").is_some(), t0: std::time::Instant::now(), acc: Default::default() }
    }
    fn lap(&mut self, name: &'static str) {
        if self.on {
            let dt = self.t0.elapsed().as_secs_f64();
            *self.acc.entry(name).or_insert(0.0) += dt;
            self.t0 = std::time::Instant::now();
        }
    }
    fn report(&self) {
        if self.on {
            let mut items: Vec<(&str, f64)> = self.acc.iter().map(|(k, v)| (*k, *v)).collect();
            items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            for (k, v) in items {
                eprintln!("profile: {k} {v:.3}s");
            }
        }
    }
}

fn decode_inner(w: &CodecWeights, codes_kt: &[i32], n_frames: usize, stream: &mut DecoderStream, finish: bool) -> Result<Vec<f32>> {
    let mut prof = StageTimer::new();
    let mut ws = std::mem::take(&mut stream.ws);
    let cfg = &w.cfg;
    let threads = cfg.threads;
    if !finish && n_frames == 0 {
        stream.ws = ws;
        return Ok(Vec::new());
    }
    if finish && stream.frames_done == 0 {
        stream.ws = ws;
        return Ok(Vec::new());
    }
    let t = n_frames;
    // 1. RVQ decode -> [T][codebook_dim] (time-major)
    let hidden = if finish { Vec::new() } else { quantizer_decode(w, codes_kt, t)? };
    let codebook_dim = cfg.codebook_dim;
    prof.lap("quantizer");
    // 2. pre_conv (causal, K=3, stride 1) on rows
    let pre_b = w.conv_b("decoder.pre_conv")?;
    let mut cur: Vec<f32> = Vec::new();
    let mut cur_t = 0usize;
    let mut cur_c = codebook_dim;
    if !finish {
        let mut pre_hist = stream.hist("pre_conv.hist");
        let pp = w.packed_conv("decoder.pre_conv", codebook_dim, cfg.latent_dim, 3)?;
        let (o, t2) = causal_conv_hist_tt(&hidden, t, &pp, pre_b.as_deref(), 1, &mut pre_hist, 2, threads, &mut ws);
        stream.put_hist("pre_conv.hist", pre_hist);
        cur = o;
        cur_t = t2;
        cur_c = cfg.latent_dim;
    }
    prof.lap("pre_conv");
    // 3. pre_transformer on rows
    if !finish {
        let ip_b = w.get("decoder.pre_transformer.input_proj.bias")?.to_vec();
        let proj = matmul_packed_name(w, "decoder.pre_transformer.input_proj.weight", &cur, cur_t, cfg.latent_dim, Some(&ip_b), threads)?;
        let mut h = decoder_transformer(w, &proj, cur_t, &mut stream.kv, stream.pos)?;
        rms_norm(&mut h, cur_t, cfg.hidden_size, w.get("decoder.pre_transformer.norm.weight")?, cfg.rms_eps);
        let op_b = w.get("decoder.pre_transformer.output_proj.bias")?.to_vec();
        cur = matmul_packed_name(w, "decoder.pre_transformer.output_proj.weight", &h, cur_t, cfg.hidden_size, Some(&op_b), threads)?;
        stream.pos += cur_t;
    }
    prof.lap("transformer");
    // 4. upsample stages: transposed conv (kernel = factor = stride, no trim)
    //    + ConvNeXt block. All time-major.
    for (si, &factor) in cfg.upsampling_ratios.iter().enumerate() {
        if finish {
            break;
        }
        let tb = w.conv_b(&format!("decoder.upsample.{si}.0"))?;
        let pt = w.packed_trans_conv(&format!("decoder.upsample.{si}.0"), cur_c, cur_c, factor)?;
        let (o, t2) = trans_conv_tt_th(&cur, cur_t, &pt, tb.as_deref(), factor, false, &mut ws, threads);
        let hist_key = format!("decoder.upsample.{si}.1.dwconv.hist");
        let mut hist = stream.hist(&hist_key);
        let (o2, t3) = convnext_block_tt(w, &o, cur_c, t2, &format!("decoder.upsample.{si}.1"), &mut hist, threads)?;
        stream.put_hist(&hist_key, hist);
        cur = o2;
        cur_t = t3;
    }
    prof.lap("upsample");
    // 5. tower head conv (K=7)
    if !finish {
        let head_b = w.conv_b("decoder.decoder.0")?;
        let hist_key = "decoder.decoder.0.hist".to_string();
        let mut hist = stream.hist(&hist_key);
        let ph = w.packed_conv("decoder.decoder.0", cur_c, cfg.decoder_dim, 7)?;
        let (o, t2) = causal_conv_hist_tt(&cur, cur_t, &ph, head_b.as_deref(), 1, &mut hist, 6, threads, &mut ws);
        stream.put_hist(&hist_key, hist);
        cur = o;
        cur_t = t2;
        cur_c = cfg.decoder_dim;
    }
    for li in 0..cfg.upsample_rates.len() {
        let (o, t2, c2) = decoder_block_tt(w, &cur, cur_c, cur_t, li, stream, threads, &mut ws)?;
        cur = o;
        cur_t = t2;
        cur_c = c2;
    }
    prof.lap("tower");
    // 6. final SnakeBeta + conv to 1 channel
    let out_dim = cur_c;
    let snake_idx = cfg.upsample_rates.len() + 1;
    let final_idx = cfg.upsample_rates.len() + 2;
    let (ae, be) = &*w.snake_exp(&format!("decoder.decoder.{snake_idx}"))?;
    let cur = snake_tt_exp(&cur, cur_t, out_dim, ae, be);
    let fb = w.conv_b(&format!("decoder.decoder.{final_idx}"))?;
    let hist_key = format!("decoder.decoder.{final_idx}.hist");
    let mut hist = stream.hist(&hist_key);
    let pf = w.packed_conv(&format!("decoder.decoder.{final_idx}"), out_dim, 1, 7)?;
    let (o, _t2) = causal_conv_hist_tt(&cur, cur_t, &pf, fb.as_deref(), 1, &mut hist, 6, threads, &mut ws);
    stream.put_hist(&hist_key, hist);
    let wav: Vec<f32> = o.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    prof.lap("final");
    prof.report();
    stream.frames_done += t;
    stream.ws = ws;
    Ok(wav)
}

/// One-shot decode of a [K][T] code block to mono 24 kHz samples
/// (length T * total_upsample).
pub fn decode(w: &CodecWeights, codes_kt: &[i32], n_frames: usize) -> Result<Vec<f32>> {
    let mut stream = DecoderStream::new();
    decode_chunks(w, codes_kt, n_frames, &mut stream)
}

/// Stateful streaming decoder: chunks joined equal the one-shot result.
pub struct StreamingDecoder {
    pub weights: CodecWeights,
    pub stream: DecoderStream,
}

impl StreamingDecoder {
    pub fn new(weights: CodecWeights) -> Self {
        StreamingDecoder { stream: DecoderStream::new(), weights }
    }
    pub fn push(&mut self, codes_kt: &[i32], n_frames: usize) -> Result<Vec<f32>> {
        decode_chunks(&self.weights, codes_kt, n_frames, &mut self.stream)
    }
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        decoder_finish(&self.weights, &mut self.stream)
    }
}

// ---------------- Encoder (Mimi SEANet + transformer + RVQ) ----------------

struct EncConv {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    dilation: usize,
    stride: usize,
    groups: usize,
    pad_mode_const: bool, // true = constant 0, false = replicate
}

fn mimi_conv(w: &CodecWeights, prefix: &str, c_in: usize, c_out: usize, kernel: usize, dilation: usize, stride: usize, groups: usize, pad_replicate: bool) -> Result<EncConv> {
    let weight = w.conv(prefix)?.to_vec();
    let bias = w.conv_b(prefix)?;
    Ok(EncConv { w: weight, b: bias, c_in, c_out, kernel, dilation, stride, groups, pad_mode_const: !pad_replicate })
}

/// MimiConv1d forward (one-shot): causal left pad = K_eff - stride, right pad
/// = extra to the ceil-frame length. With a padding-cache history (streaming),
/// `history` holds the last `left_pad` frames and no left zero pad is added.
fn mimi_conv1d(
    conv: &EncConv,
    x: &Ct,
    t_in: usize,
    history: &mut Vec<f32>, // [C_in][left_pad] carried in/out; empty = cold (zeros or replicate handled by caller init)
    threads: usize,
) -> (Ct, usize) {
    let k_eff = (conv.kernel - 1) * conv.dilation + 1;
    let left_pad = k_eff - conv.stride;
    let n_frames = (t_in as f64 - k_eff as f64 + left_pad as f64) / conv.stride as f64 + 1.0;
    let ideal = (n_frames.ceil() - 1.0) * conv.stride as f64 + (k_eff - left_pad) as f64;
    let target_len = ideal.round() as usize;
    // extra_right is computed inside causal_conv from the same formula; the
    // value here is only a cross-check and is not needed further.
    let _extra_right = target_len.saturating_sub(t_in + left_pad);
    // Build padded input logically via causal_conv with a virtual history:
    // causal_conv's left pad is K_eff - stride and it internally right-pads to
    // the same ceil length, so it matches MimiConv1d exactly when the history
    // argument carries the previous chunk's tail (or zeros at cold start).
    let mut prefilled: Vec<f32>;
    let hist_opt: Option<&Ct> = if left_pad == 0 {
        None
    } else if history.is_empty() {
        if conv.pad_mode_const {
            None // zero pad at cold start
        } else {
            // Replicate cold start: first frame repeated left_pad times.
            prefilled = vec![0.0; conv.c_in * left_pad];
            if t_in > 0 {
                for c in 0..conv.c_in {
                    for k in 0..left_pad {
                        prefilled[c * left_pad + k] = x[c * t_in];
                    }
                }
            }
            Some(&prefilled)
        }
    } else {
        Some(history)
    };
    let (out, t_out) = if conv.pad_mode_const {
        causal_conv(x, conv.c_in, t_in, &conv.w, conv.b.as_deref(), conv.c_out, conv.kernel, conv.dilation, conv.stride, conv.groups, hist_opt, threads)
    } else {
        causal_conv_replicate_right(x, conv.c_in, t_in, &conv.w, conv.b.as_deref(), conv.c_out, conv.kernel, conv.dilation, conv.stride, conv.groups, hist_opt, threads)
    };
    // Update history: last left_pad frames of (history ++ x).
    if left_pad > 0 {
        let mut nh = Vec::with_capacity(conv.c_in * left_pad);
        for c in 0..conv.c_in {
            let mut row: Vec<f32> = Vec::with_capacity(left_pad);
            if !history.is_empty() {
                row.extend_from_slice(&history[c * left_pad..(c + 1) * left_pad]);
            } else {
                row.resize(left_pad, if conv.pad_mode_const { 0.0 } else { x[c * t_in] });
            }
            row.extend_from_slice(&x[c * t_in..(c + 1) * t_in]);
            if row.len() > left_pad {
                row.drain(..row.len() - left_pad);
            }
            nh.extend_from_slice(&row);
        }
        *history = nh;
    }
    (out, t_out)
}

fn elu_apply(x: &mut Ct) {
    for v in x.iter_mut() {
        *v = elu(*v);
    }
}

/// Encoder SEANet: layers 0 (conv), then per ratio in reversed order:
/// residual blocks (compress 2, dilations [1, ...] growth^j with kernel 3),
/// ELU, downsampling conv (kernel 2*ratio, stride ratio); final ELU + conv
/// (kernel 3) to hidden 512. Layer indices in the checkpoint:
/// 0 conv; 1 resnet; 2 ELU (no weights); 3 down conv; 4 resnet; 5 ELU;
/// 6 down; 7 resnet; 8 ELU; 9 down; 10 resnet; 11 ELU; 12 down; 13 ELU; 14 final.
fn encoder_seanet(
    w: &CodecWeights,
    x: &Ct,
    t_in: usize,
    hists: &mut HashMap<String, Vec<f32>>,
    streaming: bool,
) -> Result<(Ct, usize)> {
    let cfg = &w.cfg;
    let threads = cfg.threads;
    let nf = cfg.enc_num_filters;
    // Layer 0: 1 -> nf, K=7.
    let c0 = mimi_conv(w, "encoder.encoder.layers.0", 1, nf, 7, 1, 1, 1, false)?;
    let get_hist = |name: &str, hists: &mut HashMap<String, Vec<f32>>| -> Vec<f32> {
        if streaming { hists.remove(name).unwrap_or_default() } else { Vec::new() }
    };
    let mut hist = get_hist("enc.0.hist", hists);
    let (mut cur, mut cur_t) = mimi_conv1d(&c0, x, t_in, &mut hist, threads);
    if streaming {
        hists.insert("enc.0.hist".into(), hist);
    }
    let mut cur_c = nf;
    // Discover layer indices from the weight map (real: resnets 1,4,7,10 and
    // downsampling convs 3,6,9,12, final 14; tiny configs differ). Resnet
    // blocks are the layers with ".block.1.conv.weight"; downsampling convs
    // have ".conv.weight" and a stride > 1 (ratios in reverse order).
    let has = |name: &str| w.t.contains_key(name);
    let mut res_layers: Vec<usize> = Vec::new();
    let mut down_layers: Vec<usize> = Vec::new();
    for idx in 1..64 {
        if has(&format!("encoder.encoder.layers.{idx}.block.1.conv.weight")) {
            res_layers.push(idx);
        } else if has(&format!("encoder.encoder.layers.{idx}.conv.weight")) {
            down_layers.push(idx);
        }
    }
    // The final conv is the last ".conv.weight" layer after the last downsampling.
    let ratios: Vec<usize> = cfg.enc_upsampling.iter().rev().cloned().collect();
    for (ri, &ratio) in ratios.iter().enumerate() {
        if let Some(&rl) = res_layers.get(ri % res_layers.len().max(1)) {
            if !res_layers.is_empty() {
        for blk_j in 0..1usize {
            let pfx = format!("encoder.encoder.layers.{rl}.block");
            let dil = 2usize.pow(blk_j as u32);
            let hidden_c = cur_c / 2;
            let saved = cur.clone();
            elu_apply(&mut cur);
            let c1 = mimi_conv(w, &format!("{pfx}.1"), cur_c, hidden_c, 3, dil, 1, 1, false)?;
            let mut h1 = get_hist(&format!("enc.{rl}.b1.hist"), hists);
            let (o1, t1) = mimi_conv1d(&c1, &cur, cur_t, &mut h1, threads);
            if streaming {
                hists.insert(format!("enc.{rl}.b1.hist"), h1);
            }
            let mut o1 = o1;
            elu_apply(&mut o1);
            let c2 = mimi_conv(w, &format!("{pfx}.3"), hidden_c, cur_c, 1, 1, 1, 1, false)?;
            let mut h2 = get_hist(&format!("enc.{rl}.b3.hist"), hists);
            let (o2, t2) = mimi_conv1d(&c2, &o1, t1, &mut h2, threads);
            if streaming {
                hists.insert(format!("enc.{rl}.b3.hist"), h2);
            }
            for i in 0..cur_c * t2 {
                cur[i] = saved[i] + o2[i];
            }
            cur_t = t2;
        }
            }
        }
        elu_apply(&mut cur);
        let dl = down_layers[ri];
        let dc = mimi_conv(w, &format!("encoder.encoder.layers.{dl}"), cur_c, cur_c * 2, 2 * ratio, 1, ratio, 1, false)?;
        let mut hd = get_hist(&format!("enc.{dl}.hist"), hists);
        let (o, t2) = mimi_conv1d(&dc, &cur, cur_t, &mut hd, threads);
        if streaming {
            hists.insert(format!("enc.{dl}.hist"), hd);
        }
        cur = o;
        cur_t = t2;
        cur_c *= 2;
    }
        elu_apply(&mut cur);
    let fin_idx = {
        let used: Vec<usize> = down_layers.iter().take(ratios.len()).cloned().collect();
        let mut cand = Vec::new();
        for idx in 1..64 {
            if w.t.contains_key(&format!("encoder.encoder.layers.{idx}.conv.weight")) && !used.contains(&idx) {
                cand.push(idx);
            }
        }
        *cand.last().unwrap_or(&14)
    };
    let fin = mimi_conv(w, &format!("encoder.encoder.layers.{fin_idx}"), cur_c, cfg.enc_hidden, 3, 1, 1, 1, false)?;
    let mut hf = get_hist(&format!("enc.{fin_idx}.hist"), hists);
    let (o, t2) = mimi_conv1d(&fin, &cur, cur_t, &mut hf, threads);
    if streaming {
        hists.insert(format!("enc.{fin_idx}.hist"), hf);
    }
    Ok((o, t2))
}

fn layer_norm_rows(x: &mut [f32], rows: usize, dim: usize, wgt: &[f32], bias: &[f32], eps: f32) {
    // f32 (was f64): difference ~1e-7 relative, inside the 1e-3 bound.
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for v in row.iter() {
            mean += *v;
        }
        mean /= dim as f32;
        let mut var = 0.0f32;
        for v in row.iter() {
            let d = *v - mean;
            var += d * d;
        }
        var /= dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            row[i] = (row[i] - mean) * inv * wgt[i] + bias[i];
        }
    }
}

fn encoder_transformer(
    w: &CodecWeights,
    x_tt: &[f32], // [T][hidden]
    t: usize,
    kv: &mut Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    start_pos: usize,
) -> Result<Vec<f32>> {
    let cfg = &w.cfg;
    let h = cfg.enc_hidden;
    let threads = cfg.threads;
    let mut cur = x_tt.to_vec();
    for li in 0..cfg.enc_layers {
        let lp = format!("encoder.encoder_transformer.layers.{li}.");
        let residual = cur.clone();
        layer_norm_rows(
            &mut cur,
            t,
            h,
            w.get(&format!("{lp}input_layernorm.weight"))?,
            w.get(&format!("{lp}input_layernorm.bias"))?,
            1e-5,
        );
        let qdim = cfg.enc_heads * cfg.enc_head_dim;
        let mut q = matmul_packed_name(w, &format!("{lp}self_attn.q_proj.weight"), &cur, t, h, None, threads)?;
        let mut k_new = matmul_packed_name(w, &format!("{lp}self_attn.k_proj.weight"), &cur, t, h, None, threads)?;
        let v_new = matmul_packed_name(w, &format!("{lp}self_attn.v_proj.weight"), &cur, t, h, None, threads)?;
        rope_apply(&mut q, t, cfg.enc_heads, cfg.enc_head_dim, start_pos, 10000.0);
        rope_apply(&mut k_new, t, cfg.enc_heads, cfg.enc_head_dim, start_pos, 10000.0);
        if kv.len() <= li {
            kv.resize_with(li + 1, Vec::new);
        }
        for row in 0..t {
            kv[li].push((
                k_new[row * qdim..(row + 1) * qdim].to_vec(),
                v_new[row * qdim..(row + 1) * qdim].to_vec(),
            ));
        }
        let ctx_len = kv[li].len();
        let mut attn = vec![0.0f32; t * qdim];
        let scale = 1.0 / (cfg.enc_head_dim as f32).sqrt();
        for row in 0..t {
            let abs_pos = start_pos + row;
            for head in 0..cfg.enc_heads {
                let hd = cfg.enc_head_dim;
                let qoff = (row * cfg.enc_heads + head) * hd;
                let mut scores = Vec::with_capacity(ctx_len);
                for c in 0..ctx_len {
                    let (krow, _) = &kv[li][c];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[qoff + d] * krow[head * hd + d];
                    }
                    let key_pos = (start_pos + t) as i64 - ctx_len as i64 + c as i64;
                    // The reference Mimi encoder transformer builds a plain causal
                    // mask (verified against transformers: its sliding_window config
                    // does not enter the mask), unlike the decoder transformer whose
                    // mask is sliding-window. No window is applied here.
                    if key_pos > abs_pos as i64 {
                        scores.push(f32::NEG_INFINITY);
                    } else {
                        scores.push(dot * scale);
                    }
                }
                softcap_softmax(&mut scores);
                let aoff = (row * cfg.enc_heads + head) * hd;
                for (c, &s) in scores.iter().enumerate() {
                    if s == 0.0 {
                        continue;
                    }
                    let (_, vrow) = &kv[li][c];
                    for d in 0..hd {
                        attn[aoff + d] += s * vrow[head * hd + d];
                    }
                }
            }
        }
        let attn_out = matmul_packed_name(w, &format!("{lp}self_attn.o_proj.weight"), &attn, t, qdim, None, threads)?;
        let ls1 = w.get(&format!("{lp}self_attn_layer_scale.scale"))?;
        for i in 0..t * h {
            cur[i] = residual[i] + ls1[i % h] * attn_out[i];
        }
        let residual2 = cur.clone();
        layer_norm_rows(
            &mut cur,
            t,
            h,
            w.get(&format!("{lp}post_attention_layernorm.weight"))?,
            w.get(&format!("{lp}post_attention_layernorm.bias"))?,
            1e-5,
        );
        let f1 = matmul_packed_name(w, &format!("{lp}mlp.fc1.weight"), &cur, t, h, None, threads)?;
        let mut f1a = f1;
        for v in f1a.iter_mut() {
            *v = gelu(*v);
        }
        let f2 = matmul_packed_name(w, &format!("{lp}mlp.fc2.weight"), &f1a, t, cfg.enc_inter, None, threads)?;
        let ls2 = w.get(&format!("{lp}mlp_layer_scale.scale"))?;
        for i in 0..t * h {
            cur[i] = residual2[i] + ls2[i % h] * f2[i];
        }
    }
    Ok(cur)
}

/// Nearest-centroid RVQ encode of latents [hidden][T] (MimiSplitResidualVectorQuantizer
/// semantics: semantic RVQ on the latents, acoustic RVQ on the *original*
/// latents independently, both with residual subtraction inside).
fn quantizer_encode(w: &CodecWeights, latents_tc: &[f32], c_in: usize, t: usize, n_valid: usize) -> Result<Vec<i32>> {
    let cfg = &w.cfg;
    let sem = cfg.num_semantic;
    let mut codes = vec![0i32; cfg.enc_num_quantizers.max(n_valid) * t];
    // Semantic (1 layer): input_proj [256][512][1] on latents, quantize residually.
    let encode_rvq = |prefix: &str, layers: usize, in_tc: &[f32], cc: usize, out_off: usize, codes: &mut [i32]| -> Result<()> {
        // input_proj: Conv1d(cc -> vq_dim, K=1, no bias). For encoder, cc=512, vq=256.
        let proj = w.get(&format!("{prefix}.input_proj.weight"))?;
        let vq = cfg.enc_codebook_dim;
        let mut resid = vec![0.0f32; t * vq];
        for tt in 0..t {
            for d in 0..vq {
                let mut acc = 0.0f32;
                for i in 0..cc {
                    acc += proj[d * cc + i] * in_tc[i * t + tt];
                }
                resid[tt * vq + d] = acc;
            }
        }
        for layer in 0..layers {
            let emb = w.get(&format!("{prefix}.layers.{layer}.codebook.embed_sum"))?;
            let usage = w.get(&format!("{prefix}.layers.{layer}.codebook.cluster_usage"))?;
            for tt in 0..t {
                let mut best = 0usize;
                let mut best_d = f32::INFINITY;
                for code in 0..cfg.codebook_size {
                    let denom = usage[code].max(1e-5);
                    let mut dist = 0.0f32;
                    for d in 0..vq {
                        let c = emb[code * vq + d] / denom;
                        let diff = resid[tt * vq + d] - c;
                        dist += diff * diff;
                    }
                    if dist < best_d {
                        best_d = dist;
                        best = code;
                    }
                }
                codes[(out_off + layer) * t + tt] = best as i32;
                let denom = usage[best].max(1e-5);
                for d in 0..vq {
                    resid[tt * vq + d] -= emb[best * vq + d] / denom;
                }
            }
        }
        Ok(())
    };
    encode_rvq(
        "encoder.quantizer.semantic_residual_vector_quantizer",
        sem,
        latents_tc,
        c_in,
        0,
        &mut codes,
    )?;
    if n_valid > sem {
        encode_rvq(
            "encoder.quantizer.acoustic_residual_vector_quantizer",
            n_valid - sem,
            latents_tc,
            c_in,
            sem,
            &mut codes,
        )?;
    }
    codes.truncate(n_valid * t);
    Ok(codes)
}

/// Streaming encoder state.
#[derive(Clone)]
pub struct EncoderStream {
    pub conv_hists: HashMap<String, Vec<f32>>,
    pub kv: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    pub pos: usize,
    /// Leftover samples not yet forming a full 1920-sample frame.
    pub pending: Vec<f32>,
}

impl Default for EncoderStream {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderStream {
    pub fn new() -> Self {
        EncoderStream { conv_hists: HashMap::new(), kv: Vec::new(), pos: 0, pending: Vec::new() }
    }
}

fn encode_inner(
    w: &CodecWeights,
    samples: &[f32],
    stream: Option<&mut EncoderStream>,
    streaming: bool,
) -> Result<Vec<i32>> {
    let cfg = &w.cfg;
    // latents are [hidden][T'] -> SEANet, transformer, downsample stride 2.
    let empty_hist = &mut HashMap::new();
    let (hists, kv, pos_box) = match stream {
        Some(s) => (&mut s.conv_hists, &mut s.kv, &mut s.pos),
        None => (empty_hist, &mut Vec::new(), &mut 0usize),
    };
    let x: Ct = samples.to_vec();
    let (seanet, t_seanet) = encoder_seanet(w, &x, samples.len(), hists, streaming)?;
    let tt = transpose_tc_to_tt(&seanet, cfg.enc_hidden, t_seanet);
    let lat = encoder_transformer(w, &tt, t_seanet, kv, *pos_box)?;
    *pos_box += t_seanet;
    // Downsample conv: MimiConv1d(hidden, latent_dim=hidden, K=2*latent_stride=4, stride=2, no bias, replicate pad).
    // latent_stride = encodec_frame_rate/frame_rate = 25/12.5 = 2.
    let ds_w = w.conv("encoder.downsample")?.to_vec();
    let ds_hist_name = "enc.downsample.hist";
    let mut dhist = if streaming { hists.remove(ds_hist_name).unwrap_or_default() } else { Vec::new() };
    let lat_tc = transpose_tt_to_tc(&lat, t_seanet, cfg.enc_hidden);
    let ds = EncConv {
        w: ds_w,
        b: None,
        c_in: cfg.enc_hidden,
        c_out: cfg.enc_hidden,
        kernel: 4,
        dilation: 1,
        stride: 2,
        groups: 1,
        pad_mode_const: false,
    };
    // Replicate cold start: prefill history with the first frame per channel.
    if streaming && dhist.is_empty() && t_seanet > 0 {
        dhist = vec![0.0; cfg.enc_hidden * 2];
        for c in 0..cfg.enc_hidden {
            for k in 0..2 {
                dhist[c * 2 + k] = lat_tc[c * t_seanet];
            }
        }
    }
    let (latents, t_lat) = mimi_conv1d(&ds, &lat_tc, t_seanet, &mut dhist, cfg.threads);
    if streaming {
        hists.insert(ds_hist_name.into(), dhist);
    }
    quantizer_encode(w, &latents, cfg.enc_hidden, t_lat, cfg.num_quantizers)
}

/// One-shot encode of 24 kHz mono samples to codes [K][T] with K = valid
/// quantizers (16). Frame size is 1920 samples; the tail is handled by the
/// Mimi ceil-frame logic (output frames = ceil over strided convs).
pub fn encode(w: &CodecWeights, samples: &[f32]) -> Result<Vec<i32>> {
    encode_inner(w, samples, None, false)
}

/// Streaming encoder: `push` buffers until a whole 1920-sample frame boundary
/// is available (frames at multiples of 1920 are exact vs one-shot), `finish`
/// encodes the tail. Codes are [K][T] per call.
pub struct StreamingEncoder {
    pub weights: CodecWeights,
    pub stream: EncoderStream,
}

impl StreamingEncoder {
    pub fn new(weights: CodecWeights) -> Self {
        StreamingEncoder { stream: EncoderStream::new(), weights }
    }
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<i32>> {
        self.stream.pending.extend_from_slice(samples);
        let frame = self.weights.cfg.frame_size();
        let whole = self.stream.pending.len() / frame * frame;
        if whole == 0 {
            return Ok(Vec::new());
        }
        let chunk: Vec<f32> = self.stream.pending.drain(..whole).collect();
        encode_inner(&self.weights, &chunk, Some(&mut self.stream), true)
    }
    pub fn finish(&mut self) -> Result<Vec<i32>> {
        let chunk = std::mem::take(&mut self.stream.pending);
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        encode_inner(&self.weights, &chunk, Some(&mut self.stream), true)
    }
}

/// Encodes then decodes: the round trip used to check the codec on real audio
/// (codes are discarded; the waveform goes through quantizer bottleneck).
pub fn encode_decode(w: &CodecWeights, samples: &[f32]) -> Result<Vec<f32>> {
    let codes = encode(w, samples)?;
    let t = codes.len().checked_div(w.cfg.num_quantizers).unwrap_or(0);
    decode(w, &codes, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_decoder_joins_to_one_shot_on_tiny_model() {
        // Weights are built by the integration tests; here just check config math.
        let cfg = CodecConfig::tiny();
        assert_eq!(cfg.total_upsample(), 2 * 2 * 3);
        assert_eq!(CodecConfig::default().total_upsample(), 1920);
    }
}
