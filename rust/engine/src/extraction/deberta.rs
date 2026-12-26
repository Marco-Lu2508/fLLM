//! DeBERTa-v2 encoder with disentangled relative attention (p2c + c2p).
//!
//! Mirrors transformers' DebertaV2Model for the configurations of the
//! GLiNER2 span checkpoints: no learned absolute positions
//! (`position_biased_input: false`), no token types (`type_vocab_size: 0`),
//! shared attention key (`share_att_key: true`), 256 log position buckets,
//! `norm_rel_ebd: layer_norm`. GELU (exact erf) feed-forward, post-norm.
//! CPU only for now; `set_device` mirrors `BertEncoder::set_device`.
use super::heads::{f32_tensor, linear_from};
use crate::compute::{LayerNorm, Linear, Tensor};
use serde_json::Value;
use std::collections::HashMap;

pub(crate) type Store = HashMap<String, fllm_checkpoint::safetensors::Tensor>;

fn norm_from(store: &Store, base: &str, hidden: usize, eps: f32) -> Result<LayerNorm, String> {
    let w = f32_tensor(store, &format!("{base}.weight"), &[hidden])?;
    let b = f32_tensor(store, &format!("{base}.bias"), &[hidden])?;
    Ok(LayerNorm::from_parts(w, b, eps))
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    out_norm: LayerNorm,
    up: Linear,
    down: Linear,
    ffn_norm: LayerNorm,
}

/// Relative-position buckets: transformers `make_log_bucket_position` with
/// bucket_size = position_buckets, max_position = max_relative_positions
/// (512 here). Returns bucket ids in [-128, 127] for rel = q - k.
fn bucket(rel: i32, buckets: i32, max_pos: i32) -> i32 {
    // transformers make_log_bucket_position (float32 tensor math):
    //   sign = sign(rel); mid = buckets//2 = 128
    //   abs_pos = mid-1 where -mid < rel < mid else |rel|
    //   log_pos = ceil(log(abs_pos/mid) / log((max_pos-1)/mid) * (mid-1)) + mid
    //             (with abs_pos a float tensor; log(0) = -inf when abs_pos==0)
    //   bucket = rel if |rel| <= mid else log_pos*sign
    // The comparisons and the log use float values; rel itself stays integer.
    let mid = buckets / 2;
    if rel.abs() <= mid {
        return rel;
    }
    let sign = rel.signum() as f32;
    let abs_pos = rel.abs() as f32;
    let mid_f = mid as f32;
    let log_pos = ((abs_pos / mid_f).ln() / (((max_pos - 1) as f32 / mid_f).ln()) * (mid_f - 1.0)).ceil() + mid_f;
    (log_pos * sign) as i32
}

pub struct DebertaEncoder {
    word_embeddings: Tensor,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    /// Per-layer projections of the normed relative embeddings, computed
    /// once at load: they depend only on the weights. Each entry is
    /// [2*buckets, hidden]; a request slices the rows of its head out of
    /// these without copying whole rows.
    rel_pos_q: Vec<Tensor>,
    rel_pos_k: Vec<Tensor>,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers_count: usize,
    pub max_position: usize,
    pub position_buckets: usize,
    pub config: Value,
    pool: std::sync::Arc<rayon::ThreadPool>,
}

impl DebertaEncoder {
    pub fn load(store: &Store, cfg: &Value, threads: usize) -> Result<Self, String> {
        let hidden = cfg.get("hidden_size").and_then(Value::as_u64).ok_or("hidden_size missing")? as usize;
        let heads = cfg.get("num_attention_heads").and_then(Value::as_u64).ok_or("num_attention_heads missing")? as usize;
        let layers_count = cfg.get("num_hidden_layers").and_then(Value::as_u64).ok_or("num_hidden_layers missing")? as usize;
        let inter = cfg.get("intermediate_size").and_then(Value::as_u64).ok_or("intermediate_size missing")? as usize;
        let vocab = cfg.get("vocab_size").and_then(Value::as_u64).ok_or("vocab_size missing")? as usize;
        let eps = cfg.get("layer_norm_eps").and_then(Value::as_f64).unwrap_or(1e-7) as f32;
        let max_position = cfg.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(512) as usize;
        let buckets = cfg.get("position_buckets").and_then(Value::as_u64).unwrap_or(256) as usize;
        if !hidden.is_multiple_of(heads) || hidden == 0 || heads == 0 {
            return Err("invalid DeBERTa dimensions".into());
        }
        if cfg.get("position_biased_input").and_then(Value::as_bool) == Some(true) {
            return Err("position_biased_input=true is not supported (GLiNER2 checkpoints use false)".into());
        }
        if cfg.get("type_vocab_size").and_then(Value::as_u64).unwrap_or(0) > 0 {
            return Err("type_vocab_size > 0 is not supported".into());
        }
        let pos_att: Vec<String> = cfg.get("pos_att_type").and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        if pos_att.len() != 2 || !pos_att.contains(&"p2c".to_string()) || !pos_att.contains(&"c2p".to_string()) {
            return Err(format!("unsupported pos_att_type {pos_att:?}; expected [p2c, c2p]"));
        }
        if cfg.get("share_att_key").and_then(Value::as_bool) != Some(true) {
            return Err("share_att_key=false is not supported".into());
        }
        if cfg.get("relative_attention").and_then(Value::as_bool) != Some(true) {
            return Err("relative_attention=false is not supported".into());
        }
        if cfg.get("hidden_act").and_then(Value::as_str).unwrap_or("gelu") != "gelu" {
            return Err("only gelu hidden_act is supported".into());
        }
        let word = f32_tensor(store, "encoder.embeddings.word_embeddings.weight", &[vocab, hidden])?;
        let emb_norm = norm_from(store, "encoder.embeddings.LayerNorm", hidden, eps)?;
        let rel_norm = norm_from(store, "encoder.encoder.LayerNorm", hidden, eps)?;
        let rel = f32_tensor(store, "encoder.encoder.rel_embeddings.weight", &[buckets * 2, hidden])?;
        let mut layers = Vec::with_capacity(layers_count);
        for i in 0..layers_count {
            let p = format!("encoder.encoder.layer.{i}");
            layers.push(Layer {
                q: linear_from(store, &format!("{p}.attention.self.query_proj"), hidden, hidden)?,
                k: linear_from(store, &format!("{p}.attention.self.key_proj"), hidden, hidden)?,
                v: linear_from(store, &format!("{p}.attention.self.value_proj"), hidden, hidden)?,
                out: linear_from(store, &format!("{p}.attention.output.dense"), hidden, hidden)?,
                out_norm: norm_from(store, &format!("{p}.attention.output.LayerNorm"), hidden, eps)?,
                up: linear_from(store, &format!("{p}.intermediate.dense"), inter, hidden)?,
                down: linear_from(store, &format!("{p}.output.dense"), hidden, inter)?,
                ffn_norm: norm_from(store, &format!("{p}.output.LayerNorm"), hidden, eps)?,
            });
        }
        let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads.clamp(1, 256)).build().map_err(|e| e.to_string())?);
        // Normed relative embeddings and their Q/K projections depend only
        // on the weights: compute them once here instead of per request.
        let mut rel_normed = rel.clone();
        rel_norm.apply(&mut rel_normed);
        let mut rel_pos_q = Vec::with_capacity(layers.len());
        let mut rel_pos_k = Vec::with_capacity(layers.len());
        for layer in &layers {
            let q_full = layer.q.forward(&rel_normed)?;
            let k_full = layer.k.forward(&rel_normed)?;
            rel_pos_q.push(Tensor { shape: vec![hidden, buckets * 2], data: q_full });
            rel_pos_k.push(Tensor { shape: vec![hidden, buckets * 2], data: k_full });
        }
        Ok(Self {
            word_embeddings: Tensor { shape: vec![hidden, vocab], data: word },
            emb_norm,
            layers,
            rel_pos_q,
            rel_pos_k,
            hidden,
            heads,
            head_dim: hidden / heads,
            layers_count,
            max_position,
            position_buckets: buckets,
            config: cfg.clone(),
            pool,
        })
    }

    /// CPU only: a graphics card is refused with a clear sentence and the
    /// model runs on the CPU (the `BertEncoder` helper path for `cuda`/`hip`
    /// does the same). Portable GPU backends go through `Linear::enable_gpu`
    /// when the `rust-gpu` feature is compiled in.
    pub fn set_device(&mut self, device: &str) -> Result<(), String> {
        if matches!(device, "cpu" | "auto") {
            return Ok(());
        }
        if crate::encoder::helper_model_uses_gpu(device) {
            #[cfg(feature = "rust-gpu")]
            {
                let context = crate::gpu::GpuContext::new(device)?;
                for layer in &mut self.layers {
                    for lin in [&mut layer.q, &mut layer.k, &mut layer.v, &mut layer.out, &mut layer.up, &mut layer.down] {
                        lin.enable_gpu(&context)?;
                    }
                }
                return Ok(());
            }
            #[cfg(not(feature = "rust-gpu"))]
            return Err(format!("extraction models run on the CPU in this build: device {device} needs the rust-gpu feature (use --device cpu)"));
        }
        eprintln!("[fllm-rs] extraction models run on the CPU ({device} is used for the language model only)");
        Ok(())
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    pub fn pool(&self) -> std::sync::Arc<rayon::ThreadPool> {
        self.pool.clone()
    }

    /// Per-stage timings of the last `forward` call (nanoseconds), for the
    /// ignored profile test and the `FLLM_EXTRACT_PROFILE=1` debug output.
    pub fn last_profile(&self) -> Recorder {
        PROFILE.with(|c| c.borrow().clone())
    }

    /// Full forward pass for one unpadded sequence (no CLS/SEP added here), on the rayon pool of the caller.
    pub fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_cancelled(input_ids, None)
    }

    /// Like [`Self::forward`]; `cancelled`, when set, ends the pass between two layers with an error.
    pub fn forward_cancelled(&self, input_ids: &[u32], cancelled: Option<&std::sync::atomic::AtomicBool>) -> Result<Vec<f32>, String> {
        if input_ids.is_empty() {
            return Err("encoder input is empty".into());
        }
        if input_ids.len() > self.max_position {
            return Err(format!("sequence length {} exceeds max_position_embeddings {}", input_ids.len(), self.max_position));
        }
        let (hidden, heads, hd, n) = (self.hidden, self.heads, self.head_dim, input_ids.len());
        let slots = Slots::new(n, self.position_buckets as i32, self.max_position as i32);
        let mut prof = Recorder::default();
        let started = std::time::Instant::now();
        let mut x = vec![0.0f32; n * hidden];
        for (row, &id) in x.chunks_exact_mut(hidden).zip(input_ids) {
            let id = id as usize;
            if id >= self.word_embeddings.shape[1] {
                return Err(format!("token id {id} outside vocabulary"));
            }
            row.copy_from_slice(&self.word_embeddings.data[id * hidden..(id + 1) * hidden]);
        }
        self.emb_norm.apply(&mut x);
        prof.embed_ns = started.elapsed().as_nanos() as u64;
        // Each head keeps its buffers for all layers. Exactly one thread works on a head at a time.
        let scratch: Vec<std::sync::Mutex<HeadScratch>> = (0..heads).map(|_| std::sync::Mutex::new(HeadScratch::new(n, hd, slots.rows.len()))).collect();
        let mut attn = vec![0.0f32; n * hidden];
        for (li, layer) in self.layers.iter().enumerate() {
            if cancelled.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                return Err("extraction cancelled".into());
            }
            let started = std::time::Instant::now();
            let (q, k, v) = (layer.q.forward(&x)?, layer.k.forward(&x)?, layer.v.forward(&x)?);
            prof.linear_ns += started.elapsed().as_nanos() as u64;
            let started = std::time::Instant::now();
            // The heads share the threads; the products of one head stay on one thread.
            crate::cpu_spin::for_each(heads, |h| {
                let mut head = scratch[h].lock().unwrap_or_else(|e| e.into_inner());
                crate::cpu_spin::serial(|| head.run([&q, &k, &v], [&self.rel_pos_q[li].data, &self.rel_pos_k[li].data], &slots, h, hidden, hd));
            });
            for (h, head) in scratch.iter().enumerate() {
                let head = head.lock().unwrap_or_else(|e| e.into_inner());
                for (row, part) in attn.chunks_exact_mut(hidden).zip(head.out.chunks_exact(hd)) {
                    row[h * hd..(h + 1) * hd].copy_from_slice(part);
                }
            }
            prof.attn_wall_ns += started.elapsed().as_nanos() as u64;
            let started = std::time::Instant::now();
            crate::compute::add(&mut x, &layer.out.forward(&attn)?);
            layer.out_norm.apply(&mut x);
            let mut f = layer.up.forward(&x)?;
            prof.linear_ns += started.elapsed().as_nanos() as u64;
            let started = std::time::Instant::now();
            let chunk = f.len().div_ceil(rayon::current_num_threads()).max(8192);
            crate::cpu_spin::chunks_mut(&mut f, chunk, |_, part| crate::cpu_elementwise::gelu(part));
            prof.gelu_ns += started.elapsed().as_nanos() as u64;
            let started = std::time::Instant::now();
            crate::compute::add(&mut x, &layer.down.forward(&f)?);
            layer.ffn_norm.apply(&mut x);
            prof.linear_ns += started.elapsed().as_nanos() as u64;
        }
        for head in &scratch {
            let time = &head.lock().unwrap_or_else(|e| e.into_inner()).time;
            prof.pack_ns += time.pack_ns;
            prof.attn_ns += time.attn_ns;
            prof.position_ns += time.position_ns;
            prof.softmax_ns += time.softmax_ns;
            prof.pv_ns += time.pv_ns;
        }
        if std::env::var_os("FLLM_EXTRACT_PROFILE").is_some() {
            eprintln!("[extract-profile] n={n} {prof:?}");
        }
        PROFILE.with(|c| *c.borrow_mut() = prof);
        Ok(x)
    }
}

/// The rows of the relative position table that a sequence of `n` tokens uses. Offsets up to half the buckets
/// have a row each, the ones beyond share theirs in runs that get longer with the distance.
struct Slots {
    /// Rows of the table, in the order of their first offset.
    rows: Vec<usize>,
    /// Index into `rows` for the offsets `-(n - 1)..n`.
    of_offset: Vec<usize>,
    /// `(slot, first offset, last offset)` of the runs outside `-near..=near`.
    runs: Vec<(usize, i32, i32)>,
    near: i32,
    n: i32,
}

impl Slots {
    fn new(n: usize, buckets: i32, max_relative: i32) -> Self {
        let n = n as i32;
        let near = buckets / 2;
        let mut rows: Vec<usize> = Vec::new();
        let mut of_offset = Vec::with_capacity(2 * n as usize - 1);
        let mut runs: Vec<(usize, i32, i32)> = Vec::new();
        for offset in 1 - n..n {
            let row = (bucket(offset, buckets, max_relative) + buckets).clamp(0, 2 * buckets - 1) as usize;
            // The rows grow with the offset, so an equal one is always the last.
            if rows.last() != Some(&row) {
                rows.push(row);
            }
            let slot = rows.len() - 1;
            of_offset.push(slot);
            if offset.abs() > near {
                match runs.last_mut() {
                    Some((last, _, end)) if *last == slot && *end == offset - 1 => *end = offset,
                    _ => runs.push((slot, offset, offset)),
                }
            }
        }
        Self { rows, of_offset, runs, near, n }
    }
}

/// Buffers of one attention head.
struct HeadScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    /// `[hd, n]`: the values as columns.
    vt: Vec<f32>,
    pos_q: Vec<f32>,
    pos_k: Vec<f32>,
    /// `[n, slots]`: query times the position keys.
    c2p: Vec<f32>,
    /// `[slots, n]`: position queries times the keys.
    p2c: Vec<f32>,
    scores: Vec<f32>,
    /// `[n, hd]`: the result.
    out: Vec<f32>,
    time: Recorder,
}

impl HeadScratch {
    fn new(n: usize, hd: usize, slots: usize) -> Self {
        let zeros = |len: usize| vec![0.0f32; len];
        Self {
            q: zeros(n * hd),
            k: zeros(n * hd),
            vt: zeros(n * hd),
            pos_q: zeros(slots * hd),
            pos_k: zeros(slots * hd),
            c2p: zeros(n * slots),
            p2c: zeros(slots * n),
            scores: zeros(n * n),
            out: zeros(n * hd),
            time: Recorder::default(),
        }
    }

    /// Head `h` of one layer: `softmax((q k^T + q pos_k^T + pos_q k^T) / sqrt(3 hd)) v`.
    fn run(&mut self, qkv: [&[f32]; 3], positions: [&[f32]; 2], slots: &Slots, h: usize, hidden: usize, hd: usize) {
        let n = slots.n as usize;
        let count = slots.rows.len();
        let base = h * hd;
        let started = std::time::Instant::now();
        for i in 0..n {
            let from = i * hidden + base;
            self.q[i * hd..(i + 1) * hd].copy_from_slice(&qkv[0][from..from + hd]);
            self.k[i * hd..(i + 1) * hd].copy_from_slice(&qkv[1][from..from + hd]);
            for (d, value) in qkv[2][from..from + hd].iter().enumerate() {
                self.vt[d * n + i] = *value;
            }
        }
        for (slot, row) in slots.rows.iter().enumerate() {
            let from = row * hidden + base;
            self.pos_q[slot * hd..(slot + 1) * hd].copy_from_slice(&positions[0][from..from + hd]);
            self.pos_k[slot * hd..(slot + 1) * hd].copy_from_slice(&positions[1][from..from + hd]);
        }
        let packed = std::time::Instant::now();
        crate::cpu_float::matmul_bt(&self.q, &self.k, &mut self.scores, n, hd, n);
        crate::cpu_float::matmul_bt(&self.q, &self.pos_k, &mut self.c2p, n, hd, count);
        crate::cpu_float::matmul_bt(&self.pos_q, &self.k, &mut self.p2c, count, hd, n);
        let multiplied = std::time::Instant::now();
        let scale = 1.0 / (hd as f32 * 3.0).sqrt();
        for qi in 0..n {
            let row = &mut self.scores[qi * n..(qi + 1) * n];
            let c2p = &self.c2p[qi * count..(qi + 1) * count];
            let at = |key: i32| key.clamp(0, slots.n) as usize;
            for &(slot, first, last) in &slots.runs {
                let (lo, hi) = (at(qi as i32 - last), at(qi as i32 - first + 1));
                if lo < hi {
                    for (score, p2c) in row[lo..hi].iter_mut().zip(&self.p2c[slot * n + lo..slot * n + hi]) {
                        *score += c2p[slot] + p2c;
                    }
                }
            }
            // Near the query each offset has its own slot: one slot down for each key up.
            let (lo, hi) = (at(qi as i32 - slots.near), at(qi as i32 + slots.near + 1));
            let top = slots.of_offset[qi + n - 1 - lo];
            for (step, score) in row[lo..hi].iter_mut().enumerate() {
                let slot = top - step;
                *score += c2p[slot] + self.p2c[slot * n + lo + step];
            }
            for score in row.iter_mut() {
                *score *= scale;
            }
        }
        let placed = std::time::Instant::now();
        for row in self.scores.chunks_exact_mut(n) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let inverse = 1.0 / crate::cpu_elementwise::exp_shifted(row, max);
            for p in row {
                *p *= inverse;
            }
        }
        let normalised = std::time::Instant::now();
        crate::cpu_float::matmul_bt(&self.scores, &self.vt, &mut self.out, n, n, hd);
        let nanos = |from: std::time::Instant, to: std::time::Instant| (to - from).as_nanos() as u64;
        self.time.pack_ns += nanos(started, packed);
        self.time.attn_ns += nanos(packed, multiplied);
        self.time.position_ns += nanos(multiplied, placed);
        self.time.softmax_ns += nanos(placed, normalised);
        self.time.pv_ns += nanos(normalised, std::time::Instant::now());
    }
}

/// Timings of one encoder pass in nanoseconds. `embed`, `linear`, `attn_wall` and `gelu` are elapsed time and
/// add up to the pass; the others are parts of the attention, summed over the heads (that is, over threads).
#[derive(Clone, Default, Debug)]
pub struct Recorder {
    pub embed_ns: u64,
    pub linear_ns: u64,
    pub attn_wall_ns: u64,
    pub gelu_ns: u64,
    /// Rows of the head copied out of the projections and the position table.
    pub pack_ns: u64,
    /// The three products of queries and keys with each other and with the positions.
    pub attn_ns: u64,
    /// Position scores added to the content scores.
    pub position_ns: u64,
    pub softmax_ns: u64,
    /// Probabilities times values.
    pub pv_ns: u64,
}

thread_local! {
    static PROFILE: std::cell::RefCell<Recorder> = std::cell::RefCell::new(Recorder::default());
}

