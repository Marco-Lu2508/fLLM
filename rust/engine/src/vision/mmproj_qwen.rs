//! llama.cpp mmproj loader for the Qwen3-VL-shaped tower (Qwen3.5 / Qwen3.6 / Flash-Next).
//!
//! A mmproj GGUF (`general.architecture = clip`, `clip.projector_type = qwen3vl_merger`)
//! stores the tower in the clip layout: `v.blk.N.attn_qkv`, `v.blk.N.attn_out`,
//! `v.blk.N.ffn_up` / `ffn_down`, `v.blk.N.ln1` / `ln2`, the split temporal patch embedding
//! `v.patch_embd.weight` + `v.patch_embd.weight.1` (one per temporal slice), the learned
//! position table `v.position_embd.weight` in `[hidden, grid]` layout, the post-shuffle
//! merger norm `v.post_ln` and the merger MLP `mm.0` / `mm.2`. This module reads that
//! layout into the same `QwenVlEncoder` arithmetic the HF-converted tower uses, so both
//! sources give the same embeddings (up to the stored precision).
use super::mrope::{qwen_positions, MediaSpan, MropePositions};
use super::preprocess::{self, MediaLimits};
use super::{EncodedMedia, MediaKind, MultimodalEncoder};
use crate::compute::{self, LayerNorm, Linear, Tensor};
use fllm_gguf_probe::MappedGguf;
use rayon::prelude::*;
use serde_json::Value;

/// One mmproj tower block (LayerNorm + fused QKV + projection + plain MLP).
struct ClipBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// tanh-GELU of the Qwen3-VL tower (`clip.use_gelu` in the file).
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// The mmproj Qwen3-VL-shaped encoder. `image_token_id` / `video_token_id` come from the
/// language model's template contract; the caller (`load_mmproj`) supplies them.
pub struct MmprojQwenEncoder {
    dim: usize,
    heads: usize,
    patch: usize,
    temporal: usize,
    merge: usize,
    out_dim: usize,
    pos_side: usize,
    patch_embed: Linear,
    pos_embed: Vec<f32>,
    blocks: Vec<ClipBlock>,
    post_ln: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    mean: [f32; 3],
    std: [f32; 3],
    min_pixels: usize,
    max_pixels: usize,
    image_token_id: i64,
    video_token_id: Option<i64>,
    pool: rayon::ThreadPool,
}

fn meta_u64(meta: &serde_json::Map<String, Value>, key: &str) -> Result<usize, String> {
    meta.get(key)
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("missing/invalid mmproj metadata {key}"))
}

fn meta_triple(meta: &serde_json::Map<String, Value>, key: &str) -> Result<[f32; 3], String> {
    let a = meta
        .get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("invalid mmproj metadata {key}"))?;
    let mut out = [0.0; 3];
    for (o, v) in out.iter_mut().zip(a) {
        *o = v.as_f64().ok_or("invalid image mean/std")? as f32;
    }
    Ok(out)
}

impl MmprojQwenEncoder {
    /// Loads a mmproj file of the `qwen3vl_merger` projector type.
    ///
    /// `image_token_id` / `video_token_id` are the placeholder ids of the language model
    /// (the mmproj file does not store them).
    pub fn load(path: &str, image_token_id: i64, video_token_id: Option<i64>, threads: usize, device: &str) -> Result<Self, String> {
        let mapping = MappedGguf::open(path).map_err(|e| e.to_string())?;
        Self::from_mapping(&mapping, image_token_id, video_token_id, threads, device)
    }

    pub fn from_mapping(
        mapping: &MappedGguf,
        image_token_id: i64,
        video_token_id: Option<i64>,
        threads: usize,
        device: &str,
    ) -> Result<Self, String> {
        let meta = &mapping.index().metadata;
        if meta.get("clip.projector_type").and_then(Value::as_str) != Some("qwen3vl_merger") {
            return Err("mmproj projector is not qwen3vl_merger".into());
        }
        let dim = meta_u64(meta, "clip.vision.embedding_length")?;
        let out_dim = meta_u64(meta, "clip.vision.projection_dim")?;
        let mlp_hidden = meta_u64(meta, "clip.vision.feed_forward_length")?;
        let depth = meta_u64(meta, "clip.vision.block_count")?;
        let heads = meta_u64(meta, "clip.vision.attention.head_count")?;
        let patch = meta_u64(meta, "clip.vision.patch_size")?;
        let merge = meta_u64(meta, "clip.vision.spatial_merge_size").unwrap_or(2);
        let eps = meta
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        if dim % heads != 0 || (dim / heads) % 4 != 0 || depth > 128 || dim > 8192 || merge == 0 {
            return Err("unsupported mmproj vision dimensions".into());
        }
        let temporal = 2usize;
        // Split temporal patch embedding: `v.patch_embd.weight` holds slice 0 and
        // `v.patch_embd.weight.1` slice 1 of the Conv3d kernel [temporal][patch][patch][in][out]
        // flattened as [out, rest]. Concatenating the two along the flattened input axis in
        // temporal order gives the matrix over `channel x temporal x patch x patch` patches
        // that `preprocess::qwen_patches` produces (channel-major, then temporal).
        let has = |name: &str| mapping.index().tensors.iter().any(|t| t.name == name);
        let patch_len = 3 * patch * patch;
        let mut patch_data = Vec::with_capacity(patch_len * temporal * dim);
        let mut patch_bias: Option<Vec<f32>> = None;
        for t in 0..temporal {
            let name = if t == 0 {
                "v.patch_embd.weight".to_owned()
            } else {
                format!("v.patch_embd.weight.{t}")
            };
            if !has(&name) {
                return Err(format!("missing mmproj tensor {name}"));
            }
            let w = Tensor::load(mapping, &name)?;
            if w.shape != [patch, patch, 3, dim] {
                return Err(format!("invalid patch embedding shape for {name}: {:?}", w.shape));
            }
            // GGUF stores dims innermost-first: [patch, patch, 3, out]. The flattened rows
            // are (y, x, c) innermost; `qwen_patches` is (c, t, y, x). Reorder per output.
            // Data layout: index = ((out * 3 + c) * patch + y) * patch + x.
            let mut slice = vec![0.0f32; patch_len * dim];
            for o in 0..dim {
                for c in 0..3 {
                    for y in 0..patch {
                        for x in 0..patch {
                            let src = ((o * 3 + c) * patch + y) * patch + x;
                            // patch row (channel-major, temporal after channel): c * temporal * patch^2
                            let dst = o * patch_len + (c * temporal + t) * patch * patch + y * patch + x;
                            slice[dst] = w.data[src];
                        }
                    }
                }
            }
            patch_data.extend_from_slice(&slice);
        }
        if has("v.patch_embd.bias") {
            patch_bias = Some(Tensor::load(mapping, "v.patch_embd.bias")?.data);
        }
        let mut patch_embed = Linear::from_parts(
            Tensor { shape: vec![patch_len * temporal, dim], data: patch_data },
            dim,
            patch_len * temporal,
            patch_bias,
        )?;
        patch_embed.enable_fast_cpu();

        let pos = Tensor::load(mapping, "v.position_embd.weight")?;
        if pos.shape.len() != 2 || pos.shape[0] != dim {
            return Err(format!("invalid position embedding shape: {:?}", pos.shape));
        }
        let pos_side = (pos.shape[1] as f64).sqrt().round() as usize;
        if pos_side * pos_side != pos.shape[1] {
            return Err("position embedding table must be square".into());
        }
        let pos_embed = pos.data;

        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("v.blk.{i}");
            let mut qkv = Linear::load(mapping, &format!("{p}.attn_qkv"), 3 * dim, dim)?;
            let mut proj = Linear::load(mapping, &format!("{p}.attn_out"), dim, dim)?;
            let mut fc1 = Linear::load(mapping, &format!("{p}.ffn_up"), mlp_hidden, dim)?;
            let mut fc2 = Linear::load(mapping, &format!("{p}.ffn_down"), dim, mlp_hidden)?;
            for linear in [&mut qkv, &mut proj, &mut fc1, &mut fc2] {
                linear.enable_fast_cpu();
            }
            blocks.push(ClipBlock {
                norm1: LayerNorm::load(mapping, &format!("{p}.ln1"), dim, eps)?,
                norm2: LayerNorm::load(mapping, &format!("{p}.ln2"), dim, eps)?,
                qkv,
                proj,
                fc1,
                fc2,
            });
        }
        let post_ln = LayerNorm::load(mapping, "v.post_ln", dim, eps)?;
        let merged = dim * merge * merge;
        let mut merger_fc1 = Linear::load(mapping, "mm.0", merged, merged)?;
        let mut merger_fc2 = Linear::load(mapping, "mm.2", out_dim, merged)?;
        merger_fc1.enable_fast_cpu();
        merger_fc2.enable_fast_cpu();

        let cpu_threads = if !crate::encoder::helper_model_uses_gpu(device) && threads <= 1 {
            std::thread::available_parallelism().map_or(threads, usize::from).min(16)
        } else {
            threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cpu_threads.clamp(1, 256))
            .build()
            .map_err(|e| e.to_string())?;
        let mut encoder = Self {
            dim,
            heads,
            patch,
            temporal,
            merge,
            out_dim,
            pos_side,
            patch_embed,
            pos_embed,
            blocks,
            post_ln,
            merger_fc1,
            merger_fc2,
            mean: meta_triple(meta, "clip.vision.image_mean").unwrap_or([0.5, 0.5, 0.5]),
            std: meta_triple(meta, "clip.vision.image_std").unwrap_or([0.5, 0.5, 0.5]),
            // The mmproj file carries no pixel bounds; use the Qwen3-VL processor defaults
            // (the server limit in `pixel_bounds` then applies on top).
            min_pixels: 65536,
            max_pixels: 16777216,
            image_token_id,
            video_token_id,
            pool,
        };
        encoder.set_device(device)?;
        Ok(encoder)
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
            self.patch_embed.enable_gpu(&gpu)?;
            self.merger_fc1.enable_gpu(&gpu)?;
            self.merger_fc2.enable_gpu(&gpu)?;
            for b in &mut self.blocks {
                for linear in [&mut b.qkv, &mut b.proj, &mut b.fc1, &mut b.fc2] {
                    linear.enable_gpu(&gpu)?;
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "rust-gpu"))]
        Err("vision GPU projections require --features rust-gpu".into())
    }

    fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    /// Rotary angles of the patches of one item, `(rows x head_dim/2)` cosines and sines,
    /// in merge-window order (same rule as the HF tower).
    fn rotary(&self, grid: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
        let [t, gh, gw] = grid;
        let m = self.merge;
        let half = self.head_dim() / 2;
        let lanes = half / 2;
        let inverse: Vec<f32> = (0..lanes).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / half as f32)).collect();
        let mut cos = Vec::with_capacity(t * gh * gw * half);
        let mut sin = Vec::with_capacity(t * gh * gw * half);
        for _ in 0..t {
            for bh in 0..gh / m {
                for bw in 0..gw / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            let (h, w) = ((bh * m + mh) as f32, (bw * m + mw) as f32);
                            for j in 0..half {
                                let position = if j < lanes { h } else { w };
                                let phase = position * inverse[j % lanes];
                                cos.push(phase.cos());
                                sin.push(phase.sin());
                            }
                        }
                    }
                }
            }
        }
        (cos, sin)
    }

    /// Learned position embeddings resampled to the patch grid (bilinear, corners aligned),
    /// rows in merge-window order, repeated for every frame.
    fn interpolated_positions(&self, grid: [usize; 3]) -> Vec<f32> {
        let table = &self.pos_embed;
        let [t, gh, gw] = grid;
        let (m, side, dim) = (self.merge, self.pos_side, self.dim);
        let axis = |size: usize| -> Vec<(usize, usize, f32)> {
            (0..size)
                .map(|i| {
                    let src = i as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
                    let low = src.floor();
                    let lo = (low as usize).min(side - 1);
                    (lo, (lo + 1).min(side - 1), src - low)
                })
                .collect()
        };
        let (rows, cols) = (axis(gh), axis(gw));
        let mut frame = Vec::with_capacity(gh * gw * dim);
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let (y0, y1, fy) = rows[bh * m + mh];
                        let (x0, x1, fx) = cols[bw * m + mw];
                        let weights = [(y0, x0, (1.0 - fy) * (1.0 - fx)), (y0, x1, (1.0 - fy) * fx), (y1, x0, fy * (1.0 - fx)), (y1, x1, fy * fx)];
                        for d in 0..dim {
                            let mut v = 0.0;
                            for (y, x, w) in weights {
                                v += table[(y * side + x) * dim + d] * w;
                            }
                            frame.push(v);
                        }
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(t * frame.len());
        for _ in 0..t {
            out.extend_from_slice(&frame);
        }
        out
    }

    /// Runs the tower over flattened patches (`rows x 3*temporal*patch*patch`, merge-window
    /// order) of one image or clip; one embedding per merged group.
    pub fn encode_patches(&self, patches: &[f32], grid: [usize; 3]) -> Result<Vec<Vec<f32>>, String> {
        let [t, gh, gw] = grid;
        let m = self.merge;
        let rows = t * gh * gw;
        let patch_in = 3 * self.temporal * self.patch * self.patch;
        if rows == 0 || gh % m != 0 || gw % m != 0 || patches.len() != rows * patch_in || patches.iter().any(|v| !v.is_finite()) {
            return Err("invalid vision patches".into());
        }
        self.pool.install(|| {
            let dim = self.dim;
            let unit = m * m;
            let mut x = self.patch_embed.forward(patches)?;
            compute::add(&mut x, &self.interpolated_positions(grid));
            let (cos, sin) = self.rotary(grid);
            let frames: Vec<(usize, usize)> = (0..t).map(|i| (i * gh * gw, gh * gw)).collect();
            for block in &self.blocks {
                let mut normed = x.clone();
                block.norm1.apply(&mut normed);
                let qkv = block.qkv.forward(&normed)?;
                let (mut q, mut k, mut v) = (vec![0.0; rows * dim], vec![0.0; rows * dim], vec![0.0; rows * dim]);
                for r in 0..rows {
                    q[r * dim..(r + 1) * dim].copy_from_slice(&qkv[r * 3 * dim..r * 3 * dim + dim]);
                    k[r * dim..(r + 1) * dim].copy_from_slice(&qkv[r * 3 * dim + dim..r * 3 * dim + 2 * dim]);
                    v[r * dim..(r + 1) * dim].copy_from_slice(&qkv[r * 3 * dim + 2 * dim..(r + 1) * 3 * dim]);
                }
                rotate(&mut q, self.heads, self.head_dim(), &cos, &sin);
                rotate(&mut k, self.heads, self.head_dim(), &cos, &sin);
                let attended = segment_attention(&q, &k, &v, self.heads, self.head_dim(), &frames);
                compute::add(&mut x, &block.proj.forward(&attended)?);
                normed.clone_from(&x);
                block.norm2.apply(&mut normed);
                let mut h = block.fc1.forward(&normed)?;
                h.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
                compute::add(&mut x, &block.fc2.forward(&h)?);
            }
            // merger: norm per token (the post-shuffle norm is over the dim), then the MLP
            // over the shuffled rows, exactly as the HF `use_postshuffle_norm` merger reads
            // the flat token stream: view (-1, hidden), norm, view (-1, hidden * merge^2).
            let mut normed = x.clone();
            self.post_ln.apply(&mut normed);
            let mut y = self.merger_fc1.forward(&normed)?;
            y.par_iter_mut().for_each(|v| *v = compute::gelu(*v));
            let merged = self.merger_fc2.forward(&y)?;
            let out_dim = self.out_dim;
            let units = rows / unit;
            let embeddings: Vec<Vec<f32>> = (0..units).map(|u| merged[u * out_dim..(u + 1) * out_dim].to_vec()).collect();
            if embeddings.iter().flatten().any(|v| !v.is_finite()) {
                return Err("non-finite vision output".into());
            }
            Ok(embeddings)
        })
    }

    fn pixel_bounds(&self, kind: MediaKind) -> (usize, usize) {
        let limit = MediaLimits::get().max_image_pixels;
        let factor = self.patch * self.merge;
        let (min, max) = match kind {
            MediaKind::Image => (self.min_pixels, self.max_pixels),
            MediaKind::Video => (self.min_pixels, self.max_pixels),
        };
        let max = max.min(limit).max(factor * factor);
        (min.min(max), max)
    }

    fn encode_frames(&self, frames: &[image::RgbImage], kind: MediaKind, fps: Option<f32>) -> Result<EncodedMedia, String> {
        let first = frames.first().ok_or("no frames")?;
        let factor = self.patch * self.merge;
        let (min, max) = self.pixel_bounds(kind);
        let (h, w) = preprocess::smart_resize(first.height() as usize, first.width() as usize, factor, min, max)?;
        let resized: Vec<_> = frames.iter().map(|f| preprocess::resize(f, w as u32, h as u32)).collect();
        let (patches, grid) = preprocess::qwen_patches(&resized, self.patch, self.temporal, self.merge, self.mean, self.std)?;
        let embeddings = self.encode_patches(&patches, grid)?;
        let m = self.merge;
        let token_grid = [grid[0], grid[1] / m, grid[2] / m];
        let mut media = EncodedMedia::new(embeddings, token_grid, kind);
        media.fps = fps;
        if kind == MediaKind::Video {
            // Qwen3.5 separates the frames of a clip by their time stamps (the processor
            // rule the HF tower follows): one run per temporal patch.
            let rate = fps.filter(|f| *f > 0.0).unwrap_or(2.0);
            let (tps, count) = (self.temporal, frames.len());
            media.runs = vec![token_grid[1] * token_grid[2]; token_grid[0]];
            media.timestamps = (0..token_grid[0])
                .map(|g| ((g * tps).min(count - 1) + (g * tps + tps - 1).min(count - 1)) as f32 / 2.0 / rate)
                .collect();
        }
        Ok(media)
    }
}

/// Rotates every head of `x` by the per-row angles with the `rotate_half` pairing.
fn rotate(x: &mut [f32], heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    x.par_chunks_mut(heads * head_dim).enumerate().for_each(|(r, row)| {
        let (c, s) = (&cos[r * half..(r + 1) * half], &sin[r * half..(r + 1) * half]);
        for head in row.chunks_exact_mut(head_dim) {
            for j in 0..half {
                let (a, b) = (head[j], head[j + half]);
                head[j] = a * c[j] - b * s[j];
                head[j + half] = b * c[j] + a * s[j];
            }
        }
    });
}

/// Bidirectional attention inside each `(start, len)` segment of rows.
fn segment_attention(q: &[f32], k: &[f32], v: &[f32], heads: usize, head_dim: usize, segments: &[(usize, usize)]) -> Vec<f32> {
    let dim = heads * head_dim;
    let rows = q.len() / dim;
    let mut segment_of = vec![(0usize, 0usize); rows];
    for &(start, len) in segments {
        for item in &mut segment_of[start..start + len] {
            *item = (start, len);
        }
    }
    let scale = (head_dim as f32).sqrt().recip();
    let mut out = vec![0.0f32; q.len()];
    out.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
        let (start, len) = segment_of[i];
        let mut scores = vec![0.0f32; len];
        for h in 0..heads {
            let offset = h * head_dim;
            let query = &q[i * dim + offset..i * dim + offset + head_dim];
            for (j, s) in scores.iter_mut().enumerate() {
                let key = &k[(start + j) * dim + offset..(start + j) * dim + offset + head_dim];
                *s = compute::dot(query, key) * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            let target = &mut row[offset..offset + head_dim];
            for (j, s) in scores.iter().enumerate() {
                let weight = *s / sum;
                let value = &v[(start + j) * dim + offset..(start + j) * dim + offset + head_dim];
                for (t, x) in target.iter_mut().zip(value) {
                    *t += weight * x;
                }
            }
        }
    });
    out
}

impl MultimodalEncoder for MmprojQwenEncoder {
    fn family(&self) -> &'static str {
        "qwen35_vl_mmproj"
    }

    fn output_hidden(&self) -> usize {
        self.out_dim
    }

    fn marker(&self, kind: MediaKind) -> Option<&str> {
        match kind {
            MediaKind::Image => Some("<|image_pad|>"),
            MediaKind::Video => self.video_token_id.map(|_| "<|video_pad|>"),
        }
    }

    fn expand(&self, media: &EncodedMedia) -> String {
        match media.kind {
            MediaKind::Image => "<|image_pad|>".repeat(media.embeddings.len()),
            MediaKind::Video => {
                let per_frame = media.embeddings.len() / media.timestamps.len().max(1);
                media
                    .timestamps
                    .iter()
                    .map(|t| format!("<{t:.1} seconds><|vision_start|>{}<|vision_end|>", "<|video_pad|>".repeat(per_frame)))
                    .collect()
            }
        }
    }

    fn token_id(&self, kind: MediaKind) -> Option<i64> {
        match kind {
            MediaKind::Image => Some(self.image_token_id),
            MediaKind::Video => self.video_token_id,
        }
    }

    fn encode_image(&self, bytes: &[u8]) -> Result<EncodedMedia, String> {
        let image = preprocess::decode_image(bytes)?;
        self.encode_frames(&[image], MediaKind::Image, None)
    }

    fn encode_video(&self, frames: &[Vec<u8>], fps: f32) -> Result<EncodedMedia, String> {
        let limits = MediaLimits::get();
        if frames.is_empty() || frames.len() > limits.max_video_frames {
            return Err(format!("a video needs 1 to {} frames", limits.max_video_frames));
        }
        if self.video_token_id.is_none() {
            return Err("this model has no video token".into());
        }
        let decoded = frames.iter().map(|f| preprocess::decode_image(f)).collect::<Result<Vec<_>, _>>()?;
        self.encode_frames(&decoded, MediaKind::Video, Some(fps))
    }

    fn mrope_layout(&self) -> bool {
        true
    }

    fn positions(&self, total: usize, spans: &[(usize, [usize; 3], &EncodedMedia)]) -> Result<Option<MropePositions>, String> {
        let spans: Vec<MediaSpan> = spans
            .iter()
            .map(|(start, grid, _)| MediaSpan { start: *start, grid: *grid, time_interval: 1.0 })
            .collect();
        qwen_positions(total, &spans).map(Some)
    }
}

