//! Native Rust image encoders: the [`MultimodalEncoder`] interface, the SigLIP/Idefics3 projector
//! of SmolVLM and (in the submodules) the Qwen-VL tower, M-RoPE positions and shared image
//! preprocessing.
use crate::compute::{self, LayerNorm, Linear, Tensor};
use fllm_gguf_probe::MappedGguf;
use serde_json::Value;

pub mod audio;
pub mod media_hash;
pub mod mmproj_qwen;
pub mod mrope;
pub mod pipeline;
pub mod preprocess;
pub mod qwen_vl;
pub mod siglip;

use mrope::MropePositions;

/// One media span of a prompt (placeholder run start and token grid).
pub use mrope::MediaSpan;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

/// The embeddings of one image or clip and the token grid they occupy.
#[derive(Clone, Debug)]
pub struct EncodedMedia {
    /// One embedding per placeholder token, in grid order.
    pub embeddings: Vec<Vec<f32>>,
    /// Token grid (time, height, width) after merging; the product is `embeddings.len()`.
    pub grid: [usize; 3],
    pub kind: MediaKind,
    /// Frame rate of a clip (some families use it for time positions).
    pub fps: Option<f32>,
    /// DeepStack features (Qwen3-VL): per level, one row per placeholder token, added to the hidden
    /// state of decoder layer `level` at the placeholder positions.
    pub deepstack: Vec<Vec<Vec<f32>>>,
    /// Lengths of the runs of placeholder tokens when the item is split by text (Qwen3-VL video
    /// frames); empty means one run holding every embedding.
    pub runs: Vec<usize>,
    /// Seconds announced before each run of a clip (Qwen3-VL).
    pub timestamps: Vec<f32>,
    /// Mel frames the embeddings came from (audio towers); 0 for images and clips.
    pub audio_frames: usize,
}

impl EncodedMedia {
    pub fn new(embeddings: Vec<Vec<f32>>, grid: [usize; 3], kind: MediaKind) -> Self {
        Self { embeddings, grid, kind, fps: None, deepstack: Vec::new(), runs: Vec::new(), timestamps: Vec::new(), audio_frames: 0 }
    }
}

/// A vision (or audio) tower with its preprocessing: bytes in, embeddings plus the prompt text
/// that reserves their positions out. The chat template renders one `marker` per media item; the
/// server replaces it with `expand` and the decoder overwrites the token embeddings at the
/// resulting `token_id` positions.
pub trait MultimodalEncoder: Send + Sync {
    fn family(&self) -> &'static str;
    /// Width of the embeddings (must equal the hidden size of the language model).
    fn output_hidden(&self) -> usize;
    /// Text the chat template emits for one item of this kind; `None` when unsupported.
    fn marker(&self, kind: MediaKind) -> Option<&str>;
    /// Text that replaces the marker once the number of tokens is known.
    fn expand(&self, media: &EncodedMedia) -> String;
    /// Vocabulary id whose positions receive the embeddings.
    fn token_id(&self, kind: MediaKind) -> Option<i64>;
    /// The Qwen3-ASR tower behind this trait object, when it is one.
    fn as_qwen3_asr(&self) -> Option<&crate::asr::Qwen3AsrEncoder> {
        None
    }
    fn encode_image(&self, bytes: &[u8]) -> Result<EncodedMedia, String>;
    /// An audio file (container bytes) encoded by an audio tower; image towers
    /// refuse it. Audio towers that work on decoded samples override this with
    /// a decode step or refuse and let the caller decode (see `asr::decode`).
    fn encode_audio(&self, _bytes: &[u8]) -> Result<EncodedMedia, String> {
        Err(format!("{} models do not accept audio", self.family()))
    }
    /// A clip given as encoded frames (PNG/JPEG/GIF) at `fps`.
    fn encode_video(&self, _frames: &[Vec<u8>], _fps: f32) -> Result<EncodedMedia, String> {
        Err(format!("{} models do not accept video", self.family()))
    }
    /// Whether the language model needs three-axis (M-RoPE) position ids for media prompts.
    fn mrope_layout(&self) -> bool {
        false
    }
    /// Position ids for a prompt of `total` tokens. Every span is (index of its first placeholder
    /// token, its token grid, the item it belongs to); an item split into several runs of tokens
    /// contributes one span per run.
    fn positions(&self, _total: usize, _spans: &[(usize, [usize; 3], &EncodedMedia)]) -> Result<Option<MropePositions>, String> {
        Ok(None)
    }
    /// Custom visible lengths per token for bidirectional attention (Gemma 3 image tokens or PaliGemma prefix-LM).
    fn visible_lengths(&self, _total: usize, _spans: &[(usize, [usize; 3], &EncodedMedia)]) -> Result<Option<Vec<usize>>, String> {
        Ok(None)
    }
}

/// The vision tower stored in a model GGUF by `fllm-rs convert` (`fllm.vision.*` metadata and
/// `v.hf.*` tensors), or `None` when the file has none or its family has no encoder in this build.
pub fn load_from_model(mapping: &MappedGguf, threads: usize, device: &str) -> Result<Option<std::sync::Arc<dyn MultimodalEncoder>>, String> {
    Ok(load_towers(mapping, threads, device)?.map(|(tower, _)| tower))
}

/// A tower as chat parts use it, and the same object once more as the recogniser when it is one.
pub type Towers = (std::sync::Arc<dyn MultimodalEncoder>, Option<std::sync::Arc<crate::asr::Qwen3AsrEncoder>>);

/// [`load_from_model`] with the recogniser beside it, so that the weights of a speech tower are read once.
pub fn load_towers(mapping: &MappedGguf, threads: usize, device: &str) -> Result<Option<Towers>, String> {
    let meta = &mapping.index().metadata;
    let Some(family) = meta.get("fllm.vision.family").and_then(Value::as_str) else {
        return Ok(None);
    };
    let config: Value = serde_json::from_str(
        meta.get("fllm.vision.config")
            .and_then(Value::as_str)
            .ok_or("model has fllm.vision.family but no fllm.vision.config")?,
    )
    .map_err(|e| format!("invalid fllm.vision.config: {e}"))?;
    let tower: std::sync::Arc<dyn MultimodalEncoder> = match family {
        "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "qwen35_vl" | "qwen4_vl" => std::sync::Arc::new(qwen_vl::QwenVlEncoder::load(mapping, family, &config, threads, device)?),
        "paligemma" | "gemma3" | "mllama" | "llava" => std::sync::Arc::new(siglip::SiglipEncoder::load(mapping, family, &config, threads, device)?),
        "qwen3_asr" => {
            let tower = std::sync::Arc::new(crate::asr::Qwen3AsrEncoder::load(mapping, &config, threads, device)?);
            return Ok(Some((tower.clone(), Some(tower))));
        }
        // No whisper arm: vision/audio.rs has no weight loader, and the converter stores no
        // whisper tower any more, so a model file can never carry this family. If one is
        // handed in by hand, the "unsupported vision family" error below is the honest answer.
        other => return Err(format!("unsupported vision family {other:?} in the model file")),
    };
    Ok(Some((tower, None)))
}

/// Loads a llama.cpp mmproj file (`--mmproj FILE`) next to a text model.
///
/// A `qwen3vl_merger` projector (the Qwen3.5 / Qwen3.6 / Flash-Next tower in clip layout)
/// goes to [`qwen_vl::QwenVlEncoder::from_clip`]; the SigLIP/Idefics3 projector keeps the
/// existing `VisionEncoder` path. The mmproj file is never loaded as the text model: callers
/// pass its path explicitly (`--mmproj`) or find it with [`find_mmproj_beside`].
pub fn load_mmproj(
    path: &str,
    image_token_id: i64,
    video_token_id: Option<i64>,
    threads: usize,
    device: &str,
) -> Result<std::sync::Arc<dyn MultimodalEncoder>, String> {
    let mapping = MappedGguf::open(path).map_err(|e| e.to_string())?;
    let meta = &mapping.index().metadata;
    match meta.get("clip.projector_type").and_then(Value::as_str) {
        Some("qwen3vl_merger") => Ok(std::sync::Arc::new(qwen_vl::QwenVlEncoder::from_clip(
            &mapping,
            image_token_id,
            video_token_id,
            threads,
            device,
        )?)),
        Some("idefics3") => Ok(std::sync::Arc::new(VisionEncoder::load(path, threads, device)?)),
        other => Err(format!(
            "mmproj projector {other:?} is not supported (this engine loads qwen3vl_merger and idefics3 projectors)"
        )),
    }
}

/// The projector type of an mmproj file; the ones for speech store it under a key of their own.
pub fn projector_type(metadata: &serde_json::Map<String, Value>) -> Option<&str> {
    metadata.get("clip.projector_type").or_else(|| metadata.get("clip.audio.projector_type")).and_then(Value::as_str)
}

/// Whether an mmproj file with this projector type can be loaded at all.
pub fn projector_supported(projector: Option<&str>) -> bool {
    matches!(projector, Some("qwen3vl_merger" | "idefics3" | "qwen3a"))
}

/// `true` when `path` names a llama.cpp mmproj file (name contains `mmproj`), so folder
/// scans and model pickers never take it for the text model.
pub fn is_mmproj_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

/// Finds the mmproj file beside a text model GGUF: a sibling whose name contains `mmproj`
/// and ends in `.gguf`, whose projector this engine supports and whose
/// `clip.vision.projection_dim` equals `projection_dim`. A supported file with the wrong
/// width, an unsupported projector, a damaged file and a second matching file are all
/// reported as a warning and give `None`: the automatic search never ends a start, and a
/// text model keeps working beside an unrelated mmproj (the usual folder layout). Only an
/// explicit `--mmproj` may end the start. An explicit `--mmproj` always wins over this
/// search (the caller checks it first).
pub fn find_mmproj_beside(model_path: &std::path::Path, projection_dim: usize) -> Option<std::path::PathBuf> {
    let dir = model_path.parent()?;
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name()?.to_string_lossy();
        if is_mmproj_name(&name) && name.to_ascii_lowercase().ends_with(".gguf") {
            // never the model itself (a text file whose name happens to contain mmproj)
            if path.canonicalize().ok() != model_path.canonicalize().ok() {
                candidates.push(path);
            }
        }
    }
    candidates.sort();
    let mut matching: Vec<std::path::PathBuf> = Vec::new();
    for path in &candidates {
        let shown = path.display();
        match MappedGguf::open(path.to_str().unwrap_or_default()) {
            Ok(mapping) => {
                let meta = &mapping.index().metadata;
                let projector = projector_type(meta);
                if !projector_supported(projector) {
                    eprintln!("[fllm-rs] warning: ignoring mmproj {shown}: projector {projector:?} is not supported by this engine; the model starts without pictures");
                    continue;
                }
                let width = if projector == Some("qwen3a") { "clip.audio.projection_dim" } else { "clip.vision.projection_dim" };
                match meta.get(width).and_then(Value::as_u64) {
                    Some(dim) if dim == projection_dim as u64 => matching.push(path.clone()),
                    Some(dim) => eprintln!("[fllm-rs] warning: ignoring mmproj {shown}: its projection width {dim} does not match this model ({projection_dim}); the model starts without pictures"),
                    None => eprintln!("[fllm-rs] warning: ignoring mmproj {shown}: it has no projection width; the model starts without pictures"),
                }
            }
            Err(error) => eprintln!("[fllm-rs] warning: ignoring mmproj {shown}: it cannot be read ({error}); the model starts without pictures"),
        }
    }
    match matching.as_slice() {
        [only] => Some(only.clone()),
        [] => None,
        many => {
            let names: Vec<String> = many.iter().map(|p| p.display().to_string()).collect();
            eprintln!("[fllm-rs] warning: several mmproj files beside the model match its width ({}); none was taken, the model starts without pictures (name one with --mmproj)", names.join(", "));
            None
        }
    }
}

struct VisionLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
}
pub struct VisionEncoder {
    patch: Linear,
    position: Tensor,
    layers: Vec<VisionLayer>,
    final_norm: LayerNorm,
    projector: Linear,
    size: usize,
    patch_size: usize,
    hidden: usize,
    heads: usize,
    scale: usize,
    mean: [f32; 3],
    std: [f32; 3],
    pool: rayon::ThreadPool,
    pub output_hidden: usize,
    pub tokens: usize,
}
impl VisionEncoder {
    pub fn load(path: &str, threads: usize, device: &str) -> Result<Self, String> {
        let mapping = MappedGguf::open(path).map_err(|e| e.to_string())?;
        let meta = &mapping.index().metadata;
        if meta.get("clip.projector_type").and_then(Value::as_str) != Some("idefics3") {
            return Err(
                "native Rust vision currently supports SigLIP/Idefics3 projectors (SmolVLM)".into(),
            );
        }
        let integer = |key: &str| -> Result<usize, String> {
            meta.get(key)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("missing/invalid vision metadata {key}"))
        };
        let size = integer("clip.vision.image_size")?;
        let patch_size = integer("clip.vision.patch_size")?;
        let hidden = integer("clip.vision.embedding_length")?;
        let heads = integer("clip.vision.attention.head_count")?;
        let intermediate = integer("clip.vision.feed_forward_length")?;
        let blocks = integer("clip.vision.block_count")?;
        let scale = integer("clip.vision.projector.scale_factor")?;
        let output_hidden = integer("clip.vision.projection_dim")?;
        if size > 1024
            || hidden > 4096
            || blocks > 64
            || size % patch_size != 0
            || (size / patch_size) % scale != 0
            || hidden % heads != 0
        {
            return Err("unsupported vision dimensions".into());
        }
        let grid = size / patch_size;
        let patches = grid * grid;
        let eps = meta
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        if !eps.is_finite() || eps <= 0.0 {
            return Err("invalid vision layer norm epsilon".into());
        }
        let triple = |key: &str| -> Result<[f32; 3], String> {
            let a = meta
                .get(key)
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .ok_or_else(|| format!("invalid {key}"))?;
            let mut out = [0.0; 3];
            for i in 0..3 {
                out[i] = a[i].as_f64().ok_or("invalid pixel normalization")? as f32;
                if !out[i].is_finite() {
                    return Err("non-finite pixel normalization".into());
                }
            }
            Ok(out)
        };
        let mean = triple("clip.vision.image_mean")?;
        let std = triple("clip.vision.image_std")?;
        if std.iter().any(|&v| v <= 0.0) {
            return Err("invalid pixel standard deviation".into());
        }
        let mut patch = Tensor::load(&mapping, "v.patch_embd.weight")?;
        if patch.shape != [patch_size, patch_size, 3, hidden] {
            return Err("unsupported patch convolution dimensions".into());
        }
        patch.shape = vec![patch_size * patch_size * 3, hidden];
        let mut patch = Linear::from_parts(
            patch,
            hidden,
            patch_size * patch_size * 3,
            Some(Tensor::load(&mapping, "v.patch_embd.bias")?.data),
        )?;
        patch.enable_fast_cpu();
        let position = Tensor::load(&mapping, "v.position_embd.weight")?;
        position.matrix(patches, hidden, "vision positions")?;
        let mut layers = Vec::new();
        for i in 0..blocks {
            let p = format!("v.blk.{i}");
            let mut layer = VisionLayer {
                q: Linear::load(&mapping, &format!("{p}.attn_q"), hidden, hidden)?,
                k: Linear::load(&mapping, &format!("{p}.attn_k"), hidden, hidden)?,
                v: Linear::load(&mapping, &format!("{p}.attn_v"), hidden, hidden)?,
                out: Linear::load(&mapping, &format!("{p}.attn_out"), hidden, hidden)?,
                norm1: LayerNorm::load(&mapping, &format!("{p}.ln1"), hidden, eps)?,
                norm2: LayerNorm::load(&mapping, &format!("{p}.ln2"), hidden, eps)?,
                // The GGUF CLIP converter names SigLIP fc1 down and fc2 up.
                up: Linear::load(&mapping, &format!("{p}.ffn_down"), intermediate, hidden)?,
                down: Linear::load(&mapping, &format!("{p}.ffn_up"), hidden, intermediate)?,
            };
            for linear in [&mut layer.q, &mut layer.k, &mut layer.v, &mut layer.out, &mut layer.up, &mut layer.down] {
                linear.enable_fast_cpu();
            }
            layers.push(layer);
        }
        let final_norm = LayerNorm::load(&mapping, "v.post_ln", hidden, eps)?;
        let mut projector = Linear::load(
            &mapping,
            "mm.model.fc",
            output_hidden,
            hidden * scale * scale,
        )?;
        projector.enable_fast_cpu();
        let cpu_threads = if !crate::encoder::helper_model_uses_gpu(device) && threads <= 1 {
            std::thread::available_parallelism().map_or(threads, usize::from).min(16)
        } else {
            threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cpu_threads.clamp(1, 256))
            .build()
            .map_err(|e| e.to_string())?;
        let mut vision = Self {
            patch,
            position,
            layers,
            final_norm,
            projector,
            size,
            patch_size,
            hidden,
            heads,
            scale,
            mean,
            std,
            pool,
            output_hidden,
            tokens: patches / (scale * scale),
        };
        vision.set_device(device)?;
        Ok(vision)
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
            self.patch.enable_gpu(&gpu)?;
            self.projector.enable_gpu(&gpu)?;
            for l in &mut self.layers {
                for linear in [
                    &mut l.q,
                    &mut l.k,
                    &mut l.v,
                    &mut l.out,
                    &mut l.up,
                    &mut l.down,
                ] {
                    linear.enable_gpu(&gpu)?;
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "rust-gpu"))]
        Err("vision GPU projections require --features rust-gpu".into())
    }
    pub fn encode_data_url(&self, url: &str) -> Result<Vec<Vec<f32>>, String> {
        self.encode_bytes(&preprocess::resolve_image(url, None)?)
    }
    /// Decodes an image (any format the `image` crate was built with), scales it to the square
    /// input of the tower and encodes it.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Result<Vec<Vec<f32>>, String> {
        let rgb = image::DynamicImage::ImageRgb8(preprocess::decode_image(bytes)?)
            .resize_exact(
                self.size as u32,
                self.size as u32,
                image::imageops::FilterType::CatmullRom,
            )
            .to_rgb8();
        let mut pixels = vec![0.0; self.size * self.size * 3];
        for (i, p) in rgb.pixels().enumerate() {
            for c in 0..3 {
                pixels[c * self.size * self.size + i] =
                    (p[c] as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        self.encode_pixels(&pixels)
    }
    /// Normalized RGB pixels in CHW order. Public for reproducible numerical checks.
    pub fn encode_pixels(&self, pixels: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        if pixels.len() != self.size * self.size * 3 || pixels.iter().any(|x| !x.is_finite()) {
            return Err("invalid vision pixels".into());
        }
        self.pool.install(|| {
            let grid = self.size / self.patch_size;
            let mut patches = Vec::with_capacity(pixels.len());
            for y in 0..grid {
                for x in 0..grid {
                    for c in 0..3 {
                        for dy in 0..self.patch_size {
                            for dx in 0..self.patch_size {
                                patches.push(
                                    pixels[c * self.size * self.size
                                        + (y * self.patch_size + dy) * self.size
                                        + x * self.patch_size
                                        + dx],
                                );
                            }
                        }
                    }
                }
            }
            let mut x = self.patch.forward(&patches)?;
            compute::add(&mut x, &self.position.data);
            for l in &self.layers {
                let mut n = x.clone();
                l.norm1.apply(&mut n);
                let q = l.q.forward(&n)?;
                let k = l.k.forward(&n)?;
                let v = l.v.forward(&n)?;
                let a = compute::attention(&q, &k, &v, self.hidden, self.heads);
                compute::add(&mut x, &l.out.forward(&a)?);
                n = x.clone();
                l.norm2.apply(&mut n);
                let mut up = l.up.forward(&n)?;
                for v in &mut up {
                    *v = compute::gelu(*v);
                }
                compute::add(&mut x, &l.down.forward(&up)?);
            }
            self.final_norm.apply(&mut x);
            let shuffled = pixel_shuffle(&x, grid, self.hidden, self.scale)?;
            let output = self.projector.forward(&shuffled)?;
            if output.iter().any(|v| !v.is_finite()) {
                return Err("non-finite vision projection".into());
            }
            Ok(output
                .chunks_exact(self.output_hidden)
                .map(<[f32]>::to_vec)
                .collect())
        })
    }
}
fn pixel_shuffle(x: &[f32], grid: usize, hidden: usize, scale: usize) -> Result<Vec<f32>, String> {
    if scale == 0 || !grid.is_multiple_of(scale) || x.len() != grid * grid * hidden {
        return Err("invalid pixel shuffle dimensions".into());
    }
    let mut out = Vec::with_capacity(x.len());
    for y in 0..grid / scale {
        for xx in 0..grid / scale {
            for dy in 0..scale {
                for dx in 0..scale {
                    let start = ((y * scale + dy) * grid + xx * scale + dx) * hidden;
                    out.extend_from_slice(&x[start..start + hidden]);
                }
            }
        }
    }
    Ok(out)
}
impl MultimodalEncoder for VisionEncoder {
    fn family(&self) -> &'static str {
        "idefics3"
    }
    fn output_hidden(&self) -> usize {
        self.output_hidden
    }
    fn marker(&self, kind: MediaKind) -> Option<&str> {
        (kind == MediaKind::Image).then_some("<image>")
    }
    fn expand(&self, media: &EncodedMedia) -> String {
        format!(
            "<fake_token_around_image><global-img>{}<fake_token_around_image>",
            "<image>".repeat(media.embeddings.len())
        )
    }
    fn token_id(&self, _kind: MediaKind) -> Option<i64> {
        None
    }
    fn encode_image(&self, bytes: &[u8]) -> Result<EncodedMedia, String> {
        let embeddings = self.encode_bytes(bytes)?;
        let side = (embeddings.len() as f64).sqrt() as usize;
        let grid = [1, side, embeddings.len() / side.max(1)];
        Ok(EncodedMedia::new(embeddings, grid, MediaKind::Image))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fllm_checkpoint::gguf::{write_to, Meta, OutTensor};

    fn test_gguf(dir: &std::path::Path, name: &str, meta: Vec<(String, Meta)>) -> std::path::PathBuf {
        let path = dir.join(name);
        let mut file = std::fs::File::create(&path).unwrap();
        write_to(&mut file, &meta, &[] as &[OutTensor]).unwrap();
        path
    }

    fn mmproj_meta(projector: &str, width: u64) -> Vec<(String, Meta)> {
        vec![
            ("general.architecture".into(), Meta::Str("clip".into())),
            ("clip.projector_type".into(), Meta::Str(projector.into())),
            ("clip.vision.projection_dim".into(), Meta::U32(width as u32)),
        ]
    }

    #[test]
    fn shuffle_preserves_patch_channel_order() {
        let x = (0..16).map(|n| n as f32).collect::<Vec<_>>();
        assert_eq!(
            pixel_shuffle(&x, 4, 1, 2).unwrap(),
            vec![0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13., 10., 11., 14., 15.]
        );
        assert!(pixel_shuffle(&x, 4, 1, 3).is_err());
    }

    /// The automatic search takes only a supported projector with the right width: an
    /// unrelated mmproj, a damaged one and two matching files all give `None` (the model
    /// starts without pictures), one matching file is taken.
    #[test]
    fn find_mmproj_beside_takes_only_a_matching_supported_file() {
        let dir = std::env::temp_dir().join(format!("fllm-mmproj-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"GGUF").unwrap();
        // an unrelated projector (Gemma 3 shape) beside the model
        test_gguf(&dir, "mmproj-gemma.gguf", mmproj_meta("siglip", 768));
        assert_eq!(find_mmproj_beside(&model, 768), None, "an unsupported projector is not taken");
        // a supported projector with the wrong width
        test_gguf(&dir, "mmproj-F16.gguf", mmproj_meta("qwen3vl_merger", 1024));
        assert_eq!(find_mmproj_beside(&model, 768), None, "the wrong width is not taken");
        // a damaged file (not a GGUF at all)
        std::fs::write(dir.join("mmproj-broken.gguf"), b"not a gguf").unwrap();
        assert_eq!(find_mmproj_beside(&model, 768), None, "a damaged mmproj is not taken");
        // the matching file
        let good = test_gguf(&dir, "mmproj-good.gguf", mmproj_meta("qwen3vl_merger", 768));
        assert_eq!(find_mmproj_beside(&model, 768), Some(good), "one matching file is taken");
        // a projector for speech names its type and its width under keys of its own
        let speech = dir.join("speech");
        std::fs::create_dir_all(&speech).unwrap();
        let text_model = speech.join("model.gguf");
        std::fs::write(&text_model, b"GGUF").unwrap();
        let recogniser = test_gguf(
            &speech,
            "mmproj-asr.gguf",
            vec![
                ("general.architecture".into(), Meta::Str("clip".into())),
                ("clip.audio.projector_type".into(), Meta::Str("qwen3a".into())),
                ("clip.audio.projection_dim".into(), Meta::U32(1024)),
            ],
        );
        assert_eq!(find_mmproj_beside(&text_model, 1024), Some(recogniser), "the projector of a speech model is taken");
        assert_eq!(find_mmproj_beside(&text_model, 768), None, "but only with the right width");
        // a second matching file: ambiguous, take none
        test_gguf(&dir, "mmproj-other.gguf", mmproj_meta("qwen3vl_merger", 768));
        assert_eq!(find_mmproj_beside(&model, 768), None, "two matching files are ambiguous");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
