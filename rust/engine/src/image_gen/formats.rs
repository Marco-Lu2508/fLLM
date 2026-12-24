//! Single-file format detection and strict tensor loaders for diffusion transformers,
//! text encoders, and VAEs (`.safetensors`, FP8 / scaled FP8, and `.gguf`).
//!
//! All family detection is driven strictly by tensor names and shapes, never by file name.
//! GGUF quantized tensors (`Q4_K`, `Q8_0`, `Q6_K`, etc.) are kept in their exact native bytes
//! with zero-dequantization contiguous row slicing for fused `qkv` / `linear1` weights and
//! zero-dequantization half-row swapping for FLUX `final_layer.adaLN_modulation.1`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use fllm_checkpoint::safetensors::{self, Tensor as StTensor};
use fllm_gguf_probe::{GgufIndex, MappedGguf};
use half::{bf16, f16};
use serde_json::Value;

use crate::backend::{Backend, QuantType};
use crate::lowbit::{fp8_e4m3_to_f32, fp8_e5m2_to_f32};

use super::ops::{Linear, WeightMatrix};
use super::WeightQuant;

/// Diffusion pipeline family identified strictly from tensor names and shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageFamily {
    ZImage,
    FluxSchnell,
    FluxDev,
    Flux2Klein,
    Flux2KleinBase,
    Sdxl,
}

impl ImageFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ZImage => "z-image",
            Self::FluxSchnell => "flux-schnell",
            Self::FluxDev => "flux-dev",
            Self::Flux2Klein => "flux2-klein",
            Self::Flux2KleinBase => "flux2-klein-base",
            Self::Sdxl => "sdxl",
        }
    }

    pub fn is_flux(self) -> bool {
        matches!(self, Self::FluxSchnell | Self::FluxDev)
    }

    pub fn is_flux2(self) -> bool {
        matches!(self, Self::Flux2Klein | Self::Flux2KleinBase)
    }

    pub fn has_guidance_embeds(self) -> bool {
        matches!(self, Self::FluxDev | Self::Flux2KleinBase)
    }
}

/// Checkpoint key convention within a family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorFormat {
    Diffusers,
    /// ComfyUI split file or `jayn7` GGUF (`lumina2`) for Z-Image-Turbo.
    ZImageComfy,
    /// Original BFL / ComfyUI split file or `city96` GGUF (`flux`) for FLUX.1.
    FluxBfl,
    /// Original BFL / ComfyUI split file or `unsloth` GGUF (`flux`) for FLUX.2 Klein.
    Flux2Bfl,
    /// `input_blocks` / `middle_block` / `output_blocks` of Stability AI, alone or in a whole checkpoint.
    SdxlLdm,
}

impl TensorFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Diffusers => "diffusers",
            Self::ZImageComfy => "z-image-comfy",
            Self::FluxBfl => "flux-bfl",
            Self::Flux2Bfl => "flux2-bfl",
            Self::SdxlLdm => "sdxl-ldm",
        }
    }
}

/// File container kind detected from magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerKind {
    Safetensors,
    Gguf,
}

/// Common ComfyUI checkpoint wrapper prefix stripped when present.
pub const DIFFUSION_PREFIX: &str = "model.diffusion_model.";

/// Strips `model.diffusion_model.` if present.
pub fn strip_diffusion_prefix(name: &str) -> &str {
    name.strip_prefix(DIFFUSION_PREFIX).unwrap_or(name)
}

/// Detects the file container format from magic bytes (never from filename).
pub fn detect_container(path: &Path) -> Result<ContainerKind, String> {
    let mut f = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
    let mut magic = [0u8; 8];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("read header '{}': {e}", path.display()))?;
    if n < 8 {
        return Err(format!(
            "file '{}' is too small ({n} bytes) to be safetensors or GGUF",
            path.display()
        ));
    }
    if &magic[..4] == b"GGUF" {
        Ok(ContainerKind::Gguf)
    } else {
        let hlen = u64::from_le_bytes(magic);
        if hlen > 0 && hlen <= 64 * 1024 * 1024 {
            Ok(ContainerKind::Safetensors)
        } else {
            Err(format!(
                "file '{}' is neither a valid GGUF nor a valid safetensors file (header len={hlen})",
                path.display()
            ))
        }
    }
}

/// `(sorted (name, row-major shape) pairs, string metadata map)` read from a file header.
pub type FileHeaderInfo = (Vec<(String, Vec<usize>)>, HashMap<String, String>);

/// Reads only the header of a `.safetensors` or `.gguf` file and returns `(name, py_shape)` pairs
/// (GGUF dimensions reversed to row-major `[rows, cols]`) plus any metadata strings.
pub fn peek_file_header(path: &Path) -> Result<FileHeaderInfo, String> {
    match detect_container(path)? {
        ContainerKind::Gguf => {
            let mapped = MappedGguf::open_single(path)
                .map_err(|e| format!("open GGUF '{}': {e}", path.display()))?;
            Ok(gguf_header_info(mapped.index()))
        }
        ContainerKind::Safetensors => {
            let mut f = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)
                .map_err(|e| format!("read header len '{}': {e}", path.display()))?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            if hdr_len > 64 * 1024 * 1024 {
                return Err(format!(
                    "safetensors header too large ({hdr_len} bytes) in '{}'",
                    path.display()
                ));
            }
            let mut hdr = vec![0u8; hdr_len];
            f.read_exact(&mut hdr)
                .map_err(|e| format!("read header '{}': {e}", path.display()))?;
            let val: Value = serde_json::from_slice(&hdr)
                .map_err(|e| format!("parse safetensors header '{}': {e}", path.display()))?;
            let obj = val
                .as_object()
                .ok_or_else(|| format!("invalid safetensors header object in '{}'", path.display()))?;
            let mut shapes = Vec::with_capacity(obj.len());
            let mut meta = HashMap::new();
            for (name, entry) in obj {
                if name == "__metadata__" {
                    if let Some(mobj) = entry.as_object() {
                        for (k, v) in mobj {
                            if let Some(s) = v.as_str() {
                                meta.insert(k.clone(), s.to_owned());
                            }
                        }
                    }
                    continue;
                }
                let Some(shape) = entry.get("shape").and_then(Value::as_array) else {
                    continue;
                };
                let dims: Vec<usize> = shape
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|d| d as usize)
                    .collect();
                shapes.push((name.clone(), dims));
            }
            shapes.sort_by(|a, b| a.0.cmp(&b.0));
            Ok((shapes, meta))
        }
    }
}

fn gguf_header_info(idx: &GgufIndex) -> FileHeaderInfo {
    let mut shapes = Vec::with_capacity(idx.tensors.len());
    for t in &idx.tensors {
        let dims: Vec<usize> = t.dimensions.iter().rev().map(|&d| d as usize).collect();
        shapes.push((t.name.clone(), dims));
    }
    shapes.sort_by(|a, b| a.0.cmp(&b.0));
    let mut meta = HashMap::new();
    for (k, v) in &idx.metadata {
        if let Some(s) = v.as_str() {
            meta.insert(k.clone(), s.to_owned());
        }
    }
    (shapes, meta)
}

/// Formats a concise diagnostic sample of tensor `(name, shape)` pairs for error messages.
pub fn summarize_tensors(tensors: &[(String, Vec<usize>)], limit: usize) -> String {
    let mut sorted: Vec<String> = tensors
        .iter()
        .map(|(n, s)| format!("{n} {s:?}"))
        .collect();
    sorted.sort();
    let total = sorted.len();
    if total <= limit {
        sorted.join(", ")
    } else {
        format!(
            "{}, ... ({} more)",
            sorted[..limit].join(", "),
            total - limit
        )
    }
}

/// Detects the diffusion transformer family and tensor naming convention strictly from tensor
/// names and shapes (never from filename). Unknown layouts return a clear error naming what was found.
pub fn detect_family(tensors: &[(String, Vec<usize>)]) -> Result<(ImageFamily, TensorFormat), String> {
    let map: HashMap<&str, &[usize]> = tensors
        .iter()
        .map(|(n, s)| (strip_diffusion_prefix(n.as_str()), s.as_slice()))
        .collect();

    // 1. Z-Image (diffusers layout)
    if let (Some(q), Some(x)) = (
        map.get("noise_refiner.0.attention.to_q.weight"),
        map.iter().find(|(k, _)| k.starts_with("all_x_embedder.") && k.ends_with(".weight")),
    ) {
        if q.len() == 2 && q[0] == q[1] && x.1.len() == 2 && x.1[0] == q[0] {
            return Ok((ImageFamily::ZImage, TensorFormat::Diffusers));
        }
    }

    // 2. Z-Image (ComfyUI / jayn7 GGUF `lumina2` layout)
    if let (Some(x), Some(cap)) = (map.get("x_embedder.weight"), map.get("cap_embedder.1.weight")) {
        if let Some(qkv) = map.get("noise_refiner.0.attention.qkv.weight") {
            if qkv.len() == 2 && qkv[0] == 3 * qkv[1] && x.len() == 2 && x[0] == qkv[1] && cap.len() == 2 {
                return Ok((ImageFamily::ZImage, TensorFormat::ZImageComfy));
            }
        }
        if let Some(q) = map.get("noise_refiner.0.attention.to_q.weight") {
            if q.len() == 2 && q[0] == q[1] && x.len() == 2 && x[0] == q[0] && cap.len() == 2 {
                return Ok((ImageFamily::ZImage, TensorFormat::ZImageComfy));
            }
        }
    }

    // 3. FLUX.2 Klein (diffusers layout)
    if let (Some(m_img), Some(sqkv)) = (
        map.get("double_stream_modulation_img.linear.weight"),
        map.get("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"),
    ) {
        if m_img.len() == 2 && m_img[0] == 6 * m_img[1] && sqkv.len() == 2 && sqkv[1] == m_img[1] && sqkv[0] > 3 * m_img[1] {
            let base = map.contains_key("time_guidance_embed.guidance_embedder.linear_1.weight");
            return Ok((
                if base { ImageFamily::Flux2KleinBase } else { ImageFamily::Flux2Klein },
                TensorFormat::Diffusers,
            ));
        }
    }

    // 4. FLUX.2 Klein (BFL / ComfyUI / unsloth GGUF layout) — must precede FLUX.1 BFL check.
    if let (Some(m_img), Some(m_single), Some(lin1)) = (
        map.get("double_stream_modulation_img.lin.weight"),
        map.get("single_stream_modulation.lin.weight"),
        map.get("single_blocks.0.linear1.weight"),
    ) {
        if m_img.len() == 2
            && m_img[0] == 6 * m_img[1]
            && m_single.len() == 2
            && m_single[0] == 3 * m_single[1]
            && lin1.len() == 2
            && lin1[1] == m_img[1]
            && lin1[0] > 3 * m_img[1]
        {
            let base = map.contains_key("guidance_in.in_layer.weight");
            return Ok((
                if base { ImageFamily::Flux2KleinBase } else { ImageFamily::Flux2Klein },
                TensorFormat::Flux2Bfl,
            ));
        }
    }

    // 5. FLUX.1 (diffusers layout)
    if let (Some(dq), Some(sq)) = (
        map.get("transformer_blocks.0.attn.to_q.weight"),
        map.get("single_transformer_blocks.0.attn.to_q.weight"),
    ) {
        if dq.len() == 2 && dq[0] == dq[1] && sq.len() == 2 && sq[0] == sq[1] {
            let dev = map.contains_key("time_text_embed.guidance_embedder.linear_1.weight");
            return Ok((
                if dev { ImageFamily::FluxDev } else { ImageFamily::FluxSchnell },
                TensorFormat::Diffusers,
            ));
        }
    }

    // 6. FLUX.1 (original BFL / ComfyUI / city96 GGUF layout)
    if let (Some(qkv), Some(lin1)) = (
        map.get("double_blocks.0.img_attn.qkv.weight"),
        map.get("single_blocks.0.linear1.weight"),
    ) {
        if qkv.len() == 2 && qkv[0] == 3 * qkv[1] && lin1.len() == 2 && lin1[1] == qkv[1] && lin1[0] > 3 * qkv[1] {
            let dev = map.contains_key("guidance_in.in_layer.weight");
            return Ok((
                if dev { ImageFamily::FluxDev } else { ImageFamily::FluxSchnell },
                TensorFormat::FluxBfl,
            ));
        }
    }

    // 7. Stable Diffusion with a UNet: only SDXL has the second embedding for pooled prompt and picture size.
    if map.get("input_blocks.0.0.weight").is_some_and(|s| s.len() == 4) {
        if map.get("label_emb.0.0.weight").is_some_and(|s| s.len() == 2) {
            return Ok((ImageFamily::Sdxl, TensorFormat::SdxlLdm));
        }
        return Err("this is a Stable Diffusion 1.x or 2.x checkpoint; of the models with a UNet only Stable Diffusion XL is supported".to_owned());
    }

    Err(format!(
        "unrecognized image model layout ({} tensors); found: {}",
        tensors.len(),
        summarize_tensors(tensors, 12)
    ))
}

/// Device bytes of the matrix `name`: every matrix of these models but the token embeddings is only used in matrix products.
pub(super) fn matrix_device_bytes(backend: Option<&dyn Backend>, name: &str, quant: QuantType, rows: usize, cols: usize) -> u64 {
    let embedding = ["embed_tokens", "token_embd", "token_embedding", "shared.weight"].iter().any(|part| name.contains(part));
    match backend {
        Some(b) if embedding => b.device_weight_bytes(quant, rows, cols),
        Some(b) => b.device_linear_weight_bytes(quant, rows, cols),
        None => crate::backend::default_device_weight_bytes(quant, rows, cols),
    }
}

/// Estimates resident device weight bytes from a single file's header only.
pub fn estimate_file_weight_bytes(
    path: &Path,
    quant: WeightQuant,
    backend: Option<&dyn Backend>,
) -> u64 {
    estimate_file_part_bytes(path, quant, backend, true, &|_| true)
}

/// [`estimate_file_weight_bytes`] of the tensors that `part` picks by name. `native`: float matrices stay in the format of the file.
pub fn estimate_file_part_bytes(
    path: &Path,
    quant: WeightQuant,
    backend: Option<&dyn Backend>,
    native: bool,
    part: &dyn Fn(&str) -> bool,
) -> u64 {
    let Ok(container) = detect_container(path) else {
        return 0;
    };
    let mut total = 0u64;
    match container {
        ContainerKind::Gguf => {
            let Ok(mapped) = MappedGguf::open_single(path) else {
                return 0;
            };
            for t in mapped.index().tensors.iter().filter(|t| part(&t.name)) {
                let qt = QuantType::from_gguf_type_id(t.type_id);
                if t.dimensions.len() == 2 {
                    let cols = t.dimensions[0] as usize;
                    let rows = t.dimensions[1] as usize;
                    total = total.saturating_add(matrix_device_bytes(backend, &t.name, qt, rows, cols));
                } else {
                    let elems = t
                        .dimensions
                        .iter()
                        .fold(1u64, |acc, &d| acc.saturating_mul(d));
                    total = total.saturating_add(elems.saturating_mul(4));
                }
            }
        }
        ContainerKind::Safetensors => {
            let Ok(tensors) = safetensors::read_file(path) else {
                return 0;
            };
            for t in tensors {
                if is_aux_metadata_key(&t.name) || !part(&t.name) {
                    continue;
                }
                let elems = t
                    .shape
                    .iter()
                    .fold(1u64, |acc, &d| acc.saturating_mul(d));
                if t.shape.len() == 2 {
                    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
                    let qt = match t.dtype.as_str() {
                        _ if !native => quant.effective_quant_type(cols),
                        "F32" => QuantType::F32,
                        "F16" => QuantType::F16,
                        "BF16" | "F8_E4M3" | "F8_E5M2" => QuantType::BF16,
                        _ => quant.effective_quant_type(cols),
                    };
                    total = total.saturating_add(matrix_device_bytes(backend, &t.name, qt, rows, cols));
                } else {
                    total = total.saturating_add(elems.saturating_mul(4));
                }
            }
        }
    }
    total
}

fn is_aux_metadata_key(name: &str) -> bool {
    name == "scaled_fp8"
        || name.ends_with(".comfy_quant")
        || name.ends_with(".input_scale")
        || name.ends_with(".weight_scale")
        || name.ends_with(".scale_weight")
}

/// One normalized tensor entry inside [`UnifiedTensorStore`].
enum StoredTensor {
    Safetensors {
        tensor: StTensor,
        /// Companion FP8 scale tensor name (`*.weight_scale` or `*.scale_weight`), if present.
        fp8_scale: Option<f32>,
    },
    Gguf {
        mapped: std::sync::Arc<MappedGguf>,
        name: String,
        qtype: QuantType,
        shape: Vec<usize>,
    },
}

impl StoredTensor {
    fn shape(&self) -> Vec<usize> {
        match self {
            Self::Safetensors { tensor, .. } => tensor.shape.iter().map(|&d| d as usize).collect(),
            Self::Gguf { shape, .. } => shape.clone(),
        }
    }

    fn is_fp8(&self) -> bool {
        match self {
            Self::Safetensors { tensor, .. } => {
                matches!(tensor.dtype.as_str(), "F8_E4M3" | "F8_E5M2")
            }
            Self::Gguf { .. } => false,
        }
    }

    fn to_f32(&self, label: &str) -> Result<Vec<f32>, String> {
        match self {
            Self::Safetensors { tensor, fp8_scale } => {
                let scale = fp8_scale.unwrap_or(1.0);
                let elems: usize = tensor
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
                    .ok_or_else(|| format!("tensor '{label}': shape overflow"))?;
                let bytes = tensor.payload.as_slice();
                match tensor.dtype.as_str() {
                    "F32" => {
                        if bytes.len() != elems * 4 {
                            return Err(format!("tensor '{label}': F32 byte length mismatch"));
                        }
                        Ok(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
                    }
                    "F16" => {
                        if bytes.len() != elems * 2 {
                            return Err(format!("tensor '{label}': F16 byte length mismatch"));
                        }
                        Ok(bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| f16::from_le_bytes(*c).to_f32())
                            .collect())
                    }
                    "BF16" => {
                        if bytes.len() != elems * 2 {
                            return Err(format!("tensor '{label}': BF16 byte length mismatch"));
                        }
                        Ok(bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| bf16::from_le_bytes(*c).to_f32())
                            .collect())
                    }
                    "F8_E4M3" => {
                        if bytes.len() != elems {
                            return Err(format!("tensor '{label}': F8_E4M3 byte length mismatch"));
                        }
                        Ok(bytes.iter().map(|&b| fp8_e4m3_to_f32(b) * scale).collect())
                    }
                    "F8_E5M2" => {
                        if bytes.len() != elems {
                            return Err(format!("tensor '{label}': F8_E5M2 byte length mismatch"));
                        }
                        Ok(bytes.iter().map(|&b| fp8_e5m2_to_f32(b) * scale).collect())
                    }
                    other => Err(format!("tensor '{label}': unsupported dtype '{other}'")),
                }
            }
            Self::Gguf { mapped, name, qtype, shape } => {
                let elems: usize = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| format!("tensor '{label}': shape overflow"))?;
                let bytes = mapped.tensor_bytes(name)?;
                match qtype {
                    QuantType::F32 => {
                        if bytes.len() != elems * 4 {
                            return Err(format!("tensor '{label}': GGUF F32 byte length mismatch"));
                        }
                        Ok(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
                    }
                    QuantType::F16 => {
                        if bytes.len() != elems * 2 {
                            return Err(format!("tensor '{label}': GGUF F16 byte length mismatch"));
                        }
                        Ok(bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| f16::from_le_bytes(*c).to_f32())
                            .collect())
                    }
                    QuantType::BF16 => {
                        if bytes.len() != elems * 2 {
                            return Err(format!("tensor '{label}': GGUF BF16 byte length mismatch"));
                        }
                        Ok(bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| bf16::from_le_bytes(*c).to_f32())
                            .collect())
                    }
                    other => crate::compute::dequantize(bytes, other.to_gguf_type_id(), elems),
                }
            }
        }
    }

    fn to_weight_matrix(
        &self,
        label: &str,
        rows: usize,
        cols: usize,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<WeightMatrix, String> {
        match self {
            Self::Gguf { mapped, name, qtype, .. } => {
                let bytes = mapped.tensor_bytes(name)?;
                // Always keep GGUF quantized weights in their exact native format (never convert to FP32).
                let is_float = matches!(qtype, QuantType::F32 | QuantType::F16 | QuantType::BF16);
                if !is_float || preserve_native {
                    return WeightMatrix::from_raw_quant(label, *qtype, bytes.to_vec(), rows, cols);
                }
                match (qtype, quant) {
                    (QuantType::BF16, WeightQuant::BF16) | (QuantType::F16, WeightQuant::BF16) => {
                        WeightMatrix::from_raw_quant(label, *qtype, bytes.to_vec(), rows, cols)
                    }
                    _ => {
                        let data = self.to_f32(label)?;
                        Ok(WeightMatrix::from_f32(label, data, rows, cols, quant))
                    }
                }
            }
            Self::Safetensors { tensor, fp8_scale } => {
                let bytes = tensor.payload.as_slice();
                match tensor.dtype.as_str() {
                    "F8_E4M3" | "F8_E5M2" => {
                        let scale = fp8_scale.unwrap_or(1.0);
                        let is_e4m3 = tensor.dtype == "F8_E4M3";
                        if bytes.len() != rows * cols {
                            return Err(format!(
                                "tensor '{label}': {} byte length {} != {}",
                                tensor.dtype,
                                bytes.len(),
                                rows * cols
                            ));
                        }
                        // one table entry per possible byte instead of a conversion per weight
                        let values: [f32; 256] = std::array::from_fn(|b| {
                            scale * if is_e4m3 { fp8_e4m3_to_f32(b as u8) } else { fp8_e5m2_to_f32(b as u8) }
                        });
                        if preserve_native || quant == WeightQuant::BF16 {
                            let table = values.map(|v| bf16::from_f32(v).to_bits());
                            let bits: Vec<u16> = bytes.iter().map(|&b| table[usize::from(b)]).collect();
                            Ok(WeightMatrix::from_bf16_bits(label, bits, rows, cols))
                        } else {
                            let data: Vec<f32> = bytes.iter().map(|&b| values[usize::from(b)]).collect();
                            Ok(WeightMatrix::from_f32(label, data, rows, cols, quant))
                        }
                    }
                    "F16" if preserve_native || quant == WeightQuant::BF16 => {
                        WeightMatrix::from_raw_quant(label, QuantType::F16, bytes.to_vec(), rows, cols)
                    }
                    "BF16" if preserve_native || quant == WeightQuant::BF16 => {
                        WeightMatrix::from_raw_quant(label, QuantType::BF16, bytes.to_vec(), rows, cols)
                    }
                    "F32" if preserve_native => {
                        WeightMatrix::from_raw_quant(label, QuantType::F32, bytes.to_vec(), rows, cols)
                    }
                    _ => {
                        let data = self.to_f32(label)?;
                        Ok(WeightMatrix::from_f32(label, data, rows, cols, quant))
                    }
                }
            }
        }
    }
}

/// Strict tensor store supporting single `.safetensors` (incl. FP8 / scaled FP8) and `.gguf` files.
/// Optional `model.diffusion_model.` prefix is stripped uniformly on insert.
pub struct UnifiedTensorStore {
    component: String,
    pub container: ContainerKind,
    pub metadata: HashMap<String, String>,
    pub has_scaled_fp8_sentinel: bool,
    tensors: HashMap<String, StoredTensor>,
    consumed: HashSet<String>,
}

fn read_scalar_f32(t: &StTensor) -> Result<f32, String> {
    let elems: usize = t
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| format!("scale tensor '{}': shape overflow", t.name))?;
    if elems != 1 {
        return Err(format!(
            "scale tensor '{}': expected 1 element, got shape {:?}",
            t.name, t.shape
        ));
    }
    let b = t.payload.as_slice();
    match t.dtype.as_str() {
        "F32" if b.len() == 4 => Ok(f32::from_le_bytes(b.try_into().unwrap())),
        "F16" if b.len() == 2 => Ok(f16::from_le_bytes(b.try_into().unwrap()).to_f32()),
        "BF16" if b.len() == 2 => Ok(bf16::from_le_bytes(b.try_into().unwrap()).to_f32()),
        other => Err(format!(
            "scale tensor '{}': unsupported dtype '{other}' (expected F32, F16, or BF16)",
            t.name
        )),
    }
}

impl UnifiedTensorStore {
    /// Opens a single `.safetensors` or `.gguf` file with strict consumption tracking.
    pub fn open_file(path: &Path, component: &str) -> Result<Self, String> {
        let container = detect_container(path)?;
        match container {
            ContainerKind::Safetensors => Self::open_safetensors(path, component),
            ContainerKind::Gguf => Self::open_gguf(path, component),
        }
    }

    fn open_safetensors(path: &Path, component: &str) -> Result<Self, String> {
        let raw_list = safetensors::read_file(path)?;
        let mut by_key: HashMap<String, StTensor> = HashMap::with_capacity(raw_list.len());
        let mut metadata = HashMap::new();
        let mut has_scaled_fp8_sentinel = false;

        // Read __metadata__ header separately if present
        if let Ok((_, meta)) = peek_file_header(path) {
            metadata = meta;
        }

        for t in raw_list {
            let norm = strip_diffusion_prefix(&t.name).to_owned();
            if norm == "scaled_fp8" && t.shape.iter().product::<u64>() == 0 {
                has_scaled_fp8_sentinel = true;
                continue;
            }
            if by_key.contains_key(&norm) {
                return Err(format!("{component}: duplicate tensor '{norm}' in '{}'", path.display()));
            }
            by_key.insert(norm, t);
        }

        // Pair companion FP8 scale / metadata keys with their weight tensors.
        let keys: Vec<String> = by_key.keys().cloned().collect();
        let mut weight_scales: HashMap<String, f32> = HashMap::new();
        let mut drop_aux: Vec<String> = Vec::new();
        for k in &keys {
            if let Some(stem) = k.strip_suffix(".weight_scale").or_else(|| k.strip_suffix(".scale_weight")) {
                let weight_key = format!("{stem}.weight");
                if by_key.contains_key(&weight_key) {
                    let s = read_scalar_f32(&by_key[k])?;
                    if weight_scales.insert(weight_key, s).is_some() {
                        return Err(format!("{component}: duplicate FP8 scale for '{stem}.weight'"));
                    }
                    drop_aux.push(k.clone());
                }
            } else if let Some(stem) = k.strip_suffix(".input_scale").or_else(|| k.strip_suffix(".comfy_quant")) {
                let weight_key = format!("{stem}.weight");
                if by_key.contains_key(&weight_key) {
                    drop_aux.push(k.clone());
                }
            }
        }
        for k in drop_aux {
            by_key.remove(&k);
        }

        let mut tensors = HashMap::with_capacity(by_key.len());
        for (k, t) in by_key {
            let fp8_scale = weight_scales.remove(&k);
            tensors.insert(k, StoredTensor::Safetensors { tensor: t, fp8_scale });
        }
        Ok(Self {
            component: component.to_owned(),
            container: ContainerKind::Safetensors,
            metadata,
            has_scaled_fp8_sentinel,
            tensors,
            consumed: HashSet::with_capacity(tensors_len_hint(&[] as &[u8])),
        })
    }

    fn open_gguf(path: &Path, component: &str) -> Result<Self, String> {
        let mapped = std::sync::Arc::new(
            MappedGguf::open_single(path)
                .map_err(|e| format!("{component}: open GGUF '{}': {e}", path.display()))?,
        );
        let idx = mapped.index();
        let mut metadata = HashMap::new();
        for (k, v) in &idx.metadata {
            if let Some(s) = v.as_str() {
                metadata.insert(k.clone(), s.to_owned());
            }
        }
        let mut tensors = HashMap::with_capacity(idx.tensors.len());
        for t in &idx.tensors {
            let norm = strip_diffusion_prefix(&t.name).to_owned();
            if tensors.contains_key(&norm) {
                return Err(format!("{component}: duplicate GGUF tensor '{norm}'"));
            }
            let qtype = QuantType::from_gguf_type_id(t.type_id);
            let shape: Vec<usize> = t.dimensions.iter().rev().map(|&d| d as usize).collect();
            tensors.insert(
                norm,
                StoredTensor::Gguf {
                    mapped: std::sync::Arc::clone(&mapped),
                    name: t.name.clone(),
                    qtype,
                    shape,
                },
            );
        }
        Ok(Self {
            component: component.to_owned(),
            container: ContainerKind::Gguf,
            metadata,
            has_scaled_fp8_sentinel: false,
            tensors,
            consumed: HashSet::with_capacity(idx.tensors.len()),
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Takes every tensor below `prefix` out into a store of its own, named without the prefix: one component of a whole checkpoint.
    pub fn split_off(&mut self, prefix: &str, component: &str) -> Self {
        let names: Vec<String> = self.tensors.keys().filter(|k| k.starts_with(prefix)).cloned().collect();
        let tensors = names.into_iter().filter_map(|k| self.tensors.remove(&k).map(|t| (k[prefix.len()..].to_owned(), t))).collect();
        Self {
            component: component.to_owned(),
            container: self.container,
            metadata: self.metadata.clone(),
            has_scaled_fp8_sentinel: self.has_scaled_fp8_sentinel,
            tensors,
            consumed: HashSet::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn shape_of(&self, name: &str) -> Option<Vec<usize>> {
        self.tensors.get(name).map(StoredTensor::shape)
    }

    pub fn any_fp8(&self) -> bool {
        self.tensors.values().any(StoredTensor::is_fp8)
    }

    pub fn tensor_shapes(&self) -> Vec<(String, Vec<usize>)> {
        let mut out: Vec<(String, Vec<usize>)> = self
            .tensors
            .iter()
            .map(|(k, v)| (k.clone(), v.shape()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn count_indexed_blocks(&self, prefix: &str, suffix: &str) -> usize {
        let mut i = 0usize;
        while self.tensors.contains_key(&format!("{prefix}.{i}.{suffix}")) {
            i += 1;
        }
        i
    }

    fn take_entry(&mut self, name: &str, expected_shape: Option<&[usize]>) -> Result<StoredTensor, String> {
        let t = self
            .tensors
            .remove(name)
            .ok_or_else(|| format!("{}: missing required tensor '{name}'", self.component))?;
        if let Some(exp) = expected_shape {
            let got = t.shape();
            if got != exp {
                return Err(format!(
                    "{}: tensor '{name}' has shape {got:?}, expected {exp:?}",
                    self.component
                ));
            }
        }
        self.consumed.insert(name.to_owned());
        Ok(t)
    }

    pub fn take_f32(&mut self, name: &str, expected_shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<f32>), String> {
        let t = self.take_entry(name, expected_shape)?;
        let shape = t.shape();
        let data = t.to_f32(name)?;
        Ok((shape, data))
    }

    pub fn take_vec(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (_, data) = self.take_f32(name, Some(&[expected_len]))?;
        Ok(data)
    }

    /// Strictly consumes a scalar tensor (shape `[]`) such as `bn.num_batches_tracked`.
    pub fn consume_scalar(&mut self, name: &str) -> Result<(), String> {
        let _ = self.take_entry(name, Some(&[]))?;
        Ok(())
    }

    pub fn take_vec_any_len(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.take_entry(name, None)?;
        let shape = t.shape();
        if shape.len() != 1 {
            return Err(format!(
                "{}: tensor '{name}' must be 1D, got shape {shape:?}",
                self.component
            ));
        }
        t.to_f32(name)
    }

    pub fn take_weight_matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<WeightMatrix, String> {
        let t = self.take_entry(name, Some(&[rows, cols]))?;
        t.to_weight_matrix(name, rows, cols, quant, preserve_native)
    }

    pub fn take_linear(
        &mut self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        has_bias: bool,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Linear, String> {
        let w_name = format!("{prefix}.weight");
        let weight = self.take_weight_matrix(&w_name, out_features, in_features, quant, preserve_native)?;
        let bias = if has_bias {
            Some(self.take_vec(&format!("{prefix}.bias"), out_features)?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }

    /// Loads a linear layer from `{prefix}.weight` (and optional `.bias`) while assigning
    /// `canonical_weight_name` (e.g. `transformer_blocks.0.attn.to_out.0.weight`) so all file
    /// layouts share one canonical name per layer for LoRA targeting.
    #[allow(clippy::too_many_arguments)]
    pub fn take_linear_named(
        &mut self,
        prefix: &str,
        canonical_weight_name: &str,
        out_features: usize,
        in_features: usize,
        has_bias: bool,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Linear, String> {
        let w_name = format!("{prefix}.weight");
        let mut weight = self.take_weight_matrix(&w_name, out_features, in_features, quant, preserve_native)?;
        weight.set_name(canonical_weight_name);
        let bias = if has_bias {
            Some(self.take_vec(&format!("{prefix}.bias"), out_features)?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }

    /// Consumes a fused `qkv` weight (and optional bias) of shape `[3 * dim, dim]` and slices it
    /// into `(to_q, to_k, to_v)` without dequantizing GGML quantized bytes.
    pub fn take_fused_qkv(
        &mut self,
        prefix: &str,
        dim: usize,
        has_bias: bool,
        quant: WeightQuant,
        preserve_native: bool,
        qkv_names: (&str, &str, &str),
    ) -> Result<(Linear, Linear, Linear), String> {
        let w = self.take_weight_matrix(&format!("{prefix}.weight"), 3 * dim, dim, quant, preserve_native)?;
        let bias = if has_bias {
            Some(self.take_vec(&format!("{prefix}.bias"), 3 * dim)?)
        } else {
            None
        };
        let q = Linear {
            weight: w.slice_rows(qkv_names.0, 0, dim)?,
            bias: bias.as_ref().map(|b| b[0..dim].to_vec()),
        };
        let k = Linear {
            weight: w.slice_rows(qkv_names.1, dim, dim)?,
            bias: bias.as_ref().map(|b| b[dim..2 * dim].to_vec()),
        };
        let v = Linear {
            weight: w.slice_rows(qkv_names.2, 2 * dim, dim)?,
            bias: bias.as_ref().map(|b| b[2 * dim..3 * dim].to_vec()),
        };
        Ok((q, k, v))
    }

    /// Consumes a fused FLUX single-block `linear1` (`[3 * d + mlp_dim, d]`) and slices it into
    /// `(to_q, to_k, to_v, proj_mlp)` without dequantizing GGML quantized bytes.
    pub fn take_fused_linear1(
        &mut self,
        prefix: &str,
        d: usize,
        mlp_dim: usize,
        quant: WeightQuant,
        preserve_native: bool,
        out_names: (&str, &str, &str, &str),
    ) -> Result<(Linear, Linear, Linear, Linear), String> {
        let total_rows = 3 * d + mlp_dim;
        let w = self.take_weight_matrix(&format!("{prefix}.weight"), total_rows, d, quant, preserve_native)?;
        let b = self.take_vec(&format!("{prefix}.bias"), total_rows)?;
        let q = Linear {
            weight: w.slice_rows(out_names.0, 0, d)?,
            bias: Some(b[0..d].to_vec()),
        };
        let k = Linear {
            weight: w.slice_rows(out_names.1, d, d)?,
            bias: Some(b[d..2 * d].to_vec()),
        };
        let v = Linear {
            weight: w.slice_rows(out_names.2, 2 * d, d)?,
            bias: Some(b[2 * d..3 * d].to_vec()),
        };
        let mlp = Linear {
            weight: w.slice_rows(out_names.3, 3 * d, mlp_dim)?,
            bias: Some(b[3 * d..total_rows].to_vec()),
        };
        Ok((q, k, v, mlp))
    }

    /// Consumes a linear whose rows are packed `[shift, scale]` (BFL/ComfyUI FLUX
    /// `final_layer.adaLN_modulation.1`) and swaps halves to diffusers `[scale, shift]`
    /// without dequantizing GGML quantized bytes.
    pub fn take_swapped_halves_linear(
        &mut self,
        prefix: &str,
        out_name: &str,
        out_features: usize,
        in_features: usize,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Linear, String> {
        let w = self.take_weight_matrix(&format!("{prefix}.weight"), out_features, in_features, quant, preserve_native)?;
        let b = self.take_vec(&format!("{prefix}.bias"), out_features)?;
        let half = out_features / 2;
        let mut swapped_b = Vec::with_capacity(out_features);
        swapped_b.extend_from_slice(&b[half..]);
        swapped_b.extend_from_slice(&b[..half]);
        Ok(Linear {
            weight: w.swap_row_halves(out_name)?,
            bias: Some(swapped_b),
        })
    }

    /// Same as [`Self::take_swapped_halves_linear`] for bias-free layers (FLUX.2 `final_layer.adaLN_modulation.1`).
    pub fn take_swapped_halves_linear_no_bias(
        &mut self,
        prefix: &str,
        out_name: &str,
        out_features: usize,
        in_features: usize,
        quant: WeightQuant,
        preserve_native: bool,
    ) -> Result<Linear, String> {
        let w = self.take_weight_matrix(&format!("{prefix}.weight"), out_features, in_features, quant, preserve_native)?;
        Ok(Linear {
            weight: w.swap_row_halves(out_name)?,
            bias: None,
        })
    }

    /// Removes an optional tensor (used for known tied duplicates like T5 `shared.weight`).
    pub fn remove_optional(&mut self, name: &str) -> Option<Vec<usize>> {
        let t = self.tensors.remove(name)?;
        self.consumed.insert(name.to_owned());
        Some(t.shape())
    }

    /// Verifies that every tensor present in the file was consumed. Returns an error naming leftovers.
    pub fn finish_strict(self) -> Result<usize, String> {
        if !self.tensors.is_empty() {
            let mut extra: Vec<String> = self.tensors.into_keys().collect();
            extra.sort();
            return Err(format!(
                "{}: unexpected/unconsumed tensor(s) ({}): {}",
                self.component,
                extra.len(),
                extra.join(", ")
            ));
        }
        Ok(self.consumed.len())
    }
}

fn tensors_len_hint(_: &[u8]) -> usize {
    64
}

/// Splits `head_dim` into 3 even rotary axis dimensions summing to `head_dim`.
/// Uses the real model defaults for `head_dim == 128` (`[32, 48, 48]` for Z-Image, `[16, 56, 56]` for FLUX).
pub(crate) fn infer_z_image_axes_dims(head_dim: usize) -> Result<[usize; 3], String> {
    if head_dim == 128 {
        return Ok([32, 48, 48]);
    }
    if head_dim == 8 {
        return Ok([2, 2, 4]);
    }
    if head_dim < 6 || !head_dim.is_multiple_of(2) {
        return Err(format!(
            "cannot infer Z-Image axes_dims for head_dim={head_dim} (must be even >= 6)"
        ));
    }
    let pairs = head_dim / 2;
    let a = pairs / 3;
    let b = (pairs - a) / 2;
    let c = pairs - a - b;
    Ok([a * 2, b * 2, c * 2])
}

pub(crate) fn infer_flux_axes_dims(head_dim: usize) -> Result<[usize; 3], String> {
    if head_dim == 128 {
        return Ok([16, 56, 56]);
    }
    if head_dim == 16 {
        return Ok([4, 6, 6]);
    }
    if head_dim < 6 || !head_dim.is_multiple_of(2) {
        return Err(format!(
            "cannot infer FLUX axes_dims_rope for head_dim={head_dim} (must be even >= 6)"
        ));
    }
    let pairs = head_dim / 2;
    let a = pairs / 4;
    let b = (pairs - a) / 2;
    let c = pairs - a - b;
    Ok([a * 2, b * 2, c * 2])
}

/// Splits `head_dim` into 4 even rotary axis dimensions summing to `head_dim` (`[32, 32, 32, 32]` for 128).
pub(crate) fn infer_flux2_axes_dims(head_dim: usize) -> Result<[usize; 4], String> {
    if !head_dim.is_multiple_of(8) || head_dim < 8 {
        return Err(format!(
            "cannot infer FLUX.2 axes_dims_rope for head_dim={head_dim} (must be multiple of 8)"
        ));
    }
    let a = head_dim / 4;
    Ok([a, a, a, a])
}
