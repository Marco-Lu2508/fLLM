//! Diffusers directory loader with strict tensor consumption tracking.
//!
//! Reads `model_index.json` and loads single or sharded `.safetensors` files for each
//! component (`transformer/`, `text_encoder/`, `vae/`). Every tensor present in a component
//! must be explicitly consumed with a matching shape; missing or unexpected tensors produce
//! an error naming them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use fllm_checkpoint::safetensors::{self, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::Value;

use super::ops::{Linear, WeightMatrix};
use super::WeightQuant;

/// Parsed `model_index.json` at the root of a diffusers pipeline directory.
#[derive(Debug, Clone)]
pub struct ModelIndex {
    pub class_name: String,
    pub components: HashMap<String, (String, String)>,
}

impl ModelIndex {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("model_index.json");
        if !path.is_file() {
            return Err(format!("diffusers directory '{}' is missing model_index.json", dir.display()));
        }
        let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let val: Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("{} must be a JSON object", path.display()))?;
        let class_name = obj
            .get("_class_name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{} is missing string field '_class_name'", path.display()))?
            .to_owned();
        let mut components = HashMap::new();
        for (key, value) in obj {
            if key.starts_with('_') {
                continue;
            }
            if let Some(arr) = value.as_array() {
                if arr.len() == 2 {
                    if let (Some(lib), Some(cls)) = (arr[0].as_str(), arr[1].as_str()) {
                        components.insert(key.clone(), (lib.to_owned(), cls.to_owned()));
                    }
                }
            }
        }
        Ok(Self {
            class_name,
            components,
        })
    }

    pub fn require_component(&self, name: &str, expected_class: Option<&str>) -> Result<(String, String), String> {
        let entry = self
            .components
            .get(name)
            .ok_or_else(|| format!("model_index.json is missing component '{name}'"))?;
        if let Some(exp) = expected_class {
            if entry.1 != exp {
                return Err(format!(
                    "model_index.json component '{name}' has class '{}', expected '{exp}'",
                    entry.1
                ));
            }
        }
        Ok(entry.clone())
    }
}

/// Reads and parses a JSON config file inside a component directory.
pub fn read_json(path: &Path) -> Result<Value, String> {
    if !path.is_file() {
        return Err(format!("missing required config file '{}'", path.display()));
    }
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
}

/// The values of a dense tensor as they lie in the file. The length is checked against the shape.
#[derive(Clone, Copy)]
enum Dense<'a> {
    F32(&'a [[u8; 4]]),
    F16(&'a [[u8; 2]]),
    BF16(&'a [[u8; 2]]),
}

/// Values per task when a tensor is converted on all cores.
const VALUES_PER_TASK: usize = 1 << 16;

impl<'a> Dense<'a> {
    fn of(t: &'a Tensor) -> Result<Self, String> {
        let bytes = t.payload.as_slice();
        let elems: usize = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| format!("tensor '{}': shape {:?} overflows usize", t.name, t.shape))?;
        let width = match t.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => {
                return Err(format!(
                    "tensor '{}': unsupported safetensors dtype '{other}' (expected F32, F16, or BF16)",
                    t.name
                ))
            }
        };
        if elems.checked_mul(width) != Some(bytes.len()) {
            return Err(format!(
                "tensor '{}': {} byte length {} != expected {}",
                t.name,
                t.dtype,
                bytes.len(),
                elems.saturating_mul(width)
            ));
        }
        Ok(match t.dtype.as_str() {
            "F32" => Self::F32(bytes.as_chunks().0),
            "F16" => Self::F16(bytes.as_chunks().0),
            _ => Self::BF16(bytes.as_chunks().0),
        })
    }

    fn len(self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) | Self::BF16(v) => v.len(),
        }
    }

    /// `out[i]` = value `from + i`
    fn read_f32(self, from: usize, out: &mut [f32]) {
        let to = from + out.len();
        match self {
            Self::F32(v) => out.iter_mut().zip(&v[from..to]).for_each(|(o, c)| *o = f32::from_le_bytes(*c)),
            Self::F16(v) => out.iter_mut().zip(&v[from..to]).for_each(|(o, c)| *o = f16::from_le_bytes(*c).to_f32()),
            Self::BF16(v) => out.iter_mut().zip(&v[from..to]).for_each(|(o, c)| *o = bf16::from_le_bytes(*c).to_f32()),
        }
    }

    fn read_bf16(self, from: usize, out: &mut [u16]) {
        let to = from + out.len();
        match self {
            Self::F32(v) => out.iter_mut().zip(&v[from..to]).for_each(|(o, c)| *o = bf16::from_f32(f32::from_le_bytes(*c)).to_bits()),
            Self::F16(v) => out.iter_mut().zip(&v[from..to]).for_each(|(o, c)| *o = bf16::from_f32(f16::from_le_bytes(*c).to_f32()).to_bits()),
            Self::BF16(v) => out.iter_mut().zip(&v[from..to]).for_each(|(o, c)| *o = u16::from_le_bytes(*c)),
        }
    }
}

/// Converts raw safetensors payload bytes into `f32` values (`F32`, `F16`, `BF16`) on all cores.
pub fn tensor_to_f32(t: &Tensor) -> Result<Vec<f32>, String> {
    let dense = Dense::of(t)?;
    let mut out = vec![0.0f32; dense.len()];
    out.par_chunks_mut(VALUES_PER_TASK).enumerate().for_each(|(i, part)| dense.read_f32(i * VALUES_PER_TASK, part));
    Ok(out)
}

/// Converts raw safetensors payload bytes directly into BF16 `u16` bits (`BF16` zero-loss copy,
/// `F16`/`F32` rounded to BF16) on all cores, without an intermediate `Vec<f32>`.
pub fn tensor_to_bf16(t: &Tensor) -> Result<Vec<u16>, String> {
    let dense = Dense::of(t)?;
    let mut out = vec![0u16; dense.len()];
    out.par_chunks_mut(VALUES_PER_TASK).enumerate().for_each(|(i, part)| dense.read_bf16(i * VALUES_PER_TASK, part));
    Ok(out)
}

/// Counts total parameter elements in a component directory by reading safetensors headers only.
pub fn component_param_elements(dir: &Path) -> Result<(u64, u64), String> {
    let (files, _) = component_safetensors_files(dir)?;
    let mut matrix_elems = 0u64;
    let mut other_elems = 0u64;
    for file in files {
        let mut f = fs::File::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut len_buf = [0u8; 8];
        std::io::Read::read_exact(&mut f, &mut len_buf)
            .map_err(|e| format!("read header len {}: {e}", file.display()))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        if hdr_len > 64 * 1024 * 1024 {
            return Err(format!("safetensors header too large ({hdr_len} bytes) in {}", file.display()));
        }
        let mut hdr = vec![0u8; hdr_len];
        std::io::Read::read_exact(&mut f, &mut hdr)
            .map_err(|e| format!("read header {}: {e}", file.display()))?;
        let val: Value =
            serde_json::from_slice(&hdr).map_err(|e| format!("parse header {}: {e}", file.display()))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("invalid header object in {}", file.display()))?;
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let Some(shape) = meta.get("shape").and_then(Value::as_array) else {
                continue;
            };
            let elems = shape
                .iter()
                .filter_map(Value::as_u64)
                .fold(1u64, u64::saturating_mul);
            if shape.len() == 2 {
                matrix_elems = matrix_elems.saturating_add(elems);
            } else {
                other_elems = other_elems.saturating_add(elems);
            }
        }
    }
    Ok((matrix_elems, other_elems))
}

/// Reads safetensors headers only and returns `(name, shape)` for every tensor in a component directory.
pub fn component_tensor_shapes(dir: &Path) -> Result<Vec<(String, Vec<usize>)>, String> {
    let (files, _) = component_safetensors_files(dir)?;
    let mut out = Vec::new();
    for file in files {
        let mut f = fs::File::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut len_buf = [0u8; 8];
        std::io::Read::read_exact(&mut f, &mut len_buf)
            .map_err(|e| format!("read header len {}: {e}", file.display()))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        if hdr_len > 64 * 1024 * 1024 {
            return Err(format!("safetensors header too large ({hdr_len} bytes) in {}", file.display()));
        }
        let mut hdr = vec![0u8; hdr_len];
        std::io::Read::read_exact(&mut f, &mut hdr)
            .map_err(|e| format!("read header {}: {e}", file.display()))?;
        let val: Value =
            serde_json::from_slice(&hdr).map_err(|e| format!("parse header {}: {e}", file.display()))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("invalid header object in {}", file.display()))?;
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let Some(shape) = meta.get("shape").and_then(Value::as_array) else {
                continue;
            };
            let dims: Vec<usize> = shape
                .iter()
                .filter_map(Value::as_u64)
                .map(|d| d as usize)
                .collect();
            out.push((name.clone(), dims));
        }
    }
    Ok(out)
}

/// Validates a shard filename against path traversal.
fn validate_shard_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!("invalid safetensors shard filename '{name}'"));
    }
    Ok(())
}

pub type ShardListing = (Vec<PathBuf>, Option<HashMap<String, String>>);
pub type TensorData = (Vec<usize>, Vec<f32>);

/// Returns the list of safetensors shard files for a component directory, supporting both
/// `model.safetensors.index.json` and `diffusion_pytorch_model.safetensors.index.json`.
pub fn component_safetensors_files(dir: &Path) -> Result<ShardListing, String> {
    if !dir.is_dir() {
        return Err(format!("component directory does not exist: '{}'", dir.display()));
    }
    for index_name in [
        "diffusion_pytorch_model.safetensors.index.json",
        "model.safetensors.index.json",
    ] {
        let index_path = dir.join(index_name);
        if index_path.is_file() {
            let v = read_json(&index_path)?;
            let wm = v
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("{} is missing 'weight_map' object", index_path.display()))?;
            let mut shards = BTreeSet::new();
            let mut map = HashMap::with_capacity(wm.len());
            for (tensor, shard_val) in wm {
                let shard = shard_val
                    .as_str()
                    .ok_or_else(|| format!("{}: shard name for '{tensor}' must be a string", index_path.display()))?;
                validate_shard_name(shard)?;
                let full = dir.join(shard);
                if !full.is_file() {
                    return Err(format!(
                        "{} references missing shard '{}'",
                        index_path.display(),
                        full.display()
                    ));
                }
                shards.insert(shard.to_owned());
                map.insert(tensor.clone(), shard.to_owned());
            }
            let files = shards.into_iter().map(|s| dir.join(s)).collect();
            return Ok((files, Some(map)));
        }
    }

    for single in ["diffusion_pytorch_model.safetensors", "model.safetensors"] {
        let p = dir.join(single);
        if p.is_file() {
            return Ok((vec![p], None));
        }
    }

    let mut found = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("read dir {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
            found.push(p);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(format!(
            "no safetensors files found in component directory '{}'",
            dir.display()
        ));
    }
    Ok((found, None))
}

/// Memory-mapped tensor bag for one component with strict consumption tracking.
pub struct TensorStore {
    component: String,
    tensors: HashMap<String, Tensor>,
    consumed: HashSet<String>,
    total: usize,
}

impl TensorStore {
    pub fn open_component(dir: &Path, component: &str) -> Result<Self, String> {
        let (files, expected_map) = component_safetensors_files(dir)?;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for file in files {
            let shard_name = file
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_owned();
            let list = safetensors::read_file(&file)?;
            for t in list {
                if let Some(map) = &expected_map {
                    match map.get(&t.name) {
                        Some(exp_shard) if exp_shard == &shard_name => {}
                        Some(exp_shard) => {
                            return Err(format!(
                                "{component}: tensor '{}' found in shard '{shard_name}', index expects '{exp_shard}'",
                                t.name
                            ));
                        }
                        None => {
                            return Err(format!(
                                "{component}: shard '{shard_name}' contains unindexed tensor '{}'",
                                t.name
                            ));
                        }
                    }
                }
                if tensors.contains_key(&t.name) {
                    return Err(format!("{component}: duplicate tensor '{}'", t.name));
                }
                tensors.insert(t.name.clone(), t);
            }
        }
        if let Some(map) = expected_map {
            let mut missing: Vec<String> = map
                .keys()
                .filter(|k| !tensors.contains_key(k.as_str()))
                .cloned()
                .collect();
            missing.sort();
            if !missing.is_empty() {
                return Err(format!(
                    "{component}: shard index references missing tensor(s): {}",
                    missing.join(", ")
                ));
            }
        }
        let total = tensors.len();
        Ok(Self {
            component: component.to_owned(),
            tensors,
            consumed: HashSet::with_capacity(total),
            total,
        })
    }

    pub fn total_tensors(&self) -> usize {
        self.total
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(super) fn take_raw(&mut self, name: &str, expected_shape: Option<&[usize]>) -> Result<Tensor, String> {
        let t = self
            .tensors
            .remove(name)
            .ok_or_else(|| format!("{}: missing required tensor '{name}'", self.component))?;
        if let Some(exp) = expected_shape {
            let got: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            if got != exp {
                return Err(format!(
                    "{}: tensor '{name}' has shape {:?}, expected {:?}",
                    self.component, got, exp
                ));
            }
        }
        self.consumed.insert(name.to_owned());
        Ok(t)
    }

    pub fn take_f32(&mut self, name: &str, expected_shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<f32>), String> {
        let t = self.take_raw(name, expected_shape)?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let data = tensor_to_f32(&t)?;
        Ok((shape, data))
    }

    pub fn take_opt_f32(
        &mut self,
        name: &str,
        expected_shape: Option<&[usize]>,
    ) -> Result<Option<TensorData>, String> {
        if !self.contains(name) {
            return Ok(None);
        }
        Ok(Some(self.take_f32(name, expected_shape)?))
    }

    pub fn take_vec(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (_, data) = self.take_f32(name, Some(&[expected_len]))?;
        Ok(data)
    }

    /// Strictly consumes a scalar tensor (shape `[]`) such as `bn.num_batches_tracked` without float conversion.
    pub fn consume_scalar(&mut self, name: &str) -> Result<(), String> {
        let _ = self.take_raw(name, Some(&[]))?;
        Ok(())
    }

    pub fn take_weight_matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        quant: WeightQuant,
    ) -> Result<WeightMatrix, String> {
        let t = self.take_raw(name, Some(&[rows, cols]))?;
        match quant {
            // the same size without a rounding, as for a model in one file
            WeightQuant::BF16 if t.dtype == "F16" => WeightMatrix::from_raw_quant(name, crate::backend::QuantType::F16, t.payload.as_slice().to_vec(), rows, cols),
            WeightQuant::BF16 => {
                let data = tensor_to_bf16(&t)?;
                Ok(WeightMatrix::from_bf16_bits(name, data, rows, cols))
            }
            _ => {
                let dense = Dense::of(&t)?;
                // (row by row out of the mapped file: no copy of the whole matrix in FP32)
                if let Some(m) = WeightMatrix::quantized_from(name, rows, cols, quant, |from, out| dense.read_f32(from, out)) {
                    return Ok(m);
                }
                Ok(WeightMatrix::from_f32(name, tensor_to_f32(&t)?, rows, cols, quant))
            }
        }
    }

    pub fn take_linear(
        &mut self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        has_bias: bool,
        quant: WeightQuant,
    ) -> Result<Linear, String> {
        let w_name = format!("{prefix}.weight");
        let weight = self.take_weight_matrix(&w_name, out_features, in_features, quant)?;
        let bias = if has_bias {
            Some(self.take_vec(&format!("{prefix}.bias"), out_features)?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }

    /// Verifies that EVERY tensor loaded from disk was consumed. Returns an error naming leftovers.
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

#[cfg(test)]
mod tests {
    use super::*;
    use fllm_checkpoint::{quantize_row, QType};

    fn owned(bytes: Vec<u8>) -> safetensors::Payload {
        let all = 0..bytes.len();
        safetensors::Payload::Owned(std::sync::Arc::new(bytes), all)
    }

    fn stored(dtype: &str, values: &[f32], rows: usize) -> Tensor {
        let bytes: Vec<u8> = match dtype {
            "F32" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            "F16" => values.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect(),
            _ => values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect(),
        };
        Tensor { name: "w".into(), dtype: dtype.into(), shape: vec![rows as u64, (values.len() / rows) as u64], payload: owned(bytes) }
    }

    /// Reading on all cores and quantizing out of the file give the bytes of the plain way: every value converted, then row by row.
    #[test]
    fn weights_are_the_same_whichever_way_they_are_read() {
        let (rows, cols) = (300, 512);
        let values: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.37).sin() * (0.1 + (i / cols) as f32 * 0.01)).collect();
        for dtype in ["F32", "F16", "BF16"] {
            let t = stored(dtype, &values, rows);
            let plain: Vec<f32> = match dtype {
                "F32" => values.clone(),
                "F16" => values.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
                _ => values.iter().map(|&v| bf16::from_f32(v).to_f32()).collect(),
            };
            assert!(tensor_to_f32(&t).unwrap() == plain, "{dtype}");
            assert!(tensor_to_bf16(&t).unwrap() == plain.iter().map(|&v| bf16::from_f32(v).to_bits()).collect::<Vec<_>>(), "{dtype}");
            for (quant, qt) in [(WeightQuant::Q8_0, QType::Q8_0), (WeightQuant::Q4K, QType::Q4K)] {
                let mut want = Vec::new();
                plain.chunks_exact(cols).for_each(|row| quantize_row(qt, row, &mut want));
                let mut store = TensorStore {
                    component: "transformer".into(),
                    tensors: HashMap::from([("w".to_owned(), stored(dtype, &values, rows))]),
                    consumed: HashSet::new(),
                    total: 1,
                };
                let got = store.take_weight_matrix("w", rows, cols, quant).unwrap();
                assert!(got.with_raw_bytes(<[u8]>::to_vec).unwrap() == want, "{dtype} {quant:?}");
            }
        }
        let mut short = stored("F16", &values, rows);
        short.shape[0] += 1;
        assert!(tensor_to_f32(&short).unwrap_err().contains("byte length"));
    }
}
