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

/// Converts raw safetensors payload bytes into `f32` values (`F32`, `F16`, `BF16`).
pub fn tensor_to_f32(t: &Tensor) -> Result<Vec<f32>, String> {
    let bytes = t.payload.as_slice();
    let elems: usize = t
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .ok_or_else(|| format!("tensor '{}': shape {:?} overflows usize", t.name, t.shape))?;
    match t.dtype.as_str() {
        "F32" => {
            if bytes.len() != elems * 4 {
                return Err(format!(
                    "tensor '{}': F32 byte length {} != expected {}",
                    t.name,
                    bytes.len(),
                    elems * 4
                ));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "F16" => {
            if bytes.len() != elems * 2 {
                return Err(format!(
                    "tensor '{}': F16 byte length {} != expected {}",
                    t.name,
                    bytes.len(),
                    elems * 2
                ));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        "BF16" => {
            if bytes.len() != elems * 2 {
                return Err(format!(
                    "tensor '{}': BF16 byte length {} != expected {}",
                    t.name,
                    bytes.len(),
                    elems * 2
                ));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        other => Err(format!(
            "tensor '{}': unsupported safetensors dtype '{other}' (expected F32, F16, or BF16)",
            t.name
        )),
    }
}

/// Validates a shard filename against path traversal.
fn validate_shard_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!("invalid safetensors shard filename '{name}'"));
    }
    Ok(())
}

/// Returns the list of safetensors shard files for a component directory, supporting both
/// `model.safetensors.index.json` and `diffusion_pytorch_model.safetensors.index.json`.
pub fn component_safetensors_files(dir: &Path) -> Result<(Vec<PathBuf>, Option<HashMap<String, String>>), String> {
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

    fn take_raw(&mut self, name: &str, expected_shape: Option<&[usize]>) -> Result<Tensor, String> {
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
    ) -> Result<Option<(Vec<usize>, Vec<f32>)>, String> {
        if !self.contains(name) {
            return Ok(None);
        }
        Ok(Some(self.take_f32(name, expected_shape)?))
    }

    pub fn take_vec(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (_, data) = self.take_f32(name, Some(&[expected_len]))?;
        Ok(data)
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
        let (_, data) = self.take_f32(&w_name, Some(&[out_features, in_features]))?;
        let weight = WeightMatrix::from_f32(&w_name, data, out_features, in_features, quant);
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
