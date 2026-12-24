//! Dynamic per-request LoRA overlay supporting `diffusers`, `ComfyUI`, and `kohya` key formats.
//!
//! Never mutates base weights (works identically on `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, and any
//! GGML quantized base matrix). Multiple LoRAs sum linearly:
//!
//! `y += sum_k (strength_k * alpha_k / rank_k) * ((x @ A_k^T) @ B_k^T)`
//!
//! When `strength == 0.0` (or no LoRA matches a layer), zero extra work is performed.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use super::formats::{strip_diffusion_prefix, UnifiedTensorStore};
use super::ops::{linear_f32_cpu, BackendSession};
use crate::backend::DeviceBuffer;

/// One LoRA specification on an image generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    /// Local path or Hugging Face file ref (`owner/repo:path/to/lora.safetensors` / `hf://...`).
    pub path: String,
    pub strength: f32,
}

/// One low-rank adapter matrix pair `(A: [rank, in], B: [out, rank])` targeting one canonical
/// diffusers linear layer (without trailing `.weight`).
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub cache_key: String,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub alpha: f32,
    pub strength: f32,
    /// `[rank, in_features]` row-major.
    pub a: Vec<f32>,
    /// `[out_features, rank]` row-major.
    pub b: Vec<f32>,
}

impl LoraAdapter {
    pub fn scale(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.strength * (self.alpha / self.rank as f32)
        }
    }

    pub fn device_bytes(&self) -> u64 {
        ((self.a.len() + self.b.len()) * 4) as u64
    }

    /// Computes `out[b, o] += scale * ((x @ A^T) @ B^T)[b, o]` in place on CPU.
    pub fn apply_cpu(&self, x: &[f32], batch: usize, out: &mut [f32]) -> Result<(), String> {
        let s = self.scale();
        if s == 0.0 {
            return Ok(());
        }
        if x.len() != batch * self.in_features {
            return Err(format!(
                "LoRA input len {} != batch({batch}) * in({})",
                x.len(),
                self.in_features
            ));
        }
        if out.len() != batch * self.out_features {
            return Err(format!(
                "LoRA output len {} != batch({batch}) * out({})",
                out.len(),
                self.out_features
            ));
        }
        let h = linear_f32_cpu(x, batch, &self.a, self.rank, self.in_features, None);
        let delta = linear_f32_cpu(&h, batch, &self.b, self.out_features, self.rank, None);
        for (o, d) in out.iter_mut().zip(delta.iter()) {
            *o += s * *d;
        }
        Ok(())
    }
}

/// Architecture family controlling LoRA key translation and row-layout transforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraFamily {
    ZImage,
    Flux,
    Flux2,
    Sdxl,
}

impl LoraFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ZImage => "z-image",
            Self::Flux => "flux",
            Self::Flux2 => "flux2",
            Self::Sdxl => "sdxl",
        }
    }
}

/// Summary of how a [`LoraSet`] matched the loaded pipeline's linear layers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoraReport {
    pub applied: usize,
    pub skipped: Vec<String>,
}

/// Collection of active LoRA adapters keyed by canonical diffusers target name
/// (e.g. `layers.0.attention.to_q`, `transformer_blocks.0.attn.to_q`, `single_transformer_blocks.0.proj_mlp`).
#[derive(Debug, Default, Clone)]
pub struct LoraSet {
    adapters: HashMap<String, Vec<LoraAdapter>>,
    pub files_loaded: Vec<String>,
    /// Raw stems found across loaded LoRA files (used for diagnostics and skipped reporting).
    pub raw_stems: Vec<String>,
    /// Stems recognized as text-encoder LoRAs (`lora_te1_`, `lora_te2_`, `text_encoder.`).
    pub text_encoder_stems: Vec<String>,
    /// Weights of convolutions with their adapters added, see [`LoraSet::merged`].
    merged: Arc<Mutex<HashMap<String, Arc<Vec<f32>>>>>,
}

impl LoraSet {
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn layer_count(&self) -> usize {
        self.adapters.len()
    }

    /// Total FP32 device bytes needed to cache all active LoRA A and B matrices on the device.
    pub fn device_bytes(&self) -> u64 {
        self.adapters
            .values()
            .flatten()
            .filter(|a| a.scale() != 0.0)
            .map(LoraAdapter::device_bytes)
            .sum()
    }

    pub fn keys(&self) -> Vec<String> {
        let mut ks: Vec<String> = self.adapters.keys().cloned().collect();
        ks.sort();
        ks
    }

    pub fn adapters_for(&self, weight_name: &str) -> Option<&[LoraAdapter]> {
        let key = normalize_target_key(weight_name);
        self.adapters.get(&key).map(Vec::as_slice)
    }

    /// Validates all loaded LoRA adapters against the real linear layers `(name, in, out)` of
    /// the loaded model. Rejects any target with a shape mismatch, and rejects a LoRA set when
    /// zero transformer targets match (naming the expected family and found keys). Text encoder
    /// LoRA keys (`lora_te1_`, `lora_te2_`, `text_encoder.`) are reported as skipped.
    pub fn validate_against_pipeline(
        &mut self,
        family: LoraFamily,
        real_layers: &[(String, usize, usize)],
    ) -> Result<LoraReport, String> {
        let layer_map: HashMap<&str, (usize, usize)> = real_layers
            .iter()
            .map(|(n, i, o)| (n.as_str(), (*i, *o)))
            .collect();
        let mut applied = 0usize;
        let mut skipped = Vec::new();
        for te_stem in &self.text_encoder_stems {
            skipped.push(format!("{te_stem} (text encoder LoRA skipped)"));
        }

        let mut keys: Vec<String> = self.adapters.keys().cloned().collect();
        keys.sort();
        let mut to_remove = Vec::new();
        for k in keys {
            match layer_map.get(k.as_str()) {
                Some(&(exp_in, exp_out)) => {
                    for ad in &self.adapters[&k] {
                        if ad.in_features != exp_in || ad.out_features != exp_out {
                            return Err(format!(
                                "LoRA shape mismatch for family '{}' at layer '{k}': expected (out={exp_out}, in={exp_in}), got (out={}, in={})",
                                family.as_str(),
                                ad.out_features,
                                ad.in_features
                            ));
                        }
                        applied += 1;
                    }
                }
                None => {
                    to_remove.push(k);
                }
            }
        }
        for k in to_remove {
            self.adapters.remove(&k);
            skipped.push(format!("{k} (not in {} model)", family.as_str()));
        }

        if applied == 0 && !self.raw_stems.is_empty() {
            let sample: Vec<&str> = self.raw_stems.iter().take(8).map(String::as_str).collect();
            return Err(format!(
                "LoRA matched 0 layers of '{}' model; found keys: [{}]{}",
                family.as_str(),
                sample.join(", "),
                if self.raw_stems.len() > 8 {
                    format!(" (+{} more)", self.raw_stems.len() - 8)
                } else {
                    String::new()
                }
            ));
        }
        Ok(LoraReport { applied, skipped })
    }

    /// `weight + sum(scale * B @ A)` for a convolution `[out, in * k * k]`, computed once per request; `None` if no adapter names it.
    /// A second convolution at every step would cost more than this one product.
    pub fn merged(&self, layer: &str, weight: &[f32]) -> Option<Arc<Vec<f32>>> {
        let list = self.adapters_for(layer)?;
        let mut done = self.merged.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = done.get(layer) {
            return Some(Arc::clone(known));
        }
        let mut sum = weight.to_vec();
        for ad in list.iter().filter(|ad| ad.scale() != 0.0) {
            let scale = ad.scale();
            sum.par_chunks_mut(ad.in_features).zip(ad.b.par_chunks(ad.rank)).for_each(|(row, b)| {
                for (a, b) in ad.a.chunks_exact(ad.in_features).zip(b) {
                    let f = scale * b;
                    row.iter_mut().zip(a).for_each(|(w, a)| *w += f * a);
                }
            });
        }
        let sum = Arc::new(sum);
        done.insert(layer.to_owned(), Arc::clone(&sum));
        Some(sum)
    }

    /// Applies all matching LoRA adapters on CPU in place.
    pub fn apply_cpu(&self, weight_name: &str, x: &[f32], batch: usize, out: &mut [f32]) -> Result<(), String> {
        let Some(list) = self.adapters_for(weight_name) else {
            return Ok(());
        };
        for ad in list {
            ad.apply_cpu(x, batch, out)?;
        }
        Ok(())
    }

    /// Applies all matching LoRA adapters directly on the device via `BackendSession`:
    /// caches A and B as FP32 `DeviceWeight`s once per LoRA file, runs two device linear ops
    /// (`h = x @ A^T`, `delta = h @ B^T`) and one scaled addition (`out += scale * delta`).
    /// Never mutates the base `DeviceWeight` and performs zero host↔device transfers per step.
    /// If the backend lacks an operation, falls back to CPU and records it in `cpu_fallbacks`.
    pub fn apply_dev(
        &self,
        weight_name: &str,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let Some(list) = self.adapters_for(weight_name) else {
            return Ok(());
        };
        for ad in list {
            let scale = ad.scale();
            if scale == 0.0 {
                continue;
            }
            let a_key = format!("lora.{}.a", ad.cache_key);
            let b_key = format!("lora.{}.b", ad.cache_key);
            let mut h_buf = None;
            let mut d_buf = None;
            let res = (|| -> Result<(), String> {
                h_buf = Some(s.scratch_buf("lora_h", batch * ad.rank)?);
                d_buf = Some(s.scratch_buf("lora_d", batch * ad.out_features)?);
                let h = h_buf.as_mut().unwrap();
                let d = d_buf.as_mut().unwrap();
                s.ensure_f32_weight_and_linear_dev(
                    &a_key,
                    &ad.a,
                    ad.rank,
                    ad.in_features,
                    x,
                    batch,
                    h,
                )?;
                s.ensure_f32_weight_and_linear_dev(
                    &b_key,
                    &ad.b,
                    ad.out_features,
                    ad.rank,
                    h,
                    batch,
                    d,
                )?;
                s.residual_add_dev(out, d, batch * ad.out_features, scale)
            })();
            if let Some(b) = h_buf {
                s.return_scratch("lora_h", b);
            }
            if let Some(b) = d_buf {
                s.return_scratch("lora_d", b);
            }
            res?;
        }
        Ok(())
    }

    /// Merges one LoRA `.safetensors` file (diffusers, ComfyUI, or kohya format) with `strength`.
    pub fn load_file(&mut self, path: &Path, strength: f32, source_label: &str) -> Result<usize, String> {
        self.load_file_for_family(path, strength, source_label, None, &[])
    }

    /// Family-aware LoRA loader generating kohya aliases from the real linear layers of the model.
    pub fn load_file_for_family(
        &mut self,
        path: &Path,
        strength: f32,
        source_label: &str,
        family: Option<LoraFamily>,
        real_layers: &[(String, usize, usize)],
    ) -> Result<usize, String> {
        if !strength.is_finite() {
            return Err(format!(
                "LoRA '{}': strength must be finite, got {strength}",
                path.display()
            ));
        }
        if !path.is_file() {
            return Err(format!("LoRA file does not exist: '{}'", path.display()));
        }
        if strength == 0.0 {
            return Ok(0);
        }
        let aliases = family.map(|f| build_kohya_aliases(f, real_layers));
        let mut store = UnifiedTensorStore::open_file(path, "lora")?;
        let all_names: Vec<String> = store.tensor_shapes().into_iter().map(|(n, _)| n).collect();

        #[derive(Default)]
        struct LoraStemKeys {
            a: Option<String>,
            b: Option<String>,
            alpha: Option<String>,
        }
        let mut stems: HashMap<String, LoraStemKeys> = HashMap::new();
        let mut seen = HashSet::new();
        for name in &all_names {
            if let Some(stem) = name
                .strip_suffix(".lora_A.default.weight")
                .or_else(|| name.strip_suffix(".lora_A.weight"))
                .or_else(|| name.strip_suffix(".lora_down.weight"))
            {
                stems.entry(stem.to_owned()).or_default().a = Some(name.clone());
                seen.insert(name.clone());
            } else if let Some(stem) = name
                .strip_suffix(".lora_B.default.weight")
                .or_else(|| name.strip_suffix(".lora_B.weight"))
                .or_else(|| name.strip_suffix(".lora_up.weight"))
            {
                stems.entry(stem.to_owned()).or_default().b = Some(name.clone());
                seen.insert(name.clone());
            } else if let Some(stem) = name.strip_suffix(".alpha") {
                stems.entry(stem.to_owned()).or_default().alpha = Some(name.clone());
                seen.insert(name.clone());
            }
        }
        for name in &all_names {
            if !seen.contains(name) {
                return Err(format!(
                    "lora '{}': unrecognized LoRA tensor key '{name}'",
                    path.display()
                ));
            }
        }

        let mut added = 0usize;
        let mut sorted_stems: Vec<(String, LoraStemKeys)> = stems.into_iter().collect();
        sorted_stems.sort_by(|a, b| a.0.cmp(&b.0));

        for (raw_stem, LoraStemKeys { a: a_opt, b: b_opt, alpha: alpha_opt }) in sorted_stems {
            let (Some(a_key), Some(b_key)) = (a_opt, b_opt) else {
                return Err(format!(
                    "lora '{}': incomplete LoRA pair for '{raw_stem}' (requires both A/down and B/up tensors)",
                    path.display()
                ));
            };
            let (a_shape, a_data) = store.take_f32(&a_key, None)?;
            let (b_shape, mut b_data) = store.take_f32(&b_key, None)?;
            // A convolution `[rank, in, k, k]` and `[out, rank, 1, 1]` is the product of two matrices as well: `[out, rank] x [rank, in * k * k]`.
            let matrices = a_shape.len() == 2 && b_shape.len() == 2;
            if !matrices && (a_shape.len() != 4 || b_shape.len() != 4 || b_shape[2..] != [1, 1]) {
                return Err(format!(
                    "lora '{}': '{raw_stem}' must be two matrices or a convolution followed by one of 1x1, got A={a_shape:?}, B={b_shape:?}",
                    path.display()
                ));
            }
            let (rank, in_f) = (a_shape[0], a_shape[1..].iter().product::<usize>());
            let (out_f, b_rank) = (b_shape[0], b_shape[1]);
            if rank == 0 || rank != b_rank {
                return Err(format!(
                    "lora '{}': '{raw_stem}' rank mismatch A={a_shape:?} vs B={b_shape:?}",
                    path.display()
                ));
            }
            let alpha = match alpha_opt {
                Some(ak) => {
                    let (_, av) = store.take_f32(&ak, None)?;
                    if av.len() != 1 {
                        return Err(format!("lora '{}': alpha '{ak}' must have 1 element", path.display()));
                    }
                    if !av[0].is_finite() {
                        return Err(format!("lora '{}': alpha '{ak}' must be finite, got {}", path.display(), av[0]));
                    }
                    av[0]
                }
                None => rank as f32,
            };

            self.raw_stems.push(raw_stem.clone());
            if is_text_encoder_lora_stem(&raw_stem) {
                self.text_encoder_stems.push(raw_stem);
                continue;
            }

            let targets = map_lora_stem_for_family(
                family,
                &raw_stem,
                out_f,
                in_f,
                aliases.as_ref(),
            );
            let file_idx = self.files_loaded.len();
            if targets.len() == 1 {
                let (target, _, _, swap_halves) = &targets[0];
                if *swap_halves && out_f.is_multiple_of(2) {
                    swap_matrix_row_halves(&mut b_data, out_f, rank);
                }
                let entry = self.adapters.entry(target.clone()).or_default();
                let cache_key = format!("f{file_idx}.{target}.{}", entry.len());
                entry.push(LoraAdapter {
                    cache_key,
                    rank,
                    in_features: in_f,
                    out_features: out_f,
                    alpha,
                    strength,
                    a: a_data,
                    b: b_data,
                });
                added += 1;
            } else {
                // Split fused B rows (`[out_total, rank]`) into per-projection adapters.
                for (target, row_start, row_count, swap_halves) in targets {
                    let mut b_slice =
                        b_data[row_start * rank..(row_start + row_count) * rank].to_vec();
                    if swap_halves && row_count.is_multiple_of(2) {
                        swap_matrix_row_halves(&mut b_slice, row_count, rank);
                    }
                    let entry = self.adapters.entry(target.clone()).or_default();
                    let cache_key = format!("f{file_idx}.{target}.{}", entry.len());
                    entry.push(LoraAdapter {
                        cache_key,
                        rank,
                        in_features: in_f,
                        out_features: row_count,
                        alpha,
                        strength,
                        a: a_data.clone(),
                        b: b_slice,
                    });
                    added += 1;
                }
            }
        }
        store.finish_strict()?;
        self.files_loaded.push(source_label.to_owned());
        Ok(added)
    }

    /// Loads all `LoraSpec` entries into a single `LoraSet`. Returns `None` if no active adapter applies.
    pub fn from_specs(specs: &[LoraSpec]) -> Result<Option<Arc<Self>>, String> {
        Self::from_specs_for_family(specs, None, &[])
    }

    /// Family-aware loader for `LoraSpec` entries.
    pub fn from_specs_for_family(
        specs: &[LoraSpec],
        family: Option<LoraFamily>,
        real_layers: &[(String, usize, usize)],
    ) -> Result<Option<Arc<Self>>, String> {
        let mut set = Self::default();
        for spec in specs {
            if spec.path.trim().is_empty() {
                return Err("LoRA path must not be empty".into());
            }
            if !spec.strength.is_finite() {
                return Err(format!(
                    "LoRA '{}': strength must be finite, got {}",
                    spec.path, spec.strength
                ));
            }
            let (local, label) = crate::hub::resolve_hf_file(&spec.path, None, false)?;
            set.load_file_for_family(&local, spec.strength, &label, family, real_layers)?;
        }
        if set.is_empty() && set.text_encoder_stems.is_empty() {
            Ok(None)
        } else {
            Ok(Some(Arc::new(set)))
        }
    }

    /// Loads and validates `LoraSpec` entries against a loaded pipeline's family and real layers.
    pub fn from_specs_validated(
        specs: &[LoraSpec],
        family: LoraFamily,
        real_layers: &[(String, usize, usize)],
    ) -> Result<(Option<Arc<Self>>, LoraReport), String> {
        let mut set = Self::default();
        for spec in specs {
            if spec.path.trim().is_empty() {
                return Err("LoRA path must not be empty".into());
            }
            if !spec.strength.is_finite() {
                return Err(format!(
                    "LoRA '{}': strength must be finite, got {}",
                    spec.path, spec.strength
                ));
            }
            let (local, label) = crate::hub::resolve_hf_file(&spec.path, None, false)?;
            set.load_file_for_family(&local, spec.strength, &label, Some(family), real_layers)?;
        }
        let report = set.validate_against_pipeline(family, real_layers)?;
        if set.is_empty() {
            Ok((None, report))
        } else {
            Ok((Some(Arc::new(set)), report))
        }
    }
}

/// Returns true for common kohya / diffusers text-encoder LoRA keys.
pub fn is_text_encoder_lora_stem(raw_stem: &str) -> bool {
    raw_stem.starts_with("lora_te1_")
        || raw_stem.starts_with("lora_te2_")
        || raw_stem.starts_with("lora_te_")
        || raw_stem.starts_with("text_encoder.")
        || raw_stem.starts_with("text_encoder_2.")
}

/// A layer of the SDXL UNet as the engine has it: the projection of a feed-forward block is kept as its two halves.
fn sdxl_targets(canonical: &str, out_features: usize) -> Vec<(String, usize, usize, bool)> {
    if canonical.ends_with(".ff.net.0.proj") {
        let half = out_features / 2;
        return super::unet::FF_HALVES.iter().enumerate().map(|(i, name)| (format!("{canonical}.{name}"), i * half, half, false)).collect();
    }
    vec![(canonical.to_owned(), 0, out_features, false)]
}

/// Every name a layer of the SDXL UNet has in adapter files, without the prefix: diffusers and the original layout, also with underscores.
fn sdxl_aliases(real_layers: &[(String, usize, usize)]) -> HashMap<String, String> {
    let level = |side: &str| real_layers.iter().filter_map(|(n, ..)| n.strip_prefix(side)?.split('.').next()?.parse::<usize>().ok()).max().map_or(0, |i| i + 1);
    let levels = level("down_blocks.").max(level("up_blocks."));
    let attention = |i: usize| real_layers.iter().any(|(n, ..)| n.starts_with(&format!("down_blocks.{i}.attentions.")));
    let cfg = super::unet::UnetConfig {
        in_channels: 4,
        out_channels: 4,
        block_out_channels: vec![0; levels],
        layers_per_block: 2,
        transformer_layers: (0..levels).map(|i| usize::from(attention(i))).collect(),
        heads: Vec::new(),
        cross_attention_dim: 0,
        addition_time_embed_dim: 0,
        addition_input_dim: 0,
        norm_groups: 0,
    };
    let mut map = HashMap::new();
    for (name, ..) in real_layers {
        let canonical = super::unet::FF_HALVES.iter().find_map(|h| name.strip_suffix(&format!(".{h}"))).unwrap_or(name);
        for alias in [Some(canonical.to_owned()), super::unet::ldm_name(canonical, &cfg)].into_iter().flatten() {
            map.insert(alias.replace('.', "_"), canonical.to_owned());
            map.insert(alias, canonical.to_owned());
        }
    }
    map
}

fn swap_matrix_row_halves(b: &mut [f32], rows: usize, cols: usize) {
    let half = (rows / 2) * cols;
    let (first, second) = b.split_at_mut(half);
    first.swap_with_slice(&mut second[..half]);
}

/// Normalizes a `WeightMatrix` name (e.g. `layers.0.attention.to_q.weight` or
/// `flux.transformer_blocks.0.attn.to_q.weight`) into the canonical diffusers LoRA lookup key.
pub fn normalize_target_key(name: &str) -> String {
    let mut s = strip_diffusion_prefix(name);
    for prefix in ["transformer.", "flux."] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.strip_suffix(".weight").unwrap_or(s).to_owned()
}

/// Generates kohya underscore aliases (`lora_unet_*` / `lora_transformer_*`) directly from the
/// real canonical linear layers of the loaded model (plus their ComfyUI/BFL equivalents) instead
/// of applying a fragile chain of string `.replace(...)` calls.
pub fn build_kohya_aliases(
    family: LoraFamily,
    real_layers: &[(String, usize, usize)],
) -> HashMap<String, String> {
    if family == LoraFamily::Sdxl {
        return sdxl_aliases(real_layers);
    }
    let mut map = HashMap::new();
    let to_kohya = |s: &str| s.replace(['.', '-'], "_");
    let insert = |m: &mut HashMap<String, String>, alias: String, canonical: &str| {
        m.entry(to_kohya(&alias)).or_insert_with(|| canonical.to_owned());
        m.entry(alias).or_insert_with(|| canonical.to_owned());
    };
    for (canon, _, _) in real_layers {
        insert(&mut map, canon.clone(), canon);
        match family {
            LoraFamily::ZImage => {
                if canon.starts_with("all_x_embedder.") {
                    insert(&mut map, "x_embedder".to_owned(), canon);
                } else if let Some(rest) = canon.strip_prefix("all_final_layer.") {
                    if let Some((_, tail)) = rest.split_once('.') {
                        insert(&mut map, format!("final_layer.{tail}"), canon);
                    }
                } else if let Some(prefix) = canon.strip_suffix(".attention.to_out.0") {
                    insert(&mut map, format!("{prefix}.attention.out"), canon);
                }
            }
            LoraFamily::Flux => {
                match canon.as_str() {
                    "x_embedder" => insert(&mut map, "img_in".to_owned(), canon),
                    "context_embedder" => insert(&mut map, "txt_in".to_owned(), canon),
                    "time_text_embed.timestep_embedder.linear_1" => {
                        insert(&mut map, "time_in.in_layer".to_owned(), canon);
                    }
                    "time_text_embed.timestep_embedder.linear_2" => {
                        insert(&mut map, "time_in.out_layer".to_owned(), canon);
                    }
                    "time_text_embed.guidance_embedder.linear_1" => {
                        insert(&mut map, "guidance_in.in_layer".to_owned(), canon);
                    }
                    "time_text_embed.guidance_embedder.linear_2" => {
                        insert(&mut map, "guidance_in.out_layer".to_owned(), canon);
                    }
                    "time_text_embed.text_embedder.linear_1" => {
                        insert(&mut map, "vector_in.in_layer".to_owned(), canon);
                    }
                    "time_text_embed.text_embedder.linear_2" => {
                        insert(&mut map, "vector_in.out_layer".to_owned(), canon);
                    }
                    "norm_out.linear" => {
                        insert(&mut map, "final_layer.adaLN_modulation.1".to_owned(), canon);
                    }
                    "proj_out" => {
                        insert(&mut map, "final_layer.linear".to_owned(), canon);
                    }
                    _ => {}
                }
                if let Some(rest) = canon.strip_prefix("transformer_blocks.") {
                    if let Some((idx, tail)) = rest.split_once('.') {
                        let bfl_tail = match tail {
                            "attn.to_out.0" => Some("img_attn.proj"),
                            "attn.to_add_out" => Some("txt_attn.proj"),
                            "norm1.linear" => Some("img_mod.lin"),
                            "norm1_context.linear" => Some("txt_mod.lin"),
                            "ff.net.0.proj" => Some("img_mlp.0"),
                            "ff.net.2" => Some("img_mlp.2"),
                            "ff_context.net.0.proj" => Some("txt_mlp.0"),
                            "ff_context.net.2" => Some("txt_mlp.2"),
                            _ => None,
                        };
                        if let Some(bt) = bfl_tail {
                            insert(&mut map, format!("double_blocks.{idx}.{bt}"), canon);
                        }
                    }
                } else if let Some(rest) = canon.strip_prefix("single_transformer_blocks.") {
                    if let Some((idx, tail)) = rest.split_once('.') {
                        let bfl_tail = match tail {
                            "proj_out" => Some("linear2"),
                            "norm.linear" => Some("modulation.lin"),
                            _ => None,
                        };
                        if let Some(bt) = bfl_tail {
                            insert(&mut map, format!("single_blocks.{idx}.{bt}"), canon);
                        }
                    }
                }
            }
            LoraFamily::Sdxl => {}
            LoraFamily::Flux2 => {
                match canon.as_str() {
                    "x_embedder" => insert(&mut map, "img_in".to_owned(), canon),
                    "context_embedder" => insert(&mut map, "txt_in".to_owned(), canon),
                    "time_guidance_embed.timestep_embedder.linear_1" => {
                        insert(&mut map, "time_in.in_layer".to_owned(), canon);
                    }
                    "time_guidance_embed.timestep_embedder.linear_2" => {
                        insert(&mut map, "time_in.out_layer".to_owned(), canon);
                    }
                    "time_guidance_embed.guidance_embedder.linear_1" => {
                        insert(&mut map, "guidance_in.in_layer".to_owned(), canon);
                    }
                    "time_guidance_embed.guidance_embedder.linear_2" => {
                        insert(&mut map, "guidance_in.out_layer".to_owned(), canon);
                    }
                    "double_stream_modulation_img.linear" => {
                        insert(&mut map, "double_stream_modulation_img.lin".to_owned(), canon);
                    }
                    "double_stream_modulation_txt.linear" => {
                        insert(&mut map, "double_stream_modulation_txt.lin".to_owned(), canon);
                    }
                    "single_stream_modulation.linear" => {
                        insert(&mut map, "single_stream_modulation.lin".to_owned(), canon);
                    }
                    "norm_out.linear" => {
                        insert(&mut map, "final_layer.adaLN_modulation.1".to_owned(), canon);
                    }
                    "proj_out" => {
                        insert(&mut map, "final_layer.linear".to_owned(), canon);
                    }
                    _ => {}
                }
                if let Some(rest) = canon.strip_prefix("transformer_blocks.") {
                    if let Some((idx, tail)) = rest.split_once('.') {
                        let bfl_tail = match tail {
                            "attn.to_out.0" => Some("img_attn.proj"),
                            "attn.to_add_out" => Some("txt_attn.proj"),
                            "ff.linear_in" => Some("img_mlp.0"),
                            "ff.linear_out" => Some("img_mlp.2"),
                            "ff_context.linear_in" => Some("txt_mlp.0"),
                            "ff_context.linear_out" => Some("txt_mlp.2"),
                            _ => None,
                        };
                        if let Some(bt) = bfl_tail {
                            insert(&mut map, format!("double_blocks.{idx}.{bt}"), canon);
                        }
                    }
                } else if let Some(rest) = canon.strip_prefix("single_transformer_blocks.") {
                    if let Some((idx, tail)) = rest.split_once('.') {
                        let bfl_tail = match tail {
                            "attn.to_qkv_mlp_proj" => Some("linear1"),
                            "attn.to_out" => Some("linear2"),
                            _ => None,
                        };
                        if let Some(bt) = bfl_tail {
                            insert(&mut map, format!("single_blocks.{idx}.{bt}"), canon);
                        }
                    }
                }
            }
        }
    }
    map
}

/// Maps a LoRA stem from `diffusers`, `ComfyUI`/`BFL`, or `kohya` naming into one or more
/// `(canonical_diffusers_key, row_start, row_count, swap_b_halves)` targets.
pub fn map_lora_stem_for_family(
    family: Option<LoraFamily>,
    raw_stem: &str,
    out_features: usize,
    in_features: usize,
    aliases: Option<&HashMap<String, String>>,
) -> Vec<(String, usize, usize, bool)> {
    let s = strip_diffusion_prefix(raw_stem);
    let s = s.strip_prefix("diffusion_model.").unwrap_or(s);
    if family == Some(LoraFamily::Sdxl) {
        // `unet.….to_q.lora`, `unet.….processor.to_q_lora` and `to_out_lora` are older spellings of diffusers
        let s = s.strip_prefix("lora_unet_").or_else(|| s.strip_prefix("unet.")).unwrap_or(s);
        let s = s.strip_suffix(".lora").unwrap_or(s).replace(".processor.", ".");
        let s = s.strip_suffix("_lora").unwrap_or(&s);
        let s = if s.ends_with(".to_out") { format!("{s}.0") } else { s.to_owned() };
        let canonical = aliases.and_then(|m| m.get(&s)).cloned().unwrap_or(s);
        return sdxl_targets(&canonical, out_features);
    }
    let s = s.strip_prefix("transformer.").unwrap_or(s);

    // 1. Kohya underscore stems (`lora_unet_*` / `lora_transformer_*`).
    if let Some(rest) = s
        .strip_prefix("lora_unet_")
        .or_else(|| s.strip_prefix("lora_transformer_"))
    {
        // Fused kohya keys first (these expand to multiple canonical layers).
        if let Some(fused) = map_fused_kohya_stem(family, rest, out_features, in_features) {
            return fused;
        }
        if let Some(canon) = aliases.and_then(|m| m.get(rest)) {
            let swap = matches!(family, Some(LoraFamily::Flux | LoraFamily::Flux2))
                && canon == "norm_out.linear"
                && rest == "final_layer_adaLN_modulation_1";
            return vec![(canon.clone(), 0, out_features, swap)];
        }
        return vec![(rest.to_owned(), 0, out_features, false)];
    }

    // 2. Family-specific exact/ComfyUI/BFL keys.
    match family {
        Some(LoraFamily::Flux) => map_flux_stem(s, out_features, in_features),
        Some(LoraFamily::Flux2) => map_flux2_stem(s, out_features, in_features),
        Some(LoraFamily::ZImage | LoraFamily::Sdxl) => map_z_image_stem(s, out_features, in_features),
        None => {
            // Best-effort when caller did not specify a family.
            let z = map_z_image_stem(s, out_features, in_features);
            if z.len() > 1 || z[0].0 != s {
                return z;
            }
            map_flux_stem(s, out_features, in_features)
        }
    }
}

fn map_fused_kohya_stem(
    family: Option<LoraFamily>,
    rest: &str,
    out_features: usize,
    in_features: usize,
) -> Option<Vec<(String, usize, usize, bool)>> {
    let d = in_features;
    if !matches!(family, Some(LoraFamily::Flux | LoraFamily::Flux2)) {
        for p in ["layers_", "noise_refiner_", "context_refiner_"] {
            if let Some(tail) = rest.strip_prefix(p) {
                if let Some((idx, sub)) = tail.split_once('_') {
                    if sub == "attention_qkv" && out_features == 3 * d {
                        let dot = p.trim_end_matches('_');
                        return Some(vec![
                            (format!("{dot}.{idx}.attention.to_q"), 0, d, false),
                            (format!("{dot}.{idx}.attention.to_k"), d, d, false),
                            (format!("{dot}.{idx}.attention.to_v"), 2 * d, d, false),
                        ]);
                    }
                }
            }
        }
    }
    if !matches!(family, Some(LoraFamily::ZImage)) {
        if let Some(tail) = rest.strip_prefix("double_blocks_") {
            if let Some((idx, sub)) = tail.split_once('_') {
                let dp = format!("transformer_blocks.{idx}");
                if sub == "img_attn_qkv" && out_features == 3 * d {
                    return Some(vec![
                        (format!("{dp}.attn.to_q"), 0, d, false),
                        (format!("{dp}.attn.to_k"), d, d, false),
                        (format!("{dp}.attn.to_v"), 2 * d, d, false),
                    ]);
                }
                if sub == "txt_attn_qkv" && out_features == 3 * d {
                    return Some(vec![
                        (format!("{dp}.attn.add_q_proj"), 0, d, false),
                        (format!("{dp}.attn.add_k_proj"), d, d, false),
                        (format!("{dp}.attn.add_v_proj"), 2 * d, d, false),
                    ]);
                }
            }
        }
        if !matches!(family, Some(LoraFamily::Flux2)) {
            if let Some(tail) = rest.strip_prefix("single_blocks_") {
                if let Some((idx, sub)) = tail.split_once('_') {
                    if sub == "linear1" && out_features > 3 * d {
                        let dp = format!("single_transformer_blocks.{idx}");
                        return Some(vec![
                            (format!("{dp}.attn.to_q"), 0, d, false),
                            (format!("{dp}.attn.to_k"), d, d, false),
                            (format!("{dp}.attn.to_v"), 2 * d, d, false),
                            (format!("{dp}.proj_mlp"), 3 * d, out_features - 3 * d, false),
                        ]);
                    }
                }
            }
        }
    }
    None
}

fn map_flux2_stem(s: &str, out_features: usize, in_features: usize) -> Vec<(String, usize, usize, bool)> {
    match s {
        "img_in" => return vec![("x_embedder".to_owned(), 0, out_features, false)],
        "txt_in" => return vec![("context_embedder".to_owned(), 0, out_features, false)],
        "time_in.in_layer" => {
            return vec![("time_guidance_embed.timestep_embedder.linear_1".to_owned(), 0, out_features, false)]
        }
        "time_in.out_layer" => {
            return vec![("time_guidance_embed.timestep_embedder.linear_2".to_owned(), 0, out_features, false)]
        }
        "guidance_in.in_layer" => {
            return vec![("time_guidance_embed.guidance_embedder.linear_1".to_owned(), 0, out_features, false)]
        }
        "guidance_in.out_layer" => {
            return vec![("time_guidance_embed.guidance_embedder.linear_2".to_owned(), 0, out_features, false)]
        }
        "double_stream_modulation_img.lin" => {
            return vec![("double_stream_modulation_img.linear".to_owned(), 0, out_features, false)]
        }
        "double_stream_modulation_txt.lin" => {
            return vec![("double_stream_modulation_txt.linear".to_owned(), 0, out_features, false)]
        }
        "single_stream_modulation.lin" => {
            return vec![("single_stream_modulation.linear".to_owned(), 0, out_features, false)]
        }
        "final_layer.linear" => return vec![("proj_out".to_owned(), 0, out_features, false)],
        "final_layer.adaLN_modulation.1" => return vec![("norm_out.linear".to_owned(), 0, out_features, true)],
        _ => {}
    }
    if let Some(rest) = s.strip_prefix("double_blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let dp = format!("transformer_blocks.{idx}");
            let d = in_features;
            return match tail {
                "img_attn.qkv" if out_features == 3 * d => vec![
                    (format!("{dp}.attn.to_q"), 0, d, false),
                    (format!("{dp}.attn.to_k"), d, d, false),
                    (format!("{dp}.attn.to_v"), 2 * d, d, false),
                ],
                "txt_attn.qkv" if out_features == 3 * d => vec![
                    (format!("{dp}.attn.add_q_proj"), 0, d, false),
                    (format!("{dp}.attn.add_k_proj"), d, d, false),
                    (format!("{dp}.attn.add_v_proj"), 2 * d, d, false),
                ],
                "img_attn.proj" => vec![(format!("{dp}.attn.to_out.0"), 0, out_features, false)],
                "txt_attn.proj" => vec![(format!("{dp}.attn.to_add_out"), 0, out_features, false)],
                "img_mlp.0" => vec![(format!("{dp}.ff.linear_in"), 0, out_features, false)],
                "img_mlp.2" => vec![(format!("{dp}.ff.linear_out"), 0, out_features, false)],
                "txt_mlp.0" => vec![(format!("{dp}.ff_context.linear_in"), 0, out_features, false)],
                "txt_mlp.2" => vec![(format!("{dp}.ff_context.linear_out"), 0, out_features, false)],
                other => vec![(format!("{dp}.{other}"), 0, out_features, false)],
            };
        }
    }
    if let Some(rest) = s.strip_prefix("single_blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let dp = format!("single_transformer_blocks.{idx}");
            return match tail {
                "linear1" => vec![(format!("{dp}.attn.to_qkv_mlp_proj"), 0, out_features, false)],
                "linear2" => vec![(format!("{dp}.attn.to_out"), 0, out_features, false)],
                other => vec![(format!("{dp}.{other}"), 0, out_features, false)],
            };
        }
    }
    vec![(s.to_owned(), 0, out_features, false)]
}

fn map_z_image_stem(s: &str, out_features: usize, in_features: usize) -> Vec<(String, usize, usize, bool)> {
    if s == "x_embedder" {
        return vec![("all_x_embedder.2-1".to_owned(), 0, out_features, false)];
    }
    if let Some(tail) = s.strip_prefix("final_layer.") {
        return vec![(format!("all_final_layer.2-1.{tail}"), 0, out_features, false)];
    }
    if let Some(prefix) = s.strip_suffix(".attention.qkv") {
        if out_features == 3 * in_features {
            let d = in_features;
            return vec![
                (format!("{prefix}.attention.to_q"), 0, d, false),
                (format!("{prefix}.attention.to_k"), d, d, false),
                (format!("{prefix}.attention.to_v"), 2 * d, d, false),
            ];
        }
    }
    if let Some(prefix) = s.strip_suffix(".attention.out") {
        return vec![(format!("{prefix}.attention.to_out.0"), 0, out_features, false)];
    }
    vec![(s.to_owned(), 0, out_features, false)]
}

fn map_flux_stem(s: &str, out_features: usize, in_features: usize) -> Vec<(String, usize, usize, bool)> {
    if s == "img_in" {
        return vec![("x_embedder".to_owned(), 0, out_features, false)];
    }
    if s == "txt_in" {
        return vec![("context_embedder".to_owned(), 0, out_features, false)];
    }
    if s == "time_in.in_layer" {
        return vec![("time_text_embed.timestep_embedder.linear_1".to_owned(), 0, out_features, false)];
    }
    if s == "time_in.out_layer" {
        return vec![("time_text_embed.timestep_embedder.linear_2".to_owned(), 0, out_features, false)];
    }
    if s == "guidance_in.in_layer" {
        return vec![("time_text_embed.guidance_embedder.linear_1".to_owned(), 0, out_features, false)];
    }
    if s == "guidance_in.out_layer" {
        return vec![("time_text_embed.guidance_embedder.linear_2".to_owned(), 0, out_features, false)];
    }
    if s == "vector_in.in_layer" {
        return vec![("time_text_embed.text_embedder.linear_1".to_owned(), 0, out_features, false)];
    }
    if s == "vector_in.out_layer" {
        return vec![("time_text_embed.text_embedder.linear_2".to_owned(), 0, out_features, false)];
    }
    if s == "final_layer.linear" {
        return vec![("proj_out".to_owned(), 0, out_features, false)];
    }
    if s == "final_layer.adaLN_modulation.1" {
        return vec![("norm_out.linear".to_owned(), 0, out_features, true)];
    }
    if let Some(rest) = s.strip_prefix("double_blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let dp = format!("transformer_blocks.{idx}");
            let d = in_features;
            return match tail {
                "img_attn.qkv" if out_features == 3 * d => vec![
                    (format!("{dp}.attn.to_q"), 0, d, false),
                    (format!("{dp}.attn.to_k"), d, d, false),
                    (format!("{dp}.attn.to_v"), 2 * d, d, false),
                ],
                "txt_attn.qkv" if out_features == 3 * d => vec![
                    (format!("{dp}.attn.add_q_proj"), 0, d, false),
                    (format!("{dp}.attn.add_k_proj"), d, d, false),
                    (format!("{dp}.attn.add_v_proj"), 2 * d, d, false),
                ],
                "img_attn.proj" => vec![(format!("{dp}.attn.to_out.0"), 0, out_features, false)],
                "txt_attn.proj" => vec![(format!("{dp}.attn.to_add_out"), 0, out_features, false)],
                "img_mod.lin" => vec![(format!("{dp}.norm1.linear"), 0, out_features, false)],
                "txt_mod.lin" => vec![(format!("{dp}.norm1_context.linear"), 0, out_features, false)],
                "img_mlp.0" => vec![(format!("{dp}.ff.net.0.proj"), 0, out_features, false)],
                "img_mlp.2" => vec![(format!("{dp}.ff.net.2"), 0, out_features, false)],
                "txt_mlp.0" => vec![(format!("{dp}.ff_context.net.0.proj"), 0, out_features, false)],
                "txt_mlp.2" => vec![(format!("{dp}.ff_context.net.2"), 0, out_features, false)],
                other => vec![(format!("{dp}.{other}"), 0, out_features, false)],
            };
        }
    }
    if let Some(rest) = s.strip_prefix("single_blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let dp = format!("single_transformer_blocks.{idx}");
            let d = in_features;
            return match tail {
                "linear1" if out_features > 3 * d => vec![
                    (format!("{dp}.attn.to_q"), 0, d, false),
                    (format!("{dp}.attn.to_k"), d, d, false),
                    (format!("{dp}.attn.to_v"), 2 * d, d, false),
                    (format!("{dp}.proj_mlp"), 3 * d, out_features - 3 * d, false),
                ],
                "linear2" => vec![(format!("{dp}.proj_out"), 0, out_features, false)],
                "modulation.lin" => vec![(format!("{dp}.norm.linear"), 0, out_features, false)],
                other => vec![(format!("{dp}.{other}"), 0, out_features, false)],
            };
        }
    }
    vec![(s.to_owned(), 0, out_features, false)]
}

thread_local! {
    static ACTIVE_LORA: RefCell<Option<Arc<LoraSet>>> = const { RefCell::new(None) };
}

/// Executes `f` with `loras` active on the current thread (restoring the previous set even on panic/err).
pub fn with_active_loras<R>(loras: Option<Arc<LoraSet>>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<Arc<LoraSet>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            ACTIVE_LORA.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = ACTIVE_LORA.with(|cell| cell.replace(loras));
    let _guard = Guard(prev);
    f()
}

/// Runs `f` with a shared reference to the currently active `LoraSet`, if any.
pub fn with_current_loras<R>(f: impl FnOnce(Option<&LoraSet>) -> R) -> R {
    ACTIVE_LORA.with(|cell| {
        let borrow = cell.borrow();
        f(borrow.as_deref())
    })
}

/// Returns an `Arc` handle to the currently active `LoraSet`, if any (cheap refcount bump).
pub fn current_loras() -> Option<Arc<LoraSet>> {
    ACTIVE_LORA.with(|cell| cell.borrow().clone())
}
