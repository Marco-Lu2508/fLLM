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
use std::sync::Arc;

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

/// Collection of active LoRA adapters keyed by canonical diffusers target name
/// (e.g. `layers.0.attention.to_q`, `transformer_blocks.0.attn.to_q`, `single_transformer_blocks.0.proj_mlp`).
#[derive(Debug, Default, Clone)]
pub struct LoraSet {
    adapters: HashMap<String, Vec<LoraAdapter>>,
    pub files_loaded: Vec<String>,
}

impl LoraSet {
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn layer_count(&self) -> usize {
        self.adapters.len()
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

    /// Applies all matching LoRA adapters to a device output buffer via `BackendSession`
    /// (without mutating the base `DeviceWeight`).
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
        let active: Vec<&LoraAdapter> = list.iter().filter(|a| a.scale() != 0.0).collect();
        if active.is_empty() {
            return Ok(());
        }
        let in_f = active[0].in_features;
        let out_f = active[0].out_features;
        let x_host = s.download_f32(x, batch * in_f)?;
        let mut y_host = s.download_f32(out, batch * out_f)?;
        for ad in active {
            ad.apply_cpu(&x_host, batch, &mut y_host)?;
        }
        s.upload_f32(out, &y_host)
    }

    /// Merges one LoRA `.safetensors` file (diffusers, ComfyUI, or kohya format) with `strength`.
    /// Entries with `strength == 0.0` are validated as existing paths and skipped without overhead.
    pub fn load_file(&mut self, path: &Path, strength: f32, source_label: &str) -> Result<usize, String> {
        if !path.is_file() {
            return Err(format!("LoRA file does not exist: '{}'", path.display()));
        }
        if strength == 0.0 {
            return Ok(0);
        }
        let mut store = UnifiedTensorStore::open_file(path, "lora")?;
        let all_names: Vec<String> = store.tensor_shapes().into_iter().map(|(n, _)| n).collect();

        // Discover paired (stem, a_key, b_key, alpha_key) entries across all 3 conventions.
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
            let (b_shape, b_data) = store.take_f32(&b_key, None)?;
            if a_shape.len() != 2 || b_shape.len() != 2 {
                return Err(format!(
                    "lora '{}': '{raw_stem}' matrices must be 2D, got A={a_shape:?}, B={b_shape:?}",
                    path.display()
                ));
            }
            let (rank, in_f) = (a_shape[0], a_shape[1]);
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
                    av[0]
                }
                None => rank as f32,
            };

            let targets = map_lora_stem_to_diffusers(&raw_stem, out_f, in_f);
            if targets.len() == 1 {
                let target = targets[0].0.clone();
                self.adapters.entry(target).or_default().push(LoraAdapter {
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
                for (target, row_start, row_count) in targets {
                    let b_slice = b_data[row_start * rank..(row_start + row_count) * rank].to_vec();
                    self.adapters.entry(target).or_default().push(LoraAdapter {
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
        let mut set = Self::default();
        for spec in specs {
            if spec.path.trim().is_empty() {
                return Err("LoRA path must not be empty".into());
            }
            let (local, label) = crate::hub::resolve_hf_file(&spec.path, None, false)?;
            set.load_file(&local, spec.strength, &label)?;
        }
        if set.is_empty() {
            Ok(None)
        } else {
            Ok(Some(Arc::new(set)))
        }
    }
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

/// Maps a LoRA stem from `diffusers`, `ComfyUI`, or `kohya` naming into one or more
/// `(canonical_diffusers_key, row_start, row_count)` targets (splitting fused `qkv` / `linear1`).
pub fn map_lora_stem_to_diffusers(
    raw_stem: &str,
    out_features: usize,
    in_features: usize,
) -> Vec<(String, usize, usize)> {
    let s = strip_diffusion_prefix(raw_stem);
    let s = s.strip_prefix("diffusion_model.").unwrap_or(s);
    let s = s.strip_prefix("transformer.").unwrap_or(s);

    // Handle kohya underscore conventions (`lora_unet_...` / `lora_transformer_...`).
    if let Some(rest) = s
        .strip_prefix("lora_unet_")
        .or_else(|| s.strip_prefix("lora_transformer_"))
    {
        return map_kohya_stem(rest, out_features, in_features);
    }

    // Z-Image ComfyUI keys (`x_embedder`, `final_layer.*`, `*.attention.qkv`, `*.attention.out`)
    if s == "x_embedder" {
        return vec![("all_x_embedder.2-1".to_owned(), 0, out_features)];
    }
    if let Some(tail) = s.strip_prefix("final_layer.") {
        return vec![(format!("all_final_layer.2-1.{tail}"), 0, out_features)];
    }
    if let Some(prefix) = s.strip_suffix(".attention.qkv") {
        if out_features == 3 * in_features {
            let d = in_features;
            return vec![
                (format!("{prefix}.attention.to_q"), 0, d),
                (format!("{prefix}.attention.to_k"), d, d),
                (format!("{prefix}.attention.to_v"), 2 * d, d),
            ];
        }
    }
    if let Some(prefix) = s.strip_suffix(".attention.out") {
        return vec![(format!("{prefix}.attention.to_out.0"), 0, out_features)];
    }

    // FLUX BFL/ComfyUI keys (`double_blocks.*`, `single_blocks.*`, `img_in`, `txt_in`, etc.)
    if s == "img_in" {
        return vec![("x_embedder".to_owned(), 0, out_features)];
    }
    if s == "txt_in" {
        return vec![("context_embedder".to_owned(), 0, out_features)];
    }
    if s == "time_in.in_layer" {
        return vec![("time_text_embed.timestep_embedder.linear_1".to_owned(), 0, out_features)];
    }
    if s == "time_in.out_layer" {
        return vec![("time_text_embed.timestep_embedder.linear_2".to_owned(), 0, out_features)];
    }
    if s == "guidance_in.in_layer" {
        return vec![("time_text_embed.guidance_embedder.linear_1".to_owned(), 0, out_features)];
    }
    if s == "guidance_in.out_layer" {
        return vec![("time_text_embed.guidance_embedder.linear_2".to_owned(), 0, out_features)];
    }
    if s == "vector_in.in_layer" {
        return vec![("time_text_embed.text_embedder.linear_1".to_owned(), 0, out_features)];
    }
    if s == "vector_in.out_layer" {
        return vec![("time_text_embed.text_embedder.linear_2".to_owned(), 0, out_features)];
    }
    if let Some(rest) = s.strip_prefix("double_blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let dp = format!("transformer_blocks.{idx}");
            let d = in_features;
            return match tail {
                "img_attn.qkv" if out_features == 3 * d => vec![
                    (format!("{dp}.attn.to_q"), 0, d),
                    (format!("{dp}.attn.to_k"), d, d),
                    (format!("{dp}.attn.to_v"), 2 * d, d),
                ],
                "txt_attn.qkv" if out_features == 3 * d => vec![
                    (format!("{dp}.attn.add_q_proj"), 0, d),
                    (format!("{dp}.attn.add_k_proj"), d, d),
                    (format!("{dp}.attn.add_v_proj"), 2 * d, d),
                ],
                "img_attn.proj" => vec![(format!("{dp}.attn.to_out.0"), 0, out_features)],
                "txt_attn.proj" => vec![(format!("{dp}.attn.to_add_out"), 0, out_features)],
                "img_mod.lin" => vec![(format!("{dp}.norm1.linear"), 0, out_features)],
                "txt_mod.lin" => vec![(format!("{dp}.norm1_context.linear"), 0, out_features)],
                "img_mlp.0" => vec![(format!("{dp}.ff.net.0.proj"), 0, out_features)],
                "img_mlp.2" => vec![(format!("{dp}.ff.net.2"), 0, out_features)],
                "txt_mlp.0" => vec![(format!("{dp}.ff_context.net.0.proj"), 0, out_features)],
                "txt_mlp.2" => vec![(format!("{dp}.ff_context.net.2"), 0, out_features)],
                other => vec![(format!("{dp}.{other}"), 0, out_features)],
            };
        }
    }
    if let Some(rest) = s.strip_prefix("single_blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let dp = format!("single_transformer_blocks.{idx}");
            let d = in_features;
            return match tail {
                "linear1" if out_features > 3 * d => vec![
                    (format!("{dp}.attn.to_q"), 0, d),
                    (format!("{dp}.attn.to_k"), d, d),
                    (format!("{dp}.attn.to_v"), 2 * d, d),
                    (format!("{dp}.proj_mlp"), 3 * d, out_features - 3 * d),
                ],
                "linear2" => vec![(format!("{dp}.proj_out"), 0, out_features)],
                "modulation.lin" => vec![(format!("{dp}.norm.linear"), 0, out_features)],
                other => vec![(format!("{dp}.{other}"), 0, out_features)],
            };
        }
    }

    vec![(s.to_owned(), 0, out_features)]
}

fn map_kohya_stem(rest: &str, out_features: usize, in_features: usize) -> Vec<(String, usize, usize)> {
    // Common kohya underscore prefixes for FLUX and Z-Image.
    for (prefix, dot_prefix) in [
        ("layers_", "layers."),
        ("noise_refiner_", "noise_refiner."),
        ("context_refiner_", "context_refiner."),
        ("double_blocks_", "double_blocks."),
        ("single_blocks_", "single_blocks."),
        ("transformer_blocks_", "transformer_blocks."),
        ("single_transformer_blocks_", "single_transformer_blocks."),
    ] {
        if let Some(tail) = rest.strip_prefix(prefix) {
            if let Some((idx, sub)) = tail.split_once('_') {
                if idx.bytes().all(|b| b.is_ascii_digit()) {
                    let dotted_sub = sub
                        .replace("attention_to_out_0", "attention.to_out.0")
                        .replace("attention_to_q", "attention.to_q")
                        .replace("attention_to_k", "attention.to_k")
                        .replace("attention_to_v", "attention.to_v")
                        .replace("attention_qkv", "attention.qkv")
                        .replace("attention_out", "attention.out")
                        .replace("feed_forward_w", "feed_forward.w")
                        .replace("adaLN_modulation_0", "adaLN_modulation.0")
                        .replace("img_attn_qkv", "img_attn.qkv")
                        .replace("txt_attn_qkv", "txt_attn.qkv")
                        .replace("img_attn_proj", "img_attn.proj")
                        .replace("txt_attn_proj", "txt_attn.proj")
                        .replace("img_mod_lin", "img_mod.lin")
                        .replace("txt_mod_lin", "txt_mod.lin")
                        .replace("img_mlp_0", "img_mlp.0")
                        .replace("img_mlp_2", "img_mlp.2")
                        .replace("txt_mlp_0", "txt_mlp.0")
                        .replace("txt_mlp_2", "txt_mlp.2")
                        .replace("modulation_lin", "modulation.lin")
                        .replace("attn_to_out_0", "attn.to_out.0")
                        .replace("attn_to_add_out", "attn.to_add_out")
                        .replace("attn_add_q_proj", "attn.add_q_proj")
                        .replace("attn_add_k_proj", "attn.add_k_proj")
                        .replace("attn_add_v_proj", "attn.add_v_proj")
                        .replace("attn_to_q", "attn.to_q")
                        .replace("attn_to_k", "attn.to_k")
                        .replace("attn_to_v", "attn.to_v")
                        .replace("ff_context_net_0_proj", "ff_context.net.0.proj")
                        .replace("ff_context_net_2", "ff_context.net.2")
                        .replace("ff_net_0_proj", "ff.net.0.proj")
                        .replace("ff_net_2", "ff.net.2")
                        .replace("norm1_context_linear", "norm1_context.linear")
                        .replace("norm1_linear", "norm1.linear")
                        .replace("norm_linear", "norm.linear");
                    return map_lora_stem_to_diffusers(&format!("{dot_prefix}{idx}.{dotted_sub}"), out_features, in_features);
                }
            }
        }
    }
    vec![(rest.to_owned(), 0, out_features)]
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
