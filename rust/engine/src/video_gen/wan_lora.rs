//! Dynamic per-request LoRA overlay for the Wan video family (`Wan2.1`, `Wan2.2-TI2V`, `Wan2.2-A14B`).
//!
//! Reuses [`LoraSpec`], [`LoraReport`], and [`is_text_encoder_lora_stem`] from `image_gen::lora`
//! and [`map_comfy_or_gguf_key`] from [`super::wan_formats`].
//! Supports `diffusers`/`PEFT` (`lora_A`/`lora_B`) and `ComfyUI`/`kohya` (`lora_down`/`lora_up`)
//! safetensors layouts, validates every target against the loaded [`WanTransformer`]'s real
//! linear layers, and applies updates on the device via `BackendSession` without mutating base
//! weights or performing per-step host<->device transfers.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::backend::DeviceBuffer;
use fllm_checkpoint::safetensors;
use crate::image_gen::loader::tensor_to_f32;
use crate::image_gen::lora::{is_text_encoder_lora_stem, LoraReport, LoraSpec};
use crate::image_gen::ops::BackendSession;
use crate::video_gen::wan_formats::map_comfy_or_gguf_key;

/// One rank-`r` LoRA adapter `(scale * B @ A)` targeting a single canonical Wan linear layer.
#[derive(Debug, Clone)]
pub struct WanLoraAdapter {
    pub cache_key: String,
    pub target: String,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    /// `alpha / rank * strength`
    pub scale: f32,
    /// Row-major `[rank, in_features]`
    pub a: Vec<f32>,
    /// Row-major `[out_features, rank]`
    pub b: Vec<f32>,
}

impl WanLoraAdapter {
    pub fn device_bytes(&self) -> u64 {
        ((self.a.len() + self.b.len()) * 4) as u64
    }

    pub fn apply_cpu(&self, x: &[f32], batch: usize, out: &mut [f32]) -> Result<(), String> {
        if self.scale == 0.0 {
            return Ok(());
        }
        if x.len() < batch * self.in_features {
            return Err(format!("wan LoRA '{}': input buffer too small", self.target));
        }
        if out.len() < batch * self.out_features {
            return Err(format!("wan LoRA '{}': output buffer too small", self.target));
        }
        let mut h = vec![0.0f32; self.rank];
        for row in 0..batch {
            let xr = &x[row * self.in_features..(row + 1) * self.in_features];
            for (r, hr) in h.iter_mut().enumerate() {
                let ar = &self.a[r * self.in_features..(r + 1) * self.in_features];
                *hr = crate::image_gen::ops::dot_f32(xr, ar);
            }
            let out_r = &mut out[row * self.out_features..(row + 1) * self.out_features];
            for (o, dst) in out_r.iter_mut().enumerate() {
                let br = &self.b[o * self.rank..(o + 1) * self.rank];
                *dst += self.scale * crate::image_gen::ops::dot_f32(&h, br);
            }
        }
        Ok(())
    }
}

/// Collection of validated Wan LoRA adapters keyed by canonical diffusers linear layer name.
#[derive(Debug, Default, Clone)]
pub struct WanLoraSet {
    adapters: HashMap<String, Vec<WanLoraAdapter>>,
    pub raw_stems: Vec<String>,
    pub text_encoder_stems: Vec<String>,
    pub files_loaded: Vec<String>,
}

impl WanLoraSet {
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Total FP32 device bytes required to cache all active LoRA A and B matrices on the device.
    pub fn device_bytes(&self) -> u64 {
        self.adapters
            .values()
            .flatten()
            .filter(|a| a.scale != 0.0)
            .map(WanLoraAdapter::device_bytes)
            .sum()
    }

    pub fn has_target(&self, name: &str) -> bool {
        self.adapters.contains_key(name)
    }

    /// Loads and validates one or more LoRA specs against `real_layers` `(canonical_name, in_f, out_f)`.
    pub fn load_and_validate(
        specs: &[LoraSpec],
        real_layers: &[(String, usize, usize)],
    ) -> Result<(Option<Self>, LoraReport), String> {
        if specs.is_empty() {
            return Ok((None, LoraReport::default()));
        }
        let mut set = Self::default();
        for (idx, spec) in specs.iter().enumerate() {
            if !spec.strength.is_finite() {
                return Err(format!(
                    "Wan LoRA '{}': strength must be finite, got {}",
                    spec.path, spec.strength
                ));
            }
            let path = Path::new(&spec.path);
            if !path.is_file() {
                return Err(format!("Wan LoRA file does not exist: '{}'", spec.path));
            }
            let label = format!("w{idx}_{}", path.file_name().and_then(|s| s.to_str()).unwrap_or("lora"));
            set.load_file(path, spec.strength, &label, real_layers)?;
        }
        let report = set.validate_against_layers(real_layers)?;
        if set.is_empty() {
            Ok((None, report))
        } else {
            Ok((Some(set), report))
        }
    }

    /// Maps a raw LoRA tensor stem (diffusers, ComfyUI, or kohya) to a canonical Wan linear layer name.
    pub fn map_stem(raw_stem: &str, kohya_aliases: &HashMap<String, String>) -> String {
        let s = raw_stem
            .strip_prefix("model.diffusion_model.")
            .or_else(|| raw_stem.strip_prefix("diffusion_model."))
            .or_else(|| raw_stem.strip_prefix("transformer."))
            .unwrap_or(raw_stem);
        if let Some(rest) = s
            .strip_prefix("lora_unet_")
            .or_else(|| s.strip_prefix("lora_transformer_"))
        {
            if let Some(canon) = kohya_aliases.get(rest) {
                return canon.clone();
            }
            return rest.to_owned();
        }
        let probe = format!("{s}.weight");
        if let Some(mapped) = map_comfy_or_gguf_key(&probe) {
            return mapped.strip_suffix(".weight").unwrap_or(&mapped).to_owned();
        }
        s.to_owned()
    }

    fn build_kohya_aliases(real_layers: &[(String, usize, usize)]) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for (canon, _, _) in real_layers {
            map.insert(canon.replace('.', "_"), canon.clone());
            // Also alias ComfyUI underscore forms (e.g. blocks_0_self_attn_q).
            if let Some(rest) = canon.strip_prefix("blocks.") {
                let comfy = rest
                    .replace(".attn1.to_q", ".self_attn.q")
                    .replace(".attn1.to_k", ".self_attn.k")
                    .replace(".attn1.to_v", ".self_attn.v")
                    .replace(".attn1.to_out.0", ".self_attn.o")
                    .replace(".attn2.to_q", ".cross_attn.q")
                    .replace(".attn2.to_k", ".cross_attn.k")
                    .replace(".attn2.to_v", ".cross_attn.v")
                    .replace(".attn2.to_out.0", ".cross_attn.o")
                    .replace(".ffn.net.0.proj", ".ffn.0")
                    .replace(".ffn.net.2", ".ffn.2");
                map.insert(format!("blocks_{}", comfy.replace('.', "_")), canon.clone());
            }
        }
        map
    }

    fn load_file(
        &mut self,
        path: &Path,
        strength: f32,
        label: &str,
        real_layers: &[(String, usize, usize)],
    ) -> Result<(), String> {
        if strength == 0.0 {
            self.files_loaded.push(path.display().to_string());
            return Ok(());
        }
        let tensors = safetensors::read_file(path)
            .map_err(|e| format!("failed to read Wan LoRA '{}': {e}", path.display()))?;
        let aliases = Self::build_kohya_aliases(real_layers);

        #[derive(Default)]
        struct Pair<'a> {
            a: Option<&'a safetensors::Tensor>,
            b: Option<&'a safetensors::Tensor>,
            alpha: Option<f32>,
        }
        let mut pairs: BTreeMap<String, Pair<'_>> = BTreeMap::new();
        for t in &tensors {
            let name = t.name.as_str();
            if let Some(stem) = name
                .strip_suffix(".lora_A.weight")
                .or_else(|| name.strip_suffix(".lora_A.default.weight"))
                .or_else(|| name.strip_suffix(".lora_down.weight"))
            {
                pairs.entry(stem.to_owned()).or_default().a = Some(t);
            } else if let Some(stem) = name
                .strip_suffix(".lora_B.weight")
                .or_else(|| name.strip_suffix(".lora_B.default.weight"))
                .or_else(|| name.strip_suffix(".lora_up.weight"))
            {
                pairs.entry(stem.to_owned()).or_default().b = Some(t);
            } else if let Some(stem) = name
                .strip_suffix(".alpha")
                .or_else(|| name.strip_suffix(".lora_alpha"))
            {
                let vals = tensor_to_f32(t)?;
                if let Some(&v) = vals.first() {
                    pairs.entry(stem.to_owned()).or_default().alpha = Some(v);
                }
            }
        }

        if pairs.is_empty() {
            return Err(format!(
                "Wan LoRA '{}' contains no recognized lora_A/B or lora_down/up weight pairs",
                path.display()
            ));
        }

        for (stem, pair) in pairs {
            self.raw_stems.push(stem.clone());
            if is_text_encoder_lora_stem(&stem) {
                self.text_encoder_stems.push(stem);
                continue;
            }
            let (Some(ta), Some(tb)) = (pair.a, pair.b) else {
                continue;
            };
            if ta.shape.len() != 2 || tb.shape.len() != 2 {
                return Err(format!(
                    "Wan LoRA '{}' target '{stem}': expected 2D A/B matrices, got {:?} and {:?}",
                    path.display(),
                    ta.shape,
                    tb.shape
                ));
            }
            let rank = ta.shape[0] as usize;
            let in_features = ta.shape[1] as usize;
            let out_features = tb.shape[0] as usize;
            if tb.shape[1] as usize != rank || rank == 0 {
                return Err(format!(
                    "Wan LoRA '{}' target '{stem}': incompatible ranks A={:?} B={:?}",
                    path.display(),
                    ta.shape,
                    tb.shape
                ));
            }
            let alpha = pair.alpha.unwrap_or(rank as f32);
            let scale = strength * (alpha / rank as f32);
            let a = tensor_to_f32(ta)?;
            let b = tensor_to_f32(tb)?;
            let target = Self::map_stem(&stem, &aliases);
            let cache_key = format!("{label}.{}", target.replace('.', "_"));
            self.adapters
                .entry(target.clone())
                .or_default()
                .push(WanLoraAdapter {
                    cache_key,
                    target,
                    rank,
                    in_features,
                    out_features,
                    scale,
                    a,
                    b,
                });
        }
        self.files_loaded.push(path.display().to_string());
        Ok(())
    }

    fn validate_against_layers(&mut self, real_layers: &[(String, usize, usize)]) -> Result<LoraReport, String> {
        let layer_map: HashMap<&str, (usize, usize)> = real_layers
            .iter()
            .map(|(n, i, o)| (n.as_str(), (*i, *o)))
            .collect();
        let mut applied = 0usize;
        let mut skipped: Vec<String> = self
            .text_encoder_stems
            .iter()
            .map(|s| format!("{s} (text encoder)"))
            .collect();
        let mut unmatched: Vec<String> = Vec::new();
        let mut keep: HashMap<String, Vec<WanLoraAdapter>> = HashMap::new();

        for (target, list) in self.adapters.drain() {
            if let Some(&(exp_in, exp_out)) = layer_map.get(target.as_str()) {
                for ad in &list {
                    if ad.in_features != exp_in || ad.out_features != exp_out {
                        return Err(format!(
                            "Wan LoRA target '{target}' shape mismatch: LoRA has (in={}, out={}), model expects (in={exp_in}, out={exp_out})",
                            ad.in_features, ad.out_features
                        ));
                    }
                }
                applied += list.len();
                keep.insert(target, list);
            } else {
                unmatched.push(target);
            }
        }
        unmatched.sort();
        if applied == 0 && !self.raw_stems.is_empty() {
            let preview: Vec<&str> = self.raw_stems.iter().take(6).map(String::as_str).collect();
            return Err(format!(
                "LoRA matched 0 layers of expected family 'wan'; found keys: [{}]",
                preview.join(", ")
            ));
        }
        skipped.extend(unmatched);
        skipped.sort();
        self.adapters = keep;
        Ok(LoraReport { applied, skipped })
    }

    /// Applies all adapters targeting `layer_name` on the CPU (used for timestep/text embedders).
    pub fn apply_cpu(&self, layer_name: &str, x: &[f32], batch: usize, out: &mut [f32]) -> Result<(), String> {
        let Some(list) = self.adapters.get(layer_name) else {
            return Ok(());
        };
        for ad in list {
            ad.apply_cpu(x, batch, out)?;
        }
        Ok(())
    }

    /// Applies all adapters targeting `layer_name` directly on the device without mutating base weights
    /// and with zero host<->device transfers per denoising step after first upload.
    pub fn apply_dev(
        &self,
        layer_name: &str,
        x: &DeviceBuffer,
        batch: usize,
        out: &mut DeviceBuffer,
        s: &mut BackendSession<'_>,
    ) -> Result<(), String> {
        let Some(list) = self.adapters.get(layer_name) else {
            return Ok(());
        };
        for ad in list {
            if ad.scale == 0.0 {
                continue;
            }
            let a_key = format!("wan_lora.{}.a", ad.cache_key);
            let b_key = format!("wan_lora.{}.b", ad.cache_key);
            let mut h_buf = None;
            let mut d_buf = None;
            let res = (|| -> Result<(), String> {
                h_buf = Some(s.scratch_buf("wan_lora_h", batch * ad.rank)?);
                d_buf = Some(s.scratch_buf("wan_lora_d", batch * ad.out_features)?);
                let h = h_buf.as_mut().unwrap();
                let d = d_buf.as_mut().unwrap();
                s.ensure_f32_weight_and_linear_dev(&a_key, &ad.a, ad.rank, ad.in_features, x, batch, h)?;
                s.ensure_f32_weight_and_linear_dev(&b_key, &ad.b, ad.out_features, ad.rank, h, batch, d)?;
                s.residual_add_dev(out, d, batch * ad.out_features, ad.scale)
            })();
            if let Some(b) = h_buf {
                s.return_scratch("wan_lora_h", b);
            }
            if let Some(b) = d_buf {
                s.return_scratch("wan_lora_d", b);
            }
            res?;
        }
        Ok(())
    }
}

use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static ACTIVE_WAN_LORAS: RefCell<Option<Arc<WanLoraSet>>> = const { RefCell::new(None) };
}

/// Runs `f` with `loras` active on the current thread (restored on exit, including panic/early return).
pub fn with_active_wan_loras<R>(loras: Option<Arc<WanLoraSet>>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<Arc<WanLoraSet>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            ACTIVE_WAN_LORAS.with(|slot| {
                *slot.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = ACTIVE_WAN_LORAS.with(|slot| slot.borrow_mut().replace(loras.unwrap_or_default()).or(None));
    let _guard = Guard(prev);
    f()
}

pub(crate) fn apply_active_wan_lora_dev(
    layer_name: &str,
    x: &DeviceBuffer,
    batch: usize,
    out: &mut DeviceBuffer,
    s: &mut BackendSession<'_>,
) -> Result<(), String> {
    let active = ACTIVE_WAN_LORAS.with(|slot| slot.borrow().clone());
    if let Some(ls) = active {
        if ls.has_target(layer_name) {
            ls.apply_dev(layer_name, x, batch, out, s)?;
        }
    }
    Ok(())
}

pub(crate) fn apply_active_wan_lora_cpu(
    layer_name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let active = ACTIVE_WAN_LORAS.with(|slot| slot.borrow().clone());
    if let Some(ls) = active {
        if ls.has_target(layer_name) {
            ls.apply_cpu(layer_name, x, batch, out)?;
        }
    }
    Ok(())
}
