//! Model management of the Studio: load options, unload (also after idle time), the native file picker, the download queue,
//! the models folder, the log view and model cards.
use super::*;
use axum::extract::Query;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::Duration;

// ------------------------------------------------------------------------------------------------------------------------------
// Load options
// ------------------------------------------------------------------------------------------------------------------------------

/// How a model is loaded. `None` means "automatic": the flag is not passed and the server decides.
#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::server) struct LoadOptions {
    pub context: Option<usize>,
    /// `all` or a number
    pub gpu_layers: Option<String>,
    pub threads: Option<usize>,
    pub kv_cache_type: Option<String>,
    pub max_seqs: Option<usize>,
    /// A `--device` value (`auto`, `cpu`, `vulkan:1`, `npu`); `None` keeps the start option of the server.
    pub device: Option<String>,
    /// `all`: the NPU computes every matrix product it can, also the single rows of the answer (default: only the long prompt blocks).
    pub npu_mode: Option<String>,
    /// Speculative decoding: `off`, `lookup`, `suffix`, `draft`, `dspine`, `dflash`, `mtp`, `medusa`, `eagle`, or `eagle3`.
    pub speculative: Option<String>,
    /// The draft model (a GGUF path) for `draft`, `dspine`, or `dflash`.
    pub draft_model: Option<String>,
    /// Tokens proposed per step for `lookup`, `suffix`, `draft`, `dspine`, or `dflash`.
    pub speculative_tokens: Option<usize>,
    /// Lookback window for `lookup` / `ngram`.
    pub speculative_window: Option<usize>,
    /// GPU VRAM utilization fraction (`0.20`..`0.98`).
    pub gpu_memory_utilization: Option<String>,
    /// Tensor-parallel group size (`1`..`16`).
    pub tensor_parallel: Option<usize>,
    /// MoE expert host RAM cache size (`auto`, `off`, or MiB number).
    pub expert_cache_mb: Option<String>,
    /// Second card as expert helper (`auto`, `off`, `on`, device spec, or slot count).
    pub expert_helper: Option<String>,
    /// Safetensors direct loading (`auto`, `direct`, or `cache` -> `--direct` / `--no-direct-load`).
    pub direct_load: Option<String>,
    /// LoRA adapter path (`--lora PATH`).
    pub lora: Option<String>,
    /// Decode steps per scheduler round (`--multi-step`).
    pub multi_step: Option<usize>,
}

use crate::model_inspect::STATEFUL_ARCHITECTURES;

const CONTEXT_FLAGS: &[&str] = &["--ctx", "--ctx-size", "--max-model-len"];
const GPU_LAYER_FLAGS: &[&str] = &["--gpu-layers", "-ngl", "--n-gpu-layers"];
const THREAD_FLAGS: &[&str] = &["--threads"];
const KV_FLAGS: &[&str] = &["--kv-cache-type", "--kv-cache-dtype", "--cache-type-k", "-ctk", "--cache-type-v", "-ctv"];
const SEQ_FLAGS: &[&str] = &["--max-seqs"];
const DEVICE_FLAGS: &[&str] = &["--device"];
const NPU_MODE_FLAGS: &[&str] = &["--npu-mode"];
const GPU_MEM_FLAGS: &[&str] = &["--gpu-memory-utilization"];
const TP_FLAGS: &[&str] = &["--tensor-parallel", "--tensor-parallel-size", "-tp"];
const EXPERT_CACHE_FLAGS: &[&str] = &["--expert-cache-mb"];
const EXPERT_HELPER_FLAGS: &[&str] = &["--moe-expert-helper"];
const LORA_FLAGS: &[&str] = &["--lora"];
const MULTI_STEP_FLAGS: &[&str] = &["--multi-step", "--num-scheduler-steps"];
const SPECULATIVE_FLAGS: &[&str] = &[
    "--speculative", "-sp", "--speculative-lookup", "--speculative-window", "--speculative-model", "--draft-model", "--model-draft",
    "--num-speculative-tokens", "--draft-tokens",
];

static NULL: Value = Value::Null;

fn is_auto(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.trim().is_empty() || text.trim().eq_ignore_ascii_case("auto"),
        _ => false,
    }
}

fn whole_number(value: &Value, what: &str, min: u64, max: u64) -> Result<usize, String> {
    let number = match value {
        Value::Number(n) => n.as_u64(),
        Value::String(text) => text.trim().parse::<u64>().ok(),
        _ => None,
    };
    match number {
        Some(n) if (min..=max).contains(&n) => Ok(n as usize),
        _ => Err(format!("{what} must be a whole number from {min} to {max}, or auto.")),
    }
}

impl LoadOptions {
    /// Reads the options of a request; unknown or impossible values are turned down with a plain message.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let get = |key: &str| value.get(key).unwrap_or(&NULL);
        let mut options = LoadOptions::default();
        if !is_auto(get("context")) {
            options.context = Some(whole_number(get("context"), "The context length", 128, 4_194_304)?);
        }
        if !is_auto(get("gpu_layers")) {
            let layers = get("gpu_layers");
            options.gpu_layers = Some(match layers.as_str() {
                Some(text) if text.trim().eq_ignore_ascii_case("all") => "all".to_owned(),
                _ => whole_number(layers, "The number of GPU layers", 0, 1024)?.to_string(),
            });
        }
        if !is_auto(get("threads")) {
            options.threads = Some(whole_number(get("threads"), "The number of threads", 1, 1024)?);
        }
        if !is_auto(get("kv_cache_type")) {
            let name = get("kv_cache_type").as_str().unwrap_or_default().trim().to_ascii_lowercase();
            if crate::kv_format::KvFormat::parse(&name).is_none() {
                return Err(format!("The memory type \"{name}\" is not known. Choose one of: auto, {}.", crate::kv_format::KvFormat::NAMES));
            }
            options.kv_cache_type = Some(name);
        }
        if !is_auto(get("max_seqs")) {
            options.max_seqs = Some(whole_number(get("max_seqs"), "The number of parallel requests", 1, 256)?);
        }
        // unlike the other fields `auto` is kept here: it removes a `--device` the server was started with
        if let Some(name) = get("device").as_str().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()) {
            let plain = name.starts_with(|c: char| c.is_ascii_alphabetic()) && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '-' | '_'));
            match crate::devices::parse_spec(&name) {
                Ok(_) if plain => options.device = Some(name),
                _ => return Err(format!("The device \"{name}\" is not known. Use auto, cpu, or a device from the Hardware page.")),
            }
        }
        match get("npu_mode").as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") | Some("prompt") => {}
            Some("all") => options.npu_mode = Some("all".to_owned()),
            Some(other) => return Err(format!("The NPU mode \"{other}\" is not known. Use prompt or all.")),
        }
        if !is_auto(get("gpu_memory_utilization")) {
            let util = get("gpu_memory_utilization")
                .as_f64()
                .or_else(|| get("gpu_memory_utilization").as_str().and_then(|s| s.trim().parse::<f64>().ok()));
            match util {
                Some(v) if (0.20..=0.98).contains(&v) => options.gpu_memory_utilization = Some(format!("{v:.2}")),
                _ => return Err("GPU memory utilization must be between 0.20 and 0.98, or auto.".into()),
            }
        }
        if !is_auto(get("tensor_parallel")) {
            options.tensor_parallel = Some(whole_number(get("tensor_parallel"), "Tensor parallel GPUs", 1, 16)?);
        }
        if !is_auto(get("expert_helper")) {
            let val = get("expert_helper");
            let raw = val.as_str().unwrap_or_default().trim().to_owned();
            // The same parser (and refusals) as the serve flag.
            crate::parallel::helper::parse_switch(&raw).map_err(|e| format!("Expert helper: {e}"))?;
            if !raw.is_empty() {
                options.expert_helper = Some(raw);
            }
        }
        if !is_auto(get("expert_cache_mb")) {
            let val = get("expert_cache_mb");
            options.expert_cache_mb = Some(match val.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("off") => "off".to_owned(),
                _ => whole_number(val, "MoE expert RAM cache (MiB)", 128, 1_048_576)?.to_string(),
            });
        }
        if !is_auto(get("direct_load")) {
            match get("direct_load").as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("direct") => options.direct_load = Some("direct".to_owned()),
                Some("cache") => options.direct_load = Some("cache".to_owned()),
                Some(other) => return Err(format!("The safetensors loading mode \"{other}\" is not known. Use auto, direct, or cache.")),
                None => {}
            }
        }
        if !is_auto(get("lora")) {
            let path = get("lora").as_str().unwrap_or_default().trim();
            if !path.is_empty() {
                if path.chars().any(char::is_control) {
                    return Err("LoRA adapter path contains invalid control characters.".into());
                }
                options.lora = Some(path.to_owned());
            }
        }
        if !is_auto(get("multi_step")) {
            options.multi_step = Some(whole_number(get("multi_step"), "Multi-step decode rounds", 1, 16)?);
        }
        options.read_speculative(value)?;
        Ok(options)
    }

    fn read_speculative(&mut self, value: &Value) -> Result<(), String> {
        let get = |key: &str| value.get(key).unwrap_or(&NULL);
        let mode = get("speculative").as_str().map(|s| s.trim().to_ascii_lowercase());
        let mode = match mode.as_deref() {
            None | Some("") | Some("auto") => return Ok(()),
            Some("off") => "off",
            Some("lookup") | Some("ngram") => "lookup",
            Some("suffix") => "suffix",
            Some("draft") => "draft",
            Some("dspine") => "dspine",
            Some("dflash") => "dflash",
            Some("mtp") => "mtp",
            Some("medusa") => "medusa",
            Some("eagle") => "eagle",
            Some("eagle3") => "eagle3",
            Some(other) => return Err(format!("The speculative decoding mode \"{other}\" is not known. Use off, lookup, suffix, draft, dspine, dflash, mtp, medusa, eagle or eagle3.")),
        };
        self.speculative = Some(mode.to_owned());
        if matches!(mode, "draft" | "dspine" | "dflash") {
            let model = get("draft_model").as_str().map(str::trim).unwrap_or_default();
            if model.is_empty() {
                return Err(format!("Choose the small model that drafts for {mode} speculative decoding, or pick another mode."));
            }
            self.draft_model = Some(model.to_owned());
        } else if matches!(mode, "eagle" | "eagle3" | "medusa") {
            if let Some(model) = get("draft_model").as_str().map(str::trim).filter(|s| !s.is_empty()) {
                self.draft_model = Some(model.to_owned());
            }
        }
        if matches!(mode, "lookup" | "suffix" | "draft" | "dspine" | "dflash" | "medusa" | "eagle" | "eagle3")
            && !is_auto(get("speculative_tokens"))
        {
            self.speculative_tokens = Some(whole_number(get("speculative_tokens"), "The number of tokens proposed per step", 1, 32)?);
        }
        if mode == "lookup" && !is_auto(get("speculative_window")) {
            self.speculative_window = Some(whole_number(get("speculative_window"), "The lookup window size", 4, 512)?);
        }
        Ok(())
    }

    /// Whether the options ask for an NPU.
    pub fn wants_npu(&self) -> bool {
        self.device.as_deref().is_some_and(|d| d == "npu" || d.starts_with("npu:") || d == "openvino")
    }

    /// `null` stands for automatic.
    pub fn to_json(&self) -> Value {
        json!({
            "context": self.context,
            "gpu_layers": self.gpu_layers,
            "threads": self.threads,
            "kv_cache_type": self.kv_cache_type,
            "max_seqs": self.max_seqs,
            "device": self.device,
            "npu_mode": self.npu_mode,
            "speculative": self.speculative,
            "draft_model": self.draft_model,
            "speculative_tokens": self.speculative_tokens,
            "speculative_window": self.speculative_window,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "tensor_parallel": self.tensor_parallel,
            "expert_cache_mb": self.expert_cache_mb,
            "expert_helper": self.expert_helper,
            "direct_load": self.direct_load,
            "lora": self.lora,
            "multi_step": self.multi_step,
        })
    }

    pub fn is_automatic(&self) -> bool {
        *self == LoadOptions::default()
    }

    /// Refuses combinations that cannot work on `device` (the `--device` value the server runs with).
    pub fn check_with_device(&self, device: &str) -> Result<(), String> {
        // a device chosen in the options replaces the one the server started with; `vulkan:1` names the second device of the Vulkan backend
        let device = self.device.as_deref().unwrap_or(device);
        let device = device.split(':').next().unwrap_or_default().to_ascii_lowercase();
        if let Some(format) = self.kv_cache_type.as_deref().and_then(crate::kv_format::KvFormat::parse) {
            if matches!(device.as_str(), "vulkan" | "dx12" | "metal" | "opengl" | "gl") && !format.is_legacy() {
                return Err(format!(
                    "The {device} graphics backend can only keep the conversation memory as f16 or q8_0. Choose one of those, or run on the processor."
                ));
            }
        }
        if self.speculative.as_deref() == Some("mtp") && !matches!(device.as_str(), "auto" | "cpu" | "cuda") {
            return Err(format!("Multi-token prediction runs on the processor or on a CUDA graphics card, not on the {device} backend. Pick another mode or another device."));
        }
        if self.gpu_layers.as_deref().is_some_and(|n| n != "0") && device == "cpu" {
            return Err("GPU layers have no effect while the model runs on the processor. Set GPU layers to automatic.".into());
        }
        Ok(())
    }

    /// The server arguments with these options in place of the ones given before.
    pub fn apply(&self, args: &[String]) -> Vec<String> {
        let mut all: Vec<&str> = [CONTEXT_FLAGS, GPU_LAYER_FLAGS, THREAD_FLAGS, KV_FLAGS, SEQ_FLAGS, NPU_MODE_FLAGS].concat();
        if self.speculative.is_some() {
            all.extend(SPECULATIVE_FLAGS);
        }
        if self.gpu_memory_utilization.is_some() {
            all.extend(GPU_MEM_FLAGS);
        }
        if self.tensor_parallel.is_some() {
            all.extend(TP_FLAGS);
        }
        if self.expert_cache_mb.is_some() {
            all.extend(EXPERT_CACHE_FLAGS);
        }
        if self.expert_helper.is_some() {
            all.extend(EXPERT_HELPER_FLAGS);
        }
        if self.lora.is_some() {
            all.extend(LORA_FLAGS);
        }
        if self.multi_step.is_some() {
            all.extend(MULTI_STEP_FLAGS);
        }
        // the device is only replaced when the options name one
        let all: Vec<&str> = if self.device.is_some() { [all, DEVICE_FLAGS.to_vec()].concat() } else { all };
        let mut out = remove_flags(args, &all);
        if self.direct_load.is_some() {
            out.retain(|a| a != "--direct" && a != "--no-direct-load");
        }
        if let Some(n) = self.context {
            out.extend(["--ctx".to_owned(), n.to_string()]);
        }
        if let Some(layers) = &self.gpu_layers {
            // "all" is a number larger than any model has layers
            out.extend(["--gpu-layers".to_owned(), if layers == "all" { "9999".to_owned() } else { layers.clone() }]);
        }
        if let Some(n) = self.threads {
            out.extend(["--threads".to_owned(), n.to_string()]);
        }
        if let Some(kind) = &self.kv_cache_type {
            out.extend(["--kv-cache-type".to_owned(), kind.clone()]);
        }
        if let Some(n) = self.max_seqs {
            out.extend(["--max-seqs".to_owned(), n.to_string()]);
        }
        if let Some(device) = self.device.as_ref().filter(|d| d.as_str() != "auto") {
            out.extend(["--device".to_owned(), device.clone()]);
        }
        // only meaningful on an NPU; the server ignores it otherwise
        if let (Some(mode), true) = (&self.npu_mode, self.wants_npu()) {
            out.extend(["--npu-mode".to_owned(), mode.clone()]);
        }
        if let Some(util) = &self.gpu_memory_utilization {
            out.extend(["--gpu-memory-utilization".to_owned(), util.clone()]);
        }
        if let Some(tp) = self.tensor_parallel {
            out.extend(["--tensor-parallel".to_owned(), tp.to_string()]);
        }
        if let Some(exp) = &self.expert_cache_mb {
            out.extend(["--expert-cache-mb".to_owned(), exp.clone()]);
        }
        if let Some(helper) = &self.expert_helper {
            out.extend(["--moe-expert-helper".to_owned(), helper.clone()]);
        }
        match self.direct_load.as_deref() {
            Some("direct") => out.push("--direct".to_owned()),
            Some("cache") => out.push("--no-direct-load".to_owned()),
            _ => {}
        }
        if let Some(lora) = &self.lora {
            out.extend(["--lora".to_owned(), lora.clone()]);
        }
        if let Some(ms) = self.multi_step {
            out.extend(["--multi-step".to_owned(), ms.to_string()]);
        }
        out.extend(self.speculative_args());
        out
    }

    /// The server flags of the speculative decoding choice.
    fn speculative_args(&self) -> Vec<String> {
        let tokens = |default: usize| self.speculative_tokens.unwrap_or(default).to_string();
        match self.speculative.as_deref() {
            Some("off") => vec!["--speculative".into(), "off".into()],
            Some("lookup") => {
                let mut v = vec!["--speculative".into(), "ngram".into(), "--num-speculative-tokens".into(), tokens(5)];
                if let Some(w) = self.speculative_window {
                    v.extend(["--speculative-window".into(), w.to_string()]);
                }
                v
            }
            Some("suffix") => vec!["--speculative".into(), "suffix".into(), "--num-speculative-tokens".into(), tokens(6)],
            Some(mode @ ("draft" | "dspine" | "dflash")) => {
                let model = self.draft_model.clone().unwrap_or_default();
                vec!["--speculative".into(), mode.to_owned(), "--speculative-model".into(), model, "--num-speculative-tokens".into(), tokens(5)]
            }
            Some("mtp") => vec!["--speculative".into(), "mtp".into()],
            Some(mode @ ("medusa" | "eagle" | "eagle3")) => {
                let mut v = vec!["--speculative".into(), mode.to_owned()];
                if let Some(n) = self.speculative_tokens {
                    v.extend(["--num-speculative-tokens".into(), n.to_string()]);
                }
                if let Some(m) = self.draft_model.as_ref().filter(|s| !s.is_empty()) {
                    v.extend(["--speculative-model".into(), m.clone()]);
                }
                v
            }
            _ => Vec::new(),
        }
    }

    /// Refuses a speculative decoding choice that cannot work with the model file `target` (checked before the server restarts).
    pub fn check_with_model(&self, target: &Path) -> Result<(), String> {
        let Some(mode) = self.speculative.as_deref().filter(|m| *m != "off") else { return Ok(()) };
        // a folder or .safetensors file is judged by its config; a GGUF file by its header and tensors
        if !target.is_file() || !target.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            let found = crate::model_inspect::inspect(&target.display().to_string());
            if let Some(reason) = found.speculation_blocked.as_ref().filter(|_| mode == "mtp") {
                return Err(format!("{reason} Choose prompt lookup, a draft model or off."));
            }
            return match mode {
                "mtp" if found.mtp != Some(true) => {
                    Err("This model has no multi-token prediction heads. Choose prompt lookup or a draft model instead.".into())
                }
                "draft" => {
                    let draft = self.draft_model.as_deref().unwrap_or_default();
                    let small = fllm_gguf_probe::MappedGguf::open(Path::new(draft)).map_err(|e| format!("The draft model cannot be read: {e}"))?;
                    if small.index().file_len >= found.size_bytes {
                        return Err("The draft model must be smaller than the model it drafts for, or speculation only slows it down.".into());
                    }
                    Ok(())
                }
                _ => Ok(()),
            };
        }
        let probe = fllm_gguf_probe::MappedGguf::open(target).map_err(|e| e.to_string())?;
        let index = probe.index();
        let arch = index.metadata.get("general.architecture").and_then(Value::as_str).unwrap_or_default();
        if mode == "mtp" && STATEFUL_ARCHITECTURES.contains(&arch) {
            return Err(format!("Multi-token prediction does not work with this model: its architecture ({arch}) has recurrent layers, and the prediction heads are only supported for the DeepSeek and GLM families. Choose prompt lookup, a draft model or off."));
        }
        match mode {
            "mtp" if !index.tensors.iter().any(|t| t.name.contains(".nextn.")) => {
                Err("This model file has no multi-token prediction heads. Choose prompt lookup or a draft model instead.".into())
            }
            "draft" => {
                let draft = self.draft_model.as_deref().unwrap_or_default();
                let path = PathBuf::from(draft);
                if !path.is_file() {
                    return Err(format!("The draft model \"{draft}\" was not found. Pick one of the downloaded models."));
                }
                let small = fllm_gguf_probe::MappedGguf::open(&path).map_err(|e| format!("The draft model cannot be read: {e}"))?;
                if small.index().file_len >= index.file_len {
                    return Err("The draft model must be smaller than the model it drafts for, or speculation only slows it down.".into());
                }
                for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"] {
                    if index.metadata.get(key) != small.index().metadata.get(key) {
                        return Err("The draft model does not use the same vocabulary as the model. Pick a draft model of the same family.".into());
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// `args` without the given flags and their values (`--flag value` and `--flag=value`).
fn remove_flags(args: &[String], names: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if names.contains(&arg) {
            i += 2;
        } else if names.iter().any(|name| arg.strip_prefix(name).is_some_and(|rest| rest.starts_with('='))) {
            i += 1;
        } else {
            out.push(args[i].clone());
            i += 1;
        }
    }
    out
}

/// The value of the last occurrence of one of the flags.
fn flag_value(args: &[String], names: &[&str]) -> Option<String> {
    let mut found = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if names.contains(&arg) {
            found = args.get(i + 1).cloned();
            i += 2;
            continue;
        }
        if let Some(value) = names.iter().find_map(|name| arg.strip_prefix(name).and_then(|rest| rest.strip_prefix('='))) {
            found = Some(value.to_owned());
        }
        i += 1;
    }
    found
}

/// The device the server was started with (`auto` when none was named).
pub(in crate::server) fn device_of(args: &[String]) -> String {
    flag_value(args, &["--device"]).unwrap_or_else(|| "auto".to_owned()).to_ascii_lowercase()
}

/// The options this server process runs with, as the loaded-model card shows them (`auto` for what was not given).
pub(in crate::server) fn active_options_json(args: &[String]) -> Value {
    let given = |names: &[&str]| flag_value(args, names).unwrap_or_else(|| "auto".to_owned());
    let direct_load = if args.iter().any(|a| a == "--direct") {
        "direct"
    } else if args.iter().any(|a| a == "--no-direct-load") {
        "cache"
    } else {
        "auto"
    };
    json!({
        "context": given(CONTEXT_FLAGS),
        "gpu_layers": given(GPU_LAYER_FLAGS),
        "threads": given(THREAD_FLAGS),
        "kv_cache_type": flag_value(args, &["--kv-cache-type", "--kv-cache-dtype"]).or_else(|| flag_value(args, &["--cache-type-k", "-ctk"])).unwrap_or_else(|| "auto".to_owned()),
        "max_seqs": given(SEQ_FLAGS),
        "device": device_of(args),
        "speculative": active_speculative(args),
        "draft_model": flag_value(args, &["--draft-model", "--model-draft", "--speculative-model"]),
        "speculative_window": flag_value(args, &["--speculative-window"]),
        "gpu_memory_utilization": given(GPU_MEM_FLAGS),
        "tensor_parallel": given(TP_FLAGS),
        "expert_cache_mb": given(EXPERT_CACHE_FLAGS),
        "expert_helper": given(EXPERT_HELPER_FLAGS),
        "direct_load": direct_load,
        "lora": flag_value(args, LORA_FLAGS),
        "multi_step": given(MULTI_STEP_FLAGS),
    })
}

/// The speculative decoding mode the server runs with, in the words of the load options (`auto`: no flag given).
fn active_speculative(args: &[String]) -> String {
    let lookup = flag_value(args, &["--speculative-lookup", "-sp"]).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0;
    let draft = flag_value(args, &["--draft-model", "--model-draft", "--speculative-model"]).is_some();
    match flag_value(args, &["--speculative"]).map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("off") => "off".into(),
        Some("ngram") => "lookup".into(),
        Some("draft") => "draft".into(),
        Some("mtp") => "mtp".into(),
        Some(number) if number.parse::<usize>().is_ok_and(|n| n > 0) => "lookup".into(),
        Some(other) => other.to_owned(),
        None if draft => "draft".into(),
        None if lookup => "lookup".into(),
        None => "auto".into(),
    }
}

const OPTIONS_FILE: &str = "model-options.json";

/// Options are kept per model file name.
fn options_key(model: &str) -> String {
    Path::new(model).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| model.to_owned())
}

fn read_saved() -> serde_json::Map<String, Value> {
    std::fs::read_to_string(crate::hub::studio_data_file(OPTIONS_FILE))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

/// The saved options of all models, by file name.
pub(in crate::server) fn saved_options_json() -> Value {
    Value::Object(read_saved())
}

fn saved_options(model: &str) -> Option<LoadOptions> {
    read_saved().get(&options_key(model)).and_then(|v| LoadOptions::from_json(v).ok())
}

fn save_options(model: &str, options: &LoadOptions) {
    let mut saved = read_saved();
    if options.is_automatic() {
        saved.remove(&options_key(model));
    } else {
        saved.insert(options_key(model), options.to_json());
    }
    let file = crate::hub::studio_data_file(OPTIONS_FILE);
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(file, Value::Object(saved).to_string());
}

/// The options a load request asks for: the ones in the request, otherwise the ones saved for this model; `None` leaves the start
/// options of the server as they are.
pub(in crate::server) fn requested_options(body: &Value) -> Result<Option<LoadOptions>, String> {
    match body.get("options").filter(|v| v.is_object()) {
        Some(given) => LoadOptions::from_json(given).map(Some),
        None => Ok(None),
    }
}

/// Refuses a speculative decoding choice (given or saved for the model) that cannot work with the model file.
pub(in crate::server) fn check_speculative(requested: Option<&LoadOptions>, model: &str, path: &Path) -> Result<(), String> {
    match requested.cloned().or_else(|| saved_options(model)) {
        Some(options) => options.check_with_model(path),
        None => Ok(()),
    }
}

/// The arguments for the new server: options of the request (saved for next time), or the ones saved for this model.
pub(in crate::server) fn args_with_options(args: Vec<String>, model: &str, requested: Option<LoadOptions>) -> Vec<String> {
    let options = match requested {
        Some(options) => {
            save_options(model, &options);
            Some(options)
        }
        None => saved_options(model),
    };
    // all automatic for a model that was given options means the start flags of the server do not apply either
    match options {
        Some(options) => options.apply(&args),
        None => args,
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Starting the next server process: model change and unload
// ------------------------------------------------------------------------------------------------------------------------------

/// Whether this process runs in a container (Docker, Podman, Kubernetes). There the server is the first process of the container: when it
/// ends the container ends, so a new server cannot be started next to it and has to take its place instead.
pub(in crate::server) fn in_container() -> bool {
    std::env::var_os("FLLM_CONTAINER").is_some()
        || std::env::var_os("KUBERNETES_SERVICE_HOST").is_some()
        || Path::new("/.dockerenv").exists()
        || Path::new("/run/.containerenv").exists()
}

/// The server that takes this process's place in a container: the arguments and whether it starts without a model.
static TAKES_OVER: std::sync::Mutex<Option<(Vec<String>, bool)>> = std::sync::Mutex::new(None);

/// Starts a server with `args` that takes over the port from this one. `setup`: it starts without a model.
/// In a container the same program is started in place of this process once the reply has gone out (see [`exit_after_reply`]).
/// Queues a hub download and returns its id (the voice load waits on it).
pub(in crate::server) fn enqueue_download(model: &str, quant: Option<String>) -> Result<u64, String> {
    enqueue(model, quant)
}

/// The state of one queued download (`done`/`failed`/`running`/…), if listed.
pub(in crate::server) fn download_state(id: u64) -> Option<String> {
    queue().iter().find(|d| d.id == id).map(|d| d.state.to_string())
}

/// The local path a finished download produced.
pub(in crate::server) fn download_path(id: u64) -> Option<String> {
    queue().iter().find(|d| d.id == id && d.state == "done").map(|d| d.path.clone()).filter(|p| !p.is_empty())
}

/// The failure message of a queued download.
pub(in crate::server) fn download_error(id: u64) -> Option<String> {
    queue().iter().find(|d| d.id == id).map(|d| d.message.clone()).filter(|m| !m.is_empty())
}

/// Starts a replacement whose `loaded` report goes to `ready_file` (the
/// voice-load rollback probe of studio.rs hands out a private path per
/// load; the shared beside-the-program file stays for plain model swaps,
/// which have no probe).
pub(in crate::server) fn spawn_replacement_with_ready(args: Vec<String>, setup: bool, ready_file: &std::path::Path) -> Result<ProbedReplacement, String> {
    match spawn_replacement_inner(args, setup, Some(ready_file))? {
        Some(probed) => Ok(probed),
        None => Err("the replacement was not started (container exec path)".into()),
    }
}

pub(in crate::server) fn spawn_replacement(args: Vec<String>, setup: bool) -> Result<(), String> {
    spawn_replacement_inner(args, setup, None).map(|_| ())
}

/// A probed replacement (voice load): the child, its report pipe read
/// end, and the report directory it was handed. The replacement writes
/// one verdict line on the pipe once its speech model is loaded beside
/// this server (before the bind); `loaded --tts-model` and friends.
pub(in crate::server) struct ProbedReplacement {
    pub child: std::process::Child,
    pub report: std::fs::File,
    #[allow(dead_code)]
    pub report_dir: std::path::PathBuf,
    /// Drains the child's stdout for the rest of its life: after the
    /// verdicts the child keeps printing its banner to stdout, and a
    /// closed pipe would panic it with a broken pipe instead of
    /// serving. Detached on purpose (EOF ends it with the child).
    pub drain: Option<std::thread::JoinHandle<()>>,
}

impl ProbedReplacement {
    /// Whether the verdicts carried the flag this load asked for.
    /// The verdicts this load accepts: every `loaded ...` line the
    /// replacement writes names one speech flag that is present; the
    /// load passes when its own flag is among them (recogniser first,
    /// then voice: both flags present, both lines written; the second
    /// load must not fail on the first line). Pure, for the tests.
    pub fn accepts(verdicts: &[String], flag: &str) -> bool {
        let want = format!("loaded {flag}");
        verdicts.iter().any(|v| v.trim() == want)
    }

    /// Reads lines until one verdict per expected flag has been seen
    /// or EOF: both lines of a two-flag start arrive, in argument
    /// order, and the caller accepts when its flag is among them.
    /// One buffered reader for the whole wait: a fresh buffer per
    /// verdict would drop bytes the pipe already delivered past the
    /// first line (the second load would wait for a line already
    /// read and discarded).
    pub fn await_outcome_all(&mut self, flags: &[&str]) -> Result<Vec<String>, String> {
        use std::io::{BufRead, BufReader};
        let mut reader = BufReader::new(match self.report.try_clone() {
            Ok(r) => r,
            Err(e) => return Err(format!("cannot read the replacement report pipe: {e}")),
        });
        let mut found: Vec<String> = Vec::new();
        let mut last_noise = String::new();
        while found.len() < flags.len() {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    let tail = if last_noise.trim().is_empty() { String::new() } else { format!(" (last output: {})", last_noise.trim()) };
                    return Err(format!("the replacement ended without reporting (exit: {}){tail}", self.child.try_wait().ok().flatten().map(|st| st.to_string()).unwrap_or_else(|| "still running".into())));
                }
                Ok(_) => {
                    let verdict = line.trim().to_owned();
                    if let Some(reason) = verdict.strip_prefix("failed ") {
                        return Err(reason.trim().to_owned());
                    }
                    if verdict.starts_with("loaded ") {
                        if !found.contains(&verdict) {
                            found.push(verdict);
                        }
                    } else if !verdict.is_empty() {
                        last_noise = verdict;
                    }
                }
                Err(e) => return Err(format!("reading the replacement report failed: {e}")),
            }
        }
        Ok(found)
    }

    /// Starts draining the report pipe to its end (called once the
    /// verdicts are in): every later line the child prints goes to
    /// the replacement log instead of a closed pipe.
    pub fn drain_rest(&mut self) {
        use std::io::{Read, Write};
        let Ok(mut src) = self.report.try_clone() else { return };
        let log_path = self.report_dir.join("replacement.log");
        self.drain = std::thread::Builder::new().name("fllm-replacement-drain".into()).spawn(move || {
            let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(&log_path) else { return };
            let mut buf = [0u8; 8192];
            loop {
                match src.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let _ = log.write_all(&buf[..n]);
                    }
                }
            }
        }).ok();
    }

    /// Kills and reaps a failed replacement so nothing of it lingers
    /// beside this server.
    pub fn discard(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.drain.take() {
            let _ = h.join();
        }
    }
}

fn spawn_replacement_inner(args: Vec<String>, setup: bool, ready_file: Option<&std::path::Path>) -> Result<Option<ProbedReplacement>, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the server program: {e}"))?;
    if cfg!(unix) && in_container() && ready_file.is_none() {
        *TAKES_OVER.lock().unwrap_or_else(|e| e.into_inner()) = Some((args, setup));
        return Ok(None);
    }
    // A probed load (ready_file given) must NOT take the container
    // exec path: there the replacement only starts when this process
    // exits on its own, so the probe would wait for a report from a
    // process that cannot run yet - a deadlock that always times out.
    // In a container the probed replacement therefore starts beside
    // this one (its bind still waits for this pid), writes its report,
    // and this process then exits; exec-on-exit stays for plain model
    // swaps, which have no probe.
    let mut command = std::process::Command::new(exe);
    command
        .args(args)
        .env("FLLM_REPLACE_SERVER", "1")
        .env("FLLM_STUDIO", "1")
        // the desktop app watches its server through this pipe, so the new server keeps it
        .stdin(if std::env::var_os("FLLM_EXIT_ON_STDIN_EOF").is_some() { std::process::Stdio::inherit() } else { std::process::Stdio::null() });
    // A probed replacement (voice load) loads beside this server at
    // once: it does NOT wait for this pid, because this pid only leaves
    // after the probe passes, and the probe needs the load done. The
    // patient bind still waits for the port once this server exits.
    // A plain model swap keeps the pid wait: this server exits at once
    // there, so waiting costs nothing and frees GPU memory first.
    if ready_file.is_none() {
        command.env("FLLM_WAIT_PID", std::process::id().to_string());
    }
    if setup {
        command.env("FLLM_STUDIO_SETUP", "1");
    } else {
        command.env_remove("FLLM_STUDIO_SETUP");
    }
    if let Some(dir) = crate::hub::saved_models_dir() {
        command.env("FLLM_MODELS_DIR", dir);
    }
    // The report channel for a probed load is the child's own stdout
    // pipe (portable: Windows, macOS and Linux alike; no raw fd, no
    // pipe2, no inheritance flags). The child writes exactly one
    // verdict line there and nothing else to stdout in this mode:
    // its ordinary output goes to the replacement log above... (stdout
    // is the pipe here, so ordinary prints land in the pipe too and
    // the reader scans lines for the verdict, see `await_outcome_all`.)
    let mut report_read: Option<std::fs::File> = None;
    match ready_file {
        Some(file) => {
            command.env("FLLM_REPLACEMENT_REPORT_STDOUT", "1");
            command.env("FLLM_REPLACEMENT_READY", file);
            command.env("FLLM_REPLACE_SERVER", "1");
            command.stdout(std::process::Stdio::piped());
        }
        None => {
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    command.env("FLLM_REPLACEMENT_READY", dir.join("fllm-replacement.ready"));
                    command.env("FLLM_REPLACE_SERVER", "1");
                }
            }
        }
    }
    // A probed replacement's stderr goes beside its report file:
    // when it dies before binding, the spawner names that log in the
    // failure instead of answering a bare timeout. Its stdout is the
    // report pipe set above and must stay a pipe.
    if let Some(file) = ready_file {
        if let Some(dir) = file.parent() {
            if let Ok(log) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("replacement.log")) {
                let err_log = log.try_clone().unwrap_or_else(|_| std::fs::File::open(std::path::Path::new(if cfg!(windows) { "NUL" } else { "/dev/null" })).expect("null device"));
                command.stderr(err_log);
            }
        }
    }
    // marker before the spawn target runs: separates "never spawned"
    // from "spawned and died before printing" in a failed probe
    if let Some(file) = ready_file {
        if let Some(dir) = file.parent() {
            let _ = std::fs::write(dir.join("spawned"), format!("pid-wait env set, exe={}", std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default()));
        }
    }
    let mut child = command.spawn().map_err(|e| format!("cannot start the new server: {e}"))?;
    // The child's stdout pipe read end: EOF means the replacement is
    // gone; the verdict line is scanned out of it by `await_outcome_all`.
    if ready_file.is_some() {
        if let Some(out) = child.stdout.take() {
            // ChildStdout is a File on unix (FromRawFd) and wraps a
            // handle on Windows (FromRawHandle); both conversions are
            // std's own for the pipe end taken from the spawn above.
            #[cfg(unix)]
            {
                use std::os::unix::io::{FromRawFd, IntoRawFd};
                let fd = out.into_raw_fd();
                // SAFETY: the pipe end came from the spawn just above.
                report_read = Some(unsafe { std::fs::File::from_raw_fd(fd) });
            }
            #[cfg(not(unix))]
            {
                use std::os::windows::io::{FromRawHandle, IntoRawHandle};
                let handle = out.into_raw_handle();
                // SAFETY: handle from the spawn just above.
                report_read = Some(unsafe { std::fs::File::from_raw_handle(handle) });
            }
        }
    }
    Ok(match report_read {
        Some(read) => {
            let report_dir = ready_file.and_then(|f| f.parent()).map(|d| d.to_path_buf()).unwrap_or_default();
            Some(ProbedReplacement { child, report: read, report_dir, drain: None })
        }
        None => {
            // plain swap (or the container path returned earlier): the
            // caller never waits on a report here; keep the child so
            // it is not reaped early, drop the handle like before
            let _ = &mut child;
            None
        }
    })
}


/// Ends this process shortly after the reply has gone out. In a container the new server replaces it instead (same process id, so the
/// container keeps running); if that fails the process ends and the restart policy of the container starts it again.
pub(in crate::server) fn exit_after_reply() {
    let _ = std::thread::Builder::new().name("fllm-exit".into()).spawn(|| {
        std::thread::sleep(Duration::from_millis(250));
        #[cfg(unix)]
        if let Some((args, setup)) = TAKES_OVER.lock().unwrap_or_else(|e| e.into_inner()).take() {
            use std::os::unix::process::CommandExt;
            if let Ok(exe) = std::env::current_exe() {
                let mut command = std::process::Command::new(exe);
                command.args(args).env("FLLM_STUDIO", "1");
                if setup {
                    command.env("FLLM_STUDIO_SETUP", "1");
                } else {
                    command.env_remove("FLLM_STUDIO_SETUP");
                }
                if let Some(dir) = crate::hub::saved_models_dir() {
                    command.env("FLLM_MODELS_DIR", dir);
                }
                let error = command.exec();
                tracing::error!("the server could not start itself again: {error}");
            }
        }
        std::process::exit(0);
    });
}

/// The start arguments of a server without a model: no model flags, and `serve` in place of the browser launcher `studio`.
pub(in crate::server) fn unload_args(given: &[String]) -> Vec<String> {
    let mut out = remove_flags(
        &super::studio::strip_model_args(given),
        &["--lora", "--speculative", "--speculative-model", "--draft-model", "--model-draft", "--num-speculative-tokens", "--speculative-lookup", "-sp", "--speculative-window"],
    );
    out.retain(|a| a != "--no-open" && a != "--direct" && a != "--no-direct-load");
    if out.first().map(String::as_str) == Some("studio") {
        out[0] = "serve".to_owned();
    }
    out
}

/// `POST /api/studio/models/unload`: the server restarts without a model on the same port, with all its other options.
pub(in crate::server) async fn unload_model() -> Response {
    if std::env::var_os("FLLM_STUDIO_SETUP").is_some() {
        return Json(json!({"status": "ok", "already_unloaded": true})).into_response();
    }
    let args = unload_args(&std::env::args().skip(1).collect::<Vec<_>>());
    if let Err(error) = spawn_replacement(args, true) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error);
    }
    exit_after_reply();
    Json(json!({"status": "restarting"})).into_response()
}

pub(in crate::server) async fn unload_model_setup() -> Response {
    Json(json!({"status": "ok", "already_unloaded": true})).into_response()
}

/// Whether a model that was idle for `idle` is to be unloaded after `minutes` (0: never).
fn idle_due(minutes: u64, idle: Duration) -> bool {
    minutes > 0 && idle >= Duration::from_secs(minutes.saturating_mul(60))
}

/// Unloads the model after the idle time set in the Studio. Started once with the server; reads the setting again at every check.
pub(in crate::server) fn spawn_idle_unload(metrics: Arc<Metrics>) {
    let _ = std::thread::Builder::new().name("fllm-idle-unload".into()).spawn(move || {
        // not a CPU worker: keep it on the aux set when one was recorded, like the HTTP threads
        crate::cpu_placement::pin_aux_thread();
        let activity = || metrics.requests.load(Ordering::Relaxed).wrapping_add(metrics.forward_calls.load(Ordering::Relaxed));
        let mut last = activity();
        let mut since = std::time::Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(15));
            let now = activity();
            let busy = metrics.slots_running.load(Ordering::Relaxed) + metrics.slots_waiting.load(Ordering::Relaxed) > 0;
            if busy || now != last {
                last = now;
                since = std::time::Instant::now();
                continue;
            }
            if idle_due(crate::hub::idle_unload_minutes(), since.elapsed()) {
                tracing::info!("unloading the model after {} idle minutes", crate::hub::idle_unload_minutes());
                let args = unload_args(&std::env::args().skip(1).collect::<Vec<_>>());
                match spawn_replacement(args, true) {
                    Ok(()) => {
                        std::thread::sleep(Duration::from_millis(300));
                        std::process::exit(0);
                    }
                    Err(error) => {
                        tracing::warn!("cannot unload the idle model: {error}");
                        since = std::time::Instant::now();
                    }
                }
            }
        }
    });
}

// ------------------------------------------------------------------------------------------------------------------------------
// Settings: idle unload and the models folder
// ------------------------------------------------------------------------------------------------------------------------------

fn settings_json() -> Value {
    let default_dir = crate::hub::default_models_dir();
    json!({
        "idle_unload_minutes": crate::hub::idle_unload_minutes(),
        "load_on_start": crate::hub::load_on_start(),
        "models_dir": crate::hub::saved_models_dir(),
        "models_dir_active": crate::hub::cache_root().display().to_string(),
        "models_dir_default": default_dir.display().to_string(),
        "data_dir": crate::hub::data_dir().display().to_string(),
    })
}

/// A models folder typed or picked by the user: must be an absolute path to a folder that exists or can be created and written to.
fn validate_models_dir(text: &str) -> Result<PathBuf, String> {
    let cleaned = text.trim().trim_matches(|c| c == '"' || c == '\'').trim();
    let path = PathBuf::from(cleaned);
    if !path.is_absolute() {
        return Err("Type the full path of the folder, for example C:\\Models or /home/me/models.".into());
    }
    if path.is_file() {
        return Err("This path is a file, not a folder.".into());
    }
    std::fs::create_dir_all(&path).map_err(|e| format!("The folder cannot be created: {e}"))?;
    let probe = path.join(format!(".fllm-write-test-{}", std::process::id()));
    std::fs::write(&probe, b"").map_err(|e| format!("fLLM cannot write into this folder: {e}"))?;
    let _ = std::fs::remove_file(probe);
    Ok(path)
}

// ------------------------------------------------------------------------------------------------------------------------------
// Engine options: caches, preemption, telemetry and the admin key (saved here, applied when the server starts again)
// ------------------------------------------------------------------------------------------------------------------------------

/// The value an option has when nothing is saved (what the server uses by default).
fn engine_defaults() -> Value {
    json!({
        "output_cache": "exact", "output_cache_mb": 64, "output_cache_ttl": 3600, "cache_scope": "global",
        "prefix_cache": true, "prefix_salt": "", "preemption": "recompute", "otel_endpoint": "", "otel_service": "fllm",
        "kv_disk_dir": "", "kv_disk_mb": 8192, "kv_ram_mb": 0, "state_cache": true, "state_cache_mb": 1024, "state_tier": false,
    })
}

fn engine_json() -> Value {
    let mut values = engine_defaults();
    let saved = crate::hub::engine_settings();
    for (key, value) in &saved {
        values[key.as_str()] = value.clone();
    }
    let overridden: Vec<&str> = crate::hub::ENGINE_OPTIONS
        .iter()
        .filter(|(key, name)| !saved.contains_key(*key) && std::env::var_os(name).is_some_and(|v| !v.is_empty()))
        .map(|(key, _)| *key)
        .collect();
    json!({
        "values": values,
        "defaults": engine_defaults(),
        // options that the environment of the server sets and the page cannot change
        "set_by_environment": overridden,
    })
}

/// `GET /api/studio/engine`
pub(in crate::server) async fn get_engine() -> Response {
    Json(engine_json()).into_response()
}

fn engine_choice(body: &Value, key: &str, allowed: &[&str]) -> Result<Option<Value>, String> {
    match body.get(key) {
        None => Ok(None),
        Some(Value::String(s)) if allowed.contains(&s.as_str()) => Ok(Some(json!(s))),
        Some(_) => Err(format!("`{key}` must be one of: {}.", allowed.join(", "))),
    }
}

fn engine_number(body: &Value, key: &str, min: u64, max: u64) -> Result<Option<Value>, String> {
    match body.get(key) {
        None => Ok(None),
        Some(v) => match v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())) {
            Some(n) if (min..=max).contains(&n) => Ok(Some(json!(n))),
            _ => Err(format!("`{key}` must be a whole number from {min} to {max}.")),
        },
    }
}

/// The changes a `POST /api/studio/engine` body asks for: a value sets an option, an empty text takes it back to its default.
fn engine_changes(body: &Value) -> Result<Vec<(&'static str, Option<Value>)>, String> {
    let mut changes: Vec<(&'static str, Option<Value>)> = Vec::new();
    for (key, value) in [
        ("output_cache", engine_choice(body, "output_cache", &["exact", "off"])),
        ("output_cache_mb", engine_number(body, "output_cache_mb", 1, 65_536)),
        ("output_cache_ttl", engine_number(body, "output_cache_ttl", 1, 31_536_000)),
        ("kv_disk_mb", engine_number(body, "kv_disk_mb", 1, 4_194_304)),
        ("kv_ram_mb", engine_number(body, "kv_ram_mb", 0, 4_194_304)),
        ("state_cache_mb", engine_number(body, "state_cache_mb", 1, 4_194_304)),
        ("cache_scope", engine_choice(body, "cache_scope", &["global", "tenant", "off"])),
        ("preemption", engine_choice(body, "preemption", &["recompute", "swap"])),
    ] {
        if let Some(v) = value? {
            changes.push((key, Some(v)));
        }
    }
    for key in ["prefix_cache", "state_cache", "state_tier"] {
        if let Some(on) = body.get(key).and_then(Value::as_bool) {
            changes.push((key, Some(json!(on))));
        }
    }
    for key in ["prefix_salt", "otel_service"] {
        if let Some(text) = body.get(key).and_then(Value::as_str) {
            let text = text.trim();
            if text.len() > 200 || text.chars().any(char::is_control) {
                return Err(format!("`{key}` is too long or has control characters."));
            }
            changes.push((key, (!text.is_empty()).then(|| json!(text))));
        }
    }
    if let Some(text) = body.get("kv_disk_dir").and_then(Value::as_str) {
        let text = text.trim();
        if !text.is_empty() {
            let path = std::path::Path::new(text);
            if !path.is_absolute() {
                return Err("Type the full path of the folder for the prompt blocks on disk.".into());
            }
            std::fs::create_dir_all(path).map_err(|e| format!("The folder cannot be created: {e}"))?;
        }
        changes.push(("kv_disk_dir", (!text.is_empty()).then(|| json!(text))));
    }
    if let Some(text) = body.get("otel_endpoint").and_then(Value::as_str) {
        let text = text.trim();
        if !text.is_empty() && !(text.starts_with("http://") || text.starts_with("https://")) {
            return Err("The telemetry address must start with http:// or https://.".into());
        }
        changes.push(("otel_endpoint", (!text.is_empty()).then(|| json!(text))));
    }
    Ok(changes)
}

/// `POST /api/studio/engine` with any of the options. Takes effect when the server starts again.
pub(in crate::server) async fn update_engine(Json(body): Json<Value>) -> Response {
    let changes = match engine_changes(&body) {
        Ok(changes) => changes,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let mut saved = crate::hub::engine_settings();
    for (key, value) in changes {
        match value {
            Some(v) => saved.insert(key.to_owned(), v),
            None => saved.remove(key),
        };
    }
    crate::hub::set_studio_setting("engine", if saved.is_empty() { Value::Null } else { Value::Object(saved) });
    Json(engine_json()).into_response()
}

/// `POST /api/studio/restart`: the server starts again with the same model and options (the engine options take effect).
pub(in crate::server) async fn restart_server() -> Response {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let setup = std::env::var_os("FLLM_STUDIO_SETUP").is_some();
    let has_model = args.iter().any(|a| a == "--model" || a == "-m" || a.starts_with("--model="));
    if !setup && !has_model {
        if let Some(model) = crate::hub::last_studio_model() {
            args.push("--model".into());
            args.push(model);
        }
    }
    args.retain(|a| a != "--no-open");
    if let Err(error) = spawn_replacement(args, setup) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error);
    }
    exit_after_reply();
    Json(json!({"status": "restarting"})).into_response()
}

/// `GET /api/studio/settings`
pub(in crate::server) async fn get_settings() -> Response {
    Json(settings_json()).into_response()
}

/// `POST /api/studio/settings` with `{idle_unload_minutes?, models_dir?}` (an empty `models_dir` goes back to the default folder).
pub(in crate::server) async fn update_settings(Json(body): Json<Value>) -> Response {
    if let Some(value) = body.get("idle_unload_minutes") {
        let minutes = value.as_u64().or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()));
        match minutes {
            Some(m) if m <= 10_080 => crate::hub::set_studio_setting("idle_unload_minutes", json!(m)),
            _ => return api_error(StatusCode::BAD_REQUEST, "The idle time must be a whole number of minutes, from 0 (never) to 10080."),
        }
    }
    if let Some(on) = body.get("load_on_start").and_then(Value::as_bool) {
        crate::hub::set_studio_setting("load_on_start", json!(on));
    }
    if let Some(text) = body.get("models_dir").and_then(Value::as_str) {
        if text.trim().is_empty() {
            crate::hub::set_studio_setting("models_dir", Value::Null);
            crate::hub::set_models_dir(Some(crate::hub::default_models_dir()));
        } else {
            match tokio::task::spawn_blocking({
                let text = text.to_owned();
                move || validate_models_dir(&text)
            })
            .await
            {
                Ok(Ok(path)) => {
                    crate::hub::set_studio_setting("models_dir", json!(path.display().to_string()));
                    crate::hub::set_models_dir(Some(path));
                }
                Ok(Err(error)) => return api_error(StatusCode::BAD_REQUEST, &error),
                Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
            }
        }
    }
    Json(settings_json()).into_response()
}

// ------------------------------------------------------------------------------------------------------------------------------
// Native file picker
// ------------------------------------------------------------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct PickCommand {
    program: &'static str,
    args: Vec<String>,
}

fn command(program: &'static str, args: &[&str]) -> PickCommand {
    PickCommand { program, args: args.iter().map(|a| (*a).to_owned()).collect() }
}

/// The programs that can show a file or folder dialog on `os`, best first. `kind` is "folder" for a
/// directory, "file" for any file (its text is imported) and "model"/"gguf" for a model file.
fn pick_commands(kind: &str, os: &str) -> Vec<PickCommand> {
    let folder = kind == "folder";
    let any_file = kind == "file";
    match os {
        "windows" => {
            let dialog = if folder {
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = 'Choose a folder'; $r = $d.ShowDialog($o); $p = $d.SelectedPath"
            } else if any_file {
                "$d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = 'Choose a file'; $d.Filter = 'JSON files (*.json)|*.json|All files (*.*)|*.*'; $r = $d.ShowDialog($o); $p = $d.FileName"
            } else {
                "$d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = 'Choose a model file'; $d.Filter = 'Models (*.gguf;*.safetensors;*.json)|*.gguf;*.safetensors;*.json|GGUF models (*.gguf)|*.gguf|Safetensors weights (*.safetensors)|*.safetensors|All files (*.*)|*.*'; $r = $d.ShowDialog($o); $p = $d.FileName"
            };
            let script = format!(
                "Add-Type -AssemblyName System.Windows.Forms; $o = New-Object System.Windows.Forms.Form; $o.TopMost = $true; {dialog}; if ($r -eq 'OK') {{ [Console]::Out.Write($p) }}"
            );
            vec![PickCommand { program: "powershell", args: vec!["-NoProfile".into(), "-STA".into(), "-Command".into(), script] }]
        }
        "macos" => {
            let script = if folder {
                "POSIX path of (choose folder with prompt \"Choose a folder\")"
            } else if any_file {
                "POSIX path of (choose file with prompt \"Choose a file\")"
            } else {
                "POSIX path of (choose file with prompt \"Choose a model file\" of type {\"gguf\", \"safetensors\", \"json\"})"
            };
            vec![command("osascript", &["-e", script])]
        }
        _ => {
            if folder {
                vec![
                    command("zenity", &["--file-selection", "--directory", "--title=Choose a folder"]),
                    command("kdialog", &["--getexistingdirectory", ".", "--title", "Choose a folder"]),
                ]
            } else if any_file {
                vec![
                    command("zenity", &["--file-selection", "--title=Choose a file", "--file-filter=JSON | *.json", "--file-filter=All files | *"]),
                    command("kdialog", &["--getopenfilename", ".", "*.json|JSON files", "--title", "Choose a file"]),
                ]
            } else {
                vec![
                    command("zenity", &["--file-selection", "--title=Choose a model file", "--file-filter=Models | *.gguf *.safetensors *.json", "--file-filter=GGUF models | *.gguf", "--file-filter=Safetensors weights | *.safetensors", "--file-filter=All files | *"]),
                    command("kdialog", &["--getopenfilename", ".", "*.gguf *.safetensors *.json|Models (gguf, safetensors, config)", "--title", "Choose a model file"]),
                ]
            }
        }
    }
}

/// What a dialog program answered: the chosen path, `None` when the user closed the dialog, or an error text.
fn pick_outcome(success: bool, stdout: &str, stderr: &str) -> Result<Option<String>, String> {
    let chosen = stdout.trim_end_matches(['\r', '\n']).to_owned();
    if success {
        return Ok((!chosen.is_empty()).then_some(chosen));
    }
    let problem = stderr.trim();
    if problem.is_empty() || problem.to_ascii_lowercase().contains("cancel") {
        Ok(None)
    } else {
        Err(problem.chars().take(300).collect())
    }
}

enum PickError {
    Unavailable,
    Failed(String),
}

fn run_picker(kind: &str) -> Result<Option<String>, PickError> {
    for candidate in pick_commands(kind, std::env::consts::OS) {
        let mut process = std::process::Command::new(candidate.program);
        process.args(&candidate.args).stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            process.creation_flags(0x0800_0000); // no console window
        }
        match process.output() {
            Ok(output) => {
                return pick_outcome(output.status.success(), &String::from_utf8_lossy(&output.stdout), &String::from_utf8_lossy(&output.stderr))
                    .map_err(PickError::Failed);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(PickError::Failed(e.to_string())),
        }
    }
    Err(PickError::Unavailable)
}

/// How large a file the `file` dialog may read back: the `MAX_TEXT_ATTACHMENT` of the web Studio
/// (a bigger or binary file is handed over as its path only and goes through `extract`).
const PICKED_MAX: usize = 20 * 1024 * 1024;

/// The text of the file a dialog chose: read on this machine, cut at `PICKED_MAX`, must be UTF-8.
fn read_picked(path: &str) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("The file could not be read: {e}"))?;
    if bytes.len() > PICKED_MAX {
        return Err(format!("The file is too large to read back ({PICKED_MAX} bytes are the limit)."));
    }
    String::from_utf8(bytes).map_err(|_| "The file is not UTF-8 text.".to_string())
}

/// `POST /api/studio/pick-file` with `{kind: "model" | "gguf" | "file" | "folder"}` (`model` and `gguf` choose a model file: .gguf, .safetensors or config.json; `file` chooses any file and
/// answers its text as well, which is how a window imports an exported assistant; `folder` a folder,
/// for example a Hugging Face model): opens the dialog of the operating system on this machine and
/// answers with `{path}` (`null` when the dialog was closed), plus `{text}` for `file` when the file is
/// UTF-8 text within the limit; a binary or bigger file comes back as its path alone.
pub(in crate::server) async fn pick_file(Json(body): Json<Value>) -> Response {
    let kind = body.get("kind").and_then(Value::as_str).unwrap_or("gguf").to_owned();
    if !matches!(kind.as_str(), "model" | "gguf" | "file" | "folder") {
        return api_error(StatusCode::BAD_REQUEST, "kind must be \"model\", \"gguf\", \"file\" or \"folder\"");
    }
    let for_dialog = kind.clone();
    match tokio::task::spawn_blocking(move || run_picker(&for_dialog)).await {
        // the import route: the text comes with the path when it can be read as text
        Ok(Ok(Some(path))) if kind == "file" => {
            let text = read_picked(&path).ok();
            Json(json!({"path": path, "text": text})).into_response()
        }
        Ok(Ok(path)) => Json(json!({"path": path})).into_response(),
        Ok(Err(PickError::Unavailable)) => api_error(
            StatusCode::NOT_IMPLEMENTED,
            "This computer has no program that can open a file dialog (on Linux install zenity or kdialog). Type the path instead.",
        ),
        Ok(Err(PickError::Failed(error))) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("The file dialog failed: {error}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Download queue: one download runs, the others wait; pause, resume and cancel
// ------------------------------------------------------------------------------------------------------------------------------

#[derive(Clone)]
struct Download {
    id: u64,
    model: String,
    quant: Option<String>,
    /// `queued`, `running`, `paused`, `done` or `failed`
    state: &'static str,
    attempt: u32,
    message: String,
    path: String,
    reference: String,
}

static QUEUE: std::sync::Mutex<Vec<Download>> = std::sync::Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static WORKER_RUNNING: AtomicBool = AtomicBool::new(false);

const PULL_ATTEMPTS: u32 = 8;
/// Finished and failed entries stay in the list for a while; the oldest go first.
const KEPT_FINISHED: usize = 12;

fn queue() -> std::sync::MutexGuard<'static, Vec<Download>> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

fn update(id: u64, change: impl FnOnce(&mut Download)) {
    if let Some(entry) = queue().iter_mut().find(|d| d.id == id) {
        change(entry);
    }
}

/// Whether another try can help: the connection broke or timed out (the partial file stays and the next try continues it).
fn worth_retrying(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    ["interrupted", "connection", "timed out", "timeout", "truncated", "error sending", "dns", "reset", "broken pipe", "unexpected eof", "hub request"]
        .iter()
        .any(|word| lower.contains(word))
}

fn run_job(id: u64, spec: String, quant: Option<String>) {
    for attempt in 1..=PULL_ATTEMPTS {
        update(id, |d| d.attempt = attempt);
        let outcome = super::studio::resolve_model(&spec, quant.as_deref());
        let error = match outcome {
            Ok((path, reference)) => {
                update(id, |d| {
                    d.state = "done";
                    d.path = path.display().to_string();
                    d.reference = reference;
                    d.message.clear();
                });
                return;
            }
            Err(error) => error,
        };
        if error.contains(crate::hub::DOWNLOAD_PAUSED) {
            update(id, |d| d.state = "paused");
            return;
        }
        if error.contains(crate::hub::DOWNLOAD_CANCELLED) {
            queue().retain(|d| d.id != id);
            return;
        }
        update(id, |d| d.message = error.clone());
        if attempt == PULL_ATTEMPTS || !worth_retrying(&error) {
            break;
        }
        // wait before the next try, but react to pause and cancel
        for _ in 0..(attempt.min(5) * 3 * 4) {
            if crate::hub::download_stop() != crate::hub::STOP_NONE {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        match crate::hub::download_stop() {
            crate::hub::STOP_PAUSE => {
                update(id, |d| d.state = "paused");
                return;
            }
            crate::hub::STOP_CANCEL => {
                queue().retain(|d| d.id != id);
                return;
            }
            _ => {}
        }
    }
    update(id, |d| d.state = "failed");
}

fn worker() {
    loop {
        let next = {
            let mut list = queue();
            match list.iter_mut().find(|d| d.state == "queued") {
                Some(entry) => {
                    entry.state = "running";
                    entry.message.clear();
                    Some((entry.id, entry.model.clone(), entry.quant.clone()))
                }
                None => {
                    // decided under the lock: a download added after this starts a new worker
                    WORKER_RUNNING.store(false, Ordering::SeqCst);
                    None
                }
            }
        };
        let Some((id, spec, quant)) = next else { return };
        crate::hub::set_download_stop(crate::hub::STOP_NONE);
        run_job(id, spec, quant);
        crate::hub::set_download_stop(crate::hub::STOP_NONE);
    }
}

fn ensure_worker() -> Result<(), String> {
    if WORKER_RUNNING.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    std::thread::Builder::new().name("fllm-model-pull".into()).spawn(worker).map(|_| ()).map_err(|e| {
        WORKER_RUNNING.store(false, Ordering::SeqCst);
        format!("cannot start the download: {e}")
    })
}

fn trim_finished(list: &mut Vec<Download>) {
    let finished = list.iter().filter(|d| matches!(d.state, "done" | "failed")).count();
    for _ in KEPT_FINISHED..finished {
        if let Some(position) = list.iter().position(|d| matches!(d.state, "done" | "failed")) {
            list.remove(position);
        }
    }
}

/// Adds a download to the queue (the same model and quantization twice gives the existing entry).
fn enqueue(model: &str, quant: Option<String>) -> Result<u64, String> {
    let id = {
        let mut list = queue();
        if let Some(existing) = list.iter().find(|d| d.model == model && d.quant == quant && matches!(d.state, "queued" | "running" | "paused")) {
            return Ok(existing.id);
        }
        let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
        list.push(Download { id, model: model.to_owned(), quant, state: "queued", attempt: 0, message: String::new(), path: String::new(), reference: String::new() });
        trim_finished(&mut list);
        id
    };
    ensure_worker()?;
    Ok(id)
}

/// `done`, `failed` or a stopped entry cannot be asked to stop again; this applies one user action. Returns whether the id exists.
fn apply_action(id: u64, action: &str) -> Result<bool, String> {
    let mut list = queue();
    let Some(position) = list.iter().position(|d| d.id == id) else { return Ok(false) };
    let state = list[position].state;
    match action {
        "pause" => match state {
            "queued" => list[position].state = "paused",
            "running" => crate::hub::set_download_stop(crate::hub::STOP_PAUSE),
            _ => {}
        },
        "resume" => {
            if matches!(state, "paused" | "failed") {
                list[position].state = "queued";
                list[position].message.clear();
                drop(list);
                ensure_worker()?;
            }
        }
        "cancel" => {
            if state == "running" {
                crate::hub::set_download_stop(crate::hub::STOP_CANCEL);
            } else {
                list.remove(position);
            }
        }
        "clear" => {
            if matches!(state, "done" | "failed") {
                list.remove(position);
            }
        }
        other => return Err(format!("unknown action \"{other}\" (pause, resume, cancel or clear)")),
    }
    Ok(true)
}

/// Seconds left at the current speed (`None` when it cannot be told).
fn eta_seconds(written: u64, total: u64, megabytes_per_second: f64) -> Option<u64> {
    if total <= written || megabytes_per_second < 0.01 {
        return None;
    }
    Some(((total - written) as f64 / (megabytes_per_second * 1_000_000.0)).ceil() as u64)
}

fn downloads_json() -> Vec<Value> {
    let progress = crate::hub::download_progress();
    let list = queue().clone();
    list.into_iter()
        .map(|d| {
            let mut entry = json!({
                "id": d.id, "model": d.model, "quant": d.quant, "state": d.state, "attempt": d.attempt, "max_attempts": PULL_ATTEMPTS,
                "error": d.message, "model_path": d.path, "reference": d.reference,
            });
            if let (true, Some(p)) = (d.state == "running", progress.as_ref().filter(|p| !p.finished)) {
                entry["file"] = json!(p.file);
                entry["written"] = json!(p.written);
                entry["total"] = json!(p.total);
                entry["mb_per_s"] = json!(p.mb_per_s);
                entry["eta_seconds"] = json!(eta_seconds(p.written, p.total.unwrap_or(0), p.mb_per_s));
            }
            entry
        })
        .collect()
}

/// `POST /api/studio/models/pull` with `{model, quant?}`: adds the download to the queue and answers at once.
pub(in crate::server) async fn pull_model(Json(body): Json<Value>) -> Response {
    let Some(spec) = body.get("model").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return api_error(StatusCode::BAD_REQUEST, "model specification is required");
    };
    let quant = body.get("quant").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
    match enqueue(spec, quant) {
        Ok(id) => Json(json!({"status": "queued", "id": id})).into_response(),
        Err(error) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &error),
    }
}

/// `GET /api/studio/models/progress`: every download with its state, speed and time left.
pub(in crate::server) async fn model_progress() -> Response {
    let downloads = downloads_json();
    let active = downloads.iter().any(|d| d["state"] == "running" || d["state"] == "queued");
    Json(json!({"active": active, "downloads": downloads})).into_response()
}

/// `POST /api/studio/models/downloads` with `{id, action: "pause" | "resume" | "cancel" | "clear"}`.
pub(in crate::server) async fn download_action(Json(body): Json<Value>) -> Response {
    let id = body.get("id").and_then(Value::as_u64).unwrap_or(0);
    let action = body.get("action").and_then(Value::as_str).unwrap_or_default().to_owned();
    match apply_action(id, &action) {
        Ok(true) => Json(json!({"downloads": downloads_json()})).into_response(),
        Ok(false) => api_error(StatusCode::NOT_FOUND, "this download is not in the list any more"),
        Err(error) => api_error(StatusCode::BAD_REQUEST, &error),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Logs and model cards
// ------------------------------------------------------------------------------------------------------------------------------

/// `GET /api/studio/logs?lines=N`: the most recent log lines of the server, oldest first.
pub(in crate::server) async fn logs(Query(query): Query<HashMap<String, String>>) -> Response {
    let count = query.get("lines").and_then(|v| v.parse::<usize>().ok()).unwrap_or(200).clamp(1, 2000);
    Json(json!({"lines": super::super::logging::recent_lines(count)})).into_response()
}

/// `GET /api/studio/hf-readme?repo=owner/name`: the start of the model card as plain text.
pub(in crate::server) async fn hf_readme(Query(query): Query<HashMap<String, String>>) -> Response {
    let Some(repo) = query.get("repo").map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()) else {
        return api_error(StatusCode::BAD_REQUEST, "missing ?repo=owner/name query parameter");
    };
    match tokio::task::spawn_blocking(move || crate::hub::repository_readme(&repo)).await {
        Ok(Ok(text)) => Json(json!({"summary": crate::hub::readme_summary(&text, 600)})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::BAD_GATEWAY, &error),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Hardware Auto-Tune & Checkpoint Convert / Quantize (GGUF Export)
// ------------------------------------------------------------------------------------------------------------------------------

/// `POST /api/studio/models/autotune` with `{model?}`: computes optimal LoadOptions (`context`, `kv_cache_type`, `gpu_layers`,
/// `max_seqs`, `speculative`, `gpu_memory_utilization`) from live hardware memory and model inspection.
pub(in crate::server) async fn auto_tune_options(Json(body): Json<Value>) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or_default().trim().to_owned();
    let plan = tokio::task::spawn_blocking(move || {
        let devices = crate::devices::inventory();
        let gpus: Vec<_> = devices
            .iter()
            .filter(|d| !matches!(d.info.dev_type, crate::devices::DeviceType::Cpu))
            .collect();
        let best_gpu = gpus.iter().max_by_key(|d| d.info.total_memory_bytes);
        let free_vram_gb = best_gpu
            .map(|g| g.info.free_memory_bytes.max(g.info.total_memory_bytes / 2) as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(0.0);
        let total_vram_gb = best_gpu
            .map(|g| g.info.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(0.0);
        let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

        let inspected = if model.is_empty() {
            None
        } else {
            Some(crate::model_inspect::inspect(&model))
        };
        let model_gb = inspected
            .as_ref()
            .map(|i| i.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(4.0);
        let trained_ctx = inspected
            .as_ref()
            .and_then(|i| i.context_length)
            .map(|c| c as usize)
            .unwrap_or(32768)
            .clamp(2048, 131_072);
        let has_mtp = inspected.as_ref().and_then(|i| i.mtp).unwrap_or(false);
        let is_stateful = inspected
            .as_ref()
            .and_then(|i| i.architecture.as_deref())
            .is_some_and(|a| STATEFUL_ARCHITECTURES.contains(&a));

        let (device, gpu_layers, kv_cache_type, context, max_seqs, gpu_util, tp, reason) = if let Some(gpu) = best_gpu {
            let api_str = gpu.backend;
            let headroom = (free_vram_gb - model_gb).max(0.0);
            let is_wgpu = matches!(api_str, "vulkan" | "dx12" | "metal" | "opengl" | "gl");
            let kv = if is_wgpu {
                if headroom < 3.0 { "q8_0" } else { "f16" }
            } else if headroom < 2.0 {
                "q4_0"
            } else if headroom < 5.0 {
                "q8_0"
            } else {
                "f16"
            };
            let ctx_cap = if headroom >= 8.0 {
                trained_ctx.min(32768)
            } else if headroom >= 3.0 {
                trained_ctx.min(16384)
            } else if headroom >= 1.2 {
                trained_ctx.min(8192)
            } else {
                trained_ctx.min(4096)
            };
            let seqs = if headroom >= 6.0 { 4 } else if headroom >= 2.0 { 2 } else { 1 };
            let multi_gpu = gpus.iter().filter(|g| g.backend == gpu.backend).count();
            let tp_val = if multi_gpu > 1 && model_gb > free_vram_gb * 0.85 {
                Some(multi_gpu)
            } else {
                None
            };
            let ngl = if model_gb <= total_vram_gb * 0.92 || tp_val.is_some() {
                "all".to_owned()
            } else {
                "auto".to_owned()
            };
            let note = format!(
                "Matched {} ({:.1} GiB free VRAM) vs {:.1} GiB model -> {} KV cache, {} ctx, {} max seqs.",
                gpu.info.name, free_vram_gb, model_gb, kv, ctx_cap, seqs
            );
            (gpu.spec.clone(), ngl, kv.to_owned(), ctx_cap, seqs, Some("0.92"), tp_val, note)
        } else {
            let ctx_cap = trained_ctx.min(8192);
            let note = format!("CPU mode ({cpu_cores} cores) -> q8_0 KV cache, {ctx_cap} ctx, lookup speculation.");
            ("cpu".to_owned(), "0".to_owned(), "q8_0".to_owned(), ctx_cap, 2, None, None, note)
        };

        let speculative = if has_mtp && !is_stateful && best_gpu.is_some_and(|g| matches!(g.backend, "cuda" | "cpu")) {
            "mtp"
        } else if !is_stateful {
            "lookup"
        } else {
            "off"
        };

        json!({
            "options": {
                "device": device,
                "gpu_layers": gpu_layers,
                "kv_cache_type": kv_cache_type,
                "context": context,
                "max_seqs": max_seqs,
                "threads": if best_gpu.is_none() { Value::from(cpu_cores.max(1)) } else { Value::Null },
                "speculative": speculative,
                "gpu_memory_utilization": gpu_util,
                "tensor_parallel": tp,
            },
            "state_tier": false,
            "reason": reason,
        })
    })
    .await;

    match plan {
        Ok(v) => Json(v).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

#[derive(Clone, Debug, Default)]
struct ConvertJobState {
    running: bool,
    status: String,
    source: String,
    output: String,
    quant: String,
    bytes_written: u64,
    tensors: usize,
    architecture: String,
    error: Option<String>,
}

static CONVERT_JOB: std::sync::OnceLock<std::sync::Mutex<ConvertJobState>> = std::sync::OnceLock::new();

fn convert_state() -> &'static std::sync::Mutex<ConvertJobState> {
    CONVERT_JOB.get_or_init(|| {
        std::sync::Mutex::new(ConvertJobState {
            status: "idle".to_owned(),
            ..ConvertJobState::default()
        })
    })
}

fn convert_status_json(s: &ConvertJobState) -> Value {
    json!({
        "running": s.running,
        "status": s.status,
        "source": s.source,
        "output": s.output,
        "quant": s.quant,
        "bytes_written": s.bytes_written,
        "tensors": s.tensors,
        "architecture": s.architecture,
        "error": s.error,
    })
}

/// `GET /api/studio/models/convert/status`: current status of the async convert/quantize job.
pub(in crate::server) async fn convert_job_status() -> Response {
    let guard = convert_state().lock().unwrap_or_else(|e| e.into_inner());
    Json(convert_status_json(&guard)).into_response()
}

/// `POST /api/studio/models/convert`: converts an HF safetensors folder to GGUF and/or requantizes a GGUF file in pure Rust.
pub(in crate::server) async fn start_convert_job(Json(body): Json<Value>) -> Response {
    let source_raw = body.get("source").and_then(Value::as_str).unwrap_or_default().trim().to_owned();
    if source_raw.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "missing source model path or folder");
    }
    let output_raw = body.get("output").and_then(Value::as_str).unwrap_or_default().trim().to_owned();
    let quant_str = body.get("quant").and_then(Value::as_str).unwrap_or("q4_k_m").trim().to_ascii_lowercase();
    let outtype_str = body.get("outtype").and_then(Value::as_str).unwrap_or("f16").trim().to_ascii_lowercase();
    let spec_head_str = body.get("spec_head").and_then(Value::as_str).unwrap_or_default().trim().to_ascii_lowercase();
    let overwrite = body.get("overwrite").and_then(Value::as_bool).unwrap_or(true);

    let preset = if matches!(quant_str.as_str(), "" | "none" | "preserve" | "f16" | "f32") {
        None
    } else {
        match fllm_checkpoint::Preset::parse(&quant_str) {
            Some(p) => Some(p),
            None => return api_error(StatusCode::BAD_REQUEST, &format!("unknown quant preset `{quant_str}`. Supported: {}", fllm_checkpoint::Preset::NAMES)),
        }
    };
    let outtype = match outtype_str.as_str() {
        "preserve" => fllm_checkpoint::OutputDType::Preserve,
        "f32" => fllm_checkpoint::OutputDType::F32,
        _ => fllm_checkpoint::OutputDType::F16,
    };
    let spec_head = if spec_head_str.is_empty() || spec_head_str == "none" {
        None
    } else {
        match fllm_checkpoint::SpecHeadKind::parse(&spec_head_str) {
            Some(k) => Some(k),
            None => return api_error(StatusCode::BAD_REQUEST, "spec_head must be eagle, eagle3, or medusa"),
        }
    };

    let source_path = crate::hub::resolve(&source_raw, None, true).unwrap_or_else(|_| PathBuf::from(&source_raw));
    if !source_path.exists() {
        return api_error(StatusCode::BAD_REQUEST, &format!("source does not exist: {}", source_path.display()));
    }
    let default_stem = source_path
        .file_stem()
        .or_else(|| source_path.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_owned());
    let suffix = if preset.is_some() { quant_str.as_str() } else { outtype_str.as_str() };
    let models_root = crate::hub::saved_models_dir()
        .map(PathBuf::from)
        .unwrap_or_else(crate::hub::default_models_dir);
    let output_path = if output_raw.is_empty() {
        models_root.join(format!("{default_stem}-{suffix}.gguf"))
    } else {
        let p = PathBuf::from(&output_raw);
        if p.is_absolute() { p } else { models_root.join(p) }
    };
    if let Some(parent) = output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    {
        let mut guard = convert_state().lock().unwrap_or_else(|e| e.into_inner());
        if guard.running {
            return api_error(StatusCode::CONFLICT, "another conversion or quantization job is already running");
        }
        *guard = ConvertJobState {
            running: true,
            status: "running".to_owned(),
            source: source_path.display().to_string(),
            output: output_path.display().to_string(),
            quant: suffix.to_owned(),
            bytes_written: 0,
            tensors: 0,
            architecture: String::new(),
            error: None,
        };
    }

    let out_clone = output_path.clone();
    std::thread::Builder::new()
        .name("fllm-convert".into())
        .spawn(move || {
            let result: Result<(u64, usize, String), String> = (|| {
                let is_gguf = source_path.is_file()
                    && source_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
                if is_gguf {
                    let Some(p) = preset else {
                        return Err("choose a quantization preset (e.g. q4_k_m, q8_0) to requantize a GGUF file".into());
                    };
                    let rep = fllm_checkpoint::quantize_gguf(&source_path, &out_clone, p)
                        .map_err(|e| e.to_string())?;
                    Ok((rep.output_bytes, rep.tensors, "gguf".to_owned()))
                } else if let Some(p) = preset {
                    let stage = out_clone.with_extension("stage.gguf");
                    let opts = fllm_checkpoint::ConvertOptions {
                        output_dtype: outtype,
                        overwrite: true,
                        spec_head,
                    };
                    let conv = fllm_checkpoint::convert_checkpoint(&source_path, &stage, opts)
                        .map_err(|e| e.to_string())?;
                    let rep = fllm_checkpoint::quantize_gguf(&stage, &out_clone, p)
                        .map_err(|e| {
                            let _ = std::fs::remove_file(&stage);
                            e.to_string()
                        })?;
                    let _ = std::fs::remove_file(&stage);
                    Ok((rep.output_bytes, rep.tensors, conv.architecture))
                } else {
                    let opts = fllm_checkpoint::ConvertOptions {
                        output_dtype: outtype,
                        overwrite,
                        spec_head,
                    };
                    let conv = fllm_checkpoint::convert_checkpoint(&source_path, &out_clone, opts)
                        .map_err(|e| e.to_string())?;
                    Ok((conv.bytes_written, conv.tensors_written, conv.architecture))
                }
            })();

            let mut guard = convert_state().lock().unwrap_or_else(|e| e.into_inner());
            guard.running = false;
            match result {
                Ok((bytes, tensors, arch)) => {
                    guard.status = "done".to_owned();
                    guard.bytes_written = bytes;
                    guard.tensors = tensors;
                    guard.architecture = arch;
                    let _ = crate::hub::add_local_model(&out_clone.display().to_string());
                }
                Err(e) => {
                    guard.status = "error".to_owned();
                    guard.error = Some(e);
                }
            }
        })
        .ok();

    let guard = convert_state().lock().unwrap_or_else(|e| e.into_inner());
    Json(convert_status_json(&guard)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_options_are_checked_before_they_are_saved() {
        let ok = engine_changes(&json!({"output_cache": "off", "output_cache_mb": "128", "cache_scope": "tenant", "prefix_cache": false, "prefix_salt": " a ", "otel_endpoint": "http://127.0.0.1:4318"})).expect("valid");
        assert!(ok.contains(&("output_cache", Some(json!("off")))));
        assert!(ok.contains(&("output_cache_mb", Some(json!(128)))));
        assert!(ok.contains(&("prefix_cache", Some(json!(false)))));
        assert!(ok.contains(&("prefix_salt", Some(json!("a")))));
        assert!(engine_changes(&json!({"kv_ram_mb": "2048"})).unwrap().contains(&("kv_ram_mb", Some(json!(2048)))));
        assert!(engine_changes(&json!({"kv_ram_mb": 0})).unwrap().contains(&("kv_ram_mb", Some(json!(0)))), "0 switches the memory tier off");
        let states = engine_changes(&json!({"state_cache": false, "state_cache_mb": "512"})).unwrap();
        assert!(states.contains(&("state_cache", Some(json!(false)))) && states.contains(&("state_cache_mb", Some(json!(512)))));
        assert!(engine_changes(&json!({"state_cache_mb": 0})).is_err(), "a budget of nothing is not a budget: switch the cache off instead");
        // an empty text takes an option back to its default
        assert_eq!(engine_changes(&json!({"otel_endpoint": "", "prefix_salt": ""})).unwrap(), vec![("prefix_salt", None), ("otel_endpoint", None)]);
        for bad in [json!({"output_cache": "maybe"}), json!({"output_cache_mb": 0}), json!({"cache_scope": "x"}), json!({"otel_endpoint": "ftp://x"}), json!({"prefix_salt": "a
b"}), json!({"preemption": 3}), json!({"kv_ram_mb": -1}), json!({"kv_ram_mb": 5_000_000})] {
            assert!(engine_changes(&bad).is_err(), "{bad}");
        }
    }


    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn options_are_read_and_checked() {
        let ok = LoadOptions::from_json(&json!({"context": "8192", "gpu_layers": "all", "threads": 6, "kv_cache_type": "Q8_0", "max_seqs": "auto"})).unwrap();
        assert_eq!(ok, LoadOptions { context: Some(8192), gpu_layers: Some("all".into()), threads: Some(6), kv_cache_type: Some("q8_0".into()), max_seqs: None, device: None, npu_mode: None, ..LoadOptions::default() });
        assert!(LoadOptions::from_json(&json!({})).unwrap().is_automatic());
        assert!(LoadOptions::from_json(&json!({"context": "auto", "gpu_layers": "auto"})).unwrap().is_automatic());
        for bad in [json!({"context": 3}), json!({"context": "big"}), json!({"gpu_layers": -1}), json!({"threads": 0}), json!({"kv_cache_type": "q3_9"}), json!({"max_seqs": 1000})] {
            let error = LoadOptions::from_json(&bad).unwrap_err();
            assert!(error.ends_with('.'), "{error}");
        }
    }

    #[test]
    fn speculative_choices_become_server_flags() {
        let given = args(&["serve", "--model", "m.gguf", "--speculative-lookup", "4", "--draft-tokens", "3", "--port", "9000"]);
        let off = LoadOptions::from_json(&json!({"speculative": "off"})).unwrap();
        assert_eq!(off.apply(&given), args(&["serve", "--model", "m.gguf", "--port", "9000", "--speculative", "off"]));
        let lookup = LoadOptions::from_json(&json!({"speculative": "Lookup", "speculative_tokens": "8"})).unwrap();
        assert_eq!(lookup.apply(&args(&["serve"])), args(&["serve", "--speculative", "ngram", "--num-speculative-tokens", "8"]));
        let suffix = LoadOptions::from_json(&json!({"speculative": "suffix"})).unwrap();
        assert_eq!(suffix.apply(&args(&["serve"])), args(&["serve", "--speculative", "suffix", "--num-speculative-tokens", "6"]));
        let suffix_tokens = LoadOptions::from_json(&json!({"speculative": "Suffix", "speculative_tokens": 3})).unwrap();
        assert!(suffix_tokens.apply(&args(&["serve"])).ends_with(&args(&["--num-speculative-tokens", "3"])));
        let default_tokens = LoadOptions::from_json(&json!({"speculative": "lookup"})).unwrap();
        assert!(default_tokens.apply(&args(&["serve"])).ends_with(&args(&["--num-speculative-tokens", "5"])));
        let draft = LoadOptions::from_json(&json!({"speculative": "draft", "draft_model": "/models/small.gguf", "speculative_tokens": 4})).unwrap();
        assert_eq!(draft.apply(&given), args(&["serve", "--model", "m.gguf", "--port", "9000", "--speculative", "draft", "--speculative-model", "/models/small.gguf", "--num-speculative-tokens", "4"]));
        let mtp = LoadOptions::from_json(&json!({"speculative": "mtp", "speculative_tokens": 4, "draft_model": "x.gguf"})).unwrap();
        assert_eq!((mtp.speculative_tokens, mtp.draft_model.as_deref()), (None, None));
        assert_eq!(mtp.apply(&args(&["serve"])), args(&["serve", "--speculative", "mtp"]));
        // not chosen: the start flags of the server stay
        let none = LoadOptions::from_json(&json!({"speculative": "auto", "context": 4096})).unwrap();
        assert_eq!(none.apply(&given)[..given.len()], given[..]);
        // saved choices come back as they were
        let again = LoadOptions::from_json(&draft.to_json()).unwrap();
        assert_eq!(again, draft);
        assert_eq!(draft.to_json()["speculative"], "draft");
    }

    #[test]
    fn impossible_speculative_choices_are_turned_down() {
        for bad in [json!({"speculative": "turbo"}), json!({"speculative": "draft"}), json!({"speculative": "draft", "draft_model": "  "}), json!({"speculative": "lookup", "speculative_tokens": 99})] {
            let error = LoadOptions::from_json(&bad).unwrap_err();
            assert!(error.ends_with('.'), "{error}");
        }
        let mtp = LoadOptions::from_json(&json!({"speculative": "mtp"})).unwrap();
        assert!(mtp.check_with_device("auto").is_ok() && mtp.check_with_device("cpu").is_ok() && mtp.check_with_device("cuda").is_ok());
        assert!(mtp.check_with_device("vulkan").unwrap_err().contains("CUDA"));
        let on_vulkan = LoadOptions { device: Some("vulkan:1".into()), ..mtp.clone() };
        assert!(on_vulkan.check_with_device("cpu").is_err());
        let lookup = LoadOptions::from_json(&json!({"speculative": "lookup"})).unwrap();
        assert!(lookup.check_with_device("vulkan").is_ok());
    }

    #[test]
    fn the_active_speculative_mode_is_read_from_the_start_flags() {
        let mode = |list: &[&str]| active_options_json(&args(list))["speculative"].clone();
        assert_eq!(mode(&["serve"]), "auto");
        assert_eq!(mode(&["serve", "--speculative", "ngram"]), "lookup");
        assert_eq!(mode(&["serve", "--speculative=5"]), "lookup");
        assert_eq!(mode(&["serve", "--speculative-lookup", "4"]), "lookup");
        assert_eq!(mode(&["serve", "--draft-model", "d.gguf"]), "draft");
        assert_eq!(mode(&["serve", "--speculative", "mtp"]), "mtp");
        assert_eq!(mode(&["serve", "--speculative", "off"]), "off");
        assert_eq!(mode(&["serve", "--speculative", "suffix"]), "suffix");
    }

    #[test]
    fn the_npu_mode_is_passed_only_to_an_npu() {
        let all = LoadOptions::from_json(&json!({"device": "npu", "npu_mode": "all"})).unwrap();
        assert_eq!(all.npu_mode.as_deref(), Some("all"));
        assert_eq!(all.apply(&args(&["serve", "--model", "m.gguf"])), args(&["serve", "--model", "m.gguf", "--device", "npu", "--npu-mode", "all"]));
        // a stale mode does not travel to another device, and the default is no flag
        let other = LoadOptions::from_json(&json!({"device": "cpu", "npu_mode": "all"})).unwrap();
        assert!(!other.apply(&args(&["serve"])).contains(&"--npu-mode".to_owned()));
        let prompt = LoadOptions::from_json(&json!({"device": "npu", "npu_mode": "prompt"})).unwrap();
        assert_eq!(prompt.npu_mode, None);
        assert!(LoadOptions::from_json(&json!({"npu_mode": "everything"})).is_err());
        assert_eq!(all.to_json()["npu_mode"], "all");
    }

    #[test]
    fn the_device_option_replaces_the_start_flag() {
        let npu = LoadOptions::from_json(&json!({"device": "NPU"})).unwrap();
        assert_eq!(npu.device.as_deref(), Some("npu"));
        assert!(npu.wants_npu() && !npu.is_automatic());
        assert!(LoadOptions::from_json(&json!({"device": "npu:0"})).unwrap().wants_npu());
        assert!(!LoadOptions::from_json(&json!({"device": "vulkan:1"})).unwrap().wants_npu());
        assert!(!LoadOptions::from_json(&json!({"device": ""})).unwrap().wants_npu());
        for bad in [json!({"device": "npu:x"}), json!({"device": "cpu; rm -rf"}), json!({"device": "--ctx"})] {
            assert!(LoadOptions::from_json(&bad).is_err(), "{bad}");
        }
        let given = args(&["serve", "--device", "cuda:0", "--model", "m.gguf"]);
        assert_eq!(npu.apply(&given), args(&["serve", "--model", "m.gguf", "--device", "npu"]));
        // `auto` removes the flag, no device in the options keeps it
        let auto = LoadOptions::from_json(&json!({"device": "auto"})).unwrap();
        assert_eq!(auto.apply(&given), args(&["serve", "--model", "m.gguf"]));
        let keep = LoadOptions { context: Some(4096), ..LoadOptions::default() };
        assert_eq!(keep.apply(&given), args(&["serve", "--device", "cuda:0", "--model", "m.gguf", "--ctx", "4096"]));
        // the device of the options decides which combinations are refused
        let layers = LoadOptions { gpu_layers: Some("20".into()), device: Some("cpu".into()), ..LoadOptions::default() };
        assert!(layers.check_with_device("vulkan").is_err());
        assert_eq!(npu.to_json()["device"], "npu");
    }

    #[test]
    fn impossible_combinations_are_refused() {
        let q4 = LoadOptions { kv_cache_type: Some("q4_0".into()), ..LoadOptions::default() };
        assert!(q4.check_with_device("vulkan").is_err());
        assert!(q4.check_with_device("auto").is_ok());
        assert!(q4.check_with_device("cuda").is_ok());
        let q8 = LoadOptions { kv_cache_type: Some("q8_0".into()), ..LoadOptions::default() };
        assert!(q8.check_with_device("metal").is_ok());
        let layers = LoadOptions { gpu_layers: Some("20".into()), ..LoadOptions::default() };
        assert!(layers.check_with_device("cpu").is_err());
        assert!(layers.check_with_device("vulkan").is_ok());
        assert!(LoadOptions { gpu_layers: Some("0".into()), ..LoadOptions::default() }.check_with_device("cpu").is_ok());
    }

    #[test]
    fn options_replace_the_start_flags_of_the_server() {
        let given = args(&["serve", "--port", "9000", "--ctx", "4096", "--threads=3", "-ctk", "q8_0", "--max-seqs", "4", "--model", "m.gguf"]);
        let options = LoadOptions { context: Some(16384), gpu_layers: Some("all".into()), kv_cache_type: Some("f16".into()), ..LoadOptions::default() };
        assert_eq!(
            options.apply(&given),
            args(&["serve", "--port", "9000", "--model", "m.gguf", "--ctx", "16384", "--gpu-layers", "9999", "--kv-cache-type", "f16"])
        );
        // all automatic: the flags are gone and the server decides
        assert_eq!(LoadOptions::default().apply(&given), args(&["serve", "--port", "9000", "--model", "m.gguf"]));
    }

    #[test]
    fn the_loaded_model_card_shows_what_the_server_runs_with() {
        let active = active_options_json(&args(&["serve", "--ctx=8192", "-ngl", "20", "--cache-type-k", "q8_0", "--device", "VULKAN:1"]));
        assert_eq!(active["context"], "8192");
        assert_eq!(active["gpu_layers"], "20");
        assert_eq!(active["threads"], "auto");
        assert_eq!(active["kv_cache_type"], "q8_0");
        assert_eq!(active["max_seqs"], "auto");
        assert_eq!(active["device"], "vulkan:1");
        assert_eq!(device_of(&args(&["serve"])), "auto");
    }

    #[test]
    fn unloading_keeps_the_options_but_not_the_model() {
        let out = unload_args(&args(&["studio", "--no-open", "--model", "m.gguf", "--port", "9000", "--model-name=x", "--ctx", "8192"]));
        assert_eq!(out, args(&["serve", "--port", "9000", "--ctx", "8192"]));
        assert_eq!(unload_args(&args(&["serve", "-m", "a.gguf"])), args(&["serve"]));
    }

    #[test]
    fn idle_time_decides_the_unload() {
        assert!(!idle_due(0, Duration::from_secs(100_000)));
        assert!(!idle_due(10, Duration::from_secs(599)));
        assert!(idle_due(10, Duration::from_secs(600)));
    }

    #[test]
    fn the_file_dialog_commands_fit_each_system() {
        let windows = pick_commands("gguf", "windows");
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].program, "powershell");
        assert!(windows[0].args.contains(&"-STA".to_owned()));
        assert!(windows[0].args.last().unwrap().contains("OpenFileDialog") && windows[0].args.last().unwrap().contains("*.gguf"));
        assert!(pick_commands("folder", "windows")[0].args.last().unwrap().contains("FolderBrowserDialog"));
        let mac = pick_commands("gguf", "macos");
        assert_eq!((mac[0].program, mac[0].args[0].as_str()), ("osascript", "-e"));
        assert!(mac[0].args[1].contains("choose file") && pick_commands("folder", "macos")[0].args[1].contains("choose folder"));
        let linux: Vec<&str> = pick_commands("folder", "linux").iter().map(|c| c.program).collect();
        assert_eq!(linux, ["zenity", "kdialog"]);
        assert!(pick_commands("folder", "linux")[0].args.contains(&"--directory".to_owned()));
        assert!(pick_commands("gguf", "linux")[0].args.iter().any(|a| a.contains("*.gguf")));
        // kind "file" asks for any file with a JSON filter, not for a model or a folder
        assert!(pick_commands("file", "windows")[0].args.last().unwrap().contains("*.json"));
        assert!(pick_commands("file", "windows")[0].args.last().unwrap().contains("Choose a file"));
        assert!(pick_commands("file", "macos")[0].args[1].contains("Choose a file"));
        assert!(!pick_commands("file", "macos")[0].args[1].contains("of type"));
        assert!(pick_commands("file", "linux")[0].args.iter().any(|a| a.contains("*.json")));
        assert!(pick_commands("file", "linux")[0].args.contains(&"--title=Choose a file".to_owned()));
    }

    #[test]
    fn the_text_of_a_picked_file_is_read_with_a_bound() {
        // named by label and pid (a clock alone collides between tests of one binary)
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let path = |suffix: &str| dir.join(format!("fllm-picked-{pid}-{suffix}.json"));
        let ok = path("ok");
        std::fs::write(&ok, "{\"format\":\"fllm-assistant\"}").unwrap();
        assert_eq!(read_picked(ok.to_str().unwrap()).unwrap(), "{\"format\":\"fllm-assistant\"}");
        assert!(read_picked("/does/not/exist-fllm.json").is_err());
        let big = path("big");
        std::fs::write(&big, vec![b'x'; PICKED_MAX + 1]).unwrap();
        let err = read_picked(big.to_str().unwrap()).unwrap_err();
        assert!(err.contains("too large"), "{err}");
        let raw = path("raw");
        std::fs::write(&raw, [0xffu8, 0xfe, 0xfd]).unwrap();
        let err = read_picked(raw.to_str().unwrap()).unwrap_err();
        assert!(err.contains("UTF-8"), "{err}");
        for p in [ok, big, raw] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn the_answer_of_a_dialog_is_read() {
        assert_eq!(pick_outcome(true, "/home/me/m.gguf\n", ""), Ok(Some("/home/me/m.gguf".into())));
        assert_eq!(pick_outcome(true, "C:\\Models\\m.gguf", ""), Ok(Some("C:\\Models\\m.gguf".into())));
        assert_eq!(pick_outcome(true, "", ""), Ok(None));
        assert_eq!(pick_outcome(false, "", ""), Ok(None), "zenity closed");
        assert_eq!(pick_outcome(false, "", "execution error: User canceled. (-128)"), Ok(None));
        assert!(pick_outcome(false, "", "no display").is_err());
    }

    #[test]
    fn time_left_follows_the_speed() {
        assert_eq!(eta_seconds(0, 100_000_000, 10.0), Some(10));
        assert_eq!(eta_seconds(100, 100, 10.0), None);
        assert_eq!(eta_seconds(0, 100, 0.0), None);
    }

    #[test]
    fn the_models_folder_must_be_a_writable_absolute_folder() {
        assert!(validate_models_dir("relative/dir").is_err());
        let base = std::env::temp_dir().join(format!("fllm-models-dir-{}", std::process::id()));
        let wanted = base.join("nested");
        let path = validate_models_dir(&format!("\"{}\"", wanted.display())).unwrap();
        assert!(path.is_dir());
        let file = base.join("file.txt");
        std::fs::write(&file, b"x").unwrap();
        assert!(validate_models_dir(&file.display().to_string()).is_err());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn the_queue_runs_one_download_and_keeps_the_others_waiting() {
        // entries are added directly: a real download needs the network
        let entry = |id: u64, state: &'static str| Download { id, model: format!("m{id}"), quant: None, state, attempt: 0, message: String::new(), path: String::new(), reference: String::new() };
        {
            let mut list = queue();
            list.clear();
            list.extend([entry(9001, "running"), entry(9002, "queued"), entry(9003, "queued")]);
        }
        assert_eq!(apply_action(9002, "pause"), Ok(true));
        assert_eq!(queue().iter().find(|d| d.id == 9002).unwrap().state, "paused");
        assert_eq!(apply_action(9003, "cancel"), Ok(true));
        assert!(queue().iter().all(|d| d.id != 9003));
        assert_eq!(apply_action(9001, "pause"), Ok(true));
        assert_eq!(crate::hub::download_stop(), crate::hub::STOP_PAUSE);
        assert_eq!(apply_action(9001, "cancel"), Ok(true));
        assert_eq!(crate::hub::download_stop(), crate::hub::STOP_CANCEL);
        crate::hub::set_download_stop(crate::hub::STOP_NONE);
        assert_eq!(apply_action(404, "pause"), Ok(false));
        assert!(apply_action(9001, "explode").is_err());
        queue().clear();
    }

    #[test]
    fn unload_args_strips_model_dependent_flags() {
        let args = unload_args(&[
            "studio".into(),
            "--model".into(),
            "m.gguf".into(),
            "--lora".into(),
            "a.gguf".into(),
            "--speculative=draft".into(),
            "--draft-model".into(),
            "d.gguf".into(),
            "--direct".into(),
            "--no-direct-load".into(),
            "--port".into(),
            "9000".into(),
            "--ctx".into(),
            "8192".into(),
        ]);
        assert_eq!(args, vec!["serve", "--port", "9000", "--ctx", "8192"]);
    }
}
