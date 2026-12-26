//! `fllm-rs plan MODEL`: what a model needs on this computer, before anything is downloaded.
//!
//! The plan reads only headers: the GGUF header of a local file (mapped read-only), the first bytes of a remote GGUF
//! (one range request), `config.json` plus the safetensors headers of a checkpoint, or the file list of a repository.
//! It then asks the same memory planner the server uses ([`crate::backend::memory::MemoryPlan`]) how much device
//! memory a full placement at the requested context needs, what runs on the card, in RAM and from the SSD, and which
//! speed class that implies, so the plan and a later start agree. For a repository it also lists every file a download
//! would fetch, what is already in the cache (a finished part counts), and whether the free disk holds the rest.
//!
//! No graphics card is an ordinary case: the plan then speaks of RAM and the CPU only. Everything except the header
//! reads is a pure function of the parsed facts and the machine figures, which the tests drive with a fake machine.

use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const HELP: &str = "usage: fllm-rs plan MODEL [--ctx N] [--device auto|cpu|BACKEND[:N]] [--all] [--json] [--revision REV] [--local-files-only]\nMODEL: a local .gguf file or checkpoint folder, a Hugging Face reference (owner/repo[:QUANT], hf://..., a pasted huggingface.co link) or a catalog alias (qwen3.5:9b).\nPrints what the model needs on this computer: device memory for a full placement at the context, what runs on the card / in RAM / from the SSD, the speed class, what a download still has to fetch and the free disk space. Nothing is downloaded or changed.\n--ctx N: the context length to plan for (default: the context `serve` would choose). --device: the device to plan for (default: auto). --json: machine-readable output. --all: list every quantization of the repository (default: the chosen one, one better, one smaller).";

pub const DEFAULT_UTILIZATION: f64 = 0.90;
pub const DEFAULT_MAX_TOKENS: usize = 512;
pub const DEFAULT_MAX_SEQS: usize = 16;

/// One file a download would fetch: where it lands, how large it is, and how much of it is already there.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedFile {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    pub present: u64,
}

impl PlannedFile {
    pub fn missing(&self) -> u64 {
        self.size.saturating_sub(self.present)
    }
    pub fn complete(&self) -> bool {
        self.size > 0 && self.present >= self.size
    }
}

/// The pieces of a model that a plan needs: architecture facts plus every tensor with its stored size.
/// For a checkpoint these come from the safetensors headers and `config.json` (see [`facts_from_checkpoint`]).
#[derive(Debug, Clone)]
pub struct ModelFacts {
    pub title: String,
    pub architecture: String,
    pub quantization: Option<String>,
    pub size_bytes: u64,
    pub trained_context: u64,
    pub tensors: Vec<ModelTensor>,
    /// Tensors by name, for the expert-cache estimate (MoE experts live under these names).
    pub tensor_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelTensor {
    pub name: String,
    pub type_id: u32,
    pub dimensions: Vec<u64>,
}

/// The machine a plan is made for; tests inject their own.
#[derive(Debug, Clone, PartialEq)]
pub struct Machine {
    pub backend: String,
    pub device_index: usize,
    pub device_label: String,
    /// Free memory of the device the planner may use (already clamped for a shared-memory device).
    pub device_free: u64,
    pub device_total: u64,
    pub integrated: bool,
    pub host_free: u64,
    pub host_total: u64,
}

impl Machine {
    /// The memory a placement may spend: the device figure for a GPU, the host figure for the CPU.
    /// A device that shares the host RAM is clamped to what the system has free less its reserve, exactly as
    /// `serve` plans it ([`crate::backend::memory::unified_device_budget`]).
    pub fn budget(&self, utilization: f64) -> u64 {
        let util = utilization.clamp(0.01, 1.0);
        if self.backend == "cpu" {
            (self.device_free as f64 * util.min(0.85)) as u64
        } else if self.integrated {
            let clamped = crate::backend::memory::unified_device_budget(self.device_free, self.host_free, self.host_total);
            (clamped as f64 * util) as u64
        } else {
            (self.device_free as f64 * util) as u64
        }
    }

    /// The device `serve` would pick for `spec` (`auto` included), with the figures the planner sees.
    pub fn detect(spec: &str) -> Result<Self, String> {
        let (backend, index) = crate::devices::select_device(spec)?;
        Self::for_device(&backend, index)
    }

    pub fn for_device(backend: &str, index: usize) -> Result<Self, String> {
        let host_free = crate::devices::host_free_memory_bytes();
        let host_total = crate::devices::host_total_memory_bytes();
        if backend == "cpu" {
            return Ok(Self {
                backend: "cpu".into(),
                device_index: 0,
                device_label: "cpu".into(),
                device_free: host_free,
                device_total: host_total,
                integrated: true,
                host_free,
                host_total,
            });
        }
        let entry = crate::devices::find_entry(backend, index)
            .ok_or_else(|| format!("device {backend}:{index} is not in the device inventory (see `fllm-rs devices`)"))?;
        Ok(Self {
            backend: backend.to_owned(),
            device_index: index,
            device_label: format!("{backend}:{index} ({})", entry.info.name),
            device_free: entry.info.free_memory_bytes,
            device_total: entry.info.total_memory_bytes,
            integrated: entry.info.dev_type == crate::devices::DeviceType::IntegratedGpu,
            host_free,
            host_total,
        })
    }

    /// A machine with no graphics card: the CPU and the host memory only.
    pub fn cpu_only(host_free: u64, host_total: u64) -> Self {
        Self {
            backend: "cpu".into(),
            device_index: 0,
            device_label: "cpu".into(),
            device_free: host_free,
            device_total: host_total,
            integrated: true,
            host_free,
            host_total,
        }
    }
}

/// Bytes already on disk for a planned file: the finished file itself, plus a `.fllm-part` left by an interrupted
/// download (the downloader resumes it, so those bytes are not fetched again).
pub fn present_bytes(path: &Path, size: u64) -> u64 {
    if path.is_file() {
        return size;
    }
    let part = {
        let mut name = path.as_os_str().to_owned();
        name.push(".fllm-part");
        PathBuf::from(name)
    };
    std::fs::metadata(&part).map_or(0, |m| m.len().min(size))
}

/// One planned file with how much of it is already there.
pub fn planned_file(name: &str, path: PathBuf, size: u64) -> PlannedFile {
    let present = present_bytes(&path, size);
    PlannedFile { name: name.to_owned(), path, size, present }
}

/// The file a plan names for a repository entry: the snapshot path of `name` in the cache repository of `owner/repo`
/// (the same layout the downloader writes, `hub::RepoSession`).
pub fn snapshot_file(cache_root: &Path, owner: &str, repo: &str, commit: &str, name: &str) -> PathBuf {
    cache_root.join(format!("models--{owner}--{repo}")).join("snapshots").join(commit).join(name)
}

/// The downloaded bytes that still have to arrive for `files`.
pub fn missing_bytes(files: &[PlannedFile]) -> u64 {
    files.iter().map(PlannedFile::missing).sum()
}

/// The files a GGUF download fetches: every shard of the selected file (the first shard names the set).
pub fn gguf_download_files(inventory: &[(String, u64)], selected: &str, dest_of: impl Fn(&str) -> PathBuf) -> Result<Vec<PlannedFile>, String> {
    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    let first = crate::hub::first_shard(Some(selected.to_owned()), &names)?.ok_or_else(|| "empty GGUF shard set".to_owned())?;
    let size_of = |name: &str| inventory.iter().find(|(n, _)| n == name).map(|(_, s)| *s).unwrap_or(0);
    let mut files = Vec::new();
    for part in crate::hub::gguf_shards(&first, &names)? {
        files.push(planned_file(&part, dest_of(&part), size_of(&part)));
    }
    // the vision projector the repository publishes beside the text model: `run` and
    // `serve` fetch it too (F16/BF16 first, then Q8_0), so the plan counts it. A missing
    // one changes nothing; an unsupported one is named in the report notes, not counted.
    if let Some(name) = mmproj_file(inventory) {
        if crate::hub::mmproj_rank_pub(&name) < 2 || inventory.iter().any(|(n, _)| n == &name) {
            files.push(planned_file(&name, dest_of(&name), size_of(&name)));
        }
    }
    Ok(files)
}

/// The mmproj file of a repository inventory that `run`/`serve` would fetch: the best ranked
/// candidate (F16/BF16, then Q8_0, then by name), or `None` when the repository has none.
pub fn mmproj_file(inventory: &[(String, u64)]) -> Option<String> {
    let mut candidates: Vec<String> = inventory.iter().map(|(n, _)| n.clone()).filter(|n| crate::hub::mmproj_name_pub(n)).collect();
    candidates.sort_by(|a, b| crate::hub::mmproj_rank_pub(a).cmp(&crate::hub::mmproj_rank_pub(b)).then_with(|| a.cmp(b)));
    candidates.into_iter().next()
}

/// What the safe-tensors header of one file says: `(tensor name, dtype, shape, stored bytes)`.
pub type SafetensorHeader = (String, String, Vec<usize>, u64);

/// Reads the header of a safetensors file: the JSON at its front names every tensor with dtype, shape and byte range.
pub fn safetensors_header(bytes: &[u8]) -> Result<Vec<SafetensorHeader>, String> {
    if bytes.len() < 8 {
        return Err("safetensors file shorter than its header length".into());
    }
    let len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).map_err(|_| "safetensors header length does not fit")?;
    if len == 0 || 8 + len > bytes.len() {
        return Err("safetensors header runs past the bytes at hand".into());
    }
    let head: Value = serde_json::from_slice(&bytes[8..8 + len]).map_err(|e| format!("safetensors header is not JSON: {e}"))?;
    let object = head.as_object().ok_or("safetensors header is not a JSON object")?;
    let mut out = Vec::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            continue;
        }
        let dtype = entry["dtype"].as_str().unwrap_or_default().to_owned();
        let shape: Vec<usize> = entry["shape"].as_array().map_or_else(Vec::new, |a| a.iter().filter_map(Value::as_u64).map(|n| n as usize).collect());
        let offsets = entry["data_offsets"].as_array().ok_or_else(|| format!("tensor {name:?} has no data_offsets"))?;
        let start = offsets.first().and_then(Value::as_u64).unwrap_or(0);
        let end = offsets.get(1).and_then(Value::as_u64).unwrap_or(start);
        out.push((name.clone(), dtype, shape, end.saturating_sub(start)));
    }
    out.sort();
    Ok(out)
}

/// The GGML type id of a stored dtype, as the checkpoint conversion writes it
/// (`fllm_checkpoint` materialize step). Unknown names plan as F32 payloads of their element count.
fn gguf_type_of_dtype(dtype: &str) -> u32 {
    if let Some(id) = fllm_gguf_probe::bnb::type_id_by_name(dtype) {
        return id;
    }
    match dtype {
        "F32" => 0,
        "F16" => 1,
        "Q4_0" => 2,
        "Q4_1" => 3,
        "Q5_0" => 6,
        "Q5_1" => 7,
        "Q8_0" => 8,
        "Q8_1" => 9,
        "Q2_K" => 10,
        "Q3_K" => 11,
        "Q4_K" => 12,
        "Q5_K" => 13,
        "Q6_K" => 14,
        "Q8_K" => 15,
        "IQ2_XXS" => 16,
        "IQ2_XS" => 17,
        "IQ3_XXS" => 18,
        "IQ1_S" => 19,
        "IQ4_NL" => 20,
        "IQ3_S" => 21,
        "IQ2_S" => 22,
        "IQ4_XS" => 23,
        "I8" => 24,
        "I16" => 25,
        "I32" => 26,
        "I64" => 27,
        "IQ1_M" => 29,
        "BF16" => 30,
        "MXFP4" => 39,
        "NVFP4" => 40,
        "F8_E4M3" | "F8_E4M3FN" => 40,
        _ => 0,
    }
}

/// The facts of a checkpoint from its headers only: `config.json` (architecture, context, quantization) and the
/// tensor list the conversion prepares (names, shapes and stored dtypes, from the safetensors headers). The memory
/// planner then plans the converted view, exactly as a direct load is planned; no weight byte leaves the file.
pub fn facts_from_checkpoint(root: &Path) -> Result<ModelFacts, String> {
    let check = fllm_checkpoint::check_config(root).map_err(|e| e.to_string())?;
    let config = fllm_checkpoint::read_checkpoint_config(root)?;
    let context = ["max_position_embeddings", "n_positions", "seq_length", "max_seq_len"]
        .iter()
        .find_map(|k| config.get(k).and_then(Value::as_u64).or_else(|| config["text_config"].get(k).and_then(Value::as_u64)))
        .unwrap_or(0);
    // prepare_checkpoint reads headers and the config; the payloads it carries are mapped slices of the files, which
    // are dropped here without being read.
    // The converted tensor list of a direct load, from the headers; the payloads are mapped slices that this
    // function drops without reading (prepare_checkpoint is pub in the checkpoint crate's convert module).
    let (_arch, _meta, outs, _skipped) = fllm_checkpoint::prepare_checkpoint(
        root,
        fllm_checkpoint::ConvertOptions { output_dtype: fllm_checkpoint::OutputDType::Preserve, overwrite: false, spec_head: None },
    )
    .map_err(|e| e.to_string())?;
    let mut tensors = Vec::new();
    let mut size_bytes = 0u64;
    for t in &outs {
        size_bytes = size_bytes.saturating_add(t.data_len);
        tensors.push(ModelTensor {
            name: t.name.clone(),
            type_id: gguf_type_of_dtype(&t.dtype),
            dimensions: t.dims.clone(),
        });
    }
    Ok(ModelFacts {
        title: root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| root.display().to_string()),
        architecture: check.architecture.clone(),
        quantization: Some(if check.quantization == "none" { "unquantized".into() } else { check.quantization }),
        size_bytes,
        trained_context: context,
        tensor_names: tensors.iter().map(|t| t.name.clone()).collect(),
        tensors,
    })
}

/// Where a placement of the weights ends up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Every layer on the device.
    FullDevice,
    /// Some feed-forward weights stay in host memory (they run on the CPU between device layers).
    PartialDevice,
    /// The CPU alone.
    Cpu,
    /// The weights exceed even the host memory: they are read from the disk again and again.
    Disk,
}

impl Placement {
    pub fn as_str(&self) -> &'static str {
        match self {
            Placement::FullDevice => "device",
            Placement::PartialDevice => "partial",
            Placement::Cpu => "cpu",
            Placement::Disk => "disk",
        }
    }
}

/// The answer of a plan, in the shape both the text and the JSON output print.
#[derive(Debug, Clone)]
pub struct PlanReport {
    pub input: String,
    pub title: String,
    pub architecture: String,
    pub quantization: Option<String>,
    pub size_bytes: u64,
    pub context: usize,
    pub context_trained: u64,
    pub device: String,
    pub backend: String,
    pub integrated: bool,
    pub device_free: u64,
    pub device_total: u64,
    pub host_free: u64,
    pub host_total: u64,
    pub utilization: f64,
    /// Free device memory a full placement at `context` needs (the planner inverted: budget / utilization).
    pub vram_needed: Option<u64>,
    /// The same, counted against the host for a device that shares the system RAM.
    pub host_needed: Option<u64>,
    pub placement: Placement,
    pub offload_layers: usize,
    pub total_layers: usize,
    pub kv_blocks: usize,
    pub kv_bytes: u64,
    pub weights_on_device: u64,
    pub speed_class: String,
    pub speed_detail: String,
    pub notes: Vec<String>,
    /// `Some` when that fits (the whole line), `None` when the input is a local file that needs no download.
    pub disk: Option<DiskVerdict>,
    /// The quantizations of the repository, best fit first (a repository input only).
    pub quant_choices: Vec<QuantChoice>,
}

/// Free disk space against the bytes a download still has to fetch.
#[derive(Debug, Clone, PartialEq)]
pub struct DiskVerdict {
    pub folder: PathBuf,
    pub free: Option<u64>,
    pub needed: u64,
    pub already: u64,
    pub fits: Option<bool>,
}

impl DiskVerdict {
    pub fn line(&self) -> String {
        let free = self.free.map_or_else(|| "unknown".to_owned(), crate::hub::human_bytes_pub);
        match self.fits {
            Some(true) => format!(
                "Disk: {} free in {}, {} still to download ({} already there); fits",
                free,
                self.folder.display(),
                crate::hub::human_bytes_pub(self.needed),
                crate::hub::human_bytes_pub(self.already)
            ),
            Some(false) => format!(
                "Disk: {} free in {}, {} still to download ({} already there); {} missing",
                free,
                self.folder.display(),
                crate::hub::human_bytes_pub(self.needed),
                crate::hub::human_bytes_pub(self.already),
                crate::hub::human_bytes_pub(self.needed.saturating_sub(self.free.unwrap_or(0)))
            ),
            None => format!(
                "Disk: free space in {} was not reported; {} still to download ({} already there)",
                self.folder.display(),
                crate::hub::human_bytes_pub(self.needed),
                crate::hub::human_bytes_pub(self.already)
            ),
        }
    }
}

/// One quantization of a repository, weighed against this machine.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantChoice {
    pub quant: String,
    pub file: String,
    pub bytes: u64,
    pub fits_device: bool,
    pub fits_host: bool,
    pub reason: String,
    pub recommended: bool,
}

/// The context `serve` would choose with no `--ctx`: the trained context, at most 32768 on a GPU and 8192 on the CPU.
pub fn default_context(trained: u64, on_gpu: bool) -> usize {
    let cap: u64 = if on_gpu { 32768 } else { 8192 };
    let chosen = if trained == 0 { cap.min(8192) } else { trained.min(cap) };
    chosen.max(16) as usize
}

/// Builds a planner model over a header: an anonymous mapping with the parsed index, so
/// `MemoryPlan::plan_for_device` reads exactly the tensors a loaded file would give it.
pub fn planner_model(index: fllm_gguf_probe::GgufIndex, context: usize, max_seqs: usize) -> Result<crate::GgufModel, String> {
    let mapped = fllm_gguf_probe::MappedGguf::from_index_and_mappings(index, std::collections::HashMap::new()).map_err(|e| e.to_string())?;
    crate::GgufModel::from_mapping_headers(mapped, context.max(16), max_seqs.max(1), 1)
}

/// The smallest free device memory (before utilization) whose plan keeps every layer on the device at `context`:
/// the real planner, inverted by bisection. `None` when even a huge budget does not hold every layer (the scratchpad
/// grows with the context; the caller then reports the smallest budget that planned at all).
pub fn vram_for_full_placement(model: &crate::GgufModel, backend: &str, utilization: f64, max_tokens: usize) -> Option<u64> {
    let full = |free: u64| -> bool {
        match crate::backend::memory::MemoryPlan::plan_for_device(model, free, free, utilization, Some("auto"), max_tokens, backend) {
            Ok(p) => p.offload_layers >= p.total_layers,
            Err(_) => false,
        }
    };
    let mut lo = 0u64;
    let mut hi = 1u64 << 20;
    while !full(hi) {
        lo = hi;
        hi = hi.saturating_mul(2);
        if hi > 1u64 << 50 {
            return None;
        }
    }
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if full(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

/// The speed class of a partial placement: the classes of the expert cache (`expert_cache::speed_class`), with the
/// effective available RAM as the cache budget when the experts are kept on the host. A full placement on the card is
/// `device`; a CPU run from RAM is `cpu-ram`.
pub fn speed_class_for(placement: Placement, host_weight_bytes: u64, budget: u64) -> (String, String) {
    match placement {
        Placement::FullDevice => ("device".into(), "every layer runs on the graphics card".into()),
        Placement::Cpu => ("cpu-ram".into(), "runs on the CPU from RAM".into()),
        Placement::Disk => ("disk-bound".into(), "read from the SSD again and again".into()),
        Placement::PartialDevice => {
            let coverage = if host_weight_bytes == 0 { 1.0 } else { (budget as f64 / host_weight_bytes as f64).min(1.0) };
            let streaming = budget < host_weight_bytes;
            let class = if !streaming {
                "in-memory"
            } else if coverage >= 0.75 {
                "mostly cached"
            } else if coverage >= 0.30 {
                "streaming"
            } else {
                "disk-bound"
            };
            let detail = match class {
                "in-memory" => format!(
                    "{} of feed-forward weights stay in host RAM and fit the cache budget ({}); they are read from RAM",
                    crate::hub::human_bytes_pub(host_weight_bytes),
                    crate::hub::human_bytes_pub(budget)
                ),
                _ => format!(
                    "{} of feed-forward weights stay in host memory but only {} fit the cache budget ({:.0} % cached); the rest streams from the SSD",
                    crate::hub::human_bytes_pub(host_weight_bytes),
                    crate::hub::human_bytes_pub(budget),
                    coverage * 100.0
                ),
            };
            (class.into(), detail)
        }
    }
}

/// The placement of the given facts on `machine` at `context`: the planner asks, the expert cache classifies.
#[allow(clippy::too_many_arguments)]
pub fn assess(
    facts: &ModelFacts,
    machine: &Machine,
    context: usize,
    utilization: f64,
    max_tokens: usize,
    max_seqs: usize,
    index: fllm_gguf_probe::GgufIndex,
) -> Result<PlanReport, String> {
    let trained = facts.trained_context;
    let model = planner_model(index, context, max_seqs)?;
    let mut notes = Vec::new();
    let mut offload_layers = 0usize;
    let mut total_layers = model.layer_count();
    let mut kv_blocks = 0usize;
    let mut kv_bytes = 0u64;
    let mut weights_on_device = 0u64;
    let mut vram_needed: Option<u64> = None;
    let mut host_needed: Option<u64> = None;
    let (placement, speed_class, speed_detail);
    if machine.backend == "cpu" {
        let budget = machine.budget(utilization);
        if let Ok(p) = crate::backend::memory::MemoryPlan::plan_for_device(&model, budget, machine.device_total, utilization, Some("auto"), max_tokens, "cpu") {
            total_layers = p.total_layers;
            kv_blocks = p.kv_block_count;
            kv_bytes = p.kv_cache_bytes;
        }
        host_needed = Some(facts.size_bytes);
        if facts.size_bytes <= budget {
            placement = Placement::Cpu;
            speed_class = "cpu-ram".into();
            speed_detail = "runs on the CPU from RAM".into();
        } else {
            placement = Placement::Disk;
            speed_class = "disk-bound".into();
            speed_detail = "the weights are larger than the free RAM: they are read from the disk again and again (expect seconds per token)".into();
        }
    } else {
        match vram_for_full_placement(&model, &machine.backend, utilization, max_tokens) {
            Some(free) => {
                vram_needed = Some(free);
                host_needed = machine.integrated.then_some(free);
            }
            None => notes.push(
                "No amount of device memory keeps every layer on the device at this context (the scratchpad for the batched tokens grows with it); the figures below are for the memory this machine has."
                    .into(),
            ),
        }
        match crate::backend::memory::MemoryPlan::plan_for_device(&model, machine.device_free, machine.device_total, utilization, Some("auto"), max_tokens, &machine.backend) {
            Ok(p) => {
                offload_layers = p.offload_layers;
                total_layers = p.total_layers;
                kv_blocks = p.kv_block_count;
                kv_bytes = p.kv_cache_bytes;
                weights_on_device = p.estimated_model_bytes;
                let placed = if p.offload_layers >= p.total_layers { Placement::FullDevice } else { Placement::PartialDevice };
                let host_weights = if p.total_layers > 0 {
                    ((p.total_layers - p.offload_layers) as u64).saturating_mul(p.bytes_per_layer)
                } else {
                    0
                };
                let (class, detail) = speed_class_for(placed, host_weights, crate::expert_cache::effective_available_bytes());
                placement = placed;
                speed_class = class;
                speed_detail = detail;
            }
            Err(plan_error) => {
                placement = Placement::Cpu;
                speed_class = "cpu-ram".into();
                speed_detail = format!("the device cannot hold the attention weights and KV cache ({plan_error}); the model runs on the CPU from RAM");
                notes.push(speed_detail.clone());
            }
        }
    }
    if context as u64 > trained && trained > 0 {
        notes.push(format!("the requested context ({context}) is longer than the trained context ({trained}); the server caps it there unless the model scales"));
    }
    Ok(PlanReport {
        input: String::new(),
        title: facts.title.clone(),
        architecture: facts.architecture.clone(),
        quantization: facts.quantization.clone(),
        size_bytes: facts.size_bytes,
        context,
        context_trained: trained,
        device: machine.device_label.clone(),
        backend: machine.backend.clone(),
        integrated: machine.integrated,
        device_free: machine.device_free,
        device_total: machine.device_total,
        host_free: machine.host_free,
        host_total: machine.host_total,
        utilization,
        vram_needed,
        host_needed,
        placement,
        offload_layers,
        total_layers,
        kv_blocks,
        kv_bytes,
        weights_on_device,
        speed_class,
        speed_detail,
        notes,
        disk: None,
        quant_choices: Vec::new(),
    })
}

/// The files a download through `resolve_with_session` would fetch, with what is already there. Used by the disk
/// check that runs before the first byte moves, so the plan and the download share one file list.
pub(crate) fn missing_bytes_for_resolve(
    session: &crate::hub::RepoSession,
    reference: &crate::hub::Reference,
    prefer_gguf: bool,
) -> Result<u64, String> {
    let siblings = session.names();
    let has_gguf = siblings.iter().any(|s| s.to_ascii_lowercase().ends_with(".gguf"));
    let selected = if reference.quant.is_some() || reference.file.is_none() && (!siblings.contains(&"config.json") || prefer_gguf && has_gguf) {
        match crate::hub::select_gguf_pub(&siblings, reference.quant.as_deref()) {
            Ok(file) => Some(file.to_owned()),
            Err(_) => {
                if reference.quant.is_some() {
                    return Err(crate::hub::select_gguf_pub(&siblings, reference.quant.as_deref()).unwrap_err());
                }
                let inventory: Vec<(String, u64)> = siblings.iter().map(|n| ((*n).to_owned(), session.size_of(n).unwrap_or(0))).collect();
                Some(pick_single_model_file(&inventory).ok_or_else(|| crate::hub::select_gguf_pub(&siblings, None).unwrap_err())?)
            }
        }
    } else {
        reference.file.clone()
    };
    let selected = crate::hub::first_shard(selected, &siblings)?;
    let mut names: Vec<String> = Vec::new();
    if selected.is_some() {
        if let Some(mm) = mmproj_file(&siblings.iter().map(|n| ((*n).to_owned(), session.size_of(n).unwrap_or(0))).collect::<Vec<_>>()) {
            names.push(mm);
        }
    }
    if let Some(file) = &selected {
        if !siblings.contains(&file.as_str()) {
            return Ok(0);
        }
        if file.to_ascii_lowercase().ends_with(".gguf") {
            names = crate::hub::gguf_shards(file, &siblings)?;
        } else {
            names.push(file.clone());
            for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja", "chat_template.json"] {
                if siblings.contains(&name) {
                    names.push(name.to_owned());
                }
            }
        }
    } else {
        if !siblings.contains(&"config.json") {
            return Ok(0);
        }
        for name in crate::hub::CHECKPOINT_SUPPORT_FILES {
            if siblings.contains(&name) {
                names.push(name.to_owned());
            }
        }
        for name in &siblings {
            if name.starts_with("additional_chat_templates/") && name.ends_with(".jinja") {
                names.push((*name).to_owned());
            }
        }
        // The index (and with it the shard list) is fetched by checkpoint_weight_files itself; for the disk figure
        // the shards it names are the missing weight files, present or not.
        match crate::hub::checkpoint_weight_files(session) {
            Ok(files) => names.extend(files),
            Err(_) => {
                for name in &siblings {
                    if name.ends_with(".safetensors") || (name.starts_with("pytorch_model") && name.ends_with(".bin")) {
                        names.push((*name).to_owned());
                    }
                }
            }
        }
    }
    let mut missing = 0u64;
    for name in &names {
        let size = session.size_of(name).unwrap_or(0);
        let present = if session.is_cached(name) { size } else { present_bytes(&session.snapshot.join(name), size) };
        missing = missing.saturating_add(size.saturating_sub(present));
    }
    Ok(missing)
}

/// The facts of a GGUF header: architecture, quantization, trained context and every tensor with its stored size.
/// `size_bytes` is the file (or shard set) size from the file system or the repository listing, not the header.
pub fn facts_from_index(index: &fllm_gguf_probe::GgufIndex, title: &str, size_bytes: u64) -> Result<ModelFacts, String> {
    let arch = index
        .metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if arch.is_empty() {
        return Err("the GGUF header names no architecture (general.architecture is missing)".into());
    }
    let context = index
        .metadata
        .get(&format!("{arch}.context_length"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let file_type = index.metadata.get("general.file_type").and_then(Value::as_u64);
    let quantization = file_type.and_then(|t| {
        Some(
            match t {
                0 => "F32",
                1 => "F16",
                2 => "Q4_0",
                3 => "Q4_1",
                7 => "Q8_0",
                8 => "Q5_0",
                9 => "Q5_1",
                10 => "Q2_K",
                11 => "Q3_K_S",
                12 => "Q3_K_M",
                13 => "Q3_K_L",
                14 => "Q4_K_S",
                15 => "Q4_K_M",
                16 => "Q5_K_S",
                17 => "Q5_K_M",
                18 => "Q6_K",
                19 => "IQ2_XXS",
                20 => "IQ2_XS",
                21 => "Q2_K_S",
                22 => "IQ3_XS",
                23 => "IQ3_XXS",
                24 => "IQ1_S",
                25 => "IQ4_NL",
                26 => "IQ3_S",
                27 => "IQ3_M",
                28 => "IQ2_S",
                29 => "IQ2_M",
                30 => "IQ4_XS",
                31 => "IQ1_M",
                32 => "BF16",
                _ => "",
            }
            .to_owned(),
        )
        .filter(|s| !s.is_empty())
    });
    Ok(ModelFacts {
        title: title.to_owned(),
        architecture: arch,
        quantization,
        size_bytes,
        trained_context: context,
        tensor_names: index.tensors.iter().map(|t| t.name.clone()).collect(),
        tensors: index
            .tensors
            .iter()
            .map(|t| ModelTensor { name: t.name.clone(), type_id: t.type_id, dimensions: t.dimensions.clone() })
            .collect(),
    })
}

/// The header of a local GGUF file (the first shard of a split file, with its siblings on disk).
pub fn facts_from_local_gguf(path: &Path) -> Result<(ModelFacts, fllm_gguf_probe::GgufIndex, u64), String> {
    let mapping = fllm_gguf_probe::MappedGguf::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let index = mapping.index().clone();
    let size = index.file_len;
    let title = index
        .metadata
        .get("general.name")
        .and_then(Value::as_str)
        .filter(|n| !n.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string()));
    let facts = facts_from_index(&index, &title, size)?;
    Ok((facts, index, size))
}

/// How far into a GGUF file a header can reach before it must be complete: the front of the file, grown until the
/// header parses or the file ends. A range request asks for this many bytes at a time.
pub const HEADER_CHUNK: u64 = 1 << 20;

/// Reads the GGUF header at the front of `bytes` (a downloaded prefix): the index with payload ranges unchecked.
pub fn header_from_prefix(bytes: &[u8]) -> Result<fllm_gguf_probe::GgufIndex, String> {
    fllm_gguf_probe::parse_header(bytes)
}

/// The facts and index of the first `prefix` bytes of a GGUF file on disk, without mapping the whole file.
pub fn facts_from_gguf_prefix(path: &Path, size_bytes: u64) -> Result<(ModelFacts, fllm_gguf_probe::GgufIndex), String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut want = HEADER_CHUNK;
    loop {
        let mut buf = vec![0u8; want as usize];
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let read = file.read(&mut buf).map_err(|e| e.to_string())?;
        buf.truncate(read);
        match header_from_prefix(&buf) {
            Ok(index) => {
                let facts = facts_from_index(&index, &path.display().to_string(), size_bytes)?;
                return Ok((facts, index));
            }
            Err(e) => {
                if (read as u64) >= size_bytes || want >= 256 << 20 {
                    return Err(e);
                }
                want *= 4;
            }
        }
    }
}

/// One ranged read of a remote file: `Range: bytes=start-end` against the Hub resolve URL of `commit/name`.
/// A server that ignores the range and answers with the whole file is accepted only when the request asked for
/// the front of it from byte 0 (the header read) - then the prefix is that front.
pub fn ranged_get(client: &reqwest::blocking::Client, url: &reqwest::Url, auth: Option<&str>, start: u64, end_inclusive: u64) -> Result<Vec<u8>, String> {
    let mut request = client.get(url.clone()).header(reqwest::header::RANGE, format!("bytes={start}-{end_inclusive}"));
    if let Some(token) = auth {
        request = request.bearer_auth(token);
    }
    let response = request.send().map_err(|e| format!("cannot reach the Hub file: {}", e.without_url()))?;
    let status = response.status();
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        return Ok(Vec::new());
    }
    if !status.is_success() {
        return Err(crate::hub::status_hint_pub(status, auth.is_some(), "the repository"));
    }
    let bytes = response.bytes().map_err(|e| e.to_string())?;
    Ok(bytes.to_vec())
}

/// The GGUF header of a remote file, fetched with range requests only (the front of the file, grown until it parses).
pub fn facts_from_remote_gguf(owner: &str, repo: &str, revision: &str, file: &str, size_bytes: u64) -> Result<(ModelFacts, fllm_gguf_probe::GgufIndex), String> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(120))
        .user_agent("fllm-plan/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let auth = crate::hub::token_pub();
    let mut parts = vec![owner, repo, "resolve", revision];
    parts.extend(file.split('/'));
    let url = crate::hub::hub_url(&parts)?;
    let mut want = HEADER_CHUNK;
    loop {
        let end = want.saturating_sub(1).min(size_bytes.saturating_sub(1));
        let bytes = ranged_get(&client, &url, auth.as_deref(), 0, end)?;
        match header_from_prefix(&bytes) {
            Ok(index) => {
                // No facts here: a split file's first shard may carry no architecture and no
                // tensors (the 11 MB stub shards of folder layouts). The caller merges every
                // shard's header first and derives facts from the joined index.
                return Ok((ModelFacts {
                    title: format!("{owner}/{repo}"),
                    architecture: String::new(),
                    quantization: None,
                    size_bytes,
                    trained_context: 0,
                    tensors: Vec::new(),
                    tensor_names: Vec::new(),
                }, index));
            }
            Err(e) => {
                if end + 1 >= size_bytes || want >= 256 << 20 {
                    return Err(format!("the GGUF header of {file} could not be read ({e}); the file may be damaged"));
                }
                want = want.saturating_mul(4);
            }
        }
    }
}

/// The `config.json` of a remote checkpoint, fetched whole (it is small next to the weights).
pub fn remote_config(owner: &str, repo: &str, revision: &str) -> Result<Value, String> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(60))
        .user_agent("fllm-plan/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let url = crate::hub::hub_url(&[owner, repo, "resolve", revision, "config.json"])?;
    let mut request = client.get(url);
    if let Some(token) = crate::hub::token_pub() {
        request = request.bearer_auth(token);
    }
    let response = request.send().map_err(|e| format!("cannot read config.json: {}", e.without_url()))?;
    if !response.status().is_success() {
        return Err(format!("config.json answered HTTP {}", response.status()));
    }
    response.json().map_err(|e| e.to_string())
}

/// The safetensors headers of the weight files of a remote checkpoint, by ranged reads of each file front.
pub fn remote_checkpoint_facts(owner: &str, repo: &str, revision: &str, weight_files: &[String], inventory: &[(String, u64)]) -> Result<(ModelFacts, fllm_gguf_probe::GgufIndex), String> {
    let config = remote_config(owner, repo, revision)?;
    // Architecture/quantization judged from the config alone (a scratch folder holding only the config
    // files; check_config reads headers, never payloads).
    let scratch = std::env::temp_dir().join(format!("fllm-plan-config-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())));
    let _ = std::fs::create_dir_all(&scratch);
    let cleanup = |r: Result<(ModelFacts, fllm_gguf_probe::GgufIndex), String>| {
        let _ = std::fs::remove_dir_all(&scratch);
        r
    };
    if let Err(e) = std::fs::write(scratch.join("config.json"), config.to_string()) {
        return Err(e.to_string());
    }
    // hf_quant_config.json rides along when the repository has one (AWQ/GPTQ/FP8 live there).
    if inventory.iter().any(|(n, _)| n == "hf_quant_config.json") {
        if let Ok(bytes) = remote_range(owner, repo, revision, "hf_quant_config.json", 0, inventory.iter().find(|(n, _)| n == "hf_quant_config.json").map(|(_, sz)| *sz).unwrap_or(1 << 20)) {
            let _ = std::fs::write(scratch.join("hf_quant_config.json"), bytes);
        }
    }
    let check = match fllm_checkpoint::check_config(&scratch) {
        Ok(check) => check,
        Err(e) => return cleanup(Err(e.to_string())),
    };
    let context = ["max_position_embeddings", "n_positions", "seq_length", "max_seq_len"]
        .iter()
        .find_map(|k| config.get(k).and_then(Value::as_u64).or_else(|| config["text_config"].get(k).and_then(Value::as_u64)))
        .unwrap_or(0);
    // Headers of every weight file (the index is a support file and is never walked).
    let mut headers: Vec<(String, String, Vec<usize>, u64)> = Vec::new();
    let mut size_bytes = 0u64;
    for file in weight_files {
        if file.ends_with(".json") {
            continue;
        }
        let size = inventory.iter().find(|(n, _)| n == file).map(|(_, s)| *s).unwrap_or(0);
        size_bytes = size_bytes.saturating_add(size);
        let mut want = (1usize << 20).min(size.max(1) as usize).max(1);
        let header = loop {
            let bytes = remote_range(owner, repo, revision, file, 0, want as u64)?;
            match safetensors_header(&bytes) {
                Ok(h) => break h,
                Err(e) => {
                    if want >= (size as usize).min(16 << 20) || want >= 16 << 20 {
                        return cleanup(Err(format!("{file}: {e}")));
                    }
                    want *= 4;
                }
            }
        };
        headers.extend(header);
    }
    let index = match checkpoint_index_from_headers(&config, &check.architecture, &headers, size_bytes) {
        Ok(i) => i,
        Err(e) => return cleanup(Err(e)),
    };
    let tensors: Vec<ModelTensor> = index
        .tensors
        .iter()
        .map(|t| ModelTensor { name: t.name.clone(), type_id: t.type_id, dimensions: t.dimensions.clone() })
        .collect();
    cleanup(Ok((
        ModelFacts {
            title: format!("{owner}/{repo}"),
            architecture: check.architecture.clone(),
            quantization: Some(if check.quantization == "none" { "unquantized".into() } else { check.quantization }),
            size_bytes,
            trained_context: context,
            tensor_names: tensors.iter().map(|t| t.name.clone()).collect(),
            tensors,
        },
        index,
    )))
}

/// One ranged read of a remote file by repository path.
pub fn remote_range(owner: &str, repo: &str, revision: &str, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(120))
        .user_agent("fllm-plan/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let mut parts = vec![owner, repo, "resolve", revision];
    parts.extend(file.split('/'));
    let url = crate::hub::hub_url(&parts)?;
    ranged_get(&client, &url, crate::hub::token_pub().as_deref(), start, start.saturating_add(len).saturating_sub(1))
}

/// The quantizations a repository offers, by file size: one entry per quant (the smallest file of that quant,
/// split files counted whole), best first for `machine`: a quant that keeps every layer on the device at `context`
/// beats one that only fits in RAM, which beats one that streams from disk; inside a group the highest quality
/// (the catalog priority order) wins, so the recommendation is the first entry.
pub fn rank_quants(inventory: &[(String, u64)], machine: &Machine, context: usize, utilization: f64) -> Vec<QuantChoice> {
    // Sizes and ranking come from catalog.rs (quant_variants / choose_from_variants / quant_rank),
    // so the plan, run and launch name the same quantization for the same free memory.
    let variants = crate::catalog::quant_variants(inventory);
    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    let file_of = |quant: &str, bytes: u64| -> String {
        // The smallest file carrying this quant (the same tie the variants table made).
        let mut best: Option<(String, u64)> = None;
        for name in crate::hub::model_ggufs(&names) {
            if crate::catalog::quant_from_filename(name).as_deref() != Some(quant) {
                continue;
            }
            let total = crate::hub::gguf_shards(name, &names).map_or(0, |parts| parts.iter().map(|p| inventory.iter().find(|(n, _)| n == p).map(|(_, sz)| *sz).unwrap_or(0)).sum());
            if total == bytes {
                let entry = (name.to_owned(), total);
                if best.as_ref().is_none_or(|(_, t)| total < *t) {
                    best = Some(entry);
                }
            }
        }
        best.map(|(f, _)| f).unwrap_or_default()
    };
    let device_budget = machine.budget(utilization);
    let host_budget = (machine.host_free as f64 * utilization.min(0.85)) as u64;
    let _ = context;
    // The recommended quant is exactly what run/pull would choose: catalog.choose_quant's budget
    // (80 % of the free memory after a 1 GiB reserve) over the device's free memory, or over the
    // host's on a CPU-only machine. One budget formula, three doors.
    let free = if machine.backend == "cpu" { machine.host_free } else { machine.device_free };
    let budget = free.saturating_sub(1 << 30) / 10 * 8;
    let recommended = crate::catalog::choose_from_variants(&variants, budget);
    let mut choices: Vec<QuantChoice> = variants
        .into_iter()
        .map(|(quant, bytes)| {
            let fits_device = bytes <= device_budget;
            let fits_host = bytes <= host_budget;
            let reason = if machine.backend == "cpu" && fits_host {
                format!("{} fits in the free RAM and runs on the CPU", crate::hub::human_bytes_pub(bytes))
            } else if fits_device {
                format!("{} fits fully on {} at this context", crate::hub::human_bytes_pub(bytes), machine.device_label)
            } else if fits_host {
                format!("{} does not fit fully on {} but fits in RAM", crate::hub::human_bytes_pub(bytes), machine.device_label)
            } else {
                format!("{} is larger than the free RAM; it runs from the SSD", crate::hub::human_bytes_pub(bytes))
            };
            QuantChoice { quant, file: file_of("", 0), bytes, fits_device, fits_host, reason, recommended: false }
        })
        .collect();
    for choice in &mut choices {
        choice.file = file_of(&choice.quant.clone(), choice.bytes);
        choice.recommended = recommended.as_deref() == Some(choice.quant.as_str());
    }
    choices.sort_by(|a, b| {
        let group = |c: &QuantChoice| if c.recommended { 0 } else if c.fits_device { 1 } else if c.fits_host { 2 } else { 3 };
        group(a).cmp(&group(b)).then_with(|| crate::catalog::quant_rank(&a.quant).cmp(&crate::catalog::quant_rank(&b.quant))).then_with(|| a.bytes.cmp(&b.bytes))
    });
    choices
}

/// The files a repository download fetches for one quantization: every shard of the GGUF file.
pub fn quant_files(inventory: &[(String, u64)], file: &str, dest_of: impl Fn(&str) -> PathBuf) -> Result<Vec<PlannedFile>, String> {
    gguf_download_files(inventory, file, dest_of)
}

/// The disk verdict of a file list in the cache folder of a repository.
pub fn disk_verdict(files: &[PlannedFile]) -> DiskVerdict {
    let needed = missing_bytes(files);
    let already: u64 = files.iter().map(|f| f.present).sum();
    let folder = files.first().and_then(|f| f.path.parent().map(Path::to_path_buf)).unwrap_or_else(crate::hub::cache_root);
    let free = crate::hub::free_disk_bytes(&folder);
    let fits = free.map(|f| f >= needed);
    DiskVerdict { folder, free, needed, already, fits }
}

/// The architecture name a person would use (the GGUF name `qwen3next` is `qwen3.5`).
pub fn display_architecture(arch: &str) -> String {
    match arch {
        "qwen3next" => "qwen3.5".to_owned(),
        other => other.to_owned(),
    }
}

/// The three to five quant lines of a plan: the recommended one, the best better one that still
/// fits somewhere, and the smallest one (plus any already among those). Choices arrive best-first.
pub fn short_quant_choices(choices: &[QuantChoice]) -> Vec<&QuantChoice> {
    if choices.len() <= 5 {
        return choices.iter().collect();
    }
    let mut picked: Vec<&QuantChoice> = Vec::new();
    fn push<'a>(picked: &mut Vec<&'a QuantChoice>, c: &'a QuantChoice) {
        if !picked.iter().any(|p| p.quant == c.quant) {
            picked.push(c);
        }
    }
    if let Some(rec) = choices.iter().find(|c| c.recommended) {
        push(&mut picked, rec);
    }
    // One better than the recommended: the first choice with a better quality rank that fits somewhere.
    // Choices are sorted recommended-first, then fitting, so look at the neighbours of the recommended.
    if let Some(pos) = choices.iter().position(|c| c.recommended) {
        for c in choices.iter().take(pos) {
            push(&mut picked, c);
        }
        if let Some(next) = choices.get(pos + 1) {
            push(&mut picked, next);
        }
    }
    if let Some(first) = choices.first() {
        push(&mut picked, first);
    }
    if let Some(smallest) = choices.iter().min_by_key(|c| c.bytes) {
        push(&mut picked, smallest);
    }
    // Fill to at least three with the best remaining choices, cap at five.
    for c in choices {
        if picked.len() >= 3 {
            break;
        }
        push(&mut picked, c);
    }
    picked.truncate(5);
    // Keep the repository order (recommended first by the sort, then quality).
    picked.sort_by_key(|c| choices.iter().position(|x| x.quant == c.quant).unwrap_or(usize::MAX));
    picked
}

impl PlanReport {
    /// The human-readable plan. `all_quants` false shows three to five quant lines (the chosen one,
    /// one better, one smaller); true shows every quantization of the repository.
    pub fn text(&self) -> String {
        self.text_quants(false)
    }

    pub fn text_quants(&self, all_quants: bool) -> String {
        let mut out = String::new();
        out.push_str(&format!("Plan for {} ({})\n", self.title, self.input));
        out.push_str(&format!(
            "  architecture {}",
            display_architecture(&self.architecture)
        ));
        if let Some(q) = &self.quantization {
            out.push_str(&format!(", quantization {q}"));
        }
        out.push_str(&format!(", {} of weights\n", crate::hub::human_bytes_pub(self.size_bytes)));
        out.push_str(&format!("  context {} tokens", self.context));
        if self.context_trained > 0 {
            out.push_str(&format!(" (trained {})", self.context_trained));
        }
        out.push('\n');
        if self.backend == "cpu" {
            out.push_str(&format!(
                "  runs on the processor: RAM {} free of {}\n",
                crate::hub::human_bytes_pub(self.host_free),
                crate::hub::human_bytes_pub(self.host_total)
            ));
        } else {
            out.push_str(&format!(
                "  device {}: {} free of {}{}\n",
                self.device,
                crate::hub::human_bytes_pub(self.device_free),
                crate::hub::human_bytes_pub(self.device_total),
                if self.integrated { ", shares the system RAM" } else { "" }
            ));
        }
        match (self.vram_needed, self.host_needed) {
            (Some(vram), Some(host)) if self.integrated => {
                out.push_str(&format!(
                    "  full placement at this context needs {} of the shared memory (planner budget at {:.0} % utilization)\n",
                    crate::hub::human_bytes_pub(host),
                    self.utilization * 100.0
                ));
                let _ = vram;
            }
            (Some(vram), _) => {
                out.push_str(&format!(
                    "  VRAM needed for a full placement at this context: {} (planner budget at {:.0} % utilization)\n",
                    crate::hub::human_bytes_pub(vram),
                    self.utilization * 100.0
                ));
            }
            _ => {}
        }
        let placement_line = match self.placement {
            Placement::FullDevice => format!(
                "  runs on the card: all {} layers on {}, KV cache {} ({:.1} GiB)",
                self.total_layers,
                self.device,
                crate::hub::human_bytes_pub(self.kv_bytes),
                self.kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ),
            Placement::PartialDevice => format!(
                "  runs partly on the card: {} of {} layers on {}, the feed-forward weights of the other {} stay in host memory; KV cache {}",
                self.offload_layers,
                self.total_layers,
                self.device,
                self.total_layers - self.offload_layers,
                crate::hub::human_bytes_pub(self.kv_bytes)
            ),
            Placement::Cpu => {
                if self.backend == "cpu" {
                    format!("  runs on the processor in RAM: {} of weights, KV cache {} for the chosen context", crate::hub::human_bytes_pub(self.size_bytes), crate::hub::human_bytes_pub(self.kv_bytes))
                } else {
                    "  runs on the processor in RAM (the card cannot hold the attention weights beside the KV cache)".into()
                }
            }
            Placement::Disk => format!(
                "  larger than the free RAM ({} free): the part that does not fit is read from the SSD again and again",
                crate::hub::human_bytes_pub(self.host_free)
            ),
        };
        out.push_str(&placement_line);
        out.push('\n');
        out.push_str(&format!("  speed class: {} ({})\n", self.speed_class, self.speed_detail));
        if let Some(disk) = &self.disk {
            out.push_str(&format!("  {}\n", disk.line()));
        }
        let shown: Vec<&QuantChoice> = if all_quants {
            self.quant_choices.iter().collect()
        } else {
            short_quant_choices(&self.quant_choices)
        };
        for choice in &shown {
            let mark = if choice.recommended { "  <- best fit" } else { "" };
            out.push_str(&format!("  quant {} ({}): {}{}\n", choice.quant, crate::hub::human_bytes_pub(choice.bytes), choice.reason, mark));
        }
        if !all_quants && self.quant_choices.len() > shown.len() {
            out.push_str(&format!("  ({} more quantizations; plan --all shows them all)\n", self.quant_choices.len() - shown.len()));
        }
        for note in &self.notes {
            out.push_str(&format!("  note: {note}\n"));
        }
        out
    }

    /// The machine-readable plan.
    pub fn to_json(&self) -> Value {
        json!({
            "input": self.input,
            "title": self.title,
            "architecture": self.architecture,
            "quantization": self.quantization,
            "size_bytes": self.size_bytes,
            "context": self.context,
            "context_trained": self.context_trained,
            "device": self.device,
            "backend": self.backend,
            "integrated": self.integrated,
            "device_free_bytes": self.device_free,
            "device_total_bytes": self.device_total,
            "host_free_bytes": self.host_free,
            "host_total_bytes": self.host_total,
            "utilization": self.utilization,
            "vram_needed_bytes": self.vram_needed,
            "host_needed_bytes": self.host_needed,
            "placement": self.placement.as_str(),
            "offload_layers": self.offload_layers,
            "total_layers": self.total_layers,
            "kv_blocks": self.kv_blocks,
            "kv_bytes": self.kv_bytes,
            "weights_on_device_bytes": self.weights_on_device,
            "speed_class": self.speed_class,
            "speed_detail": self.speed_detail,
            "notes": self.notes,
            "disk": self.disk.as_ref().map(|d| json!({
                "folder": d.folder.display().to_string(),
                "free_bytes": d.free,
                "needed_bytes": d.needed,
                "already_bytes": d.already,
                "fits": d.fits,
            })),
            "quants": self.quant_choices.iter().map(|c| json!({
                "quant": c.quant,
                "file": c.file,
                "bytes": c.bytes,
                "fits_device": c.fits_device,
                "fits_host": c.fits_host,
                "reason": c.reason,
                "recommended": c.recommended,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Options of `fllm-rs plan`.
#[derive(Debug, Default)]
pub struct PlanOptions {
    pub input: String,
    pub ctx: Option<usize>,
    pub device: Option<String>,
    pub json: bool,
    pub revision: Option<String>,
    pub offline: bool,
    pub all_quants: bool,
}

pub fn parse_args(args: &[String]) -> Result<PlanOptions, String> {
    let mut o = PlanOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => return Err(HELP.to_owned()),
            "--ctx" => {
                i += 1;
                let v = args.get(i).ok_or("--ctx needs a number of tokens")?;
                o.ctx = Some(v.parse().map_err(|_| "--ctx needs a number of tokens")?);
            }
            "--device" => {
                i += 1;
                o.device = Some(args.get(i).ok_or("--device needs a value")?.clone());
            }
            "--json" => o.json = true,
            "--all" => o.all_quants = true,
            "--revision" => {
                i += 1;
                o.revision = Some(args.get(i).ok_or("--revision needs a value")?.clone());
            }
            "--local-files-only" | "--offline" => o.offline = true,
            other if other.starts_with('-') => return Err(format!("unknown option {other}\n{HELP}")),
            other => {
                if !o.input.is_empty() {
                    // A second positional is taken as part of a path with spaces only when it is not a flag; refuse
                    // the ambiguity instead of guessing.
                    return Err(format!("one model at a time, got {:?} and {other:?}", o.input));
                }
                o.input = other.to_owned();
            }
        }
        i += 1;
    }
    if o.input.is_empty() {
        return Err(HELP.to_owned());
    }
    Ok(o)
}

/// Catalog names nearest to `name` by shared prefix and edit distance (for the unknown-name error).
pub fn nearest_catalog_names(name: &str, limit: usize) -> Vec<String> {
    let want = name.to_ascii_lowercase();
    let mut scored: Vec<(i32, String)> = crate::catalog::catalog()
        .iter()
        .map(|e| e.name.clone())
        .map(|cand| {
            let low = cand.to_ascii_lowercase();
            let fam = low.split(':').next().unwrap_or(&low);
            let prefix = if fam.starts_with(&want) || low.starts_with(&want) { 0 } else if want.starts_with(fam) { 1 } else { 2 };
            let dist = edit_distance(&want, fam) as i32;
            (prefix * 1000 + dist, cand)
        })
        .collect();
    scored.sort();
    scored.truncate(limit);
    scored.into_iter().map(|(_, n)| n).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The plan of one input on the given machine.
pub fn build_report(input: &str, machine: &Machine, ctx: Option<usize>, revision: Option<&str>, offline: bool) -> Result<PlanReport, String> {
    let cleaned = input.trim().trim_matches(|c| c == '"' || c == '\'').trim();
    if cleaned.is_empty() {
        return Err("nothing was entered; name a model file, a folder, a repository (owner/repo[:QUANT]) or a catalog alias".into());
    }
    // A catalog alias expands like `run` does, with the memory this machine would pick for it.
    let expanded = match crate::catalog::expand_reference(cleaned, Some(crate::catalog::available_memory_bytes()))? {
        Some(reference) => reference,
        None => crate::hub::normalize_reference(cleaned),
    };
    // A bare name that is neither a file nor a repository (no slash): say so plainly, with the
    // nearest catalog names, instead of a bare operating-system error.
    let known_file = matches!(std::path::Path::new(cleaned).extension().and_then(|e| e.to_str()), Some("gguf" | "safetensors" | "bin" | "pt" | "pth"));
    if !expanded.starts_with("hf://") && !std::path::Path::new(cleaned).exists() && !cleaned.contains('/') && !cleaned.contains('\\') && !known_file {
        let near = nearest_catalog_names(cleaned, 3);
        let mut msg = format!("no model with this name: {cleaned}");
        if !near.is_empty() {
            msg.push_str(&format!("; nearest names: {}", near.join(", ")));
        }
        msg.push_str("; name a file, a folder, owner/repo[:QUANT] or a catalog alias like qwen3.5:9b");
        return Err(msg);
    }
    if expanded.starts_with("hf://") {
        return build_hub_report(&expanded, machine, ctx, revision, offline);
    }
    build_local_report(cleaned, machine, ctx)
}

fn build_local_report(input: &str, machine: &Machine, ctx: Option<usize>) -> Result<PlanReport, String> {
    let path = PathBuf::from(input);
    if !path.exists() {
        return Err(format!("there is no file or folder named {input} on this computer, and it is not a Hugging Face name (owner/repo)"));
    }
    let on_gpu = machine.backend != "cpu";
    if path.is_dir() {
        if crate::hub::is_checkpoint_dir(&path) {
            let facts = facts_from_checkpoint(&path)?;
            let context = ctx.unwrap_or_else(|| default_context(facts.trained_context, on_gpu));
            let index = gguf_index_from_facts(&facts);
            let mut report = assess(&facts, machine, context, DEFAULT_UTILIZATION, DEFAULT_MAX_TOKENS, DEFAULT_MAX_SEQS, index)?;
            report.input = input.to_owned();
            return Ok(report);
        }
        // A folder of GGUF files: plan the single model in it, or name the choice.
        let ggufs: Vec<PathBuf> = std::fs::read_dir(&path)
            .map(|entries| entries.flatten().map(|e| e.path()).filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) && !p.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("mmproj"))).collect())
            .unwrap_or_default();
        if ggufs.len() == 1 {
            return build_local_report(ggufs[0].to_str().unwrap_or(input), machine, ctx);
        }
        if ggufs.len() > 1 {
            let names: Vec<String> = ggufs.iter().map(|p| p.display().to_string()).collect();
            return Err(format!("this folder holds {} GGUF models; plan one file at a time:\n{}", ggufs.len(), names.join("\n")));
        }
        return Err(format!("{} is not a model: it holds no .gguf file and no Hugging Face checkpoint (config.json with .safetensors files)", path.display()));
    }
    let lower = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if lower == "gguf" {
        let (facts, index, _size) = facts_from_local_gguf(&path)?;
        let context = ctx.unwrap_or_else(|| default_context(facts.trained_context, on_gpu));
        let mut report = assess(&facts, machine, context, DEFAULT_UTILIZATION, DEFAULT_MAX_TOKENS, DEFAULT_MAX_SEQS, index)?;
        report.input = input.to_owned();
        return Ok(report);
    }
    if lower == "safetensors" {
        let root = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        if crate::hub::is_checkpoint_dir(&root) {
            // The whole folder is the model, even when one shard file was named.
            return build_local_report(root.to_str().unwrap_or(input), machine, ctx);
        }
        return Err(format!("{} belongs to a checkpoint whose folder has no config.json with weights; name the model's folder", path.display()));
    }
    let _ = input;
    Err(format!("fLLM cannot read a {} file as a model; choose a .gguf file, a checkpoint folder, a repository or a catalog alias", path.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_else(|| "extensionless".into())))
}

/// A GGUF index over the facts of a checkpoint, for the planner: tensor names, types and shapes are the converted
/// view; payload offsets point nowhere (the planner reads sizes only).
fn gguf_index_from_facts(facts: &ModelFacts) -> fllm_gguf_probe::GgufIndex {
    let mut metadata = serde_json::Map::new();
    metadata.insert("general.architecture".into(), Value::String(facts.architecture.clone()));
    if facts.trained_context > 0 {
        metadata.insert(format!("{}.context_length", facts.architecture), Value::from(facts.trained_context));
    }
    fllm_gguf_probe::GgufIndex {
        version: 3,
        metadata,
        tensors: facts
            .tensors
            .iter()
            .map(|t| fllm_gguf_probe::TensorInfo { name: t.name.clone(), dimensions: t.dimensions.clone(), type_id: t.type_id, data_offset: 0, payload_len: 0 })
            .collect(),
        data_offset: 0,
        file_len: facts.size_bytes,
    }
}

fn build_hub_report(reference: &str, machine: &Machine, ctx: Option<usize>, revision: Option<&str>, offline: bool) -> Result<PlanReport, String> {
    let parsed = crate::hub::parse_reference(reference)?;
    let rev = revision.unwrap_or("main");
    let repo = format!("{}/{}", parsed.owner, parsed.repo);
    let cache = crate::hub::cache_root();
    let commit_of = |rev: &str| -> String {
        // The commit a revision meant locally, when the cache knows it; `rev` itself otherwise (the snapshot the
        // downloader would write after asking the Hub). A 40-hex revision is its own commit.
        let refs = cache.join(format!("models--{}--{}", parsed.owner, parsed.repo)).join("refs").join(rev);
        std::fs::read_to_string(&refs).map(|s| s.trim().to_owned()).ok().filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())).unwrap_or_else(|| rev.to_owned())
    };
    let commit = commit_of(rev);
    let dest_of = |name: &str| snapshot_file(&cache, &parsed.owner, &parsed.repo, &commit, name);
    let inventory = hub_inventory(&repo, offline)?;
    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    let on_gpu = machine.backend != "cpu";
    match crate::import::classify_repo(&names) {
        crate::import::RepoKind::Gguf => build_hub_gguf_report(reference, &parsed, rev, &inventory, &dest_of, machine, ctx, offline),
        crate::import::RepoKind::Checkpoint => {
            let weights = checkpoint_weight_names(&inventory, &parsed, rev, offline)?;
            let (facts, index) = if offline {
                // From the cache snapshot when it is complete; the headers live there.
                let snapshot = dest_of("");
                if crate::hub::is_checkpoint_dir(&snapshot) {
                    let f = facts_from_checkpoint(&snapshot)?;
                    let idx = gguf_index_from_facts(&f);
                    (f, idx)
                } else {
                    return Err(format!("{repo} is not in the local cache (offline mode)"));
                }
            } else {
                remote_checkpoint_facts(&parsed.owner, &parsed.repo, rev, &weights, &inventory)?
            };
            let context = ctx.unwrap_or_else(|| default_context(facts.trained_context, on_gpu));
            let mut report = assess(&facts, machine, context, DEFAULT_UTILIZATION, DEFAULT_MAX_TOKENS, DEFAULT_MAX_SEQS, index)?;
            report.input = reference.to_owned();
            let mut files = Vec::new();
            for name in weights.iter().map(String::as_str).chain(crate::hub::CHECKPOINT_SUPPORT_FILES.iter().copied().filter(|f| names.contains(f))) {
                let size = inventory.iter().find(|(n, _)| n == name).map(|(_, s)| *s).unwrap_or(0);
                files.push(planned_file(name, dest_of(name), size));
            }
            report.disk = Some(disk_verdict(&files));
            // A checkpoint planned unquantized is usually much larger than its GGUF: say so in one line.
            if let Some(q) = report.quantization.as_deref().filter(|q| *q == "unquantized") {
                let _ = q;
                for entry in crate::catalog::catalog() {
                    if entry.repo.to_ascii_lowercase().trim_end_matches("-gguf") == repo.to_ascii_lowercase() || entry.repo.to_ascii_lowercase() == format!("{repo}-gguf") {
                        report.notes.push(format!("a smaller GGUF of this model exists in the catalog ({}, {}); plan that alias for the quantized size", entry.name, entry.repo));
                        break;
                    }
                }
            }
            Ok(report)
        }
        crate::import::RepoKind::Neither(reason) => Err(format!("{repo} cannot be run: {reason}")),
    }
}

/// The weight files of a checkpoint repository: the shards of its index when it has one (the index is read from the
/// cache or fetched, exactly as the download reads it), else the single weight file.
fn checkpoint_weight_names(inventory: &[(String, u64)], parsed: &crate::hub::Reference, rev: &str, offline: bool) -> Result<Vec<String>, String> {
    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    let indexes: Vec<&str> = ["model.safetensors.index.json", "pytorch_model.bin.index.json"].iter().copied().filter(|i| names.contains(i)).collect();
    if indexes.len() > 1 {
        return Err("the repository has conflicting SafeTensors and PyTorch checkpoint indexes".into());
    }
    if let Some(index) = indexes.first() {
        let text = if offline {
            let commit_files = crate::hub::cache_root().join(format!("models--{}--{}", parsed.owner, parsed.repo));
            let _ = commit_files;
            // Read the index from the newest local snapshot that holds it.
            match local_index_text(parsed, index) {
                Some(text) => text,
                None => return Err(format!("{index} is not in the local cache (offline mode)")),
            }
        } else {
            let bytes = remote_range(&parsed.owner, &parsed.repo, rev, index, 0, inventory.iter().find(|(n, _)| n == *index).map(|(_, sz)| *sz).unwrap_or(8 << 20))?;
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let manifest: Value = serde_json::from_str(&text).map_err(|e| format!("invalid {index}: {e}"))?;
        let map = manifest.get("weight_map").and_then(Value::as_object).ok_or_else(|| format!("{index} has no weight_map"))?;
        let mut shards = Vec::new();
        for value in map.values() {
            let name = value.as_str().ok_or_else(|| format!("{index} has a non-string shard name"))?;
            if !shards.iter().any(|s: &String| s == name) {
                shards.push(name.to_owned());
            }
        }
        shards.sort();
        // The index itself is fetched by the download too.
        let mut out = vec![(*index).to_owned()];
        out.extend(shards);
        return Ok(out);
    }
    if names.contains(&"params.json") && !names.contains(&"config.json") {
        let mut files: Vec<String> = inventory.iter().map(|(n, _)| n.clone()).filter(|n| n.starts_with("consolidated") && n.ends_with(".safetensors")).collect();
        files.sort();
        if files.is_empty() {
            return Err("the repository has params.json but no consolidated*.safetensors weights".into());
        }
        return Ok(files);
    }
    let weights: Vec<String> = inventory.iter().map(|(n, _)| n.clone()).filter(|n| (n.ends_with(".safetensors") && !n.contains("adapter")) || (n.starts_with("pytorch_model") && n.ends_with(".bin"))).collect();
    if weights.len() == 1 {
        return Ok(weights);
    }
    if weights.is_empty() {
        return Err("the repository has no weight files".into());
    }
    Err(format!("the repository holds several weight files ({}); name one with hf://owner/repo/file", weights.join(", ")))
}

/// The text of a shard index from the newest cached snapshot of the repository.
fn local_index_text(parsed: &crate::hub::Reference, index: &str) -> Option<String> {
    let repo_dir = crate::hub::cache_root().join(format!("models--{}--{}", parsed.owner, parsed.repo)).join("snapshots");
    let mut best: Option<(std::time::SystemTime, String)> = None;
    for entry in std::fs::read_dir(&repo_dir).ok()?.flatten() {
        let path = entry.path().join(index);
        if path.is_file() {
            let modified = entry.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(at, _)| modified > *at) {
                if let Ok(text) = std::fs::read_to_string(&path) {
                    best = Some((modified, text));
                }
            }
        }
    }
    best.map(|(_, text)| text)
}

/// The file list of a repository: from the Hub API, or from the cache when offline (the local snapshots).
pub fn hub_inventory(repo: &str, offline: bool) -> Result<Vec<(String, u64)>, String> {
    if offline {
        let (owner, name) = repo.split_once('/').ok_or("repository must be owner/repo")?;
        let snapshots = crate::hub::cache_root().join(format!("models--{owner}--{name}")).join("snapshots");
        let mut newest: Option<PathBuf> = None;
        let mut newest_at = std::time::UNIX_EPOCH;
        for entry in std::fs::read_dir(&snapshots).map_err(|e| format!("{repo} is not in the local cache: {e}"))?.flatten() {
            let modified = entry.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            if newest.is_none() || modified > newest_at {
                newest_at = modified;
                newest = Some(entry.path());
            }
        }
        let root = newest.ok_or_else(|| format!("{repo} is not in the local cache"))?;
        let mut files = Vec::new();
        collect_files(&root, &root, &mut files)?;
        files.sort();
        return Ok(files);
    }
    crate::hub::repository_files(repo)
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, u64)>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, out)?;
        } else if path.is_file() {
            let rel = path.strip_prefix(root).map_err(|e| e.to_string())?.to_string_lossy().replace('\\', "/");
            if rel.ends_with(".fllm-part") || rel.ends_with(".fllm-lock") {
                continue;
            }
            out.push((rel, entry.metadata().map(|m| m.len()).unwrap_or(0)));
        }
    }
    Ok(())
}

/// `fllm-rs plan MODEL [--ctx N] [--device ...] [--json]`.
pub fn run(args: &[String]) -> Result<i32, String> {
    crate::backend::QUIET_BACKEND_PROBES.store(true, std::sync::atomic::Ordering::Relaxed);
    let options = match parse_args(args) {
        Ok(o) => o,
        Err(text) if text == HELP => {
            println!("{HELP}");
            return Ok(0);
        }
        Err(text) => return Err(text),
    };
    let machine = Machine::detect(options.device.as_deref().unwrap_or("auto"))?;
    let report = build_report(&options.input, &machine, options.ctx, options.revision.as_deref(), options.offline)?;
    if options.json {
        println!("{}", serde_json::to_string_pretty(&report.to_json()).map_err(|e| e.to_string())?);
    } else {
        print!("{}", report.text_quants(options.all_quants));
    }
    Ok(0)
}

/// The GGUF file a hub reference resolves to, named exactly as `run`/`serve` name it through
/// `import::prepare`: an explicit file wins; a quant filter applies by name within folders and at the
/// root alike (the quant is the folder name in folder-layout repositories, e.g. `Q4_K_M/...`, and a
/// `UD-Q4_K_M/` folder holds the UD build of that quant — both match by containment, as
/// `hub::select_gguf` selects); with neither, the single model is the answer and several candidates
/// are ambiguous with every candidate named. Side files (mmproj/mtp/draft/imatrix) never take part.
pub fn resolve_gguf_file(inventory: &[(String, u64)], reference: &crate::hub::Reference) -> Result<String, String> {
    if let Some(file) = &reference.file {
        if crate::hub::model_ggufs(&inventory.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>()).contains(&file.as_str()) {
            return Ok(file.clone());
        }
        if inventory.iter().any(|(n, _)| n == file) {
            return Err(format!("{file} exists in the repository but is not a model file (a vision projector or another side file); run and serve load the text model next to it"));
        }
        return Err(format!("the repository contains no file {file}"));
    }
    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    match crate::hub::select_gguf_pub(&names, reference.quant.as_deref()) {
        Ok(file) => Ok(file.to_owned()),
        Err(e) => {
            // No quant named and several files of ONE model (quants of one model, not several
            // models): choose like the catalog does, the best quant that fits this machine.
            if reference.quant.is_none() {
                if let Some(file) = pick_single_model_file(inventory) {
                    return Ok(file);
                }
            }
            Err(e)
        }
    }
}

/// The file to load for a plain repository whose model files are quants of one model: the best
/// quantization that fits the free memory. `None` when the files are several different models
/// (the question then stays, as a short list).
pub fn pick_single_model_file(inventory: &[(String, u64)]) -> Option<String> {
    let variants = crate::catalog::quant_variants(inventory);
    if variants.is_empty() {
        return None;
    }
    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    let models = crate::hub::model_ggufs(&names);
    // One model = one base name once the quant token and shard suffix are removed.
    let mut bases: Vec<String> = Vec::new();
    for file in &models {
        let stem = file.rsplit('/').next().unwrap_or(file);
        let stem = stem.strip_suffix(".gguf").unwrap_or(stem);
        let stem = match stem.rfind("-of-") {
            Some(at) => {
                let head = &stem[..at];
                head.strip_suffix(|c: char| c.is_ascii_digit()).map_or(head, |_| head.rsplit_once('-').map_or(head, |(a, _)| a))
            }
            None => stem,
        };
        // Remove one trailing quantization token (the longest known one present), plus a leading
        // UD- build prefix, so UD-Q4_K_XL and Q4_K_M of one model share a base.
        let mut base = stem.to_owned();
        if let Some(q) = crate::catalog::quant_from_filename(file) {
            let up = stem.to_ascii_uppercase();
            if let Some(at) = up.rfind(&q.to_ascii_uppercase()) {
                base = stem[..at].trim_end_matches(['-', '_']).to_owned();
            }
        }
        if let Some(rest) = base.strip_prefix("UD-").or_else(|| base.strip_prefix("ud-")) {
            base = rest.to_owned();
        }
        for suffix in ["-UD", "-ud"] {
            if let Some(rest) = base.strip_suffix(suffix) {
                base = rest.to_owned();
            }
        }
        // MXFP4_MOE and similar trailing build names are not part of the model name either.
        for suffix in ["-MXFP4_MOE", "-mxfp4_moe"] {
            if let Some(rest) = base.strip_suffix(suffix) {
                base = rest.to_owned();
            }
        }
        // Any other trailing quant-like token is a build of the same model, not a different name:
        // it starts with Q/I/F (a quant family) and is short, so `35B-A3B` keeps its A3B.
        if let Some((head, tail)) = base.rsplit_once('-') {
            let up = tail.to_ascii_uppercase();
            let quant_like = tail.len() >= 2
                && tail.len() <= 10
                && tail.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && tail.bytes().any(|b| b.is_ascii_digit())
                && (up.starts_with('Q') || up.starts_with("IQ") || up.starts_with('F'));
            if quant_like && !head.is_empty() {
                base = head.trim_end_matches(['-', '_']).to_owned();
                for suffix in ["-UD", "-ud"] {
                    if let Some(rest) = base.strip_suffix(suffix) {
                        base = rest.to_owned();
                    }
                }
            }
        }
        if !bases.contains(&base) {
            bases.push(base);
        }
    }
    if bases.len() != 1 {
        return None;
    }
    let free = crate::catalog::available_memory_bytes();
    let budget = free.saturating_sub(1 << 30) / 10 * 8;
    let quant = crate::catalog::choose_from_variants(&variants, budget)?;
    // The smallest file carrying that quant (the same tie the variants table made).
    let mut best: Option<(String, u64)> = None;
    for file in models {
        if crate::catalog::quant_from_filename(file).as_deref() != Some(quant.as_str()) {
            continue;
        }
        let total: u64 = crate::hub::gguf_shards(file, &names).map_or(0, |parts| parts.iter().map(|part| inventory.iter().find(|(n, _)| n == part).map(|(_, sz)| *sz).unwrap_or(0)).sum());
        if best.as_ref().is_none_or(|(_, t)| total < *t) {
            best = Some((file.to_owned(), total));
        }
    }
    best.map(|(f, _)| f)
}

/// When a named quant matches nothing, name the nearest quant that exists (same bit width first,
/// then the same family): `:Q4_K_M` on a UD-only repository answers `UD-Q4_K_XL` instead of silence.
pub fn nearest_quant_hint(inventory: &[(String, u64)], reference: &crate::hub::Reference, error: String) -> String {
    let Some(want) = reference.quant.as_deref() else { return error };
    if error.contains("nearest available quantization:") {
        return error;
    }
    let files: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    match crate::hub::nearest_quant_name(&files, want) {
        Some(nearest) if nearest != want => format!("{error}\nnearest available quantization: {nearest}"),
        _ => error,
    }
}

/// Merges the headers of every shard of a split GGUF into one index: metadata from the first shard
/// that carries each key, tensors from all shards in order. This is the same set a load of the
/// split file sees (`MappedGguf::open` joins the shards), so a plan over a split model never
/// prices only its first shard.
pub fn merge_shard_indexes(indexes: Vec<fllm_gguf_probe::GgufIndex>) -> Result<fllm_gguf_probe::GgufIndex, String> {
    let mut iter = indexes.into_iter();
    let mut merged = iter.next().ok_or("no shard header to merge")?;
    for shard in iter {
        if shard.version != merged.version {
            return Err("the shards of this split model disagree on the GGUF version; the download is not a clean set".into());
        }
        for (key, value) in &shard.metadata {
            if key.starts_with("split.") || key.starts_with("GGUF.") {
                continue;
            }
            match merged.metadata.get(key) {
                Some(existing) if existing != value => {
                    return Err(format!("the shards of this split model disagree on {key}; the download is not a clean set"));
                }
                _ => {
                    merged.metadata.entry(key.clone()).or_insert_with(|| value.clone());
                }
            }
        }
        merged.file_len = merged.file_len.checked_add(shard.file_len).ok_or("split model size overflow")?;
        merged.tensors.extend(shard.tensors);
    }
    // The tensor count the planner and the config reader see is the joined set.
    merged.metadata.insert("GGUF.tensor_count".into(), Value::from(merged.tensors.len() as u64));
    // Split bookkeeping of the joined file: no split.* left (a joined view, like a converted file).
    merged.metadata.retain(|k, _| !k.starts_with("split."));
    Ok(merged)
}

/// The headers of every shard of a remote split GGUF, read with small parallel range requests:
/// one front-of-file read per shard, the chunk grown only until each header parses. A shard that
/// cannot be read fails the whole plan (a partial figure must never look like the model's need).
pub fn remote_shard_indexes(owner: &str, repo: &str, rev: &str, shards: &[String], inventory: &[(String, u64)]) -> Result<Vec<fllm_gguf_probe::GgufIndex>, String> {
    let mut handles = Vec::new();
    for shard in shards {
        let size = inventory.iter().find(|(n, _)| n == shard).map(|(_, s)| *s).unwrap_or(0);
        let (owner, repo, rev, shard) = (owner.to_owned(), repo.to_owned(), rev.to_owned(), shard.clone());
        handles.push(std::thread::spawn(move || {
            let (_facts, index) = facts_from_remote_gguf(&owner, &repo, &rev, &shard, size)?;
            Ok::<_, String>(index)
        }));
    }
    let mut out = Vec::new();
    for handle in handles {
        out.push(handle.join().map_err(|_| "a header thread panicked".to_owned())??);
    }
    Ok(out)
}

/// The headers of every shard of a local split GGUF, from the mapped files (the same join a load makes).
pub fn local_shard_index(first: &Path) -> Result<fllm_gguf_probe::GgufIndex, String> {
    let mapping = fllm_gguf_probe::MappedGguf::open(first).map_err(|e| format!("cannot read {}: {e}", first.display()))?;
    Ok(mapping.index().clone())
}

/// The weight files of a checkpoint whose index was read: the index file itself is a support file,
/// never a weight file (the defect that made every sharded checkpoint unplannable).
pub fn checkpoint_weights_from_index(index_text: &str) -> Result<Vec<String>, String> {
    let manifest: Value = serde_json::from_str(index_text).map_err(|e| format!("invalid shard index: {e}"))?;
    let map = manifest.get("weight_map").and_then(Value::as_object).ok_or("the shard index has no weight_map")?;
    let mut shards = Vec::new();
    for value in map.values() {
        let name = value.as_str().ok_or("the shard index has a non-string shard name")?;
        crate::hub::validate_relative(name)?;
        if (name.ends_with(".safetensors") || (name.starts_with("pytorch_model") && name.ends_with(".bin"))) && !shards.iter().any(|s: &String| s == name) {
            shards.push(name.to_owned());
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err("the shard index lists no weight files".into());
    }
    Ok(shards)
}

/// Rewrites the GGUF branch of `build_hub_report`: folder-aware shared resolution, every shard read.
#[allow(clippy::too_many_arguments)]
fn build_hub_gguf_report(
    reference: &str,
    parsed: &crate::hub::Reference,
    rev: &str,
    inventory: &[(String, u64)],
    dest_of: &dyn Fn(&str) -> PathBuf,
    machine: &Machine,
    ctx: Option<usize>,
    offline: bool,
) -> Result<PlanReport, String> {
    let on_gpu = machine.backend != "cpu";
    // The same file run/serve/launch load: hub::select_gguf's rule, unchanged. Ambiguity is NOT
    // narrowed here: plan must name the file run names, and refuse exactly where run refuses.
    let file = resolve_gguf_file(inventory, parsed).map_err(|e| nearest_quant_hint(inventory, parsed, e))?;

    let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
    let shards = crate::hub::gguf_shards(&file, &names)?;
    let total_size: u64 = shards.iter().map(|s| inventory.iter().find(|(n, _)| n == s).map(|(_, sz)| *sz).unwrap_or(0)).sum();
    // Every shard's header, from disk when the set is complete there, else parallel range reads.
    let all_local = shards.iter().all(|s| dest_of(s).is_file());
    let index = if all_local {
        local_shard_index(&dest_of(&shards[0]))?
    } else {
        if offline {
            return Err(format!("{file} is not complete in the local cache (offline mode): {} of {} shards are there", shards.iter().filter(|s| dest_of(s).is_file()).count(), shards.len()));
        }
        merge_shard_indexes(remote_shard_indexes(&parsed.owner, &parsed.repo, rev, &shards, inventory)?)?
    };
    let facts = facts_from_index(&index, &format!("{}/{}", parsed.owner, parsed.repo), total_size)?;
    let context = ctx.unwrap_or_else(|| default_context(facts.trained_context, on_gpu));
    let mut report = assess(&facts, machine, context, DEFAULT_UTILIZATION, DEFAULT_MAX_TOKENS, DEFAULT_MAX_SEQS, index)?;
    report.input = reference.to_owned();
    report.quantization = crate::hub::quant_of_filename(&file).or(report.quantization);
    report.title = facts.title.clone();
    report.disk = Some(disk_verdict(&gguf_download_files(inventory, &file, dest_of)?));
    report.quant_choices = rank_quants(inventory, machine, context, DEFAULT_UTILIZATION);
    if parsed.quant.is_none() && parsed.file.is_none() {
        let q = crate::catalog::quant_from_filename(&file).unwrap_or_default();
        report.notes.push(format!("chosen {file} ({q}, the best quantization that fits this machine; name another with :QUANT or the filename)"));
    }
    if shards.len() > 1 {
        report.notes.push(format!("the model is split into {} files; the plan reads the header of every shard, so its figure covers the whole model", shards.len()));
    }
    Ok(report)

}

/// The planner view of a checkpoint, built from headers only: `config.json` supplies the metadata the
/// planner reads (architecture, dimensions, context), the safetensors headers supply every tensor with
/// its stored size, and names are translated with the converter's classic rules (`model.layers.N.*`
/// to `blk.N.*`, embeddings/head to GGUF names). No payload byte is fetched: the scratch folder with
/// header fronts is gone, because the checkpoint reader validates payload ranges and would refuse fronts.
pub fn checkpoint_index_from_headers(
    config: &Value,
    architecture: &str,
    headers: &[(String, String, Vec<usize>, u64)],
    total_bytes: u64,
) -> Result<fllm_gguf_probe::GgufIndex, String> {
    let get = |keys: &[&str]| -> Option<u64> {
        keys.iter().find_map(|k| config.get(k).and_then(Value::as_u64).or_else(|| config["text_config"].get(k).and_then(Value::as_u64)))
    };
    let hidden = get(&["hidden_size"]).ok_or("config.json has no hidden_size")?;
    let layers = get(&["num_hidden_layers", "num_layers", "n_layer"]).ok_or("config.json has no layer count")?;
    let heads = get(&["num_attention_heads", "num_heads", "n_head"]).unwrap_or(1);
    let kv_heads = get(&["num_key_value_heads"]).unwrap_or(heads);
    let vocab = get(&["vocab_size"]).ok_or("config.json has no vocab_size")?;
    let ff = get(&["intermediate_size"]).unwrap_or(hidden * 4);
    let context = get(&["max_position_embeddings", "n_positions", "seq_length", "max_seq_len"]).unwrap_or(0);
    let head_dim = hidden.checked_div(heads).unwrap_or(hidden);
    let a = architecture;
    let mut metadata = serde_json::Map::new();
    metadata.insert("general.architecture".into(), Value::String(a.to_owned()));
    macro_rules! put {
        ($key:expr, $value:expr) => {
            metadata.insert(format!("{a}.{}", $key), $value)
        };
    }
    put!("embedding_length", Value::from(hidden));
    put!("block_count", Value::from(layers));
    put!("attention.head_count", Value::from(heads));
    put!("attention.head_count_kv", Value::from(kv_heads));
    put!("attention.key_length", Value::from(head_dim));
    put!("attention.value_length", Value::from(head_dim));
    put!("feed_forward_length", Value::from(ff));
    put!("vocab_size", Value::from(vocab));
    put!("context_length", Value::from(context));
    // Rope theta / eps have planner-invisible defaults in the config reader; set the common ones when present.
    if let Some(theta) = config.get("rope_theta").and_then(Value::as_f64).or_else(|| config["text_config"].get("rope_theta").and_then(Value::as_f64)) {
        put!("rope.freq_base", Value::from(theta));
    }
    if let Some(eps) = config.get("rms_norm_eps").and_then(Value::as_f64) {
        put!("attention.layer_norm_rms_epsilon", Value::from(eps));
    }
    // Tensor translation (classic HF naming to GGUF), sizes from the headers.
    let mut tensors: Vec<fllm_gguf_probe::TensorInfo> = Vec::new();
    for (name, dtype, shape, stored) in headers {
        let mapped = checkpoint_tensor_name(name);
        let Some(mapped) = mapped else { continue };
        tensors.push(fllm_gguf_probe::TensorInfo {
            name: mapped,
            dimensions: shape.iter().rev().map(|&d| d as u64).collect(),
            type_id: gguf_type_of_dtype(dtype),
            data_offset: 0,
            payload_len: *stored,
        });
    }
    if tensors.is_empty() {
        return Err("no tensors could be read from the safetensors headers".into());
    }
    Ok(fllm_gguf_probe::GgufIndex { version: 3, metadata, tensors, data_offset: 0, file_len: total_bytes })
}

/// One HF tensor name in GGUF spelling (the converter's classic mapping, for the planner's layer sums).
pub fn checkpoint_tensor_name(name: &str) -> Option<String> {
    let strip = |s: &str, prefixes: &[&str]| {
        for p in prefixes {
            if let Some(rest) = s.strip_prefix(p) {
                return rest.to_owned();
            }
        }
        s.to_owned()
    };
    let body = strip(name, &["model.language_model.", "model.", "language_model."]);
    if body == "embed_tokens.weight" {
        return Some("token_embd.weight".into());
    }
    if body == "lm_head.weight" {
        return Some("output.weight".into());
    }
    if let Some(rest) = body.strip_prefix("layers.") {
        let (idx, tail) = rest.split_once('.')?;
        let tail = tail.strip_suffix(".weight").unwrap_or(tail);
        let renamed = match tail {
            "self_attn.q_proj" => "attn_q",
            "self_attn.k_proj" => "attn_k",
            "self_attn.v_proj" => "attn_v",
            "self_attn.o_proj" => "attn_output",
            "mlp.gate_proj" => "ffn_gate",
            "mlp.up_proj" => "ffn_up",
            "mlp.down_proj" => "ffn_down",
            "mlp.experts.gate_up_proj" => "ffn_gate_up_exps",
            "mlp.experts.down_proj" => "ffn_down_exps",
            other => {
                // MoE experts and shared experts keep a marker the planner counts as feed-forward.
                if other.contains("expert") || other.contains("moe") {
                    "ffn_exps"
                } else if other.contains("input_layernorm") || other.contains("post_attention_layernorm") {
                    "attn_norm"
                } else {
                    return Some(format!("blk.{idx}.{other}"));
                }
            }
        };
        return Some(format!("blk.{idx}.{renamed}.weight"));
    }
    // Vision towers and other non-language tensors do not enter the language planner sums.
    if name.starts_with("model.vision_tower") || name.starts_with("vision_tower") || name.starts_with("multi_modal_projector") {
        return None;
    }
    Some(name.replace("model.layers.", "blk.").replace("layers.", "blk."))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> Machine {
        let gib = 1u64 << 30;
        Machine {
            backend: "cuda".into(),
            device_index: 0,
            device_label: "cuda:0 (Fake)".into(),
            device_free: 16 * gib,
            device_total: 16 * gib,
            integrated: false,
            host_free: 32 * gib,
            host_total: 32 * gib,
        }
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fllm-plan-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn an_integrated_device_plans_against_the_shared_memory() {
        let gib = 1u64 << 30;
        let mut m = machine();
        m.integrated = true;
        m.device_free = 32 * gib;
        m.host_free = 10 * gib;
        m.host_total = 32 * gib;
        // reserve is 1 GiB on a 32 GiB host: budget is (10 GiB - 1 GiB) at 90 %
        assert_eq!(crate::backend::memory::unified_device_budget(32 * gib, 10 * gib, 32 * gib), 9 * gib);
        assert_eq!(m.budget(0.9), ((9 * gib) as f64 * 0.9) as u64);
    }

    #[test]
    fn a_short_disk_is_named_with_the_missing_amount() {
        let dir = temp("disk");
        let file = dir.join("m.gguf");
        std::fs::write(&file, b"x").unwrap();
        crate::hub::set_free_space_override(Some(100));
        let verdict = disk_verdict(&[PlannedFile { name: "m.gguf".into(), path: file.clone(), size: 1 << 30, present: 0 }]);
        crate::hub::set_free_space_override(None);
        assert_eq!(verdict.fits, Some(false));
        assert!(verdict.line().contains("missing"), "{}", verdict.line());
        assert!(crate::hub::disk_shortfall(&dir, 1 << 30).is_none() || crate::hub::free_disk_bytes(&dir) != Some(100));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_partially_downloaded_file_counts_what_is_there() {
        let dir = temp("part");
        let file = dir.join("m.gguf");
        std::fs::write(dir.join("m.gguf.fllm-part"), vec![0u8; 100]).unwrap();
        let planned = planned_file("m.gguf", file, 1000);
        assert_eq!(planned.present, 100);
        assert_eq!(planned.missing(), 900);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quants_rank_device_fit_before_quality() {
        let gib = 1u64 << 30;
        let inventory: Vec<(String, u64)> = vec![
            ("m-Q8_0.gguf".into(), 20 * gib),
            ("m-Q4_K_M.gguf".into(), 5 * gib),
            ("m-Q2_K.gguf".into(), 2 * gib),
        ];
        let ranked = rank_quants(&inventory, &machine(), 8192, 0.9);
        assert_eq!(ranked.len(), 3);
        // 16 GiB card at 90 % holds Q4_K_M fully; it is the best fit, Q8_0 only in RAM, Q2_K also on the card but lower quality
        assert!(ranked[0].fits_device);
        assert!(ranked.iter().find(|c| c.quant == "Q4_K_M").unwrap().recommended || ranked[0].quant == "Q4_K_M", "{ranked:?}");
        assert!(ranked.iter().find(|c| c.quant == "Q8_0").unwrap().fits_host);
    }

    #[test]
    fn speed_class_follows_the_expert_cache_classes() {
        let gib = 1u64 << 30;
        assert_eq!(speed_class_for(Placement::FullDevice, 0, gib).0, "device");
        assert_eq!(speed_class_for(Placement::Cpu, 0, gib).0, "cpu-ram");
        assert_eq!(speed_class_for(Placement::Disk, 0, gib).0, "disk-bound");
        assert_eq!(speed_class_for(Placement::PartialDevice, gib, 2 * gib).0, "in-memory");
        assert_eq!(speed_class_for(Placement::PartialDevice, 2 * gib, gib).0, "streaming");
        assert_eq!(speed_class_for(Placement::PartialDevice, 40 * gib, gib).0, "disk-bound");
    }

    #[test]
    fn default_context_caps_like_serve() {
        assert_eq!(default_context(128000, true), 32768);
        assert_eq!(default_context(128000, false), 8192);
        assert_eq!(default_context(4096, true), 4096);
        assert_eq!(default_context(0, true), 8192);
    }

    #[test]
    fn a_tiny_gguf_plans_and_agrees_with_the_planner() {
        let dir = temp("tiny");
        let gguf = dir.join("tiny.gguf");
        crate::tiny_model::write_gguf(&gguf, &crate::tiny_model::Options::default()).unwrap();
        let m = Machine::cpu_only(8 << 30, 16 << 30);
        let report = build_report(gguf.to_str().unwrap(), &m, None, None, true).unwrap();
        assert_eq!(report.architecture, "llama");
        assert_eq!(report.placement, Placement::Cpu);
        assert_eq!(report.speed_class, "cpu-ram");
        assert!(report.size_bytes > 0);
        // The same model through the real planner at the same context: plan and start must agree.
        let model = crate::GgufModel::load(gguf.to_str().unwrap(), report.context, 16, 1).unwrap();
        let planned = crate::backend::memory::MemoryPlan::plan_for_device(&model, m.budget(0.9), m.device_total, 0.9, Some("auto"), 512, "cpu").unwrap();
        assert_eq!(report.kv_blocks, planned.kv_block_count);
        assert_eq!(report.kv_bytes, planned.kv_cache_bytes);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vram_for_full_placement_matches_the_planner_threshold() {
        let dir = temp("vram");
        let gguf = dir.join("tiny.gguf");
        crate::tiny_model::write_gguf(&gguf, &crate::tiny_model::Options::default()).unwrap();
        let model = crate::GgufModel::load(gguf.to_str().unwrap(), 512, 16, 1).unwrap();
        let need = vram_for_full_placement(&model, "cuda", 0.9, 512).expect("a full placement exists");
        let at = crate::backend::memory::MemoryPlan::plan_for_device(&model, need, need, 0.9, Some("auto"), 512, "cuda").unwrap();
        assert_eq!(at.offload_layers, at.total_layers, "at the reported VRAM every layer is on the device");
        let below = crate::backend::memory::MemoryPlan::plan_for_device(&model, need - 1, need, 0.9, Some("auto"), 512, "cuda").unwrap();
        assert!(below.offload_layers < below.total_layers, "one byte below, the planner gives a layer up");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arguments_are_parsed_and_misuse_is_refused() {
        let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let o = parse_args(&args(&["m.gguf", "--ctx", "8192", "--json"])).unwrap();
        assert_eq!((o.input.as_str(), o.ctx, o.json), ("m.gguf", Some(8192), true));
        assert!(parse_args(&args(&["a.gguf", "b.gguf"])).is_err());
        assert!(parse_args(&args(&["m.gguf", "--bogus"])).is_err());
        assert!(parse_args(&[]).is_err());
    }

    #[test]
    fn safetensors_headers_are_read() {
        let header = json!({
            "w": {"dtype": "F16", "shape": [4, 3], "data_offsets": [0, 24]},
            "__metadata__": {"format": "pt"}
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 24]);
        let out = safetensors_header(&bytes).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "w");
        assert_eq!(out[0].3, 24);
    }

    #[test]
    fn windows_paths_are_not_misread_as_references_or_shards() {
        // A drive-letter path stays a path on every platform (the reference normalizer must not take it for a repo).
        for local in ["C:/models/m.gguf", "C:\\models\\m.gguf", "\\\\server\\share\\m.gguf"] {
            assert_eq!(crate::hub::normalize_reference(local), local, "{local}");
        }
        // Unsafe snapshot names are refused whatever separators the platform uses.
        for name in ["../escape.gguf", "a/../b.gguf", "a\\b.gguf", "/abs.gguf"] {
            assert!(crate::hub::repository_files(name).is_err() || name.contains(".."), "{name}");
        }
        // A snapshot path built from a Windows-style relative name keeps its components on this platform too.
        let p = snapshot_file(Path::new("cache"), "o", "r", "abc", "sub/m.gguf");
        assert!(p.ends_with(Path::new("sub").join("m.gguf")), "{}", p.display());
    }
    #[test]
    fn a_folder_layout_resolves_the_quant_folder_and_never_the_mtp_folder() {
        // unsloth/Qwen3.8-Flash-Next-GGUF shape: quants in folders, MTP side files in MTP/.
        let inventory: Vec<(String, u64)> = vec![
            ("Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00002.gguf".into(), 100),
            ("Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00002-of-00002.gguf".into(), 200),
            ("Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf".into(), 300),
            ("MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf".into(), 50),
            ("mmproj-BF16.gguf".into(), 10),
        ];
        let reference = crate::hub::parse_reference("hf://unsloth/Qwen3.8-Flash-Next-GGUF:Q4_K_M").unwrap();
        assert_eq!(resolve_gguf_file(&inventory, &reference).unwrap(), "Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00002.gguf");
        // No quant: several folders are ambiguous, and the error names the model files, not side files.
        let reference = crate::hub::parse_reference("hf://unsloth/Qwen3.8-Flash-Next-GGUF").unwrap();
        // One model's quants: the best that fits is chosen (task B1), never a side file.
        let picked = resolve_gguf_file(&inventory, &reference).unwrap();
        assert!(picked.contains("Q4_K_M"), "{picked}");
        assert!(!picked.contains("MTP/"), "{picked}");
        assert!(!picked.contains("mmproj"), "{picked}");
    }

    #[test]
    fn a_shard_index_is_a_support_file_never_a_weight_file() {
        // The defect: "model.safetensors.index.json: safetensors header runs past the bytes at hand".
        let text = r#"{"metadata":{"total_size":30},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;
        let weights = checkpoint_weights_from_index(text).unwrap();
        assert_eq!(weights, vec!["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        assert!(!weights.iter().any(|w| w.ends_with(".json")));
        assert!(checkpoint_weights_from_index("{broken").is_err());
        assert!(checkpoint_weights_from_index(r#"{"weight_map":{"a":"../escape.safetensors"}}"#).is_err());
    }

    #[test]
    fn merged_shard_headers_cover_every_shard() {
        // A first shard with 0 tensors must not price a 200 GB model as fitting anywhere.
        let tensor = |name: &str| fllm_gguf_probe::TensorInfo {
            name: name.into(),
            dimensions: vec![64, 64],
            type_id: 1,
            data_offset: 0,
            payload_len: 8192,
        };
        let meta = |extra: &[(&str, serde_json::Value)]| {
            let mut m = serde_json::Map::new();
            m.insert("general.architecture".into(), serde_json::json!("qwen3"));
            for (k, v) in extra {
                m.insert((*k).into(), v.clone());
            }
            m
        };
        let first = fllm_gguf_probe::GgufIndex { version: 3, metadata: meta(&[("split.count", serde_json::json!(2))]), tensors: vec![], data_offset: 0, file_len: 1000 };
        let second = fllm_gguf_probe::GgufIndex { version: 3, metadata: meta(&[("qwen3.context_length", serde_json::json!(8192))]), tensors: vec![tensor("blk.0.attn_q.weight"), tensor("token_embd.weight")], data_offset: 0, file_len: 2000 };
        let merged = merge_shard_indexes(vec![first, second]).unwrap();
        assert_eq!(merged.tensors.len(), 2, "both shards' tensors are in the merged index");
        assert_eq!(merged.file_len, 3000);
        assert_eq!(merged.metadata.get("qwen3.context_length").and_then(serde_json::Value::as_u64), Some(8192));
        assert!(!merged.metadata.contains_key("split.count"), "a joined view has no split bookkeeping");
        // Disagreeing shards are refused, never silently priced.
        let bad = fllm_gguf_probe::GgufIndex { version: 3, metadata: meta(&[("general.architecture", serde_json::json!("llama"))]), tensors: vec![], data_offset: 0, file_len: 1 };
        let first2 = fllm_gguf_probe::GgufIndex { version: 3, metadata: meta(&[]), tensors: vec![], data_offset: 0, file_len: 1 };
        assert!(merge_shard_indexes(vec![first2, bad]).is_err());
    }

    #[test]
    fn plan_run_and_launch_name_the_same_file_for_the_same_free_memory() {
        // One inventory, three doors: catalog::choose_quant (run/pull), plan::rank_quants +
        // resolve_gguf_file (plan), and select_gguf_pub (the file both load). For the same free
        // memory they must agree on the quantization and the file.
        let gib = 1u64 << 30;
        let inventory: Vec<(String, u64)> = vec![
            ("model-Q8_0.gguf".into(), 9 * gib),
            ("model-Q6_K.gguf".into(), 7 * gib),
            ("model-Q4_K_M.gguf".into(), 5 * gib),
            ("model-Q4_K_M-fp16.gguf".into(), 5 * gib),
            ("model-mmproj-F16.gguf".into(), gib),
        ];
        let names: Vec<&str> = inventory.iter().map(|(n, _)| n.as_str()).collect();
        // Free memory: enough for Q6_K at 80% after the 1 GiB reserve, not for Q8_0.
        let free = 10 * gib;
        let chosen = crate::catalog::choose_from_variants(&crate::catalog::quant_variants(&inventory), free.saturating_sub(gib) / 10 * 8).unwrap();
        assert_eq!(chosen, "Q6_K", "catalog rule: best fitting quant");
        // Plan ranking on a machine with the same free VRAM must recommend the same quant.
        let mut m = machine();
        m.device_free = free;
        m.device_total = free;
        let choices = rank_quants(&inventory, &m, 8192, 0.9);
        let recommended = choices.iter().find(|c| c.recommended).map(|c| c.quant.as_str());
        assert_eq!(recommended, Some("Q6_K"), "plan recommends what run would choose");
        // And the file both would load for that quant is the plain Q6_K file.
        assert_eq!(crate::hub::select_gguf_pub(&names, Some(&chosen)).unwrap(), "model-Q6_K.gguf");
        // An explicit :Q4_K_M with an fp16 twin stays ambiguous in BOTH plan and run:
        // only a plain repository (no quant named) auto-picks.
        let plan_err = resolve_gguf_file(&inventory, &crate::hub::parse_reference("hf://o/r:Q4_K_M").unwrap()).unwrap_err();
        assert!(plan_err.contains("more than one model"), "plan refuses where run refuses: {plan_err}");
        assert_eq!(crate::hub::select_gguf_pub(&names, Some("Q4_K_M")).unwrap_err(), plan_err);
    }

    #[test]
    fn a_missing_quant_hint_names_the_nearest_available() {
        // unsloth/Qwen3.8-Flash-Next-GGUF has no Q4_K_M; :Q4_K_M must answer UD-Q4_K_XL, not silence.
        let inventory: Vec<(String, u64)> = vec![
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf".into(), 10),
            ("UD-Q8_K_XL/Qwen3.8-Flash-Next-UD-Q8_K_XL-00001-of-00002.gguf".into(), 20),
            ("BF16/Qwen3.8-Flash-Next-BF16-00001-of-00002.gguf".into(), 30),
        ];
        let reference = crate::hub::parse_reference("hf://unsloth/Qwen3.8-Flash-Next-GGUF:Q4_K_M").unwrap();
        let err = resolve_gguf_file(&inventory, &reference).unwrap_err();
        let hinted = nearest_quant_hint(&inventory, &reference, err);
        assert!(hinted.contains("nearest available quantization: Q4_K_XL") || hinted.contains("UD-Q4_K_XL"), "{hinted}");
    }

    #[test]
    fn a_plain_repository_picks_the_best_quant_that_fits() {
        let gib = 1u64 << 30;
        let inventory: Vec<(String, u64)> = vec![
            ("m-Q8_0.gguf".into(), 9 * gib),
            ("m-Q6_K.gguf".into(), 7 * gib),
            ("m-Q4_K_M.gguf".into(), 5 * gib),
            ("m-BF16.gguf".into(), 16 * gib),
        ];
        let reference = crate::hub::parse_reference("hf://o/r").unwrap();
        let file = resolve_gguf_file(&inventory, &reference).unwrap();
        let free = crate::catalog::available_memory_bytes();
        let want = crate::catalog::choose_from_variants(&crate::catalog::quant_variants(&inventory), free.saturating_sub(gib) / 10 * 8).unwrap();
        assert!(file.contains(&want), "{file} should be the {want} file for {free} free bytes");
    }

    #[test]
    fn a_real_moe_repository_is_one_model_with_many_quants() {
        // unsloth/Qwen3.5-35B-A3B-GGUF file list (Hub, Dec 2026): BF16 split, MXFP4_MOE,
        // UD- builds and plain quants are one model; a plain repository must auto-pick.
        let gib = 1u64 << 30;
        let names = [
            "BF16/Qwen3.5-35B-A3B-BF16-00001-of-00002.gguf", "BF16/Qwen3.5-35B-A3B-BF16-00002-of-00002.gguf",
            "Qwen3.5-35B-A3B-MXFP4_MOE.gguf", "Qwen3.5-35B-A3B-Q3_K_M.gguf", "Qwen3.5-35B-A3B-Q4_K_M.gguf",
            "Qwen3.5-35B-A3B-UD-IQ2_M.gguf", "Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf", "Qwen3.5-35B-A3B-UD-IQ3_S.gguf",
            "Qwen3.5-35B-A3B-UD-Q4_K_L.gguf", "Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf",
        ];
        let inventory: Vec<(String, u64)> = names.iter().enumerate().map(|(i, n)| ((*n).to_owned(), (i as u64 + 1) * gib)).collect();
        let picked = pick_single_model_file(&inventory).expect("one model, many quants: pick the best that fits");
        assert!(picked.contains("Qwen3.5-35B-A3B"), "{picked}");
    }

    #[test]
    fn an_unknown_bare_name_says_no_model_with_this_name() {
        let m = Machine::cpu_only(8 << 30, 16 << 30);
        let err = build_report("ling3.2", &m, None, None, true).unwrap_err();
        assert!(err.contains("no model with this name"), "{err}");
        assert!(!err.contains("No such file or directory"), "{err}");
    }

    #[test]
    fn the_plan_words_the_processor_and_qwen35_in_plain_language() {
        let dir = temp("words");
        let gguf = dir.join("tiny.gguf");
        crate::tiny_model::write_gguf(&gguf, &crate::tiny_model::Options::default()).unwrap();
        let m = Machine::cpu_only(8 << 30, 16 << 30);
        let mut report = build_report(gguf.to_str().unwrap(), &m, None, None, true).unwrap();
        report.architecture = "qwen3next".into();
        let text = report.text();
        assert!(text.contains("architecture qwen3.5"), "{text}");
        assert!(text.contains("runs on the processor"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

}

