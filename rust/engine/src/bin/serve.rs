#[cfg(target_os = "linux")]
fn pin_threads_to_cores(spec: &str) {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    }
    let mut mask = [0u64; 16];
    let spec_trimmed = spec.trim();
    if spec_trimmed.starts_with("0x") || spec_trimmed.starts_with("0X") {
        if let Ok(val) = u64::from_str_radix(&spec_trimmed[2..], 16) {
            mask[0] = val;
        }
    } else if spec_trimmed.contains(',') {
        for part in spec_trimmed.split(',') {
            if let Ok(c) = part.trim().parse::<usize>() {
                if c < 1024 {
                    mask[c / 64] |= 1u64 << (c % 64);
                }
            }
        }
    } else if let Ok(num_cores) = spec_trimmed.parse::<usize>() {
        for i in 0..num_cores.min(1024) {
            mask[i / 64] |= 1u64 << (i % 64);
        }
    }

    let rc = unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
    if rc == 0 {
        tracing::info!("Pinned inference process to CPU affinity mask: {spec_trimmed}");
    }
}
#[cfg(windows)]
fn pin_threads_to_cores(spec: &str) {
    // a count: the first N logical processors in the order the thread policy fills them (fast cores first)
    match spec.trim().parse::<usize>() {
        Ok(n) if n > 0 => {
            let topology = fllm_engine::cpu_topology::detect();
            if fllm_engine::cpu_topology::pin_first(topology, n) {
                tracing::info!("Restricted the process to {n} logical processors (fast cores first)");
            }
        }
        _ => tracing::warn!("--pin-cores on Windows takes a number of logical processors, not a list or a mask: {spec}"),
    }
}
#[cfg(not(any(target_os = "linux", windows)))]
fn pin_threads_to_cores(_spec: &str) {}
use fllm_engine::{
    compiled_backends, kv_format::KvFormat,
    server::{serve, ServerConfig},
    tokenizer::TokenizerBundle,
    DeviceType, GgufModel, InferenceRuntime,
};
use std::{env, process};

fn value(args: &[String], index: &mut usize, flag: &str) -> String {
    *index += 1;
    args.get(*index)
        .cloned()
        .unwrap_or_else(|| usage(&format!("missing value for {flag}")))
}

/// Resolves the TTS checkpoint directory for `/v1/audio/speech`: an explicit
/// `--tts-model` wins; otherwise the loaded model itself when it is a
/// Qwen3-TTS directory (config.json decides, nothing else).
fn tts_model_dir_for(model_path: &std::path::Path, flag: Option<&str>, revision: Option<&str>, offline: bool) -> Result<Option<std::path::PathBuf>, String> {
    if let Some(given) = flag {
        let dir = fllm_engine::tts::loader::resolve_tts_dir(given, revision, offline)
            .map_err(|e| format!("--tts-model {given:?}: {e}"))?;
        if !fllm_engine::tts::loader::is_tts_dir(&dir) {
            return Err(format!("--tts-model {given:?} resolved to {} which is not a Qwen3-TTS checkpoint (no recognisable config.json)", dir.display()));
        }
        return Ok(Some(dir));
    }
    if model_path.is_dir() && fllm_engine::tts::loader::is_tts_dir(model_path) {
        return Ok(Some(model_path.to_path_buf()));
    }
    Ok(None)
}

/// Talker precision for `--tts-model` / `--model <Qwen3-TTS>`: the
/// `--tts-quant` value when given; when the voice IS the main model (the
/// speech-only branch), the serve `--quant` value when it names a talker
/// kind; otherwise BF16 storage (the checkpoints store BF16 weights, and
/// packing them back as BF16 is the same weights at half the bytes).
/// `--quant` with a text-model main model never reaches the voice, so a
/// text `--quant q4_k_m` beside `--tts-model` keeps its text meaning.
fn tts_kind_for(tts_quant: &Option<String>, import_quant: &Option<String>, voice_is_main: bool) -> Result<fllm_engine::tts::talker::LinKind, String> {
    if let Some(q) = tts_quant.as_deref() {
        return fllm_engine::tts::talker::LinKind::parse(q)
            .ok_or_else(|| format!("--tts-quant {q:?} is not a TTS precision (use f32, bf16 or q8_0)"));
    }
    if voice_is_main {
        if let Some(q) = import_quant.as_deref() {
            if let Some(k) = fllm_engine::tts::talker::LinKind::parse(q) {
                return Ok(k);
            }
        }
    }
    Ok(fllm_engine::tts::talker::LinKind::Bf16)
}

fn usage(error: &str) -> ! {
    if !error.is_empty() {
        eprintln!("{error}");
    }
    eprintln!("usage: fllm-rs [serve] --model MODEL [--quant TYPE] [--outtype preserve|f16|f32] [--device auto|cpu|cuda|hip|metal|vulkan|dx12|sycl|npu|tpu|BACKEND:N|DEV,DEV,...] [--gpu-memory-utilization 0.90] [--gpu-layers auto|N] [--strict-device] [--expert-cache-mb auto|SIZE|off] [--gpu-expert-cache auto|SIZE|off] [--moe-cpu-share auto|off|0..1] [--moe-expert-helper auto|off|on|DEVICE|N] [--kv-resident auto|off|N] [--kv-cache-type TYPE | --kv-cache-dtype TYPE] [--cache-type-k TYPE] [--cache-type-v TYPE] [--speculative off|ngram|draft|dspine|dflash|mtp|medusa|eagle|eagle3|suffix|N] [--speculative-lookup N] [--speculative-window W] [--pin-cores N] [--pool-cores LIST] [--aux-cpus LIST] [--table-io auto|cached|direct|ram] [--expert-io auto|faults|direct|sequential] [--warm-start] [--speculative-model PATH_OR_HF] [--tts-model DIR_OR_HF] [--tts-quant f32|bf16|q8_0] [--num-speculative-tokens N] [--host 127.0.0.1] [--port 8000] [--ctx auto|N] [--max-seqs 16] [--max-batched-tokens 512] [--threads auto|N] [--prefill-threads auto|N] [--tensor-parallel N|auto | --tensor-parallel-size N | -tp N] [--tensor-split 3,1] [--pipeline-parallel-size N | -pp N] [--expert-parallel] [--devices 0,1,..] [--distributed-backend nccl|p2p|local] [--nnodes N --node-rank R --master-addr HOST --master-port P] [--api-key KEY] [--model-name NAME[,ALIAS...]] [--tool-parser auto|ID] [--reasoning-parser auto|ID] [--no-repack] [--no-jump-forward] [--diffusion-mode autoregressive|diffusion|self_speculation] [--diffusion-max-passes N] [--diffusion-threshold F] [--temp T] [--top-p P] [--top-k K]");
    eprintln!("       --multi-step N (alias --num-scheduler-steps): up to N decode rounds per scheduler round while the batch does not change; off by default, CPU backend only until verified elsewhere");
    eprintln!("       --device A,B,C (two or more devices of any backends, the CPU too): the model is split over them by layers in proportion to their free memory and speed (`fllm-rs devices --split MODEL --device A,B,C` shows the plan); --tensor-parallel N|auto groups N same-backend devices per stage, --tensor-split 3,1 sets the shares");
    eprintln!("       --device: BACKEND:N counts the devices of that backend from 0 (vulkan:1 = second Vulkan device; `fllm-rs devices` prints the value to use); auto = best GPU (CUDA > ROCm > Metal > Vulkan > DX12 > SYCL), else CPU");
    eprintln!("       MODEL: a .gguf file, a Hugging Face link or owner/repo[:QUANT], or a checkpoint (safetensors / PyTorch: unquantized, AWQ, GPTQ, FP8, ModelOpt NVFP4, MXFP4, bitsandbytes, MLX, EXL2, EXL3) as repository or directory: a verified safetensors checkpoint is loaded directly without writing a GGUF file (--direct forces that, --no-direct-load converts to a cached GGUF file instead); --quant ({}) re-encodes an unquantized checkpoint while loading", fllm_checkpoint::Preset::NAMES);
    eprintln!("       KV cache TYPE (keys and values separately with --cache-type-k/-v): auto|{}", KvFormat::NAMES);
    eprintln!("       (wgpu devices: f16 and q8_0 only; nvfp4 is experimental, keys below 8 bit can break some models, see docs/gpu-backends.md)");
    eprintln!("       fllm-rs --version | -V | version");
    eprintln!("       fllm-rs studio [--model MODEL] [--no-open] [serve options]   (the browser app; reuses the last model)");
    eprintln!("       fllm-rs devices [--json] [--measure] | formats | inspect PATH | pull hf://org/repo/file.gguf");
    eprintln!("       fllm-rs npu-setup [--remove]   (downloads the OpenVINO runtime for the Intel NPU into ~/.fllm/openvino; --remove deletes it)");
    eprintln!("       fllm-rs npu-bench [--n 2048] [--k 2048] [--batches 32,64,128] [--variants q4_0:g128,...] [--cache DIR]   (times the Intel NPU against the CPU on one projection; --help)");
    eprintln!("       fllm-rs selftest-cpu [--tier TIER] | selftest-gpu [--device auto|vulkan|metal|hip|...] [--only GROUPS] [--quants LIST] [--json FILE] [--list]");
    eprintln!("       fllm-rs bench-kernel --op marlin_gemv [--m 1] [--n 2048] [--k 2048] [--iters 200] | --op cpu_iq | --op moe_expert_price --model PATH [--rows 1] [--threads 4] [--iters 3] (moe_expert_price times one quantized expert on the processor; --help)");
    eprintln!("       fllm-rs convert CHECKPOINT OUTPUT.gguf [--outtype preserve|f16|f32]");
    eprintln!("       fllm-rs chat | bench --url http://127.0.0.1:8000 [--model MODEL_ID]");
    eprintln!("       fllm-rs amd-npu status | list | pull MODEL | serve MODEL [--register]   (the NPU of an AMD Ryzen AI through FastFlowLM, which you install yourself)");
    eprintln!("       fllm-rs connect claude-code|codex|opencode|aider|continue|cline|openai-sdk|anthropic-sdk [--url URL] [--write]   (settings for a coding tool)");
    eprintln!(
        "       sampling: --min-p P --typical-p P --mirostat 0|1|2 --dry-multiplier M --seed S"
    );
    eprintln!("       --kv-resident auto|off|N (default off): keep the complete KV cache in host RAM and only N resident tokens per layer in VRAM (0/off = whole KV in VRAM); only models whose layers all use a sliding window or chunks qualify, others are refused with the reason (see docs/kv-resident.md). It pays when the weights do not fit beside the KV cache; auto stays off for now");
    eprintln!("       --ctx auto (default) = the trained context of the model: at most 32768 tokens on a GPU (the memory planner lowers it to what fits), at most 8192 on the CPU");
    eprintln!("       --generation-config auto|vllm|PATH (default auto): sampling defaults shipped with the model (GGUF metadata, generation_config.json) for requests that omit them; vllm or --no-generation-config uses none");
    eprintln!("{}", fllm_engine::server::options::USAGE);
    eprintln!("       adapters/draft: --lora FILE --lora-scaled FILE SCALE --draft-model FILE --draft-tokens N");
    eprintln!("       Rust encoder: --model BERT.gguf --embeddings [--pooling cls|mean|last]");
    eprintln!("       Extraction: --model fastino/gliner2-base-v1 (GLiNER2 span checkpoint; serves POST /v1/extract and /v1/systemone)");
    eprintln!("       vision: --mmproj FILE | --no-vision | --max-image-pixels N | --limit-mm-per-prompt N | --vision-concurrency N");
    eprintln!("       speech beside a chat model: --asr-model MODEL [--asr-mmproj FILE] [--asr-ctx N] (a Qwen3-ASR recogniser for /v1/audio/transcriptions and realtime speech input; MODEL takes the same references as --model)");
    process::exit(if error.is_empty() { 0 } else { 2 })
}

/// The candidate worker layouts of this machine, one line each (used by `fllm-rs devices`).
fn print_cpu_layouts(topology: &fllm_engine::cpu_topology::Topology) {
    let quota = fllm_engine::cpu_topology::cgroup_cpu_quota();
    println!(
        "CPU layouts (one worker per core, fastest first): policy {} workers; planned workers (physical cores, quota aside) {}; quota {}",
        topology.default_threads(),
        fllm_engine::cpu_topology::planned_workers(topology, quota),
        if quota > 0.0 { format!("{quota:.1} CPUs") } else { "none".to_owned() }
    );
    for (name, cores) in fllm_engine::cpu_topology::layouts(topology) {
        println!("  {name}: {} workers on cores {}", cores.len(), fllm_engine::cpu_topology::format_core_list(&cores));
    }
}

fn print_devices_help() {
    println!("usage: fllm-rs devices [--json] [--measure]");
    println!("       fllm-rs devices --split MODEL.gguf --device a,b,c [--tensor-parallel N] [--tensor-split 3,1] [--gpu-memory-utilization 0.9]");
    println!("Lists every compute device of every backend compiled into this binary, with memory and capabilities");
    println!("(FP16, BF16, int8 dot product, matrix cores, unified memory, bandwidth) and the `--device` value that selects it.");
    println!("  --json      machine-readable output");
    println!("  --measure   measure the host memory bandwidth (about a second); GPU bandwidth is shown only where the backend reports it");
    println!("Device numbers: the [n] in front of a device is its position in this list. `--device <backend>:<N>` counts the devices of that");
    println!("backend from 0 (vulkan:1 is the second Vulkan device); see the `Select` line of each device.");
    println!("FLLM_RECIPES_FILES_ANYWHERE=1 recipe file blocks over HTTP may read local files outside the datasets folder (default off)");
    println!("--split MODEL --device a,b,c  dry run of the layer split: which layers each listed device would get (proportional to its free memory and");
    println!("                              speed), the weights and KV cache per device and the size of the shared KV pool; loads nothing onto a device");
    println!("`--device auto` takes the first of CUDA > ROCm > Metal > Vulkan > DX12 > CPU that has a GPU (FLLM_AUTO_ORDER changes the order,");
    println!("FLLM_AUTO_IGPU=0 leaves integrated GPUs other than Apple's out).");
}

/// `fllm-rs devices --split MODEL --device a,b,c`: the layer split the server would choose, without loading anything onto a device.
fn print_split_plan(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (mut model, mut device, mut tp, mut split, mut utilization) = (None, None, 1usize, Vec::new(), 0.90f64);
    let mut i = 0;
    let take = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--split" => model = Some(take(&mut i, "--split")?),
            "--device" => device = Some(take(&mut i, "--device")?.to_lowercase()),
            "--tensor-parallel" | "--tensor-parallel-size" | "-tp" => tp = take(&mut i, "--tensor-parallel")?.parse().map_err(|_| "invalid --tensor-parallel")?,
            "--gpu-memory-utilization" => utilization = take(&mut i, "--gpu-memory-utilization")?.parse().map_err(|_| "invalid --gpu-memory-utilization")?,
            "--tensor-split" => {
                let mut c = fllm_engine::parallel::ParallelConfig::default();
                c.apply_flag("--tensor-split", Some(&take(&mut i, "--tensor-split")?))?;
                split = c.split_ratio;
            }
            other => return Err(format!("unknown option {other} for `fllm-rs devices --split`").into()),
        }
        i += 1;
    }
    let model_path = model.ok_or("--split needs a model file")?;
    let device = device.ok_or("--split needs --device a,b,c")?;
    let list = fllm_engine::devices::parse_device_list(&device)?;
    let model = GgufModel::load(&model_path, 8192, 16, 1)?;
    let listed = fllm_engine::backend::memory::plan_device_list(&model, &list, tp, utilization, &split, 0, 512)?;
    println!("Model {} ({} layers) over {}", model_path, model.layer_count(), device);
    for line in listed.describe(model.block_size()) {
        println!("{line}");
    }
    Ok(())
}

/// AMD GPUs that are present but cannot run this binary's code (empty without the `hip` feature).
fn unusable_amd_gpus_json() -> Vec<serde_json::Value> {
    #[cfg(feature = "hip")]
    {
        return fllm_engine::backend::hip_arch::unusable()
            .iter()
            .map(|g| serde_json::json!({"ordinal": g.ordinal, "name": g.name, "arch": g.arch, "status": "present but not usable", "reason": g.reason}))
            .collect();
    }
    #[allow(unreachable_code)]
    Vec::new()
}

fn print_devices(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use fllm_engine::devices::{auto_chain, describe_choice, inventory, measure_cpu_bandwidth_gbs, Api, AutoPolicy};
    let (mut json, mut measure) = (false, false);
    if args.iter().any(|a| a == "--split") {
        return print_split_plan(args);
    }
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            "--measure" => measure = true,
            "--help" | "-h" => {
                print_devices_help();
                return Ok(());
            }
            other => return Err(format!("unknown option {other} for `fllm-rs devices` (see `fllm-rs devices --help`)").into()),
        }
    }
    let entries = inventory();
    let policy = AutoPolicy::from_env();
    let chain = auto_chain(&entries, &policy);
    let cpu_bandwidth = measure.then(measure_cpu_bandwidth_gbs);
    let caps_of = |entry: &fllm_engine::devices::InventoryEntry| {
        let mut caps = entry.caps();
        if let (Some(gbs), Api::Host) = (cpu_bandwidth, entry.api) {
            caps.bandwidth_gbs = Some(gbs);
            caps.bandwidth_measured = true;
        }
        caps
    };
    if json {
        let devices: Vec<serde_json::Value> = entries
            .iter()
            .map(|entry| {
                serde_json::json!({
                    "inventory_index": entry.info.index,
                    "name": entry.info.name,
                    "description": entry.info.description,
                    "type": entry.info.dev_type.as_str(),
                    "backend": entry.backend,
                    "api": entry.api.as_str(),
                    "backend_index": entry.local_index,
                    "device_spec": entry.spec,
                    "free_memory_bytes": entry.info.free_memory_bytes,
                    "total_memory_bytes": entry.info.total_memory_bytes,
                    "capabilities": caps_of(entry).to_json(),
                })
            })
            .collect();
        let document = serde_json::json!({
            "tool": "fllm-rs devices",
            "version": env!("CARGO_PKG_VERSION"),
            "version_long": fllm_engine::version::long_version(),
            "compiled_backends": compiled_backends(),
            "devices": devices,
            "cpu_topology": fllm_engine::cpu_topology::detect().to_json(),
            "threads": fllm_engine::cpu_topology::automatic_threads(fllm_engine::cpu_topology::detect(), fllm_engine::cpu_topology::cgroup_cpu_quota(), std::thread::available_parallelism().map_or(1, usize::from), None, 0),
            "placement": fllm_engine::cpu_placement::to_json(),
            "layouts": fllm_engine::cpu_topology::layouts(fllm_engine::cpu_topology::detect()).iter().map(|(n, c)| serde_json::json!({"name": n, "cores": fllm_engine::cpu_topology::format_core_list(c), "threads": c.len()})).collect::<Vec<_>>(),
            "unusable_npus": fllm_engine::backend::npu::status::notices().iter().map(|n| serde_json::json!({"name": n.name, "vendor": n.vendor, "status": n.status, "text": n.text})).collect::<Vec<_>>(),
            "unusable_amd_gpus": unusable_amd_gpus_json(),
            "auto_order": policy.order,
            "auto_integrated_gpus": policy.integrated,
            "auto_chain": chain.iter().map(|(backend, index)| format!("{backend}:{index}")).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&document)?);
        return Ok(());
    }
    println!("fLLM Accelerator & Compute Device Inventory\n");
    let backends = compiled_backends();
    println!("Compiled backends: {}", backends.join(", "));

    println!("Detected devices:  {}", entries.len());
    if entries.is_empty() {
        println!("  (no compute devices discovered)");
    }
    for entry in &entries {
        let dev = &entry.info;
        let free_mb = dev.free_memory_bytes / (1024 * 1024);
        let total_mb = dev.total_memory_bytes / (1024 * 1024);
        let (capabilities, role) = match dev.dev_type {
            DeviceType::Cpu => (
                fllm_engine::devices::cpu_capabilities(),
                "Host Fallback / CPU Inference / Reference",
            ),
            DeviceType::Gpu | DeviceType::IntegratedGpu => {
                let capabilities = if entry.api == Api::Wgpu {
                    fllm_engine::devices::gpu_capabilities()
                } else {
                    format!("native {} backend; check with `fllm-rs selftest-gpu --device {}`", entry.backend, entry.spec)
                };
                let role = if dev.dev_type == DeviceType::IntegratedGpu {
                    "Partial Offload (Layers, Shared Memory)"
                } else if total_mb >= 16384 {
                    "Primary Prefill & Decode (Full Offload)"
                } else {
                    "Partial Offload (Layers + KV Cache)"
                };
                (capabilities, role)
            }
            DeviceType::Accelerator => (
                format!("native {} backend (experimental); check with `fllm-rs selftest-gpu --device {}`", entry.backend, entry.spec),
                "Only with an explicit --device; never chosen by auto",
            ),
        };
        let caps = caps_of(entry);
        // CUDA: the compute capability and what this binary has for it (cuda/arch_report.cu)
        let mut cuda_lines = String::new();
        if let Some(cc) = &caps.compute_capability {
            cuda_lines.push_str(&format!("\n      Compute:      capability {cc}"));
            if let Some(kernels) = &caps.kernels {
                cuda_lines.push_str(&format!("; kernels of this binary: {kernels}"));
            }
        }
        if !caps.fast_paths.is_empty() {
            cuda_lines.push_str(&format!("\n      Fast paths:   {}", caps.fast_paths.join("; ")));
        }
        println!(
            "  [{}] {} ({})\n      Backend:      {}\n      Select:       --device {}\n      Type:         {}\n      Memory:       {} MB free / {} MB total\n      Features:     {}\n      Capabilities: {}{}\n      Recommended:  {}",
            dev.index,
            dev.name,
            dev.description,
            if entry.api == Api::Host { "cpu".to_owned() } else { format!("{} ({})", entry.backend, entry.api.as_str()) },
            entry.spec,
            dev.dev_type.as_str(),
            free_mb,
            total_mb,
            caps.summary(),
            capabilities,
            cuda_lines,
            role,
        );
    }
    {
        let topology = fllm_engine::cpu_topology::detect();
        println!(
            "CPU threads (--threads auto starts from): {}; a short measurement at model load may adjust the layout (FLLM_NO_AUTOTUNE=1 skips it)",
            fllm_engine::cpu_threads::summary(topology.default_threads(), topology)
        );
        println!("CPU placement: {}", fllm_engine::cpu_placement::summary());
        println!("CPU topology: {}", serde_json::to_string(&topology.to_json()).unwrap_or_default());
        print_cpu_layouts(topology);
    }
    // NPUs the operating system lists but that cannot be used (yet): shown so that the user knows why `--device npu` does not work
    let notices = fllm_engine::backend::npu::status::notices();
    for notice in &notices {
        println!("  [-] {} ({})
      Status:       {}", notice.name, notice.vendor, notice.text);
    }
    // AMD GPUs the HIP runtime lists but whose code does not run (the check of hip/hip_device.cu): shown instead of dropped
    #[cfg(feature = "hip")]
    for gpu in fllm_engine::backend::hip_arch::unusable() {
        println!(
            "  [-] {} ({})\n      Status:       present but not usable: {}\n      To try:       {}",
            gpu.name,
            gpu.arch,
            gpu.reason,
            fllm_engine::backend::hip_arch::remedy(&gpu.arch, &fllm_engine::backend::hip_arch::built_archs())
        );
    }
    println!();
    let described: Vec<String> = chain.iter().map(|(backend, index)| describe_choice(backend, *index)).collect();
    println!("Auto selection (--device auto): {}", described.join(" -> "));
    if chain.len() == 1 {
        println!("Active default device (auto): CPU");
    }
    println!("Device numbers: [n] is the position in this list; `--device <backend>:<N>` counts the devices of one backend from 0 (see `Select`).");
    #[cfg(feature = "rust-gpu")]
    println!("The wgpu adapters are selected with --device vulkan, metal or dx12 (or wgpu-vulkan, ... where a native backend of the same API exists).");
    if !measure {
        println!("Bandwidth is shown only where the backend reports it; `fllm-rs devices --measure` measures the host memory.");
    }
    Ok(())
}

struct StatusGuard {
    path: std::path::PathBuf,
}
impl Drop for StatusGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The device whose memory the planner budgets for `--device`: `None` when the model runs on the CPU.
/// Why the latent MLA cache cannot be used with this backend, device and cache format (`None`: it can).
fn latent_mla_unavailable(model: &GgufModel, backend: &str, index: usize, key: KvFormat, value: KvFormat) -> Option<String> {
    if backend != "cuda" {
        return Some(format!("the {backend} backend has no latent MLA kernels"));
    }
    if !fllm_engine::mla_latent::format_supported(key) {
        return Some(format!("the {} key cache format is not covered", key.name()));
    }
    if value.check_dim(fllm_engine::mla_latent::LATENT_VALUE_DIM).is_err() {
        return Some(format!("the {} value cache format cannot hold the placeholder value pool", value.name()));
    }
    #[cfg(feature = "cuda")]
    {
        let m = model.config().mla.as_ref()?;
        if !fllm_engine::backend::cuda::mla_latent_supported(index, m, key) {
            return Some("the CUDA kernels do not cover this model's dimensions on this GPU".to_owned());
        }
        None
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model, index);
        Some("this build has no CUDA backend".to_owned())
    }
}

fn plan_target(selected_backend: &str, selected_index: usize) -> Option<fllm_engine::DeviceInfo> {
    // the NPU backend is a hybrid: the host's memory and the CPU stream do the work, so the plan is the CPU's
    if selected_backend == "cpu" || selected_backend == "npu" {
        return None;
    }
    fllm_engine::devices::find_entry(selected_backend, selected_index).map(|entry| entry.info)
}

/// `fllm-rs studio [--model M] [serve options]`: the server for the browser app. Starts with the last model when none is given
/// and opens the page in the default browser (`--no-open` keeps it closed).
fn studio_args(rest: &[String]) -> Vec<String> {
    let mut args = vec!["serve".to_owned()];
    let mut open = true;
    for a in rest {
        if a == "--no-open" {
            open = false;
        } else {
            args.push(a.clone());
        }
    }
    let given = args.iter().position(|a| a == "--model" || a == "-m").and_then(|i| args.get(i + 1).cloned()).or_else(|| {
        args.iter().find_map(|a| a.strip_prefix("--model=").map(str::to_owned))
    });
    match given {
        Some(model) => fllm_engine::hub::remember_studio_model(&model),
        None => match fllm_engine::hub::last_studio_model() {
            Some(model) if fllm_engine::hub::load_on_start() => {
                args.push("--model".into());
                args.push(model);
            }
            // the last model is known but loads with the first message (Settings > Models > Load the last model when the app starts)
            Some(_) => env::set_var("FLLM_STUDIO_SETUP", "1"),
            // no model chosen yet: the server starts without one and the page offers to pick one
            None => env::set_var("FLLM_STUDIO_SETUP", "1"),
        },
    }
    env::set_var("FLLM_STUDIO", "1");
    // the models folder chosen in the Studio
    fllm_engine::hub::apply_saved_models_dir();
    if open {
        env::set_var("FLLM_OPEN_BROWSER", "1");
    }
    args
}

fn wait_for_replaced_pid() {
    // A probed replacement (voice load) carries FLLM_REPLACEMENT_REPORT_FD
    // instead of a pid to wait for: it loads beside the old server at
    // once and reports over that pipe when the load is done. Never wait
    // here - the old server only leaves after the probe passes, and the
    // probe needs this load done first (the deadlock this branch ends).
    if env::var_os("FLLM_REPLACEMENT_REPORT_STDOUT").is_some() || env::var_os("FLLM_REPLACEMENT_REPORT_FD").is_some() {
        env::remove_var("FLLM_WAIT_PID");
        return;
    }
    let Some(pid_str) = env::var_os("FLLM_WAIT_PID") else { return };
    env::remove_var("FLLM_WAIT_PID");
    let Ok(pid) = pid_str.to_string_lossy().trim().parse::<u32>() else { return };
    if pid == 0 || pid == std::process::id() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        // Plain model swaps only: this server exits at once there, so
        // a short wait frees GPU memory and the port. A probed voice
        // load never reaches here (see the report-fd guard above); the
        // old FLLM_REPLACEMENT_WAIT_SECS budget is gone with that path.
        let budget = 10;
        let proc_path = format!("/proc/{pid}");
        let start = std::time::Instant::now();
        while std::path::Path::new(&proc_path).exists() && start.elapsed() < std::time::Duration::from_secs(budget) {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    #[cfg(windows)]
    {
        // Give the exiting process a brief window to release GPU memory and TCP sockets before allocating.
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

/// Wire the expert slot plan (and the expert-helper split) into the decoder's
/// slot globals. Shared by the device branch and the CPU stand-in branch
/// (`--device cpu` with an explicit helper or slot cache), so both starts run
/// the same wiring. `plan` is the finished primary plan.
fn wire_expert_slots(
    plan: &fllm_engine::backend::memory::MemoryPlan,
    selected_backend: &str,
    selected_index: usize,
    gpu_memory_utilization: f64,
) -> Result<(), String> {
    // The slot pool replaces the whole-layer cut: attention, norms, routers,
    // shared experts, the head and the KV of every layer are on the device, and
    // the experts that have no slot run on the processor beside the device work.
    tracing::info!(
        "GPU expert cache: {} slots ({:.0} % of {} routed experts, {:.2} GiB) across {} layers; {:.2} GiB of experts stay in host memory (the processor computes the ones without a slot beside the device); adaptation {}; CUDA graphs off while a slot pool exists",
        plan.expert_slots,
        plan.expert_share * 100.0,
        plan.expert_total,
        plan.expert_slot_bytes as f64 / (1u64 << 30) as f64,
        plan.total_layers,
        plan.host_expert_bytes as f64 / (1u64 << 30) as f64,
        if fllm_engine::gpu_expert_cache::adapt_enabled() { "on" } else { "off (fixed set)" }
    );
    if plan.offload_layers >= plan.total_layers {
        tracing::info!(
            "GPU expert cache: the model fits on the device completely, but the explicit --gpu-expert-cache size was taken: only {} of {} experts have a slot and the rest run on the processor beside the device (use --gpu-expert-cache auto or off to keep every expert on the card)",
            plan.expert_slots,
            plan.expert_total
        );
    }
    {
        // The expert helper (docs/multi-gpu.md): the primary keeps
        // the plan's slot count (primary-first); the helper takes
        // the remainder up to its budget. An explicit helper that
        // cannot be planned is an error (never a silent fall-back);
        // a helper with zero slots is not created, and the log
        // says so.
        let helper_switch = fllm_engine::parallel::helper::switch();
        let mut helper_slots = 0usize;
        let mut helper_device = String::new();
        if helper_switch.is_on() {
            let primary_spec = format!("{selected_backend}:{selected_index}");
            match fllm_engine::backend::memory::helper_split(plan, &primary_spec, &helper_switch, gpu_memory_utilization) {
                Ok(Some((hp, prim, help))) => {
                    if let Some(refusal) = fllm_engine::backend::memory::helper_combined_refusal(plan, &hp, prim, help) {
                        return Err(refusal);
                    }
                    helper_slots = help;
                    helper_device = hp.device.clone();
                    if help == 0 {
                        tracing::info!(
                            "expert helper not created: the primary cache already holds {} of {} experts (or the helper does not pay at its measured speed); the primary runs alone",
                            prim, plan.expert_total
                        );
                    } else {
                        tracing::info!(
                            "expert helper: {} slots on {primary_spec}, {} slots ({:.2} GiB) on {} (the primary is filled first; the helper takes the remainder; one expert lives on one device)",
                            prim,
                            help,
                            hp.bytes as f64 / (1u64 << 30) as f64,
                            hp.device
                        );
                        fllm_engine::rust_decoder::set_gpu_expert_slots(plan.total_layers, prim);
                        fllm_engine::rust_decoder::set_gpu_expert_helper(plan.total_layers, helper_slots, &helper_device);
                    }
                }
                Ok(None) => {
                    tracing::info!(
                        "expert helper not created: the helper device does not pay at its measured speed ({} GB/s known or below the processor read rate); the primary cache runs alone",
                        fllm_engine::parallel::helper::CPU_EXPERT_READ_GBS
                    );
                    fllm_engine::rust_decoder::set_gpu_expert_slots(plan.total_layers, plan.expert_slots);
                }
                Err(e) => return Err(e),
            }
        } else {
            if matches!(helper_switch, fllm_engine::parallel::helper::HelperSwitch::Auto) {
                tracing::info!("expert helper: {}", fllm_engine::parallel::helper::HelperSwitch::auto_note());
            }
            fllm_engine::rust_decoder::set_gpu_expert_slots(plan.total_layers, plan.expert_slots);
        }
        let _ = (helper_slots, helper_device);
    }
    Ok(())
}


/// The Studio must stay usable when its model cannot be loaded (unsupported architecture, broken file, not enough memory): it then
/// serves the model page with the reason instead of ending, so the app never sits in front of a window that stays empty.
fn main() {
    let result = run();
    if let Err(error) = &result {
        if std::env::var_os("FLLM_REPLACEMENT_REPORT_STDOUT").is_some() || std::env::var_os("FLLM_REPLACEMENT_REPORT_FD").is_some() {
            let reason = format!("{error}");
            let reason = reason.lines().next().unwrap_or("startup failed").trim();
            fllm_engine::server::replacement_report(&format!("failed {reason}"));
        }
    }
    if let Err(error) = &result {
        if env::var_os("FLLM_STUDIO").is_some() {
            let args = env::args().collect::<Vec<_>>();
            let after = |flag: &str| {
                args.iter()
                    .position(|a| a == flag)
                    .and_then(|i| args.get(i + 1).cloned())
                    .or_else(|| {
                        let prefix = format!("{flag}=");
                        args.iter().find_map(|a| a.strip_prefix(&prefix).map(str::to_owned))
                    })
            };
            let host = after("--host").unwrap_or_else(|| "127.0.0.1".to_owned());
            let port = after("--port")
                .or_else(|| env::var("FLLM_PORT").ok())
                .and_then(|p| p.parse().ok())
                .unwrap_or(8000);
            let message = error.to_string();
            eprintln!("error: {message}");
            fllm_engine::hub::forget_studio_model();
            if fllm_engine::server::serve_setup(&host, port, Some(message)).is_ok() {
                return;
            }
        }
        // Print errors as text, never with Debug format (a String error would print its
        // quotes and escapes if main returned it).
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}


/// One thread choice, built the same way for every caller: the prefill pool from
/// [`fllm_engine::cpu_topology::prefill_for`] (at least the decode count, at most the automatic cap),
/// the policy from [`fllm_engine::cpu_threads::active_threads`] callers pass in.
fn thread_choice(topology: &fllm_engine::cpu_topology::Topology, threads: usize, source: &'static str, detail: String, layout_cores: Vec<usize>, layout: String, policy: usize) -> fllm_engine::cpu_threads::ThreadChoice {
    fllm_engine::cpu_threads::ThreadChoice {
        prefill: fllm_engine::cpu_topology::prefill_for(topology, fllm_engine::cpu_topology::cgroup_cpu_quota(), std::thread::available_parallelism().map_or(1, usize::from), threads),
        threads,
        policy,
        source,
        detail,
        layout_cores,
        layout,
    }
}

const ASR_NEEDS_CHAT: &str = "--asr-model runs beside a chat model; embedding, extraction and speech-only servers have no route for it";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    wait_for_replaced_pid();
    let args = env::args().skip(1).collect::<Vec<_>>();
    if matches!(args.first().map(String::as_str), Some("--version" | "-V" | "version")) {
        println!("{}", fllm_engine::version::long_version());
        return Ok(());
    }
    // hidden: writes a tiny random model for the HTTP API tests (scripts/api-tests, .github/workflows/api.yml)
    if args.first().map(String::as_str) == Some("make-tiny-model") {
        return fllm_engine::tiny_model::run(&args[1..]).map_err(Into::into);
    }
    // a program that starts the server (the desktop app) closes the pipe on stdin when it ends, which stops the server too
    if env::var_os("FLLM_EXIT_ON_STDIN_EOF").is_some() {
        std::thread::spawn(|| {
            let mut sink = Vec::new();
            let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
            std::process::exit(0);
        });
    }
    let args = if args.first().map(String::as_str) == Some("studio") { studio_args(&args[1..]) } else { args };
    // the engine options chosen on the Settings page (caches, telemetry); in `serve` too, which is what a container runs
    fllm_engine::hub::apply_saved_engine_settings();
    if fllm_engine::cli::dispatch(&args)? {
        return Ok(());
    }
    if args.is_empty() {
        usage("");
    }
    if args.first().map(String::as_str) == Some("npu-setup") {
        return npu_setup(&args[1..]);
    }
    #[cfg(feature = "npu-openvino")]
    if args.first().map(String::as_str) == Some("npu-bench") {
        return fllm_engine::backend::npu::openvino::bench::run(&args[1..]).map_err(Into::into);
    }
    if args.first().map(String::as_str) == Some("amd-npu") {
        return fllm_engine::backend::npu::flm::cli(
            &args[1..],
            &|tag, base| fllm_engine::server::amd_npu_register(tag, base),
            &fllm_engine::server::amd_npu_unregister,
        )
        .map_err(Into::into);
    }
    if args.first().map(String::as_str) == Some("devices") {
        return print_devices(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("selftest-gpu") {
        return Ok(fllm_engine::backend::selftest::run(&args[1..])?);
    }
    if args.first().map(String::as_str) == Some("bench-kernel") {
        return Ok(fllm_engine::bench_kernel::run(&args[1..])?);
    }
    let mut i = if args.first().map(String::as_str) == Some("serve") {
        1usize
    } else if args.first().map(|s| s.starts_with('-')).unwrap_or(false) {
        0usize
    } else {
        usage(&format!("unknown subcommand: {}", args[0]));
    };

    let mut model_path = None;
    let mut hub_revision = None;
    let mut hub_offline = false;
    let mut import_quant: Option<String> = None;
    let mut import_outtype: Option<String> = None;
    let mut import_direct = false;
    let mut import_no_direct = false;
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8000u16;
    // None: --ctx auto
    let mut context_request: Option<usize> = None;
    let mut max_sequences = 16usize;
    let mut max_seqs_auto = false;
    let mut max_seqs_explicit = false;
    let mut scheduling_policy = fllm_engine::scheduler::SchedulingPolicy::Fcfs;
    let mut sched_watermark: Option<usize> = None;
    let mut max_partial_prefills = 0usize;
    let mut multi_step = 1usize;
    let mut long_prefill_threshold = 0usize;
    let mut max_long_partial_prefills = 1usize;
    let mut decode_first = true;
    let mut preemption_swap = false;
    let mut swap_space_gib = 0.0f64;
    let mut max_batched_tokens = 512usize;
    let mut batch_explicit = false;
    // --threads auto (the default): the processor's own default now, refined by a short measurement once the model is loaded
    let mut threads = fllm_engine::cpu_topology::automatic_threads(fllm_engine::cpu_topology::detect(), fllm_engine::cpu_topology::cgroup_cpu_quota(), std::thread::available_parallelism().map_or(1, usize::from), None, 0) as i32;
    let mut threads_auto = true;
    let mut http = fllm_engine::server::options::HttpOptions::default();
    let mut generation_source = fllm_engine::server::gencfg::Source::Auto;
    let mut jump_forward = fllm_engine::structured::jump_forward_default();
    let mut diffusion_mode: Option<fllm_engine::diffusion_lm::DiffusionMode> = None;
    let mut diffusion_max_passes: Option<usize> = None;
    let mut diffusion_threshold: Option<f32> = None;
    let mut slot_save_path: Option<std::path::PathBuf> = None;
    let mut tts_model: Option<String> = None;
    let mut tts_quant: Option<String> = None;
    let mut default_temperature: Option<f64> = None;
    let mut default_top_p: Option<f64> = None;
    let mut default_top_k: Option<usize> = None;
    let mut model_name = None;
    let mut tool_parser: Option<String> = None;
    let mut reasoning_parser: Option<String> = None;
    let mut device = "auto".to_owned();
    let mut gpu_memory_utilization = 0.90f64;
    let mut gpu_layers = "auto".to_owned();
    let mut kv_cache_type: Option<String> = None;
    let mut kv_cache_type_k: Option<String> = None;
    let mut kv_cache_type_v: Option<String> = None;
    let mut kv_resident_request = fllm_engine::kv_resident::KvResidentRequest::Off;
    let mut speculative_lookup = 0usize;
    let mut speculative_mtp = false;
    let mut speculative_window = 32usize;
    let mut draft_model = None;
    let mut draft_tokens = 5usize;
    let mut speculative_method: Option<fllm_engine::speculative::SpeculativeMethod> = None;
    let mut num_speculative_tokens: Option<usize> = None;
    let mut speculative_suffix = false;
    let mut speculative_min_match = 3usize;
    let mut speculative_cache_tokens = 1usize << 20;
    let mut lookup_max_tokens: Option<usize> = None;
    let mut spec_min_p = 0.5f32;
    let mut mtp_file: Option<String> = None;
    let mut lora_paths = Vec::new();
    let mut sampling_options = serde_json::Map::new();
    let mut pin_cores = None;
    let mut pool_cores: Option<Vec<usize>> = None;
    let mut aux_cpus: Option<Vec<usize>> = None;
    let mut embeddings = false;
    let mut pooling = None;
    let mut mmproj = None;
    let mut asr_model_ref: Option<String> = None;
    let mut asr_mmproj: Option<String> = None;
    let mut asr_ctx: usize = 4096;
    let mut parallel = fllm_engine::parallel::ParallelConfig::default();
    let mut no_vision = false;
    let mut media_limits = fllm_engine::vision::preprocess::MediaLimits::get();
    // Elastic VRAM (`POST /v1/vram`, docs/vram-elastic.md) and the vision idle unload.
    let mut no_calibration = false;
    let mut threads_explicit = false;
    let mut prefill_threads_explicit = false;
    let mut prefill_threads_request: Option<usize> = None;
    let mut spec_tokens_explicit = false;
    let mut kv_resident_explicit = false;
    let mut gpu_cache_explicit = false;
    let mut vram_elastic = false;
    let mut vram_reserve_mib: u64 = 0;
    let mut vision_idle_unload_secs: Option<u64> = None;

    while i < args.len() {
        match args[i].as_str() {
            flag if fllm_engine::parallel::ParallelConfig::is_flag(flag) => {
                let flag = flag.to_owned();
                let given = fllm_engine::parallel::ParallelConfig::takes_value(&flag).then(|| value(&args, &mut i, &flag));
                parallel.apply_flag(&flag, given.as_deref()).unwrap_or_else(|e| usage(&e));
            }
            "--min-p"
            | "--typical-p"
            | "--presence-penalty"
            | "--frequency-penalty"
            | "--repeat-penalty"
            | "--repeat-last-n"
            | "--dry-multiplier"
            | "--dry-base"
            | "--dry-allowed-length"
            | "--dry-penalty-last-n"
            | "--mirostat"
            | "--mirostat-tau"
            | "--mirostat-eta"
            | "--seed" => {
                let flag = args[i].clone();
                let key = flag.trim_start_matches('-').replace('-', "_");
                let raw = value(&args, &mut i, &flag);
                let number: serde_json::Value = serde_json::from_str(&raw)
                    .unwrap_or_else(|_| usage(&format!("invalid number for {flag}")));
                sampling_options.insert(key, number);
            }
            "--draft-model" | "--model-draft" => {
                let flag = args[i].clone();
                draft_model = Some(value(&args, &mut i, &flag));
            }
            "--draft-tokens" => {
                draft_tokens = value(&args, &mut i, "--draft-tokens")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid draft token count"));
            }
            "--lora" => {
                lora_paths.push((value(&args, &mut i, "--lora"), 1.0f32));
            }
            "--lora-scaled" => {
                let path = value(&args, &mut i, "--lora-scaled");
                let scale = value(&args, &mut i, "--lora-scaled scale")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid LoRA scale"));
                lora_paths.push((path, scale));
            }
            "--quant" | "--quantize" => import_quant = Some(value(&args, &mut i, "--quant")),
            "--outtype" => import_outtype = Some(value(&args, &mut i, "--outtype")),
            "--revision" => hub_revision = Some(value(&args, &mut i, "--revision")),
            "--local-files-only" | "--offline" => hub_offline = true,
            "--direct" | "--zero-copy" => import_direct = true,
            "--no-direct-load" | "--no-direct" => import_no_direct = true,
            "--model" => model_path = Some(value(&args, &mut i, "--model")),
            "--engine" => {
                let engine = value(&args, &mut i, "--engine");
                if !matches!(engine.as_str(), "auto" | "rust") {
                    usage("only the independent Rust engine is supported");
                }
            }
            "--embeddings" => embeddings = true,
            "--mmproj" => mmproj = Some(value(&args, &mut i, "--mmproj")),
            "--asr-model" => asr_model_ref = Some(value(&args, &mut i, "--asr-model")),
            "--asr-mmproj" => asr_mmproj = Some(value(&args, &mut i, "--asr-mmproj")),
            "--asr-ctx" => {
                asr_ctx = value(&args, &mut i, "--asr-ctx")
                    .parse()
                    .ok()
                    .filter(|n| *n >= 512)
                    .unwrap_or_else(|| usage("--asr-ctx needs a context of at least 512 tokens"));
            }
            "--no-vision" => no_vision = true,
            "--no-calibration" => no_calibration = true,
            "--vram-elastic" => vram_elastic = true,
            "--no-vram-elastic" => vram_elastic = false,
            "--vram-reserve-mib" => {
                vram_reserve_mib = value(&args, &mut i, "--vram-reserve-mib")
                    .parse()
                    .unwrap_or_else(|_| usage("--vram-reserve-mib needs a whole number of MiB"));
            }
            "--vision-idle-unload" => {
                vision_idle_unload_secs = Some(
                    value(&args, &mut i, "--vision-idle-unload")
                        .parse()
                        .ok()
                        .filter(|&n: &u64| n > 0)
                        .unwrap_or_else(|| usage("--vision-idle-unload needs a positive number of seconds (0 leaves the tower loaded)")),
                );
            }
            "--strict-device" => fllm_engine::placement::set_strict(true),
            "--max-image-pixels" => {
                media_limits.max_image_pixels = value(&args, &mut i, "--max-image-pixels")
                    .parse()
                    .ok()
                    .filter(|&n| n >= 784)
                    .unwrap_or_else(|| usage("--max-image-pixels needs a pixel count of at least 784"));
            }
            "--limit-mm-per-prompt" => {
                media_limits.max_media_per_prompt = value(&args, &mut i, "--limit-mm-per-prompt")
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| usage("--limit-mm-per-prompt needs a positive count"));
            }
            "--vision-concurrency" => {
                media_limits.concurrency = value(&args, &mut i, "--vision-concurrency")
                    .parse()
                    .ok()
                    .filter(|n| (1..=16).contains(n))
                    .unwrap_or_else(|| usage("--vision-concurrency needs a count from 1 to 16"));
            }
            "--compute" => {
                // Kept for older command lines: Rust is the only compute path.
                let compute = value(&args, &mut i, "--compute");
                if !matches!(compute.as_str(), "rust" | "auto") {
                    usage("--compute native was removed; fLLM computes in Rust only");
                }
            }
            "--pooling" => pooling = Some(value(&args, &mut i, "--pooling")),
            "--host" => host = value(&args, &mut i, "--host"),
            "--port" => {
                port = value(&args, &mut i, "--port")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --port"))
            }
            "--ctx" | "--ctx-size" | "--max-model-len" => {
                let flag = args[i].clone();
                let text = value(&args, &mut i, &flag);
                context_request = if text.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(text.parse().ok().filter(|n| *n > 0).unwrap_or_else(|| usage("invalid context length (a positive number, or auto)")))
                }
            }
            "--preemption-mode" => match value(&args, &mut i, "--preemption-mode").as_str() {
                "recompute" => preemption_swap = false,
                "swap" => preemption_swap = true,
                _ => usage("--preemption-mode expects recompute or swap"),
            },
            "--swap-space" => {
                swap_space_gib = value(&args, &mut i, "--swap-space")
                    .parse()
                    .ok()
                    .filter(|g: &f64| g.is_finite() && *g >= 0.0)
                    .unwrap_or_else(|| usage("--swap-space expects a number of GiB"));
            }
            "--scheduling-policy" => {
                scheduling_policy = fllm_engine::scheduler::SchedulingPolicy::parse(&value(&args, &mut i, "--scheduling-policy"))
                    .unwrap_or_else(|| usage("--scheduling-policy expects fcfs or priority"));
            }
            "--kv-watermark-blocks" => {
                sched_watermark = Some(
                    value(&args, &mut i, "--kv-watermark-blocks")
                        .parse()
                        .unwrap_or_else(|_| usage("invalid --kv-watermark-blocks")),
                );
            }
            "--multi-step" | "--num-scheduler-steps" => {
                multi_step = value(&args, &mut i, "--multi-step")
                    .parse()
                    .ok()
                    .filter(|n| (1..=16).contains(n))
                    .unwrap_or_else(|| usage("--multi-step expects a number from 1 to 16"));
            }
            "--max-num-partial-prefills" => {
                max_partial_prefills = value(&args, &mut i, "--max-num-partial-prefills")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --max-num-partial-prefills"));
            }
            "--long-prefill-token-threshold" => {
                long_prefill_threshold = value(&args, &mut i, "--long-prefill-token-threshold")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --long-prefill-token-threshold"));
            }
            "--max-long-partial-prefills" => {
                max_long_partial_prefills = value(&args, &mut i, "--max-long-partial-prefills")
                    .parse()
                    .ok()
                    .filter(|n| *n >= 1)
                    .unwrap_or_else(|| usage("invalid --max-long-partial-prefills"));
            }
            "--chunked-prefill-policy" => match value(&args, &mut i, "--chunked-prefill-policy").as_str() {
                "prefill-first" => decode_first = false,
                "decode-first" => decode_first = true,
                _ => usage("--chunked-prefill-policy expects prefill-first or decode-first"),
            },
            "--max-seqs" if args.get(i + 1).is_some_and(|v| v == "auto") => {
                i += 1;
                max_seqs_auto = true;
            }
            "--max-seqs" => {
                max_seqs_explicit = true;
                max_sequences = value(&args, &mut i, "--max-seqs")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --max-seqs"))
            }
            "--max-batched-tokens" => {
                batch_explicit = true;
                max_batched_tokens = value(&args, &mut i, "--max-batched-tokens")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --max-batched-tokens"))
            }
            "--threads" => {
                let given = value(&args, &mut i, "--threads");
                if given.eq_ignore_ascii_case("auto") {
                    threads_auto = true;
                } else {
                    threads = given.parse().ok().filter(|n| *n > 0).unwrap_or_else(|| usage("invalid --threads"));
                    threads_auto = false;
                    threads_explicit = true;
                }
            }
            "--prefill-threads" => {
                let flag = args[i].clone();
                let given = value(&args, &mut i, &flag);
                prefill_threads_explicit = true;
                prefill_threads_request = if given.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(given.parse().ok().filter(|n| *n > 0).unwrap_or_else(|| usage("invalid --prefill-threads")))
                };
            }
            "--device" => device = value(&args, &mut i, "--device").to_lowercase(),
            // `all`: the NPU computes every matrix product it can (the defaults send only long prompt blocks to it; the native AMD XDNA engine takes its three FLLM_XDNA_MIN_* settings)
            "--npu-mode" => {
                if value(&args, &mut i, "--npu-mode").eq_ignore_ascii_case("all") {
                    // every product through the NPU needs the hybrid backend, not the host decoder
                    if env::var_os("FLLM_NPU_HYBRID").is_none() {
                        env::set_var("FLLM_NPU_HYBRID", "1");
                    }
                    for (name, setting) in [("FLLM_NPU_MIN_BATCH", "1"), ("FLLM_NPU_CHUNK", "16"), ("FLLM_NPU_MIN_ELEMS", "1"), ("FLLM_NPU_CPU_GOPS", "0.001"), ("FLLM_NPU_OVERHEAD_US", "0"), ("FLLM_XDNA_MIN_ROWS", "1"), ("FLLM_XDNA_MIN_ELEMS", "1"), ("FLLM_XDNA_MIN_EFF", "0")] {
                        if env::var_os(name).is_none() {
                            env::set_var(name, setting);
                        }
                    }
                }
            }
            "--gpu-memory-utilization" => {
                gpu_memory_utilization = value(&args, &mut i, "--gpu-memory-utilization")
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --gpu-memory-utilization"));
            }
            "--gpu-layers" | "-ngl" | "--n-gpu-layers" => {
                let flag = args[i].clone();
                gpu_layers = value(&args, &mut i, &flag);
            }
            "--table-io" => {
                // auto (default: measured at load), cached, direct (unbuffered where the file system allows it), or ram.
                let flag = args[i].clone();
                let value = value(&args, &mut i, &flag);
                let mode = fllm_engine::expert_cache::TableMode::parse(&value).unwrap_or_else(|e| usage(&e));
                let mut options = fllm_engine::expert_cache::options();
                options.table = mode;
                fllm_engine::expert_cache::configure(options);
            }
            "--expert-io" => {
                // auto (default), faults, direct (deep queue for cold experts), or sequential (read-ahead advice)
                let flag = args[i].clone();
                let value = value(&args, &mut i, &flag);
                let mode = fllm_engine::expert_cache::ExpertRead::parse(&value).unwrap_or_else(|e| usage(&e));
                let mut options = fllm_engine::expert_cache::options();
                options.experts = mode;
                fllm_engine::expert_cache::configure(options);
            }
            "--warm-start" => {
                let mut options = fllm_engine::expert_cache::options();
                options.warm_start = true;
                fllm_engine::expert_cache::configure(options);
            }
            "--no-warm-start" => {
                let mut options = fllm_engine::expert_cache::options();
                options.warm_start = false;
                fllm_engine::expert_cache::configure(options);
            }
            "--expert-cache-mb" | "--expert-cache" => {
                // host memory for the expert weights of MoE models (auto from the free memory, a size such as 8G, or off); the experts of a
                // model larger than that are read from the file on demand (docs/moe-streaming.md)
                let flag = args[i].clone();
                let budget = fllm_engine::expert_cache::parse_budget(&value(&args, &mut i, &flag)).unwrap_or_else(|e| usage(&e));
                let mut options = fllm_engine::expert_cache::options();
                options.budget = budget;
                fllm_engine::expert_cache::configure(options);
            }
            "--gpu-expert-cache" => {
                // the hot-expert slot pool on the device (docs/moe-streaming.md): auto (the planner's
                // leftover VRAM becomes slots), off (the whole-layer split as before), or an explicit
                // size such as 30% or 4G; the environment variable FLLM_GPU_EXPERT_CACHE says the same
                let flag = args[i].clone();
                let switch = fllm_engine::gpu_expert_cache::parse_switch(&value(&args, &mut i, &flag)).unwrap_or_else(|e| usage(&e));
                fllm_engine::gpu_expert_cache::configure(switch);
                gpu_cache_explicit = true;
            }
            "--moe-cpu-share" => {
                // the processor's share of a prompt piece (docs/moe-prompt.md): auto (measured
                // prices decide per layer), off (no share; missing experts stream or run afterwards), or a fixed share 0..1 of
                // the missing experts; the environment variable FLLM_MOE_CPU_SHARE says the same
                let flag = args[i].clone();
                let share = fllm_engine::moe_share::parse_switch(&value(&args, &mut i, &flag)).unwrap_or_else(|e| usage(&e));
                fllm_engine::moe_share::configure(share);
            }
            "--moe-expert-helper" => {
                // a second device as an expert helper (docs/multi-gpu.md): off, auto (stays off
                // until a card measurement shows a gain), on, a device such as cuda:1, or a slot
                // count on the device next to the primary; FLLM_MOE_EXPERT_HELPER says the same
                let flag = args[i].clone();
                let helper = fllm_engine::parallel::helper::parse_switch(&value(&args, &mut i, &flag)).unwrap_or_else(|e| usage(&e));
                fllm_engine::parallel::helper::configure(helper);
            }
            "--generation-config" => {
                generation_source = fllm_engine::server::gencfg::Source::parse(&value(&args, &mut i, "--generation-config"))
            }
            "--no-generation-config" => generation_source = fllm_engine::server::gencfg::Source::Vllm,
            "--no-repack" => fllm_engine::cpu_kernels::set_repack(false),
            "--diffusion-mode" => {
                let name = value(&args, &mut i, "--diffusion-mode");
                diffusion_mode = Some(fllm_engine::diffusion_lm::DiffusionMode::parse(&name).unwrap_or_else(|| {
                    usage(&format!("unknown --diffusion-mode {name} (available: autoregressive, diffusion, self_speculation)"))
                }));
            }
            "--diffusion-max-passes" => {
                let passes: usize = value(&args, &mut i, "--diffusion-max-passes").parse().unwrap_or_else(|_| usage("invalid --diffusion-max-passes"));
                if passes == 0 {
                    usage("--diffusion-max-passes must be at least 1");
                }
                diffusion_max_passes = Some(passes);
            }
            "--diffusion-threshold" => {
                diffusion_threshold = Some(value(&args, &mut i, "--diffusion-threshold").parse().unwrap_or_else(|_| usage("invalid --diffusion-threshold")));
            }
            "--no-jump-forward" => jump_forward = false,
            "--jump-forward" => jump_forward = true,
            "--slot-save-path" => {
                let given = value(&args, &mut i, "--slot-save-path");
                if given.trim().is_empty() {
                    usage("--slot-save-path expects a directory");
                }
                slot_save_path = Some(std::path::PathBuf::from(given));
            }
            "--tool-parser" => {
                let name = value(&args, &mut i, "--tool-parser");
                if !fllm_engine::tool_parsers::is_known(&name) {
                    usage(&format!(
                        "unknown --tool-parser {name} (available: auto, {})",
                        fllm_engine::tool_parsers::parser_ids().join(", ")
                    ));
                }
                tool_parser = Some(name);
            }
            "--reasoning-parser" => {
                let name = value(&args, &mut i, "--reasoning-parser");
                if !fllm_engine::reasoning::Family::is_known(&name) {
                    usage(&format!(
                        "unknown --reasoning-parser {name} (available: auto, {})",
                        fllm_engine::reasoning::family_ids().join(", ")
                    ));
                }
                reasoning_parser = Some(name);
            }
            "--temp" | "--temperature" => {
                let flag = args[i].clone();
                default_temperature = Some(
                    value(&args, &mut i, &flag)
                        .parse()
                        .unwrap_or_else(|_| usage("invalid --temp")),
                );
            }
            "--top-p" => {
                default_top_p = Some(
                    value(&args, &mut i, "--top-p")
                        .parse()
                        .unwrap_or_else(|_| usage("invalid --top-p")),
                );
            }
            "--top-k" => {
                default_top_k = Some(
                    value(&args, &mut i, "--top-k")
                        .parse()
                        .unwrap_or_else(|_| usage("invalid --top-k")),
                );
            }
            "--tts-model" => tts_model = Some(value(&args, &mut i, "--tts-model")),
            "--tts-quant" => tts_quant = Some(value(&args, &mut i, "--tts-quant")),
            "--model-name" | "--served-name" => {
                let flag = args[i].clone();
                model_name = Some(value(&args, &mut i, &flag))
            }
            "--kv-cache-type" | "--kv-cache-dtype" => {
                let flag = args[i].clone();
                kv_cache_type = Some(value(&args, &mut i, &flag).to_lowercase());
            }
            "--cache-type-k" | "-ctk" => {
                let flag = args[i].clone();
                kv_cache_type_k = Some(value(&args, &mut i, &flag).to_lowercase());
            }
            "--cache-type-v" | "-ctv" => {
                let flag = args[i].clone();
                kv_cache_type_v = Some(value(&args, &mut i, &flag).to_lowercase());
            }
            "--kv-resident" => {
                let flag = args[i].clone();
                let text = value(&args, &mut i, &flag);
                kv_resident_request = fllm_engine::kv_resident::KvResidentRequest::parse(&text)
                    .unwrap_or_else(|e| usage(&e));
                kv_resident_explicit = true;
            }
            "--speculative" => {
                let source = value(&args, &mut i, "--speculative");
                match source.as_str() {
                    "off" => {
                        speculative_mtp = false;
                        speculative_lookup = 0;
                        speculative_method = Some(fllm_engine::speculative::SpeculativeMethod::Off);
                    }
                    _ => {
                        if let Some(method) = fllm_engine::speculative::SpeculativeMethod::parse(&source) {
                            if let Some(reason) = method.unsupported_reason() {
                                usage(reason);
                            }
                            speculative_method = Some(method);
                        } else {
                            // a bare number is the lookup length of the older syntax
                            speculative_lookup = source.parse().unwrap_or_else(|_| {
                                usage("--speculative expects off, ngram, draft, mtp, suffix or a lookup length")
                            });
                        }
                    }
                }
            }
            "--speculative-model" => {
                draft_model = Some(value(&args, &mut i, "--speculative-model"));
            }
            "--num-speculative-tokens" => {
                spec_tokens_explicit = true;
                num_speculative_tokens = Some(
                    value(&args, &mut i, "--num-speculative-tokens")
                        .parse()
                        .ok()
                        .filter(|n| (1..=32).contains(n))
                        .unwrap_or_else(|| usage("--num-speculative-tokens expects 1 to 32")),
                );
            }
            "--speculative-tree" => {
                let shape = value(&args, &mut i, "--speculative-tree");
                if !matches!(shape.as_str(), "off" | "none" | "0") {
                    usage("--speculative-tree: tree verification needs a tree-attention pass that this engine does not have yet; draft chains are verified (see docs/speculative-decoding.md)");
                }
            }
            "--speculative-min-match" => {
                speculative_min_match = value(&args, &mut i, "--speculative-min-match")
                    .parse()
                    .ok()
                    .filter(|n| (1..=32).contains(n))
                    .unwrap_or_else(|| usage("--speculative-min-match expects 1 to 32"));
            }
            "--speculative-cache-tokens" => {
                speculative_cache_tokens = value(&args, &mut i, "--speculative-cache-tokens")
                    .parse()
                    .ok()
                    .filter(|n| *n >= 1024)
                    .unwrap_or_else(|| usage("--speculative-cache-tokens expects at least 1024"));
            }
            "--lookup-max-t" => {
                lookup_max_tokens = Some(
                    value(&args, &mut i, "--lookup-max-t")
                        .parse()
                        .ok()
                        .filter(|n| (1..=32).contains(n))
                        .unwrap_or_else(|| usage("--lookup-max-t expects 1 to 32")),
                );
            }
            "--spec-min-p" => {
                spec_min_p = value(&args, &mut i, "--spec-min-p")
                    .parse()
                    .ok()
                    .filter(|p: &f32| p.is_finite() && (0.0..=1.0).contains(p))
                    .unwrap_or_else(|| usage("--spec-min-p expects a number from 0 to 1"));
            }
            "--mtp-file" => {
                mtp_file = Some(value(&args, &mut i, "--mtp-file"));
            }
            "--speculative-lookup" | "-sp" => {
                let flag = args[i].clone();
                speculative_lookup = value(&args, &mut i, &flag)
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --speculative-lookup"));
            }
            "--speculative-window" | "-sw" => {
                let flag = args[i].clone();
                speculative_window = value(&args, &mut i, &flag)
                    .parse()
                    .unwrap_or_else(|_| usage("invalid --speculative-window"));
            }
            "-C" | "--pin-cores" | "--p-cores" | "--pin-mask" => {
                let flag = args[i].clone();
                pin_cores = Some(value(&args, &mut i, &flag));
            }
            "--pool-cores" => {
                let flag = args[i].clone();
                let given = value(&args, &mut i, &flag);
                pool_cores = Some(fllm_engine::cpu_topology::parse_core_list(&given).unwrap_or_else(|e| usage(&format!("{flag}: {e}"))));
            }
            "--aux-cpus" => {
                let flag = args[i].clone();
                let given = value(&args, &mut i, &flag);
                aux_cpus = Some(fllm_engine::cpu_topology::parse_core_list(&given).unwrap_or_else(|e| usage(&format!("{flag}: {e}"))));
            }
            "--help" | "-h" => usage(""),
            other => match http.parse_flag(&args, &mut i) {
                Ok(true) => {}
                Ok(false) => usage(&format!("unknown option: {other}")),
                Err(message) => usage(&message),
            },
        }
        i += 1;
    }
    fllm_engine::gpu_expert_cache::configure_elastic(vram_elastic);
    http.apply_environment();
    if let Some(list) = model_name.take() {
        // --model-name NAME[,ALIAS...]: the first is the served name, the others are accepted in the `model` field
        let mut names = list.split(',').map(str::trim).filter(|n| !n.is_empty()).map(str::to_owned);
        model_name = names.next();
        http.model_aliases.extend(names);
    }
    http.validate()?;
    fllm_engine::server::logging::init(&http);
    if model_path.is_none() && env::var_os("FLLM_STUDIO_SETUP").is_some() {
        if let Err(e) = fllm_engine::server::serve_setup(&host, port, None) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let studio_err = |msg: String| -> Result<(), Box<dyn std::error::Error>> {
        if env::var_os("FLLM_STUDIO").is_some() {
            Err(msg.into())
        } else {
            usage(&msg)
        }
    };
    {
        use fllm_engine::speculative::SpeculativeMethod as Method;
        match speculative_method {
            Some(Method::Ngram) => {
                if speculative_lookup == 0 {
                    speculative_lookup = num_speculative_tokens.unwrap_or(5);
                }
            }
            Some(Method::Draft | Method::Dspine | Method::Dflash | Method::Medusa | Method::Eagle | Method::Eagle3) => {
                if draft_model.is_none() {
                    let flag = speculative_method.map(|m| m.name()).unwrap_or("draft");
                    return studio_err(format!("--speculative {flag} needs --speculative-model (or --draft-model)"));
                }
            }
            Some(Method::Mtp) => speculative_mtp = true,
            Some(Method::Suffix) => speculative_suffix = true,
            Some(Method::Off) | None => {}
        }
        if let Some(n) = num_speculative_tokens {
            draft_tokens = n;
        }
        if speculative_method == Some(Method::Off) {
            draft_model = None;
        }
    }
    let model_path = match model_path {
        Some(p) => p,
        None if env::var_os("FLLM_STUDIO").is_some() => return Err("--model is required".into()),
        None => usage("--model is required"),
    };
    if no_calibration {
        fllm_engine::calibrate::set_disabled(true);
    }
    // Stored calibration (`fllm-rs calibrate`) for this model file on this hardware:
    // applied before the model loads, one log line, and only where the user did not
    // type the setting (a typed option always wins). `--no-calibration` ignores it.
    // An explicit `--vram-elastic` start wins over a stored `gpu-expert-cache`: the
    // elastic pool resizes at runtime on top of the planner's leftover, so a stored
    // share from a non-elastic calibration must not shrink it (the typed flag and
    // the environment both count as user choices; the log line names the skip).
    let calibration_applied: Vec<String> = if fllm_engine::calibrate::disabled() {
        Vec::new()
    } else {
        let model_file = std::path::Path::new(&model_path);
        match fllm_engine::calibrate::load(model_file) {
            Some(calibration) => {
                let mut applied = Vec::new();
                for (key, value) in &calibration.settings {
                    let user_wins = match key.as_str() {
                        "threads" => threads_explicit,
                        "prefill-threads" => prefill_threads_explicit,
                        "max-batched-tokens" => batch_explicit,
                        // `--vram-elastic` in force (typed flag, or FLLM_VRAM_ELASTIC)
                        // wins over a stored cache size.
                        "gpu-expert-cache" => gpu_cache_explicit || fllm_engine::gpu_expert_cache::elastic_enabled(),
                        "num-speculative-tokens" => spec_tokens_explicit,
                        "kv-resident" => kv_resident_explicit,
                        _ => false,
                    };
                    if user_wins {
                        continue;
                    }
                    match key.as_str() {
                        "threads" => {
                            if let Ok(n) = value.parse::<i32>() {
                                if n > 0 {
                                    threads = n;
                                    threads_auto = false;
                                    threads_explicit = true;
                                    applied.push(format!("threads={n}"));
                                }
                            }
                        }
                        "prefill-threads" => {
                            if let Ok(n) = value.parse::<usize>() {
                                if n > 0 {
                                    prefill_threads_request = Some(n);
                                    applied.push(format!("prefill-threads={n}"));
                                }
                            }
                        }
                        "max-batched-tokens" => {
                            if let Ok(n) = value.parse::<usize>() {
                                if n > 0 {
                                    max_batched_tokens = n;
                                    batch_explicit = true;
                                    applied.push(format!("max-batched-tokens={n}"));
                                }
                            }
                        }
                        "gpu-expert-cache" => {
                            if let Ok(switch) = fllm_engine::gpu_expert_cache::parse_switch(value) {
                                fllm_engine::gpu_expert_cache::configure(switch);
                                applied.push(format!("gpu-expert-cache={value}"));
                            }
                        }
                        "num-speculative-tokens" => {
                            if let Ok(n) = value.parse::<usize>() {
                                if (1..=32).contains(&n) {
                                    num_speculative_tokens = Some(n);
                                    applied.push(format!("num-speculative-tokens={n}"));
                                }
                            }
                        }
                        "kv-resident" => {
                            if let Ok(request) = fllm_engine::kv_resident::KvResidentRequest::parse(value) {
                                kv_resident_request = request;
                                applied.push(format!("kv-resident={value}"));
                            }
                        }
                        _ => {}
                    }
                }
                applied
            }
            None => Vec::new(),
        }
    };
    if !calibration_applied.is_empty() {
        eprintln!("[fllm-rs] calibration for this model on this machine: {} (remove with `fllm-rs calibrate --model {} --undo`, ignore with --no-calibration)", calibration_applied.join(", "), model_path);
    }

    if asr_model_ref.is_none() && asr_mmproj.is_some() {
        usage("--asr-mmproj needs --asr-model");
    }
    // GLiNER2 span extraction checkpoints (Hub repo id or local directory) are loaded
    // directly from safetensors and served by the extraction server. The kind is
    // decided from config.json (extraction::reference_kind, the same place the
    // import path classifies repositories); anything else takes the ordinary
    // import path below unchanged.
    {
        let reference = model_path.clone();
        let local_dir = std::path::Path::new(&reference);
        let is_extraction = fllm_engine::extraction::reference_kind(&reference, hub_revision.as_deref(), hub_offline)
            .map(|k| k == fllm_engine::extraction::Kind::Extraction)
            .unwrap_or(false)
            || fllm_engine::extraction::is_extraction_dir(local_dir);
        if is_extraction {
            if draft_model.is_some() || !lora_paths.is_empty() || speculative_lookup > 0 || speculative_mtp {
                return Err("draft models, LoRA and speculative decoding do not apply to extraction models".into());
            }
            if diffusion_mode.is_some() || diffusion_max_passes.is_some() || diffusion_threshold.is_some() {
                return Err("the diffusion options do not apply to extraction models".into());
            }
            if asr_model_ref.is_some() {
                return Err(ASR_NEEDS_CHAT.into());
            }
            if tts_model.is_some() {
                return Err("--tts-model does not apply to extraction models (the extraction server serves no /v1/audio/speech)".into());
            }
            if let Some(ref cores) = pin_cores {
                pin_threads_to_cores(cores);
            }
            let mut model = fllm_engine::extraction::load(&reference, threads.max(1) as usize, hub_revision.as_deref(), hub_offline)?;
            model.encoder.set_device(&device)?;
            let inferred = if local_dir.is_dir() {
                local_dir.file_name().and_then(|n| n.to_str()).unwrap_or("gliner2").to_owned()
            } else {
                reference.rsplit('/').next().unwrap_or(&reference).to_owned()
            };
            tracing::info!(
                "GLiNER2 span extraction model (CPU): {} dimensions, {} token context, counting={}, max_width={}",
                model.hidden, model.context, model.counting_layer, model.max_width
            );
            return fllm_engine::extraction::server::serve(
                model,
                ServerConfig {
                    host,
                    port,
                    model_name: model_name.unwrap_or(inferred),
                    http,
                    facts: Default::default(),
                    default_temperature,
                    default_top_p,
                    default_top_k,
                    sampling_defaults: Default::default(),
                    tool_parser: None,
                    reasoning_parser: None,
                    jump_forward: false,
                    mapping: None,
                    slot_save_path: None,
                    diffusion_mode: None,
                    diffusion_max_passes: None,
                    diffusion_threshold: None,
                    tts_model_dir: None,
                    tts_threads: 1,
                    tts_kind: fllm_engine::tts::talker::LinKind::F32,
                    tts_model_preloaded: None,
                    realtime: fllm_engine::server::RealtimeOptions::default(),
                    vision_source: None,
                    vision_idle_unload: std::time::Duration::ZERO,
                    vram_reserve_mib: 0,
                    output_cache: !matches!(std::env::var("FLLM_OUTPUT_CACHE").unwrap_or_else(|_| "exact".to_owned()).to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false" | "none"),
                    prefix_cache: !matches!(std::env::var("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false"),
                    asr_engine: None,
                },
            )
            .map_err(Into::into);
        }
    }
    // `--device cuda:0,vulkan:1,cpu`: the model is split over these devices; `device` names the first one for everything that is not split
    if fllm_engine::parallel::helper::switch().is_on() && fllm_engine::devices::is_list(&device) {
        usage("--moe-expert-helper cannot be combined with a device list (--device a,b): the helper mode keeps every layer on the primary and splits only the experts; use one or the other");
    }
    // Elastic VRAM resizes the primary slot pool's segments at runtime; the
    // helper pool is a second pool on a second device with no segments, so a
    // reserve would silently leave the helper's memory mapped. Refuse the
    // combination at start (docs/vram-elastic.md, docs/multi-gpu.md).
    if fllm_engine::parallel::helper::switch().is_on() && fllm_engine::gpu_expert_cache::elastic_enabled() {
        usage("--vram-elastic cannot be combined with --moe-expert-helper: elastic VRAM releases segments of the primary expert pool only, and the helper pool on the second device would stay mapped behind a reserve; start with one or the other");
    }
    let multi_devices: Option<Vec<(String, usize)>> = if fllm_engine::devices::is_list(&device) {
        let list = fllm_engine::devices::parse_device_list(&device).unwrap_or_else(|e| usage(&e));
        parallel.apply_device_list(&list).unwrap_or_else(|e| usage(&e));
        device = if list[0].0 == "cpu" { "cpu".to_owned() } else { format!("{}:{}", list[0].0, list[0].1) };
        if draft_model.is_some() || speculative_mtp {
            usage("draft-model and MTP speculation are not available with several devices (--device a,b); lookup speculation is");
        }
        Some(list)
    } else {
        None
    };
    if let Err(e) = parallel.validate() {
        usage(&e);
    }
    if parallel.is_parallel() {
        fllm_engine::parallel::config::set_global(parallel.clone());
    }
    // A Qwen3-TTS checkpoint as --model (folder or Hub reference) is a
    // speech model, not a text model: serve speech only on the normal
    // HTTP layer. An explicit --tts-model beside a text model takes the
    // normal path with the checkpoint attached.
    if tts_model.is_none() {
        let is_tts = fllm_engine::tts::loader::is_tts_reference(&model_path, hub_revision.as_deref(), hub_offline);
        if is_tts {
            if asr_model_ref.is_some() {
                return Err(ASR_NEEDS_CHAT.into());
            }
            let dir = fllm_engine::tts::loader::resolve_tts_dir(&model_path, hub_revision.as_deref(), hub_offline).map_err(|e| format!("--model {model_path:?}: {e}"))?;
            let name = model_name.clone().unwrap_or_else(|| {
                dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| dir.display().to_string())
            });
            tracing::info!("Qwen3-TTS checkpoint {}: serving speech only (POST /v1/audio/speech)", dir.display());
            return fllm_engine::server::serve_speech_only(&dir, threads.max(1) as usize, &host, port, name, http.clone(), tts_kind_for(&tts_quant, &import_quant, true)?).map_err(Into::into);
        }
    }
    if embeddings && tts_model.is_some() {
        return Err("--tts-model does not apply to the embeddings encoder server (it serves no /v1/audio/speech)".into());
    }
    // --tts-model beside a text model: load it once now (an unloadable
    // checkpoint stops the start instead of answering 500s) and hand the
    // loaded model to the server state; it is not loaded a second time.
    let tts_preloaded: Option<std::sync::Arc<fllm_engine::tts::TtsModel>> = if tts_model.is_some() {
        let tts_dir = tts_model_dir_for(std::path::Path::new(&model_path), tts_model.as_deref(), hub_revision.as_deref(), hub_offline)?;
        match &tts_dir {
            Some(dir) => {
                let (tk, pk) = tts_kind_for(&tts_quant, &import_quant, false)?.kinds_for();
                let m = fllm_engine::tts::loader::load_tts_dir_kinds(dir, threads.max(1) as usize, tk, pk)
                    .map_err(|e| format!("--tts-model {}: {e}", dir.display()))?;
                tracing::info!("TTS checkpoint {} attached for POST /v1/audio/speech", dir.display());
                Some(std::sync::Arc::new(m))
            }
            None => None,
        }
    } else {
        None
    };
    let mut path = fllm_engine::import::prepare(
        &model_path,
        &fllm_engine::import::ImportOptions {
            revision: hub_revision.clone(),
            offline: hub_offline,
            quant: import_quant.clone(),
            outtype: import_outtype.clone(),
            direct: import_direct,
            no_direct: import_no_direct,
        },
    )?;
    if path.is_dir() && !fllm_engine::import::is_direct(&path) {
        let mut ggufs = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&path) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("gguf"))
                        .unwrap_or(false)
                {
                    ggufs.push(p);
                }
            }
        }
        if let Some(chosen) = ggufs
            .iter()
            .find(|p| p.to_string_lossy().to_lowercase().contains("q4_k_m"))
            .or_else(|| ggufs.first())
        {
            tracing::info!(
                "Resolved checkpoint directory '{}' to GGUF model '{}'",
                path.display(),
                chosen.display()
            );
            path = chosen.clone();
        } else {
            return Err(format!(
                "directory '{}' contains neither a .gguf model nor a checkpoint (config.json with model.safetensors or pytorch_model.bin)",
                path.display()
            )
            .into());
        }
    }
    // `--asr-model`: resolve the recogniser reference now (the same file,
    // hf://, owner/repo[:quant] and catalog aliases as --model) so its
    // memory reserve can join the device plan below. Building the engine
    // happens after the main model; a file that is not a recogniser is
    // refused there with a clear error.
    let asr_path: Option<std::path::PathBuf> = match &asr_model_ref {
        Some(reference) => Some(fllm_engine::import::prepare(
            reference,
            &fllm_engine::import::ImportOptions {
                revision: hub_revision.clone(),
                offline: hub_offline,
                quant: import_quant.clone(),
                outtype: import_outtype.clone(),
                direct: import_direct,
                no_direct: import_no_direct,
            },
        )?),
        None => None,
    };
    let asr_reserve: u64 = if device == "cpu" {
        0
    } else {
        asr_path
            .as_ref()
            .map(|p| {
                let bytes: u64 = if p.is_dir() {
                    std::fs::read_dir(p).ok().into_iter().flatten().flatten().filter_map(|e| e.metadata().ok().filter(|m| m.is_file()).map(|m| m.len())).sum()
                } else {
                    std::fs::metadata(p).map_or(0, |m| m.len())
                };
                bytes + bytes / 16 + (512 << 20)
            })
            .unwrap_or(0)
    };
    let direct_load = fllm_engine::import::is_direct(&path);
    let inferred_name = if direct_load {
        fllm_engine::import::direct_model_name(&path)
    } else {
        path.file_stem()
            .and_then(|x| x.to_str())
            .map(fllm_engine::import::display_name)
            .unwrap_or("fllm-model")
            .to_owned()
    };

    // a checkpoint loaded directly is built once here and shared with the model (a GGUF file is cheap to map again)
    let mapping = fllm_engine::import::open_model(&path)?;
    let facts = fllm_engine::server::ModelFacts::from_gguf(&path, &mapping);
    let is_encoder = mapping
        .index()
        .metadata
        .get("general.architecture")
        .and_then(serde_json::Value::as_str)
        == Some("bert")
        || (mapping.index().metadata.get("general.architecture").and_then(serde_json::Value::as_str) == Some("modern-bert")
            && mapping.index().metadata.get("modern-bert.decision.type").and_then(serde_json::Value::as_str) == Some("laya"));
    // `--device npu` with an Intel NPU: the host decoder runs the model and sends the long prompt projections to the NPU
    #[cfg(feature = "npu-openvino")]
    if let Some(rerouted) = fllm_engine::backend::npu::host::route_device(&device) {
        device = rerouted;
    }
    // fail early on a malformed or impossible --device, before the model is read; `vulkan:1` counts the devices of that backend
    let device_chain = fllm_engine::devices::device_candidates(&device)?;
    if device == "cpu" {
        tracing::info!("Using explicit CPU runtime.");
    }

    if is_encoder {
        if draft_model.is_some()
            || !lora_paths.is_empty()
            || speculative_lookup > 0
            || speculative_mtp
        {
            return Err("draft models, LoRA and speculative decoding apply to decoder models, not BERT encoders".into());
        }
        if asr_model_ref.is_some() {
            return Err(ASR_NEEDS_CHAT.into());
        }
        if tts_model.is_some() {
            return Err("--tts-model runs beside a chat model; encoder servers have no route for speech".into());
        }
        if let Some(ref cores) = pin_cores {
            pin_threads_to_cores(cores);
        }
        // LAYA (modern-bert with a decision head) is served by its own encoder server path.
        if mapping.index().metadata.get("general.architecture").and_then(serde_json::Value::as_str) == Some("modern-bert") {
            // Record the thread choice BEFORE the model loads its pool: this
            // path returned before the decoder path's record() ever ran, so
            // --threads was silently ignored (the pool built at the default
            // count) and --pool-cores never placed its workers.
            {
                let topology = fllm_engine::cpu_topology::detect();
                if let Some(cores) = &pool_cores {
                    fllm_engine::cpu_placement::record(fllm_engine::cpu_placement::Placement {
                        layout: "pool-cores".to_owned(),
                        cores: cores.clone(),
                        source: "--pool-cores",
                    });
                    let mut c = thread_choice(topology, cores.len().max(1), "--pool-cores", format!("--pool-cores {}", fllm_engine::cpu_topology::format_core_list(cores)), cores.clone(), "pool-cores".to_owned(), topology.default_threads());
                    c.prefill = cores.len().max(1);
                    fllm_engine::cpu_threads::record(c);
                } else if !threads_auto {
                    let mut c = thread_choice(topology, threads.max(1) as usize, "flag", "--threads".into(), Vec::new(), "none".to_owned(), topology.default_threads());
                    c.prefill = threads.max(1) as usize;
                    fllm_engine::cpu_threads::record(c);
                } else if device == "cpu" {
                    let hidden = mapping.index().metadata.get("modern-bert.embedding_length").and_then(serde_json::Value::as_u64).unwrap_or(1024) as usize;
                    let choice = fllm_engine::cpu_threads::tune(&mapping, hidden);
                    fllm_engine::cpu_threads::record(choice);
                }
            }
            let tokenizer = fllm_engine::tokenizer::TokenizerBundle::from_gguf(&mapping)?;
            return fllm_engine::encoder_laya_server::serve(mapping, tokenizer, ServerConfig {
                host,
                port,
                model_name: model_name.unwrap_or(inferred_name),
                http,
                facts,
                default_temperature,
                default_top_p,
                default_top_k,
                sampling_defaults: Default::default(),
                tool_parser: None,
                reasoning_parser: None,
                jump_forward: false,
                mapping: None,
                diffusion_mode: None,
                diffusion_max_passes: None,
                diffusion_threshold: None,
                realtime: fllm_engine::server::RealtimeOptions::default(),
                slot_save_path: slot_save_path.clone(),
                tts_model_dir: None,
                tts_threads: 1,
                tts_kind: fllm_engine::tts::talker::LinKind::Bf16,
                tts_model_preloaded: None,
                asr_engine: None,
                vision_source: None,
                vision_idle_unload: std::time::Duration::ZERO,
                vram_reserve_mib: 0,
                    output_cache: !matches!(std::env::var("FLLM_OUTPUT_CACHE").unwrap_or_else(|_| "exact".to_owned()).to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false" | "none"),
                    prefix_cache: !matches!(std::env::var("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false"),
            })
            .map_err(Into::into);
        }
        let mut encoder = if direct_load {
            fllm_engine::encoder::BertEncoder::from_mapping(mapping.with_tensor_aliases(&[])?, threads.max(1) as usize, pooling)?
        } else {
            fllm_engine::encoder::BertEncoder::load(path.to_str().ok_or("invalid model path")?, threads.max(1) as usize, pooling)?
        };
        encoder.set_device(&device)?;
        if batch_explicit {
            fllm_engine::encoder_server::set_max_batched_tokens(max_batched_tokens);
        }
        tracing::info!(
            "Independent Rust BERT encoder: {} dimensions, {} token context, pooling={}",
            encoder.hidden, encoder.context, encoder.default_pooling
        );
        return fllm_engine::encoder_server::serve(
            encoder,
            ServerConfig {
                host,
                port,
                model_name: model_name.unwrap_or(inferred_name),
                http: http.clone(),
                facts,
                default_temperature,
                default_top_p,
                default_top_k,
                sampling_defaults: Default::default(),
                tool_parser: None,
                reasoning_parser: None,
                jump_forward: false,
                mapping: None,
                diffusion_mode: None,
                diffusion_max_passes: None,
                diffusion_threshold: None,
                slot_save_path: slot_save_path.clone(),
                tts_model_dir: tts_model_dir_for(&path, tts_model.as_deref(), hub_revision.as_deref(), hub_offline)?,
                tts_threads: threads.max(1) as usize,
                tts_kind: tts_kind_for(&tts_quant, &import_quant, false)?,
                tts_model_preloaded: tts_preloaded.clone(),
                realtime: fllm_engine::server::RealtimeOptions {
                    max_sessions: http.realtime_max_sessions,
                    idle_timeout: http.realtime_idle_timeout,
                    write_timeout: http.realtime_write_timeout,
                },
                vision_source: None,
                vision_idle_unload: std::time::Duration::ZERO,
                vram_reserve_mib: 0,
                    output_cache: !matches!(std::env::var("FLLM_OUTPUT_CACHE").unwrap_or_else(|_| "exact".to_owned()).to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false" | "none"),
                    prefix_cache: !matches!(std::env::var("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false"),
                asr_engine: None,
            },
        )
        .map_err(Into::into);
    }
    if embeddings || pooling.is_some() {
        return Err("--embeddings/--pooling selects a dedicated Rust BERT encoder; decoder models already expose contextual embedding endpoints".into());
    }
    let (selected_backend, selected_index) = device_chain[0].clone();
    if fllm_engine::devices::is_auto(&device) {
        tracing::info!("--device auto: {}", fllm_engine::devices::describe_chain(&device_chain));
    }
    let plan_device = plan_target(&selected_backend, selected_index);
    let tokenizer = TokenizerBundle::from_gguf(&mapping)?;
    // sampling defaults of the model (--generation-config) sit below the command line: --temp, --top-p, --top-k, --min-p
    // and --repeat-penalty win over them, a request field wins over everything
    let (model_defaults, model_defaults_origin) = fllm_engine::server::gencfg::GenerationDefaults::resolve(
        &generation_source,
        &mapping.index().metadata,
        &path,
    )?;
    if model_defaults.is_empty() {
        tracing::info!("sampling defaults of the model: {model_defaults_origin}; requests without temperature use the OpenAI default (temperature 1.0)");
    } else {
        tracing::info!("sampling defaults of the model ({model_defaults_origin}): {}", model_defaults.describe());
    }
    default_temperature = default_temperature.or(model_defaults.temperature);
    default_top_p = default_top_p.or(model_defaults.top_p);
    default_top_k = default_top_k.or(model_defaults.top_k);
    if let Some(v) = model_defaults.min_p {
        sampling_options.entry("min_p".to_owned()).or_insert(serde_json::json!(v));
    }
    if let Some(v) = model_defaults.repetition_penalty {
        if !sampling_options.contains_key("repeat_penalty") {
            sampling_options.insert("repeat_penalty".to_owned(), serde_json::json!(v));
        }
    }
    let sampling_defaults = fllm_engine::parameters::parse_sampling(
        &serde_json::Value::Object(sampling_options),
        Default::default(),
        tokenizer.vocab_size(),
    )?;
    let eos_ids = tokenizer
        .eos_ids()
        .iter()
        .map(|id| i64::from(*id))
        .collect();
    if let Some(ref cores) = pin_cores {
        pin_threads_to_cores(cores);
    }
    // --pool-cores / --aux-cpus: validated now, so a bad core fails before the model load; the placement itself
    // is recorded with the thread choice below (the pools are built with the runtime, after the tune).
    if pool_cores.is_some() || aux_cpus.is_some() {
        let topology = fllm_engine::cpu_topology::detect();
        if let Err(e) = fllm_engine::cpu_placement::from_lists(topology, pool_cores.as_deref(), aux_cpus.as_deref()) {
            return Err(e.into());
        }
    }
    // --ctx auto: the model's trained context, capped where it cannot be planned. A GPU run starts from the trained
    // context (at most 32768; the block tables grow with it) and the memory planner below lowers it to what fits; on the
    // CPU nothing plans the KV cache, so the cap is 8192.
    let on_gpu = plan_device.as_ref().is_some_and(|d| d.dev_type != DeviceType::Cpu)
        || multi_devices.as_ref().is_some_and(|list| list.iter().any(|(backend, _)| backend != "cpu"));
    // every backend that takes part (the split runs on several)
    let run_backends: Vec<String> = multi_devices.as_ref().map_or_else(|| vec![selected_backend.clone()], |list| list.iter().map(|(b, _)| b.clone()).collect());
    let (mut context, context_origin) = match context_request {
        Some(n) => (n, "--ctx".to_owned()),
        None => {
            let cap = if on_gpu { 32768 } else { 8192 };
            let trained = facts.trained_context;
            (if trained == 0 { cap.min(8192) } else { trained.min(cap) }, format!("auto: trained context {}, cap {cap}", if trained == 0 { "unknown".to_owned() } else { trained.to_string() }))
        }
    };
    let requested_context = context;
    if max_seqs_auto {
        // GPU pools are cut to the device's memory below; the CPU keeps the default pool
        max_sequences = if matches!(selected_backend.as_str(), "cpu" | "npu") { 16 } else { 256 };
    }
    let mut model = if direct_load {
        GgufModel::from_mapping(mapping.with_tensor_aliases(&[])?, context, max_sequences, threads)?
    } else {
        GgufModel::load(path.to_str().unwrap(), context, max_sequences, threads)?
    };
    {
        let topology = fllm_engine::cpu_topology::detect();
        // --pool-cores wins over every other choice of the thread count: the list is then exactly the workers,
        // one per core, pinned. --threads N with --pool-cores M uses M (the list is the stronger statement).
        let mut choice = if let Some(cores) = &pool_cores {
            if pin_cores.is_some() {
                tracing::warn!("--pin-cores and --pool-cores both given: --pool-cores places the workers, --pin-cores restricts the whole process");
            }
            thread_choice(topology, cores.len().max(1), "--pool-cores", format!("--pool-cores {}", fllm_engine::cpu_topology::format_core_list(cores)), cores.clone(), format!("pool-cores {}", fllm_engine::cpu_topology::format_core_list(cores)), topology.default_threads())
        } else if !threads_auto {
            if selected_backend == "cpu" && pin_cores.is_none() {
                fllm_engine::cpu_threads::place_explicit(threads as usize);
            }
            { let mut c = thread_choice(topology, threads as usize, "flag", "--threads".into(), Vec::new(), format!("threads {}", threads), topology.default_threads()); c.prefill = threads as usize; c }
        } else if selected_backend == "cpu" && pin_cores.is_none() {
            fllm_engine::cpu_threads::tune(model.mapping(), model.hidden_size())
        } else {
            { let mut c = thread_choice(topology, threads as usize, "policy", "not running on the CPU, or --pin-cores given".into(), Vec::new(), "none".to_owned(), threads as usize); c.prefill = threads as usize; c }
        };
        // --prefill-threads (typed, or a stored calibration value): the prompt pool is exactly this count.
        // The model keeps at least the decode count (`prefill_threads()` clamps), so a smaller value still
        // lands on the decode count it runs with.
        if let Some(n) = prefill_threads_request {
            choice.prefill = n;
            choice.detail = format!("{}; --prefill-threads {}", choice.detail, n);
        }
        // record the placement before the runtime is built (it builds the pools), including the aux set
        if pool_cores.is_some() {
            fllm_engine::cpu_placement::record(fllm_engine::cpu_placement::Placement {
                layout: choice.layout.clone(),
                cores: choice.layout_cores.clone(),
                source: "--pool-cores",
            });
        }
        if let Some(aux) = &aux_cpus {
            fllm_engine::cpu_placement::record_aux(aux.clone());
        } else if !choice.layout_cores.is_empty() {
            // pinned workers and no list: keep the engine's own non-worker threads off the worker cores
            // (SMT siblings and spare cores first; never a core a worker sits on)
            fllm_engine::cpu_placement::record_aux(fllm_engine::cpu_placement::auto_aux_cores(topology, &choice.layout_cores));
        }
        threads = choice.threads as i32;
        model.set_threads(threads);
        model.set_prefill_threads(choice.prefill as i32);
        let prompts = if choice.prefill > choice.threads { format!("; {} for prompts", choice.prefill) } else { String::new() };
        tracing::info!("threads: {}{prompts} [{}: {}]", fllm_engine::cpu_threads::summary_with_layout(&choice, topology), choice.source, choice.detail);
        fllm_engine::cpu_threads::record(choice);
    }
    if context_request.is_none() {
        // --ctx auto lets a single sequence grow to the trained length; it does not enlarge the memory: the KV pool keeps the
        // size of the former default (max-seqs x 4096 tokens), never below one full-length sequence
        let former_default = (max_sequences * 4096).div_ceil(model.block_size());
        if model.pool_blocks() > former_default {
            model.set_pool_blocks(former_default);
        }
    }
    // what changes the weights after loading belongs to the identity of the KV blocks
    let lora_identity = lora_paths.clone();
    for (adapter, scale) in lora_paths {
        let count = model.apply_lora(&adapter, scale)?;
        tracing::info!("Merged LoRA {adapter} at scale {scale}: {count} F32 projections");
    }
    let parse_format = |flag: &str, name: &Option<String>| -> Result<KvFormat, String> {
        match name {
            None => Ok(KvFormat::F16),
            Some(n) => KvFormat::parse(n)
                .ok_or_else(|| format!("unknown KV cache type '{n}' for {flag} (supported: auto, {})", KvFormat::NAMES)),
        }
    };
    let kv_both = kv_cache_type.clone();
    let key_format = parse_format("--cache-type-k", &kv_cache_type_k.clone().or_else(|| kv_both.clone()))?;
    let value_format = parse_format("--cache-type-v", &kv_cache_type_v.clone().or(kv_both))?;
    let kv_description = if key_format == value_format {
        key_format.name().to_owned()
    } else {
        format!("keys {} / values {}", key_format.name(), value_format.name())
    };
    if run_backends.iter().any(|b| matches!(b.as_str(), "vulkan" | "dx12" | "metal" | "opengl" | "gl")) && !(key_format == value_format && key_format.is_legacy()) {
        return Err(format!(
            "the {device} backend only supports the f16 and q8_0 KV cache (requested {kv_description}); use --device cuda or --device cpu for the other formats"
        )
        .into());
    }
    if key_format != value_format || !key_format.is_legacy() {
        let (kh, hd, vd) = (model.config().kv_heads, model.config().head_dim, model.config().value_dim);
        let ratio = (key_format.bytes_per_slot(kh, hd) + value_format.bytes_per_slot(kh, vd)) as f64
            / (KvFormat::F16.bytes_per_slot(kh, hd) + KvFormat::F16.bytes_per_slot(kh, vd)) as f64;
        tracing::info!("Activated {kv_description} KV cache ({:.0}% of the FP16 KV memory)", ratio * 100.0);
        for format in [key_format, value_format] {
            if let Some(note) = format.experimental_note() {
                tracing::warn!("{} KV cache is experimental: {note}", format.name());
            }
        }
        if let Some(note) = key_format.key_accuracy_note() {
            tracing::warn!("{} keys: {note}", key_format.name());
        }
    } else if key_format == KvFormat::F16 {
        tracing::info!("Using standard FP16 KV cache");
    } else {
        tracing::info!("Activated quantized Q8_0 KV cache (47% memory reduction)");
    }
    model.set_kv_formats(key_format, value_format);
    // FLLM_MLA=latent: cache the compressed latents of multi-head latent attention instead of the rebuilt per-head keys and values (CUDA only)
    if model.config().mla.is_some() && fllm_engine::mla_latent::mode_from_env() == fllm_engine::mla_latent::MlaMode::Latent && multi_devices.is_some() {
        eprintln!("[fllm-rs] warning: FLLM_MLA=latent is not used with several devices; keeping the expanded MLA cache");
    } else if model.config().mla.is_some() && fllm_engine::mla_latent::mode_from_env() == fllm_engine::mla_latent::MlaMode::Latent {
        match latent_mla_unavailable(&model, &selected_backend, selected_index, key_format, value_format) {
            None => {
                model.enable_mla_latent()?;
                eprintln!("[fllm-rs] Activated the latent MLA cache (FLLM_MLA=latent): {} values per token and layer, pages of {} tokens", model.config().head_dim, model.block_size());
            }
            Some(why) => eprintln!("[fllm-rs] warning: FLLM_MLA=latent is not used ({why}); keeping the expanded MLA cache"),
        }
    }
    if speculative_lookup > 0 {
        tracing::info!(
            "Activated speculative lookahead (k={}, window={}; stochastic and grammar-constrained requests speculate too)",
            speculative_lookup, speculative_window
        );
    }
    // A draft model lives on the same device as the target and has its own weights and KV pool: take its memory out of the budget
    // the target's plan may use.
    let draft_path = match &draft_model {
        Some(spec) => Some(fllm_engine::import::prepare(
            spec,
            &fllm_engine::import::ImportOptions {
                revision: hub_revision.clone(),
                offline: hub_offline,
                quant: None,
                outtype: None,
                direct: import_direct,
                no_direct: import_no_direct,
            },
        )?),
        None => None,
    };
    let draft_reserve: u64 = if device == "cpu" {
        0
    } else {
        draft_path
            .as_ref()
            .map(|p| {
                if p.is_dir() {
                    std::fs::read_dir(p)
                        .ok()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .filter_map(|e| e.metadata().ok().filter(|m| m.is_file()).map(|m| m.len()))
                        .sum()
                } else {
                    std::fs::metadata(p).map_or(0, |m| m.len())
                }
            })
            .filter(|&bytes| bytes > 0)
            .map_or(0, |bytes| bytes + bytes / 16 + (256 << 20))
    };
    let draft_reserve = draft_reserve + asr_reserve;
    let mut single_device_plan: Option<fllm_engine::backend::memory::MemoryPlan> = None;
    // Piece in force before the automatic planner raised it (0 = the planner
    // raised nothing this start): handed to the runtime below, where it arms
    // and floors the busy cap.
    let mut piece_floor_for_runtime = 0usize;
    if let Some(list) = &multi_devices {
        // `--tensor-parallel auto`: with the model known, choose tensor / pipeline / expert parallelism for a node of identical large GPUs
        if parallel.tp_auto {
            let weight_bytes = fllm_engine::backend::memory::device_weight_bytes(&model.mapping().index().tensors, &list[0].0);
            match fllm_engine::parallel::cluster_plan::apply_auto(&mut parallel, model.config(), weight_bytes, list, gpu_memory_utilization, model.max_context()) {
                Ok(Some(text)) => {
                    eprintln!("[fllm-rs] {text}");
                    parallel.validate().map_err(|e| format!("--tensor-parallel auto: {e}"))?;
                }
                Ok(None) => {}
                Err(e) => eprintln!("[fllm-rs] --tensor-parallel auto: {e}; keeping the device-based choice"),
            }
        }
        // Split the layers over the listed devices in proportion to their memory and speed; the KV pool is one block table that every
        // stage holds for its own layers, so it has as many blocks as the smallest stage can hold.
        let listed = fllm_engine::backend::memory::plan_device_list(
            &model,
            list,
            parallel.tp,
            gpu_memory_utilization,
            &parallel.split_ratio,
            draft_reserve,
            max_batched_tokens,
        )?;
        let plan = listed.plan.clone();
        if plan.context_blocks > 0 {
            let fit = plan.context_blocks * model.block_size();
            tracing::warn!(
                "a context of {} tokens needs more KV cache than the devices have left; using {fit} tokens (--ctx; --kv-cache-type q8_0 or fp8_e4m3 roughly doubles it)",
                model.max_context()
            );
            model.limit_context(fit);
            context = model.max_context();
        }
        if plan.kv_blocks < model.pool_blocks() {
            tracing::info!("KV pool limited to {} of {} blocks to fit the devices ({} tokens)", plan.kv_blocks, model.pool_blocks(), plan.kv_blocks * model.block_size());
            model.set_pool_blocks(plan.kv_blocks);
        }
        for line in listed.describe(model.block_size()) {
            tracing::info!("{line}");
        }
        parallel.stage_ranges = plan.ranges();
        parallel.validate().map_err(|e| format!("layer split: {e}"))?;
        fllm_engine::parallel::config::set_global(parallel.clone());
        #[cfg(feature = "cuda")]
        fllm_engine::backend::cuda::set_marlin_q4k_enabled(false);
    } else if device != "cpu" {
        // Size the KV pool to the device: every sequence gets its full context only if it fits
        let target_dev = plan_device.as_ref();
        if let Some(d) = target_dev {
            if d.dev_type != DeviceType::Cpu {
                // an integrated GPU has no memory of its own: what it may use is what the system has left, not what the driver reports
                let unified = d.dev_type == DeviceType::IntegratedGpu;
                // (FLLM_NO_HOST_MEMORY_CLAMP=1 trusts the device's own figure: on a machine whose BIOS or driver reserves a large block of the RAM for the GPU,
                // that block is not part of the memory the system still has free, and clamping to the system's figure would hide it)
                let host_clamp = unified && !std::env::var("FLLM_NO_HOST_MEMORY_CLAMP").is_ok_and(|v| !v.is_empty() && v != "0");
                let host_total = fllm_engine::devices::host_total_memory_bytes();
                let device_free_raw = if host_clamp {
                    fllm_engine::backend::memory::unified_device_budget(d.free_memory_bytes, fllm_engine::devices::host_free_memory_bytes(), host_total)
                } else {
                    d.free_memory_bytes
                };
                // the figure moves by tens of megabytes between two starts of the same machine (page cache, a browser tab, the compositor); a plan that
                // flips between "every layer on the device" and "some feed-forward weights on the host" on such noise decodes up to three times slower
                // in one of the runs. The memory the plan may use is therefore taken in steps of 256 MiB (rounded down).
                let device_free = plan_memory_step(device_free_raw);
                tracing::info!(
                    "memory for the plan: {} MiB free on {} (device reports {} MiB{}), taken as {} MiB",
                    device_free_raw >> 20,
                    d.name,
                    d.free_memory_bytes >> 20,
                    if host_clamp { ", clamped to the free system memory less a reserve: the device shares the RAM of the host" } else { "" },
                    device_free >> 20
                );
                // --kv-resident (typed option, no env bridge): resolve the
                // window BEFORE the memory plan chooses pool size and
                // offloaded layers, so freed device bytes go to weights.
                // Auto engages only when the complete KV does not fit beside
                // the weights; the verdict needs a first unwindowed pass,
                // compared against the logical pool: fits iff the unwindowed
                // plan's device KV would hold the complete pool.
                let kv_bytes_per_block = fllm_engine::kv_geometry::bytes_per_token(model.config(), key_format, value_format) * model.block_size() as u64;
                let weights_in_ram = model.mapping().index().tensors.iter().map(|t| fllm_engine::backend::memory::device_tensor_bytes(t, &selected_backend)).sum::<u64>();
                let kv_host_budget = fllm_engine::kv_resident::host_budget_bytes(weights_in_ram);
                let kv_complete_fits = match fllm_engine::backend::memory::MemoryPlan::plan_for_device(&model, device_free.saturating_sub(draft_reserve), d.total_memory_bytes, gpu_memory_utilization, Some(&gpu_layers), max_batched_tokens, &selected_backend) {
                    Ok(first) => first.kv_block_count >= model.pool_blocks(),
                    Err(_) => false,
                };
                let kv_window_blocks: Option<usize> = match kv_resident_request {
                    fllm_engine::kv_resident::KvResidentRequest::Off => None,
                    req => {
                        // Indexer flags from the model file: Qwen4 carries
                        // indexer metadata in the GGUF, MLA sparse models
                        // carry indexer metadata in the config. Reading them
                        // here lets the planner classify sparse layers before
                        // attach (the decoder re-checks with loaded tensors).
                        let flags = fllm_engine::kv_resident::indexer_flags_from_model(&model);
                        match fllm_engine::kv_resident::plan_window_sized(req, model.config(), &flags, model.pool_blocks(), model.block_size(), kv_bytes_per_block, kv_host_budget, kv_complete_fits) {
                            Ok(Some((plan, how))) => {
                                tracing::info!("{how}: window {} blocks ({:.3} GB on the device), complete copy {:.3} GB in host RAM, freed {:.3} GB (planned before pool/offload choices)", plan.window_blocks, plan.window_bytes() as f64 / 1e9, plan.host_bytes() as f64 / 1e9, plan.freed_bytes() as f64 / 1e9);
                                Some(plan.window_blocks)
                            }
                            Ok(None) => {
                                if req == fllm_engine::kv_resident::KvResidentRequest::Auto {
                                    tracing::info!("--kv-resident auto stays off: auto stays off until a card measurement shows a gain for the model family, and the host copy does not fit in the free host RAM (cgroup-aware budget)");
                                }
                                None
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                };
                let plan_for = |m: &GgufModel, tokens: usize| {
                    fllm_engine::backend::memory::MemoryPlan::plan_for_device_windowed(
                        m,
                        device_free.saturating_sub(draft_reserve),
                        d.total_memory_bytes,
                        gpu_memory_utilization,
                        Some(&gpu_layers),
                        tokens,
                        &selected_backend,
                        kv_window_blocks,
                    )
                };
                let mut planned = plan_for(&model, max_batched_tokens);
                if let Err(e) = &planned {
                    // (a discrete card reports an allocation error if the upload does not fit; a device that shares the RAM would start copying and push
                    // the machine into swap, so it refuses here)
                    if unified && host_clamp {
                        return Err(format!(
                            "{e}; the {} shares the {} MiB of system memory ({} MiB free), so there is no room for this model next to the system. Use a smaller quantization, a shorter --ctx or the CPU",
                            d.name,
                            host_total >> 20,
                            fllm_engine::devices::host_free_memory_bytes() >> 20
                        )
                        .into());
                    }
                    tracing::warn!("memory plan for the device failed: {e}");
                }
                if unified && host_clamp {
                    let weights: u64 = model.mapping().index().tensors.iter().map(|t| fllm_engine::backend::memory::device_tensor_bytes(t, &selected_backend)).sum();
                    let over = fllm_engine::backend::memory::unified_oversubscription(weights, host_total);
                    if over > 0 {
                        tracing::warn!(
                            "the weights are {} MiB larger than the {} MiB of system memory that {} shares with the host: the part that stays in the model file is read from the disk again and again (expect seconds per token); a smaller quantization avoids that",
                            over >> 20,
                            host_total >> 20,
                            d.name
                        );
                    }
                }
                // A model with a recurrent state (Qwen3.5, Qwen3-Next, Mamba hybrids ...) keeps two states per sequence slot on the device: for 16 slots that is
                // more than a gigabyte, enough to push the feed-forward weights of two thirds of the layers out of an 8 GB card, where they then run on the CPU
                // (the model "is in the GPU memory but runs on the CPU"). The number of slots is lowered, as far as it takes, before any layer is given up.
                if !max_seqs_explicit && fllm_engine::backend::memory::recurrent_state_bytes(&model) > 0 {
                    let wanted_ok = |p: &fllm_engine::backend::memory::MemoryPlan| {
                        p.offload_layers == p.total_layers || (context_request.is_none() && p.all_on_device_kv_blocks >= 256)
                    };
                    if let Ok(first) = planned.clone() {
                        if !wanted_ok(&first) {
                            let original = model.max_sequences();
                            let saved = model.sequences_state();
                            let reserve_mib = fllm_engine::backend::memory::recurrent_state_bytes(&model) >> 20;
                            let mut best: Option<(usize, usize, fllm_engine::backend::memory::MemoryPlan)> = None;
                            for n in [8usize, 4, 2, 1].into_iter().filter(|n| *n < original) {
                                model.set_sequences(n, saved.1);
                                if let Ok(p) = plan_for(&model, max_batched_tokens) {
                                    let good = wanted_ok(&p);
                                    if good || best.as_ref().is_none_or(|(layers, _, _)| p.offload_layers > *layers) {
                                        best = Some((p.offload_layers, n, p));
                                    }
                                    if good {
                                        break;
                                    }
                                }
                            }
                            match best {
                                Some((layers, n, plan)) if layers > first.offload_layers || wanted_ok(&plan) => {
                                    model.set_sequences(n, saved.1);
                                    max_sequences = n;
                                    tracing::info!(
                                        "{original} sequence slots would reserve {reserve_mib} MiB of recurrent states on the device and leave {} of {} layers there; {n} slots (--max-seqs N sets it) keep {} of {} layers on the device",
                                        first.offload_layers,
                                        first.total_layers,
                                        plan.offload_layers,
                                        plan.total_layers
                                    );
                                    planned = Ok(plan);
                                }
                                _ => model.set_sequences(saved.0, saved.1),
                            }
                        }
                    }
                }
                if let Ok(p) = &planned {
                    // the pool must hold one sequence of the full context: otherwise lower the context instead of failing
                    // (and with an automatic context, also when the full context would only fit next to some layers whose feed-forward weights
                    // then stream from the host: a window of 4096 tokens or more with every layer on the device decodes two to three times faster;
                    // `--ctx N` keeps the longer window and the offload)
                    let speed_first = context_request.is_none() && p.offload_layers < p.total_layers && p.all_on_device_kv_blocks >= 256 && kv_window_blocks.is_none();
                    if fllm_engine::backend::memory::serve_plan_decision(p, model.table_stride(), model.pool_blocks(), kv_window_blocks.is_some(), context_request.is_none()).lower_context {
                        // keep every layer on the device (decode speed) when that still leaves a usable window; when not even that fits, a context
                        // of 8192 tokens at most (512 blocks of 16): every block above it costs feed-forward weights that then stream from the host,
                        // and a model that is too big for the device is slow enough already (--ctx asks for more)
                        let blocks = if p.all_on_device_kv_blocks >= 256 { p.all_on_device_kv_blocks } else { p.kv_block_count.min(512) };
                        let fit = blocks * model.block_size();
                        if speed_first && p.kv_block_count >= model.table_stride() {
                            tracing::info!(
                                "context lowered from {} to {} tokens so that every layer stays on the device (decode speed); --ctx {} keeps the long window and moves the feed-forward weights of some layers to host memory",
                                model.max_context(),
                                fit,
                                model.max_context()
                            );
                        } else {
                            tracing::warn!(
                                "a context of {} tokens needs more KV cache than the device has left; using {} tokens (--ctx; --kv-cache-type q8_0 or fp8_e4m3 roughly doubles it)",
                                model.max_context(),
                                fit
                            );
                        }
                        model.limit_context(fit);
                        context = model.max_context();
                        planned = plan_for(&model, max_batched_tokens);
                    }
                }
                if let Ok(first) = planned {
                    // weights in host memory are streamed to the device per batch: bigger batches amortise the transfer
                    // (the activations of such a batch are part of the plan)
                    // (an integrated GPU reads host memory directly: nothing is streamed, so the large batches would only cost scratch memory)
                    let plan = if first.offload_layers < first.total_layers && !batch_explicit && !unified && max_batched_tokens < 2048 {
                        max_batched_tokens = 2048;
                        plan_for(&model, max_batched_tokens).unwrap_or(first)
                    } else if !batch_explicit && max_batched_tokens < 1024 {
                        // prompt chunks of 1024 tokens fill the GEMM tiles better (NVFP4 prompts +8 %); a discrete card that serves
                        // several sequences takes 2048 (the prompts of several users need half the steps, as with vLLM's default
                        // budget); either only if the plan stays the same apart from a little less KV cache
                        // (a pool that still holds the context twice over is enough: with --ctx times --max-seqs asked for, the pool is limited by the
                        // device whatever the chunk size, and 90 % of "all the memory" would never be kept)
                        let block_tokens = model.block_size();
                        let keeps = |bigger: &fllm_engine::backend::memory::MemoryPlan| {
                            bigger.offload_layers == first.offload_layers
                                && (bigger.kv_logical_blocks * 10 >= first.kv_logical_blocks * 9 || bigger.kv_logical_blocks * block_tokens >= 2 * context)
                        };
                        let wide = (!unified && max_sequences > 1).then(|| plan_for(&model, 2048).ok()).flatten().filter(|b| keeps(b));
                        match wide {
                            Some(bigger) => {
                                max_batched_tokens = 2048;
                                bigger
                            }
                            None => match plan_for(&model, 1024) {
                                Ok(bigger) if keeps(&bigger) => {
                                    max_batched_tokens = 1024;
                                    bigger
                                }
                                _ => first,
                            },
                        }
                    } else {
                        first
                    };
                    // Large prompt pieces (docs/moe-prompt.md): when the model streams experts
                    // (whole-layer split or slot pool), a bigger piece spreads each copy over more
                    // tokens. The planner raises the piece only with memory that is free after
                    // weights and KV, never lowers the slot count, and the scheduler cap bounds
                    // the gap of a running stream. An explicit --max-batched-tokens is untouched.
                    // The piece in force before this raise is remembered below
                    // (`piece_before_raise`): the busy cap never narrows a piece
                    // below it, and arms only when this raise happened.
                    let piece_before_raise = max_batched_tokens;
                    let plan = if !batch_explicit && !unified && fllm_engine::backend::memory::uses_slots_or_offloaded(&plan) && max_batched_tokens < fllm_engine::backend::memory::PIECE_CEILING {
                        let budget = ((device_free.saturating_sub(draft_reserve) as f64) * gpu_memory_utilization.clamp(0.01, 1.0)) as u64;
                        let chosen = fllm_engine::backend::memory::planned_piece(&fllm_engine::backend::memory::PiecePlan {
                            current: max_batched_tokens,
                            budget_bytes: budget,
                            dense_bytes: plan.non_layer_bytes + plan.total_layers as u64 * plan.bytes_per_layer - plan.expert_slot_bytes.min(plan.expert_bytes_total),
                            kv_bytes: plan.kv_cache_bytes,
                            overhead_bytes: plan.overhead_bytes,
                            hidden: model.hidden_size(),
                            ff: model.config().ff.max(model.hidden_size()),
                            vocab: model.vocab_size(),
                            avg_expert_bytes: if plan.expert_total > 0 { plan.expert_slot_bytes / plan.expert_slots.max(1) as u64 } else { 0 },
                            total_experts: plan.expert_total,
                        });
                        if chosen > max_batched_tokens {
                            // The raised piece and its plan must move together: a plan
                            // made for the small piece (its scratch, its slot count)
                            // never pairs with the wide piece. The wide plan is taken
                            // only when it exists and keeps at least the expert slots
                            // of the plan before the raise (the planner's guard,
                            // checked again on the two real plans); otherwise the
                            // old piece and the old plan stay.
                            match plan_for(&model, chosen) {
                                Ok(wide_plan) if wide_plan.expert_slots >= plan.expert_slots => {
                                    tracing::info!(
                                        "prompt pieces: {} tokens (the free memory after weights and KV pays for the wider scratch; a running stream is capped by the gap budget)",
                                        chosen
                                    );
                                    piece_floor_for_runtime = piece_before_raise;
                                    max_batched_tokens = chosen;
                                    wide_plan
                                }
                                _ => plan,
                            }
                        } else {
                            plan
                        }
                    } else {
                        plan
                    };
                    if fllm_engine::backend::memory::serve_plan_decision(&plan, model.table_stride(), model.pool_blocks(), kv_window_blocks.is_some(), context_request.is_none()).cut_pool {
                        tracing::info!(
                            "KV pool limited to {} of {} blocks to fit the device ({} tokens)",
                            plan.kv_block_count,
                            model.pool_blocks(),
                            plan.kv_block_count * model.block_size()
                        );
                        model.set_pool_blocks(plan.kv_block_count);
                    }
                    // An explicit slot size or percent is obeyed even when the model fits
                    // completely (for example --gpu-expert-cache 25%). A slotted
                    // layer reads only the pool, so an explicit sub-total size on a fitting
                    // model runs the experts outside the pool on the processor beside the
                    // device, exactly as on a model that does not fit; the log line below
                    // says so. `auto` never takes this path on a fitting model.
                    if plan.uses_slots || plan.offload_layers < plan.total_layers {
                        if plan.uses_slots && fllm_engine::placement::strict() {
                            return Err(fllm_engine::placement::strict_error(&format!(
                                "the model does not fit into the memory of {}: {} of {} routed experts would run on the CPU beside the GPU slot pool (use --gpu-expert-cache off for the whole-layer split, or unset --strict-device)",
                                d.name,
                                plan.expert_total.saturating_sub(plan.expert_slots),
                                plan.expert_total
                            ))
                            .into());
                        }
                        if !plan.uses_slots && fllm_engine::gpu_expert_cache::switch() != fllm_engine::gpu_expert_cache::Switch::Off && !fllm_engine::backend::memory::slot_plan_supported_for(d.name.split(':').next().unwrap_or("")) {
                            tracing::info!(
                                "GPU expert cache off: backend {} does not implement the slot operations (masked sort, hole pointer tables, pool-entry writes); the whole-layer split runs instead",
                                d.name
                            );
                        }
                        if plan.uses_slots {
                            wire_expert_slots(&plan, &selected_backend, selected_index, gpu_memory_utilization)?;
                            #[cfg(feature = "cuda")]
                            fllm_engine::backend::cuda::set_pin_model_bytes(plan.estimated_model_bytes);
                        } else {
                            if plan.offload_layers >= plan.total_layers
                                && fllm_engine::gpu_expert_cache::switch() == fllm_engine::gpu_expert_cache::Switch::Off
                            {
                                tracing::info!("GPU expert cache off: --gpu-expert-cache off (the whole model is on the device; /metrics has no fllm_gpu_expert_cache_* lines)");
                            }
                            tracing::info!(
                                "{} of {} layers fit on the device completely; the feed-forward weights of the other {} stay in host memory",
                                plan.offload_layers,
                                plan.total_layers,
                                plan.total_layers - plan.offload_layers
                            );
                            if fllm_engine::placement::strict() {
                                return Err(fllm_engine::placement::strict_error(&format!(
                                    "the model does not fit into the memory of {}: the feed-forward blocks of {} of {} layers would run on the CPU",
                                    d.name,
                                    plan.total_layers - plan.offload_layers,
                                    plan.total_layers
                                ))
                                .into());
                            }
                            tracing::warn!(
                                "GPU {} ({}): the model does not fit into its free memory ({} MiB planned): the feed-forward blocks of {} of {} layers will run on the CPU. Close other programs that use GPU memory, use a smaller quantization or --ctx, or a GPU with more memory",
                                d.name,
                                selected_backend,
                                device_free >> 20,
                                plan.total_layers - plan.offload_layers,
                                plan.total_layers
                            );
                        }
                        fllm_engine::rust_decoder::set_ffn_host_from(plan.total_layers, plan.offload_layers);
                    }
                    single_device_plan = Some(plan);
                }
            }
        }
    }
    // The CPU stand-in (`slot_plan_supported_for` lists "cpu"): `--device cpu`
    // with an explicit expert-cache size or expert helper runs the same slot
    // planning and wiring as a card, against host memory, so the serve wiring
    // is exercised end to end without a GPU. A plain `--device cpu` start
    // stays backend-less host compute.
    if device == "cpu" {
        let helper_on = fllm_engine::parallel::helper::switch().is_on();
        let explicit_cache = matches!(
            fllm_engine::gpu_expert_cache::switch(),
            fllm_engine::gpu_expert_cache::Switch::Bytes(_) | fllm_engine::gpu_expert_cache::Switch::Percent(_)
        );
        if helper_on || explicit_cache {
            let host_free = fllm_engine::devices::host_free_memory_bytes();
            let host_total = fllm_engine::devices::host_total_memory_bytes();
            let plan = fllm_engine::backend::memory::MemoryPlan::plan_for_device(
                &model,
                host_free,
                host_total,
                gpu_memory_utilization,
                Some("auto"),
                max_batched_tokens,
                "cpu",
            )?;
            if plan.uses_slots {
                tracing::info!(
                    "CPU stand-in slot plan: {} primary slots on cpu (host memory), expert helper {}",
                    plan.expert_slots,
                    if helper_on { "as requested" } else { "off" }
                );
                wire_expert_slots(&plan, "cpu", 0, gpu_memory_utilization)?;
                // The decoder load that follows (same thread) attaches the CPU
                // stand-in backends for the slot pools; no other cpu load does.
                fllm_engine::rust_decoder::arm_cpu_standin_attach();
                single_device_plan = Some(plan);
            } else if helper_on {
                return Err(format!(
                    "the expert helper was requested on --device cpu but the plan took no expert slots ({} of {} experts would run beside the pools); give an explicit --gpu-expert-cache size so the stand-in pools exist",
                    plan.expert_total.saturating_sub(plan.expert_slots),
                    plan.expert_total
                )
                .into());
            } else {
                tracing::info!("GPU expert cache off on the CPU stand-in: the plan took no slots ({} routed experts); the host computes them", plan.expert_total);
            }
        }
    }
    if max_seqs_auto {
        // as many sequences as the KV pool can hold at a typical 512 tokens each, at most 256
        let pool_tokens = model.pool_blocks() * model.block_size();
        max_sequences = (pool_tokens / 512).clamp(1, model.max_sequences().min(256));
        eprintln!("[fllm-rs] --max-seqs auto: {max_sequences} sequences ({pool_tokens} KV tokens in the pool)");
    }
    // --kv-resident reaches the decoder as a typed runtime option below
    // (no environment bridge). The window was planned above, before the
    // pool/offload choices; the decoder attach re-validates with the real
    // indexer flags and prints the authoritative sizes.
    let kv_complete_fits_for_runtime = single_device_plan.as_ref().is_none_or(|p| p.kv_resident_complete_fits);
    let runtime_pool_blocks = model.pool_blocks();
    let mut runtime = InferenceRuntime::with_speculative(
        model,
        max_sequences,
        max_batched_tokens,
        eos_ids,
        speculative_lookup,
        speculative_window,
    )?;
    runtime.set_kv_resident(kv_resident_request, kv_complete_fits_for_runtime);
    // Arm the stream-gap cap only when the planner raised the piece above
    // `piece_floor_for_runtime`; 0 leaves every piece at its chosen size.
    if piece_floor_for_runtime > 0 {
        runtime.set_piece_floor(piece_floor_for_runtime);
    }
    {
        // the blocks on the KV tiers are valid for these weights only: the model file, and the adapters applied on top of it
        let mut weights = facts.digest.clone();
        for (adapter, scale) in &lora_identity {
            weights.push_str(&format!("|{adapter}@{scale}"));
        }
        runtime.set_cache_identity(&weights);
    }
    {
        let cfg = runtime.scheduler_config_mut();
        cfg.policy = scheduling_policy;
        cfg.max_partial_prefills = max_partial_prefills;
        cfg.long_prefill_threshold = long_prefill_threshold;
        cfg.max_long_partial_prefills = max_long_partial_prefills;
        cfg.decode_first = decode_first;
        // keep about 1 % of the pool free for the running sequences to grow into (vLLM's default watermark)
        cfg.watermark_blocks = sched_watermark.unwrap_or_else(|| (runtime_pool_blocks / 100).min(64));
        if preemption_swap {
            cfg.preemption = "swap".into();
        }
        eprintln!(
            "[fllm-rs] Scheduler: policy {:?}, prefill {}, partial prefills {}, watermark {} blocks",
            cfg.policy,
            if cfg.decode_first { "decode-first" } else { "prefill-first" },
            if cfg.max_partial_prefills == 0 { "unlimited".to_owned() } else { cfg.max_partial_prefills.to_string() },
            cfg.watermark_blocks
        );
    }
    if speculative_mtp {
        if draft_model.is_some() || speculative_lookup > 0 {
            return Err(
                "--speculative mtp cannot be combined with a draft model or lookup speculation"
                    .into(),
            );
        }
        let depth = num_speculative_tokens.unwrap_or(4);
        // Lookup cap: an explicit --lookup-max-t, else the suffix length resolved below (default 12 with MTP).
        runtime.set_spec_policy_knobs(lookup_max_tokens.or(num_speculative_tokens).unwrap_or(12), depth, spec_min_p);
        // A Qwen3.8 NextN block often ships as a separate sidecar file (`--mtp-file`, else `mtp-*.gguf` or
        // `MTP/mtp-*.gguf` beside the model, else the matching file of the model's Hub repository):
        // discovery here, where the model path - and, for an `hf://` model, its repository - is known.
        // A named file must fit (an error otherwise); found files are only candidates, and the runtime
        // uses the best-ranked one that fits this model and continues without one when none does.
        let source = match &mtp_file {
            Some(named) => fllm_engine::MtpSource::Named(named.clone()),
            None => {
                let mut candidates = discover_mtp_sidecars(Some(model_path.as_str()));
                if runtime.needs_mtp_file(&candidates) {
                    // several GB: fetched from the repository of the model only when nothing on the disk fits (offline: the cached copy)
                    match fllm_engine::hub::resolve_mtp_sidecar_from_repo(&model_path, hub_revision.as_deref(), hub_offline) {
                        Ok(Some(path)) => candidates.push(path.to_string_lossy().into_owned()),
                        Ok(None) => {}
                        Err(error) => tracing::warn!("MTP: the NextN sidecar of the model repository could not be fetched: {error}"),
                    }
                }
                fllm_engine::MtpSource::Discovered(candidates)
            }
        };
        runtime.enable_mtp_source(depth, source)?;
        tracing::info!(
            "MTP enabled: first NextN block chained up to {depth} drafts (confidence stop at {spec_min_p}, prefix reuse disabled); prompt lookup can be added with --speculative suffix"
        );
    }
    if let Some(path) = draft_path {
        let draft = if fllm_engine::import::is_direct(&path) {
            let draft_mapping = fllm_engine::import::open_model(&path)?;
            GgufModel::from_mapping(
                draft_mapping.with_tensor_aliases(&[])?,
                context,
                max_sequences,
                threads,
            )?
        } else {
            GgufModel::load(
                path.to_str().ok_or("invalid draft model path")?,
                context,
                max_sequences,
                threads,
            )?
        };
        let draft_arch = draft.config().arch.clone();
        use fllm_engine::speculative::SpeculativeMethod as Method;
        if fllm_engine::dspine::DSpineEngine::is_dspine_arch(&draft_arch)
            || matches!(speculative_method, Some(Method::Dspine | Method::Dflash))
        {
            runtime.enable_dspine(draft, num_speculative_tokens)?;
            let (_, tokens, _) = runtime.speculative_status();
            eprintln!(
                "[fllm-rs] {} parallel speculative decoding enabled: {} ({tokens} candidate tokens per step)",
                draft_arch.to_uppercase(),
                path.display()
            );
        } else if let Some(method @ (Method::Medusa | Method::Eagle | Method::Eagle3)) =
            speculative_method
        {
            runtime.enable_spec_head(draft, method, draft_tokens)?;
            eprintln!(
                "[fllm-rs] {} speculative head enabled: {} ({draft_tokens} candidate tokens per step)",
                method.name(),
                path.display()
            );
        } else {
            runtime.enable_draft(draft, draft_tokens)?;
            eprintln!(
                "[fllm-rs] Draft-model speculation enabled: {} ({draft_tokens} candidate tokens per step, adaptive length unless FLLM_SPEC_ADAPTIVE=0, same device as the target)",
                path.display()
            );
        }
    }
    // Conversation lookup is on unless the user chose something else: it costs nothing when it finds no match and about doubles the speed on
    // text that repeats (code edits, summaries, quotes, agent loops), with the same text as without. Only where it has been run: the
    // processor, CUDA (a Tesla T4: same text as without on three prompt kinds, up to twice the speed on repeating text) and the Vulkan / DirectX chips (the HIP and Metal verification kernels have not been run on hardware yet), and not
    // by default for models with a recurrent state: they can speculate when asked (`--speculative suffix|ngram|draft`, the state is copied
    // before each verification pass and put back after a rejection), but that copy costs time that has not been measured on real models.
    // `--speculative off` or FLLM_SPECULATIVE_DEFAULT=off keeps it away.
    if speculative_method.is_none()
        && speculative_lookup == 0
        && !speculative_mtp
        && draft_model.is_none()
        && !parallel.is_parallel()
        && !speculative_suffix
        && !runtime.model.is_stateful()
        && matches!(selected_backend.as_str(), "cpu" | "cuda" | "vulkan" | "dx12" | "wgpu-vulkan" | "wgpu-dx12" | "wgpu")
        && !env::var("FLLM_SPECULATIVE_DEFAULT").is_ok_and(|v| matches!(v.trim(), "off" | "0" | "false"))
    {
        speculative_suffix = true;
    }
    if speculative_suffix {
        // CUDA: ten draft tokens (Tesla T4, Qwen2.5-0.5B: repeating text 659 -> 787 tokens/s, summary 698 -> 836, code and a free story unchanged within 1 %)
        let tokens = num_speculative_tokens.unwrap_or(if selected_backend == "cuda" { 10 } else { 6 });
        if !speculative_mtp {
            // Without MTP the configured suffix length is the lookup cap (an explicit --lookup-max-t may raise it);
            // with MTP the cap set above stands unless --lookup-max-t was given.
            let cap = lookup_max_tokens.unwrap_or(tokens);
            runtime.set_spec_policy_knobs(cap, num_speculative_tokens.unwrap_or(4), spec_min_p);
        }
        runtime.enable_suffix(
            tokens,
            fllm_engine::speculative::SuffixConfig { min_match: speculative_min_match, token_budget: speculative_cache_tokens },
        )?;
        eprintln!("[fllm-rs] Suffix speculation enabled: up to {tokens} tokens, matches of at least {speculative_min_match} tokens across the conversation and recent generations (cache {speculative_cache_tokens} tokens)");
        // `FLLM_SUFFIX_DIR` keeps the finished generations across restarts, in one file per model (named by the model's digest)
        if let Some(dir) = env::var("FLLM_SUFFIX_DIR").ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty()) {
            let restored = runtime.persist_suffix_cache(std::path::Path::new(&dir), &facts.digest);
            eprintln!("[fllm-rs] Suffix cache kept in {dir}: {restored} earlier generations restored");
        }
    }
    if let Some((d, plan)) = plan_device.as_ref().zip(single_device_plan.as_ref()) {
        #[cfg(feature = "cuda")]
        if selected_backend == "cuda" {
            fllm_engine::backend::cuda::set_marlin_q4k_enabled(plan.marlin_q4k_dual);
        }
        tracing::info!(
            "Memory plan: target device [{}] {} (budget: {:.2} GB / {:.2} GB total, util: {:.0}%)",
            d.index,
            d.name,
            plan.budget_bytes as f64 / 1e9,
            plan.total_vram_bytes as f64 / 1e9,
            plan.utilization * 100.0
        );
        tracing::info!(
            "Memory split: {}/{} layers offloaded | Model weights: {:.2} GB{} | KV Cache: {:.2} GB ({} blocks) | Scratchpad: {:.2} MB",
            plan.offload_layers,
            plan.total_layers,
            plan.estimated_model_bytes as f64 / 1e9,
            if plan.marlin_q4k_dual { " (Q4_K dual Marlin enabled)" } else { "" },
            plan.kv_cache_bytes as f64 / 1e9,
            plan.kv_block_count,
            plan.scratchpad_bytes as f64 / 1e6
        );
    }
    runtime.attach_compute(&device)?;
    // where every layer lives and how fast that can be: the answer to "is my GPU doing the work?" (the numbers of a device: `fllm-rs doctor --gpu`)
    if device != "cpu" {
        let placed = fllm_engine::placement::report();
        for line in fllm_engine::placement::layer_summary() {
            tracing::info!("{line}");
        }
        if placed.device.is_some() {
            tracing::info!("placement: expected speed class: {}", fllm_engine::placement::speed_class());
        }
    }
    if multi_step > 1 {
        let effective = runtime.set_multi_step(multi_step)?;
        if effective == multi_step {
            eprintln!("[fllm-rs] Multi-step scheduling: up to {effective} decode rounds per scheduler round (plain decoding only; speculation, grammars, media and beam search use single steps)");
        } else {
            eprintln!("[fllm-rs] --multi-step {multi_step} is ignored on this backend: it has only been verified on the CPU backend (set FLLM_MULTI_STEP_UNVERIFIED=1 to use it anyway)");
        }
    }
    if preemption_swap {
        let c = runtime.model.config();
        let (key_fmt, value_fmt) = runtime.model.kv_formats();
        let block_bytes = c.kv_layers() * runtime.model.block_size() * (key_fmt.bytes_per_slot(c.kv_heads, c.head_dim) + value_fmt.bytes_per_slot(c.kv_heads, c.value_dim)) as usize;
        let blocks = ((swap_space_gib * (1u64 << 30) as f64) / block_bytes.max(1) as f64) as usize;
        if !runtime.kv_block_ops_available() {
            eprintln!("[fllm-rs] --preemption-mode swap: this backend cannot copy KV blocks (the device self check failed or the operation is missing); preempted sequences are recomputed");
            runtime.scheduler_config_mut().preemption = "recompute".into();
        } else if blocks == 0 {
            eprintln!("[fllm-rs] --preemption-mode swap needs --swap-space GiB; preempted sequences are recomputed");
            runtime.scheduler_config_mut().preemption = "recompute".into();
        } else {
            runtime.scheduler_config_mut().swap_blocks = blocks;
            eprintln!("[fllm-rs] Preemption by swap: {blocks} blocks ({swap_space_gib} GiB) of host memory for preempted sequences");
        }
    }
    #[cfg(feature = "cuda")]
    if selected_backend == "cuda" {
        let ms = fllm_engine::backend::cuda::total_repack_ms();
        if ms > 0.0 {
            tracing::info!("Q4_K Marlin CPU repacking total time: {:.1} ms ({:.3} s)", ms, ms / 1000.0);
        }
    }
    tracing::info!("Rust decoder forward pass enabled (packed quantized weights, paged {kv_description} KV)");
    fllm_engine::vision::preprocess::MediaLimits::set(media_limits);
    // The vision tower comes from one place only: an explicit --mmproj, else the tower the
    // model file carries itself, else a matching mmproj beside the model. The last two are
    // never both loaded, and a problem with an automatically found file is one warning line:
    // the model starts without pictures. Only an explicit --mmproj may end the start.
    // A Hub model (`--model owner/repo` or `hf://...`) downloads its text file only:
    // fetch the matching mmproj of its repository too (F16/BF16 first, then Q8_0), like
    // llama.cpp does, and name it with its size. --no-vision leaves it out; offline mode
    // uses the cached copy; a missing or unsupported one is no error. An explicit
    // --mmproj always wins.
    if mmproj.is_none() && !no_vision {
        match fllm_engine::hub::resolve_mmproj_from_repo(&model_path, hub_revision.as_deref(), hub_offline) {
            Ok(Some((found, size))) => {
                eprintln!("[fllm-rs] vision projector {} ({})", found.display(), fllm_engine::hub::human_bytes_pub(size));
                mmproj = Some(found.to_string_lossy().into_owned());
            }
            Ok(None) => {}
            Err(error) => tracing::warn!("the vision projector of the model repository could not be fetched: {error}"),
        }
    }
    let mut tower_load_device = device.clone();
    let tower_in_model = mmproj.is_none() && !no_vision && {
        // a GGUF written by `fllm-rs convert` carries the vision tower of a multimodal checkpoint
        // the tower runs on the CPU unless a wgpu build can take its projections (CUDA builds keep it on the host)
        let load = |device: &str| fllm_engine::vision::load_towers(runtime.model.mapping(), threads.max(1) as usize, device);
        let towers = match load(&device) {
            Err(error) if !matches!(device.as_str(), "cpu" | "auto") => {
                eprintln!("[fllm-rs] vision tower on {device} unavailable ({error}); running it on the CPU");
                tower_load_device.clone_from(&"cpu".to_string());
                load("cpu")?
            }
            other => other?,
        };
        if let Some(towers) = towers {
            let (vision, asr) = (towers.0.clone(), towers.1.clone());
            if vision.output_hidden() != runtime.model.hidden_size() {
                return Err("the tower in the model file does not match its language model".into());
            }
            let kind = if asr.is_some() { "audio" } else { "vision" };
            eprintln!("[fllm-rs] Own Rust {} {kind} encoder enabled (tower from the model file; --no-vision turns it off)", vision.family());
            runtime.vision_tower = Some(fllm_engine::vision::LoadedTower { encoder: towers, source: fllm_engine::vision::TowerSource::InModel { family: vision.family().to_string() } });
            runtime.vision_source = Some(fllm_engine::vision::TowerSource::InModel { family: vision.family().to_string() });
            runtime.vision_device = tower_load_device.clone();
            runtime.asr = asr;
            true
        } else {
            false
        }
    };
    let projector_choice: Option<(String, bool)> = if let Some(named) = mmproj.as_deref() {
        Some((named.to_owned(), true))
    } else if no_vision || tower_in_model {
        None
    } else {
        // no explicit --mmproj and no tower in the model: a supported mmproj beside the text
        // model (same folder) whose projection width matches is picked up; anything else
        // was reported by find_mmproj_beside and the model starts without pictures
        fllm_engine::vision::find_mmproj_beside(&std::path::PathBuf::from(&path), runtime.model.hidden_size())
            .map(|p| (p.to_string_lossy().into_owned(), false))
    };
    let mut mmproj_ids: Option<(i64, Option<i64>)> = None;
    if let Some((projector, explicit)) = projector_choice {
        // placeholder ids of the language model (`<|image_pad|>`, `<|video_pad|>`)
        let placeholder = |text: &str| -> Option<i64> {
            tokenizer.encode_without_bos(text).ok().and_then(|ids| if ids.len() == 1 { Some(i64::from(ids[0])) } else { None })
        };
        let load = (|| -> Result<fllm_engine::vision::Towers, Box<dyn std::error::Error>> {
            if fllm_engine::hub::mmproj_projector_type(&projector).as_deref() == Some("qwen3a") {
                // the ids belong to the vocabulary of the loaded model, not to one generation of checkpoints
                let id = |text: &str| placeholder(text).ok_or_else(|| format!("the model vocabulary has no {text} token; this mmproj cannot be paired with it"));
                let tower = std::sync::Arc::new(fllm_engine::asr::Qwen3AsrEncoder::load_mmproj(
                    &projector,
                    threads.max(1) as usize,
                    &device,
                    id("<|audio_pad|>")?,
                    id("<|audio_start|>")?,
                    id("<|audio_end|>")?,
                )?);
                if tower.cfg.output_dim != runtime.model.hidden_size() {
                    return Err("the Qwen3-ASR mmproj does not match this language model".into());
                }
                return Ok((tower.clone(), Some(tower)));
            }
            let (image_id, video_id) = match (placeholder("<|image_pad|>"), placeholder("<|video_pad|>")) {
                (Some(i), v) => (i, v),
                _ => return Err(format!("the tokenizer has no single-token `<|image_pad|>` placeholder, so a {projector} projector cannot be placed").into()),
            };
            let vision = fllm_engine::vision::load_mmproj(&projector, image_id, video_id, threads.max(1) as usize, &device)?;
            mmproj_ids = Some((image_id, video_id));
            if vision.output_hidden() != runtime.model.hidden_size() {
                return Err("projector does not match this multimodal decoder".into());
            }
            // the SigLIP/Idefics3 path marks pictures with `<image>` in the chat template
            if vision.family() == "idefics3" && !runtime.model.chat_template().contains("<image>") {
                return Err("projector does not match this multimodal decoder/template".into());
            }
            Ok((vision, None))
        })();
        match load {
            Ok((vision, asr)) => {
                let kind = if asr.is_some() { "audio" } else { "vision" };
                eprintln!("[fllm-rs] Own Rust {} {kind} encoder enabled (mmproj {projector})", vision.family());
                if let Some((image_id, video_id)) = mmproj_ids {
                    let source = fllm_engine::vision::TowerSource::Mmproj { path: projector.clone(), image_token_id: image_id, video_token_id: video_id };
                    runtime.vision_tower = Some(fllm_engine::vision::LoadedTower { encoder: (vision.clone(), asr.clone()), source: source.clone() });
                    runtime.vision_source = Some(source);
                    runtime.vision_device = tower_load_device.clone();
                }
                runtime.asr = asr;
            }
            Err(error) if explicit => return Err(error),
            Err(error) => eprintln!("[fllm-rs] warning: ignoring mmproj {projector}: {error}; the model starts without pictures"),
        }
    }
    // The `--asr-model` sidecar engine: a second recogniser runtime beside
    // the main model, with its own small context and no speculation. Its
    // tower comes from --asr-mmproj, else from the recogniser file itself,
    // else from a matching mmproj beside it or from its repository (the
    // same discovery as --mmproj for the main model). A file without an
    // audio tower is refused here, before the server starts.
    let asr_engine: Option<fllm_engine::server::AsrEngineSpec> = match &asr_path {
        Some(asr_file) => {
            let asr_ref = asr_model_ref.as_deref().unwrap_or("asr model");
            let (asr_mapping, asr_facts, asr_inferred) = {
                let m = fllm_engine::import::open_model(asr_file)?;
                let f = fllm_engine::server::ModelFacts::from_gguf(asr_file, &m);
                let n = if fllm_engine::import::is_direct(asr_file) {
                    fllm_engine::import::direct_model_name(asr_file)
                } else {
                    asr_file.file_stem().and_then(|x| x.to_str()).map(fllm_engine::import::display_name).unwrap_or("fllm-asr-model").to_owned()
                };
                (m, f, n)
            };
            let asr_tokenizer = TokenizerBundle::from_gguf(&asr_mapping)?;
            let asr_eos: Vec<i64> = asr_tokenizer.eos_ids().iter().map(|id| i64::from(*id)).collect();
            let mut asr_mmproj_file: Option<String> = asr_mmproj.clone();
            if asr_mmproj_file.is_none() {
                match fllm_engine::hub::resolve_mmproj_from_repo(asr_file.to_str().ok_or("invalid ASR model path")?, hub_revision.as_deref(), hub_offline) {
                    Ok(Some((found, size))) => {
                        eprintln!("[fllm-rs] ASR vision projector {} ({})", found.display(), fllm_engine::hub::human_bytes_pub(size));
                        asr_mmproj_file = Some(found.to_string_lossy().into_owned());
                    }
                    Ok(None) => {}
                    Err(error) => tracing::warn!("the ASR projector of the model repository could not be fetched: {error}"),
                }
            }
            let asr_model = GgufModel::load(asr_file.to_str().ok_or("invalid ASR model path")?, asr_ctx, 2, threads)?;
            let mut asr_runtime = InferenceRuntime::with_speculative(asr_model, 2, 512, asr_eos, 0, 0)?;
            asr_runtime.attach_compute(&device)?;
            // Tower: explicit --asr-mmproj wins, then the tower in the file,
            // then a matching mmproj beside the model. Only a found audio
            // tower (kind qwen3a) makes the file a recogniser.
            let placeholder = |text: &str| -> Option<i64> {
                asr_tokenizer.encode_without_bos(text).ok().and_then(|ids| if ids.len() == 1 { Some(i64::from(ids[0])) } else { None })
            };
            let towers: Option<fllm_engine::vision::Towers> = if let Some(projector) = asr_mmproj_file.as_deref() {
                if fllm_engine::hub::mmproj_projector_type(projector).as_deref() == Some("qwen3a") {
                    let id = |text: &str| placeholder(text).ok_or_else(|| format!("the ASR model vocabulary has no {text} token; this mmproj cannot be paired with it"));
                    let tower = std::sync::Arc::new(fllm_engine::asr::Qwen3AsrEncoder::load_mmproj(
                        projector,
                        threads.max(1) as usize,
                        &device,
                        id("<|audio_pad|>")?,
                        id("<|audio_start|>")?,
                        id("<|audio_end|>")?,
                    )?);
                    if tower.cfg.output_dim != asr_runtime.model.hidden_size() {
                        return Err("--asr-model: the Qwen3-ASR mmproj does not match this language model".into());
                    }
                    Some((tower.clone(), Some(tower)))
                } else {
                    return Err(format!("--asr-model: {projector} is not a Qwen3-ASR audio projector (projector type {:?}); a recogniser needs the qwen3a mmproj or a converted Qwen3-ASR GGUF", fllm_engine::hub::mmproj_projector_type(projector)).into());
                }
            } else {
                let in_file = fllm_engine::vision::load_towers(&asr_mapping, threads.max(1) as usize, &device)
                    .ok()
                    .flatten()
                    .filter(|(_, asr)| asr.is_some());
                match in_file {
                    Some(found) => Some(found),
                    None => {
                        let beside = fllm_engine::vision::find_mmproj_beside(asr_file, asr_runtime.model.hidden_size())
                            .filter(|p| fllm_engine::hub::mmproj_projector_type(&p.to_string_lossy()).as_deref() == Some("qwen3a"));
                        match beside {
                            Some(p) => {
                                let projector = p.to_string_lossy().into_owned();
                                let id = |text: &str| placeholder(text).ok_or_else(|| format!("the ASR model vocabulary has no {text} token; this mmproj cannot be paired with it"));
                                let tower = fllm_engine::asr::Qwen3AsrEncoder::load_mmproj(
                                    &projector,
                                    threads.max(1) as usize,
                                    &device,
                                    id("<|audio_pad|>")?,
                                    id("<|audio_start|>")?,
                                    id("<|audio_end|>")?,
                                )?;
                                if tower.cfg.output_dim != asr_runtime.model.hidden_size() {
                                    return Err("--asr-model: the Qwen3-ASR mmproj beside the model does not match this language model".into());
                                }
                                let arc = std::sync::Arc::new(tower);
                                Some((arc.clone(), Some(arc)))
                            }
                            None => None,
                        }
                    }
                }
            };
            let Some((vision, Some(asr_tower))) = towers else {
                return Err(format!(
                    "--asr-model {asr_ref}: this file is not a speech recogniser (no Qwen3-ASR audio tower): use a Qwen3-ASR GGUF (its tower is in the file), or a text GGUF with its qwen3a mmproj beside it or via --asr-mmproj"
                ).into());
            };
            if vision.output_hidden() != asr_runtime.model.hidden_size() {
                return Err("--asr-model: the audio tower does not match its language model".into());
            }
            eprintln!("[fllm-rs] Own Rust {} audio encoder enabled for --asr-model ({})", vision.family(), asr_inferred);
            asr_runtime.vision_tower = Some(fllm_engine::vision::LoadedTower { encoder: (vision, Some(asr_tower.clone())), source: fllm_engine::vision::TowerSource::InModel { family: "qwen3_asr".into() } });
            asr_runtime.vision_source = Some(fllm_engine::vision::TowerSource::InModel { family: "qwen3_asr".into() });
            asr_runtime.asr = Some(asr_tower);
            Some(fllm_engine::server::AsrEngineSpec {
                model_name: asr_inferred,
                runtime: asr_runtime,
                tokenizer: asr_tokenizer,
                facts: asr_facts,
            })
        }
        None => None,
    };
    let context_note = if context != requested_context { format!("{context_origin}; lowered from {requested_context} to fit the device memory") } else { context_origin };
    // A block pass may not end inside a block: refuse a batch budget below one joined block at
    // start instead of letting every pass run oversize or splitting the block (the budget rule).
    if let Some(cfg) = runtime.diffusion_config() {
        fllm_engine::diffusion_lm::generate::check_batched_budget(cfg, max_batched_tokens)?;
    }
    tracing::info!(
        "model={} context={} ({}) max_sequences={} max_batched_tokens={} threads={}",
        inferred_name, context, context_note, max_sequences, max_batched_tokens, threads
    );
    let status_model = model_name.clone().unwrap_or_else(|| inferred_name.clone());
    let status_dir = fllm_engine::hub::status_dir();
    let _ = std::fs::create_dir_all(&status_dir);
    let status_path = status_dir.join(format!("{}.json", std::process::id()));
    let _ = std::fs::write(
        &status_path,
        format!(
            "{{\"pid\":{},\"port\":{},\"host\":\"{}\",\"model\":\"{}\"}}",
            std::process::id(),
            port,
            host,
            status_model.replace('\\', "\\\\").replace('"', "\\\"")
        ),
    );
    let _status_guard = StatusGuard { path: status_path };
    if let Some(dir) = &slot_save_path {
        let _ = std::fs::create_dir_all(dir);
    }
    let vision_source = runtime.vision_source.clone();
    serve(
        runtime,
        tokenizer,
        ServerConfig {
            host,
            port,
            model_name: model_name.unwrap_or(inferred_name),
            http: http.clone(),
            facts,
            default_temperature,
            default_top_p,
            default_top_k,
            sampling_defaults,
            tool_parser,
            reasoning_parser,
            jump_forward,
            mapping: Some(std::sync::Arc::new(mapping)),
            diffusion_mode,
            diffusion_max_passes,
            diffusion_threshold,
            slot_save_path: slot_save_path.clone(),
            tts_model_dir: tts_model_dir_for(&path, tts_model.as_deref(), hub_revision.as_deref(), hub_offline)?,
            tts_threads: threads.max(1) as usize,
            tts_kind: tts_kind_for(&tts_quant, &import_quant, false)?,
            tts_model_preloaded: tts_preloaded.clone(),
            realtime: fllm_engine::server::RealtimeOptions {
                max_sessions: http.realtime_max_sessions,
                idle_timeout: http.realtime_idle_timeout,
                write_timeout: http.realtime_write_timeout,
            },
            vision_source,
            vision_idle_unload: std::time::Duration::from_secs(vision_idle_unload_secs.unwrap_or(0)),
            vram_reserve_mib,
            output_cache: !matches!(std::env::var("FLLM_OUTPUT_CACHE").unwrap_or_else(|_| "exact".to_owned()).to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false" | "none"),
            prefix_cache: !matches!(std::env::var("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false"),
            asr_engine,
        },
    )?;
    Ok(())
}

/// `fllm-rs npu-setup`: downloads the pinned OpenVINO runtime (checked against its SHA-256) and unpacks it into `~/.fllm/openvino`
/// (`$FLLM_HOME/openvino`), where the NPU backend looks for it. `fllm-rs npu-setup --remove` deletes it again. The same code runs
/// behind `POST /api/studio/npu/setup`.
fn npu_setup(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use fllm_engine::backend::npu::setup;
    match args {
        [] => {}
        [flag] if flag == "--remove" => {
            setup::remove()?;
            println!("The OpenVINO runtime was removed.");
            return Ok(());
        }
        _ => return Err("usage: fllm-rs npu-setup [--remove]".into()),
    }
    setup::start()?;
    let mut last = String::new();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(400));
        let p = setup::progress();
        let line = if p.total > 0 {
            format!("{}: {:.1} of {:.1} MB", p.message, p.done as f64 / 1e6, p.total as f64 / 1e6)
        } else {
            p.message.clone()
        };
        if line != last {
            eprint!("\r{line}   ");
            last = line;
        }
        if !p.phase.busy() {
            eprintln!();
            return match p.phase {
                setup::Phase::Done => {
                    println!("OpenVINO {} is installed in {}; `fllm-rs devices` lists the NPU when the driver provides one.", setup::OPENVINO_VERSION, setup::install_dir().map(|d| d.display().to_string()).unwrap_or_default());
                    if cfg!(target_os = "linux") {
                        println!("The NPU driver (intel_vpu kernel module and its user-space part) comes from your distribution; the user needs access to /dev/accel (group render).");
                    }
                    Ok(())
                }
                setup::Phase::Cancelled => Err("cancelled".into()),
                _ => Err(p.error.unwrap_or_else(|| "the setup failed".to_owned()).into()),
            };
        }
    }
}

/// Memory the planner may use, in steps of 256 MiB (rounded down): small differences between two starts do not change the plan.
fn plan_memory_step(bytes: u64) -> u64 {
    const STEP: u64 = 256 << 20;
    if bytes < 2 * STEP {
        bytes
    } else {
        bytes / STEP * STEP
    }
}

/// Every separate NextN sidecar candidate beside the model file: `mtp-*.gguf` in the model's
/// directory, or `MTP/mtp-*.gguf` under it (the layout the Hub repos use). One folder routinely
/// holds several models and their sidecars, so all of them are returned; the runtime uses the
/// best-ranked one that fits this model (see `MtpSource::Discovered`) and ignores the rest.
fn discover_mtp_sidecars(model_path: Option<&str>) -> Vec<String> {
    let Some(model_path) = model_path else { return Vec::new() };
    let Some(dir) = std::path::Path::new(model_path).parent().map(|p| p.to_path_buf()) else {
        return Vec::new();
    };
    if dir.as_os_str().is_empty() {
        return Vec::new();
    }
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    for sub in [dir.clone(), dir.join("MTP"), dir.join("mtp")] {
        if let Ok(entries) = std::fs::read_dir(&sub) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_lowercase();
                if name.starts_with("mtp-") && name.ends_with(".gguf") {
                    candidates.push(entry.path());
                }
            }
        }
    }
    candidates.sort();
    candidates.into_iter().map(|p| p.to_string_lossy().into_owned()).collect()
}
