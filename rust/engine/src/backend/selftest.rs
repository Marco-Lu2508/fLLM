//! `fllm-rs selftest-gpu`: run every backend operation on random data on an accelerator
//! backend and on the CPU backend, and compare both with an f64 reference.
//!
//! Each line reports the largest error of the device and of the CPU backend, each divided by
//! the error scale of its output element, the tolerance in the same units, the device time
//! (enqueue to synchronize) and ok/FAIL. Tolerances are worst-case rounding bounds for f32
//! arithmetic in any summation order (`gamma(n) = n u / (1 - n u)`, `u = 2^-24`) plus the
//! accuracy WGSL guarantees for `exp`/`sqrt`/division and f16 conversions, so they hold on
//! every conforming device; an indexing, stride, scale or layout defect exceeds them by orders
//! of magnitude. Shapes include odd row counts (13), batches of 1, 2 and 5, odd column counts,
//! more than 65535 output rows and KV layers that start on an odd 16-bit word.

use super::cpu::CpuBackend;
use super::*;
use crate::cpu_selftest::{format_name, random_weights, Lcg};
use half::{bf16, f16};
use std::time::Instant;

mod blocksparse;
mod dsa;
mod inkling;
mod hc;
mod v4;
mod kv;
mod kvenc;
mod mlx;
mod moe;
mod qwen4;
mod rwkv;
#[cfg(feature = "cuda")]
mod prefill;
#[cfg(feature = "cuda")]
mod smallm;
#[cfg(feature = "cuda")]
mod actdtype;
#[cfg(feature = "cuda")]
mod fp4sm100;
#[cfg(feature = "cuda")]
mod w8a8;
mod fp8blk;
#[cfg(feature = "cuda")]
mod hgemm;
#[cfg(feature = "cuda")]
mod hattn;
#[cfg(feature = "cuda")]
mod hmla;
use kv::layout_of;

pub const HELP: &str = "usage: fllm-rs selftest-gpu [--device auto|vulkan|metal|dx12|hip|sycl|npu|tpu|gpu|cpu|BACKEND:N] [--only GROUPS] [--quants LIST]
                           [--json FILE] [--strict] [--failures-only] [--expect-skips FILE] [--list]
Runs every backend operation on random data on the chosen backend and on the CPU backend, compares both with an f64
reference and prints the largest error of each check relative to its error scale, the tolerance and the device time.
The output is grouped by operation (linear, embedding, norm, rope, activation, kv, attention, moe, delta, sampling,
host; --list says what each covers).
  --device D     auto (default): the best GPU of this machine (CUDA > ROCm > Metal > Vulkan > DX12); a backend name;
                 BACKEND:N for device N of that backend (vulkan:1; the number counts the devices of one backend, see
                 `fllm-rs devices`); gpu = any wgpu adapter; wgpu-vulkan, wgpu-metal, wgpu-dx12 = the wgpu path of that API;
                 cpu = the CPU backend against itself (checks the test, not a device)
  --only G,...   run only these groups
  --quants Q,... run only these weight formats (q4_k,q8_0,iq4_nl,...; q4z = all Q4Z group sizes). Without --only this
                 limits the run to the groups that depend on a format (linear, embedding, moe, host)
  --json FILE    write every check and the summary as JSON
  --strict       count checks the backend reports as unsupported as failures
  --failures-only print only the failing checks (and the summary), not the passing and skipped ones
  --expect-skips FILE  compare the skipped checks (per group and op) with the `expected-skips` block of FILE (the backend's
                 EXPECTED_SKIPS.md) and fail on any difference, in either direction
  --list         print the groups and formats and exit
Verdict per check: ok; FAIL (wrong result, or an error); SKIPPED (unsupported): the backend reports the operation or the
format as unsupported (BackendError::UnsupportedOperation / UnsupportedQuant) and does not list the format in its
capabilities. A skipped check is not a failure; a format that the backend lists as supported but cannot run is one.
Exit status: non-zero when a check fails (or, with --strict, is skipped). Software adapters (lavapipe) need
FLLM_ALLOW_SOFTWARE_GPU=1.";

/// Operation groups of the self test, in the order they run: (name, what the group covers).
pub const GROUPS: &[(&str, &str)] = &[
    ("delta", "delta_layer (Gated DeltaNet): prefill, decode and mixed calls"),
    ("kda", "kda_layer (Kimi Delta Attention): prefill, decode and mixed calls"),
    ("rwkv", "RWKV-6 / RWKV-7: token shift, interpolation, activations and the two WKV recurrences, prompts and decode steps of several sequences"),
    ("arch", "LayerNorm, activations beyond SiLU, clamp, MLA data movement, Mamba-1/2, ShortConv, softplus gate, per-head gate, clamped GLU, hyper-connections, lightning indexer and sparse attention, MiniMax-M3 block-sparse attention, Inkling convolution and relative-position attention"),
    ("linear", "quantized_linear for every weight format (exact and fast kernels, batches, bias, shared activations)"),
    ("embedding", "embedding_lookup for the formats that can hold an embedding table"),
    ("norm", "rms_norm"),
    ("rope", "rope (neox and pair layout, partial rotary dimensions)"),
    ("activation", "swiglu, geglu, residual_add"),
    ("kv", "kv_cache_write for the f16 and q8_0 caches"),
    ("kvenc", "KV encoder agreement: device kv_cache_write bytes equal the CPU encoder bytes exactly, every format, random and extreme values (needed by --kv-resident)"),
    ("attention", "attention_paged: decode, prefill, window, chunks, softcap, sinks, ALiBi, f16 and q8_0 caches"),
    ("sampling", "argmax_rows (greedy sampling on the device) and sample_rows (penalties, bias, grammar mask, temperature, top-k / min-p / typical-p / top-p, seeded draws, log-probabilities)"),
    ("host", "host_linear (weights streamed from host memory)"),
    ("moe", "moe_topk, moe_linear, moe_combine, gather_rows / scatter_add_rows; device routing variants, expert-major sort, grouped expert GEMM per format, whole layers (moe_route_ex, moe_align, moe_grouped_linear, moe_combine_ex, moe_gate_scale)"),
    ("moebench", "timing of the device MoE operations in microseconds per call at the shapes of real models (only when asked for: --only moebench)"),
    ("fuse", "fused decode kernels against the unfused sequence: residual add + norm (+ activation conversion), rotary + cache write, gated activation + int8 quantization"),
    ("encoder", "bidirectional variable-length encoder attention, ModernBERT local/global window, pooling"),
    ("image", "image_gen primitives: attn_encoder_causal, adaln_modulate, tanh_gate_residual, conv2d_nchw, conv2d_s2_pad1, group_norm_nchw, upsample_nearest_2x, copy_range, transpose_2d, relative_l1, row_add_broadcast, row_gate_residual, quick_gelu, attn_bias; fast pass: weights uploaded for matrix products only, scaled 16-bit products, tensor-core attention and convolution, timing"),
    ("video", "video_gen primitives (checked in both exact and fast passes): wan_rope_3d, wan_attn_cross, wan_rms_norm_channel, wan_modulate_token, wan_gate_residual_token, wan_conv2d_s2_pad0101, wan_dup_up_3d, wan_avg_down_3d"),
    ("prefill", "CUDA prompt speed-ups: per-step attention cache, norm and attention FP16 fusions, Marlin M tail (each variant against the plain one)"),
    ("actdtype", "CUDA narrow activations (FLLM_ACT_DTYPE f16/bf16): norm, residual, GLU, rope, KV write, Marlin GEMM, FFN chain, attention against the FP32 pipeline"),
    ("smallm", "CUDA Marlin small-M GEMV (1 to 4 rows) against the Marlin GEMM and the reference; prints us per call of both"),
    ("w8a8", "CUDA FP8 and int8 W8A8 tensor-core GEMMs with activation quantization (FLLM_SELFTEST_BENCH=1 adds timings against the W8A16 paths)"),
    ("fp8blk", "block-wise FP8 weights (FP8B) on CUDA and Vulkan: decode GEMV and prompt GEMM that keep the weights 8-bit, tile shapes, odd shapes, 8-bit memory check; on CUDA also the FP8 tensor-core path against its emulation"),
    ("hattn", "CUDA Hopper and FlashInfer attention: FA3 prefill, sliding window / soft cap / sinks, ragged batches, tensor-core decode, cascade"),
    ("hmla", "CUDA latent-cache MLA (DeepSeek-V2/V3): absorbed up-projections, 576-value cache, tensor cores"),
    ("mlx", "MLX affine group-quantized weights (2 to 8 bits, groups of 32 to 128, f16 and bf16 scales): quantized_linear against the f64 reference; on CUDA every device kernel (GEMV, FP32 tile, tensor cores) on its own"),
    ("hgemm", "CUDA cuBLASLt GEMMs (runtime-loaded) and Hopper CUTLASS WGMMA FP8"),
    ("fp4sm100", "CUDA NVFP4 block-scaled GEMM on datacenter Blackwell (sm_100 tcgen05)")
];

/// Groups whose checks depend on a weight format (`--quants` limits them).
const QUANT_GROUPS: &[&str] = &["linear", "embedding", "moe", "host"];

/// Weight formats the self test knows (GGUF type ids; `format_name` gives the names).
const KINDS: &[u32] = &[
    0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 29, 34, 35, 20, 23, 39, 42, 40, 0x8000_0010, 0x8000_0011, 0x8000_0012, 0x8000_0014,
    0x8000_0015, 0x8000_0016, 0x8000_0018, 0x8000_0019, 0x8000_001A, 0x8000_001C, 0x8000_001D, 0x8000_001E, 0x8000_0020, 0x8000_0021, 0x8000_0030, 0x8000_0031, fllm_gguf_probe::bnb::NF4_B64, fllm_gguf_probe::bnb::NF4_B128,
    fllm_gguf_probe::bnb::FP4_B64, fllm_gguf_probe::bnb::FP4_B128, fllm_gguf_probe::bnb::INT8_ROW,
];

/// The bitsandbytes weight formats (`fllm_gguf_probe::bnb`).
const BNB: [u32; 5] = [
    fllm_gguf_probe::bnb::NF4_B64,
    fllm_gguf_probe::bnb::NF4_B128,
    fllm_gguf_probe::bnb::FP4_B64,
    fllm_gguf_probe::bnb::FP4_B128,
    fllm_gguf_probe::bnb::INT8_ROW,
];

/// Lower case without separators: `Q4_K` and `q4-k` are the same name.
fn normalize(name: &str) -> String {
    name.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

/// The weight formats named in a `--quants` list (`q4_k,q8_0`, a GGUF type number, `q4z` for all Q4Z group sizes, `q4zp` for the act-order ones).
pub fn parse_quants(list: &str) -> Result<Vec<u32>, String> {
    let known = || KINDS.iter().map(|&k| format_name(k)).collect::<Vec<_>>().join(", ");
    let mut kinds = Vec::new();
    for token in list.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let wanted = normalize(token);
        let exact: Vec<u32> = KINDS.iter().copied().filter(|&k| normalize(format_name(k)) == wanted).collect();
        let found = if !exact.is_empty() {
            exact
        } else if let Some(kind) = token.parse::<u32>().ok().filter(|k| KINDS.contains(k)) {
            vec![kind]
        } else {
            // a family: q4z -> q4z32 q4z64 q4z128 (not the act-order q4zp), iq -> every iq format
            KINDS
                .iter()
                .copied()
                .filter(|&k| {
                    let name = normalize(format_name(k));
                    (name.starts_with(&wanted) && !(wanted == "q4z" && name.starts_with("q4zp")) && !(wanted == "q8z" && name.starts_with("q8zp"))) || (wanted == "bnb" && fllm_gguf_probe::bnb::is_bnb(k))
                })
                .collect()
        };
        if found.is_empty() {
            return Err(format!("unknown weight format '{token}' (known: {})", known()));
        }
        for kind in found {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
    }
    if kinds.is_empty() {
        return Err("--quants needs at least one weight format".into());
    }
    Ok(kinds)
}

/// Which checks run: all of them, or the groups and weight formats of `--only` / `--quants`.
#[derive(Clone, Debug, Default)]
pub struct Filter {
    groups: Option<Vec<String>>,
    kinds: Option<Vec<u32>>,
}

impl Filter {
    /// Every check.
    pub fn all() -> Self {
        Self::default()
    }

    /// Parse the values of `--only` and `--quants`.
    pub fn parse(only: Option<&str>, quants: Option<&str>) -> Result<Self, String> {
        let groups = match only {
            None => None,
            Some(list) => {
                let mut groups = Vec::new();
                for name in list.split(',').map(|g| g.trim().to_lowercase()).filter(|g| !g.is_empty()) {
                    if name == "all" {
                        groups.extend(GROUPS.iter().filter(|g| g.0 != "moebench").map(|g| g.0.to_owned()));
                    } else if GROUPS.iter().any(|g| g.0 == name) {
                        groups.push(name);
                    } else {
                        let names: Vec<&str> = GROUPS.iter().map(|g| g.0).collect();
                        return Err(format!("unknown group '{name}' (groups: {})", names.join(", ")));
                    }
                }
                if groups.is_empty() {
                    return Err("--only needs at least one group".into());
                }
                Some(groups)
            }
        };
        let kinds = quants.map(parse_quants).transpose()?;
        Ok(Filter { groups, kinds })
    }

    /// Does any option restrict the run?
    pub fn is_active(&self) -> bool {
        self.groups.is_some() || self.kinds.is_some()
    }

    /// Does the group run? `--quants` alone limits the run to the groups that depend on a weight format.
    pub fn wants_group(&self, group: &str) -> bool {
        match (&self.groups, &self.kinds) {
            (Some(groups), _) => groups.iter().any(|g| g == group),
            (None, Some(_)) => QUANT_GROUPS.contains(&group),
            (None, None) => true,
        }
    }

    /// Was the group named in `--only`? (`moebench` runs only then.)
    pub fn asked_for(&self, group: &str) -> bool {
        self.groups.as_ref().is_some_and(|groups| groups.iter().any(|g| g == group))
    }

    /// Does the weight format run?
    pub fn wants_kind(&self, kind: u32) -> bool {
        self.kinds.as_ref().is_none_or(|kinds| kinds.contains(&kind))
    }

    /// One line for the report: `groups norm,rope; formats q4_k`.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(groups) = &self.groups {
            parts.push(format!("groups {}", groups.join(",")));
        }
        if let Some(kinds) = &self.kinds {
            parts.push(format!("formats {}", kinds.iter().map(|&k| format_name(k)).collect::<Vec<_>>().join(",")));
        }
        if parts.is_empty() {
            "all checks".to_owned()
        } else {
            parts.join("; ")
        }
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "groups": self.groups,
            "formats": self.kinds.as_ref().map(|kinds| kinds.iter().map(|&k| format_name(k)).collect::<Vec<_>>()),
        })
    }
}

/// Unit roundoff of f32.
const U: f64 = 1.0 / 16_777_216.0;

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// What `selftest-gpu` was asked to do.
#[derive(Debug)]
struct Options {
    device: String,
    json: Option<String>,
    filter: Filter,
    strict: bool,
    failures_only: bool,
    expect_skips: Option<String>,
}

#[derive(Debug)]
enum Command {
    Help,
    List,
    Run(Options),
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let mut device = "auto".to_string();
    let (mut json, mut only, mut quants, mut expect_skips) = (None, None, None, None);
    let (mut strict, mut list, mut failures_only) = (false, false, false);
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("missing value for {flag}"))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => return Ok(Command::Help),
            "--device" => device = value(&mut i, "--device")?,
            "--json" => json = Some(value(&mut i, "--json")?),
            "--only" => only = Some(value(&mut i, "--only")?),
            "--quants" => quants = Some(value(&mut i, "--quants")?),
            "--strict" => strict = true,
            "--failures-only" => failures_only = true,
            "--expect-skips" => expect_skips = Some(value(&mut i, "--expect-skips")?),
            "--list" => list = true,
            other => return Err(format!("unknown argument {other}\n{HELP}")),
        }
        i += 1;
    }
    if list {
        return Ok(Command::List);
    }
    Ok(Command::Run(Options { device, json, filter: Filter::parse(only.as_deref(), quants.as_deref())?, strict, failures_only, expect_skips }))
}

/// `--list`: the groups and the weight formats.
fn print_list() {
    println!("groups (--only):");
    for (name, what) in GROUPS {
        println!("  {name:<11} {what}{}", if QUANT_GROUPS.contains(name) { " [depends on weight formats]" } else { "" });
    }
    println!("weight formats (--quants):");
    println!("  {}", KINDS.iter().map(|&k| format_name(k)).collect::<Vec<_>>().join(" "));
}

/// Entry point of `fllm-rs selftest-gpu`.
pub fn run(args: &[String]) -> Result<(), String> {
    let options = match parse_args(args)? {
        Command::Help => {
            println!("{HELP}");
            return Ok(());
        }
        Command::List => {
            print_list();
            return Ok(());
        }
        Command::Run(options) => options,
    };
    clear_records();
    FAILURES_ONLY.store(options.failures_only, std::sync::atomic::Ordering::Relaxed);
    let mut ran = (options.device.clone(), 0usize);
    let mut verdict = run_selected(&options, &mut ran);
    if verdict.is_ok() && options.strict {
        let skipped = records().iter().filter(|r| r.status == Status::Skipped).count();
        if skipped > 0 {
            verdict = Err(format!("{skipped} checks were skipped as unsupported and --strict is set"));
        }
    }
    if verdict.is_ok() {
        if let Some(path) = options.expect_skips.as_deref() {
            verdict = check_expected_skips(path, &records());
        }
    }
    write_json(&options, &ran, &verdict)?;
    verdict
}

/// Skipped checks per (group, op): the report of `skipped_ops` and the quantity `--expect-skips` compares.
fn skipped_ops(records: &[CheckRecord]) -> std::collections::BTreeMap<(String, String), (usize, String)> {
    let mut map = std::collections::BTreeMap::new();
    for r in records.iter().filter(|r| r.status == Status::Skipped) {
        let entry = map.entry((r.group.to_owned(), r.op.clone())).or_insert((0usize, r.message.clone().unwrap_or_default()));
        entry.0 += 1;
    }
    map
}

/// The lines `group | op | count` of the fenced block ```` ```expected-skips ```` of `text` (`#` starts a comment).
fn parse_expected_skips(text: &str) -> Result<std::collections::BTreeMap<(String, String), usize>, String> {
    let mut map = std::collections::BTreeMap::new();
    let mut inside = false;
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.starts_with("```") {
            inside = line.trim_start_matches('`').trim() == "expected-skips" && !inside;
            continue;
        }
        let line = line.split('#').next().unwrap_or("").trim();
        if !inside || line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('|').map(str::trim).collect();
        let count = parts.get(2).and_then(|c| c.parse::<usize>().ok());
        let (Some(group), Some(op), Some(count)) = (parts.first(), parts.get(1), count) else {
            return Err(format!("line {}: expected `group | op | count`, found `{line}`", number + 1));
        };
        map.insert(((*group).to_owned(), (*op).to_owned()), count);
    }
    Ok(map)
}

/// `--expect-skips FILE`: the skipped checks of this run must be exactly the expected ones.
fn check_expected_skips(path: &str, records: &[CheckRecord]) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let expected = parse_expected_skips(&text).map_err(|e| format!("{path}: {e}"))?;
    let actual: std::collections::BTreeMap<(String, String), usize> = skipped_ops(records).into_iter().map(|(k, v)| (k, v.0)).collect();
    let mut problems = Vec::new();
    for (key, &want) in &expected {
        match actual.get(key) {
            None => problems.push(format!("{} / {}: expected {want} skipped, none skipped", key.0, key.1)),
            Some(&have) if have != want => problems.push(format!("{} / {}: expected {want} skipped, found {have}", key.0, key.1)),
            _ => {}
        }
    }
    for (key, have) in &actual {
        if !expected.contains_key(key) {
            problems.push(format!("{} / {}: {have} skipped, not listed in {path}", key.0, key.1));
        }
    }
    if problems.is_empty() {
        println!("skipped checks match {path} ({} entries)", expected.len());
        Ok(())
    } else {
        Err(format!("skipped checks differ from {path}:\n  {}", problems.join("\n  ")))
    }
}

/// Run the checks on the device `--device` names. `auto` tries the devices of the chain in turn (see `devices::device_candidates`).
/// `ran` receives the backend and number of the device the checks ran on.
fn run_selected(options: &Options, ran: &mut (String, usize)) -> Result<(), String> {
    let automatic = crate::devices::is_auto(&options.device);
    let mut last = String::from("no GPU device found");
    for (name, index) in crate::devices::device_candidates(&options.device)? {
        if name == "cpu" {
            if automatic {
                return Err(format!(
                    "{last}; `--device cpu` runs the CPU backend against itself, which checks the test but no device"
                ));
            }
            println!("note: the CPU backend is checked against itself; this tests the self test, not a device");
            *ran = (name, index);
            return run_backend_filtered(&CpuBackend::new(), &options.filter);
        }
        *ran = (name.clone(), index);
        // the outer error: the device could not be created (the next one of an `auto` chain is tried); the inner one: checks failed
        match run_device(&name, index, &options.filter) {
            Ok(verdict) => return verdict,
            Err(error) if automatic => {
                eprintln!("[selftest] --device auto: {} is not usable ({error}); trying the next device", crate::devices::describe_choice(&name, index));
                last = error;
                // like the decoder: where the native vulkan / metal backend cannot be created, the wgpu path of the same API may be
                if matches!(name.as_str(), "vulkan" | "metal") {
                    let wgpu_name = format!("wgpu-{name}");
                    match run_device(&wgpu_name, index, &options.filter) {
                        Ok(verdict) => {
                            *ran = (wgpu_name, index);
                            return verdict;
                        }
                        Err(wgpu_error) => last = format!("{last}; {wgpu_name}: {wgpu_error}"),
                    }
                }
            }
            Err(error) => return Err(error),
        }
    }
    Err(last)
}

/// The gfx950-only check of `hip/hip_gfx950.cu` (v_mfma_scale_f32_16x16x128_f8f6f4 against the scalar reference). Skipped on other GPUs.
#[cfg(feature = "hip")]
fn hip_gfx950_selftest(index: usize) -> Result<(), String> {
    extern "C" {
        fn fllm_gfx950_selftest(msg: *mut std::ffi::c_char, len: usize) -> std::ffi::c_int;
    }
    crate::comm::cuda_ffi::set_device(index)?;
    let mut buf = vec![0u8; 512];
    // SAFETY: the buffer is 512 bytes and the function writes a NUL-terminated message of at most that length.
    let code = unsafe { fllm_gfx950_selftest(buf.as_mut_ptr().cast(), buf.len()) };
    let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
    let text = String::from_utf8_lossy(&buf[..end]).into_owned();
    match code {
        -1 => {
            println!("SKIP  gfx950 scaled MFMA: {text}");
            Ok(())
        }
        0 => {
            println!("PASS  gfx950: {text}");
            Ok(())
        }
        _ => {
            println!("FAIL  gfx950: {text}");
            Err(text)
        }
    }
}

/// Create the backend `name`:`index` and run the checks on it. `Err`: the backend could not be created.
fn run_device(name: &str, index: usize, filter: &Filter) -> Result<Result<(), String>, String> {
    // `wgpu-<api>`: the wgpu implementation of that API even where a native backend exists
    let wgpu_only = name.strip_prefix("wgpu-");
    // native backends (vulkan, metal, hip, sycl, npu, tpu): the same checks against the CPU backend
    if wgpu_only.is_none() {
        if let Some(backend) = super::create_native_backend(name, index)? {
            // hip drives the HIP build of the CUDA kernel library: like `cuda`, check the exact FP32 kernels first and the fast ones
            // against the error their approximations allow
            #[cfg(feature = "hip")]
            if matches!(name, "hip" | "rocm") {
                super::cuda::set_exact_math(true);
                let exact = run_backend_pass(&*backend, filter, true);
                super::cuda::set_exact_math(false);
                println!();
                let fast = run_backend_fast_filtered(&*backend, filter);
                // CDNA4 (gfx950, MI350 / MI355X): the scaled matrix instruction against the scalar reference on the device
                let gfx950 = hip_gfx950_selftest(index);
                return Ok(exact.and(fast).and(gfx950));
            }
            // vulkan: like cuda, the exact FP32 shaders against the FP32 error bound, then the fast variants (cooperative-matrix and
            // integer dot-product kernels, fp16 / int8 activations) against the error their approximations allow
            #[cfg(feature = "vulkan")]
            if matches!(name, "vulkan" | "vulkan-native") {
                super::vulkan::backend::set_exact_math(true);
                println!("kernel variant: exact (FP32 shaders only; tolerance = FP32 worst-case bound; FLLM_VULKAN_EXACT is overridden)");
                let exact = run_backend_pass(&*backend, filter, true);
                super::vulkan::backend::set_exact_math(false);
                println!();
                println!("kernel variant: fast (the shaders a normal run picks for this device: cooperative matrices / int8 dot products / f16; tolerance = FAST_TOL)");
                let fast = run_backend_fast_filtered(&*backend, filter);
                return Ok(exact.and(fast));
            }
            // npu: the projections of 64 or more rows go through the NPU (fp16 compute), so the second pass checks those batch sizes
            if name == "npu" {
                // the native AMD XDNA engine computes in bf16: the exact pass runs with its offload paused, the fast pass with it on
                // (set FLLM_XDNA_MIN_ROWS=1 FLLM_XDNA_MIN_ELEMS=1 FLLM_XDNA_MIN_EFF=0 to send the small test shapes to the NPU)
                #[cfg(feature = "npu-xdna-native")]
                super::npu::xdna::native::pause_offload(true);
                let exact = run_backend_pass(&*backend, filter, true);
                #[cfg(feature = "npu-xdna-native")]
                super::npu::xdna::native::pause_offload(false);
                println!();
                let fast = run_backend_fast_filtered(&*backend, filter);
                return Ok(exact.and(fast));
            }
            return Ok(run_backend_filtered(&*backend, filter));
        }
    }
    #[cfg(feature = "cuda")]
    if name == "cuda" {
        // The self test holds every operation to the FP32 error bound, so it runs the exact kernels; the FP16 tensor-core kernels are
        // covered by the parity runs against the CPU.
        let backend = super::cuda::CudaBackend::new(index).map_err(|e| e.to_string())?;
        super::cuda::set_exact_math(true);
        let exact = run_backend_pass(&backend, filter, true);
        // second pass: the fast kernels, held to the error their approximations allow (fp16 / int8 activations)
        super::cuda::set_exact_math(false);
        println!();
        let fast = run_backend_fast_filtered(&backend, filter);
        return Ok(exact.and(fast));
    }
    let wgpu_api = wgpu_only.unwrap_or(name);
    if matches!(wgpu_api, "vulkan" | "metal" | "dx12" | "opengl" | "gl" | "gpu" | "wgpu") {
        #[cfg(feature = "rust-gpu")]
        {
            let backend = super::wgpu_backend::WgpuBackend::new(wgpu_api, index).map_err(|e| e.to_string())?;
            return Ok(run_backend_filtered(&backend, filter));
        }
        #[cfg(not(feature = "rust-gpu"))]
        {
            let _ = (index, filter);
            return Err(format!("the {wgpu_api} backend needs a build with --features rust-gpu (wgpu) or --features vulkan / metal (native)"));
        }
    }
    let _ = (index, filter);
    Err(format!("the {name} backend is not compiled into this binary (compiled: {})", crate::devices::compiled_backends().join(", ")))
}

/// Verdict of one check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    /// Wrong result, or an error other than "unsupported".
    Failed,
    /// The backend reports the operation or format as unsupported (and does not list the format as supported).
    Skipped,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Failed => "failed",
            Status::Skipped => "skipped",
        }
    }
}

/// One check as it went into the report (`--json`).
#[derive(Clone, Debug)]
pub struct CheckRecord {
    /// `exact` or `fast` (the second pass of `cuda` and `hip`).
    pub pass: &'static str,
    pub group: &'static str,
    pub op: String,
    pub shape: String,
    pub status: Status,
    pub device_error: Option<f64>,
    pub cpu_error: Option<f64>,
    pub tolerance: Option<f64>,
    pub cpu_tolerance: Option<f64>,
    pub device_ms: Option<f64>,
    pub message: Option<String>,
}

/// The records of the checks since the last [`clear_records`] (all passes of one `selftest-gpu` run) and the name of the device.
static RECORDS: std::sync::Mutex<Vec<CheckRecord>> = std::sync::Mutex::new(Vec::new());
static LAST_DEVICE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn records() -> Vec<CheckRecord> {
    RECORDS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn clear_records() {
    RECORDS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// A number for JSON: infinite and NaN errors (a wrong or missing result) become text, since JSON has no such numbers.
fn json_number(value: Option<f64>) -> serde_json::Value {
    match value {
        None => serde_json::Value::Null,
        Some(v) if v.is_finite() => serde_json::json!(v),
        Some(v) if v.is_nan() => serde_json::json!("nan"),
        Some(v) => serde_json::json!(if v > 0.0 { "inf" } else { "-inf" }),
    }
}

/// Checks, ok / failed / skipped per group and in total.
fn tally(records: &[CheckRecord]) -> Vec<(&'static str, [usize; 3])> {
    let mut groups: Vec<(&'static str, [usize; 3])> = GROUPS.iter().map(|g| (g.0, [0; 3])).collect();
    for record in records {
        if let Some((_, counts)) = groups.iter_mut().find(|(name, _)| *name == record.group) {
            counts[match record.status {
                Status::Ok => 0,
                Status::Failed => 1,
                Status::Skipped => 2,
            }] += 1;
        }
    }
    groups.retain(|(_, counts)| counts.iter().sum::<usize>() > 0);
    groups
}

/// `--json FILE`: the backend, device, summary, the counts per group and every check, as a JSON document (`checks` and `failed` keep
/// their meaning of the earlier format: the numbers of checks and failures).
fn write_json(options: &Options, ran: &(String, usize), verdict: &Result<(), String>) -> Result<(), String> {
    let Some(path) = options.json.as_deref() else {
        return Ok(());
    };
    let all = records();
    let count = |status: Status| all.iter().filter(|r| r.status == status).count();
    let groups: serde_json::Map<String, serde_json::Value> = tally(&all)
        .into_iter()
        .map(|(name, c)| (name.to_owned(), serde_json::json!({ "checks": c.iter().sum::<usize>(), "ok": c[0], "failed": c[1], "skipped": c[2] })))
        .collect();
    let results: Vec<serde_json::Value> = all
        .iter()
        .map(|r| {
            serde_json::json!({
                "pass": r.pass,
                "group": r.group,
                "op": r.op,
                "shape": r.shape,
                "status": r.status.as_str(),
                "device_error": json_number(r.device_error),
                "cpu_error": json_number(r.cpu_error),
                "tolerance": json_number(r.tolerance),
                "cpu_tolerance": json_number(r.cpu_tolerance),
                "device_ms": json_number(r.device_ms),
                "message": r.message,
            })
        })
        .collect();
    let mut passes: Vec<&str> = Vec::new();
    for r in &all {
        if !passes.contains(&r.pass) {
            passes.push(r.pass);
        }
    }
    let doc = serde_json::json!({
        "tool": "fllm-rs selftest-gpu",
        "requested_device": options.device,
        "backend": ran.0,
        "device_index": ran.1,
        "device_name": LAST_DEVICE.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        "filter": options.filter.to_json(),
        "strict": options.strict,
        "checks": all.len(),
        "ok_count": count(Status::Ok),
        "failed": count(Status::Failed),
        "skipped": count(Status::Skipped),
        "passes": passes,
        "skipped_ops": skipped_ops(&all)
            .into_iter()
            .map(|((group, op), (count, reason))| serde_json::json!({ "group": group, "op": op, "count": count, "reason": reason }))
            .collect::<Vec<_>>(),
        "groups": groups,
        "ok": verdict.is_ok(),
        "error": verdict.as_ref().err(),
        "results": results,
        "version": env!("CARGO_PKG_VERSION"),
        "commit": env!("FLLM_GIT_COMMIT"),
    });
    std::fs::write(path, serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n").map_err(|e| format!("{path}: {e}"))
}

/// Run every check on `device` and the CPU backend. Usable for any [`Backend`].
pub fn run_backend(device: &dyn Backend) -> Result<(), String> {
    run_backend_filtered(device, &Filter::all())
}

/// [`run_backend`] for the checks `filter` selects.
pub fn run_backend_filtered(device: &dyn Backend, filter: &Filter) -> Result<(), String> {
    run_backend_pass(device, filter, false)
}

/// The exact pass. `fast_pass_follows`: a second pass ([`run_backend_fast_filtered`]) runs afterwards (`cuda`, `hip`), and the groups that
/// need the fast kernels (`sampling`, `host`, `moe`) belong to that one; without it they run here, so that every backend meets them.
pub fn run_backend_pass(device: &dyn Backend, filter: &Filter, fast_pass_follows: bool) -> Result<(), String> {
    println!("fllm-rs selftest-gpu: {} against the CPU backend ({})", device.name(), filter.describe());
    let mut t = Tester::new(device, filter, "exact");
    t.extra_groups = !fast_pass_follows;
    t.print_header();
    t.run_all();
    t.finish("GPU backend")
}

/// The second pass of `selftest-gpu --device cuda`: the fast kernels (tensor-core GEMMs with fp16 activations, integer
/// dot products with int8 activations) over the batch sizes that select their different tile shapes.
pub fn run_backend_fast(device: &dyn Backend) -> Result<(), String> {
    run_backend_fast_filtered(device, &Filter::all())
}

/// [`run_backend_fast`] for the checks `filter` selects.
pub fn run_backend_fast_filtered(device: &dyn Backend, filter: &Filter) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    super::cuda::set_marlin_q4k_enabled(true);
    println!("fllm-rs selftest-gpu: {} fast kernels against the CPU backend ({})", device.name(), filter.describe());
    let mut t = Tester::new(device, filter, "fast");
    t.print_header();
    t.run_fast();
    t.finish("fast-kernel")
}

/// Verdict of a check from the answer of the backend. `claimed`: the backend lists the check's weight format as supported, so an
/// "unsupported" answer is a defect and not a skip.
fn classify(outcome: &Result<Outcome, BackendError>, claimed: bool) -> (Status, Option<String>) {
    match outcome {
        Ok(o) => {
            let ok = o.device <= o.tol && o.cpu <= o.cpu_tol;
            (if ok { Status::Ok } else { Status::Failed }, None)
        }
        Err(BackendError::UnsupportedQuant(quant)) if !claimed => (Status::Skipped, Some(format!("format {quant:?}"))),
        Err(BackendError::UnsupportedOperation(what)) if !claimed => (Status::Skipped, Some(what.clone())),
        Err(error @ (BackendError::UnsupportedQuant(_) | BackendError::UnsupportedOperation(_))) => {
            (Status::Failed, Some(format!("{error} (the backend lists this weight format as supported)")))
        }
        Err(error) => (Status::Failed, Some(error.to_string())),
    }
}

/// Errors of one check, each relative to the error scale of its element.
struct Outcome {
    device: f64,
    cpu: f64,
    tol: f64,
    cpu_tol: f64,
    ms: f64,
}

type Op<'a> =
    dyn Fn(&dyn Backend, &mut dyn Stream, &mut f64) -> Result<Vec<f32>, BackendError> + 'a;

struct Tester<'a> {
    device: &'a dyn Backend,
    cpu: CpuBackend,
    rng: Lcg,
    /// Attention checks of the fast FP16 prompt kernels use a looser bound (set around those checks).
    fast: bool,
    filter: &'a Filter,
    /// `exact` or `fast`.
    pass: &'static str,
    /// Group of the checks that run now (see [`GROUPS`]).
    group: &'static str,
    printed_group: &'static str,
    /// Weight format of the check that runs now; `record` uses it to tell "unsupported" from "claimed but unsupported".
    claim: Option<u32>,
    /// Upload the weights of the linear checks with [`Backend::upload_linear_weight`].
    linear_only: bool,
    /// Run the linear checks through [`Stream::linear_half_scaled`], with activations far outside the FP16 range.
    half_scaled: bool,
    /// Run the `sampling`, `host` and `moe` groups in the exact pass too (set when no fast pass follows, see [`run_backend_pass`]).
    extra_groups: bool,
    records: Vec<CheckRecord>,
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn put(
    backend: &dyn Backend,
    stream: &mut dyn Stream,
    values: &[f32],
) -> Result<DeviceBuffer, BackendError> {
    let mut buf = backend.allocate_buffer(values.len() * 4)?;
    stream.upload(&mut buf, &f32_bytes(values))?;
    Ok(buf)
}

fn get(
    stream: &mut dyn Stream,
    buf: &DeviceBuffer,
    count: usize,
) -> Result<Vec<f32>, BackendError> {
    let mut bytes = vec![0u8; count * 4];
    stream.download(&mut bytes, buf)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Run `f`, wait for the device and store the elapsed milliseconds.
fn timed(
    ms: &mut f64,
    stream: &mut dyn Stream,
    f: impl FnOnce(&mut dyn Stream) -> Result<(), BackendError>,
) -> Result<(), BackendError> {
    let start = Instant::now();
    f(stream)?;
    stream.synchronize()?;
    *ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(())
}

/// Largest `|have - want| / scale` (scale floored at 1e-30). NaN or a length mismatch is
/// infinite.
fn worst(have: &[f32], want: &[f64], scale: &[f64]) -> f64 {
    let mut at = WorstAt { err: 0.0, index: 0, have: 0.0, want: 0.0, scale: 0.0, len: have.len(), want_len: want.len() };
    if have.len() != want.len() {
        at.err = f64::INFINITY;
        return log_worst(at);
    }
    for (i, ((&h, &w), &s)) in have.iter().zip(want).zip(scale).enumerate() {
        let e = (f64::from(h) - w).abs() / s.max(1e-30);
        if e.is_nan() {
            return log_worst(WorstAt { err: f64::INFINITY, index: i, have: h, want: w, scale: s, ..at });
        }
        if e > at.err {
            at = WorstAt { err: e, index: i, have: h, want: w, scale: s, ..at };
        }
    }
    log_worst(at)
}

/// Where the largest error of a `worst` call sits. `record` names it in the message of a check that fails the tolerance, so that no failure is
/// reported without the element, its values and the error scale.
#[derive(Clone, Copy)]
struct WorstAt {
    err: f64,
    index: usize,
    have: f32,
    want: f64,
    scale: f64,
    len: usize,
    want_len: usize,
}

/// Set by `--failures-only`: `Tester::record` prints only the failing checks.
static FAILURES_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static WORST_LOG: std::cell::RefCell<Vec<WorstAt>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn log_worst(at: WorstAt) -> f64 {
    WORST_LOG.with(|log| {
        let mut log = log.borrow_mut();
        if log.len() >= 32 {
            log.remove(0);
        }
        log.push(at);
    });
    at.err
}

/// For checks that compute their own error: records the element of the largest error so that `describe_failure` can name it. `have` and
/// `want` are the two values compared at `index` of `len`, `scale` the error scale; returns `err`.
fn note_worst(err: f64, index: usize, len: usize, have: f32, want: f64, scale: f64) -> f64 {
    log_worst(WorstAt { err, index, have, want, scale, len, want_len: len })
}

/// The message of a check whose error is beyond its tolerance: for the device and for the CPU backend the error, the tolerance and the worst element.
fn describe_failure(o: &Outcome) -> String {
    let log: Vec<WorstAt> = WORST_LOG.with(|l| l.borrow().clone());
    let mut parts = Vec::new();
    for (label, err, tol) in [("device", o.device, o.tol), ("cpu", o.cpu, o.cpu_tol)] {
        if err <= tol {
            continue;
        }
        let found = log.iter().rev().find(|w| w.err.to_bits() == err.to_bits() || (w.err.is_infinite() && err.is_infinite()));
        parts.push(match found {
            Some(w) if w.len != w.want_len => format!("{label}: {} results for {} expected elements", w.len, w.want_len),
            Some(w) if err.is_infinite() => {
                format!("{label}: NaN at element {} of {}: got {}, expected {:.6e}, error scale {:.3e}", w.index, w.len, w.have, w.want, w.scale)
            }
            Some(w) => format!(
                "{label}: max error {err:.3e} (relative to the error scale) > tolerance {tol:.1e} at element {} of {}: got {}, expected {:.6e}, error scale {:.3e}",
                w.index, w.len, w.have, w.want, w.scale
            ),
            None => format!("{label}: error {err:.3e} > tolerance {tol:.1e} (the position of the worst element was not recorded)"),
        });
    }
    if parts.is_empty() {
        format!("error {:.3e} / {:.3e} beyond tolerance {:.1e} / {:.1e}", o.device, o.cpu, o.tol, o.cpu_tol)
    } else {
        parts.join("; ")
    }
}

/// Offset of the 16-byte trailer (`nvfp4_trailer` in cuda.rs) of an NVFP4 device weight of `rows` x `cols`: behind the nibbles (padded to 256) and the
/// swizzled scales, at the next multiple of 256.
fn nvfp4_trailer_offset(rows: usize, cols: usize) -> usize {
    let nibbles = (rows * cols / 2).div_ceil(256) * 256;
    (nibbles + rows.div_ceil(128) * (cols / 64) * 512).div_ceil(256) * 256
}

/// The E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
const E2M1_GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Value of an unsigned E4M3 code (the UE4M3 scale of an NVFP4 block).
fn ue4m3_value(code: u8) -> f64 {
    let (e, m) = (i32::from(code >> 3) & 15, f64::from(code & 7));
    if e == 0 { m * 0.125 * 2f64.powi(-6) } else { (1.0 + m * 0.125) * 2f64.powi(e - 7) }
}

/// Nearest UE4M3 code of `x` (ties to the even code), saturating at 448; 0 for x <= 0.
fn ue4m3_code(x: f64) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    if x >= 448.0 {
        return 0x7E;
    }
    let mut best = 0u8;
    for code in 1..=0x7Eu8 {
        let (d, db) = ((ue4m3_value(code) - x).abs(), (ue4m3_value(best) - x).abs());
        if d < db || (d == db && code % 2 == 0) {
            best = code;
        }
    }
    best
}

/// Index into `E2M1_GRID` of the magnitude nearest to `a`, ties to the even code (cvt.rn.satfinite.e2m1x2.f32): the midpoints 0.25, 1.25, 2.5 and 5 go down,
/// 0.75, 1.75 and 3.5 go up.
fn e2m1_index(a: f64) -> usize {
    let mut best = 0usize;
    for (i, &g) in E2M1_GRID.iter().enumerate().skip(1) {
        let (d, db) = ((g - a).abs(), (E2M1_GRID[best] - a).abs());
        if d < db || (d == db && i % 2 == 0) {
            best = i;
        }
    }
    best
}

/// A row of activations as the NVFP4 GEMM sees it after vLLM's `scaled_fp4_quant` / ModelOpt: per 16 values a UE4M3 scale
/// `round_e4m3(gs * amax / 6)` and E2M1 values `round_rne(x * gs / scale)`. Returns `q * scale` for every value; the GEMM multiplies the dot product
/// of these with the weights by `weight_scale_2 / gs`. The arithmetic is f32 where the GPU kernel is f32, so the two agree on which grid point a value takes.
fn nvfp4_activation_reference(x: &[f32], gs: f32) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for block in x.chunks(16) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let code = ue4m3_code(f64::from(amax * gs * (1.0 / 6.0)));
        let sd = ue4m3_value(code) as f32;
        let inv = if sd > 0.0 { gs / sd } else { 0.0 };
        for &v in block {
            let t = v * inv;
            let q = E2M1_GRID[e2m1_index(f64::from(t.abs()))] * if t < 0.0 { -1.0 } else { 1.0 };
            out.push(q * f64::from(sd));
        }
    }
    out
}

/// The weights of GGUF type 40 (llama.cpp's NVFP4 block: 4 UE4M3 scales + 32 nibble bytes per 64 values, sub-block s byte j holds elements 16 s + j and
/// 16 s + j + 8) as values without the per-tensor factor.
fn nvfp4_weight_values(raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks = cols / 64;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..blocks {
            let block = &raw[(r * blocks + b) * 36..][..36];
            for sub in 0..4 {
                let scale = ue4m3_value(block[sub]);
                for i in 0..16 {
                    let byte = block[4 + sub * 8 + i % 8];
                    let nib = if i < 8 { byte & 15 } else { byte >> 4 };
                    let v = E2M1_GRID[usize::from(nib & 7)] * if nib & 8 != 0 { -1.0 } else { 1.0 };
                    out[r * cols + b * 64 + sub * 16 + i] = (v * scale) as f32;
                }
            }
        }
    }
    out
}

/// Random weights of GGUF type `kind`: uniform [-1, 1] floats, or valid quant blocks with
/// moderate scales (`cpu_selftest::random_weights`).
fn random_kind(rng: &mut Lcg, kind: u32, rows: usize, cols: usize) -> Vec<u8> {
    if let Some(m) = fllm_gguf_probe::mlx_affine(kind) {
        return crate::cpu_mlx::random_weights(m, rows, cols, rng);
    }
    if kind == 12 {
        if let Ok(spec) = std::env::var("FLLM_SELFTEST_TENSOR") {
            if let Some((path, name)) = spec.split_once(':') {
                let m = fllm_gguf_probe::MappedGguf::open(path).expect("open gguf");
                let b = m.tensor_bytes(name).expect("tensor");
                if b.len() == rows * cols / 256 * 144 {
                    return b.to_vec();
                }
            }
        }
    }
    match kind {
        0 => (0..rows * cols)
            .flat_map(|_| rng.unit().to_le_bytes())
            .collect(),
        1 => (0..rows * cols)
            .flat_map(|_| f16::from_f32(rng.unit()).to_le_bytes())
            .collect(),
        30 => (0..rows * cols)
            .flat_map(|_| bf16::from_f32(rng.unit()).to_le_bytes())
            .collect(),
        _ => random_weights(kind, rows, cols, rng),
    }
}

/// One value of a KV pool in the layout documented on [`DeviceKvCache`].
struct PoolView<'a> {
    words: &'a [u16],
    layer_words: usize,
    slots: usize,
    kv: usize,
    group: usize,
    q8: bool,
    /// Set for the formats of `crate::kv_format` other than f16 and q8_0.
    layout: Option<crate::kv_format::KvLayout>,
}

impl PoolView<'_> {
    fn value(&self, layer: usize, slot: usize, c: usize) -> f64 {
        let base = layer * self.layer_words;
        if let Some(layout) = &self.layout {
            return f64::from(layout.value(&self.words[base..base + self.layer_words], slot, c));
        }
        let index = slot * self.kv + c;
        if !self.q8 {
            return f64::from(f16::from_bits(self.words[base + index]).to_f32());
        }
        let q = (self.words[base + index / 2] >> (index % 2 * 8)) as u8 as i8;
        f64::from(q) * self.scale(layer, slot, c / self.group)
    }

    fn scale(&self, layer: usize, slot: usize, g: usize) -> f64 {
        let at = layer * self.layer_words
            + (self.slots * self.kv).div_ceil(2)
            + slot * (self.kv / self.group)
            + g;
        f64::from(f16::from_bits(self.words[at]).to_f32())
    }

    /// Whether every word of `layer` that belongs to no slot in `written` is zero.
    fn untouched_is_zero(&self, layer: usize, written: &[usize]) -> bool {
        if self.layout.is_some() {
            return true;
        }
        let base = layer * self.layer_words;
        let words = &self.words[base..base + self.layer_words];
        let owner_q = |byte: usize| written.contains(&(byte / self.kv));
        if !self.q8 {
            return words.iter().enumerate().all(|(i, &w)| w == 0 || owner_q(i));
        }
        let q_words = (self.slots * self.kv).div_ceil(2);
        let groups = self.kv / self.group;
        words.iter().enumerate().all(|(i, &w)| {
            if i < q_words {
                let low_ok = (w & 0xff) == 0 || owner_q(2 * i);
                let high_ok = (w >> 8) == 0 || owner_q(2 * i + 1);
                low_ok && high_ok
            } else {
                w == 0 || written.contains(&((i - q_words) / groups))
            }
        })
    }
}

fn words_of(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| v as u16).collect()
}

/// Sequences with random block tables, flattened into rows of a paged-attention batch.
struct Batch {
    lengths: Vec<i64>,
    tables: Vec<i64>,
    /// (slot, sequence, position) of every cached position.
    cached: Vec<(usize, usize, usize)>,
    /// Visible length per row for `attention_block` cases (empty for paged cases).
    visible: Vec<i64>,
}

impl<'a> Tester<'a> {
    const SEED: u64 = 0x5eed_f00d;

    fn new(device: &'a dyn Backend, filter: &'a Filter, pass: &'static str) -> Self {
        *LAST_DEVICE.lock().unwrap_or_else(|e| e.into_inner()) = device.name().to_owned();
        Tester {
            device,
            cpu: CpuBackend::new(),
            rng: Lcg(Self::SEED),
            fast: false,
            filter,
            pass,
            group: "",
            printed_group: "",
            claim: None,
            linear_only: false,
            half_scaled: false,
            extra_groups: false,
            records: Vec::new(),
        }
    }

    fn print_header(&self) {
        println!(
            "{:<18} {:<40} {:>9} {:>9} {:>9} {:>10}",
            "op", "shape", "device", "cpu", "tol", "device ms"
        );
    }

    /// Start of a group of checks: `false` when the filter leaves it out. With a filter active every group draws its random data from a
    /// seed of its own, so that `--only` reproduces the data a check had in the full run of the same filter; without a filter the
    /// data stream is the one of the single seed (as it always was).
    fn enter(&mut self, group: &'static str) -> bool {
        if !self.filter.wants_group(group) {
            return false;
        }
        self.group = group;
        if self.filter.is_active() {
            let salt = group.bytes().fold(0u64, |h, b| h.wrapping_mul(131).wrapping_add(u64::from(b)));
            self.rng = Lcg(Self::SEED ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        }
        true
    }

    /// The members of `list` the filter lets through.
    /// GGML types of the IQ1 / IQ2 / IQ3 families (IQ4_NL and IQ4_XS excluded).
    fn is_iq_family(kind: u32) -> bool {
        matches!(kind, 16..=19 | 21 | 22 | 29)
    }

    fn kinds(&self, list: &[u32]) -> Vec<u32> {
        list.iter().copied().filter(|&k| self.filter.wants_kind(k)).collect()
    }

    /// Record the verdict of a check and print its line. An "unsupported" answer is a skip (`SKIPPED (unsupported)`), unless the backend
    /// lists the check's weight format as supported; any other error and a result beyond the tolerance is a failure.
    fn record(&mut self, op: &str, shape: &str, outcome: Result<Outcome, BackendError>) {
        let claimed = self
            .claim
            .take()
            .is_some_and(|kind| self.device.capabilities().supports_quant(QuantType::from_gguf_type_id(kind)));
        // `--device cpu` checks the test with the CPU backend as the device: its kernels are held to the CPU tolerance, which allows for
        // what the tiled CPU kernels do on purpose (Q8 query packing, polynomial exp)
        let outcome = outcome.map(|mut o| {
            // the hybrid NPU backend runs everything but the large prompt projections on the CPU backend
            if matches!(self.device.name(), "CPU" | "npu") {
                o.tol = o.tol.max(o.cpu_tol);
            }
            o
        });
        let (status, mut message) = classify(&outcome, claimed);
        if status == Status::Failed && message.is_none() {
            if let Ok(o) = &outcome {
                message = Some(describe_failure(o));
            }
        }
        // A lost device (the driver killed a job that ran too long, often while the GPU is shared) stays lost: every later check fails with the same error
        // without having run. They stay failures (nothing was verified), but the text says so, and the first one names the check that took the device down.
        if status == Status::Failed && message.as_deref().is_some_and(|m| m.contains("device lost")) {
            static LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if LOST.swap(true, std::sync::atomic::Ordering::Relaxed) {
                message = Some("not run: the device was lost earlier in this run (see the first \"device lost\" failure)".to_owned());
            } else {
                message = message.map(|m| format!("{m}; every later check fails with \"not run\" because the device stays lost"));
            }
        }
        WORST_LOG.with(|l| l.borrow_mut().clear());
        let quiet = status != Status::Failed && FAILURES_ONLY.load(std::sync::atomic::Ordering::Relaxed);
        if !quiet && self.printed_group != self.group {
            println!("== {} ==", self.group);
            self.printed_group = self.group;
        }
        let text = message.clone().unwrap_or_default();
        let measured = outcome.as_ref().ok();
        match (measured, status) {
            _ if quiet => {}
            (Some(o), status) => println!(
                "{op:<18} {shape:<40} {:>9.2e} {:>9.2e} {:>9.2e} {:>10.3} {}",
                o.device,
                o.cpu,
                o.tol,
                o.ms,
                if status == Status::Ok { "ok".to_owned() } else { format!("FAIL: {text}") }
            ),
            (None, Status::Skipped) => println!("{op:<18} {shape:<40} SKIPPED (unsupported): {text}"),
            (None, _) => println!("{op:<18} {shape:<40} FAIL: {text}"),
        }
        self.records.push(CheckRecord {
            pass: self.pass,
            group: self.group,
            op: op.to_owned(),
            shape: shape.to_owned(),
            status,
            device_error: measured.map(|o| o.device),
            cpu_error: measured.map(|o| o.cpu),
            tolerance: measured.map(|o| o.tol),
            cpu_tolerance: measured.map(|o| o.cpu_tol),
            device_ms: measured.map(|o| o.ms),
            message,
        });
    }

    /// A check the backend cannot take at all (reported as `SKIPPED (unsupported)`).
    fn record_skip(&mut self, op: &str, shape: &str, reason: &str) {
        self.record(op, shape, Err(BackendError::UnsupportedOperation(reason.to_owned())));
    }

    /// Print the counts per group and in total, hand the records to the report and return the verdict.
    fn finish(self, label: &str) -> Result<(), String> {
        let count = |status: Status| self.records.iter().filter(|r| r.status == status).count();
        let (ok, failed, skipped) = (count(Status::Ok), count(Status::Failed), count(Status::Skipped));
        let groups = tally(&self.records);
        if groups.len() > 1 {
            println!("{:<12} {:>7} {:>7} {:>7} {:>8}", "group", "checks", "ok", "failed", "skipped");
            for (name, c) in &groups {
                println!("{name:<12} {:>7} {:>7} {:>7} {:>8}", c.iter().sum::<usize>(), c[0], c[1], c[2]);
            }
        }
        println!("{} checks, {failed} failed, {skipped} skipped (unsupported), {ok} ok", self.records.len());
        RECORDS.lock().unwrap_or_else(|e| e.into_inner()).extend(self.records);
        if failed > 0 {
            return Err(format!("{failed} {label} checks failed"));
        }
        Ok(())
    }

    /// Run `op` on the device and on the CPU backend; returns both outputs and the device
    /// time.
    fn both(&self, op: &Op<'_>) -> Result<(Vec<f32>, Vec<f32>, f64), BackendError> {
        let mut stream = self.device.create_stream()?;
        let mut ms = 0.0;
        let device = op(self.device, stream.as_mut(), &mut ms)?;
        let mut cpu_stream = self.cpu.create_stream()?;
        let mut cpu_ms = 0.0;
        // the CPU backend is the reference: if it says "unsupported" the check itself is broken, which must not look like a skip
        let cpu = op(&self.cpu, cpu_stream.as_mut(), &mut cpu_ms).map_err(|e| match e {
            BackendError::UnsupportedQuant(_) | BackendError::UnsupportedOperation(_) => {
                BackendError::DriverError(format!("the CPU reference reports: {e}"))
            }
            other => other,
        })?;
        Ok((device, cpu, ms))
    }

    /// Largest error the fast kernels may have relative to the error scale: fp16 activations are good to 5e-4 per
    /// term, int8 activations to about 1e-3 on random data (llama.cpp makes the same trade): 4e-3 catches real errors.
    const FAST_TOL: f64 = 4e-3;

    fn run_fast(&mut self) {
        if self.enter("linear") {
            self.fast_linear_cases();
        }
        if self.enter("mlx") {
            self.mlx_cases(true);
        }
        if self.enter("sampling") {
            self.sampling_cases();
        }
        if self.enter("host") {
            self.host_cases();
        }
        if self.enter("moe") {
            self.moe_cases();
        }
        if self.filter.asked_for("moebench") && self.enter("moebench") {
            self.moe_bench_cases();
        }
        if self.enter("fuse") {
            self.fuse_cases();
        }
        if self.enter("image") {
            self.image_linear_cases();
            self.image_attention_cases();
            self.image_conv_cases();
            #[cfg(feature = "cuda")]
            self.upload_cases();
            self.image_bench_cases();
        }
        if self.enter("video") {
            self.video_cases();
            self.video_bench_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("prefill") {
            self.prefill_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("smallm") {
            self.smallm_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("actdtype") {
            self.actdtype_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("w8a8") {
            self.w8a8_cases();
        }
        if self.enter("fp8blk") {
            self.fp8blk_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("hattn") {
            self.hattn_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("hmla") {
            self.hmla_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("hgemm") {
            self.hgemm_cases();
        }
        #[cfg(feature = "cuda")]
        if self.enter("fp4sm100") {
            self.fp4sm100_cases();
        }
        // last: the random data of the cases above does not depend on these
        if self.enter("attention") {
            for kind in [1, 2] {
                for case in long_prompt_cases(kind) {
                    let label = format!("attention {}", if case.kind == 1 { "f16" } else { "q8" });
                    let shape = case.describe();
                    let r = self.attention(&case);
                    self.record(&label, &shape, r);
                }
            }
        }
    }

    /// The fast linear kernels per format, the Marlin shapes and the shared-activation cases.
    fn fast_linear_cases(&mut self) {
        // widths that are multiples of 256 take the aligned device layouts; batches select the single-token,
        // integer dot-product, small-tile and (auto-tuned) large-tile kernels
        for kind in self.kinds(&[2u32, 3, 6, 7, 8, 12, 13, 14, 20, 23, 39, 42, 10, 11, 16, 17, 18, 19, 21, 22, 29]) {
            // 12: a partly filled 16-token integer-dot kernel (mmvq_x.cuh)
            for batch in [1usize, 2, 3, 4, 5, 8, 12, 16, 40, 129, 356] {
                let with_bias = batch == 3 || batch == 129;
                let r = self.linear(kind, 259, 1024, batch, with_bias).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("259x1024 batch {batch}{}", if with_bias { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // prompt-sized batches over wide, odd-block-count rows (the tiled matrix-matrix kernel: tile edges in both directions, many K steps)
        for kind in self.kinds(&[2u32, 8, 12, 14, 10, 11]) {
            let block = if matches!(kind, 10..=14) { 256 } else { 32 };
            for (rows, batch) in [(130usize, 65usize), (66, 505)] {
                let cols = 9 * block;
                let r = self.linear(kind, rows, cols, batch, batch == 505).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("{rows}x{cols} batch {batch}{}", if batch == 505 { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // bitsandbytes NF4 / FP4 / int8 (the packed blocks stay packed on the device): odd block counts, a row of many blocks, every batch size
        for kind in self.kinds(&BNB) {
            let block = fllm_gguf_probe::bnb::layout(kind).map_or(64, |l| l.block);
            for cols in [5 * block, 16 * block] {
                for batch in [1usize, 2, 3, 4, 5, 8, 16, 40, 129, 356] {
                    let with_bias = batch == 3 || batch == 129;
                    let r = self.linear(kind, 259, cols, batch, with_bias).map(|mut o| {
                        o.tol = o.tol.max(Self::FAST_TOL);
                        o
                    });
                    self.record(
                        &format!("fast linear {}", format_name(kind)),
                        &format!("259x{cols} batch {batch}{}", if with_bias { " +bias" } else { "" }),
                        r,
                    );
                }
            }
            // prompt-sized batches over wide rows: tile edges in both directions, many K steps
            for (rows, batch) in [(130usize, 65usize), (66, 505)] {
                let cols = 9 * block;
                let r = self.linear(kind, rows, cols, batch, batch == 505).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("{rows}x{cols} batch {batch}{}", if batch == 505 { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // 4-bit AWQ / GPTQ weights (Marlin GEMM): rows and columns multiples of 128, every batch size the decoder produces
        for kind in self.kinds(&[0x8000_0010u32, 0x8000_0011, 0x8000_0012, 0x8000_0018, 0x8000_0019, 0x8000_001A]) {
            for batch in [1usize, 2, 3, 4, 5, 8, 16, 17, 40, 129, 356] {
                let with_bias = batch == 3 || batch == 129;
                let r = self.linear(kind, 384, 1024, batch, with_bias).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("384x1024 batch {batch}{}", if with_bias { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // 4-bit GPTQ weights with act-order (Q4ZP): rows and columns multiples of 128
        for kind in self.kinds(&[0x8000_0014u32, 0x8000_0015, 0x8000_0016, 0x8000_001C, 0x8000_001D, 0x8000_001E]) {
            for batch in [1usize, 2, 3, 4, 5, 8, 16, 17, 40, 129, 356] {
                let with_bias = batch == 3 || batch == 129;
                let r = self.linear(kind, 384, 1024, batch, with_bias).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("384x1024 batch {batch}{}", if with_bias { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // packed ExLlamaV2 / ExLlamaV3 matrices (native kernels; backends without them expand at upload and still have to agree): EXL2 widths
        // are multiples of 32 (33 groups here: an odd count, mixed widths, codes straddling words), EXL3 rows and columns multiples of 128;
        // batches above 128 take several passes of the EXL3 kernels
        for kind in self.kinds(&[0x8000_0030u32, 0x8000_0031]) {
            let shapes: &[(usize, usize)] = if kind == 0x8000_0030 { &[(131, 1056), (40, 96)] } else { &[(384, 1024), (128, 384)] };
            for &(rows, cols) in shapes {
                for batch in [1usize, 2, 3, 4, 5, 8, 16, 17, 40, 129, 356] {
                    let with_bias = batch == 3 || batch == 129;
                    let r = self.linear(kind, rows, cols, batch, with_bias).map(|mut o| {
                        o.tol = o.tol.max(Self::FAST_TOL);
                        o
                    });
                    self.record(
                        &format!("fast linear {}", format_name(kind)),
                        &format!("{rows}x{cols} batch {batch}{}", if with_bias { " +bias" } else { "" }),
                        r,
                    );
                }
            }
        }
        // 8-bit FP8 weights (Marlin GEMM): rows and columns multiples of 128
        for kind in self.kinds(&[0x8000_0020u32]) {
            for batch in [1usize, 2, 3, 4, 5, 8, 16, 17, 40, 129, 356] {
                let with_bias = batch == 3 || batch == 129;
                let r = self.linear(kind, 384, 1024, batch, with_bias).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("384x1024 batch {batch}{}", if with_bias { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // block-wise FP8 (FP8B): the weights stay 8-bit on the device, the kernels apply the tile scales; the CPU kernel (`cpu_fp8`) is the reference of
        // the CPU backend. Decode batches (1 .. 16 tokens), the prompt kernel (more than 16), widths that are not a multiple of 16 (no tensor-core
        // tile) or of the 128-wide tile, rows that end inside a tile row. The FP8 tensor-core path (sm_89 and newer; it rounds the activations to FP8)
        // is switched off here and checked against its own emulation by the `fp8blk` group.
        if self.filter.wants_kind(0x8000_0021) {
            #[cfg(feature = "cuda")]
            crate::backend::cuda::hopper_fp8::set_fp8_gemm_mode(0);
            for (rows, cols) in [(384usize, 1024usize), (259, 1000), (200, 640)] {
                for batch in [1usize, 2, 3, 4, 5, 8, 9, 16, 17, 40, 129, 356] {
                    let with_bias = batch == 3 || batch == 129;
                    let r = self.linear(0x8000_0021, rows, cols, batch, with_bias).map(|mut o| {
                        o.tol = o.tol.max(Self::FAST_TOL);
                        o
                    });
                    self.record(
                        "fast linear fp8b",
                        &format!("{rows}x{cols} batch {batch}{}", if with_bias { " +bias" } else { "" }),
                        r,
                    );
                }
            }
            #[cfg(feature = "cuda")]
            crate::backend::cuda::hopper_fp8::set_fp8_gemm_mode(-1);
        }
        // NVFP4 through the Marlin W4A16 kernel (the default on GPUs without FP4 tensor cores, FLLM_NVFP4_MARLIN=1 elsewhere); the
        // FP4 tensor-core kernel quantizes its activations to FP4 and is held to a looser bound by the model tests instead
        if self.filter.wants_kind(40) && std::env::var_os("FLLM_NVFP4_MARLIN").is_some() {
            for batch in [1usize, 2, 4, 8, 16, 40, 129, 356] {
                let r = self.linear(40, 384, 1024, batch, batch == 3 || batch == 129).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record("fast linear nvfp4", &format!("384x1024 batch {batch} (Marlin)"), r);
            }
        }
        // NVFP4 on the FP4 tensor cores (W4A4): the activations are quantized to FP4 with the per-tensor factor of the checkpoint's input_scale, exactly as
        // vLLM does, and the result is compared with a CPU simulation of that recipe. Skipped (unsupported) where the weights do not stay NVFP4
        // on the device (no sm_12x GPU, FLLM_NVFP4_MARLIN). `calibrated` tokens span 6 orders of magnitude, so a missing activation factor (FLLM_NVFP4_ACT_SCALE=off) fails.
        if self.filter.wants_kind(40) && std::env::var_os("FLLM_NVFP4_MARLIN").is_none() && std::env::var_os("FLLM_CUDA_EXACT").is_none() {
            // (rows, columns, batch, input_scale factor, result kind). Every round draws new data and runs the cases in another order (forward,
            // reversed, rotated, ...), so that state left behind by one case (cached activations, scratch, a weight buffer reused at the same address)
            // meets different successors. FLLM_SELFTEST_NVFP4_ROUNDS sets the number of rounds (default 2).
            let cases: [(usize, usize, usize, f32, u8); 10] = [
                (384, 1024, 1, 1.0, 0),
                (384, 1024, 8, 1.0, 0),
                (384, 1024, 40, 1.0, 0),
                (384, 1024, 129, 1.0, 0),
                (384, 1024, 356, 1.0, 0),
                (384, 1024, 129, 0.25, 0), // input_scale smaller than calibrated: activations saturate at 448 * 6 / 4
                (384, 1024, 356, 1.0, 1),  // accumulating epilogue (output projections)
                (384, 1024, 356, 1.0, 2),  // FP16 results (q/k/v, gate/up)
                (384, 1024, 356, 1.0, 3),  // after an RMSNorm (FLLM_FUSE_NVFP4_NORM=1 runs both in one kernel)
                (768, 2048, 200, 1.0, 0),  // another shape: a weight buffer of a different size follows the others
            ];
            let rounds = std::env::var("FLLM_SELFTEST_NVFP4_ROUNDS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1);
            for round in 0..rounds {
                let mut order: Vec<usize> = (0..cases.len()).collect();
                match round % 3 {
                    1 => order.reverse(),
                    2 => order.rotate_left(4),
                    _ => {}
                }
                for i in order {
                    let (rows, cols, batch, factor, mode) = cases[i];
                    let r = self.nvfp4_w4a4(rows, cols, batch, factor, mode);
                    let label = match mode {
                        1 => " +acc",
                        2 => " f16",
                        3 => " +rms_norm",
                        _ => "",
                    };
                    let again = if round == 0 { String::new() } else { format!(" round {round}") };
                    self.record("nvfp4 w4a4", &format!("{rows}x{cols} batch {batch} input_scale x{factor}{label}{again}"), r);
                }
            }
        }
        // 32-value formats at a width that is no multiple of 256 (2880 = 90 blocks, like gpt-oss): padded device layout
        for kind in self.kinds(&[2u32, 3, 6, 7, 8, 20, 39, 42]) {
            for batch in [1usize, 3, 5, 40, 356] {
                let r = self.linear(kind, 131, 2880, batch, batch == 3).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    &format!("fast linear {}", format_name(kind)),
                    &format!("131x2880 batch {batch}{}", if batch == 3 { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // Marlin Q4_K tensor-core shapes (kind 12, 256-aligned rows and cols)
        for &(rows, cols, batches) in &[
            (4096, 4096, &[1usize, 2, 8, 15, 16, 17, 31, 33, 64, 65, 100, 129, 200, 356, 512][..]),
            (4096, 14336, &[16usize][..]),
            (14336, 4096, &[16usize, 17, 100, 356][..]),
            (4096, 14336, &[17usize, 100][..]),
        ] {
            for &batch in batches {
                if !self.filter.wants_kind(12) {
                    continue;
                }
                let r = self.linear(12, rows, cols, batch, false).map(|mut o| {
                    o.tol = o.tol.max(Self::FAST_TOL);
                    o
                });
                self.record(
                    "fast linear q4_k (Marlin)",
                    &format!("{rows}x{cols} batch {batch}"),
                    r,
                );
            }
        }

        // q/k/v style: the same activations through formats with different FP16 layouts, in both orders
        for kinds in [[12u32, 14], [14, 12], [12, 13], [13, 12]] {
            if !(self.filter.wants_kind(kinds[0]) && self.filter.wants_kind(kinds[1])) {
                continue;
            }
            // (batch 16 after another GEMM on the same stream differs by a few percent in the small-batch split-K kernels of
            // qgemm4k/5k/6k; the models do not show it, see docs/cuda-qgemm4k.md)
            for batch in [40usize, 129] {
                let r = self.shared_input(kinds, 4096, 4096, batch);
                self.record(
                    "shared input",
                    &format!("{}+{} 4096x4096 batch {batch}", format_name(kinds[0]), format_name(kinds[1])),
                    r,
                );
            }
        }
    }

    /// Weights that are uploaded for matrix products only, in the shapes of Z-Image and FLUX: one row (modulation), a few text tokens, one tile of
    /// 64 rows and its neighbours. On CUDA a Q4_K weight has no plain blocks then, so a batch that the Marlin GEMM declines is an error here.
    fn image_linear_cases(&mut self) {
        self.linear_only = true;
        for kind in [12u32, 8] {
            for (rows, cols, batches) in [
                (256, 256, &[1usize, 5, 16, 17, 64, 65, 300][..]),
                (3840, 3840, &[1, 48, 129][..]),
                (3072, 12288, &[7, 80][..]),
                (18432, 3072, &[1, 3][..]),
            ] {
                for &batch in batches {
                    let bias = batch % 2 == 1;
                    let r = self.linear(kind, rows, cols, batch, bias).map(|mut o| {
                        o.tol = o.tol.max(Self::FAST_TOL);
                        o
                    });
                    self.record(
                        &format!("matrix only {}", format_name(kind)),
                        &format!("{rows}x{cols} batch {batch}{}", if bias { " +bias" } else { "" }),
                        r,
                    );
                }
            }
        }
        // dense 16-bit weights with the activations scaled into the FP16 range and the result scaled back
        self.half_scaled = true;
        for kind in [1u32, 30] {
            for (rows, cols, batch) in [(256, 256, 9usize), (256, 512, 65), (320, 128, 300), (3840, 3840, 33), (1000, 200, 130)] {
                for bias in [false, true] {
                    let r = self.linear(kind, rows, cols, batch, bias).map(|mut o| {
                        o.tol = o.tol.max(Self::FAST_TOL);
                        o
                    });
                    self.record(
                        &format!("half scaled {}", format_name(kind)),
                        &format!("{rows}x{cols} batch {batch}{}", if bias { " +bias" } else { "" }),
                        r,
                    );
                }
            }
        }
        // GGUF blocks unpacked to FP16 first: from 96 rows on, in one piece and in two (above 96 MB)
        for kind in [8u32, 12, 14, 2] {
            for (rows, cols, batch) in [(256, 512, 96usize), (264, 768, 300), (3840, 3840, 130), (16384, 3840, 97)] {
                for bias in [false, true] {
                    if (rows > 4000 && kind != 8) || (rows > 1000 && (bias || !matches!(kind, 8 | 12))) {
                        continue;
                    }
                    let r = self.linear(kind, rows, cols, batch, bias).map(|mut o| {
                        o.tol = o.tol.max(Self::FAST_TOL);
                        o
                    });
                    self.record(
                        &format!("half scaled {}", format_name(kind)),
                        &format!("{rows}x{cols} batch {batch}{}", if bias { " +bias" } else { "" }),
                        r,
                    );
                }
            }
        }
        self.half_scaled = false;
        self.linear_only = false;
    }

    /// The fast bidirectional attention: blocks of 64 queries and 32 keys and their neighbours, several sequences in one block, grouped keys and
    /// values, head dimensions that are padded, the 30 heads of Z-Image and the 24 of FLUX.
    fn image_attention_cases(&mut self) {
        for (sequences, seq_len, heads, kv_heads, head_dim) in [
            (1usize, 1usize, 2usize, 2usize, 64usize),
            (1, 7, 4, 4, 128),
            (1, 31, 2, 1, 40),
            (1, 64, 4, 2, 64),
            (1, 65, 4, 4, 128),
            (1, 130, 6, 2, 96),
            (1, 300, 1, 1, 512),
            (1, 1000, 4, 2, 160),
            (1, 4624, 1, 1, 512),
            (1, 100, 2, 1, 1024),
            (1, 1560, 1, 1, 1024),
            (1, 300, 30, 30, 128),
            (1, 513, 24, 24, 128),
            (3, 33, 4, 4, 64),
            (5, 13, 4, 2, 24),
            (4, 100, 8, 8, 128),
        ] {
            let r = self.encoder_attention(sequences, seq_len, heads, kv_heads, head_dim, None, None).map(|mut o| {
                o.tol = o.tol.max(Self::FAST_TOL);
                o
            });
            self.record("attn_encoder", &format!("b{sequences} s{seq_len} h{heads}/{kv_heads} d{head_dim}"), r);
        }
    }

    /// Large weights go through two pinned buffers of 16 MiB: below the limit for it, exactly one buffer, a last piece that is not full, three buffers.
    /// Read back from the device and compared byte by byte.
    #[cfg(feature = "cuda")]
    fn upload_cases(&mut self) {
        if matches!(self.device.name(), "CPU" | "npu") {
            return;
        }
        for (rows, cols) in [(1000usize, 1024usize), (8192, 1024), (8200, 1030), (12300, 2048)] {
            for quant in [QuantType::F16, QuantType::BF16] {
                // (finite values in both formats, every byte position differs)
                let raw: Vec<u8> = (0..rows * cols).flat_map(|i| (((i * 40_503) >> 3) as u16 & 0xbbff).to_le_bytes()).collect();
                let r = (|| -> Result<Outcome, BackendError> {
                    let start = std::time::Instant::now();
                    let weight = self.device.upload_weight("upload", &raw, quant, rows, cols, None)?;
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    let want = if weight.quant_type == quant { raw.clone() } else { super::bf16_bytes_as_f16(&raw) };
                    let mut got = vec![0u8; want.len()];
                    let mut stream = self.device.create_stream()?;
                    stream.download(&mut got, &weight.buffer)?;
                    let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    self.device.free_buffer(weight.buffer)?;
                    Ok(Outcome { device: wrong as f64, cpu: 0.0, tol: 0.0, cpu_tol: 0.0, ms })
                })();
                self.record("weight upload", &format!("{rows}x{cols} {quant:?}"), r);
            }
        }
    }

    /// Convolutions on the FP16 tensor cores: with and without the copy into columns, widths that four pixels do not divide, more pixels than one
    /// piece of the 64 MB scratch buffer holds (the last piece is smaller), and one that stays on the direct kernel.
    fn image_conv_cases(&mut self) {
        for (c_in, h, w, c_out, k, pad) in [
            (3usize, 9usize, 7usize, 5usize, 3usize, 0usize),
            (16, 33, 31, 16, 3, 1),
            (16, 41, 27, 8, 3, 0),
            (32, 64, 64, 48, 1, 0),
            (24, 50, 34, 16, 5, 2),
            (64, 243, 251, 8, 3, 1),
            // columns read once per channel: one row, one group of pixels, more than one piece, the widest one, more than one product
            (16, 1, 64, 8, 3, 1),
            (16, 64, 4, 8, 3, 1),
            (16, 37, 44, 24, 3, 1),
            (8, 9, 512, 8, 3, 1),
            (64, 244, 252, 8, 3, 1),
            (8, 9, 516, 8, 3, 1),
        ] {
            let r = self.img_conv2d_nchw(c_in, h, w, c_out, k, k, pad, true);
            self.record("conv2d_nchw", &format!("{c_in}x{h}x{w}->{c_out} k={k}x{k} p={pad}"), r);
        }
        // stride 2 with zeros on both sides and only behind: odd sizes, one output pixel in a row, more columns than the scratch buffer holds
        for (c_in, c_out, h, w) in [(16usize, 24usize, 32usize, 32usize), (16, 8, 33, 47), (64, 8, 64, 2), (128, 2, 346, 342)] {
            let r = self.img_conv2d_s2_pad1(c_in, c_out, h, w, true);
            self.record("conv2d_s2_pad1", &format!("{c_in}x{h}x{w}->{c_out}"), r);
            let r = self.vid_conv2d_s2_pad0101(c_in, c_out, h, w, true);
            self.record("wan_conv2d_s2_pad0101", &format!("{c_in}x{h}x{w}->{c_out}"), r);
        }
    }

    /// Greedy sampling on the device.
    fn sampling_cases(&mut self) {
        for (rows, vocab) in [(1usize, 151_936usize), (7, 128_256), (32, 151_936), (3, 1000), (5, 7)] {
            let r = self.argmax(rows, vocab);
            self.record("argmax", &format!("{rows} rows x {vocab}"), r);
            let r = self.argmax_prob(rows, vocab);
            self.record("argmax_prob", &format!("{rows} rows x {vocab}"), r);
        }
        for (rows, vocab) in [(6usize, 1000usize), (5, 32_003), (3, 151_936)] {
            let r = self.sample_controls(rows, vocab);
            self.record("sample_rows controls", &format!("{rows} rows x {vocab}: greedy with penalties, bias and grammar mask"), r);
            let r = self.sample_filters(rows.max(6), vocab);
            self.record("sample_rows filters", &format!("{} rows x {vocab}: top-k, top-p, min-p, typical-p, seeded draws", rows.max(6)), r);
            let r = self.sample_alternatives(vocab);
            self.record("sample_rows logprobs", &format!("{vocab} vocabulary: raw and processed log-probabilities, top alternatives"), r);
        }
        let r = self.sample_independent_of_the_batch(4000);
        self.record("sample_rows batch independence", "the same seeded row at other batch positions and sizes", r);
        let r = self.sample_distribution(40);
        self.record("sample_rows distribution", "8192 draws from one row against the host sampler's distribution", r);
        use crate::backend::act_dtype::ActDtype;
        for (kind, act) in [(30u32, ActDtype::Bf16), (1, ActDtype::F16), (0, ActDtype::F32), (30, ActDtype::F32), (1, ActDtype::Bf16), (0, ActDtype::Bf16)] {
            let r = self.async_launches(11, 1000, 96, kind, act);
            self.record("async decode launches", &format!("argmax / sampler results in two slots, embedding rows of the sampled ids and of given ids (table kind {kind}, {act:?} activations)"), r);
        }
        for (rows, vocab) in [(11usize, 1000usize), (16, 32_003)] {
            let r = self.async_penalties(rows, vocab);
            self.record("async decode penalties", &format!("{rows} rows x {vocab}: the sampled ids join the penalty lists in the kernel"), r);
        }
    }

    /// Penalties on a step launched ahead of time: the ids of the launch before it join the penalty lists inside the kernel (`append_last`), and the
    /// result must be exactly that of a blocking call whose lists hold them (`DeviceSampleJob::with_appended`), for rows that list the token already and
    /// rows that do not, with and without penalties, greedy and sampled.
    fn async_penalties(&mut self, rows: usize, vocab: usize) -> Result<Outcome, BackendError> {
        let mut stream = self.device.create_stream()?;
        if !stream.async_launches() {
            return Err(BackendError::UnsupportedOperation("async_launches".into()));
        }
        let logits = self.rng.vector(rows * vocab, 3.0);
        let buf = put(self.device, stream.as_mut(), &logits)?;
        let words = vocab.div_ceil(32);
        let stride = 4;
        let mask = vec![0u32; words];
        let params: Vec<crate::backend::SampleRowParams> = (0..rows)
            .map(|r| crate::backend::SampleRowParams { temperature: 0.5 + 0.1 * (r % 4) as f32, seed: 77 + r as u64, draw: (3 * r) as u64, ..Default::default() })
            .collect();
        let batch = crate::backend::SampleBatch { rows: &params, pen: &[], bias: &[], mask: &mask, mask_words: words, top_stride: stride };
        let start = Instant::now();
        let mut wrong = 0usize;
        // penalties: the ids of the launch before join the lists inside the kernel, exactly as if the lists had held them
        let previous = {
            if !stream.sample_rows_async(&buf, vocab, &batch, 0, true, false)? {
                return Err(BackendError::DriverError("an asynchronous launch was refused".into()));
            }
            stream.async_collect(0, rows, stride, &params)?.ids
        };
        // the token of the launch before is a strong candidate again, so that counting it (or not) changes the distribution that the processed
        // log-probabilities and the alternatives report
        let mut boosted = logits.clone();
        for (r, &last) in previous.iter().enumerate() {
            if last >= 0 {
                boosted[r * vocab + last as usize] += 2.5;
            }
        }
        let buf = put(self.device, stream.as_mut(), &boosted)?;
        let mut job = crate::rust_decoder::DeviceSampleJob { mask_words: words, mask: mask.clone(), append_last: true, top_stride: stride, ..Default::default() };
        for (r, &last) in previous.iter().enumerate() {
            let mut p = crate::backend::SampleRowParams {
                temperature: if r % 3 == 0 { 0.0 } else { 0.8 },
                seed: 9 + r as u64,
                draw: (5 * r) as u64,
                logprobs_mode: 2,
                top_n: stride as i32,
                ..Default::default()
            };
            p.pen_off = job.pen.len() as i32;
            if r % 4 != 3 {
                p.repetition_penalty = 1.0 + 0.1 * (r % 4) as f32;
                p.presence_penalty = if r % 2 == 0 { 0.3 } else { 0.0 };
                p.frequency_penalty = if r % 4 == 2 { 0.15 } else { 0.0 };
                if p.repetition_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 {
                    p.presence_penalty = 0.1;
                }
                let mut list = std::collections::BTreeMap::<i32, i32>::new();
                for k in 0..6 {
                    list.insert(((self.rng.next() % vocab as u64) as i32).max(0), 1 + k % 3);
                }
                // every other row already lists the token the launch before sampled
                if r % 2 == 0 && last >= 0 {
                    list.insert(last, 2);
                } else if last >= 0 {
                    list.remove(&last);
                }
                job.pen.extend(list);
            }
            p.pen_len = job.pen.len() as i32 - p.pen_off;
            p.mask_row = -1;
            job.rows.push(p);
        }
        if !stream.sample_rows_async(&buf, vocab, &job.batch(), 1, true, true)? {
            return Err(BackendError::DriverError("an asynchronous launch was refused".into()));
        }
        let got = stream.async_collect(1, rows, stride, &job.rows)?;
        let ids64: Vec<i64> = previous.iter().map(|&v| i64::from(v)).collect();
        let expected_job = job.with_appended(&ids64, vocab);
        let want = stream.sample_rows(&buf, vocab, &expected_job.batch())?;
        wrong += usize::from(got.ids != want.ids);
        wrong += got.logprobs.iter().zip(&want.logprobs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        wrong += got.top_ids.iter().zip(&want.top_ids).filter(|(a, b)| a != b).count();
        wrong += got.top_logprobs.iter().zip(&want.top_logprobs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        // the list without the appended token is a different request: the comparison above can tell
        let unappended = stream.sample_rows(&buf, vocab, &job.batch())?;
        if rows >= 8 && unappended.logprobs.iter().zip(&want.logprobs).all(|(a, b)| a.to_bits() == b.to_bits()) {
            wrong += 100_000;
        }
        let ms = start.elapsed().as_secs_f64() * 1e3;
        Ok(Outcome { device: if wrong == 0 { 0.0 } else { f64::INFINITY }, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms })
    }

    /// The pieces of a decode step launched ahead of time: `argmax_rows_async` and `sample_rows_async` into the two result slots must collect exactly what
    /// the blocking calls return, and `embed_gather_sampled` must write the table rows of the ids the last launch sampled in the activation format (row 0
    /// for the padding rows and for the id -1 that a mask without a single allowed token produces).
    fn async_launches(&mut self, rows: usize, vocab: usize, hidden: usize, kind: u32, act: crate::backend::act_dtype::ActDtype) -> Result<Outcome, BackendError> {
        use crate::backend::act_dtype::ActDtype;
        let mut stream = self.device.create_stream()?;
        if !stream.async_launches() {
            return Err(BackendError::UnsupportedOperation("async_launches".into()));
        }
        if !stream.set_act_dtype(act) {
            return Err(BackendError::UnsupportedOperation("activation format".into()));
        }
        let logits = self.rng.vector(rows * vocab, 3.0);
        let buf = put(self.device, stream.as_mut(), &logits)?;
        let words = vocab.div_ceil(32);
        let stride = 4;
        let mut params = Vec::new();
        for r in 0..rows {
            let mut p = crate::backend::SampleRowParams { temperature: 0.5 + 0.1 * (r % 4) as f32, seed: 77 + r as u64, draw: (3 * r) as u64, ..Default::default() };
            if r % 3 == 1 {
                p.top_k = 30;
            }
            if r % 3 == 2 {
                p.top_p = 0.8;
                p.logprobs_mode = 1;
                p.top_n = stride as i32;
            }
            if r + 1 == rows {
                // a mask that allows no token: the sampler returns -1
                p.mask_row = 0;
            }
            params.push(p);
        }
        let mask = vec![0u32; words];
        let batch = crate::backend::SampleBatch { rows: &params, pen: &[], bias: &[], mask: &mask, mask_words: words, top_stride: stride };
        let start = Instant::now();
        let blocking = stream.sample_rows(&buf, vocab, &batch)?;
        let blocking_ids = stream.argmax_rows(&buf, rows, vocab)?;
        let mut wrong = 0usize;
        // both slots in flight at once, collected in launch order and in reverse
        for order in [[0usize, 1], [1, 0]] {
            if !stream.sample_rows_async(&buf, vocab, &batch, order[0], true, false)? || !stream.argmax_rows_async(&buf, rows, vocab, order[1], true)? {
                return Err(BackendError::DriverError("an asynchronous launch was refused".into()));
            }
            let sampled = stream.async_collect(order[0], rows, stride, &params)?;
            let picked = stream.async_collect(order[1], rows, 0, &[])?;
            wrong += usize::from(sampled.ids != blocking.ids);
            wrong += sampled.logprobs.iter().zip(&blocking.logprobs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            wrong += sampled.top_ids.iter().zip(&blocking.top_ids).filter(|(a, b)| a != b).count();
            wrong += sampled.top_logprobs.iter().zip(&blocking.top_logprobs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            wrong += usize::from(picked.ids != blocking_ids);
        }
        if blocking.ids[rows - 1] != -1 {
            wrong += 1000;
        }
        // the embedding rows of the sampled ids
        let table_values: Vec<f32> = {
            let raw = self.rng.vector(vocab * hidden, 2.0);
            raw.iter()
                .map(|&v| match kind {
                    1 => half::f16::from_f32(v).to_f32(),
                    30 => half::bf16::from_f32(v).to_f32(),
                    _ => v,
                })
                .collect()
        };
        let table_bytes: Vec<u8> = match kind {
            1 => table_values.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect(),
            30 => table_values.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect(),
            _ => table_values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let mut table = self.device.allocate_buffer(table_bytes.len())?;
        stream.upload(&mut table, &table_bytes)?;
        let total_rows = rows + 5;
        for scale in [1.0f32, 0.37] {
            if !stream.sample_rows_async(&buf, vocab, &batch, 0, true, false)? {
                return Err(BackendError::DriverError("an asynchronous launch was refused".into()));
            }
            let mut x = self.device.allocate_buffer(total_rows * hidden * 4)?;
            stream.embed_gather_sampled(&table, kind, &mut x, rows, total_rows, hidden, scale)?;
            let ids = stream.async_collect(0, rows, stride, &params)?.ids;
            let mut wide = self.device.allocate_buffer(total_rows * hidden * 4)?;
            stream.widen_activations(&mut wide, &x)?;
            let got = get(stream.as_mut(), &wide, total_rows * hidden)?;
            for r in 0..total_rows {
                let id = if r < rows && ids[r] >= 0 && (ids[r] as usize) < vocab { ids[r] as usize } else { 0 };
                for c in 0..hidden {
                    let v = table_values[id * hidden + c] * scale;
                    let want = match act {
                        ActDtype::F32 => v,
                        ActDtype::F16 => half::f16::from_f32(v).to_f32(),
                        ActDtype::Bf16 => half::bf16::from_f32(v).to_f32(),
                    };
                    wrong += usize::from(got[r * hidden + c].to_bits() != want.to_bits());
                }
            }
        }
        // the embedding rows of ids given from the host (a prompt chunk), an id outside the table reads row 0
        let prompt_ids: Vec<i32> = (0..total_rows).map(|r| if r == 3 { -1 } else if r == 5 { vocab as i32 + 7 } else { ((r * 37 + 11) % vocab) as i32 }).collect();
        let mut ids_dev = self.device.allocate_buffer(total_rows * 4)?;
        stream.upload(&mut ids_dev, &prompt_ids.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>())?;
        for scale in [1.0f32, 0.37] {
            let mut x = self.device.allocate_buffer(total_rows * hidden * 4)?;
            stream.embed_gather_ids(&table, kind, &ids_dev, &mut x, total_rows, hidden, scale)?;
            let mut wide = self.device.allocate_buffer(total_rows * hidden * 4)?;
            stream.widen_activations(&mut wide, &x)?;
            let got = get(stream.as_mut(), &wide, total_rows * hidden)?;
            for r in 0..total_rows {
                let id = if prompt_ids[r] >= 0 && (prompt_ids[r] as usize) < vocab { prompt_ids[r] as usize } else { 0 };
                for c in 0..hidden {
                    let v = table_values[id * hidden + c] * scale;
                    let want = match act {
                        ActDtype::F32 => v,
                        ActDtype::F16 => half::f16::from_f32(v).to_f32(),
                        ActDtype::Bf16 => half::bf16::from_f32(v).to_f32(),
                    };
                    wrong += usize::from(got[r * hidden + c].to_bits() != want.to_bits());
                }
            }
        }
        let ms = start.elapsed().as_secs_f64() * 1e3;
        Ok(Outcome { device: if wrong == 0 { 0.0 } else { f64::INFINITY }, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms })
    }

    /// The mismatches (rows whose token differs) between the device and the host reference of `sample_rows`.
    #[allow(clippy::too_many_arguments)]
    fn sample_compare(&mut self, logits: &[f32], vocab: usize, rows: &[crate::backend::SampleRowParams], pen: &[(i32, i32)], bias: &[(i32, f32)], mask: &[u32], mask_words: usize, top_stride: usize) -> Result<(usize, crate::backend::SampleOutput, Vec<crate::sampling::DeviceSample>, f64), BackendError> {
        let mut stream = self.device.create_stream()?;
        let buf = put(self.device, stream.as_mut(), logits)?;
        let batch = crate::backend::SampleBatch { rows, pen, bias, mask, mask_words, top_stride };
        let start = Instant::now();
        let got = stream.sample_rows(&buf, vocab, &batch)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if got.ids.len() != rows.len() {
            return Err(BackendError::DriverError(format!("sample_rows returned {} ids for {} rows", got.ids.len(), rows.len())));
        }
        let mut want = Vec::new();
        let mut wrong = 0;
        for (r, p) in rows.iter().enumerate() {
            let pens = &pen[p.pen_off as usize..(p.pen_off + p.pen_len) as usize];
            let biases = &bias[p.bias_off as usize..(p.bias_off + p.bias_len) as usize];
            let m = (p.mask_row >= 0).then(|| &mask[p.mask_row as usize * mask_words..(p.mask_row as usize + 1) * mask_words]);
            let reference = crate::sampling::device_sample_reference(&logits[r * vocab..(r + 1) * vocab], p, pens, biases, m, top_stride);
            if reference.id != got.ids[r] {
                wrong += 1;
            }
            want.push(reference);
        }
        Ok((wrong, got, want, ms))
    }

    /// Greedy rows with a repetition / presence / frequency penalty window, a logit bias and a grammar bitmask: the device and the host must
    /// pick the same token on every row (these steps are exact, there is no random draw).
    fn sample_controls(&mut self, rows: usize, vocab: usize) -> Result<Outcome, BackendError> {
        let logits = self.rng.vector(rows * vocab, 4.0);
        let words = vocab.div_ceil(32);
        let (mut params, mut pen, mut bias, mut mask) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..rows {
            let pen_off = pen.len();
            for k in 0..9 {
                let id = ((self.rng.next() % vocab as u64) as i32).max(0);
                if !pen[pen_off..].iter().any(|e: &(i32, i32)| e.0 == id) {
                    pen.push((id, 1 + (k % 3)));
                }
            }
            let bias_off = bias.len();
            let top = (self.rng.next() % vocab as u64) as i32;
            bias.push((top, 3.0 + r as f32));
            let mut mask_row = -1;
            if r % 2 == 1 {
                mask_row = (mask.len() / words) as i32;
                // allow about 60 % of the tokens
                for _w in 0..words {
                    mask.push((self.rng.next() as u32) | (self.rng.next() as u32));
                }
            }
            params.push(crate::backend::SampleRowParams {
                pen_off: pen_off as i32,
                pen_len: (pen.len() - pen_off) as i32,
                repetition_penalty: 1.0 + 0.3 * (r % 3) as f32,
                presence_penalty: 0.5 * (r % 2) as f32,
                frequency_penalty: 0.25 * (r % 4) as f32,
                bias_off: bias_off as i32,
                bias_len: 1,
                mask_row,
                ..Default::default()
            });
        }
        let (wrong, _, _, ms) = self.sample_compare(&logits, vocab, &params, &pen, &bias, &mask, words, 0)?;
        Ok(Outcome { device: wrong as f64, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms })
    }

    /// Stochastic rows (cycling through the filter combinations) with their own seeds and draw numbers: the same tokens as the host
    /// reference, apart from a few rows at most whose threshold decision sits within rounding of a boundary.
    fn sample_filters(&mut self, rows: usize, vocab: usize) -> Result<Outcome, BackendError> {
        let logits = self.rng.vector(rows * vocab, 3.0);
        let mut params = Vec::new();
        for r in 0..rows {
            let mut p = crate::backend::SampleRowParams { temperature: 0.6 + 0.2 * (r % 5) as f32, seed: 1000 + r as u64, draw: (r * 7) as u64, ..Default::default() };
            match r % 6 {
                0 => {}
                1 => p.top_k = 40,
                2 => p.top_p = 0.85,
                3 => p.min_p = 0.05,
                4 => p.typical_p = 0.8,
                _ => {
                    p.top_k = 200;
                    p.top_p = 0.9;
                    p.min_p = 0.01;
                }
            }
            params.push(p);
        }
        let (wrong, _, _, ms) = self.sample_compare(&logits, vocab, &params, &[], &[], &[], 0, 0)?;
        Ok(Outcome { device: wrong as f64, cpu: 0.0, tol: (rows / 100) as f64, cpu_tol: 1.0, ms })
    }

    /// Log-probabilities of the raw and of the sampled distribution and the best alternatives.
    fn sample_alternatives(&mut self, vocab: usize) -> Result<Outcome, BackendError> {
        let rows = 4;
        let logits = self.rng.vector(rows * vocab, 3.0);
        let stride = 8;
        let mut params = Vec::new();
        for r in 0..rows {
            params.push(crate::backend::SampleRowParams {
                temperature: 0.9,
                top_k: if r >= 2 { 6 } else { 0 },
                seed: 5 + r as u64,
                logprobs_mode: 1 + (r % 2) as i32,
                top_n: stride as i32,
                ..Default::default()
            });
        }
        let (wrong, got, want, ms) = self.sample_compare(&logits, vocab, &params, &[], &[], &[], 0, stride)?;
        // element r * (stride + 1): the chosen token (its id, or its log-probability when the id is right); r * (stride + 1) + 1 + j: the
        // j-th alternative (its id, or its log-probability when the id is right); 1e3 for a wrong id
        let len = rows * (stride + 1);
        let mut worst = wrong as f64 * 1e3;
        let mut at = (if wrong > 0 { worst } else { 0.0 }, 0usize, 0.0f32, 0.0f64);
        let mut see = |err: f64, index: usize, have: f32, want: f64| {
            if err > at.0 || (err.is_nan() && !at.0.is_nan()) {
                at = (err, index, have, want);
            }
        };
        for (r, reference) in want.iter().enumerate() {
            if got.ids[r] != reference.id {
                see(1e3, r * (stride + 1), got.ids[r] as f32, f64::from(reference.id));
            } else {
                let e = f64::from((got.logprobs[r] - reference.logprob).abs());
                worst = worst.max(e);
                see(e, r * (stride + 1), got.logprobs[r], f64::from(reference.logprob));
            }
            for j in 0..stride {
                let (gi, gl) = (got.top_ids[r * stride + j], got.top_logprobs[r * stride + j]);
                let index = r * (stride + 1) + 1 + j;
                match reference.top.get(j) {
                    Some(&(wi, wl)) => {
                        if gi != wi {
                            worst = worst.max(1e3);
                            see(1e3, index, gi as f32, f64::from(wi));
                        } else {
                            let e = f64::from((gl - wl).abs());
                            worst = worst.max(e);
                            see(e, index, gl, f64::from(wl));
                        }
                    }
                    None => {
                        if gi != -1 {
                            worst = worst.max(1e3);
                            see(1e3, index, gi as f32, -1.0);
                        }
                    }
                }
            }
        }
        if worst > 2e-4 {
            // the token ids of a wrong draw and of a wrong alternative are reported as "got" / "expected" ids
            note_worst(worst, at.1, len, at.2, at.3, 1.0);
        }
        Ok(Outcome { device: worst, cpu: 0.0, tol: 2e-4, cpu_tol: 1.0, ms })
    }

    /// The token of a seeded row must not depend on the batch it runs in: the same logits, seed and draw at other positions and in
    /// batches of other sizes give the same token.
    fn sample_independent_of_the_batch(&mut self, vocab: usize) -> Result<Outcome, BackendError> {
        let one = self.rng.vector(vocab, 3.0);
        let other = self.rng.vector(vocab, 3.0);
        let row = crate::backend::SampleRowParams { temperature: 1.0, top_p: 0.9, seed: 42, draw: 17, ..Default::default() };
        let mut ids = Vec::new();
        let mut total_ms = 0.0;
        for (position, size) in [(0usize, 1usize), (0, 3), (2, 3), (5, 9), (8, 9)] {
            let mut logits = Vec::new();
            let mut params = Vec::new();
            for r in 0..size {
                if r == position {
                    logits.extend_from_slice(&one);
                    params.push(row);
                } else {
                    logits.extend_from_slice(&other);
                    params.push(crate::backend::SampleRowParams { seed: 9 + r as u64, ..row });
                }
            }
            let (_, got, _, ms) = self.sample_compare(&logits, vocab, &params, &[], &[], &[], 0, 0)?;
            total_ms += ms;
            ids.push(got.ids[position]);
        }
        let differing = ids.iter().filter(|&&i| i != ids[0]).count();
        Ok(Outcome { device: differing as f64, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms: total_ms })
    }

    /// Statistical check of the draw: 8192 rows hold the same logits and differ only in their draw number. The frequencies must match the
    /// distribution of the host sampler (`processed_distribution`) for a top-k / top-p / min-p combination.
    fn sample_distribution(&mut self, vocab: usize) -> Result<Outcome, BackendError> {
        let trials = 8192usize;
        let one = self.rng.vector(vocab, 2.0);
        let mut logits = Vec::with_capacity(trials * vocab);
        let mut params = Vec::with_capacity(trials);
        let host = crate::sampling::SamplingParams { temperature: 0.9, top_k: 20, top_p: 0.92, min_p: 0.01, ..Default::default() };
        for t in 0..trials {
            logits.extend_from_slice(&one);
            params.push(crate::backend::SampleRowParams { temperature: 0.9, top_k: 20, top_p: 0.92, min_p: 0.01, seed: 2024, draw: t as u64, ..Default::default() });
        }
        let (_, got, _, ms) = self.sample_compare(&logits, vocab, &params, &[], &[], &[], 0, 0)?;
        let expected = crate::sampling::processed_distribution(&one, &[], &host, 0.0);
        let mut counts = vec![0u32; vocab];
        for &id in &got.ids {
            if id < 0 || id as usize >= vocab {
                return Err(BackendError::DriverError(format!("sample_rows returned the invalid token {id}")));
            }
            counts[id as usize] += 1;
        }
        let (mut chi, mut cells, mut outside) = (0.0f64, 0, 0u32);
        for (id, &count) in counts.iter().enumerate() {
            match expected.iter().find(|e| e.0 == id) {
                None => outside += count,
                Some(&(_, p)) => {
                    let e = f64::from(p) * trials as f64;
                    if e > 5.0 {
                        chi += (f64::from(count) - e).powi(2) / e;
                        cells += 1;
                    }
                }
            }
        }
        // tokens outside the support must never be drawn; inside, chi-square far above its mean (cells - 1) is a failure
        let device = if outside > 0 { f64::INFINITY } else { chi };
        Ok(Outcome { device, cpu: 0.0, tol: 12.0 + 3.0 * f64::from(cells), cpu_tol: 1.0, ms })
    }

    /// Weights streamed from host memory: Q4_K / Q5_K / Q6_K / Q8_0 and the 32-value formats at an unaligned width.
    fn host_cases(&mut self) {
        for kind in self.kinds(&[8u32, 12, 13, 14, 39]) {
            for batch in [3usize, 64] {
                let r = self.host_linear(kind, 130, 768, batch);
                self.record(
                    &format!("host linear {}", format_name(kind)),
                    &format!("130x768 batch {batch}"),
                    r,
                );
            }
        }
        for kind in self.kinds(&[8u32, 39]) {
            let r = self.host_linear(kind, 70, 2880, 20);
            self.record(&format!("host linear {}", format_name(kind)), "70x2880 batch 20", r);
        }
    }

    /// Mixture-of-experts: row gather / scatter, routing, expert products, combination.
    fn moe_cases(&mut self) {
        let r = self.gather_scatter();
        self.record("gather/scatter rows", "37x130, 5 rows", r);
        for normalize in [false, true] {
            let r = self.moe_topk(3, 64, 8, normalize);
            self.record("moe top-k", &format!("3 rows 64 experts k8{}", if normalize { " norm" } else { "" }), r);
        }
        for kind in self.kinds(&[12u32, 13, 14, 2, 8, 20, 39, 42, 16, 17, 18, 19, 21, 22, 29]) {
            // the IQ1 / IQ2 / IQ3 expert products run on devices with a decoder for the format (the others re-quantize them at upload)
            if Self::is_iq_family(kind) && !self.device.capabilities().supports_quant(QuantType::from_gguf_type_id(kind)) {
                continue;
            }
            let r = self.moe_linear(kind, 130, 512, 6, 3, kind == 39 || kind == 12 || kind == 21);
            self.record(
                &format!("moe linear {}", format_name(kind)),
                &format!("6 experts 130x512, 6 slots{}", if kind == 39 || kind == 12 || kind == 21 { " +bias" } else { "" }),
                r,
            );
        }
        if self.filter.wants_kind(39) {
            let r = self.moe_linear(39, 70, 2880, 8, 4, true);
            self.record("moe linear mxfp4", "6 experts 70x2880, 8 slots +bias", r);
        }
        let r = self.moe_combine(2, 3, 70);
        self.record("moe combine", "2 tokens k3 x70", r);
        self.moe_device_cases();
        self.run_kv_formats_fast();
    }

    /// Softmax routing on the device against an f64 reference; a wrong expert index counts as a full error.
    fn moe_topk(&mut self, rows: usize, experts: usize, k: usize, normalize: bool) -> Result<Outcome, BackendError> {
        let logits = self.rng.vector(rows * experts, 3.0);
        let scale = 0.5f32;
        let mut stream = self.device.create_stream()?;
        let lb = put(self.device, stream.as_mut(), &logits)?;
        let mut ids = self.device.allocate_buffer(rows * k * 4)?;
        let mut weights = self.device.allocate_buffer(rows * k * 4)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.moe_topk(&lb, &mut ids, &mut weights, rows, experts, k, normalize, scale))?;
        let mut raw = vec![0u8; rows * k * 4];
        stream.download(&mut raw, &ids)?;
        let have_ids: Vec<i32> = raw.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
        let have_w = get(stream.as_mut(), &weights, rows * k)?;
        let mut worst_err = 0.0f64;
        for r in 0..rows {
            let row = &logits[r * experts..(r + 1) * experts];
            let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let chosen = &order[..k];
            let scores: Vec<f64> = chosen.iter().map(|&e| f64::from(row[e] - max).exp() / sum).collect();
            let total: f64 = scores.iter().sum();
            for (j, &e) in chosen.iter().enumerate() {
                let want = if normalize { scores[j] / total } else { scores[j] } * f64::from(scale);
                if have_ids[r * k + j] != e as i32 {
                    worst_err = worst_err.max(1.0);
                } else {
                    worst_err = worst_err.max((f64::from(have_w[r * k + j]) - want).abs() / want.abs().max(1e-9));
                }
            }
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 5e-6, cpu_tol: 1.0, ms })
    }

    /// `moe_linear`: expert-indexed products through a pointer table (int8 activations, so the fast-kernel bound).
    fn moe_linear(&mut self, kind: u32, rows: usize, cols: usize, slots: usize, x_div: usize, with_bias: bool) -> Result<Outcome, BackendError> {
        let experts = 6usize;
        let quant = QuantType::from_gguf_type_id(kind);
        let raw: Vec<Vec<u8>> = (0..experts).map(|_| random_kind(&mut self.rng, kind, rows, cols)).collect();
        let dense: Vec<Vec<f32>> = raw
            .iter()
            .map(|w| crate::compute::dequantize(w, kind, rows * cols).map_err(BackendError::DriverError))
            .collect::<Result<_, _>>()?;
        let inputs = slots.div_ceil(x_div);
        let x = self.rng.vector(inputs * cols, 1.0);
        let ids: Vec<i32> = (0..slots).map(|s| ((s * 5 + 3) % experts) as i32).collect();
        let biases: Vec<Vec<f32>> = (0..experts).map(|_| self.rng.vector(rows, 1.0)).collect();
        let mut want = vec![0.0; slots * rows];
        let mut scale = vec![0.0; slots * rows];
        for s in 0..slots {
            let xv = &x[(s / x_div) * cols..(s / x_div + 1) * cols];
            for r in 0..rows {
                let (mut sum, mut mag) = (0.0f64, 0.0f64);
                for (&a, &b) in xv.iter().zip(&dense[ids[s] as usize][r * cols..(r + 1) * cols]) {
                    let term = f64::from(a) * f64::from(b);
                    sum += term;
                    mag += term.abs();
                }
                if with_bias {
                    let bv = f64::from(biases[ids[s] as usize][r]);
                    sum += bv;
                    mag += bv.abs();
                }
                want[s * rows + r] = sum;
                scale[s * rows + r] = mag;
            }
        }
        let weights: Vec<crate::backend::DeviceWeight> = raw
            .iter()
            .zip(&biases)
            .map(|(w, b)| self.device.upload_weight("selftest", w, quant, rows, cols, with_bias.then_some(b.as_slice())))
            .collect::<Result<_, _>>()?;
        let refs: Vec<&crate::backend::DeviceWeight> = weights.iter().collect();
        let table = self.device.upload_pointer_table(&refs)?;
        let bias_table = if with_bias { Some(self.device.upload_bias_table(&refs)?) } else { None };
        let mut stream = self.device.create_stream()?;
        let xb = put(self.device, stream.as_mut(), &x)?;
        let mut idb = self.device.allocate_buffer(slots * 4)?;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        stream.upload(&mut idb, &id_bytes)?;
        let mut out = self.device.allocate_buffer(slots * rows * 4)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.moe_linear(&mut out, &xb, &table, bias_table.as_ref(), &idb, quant, rows, cols, slots, x_div))?;
        let have = get(stream.as_mut(), &out, slots * rows)?;
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: Self::FAST_TOL, cpu_tol: 1.0, ms })
    }

    /// `moe_combine`: weighted sum of the k expert outputs of every token.
    fn moe_combine(&mut self, tokens: usize, k: usize, hidden: usize) -> Result<Outcome, BackendError> {
        let y = self.rng.vector(tokens * k * hidden, 1.0);
        let w = self.rng.vector(tokens * k, 1.0);
        let mut want = vec![0.0f64; tokens * hidden];
        let mut scale = vec![0.0f64; tokens * hidden];
        for t in 0..tokens {
            for h in 0..hidden {
                for j in 0..k {
                    let term = f64::from(w[t * k + j]) * f64::from(y[(t * k + j) * hidden + h]);
                    want[t * hidden + h] += term;
                    scale[t * hidden + h] += term.abs();
                }
            }
        }
        let mut stream = self.device.create_stream()?;
        let yb = put(self.device, stream.as_mut(), &y)?;
        let wb = put(self.device, stream.as_mut(), &w)?;
        let mut out = self.device.allocate_buffer(tokens * hidden * 4)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.moe_combine(&mut out, &yb, &wb, tokens, k, hidden))?;
        let have = get(stream.as_mut(), &out, tokens * hidden)?;
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: gamma(k + 2), cpu_tol: 1.0, ms })
    }

    /// `host_linear`: the weight is copied from host memory for this one product.
    fn host_linear(&mut self, kind: u32, rows: usize, cols: usize, batch: usize) -> Result<Outcome, BackendError> {
        let weights = random_kind(&mut self.rng, kind, rows, cols);
        let x = self.rng.vector(batch * cols, 1.0);
        let w = crate::compute::dequantize(&weights, kind, rows * cols).map_err(BackendError::DriverError)?;
        let mut want = vec![0.0; batch * rows];
        let mut scale = vec![0.0; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                let (mut sum, mut mag) = (0.0f64, 0.0f64);
                for (&xv, &wv) in x[b * cols..(b + 1) * cols].iter().zip(&w[r * cols..(r + 1) * cols]) {
                    let term = f64::from(xv) * f64::from(wv);
                    sum += term;
                    mag += term.abs();
                }
                want[b * rows + r] = sum;
                scale[b * rows + r] = mag;
            }
        }
        let quant = QuantType::from_gguf_type_id(kind);
        let mut stream = self.device.create_stream()?;
        if !stream.supports_host_linear(quant) {
            return Err(BackendError::UnsupportedQuant(quant));
        }
        let xb = put(self.device, stream.as_mut(), &x)?;
        let mut out = self.device.allocate_buffer(batch * rows * 4)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.host_linear(&mut out, &xb, &weights, quant, rows, cols, None))?;
        let have = get(stream.as_mut(), &out, batch * rows)?;
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: Self::FAST_TOL, cpu_tol: 1.0, ms })
    }

    /// Row gather with weights followed by a weighted scatter-add into a zeroed buffer (mixture-of-experts layers).
    fn gather_scatter(&mut self) -> Result<Outcome, BackendError> {
        let (total, row_len) = (37usize, 130usize);
        let src = self.rng.vector(total * row_len, 1.0);
        let idx = [5i32, 36, 0, 17, 9];
        let weights = [0.5f32, -1.0, 2.0, 0.25, 1.5];
        let mut stream = self.device.create_stream()?;
        let srcb = put(self.device, stream.as_mut(), &src)?;
        let mut gathered = self.device.allocate_buffer(idx.len() * row_len * 4)?;
        let mut acc = self.device.allocate_buffer(total * row_len * 4)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| {
            s.zero_buffer(&mut acc)?;
            s.gather_rows(&mut gathered, &srcb, &idx, Some(&weights), row_len)?;
            s.scatter_add_rows(&mut acc, &gathered, &idx, None, row_len)?;
            s.scatter_add_rows(&mut acc, &gathered, &idx, Some(&weights), row_len)
        })?;
        let have = get(stream.as_mut(), &acc, total * row_len)?;
        let mut want = vec![0.0f64; total * row_len];
        for (i, &r) in idx.iter().enumerate() {
            for c in 0..row_len {
                let g = f64::from(src[r as usize * row_len + c]) * f64::from(weights[i]);
                want[r as usize * row_len + c] += g + g * f64::from(weights[i]);
            }
        }
        let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = vec![peak; want.len()];
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: 4.0 * U, cpu_tol: 1.0, ms })
    }

    /// Gated DeltaNet layer against `cpu_delta` (the host reference): prefill runs of several lengths (shorter than the
    /// convolution history too), decode steps of three sequences in one batch, continued prefill mixed with decode.
    fn delta_cases(&mut self) {
        for (kh, vh, hk, hv, tiled, sigmoid) in [
            (2usize, 2usize, 64usize, 64usize, false, false),
            (2, 4, 64, 32, true, false),
            (4, 8, 128, 128, false, false),
            (4, 8, 128, 128, true, false),
            (16, 32, 128, 128, true, false),
            (2, 4, 128, 96, false, false),
            // sigmoid output gate (Qwen3.8-Flash-Next)
            (2, 4, 64, 32, true, true),
            (4, 8, 128, 128, true, true),
            (2, 4, 128, 96, false, true),
        ] {
            let shape = DeltaShape {
                k_heads: kh,
                v_heads: vh,
                k_dim: hk,
                v_dim: hv,
                conv_kernel: 4,
                tiled_heads: tiled,
                sigmoid_gate: sigmoid,
                beta_scale: 1.0,
                eps: 1e-6,
            };
            let label = format!(
                "{kh}/{vh} heads {hk}x{hv} {}{}",
                if tiled { "tiled" } else { "grouped" },
                if sigmoid { " sigmoid gate" } else { "" }
            );
            match self.device.create_stream() {
                Ok(s) if s.supports_delta(&shape) => {}
                Ok(_) => {
                    self.record_skip("delta_net", &label, "delta_layer for this shape (supports_delta is false)");
                    continue;
                }
                Err(e) => {
                    self.record("delta_net", &label, Err(e));
                    continue;
                }
            }
            let r = self.delta(&shape);
            self.record("delta_net", &label, r);
        }
    }

    fn kda_cases(&mut self) {
        let shapes = [
            KdaShape { heads: 2, head_dim: 16, conv_kernel: 4, eps: 1e-6, lower_bound: None },
            KdaShape { heads: 2, head_dim: 32, conv_kernel: 4, eps: 1e-6, lower_bound: None },
            KdaShape { heads: 2, head_dim: 64, conv_kernel: 4, eps: 1e-6, lower_bound: None },
            KdaShape { heads: 2, head_dim: 128, conv_kernel: 4, eps: 1e-6, lower_bound: None },
            KdaShape { heads: 2, head_dim: 32, conv_kernel: 4, eps: 1e-6, lower_bound: Some(-0.5) },
        ];
        for shape in shapes {
            let label = format!("{} heads {}x{} ksz={}{}", shape.heads, shape.head_dim, shape.head_dim, shape.conv_kernel, if shape.lower_bound.is_some() { " bounded" } else { "" });
            match self.device.create_stream() {
                Ok(s) if s.supports_kda(&shape) => {}
                Ok(_) => {
                    self.record_skip("kda", &label, "kda_layer for this shape (supports_kda is false)");
                    continue;
                }
                Err(e) => {
                    self.record("kda", &label, Err(e));
                    continue;
                }
            }
            let r = self.kda(&shape);
            self.record("kda", &label, r);
        }
    }

    fn kda(&mut self, shape: &KdaShape) -> Result<Outcome, BackendError> {
        let (heads, hd, ksz) = (shape.heads, shape.head_dim, shape.conv_kernel);
        let conv_dim = shape.conv_dim();
        let width = heads * hd;
        let conv = self.rng.vector(conv_dim * ksz, 0.6);
        let dt_bias = self.rng.vector(width, 1.0);
        let rate: Vec<f32> = (0..heads).map(|_| 0.5 + self.rng.unit().abs() * 1.5).collect();
        let norm: Vec<f32> = (0..hd).map(|_| 1.0 + 0.25 * self.rng.unit()).collect();
        let params = crate::cpu_kda::Layer {
            heads,
            k_dim: hd,
            v_dim: hd,
            conv_kernel: ksz,
            eps: shape.eps,
            lower_bound: shape.lower_bound,
            conv: &conv,
            dt_bias: &dt_bias,
            rate: &rate,
            norm: &norm,
        };
        // runs of 64 rows and more take the chunk-parallel scan on the devices that have one (partial and exact chunks, runs that continue a state,
        // a long run next to short ones that take the serial kernel)
        let calls: [&[(usize, usize)]; 10] = [
            &[(0, 37), (1, 5), (2, 2)],
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 20), (1, 1)],
            &[(2, 6), (0, 1), (1, 3)],
            &[(1, 1), (0, 1), (2, 1)],
            &[(0, 150), (1, 64), (2, 3)],
            &[(1, 65), (2, 130)],
            &[(0, 1), (2, 64), (1, 1)],
            &[(0, 70), (1, 2), (2, 1)],
        ];
        let mut stream = self.device.create_stream()?;
        let conv_buf = put(self.device, stream.as_mut(), &conv)?;
        let dt_buf = put(self.device, stream.as_mut(), &dt_bias)?;
        let rate_buf = put(self.device, stream.as_mut(), &rate)?;
        let norm_buf = put(self.device, stream.as_mut(), &norm)?;
        let weights = KdaWeights { conv: &conv_buf, dt_bias: &dt_buf, rate: &rate_buf, norm: &norm_buf };
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3)
            .map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes()))
            .collect::<Result<_, _>>()?;
        let mut cpu_history = vec![vec![0.0f32; conv_dim * (ksz - 1)]; 3];
        let mut cpu_state = vec![vec![0.0f32; heads * hd * hd]; 3];
        let mut seen = [false; 3];
        let mut worst_err = 0.0f64;
        let mut total_ms = 0.0;
        for call in calls {
            let rows: usize = call.iter().map(|&(_, n)| n).sum();
            let qkv = self.rng.vector(rows * conv_dim, 1.0);
            let forget = self.rng.vector(rows * width, 1.0);
            let beta = self.rng.vector(rows * heads, 1.0);
            let gate = self.rng.vector(rows * width, 1.0);
            let mut want = vec![0.0f32; rows * width];
            let mut row = 0;
            let mut runs = Vec::with_capacity(call.len());
            for &(seq, n) in call {
                let reset = !seen[seq];
                seen[seq] = true;
                if reset {
                    cpu_history[seq].fill(0.0);
                    cpu_state[seq].fill(0.0);
                }
                crate::cpu_kda::run(
                    &params,
                    &mut cpu_history[seq],
                    &mut cpu_state[seq],
                    (
                        &qkv[row * conv_dim..(row + n) * conv_dim],
                        &forget[row * width..(row + n) * width],
                        &beta[row * heads..(row + n) * heads],
                        &gate[row * width..(row + n) * width],
                    ),
                    &mut want[row * width..(row + n) * width],
                    n,
                );
                runs.push(DeltaRun {
                    state: &states[seq],
                    first_row: row,
                    rows: n,
                    reset,
                });
                row += n;
            }
            let qkv_buf = put(self.device, stream.as_mut(), &qkv)?;
            let forget_buf = put(self.device, stream.as_mut(), &forget)?;
            let beta_buf = put(self.device, stream.as_mut(), &beta)?;
            let gate_buf = put(self.device, stream.as_mut(), &gate)?;
            let mut mixed = self.device.allocate_buffer(rows * conv_dim * 4)?;
            let mut out = self.device.allocate_buffer(rows * width * 4)?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| {
                s.kda_layer(
                    shape, &weights, &runs, offset, &qkv_buf, &forget_buf, &beta_buf, &gate_buf, &mut mixed, &mut out,
                )
            })?;
            total_ms += ms;
            let have = get(stream.as_mut(), &out, rows * width)?;
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            worst_err = worst_err.max(worst(&have, &want64, &vec![1.0; want.len()]));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }

    fn delta(&mut self, shape: &DeltaShape) -> Result<Outcome, BackendError> {
        let (kh, vh, hk, hv, ksz) = (shape.k_heads, shape.v_heads, shape.k_dim, shape.v_dim, shape.conv_kernel);
        let (conv_dim, value_dim) = (shape.conv_dim(), shape.value_dim());
        let conv = self.rng.vector(conv_dim * ksz, 0.6);
        let dt_bias = self.rng.vector(vh, 1.0);
        let decay: Vec<f32> = (0..vh).map(|_| -(0.3 + self.rng.unit().abs() * 2.0)).collect();
        let norm: Vec<f32> = (0..hv).map(|_| 1.0 + 0.25 * self.rng.unit()).collect();
        let params = crate::cpu_delta::Layer {
            k_heads: kh,
            v_heads: vh,
            k_dim: hk,
            v_dim: hv,
            conv_kernel: ksz,
            beta_scale: shape.beta_scale,
            eps: shape.eps,
            tiled_heads: shape.tiled_heads,
            sigmoid_gate: shape.sigmoid_gate,
            conv: &conv,
            dt_bias: &dt_bias,
            decay: &decay,
            norm: &norm,
        };
        // (sequence, tokens) per call
        let calls: [&[(usize, usize)]; 10] = [
            &[(0, 37), (1, 5), (2, 2)],
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 20), (1, 1)],
            &[(2, 6), (0, 1), (1, 3)],
            &[(1, 1), (0, 1), (2, 1)],
            &[(0, 150), (1, 64), (2, 3)],
            &[(1, 65), (2, 130)],
            &[(0, 1), (2, 64), (1, 1)],
            &[(0, 70), (1, 2), (2, 1)],
        ];
        let mut stream = self.device.create_stream()?;
        let conv_buf = put(self.device, stream.as_mut(), &conv)?;
        let dt_buf = put(self.device, stream.as_mut(), &dt_bias)?;
        let decay_buf = put(self.device, stream.as_mut(), &decay)?;
        let norm_buf = put(self.device, stream.as_mut(), &norm)?;
        let weights = DeltaWeights { conv: &conv_buf, dt_bias: &dt_buf, decay: &decay_buf, norm: &norm_buf };
        // the layer's state sits 256 bytes into the buffer (as a second layer would)
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3)
            .map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes()))
            .collect::<Result<_, _>>()?;
        let mut hist = vec![vec![0.0f32; conv_dim * (ksz - 1)]; 3];
        let mut rec = vec![vec![0.0f32; vh * hk * hv]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let qkv = self.rng.vector(rows * conv_dim, 1.5);
            let z = self.rng.vector(rows * value_dim, 2.0);
            let beta = self.rng.vector(rows * vh, 2.0);
            let alpha = self.rng.vector(rows * vh, 2.0);
            let mut want = vec![0.0f32; rows * value_dim];
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, n) in call {
                crate::cpu_delta::run(
                    &params,
                    &mut hist[seq],
                    &mut rec[seq],
                    (
                        &qkv[first * conv_dim..(first + n) * conv_dim],
                        &z[first * value_dim..(first + n) * value_dim],
                        &beta[first * vh..(first + n) * vh],
                        &alpha[first * vh..(first + n) * vh],
                    ),
                    &mut want[first * value_dim..(first + n) * value_dim],
                    n,
                );
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: n, reset: !started[seq] });
                started[seq] = true;
                first += n;
            }
            let qkv_buf = put(self.device, stream.as_mut(), &qkv)?;
            let z_buf = put(self.device, stream.as_mut(), &z)?;
            let beta_buf = put(self.device, stream.as_mut(), &beta)?;
            let alpha_buf = put(self.device, stream.as_mut(), &alpha)?;
            let mut mixed = self.device.allocate_buffer(rows * conv_dim * 4)?;
            // poisoned output: every element must be written
            let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * value_dim])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| {
                s.delta_layer(
                    shape, &weights, &runs, offset, &qkv_buf, &z_buf, &beta_buf, &alpha_buf, &mut mixed, &mut out,
                )
            })?;
            total_ms += ms;
            let have = get(stream.as_mut(), &out, rows * value_dim)?;
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            worst_err = worst_err.max(worst(&have, &want64, &vec![1.0; want.len()]));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }

    fn run_all(&mut self) {
        // the recurrent layers take the chunk-parallel scan for their long runs in these checks (by default a device times both forms on the first calls and keeps
        // the faster one, which would leave it to the order of the calls which form a check meets)
        #[cfg(feature = "cuda")]
        crate::backend::cuda::set_prefill_switch(crate::backend::cuda::PrefillSwitch::ChunkedScan, 2);
        #[cfg(feature = "vulkan")]
        crate::backend::vulkan::ops::scan::set_policy(crate::backend::vulkan::ops::scan::Policy::Always);
        if self.enter("delta") {
            self.delta_cases();
        }
        if self.enter("kda") {
            self.kda_cases();
        }
        if self.enter("rwkv") {
            self.rwkv_cases();
        }
        if self.enter("arch") {
            self.arch_cases();
            self.dsa_cases();
            self.block_sparse_cases();
            self.inkling_cases();
            self.hc_cases();
            self.v4_cases();
            self.q4_cases();
        }
        if self.enter("linear") {
            self.linear_cases();
        }
        if self.enter("mlx") {
            self.mlx_cases(false);
        }
        // the FP8B decode is exact arithmetic, so the group belongs to this pass as well
        if self.enter("fp8blk") {
            self.fp8blk_cases();
        }
        if self.enter("embedding") {
            self.embedding_cases();
        }
        if self.enter("norm") {
            self.norm_cases();
        }
        if self.enter("rope") {
            self.rope_cases();
        }
        if self.enter("activation") {
            self.activation_cases();
        }
        if self.enter("kv") {
            self.kv_cases();
        }
        if self.enter("kvenc") {
            self.run_kvenc();
        }
        if self.enter("attention") {
            self.attention_run();
        }
        if self.enter("encoder") {
            self.encoder_cases();
        }
        if self.enter("image") {
            self.image_cases();
        }
        if self.enter("video") {
            self.video_cases();
        }
        // These groups use the operations of the fast pass (device sampling, expert products, weights from host memory). A backend without a
        // second pass meets them here and reports SKIPPED where it does not implement them.
        if self.extra_groups {
            if self.enter("sampling") {
                self.sampling_cases();
            }
            if self.enter("host") {
                self.host_cases();
            }
            if self.enter("moe") {
                self.moe_cases();
            }
            if self.filter.asked_for("moebench") && self.enter("moebench") {
                self.moe_bench_cases();
            }
            if self.enter("fuse") {
                self.fuse_cases();
            }
        }
    }

    fn linear_cases(&mut self) {
        // Projections: every native format, two converted at upload (Q2_K, IQ4_NL); 13 rows,
        // batches 1/2/5 (the kernel tiles four batch rows), odd column counts for floats and
        // odd block counts for quants, a bias, and more output rows than one grid dimension.
        for kind in self.kinds(&[0u32, 1, 30, 2, 3, 6, 7, 8, 12, 13, 14, 10, 11, 16, 17, 18, 19, 21, 22, 29, 20, 39, 42, 0x8000_0018, 0x8000_0019, 0x8000_001A, BNB[0], BNB[1], BNB[2], BNB[3], BNB[4]]) {
            let block = match kind {
                0 | 1 | 30 => 1,
                10..=14 | 16..=19 | 21 | 22 | 29 => 256,
                42 | 0x8000_0019 => 64,
                0x8000_001A => 128,
                k if fllm_gguf_probe::bnb::is_bnb(k) => fllm_gguf_probe::bnb::layout(k).map_or(64, |l| l.block),
                _ => 32,
            };
            let cols = if block == 1 { 77 } else { 3 * block };
            for batch in [1, 2, 5] {
                let r = self.linear(kind, 13, cols, batch, batch == 5);
                self.record(
                    &format!("linear {}", format_name(kind)),
                    &format!(
                        "13x{cols} batch {batch}{}",
                        if batch == 5 { " +bias" } else { "" }
                    ),
                    r,
                );
            }
        }
        // Rows whose width is a multiple of 256 use the aligned device layouts of the legacy and Q8_0 formats
        // (and the tensor-core / int8 paths when they are not disabled by the exact-math switch).
        for kind in self.kinds(&[2u32, 3, 6, 7, 8, 12, 13, 14, 20, 39, 42]) {
            for batch in [1, 2, 5] {
                let r = self.linear(kind, 13, 768, batch, batch == 5);
                self.record(
                    &format!("linear {}", format_name(kind)),
                    &format!("13x768 batch {batch}{}", if batch == 5 { " +bias" } else { "" }),
                    r,
                );
            }
        }
        // Dense 16-bit weights with a width that is a multiple of 16: the CUDA backend serves one to eight tokens with its CUDA-core GEMV that keeps four
        // runs of 16 weights in flight (`gemv_dense_kernel`), which the odd width above never reaches (the tensor-core GEMV and cuBLASLt decline in this
        // exact pass, group `hgemm` checks them). 2064 columns are 129 runs, so lane 0 takes a second round of the four-run loop; 13 and 37 rows leave a
        // grid tail; batches 1-8 use one pass, 9 and 15 two (8 + 1, 8 + 7).
        for kind in self.kinds(&[1u32, 30]) {
            for (rows, cols) in [(13usize, 64usize), (37, 2064)] {
                for batch in [1usize, 2, 3, 5, 8, 9, 15] {
                    let with_bias = batch % 2 == 1;
                    let r = self.linear(kind, rows, cols, batch, with_bias);
                    self.record(&format!("linear {}", format_name(kind)), &format!("{rows}x{cols} batch {batch}{}", if with_bias { " +bias" } else { "" }), r);
                }
            }
        }
        if self.filter.wants_kind(8) {
            let r = self.linear(8, 70_001, 32, 2, false);
            self.record("linear q8_0", "70001x32 batch 2", r);
        }
        // Packed ExLlamaV2 matrices through the FP32 kernels: widths that are multiples of 32 with groups of 32 and 64 inputs of mixed code widths (codes that
        // straddle words), rows that fill no tile, batches on both sides of the matrix-vector range
        for kind in self.kinds(&[0x8000_0030u32]) {
            for (rows, cols) in [(13usize, 96usize), (40, 288)] {
                for batch in [1, 2, 5, 9] {
                    let r = self.linear(kind, rows, cols, batch, batch == 5);
                    self.record(&format!("linear {}", format_name(kind)), &format!("{rows}x{cols} batch {batch}{}", if batch == 5 { " +bias" } else { "" }), r);
                }
            }
        }
        // Packed ExLlamaV3 matrices through the FP32 kernels: every width (1 to 8 bits) with a codebook each, tiles in both directions, batches on both sides of
        // the 16-token groups of the trellis kernel
        if self.filter.wants_kind(0x8000_0031) {
            for bits in 1..=8usize {
                let codebook = (bits % 3) as u8;
                let (rows, cols) = (if bits % 2 == 0 { 256usize } else { 128 }, 128 + 128 * (bits % 3));
                for batch in [1usize, 17] {
                    let blob = fllm_gguf_probe::exl::synthetic_exl3(rows, cols, bits, codebook, &mut || self.rng.next());
                    let r = self.linear_with(0x8000_0031, blob, rows, cols, batch, batch == 17);
                    self.record("linear exl3", &format!("{rows}x{cols} {bits} bits codebook {codebook} batch {batch}{}", if batch == 17 { " +bias" } else { "" }), r);
                }
            }
        }
        // Per-row scaled FP8 at shapes the Marlin FP8 kernel cannot take (CUDA repacks them into one-row tiles of the block-wise kernels)
        for kind in self.kinds(&[0x8000_0020u32]) {
            for (rows, cols) in [(12usize, 77usize), (13, 300), (40, 200)] {
                for batch in [1, 2, 5] {
                    let r = self.linear(kind, rows, cols, batch, batch == 5);
                    self.record(&format!("linear {}", format_name(kind)), &format!("{rows}x{cols} batch {batch}{}", if batch == 5 { " +bias" } else { "" }), r);
                }
            }
        }
        // Block-wise FP8: the usual 128 x 128 tiles (odd widths, rows that end inside a tile row, a width of one partial tile) and the other
        // tile shapes the format allows. rows * cols is a multiple of 4 (the device keeps the weight 8-bit then).
        if self.filter.wants_kind(0x8000_0021) {
            let tile = |rows: usize, cols: usize| (128usize, 128usize, rows, cols);
            for (br, bc, rows, cols) in [
                tile(12, 77),
                tile(13, 256),
                tile(13, 300),
                tile(130, 520),
                (32, 32, 70, 200),
                (64, 16, 90, 300),
                (1, 128, 33, 384),
                (128, 32, 130, 256),
                (16, 1, 20, 13 * 4),
                (256, 64, 7 * 4, 200),
            ] {
                let kind = fllm_gguf_probe::fp8b_type_id(br, bc).expect("tile shape with a type id");
                for batch in [1, 2, 5] {
                    let r = self.linear(kind, rows, cols, batch, batch == 5);
                    self.record(
                        "linear fp8b",
                        &format!("{rows}x{cols} tiles {br}x{bc} batch {batch}{}", if batch == 5 { " +bias" } else { "" }),
                        r,
                    );
                }
            }
        }
    }

    fn embedding_cases(&mut self) {
        for (kind, cols) in [
            (0u32, 77),
            (1, 96),
            (30, 64),
            (2, 96),
            (8, 96),
            (12, 256),
            (14, 256),
            (20, 96),
            (42, 128),
            (16, 256),
            (17, 768),
            (18, 256),
            (19, 768),
            (21, 256),
            (22, 768),
            (29, 256),
            (0x8000_0018, 96),
            (0x8000_0019, 128),
        ] {
            if !self.filter.wants_kind(kind) {
                continue;
            }
            if Self::is_iq_family(kind) && !self.device.capabilities().supports_quant(QuantType::from_gguf_type_id(kind)) {
                continue;
            }
            let r = self.embedding(kind, 300, cols);
            self.record(
                &format!("embedding {}", format_name(kind)),
                &format!("300x{cols} 13 ids"),
                r,
            );
        }
    }

    fn norm_cases(&mut self) {
        for (rows, cols) in [(1, 64), (13, 4097), (5, 77)] {
            let r = self.rms_norm(rows, cols);
            self.record("rms_norm", &format!("{rows}x{cols}"), r);
        }
        for rows in [1, 3, 17] {
            for cols in [256, 1024, 3584] {
                for groups in [1, 2, 4, 8] {
                    let r = self.rms_norm_grouped(rows, cols, groups);
                    self.record("rms_norm_grouped", &format!("{rows}x{cols} g={groups}"), r);
                }
            }
        }
    }

    fn rope_cases(&mut self) {
        for (rows, dim, rope_dim, neox) in [
            (1, 64, 64, true),
            (5, 80, 32, false),
            (13, 16, 16, true),
            (2, 128, 64, false),
        ] {
            let r = self.rope(rows, dim, rope_dim, neox);
            self.record(
                "rope",
                &format!(
                    "{rows} rows 4/2 heads d{dim} r{rope_dim} {}",
                    if neox { "neox" } else { "pairs" }
                ),
                r,
            );
        }
    }

    fn activation_cases(&mut self) {
        for count in [1usize, 77, 13 * 4099, 70_000 * 64] {
            for gelu in [false, true] {
                let r = self.glu(count, gelu);
                self.record(
                    if gelu { "geglu" } else { "swiglu" },
                    &format!("{count}"),
                    r,
                );
            }
            let r = self.residual(count);
            self.record("residual_add", &format!("{count} scale 0.5"), r);
        }
    }


    fn encoder_cases(&mut self) {
        // Full bidirectional attention over variable-length sequences
        for (batch_size, seq_len, heads, kv_heads, head_dim) in [
            (1, 16, 4, 4, 32),
            (1, 40, 1, 1, 1024),
            (2, 24, 6, 2, 64),
            (3, 12, 8, 8, 64),
        ] {
            let r = self.encoder_attention(batch_size, seq_len, heads, kv_heads, head_dim, None, None);
            self.record(
                "encoder_attn",
                &format!("b{batch_size} s{seq_len} h{heads}/{kv_heads} d{head_dim} full"),
                r,
            );
        }

        // Local sliding-window bidirectional attention (ModernBERT style)
        for (batch_size, seq_len, heads, kv_heads, head_dim, window) in [
            (1, 32, 4, 4, 64, 8),
            (2, 48, 6, 6, 64, 16),
        ] {
            let r = self.encoder_attention(batch_size, seq_len, heads, kv_heads, head_dim, Some(window), Some(&[0]));
            self.record(
                "encoder_attn",
                &format!("b{batch_size} s{seq_len} h{heads}/{kv_heads} d{head_dim} win{window}"),
                r,
            );
        }

        // Encoder GeGLU feed-forward
        for count in [64, 256, 1024] {
            let r = self.glu(count, true);
            self.record("encoder_geglu", &format!("{count}"), r);
        }
    }


    #[allow(clippy::too_many_arguments)]
    fn encoder_attention(
        &mut self,
        batch_size: usize,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
        global_tokens: Option<&[i32]>,
    ) -> Result<Outcome, BackendError> {
        let total_tokens = batch_size * seq_len;
        let mut cu_seqlens = Vec::with_capacity(batch_size + 1);
        for b in 0..=batch_size {
            cu_seqlens.push((b * seq_len) as i32);
        }
        let q = self.rng.vector(total_tokens * heads * head_dim, 1.0);
        let k = self.rng.vector(total_tokens * kv_heads * head_dim, 1.0);
        let v = self.rng.vector(total_tokens * kv_heads * head_dim, 1.0);
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Reference CPU f64 computation
        let gqa = heads / kv_heads;
        let mut want = vec![0.0f64; total_tokens * heads * head_dim];
        for b in 0..batch_size {
            let start = cu_seqlens[b] as usize;
            let end = cu_seqlens[b + 1] as usize;
            let slen = end - start;
            for i in 0..slen {
                let tok_i = start + i;
                let i_global = global_tokens.is_some_and(|g| g.contains(&(tok_i as i32)));
                for h in 0..heads {
                    let kh = h / gqa;
                    let q_offset = tok_i * heads * head_dim + h * head_dim;
                    let q_slice = &q[q_offset..q_offset + head_dim];
                    let mut scores = Vec::with_capacity(slen);
                    let mut max_s = -1e38f64;
                    for j in 0..slen {
                        let tok_j = start + j;
                        let mut vis = true;
                        if let Some(win) = window {
                            if win > 0 && win < slen {
                                let j_global = global_tokens.is_some_and(|g| g.contains(&(tok_j as i32)));
                                if !i_global && !j_global {
                                    let dist = (i as isize - j as isize).unsigned_abs();
                                    if dist > (win / 2) {
                                        vis = false;
                                    }
                                }
                            }
                        }
                        if vis {
                            let k_offset = tok_j * kv_heads * head_dim + kh * head_dim;
                            let k_slice = &k[k_offset..k_offset + head_dim];
                            let dot: f64 = q_slice.iter().zip(k_slice).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                            let s = dot * f64::from(scale);
                            scores.push((tok_j, s));
                            if s > max_s { max_s = s; }
                        }
                    }
                    let mut sum_e = 0.0f64;
                    let mut exps = Vec::with_capacity(scores.len());
                    for &(tok_j, s) in &scores {
                        let e = (s - max_s).exp();
                        exps.push((tok_j, e));
                        sum_e += e;
                    }
                    let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    let out_offset = tok_i * heads * head_dim + h * head_dim;
                    for &(tok_j, e) in &exps {
                        let w = e * inv_sum;
                        let v_offset = tok_j * kv_heads * head_dim + kh * head_dim;
                        let v_slice = &v[v_offset..v_offset + head_dim];
                        for d in 0..head_dim {
                            want[out_offset + d] += w * f64::from(v_slice[d]);
                        }
                    }
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&x| x.abs().max(1.0)).collect();

        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let q_buf = put(backend, stream, &q)?;
            let k_buf = put(backend, stream, &k)?;
            let v_buf = put(backend, stream, &v)?;
            let mut out_buf = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| {
                s.attn_encoder(
                    &mut out_buf,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    &cu_seqlens,
                    batch_size,
                    total_tokens,
                    heads,
                    kv_heads,
                    head_dim,
                    scale,
                    window,
                    global_tokens,
                )
            })?;
            get(stream, &out_buf, want.len())
        };

        let (device, cpu, ms) = self.both(&op)?;
        let tol = gamma(head_dim + 1) + 1e-4;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn image_cases(&mut self) {
        // 1. attn_encoder_causal: odd seq, MHA, GQA (kv_heads < heads), mask (incl. all-masked row 0), large shape.
        let mask_mixed = vec![0u8, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1];
        let mut mask_large = vec![1u8; 129];
        for v in &mut mask_large[112..] {
            *v = 0;
        }
        for (label, seq, heads, kv_heads, hd, mask) in [
            ("odd MHA", 7, 4, 4, 16, None),
            ("odd GQA", 13, 8, 2, 32, None),
            ("odd GQA masked+row0", 11, 6, 2, 24, Some(mask_mixed.as_slice())),
            ("large GQA masked", 129, 8, 2, 64, Some(mask_large.as_slice())),
        ] {
            let r = self.img_attn_encoder_causal(seq, heads, kv_heads, hd, mask);
            self.record("attn_encoder_causal", &format!("{label} s={seq} h={heads}/{kv_heads} d={hd}"), r);
        }

        // 2. adaln_modulate: single row odd, odd rows x odd dim, large odd shape.
        for (rows, dim) in [(1, 13), (17, 37), (513, 257)] {
            let r = self.img_adaln_modulate(rows, dim);
            self.record("adaln_modulate", &format!("{rows}x{dim}"), r);
        }

        // 3. tanh_gate_residual: single row odd, odd rows x odd dim, large odd shape.
        for (rows, dim) in [(1, 13), (17, 37), (513, 257)] {
            let r = self.img_tanh_gate_residual(rows, dim);
            self.record("tanh_gate_residual", &format!("{rows}x{dim}"), r);
        }

        // 4. conv2d_nchw: 1x1 conv, 3x3 same-pad, 3x3 valid-pad, odd sizes, large shape.
        for (c_in, h, w, c_out, k, pad) in [
            (7, 5, 9, 11, 1, 0),
            (5, 7, 11, 9, 3, 1),
            (3, 9, 7, 5, 3, 0),
            (16, 33, 31, 16, 3, 1),
        ] {
            let r = self.img_conv2d_nchw(c_in, h, w, c_out, k, k, pad, false);
            self.record(
                "conv2d_nchw",
                &format!("{c_in}x{h}x{w}->{c_out} k={k}x{k} p={pad}"),
                r,
            );
        }

        // conv2d_s2_pad1 (UNet downsampler), even and odd sizes.
        for (c_in, c_out, h, w) in [(8, 12, 8, 8), (12, 16, 17, 13), (32, 32, 32, 24), (3, 5, 1, 2)] {
            let r = self.img_conv2d_s2_pad1(c_in, c_out, h, w, false);
            self.record("conv2d_s2_pad1", &format!("{c_in}x{h}x{w}->{c_out}"), r);
        }

        // 5. group_norm_nchw: <=256 elems/group, >256 elems/group (tests reduction barrier), large shape.
        for (c, h, w, groups) in [
            (6, 5, 7, 2),    // 105 elems/group
            (8, 17, 19, 2),  // 1292 elems/group (> 256)
            (32, 33, 31, 8), // 4092 elems/group (> 256, large)
            (64, 72, 64, 2), // several pieces per group, pixels a multiple of 4
        ] {
            let r = self.img_group_norm_nchw(c, h, w, groups, 1e-6);
            self.record("group_norm_nchw", &format!("{c}x{h}x{w} g={groups}"), r);
        }

        // 6. upsample_nearest_2x: odd shapes + large shape.
        for (c, h, w) in [(5, 7, 9), (13, 17, 11), (16, 65, 63), (3, 132, 128)] {
            let r = self.img_upsample_nearest_2x(c, h, w);
            self.record("upsample_nearest_2x", &format!("{c}x{h}x{w}"), r);
        }

        // 7. copy_range: odd f32 slice, unaligned byte offsets/length, large slice.
        for (label, src_bytes, dst_bytes, src_off, dst_off, len) in [
            ("odd f32", 37 * 4, 53 * 4, 5 * 4, 11 * 4, 19 * 4),
            ("unaligned bytes", 19 * 4, 23 * 4, 3, 7, 41),
            ("large f32", 100_003 * 4, 120_007 * 4, 17_777 * 4, 23_333 * 4, 77_777 * 4),
        ] {
            let r = self.img_copy_range(src_bytes, dst_bytes, src_off, dst_off, len);
            self.record("copy_range", &format!("{label} off={src_off}->{dst_off} len={len}"), r);
        }

        // 8. transpose_2d: odd non-square, 1xN, Nx1, large non-square.
        for (rows, cols) in [(13, 29), (37, 19), (1, 31), (31, 1), (257, 513), (4, 4), (36, 100), (324, 1028)] {
            let r = self.img_transpose_2d(rows, cols);
            self.record("transpose_2d", &format!("{rows}x{cols}"), r);
        }

        // 9. row_add_broadcast (FLUX AdaLN shift)
        for (rows, dim) in [(1, 13), (17, 37), (513, 257)] {
            let r = self.img_row_add_broadcast(rows, dim);
            self.record("row_add_broadcast", &format!("{rows}x{dim}"), r);
        }

        // relative_l1 (step cache): one value, below and above one group of 256, more values than 1024 groups hold
        for n in [1, 255, 257, 1_000_003] {
            let r = self.img_relative_l1(n);
            self.record("relative_l1", &format!("n={n}"), r);
        }

        // 10. row_gate_residual (FLUX un-tanh'd gated residual)
        for (rows, dim) in [(1, 13), (17, 37), (513, 257)] {
            let r = self.img_row_gate_residual(rows, dim);
            self.record("row_gate_residual", &format!("{rows}x{dim}"), r);
        }

        // 11. quick_gelu (CLIP-L)
        for n in [1, 17, 65_537] {
            let r = self.img_quick_gelu(n);
            self.record("quick_gelu", &format!("n={n}"), r);
        }

        // 12. attn_bias (T5-XXL relative attention bias, scaling=1.0)
        for (seq, heads, kv_heads, hd, scale) in [
            (7, 4, 4, 16, 1.0),
            (13, 8, 2, 24, 1.0),
            (65, 8, 4, 32, 0.176_776_7),
        ] {
            let r = self.img_attn_bias(seq, heads, kv_heads, hd, scale);
            self.record("attn_bias", &format!("s={seq} h={heads}/{kv_heads} d={hd} scale={scale:.3}"), r);
        }

        // 13. The fused steps of an image block. A backend without them runs the separate operations, one that has them must take every shape here.
        for (rows, dim) in [(1, 64), (9, 1024), (17, 3840), (131, 3072), (4, 4096)] {
            for layer_norm in [false, true] {
                for gate_mode in [0u8, 1, 2] {
                    let r = self.img_norm_then(rows, dim, layer_norm, gate_mode);
                    let kind = match gate_mode {
                        0 => "modulate",
                        1 => "gate",
                        _ => "plain_gate",
                    };
                    let shape = format!("{rows}x{dim} {} {kind}", if layer_norm { "layer" } else { "rms" });
                    self.record("norm_then", &shape, r);
                }
            }
        }
        for (rows, heads, dim) in [(1, 1, 64), (7, 30, 128), (65, 24, 128), (33, 3, 96)] {
            let r = self.img_norm_rope(rows, heads, dim);
            self.record("norm_rope", &format!("{rows}x{heads}x{dim}"), r);
        }
        for (c, h, w, groups) in [(6, 5, 7, 2), (32, 33, 31, 8), (64, 64, 64, 32), (32, 300, 260, 2)] {
            let r = self.img_group_norm_silu(c, h, w, groups);
            self.record("group_norm_silu", &format!("{c}x{h}x{w} g={groups}"), r);
        }
        for (rows, a, b) in [(1, 4, 8), (37, 64, 256), (129, 3072, 12288)] {
            let r = self.img_concat_gelu(rows, a, b);
            self.record("concat_gelu", &format!("{rows}x({a}+{b})"), r);
        }

        // 14. Timing group, here only for a backend without a fast pass: this pass runs the exact FP32 kernels, whose times say nothing about a picture.
        if self.extra_groups {
            self.image_bench_cases();
        }
    }

    /// Times of the operations that decide how long a picture takes (on GPU devices or when FLLM_SELFTEST_BENCH=1).
    fn image_bench_cases(&mut self) {
        if self.device.name().eq_ignore_ascii_case("cpu") && std::env::var_os("FLLM_SELFTEST_BENCH").is_none() {
            return;
        }
        let Ok(mut stream) = self.device.create_stream() else {
            println!("  [image-bench] skipped: create_stream failed");
            return;
        };
        println!("  [image-bench] timing (1 warmup + 3 timed runs, device={}):", self.device.name());

        // Bidirectional attention at 1024, 4096, and 16384 tokens (16 heads x head_dim 128).
        for seq in [1024usize, 4096, 16384] {
            let (heads, kv_heads, hd) = (16usize, 16usize, 128usize);
            let n = seq * heads * hd;
            let scale = 1.0 / (hd as f32).sqrt();
            let cu = [0i32, seq as i32];
            let res = (|| -> Result<f64, BackendError> {
                let q = self.rng.vector(n.min(65536), 0.5);
                let k = self.rng.vector(n.min(65536), 0.5);
                let v = self.rng.vector(n.min(65536), 0.5);
                let q_buf = self.device.allocate_buffer(n * 4)?;
                let k_buf = self.device.allocate_buffer(n * 4)?;
                let v_buf = self.device.allocate_buffer(n * 4)?;
                let mut out_buf = self.device.allocate_buffer(n * 4)?;
                // Fill buffers cleanly (repeating seed chunk avoids huge host RNG cost on 16384).
                let mut qb = q_buf.clone();
                let mut kb = k_buf.clone();
                let mut vb = v_buf.clone();
                stream.upload(&mut qb, &q.iter().cycle().take(n).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                stream.upload(&mut kb, &k.iter().cycle().take(n).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                stream.upload(&mut vb, &v.iter().cycle().take(n).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                // Warmup
                stream.attn_encoder(&mut out_buf, &q_buf, &k_buf, &v_buf, &cu, 1, seq, heads, kv_heads, hd, scale, None, None)?;
                stream.synchronize()?;
                let mut total_ms = 0.0f64;
                let iters = 3usize;
                for _ in 0..iters {
                    let mut ms = 0.0f64;
                    timed(&mut ms, stream.as_mut(), |s| {
                        s.attn_encoder(&mut out_buf, &q_buf, &k_buf, &v_buf, &cu, 1, seq, heads, kv_heads, hd, scale, None, None)
                    })?;
                    total_ms += ms;
                }
                let _ = self.device.free_buffer(q_buf);
                let _ = self.device.free_buffer(k_buf);
                let _ = self.device.free_buffer(v_buf);
                let _ = self.device.free_buffer(out_buf);
                Ok(total_ms / iters as f64)
            })();
            match res {
                Ok(ms) => {
                    let flops = 4.0 * (seq as f64) * (seq as f64) * (heads as f64) * (hd as f64);
                    let tflops = flops / (ms * 1e-3) / 1e12;
                    println!("    attn_encoder  s={seq:<5} h={heads} d={hd}   {ms:8.2} ms   ({tflops:6.2} TFLOP/s)");
                }
                Err(e) => {
                    println!("    attn_encoder  s={seq:<5} h={heads} d={hd}   ERROR: {e}");
                }
            }
        }

        // Conv2d 3x3 (pad=1) at 512x512 with 256 and 128 channels.
        for c in [256usize, 128] {
            let (h, w, k, pad) = (512usize, 512usize, 3usize, 1usize);
            let x_len = c * h * w;
            let w_len = c * c * k * k;
            let res = (|| -> Result<f64, BackendError> {
                let x_seed = self.rng.vector(x_len.min(65536), 0.5);
                let w_seed = self.rng.vector(w_len.min(65536), 0.2);
                let b_vec = self.rng.vector(c, 0.1);
                let mut x_buf = self.device.allocate_buffer(x_len * 4)?;
                let mut w_buf = self.device.allocate_buffer(w_len * 4)?;
                let mut b_buf = self.device.allocate_buffer(c * 4)?;
                let mut out_buf = self.device.allocate_buffer(x_len * 4)?;
                stream.upload(&mut x_buf, &x_seed.iter().cycle().take(x_len).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                stream.upload(&mut w_buf, &w_seed.iter().cycle().take(w_len).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                stream.upload(&mut b_buf, &b_vec.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                // Warmup
                stream.conv2d_nchw(&mut out_buf, &x_buf, &w_buf, &b_buf, c, h, w, c, k, k, pad)?;
                stream.synchronize()?;
                let mut total_ms = 0.0f64;
                let iters = 3usize;
                for _ in 0..iters {
                    let mut ms = 0.0f64;
                    timed(&mut ms, stream.as_mut(), |s| {
                        s.conv2d_nchw(&mut out_buf, &x_buf, &w_buf, &b_buf, c, h, w, c, k, k, pad)
                    })?;
                    total_ms += ms;
                }
                let _ = self.device.free_buffer(x_buf);
                let _ = self.device.free_buffer(w_buf);
                let _ = self.device.free_buffer(b_buf);
                let _ = self.device.free_buffer(out_buf);
                Ok(total_ms / iters as f64)
            })();
            match res {
                Ok(ms) => {
                    let flops = 2.0 * (c as f64) * (c as f64) * (k as f64) * (k as f64) * (h as f64) * (w as f64);
                    let tflops = flops / (ms * 1e-3) / 1e12;
                    println!("    conv2d_nchw   {c}x{h}x{w}->{c} k=3x3 p=1   {ms:8.2} ms   ({tflops:6.2} TFLOP/s)");
                }
                Err(e) => {
                    println!("    conv2d_nchw   {c}x{h}x{w}->{c} k=3x3 p=1   ERROR: {e}");
                }
            }
        }

        // Linear layers at Z-Image-Turbo shapes (512x512 -> 1056 tokens, 1024x1024 -> 4128 tokens)
        // uploaded with upload_linear_weight so CUDA Q4_K uses Q4_K_Marlin alone (no plain blocks).
        let shapes = [(3840usize, 3840usize), (10240, 3840), (3840, 10240)];
        let kinds = [
            (1u32, "F16"),
            (30u32, "BF16"),
            (8u32, "Q8_0"),
            (12u32, "Q4_K"),
        ];
        for (kind, kname) in kinds {
            let quant = QuantType::from_gguf_type_id(kind);
            if !self.device.capabilities().supports_quant(quant) {
                println!("    linear        {kname:<4} skipped (unsupported)");
                continue;
            }
            for (rows, cols) in shapes {
                let row_chunk = 64usize;
                let seed_w = random_kind(&mut self.rng, kind, row_chunk, cols);
                let mut w_bytes = Vec::with_capacity(seed_w.len() * (rows / row_chunk));
                for _ in 0..(rows / row_chunk) {
                    w_bytes.extend_from_slice(&seed_w);
                }
                let weight = match self.device.upload_linear_weight("image_bench", &w_bytes, quant, rows, cols, None) {
                    Ok(w) => w,
                    Err(e) => {
                        println!("    linear        {kname:<4} {rows}x{cols}   UPLOAD ERROR: {e}");
                        continue;
                    }
                };
                for batch in [1056usize, 4128usize] {
                    let x_len = batch * cols;
                    let y_len = batch * rows;
                    let res = (|| -> Result<(f64, Option<f64>), BackendError> {
                        let x_seed = self.rng.vector(x_len.min(65536), 0.5);
                        let mut x_buf = self.device.allocate_buffer(x_len * 4)?;
                        let mut y_buf = self.device.allocate_buffer(y_len * 4)?;
                        let x_raw: Vec<u8> = x_seed.iter().cycle().take(x_len).flat_map(|v| v.to_le_bytes()).collect();
                        stream.upload(&mut x_buf, &x_raw)?;
                        // Warmup + timed quantized_linear
                        stream.quantized_linear(&mut y_buf, &x_buf, &weight, None)?;
                        stream.synchronize()?;
                        let iters = 3usize;
                        let mut total_ms = 0.0f64;
                        for _ in 0..iters {
                            let mut ms = 0.0f64;
                            timed(&mut ms, stream.as_mut(), |s| {
                                s.quantized_linear(&mut y_buf, &x_buf, &weight, None)
                            })?;
                            total_ms += ms;
                        }
                        let mut scaled_ms = None;
                        if matches!(weight.quant_type, QuantType::F16 | QuantType::BF16)
                            && stream.linear_half_scaled(&mut y_buf, &x_buf, &weight, None, 1.0 / 64.0, 64.0)?
                        {
                            stream.synchronize()?;
                            let mut stotal = 0.0f64;
                            for _ in 0..iters {
                                let mut ms = 0.0f64;
                                timed(&mut ms, stream.as_mut(), |s| {
                                    let _ = s.linear_half_scaled(&mut y_buf, &x_buf, &weight, None, 1.0 / 64.0, 64.0)?;
                                    Ok(())
                                })?;
                                stotal += ms;
                            }
                            scaled_ms = Some(stotal / iters as f64);
                        }
                        let _ = self.device.free_buffer(x_buf);
                        let _ = self.device.free_buffer(y_buf);
                        Ok((total_ms / iters as f64, scaled_ms))
                    })();
                    let flops = 2.0 * (rows as f64) * (cols as f64) * (batch as f64);
                    match res {
                        Ok((ms, scaled)) => {
                            let tflops = flops / (ms * 1e-3) / 1e12;
                            println!("    linear        {kname:<4} {rows:>5}x{cols:<5} b={batch:<4}  {ms:8.2} ms   ({tflops:6.2} TFLOP/s)  [{:?}]", weight.quant_type);
                            if let Some(sms) = scaled {
                                let stflops = flops / (sms * 1e-3) / 1e12;
                                println!("    linear-scaled {kname:<4} {rows:>5}x{cols:<5} b={batch:<4}  {sms:8.2} ms   ({stflops:6.2} TFLOP/s)  [{:?}]", weight.quant_type);
                            }
                        }
                        Err(e) => {
                            println!("    linear        {kname:<4} {rows:>5}x{cols:<5} b={batch:<4}  ERROR: {e}");
                        }
                    }
                }
                let _ = self.device.free_buffer(weight.buffer);
                if let Some(b) = weight.bias {
                    let _ = self.device.free_buffer(b);
                }
            }
        }
        self.unet_bench_cases(stream.as_mut());
    }

    /// The products and convolutions of the SDXL UNet at 1024x1024 under steady load, for one picture and for two together (prompt and negative prompt).
    fn unet_bench_cases(&mut self, stream: &mut dyn Stream) {
        let steady = |stream: &mut dyn Stream, f: &mut dyn FnMut(&mut dyn Stream) -> Result<(), BackendError>| -> Result<f64, BackendError> {
            f(stream)?;
            stream.synchronize()?;
            let (start, mut total, mut runs) = (std::time::Instant::now(), 0.0, 0);
            while start.elapsed() < std::time::Duration::from_millis(1500) {
                // (sixteen launches per synchronisation, as in a picture)
                let mut ms = 0.0;
                timed(&mut ms, stream, |s| (0..16).try_for_each(|_| f(s)))?;
                total += ms;
                runs += 16;
            }
            Ok(total / f64::from(runs))
        };
        let bytes = |v: &[f32], n: usize| -> Vec<u8> { v.iter().cycle().take(n).flat_map(|v| v.to_le_bytes()).collect() };
        let seed = self.rng.vector(65536, 0.2);
        let one = |name: String, flops: f64, run: Result<f64, BackendError>| match run {
            Ok(ms) => println!("    {name:<44} {ms:8.3} ms   ({:6.2} TFLOP/s)", flops / (ms * 1e-3) / 1e12),
            Err(e) => println!("    {name:<44} ERROR: {e}"),
        };
        for (rows, cols, tokens) in [(1280usize, 1280usize, 1024usize), (5120, 1280, 1024), (1280, 5120, 1024), (640, 640, 4096), (2560, 640, 4096), (640, 2560, 4096)] {
            for batch in [tokens, 2 * tokens] {
                let run = (|| {
                    let raw = random_kind(&mut self.rng, 1, rows, cols);
                    let weight = self.device.upload_linear_weight("unet_bench", &raw, QuantType::F16, rows, cols, None)?;
                    let (mut x, mut y) = (self.device.allocate_buffer(batch * cols * 4)?, self.device.allocate_buffer(batch * rows * 4)?);
                    stream.upload(&mut x, &bytes(&seed, batch * cols))?;
                    let ms = steady(stream, &mut |s| s.linear_half_scaled(&mut y, &x, &weight, None, 1.0 / 64.0, 64.0).map(|_| ()));
                    [x, y, weight.buffer].into_iter().for_each(|b| {
                        let _ = self.device.free_buffer(b);
                    });
                    ms
                })();
                one(format!("unet linear {rows}x{cols} b={batch}"), 2.0 * (rows * cols * batch) as f64, run);
            }
        }
        for (c_in, c_out, side, k) in [(320usize, 320usize, 128usize, 3usize), (960, 320, 128, 3), (640, 640, 64, 3), (1920, 640, 64, 3), (640, 640, 128, 3), (1280, 1280, 32, 3), (2560, 1280, 32, 3), (2560, 1280, 32, 1)] {
            let run = (|| {
                let mut buf = |n: usize| -> Result<DeviceBuffer, BackendError> {
                    let mut b = self.device.allocate_buffer(n * 4)?;
                    stream.upload(&mut b, &bytes(&seed, n))?;
                    Ok(b)
                };
                let (x, w, bias, mut y) = (buf(c_in * side * side)?, buf(c_out * c_in * k * k)?, buf(c_out)?, buf(c_out * side * side)?);
                let ms = steady(stream, &mut |s| s.conv2d_nchw(&mut y, &x, &w, &bias, c_in, side, side, c_out, k, k, k / 2));
                [x, w, bias, y].into_iter().for_each(|b| {
                    let _ = self.device.free_buffer(b);
                });
                ms
            })();
            one(format!("unet conv {c_in}->{c_out} {side}x{side} k={k}"), 2.0 * (c_in * c_out * k * k * side * side) as f64, run);
        }
        for (c, side) in [(320usize, 128usize), (640, 64)] {
            let run = (|| {
                let mut buf = |n: usize| -> Result<DeviceBuffer, BackendError> {
                    let mut b = self.device.allocate_buffer(n * 4)?;
                    stream.upload(&mut b, &bytes(&seed, n))?;
                    Ok(b)
                };
                let (x, w, bias, mut y) = (buf(c * side * side)?, buf(c * c * 9)?, buf(c)?, buf(c * side * side / 4)?);
                let ms = steady(stream, &mut |s| s.conv2d_s2_pad1(&mut y, &x, &w, &bias, c, side, side, c));
                [x, w, bias, y].into_iter().for_each(|b| {
                    let _ = self.device.free_buffer(b);
                });
                ms
            })();
            one(format!("unet conv stride 2 {c}->{c} {side}x{side}"), 2.0 * (c * c * 9 * side * side / 4) as f64, run);
        }
        for (c, side) in [(320usize, 128usize), (640, 64), (1280, 32)] {
            for name in ["transpose", "upsample", "copy", "residual", "group norm + silu", "layer norm"] {
                let n = c * side * side;
                let run = (|| {
                    let mut buf = |n: usize| -> Result<DeviceBuffer, BackendError> {
                        let mut b = self.device.allocate_buffer(n * 4)?;
                        stream.upload(&mut b, &bytes(&seed, n))?;
                        Ok(b)
                    };
                    let (x, w, bias, mut y) = (buf(n)?, buf(c)?, buf(c)?, buf(if name == "upsample" { 4 * n } else { n })?);
                    let ms = steady(stream, &mut |s| match name {
                        "transpose" => s.transpose_2d(&mut y, &x, c, side * side),
                        "upsample" => s.upsample_nearest_2x(&mut y, &x, c, side, side),
                        "copy" => s.copy_range(&mut y, 0, &x, 0, n * 4),
                        "residual" => s.residual_add(&mut y, &x, 1.0),
                        "layer norm" => s.layer_norm(&mut y, &x, &w, Some(&bias), 1e-5),
                        _ => s.group_norm_silu_nchw(&mut y, &x, &w, &bias, (c, side, side), 32, 1e-5).map(|_| ()),
                    });
                    [x, w, bias, y].into_iter().for_each(|b| {
                        let _ = self.device.free_buffer(b);
                    });
                    ms
                })();
                match run {
                    // (GB/s of the values read and written)
                    Ok(ms) => println!("    unet {name:<18} {c}x{side}x{side:<20} {ms:8.3} ms   ({:6.0} GB/s)", (2 * n * 4) as f64 / (ms * 1e-3) / 1e9),
                    Err(e) => println!("    unet {name:<18} {c}x{side}x{side:<20} ERROR: {e}"),
                }
            }
        }
        for (tokens, heads) in [(1024usize, 20usize), (4096, 10)] {
            let run = (|| {
                let n = tokens * heads * 64;
                let mut buf = || -> Result<DeviceBuffer, BackendError> {
                    let mut b = self.device.allocate_buffer(n * 4)?;
                    stream.upload(&mut b, &bytes(&seed, n))?;
                    Ok(b)
                };
                let (q, k, v, mut y) = (buf()?, buf()?, buf()?, buf()?);
                let ms = steady(stream, &mut |s| s.attn_encoder(&mut y, &q, &k, &v, &[0, tokens as i32], 1, tokens, heads, heads, 64, 0.125, None, None));
                [q, k, v, y].into_iter().for_each(|b| {
                    let _ = self.device.free_buffer(b);
                });
                ms
            })();
            one(format!("unet attention s={tokens} h={heads}"), 4.0 * (tokens * tokens * heads * 64) as f64, run);
        }
    }

    fn img_attn_encoder_causal(
        &mut self,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        mask: Option<&[u8]>,
    ) -> Result<Outcome, BackendError> {
        let q = self.rng.vector(seq_len * heads * head_dim, 1.0);
        let k = self.rng.vector(seq_len * kv_heads * head_dim, 1.0);
        let v = self.rng.vector(seq_len * kv_heads * head_dim, 1.0);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let gqa = heads / kv_heads;
        let mut want = vec![0.0f64; seq_len * heads * head_dim];
        for qi in 0..seq_len {
            for h in 0..heads {
                let kh = h / gqa;
                let q_off = (qi * heads + h) * head_dim;
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    if mask.is_some_and(|m| m[ki] == 0) {
                        continue;
                    }
                    let k_off = (ki * kv_heads + kh) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let s = dot * f64::from(scale);
                    if s > max_s {
                        max_s = s;
                    }
                }
                if !max_s.is_finite() {
                    continue;
                }
                let mut sum_exp = 0.0f64;
                for ki in 0..=qi {
                    if mask.is_some_and(|m| m[ki] == 0) {
                        continue;
                    }
                    let k_off = (ki * kv_heads + kh) * head_dim;
                    let v_off = (ki * kv_heads + kh) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let p = (dot * f64::from(scale) - max_s).exp();
                    sum_exp += p;
                    for d in 0..head_dim {
                        want[q_off + d] += p * f64::from(v[v_off + d]);
                    }
                }
                if sum_exp > 0.0 {
                    for d in 0..head_dim {
                        want[q_off + d] /= sum_exp;
                    }
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&x| x.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let q_buf = put(backend, stream, &q)?;
            let k_buf = put(backend, stream, &k)?;
            let v_buf = put(backend, stream, &v)?;
            let mut out_buf = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| {
                s.attn_encoder_causal(
                    &mut out_buf,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    seq_len,
                    heads,
                    kv_heads,
                    head_dim,
                    scale,
                    mask,
                )
            })?;
            get(stream, &out_buf, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = gamma(head_dim + 1) + 1e-4;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_adaln_modulate(&mut self, rows: usize, dim: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * dim, 2.0);
        let scale = self.rng.vector(dim, 1.5);
        let mut want = vec![0.0f64; rows * dim];
        for r in 0..rows {
            for c in 0..dim {
                want[r * dim + c] = f64::from(x[r * dim + c]) * (1.0 + f64::from(scale[c]));
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let sb = put(backend, stream, &scale)?;
            let mut out = backend.allocate_buffer(rows * dim * 4)?;
            timed(ms, stream, |s| s.adaln_modulate(&mut out, &xb, &sb, rows, dim))?;
            get(stream, &out, rows * dim)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    /// A stream that has the fused kernels must not decline: a silent fallback would leave them untested.
    fn fused_or_separate(stream: &dyn Stream, fused: bool, op: &str) -> Result<(), BackendError> {
        if fused || !stream.supports_block_fusions() {
            return Ok(());
        }
        Err(BackendError::DriverError(format!("the backend declined {op}")))
    }

    fn img_norm_then(&mut self, rows: usize, dim: usize, layer_norm: bool, gate_mode: u8) -> Result<Outcome, BackendError> {
        // (an offset: the mean of the LayerNorm has something to remove)
        let x: Vec<f32> = self.rng.vector(rows * dim, 2.0).iter().map(|v| v + 0.75).collect();
        let base = self.rng.vector(rows * dim, 1.0);
        let (w, a, b) = (self.rng.vector(dim, 1.0), self.rng.vector(dim, 1.5), self.rng.vector(dim, 1.0));
        let eps = 1e-6f32;
        let mut want = vec![0.0f64; rows * dim];
        for r in 0..rows {
            let row: Vec<f64> = x[r * dim..(r + 1) * dim].iter().map(|&v| f64::from(v)).collect();
            let mean = if layer_norm { row.iter().sum::<f64>() / dim as f64 } else { 0.0 };
            let inv = 1.0 / (row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / dim as f64 + f64::from(eps)).sqrt();
            for c in 0..dim {
                let n = (row[c] - mean) * inv * if layer_norm { 1.0 } else { f64::from(w[c]) };
                want[r * dim + c] = match gate_mode {
                    1 => f64::from(base[r * dim + c]) + f64::from(a[c]).tanh() * n,
                    2 => f64::from(base[r * dim + c]) + f64::from(a[c]) * n,
                    _ => n * (1.0 + f64::from(a[c])) + f64::from(b[c]),
                };
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let (xb, wb, ab, bb) = (put(backend, stream, &x)?, put(backend, stream, &w)?, put(backend, stream, &a)?, put(backend, stream, &b)?);
            let ones = put(backend, stream, &vec![1.0f32; dim])?;
            let mut out = put(backend, stream, &base)?;
            let mut tmp = backend.allocate_buffer(rows * dim * 4)?;
            let mut fused = false;
            timed(ms, stream, |s| {
                let then = match gate_mode {
                    1 => NormThen::TanhGate(&ab),
                    2 => NormThen::PlainGate(&ab),
                    _ => NormThen::Modulate { scale: &ab, shift: Some(&bb) },
                };
                fused = s.norm_then(&mut out, &xb, (!layer_norm).then_some(&wb), then, rows, dim, eps)?;
                if fused {
                    return Ok(());
                }
                if layer_norm {
                    s.layer_norm(&mut tmp, &xb, &ones, None, eps)?;
                } else {
                    s.rms_norm(&mut tmp, &xb, &wb, eps)?;
                }
                if gate_mode == 1 {
                    return s.tanh_gate_residual(&mut out, &tmp, &ab, rows, dim);
                }
                if gate_mode == 2 {
                    return s.row_gate_residual(&mut out, &tmp, &ab, rows, dim);
                }
                s.adaln_modulate(&mut out, &tmp, &ab, rows, dim)?;
                s.row_add_broadcast(&mut out, &bb, rows, dim)
            })?;
            Self::fused_or_separate(stream, fused, "norm_then")?;
            get(stream, &out, rows * dim)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome { device: worst(&device, &want, &err_scale), cpu: worst(&cpu, &want, &err_scale), tol, cpu_tol: tol, ms })
    }

    fn img_norm_rope(&mut self, rows: usize, heads: usize, dim: usize) -> Result<Outcome, BackendError> {
        let (half, first, eps) = (dim / 2, 5usize, 1e-5f32);
        let angle = |p: usize, d: usize| p as f64 / 10_000f64.powf(2.0 * d as f64 / dim as f64);
        let table = |f: fn(f64) -> f64| -> Vec<f32> { (0..(rows + first) * half).map(|i| f(angle(i / half, i % half)) as f32).collect() };
        let (cos, sin) = (table(f64::cos), table(f64::sin));
        let positions: Vec<usize> = (first..first + rows).collect();
        let n = rows * heads * dim;
        let (q, k) = (self.rng.vector(n, 2.0), self.rng.vector(n, 2.0));
        let (qw, kw) = (self.rng.vector(dim, 1.0), self.rng.vector(dim, 1.0));
        let mut want = Vec::with_capacity(2 * n);
        for (x, w) in [(&q, &qw), (&k, &kw)] {
            for (i, v) in x.chunks(dim).enumerate() {
                let inv = 1.0 / (v.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64 + f64::from(eps)).sqrt();
                let p = positions[i / heads];
                for d in 0..half {
                    let (a, b) = (f64::from(v[2 * d]) * inv * f64::from(w[2 * d]), f64::from(v[2 * d + 1]) * inv * f64::from(w[2 * d + 1]));
                    let (c, s) = (f64::from(cos[p * half + d]), f64::from(sin[p * half + d]));
                    want.extend([a * c - b * s, b * c + a * s]);
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        let params = RopeParams { heads, kv_heads: heads, dim, rope_dim: dim, neox: false, cos: Arc::new(cos), sin: Arc::new(sin) };
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let (qb, kb) = (put(backend, stream, &q)?, put(backend, stream, &k)?);
            let (qwb, kwb) = (put(backend, stream, &qw)?, put(backend, stream, &kw)?);
            let (mut qo, mut ko) = (backend.allocate_buffer(n * 4)?, backend.allocate_buffer(n * 4)?);
            let mut fused = false;
            timed(ms, stream, |s| {
                fused = s.norm_rope((&mut qo, &mut ko), &qb, &kb, (&qwb, &kwb), &positions, &params, eps)?;
                if fused {
                    return Ok(());
                }
                s.rms_norm(&mut qo, &qb, &qwb, eps)?;
                s.rms_norm(&mut ko, &kb, &kwb, eps)?;
                s.rope(&mut qo, &mut ko, &positions, &params)
            })?;
            Self::fused_or_separate(stream, fused, "norm_rope")?;
            let mut all = get(stream, &qo, n)?;
            all.extend(get(stream, &ko, n)?);
            Ok(all)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome { device: worst(&device, &want, &err_scale), cpu: worst(&cpu, &want, &err_scale), tol, cpu_tol: tol, ms })
    }

    fn img_group_norm_silu(&mut self, c: usize, h: usize, w: usize, groups: usize) -> Result<Outcome, BackendError> {
        let (hw, eps) = (h * w, 1e-6f32);
        let x: Vec<f32> = self.rng.vector(c * hw, 2.0).iter().map(|v| v - 0.5).collect();
        let (weight, bias) = (self.rng.vector(c, 1.0), self.rng.vector(c, 0.5));
        let n = c / groups * hw;
        let mut want = Vec::with_capacity(c * hw);
        for (g, v) in x.chunks(n).enumerate() {
            let mean = v.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
            let var = v.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for (i, &v) in v.iter().enumerate() {
                let ch = g * (c / groups) + i / hw;
                let y = (f64::from(v) - mean) * inv * f64::from(weight[ch]) + f64::from(bias[ch]);
                want.push(y / (1.0 + (-y).exp()));
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let (xb, wb, bb) = (put(backend, stream, &x)?, put(backend, stream, &weight)?, put(backend, stream, &bias)?);
            let (mut tmp, mut out) = (backend.allocate_buffer(c * hw * 4)?, backend.allocate_buffer(c * hw * 4)?);
            let mut fused = false;
            timed(ms, stream, |s| {
                fused = s.group_norm_silu_nchw(&mut out, &xb, &wb, &bb, (c, h, w), groups, eps)?;
                if fused {
                    return Ok(());
                }
                s.group_norm_nchw(&mut tmp, &xb, &wb, &bb, c, h, w, groups, eps)?;
                s.activation(&mut out, &tmp, 0)
            })?;
            Self::fused_or_separate(stream, fused, "group_norm_silu_nchw")?;
            get(stream, &out, c * hw)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-4;
        Ok(Outcome { device: worst(&device, &want, &err_scale), cpu: worst(&cpu, &want, &err_scale), tol, cpu_tol: tol, ms })
    }

    fn img_concat_gelu(&mut self, rows: usize, a_dim: usize, b_dim: usize) -> Result<Outcome, BackendError> {
        let (a, b) = (self.rng.vector(rows * a_dim, 2.0), self.rng.vector(rows * b_dim, 4.0));
        let width = a_dim + b_dim;
        let mut want = Vec::with_capacity(rows * width);
        for r in 0..rows {
            want.extend(a[r * a_dim..(r + 1) * a_dim].iter().map(|&v| f64::from(v)));
            want.extend(b[r * b_dim..(r + 1) * b_dim].iter().map(|&v| {
                let v = f64::from(v);
                0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())
            }));
        }
        let err_scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let (ab, bb) = (put(backend, stream, &a)?, put(backend, stream, &b)?);
            let mut tmp = backend.allocate_buffer(rows * b_dim * 4)?;
            let mut out = backend.allocate_buffer(rows * width * 4)?;
            let mut fused = false;
            timed(ms, stream, |s| {
                fused = s.concat_gelu(&mut out, &ab, &bb, rows, a_dim, b_dim)?;
                if fused {
                    return Ok(());
                }
                s.activation(&mut tmp, &bb, 1)?;
                for r in 0..rows {
                    s.copy_range(&mut out, r * width * 4, &ab, r * a_dim * 4, a_dim * 4)?;
                    s.copy_range(&mut out, (r * width + a_dim) * 4, &tmp, r * b_dim * 4, b_dim * 4)?;
                }
                Ok(())
            })?;
            Self::fused_or_separate(stream, fused, "concat_gelu")?;
            get(stream, &out, rows * width)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // (the hardware tanh of a fast-math build has about 11 bits, as in the separate activation)
        let tol = 2e-3;
        Ok(Outcome { device: worst(&device, &want, &err_scale), cpu: worst(&cpu, &want, &err_scale), tol, cpu_tol: tol, ms })
    }

    fn img_tanh_gate_residual(&mut self, rows: usize, dim: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * dim, 2.0);
        let branch = self.rng.vector(rows * dim, 2.0);
        let gate = self.rng.vector(dim, 3.0);
        let mut want = vec![0.0f64; rows * dim];
        for r in 0..rows {
            for (c, &g) in gate.iter().enumerate().take(dim) {
                let idx = r * dim + c;
                want[idx] = f64::from(x[idx]) + f64::from(g).tanh() * f64::from(branch[idx]);
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let mut xb = put(backend, stream, &x)?;
            let bb = put(backend, stream, &branch)?;
            let gb = put(backend, stream, &gate)?;
            timed(ms, stream, |s| s.tanh_gate_residual(&mut xb, &bb, &gb, rows, dim))?;
            get(stream, &xb, rows * dim)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn img_conv2d_nchw(
        &mut self,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        pad: usize,
        fast: bool,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(c_in * h * w, 1.0);
        let weight = self.rng.vector(c_out * c_in * kh * kw, 0.5);
        let bias = self.rng.vector(c_out, 0.5);
        let h_out = h + 2 * pad - kh + 1;
        let w_out = w + 2 * pad - kw + 1;
        let mut want = vec![0.0f64; c_out * h_out * w_out];
        let mut magnitude = want.clone();
        for oc in 0..c_out {
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let mut acc = f64::from(bias[oc]);
                    let mut mag = acc.abs();
                    for ic in 0..c_in {
                        for ky in 0..kh {
                            let iy = oy as isize + ky as isize - pad as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = ox as isize + kx as isize - pad as isize;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                let xv = x[ic * h * w + iy as usize * w + ix as usize];
                                let wv = weight[((oc * c_in + ic) * kh + ky) * kw + kx];
                                acc += f64::from(xv) * f64::from(wv);
                                mag += (f64::from(xv) * f64::from(wv)).abs();
                            }
                        }
                    }
                    want[(oc * h_out + oy) * w_out + ox] = acc;
                    magnitude[(oc * h_out + oy) * w_out + ox] = mag;
                }
            }
        }
        // (FP16 operands: every term has its own rounding)
        let err_scale: Vec<f64> = if fast { magnitude } else { want.iter().map(|&v| v.abs().max(1.0)).collect() };
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let wb = put(backend, stream, &weight)?;
            let bb = put(backend, stream, &bias)?;
            let mut out = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| {
                s.conv2d_nchw(&mut out, &xb, &wb, &bb, c_in, h, w, c_out, kh, kw, pad)
            })?;
            get(stream, &out, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = gamma(c_in * kh * kw + 1) + 1e-4;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol: if fast { tol.max(Self::FAST_TOL) } else { tol },
            cpu_tol: tol,
            ms,
        })
    }

    fn img_group_norm_nchw(
        &mut self,
        c: usize,
        h: usize,
        w: usize,
        num_groups: usize,
        eps: f32,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(c * h * w, 2.0);
        let weight = self.rng.vector(c, 1.0);
        let bias = self.rng.vector(c, 0.5);
        let cpg = c / num_groups;
        let hw = h * w;
        let group_elems = (cpg * hw) as f64;
        let mut want = vec![0.0f64; c * hw];
        for g in 0..num_groups {
            let c0 = g * cpg;
            let c1 = c0 + cpg;
            let mut sum = 0.0f64;
            for ch in c0..c1 {
                for sp in 0..hw {
                    sum += f64::from(x[ch * hw + sp]);
                }
            }
            let mean = sum / group_elems;
            let mut var_sum = 0.0f64;
            for ch in c0..c1 {
                for sp in 0..hw {
                    let d = f64::from(x[ch * hw + sp]) - mean;
                    var_sum += d * d;
                }
            }
            let inv = 1.0 / (var_sum / group_elems + f64::from(eps)).sqrt();
            for ch in c0..c1 {
                for sp in 0..hw {
                    want[ch * hw + sp] = (f64::from(x[ch * hw + sp]) - mean) * inv * f64::from(weight[ch])
                        + f64::from(bias[ch]);
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let wb = put(backend, stream, &weight)?;
            let bb = put(backend, stream, &bias)?;
            let mut out = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| {
                s.group_norm_nchw(&mut out, &xb, &wb, &bb, c, h, w, num_groups, eps)
            })?;
            get(stream, &out, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-4;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_upsample_nearest_2x(
        &mut self,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(c * h * w, 2.0);
        let h2 = h * 2;
        let w2 = w * 2;
        let mut want = vec![0.0f64; c * h2 * w2];
        for ch in 0..c {
            for y in 0..h2 {
                for px in 0..w2 {
                    want[ch * h2 * w2 + y * w2 + px] =
                        f64::from(x[ch * h * w + (y / 2) * w + (px / 2)]);
                }
            }
        }
        let err_scale = vec![1.0f64; want.len()];
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let mut out = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| s.upsample_nearest_2x(&mut out, &xb, c, h, w))?;
            get(stream, &out, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol: 0.0,
            cpu_tol: 0.0,
            ms,
        })
    }

    fn img_copy_range(
        &mut self,
        src_bytes: usize,
        dst_bytes: usize,
        src_off: usize,
        dst_off: usize,
        len: usize,
    ) -> Result<Outcome, BackendError> {
        let src: Vec<u8> = (0..src_bytes).map(|i| ((i * 73 + 17) % 251) as u8).collect();
        let mut dst_init = vec![0xA5u8; dst_bytes];
        for (i, b) in dst_init.iter_mut().enumerate() {
            *b = ((i * 31 + 5) % 241) as u8;
        }
        let mut want_bytes = dst_init.clone();
        want_bytes[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
        let want: Vec<f64> = want_bytes.iter().map(|&b| f64::from(b)).collect();
        let err_scale = vec![1.0f64; want.len()];
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let mut sb = backend.allocate_buffer(src_bytes)?;
            let mut db = backend.allocate_buffer(dst_bytes)?;
            stream.upload(&mut sb, &src)?;
            stream.upload(&mut db, &dst_init)?;
            timed(ms, stream, |s| s.copy_range(&mut db, dst_off, &sb, src_off, len))?;
            let mut out = vec![0u8; dst_bytes];
            stream.download(&mut out, &db)?;
            Ok(out.into_iter().map(f32::from).collect())
        };
        let (device, cpu, ms) = self.both(&op)?;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol: 0.0,
            cpu_tol: 0.0,
            ms,
        })
    }

    fn img_transpose_2d(&mut self, rows: usize, cols: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * cols, 2.0);
        let mut want = vec![0.0f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                want[c * rows + r] = f64::from(x[r * cols + c]);
            }
        }
        let err_scale = vec![1.0f64; want.len()];
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let mut out = backend.allocate_buffer(rows * cols * 4)?;
            timed(ms, stream, |s| s.transpose_2d(&mut out, &xb, rows, cols))?;
            get(stream, &out, rows * cols)
        };
        let (device, cpu, ms) = self.both(&op)?;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol: 0.0,
            cpu_tol: 0.0,
            ms,
        })
    }

    fn img_row_add_broadcast(&mut self, rows: usize, dim: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * dim, 2.0);
        let bias = self.rng.vector(dim, 1.5);
        let mut want = vec![0.0f64; rows * dim];
        for r in 0..rows {
            for (c, &b) in bias.iter().enumerate().take(dim) {
                want[r * dim + c] = f64::from(x[r * dim + c]) + f64::from(b);
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let mut xb = put(backend, stream, &x)?;
            let bb = put(backend, stream, &bias)?;
            timed(ms, stream, |s| s.row_add_broadcast(&mut xb, &bb, rows, dim))?;
            get(stream, &xb, rows * dim)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_relative_l1(&mut self, n: usize) -> Result<Outcome, BackendError> {
        let a = self.rng.vector(n, 2.0);
        let b = self.rng.vector(n, 1.5);
        let (diff, base) = a.iter().zip(&b).fold((0.0f64, 0.0f64), |(d, m), (&x, &y)| {
            (d + (f64::from(x) - f64::from(y)).abs(), m + f64::from(y).abs())
        });
        let want = [diff / base];
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            // one value more than compared: a kernel that reads past `n` is seen
            let (mut ax, mut bx) = (a.clone(), b.clone());
            ax.push(1e6);
            bx.push(-1e6);
            let ab = put(backend, stream, &ax)?;
            let bb = put(backend, stream, &bx)?;
            let mut out = 0.0;
            timed(ms, stream, |s| {
                out = s.relative_l1(&ab, &bb, n)?;
                Ok(())
            })?;
            Ok(vec![out])
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &want),
            cpu: worst(&cpu, &want, &want),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_row_gate_residual(&mut self, rows: usize, dim: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * dim, 2.0);
        let branch = self.rng.vector(rows * dim, 2.0);
        let gate = self.rng.vector(dim, 2.0);
        let mut want = vec![0.0f64; rows * dim];
        for r in 0..rows {
            for (c, &g) in gate.iter().enumerate().take(dim) {
                let idx = r * dim + c;
                want[idx] = f64::from(x[idx]) + f64::from(g) * f64::from(branch[idx]);
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let mut xb = put(backend, stream, &x)?;
            let bb = put(backend, stream, &branch)?;
            let gb = put(backend, stream, &gate)?;
            timed(ms, stream, |s| s.row_gate_residual(&mut xb, &bb, &gb, rows, dim))?;
            get(stream, &xb, rows * dim)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_quick_gelu(&mut self, n: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(n, 4.0);
        let want: Vec<f64> = x
            .iter()
            .map(|&v| {
                let vd = f64::from(v);
                vd / (1.0 + (-1.702 * vd).exp())
            })
            .collect();
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let mut out = backend.allocate_buffer(n * 4)?;
            timed(ms, stream, |s| s.quick_gelu(&mut out, &xb))?;
            get(stream, &out, n)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_attn_bias(
        &mut self,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<Outcome, BackendError> {
        let q = self.rng.vector(seq_len * heads * head_dim, 1.0);
        let k = self.rng.vector(seq_len * kv_heads * head_dim, 1.0);
        let v = self.rng.vector(seq_len * kv_heads * head_dim, 1.0);
        let bias = self.rng.vector(heads * seq_len * seq_len, 1.5);
        let gqa = heads / kv_heads;
        let mut want = vec![0.0f64; seq_len * heads * head_dim];
        for qi in 0..seq_len {
            for h in 0..heads {
                let kh = h / gqa;
                let q_off = (qi * heads + h) * head_dim;
                let b_off = (h * seq_len + qi) * seq_len;
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..seq_len {
                    let k_off = (ki * kv_heads + kh) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let s = dot * f64::from(scale) + f64::from(bias[b_off + ki]);
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for ki in 0..seq_len {
                    let k_off = (ki * kv_heads + kh) * head_dim;
                    let v_off = (ki * kv_heads + kh) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let p = (dot * f64::from(scale) + f64::from(bias[b_off + ki]) - max_s).exp();
                    sum_exp += p;
                    for d in 0..head_dim {
                        want[q_off + d] += p * f64::from(v[v_off + d]);
                    }
                }
                for d in 0..head_dim {
                    want[q_off + d] /= sum_exp;
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&x| x.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let q_buf = put(backend, stream, &q)?;
            let k_buf = put(backend, stream, &k)?;
            let v_buf = put(backend, stream, &v)?;
            let b_buf = put(backend, stream, &bias)?;
            let mut out = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| {
                s.attn_bias(&mut out, &q_buf, &k_buf, &v_buf, &b_buf, seq_len, heads, kv_heads, head_dim, scale)
            })?;
            get(stream, &out, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = gamma(head_dim + 1) + 1e-4;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn video_cases(&mut self) {
        // 1. wan_rope_3d (3D pair/complex RoPE)
        for (tokens, heads, hd) in [(1, 2, 24), (17, 4, 32), (64, 12, 128)] {
            let r = self.vid_rope_3d(tokens, heads, hd);
            self.record("wan_rope_3d", &format!("t={tokens} h={heads} d={hd}"), r);
        }

        // 2. wan_attn_cross (bidirectional cross-attention, q_len != kv_len)
        for (q_len, kv_len, heads, kv_heads, hd) in [
            (5, 7, 4, 4, 24),
            (19, 13, 8, 2, 64),
            (37, 29, 6, 6, 128),
            (9, 11, 2, 2, 192),
            (70, 100, 4, 4, 64),
            (300, 512, 12, 12, 128),
            (1000, 33, 4, 2, 96),
        ] {
            // (the fast pass runs it on tensor cores in FP16, as the self-attention of the image models)
            let fast = self.pass == "fast";
            let r = self.vid_attn_cross(q_len, kv_len, heads, kv_heads, hd).map(|mut o| {
                if fast {
                    o.tol = o.tol.max(Self::FAST_TOL);
                }
                o
            });
            self.record(
                "wan_attn_cross",
                &format!("q={q_len} kv={kv_len} h={heads}/{kv_heads} d={hd}"),
                r,
            );
        }

        // 3. wan_rms_norm_channel (WanRMS_norm eps=1e-12)
        for (channels, spatial) in [(8, 17), (32, 64), (96, 131)] {
            let r = self.vid_rms_norm_channel(channels, spatial, 1e-12);
            self.record("wan_rms_norm_channel", &format!("c={channels} s={spatial}"), r);
        }

        // 5. wan_modulate_token (Wan2.2 TI2V per-token AdaLN)
        for count in [1, 37, 8193] {
            let r = self.vid_modulate_token(count);
            self.record("wan_modulate_token", &format!("n={count}"), r);
        }

        // 6. wan_gate_residual_token (Wan2.2 TI2V per-token gated residual)
        for count in [1, 37, 8193] {
            let r = self.vid_gate_residual_token(count);
            self.record("wan_gate_residual_token", &format!("n={count}"), r);
        }

        // 7. wan_conv2d_s2_pad0101 (Wan VAE downsampler ZeroPad2d((0,1,0,1)) + Conv2d stride=2)
        for (c_in, c_out, h, w) in [(8, 12, 8, 8), (12, 16, 17, 13), (16, 24, 32, 24)] {
            let r = self.vid_conv2d_s2_pad0101(c_in, c_out, h, w, false);
            self.record("wan_conv2d_s2_pad0101", &format!("ci={c_in} co={c_out} {h}x{w}"), r);
        }

        // 8. wan_dup_up_3d (Wan2.2 residual upsampler shortcut gather)
        for (in_c, out_c, h, w, ft, fs, df) in [(8, 4, 4, 5, 2, 2, 0), (16, 4, 4, 4, 2, 2, 1), (8, 4, 3, 4, 1, 2, 0)] {
            let r = self.vid_dup_up_3d(in_c, out_c, h, w, ft, fs, df);
            self.record("wan_dup_up_3d", &format!("ci={in_c} co={out_c} {h}x{w} ft={ft} fs={fs} df={df}"), r);
        }

        // 9. wan_avg_down_3d (Wan2.2 residual downsampler shortcut gather-average)
        for (in_c, out_c, t, h, w, ft, fs) in [(4, 8, 1, 8, 8, 2, 2), (4, 8, 4, 8, 8, 2, 2), (4, 8, 1, 6, 8, 1, 2)] {
            let r = self.vid_avg_down_3d(in_c, out_c, t, h, w, ft, fs);
            self.record("wan_avg_down_3d", &format!("ci={in_c} co={out_c} t={t} {h}x{w} ft={ft} fs={fs}"), r);
        }
    }

    /// Times of the real Wan2.1 832x480x81 video kernels in the fast pass (on GPU devices or when FLLM_SELFTEST_BENCH=1).
    /// Performs a 1-second GPU warmup before the first timing so a cold card does not report half the rate.
    fn video_bench_cases(&mut self) {
        if self.device.name().eq_ignore_ascii_case("cpu") && std::env::var_os("FLLM_SELFTEST_BENCH").is_none() {
            return;
        }
        let Ok(mut stream) = self.device.create_stream() else {
            println!("  [video-bench] skipped: create_stream failed");
            return;
        };

        // 1-second GPU warmup to ramp clocks before measuring.
        {
            let warm_seq = 1024usize;
            let (heads, hd) = (12usize, 128usize);
            let n = warm_seq * heads * hd;
            let cu = [0i32, warm_seq as i32];
            let scale = 1.0 / (hd as f32).sqrt();
            if let (Ok(mut qb), Ok(mut kb), Ok(mut vb), Ok(mut ob)) = (
                self.device.allocate_buffer(n * 4),
                self.device.allocate_buffer(n * 4),
                self.device.allocate_buffer(n * 4),
                self.device.allocate_buffer(n * 4),
            ) {
                let seed = self.rng.vector(n.min(16384), 0.25);
                let bytes: Vec<u8> = seed.iter().cycle().take(n).flat_map(|x| x.to_le_bytes()).collect();
                let _ = stream.upload(&mut qb, &bytes);
                let _ = stream.upload(&mut kb, &bytes);
                let _ = stream.upload(&mut vb, &bytes);
                let t0 = std::time::Instant::now();
                while t0.elapsed() < std::time::Duration::from_secs(1) {
                    if stream
                        .attn_encoder(&mut ob, &qb, &kb, &vb, &cu, 1, warm_seq, heads, heads, hd, scale, None, None)
                        .is_err()
                    {
                        break;
                    }
                    let _ = stream.synchronize();
                }
                let _ = self.device.free_buffer(qb);
                let _ = self.device.free_buffer(kb);
                let _ = self.device.free_buffer(vb);
                let _ = self.device.free_buffer(ob);
            }
        }

        println!("  [video-bench] timing (after 1s warmup, device={}):", self.device.name());

        // Measure a kernel under steady load for at least 2 seconds (prevents short boost bursts from overstating sustained TFLOP/s).
        let measure_2s = |stream: &mut dyn Stream, f: &mut dyn FnMut(&mut dyn Stream) -> Result<(), BackendError>| -> Result<(f64, usize), BackendError> {
            let min_dur = std::time::Duration::from_secs(2);
            let mut total_ms = 0.0f64;
            let mut iters = 0usize;
            let t0 = std::time::Instant::now();
            loop {
                let mut ms = 0.0f64;
                timed(&mut ms, stream, |s| f(s))?;
                total_ms += ms;
                iters += 1;
                if t0.elapsed() >= min_dur {
                    break;
                }
            }
            Ok((total_ms / iters as f64, iters))
        };

        // 1. Self-attention at 32760 tokens (12 heads x 128, Wan2.1 832x480x81).
        {
            let (seq, heads, hd) = (32760usize, 12usize, 128usize);
            let n = seq * heads * hd;
            let scale = 1.0 / (hd as f32).sqrt();
            let cu = [0i32, seq as i32];
            let res = (|| -> Result<(f64, usize), BackendError> {
                let seed = self.rng.vector(65536, 0.5);
                let bytes: Vec<u8> = seed.iter().cycle().take(n).flat_map(|x| x.to_le_bytes()).collect();
                let mut qb = self.device.allocate_buffer(n * 4)?;
                let mut kb = self.device.allocate_buffer(n * 4)?;
                let mut vb = self.device.allocate_buffer(n * 4)?;
                let mut ob = self.device.allocate_buffer(n * 4)?;
                stream.upload(&mut qb, &bytes)?;
                stream.upload(&mut kb, &bytes)?;
                stream.upload(&mut vb, &bytes)?;
                stream.attn_encoder(&mut ob, &qb, &kb, &vb, &cu, 1, seq, heads, heads, hd, scale, None, None)?;
                stream.synchronize()?;
                let r = measure_2s(stream.as_mut(), &mut |s| {
                    s.attn_encoder(&mut ob, &qb, &kb, &vb, &cu, 1, seq, heads, heads, hd, scale, None, None)
                })?;
                let _ = self.device.free_buffer(qb);
                let _ = self.device.free_buffer(kb);
                let _ = self.device.free_buffer(vb);
                let _ = self.device.free_buffer(ob);
                Ok(r)
            })();
            match res {
                Ok((ms, it)) => {
                    let flops = 4.0 * (seq as f64) * (seq as f64) * (heads as f64) * (hd as f64);
                    let tflops = flops / (ms * 1e-3) / 1e12;
                    println!("    attn_self       s={seq} h={heads} d={hd}     {ms:8.2} ms   ({tflops:6.2} TFLOP/s, n={it})");
                }
                Err(e) => println!("    attn_self       s={seq} h={heads} d={hd}     ERROR: {e}"),
            }
        }

        // 2. Cross-attention at 32760 x 512 (12 heads x 128).
        {
            let (q_len, kv_len, heads, hd) = (32760usize, 512usize, 12usize, 128usize);
            let qn = q_len * heads * hd;
            let kvn = kv_len * heads * hd;
            let scale = 1.0 / (hd as f32).sqrt();
            let res = (|| -> Result<(f64, usize), BackendError> {
                let seed = self.rng.vector(65536, 0.5);
                let q_bytes: Vec<u8> = seed.iter().cycle().take(qn).flat_map(|x| x.to_le_bytes()).collect();
                let kv_bytes: Vec<u8> = seed.iter().cycle().take(kvn).flat_map(|x| x.to_le_bytes()).collect();
                let mut qb = self.device.allocate_buffer(qn * 4)?;
                let mut kb = self.device.allocate_buffer(kvn * 4)?;
                let mut vb = self.device.allocate_buffer(kvn * 4)?;
                let mut ob = self.device.allocate_buffer(qn * 4)?;
                stream.upload(&mut qb, &q_bytes)?;
                stream.upload(&mut kb, &kv_bytes)?;
                stream.upload(&mut vb, &kv_bytes)?;
                stream.wan_attn_cross(&mut ob, &qb, &kb, &vb, q_len, kv_len, heads, heads, hd, scale)?;
                stream.synchronize()?;
                let r = measure_2s(stream.as_mut(), &mut |s| {
                    s.wan_attn_cross(&mut ob, &qb, &kb, &vb, q_len, kv_len, heads, heads, hd, scale)
                })?;
                let _ = self.device.free_buffer(qb);
                let _ = self.device.free_buffer(kb);
                let _ = self.device.free_buffer(vb);
                let _ = self.device.free_buffer(ob);
                Ok(r)
            })();
            match res {
                Ok((ms, it)) => {
                    let flops = 4.0 * (q_len as f64) * (kv_len as f64) * (heads as f64) * (hd as f64);
                    let tflops = flops / (ms * 1e-3) / 1e12;
                    println!("    attn_cross      q={q_len} kv={kv_len} h={heads} d={hd}   {ms:8.2} ms   ({tflops:6.2} TFLOP/s, n={it})");
                }
                Err(e) => println!("    attn_cross      q={q_len} kv={kv_len} h={heads} d={hd}   ERROR: {e}"),
            }
        }

        // 4. wan_rms_norm_channel (bandwidth-bound).
        for (c, s) in [(384usize, 60usize * 104usize), (96, 240 * 416)] {
            let n = c * s;
            let res = (|| -> Result<(f64, usize), BackendError> {
                let seed = self.rng.vector(65536, 0.5);
                let x_bytes: Vec<u8> = seed.iter().cycle().take(n).flat_map(|v| v.to_le_bytes()).collect();
                let g_bytes: Vec<u8> = seed.iter().take(c).flat_map(|v| v.to_le_bytes()).collect();
                let mut xb = self.device.allocate_buffer(n * 4)?;
                let mut gb = self.device.allocate_buffer(c * 4)?;
                let mut ob = self.device.allocate_buffer(n * 4)?;
                stream.upload(&mut xb, &x_bytes)?;
                stream.upload(&mut gb, &g_bytes)?;
                stream.wan_rms_norm_channel(&mut ob, &xb, &gb, c, s, 1e-12)?;
                stream.synchronize()?;
                let r = measure_2s(stream.as_mut(), &mut |st| {
                    st.wan_rms_norm_channel(&mut ob, &xb, &gb, c, s, 1e-12)
                })?;
                let _ = self.device.free_buffer(xb);
                let _ = self.device.free_buffer(gb);
                let _ = self.device.free_buffer(ob);
                Ok(r)
            })();
            match res {
                Ok((ms, it)) => {
                    let gbps = (2.0 * (n as f64) * 4.0) / (ms * 1e-3) / 1e9;
                    println!("    rms_norm_ch     c={c:<3} s={s:<5}          {ms:8.3} ms   ({gbps:6.1} GB/s, n={it})");
                }
                Err(e) => println!("    rms_norm_ch     c={c:<3} s={s:<5}          ERROR: {e}"),
            }
        }

        // 5. wan_modulate_token (32760 x 1536, bandwidth-bound).
        {
            let count = 32760usize * 1536usize;
            let res = (|| -> Result<(f64, usize), BackendError> {
                let seed = self.rng.vector(65536, 0.5);
                let bytes: Vec<u8> = seed.iter().cycle().take(count).flat_map(|v| v.to_le_bytes()).collect();
                let mut xb = self.device.allocate_buffer(count * 4)?;
                let mut scb = self.device.allocate_buffer(count * 4)?;
                let mut shb = self.device.allocate_buffer(count * 4)?;
                let mut ob = self.device.allocate_buffer(count * 4)?;
                stream.upload(&mut xb, &bytes)?;
                stream.upload(&mut scb, &bytes)?;
                stream.upload(&mut shb, &bytes)?;
                stream.wan_modulate_token(&mut ob, &xb, &scb, &shb, count)?;
                stream.synchronize()?;
                let r = measure_2s(stream.as_mut(), &mut |st| {
                    st.wan_modulate_token(&mut ob, &xb, &scb, &shb, count)
                })?;
                let _ = self.device.free_buffer(xb);
                let _ = self.device.free_buffer(scb);
                let _ = self.device.free_buffer(shb);
                let _ = self.device.free_buffer(ob);
                Ok(r)
            })();
            match res {
                Ok((ms, it)) => {
                    let gbps = (4.0 * (count as f64) * 4.0) / (ms * 1e-3) / 1e9;
                    println!("    modulate_tok    n={count:<8}       {ms:8.3} ms   ({gbps:6.1} GB/s, n={it})");
                }
                Err(e) => println!("    modulate_tok    n={count:<8}       ERROR: {e}"),
            }
        }

        // 6. Linear layers at Wan2.1 shapes: 1536x1536 and 8960x1536 at 32760 rows.
        let batch = 32760usize;
        for (kind, kname) in [(1u32, "F16"), (30u32, "BF16"), (8u32, "Q8_0"), (12u32, "Q4_K")] {
            let quant = QuantType::from_gguf_type_id(kind);
            if !self.device.capabilities().supports_quant(quant) {
                println!("    linear          {kname:<4} skipped (unsupported)");
                continue;
            }
            for (rows, cols) in [(1536usize, 1536usize), (8960, 1536)] {
                let row_chunk = 64usize;
                let seed_w = random_kind(&mut self.rng, kind, row_chunk, cols);
                let mut w_bytes = Vec::with_capacity(seed_w.len() * (rows / row_chunk));
                for _ in 0..(rows / row_chunk) {
                    w_bytes.extend_from_slice(&seed_w);
                }
                let weight = match self.device.upload_linear_weight("video_bench", &w_bytes, quant, rows, cols, None) {
                    Ok(w) => w,
                    Err(e) => {
                        println!("    linear          {kname:<4} {rows}x{cols} b={batch}  upload ERROR: {e}");
                        continue;
                    }
                };
                let x_seed = self.rng.vector(65536, 0.5);
                let x_bytes: Vec<u8> = x_seed.iter().cycle().take(batch * cols).flat_map(|v| v.to_le_bytes()).collect();
                let res = (|| -> Result<(f64, usize), BackendError> {
                    let mut xb = self.device.allocate_buffer(batch * cols * 4)?;
                    let mut yb = self.device.allocate_buffer(batch * rows * 4)?;
                    stream.upload(&mut xb, &x_bytes)?;
                    let use_scaled = matches!(weight.quant_type, QuantType::F16 | QuantType::BF16)
                        && stream.linear_half_scaled(&mut yb, &xb, &weight, None, 1.0 / 64.0, 64.0)?;
                    if !use_scaled {
                        stream.quantized_linear(&mut yb, &xb, &weight, None)?;
                    }
                    stream.synchronize()?;
                    let r = measure_2s(stream.as_mut(), &mut |s| {
                        if use_scaled {
                            let _ = s.linear_half_scaled(&mut yb, &xb, &weight, None, 1.0 / 64.0, 64.0)?;
                            Ok(())
                        } else {
                            s.quantized_linear(&mut yb, &xb, &weight, None)
                        }
                    })?;
                    let _ = self.device.free_buffer(xb);
                    let _ = self.device.free_buffer(yb);
                    Ok(r)
                })();
                let _ = self.device.free_buffer(weight.buffer);
                if let Some(b) = weight.bias {
                    let _ = self.device.free_buffer(b);
                }
                match res {
                    Ok((ms, it)) => {
                        let flops = 2.0 * (rows as f64) * (cols as f64) * (batch as f64);
                        let tflops = flops / (ms * 1e-3) / 1e12;
                        println!("    linear          {kname:<4} {rows}x{cols:<4} b={batch}  {ms:8.2} ms   ({tflops:6.2} TFLOP/s, n={it})");
                    }
                    Err(e) => println!("    linear          {kname:<4} {rows}x{cols:<4} b={batch}  ERROR: {e}"),
                }
            }
        }
    }

    fn vid_rope_3d(&mut self, tokens: usize, heads: usize, head_dim: usize) -> Result<Outcome, BackendError> {
        let half = head_dim / 2;
        let x = self.rng.vector(tokens * heads * head_dim, 1.0);
        let angles = self.rng.vector(tokens * half, 3.0);
        let cos_t: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin_t: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
        let mut want = vec![0.0f64; x.len()];
        for tok in 0..tokens {
            for h in 0..heads {
                let base = (tok * heads + h) * head_dim;
                for i in 0..half {
                    let c = f64::from(cos_t[tok * half + i]);
                    let s = f64::from(sin_t[tok * half + i]);
                    let x0 = f64::from(x[base + 2 * i]);
                    let x1 = f64::from(x[base + 2 * i + 1]);
                    want[base + 2 * i] = x0 * c - x1 * s;
                    want[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let mut xb = put(backend, stream, &x)?;
            let cb = put(backend, stream, &cos_t)?;
            let sb = put(backend, stream, &sin_t)?;
            timed(ms, stream, |s| s.wan_rope_3d(&mut xb, &cb, &sb, tokens, heads, head_dim))?;
            get(stream, &xb, x.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn vid_attn_cross(
        &mut self,
        q_len: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Outcome, BackendError> {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = self.rng.vector(q_len * heads * head_dim, 0.5);
        let k = self.rng.vector(kv_len * kv_heads * head_dim, 0.5);
        let v = self.rng.vector(kv_len * kv_heads * head_dim, 0.5);
        let mut want = vec![0.0f64; q.len()];
        let gqa = heads / kv_heads;
        for qi in 0..q_len {
            for h in 0..heads {
                let kh = h / gqa;
                let q_off = (qi * heads + h) * head_dim;
                let mut max_s = f64::NEG_INFINITY;
                let mut scores = Vec::with_capacity(kv_len);
                for ki in 0..kv_len {
                    let k_off = (ki * kv_heads + kh) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let s = dot * f64::from(scale);
                    scores.push(s);
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for (ki, &s) in scores.iter().enumerate() {
                    let p = (s - max_s).exp();
                    sum_exp += p;
                    let v_off = (ki * kv_heads + kh) * head_dim;
                    for d in 0..head_dim {
                        want[q_off + d] += p * f64::from(v[v_off + d]);
                    }
                }
                for d in 0..head_dim {
                    want[q_off + d] /= sum_exp;
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&x| x.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let qb = put(backend, stream, &q)?;
            let kb = put(backend, stream, &k)?;
            let vb = put(backend, stream, &v)?;
            let mut out = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| {
                s.wan_attn_cross(&mut out, &qb, &kb, &vb, q_len, kv_len, heads, kv_heads, head_dim, scale)
            })?;
            get(stream, &out, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = gamma(head_dim + 1) + 1e-4;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn vid_rms_norm_channel(
        &mut self,
        channels: usize,
        spatial: usize,
        eps: f32,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(channels * spatial, 1.0);
        let gamma_w = self.rng.vector(channels, 1.0);
        let mut want = vec![0.0f64; channels * spatial];
        let sqrt_c = (channels as f64).sqrt();
        for s in 0..spatial {
            let mut sq = 0.0f64;
            for c in 0..channels {
                let v = f64::from(x[c * spatial + s]);
                sq += v * v;
            }
            let norm = sq.sqrt().max(f64::from(eps));
            let scale = sqrt_c / norm;
            for c in 0..channels {
                want[c * spatial + s] = f64::from(x[c * spatial + s]) * scale * f64::from(gamma_w[c]);
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let gb = put(backend, stream, &gamma_w)?;
            let mut out = backend.allocate_buffer(want.len() * 4)?;
            timed(ms, stream, |s| s.wan_rms_norm_channel(&mut out, &xb, &gb, channels, spatial, eps))?;
            get(stream, &out, want.len())
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn vid_modulate_token(&mut self, count: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(count, 1.0);
        let scale = self.rng.vector(count, 0.5);
        let shift = self.rng.vector(count, 0.5);
        let want: Vec<f64> = (0..count)
            .map(|i| f64::from(x[i]) * (1.0 + f64::from(scale[i])) + f64::from(shift[i]))
            .collect();
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let scb = put(backend, stream, &scale)?;
            let shb = put(backend, stream, &shift)?;
            let mut out = backend.allocate_buffer(count * 4)?;
            timed(ms, stream, |s| s.wan_modulate_token(&mut out, &xb, &scb, &shb, count))?;
            get(stream, &out, count)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn vid_gate_residual_token(&mut self, count: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(count, 1.0);
        let branch = self.rng.vector(count, 1.0);
        let gate = self.rng.vector(count, 0.5);
        let want: Vec<f64> = (0..count)
            .map(|i| f64::from(x[i]) + f64::from(branch[i]) * f64::from(gate[i]))
            .collect();
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let mut xb = put(backend, stream, &x)?;
            let bb = put(backend, stream, &branch)?;
            let gb = put(backend, stream, &gate)?;
            timed(ms, stream, |s| s.wan_gate_residual_token(&mut xb, &bb, &gb, count))?;
            get(stream, &xb, count)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn img_conv2d_s2_pad1(&mut self, c_in: usize, c_out: usize, h: usize, w: usize, fast: bool) -> Result<Outcome, BackendError> {
        let h_out = h.div_ceil(2);
        let w_out = w.div_ceil(2);
        let x = self.rng.vector(c_in * h * w, 1.0);
        let weight = self.rng.vector(c_out * c_in * 9, 0.3);
        let bias = self.rng.vector(c_out, 0.2);
        let mut want = vec![0.0f64; c_out * h_out * w_out];
        let mut magnitude = want.clone();
        for oc in 0..c_out {
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let (mut sum, mut size) = (f64::from(bias[oc]), f64::from(bias[oc]).abs());
                    for ic in 0..c_in {
                        for kh in 0..3 {
                            let iy = (oy * 2 + kh).wrapping_sub(1);
                            if iy < h {
                                for kw in 0..3 {
                                    let ix = (ox * 2 + kw).wrapping_sub(1);
                                    if ix < w {
                                        let v = f64::from(x[(ic * h + iy) * w + ix]) * f64::from(weight[((oc * c_in + ic) * 3 + kh) * 3 + kw]);
                                        sum += v;
                                        size += v.abs();
                                    }
                                }
                            }
                        }
                    }
                    want[(oc * h_out + oy) * w_out + ox] = sum;
                    magnitude[(oc * h_out + oy) * w_out + ox] = size;
                }
            }
        }
        // (FP16 operands: every term has its own rounding)
        let err_scale: Vec<f64> = if fast { magnitude } else { want.iter().map(|&v| v.abs().max(1.0)).collect() };
        let out_n = want.len();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let wb = put(backend, stream, &weight)?;
            let bb = put(backend, stream, &bias)?;
            let mut ob = backend.allocate_buffer(out_n * 4)?;
            timed(ms, stream, |s| s.conv2d_s2_pad1(&mut ob, &xb, &wb, &bb, c_in, h, w, c_out))?;
            get(stream, &ob, out_n)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // (rounding both operands to FP16 alone gives up to 2.1e-4 at 16 channels)
        let tol = if fast { 5e-4 } else { 1e-4 };
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn vid_conv2d_s2_pad0101(&mut self, c_in: usize, c_out: usize, h: usize, w: usize, fast: bool) -> Result<Outcome, BackendError> {
        let h_out = (h + 1 - 3) / 2 + 1;
        let w_out = (w + 1 - 3) / 2 + 1;
        let x = self.rng.vector(c_in * h * w, 1.0);
        let weight = self.rng.vector(c_out * c_in * 9, 0.3);
        let bias = self.rng.vector(c_out, 0.2);
        let mut want = vec![0.0f64; c_out * h_out * w_out];
        let mut magnitude = want.clone();
        for oc in 0..c_out {
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let (mut sum, mut size) = (f64::from(bias[oc]), f64::from(bias[oc]).abs());
                    for ic in 0..c_in {
                        for kh in 0..3 {
                            let iy = oy * 2 + kh;
                            if iy < h {
                                for kw in 0..3 {
                                    let ix = ox * 2 + kw;
                                    if ix < w {
                                        let v = f64::from(x[(ic * h + iy) * w + ix]) * f64::from(weight[((oc * c_in + ic) * 3 + kh) * 3 + kw]);
                                        sum += v;
                                        size += v.abs();
                                    }
                                }
                            }
                        }
                    }
                    want[(oc * h_out + oy) * w_out + ox] = sum;
                    magnitude[(oc * h_out + oy) * w_out + ox] = size;
                }
            }
        }
        // (FP16 operands: every term has its own rounding)
        let err_scale: Vec<f64> = if fast { magnitude } else { want.iter().map(|&v| v.abs().max(1.0)).collect() };
        let out_n = want.len();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let wb = put(backend, stream, &weight)?;
            let bb = put(backend, stream, &bias)?;
            let mut ob = backend.allocate_buffer(out_n * 4)?;
            timed(ms, stream, |s| s.wan_conv2d_s2_pad0101(&mut ob, &xb, &wb, Some(&bb), c_in, h, w, c_out))?;
            get(stream, &ob, out_n)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // (rounding both operands to FP16 alone gives up to 2.1e-4 at 16 channels)
        let tol = if fast { 5e-4 } else { 1e-4 };
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn vid_dup_up_3d(
        &mut self,
        in_c: usize,
        out_c: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
        df: usize,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(in_c * h * w, 1.0);
        let factor = ft * fs * fs;
        let repeats = (out_c * factor) / in_c;
        let ho = h * fs;
        let wo = w * fs;
        let mut want = vec![0.0f64; out_c * ho * wo];
        for oc in 0..out_c {
            for oh in 0..ho {
                let ih = oh / fs;
                let dh = oh % fs;
                for ow in 0..wo {
                    let iw = ow / fs;
                    let dw = ow % fs;
                    let rep_idx = (((oc * ft + df) * fs + dh) * fs) + dw;
                    let ic = rep_idx / repeats;
                    want[(oc * ho + oh) * wo + ow] = f64::from(x[(ic * h + ih) * w + iw]);
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let out_n = want.len();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let mut ob = backend.allocate_buffer(out_n * 4)?;
            timed(ms, stream, |s| s.wan_dup_up_3d(&mut ob, &xb, in_c, out_c, h, w, ft, fs, df))?;
            get(stream, &ob, out_n)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-6;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn vid_avg_down_3d(
        &mut self,
        in_c: usize,
        out_c: usize,
        t: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(in_c * t * h * w, 1.0);
        let factor = ft * fs * fs;
        let pad_t = (ft - (t % ft)) % ft;
        let to = (t + pad_t) / ft;
        let ho = h / fs;
        let wo = w / fs;
        let group_size = (in_c * factor) / out_c;
        let mut want = vec![0.0f64; out_c * to * ho * wo];
        for oc in 0..out_c {
            for ot in 0..to {
                for oh in 0..ho {
                    for ow in 0..wo {
                        let mut sum = 0.0f64;
                        for g in 0..group_size {
                            let flat = oc * group_size + g;
                            let ic = flat / factor;
                            let rem1 = flat % factor;
                            let df = rem1 / (fs * fs);
                            let rem2 = rem1 % (fs * fs);
                            let dh = rem2 / fs;
                            let dw = rem2 % fs;
                            let st = ot * ft + df;
                            if st >= pad_t {
                                let lt = st - pad_t;
                                sum += f64::from(x[((ic * t + lt) * h + oh * fs + dh) * w + ow * fs + dw]);
                            }
                        }
                        want[((oc * to + ot) * ho + oh) * wo + ow] = sum / group_size as f64;
                    }
                }
            }
        }
        let err_scale: Vec<f64> = want.iter().map(|&v| v.abs().max(1.0)).collect();
        let out_n = want.len();
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let mut ob = backend.allocate_buffer(out_n * 4)?;
            timed(ms, stream, |s| s.wan_avg_down_3d(&mut ob, &xb, in_c, out_c, t, h, w, ft, fs))?;
            get(stream, &ob, out_n)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = 1e-5;
        Ok(Outcome {
            device: worst(&device, &want, &err_scale),
            cpu: worst(&cpu, &want, &err_scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn kv_cases(&mut self) {
        // KV writes: f16 and q8, head widths with and without 32-value groups, 1/5/13 rows,
        // block size 5 so q8 layers start on odd 16-bit words.
        for kind in [1, 2] {
            for (dim, block_size) in [(16, 16), (32, 16), (64, 16), (80, 5), (128, 16)] {
                for rows in [1, 5, 13] {
                    let r = self.kv_write(kind, dim, block_size, rows);
                    self.record(
                        &format!("kv_cache_write {}", if kind == 1 { "f16" } else { "q8" }),
                        &format!("{rows} rows 2x{dim} block {block_size}"),
                        r,
                    );
                }
            }
        }
    }

    fn attention_run(&mut self) {
        for case in attention_cases() {
            let label = format!("attention {}", if case.kind == 1 { "f16" } else { "q8" });
            let shape = case.describe();
            let r = self.attention(&case);
            self.record(&label, &shape, r);
        }
        self.run_kv_formats();
    }

    fn linear(
        &mut self,
        kind: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        with_bias: bool,
    ) -> Result<Outcome, BackendError> {
        let weights = random_kind(&mut self.rng, kind, rows, cols);
        self.linear_with(kind, weights, rows, cols, batch, with_bias)
    }

    /// [`Self::linear`] for weights the caller made (a format whose random generator has parameters the case wants to choose).
    fn linear_with(
        &mut self,
        kind: u32,
        weights: Vec<u8>,
        rows: usize,
        cols: usize,
        batch: usize,
        with_bias: bool,
    ) -> Result<Outcome, BackendError> {
        self.claim = Some(kind);
        let (linear_only, half_scaled) = (self.linear_only, self.half_scaled);
        let x = self.rng.vector(batch * cols, if half_scaled { 2e5 } else { 1.0 });
        let bias = with_bias.then(|| self.rng.vector(rows, 1.0));
        let w = crate::compute::dequantize(&weights, kind, rows * cols)
            .map_err(BackendError::DriverError)?;
        let mut want = vec![0.0; batch * rows];
        let mut scale = vec![0.0; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                let (mut sum, mut mag) = (0.0f64, 0.0f64);
                for (&xv, &wv) in x[b * cols..(b + 1) * cols]
                    .iter()
                    .zip(&w[r * cols..(r + 1) * cols])
                {
                    let term = f64::from(xv) * f64::from(wv);
                    sum += term;
                    mag += term.abs();
                }
                if let Some(bias) = &bias {
                    sum += f64::from(bias[r]);
                    mag += f64::from(bias[r]).abs();
                }
                want[b * rows + r] = sum;
                scale[b * rows + r] = mag;
            }
        }
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let quant = QuantType::from_gguf_type_id(kind);
            let weight = if linear_only {
                backend.upload_linear_weight("selftest", &weights, quant, rows, cols, bias.as_deref())?
            } else {
                // NVFP4 weights carry a per-tensor factor; the scaled upload is the one that may pick the Marlin kernel
                backend.upload_weight_scaled("selftest", &weights, quant, rows, cols, bias.as_deref(), 1.0)?
            };
            let mut xb = put(backend, stream, &x)?;
            let mut out = backend.allocate_buffer(batch * rows * 4)?;
            // (a backend without the scaled product: the caller scales around the plain one, as the image models do)
            let mut declined = false;
            timed(ms, stream, |s| {
                if half_scaled {
                    declined = !s.linear_half_scaled(&mut out, &xb, &weight, weight.bias.as_ref(), 1.0 / 64.0, 64.0)?;
                    if !declined {
                        return Ok(());
                    }
                    let small: Vec<f32> = x.iter().map(|v| v / 64.0).collect();
                    s.upload(&mut xb, &small.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    return s.quantized_linear(&mut out, &xb, &weight, None);
                }
                s.quantized_linear(&mut out, &xb, &weight, weight.bias.as_ref())
            })?;
            let mut y = get(stream, &out, batch * rows)?;
            if declined {
                for (i, v) in y.iter_mut().enumerate() {
                    *v = *v * 64.0 + bias.as_ref().map_or(0.0, |b| b[i % rows]);
                }
            }
            Ok(y)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // A dot product of n products plus a bias: |error| <= gamma(n + 1) * sum |terms| in any
        // order (FMA only tightens it); two more units cover a decoder that rounds an affine
        // weight (d * q - m) differently from the CPU dequantizer.
        let tol = gamma(cols + 3);
        // Formats a backend only reaches by re-quantizing them at upload (CUDA: Q5_K for wide rows of
        // formats without a decoder) carry that conversion error: judge the device against 2 % of
        // the error scale; the CPU backend is still held to the exact tolerance.
        let supported = self.device.capabilities().supports_quant(QuantType::from_gguf_type_id(kind));
        let converted = !supported
            && ((cols.is_multiple_of(256) && !matches!(kind, 20 | 23 | 39 | 42)) // 20, 23, 39 run natively through the shared 16-entry grid kernels
                || fllm_gguf_probe::bnb::is_bnb(kind)) // expanded to 16-bit values on upload by backends without a decoder
            && self.device.name() != "CPU";
        // block-wise FP8 on a device without a kernel for it is expanded to binary16 at upload: the weights are rounded (2^-11 relative)
        // (or a shape the device kernels cannot take: it checks that by uploading the weight, see `kept_8bit`)
        let f16_expanded = (fllm_gguf_probe::fp8b_type(kind) || fllm_gguf_probe::fp8m_type(kind))
            && (!supported || !self.kept_8bit(kind, &weights, rows, cols))
            && self.device.name() != "CPU";
        let device_tol = if converted {
            0.02
        } else if f16_expanded {
            tol.max(Self::FAST_TOL)
        } else {
            tol
        }
        .max(self.npu_requant_tol(kind));
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol: device_tol,
            cpu_tol: tol,
            ms,
        })
    }

    /// Whether the device keeps the FP8 weight 8-bit (any layout of its own) instead of expanding it to a 16 or 32-bit float format.
    fn kept_8bit(&self, kind: u32, weights: &[u8], rows: usize, cols: usize) -> bool {
        self.device
            .upload_weight("selftest", weights, QuantType::from_gguf_type_id(kind), rows, cols, None)
            .is_ok_and(|w| !matches!(w.quant_type, QuantType::F16 | QuantType::BF16 | QuantType::F32))
    }

    /// NVFP4 W4A4 against the CPU simulation of vLLM's recipe (see `nvfp4_activation_reference`). `factor` scales the checkpoint-style
    /// input_scale (amax / 2688 of the activations) to test saturation; `mode`: 0 = plain result, 1 = added to a residual
    /// (`quantized_linear_add`), 2 = FP16 result (`linear_f16_out`), 3 = after an RMSNorm.
    ///
    /// The device side runs twice (fresh stream, fresh upload of the weight, fresh buffers) and must give bit-identical results: a difference is a
    /// race or stale state, not rounding. Before each run the trailer of the uploaded weight is read back and compared with what the loader wrote
    /// (a weight whose upload is not complete when the first GEMM reads it shows up here). A result outside the tolerance comes back as an error that
    /// names the worst element, the number of elements and tokens above the tolerance and the mean error, so that "one token flipped a rounding"
    /// (a few tokens, the worst error just above the tolerance) can be told from a systematic error (every token).
    fn nvfp4_w4a4(&mut self, rows: usize, cols: usize, batch: usize, factor: f32, mode: u8) -> Result<Outcome, BackendError> {
        self.claim = None;
        if self.device.name() == "CPU" {
            return Err(BackendError::UnsupportedOperation("the CPU backend does not quantize activations".into()));
        }
        let weights = random_kind(&mut self.rng, 40, rows, cols);
        let weight_scale = 0.37f32;
        // tokens of very different magnitude: a block scale that is not helped by the per-tensor factor loses most of the small ones
        let mut x = self.rng.vector(batch * cols, 1.0);
        for b in 0..batch {
            let gain = [1.0f32, 1e-2, 3.0, 1e-3, 0.3][b % 5];
            for v in &mut x[b * cols..(b + 1) * cols] {
                *v *= gain;
            }
        }
        // mode 3: the GEMM reads the output of an RMSNorm (FLLM_FUSE_NVFP4_NORM fuses the two); the CPU reference normalizes in f32 like the kernels
        let x_raw = x.clone();
        let norm_weight: Vec<f32> = self.rng.vector(cols, 1.0).iter().map(|v| 0.5 + v.abs()).collect();
        let eps = 1e-5f32;
        if mode == 3 {
            for row in x.chunks_mut(cols) {
                let mean = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
                let inv = 1.0 / (mean + eps).sqrt();
                for (v, w) in row.iter_mut().zip(&norm_weight) {
                    *v *= inv * w;
                }
            }
        }
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let input_scale = amax / 2688.0 * factor;
        let gs = 1.0 / input_scale;
        let grid = nvfp4_weight_values(&weights, rows, cols);
        let residual: Vec<f32> = (0..batch * rows).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        let residual_scale = if mode == 1 { 0.75f32 } else { 1.0 };
        let mut want = vec![0.0f64; batch * rows];
        let mut scale = vec![0.0f64; batch * rows];
        let alpha = f64::from(weight_scale) / f64::from(gs);
        for b in 0..batch {
            let xq = nvfp4_activation_reference(&x[b * cols..(b + 1) * cols], gs);
            for r in 0..rows {
                let (mut sum, mut mag) = (0.0f64, 0.0f64);
                for (&a, &w) in xq.iter().zip(&grid[r * cols..(r + 1) * cols]) {
                    let term = a * f64::from(w);
                    sum += term;
                    mag += term.abs();
                }
                let base = if mode == 1 { f64::from(residual[b * rows + r]) } else { 0.0 };
                want[b * rows + r] = base + f64::from(residual_scale) * alpha * sum;
                scale[b * rows + r] = base.abs() + f64::from(residual_scale) * alpha * mag;
            }
        }

        let device = self.device;
        let pass = || -> Result<(Vec<f32>, f64), BackendError> {
            let mut stream = device.create_stream()?;
            crate::backend::set_next_nvfp4_input_scale(input_scale);
            let uploaded = device.upload_weight_scaled("selftest", &weights, QuantType::NvFp4, rows, cols, None, weight_scale);
            crate::backend::set_next_nvfp4_input_scale(0.0);
            let weight = uploaded?;
            if weight.quant_type != QuantType::NvFp4 {
                return Err(BackendError::UnsupportedOperation("the weights are not kept as NVFP4 on this device (no FP4 tensor cores)".into()));
            }
            stream.synchronize()?;
            // the trailer behind the scales: {1 / input_scale, weight_scale_2 * input_scale, weight_scale_2, 1}
            let trailer_at = nvfp4_trailer_offset(rows, cols);
            if weight.buffer.size < trailer_at + 16 {
                // a backend that keeps NVFP4 in its own planar layout (Vulkan) has no activation-quantizing W4A4 path: nothing to compare
                return Err(BackendError::UnsupportedOperation(format!(
                    "NVFP4 W4A4 (this device stores NVFP4 weights in {} bytes without the {trailer_at}-byte tensor-core layout and trailer)",
                    weight.buffer.size
                )));
            }
            let mut image = vec![0u8; weight.buffer.size];
            stream.download(&mut image, &weight.buffer)?;
            let got: Vec<f32> = image[trailer_at..trailer_at + 16].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let expected = [1.0 / input_scale, weight_scale * input_scale, weight_scale, 1.0];
            if got != expected {
                return Err(BackendError::DriverError(format!(
                    "the weight trailer on the device is {got:?}, the loader wrote {expected:?} (upload not complete or overwritten before the GEMM)"
                )));
            }
            let xb = put(device, stream.as_mut(), &x)?;
            let mut ms = 0.0;
            let have: Vec<f32> = match mode {
                1 => {
                    let mut res = put(device, stream.as_mut(), &residual)?;
                    let mut taken = false;
                    timed(&mut ms, stream.as_mut(), |s| {
                        taken = s.quantized_linear_add(&mut res, &xb, &weight, None, residual_scale)?;
                        Ok(())
                    })?;
                    if !taken {
                        return Err(BackendError::UnsupportedOperation("the accumulating NVFP4 GEMM is not available for this shape".into()));
                    }
                    get(stream.as_mut(), &res, batch * rows)?
                }
                2 => {
                    // linear_f16_out writes through quantized_linear, which wants a buffer sized for FP32 results (the decoder's buffers are)
                    let mut out16 = device.allocate_buffer(batch * rows * 4)?;
                    let mut taken = false;
                    timed(&mut ms, stream.as_mut(), |s| {
                        taken = s.linear_f16_out(&mut out16, &xb, &weight)?;
                        Ok(())
                    })?;
                    if !taken {
                        return Err(BackendError::UnsupportedOperation("the FP16-result NVFP4 GEMM is not available for this shape".into()));
                    }
                    let mut bytes = vec![0u8; batch * rows * 2];
                    stream.download(&mut bytes, &out16)?;
                    bytes.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect()
                }
                3 => {
                    let xr = put(device, stream.as_mut(), &x_raw)?;
                    let wb = put(device, stream.as_mut(), &norm_weight)?;
                    let mut normed = device.allocate_buffer(batch * cols * 4)?;
                    let mut out = device.allocate_buffer(batch * rows * 4)?;
                    timed(&mut ms, stream.as_mut(), |s| {
                        s.rms_norm(&mut normed, &xr, &wb, eps)?;
                        s.quantized_linear(&mut out, &normed, &weight, None)
                    })?;
                    get(stream.as_mut(), &out, batch * rows)?
                }
                _ => {
                    let mut out = device.allocate_buffer(batch * rows * 4)?;
                    timed(&mut ms, stream.as_mut(), |s| s.quantized_linear(&mut out, &xb, &weight, None))?;
                    get(stream.as_mut(), &out, batch * rows)?
                }
            };
            Ok((have, ms))
        };
        let (have, ms) = pass()?;
        let (again, _) = pass()?;
        if let Some(i) = have.iter().zip(&again).position(|(a, b)| a.to_bits() != b.to_bits()) {
            let differing = have.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            return Err(BackendError::DriverError(format!(
                "not deterministic: {differing} of {} results differ between two identical runs, first at element {i} (token {}, row {}): {} then {}",
                have.len(),
                i / rows,
                i % rows,
                have[i],
                again[i]
            )));
        }

        // FP32 accumulation of the same quantized operands (a different summation order) and, for mode 2, one FP16 rounding of the result
        let tol = if mode == 2 { 4e-3 } else { 2e-3 };
        let mean_tol = 1e-4;
        if have.len() != want.len() {
            return Err(BackendError::DriverError(format!("{} results for {} expected", have.len(), want.len())));
        }
        let (mut max_err, mut max_at, mut sum_err, mut above, mut above_1e3) = (0.0f64, 0usize, 0.0f64, 0usize, 0usize);
        let mut tokens_above = vec![false; batch];
        for (i, ((&h, &w), &s)) in have.iter().zip(&want).zip(&scale).enumerate() {
            let e = if h.is_nan() { f64::INFINITY } else { (f64::from(h) - w).abs() / s.max(1e-30) };
            sum_err += e;
            if e > max_err {
                (max_err, max_at) = (e, i);
            }
            if e > tol {
                above += 1;
                tokens_above[i / rows] = true;
            }
            if e > 1e-3 {
                above_1e3 += 1;
            }
        }
        let mean_err = sum_err / have.len() as f64;
        if max_err > tol || mean_err > mean_tol {
            let tokens = tokens_above.iter().filter(|&&t| t).count();
            return Err(BackendError::DriverError(format!(
                "max error {max_err:.3e} (tolerance {tol:.0e}) at element {max_at} (token {}, row {}): got {}, expected {:.6e}, error scale {:.3e}; mean error {mean_err:.2e} (tolerance {mean_tol:.0e}); \
                 {above} of {} elements above the tolerance in {tokens} of {batch} tokens, {above_1e3} above 1e-3; the two device runs were bit-identical",
                max_at / rows,
                max_at % rows,
                have[max_at],
                want[max_at],
                scale[max_at],
                have.len()
            )));
        }
        Ok(Outcome { device: max_err, cpu: 0.0, tol, cpu_tol: tol, ms })
    }

    /// Two weights of different formats read the same activations back to back (q, k and v of a layer): the activations that
    /// the first GEMM converted to FP16 must not be reused by a kernel that expects another layout.
    fn shared_input(&mut self, kinds: [u32; 2], rows: usize, cols: usize, batch: usize) -> Result<Outcome, BackendError> {
        let weights = [random_kind(&mut self.rng, kinds[0], rows, cols), random_kind(&mut self.rng, kinds[1], rows, cols)];
        let x = self.rng.vector(batch * cols, 1.0);
        let mut want = Vec::new();
        let mut scale = Vec::new();
        for (w, &kind) in weights.iter().zip(&kinds) {
            let w = crate::compute::dequantize(w, kind, rows * cols).map_err(BackendError::DriverError)?;
            for b in 0..batch {
                for r in 0..rows {
                    let (mut sum, mut mag) = (0.0f64, 0.0f64);
                    for (&xv, &wv) in x[b * cols..(b + 1) * cols].iter().zip(&w[r * cols..(r + 1) * cols]) {
                        let term = f64::from(xv) * f64::from(wv);
                        sum += term;
                        mag += term.abs();
                    }
                    want.push(sum);
                    scale.push(mag);
                }
            }
        }
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let mut result = Vec::new();
            // all weights and results stay alive until the end: a freed allocation could be handed out again at the same address
            let mut live = Vec::new();
            for (w, &kind) in weights.iter().zip(&kinds) {
                let weight = backend.upload_weight("selftest", w, QuantType::from_gguf_type_id(kind), rows, cols, None)?;
                // the host-to-device copy of a weight is only staged when upload_weight returns: wait for it before computing
                stream.synchronize()?;
                let mut out = backend.allocate_buffer(batch * rows * 4)?;
                // no download in between: that would reset the cached activations, exactly what this case is about
                timed(ms, stream, |s| s.quantized_linear(&mut out, &xb, &weight, None))?;
                live.push((weight, out));
            }
            for (_, out) in &live {
                result.extend(get(stream, out, batch * rows)?);
            }
            drop(live);
            Ok(result)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let half = want.len() / 2;
        let halves = [
            worst(&device[..half], &want[..half], &scale[..half]),
            worst(&device[half..], &want[half..], &scale[half..]),
        ];
        let shared_tol = Self::FAST_TOL.max(self.npu_requant_tol(kinds[0])).max(self.npu_requant_tol(kinds[1]));
        if halves.iter().any(|h| h.is_nan() || h.abs() > shared_tol) {
            let nan = device.iter().filter(|v| v.is_nan()).count();
            return Err(BackendError::DriverError(format!(
                "first weight {:.2e}, second weight {:.2e}, {nan} NaN of {}",
                halves[0],
                halves[1],
                device.len()
            )));
        }
        Ok(Outcome {
            device: halves[0].max(halves[1]),
            cpu: worst(&cpu, &want, &scale),
            tol: shared_tol,
            cpu_tol: gamma(cols + 3),
            ms,
        })
    }

    /// Bound for the formats the NPU provider re-quantizes before its fp16 matrix multiplication (OPENVINO.md: Q4_0, Q8_0 and f16 / f32 weights are
    /// carried over exactly, every other format becomes symmetric int4, or int8 above 4.5 bits, in groups of 128). That conversion error is the
    /// design of the backend, not a kernel defect, and shows in the fast pass only (projections of 64 or more rows). 0: no extra allowance. The native
    /// AMD XDNA engine dequantizes every format exactly into bf16, so it gets none (its error is the bf16 rounding of activations and weights).
    fn npu_requant_tol(&self, kind: u32) -> f64 {
        if self.device.name() != "npu" || self.pass != "fast" || self.device.capabilities().name.contains("native XDNA") {
            return 0.0;
        }
        match kind {
            0 | 1 | 2 | 8 | 30 => 0.0,
            6 | 7 | 13 | 14 => 1e-2,
            _ => 3e-2,
        }
    }

    /// Greedy sampling on the device: the index of the largest logit of every row, the first one on a tie, NaN ignored.
    fn argmax(&mut self, rows: usize, vocab: usize) -> Result<Outcome, BackendError> {
        let mut logits = self.rng.vector(rows * vocab, 4.0);
        for r in 0..rows {
            let row = &mut logits[r * vocab..(r + 1) * vocab];
            let peak = 9.0f32 + r as f32;
            // two equal maxima: the earlier index must win; one NaN that must not
            row[vocab / 3 + r] = peak;
            row[vocab - 1 - r] = peak;
            row[r] = f32::NAN;
        }
        let want: Vec<i32> = (0..rows).map(|r| crate::sampling::argmax(&logits[r * vocab..(r + 1) * vocab]) as i32).collect();
        let mut stream = self.device.create_stream()?;
        let buf = put(self.device, stream.as_mut(), &logits)?;
        let start = Instant::now();
        let got = stream.argmax_rows(&buf, rows, vocab)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        Ok(Outcome { device: if wrong == 0 && got.len() == want.len() { 0.0 } else { f64::INFINITY }, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms })
    }

    /// Greedy choice with its plain-softmax probability against an f64 softmax. Every row has its
    /// maximum twice (the first index wins); the height of the maximum differs per row, so the
    /// probabilities cover small and large values. Every fourth row holds a NaN, which never wins
    /// and makes the probability 0.
    fn argmax_prob(&mut self, rows: usize, vocab: usize) -> Result<Outcome, BackendError> {
        let mut logits = self.rng.vector(rows * vocab, 4.0);
        let mut want: Vec<(i32, f64)> = Vec::with_capacity(rows);
        for (r, row) in logits.chunks_exact_mut(vocab).enumerate() {
            let peak = 4.5f32 + (vocab as f32).ln() * (r % 3) as f32 / 2.0;
            let first = (vocab / 3 + r) % (vocab - 1);
            row[first] = peak;
            row[vocab - 1] = peak;
            if r % 4 == 3 {
                row[if first == 0 { 1 } else { 0 }] = f32::NAN;
                want.push((first as i32, 0.0));
            } else {
                want.push((first as i32, 1.0 / row.iter().map(|&v| f64::from(v - peak).exp()).sum::<f64>()));
            }
        }
        let mut stream = self.device.create_stream()?;
        let buf = put(self.device, stream.as_mut(), &logits)?;
        let start = Instant::now();
        let got = stream.argmax_prob_rows(&buf, rows, vocab)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if got.len() != rows || got.iter().zip(&want).any(|(g, w)| g.0 != w.0 || !g.1.is_finite()) {
            return Ok(Outcome { device: f64::INFINITY, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms });
        }
        // relative error of the probability: the commit rule compares it with a threshold
        let worst = got.iter().zip(&want).map(|(g, w)| (f64::from(g.1) - w.1).abs() / w.1.max(1e-12)).fold(0.0, f64::max);
        Ok(Outcome { device: worst, cpu: 0.0, tol: 1e-4, cpu_tol: 1.0, ms })
    }

    fn embedding(&mut self, kind: u32, rows: usize, cols: usize) -> Result<Outcome, BackendError> {
        self.claim = Some(kind);
        let weights = random_kind(&mut self.rng, kind, rows, cols);
        let mut ids: Vec<i64> = (0..13)
            .map(|_| (self.rng.next() % rows as u64) as i64)
            .collect();
        ids[0] = 0;
        ids[1] = rows as i64 - 1;
        ids[2] = ids[3];
        let table = crate::compute::dequantize(&weights, kind, rows * cols)
            .map_err(BackendError::DriverError)?;
        let want: Vec<f64> = ids
            .iter()
            .flat_map(|&id| {
                table[id as usize * cols..(id as usize + 1) * cols]
                    .iter()
                    .map(|&v| f64::from(v))
            })
            .collect();
        let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = vec![peak; want.len()];
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let weight = backend.upload_embedding_weight(
                "selftest",
                &weights,
                QuantType::from_gguf_type_id(kind),
                rows,
                cols,
                None,
            )?;
            let mut out = backend.allocate_buffer(ids.len() * cols * 4)?;
            timed(ms, stream, |s| s.embedding_lookup(&mut out, &ids, &weight))?;
            get(stream, &out, ids.len() * cols)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // Decoding is exact except one rounding in affine formats, which both sides perform
        // in the same order: allow two units of the largest value.
        let tol = 2.0 * U;
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn rms_norm(&mut self, rows: usize, cols: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * cols, 2.0);
        let w = self.rng.vector(cols, 1.0);
        let eps = 1e-6f32;
        let mut want = vec![0.0; rows * cols];
        let mut scale = vec![0.0; rows * cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let ms: f64 = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / cols as f64;
            let inv = 1.0 / (ms + f64::from(eps)).sqrt();
            for c in 0..cols {
                let v = f64::from(row[c]) * inv * f64::from(w[c]);
                want[r * cols + c] = v;
                scale[r * cols + c] = v.abs();
            }
        }
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let wb = put(backend, stream, &w)?;
            let mut out = backend.allocate_buffer(rows * cols * 4)?;
            timed(ms, stream, |s| s.rms_norm(&mut out, &xb, &wb, eps))?;
            get(stream, &out, rows * cols)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // Sum of squares (positive terms): relative gamma(n), halved by the square root; the
        // mean, eps, 1/sqrt (WGSL: 2.5 ULP division of a 2 ULP inverseSqrt) and two products
        // stay below 32 units.
        let tol = gamma(cols) / 2.0 + 32.0 * U;
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn rms_norm_grouped(
        &mut self,
        rows: usize,
        cols: usize,
        groups: usize,
    ) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * cols, 2.0);
        let w = self.rng.vector(cols, 1.0);
        let eps = 1e-6f32;
        let mut want = vec![0.0; rows * cols];
        let mut scale = vec![0.0; rows * cols];
        let group_size = cols / groups;
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            for g in 0..groups {
                let grp = &row[g * group_size..(g + 1) * group_size];
                let ms: f64 = grp
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / group_size as f64;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                for i in 0..group_size {
                    let idx = g * group_size + i;
                    let v = f64::from(row[idx]) * inv * f64::from(w[idx]);
                    want[r * cols + idx] = v;
                    scale[r * cols + idx] = v.abs();
                }
            }
        }
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let xb = put(backend, stream, &x)?;
            let wb = put(backend, stream, &w)?;
            let mut out = backend.allocate_buffer(rows * cols * 4)?;
            timed(ms, stream, |s| s.rms_norm_grouped(&mut out, &xb, &wb, eps, groups))?;
            get(stream, &out, rows * cols)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = gamma(group_size) / 2.0 + 32.0 * U;
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn rope(
        &mut self,
        rows: usize,
        dim: usize,
        rope_dim: usize,
        neox: bool,
    ) -> Result<Outcome, BackendError> {
        let (heads, kv_heads, max_pos) = (4usize, 2usize, 64usize);
        let half = rope_dim / 2;
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            for d in 0..half {
                let angle = p as f64 / 10_000f64.powf(2.0 * d as f64 / rope_dim as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let positions: Vec<usize> = (0..rows)
            .map(|_| (self.rng.next() % max_pos as u64) as usize)
            .collect();
        let q = self.rng.vector(rows * heads * dim, 1.0);
        let k = self.rng.vector(rows * kv_heads * dim, 1.0);
        let reference = |x: &[f32], nh: usize| {
            let mut want: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
            let mut scale: Vec<f64> = want.iter().map(|v| v.abs()).collect();
            for (r, &p) in positions.iter().enumerate() {
                for h in 0..nh {
                    let base = (r * nh + h) * dim;
                    for d in 0..half {
                        let (ia, ib) = if neox {
                            (d, d + half)
                        } else {
                            (2 * d, 2 * d + 1)
                        };
                        let (a, b) = (f64::from(x[base + ia]), f64::from(x[base + ib]));
                        let (c, s) = (f64::from(cos[p * half + d]), f64::from(sin[p * half + d]));
                        want[base + ia] = a * c - b * s;
                        want[base + ib] = b * c + a * s;
                        scale[base + ia] = (a * c).abs() + (b * s).abs();
                        scale[base + ib] = (b * c).abs() + (a * s).abs();
                    }
                }
            }
            (want, scale)
        };
        let (mut want, mut scale) = reference(&q, heads);
        let (kw, ks) = reference(&k, kv_heads);
        want.extend(kw);
        scale.extend(ks);
        let params = RopeParams {
            heads,
            kv_heads,
            dim,
            rope_dim,
            neox,
            cos: Arc::new(cos.clone()),
            sin: Arc::new(sin.clone()),
        };
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let mut qb = put(backend, stream, &q)?;
            let mut kb = put(backend, stream, &k)?;
            timed(ms, stream, |s| {
                s.rope(&mut qb, &mut kb, &positions, &params)
            })?;
            let mut out = get(stream, &qb, q.len())?;
            out.extend(get(stream, &kb, k.len())?);
            Ok(out)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // Two products and one sum: gamma(2) of the absolute terms; untouched dims are exact.
        let tol = gamma(2) + U;
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn glu(&mut self, count: usize, gelu: bool) -> Result<Outcome, BackendError> {
        let g = self.rng.vector(count, 4.0);
        let u = self.rng.vector(count, 2.0);
        let mut want = Vec::with_capacity(count);
        let mut scale = Vec::with_capacity(count);
        for (&g, &u) in g.iter().zip(&u) {
            let (g, u) = (f64::from(g), f64::from(u));
            if gelu {
                let t = f64::from(0.797_884_6f32) * (g + f64::from(0.044_715f32) * g * g * g);
                want.push(0.5 * g * (1.0 + t.tanh()) * u);
                scale.push((g * u).abs());
            } else {
                let v = g / (1.0 + (-g).exp()) * u;
                want.push(v);
                scale.push(v.abs());
            }
        }
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let gb = put(backend, stream, &g)?;
            let ub = put(backend, stream, &u)?;
            let mut out = backend.allocate_buffer(count * 4)?;
            timed(ms, stream, |s| {
                if gelu {
                    s.geglu(&mut out, &gb, &ub)
                } else {
                    s.swiglu(&mut out, &gb, &ub)
                }
            })?;
            get(stream, &out, count)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let tol = if gelu {
            // Relative to |g u|: tanh is accurate to a few ULP of 1 and its argument (|t| <= 6)
            // carries about 4 roundings, each passed through tanh' <= 1.
            64.0 * U + 4.0 * 6.0 * U + 16.0 * U
        } else {
            // Relative to the result: exp is accurate to 3 + 2|x| ULP (|x| <= 4), division to
            // 2.5 ULP, plus one sum and one product.
            2.0 * (3.0 + 2.0 * 4.0) * U * 2.0 + 5.0 * U + 4.0 * U
        };
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn residual(&mut self, count: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(count, 1.0);
        let r = self.rng.vector(count, 1.0);
        let s = 0.5f32;
        let want: Vec<f64> = x
            .iter()
            .zip(&r)
            .map(|(&x, &r)| f64::from(x) + f64::from(r) * f64::from(s))
            .collect();
        let scale: Vec<f64> = x
            .iter()
            .zip(&r)
            .map(|(&x, &r)| f64::from(x).abs() + (f64::from(r) * f64::from(s)).abs())
            .collect();
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let mut xb = put(backend, stream, &x)?;
            let rb = put(backend, stream, &r)?;
            timed(ms, stream, |st| st.residual_add(&mut xb, &rb, s))?;
            get(stream, &xb, count)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // One product and one sum.
        let tol = gamma(2);
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn kv_write(
        &mut self,
        kind: i32,
        dim: usize,
        block_size: usize,
        rows: usize,
    ) -> Result<Outcome, BackendError> {
        let (layers, layer, kv_heads) = (3usize, 1usize, 2usize);
        let pool_blocks = 33usize;
        let slots_total = pool_blocks * block_size;
        let mut slots: Vec<usize> = Vec::new();
        while slots.len() < rows {
            let s = (self.rng.next() % slots_total as u64) as usize;
            if !slots.contains(&s) {
                slots.push(s);
            }
        }
        let kv = kv_heads * dim;
        let mut k = self.rng.vector(rows * kv, 2.0);
        let v = self.rng.vector(rows * kv, 2.0);
        // An all-zero group exercises the d == 0 branch of the q8 encoder.
        k[..dim.min(32)].fill(0.0);
        let words = kv_layer_words(kind, slots_total, kv_heads, dim);
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let cache = backend.allocate_kv_cache(
                layers,
                pool_blocks,
                block_size,
                kv_heads,
                dim,
                dim,
                kind,
            )?;
            let kb = put(backend, stream, &k)?;
            let vb = put(backend, stream, &v)?;
            timed(ms, stream, |s| {
                s.kv_cache_write(&cache, layer, &slots, &kb, &vb)
            })?;
            let mut out = Vec::new();
            for pool in [&cache.key_pool, &cache.value_pool] {
                let mut bytes = vec![0u8; layers * words * 2];
                stream.download(&mut bytes, pool)?;
                out.extend(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f32::from(u16::from_le_bytes(*c))),
                );
            }
            Ok(out)
        };
        let (device, cpu, ms) = self.both(&op)?;
        let group = kv_quant_group(dim);
        let evaluate = |pools: &[f32]| -> f64 {
            let all = words_of(pools);
            let (kw, vw) = all.split_at(layers * words);
            let mut err = 0.0f64;
            // where the largest error sits (pool, row, column, value found, value expected): named in the failure message
            let mut at = (0usize, 0usize, 0usize, 0.0f64, 0.0f64);
            for (pool_index, (pool, src)) in [(kw, &k), (vw, &v)].into_iter().enumerate() {
                let view = PoolView {
                    words: pool,
                    layer_words: words,
                    slots: slots_total,
                    kv,
                    group,
                    q8: kind == 2,
                    layout: None,
                };
                for l in 0..layers {
                    let written: &[usize] = if l == layer { &slots } else { &[] };
                    if !view.untouched_is_zero(l, written) {
                        return f64::INFINITY;
                    }
                }
                for (r, &slot) in slots.iter().enumerate() {
                    for c in 0..kv {
                        let x = f64::from(src[r * kv + c]);
                        let have = view.value(layer, slot, c);
                        let e = if kind == 2 {
                            // In units of the group's exact step amax / 127.
                            let g = c / group;
                            let amax = src[r * kv + g * group..r * kv + (g + 1) * group]
                                .iter()
                                .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
                            if amax == 0.0 {
                                have.abs() * 1e30
                            } else {
                                (have - x).abs() / (amax / 127.0)
                            }
                        } else {
                            (have - x).abs() / x.abs().max(1.0 / 16384.0)
                        };
                        if e.is_nan() {
                            return log_worst(WorstAt { err: f64::INFINITY, index: (pool_index * rows + r) * kv + c, have: have as f32, want: x, scale: 1.0, len: 2 * rows * kv, want_len: 2 * rows * kv });
                        }
                        if e > err {
                            err = e;
                            at = (pool_index, r, c, have, x);
                        }
                    }
                }
            }
            log_worst(WorstAt { err, index: (at.0 * rows + at.1) * kv + at.2, have: at.3 as f32, want: at.4, scale: 1.0, len: 2 * rows * kv, want_len: 2 * rows * kv })
        };
        // f16: either neighbour of x is a correct conversion, 2^-10 relative. q8: rounding to
        // the nearest step (0.5) plus the f16 scale (127 steps x 2^-10 = 0.124), plus one
        // step because WGSL division may move a value lying on a half step to the other side.
        let tol = if kind == 2 { 1.7 } else { 1.0 / 1024.0 };
        Ok(Outcome {
            device: evaluate(&device),
            cpu: evaluate(&cpu),
            tol,
            cpu_tol: tol,
            ms,
        })
    }

    fn batch(&mut self, case: &AttnCase) -> Batch {
        let blocks_needed: usize = case
            .sequences
            .iter()
            .map(|&n| n.div_ceil(case.block_size))
            .sum();
        assert!(
            blocks_needed <= case.pool_blocks,
            "attention case needs a larger pool"
        );
        // A random permutation of the pool hands out distinct blocks.
        let mut free: Vec<usize> = (0..case.pool_blocks).collect();
        for i in (1..free.len()).rev() {
            let j = (self.rng.next() % (i as u64 + 1)) as usize;
            free.swap(i, j);
        }
        let shared: Vec<i64> = (0..case.shared_blocks).map(|_| free.pop().unwrap_or(0) as i64).collect();
        let mut lengths = Vec::new();
        let mut tables = Vec::new();
        let mut cached = Vec::new();
        let mut visible = Vec::new();
        for (s, &n) in case.sequences.iter().enumerate() {
            let mut table = vec![-1i64; case.stride];
            for (i, entry) in table.iter_mut().take(n.div_ceil(case.block_size)).enumerate() {
                *entry = shared.get(i).copied().unwrap_or_else(|| free.pop().unwrap_or(0) as i64);
            }
            for p in 0..n {
                cached.push((
                    table[p / case.block_size] as usize * case.block_size + p % case.block_size,
                    s,
                    p,
                ));
            }
            match &case.visible {
                None => {
                    // Prefill rows: the last `case.prefill` positions of the sequence, causally.
                    for len in n + 1 - case.prefill.min(n)..=n {
                        lengths.push(len as i64);
                        tables.extend_from_slice(&table);
                    }
                }
                Some(Visible::Shared(shared)) => {
                    // Rows at the sequence end whose causal lengths still rise, but whose visible
                    // length is the shared block end (a diffusion block / an image span).
                    for len in n + 1 - case.prefill.min(n)..=n {
                        lengths.push(len as i64);
                        tables.extend_from_slice(&table);
                        visible.push((*shared).min(n) as i64);
                    }
                }
                Some(Visible::Joined { first, second_end }) => {
                    // Two blocks of this sequence in one call (the SDAR joined store shape):
                    // `prefill` rows attending `first`, then `prefill` rows attending `second_end`.
                    let rows = case.prefill.min(n);
                    for i in 0..rows {
                        lengths.push((n - rows + 1 + i) as i64);
                        tables.extend_from_slice(&table);
                        visible.push((*first).min(n) as i64);
                    }
                    for i in 0..rows {
                        lengths.push((n - rows + 1 + i) as i64);
                        tables.extend_from_slice(&table);
                        visible.push((*second_end).min(n) as i64);
                    }
                }
            }
        }
        Batch {
            lengths,
            tables,
            cached,
            visible,
        }
    }

    fn attention(&mut self, case: &AttnCase) -> Result<Outcome, BackendError> {
        let (dk, dv, heads, kv_heads) = (case.dk, case.dv, case.heads, case.kv_heads);
        let batch = self.batch(case);
        let rows = batch.lengths.len();
        let slots_total = case.pool_blocks * case.block_size;
        let cached = batch.cached.len();
        let k = self.rng.vector(cached * kv_heads * dk, 1.0);
        let v = self.rng.vector(cached * kv_heads * dv, 1.0);
        let q = self.rng.vector(rows * heads * dk, 1.0);
        let sinks = case.sinks.then(|| Arc::new(self.rng.vector(heads, 2.0)));
        let alibi = case.alibi.then(|| {
            Arc::new(
                (0..heads)
                    .map(|h| 0.5f32.powi(h as i32 + 1))
                    .collect::<Vec<_>>(),
            )
        });
        let params = AttentionParams {
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim: dk,
            value_dim: dv,
            stride: case.stride,
            block_size: case.block_size,
            scale: case.scale.unwrap_or(1.0 / (dk as f32).sqrt()),
            softcap: case.softcap,
            window: case.window,
            chunk: case.chunk,
            sinks: sinks.clone(),
            alibi_slopes: alibi.clone(),
        prefix_unresident: false,
        };
        let layers = 2usize;
        let layer = 1usize;
        let slot_list: Vec<usize> = batch.cached.iter().map(|c| c.0).collect();

        // Encode the cache once on the CPU backend; both backends attend over these bytes.
        let cpu_cache = self.cpu.allocate_kv_cache(
            layers,
            case.pool_blocks,
            case.block_size,
            kv_heads,
            dk,
            dv,
            case.kind,
        )?;
        {
            let mut s = self.cpu.create_stream()?;
            let kb = put(&self.cpu, s.as_mut(), &k)?;
            let vb = put(&self.cpu, s.as_mut(), &v)?;
            s.kv_cache_write(&cpu_cache, layer, &slot_list, &kb, &vb)?;
        }
        let mut pool_bytes = Vec::new();
        {
            let mut s = self.cpu.create_stream()?;
            for pool in [&cpu_cache.key_pool, &cpu_cache.value_pool] {
                let mut bytes = vec![0u8; pool.size];
                s.download(&mut bytes, pool)?;
                pool_bytes.push(bytes);
            }
        }
        let words: Vec<Vec<u16>> = pool_bytes
            .iter()
            .map(|b| {
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect()
            })
            .collect();
        let key_view = PoolView {
            words: &words[0],
            layer_words: cpu_cache.words_per_layer_k,
            slots: slots_total,
            kv: kv_heads * dk,
            group: kv_quant_group(dk),
            q8: case.kind == 2,
            layout: layout_of(case.kind, true, slots_total, kv_heads, dk),
        };
        let value_view = PoolView {
            words: &words[1],
            layer_words: cpu_cache.words_per_layer_v,
            slots: slots_total,
            kv: kv_heads * dv,
            group: kv_quant_group(dv),
            q8: case.kind == 2,
            layout: layout_of(case.kind, false, slots_total, kv_heads, dv),
        };

        // f64 reference with the error budget of every output element (see `tol` below).
        let group = heads / kv_heads;
        let mut want = vec![0.0f64; rows * heads * dv];
        let mut scale = vec![0.0f64; rows * heads * dv];
        let (mut tol, mut cpu_tol) = (0.0f64, 0.0f64);
        let tiled = params.window.is_none()
            && params.chunk.is_none()
            && params.softcap.is_none()
            && sinks.is_none()
            && alibi.is_none()
            && case.scale.is_none()
            && dk == dv
            && dk.is_multiple_of(32)
            && dk <= 256
            && group <= 16;
        let sp = f64::from(params.scale);
        for r in 0..rows {
            let n = batch.visible.get(r).copied().unwrap_or(batch.lengths[r]) as usize;
            let start = match (params.chunk, params.window) {
                (Some(c), _) => (n - 1) / c * c,
                (None, Some(w)) => n.saturating_sub(w),
                (None, None) => 0,
            };
            let table = &batch.tables[r * case.stride..(r + 1) * case.stride];
            let slot_of = |p: usize| {
                table[p / case.block_size] as usize * case.block_size + p % case.block_size
            };
            for h in 0..heads {
                let kh = h / group;
                let query = &q[(r * heads + h) * dk..(r * heads + h + 1) * dk];
                let q_amax = query.iter().fold(0.0f64, |m, &x| m.max(f64::from(x).abs()));
                let mut scores = Vec::with_capacity(n - start);
                let (mut ds, mut ds_q8) = (0.0f64, 0.0f64);
                for p in start..n {
                    let slot = slot_of(p);
                    let (mut dot, mut mag, mut kabs) = (0.0f64, 0.0f64, 0.0f64);
                    for (d, &qv) in query.iter().enumerate() {
                        let kv = key_view.value(layer, slot, kh * dk + d);
                        dot += f64::from(qv) * kv;
                        mag += (f64::from(qv) * kv).abs();
                        kabs += kv.abs();
                    }
                    let mut s = dot * sp;
                    let mut bound = gamma(dk + 2) * mag * sp.abs();
                    if let Some(slopes) = &alibi {
                        let term = f64::from(slopes[h]) * (p as f64 - (n - 1) as f64);
                        s += term;
                        bound += 4.0 * U * (term.abs() + s.abs());
                    }
                    if let Some(cap) = params.softcap {
                        let cap = f64::from(cap);
                        s = cap * (s / cap).tanh();
                        bound += 16.0 * U * cap;
                    }
                    ds = ds.max(bound);
                    // The tiled CPU kernel scores Q8 caches with Q8-packed queries: each query
                    // value moves by at most 0.6 of its group's step (rounding plus f16 scale).
                    ds_q8 = ds_q8.max(sp * kabs * 0.6 * q_amax / 127.0);
                    scores.push(s);
                }
                let sink = sinks.as_ref().map(|s| f64::from(s[h]));
                let max = scores
                    .iter()
                    .copied()
                    .fold(sink.unwrap_or(f64::NEG_INFINITY), f64::max);
                let mut total = sink.map_or(0.0, |s| (s - max).exp());
                let weights: Vec<f64> = scores.iter().map(|&s| (s - max).exp()).collect();
                total += weights.iter().sum::<f64>();
                let mut v_peak = vec![0.0f64; dv];
                for (i, &w) in weights.iter().enumerate() {
                    let slot = slot_of(start + i);
                    for (d, peak) in v_peak.iter_mut().enumerate() {
                        let x = value_view.value(layer, slot, kh * dv + d);
                        want[(r * heads + h) * dv + d] += w / total * x;
                        *peak = peak.max(x.abs());
                    }
                }
                // |error| <= max|v| * (2 * score error + roundings of the softmax sum, the
                // weighted sum and the online rescaling (gamma(2n)), exp (3 + 2|x| ULP, at most
                // ~8 units after weighting) and the final division).
                let count = n - start;
                let budget = 2.0 * ds + gamma(2 * count + dk) + 32.0 * U;
                tol = tol.max(budget);
                cpu_tol = cpu_tol.max(
                    budget
                        + if tiled && case.kind == 2 {
                            2.0 * ds_q8
                        } else {
                            0.0
                        },
                );
                for (d, &peak) in v_peak.iter().enumerate() {
                    scale[(r * heads + h) * dv + d] = peak;
                }
            }
        }
        if tiled {
            // The tiled CPU kernel (polynomial exp, Q8 query packing) is held to the contract
            // `selftest-cpu` checks: 1e-4 of the sum of absolute terms, here at most max|v|.
            cpu_tol = cpu_tol.max(1e-4);
        }
        if self.fast {
            tol = tol.max(Self::FAST_TOL);
        }
        let op = |backend: &dyn Backend,
                  stream: &mut dyn Stream,
                  ms: &mut f64|
         -> Result<Vec<f32>, BackendError> {
            let cache = backend.allocate_kv_cache(
                layers,
                case.pool_blocks,
                case.block_size,
                kv_heads,
                dk,
                dv,
                case.kind,
            )?;
            for (mut pool, bytes) in [cache.key_pool.clone(), cache.value_pool.clone()]
                .into_iter()
                .zip(&pool_bytes)
            {
                // Device pools may be padded to whole 32-bit words.
                let mut padded = bytes.clone();
                padded.resize(pool.size.max(bytes.len()), 0);
                stream.upload(&mut pool, &padded)?;
            }
            let qb = put(backend, stream, &q)?;
            let mut out = backend.allocate_buffer(rows * heads * dv * 4)?;
            if case.step {
                stream.begin_step();
            }
            let run = timed(ms, stream, |s| {
                if batch.visible.is_empty() {
                    s.attention_paged(
                        &mut out,
                        &qb,
                        &cache,
                        &batch.tables,
                        &batch.lengths,
                        layer,
                        &params,
                    )
                } else {
                    s.attention_block(
                        &mut out,
                        &qb,
                        &cache,
                        &batch.tables,
                        &batch.lengths,
                        &batch.visible,
                        layer,
                        &params,
                    )
                }
            });
            if case.step {
                stream.end_step();
            }
            run?;
            get(stream, &out, rows * heads * dv)
        };
        let (device, cpu, ms) = self.both(&op)?;
        Ok(Outcome {
            device: worst(&device, &want, &scale),
            cpu: worst(&cpu, &want, &scale),
            tol,
            cpu_tol,
            ms,
        })
    }
}

/// Visible-length shape of an [`AttnCase`] (see `Stream::attention_block`).
#[derive(Clone)]
enum Visible {
    /// Every row of every sequence attends the first `n` keys (one diffusion block / image span).
    Shared(usize),
    /// Two blocks of one sequence in one call: the first block's rows attend the shared length,
    /// the second (joined store) block's rows attend their own ends.
    Joined { first: usize, second_end: usize },
}

/// One paged-attention configuration.
#[derive(Clone)]
struct AttnCase {
    kind: i32,
    dk: usize,
    dv: usize,
    heads: usize,
    kv_heads: usize,
    block_size: usize,
    stride: usize,
    pool_blocks: usize,
    /// Cached length of each sequence.
    sequences: Vec<usize>,
    /// Rows per sequence: 1 decodes the last position, more prefill the last positions.
    prefill: usize,
    window: Option<usize>,
    chunk: Option<usize>,
    softcap: Option<f32>,
    sinks: bool,
    alibi: bool,
    scale: Option<f32>,
    /// Leading blocks that all sequences share (a common prompt prefix in the prefix cache).
    shared_blocks: usize,
    /// Run the call inside a forward pass (`begin_step`), as the decoder does: the library then caches the block tables and groups the rows once.
    step: bool,
    /// Visible-length rows (see `Stream::attention_block`): when set, rows run through
    /// `attention_block` with these lengths instead of `attention_paged` with the causal ones.
    /// `Shared(n)` gives every row of a sequence the same visible length `n`; `Joined` runs two
    /// blocks of one sequence in a single call (the SDAR joined store pass shape).
    visible: Option<Visible>,
}

impl AttnCase {
    fn new(kind: i32, dk: usize, sequences: &[usize]) -> Self {
        Self {
            kind,
            dk,
            dv: dk,
            heads: 8,
            kv_heads: 2,
            block_size: 16,
            stride: 24,
            pool_blocks: 64,
            sequences: sequences.to_vec(),
            prefill: 1,
            window: None,
            chunk: None,
            softcap: None,
            sinks: false,
            alibi: false,
            scale: None,
            shared_blocks: 0,
            step: false,
            visible: None,
        }
    }

    fn describe(&self) -> String {
        let mut s = format!("{}/{} h d{}", self.heads, self.kv_heads, self.dk);
        if self.dv != self.dk {
            s += &format!("/{}", self.dv);
        }
        s += &format!(
            " {} {:?}",
            if self.prefill > 1 {
                format!("prefill{}", self.prefill)
            } else {
                "decode".into()
            },
            self.sequences
        );
        if self.block_size != 16 {
            s += &format!(" bs{}", self.block_size);
        }
        if let Some(Visible::Shared(n)) = &self.visible {
            s += &format!(" vis{n}");
        }
        if matches!(self.visible, Some(Visible::Joined { .. })) {
            s += " vis-joined";
        }
        if let Some(w) = self.window {
            s += &format!(" win{w}");
        }
        if let Some(c) = self.chunk {
            s += &format!(" chunk{c}");
        }
        if self.softcap.is_some() {
            s += " cap";
        }
        if self.sinks {
            s += " sinks";
        }
        if self.alibi {
            s += " alibi";
        }
        if self.scale.is_some() {
            s += " scale";
        }
        if self.shared_blocks > 0 {
            s += &format!(" shared{}", self.shared_blocks);
        }
        if self.step {
            s += " step";
        }
        s
    }
}

/// Runs of 16 or more rows (a prompt of 16 tokens or more) over head widths that the tensor-core prompt kernel and the decode kernels
/// decline (16 and 80, the groups of 2 query heads per KV head), with and without the step cache of a forward pass: the general kernel has to
/// take them. On CUDA and HIP this failed with an empty driver error inside a forward pass; only the fast pass runs these cases (the exact
/// math skips the tensor-core branch).
fn long_prompt_cases(kind: i32) -> Vec<AttnCase> {
    let mut cases = Vec::new();
    for step in [false, true] {
        cases.push(AttnCase {
            prefill: 16,
            step,
            heads: 4,
            ..AttnCase::new(kind, 16, &[40])
        });
        cases.push(AttnCase {
            prefill: 24,
            step,
            ..AttnCase::new(kind, 16, &[40, 30])
        });
        cases.push(AttnCase {
            block_size: 5,
            stride: 16,
            pool_blocks: 33,
            prefill: 18,
            step,
            ..AttnCase::new(kind, 80, &[61, 23])
        });
        cases.push(AttnCase {
            prefill: 20,
            step,
            ..AttnCase::new(kind, 32, &[50])
        });
    }
    cases
}

fn attention_cases() -> Vec<AttnCase> {
    let mut cases = Vec::new();
    for kind in [1, 2] {
        // Decode with batches of 1, 2 and 5 over head widths 32/64/128 (tiled on the CPU)
        // and 16/80 (scalar on the CPU).
        cases.push(AttnCase::new(kind, 64, &[37]));
        cases.push(AttnCase::new(kind, 64, &[1, 64]));
        cases.push(AttnCase::new(kind, 128, &[1, 17, 33, 64, 100]));
        cases.push(AttnCase::new(kind, 32, &[5, 16, 31, 48, 90]));
        cases.push(AttnCase::new(kind, 16, &[3, 40]));
        // Head width 80 with block size 5: q8 layers start on odd 16-bit words.
        cases.push(AttnCase {
            block_size: 5,
            stride: 16,
            pool_blocks: 33,
            ..AttnCase::new(kind, 80, &[23, 61])
        });
        // Several 64-key tiles.
        cases.push(AttnCase::new(kind, 64, &[300]));
        // Prefill: causal rows of one and of two sequences.
        cases.push(AttnCase {
            prefill: 13,
            ..AttnCase::new(kind, 64, &[40])
        });
        cases.push(AttnCase {
            prefill: 5,
            ..AttnCase::new(kind, 128, &[20, 50])
        });
        // Options the decoder passes per model.
        cases.push(AttnCase {
            window: Some(24),
            ..AttnCase::new(kind, 64, &[100, 10])
        });
        cases.push(AttnCase {
            chunk: Some(32),
            prefill: 2,
            ..AttnCase::new(kind, 64, &[70, 31])
        });
        cases.push(AttnCase {
            softcap: Some(5.0),
            scale: Some(0.5),
            ..AttnCase::new(kind, 64, &[50])
        });
        cases.push(AttnCase {
            sinks: true,
            ..AttnCase::new(kind, 64, &[45, 2])
        });
        cases.push(AttnCase {
            alibi: true,
            heads: 4,
            kv_heads: 4,
            ..AttnCase::new(kind, 32, &[60])
        });
        cases.push(AttnCase {
            dv: 32,
            ..AttnCase::new(kind, 64, &[33, 9])
        });
        // Visible lengths through attention_block: rows of one sequence share one visible length
        // (a diffusion block, and the Gemma 3 / PaliGemma image span backwards), plus a joined
        // two-block call. Every backend runs these against the CPU and the f64 reference.
        cases.push(AttnCase {
            prefill: 4,
            visible: Some(Visible::Shared(64)),
            ..AttnCase::new(kind, 64, &[64])
        });
        cases.push(AttnCase {
            prefill: 4,
            visible: Some(Visible::Shared(40)),
            ..AttnCase::new(kind, 128, &[100, 55])
        });
        cases.push(AttnCase {
            prefill: 4,
            visible: Some(Visible::Joined { first: 64, second_end: 68 }),
            ..AttnCase::new(kind, 64, &[68])
        });
    }
    // Wider than the WGSL kernel: host fallback.
    cases.push(AttnCase {
        heads: 2,
        kv_heads: 1,
        ..AttnCase::new(1, 576, &[20])
    });
    cases
}


/// Checks of the kernels of the less common architectures: LayerNorm, the activations beyond SiLU, clamping, the MLA data movement
/// and the Mamba-2 layer (arch_ops.cu, mla.cu, mamba2.cu), against straightforward host references.
impl Tester<'_> {
    fn arch_cases(&mut self) {
        let ops = self.device.create_stream().map(|s| s.supports_arch_ops()).unwrap_or(false);
        if !ops {
            self.record_skip("arch ops", "LayerNorm, activations, clamp, MLA, Mamba, ShortConv", "supports_arch_ops is false");
            return;
        }
        for (rows, cols, bias) in [(3usize, 64usize, true), (5, 300, true), (2, 1536, false)] {
            let r = self.layer_norm_check(rows, cols, bias);
            self.record("layer_norm", &format!("{rows}x{cols}{}", if bias { " +bias" } else { "" }), r);
        }
        for mode in 0..5 {
            let name = ["silu", "gelu tanh", "gelu erf", "relu", "relu squared"][mode as usize];
            let r = self.activation_check(mode, 2049);
            self.record("activation", name, r);
        }
        let r = self.softplus_check();
        self.record("softplus_gate", "2001 values beta 0.693", r);
        let r = self.clamp_check();
        self.record("clamp", "1001 values limit 0.7", r);
        let heads_ok = self.device.create_stream().map(|s| s.supports_head_gate()).unwrap_or(false);
        if heads_ok {
            for (rows, heads, dv, beta) in [(1usize, 4usize, 16usize, None), (3, 8, 24, None), (5, 6, 20, Some(std::f32::consts::LN_2))] {
                let r = self.head_gate_check(rows, heads, dv, beta);
                let kind = if beta.is_some() { "softplus" } else { "sigmoid" };
                self.record("head_gate", &format!("{kind} {rows} rows x {heads} heads x {dv}"), r);
            }
            let r = self.scale_check();
            self.record("scale", "1001 values factor 0.37", r);
        } else {
            self.record_skip("head_gate", "per-head attention gate, value scale", "supports_head_gate is false");
        }
        if self.device.create_stream().map(|s| s.supports_logit_cap()).unwrap_or(false) {
            for (scale, cap) in [(1.0f32, Some(30.0f32)), (0.0625, Some(30.0)), (0.5, None)] {
                let r = self.logit_cap_check(scale, cap);
                self.record("logit_cap", &format!("4097 values scale {scale} cap {cap:?}"), r);
            }
        } else {
            self.record_skip("logit_cap", "final-logit scale and soft cap", "supports_logit_cap is false");
        }
        if self.device.create_stream().map(|s| s.supports_xielu()).unwrap_or(false) {
            for params in [[0.8f32, 0.8, 0.5, -1e-6], [1.3, 0.4, -0.2, 0.01]] {
                let r = self.xielu_check(params);
                self.record("xielu", &format!("4097 values {params:?}"), r);
            }
        } else {
            self.record_skip("xielu", "xIELU activation", "supports_xielu is false");
        }
        if self.device.create_stream().map(|s| s.supports_take_columns()).unwrap_or(false) {
            let r = self.take_columns_check();
            self.record("take_columns", "5 rows, 8 of 336 columns from 104", r);
        } else {
            self.record_skip("take_columns", "column block of wider rows", "supports_take_columns is false");
        }
        for (heads, nope, rope, value, kv_lora, rows) in [(3usize, 5usize, 4usize, 6usize, 7usize, 5usize), (16, 128, 64, 128, 512, 3)] {
            let r = self.mla_check(heads, nope, rope, value, kv_lora, rows);
            self.record("mla_assemble", &format!("{heads} heads {nope}+{rope}/{value} latent {kv_lora}"), r);
        }
        for (inner, state, rank, eps) in [(96usize, 16usize, 6usize, None), (200, 16, 8, Some(1e-5f32)), (128, 32, 4, None)] {
            let shape = Mamba1Shape { inner, state, rank, conv_kernel: 4, bc_rms_eps: eps };
            match self.device.create_stream() {
                Ok(st) if st.supports_mamba1(&shape) => {}
                _ => continue,
            }
            let r = self.mamba1_check(&shape);
            self.record("mamba1", &format!("inner {inner} state {state} rank {rank}{}", if eps.is_some() { " +bc norm" } else { "" }), r);
        }
        for (heads, kv_heads, hd, k0, k1) in [(4usize, 2usize, 16usize, 2usize, 2usize), (8, 2, 32, 3, 2), (6, 3, 24, 2, 3)] {
            let shape = ZayaShape { heads, kv_heads, head_dim: hd, k0, k1 };
            match self.device.create_stream() {
                Ok(st) if st.supports_zaya(&shape) => {}
                _ => continue,
            }
            let r = self.zaya_check(&shape);
            self.record("zaya_cca", &format!("{heads} heads, {kv_heads} key heads of {hd}, kernels {k0}/{k1}"), r);
        }
        if self.device.create_stream().map(|st| st.supports_diff_attn()).unwrap_or(false) {
            for (rows, heads, kv_heads, d) in [(3usize, 4usize, 2usize, 16usize), (5, 8, 4, 40)] {
                let r = self.diff_attn_check(rows, heads, kv_heads, d);
                self.record("diff_attn", &format!("{rows} rows, {heads} heads, {kv_heads} key heads of {d}"), r);
            }
        } else {
            self.record_skip("diff_attn", "differential attention value expansion and head mix", "supports_diff_attn is false");
        }
        if self.device.create_stream().map(|st| st.supports_arch_ops()).unwrap_or(false) {
            for (rows, cols, gs) in [(3usize, 64usize, 1.0f32), (2, 160, 1.0), (4, 96, 37.0)].into_iter().filter(|_| self.device.create_stream().is_ok_and(|s| s.supports_nvfp4_act_quant())) {
                let r = self.nvfp4_act_quant_check(rows, cols, gs);
                self.record("nvfp4_act_quant", &format!("{rows} rows of {cols}, factor {gs}"), r);
            }
            for (rows, hidden, nb) in [(3usize, 64usize, 0usize), (4, 300, 2), (2, 96, 5)] {
                let r = self.attn_res_check(rows, hidden, nb);
                self.record("attn_res", &format!("{rows} rows, hidden {hidden}, {nb} blocks"), r);
            }
            for (rows, kv_heads, top_k, d) in [(3usize, 2usize, 2usize, 16usize), (5, 4, 3, 24)] {
                let r = self.moa_permute_check(rows, kv_heads, top_k, d);
                self.record("moa_permute", &format!("{rows} rows, {kv_heads} key heads of {d}, {top_k} experts"), r);
            }
        }
        for (width, kernel, blocks) in [(64usize, 4usize, 2usize), (192, 4, 3), (300, 3, 2), (512, 2, 1)] {
            let shape = RgLruShape { width, kernel, blocks };
            match self.device.create_stream() {
                Ok(st) if st.supports_rglru(&shape) => {}
                _ => continue,
            }
            let r = self.rglru_check(&shape);
            self.record("rglru", &format!("width {width} kernel {kernel} blocks {blocks}"), r);
        }
        for (heads, dqk, dv) in [(2usize, 16usize, 32usize), (4, 64, 40), (3, 300, 130)] {
            let shape = XlstmShape { heads, dqk, dv, gate_cap: 15.0, eps: 1e-6, norm_eps: 1e-6 };
            match self.device.create_stream() {
                Ok(st) if st.supports_xlstm(&shape) => {}
                _ => continue,
            }
            let r = self.xlstm_check(&shape);
            self.record("xlstm", &format!("{heads} heads, query {dqk}, value {dv}"), r);
        }
        for (hidden, kernel) in [(64usize, 3usize), (200, 4), (1024, 3)] {
            if !self.device.create_stream().map(|st| st.supports_shortconv(hidden, kernel)).unwrap_or(false) {
                continue;
            }
            let r = self.shortconv_check(hidden, kernel);
            self.record("shortconv", &format!("{hidden} channels kernel {kernel}"), r);
        }
        for (inner, state, heads, groups, norm_groups, norm_mode) in [
            (128usize, 16usize, 4usize, 2usize, 2usize, 0u8),
            (256, 64, 8, 1, 1, 0),
            (512, 128, 8, 2, 2, 0),
            (192, 32, 3, 3, 1, 0),
            (128, 16, 4, 2, 2, 1),
            (256, 64, 8, 1, 1, 2),
            (192, 32, 3, 3, 3, 2),
        ] {
            let shape = MambaShape { inner, state, heads, groups, conv_kernel: 4, norm_groups, step_min: 0.0, eps: 1e-5, norm_mode };
            match self.device.create_stream() {
                Ok(st) if st.supports_mamba2(&shape) => {}
                _ => continue,
            }
            let r = self.mamba2_check(&shape);
            self.record("mamba2", &format!("inner {inner} state {state} {heads} heads {groups} groups, {norm_groups} norm groups{}", ["", ", no norm", ", norm before the gate"][usize::from(norm_mode)]), r);
        }
    }

    fn layer_norm_check(&mut self, rows: usize, cols: usize, bias: bool) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * cols, 3.0);
        let w: Vec<f32> = (0..cols).map(|_| 1.0 + 0.3 * self.rng.unit()).collect();
        let b: Vec<f32> = self.rng.vector(cols, 0.5);
        let eps = 1e-5f32;
        let mut want = vec![0.0f64; rows * cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
            let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / cols as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for c in 0..cols {
                want[r * cols + c] = (f64::from(row[c]) - mean) * inv * f64::from(w[c]) + if bias { f64::from(b[c]) } else { 0.0 };
            }
        }
        let mut stream = self.device.create_stream()?;
        let xb = put(self.device, stream.as_mut(), &x)?;
        let wb = put(self.device, stream.as_mut(), &w)?;
        let bb = put(self.device, stream.as_mut(), &b)?;
        let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * cols])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.layer_norm(&mut out, &xb, &wb, bias.then_some(&bb), eps))?;
        let have = get(stream.as_mut(), &out, rows * cols)?;
        let scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: 1e-4, cpu_tol: 1.0, ms })
    }

    fn activation_check(&mut self, mode: i32, n: usize) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(n, 4.0);
        let u = self.rng.vector(n, 2.0);
        let erf = |v: f64| {
            // Abramowitz-Stegun 7.1.26 is too coarse for 1e-5: series / continued fraction via the complementary function
            let t = 1.0 / (1.0 + 0.5 * v.abs());
            let tau = t
                * (-v * v - 1.265_512_23
                    + t * (1.000_023_68
                        + t * (0.374_091_96
                            + t * (0.096_784_18
                                + t * (-0.186_288_06
                                    + t * (0.278_868_07
                                        + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
                    .exp();
            if v >= 0.0 {
                1.0 - tau
            } else {
                tau - 1.0
            }
        };
        let act = |v: f64| match mode {
            0 => v / (1.0 + (-v).exp()),
            1 => 0.5 * v * (1.0 + (0.797_884_560_802_865_4 * (v + 0.044_715 * v * v * v)).tanh()),
            2 => 0.5 * v * (1.0 + erf(v * std::f64::consts::FRAC_1_SQRT_2)),
            3 => v.max(0.0),
            _ => v.max(0.0) * v.max(0.0),
        };
        let want: Vec<f64> = x.iter().map(|&v| act(f64::from(v))).collect();
        let want_glu: Vec<f64> = x.iter().zip(&u).map(|(&v, &g)| act(f64::from(v)) * f64::from(g)).collect();
        let mut stream = self.device.create_stream()?;
        let xb = put(self.device, stream.as_mut(), &x)?;
        let ub = put(self.device, stream.as_mut(), &u)?;
        let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; n])?;
        let mut out2 = put(self.device, stream.as_mut(), &vec![f32::NAN; n])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| {
            s.activation(&mut out, &xb, mode)?;
            s.activation_glu(&mut out2, &xb, &ub, mode)
        })?;
        let have = get(stream.as_mut(), &out, n)?;
        let have2 = get(stream.as_mut(), &out2, n)?;
        let scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        let scale2: Vec<f64> = want_glu.iter().map(|v| v.abs().max(1.0)).collect();
        // erf of the reference is a 1.2e-7 fit; tanh/exp of the device are a few ulp
        let err = worst(&have, &want, &scale).max(worst(&have2, &want_glu, &scale2));
        // the tanh form of GELU cancels in 1 + tanh(x) for negative x: a few ulp of the large intermediate
        Ok(Outcome { device: err, cpu: 0.0, tol: if mode == 1 { 3e-5 } else { 5e-6 }, cpu_tol: 1.0, ms })
    }

    fn softplus_check(&mut self) -> Result<Outcome, BackendError> {
        let beta = std::f32::consts::LN_2;
        let x = self.rng.vector(2001, 2.0);
        let g = self.rng.vector(2001, 40.0);
        let want: Vec<f64> = x
            .iter()
            .zip(&g)
            .map(|(&v, &gate)| {
                let scaled = f64::from(beta) * f64::from(gate);
                f64::from(v) * if scaled > 20.0 { f64::from(gate) } else { scaled.exp().ln_1p() / f64::from(beta) }
            })
            .collect();
        let mut stream = self.device.create_stream()?;
        let mut buf = put(self.device, stream.as_mut(), &x)?;
        let gate = put(self.device, stream.as_mut(), &g)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.softplus_gate_mul(&mut buf, &gate, beta))?;
        let have = get(stream.as_mut(), &buf, x.len())?;
        let scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: 2e-6, cpu_tol: 1.0, ms })
    }

    /// `x[r][h][d] *= act(gate[r][h])`: the per-head attention output gate (Laguna, Step-3.5) against an f64 reference.
    fn head_gate_check(&mut self, rows: usize, heads: usize, dv: usize, beta: Option<f32>) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * heads * dv, 2.0);
        let g = self.rng.vector(rows * heads, 6.0);
        let want: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let gate = f64::from(g[i / dv]);
                let act = match beta {
                    None => 1.0 / (1.0 + (-gate).exp()),
                    Some(b) => {
                        let scaled = f64::from(b) * gate;
                        if scaled > 20.0 { gate } else { scaled.exp().ln_1p() / f64::from(b) }
                    }
                };
                f64::from(v) * act
            })
            .collect();
        let mut stream = self.device.create_stream()?;
        let mut buf = put(self.device, stream.as_mut(), &x)?;
        let gate = put(self.device, stream.as_mut(), &g)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.head_gate_mul(&mut buf, &gate, dv, beta))?;
        let have = get(stream.as_mut(), &buf, x.len())?;
        let scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        Ok(Outcome { device: worst(&have, &want, &scale), cpu: 0.0, tol: 2e-6, cpu_tol: 1.0, ms })
    }

    fn scale_check(&mut self) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(1001, 2.0);
        let want: Vec<f64> = x.iter().map(|&v| f64::from(v) * f64::from(0.37f32)).collect();
        let mut stream = self.device.create_stream()?;
        let mut buf = put(self.device, stream.as_mut(), &x)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.scale_inplace(&mut buf, 0.37))?;
        let have = get(stream.as_mut(), &buf, x.len())?;
        Ok(Outcome { device: worst(&have, &want, &vec![1.0; want.len()]), cpu: 0.0, tol: 1e-6, cpu_tol: 1.0, ms })
    }

    /// `logit_cap_inplace` against the host order of rust_decoder.rs: `v * scale`, then `cap * tanh(v / cap)`. The inputs reach +-80 so the cap
    /// bends them (Gemma 4: cap 30).
    /// `xielu` against the f64 formula of the host path.
    fn xielu_check(&mut self, params: [f32; 4]) -> Result<Outcome, BackendError> {
        let x: Vec<f32> = self.rng.vector(4097, 2.0).iter().map(|v| v * 2.0).collect();
        let [ap, an, beta, eps] = params.map(f64::from);
        let want: Vec<f64> = x
            .iter()
            .map(|&v| {
                let v = f64::from(v);
                if v > 0.0 { ap * v * v + beta * v } else { (v.min(eps).exp_m1() - v) * an + beta * v }
            })
            .collect();
        let mut stream = self.device.create_stream()?;
        let xb = put(self.device, stream.as_mut(), &x)?;
        let mut out = self.device.allocate_buffer(x.len() * 4)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.xielu(&mut out, &xb, params))?;
        let have = get(stream.as_mut(), &out, x.len())?;
        let rel: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        Ok(Outcome { device: worst(&have, &want, &rel), cpu: 0.0, tol: 4e-6, cpu_tol: 1.0, ms })
    }

    fn logit_cap_check(&mut self, scale: f32, cap: Option<f32>) -> Result<Outcome, BackendError> {
        let x: Vec<f32> = self.rng.vector(4097, 2.0).iter().map(|v| v * 40.0).collect();
        let want: Vec<f64> = x
            .iter()
            .map(|&v| {
                let s = f64::from(v * scale);
                match cap {
                    Some(c) => f64::from(c) * (s / f64::from(c)).tanh(),
                    None => s,
                }
            })
            .collect();
        let mut stream = self.device.create_stream()?;
        let mut buf = put(self.device, stream.as_mut(), &x)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.logit_cap_inplace(&mut buf, scale, cap))?;
        let have = get(stream.as_mut(), &buf, x.len())?;
        let rel: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
        Ok(Outcome { device: worst(&have, &want, &rel), cpu: 0.0, tol: 2e-6, cpu_tol: 1.0, ms })
    }

    /// `take_columns` (the slice of one layer from the Gemma per-layer inputs) against a plain copy on the host.
    fn take_columns_check(&mut self) -> Result<Outcome, BackendError> {
        let (rows, stride, col, width) = (5usize, 336usize, 104usize, 8usize);
        let x = self.rng.vector(rows * stride, 2.0);
        let want: Vec<f64> = (0..rows).flat_map(|r| x[r * stride + col..r * stride + col + width].iter().map(|&v| f64::from(v)).collect::<Vec<_>>()).collect();
        let mut stream = self.device.create_stream()?;
        let src = put(self.device, stream.as_mut(), &x)?;
        let mut dst = put(self.device, stream.as_mut(), &vec![0.0f32; rows * width])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.take_columns(&mut dst, &src, stride, col, rows, width))?;
        let have = get(stream.as_mut(), &dst, rows * width)?;
        Ok(Outcome { device: worst(&have, &want, &vec![1.0; want.len()]), cpu: 0.0, tol: 1e-12, cpu_tol: 1.0, ms })
    }

    fn clamp_check(&mut self) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(1001, 2.0);
        let want: Vec<f64> = x.iter().map(|&v| f64::from(v).clamp(-0.7, 0.7)).collect();
        let mut stream = self.device.create_stream()?;
        let mut buf = put(self.device, stream.as_mut(), &x)?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.clamp(&mut buf, 0.7))?;
        let have = get(stream.as_mut(), &buf, x.len())?;
        Ok(Outcome { device: worst(&have, &want, &vec![1.0; want.len()]), cpu: 0.0, tol: 1e-7, cpu_tol: 1.0, ms })
    }

    fn mla_check(&mut self, heads: usize, nope: usize, rope: usize, value: usize, kv_lora: usize, rows: usize) -> Result<Outcome, BackendError> {
        let dk = nope + rope;
        let width = kv_lora + rope;
        let q_full = self.rng.vector(rows * heads * dk, 1.0);
        let kv_a = self.rng.vector(rows * width, 1.0);
        let kv = self.rng.vector(rows * heads * (nope + value), 1.0);
        // reference: `mla_qkv` of the decoder
        let mut want_q = vec![0.0f64; rows * heads * dk];
        let mut want_k = vec![0.0f64; rows * heads * dk];
        let mut want_v = vec![0.0f64; rows * heads * value];
        let mut want_latent = vec![0.0f64; rows * kv_lora];
        for r in 0..rows {
            for c in 0..kv_lora {
                want_latent[r * kv_lora + c] = f64::from(kv_a[r * width + c]);
            }
            let pe = &kv_a[r * width + kv_lora..(r + 1) * width];
            for h in 0..heads {
                let at = r * heads + h;
                let source = &q_full[at * dk..(at + 1) * dk];
                for d in 0..rope {
                    want_q[at * dk + d] = f64::from(source[nope + d]);
                    want_k[at * dk + d] = f64::from(pe[d]);
                }
                for d in 0..nope {
                    want_q[at * dk + rope + d] = f64::from(source[d]);
                    want_k[at * dk + rope + d] = f64::from(kv[at * (nope + value) + d]);
                }
                for e in 0..value {
                    want_v[at * value + e] = f64::from(kv[at * (nope + value) + nope + e]);
                }
            }
        }
        let mut stream = self.device.create_stream()?;
        let qf = put(self.device, stream.as_mut(), &q_full)?;
        let ka = put(self.device, stream.as_mut(), &kv_a)?;
        let kvb = put(self.device, stream.as_mut(), &kv)?;
        let mut q = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * heads * dk])?;
        let mut k = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * heads * dk])?;
        let mut v = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * heads * value])?;
        let mut latent = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * kv_lora])?;
        let shape = MlaShape { heads, nope, rope, value, kv_lora };
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| {
            s.mla_latent(&mut latent, &ka, rows, kv_lora, width)?;
            s.mla_assemble(&mut q, &mut k, &mut v, &qf, &ka, &kvb, rows, &shape)
        })?;
        let one = |want: &[f64], have: Vec<f32>| worst(&have, want, &vec![1.0; want.len()]);
        let err = one(&want_q, get(stream.as_mut(), &q, want_q.len())?)
            .max(one(&want_k, get(stream.as_mut(), &k, want_k.len())?))
            .max(one(&want_v, get(stream.as_mut(), &v, want_v.len())?))
            .max(one(&want_latent, get(stream.as_mut(), &latent, want_latent.len())?));
        Ok(Outcome { device: err, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms })
    }

    /// Mamba-2 layer: prefill runs of several lengths (shorter than the convolution history too), decode steps of three sequences
    /// in one batch and mixed batches, against a transcription of `mamba_forward` (rust_decoder.rs).
    fn mamba2_check(&mut self, shape: &MambaShape) -> Result<Outcome, BackendError> {
        let (inner, state, heads, groups, ksz) = (shape.inner, shape.state, shape.heads, shape.groups, shape.conv_kernel);
        let conv_dim = shape.conv_dim();
        let head_dim = inner / heads;
        let per_group = heads / groups;
        let width = inner + conv_dim + heads;
        let conv = self.rng.vector(conv_dim * ksz, 0.6);
        let conv_bias = self.rng.vector(conv_dim, 0.3);
        let dt_bias = self.rng.vector(heads, 1.0);
        let decay: Vec<f32> = (0..heads).map(|_| -(0.2 + self.rng.unit().abs() * 2.0)).collect();
        let skip = self.rng.vector(heads, 1.0);
        let norm: Vec<f32> = (0..inner).map(|_| 1.0 + 0.25 * self.rng.unit()).collect();
        let calls: [&[(usize, usize)]; 10] = [
            &[(0, 37), (1, 5), (2, 2)],
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 20), (1, 1)],
            &[(2, 6), (0, 1), (1, 3)],
            &[(1, 1), (0, 1), (2, 1)],
            &[(0, 150), (1, 64), (2, 3)],
            &[(1, 65), (2, 130)],
            &[(0, 1), (2, 64), (1, 1)],
            &[(0, 70), (1, 2), (2, 1)],
        ];
        let mut stream = self.device.create_stream()?;
        let conv_buf = put(self.device, stream.as_mut(), &conv)?;
        let bias_buf = put(self.device, stream.as_mut(), &conv_bias)?;
        let dt_buf = put(self.device, stream.as_mut(), &dt_bias)?;
        let decay_buf = put(self.device, stream.as_mut(), &decay)?;
        let skip_buf = put(self.device, stream.as_mut(), &skip)?;
        let norm_buf = put(self.device, stream.as_mut(), &norm)?;
        let weights = MambaWeights {
            conv: &conv_buf,
            conv_bias: Some(&bias_buf),
            dt_bias: &dt_buf,
            decay: &decay_buf,
            skip: &skip_buf,
            norm: &norm_buf,
        };
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3)
            .map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes()))
            .collect::<Result<_, _>>()?;
        let mut hist = vec![vec![0.0f32; conv_dim * (ksz - 1)]; 3];
        let mut rec = vec![vec![0.0f32; heads * head_dim * state]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let proj = self.rng.vector(rows * width, 1.5);
            let mut want = vec![0.0f32; rows * inner];
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, n) in call {
                for t in 0..n {
                    let row = &proj[(first + t) * width..(first + t + 1) * width];
                    let (gate, rest) = row.split_at(inner);
                    let (xbc, dt_raw) = rest.split_at(conv_dim);
                    let mut mixed = vec![0.0f32; conv_dim];
                    for (c, m) in mixed.iter_mut().enumerate() {
                        let w = &conv[c * ksz..(c + 1) * ksz];
                        let h = &mut hist[seq][c * (ksz - 1)..(c + 1) * (ksz - 1)];
                        let mut acc = w[ksz - 1] * xbc[c] + conv_bias[c];
                        for (wi, hi) in w.iter().zip(h.iter()) {
                            acc += wi * hi;
                        }
                        h.copy_within(1.., 0);
                        h[ksz - 2] = xbc[c];
                        *m = acc / (1.0 + (-acc).exp());
                    }
                    let (xs, bc) = mixed.split_at(inner);
                    let (b_all, c_all) = bc.split_at(groups * state);
                    let y_row = &mut want[(first + t) * inner..(first + t + 1) * inner];
                    for h in 0..heads {
                        let raw = dt_raw[h] + dt_bias[h];
                        let dt = (if raw > 20.0 { raw } else { raw.exp().ln_1p() }).max(shape.step_min);
                        let da = (dt * decay[h]).exp();
                        let g = h / per_group;
                        let b = &b_all[g * state..(g + 1) * state];
                        let c = &c_all[g * state..(g + 1) * state];
                        for p in 0..head_dim {
                            let xp = xs[h * head_dim + p];
                            let cell = &mut rec[seq][(h * head_dim + p) * state..(h * head_dim + p + 1) * state];
                            let mut acc = 0.0f32;
                            for nn in 0..state {
                                cell[nn] = cell[nn] * da + dt * xp * b[nn];
                                acc += cell[nn] * c[nn];
                            }
                            y_row[h * head_dim + p] = acc + skip[h] * xp;
                        }
                    }
                    let silu = |g: f32| g / (1.0 + (-g).exp());
                    if shape.norm_mode != 2 {
                        for (v, g) in y_row.iter_mut().zip(gate) {
                            *v *= silu(*g);
                        }
                    }
                    let size = inner / shape.norm_groups;
                    if shape.norm_mode != 1 {
                        for (chunk, weight) in y_row.chunks_mut(size).zip(norm.chunks(size)) {
                            let inv = (chunk.iter().map(|v| v * v).sum::<f32>() / size as f32 + shape.eps).sqrt().recip();
                            for (v, w) in chunk.iter_mut().zip(weight) {
                                *v *= inv * w;
                            }
                        }
                    }
                    if shape.norm_mode == 2 {
                        for (v, g) in y_row.iter_mut().zip(gate) {
                            *v *= silu(*g);
                        }
                    }
                }
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: n, reset: !started[seq] });
                started[seq] = true;
                first += n;
            }
            let proj_buf = put(self.device, stream.as_mut(), &proj)?;
            let mut mixed = self.device.allocate_buffer(rows * conv_dim * 4)?;
            let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * inner])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| s.mamba2_layer(shape, &weights, &runs, offset, &proj_buf, &mut mixed, &mut out))?;
            total_ms += ms;
            let have = get(stream.as_mut(), &out, rows * inner)?;
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
            worst_err = worst_err.max(worst(&have, &want64, &scale));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }

    /// LFM2 short convolution against a transcription of `shortconv_forward` (rust_decoder.rs).
    fn shortconv_check(&mut self, hidden: usize, kernel: usize) -> Result<Outcome, BackendError> {
        let conv = self.rng.vector(hidden * kernel, 0.7);
        let bias = self.rng.vector(hidden, 0.3);
        let calls: [&[(usize, usize)]; 5] = [&[(0, 29), (1, 2), (2, 1)], &[(0, 1), (1, 1), (2, 1)], &[(0, 1), (1, 1), (2, 1)], &[(2, 9), (0, 1)], &[(1, 1), (0, 1), (2, 1)]];
        let mut stream = self.device.create_stream()?;
        let conv_buf = put(self.device, stream.as_mut(), &conv)?;
        let bias_buf = put(self.device, stream.as_mut(), &bias)?;
        let offset = 256;
        let states: Vec<DeviceBuffer> =
            (0..3).map(|_| self.device.allocate_buffer(offset + hidden * (kernel - 1) * 4)).collect::<Result<_, _>>()?;
        let mut hist = vec![vec![0.0f32; hidden * (kernel - 1)]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let proj = self.rng.vector(rows * 3 * hidden, 1.5);
            let mut want = vec![0.0f64; rows * hidden];
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, n) in call {
                for t in 0..n {
                    let row = &proj[(first + t) * 3 * hidden..(first + t + 1) * 3 * hidden];
                    let (b, rest) = row.split_at(hidden);
                    let (c, x) = rest.split_at(hidden);
                    for ch in 0..hidden {
                        let h = &mut hist[seq][ch * (kernel - 1)..(ch + 1) * (kernel - 1)];
                        let w = &conv[ch * kernel..(ch + 1) * kernel];
                        let cur = b[ch] * x[ch];
                        let mut value = bias[ch];
                        for (wi, hi) in w.iter().zip(h.iter()) {
                            value += wi * hi;
                        }
                        value += w[kernel - 1] * cur;
                        want[(first + t) * hidden + ch] = f64::from(c[ch] * value);
                        h.copy_within(1.., 0);
                        h[kernel - 2] = cur;
                    }
                }
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: n, reset: !started[seq] });
                started[seq] = true;
                first += n;
            }
            let proj_buf = put(self.device, stream.as_mut(), &proj)?;
            let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * hidden])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| {
                s.shortconv_layer(hidden, kernel, &conv_buf, Some(&bias_buf), &runs, offset, &proj_buf, &mut out)
            })?;
            total_ms += ms;
            let have = get(stream.as_mut(), &out, rows * hidden)?;
            let scale: Vec<f64> = want.iter().map(|v| v.abs().max(1.0)).collect();
            worst_err = worst_err.max(worst(&have, &want, &scale));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 1e-5, cpu_tol: 1.0, ms: total_ms })
    }

    /// ZAYA's convolutional attention against a transcription of `cca_forward`: several sequences over several calls.
    fn zaya_check(&mut self, shape: &ZayaShape) -> Result<Outcome, BackendError> {
        let (heads, kv_heads, hd, k0, k1) = (shape.heads, shape.kv_heads, shape.head_dim, shape.k0, shape.k1);
        let c_total = shape.channels();
        let history = shape.history();
        let groups = heads / kv_heads;
        let half = shape.value_width() / 2;
        let dw = self.rng.vector(c_total * k0, 0.5);
        let dwb = self.rng.vector(c_total, 0.3);
        let gw = self.rng.vector(c_total * hd * k1, 0.5 / ((hd * k1) as f32).sqrt());
        let gb = self.rng.vector(c_total, 0.3);
        let temp: Vec<f32> = self.rng.vector(kv_heads, 0.5).iter().map(|v| 1.0 + v).collect();
        let mut packed = Vec::new();
        for part in [&dw, &dwb, &gw, &gb, &temp] {
            packed.extend_from_slice(part);
        }
        let calls: [&[(usize, usize)]; 4] = [&[(0, 9), (1, 3), (2, 1)], &[(0, 1), (1, 1), (2, 1)], &[(2, 5), (0, 2), (1, 1)], &[(1, 1), (0, 1), (2, 1)]];
        let mut stream = self.device.create_stream()?;
        let weights = put(self.device, stream.as_mut(), &packed)?;
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3).map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes())).collect::<Result<_, _>>()?;
        let mut hist = vec![vec![0.0f32; c_total * history]; 3];
        let mut delayed = vec![vec![0.0f32; half]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let q_in = self.rng.vector(rows * heads * hd, 1.0);
            let k_in = self.rng.vector(rows * kv_heads * hd, 1.0);
            let v_cur = self.rng.vector(rows * half, 1.0);
            let v_del = self.rng.vector(rows * half, 1.0);
            let (mut want_q, mut want_k, mut want_v) = (vec![0.0f32; rows * heads * hd], vec![0.0f32; rows * kv_heads * hd], vec![0.0f32; rows * 2 * half]);
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, cnt) in call {
                if !started[seq] {
                    hist[seq].iter_mut().for_each(|x| *x = 0.0);
                    delayed[seq].iter_mut().for_each(|x| *x = 0.0);
                }
                for t in 0..cnt {
                    let row = first + t;
                    let (qr, kr) = (&q_in[row * heads * hd..(row + 1) * heads * hd], &k_in[row * kv_heads * hd..(row + 1) * kv_heads * hd]);
                    let cur = |c: usize| if c < heads * hd { qr[c] } else { kr[c - heads * hd] };
                    let column = |h: &Vec<f32>, c: usize, pos: usize| if pos < history { h[c * history + pos] } else { cur(c) };
                    let mut mid = vec![0.0f32; c_total * k1];
                    for c in 0..c_total {
                        for j in 0..k1 {
                            let mut v = dwb[c];
                            for a in 0..k0 {
                                v += dw[c * k0 + a] * column(&hist[seq], c, j + a);
                            }
                            mid[c * k1 + j] = v;
                        }
                    }
                    let mut conv = vec![0.0f32; c_total];
                    for (c, out) in conv.iter_mut().enumerate() {
                        let group = c / hd;
                        let mut v = gb[c];
                        for ci in 0..hd {
                            for j in 0..k1 {
                                v += gw[(c * hd + ci) * k1 + j] * mid[(group * hd + ci) * k1 + j];
                            }
                        }
                        *out = v;
                    }
                    let mut query_res = vec![0.0f32; heads * hd];
                    for h in 0..heads {
                        for d in 0..hd {
                            query_res[h * hd + d] = (qr[h * hd + d] + kr[(h / groups) * hd + d]) * 0.5;
                        }
                    }
                    let mut q: Vec<f32> = (0..heads * hd).map(|i| conv[i] + query_res[i]).collect();
                    let mut k = vec![0.0f32; kv_heads * hd];
                    for g in 0..kv_heads {
                        for d in 0..hd {
                            let mean = (0..groups).map(|j| query_res[(g * groups + j) * hd + d]).sum::<f32>() / groups as f32;
                            k[g * hd + d] = conv[heads * hd + g * hd + d] + mean;
                        }
                    }
                    let target = (hd as f32).sqrt();
                    for head in q.chunks_exact_mut(hd) {
                        let norm = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(f32::EPSILON);
                        head.iter_mut().for_each(|v| *v *= target / norm);
                    }
                    for (g, head) in k.chunks_exact_mut(hd).enumerate() {
                        let norm = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(f32::EPSILON);
                        head.iter_mut().for_each(|v| *v *= target / norm * temp[g]);
                    }
                    want_q[row * heads * hd..(row + 1) * heads * hd].copy_from_slice(&q);
                    want_k[row * kv_heads * hd..(row + 1) * kv_heads * hd].copy_from_slice(&k);
                    want_v[row * 2 * half..row * 2 * half + half].copy_from_slice(&v_cur[row * half..(row + 1) * half]);
                    want_v[row * 2 * half + half..(row + 1) * 2 * half].copy_from_slice(&delayed[seq]);
                    delayed[seq].copy_from_slice(&v_del[row * half..(row + 1) * half]);
                    // the history keeps the last `history` columns including this token
                    let mut next = hist[seq].clone();
                    for c in 0..c_total {
                        for i in 0..history {
                            next[c * history + i] = column(&hist[seq], c, i + 1);
                        }
                    }
                    hist[seq] = next;
                }
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: cnt, reset: !started[seq] });
                started[seq] = true;
                first += cnt;
            }
            let (qb, kb, vc, vd) = (put(self.device, stream.as_mut(), &q_in)?, put(self.device, stream.as_mut(), &k_in)?, put(self.device, stream.as_mut(), &v_cur)?, put(self.device, stream.as_mut(), &v_del)?);
            let mut qo = put(self.device, stream.as_mut(), &vec![f32::NAN; want_q.len()])?;
            let mut ko = put(self.device, stream.as_mut(), &vec![f32::NAN; want_k.len()])?;
            let mut vo = put(self.device, stream.as_mut(), &vec![f32::NAN; want_v.len()])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| s.zaya_cca(shape, &weights, &runs, offset, &qb, &kb, &vc, &vd, &mut qo, &mut ko, &mut vo))?;
            total_ms += ms;
            let cmp = |have: Vec<f32>, want: &[f32]| {
                let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
                let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
                worst(&have, &want64, &scale)
            };
            worst_err = worst_err
                .max(cmp(get(stream.as_mut(), &qo, want_q.len())?, &want_q))
                .max(cmp(get(stream.as_mut(), &ko, want_k.len())?, &want_k))
                .max(cmp(get(stream.as_mut(), &vo, want_v.len())?, &want_v));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }

    /// The NVFP4 activation quantizer (the W4A4 emulation of backends without FP4 tensor cores) against the CPU simulation of the recipe.
    fn nvfp4_act_quant_check(&mut self, rows: usize, cols: usize, gs: f32) -> Result<Outcome, BackendError> {
        let mut stream = self.device.create_stream()?;
        let x = self.rng.vector(rows * cols, 3.0);
        let want: Vec<f64> = x.chunks(cols).flat_map(|row| nvfp4_activation_reference(row, gs)).collect();
        let xb = put(self.device, stream.as_mut(), &x)?;
        let mut ob = put(self.device, stream.as_mut(), &vec![f32::NAN; x.len()])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.nvfp4_act_quant(&mut ob, &xb, rows * cols, gs))?;
        let have = get(stream.as_mut(), &ob, x.len())?;
        // a value at a rounding boundary may take the neighbouring grid point on a device with a different division: count those instead of failing the case
        let off = have.iter().zip(&want).filter(|(h, w)| (f64::from(**h) - **w).abs() > 1e-4 * w.abs().max(1.0)).count();
        let err = off as f64 / x.len() as f64;
        Ok(Outcome { device: err, cpu: 0.0, tol: 0.01, cpu_tol: 1.0, ms })
    }

    /// Kimi K3's attention-residual mixture against `apply_attn_res` of the host decoder.
    fn attn_res_check(&mut self, rows: usize, hidden: usize, nb: usize) -> Result<Outcome, BackendError> {
        let mut stream = self.device.create_stream()?;
        let prefix = self.rng.vector(rows * hidden, 1.0);
        let blocks = self.rng.vector(nb * rows * hidden, 1.0);
        let score = self.rng.vector(hidden, 0.3);
        let eps = 1e-6f32;
        let mut want = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let cands: Vec<&[f32]> = (0..nb).map(|c| &blocks[(c * rows + r) * hidden..(c * rows + r + 1) * hidden]).chain(std::iter::once(&prefix[r * hidden..(r + 1) * hidden])).collect();
            let scores: Vec<f32> = cands
                .iter()
                .map(|v| {
                    let inv = (v.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + eps).sqrt().recip();
                    v.iter().zip(&score).map(|(x, s)| x * inv * s).sum()
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (c, e) in cands.iter().zip(&exps) {
                for (o, x) in want[r * hidden..(r + 1) * hidden].iter_mut().zip(*c) {
                    *o += e / sum * x;
                }
            }
        }
        let pb = put(self.device, stream.as_mut(), &prefix)?;
        let bb = put(self.device, stream.as_mut(), &if blocks.is_empty() { vec![0.0f32] } else { blocks.clone() })?;
        let sb = put(self.device, stream.as_mut(), &score)?;
        let mut ob = put(self.device, stream.as_mut(), &vec![f32::NAN; want.len()])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| s.attn_res_mix(&mut ob, &pb, &bb, &sb, rows, hidden, nb, eps))?;
        let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
        let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
        let err = worst(&get(stream.as_mut(), &ob, want.len())?, &want64, &scale);
        Ok(Outcome { device: err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms })
    }

    /// JetMoE's query permutation (and its inverse) against the index arithmetic of the host loop.
    fn moa_permute_check(&mut self, rows: usize, kv_heads: usize, top_k: usize, d: usize) -> Result<Outcome, BackendError> {
        let mut stream = self.device.create_stream()?;
        let n = rows * kv_heads * top_k * d;
        let src = self.rng.vector(n, 1.0);
        let mut want = vec![0.0f32; n];
        for r in 0..rows {
            for j in 0..top_k {
                for g in 0..kv_heads {
                    let from = ((r * top_k + j) * kv_heads + g) * d;
                    let to = ((r * kv_heads + g) * top_k + j) * d;
                    want[to..to + d].copy_from_slice(&src[from..from + d]);
                }
            }
        }
        let sb = put(self.device, stream.as_mut(), &src)?;
        let wb = put(self.device, stream.as_mut(), &want)?;
        let mut fwd = put(self.device, stream.as_mut(), &vec![f32::NAN; n])?;
        let mut back = put(self.device, stream.as_mut(), &vec![f32::NAN; n])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| {
            s.moa_permute(&mut fwd, &sb, rows, kv_heads, top_k, d, false)?;
            s.moa_permute(&mut back, &wb, rows, kv_heads, top_k, d, true)
        })?;
        let cmp = |have: Vec<f32>, want: &[f32]| {
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
            worst(&have, &want64, &scale)
        };
        let err = cmp(get(stream.as_mut(), &fwd, n)?, &want).max(cmp(get(stream.as_mut(), &back, n)?, &src));
        Ok(Outcome { device: err, cpu: 0.0, tol: 1e-6, cpu_tol: 1.0, ms })
    }

    /// DiffLlama's value expansion and head mix against their transcription in `rust_decoder.rs`.
    fn diff_attn_check(&mut self, rows: usize, heads: usize, kv_heads: usize, d: usize) -> Result<Outcome, BackendError> {
        let mut stream = self.device.create_stream()?;
        let v = self.rng.vector(rows * kv_heads * d, 1.0);
        let m = kv_heads / 2;
        let mut want_v = Vec::new();
        for row in v.chunks_exact(kv_heads * d) {
            for g in 0..kv_heads {
                want_v.extend_from_slice(&row[(g % m) * d..(g % m + 1) * d]);
                want_v.extend_from_slice(&row[(m + g % m) * d..(m + g % m + 1) * d]);
            }
        }
        let width = 2 * d;
        let attn = self.rng.vector(rows * heads * width, 1.0);
        let (lambda, scale, eps) = (0.37f32, 0.62f32, 1e-5f32);
        let half = heads / 2;
        let mut want_a = Vec::new();
        for row in attn.chunks_exact(heads * width) {
            for p in 0..half {
                let (a, b) = (&row[p * width..(p + 1) * width], &row[(p + half) * width..(p + half + 1) * width]);
                let z: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - lambda * y).collect();
                let inv = (z.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt().recip();
                want_a.extend(z.iter().map(|v| v * inv * scale));
            }
        }
        let vb = put(self.device, stream.as_mut(), &v)?;
        let ab = put(self.device, stream.as_mut(), &attn)?;
        let mut ve = put(self.device, stream.as_mut(), &vec![f32::NAN; want_v.len()])?;
        let mut ao = put(self.device, stream.as_mut(), &vec![f32::NAN; want_a.len()])?;
        let mut ms = 0.0;
        timed(&mut ms, stream.as_mut(), |s| {
            s.diff_expand_v(&mut ve, &vb, rows, kv_heads, d)?;
            s.diff_attn_mix(&mut ao, &ab, rows, heads, width, lambda, scale, eps)
        })?;
        let cmp = |have: Vec<f32>, want: &[f32]| {
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
            worst(&have, &want64, &scale)
        };
        let err = cmp(get(stream.as_mut(), &ve, want_v.len())?, &want_v).max(cmp(get(stream.as_mut(), &ao, want_a.len())?, &want_a));
        Ok(Outcome { device: err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms })
    }

    /// The RG-LRU kernel against a transcription of `rglru_forward` (convolution, block-diagonal gates, recurrence, GELU gate): several sequences over several calls.
    fn rglru_check(&mut self, shape: &RgLruShape) -> Result<Outcome, BackendError> {
        let (w, k, blocks) = (shape.width, shape.kernel, shape.blocks);
        let bw = shape.block_width();
        let conv = self.rng.vector(w * k, 0.6);
        let conv_bias = self.rng.vector(w, 0.3);
        let a_log = self.rng.vector(w, 1.0);
        let gate_len = blocks * bw * bw;
        let ig = self.rng.vector(gate_len, 0.5 / (bw as f32).sqrt());
        let ig_bias = self.rng.vector(w, 0.5);
        let rg = self.rng.vector(gate_len, 0.5 / (bw as f32).sqrt());
        let rg_bias = self.rng.vector(w, 0.5);
        let mut packed = Vec::new();
        for part in [&conv, &conv_bias, &a_log, &ig, &ig_bias, &rg, &rg_bias] {
            packed.extend_from_slice(part);
        }
        let calls: [&[(usize, usize)]; 4] = [&[(0, 17), (1, 3), (2, 1)], &[(0, 1), (1, 1), (2, 1)], &[(2, 5), (0, 2), (1, 1)], &[(1, 1), (0, 1), (2, 1)]];
        let mut stream = self.device.create_stream()?;
        let weights = put(self.device, stream.as_mut(), &packed)?;
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3).map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes())).collect::<Result<_, _>>()?;
        let mut hist = vec![vec![0.0f32; w * (k - 1)]; 3];
        let mut rec = vec![vec![0.0f32; w]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let xin = self.rng.vector(rows * w, 1.5);
            let gate_y = self.rng.vector(rows * w, 2.0);
            let mut want = vec![0.0f32; rows * w];
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, cnt) in call {
                if !started[seq] {
                    hist[seq].iter_mut().for_each(|x| *x = 0.0);
                    rec[seq].iter_mut().for_each(|x| *x = 0.0);
                }
                for t in 0..cnt {
                    let row = first + t;
                    let reset = !started[seq] && t == 0;
                    let x = &xin[row * w..(row + 1) * w];
                    let mut act = vec![0.0f32; w];
                    for c in 0..w {
                        let h = &mut hist[seq][c * (k - 1)..(c + 1) * (k - 1)];
                        let taps = &conv[c * k..(c + 1) * k];
                        let mut value = conv_bias[c];
                        for (tap, prev) in taps.iter().zip(h.iter()) {
                            value += tap * prev;
                        }
                        value += taps[k - 1] * x[c];
                        act[c] = value;
                        if k > 1 {
                            h.copy_within(1.., 0);
                            h[k - 2] = x[c];
                        }
                    }
                    for b in 0..blocks {
                        for j in 0..bw {
                            let (mut gi, mut gr) = (ig_bias[b * bw + j], rg_bias[b * bw + j]);
                            for kk in 0..bw {
                                gi += act[b * bw + kk] * ig[(b * bw + kk) * bw + j];
                                gr += act[b * bw + kk] * rg[(b * bw + kk) * bw + j];
                            }
                            let c = b * bw + j;
                            let (input_gate, recurrent_gate) = (1.0 / (1.0 + (-gi).exp()), 1.0 / (1.0 + (-gr).exp()));
                            let sp = if a_log[c] > 20.0 { a_log[c] } else { a_log[c].exp().ln_1p() };
                            let log_a = -8.0 * recurrent_gate * sp;
                            let mult = if reset { 1.0 } else { (1.0 - (2.0 * log_a).exp()).sqrt() };
                            let hn = if reset { 0.0 } else { log_a.exp() * rec[seq][c] } + act[c] * input_gate * mult;
                            rec[seq][c] = hn;
                            let gy = gate_y[row * w + c];
                            let ge = 0.5 * gy * (1.0 + (0.797_884_6 * (gy + 0.044_715 * gy * gy * gy)).tanh());
                            want[row * w + c] = ge * hn;
                        }
                    }
                }
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: cnt, reset: !started[seq] });
                started[seq] = true;
                first += cnt;
            }
            let (xb, gb) = (put(self.device, stream.as_mut(), &xin)?, put(self.device, stream.as_mut(), &gate_y)?);
            let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * w])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| s.rglru_cell(shape, &weights, &runs, offset, &xb, &gb, &mut out))?;
            total_ms += ms;
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
            worst_err = worst_err.max(worst(&get(stream.as_mut(), &out, rows * w)?, &want64, &scale));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }

    /// The mLSTM cell against a transcription of `xlstm_forward`: several sequences over several calls (a long run, single tokens, a run that
    /// continues the state of an earlier one).
    fn xlstm_check(&mut self, shape: &XlstmShape) -> Result<Outcome, BackendError> {
        let (heads, dqk, dv) = (shape.heads, shape.dqk, shape.dv);
        let norm_w = self.rng.vector(heads * dv, 1.0).iter().map(|v| 1.0 + 0.3 * v).collect::<Vec<f32>>();
        let calls: [&[(usize, usize)]; 4] = [&[(0, 17), (1, 3), (2, 1)], &[(0, 1), (1, 1), (2, 1)], &[(2, 5), (0, 2), (1, 1)], &[(1, 1), (0, 1), (2, 1)]];
        let mut stream = self.device.create_stream()?;
        let norm_buf = put(self.device, stream.as_mut(), &norm_w)?;
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3).map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes())).collect::<Result<_, _>>()?;
        let head_floats = shape.head_floats();
        let mut cells = vec![vec![0.0f32; heads * head_floats]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let q = self.rng.vector(rows * heads * dqk, 1.0);
            let k = self.rng.vector(rows * heads * dqk, 1.0);
            let v = self.rng.vector(rows * heads * dv, 1.0);
            let o = self.rng.vector(rows * heads * dv, 2.0);
            let ig: Vec<f32> = self.rng.vector(rows * heads, 25.0);
            let fg: Vec<f32> = self.rng.vector(rows * heads, 25.0);
            let mut want = vec![0.0f32; rows * heads * dv];
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, cnt) in call {
                if !started[seq] {
                    cells[seq].iter_mut().for_each(|x| *x = 0.0);
                }
                for t in 0..cnt {
                    let row = first + t;
                    for h in 0..heads {
                        let cap = |x: f32| shape.gate_cap * (x / shape.gate_cap).tanh();
                        let (i_pre, f_pre) = (cap(ig[row * heads + h]), cap(fg[row * heads + h]));
                        let st = &mut cells[seq][h * head_floats..(h + 1) * head_floats];
                        let (c, rest) = st.split_at_mut(dqk * dv);
                        let (n, mm) = rest.split_at_mut(dqk);
                        let log_f = -((-f_pre).max(0.0) + (-(f_pre.abs())).exp().ln_1p());
                        let m_new = (log_f + mm[0]).max(i_pre);
                        let (f_act, i_act) = ((log_f + mm[0] - m_new).exp(), (i_pre - m_new).exp());
                        let qh = &q[(row * heads + h) * dqk..(row * heads + h + 1) * dqk];
                        let kh = &k[(row * heads + h) * dqk..(row * heads + h + 1) * dqk];
                        let vh = &v[(row * heads + h) * dv..(row * heads + h + 1) * dv];
                        let scale = (dqk as f32).powf(-0.5);
                        let mut num = vec![0.0f32; dv];
                        let mut qn = 0.0f32;
                        for a in 0..dqk {
                            n[a] = f_act * n[a] + i_act * kh[a];
                            qn += qh[a] * scale * n[a];
                            for b in 0..dv {
                                c[a * dv + b] = f_act * c[a * dv + b] + i_act * kh[a] * vh[b];
                                num[b] += qh[a] * scale * c[a * dv + b];
                            }
                        }
                        mm[0] = m_new;
                        let denom = qn.abs().max((-m_new).exp()) + shape.eps;
                        let hv: Vec<f32> = num.iter().map(|x| x / denom).collect();
                        let mean = hv.iter().sum::<f32>() / dv as f32;
                        let var = hv.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / dv as f32;
                        let inv = (var + shape.norm_eps).sqrt().recip();
                        for b in 0..dv {
                            let gate = 1.0 / (1.0 + (-o[(row * heads + h) * dv + b]).exp());
                            want[(row * heads + h) * dv + b] = gate * (hv[b] - mean) * inv * norm_w[h * dv + b];
                        }
                    }
                }
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: cnt, reset: !started[seq] });
                started[seq] = true;
                first += cnt;
            }
            let (qb, kb, vb, ob, ib, fb) = (
                put(self.device, stream.as_mut(), &q)?,
                put(self.device, stream.as_mut(), &k)?,
                put(self.device, stream.as_mut(), &v)?,
                put(self.device, stream.as_mut(), &o)?,
                put(self.device, stream.as_mut(), &ig)?,
                put(self.device, stream.as_mut(), &fg)?,
            );
            let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * heads * dv])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| s.xlstm_cell(shape, &norm_buf, &runs, offset, &qb, &kb, &vb, &ob, &ib, &fb, &mut out))?;
            total_ms += ms;
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
            worst_err = worst_err.max(worst(&get(stream.as_mut(), &out, rows * heads * dv)?, &want64, &scale));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }

    /// Mamba-1 kernels (convolution, dt/B/C preparation, selective scan) against a transcription of `mamba1_forward`; the GEMMs of
    /// x_proj and dt_proj are replaced by random matrices of the same shape (`split_raw`, `dt`).
    fn mamba1_check(&mut self, shape: &Mamba1Shape) -> Result<Outcome, BackendError> {
        let (inner, n, rank, ksz) = (shape.inner, shape.state, shape.rank, shape.conv_kernel);
        let conv = self.rng.vector(inner * ksz, 0.6);
        let conv_bias = self.rng.vector(inner, 0.3);
        let decay: Vec<f32> = (0..inner * n).map(|_| -(0.2 + self.rng.unit().abs() * 2.0)).collect();
        let skip = self.rng.vector(inner, 1.0);
        let calls: [&[(usize, usize)]; 5] = [&[(0, 33), (1, 5), (2, 2)], &[(0, 1), (1, 1), (2, 1)], &[(0, 1), (1, 1), (2, 1)], &[(2, 7), (0, 1), (1, 3)], &[(1, 1), (0, 1), (2, 1)]];
        let mut stream = self.device.create_stream()?;
        let conv_buf = put(self.device, stream.as_mut(), &conv)?;
        let bias_buf = put(self.device, stream.as_mut(), &conv_bias)?;
        let decay_buf = put(self.device, stream.as_mut(), &decay)?;
        let skip_buf = put(self.device, stream.as_mut(), &skip)?;
        let offset = 256;
        let states: Vec<DeviceBuffer> = (0..3).map(|_| self.device.allocate_buffer(offset + shape.layer_state_bytes())).collect::<Result<_, _>>()?;
        let mut hist = vec![vec![0.0f32; inner * (ksz - 1)]; 3];
        let mut rec = vec![vec![0.0f32; inner * n]; 3];
        let mut started = [false; 3];
        let (mut worst_err, mut total_ms) = (0.0f64, 0.0f64);
        let width = rank + 2 * n;
        for call in calls {
            let rows: usize = call.iter().map(|c| c.1).sum();
            let proj = self.rng.vector(rows * 2 * inner, 1.5);
            let split_raw = self.rng.vector(rows * width, 1.5);
            let dt = self.rng.vector(rows * inner, 2.0);
            let mut want_mixed = vec![0.0f32; rows * inner];
            let mut want_split = split_raw.clone();
            let mut want_y = vec![0.0f32; rows * inner];
            let mut runs = Vec::new();
            let mut first = 0;
            for &(seq, cnt) in call {
                for t in 0..cnt {
                    let row = first + t;
                    let xs = &proj[row * 2 * inner..row * 2 * inner + inner];
                    let gate = &proj[row * 2 * inner + inner..(row + 1) * 2 * inner];
                    let mixed = &mut want_mixed[row * inner..(row + 1) * inner];
                    for (c, m) in mixed.iter_mut().enumerate() {
                        let w = &conv[c * ksz..(c + 1) * ksz];
                        let h = &mut hist[seq][c * (ksz - 1)..(c + 1) * (ksz - 1)];
                        let mut acc = w[ksz - 1] * xs[c] + conv_bias[c];
                        for (wi, hi) in w.iter().zip(h.iter()) {
                            acc += wi * hi;
                        }
                        h.copy_within(1.., 0);
                        h[ksz - 2] = xs[c];
                        *m = acc / (1.0 + (-acc).exp());
                    }
                    let sp = &mut want_split[row * width..(row + 1) * width];
                    if let Some(eps) = shape.bc_rms_eps {
                        let (dt_part, rest) = sp.split_at_mut(rank);
                        let (b_part, c_part) = rest.split_at_mut(n);
                        for part in [dt_part, b_part, c_part] {
                            let inv = (part.iter().map(|v| v * v).sum::<f32>() / part.len() as f32 + eps).sqrt().recip();
                            part.iter_mut().for_each(|v| *v *= inv);
                        }
                    }
                    let (b, c) = (&sp[rank..rank + n], &sp[rank + n..]);
                    for ch in 0..inner {
                        let raw = dt[row * inner + ch];
                        let step = if raw > 20.0 { raw } else { raw.exp().ln_1p() };
                        let xc = mixed[ch];
                        let s = &mut rec[seq][ch * n..(ch + 1) * n];
                        let mut acc = 0.0f32;
                        for k in 0..n {
                            s[k] = s[k] * (step * decay[ch * n + k]).exp() + step * b[k] * xc;
                            acc += s[k] * c[k];
                        }
                        let z = gate[ch];
                        want_y[row * inner + ch] = (acc + skip[ch] * xc) * (z / (1.0 + (-z).exp()));
                    }
                }
                runs.push(DeltaRun { state: &states[seq], first_row: first, rows: cnt, reset: !started[seq] });
                started[seq] = true;
                first += cnt;
            }
            let proj_buf = put(self.device, stream.as_mut(), &proj)?;
            let mut split_buf = put(self.device, stream.as_mut(), &split_raw)?;
            let dt_buf = put(self.device, stream.as_mut(), &dt)?;
            let mut mixed_buf = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * inner])?;
            let mut dt_in_buf = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * rank])?;
            let mut out = put(self.device, stream.as_mut(), &vec![f32::NAN; rows * inner])?;
            let mut ms = 0.0;
            timed(&mut ms, stream.as_mut(), |s| {
                s.mamba1_conv(shape, &conv_buf, Some(&bias_buf), &runs, offset, &proj_buf, &mut mixed_buf)?;
                s.mamba1_prep(shape, &mut split_buf, &mut dt_in_buf, rows, None)?;
                s.mamba1_scan(shape, &decay_buf, &skip_buf, &runs, offset, &split_buf, &dt_buf, &mixed_buf, &proj_buf, &mut out)
            })?;
            total_ms += ms;
            let cmp = |have: Vec<f32>, want: &[f32]| {
                let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
                let scale: Vec<f64> = want64.iter().map(|v| v.abs().max(1.0)).collect();
                worst(&have, &want64, &scale)
            };
            let dt_in_want: Vec<f32> = (0..rows).flat_map(|r| want_split[r * width..r * width + rank].to_vec()).collect();
            worst_err = worst_err
                .max(cmp(get(stream.as_mut(), &mixed_buf, rows * inner)?, &want_mixed))
                .max(cmp(get(stream.as_mut(), &split_buf, rows * width)?, &want_split))
                .max(cmp(get(stream.as_mut(), &dt_in_buf, rows * rank)?, &dt_in_want))
                .max(cmp(get(stream.as_mut(), &out, rows * inner)?, &want_y));
        }
        Ok(Outcome { device: worst_err, cpu: 0.0, tol: 2e-3, cpu_tol: 1.0, ms: total_ms })
    }
}
/// Number of differing bits between two results: 0 when identical, otherwise a value far above any tolerance.
fn bit_diff(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
        1.0
    } else {
        0.0
    }
}

/// Largest |a - b| relative to the largest |b| (a GEMM that sums in a fixed order gives 0; a quantization that differs does not).
fn max_relative(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let top = b.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(1e-30);
    let mut worst = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let e = (f64::from(x) - f64::from(y)).abs() / top;
        if e.is_nan() {
            return f64::INFINITY;
        }
        worst = worst.max(e);
    }
    worst
}

/// The fused decode kernels (docs/gpu-backends.md, "Fewer kernels per decode token"). Each check runs the fused operation and the unfused
/// sequence it replaces on the same device and expects the same bits (the GEMMs that follow: the same values up to the order of a
/// reduction), and holds the fused result against an f64 reference where the operation has one. A device without the fused operation (or
/// with it switched off by `FLLM_FUSE*`) is skipped.
impl<'a> Tester<'a> {
    /// Tolerance of the GEMM results that follow a fused operation (the order of the reduction is the only difference allowed).
    const FUSE_GEMM_TOL: f64 = 1e-5;

    fn fuse_cases(&mut self) {
        for (rows, cols) in [(1usize, 256usize), (1, 2048), (4, 4096), (3, 5120), (2, 260)] {
            let r = self.fuse_add_norm(rows, cols, None, 0.0);
            self.record("add_rms_norm", &format!("{rows}x{cols}"), r);
        }
        // the activations of the GEMM that follows are prepared by the same kernel: NVFP4 blocks, int8 blocks, FP16 for Marlin
        for kind in self.kinds(&[40u32, 12, 13, 14, 0x8000_0010]) {
            for rows in [1usize, 4] {
                let r = self.fuse_add_norm(rows, 1024, Some(kind), 0.0);
                self.record(&format!("add_rms_norm +{}", format_name(kind)), &format!("{rows}x1024"), r);
            }
            if kind == 40 {
                // the fused kernel must quantize with the activation factor of the weight that reads the result (checkpoint input_scale)
                for rows in [1usize, 4] {
                    let r = self.fuse_add_norm(rows, 1024, Some(kind), 0.0015);
                    self.record("add_rms_norm +nvfp4", &format!("{rows}x1024 input_scale 0.0015"), r);
                }
            }
        }
        // dense 16-bit weights: the fused kernel serves them at any number of rows (the other formats up to 15), and from 17 rows on it writes the 16-bit
        // copy that cuBLASLt multiplies (the product that follows reuses it)
        for kind in self.kinds(&[1u32, 30]) {
            for rows in [4usize, 16, 17, 32, 63, 64, 129, 512] {
                let r = self.fuse_add_norm(rows, 1024, Some(kind), 0.0);
                self.record(&format!("add_rms_norm +{}", format_name(kind)), &format!("{rows}x1024"), r);
            }
        }
        if self.filter.wants_kind(0x8000_0010) {
            for (batch, bias) in [(1usize, false), (4, true)] {
                let r = self.fuse_q4z_add_norm(batch, bias);
                self.record("marlin add_rms_norm", &format!("{batch} rows 1024x1024{}", if bias { " +bias" } else { "" }), r);
            }
        }
        for (rows, dim, rope_dim, neox) in [(1usize, 64usize, 64usize, true), (5, 80, 32, false), (3, 128, 64, false), (2, 128, 128, true)] {
            let r = self.fuse_rope_kv(rows, dim, rope_dim, neox);
            self.record(
                "rope_kv_write",
                &format!("{rows} rows 4/2 heads d{dim} r{rope_dim} {}", if neox { "neox" } else { "pairs" }),
                r,
            );
        }
        for kind in self.kinds(&[12u32, 13, 14]) {
            for (batch, geglu) in [(1usize, false), (3, false), (1, true)] {
                let r = self.fuse_glu_q8(kind, batch, 1024, geglu);
                self.record(
                    &format!("{} + int8 quantization {}", if geglu { "geglu" } else { "swiglu" }, format_name(kind)),
                    &format!("{batch}x1024"),
                    r,
                );
            }
        }
        // A gated activation followed by a prompt GEMM that folds it into the FP16 conversion of its input. The second half of the cases gives the kernels the
        // shared memory of a Turing GPU (64 KB): the larger tile shapes do not fit, and a GEMM that finds out after the conversion has to hand the next kernel
        // the activation, not the raw gate.
        for kind in self.kinds(&[1u32, 2, 3, 6, 7, 8, 12, 13, 14, 20, 30]) {
            for (batch, smem) in [(16usize, None), (17, None), (200, None), (16, Some(65536usize)), (200, Some(65536)), (300, Some(65536))] {
                let r = self.fuse_glu_gemm(kind, batch, 1024, smem);
                let limit = smem.map_or(String::new(), |b| format!(", {} KB shared memory", b / 1024));
                self.record(&format!("swiglu + prompt GEMM {}", format_name(kind)), &format!("{batch}x1024{limit}"), r);
            }
        }
    }

    /// `x += scale * branch; out = rms_norm(x)` (and a GEMM on `out` when `next` names a weight format).
    fn fuse_add_norm(&mut self, rows: usize, cols: usize, next: Option<u32>, input_scale: f32) -> Result<Outcome, BackendError> {
        let x = self.rng.vector(rows * cols, 2.0);
        let branch = self.rng.vector(rows * cols, 1.0);
        let w = self.rng.vector(cols, 1.0);
        let (eps, scale) = (1e-6f32, 0.75f32);
        let out_rows = 384usize;
        let raw = match next {
            Some(kind) => Some(random_kind(&mut self.rng, kind, out_rows, cols)),
            None => None,
        };
        let device = self.device;
        let mut stream = device.create_stream()?;
        let s = stream.as_mut();
        crate::backend::set_next_nvfp4_input_scale(input_scale);
        let weight = match (&raw, next) {
            (Some(raw), Some(kind)) => device.upload_weight_scaled("selftest", raw, QuantType::from_gguf_type_id(kind), out_rows, cols, None, 1.0).map(Some),
            _ => Ok(None),
        };
        crate::backend::set_next_nvfp4_input_scale(0.0);
        let weight = weight?;
        s.synchronize()?;
        let branch_buf = put(device, s, &branch)?;
        let w_buf = put(device, s, &w)?;
        // the unfused sequence
        let mut x_a = put(device, s, &x)?;
        let mut norm_a = device.allocate_buffer(rows * cols * 4)?;
        s.residual_add(&mut x_a, &branch_buf, scale)?;
        s.rms_norm(&mut norm_a, &x_a, &w_buf, eps)?;
        let mut y_a = device.allocate_buffer(rows * out_rows * 4)?;
        if let Some(weight) = &weight {
            s.quantized_linear(&mut y_a, &norm_a, weight, None)?;
        }
        // the fused kernel
        let mut x_b = put(device, s, &x)?;
        let mut norm_b = device.allocate_buffer(rows * cols * 4)?;
        let mut done = false;
        let mut ms = 0.0;
        timed(&mut ms, s, |st| {
            done = st.add_rms_norm(&mut x_b, &branch_buf, scale, &w_buf, eps, &mut norm_b, weight.as_ref())?;
            Ok(())
        })?;
        if !done {
            return Err(BackendError::UnsupportedOperation("add_rms_norm".into()));
        }
        let mut y_b = device.allocate_buffer(rows * out_rows * 4)?;
        if let Some(weight) = &weight {
            s.quantized_linear(&mut y_b, &norm_b, weight, None)?;
        }
        let (xa, xb) = (get(s, &x_a, rows * cols)?, get(s, &x_b, rows * cols)?);
        let (na, nb) = (get(s, &norm_a, rows * cols)?, get(s, &norm_b, rows * cols)?);
        let mut err = bit_diff(&xa, &xb).max(bit_diff(&na, &nb));
        if weight.is_some() {
            err = err.max(max_relative(&get(s, &y_b, rows * out_rows)?, &get(s, &y_a, rows * out_rows)?));
        }
        // f64 reference of the norm output
        let mut want = vec![0.0; rows * cols];
        let mut scale_of = vec![0.0; rows * cols];
        for r in 0..rows {
            let row: Vec<f64> = (0..cols).map(|c| f64::from(x[r * cols + c]) + f64::from(branch[r * cols + c]) * f64::from(scale)).collect();
            let ms_row: f64 = row.iter().map(|v| v * v).sum::<f64>() / cols as f64;
            let inv = 1.0 / (ms_row + f64::from(eps)).sqrt();
            for c in 0..cols {
                let v = row[c] * inv * f64::from(w[c]);
                want[r * cols + c] = v;
                scale_of[r * cols + c] = v.abs();
            }
        }
        Ok(Outcome {
            device: err,
            cpu: worst(&nb, &want, &scale_of),
            tol: Self::FUSE_GEMM_TOL,
            cpu_tol: gamma(cols) / 2.0 + 128.0 * U,
            ms,
        })
    }

    /// The Marlin output projection with the residual update, the norm and the conversion of the next Marlin GEMM.
    fn fuse_q4z_add_norm(&mut self, batch: usize, with_bias: bool) -> Result<Outcome, BackendError> {
        let kind = 0x8000_0010u32;
        let (rows, cols, next_rows) = (1024usize, 1024usize, 384usize);
        let raw = random_kind(&mut self.rng, kind, rows, cols);
        let raw_next = random_kind(&mut self.rng, kind, next_rows, rows);
        let bias = with_bias.then(|| self.rng.vector(rows, 1.0));
        let act = self.rng.vector(batch * cols, 1.0);
        let x = self.rng.vector(batch * rows, 2.0);
        let w = self.rng.vector(rows, 1.0);
        let (eps, scale) = (1e-6f32, 1.0f32);
        let device = self.device;
        let mut stream = device.create_stream()?;
        let s = stream.as_mut();
        let q = QuantType::from_gguf_type_id(kind);
        let weight = device.upload_weight_scaled("selftest", &raw, q, rows, cols, bias.as_deref(), 1.0)?;
        let next = device.upload_weight_scaled("selftest", &raw_next, q, next_rows, rows, None, 1.0)?;
        s.synchronize()?;
        let act_buf = put(device, s, &act)?;
        let w_buf = put(device, s, &w)?;
        // unfused: the product is added to the residual by the Marlin conversion, then norm, then the next GEMM converts its input
        let mut x_a = put(device, s, &x)?;
        let mut norm_a = device.allocate_buffer(batch * rows * 4)?;
        if !s.quantized_linear_add(&mut x_a, &act_buf, &weight, weight.bias.as_ref(), scale)? {
            return Err(BackendError::UnsupportedOperation("quantized_linear_add".into()));
        }
        s.rms_norm(&mut norm_a, &x_a, &w_buf, eps)?;
        let mut y_a = device.allocate_buffer(batch * next_rows * 4)?;
        s.quantized_linear(&mut y_a, &norm_a, &next, None)?;
        // fused
        let mut x_b = put(device, s, &x)?;
        let mut norm_b = device.allocate_buffer(batch * rows * 4)?;
        let mut done = false;
        let mut ms = 0.0;
        timed(&mut ms, s, |st| {
            done = st.quantized_linear_add_norm(&mut x_b, &act_buf, &weight, weight.bias.as_ref(), scale, &w_buf, eps, &mut norm_b, Some(&next))?;
            Ok(())
        })?;
        if !done {
            return Err(BackendError::UnsupportedOperation("quantized_linear_add_norm".into()));
        }
        let mut y_b = device.allocate_buffer(batch * next_rows * 4)?;
        s.quantized_linear(&mut y_b, &norm_b, &next, None)?;
        let (xa, xb) = (get(s, &x_a, batch * rows)?, get(s, &x_b, batch * rows)?);
        let (na, nb) = (get(s, &norm_a, batch * rows)?, get(s, &norm_b, batch * rows)?);
        let err = bit_diff(&xa, &xb)
            .max(bit_diff(&na, &nb))
            .max(max_relative(&get(s, &y_b, batch * next_rows)?, &get(s, &y_a, batch * next_rows)?));
        Ok(Outcome { device: err, cpu: 0.0, tol: Self::FUSE_GEMM_TOL, cpu_tol: 1.0, ms })
    }

    /// Rotary embedding of q and the cache write of k and v (f16 cache) in one kernel.
    fn fuse_rope_kv(&mut self, rows: usize, dim: usize, rope_dim: usize, neox: bool) -> Result<Outcome, BackendError> {
        let (heads, kv_heads, max_pos) = (4usize, 2usize, 64usize);
        let (layers, layer, pool_blocks, block_size) = (3usize, 1usize, 33usize, 16usize);
        let half = rope_dim / 2;
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            for d in 0..half {
                let angle = p as f64 / 10_000f64.powf(2.0 * d as f64 / rope_dim as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let positions: Vec<usize> = (0..rows).map(|_| (self.rng.next() % max_pos as u64) as usize).collect();
        let slots_total = pool_blocks * block_size;
        let mut slots: Vec<usize> = Vec::new();
        while slots.len() < rows {
            let slot = (self.rng.next() % slots_total as u64) as usize;
            if !slots.contains(&slot) {
                slots.push(slot);
            }
        }
        let q = self.rng.vector(rows * heads * dim, 1.0);
        let k = self.rng.vector(rows * kv_heads * dim, 1.0);
        let v = self.rng.vector(rows * kv_heads * dim, 2.0);
        let params = RopeParams { heads, kv_heads, dim, rope_dim, neox, cos: Arc::new(cos), sin: Arc::new(sin) };
        let device = self.device;
        let mut stream = device.create_stream()?;
        let s = stream.as_mut();
        let words = kv_layer_words(1, slots_total, kv_heads, dim);
        // rotate, then write
        let mut q_a = put(device, s, &q)?;
        let mut k_a = put(device, s, &k)?;
        let v_a = put(device, s, &v)?;
        let cache_a = device.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, dim, dim, 1)?;
        s.rope(&mut q_a, &mut k_a, &positions, &params)?;
        s.kv_cache_write(&cache_a, layer, &slots, &k_a, &v_a)?;
        // both in one kernel
        let mut q_b = put(device, s, &q)?;
        let k_b = put(device, s, &k)?;
        let v_b = put(device, s, &v)?;
        let cache_b = device.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, dim, dim, 1)?;
        let mut done = false;
        let mut ms = 0.0;
        timed(&mut ms, s, |st| {
            done = st.rope_kv_write(&mut q_b, &k_b, &v_b, &cache_b, layer, &positions, &slots, &params)?;
            Ok(())
        })?;
        if !done {
            return Err(BackendError::UnsupportedOperation("rope_kv_write".into()));
        }
        let mut err = bit_diff(&get(s, &q_a, q.len())?, &get(s, &q_b, q.len())?);
        for (pool_a, pool_b) in [(&cache_a.key_pool, &cache_b.key_pool), (&cache_a.value_pool, &cache_b.value_pool)] {
            let (mut bytes_a, mut bytes_b) = (vec![0u8; layers * words * 2], vec![0u8; layers * words * 2]);
            s.download(&mut bytes_a, pool_a)?;
            s.download(&mut bytes_b, pool_b)?;
            if bytes_a != bytes_b {
                err = err.max(1.0);
            }
        }
        Ok(Outcome { device: err, cpu: 0.0, tol: 0.0, cpu_tol: 1.0, ms })
    }

    /// A gated activation followed by a K-quant GEMV: the int8 quantization of the GEMV computes the activation itself.
    #[cfg(feature = "cuda")]
    fn fuse_glu_q8(&mut self, kind: u32, batch: usize, cols: usize, geglu: bool) -> Result<Outcome, BackendError> {
        use super::cuda::{set_fusion, Fusion};
        let out_rows = 384usize;
        let raw = random_kind(&mut self.rng, kind, out_rows, cols);
        let gate = self.rng.vector(batch * cols, 4.0);
        let up = self.rng.vector(batch * cols, 2.0);
        let device = self.device;
        let mut stream = device.create_stream()?;
        let s = stream.as_mut();
        let weight = device.upload_weight_scaled("selftest", &raw, QuantType::from_gguf_type_id(kind), out_rows, cols, None, 1.0)?;
        s.synchronize()?;
        let gate_buf = put(device, s, &gate)?;
        let up_buf = put(device, s, &up)?;
        let mut results: Vec<Vec<f32>> = Vec::new();
        let mut ms = 0.0;
        for fused in [false, true] {
            set_fusion(Fusion::GluQ8, Some(fused));
            let mut act = device.allocate_buffer(batch * cols * 4)?;
            let mut y = device.allocate_buffer(batch * out_rows * 4)?;
            let run = timed(&mut ms, s, |st| {
                if geglu {
                    st.geglu(&mut act, &gate_buf, &up_buf)?;
                } else {
                    st.swiglu(&mut act, &gate_buf, &up_buf)?;
                }
                st.quantized_linear(&mut y, &act, &weight, None)
            });
            set_fusion(Fusion::GluQ8, None);
            run?;
            results.push(get(s, &y, batch * out_rows)?);
        }
        Ok(Outcome { device: max_relative(&results[1], &results[0]), cpu: 0.0, tol: Self::FUSE_GEMM_TOL, cpu_tol: 1.0, ms })
    }

    /// A gated activation followed by a prompt GEMM: the fused sequence (the activation is computed by the conversion of the GEMM's input) against the same
    /// GEMM on the activation read back from the device, with `smem` bytes of shared memory per block pretended (`None`: the device's own).
    #[cfg(feature = "cuda")]
    fn fuse_glu_gemm(&mut self, kind: u32, batch: usize, cols: usize, smem: Option<usize>) -> Result<Outcome, BackendError> {
        use super::cuda::force_shared_memory;
        let out_rows = 384usize;
        let raw = random_kind(&mut self.rng, kind, out_rows, cols);
        let gate = self.rng.vector(batch * cols, 4.0);
        let up = self.rng.vector(batch * cols, 2.0);
        let device = self.device;
        let mut stream = device.create_stream()?;
        let s = stream.as_mut();
        let weight = device.upload_weight_scaled("selftest", &raw, QuantType::from_gguf_type_id(kind), out_rows, cols, None, 1.0)?;
        s.synchronize()?;
        let gate_buf = put(device, s, &gate)?;
        let up_buf = put(device, s, &up)?;
        force_shared_memory(smem);
        let mut ms = 0.0;
        let result = (|| -> Result<(Vec<f32>, Vec<f32>), BackendError> {
            // reference: reading the activation back flushes it (nothing is fused), and the GEMM reads the uploaded copy
            let mut act = device.allocate_buffer(batch * cols * 4)?;
            s.swiglu(&mut act, &gate_buf, &up_buf)?;
            let act_host = get(s, &act, batch * cols)?;
            let act_copy = put(device, s, &act_host)?;
            let mut y_ref = device.allocate_buffer(batch * out_rows * 4)?;
            s.quantized_linear(&mut y_ref, &act_copy, &weight, None)?;
            let mut act2 = device.allocate_buffer(batch * cols * 4)?;
            let mut y = device.allocate_buffer(batch * out_rows * 4)?;
            timed(&mut ms, s, |st| {
                st.swiglu(&mut act2, &gate_buf, &up_buf)?;
                st.quantized_linear(&mut y, &act2, &weight, None)
            })?;
            Ok((get(s, &y, batch * out_rows)?, get(s, &y_ref, batch * out_rows)?))
        })();
        force_shared_memory(None);
        let (have, want) = result?;
        // the activation reaches the GEMM as f16 either way; the only difference allowed is the rounding of the gated activation itself
        Ok(Outcome { device: max_relative(&have, &want), cpu: 0.0, tol: 1e-3, cpu_tol: 1.0, ms })
    }

    #[cfg(not(feature = "cuda"))]
    fn fuse_glu_gemm(&mut self, _kind: u32, _batch: usize, _cols: usize, _smem: Option<usize>) -> Result<Outcome, BackendError> {
        Err(BackendError::UnsupportedOperation("swiglu + prompt GEMM".into()))
    }

    #[cfg(not(feature = "cuda"))]
    fn fuse_glu_q8(&mut self, _kind: u32, _batch: usize, _cols: usize, _geglu: bool) -> Result<Outcome, BackendError> {
        Err(BackendError::UnsupportedOperation("swiglu + int8 quantization".into()))
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn nvfp4_reference_rounds_like_the_hardware() {
        // ties to even on the E2M1 grid: the midpoints 0.25, 1.25, 2.5 and 5 go down, 0.75, 1.75 and 3.5 go up
        for (a, want) in [(0.25, 0.0), (0.26, 0.5), (0.75, 1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0), (5.1, 6.0), (100.0, 6.0)] {
            assert_eq!(E2M1_GRID[e2m1_index(a)], want, "{a}");
        }
        // every UE4M3 value is its own nearest code; 448 is the largest, anything above saturates
        for code in 0..=0x7Eu8 {
            assert_eq!(ue4m3_code(ue4m3_value(code)), code);
        }
        assert_eq!(ue4m3_value(0x7E), 448.0);
        assert_eq!(ue4m3_code(1e9), 0x7E);
        assert_eq!(ue4m3_code(0.0), 0);
        // a block whose largest value maps to 6: the scale is amax * gs / 6 rounded to E4M3 and the values follow
        let mut x = vec![0.0f32; 16];
        x[0] = 3.0;
        x[1] = -1.5;
        x[2] = 0.7;
        let q = nvfp4_activation_reference(&x, 1.0);
        assert_eq!((q[0], q[1], q[2], q[3]), (3.0, -1.5, 0.75, 0.0), "scale 0.5: 3.0 -> 6, -1.5 -> -3, 0.7 -> 1.4 -> 1.5, times 0.5");
        // a per-tensor factor moves small blocks out of the subnormal range of E4M3: the block of 1e-3 values survives with gs = 1000 only (the result is x * gs)
        let small = vec![1e-3f32; 16];
        assert_eq!(nvfp4_activation_reference(&small, 1.0)[0], 0.0);
        let kept = nvfp4_activation_reference(&small, 1000.0)[0];
        assert!((kept - 1.0).abs() < 0.07, "{kept}");
    }
    use super::*;

    fn outcome(device: f64, tol: f64) -> Result<Outcome, BackendError> {
        Ok(Outcome { device, cpu: 0.0, tol, cpu_tol: 1.0, ms: 0.5 })
    }

    #[test]
    fn quant_names_are_matched_without_separators() {
        assert_eq!(parse_quants("q4_k, Q8-0").unwrap(), vec![12, 8]);
        assert_eq!(parse_quants("IQ4_NL").unwrap(), vec![20]);
        assert_eq!(parse_quants("12,39").unwrap(), vec![12, 39]);
        assert_eq!(parse_quants("q4_k,q4k").unwrap(), vec![12], "duplicates collapse");
        // families
        assert_eq!(parse_quants("q4z").unwrap(), vec![0x8000_0010, 0x8000_0011, 0x8000_0012]);
        assert_eq!(parse_quants("q4zp").unwrap(), vec![0x8000_0014, 0x8000_0015, 0x8000_0016]);
        assert_eq!(parse_quants("q4z64").unwrap(), vec![0x8000_0011]);
        assert_eq!(parse_quants("q8z").unwrap(), vec![0x8000_0018, 0x8000_0019, 0x8000_001A]);
        assert_eq!(parse_quants("q8zp").unwrap(), vec![0x8000_001C, 0x8000_001D, 0x8000_001E]);
        assert_eq!(parse_quants("q8z64").unwrap(), vec![0x8000_0019]);
        assert!(parse_quants("iq").unwrap().contains(&16));
        // errors name the known formats
        let error = parse_quants("q9_z").unwrap_err();
        assert!(error.contains("q9_z") && error.contains("q4_k"), "{error}");
        assert!(parse_quants(" , ").is_err());
        assert!(parse_quants("999").is_err());
    }

    #[test]
    fn every_known_format_has_a_name_and_round_trips() {
        for &kind in KINDS {
            assert_ne!(format_name(kind), "?", "{kind:#x}");
            assert_eq!(parse_quants(format_name(kind)).unwrap(), vec![kind]);
        }
    }

    #[test]
    fn filters_select_groups_and_formats() {
        let all = Filter::all();
        assert!(!all.is_active() && GROUPS.iter().all(|g| all.wants_group(g.0)) && all.wants_kind(12));
        assert_eq!(all.describe(), "all checks");
        // --quants alone: the groups with formats
        let quants = Filter::parse(None, Some("q4_k")).unwrap();
        assert!(quants.is_active() && quants.wants_group("linear") && quants.wants_group("moe") && !quants.wants_group("attention"));
        assert!(quants.wants_kind(12) && !quants.wants_kind(8));
        // --only wins over the implication of --quants
        let both = Filter::parse(Some("attention, norm"), Some("q8_0")).unwrap();
        assert!(both.wants_group("attention") && both.wants_group("norm") && !both.wants_group("linear"));
        assert!(Filter::parse(Some("all"), None).unwrap().wants_group("kv"));
        let error = Filter::parse(Some("nonsense"), None).unwrap_err();
        assert!(error.contains("nonsense") && error.contains("attention"), "{error}");
        assert!(Filter::parse(Some(","), None).is_err());
        assert!(both.describe().contains("groups attention,norm") && both.describe().contains("formats q8_0"));
    }

    #[test]
    fn every_group_name_is_unique_and_the_quant_groups_exist() {
        for (i, (name, _)) in GROUPS.iter().enumerate() {
            assert!(GROUPS[i + 1..].iter().all(|g| g.0 != *name), "{name} twice");
        }
        assert!(QUANT_GROUPS.iter().all(|q| GROUPS.iter().any(|g| g.0 == *q)));
    }

    #[test]
    fn arguments() {
        let args = |list: &[&str]| list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        match parse_args(&args(&["--device", "vulkan:1", "--only", "norm", "--quants", "q4_k", "--json", "x.json", "--strict"])).unwrap() {
            Command::Run(o) => {
                assert_eq!((o.device.as_str(), o.json.as_deref(), o.strict), ("vulkan:1", Some("x.json"), true));
                assert!(o.filter.wants_group("norm") && !o.filter.wants_group("linear"));
            }
            _ => panic!("expected a run"),
        }
        match parse_args(&args(&[])).unwrap() {
            Command::Run(o) => assert_eq!(o.device, "auto"),
            _ => panic!("expected a run"),
        }
        match parse_args(&args(&["--failures-only", "--only", "kv"])).unwrap() {
            Command::Run(o) => assert!(o.failures_only && !o.strict),
            _ => panic!("expected a run"),
        }
        match parse_args(&args(&[])).unwrap() {
            Command::Run(o) => assert!(!o.failures_only),
            _ => panic!("expected a run"),
        }
        assert!(matches!(parse_args(&args(&["--list"])).unwrap(), Command::List));
        assert!(matches!(parse_args(&args(&["-h"])).unwrap(), Command::Help));
        assert!(parse_args(&args(&["--device"])).unwrap_err().contains("missing value"));
        assert!(parse_args(&args(&["--bogus"])).unwrap_err().contains("unknown argument"));
        assert!(parse_args(&args(&["--only", "zzz"])).is_err());
    }

    #[test]
    fn unsupported_is_a_skip_and_wrong_is_a_failure() {
        // results
        assert_eq!(classify(&outcome(1e-7, 1e-6), false).0, Status::Ok);
        assert_eq!(classify(&outcome(1e-5, 1e-6), false).0, Status::Failed);
        assert_eq!(classify(&outcome(f64::INFINITY, 1e-6), false).0, Status::Failed);
        assert_eq!(classify(&outcome(f64::NAN, 1e-6), false).0, Status::Failed);
        let cpu_wrong = Ok(Outcome { device: 0.0, cpu: 2.0, tol: 1.0, cpu_tol: 1.0, ms: 0.0 });
        assert_eq!(classify(&cpu_wrong, false).0, Status::Failed, "the CPU backend is held to its tolerance too");
        // unsupported answers
        let op = Err(BackendError::UnsupportedOperation("rope".into()));
        let (status, message) = classify(&op, false);
        assert_eq!((status, message.as_deref()), (Status::Skipped, Some("rope")));
        let quant = Err(BackendError::UnsupportedQuant(QuantType::Q4_K));
        assert_eq!(classify(&quant, false).0, Status::Skipped);
        // ... unless the backend lists the format as supported
        let (status, message) = classify(&quant, true);
        assert_eq!(status, Status::Failed);
        assert!(message.unwrap().contains("lists this weight format as supported"));
        assert_eq!(classify(&op, true).0, Status::Failed);
        // everything else is a failure, never a skip
        for error in [
            BackendError::DriverError("boom".into()),
            BackendError::DeviceNotFound("x".into()),
            BackendError::InvalidShape("x".into()),
            BackendError::BufferError("x".into()),
            BackendError::OutOfMemory { requested: 2, available: 1 },
        ] {
            let text = error.to_string();
            let (status, message) = classify(&Err(error), false);
            assert_eq!((status, message), (Status::Failed, Some(text)));
        }
    }

    #[test]
    fn expected_skips_are_parsed_and_compared() {
        let text = "intro
```expected-skips
# comment
attention | attention bf16 | 2  # why
fuse | add_rms_norm | 1
```
ignored | line | 9
";
        let expected = parse_expected_skips(text).unwrap();
        assert_eq!(expected.len(), 2);
        assert_eq!(expected[&("attention".to_owned(), "attention bf16".to_owned())], 2);
        assert!(parse_expected_skips("```expected-skips
broken line
```").is_err());
        let record = |group: &'static str, op: &str, status| CheckRecord {
            pass: "exact",
            group,
            op: op.to_owned(),
            shape: String::new(),
            status,
            device_error: None,
            cpu_error: None,
            tolerance: None,
            cpu_tolerance: None,
            device_ms: None,
            message: Some("reason".into()),
        };
        let records = [
            record("attention", "attention bf16", Status::Skipped),
            record("attention", "attention bf16", Status::Skipped),
            record("fuse", "add_rms_norm", Status::Skipped),
            record("norm", "rms_norm", Status::Ok),
        ];
        let dir = std::env::temp_dir().join(format!("fllm-expected-skips-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("EXPECTED_SKIPS.md");
        std::fs::write(&path, text).unwrap();
        assert!(check_expected_skips(path.to_str().unwrap(), &records).is_ok());
        let error = check_expected_skips(path.to_str().unwrap(), &records[..2]).unwrap_err();
        assert!(error.contains("fuse / add_rms_norm: expected 1 skipped, none skipped"), "{error}");
        let error = check_expected_skips(path.to_str().unwrap(), &records[1..]).unwrap_err();
        assert!(error.contains("attention bf16: expected 2 skipped, found 1"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_check_with_its_own_error_names_the_worst_element() {
        let cpu = CpuBackend::new();
        let filter = Filter::all();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.enter("kv");
        let err = note_worst(6.5, 3, 10, 1.5, 2.5, 0.5);
        t.record("kv_write", "x", Ok(Outcome { device: err, cpu: 0.0, tol: 1.0, cpu_tol: 1.0, ms: 0.0 }));
        let message = t.records[0].message.clone().unwrap_or_default();
        assert!(message.contains("at element 3 of 10: got 1.5, expected 2.500000e0"), "{message}");
        let err = note_worst(f64::INFINITY, 7, 10, f32::NAN, 1.0, 1.0);
        t.record("kv_write", "y", Ok(Outcome { device: err, cpu: 0.0, tol: 1.0, cpu_tol: 1.0, ms: 0.0 }));
        let message = t.records[1].message.clone().unwrap_or_default();
        assert!(message.contains("NaN at element 7 of 10"), "{message}");
    }

    #[test]
    fn records_count_skips_apart_from_failures() {
        let cpu = CpuBackend::new();
        let filter = Filter::all();
        let mut t = Tester::new(&cpu, &filter, "exact");
        assert!(t.enter("rope"));
        t.record("rope", "a", outcome(0.0, 1.0));
        t.record_skip("rope", "b", "not here");
        t.record("rope", "c", Err(BackendError::UnsupportedOperation("rope".into())));
        let skipped = t.records.iter().filter(|r| r.status == Status::Skipped).count();
        assert_eq!(skipped, 2);
        assert_eq!(t.records[1].message.as_deref(), Some("not here"));
        assert!(t.records.iter().all(|r| r.group == "rope" && r.pass == "exact"));
        assert!(t.finish("test").is_ok(), "skips alone do not fail a run");

        let mut t = Tester::new(&cpu, &filter, "fast");
        t.enter("kv");
        t.record("kv", "a", outcome(5.0, 1.0));
        t.record_skip("kv", "b", "x");
        assert_eq!(t.finish("test").unwrap_err(), "1 test checks failed");
    }

    #[test]
    fn a_claimed_format_that_reports_unsupported_fails() {
        let cpu = CpuBackend::new();
        let filter = Filter::all();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.enter("linear");
        // the CPU backend lists Q4_K as supported
        assert!(cpu.capabilities().supports_quant(QuantType::Q4_K));
        t.claim = Some(12);
        t.record("linear q4_k", "x", Err(BackendError::UnsupportedQuant(QuantType::Q4_K)));
        assert_eq!(t.records[0].status, Status::Failed);
        // the claim is used up by the check it belongs to
        assert!(t.claim.is_none());
        t.record("linear q4_k", "y", Err(BackendError::UnsupportedQuant(QuantType::Q4_K)));
        assert_eq!(t.records[1].status, Status::Skipped);
    }

    #[test]
    fn tally_and_json_numbers() {
        let record = |group: &'static str, status| CheckRecord {
            pass: "exact",
            group,
            op: String::new(),
            shape: String::new(),
            status,
            device_error: None,
            cpu_error: None,
            tolerance: None,
            cpu_tolerance: None,
            device_ms: None,
            message: None,
        };
        let all = [record("norm", Status::Ok), record("norm", Status::Skipped), record("kv", Status::Failed), record("norm", Status::Ok)];
        let counts = tally(&all);
        assert_eq!(counts, vec![("norm", [2, 0, 1]), ("kv", [0, 1, 0])]);
        assert_eq!(json_number(Some(0.5)), serde_json::json!(0.5));
        assert_eq!(json_number(Some(f64::INFINITY)), serde_json::json!("inf"));
        assert_eq!(json_number(Some(f64::NAN)), serde_json::json!("nan"));
        assert_eq!(json_number(None), serde_json::Value::Null);
    }

    #[test]
    fn filtered_groups_draw_their_own_data() {
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("norm,rope"), None).unwrap();
        let mut t = Tester::new(&cpu, &filter, "exact");
        assert!(!t.enter("attention"));
        assert!(t.enter("norm"));
        let first = t.rng.next();
        assert!(t.enter("rope"));
        let second = t.rng.next();
        // a group's data does not depend on which groups ran before it
        let mut other = Tester::new(&cpu, &filter, "exact");
        assert!(other.enter("rope"));
        assert_eq!(other.rng.next(), second);
        assert_ne!(first, second);
        // without a filter the single stream of the earlier versions is kept
        let all = Filter::all();
        let mut plain = Tester::new(&cpu, &all, "exact");
        let before = plain.rng.0;
        assert!(plain.enter("norm") && plain.enter("rope"));
        assert_eq!(plain.rng.0, before);
    }

    /// The test checks the CPU backend against itself: a tolerance or reference that is wrong for the CPU backend would be wrong for
    /// every device too. The groups here are the cheap ones.
    #[test]
    fn the_checks_hold_for_the_cpu_backend_moe_layers() {
        // other tests change the expert layout of the CPU backend (`PROBE_MODE`) under this lock
        let _g = crate::gpu_expert_cache::test_lock();
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("moe"), Some("q4_k")).unwrap();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.run_all();
        let failed: Vec<String> = t
            .records
            .iter()
            .filter(|r| r.status == Status::Failed)
            .map(|r| format!("{} {} ({:?}, {:?}): {:?}", r.op, r.shape, r.device_error, r.tolerance, r.message))
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }

    #[test]
    fn the_checks_hold_for_the_cpu_backend() {
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("norm,rope,kv,sampling,attention"), None).unwrap();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.run_all();
        t.run_fast();
        let failed: Vec<String> = t
            .records
            .iter()
            .filter(|r| r.status == Status::Failed)
            .map(|r| format!("{} {} ({:?}, {:?}): {:?}", r.op, r.shape, r.device_error, r.tolerance, r.message))
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
        assert!(t.records.len() > 40, "{} checks", t.records.len());
        for group in ["norm", "rope", "kv", "attention"] {
            assert!(t.records.iter().any(|r| r.group == group && r.status == Status::Ok), "{group} ran");
        }
        // the CPU backend has no device-side argmax: the check is skipped, not failed
        assert!(t.records.iter().any(|r| r.group == "sampling"));
        assert!(t.records.iter().all(|r| ["norm", "rope", "kv", "sampling", "attention"].contains(&r.group)));
    }

    #[test]
    fn the_quant_filter_limits_the_linear_checks() {
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("linear,embedding"), Some("q8_0,f32")).unwrap();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.run_all();
        assert!(!t.records.is_empty());
        assert!(t.records.iter().all(|r| ["linear", "embedding"].contains(&r.group)));
        assert!(t.records.iter().all(|r| r.op.ends_with("q8_0") || r.op.ends_with("f32") || r.op == "linear q8_0"), "{:?}", t.records.iter().map(|r| &r.op).collect::<Vec<_>>());
        let failed = t.records.iter().filter(|r| r.status == Status::Failed).count();
        assert_eq!(failed, 0);
    }
}

#[cfg(test)]
mod extra_group_tests {
    use super::*;

    /// A backend without a fast pass meets the sampling, host and moe groups in its only pass; one with a fast pass does not meet them twice.
    #[test]
    fn extra_groups_run_where_no_fast_pass_follows() {
        // other tests change the expert layout of the CPU backend (`PROBE_MODE`) under this lock
        let _g = crate::gpu_expert_cache::test_lock();
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("sampling,host,moe"), None).unwrap();
        let mut single = Tester::new(&cpu, &filter, "exact");
        single.extra_groups = true;
        single.run_all();
        for group in ["sampling", "host", "moe"] {
            assert!(single.records.iter().any(|r| r.group == group), "{group} did not run");
        }
        // whatever the CPU backend does not implement is a skip; nothing may fail
        let failed: Vec<_> = single.records.iter().filter(|r| r.status == Status::Failed).map(|r| (&r.op, &r.shape, &r.message)).collect();
        assert!(failed.is_empty(), "{failed:#?}");

        let mut with_fast_pass = Tester::new(&cpu, &filter, "exact");
        with_fast_pass.run_all();
        assert!(with_fast_pass.records.is_empty(), "the exact pass of cuda / hip leaves these groups to the fast pass");
        with_fast_pass.run_fast();
        assert!(!with_fast_pass.records.is_empty());
    }

    
    

    /// The block-wise FP8 checks (every tile shape, odd shapes, grouped experts) run against the CPU backend, whose kernel is `cpu_fp8`, and pass:
    /// the f64 reference, the random weights and the shapes of the checks are right before they are run on a GPU.
    #[test]
    fn block_wise_fp8_checks_pass_on_the_cpu_backend() {
        // other tests change the expert layout of the CPU backend (`PROBE_MODE`) under this lock
        let _g = crate::gpu_expert_cache::test_lock();
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("linear,moe"), Some("fp8b")).unwrap();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.extra_groups = true;
        t.run_all();
        t.run_fast();
        let fp8b: Vec<_> = t.records.iter().filter(|r| r.op.contains("fp8b")).collect();
        assert!(fp8b.len() > 40, "only {} fp8b checks ran", fp8b.len());
        let failed: Vec<_> = fp8b.iter().filter(|r| r.status == Status::Failed).map(|r| (&r.op, &r.shape, &r.message)).collect();
        assert!(failed.is_empty(), "{failed:#?}");
        let skipped = fp8b.iter().filter(|r| r.status == Status::Skipped).count();
        assert_eq!(skipped, 0, "the CPU backend runs every fp8b check");
    }

    /// Runs the 8 new image_gen `Backend::Stream` primitives in the `image` selftest-gpu group
    /// CPU against CPU, verifying every reference calculation, shape, mask, and tolerance.
    #[test]
    fn image_gen_ops_checks_pass_on_the_cpu_backend() {
        let cpu = CpuBackend::new();
        let filter = Filter::parse(Some("image"), None).unwrap();
        let mut t = Tester::new(&cpu, &filter, "exact");
        t.run_all();
        let expected_ops = [
            "attn_encoder_causal",
            "adaln_modulate",
            "tanh_gate_residual",
            "conv2d_nchw",
            "conv2d_s2_pad1",
            "group_norm_nchw",
            "upsample_nearest_2x",
            "copy_range",
            "transpose_2d",
            "relative_l1",
            "row_add_broadcast",
            "row_gate_residual",
            "quick_gelu",
            "attn_bias",
            "norm_then",
            "norm_rope",
            "concat_gelu",
            "group_norm_silu",
        ];
        for op in expected_ops {
            let count = t.records.iter().filter(|r| r.op == op).count();
            assert!(count >= 3, "expected at least 3 shapes for {op}, got {count}");
        }
        let failed: Vec<_> = t
            .records
            .iter()
            .filter(|r| r.status == Status::Failed)
            .map(|r| (&r.op, &r.shape, &r.message))
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
        let skipped = t.records.iter().filter(|r| r.status == Status::Skipped).count();
        assert_eq!(skipped, 0, "the CPU backend must execute every image op check");
    }

    /// Runs the 6 new Wan video_gen `Backend::Stream` primitives in the `video` selftest-gpu group
    /// CPU against CPU in both exact and fast modes.
    #[test]
    fn video_gen_ops_checks_pass_on_the_cpu_backend() {
        let cpu = CpuBackend::new();
        let expected_ops = [
            "wan_rope_3d",
            "wan_attn_cross",
            "wan_rms_norm_channel",
            "wan_modulate_token",
            "wan_gate_residual_token",
            "wan_conv2d_s2_pad0101",
            "wan_dup_up_3d",
            "wan_avg_down_3d",
        ];
        for fast in [false, true] {
            let filter = Filter::parse(Some("video"), None).unwrap();
            let mut t = Tester::new(&cpu, &filter, if fast { "fast" } else { "exact" });
            if fast {
                t.run_fast();
            } else {
                t.run_all();
            }
            for op in expected_ops {
                let count = t.records.iter().filter(|r| r.op == op).count();
                assert!(count >= 3, "mode fast={fast}: expected >=3 shapes for {op}, got {count}");
            }
            let failed: Vec<_> = t
                .records
                .iter()
                .filter(|r| r.status == Status::Failed)
                .map(|r| (&r.op, &r.shape, &r.message))
                .collect();
            assert!(failed.is_empty(), "mode fast={fast}: {failed:#?}");
            let skipped = t.records.iter().filter(|r| r.status == Status::Skipped).count();
            assert_eq!(skipped, 0, "mode fast={fast}: CPU backend must execute every video op check");
        }
    }
}
