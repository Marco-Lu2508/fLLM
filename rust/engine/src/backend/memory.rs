//! GPU VRAM memory planning, budget calculation, and layer offloading.
//!
//! A layer that does not fit on the device keeps its attention (and with it the KV cache) there while its
//! feed-forward weights stay in host memory; the feed-forward then runs on the CPU between the device layers
//! (the same mechanism that serves mixture-of-experts layers). `offload_layers` is the number of leading
//! layers whose weights live completely on the device.

use crate::model::GgufModel;

/// Memory plan detailing device budget, weight allocation, and KV cache sizing.
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub budget_bytes: u64,
    pub utilization: f64,
    pub estimated_model_bytes: u64,
    pub bytes_per_layer: u64,
    pub non_layer_bytes: u64,
    pub scratchpad_bytes: u64,
    pub kv_cache_bytes: u64,
    /// Device KV blocks the plan budgets (the window when resident).
    pub kv_block_count: usize,
    /// Logical KV blocks (pool at full context); equals `model.pool_blocks()`
    /// when resident, `kv_block_count` otherwise. Readers that size the
    /// context or the logical pool use this, never the device count.
    pub kv_logical_blocks: usize,
    /// KV blocks that would fit with every layer completely on the device (the context to choose when the requested
    /// one does not fit and decode speed matters more than context length).
    pub all_on_device_kv_blocks: usize,
    pub offload_layers: usize,
    pub total_layers: usize,
    pub marlin_q4k_dual: bool,
    pub marlin_q4k_extra_bytes: u64,
    /// The expert-slot pool of the GPU hot-expert cache (docs/moe-streaming.md): attention, norms,
    /// routers, shared experts, the head and the KV of every layer are on the device first, and what is
    /// left of the budget becomes slots across all routed layers. `0` slots with `uses_slots == false`
    /// means the plan kept the whole-layer split (a model that fits, or the slot plan switched off).
    pub expert_slots: usize,
    pub expert_slot_bytes: u64,
    pub expert_bytes_total: u64,
    /// All routed experts of the model (layers x experts per layer): the denominator of `expert_share`.
    pub expert_total: usize,
    pub expert_share: f64,
    /// The slot plan is in force for this model (`--gpu-expert-cache` not off, every MoE layer eligible).
    pub uses_slots: bool,
    /// Bytes the routed experts of layers beyond the whole-layer split occupy: they stay in host memory
    /// and are computed by the processor (or streamed, for prompts).
    pub host_expert_bytes: u64,
    /// Host-resident KV (`--kv-resident`): device bytes are the window, host
    /// bytes are the complete copy. Zero when off. Set by the planner
    /// BEFORE `kv_block_count` and `offload_layers` are chosen (the window
    /// frees device bytes for weights/hot experts), and read by the start
    /// report.
    pub kv_resident_window_bytes: u64,
    pub kv_resident_host_bytes: u64,
    pub kv_resident_freed_bytes: u64,
    /// Whether the complete KV fits beside the weights on this device
    /// (the `auto` verdict). `true` when resident mode is off.
    pub kv_resident_complete_fits: bool,
}

/// One routed expert tensor family of the model file (`ffn_gate_exps.weight` and its siblings): the plan
/// counts these with their device size so the slot pool is sized from what the upload really takes.
fn routed_expert_tensor(name: &str) -> bool {
    name.starts_with("blk.") && (name.contains("_exps.weight") || name.contains("_gate_up_exps.weight"))
}

/// Number of the hot-expert slots the budget leaves, given the dense weights, the KV pool the caller
/// protects, the scratch and the overhead: attention and the head are placed first, the rest of the
/// budget is slots. Returns `(slots, bytes)`.
pub fn expert_slot_budget(budget_bytes: u64, dense_bytes: u64, kv_bytes: u64, scratch_bytes: u64, overhead_bytes: u64, avg_expert_bytes: u64, total_experts: usize) -> (usize, u64) {
    let fixed = dense_bytes.saturating_add(kv_bytes).saturating_add(scratch_bytes).saturating_add(overhead_bytes);
    let room = budget_bytes.saturating_sub(fixed);
    if avg_expert_bytes == 0 || total_experts == 0 {
        return (0, 0);
    }
    let slots = ((room / avg_expert_bytes) as usize).min(total_experts);
    (slots, slots as u64 * avg_expert_bytes)
}

/// Whether the named backend implements every operation the slot path calls. The planner keeps the
/// slot plan off (with a message at the call site) where this is false instead of failing at the
/// first token. CUDA (and HIP through the same kernel library where its operations exist) and the
/// CPU test backend in grouped mode support it; Vulkan and Metal do not implement the masked sort,
/// the hole pointer tables or the pool-entry writes today.
pub fn slot_plan_supported_for(backend: &str) -> bool {
    matches!(backend, "cuda" | "cpu")
}

/// The page-locked host-memory budget of the CUDA stream (docs/moe-streaming.md): everything when
/// the model and a reserve fit into the free RAM (so a model that fits keeps the previous,
/// fully-pinned speed), otherwise a bounded part of the free RAM. `host_free` is the free RAM the
/// caller measured; `model_bytes` the bytes pinning may ever touch for this model (its file size
/// is the safe bound). An explicit `FLLM_PIN_BUDGET_MB` (0 disables pinning) wins over both.
pub fn pin_budget_for(model_bytes: u64, host_free: u64, explicit_mb: Option<u64>) -> u64 {
    if let Some(mb) = explicit_mb {
        return mb.saturating_mul(1 << 20);
    }
    let reserve = (host_free / 8).max(1 << 30);
    let usable = host_free.saturating_sub(reserve);
    if model_bytes <= usable {
        return model_bytes;
    }
    // Bounded part: a quarter of the free RAM, at least 2 GiB while the machine has it, never more
    // than the usable memory.
    usable.min((host_free / 4).max(2 << 30))
}

/// Serve start decision for one single-device plan: whether the plan
/// forces a context lowering or a logical-pool cut. With a resident
/// window the device count is the window, so neither may fire on it:
/// context and logical pool stay, and the freed bytes go to weights.
/// `context_auto` says whether `--ctx` was left automatic; only then may
/// `speed_first` lower the context (keeping every layer on the device
/// beats the full window next to offloaded feed-forward weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServePlanDecision {
    pub lower_context: bool,
    pub cut_pool: bool,
}

pub fn serve_plan_decision(plan: &MemoryPlan, table_stride: usize, pool_blocks: usize, resident: bool, context_auto: bool) -> ServePlanDecision {
    if resident {
        return ServePlanDecision { lower_context: false, cut_pool: false };
    }
    let speed_first = context_auto && plan.offload_layers < plan.total_layers && plan.all_on_device_kv_blocks >= 256;
    ServePlanDecision {
        lower_context: plan.kv_block_count < table_stride || speed_first,
        cut_pool: plan.kv_block_count < pool_blocks,
    }
}

/// Bytes the weights of a model occupy on a device of `backend`: the stored sizes, except that block-wise and per-row FP8 tensors are expanded
/// to F16 on the HIP backend (it has no FP8 kernel yet), which doubles them.
pub fn device_weight_bytes(tensors: &[fllm_gguf_probe::TensorInfo], backend: &str) -> u64 {
    tensors.iter().map(|t| device_tensor_bytes(t, backend)).sum()
}

/// GGML types the Vulkan shaders have no decoder for: Q8_1 / Q8_K and the ternary and 1-bit formats (the IQ1 / IQ2 / IQ3 families and Q2_0 have shaders).
/// Their tensors are dequantized on the host and uploaded again (see `upload.rs` of the Vulkan backend), so they take more room on the
/// device than in the file. Drop a type from this list when a shader reads it natively.
fn vulkan_expands(type_id: u32) -> bool {
    matches!(type_id, 9 | 15 | 34 | 35 | 41)
}

/// Bytes one tensor occupies on the device of `backend` ("vulkan", "cuda", ...): the stored size, unless the backend expands the format at
/// upload. A Vulkan tensor of a format without a shader is re-quantized to Q5_K when its rows are whole 256-value blocks (180 bytes per block in the planar layout)
/// and stored as binary16 otherwise (the IQ1 / IQ2 / IQ3 families stay packed: their device layouts are the file blocks, except IQ3_S, whose 110-byte
/// blocks take 112, and IQ1_M, whose 56-byte blocks take 58).
pub fn device_tensor_bytes(t: &fllm_gguf_probe::TensorInfo, backend: &str) -> u64 {
    if backend == "hip" && (fllm_gguf_probe::fp8b_type(t.type_id) || fllm_gguf_probe::fp8m_type(t.type_id)) {
        return t.dimensions.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(0).saturating_mul(2);
    }
    if backend == "vulkan" && vulkan_expands(t.type_id) {
        let elems = t.dimensions.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(0);
        let cols = t.dimensions.first().copied().unwrap_or(0);
        return if cols > 0 && cols % 256 == 0 { elems / 256 * 180 } else { elems.saturating_mul(2) };
    }
    if backend == "vulkan" {
        // planar device layouts that are not the file blocks (measured against the upload by `the_planned_device_bytes_match_what_the_upload_allocates`)
        let (block, bytes) = match t.type_id {
            11 => (256, 116),
            12 => (256, 148),
            13 => (256, 180),
            14 => (256, 212),
            21 => (256, 112),
            29 => (256, 58),
            39 => (32, 17),
            _ => (0, 0),
        };
        if block > 0 {
            let elems = t.dimensions.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(0);
            return elems.div_ceil(block) * bytes;
        }
    }
    tensor_bytes(t)
}

/// Bytes of the second, Marlin-ordered copy that the CUDA backend keeps of the Q4_K tensors (160 bytes per 256 weights, 5/8 byte per weight) for the
/// tensors it applies to: 64-wide columns and rows in whole 256s. A stacked expert tensor of a mixture-of-experts model has a third (and
/// Extra VRAM allocated for dual Q4_K + Marlin-repacked weights on dense/shared 2D matrices (`upload_weight` keeps routed experts raw in `upload_expert_weight`).
pub fn marlin_q4k_extra_bytes(tensors: &[fllm_gguf_probe::TensorInfo]) -> u64 {
    let mut extra = 0u64;
    for t in tensors {
        if t.type_id == 12
            && t.dimensions.len() == 2
            && !t.name.contains("_exps")
            && !t.name.contains(".experts.")
            && !t.name.contains("_exp.")
            && !t.name.contains(".exp")
        {
            let cols = t.dimensions[0];
            let rows = t.dimensions[1];
            if cols % 64 == 0 && rows % 256 == 0 {
                extra = extra.saturating_add(cols.saturating_mul(rows) * 5 / 8);
            }
        }
    }
    extra
}

/// Host memory kept back for the system, the page cache of the host-side weights and the allocator of a device that shares the host's RAM:
/// 1/32 of the memory, at least 512 MiB.
pub fn unified_host_reserve(host_total: u64) -> u64 {
    (host_total / 32).max(512 << 20)
}

/// Memory a plan may spend on a device that shares RAM with the host (an integrated GPU, an APU). The device reports its own free figure, but
/// every byte the device holds is a byte the host no longer has, so the plan counts against what the system has free, less a reserve
/// (`unified_host_reserve`); the weights that stay on the host are mapped from the file and come out of the same pool.
pub fn unified_device_budget(device_free: u64, host_free: u64, host_total: u64) -> u64 {
    device_free.min(host_free.saturating_sub(unified_host_reserve(host_total)))
}

/// Bytes by which the weights of a model exceed the memory a shared-memory device and the host can hold together (0: they fit). With a
/// positive result some weights are read from the disk again and again; the load says so instead of silently swapping.
pub fn unified_oversubscription(weights: u64, host_total: u64) -> u64 {
    weights.saturating_sub(host_total.saturating_sub(unified_host_reserve(host_total)))
}

pub fn tensor_bytes(t: &fllm_gguf_probe::TensorInfo) -> u64 {
    let elem_count = t
        .dimensions
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .unwrap_or(0);
    // packed EXL2 / EXL3 blobs have no fixed block size: the blob is what the device holds (backends without a kernel expand to F16)
    if fllm_gguf_probe::exl::is_exl_type(t.type_id) {
        return t.payload_len;
    }
    let kind = super::QuantType::from_gguf_type_id(t.type_id);
    // sizes of the device layouts: Q6_K blocks are padded to 224 bytes, IQ4_XS becomes IQ4_NL blocks (144 per 256
    // values), MXFP4 blocks carry an fp16 scale (18 bytes)
    let block_bytes = match t.type_id {
        14 => 224,
        23 => 144,
        39 => 18,
        _ => kind.block_bytes() as u64,
    };
    elem_count.div_ceil(kind.block_size() as u64) * block_bytes
}

impl MemoryPlan {
    /// Compute a memory plan given the model configuration, available device memory,
    /// target utilization (e.g. 0.90), and desired offloaded layers ("auto" or specific count).
    pub fn plan(
        model: &GgufModel,
        free_vram: u64,
        total_vram: u64,
        utilization: f64,
        gpu_layers_arg: Option<&str>,
        max_tokens: usize,
    ) -> Result<Self, String> {
        Self::plan_for_backend(model, free_vram, total_vram, utilization, gpu_layers_arg, max_tokens, true)
    }

    /// `marlin_q4k_allowed`: the CUDA backend can keep a second, Marlin-ordered copy of Q4_K weights; every other backend has no use for it, and its
    /// memory (5/8 byte per weight) must not be taken out of the KV cache.
    pub fn plan_for_backend(
        model: &GgufModel,
        free_vram: u64,
        total_vram: u64,
        utilization: f64,
        gpu_layers_arg: Option<&str>,
        max_tokens: usize,
        marlin_q4k_allowed: bool,
    ) -> Result<Self, String> {
        Self::plan_for_device(model, free_vram, total_vram, utilization, gpu_layers_arg, max_tokens, if marlin_q4k_allowed { "cuda" } else { "" })
    }

    /// As `plan_for_device`, but the KV-resident window (blocks per layer,
    /// `Some` only when the typed request engages) is planned BEFORE the
    /// device pool size and the offloaded layers: the device holds only the
    /// window, so the freed bytes go to weights/hot experts. The complete
    /// KV stays logical (`model.pool_blocks()` unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_for_device_windowed(
        model: &GgufModel,
        free_vram: u64,
        total_vram: u64,
        utilization: f64,
        gpu_layers_arg: Option<&str>,
        max_tokens: usize,
        backend: &str,
        window_blocks: Option<usize>,
    ) -> Result<Self, String> {
        Self::plan_inner(model, free_vram, total_vram, utilization, gpu_layers_arg, max_tokens, backend, window_blocks)
    }

    /// `plan_for_backend` for a named backend ("cuda", "vulkan", ...): the weights count with the size they take on that device after the
    /// upload step (`device_tensor_bytes`), so a model whose formats the backend has to expand is planned with the expanded sizes and the
    /// layers that do not fit keep their feed-forward weights in host memory (memory-mapped, through the expert cache) instead of
    /// running the device out of memory halfway through the upload.
    pub fn plan_for_device(
        model: &GgufModel,
        free_vram: u64,
        total_vram: u64,
        utilization: f64,
        gpu_layers_arg: Option<&str>,
        max_tokens: usize,
        backend: &str,
    ) -> Result<Self, String> {
        Self::plan_inner(model, free_vram, total_vram, utilization, gpu_layers_arg, max_tokens, backend, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_inner(
        model: &GgufModel,
        free_vram: u64,
        total_vram: u64,
        utilization: f64,
        gpu_layers_arg: Option<&str>,
        max_tokens: usize,
        backend: &str,
        window_blocks: Option<usize>,
    ) -> Result<Self, String> {
        let marlin_q4k_allowed = backend == "cuda";
        let util = utilization.clamp(0.01, 1.0);
        let budget_bytes = ((free_vram as f64) * util) as u64;

        let total_layers = model.layer_count();
        let hidden = model.hidden_size();
        let vocab = model.vocab_size();

        // Weights per kind of tensor, from the GGUF index. Routed experts are counted apart from the
        // feed-forward of a layer: the slot plan below sizes its pool from the device bytes of one
        // expert (all three projections of one layer's expert).
        let (mut layer_attn, mut layer_ffn, mut total_model_bytes, mut head_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut tied_head, mut untied_device_embd) = (0u64, 0u64);
        let (mut routed_expert_bytes, mut routed_expert_count) = (0u64, 0u64);
        let experts_per_layer = model.config().moe.as_ref().map_or(0, |m| m.experts);
        for t in &model.mapping().index().tensors {
            let bytes = device_tensor_bytes(t, backend);
            total_model_bytes += bytes;
            if routed_expert_tensor(&t.name) {
                routed_expert_bytes += bytes;
                // One stacked tensor holds every expert of its layer: the expert count is its third
                // dimension (gate/up/down are separate tensors, a fused gate/up tensor still has the
                // experts as its third dimension), so the average below divides the routed bytes by
                // the number of experts, not by the number of tensors.
                // The expert count of a layer appears in each of its three projection tensors;
                // count it once per layer (the gate tensor, or the first routed tensor seen).
                if t.name.contains("_gate_exps") || t.name.contains("_gate_up_exps") {
                    routed_expert_count += if t.dimensions.len() >= 3 {
                        // GGUF dimensions are [cols, rows, experts] for stacked expert tensors
                        // in this engine's index (see `TensorInfo`): experts is the last dimension.
                        *t.dimensions.last().unwrap_or(&0)
                    } else {
                        experts_per_layer as u64
                    };
                }
                if t.name.starts_with("blk.") {
                    if t.name.contains(".ffn_") {
                        layer_ffn += bytes;
                    } else {
                        layer_attn += bytes;
                    }
                }
            } else if t.name.starts_with("blk.") {
                if t.name.contains(".ffn_") {
                    layer_ffn += bytes;
                } else {
                    layer_attn += bytes;
                }
            } else if t.name == "output.weight" {
                head_bytes = bytes;
            } else if t.name == "token_embd.weight" {
                tied_head = bytes;
                if backend == "cuda" && matches!(t.type_id, 0 | 1 | 30) {
                    untied_device_embd = bytes;
                }
            }
        }
        // The output projection lives on the device, and CUDA also uploads an untied float token embedding (`ahead_embed`) for
        // asynchronous decode scheduling and large prompt chunks; a float output head is stored as Q6_K.
        let head_out = if head_bytes > 0 { head_bytes } else { tied_head };
        let non_layer_bytes = if head_out >= (hidden * vocab) as u64 * 2 {
            (hidden * vocab) as u64 * 224 / 256
        } else {
            head_out
        } + if head_bytes > 0 { untied_device_embd } else { 0 };
        let layers = total_layers.max(1) as u64;
        // The experts of a mixture-of-experts layer are feed-forward weights like any other: the leading layers keep
        // them on the device, the others run on the host (decode) or stream over PCIe (prompts)
        let ffn_per_layer = layer_ffn / layers;
        let attn_per_layer = layer_attn / layers;
        let bytes_per_layer = attn_per_layer + ffn_per_layer;

        // Scratchpad memory estimate for activations:
        // max_batch * (hidden + ffn + vocab) * 4 bytes
        // residual / norm / attention buffers (about 12 hidden-sized vectors per token with the pool's slack), the gate / up /
        // activation buffers of a feed-forward, and the logits of the few rows that are sampled (not of every prompt token)
        let ff = model.config().ff.max(hidden);
        // batches of host-streamed models (more than 512 tokens) keep more buffers of the pool alive at once
        let (hid_mul, ff_mul) = if max_tokens > 2048 { (36, 20) } else if max_tokens > 512 { (28, 14) } else { (12, 6) };
        let scratchpad_bytes = ((max_tokens * (hidden * hid_mul + ff * ff_mul) + vocab * 16) * 4) as u64;

        // KV cache calculations per layer:
        let block_size = model.block_size();
        let (key_format, value_format) = model.kv_formats();
        // bytes of all layers together: layers differ in KV heads / head width and layers that share a cache add nothing
        let bytes_per_token = crate::kv_geometry::bytes_per_token(model.config(), key_format, value_format);
        // Every layer keeps its KV cache on the device, also when its feed-forward runs on the host
        let kv_block_bytes = (block_size as u64) * bytes_per_token;

        // Backend workspaces, the driver context and padded weight layouts
        let overhead_bytes = (768u64 << 20) + (layer_attn + layer_ffn) / 20 + recurrent_state_bytes(model);
        // Smallest pool worth giving up decode speed for: one full-context sequence. More concurrent sequences share the
        // pool (the scheduler preempts when it runs dry); offloading feed-forward layers to the host costs far more.
        let min_blocks = model.table_stride().max(1) as u64;
        // Device pool when resident: the window (logical pool unchanged).
        let device_min_blocks = window_blocks.map(|w| (w as u64).min(min_blocks)).unwrap_or(min_blocks);
        let fixed = non_layer_bytes + scratchpad_bytes + overhead_bytes + device_min_blocks * kv_block_bytes;

        // Leading layers whose weights are completely on the device; the others keep only their attention there.
        let all_on_device = total_layers as u64 * bytes_per_layer;
        let offload_layers = match gpu_layers_arg {
            Some("auto") | None => {
                if budget_bytes > fixed + all_on_device {
                    total_layers
                } else {
                    let base = fixed + total_layers as u64 * attn_per_layer;
                    // even one full-context sequence does not fit next to the attention weights: keep only attention on
                    // the device and give the KV pool what is left (shorter than the context), as long as it holds a few blocks
                    let floor = non_layer_bytes + scratchpad_bytes + overhead_bytes + total_layers as u64 * attn_per_layer + 64 * kv_block_bytes;
                    match budget_bytes.checked_sub(base) {
                        Some(room) if ffn_per_layer > 0 => ((room / ffn_per_layer) as usize).min(total_layers),
                        Some(_) => total_layers,
                        None if budget_bytes >= floor => 0,
                        None => {
                            return Err(format!(
                                "the attention weights and KV cache of {} do not fit into {:.1} GB of device memory",
                                total_layers,
                                budget_bytes as f64 / 1e9
                            ))
                        }
                    }
                }
            }
            Some(s) => {
                let requested: usize = s
                    .parse()
                    .map_err(|_| format!("invalid --gpu-layers argument '{s}'"))?;
                requested.min(total_layers)
            }
        };

        // Remaining memory for the KV cache
        let weights_on_device =
            non_layer_bytes + total_layers as u64 * attn_per_layer + offload_layers as u64 * ffn_per_layer;
        let reserved_bytes = weights_on_device + scratchpad_bytes + overhead_bytes;

        // Check if Q4_K Marlin dual-weight layout can be enabled without starving the KV cache or forcing layer offload.
        // Marlin layout adds 160 bytes per 256 weights (= 5/8 bytes/element) for 64x256-aligned Q4_K tensors.
        let marlin_q4k_extra = marlin_q4k_extra_bytes(&model.mapping().index().tensors);
        // Dual layout is enabled when:
        // 1. All layers are on device (offload_layers == total_layers).
        // 2. The model has Q4_K weights (marlin_q4k_extra > 0).
        // 3. Free VRAM has room for weights, dual Marlin layout, scratchpad, driver overhead (384 MB), and at least min_blocks KV cache.
        // (the same reserve as without it: the utilization budget, the backend overhead and the recurrent states; the KV pool used to get
        // everything up to the card's free memory here, and a busy step then ran out of memory)
        let marlin_env_disabled = std::env::var_os("FLLM_CUDA_NO_MARLIN_Q4K").is_some()
            || std::env::var_os("FLLM_CUDA_NO_MARLIN").is_some();
        let min_dual_kv_blocks = (model.pool_blocks() / 2).max(min_blocks as usize) as u64;
        let needed_with_marlin = reserved_bytes + marlin_q4k_extra + min_dual_kv_blocks * kv_block_bytes;
        let marlin_q4k_dual = marlin_q4k_allowed
            && !marlin_env_disabled
            && offload_layers == total_layers
            && marlin_q4k_extra > 0
            && budget_bytes >= needed_with_marlin;

        let final_reserved = if marlin_q4k_dual {
            reserved_bytes + marlin_q4k_extra
        } else {
            reserved_bytes
        };
        let final_available_for_kv = budget_bytes.saturating_sub(final_reserved);

        let kv_block_count = match window_blocks {
            // Device holds the window only; the logical pool is model.pool_blocks().
            Some(w) => w.min(model.pool_blocks()),
            None => final_available_for_kv
                .checked_div(kv_block_bytes)
                .map_or(model.pool_blocks(), |blocks| (blocks as usize).min(model.pool_blocks())),
        };
        let kv_cache_bytes = (kv_block_count as u64) * kv_block_bytes;
        let all_reserved = non_layer_bytes + total_layers as u64 * bytes_per_layer + scratchpad_bytes + overhead_bytes
            + if marlin_q4k_dual { marlin_q4k_extra } else { 0 };
        // (of the budget, like the plan itself: counted against the free memory the context came out about a tenth too long, the plan with this
        // context then no longer held every layer and sent feed-forward weights to the host; seen on an integrated GPU with 5.5 GB)
        let all_on_device_kv_blocks = budget_bytes.saturating_sub(all_reserved).checked_div(kv_block_bytes).unwrap_or(0) as usize;

        let total_model_bytes = if marlin_q4k_dual {
            total_model_bytes + marlin_q4k_extra
        } else {
            total_model_bytes
        };

        // The hot-expert slot pool (docs/moe-streaming.md), decided here and only here: when the
        // model does not fit completely and the planner asked for the whole-layer split (`auto`, no
        // explicit --gpu-layers), the bytes that split would spend on the leading layers' experts
        // instead become slots over all routed layers. Attention (and with it the KV), norms,
        // routers, shared experts and the head are already counted in `dense`, so they are placed
        // first; the pool is what the budget leaves after the KV pool the whole-layer plan sized.
        // No reserve is subtracted: the pool buffers are preallocated once at load (the staging
        // copies into existing memory), so there is no promotion slack to reserve. The decoder uses
        // `expert_slots` as it stands (plan and pool agree by construction).
        // A model that fits completely keeps the old plan untouched (`auto` must not change it), and
        // an explicit slot size or percent overrides the count (the artificial budgets of the tests);
        // an explicit size that does not fit the free memory is an error here, at the start, naming
        // the largest possible value, never an out-of-memory later. A backend without the slot
        // operations keeps the whole-layer split.
        let switch = crate::gpu_expert_cache::switch();
        let routed_layer_set: std::collections::BTreeSet<usize> = model
            .mapping()
            .index()
            .tensors
            .iter()
            .filter(|t| routed_expert_tensor(&t.name))
            .filter_map(|t| t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()))
            .collect();
        let routed_layers = routed_layer_set.len();
        let total_routed_experts = (routed_layers as u64 * experts_per_layer as u64) as usize;
        let avg_expert = if routed_expert_count > 0 { routed_expert_bytes / routed_expert_count.max(1) } else { 0 };
        let fits_completely = offload_layers == total_layers && !marlin_q4k_dual;
        let explicit = matches!(switch, crate::gpu_expert_cache::Switch::Bytes(_) | crate::gpu_expert_cache::Switch::Percent(_));
        let slot_ops = slot_plan_supported_for(backend);
        let slot_plan_live = switch != crate::gpu_expert_cache::Switch::Off
            && total_routed_experts > 0
            && avg_expert > 0
            && slot_ops
            && (explicit || !fits_completely)
            && !matches!(gpu_layers_arg, Some(s) if s != "auto")
            && std::env::var_os("FLLM_NO_GPU_EXPERT_SLOTS").is_none();
        let (expert_slots, expert_slot_bytes, expert_share, uses_slots) = if slot_plan_live && (!fits_completely || explicit) {
            let protected_kv = kv_cache_bytes.max(min_blocks * kv_block_bytes);
            let dense_ffn = layer_ffn.saturating_sub(routed_expert_bytes);
            let dense = non_layer_bytes + total_layers as u64 * attn_per_layer + dense_ffn;
            let (auto_slots, _bytes) = expert_slot_budget(budget_bytes, dense, protected_kv, scratchpad_bytes, overhead_bytes, avg_expert, total_routed_experts);
            let slots = match switch {
                crate::gpu_expert_cache::Switch::Bytes(b) => {
                    let want = ((b / avg_expert.max(1)) as usize).min(total_routed_experts);
                    let largest = want.min(auto_slots);
                    if fits_completely {
                        // The whole model is on the device already: an explicit size at or above the
                        // expert total means every expert resident (the pool checks see all of them).
                        if b >= routed_expert_bytes { total_routed_experts } else { largest }
                    } else if want > auto_slots {
                        return Err(format!(
                            "the requested GPU expert cache of {} bytes needs {want} slots, but only {auto_slots} slots ({:.2} GiB) fit into the free device memory of {:.2} GiB (largest possible: {} slots, {} bytes); raise the device memory or lower --gpu-expert-cache",
                            b,
                            (auto_slots as u64 * avg_expert) as f64 / (1u64 << 30) as f64,
                            budget_bytes as f64 / (1u64 << 30) as f64,
                            auto_slots,
                            auto_slots as u64 * avg_expert
                        ));
                    } else {
                        want
                    }
                }
                crate::gpu_expert_cache::Switch::Percent(p) => {
                    let want = ((total_routed_experts as f64 * p / 100.0) as usize).min(total_routed_experts);
                    if !fits_completely && want > auto_slots {
                        return Err(format!(
                            "the requested GPU expert cache of {p}% ({want} slots) does not fit into the free device memory of {:.2} GiB (largest possible: {auto_slots} slots, {:.1}%); raise the device memory or lower --gpu-expert-cache",
                            budget_bytes as f64 / (1u64 << 30) as f64,
                            100.0 * auto_slots as f64 / total_routed_experts.max(1) as f64
                        ));
                    }
                    want
                }
                _ => auto_slots,
            };
            let bytes = slots as u64 * avg_expert;
            let live = slots > 0;
            (if live { slots } else { 0 }, if live { bytes } else { 0 }, if total_routed_experts > 0 { slots as f64 / total_routed_experts as f64 } else { 0.0 }, live)
        } else if slot_plan_live && fits_completely {
            (total_routed_experts, routed_expert_bytes, 1.0, false)
        } else {
            (0, 0, 0.0, false)
        };
        let host_expert_bytes = routed_expert_bytes.saturating_sub(expert_slot_bytes.min(routed_expert_bytes));

        Ok(Self {
            total_vram_bytes: total_vram,
            free_vram_bytes: free_vram,
            budget_bytes,
            utilization: util,
            estimated_model_bytes: total_model_bytes,
            bytes_per_layer,
            non_layer_bytes,
            scratchpad_bytes,
            kv_cache_bytes,
            kv_block_count,
            kv_logical_blocks: model.pool_blocks(),
            all_on_device_kv_blocks,
            offload_layers,
            total_layers,
            marlin_q4k_dual,
            marlin_q4k_extra_bytes: marlin_q4k_extra,
            expert_slots,
            expert_slot_bytes,
            expert_bytes_total: routed_expert_bytes,
            expert_total: total_routed_experts,
            expert_share,
            uses_slots,
            host_expert_bytes,
            kv_resident_window_bytes: window_blocks.map_or(0, |w| w as u64 * kv_block_bytes),
            kv_resident_host_bytes: window_blocks.map_or(0, |_| model.pool_blocks() as u64 * kv_block_bytes),
            kv_resident_freed_bytes: window_blocks.map_or(0, |w| (model.pool_blocks().saturating_sub(w) as u64) * kv_block_bytes),
            kv_resident_complete_fits: window_blocks.is_none(),
        })
    }

    /// Compute a per-device memory plan for tensor and pipeline parallel configurations.
    /// Each rank only accounts for its share of attention / FFN weights and pipeline layers.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_sharded(
        model: &GgufModel,
        free_vram: u64,
        total_vram: u64,
        utilization: f64,
        gpu_layers_arg: Option<&str>,
        max_tokens: usize,
        tp: usize,
        pp: usize,
        stage: usize,
    ) -> Result<Self, String> {
        let tp = tp.max(1);
        let pp = pp.max(1);
        let mut plan = Self::plan(model, free_vram, total_vram, utilization, gpu_layers_arg, max_tokens)?;
        
        // Scale layer weights by TP (each rank holds 1/TP of attention and FFN projection columns/rows)
        plan.bytes_per_layer /= tp as u64;
        
        // Pipeline stages divide the model layers
        let stage_layers = (plan.total_layers / pp) + usize::from(stage < (plan.total_layers % pp));
        plan.total_layers = stage_layers;
        plan.offload_layers = plan.offload_layers.min(stage_layers);
        plan.estimated_model_bytes = (plan.non_layer_bytes / tp as u64) + (plan.bytes_per_layer * plan.offload_layers as u64);

        // KV cache budget per rank: KV heads are sharded by TP
        plan.kv_cache_bytes /= tp as u64;
        Ok(plan)
    }

}

/// One device of a layer split (pipeline stages over several devices) as the memory planner sees it.
#[derive(Clone, Debug)]
pub struct PipelineDevice {
    /// `cuda:0 (NVIDIA RTX 2000 Ada)` for log lines.
    pub label: String,
    /// Memory the stage may use: the free memory times the utilisation (host memory for the CPU).
    pub budget_bytes: u64,
    /// Relative speed of reading weights (GB/s, or a user ratio): the share of weights follows it.
    pub speed: f64,
}

/// What one stage of a layer split holds.
#[derive(Clone, Debug)]
pub struct PipelineStage {
    pub device: usize,
    pub layers: std::ops::Range<usize>,
    pub weight_bytes: u64,
    /// Output head (last stage only).
    pub head_bytes: u64,
    /// KV cache of the common pool in this stage.
    pub kv_cache_bytes: u64,
    pub scratchpad_bytes: u64,
    pub budget_bytes: u64,
    /// KV blocks this stage alone could hold.
    pub max_kv_blocks: u64,
}

/// The split of a model over several devices and the KV pool they share (one block table: the pool has as many blocks as the smallest
/// stage can hold).
#[derive(Clone, Debug)]
pub struct PipelinePlan {
    pub stages: Vec<PipelineStage>,
    pub kv_blocks: usize,
    pub total_layers: usize,
    /// Blocks of a full-context sequence the plan had to give up (0: the requested context fits).
    pub context_blocks: usize,
}

impl PipelinePlan {
    pub fn ranges(&self) -> Vec<std::ops::Range<usize>> {
        self.stages.iter().map(|s| s.layers.clone()).collect()
    }
}

/// Sizes of the model for the layer-split planner: the weights and cache of every layer, the output head, and the fixed share of each
/// device (driver context, scratch, padded weight layouts are folded into the layer sizes).
pub fn pipeline_sizes(model: &GgufModel, max_tokens: usize, min_kv_blocks: u64) -> crate::parallel::split::ModelSizes {
    let layers = model.layer_count();
    let hidden = model.hidden_size();
    let vocab = model.vocab_size();
    let mut layer_bytes = vec![0u64; layers];
    let (mut head_bytes, mut tied_head) = (0u64, 0u64);
    for t in &model.mapping().index().tensors {
        let bytes = tensor_bytes(t);
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some(index) = rest.split('.').next().and_then(|n| n.parse::<usize>().ok()).filter(|&n| n < layers) {
                layer_bytes[index] += bytes;
            }
        } else if t.name == "output.weight" {
            head_bytes = bytes;
        } else if t.name == "token_embd.weight" {
            tied_head = bytes;
        }
    }
    let head = if head_bytes > 0 { head_bytes } else { tied_head };
    let head_bytes = if head >= (hidden * vocab) as u64 * 2 { (hidden * vocab) as u64 * 224 / 256 } else { head };
    // padded device layouts and backend workspaces: the single-device planner reserves a twentieth of the weights, and the recurrent
    // states of hybrid models are spread over the layers
    let recurrent = recurrent_state_bytes(model) / layers.max(1) as u64;
    for b in &mut layer_bytes {
        *b += *b / 20 + recurrent;
    }
    let ff = model.config().ff.max(hidden);
    let (hid_mul, ff_mul) = if max_tokens > 2048 { (36, 20) } else if max_tokens > 512 { (28, 14) } else { (12, 6) };
    let scratchpad_bytes = ((max_tokens * (hidden * hid_mul + ff * ff_mul) + vocab * 16) * 4) as u64;
    let (key_format, value_format) = model.kv_formats();
    let block_size = model.block_size() as u64;
    let kv_block_bytes = (0..layers)
        .map(|l| block_size * crate::kv_geometry::bytes_per_token_layer(model.config(), l, key_format, value_format))
        .collect();
    crate::parallel::split::ModelSizes {
        layer_bytes,
        kv_block_bytes,
        head_bytes,
        fixed_bytes: (768u64 << 20) + scratchpad_bytes,
        min_kv_blocks,
        // the split tries to leave room for a window of 4096 tokens (or one full context, if that is longer); the rest of the memory goes into
        // the pool up to the size the server asked for
        wanted_kv_blocks: (model.pool_blocks() as u64).min(min_kv_blocks.max(256)),
        pool_blocks: model.pool_blocks() as u64,
    }
}

/// Splits `model` into `devices.len()` contiguous stages and sizes the shared KV pool. When even one sequence of the full context does
/// not fit next to the weights, the context is given up in steps (the plan then reports how many blocks a sequence gets; the caller
/// lowers the context to it), down to 64 blocks.
pub fn plan_pipeline(model: &GgufModel, devices: &[PipelineDevice], max_tokens: usize) -> Result<PipelinePlan, String> {
    let split_devices: Vec<crate::parallel::split::SplitDevice> = devices
        .iter()
        .map(|d| crate::parallel::split::SplitDevice { label: d.label.clone(), budget_bytes: d.budget_bytes, speed: d.speed })
        .collect();
    let stride = model.table_stride().max(1) as u64;
    let mut last_error = String::new();
    for min_blocks in [stride, 512, 256, 64] {
        if min_blocks > stride {
            continue;
        }
        let sizes = pipeline_sizes(model, max_tokens, min_blocks);
        match crate::parallel::split::plan_split(&split_devices, &sizes) {
            Ok(split) => {
                let stages = split
                    .stages
                    .iter()
                    .map(|s| PipelineStage {
                        device: s.device,
                        layers: s.layers.clone(),
                        weight_bytes: s.weight_bytes,
                        head_bytes: s.head_bytes,
                        kv_cache_bytes: s.kv_block_bytes * split.kv_blocks,
                        scratchpad_bytes: sizes.fixed_bytes - (768u64 << 20),
                        budget_bytes: s.budget_bytes,
                        max_kv_blocks: s.max_kv_blocks,
                    })
                    .collect();
                return Ok(PipelinePlan {
                    stages,
                    kv_blocks: split.kv_blocks as usize,
                    total_layers: sizes.layer_bytes.len(),
                    context_blocks: if min_blocks < stride { min_blocks as usize } else { 0 },
                });
            }
            Err(e) => last_error = e,
        }
    }
    Err(last_error)
}

/// The split of a model over the devices of `--device a,b,c`, with what the planner knew about each device (for the log, `fllm-rs
/// devices --split` and the Studio).
#[derive(Clone, Debug)]
pub struct DeviceListPlan {
    pub plan: PipelinePlan,
    /// One entry per pipeline stage (a tensor-parallel group counts as one).
    pub stages: Vec<PipelineDevice>,
    /// One entry per listed device.
    pub devices: Vec<crate::devices::PlanningDevice>,
}

impl DeviceListPlan {
    /// The lines the log and `fllm-rs devices --split` print.
    pub fn describe(&self, block_size: usize) -> Vec<String> {
        let mut lines = vec![format!(
            "Layer split over {} stage(s): shared KV pool of {} blocks ({} tokens); each stage holds the cache of its own layers",
            self.plan.stages.len(),
            self.plan.kv_blocks,
            self.plan.kv_blocks * block_size
        )];
        for d in &self.devices {
            lines.push(format!(
                "  device {}: {:.2} GB of {:.2} GB usable | read speed {:.0} GB/s ({})",
                d.label,
                d.budget_bytes as f64 / 1e9,
                d.total_bytes as f64 / 1e9,
                d.speed_gbs,
                if d.speed_known { "reported or measured" } else { "estimate for this kind of device" }
            ));
        }
        for (n, stage) in self.plan.stages.iter().enumerate() {
            lines.push(format!(
                "  stage {n}: {} layers {}..{} of {} | weights {:.2} GB{} | KV cache {:.2} GB | scratch {:.0} MB | budget {:.2} GB",
                self.stages[stage.device].label,
                stage.layers.start,
                stage.layers.end,
                self.plan.total_layers,
                (stage.weight_bytes + stage.head_bytes) as f64 / 1e9,
                if stage.head_bytes > 0 { format!(" (output head {:.2} GB)", stage.head_bytes as f64 / 1e9) } else { String::new() },
                stage.kv_cache_bytes as f64 / 1e9,
                stage.scratchpad_bytes as f64 / 1e6,
                stage.budget_bytes as f64 / 1e9
            ));
        }
        lines
    }
}

/// Plan the split of `model` over `list` (backend and number of each device, in pipeline order; `tp` devices form one stage).
/// `split_ratio` (`--tensor-split`) replaces the estimated speeds; `reserve_first` takes memory away from the first device (a draft model).
pub fn plan_device_list(
    model: &GgufModel,
    list: &[(String, usize)],
    tp: usize,
    utilization: f64,
    split_ratio: &[f64],
    reserve_first: u64,
    max_tokens: usize,
) -> Result<DeviceListPlan, String> {
    let tp = tp.max(1);
    let mut devices = Vec::new();
    for (n, (backend, index)) in list.iter().enumerate() {
        let mut d = crate::devices::planning_device(backend, *index, utilization)?;
        if n == 0 {
            d.budget_bytes = d.budget_bytes.saturating_sub(reserve_first);
        }
        devices.push(d);
    }
    // a tensor-parallel group of `tp` devices is one pipeline stage: equal shards, so it holds `tp` times the smallest budget and reads
    // `tp` times as fast as its slowest member
    let stages: Vec<PipelineDevice> = devices
        .chunks(tp)
        .enumerate()
        .map(|(stage, group)| PipelineDevice {
            label: group.iter().map(|d| d.label.clone()).collect::<Vec<_>>().join(" + "),
            budget_bytes: group.iter().map(|d| d.budget_bytes).min().unwrap_or(0) * group.len() as u64,
            speed: group
                .iter()
                .enumerate()
                .map(|(k, d)| split_ratio.get(stage * tp + k).copied().unwrap_or(d.speed_gbs))
                .fold(f64::MAX, f64::min)
                * group.len() as f64,
        })
        .collect();
    let plan = plan_pipeline(model, &stages, max_tokens)?;
    Ok(DeviceListPlan { plan, stages, devices })
}

/// Device memory of the recurrent states/// Device memory of the recurrent states (Gated DeltaNet, Mamba-2, Mamba-1 layers): the decoder keeps up to two states per sequence slot
/// (`state_capacity`), each holding every recurrent layer. They are allocated while the server runs, so the KV pool must leave room for
/// them (16 sequences of Qwen3.5-2B need about 600 MB; without the reserve the pool took the whole card and the first busy step failed).
pub fn recurrent_state_bytes(model: &crate::model::GgufModel) -> u64 {
    let cfg = model.config();
    let mut layers = std::collections::BTreeSet::new();
    for t in &model.mapping().index().tensors {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if t.name.contains(".ssm_") || t.name.contains(".xlstm_q.") || t.name.contains(".rglru_x.") {
                if let Some(index) = rest.split('.').next().and_then(|n| n.parse::<usize>().ok()) {
                    layers.insert(index);
                }
            }
        }
    }
    if layers.is_empty() {
        return 0;
    }
    let per_layer = if let Some(d) = &cfg.delta {
        let conv_dim = 2 * d.k_heads * d.k_dim + d.v_heads * d.v_dim;
        d.v_heads * d.k_dim * d.v_dim * 4 + conv_dim * d.conv_kernel.saturating_sub(1) * 4
    } else if let Some(m) = &cfg.mamba {
        m.inner * m.state * 4 + (m.inner + 2 * m.groups * m.state) * m.conv_kernel.saturating_sub(1) * 4
    } else if let Some(m) = &cfg.mamba1 {
        m.inner * m.state * 4 + m.inner * m.conv_kernel.saturating_sub(1) * 4
    } else if let Some(rg) = &cfg.rglru {
        rg.width * rg.kernel * 4
    } else if cfg.xlstm.is_some() {
        // heads x (matrix dqk x dv + normaliser dqk + stabiliser), the query width read from the first query projection
        let rows = model.mapping().index().tensors.iter().find(|t| t.name.ends_with(".xlstm_q.weight")).and_then(|t| t.dimensions.get(1).copied()).unwrap_or(0) as usize;
        let heads = cfg.heads.max(1);
        let (dqk, dv) = (rows / heads, cfg.hidden / heads);
        heads * (dqk * dv + dqk + 1) * 4
    } else {
        0
    };
    (layers.len() * per_layer.next_multiple_of(256) * model.max_sequences().max(1) * 2) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel::fixture::{scratch_path, TinySpec};

    fn model(case: &str) -> GgufModel {
        let path = scratch_path(&format!("memory-{case}"));
        TinySpec::named(case).unwrap().write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        model
    }

    fn device(label: &str, gb: f64, speed: f64) -> PipelineDevice {
        PipelineDevice { label: label.to_owned(), budget_bytes: (gb * 1e9) as u64, speed }
    }

    #[test]
    fn the_sizes_add_up_to_the_file_and_the_cache() {
        let model = model("llama-q4k");
        let sizes = pipeline_sizes(&model, 512, 4);
        assert_eq!(sizes.layer_bytes.len(), model.layer_count());
        assert!(sizes.layer_bytes.iter().all(|&b| b > 0));
        let (key, value) = model.kv_formats();
        let per_token = crate::kv_geometry::bytes_per_token(model.config(), key, value);
        assert_eq!(sizes.kv_block_bytes.iter().sum::<u64>(), per_token * model.block_size() as u64);
        assert!(sizes.head_bytes > 0 && sizes.fixed_bytes > 768 << 20);
    }

    #[test]
    fn a_model_is_split_over_one_to_four_devices() {
        let model = model("llama-q4k");
        for n in 1..=4usize {
            let devices: Vec<_> = (0..n).map(|i| device(&format!("d{i}"), 4.0, 400.0)).collect();
            let plan = plan_pipeline(&model, &devices, 512).unwrap_or_else(|e| panic!("{n} devices: {e}"));
            assert_eq!(plan.stages.len(), n);
            let mut next = 0;
            for stage in &plan.stages {
                assert_eq!(stage.layers.start, next);
                assert!(!stage.layers.is_empty());
                next = stage.layers.end;
            }
            assert_eq!(next, model.layer_count());
            assert!(plan.kv_blocks >= 1);
            assert!(plan.stages.last().unwrap().head_bytes > 0);
            assert!(plan.stages.iter().rev().skip(1).all(|s| s.head_bytes == 0));
        }
    }

    #[test]
    fn faster_devices_take_more_layers_and_small_budgets_are_refused() {
        let model = model("llama-q4k");
        let plan = plan_pipeline(&model, &[device("fast", 4.0, 900.0), device("slow", 4.0, 100.0)], 512).unwrap();
        assert!(plan.stages[0].layers.len() >= plan.stages[1].layers.len());
        let error = plan_pipeline(&model, &[device("tiny0", 0.2, 400.0), device("tiny1", 0.2, 400.0)], 512).unwrap_err();
        assert!(error.contains("does not fit"), "{error}");
        // more devices than layers
        let many: Vec<_> = (0..9).map(|i| device(&format!("d{i}"), 2.0, 100.0)).collect();
        assert!(plan_pipeline(&model, &many, 512).unwrap_err().contains("every device needs at least one layer"));
    }

    #[test]
    fn a_device_that_shares_the_host_ram_plans_with_what_the_system_has_left() {
        let gib = 1u64 << 30;
        // 64 GiB machine: reserve 2 GiB; the device's own figure (it reports about half of the RAM) and the system's free memory both cap the plan
        assert_eq!(unified_host_reserve(64 * gib), 2 * gib);
        assert_eq!(unified_host_reserve(8 * gib), 512 << 20);
        assert_eq!(unified_device_budget(32 * gib, 50 * gib, 64 * gib), 32 * gib);
        assert_eq!(unified_device_budget(32 * gib, 10 * gib, 64 * gib), 8 * gib);
        assert_eq!(unified_device_budget(32 * gib, gib / 4, 64 * gib), 0);
        // a 76 GB model on a 64 GiB machine is larger than the memory it has; one that fits is not
        assert!(unified_oversubscription(76 * gib, 64 * gib) > 0);
        assert_eq!(unified_oversubscription(40 * gib, 64 * gib), 0);
    }

    #[test]
    fn the_marlin_copy_of_an_expert_tensor_is_counted_for_every_expert() {
        let tensor_named = |name: &str, type_id: u32, dimensions: &[u64]| fllm_gguf_probe::TensorInfo {
            name: name.into(),
            dimensions: dimensions.to_vec(),
            type_id,
            data_offset: 0,
            payload_len: 0,
        };
        let tensor = |type_id: u32, dimensions: &[u64]| tensor_named("blk.0.ffn_up.weight", type_id, dimensions);
        // one dense matrix: 2048 x 768 weights, 5/8 byte each (768 is a whole number of 256-row blocks)
        let one = marlin_q4k_extra_bytes(&[tensor(12, &[2048, 768])]);
        assert_eq!(one, 2048 * 768 * 5 / 8);
        // shared experts still use upload_linear and get dual Marlin
        assert_eq!(marlin_q4k_extra_bytes(&[tensor_named("blk.0.ffn_up_shexp.weight", 12, &[2048, 768])]), one);
        // routed experts stacked in 3D+ or per-expert 2D names stay raw without Marlin duplication
        assert_eq!(marlin_q4k_extra_bytes(&[tensor_named("blk.0.ffn_up_exps.weight", 12, &[2048, 768, 128])]), 0);
        assert_eq!(marlin_q4k_extra_bytes(&[tensor_named("blk.0.ffn_up_exp.0.weight", 12, &[2048, 768])]), 0);
        // tensors the backend leaves alone: another format, columns not a multiple of 64, rows not a multiple of 256, a vector
        assert_eq!(marlin_q4k_extra_bytes(&[tensor(14, &[2048, 768]), tensor(12, &[2050, 768]), tensor(12, &[2048, 700]), tensor(12, &[2048])]), 0);
        // the sum over tensors counts only dense/shared 2D tensors
        assert_eq!(
            marlin_q4k_extra_bytes(&[tensor(12, &[2048, 768]), tensor_named("blk.0.ffn_up_exps.weight", 12, &[2048, 768, 128])]),
            one
        );
    }

    #[test]
    fn vulkan_counts_expanded_formats_with_their_device_size() {
        let tensor = |type_id: u32, dimensions: &[u64]| fllm_gguf_probe::TensorInfo {
            name: "blk.0.ffn_up_exps.weight".into(),
            dimensions: dimensions.to_vec(),
            type_id,
            data_offset: 0,
            payload_len: 0,
        };
        // Q8_K with 256-wide blocks: 292 bytes per block in the file, a Q5_K block of 180 bytes on Vulkan
        let q8k = tensor(15, &[2560, 640, 512]);
        assert_eq!(tensor_bytes(&q8k), 2560 * 640 * 512 / 256 * 292);
        assert_eq!(device_tensor_bytes(&q8k, "vulkan"), 2560 * 640 * 512 / 256 * 180);
        // rows that are not whole 256-value blocks are stored as binary16
        let q8_1 = tensor(9, &[640, 2560, 512]);
        assert_eq!(device_tensor_bytes(&q8_1, "vulkan"), 640 * 2560 * 512 * 2);
        // the IQ1 / IQ2 / IQ3 families have Vulkan shaders: the stored size (98 bytes per 256 values for IQ3_XXS), plus the padding of IQ3_S and IQ1_M
        let iq3 = tensor(18, &[2560, 640, 512]);
        assert_eq!(tensor_bytes(&iq3), 2560 * 640 * 512 / 256 * 98);
        assert_eq!(device_tensor_bytes(&iq3, "vulkan"), tensor_bytes(&iq3));
        for (id, file, device) in [(16u32, 66u64, 66u64), (17, 74, 74), (22, 82, 82), (19, 50, 50), (21, 110, 112), (29, 56, 58)] {
            let t = tensor(id, &[2560, 640, 512]);
            assert_eq!(tensor_bytes(&t), 2560 * 640 * 512 / 256 * file);
            assert_eq!(device_tensor_bytes(&t, "vulkan"), 2560 * 640 * 512 / 256 * device, "type {id}");
        }
        // Q2_0 has Vulkan shaders: the stored size (18 bytes per 64 values)
        let q2_0 = tensor(42, &[640, 2560, 512]);
        assert_eq!(device_tensor_bytes(&q2_0, "vulkan"), 640 * 2560 * 512 / 64 * 18);
        // formats with a kernel, and every format on a backend that reads it, keep the stored size
        let q4k = tensor(12, &[2560, 640, 512]);
        // the planar layouts of the K-quants differ from the file blocks by a few bytes per block (Q4_K 148 instead of 144, Q6_K 212 instead of 224)
        assert_eq!(device_tensor_bytes(&q4k, "vulkan"), 2560 * 640 * 512 / 256 * 148);
        assert_eq!(device_tensor_bytes(&tensor(14, &[2560, 640, 512]), "vulkan"), 2560 * 640 * 512 / 256 * 212);
        assert_eq!(device_tensor_bytes(&iq3, "cuda"), tensor_bytes(&iq3));
        assert_eq!(device_weight_bytes(&[q8k.clone(), q4k.clone()], "vulkan"), device_tensor_bytes(&q8k, "vulkan") + device_tensor_bytes(&q4k, "vulkan"));
    }


    #[test]
    fn the_pin_budget_follows_the_model() {
        let gib = 1u64 << 30;
        for (ram, model, want_all) in [(16 * gib, 4 * gib, true), (16 * gib, 40 * gib, false), (64 * gib, 4 * gib, true), (64 * gib, 40 * gib, true), (64 * gib, 100 * gib, false), (128 * gib, 100 * gib, true), (128 * gib, 40 * gib, true)] {
            let got = pin_budget_for(model, ram, None);
            if want_all {
                assert_eq!(got, model, "RAM {ram} model {model}: a model that fits keeps full pinning");
            } else {
                assert!(got < model && got <= ram, "RAM {ram} model {model}: bounded part {got}");
                assert!(got >= 2 * gib, "RAM {ram} model {model}: at least 2 GiB bounded part, got {got}");
            }
        }
        // a quarter of the free RAM is the bounded part below the cap
        assert_eq!(pin_budget_for(100 * gib, 64 * gib, None), 16 * gib);
        assert_eq!(pin_budget_for(40 * gib, 16 * gib, None), 4 * gib);
        // explicit wins, 0 disables
        assert_eq!(pin_budget_for(4 * gib, 64 * gib, Some(512)), 512 << 20);
        assert_eq!(pin_budget_for(4 * gib, 64 * gib, Some(0)), 0);
    }

    /// Every Stream/Backend method the slot path calls must be implemented by the CUDA backend:
    /// checked against the Rust sources (the method name appears as an impl) and, for the extern
    /// "C" kernels behind them, against the .cu/.h files with their argument counts. The same
    /// scan runs for HIP, Vulkan and Metal: where an operation is missing the slot plan must be
    /// off (`slot_plan_supported_for` / `moe_slot_ops_supported`), never a failure at first token.
    #[test]
    fn every_slot_path_operation_is_implemented_or_the_plan_is_off() {
        let root = pathlib_root();
        let read = |rel: &str| -> String { std::fs::read_to_string(root.join(rel)).unwrap_or_default() };
        let join_all = |files: &[&str]| files.iter().map(|f| read(f)).collect::<Vec<_>>().join("\n");
        // Stream/Backend methods the slot path needs (moe_slots_forward and its helpers).
        let methods = [
            "fn moe_route_ex(", "fn moe_align_masked_host(", "fn moe_grouped_linear(", "fn moe_combine_ex(",
            "fn moe_gate_scale(", "fn upload_pointer_table_opt(", "fn upload_bias_table_opt(",
            "fn write_pool_entry(", "fn write_table_entries(", "fn allocate_buffer(", "fn upload_weight(",
            "fn upload_expert_weight(", "fn moe_slot_ops_supported(",
        ];
        let cuda_rs = join_all(&["rust/engine/src/backend/cuda.rs", "rust/engine/src/backend/cuda/moe.rs"]);
        for m in methods {
            assert!(cuda_rs.contains(m), "CUDA backend does not implement {m}");
        }
        // extern "C" names + argument counts against .cu and .h.
        let externs: &[(&str, &[&str])] = &[
            ("fllm_cuda_moe_route2", &["rust/engine/cuda/moe.cu", "rust/engine/cuda/fllm_cuda.h", "rust/engine/cuda/api.cu"]),
            ("fllm_cuda_moe_align_masked", &["rust/engine/cuda/moe.cu", "rust/engine/cuda/fllm_cuda.h", "rust/engine/cuda/api.cu"]),
            ("fllm_cuda_moe_grouped", &["rust/engine/cuda/moe_marlin.cu", "rust/engine/cuda/moe.cu", "rust/engine/cuda/fllm_cuda.h", "rust/engine/cuda/api.cu"]),
            ("fllm_cuda_moe_combine2", &["rust/engine/cuda/moe.cu", "rust/engine/cuda/fllm_cuda.h", "rust/engine/cuda/api.cu"]),
            ("fllm_cuda_moe_gate_scale", &["rust/engine/cuda/moe.cu", "rust/engine/cuda/fllm_cuda.h", "rust/engine/cuda/api.cu"]),
        ];
        let count_args = |decl: &str| -> Option<usize> {
            let open = decl.find('(')?;
            let close = decl.rfind(')')?;
            let inner = decl[open + 1..close].trim();
            if inner.is_empty() || inner == "void" { return Some(0) }
            Some(inner.matches(',').count() + 1)
        };
        let decl_of = |text: &str, name: &str| -> Option<String> {
            // First declaration/definition of `name(` up to its semicolon or opening brace.
            let hay: Vec<char> = text.chars().collect();
            let needle: Vec<char> = format!("{name}(").chars().collect();
            let mut at = 0usize;
            while at + needle.len() <= hay.len() {
                let window: String = hay[at..at + needle.len()].iter().collect();
                if window == format!("{name}(") {
                    let start = hay[..at].iter().rposition(|&c| c == ';' || c == '{' || c == '}').map(|p| p + 1).unwrap_or(0);
                    let mut end = at;
                    while end < hay.len() && hay[end] != ';' && hay[end] != '{' { end += 1; }
                    return Some(hay[start..end].iter().collect());
                }
                at += 1;
            }
            None
        };
        for (name, files) in externs {
            let mut counts = Vec::new();
            for f in *files {
                let text = read(f);
                // gather every declaration of this name in the file (definition in .cu counts too)
                let mut from = 0usize;
                let bytes = text.as_bytes();
                while let Some(rel) = text[from..].find(&format!("{name}(")) {
                    let abs = from + rel;
                    let start = text[..abs].rfind([';', '{', '}']).map(|p| p + 1).unwrap_or(0);
                    let mut end = abs;
                    while end < bytes.len() && bytes[end] != b';' && bytes[end] != b'{' { end += 1; }
                    if let Some(n) = count_args(&text[start..end]) { counts.push(n); }
                    from = abs + name.len() + 1;
                }
                let _ = decl_of(&text, name);
            }
            assert!(!counts.is_empty(), "{name} missing from cuda sources");
            assert!(counts.iter().all(|&n| n == counts[0]), "{name}: argument counts {counts:?} disagree between .cu/.h/Rust declarations");
        }
        // HIP forwards to the CUDA backend but its kernel library stubs the grouped operations:
        // the gate must say off there.
        let hip = join_all(&["rust/engine/src/backend/hip/backend.rs"]);
        assert!(hip.contains("fn moe_slot_ops_supported("), "HIP backend must answer the slot gate");
        assert!(!slot_plan_supported_for("hip"), "HIP slot plan must stay off");
        // Vulkan and Metal implement neither the masked sort nor the hole tables: off.
        assert!(!slot_plan_supported_for("vulkan"));
        assert!(!slot_plan_supported_for("metal"));
        let vk = join_all(&["rust/engine/src/backend/vulkan/backend.rs", "rust/engine/src/backend/vulkan/stream.rs"]);
        let metal = join_all(&["rust/engine/src/backend/metal/backend.rs", "rust/engine/src/backend/metal/stream/moe.rs", "rust/engine/src/backend/metal/stream.rs"]);
        for (label, text) in [("vulkan", &vk), ("metal", &metal)] {
            assert!(!text.contains("fn moe_align_masked_host("), "{label} unexpectedly implements the masked sort");
            assert!(!text.contains("fn upload_pointer_table_opt("), "{label} unexpectedly implements hole tables");
        }
        assert!(slot_plan_supported_for("cuda"));
    }

    fn pathlib_root() -> std::path::PathBuf {
        // The workspace root from this file's location (rust/engine/src/backend/memory.rs).
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap_or_else(|_| std::path::PathBuf::from("."))
    }

    #[test]
    fn resident_window_never_shrinks_context_or_logical_pool() {
        // Model that does not fit whole: with a window the plan must keep
        // the logical pool and context, and put at least as many layers
        // on the device as without the option.
        let model = model("llama-q4k");
        let free = 900u64 << 20;
        let plain = MemoryPlan::plan_for_device(&model, free, free, 0.9, None, 512, "cuda").unwrap();
        let windowed = MemoryPlan::plan_for_device_windowed(&model, free, free, 0.9, None, 512, "cuda", Some(4)).unwrap();
        assert_eq!(windowed.kv_logical_blocks, model.pool_blocks(), "logical pool unchanged by window");
        assert_eq!(windowed.kv_block_count, 4.min(model.pool_blocks()), "device count is the window");
        let d_plain = serve_plan_decision(&plain, model.table_stride(), model.pool_blocks(), false, true);
        let d_res = serve_plan_decision(&windowed, model.table_stride(), model.pool_blocks(), true, true);
        assert!(!d_res.lower_context && !d_res.cut_pool, "resident must not lower context or cut pool: {d_res:?} vs plain {d_plain:?}");
        assert!(windowed.offload_layers >= plain.offload_layers, "window frees bytes for weights: {} vs {}", windowed.offload_layers, plain.offload_layers);
        assert!(windowed.kv_resident_freed_bytes > 0 || model.pool_blocks() <= 4);
    }

    #[test]
    fn resident_window_keeps_context_even_when_all_on_device_context_exists() {
        // The shape that used to lose: window on, some layers still off the
        // device, and all_on_device_kv_blocks >= 256. Without the window the
        // decision lowers the context for speed; with it, it must not.
        let model = model("llama-q4k");
        let free = 900u64 << 20;
        let windowed = MemoryPlan::plan_for_device_windowed(&model, free, free, 0.9, None, 512, "cuda", Some(4)).unwrap();
        let mut windowed = windowed;
        windowed.offload_layers = windowed.total_layers.saturating_sub(1);
        windowed.all_on_device_kv_blocks = 1024;
        let plain = { let mut p = windowed.clone(); p.kv_block_count = model.pool_blocks(); p };
        let d_plain_auto = serve_plan_decision(&plain, model.table_stride(), model.pool_blocks(), false, true);
        let d_plain_ctx = serve_plan_decision(&plain, model.table_stride(), model.pool_blocks(), false, false);
        let d_res = serve_plan_decision(&windowed, model.table_stride(), model.pool_blocks(), true, true);
        assert!(d_plain_auto.lower_context, "speed_first lowers without a window (all-on-device ctx?): {d_plain_auto:?}");
        assert!(!d_plain_ctx.lower_context, "explicit --ctx keeps the long window: {d_plain_ctx:?}");
        assert!(!d_res.lower_context && !d_res.cut_pool, "resident must never lower the context it exists to keep: {d_res:?}");
    }

}
