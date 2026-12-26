use crate::{
    gguf::{self, Meta, OutTensor},
    packed_quant::{Fp8Format, PackedData, ScaleType},
    plan::{Family, Mapped, Plan},
    safetensors::{self, Tensor},
    CheckpointError,
};
use crate::quantize::QType;
use crate::requant::{layer_count, quantize_tensor_into, target_kind, Preset};
use fllm_gguf_probe::{GgufIndex, MappedGguf, TensorInfo};
use serde_json::{Map, Value};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputDType {
    Preserve,
    F16,
    F32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecHeadKind {
    Eagle,
    Eagle3,
    Medusa,
}

impl SpecHeadKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "eagle" => Some(Self::Eagle),
            "eagle3" | "eagle-3" => Some(Self::Eagle3),
            "medusa" => Some(Self::Medusa),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::Eagle => "eagle",
            Self::Eagle3 => "eagle3",
            Self::Medusa => "medusa",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ConvertOptions {
    pub output_dtype: OutputDType,
    pub overwrite: bool,
    pub spec_head: Option<SpecHeadKind>,
}
impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            output_dtype: OutputDType::Preserve,
            overwrite: false,
            spec_head: None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct ConversionReport {
    pub architecture: String,
    pub tensors_written: usize,
    pub bytes_written: u64,
    pub skipped_tensors: Vec<String>,
    pub output: PathBuf,
}
#[derive(Clone, Debug)]
pub struct TensorSummary {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
}
#[derive(Clone, Debug)]
pub struct CheckpointInventory {
    pub tensors: Vec<TensorSummary>,
    pub formats: Vec<String>,
}

/// List safe dense tensor headers without loading tensor payloads into heap buffers.
pub fn inspect_checkpoint(input: &Path) -> Result<CheckpointInventory, CheckpointError> {
    let tensors = safetensors::read_checkpoint(input)?;
    let safetensors_present = if input.is_file() {
        input.extension().is_some_and(|x| x == "safetensors")
    } else {
        input.join("model.safetensors").is_file()
            || input.join("model.safetensors.index.json").is_file()
            || std::fs::read_dir(input)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .any(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
    };
    let format = if safetensors_present {
        "safetensors"
    } else {
        "pytorch_zip"
    };
    Ok(CheckpointInventory {
        tensors: tensors
            .into_iter()
            .map(|t| TensorSummary {
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
            })
            .collect(),
        formats: vec![format.into()],
    })
}

/// What `check_config` found out about a checkpoint without reading any weights.
#[derive(Clone, Debug)]
pub struct ConfigCheck {
    /// GGUF architecture name the checkpoint converts to (`llama`, `qwen3`, ...).
    pub architecture: String,
    /// `none` for unquantized checkpoints, else `awq`, `gptq`, `fp8`, `nvfp4`, `int4`, `int8`, `exl2` or `exl3`.
    pub quantization: String,
}

/// Read only `config.json` (and `hf_quant_config.json`) of a checkpoint directory and report whether `convert` supports
/// its architecture and quantization. Fails with the reason when it does not, before any weights are fetched.
pub fn check_config(root: &Path) -> Result<ConfigCheck, CheckpointError> {
    let mut cfg: Value = crate::mistral_native::read_config(root)?;
    if let Some(q) = modelopt_quant_config(root)? {
        if cfg.get("quantization_config").is_none_or(Value::is_null) {
            cfg["quantization_config"] = q;
        }
    }
    let quantization = match quantization(&cfg)? {
        Quantization::Dense => "none",
        Quantization::Exl2 => "exl2",
        Quantization::Exl3 => "exl3",
        Quantization::Gptq { .. } => "gptq",
        Quantization::Awq { .. } => "awq",
        Quantization::Fp8 => "fp8",
        Quantization::Nvfp4 => "nvfp4",
        Quantization::CtPacked { bits: 4, .. } => "int4",
        Quantization::CtPacked { .. } | Quantization::CtInt8 { .. } => "int8",
        Quantization::CtAffine { bits: 4, .. } => "int4",
        Quantization::CtAffine { .. } => "int8",
        Quantization::Mxfp4 | Quantization::CtMxfp4 => "mxfp4",
        Quantization::Bnb => "bitsandbytes",
        Quantization::GptqBits { .. } | Quantization::GptqMarlin { .. } => "gptq",
        Quantization::Aqlm { .. } => "aqlm",
        Quantization::Mlx => "mlx",
        Quantization::Bitnet => "bitnet",
    }
    .to_owned();
    let architecture = if crate::jina_xlmr::supports(&cfg) {
        "jina-xlmr".to_owned()
    } else if crate::bert::supports(&cfg) {
        "bert".to_owned()
    } else if crate::modernbert::supports(&cfg) {
        "modernbert".to_owned()
    } else if crate::nomic::supports(&cfg) {
        "nomic-bert".to_owned()
    } else if crate::gte::supports(&cfg) {
        "gte-new".to_owned()
    } else if crate::decoder_enc::supports(root, &cfg) {
        "decoder-encoder".to_owned()
    } else {
        Plan::from_config(&flatten_text_config(cfg))?.arch
    };
    Ok(ConfigCheck {
        architecture,
        quantization,
    })
}

#[allow(clippy::type_complexity)]
pub fn prepare_checkpoint(
    input: &Path,
    options: ConvertOptions,
) -> Result<(String, Vec<(String, Meta)>, Vec<OutTensor>, Vec<String>), CheckpointError> {
    if options.spec_head.is_some() {
        return Err("draft heads (--spec-head) are written to a file; they cannot be loaded directly".into());
    }
    let root = if input.is_dir() {
        input
    } else {
        input
            .parent()
            .ok_or("checkpoint file has no parent directory")?
    };
    let mut cfg: Value = crate::mistral_native::read_config(root)?;
    if let Some(q) = modelopt_quant_config(root)? {
        if cfg.get("quantization_config").is_none_or(Value::is_null) {
            cfg["quantization_config"] = q;
        }
    }
    if crate::jina_xlmr::supports(&cfg) {
        let (meta, tensors, skipped) = crate::jina_xlmr::prepare(input, options, &cfg)?;
        return Ok(("bert".into(), meta, tensors, skipped));
    }
    if crate::bert::supports(&cfg) {
        let (meta, tensors, skipped) = crate::bert::prepare(input, options, &cfg)?;
        return Ok(("bert".into(), meta, tensors, skipped));
    }
    if crate::modernbert::supports(&cfg) {
        let (meta, tensors, skipped) = crate::modernbert::prepare(input, options, &cfg)?;
        return Ok(("bert".into(), meta, tensors, skipped));
    }
    if crate::nomic::supports(&cfg) {
        let (meta, tensors, skipped) = crate::nomic::prepare(input, options, &cfg)?;
        return Ok(("nomic-bert".into(), meta, tensors, skipped));
    }
    if crate::gte::supports(&cfg) {
        let (meta, tensors, skipped) = crate::gte::prepare(input, options, &cfg)?;
        return Ok(("bert".into(), meta, tensors, skipped));
    }
    if crate::decoder_enc::supports(root, &cfg) {
        let (meta, tensors, skipped) = crate::decoder_enc::prepare(input, options, &cfg)?;
        return Ok(("bert".into(), meta, tensors, skipped));
    }
    let quant = quantization(&cfg)?;
    let vision = crate::vision_plan::VisionPlan::from_config(&cfg, root)?;
    let cfg = flatten_text_config(cfg);
    let plan = Plan::from_config(&cfg)?;
    let arch = plan.arch.as_str();
    let cfg = if let Some(classic) = &plan.classic {
        // standard keys for the shape checks, original keys for the tokenizer
        let mut merged = cfg.clone();
        if let (Some(m), Some(n)) = (merged.as_object_mut(), classic.normalized.as_object()) {
            for (k, v) in n {
                m.insert(k.clone(), v.clone());
            }
        }
        merged
    } else if matches!(arch, "lfm2" | "lfm2moe") {
        crate::plan::lfm2_config(&cfg)?
    } else if arch == "gemma3n" {
        // per-layer feed-forward widths: the shape checks need one number
        let mut patched = cfg.clone();
        if let Some(first) = cfg.get("intermediate_size").and_then(Value::as_array).and_then(|a| a.first()).cloned() {
            patched["intermediate_size"] = first;
        }
        patched
    } else if arch == "jetmoe" {
        crate::jetmoe::config(&cfg)?
    } else if arch == "diffllama" {
        crate::diffllama::config(&cfg)?
    } else if arch == "doge" {
        crate::doge::config(&cfg)?
    } else if arch == "step3" {
        crate::step3::config(&cfg)?
    } else if arch == "zaya" {
        crate::zaya::config(&cfg)?
    } else if arch == "xlstm" {
        crate::xlstm::config(&cfg)?
    } else if cfg.get("model_type").and_then(Value::as_str) == Some("axk2") {
        crate::axk2::config(&cfg)?
    } else if arch == "recurrent_gemma" {
        crate::recurrent_gemma::config(&cfg)?
    } else if arch == "dbrx" {
        crate::plan::dbrx_config(&cfg)?
    } else if arch == "zamba2" {
        crate::zamba2::config(&cfg)?
    } else if arch == "kimi-linear" {
        crate::kimi_linear::config(&cfg)?
    } else if arch == "deepseek4" {
        crate::deepseek4::config(&cfg)?
    } else if arch == "longcat-flash" {
        crate::longcat::config(&cfg)?
    } else if arch == "inkling" {
        crate::inkling::config(&cfg)?
    } else if arch == "minimax3" {
        crate::minimax3::config(&cfg)?
    } else if arch == "qwen3next" && crate::qwen4_exp::is_qwen4(&cfg) {
        crate::qwen4_exp::config(&cfg)?
    } else if matches!(plan.family, Family::Mamba | Family::Nemotron) {
        // no attention or feed-forward sizes: give the shape checks harmless values
        let mut patched = cfg.clone();
        for key in [
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
        ] {
            if patched.get(key).is_none_or(Value::is_null) {
                patched[key] = 1.into();
            }
        }
        patched["num_hidden_layers"] = plan.layers.into();
        if patched.get("head_dim").is_none() {
            patched["head_dim"] = cfg["hidden_size"].clone();
        }
        patched
    } else {
        cfg
    };
    let hidden = num(&cfg, "hidden_size", None)?;
    let heads = num(&cfg, "num_attention_heads", None)?;
    let layers = num(&cfg, "num_hidden_layers", Some(plan.layers))?;
    let inter = num(&cfg, "intermediate_size", None)
        .or_else(|_| num(&cfg, "ffn_hidden_size", None))
        .or_else(|_| num(&cfg, "first_dense_intermediate_size", None))
        .or_else(|e| {
            if plan.moe {
                num(&cfg, "moe_intermediate_size", None)
            } else {
                Err(e)
            }
        })?;
    let inter = if arch == "llama4" {
        num(&cfg, "intermediate_size_mlp", Some(inter))?
    } else if arch == "qwen" {
        inter / 2
    } else {
        inter
    };
    let inter = if arch == "granitehybrid" && !plan.moe {
        // the shared MLP is the only feed-forward of a dense Granite hybrid
        num(&cfg, "shared_intermediate_size", Some(inter))?
    } else {
        inter
    };
    let kv_heads = num(&cfg, "num_key_value_heads", None)
        .or_else(|_| num(&cfg, "multi_query_group_num", None))
        .unwrap_or(heads);
    let vocab = num(&cfg, "vocab_size", None)
        .or_else(|_| num(&cfg, "padded_vocab_size", None))
        .unwrap_or(32000);
    let head_dim = num(&cfg, "head_dim", None)
        .or_else(|_| num(&cfg, "kv_channels", None))
        .unwrap_or(hidden / heads);
    if vocab > u32::MAX as u64 {
        return Err("config dimension vocab_size exceeds GGUF's u32 metadata range".into());
    }
    let mut meta = plan.meta.clone();
    if let Some(vision) = &vision {
        meta.extend(vision.meta.iter().cloned());
    }
    if let Some(q) = cfg.get("quantization_config").filter(|q| !q.is_null()) {
        meta.push((
            "fllm.source.quantization_config".into(),
            Meta::Str(q.to_string()),
        ));
    }
    let tie = cfg
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !crate::dspine::is_dspine_arch(arch) {
        let (_real_token_count, tokenmeta) = tokenizer(root, vocab, &cfg)?;
        meta.extend(tokenmeta);
    }
    let native_layout = crate::mistral_native::is_native(root);
    let gated_q = cfg.get("use_gated_attention").and_then(Value::as_bool) == Some(true)
        || cfg.get("model_type").and_then(Value::as_str) == Some("minicpm5_moe");
    let rowperm = |name: &str| -> Result<Option<Vec<usize>>, String> {
        if name.ends_with("attn_q_b.weight") && !name.contains(".indexer.") && cfg.get("gated_norm_rank").is_some() {
            return Ok(crate::axk2::q_gate_order(&cfg));
        }
        if native_layout {
            crate::mistral_native::native_row_permutation(arch, name, heads, kv_heads, head_dim)
        } else if gated_q && name.ends_with("attn_q.weight") {
            row_permutation("qwen3next", name, heads, kv_heads, head_dim)
        } else {
            row_permutation(arch, name, heads, kv_heads, head_dim)
        }
    };
    meta.extend(sampling_defaults(root));
    let all = safetensors::read_checkpoint(input)?;
    let all = if native_layout {
        // Mistral's own layout: Hugging Face names, vision tensors dropped
        let mut renamed = Vec::with_capacity(all.len());
        for mut t in all {
            if let Some(name) = crate::mistral_native::rename(&t.name)? {
                t.name = name;
                renamed.push(t);
            }
        }
        renamed
    } else {
        all
    };
    let scales = crate::hybrid::weight_scales(&cfg)?;
    let fp8_block = fp8_block_size(&cfg);
    // mlx-lm writes the bits and group sizes as `quantization` and, in the same form, as `quantization_config`
    let mlx_config = cfg.get("quantization").filter(|q| q.is_object()).or_else(|| cfg.get("quantization_config").filter(|q| q.is_object())).unwrap_or(&Value::Null);
    let (dense, packed_groups) = split_packed_cfg(all, quant, fp8_block, mlx_config, &|n| {
        Ok(match plan.map(n)? {
            Mapped::Skip => None,
            Mapped::Tensor { name, .. } => Some(name),
            Mapped::Transposed { .. } => {
                return Err(format!(
                    "packed tensor {n}: transposed architecture mappings are unsupported"
                ))
            }
            Mapped::Expert { name, index } => Some(format!("{name}.exl_expert.{index}")),
            Mapped::Fused { .. } => None,
        })
    })?;
    // formats without a compact fLLM type are expanded when written; say what that costs
    let native_mlx = |g: &PackedData| options.output_dtype == OutputDType::Preserve && g.mlx().is_some_and(|m| m.native().is_some());
    let native_q8z = |g: &PackedData| options.output_dtype == OutputDType::Preserve && (g.gptq_q8z_group().is_some() || g.gptq_q8zp_group().is_some());
    let expanded: u64 = packed_groups.iter().filter(|g| g.1.is_expanded() && (!g.1.is_bnb() || options.output_dtype == OutputDType::Preserve) && !native_mlx(&g.1) && !native_q8z(&g.1)).map(|g| g.1.element_count() as u64).sum();
    if expanded > 0 {
        let width = if options.output_dtype == OutputDType::F32 { 4.0 } else { 2.0 };
        eprintln!(
            "warning: {} weights of this {:?} checkpoint have no compact fLLM type and are written as {} ({:.1} GiB); convert with --outtype q4_k_m (or q8_0, q6_k) to get a small file",
            expanded,
            quant,
            if width == 4.0 { "F32" } else { "F16" },
            expanded as f64 * width / (1u64 << 30) as f64
        );
    }
    let expected = |name: &str| {
        if plan.family == Family::Classic || name.starts_with("shared.") {
            return Ok(None);
        }
        // Phi-3 fuses gate and up into one `ffn_up`
        if matches!(arch, "phi3" | "glm" | "glm4" | "chatglm") && (name.ends_with(".ffn_up.weight") || name.ends_with(".ffn_up.bias")) {
            return Ok(None);
        }
        if name.contains(".nextn.") {
            return Ok(None);
        }
        // DeepSeek-V4 has its own attention, hyper-connection and routing tensors
        // Inkling's layers differ in head counts and widths; the engine checks the shapes against the per-layer metadata
        if matches!(arch, "inkling" | "minimax3") && !matches!(name, "token_embd.weight" | "output_norm.weight" | "output.weight") {
            return Ok(None);
        }
        if matches!(arch, "hy4" | "qwen3next") && name.starts_with("output_hc_") {
            return Ok(None);
        }
        if arch == "deepseek4" && !matches!(name, "token_embd.weight" | "output_norm.weight" | "output.weight") {
            return Ok(None);
        }
        // layers of Gemma 4 differ in head width and KV heads; the engine checks the shapes against the per-layer metadata
        // Step-3: the first query projection is `share_q_dim` wide, the second one (`attn_q_low`) gives the heads
        if arch == "step3" && name.contains(".attn_q") {
            return Ok(None);
        }
        if matches!(arch, "laguna" | "mimo_v2") && name.contains(".attn_") {
            return Ok(None);
        }
        if arch == "ergo" && name.contains(".ffn_") {
            return Ok(None);
        }
        if matches!(arch, "gemma4" | "gemma3n") && (name.contains(".attn_") || name.contains(".ffn_") || !matches!(name, "token_embd.weight" | "output_norm.weight" | "output.weight")) {
            return Ok(None);
        }
        // LongCat-Flash-Lite: the n-gram embedding tables and their projections
        if arch == "longcat-flash" && name.starts_with("ngram_") {
            return Ok(None);
        }
        // Kimi K3 output attention residual
        if arch == "kimi-linear" && name.starts_with("output_res_") {
            return Ok(None);
        }
        if crate::dspine::is_dspine_arch(arch) && name.starts_with("dspine.") {
            return Ok(None);
        }
        // MLA attention has its own projection shapes
        if matches!(
            arch,
            "deepseek2" | "hy4" | "longcat-flash" | "minicpm3" | "qwen3next" | "g9v3" | "mamba2" | "nemotron_h" | "nemotron_h_moe" | "kimi-linear"
        ) && name.contains(".attn_")
        {
            return Ok(None);
        }
        if gated_q && name.ends_with(".attn_q.weight") {
            return Ok(Some(vec![2 * heads * head_dim, hidden]));
        }
        expected_shape(name, hidden, inter, heads, kv_heads, head_dim, vocab)
    };
    let mut seen = HashSet::new();
    let mut outs = Vec::new();
    let mut skipped = Vec::new();
    let mut experts: std::collections::BTreeMap<String, Vec<(usize, Tensor)>> = Default::default();
    let mut fused: std::collections::BTreeMap<u64, Vec<(String, Tensor)>> = Default::default();
    for mut t in dense {
        if let Some(scales) = &scales {
            scales.apply(&mut t)?;
        }
        if arch == "lfm2moe"
            && t.name.contains(".feed_forward.experts.")
            && (t.name.ends_with("gate_up_proj") || t.name.ends_with("down_proj"))
        {
            let e = num(&cfg, "num_experts", None)?;
            let f = num(&cfg, "moe_intermediate_size", None)?;
            let expected = if t.name.ends_with("gate_up_proj") {
                vec![
                    e,
                    f.checked_mul(2).ok_or("LFM2-MoE expert width overflow")?,
                    hidden,
                ]
            } else if t.name.ends_with("down_proj") {
                vec![e, hidden, f]
            } else {
                return Err(format!("unrecognized LFM2-MoE expert tensor {}", t.name).into());
            };
            if t.shape != expected {
                return Err(format!(
                    "LFM2-MoE tensor {} has shape {:?}, expected {:?}",
                    t.name, t.shape, expected
                )
                .into());
            }
        }
        if matches!(arch, "lfm2" | "lfm2moe") && t.name.ends_with(".conv.conv.weight") {
            let expected = vec![hidden, 1, num(&cfg, "conv_L_cache", Some(3))?];
            if t.shape != expected {
                return Err(format!(
                    "LFM2 tensor {} has shape {:?}, expected {:?}",
                    t.name, t.shape, expected
                )
                .into());
            }
        }
        if arch == "dbrx" && t.name.contains(".ffn.experts.mlp.") {
            let experts = num(&cfg, "num_experts", None)?;
            let expected = vec![
                experts
                    .checked_mul(inter)
                    .ok_or("DBRX expert size overflow")?,
                hidden,
            ];
            if t.shape != expected {
                return Err(format!(
                    "DBRX tensor {} has shape {:?}, expected {:?}",
                    t.name, t.shape, expected
                )
                .into());
            }
            // Safetensors [E*F,H] is contiguous [E,F,H]; w2 is transposed by split_chunked.
            t.shape = vec![experts, inter, hidden];
        }
        if let Some(name) = vision.as_ref().and_then(|v| v.tensor_name(&t.name)) {
            if !seen.insert(name.clone()) {
                return Err(format!("multiple HF tensors map to GGUF name {name}").into());
            }
            outs.push(vision_tensor(name, t, options.output_dtype)?);
            continue;
        }
        let mapped = match plan.map(&t.name) {
            Ok(m) => m,
            Err(e) => {
                if is_all_zero_bias(&t) {
                    skipped.push(t.name);
                    continue;
                }
                return Err(e.into());
            }
        };
        let (name, add) = match mapped {
            Mapped::Skip => {
                skipped.push(t.name);
                continue;
            }
            Mapped::Tensor { name, add } => (name, add),
            Mapped::Transposed { name } => {
                if tie && name == "output.weight" {
                    skipped.push(t.name);
                    continue;
                }
                let dtype = output_dtype(&t.dtype, options.output_dtype)?;
                // a matrix, or a stack of matrices (RWKV-6 `time_maa_w2`: 5 x rank x hidden) transposed one by one
                let (batch, rows, cols) = match t.shape[..] {
                    [rows, cols] => (1usize, rows as usize, cols as usize),
                    [batch, rows, cols] => (batch as usize, rows as usize, cols as usize),
                    _ => return Err(format!("{} is not a matrix", t.name).into()),
                };
                let w = match t.dtype.as_str() {
                    "F32" => 4,
                    "F16" | "BF16" => 2,
                    other => return Err(format!("unsupported dtype {other} for {}", t.name).into()),
                };
                let data = t.payload.as_slice();
                let mut bytes =
                    Vec::with_capacity(batch * rows * cols * if dtype == "F32" { 4 } else { 2 });
                for b in 0..batch {
                    for j in 0..cols {
                        for i in 0..rows {
                            let at = ((b * rows + i) * cols + j) * w;
                            let v = crate::gguf::to_f32(&t.dtype, &data[at..at + w])
                                .map_err(|e| e.to_string())?;
                            crate::gguf::append_converted(&mut bytes, &dtype, v)
                                .map_err(|e| e.to_string())?;
                        }
                    }
                }
                if !seen.insert(name.clone()) {
                    return Err(format!("multiple HF tensors map to GGUF name {name}").into());
                }
                outs.push(OutTensor {
                    name,
                    dims: if batch == 1 { vec![rows as u64, cols as u64] } else { vec![rows as u64, cols as u64, batch as u64] },
                    source_dtype: dtype.clone(),
                    dtype,
                    data: safetensors::Payload::Owned(std::sync::Arc::new(Vec::new()), 0..0),
                    packed: None,
                    data_len: bytes.len() as u64,
                    source_for_output: None,
                    add: 0.0,
                    owned: Some(bytes),
                    parts: Vec::new(),
                });
                continue;
            }
            Mapped::Expert { name, index } => {
                experts.entry(name).or_default().push((index, t));
                continue;
            }
            Mapped::Fused { layer, part } => {
                fused.entry(layer).or_default().push((part, t));
                continue;
            }
        };
        if tie && name == "output.weight" {
            skipped.push(t.name);
            continue;
        }
        if !seen.insert(name.clone()) {
            return Err(format!("multiple HF tensors map to GGUF name {name}").into());
        }
        let expected = expected(&name)?;
        if let Some(e) = expected {
            if t.shape != e {
                return Err(format!(
                    "tensor {} has shape {:?}, expected {:?}",
                    t.name, t.shape, e
                )
                .into());
            }
        }
        if matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E5M2") {
            if !name.ends_with(".weight") {
                return Err(format!("FP8 tensor {} is not a weight matrix", t.name).into());
            }
            let count = usize::try_from(element_count(&t.shape, &t.name)?)
                .map_err(|_| "FP8 element count does not fit usize")?;
            let format = if t.dtype == "F8_E4M3" {
                Fp8Format::E4M3Fn
            } else {
                Fp8Format::E5M2
            };
            let packed = PackedData::fp8(t.payload.clone(), format, count)?;
            let out_dtype = match options.output_dtype {
                OutputDType::F32 => "F32",
                _ => "F16",
            }
            .to_string();
            let bytes = (count as u64)
                .checked_mul(if out_dtype == "F32" { 4 } else { 2 })
                .ok_or("FP8 output size overflow")?;
            let source_for_output = rowperm(&name)?;
            let dims = t.shape.iter().rev().copied().collect();
            outs.push(OutTensor {
                name,
                dims,
                source_dtype: "F32".into(),
                dtype: out_dtype,
                data: t.payload,
                packed: Some(std::sync::Arc::new(packed)),
                data_len: bytes,
                source_for_output,
                add: 0.0,
                owned: None,
                parts: Vec::new(),
            });
            continue;
        }
        if matches!(t.dtype.as_str(), "I64" | "I32") {
            // integer tables (the token-to-expert table of hash-routed layers) are stored as f32
            let width = if t.dtype == "I64" { 8 } else { 4 };
            let data = t.payload.as_slice();
            let mut bytes = Vec::with_capacity(data.len() / width * 4);
            for chunk in data.chunks_exact(width) {
                let v = if width == 8 { i64::from_le_bytes(chunk.try_into().map_err(|_| "integer tensor layout")?) } else { i64::from(i32::from_le_bytes(chunk.try_into().map_err(|_| "integer tensor layout")?)) };
                bytes.extend_from_slice(&(v as f32).to_le_bytes());
            }
            outs.push(OutTensor {
                name,
                dims: t.shape.iter().rev().copied().collect(),
                source_dtype: "F32".into(),
                dtype: "F32".into(),
                data: safetensors::Payload::Owned(std::sync::Arc::new(Vec::new()), 0..0),
                packed: None,
                data_len: bytes.len() as u64,
                source_for_output: None,
                add: 0.0,
                owned: Some(bytes),
                parts: Vec::new(),
            });
            continue;
        }
        let source_dtype = t.dtype.clone();
        let dtype = output_dtype(&source_dtype, options.output_dtype)?;
        let count = t.shape.iter().try_fold(1u64, |n, &d| {
            n.checked_mul(d).ok_or_else(|| {
                CheckpointError::Invalid(format!("tensor {} shape overflow", t.name))
            })
        })?;
        let width = match dtype.as_str() {
            "F32" => 4u64,
            "F16" | "BF16" => 2u64,
            _ => return Err(format!("unsupported output dtype {dtype}").into()),
        };
        let data_len = count.checked_mul(width).ok_or_else(|| {
            CheckpointError::Invalid(format!("tensor {} output byte count overflow", t.name))
        })?;
        let source_width = match source_dtype.as_str() {
            "F32" => 4u64,
            "F16" | "BF16" => 2u64,
            _ => return Err(format!("unsupported source dtype {source_dtype}").into()),
        };
        let source_len = count.checked_mul(source_width).ok_or_else(|| {
            CheckpointError::Invalid(format!("tensor {} source byte count overflow", t.name))
        })?;
        if t.payload.as_slice().len() as u64 != source_len {
            return Err(format!(
                "tensor {} payload length does not match shape and dtype",
                t.name
            )
            .into());
        }
        let source_for_output = match &plan.classic {
            Some(c) if name.contains(".attn_qkv.") => crate::classic::qkv_order(
                c.qkv,
                heads as usize,
                kv_heads as usize,
                head_dim as usize,
            ),
            _ => rowperm(&name)?,
        };
        let mut dims: Vec<u64> = t.shape.iter().rev().copied().collect();
        if name.ends_with("exp_probs_b.bias") || (matches!(arch, "rwkv6" | "rwkv7") && is_rwkv_vector(&name)) {
            // some checkpoints store the selection bias as [1, experts]; RWKV keeps its mixing vectors as [1, 1, hidden]
            dims = vec![count];
        }
        outs.push(OutTensor {
            name,
            dims,
            source_dtype,
            dtype,
            data: t.payload,
            packed: None,
            data_len,
            source_for_output,
            add,
            owned: None,
            parts: Vec::new(),
        });
    }
    for (layer, parts) in fused {
        let dims = plan.linear.unwrap_or(crate::plan::LinearDims {
            k_heads: 1,
            v_heads: 1,
            k_dim: 1,
            v_dim: 1,
        });
        let (xielu, parts): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|(p, _)| p.starts_with("xielu."));
        let (decay, rest): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|(p, _)| p == "A_log" || p.starts_with("lin_") || p.starts_with("conv_"));
        let mut split = Vec::new();
        if !xielu.is_empty() {
            split.extend(crate::gptoss::split_xielu(layer, xielu)?);
        }
        if !decay.is_empty() {
            split.extend(crate::deltanet::split_linear(
                layer,
                decay,
                dims,
                options.output_dtype,
            )?);
        }
        if !rest.is_empty() {
            split.extend(match plan.family {
                Family::Qwen3Next => {
                    crate::deltanet::split_linear(layer, rest, dims, options.output_dtype)?
                }
                Family::GptOss => crate::gptoss::split_experts(layer, rest, options.output_dtype)?,
                _ => crate::gptoss::split_chunked(layer, rest, options.output_dtype)?,
            });
        }
        for out in split {
            seen.insert(out.name.clone());
            outs.push(out);
        }
    }
    for (name, mut list) in experts {
        list.sort_by_key(|(i, _)| *i);
        if list.iter().enumerate().any(|(n, (i, _))| n != *i) {
            return Err(format!("experts of {name} are not numbered 0..{}", list.len()).into());
        }
        let first = &list[0].1;
        if list
            .iter()
            .any(|(_, t)| t.shape != first.shape || t.dtype != first.dtype)
        {
            return Err(format!("experts of {name} differ in shape or dtype").into());
        }
        let source_dtype = first.dtype.clone();
        let dtype = output_dtype(&source_dtype, options.output_dtype)?;
        let count = first.shape.iter().product::<u64>();
        let width = if dtype == "F32" { 4 } else { 2 };
        let mut dims: Vec<u64> = first.shape.iter().rev().copied().collect();
        if name.ends_with(".ple_embd.weight") && dims.len() == 2 {
            // shards of one embedding table along its rows
            dims[1] *= list.len() as u64;
        } else {
            dims.push(list.len() as u64);
        }
        let data_len = count * width * list.len() as u64;
        let mut payloads = list.into_iter().map(|(_, t)| t.payload);
        let data = payloads.next().expect("at least one expert");
        seen.insert(name.clone());
        outs.push(OutTensor {
            name,
            dims,
            source_dtype,
            dtype,
            data,
            packed: None,
            data_len,
            source_for_output: None,
            add: 0.0,
            owned: None,
            parts: payloads.collect(),
        });
    }
    let mut regular = Vec::new();
    let mut packed_experts = std::collections::BTreeMap::<
        String,
        Vec<(usize, PackedData, Vec<u64>, safetensors::Payload)>,
    >::new();
    for (name, data, dims, payload) in packed_groups {
        if let Some((base, index)) = name.rsplit_once(".exl_expert.") {
            let index = index
                .parse::<usize>()
                .map_err(|_| "invalid packed expert index")?;
            packed_experts
                .entry(base.into())
                .or_default()
                .push((index, data, dims, payload));
        } else {
            regular.push((name, data, dims, payload));
        }
    }
    for (name, mut parts) in packed_experts {
        parts.sort_by_key(|p| p.0);
        let mut dims = parts.first().ok_or("empty packed expert group")?.2.clone();
        if parts
            .iter()
            .enumerate()
            .any(|(i, p)| p.0 != i || p.2 != dims)
        {
            return Err(format!(
                "packed experts of {name} must have matching shapes and contiguous indices"
            )
            .into());
        }
        let elements = parts
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.1.element_count()))
            .ok_or("packed expert size overflow")?;
        let part_rows = dims.first().copied().unwrap_or(1) as usize;
        dims.insert(0, parts.len() as u64);
        let payload = parts[0].3.clone();
        regular.push((
            name,
            PackedData::Concat {
                parts: parts.into_iter().map(|p| p.1).collect(),
                elements,
                part_rows,
            },
            dims,
            payload,
        ));
    }
    for (name, packed, dims, payload) in regular {
        if tie && name == "output.weight" {
            continue;
        }
        if !seen.insert(name.clone()) {
            return Err(format!("multiple HF tensors map to GGUF name {name}").into());
        }
        let expected = expected(&name)?;
        if let Some(e) = expected {
            if dims != e {
                return Err(
                    format!("packed tensor {name} has shape {dims:?}, expected {e:?}").into(),
                );
            }
        }
        let count = packed.element_count();
        // By default 4-bit AWQ / GPTQ weights stay 4-bit (native Q4Z/Q4ZP rows); `--dtype f16|f32` expands them.
        let q4z = if options.output_dtype == OutputDType::Preserve {
            packed.q4z_group()
        } else {
            None
        };
        let q4zp = if options.output_dtype == OutputDType::Preserve && q4z.is_none() {
            packed.q4zp_group()
        } else {
            None
        };
        let preserve = options.output_dtype == OutputDType::Preserve;
        let fp8m = if preserve && q4z.is_none() && q4zp.is_none() {
            packed.is_fp8m()
        } else {
            false
        };
        // NVFP4 stays GGUF type 40 when the rows fit 64-value blocks, 8-bit integer codes stay Q8_0
        // (stacked experts: every expert must fit, and either all carry an input_scale or none does)
        let nvfp4 = preserve
            && packed.nvfp4_parts().is_some_and(|parts| {
                let with_input = parts.iter().filter(|t| t.input_scale().is_some()).count();
                parts.iter().all(|t| t.fits_gguf_blocks()) && (with_input == 0 || with_input == parts.len())
            });
        let q8_0 = preserve && packed.sym_int().is_some_and(|t| t.q8_0_ok());
        // GPTQ 8-bit weights stay 8-bit, in their own group format (`Q8Z32` / `Q8Z64` / `Q8Z128`, or `Q8ZP*` with act-order): codes, f16 scale and zero point per group
        let q8z = if preserve { packed.gptq_q8z_group() } else { None };
        let q8zp = if preserve && q8z.is_none() { packed.gptq_q8zp_group() } else { None };
        let mxfp4 = preserve && packed.mxfp4().is_some();
        // block-wise FP8 stays FP8 with its tile scales (`FP8B`): a matrix or a stack of equally shaped matrices, and a row permutation (the
        // RoPE reordering of some architectures) may only move whole tile rows, otherwise the weights are expanded
        let fp8b = if preserve { fp8b_layout(&packed, &dims, rowperm(&name)?.as_deref()) } else { None };
        // bitsandbytes NF4 / FP4 / int8 stay 4-bit / 8-bit blocks of their own type (no value changes)
        let bnb = if preserve { packed.bnb_type().and_then(|id| fllm_gguf_probe::bnb::TYPES.iter().find(|t| t.0 == id)) } else { None };
        // MLX affine weights keep their packed words, scales and biases (`MLXA` types) when that changes no value
        let mlx = packed.mlx().filter(|_| preserve).and_then(|m| {
            let native = m.native();
            if native.is_none() {
                eprintln!("warning: {name}: MLX weight is expanded to F16 because {}", m.native_refusal());
            }
            native
        });
        // EXL2 / EXL3 matrices stay packed (native `EXL2` / `EXL3` blobs, docs/exl-formats.md); `--dtype f16|f32` expands them
        let exl = if preserve { packed.exl_native() } else { None };
        // (stacked experts have a leading expert dimension: their rows are all rows of all experts)
        let in_features = dims.last().copied().unwrap_or(0) as usize;
        let rows_out = dims[..dims.len().saturating_sub(1)].iter().product::<u64>() as usize;
        let out_dtype = match (q4z, q4zp, fp8m, options.output_dtype) {
            _ if nvfp4 => "NVFP4".to_string(),
            _ if q8_0 => "Q8_0".to_string(),
            _ if q8z.is_some() => format!("Q8Z{}", q8z.unwrap_or(0)),
            _ if q8zp.is_some() => format!("Q8ZP{}", q8zp.unwrap_or(0)),
            _ if mxfp4 => "MXFP4".to_string(),
            _ if fp8b.is_some() => crate::packed_quant::fp8b_dtype_name(fp8b.map_or(0, |(id, _)| id)),
            _ if bnb.is_some() => bnb.map_or_else(String::new, |t| t.1.to_ascii_uppercase()),
            _ if mlx.is_some() => crate::dequant_bits::mlx_dtype_name(mlx.expect("checked")),
            _ if exl.is_some() => exl.map_or_else(String::new, |e| e.0.to_string()),
            (Some(g), _, _, _) => format!("Q4Z{g}"),
            (None, Some(g), _, _) => format!("Q4ZP{g}"),
            (None, None, true, _) => "FP8M".to_string(),
            (None, None, false, OutputDType::F32) => "F32".to_string(),
            (None, None, false, _) => "F16".to_string(),
        };
        let data_len = match (q4z, q4zp, fp8m) {
            _ if nvfp4 => (rows_out * (in_features / 64 * 36)) as u64,
            _ if q8_0 => (rows_out * (in_features / 32 * 34)) as u64,
            _ if q8z.is_some() => q8z.map_or(0, |g| rows_out * (in_features / g * (g + 3))) as u64,
            _ if q8zp.is_some() => q8zp.map_or(0, |g| rows_out * (in_features / g * (g + 3)) + in_features * 4) as u64,
            _ if mxfp4 => (rows_out * (in_features / 32 * 17)) as u64,
            _ if fp8b.is_some() => fp8b.map_or(0, |(_, layout)| layout.total_len() as u64),
            _ if bnb.is_some() => bnb.map_or(0, |t| rows_out * (in_features / t.2 * t.3)) as u64,
            _ if mlx.is_some() => {
                let m = mlx.expect("checked");
                (rows_out * (in_features / m.group as usize) * m.block_bytes() as usize) as u64
            }
            _ if exl.is_some() => exl.map_or(0, |e| e.1 as u64),
            (Some(g), _, _) => (count / g * (g / 2 + 3)) as u64,
            (None, Some(g), _) => (count / g * (g / 2 + 3) + in_features * 4) as u64,
            (None, None, true) => (count + rows_out * 2) as u64,
            (None, None, false) => (count as u64)
                .checked_mul(if out_dtype == "F32" { 4 } else { 2 })
                .ok_or("packed output size overflow")?,
        };
        // the per-tensor factor and the activation scale of an NVFP4 weight travel as F32 scalars `<name>.scale`
        // and `<name>.input_scale` (the llama.cpp names the engine reads)
        // (one value per expert for stacked experts, in expert order; the engine reads the value of the rows it loads)
        let nvfp4_scalars: Vec<(String, Vec<f32>)> = match packed.nvfp4_parts().filter(|_| nvfp4) {
            Some(parts) => {
                let stem = name.strip_suffix(".weight").unwrap_or(&name).to_owned();
                let mut v = vec![(format!("{stem}.scale"), parts.iter().map(|t| t.global_scale()).collect())];
                if parts[0].input_scale().is_some() {
                    v.push((format!("{stem}.input_scale"), parts.iter().map(|t| t.input_scale().unwrap_or(0.0)).collect()));
                }
                v
            }
            None => Vec::new(),
        };
        let source_for_output = rowperm(&name)?;
        outs.push(OutTensor {
            name,
            dims: dims.iter().rev().copied().collect(),
            source_dtype: "F32".into(),
            dtype: out_dtype,
            data: payload,
            packed: Some(std::sync::Arc::new(packed)),
            data_len,
            source_for_output,
            add: 0.0,
            owned: None,
            parts: Vec::new(),
        });
        for (scalar_name, values) in nvfp4_scalars {
            if !seen.insert(scalar_name.clone()) {
                return Err(format!("multiple HF tensors map to GGUF name {scalar_name}").into());
            }
            outs.push(OutTensor {
                name: scalar_name,
                dims: vec![values.len() as u64],
                source_dtype: "F32".into(),
                dtype: "F32".into(),
                data: safetensors::Payload::Owned(std::sync::Arc::new(Vec::new()), 0..0),
                packed: None,
                data_len: 4 * values.len() as u64,
                source_for_output: None,
                add: 0.0,
                owned: Some(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
                parts: Vec::new(),
            });
        }
    }
    for (name, _) in &plan.synthesized {
        seen.insert(name.clone());
    }
    if crate::dspine::is_dspine_arch(arch) {
        let has_bridge = meta.iter().any(|(k, v)| k.ends_with(".has_bridge") && matches!(v, Meta::Bool(true)));
        let tr_rank = meta
            .iter()
            .find_map(|(k, v)| if k.ends_with(".terminal_residual_rank") { match v { Meta::U32(n) => Some(*n), _ => None } } else { None })
            .unwrap_or(0);
        for required in crate::dspine::required_top_tensors(has_bridge, tr_rank) {
            if !seen.contains(required) {
                return Err(format!("missing required tensor {required}").into());
            }
        }
    } else {
        for required in ["token_embd.weight", "output_norm.weight"] {
            if !seen.contains(required) {
                return Err(format!("missing required tensor {required}").into());
            }
        }
        if !tie && !seen.contains("output.weight") {
            return Err("missing lm_head.weight while tie_word_embeddings is false".into());
        }
    }
    for (name, values) in &plan.synthesized {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        outs.push(OutTensor {
            name: name.clone(),
            dims: vec![values.len() as u64],
            source_dtype: "F32".into(),
            dtype: "F32".into(),
            data: safetensors::Payload::Owned(std::sync::Arc::new(Vec::new()), 0..0),
            packed: None,
            data_len: bytes.len() as u64,
            source_for_output: None,
            add: 0.0,
            owned: Some(bytes),
            parts: Vec::new(),
        });
    }
    let byname: HashMap<_, _> = outs.iter().map(|t| (t.name.as_str(), t)).collect();
    let sandwich = plan.family == Family::Gemma && arch != "gemma" && arch != "vaultgemma";
    for i in 0..layers {
        let mut required = vec!["attn_output.weight"];
        let moe_here = plan.moe && plan.moe_layers[i as usize];
        if plan.family == Family::Classic {
            continue;
        }
        if arch == "xlstm" {
            for n in crate::xlstm::layer_requirements() {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if arch == "step3" {
            let moe = byname.contains_key(format!("blk.{i}.ffn_gate_inp.weight").as_str());
            for n in crate::step3::layer_requirements(moe) {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if arch == "zaya" {
            for n in crate::zaya::layer_requirements(i == 0) {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if arch == "doge" {
            let moe = byname.contains_key(format!("blk.{i}.doge_router.weight").as_str());
            for n in crate::doge::layer_requirements(moe) {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
        }
        if arch == "jetmoe" {
            for n in crate::jetmoe::layer_requirements() {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if arch == "recurrent_gemma" {
            for n in crate::recurrent_gemma::layer_requirements(plan.kinds[i as usize] == b'R') {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if let Some(need) = crate::hybrid::layer_requirements(arch, i, &cfg) {
            if let Some(missing) = need.iter().find(|n| !byname.contains_key(n.as_str())) {
                return Err(format!("missing required tensor {missing}").into());
            }
            continue;
        }
        if plan.family == Family::Nemotron {
            let kind = plan.kinds[i as usize];
            let mut need = vec!["attn_norm.weight"];
            match kind {
                b'M' => need.extend([
                    "ssm_in.weight",
                    "ssm_conv1d.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_d",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ]),
                b'*' => need.extend([
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                ]),
                b'-' => need.extend(["ffn_up.weight", "ffn_down.weight"]),
                _ => need.extend([
                    "ffn_gate_inp.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                ]),
            }
            for n in need {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if matches!(arch, "rwkv6" | "rwkv7") {
            let tensors: &[&str] = if arch == "rwkv7" {
                &[
                    "attn_norm.weight",
                    "attn_norm_2.weight",
                    "time_mix_receptance.weight",
                    "time_mix_key.weight",
                    "time_mix_value.weight",
                    "time_mix_output.weight",
                    "time_mix_w1.weight",
                    "time_mix_w2.weight",
                    "time_mix_w0.weight",
                    "channel_mix_key.weight",
                    "channel_mix_value.weight",
                ]
            } else {
                &[
                    "attn_norm.weight",
                    "attn_norm_2.weight",
                    "time_mix_receptance.weight",
                    "time_mix_key.weight",
                    "time_mix_value.weight",
                    "time_mix_gate.weight",
                    "time_mix_output.weight",
                    "time_mix_w1.weight",
                    "time_mix_w2.weight",
                    "time_mix_decay.weight",
                    "channel_mix_key.weight",
                    "channel_mix_receptance.weight",
                    "channel_mix_value.weight",
                ]
            };
            for n in tensors {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if plan.family == Family::Mamba {
            let tensors: &[&str] = if arch == "mamba" {
                &[
                    "attn_norm.weight",
                    "ssm_in.weight",
                    "ssm_conv1d.weight",
                    "ssm_x.weight",
                    "ssm_dt.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_d",
                    "ssm_out.weight",
                ]
            } else {
                &[
                    "attn_norm.weight",
                    "ssm_in.weight",
                    "ssm_conv1d.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_d",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ]
            };
            for n in tensors {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if arch == "olmo_hybrid" {
            let linear = plan.kinds.get(i as usize) == Some(&b'L');
            let mut need = vec!["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
            if linear {
                need.extend([
                    "attn_norm.weight",
                    "ffn_norm.weight",
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_beta.weight",
                    "ssm_alpha.weight",
                    "ssm_conv1d.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ]);
            } else {
                need.extend([
                    "post_attention_norm.weight",
                    "post_ffw_norm.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                ]);
            }
            for n in need {
                let key = format!("blk.{i}.{n}");
                if !byname.contains_key(key.as_str()) {
                    return Err(format!("missing required tensor {key}").into());
                }
            }
            continue;
        }
        if matches!(arch, "lfm2" | "lfm2moe") {
            required.extend(["attn_norm.weight", "ffn_norm.weight"]);
            if cfg.get("model_type").and_then(Value::as_str) == Some("lfm3")
                && cfg.get("use_sandwich_norm").and_then(Value::as_bool) != Some(false)
            {
                required.extend(["post_attention_norm.weight", "post_ffw_norm.weight"]);
            }
            if plan.kinds.get(i as usize) == Some(&b'C') {
                required.retain(|&name| name != "attn_output.weight");
                required.extend([
                    "shortconv_in.weight",
                    "shortconv_conv.weight",
                    "shortconv_out.weight",
                ]);
                if cfg.get("conv_bias").and_then(Value::as_bool) == Some(true) {
                    required.extend([
                        "shortconv_in.bias",
                        "shortconv_conv.bias",
                        "shortconv_out.bias",
                    ]);
                }
            } else {
                required.extend(["attn_q_norm.weight", "attn_k_norm.weight"]);
                if cfg.get("model_type").and_then(Value::as_str) == Some("lfm3")
                    && cfg.get("use_attention_gate").and_then(Value::as_bool) != Some(false)
                {
                    required.push("attn_gate.weight");
                }
            }
        }
        let shortconv_layer =
            matches!(arch, "lfm2" | "lfm2moe") && plan.kinds.get(i as usize) == Some(&b'C');
        let mamba_layer = matches!(arch, "granitehybrid" | "bamba")
            && byname.contains_key(format!("blk.{i}.ssm_in.weight").as_str());
        let linear_layer = plan.family == Family::Qwen3Next
            && byname.contains_key(format!("blk.{i}.attn_qkv.weight").as_str());
        if shortconv_layer {
            // This layer has no Q/K/V projections; its required convolution tensors are above.
        } else if mamba_layer {
            required.clear();
            required.extend([
                "ssm_in.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_d",
                "ssm_norm.weight",
                "ssm_out.weight",
            ]);
        } else if linear_layer {
            required.clear();
            required.extend([
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_norm.weight",
                "ssm_out.weight",
            ]);
        } else if matches!(plan.family, Family::Phi3 | Family::Neox)
            || matches!(arch, "dbrx" | "internlm2" | "persimmon" | "chatglm" | "qwen" | "baichuan")
            || (arch == "bailing_moe" && byname.contains_key(format!("blk.{i}.attn_qkv.weight").as_str()))
        {
            required.push("attn_qkv.weight");
        } else if plan.family == Family::Deepseek {
            required.extend([
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_kv_b.weight",
            ]);
            if plan.q_lora {
                required.extend(["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"]);
            } else {
                required.push("attn_q.weight");
            }
        } else if matches!(arch, "gemma4" | "gemma3n") {
            // keys and values are absent in layers that share a cache, values in layers with K = V
            required.push("attn_q.weight");
        } else if arch == "k2_horizon" && moe_here && plan.meta.iter().any(|(k, _)| k.ends_with(".attention.value_expert_count")) {
            required.extend(["attn_q.weight", "attn_k.weight", "attn_v_exps.weight", "attn_v_gate.weight"]);
        } else if arch == "ergo" {
            required.push("attn_qkv.weight");
        } else {
            required.extend(["attn_q.weight", "attn_k.weight", "attn_v.weight"]);
        }
        if moe_here {
            required.extend([
                "ffn_gate_inp.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ]);
            if plan.gated {
                required.push("ffn_gate_exps.weight");
            }
        } else {
            if plan.gated {
                required.push("ffn_gate.weight");
            }
            required.extend(["ffn_up.weight", "ffn_down.weight"]);
        }
        match plan.family {
            Family::Cohere => required.push("attn_norm.weight"),
            Family::Glm if arch == "glm4" => required.extend([
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "post_ffw_norm.weight",
            ]),
            Family::Glm if arch == "chatglm" => required.extend([
                "attn_norm.weight",
                "ffn_norm.weight",
            ]),
            Family::Olmo2 => {
                required.extend(["post_attention_norm.weight", "post_ffw_norm.weight"])
            }
            Family::Gemma if sandwich => required.extend([
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "post_ffw_norm.weight",
            ]),
            _ if plan.meta.iter().any(|(k, v)| {
                k.ends_with(".use_parallel_residual") && matches!(v, Meta::Bool(true))
            }) =>
            {
                // parallel blocks may share one norm for both branches
                required.push("attn_norm.weight")
            }
            _ => required.extend(["attn_norm.weight", "ffn_norm.weight"]),
        }
        if matches!(
            arch,
            "qwen3"
                | "dspine"
                | "dflash"
                | "gemma3"
                | "muse-glimmer"
                | "olmo2"
                | "exaone4"
                | "olmo3"
                | "hunyuan-dense"
                | "hunyuan-moe"
                | "dots1"
                | "minimax-m2"
                | "hy_v3"
                | "exaone_moe"
                | "afmoe"
                | "kolibri1"
                | "ergo"
                | "persimmon"
        ) {
            required.extend(["attn_q_norm.weight", "attn_k_norm.weight"]);
        }
        if arch == "kolibri1" {
            required.extend(["post_attention_norm.weight", "post_ffw_norm.weight"]);
        }
        if arch == "ergo" {
            required.extend([
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
                "attn_res_gate.weight",
                "ffn_res_gate.weight",
            ]);
        }
        for n in required {
            let key = format!("blk.{i}.{n}");
            if !byname.contains_key(key.as_str()) {
                return Err(format!("missing required tensor {key}").into());
            }
        }
    }
    Ok((arch.into(), meta, outs, skipped))
}

pub fn convert_checkpoint(
    input: &Path,
    output: &Path,
    options: ConvertOptions,
) -> Result<ConversionReport, CheckpointError> {
    if let Some(spec_head) = options.spec_head {
        return convert_spec_head(input, output, options, spec_head);
    }
    let (arch, meta, outs, skipped) = prepare_checkpoint(input, options)?;
    if output.exists() && !options.overwrite {
        return Err(format!("output already exists: {}", output.display()).into());
    }
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_path(output);
    let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| -> std::io::Result<u64> {
        let size = gguf::write_to(&mut f, &meta, &outs)?;
        f.sync_all()?;
        drop(f);
        commit_output(&tmp, output, options.overwrite)?;
        Ok(size)
    })();
    let size = match result {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
    };
    Ok(ConversionReport {
        architecture: arch,
        tensors_written: outs.len(),
        bytes_written: size,
        skipped_tensors: skipped,
        output: output.to_path_buf(),
    })
}

/// The `FP8B` type and byte layout of a packed tensor with HF dimensions `dims` (`[experts, rows, cols]` or `[rows, cols]`), or `None` when it
/// cannot be stored as FP8B (not block-wise FP8, a tile shape without a type, a row permutation that cuts through tile rows).
fn fp8b_layout(packed: &PackedData, dims: &[u64], perm: Option<&[usize]>) -> Option<(u32, fllm_gguf_probe::Fp8bLayout)> {
    let id = packed.fp8b_type_id()?;
    let gguf_dims: Vec<u64> = dims.iter().rev().copied().collect();
    let layout = fllm_gguf_probe::Fp8bLayout::from_dims(id, &gguf_dims)?;
    if layout.elements() != packed.element_count() {
        return None;
    }
    if let Some(order) = perm {
        if layout.slabs != 1 || crate::packed_quant::fp8b_tile_row_map(order, layout.rows, layout.block_rows).is_none() {
            return None;
        }
    }
    Some((id, layout))
}

fn gguf_type_id(dtype: &str) -> Result<u32, CheckpointError> {
    if let Some(id) = crate::packed_quant::fp8b_dtype_id(dtype) {
        return Ok(id);
    }
    Ok(match dtype {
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
        "F64" => 28,
        "IQ1_M" => 29,
        "BF16" => 30,
        "MXFP4" => 39,
        "NVFP4" => 40,
        other if fllm_gguf_probe::bnb::type_id_by_name(other).is_some() => fllm_gguf_probe::bnb::type_id_by_name(other).unwrap_or(0),
        "Q8Z32" => 0x8000_0018,
        "Q8Z64" => 0x8000_0019,
        "Q8Z128" => 0x8000_001A,
        "Q8ZP32" => 0x8000_001C,
        "Q8ZP64" => 0x8000_001D,
        "Q8ZP128" => 0x8000_001E,
        "Q4Z32" => 0x8000_0010,
        "Q4Z64" => 0x8000_0011,
        "Q4Z128" => 0x8000_0012,
        "Q4ZP32" => 0x8000_0014,
        "Q4ZP64" => 0x8000_0015,
        "Q4ZP128" => 0x8000_0016,
        "FP8M" | "F8M" => 0x8000_0020,
        "EXL2" => 0x8000_0030,
        "EXL3" => 0x8000_0031,
        _ if dtype.starts_with("MLXA") => {
            crate::dequant_bits::mlx_dtype_id(dtype).ok_or_else(|| CheckpointError::Invalid(format!("unsupported MLX tensor dtype {dtype}")))?
        }
        _ => return Err(CheckpointError::Invalid(format!("unsupported GGUF tensor dtype {dtype}"))),
    })
}

fn is_untouched(t: &OutTensor) -> bool {
    match &t.data {
        safetensors::Payload::Mapped(_, range) => {
            t.packed.is_none()
                && t.owned.is_none()
                && t.parts.is_empty()
                && t.source_for_output.is_none()
                && t.source_dtype == t.dtype
                && t.add == 0.0
                && (range.end - range.start) as u64 == t.data_len
        }
        _ => false,
    }
}

/// The metadata of `meta` in the form `MappedGguf` reads from a GGUF header.
fn index_metadata(meta: &[(String, Meta)], tensor_count: usize) -> Map<String, Value> {
    let mut index_metadata = Map::new();
    index_metadata.insert("GGUF.version".into(), Value::from(3u32));
    index_metadata.insert("GGUF.tensor_count".into(), Value::from(tensor_count as u64));
    index_metadata.insert("GGUF.kv_count".into(), Value::from(meta.len() as u64));
    index_metadata.insert("general.alignment".into(), Value::from(32u32));
    for (k, v) in meta {
        let val = match v {
            Meta::U32(x) => Value::from(*x),
            Meta::F32(x) => serde_json::Number::from_f64(*x as f64)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            Meta::Bool(x) => Value::Bool(*x),
            Meta::Str(x) => Value::String(x.clone()),
            Meta::Strs(xs) => Value::Array(xs.iter().map(|s| Value::String(s.clone())).collect()),
            Meta::U32s(xs) => Value::Array(xs.iter().map(|&x| Value::from(x)).collect()),
            Meta::F32s(xs) => Value::Array(
                xs.iter()
                    .filter_map(|&x| serde_json::Number::from_f64(x as f64).map(Value::Number))
                    .collect(),
            ),
            Meta::Bools(xs) => Value::Array(xs.iter().map(|&b| Value::Bool(b)).collect()),
        };
        index_metadata.insert(k.clone(), val);
    }
    index_metadata
}

/// Where one tensor of a directly loaded model comes from.
enum Source {
    /// Served straight from the memory-mapped checkpoint file.
    Mapped(std::sync::Arc<memmap2::Mmap>, u64),
    /// Built into the anonymous map at this offset, as it is.
    Built(usize),
    /// Quantized into the anonymous map at this offset.
    Quantized(usize, QType),
}

/// Present converted tensors as a GGUF model without writing a file: tensors the converter copies unchanged stay slices of the
/// memory-mapped checkpoint, every other tensor is produced once by the converter's own writer into an anonymous read-only
/// map (the size it would have in the GGUF file). With `quant` the float tensors are re-encoded with the preset of
/// `fllm-rs quantize` one tensor at a time, so the half-precision form of the whole model never exists. The bytes equal
/// those of the GGUF file `convert_checkpoint` (followed by `quantize_gguf`) would write. Consumes `tensors` so that data
/// built in memory is released as soon as it has been placed. Fails with `OverBudget` before anything is built when the tensors that
/// have to be built need more than `max_built_bytes`.
pub fn materialize_mapped_gguf(
    meta: &[(String, Meta)],
    tensors: Vec<OutTensor>,
    quant: Option<Preset>,
    max_built_bytes: Option<u64>,
) -> Result<MappedGguf, CheckpointError> {
    let layers = layer_count(tensors.iter().map(|t| t.name.as_str()));
    let overflow = || CheckpointError::Invalid("tensor length overflow".into());
    // 1. layout: which tensors stay in the checkpoint file, and where the others go
    let mut sources = Vec::with_capacity(tensors.len());
    let mut infos = Vec::with_capacity(tensors.len());
    let mut anon_size = 0usize;
    for t in &tensors {
        let source_type = gguf_type_id(&t.dtype)?;
        let elements: u64 = t.dims.iter().product();
        let kind = quant.and_then(|p| target_kind(p, &t.name, &t.dims, source_type, layers));
        let (type_id, len) = match kind {
            Some(k) => (k.ggml_id(), k.row_bytes(usize::try_from(elements).map_err(|_| overflow())?) as u64),
            None => (source_type, t.data_len),
        };
        let source = match (&t.data, kind, is_untouched(t)) {
            (safetensors::Payload::Mapped(map, range), None, true) => Source::Mapped(std::sync::Arc::clone(map), range.start as u64),
            _ => {
                anon_size = (anon_size + 31) & !31;
                let at = anon_size;
                anon_size = anon_size.checked_add(usize::try_from(len).map_err(|_| overflow())?).ok_or_else(overflow)?;
                match kind {
                    Some(k) => Source::Quantized(at, k),
                    None => Source::Built(at),
                }
            }
        };
        infos.push((t.name.clone(), t.dims.clone(), type_id, len));
        sources.push((source, source_type));
    }
    if let Some(limit) = max_built_bytes.filter(|&l| anon_size as u64 > l) {
        return Err(CheckpointError::OverBudget { needed: anon_size as u64, limit });
    }
    // 2. write the built tensors, one at a time
    let mut anon = memmap2::MmapOptions::new().len(anon_size.max(1)).map_anon()?;
    let mut staging: Vec<u8> = Vec::new();
    for (t, (source, source_type)) in tensors.into_iter().zip(&sources) {
        match source {
            Source::Mapped(..) => {}
            Source::Built(at) => {
                let end = at + usize::try_from(t.data_len).map_err(|_| overflow())?;
                let written = gguf::write_tensor(&mut std::io::Cursor::new(&mut anon[*at..end]), &t)?;
                if written != t.data_len {
                    return Err(CheckpointError::Invalid(format!("tensor {} wrote {written} bytes, expected {}", t.name, t.data_len)));
                }
            }
            Source::Quantized(at, kind) => {
                let elements: u64 = t.dims.iter().product();
                let end = at + kind.row_bytes(elements as usize);
                if is_untouched(&t) {
                    quantize_tensor_into(*kind, *source_type, &t.dims, t.data.as_slice(), &mut anon[*at..end]);
                } else {
                    staging.clear();
                    let written = gguf::write_tensor(&mut staging, &t)?;
                    if written != t.data_len {
                        return Err(CheckpointError::Invalid(format!("tensor {} wrote {written} bytes, expected {}", t.name, t.data_len)));
                    }
                    quantize_tensor_into(*kind, *source_type, &t.dims, &staging, &mut anon[*at..end]);
                }
            }
        }
    }
    let anon = std::sync::Arc::new(anon.make_read_only()?);
    // 3. the index, with a mapping per tensor
    let mut extra_mappings = HashMap::new();
    let mut result_tensors = Vec::with_capacity(infos.len());
    for ((name, dimensions, type_id, payload_len), (source, _)) in infos.into_iter().zip(sources) {
        let (mapping, data_offset) = match source {
            Source::Mapped(map, offset) => (map, offset),
            Source::Built(at) | Source::Quantized(at, _) => (std::sync::Arc::clone(&anon), at as u64),
        };
        extra_mappings.insert(name.clone(), mapping);
        result_tensors.push(TensorInfo { name, dimensions, type_id, data_offset, payload_len });
    }
    let index = GgufIndex {
        version: 3,
        metadata: index_metadata(meta, result_tensors.len()),
        tensors: result_tensors,
        data_offset: 0,
        file_len: 0,
    };
    MappedGguf::from_index_and_mappings(index, extra_mappings).map_err(CheckpointError::Io)
}

/// Open a checkpoint as a model without writing a GGUF file: the tensors the converter would copy unchanged are slices of
/// the checkpoint files, the others are built in memory (see `materialize_mapped_gguf`).
pub fn load_checkpoint_as_gguf(input: &Path, options: ConvertOptions) -> Result<MappedGguf, CheckpointError> {
    load_checkpoint_quantized(input, options, None, None)
}

/// `load_checkpoint_as_gguf` that also re-encodes the unquantized float weights with `quant` while loading
/// (the in-memory form of `--quant`). `options.output_dtype` should be `F16` then, as for the file conversion.
/// `max_built_bytes` caps the memory for tensors that cannot be slices of the checkpoint (`CheckpointError::OverBudget`).
pub fn load_checkpoint_quantized(input: &Path, options: ConvertOptions, quant: Option<Preset>, max_built_bytes: Option<u64>) -> Result<MappedGguf, CheckpointError> {
    let (_arch, meta, outs, _skipped) = prepare_checkpoint(input, options)?;
    materialize_mapped_gguf(&meta, outs, quant, max_built_bytes)
}
/// A vision tower tensor: kept in its source layout (rank above two flattened to `[out, rest]`), converted only in dtype.
fn vision_tensor(name: String, t: Tensor, requested: OutputDType) -> Result<OutTensor, CheckpointError> {
    if !matches!(t.dtype.as_str(), "F32" | "F16" | "BF16") {
        return Err(format!("vision tensor {} has unsupported dtype {}", t.name, t.dtype).into());
    }
    let dtype = output_dtype(&t.dtype, requested)?;
    let count = element_count(&t.shape, &t.name)?;
    let dims: Vec<u64> = if t.shape.len() > 2 {
        vec![t.shape[1..].iter().product(), t.shape[0]]
    } else {
        t.shape.iter().rev().copied().collect()
    };
    let width = if dtype == "F32" { 4 } else { 2 };
    Ok(OutTensor {
        name,
        dims,
        source_dtype: t.dtype,
        dtype,
        data: t.payload,
        packed: None,
        data_len: count * width,
        source_for_output: None,
        add: 0.0,
        owned: None,
        parts: Vec::new(),
    })
}
fn temp_path(out: &Path) -> PathBuf {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut p = out.as_os_str().to_owned();
    p.push(format!(".{}.{}.tmp", std::process::id(), n));
    PathBuf::from(p)
}
fn commit_output(tmp: &Path, out: &Path, overwrite: bool) -> std::io::Result<()> {
    if !overwrite {
        fs::hard_link(tmp, out)?;
        fs::remove_file(tmp)?;
        return Ok(());
    }
    if !out.exists() {
        return fs::rename(tmp, out);
    }
    let backup = temp_path(out);
    fs::rename(out, &backup)?;
    match fs::rename(tmp, out) {
        Ok(()) => {
            let _ = fs::remove_file(backup);
            Ok(())
        }
        Err(e) => {
            let _ = fs::rename(&backup, out);
            Err(e)
        }
    }
}
fn num(v: &Value, k: &str, d: Option<u64>) -> Result<u64, String> {
    v.get(k)
        .and_then(Value::as_u64)
        .or(d)
        .ok_or_else(|| format!("config.json requires valid {k}"))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quantization {
    Dense,
    Exl2,
    Exl3,
    Gptq { group: u64 },
    Awq { group: u64 },
    Fp8,
    /// NVIDIA ModelOpt `NVFP4` (E2M1 codes, E4M3 block scales per 16 inputs, per-tensor factor).
    Nvfp4,
    /// `compressed-tensors` `pack-quantized`, symmetric; `group` inputs per scale (0: one scale per output row).
    CtPacked { bits: u64, group: u64 },
    /// `compressed-tensors` `int-quantized` int8, symmetric; `group` as above.
    CtInt8 { group: u64 },
    /// `compressed-tensors` integer weights with zero points (asymmetric) and/or activation ordering (`weight_g_idx`), 1 to 8 bits;
    /// expanded to F16. `packed`: `pack-quantized` (else int8 `weight`); `zero_packed`: the zero points are bit-packed.
    CtAffine { bits: u64, group: u64, packed: bool, zero_packed: bool },
    /// Hugging Face `mxfp4` (gpt-oss): expert weights as `_blocks`/`_scales`, rebuilt by `gptoss.rs`; other tensors dense.
    Mxfp4,
    /// `compressed-tensors` `mxfp4-pack-quantized`: OCP MXFP4 linear weights.
    CtMxfp4,
    /// bitsandbytes 4-bit (NF4/FP4, optionally double-quantized) or 8-bit (LLM.int8) weights.
    Bnb,
    /// GPTQ with 2, 3 or 8 bits, a whole-column group (`group == 0`) or `gptq_v2` zero points; expanded to F16.
    GptqBits { bits: u64, group: u64, v2: bool },
    /// GPTQ-Marlin / IST-DASLab Marlin repacked symmetric weights (4 or 8 bits); read back to plain values, expanded to F16.
    GptqMarlin { bits: u64, group: i64 },
    /// AQLM additive quantization (codes and codebooks per linear); expanded to F16.
    Aqlm { nbits: u64, num_codebooks: u64, out_group: u64, in_group: u64 },
    /// MLX affine quantization (`quantization: {bits, group_size}` in config.json); expanded to F16.
    Mlx,
    /// Hugging Face `bitnet` (BitNet b1.58): `uint8` weights with four ternary codes per byte and a `weight_scale`; expanded to F16.
    Bitnet,
}

/// `hf_quant_config.json` of ModelOpt exports as a `quantization_config` object (`quant_method: modelopt`).
fn modelopt_quant_config(root: &Path) -> Result<Option<Value>, String> {
    let path = root.join("hf_quant_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read(&path).map_err(|e| format!("read hf_quant_config.json: {e}"))?;
    let v: Value = serde_json::from_slice(&text).map_err(|e| format!("invalid hf_quant_config.json: {e}"))?;
    let Some(mut q) = v.get("quantization").filter(|q| q.is_object()).cloned() else {
        return Err("hf_quant_config.json has no quantization object".into());
    };
    if q.get("quant_method").is_none() {
        q["quant_method"] = "modelopt".into();
    }
    Ok(Some(q))
}

/// Tile size of block-wise FP8 weights (`weight_block_size` or compressed-tensors `block_structure`).
fn fp8_block_size(cfg: &Value) -> Option<(usize, usize)> {
    let q = cfg.get("quantization_config")?;
    let from_array = |a: &Value| -> Option<(usize, usize)> {
        let a = a.as_array()?;
        match (a.first()?.as_u64()?, a.get(1)?.as_u64()?) {
            (r, c) if r > 0 && c > 0 && a.len() == 2 => Some((r as usize, c as usize)),
            _ => None,
        }
    };
    if let Some(b) = q.get("weight_block_size").and_then(from_array) {
        return Some(b);
    }
    let weights = ct_weights(q).ok()??;
    let b = weights.get("block_structure")?;
    from_array(b).or_else(|| {
        let (r, c) = b.as_str()?.split_once('x')?;
        Some((r.trim().parse().ok()?, c.trim().parse().ok()?))
    })
}

/// The `weights` scheme shared by every `config_groups` entry of a compressed-tensors config.
fn ct_weights(q: &Value) -> Result<Option<&Value>, String> {
    let Some(groups) = q.get("config_groups").and_then(Value::as_object) else {
        return Ok(None);
    };
    let mut first: Option<&Value> = None;
    for group in groups.values() {
        let Some(w) = group.get("weights").filter(|w| !w.is_null()) else {
            continue;
        };
        match first {
            None => first = Some(w),
            Some(f) if f == w => {}
            Some(_) => {
                return Err("compressed-tensors config_groups use different weight schemes; mixed-precision checkpoints are not supported".into())
            }
        }
    }
    Ok(first)
}

fn compressed_tensors(q: &Value) -> Result<Quantization, String> {
    const HINT: &str = "supported compressed-tensors checkpoints: FP8 (float-quantized), NVFP4 and MXFP4 (nvfp4-pack-quantized, mxfp4-pack-quantized), int4/int8 weights with or without zero points and with activation ordering (pack-quantized) and int8 (int-quantized); convert other formats to GGUF with llama.cpp or pick another repository";
    let format = q.get("format").and_then(Value::as_str).unwrap_or("");
    if q.get("sparsity_config")
        .and_then(|s| s.get("format"))
        .and_then(Value::as_str)
        .is_some_and(|f| f != "dense")
    {
        return Err(format!("compressed-tensors sparse checkpoints are not supported; {HINT}"));
    }
    let Some(w) = ct_weights(q)? else {
        // configs without config_groups were read as FP8 before the integer formats were supported
        return if matches!(format, "" | "float-quantized") {
            Ok(Quantization::Fp8)
        } else {
            Err(format!("compressed-tensors config has no weight quantization scheme; {HINT}"))
        };
    };
    let bits = w.get("num_bits").and_then(Value::as_u64).unwrap_or(0);
    let kind = w.get("type").and_then(Value::as_str).unwrap_or("int");
    let strategy = w.get("strategy").and_then(Value::as_str).unwrap_or("tensor");
    if format.contains("mxfp4") || (kind == "float" && bits == 4 && w.get("group_size").and_then(Value::as_u64) == Some(32)) {
        return Ok(Quantization::CtMxfp4);
    }
    if format.contains("nvfp4") || (kind == "float" && bits == 4) {
        if w.get("group_size").and_then(Value::as_u64).is_some_and(|g| g != 16) {
            return Err(format!("compressed-tensors FP4 with group_size {:?} is not supported (NVFP4 uses 16, MXFP4 32); {HINT}", w.get("group_size")));
        }
        return Ok(Quantization::Nvfp4);
    }
    if kind == "float" {
        if bits == 8 {
            return Ok(Quantization::Fp8);
        }
        return Err(format!("compressed-tensors float weights with {bits} bits are not supported; {HINT}"));
    }
    let asymmetric = w.get("symmetric").and_then(Value::as_bool) == Some(false);
    let act_order = w.get("actorder").is_some_and(|a| !a.is_null() && a != "null" && a != "static");
    let group = match strategy {
        "group" => w
            .get("group_size")
            .and_then(Value::as_u64)
            .filter(|&g| g > 0)
            .ok_or("compressed-tensors group quantization requires a positive group_size")?,
        "channel" | "tensor" => 0,
        other => {
            return Err(format!("compressed-tensors weight strategy {other:?} is not supported; {HINT}"))
        }
    };
    if asymmetric || act_order {
        let packed = !matches!(format, "int-quantized");
        return match (packed, bits) {
            (true, 1..=8) | (false, 8) => Ok(Quantization::CtAffine { bits, group, packed, zero_packed: packed && strategy != "tensor" }),
            _ => Err(format!("compressed-tensors format {format:?} with {bits}-bit asymmetric integer weights is not supported; {HINT}")),
        };
    }
    match (format, bits) {
        ("int-quantized", 8) => Ok(Quantization::CtInt8 { group }),
        ("pack-quantized", 4 | 8) | ("", 4) => Ok(Quantization::CtPacked { bits, group }),
        ("", 8) => Ok(Quantization::CtInt8 { group }),
        _ => Err(format!(
            "compressed-tensors format {format:?} with {bits}-bit integer weights is not supported; {HINT}"
        )),
    }
}
fn quantization(cfg: &Value) -> Result<Quantization, String> {
    // mlx-lm writes `"quantization": {"group_size": 64, "bits": 4}` (and the same dict as `quantization_config`)
    let mlx = cfg
        .get("quantization")
        .filter(|q| q.get("bits").is_some() && q.get("group_size").is_some())
        .or_else(|| cfg.get("quantization_config").filter(|q| q.get("quant_method").is_none() && q.get("bits").is_some() && q.get("group_size").is_some()));
    if let Some(q) = mlx {
        return match q.get("mode").and_then(Value::as_str).unwrap_or("affine") {
            "affine" | "mxfp4" | "nvfp4" | "mxfp8" => Ok(Quantization::Mlx),
            other => Err(format!(
                "MLX quantization mode {other:?} is not supported: the affine, mxfp4, nvfp4 and mxfp8 modes are read. Use an export in one of those modes or convert the original weights"
            )),
        };
    }
    let Some(q) = cfg.get("quantization_config").filter(|v| !v.is_null()) else {
        return Ok(Quantization::Dense);
    };
    let method = q
        .get("quant_method")
        .and_then(Value::as_str)
        .ok_or("quantization_config requires quant_method")?
        .to_ascii_lowercase();
    // Intel AutoRound exports with `packing_format` auto_round:auto_gptq / auto_round:auto_awq write the tensors of AutoGPTQ / AutoAWQ
    // (`qweight`, `qzeros`, `scales`; GPTQ zeros stored minus one), so they are read as those formats
    let rewritten;
    let (q, method) = if matches!(method.as_str(), "auto-round" | "autoround" | "auto_round") {
        let packing = q.get("packing_format").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
        let target = if packing.contains("gptq") {
            "gptq"
        } else if packing.contains("awq") {
            "awq"
        } else {
            return Err(format!(
                "AutoRound packing_format {packing:?} is not supported (auto_round:auto_gptq and auto_round:auto_awq are); export the model with one of those formats"
            ));
        };
        let mut copy = q.clone();
        copy["quant_method"] = target.into();
        if target == "awq" {
            copy["version"] = "gemm".into();
        }
        rewritten = copy;
        (&rewritten, target.to_owned())
    } else {
        (q, method)
    };
    match method.as_str() {
        "exl2" => Ok(Quantization::Exl2),
        "exl3" => Ok(Quantization::Exl3),
        "gptq" => {
            let bits = q.get("bits").and_then(Value::as_u64).unwrap_or(0);
            if !matches!(bits, 2 | 3 | 4 | 8) {
                return Err(format!("GPTQ with {bits} bits is not supported (2, 3, 4 and 8 are)"));
            }
            // a group size of -1 means one group per output column
            let group = match q.get("group_size").and_then(Value::as_i64) {
                Some(-1) => 0,
                Some(g) if g > 0 => g as u64,
                _ => return Err("GPTQ requires a positive group_size or -1".into()),
            };
            let format = q.get("checkpoint_format").or_else(|| q.get("format")).and_then(Value::as_str).unwrap_or("gptq").to_ascii_lowercase();
            let v2 = match format.as_str() {
                "gptq" => false,
                "gptq_v2" => true,
                "marlin" | "gptq_marlin" => {
                    if !matches!(bits, 4 | 8) {
                        return Err(format!("GPTQ-Marlin with {bits} bits is not supported (4 and 8 are)"));
                    }
                    if q.get("desc_act").and_then(Value::as_bool) == Some(true) {
                        return Err("GPTQ-Marlin checkpoints with desc_act (activation ordering) are not supported: the rows were permuted before repacking; use the original GPTQ files".into());
                    }
                    if q.get("sym").and_then(Value::as_bool) == Some(false) {
                        return Err("GPTQ-Marlin checkpoints with zero points (sym: false) are not supported; use the original GPTQ files".into());
                    }
                    return Ok(Quantization::GptqMarlin { bits, group: q.get("group_size").and_then(Value::as_i64).unwrap_or(-1) });
                }
                other => {
                    return Err(format!(
                        "GPTQ checkpoint_format {other:?} is not supported (gptq and gptq_v2 are); BitBLAS/IPEX/Ascend repacked checkpoints need the original GPTQ files; marlin is read"
                    ))
                }
            };
            if bits == 4 && !v2 && group > 0 {
                Ok(Quantization::Gptq { group })
            } else {
                Ok(Quantization::GptqBits { bits, group, v2 })
            }
        }
        "awq" => {
            if q.get("bits").and_then(Value::as_u64) != Some(4) {
                return Err("only AWQ 4-bit GEMM packing is supported".into());
            }
            if q.get("version")
                .and_then(Value::as_str)
                .is_none_or(|x| !x.eq_ignore_ascii_case("gemm"))
            {
                return Err("only explicitly declared AutoAWQ GEMM packing is supported".into());
            }
            // `zero_point: false` (symmetric) exports still store the zero points (all 8), so they read like the others
            if q.get("zero_point").and_then(Value::as_bool).is_none() {
                return Err(
                    "only AutoAWQ checkpoints with a declared zero_point are supported".into(),
                );
            }
            let group = q
                .get("group_size")
                .and_then(Value::as_u64)
                .filter(|&x| x > 0)
                .ok_or("AWQ requires positive group_size")?;
            Ok(Quantization::Awq { group })
        }
        "fp8" | "fbgemm_fp8" => Ok(Quantization::Fp8),
        "mxfp4" => Ok(Quantization::Mxfp4),
        "bitsandbytes" | "bnb" => {
            if q.get("load_in_4bit").and_then(Value::as_bool) != Some(true) && q.get("load_in_8bit").and_then(Value::as_bool) != Some(true) {
                return Err("bitsandbytes quantization_config declares neither load_in_4bit nor load_in_8bit".into());
            }
            Ok(Quantization::Bnb)
        }
        "aqlm" => {
            let get = |k: &str| q.get(k).and_then(Value::as_u64).filter(|&v| v > 0).ok_or_else(|| format!("AQLM quantization_config requires {k}"));
            Ok(Quantization::Aqlm {
                nbits: get("nbits_per_codebook")?,
                num_codebooks: get("num_codebooks")?,
                out_group: get("out_group_size")?,
                in_group: get("in_group_size")?,
            })
        }
        "compressed-tensors" => compressed_tensors(q),
        "bitnet" => Ok(Quantization::Bitnet),
        "modelopt" => {
            let algo = q
                .get("quant_algo")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_uppercase();
            match algo.as_str() {
                "NVFP4" => {
                    let group = q.get("group_size").and_then(Value::as_u64).unwrap_or(16);
                    if group != 16 {
                        return Err(format!("ModelOpt NVFP4 with group_size {group} is not supported (16 expected)"));
                    }
                    Ok(Quantization::Nvfp4)
                }
                "FP8" => Ok(Quantization::Fp8),
                other => Err(format!(
                    "unsupported ModelOpt quant_algo {other:?}: only NVFP4 and FP8 checkpoints can be imported"
                )),
            }
        }
        other => Err(format!(
            "unsupported quantization_config quant_method {other:?} (supported: gptq, awq, auto-round, fp8, fbgemm_fp8, mxfp4, bitsandbytes, bitnet, compressed-tensors, modelopt NVFP4/FP8, \
             aqlm, MLX affine/mxfp4/nvfp4/mxfp8, exl2, exl3); {}",
            unsupported_hint(other)
        )),
    }
}

/// What to do with a quantization method the converter cannot read.
fn unsupported_hint(method: &str) -> &'static str {
    match method {
        "hqq" => "HQQ (Half-Quadratic Quantization) saves a pickled state dict of HQQLinear modules (`qmodel.pt`: bit-packed `W_q` plus a Python `meta` dict), or, exported by torchao, device-specific packed tensors; neither is a plain tensor layout. Load the model with the hqq library, call model.dequantize() and save it as safetensors, or use the original weights",
        "torchao" => "torchao weight-only checkpoints store tensor subclasses: pickled `.bin` files, or safetensors whose inner tensors (`__qdata`, `__scale_and_zero`) are in a device-specific tile-packed layout (Int4TilePackedTo4dTensor, tinygemm). Load the model with torchao, dequantize, save as safetensors, or use the original weights",
        "quark" | "quark-fp8" => "AMD Quark exports use their own packing (`pack_method`, per-layer `weight_scale` / `weight_zero_point` and quantization specs in the config) that has no reader here. Re-export the model from Quark as GPTQ, AWQ or compressed-tensors, or use the original weights",
        "eetq" => "EETQ quantizes a dense checkpoint to int8 when transformers loads it, and its int8 weights are stored in the interleaved layout of the mixed-precision CUDA kernel; a checkpoint saved after loading is not a plain int8 layout. Use the original (dense) weights of the model",
        "quip#" | "quipsharp" | "quip_sharp" => "QuIP# quantizes with E8 lattice codebooks behind random Hadamard rotations of the inputs and outputs that the runtime must apply around every layer, so the weights cannot be expanded layer by layer. Use the original weights or a GPTQ/AWQ/compressed-tensors export",
        "vptq" => "VPTQ stores vector-quantized weights as indices into per-layer centroid tables with a residual stage and outliers, followed by a permutation and optional rotation; there is no reader. Use the original weights or a GPTQ/AWQ/compressed-tensors export",
        "higgs" => "HIGGS (transformers' HiggsConfig) rotates the weights with a Hadamard transform and quantizes them to a grid; the rotation is undone at run time by the HIGGS kernels, which this engine does not have. Use the original weights or a GPTQ/AWQ/compressed-tensors export",
        "spqr" => "SpQR stores 3-bit groups with quantized scales plus sparse fp16 outliers in a compressed row format that has no reader. Use the original weights or a GPTQ/AWQ/compressed-tensors export",
        "fp_quant" => "FP-Quant (transformers' FPQuantConfig) combines MXFP4 / NVFP4 weights with Hadamard rotations applied at run time; the rotation has no counterpart here. Use the original weights, or a plain MXFP4 / NVFP4 export (compressed-tensors, ModelOpt)",
        "fine-grained-fp8" | "gptqmodel" | "auto-round" | "autoround" => {
            "this method has no reader; use the original (unquantized) weights or a GPTQ/AWQ/compressed-tensors/bitsandbytes/MLX export of the model"
        }
        _ => "use the original weights or a repository in one of the supported formats",
    }
}
fn element_count(shape: &[u64], name: &str) -> Result<u64, String> {
    shape.iter().try_fold(1u64, |n, &d| {
        n.checked_mul(d)
            .ok_or_else(|| format!("tensor {name} shape overflow"))
    })
}
pub(crate) type PackedGroup = (String, PackedData, Vec<u64>, safetensors::Payload);
pub(crate) type PackedSplit = (Vec<Tensor>, Vec<PackedGroup>);
fn parse_fp8_scales(t: &Tensor, rows: usize) -> Result<Vec<u16>, String> {
    let bytes = t.payload.as_slice();
    let num_scales = t.shape.iter().product::<u64>() as usize;
    if num_scales != 1 && num_scales != rows {
        return Err(format!(
            "scale tensor {} has {} elements, expected 1 or {rows}",
            t.name, num_scales
        ));
    }
    let mut out_f32 = Vec::with_capacity(num_scales);
    match t.dtype.as_str() {
        "BF16" => {
            if bytes.len() != num_scales * 2 {
                return Err(format!("scale tensor {} length mismatch for BF16", t.name));
            }
            for chunk in bytes.as_chunks::<2>().0 {
                let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                let f = f32::from_bits((u as u32) << 16);
                out_f32.push(f);
            }
        }
        "F16" => {
            if bytes.len() != num_scales * 2 {
                return Err(format!("scale tensor {} length mismatch for F16", t.name));
            }
            for chunk in bytes.as_chunks::<2>().0 {
                let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                let f = half::f16::from_bits(u).to_f32();
                out_f32.push(f);
            }
        }
        "F32" => {
            if bytes.len() != num_scales * 4 {
                return Err(format!("scale tensor {} length mismatch for F32", t.name));
            }
            for chunk in bytes.as_chunks::<4>().0 {
                let u = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let f = f32::from_bits(u);
                out_f32.push(f);
            }
        }
        other => return Err(format!("unsupported scale dtype {other} for {}", t.name)),
    }
    if num_scales == 1 {
        let s = half::f16::from_f32(out_f32[0]).to_bits();
        Ok(vec![s; rows])
    } else {
        Ok(out_f32.into_iter().map(|f| half::f16::from_f32(f).to_bits()).collect())
    }
}

/// All scalars of a float scale tensor as f32.
fn scale_values(t: &Tensor) -> Result<Vec<f32>, String> {
    let bytes = t.payload.as_slice();
    match t.dtype.as_str() {
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        "F16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        // UE8M0 scales (DeepSeek-V3.1 and later, MX formats): 2^(e - 127), 0xff is NaN
        "F8_E8M0" => bytes
            .iter()
            .map(|&e| if e == 0xff { Err(format!("{} contains the E8M0 NaN code", t.name)) } else { Ok(f32::from_bits(if e == 0 { 0x0040_0000 } else { u32::from(e) << 23 })) })
            .collect(),
        other => Err(format!("unsupported scale dtype {other} for {}", t.name)),
    }
}

fn single_f32(t: &Tensor) -> Result<f32, String> {
    match scale_values(t)?.as_slice() {
        [v] => Ok(*v),
        other => Err(format!("{} must hold one value, found {}", t.name, other.len())),
    }
}

fn matrix_dims(t: &Tensor) -> Result<(usize, usize), String> {
    match t.shape[..] {
        [r, c] => Ok((
            usize::try_from(r).map_err(|_| "dimension too large")?,
            usize::try_from(c).map_err(|_| "dimension too large")?,
        )),
        _ => Err(format!("{} must have rank 2, found shape {:?}", t.name, t.shape)),
    }
}

/// A one-element float tensor holding `1 / value` (compressed-tensors `*_global_scale` to ModelOpt `*_scale`).
fn reciprocal(t: &Tensor) -> Result<Tensor, String> {
    let value = single_f32(t)?;
    if !value.is_finite() || value == 0.0 {
        return Err(format!("{} must be finite and nonzero, found {value}", t.name));
    }
    let bytes = (1.0 / value).to_le_bytes().to_vec();
    Ok(Tensor { name: t.name.clone(), dtype: "F32".into(), shape: vec![1], payload: safetensors::Payload::Owned(std::sync::Arc::new(bytes), 0..4) })
}

/// ModelOpt NVFP4: `U8` weights with `weight_scale` (E4M3), `weight_scale_2` and `input_scale` per linear.
fn split_nvfp4(
    all: Vec<Tensor>,
    map: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<PackedSplit, String> {
    let mut weights = Vec::new();
    let mut scales = HashMap::new();
    let mut globals = HashMap::new();
    let mut inputs = HashMap::new();
    let mut dense = Vec::new();
    for t in all {
        if let Some(base) = t.name.strip_suffix(".weight_global_scale") {
            // compressed-tensors stores the reciprocal of ModelOpt's per-tensor factors
            globals.insert(base.to_owned(), reciprocal(&t)?);
        } else if let Some(base) = t.name.strip_suffix(".input_global_scale") {
            inputs.insert(base.to_owned(), reciprocal(&t)?);
        } else if let Some(base) = t.name.strip_suffix(".weight_scale_2") {
            globals.insert(base.to_owned(), t);
        } else if let Some(base) = t.name.strip_suffix(".weight_scale") {
            scales.insert(base.to_owned(), t);
        } else if let Some(base) = t.name.strip_suffix(".input_scale") {
            inputs.insert(base.to_owned(), t);
        } else if t.name.ends_with(".k_scale") || t.name.ends_with(".v_scale") {
            // FP8 KV-cache scales: the engine chooses its own KV format
        } else if (t.name.ends_with(".weight") || t.name.ends_with(".weight_packed")) && t.dtype == "U8" {
            weights.push(t);
        } else {
            dense.push(t);
        }
    }
    let mut packed = Vec::new();
    for w in weights {
        let base = w.name.strip_suffix(".weight_packed").or_else(|| w.name.strip_suffix(".weight")).unwrap_or(&w.name).to_owned();
        let scale = scales
            .remove(&base)
            .ok_or_else(|| format!("NVFP4 weight {} has no {base}.weight_scale", w.name))?;
        let global = globals
            .remove(&base)
            .ok_or_else(|| format!("NVFP4 weight {} has no {base}.weight_scale_2", w.name))?;
        let (rows, half_cols) = matrix_dims(&w)?;
        let cols = half_cols * 2;
        if scale.dtype != "F8_E4M3" || scale.shape != [rows as u64, (cols / 16) as u64] {
            return Err(format!(
                "{} must be F8_E4M3 [{rows}, {}], found {} {:?}",
                scale.name,
                cols / 16,
                scale.dtype,
                scale.shape
            ));
        }
        if global.dtype != "F32" {
            return Err(format!("{} must be F32, found {}", global.name, global.dtype));
        }
        let input = inputs.remove(&base).map(|t| single_f32(&t)).transpose()?;
        let t = crate::nvfp4::Nvfp4::new(w.payload.clone(), scale.payload, rows, cols, single_f32(&global)?, input)
            .map_err(|e| format!("{}: {e}", w.name))?;
        let mapped = map(&format!("{base}.weight"))?
            .ok_or_else(|| format!("packed tensor {:?} maps to a skipped tensor", w.name))?;
        packed.push((mapped, PackedData::Nvfp4(t), vec![rows as u64, cols as u64], w.payload));
    }
    if let Some(left) = scales.keys().chain(globals.keys()).next() {
        return Err(format!("NVFP4 scale tensors of {left} have no U8 weight"));
    }
    if packed.is_empty() {
        return Err("quantization_config declares NVFP4 but no U8 weights with weight_scale were found".into());
    }
    Ok((dense, packed))
}

/// compressed-tensors symmetric integer weights: `pack-quantized` (`weight_packed`) or int8 `weight`.
fn split_ct_int(
    all: Vec<Tensor>,
    quant: Quantization,
    map: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<PackedSplit, String> {
    use crate::symint::{SymCodes, SymInt, SymScale};
    let packed_format = matches!(quant, Quantization::CtPacked { .. });
    let mut weights = Vec::new();
    let mut scales = HashMap::new();
    let mut shapes = HashMap::new();
    let mut dense = Vec::new();
    for t in all {
        let n = t.name.as_str();
        if let Some(base) = n.strip_suffix(".weight_scale") {
            scales.insert(base.to_owned(), t);
        } else if let Some(base) = n.strip_suffix(".weight_shape") {
            shapes.insert(base.to_owned(), t);
        } else if n.ends_with(".weight_zero_point") || n.ends_with(".weight_g_idx") {
            return Err(format!(
                "{n}: compressed-tensors asymmetric or activation-ordered weights are not supported"
            ));
        } else if n.ends_with(".input_scale") || n.ends_with(".input_zero_point") {
            // activations are quantized dynamically by the engine
        } else if (packed_format && n.ends_with(".weight_packed"))
            || (!packed_format && n.ends_with(".weight") && t.dtype == "I8")
        {
            weights.push(t);
        } else {
            dense.push(t);
        }
    }
    let mut packed = Vec::new();
    for w in weights {
        let base = w
            .name
            .strip_suffix(".weight_packed")
            .or_else(|| w.name.strip_suffix(".weight"))
            .unwrap_or(&w.name)
            .to_owned();
        let scale = scales
            .remove(&base)
            .ok_or_else(|| format!("integer weight {} has no {base}.weight_scale", w.name))?;
        let scale_type = SymScale::from_dtype(&scale.dtype)
            .ok_or_else(|| format!("{} has unsupported dtype {}", scale.name, scale.dtype))?;
        let (rows, stored_cols) = matrix_dims(&w)?;
        let (kind, cols, group_cfg) = match quant {
            Quantization::CtPacked { bits: 4, group } => {
                if w.dtype != "I32" {
                    return Err(format!("{} must be I32, found {}", w.name, w.dtype));
                }
                (SymCodes::Packed4, stored_cols * 8, group)
            }
            Quantization::CtPacked { bits: 8, group } => {
                if w.dtype != "I32" {
                    return Err(format!("{} must be I32, found {}", w.name, w.dtype));
                }
                (SymCodes::Packed8, stored_cols * 4, group)
            }
            Quantization::CtInt8 { group } => (SymCodes::Int8, stored_cols, group),
            _ => return Err("not a compressed-tensors integer format".into()),
        };
        if let Some(shape) = shapes.remove(&base) {
            let dims: Vec<u64> = shape
                .payload
                .as_slice()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            if dims != [rows as u64, cols as u64] {
                return Err(format!(
                    "{}.weight_shape {dims:?} does not match the packed weight [{rows}, {cols}]",
                    base
                ));
            }
        }
        let group = if group_cfg == 0 { cols } else { group_cfg as usize };
        let t = SymInt::new(w.payload.clone(), kind, scale.payload, scale_type, rows, cols, group)
            .map_err(|e| format!("{}: {e}", w.name))?;
        let mapped = map(&format!("{base}.weight"))?
            .ok_or_else(|| format!("packed tensor {:?} maps to a skipped tensor", w.name))?;
        packed.push((mapped, PackedData::SymInt(t), vec![rows as u64, cols as u64], w.payload));
    }
    if let Some(left) = scales.keys().next() {
        return Err(format!("{left}.weight_scale has no matching integer weight"));
    }
    if packed.is_empty() {
        return Err("quantization_config declares compressed-tensors integer weights but none were found".into());
    }
    Ok((dense, packed))
}

#[cfg(test)]
pub(crate) fn split_packed(
    all: Vec<Tensor>,
    quant: Quantization,
    fp8_block: Option<(usize, usize)>,
    map: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<PackedSplit, String> {
    split_packed_cfg(all, quant, fp8_block, &Value::Null, map)
}

/// [`split_packed`] with the checkpoint's `quantization` config object (MLX reads bits and group sizes from it).
pub(crate) fn split_packed_cfg(
    all: Vec<Tensor>,
    quant: Quantization,
    fp8_block: Option<(usize, usize)>,
    mlx_config: &Value,
    map: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<PackedSplit, String> {
    use std::collections::BTreeMap;
    if quant == Quantization::Mlx {
        return crate::dequant_bits::split_mlx(all, mlx_config, map);
    }
    if let Quantization::Aqlm { nbits, num_codebooks, out_group, in_group } = quant {
        return crate::dequant_bits::split_aqlm(all, nbits as usize, num_codebooks as usize, out_group as usize, in_group as usize, map);
    }
    if let Quantization::GptqMarlin { bits, group } = quant {
        return crate::dequant_bits::split_gptq_marlin(all, bits as usize, group, map);
    }
    if let Quantization::GptqBits { bits, group, v2 } = quant {
        return crate::dequant_bits::split_gptq_bits(all, bits as usize, group as usize, v2, map);
    }
    if quant == Quantization::Nvfp4 {
        return split_nvfp4(all, map);
    }
    if quant == Quantization::Bnb {
        return crate::dequant::split_bnb(all, map);
    }
    if quant == Quantization::Bitnet {
        return crate::bitnet_packed::split_bitnet(all, map);
    }
    if quant == Quantization::CtMxfp4 {
        return crate::dequant::split_ct_mxfp4(all, map);
    }
    if let Quantization::CtAffine { bits, group, packed, zero_packed } = quant {
        return crate::dequant_bits::split_ct_affine(all, bits as usize, group as usize, packed, zero_packed, map);
    }
    if matches!(quant, Quantization::CtPacked { .. } | Quantization::CtInt8 { .. }) {
        return split_ct_int(all, quant, map);
    }
    let has_exl = all
        .iter()
        .any(|t| t.name.ends_with(".q_weight") || t.name.ends_with(".trellis"));
    if has_exl || matches!(quant, Quantization::Exl2 | Quantization::Exl3) {
        let declared = match quant {
            Quantization::Exl2 => Some(false),
            Quantization::Exl3 => Some(true),
            Quantization::Dense => None,
            _ => return Err("EXL tensors conflict with declared quantization method".into()),
        };
        return crate::exl2::split(all, declared, map);
    }
    if quant == Quantization::Fp8 {
        let mut scales = HashMap::new();
        let mut fp8_weights = Vec::new();
        let mut dense = Vec::new();
        for t in all {
            if t.name.ends_with(".input_scale") || t.name.ends_with(".input_scale_ub") || t.name.ends_with(".activation_scale") {
                continue;
            }
            if t.name.ends_with(".weight_scale") {
                let base = t.name.strip_suffix(".weight_scale").unwrap();
                scales.insert(base.to_string(), t);
            } else if t.name.ends_with(".weight_scale_inv") {
                let base = t.name.strip_suffix(".weight_scale_inv").unwrap();
                scales.insert(base.to_string(), t);
            } else if t.dtype == "F8_E4M3" && t.name.ends_with(".weight") {
                fp8_weights.push(t);
            } else {
                dense.push(t);
            }
        }
        if !fp8_weights.is_empty() && !scales.is_empty() {
            let mut packed = Vec::new();
            for w in fp8_weights {
                let base = w.name.strip_suffix(".weight").unwrap();
                let scale_tensor = scales.remove(base).ok_or_else(|| {
                    format!("missing weight_scale for FP8 weight {}", w.name)
                })?;
                if w.shape.len() != 2 {
                    return Err(format!("FP8 weight {} must have rank 2", w.name));
                }
                let rows = w.shape[0] as usize;
                let cols = w.shape[1] as usize;
                let scale_count = scale_tensor.shape.iter().product::<u64>() as usize;
                // a 2-D scale that is not one value or one per row holds tile scales; with a declared tile size an exact match of the tile grid
                // counts as well (a matrix no larger than one tile has a 1 x 1 grid, a layer with as many tile rows as rows a 1 x N grid)
                let grid_match = fp8_block.is_some_and(|(br, bc)| scale_tensor.shape[..] == [rows.div_ceil(br) as u64, cols.div_ceil(bc) as u64]);
                let tile_scales = scale_tensor.shape.len() == 2 && ((scale_count != 1 && scale_count != rows) || grid_match);
                if tile_scales {
                    let (br, bc) = fp8_block.ok_or_else(|| {
                        format!(
                            "{} has the 2-D scale shape {:?} but the quantization_config declares no weight_block_size",
                            w.name, scale_tensor.shape
                        )
                    })?;
                    let grid = [rows.div_ceil(br) as u64, cols.div_ceil(bc) as u64];
                    if scale_tensor.shape[..] != grid {
                        return Err(format!(
                            "{}: weight_scale_inv has the shape {:?}, the {br}x{bc} tiles of a {rows}x{cols} weight form a {}x{} grid",
                            w.name, scale_tensor.shape, grid[0], grid[1]
                        ));
                    }
                    let t = crate::symint::Fp8Block::new(w.payload.clone(), scale_values(&scale_tensor)?, rows, cols, br, bc)
                        .map_err(|e| format!("{}: {e}", w.name))?;
                    let mapped = map(&w.name)?
                        .ok_or_else(|| format!("packed tensor {:?} maps to a skipped tensor", w.name))?;
                    packed.push((mapped, PackedData::Fp8Block(t), w.shape.clone(), w.payload));
                    continue;
                }
                let parsed_scales = parse_fp8_scales(&scale_tensor, rows)?;
                let p = PackedData::Fp8Marlin {
                    weight: w.payload.clone(),
                    scales: parsed_scales,
                    rows,
                    cols,
                };
                let mapped = map(&w.name)?
                    .ok_or_else(|| format!("packed tensor {:?} maps to a skipped tensor", w.name))?;
                packed.push((mapped, p, w.shape.clone(), w.payload));
            }
            if !scales.is_empty() {
                return Err(format!(
                    "unmatched weight_scales in FP8 checkpoint: {:?}",
                    scales.keys().collect::<Vec<_>>()
                ));
            }
            return Ok((dense, packed));
        } else {
            dense.extend(fp8_weights);
            return Ok((dense, Vec::new()));
        }
    }
    let mut dense = Vec::new();
    let mut groups: BTreeMap<String, HashMap<String, Tensor>> = BTreeMap::new();
    for t in all {
        let suffix = if t.name.ends_with(".qweight") {
            Some("qweight")
        } else if t.name.ends_with(".qzeros") {
            Some("qzeros")
        } else if t.name.ends_with(".scales") {
            Some("scales")
        } else if t.name.ends_with(".g_idx") {
            Some("g_idx")
        } else {
            None
        };
        if let Some(suffix) = suffix {
            if matches!(quant, Quantization::Dense | Quantization::Fp8) {
                return Err(format!(
                    "packed quantization tensor {} has no matching supported quantization_config",
                    t.name
                ));
            }
            let base = &t.name[..t.name.len() - suffix.len()];
            let base = base
                .strip_suffix('.')
                .ok_or("malformed packed quantization tensor name")?
                .to_string();
            if groups
                .entry(base)
                .or_default()
                .insert(suffix.into(), t)
                .is_some()
            {
                return Err("duplicate packed quantization component".into());
            }
        } else {
            dense.push(t);
        }
    }
    let mut packed = Vec::new();
    for (base, mut g) in groups {
        let get = |g: &mut HashMap<String, Tensor>, k: &str| {
            g.remove(k)
                .ok_or_else(|| format!("packed tensor group {base:?} is missing {k}"))
        };
        let qw = get(&mut g, "qweight")?;
        let qz = get(&mut g, "qzeros")?;
        let scales = get(&mut g, "scales")?;
        let source_name = format!("{base}.weight");
        let (data, dims) = match quant {
            Quantization::Gptq { group } => {
                let in_features = qw
                    .shape
                    .first()
                    .copied()
                    .ok_or("GPTQ qweight must be rank 2")?
                    .checked_mul(8)
                    .ok_or("GPTQ input dimension overflow")?;
                let out_features = *qw.shape.get(1).ok_or("GPTQ qweight must be rank 2")?;
                if qw.shape.len() != 2
                    || qw.dtype != "I32"
                    || qz.dtype != "I32"
                    || !matches!(scales.dtype.as_str(), "F16" | "F32")
                {
                    return Err(format!(
                        "GPTQ components for {base:?} have unsupported rank/dtype"
                    ));
                }
                let expected_qz = vec![in_features.div_ceil(group), out_features / 8];
                if qz.shape != expected_qz
                    || scales.shape != vec![expected_qz[0], out_features]
                    || !out_features.is_multiple_of(8)
                {
                    return Err(format!(
                        "GPTQ component shapes for {base:?} do not match 4-bit GEMM layout"
                    ));
                }
                let gi = g.remove("g_idx");
                let gi_payload = if let Some(gi) = gi {
                    if gi.shape != vec![in_features] || gi.dtype != "I32" {
                        return Err(format!(
                            "GPTQ g_idx for {base:?} must be I32[{in_features}]"
                        ));
                    }
                    Some(gi.payload)
                } else {
                    None
                };
                let typ = if scales.dtype == "F16" {
                    ScaleType::F16
                } else {
                    ScaleType::F32
                };
                let p = PackedData::gptq_v1(
                    qw.payload.clone(),
                    qz.payload,
                    scales.payload,
                    gi_payload,
                    usize::try_from(in_features).map_err(|_| "GPTQ input dimension too large")?,
                    usize::try_from(out_features).map_err(|_| "GPTQ output dimension too large")?,
                    usize::try_from(group).map_err(|_| "GPTQ group size too large")?,
                    typ,
                )?;
                (p, vec![out_features, in_features])
            }
            Quantization::Awq { group } => {
                let in_features = *qw.shape.first().ok_or("AWQ qweight must be rank 2")?;
                let out_features = qw
                    .shape
                    .get(1)
                    .copied()
                    .ok_or("AWQ qweight must be rank 2")?
                    .checked_mul(8)
                    .ok_or("AWQ output dimension overflow")?;
                if qw.shape.len() != 2
                    || qw.dtype != "I32"
                    || qz.dtype != "I32"
                    || !matches!(scales.dtype.as_str(), "F16" | "F32")
                {
                    return Err(format!(
                        "AWQ components for {base:?} have unsupported rank/dtype"
                    ));
                }
                let groups = in_features / group;
                if !in_features.is_multiple_of(group)
                    || qz.shape != vec![groups, out_features / 8]
                    || scales.shape != vec![groups, out_features]
                {
                    return Err(format!(
                        "AWQ component shapes for {base:?} do not match GEMM layout"
                    ));
                }
                let typ = if scales.dtype == "F16" {
                    ScaleType::F16
                } else {
                    ScaleType::F32
                };
                let p = PackedData::awq_gemm(
                    qw.payload.clone(),
                    qz.payload,
                    scales.payload,
                    usize::try_from(in_features).map_err(|_| "AWQ input dimension too large")?,
                    usize::try_from(out_features).map_err(|_| "AWQ output dimension too large")?,
                    usize::try_from(group).map_err(|_| "AWQ group size too large")?,
                    typ,
                )?;
                (p, vec![out_features, in_features])
            }
            _ => return Err("packed int4 tensors require GPTQ or AWQ quantization_config".into()),
        };
        if !g.is_empty() {
            return Err(format!(
                "unsupported quantization component(s) for {base:?}: {:?}",
                g.keys().collect::<Vec<_>>()
            ));
        }
        let mapped = map(&source_name)?
            .ok_or_else(|| format!("packed tensor {source_name:?} maps to a skipped tensor"))?;
        packed.push((mapped, data, dims, qw.payload));
    }
    if matches!(quant, Quantization::Gptq { .. } | Quantization::Awq { .. }) && packed.is_empty() {
        return Err("quantization_config declares GPTQ/AWQ but no supported packed tensor groups were found".into());
    }
    if matches!(quant, Quantization::Fp8)
        && !dense
            .iter()
            .any(|t| matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E5M2"))
    {
        return Err(
            "quantization_config declares FP8 but no raw unscaled FP8 tensors were found".into(),
        );
    }
    Ok((dense, packed))
}
/// RWKV tensors that are one vector per layer (written flat, kept in full precision by the quantizer).
fn is_rwkv_vector(name: &str) -> bool {
    ["time_mix_lerp_", "channel_mix_lerp_", "time_mix_k_k", "time_mix_k_a", "time_mix_r_k", "time_mix_decay.weight", "time_mix_first", "time_mix_w0", "time_mix_a0", "time_mix_v0"]
        .iter()
        .any(|p| name.contains(p))
}

fn expected_shape(
    n: &str,
    h: u64,
    inter: u64,
    heads: u64,
    kv: u64,
    hd: u64,
    vocab: u64,
) -> Result<Option<Vec<u64>>, String> {
    let s = match n {
        "token_embd.weight" => vec![vocab, h],
        "output_norm.weight" | "output_norm.bias" | "token_embd_norm.weight" | "token_embd_norm.bias" => vec![h],
        "output.bias" => vec![vocab],
        "output.weight" => vec![vocab, h],
        "zaya_input_scale.weight" | "zaya_input_bias.weight" => vec![h],
        _ => {
            let tail = n.strip_prefix("blk.").ok_or("bad mapped tensor")?;
            let (_, p) = tail.split_once('.').ok_or("bad layer tensor")?;
            if p.starts_with("nextn.") {
                return Ok(None);
            }
            match p {
                "attn_norm.weight"
                | "attn_norm.bias"
                | "ffn_norm.bias"
                | "ffn_norm.weight"
                | "post_attention_norm.weight"
                | "post_ffw_norm.weight" => vec![h],
                // per-head or full-width depending on the architecture
                "attn_q_norm.weight" | "attn_k_norm.weight" => return Ok(None),
                "attn_q.weight" => vec![heads * hd, h],
                "attn_k.weight" | "attn_v.weight" => vec![kv * hd, h],
                "attn_output.weight" => vec![h, heads * hd],
                "ffn_gate.weight" | "ffn_up.weight" => vec![inter, h],
                "ffn_down.weight" => vec![h, inter],
                "attn_q.bias" => vec![heads * hd],
                "attn_k.bias" | "attn_v.bias" => vec![kv * hd],
                "attn_output.bias" | "ffn_down.bias" => vec![h],
                "ffn_gate.bias" | "ffn_up.bias" => vec![inter],
                _ => return Ok(None),
            }
        }
    };
    Ok(Some(s))
}
fn output_dtype(source: &str, requested: OutputDType) -> Result<String, String> {
    match requested {
        OutputDType::Preserve => Ok(source.into()),
        OutputDType::F16 | OutputDType::F32 if matches!(source, "F32" | "F16" | "BF16") => {
            Ok(if requested == OutputDType::F16 {
                "F16"
            } else {
                "F32"
            }
            .into())
        }
        _ => Err(format!("unsupported source dtype {source}")),
    }
}
/// The text alias of a vision model type (Qwen2-VL and friends carry the text shape under
/// the VL name; the text plan knows the alias, not the VL name).
fn text_alias(model_type: &str) -> Option<&'static str> {
    Some(match model_type {
        "qwen2_vl" => "qwen2_vl_text",
        "qwen2_5_vl" => "qwen2_5_vl_text",
        "qwen3_vl" => "qwen3_vl_text",
        "qwen3_vl_moe" => "qwen3_vl_moe_text",
        _ => return None,
    })
}

/// Multimodal configs keep the language model in `text_config` (or `thinker_config.text_config`); use that as the model config.
fn flatten_text_config(cfg: Value) -> Value {
    let thinker = cfg.get("thinker_config").filter(|v| v.is_object());
    let Some(mut text) = cfg
        .get("text_config")
        .or_else(|| thinker.and_then(|t| t.get("text_config")))
        .filter(|v| v.is_object())
        .cloned()
    else {
        // Qwen2-VL / 2.5-VL carry no text_config: the text shape sits at the top level under
        // the VL model_type. The vision plan is already taken from the original config in
        // `convert`, so the text plan sees the `<family>_text` alias it knows.
        let mut cfg = cfg;
        if let Some(mt) = cfg.get("model_type").and_then(Value::as_str).map(str::to_owned) {
            if let Some(alias) = text_alias(&mt) {
                if let Some(obj) = cfg.as_object_mut() {
                    obj.insert("model_type".into(), Value::String(alias.into()));
                }
            }
        }
        return cfg;
    };
    for key in [
        "model_type",
        "tie_word_embeddings",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "vocab_size",
    ] {
        if text.get(key).is_none() {
            if let Some(v) = thinker.and_then(|t| t.get(key)).or_else(|| cfg.get(key)) {
                text[key] = v.clone();
            }
        }
    }
    // a text_config that inherits the VL model_type gets the text alias (`Plan::from_config`
    // knows the alias, not the VL name; the vision plan was taken from the original config)
    if let Some(mt) = text.get("model_type").and_then(Value::as_str).map(str::to_owned) {
        if let Some(alias) = text_alias(&mt) {
            if let Some(obj) = text.as_object_mut() {
                obj.insert("model_type".into(), Value::String(alias.into()));
            }
        }
    }
    text
}

pub(crate) fn row_permutation(
    arch: &str,
    name: &str,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
) -> Result<Option<Vec<usize>>, String> {
    if matches!(arch, "qwen3next" | "g9v3") && name.ends_with("attn_q.weight") {
        // rows are stored per head as [query; gate]; GGUF wants all queries, then all gates
        let (h, d) = (heads as usize, head_dim as usize);
        let mut order = vec![0usize; 2 * h * d];
        for head in 0..h {
            for part in 0..2 {
                for i in 0..d {
                    order[part * h * d + head * d + i] = head * 2 * d + part * d + i;
                }
            }
        }
        return Ok(Some(order));
    }
    if arch == "gptneox" && name.contains(".attn_qkv.") {
        // fused rows are stored per head as [q; k; v]; GGUF wants all q rows, then k, then v
        let (h, d) = (heads as usize, head_dim as usize);
        let mut order = vec![0usize; 3 * h * d];
        for head in 0..h {
            for part in 0..3 {
                for i in 0..d {
                    order[part * h * d + head * d + i] = head * 3 * d + part * d + i;
                }
            }
        }
        return Ok(Some(order));
    }
    if arch == "internlm2" && (name.ends_with("attn_qkv.weight") || name.ends_with("attn_qkv.bias")) {
        // Rows are grouped per KV head as [q .. q, k, v] (`heads / kv_heads` query heads). GGUF wants all
        // queries, then all keys, then all values, with the Q/K rows of every head interleaved
        // (rotary pairs adjacent, the layout of llama GGUFs).
        let (h, kv, d) = (heads as usize, kv_heads as usize, head_dim as usize);
        if kv == 0 || h % kv != 0 || d % 2 != 0 {
            return Err("InternLM2 needs heads divisible by kv_heads and an even head_dim".into());
        }
        let group = h / kv;
        let source = |kind: usize, head: usize, row: usize| -> usize {
            // kind 0 = q (head index over all query heads), 1 = k, 2 = v (head index over KV heads)
            let (g, slot) = match kind {
                0 => (head / group, head % group),
                1 => (head, group),
                _ => (head, group + 1),
            };
            (g * (group + 2) + slot) * d + row
        };
        let half = d / 2;
        let mut order = Vec::with_capacity((h + 2 * kv) * d);
        for (kind, count) in [(0usize, h), (1, kv), (2, kv)] {
            for head in 0..count {
                if kind == 2 {
                    order.extend((0..d).map(|row| source(kind, head, row)));
                } else {
                    let mut chunk = vec![0usize; d];
                    for src in 0..d {
                        let local = if src < half { 2 * src } else { 2 * (src - half) + 1 };
                        chunk[local] = source(kind, head, src);
                    }
                    order.extend(chunk);
                }
            }
        }
        return Ok(Some(order));
    }
    if !matches!(arch, "llama" | "nanbeige" | "mistral" | "granite" | "muse-glimmer" | "deepseek" | "exaone" | "minicpm" | "bitnet") {
        return Ok(None);
    }
    let count = if name.ends_with("attn_q.weight") || name.ends_with("attn_q.bias") {
        Some(heads)
    } else if name.ends_with("attn_k.weight") || name.ends_with("attn_k.bias") {
        Some(kv_heads)
    } else {
        None
    };
    let Some(count) = count else { return Ok(None) };
    if !head_dim.is_multiple_of(2) {
        return Err("Llama/Mistral RoPE requires an even head_dim for Q/K row conversion".into());
    }
    let rows = count
        .checked_mul(head_dim)
        .ok_or("Q/K row count overflow")?;
    let rows = usize::try_from(rows).map_err(|_| "Q/K row count does not fit usize")?;
    let hd = usize::try_from(head_dim).map_err(|_| "head_dim does not fit usize")?;
    let half = hd / 2;
    let mut order = vec![0usize; rows];
    for h in 0..usize::try_from(count).map_err(|_| "head count does not fit usize")? {
        let base = h * hd;
        for src in 0..hd {
            let local = if src < half {
                2 * src
            } else {
                2 * (src - half) + 1
            };
            order[base + local] = base + src;
        }
    }
    Ok(Some(order))
}

pub(crate) fn tokenizer(
    dir: &Path,
    model_vocab: u64,
    model_config: &Value,
) -> Result<(usize, Vec<(String, Meta)>), String> {
    // the RWKV world vocabulary is a byte-string list with greedy matching, not a BPE
    if let Some(found) = crate::rwkv_vocab::meta(dir, model_vocab)? {
        return Ok(found);
    }
    let p = dir.join("tokenizer.json");
    let compat_dir = dir.join("tokenizer-compat");
    let compat_p = compat_dir.join("tokenizer.json");
    let mut imported = None;
    let raw = if p.is_file() {
        fs::read(p).map_err(|e| format!("read tokenizer.json: {e}"))?
    } else if compat_p.is_file() {
        fs::read(compat_p).map_err(|e| format!("read tokenizer-compat/tokenizer.json: {e}"))?
    } else {
        let config_tc = {
            let cfgp = dir.join("tokenizer_config.json");
            if cfgp.is_file() {
                serde_json::from_slice::<Value>(&fs::read(cfgp).map_err(|e| format!("read tokenizer_config.json: {e}"))?)
                    .map_err(|e| format!("invalid tokenizer_config.json: {e}"))?
            } else {
                Value::Null
            }
        };
        let found = crate::tokenizer_import::load(dir, model_config, &config_tc)?.ok_or(
            "no tokenizer found: expected tokenizer.json, tekken.json, a tiktoken rank file (tiktoken.model, qwen.tiktoken, *.tiktoken)              or a SentencePiece model (tokenizer.model, spiece.model, sentencepiece.bpe.model)",
        )?;
        eprintln!("tokenizer: converted {}", found.source);
        let raw = found.json.clone().into_bytes();
        imported = Some(found);
        raw
    };
    let raw_text =
        String::from_utf8(raw.clone()).map_err(|e| format!("tokenizer.json is not UTF-8: {e}"))?;
    let mut t: Value =
        serde_json::from_slice(&raw).map_err(|e| format!("invalid tokenizer.json: {e}"))?;
    let model = t.get("model").ok_or("tokenizer.json missing model")?;
    let model_type_owned = model.get("type").and_then(Value::as_str).unwrap_or("BPE").to_owned();
    let model_type = model_type_owned.as_str();
    if !matches!(model_type, "BPE" | "Unigram") {
        return Err(format!("unsupported tokenizer model type {model_type:?}"));
    }
    let mut pieces = Vec::<String>::new();
    let mut occupied = Vec::<bool>::new();
    let mut scores = Vec::<f32>::new();
    let mut merges = Vec::new();
    if let Some(v) = model.get("vocab").and_then(Value::as_object) {
        let max = v.values().filter_map(Value::as_u64).max().unwrap_or(0);
        if max > 10_000_000 {
            return Err("tokenizer vocabulary exceeds safety limit".into());
        }
        pieces.resize(max as usize + 1, String::new());
        occupied.resize(pieces.len(), false);
        for (s, id) in v {
            let id = usize::try_from(id.as_u64().ok_or("invalid tokenizer vocabulary id")?)
                .map_err(|_| "token id does not fit usize")?;
            if occupied[id] {
                return Err("duplicate tokenizer vocabulary id".into());
            }
            pieces[id] = s.clone();
            occupied[id] = true;
        }
    } else if let Some(v) = model.get("vocab").and_then(Value::as_array) {
        for item in v {
            let pair = item.as_array().ok_or("invalid Unigram vocabulary entry")?;
            pieces.push(
                pair.first()
                    .and_then(Value::as_str)
                    .ok_or("invalid Unigram vocabulary token")?
                    .to_string(),
            );
            occupied.push(true);
            let score = pair.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32;
            if !score.is_finite() {
                return Err("non-finite Unigram tokenizer score".into());
            }
            scores.push(score);
        }
    } else {
        return Err("unsupported tokenizer.json model vocabulary".into());
    }
    if let Some(ms) = model.get("merges").and_then(Value::as_array) {
        for m in ms {
            merges.push(match m {
                Value::String(s) => s.clone(),
                Value::Array(a) if a.len() == 2 => format!(
                    "{} {}",
                    a.first().and_then(Value::as_str).ok_or("invalid merge")?,
                    a.get(1).and_then(Value::as_str).ok_or("invalid merge")?
                ),
                _ => return Err("invalid tokenizer merge".into()),
            });
        }
    }
    if model_type == "Unigram" && scores.len() != pieces.len() {
        return Err("Unigram tokenizer scores do not match vocabulary".into());
    }
    let mut types = vec![1u32; pieces.len()];
    let cfgp = if dir.join("tokenizer_config.json").exists() {
        dir.join("tokenizer_config.json")
    } else {
        compat_dir.join("tokenizer_config.json")
    };
    let mut tc: Value = if cfgp.exists() {
        serde_json::from_slice(
            &fs::read(cfgp).map_err(|e| format!("read tokenizer_config.json: {e}"))?,
        )
        .map_err(|e| format!("invalid tokenizer_config.json: {e}"))?
    } else {
        Value::Null
    };
    if let Some(found) = &imported {
        // values the tokenizer file itself defines apply where tokenizer_config.json is silent
        if tc.is_null() {
            tc = Value::Object(Map::new());
        }
        if let Some(dst) = tc.as_object_mut() {
            for (k, v) in &found.defaults {
                dst.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    let smp = dir.join("special_tokens_map.json");
    if smp.is_file() {
        let sm: Value = serde_json::from_slice(
            &fs::read(smp).map_err(|e| format!("read special_tokens_map.json: {e}"))?,
        )
        .map_err(|e| format!("invalid special_tokens_map.json: {e}"))?;
        if let Some(dst) = tc.as_object_mut() {
            if let Some(src) = sm.as_object() {
                for k in ["bos_token", "eos_token", "unk_token"] {
                    if !dst.contains_key(k) {
                        if let Some(v) = src.get(k) {
                            dst.insert(k.into(), v.clone());
                        }
                    }
                }
            }
        } else {
            tc = sm;
        }
    }
    let mut ids = HashMap::<String, u32>::new();
    for (i, s) in pieces.iter().enumerate() {
        ids.insert(s.clone(), i as u32);
    }
    if let Some(added) = t.get("added_tokens").and_then(Value::as_array) {
        for a in added {
            let id = usize::try_from(
                a.get("id")
                    .and_then(Value::as_u64)
                    .ok_or("invalid added token id")?,
            )
            .map_err(|_| "added token id does not fit usize")?;
            if id > 10_000_000 {
                return Err("tokenizer vocabulary exceeds safety limit".into());
            }
            let content = a
                .get("content")
                .and_then(Value::as_str)
                .ok_or("invalid added token content")?;
            if id >= pieces.len() {
                pieces.resize(id + 1, String::new());
                occupied.resize(id + 1, false);
                types.resize(id + 1, 1);
                if model_type == "Unigram" {
                    scores.resize(id + 1, 0.0);
                }
            }
            if occupied[id] && pieces[id] != content {
                return Err("added token id conflicts with model vocabulary".into());
            }
            pieces[id] = content.into();
            occupied[id] = true;
            types[id] = if a.get("special").and_then(Value::as_bool) == Some(true) {
                3
            } else {
                4
            };
            ids.insert(content.into(), id as u32);
        }
    }
    // tokenizer_config.json's added_tokens_decoder: the VL placeholder tokens
    // (<|image_pad|>, <|video_pad|>, <|vision_start|>, ...) live here, not in
    // tokenizer.json, so without this merge they never become tokens the encoder can
    // find in a prompt. tokenizer.json wins, as in transformers, which adds only the
    // tokens the fast tokenizer lacks: an id that is already taken keeps the token of
    // tokenizer.json (one warning line for the whole table), an id that is free gets the
    // decoder entry with its own flags. When nothing was added the stored text is the
    // input bytes, unchanged.
    let mut decoder_added: Vec<Value> = Vec::new();
    let mut decoder_differs = false;
    if let Some(decoder) = tc.get("added_tokens_decoder").and_then(Value::as_object) {
        for (id_text, entry) in decoder {
            let Ok(id) = id_text.parse::<usize>() else { continue };
            if id > 10_000_000 {
                return Err("tokenizer vocabulary exceeds safety limit".into());
            }
            let Some(content) = entry.get("content").and_then(Value::as_str) else { continue };
            if id < pieces.len() && occupied[id] {
                if pieces[id] != content {
                    decoder_differs = true;
                }
                continue;
            }
            if id >= pieces.len() {
                pieces.resize(id + 1, String::new());
                occupied.resize(id + 1, false);
                types.resize(id + 1, 1);
                if model_type == "Unigram" {
                    scores.resize(id + 1, 0.0);
                }
            }
            pieces[id] = content.into();
            occupied[id] = true;
            types[id] = if entry.get("special").and_then(Value::as_bool) == Some(true) { 3 } else { 4 };
            ids.insert(content.into(), id as u32);
            let flag = |key: &str| entry.get(key).and_then(Value::as_bool).unwrap_or(false);
            let mut entry_map = serde_json::Map::new();
            entry_map.insert("id".into(), Value::from(id as u64));
            entry_map.insert("content".into(), Value::String(content.to_owned()));
            entry_map.insert("special".into(), Value::Bool(flag("special")));
            entry_map.insert("single_word".into(), Value::Bool(flag("single_word")));
            entry_map.insert("lstrip".into(), Value::Bool(flag("lstrip")));
            entry_map.insert("rstrip".into(), Value::Bool(flag("rstrip")));
            entry_map.insert("normalized".into(), Value::Bool(flag("normalized")));
            decoder_added.push(Value::Object(entry_map));
        }
    }
    if decoder_differs {
        eprintln!("tokenizer: added_tokens_decoder differs from tokenizer.json for some ids; tokenizer.json wins");
    }
    let raw_text = if decoder_added.is_empty() {
        raw_text
    } else {
        if let Some(added) = t.get_mut("added_tokens").and_then(Value::as_array_mut) {
            for entry in decoder_added.iter() {
                let id = entry.get("id").and_then(Value::as_u64);
                if !added.iter().any(|a| a.get("id").and_then(Value::as_u64) == id) {
                    added.push(entry.clone());
                }
            }
        } else if let Some(obj) = t.as_object_mut() {
            obj.insert("added_tokens".into(), Value::Array(decoder_added));
        }
        t.to_string()
    };
    if occupied.iter().any(|present| !present) {
        return Err(
            "tokenizer vocabulary contains missing ids inside the declared tokenizer vocabulary"
                .into(),
        );
    }
    let real_vocab = pieces.len();
    let target =
        usize::try_from(model_vocab).map_err(|_| "config vocab_size does not fit usize")?;
    if real_vocab > target {
        return Err(format!(
            "tokenizer has {real_vocab} real tokens, exceeding config vocab_size {model_vocab}"
        ));
    }
    if target > 10_000_000 {
        return Err("config vocab_size exceeds tokenizer safety limit".into());
    }
    let mut unique: HashSet<String> = pieces.iter().cloned().collect();
    for id in real_vocab..target {
        let mut unused = format!("<|fllm_unused_{id}|>");
        while unique.contains(&unused) {
            unused.push('_');
        }
        unique.insert(unused.clone());
        pieces.push(unused);
        types.push(5);
        if model_type == "Unigram" {
            scores.push(-1.0e9);
        }
    }
    let ggml_model = match &imported {
        Some(found) => found.ggml_model,
        None if model_type == "Unigram" => "llama",
        None => "gpt2",
    };
    let mut meta = vec![
        ("tokenizer.huggingface.json".into(), Meta::Str(raw_text)),
        ("tokenizer.ggml.model".into(), Meta::Str(ggml_model.into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("default".into())),
        ("tokenizer.ggml.tokens".into(), Meta::Strs(pieces.clone())),
        ("tokenizer.ggml.token_type".into(), Meta::U32s(types)),
        ("tokenizer.ggml.merges".into(), Meta::Strs(merges)),
    ];
    if model_type == "Unigram" {
        meta.push(("tokenizer.ggml.scores".into(), Meta::F32s(scores)));
    }
    for (key, field, config_key) in [
        ("eos_token_id", "eos_token", "eos_token_id"),
        ("eot_token_id", "eos_token", "eos_token_id"),
        ("bos_token_id", "bos_token", "bos_token_id"),
        ("unknown_token_id", "unk_token", "unk_token_id"),
    ] {
        let from_token = tc.get(field).and_then(|v| {
            let token = v
                .get("content")
                .and_then(Value::as_str)
                .or_else(|| v.as_str());
            token
                .and_then(|s| ids.get(s).copied())
                .map(u64::from)
                .or_else(|| json_id(v))
        });
        // the token the reference tokenizer really puts in front of a prompt (its post-processor template) wins over the
        // model configuration, which may name another id (Helium: config 0, template `<s>` = 1)
        let template_bos = if key == "bos_token_id" { post_processor_bos(&t).map(u64::from) } else { None };
        let id = from_token
            .or(template_bos)
            .or_else(|| model_config.get(config_key).and_then(json_id));
        if let Some(id) = id {
            if id >= real_vocab as u64 {
                return Err(format!("special token {key} id {id} is outside tokenizer's real vocabulary of {real_vocab} tokens"));
            }
            let id = u32::try_from(id)
                .map_err(|_| format!("special token {key} id exceeds GGUF range"))?;
            meta.push((format!("tokenizer.ggml.{key}"), Meta::U32(id)));
        }
    }
    if let Some(values) = model_config.get("eos_token_id").and_then(Value::as_array) {
        if values.is_empty() {
            return Err("config eos_token_id array is empty".into());
        }
        let mut eos_ids = Vec::with_capacity(values.len());
        for value in values {
            let id = value
                .as_u64()
                .ok_or("config eos_token_id array must contain only unsigned integer IDs")?;
            if id >= real_vocab as u64 {
                return Err(format!("special token eos_token_id {id} is outside tokenizer's real vocabulary of {real_vocab} tokens"));
            }
            eos_ids.push(
                u32::try_from(id).map_err(|_| "special token eos_token_id exceeds GGUF range")?,
            );
        }
        meta.push((
            "tokenizer.huggingface.eos_token_ids".into(),
            Meta::U32s(eos_ids),
        ));
    }
    // an explicit `add_bos_token` of the tokenizer configuration decides; without one the template of the tokenizer.json
    // post-processor does (it is what transformers follows: BitNet and Helium put BOS in front through it)
    if let Some(v) = tc.get("add_bos_token").and_then(Value::as_bool) {
        meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(v)));
    } else if post_processor_bos(&t).is_some() {
        meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)));
    }
    if let Some(v) = tc.get("add_eos_token").and_then(Value::as_bool) {
        meta.push(("tokenizer.ggml.add_eos_token".into(), Meta::Bool(v)));
    }
    meta.extend(chat_template_meta(dir, &tc)?);
    Ok((real_vocab, meta))
}
/// Id of the special token that the `single` template of a tokenizer.json post-processor puts in front of a prompt
/// (`TemplateProcessing`, also inside a `Sequence`), if there is one.
fn post_processor_bos(tokenizer: &Value) -> Option<u32> {
    fn find(processor: &Value) -> Option<u32> {
        match processor.get("type").and_then(Value::as_str) {
            Some("TemplateProcessing") => {
                let first = processor.get("single")?.as_array()?.first()?;
                let name = first.get("SpecialToken")?.get("id")?.as_str()?;
                let id = processor.get("special_tokens")?.get(name)?.get("ids")?.as_array()?.first()?.as_u64()?;
                u32::try_from(id).ok()
            }
            Some("Sequence") => processor.get("processors")?.as_array()?.iter().find_map(find),
            _ => None,
        }
    }
    find(tokenizer.get("post_processor")?)
}

/// Chat templates of a checkpoint as `tokenizer.chat_template` (default) and `tokenizer.chat_template.<name>` (named,
/// for example `tool_use`), in the precedence `transformers` uses: `chat_template.jinja`, then `chat_template.json`
/// (`{"chat_template": ...}`), then `tokenizer_config.json` (a string, or a list of `{"name", "template"}`), plus
/// the named files in `additional_chat_templates/`.
pub(crate) fn chat_template_meta(dir: &Path, tc: &Value) -> Result<Vec<(String, Meta)>, String> {
    let mut found: Vec<(String, String)> = Vec::new();
    let mut add = |name: &str, text: &str| {
        if !found.iter().any(|(n, _)| n == name) {
            found.push((name.to_owned(), text.to_owned()));
        }
    };
    let jinja = if dir.join("chat_template.jinja").is_file() {
        dir.join("chat_template.jinja")
    } else {
        dir.join("tokenizer-compat").join("chat_template.jinja")
    };
    if jinja.is_file() {
        let text = fs::read_to_string(&jinja).map_err(|e| format!("read chat_template.jinja: {e}"))?;
        add("default", &text);
    }
    let extra = dir.join("additional_chat_templates");
    if extra.is_dir() {
        let mut names: Vec<_> = fs::read_dir(&extra)
            .map_err(|e| format!("read additional_chat_templates: {e}"))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "jinja"))
            .collect();
        names.sort();
        for p in names {
            if let Some(name) = p.file_stem().and_then(|s| s.to_str()) {
                let text = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                add(name, &text);
            }
        }
    }
    let mut add_value = |value: Option<&Value>| match value {
        Some(Value::String(s)) => add("default", s),
        Some(Value::Array(items)) => {
            for item in items {
                if let (Some(name), Some(text)) = (
                    item.get("name").and_then(Value::as_str),
                    item.get("template").and_then(Value::as_str),
                ) {
                    add(name, text);
                }
            }
        }
        Some(Value::Object(map)) => {
            for (name, text) in map {
                if let Some(text) = text.as_str() {
                    add(name, text);
                }
            }
        }
        _ => {}
    };
    let json_path = dir.join("chat_template.json");
    if json_path.is_file() {
        let v: Value = serde_json::from_slice(
            &fs::read(&json_path).map_err(|e| format!("read chat_template.json: {e}"))?,
        )
        .map_err(|e| format!("invalid chat_template.json: {e}"))?;
        add_value(v.get("chat_template"));
    }
    add_value(tc.get("chat_template"));
    let mut out = Vec::new();
    for (name, text) in found {
        if text.trim().is_empty() {
            continue;
        }
        let key = if name == "default" {
            "tokenizer.chat_template".to_owned()
        } else if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            format!("tokenizer.chat_template.{name}")
        } else {
            eprintln!("warning: ignoring chat template with unsupported name {name:?}");
            continue;
        };
        out.push((key, Meta::Str(text)));
    }
    Ok(out)
}
/// The sampling defaults of a Hugging Face checkpoint (`generation_config.json`) as `general.sampling.*` metadata,
/// the key family GGUF files use for sampling defaults. The server applies them to requests that leave the parameter out
/// (`--generation-config`). A missing or unreadable file, and values a sampler cannot use, add nothing.
pub(crate) fn sampling_defaults(dir: &Path) -> Vec<(String, Meta)> {
    let Some(config) = fs::read(dir.join("generation_config.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<Value>(&raw).ok())
    else {
        return Vec::new();
    };
    let number = |key: &str, min: f64, max: f64| {
        config
            .get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= min && *v <= max)
            .map(|v| v as f32)
    };
    let mut meta = Vec::new();
    for (key, name, min, max) in [
        ("temperature", "temp", 0.0, 100.0),
        ("top_p", "top_p", 0.0, 1.0),
        ("min_p", "min_p", 0.0, 1.0),
        ("repetition_penalty", "penalty_repeat", 0.0001, 100.0),
    ] {
        if let Some(v) = number(key, min, max) {
            meta.push((format!("general.sampling.{name}"), Meta::F32(v)));
        }
    }
    if let Some(k) = config
        .get("top_k")
        .and_then(Value::as_u64)
        .and_then(|k| u32::try_from(k).ok())
    {
        meta.push(("general.sampling.top_k".into(), Meta::U32(k)));
    }
    meta
}
fn json_id(v: &Value) -> Option<u64> {
    if let Some(x) = v.as_u64() {
        Some(x)
    } else if let Some(a) = v.as_array() {
        a.first().and_then(Value::as_u64)
    } else {
        v.get("id").and_then(Value::as_u64)
    }
}


fn pack_spec_out_tensor(t: &safetensors::Tensor, name: String, target_dtype: OutputDType) -> Result<OutTensor, CheckpointError> {
    let dtype = match target_dtype {
        OutputDType::Preserve => {
            if t.dtype == "BF16" { "BF16".to_string() }
            else if t.dtype == "F32" { "F32".to_string() }
            else { "F16".to_string() }
        }
        OutputDType::F32 => "F32".to_string(),
        OutputDType::F16 => "F16".to_string(),
    };
    if dtype == t.dtype {
        Ok(OutTensor {
            name,
            dims: t.shape.clone(),
            source_dtype: t.dtype.clone(),
            dtype,
            data: t.payload.clone(),
            packed: None,
            data_len: t.payload.as_slice().len() as u64,
            source_for_output: None,
            add: 0.0,
            owned: None,
            parts: Vec::new(),
        })
    } else {
        let num_elements = t.shape.iter().product::<u64>() as usize;
        let mut bytes = Vec::with_capacity(num_elements * if dtype == "F32" { 4 } else { 2 });
        let src_bytes = t.payload.as_slice();
        let src_elem_size = match t.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => 2,
        };
        for i in 0..num_elements {
            let at = i * src_elem_size;
            if at + src_elem_size <= src_bytes.len() {
                let v = crate::gguf::to_f32(&t.dtype, &src_bytes[at..at + src_elem_size])
                    .map_err(|e| CheckpointError::Invalid(e.to_string()))?;
                crate::gguf::append_converted(&mut bytes, &dtype, v)
                    .map_err(|e| CheckpointError::Invalid(e.to_string()))?;
            }
        }
        let data_len = bytes.len() as u64;
        Ok(OutTensor {
            name,
            dims: t.shape.clone(),
            source_dtype: t.dtype.clone(),
            dtype,
            data: safetensors::Payload::Owned(std::sync::Arc::new(Vec::new()), 0..0),
            packed: None,
            data_len,
            source_for_output: None,
            add: 0.0,
            owned: Some(bytes),
            parts: Vec::new(),
        })
    }
}

fn convert_spec_head(
    input: &Path,
    output: &Path,
    options: ConvertOptions,
    kind: SpecHeadKind,
) -> Result<ConversionReport, CheckpointError> {
    if output.exists() && !options.overwrite {
        return Err(format!("output already exists: {}", output.display()).into());
    }
    let root = if input.is_dir() {
        input
    } else {
        input
            .parent()
            .ok_or("checkpoint file has no parent directory")?
    };
    let cfg_path = root.join("config.json");
    let cfg: Value = if cfg_path.is_file() {
        serde_json::from_slice(&fs::read(&cfg_path).map_err(|e| format!("read config.json: {e}"))?)
            .unwrap_or(Value::Null)
    } else {
        Value::Null
    };

    let all = safetensors::read_checkpoint(input)?;
    let mut meta: Vec<(String, Meta)> = Vec::new();
    meta.push(("general.architecture".to_string(), Meta::Str("spec_head".to_string())));
    meta.push(("spec_head.kind".to_string(), Meta::Str(kind.name().to_string())));

    let mut outs = Vec::new();
    let mut skipped = Vec::new();

    match kind {
        SpecHeadKind::Medusa => {
            let num_heads_cfg = cfg.get("medusa_num_heads")
                .or_else(|| cfg.get("num_heads"))
                .and_then(Value::as_u64);
            let mut detected_heads = 0usize;
            for t in &all {
                if t.name.contains("medusa") {
                    let out_name = if t.name.starts_with("medusa_heads.") || t.name.starts_with("medusa_head.") {
                        format!("spec_head.{}", t.name)
                    } else {
                        format!("spec_head.medusa.{}", t.name)
                    };
                    for part in t.name.split('.') {
                        if let Ok(idx) = part.parse::<usize>() {
                            detected_heads = detected_heads.max(idx + 1);
                            break;
                        }
                    }
                    let out_t = pack_spec_out_tensor(t, out_name, options.output_dtype)?;
                    outs.push(out_t);
                } else {
                    skipped.push(t.name.clone());
                }
            }
            let num_heads = num_heads_cfg.unwrap_or(detected_heads as u64).max(1);
            meta.push(("spec_head.num_heads".to_string(), Meta::U32(num_heads as u32)));
        }
        SpecHeadKind::Eagle | SpecHeadKind::Eagle3 => {
            let hidden_cfg = cfg.get("hidden_size").and_then(Value::as_u64);
            let mut detected_hidden = 0u64;
            for t in &all {
                let name = &t.name;
                let mapped_name = if name.contains("fc.") {
                    if let Some(&dim) = t.shape.first() {
                        detected_hidden = detected_hidden.max(dim);
                    }
                    Some(format!("spec_head.fc.{}", name.rsplit('.').next().unwrap_or("weight")))
                } else if name.contains("layers.") || name.contains("model.layers.") {
                    let suffix = if let Some(pos) = name.find("layers.") {
                        &name[pos..]
                    } else {
                        name.as_str()
                    };
                    Some(format!("spec_head.{}", suffix))
                } else if name.contains("lm_head") || name.contains("head.") {
                    Some("spec_head.head.weight".to_string())
                } else {
                    None
                };
                if let Some(out_name) = mapped_name {
                    let out_t = pack_spec_out_tensor(t, out_name, options.output_dtype)?;
                    outs.push(out_t);
                } else {
                    skipped.push(t.name.clone());
                }
            }
            let hidden = hidden_cfg.unwrap_or(detected_hidden);
            if hidden > 0 {
                meta.push(("spec_head.hidden_size".to_string(), Meta::U32(hidden as u32)));
            }
            meta.push(("spec_head.num_layers".to_string(), Meta::U32(1u32)));
            if kind == SpecHeadKind::Eagle3 {
                if let Some(layers) = cfg.get("eagle_layers").or_else(|| cfg.get("feature_layers")).and_then(Value::as_array) {
                    let layer_indices: Vec<u32> = layers.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect();
                    meta.push(("spec_head.feature_layers".to_string(), Meta::U32s(layer_indices)));
                }
            }
        }
    }

    if outs.is_empty() {
        return Err(CheckpointError::Invalid(format!("no tensors matched for spec-head kind {}", kind.name())));
    }

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_path(output);
    let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| -> std::io::Result<u64> {
        let size = gguf::write_to(&mut f, &meta, &outs)?;
        f.sync_all()?;
        drop(f);
        commit_output(&tmp, output, options.overwrite)?;
        Ok(size)
    })();
    let bytes_written = match result {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
    };

    Ok(ConversionReport {
        architecture: format!("spec_head_{}", kind.name()),
        tensors_written: outs.len(),
        bytes_written,
        skipped_tensors: skipped,
        output: output.to_owned(),
    })
}

#[cfg(test)]
mod sampling_defaults_tests {
    use super::{sampling_defaults, Meta};

    #[test]
    fn generation_config_becomes_sampling_metadata() {
        let dir = std::env::temp_dir().join(format!("fllm-sampling-meta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(sampling_defaults(&dir).is_empty(), "no file, no metadata");
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"do_sample": true, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.1, "min_p": 3.5, "eos_token_id": 2}"#,
        )
        .unwrap();
        let meta = sampling_defaults(&dir);
        let find = |name: &str| meta.iter().find(|(k, _)| k == name).map(|(_, v)| v);
        assert!(matches!(find("general.sampling.temp"), Some(Meta::F32(v)) if (*v - 0.6).abs() < 1e-6));
        assert!(matches!(find("general.sampling.top_p"), Some(Meta::F32(v)) if (*v - 0.95).abs() < 1e-6));
        assert!(matches!(find("general.sampling.top_k"), Some(Meta::U32(20))));
        assert!(matches!(find("general.sampling.penalty_repeat"), Some(Meta::F32(_))));
        assert!(find("general.sampling.min_p").is_none(), "min_p above 1 is dropped");
        std::fs::write(dir.join("generation_config.json"), "not json").unwrap();
        assert!(sampling_defaults(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod template_bos_tests {
    use super::post_processor_bos;
    use serde_json::json;

    #[test]
    fn bos_comes_from_the_post_processor_template() {
        let helium = json!({"post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}}});
        assert_eq!(post_processor_bos(&helium), Some(1));
        let llama3 = json!({"post_processor": {"type": "Sequence", "processors": [{"type": "ByteLevel"}, {"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {"<|begin_of_text|>": {"id": "<|begin_of_text|>", "ids": [128000], "tokens": ["<|begin_of_text|>"]}}}]}});
        assert_eq!(post_processor_bos(&llama3), Some(128000));
        // a plain byte-level processor, a template that starts with the sequence, or no post-processor: no BOS
        assert_eq!(post_processor_bos(&json!({"post_processor": {"type": "ByteLevel"}})), None);
        let eos_only = json!({"post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}}}});
        assert_eq!(post_processor_bos(&eos_only), None);
        assert_eq!(post_processor_bos(&json!({"post_processor": null})), None);
        assert_eq!(post_processor_bos(&json!({})), None);
    }
}

#[cfg(test)]
mod quantization_config_tests {
    use super::{check_config, compressed_tensors, fp8_block_size, quantization, Quantization};
    use serde_json::json;

    fn ct(weights: serde_json::Value, format: &str) -> serde_json::Value {
        json!({"quant_method": "compressed-tensors", "format": format, "config_groups": {"group_0": {"targets": ["Linear"], "weights": weights}}})
    }

    #[test]
    fn modelopt_methods_and_algorithms() {
        let nv = json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}});
        assert_eq!(quantization(&nv).unwrap(), Quantization::Nvfp4);
        let fp8 = json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}});
        assert_eq!(quantization(&fp8).unwrap(), Quantization::Fp8);
        let bad = json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "INT8_SQ"}});
        assert!(quantization(&bad).unwrap_err().contains("only NVFP4 and FP8"));
        let other = json!({"quantization_config": {"quant_method": "some_new_method"}});
        assert!(quantization(&other).unwrap_err().contains("supported: gptq, awq"));
        let bnb_flags = json!({"quantization_config": {"quant_method": "bitsandbytes"}});
        assert!(quantization(&bnb_flags).unwrap_err().contains("neither load_in_4bit nor load_in_8bit"));
        let bnb = json!({"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4"}});
        assert_eq!(quantization(&bnb).unwrap(), Quantization::Bnb);
        let oss = json!({"quantization_config": {"quant_method": "mxfp4", "modules_to_not_convert": ["self_attn"]}});
        assert_eq!(quantization(&oss).unwrap(), Quantization::Mxfp4);
        assert_eq!(quantization(&json!({})).unwrap(), Quantization::Dense);
    }

    #[test]
    fn autoround_exports_read_as_gptq_or_awq() {
        let gptq = json!({"quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": true, "packing_format": "auto_round:auto_gptq", "extra_config": {}}});
        assert_eq!(quantization(&gptq).unwrap(), Quantization::Gptq { group: 128 });
        let awq = json!({"quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 64, "packing_format": "auto_round:auto_awq", "zero_point": true}});
        assert_eq!(quantization(&awq).unwrap(), Quantization::Awq { group: 64 });
        let native = json!({"quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 128, "packing_format": "auto_round:exllamav2"}});
        assert!(quantization(&native).unwrap_err().contains("packing_format"));
        // symmetric AutoAWQ-style export (AutoRound "W4A16-AWQ"): zero_point false, qzeros all 8
        let sym = json!({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm", "zero_point": false}});
        assert_eq!(quantization(&sym).unwrap(), Quantization::Awq { group: 128 });
        let undeclared = json!({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"}});
        assert!(quantization(&undeclared).is_err());
    }

    #[test]
    fn compressed_tensors_schemes() {
        let int4 = ct(json!({"num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 128}), "pack-quantized");
        assert_eq!(compressed_tensors(&int4).unwrap(), Quantization::CtPacked { bits: 4, group: 128 });
        let w8 = ct(json!({"num_bits": 8, "type": "int", "symmetric": true, "strategy": "channel"}), "int-quantized");
        assert_eq!(compressed_tensors(&w8).unwrap(), Quantization::CtInt8 { group: 0 });
        let fp8 = ct(json!({"num_bits": 8, "type": "float", "strategy": "tensor"}), "float-quantized");
        assert_eq!(compressed_tensors(&fp8).unwrap(), Quantization::Fp8);
        let asym = ct(json!({"num_bits": 4, "type": "int", "symmetric": false, "strategy": "group", "group_size": 32}), "pack-quantized");
        assert_eq!(compressed_tensors(&asym).unwrap(), Quantization::CtAffine { bits: 4, group: 32, packed: true, zero_packed: true });
        let order = ct(json!({"num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 32, "actorder": "group"}), "pack-quantized");
        assert_eq!(compressed_tensors(&order).unwrap(), Quantization::CtAffine { bits: 4, group: 32, packed: true, zero_packed: true });
        let asym8 = ct(json!({"num_bits": 8, "type": "int", "symmetric": false, "strategy": "channel"}), "int-quantized");
        assert_eq!(compressed_tensors(&asym8).unwrap(), Quantization::CtAffine { bits: 8, group: 0, packed: false, zero_packed: false });
        let fp4 = ct(json!({"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16}), "nvfp4-pack-quantized");
        assert_eq!(compressed_tensors(&fp4).unwrap(), Quantization::Nvfp4);
        let mx = ct(json!({"num_bits": 4, "type": "float", "strategy": "group", "group_size": 32, "scale_dtype": "torch.uint8"}), "mxfp4-pack-quantized");
        assert_eq!(compressed_tensors(&mx).unwrap(), Quantization::CtMxfp4);
        let odd = ct(json!({"num_bits": 4, "type": "float", "strategy": "group", "group_size": 64}), "pack-quantized");
        assert!(compressed_tensors(&odd).unwrap_err().contains("group_size"));
        let mixed = json!({"quant_method": "compressed-tensors", "config_groups": {
            "a": {"weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 32}},
            "b": {"weights": {"num_bits": 8, "type": "int", "strategy": "channel"}}}});
        assert!(compressed_tensors(&mixed).unwrap_err().contains("mixed-precision"));
        let sparse = json!({"quant_method": "compressed-tensors", "sparsity_config": {"format": "sparse-24-bitmask"}, "config_groups": {}});
        assert!(compressed_tensors(&sparse).unwrap_err().contains("sparse"));
    }

    #[test]
    fn unreadable_methods_are_named_with_the_reason_and_a_way_out() {
        for (method, word) in [
            ("hqq", "qmodel.pt"),
            ("torchao", "tile-packed"),
            ("quark", "pack_method"),
            ("eetq", "when transformers loads it"),
            ("quip#", "Hadamard"),
            ("vptq", "centroid"),
            ("higgs", "Hadamard"),
            ("spqr", "outliers"),
            ("fp_quant", "rotations"),
        ] {
            let err = quantization(&json!({"quantization_config": {"quant_method": method}})).unwrap_err();
            assert!(err.contains(&format!("{method:?}")) && err.contains(word) && err.contains("original"), "{method}: {err}");
        }
    }

    #[test]
    fn mlx_modes_other_than_affine_are_refused_with_the_reason() {
        let affine = json!({"quantization": {"group_size": 64, "bits": 4}});
        assert_eq!(quantization(&affine).unwrap(), Quantization::Mlx);
        assert_eq!(quantization(&json!({"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}})).unwrap(), Quantization::Mlx);
        for mode in ["mxfp4", "nvfp4", "mxfp8"] {
            assert_eq!(quantization(&json!({"quantization": {"group_size": 32, "bits": 4, "mode": mode}})).unwrap(), Quantization::Mlx);
        }
        let err = quantization(&json!({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp6"}})).unwrap_err();
        assert!(err.contains("mxfp6") && err.contains("not supported"), "{err}");
    }

    #[test]
    fn fp8_block_sizes_come_from_either_convention() {
        assert_eq!(fp8_block_size(&json!({"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}})), Some((128, 128)));
        let ctb = json!({"quantization_config": ct(json!({"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [64, 32]}), "float-quantized")});
        assert_eq!(fp8_block_size(&ctb), Some((64, 32)));
        let text = json!({"quantization_config": ct(json!({"num_bits": 8, "type": "float", "strategy": "block", "block_structure": "128x128"}), "float-quantized")});
        assert_eq!(fp8_block_size(&text), Some((128, 128)));
        assert_eq!(fp8_block_size(&json!({"quantization_config": {"quant_method": "fp8"}})), None);
    }

    #[test]
    fn check_config_reports_architecture_quantization_and_unsupported_types() {
        let dir = std::env::temp_dir().join(format!("fllm-check-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |v: serde_json::Value| std::fs::write(dir.join("config.json"), v.to_string()).unwrap();
        write(json!({"model_type": "llama", "hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2,
            "intermediate_size": 128, "vocab_size": 64}));
        let c = check_config(&dir).unwrap();
        assert_eq!((c.architecture.as_str(), c.quantization.as_str()), ("llama", "none"));
        write(json!({"model_type": "llama", "hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2,
            "intermediate_size": 128, "vocab_size": 64, "quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "zero_point": true, "group_size": 128}}));
        assert_eq!(check_config(&dir).unwrap().quantization, "awq");
        write(json!({"model_type": "not_a_model"}));
        assert!(check_config(&dir).unwrap_err().to_string().contains("unsupported model_type"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod chat_template_meta_tests {
    use super::{chat_template_meta, Meta};
    use serde_json::json;
    use std::fs;

    fn text(meta: &[(String, Meta)], key: &str) -> Option<String> {
        meta.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            Meta::Str(s) => Some(s.clone()),
            _ => None,
        })
    }

    #[test]
    fn jinja_file_wins_over_config_and_named_templates_are_kept() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("chat_template.jinja"), "FROM-FILE").unwrap();
        let tc = json!({"chat_template": [
            {"name": "default", "template": "FROM-CONFIG"},
            {"name": "tool_use", "template": "TOOLS"},
            {"name": "bad name", "template": "X"}]});
        let meta = chat_template_meta(dir.path(), &tc).unwrap();
        assert_eq!(text(&meta, "tokenizer.chat_template").as_deref(), Some("FROM-FILE"));
        assert_eq!(text(&meta, "tokenizer.chat_template.tool_use").as_deref(), Some("TOOLS"));
        assert_eq!(meta.len(), 2);
    }

    #[test]
    fn json_file_and_additional_directory() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("chat_template.json"), r#"{"chat_template": "FROM-JSON"}"#).unwrap();
        fs::create_dir(dir.path().join("additional_chat_templates")).unwrap();
        fs::write(dir.path().join("additional_chat_templates").join("rag.jinja"), "RAG").unwrap();
        let meta = chat_template_meta(dir.path(), &json!({"chat_template": "FROM-CONFIG"})).unwrap();
        assert_eq!(text(&meta, "tokenizer.chat_template").as_deref(), Some("FROM-JSON"));
        assert_eq!(text(&meta, "tokenizer.chat_template.rag").as_deref(), Some("RAG"));
    }

    #[test]
    fn config_string_and_empty_templates() {
        let dir = tempfile::tempdir().unwrap();
        let meta = chat_template_meta(dir.path(), &json!({"chat_template": "ONLY"})).unwrap();
        assert_eq!(text(&meta, "tokenizer.chat_template").as_deref(), Some("ONLY"));
        assert!(chat_template_meta(dir.path(), &json!({"chat_template": "  \n"})).unwrap().is_empty());
        assert!(chat_template_meta(dir.path(), &json!({})).unwrap().is_empty());
    }
}

fn is_all_zero_bias(t: &Tensor) -> bool {
    if !t.name.ends_with(".bias") || !matches!(t.dtype.as_str(), "F32" | "F16" | "BF16") {
        return false;
    }
    let w = if t.dtype == "F32" { 4 } else { 2 };
    let data = t.payload.as_slice();
    if data.is_empty() || !data.len().is_multiple_of(w) {
        return false;
    }
    data.chunks_exact(w)
        .all(|c| gguf::to_f32(&t.dtype, c).is_ok_and(|v| v == 0.0))
}

#[cfg(test)]
mod zero_bias_tests {
    use super::{flatten_text_config, is_all_zero_bias, safetensors::Payload, Tensor};
    use serde_json::json;
    use std::sync::Arc;

    fn make_tensor(name: &str, dtype: &str, bytes: Vec<u8>) -> Tensor {
        let len = bytes.len();
        Tensor {
            name: name.into(),
            dtype: dtype.into(),
            shape: vec![(len / if dtype == "F32" { 4 } else { 2 }) as u64],
            payload: Payload::Owned(Arc::new(bytes), 0..len),
        }
    }

    #[test]
    fn a_vl_config_without_text_config_flattens_to_its_text_alias() {
        // Qwen2-VL shape: no text_config, the text fields at the top level
        let cfg = json!({"model_type": "qwen2_vl", "vocab_size": 151936, "hidden_size": 1536, "vision_config": {"depth": 2}});
        let flat = flatten_text_config(cfg);
        assert_eq!(flat["model_type"], "qwen2_vl_text");
        assert_eq!(flat["hidden_size"], 1536);
        // an ordinary config passes through untouched
        let plain = json!({"model_type": "qwen2", "hidden_size": 896});
        assert_eq!(flatten_text_config(plain.clone()), plain);
        // and a nested text_config inheriting the VL type is aliased too
        let nested = json!({"model_type": "qwen2_5_vl", "text_config": {"hidden_size": 2048}});
        let flat = flatten_text_config(nested);
        assert_eq!(flat["model_type"], "qwen2_5_vl_text");
        assert_eq!(flat["hidden_size"], 2048);
    }

    #[test]
    fn skips_all_zero_autogptq_bias_only() {
        let zero_f16 = make_tensor("model.layers.0.mlp.experts.0.gate_proj.bias", "F16", vec![0, 0, 0, 0x80]);
        assert!(is_all_zero_bias(&zero_f16));

        let nonzero_f16 = make_tensor("model.layers.0.mlp.experts.0.gate_proj.bias", "F16", vec![0, 0, 0x00, 0x3c]);
        assert!(!is_all_zero_bias(&nonzero_f16));

        let non_bias = make_tensor("model.layers.0.mlp.experts.0.gate_proj.weight", "F16", vec![0, 0]);
        assert!(!is_all_zero_bias(&non_bias));
    }
}


#[cfg(test)]
mod tokenizer_decoder_tests {
    use super::{tokenizer, Meta};
    use serde_json::{json, Value};

    fn fixture(tokenizer_json: &Value, config: &Value) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let text = serde_json::to_string(tokenizer_json).unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), &text).unwrap();
        std::fs::write(dir.path().join("tokenizer_config.json"), serde_json::to_string(config).unwrap()).unwrap();
        (dir, text)
    }

    fn base() -> Value {
        json!({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "<|endoftext|>": 2}, "merges": []},
            "added_tokens": [{"id": 2, "content": "<|endoftext|>", "special": true}]
        })
    }

    fn meta<'a>(out: &'a [(String, Meta)], key: &str) -> &'a Meta {
        out.iter().find(|(k, _)| k == key).map(|(_, v)| v).unwrap()
    }

    fn hf_json(out: &[(String, Meta)]) -> String {
        match meta(out, "tokenizer.huggingface.json") {
            Meta::Str(s) => s.clone(),
            _ => panic!("stored json"),
        }
    }

    fn tokens(out: &[(String, Meta)]) -> Vec<String> {
        match meta(out, "tokenizer.ggml.tokens") {
            Meta::Strs(v) => v.clone(),
            _ => panic!("tokens"),
        }
    }

    #[test]
    fn without_missing_decoder_tokens_the_stored_json_is_the_input_bytes() {
        // same content in both files (the common case): the stored text is untouched
        let cfg = json!({"added_tokens_decoder": {"2": {"content": "<|endoftext|>", "special": true}}});
        let (dir, text) = fixture(&base(), &cfg);
        let (_, out) = tokenizer(dir.path(), 3, &json!({})).unwrap();
        assert_eq!(hf_json(&out), text, "no token was added, the stored text must not change");
        assert_eq!(tokens(&out), ["a", "b", "<|endoftext|>"]);
    }

    #[test]
    fn a_conflicting_decoder_entry_keeps_the_tokenizer_json_token() {
        // tokenizer.json wins: the decoder names a different text for an occupied id
        let cfg = json!({"added_tokens_decoder": {"1": {"content": "ZZZ", "special": false}}});
        let (dir, text) = fixture(&base(), &cfg);
        let r = tokenizer(dir.path(), 3, &json!({}));
        let (_, out) = r.expect("a differing entry is a warning, not an error");
        assert_eq!(tokens(&out)[1], "b", "the tokenizer.json token stays");
        assert_eq!(hf_json(&out), text, "nothing was added, so the stored text is untouched");
    }

    #[test]
    fn a_decoder_id_beyond_the_vocabulary_adds_only_that_token() {
        // the Qwen2-VL case: ids the fast tokenizer lacks are added, with their flags
        let mut tj = base();
        tj["model"]["vocab"] = json!({"a": 0, "b": 1});
        tj["added_tokens"] = json!([]);
        let cfg = json!({"added_tokens_decoder": {
            "2": {"content": "<|image_pad|>", "special": true, "lstrip": true, "rstrip": false, "single_word": true, "normalized": true},
            "3": {"content": "<|video_pad|>", "special": false}
        }});
        let (dir, _text) = fixture(&tj, &cfg);
        let (_, out) = tokenizer(dir.path(), 4, &json!({})).unwrap();
        assert_eq!(tokens(&out), ["a", "b", "<|image_pad|>", "<|video_pad|>"]);
        let stored: Value = serde_json::from_str(&hf_json(&out)).unwrap();
        let added = stored["added_tokens"].as_array().unwrap();
        let img = added.iter().find(|a| a["id"] == 2).expect("image_pad stored");
        assert_eq!(img["lstrip"], true, "lstrip is taken from the entry");
        assert_eq!(img["rstrip"], false);
        assert_eq!(img["single_word"], true);
        assert_eq!(img["normalized"], true);
        assert_eq!(img["special"], true);
        let vid = added.iter().find(|a| a["id"] == 3).expect("video_pad stored");
        assert_eq!(vid["special"], false);
        assert_eq!(vid["lstrip"], false, "a flag the entry does not name stays false");
    }

    #[test]
    fn an_entry_for_an_occupied_id_that_agrees_adds_nothing() {
        let cfg = json!({"added_tokens_decoder": {"2": {"content": "<|endoftext|>", "special": true, "lstrip": true}}});
        let (dir, text) = fixture(&base(), &cfg);
        let (_, out) = tokenizer(dir.path(), 3, &json!({})).unwrap();
        assert_eq!(hf_json(&out), text, "the token is already there: nothing is added or rewritten");
        assert_eq!(tokens(&out), ["a", "b", "<|endoftext|>"]);
    }
}

