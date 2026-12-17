//! Tiny random models for whole-model tests of the device backends, CPU only to build.
//!
//! A model is written as an F32 safetensors checkpoint in the layout of the Hugging Face architecture (Llama, Qwen3, Mixtral,
//! Qwen3-MoE, Qwen3.5), converted to GGUF with `fllm_checkpoint` (optionally re-encoded with a quantization preset) and loaded by
//! the engine. [`compare_with_host`] then runs the same prompt and the same greedy continuation on the host path of the decoder and
//! on a device backend and compares the logits of every step.
//!
//! The host path (`RustDecoder` without a backend) is the reference; nothing in this file depends on a GPU, so the fixtures and the
//! comparison itself are exercised on every platform with the CPU backend standing in for the device
//! (`cpu_backend_matches_host_path`). The Metal tests (`backend/metal/whole_model_tests.rs`) call the same functions with the Metal
//! backend.

use crate::{backend::Backend, rust_decoder::RustDecoder, GgufModel};
use fllm_checkpoint::{convert_checkpoint, quantize_gguf, ConvertOptions, OutputDType, Preset};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) const HIDDEN: usize = 256;
pub(crate) const HEADS: usize = 4;
pub(crate) const KV_HEADS: usize = 2;
pub(crate) const HEAD_DIM: usize = 64;
pub(crate) const INTER: usize = 512;
pub(crate) const LAYERS: usize = 2;
pub(crate) const VOCAB: usize = 128;
pub(crate) const EXPERTS: usize = 4;
pub(crate) const TOP_K: usize = 2;
pub(crate) const MOE_INTER: usize = 256;

/// Architecture of a tiny model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arch {
    Llama,
    Qwen3,
    Mixtral,
    Qwen3Moe,
    /// Qwen3.5 style hybrid: layer 0 gated DeltaNet, layer 1 full attention with an output gate, dense feed-forward
    Qwen35,
    K2Horizon,
    Deepseek,
    Exaone,
    ChatGLM,
    Cohere2Moe,
    Laguna,
    Mellum,
    VaultGemma,
    XverseMoe,
    MiniCPM,
    Qwen,
    Baichuan,
    /// RWKV-7: 4 heads of 64 channels, adapters of rank 16 (32 for the gate), no attention and no KV cache
    Rwkv7,
    /// RWKV-6: 4 heads of 64 channels, mixing adapters of rank 16
    Rwkv6,
    /// Qwen3.8-Flash-Next: three gated DeltaNet layers (the third with the hashed n-gram embedding) and one attention layer with the token
    /// indexer, two residual streams, a gated MoE in every layer
    Qwen4,
}

// RWKV fixtures: head size and the rank of the low-rank adapters
const RWKV_HEAD: usize = 64;
const RWKV_RANK: usize = 16;

// Qwen3.8-Flash-Next fixture
const Q4_LAYERS: usize = 4;
const Q4_HC: usize = 2;
const Q4_PLE_EMBED: usize = 64;
const Q4_IX_HEADS: usize = 2;
const Q4_IX_DIM: usize = 32;

// Gated DeltaNet geometry of the Qwen35 fixture
const LIN_K_HEADS: usize = 2;
const LIN_V_HEADS: usize = 4;
const LIN_K_DIM: usize = 32;
const LIN_V_DIM: usize = 32;
const LIN_CONV: usize = 4;

pub(crate) fn scratch(label: &str) -> PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = scratch_path(label, n);
    fs::create_dir_all(&p).unwrap();
    p
}

/// The directory name for `label` at clock reading `nanos`. The clock alone is not unique: macOS reads it in microseconds, so two tests
/// of one binary that ask for the same label in the same microsecond (the Gemma tests share their fixture names) got the same directory,
/// and the `Drop` of one deleted the files of the other. The counter makes every call distinct within the process.
fn scratch_path(label: &str, nanos: u128) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("fllm-tiny-{label}-{}-{nanos}-{count}", std::process::id()))
}

#[cfg(test)]
mod scratch_tests {
    /// Two requests for one label at one and the same clock reading get two directories.
    #[test]
    fn the_same_label_at_the_same_instant_gets_two_directories() {
        let a = super::scratch_path("same", 1_000);
        let b = super::scratch_path("same", 1_000);
        assert_ne!(a, b);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

struct Entry {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// A linear layer `out x inp` with weights of standard deviation about `gain / sqrt(inp)`.
fn linear(rng: &mut Rng, name: &str, out: usize, inp: usize, gain: f32) -> Entry {
    let amp = gain * 3f32.sqrt() / (inp as f32).sqrt();
    Entry { name: name.into(), shape: vec![out, inp], values: (0..out * inp).map(|_| amp * rng.unit()).collect() }
}

/// A norm weight around 1.
fn norm(rng: &mut Rng, name: &str, n: usize) -> Entry {
    Entry { name: name.into(), shape: vec![n], values: (0..n).map(|_| 1.0 + 0.1 * rng.unit()).collect() }
}

/// A norm weight around 0 (Qwen3.5 stores `w` for `x * (1 + w)`).
fn zero_norm(rng: &mut Rng, name: &str, n: usize) -> Entry {
    Entry { name: name.into(), shape: vec![n], values: (0..n).map(|_| 0.1 * rng.unit()).collect() }
}

/// The tensors of one gated DeltaNet mixer (`linear_attn.*`) of the layer with prefix `p`.
fn delta_entries(rng: &mut Rng, entries: &mut Vec<Entry>, p: &str) {
    let key_total = LIN_K_HEADS * LIN_K_DIM;
    let value_total = LIN_V_HEADS * LIN_V_DIM;
    let conv_dim = 2 * key_total + value_total;
    let a = format!("{p}.linear_attn");
    entries.push(linear(rng, &format!("{a}.in_proj_qkv.weight"), conv_dim, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{a}.in_proj_z.weight"), value_total, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{a}.in_proj_b.weight"), LIN_V_HEADS, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{a}.in_proj_a.weight"), LIN_V_HEADS, HIDDEN, 1.0));
    let conv_amp = 1.0 / (LIN_CONV as f32).sqrt();
    entries.push(Entry {
        name: format!("{a}.conv1d.weight"),
        shape: vec![conv_dim, 1, LIN_CONV],
        values: (0..conv_dim * LIN_CONV).map(|_| conv_amp * rng.unit()).collect(),
    });
    entries.push(Entry { name: format!("{a}.dt_bias"), shape: vec![LIN_V_HEADS], values: (0..LIN_V_HEADS).map(|_| 0.5 * rng.unit()).collect() });
    entries.push(Entry {
        name: format!("{a}.A_log"),
        shape: vec![LIN_V_HEADS],
        values: (0..LIN_V_HEADS).map(|_| 0.5 * (rng.unit() + 1.0) - 1.0).collect(),
    });
    entries.push(norm(rng, &format!("{a}.norm.weight"), LIN_V_DIM));
    entries.push(linear(rng, &format!("{a}.out_proj.weight"), HIDDEN, value_total, 1.0));
}

/// One layer of the Qwen3.5 fixture: a gated DeltaNet mixer (`linear`) or full attention with a query gate, and a dense MLP.
fn qwen35_layer(rng: &mut Rng, entries: &mut Vec<Entry>, p: &str, linear_layer: bool) {
    entries.push(zero_norm(rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
    entries.push(zero_norm(rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
    if linear_layer {
        delta_entries(rng, entries, p);
    } else {
        entries.push(linear(rng, &format!("{p}.self_attn.q_proj.weight"), 2 * HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
        entries.push(zero_norm(rng, &format!("{p}.self_attn.q_norm.weight"), HEAD_DIM));
        entries.push(zero_norm(rng, &format!("{p}.self_attn.k_norm.weight"), HEAD_DIM));
    }
    entries.push(linear(rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
}

/// The tensors of the Qwen3.8-Flash-Next fixture (Hugging Face layout of the text model).
fn qwen4_entries(rng: &mut Rng) -> Vec<Entry> {
    let width = Q4_HC * HIDDEN;
    let mut entries = vec![Entry { name: "model.embed_tokens.weight".into(), shape: vec![VOCAB, HIDDEN], values: (0..VOCAB * HIDDEN).map(|_| rng.unit()).collect() }];
    entries.push(linear(rng, "lm_head.weight", VOCAB, HIDDEN, 1.5));
    let gate = |rng: &mut Rng, entries: &mut Vec<Entry>, p: &str, inject: bool| {
        entries.push(zero_norm(rng, &format!("{p}.hc_norm.weight"), width));
        entries.push(linear(rng, &format!("{p}.input_mix_weight_down.weight"), 16, width, 1.0));
        entries.push(linear(rng, &format!("{p}.input_mix_weight_up.weight"), width, 16, 1.0));
        if inject {
            entries.push(linear(rng, &format!("{p}.block_inject_weight.weight"), Q4_HC, width, 1.0));
        }
    };
    gate(rng, &mut entries, "model.hyper_connection_mixer", false);
    for layer in 0..Q4_LAYERS {
        let p = format!("model.layers.{layer}");
        gate(rng, &mut entries, &format!("{p}.attn_hyper_connection"), true);
        gate(rng, &mut entries, &format!("{p}.mlp_hyper_connection"), true);
        if layer + 1 < Q4_LAYERS {
            delta_entries(rng, &mut entries, &p);
        } else {
            let a = format!("{p}.self_attn");
            entries.push(linear(rng, &format!("{a}.q_proj.weight"), 2 * HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(rng, &format!("{a}.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(rng, &format!("{a}.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(rng, &format!("{a}.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(zero_norm(rng, &format!("{a}.q_norm.weight"), HEAD_DIM));
            entries.push(zero_norm(rng, &format!("{a}.k_norm.weight"), HEAD_DIM));
            entries.push(linear(rng, &format!("{a}.indexer.index_qk_proj.weight"), (Q4_IX_HEADS + 1) * Q4_IX_DIM, HIDDEN, 1.0));
            entries.push(zero_norm(rng, &format!("{a}.indexer.q_layernorm.weight"), Q4_IX_DIM));
            entries.push(zero_norm(rng, &format!("{a}.indexer.k_layernorm.weight"), Q4_IX_DIM));
        }
        if layer == 2 {
            let q = format!("{p}.ple");
            entries.push(linear(rng, &format!("{q}.key_proj.weight"), width, Q4_PLE_EMBED, 1.0));
            entries.push(linear(rng, &format!("{q}.value_proj.weight"), HIDDEN, Q4_PLE_EMBED, 1.0));
            for n in ["key", "query", "conv"] {
                entries.push(zero_norm(rng, &format!("{q}.norm_{n}.weight"), width));
            }
            let kernel = 4;
            let amp = 1.0 / (kernel as f32).sqrt();
            entries.push(Entry { name: format!("{q}.conv1d.weight"), shape: vec![width, 1, kernel], values: (0..width * kernel).map(|_| amp * rng.unit()).collect() });
            let rows = 1200;
            let head_dim = Q4_PLE_EMBED / 4;
            entries.push(Entry {
                name: format!("{q}.ple_embedding.ngram_embedding.shard_0.weight"),
                shape: vec![rows, head_dim],
                values: (0..rows * head_dim).map(|_| rng.unit()).collect(),
            });
        }
        entries.push(linear(rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
        entries.push(linear(rng, &format!("{p}.mlp.shared_expert_gate.weight"), 1, HIDDEN, 1.0));
        for (name, out, inp) in [("gate_proj", MOE_INTER, HIDDEN), ("up_proj", MOE_INTER, HIDDEN), ("down_proj", HIDDEN, MOE_INTER)] {
            entries.push(linear(rng, &format!("{p}.mlp.shared_expert.{name}.weight"), out, inp, 1.0));
            for e in 0..EXPERTS {
                entries.push(linear(rng, &format!("{p}.mlp.experts.{e}.{name}.weight"), out, inp, 1.0));
            }
        }
    }
    entries
}

/// The tensors of the RWKV-7 (flash-linear-attention layout) or RWKV-6 (Hugging Face layout) fixture, after `scripts/rwkv_reference.py`.
fn rwkv_entries(rng: &mut Rng, v7: bool) -> Vec<Entry> {
    type Spec = (String, Vec<usize>, f32, f32);
    let c = HIDDEN;
    let heads = c / RWKV_HEAD;
    let mut all: Vec<Spec> = Vec::new();
    let ln = |all: &mut Vec<Spec>, name: &str| {
        all.push((format!("{name}.weight"), vec![c], 0.8, 1.2));
        all.push((format!("{name}.bias"), vec![c], -0.1, 0.1));
    };
    // (name, rows, columns, gain)
    let mut proj: Vec<(String, usize, usize, f32)> = Vec::new();
    if v7 {
        ln(&mut all, "model.layers.0.pre_norm");
        ln(&mut all, "model.norm");
        for i in 0..LAYERS {
            let p = format!("model.layers.{i}.");
            ln(&mut all, &format!("{p}attn_norm"));
            ln(&mut all, &format!("{p}ffn_norm"));
            for t in ["r", "w", "k", "v", "a", "g"] {
                all.push((format!("{p}attn.x_{t}"), vec![1, 1, c], 0.0, 1.0));
            }
            for (n, rank, bias, has) in [("w", RWKV_RANK, true, true), ("a", RWKV_RANK, true, true), ("v", RWKV_RANK, true, i > 0), ("g", 2 * RWKV_RANK, false, true)] {
                if !has {
                    continue;
                }
                proj.push((format!("{p}attn.{n}_lora.lora.0.weight"), rank, c, 0.3));
                proj.push((format!("{p}attn.{n}_lora.lora.2.weight"), c, rank, 0.3));
                if bias {
                    all.push((format!("{p}attn.{n}_lora.lora.2.bias"), vec![c], -0.5, 0.5));
                }
            }
            all.push((format!("{p}attn.k_k"), vec![c], 0.5, 1.5));
            all.push((format!("{p}attn.k_a"), vec![c], 0.0, 1.0));
            all.push((format!("{p}attn.r_k"), vec![heads, RWKV_HEAD], -0.3, 0.3));
            for n in ["r", "k", "v", "o"] {
                proj.push((format!("{p}attn.{n}_proj.weight"), c, c, 1.0));
            }
            ln(&mut all, &format!("{p}attn.g_norm"));
            all.push((format!("{p}ffn.x_k"), vec![1, 1, c], 0.0, 1.0));
            proj.push((format!("{p}ffn.key.weight"), INTER, c, 1.0));
            proj.push((format!("{p}ffn.value.weight"), c, INTER, 1.0));
        }
    } else {
        let (d, dd) = (RWKV_RANK, RWKV_RANK);
        ln(&mut all, "rwkv.blocks.0.pre_ln");
        ln(&mut all, "rwkv.ln_out");
        for i in 0..LAYERS {
            let p = format!("rwkv.blocks.{i}.");
            ln(&mut all, &format!("{p}ln1"));
            ln(&mut all, &format!("{p}ln2"));
            let a = format!("{p}attention.");
            for t in ["x", "w", "k", "v", "r", "g"] {
                all.push((format!("{a}time_maa_{t}"), vec![1, 1, c], 0.0, 1.0));
            }
            all.push((format!("{a}time_maa_w1"), vec![c, 5 * d], -0.3, 0.3));
            all.push((format!("{a}time_maa_w2"), vec![5, d, c], -0.3, 0.3));
            all.push((format!("{a}time_decay"), vec![1, 1, c], -1.0, 0.2));
            all.push((format!("{a}time_decay_w1"), vec![c, dd], -0.3, 0.3));
            all.push((format!("{a}time_decay_w2"), vec![dd, c], -0.3, 0.3));
            all.push((format!("{a}time_faaaa"), vec![heads, RWKV_HEAD], -0.3, 0.3));
            for n in ["receptance", "key", "value", "gate", "output"] {
                proj.push((format!("{a}{n}.weight"), c, c, 1.0));
            }
            ln(&mut all, &format!("{a}ln_x"));
            let f = format!("{p}feed_forward.");
            all.push((format!("{f}time_maa_k"), vec![1, 1, c], 0.0, 1.0));
            all.push((format!("{f}time_maa_r"), vec![1, 1, c], 0.0, 1.0));
            proj.push((format!("{f}key.weight"), INTER, c, 1.0));
            proj.push((format!("{f}receptance.weight"), c, c, 1.0));
            proj.push((format!("{f}value.weight"), c, INTER, 1.0));
        }
    }
    let (emb, head) = if v7 { ("model.embeddings.weight", "lm_head.weight") } else { ("rwkv.embeddings.weight", "head.weight") };
    let mut entries = vec![Entry { name: emb.into(), shape: vec![VOCAB, c], values: (0..VOCAB * c).map(|_| rng.unit()).collect() }, linear(rng, head, VOCAB, c, 1.5)];
    for (name, shape, lo, hi) in all {
        let n: usize = shape.iter().product();
        entries.push(Entry { name, shape, values: (0..n).map(|_| lo + (hi - lo) * (rng.unit() * 0.5 + 0.5)).collect() });
    }
    for (name, out, inp, gain) in proj {
        entries.push(linear(rng, &name, out, inp, gain));
    }
    entries
}

fn write_safetensors(path: &Path, entries: &[Entry]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for e in entries {
        let bytes = e.values.len() * 4;
        header.insert(e.name.clone(), json!({"dtype": "F32", "shape": e.shape, "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    }
    let header = Value::Object(header).to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for e in entries {
        out.extend(e.values.iter().flat_map(|v| v.to_le_bytes()));
    }
    fs::write(path, out).unwrap();
}

fn config_json(arch: Arch) -> Value {
    let mut cfg = json!({
        "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "num_hidden_layers": LAYERS,
        "intermediate_size": INTER, "vocab_size": VOCAB, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 128, "hidden_act": "silu", "tie_word_embeddings": false,
        "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "float32"
    });
    match arch {
        Arch::Llama => {
            cfg["model_type"] = "llama".into();
            cfg["architectures"] = json!(["LlamaForCausalLM"]);
        }
        Arch::Qwen3 => {
            cfg["model_type"] = "qwen3".into();
            cfg["architectures"] = json!(["Qwen3ForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
        }
        Arch::Mixtral => {
            cfg["model_type"] = "mixtral".into();
            cfg["architectures"] = json!(["MixtralForCausalLM"]);
            cfg["num_local_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
        }
        Arch::Qwen35 => {
            cfg["model_type"] = "qwen3_5".into();
            cfg["architectures"] = json!(["Qwen3_5ForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["layer_types"] = json!(["linear_attention", "full_attention"]);
            cfg["full_attention_interval"] = 2.into();
            cfg["attn_output_gate"] = true.into();
            cfg["partial_rotary_factor"] = 0.25.into();
            cfg["linear_num_key_heads"] = LIN_K_HEADS.into();
            cfg["linear_num_value_heads"] = LIN_V_HEADS.into();
            cfg["linear_key_head_dim"] = LIN_K_DIM.into();
            cfg["linear_value_head_dim"] = LIN_V_DIM.into();
            cfg["linear_conv_kernel_dim"] = LIN_CONV.into();
        }
        Arch::Qwen3Moe => {
            cfg["model_type"] = "qwen3_moe".into();
            cfg["architectures"] = json!(["Qwen3MoeForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["decoder_sparse_step"] = 1.into();
            cfg["mlp_only_layers"] = json!([]);
        }
        Arch::Qwen4 => {
            cfg["model_type"] = "qwen4_exp_text".into();
            cfg["architectures"] = json!(["Qwen4ExpForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["num_hidden_layers"] = Q4_LAYERS.into();
            cfg["layer_types"] = json!(["linear_attention", "linear_attention", "linear_attention", "full_attention"]);
            cfg["attn_output_gate"] = true.into();
            cfg["output_gate_type"] = "sigmoid".into();
            cfg["linear_num_key_heads"] = LIN_K_HEADS.into();
            cfg["linear_num_value_heads"] = LIN_V_HEADS.into();
            cfg["linear_key_head_dim"] = LIN_K_DIM.into();
            cfg["linear_value_head_dim"] = LIN_V_DIM.into();
            cfg["linear_conv_kernel_dim"] = LIN_CONV.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["shared_expert_intermediate_size"] = MOE_INTER.into();
            cfg["hc_count"] = Q4_HC.into();
            cfg["hc_lowrank"] = 16.into();
            cfg["ple_layer_ids"] = json!([3]);
            cfg["ple_embed_dim"] = Q4_PLE_EMBED.into();
            cfg["ple_conv_kernel_size"] = 4.into();
            cfg["ngram_size"] = 3.into();
            cfg["heads_per_ngram"] = 2.into();
            cfg["ngram_vocab_size_base"] = 200.into();
            cfg["make_ngram_vocab_size_divisible_by"] = 16.into();
            cfg["seed"] = 1234.into();
            cfg["indexer_n_heads"] = Q4_IX_HEADS.into();
            cfg["indexer_kv_heads"] = 1.into();
            cfg["indexer_head_dim"] = Q4_IX_DIM.into();
            cfg["indexer_budget"] = 8.into();
            cfg["indexer_compress_ratio"] = 4.into();
            cfg["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [8, 4, 4]});
        }
        Arch::K2Horizon => {
            cfg["model_type"] = "k2_horizon".into();
            cfg["architectures"] = json!(["K2HorizonForCausalLM"]);
            cfg["layernorm_num_groups"] = 2.into();
            cfg["query_key_norm"] = false.into();
        }
        Arch::Deepseek => {
            cfg["model_type"] = "deepseek".into();
            cfg["architectures"] = json!(["DeepseekForCausalLM"]);
            cfg["n_routed_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["n_shared_experts"] = 1.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["first_k_dense_replace"] = 1.into();
            cfg["scoring_func"] = "softmax".into();
            cfg["norm_topk_prob"] = false.into();
        }
        Arch::Exaone => {
            cfg["model_type"] = "exaone".into();
            cfg["architectures"] = json!(["ExaoneForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
        }
        Arch::Qwen => {
            cfg["model_type"] = "qwen".into();
            cfg["architectures"] = json!(["QWenLMHeadModel"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["kv_channels"] = HEAD_DIM.into();
            cfg["intermediate_size"] = (2 * INTER).into();
            cfg["no_bias"] = true.into();
        }
        Arch::Rwkv7 => {
            cfg = json!({
                "architectures": ["RWKV7ForCausalLM"], "model_type": "rwkv7", "hidden_size": HIDDEN, "num_hidden_layers": LAYERS, "head_dim": RWKV_HEAD,
                "num_heads": null, "decay_low_rank_dim": RWKV_RANK, "a_low_rank_dim": RWKV_RANK, "v_low_rank_dim": RWKV_RANK, "gate_low_rank_dim": 2 * RWKV_RANK,
                "hidden_ratio": 2.0, "intermediate_size": INTER, "norm_eps": 1e-5, "norm_bias": true, "norm_first": true, "hidden_act": "sqrelu",
                "vocab_size": VOCAB, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": false, "max_position_embeddings": 2048, "torch_dtype": "float32"
            });
        }
        Arch::Rwkv6 => {
            cfg = json!({
                "architectures": ["Rwkv6ForCausalLM"], "model_type": "rwkv6", "hidden_size": HIDDEN, "attention_hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
                "head_size": RWKV_HEAD, "head_size_divisor": 8, "num_attention_heads": HIDDEN / RWKV_HEAD, "intermediate_size": INTER, "layer_norm_epsilon": 1e-5,
                "rescale_every": 0, "vocab_size": VOCAB, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": false, "torch_dtype": "float32"
            });
        }
        Arch::Baichuan => {
            cfg["model_type"] = "baichuan".into();
            cfg["architectures"] = json!(["BaiChuanForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
        }
        Arch::VaultGemma => {
            cfg["model_type"] = "vaultgemma".into();
            cfg["architectures"] = json!(["VaultGemmaForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["sliding_window"] = 5.into();
            cfg["query_pre_attn_scalar"] = HEAD_DIM.into();
            cfg["attn_logit_softcapping"] = 50.0.into();
            cfg["final_logit_softcapping"] = 30.0.into();
            cfg["hidden_activation"] = "gelu_pytorch_tanh".into();
        }
        Arch::Mellum => {
            cfg["model_type"] = "mellum".into();
            cfg["architectures"] = json!(["MellumForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["mlp_layer_types"] = json!(["dense", "sparse"]);
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["sliding_window"] = 5.into();
            cfg["rope_parameters"] = json!({
                "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            });
        }
        Arch::Laguna => {
            cfg["model_type"] = "laguna".into();
            cfg["architectures"] = json!(["LagunaForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["num_attention_heads_per_layer"] = json!([HEADS, HEADS]);
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["mlp_layer_types"] = json!(["dense", "sparse"]);
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["shared_expert_intermediate_size"] = INTER.into();
            cfg["gating"] = true.into();
            cfg["sliding_window"] = 5.into();
            cfg["rope_parameters"] = json!({
                "full_attention": {"rope_type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
            });
        }
        Arch::Cohere2Moe => {
            cfg["model_type"] = "cohere2_moe".into();
            cfg["architectures"] = json!(["Cohere2MoeForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["sliding_window"] = 5.into();
            cfg["sliding_window_pattern"] = 2.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["logit_scale"] = 0.0625.into();
            cfg["layer_norm_eps"] = 1e-5.into();
        }
        Arch::XverseMoe => {
            cfg["model_type"] = "xverse_moe".into();
            cfg["architectures"] = json!(["XverseForCausalLM"]);
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["moe_top_k"] = TOP_K.into();
            cfg["num_shared_experts"] = 1.into();
            cfg["intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["rms_norm_eps"] = 1e-6.into();
            cfg["rope_theta"] = 10000.0.into();
        }
        Arch::MiniCPM => {
            cfg["model_type"] = "minicpm".into();
            cfg["architectures"] = json!(["MiniCPMForCausalLM"]);
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["intermediate_size"] = INTER.into();
            cfg["rms_norm_eps"] = 1e-5.into();
            cfg["scale_emb"] = 12.0.into();
            cfg["scale_depth"] = 1.4.into();
            cfg["dim_model_base"] = 256.0.into();
        }
        Arch::ChatGLM => {
            cfg["model_type"] = "chatglm".into();
            cfg["architectures"] = json!(["ChatGLMForConditionalGeneration"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["ffn_hidden_size"] = INTER.into();
            cfg["multi_query_attention"] = true.into();
            cfg["multi_query_group_num"] = KV_HEADS.into();
            cfg["kv_channels"] = HEAD_DIM.into();
            cfg["layernorm_epsilon"] = 1e-5.into();
            cfg["rmsnorm"] = true.into();
            cfg["add_qkv_bias"] = true.into();
            cfg["seq_length"] = 2048.into();
            cfg["original_rope"] = true.into();
        }
    }
    cfg
}

fn write_support_files(dir: &Path, cfg: &Value) {
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let vocab: serde_json::Map<String, Value> = (0..VOCAB)
        .map(|i| {
            let piece = match i {
                0 => "<unk>".to_owned(),
                1 => "<s>".to_owned(),
                2 => "</s>".to_owned(),
                n => format!("t{n}"),
            };
            (piece, json!(i))
        })
        .collect();
    let tok = json!({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}});
    fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    fs::write(dir.join("tokenizer_config.json"), json!({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}).to_string()).unwrap();
}

/// Write the checkpoint of a tiny random model of `arch` into `dir`.
pub(crate) fn write_checkpoint(dir: &Path, arch: Arch, seed: u64) {
    let mut rng = Rng(seed | 1);
    if matches!(arch, Arch::Rwkv7 | Arch::Rwkv6) {
        write_support_files(dir, &config_json(arch));
        write_safetensors(&dir.join("model.safetensors"), &rwkv_entries(&mut rng, arch == Arch::Rwkv7));
        return;
    }
    if arch == Arch::Qwen4 {
        write_support_files(dir, &config_json(arch));
        write_safetensors(&dir.join("model.safetensors"), &qwen4_entries(&mut rng));
        return;
    }
    let mut entries = Vec::new();
    let embed: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.unit()).collect();
    let emb_name = match arch { Arch::Exaone | Arch::Qwen => "transformer.wte.weight", Arch::ChatGLM => "transformer.embedding.word_embeddings.weight", _ => "model.embed_tokens.weight" };
    entries.push(Entry { name: emb_name.into(), shape: vec![VOCAB, HIDDEN], values: embed });
    let head_name = if arch == Arch::ChatGLM { "transformer.output_layer.weight" } else { "lm_head.weight" };
    entries.push(linear(&mut rng, head_name, VOCAB, HIDDEN, 1.5));
    let norm_name = match arch { Arch::Exaone | Arch::Qwen => "transformer.ln_f.weight", Arch::ChatGLM => "transformer.encoder.final_layernorm.weight", _ => "model.norm.weight" };
    entries.push(norm(&mut rng, norm_name, HIDDEN));
    let qwen_style = matches!(arch, Arch::Qwen3 | Arch::Qwen3Moe | Arch::Qwen35);
    if arch == Arch::Qwen35 || arch == Arch::VaultGemma {
        // zero-centred norm weights (the model computes x * (1 + w))
        entries.pop();
        entries.push(zero_norm(&mut rng, "model.norm.weight", HIDDEN));
    }
    for layer in 0..LAYERS {
        if arch == Arch::VaultGemma {
            let p = format!("model.layers.{layer}");
            entries.push(zero_norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(zero_norm(&mut rng, &format!("{p}.pre_feedforward_layernorm.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::ChatGLM {
            let p = format!("transformer.encoder.layers.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
            let qkv_rows = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
            entries.push(linear(&mut rng, &format!("{p}.self_attention.query_key_value.weight"), qkv_rows, HIDDEN, 1.0));
            entries.push(Entry {
                name: format!("{p}.self_attention.query_key_value.bias"),
                shape: vec![qkv_rows],
                values: (0..qkv_rows).map(|_| rng.unit() * 0.01).collect(),
            });
            entries.push(linear(&mut rng, &format!("{p}.self_attention.dense.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.dense_h_to_4h.weight"), 2 * INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.dense_4h_to_h.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::Exaone {
            let p = format!("transformer.h.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.ln_1.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.ln_2.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.out_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_fc_0.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_fc_1.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::Qwen {
            let p = format!("transformer.h.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.ln_1.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.ln_2.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.attn.c_attn.weight"), 3 * HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(Entry {
                name: format!("{p}.attn.c_attn.bias"),
                shape: vec![3 * HEADS * HEAD_DIM],
                values: (0..3 * HEADS * HEAD_DIM).map(|_| 0.01 * rng.unit()).collect(),
            });
            entries.push(linear(&mut rng, &format!("{p}.attn.c_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.w1.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.w2.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::Baichuan {
            let p = format!("model.layers.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.W_pack.weight"), 3 * HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        let p = format!("model.layers.{layer}");
        if arch == Arch::Qwen35 {
            qwen35_layer(&mut rng, &mut entries, &p, layer == 0);
            continue;
        }
        entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
        if arch != Arch::Cohere2Moe {
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
        }
        entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
        if qwen_style || arch == Arch::Laguna || arch == Arch::Mellum {
            entries.push(norm(&mut rng, &format!("{p}.self_attn.q_norm.weight"), HEAD_DIM));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.k_norm.weight"), HEAD_DIM));
        }
        if arch == Arch::Laguna {
            entries.push(linear(&mut rng, &format!("{p}.self_attn.g_proj.weight"), HEADS, HIDDEN, 1.0));
        }
        match arch {
            Arch::Qwen35 => unreachable!("handled by qwen35_layer"),
            Arch::Exaone | Arch::ChatGLM | Arch::VaultGemma | Arch::Qwen | Arch::Baichuan | Arch::Rwkv7 | Arch::Rwkv6 | Arch::Qwen4 => unreachable!("handled above"),
            Arch::Mellum => {
                if layer < 1 {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
                } else {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                    for e in 0..EXPERTS {
                        let q = format!("{p}.mlp.experts.{e}");
                        entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                    }
                }
            }
            Arch::Laguna => {
                if layer < 1 {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
                } else {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.down_proj.weight"), HIDDEN, INTER, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                    for e in 0..EXPERTS {
                        let q = format!("{p}.mlp.experts.{e}");
                        entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                    }
                }
            }
            Arch::Cohere2Moe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
            }
            Arch::XverseMoe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.router.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
                let q = format!("{p}.mlp.shared_experts");
                entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
            }
            Arch::Llama | Arch::Qwen3 | Arch::K2Horizon | Arch::MiniCPM => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            }
            Arch::Mixtral => {
                entries.push(linear(&mut rng, &format!("{p}.block_sparse_moe.gate.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.block_sparse_moe.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.w1.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.w3.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.w2.weight"), HIDDEN, INTER, 1.0));
                }
            }
            Arch::Qwen3Moe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
            }
            Arch::Deepseek => {
                if layer < 1 {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
                } else {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                    for e in 0..EXPERTS {
                        let q = format!("{p}.mlp.experts.{e}");
                        entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                    }
                    let s = format!("{p}.mlp.shared_experts");
                    entries.push(linear(&mut rng, &format!("{s}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{s}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{s}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
            }
        }
    }
    write_support_files(dir, &config_json(arch));
    write_safetensors(&dir.join("model.safetensors"), &entries);
}

/// How the GGUF of a tiny model is encoded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Encoding {
    F32,
    F16,
    /// `fllm-rs convert --outtype <preset>`: the F16 file re-encoded with the quantization preset
    Quant(&'static str),
}

/// Build a tiny model and return the path of its GGUF file (the directory is `dir`).
pub(crate) fn build_gguf(dir: &Path, arch: Arch, encoding: Encoding, seed: u64) -> PathBuf {
    let ckpt = dir.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    write_checkpoint(&ckpt, arch, seed);
    let dtype = match encoding {
        Encoding::F32 => OutputDType::F32,
        Encoding::F16 | Encoding::Quant(_) => OutputDType::F16,
    };
    let base = dir.join("model-base.gguf");
    convert_checkpoint(&ckpt, &base, ConvertOptions { output_dtype: dtype, overwrite: false, spec_head: None })
        .unwrap_or_else(|e| panic!("conversion of the tiny {arch:?} checkpoint failed: {e}"));
    match encoding {
        Encoding::Quant(name) => {
            let out = dir.join(format!("model-{name}.gguf"));
            let preset = Preset::parse(name).unwrap_or_else(|| panic!("unknown preset {name}"));
            quantize_gguf(&base, &out, preset).unwrap_or_else(|e| panic!("quantizing to {name} failed: {e}"));
            out
        }
        _ => base,
    }
}

/// What one decoding run produced: the greedy (or forced) tokens and the logits that selected them.
pub(crate) struct Run {
    pub tokens: Vec<i64>,
    pub logits: Vec<Vec<f32>>,
}

pub(crate) fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

/// Prefill `prompt`, then decode `steps` tokens: the greedy ones, or `forced[i]` where given. `logits[i]` are the logits that
/// predict token `i`.
pub(crate) fn decode(dec: &RustDecoder, model: &GgufModel, prompt: &[i64], steps: usize, forced: Option<&[i64]>) -> Result<Run, String> {
    let mut key = vec![0u16; model.key_buffer_len()?];
    let mut value = vec![0u16; model.value_buffer_len()?];
    let stride = model.table_stride();
    let table: Vec<i64> = (0..stride as i64).collect();
    let rows = prompt.len();
    let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
    let lengths: Vec<i64> = (1..=rows as i64).collect();
    let vocab = model.config().vocab;
    let mut run = Run { tokens: Vec::new(), logits: Vec::new() };
    let first = dec.forward(prompt, &lengths, &tables, &mut key, &mut value, &[rows - 1], false)?;
    if first.len() != vocab {
        return Err(format!("prefill returned {} logits, expected {vocab}", first.len()));
    }
    run.logits.push(first);
    for i in 0..steps {
        let token = match forced {
            Some(f) => f[i],
            None => argmax(&run.logits[i]) as i64,
        };
        run.tokens.push(token);
        if i + 1 == steps {
            break;
        }
        let length = (rows + i + 1) as i64;
        let next = dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false)?;
        if next.len() != vocab {
            return Err(format!("decode step {i} returned {} logits, expected {vocab}", next.len()));
        }
        run.logits.push(next);
    }
    Ok(run)
}

pub(crate) fn margin(x: &[f32]) -> f32 {
    let top = argmax(x);
    let second = x.iter().enumerate().filter(|(i, _)| *i != top).fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
    x[top] - second
}

/// Largest absolute difference over the largest absolute value of `want`, and where the largest difference is.
pub(crate) fn relative_difference(got: &[f32], want: &[f32]) -> (f32, usize) {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let mut worst = (0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = if g.is_finite() { (g - w).abs() / scale } else { f32::INFINITY };
        if d > worst.0 || d.is_nan() {
            worst = (d, i);
        }
    }
    worst
}

pub(crate) const PROMPT: [i64; 6] = [1, 5, 9, 3, 17, 40];
pub(crate) const STEPS: usize = 16;

/// The tolerance from `FLLM_MODEL_TEST_TOL` (relative to the largest logit) or `default`.
pub(crate) fn tolerance(default: f32) -> f32 {
    std::env::var("FLLM_MODEL_TEST_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Load `gguf` twice, once for the host path and once attached to `backend`, and compare:
///
/// 1. the host run is greedy; the device run is fed the host's tokens, and the logits of all 16 steps must agree within
///    `tol` (largest absolute difference relative to the largest absolute logit);
/// 2. a free-running greedy device run must produce the host's tokens, up to the first step where the host's two best logits are
///    closer than twice the tolerance (a different token there is a legitimate rounding outcome and ends the comparison).
///
/// Returns a one-line summary.
pub(crate) fn compare_with_host(label: &str, gguf: &Path, backend: Arc<dyn Backend>, tol: f32, max_host: (usize, usize)) -> Result<String, String> {
    let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2)?;
    let host = RustDecoder::load(&model, "cpu")?;
    let reference = decode(&host, &model, &PROMPT, STEPS, None)?;
    let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    if scale.is_nan() || scale <= 1e-3 || reference.logits.iter().flatten().any(|v| !v.is_finite()) {
        return Err(format!("{label}: the host logits are degenerate (largest {scale})"));
    }

    let mut device = RustDecoder::load(&model, "cpu")?;
    device.init_backend(Arc::clone(&backend)).map_err(|e| format!("{label}: attaching the {} backend failed: {e}", backend.name()))?;
    if !device.uses_accelerator() {
        return Err(format!("{label}: the decoder does not use the {} backend", backend.name()));
    }
    let (host_layers, host_ffn) = device.host_fallbacks();
    if host_layers > max_host.0 || host_ffn > max_host.1 {
        return Err(format!(
            "{label}: {host_layers} layer(s) and {host_ffn} feed-forward block(s) run on the host instead of the {} backend (allowed {} and {}); the log line \"layers run on the host between the device layers\" names the reason",
            backend.name(), max_host.0, max_host.1
        ));
    }
    let forced = decode(&device, &model, &PROMPT, STEPS, Some(&reference.tokens))?;
    let mut worst = (0f32, 0usize, 0usize);
    for (step, (g, w)) in forced.logits.iter().zip(&reference.logits).enumerate() {
        let (d, at) = relative_difference(g, w);
        if d > worst.0 || d.is_nan() {
            worst = (d, step, at);
        }
    }
    if worst.0.is_nan() || worst.0 > tol {
        let (_, step, at) = worst;
        return Err(format!(
            "{label}: logits differ by {:.3e} of the largest logit {scale:.3} (tolerance {tol:.1e}) at step {step}, vocabulary entry {at}: device {} host {}",
            worst.0, forced.logits[step][at], reference.logits[step][at]
        ));
    }

    let mut device = RustDecoder::load(&model, "cpu")?;
    device.init_backend(backend).map_err(|e| format!("{label}: {e}"))?;
    let free = decode(&device, &model, &PROMPT, STEPS, None)?;
    let mut same = 0usize;
    for i in 0..STEPS {
        if free.tokens[i] == reference.tokens[i] {
            same += 1;
            continue;
        }
        let gap = margin(&reference.logits[i]);
        if gap > 2.0 * tol * scale {
            return Err(format!(
                "{label}: greedy token {i} is {} on the device and {} on the host although the host margin is {gap:.3e} (tolerance {:.3e}); host tokens {:?}, device tokens {:?}",
                free.tokens[i], reference.tokens[i], 2.0 * tol * scale, reference.tokens, free.tokens
            ));
        }
        break;
    }
    Ok(format!(
        "{label}: {STEPS} steps, largest logit difference {:.3e} (tolerance {tol:.1e}), {same}/{STEPS} free-running greedy tokens equal, {host_layers} host layer(s), {host_ffn} host feed-forward block(s), host tokens {:?}",
        worst.0, reference.tokens
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    fn run(label: &str, arch: Arch, encoding: Encoding, tol: f32) {
        let dir = scratch(label);
        let gguf = build_gguf(&dir, arch, encoding, 0x9e37_79b9_7f4a_7c15);
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let result = compare_with_host(label, &gguf, backend, tolerance(tol), (usize::MAX, usize::MAX));
        let _ = fs::remove_dir_all(&dir);
        match result {
            Ok(line) => eprintln!("{line}"),
            Err(e) => panic!("{e}"),
        }
    }

    /// The fixtures, the converter and the comparison itself, with the CPU backend in the role of the device.
    #[test]
    fn cpu_backend_matches_host_path_llama_f32() {
        run("llama-f32", Arch::Llama, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_chatglm_f32() {
        run("chatglm-f32", Arch::ChatGLM, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_exaone_f32() {
        run("exaone-f32", Arch::Exaone, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_qwen_f32() {
        run("qwen-f32", Arch::Qwen, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_baichuan_f32() {
        run("baichuan-f32", Arch::Baichuan, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_k2_horizon() {
        run("k2-horizon", Arch::K2Horizon, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_rwkv7() {
        run("rwkv7-f32", Arch::Rwkv7, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_rwkv6() {
        run("rwkv6-f32", Arch::Rwkv6, Encoding::F32, 1e-3);
    }

    /// The recurrent state of RWKV layers that run on the device (WKV matrices and token-shift vectors in one device buffer per sequence) is
    /// copied out and back by `snapshot_state` / `restore_state`: decoding two tokens, restoring the snapshot taken after the prompt and decoding the
    /// same tokens again gives the same logits (speculative rollback and prefix reuse rely on this).
    #[test]
    fn rwkv_device_state_snapshot_and_restore_replay_the_same_logits() {
        for (label, arch) in [("rwkv7-snap", Arch::Rwkv7), ("rwkv6-snap", Arch::Rwkv6)] {
            let dir = scratch(label);
            let gguf = build_gguf(&dir, arch, Encoding::F32, 0x5151_aaaa_7777_1234);
            let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            assert_eq!(dec.host_fallbacks(), (0, 0), "{label}: layers run on the host");
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let table: Vec<i64> = (0..model.table_stride() as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=rows as i64).collect();
            dec.forward(&PROMPT, &lengths, &tables, &mut key, &mut value, &[rows - 1], false).unwrap();
            let snapshot = dec.snapshot_state(table[0]).unwrap().expect("a snapshot");
            assert!(snapshot.device.is_some() && snapshot.host.iter().flatten().count() == 0, "{label}: the state should live on the device only");
            let mut step = |token: i64, length: i64| dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let first = [step(7, rows as i64 + 1), step(11, rows as i64 + 2)];
            dec.restore_state(table[0], &snapshot).unwrap();
            let mut step = |token: i64, length: i64| dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let again = [step(7, rows as i64 + 1), step(11, rows as i64 + 2)];
            let _ = fs::remove_dir_all(&dir);
            assert_eq!(first, again, "{label}: the logits after a restore differ from the first run");
            assert!(first[0] != first[1], "{label}: the two steps gave the same logits");
        }
    }

    #[test]
    fn cpu_backend_matches_host_path_qwen3_q8_0() {
        run("qwen3-q8", Arch::Qwen3, Encoding::Quant("q8_0"), 8e-2);
    }

    /// The MoE fixtures: the CPU backend has no MoE kernels, so these only check that the converted models load and decode on the
    /// host path with finite, non-degenerate logits (the comparison with a device is in the device backends' own tests).
    fn host_only(label: &str, arch: Arch, encoding: Encoding) {
        let dir = scratch(label);
        let gguf = build_gguf(&dir, arch, encoding, 0x1234_5678_9abc_def1);
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let again = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(run.tokens, again.tokens, "{label}: the host path is not deterministic");
        let top = run.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 1e-3 && run.logits.iter().flatten().all(|v| v.is_finite()), "{label}: degenerate logits");
        assert!(run.tokens.iter().any(|t| *t != run.tokens[0]), "{label}: constant output {:?}", run.tokens);
    }

    #[test]
    fn minicpm_fixture_runs_on_the_host() {
        host_only("minicpm-f32", Arch::MiniCPM, Encoding::F32);
    }

    #[test]
    fn xverse_moe_fixture_runs_on_the_host() {
        host_only("xverse_moe-f32", Arch::XverseMoe, Encoding::F32);
    }

    #[test]
    fn vaultgemma_fixture_runs_on_the_host() {
        host_only("vaultgemma-f32", Arch::VaultGemma, Encoding::F32);
    }

    #[test]
    fn mellum_fixture_runs_on_the_host() {
        host_only("mellum-f32", Arch::Mellum, Encoding::F32);
    }

    #[test]
    fn laguna_fixture_runs_on_the_host() {
        host_only("laguna-f32", Arch::Laguna, Encoding::F32);
    }

    #[test]
    fn cohere2_moe_fixture_runs_on_the_host() {
        host_only("cohere2moe-f32", Arch::Cohere2Moe, Encoding::F32);
    }

    #[test]
    fn mixtral_fixture_runs_on_the_host() {
        host_only("mixtral-f16", Arch::Mixtral, Encoding::F16);
    }

    #[test]
    fn qwen3_moe_fixture_runs_on_the_host_quantized() {
        host_only("qwen3moe-q4km", Arch::Qwen3Moe, Encoding::Quant("q4_k_m"));
    }

    #[test]
    fn qwen35_fixture_runs_on_the_host() {
        host_only("qwen35-f32", Arch::Qwen35, Encoding::F32);
    }

    #[test]
    fn qwen35_fixture_runs_on_the_host_quantized() {
        host_only("qwen35-q8", Arch::Qwen35, Encoding::Quant("q8_0"));
    }

    #[test]
    fn qwen4_fixture_runs_on_the_host() {
        host_only("qwen4-f32", Arch::Qwen4, Encoding::F32);
    }

    #[test]
    fn deepseek_fixture_runs_on_the_host() {
        host_only("deepseek-f32", Arch::Deepseek, Encoding::F32);
    }

    #[test]
    fn falcon_h1_fixture_runs_on_the_host() {
        for norm in [false, true] {
            let (config, specs) = crate::hybrid_tests::falcon_h1_specs(norm);
            crate::hybrid_tests::exercise_state(config, &specs, 0x5eed_0001);
        }
    }

    #[test]
    fn jamba_fixture_runs_on_the_host() {
        let (config, specs) = crate::hybrid_tests::jamba_specs();
        crate::hybrid_tests::exercise_state(config, &specs, 0x5eed_0002);
    }

    #[test]
    fn zamba2_fixture_runs_on_the_host() {
        let (config, specs) = crate::hybrid_tests::zamba2_specs();
        crate::hybrid_tests::exercise_state(config, &specs, 0x5eed_0003);
    }

    #[test]
    fn nanbeige_looped_host_and_cpu_backend_parity() {
        let build_nanbeige = |label: &str, num_loops: usize, skip_loop_final_norm: bool| -> (PathBuf, PathBuf) {
            let dir = scratch(label);
            let ckpt = dir.join("ckpt");
            fs::create_dir_all(&ckpt).unwrap();
            write_checkpoint(&ckpt, Arch::Llama, 0x4e42_3433_0000_0001);
            let mut cfg: Value = serde_json::from_str(&fs::read_to_string(ckpt.join("config.json")).unwrap()).unwrap();
            cfg["model_type"] = "nanbeige".into();
            cfg["architectures"] = json!(["NanbeigeForCausalLM"]);
            cfg["num_loops"] = num_loops.into();
            cfg["skip_loop_final_norm"] = skip_loop_final_norm.into();
            cfg["loop_loss_weights"] = json!([]);
            fs::write(ckpt.join("config.json"), cfg.to_string()).unwrap();
            let gguf = dir.join("model.gguf");
            convert_checkpoint(&ckpt, &gguf, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None }).unwrap();
            (dir, gguf)
        };

        let (dir_norm, gguf_norm) = build_nanbeige("nanbeige-loop-norm", 2, false);
        let model_norm = GgufModel::load(gguf_norm.to_str().unwrap(), 64, 1, 2).unwrap();
        assert_eq!(model_norm.config().arch, "nanbeige");
        assert_eq!(model_norm.config().layers, LAYERS);
        assert_eq!(model_norm.config().num_loops, 2);
        assert!(!model_norm.config().skip_loop_final_norm);
        assert_eq!(model_norm.config().kv_layers(), LAYERS * 2);
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        compare_with_host("nanbeige-loop-norm", &gguf_norm, Arc::clone(&backend), tolerance(1e-3), (0, 0)).unwrap();

        let (dir_skip, gguf_skip) = build_nanbeige("nanbeige-loop-skip", 2, true);
        compare_with_host("nanbeige-loop-skip", &gguf_skip, Arc::clone(&backend), tolerance(1e-3), (0, 0)).unwrap();
        let model_skip = GgufModel::load(gguf_skip.to_str().unwrap(), 64, 1, 2).unwrap();

        let (dir_single, gguf_single) = build_nanbeige("nanbeige-loop-1", 1, false);
        let model_single = GgufModel::load(gguf_single.to_str().unwrap(), 64, 1, 2).unwrap();

        let run_norm = decode(&RustDecoder::load(&model_norm, "cpu").unwrap(), &model_norm, &PROMPT, 4, None).unwrap();
        let run_skip = decode(&RustDecoder::load(&model_skip, "cpu").unwrap(), &model_skip, &PROMPT, 4, None).unwrap();
        let run_single = decode(&RustDecoder::load(&model_single, "cpu").unwrap(), &model_single, &PROMPT, 4, None).unwrap();
        assert_ne!(run_norm.logits, run_skip.logits, "inter-loop final_norm should affect looped output");
        assert_ne!(run_norm.logits, run_single.logits, "second loop should affect output");

        let _ = fs::remove_dir_all(&dir_norm);
        let _ = fs::remove_dir_all(&dir_skip);
        let _ = fs::remove_dir_all(&dir_single);
    }
}
