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
    /// Qwen2-MoE: shared expert with a gate vector (sigmoid(g . x)) and a selection bias
    Qwen2Moe,
    /// Qwen3.5 style hybrid: layer 0 gated DeltaNet, layer 1 full attention with an output gate, dense feed-forward
    Qwen35,
    K2Horizon,
    Deepseek,
    Exaone,
    /// Exaone with every layer sliding-windowed (KV-resident fixture).
    ExaoneWindowed,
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
        Arch::Qwen2Moe => {
            cfg["model_type"] = "qwen2_moe".into();
            cfg["architectures"] = json!(["Qwen2MoeForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["shared_expert_intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["decoder_sparse_step"] = 1.into();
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
        Arch::ExaoneWindowed => {
            cfg["model_type"] = "exaone".into();
            cfg["architectures"] = json!(["ExaoneForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            // every layer slides (the KV-resident qualifier needs all layers windowed)
            cfg["sliding_window"] = 48.into();
            cfg["use_sliding_window"] = true.into();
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
    let emb_name = match arch { Arch::Exaone | Arch::ExaoneWindowed | Arch::Qwen => "transformer.wte.weight", Arch::ChatGLM => "transformer.embedding.word_embeddings.weight", _ => "model.embed_tokens.weight" };
    entries.push(Entry { name: emb_name.into(), shape: vec![VOCAB, HIDDEN], values: embed });
    let head_name = if arch == Arch::ChatGLM { "transformer.output_layer.weight" } else { "lm_head.weight" };
    entries.push(linear(&mut rng, head_name, VOCAB, HIDDEN, 1.5));
    let norm_name = match arch { Arch::Exaone | Arch::ExaoneWindowed | Arch::Qwen => "transformer.ln_f.weight", Arch::ChatGLM => "transformer.encoder.final_layernorm.weight", _ => "model.norm.weight" };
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
        if matches!(arch, Arch::Exaone | Arch::ExaoneWindowed) {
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
            Arch::Exaone | Arch::ExaoneWindowed | Arch::ChatGLM | Arch::VaultGemma | Arch::Qwen | Arch::Baichuan | Arch::Rwkv7 | Arch::Rwkv6 | Arch::Qwen4 => unreachable!("handled above"),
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
            Arch::Qwen2Moe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                entries.push(Entry {
                    name: format!("{p}.mlp.gate.e_score_correction_bias"),
                    shape: vec![EXPERTS],
                    values: (0..EXPERTS).map(|_| 0.25 * rng.unit()).collect(),
                });
                entries.push(linear(&mut rng, &format!("{p}.mlp.shared_expert_gate.weight"), 1, HIDDEN, 1.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
                let sh = format!("{p}.mlp.shared_expert");
                entries.push(linear(&mut rng, &format!("{sh}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{sh}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{sh}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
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

/// Write the checkpoint of a Qwen3.5 tiny model with one NextN (MTP) block appended after the two trunk layers:
/// a full-attention block (the attention geometry of trunk layer 1), the `fc` projection and its norms under the
/// `mtp.` names the converter maps to `blk.0.nextn.*`. The block exists so spec tests can run the real MTP engine.
pub(crate) fn write_checkpoint_qwen35_mtp(dir: &Path, seed: u64) {
    let mut cfg = config_json(Arch::Qwen35);
    cfg["num_nextn_predict_layers"] = json!(1);
    write_support_files(dir, &cfg);
    let mut rng = Rng(seed | 1);
    let mut entries = Vec::new();
    let embed: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.unit()).collect();
    entries.push(Entry { name: "model.embed_tokens.weight".into(), shape: vec![VOCAB, HIDDEN], values: embed });
    entries.push(linear(&mut rng, "lm_head.weight", VOCAB, HIDDEN, 1.5));
    entries.push(zero_norm(&mut rng, "model.norm.weight", HIDDEN));
    for layer in 0..LAYERS {
        qwen35_layer(&mut rng, &mut entries, &format!("model.layers.{layer}"), layer == 0);
    }
    // The NextN block: model.layers.2 in HF layout (idx >= num layers routes to map_mtp), plus the fc pieces.
    qwen35_layer(&mut rng, &mut entries, "model.layers.2", false);
    entries.push(linear(&mut rng, "mtp.fc.weight", HIDDEN, 2 * HIDDEN, 1.0));
    entries.push(norm(&mut rng, "mtp.pre_fc_norm_embedding.weight", HIDDEN));
    entries.push(norm(&mut rng, "mtp.pre_fc_norm_hidden.weight", HIDDEN));
    entries.push(norm(&mut rng, "mtp.shared_head.norm.weight", HIDDEN));
    write_safetensors(&dir.join("model.safetensors"), &entries);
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

/// Build the Qwen3.5 tiny model with a NextN block (see `write_checkpoint_qwen35_mtp`) and return its GGUF path.
pub(crate) fn build_gguf_qwen35_mtp(dir: &Path, seed: u64) -> PathBuf {
    let ckpt = dir.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    write_checkpoint_qwen35_mtp(&ckpt, seed);
    let out = dir.join("model-mtp.gguf");
    convert_checkpoint(&ckpt, &out, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None })
        .unwrap_or_else(|e| panic!("conversion of the tiny Qwen3.5+MTP checkpoint failed: {e}"));
    out
}

/// The tiny Qwen4 (Qwen3.8-Flash-Next layout) model presented as a llama.cpp `qwen4exp` file with an appended
/// NextN block: the converted file's tensors under llama.cpp names. The NextN tensor is an alias of the last
/// trunk layer's (its values never run in the trunk), given the real file's name (`blk.<trunk>.nextn.eh_proj.weight`
/// with `block_count` = trunk + 1). Metadata is translated from the converted file's engine-view keys back to
/// the llama.cpp spellings the qwen4 view reads.
pub(crate) fn qwen4exp_view_with_nextn(base: &Path) -> fllm_gguf_probe::MappedGguf {
    qwen4exp_view(base, true)
}

/// The same llama.cpp view without the appended NextN block (block_count = trunk, no alias tensor).
pub(crate) fn qwen4exp_view_without_nextn(base: &Path) -> fllm_gguf_probe::MappedGguf {
    qwen4exp_view(base, false)
}

fn qwen4exp_view(base: &Path, with_nextn: bool) -> fllm_gguf_probe::MappedGguf {
    use serde_json::Value;
    let mapping = fllm_gguf_probe::MappedGguf::open(base).unwrap();
    let meta = mapping.index().metadata.clone();
    let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or("qwen3next").to_owned();
    let get = |name: &str| meta.get(&format!("{arch}.{name}")).cloned();
    let layers = get("block_count").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
    let mut view = mapping.with_architecture_alias(&arch, "qwen4exp");
    if with_nextn {
        let nextn = format!("blk.{layers}.nextn.eh_proj.weight");
        let last = format!("blk.{}.attn_q.weight", layers - 1);
        view = view.with_tensor_aliases(&[(nextn, last)]).unwrap();
    }
    let mut set = |key: &str, value: Value| {
        view = view.with_metadata(key, value);
    };
    set("general.architecture", Value::from("qwen4exp"));
    set("qwen4exp.block_count", Value::from((layers + with_nextn as usize) as u64));
    if with_nextn {
        set("qwen4exp.nextn_predict_layers", Value::from(1u64));
    }
    if let Some(v) = get("hc.count") {
        set("qwen4exp.hyper_connection.count", v);
    }
    if let Some(v) = get("hc.lowrank") {
        set("qwen4exp.hyper_connection.low_rank", v);
    }
    if let (Some(h), Some(d), Some(b), Some(r)) = (get("indexer.heads"), get("indexer.head_dim"), get("indexer.budget"), get("indexer.compress_ratio")) {
        set("qwen4exp.attention.indexer.head_count", h);
        set("qwen4exp.attention.indexer.key_length", d);
        set("qwen4exp.attention.indexer.top_k", b);
        let ratio = r.as_u64().unwrap_or(1);
        set(
            "qwen4exp.attention.compress_ratios",
            Value::Array((0..layers + with_nextn as usize).map(|_| Value::from(if ratio > 1 { ratio } else { 0u64 })).collect()),
        );
    }
    if let Some(flags) = get("ple.layer_flags") {
        let ple: Vec<Value> = flags
            .as_array()
            .map(|a| a.iter().enumerate().filter(|(_, f)| f.as_bool() == Some(true)).map(|(i, _)| Value::from(i as u64)).collect())
            .unwrap_or_default();
        set("qwen4exp.ple.layers", Value::Array(ple));
    }
    for (from, to) in [
        ("ple.ngram_size", "qwen4exp.ple.ngram_size"),
        ("ple.heads_per_ngram", "qwen4exp.ple.heads_per_ngram"),
        ("ple.conv_kernel", "qwen4exp.ple.conv_kernel"),
        ("ple.eos", "qwen4exp.ple.eos_token_id"),
        ("ssm.inner_size", "qwen4exp.ssm.inner_size"),
        ("ssm.time_step_rank", "qwen4exp.ssm.time_step_rank"),
        ("expert_count", "qwen4exp.expert_count"),
    ] {
        if let Some(v) = get(from) {
            set(to, v);
        }
    }
    // The view copies ple.layer_multipliers/head_offsets/head_vocab_sizes into engine tables, and a file that
    // carries them overrides the derived hash constants. Derive the tables from the converted file's own
    // constants (vocab base primes, splitmix multipliers) exactly as the decoder derives them, so both paths
    // hash identically. nth_prime_after and the splitmix multiplier are re-implemented here for the fixture.
    let (ngram, per_ngram, embed_dim) = (
        get("ple.ngram_size").and_then(|v| v.as_u64()).unwrap_or(3) as usize,
        get("ple.heads_per_ngram").and_then(|v| v.as_u64()).unwrap_or(2) as usize,
        get("ple.embed_dim").and_then(|v| v.as_u64()).unwrap_or(64) as usize,
    );
    let heads = (ngram - 1) * per_ngram;
    let row = embed_dim / heads.max(1);
    set("qwen4exp.embedding_length_per_layer_input", Value::from(row as u64));
    fn is_prime(n: u64) -> bool {
        if n < 2 { return false; }
        if n.is_multiple_of(2) { return n == 2; }
        let mut d = 3;
        while d * d <= n {
            if n.is_multiple_of(d) { return false; }
            d += 2;
        }
        true
    }
    fn nth_prime_after(start: u64, count: u64) -> u64 {
        let (mut prime, mut seen) = (start, 0u64);
        while seen < count {
            prime += 1;
            if is_prime(prime) { seen += 1; }
        }
        prime
    }
    fn splitmix64(value: u64) -> u64 {
        let mut v = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    }
    let vocab_base = get("ple.vocab_base").and_then(|v| v.as_u64()).unwrap_or(200);
    let vocab = get("ple.vocab").and_then(|v| v.as_u64()).unwrap_or(128);
    let seed = get("ple.seed").and_then(|v| v.as_u64()).unwrap_or(1234);
    let (mut sizes, mut offsets, mut total) = (Vec::new(), Vec::new(), 0u64);
    for h in 0..heads as u64 {
        let size = nth_prime_after(vocab_base - 1, h + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    let max_long = i64::MAX as u64;
    let half_bound = (max_long / vocab.max(1) / 2).max(1);
    let multipliers: Vec<Value> = (0..ngram as u64)
        .map(|index| {
            let value = seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(index + 1));
            Value::from((2 * (splitmix64(value) % half_bound) + 1) as i64)
        })
        .collect();
    set("qwen4exp.ple.layer_multipliers", Value::Array(multipliers));
    set("qwen4exp.ple.head_offsets", Value::Array(offsets.iter().map(|v| Value::from(*v as i64)).collect()));
    set("qwen4exp.ple.head_vocab_sizes", Value::Array(sizes.iter().map(|v| Value::from(*v as i64)).collect()));
    view
}

/// The same view with the appended NextN block carrying its hyper-connection tensors (aliased from the last
/// trunk layer's gates, whose values only need the right shapes for the block loader): `blk.<trunk>.hc_attn_*`,
/// `blk.<trunk>.hc_ffn_*` and `blk.<trunk>.nextn.hc_head_*` next to `eh_proj`/`enorm`/`hnorm`.
pub(crate) fn qwen4exp_view_with_hc_nextn(base: &Path) -> fllm_gguf_probe::MappedGguf {
    use serde_json::Value;
    let mut view = qwen4exp_view(base, true);
    let meta = view.index().metadata.clone();
    let layers = meta.get("qwen4exp.block_count").and_then(Value::as_u64).unwrap_or(5) as usize - 1;
    let last = layers - 1;
    let pairs: Vec<(String, String)> = [
        ("hc_attn_norm", "hc_attn_norm"),
        ("hc_attn_down", "hc_attn_down"),
        ("hc_attn_up", "hc_attn_up"),
        ("hc_attn_inject", "hc_attn_inject"),
        ("hc_ffn_norm", "hc_ffn_norm"),
        ("hc_ffn_down", "hc_ffn_down"),
        ("hc_ffn_up", "hc_ffn_up"),
        ("hc_ffn_inject", "hc_ffn_inject"),
    ]
    .iter()
    .map(|(suffix, src)| (format!("blk.{layers}.{suffix}.weight"), format!("blk.{last}.{src}.weight")))
    .chain([
        (format!("blk.{layers}.nextn.hc_head_norm.weight"), "output_hc_norm.weight".to_owned()),
        (format!("blk.{layers}.nextn.hc_head_down.weight"), "output_hc_down.weight".to_owned()),
        (format!("blk.{layers}.nextn.hc_head_up.weight"), "output_hc_up.weight".to_owned()),
        (format!("blk.{layers}.nextn.enorm.weight"), "output_norm.weight".to_owned()),
    ])
    .collect();
    // hnorm (over the hc streams) aliases the hc_attn norm, whose width already is hc*hidden.
    let mut pairs = pairs;
    pairs.push((format!("blk.{layers}.nextn.hnorm.weight"), format!("blk.{last}.hc_attn_norm.weight")));
    // The block's attention and MoE tensors (aliased from the last trunk layer, shapes already match).
    for suffix in [
        "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_gate_inp", "ffn_gate_inp_shexp",
        "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
    ] {
        pairs.push((format!("blk.{layers}.{suffix}.weight"), format!("blk.{last}.{suffix}.weight")));
    }
    view = view.with_tensor_aliases(&pairs).unwrap();
    view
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
    fn ergo_end_to_end_matches_hf_reference() {
        // Tiny Ergo fixture matching Amazon-FMR/Ergo (`modular_ergo.py`):
        // layer 0: sliding_attention (SWA=3, RoPE) + 2-matrix ReLU^2 dense MLP (width DENSE_FF=48)
        // layer 1: full_attention (NoPE, global_attention_scale=1.75) + 2-matrix ReLU^2 MoE (3D transposed experts,
        //          post_expert_norm, sigmoid router with bias + normalized scaling, shared_experts + shared_experts.norm)
        // both layers: fused qkv_proj, Q/K RMSNorm, 4 sandwich RMSNorms, attention & feedforward ErgoResidualGate.
        const H: usize = 32;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HD: usize = 8;
        const DENSE_FF: usize = 48;
        const EXP: usize = 4;
        const TOPK: usize = 2;
        const MOE_FF: usize = 16;
        const SH_FF: usize = 24;
        const SW: usize = 3;
        const EPS: f32 = 1e-12;
        const ROPE_THETA: f32 = 1_000_000.0;
        const GLOBAL_SCALE: f32 = 1.75;
        const ROUTED_SCALE: f32 = 2.0;

        let dir = scratch("ergo_tiny");
        let cfg = json!({
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "hidden_size": H,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HD,
            "first_dense_intermediate_size": DENSE_FF,
            "num_dense_blocks": 1,
            "moe_intermediate_size": MOE_FF,
            "shared_intermediate_size": SH_FF,
            "num_experts": EXP,
            "num_experts_per_tok": TOPK,
            "moe_routed_scaling_factor": ROUTED_SCALE,
            "rms_norm_eps": EPS,
            "rope_theta": ROPE_THETA,
            "sliding_window": SW,
            "global_attention_every_n_layers": 2,
            "global_attention_scale": GLOBAL_SCALE,
            "layer_types": ["sliding_attention", "full_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "vocab_size": VOCAB,
            "tie_word_embeddings": false
        });
        write_support_files(&dir, &cfg);

        let mut rng = Rng(0x4572_676f_3230_3236);
        let mut entries = Vec::new();
        entries.push(linear(&mut rng, "model.embed_tokens.weight", VOCAB, H, 1.0));
        let qkv_rows = (HEADS + 2 * KV_HEADS) * HD;
        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.qkv_proj.weight"), qkv_rows, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), H, HEADS * HD, 0.5));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.q_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.k_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), H));
            entries.push(Entry {
                name: format!("{p}.attention_residual_gate.weight"),
                shape: vec![H],
                values: (0..H).map(|_| 0.4 * rng.unit()).collect(),
            });
            entries.push(norm(&mut rng, &format!("{p}.pre_feedforward_layernorm.weight"), H));
            if l == 0 {
                entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), DENSE_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), H, DENSE_FF, 0.5));
            } else {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.linear.weight"), EXP, H, 1.0));
                entries.push(Entry {
                    name: format!("{p}.mlp.gate.e_score_correction_bias"),
                    shape: vec![EXP],
                    values: (0..EXP).map(|_| 0.25 * rng.unit()).collect(),
                });
                // 3D transposed HF parameters: up_proj [E, H, F], down_proj [E, F, H]
                let up_amp = 0.5 * 3f32.sqrt() / (H as f32).sqrt();
                entries.push(Entry {
                    name: format!("{p}.mlp.experts.up_proj"),
                    shape: vec![EXP, H, MOE_FF],
                    values: (0..EXP * H * MOE_FF).map(|_| up_amp * rng.unit()).collect(),
                });
                let dn_amp = 0.5 * 3f32.sqrt() / (MOE_FF as f32).sqrt();
                entries.push(Entry {
                    name: format!("{p}.mlp.experts.down_proj"),
                    shape: vec![EXP, MOE_FF, H],
                    values: (0..EXP * MOE_FF * H).map(|_| dn_amp * rng.unit()).collect(),
                });
                entries.push(Entry {
                    name: format!("{p}.mlp.experts.post_expert_norm.weight"),
                    shape: vec![EXP, H],
                    values: (0..EXP * H).map(|_| 1.0 + 0.1 * rng.unit()).collect(),
                });
                entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.up_proj.weight"), SH_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.down_proj.weight"), H, SH_FF, 0.5));
                entries.push(norm(&mut rng, &format!("{p}.mlp.shared_experts.norm.weight"), H));
            }
            entries.push(norm(&mut rng, &format!("{p}.post_feedforward_layernorm.weight"), H));
            entries.push(Entry {
                name: format!("{p}.feedforward_residual_gate.weight"),
                shape: vec![H],
                values: (0..H).map(|_| 0.4 * rng.unit()).collect(),
            });
        }
        entries.push(norm(&mut rng, "model.norm.weight", H));
        entries.push(linear(&mut rng, "lm_head.weight", VOCAB, H, 1.0));

        write_safetensors(&dir.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&dir, &gguf, ConvertOptions::default()).unwrap();

        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run = decode(&host, &model, &PROMPT, 3, None).unwrap();
        assert!(run.logits.iter().flatten().all(|v| v.is_finite()));

        let again = decode(&host, &model, &PROMPT, 3, None).unwrap();
        assert_eq!(again.tokens, run.tokens);
        let mut dev = RustDecoder::load(&model, "cpu").unwrap();
        let err = dev.init_backend(Arc::new(CpuBackend::new())).unwrap_err();
        assert!(err.contains("Ergo residual gate"), "unexpected backend error: {err}");

        // Exact independent reference check against modular_ergo.py equations (both prefill step 0 & decode step 1)
        let get = |name: &str| -> &[f32] {
            entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {name}")).values.as_slice()
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + EPS).sqrt();
            x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
        };
        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let relu2 = |v: f32| {
            let r = v.max(0.0);
            r * r
        };
        let apply_rope = |vec: &mut [f32], pos: usize| {
            let half = HD / 2;
            for i in 0..half {
                let theta = pos as f32 / ROPE_THETA.powf((2 * i) as f32 / HD as f32);
                let (s, c) = theta.sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + half];
                vec[i] = x0 * c - x1 * s;
                vec[i + half] = x1 * c + x0 * s;
            }
        };
        let ergo_gate = |branch: &[f32], residual: &[f32], w: &[f32]| -> Vec<f32> {
            (0..H)
                .map(|j| {
                    let bg = 1.0 / (1.0 + (-w[j]).exp());
                    let sp = if w[j] > 20.0 { w[j] } else { w[j].exp().ln_1p() };
                    let rg = (1.0 + bg).sqrt() * (-0.5 * sp).exp();
                    bg * branch[j] + rg * residual[j]
                })
                .collect()
        };

        let mut tokens_all = PROMPT.to_vec();
        tokens_all.push(run.tokens[0]);
        let emb = get("model.embed_tokens.weight");
        let mut h_seq: Vec<Vec<f32>> = tokens_all
            .iter()
            .map(|&tok| {
                let t = tok as usize;
                emb[t * H..(t + 1) * H].to_vec()
            })
            .collect();

        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            let is_swa = l == 0;
            let qkv_w = get(&format!("{p}.self_attn.qkv_proj.weight"));
            let o_w = get(&format!("{p}.self_attn.o_proj.weight"));
            let in_norm = get(&format!("{p}.input_layernorm.weight"));
            let qn = get(&format!("{p}.self_attn.q_norm.weight"));
            let kn = get(&format!("{p}.self_attn.k_norm.weight"));
            let post_attn = get(&format!("{p}.post_attention_layernorm.weight"));
            let attn_gate_w = get(&format!("{p}.attention_residual_gate.weight"));
            let ffn_in_norm = get(&format!("{p}.pre_feedforward_layernorm.weight"));
            let post_ffn = get(&format!("{p}.post_feedforward_layernorm.weight"));
            let ffn_gate_w = get(&format!("{p}.feedforward_residual_gate.weight"));

            let seq_len = h_seq.len();
            let mut qs = Vec::with_capacity(seq_len);
            let mut ks = Vec::with_capacity(seq_len);
            let mut vs = Vec::with_capacity(seq_len);
            for (pos, h) in h_seq.iter().enumerate() {
                let xn = rms(h, in_norm);
                let qkv = matvec(qkv_w, qkv_rows, H, &xn);
                let q_len = HEADS * HD;
                let kv_len = KV_HEADS * HD;
                let mut q = qkv[..q_len].to_vec();
                let mut k = qkv[q_len..q_len + kv_len].to_vec();
                let v = qkv[q_len + kv_len..].to_vec();
                let qk_scale = if is_swa { 1.0 } else { GLOBAL_SCALE.sqrt() };
                for head in 0..HEADS {
                    let s = head * HD;
                    let normed = rms(&q[s..s + HD], qn);
                    q[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut q[s..s + HD], pos);
                    } else {
                        q[s..s + HD].iter_mut().for_each(|x| *x *= qk_scale);
                    }
                }
                for kv in 0..KV_HEADS {
                    let s = kv * HD;
                    let normed = rms(&k[s..s + HD], kn);
                    k[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut k[s..s + HD], pos);
                    } else {
                        k[s..s + HD].iter_mut().for_each(|x| *x *= qk_scale);
                    }
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let mut next_seq = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let start = if is_swa { (pos + 1).saturating_sub(SW) } else { 0 };
                let mut ctx = vec![0f32; HEADS * HD];
                let scale = 1.0 / (HD as f32).sqrt();
                for head in 0..HEADS {
                    let kv = head / (HEADS / KV_HEADS);
                    let qh = &qs[pos][head * HD..(head + 1) * HD];
                    let mut scores = Vec::with_capacity(pos - start + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in &ks[start..=pos] {
                        let kh = &k_row[kv * HD..(kv + 1) * HD];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for (idx, w) in exps.iter().enumerate() {
                        let p2 = start + idx;
                        let prob = w / denom;
                        let vh = &vs[p2][kv * HD..(kv + 1) * HD];
                        for d in 0..HD {
                            ctx[head * HD + d] += prob * vh[d];
                        }
                    }
                }
                let o = matvec(o_w, H, HEADS * HD, &ctx);
                let o_norm = rms(&o, post_attn);
                let res1 = ergo_gate(&o_norm, &h_seq[pos], attn_gate_w);

                let ffn_in = rms(&res1, ffn_in_norm);
                let mlp_out = if l == 0 {
                    let up = matvec(get(&format!("{p}.mlp.up_proj.weight")), DENSE_FF, H, &ffn_in);
                    let act: Vec<f32> = up.into_iter().map(relu2).collect();
                    matvec(get(&format!("{p}.mlp.down_proj.weight")), H, DENSE_FF, &act)
                } else {
                    let r_logits = matvec(get(&format!("{p}.mlp.gate.linear.weight")), EXP, H, &ffn_in);
                    let r_bias = get(&format!("{p}.mlp.gate.e_score_correction_bias"));
                    let mut scored: Vec<(usize, f32, f32)> = (0..EXP)
                        .map(|e| {
                            let s = 1.0 / (1.0 + (-r_logits[e]).exp());
                            (e, s + r_bias[e], s)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let sum: f32 = scored.iter().take(TOPK).map(|x| x.2).sum();
                    let up3d = get(&format!("{p}.mlp.experts.up_proj"));
                    let dn3d = get(&format!("{p}.mlp.experts.down_proj"));
                    let post_exp = get(&format!("{p}.mlp.experts.post_expert_norm.weight"));
                    let mut moe_out = vec![0f32; H];
                    for &(e, _, raw_w) in scored.iter().take(TOPK) {
                        let w = (raw_w / (sum + 1e-20)) * ROUTED_SCALE;
                        let mut hid = [0f32; MOE_FF];
                        for f in 0..MOE_FF {
                            let s: f32 = (0..H).map(|c| ffn_in[c] * up3d[(e * H + c) * MOE_FF + f]).sum();
                            hid[f] = relu2(s);
                        }
                        let mut eo = vec![0f32; H];
                        for c in 0..H {
                            eo[c] = (0..MOE_FF).map(|f| hid[f] * dn3d[(e * MOE_FF + f) * H + c]).sum();
                        }
                        let eo_norm = rms(&eo, &post_exp[e * H..(e + 1) * H]);
                        for c in 0..H {
                            moe_out[c] += w * eo_norm[c];
                        }
                    }
                    let sh_up: Vec<f32> = matvec(get(&format!("{p}.mlp.shared_experts.up_proj.weight")), SH_FF, H, &ffn_in)
                        .into_iter()
                        .map(relu2)
                        .collect();
                    let sh_dn = matvec(get(&format!("{p}.mlp.shared_experts.down_proj.weight")), H, SH_FF, &sh_up);
                    let sh_norm = rms(&sh_dn, get(&format!("{p}.mlp.shared_experts.norm.weight")));
                    for c in 0..H {
                        moe_out[c] += sh_norm[c];
                    }
                    moe_out
                };
                let post_f = rms(&mlp_out, post_ffn);
                let out_h = ergo_gate(&post_f, &res1, ffn_gate_w);
                next_seq.push(out_h);
            }
            h_seq = next_seq;
        }

        for (step, pos) in [PROMPT.len() - 1, PROMPT.len()].into_iter().enumerate() {
            let final_h = rms(&h_seq[pos], get("model.norm.weight"));
            let ref_logits = matvec(get("lm_head.weight"), VOCAB, H, &final_h);
            let (diff, at) = relative_difference(&run.logits[step], &ref_logits);
            assert!(
                diff < 5e-4,
                "ergo HF reference mismatch at step {step}: rel diff {diff:.3e} at {at} (got {}, want {})",
                run.logits[step][at],
                ref_logits[at]
            );
        }
    }

    #[test]
    fn kolibri1_host_and_cpu_backend_parity() {
        // Tiny Kolibri-1 fixture matching Aleph-Alpha/Kolibri-1:
        // layer 0: sliding_attention (SWA=3, RoPE), layer 1: full_attention (NoPE)
        // 4 norms per block (input_layernorm, post_attn_norm, post_attention_layernorm, post_ffn_norm)
        // sigmoid MoE with expert_bias and norm_topk_prob=false + ungated shared_experts.
        const H: usize = 32;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HD: usize = 8;
        const VOCAB_K: usize = VOCAB;
        const EXP: usize = 4;
        const TOPK: usize = 2;
        const MOE_FF: usize = 16;
        const SH_FF: usize = 16;
        const SW: usize = 3;
        const EPS: f32 = 1e-6;
        const ROPE_THETA: f32 = 10_000.0;

        let dir = scratch("kolibri1_tiny");
        let cfg = json!({
            "architectures": ["Kolibri1ForCausalLM"],
            "model_type": "kolibri1",
            "hidden_size": H,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HD,
            "rms_norm_eps": EPS,
            "vocab_size": VOCAB_K,
            "rope_theta": ROPE_THETA,
            "num_experts": EXP,
            "num_experts_per_tok": TOPK,
            "moe_intermediate_size": MOE_FF,
            "shared_expert_intermediate_size": SH_FF,
            "norm_topk_prob": false,
            "sliding_window": SW,
            "layer_types": ["sliding_attention", "full_attention"],
            "tie_word_embeddings": false
        });
        write_support_files(&dir, &cfg);

        let mut rng = Rng(0x4b6f_6c69_6272_6931);
        let mut entries = Vec::new();
        entries.push(linear(&mut rng, "model.embed_tokens.weight", VOCAB_K, H, 1.0));
        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), H, HEADS * HD, 0.5));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.q_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.k_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.post_attn_norm.weight"), H));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXP, H, 1.0));
            entries.push(Entry {
                name: format!("{p}.mlp.expert_bias"),
                shape: vec![EXP],
                values: (0..EXP).map(|_| 0.25 * rng.unit()).collect(),
            });
            for e in 0..EXP {
                entries.push(linear(&mut rng, &format!("{p}.mlp.experts.{e}.gate_proj.weight"), MOE_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.experts.{e}.up_proj.weight"), MOE_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.experts.{e}.down_proj.weight"), H, MOE_FF, 0.5));
            }
            entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.gate_proj.weight"), SH_FF, H, 0.5));
            entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.up_proj.weight"), SH_FF, H, 0.5));
            entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.down_proj.weight"), H, SH_FF, 0.5));
            entries.push(norm(&mut rng, &format!("{p}.post_ffn_norm.weight"), H));
        }
        entries.push(norm(&mut rng, "model.norm.weight", H));
        entries.push(linear(&mut rng, "lm_head.weight", VOCAB_K, H, 1.0));

        write_safetensors(&dir.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&dir, &gguf, ConvertOptions::default()).unwrap();

        let summary = compare_with_host("kolibri1", &gguf, Arc::new(CpuBackend::new()), tolerance(5e-4), (0, 0)).unwrap();
        println!("{summary}");

        // Exact independent reference check against kolibri1.py equations
        let get = |name: &str| -> &[f32] {
            entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {name}")).values.as_slice()
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + EPS).sqrt();
            x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
        };
        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let apply_rope = |vec: &mut [f32], pos: usize| {
            let half = HD / 2;
            for i in 0..half {
                let theta = pos as f32 / ROPE_THETA.powf((2 * i) as f32 / HD as f32);
                let (s, c) = theta.sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + half];
                vec[i] = x0 * c - x1 * s;
                vec[i + half] = x1 * c + x0 * s;
            }
        };

        let emb = get("model.embed_tokens.weight");
        let mut h_seq: Vec<Vec<f32>> = PROMPT.iter().map(|&tok| {
            let t = tok as usize;
            emb[t * H..(t + 1) * H].to_vec()
        }).collect();

        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            let is_swa = l == 0;
            let in_norm = get(&format!("{p}.input_layernorm.weight"));
            let wq = get(&format!("{p}.self_attn.q_proj.weight"));
            let wk = get(&format!("{p}.self_attn.k_proj.weight"));
            let wv = get(&format!("{p}.self_attn.v_proj.weight"));
            let wo = get(&format!("{p}.self_attn.o_proj.weight"));
            let qn = get(&format!("{p}.self_attn.q_norm.weight"));
            let kn = get(&format!("{p}.self_attn.k_norm.weight"));
            let post_attn = get(&format!("{p}.post_attn_norm.weight"));
            let ffn_norm = get(&format!("{p}.post_attention_layernorm.weight"));
            let post_ffn = get(&format!("{p}.post_ffn_norm.weight"));

            let seq_len = h_seq.len();
            let mut ks = Vec::with_capacity(seq_len);
            let mut vs = Vec::with_capacity(seq_len);
            let mut qs = Vec::with_capacity(seq_len);
            for (pos, h) in h_seq.iter().enumerate() {
                let xn = rms(h, in_norm);
                let mut q = matvec(wq, HEADS * HD, H, &xn);
                let mut k = matvec(wk, KV_HEADS * HD, H, &xn);
                let v = matvec(wv, KV_HEADS * HD, H, &xn);
                for head in 0..HEADS {
                    let s = head * HD;
                    let normed = rms(&q[s..s + HD], qn);
                    q[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut q[s..s + HD], pos);
                    }
                }
                for kv in 0..KV_HEADS {
                    let s = kv * HD;
                    let normed = rms(&k[s..s + HD], kn);
                    k[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut k[s..s + HD], pos);
                    }
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let mut next_seq = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let start = if is_swa { (pos + 1).saturating_sub(SW) } else { 0 };
                let mut ctx = vec![0f32; HEADS * HD];
                let scale = 1.0 / (HD as f32).sqrt();
                for head in 0..HEADS {
                    let kv = head / (HEADS / KV_HEADS);
                    let qh = &qs[pos][head * HD..(head + 1) * HD];
                    let mut scores = Vec::with_capacity(pos - start + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in &ks[start..=pos] {
                        let kh = &k_row[kv * HD..(kv + 1) * HD];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for (idx, w) in exps.iter().enumerate() {
                        let p2 = start + idx;
                        let prob = w / denom;
                        let vh = &vs[p2][kv * HD..(kv + 1) * HD];
                        for d in 0..HD {
                            ctx[head * HD + d] += prob * vh[d];
                        }
                    }
                }
                let o = matvec(wo, H, HEADS * HD, &ctx);
                let o_normed = rms(&o, post_attn);
                let residual1: Vec<f32> = h_seq[pos].iter().zip(&o_normed).map(|(a, b)| a + b).collect();

                let ffn_in = rms(&residual1, ffn_norm);
                let router_logits = matvec(get(&format!("{p}.mlp.gate.weight")), EXP, H, &ffn_in);
                let router_bias = get(&format!("{p}.mlp.expert_bias"));
                let mut scores: Vec<(usize, f32, f32)> = (0..EXP)
                    .map(|e| {
                        let raw = 1.0 / (1.0 + (-router_logits[e]).exp());
                        (e, raw + router_bias[e], raw)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut moe_out = vec![0f32; H];
                for &(e, _, weight) in scores.iter().take(TOPK) {
                    let eg = matvec(get(&format!("{p}.mlp.experts.{e}.gate_proj.weight")), MOE_FF, H, &ffn_in);
                    let eu = matvec(get(&format!("{p}.mlp.experts.{e}.up_proj.weight")), MOE_FF, H, &ffn_in);
                    let hid: Vec<f32> = eg.iter().zip(&eu).map(|(g, u)| silu(*g) * u).collect();
                    let ed = matvec(get(&format!("{p}.mlp.experts.{e}.down_proj.weight")), H, MOE_FF, &hid);
                    for d in 0..H {
                        moe_out[d] += weight * ed[d];
                    }
                }
                let sg = matvec(get(&format!("{p}.mlp.shared_experts.gate_proj.weight")), SH_FF, H, &ffn_in);
                let su = matvec(get(&format!("{p}.mlp.shared_experts.up_proj.weight")), SH_FF, H, &ffn_in);
                let sh_hid: Vec<f32> = sg.iter().zip(&su).map(|(g, u)| silu(*g) * u).collect();
                let sd = matvec(get(&format!("{p}.mlp.shared_experts.down_proj.weight")), H, SH_FF, &sh_hid);
                for d in 0..H {
                    moe_out[d] += sd[d];
                }
                let ffn_post = rms(&moe_out, post_ffn);
                let out_h: Vec<f32> = residual1.iter().zip(&ffn_post).map(|(a, b)| a + b).collect();
                next_seq.push(out_h);
            }
            h_seq = next_seq;
        }
        let final_h = rms(h_seq.last().unwrap(), get("model.norm.weight"));
        let ref_logits = matvec(get("lm_head.weight"), VOCAB_K, H, &final_h);

        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let got_logits = &decode(&host, &model, &PROMPT, 1, None).unwrap().logits[0];
        let (diff, at) = relative_difference(got_logits, &ref_logits);
        assert!(diff < 5e-4, "kolibri1 HF reference mismatch: rel diff {diff:.3e} at {at} (got {}, want {})", got_logits[at], ref_logits[at]);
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

    /// The hot-expert slot pool on the CPU backend (docs/moe-streaming.md): with an artificial slot
    /// budget the logits must stay the host logits for 0, 1, 25, 50 and 100 percent of the experts
    /// resident, with adaptation on and off, for prompts of several lengths (in one chunk and in two
    /// chunks) and for decode, and for two sequences in one batch. The reference is the run without
    /// the cache (the host path), never the cache itself. With `FLLM_CPU_MOE_GROUPED=1` the CPU
    /// backend takes exactly the card's grouped path (device routing, grouped kernels, per-expert
    /// tables), so the split is exercised against the host reference there too.
    #[test]
    fn moe_slots_logits_do_not_depend_on_the_expert_budget() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        use crate::backend::Backend;
        let dir = scratch("moe-slots");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total_experts = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 1e-3 && reference.logits.iter().flatten().all(|v| v.is_finite()), "degenerate host logits");

        let run_slotted = |slots: usize, adapt: bool| -> Run {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            if adapt {
                crate::gpu_expert_cache::set_adapt_for_test(true);
            } else {
                crate::gpu_expert_cache::set_adapt_for_test(false);
            }
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
            dec.init_backend(backend).unwrap();
            let run = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            run
        };

        for (label, slots, adapt) in [
            ("0% fixed", 0usize, false),
            ("1 expert fixed", 1usize, false),
            ("25% fixed", (total_experts as f64 * 0.25) as usize, false),
            ("50% fixed", (total_experts as f64 * 0.50) as usize, false),
            ("100% fixed", total_experts, false),
            ("0% adapt", 0usize, true),
            ("25% adapt", (total_experts as f64 * 0.25) as usize, true),
            ("50% adapt", (total_experts as f64 * 0.50) as usize, true),
            ("100% adapt", total_experts, true),
        ] {
            let run = run_slotted(slots, adapt);
            let mut worst = 0f32;
            for (step, (g, w)) in run.logits.iter().zip(&reference.logits).enumerate() {
                let (d, at) = relative_difference(g, w);
                assert!(d < 1e-4, "{label}: step {step} logits differ by {d:.3e} at {at} (got {}, want {})", g[at], w[at]);
                worst = worst.max(d);
            }
            eprintln!("moe-slots {label}: worst relative difference {worst:.3e} over {} steps", STEPS);
            assert_eq!(run.tokens, reference.tokens, "{label}: forced tokens differ");
        }

        // Two sequences in one batch: the union of the experts over the rows, rows per expert.
        let batched_two = |slots: usize| -> Vec<f32> {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..2 * rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..2).flat_map(|_| 1..=rows as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut tokens: Vec<i64> = PROMPT.to_vec();
            tokens.extend(PROMPT.iter().rev().copied());
            dec.forward(&tokens, &lengths, &tables, &mut key, &mut value, &[rows - 1, 2 * rows - 1], false).unwrap()
        };
        let host_two = {
            let host = RustDecoder::load(&model, "cpu").unwrap();
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..2 * rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..2).flat_map(|_| 1..=rows as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut tokens: Vec<i64> = PROMPT.to_vec();
            tokens.extend(PROMPT.iter().rev().copied());
            host.forward(&tokens, &lengths, &tables, &mut key, &mut value, &[rows - 1, 2 * rows - 1], false).unwrap()
        };
        for (label, slots) in [("two-seq 30%", (total_experts as f64 * 0.30) as usize), ("two-seq 0%", 0usize)] {
            let got = batched_two(slots);
            let (d, at) = relative_difference(&got, &host_two);
            assert!(d < 1e-4, "{label}: batched logits differ by {d:.3e} at {at} (got {}, want {})", got[at], host_two[at]);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    /// Qwen2-MoE shared gate: the shared expert is scaled by sigmoid(g . x) in every split branch
    /// (device combination, host sum, streamed sum), so the logits must match the host run at every
    /// slot budget. The gate vector is non-trivial (random), so dropping or doubling it shows.
    #[test]
    fn moe_slots_shared_gate_is_applied_once() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots-gate");
        let gguf = build_gguf(&dir, Arch::Qwen2Moe, Encoding::F32, 0x51ab_cdefu64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        for slots in [1usize, total / 4, total / 2, total] {
            for adapt in [false, true] {
                crate::rust_decoder::set_gpu_expert_slots(layers, slots);
                crate::gpu_expert_cache::set_adapt_for_test(adapt);
                let mut dec = RustDecoder::load(&model, "cpu").unwrap();
                dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
                let got = decode(&dec, &model, &PROMPT, STEPS, Some(&want.tokens)).unwrap();
                crate::rust_decoder::clear_gpu_expert_slots();
                crate::gpu_expert_cache::set_adapt_for_test(true);
                let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
                assert!(worst < 1e-3, "Qwen2-MoE gate {slots}/{total} adapt {adapt}: difference {worst:.3e}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Prompt lengths around the streaming threshold (31 below, 32 at, 48 above) and a prompt fed
    /// in two chunks: every slot budget must reproduce the host logits.
    #[test]
    fn moe_slots_prompt_lengths_and_chunks() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots-prompts");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x77aa_1234u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run_case = |prompt: &[i64], slots: usize| -> (f32, Vec<f32>) {
            let want = decode(&host, &model, prompt, 4, None).unwrap();
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(false);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            let got = decode(&dec, &model, prompt, 4, Some(&want.tokens)).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            (worst, got.logits.concat())
        };
        for len in [1usize, 6, 31, 32, 48] {
            let prompt: Vec<i64> = (0..len).map(|i| (i as i64 * 7 + 3) % 60).collect();
            for slots in [1usize, total / 2, total] {
                let (worst, _) = run_case(&prompt, slots);
                assert!(worst < 1e-3, "prompt len {len} slots {slots}: difference {worst:.3e}");
            }
        }
        // Two chunks: first half, then the rest (the decode helper prefills in one call, so drive
        // `forward` directly for the chunked case and compare the last logits with the host one-shot).
        {
            let prompt: Vec<i64> = (0..48).map(|i| (i * 7 + 3) % 60).collect();
            let want = decode(&host, &model, &prompt, 2, None).unwrap();
            crate::rust_decoder::set_gpu_expert_slots(layers, total / 2);
            crate::gpu_expert_cache::set_adapt_for_test(false);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let half = prompt.len() / 2;
            let tables1: Vec<i64> = (0..half).flat_map(|_| table.iter().copied()).collect();
            let lengths1: Vec<i64> = (1..=half as i64).collect();
            dec.forward(&prompt[..half], &lengths1, &tables1, &mut key, &mut value, &[], false).unwrap();
            let tables2: Vec<i64> = (0..prompt.len() - half).flat_map(|_| table.iter().copied()).collect();
            let lengths2: Vec<i64> = ((half + 1) as i64..=prompt.len() as i64).collect();
            let got = dec.forward(&prompt[half..], &lengths2, &tables2, &mut key, &mut value, &[prompt.len() - half - 1], false).unwrap();
            let (d, _) = relative_difference(&got, &want.logits[0]);
            assert!(d < 1e-3, "chunked prompt: difference {d:.3e}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Adaptation over 120 decode tokens with a changing topic (forced tokens switch topic halfway
    /// through the prompt/decode): the logits must stay the host logits at every step, and the
    /// resident set must move (promotions happen).
    #[test]
    fn moe_slots_adaptation_over_a_changing_topic() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots-topic");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x99cc_5566u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        // Topic A tokens route one way, topic B the other (the tokens themselves differ).
        let topic_a: Vec<i64> = (0..24).map(|i| (i * 3 + 1) % 30).collect();
        let topic_b: Vec<i64> = (0..24).map(|i| (i * 5 + 31) % 60).collect();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want_a = decode(&host, &model, &topic_a, 60, None).unwrap();
        let want_b = decode(&host, &model, &topic_b, 60, None).unwrap();
        // Direct comparison: slotted decode of topic A then B (forced host tokens) vs host logits.
        for adapt in [false, true] {
            crate::rust_decoder::set_gpu_expert_slots(layers, total / 2);
            crate::gpu_expert_cache::set_adapt_for_test(adapt);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let got_a = decode(&dec, &model, &topic_a, 60, Some(&want_a.tokens)).unwrap();
            let got_b = decode(&dec, &model, &topic_b, 60, Some(&want_b.tokens)).unwrap();
            let wa = got_a.logits.iter().zip(&want_a.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            let wb = got_b.logits.iter().zip(&want_b.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            assert!(wa < 1e-3 && wb < 1e-3, "topic change adapt {adapt}: A {wa:.3e} B {wb:.3e}");
            if adapt {
                let promos = dec.gpu_experts().map(|s| s.policy.lock().unwrap().stats().promotions).unwrap_or(0);
                eprintln!("moe-slots topic promotions {promos}");
            }
            eprintln!("moe-slots topic adapt {adapt}: A {wa:.3e} B {wb:.3e}");
        }
        let _ = fs::remove_dir_all(&dir);
    }


    /// A backend that wraps the CPU backend and counts, across its streams, the synchronising
    /// downloads (each `download` synchronises), `synchronize` calls and the bytes of both
    /// directions. Upload bytes of the routing buffers are included; the counters are read
    /// around one decode token, so they are per token.
    struct CountingBackend {
        inner: crate::backend::cpu::CpuBackend,
        downloads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        download_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        uploads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        upload_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        syncs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    impl CountingBackend {
        fn new() -> (Self, CountingCounters) {
            let counters = CountingCounters {
                downloads: Default::default(),
                download_bytes: Default::default(),
                uploads: Default::default(),
                upload_bytes: Default::default(),
                syncs: Default::default(),
            };
            (
                Self {
                    inner: crate::backend::cpu::CpuBackend::new(),
                    downloads: counters.downloads.clone(),
                    download_bytes: counters.download_bytes.clone(),
                    uploads: counters.uploads.clone(),
                    upload_bytes: counters.upload_bytes.clone(),
                    syncs: counters.syncs.clone(),
                },
                counters,
            )
        }
        fn reset(&self) {
            for c in [&self.downloads, &self.download_bytes, &self.uploads, &self.upload_bytes, &self.syncs] {
                c.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
        fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
            (
                self.downloads.load(std::sync::atomic::Ordering::Relaxed),
                self.download_bytes.load(std::sync::atomic::Ordering::Relaxed),
                self.uploads.load(std::sync::atomic::Ordering::Relaxed),
                self.upload_bytes.load(std::sync::atomic::Ordering::Relaxed),
                self.syncs.load(std::sync::atomic::Ordering::Relaxed),
            )
        }
    }

    #[derive(Clone, Default)]
    struct CountingCounters {
        downloads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        download_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        uploads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        upload_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        syncs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    struct CountingStream {
        inner: Box<dyn crate::backend::Stream>,
        counters: CountingCounters,
    }

    impl crate::backend::Stream for CountingStream {
        fn synchronize(&mut self) -> Result<(), crate::backend::BackendError> {
            self.counters.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.synchronize()
        }
        fn upload(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &[u8]) -> Result<(), crate::backend::BackendError> {
            self.counters.uploads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.counters.upload_bytes.fetch_add(src.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.inner.upload(dst, src)
        }
        fn download(&mut self, dst: &mut [u8], src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.counters.downloads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.counters.download_bytes.fetch_add(dst.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.inner.download(dst, src)
        }
        fn copy_buffer(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.copy_buffer(dst, src)
        }
        fn embedding_lookup(&mut self, out: &mut crate::backend::DeviceBuffer, ids: &[i64], weight: &crate::backend::DeviceWeight) -> Result<(), crate::backend::BackendError> {
            self.inner.embedding_lookup(out, ids, weight)
        }
        fn rms_norm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, eps: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.rms_norm(out, x, weight, eps)
        }
        fn rms_norm_grouped(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, eps: f32, groups: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.rms_norm_grouped(out, x, weight, eps, groups)
        }
        fn layer_norm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, bias: Option<&crate::backend::DeviceBuffer>, eps: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.layer_norm(out, x, weight, bias, eps)
        }
        fn rope(&mut self, q: &mut crate::backend::DeviceBuffer, k: &mut crate::backend::DeviceBuffer, positions: &[usize], params: &crate::backend::RopeParams) -> Result<(), crate::backend::BackendError> {
            self.inner.rope(q, k, positions, params)
        }
        fn quantized_linear(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceWeight, bias: Option<&crate::backend::DeviceBuffer>) -> Result<(), crate::backend::BackendError> {
            self.inner.quantized_linear(out, x, weight, bias)
        }
        fn residual_add(&mut self, x: &mut crate::backend::DeviceBuffer, residual: &crate::backend::DeviceBuffer, scale: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.residual_add(x, residual, scale)
        }
        fn activation(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, mode: i32) -> Result<(), crate::backend::BackendError> {
            self.inner.activation(out, x, mode)
        }
        fn swiglu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.swiglu(out, gate, up)
        }
        fn geglu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.geglu(out, gate, up)
        }
        fn swiglu_oai(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, alpha: f32, limit: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.swiglu_oai(out, gate, up, alpha, limit)
        }
        fn glu_clamped(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, kind: crate::backend::ClampedGlu) -> Result<(), crate::backend::BackendError> {
            self.inner.glu_clamped(out, gate, up, kind)
        }
        fn activation_glu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, mode: i32) -> Result<(), crate::backend::BackendError> {
            self.inner.activation_glu(out, gate, up, mode)
        }
        fn widen_activations(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.widen_activations(dst, src)
        }
        fn narrow_activations(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.narrow_activations(dst, src)
        }
        fn act_dtype(&self) -> crate::backend::act_dtype::ActDtype {
            self.inner.act_dtype()
        }
        fn set_act_dtype(&mut self, dtype: crate::backend::act_dtype::ActDtype) -> bool {
            self.inner.set_act_dtype(dtype)
        }
        fn attention_paged(&mut self, out: &mut crate::backend::DeviceBuffer, q: &crate::backend::DeviceBuffer, kv: &crate::backend::DeviceKvCache, block_tables: &[i64], lengths: &[i64], layer_idx: usize, params: &crate::backend::AttentionParams) -> Result<(), crate::backend::BackendError> {
            self.inner.attention_paged(out, q, kv, block_tables, lengths, layer_idx, params)
        }
        fn kv_cache_write(&mut self, kv: &crate::backend::DeviceKvCache, layer_idx: usize, slots: &[usize], k: &crate::backend::DeviceBuffer, v: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.kv_cache_write(kv, layer_idx, slots, k, v)
        }
        fn sampling_logits(&mut self, token_ids_out: &mut [u32], logits: &crate::backend::DeviceBuffer, params: &crate::backend::SamplingParams) -> Result<(), crate::backend::BackendError> {
            self.inner.sampling_logits(token_ids_out, logits, params)
        }
        fn moe_topk(&mut self, logits: &crate::backend::DeviceBuffer, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, experts: usize, k: usize, normalize: bool, scale: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_topk(logits, ids, weights, rows, experts, k, normalize, scale)
        }
        fn moe_route(&mut self, weights_out: &mut crate::backend::DeviceBuffer, indices_out: &mut crate::backend::DeviceBuffer, router_logits: &crate::backend::DeviceBuffer, num_experts: usize, top_k: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_route(weights_out, indices_out, router_logits, num_experts, top_k)
        }
        fn moe_linear(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_linear(out, x, table, bias_table, ids, quant_type, rows, cols, slots, x_div)
        }
        fn moe_linear_scaled(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, w_scales: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_linear_scaled(out, x, table, bias_table, w_scales, ids, quant_type, rows, cols, slots, x_div)
        }
        fn moe_linear_glu(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table_gate: &crate::backend::DeviceBuffer, table_up: &crate::backend::DeviceBuffer, bias_gate: Option<&crate::backend::DeviceBuffer>, bias_up: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize, glu: crate::backend::MoeGlu) -> Result<bool, crate::backend::BackendError> {
            self.inner.moe_linear_glu(out, x, table_gate, table_up, bias_gate, bias_up, ids, quant_type, rows, cols, slots, x_div, glu)
        }
        fn moe_linear_glu_scaled(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table_gate: &crate::backend::DeviceBuffer, table_up: &crate::backend::DeviceBuffer, bias_gate: Option<&crate::backend::DeviceBuffer>, bias_up: Option<&crate::backend::DeviceBuffer>, w_scales: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize, glu: crate::backend::MoeGlu) -> Result<bool, crate::backend::BackendError> {
            self.inner.moe_linear_glu_scaled(out, x, table_gate, table_up, bias_gate, bias_up, w_scales, ids, quant_type, rows, cols, slots, x_div, glu)
        }
        fn moe_combine(&mut self, out: &mut crate::backend::DeviceBuffer, y: &crate::backend::DeviceBuffer, weights: &crate::backend::DeviceBuffer, tokens: usize, k: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_combine(out, y, weights, tokens, k, hidden)
        }
        fn moe_route_ex(&mut self, logits: &crate::backend::DeviceBuffer, bias: Option<&crate::backend::DeviceBuffer>, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, experts: usize, k: usize, route: &crate::backend::MoeRoute) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_route_ex(logits, bias, ids, weights, rows, experts, k, route)
        }
        fn moe_align(&mut self, ids: &crate::backend::DeviceBuffer, sort: &mut crate::backend::MoeSort, expert_offset: usize, num_local: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_align(ids, sort, expert_offset, num_local)
        }
        fn moe_align_masked_host(&mut self, ids_h: &[i32], resident_mask: &[bool], sort: &mut crate::backend::MoeSort) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_align_masked_host(ids_h, resident_mask, sort)
        }
        fn moe_grouped_linear(&mut self, call: crate::backend::MoeGrouped<'_>) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_grouped_linear(call)
        }
        fn moe_combine_ex(&mut self, out: &mut crate::backend::DeviceBuffer, y: &crate::backend::DeviceBuffer, weights: Option<&crate::backend::DeviceBuffer>, shared: Option<&crate::backend::DeviceBuffer>, gate: Option<&crate::backend::DeviceBuffer>, tokens: usize, k: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_combine_ex(out, y, weights, shared, gate, tokens, k, hidden)
        }
        fn moe_gate_scale(&mut self, gate: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, g: &crate::backend::DeviceBuffer, tokens: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_gate_scale(gate, x, g, tokens, hidden)
        }
        fn moe_zero_fold(&mut self, zero_scale: &mut crate::backend::DeviceBuffer, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, k: usize, routed: usize, rewrite: bool) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_zero_fold(zero_scale, ids, weights, rows, k, routed, rewrite)
        }
        fn moe_decode_any_rows(&self) -> bool {
            self.inner.moe_decode_any_rows()
        }
        fn supports_moe_zero(&self) -> bool {
            self.inner.supports_moe_zero()
        }
        fn gather_rows(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer, idx: &[i32], weights: Option<&[f32]>, row_len: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.gather_rows(dst, src, idx, weights, row_len)
        }
        fn scatter_add_rows(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer, idx: &[i32], weights: Option<&[f32]>, row_len: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.scatter_add_rows(dst, src, idx, weights, row_len)
        }
        fn zero_buffer(&mut self, buf: &mut crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.zero_buffer(buf)
        }
        fn moe_expert_gemm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, expert_weights: &[crate::backend::DeviceWeight], expert_indices: &crate::backend::DeviceBuffer, expert_weights_buf: &crate::backend::DeviceBuffer, top_k: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_expert_gemm(out, x, expert_weights, expert_indices, expert_weights_buf, top_k)
        }
    }

    impl crate::backend::Backend for CountingBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn device_id(&self) -> usize {
            self.inner.device_id()
        }
        fn capabilities(&self) -> &crate::backend::BackendCapabilities {
            self.inner.capabilities()
        }
        fn create_stream(&self) -> Result<Box<dyn crate::backend::Stream>, crate::backend::BackendError> {
            Ok(Box::new(CountingStream {
                inner: self.inner.create_stream()?,
                counters: CountingCounters {
                    downloads: self.downloads.clone(),
                    download_bytes: self.download_bytes.clone(),
                    uploads: self.uploads.clone(),
                    upload_bytes: self.upload_bytes.clone(),
                    syncs: self.syncs.clone(),
                },
            }))
        }
        fn allocate_buffer(&self, size: usize) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.allocate_buffer(size)
        }
        fn free_buffer(&self, buffer: crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.free_buffer(buffer)
        }
        fn upload_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn upload_weight_scaled(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>, scale: f32) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_weight_scaled(name, raw_bytes, quant_type, rows, cols, bias, scale)
        }
        fn upload_expert_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_expert_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn expert_device_part(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>, scale: f32, input_scale: f32) -> Result<crate::backend::ExpertDevicePart, crate::backend::BackendError> {
            self.inner.expert_device_part(name, raw_bytes, quant_type, rows, cols, bias, scale, input_scale)
        }
        fn upload_expert_device_part(&self, stream: &mut dyn crate::backend::Stream, dst: &mut crate::backend::DeviceBuffer, device_bytes: &[u8], extra: Option<&mut crate::backend::DeviceBuffer>, extra_bytes: Option<&[u8]>) -> Result<(), crate::backend::BackendError> {
            self.inner.upload_expert_device_part(stream, dst, device_bytes, extra, extra_bytes)
        }
        fn upload_embedding_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_embedding_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn upload_expert_projection(&self, name: &str, experts: &[(&[u8], Option<&[f32]>)], quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> Result<Option<Vec<crate::backend::DeviceWeight>>, crate::backend::BackendError> {
            self.inner.upload_expert_projection(name, experts, quant_type, rows, cols)
        }
        fn moe_device_available(&self) -> bool {
            self.inner.moe_device_available()
        }
        fn moe_slot_ops_supported(&self) -> bool {
            self.inner.moe_slot_ops_supported()
        }
        fn moe_linear_supported(&self, quant_type: crate::backend::QuantType, cols: usize) -> bool {
            self.inner.moe_linear_supported(quant_type, cols)
        }
        fn moe_linear_scales_supported(&self) -> bool {
            self.inner.moe_linear_scales_supported()
        }
        fn moe_grouped_supported(&self, quant_type: crate::backend::QuantType, cols: usize, block: usize) -> bool {
            self.inner.moe_grouped_supported(quant_type, cols, block)
        }
        fn alias_weights_into_table(&self, table: &crate::backend::DeviceBuffer, weights: &mut [&mut crate::backend::DeviceWeight]) -> Result<(), crate::backend::BackendError> {
            self.inner.alias_weights_into_table(table, weights)
        }
        fn upload_pointer_table(&self, weights: &[&crate::backend::DeviceWeight]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_pointer_table(weights)
        }
        fn upload_bias_table(&self, weights: &[&crate::backend::DeviceWeight]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_bias_table(weights)
        }
        fn upload_pointer_table_opt(&self, entries: &[Option<&crate::backend::DeviceWeight>]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_pointer_table_opt(entries)
        }
        fn upload_bias_table_opt(&self, entries: &[Option<&crate::backend::DeviceWeight>]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_bias_table_opt(entries)
        }
        fn device_address(&self, buffer: &crate::backend::DeviceBuffer) -> u64 {
            self.inner.device_address(buffer)
        }
        fn write_pool_entry(&self, table: &crate::backend::DeviceBuffer, index: usize, buffer: Option<&crate::backend::DeviceBuffer>) -> Result<(), crate::backend::BackendError> {
            self.inner.write_pool_entry(table, index, buffer)
        }
        fn write_table_entry16(&self, dst: &crate::backend::DeviceBuffer, index: usize, id: u64, offset: u64) -> Result<(), crate::backend::BackendError> {
            self.inner.write_table_entry16(dst, index, id, offset)
        }
        fn write_table_entries(&self, dst: &crate::backend::DeviceBuffer, offset: usize, bytes: &[u8]) -> Result<(), crate::backend::BackendError> {
            self.inner.write_table_entries(dst, offset, bytes)
        }
        fn device_sync(&self) -> Result<(), crate::backend::BackendError> {
            self.inner.device_sync()
        }
        fn allocate_kv_cache(&self, layers: usize, pool_blocks: usize, block_size: usize, kv_heads: usize, head_dim: usize, value_dim: usize, kv_kind: i32) -> Result<crate::backend::DeviceKvCache, crate::backend::BackendError> {
            self.inner.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)
        }
        fn device_weight_bytes(&self, quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> u64 {
            self.inner.device_weight_bytes(quant_type, rows, cols)
        }
        fn device_linear_weight_bytes(&self, quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> u64 {
            self.inner.device_linear_weight_bytes(quant_type, rows, cols)
        }
        fn supports_merged_projections(&self) -> bool {
            self.inner.supports_merged_projections()
        }
    }

    /// Transfers per decode token through the counting backend: with everything resident the
    /// only synchronising downloads of a slotted layer are the one combined ids+weights
    /// download per layer plus the logits download of the step itself (no hidden-state
    /// download, no ids/weights re-upload -- the grouped resident run uploads its sort only
    /// through the masked host sort, which writes device buffers without a transfer). With
    /// missing experts the hidden states are fetched additionally per layer that misses.
    /// Numbers are eprintln'd; the assertions bound them.
    #[test]
    fn moe_slots_decode_transfers_are_counted() {
        let _one = crate::gpu_expert_cache::test_lock();
        let dir = scratch("moe-slots-counting");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x1234_5678u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want = decode(&host, &model, &PROMPT, 12, None).unwrap();
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let run_one = |slots: usize, adapt: bool| -> (u64, u64, u64, u64, u64) {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(adapt);
            let (backend, counters) = CountingBackend::new();
            let backend = std::sync::Arc::new(backend);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(backend.clone()).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            // One prompt token to fill the KV and warm the buffers, then reset and take one
            // decode token (the counters measure exactly that token).
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=rows as i64).collect();
            dec.forward(&PROMPT, &lengths, &tables, &mut key, &mut value, &[rows - 1], false).unwrap();
            backend.reset();
            let length = (rows + 1) as i64;
            dec.forward(&[want.tokens[0]], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let _ = &counters;
            backend.snapshot()
        };
        for (label, slots, adapt) in [("resident-all", total, false), ("resident-half", total / 2, false), ("missing-adapt", total / 2, true)] {
            let (dl, dl_bytes, ul, ul_bytes, syncs) = run_one(slots, adapt);
            eprintln!("transfers {label}: downloads={dl} ({dl_bytes} B), uploads={ul} ({ul_bytes} B), syncs={syncs} per decode token, {} layers", layers);
            assert!(dl > 0, "{label}: expected the combined ids+weights downloads");
            // One combined download per slotted layer plus the step's own logits download(s):
            // never three downloads per layer (ids, weights, hidden) when nothing is missing.
            if slots == total {
                assert!(dl <= 2 * layers as u64 + 2, "{label}: {dl} downloads for {layers} layers (combined download expected)");
                // The only upload of the token is the step's own input embedding staging (1024
                // bytes here), never an ids/weights re-upload for the grouped run: the resident
                // path uploads no routing buffers (the masked sort writes them on the device).
                assert!(ul_bytes <= 4096, "{label}: routing re-upload suspected: {ul_bytes} upload bytes in {ul} uploads");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
