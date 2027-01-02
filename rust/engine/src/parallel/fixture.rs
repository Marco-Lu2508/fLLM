//! Tiny random GGUF models for the parallel self-test: a writer for the file format and recipes for Llama-, Qwen-, Gemma- and
//! MoE-style networks in any weight format. The weights are random; what matters is that the single-device and the multi-rank
//! runs read exactly the same bytes.
use crate::cpu_selftest::{random_weights, Lcg};
use std::path::Path;

pub enum Meta {
    U32(u32),
    F32(f32),
    Str(String),
    Bool(bool),
    Bools(Vec<bool>),
}

pub struct TensorOut {
    pub name: String,
    /// GGUF order: `[columns, rows]` or `[columns, rows, experts]`.
    pub dims: Vec<u64>,
    pub type_id: u32,
    pub data: Vec<u8>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub fn gguf_bytes(meta: &[(String, Meta)], tensors: &[TensorOut]) -> Vec<u8> {
    const ALIGN: usize = 32;
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        put_str(&mut out, key);
        match value {
            Meta::U32(v) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Meta::F32(v) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Meta::Bool(v) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*v));
            }
            Meta::Str(v) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                put_str(&mut out, v);
            }
            Meta::Bools(values) => {
                // GGUF array of booleans: type 9 (array), element type 7 (bool), count, then the bytes
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&7u32.to_le_bytes());
                out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for v in values {
                    out.push(u8::from(*v));
                }
            }
        }
    }
    let mut offset = 0usize;
    let mut offsets = Vec::new();
    for t in tensors {
        offset = offset.next_multiple_of(ALIGN);
        offsets.push(offset);
        offset += t.data.len();
        put_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.type_id.to_le_bytes());
        out.extend_from_slice(&(*offsets.last().unwrap_or(&0) as u64).to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(ALIGN), 0);
    let base = out.len();
    for (t, at) in tensors.iter().zip(&offsets) {
        out.resize(base + at, 0);
        out.extend_from_slice(&t.data);
    }
    out
}

/// Weight formats of the groups of tensors of a model.
#[derive(Clone, Copy, Debug)]
pub struct Formats {
    pub attn: u32,
    pub ffn: u32,
    pub expert: u32,
    pub embed: u32,
    pub head: u32,
}

#[derive(Clone, Debug)]
pub struct MoeShape {
    pub experts: usize,
    pub used: usize,
    pub expert_ff: usize,
    /// Width of the always-active shared expert, if any.
    pub shared_ff: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct TinySpec {
    pub name: &'static str,
    pub arch: &'static str,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub vocab: usize,
    pub formats: Formats,
    pub moe: Option<MoeShape>,
    pub qk_norm: bool,
    pub qkv_bias: bool,
    /// Gemma-2 style: post-attention / post-FFN norms, sliding window, soft-capping, tied embeddings.
    pub gemma: bool,
    pub seed: u64,
    /// MLA (DeepSeek-style latent attention): `(q_lora, kv_lora, nope, rope, value)`; the value width is the latent one.
    pub mla: Option<(usize, usize, usize, usize, usize)>,
    /// Short-convolution layers (LFM2 style) on the listed layers.
    pub shortconv: Vec<bool>,
    /// BitNet sub-norms over the attention output and the gated activation.
    pub sub_norms: bool,
    /// Value experts (MoVA style): `(count, used)`.
    pub value_experts: Option<(usize, usize)>,
    /// Joined query/key norm over all heads (OLMo-2 style) instead of the per-head one.
    pub qk_norm_full: bool,
    /// Latent MoE: the experts work on this latent width instead of the hidden width.
    pub latent_moe: Option<usize>,
}

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const Q6_K: u32 = 14;
pub const NVFP4: u32 = 40;
pub const Q4Z32: u32 = 0x8000_0010;
pub const Q4Z128: u32 = 0x8000_0012;
pub const Q4ZP128: u32 = 0x8000_0016;

const DENSE: (usize, usize, usize, usize, usize) = (4, 256, 2048, 512, 16);

fn base(name: &'static str, arch: &'static str, formats: Formats, seed: u64) -> TinySpec {
    let (layers, hidden, ff, vocab, heads) = DENSE;
    TinySpec { name, arch, layers, hidden, heads, kv_heads: 4, head_dim: 128, ff, vocab, formats, moe: None, qk_norm: false, qkv_bias: false, gemma: false, seed, mla: None, shortconv: Vec::new(), sub_norms: false, value_experts: None, qk_norm_full: false, latent_moe: None }
}

impl TinySpec {
    /// Names of the recipes `named` knows.
    pub const CASES: &'static [&'static str] =
        &["llama-q4k", "qwen3-q8", "qwen2-q4z", "gemma2-f32", "llama-nvfp4", "llama-q4zp", "moe-q4k", "moe-shared-f32", "llama-f16", "deepseek-mla-f32", "deepseek-mla-q8", "deepseek-mla-dense-f32", "lfm2-shortconv-f32", "bitnet-subnorm-f32", "mova-values-f32", "olmo2-qkfull-f32", "nemotron-latent-f32"];

    pub fn named(name: &str) -> Option<TinySpec> {
        let all = |f: u32| Formats { attn: f, ffn: f, expert: f, embed: F32, head: F32 };
        Some(match name {
            "llama-q4k" => base("llama-q4k", "llama", all(Q4_K), 11),
            "qwen3-q8" => TinySpec { qk_norm: true, formats: Formats { embed: Q8_0, head: Q8_0, ..all(Q8_0) }, ..base("qwen3-q8", "qwen3", all(Q8_0), 12) },
            "qwen2-q4z" => TinySpec { qkv_bias: true, formats: Formats { head: F16, ..all(Q4Z128) }, ..base("qwen2-q4z", "qwen2", all(Q4Z128), 13) },
            "gemma2-f32" => TinySpec { gemma: true, formats: Formats { embed: F16, ..all(F32) }, ..base("gemma2-f32", "gemma2", all(F32), 14) },
            "llama-nvfp4" => base("llama-nvfp4", "llama", Formats { attn: NVFP4, ffn: NVFP4, expert: NVFP4, embed: F32, head: Q6_K }, 15),
            "llama-q4zp" => base("llama-q4zp", "llama", Formats { attn: Q4ZP128, ffn: Q4Z32, expert: Q4Z32, embed: F32, head: F32 }, 16),
            "llama-f16" => base("llama-f16", "llama", all(F16), 17),
            "moe-q4k" => TinySpec {
                layers: 4,
                moe: Some(MoeShape { experts: 8, used: 2, expert_ff: 1024, shared_ff: None }),
                qk_norm: true,
                ..base("moe-q4k", "qwen3moe", Formats { attn: Q4_K, ffn: Q4_K, expert: Q4_K, embed: F32, head: F32 }, 18)
            },
            "moe-shared-f32" => TinySpec {
                layers: 4,
                moe: Some(MoeShape { experts: 8, used: 3, expert_ff: 512, shared_ff: Some(512) }),
                qkv_bias: true,
                ..base("moe-shared-f32", "qwen2moe", Formats { attn: Q8_0, ffn: Q8_0, expert: F32, embed: F32, head: F32 }, 19)
            },
            // MLA under tensor parallelism: replicated latent KV, head-wise up projections cut over the ranks.
            // q_lora 128, kv_lora 256, nope 64, rope 64 (head_dim 128), value 64. MoE experts with a shared one.
            "deepseek-mla-f32" => TinySpec {
                arch: "deepseek2",
                heads: 16,
                kv_heads: 16,
                head_dim: 128,
                mla: Some((128, 256, 64, 64, 64)),
                moe: Some(MoeShape { experts: 8, used: 2, expert_ff: 1024, shared_ff: Some(1024) }),
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ff: 2048,
                ..base("deepseek-mla-f32", "deepseek2", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 20)
            },
            "deepseek-mla-q8" => TinySpec {
                arch: "deepseek2",
                heads: 16,
                kv_heads: 16,
                head_dim: 128,
                mla: Some((128, 256, 64, 64, 64)),
                moe: Some(MoeShape { experts: 8, used: 2, expert_ff: 1024, shared_ff: None }),
                formats: Formats { attn: Q8_0, ffn: Q8_0, expert: Q8_0, embed: F32, head: F32 },
                ff: 2048,
                ..base("deepseek-mla-q8", "deepseek2", Formats { attn: Q8_0, ffn: Q8_0, expert: Q8_0, embed: F32, head: F32 }, 21)
            },
            // dense MLA (no experts): isolates the attention branch under attention data parallelism
            "deepseek-mla-dense-f32" => TinySpec {
                arch: "deepseek2",
                heads: 16,
                kv_heads: 16,
                head_dim: 128,
                mla: Some((128, 256, 64, 64, 64)),
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ff: 2048,
                ..base("deepseek-mla-dense-f32", "deepseek2", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 27)
            },
            // LFM2 short convolution on every other layer (kernel 4)
            "lfm2-shortconv-f32" => TinySpec {
                arch: "lfm2",
                shortconv: vec![true, false, true, false],
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ..base("lfm2-shortconv-f32", "lfm2", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 22)
            },
            "bitnet-subnorm-f32" => TinySpec {
                sub_norms: true,
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ..base("bitnet-subnorm-f32", "llama", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 23)
            },
            "mova-values-f32" => TinySpec {
                value_experts: Some((4, 2)),
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ..base("mova-values-f32", "llama", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 24)
            },
            "olmo2-qkfull-f32" => TinySpec {
                qk_norm_full: true,
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ..base("olmo2-qkfull-f32", "olmo2", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 25)
            },
            // Nemotron-H style latent MoE: experts work on a 128-wide latent projection
            "nemotron-latent-f32" => TinySpec {
                arch: "nemotron_h_moe",
                latent_moe: Some(128),
                moe: Some(MoeShape { experts: 8, used: 2, expert_ff: 512, shared_ff: None }),
                formats: Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 },
                ff: 2048,
                ..base("nemotron-latent-f32", "nemotron_h_moe", Formats { attn: F32, ffn: F32, expert: F32, embed: F32, head: F32 }, 26)
            },
            _ => return None,
        })
    }

    fn matrix(&self, kind: u32, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
        match kind {
            F32 | F16 | 30 => {
                let amplitude = 1.7 / (cols as f32).sqrt();
                let mut out = Vec::with_capacity(rows * cols * 4);
                for _ in 0..rows * cols {
                    let v = rng.unit() * amplitude;
                    match kind {
                        F32 => out.extend_from_slice(&v.to_le_bytes()),
                        F16 => out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes()),
                        _ => out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes()),
                    }
                }
                out
            }
            _ => {
                let mut bytes = random_weights(kind, rows, cols, rng);
                if fllm_gguf_probe::q4zp_group(kind).is_some() {
                    // permutations inside blocks of 256 columns, so that every tensor-parallel cut is legal
                    let at = bytes.len() - cols * 4;
                    let chunk = 256.min(cols);
                    for c0 in (0..cols).step_by(chunk) {
                        let mut perm: Vec<u32> = (0..chunk).map(|i| (c0 + i) as u32).collect();
                        for i in (1..chunk).rev() {
                            perm.swap(i, (rng.next() as usize) % (i + 1));
                        }
                        for (i, p) in perm.iter().enumerate() {
                            bytes[at + (c0 + i) * 4..at + (c0 + i) * 4 + 4].copy_from_slice(&p.to_le_bytes());
                        }
                    }
                }
                bytes
            }
        }
    }

    fn vector(&self, n: usize, rng: &mut Lcg, around: f32) -> Vec<u8> {
        (0..n).flat_map(|_| (around + 0.1 * rng.unit()).to_le_bytes()).collect()
    }

    pub fn tensors(&self) -> Vec<TensorOut> {
        let mut rng = Lcg(self.seed);
        let mut out: Vec<TensorOut> = Vec::new();
        let (h, dk) = (self.hidden, self.head_dim);
        let f = self.formats;
        let push = |out: &mut Vec<TensorOut>, name: String, dims: Vec<u64>, type_id: u32, data: Vec<u8>| out.push(TensorOut { name, dims, type_id, data });
        let mat = |s: &Self, out: &mut Vec<TensorOut>, name: String, kind: u32, rows: usize, cols: usize, rng: &mut Lcg| {
            let data = s.matrix(kind, rows, cols, rng);
            push(out, name, vec![cols as u64, rows as u64], kind, data);
        };
        mat(self, &mut out, "token_embd.weight".into(), f.embed, self.vocab, h, &mut rng);
        let norm = self.vector(h, &mut rng, 1.0);
        push(&mut out, "output_norm.weight".into(), vec![h as u64], F32, norm);
        if !self.gemma {
            mat(self, &mut out, "output.weight".into(), f.head, self.vocab, h, &mut rng);
        }
        for l in 0..self.layers {
            let p = format!("blk.{l}");
            let v = self.vector(h, &mut rng, 1.0);
            push(&mut out, format!("{p}.attn_norm.weight"), vec![h as u64], F32, v);
            // MLA layers carry the latent projections instead of q/k/v
            if let Some((q_lora, kv_lora, nope, rope, value)) = self.mla {
                let dk_mla = nope + rope;
                mat(self, &mut out, format!("{p}.attn_q_a.weight"), f.attn, q_lora, h, &mut rng);
                let v = self.vector(q_lora, &mut rng, 1.0);
                push(&mut out, format!("{p}.attn_q_a_norm.weight"), vec![q_lora as u64], F32, v);
                mat(self, &mut out, format!("{p}.attn_q_b.weight"), f.attn, self.heads * dk_mla, q_lora, &mut rng);
                mat(self, &mut out, format!("{p}.attn_kv_a_mqa.weight"), f.attn, kv_lora + rope, h, &mut rng);
                let v = self.vector(kv_lora, &mut rng, 1.0);
                push(&mut out, format!("{p}.attn_kv_a_norm.weight"), vec![kv_lora as u64], F32, v);
                mat(self, &mut out, format!("{p}.attn_kv_b.weight"), f.attn, self.heads * (nope + value), kv_lora, &mut rng);
                mat(self, &mut out, format!("{p}.attn_output.weight"), f.attn, h, self.heads * value, &mut rng);
            } else if self.shortconv.get(l).copied().unwrap_or(false) && self.arch == "lfm2" {
                // LFM2 short convolution: the `3 * hidden` input projection, the depthwise kernel and its bias
                mat(self, &mut out, format!("{p}.shortconv_in.weight"), f.attn, 3 * h, h, &mut rng);
                let kernel = 4usize;
                let conv: Vec<u8> = (0..h * kernel).flat_map(|_| (0.2 * rng.unit()).to_le_bytes()).collect();
                push(&mut out, format!("{p}.shortconv_conv.weight"), vec![kernel as u64, h as u64], F32, conv);
                let bias: Vec<u8> = (0..h).flat_map(|_| (0.1 * rng.unit()).to_le_bytes()).collect();
                push(&mut out, format!("{p}.shortconv_conv.bias"), vec![h as u64], F32, bias);
                mat(self, &mut out, format!("{p}.shortconv_out.weight"), f.attn, h, h, &mut rng);
            } else {
                mat(self, &mut out, format!("{p}.attn_q.weight"), f.attn, self.heads * dk, h, &mut rng);
                mat(self, &mut out, format!("{p}.attn_k.weight"), f.attn, self.kv_heads * dk, h, &mut rng);
                mat(self, &mut out, format!("{p}.attn_v.weight"), f.attn, self.kv_heads * dk, h, &mut rng);
                mat(self, &mut out, format!("{p}.attn_output.weight"), f.attn, h, self.heads * dk, &mut rng);
            }
            if self.qkv_bias && self.mla.is_none() {
                for (n, rows) in [("attn_q", self.heads * dk), ("attn_k", self.kv_heads * dk), ("attn_v", self.kv_heads * dk)] {
                    let bias: Vec<u8> = (0..rows).flat_map(|_| (0.3 * rng.unit()).to_le_bytes()).collect();
                    push(&mut out, format!("{p}.{n}.bias"), vec![rows as u64], F32, bias);
                }
            }
            if self.qk_norm {
                for n in ["attn_q_norm", "attn_k_norm"] {
                    let v = self.vector(dk, &mut rng, 1.0);
                    push(&mut out, format!("{p}.{n}.weight"), vec![dk as u64], F32, v);
                }
            }
            if self.qk_norm_full {
                // joined norm over the whole projected vector: one weight per query/key value
                let v = self.vector(self.heads * dk, &mut rng, 1.0);
                push(&mut out, format!("{p}.attn_q_norm.weight"), vec![(self.heads * dk) as u64], F32, v);
                let v = self.vector(self.kv_heads * dk, &mut rng, 1.0);
                push(&mut out, format!("{p}.attn_k_norm.weight"), vec![(self.kv_heads * dk) as u64], F32, v);
            }
            if self.sub_norms {
                let v = self.vector(self.heads * dk, &mut rng, 1.0);
                push(&mut out, format!("{p}.attn_sub_norm.weight"), vec![(self.heads * dk) as u64], F32, v);
                let v = self.vector(self.ff, &mut rng, 1.0);
                push(&mut out, format!("{p}.ffn_sub_norm.weight"), vec![self.ff as u64], F32, v);
            }
            if let Some((count, _used)) = self.value_experts {
                // MoVA values: the router and one projection per value expert (`attn_v_gate`, `attn_v_exps`)
                mat(self, &mut out, format!("{p}.attn_v_gate.weight"), F32, count, h, &mut rng);
                let vr = self.kv_heads * dk;
                let data = self.matrix(f.attn, vr * count, h, &mut rng);
                push(&mut out, format!("{p}.attn_v_exps.weight"), vec![h as u64, vr as u64, count as u64], f.attn, data);
            }
            let v = self.vector(h, &mut rng, 1.0);
            push(&mut out, format!("{p}.ffn_norm.weight"), vec![h as u64], F32, v);
            if self.gemma {
                for n in ["post_attention_norm", "post_ffw_norm"] {
                    let v = self.vector(h, &mut rng, 1.0);
                    push(&mut out, format!("{p}.{n}.weight"), vec![h as u64], F32, v);
                }
            }
            match &self.moe {
                None => {
                    mat(self, &mut out, format!("{p}.ffn_gate.weight"), f.ffn, self.ff, h, &mut rng);
                    mat(self, &mut out, format!("{p}.ffn_up.weight"), f.ffn, self.ff, h, &mut rng);
                    mat(self, &mut out, format!("{p}.ffn_down.weight"), f.ffn, h, self.ff, &mut rng);
                }
                Some(m) => {
                    mat(self, &mut out, format!("{p}.ffn_gate_inp.weight"), F32, m.experts, h, &mut rng);
                    if let Some(latent) = self.latent_moe {
                        // latent MoE: experts work on the latent projection, the pair around them stays replicated
                        mat(self, &mut out, format!("{p}.ffn_latent_down.weight"), f.ffn, latent, h, &mut rng);
                        mat(self, &mut out, format!("{p}.ffn_latent_up.weight"), f.ffn, h, latent, &mut rng);
                        for (n, rows, cols) in [("gate", m.expert_ff, latent), ("up", m.expert_ff, latent), ("down", latent, m.expert_ff)] {
                            let data = self.matrix(f.expert, rows * m.experts, cols, &mut rng);
                            push(&mut out, format!("{p}.ffn_{n}_exps.weight"), vec![cols as u64, rows as u64, m.experts as u64], f.expert, data);
                        }
                    } else {
                        for (n, rows, cols) in [("gate", m.expert_ff, h), ("up", m.expert_ff, h), ("down", h, m.expert_ff)] {
                            let data = self.matrix(f.expert, rows * m.experts, cols, &mut rng);
                            push(&mut out, format!("{p}.ffn_{n}_exps.weight"), vec![cols as u64, rows as u64, m.experts as u64], f.expert, data);
                        }
                    }
                    if let Some(sf) = m.shared_ff {
                        mat(self, &mut out, format!("{p}.ffn_gate_shexp.weight"), f.ffn, sf, h, &mut rng);
                        mat(self, &mut out, format!("{p}.ffn_up_shexp.weight"), f.ffn, sf, h, &mut rng);
                        mat(self, &mut out, format!("{p}.ffn_down_shexp.weight"), f.ffn, h, sf, &mut rng);
                        let g: Vec<u8> = (0..h).flat_map(|_| (0.2 * rng.unit()).to_le_bytes()).collect();
                        push(&mut out, format!("{p}.ffn_gate_inp_shexp.weight"), vec![h as u64], F32, g);
                    }
                }
            }
        }
        out
    }

    pub fn metadata(&self) -> Vec<(String, Meta)> {
        let a = self.arch;
        // MLA models rotate only the rope part of the head (the rest is the nope content part)
        let rope_dims = self.mla.map_or(self.head_dim, |m| m.3);
        let mut m: Vec<(String, Meta)> = vec![
            ("general.architecture".into(), Meta::Str(a.into())),
            (format!("{a}.embedding_length"), Meta::U32(self.hidden as u32)),
            (format!("{a}.block_count"), Meta::U32(self.layers as u32)),
            (format!("{a}.attention.head_count"), Meta::U32(self.heads as u32)),
            (format!("{a}.attention.head_count_kv"), Meta::U32(self.kv_heads as u32)),
            (format!("{a}.attention.key_length"), Meta::U32(self.head_dim as u32)),
            (format!("{a}.attention.value_length"), Meta::U32(self.head_dim as u32)),
            (format!("{a}.feed_forward_length"), Meta::U32(self.ff as u32)),
            (format!("{a}.context_length"), Meta::U32(256)),
            (format!("{a}.attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
            (format!("{a}.rope.freq_base"), Meta::F32(10_000.0)),
            (format!("{a}.rope.dimension_count"), Meta::U32(rope_dims as u32)),
        ];
        if let Some(moe) = &self.moe {
            m.push((format!("{a}.expert_count"), Meta::U32(moe.experts as u32)));
            m.push((format!("{a}.expert_used_count"), Meta::U32(moe.used as u32)));
            m.push((format!("{a}.expert_feed_forward_length"), Meta::U32(moe.expert_ff as u32)));
            m.push((format!("{a}.expert_weights_norm"), Meta::Bool(true)));
        }
        if self.gemma {
            m.push((format!("{a}.attention.sliding_window"), Meta::U32(8)));
            m.push((format!("{a}.final_logit_softcapping"), Meta::F32(30.0)));
            m.push((format!("{a}.attn_logit_softcapping"), Meta::F32(50.0)));
        }
        if let Some((_q_lora, kv_lora, nope, rope, value)) = self.mla {
            m.push((format!("{a}.attention.kv_lora_rank"), Meta::U32(kv_lora as u32)));
            m.push((format!("{a}.attention.q_lora_rank"), Meta::U32(self.mla.map(|x| x.0).unwrap_or(0) as u32)));
            m.push((format!("{a}.attention.value_length_mla"), Meta::U32(value as u32)));
            // the key width and the rotary part: key_length is the full head width, rope.dimension_count the rotary part
            let _ = (nope, rope);
        }
        if !self.shortconv.is_empty() {
            m.push((format!("{a}.shortconv.kernel"), Meta::U32(4)));
            m.push((format!("{a}.shortconv.layer_flags"), Meta::Bools(self.shortconv.clone())));
        }
        if let Some((count, used)) = self.value_experts {
            m.push((format!("{a}.attention.value_expert_count"), Meta::U32(count as u32)));
            m.push((format!("{a}.attention.value_expert_used_count"), Meta::U32(used as u32)));
        }
        if let Some(latent) = self.latent_moe {
            m.push((format!("{a}.moe_latent_size"), Meta::U32(latent as u32)));
        }
        m
    }

    pub fn write(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, gguf_bytes(&self.metadata(), &self.tensors())).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }
}

/// A unique scratch path for a fixture file.
pub fn scratch_path(tag: &str) -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("fllm-parallel-{}-{n}-{tag}.gguf", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_recipe_writes_a_gguf_that_loads() {
        for name in TinySpec::CASES {
            let spec = TinySpec::named(name).unwrap_or_else(|| panic!("{name}"));
            let path = scratch_path(name);
            spec.write(&path).unwrap();
            let model = crate::model::GgufModel::load(path.to_str().unwrap(), 64, 2, 1);
            let _ = std::fs::remove_file(&path);
            let model = model.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(model.layer_count(), spec.layers, "{name}");
            assert_eq!(model.heads(), spec.heads, "{name}");
        }
    }
}
