//! Span heads, classifier, count prediction and the count-aware query
//! embeddings (CountLSTM / CountLSTMv2), mirroring `gliner2/layers.py`.
//! All small MLPs are Sequential(Linear, ReLU, Linear) with dropout 0 at
//! inference, so a two-Linear pair with a ReLU between them is exact.
use crate::compute::{Linear, Tensor};
use std::collections::HashMap;

type Store = HashMap<String, fllm_checkpoint::safetensors::Tensor>;

pub(crate) fn f32_tensor(store: &Store, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let t = store.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let got: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    if got != shape {
        return Err(format!("tensor {name} has shape {got:?}, expected {shape:?}"));
    }
    let v = crate::image_gen::loader::tensor_to_f32(t)?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(format!("non-finite weights: {name}"));
    }
    Ok(v)
}

/// Weight storage of extraction projections: `f32` (default, exact) or
/// `bf16` (`FLLM_EXTRACT_WEIGHTS=bf16`), chosen once per process. BF16 halves
/// the bytes read per projection; the quality difference over the parity
/// cases is measured in the report.
pub(crate) fn extract_weights_bf16() -> bool {
    static BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BF16.get_or_init(|| std::env::var("FLLM_EXTRACT_WEIGHTS").is_ok_and(|v| v.eq_ignore_ascii_case("bf16")))
}

/// `Linear` from raw f32 weights, BF16-packed when the env option asks for it.
pub(crate) fn packed_linear(w: Vec<f32>, rows: usize, cols: usize, bias: Option<Vec<f32>>) -> Result<Linear, String> {
    if extract_weights_bf16() {
        return linear_bf16(w, rows, cols, bias);
    }
    let mut lin = Linear::from_parts(Tensor { shape: vec![cols, rows], data: w }, rows, cols, bias)?;
    lin.enable_fast_cpu();
    Ok(lin)
}

pub(crate) fn linear_from(store: &Store, base: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    let w = f32_tensor(store, &format!("{base}.weight"), &[rows, cols])?;
    let b = f32_tensor(store, &format!("{base}.bias"), &[rows])?;
    if extract_weights_bf16() {
        return linear_bf16(w, rows, cols, Some(b));
    }
    let mut lin = Linear::from_parts(Tensor { shape: vec![cols, rows], data: w }, rows, cols, Some(b))?;
    lin.enable_fast_cpu();
    Ok(lin)
}

/// A projection stored as BF16 (kind 30), decoded by the float kernels.
pub(crate) fn linear_bf16(w: Vec<f32>, rows: usize, cols: usize, bias: Option<Vec<f32>>) -> Result<Linear, String> {
    let mut bytes = Vec::with_capacity(w.len() * 2);
    for v in &w {
        bytes.extend_from_slice(&half::bf16::from_f32(*v).to_le_bytes());
    }
    let mut lin = Linear::from_packed(30, fllm_gguf_probe::TensorBytes::from_vec(bytes), rows, cols, bias, 1.0, 0.0)?;
    lin.enable_fast_cpu();
    Ok(lin)
}

/// Sequential(Linear, ReLU, Linear) with stored indices .0 and .2.
pub struct Mlp2 {
    pub l0: Linear,
    pub l2: Linear,
}

impl Mlp2 {
    pub fn load_idx(store: &Store, base: &str, input: usize, hidden: usize, output: usize, second: usize) -> Result<Self, String> {
        Ok(Self {
            l0: linear_from(store, &format!("{base}.0"), hidden, input)?,
            l2: linear_from(store, &format!("{base}.{second}"), output, hidden)?,
        })
    }

    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut h = self.l0.forward(x)?;
        for v in &mut h {
            *v = v.max(0.0);
        }
        self.l2.forward(&h)
    }
}

pub struct SpanHeads {
    pub project_start: Mlp2,
    pub project_end: Mlp2,
    pub out_project: Mlp2,
    pub hidden: usize,
    /// Split halves of `out_project.0` and the transposed final layer,
    /// built once at load (they depend only on the weights).
    lin_start: Linear,
    lin_end: Linear,
    lin_folded: Linear,
    bias0: Vec<f32>,
    bias2: Vec<f32>,
}

impl SpanHeads {
    pub fn load(store: &Store, hidden: usize) -> Result<Self, String> {
        let b = "span_rep.span_rep_layer";
        let out_project = Mlp2::load_idx(store, &format!("{b}.out_project"), hidden * 2, hidden * 4, hidden, 3)?;
        let half = out_project.l0.rows;
        // Weight rows as f32 even when stored BF16 (row_f32 decodes packed).
        let mut w0_owned: Vec<f32> = Vec::with_capacity(half * 2 * hidden);
        for r in 0..half {
            w0_owned.extend_from_slice(&out_project.l0.row_f32(r)?);
        }
        let w0 = &w0_owned;
        let mut w_start = Vec::with_capacity(half * hidden);
        let mut w_end = Vec::with_capacity(half * hidden);
        for o in 0..half {
            w_start.extend_from_slice(&w0[o * (2 * hidden)..o * (2 * hidden) + hidden]);
            w_end.extend_from_slice(&w0[o * (2 * hidden) + hidden..o * (2 * hidden) + 2 * hidden]);
        }
        let lin_start = packed_linear(w_start, half, hidden, None)?;
        let lin_end = packed_linear(w_end, half, hidden, None)?;
        // Transposed final layer [half, hidden] for folded queries W2^T q.
        let mut w2_owned: Vec<f32> = Vec::with_capacity(hidden * half);
        for r in 0..hidden {
            w2_owned.extend_from_slice(&out_project.l2.row_f32(r)?);
        }
        let w2 = &w2_owned;
        let mut w2t = vec![0.0f32; half * hidden];
        for j in 0..hidden {
            for o in 0..half {
                w2t[o * hidden + j] = w2[j * half + o];
            }
        }
        let lin_folded = packed_linear(w2t, half, hidden, None)?;
        let bias0 = out_project.l0.bias.clone().unwrap_or_default();
        let bias2 = out_project.l2.bias.clone().unwrap_or_default();
        Ok(Self {
            project_start: Mlp2::load_idx(store, &format!("{b}.project_start"), hidden, hidden * 4, hidden, 3)?,
            project_end: Mlp2::load_idx(store, &format!("{b}.project_end"), hidden, hidden * 4, hidden, 3)?,
            out_project,
            hidden,
            lin_start,
            lin_end,
            lin_folded,
            bias0,
            bias2,
        })
    }

    /// Factorized scoring exactly as `SpanMarkerV0.score_queries` for valid
    /// spans. `tokens`: [L, H]; `queries`: [Q, H]. Returns logits [Q, L, W].
    /// Spans whose end falls outside the text hold `NEG_INFINITY`: callers
    /// skip them, and no clamped end row is computed for them.
    ///
    /// The first linear of `out_project` is split into start/end halves:
    /// `hidden[s,w] = ReLU(start_part[s] + end_part[s+w] + bias)`, each part
    /// computed once per token (L products of width 2H) instead of once per
    /// span (L*W). The final linear is folded into the queries:
    /// `logit = folded_q . hidden + q . b2`. Spans are scored in blocks
    /// that fit the cache: one block of hidden activations, one product
    /// against the folded queries, then the next block.
    pub fn score_queries(&self, tokens: &[f32], queries: &[f32], max_width: usize) -> Result<Vec<f32>, String> {
        let h = self.hidden;
        let l = tokens.len() / h;
        let qn = queries.len() / h;
        // ReLU(cat(start_rep, end_rep)) is elementwise: each half is ReLU'd
        // on its own, exactly as score_queries does (layers.py:452-453).
        let mut start_rep = self.project_start.forward(tokens)?;
        for v in &mut start_rep { *v = v.max(0.0); }
        let mut end_rep = self.project_end.forward(tokens)?;
        for v in &mut end_rep { *v = v.max(0.0); }
        // Split halves and folded layer were built once at load.
        let half = self.out_project.l0.rows;
        let start_hidden = self.lin_start.forward(&start_rep)?;
        let end_hidden = self.lin_end.forward(&end_rep)?;
        let bias0 = &self.bias0;
        let folded = self.lin_folded.forward(queries)?;
        let bias2 = &self.bias2;
        let q_bias: Vec<f32> = (0..qn).map(|qi| {
            if bias2.is_empty() { 0.0 } else { crate::compute::dot(&queries[qi * h..(qi + 1) * h], bias2) }
        }).collect();
        let mut logits = vec![f32::NEG_INFINITY; qn * l * max_width];
        if l == 0 || qn == 0 || max_width == 0 || half == 0 {
            return Ok(logits);
        }
        // The spans of a few start words at a time: their activations stay in the cache of a core.
        const SPANS: usize = 64;
        let starts = (SPANS / max_width).max(1);
        let blocks = crate::cpu_spin::collect(l.div_ceil(starts), |block| {
            crate::cpu_spin::serial(|| {
                let words = block * starts..((block + 1) * starts).min(l);
                let spans: usize = words.clone().map(|s| max_width.min(l - s)).sum();
                let mut hidden = Vec::with_capacity(spans * half);
                for s in words {
                    let start = &start_hidden[s * half..(s + 1) * half];
                    for end in end_hidden[s * half..].chunks_exact(half).take(max_width) {
                        if bias0.is_empty() {
                            hidden.extend(start.iter().zip(end).map(|(a, b)| (a + b).max(0.0)));
                        } else {
                            hidden.extend(start.iter().zip(end).zip(bias0).map(|((a, b), bias)| (a + b + bias).max(0.0)));
                        }
                    }
                }
                let mut scores = vec![0.0f32; spans * qn];
                crate::cpu_float::matmul_bt(&hidden, &folded, &mut scores, spans, half, qn);
                scores
            })
        });
        let mut scores = blocks.iter().flat_map(|block| block.chunks_exact(qn));
        for s in 0..l {
            for (width, row) in scores.by_ref().take(max_width.min(l - s)).enumerate() {
                for (qi, score) in row.iter().enumerate() {
                    logits[(qi * l + s) * max_width + width] = score + q_bias[qi];
                }
            }
        }
        Ok(logits)
    }
}

pub struct Gru {
    w_ih: Linear,
    w_hh: Linear,
    hidden: usize,
}

impl Gru {
    fn load(store: &Store, base: &str, hidden: usize) -> Result<Self, String> {
        // GRU parameters are bare tensors (weight_ih_l0 etc.), not Linear modules.
        let mk = |name: &str| -> Result<Linear, String> {
            let w = f32_tensor(store, name, &[hidden * 3, hidden])?;
            let bias_name = name.replace("weight_", "bias_");
            let b = f32_tensor(store, &bias_name, &[hidden * 3])?;
            let mut lin = Linear::from_parts(Tensor { shape: vec![hidden, hidden * 3], data: w }, hidden * 3, hidden, Some(b))?;
            lin.enable_fast_cpu();
            Ok(lin)
        };
        Ok(Self {
            w_ih: mk(&format!("{base}.weight_ih_l0"))?,
            w_hh: mk(&format!("{base}.weight_hh_l0"))?,
            hidden,
        })
    }

    /// x: [T, M, H] (time-major), h0: [M, H]. Returns [T, M, H].
    fn forward(&self, x: &[f32], h0: &[f32], steps: usize, m: usize) -> Result<Vec<f32>, String> {
        let hdim = self.hidden;
        let gi_all = self.w_ih.forward(x)?;
        let mut h = h0.to_vec();
        let mut out = vec![0.0f32; steps * m * hdim];
        for t in 0..steps {
            let gh = self.w_hh.forward(&h)?;
            for j in 0..m {
                let gi = &gi_all[(t * m + j) * hdim * 3..(t * m + j) * hdim * 3 + hdim * 3];
                let ghj = &gh[j * hdim * 3..j * hdim * 3 + hdim * 3];
                let base = (t * m + j) * hdim;
                for d in 0..hdim {
                    let r = 1.0 / (1.0 + (-(gi[d] + ghj[d])).exp());
                    let z = 1.0 / (1.0 + (-(gi[hdim + d] + ghj[hdim + d])).exp());
                    let n = (gi[2 * hdim + d] + r * ghj[2 * hdim + d]).tanh();
                    h[j * hdim + d] = (1.0 - z) * n + z * h[j * hdim + d];
                    out[base + d] = h[j * hdim + d];
                }
            }
        }
        Ok(out)
    }
}

pub struct TfLayer {
    qkv: Linear,
    out_w: Linear,
    lin1: Linear,
    lin2: Linear,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    heads: usize,
    dmodel: usize,
}

impl TfLayer {
    fn load(store: &Store, base: &str, dmodel: usize, heads: usize) -> Result<Self, String> {
        // nn.MultiheadAttention stores the fused QKV projection as bare
        // in_proj_weight / in_proj_bias tensors, not .weight/.bias modules.
        let qkv_w = f32_tensor(store, &format!("{base}.self_attn.in_proj_weight"), &[dmodel * 3, dmodel])?;
        let qkv_b = f32_tensor(store, &format!("{base}.self_attn.in_proj_bias"), &[dmodel * 3])?;
        let mut qkv = Linear::from_parts(Tensor { shape: vec![dmodel, dmodel * 3], data: qkv_w }, dmodel * 3, dmodel, Some(qkv_b))?;
        qkv.enable_fast_cpu();
        Ok(Self {
            qkv,
            out_w: linear_from(store, &format!("{base}.self_attn.out_proj"), dmodel, dmodel)?,
            lin1: linear_from(store, &format!("{base}.linear1"), dmodel * 2, dmodel)?,
            lin2: linear_from(store, &format!("{base}.linear2"), dmodel, dmodel * 2)?,
            norm1_w: f32_tensor(store, &format!("{base}.norm1.weight"), &[dmodel])?,
            norm1_b: f32_tensor(store, &format!("{base}.norm1.bias"), &[dmodel])?,
            norm2_w: f32_tensor(store, &format!("{base}.norm2.weight"), &[dmodel])?,
            norm2_b: f32_tensor(store, &format!("{base}.norm2.bias"), &[dmodel])?,
            heads,
            dmodel,
        })
    }

    /// nn.TransformerEncoderLayer(batch_first=True, norm_first=False):
    /// x = LN1(x + attn(x)); x = LN2(x + ff(x)); ff = linear2(relu(dropout(linear1(x)))).
    /// x: [M, T, D].
    fn forward(&self, x: &[f32], m: usize, t: usize) -> Result<Vec<f32>, String> {
        let d = self.dmodel;
        let hd = d / self.heads;
        let scale = (hd as f32).sqrt();
        // Attention per batch row: one fused QKV projection (fast CPU
        // kernels) instead of a scalar triple loop.
        let qkv = self.qkv.forward(x)?;
        let mut attn_out = vec![0.0f32; m * t * d];
        for b in 0..m {
            for h in 0..self.heads {
                let base = h * hd;
                for i in 0..t {
                    let mut scores = vec![0.0f32; t];
                    for j in 0..t {
                        let qv = &qkv[(b * t + i) * 3 * d + base..(b * t + i) * 3 * d + base + hd];
                        let kv_ = &qkv[(b * t + j) * 3 * d + d + base..(b * t + j) * 3 * d + d + base + hd];
                        scores[j] = crate::compute::dot(qv, kv_) / scale;
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() { *s = (*s - mx).exp(); sum += *s; }
                    let outv = &mut attn_out[(b * t + i) * d + base..(b * t + i) * d + base + hd];
                    for j in 0..t {
                        let wgt = scores[j] / sum;
                        let vv = &qkv[(b * t + j) * 3 * d + 2 * d + base..(b * t + j) * 3 * d + 2 * d + base + hd];
                        for dd in 0..hd {
                            outv[dd] += wgt * vv[dd];
                        }
                    }
                }
            }
        }
        // out_proj already includes bias in `out_w` (loaded with .weight+.bias).
        let attn_proj = self.out_w.forward(&attn_out)?;
        let mut y = x.to_vec();
        crate::compute::add(&mut y, &attn_proj);
        // LN1 per row.
        for row in y.chunks_exact_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for j in 0..d { row[j] = (row[j] - mean) * inv * self.norm1_w[j] + self.norm1_b[j]; }
        }
        // FFN: linear1 -> relu -> linear2 (dropout 0 in eval; note nn default dropout=0.1 is identity in eval).
        let mut f = self.lin1.forward(&y)?;
        for v in &mut f { *v = v.max(0.0); }
        crate::compute::add(&mut y, &self.lin2.forward(&f)?);
        for row in y.chunks_exact_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for j in 0..d { row[j] = (row[j] - mean) * inv * self.norm2_w[j] + self.norm2_b[j]; }
        }
        Ok(y)
    }
}

pub enum CountHead {
    Lstm { pos: Vec<f32>, gru: Gru, projector: Mlp2 },
    LstmV2 { pos: Vec<f32>, gru: Box<Gru>, in_proj: Linear, layers: Vec<TfLayer>, out0: Linear, out2a: Linear, out2b: Linear, hidden: usize, dmodel: usize },
}

impl CountHead {
    pub fn load(store: &Store, counting_layer: &str, hidden: usize) -> Result<Self, String> {
        match counting_layer {
            "count_lstm" => {
                let pos = f32_tensor(store, "count_embed.pos_embedding.weight", &[20, hidden])?;
                let gru = Gru::load(store, "count_embed.gru", hidden)?;
                let projector = Mlp2 {
                    l0: linear_from(store, "count_embed.projector.0", hidden * 4, hidden * 2)?,
                    l2: linear_from(store, "count_embed.projector.2", hidden, hidden * 4)?,
                };
                Ok(CountHead::Lstm { pos, gru, projector })
            }
            "count_lstm_v2" => {
                let pos = f32_tensor(store, "count_embed.pos_embedding.weight", &[20, hidden])?;
                let gru = Gru::load(store, "count_embed.gru", hidden)?;
                let in_proj = linear_from(store, "count_embed.transformer.in_projector", 128, hidden)?;
                let mut layers = Vec::new();
                for i in 0..2 {
                    layers.push(TfLayer::load(store, &format!("count_embed.transformer.transformer.layers.{i}"), 128, 4)?);
                }
                // out_projector: Sequential(Linear((128+H)->H), ReLU, Linear(H->H), ReLU, Linear(H->H));
                // the package always uses the 128-wide downscaled transformer.
                let out0 = linear_from(store, "count_embed.transformer.out_projector.0", hidden, 128 + hidden)?;
                let out2a = linear_from(store, "count_embed.transformer.out_projector.2", hidden, hidden)?;
                let out2b = linear_from(store, "count_embed.transformer.out_projector.4", hidden, hidden)?;
                Ok(CountHead::LstmV2 {
                    pos, gru: Box::new(gru), in_proj, layers,
                    out0, out2a, out2b, hidden, dmodel: 128,
                })
            }
            other => Err(format!("unsupported counting_layer {other:?}")),
        }
    }

    /// pc_emb: [M, H] field embeddings; count: number of steps (already capped at 20, >= 1).
    /// Returns [count, M, H].
    pub fn forward(&self, pc_emb: &[f32], count: usize) -> Result<Vec<f32>, String> {
        match self {
            CountHead::Lstm { pos, gru, projector } => {
                let hidden = gru.hidden;
                let m = pc_emb.len() / hidden;
                // pos_seq: [count, M, H] row t = pos_embedding[t] for every field.
                let mut seq = vec![0.0f32; count * m * hidden];
                for t in 0..count {
                    for j in 0..m {
                        seq[(t * m + j) * hidden..(t * m + j) * hidden + hidden]
                            .copy_from_slice(&pos[t * hidden..(t + 1) * hidden]);
                    }
                }
                let out = gru.forward(&seq, pc_emb, count, m)?;
                // cat([gru_out, pc_broadcast], -1) -> [count*M, 2H] -> projector
                let mut cat = vec![0.0f32; count * m * hidden * 2];
                for idx in 0..count * m {
                    cat[idx * 2 * hidden..idx * 2 * hidden + hidden].copy_from_slice(&out[idx * hidden..(idx + 1) * hidden]);
                    let j = idx % m;
                    cat[idx * 2 * hidden + hidden..(idx + 1) * 2 * hidden].copy_from_slice(&pc_emb[j * hidden..(j + 1) * hidden]);
                }
                projector.forward(&cat)
            }
            CountHead::LstmV2 { pos, gru, in_proj, layers, out0, out2a, out2b, hidden, dmodel } => {
                let h = *hidden;
                let m = pc_emb.len() / h;
                let mut seq = vec![0.0f32; count * m * h];
                for t in 0..count {
                    for j in 0..m {
                        seq[(t * m + j) * h..(t * m + j) * h + h].copy_from_slice(&pos[t * h..(t + 1) * h]);
                    }
                }
                let gru_out = gru.forward(&seq, pc_emb, count, m)?;
                // [count, M, H], batch first: the transformer attends over the M fields, each count step on its own.
                let mut x = gru_out;
                for step in x.chunks_exact_mut(m * h) {
                    crate::compute::add(step, pc_emb);
                }
                // DownscaledTransformer: in_proj H->128, 2 encoder layers, cat with original, out MLP.
                let proj = in_proj.forward(&x)?;
                let mut y = proj;
                for layer in layers {
                    y = layer.forward(&y, count, m)?;
                }
                let mut cat = vec![0.0f32; m * count * (dmodel + h)];
                for idx in 0..m * count {
                    cat[idx * (dmodel + h)..idx * (dmodel + h) + dmodel].copy_from_slice(&y[idx * dmodel..(idx + 1) * dmodel]);
                    cat[idx * (dmodel + h) + dmodel..(idx + 1) * (dmodel + h)].copy_from_slice(&x[idx * h..(idx + 1) * h]);
                }
                let mut o = out0.forward(&cat)?;
                for v in &mut o { *v = v.max(0.0); }
                o = out2a.forward(&o)?;
                for v in &mut o { *v = v.max(0.0); }
                out2b.forward(&o)
            }
        }
    }
}
