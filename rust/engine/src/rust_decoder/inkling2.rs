//! Inkling 2 / Inkling2-Loop on the host (the reference for `inkling2_device`).

use super::inkling::Conv;
use super::{add_scaled, rms, Expert, Moe, RustDecoder};
use crate::compute::{self, Linear, Tensor};
use crate::config::ModelConfig;
use crate::model::GgufModel;

pub(super) struct Ink2LoopCtrl {
    pub(super) down: Linear,
    pub(super) gain: Linear,
    pub(super) forget: Linear,
}

pub(super) struct Ink2LoopLayer {
    pub(super) msg_query: Vec<f32>, // [4, hidden]
    pub(super) ctrl: [Ink2LoopCtrl; 4],
}

pub(super) struct Ink2Layer {
    pub(super) is_swa: bool,
    pub(super) extent: usize,
    pub(super) attn_res_query: Option<Vec<f32>>, // [hidden] for swa, [3 * hidden] for full
    pub(super) attn_norm: Option<Vec<f32>>,      // swa
    pub(super) attn_q_inp_norm: Option<Vec<f32>>, // full
    pub(super) attn_k_inp_norm: Option<Vec<f32>>, // full
    pub(super) attn_v_inp_norm: Option<Vec<f32>>, // full
    pub(super) k_conv_proj: Option<Linear>,      // full [taps * kv_heads, hidden]
    pub(super) v_conv_proj: Option<Linear>,      // full [taps * kv_heads, hidden]
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) r: Linear,
    pub(super) o: Linear,
    pub(super) attn_gate: Linear,
    pub(super) sink_proj: Linear,
    pub(super) q_clip: Vec<f32>,   // [heads * head_dim]
    pub(super) rel_clip: Vec<f32>, // [heads * d_rel]
    pub(super) profile: Vec<f32>,  // [d_rel, extent]
    pub(super) k_conv: Conv,
    pub(super) v_conv: Conv,
    pub(super) attn_post_conv: Conv,
    pub(super) ffn_post_conv: Conv,
    pub(super) ffn_res_query: Vec<f32>, // [hidden]
    pub(super) ffn_norm: Vec<f32>,      // [hidden]
    pub(super) moe: Moe,
}

pub(super) struct Ink2Model {
    pub(super) output_res_query: Vec<f32>,
    pub(super) layers: Vec<Ink2Layer>,
    pub(super) loop_layers: Vec<Ink2LoopLayer>,
}

fn load_conv(mapping: &fllm_gguf_probe::MappedGguf, name: &str, taps: usize, channels: usize) -> Result<Conv, String> {
    let w = Tensor::load(mapping, name)?.data;
    if w.len() != taps * channels {
        return Err(format!("{name}: {} values are not {taps} x {channels}", w.len()));
    }
    Ok(Conv { taps, weights: w })
}

fn vec_load(mapping: &fllm_gguf_probe::MappedGguf, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let v = Tensor::load(mapping, name)?.data;
    if v.len() != len {
        return Err(format!("{name}: {} values are not {len}", v.len()));
    }
    Ok(v)
}

fn clip_rows(x: &mut [f32], scale: Option<&[f32]>, n_vecs: usize, dim: usize, threshold: f32) {
    for v in 0..n_vecs {
        let base = if scale.is_some() { v * dim } else { 0 };
        let row = &mut x[v * dim..(v + 1) * dim];
        let mut ssq = 0.0f32;
        for (d, x_val) in row.iter_mut().enumerate() {
            if let Some(s) = scale {
                *x_val *= s[base + d];
            }
            ssq += *x_val * *x_val;
        }
        let norm = ssq.sqrt();
        if norm > threshold && norm > 0.0 {
            let fac = threshold / norm;
            for val in row.iter_mut() {
                *val *= fac;
            }
        }
    }
}

pub(super) fn ink2_mix_host(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], rows: usize, n_queries: usize, hidden: usize, eps: f32) -> Vec<Vec<f32>> {
    let states: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).chain(std::iter::once(cur)).collect();
    let inv_sqrt_h = (hidden as f32).sqrt().recip();
    let mut outs = vec![vec![0.0f32; rows * hidden]; n_queries];
    // `compute::dot` keeps eight partial sums, so the reductions vectorize (a scalar `sum` of a 2304-value row is one long
    // dependency chain); the mixes run two to five times in each of the 48 layer visits of a token.
    let mut invs = Vec::with_capacity(states.len());
    let mut scores = Vec::with_capacity(states.len());
    for r in 0..rows {
        invs.clear();
        for s in &states {
            let row = &s[r * hidden..(r + 1) * hidden];
            invs.push((compute::dot(row, row) / hidden as f32 + eps).sqrt().recip());
        }
        for q in 0..n_queries {
            let qv = &query[q * hidden..(q + 1) * hidden];
            scores.clear();
            scores.extend(states.iter().zip(&invs).map(|(s, &inv)| compute::dot(&s[r * hidden..(r + 1) * hidden], qv) * inv * inv_sqrt_h));
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            let dst = &mut outs[q][r * hidden..(r + 1) * hidden];
            for ((s, &inv), &w) in states.iter().zip(&invs).zip(&scores) {
                let fac = (w / sum) * inv;
                for (d, &x) in dst.iter_mut().zip(&s[r * hidden..(r + 1) * hidden]) {
                    *d += fac * x;
                }
            }
        }
    }
    outs
}

fn ink2_control_host(cur: &[f32], message: &[f32], ctrl: &Ink2LoopCtrl, rows: usize, hidden: usize, eps: f32) -> Result<Vec<f32>, String> {
    // timed as "inject" (inside the "hc_mix" span of the caller)
    let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::INJECT);
    let mut pair = vec![0.0f32; rows * 2 * hidden];
    for r in 0..rows {
        for (p, src) in [cur, message].iter().enumerate() {
            let row = &src[r * hidden..(r + 1) * hidden];
            let inv = (compute::dot(row, row) / hidden as f32 + eps).sqrt().recip();
            let dst = &mut pair[r * 2 * hidden + p * hidden..r * 2 * hidden + (p + 1) * hidden];
            for (d, &x) in dst.iter_mut().zip(row) {
                *d = x * inv;
            }
        }
    }
    let gate = ctrl.down.forward(&pair)?;
    // gain and forget read the same input: one packing, one work queue
    let [mut gain, mut forget]: [Vec<f32>; 2] = compute::Linear::forward_group(&[&ctrl.gain, &ctrl.forget], &gate)?
        .try_into()
        .map_err(|_| "invalid inkling2 loop control projections")?;
    gain.iter_mut().for_each(|v| *v = v.tanh());
    forget.iter_mut().for_each(|v| *v = v.tanh());
    Ok((0..cur.len()).map(|i| (cur[i] - forget[i] * cur[i]) + gain[i] * message[i]).collect())
}

/// The plain row-major F32 weights of a projection without bias, if that is how it is stored.
fn f32_weights(l: &Linear) -> Option<&[f32]> {
    (l.bias.is_none() && l.weight.data.len() == l.rows * l.cols).then_some(l.weight.data.as_slice())
}

/// `ink2_control_host` for several (input, message, control) triples of one decode row at once. The control projections are
/// small F32 matrices (rank 64 against 2 x hidden, and back); run one by one, every one of them is a fork/join that costs more
/// than its arithmetic. Here all rows of all triples share two parallel passes. The dot products are those of `compute::dot`,
/// so the result does not depend on the thread count. Falls back to the per-triple path for prompts and other weight layouts.
fn ink2_controls_host(items: &[(&[f32], &[f32], &Ink2LoopCtrl)], rows: usize, hidden: usize, eps: f32) -> Result<Vec<Vec<f32>>, String> {
    let weights = items
        .iter()
        .map(|(_, _, c)| Some((f32_weights(&c.down)?, f32_weights(&c.gain)?, f32_weights(&c.forget)?, c.down.rows)))
        .collect::<Option<Vec<_>>>();
    let Some(weights) = weights.filter(|w| rows == 1 && w.iter().zip(items).all(|(w, (_, _, c))| c.down.cols == 2 * hidden && c.gain.rows == hidden && c.forget.rows == hidden && c.gain.cols == w.3 && c.forget.cols == w.3)) else {
        return items.iter().map(|(cur, msg, ctrl)| ink2_control_host(cur, msg, ctrl, rows, hidden, eps)).collect();
    };
    let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::INJECT);
    let pairs: Vec<Vec<f32>> = items
        .iter()
        .map(|(cur, msg, _)| {
            let mut pair = Vec::with_capacity(2 * hidden);
            for row in [*cur, *msg] {
                let inv = (compute::dot(row, row) / hidden as f32 + eps).sqrt().recip();
                pair.extend(row.iter().map(|&x| x * inv));
            }
            pair
        })
        .collect();
    // (item, rank row) -> gate value, the rows of all items in one queue on the decode threads
    let offsets: Vec<usize> = weights.iter().scan(0, |at, w| { let start = *at; *at += w.3; Some(start) }).collect();
    let total_rank: usize = weights.iter().map(|w| w.3).sum();
    let mut gates_flat = vec![0.0f32; total_rank];
    crate::cpu_spin::chunks_mut(&mut gates_flat, 8, |chunk, out| {
        for (k, g) in out.iter_mut().enumerate() {
            let n = chunk * 8 + k;
            let i = offsets.partition_point(|&start| start <= n) - 1;
            let r = n - offsets[i];
            *g = compute::dot(&weights[i].0[r * 2 * hidden..(r + 1) * 2 * hidden], &pairs[i]);
        }
    });
    // (item, gain|forget, output row) -> tanh(projection)
    let per_item = 2 * hidden;
    let mut mixed = vec![0.0f32; items.len() * per_item];
    crate::cpu_spin::chunks_mut(&mut mixed, 256, |chunk, out| {
        for (k, y) in out.iter_mut().enumerate() {
            let n = chunk * 256 + k;
            let (i, rest) = (n / per_item, n % per_item);
            let (matrix, o) = if rest < hidden { (weights[i].1, rest) } else { (weights[i].2, rest - hidden) };
            let rank = weights[i].3;
            let gate = &gates_flat[offsets[i]..offsets[i] + rank];
            *y = compute::dot(&matrix[o * rank..(o + 1) * rank], gate).tanh();
        }
    });
    Ok(items
        .iter()
        .enumerate()
        .map(|(i, (cur, msg, _))| {
            let (gain, forget) = mixed[i * per_item..(i + 1) * per_item].split_at(hidden);
            (0..hidden).map(|h| (cur[h] - forget[h] * cur[h]) + gain[h] * msg[h]).collect()
        })
        .collect())
}

pub(super) fn conv_step_scaled(conv: &Conv, state: &mut [f32], x: &[f32], dyn_taps: Option<&[f32]>, dyn_heads: usize, out_scale: f32) -> Vec<f32> {
    let taps = conv.taps;
    let channels = conv.weights.len() / taps;
    let mut out = vec![0.0f32; channels];
    let ch_per_head = channels.checked_div(dyn_heads).unwrap_or(channels);
    for c in 0..channels {
        let xi = x[c];
        let h = &mut state[c * (taps - 1)..(c + 1) * (taps - 1)];
        let dyn_p = dyn_taps.map(|dv| {
            let head = c / ch_per_head;
            &dv[head * taps..(head + 1) * taps]
        });
        let mut acc = 0.0f32;
        for d in 0..taps {
            let s_val = if d == 0 { xi } else { h[d - 1] };
            let w_stat = conv.weights[c * taps + (taps - 1 - d)];
            let w_dyn = dyn_p.map_or(0.0, |p| p[d]);
            acc += s_val * (w_stat + w_dyn);
        }
        for d in (1..taps - 1).rev() {
            h[d] = h[d - 1];
        }
        if taps > 1 {
            h[0] = xi;
        }
        out[c] = (xi + acc) * out_scale;
    }
    out
}

impl Ink2Model {
    pub(super) fn load(model: &GgufModel, cfg: &ModelConfig) -> Result<Self, String> {
        let ic = cfg.inkling2.as_ref().ok_or("not an Inkling2 model")?;
        let mapping = model.mapping();
        let (hidden, heads, kv_heads, hd) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim);
        let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
        let lin = |name: &str, rows, cols| -> Result<Linear, String> {
            let mut l = Linear::load(mapping, name, rows, cols)?;
            l.replace_weights(model.adapted_projection(&format!("{name}.weight")))?;
            l.enable_fast_cpu();
            Ok(l)
        };
        let output_res_query = vec_load(mapping, "output_res_query.weight", hidden)?;
        let mut layers = Vec::with_capacity(ic.phys_layers);
        for i in 0..ic.phys_layers {
            let p = format!("blk.{i}");
            let is_swa = cfg.window_flags.as_ref().and_then(|w| w.get(i).copied()).unwrap_or(false);
            let extent = if is_swa { cfg.sliding_window.unwrap_or(ic.rel_extent) } else { ic.rel_extent };
            let attn_res_query = if i > 0 {
                Some(vec_load(mapping, &format!("{p}.attn_res_query.weight"), if is_swa { hidden } else { 3 * hidden })?)
            } else {
                None
            };
            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm, k_conv_proj, v_conv_proj) = if is_swa {
                (Some(vec_load(mapping, &format!("{p}.attn_norm.weight"), hidden)?), None, None, None, None, None)
            } else {
                (
                    None,
                    Some(vec_load(mapping, &format!("{p}.attn_q_inp_norm.weight"), hidden)?),
                    Some(vec_load(mapping, &format!("{p}.attn_k_inp_norm.weight"), hidden)?),
                    Some(vec_load(mapping, &format!("{p}.attn_v_inp_norm.weight"), hidden)?),
                    Some(lin(&format!("{p}.attn_k_conv_proj"), ic.conv_taps * kv_heads, hidden)?),
                    Some(lin(&format!("{p}.attn_v_conv_proj"), ic.conv_taps * kv_heads, hidden)?),
                )
            };
            let raw_prof = vec_load(mapping, &format!("{p}.attn_rel_bias.weight"), ic.d_rel * extent)?;
            let mut profile = vec![0.0f32; ic.d_rel * extent];
            for dist in 0..extent {
                for d in 0..ic.d_rel {
                    profile[d * extent + dist] = raw_prof[dist * ic.d_rel + d];
                }
            }
            let mut experts = Vec::with_capacity(ic.routed);
            for e in 0..ic.routed {
                let mut g = Linear::load_rows(mapping, &format!("{p}.ffn_gate_up_exps.weight"), None, e * 2 * ic.ff_exp, ic.ff_exp, hidden)?;
                let mut u = Linear::load_rows(mapping, &format!("{p}.ffn_gate_up_exps.weight"), None, e * 2 * ic.ff_exp + ic.ff_exp, ic.ff_exp, hidden)?;
                let mut d = Linear::load_rows(mapping, &format!("{p}.ffn_down_exps.weight"), None, e * hidden, hidden, ic.ff_exp)?;
                g.enable_fast_cpu();
                u.enable_fast_cpu();
                d.enable_fast_cpu();
                experts.push(Expert { gate: Some(g), up: u, down: d });
            }
            let exp_probs = format!("{p}.exp_probs_b.bias");
            let balancing = if super::has_tensor(mapping, &exp_probs) {
                Some(vec_load(mapping, &exp_probs, ic.routed)?)
            } else {
                None
            };
            layers.push(Ink2Layer {
                is_swa,
                extent,
                attn_res_query,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                k_conv_proj,
                v_conv_proj,
                q: lin(&format!("{p}.attn_q"), q_dim, hidden)?,
                k: lin(&format!("{p}.attn_k"), kv_dim, hidden)?,
                v: lin(&format!("{p}.attn_v"), kv_dim, hidden)?,
                r: lin(&format!("{p}.attn_rel"), heads * ic.d_rel, hidden)?,
                o: lin(&format!("{p}.attn_output"), hidden, q_dim)?,
                attn_gate: lin(&format!("{p}.attn_gate"), q_dim, hidden)?,
                sink_proj: lin(&format!("{p}.attn_sink_proj"), heads, hidden)?,
                q_clip: vec_load(mapping, &format!("{p}.attn_q_clip.weight"), q_dim)?,
                rel_clip: vec_load(mapping, &format!("{p}.attn_rel_clip.weight"), heads * ic.d_rel)?,
                profile,
                k_conv: load_conv(mapping, &format!("{p}.attn_k_conv.weight"), ic.conv_taps, kv_dim)?,
                v_conv: load_conv(mapping, &format!("{p}.attn_v_conv.weight"), ic.conv_taps, kv_dim)?,
                attn_post_conv: load_conv(mapping, &format!("{p}.attn_post_conv.weight"), ic.conv_taps, hidden)?,
                ffn_post_conv: load_conv(mapping, &format!("{p}.ffn_post_conv.weight"), ic.conv_taps, hidden)?,
                ffn_res_query: vec_load(mapping, &format!("{p}.ffn_res_query.weight"), hidden)?,
                ffn_norm: vec_load(mapping, &format!("{p}.ffn_norm.weight"), hidden)?,
                moe: Moe {
                    router: lin(&format!("{p}.ffn_gate_inp"), ic.routed, hidden)?,
                    bias: balancing,
                    cache: None,
                    tid2eid: None,
                    latent: None,
                    latent_norm: None,
                    experts,
                    shared: None,
                    post_expert_norm: None,
                    shared_norm: None,
                },
            });
        }
        let mut loop_layers = Vec::new();
        if ic.is_looped() {
            for i in ic.loop_start..ic.loop_end {
                let p = format!("blk.{i}");
                let tags = ["q", "k", "v", "ffn"];
                let load_ctrl = |tag: &str| -> Result<Ink2LoopCtrl, String> {
                    Ok(Ink2LoopCtrl {
                        down: lin(&format!("{p}.loop_{tag}_ctrl_down"), ic.gate_rank, 2 * hidden)?,
                        gain: lin(&format!("{p}.loop_{tag}_ctrl_gain"), hidden, ic.gate_rank)?,
                        forget: lin(&format!("{p}.loop_{tag}_ctrl_forget"), hidden, ic.gate_rank)?,
                    })
                };
                loop_layers.push(Ink2LoopLayer {
                    msg_query: vec_load(mapping, &format!("{p}.loop_msg_query.weight"), 4 * hidden)?,
                    ctrl: [load_ctrl(tags[0])?, load_ctrl(tags[1])?, load_ctrl(tags[2])?, load_ctrl(tags[3])?],
                });
            }
        }
        Ok(Self { output_res_query, layers, loop_layers })
    }
}

impl RustDecoder {
    #[allow(clippy::too_many_arguments)]
    fn ink2_visit_host(
        &self,
        slot: usize,
        phys: usize,
        cur: &mut [f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        loop_l: Option<&Ink2LoopLayer>,
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        ws: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<(), String> {
        let (cfg, model) = (&self.cfg, self.inkling2.as_deref().ok_or("Inkling2 weights missing")?);
        let ic = cfg.inkling2.as_ref().ok_or("Inkling2 config missing")?;
        let il = &model.layers[phys];
        let (rows, hidden) = (positions.len(), cfg.hidden);
        let (heads, kv_heads, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
        let static_scale = ((ic.conv_taps + 1) as f32).sqrt().recip();
        let dyn_scale = ((2 * ic.conv_taps + 1) as f32).sqrt().recip();

        let inp_sa = cur.to_vec();
        let mix_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::MIX);
        let mut inputs = match &il.attn_res_query {
            Some(q_vec) => {
                let nq = if il.is_swa { 1 } else { 3 };
                let mixed = ink2_mix_host(blocks, &inp_sa, q_vec, rows, nq, hidden, 1e-6);
                if il.is_swa {
                    [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
                } else {
                    [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
                }
            }
            None => [inp_sa.clone(), inp_sa.clone(), inp_sa.clone()],
        };
        if let (Some(msgs), Some(ll)) = (messages, loop_l) {
            let items: Vec<(&[f32], &[f32], &Ink2LoopCtrl)> = (0..3).map(|j| (inputs[j].as_slice(), msgs[j].as_slice(), &ll.ctrl[j])).collect();
            let controlled = ink2_controls_host(&items, rows, hidden, 1e-6)?;
            for (input, c) in inputs.iter_mut().zip(controlled) {
                *input = c;
            }
        }
        if il.is_swa {
            let nw = il.attn_norm.as_deref().ok_or("missing swa attn_norm")?;
            if messages.is_some() {
                for inp in &mut inputs {
                    rms(inp, nw, cfg.eps);
                }
            } else {
                rms(&mut inputs[0], nw, cfg.eps);
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            }
        } else {
            rms(&mut inputs[0], il.attn_q_inp_norm.as_deref().ok_or("missing attn_q_inp_norm")?, cfg.eps);
            rms(&mut inputs[1], il.attn_k_inp_norm.as_deref().ok_or("missing attn_k_inp_norm")?, cfg.eps);
            rms(&mut inputs[2], il.attn_v_inp_norm.as_deref().ok_or("missing attn_v_inp_norm")?, cfg.eps);
        }
        drop(mix_span);
        let proj_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);

        // The projections of one input share one activation packing and one work queue (24 to 48 layer visits per token make the
        // fork/join of every separate projection count at decode).
        let mut q_group: Vec<&compute::Linear> = vec![&il.q, &il.r, &il.sink_proj, &il.attn_gate];
        let mut k_group: Vec<&compute::Linear> = vec![&il.k];
        k_group.extend(il.k_conv_proj.as_ref());
        let mut v_group: Vec<&compute::Linear> = vec![&il.v];
        v_group.extend(il.v_conv_proj.as_ref());
        let (q_parts, k_parts, v_parts) = if il.is_swa && messages.is_none() {
            // the three inputs are the same normed row: one group for all of them
            let (nq, nk) = (q_group.len(), k_group.len());
            q_group.extend(k_group);
            q_group.extend(v_group);
            let mut all = compute::Linear::forward_group(&q_group, &inputs[0])?;
            let v_parts = all.split_off(nq + nk);
            let k_parts = all.split_off(nq);
            (all, k_parts, v_parts)
        } else {
            (
                compute::Linear::forward_group(&q_group, &inputs[0])?,
                compute::Linear::forward_group(&k_group, &inputs[1])?,
                compute::Linear::forward_group(&v_group, &inputs[2])?,
            )
        };
        let [mut q, mut r_vec, sinks, mut gate]: [Vec<f32>; 4] =
            q_parts.try_into().map_err(|_| "invalid inkling2 query projection group")?;
        let mut k_parts = k_parts.into_iter();
        let mut k = k_parts.next().ok_or("invalid inkling2 key projection group")?;
        let k_dyn = k_parts.next();
        let mut v_parts = v_parts.into_iter();
        let mut v = v_parts.next().ok_or("invalid inkling2 value projection group")?;
        let v_dyn = v_parts.next();
        crate::cpu_elementwise::sigmoid(&mut gate);
        drop(proj_span);
        let attention_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::ATTENTION);

        let taps = ic.conv_taps;
        let step_bytes_kv = kv_dim * (taps - 1);
        let step_bytes_h = hidden * (taps - 1);
        let group = heads / kv_heads;
        let attn_scale = (hd as f32).sqrt().recip();
        let ones_hd = vec![1.0f32; hd];

        let mut attn_out = vec![0.0f32; rows * q_dim];
        self.for_each_run(
            slot,
            tables,
            lengths,
            &|| super::LayerState {
                len: 0,
                conv: vec![0.0f32; 2 * step_bytes_kv + 2 * step_bytes_h],
                rec: Vec::new(),
            },
            |start, end, rs| {
                for r in start..end {
                    let (cs_k, cs_v_all) = rs.conv.split_at_mut(step_bytes_kv);
                    let (cs_v, _cs_rem) = cs_v_all.split_at_mut(step_bytes_kv);
                    let kd_row = k_dyn.as_ref().map(|d| &d[r * kv_heads * taps..(r + 1) * kv_heads * taps]);
                    let vd_row = v_dyn.as_ref().map(|d| &d[r * kv_heads * taps..(r + 1) * kv_heads * taps]);
                    let kc = conv_step_scaled(
                        &il.k_conv,
                        cs_k,
                        &k[r * kv_dim..(r + 1) * kv_dim],
                        kd_row,
                        if k_dyn.is_some() { kv_heads } else { 0 },
                        if k_dyn.is_some() { dyn_scale } else { static_scale },
                    );
                    let vc = conv_step_scaled(
                        &il.v_conv,
                        cs_v,
                        &v[r * kv_dim..(r + 1) * kv_dim],
                        vd_row,
                        if v_dyn.is_some() { kv_heads } else { 0 },
                        if v_dyn.is_some() { dyn_scale } else { static_scale },
                    );
                    k[r * kv_dim..(r + 1) * kv_dim].copy_from_slice(&kc);
                    v[r * kv_dim..(r + 1) * kv_dim].copy_from_slice(&vc);

                    clip_rows(&mut q[r * q_dim..(r + 1) * q_dim], Some(&il.q_clip), heads, hd, ic.qk_clip);
                    clip_rows(&mut k[r * kv_dim..(r + 1) * kv_dim], None, kv_heads, hd, ic.qk_clip);
                    rms(&mut v[r * kv_dim..(r + 1) * kv_dim], &ones_hd, cfg.eps);
                    clip_rows(&mut r_vec[r * heads * ic.d_rel..(r + 1) * heads * ic.d_rel], Some(&il.rel_clip), heads, ic.d_rel, ic.rel_clip);

                    rs.rec.extend_from_slice(&k[r * kv_dim..(r + 1) * kv_dim]);
                    rs.rec.extend_from_slice(&v[r * kv_dim..(r + 1) * kv_dim]);
                    let total = rs.rec.len() / (2 * kv_dim);
                    let pos_q = total.saturating_sub(1);
                    let kv_start = if il.is_swa && total > cfg.sliding_window.unwrap_or(il.extent) {
                        total - cfg.sliding_window.unwrap_or(il.extent)
                    } else {
                        0
                    };
                    let tau = if !il.is_swa && ic.log_alpha > 0.0 && ic.log_floor > 0 {
                        1.0 + ic.log_alpha * ((total as f32 / ic.log_floor as f32).max(1.0)).ln()
                    } else {
                        1.0
                    };
                    // Heads are independent: long histories split them over the pool, short ones (most decode steps of the sliding
                    // layers) stay on this thread, where a fork/join would cost more than the dot products.
                    let attend = |h: usize, dst: &mut [f32]| {
                        let kh = h / group;
                        let qh = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
                        let rh = &r_vec[(r * heads + h) * ic.d_rel..(r * heads + h + 1) * ic.d_rel];
                        let sink = sinks[r * heads + h];
                        let mut max_s = sink;
                        let mut scs = Vec::with_capacity(total - kv_start);
                        for kp in kv_start..total {
                            let krow = &rs.rec[kp * 2 * kv_dim + kh * hd..kp * 2 * kv_dim + (kh + 1) * hd];
                            let dot = tau * compute::dot(qh, krow);
                            let dist = pos_q - kp;
                            let mut rb = 0.0f32;
                            if dist < il.extent {
                                for d in 0..ic.d_rel {
                                    rb += (rh[d] * tau) * il.profile[d * il.extent + dist];
                                }
                            }
                            let z = attn_scale * dot + rb;
                            max_s = max_s.max(z);
                            scs.push(z);
                        }
                        let mut sum = (sink - max_s).exp();
                        for (idx, &z) in scs.iter().enumerate() {
                            let kp = kv_start + idx;
                            let w = (z - max_s).exp();
                            sum += w;
                            let vrow = &rs.rec[kp * 2 * kv_dim + kv_dim + kh * hd..kp * 2 * kv_dim + kv_dim + (kh + 1) * hd];
                            for (d, &v) in dst.iter_mut().zip(vrow) {
                                *d += w * v;
                            }
                        }
                        if sum > 0.0 {
                            for val in dst.iter_mut() {
                                *val /= sum;
                            }
                        }
                    };
                    let row_out = &mut attn_out[r * heads * hd..(r + 1) * heads * hd];
                    if (total - kv_start) * heads >= 16_384 {
                        // on the spinning decode threads: a rayon fork here would leave its workers spinning next to them
                        crate::cpu_spin::chunks_mut(row_out, hd, |h, dst| attend(h, dst));
                    } else {
                        row_out.chunks_mut(hd).enumerate().for_each(|(h, dst)| attend(h, dst));
                    }
                }
            },
        )?;
        for (a, g) in attn_out.iter_mut().zip(&gate) {
            *a *= *g;
        }
        drop(attention_span);
        let proj_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
        let o_out = il.o.forward(&attn_out)?;
        drop(proj_span);
        let mut attn_conv_out = vec![0.0f32; rows * hidden];
        {
            let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            for r in 0..rows {
                let first = tables[r * self.stride];
                let seq = store.map.get_mut(&first).ok_or("missing seq state")?;
                let rs = seq.layers[slot].as_mut().ok_or("missing conv state")?;
                let cs_a = &mut rs.conv[2 * step_bytes_kv..2 * step_bytes_kv + step_bytes_h];
                let row_out = conv_step_scaled(&il.attn_post_conv, cs_a, &o_out[r * hidden..(r + 1) * hidden], None, 0, static_scale);
                attn_conv_out[r * hidden..(r + 1) * hidden].copy_from_slice(&row_out);
            }
        }
        if phys.is_multiple_of(ic.attn_res_block) {
            blocks.push(inp_sa);
            cur.copy_from_slice(&attn_conv_out);
        } else {
            cur.copy_from_slice(&inp_sa);
            add_scaled(cur, &attn_conv_out, 1.0);
        }

        let ffn_inp = cur.to_vec();
        let mix_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::MIX);
        let mut ffn_x = ink2_mix_host(blocks, &ffn_inp, &il.ffn_res_query, rows, 1, hidden, 1e-6).pop().unwrap();
        if let (Some(msgs), Some(ll)) = (messages, loop_l) {
            ffn_x = ink2_controls_host(&[(ffn_x.as_slice(), msgs[3].as_slice(), &ll.ctrl[3])], rows, hidden, 1e-6)?.pop().ok_or("missing ffn control")?;
        }
        rms(&mut ffn_x, &il.ffn_norm, cfg.eps);
        drop(mix_span);
        // one workspace for every visit of a pass: the expert scratch buffers are reused, not allocated per layer
        let moe_out = self.moe_forward(slot, &il.moe, &ffn_x, ws)?;
        let mut ffn_conv_out = vec![0.0f32; rows * hidden];
        {
            let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            for r in 0..rows {
                let first = tables[r * self.stride];
                let seq = store.map.get_mut(&first).ok_or("missing seq state")?;
                let rs = seq.layers[slot].as_mut().ok_or("missing ffn conv state")?;
                let cs_f = &mut rs.conv[2 * step_bytes_kv + step_bytes_h..2 * step_bytes_kv + 2 * step_bytes_h];
                let row_out = conv_step_scaled(&il.ffn_post_conv, cs_f, &moe_out[r * hidden..(r + 1) * hidden], None, 0, static_scale);
                ffn_conv_out[r * hidden..(r + 1) * hidden].copy_from_slice(&row_out);
            }
        }
        cur.copy_from_slice(&ffn_inp);
        add_scaled(cur, &ffn_conv_out, 1.0);
        Ok(())
    }

    pub(super) fn inkling2_layers(&self, x: &[f32], positions: &[usize], tables: &[i64], lengths: &[i64]) -> Result<Vec<f32>, String> {
        let (cfg, model) = (&self.cfg, self.inkling2.as_deref().ok_or("Inkling2 weights missing")?);
        let ic = cfg.inkling2.as_ref().ok_or("Inkling2 config missing")?;
        let rows = positions.len();
        let mut cur = x.to_vec();
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut visit = 0usize;
        let mut ws = compute::ProjectionGroupWorkspace::default();
        let _layers_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::LAYERS);

        if ic.is_looped() {
            for il in 0..ic.loop_start {
                self.record_layer_tap_host(visit, &cur, rows);
                visit += 1;
                self.ink2_visit_host(il, il, &mut cur, &mut blocks, None, None, positions, tables, lengths, &mut ws)?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out = Vec::new();
            for pass in 0..ic.loop_passes {
                if pass > 0 {
                    bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    bank_out = cur.clone();
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                }
                for ip in ic.loop_start..ic.loop_end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        ic.phys_layers + (pass - 1) * (ic.loop_end - ic.loop_start) + (ip - ic.loop_start)
                    };
                    self.record_layer_tap_host(visit, &cur, rows);
                    visit += 1;
                    if pass == 0 {
                        self.ink2_visit_host(il, ip, &mut cur, &mut blocks, None, None, positions, tables, lengths, &mut ws)?;
                    } else {
                        let ll = &model.loop_layers[ip - ic.loop_start];
                        let msgs = ink2_mix_host(&bank, &bank_out, &ll.msg_query, rows, 4, cfg.hidden, 1e-6);
                        self.ink2_visit_host(il, ip, &mut cur, &mut blocks, Some(&msgs), Some(ll), positions, tables, lengths, &mut ws)?;
                    }
                }
            }
            for il in ic.loop_end..ic.phys_layers {
                self.record_layer_tap_host(visit, &cur, rows);
                visit += 1;
                self.ink2_visit_host(il, il, &mut cur, &mut blocks, None, None, positions, tables, lengths, &mut ws)?;
            }
        } else {
            for il in 0..ic.phys_layers {
                self.record_layer_tap_host(visit, &cur, rows);
                visit += 1;
                self.ink2_visit_host(il, il, &mut cur, &mut blocks, None, None, positions, tables, lengths, &mut ws)?;
            }
        }

        cur = ink2_mix_host(&blocks, &cur, &model.output_res_query, rows, 1, cfg.hidden, 1e-6).pop().unwrap();
        self.norm(&mut cur, &self.final_norm);
        self.record_layer_tap_host(visit, &cur, rows);
        Ok(cur)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::backend::Backend;
    use std::sync::Arc;

    enum KvVal {
        Str(String),
        U32(u32),
        F32(f32),
        Bool(bool),
        Bools(Vec<bool>),
    }

    struct GgufTensor {
        name: String,
        dims: Vec<u64>,
        tt: u32,
        data: Vec<u8>,
    }

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_bytes(kvs: Vec<(&str, KvVal)>, tensors: Vec<GgufTensor>) -> Vec<u8> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            write_gguf_str(&mut hdr, k);
            match v {
                KvVal::Str(s) => {
                    hdr.extend_from_slice(&8u32.to_le_bytes());
                    write_gguf_str(&mut hdr, &s);
                }
                KvVal::U32(x) => {
                    hdr.extend_from_slice(&4u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::F32(x) => {
                    hdr.extend_from_slice(&6u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
                KvVal::Bool(b) => {
                    hdr.extend_from_slice(&7u32.to_le_bytes());
                    hdr.push(u8::from(b));
                }
                KvVal::Bools(bs) => {
                    hdr.extend_from_slice(&9u32.to_le_bytes());
                    hdr.extend_from_slice(&7u32.to_le_bytes());
                    hdr.extend_from_slice(&(bs.len() as u64).to_le_bytes());
                    for b in bs {
                        hdr.push(u8::from(b));
                    }
                }
            }
        }
        let mut data = Vec::new();
        for t in tensors {
            write_gguf_str(&mut hdr, &t.name);
            hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&t.tt.to_le_bytes());
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            let off = data.len() as u64;
            hdr.extend_from_slice(&off.to_le_bytes());
            data.extend_from_slice(&t.data);
        }
        while !hdr.len().is_multiple_of(32) {
            hdr.push(0);
        }
        hdr.extend_from_slice(&data);
        hdr
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((self.0 >> 40) as i32 - 8_388_608) as f32) / 8_388_608.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    fn f32_tensor(name: &str, dims: &[u64], vals: &[f32]) -> GgufTensor {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        GgufTensor { name: name.into(), dims: dims.to_vec(), tt: 0, data }
    }

    fn q8_0_tensor(name: &str, dims: &[u64], vals: &[f32]) -> GgufTensor {
        assert!(vals.len().is_multiple_of(32));
        let mut data = Vec::with_capacity((vals.len() / 32) * 34);
        for blk in vals.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let id = d.recip();
            data.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &v in blk {
                data.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        GgufTensor { name: name.into(), dims: dims.to_vec(), tt: 8, data }
    }

    #[test]
    fn inkling2_loop_device_matches_host_and_taps() {
        let mut rng = Lcg(0x55aa_1234);
        let (hid, heads, kv_heads, hd) = (32usize, 4usize, 2usize, 8usize);
        let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
        let (d_rel, extent, taps, swa_win) = (4usize, 8usize, 3usize, 4usize);
        let (phys_layers, loop_start, loop_end, loop_passes, attn_res_block, gate_rank) = (6usize, 2usize, 4usize, 2usize, 2usize, 8usize);
        let (routed, used, ff_exp) = (4usize, 2usize, 32usize);
        let (vocab_padded, vocab_unpadded) = (32usize, 28usize);
        let window_flags = vec![true, false, true, false, true, false];

        let kvs = vec![
            ("general.architecture", KvVal::Str("inkling2_loop".into())),
            ("inkling2_loop.block_count", KvVal::U32(phys_layers as u32)),
            ("inkling2_loop.embedding_length", KvVal::U32(hid as u32)),
            ("inkling2_loop.feed_forward_length", KvVal::U32(ff_exp as u32)),
            ("inkling2_loop.attention.head_count", KvVal::U32(heads as u32)),
            ("inkling2_loop.attention.head_count_kv", KvVal::U32(kv_heads as u32)),
            ("inkling2_loop.attention.key_length", KvVal::U32(hd as u32)),
            ("inkling2_loop.attention.value_length", KvVal::U32(hd as u32)),
            ("inkling2_loop.attention.layer_norm_rms_epsilon", KvVal::F32(1e-5)),
            ("inkling2_loop.attention.sliding_window", KvVal::U32(swa_win as u32)),
            ("inkling2_loop.attention.sliding_window_pattern", KvVal::Bools(window_flags.clone())),
            ("inkling2_loop.attention.relative_extent", KvVal::U32(extent as u32)),
            ("inkling2_loop.attention.relative_length", KvVal::U32(d_rel as u32)),
            ("inkling2_loop.attention.qk_clip", KvVal::F32(16.0)),
            ("inkling2_loop.attention.relative_clip", KvVal::F32(16.0)),
            ("inkling2_loop.attention.log_scale_floor", KvVal::U32(2)),
            ("inkling2_loop.attention.log_scale_alpha", KvVal::F32(0.25)),
            ("inkling2_loop.attn_res.block_size", KvVal::U32(attn_res_block as u32)),
            ("inkling2_loop.shortconv.l_cache", KvVal::U32(taps as u32)),
            ("inkling2_loop.expert_count", KvVal::U32(routed as u32)),
            ("inkling2_loop.expert_used_count", KvVal::U32(used as u32)),
            ("inkling2_loop.expert_feed_forward_length", KvVal::U32(ff_exp as u32)),
            ("inkling2_loop.activation.situ_beta", KvVal::F32(4.0)),
            ("inkling2_loop.activation.situ_linear_beta", KvVal::F32(25.0)),
            ("inkling2_loop.loop.start", KvVal::U32(loop_start as u32)),
            ("inkling2_loop.loop.end", KvVal::U32(loop_end as u32)),
            ("inkling2_loop.loop.count", KvVal::U32(loop_passes as u32)),
            ("inkling2_loop.loop.gate_rank", KvVal::U32(gate_rank as u32)),
            ("inkling2_loop.loop.varying", KvVal::Bool(true)),
            ("inkling2_loop.vocab_size", KvVal::U32(vocab_padded as u32)),
            ("inkling2_loop.vocab_size_unpadded", KvVal::U32(vocab_unpadded as u32)),
            ("inkling2_loop.final_logit_softcapping", KvVal::F32(30.0)),
            ("inkling2_loop.rope.freq_base", KvVal::F32(10000.0)),
        ];

        let mut tensors = vec![
            f32_tensor("token_embd.weight", &[hid as u64, vocab_padded as u64], &rng.vec(vocab_padded * hid, 0.2)),
            f32_tensor("output.weight", &[hid as u64, vocab_padded as u64], &rng.vec(vocab_padded * hid, 0.2)),
            f32_tensor("output_norm.weight", &[hid as u64], &vec![1.0; hid]),
            f32_tensor("output_res_query.weight", &[hid as u64], &rng.vec(hid, 0.2)),
        ];
        for (i, &is_swa) in window_flags.iter().enumerate() {
            let p = format!("blk.{i}");
            if i > 0 {
                let nq = if is_swa { 1 } else { 3 };
                tensors.push(f32_tensor(&format!("{p}.attn_res_query.weight"), &[hid as u64, nq as u64], &rng.vec(nq * hid, 0.2)));
            }
            if is_swa {
                tensors.push(f32_tensor(&format!("{p}.attn_norm.weight"), &[hid as u64], &vec![1.0; hid]));
            } else {
                tensors.push(f32_tensor(&format!("{p}.attn_q_inp_norm.weight"), &[hid as u64], &vec![1.0; hid]));
                tensors.push(f32_tensor(&format!("{p}.attn_k_inp_norm.weight"), &[hid as u64], &vec![1.0; hid]));
                tensors.push(f32_tensor(&format!("{p}.attn_v_inp_norm.weight"), &[hid as u64], &vec![1.0; hid]));
                tensors.push(f32_tensor(&format!("{p}.attn_k_conv_proj.weight"), &[hid as u64, (taps * kv_heads) as u64], &rng.vec(taps * kv_heads * hid, 0.15)));
                tensors.push(f32_tensor(&format!("{p}.attn_v_conv_proj.weight"), &[hid as u64, (taps * kv_heads) as u64], &rng.vec(taps * kv_heads * hid, 0.15)));
            }
            let cur_ext = if is_swa { swa_win } else { extent };
            tensors.extend([
                f32_tensor(&format!("{p}.attn_q.weight"), &[hid as u64, q_dim as u64], &rng.vec(q_dim * hid, 0.15)),
                f32_tensor(&format!("{p}.attn_k.weight"), &[hid as u64, kv_dim as u64], &rng.vec(kv_dim * hid, 0.15)),
                f32_tensor(&format!("{p}.attn_v.weight"), &[hid as u64, kv_dim as u64], &rng.vec(kv_dim * hid, 0.15)),
                f32_tensor(&format!("{p}.attn_rel.weight"), &[hid as u64, (heads * d_rel) as u64], &rng.vec(heads * d_rel * hid, 0.15)),
                f32_tensor(&format!("{p}.attn_output.weight"), &[q_dim as u64, hid as u64], &rng.vec(hid * q_dim, 0.15)),
                f32_tensor(&format!("{p}.attn_gate.weight"), &[hid as u64, q_dim as u64], &rng.vec(q_dim * hid, 0.15)),
                f32_tensor(&format!("{p}.attn_sink_proj.weight"), &[hid as u64, heads as u64], &rng.vec(heads * hid, 0.15)),
                f32_tensor(&format!("{p}.attn_q_clip.weight"), &[q_dim as u64], &vec![1.0; q_dim]),
                f32_tensor(&format!("{p}.attn_rel_clip.weight"), &[(heads * d_rel) as u64], &vec![1.0; heads * d_rel]),
                f32_tensor(&format!("{p}.attn_rel_bias.weight"), &[d_rel as u64, cur_ext as u64], &rng.vec(d_rel * cur_ext, 0.15)),
                f32_tensor(&format!("{p}.attn_k_conv.weight"), &[taps as u64, kv_dim as u64], &rng.vec(taps * kv_dim, 0.15)),
                f32_tensor(&format!("{p}.attn_v_conv.weight"), &[taps as u64, kv_dim as u64], &rng.vec(taps * kv_dim, 0.15)),
                f32_tensor(&format!("{p}.attn_post_conv.weight"), &[taps as u64, hid as u64], &rng.vec(taps * hid, 0.15)),
                f32_tensor(&format!("{p}.ffn_post_conv.weight"), &[taps as u64, hid as u64], &rng.vec(taps * hid, 0.15)),
                f32_tensor(&format!("{p}.ffn_res_query.weight"), &[hid as u64], &rng.vec(hid, 0.2)),
                f32_tensor(&format!("{p}.ffn_norm.weight"), &[hid as u64], &vec![1.0; hid]),
                f32_tensor(&format!("{p}.ffn_gate_inp.weight"), &[hid as u64, routed as u64], &rng.vec(routed * hid, 0.2)),
                f32_tensor(&format!("{p}.exp_probs_b.bias"), &[routed as u64], &rng.vec(routed, 0.05)),
                q8_0_tensor(&format!("{p}.ffn_gate_up_exps.weight"), &[hid as u64, (2 * ff_exp) as u64, routed as u64], &rng.vec(routed * 2 * ff_exp * hid, 0.25)),
                f32_tensor(&format!("{p}.ffn_gate_up_exps.scale"), &[routed as u64], &[0.4, 0.7, 0.9, 1.1]),
                q8_0_tensor(&format!("{p}.ffn_down_exps.weight"), &[ff_exp as u64, hid as u64, routed as u64], &rng.vec(routed * hid * ff_exp, 0.25)),
                f32_tensor(&format!("{p}.ffn_down_exps.scale"), &[routed as u64], &[0.5, 0.8, 0.6, 1.2]),
            ]);
            if (loop_start..loop_end).contains(&i) {
                tensors.push(f32_tensor(&format!("{p}.loop_msg_query.weight"), &[hid as u64, 4], &rng.vec(4 * hid, 0.2)));
                for tag in ["q", "k", "v", "ffn"] {
                    tensors.push(f32_tensor(&format!("{p}.loop_{tag}_ctrl_down.weight"), &[(2 * hid) as u64, gate_rank as u64], &rng.vec(gate_rank * 2 * hid, 0.15)));
                    tensors.push(f32_tensor(&format!("{p}.loop_{tag}_ctrl_gain.weight"), &[gate_rank as u64, hid as u64], &rng.vec(hid * gate_rank, 0.15)));
                    tensors.push(f32_tensor(&format!("{p}.loop_{tag}_ctrl_forget.weight"), &[gate_rank as u64, hid as u64], &rng.vec(hid * gate_rank, 0.15)));
                }
            }
        }

        let dir = crate::tiny_models::scratch("ink2-parity");
        let path = dir.join("ink2.gguf");
        std::fs::write(&path, build_gguf_bytes(kvs, tensors)).unwrap();
        let gguf = GgufModel::load(path.to_str().unwrap(), 64, 8, 2).unwrap();
        assert_eq!(gguf.config().vocab, vocab_unpadded);
        let total_slots = gguf.config().layers;
        assert_eq!(total_slots, 8);

        let host_dec = RustDecoder::load(&gguf, "cpu").unwrap();
        let mut dev_dec = RustDecoder::load(&gguf, "cpu").unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        dev_dec.backend = Some(Arc::clone(&backend));
        let dev_ink2 = dev_dec.upload_ink2(&*backend).unwrap();
        let mut stream = backend.create_stream().unwrap();
        let mut dev_final_norm = backend.allocate_buffer(dev_dec.final_norm.weight.len() * 4).unwrap();
        stream.upload(&mut dev_final_norm, super::super::cast_f32_to_u8(&dev_dec.final_norm.weight)).unwrap();
        let mut scratch = crate::backend::BufferPool::new(backend.clone());
        let dev_kv = backend.allocate_kv_cache(total_slots, 8, gguf.block_size(), kv_heads, hd, hd, 1).unwrap();

        let taps_wanted = vec![0usize, 2, 5, total_slots];
        host_dec.set_layer_tap(&taps_wanted);
        dev_dec.set_layer_tap(&taps_wanted);

        let stride = host_dec.stride;
        let make_tables = |rows: usize| {
            let mut t = vec![-1i64; rows * stride];
            for r in 0..rows {
                t[r * stride] = 0;
            }
            t
        };

        // Step 1: prefill 2 tokens at positions [0, 1]; Step 2: decode 1 token at position 2
        for (positions, slots_u, tables, lengths) in [
            (vec![0usize, 1], vec![0usize, 1], make_tables(2), vec![1i64, 2]),
            (vec![2usize], vec![2usize], make_tables(1), vec![3i64]),
        ] {
            let rows = positions.len();
            let x_in = rng.vec(rows * hid, 0.5);
            host_dec.prepare_layer_tap(rows);
            let host_out = host_dec.inkling2_layers(&x_in, &positions, &tables, &lengths).unwrap();
            let host_tap = host_dec.take_layer_tap();

            dev_dec.prepare_layer_tap(rows);
            let mut x_buf = backend.allocate_buffer(x_in.len() * 4).unwrap();
            stream.upload(&mut x_buf, super::super::cast_f32_to_u8(&x_in)).unwrap();
            dev_dec
                .ink2_device_layers(&mut *stream, &mut scratch, &dev_ink2, &dev_final_norm, &mut x_buf, &positions, &slots_u, &tables, &lengths, &dev_kv, false)
                .unwrap();
            let mut dev_out = vec![0.0f32; x_in.len()];
            stream.download(super::super::cast_f32_to_u8_mut(&mut dev_out), &x_buf).unwrap();
            let dev_tap = dev_dec.take_layer_tap();

            assert_eq!(host_tap.len(), dev_tap.len());
            for (i, (&h, &d)) in host_tap.iter().zip(&dev_tap).enumerate() {
                assert!((h - d).abs() < 2e-2, "tap mismatch at {i}: host {h} dev {d}");
            }
            for (i, (&h, &d)) in host_out.iter().zip(&dev_out).enumerate() {
                assert!((h - d).abs() < 2e-2, "output mismatch at {i}: host {h} dev {d}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

