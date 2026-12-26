//! Inkling 2 / Inkling2-Loop all-GPU device pass (`inkling2_device_layers`).

use super::{
    cast_f32_to_u8, DeltaPlanRun, DeviceExpert, DeviceMoe, DeviceMoeDevice, DeviceMoeFast, RustDecoder,
};
use crate::backend::{Backend, BufferPool, DeviceBuffer, DeviceKvCache, DeviceWeight, QuantType, RelAttnParams, Stream};
use crate::compute::Linear;

pub(super) struct DeviceInk2LoopCtrl {
    pub(super) down: DeviceWeight,
    pub(super) gain: DeviceWeight,
    pub(super) forget: DeviceWeight,
}

pub(super) struct DeviceInk2LoopLayer {
    pub(super) msg_query: DeviceBuffer,
    pub(super) ctrl: [DeviceInk2LoopCtrl; 4],
}

pub(super) struct DeviceInk2Layer {
    pub(super) is_swa: bool,
    pub(super) extent: usize,
    pub(super) attn_res_query: Option<DeviceBuffer>,
    pub(super) attn_norm: Option<DeviceBuffer>,
    pub(super) attn_q_inp_norm: Option<DeviceBuffer>,
    pub(super) attn_k_inp_norm: Option<DeviceBuffer>,
    pub(super) attn_v_inp_norm: Option<DeviceBuffer>,
    pub(super) k_conv_proj: Option<DeviceWeight>,
    pub(super) v_conv_proj: Option<DeviceWeight>,
    pub(super) q: DeviceWeight,
    pub(super) k: DeviceWeight,
    pub(super) v: DeviceWeight,
    pub(super) r: DeviceWeight,
    pub(super) o: DeviceWeight,
    pub(super) attn_gate: DeviceWeight,
    pub(super) sink_proj: DeviceWeight,
    pub(super) q_clip: DeviceBuffer,
    pub(super) rel_clip: DeviceBuffer,
    pub(super) profile: DeviceBuffer,
    pub(super) k_conv: DeviceBuffer,
    pub(super) v_conv: DeviceBuffer,
    pub(super) attn_post_conv: DeviceBuffer,
    pub(super) ffn_post_conv: DeviceBuffer,
    pub(super) ffn_res_query: DeviceBuffer,
    pub(super) ffn_norm: DeviceBuffer,
    pub(super) moe: DeviceMoe,
    pub(super) ones_hd: DeviceBuffer,
}

pub(super) struct DeviceInk2 {
    pub(super) output_res_query: DeviceBuffer,
    pub(super) layers: Vec<DeviceInk2Layer>,
    pub(super) loop_layers: Vec<DeviceInk2LoopLayer>,
}

fn upload_dev_vec(backend: &dyn Backend, stream: &mut dyn Stream, data: &[f32]) -> Result<DeviceBuffer, String> {
    let mut buf = backend.allocate_buffer(data.len().max(1) * 4).map_err(|e| e.to_string())?;
    if !data.is_empty() {
        stream.upload(&mut buf, cast_f32_to_u8(data)).map_err(|e| e.to_string())?;
    }
    Ok(buf)
}

fn upload_dev_linear(backend: &dyn Backend, name: &str, l: &Linear) -> Result<DeviceWeight, String> {
    if let Some((kind, raw)) = l.packed_weights() {
        let q = QuantType::from_gguf_type_id(kind);
        crate::backend::set_next_nvfp4_input_scale(l.input_scale);
        let res = backend
            .upload_weight_scaled(name, raw, q, l.rows, l.cols, l.bias.as_deref(), l.scale)
            .map_err(|e| e.to_string());
        crate::backend::set_next_nvfp4_input_scale(0.0);
        res
    } else {
        backend
            .upload_weight_scaled(name, cast_f32_to_u8(&l.weight.data), QuantType::F32, l.rows, l.cols, l.bias.as_deref(), l.scale)
            .map_err(|e| e.to_string())
    }
}

impl RustDecoder {
    pub(super) fn ink2_state_sizes(&self) -> [usize; 4] {
        let Some(ic) = self.cfg.inkling2.as_ref() else {
            return [0; 4];
        };
        let keep = ic.conv_taps.saturating_sub(1);
        let kv_dim = self.cfg.kv_heads * self.cfg.head_dim;
        [kv_dim * keep * 4, kv_dim * keep * 4, self.cfg.hidden * keep * 4, self.cfg.hidden * keep * 4]
    }

    pub(super) fn ink2_layer_bytes(&self) -> usize {
        self.ink2_state_sizes().iter().sum::<usize>().next_multiple_of(256)
    }

    pub(super) fn ink2_device_possible(&self, backend: &dyn Backend) -> bool {
        let (Some(ic), Some(model)) = (self.cfg.inkling2.as_ref(), self.inkling2.as_deref()) else {
            return false;
        };
        if self.par.is_some()
            || std::env::var("FLLM_INKLING").is_ok_and(|v| v.eq_ignore_ascii_case("host"))
            || self.kv_kind != 1
            || !backend.moe_device_available()
        {
            return false;
        }
        let stream_ok = backend
            .create_stream()
            .is_ok_and(|s| s.supports_inkling2() && s.supports_glu_clamped() && s.supports_attention_gate());
        if !stream_ok {
            return false;
        }
        let hid = self.cfg.hidden;
        let ff = ic.ff_exp;
        model.layers.iter().all(|il| {
            let exps = &il.moe.experts;
            !exps.is_empty() && {
                let qg = exps[0].gate.as_ref().and_then(|g| g.packed_weights().map(|(k, _)| QuantType::from_gguf_type_id(k)));
                let qu = exps[0].up.packed_weights().map(|(k, _)| QuantType::from_gguf_type_id(k));
                let qd = exps[0].down.packed_weights().map(|(k, _)| QuantType::from_gguf_type_id(k));
                match (qg, qu, qd) {
                    (Some(g), Some(u), Some(d)) => {
                        [16usize, 64].iter().all(|&b| {
                            backend.moe_grouped_supported(g, hid, b)
                                && backend.moe_grouped_supported(u, hid, b)
                                && backend.moe_grouped_supported(d, ff, b)
                        })
                    }
                    _ => false,
                }
            }
        })
    }

    pub(super) fn upload_ink2(&self, backend: &dyn Backend) -> Result<DeviceInk2, String> {
        let ic = self.cfg.inkling2.as_ref().ok_or("not an Inkling2 model")?;
        let model = self.inkling2.as_deref().ok_or("Inkling2 weights missing")?;
        let mut stream = backend.create_stream().map_err(|e| e.to_string())?;
        let output_res_query = upload_dev_vec(backend, &mut *stream, &model.output_res_query)?;
        let ones_host = vec![1.0f32; self.cfg.head_dim];
        let mut layers = Vec::with_capacity(model.layers.len());
        for (i, il) in model.layers.iter().enumerate() {
            let moe = &il.moe;
            let pack_proj = |proj: &str, ls: Vec<&Linear>| -> Result<(Vec<DeviceWeight>, bool), String> {
                let l0 = ls.first().ok_or("empty expert projection")?;
                if let Some((k0, _)) = l0.packed_weights() {
                    let mut slices = Vec::with_capacity(ls.len());
                    for l in &ls {
                        let (_, bytes) = l.packed_weights().ok_or("missing packed weight")?;
                        slices.push((bytes, l.bias.as_deref()));
                    }
                    let q = QuantType::from_gguf_type_id(k0);
                    if let Some(mut uploaded) = backend
                        .upload_expert_projection(&format!("blk.{i}.{proj}"), &slices, q, l0.rows, l0.cols)
                        .map_err(|e| e.to_string())?
                    {
                        for (dw, sl) in uploaded.iter_mut().zip(&ls) {
                            dw.scale = sl.scale;
                        }
                        return Ok((uploaded, true));
                    }
                }
                let uploaded = ls
                    .iter()
                    .enumerate()
                    .map(|(e, sl)| upload_dev_linear(backend, &format!("blk.{i}.exp{e}.{proj}"), sl))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((uploaded, false))
            };
            let gs_vec: Vec<&Linear> = moe.experts.iter().filter_map(|e| e.gate.as_ref()).collect();
            let us_vec: Vec<&Linear> = moe.experts.iter().map(|e| &e.up).collect();
            let ds_vec: Vec<&Linear> = moe.experts.iter().map(|e| &e.down).collect();
            let (g_dev, g_sep) = pack_proj("gate", gs_vec)?;
            let (u_dev, u_sep) = pack_proj("up", us_vec)?;
            let (d_dev, d_sep) = pack_proj("down", ds_vec)?;
            let kinds = [g_dev[0].quant_type, u_dev[0].quant_type, d_dev[0].quant_type];
            let gate_tbl = {
                let g_refs: Vec<&DeviceWeight> = g_dev.iter().collect();
                backend.upload_pointer_table(&g_refs).map_err(|e| e.to_string())?
            };
            let up_tbl = {
                let u_refs: Vec<&DeviceWeight> = u_dev.iter().collect();
                backend.upload_pointer_table(&u_refs).map_err(|e| e.to_string())?
            };
            let down_tbl = {
                let d_refs: Vec<&DeviceWeight> = d_dev.iter().collect();
                backend.upload_pointer_table(&d_refs).map_err(|e| e.to_string())?
            };
            let g_sc: Vec<f32> = moe.experts.iter().filter_map(|e| e.gate.as_ref().map(|g| g.scale)).collect();
            let u_sc: Vec<f32> = moe.experts.iter().map(|e| e.up.scale).collect();
            let d_sc: Vec<f32> = moe.experts.iter().map(|e| e.down.scale).collect();
            let mut up_scales_buf = |sc: &[f32], sep: bool| -> Result<Option<DeviceBuffer>, String> {
                if sep && sc.iter().any(|&v| v != 1.0) {
                    upload_dev_vec(backend, &mut *stream, sc).map(Some)
                } else {
                    Ok(None)
                }
            };
            let same_gu = (!g_sep && !u_sep) || g_sc == u_sc;
            let experts: Vec<Option<DeviceExpert>> = g_dev
                .into_iter()
                .zip(u_dev)
                .zip(d_dev)
                .map(|((gate, up), down)| Some(DeviceExpert { gate: Some(gate), up, down }))
                .collect();
            let fast = DeviceMoeFast {
                router: upload_dev_linear(backend, &format!("blk.{i}.ffn_gate_inp"), &moe.router)?,
                gate: Some(gate_tbl),
                up: up_tbl,
                down: down_tbl,
                gate_bias: None,
                up_bias: None,
                down_bias: None,
                gate_scales: up_scales_buf(&g_sc, g_sep)?,
                up_scales: up_scales_buf(&u_sc, u_sep)?,
                down_scales: up_scales_buf(&d_sc, d_sep)?,
                same_gate_up_scales: same_gu,
                kinds,
                ff: ic.ff_exp,
                dp4a: backend.moe_linear_scales_supported()
                    && !(kinds[0].to_gguf_type_id() == 14 && g_sep)
                    && !(kinds[1].to_gguf_type_id() == 14 && u_sep)
                    && !(kinds[2].to_gguf_type_id() == 14 && d_sep)
                    && backend.moe_linear_supported(kinds[0], self.cfg.hidden)
                    && backend.moe_linear_supported(kinds[1], self.cfg.hidden)
                    && backend.moe_linear_supported(kinds[2], ic.ff_exp),
                device: Some(DeviceMoeDevice {
                    route: self.device_route(moe),
                    bias: moe.bias.as_ref().map(|b| upload_dev_vec(backend, &mut *stream, b)).transpose()?,
                    shared_gate: None,
                    grouped: true,
                    latent: None,
                }),
            };
            layers.push(DeviceInk2Layer {
                is_swa: il.is_swa,
                extent: il.extent,
                attn_res_query: il.attn_res_query.as_ref().map(|v| upload_dev_vec(backend, &mut *stream, v)).transpose()?,
                attn_norm: il.attn_norm.as_ref().map(|v| upload_dev_vec(backend, &mut *stream, v)).transpose()?,
                attn_q_inp_norm: il.attn_q_inp_norm.as_ref().map(|v| upload_dev_vec(backend, &mut *stream, v)).transpose()?,
                attn_k_inp_norm: il.attn_k_inp_norm.as_ref().map(|v| upload_dev_vec(backend, &mut *stream, v)).transpose()?,
                attn_v_inp_norm: il.attn_v_inp_norm.as_ref().map(|v| upload_dev_vec(backend, &mut *stream, v)).transpose()?,
                k_conv_proj: il.k_conv_proj.as_ref().map(|w| upload_dev_linear(backend, &format!("blk.{i}.attn_k_conv_proj"), w)).transpose()?,
                v_conv_proj: il.v_conv_proj.as_ref().map(|w| upload_dev_linear(backend, &format!("blk.{i}.attn_v_conv_proj"), w)).transpose()?,
                q: upload_dev_linear(backend, &format!("blk.{i}.attn_q"), &il.q)?,
                k: upload_dev_linear(backend, &format!("blk.{i}.attn_k"), &il.k)?,
                v: upload_dev_linear(backend, &format!("blk.{i}.attn_v"), &il.v)?,
                r: upload_dev_linear(backend, &format!("blk.{i}.attn_rel"), &il.r)?,
                o: upload_dev_linear(backend, &format!("blk.{i}.attn_output"), &il.o)?,
                attn_gate: upload_dev_linear(backend, &format!("blk.{i}.attn_gate"), &il.attn_gate)?,
                sink_proj: upload_dev_linear(backend, &format!("blk.{i}.attn_sink_proj"), &il.sink_proj)?,
                q_clip: upload_dev_vec(backend, &mut *stream, &il.q_clip)?,
                rel_clip: upload_dev_vec(backend, &mut *stream, &il.rel_clip)?,
                profile: upload_dev_vec(backend, &mut *stream, &il.profile)?,
                k_conv: upload_dev_vec(backend, &mut *stream, &il.k_conv.weights)?,
                v_conv: upload_dev_vec(backend, &mut *stream, &il.v_conv.weights)?,
                attn_post_conv: upload_dev_vec(backend, &mut *stream, &il.attn_post_conv.weights)?,
                ffn_post_conv: upload_dev_vec(backend, &mut *stream, &il.ffn_post_conv.weights)?,
                ffn_res_query: upload_dev_vec(backend, &mut *stream, &il.ffn_res_query)?,
                ffn_norm: upload_dev_vec(backend, &mut *stream, &il.ffn_norm)?,
                moe: DeviceMoe { experts, shared: None, fast: Some(fast), slots: None },
                ones_hd: upload_dev_vec(backend, &mut *stream, &ones_host)?,
            });
        }
        let mut loop_layers = Vec::with_capacity(model.loop_layers.len());
        for (idx, ll) in model.loop_layers.iter().enumerate() {
            let p = format!("blk.{}", ic.loop_start + idx);
            let tags = ["q", "k", "v", "ffn"];
            let up_ctrl = |c: usize| -> Result<DeviceInk2LoopCtrl, String> {
                Ok(DeviceInk2LoopCtrl {
                    down: upload_dev_linear(backend, &format!("{p}.loop_{}_ctrl_down", tags[c]), &ll.ctrl[c].down)?,
                    gain: upload_dev_linear(backend, &format!("{p}.loop_{}_ctrl_gain", tags[c]), &ll.ctrl[c].gain)?,
                    forget: upload_dev_linear(backend, &format!("{p}.loop_{}_ctrl_forget", tags[c]), &ll.ctrl[c].forget)?,
                })
            };
            loop_layers.push(DeviceInk2LoopLayer {
                msg_query: upload_dev_vec(backend, &mut *stream, &ll.msg_query)?,
                ctrl: [up_ctrl(0)?, up_ctrl(1)?, up_ctrl(2)?, up_ctrl(3)?],
            });
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(DeviceInk2 { output_res_query, layers, loop_layers })
    }

    fn ink2_control_device(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        cur: &DeviceBuffer,
        msg: &DeviceBuffer,
        ctrl: &DeviceInk2LoopCtrl,
        rows: usize,
    ) -> Result<DeviceBuffer, String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let rank = ctrl.down.rows;
        let fused_ok = stream.supports_ink2_loop_ctrl()
            && ctrl.down.quant_type == QuantType::F32
            && ctrl.gain.quant_type == QuantType::F32
            && ctrl.forget.quant_type == QuantType::F32
            && ctrl.down.bias.is_none()
            && ctrl.gain.bias.is_none()
            && ctrl.forget.bias.is_none()
            && ctrl.down.scale == 1.0
            && ctrl.gain.scale == 1.0
            && ctrl.forget.scale == 1.0;
        if fused_ok {
            let mut work = scratch.acquire(rows * (rank + 2) * 4).map_err(err)?;
            let mut out = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream
                .ink2_loop_ctrl(&mut out, cur, msg, &ctrl.down, &ctrl.gain, &ctrl.forget, &mut work, rows, hidden, rank, 1e-6)
                .map_err(err)?;
            scratch.recycle(work);
            return Ok(out);
        }
        let mut pair = scratch.acquire(rows * 2 * hidden * 4).map_err(err)?;
        stream.ink2_pair_norm(&mut pair, cur, msg, rows, hidden, 1e-6).map_err(err)?;
        let mut gate = scratch.acquire(rows * rank * 4).map_err(err)?;
        stream.quantized_linear(&mut gate, &pair, &ctrl.down, None).map_err(err)?;
        scratch.recycle(pair);

        let mut gain_pre = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.quantized_linear(&mut gain_pre, &gate, &ctrl.gain, None).map_err(err)?;

        let mut forget_pre = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.quantized_linear(&mut forget_pre, &gate, &ctrl.forget, None).map_err(err)?;
        scratch.recycle(gate);

        let mut out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.ink2_blend(&mut out, cur, msg, &forget_pre, &gain_pre, rows * hidden).map_err(err)?;
        scratch.recycle(gain_pre);
        scratch.recycle(forget_pre);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn ink2_visit_device(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        di: &DeviceInk2,
        slot: usize,
        phys: usize,
        cur: &mut DeviceBuffer,
        blocks: &mut Vec<DeviceBuffer>,
        messages: Option<&DeviceBuffer>, // [4 * rows, hidden]
        loop_l: Option<&DeviceInk2LoopLayer>,
        slots: &[usize],
        tables: &[i64],
        lengths: &[i64],
        plan: &[DeltaPlanRun],
        ckpt: (&[u64], usize),
        dev_kv: &DeviceKvCache,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let cfg = &self.cfg;
        let ic = cfg.inkling2.as_ref().ok_or("Inkling2 config missing")?;
        let dl = &di.layers[phys];
        let (rows, hidden) = (lengths.len(), cfg.hidden);
        let (heads, kv_heads, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
        let static_scale = ((ic.conv_taps + 1) as f32).sqrt().recip();
        let dyn_scale = ((2 * ic.conv_taps + 1) as f32).sqrt().recip();

        let sizes = self.ink2_state_sizes();
        let base = slot * self.ink2_layer_bytes();
        let (off_k, off_v, off_a, off_f) = (base, base + sizes[0], base + sizes[0] + sizes[1], base + sizes[0] + sizes[1] + sizes[2]);
        let resets = self.delta_claim(slot, plan)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> = plan
            .iter()
            .zip(&resets)
            .map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset })
            .collect();

        let mut inp_sa = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.copy_buffer(&mut inp_sa, cur).map_err(err)?;

        let mut raw_inputs = if let Some(rq) = &dl.attn_res_query {
            let nq = if dl.is_swa { 1 } else { 3 };
            let mut mixed = scratch.acquire(nq * rows * hidden * 4).map_err(err)?;
            let mut states: Vec<&DeviceBuffer> = blocks.iter().collect();
            states.push(&inp_sa);
            stream.ink2_mix(&mut mixed, &states, rq, rows, nq, hidden, 1e-6).map_err(err)?;
            let mut outs = Vec::with_capacity(3);
            if dl.is_swa {
                for _ in 0..3 {
                    outs.push(scratch.acquire(rows * hidden * 4).map_err(err)?);
                }
                stream.copy_buffer(&mut outs[0], &mixed).map_err(err)?;
                stream.copy_buffer(&mut outs[1], &mixed).map_err(err)?;
                stream.copy_buffer(&mut outs[2], &mixed).map_err(err)?;
            } else {
                for j in 0..3 {
                    let mut b = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    let slice = mixed.slice(j * rows * hidden * 4, rows * hidden * 4).map_err(err)?;
                    stream.copy_buffer(&mut b, &slice).map_err(err)?;
                    outs.push(b);
                }
            }
            scratch.recycle(mixed);
            outs
        } else {
            let mut outs = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut b = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.copy_buffer(&mut b, &inp_sa).map_err(err)?;
                outs.push(b);
            }
            outs
        };

        if let (Some(msgs), Some(ll)) = (messages, loop_l) {
            for (j, inp) in raw_inputs.iter_mut().enumerate() {
                let msg_j = msgs.slice(j * rows * hidden * 4, rows * hidden * 4).map_err(err)?;
                let blended = self.ink2_control_device(stream, scratch, inp, &msg_j, &ll.ctrl[j], rows)?;
                let old = std::mem::replace(inp, blended);
                scratch.recycle(old);
            }
        }

        let mut inputs = Vec::with_capacity(3);
        if dl.is_swa {
            let nw = dl.attn_norm.as_ref().ok_or("missing swa attn_norm")?;
            if messages.is_some() {
                for raw in raw_inputs.drain(..) {
                    let mut normed = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    stream.rms_norm(&mut normed, &raw, nw, cfg.eps).map_err(err)?;
                    scratch.recycle(raw);
                    inputs.push(normed);
                }
            } else {
                let raw0 = raw_inputs.remove(0);
                for raw in raw_inputs.drain(..) {
                    scratch.recycle(raw);
                }
                let mut n0 = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.rms_norm(&mut n0, &raw0, nw, cfg.eps).map_err(err)?;
                scratch.recycle(raw0);
                inputs.push(n0);
            }
        } else {
            let norms = [
                dl.attn_q_inp_norm.as_ref().ok_or("missing q_inp_norm")?,
                dl.attn_k_inp_norm.as_ref().ok_or("missing k_inp_norm")?,
                dl.attn_v_inp_norm.as_ref().ok_or("missing v_inp_norm")?,
            ];
            for (raw, nw) in raw_inputs.drain(..).zip(norms) {
                let mut normed = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.rms_norm(&mut normed, &raw, nw, cfg.eps).map_err(err)?;
                scratch.recycle(raw);
                inputs.push(normed);
            }
        }
        let in_q = &inputs[0];
        let in_k = if inputs.len() == 1 { &inputs[0] } else { &inputs[1] };
        let in_v = if inputs.len() == 1 { &inputs[0] } else { &inputs[2] };

        let mut q_raw = scratch.acquire(rows * q_dim * 4).map_err(err)?;
        let mut q = scratch.acquire(rows * q_dim * 4).map_err(err)?;
        stream.quantized_linear(&mut q_raw, in_q, &dl.q, dl.q.bias.as_ref()).map_err(err)?;
        stream.ink2_clip(&mut q, &q_raw, Some(&dl.q_clip), rows * heads, hd, q_dim, ic.qk_clip).map_err(err)?;
        scratch.recycle(q_raw);

        let mut r_raw = scratch.acquire(rows * heads * ic.d_rel * 4).map_err(err)?;
        let mut r_buf = scratch.acquire(rows * heads * ic.d_rel * 4).map_err(err)?;
        stream.quantized_linear(&mut r_raw, in_q, &dl.r, dl.r.bias.as_ref()).map_err(err)?;
        stream.ink2_clip(&mut r_buf, &r_raw, Some(&dl.rel_clip), rows * heads, ic.d_rel, heads * ic.d_rel, ic.rel_clip).map_err(err)?;
        scratch.recycle(r_raw);

        let mut sinks = scratch.acquire(rows * heads * 4).map_err(err)?;
        stream.quantized_linear(&mut sinks, in_q, &dl.sink_proj, dl.sink_proj.bias.as_ref()).map_err(err)?;

        let mut gate = scratch.acquire(rows * q_dim * 4).map_err(err)?;
        stream.quantized_linear(&mut gate, in_q, &dl.attn_gate, dl.attn_gate.bias.as_ref()).map_err(err)?;

        let mut k_pre = scratch.acquire(rows * kv_dim * 4).map_err(err)?;
        let mut k_conv = scratch.acquire(rows * kv_dim * 4).map_err(err)?;
        let mut k = scratch.acquire(rows * kv_dim * 4).map_err(err)?;
        stream.quantized_linear(&mut k_pre, in_k, &dl.k, dl.k.bias.as_ref()).map_err(err)?;
        let k_dyn = match &dl.k_conv_proj {
            Some(p) => {
                let mut d = scratch.acquire(rows * kv_heads * ic.conv_taps * 4).map_err(err)?;
                stream.quantized_linear(&mut d, in_k, p, p.bias.as_ref()).map_err(err)?;
                Some(d)
            }
            None => None,
        };
        stream
            .conv_resid2_ckpt(kv_dim, ic.conv_taps, &dl.k_conv, k_dyn.as_ref(), if k_dyn.is_some() { kv_heads } else { 0 }, if k_dyn.is_some() { dyn_scale } else { static_scale }, &runs, off_k, &k_pre, &mut k_conv, ckpt.0, ckpt.1)
            .map_err(err)?;
        if let Some(kd) = k_dyn {
            scratch.recycle(kd);
        }
        scratch.recycle(k_pre);
        stream.ink2_clip(&mut k, &k_conv, None, rows * kv_heads, hd, 1, ic.qk_clip).map_err(err)?;
        scratch.recycle(k_conv);

        let mut v_pre = scratch.acquire(rows * kv_dim * 4).map_err(err)?;
        let mut v_conv = scratch.acquire(rows * kv_dim * 4).map_err(err)?;
        let mut v = scratch.acquire(rows * kv_dim * 4).map_err(err)?;
        stream.quantized_linear(&mut v_pre, in_v, &dl.v, dl.v.bias.as_ref()).map_err(err)?;
        let v_dyn = match &dl.v_conv_proj {
            Some(p) => {
                let mut d = scratch.acquire(rows * kv_heads * ic.conv_taps * 4).map_err(err)?;
                stream.quantized_linear(&mut d, in_v, p, p.bias.as_ref()).map_err(err)?;
                Some(d)
            }
            None => None,
        };
        stream
            .conv_resid2_ckpt(kv_dim, ic.conv_taps, &dl.v_conv, v_dyn.as_ref(), if v_dyn.is_some() { kv_heads } else { 0 }, if v_dyn.is_some() { dyn_scale } else { static_scale }, &runs, off_v, &v_pre, &mut v_conv, ckpt.0, ckpt.1)
            .map_err(err)?;
        if let Some(vd) = v_dyn {
            scratch.recycle(vd);
        }
        scratch.recycle(v_pre);
        stream.rms_norm(&mut v, &v_conv, &dl.ones_hd, cfg.eps).map_err(err)?;
        scratch.recycle(v_conv);

        for inp in inputs {
            scratch.recycle(inp);
        }

        stream.kv_cache_write(dev_kv, slot, slots, &k, &v).map_err(err)?;
        scratch.recycle(k);
        scratch.recycle(v);

        let mut attn_out = scratch.acquire(rows * q_dim * 4).map_err(err)?;
        let params = RelAttnParams {
            heads,
            kv_heads,
            head_dim: hd,
            d_rel: ic.d_rel,
            extent: dl.extent,
            window: if dl.is_swa { cfg.sliding_window.unwrap_or(dl.extent) } else { 0 },
            log_floor: ic.log_floor,
            log_alpha: if dl.is_swa { 0.0 } else { ic.log_alpha },
            scale: (hd as f32).sqrt().recip(),
            stride: self.stride,
            block_size: self.block_size,
        };
        stream
            .rel_attention2(&mut attn_out, &q, &r_buf, &dl.profile, Some(&sinks), dev_kv, tables, lengths, slot, &params)
            .map_err(err)?;
        scratch.recycle(q);
        scratch.recycle(r_buf);
        scratch.recycle(sinks);

        stream.sigmoid_gate_mul(&mut attn_out, &gate).map_err(err)?;
        scratch.recycle(gate);

        let mut o_out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        let mut attn_delta = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.quantized_linear(&mut o_out, &attn_out, &dl.o, dl.o.bias.as_ref()).map_err(err)?;
        scratch.recycle(attn_out);
        stream
            .conv_resid2_ckpt(hidden, ic.conv_taps, &dl.attn_post_conv, None, 0, static_scale, &runs, off_a, &o_out, &mut attn_delta, ckpt.0, ckpt.1)
            .map_err(err)?;
        scratch.recycle(o_out);

        if phys.is_multiple_of(ic.attn_res_block) {
            blocks.push(inp_sa);
            stream.copy_buffer(cur, &attn_delta).map_err(err)?;
        } else {
            stream.copy_buffer(cur, &inp_sa).map_err(err)?;
            stream.residual_add(cur, &attn_delta, 1.0).map_err(err)?;
            scratch.recycle(inp_sa);
        }
        scratch.recycle(attn_delta);

        let mut ffn_inp = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.copy_buffer(&mut ffn_inp, cur).map_err(err)?;
        let mut ffn_mix = scratch.acquire(rows * hidden * 4).map_err(err)?;
        {
            let mut states: Vec<&DeviceBuffer> = blocks.iter().collect();
            states.push(&ffn_inp);
            stream.ink2_mix(&mut ffn_mix, &states, &dl.ffn_res_query, rows, 1, hidden, 1e-6).map_err(err)?;
        }
        if let (Some(msgs), Some(ll)) = (messages, loop_l) {
            let msg3 = msgs.slice(3 * rows * hidden * 4, rows * hidden * 4).map_err(err)?;
            let blended = self.ink2_control_device(stream, scratch, &ffn_mix, &msg3, &ll.ctrl[3], rows)?;
            scratch.recycle(std::mem::replace(&mut ffn_mix, blended));
        }
        let mut ffn_normed = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.rms_norm(&mut ffn_normed, &ffn_mix, &dl.ffn_norm, cfg.eps).map_err(err)?;
        scratch.recycle(ffn_mix);

        let fast = dl.moe.fast.as_ref().ok_or("Inkling2 fast MoE missing")?;
        let dev = fast.device.as_ref().ok_or("Inkling2 device MoE missing")?;
        let moe_out = self
            .moe_device(stream, scratch, slot, &dl.moe, fast, dev, &ffn_normed, rows, None)?
            .ok_or_else(|| format!("Inkling2 layer {phys}: MoE fell back from device"))?;
        scratch.recycle(ffn_normed);

        let mut ffn_delta = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream
            .conv_resid2_ckpt(hidden, ic.conv_taps, &dl.ffn_post_conv, None, 0, static_scale, &runs, off_f, &moe_out, &mut ffn_delta, ckpt.0, ckpt.1)
            .map_err(err)?;
        scratch.recycle(moe_out);

        stream.copy_buffer(cur, &ffn_inp).map_err(err)?;
        stream.residual_add(cur, &ffn_delta, 1.0).map_err(err)?;
        scratch.recycle(ffn_inp);
        scratch.recycle(ffn_delta);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ink2_device_layers(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        di: &DeviceInk2,
        final_norm_w: &DeviceBuffer,
        cur: &mut DeviceBuffer,
        positions: &[usize],
        slots: &[usize],
        tables: &[i64],
        lengths: &[i64],
        dev_kv: &DeviceKvCache,
        recording: bool,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let cfg = &self.cfg;
        let ic = cfg.inkling2.as_ref().ok_or("Inkling2 config missing")?;
        let (rows, hidden) = (positions.len(), cfg.hidden);
        let plan = self.state_plan(cfg.layers, self.ink2_layer_bytes(), tables, lengths)?;
        let (ckpt_ptrs, ckpt_stride) = if !recording {
            self.prepare_ink2_step_checkpoints(stream, &plan)?
        } else {
            (Vec::new(), 0)
        };
        let ckpt = (ckpt_ptrs.as_slice(), ckpt_stride);
        let mut blocks: Vec<DeviceBuffer> = Vec::new();
        let mut visit = 0usize;

        if ic.is_looped() {
            for il in 0..ic.loop_start {
                if !recording {
                    self.record_layer_tap_device(visit, stream, scratch, cur, rows)?;
                }
                visit += 1;
                self.ink2_visit_device(stream, scratch, di, il, il, cur, &mut blocks, None, None, slots, tables, lengths, &plan, ckpt, dev_kv)?;
            }
            let mut prelude = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.copy_buffer(&mut prelude, cur).map_err(err)?;
            let prelude_block_cnt = blocks.len();
            let mut prelude_blocks = Vec::with_capacity(prelude_block_cnt);
            for b in &blocks {
                let mut copy = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.copy_buffer(&mut copy, b).map_err(err)?;
                prelude_blocks.push(copy);
            }
            let mut bank: Vec<DeviceBuffer> = Vec::new();
            let mut bank_out: Option<DeviceBuffer> = None;

            for pass in 0..ic.loop_passes {
                if pass > 0 {
                    for b in bank.drain(..) {
                        scratch.recycle(b);
                    }
                    if let Some(old) = bank_out.take() {
                        scratch.recycle(old);
                    }
                    let mut bo = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    stream.copy_buffer(&mut bo, cur).map_err(err)?;
                    bank_out = Some(bo);
                    let mut drained = blocks.split_off(prelude_block_cnt + 1);
                    bank.append(&mut drained);
                    for b in blocks.drain(..) {
                        scratch.recycle(b);
                    }
                    for pb in &prelude_blocks {
                        let mut copy = scratch.acquire(rows * hidden * 4).map_err(err)?;
                        stream.copy_buffer(&mut copy, pb).map_err(err)?;
                        blocks.push(copy);
                    }
                    stream.copy_buffer(cur, &prelude).map_err(err)?;
                }
                for ip in ic.loop_start..ic.loop_end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        ic.phys_layers + (pass - 1) * (ic.loop_end - ic.loop_start) + (ip - ic.loop_start)
                    };
                    if !recording {
                        self.record_layer_tap_device(visit, stream, scratch, cur, rows)?;
                    }
                    visit += 1;
                    if pass == 0 {
                        self.ink2_visit_device(stream, scratch, di, il, ip, cur, &mut blocks, None, None, slots, tables, lengths, &plan, ckpt, dev_kv)?;
                    } else {
                        let ll = &di.loop_layers[ip - ic.loop_start];
                        let bo = bank_out.as_ref().ok_or("missing bank_out")?;
                        let mut states: Vec<&DeviceBuffer> = bank.iter().collect();
                        states.push(bo);
                        let mut msgs = scratch.acquire(4 * rows * hidden * 4).map_err(err)?;
                        stream.ink2_mix(&mut msgs, &states, &ll.msg_query, rows, 4, hidden, 1e-6).map_err(err)?;
                        self.ink2_visit_device(stream, scratch, di, il, ip, cur, &mut blocks, Some(&msgs), Some(ll), slots, tables, lengths, &plan, ckpt, dev_kv)?;
                        scratch.recycle(msgs);
                    }
                }
            }
            for b in bank {
                scratch.recycle(b);
            }
            if let Some(bo) = bank_out {
                scratch.recycle(bo);
            }
            for pb in prelude_blocks {
                scratch.recycle(pb);
            }
            scratch.recycle(prelude);

            for il in ic.loop_end..ic.phys_layers {
                if !recording {
                    self.record_layer_tap_device(visit, stream, scratch, cur, rows)?;
                }
                visit += 1;
                self.ink2_visit_device(stream, scratch, di, il, il, cur, &mut blocks, None, None, slots, tables, lengths, &plan, ckpt, dev_kv)?;
            }
        } else {
            for il in 0..ic.phys_layers {
                if !recording {
                    self.record_layer_tap_device(visit, stream, scratch, cur, rows)?;
                }
                visit += 1;
                self.ink2_visit_device(stream, scratch, di, il, il, cur, &mut blocks, None, None, slots, tables, lengths, &plan, ckpt, dev_kv)?;
            }
        }

        let mut mixed = scratch.acquire(rows * hidden * 4).map_err(err)?;
        {
            let mut states: Vec<&DeviceBuffer> = blocks.iter().collect();
            states.push(cur);
            stream.ink2_mix(&mut mixed, &states, &di.output_res_query, rows, 1, hidden, 1e-6).map_err(err)?;
        }
        for b in blocks {
            scratch.recycle(b);
        }
        stream.rms_norm(cur, &mixed, final_norm_w, cfg.eps).map_err(err)?;
        scratch.recycle(mixed);
        if !recording {
            self.record_layer_tap_device(visit, stream, scratch, cur, rows)?;
        }
        Ok(())
    }
}
