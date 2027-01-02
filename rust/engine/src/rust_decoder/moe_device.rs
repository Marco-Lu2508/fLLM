//! Mixture-of-experts layers on the device without host work: router, top-k selection (softmax or sigmoid scores, selection bias, groups),
//! the expert-major sort, one grouped product per projection over all experts, the shared expert and the weighted combination.
//!
//! Nothing here reads data back, and every buffer size depends only on the number of rows (a step through such a layer is a candidate
//! for CUDA graphs, which `graph_eligible` does not accept for MoE layers yet). Layers or devices without the operations
//! (`Backend::moe_device_available`) keep the earlier paths: the softmax-only decode kernels of `moe_fast`, and routing on the host with one gated FFN per expert.

use super::*;

/// The latent-space inputs of `moe_device_rows`: the normalised input of the experts, the latent width and the slots for the up-projected buffers.
pub(super) type LatentArgs<'a> = (&'a crate::backend::DeviceBuffer, usize, &'a mut Option<(Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>)>);
use crate::backend::{moe::moe_block_for, moe::moe_sort_bytes, BufferPool, MoeGlu, MoeGrouped, MoeRoute, MoeSort, Stream};

fn moe_decode_max_rows(experts: usize, used: usize, kinds: &[crate::backend::QuantType; 3]) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *N.get_or_init(|| {
        std::env::var("FLLM_MOE_DECODE_MAX_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    });
    if let Some(n) = env {
        return n;
    }
    if kinds.iter().all(|q| matches!(q.to_gguf_type_id(), 0x8000_0110..=0x8000_0112)) {
        return 1;
    }
    if kinds
        .iter()
        .any(|q| matches!(q.to_gguf_type_id(), 10 | 11 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 40 | 42))
    {
        return 16;
    }
    // Measured on a T4 (OLMoE, 64 experts, top-8): capping the dense decode path
    // at 4 rows beats 8 at 8 concurrent streams (363-397 vs 256-304 tok/s) and
    // on the long-context cells (116-130 vs 105-123), and ties at 1 and 4.
    (experts / used.max(1)).clamp(4, 8).min(4)
}

impl RustDecoder {
    /// Routing parameters of a layer for the device router.
    pub(super) fn device_route(&self, _moe: &Moe) -> MoeRoute {
        let cfg = self.cfg.moe.as_ref().expect("MoE layer without MoE configuration");
        MoeRoute {
            sigmoid: matches!(cfg.gating, Gating::Sigmoid),
            normalize: cfg.normalize,
            scale: cfg.weight_scale,
            // LFM2-MoE's sigmoid router includes epsilon in the selected-weight denominator
            eps: if self.cfg.arch == "lfm2moe" { 1e-6 } else { 0.0 },
            groups: if cfg.groups > 1 { cfg.groups } else { 0 },
            groups_used: cfg.groups_used,
        }
    }

    /// Bytes of the per-pair intermediate buffers (`act`, `y`) one chunk of a large batch may need: batches above that are cut into chunks of
    /// rows (`FLLM_MOE_CHUNK_MB`, default 256). The result does not depend on the cut.
    fn moe_chunk_bytes() -> usize {
        static MB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MB.get_or_init(|| std::env::var("FLLM_MOE_CHUNK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&m| m > 0).unwrap_or(256)) << 20
    }

    /// A whole mixture-of-experts layer for `rows` tokens with the device operations: `None` (nothing done) when the layer does not qualify
    /// for this batch size.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_device(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        fast: &DeviceMoeFast,
        dev: &DeviceMoeDevice,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
        external_logits: Option<&crate::backend::DeviceBuffer>,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let (Some(cfg), Some(_)) = (self.cfg.moe.as_ref(), self.device_glu_mode(layer_idx)) else {
            return Ok(None);
        };
        if let Some(latent) = dev.latent.as_ref() {
            return self.moe_device_latent(stream, scratch, layer_idx, dm, fast, dev, latent, x, rows);
        }
        // the expert-parallel all-to-all dispatch on the device (FP32 grouped shape; every other shape keeps
        // the loud start refusal in `parallel::group`)
        if !stream.act_dtype().is_narrow() && self.moe_alltoall_device_fits(dm, dev) {
            return self.moe_device_alltoall(stream, scratch, layer_idx, dm, fast, dev, x, rows);
        }
        // EP + all-to-all was asked for but this shape cannot dispatch on the device: fail loudly here rather
        // than silently taking the all-reduce combine below (the group start and the layer load refuse the
        // config- and backend-level cases; this covers the runtime shapes, narrow activations and slots).
        if self.par.as_ref().is_some_and(|p| p.tp_size() > 1 && p.cfg.expert_parallel && p.cfg.ep_dispatch == crate::parallel::EpDispatch::AllToAll && p.ep_tp_size() == 1) {
            return Err("--ep-dispatch alltoall: this layer's shape does not fit the device dispatch (FP32 grouped tables, no latent space, no zero experts, softmax router, no shared-expert gate, no hot-expert slots); refusing the silent all-reduce combine, use --ep-dispatch allreduce or --device cpu".into());
        }
        // small batches through the per-slot decode kernels when the formats allow it; larger batches through the grouped GEMM
        let decode_cap = moe_decode_max_rows(cfg.experts, cfg.used, &fast.kinds);
        // a backend without grouped products (Vulkan) takes the per-pair decode kernels for every batch size
        let decode = (rows <= decode_cap || stream.moe_decode_any_rows()) && fast.dp4a && !cfg.input_scaled;
        if rows == 0 || (!decode && !dev.grouped) {
            return Ok(None);
        }
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        let saved_act = stream.act_dtype();
        let narrow = saved_act.is_narrow();
        let native_f16 = stream.act_dtype() == crate::backend::act_dtype::ActDtype::F16
            && fast.dp4a
            && fast.kinds.iter().all(|q| matches!(q.to_gguf_type_id(), 0x8000_0110..=0x8000_0112))
            && fast.gate.is_some()
            && fast.kinds[0] == fast.kinds[1]
            && fast.gate_bias.is_some() == fast.up_bias.is_some()
            && self
                .device_glu_mode(layer_idx)
                .is_some_and(|m| !matches!(m, GluMode::Clamped(_) | GluMode::Act(_) | GluMode::Plain(_)));
        let mut x_f32 = if narrow && !native_f16 {
            let mut w = scratch.acquire(rows * hidden * 4).map_err(err)?;
            stream.widen_activations(&mut w, x).map_err(err)?;
            Some(w)
        } else {
            None
        };
        let per_row = cfg.used * hidden.max(fast.ff) * 4;
        let max_rows = (Self::moe_chunk_bytes() / per_row.max(1)).max(1);
        let mut start = 0;
        while start < rows {
            let n = (rows - start).min(max_rows);
            let ext_chunk = match external_logits {
                Some(e) => Some(e.slice(start * cfg.experts * 4, n * cfg.experts * 4).map_err(err)?),
                None => None,
            };
            if native_f16 {
                let xs = x.slice(start * hidden * 2, n * hidden * 4).map_err(err)?;
                let mut os = out.slice(start * hidden * 2, n * hidden * 4).map_err(err)?;
                self.moe_device_rows(stream, scratch, layer_idx, dm, fast, dev, &xs, &xs, &mut os, n, decode, None, ext_chunk.as_ref())?;
                start += n;
                continue;
            }
            let xs = x_f32.as_ref().unwrap_or(x).slice(start * hidden * 4, n * hidden * 4).map_err(err)?;
            let mut tmp_shared_n = None;
            let x_shared = if !narrow {
                &xs
            } else if n == rows {
                x
            } else {
                let mut wn = scratch.acquire(n * hidden * 4).map_err(err)?;
                stream.narrow_activations(&mut wn, &xs).map_err(err)?;
                tmp_shared_n.insert(wn)
            };
            if narrow {
                let mut os_wide = scratch.acquire(n * hidden * 4).map_err(err)?;
                let done = self.moe_device_rows(stream, scratch, layer_idx, dm, fast, dev, &xs, x_shared, &mut os_wide, n, decode, None, ext_chunk.as_ref());
                // also after an error: the stream outlives this request, and the next one reads its activations in this type
                stream.set_act_dtype(saved_act);
                done?;
                if n == rows {
                    let mut out_mut = out.slice(0, out.size).map_err(err)?;
                    stream.narrow_activations(&mut out_mut, &os_wide).map_err(err)?;
                } else {
                    let mut out_n = scratch.acquire(n * hidden * 4).map_err(err)?;
                    stream.narrow_activations(&mut out_n, &os_wide).map_err(err)?;
                    let elem = stream.act_dtype().bytes();
                    let mut dst_slice = out.slice(start * hidden * elem, n * hidden * elem).map_err(err)?;
                    let src_slice = out_n.slice(0, n * hidden * elem).map_err(err)?;
                    stream.copy_buffer(&mut dst_slice, &src_slice).map_err(err)?;
                    scratch.recycle(out_n);
                }
                scratch.recycle(os_wide);
            } else {
                let mut os = out.slice(start * hidden * 4, n * hidden * 4).map_err(err)?;
                self.moe_device_rows(stream, scratch, layer_idx, dm, fast, dev, &xs, &xs, &mut os, n, decode, None, ext_chunk.as_ref())?;
            }
            if let Some(wn) = tmp_shared_n {
                scratch.recycle(wn);
            }
            start += n;
        }
        if let Some(w) = x_f32.take() {
            scratch.recycle(w);
        }
        Ok(Some(out))
    }

    /// `moe_device` for one chunk of rows: the result goes to `out`. On a stream with narrow activations `x` and `out` are FP32 unless every kernel of
    /// the layer takes FP16 (`native_f16`); `x_shared` is always in the type of the stream (the shared expert and its gate read it).
    #[allow(clippy::too_many_arguments)]
    fn moe_device_rows(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        fast: &DeviceMoeFast,
        dev: &DeviceMoeDevice,
        x: &crate::backend::DeviceBuffer,
        x_shared: &crate::backend::DeviceBuffer,
        out: &mut crate::backend::DeviceBuffer,
        rows: usize,
        decode: bool,
        latent: Option<LatentArgs<'_>>,
        external_logits: Option<&crate::backend::DeviceBuffer>,
    ) -> Result<(), String> {
        let (Some(cfg), Some(mode)) = (self.cfg.moe.as_ref(), self.device_glu_mode(layer_idx)) else {
            return Err("MoE layer without MoE configuration".into());
        };
        let err = |e: crate::backend::BackendError| e.to_string();
        let saved_act = stream.act_dtype();
        let native_f16 = saved_act == crate::backend::act_dtype::ActDtype::F16
            && fast.dp4a
            && fast.kinds.iter().all(|q| matches!(q.to_gguf_type_id(), 0x8000_0110..=0x8000_0112))
            && fast.gate.is_some()
            && fast.kinds[0] == fast.kinds[1]
            && fast.gate_bias.is_some() == fast.up_bias.is_some()
            && !matches!(mode, GluMode::Clamped(_) | GluMode::Act(_) | GluMode::Plain(_));
        let shared_mode = self.dense_glu_mode(layer_idx).unwrap_or(mode);
        let plain_act = act_code(self.cfg.activation);
        let (scored, k, hidden, ff) = (cfg.experts, cfg.used, self.cfg.hidden, fast.ff);
        // latent-space experts (Nemotron-H, Kimi K3): the router and the shared expert read `x` (`hidden` wide), the routed experts the projection
        // `xe` of it, `width` wide; their combination stays `width` wide and the caller projects it back up
        let (xe, width, mut latent_out) = match latent {
            Some((xe, width, extra)) => (xe, width, Some(extra)),
            None => (x, hidden, None),
        };
        // LongCat-Flash: the router also scores `zero_experts` experts without weights that return their input; the tables hold the others
        let zero = cfg.zero_experts;
        let experts = scored - zero;
        let pairs = rows * k;
        let mut logits = scratch.acquire(rows * scored * 4).map_err(err)?;
        if let Some(ext) = external_logits {
            // ZAYA: the router scores come from its own MLP (computed by the caller)
            stream.copy_buffer(&mut logits, ext).map_err(err)?;
        } else if native_f16 {
            let mut logits_narrow = scratch.acquire(rows * scored * 4).map_err(err)?;
            stream
                .quantized_linear(&mut logits_narrow, x, &fast.router, fast.router.bias.as_ref())
                .map_err(err)?;
            stream.widen_activations(&mut logits, &logits_narrow).map_err(err)?;
            scratch.recycle(logits_narrow);
        } else {
            if saved_act.is_narrow() {
                stream.set_act_dtype(crate::backend::act_dtype::ActDtype::F32);
            }
            let router_res = stream
                .quantized_linear(&mut logits, x, &fast.router, fast.router.bias.as_ref())
                .map_err(err);
            if let Err(e) = router_res {
                if saved_act.is_narrow() {
                    stream.set_act_dtype(saved_act);
                }
                return Err(e);
            }
        }
        let mut ids = scratch.acquire(pairs * 4).map_err(err)?;
        let mut weights = scratch.acquire(pairs * 4).map_err(err)?;
        stream.moe_route_ex(&logits, dev.bias.as_ref(), &mut ids, &mut weights, rows, scored, k, &dev.route).map_err(err)?;
        // The hot-expert pool (docs/moe-streaming.md section 7): a slotted layer's tables hold one
        // entry per expert, null where missing, and the kernels index them by the expert id itself
        // (no remap): a null entry is skipped with a zero output row, and the sort below drops those
        // pairs. `moe_slots_forward` only calls this whole-layer path when nothing chosen is missing,
        // so the nulls are never indexed here; the resident-only grouped run drops them in its sort.
        let slot_layer = dm.slots.as_ref();
        let mapped_ids: Option<crate::backend::DeviceBuffer> = None;
        // the weights of the zero experts leave the pairs: `zero_scale[r] * x[r]` is their whole contribution. The decode kernels index their tables by
        // id, so those pairs are redirected to expert 0 with weight 0; the sorted path skips ids beyond the local experts (their rows of `y` stay zero)
        let mut zero_scale = None;
        if zero > 0 {
            let mut zs = scratch.acquire(rows * 4).map_err(err)?;
            stream.moe_zero_fold(&mut zs, &mut ids, &mut weights, rows, k, experts, decode).map_err(err)?;
            zero_scale = Some(zs);
        }
        let table_ids: &crate::backend::DeviceBuffer = mapped_ids.as_ref().unwrap_or(&ids);
        // The tables the kernels read: the slot tables of a slotted layer, the full-layer tables otherwise.
        let (gate_tbl, up_tbl, down_tbl, gate_bias_tbl, up_bias_tbl, down_bias_tbl, gate_scales_tbl, up_scales_tbl, down_scales_tbl, local_experts) = match slot_layer {
            Some(slots) => {
                let (g, u, d) = slots.tables.as_ref().map(|t| (t.0.as_ref(), Some(&t.1), Some(&t.2))).unwrap_or((None, None, None));
                (
                    g,
                    u,
                    d,
                    slots.bias_tables.0.as_ref(),
                    slots.bias_tables.1.as_ref(),
                    slots.bias_tables.2.as_ref(),
                    slots.scale_tables.0.as_ref(),
                    slots.scale_tables.1.as_ref(),
                    slots.scale_tables.2.as_ref(),
                    scored,
                )
            }
            None => (
                fast.gate.as_ref(),
                Some(&fast.up),
                Some(&fast.down),
                fast.gate_bias.as_ref(),
                fast.up_bias.as_ref(),
                fast.down_bias.as_ref(),
                fast.gate_scales.as_ref(),
                fast.up_scales.as_ref(),
                fast.down_scales.as_ref(),
                experts,
            ),
        };
        let mut y = scratch.acquire(pairs * width * 4).map_err(err)?;
        if (zero > 0 && !decode) || slot_layer.is_some() {
            stream.zero_buffer(&mut y).map_err(err)?;
        }
        let mut temps = vec![logits];
        if decode {
            let mut act = scratch.acquire(pairs * ff * 4).map_err(err)?;
            let fuse = fast.gate.is_some()
                && fast.kinds[0] == fast.kinds[1]
                && fast.gate_bias.is_some() == fast.up_bias.is_some()
                && fast.same_gate_up_scales
                && matches!(
                    mode,
                    GluMode::Swiglu | GluMode::Geglu | GluMode::SwigluOai(..) | GluMode::Clamped(crate::backend::ClampedGlu::Situ(..))
                );
            let fused_done = if let (true, Some(gate_tbl)) = (fuse, gate_tbl) {
                let glu = match mode {
                    GluMode::Swiglu => MoeGlu { mode: 0, alpha: 0.0, limit: 0.0 },
                    GluMode::Geglu => MoeGlu { mode: 1, alpha: 0.0, limit: 0.0 },
                    GluMode::SwigluOai(alpha, limit) => MoeGlu { mode: 2, alpha, limit },
                    GluMode::Clamped(crate::backend::ClampedGlu::Situ(alpha, limit)) => MoeGlu { mode: 3, alpha, limit },
                    GluMode::Clamped(_) | GluMode::Act(_) | GluMode::Plain(_) => unreachable!(),
                };
                stream
                    .moe_linear_glu_scaled(
                        &mut act,
                        xe,
                        gate_tbl,
                        up_tbl.expect("up table"),
                        gate_bias_tbl,
                        up_bias_tbl,
                        gate_scales_tbl.or(up_scales_tbl),
                        table_ids,
                        fast.kinds[0],
                        ff,
                        width,
                        pairs,
                        k,
                        glu,
                    )
                    .map_err(err)?
            } else {
                false
            };
            if !fused_done {
                let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
                stream
                    .moe_linear_scaled(
                        &mut up,
                        xe,
                        up_tbl.expect("up table"),
                        up_bias_tbl,
                        up_scales_tbl,
                        table_ids,
                        fast.kinds[1],
                        ff,
                        width,
                        pairs,
                        k,
                    )
                    .map_err(err)?;
                if let Some(gate_tbl) = gate_tbl {
                    let mut gate = scratch.acquire(pairs * ff * 4).map_err(err)?;
                    stream
                        .moe_linear_scaled(
                            &mut gate,
                            xe,
                            gate_tbl,
                            gate_bias_tbl,
                            gate_scales_tbl,
                            table_ids,
                            fast.kinds[0],
                            ff,
                            width,
                            pairs,
                            k,
                        )
                        .map_err(err)?;
                    Self::device_glu(stream, mode, &mut act, &gate, &up)?;
                    temps.push(gate);
                } else {
                    stream.activation(&mut act, &up, plain_act).map_err(err)?;
                }
                temps.push(up);
            }
            stream
                .moe_linear_scaled(
                    &mut y,
                    &act,
                    down_tbl.expect("down table"),
                    down_bias_tbl,
                    down_scales_tbl,
                    table_ids,
                    fast.kinds[2],
                    width,
                    ff,
                    pairs,
                    1,
                )
                .map_err(err)?;
            temps.push(act);
        } else {
            self.moe_grouped_compute(
                stream,
                scratch,
                xe,
                &ids,
                Some(&weights),
                cfg.input_scaled,
                pairs,
                k,
                width,
                ff,
                local_experts,
                mode,
                plain_act,
                fast,
                gate_tbl,
                up_tbl,
                down_tbl,
                gate_bias_tbl,
                up_bias_tbl,
                down_bias_tbl,
                gate_scales_tbl,
                up_scales_tbl,
                down_scales_tbl,
                &mut y,
                &mut temps,
            )?;
        }
        if saved_act.is_narrow() && !native_f16 {
            stream.set_act_dtype(saved_act);
        }
        // the shared expert (a dense gated FFN on the same input) joins in the combination, scaled by sigmoid(g . x) when it has a gate
        let mut shared = None;
        let mut gate_scale = None;
        if let Some(sh) = dm.shared.as_ref() {
            let sh_mode = if sh.gate.is_some() { shared_mode } else { GluMode::Plain(plain_act) };
            let use_s2 = !stream.graph_capturing() && (rows > graph_max_rows() || graph_switch() == GraphSwitch::Off);
            if let Some(s2_lock) = self.backend_stream2.as_ref().filter(|_| use_s2) {
                if let Ok(mut stream2) = s2_lock.try_lock() {
                    stream2.set_act_dtype(stream.act_dtype());
                    stream2.wait_stream(stream).map_err(err)?;
                    shared = Some(Self::gated_run(&mut **stream2, scratch, sh_mode, &ExpertSrc::Device(sh), x_shared, rows)?);
                    if let Some(g) = dev.shared_gate.as_ref() {
                        let mut scale = scratch.acquire(rows * 4).map_err(err)?;
                        stream2.moe_gate_scale(&mut scale, x_shared, g, rows, hidden).map_err(err)?;
                        gate_scale = Some(scale);
                    }
                    stream.wait_stream(&mut **stream2).map_err(err)?;
                } else {
                    shared = Some(Self::gated_run(stream, scratch, sh_mode, &ExpertSrc::Device(sh), x_shared, rows)?);
                    if let Some(g) = dev.shared_gate.as_ref() {
                        let mut scale = scratch.acquire(rows * 4).map_err(err)?;
                        stream.moe_gate_scale(&mut scale, x_shared, g, rows, hidden).map_err(err)?;
                        gate_scale = Some(scale);
                    }
                }
            } else {
                shared = Some(Self::gated_run(stream, scratch, sh_mode, &ExpertSrc::Device(sh), x_shared, rows)?);
                if let Some(g) = dev.shared_gate.as_ref() {
                    let mut scale = scratch.acquire(rows * 4).map_err(err)?;
                    stream.moe_gate_scale(&mut scale, x_shared, g, rows, hidden).map_err(err)?;
                    gate_scale = Some(scale);
                }
            }
            if stream.act_dtype().is_narrow() && !native_f16 {
                if let Some(sh_buf) = shared.take() {
                    let mut wide = scratch.acquire(rows * hidden * 4).map_err(err)?;
                    stream.widen_activations(&mut wide, &sh_buf).map_err(err)?;
                    scratch.recycle(sh_buf);
                    shared = Some(wide);
                }
            }
        }
        // the experts wrote FP32 and the caller narrows the sum: a stream left in the narrow type would read these arrays as 16-bit values
        let combine_wide = saved_act.is_narrow() && !native_f16;
        if combine_wide {
            stream.set_act_dtype(crate::backend::act_dtype::ActDtype::F32);
        }
        if let Some(extra) = latent_out.take() {
            // the routed result stays in the latent space; the shared expert joins after the up projection (`moe_device_latent`)
            stream.moe_combine_ex(out, &y, (!cfg.input_scaled).then_some(&weights), None, None, rows, k, width).map_err(err)?;
            *extra = Some((shared.take(), gate_scale.take()));
            temps.extend([ids, weights, y]);
            for b in temps {
                scratch.recycle(b);
            }
            return Ok(());
        }
        if let (Some(zs), true) = (zero_scale.as_ref(), external_logits.is_some()) {
            // ZAYA: the skip class returns nothing (its pairs carry weight 0): no identity term
            let _ = zs;
            stream.moe_combine_ex(out, &y, Some(&weights), None, None, rows, k, hidden).map_err(err)?;
        } else if let Some(zs) = zero_scale {
            // no shared expert in such a router (`device_routing_ok`): its slot carries the zero experts' identity term
            stream.moe_combine_ex(out, &y, Some(&weights), Some(x), Some(&zs), rows, k, hidden).map_err(err)?;
            temps.push(zs);
        } else {
            stream
                .moe_combine_ex(out, &y, (!cfg.input_scaled).then_some(&weights), shared.as_ref(), gate_scale.as_ref(), rows, k, hidden)
                .map_err(err)?;
        }
        if combine_wide {
            stream.set_act_dtype(saved_act);
        }
        temps.extend([ids, weights, y]);
        temps.extend(shared);
        temps.extend(gate_scale);
        for b in temps {
            scratch.recycle(b);
        }
        Ok(())
    }

    /// The grouped expert products shared by `moe_device_rows` and the expert-parallel device dispatch: sort the
    /// pairs by expert, run the gate/up products (fused or separate), the GLU and the down product into `y`
    /// (pairs x width). `input_scaled` applies the router score to the inputs inside the kernels (Llama 4); the
    /// dispatch passes `false` because it pre-scales the packed rows.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn moe_grouped_compute(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        xe: &crate::backend::DeviceBuffer,
        ids: &crate::backend::DeviceBuffer,
        weights: Option<&crate::backend::DeviceBuffer>,
        input_scaled: bool,
        pairs: usize,
        k: usize,
        width: usize,
        ff: usize,
        local_experts: usize,
        mode: GluMode,
        plain_act: i32,
        fast: &DeviceMoeFast,
        gate_tbl: Option<&crate::backend::DeviceBuffer>,
        up_tbl: Option<&crate::backend::DeviceBuffer>,
        down_tbl: Option<&crate::backend::DeviceBuffer>,
        gate_bias_tbl: Option<&crate::backend::DeviceBuffer>,
        up_bias_tbl: Option<&crate::backend::DeviceBuffer>,
        down_bias_tbl: Option<&crate::backend::DeviceBuffer>,
        gate_scales_tbl: Option<&crate::backend::DeviceBuffer>,
        up_scales_tbl: Option<&crate::backend::DeviceBuffer>,
        down_scales_tbl: Option<&crate::backend::DeviceBuffer>,
        y: &mut crate::backend::DeviceBuffer,
        temps: &mut Vec<crate::backend::DeviceBuffer>,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let block = moe_block_for(pairs, local_experts);
        let (sorted, blocks, post) = moe_sort_bytes(pairs, local_experts, block);
        let mut sort = MoeSort {
            sorted: scratch.acquire(sorted).map_err(err)?,
            block_expert: scratch.acquire(blocks).map_err(err)?,
            post: scratch.acquire(post).map_err(err)?,
            pairs,
            block,
            max_blocks: blocks / 4,
        };
        stream.moe_align(ids, &mut sort, 0, local_experts).map_err(err)?;
        // Llama 4 scales the expert input by the router score; every other model scales the output (in the combination)
        let input_weights = input_scaled.then_some(weights).flatten();
        let mut act = scratch.acquire(pairs * ff * 4).map_err(err)?;
        let fuse = fast.gate.is_some()
            && fast.kinds[0] == fast.kinds[1]
            && fast.gate_bias.is_some() == fast.up_bias.is_some()
            && fast.same_gate_up_scales
            && matches!(
                mode,
                GluMode::Swiglu | GluMode::Geglu | GluMode::SwigluOai(..) | GluMode::Clamped(crate::backend::ClampedGlu::Situ(..))
            );
        if let (true, Some(gate_tbl)) = (fuse, gate_tbl) {
            let glu = match mode {
                GluMode::Swiglu => MoeGlu { mode: 0, alpha: 0.0, limit: 0.0 },
                GluMode::Geglu => MoeGlu { mode: 1, alpha: 0.0, limit: 0.0 },
                GluMode::SwigluOai(alpha, limit) => MoeGlu { mode: 2, alpha, limit },
                GluMode::Clamped(crate::backend::ClampedGlu::Situ(alpha, limit)) => MoeGlu { mode: 3, alpha, limit },
                GluMode::Clamped(_) | GluMode::Act(_) | GluMode::Plain(_) => {
                    return Err("the fused expert kernels have no clamped or custom activation".into());
                }
            };
            stream
                .moe_grouped_linear(MoeGrouped {
                    out: &mut act,
                    x: xe,
                    table: gate_tbl,
                    table_up: up_tbl,
                    bias: gate_bias_tbl,
                    bias_up: up_bias_tbl,
                    w_scales: gate_scales_tbl.or(up_scales_tbl),
                    input_weights,
                    sort: &sort,
                    quant_type: fast.kinds[0],
                    rows: ff,
                    cols: width,
                    x_div: k,
                    glu: Some(glu),
                })
                .map_err(err)?;
        } else if let Some(gate_tbl) = gate_tbl {
            let mut gate = scratch.acquire(pairs * ff * 4).map_err(err)?;
            let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
            for (out, table, bias, w_scales, quant) in [
                (&mut gate, gate_tbl, gate_bias_tbl, gate_scales_tbl, fast.kinds[0]),
                (&mut up, up_tbl.expect("up table"), up_bias_tbl, up_scales_tbl, fast.kinds[1]),
            ] {
                stream
                    .moe_grouped_linear(MoeGrouped {
                        out,
                        x: xe,
                        table,
                        table_up: None,
                        bias,
                        bias_up: None,
                        w_scales,
                        input_weights,
                        sort: &sort,
                        quant_type: quant,
                        rows: ff,
                        cols: width,
                        x_div: k,
                        glu: None,
                    })
                    .map_err(err)?;
            }
            Self::device_glu(stream, mode, &mut act, &gate, &up)?;
            temps.extend([gate, up]);
        } else {
            let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
            stream
                .moe_grouped_linear(MoeGrouped {
                    out: &mut up,
                    x: xe,
                    table: up_tbl.expect("up table"),
                    table_up: None,
                    bias: up_bias_tbl,
                    bias_up: None,
                    w_scales: up_scales_tbl,
                    input_weights,
                    sort: &sort,
                    quant_type: fast.kinds[1],
                    rows: ff,
                    cols: width,
                    x_div: k,
                    glu: None,
                })
                .map_err(err)?;
            stream.activation(&mut act, &up, plain_act).map_err(err)?;
            temps.push(up);
        }
        stream
            .moe_grouped_linear(MoeGrouped {
                out: y,
                x: &act,
                table: down_tbl.expect("down table"),
                table_up: None,
                bias: down_bias_tbl,
                bias_up: None,
                w_scales: down_scales_tbl,
                input_weights: None,
                sort: &sort,
                quant_type: fast.kinds[2],
                rows: width,
                cols: ff,
                x_div: 1,
                glu: None,
            })
            .map_err(err)?;
        temps.extend([act, sort.sorted, sort.block_expert, sort.post]);
        Ok(())
    }

    /// Whether the expert-parallel device dispatch (`--ep-dispatch alltoall` on a GPU backend) can run this
    /// layer: FP32 activations, grouped products, no latent space, no hot-expert slots, no zero experts, a
    /// softmax router and no shared-expert gate (the gate scale joins in the combination, which the dispatch
    /// does by scattering). Everything else keeps the loud refusal in `parallel::group`.
    pub(super) fn moe_alltoall_device_fits(&self, dm: &DeviceMoe, dev: &DeviceMoeDevice) -> bool {
        let Some(par) = &self.par else { return false };
        par.cfg.expert_parallel
            && par.cfg.ep_dispatch == crate::parallel::EpDispatch::AllToAll
            && par.tp_size() > 1
            && par.ep_tp_size() == 1
            && par.tp.device().is_some()
            && dev.latent.is_none()
            && dev.grouped
            && dm.slots.is_none()
            && !dev.route.sigmoid
            && self.cfg.moe.as_ref().is_some_and(|m| m.zero_experts == 0 && m.latent.is_none())
    }

    /// The expert-parallel device dispatch for one chunk of rows: route on the device, download only the ids
    /// and weights (routing metadata, the same round trip the decode split already takes — one device sync per
    /// MoE layer), pack the tokens by expert owner on the device (`gather_rows`), exchange activations and
    /// i32 ids with device all-to-alls (the received ids stay on the card for the grouped compute), compute
    /// the received tokens grouped, exchange the results back and scatter them into the output (the routing
    /// weight multiplies the expert output, like the host dispatch). Activations never touch host memory, and
    /// the only device sync on this path is the routing-metadata download. Shapes outside
    /// `moe_alltoall_device_fits` are refused by the caller.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_device_alltoall(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        fast: &DeviceMoeFast,
        dev: &DeviceMoeDevice,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let (Some(cfg), Some(mode)) = (self.cfg.moe.as_ref(), self.device_glu_mode(layer_idx)) else {
            return Ok(None);
        };
        if !self.moe_alltoall_device_fits(dm, dev) {
            return Ok(None);
        }
        let par = self.par.as_ref().expect("checked above");
        let group = par.tp.device().expect("checked above");
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let ff = fast.ff;
        let experts = cfg.experts;
        let k = cfg.used;
        let tp = par.tp_size();
        let rank = par.tp_rank;
        let pairs = rows * k;
        // route on the device (the same prologue as `moe_device_rows`)
        let mut logits = scratch.acquire(rows * experts * 4).map_err(err)?;
        stream
            .quantized_linear(&mut logits, x, &fast.router, fast.router.bias.as_ref())
            .map_err(err)?;
        let mut ids = scratch.acquire(pairs * 4).map_err(err)?;
        let mut weights = scratch.acquire(pairs * 4).map_err(err)?;
        stream.moe_route_ex(&logits, dev.bias.as_ref(), &mut ids, &mut weights, rows, experts, k, &dev.route).map_err(err)?;
        scratch.recycle(logits);
        // routing metadata to the host: who owns each chosen expert, and in which order to pack
        let mut both_h = vec![0u8; pairs * 8];
        stream.download(&mut both_h[..pairs * 4], &ids).map_err(err)?;
        stream.download(&mut both_h[pairs * 4..], &weights).map_err(err)?;
        let ids_h: Vec<i32> = both_h[..pairs * 4].as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
        let w_h: Vec<f32> = both_h[pairs * 4..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        if par.cfg.expert_rebalance {
            let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts];
            for (pair, &e) in ids_h.iter().enumerate() {
                if e >= 0 && (e as usize) < experts {
                    routed[e as usize].push((pair / k.max(1), w_h[pair]));
                }
            }
            self.count_expert_route(layer_idx, &routed);
        }
        scratch.recycle(ids);
        scratch.recycle(weights);
        // owner of every served token (contiguous deal, or the installed placement's replica under rebalance)
        let owner_of = |e: usize, t: usize| self.expert_owner_for_token(e, t);
        // packed order: by owner, then token, then slot (the order the replies come back in)
        let mut pack_token: Vec<i32> = Vec::with_capacity(pairs);
        let mut pack_w: Vec<f32> = Vec::with_capacity(pairs);
        let mut pack_expert: Vec<i32> = Vec::with_capacity(pairs);
        let mut send_rows = vec![0usize; tp];
        for (owner, count) in send_rows.iter_mut().enumerate() {
            for t in 0..rows {
                for j in 0..k {
                    let e = ids_h[t * k + j].max(0) as usize;
                    if owner_of(e, t) == owner {
                        pack_token.push(t as i32);
                        pack_w.push(w_h[t * k + j]);
                        pack_expert.push(e as i32);
                        *count += 1;
                    }
                }
            }
        }
        let packed_rows = pack_token.len();
        // counts (rows per rank) over the host communicator: metadata only
        let recv_rows = par.tp.exchange_counts(&send_rows).map_err(|e| e.to_string())?;
        let recv_pairs: usize = recv_rows.iter().sum();
        // pack the activations on the device: unscaled rows (the weight multiplies the expert output at the
        // combine below), except for input-scaled routers (Llama 4), whose semantics scale the input instead
        let mut packed = scratch.acquire(packed_rows * hidden * 4).map_err(err)?;
        if packed_rows > 0 {
            stream.gather_rows(&mut packed, x, &pack_token, cfg.input_scaled.then_some(pack_w.as_slice()), hidden).map_err(err)?;
        }
        // the packed expert ids ride along as i32 on the device (4-byte elements, exchanged bit-exact and
        // consumed by the grouped compute as-is: no host round trip for the received ids)
        let mut packed_ids = scratch.acquire(packed_rows * 4).map_err(err)?;
        if packed_rows > 0 {
            stream.upload(&mut packed_ids, cast_i32_to_u8(&pack_expert)).map_err(err)?;
        }
        let send_elems: Vec<usize> = send_rows.iter().map(|&n| n * hidden).collect();
        let recv_elems: Vec<usize> = recv_rows.iter().map(|&n| n * hidden).collect();
        let mut received = scratch.acquire(recv_pairs * hidden * 4).map_err(err)?;
        let mut received_ids = scratch.acquire(recv_pairs * 4).map_err(err)?;
        // the exchange itself: ordered on this stream, no host staging of activations
        if !stream
            .device_all_to_all(&packed, &send_elems, &mut received, &recv_elems, group)
            .map_err(err)?
        {
            return Err("the backend stream cannot all-to-all on the device, but expert parallelism asked for the all-to-all dispatch: refusing the silent host-staged dispatch; use --ep-dispatch allreduce".into());
        }
        if !stream.device_all_to_all(&packed_ids, &send_rows, &mut received_ids, &recv_rows, group).map_err(err)? {
            return Err("the backend stream cannot all-to-all the dispatch ids on the device: refusing the silent host-staged dispatch; use --ep-dispatch allreduce".into());
        }
        scratch.recycle(packed);
        scratch.recycle(packed_ids);
        // the received ids stay on the card: the buffer the exchange filled is the grouped compute's id input
        let recv_ids = received_ids;
        // compute the received tokens grouped (k = 1: every received row is one pair; the routing weight has
        // not touched these rows — it multiplies the expert output at the scatter below)
        let mut replies = scratch.acquire(recv_pairs * hidden * 4).map_err(err)?;
        let mut temps: Vec<crate::backend::DeviceBuffer> = Vec::new();
        if recv_pairs > 0 {
            self.moe_grouped_compute(
                stream,
                scratch,
                &received,
                &recv_ids,
                None,
                false,
                recv_pairs,
                1,
                hidden,
                ff,
                experts,
                mode,
                act_code(self.cfg.activation),
                fast,
                fast.gate.as_ref(),
                Some(&fast.up),
                Some(&fast.down),
                fast.gate_bias.as_ref(),
                fast.up_bias.as_ref(),
                fast.down_bias.as_ref(),
                fast.gate_scales.as_ref(),
                fast.up_scales.as_ref(),
                fast.down_scales.as_ref(),
                &mut replies,
                &mut temps,
            )?;
        }
        for b in temps {
            scratch.recycle(b);
        }
        scratch.recycle(recv_ids);
        scratch.recycle(received);
        // results back to the token owners (counts are the receive counts, mirrored)
        let mut back = scratch.acquire(packed_rows * hidden * 4).map_err(err)?;
        if (packed_rows > 0 || recv_pairs > 0)
            && !stream.device_all_to_all(&replies, &recv_elems, &mut back, &send_elems, group).map_err(err)?
        {
            return Err("the backend stream cannot all-to-all the dispatch results on the device: refusing the silent host-staged dispatch; use --ep-dispatch allreduce".into());
        }
        scratch.recycle(replies);
        // combine on this rank: the shared expert (replicated under the all-to-all dispatch) first, then the
        // routed replies scattered per used-slot (indices are distinct inside one slot's subset)
        let plain_act = act_code(self.cfg.activation);
        let shared_mode = self.dense_glu_mode(layer_idx).unwrap_or(mode);
        let mut out = match dm.shared.as_ref() {
            Some(sh) => {
                let sh_mode = if sh.gate.is_some() { shared_mode } else { GluMode::Plain(plain_act) };
                let sh_buf = Self::gated_run(stream, scratch, sh_mode, &ExpertSrc::Device(sh), x, rows)?;
                match dev.shared_gate.as_ref() {
                    // the gated shared expert joins scaled by sigmoid(g . x) per token: one combine with k = 1
                    // (the scale buffer is the per-token weight) applies it before the routed replies scatter in
                    Some(g) => {
                        let mut scale = scratch.acquire(rows * 4).map_err(err)?;
                        stream.moe_gate_scale(&mut scale, x, g, rows, hidden).map_err(err)?;
                        let mut gated = scratch.acquire(rows * hidden * 4).map_err(err)?;
                        stream.moe_combine_ex(&mut gated, &sh_buf, Some(&scale), None, None, rows, 1, hidden).map_err(err)?;
                        scratch.recycle(scale);
                        scratch.recycle(sh_buf);
                        gated
                    }
                    None => sh_buf,
                }
            }
            None => {
                let mut z = scratch.acquire(rows * hidden * 4).map_err(err)?;
                stream.zero_buffer(&mut z).map_err(err)?;
                z
            }
        };
        // replies arrive by owner segment, pack order inside (token, slot): rebuild each slot's token list on the host
        for j in 0..k {
            let (mut idx, mut offs, mut slot_w) = (Vec::new(), Vec::new(), Vec::new());
            for owner in 0..tp {
                let mut at = send_rows[..owner].iter().sum::<usize>();
                for t in 0..rows {
                    for jj in 0..k {
                        let e = ids_h[t * k + jj].max(0) as usize;
                        if owner_of(e, t) == owner {
                            if jj == j {
                                idx.push(t as i32);
                                offs.push(at * hidden);
                                slot_w.push(w_h[t * k + jj]);
                            }
                            at += 1;
                        }
                    }
                }
            }
            if !idx.is_empty() {
                // scatter_add_rows adds whole rows of the reply buffer; the slot's rows are not contiguous in
                // `back`, so gather this slot's rows into a scratch first (device-side, no host copy). The routing
                // weight multiplies the expert output here (input-scaled routers already scaled the packed input).
                let mut slot_rows = scratch.acquire(idx.len() * hidden * 4).map_err(err)?;
                let src_idx: Vec<i32> = offs.iter().map(|&o| (o / hidden) as i32).collect();
                stream.gather_rows(&mut slot_rows, &back, &src_idx, None, hidden).map_err(err)?;
                stream.scatter_add_rows(&mut out, &slot_rows, &idx, (!cfg.input_scaled).then_some(slot_w.as_slice()), hidden).map_err(err)?;
                scratch.recycle(slot_rows);
            }
        }
        scratch.recycle(back);
        let _ = rank;
        Ok(Some(out))
    }

    /// A mixture-of-experts layer with latent-space experts (Nemotron-H, Kimi K3) for `rows` tokens, F32 activations: the router reads `x`, the experts the
    /// projection `down(x)`, their combination is normalised (`latent_norm`) and projected back up, the shared expert joins at the end.
    #[allow(clippy::too_many_arguments)]
    fn moe_device_latent(
        &self,
        stream: &mut dyn Stream,
        scratch: &mut BufferPool,
        layer_idx: usize,
        dm: &DeviceMoe,
        fast: &DeviceMoeFast,
        dev: &DeviceMoeDevice,
        latent: &DeviceLatent,
        x: &crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<Option<crate::backend::DeviceBuffer>, String> {
        let Some(cfg) = self.cfg.moe.as_ref() else {
            return Ok(None);
        };
        let err = |e: crate::backend::BackendError| e.to_string();
        if stream.act_dtype().is_narrow() {
            return Err("latent-space experts need F32 activations".into());
        }
        let decode = (rows <= moe_decode_max_rows(cfg.experts, cfg.used, &fast.kinds) || stream.moe_decode_any_rows()) && fast.dp4a && !cfg.input_scaled;
        if rows == 0 || (!decode && !dev.grouped) {
            return Err("latent-space experts need the device MoE kernels for the formats of this layer".into());
        }
        let (hidden, width) = (self.cfg.hidden, latent.width);
        let out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        let per_row = cfg.used * width.max(fast.ff) * 4;
        let max_rows = (Self::moe_chunk_bytes() / per_row.max(1)).max(1);
        let mut start = 0;
        while start < rows {
            let n = (rows - start).min(max_rows);
            let xs = x.slice(start * hidden * 4, n * hidden * 4).map_err(err)?;
            let mut os = out.slice(start * hidden * 4, n * hidden * 4).map_err(err)?;
            let mut xe = scratch.acquire(n * width * 4).map_err(err)?;
            stream.quantized_linear(&mut xe, &xs, &latent.down, latent.down.bias.as_ref()).map_err(err)?;
            let mut routed = scratch.acquire(n * width * 4).map_err(err)?;
            let mut extra = None;
            self.moe_device_rows(stream, scratch, layer_idx, dm, fast, dev, &xs, &xs, &mut routed, n, decode, Some((&xe, width, &mut extra)), None)?;
            if let Some(norm) = latent.norm.as_ref() {
                let mut normed = scratch.acquire(n * width * 4).map_err(err)?;
                stream.rms_norm(&mut normed, &routed, norm, self.cfg.eps).map_err(err)?;
                scratch.recycle(std::mem::replace(&mut routed, normed));
            }
            let mut up = scratch.acquire(n * hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut up, &routed, &latent.up, latent.up.bias.as_ref()).map_err(err)?;
            let (shared, gate) = extra.unwrap_or((None, None));
            // out = up + gate * shared  (k = 1, no routing weights)
            stream.moe_combine_ex(&mut os, &up, None, shared.as_ref(), gate.as_ref(), n, 1, hidden).map_err(err)?;
            for b in [xe, routed, up].into_iter().chain(shared).chain(gate) {
                scratch.recycle(b);
            }
            start += n;
        }
        Ok(Some(out))
    }
}
