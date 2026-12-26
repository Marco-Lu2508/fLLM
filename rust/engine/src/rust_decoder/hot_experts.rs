//! The hot-expert slot pool on the device: pool installation at load, the per-token
//! adaptation round, and applying staged promotions between steps (staging itself lives
//! in `rust_decoder.rs` next to `StageShared`). Moved verbatim from `rust_decoder.rs`;
//! the methods keep their signatures and bodies.

use super::*;

impl RustDecoder {
    /// Build the global slot pool on the first slotted layer and move this layer's resident
    /// weights into their policy slots: equal slots per size class (one class per distinct
    /// (gate, up, down) packed shape), each slot's buffers allocated once at the packed size the
    /// initial upload took (the Marlin and other upload layouts included: the pool slot has the
    /// size of the packed form), so a promotion later copies into existing memory and nothing is
    /// allocated while tokens run. Later layers only move their resident weights into their slots
    /// (the pool already exists); the class of a slot never changes, so a promotion always
    /// overwrites a same-class expert.
    pub(super) fn install_pool_slots(&self, layer: usize, experts: &mut [Option<DeviceExpert>], backend: &Arc<dyn crate::backend::Backend>) -> Result<(), String> {
        let shared = self.gpu_experts().ok_or("hot-expert policy missing")?;
        let pos = self.gpu_policy_pos_of(layer).ok_or("layer not in the hot-expert policy")?;
        let need_pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        if need_pool {
            // Size classes over every eligible layer's experts (packed shapes, grouped by total
            // bytes with the per-projection shape recorded from the first expert of the class).
            let eligible: Vec<usize> = shared.layer_of_pos.clone();
            let (slot_count, policy_slots) = {
                let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                let total = policy.slot_count();
                let by_slot: Vec<Option<crate::gpu_expert_cache::ExpertKey>> = (0..total).map(|s| policy.resident(s)).collect();
                (total, by_slot)
            };
            struct ClassShape {
                total: u64,
                gate: Option<usize>,
                up: usize,
                down: usize,
                gate_extra: Option<usize>,
                up_extra: Option<usize>,
                down_extra: Option<usize>,
                gate_bias_rows: usize,
                up_bias_rows: usize,
                down_bias_rows: usize,
                has_gate: bool,
                kinds: [crate::backend::QuantType; 3],
            }
            let mut classes: Vec<ClassShape> = Vec::new();
            let mut slot_class: Vec<usize> = vec![0; slot_count];
            let mut slot_index: Vec<usize> = vec![0; slot_count];
            let mut next_index: Vec<usize> = Vec::new();
            // One host conversion per distinct (file kind, rows, cols): the size/kind probes below
            // are shared, so a load converts each distinct projection once, not once per expert.
            let mut conv_cache: std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>> = std::collections::HashMap::new();
            let convert = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, l: &Linear| -> Option<crate::backend::ExpertDevicePart> {
                let (file_kind, bytes) = l.packed_weights()?;
                let key = (crate::backend::QuantType::from_gguf_type_id(file_kind), l.rows, l.cols);
                if let Some(hit) = cache.get(&key) {
                    return hit.clone();
                }
                // Scale does not change the device type or size for cacheable formats (NVFP4 is
                // refused for slots), so the cache key needs no scale; the sample uses this
                // projection's own scale for the extra-buffer size.
                let got = backend
                    .expert_device_part("slot-size", bytes, key.0, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale)
                    .ok();
                cache.insert(key, got.clone());
                got
            };
            /// Sizes of one expert: total, then (gate, up, down) and their extra buffers and bias rows.
            type ExpertSizes = (u64, Option<usize>, usize, usize, Option<usize>, Option<usize>, Option<usize>, usize, usize, usize);
            let shape_of = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, e: &Expert| -> ExpertSizes {
                // The converted form the initial upload takes: the backend's device estimate
                // (the host conversion's exact size) and the file bytes, whichever is larger, so
                // a slot is never smaller than a promoted expert (`cuda_expert_device_bytes`
                // proves the estimate against the conversion for every format).
                let packed = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, l: &Linear| -> (usize, Option<usize>) {
                    let kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                    // The slot holds exactly the host conversion's bytes (the same function
                    // stages promotions with); the device estimate only covers a projection
                    // without a conversion sample (dense F32 experts).
                    match convert(cache, l) {
                        Some((_, bytes, extra)) => (bytes.len(), extra.map(|x| x.len())),
                        None => ((backend.device_weight_bytes(kind, l.rows, l.cols) as usize).max(l.packed_weights().map_or((l.weight.data.len() as u64) * 4, |(_, b)| b.len() as u64) as usize), None),
                    }
                };
                let g = e.gate.as_ref().map(|l| packed(cache, l));
                let (u, ue) = packed(cache, &e.up);
                let (d, de) = packed(cache, &e.down);
                let gb = e.gate.as_ref().and_then(|gate| gate.bias.as_ref()).map_or(0, |b| b.len());
                let ub = e.up.bias.as_ref().map_or(0, |b| b.len());
                let db = e.down.bias.as_ref().map_or(0, |b| b.len());
                (
                    g.as_ref().map_or(0, |(s, _)| *s) as u64 + u as u64 + d as u64,
                    g.as_ref().map(|(s, _)| *s),
                    u,
                    d,
                    g.as_ref().and_then(|(_, x)| *x),
                    ue,
                    de,
                    gb,
                    ub,
                    db,
                )
            };
            let mut slot_file_profiles: Vec<[u32; 3]> = vec![[0; 3]; slot_count];
            for (global, occupant) in policy_slots.iter().enumerate() {
                let (li, ei) = match occupant {
                    Some(k) => {
                        let Some(&layer_idx) = eligible.get(k.layer) else { continue };
                        (layer_idx, k.expert)
                    }
                    None => (eligible.first().copied().unwrap_or(layer), 0),
                };
                let Some(m) = (match &self.layers[li].ffn {
                    Ffn::Moe(m) => Some(m.as_ref()),
                    _ => None,
                }) else { continue };
                let Some(e) = m.experts.get(ei) else { continue };
                let (total_b, g, u, d, ge, ue, de, gb, ub, db) = shape_of(&mut conv_cache, e);
                // Classes are keyed by bytes AND device kinds: two formats can share a byte
                // size (Q4_K up is 144 bytes/block, a Q5_K up in a Q4_K_M preset's layer is
                // 176) while a promotion between them would run the wrong kernels. The kinds
                // come from the same cached host conversion as the sizes.
                let kinds_of = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, l: &Linear| -> crate::backend::QuantType {
                    match l.packed_weights() {
                        Some((_, _)) => convert(cache, l).map(|(device_type, _, _)| device_type).unwrap_or_else(|| crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k))),
                        None => crate::backend::QuantType::F32,
                    }
                };
                let kinds = [kinds_of(&mut conv_cache, e.gate.as_ref().unwrap_or(&e.up)), kinds_of(&mut conv_cache, &e.up), kinds_of(&mut conv_cache, &e.down)];
                let file_kind_of = |l: &Linear| l.packed_weights().map_or(0, |(k, _)| k);
                slot_file_profiles[global] = [file_kind_of(e.gate.as_ref().unwrap_or(&e.up)), file_kind_of(&e.up), file_kind_of(&e.down)];
                let class = match classes.iter().position(|c| c.total == total_b && c.gate == g && c.up == u && c.down == d && c.kinds == kinds) {
                    Some(c) => c,
                    None => {
                        classes.push(ClassShape { total: total_b, gate: g, up: u, down: d, gate_extra: ge, up_extra: ue, down_extra: de, gate_bias_rows: gb, up_bias_rows: ub, down_bias_rows: db, has_gate: g.is_some(), kinds });
                        next_index.push(0);
                        classes.len() - 1
                    }
                };
                slot_class[global] = class;
                slot_index[global] = next_index[class];
                next_index[class] += 1;
            }
            // Allocate every slot once.
            let mut class_slots: Vec<Vec<PoolSlot>> = Vec::with_capacity(classes.len());
            let mut class_bytes: Vec<u64> = Vec::with_capacity(classes.len());
            for (class, shape) in classes.iter().enumerate() {
                let count = next_index.get(class).copied().unwrap_or(0);
                let mut slots = Vec::with_capacity(count);
                for _ in 0..count {
                    let gate = match (shape.has_gate, shape.gate) {
                        (true, Some(sz)) => Some(backend.allocate_buffer(sz.max(1)).map_err(|e| e.to_string())?),
                        _ => None,
                    };
                    let up = backend.allocate_buffer(shape.up.max(1)).map_err(|e| e.to_string())?;
                    let down = backend.allocate_buffer(shape.down.max(1)).map_err(|e| e.to_string())?;
                    let alloc_bias = |rows: usize| -> Result<Option<crate::backend::DeviceBuffer>, String> {
                        if rows == 0 {
                            Ok(None)
                        } else {
                            Ok(Some(backend.allocate_buffer(rows * 4).map_err(|e| e.to_string())?))
                        }
                    };
                    let alloc_extra = |size: Option<usize>| -> Result<Option<crate::backend::DeviceBuffer>, String> {
                        match size {
                            None => Ok(None),
                            Some(sz) => Ok(Some(backend.allocate_buffer(sz.max(1)).map_err(|e| e.to_string())?)),
                        }
                    };
                    slots.push(PoolSlot {
                        gate,
                        up,
                        down,
                        gate_bias: alloc_bias(shape.gate_bias_rows)?,
                        up_bias: alloc_bias(shape.up_bias_rows)?,
                        down_bias: alloc_bias(shape.down_bias_rows)?,
                        gate_extra: alloc_extra(shape.gate_extra)?,
                        up_extra: alloc_extra(shape.up_extra)?,
                        down_extra: alloc_extra(shape.down_extra)?,
                        gate_rows: shape.gate_bias_rows,
                        up_rows: shape.up_bias_rows,
                        down_rows: shape.down_bias_rows,
                    });
                }
                let bytes = (shape.gate.unwrap_or(0) + shape.up + shape.down) as u64;
                class_bytes.push(bytes);
                class_slots.push(slots);
            }
            let total_bytes: u64 = class_bytes.iter().zip(next_index.iter()).map(|(b, &n)| b * n as u64).sum();
            let class_kinds: Vec<[crate::backend::QuantType; 3]> = classes.iter().map(|c| c.kinds).collect();
            {
                let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                policy.note_slot_profiles(slot_file_profiles);
            }
            *self.expert_pool.lock().unwrap_or_else(|e| e.into_inner()) = Some(ExpertPool {
                slots: class_slots,
                slot_class,
                slot_index,
                class_bytes,
                total_bytes,
                class_kinds,
            });
        }
        // Move this layer's resident weights into their pool slots (the upload's buffers become
        // the slot's buffers; the preallocated buffers of an initially resident slot are freed
        // when overwritten here, once at load).
        let mut pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_mut() else { return Err("expert pool missing after install".into()) };
        for (e, dev) in experts.iter_mut().enumerate() {
            let policy_slot = {
                let policy = shared.policy.lock().unwrap_or_else(|p| p.into_inner());
                match policy.slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e }) {
                    crate::gpu_expert_cache::SlotOf::Resident(slot) => Some(slot),
                    crate::gpu_expert_cache::SlotOf::Missing => None,
                }
            };
            let Some(slot) = policy_slot else { continue };
            let Some(taken) = dev.take() else { continue };
            let Some((class, index)) = pool.locate(slot) else { return Err(format!("pool slot {slot} out of range")) };
            let cell = pool.slots.get_mut(class).and_then(|c| c.get_mut(index)).ok_or("pool slot missing")?;
            cell.up = taken.up.buffer.clone();
            cell.down = taken.down.buffer.clone();
            cell.gate = taken.gate.as_ref().map(|g| g.buffer.clone());
            cell.up_bias = taken.up.bias.clone();
            cell.down_bias = taken.down.bias.clone();
            cell.gate_bias = taken.gate.as_ref().and_then(|g| g.bias.clone());
            cell.gate_extra = taken.gate.as_ref().and_then(|g| g.perm.clone());
            cell.up_extra = taken.up.perm.clone();
            cell.down_extra = taken.down.perm.clone();
            // The pool slot's buffers are the upload's buffers for the initial residents; a later
            // promotion uploads into the same buffers (`apply_staged_promotions` uploads into the
            // slot's existing allocations), which keeps every allocation from load time. The
            // preallocated empty slots keep their own buffers for their first fill.
        }
        Ok(())
    }

    /// The pool tables of one slotted layer: one pointer-table entry per expert (indexed by the
    /// expert number, null where missing), bias and scale tables likewise, built from the weights
    /// the initial upload already placed in the pool slots. The tables exist for every layer of
    /// the plan, also for a layer that starts with no resident expert (all entries null), so a
    /// promotion into it later finds its tables. The scale entries come from the host `Linear`s
    /// (the device experts were moved into the pool, taking their scales with them).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_layer_slots(
        &self,
        layer: usize,
        moe: &Moe,
        _experts: &[Option<DeviceExpert>],
        fast: Option<&DeviceMoeFast>,
        backend: &Arc<dyn crate::backend::Backend>,
    ) -> Result<LayerSlots, String> {
        let shared = self.gpu_experts().ok_or("hot-expert policy missing")?;
        let pos = self.gpu_policy_pos_of(layer).ok_or("layer not in the hot-expert policy")?;
        let (slot_of_expert, resident_now): (Vec<Option<usize>>, Vec<usize>) = {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            let mut slot_of = vec![None; moe.experts.len()];
            let mut now = Vec::new();
            for (e, cell) in slot_of.iter_mut().enumerate() {
                if let crate::gpu_expert_cache::SlotOf::Resident(slot) = policy.slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e }) {
                    *cell = Some(slot);
                    now.push(e);
                }
            }
            (slot_of, now)
        };
        // Pointer/bias entries from the pool slots (the `experts` slice holds holes by now).
        let pool_guard = self.expert_pool.lock().unwrap_or_else(|p| p.into_inner());
        let pool_ref = pool_guard.as_ref().ok_or("expert pool missing at table build")?;
        let plain = moe.experts.first().is_some_and(|e| e.gate.is_none());
        let weight_of = |slot: Option<usize>, pick: &dyn Fn(&PoolSlot) -> Option<&crate::backend::DeviceBuffer>| -> Option<crate::backend::DeviceBuffer> {
            slot.and_then(|s| pool_ref.get(s)).and_then(pick).cloned()
        };
        // The tables hold device buffers directly through `DeviceWeight` views: build throwaway
        // weight handles naming the pool buffers (their allocation is the pool's; dropping the
        // handle frees nothing because `DeviceBuffer` clone shares the allocation handle).
        let fake_bias = |buf: Option<crate::backend::DeviceBuffer>| -> Option<crate::backend::DeviceWeight> {
            buf.map(|b| crate::backend::DeviceWeight {
                name: "pool-bias".to_string(),
                buffer: b.clone(),
                quant_type: crate::backend::QuantType::F32,
                rows: 0,
                cols: 0,
                bias: Some(b),
                scale: 1.0,
                perm: None,
            })
        };
        let fake = |buf: Option<crate::backend::DeviceBuffer>| -> Option<crate::backend::DeviceWeight> {
            buf.map(|b| crate::backend::DeviceWeight {
                name: "pool".to_string(),
                buffer: b,
                quant_type: crate::backend::QuantType::F32,
                rows: 0,
                cols: 0,
                bias: None,
                scale: 1.0,
                perm: None,
            })
        };
        let opt_table = |pick: &dyn Fn(&PoolSlot) -> Option<&crate::backend::DeviceBuffer>| -> Result<crate::backend::DeviceBuffer, String> {
            let owned: Vec<Option<crate::backend::DeviceWeight>> = (0..moe.experts.len())
                .map(|e| fake(weight_of(slot_of_expert[e], &pick)))
                .collect();
            let entries: Vec<Option<&crate::backend::DeviceWeight>> = owned.iter().map(|o| o.as_ref()).collect();
            backend.upload_pointer_table_opt(&entries).map_err(|e| e.to_string())
        };
        let up_tbl = opt_table(&|s: &PoolSlot| Some(&s.up))?;
        let down_tbl = opt_table(&|s: &PoolSlot| Some(&s.down))?;
        let gate_tbl = if plain { None } else { Some(opt_table(&|s: &PoolSlot| s.gate.as_ref())?) };
        let tables = Some((gate_tbl, up_tbl, down_tbl));
        // Bias tables: present only when every resident expert of the layer has that bias (the
        // kernels read none otherwise); a missing expert's entry is a hole.
        let bias_opt = |pick: fn(&PoolSlot) -> Option<&crate::backend::DeviceBuffer>, any_bias: &dyn Fn(&Expert) -> bool| -> Option<crate::backend::DeviceBuffer> {
            // Judge by the layer's experts on the host (uniform per layer), not by the residents:
            // a layer that starts with no resident would otherwise build an all-hole bias table
            // whose hole check then skips a promoted expert in the grouped kernel.
            if !moe.experts.iter().all(any_bias) {
                return None;
            }
            let owned: Vec<Option<crate::backend::DeviceWeight>> = (0..moe.experts.len())
                .map(|e| fake_bias(weight_of(slot_of_expert[e], &pick)))
                .collect();
            let entries: Vec<Option<&crate::backend::DeviceWeight>> = owned.iter().map(|o| o.as_ref()).collect();
            backend.upload_bias_table_opt(&entries).ok()
        };
        let bias_tables = (
            if plain { None } else { bias_opt(|s| s.gate_bias.as_ref(), &|e: &Expert| e.gate.as_ref().is_some_and(|g| g.bias.is_some())) },
            bias_opt(|s| s.up_bias.as_ref(), &|e: &Expert| e.up.bias.is_some()),
            bias_opt(|s| s.down_bias.as_ref(), &|e: &Expert| e.down.bias.is_some()),
        );
        // Per-expert scales (NVFP4) from the host Linears: one f32 per expert, 1.0 where missing
        // (never read: the pair is dropped). Filled at load, rewritten with the pointer entries
        // after every promotion (`rewrite_pool_tables`).
        let scale_tables = {
            let upload_scales = |vals: &[f32]| -> Option<crate::backend::DeviceBuffer> {
                if vals.iter().all(|&v| v == 1.0) {
                    return None;
                }
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut buf = backend.allocate_buffer(bytes.len()).ok()?;
                let mut stream = backend.create_stream().ok()?;
                stream.upload(&mut buf, &bytes).ok()?;
                Some(buf)
            };
            let pick_host = |sel: &dyn Fn(&Expert) -> f32| -> Vec<f32> {
                (0..moe.experts.len()).map(|e| if slot_of_expert[e].is_some() { sel(&moe.experts[e]) } else { 1.0 }).collect()
            };
            (
                if plain { None } else { upload_scales(&pick_host(&|e: &Expert| e.gate.as_ref().map_or(1.0, |g| g.scale))) },
                upload_scales(&pick_host(&|e: &Expert| e.up.scale)),
                upload_scales(&pick_host(&|e: &Expert| e.down.scale)),
            )
        };
        // Kinds always come from the device type: the fast entry carries the first upload's
        // types, and a layer without a fast entry converts its first expert's host part here
        // (on the load thread, once) so a backend that stores F16 experts as F32 still gives
        // F32 kinds. File kinds would make the grouped check read F16 sizes into F32 buffers.
        let kinds = match fast {
            Some(f) => f.kinds,
            None => {
                let first = &moe.experts[0];
                let device_kind = |l: &Linear| -> crate::backend::QuantType {
                    match l.packed_weights() {
                        Some((_, bytes)) => {
                            let file_kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                            backend
                                .expert_device_part("slot-kinds", bytes, file_kind, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale)
                                .map(|(device_type, _, _)| device_type)
                                .unwrap_or(file_kind)
                        }
                        None => crate::backend::QuantType::F32,
                    }
                };
                [
                    device_kind(first.gate.as_ref().unwrap_or(&first.up)),
                    device_kind(&first.up),
                    device_kind(&first.down),
                ]
            }
        };
        let ff = fast.map(|f| f.ff).unwrap_or_else(|| moe.experts.first().map(|e| e.up.rows).unwrap_or(0));
        drop(pool_guard);
        Ok(LayerSlots {
            slot_of: std::sync::Mutex::new(slot_of_expert),
            tables,
            bias_tables,
            scale_tables,
            kinds,
            ff,
            dp4a: fast.is_some_and(|f| f.dp4a),
            grouped: fast.is_some_and(|f| f.device.as_ref().is_some_and(|d| d.grouped)),
            resident_count: resident_now.len(),
        })
    }
    /// One adaptation round, once per token step (the step dispatch calls it when the layer index
    /// restarts, never per layer): the policy plans promotions from the counts (`plan_round`, staged:
    /// the victim still counts as resident and the incoming one as missing) and hands them to the
    /// staging helper thread, which reads their file bytes and runs the backend's host conversion
    /// off the step thread, bounded by the round's byte budget. The step thread only queues identities;
    /// [`RustDecoder::apply_staged_promotions`] applies the finished ones before the first MoE layer
    /// of a later token, only when their bytes are complete, in stream order. A promotion therefore
    /// never delays the token that planned it, and the policy moves only when the copy is queued.
    pub(super) fn gpu_expert_adapt_round(&self) {
        let Some(shared) = self.gpu_experts() else { return };
        if !shared.adapt {
            // Still decay once per token so the counts (and the saved profile) stay meaningful with
            // adaptation off; nothing is staged or applied then.
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.plan_round();
            return;
        }
        self.ensure_stager();
        let promos: Vec<crate::gpu_expert_cache::Promotion> = {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.plan_round()
        };
        if promos.is_empty() {
            return;
        }
        let bytes: u64 = promos.iter().map(|q| q.incoming_bytes).sum();
        self.gpu_staged_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        {
            let mut q = self.gpu_stage.queue.lock().unwrap_or_else(|e| e.into_inner());
            for promo in promos {
                q.push_back(promo);
            }
        }
        self.gpu_stage.notify.notify_all();
        // Periodic profile save (at most once a minute while running; Drop writes the last one).
        self.save_gpu_expert_profile();
    }

    /// Apply the staged promotions that are complete, before the first MoE layer of this step
    /// (never during it): for each, upload the helper thread's converted device parts into the
    /// victim slot's EXISTING buffers on this stream (stream order: the copy is queued after
    /// every kernel of the previous step that read the victim, and before every kernel of this
    /// step that reads the incoming expert, so no device-wide synchronization is needed), then
    /// `Policy::apply` moves the tables and `rewrite_pool_tables` rewrites the two layers'
    /// pointer, bias and scale entries. A promotion whose staging failed (its bytes never
    /// arrived, collected in `gpu_stage.failed`) or whose upload fails is cancelled in the
    /// policy: the victim keeps its slot and the incoming expert stays missing, and the failure
    /// is counted and logged once per reason, so a cache that never adapts says why. Nothing is
    /// allocated here beyond the small bias byte vectors: the pool buffers were allocated once.
    pub(super) fn apply_staged_promotions(&self, stream: &mut dyn crate::backend::Stream) -> Result<(), String> {
        let done: Vec<StagedPromotion> = {
            let mut done = self.gpu_stage.done.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *done)
        };
        let staged_failed: Vec<crate::gpu_expert_cache::Promotion> = {
            let mut failed = self.gpu_stage.failed.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *failed)
        };
        if done.is_empty() && staged_failed.is_empty() {
            return Ok(());
        }
        // Release the staged-byte accounting exactly once per queued promotion: staged bytes
        // (`staged.bytes`) for the finished ones, the planned bytes for the failed stagings.
        let sub_staged = |bytes: u64| {
            let cur = self.gpu_staged_bytes.load(std::sync::atomic::Ordering::Relaxed);
            self.gpu_staged_bytes.fetch_sub(bytes.min(cur), std::sync::atomic::Ordering::Relaxed);
        };
        for promo in &staged_failed {
            sub_staged(promo.incoming_bytes);
        }
        let shared = self.gpu_experts().ok_or("hot-expert promotion without a policy")?;
        // A staging failure is permanent for this expert (the conversion refuses its format
        // or its sources are gone): block it so the round does not name it again every token.
        if !staged_failed.is_empty() {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            for promo in &staged_failed {
                policy.block_failed(promo, true);
            }
        }
        let weights = self.backend_weights.clone().ok_or("hot-expert promotion without device weights")?;
        let mut applied: Vec<crate::gpu_expert_cache::Promotion> = Vec::new();
        // done failures split by whether bytes already landed (emptied) or not (cancelled).
        // Every failure is logged once per distinct reason and counted per normalized
        // reason key (the T4 Q4_K_M run had 879 failures and no reason anywhere).
        let mut failed: Vec<crate::gpu_expert_cache::Promotion> = staged_failed;
        let mut emptied: Vec<crate::gpu_expert_cache::Promotion> = Vec::new();
        let mut failure_reasons: Vec<String> = Vec::new();
        for _ in &failed {
            failure_reasons.push("staging".to_string());
        }
        for staged in done {
            let promo = staged.promo;
            let res = self.apply_one_promotion(stream, &weights, &shared, &promo, &staged.parts);
            sub_staged(staged.bytes);
            match res {
                // at once: the next promotion of this batch is checked against the policy and may name the same slot
                Ok(()) => {
                    shared.policy.lock().unwrap_or_else(|e| e.into_inner()).apply(&[promo]);
                    applied.push(promo);
                }
                Err(reason) if apply_failure_emptied(&reason) => {
                    crate::backend::log_once(&format!("hot-expert-promotion-failed:{reason}"), &format!("hot-expert promotion cancelled: {reason}"));
                    let permanent = crate::gpu_expert_cache::Policy::failure_is_permanent(&reason);
                    failure_reasons.push(reason);
                    // at once as well, and the device table with it: the slot holds a mix of two experts
                    {
                        let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                        policy.empty_slot(&promo);
                        policy.block_failed(&promo, permanent);
                    }
                    if let Err(reason) = self.null_promotion_slot(stream, &weights, &shared, &promo) {
                        crate::backend::log_once("hot-expert-slot-null", &format!("hot-expert promotion cancelled: could not null the emptied slot: {reason}"));
                    }
                    emptied.push(promo);
                }
                Err(reason) => {
                    crate::backend::log_once(&format!("hot-expert-promotion-failed:{reason}"), &format!("hot-expert promotion cancelled: {reason}"));
                    let permanent = crate::gpu_expert_cache::Policy::failure_is_permanent(&reason);
                    failure_reasons.push(reason);
                    shared.policy.lock().unwrap_or_else(|e| e.into_inner()).block_failed(&promo, permanent);
                    failed.push(promo);
                }
            }
        }
        if !failed.is_empty() || !failure_reasons.is_empty() {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            if !failed.is_empty() {
                policy.cancel_staged(&failed);
            }
            for reason in &failure_reasons {
                policy.note_failure(reason);
            }
        }
        // The layers' `slot_of` views follow the policy move (the table entries were already
        // rewritten in stream order by `apply_one_promotion` above, or nulled for the emptied).
        let mut touched: Vec<usize> = Vec::new();
        for promo in applied.iter().chain(failed.iter()).chain(emptied.iter()) {
            for key in [promo.incoming, promo.victim] {
                if let Some(&layer) = shared.layer_of_pos.get(key.layer) {
                    if !touched.contains(&layer) {
                        touched.push(layer);
                    }
                }
            }
        }
        for layer in touched {
            self.refresh_layer_slot_of(&weights, layer);
        }
        Ok(())
    }

    /// Null the table entries of an emptied promotion's slot (both experts missing): the pool
    /// slot itself is free in the policy and may be filled by a later promotion.
    pub(super) fn null_promotion_slot(
        &self,
        _stream: &mut dyn crate::backend::Stream,
        weights: &DeviceModelWeights,
        shared: &std::sync::Arc<crate::gpu_expert_cache::Shared>,
        promo: &crate::gpu_expert_cache::Promotion,
    ) -> Result<(), String> {
        let incoming_layer = shared.layer_of_pos.get(promo.incoming.layer).copied().ok_or("emptied promotion layer out of range")?;
        let victim_layer = shared.layer_of_pos.get(promo.victim.layer).copied().ok_or("emptied promotion victim layer out of range")?;
        let entries: &[(usize, usize, bool)] = if promo.fill {
            &[(incoming_layer, promo.incoming.expert, false)]
        } else {
            &[(incoming_layer, promo.incoming.expert, false), (victim_layer, promo.victim.expert, false)]
        };
        self.rewrite_pool_tables(weights, entries, promo.victim_slot, None)
    }

    /// Upload one staged expert into its slot's existing buffers and rewrite the two layers'
    /// entries. The parts are the device bytes and types the staging thread produced with the
    /// backend's host conversion; each part's device type must equal the layer's `kinds` entry,
    /// otherwise the promotion is cancelled (the slot still holds the victim, the tables are
    /// not rewritten). The policy still counts the victim as resident here; `apply` moves it
    /// afterwards, in stream order after this upload.
    fn apply_one_promotion(
        &self,
        stream: &mut dyn crate::backend::Stream,
        weights: &DeviceModelWeights,
        shared: &std::sync::Arc<crate::gpu_expert_cache::Shared>,
        promo: &crate::gpu_expert_cache::Promotion,
        parts: &[StagePart],
    ) -> Result<(), String> {
        let slot = promo.victim_slot;
        let incoming_layer = shared.layer_of_pos.get(promo.incoming.layer).copied().ok_or("staged promotion layer out of range")?;
        let victim_layer = shared.layer_of_pos.get(promo.victim.layer).copied().ok_or("staged promotion victim layer out of range")?;
        let expert = match &self.layers[incoming_layer].ffn {
            Ffn::Moe(m) => m.experts.get(promo.incoming.expert).ok_or("staged promotion expert out of range")?,
            _ => return Err("staged promotion in a non-MoE layer".to_string()),
        };
        let (gate_part, up_part, down_part) = match parts {
            [g, u, d] if expert.gate.is_some() => (Some(g), u, d),
            [u, d] => (None, u, d),
            _ => return Err("staged promotion with the wrong number of projections".to_string()),
        };
        // The layer's device kinds (from the pool tables, built from the first upload): a part
        // whose device type differs would silently run the wrong kernels.
        let dm = weights.layers[incoming_layer]
            .moe
            .as_ref()
            .ok_or("staged promotion layer without device MoE weights")?;
        let slots = dm.slots.as_ref().ok_or("staged promotion layer is not slotted")?;
        let want_kinds = slots.kinds;
        if want_kinds[1] != up_part.quant_type || want_kinds[2] != down_part.quant_type || gate_part.is_some_and(|g| want_kinds[0] != g.quant_type) {
            return Err(format!(
                "staged promotion device type ({:?}, {:?}, {:?}) does not match the layer kinds {want_kinds:?}",
                gate_part.map(|g| g.quant_type),
                up_part.quant_type,
                down_part.quant_type
            ));
        }
        // Revalidate against the policy before touching the slot: between planning and
        // applying, the slot may have been emptied by an earlier failed promotion in this
        // batch (or reused by a fill staged after this one). Uploading into a slot the
        // policy no longer agrees on would leave tables and policy permanently inverted
        // (device runs the incoming expert where the policy reads the victim). A stale
        // promotion cancels cleanly here, before its first byte.
        {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            let incoming_now = policy.slot_of(promo.incoming);
            let stale = if promo.fill {
                policy.resident(promo.victim_slot).is_some() || incoming_now != crate::gpu_expert_cache::SlotOf::Missing
            } else {
                policy.slot_of(promo.victim) != crate::gpu_expert_cache::SlotOf::Resident(promo.victim_slot)
                    || incoming_now != crate::gpu_expert_cache::SlotOf::Missing
            };
            if stale {
                return Err("stale promotion: its slot changed since it was planned".to_string());
            }
        }
        let backend = self.backend.clone().ok_or("hot-expert promotion without a backend")?;
        let mut pool_guard = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool_guard.as_mut() else { return Err("expert pool missing at promotion".to_string()) };
        let Some((class, index)) = pool.locate(slot) else { return Err(format!("pool slot {slot} out of range")) };
        // A promotion may only overwrite a slot of the same size class: the class's device kinds
        // must equal the parts' device types (a mixed-format layer can share a byte size across
        // kinds, and the layer kinds above describe only its first expert).
        if let Some(class_kinds) = pool.class_kinds.get(class) {
            if class_kinds[1] != up_part.quant_type || class_kinds[2] != down_part.quant_type || gate_part.is_some_and(|g| class_kinds[0] != g.quant_type) {
                return Err(format!(
                    "staged promotion device type ({:?}, {:?}, {:?}) does not match its slot class kinds {class_kinds:?}",
                    gate_part.map(|g| g.quant_type),
                    up_part.quant_type,
                    down_part.quant_type
                ));
            }
        }
        let cell = pool.slots.get_mut(class).and_then(|c| c.get_mut(index)).ok_or("pool slot missing")?;
        // Check every size before the first byte: a part, extra table or bias that does not
        // fit cancels with the victim still resident. Only a failure during the uploads
        // themselves (after bytes landed) empties the slot.
        {
            let check_part = |what: &str, part: &StagePart, buf: Option<&crate::backend::DeviceBuffer>, extra_buf: &Option<crate::backend::DeviceBuffer>| -> Result<(), String> {
                let Some(buf) = buf else {
                    return Err(format!("pool slot without a {what} buffer"));
                };
                if part.bytes.len() > buf.size {
                    return Err(format!("staged {what} ({} bytes) does not fit its slot ({} bytes)", part.bytes.len(), buf.size));
                }
                if part.extra.as_ref().is_some_and(|e| !e.is_empty()) {
                    match extra_buf {
                        Some(eb) if part.extra.as_ref().unwrap().len() <= eb.size => {}
                        _ => return Err(format!("staged {what} extra bytes do not fit its slot")),
                    }
                }
                Ok(())
            };
            if let Some(gate) = gate_part {
                check_part("gate", gate, cell.gate.as_ref(), &cell.gate_extra)?;
                if let (Some(bias), Some(dst)) = (expert.gate.as_ref().and_then(|g| g.bias.as_deref()), cell.gate_bias.as_ref()) {
                    if bias.len() * 4 > dst.size {
                        return Err("staged gate bias does not fit its slot".to_string());
                    }
                }
            }
            check_part("up", up_part, Some(&cell.up), &cell.up_extra)?;
            if let (Some(bias), Some(dst)) = (expert.up.bias.as_deref(), cell.up_bias.as_ref()) {
                if bias.len() * 4 > dst.size {
                    return Err("staged up bias does not fit its slot".to_string());
                }
            }
            check_part("down", down_part, Some(&cell.down), &cell.down_extra)?;
            if let (Some(bias), Some(dst)) = (expert.down.bias.as_deref(), cell.down_bias.as_ref()) {
                if bias.len() * 4 > dst.size {
                    return Err("staged down bias does not fit its slot".to_string());
                }
            }
        }
        // Upload the converted bytes into the existing buffers (stream order). A part larger
        // than its slot is an error, never a silent reallocation. From the first uploaded byte
        // on, a failure leaves a mixed expert in the slot (new gate, old up/down, or worse):
        // the error is tagged `emptied:` and the caller empties the slot in the policy and
        // nulls both table entries, so the victim is never resident over mixed bytes and the
        // next token cannot compute wrong numbers silently. Failures before the first upload
        // (kinds, shapes, sizes, a missing gate buffer) cancel cleanly with the victim resident.
        let upload_bias = |stream: &mut dyn crate::backend::Stream, dst: &mut Option<crate::backend::DeviceBuffer>, bias: Option<&[f32]>, what: &str| -> Result<(), String> {
            if let (Some(bias), Some(dst)) = (bias, dst.as_mut()) {
                let bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
                if bytes.len() > dst.size {
                    return Err(format!("staged {what} bias ({} bytes) does not fit its pool slot ({} bytes)", bytes.len(), dst.size));
                }
                stream.upload(dst, &bytes).map_err(|e| format!("emptied: {e}"))?;
            }
            Ok(())
        };
        let mut first_byte = false;
        macro_rules! upload_part {
            ($buf:expr, $part:expr, $extra:expr, $what:literal) => {{
                if !$part.bytes.is_empty() || $part.extra.as_ref().is_some_and(|e| !e.is_empty()) {
                    first_byte = true;
                }
                backend
                    .upload_expert_device_part(stream, $buf, &$part.bytes, $extra, $part.extra.as_deref())
                    .map_err(|e| if first_byte { format!("emptied: {e}") } else { e.to_string() })?;
            }};
        }
        if let Some(gate) = gate_part {
            let gate_buf = cell.gate.as_mut().ok_or("pool slot without a gate buffer")?;
            upload_part!(gate_buf, gate, cell.gate_extra.as_mut(), "gate");
            upload_bias(stream, &mut cell.gate_bias, expert.gate.as_ref().and_then(|g| g.bias.as_deref()), "gate")?;
        }
        upload_part!(&mut cell.up, up_part, cell.up_extra.as_mut(), "up");
        upload_bias(stream, &mut cell.up_bias, expert.up.bias.as_deref(), "up")?;
        upload_part!(&mut cell.down, down_part, cell.down_extra.as_mut(), "down");
        upload_bias(stream, &mut cell.down_bias, expert.down.bias.as_deref(), "down")?;
        drop(pool_guard);
        // Rewrite the table entries now (in stream order): the incoming expert points at the
        // slot, the victim is nulled -- a fill names one entry only, written once. The layers'
        // `slot_of` views are refreshed in `apply_staged_promotions` after the policy move.
        let entries: &[(usize, usize, bool)] = if promo.fill {
            &[(incoming_layer, promo.incoming.expert, true)]
        } else {
            &[(incoming_layer, promo.incoming.expert, true), (victim_layer, promo.victim.expert, false)]
        };
        self.rewrite_pool_tables(weights, entries, slot, Some(promo))
            .map_err(|e| format!("emptied: {e}"))
    }
    /// Refresh one layer's `slot_of` view from the policy (the authoritative residency table).
    fn refresh_layer_slot_of(&self, weights: &DeviceModelWeights, layer: usize) {
        let Some(dm) = weights.layers[layer].moe.as_ref() else { return };
        let Some(slots) = dm.slots.as_ref() else { return };
        let Some(pos) = self.gpu_policy_pos_of(layer) else { return };
        let Some(shared) = self.gpu_experts() else { return };
        let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
        let mut view = slots.slot_of.lock().unwrap_or_else(|e| e.into_inner());
        for (e, cell) in view.iter_mut().enumerate() {
            *cell = match policy.slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e }) {
                crate::gpu_expert_cache::SlotOf::Resident(slot) => Some(slot),
                crate::gpu_expert_cache::SlotOf::Missing => None,
            };
        }
    }

    /// Rewrite the pointer, bias and scale table entries of the given (layer, expert) after a
    /// promotion: present experts point at their slot's buffers, missing ones are null (scale 1).
    /// A promotion calls this with the incoming entry present and the victim entry missing (one
    /// entry for a fill, where victim and incoming are the same expert in an empty slot). The
    /// caller uploads the incoming bytes into the slot's existing buffers first, in stream order,
    /// so the entry writes here are ordered after them on the same stream; the policy move follows
    /// in `apply_staged_promotions`.
    fn rewrite_pool_tables(
        &self,
        weights: &DeviceModelWeights,
        entries: &[(usize, usize, bool)],
        slot: usize,
        promo: Option<&crate::gpu_expert_cache::Promotion>,
    ) -> Result<(), String> {
        let backend = self.backend.clone().ok_or("hot-expert promotion without a backend")?;
        let pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_ref() else { return Ok(()) };
        for &(layer, expert_idx, present) in entries {
            let Some(dm) = weights.layers[layer].moe.as_ref() else { continue };
            let Some(slots) = dm.slots.as_ref() else { continue };
            let Some(tables) = slots.tables.as_ref() else { continue };
            // The slot buffers behind a present entry: the promotion's slot for the incoming
            // expert (the policy still counts the victim resident, so `slot_of` cannot name it).
            let cell: Option<&PoolSlot> = if present {
                let is_incoming = promo.is_some_and(|q| {
                    let pos = self.gpu_policy_pos_of(layer).unwrap_or(usize::MAX);
                    q.incoming.layer == pos && q.incoming.expert == expert_idx
                });
                if is_incoming {
                    pool.get(slot)
                } else {
                    match slots.slot_of.lock().unwrap_or_else(|e| e.into_inner()).get(expert_idx).copied().flatten() {
                        Some(s) => pool.get(s),
                        None => None,
                    }
                }
            } else {
                None
            };
            let write = |table: &crate::backend::DeviceBuffer, buf: Option<&crate::backend::DeviceBuffer>| -> Result<(), String> {
                backend.write_pool_entry(table, expert_idx, buf).map_err(|e| e.to_string())
            };
            if let Some(gt) = tables.0.as_ref() {
                write(gt, cell.and_then(|c| c.gate.as_ref()))?;
            }
            write(&tables.1, cell.map(|c| &c.up))?;
            write(&tables.2, cell.map(|c| &c.down))?;
            if let Some(bt) = slots.bias_tables.0.as_ref() {
                write(bt, cell.and_then(|c| c.gate_bias.as_ref()))?;
            }
            if let Some(bt) = slots.bias_tables.1.as_ref() {
                write(bt, cell.and_then(|c| c.up_bias.as_ref()))?;
            }
            if let Some(bt) = slots.bias_tables.2.as_ref() {
                write(bt, cell.and_then(|c| c.down_bias.as_ref()))?;
            }
            // Scale entries (one f32 per expert): the incoming expert's host scale when present,
            // 1.0 for the victim (never read: its pairs are dropped by the sort).
            let host_expert = match &self.layers[layer].ffn {
                Ffn::Moe(m) => m.experts.get(expert_idx),
                _ => None,
            };
            self.write_scale_entries(&slots.scale_tables, expert_idx, present, host_expert)?;
        }
        Ok(())
    }

    /// Write one expert's three scale entries (gate/up/down) into the layer's scale tables:
    /// the host scale of a present expert, 1.0 of a missing one. Tables are f32 buffers (one
    /// value per expert), so the entry offset is `expert * 4`.
    fn write_scale_entries(
        &self,
        scale_tables: &(Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>),
        expert_idx: usize,
        present: bool,
        host_expert: Option<&Expert>,
    ) -> Result<(), String> {
        let backend = self.backend.clone().ok_or("hot-expert promotion without a backend")?;
        let gate_v = if present { host_expert.and_then(|e| e.gate.as_ref()).map_or(1.0, |g| g.scale) } else { 1.0 };
        let up_v = if present { host_expert.map_or(1.0, |e| e.up.scale) } else { 1.0 };
        let down_v = if present { host_expert.map_or(1.0, |e| e.down.scale) } else { 1.0 };
        for (table, value) in [(&scale_tables.0, gate_v), (&scale_tables.1, up_v), (&scale_tables.2, down_v)] {
            if let Some(tbl) = table.as_ref() {
                backend.write_table_entries(tbl, expert_idx * 4, &value.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }
}
