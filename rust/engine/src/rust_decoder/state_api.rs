//! Copying the recurrent state of a sequence out of the decoder and back in.
//!
//! Layers without a KV cache (Mamba-1/2, Gated DeltaNet, KDA, ShortConv, RWKV, ...) fold the whole history of a sequence into a
//! small fixed-size state, so a prefix cache or a speculative-decoding rollback cannot work by pointing at old KV blocks: the
//! state at the wanted position has to be copied. The decoder keeps these states per sequence, keyed by the first KV block
//! of the sequence (`tables[row * stride]`), on the host (`states`) and, for layer kinds with device kernels, in one device
//! buffer per sequence (`device_states`). This module snapshots and restores both.
//!
//! Typical use (speculative decoding): `snapshot_state(first)` before verifying `k` draft tokens, then `restore_state(first, &snapshot)`
//! when some of them are rejected and the verified prefix is decoded again; a prefix cache stores one snapshot per cached prefix
//! and restores it into the key of the new sequence.
use super::*;
use crate::backend::DeviceBuffer;
use std::collections::HashMap;

/// A state that can be copied out and put back.
pub trait RecurrentState {
    /// Plain data holding everything needed to continue from this point.
    type Snapshot: Clone;
    /// Number of tokens folded into the state.
    fn tokens(&self) -> usize;
    fn snapshot(&self) -> Self::Snapshot;
    fn restore(&mut self, snapshot: &Self::Snapshot);
}

/// Recurrent state of one host layer of one sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStateSnapshot {
    /// Tokens folded into the state.
    pub tokens: usize,
    /// Convolution history (`kernel - 1` inputs per channel), empty for layers without a convolution.
    pub conv: Vec<f32>,
    /// Recurrent matrix/vector state.
    pub rec: Vec<f32>,
}

impl RecurrentState for LayerState {
    type Snapshot = LayerStateSnapshot;
    fn tokens(&self) -> usize {
        self.len
    }
    fn snapshot(&self) -> LayerStateSnapshot {
        LayerStateSnapshot { tokens: self.len, conv: self.conv.clone(), rec: self.rec.clone() }
    }
    fn restore(&mut self, snapshot: &LayerStateSnapshot) {
        self.len = snapshot.tokens;
        self.conv.clone_from(&snapshot.conv);
        self.rec.clone_from(&snapshot.rec);
    }
}

/// Everything a sequence keeps outside the KV cache.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequenceSnapshot {
    /// One entry per decoder layer; `None` for layers without host state.
    pub host: Vec<Option<LayerStateSnapshot>>,
    /// Bytes of the device state buffer (all layers of the kind that runs on the device) and the tokens folded into each layer.
    pub device: Option<(Vec<u8>, Vec<usize>)>,
    /// Qwen3.8-Flash-Next: the n-gram ids, convolution histories and indexer keys that live beside the layer states.
    pub(super) qwen4: Option<qwen4::Q4Snapshot>,
}

/// Short-lived recurrent state snapshot used across a single speculative verification pass: keeps device state on-device.
pub struct VerifySnapshot {
    host: Vec<Option<LayerStateSnapshot>>,
    device: Option<(crate::backend::DeviceBuffer, Vec<usize>)>,
    qwen4: Option<qwen4::Q4Snapshot>,
}

/// Copies of one wanted point: one entry per layer, with the generation (request) it was taken in.
type PointCopies = Vec<Option<(u64, LayerStateSnapshot)>>;
/// Pooled device checkpoint slots per sequence: `(generation, folded_tokens, buffer)`.
type DevicePointCopies = Vec<Option<(u64, usize, DeviceBuffer)>>;

/// Copies of the recurrent state taken in the middle of a pass, at token counts a caller asked for (see
/// `RustDecoder::want_step_checkpoints`). The buffers of a sequence are kept and overwritten by the next pass, so a verification
/// step does not allocate the state again.
#[derive(Default)]
pub struct StepCheckpoints {
    /// Per sequence (first KV block): the generation of the current request and the token counts to copy at.
    want: HashMap<i64, (u64, Vec<usize>)>,
    /// Per sequence: for every wanted point, one copy per layer with the generation it was taken in.
    taken: HashMap<i64, Vec<PointCopies>>,
    /// Per sequence (device Ink2): pooled state buffers holding conv snapshots after specific tokens.
    device_taken: HashMap<i64, DevicePointCopies>,
    generation: u64,
}

impl StepCheckpoints {
    pub(super) fn want(&mut self, first: i64, points: Vec<usize>) {
        self.generation += 1;
        if points.is_empty() {
            self.want.remove(&first);
        } else {
            self.want.insert(first, (self.generation, points));
        }
    }

    /// The wanted points strictly inside a run that starts with `start` folded tokens and folds `rows` more, as offsets into the run.
    pub(super) fn points(&self, first: i64, start: usize, rows: usize) -> Vec<usize> {
        let mut inside: Vec<usize> =
            self.want.get(&first).map_or_else(Vec::new, |(_, p)| p.iter().filter(|&&c| c > start && c < start + rows).map(|&c| c - start).collect());
        inside.sort_unstable();
        inside.dedup();
        inside
    }

    /// Keep a copy of `state` (layer `layer` of `layers`) at `tokens` folded tokens, reusing the buffers of the last request.
    pub(super) fn record(&mut self, first: i64, tokens: usize, layers: usize, layer: usize, state: &LayerState) {
        let Some((generation, points)) = self.want.get(&first) else { return };
        let Some(index) = points.iter().position(|&p| p == tokens) else { return };
        let slots = self.taken.entry(first).or_default();
        if slots.len() <= index {
            slots.resize_with(index + 1, || vec![None; layers]);
        }
        let Some(slot) = slots[index].get_mut(layer) else { return };
        match slot {
            Some((g, copy)) if copy.rec.len() == state.rec.len() => {
                *g = *generation;
                copy.tokens = tokens;
                copy.conv.clone_from(&state.conv);
                // a DeltaNet state is a few MB per layer: copied on the decode threads, not by this one alone
                const CHUNK: usize = 1 << 16;
                crate::cpu_spin::chunks_mut(&mut copy.rec, CHUNK, |i, dst| dst.copy_from_slice(&state.rec[i * CHUNK..i * CHUNK + dst.len()]));
            }
            _ => *slot = Some((*generation, LayerStateSnapshot { tokens, conv: state.conv.clone(), rec: state.rec.clone() })),
        }
    }

    /// Ensure pooled device buffers exist for every wanted checkpoint inside `(start, start + rows)` and return `(row_idx, dev_addr)` pairs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_device(
        &mut self,
        backend: &dyn crate::backend::Backend,
        stream: &dyn crate::backend::Stream,
        free_pool: &mut Vec<DeviceBuffer>,
        first: i64,
        start: usize,
        rows: usize,
        buf_size: usize,
    ) -> Result<Vec<(usize, u64)>, String> {
        let Some((generation, points)) = self.want.get(&first) else {
            return Ok(Vec::new());
        };
        let generation = *generation;
        let mut inside: Vec<usize> = points.iter().copied().filter(|&c| c > start && c < start + rows).collect();
        if inside.is_empty() {
            return Ok(Vec::new());
        }
        inside.sort_unstable();
        inside.dedup();
        let slots = self.device_taken.entry(first).or_default();
        if slots.len() < inside.len() {
            slots.resize_with(inside.len(), || None);
        }
        let mut out = Vec::with_capacity(inside.len());
        for (idx, tokens) in inside.into_iter().enumerate() {
            let reuse_ok = matches!(&slots[idx], Some((_, _, b)) if b.size == buf_size);
            if !reuse_ok {
                if let Some((_, _, old)) = slots[idx].take() {
                    free_pool.push(old);
                }
                let buf = match free_pool.iter().position(|b| b.size == buf_size) {
                    Some(i) => free_pool.swap_remove(i),
                    None => backend.allocate_buffer(buf_size).map_err(|e| e.to_string())?,
                };
                slots[idx] = Some((generation, tokens, buf));
            }
            if let Some((g, t, b)) = slots[idx].as_mut() {
                *g = generation;
                *t = tokens;
                let addr = stream.buffer_device_addr(b).ok_or("backend missing buffer device address for step checkpoint")?;
                out.push((tokens - start - 1, addr));
            }
        }
        Ok(out)
    }

    pub(super) fn has_wants(&self) -> bool {
        !self.want.is_empty()
    }

    /// The device checkpoint buffer of the current request at `tokens` folded tokens.
    pub(super) fn device_copy(&self, first: i64, tokens: usize) -> Option<&DeviceBuffer> {
        let (generation, _) = self.want.get(&first)?;
        let slots = self.device_taken.get(&first)?;
        slots.iter().flatten().find(|(g, t, _)| *g == *generation && *t == tokens).map(|(_, _, b)| b)
    }

    /// The copies of the current request at `tokens`, one entry per layer (`None`: the layer left none).
    pub(super) fn copies(&self, first: i64, tokens: usize) -> Option<Vec<Option<&LayerStateSnapshot>>> {
        let (generation, points) = self.want.get(&first)?;
        let index = points.iter().position(|&p| p == tokens)?;
        let slots = self.taken.get(&first)?.get(index)?;
        Some(slots.iter().map(|s| s.as_ref().filter(|(g, _)| g == generation).map(|(_, c)| c)).collect())
    }

    /// Ends the request of a sequence (its buffers stay for the next one).
    pub(super) fn clear(&mut self, first: i64) {
        self.want.remove(&first);
    }

    #[cfg(test)]
    pub(super) fn forget(&mut self, first: i64) {
        self.forget_with_pool(first, None);
    }

    /// Drops everything kept for a sequence, returning any pooled device buffers to `free_pool`.
    pub(super) fn forget_with_pool(&mut self, first: i64, free_pool: Option<&mut Vec<DeviceBuffer>>) {
        self.want.remove(&first);
        self.taken.remove(&first);
        if let Some(slots) = self.device_taken.remove(&first) {
            if let Some(pool) = free_pool {
                for (_, _, buf) in slots.into_iter().flatten() {
                    pool.push(buf);
                }
            }
        }
    }
}

impl SequenceSnapshot {
    /// Tokens folded into the state (the smallest count over all layers that hold one).
    pub fn tokens(&self) -> Option<usize> {
        let host = self.host.iter().flatten().map(|l| l.tokens);
        let device = self.device.iter().flat_map(|(_, lens)| lens.iter().copied());
        host.chain(device).min()
    }

    /// Memory held by the snapshot.
    pub fn bytes(&self) -> usize {
        let host: usize = self.host.iter().flatten().map(|l| (l.conv.len() + l.rec.len()) * 4).sum();
        host + self.device.as_ref().map_or(0, |(b, _)| b.len()) + self.qwen4.as_ref().map_or(0, qwen4::Q4Snapshot::bytes)
    }
}

impl RustDecoder {
    /// Whether every recurrent layer of this decoder can leave a copy of its state in the middle of a pass
    /// (`want_step_checkpoints`): host DeltaNet layers and device Inkling2 layers can.
    pub fn step_checkpoints_supported(&self) -> bool {
        (self.backend.is_none()
            && self.v4.is_none()
            && self.inkling.is_none()
            && self.inkling2.is_none()
            && self.minimax3.is_none()
            && self.qwen4.is_none()
            && self.layers.iter().all(|l| matches!(l.attn, Attn::Std { .. } | Attn::Mla(_) | Attn::None | Attn::Linear(_)) && l.parallel.is_none() && l.zaya.is_none()))
            || (self.ink2_device && self.par.is_none() && self.backend.is_some() && self.backend_stream.is_some())
    }

    /// Ask the next pass of the sequence whose first KV block is `first` to copy its recurrent state when `points` tokens are folded
    /// in (the verification of draft tokens: one point after the verified token and after every draft token but the last). A
    /// rejection then restores the copy at the accepted length (`restore_step_checkpoint`) instead of running the accepted tokens
    /// through the layers again.
    pub fn want_step_checkpoints(&self, first: i64, points: Vec<usize>) -> Result<(), String> {
        self.step_ckpts.lock().map_err(|_| "step checkpoint lock poisoned")?.want(first, points);
        Ok(())
    }

    /// Puts back the state the last pass left at `tokens` folded tokens. `false` when no complete copy exists (the caller then
    /// has to roll back another way). The checkpoints of the sequence are dropped either way.
    pub fn restore_step_checkpoint(&self, first: i64, tokens: usize) -> Result<bool, String> {
        if self.ink2_device {
            let Some(stream_arc) = self.backend_stream.as_ref() else {
                return Ok(false);
            };
            let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
            let mut ckpts = self.step_ckpts.lock().map_err(|_| "step checkpoint lock poisoned")?;
            let restored = (|| -> Result<bool, String> {
                let Some(saved) = ckpts.device_copy(first, tokens) else {
                    return Ok(false);
                };
                let Some(seq) = store.map.get_mut(&first) else {
                    return Ok(false);
                };
                if seq.buf.size != saved.size {
                    return Ok(false);
                }
                let mut stream = stream_arc.lock().map_err(|_| "device stream lock poisoned")?;
                stream.copy_buffer(&mut seq.buf, saved).map_err(|e| e.to_string())?;
                seq.lens.fill(tokens);
                Ok(true)
            })();
            ckpts.clear(first);
            return restored;
        }
        // the lock order of `delta_forward`: the states, then the copies
        let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
        let mut ckpts = self.step_ckpts.lock().map_err(|_| "step checkpoint lock poisoned")?;
        let restored = (|| {
            let saved = ckpts.copies(first, tokens)?;
            let seq = store.map.get_mut(&first)?;
            // every layer that holds a state must have left its copy, else the rollback would be partial
            let complete = seq.layers.iter().zip(saved.iter().copied().chain(std::iter::repeat(None))).all(|(live, copy)| live.is_none() || copy.is_some());
            if !complete {
                return None;
            }
            for (live, copy) in seq.layers.iter_mut().zip(&saved) {
                if let (Some(state), Some(copy)) = (live.as_mut(), copy) {
                    state.restore(copy);
                }
            }
            Some(())
        })()
        .is_some();
        ckpts.clear(first);
        Ok(restored)
    }

    /// Ends the checkpoint request of a sequence (the copy buffers are kept for its next verification).
    pub fn clear_step_checkpoints(&self, first: i64) {
        if let Ok(mut c) = self.step_ckpts.lock() {
            c.clear(first);
        }
    }

    /// Whether the model keeps state that a snapshot has to cover.
    pub fn has_recurrent_state(&self) -> bool {
        self.v4.is_some() || self.inkling.is_some() || self.inkling2.is_some() || self.minimax3.is_some() || self.layers.iter().any(|l| !matches!(l.attn, Attn::Std { .. } | Attn::Mla(_) | Attn::None) || l.parallel.is_some())
    }

    /// Copies the recurrent state of the sequence whose first KV block is `first`. `None`: the sequence holds no state yet.
    pub fn snapshot_state(&self, first: i64) -> Result<Option<SequenceSnapshot>, String> {
        let host = {
            let store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            store
                .map
                .get(&first)
                .map(|seq| seq.layers.iter().map(|l| l.as_ref().map(RecurrentState::snapshot)).collect::<Vec<_>>())
        };
        let device = {
            let store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
            match (store.map.get(&first), &self.backend_stream) {
                (Some(seq), Some(stream)) => {
                    let mut bytes = vec![0u8; seq.buf.size];
                    let mut stream = stream.lock().map_err(|_| "device stream lock poisoned")?;
                    stream.synchronize().map_err(|e| e.to_string())?;
                    stream.download(&mut bytes, &seq.buf).map_err(|e| e.to_string())?;
                    Some((bytes, seq.lens.clone()))
                }
                _ => None,
            }
        };
        let qwen4 = match &self.qwen4 {
            Some(model) => model.snapshot(first)?,
            None => None,
        };
        if host.is_none() && device.is_none() && qwen4.is_none() {
            return Ok(None);
        }
        Ok(Some(SequenceSnapshot { host: host.unwrap_or_default(), device, qwen4 }))
    }

    /// Puts a snapshot back as the state of the sequence whose first KV block is `first` (creating the entry when needed).
    /// The next forward pass for that sequence must continue at `snapshot.tokens()`.
    pub fn restore_state(&self, first: i64, snapshot: &SequenceSnapshot) -> Result<(), String> {
        if !snapshot.host.is_empty() {
            if snapshot.host.len() != self.layers.len() {
                return Err(format!("snapshot has {} layers, the model {}", snapshot.host.len(), self.layers.len()));
            }
            let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                    store.map.remove(&oldest);
                }
            }
            let layers = self.layers.len();
            let seq = store
                .map
                .entry(first)
                .or_insert_with(|| SeqState { used: clock, layers: (0..layers).map(|_| None).collect() });
            seq.used = clock;
            for (slot, saved) in seq.layers.iter_mut().zip(&snapshot.host) {
                match (slot.as_mut(), saved) {
                    (Some(state), Some(saved)) => state.restore(saved),
                    (_, Some(saved)) => {
                        *slot = Some(LayerState { len: saved.tokens, conv: saved.conv.clone(), rec: saved.rec.clone() })
                    }
                    (_, None) => *slot = None,
                }
            }
        }
        if let Some(model) = &self.qwen4 {
            model.restore(first, snapshot.qwen4.as_ref(), self.state_capacity)?;
        }
        if let Some((bytes, lens)) = &snapshot.device {
            let (Some(backend), Some(stream)) = (&self.backend, &self.backend_stream) else {
                return Err("snapshot holds device state but the decoder has no accelerator".into());
            };
            let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) {
                if store.map.len() >= self.state_capacity {
                    if let Some(key) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                        if let Some(old) = store.map.remove(&key) {
                            store.free.push(old.buf);
                        }
                    }
                }
                let buf = match store.free.pop() {
                    Some(buf) => buf,
                    None => backend.allocate_buffer(bytes.len()).map_err(|e| e.to_string())?,
                };
                store.map.insert(first, DeviceSeq { used: clock, buf, lens: lens.clone() });
            }
            let seq = store.map.get_mut(&first).ok_or("recurrent state vanished")?;
            if seq.buf.size != bytes.len() {
                return Err("snapshot size differs from the device state buffer".into());
            }
            let mut stream = stream.lock().map_err(|_| "device stream lock poisoned")?;
            stream.upload(&mut seq.buf, bytes).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            seq.lens.clone_from(lens);
            seq.used = clock;
        }
        Ok(())
    }

    /// Copies the recurrent state for speculative verification, keeping device state in a pooled GPU buffer without synchronizing.
    pub fn snapshot_verify_state(&self, first: i64) -> Result<Option<VerifySnapshot>, String> {
        let host = {
            let store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            store
                .map
                .get(&first)
                .map(|seq| seq.layers.iter().map(|l| l.as_ref().map(RecurrentState::snapshot)).collect::<Vec<_>>())
        };
        let device = {
            let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
            match (store.map.get(&first).map(|s| (s.buf.clone(), s.lens.clone())), &self.backend, &self.backend_stream) {
                (Some((src_buf, lens)), Some(backend), Some(stream)) => {
                    let mut snap_buf = if let Some(idx) = store.free.iter().position(|b| b.size == src_buf.size) {
                        store.free.swap_remove(idx)
                    } else {
                        backend.allocate_buffer(src_buf.size).map_err(|e| e.to_string())?
                    };
                    let mut stream = stream.lock().map_err(|_| "device stream lock poisoned")?;
                    stream.copy_buffer(&mut snap_buf, &src_buf).map_err(|e| e.to_string())?;
                    Some((snap_buf, lens))
                }
                _ => None,
            }
        };
        let qwen4 = match &self.qwen4 {
            Some(model) => model.snapshot(first)?,
            None => None,
        };
        if host.is_none() && device.is_none() && qwen4.is_none() {
            return Ok(None);
        }
        Ok(Some(VerifySnapshot { host: host.unwrap_or_default(), device, qwen4 }))
    }

    /// Restores a verification snapshot without host-device transfers or stream synchronization for pure device state.
    pub fn restore_verify_state(&self, first: i64, snapshot: &VerifySnapshot) -> Result<(), String> {
        if !snapshot.host.is_empty() {
            if snapshot.host.len() != self.layers.len() {
                return Err(format!("snapshot has {} layers, the model {}", snapshot.host.len(), self.layers.len()));
            }
            let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                    store.map.remove(&oldest);
                }
            }
            let layers = self.layers.len();
            let seq = store
                .map
                .entry(first)
                .or_insert_with(|| SeqState { used: clock, layers: (0..layers).map(|_| None).collect() });
            seq.used = clock;
            for (slot, saved) in seq.layers.iter_mut().zip(&snapshot.host) {
                match (slot.as_mut(), saved) {
                    (Some(state), Some(saved)) => state.restore(saved),
                    (_, Some(saved)) => {
                        *slot = Some(LayerState { len: saved.tokens, conv: saved.conv.clone(), rec: saved.rec.clone() })
                    }
                    (_, None) => *slot = None,
                }
            }
        }
        if let Some(model) = &self.qwen4 {
            model.restore(first, snapshot.qwen4.as_ref(), self.state_capacity)?;
        }
        if let Some((snap_buf, lens)) = &snapshot.device {
            let (Some(backend), Some(stream)) = (&self.backend, &self.backend_stream) else {
                return Err("snapshot holds device state but the decoder has no accelerator".into());
            };
            let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
            store.clock += 1;
            let clock = store.clock;
            if !store.map.contains_key(&first) {
                if store.map.len() >= self.state_capacity {
                    if let Some(key) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                        if let Some(old) = store.map.remove(&key) {
                            store.free.push(old.buf);
                        }
                    }
                }
                let buf = match store.free.iter().position(|b| b.size == snap_buf.size).map(|i| store.free.swap_remove(i)) {
                    Some(buf) => buf,
                    None => backend.allocate_buffer(snap_buf.size).map_err(|e| e.to_string())?,
                };
                store.map.insert(first, DeviceSeq { used: clock, buf, lens: lens.clone() });
            }
            let seq = store.map.get_mut(&first).ok_or("recurrent state vanished")?;
            if seq.buf.size != snap_buf.size {
                return Err("snapshot size differs from the device state buffer".into());
            }
            let mut stream = stream.lock().map_err(|_| "device stream lock poisoned")?;
            stream.copy_buffer(&mut seq.buf, snap_buf).map_err(|e| e.to_string())?;
            seq.lens.clone_from(lens);
            seq.used = clock;
        }
        Ok(())
    }

    /// Returns a verification snapshot's temporary device buffer to the pool for reuse.
    pub fn release_verify_state(&self, mut snapshot: VerifySnapshot) {
        if let Some((buf, _)) = snapshot.device.take() {
            if let Ok(mut store) = self.device_states.lock() {
                store.free.push(buf);
            }
        }
    }

    /// Prepare pooled device step-checkpoint buffers for every Inkling2 run that asked for checkpoints.
    pub(super) fn prepare_ink2_step_checkpoints(
        &self,
        stream: &dyn crate::backend::Stream,
        plan: &[super::DeltaPlanRun],
    ) -> Result<(Vec<u64>, usize), String> {
        let Some(backend) = self.backend.as_ref() else {
            return Ok((Vec::new(), 0));
        };
        let mut store = self.device_states.lock().map_err(|_| "recurrent state lock poisoned")?;
        let mut ckpts = self.step_ckpts.lock().map_err(|_| "step checkpoint lock poisoned")?;
        if !ckpts.has_wants() {
            return Ok((Vec::new(), 0));
        }
        let mut per_run = Vec::with_capacity(plan.len());
        let mut stride = 0usize;
        for run in plan {
            let entries = ckpts.prepare_device(&**backend, stream, &mut store.free, run.first, run.position, run.n, run.buf.size)?;
            if let Some(mx) = entries.iter().map(|&(i, _)| i + 1).max() {
                stride = stride.max(mx);
            }
            per_run.push(entries);
        }
        if stride == 0 {
            return Ok((Vec::new(), 0));
        }
        let mut ptrs = vec![0u64; plan.len() * stride];
        for (r, entries) in per_run.into_iter().enumerate() {
            for (i, addr) in entries {
                ptrs[r * stride + i] = addr;
            }
        }
        Ok((ptrs, stride))
    }

    /// Forgets the recurrent state of a finished sequence.
    pub fn forget_state(&self, first: i64) {
        if let Some(model) = &self.qwen4 {
            model.forget(first);
        }
        if let Ok(mut store) = self.states.lock() {
            store.map.remove(&first);
        }
        if let Ok(mut store) = self.device_states.lock() {
            if let Some(old) = store.map.remove(&first) {
                store.free.push(old.buf);
            }
            if let Ok(mut c) = self.step_ckpts.lock() {
                c.forget_with_pool(first, Some(&mut store.free));
            }
        } else if let Ok(mut c) = self.step_ckpts.lock() {
            c.forget_with_pool(first, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_checkpoints_are_taken_inside_a_run_and_reuse_their_buffers() {
        let mut c = StepCheckpoints::default();
        c.want(7, vec![11, 12]);
        assert_eq!(c.points(7, 10, 3), vec![1, 2]);
        assert!(c.points(7, 12, 3).is_empty(), "a point at the start of a run is not inside it");
        assert!(c.points(8, 10, 3).is_empty());
        let state = LayerState { len: 11, conv: vec![1.0], rec: vec![2.0] };
        c.record(7, 11, 3, 1, &state);
        let copies = c.copies(7, 11).expect("recorded");
        assert_eq!(copies[1].map(|s| s.tokens), Some(11));
        assert!(copies[0].is_none() && copies[2].is_none());
        // a new request does not see the copies of the last one, but writes into the same buffers
        c.clear(7);
        assert!(c.copies(7, 11).is_none());
        c.want(7, vec![20]);
        assert!(c.copies(7, 20).expect("buffers kept")[1].is_none(), "stale copy of the earlier request");
        c.record(7, 20, 3, 1, &LayerState { len: 20, conv: vec![3.0], rec: vec![4.0] });
        assert_eq!(c.copies(7, 20).unwrap()[1].map(|s| (s.tokens, s.rec[0])), Some((20, 4.0)));
        c.forget(7);
        assert!(c.copies(7, 20).is_none());
    }

    #[test]
    fn layer_state_snapshot_round_trips() {
        let mut state = LayerState { len: 3, conv: vec![1.0, 2.0], rec: vec![0.5; 4] };
        let saved = state.snapshot();
        state.len = 9;
        state.conv.fill(7.0);
        state.rec.push(1.0);
        state.restore(&saved);
        assert_eq!((state.len, state.conv.as_slice(), state.rec.len()), (3, &[1.0, 2.0][..], 4));
        assert_eq!(state.tokens(), 3);
    }

    #[test]
    fn sequence_snapshot_reports_tokens_and_bytes() {
        let layer = |tokens| Some(LayerStateSnapshot { tokens, conv: vec![0.0; 2], rec: vec![0.0; 6] });
        let snap = SequenceSnapshot { host: vec![layer(5), None, layer(4)], device: Some((vec![0; 16], vec![7])), qwen4: None };
        assert_eq!(snap.tokens(), Some(4));
        assert_eq!(snap.bytes(), 2 * 8 * 4 + 16);
        assert_eq!(SequenceSnapshot::default().tokens(), None);
    }
}
