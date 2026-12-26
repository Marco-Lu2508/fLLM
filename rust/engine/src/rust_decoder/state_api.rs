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

/// Default channel width for StateTier ("Run Exact, Rest Compressed", arXiv:2612.07603v1)
/// per-channel symmetric INT8 quantization of resting recurrent state snapshots.
const STATE_TIER_CHANNEL: usize = 128;

/// Whether resting checkpoints are rounded to INT8 (`FLLM_STATE_TIER=1`). Off unless it is asked for: the rounding error of the
/// recurrent state moves the probabilities of everything after it (up to 0.64 in the log-probability of a likely token of
/// Qwen3.5-0.8B), so an answer read from a checkpoint would no longer be the one of a full read.
pub fn state_tier_enabled() -> bool {
    state_tier_from(&std::env::var("FLLM_STATE_TIER").unwrap_or_default())
}

fn state_tier_from(text: &str) -> bool {
    matches!(text.trim().to_ascii_lowercase().as_str(), "1" | "on" | "yes" | "true")
}

fn quantize_f32_per_channel(data: &[f32], channel_width: usize) -> (Vec<i8>, Vec<f32>) {
    let width = channel_width.max(1);
    let num_channels = data.len().div_ceil(width);
    let mut q = Vec::with_capacity(data.len());
    let mut scales = Vec::with_capacity(num_channels);
    for chunk in data.chunks(width) {
        let max_abs = chunk
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        let inv = 1.0 / scale;
        scales.push(scale);
        for &v in chunk {
            let scaled = if v.is_finite() { v * inv } else { 0.0 };
            q.push(scaled.round().clamp(-127.0, 127.0) as i8);
        }
    }
    (q, scales)
}

fn dequantize_i8_per_channel(q: &[i8], scales: &[f32], channel_width: usize) -> Vec<f32> {
    let width = channel_width.max(1);
    let mut out = Vec::with_capacity(q.len());
    for (chunk, &scale) in q.chunks(width).zip(scales.iter()) {
        for &v in chunk {
            out.push(f32::from(v) * scale);
        }
    }
    out
}

/// Per-channel INT8 compressed representation of a single recurrent layer's resting snapshot.
#[derive(Clone, Debug)]
pub struct CompressedLayerStateSnapshot {
    pub tokens: usize,
    pub conv: Vec<f32>,
    pub rec_q: Vec<i8>,
    pub rec_scales: Vec<f32>,
    pub channel_width: usize,
}

impl CompressedLayerStateSnapshot {
    fn from_exact(exact: LayerStateSnapshot) -> Self {
        let rec_q_width = STATE_TIER_CHANNEL;
        let (rec_q, rec_scales) = quantize_f32_per_channel(&exact.rec, rec_q_width);
        Self {
            tokens: exact.tokens,
            conv: exact.conv,
            rec_q,
            rec_scales,
            channel_width: rec_q_width,
        }
    }

    fn to_exact(&self) -> LayerStateSnapshot {
        LayerStateSnapshot {
            tokens: self.tokens,
            conv: self.conv.clone(),
            rec: dequantize_i8_per_channel(&self.rec_q, &self.rec_scales, self.channel_width),
        }
    }

    fn bytes(&self) -> usize {
        self.conv.len() * 4 + self.rec_q.len() + self.rec_scales.len() * 4
    }
}

/// Per-channel INT8 compressed device recurrent state payload stored in host RAM while resting.
#[derive(Clone, Debug)]
pub struct CompressedDeviceState {
    q: Vec<i8>,
    scales: Vec<f32>,
    channel_width: usize,
    lens: Vec<usize>,
}

impl CompressedDeviceState {
    fn from_raw(bytes: &[u8], lens: &[usize]) -> Option<Self> {
        if bytes.len() < 1024 || !bytes.len().is_multiple_of(4) {
            return None;
        }
        let words: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        if words.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let (q, scales) = quantize_f32_per_channel(&words, STATE_TIER_CHANNEL);
        Some(Self {
            q,
            scales,
            channel_width: STATE_TIER_CHANNEL,
            lens: lens.to_vec(),
        })
    }

    fn to_raw(&self) -> (Vec<u8>, Vec<usize>) {
        let words = dequantize_i8_per_channel(&self.q, &self.scales, self.channel_width);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_ne_bytes());
        }
        (bytes, self.lens.clone())
    }

    fn bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }
}

/// Compressed payload of a resting `SequenceSnapshot` under StateTier.
#[derive(Clone, Debug)]
pub struct CompressedSequenceSnapshot {
    host: Vec<Option<CompressedLayerStateSnapshot>>,
    device_compressed: Option<CompressedDeviceState>,
    device_raw: Option<(Vec<u8>, Vec<usize>)>,
    pub(super) qwen4: Option<qwen4::Q4Snapshot>,
    raw_bytes: usize,
}

/// Resting recurrent checkpoint in host prefix cache: either exact `f32` or StateTier INT8-compressed.
#[derive(Clone, Debug)]
pub enum CachedSequenceSnapshot {
    Exact(SequenceSnapshot),
    Compressed(CompressedSequenceSnapshot),
}


/// Byte cursor of the exact snapshot codec below: every read checks its bounds, so a damaged file is an error, never a panic.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or("state snapshot size overflow")?;
        let out = self.bytes.get(self.at..end).ok_or("truncated state snapshot")?;
        self.at = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        let raw = self.take(n.checked_mul(4).ok_or("state snapshot size overflow")?)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
    fn i64s(&mut self) -> Result<Vec<i64>, String> {
        let n = self.u64()? as usize;
        let raw = self.take(n.checked_mul(8).ok_or("state snapshot size overflow")?)?;
        Ok(raw.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect())
    }
    fn usizes(&mut self) -> Result<Vec<usize>, String> {
        Ok(self.i64s()?.into_iter().map(|v| v.max(0) as usize).collect())
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn done(&self) -> bool {
        self.at == self.bytes.len()
    }
}

fn put_f32s(out: &mut Vec<u8>, values: &[f32]) {
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn put_i64s(out: &mut Vec<u8>, values: &[i64]) {
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn put_usizes(out: &mut Vec<u8>, values: &[usize]) {
    put_i64s(out, &values.iter().map(|&v| v as i64).collect::<Vec<_>>());
}
fn put_bytes(out: &mut Vec<u8>, values: &[u8]) {
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    out.extend_from_slice(values);
}

impl CachedSequenceSnapshot {
    /// Converts an exact `SequenceSnapshot` into a resting prefix-cache entry, compressing
    /// recurrent state matrices to per-channel INT8 + `f32` scales when `compress` is enabled.
    pub fn compress_resting(snap: SequenceSnapshot, compress: bool) -> Self {
        if !compress {
            return Self::Exact(snap);
        }
        let raw_bytes = snap.bytes();
        let has_compressible_host = snap.host.iter().flatten().any(|l| l.rec.len() >= 128);
        let device_compressed = snap
            .device
            .as_ref()
            .and_then(|(bytes, lens)| CompressedDeviceState::from_raw(bytes, lens));
        if !has_compressible_host && device_compressed.is_none() {
            return Self::Exact(snap);
        }
        let host = snap
            .host
            .into_iter()
            .map(|opt| opt.map(CompressedLayerStateSnapshot::from_exact))
            .collect();
        let device_raw = if device_compressed.is_some() { None } else { snap.device };
        Self::Compressed(CompressedSequenceSnapshot {
            host,
            device_compressed,
            device_raw,
            qwen4: snap.qwen4,
            raw_bytes,
        })
    }

    /// Reconstructs the `SequenceSnapshot` for active execution (`f32`).
    pub fn restore_exact(&self) -> SequenceSnapshot {
        match self {
            Self::Exact(s) => s.clone(),
            Self::Compressed(c) => SequenceSnapshot {
                host: c
                    .host
                    .iter()
                    .map(|opt| opt.as_ref().map(CompressedLayerStateSnapshot::to_exact))
                    .collect(),
                device: c
                    .device_compressed
                    .as_ref()
                    .map(CompressedDeviceState::to_raw)
                    .or_else(|| c.device_raw.clone()),
                qwen4: c.qwen4.clone(),
            },
        }
    }

    /// Actual host bytes held by the resting snapshot.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Exact(s) => s.bytes(),
            Self::Compressed(c) => {
                let host_bytes: usize = c.host.iter().flatten().map(CompressedLayerStateSnapshot::bytes).sum();
                let dev_bytes = c
                    .device_compressed
                    .as_ref()
                    .map_or_else(|| c.device_raw.as_ref().map_or(0, |(b, _)| b.len()), CompressedDeviceState::bytes);
                host_bytes + dev_bytes + c.qwen4.as_ref().map_or(0, qwen4::Q4Snapshot::bytes)
            }
        }
    }


    /// The exact `f32` bytes of a snapshot (its resting form on disk, and the payload inside a slot file): every layer, the
    /// device state bytes and the Qwen4 side state, in a fixed order. Lossless: the next token after a restore is the next token
    /// of a run that never stopped, which a compressed resting form cannot promise.
    pub fn encode_exact(snap: &SequenceSnapshot) -> Vec<u8> {
        let mut out = Vec::with_capacity(snap.bytes() + 64);
        out.extend_from_slice(&(snap.host.len() as u64).to_le_bytes());
        for layer in &snap.host {
            match layer {
                None => out.push(0),
                Some(layer) => {
                    out.push(1);
                    out.extend_from_slice(&(layer.tokens as u64).to_le_bytes());
                    put_f32s(&mut out, &layer.conv);
                    put_f32s(&mut out, &layer.rec);
                }
            }
        }
        match &snap.device {
            None => out.push(0),
            Some((bytes, lens)) => {
                out.push(1);
                put_bytes(&mut out, bytes);
                put_usizes(&mut out, lens);
            }
        }
        match &snap.qwen4 {
            None => out.push(0),
            Some(q4) => {
                out.push(1);
                out.extend_from_slice(&(q4.ple.len() as u64).to_le_bytes());
                for ple in &q4.ple {
                    match ple {
                        None => out.push(0),
                        Some(ple) => {
                            out.push(1);
                            out.extend_from_slice(&(ple.len as u64).to_le_bytes());
                            put_i64s(&mut out, &ple.ids);
                            put_f32s(&mut out, &ple.hist);
                        }
                    }
                }
                out.extend_from_slice(&(q4.index.len() as u64).to_le_bytes());
                for index in &q4.index {
                    match index {
                        None => out.push(0),
                        Some(index) => {
                            out.push(1);
                            out.extend_from_slice(&(index.len as u64).to_le_bytes());
                            put_f32s(&mut out, &index.raw);
                            put_f32s(&mut out, &index.blocks);
                        }
                    }
                }
            }
        }
        out
    }

    /// The inverse of `encode_exact`. A damaged buffer is an error that names the reason.
    pub fn decode_exact(bytes: &[u8]) -> Result<SequenceSnapshot, String> {
        let mut cur = Cursor { bytes, at: 0 };
        let layers = cur.u64()? as usize;
        if layers > 4096 {
            return Err(format!("state snapshot claims {layers} layers"));
        }
        let mut host = Vec::with_capacity(layers);
        for _ in 0..layers {
            host.push(match cur.u8()? {
                0 => None,
                1 => {
                    let tokens = cur.u64()? as usize;
                    let conv = cur.f32s()?;
                    let rec = cur.f32s()?;
                    Some(LayerStateSnapshot { tokens, conv, rec })
                }
                tag => return Err(format!("state snapshot layer tag {tag}")),
            });
        }
        let device = match cur.u8()? {
            0 => None,
            1 => Some((cur.bytes()?, cur.usizes()?)),
            tag => return Err(format!("state snapshot device tag {tag}")),
        };
        let qwen4 = match cur.u8()? {
            0 => None,
            1 => {
                let ple_count = cur.u64()? as usize;
                if ple_count > 4096 {
                    return Err(format!("state snapshot claims {ple_count} n-gram layers"));
                }
                let mut ple = Vec::with_capacity(ple_count);
                for _ in 0..ple_count {
                    ple.push(match cur.u8()? {
                        0 => None,
                        1 => {
                            let len = cur.u64()? as usize;
                            let ids = cur.i64s()?;
                            let hist = cur.f32s()?;
                            Some(qwen4::PleState { len, ids, hist })
                        }
                        tag => return Err(format!("state snapshot n-gram tag {tag}")),
                    });
                }
                let index_count = cur.u64()? as usize;
                if index_count > 4096 {
                    return Err(format!("state snapshot claims {index_count} indexer layers"));
                }
                let mut index = Vec::with_capacity(index_count);
                for _ in 0..index_count {
                    index.push(match cur.u8()? {
                        0 => None,
                        1 => {
                            let len = cur.u64()? as usize;
                            let raw = cur.f32s()?;
                            let blocks = cur.f32s()?;
                            Some(qwen4::IndexState { len, raw, blocks })
                        }
                        tag => return Err(format!("state snapshot indexer tag {tag}")),
                    });
                }
                Some(qwen4::Q4Snapshot { ple, index })
            }
            tag => return Err(format!("state snapshot qwen4 tag {tag}")),
        };
        if !cur.done() {
            return Err("trailing bytes in state snapshot".into());
        }
        Ok(SequenceSnapshot { host, device, qwen4 })
    }

    /// Original uncompressed `f32` byte size of the snapshot.
    pub fn raw_bytes(&self) -> usize {
        match self {
            Self::Exact(s) => s.bytes(),
            Self::Compressed(c) => c.raw_bytes,
        }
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

    #[test]
    fn rounded_checkpoints_are_only_used_when_they_are_asked_for() {
        for off in ["", "0", "off", "no", "false", "typo"] {
            assert!(!state_tier_from(off), "{off:?}");
        }
        for on in ["1", "on", " Yes ", "TRUE"] {
            assert!(state_tier_from(on), "{on:?}");
        }
    }

    #[test]
    fn state_tier_compresses_resting_recurrent_state_nearly_4x_with_bounded_error() {
        let n = 4096usize;
        let rec: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.037).sin()) * if i < 128 { 10.0 } else { 0.25 }).collect();
        let conv = vec![1.25f32, -0.75, 0.5];
        let dev_words: Vec<f32> = (0..512).map(|i| (i as f32 * 0.11).cos() * 2.5).collect();
        let mut dev_bytes = Vec::with_capacity(dev_words.len() * 4);
        for w in &dev_words {
            dev_bytes.extend_from_slice(&w.to_ne_bytes());
        }
        let exact = SequenceSnapshot {
            host: vec![Some(LayerStateSnapshot { tokens: 32, conv: conv.clone(), rec: rec.clone() }), None],
            device: Some((dev_bytes.clone(), vec![32])),
            qwen4: None,
        };
        let raw_bytes = exact.bytes();
        let cached = CachedSequenceSnapshot::compress_resting(exact.clone(), true);
        let comp_bytes = cached.bytes();
        assert_eq!(cached.raw_bytes(), raw_bytes);
        // 4096+512 floats * 4 = 18432 + 12 = 18444 -> int8 + scales (~4764 bytes), > 3.7x compression
        assert!(raw_bytes as f64 / comp_bytes as f64 > 3.7, "raw={raw_bytes} comp={comp_bytes}");

        let restored = cached.restore_exact();
        assert_eq!(restored.tokens(), Some(32));
        let rlayer = restored.host[0].as_ref().unwrap();
        assert_eq!(rlayer.conv, conv);
        for (ch_idx, (orig_ch, rest_ch)) in rec.chunks(STATE_TIER_CHANNEL).zip(rlayer.rec.chunks(STATE_TIER_CHANNEL)).enumerate() {
            let max_abs = orig_ch.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            let tol = max_abs / 254.0 + 1e-5;
            for (&o, &r) in orig_ch.iter().zip(rest_ch) {
                assert!((o - r).abs() <= tol, "ch {ch_idx}: orig={o} rest={r} tol={tol}");
            }
        }
        let (rdev_bytes, rdev_lens) = restored.device.as_ref().unwrap();
        assert_eq!(rdev_lens, &vec![32]);
        assert_eq!(rdev_bytes.len(), dev_bytes.len());

        let exact_opt_out = CachedSequenceSnapshot::compress_resting(exact, false);
        assert_eq!(exact_opt_out.bytes(), raw_bytes);
    }

    #[test]
    fn the_exact_snapshot_bytes_round_trip_and_a_damaged_one_is_refused() {
        let layer = |tokens| Some(LayerStateSnapshot { tokens, conv: vec![0.25, -1.5], rec: vec![3.0; 7] });
        let snap = SequenceSnapshot { host: vec![layer(9), None], device: Some((vec![1, 2, 3, 4], vec![9, 9])), qwen4: None };
        let bytes = CachedSequenceSnapshot::encode_exact(&snap);
        assert_eq!(CachedSequenceSnapshot::decode_exact(&bytes).unwrap(), snap);
        assert!(CachedSequenceSnapshot::decode_exact(&bytes[..bytes.len() - 2]).is_err(), "a truncated snapshot");
        let mut torn = bytes.clone();
        torn.push(0);
        assert!(CachedSequenceSnapshot::decode_exact(&torn).is_err(), "trailing bytes");
        assert!(CachedSequenceSnapshot::decode_exact(&[]).is_err());
    }
}
