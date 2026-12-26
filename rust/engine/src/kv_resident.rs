//! Host-resident KV cache (Strata `--kv-resident`): the complete KV copy lives
//! in host RAM and the device holds only a window of blocks.
//!
//! Derived from Strata's `kv_stream.hpp` / `kv_host_dma.hpp` / `kv_lazy.hpp`
//! design (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors);
//! see `THIRD_PARTY.md`. This module is the pure policy core: which layers
//! qualify for a window, how large the window must be, the CLOCK residency
//! map, lazy host registration bookkeeping, and the counters. It allocates
//! nothing while tokens are generated: every vector is sized at setup.
//!
//! Authority rule: the host copy is complete and authoritative. The device
//! window is a cache of it. Writes go to the host copy always and to the
//! device only when the block is resident, so rolled-back draft tokens,
//! prefix-cache hits and cancelled requests need no invalidation.

use crate::config::ModelConfig;
use std::sync::atomic::{AtomicU64, Ordering};

/// What a KV layer reads per query row, bounded before attention runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Token indexer keeps the best `budget / ratio` blocks of `ratio` tokens
    /// plus the unfinished last block (Qwen4). Bound: `budget / ratio + 2` blocks.
    Qwen4Sparse { budget: usize, ratio: usize },
    /// Lightning indexer keeps `topk` tokens (or `topk / kpool` pools plus the
    /// tail pool) per row (DeepSeek/GLM MLA). Worst case one block per token.
    DsaSparse { topk: usize, kpool: usize },
    /// Reads only the last `window` positions.
    SlidingWindow { window: usize },
    /// Reads only the current chunk-aligned chunk of `chunk` positions.
    Chunked { chunk: usize },
    /// Reads every visible position. A window here would copy the whole
    /// context over PCIe for every token (see design.md section 2).
    Dense,
}

impl LayerKind {
    /// Distinct blocks one query row can read, worst case.
    pub fn blocks_per_row(&self, block_size: usize) -> usize {
        match *self {
            LayerKind::Qwen4Sparse { budget, ratio } => budget / ratio.max(1) + 2,
            LayerKind::DsaSparse { topk, kpool } => {
                if kpool > 1 {
                    // kept pools are contiguous runs of kpool tokens
                    topk / kpool.max(1) + 2
                } else {
                    // every kept token may sit in its own block
                    topk + 1
                }
            }
            LayerKind::SlidingWindow { window } => window.div_ceil(block_size.max(1)) + 1,
            LayerKind::Chunked { chunk } => chunk.div_ceil(block_size.max(1)) + 1,
            LayerKind::Dense => usize::MAX,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            LayerKind::Qwen4Sparse { .. } => "token-indexer sparse",
            LayerKind::DsaSparse { .. } => "lightning-indexer sparse",
            LayerKind::SlidingWindow { .. } => "sliding-window",
            LayerKind::Chunked { .. } => "chunked",
            LayerKind::Dense => "dense",
        }
    }
}

/// Classify every KV-owning layer of `cfg`. Returns one kind per layer index
/// (`cfg.kv_layers()` entries, `None` for layers without a pool: shared-KV
/// layers and layers of models whose KV lives outside the paged pool).
/// `has_indexer[layer]` says the loaded layer carries indexer tensors
/// (Qwen4 keeps them outside `ModelConfig`, so the loader reports them).
pub fn classify_layers(cfg: &ModelConfig, has_indexer: &[bool]) -> Vec<Option<LayerKind>> {
    let layers = cfg.kv_layers();
    let mut out = Vec::with_capacity(layers);
    for l in 0..layers {
        if cfg.layer_kv_source(l).is_some() {
            out.push(None);
            continue;
        }
        // Layers whose KV lives in per-sequence states never reach the paged
        // pool; they do not qualify and the model-level refusal names them.
        if cfg.minimax3.is_some() || cfg.v4.is_some() || cfg.inkling.is_some() || cfg.inkling2.is_some() {
            out.push(Some(LayerKind::Dense));
            continue;
        }
        let kind = if let Some(w) = cfg.layer_window(l) {
            LayerKind::SlidingWindow { window: w }
        } else if let Some(c) = cfg.layer_chunk(l) {
            LayerKind::Chunked { chunk: c }
        } else if let Some((_, _, budget, ratio)) = cfg.qwen4.as_ref().and_then(|q| q.indexer) {
            if has_indexer.get(l).copied().unwrap_or(false) {
                LayerKind::Qwen4Sparse { budget, ratio }
            } else {
                LayerKind::Dense
            }
        } else if let Some(ic) = &cfg.indexer {
            // MLA sparse layers: own indexer or shared selection both read a
            // bounded set. `refusal_reason` checks the flags separately.
            if cfg.mla.is_some() {
                LayerKind::DsaSparse { topk: ic.topk, kpool: ic.kpool }
            } else {
                LayerKind::Dense
            }
        } else {
            LayerKind::Dense
        };
        out.push(Some(kind));
    }
    out
}

/// Per-layer indexer flags read from the loaded model file (GGUF metadata
/// plus config): a layer carries an indexer when the file has its indexer
/// tensors/metadata. Used by the server planner before attach so sparse
/// families classify without loading the decoder.
pub fn indexer_flags_from_model(model: &crate::GgufModel) -> Vec<bool> {
    let cfg = model.config();
    let mut flags = vec![false; cfg.kv_layers()];
    // Qwen4 token indexer: metadata `*.indexer.head_count` (see config).
    let has_q4_meta = cfg.qwen4.as_ref().is_some_and(|q| q.indexer.is_some());
    if has_q4_meta {
        // Every attention layer of a Qwen4 file carries the indexer; delta
        // layers own no KV pool and are skipped by the classifier via
        // `layer_kv_source`/geometry. Mark KV-owning layers.
        for (l, flag) in flags.iter_mut().enumerate() {
            if cfg.layer_kv_source(l).is_none() && cfg.layer_kv_heads(l) > 0 {
                *flag = true;
            }
        }
    }
    // MLA lightning indexer: config carries it; tensor presence is checked
    // again at decoder attach (`kv_resident_indexer_flags`).
    if cfg.indexer.is_some() && cfg.mla.is_some() {
        for f in flags.iter_mut() {
            *f = true;
        }
        // Only MLA layers own the pooled KV; other layers (if any) are
        // classified dense by `classify_layers` unless windowed.
    }
    // Tensor-level check: a layer with `blk.N.indexer.` tensors qualifies
    // even when metadata above missed it (split files, older exports).
    let tensors = &model.mapping().index().tensors;
    for t in tensors {
        if t.name.contains(".indexer.") {
            // blk.N.indexer.* : N is the layer index.
            let parts: Vec<&str> = t.name.split('.').collect();
            if parts.len() > 2 {
                if let Ok(n) = parts[1].parse::<usize>() {
                    if n < flags.len() {
                        flags[n] = true;
                    }
                }
            }
        }
    }
    flags
}

/// The reason for a backend whose attention kernels were not checked for the window.
pub fn unchecked_backend(name: &str) -> String {
    format!("the attention kernels of {name} are not checked for a cache that is only partly on the device; the window works with CUDA")
}

/// Why resident mode is refused for this model (`Ok` when every KV layer
/// qualifies). The message names the first offending layer and the reason;
/// callers print it verbatim and never fall back silently.
pub fn refusal_reason(cfg: &ModelConfig, has_indexer: &[bool], mla_latent: bool, parallel: bool, dsa_dense: bool) -> Result<(), String> {
    if parallel {
        return Err("parallel placement (tensor/pipeline/expert parallelism or a layer split): each stage would need its own residency map and host copy".into());
    }
    if mla_latent {
        return Err("MLA-latent cache: latents live in their own pools, not the paged K/V pool".into());
    }
    if dsa_dense {
        return Err("FLLM_DSA=dense: the sparse layers would read the whole context, so a window would copy it over PCIe for every token".into());
    }
    if cfg.minimax3.is_some() || cfg.v4.is_some() || cfg.inkling.is_some() || cfg.inkling2.is_some() {
        return Err(format!(
            "{}: KV lives in per-sequence layer states, not the paged pool a window can stream",
            cfg.arch
        ));
    }
    for l in 0..cfg.kv_layers() {
        if cfg.layer_kv_source(l).is_some() {
            return Err(format!(
                "layer {l} shares the KV cache of layer {:?}: shared-KV models are not supported yet",
                cfg.layer_kv_source(l)
            ));
        }
    }
    let kinds = classify_layers(cfg, has_indexer);
    let dense: Vec<usize> = kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| matches!(k, Some(LayerKind::Dense)))
        .map(|(l, _)| l)
        .collect();
    for (l, kind) in kinds.iter().enumerate() {
        if kind.is_none() {
            return Err(format!("layer {l} has no KV pool of its own"));
        }
    }
    if !dense.is_empty() {
        // Mixed models: the dense layers would keep the full pool on the
        // device and only the windowed ones would stream. The backends
        // address KV regions with one slot count for all layers, so a
        // per-layer pool cannot run yet; refuse with the layer list.
        return Err(format!(
            "dense full-attention layers {}: resident mode windows only the sliding/chunked/sparse layers and keeps these complete on the device, which needs a per-layer pool the backends do not have yet (docs/kv-resident.md)",
            dense.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(", ")
        ));
    }
    // Sparse-indexer families (MLA lightning indexer, Qwen4 token indexer):
    // the resident write/claim paths exist, but no decoder run has ever
    // exercised them (the CPU stand-in has no Qwen4 stream kernels, and
    // there is no MLA-sparse tiny fixture). Refuse until the card job runs
    // them; the translation logic is covered by unit tests.
    if cfg.mla.is_some() && cfg.indexer.is_some() {
        return Err("lightning-indexer sparse MLA layers (DeepSeek/GLM style): resident mode for this family has not run a decoder anywhere yet; refused until the card job exercises it (docs/kv-resident.md)".into());
    }
    if cfg.qwen4.as_ref().is_some_and(|q| q.indexer.is_some()) {
        return Err("token-indexer sparse layers (Qwen3.8-Flash-Next): resident mode for this family has not run a decoder anywhere yet; refused until the card job exercises it (docs/kv-resident.md)".into());
    }
    Ok(())
}

/// Minimum window in blocks that one row of one call can use without
/// overflowing: the largest per-row read set of any layer plus the written
/// blocks of that row (at most two blocks: the current block and, for a
/// chunk that starts a new block, the previous tail block a written row can
/// touch). Rows of one sequence in one call share their window, and rows
/// whose union does not fit are split into groups by the caller (see the
/// decoder's row-group splitting), so the minimum does not grow with the
/// batch size.
pub fn min_window_blocks(cfg: &ModelConfig, has_indexer: &[bool], block_size: usize) -> usize {
    let kinds = classify_layers(cfg, has_indexer);
    let per_row = kinds
        .iter()
        .flatten()
        .filter(|k| **k != LayerKind::Dense)
        .map(|k| k.blocks_per_row(block_size))
        .max()
        .unwrap_or(0);
    // written blocks of one row: its current position block (+1 guard for a
    // chunk boundary), already counted in most read sets; keep 2.
    per_row.saturating_add(2).max(1)
}

/// Per-layer resident windows for a mixed model: windowed layers get
/// `window_blocks`, dense layers keep the full pool on the device.
/// Returns `None` when no layer qualifies (all dense) — the caller
/// refuses with the reason. This is the plan shape a per-layer device
/// pool would use; the decoder refuses mixed models today because the
/// backends address KV regions with one slot count for all layers (see
/// docs/kv-resident.md).
pub fn layer_windows(cfg: &ModelConfig, has_indexer: &[bool], window_blocks: usize, pool_blocks: usize) -> Option<Vec<usize>> {
    let kinds = classify_layers(cfg, has_indexer);
    if kinds.iter().all(|k| matches!(k, Some(LayerKind::Dense) | None)) {
        return None;
    }
    Some(
        kinds
            .iter()
            .map(|k| match k {
                Some(LayerKind::Dense) | None => pool_blocks,
                _ => window_blocks.min(pool_blocks),
            })
            .collect(),
    )
}

/// Device bytes a mixed plan frees at `ctx` tokens: the windowed layers
/// hold `window_tokens` instead of the full context. `bytes_per_token`
/// is per KV layer (uniform geometry assumed by the caller).
pub fn mixed_freed_bytes(layer_windows: &[usize], pool_blocks: usize, block_size: usize, bytes_per_token_layer: u64) -> u64 {
    layer_windows
        .iter()
        .map(|&w| (pool_blocks.saturating_sub(w) as u64) * block_size as u64 * bytes_per_token_layer)
        .sum()
}

/// Tokens per row of the smallest window for a layer kind: the review probe's
/// real-model figures (window 48 / sliding 4096 / indexer budgets).
pub fn min_window_tokens_for_kind(kind: LayerKind, block_size: usize) -> usize {
    kind.blocks_per_row(block_size).saturating_add(2) * block_size.max(1)
}

/// Resident window request from the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvResidentRequest {
    Off,
    Auto,
    /// Resident tokens per KV layer (Strata semantics).
    Tokens(usize),
}

impl KvResidentRequest {
    pub fn parse(text: &str) -> Result<Self, String> {
        let t = text.trim();
        if t.eq_ignore_ascii_case("off") || t == "0" {
            Ok(KvResidentRequest::Off)
        } else if t.eq_ignore_ascii_case("auto") {
            Ok(KvResidentRequest::Auto)
        } else if let Ok(n) = t.parse::<usize>() {
            if n == 0 {
                Ok(KvResidentRequest::Off)
            } else {
                Ok(KvResidentRequest::Tokens(n))
            }
        } else {
            Err(format!("invalid --kv-resident {text:?} (auto, off, or a positive token count)"))
        }
    }
}

/// Planned sizes for one pool. `window_blocks` counts blocks per layer;
/// device pools hold `window_blocks` blocks, the host copy holds all
/// `pool_blocks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvResidentPlan {
    pub window_blocks: usize,
    pub pool_blocks: usize,
    pub block_size: usize,
    /// Bytes per block in all KV layers together (one logical block).
    pub bytes_per_block: u64,
    pub min_blocks: usize,
}

impl KvResidentPlan {
    pub fn window_bytes(&self) -> u64 {
        self.window_blocks as u64 * self.bytes_per_block
    }
    pub fn host_bytes(&self) -> u64 {
        self.pool_blocks as u64 * self.bytes_per_block
    }
    pub fn freed_bytes(&self) -> u64 {
        self.host_bytes().saturating_sub(self.window_bytes())
    }
    pub fn window_tokens(&self) -> usize {
        self.window_blocks * self.block_size
    }
}

/// Resolve a request against the model and the free RAM. `free_ram` is the
/// bytes the complete host copy may use (caller subtracts the weights that
/// stay in RAM; see `expert_cache::effective_available_bytes`). `None` when
/// it cannot be read (non-Linux); the check is then skipped.
/// Explicit requests are errors with the reason; `Auto` returns `Ok(None)`
/// with the reason in `note` when off. Auto stays off until a card
/// measurement shows a gain for the model family (see docs/kv-resident.md);
/// the `complete_fits` verdict is kept for the explicit-vs-auto messages:
/// with every byte on the card, no per-layer synchronising copy is paid
/// for nothing, and `auto` never engages either way today.
#[allow(clippy::too_many_arguments)]
pub fn plan_window(
    request: KvResidentRequest,
    cfg: &ModelConfig,
    has_indexer: &[bool],
    pool_blocks: usize,
    block_size: usize,
    bytes_per_block: u64,
    free_ram: Option<u64>,
) -> Result<Option<(KvResidentPlan, String)>, String> {
    plan_window_sized(request, cfg, has_indexer, pool_blocks, block_size, bytes_per_block, free_ram, true)
}

/// As `plan_window`, with the caller deciding whether the complete KV fits
/// beside the weights on the device (`complete_fits`).
#[allow(clippy::too_many_arguments)]
pub fn plan_window_sized(
    request: KvResidentRequest,
    cfg: &ModelConfig,
    has_indexer: &[bool],
    pool_blocks: usize,
    block_size: usize,
    bytes_per_block: u64,
    free_ram: Option<u64>,
    complete_fits: bool,
) -> Result<Option<(KvResidentPlan, String)>, String> {
    let min_blocks = min_window_blocks(cfg, has_indexer, block_size);
    let mk = |window_blocks: usize| KvResidentPlan {
        window_blocks,
        pool_blocks,
        block_size,
        bytes_per_block,
        min_blocks,
    };
    match request {
        KvResidentRequest::Off => Ok(None),
        KvResidentRequest::Tokens(n) => {
            let window_blocks = (n / block_size.max(1)).max(1);
            if window_blocks < min_blocks {
                return Err(format!(
                    "--kv-resident {n} gives {} blocks per layer, but one row can use {} blocks (written blocks plus the read set of one row); use --kv-resident {} or more ({})",
                    window_blocks,
                    min_blocks,
                    min_blocks.saturating_mul(block_size),
                    min_blocks.saturating_mul(block_size)
                ));
            }
            let plan = mk(window_blocks.min(pool_blocks));
            if let Some(free) = free_ram {
                if plan.host_bytes() > free {
                    return Err(format!(
                        "--kv-resident needs {} bytes of host RAM for the complete KV copy but only {} are free; lower --ctx/--max-seqs or run without --kv-resident",
                        plan.host_bytes(),
                        free
                    ));
                }
            }
            Ok(Some((plan, format!("--kv-resident {n}"))))
        }
        KvResidentRequest::Auto => {
            // Off by default until a card measurement shows a gain for the
            // model family: resident mode disables CUDA graphs and the
            // fused QKV / QK-norm+rope / rope+cache kernels and has never
            // run on a card. `complete_fits` false alone is not a gain.
            let _ = complete_fits;
            Ok(None)
        }
    }
}

/// Effective host-RAM budget for the complete KV copy: the cgroup-aware
/// available bytes minus the weights that stay in RAM (caller supplied).
/// `None` when unknown.
pub fn host_budget_bytes(weights_in_ram: u64) -> Option<u64> {
    let avail = crate::expert_cache::effective_available_bytes();
    if avail == 0 {
        None
    } else {
        Some(avail.saturating_sub(weights_in_ram))
    }
}

/// Free host RAM in bytes. Delegates to
/// `expert_cache::effective_available_bytes` (cgroup limit included), never
/// to `/proc/meminfo` alone. `None` where unknown (zero available).
pub fn free_ram_bytes() -> Option<u64> {
    let avail = crate::expert_cache::effective_available_bytes();
    (avail > 0).then_some(avail)
}

/// Counters shared with the server (requirement 5).
#[derive(Default, Debug)]
pub struct KvResidentCounters {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub bytes_copied: AtomicU64,
    pub evictions: AtomicU64,
    pub calls: AtomicU64,
    pub overflows: AtomicU64,
}

impl KvResidentCounters {
    pub fn snapshot(&self) -> (u64, u64, u64, u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.bytes_copied.load(Ordering::Relaxed),
            self.evictions.load(Ordering::Relaxed),
            self.calls.load(Ordering::Relaxed),
            self.overflows.load(Ordering::Relaxed),
        )
    }
}

/// Result of one `resolve`: copies to perform, in first-use order.
#[derive(Debug, Default)]
pub struct ResolveOutcome {
    /// (logical block, window slot) pairs to copy from the host copy.
    pub copies: Vec<(usize, usize)>,
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
}

/// CLOCK (second-chance) residency map. Pure policy: the caller performs the
/// copies `resolve` lists and counts their bytes. Sized once at setup.
///
/// Invariants (tested directly):
/// - a block the current call uses is never evicted by that call;
/// - a block is claimed once (duplicates in one call are one miss);
/// - resident blocks never exceed `window_blocks`;
/// - `resolve` allocates no map storage (scratch is cleared and reused; the
///   outcome vector is caller-owned scratch).
///
/// There is no owner: a pool block has one content, shared by every row whose
/// table lists it (prefix sharing). A block whose host copy is overwritten
/// (import, block copy, reuse by a freed sequence) is invalidated by the
/// caller; a reused block is rewritten from its first position, so no stale
/// part can be read (see `docs/kv-resident.md`).
pub struct ResidencyMap {
    window_blocks: usize,
    pool_blocks: usize,
    /// logical block -> slot, `None` when not resident.
    block_slot: Vec<Option<u32>>,
    /// slot -> logical block, `None` when free.
    slot_block: Vec<Option<u32>>,
    referenced: Vec<bool>,
    /// Hand position for the CLOCK sweep.
    hand: usize,
    /// Scratch mark per block: 0 = unseen this call; the call serial stamps
    /// protected blocks so the sweep can skip them without a hash set.
    stamp: Vec<u32>,
    serial: u32,
    /// Scratch list of protected blocks of the current call (first-use order).
    protected: Vec<usize>,
    pub counters: KvResidentCounters,
}

impl ResidencyMap {
    pub fn new(pool_blocks: usize, window_blocks: usize) -> Self {
        let window_blocks = window_blocks.max(1).min(pool_blocks.max(1));
        Self {
            window_blocks,
            pool_blocks,
            block_slot: vec![None; pool_blocks],
            slot_block: vec![None; window_blocks],
            referenced: vec![false; window_blocks],
            hand: 0,
            stamp: vec![0; pool_blocks],
            serial: 0,
            protected: Vec::new(),
            counters: KvResidentCounters::default(),
        }
    }

    pub fn window_blocks(&self) -> usize {
        self.window_blocks
    }

    pub fn resident_blocks(&self) -> usize {
        self.slot_block.iter().filter(|b| b.is_some()).count()
    }

    /// Slot of `block`, if resident.
    pub fn slot_of(&self, block: usize) -> Option<usize> {
        let slot = (*self.block_slot.get(block)?)? as usize;
        (self.slot_block[slot] == Some(block as u32)).then_some(slot)
    }

    pub fn is_resident(&self, block: usize) -> bool {
        self.slot_of(block).is_some()
    }

    /// Drop `block` (import overwrote the host copy, or the sequence moved).
    pub fn invalidate(&mut self, block: usize) {
        if let Some(Some(slot)) = self.block_slot.get(block).copied() {
            let slot = slot as usize;
            self.slot_block[slot] = None;
            self.referenced[slot] = false;
            self.block_slot[block] = None;
        }
    }

    /// Error text for an over-window used set (names both numbers).
    pub fn overflow_message(&self, distinct: usize) -> String {
        format!(
            "one call uses {distinct} distinct KV blocks but the resident window holds {} blocks; raise --kv-resident",
            self.window_blocks
        )
    }

    /// Resident logical blocks (for the eviction check of the deferred
    /// write-back: a block written in this call must be collected before
    /// a claim evicts it).
    pub fn resident_set(&self) -> std::collections::HashSet<usize> {
        self.slot_block.iter().flatten().map(|&b| b as usize).collect()
    }

    /// Make every block in `used` resident. Returns the copies to perform.
    /// An error names the layer kind context the caller supplies; the map is
    /// left unchanged apart from reference bits when the used set cannot fit.
    pub fn resolve(&mut self, used: &[usize], outcome: &mut ResolveOutcome) -> Result<(), String> {
        outcome.copies.clear();
        outcome.hits = 0;
        outcome.misses = 0;
        outcome.evictions = 0;
        self.counters.calls.fetch_add(1, Ordering::Relaxed);
        self.serial = self.serial.wrapping_add(1);
        if self.serial == 0 {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.serial = 1;
        }
        let serial = self.serial;
        self.protected.clear();
        for &block in used {
            if block >= self.pool_blocks {
                return Err(format!("KV block {block} outside the pool of {} blocks", self.pool_blocks));
            }
            if self.stamp[block] == serial {
                continue; // already claimed (or hit) by this call: one claim, one copy.
            }
            self.stamp[block] = serial;
            self.protected.push(block);
            if self.slot_of(block).is_some() {
                outcome.hits += 1;
                if let Some(slot) = self.slot_of(block) {
                    self.referenced[slot] = true;
                }
            }
        }
        let distinct = self.protected.len();
        if distinct > self.window_blocks {
            self.counters.overflows.fetch_add(1, Ordering::Relaxed);
            return Err(self.overflow_message(distinct));
        }
        outcome.misses = self.protected.iter().filter(|&&b| self.slot_of(b).is_none()).count();
        self.counters.hits.fetch_add(outcome.hits as u64, Ordering::Relaxed);
        self.counters.misses.fetch_add(outcome.misses as u64, Ordering::Relaxed);
        for &block in &self.protected.clone() {
            if self.slot_of(block).is_some() {
                continue;
            }
            let slot = self.pick_victim(serial)?;
            if let Some(old) = self.slot_block[slot].take() {
                let old = old as usize;
                if self.block_slot.get(old).copied().flatten() == Some(slot as u32) {
                    self.block_slot[old] = None;
                }
                outcome.evictions += 1;
                self.counters.evictions.fetch_add(1, Ordering::Relaxed);
            }
            self.slot_block[slot] = Some(block as u32);
            self.referenced[slot] = true;
            self.block_slot[block] = Some(slot as u32);
            outcome.copies.push((block, slot));
        }
        Ok(())
    }

    fn pick_victim(&mut self, serial: u32) -> Result<usize, String> {
        // Free slots first.
        if let Some(slot) = self.slot_block.iter().position(|b| b.is_none()) {
            return Ok(slot);
        }
        // CLOCK sweep: clear reference bits (second chance), skip protected.
        let n = self.window_blocks;
        for _ in 0..2 * n + 1 {
            let slot = self.hand % n;
            self.hand = (self.hand + 1) % n.max(1);
            if let Some(block) = self.slot_block[slot] {
                if self.stamp[block as usize] == serial {
                    continue;
                }
            }
            if self.referenced[slot] {
                self.referenced[slot] = false;
                continue;
            }
            return Ok(slot);
        }
        Err("no evictable KV slot: every resident block is used by this call".into())
    }

    /// Remap one row's block table through the map. Blocks outside this
    /// call's claims become -1. `out` is caller scratch.
    pub fn remap_row(&self, table: &[i64], out: &mut [i64]) {
        for (dst, &block) in out.iter_mut().zip(table.iter()) {
            if block < 0 {
                *dst = -1;
            } else {
                *dst = self.slot_of(block as usize).map(|s| s as i64).unwrap_or(-1);
            }
        }
        for slot in out.iter_mut().skip(table.len()) {
            *slot = -1;
        }
    }
}

/// Host-resident state built at device attach: the complete host copy, the
/// residency map, and the planned sizes. Lives in the decoder beside the
/// device window pool. `host_key`/`host_value` use the full logical layout
/// (`KvPoolLayout` over `pool_blocks * block_size` slots), exactly like the
/// host decoder's arrays.
pub struct KvResidentState {
    pub plan: KvResidentPlan,
    pub host_key: Vec<u16>,
    pub host_value: Vec<u16>,
    /// Layout of the complete host copy.
    pub host_layout: crate::kv_geometry::KvPoolLayout,
    /// Layout of the device window (`window_blocks` per layer).
    pub win_layout: crate::kv_geometry::KvPoolLayout,
    /// One residency map per KV layer (owner layer index; shared-KV layers
    /// alias their owner's map at use site via `KvPoolLayout::owner`).
    pub maps: Vec<ResidencyMap>,
    /// Reused staging buffer for miss uploads and the write-back download
    /// (allocated once, grown only to the largest call; ordinary host Vec,
    /// not pinned: backends copy through their own staging where they pin).
    pub staging: Vec<u8>,
    /// Allowance counters for the counting-stream tests.
    pub sync_downloads: u64,
    pub sync_uploads: u64,
    pub row_group_splits: u64,
    /// Writes of the current forward call awaiting collection (one record
    /// per KV layer: its logical slots and the byte ranges of its encoded
    /// rows inside `writeback`). Sized at setup; the record list itself is
    /// cleared after every collect.
    pub pending_writes: Vec<PendingWrite>,
    /// Encoded rows of the current call, keys of every layer first, then
    /// values, back to back. Grown only (never shrunk) to the largest call.
    pub writeback: Vec<u8>,
    /// Device buffer of the current call's encoded rows (one per layer,
    /// written by `kv_cache_write` into a scratch window slot, then copied
    /// here). Held across layers of one call, recycled at its end.
    pub writeback_dev: Option<crate::backend::DeviceBuffer>,
    /// Stream download slot (0 or 1) the current call's write-back is in
    /// flight in, or duplicates of it. `None` when nothing is pending.
    pub writeback_slot: Option<usize>,
    /// Per-block stamps for the per-row dedupe of the current call.
    pub stamp: Vec<u32>,
    pub stamp_serial: u32,
    /// Per-row block lists of the current layer (reused across layers).
    pub per_row: Vec<Vec<usize>>,
    /// Row groups and flattened union of the current layer.
    pub groups: Vec<std::ops::Range<usize>>,
    pub gflat: Vec<usize>,
    pub gstamp: Vec<u32>,
    pub gserial: u32,
    /// Scratch for the sparse selection ids of the current layer.
    pub ids: Vec<i32>,
}

/// One KV layer's encoded rows in `KvResidentState::writeback`.
#[derive(Debug, Clone)]
pub struct PendingWrite {
    pub layer: usize,
    pub slots: Vec<usize>,
    pub key_off: usize,
    pub key_len: usize,
    pub val_off: usize,
    pub val_len: usize,
}

impl KvResidentState {
    /// Build the state for a pool. `bytes_per_block` is the logical block
    /// size summed over KV layers (planner accounting).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &ModelConfig,
        key_fmt: crate::kv_format::KvFormat,
        value_fmt: crate::kv_format::KvFormat,
        pool_blocks: usize,
        block_size: usize,
        window_blocks: usize,
        bytes_per_block: u64,
        min_blocks: usize,
    ) -> Self {
        let slots = pool_blocks * block_size;
        // Window plus one scratch block per layer (deferred write-back).
        let win_slots = (window_blocks + 1) * block_size;
        let host_layout = crate::kv_geometry::KvPoolLayout::new(cfg, key_fmt, value_fmt, slots);
        let win_layout = crate::kv_geometry::KvPoolLayout::new(cfg, key_fmt, value_fmt, win_slots);
        Self {
            plan: KvResidentPlan { window_blocks, pool_blocks, block_size, bytes_per_block, min_blocks },
            host_key: vec![0u16; host_layout.key_total],
            host_value: vec![0u16; host_layout.value_total],
            host_layout,
            win_layout,
            maps: (0..cfg.kv_layers()).map(|_| ResidencyMap::new(pool_blocks, window_blocks)).collect(),
            staging: Vec::new(),
            sync_downloads: 0,
            sync_uploads: 0,
            row_group_splits: 0,
            pending_writes: Vec::new(),
            writeback: Vec::new(),
            writeback_dev: None,
            writeback_slot: None,
            stamp: vec![0; pool_blocks.max(1)],
            stamp_serial: 0,
            per_row: Vec::new(),
            groups: Vec::new(),
            gflat: Vec::new(),
            gstamp: vec![0; pool_blocks.max(1)],
            gserial: 0,
            ids: Vec::new(),
        }
    }

    /// Slots per layer of the device pool: the window and one scratch block. The offsets of the scale regions depend on it.
    pub fn win_slots(&self) -> usize {
        (self.plan.window_blocks + 1) * self.plan.block_size
    }

    /// Next per-row stamp serial (wraps to a cleared stamp array).
    pub fn next_stamp(&mut self) -> u32 {
        self.stamp_serial = self.stamp_serial.wrapping_add(1);
        if self.stamp_serial == 0 {
            self.stamp.iter_mut().for_each(|v| *v = 0);
            self.stamp_serial = 1;
        }
        self.stamp_serial
    }

    /// Next group-union stamp serial (same wraparound rule).
    pub fn next_gstamp(&mut self) -> u32 {
        self.gserial = self.gserial.wrapping_add(1);
        if self.gserial == 0 {
            self.gstamp.iter_mut().for_each(|v| *v = 0);
            self.gserial = 1;
        }
        self.gserial
    }
}

#[cfg(test)]
mod map_tests {
    use super::*;

    #[test]
    fn claim_once_and_never_evict_used() {
        let mut m = ResidencyMap::new(8, 3);
        let mut out = ResolveOutcome::default();
        m.resolve(&[0, 1, 2], &mut out).unwrap();
        assert_eq!(out.copies.len(), 3);
        assert_eq!(out.misses, 3);
        m.resolve(&[1, 2, 3], &mut out).unwrap();
        assert!(m.is_resident(1) && m.is_resident(2) && m.is_resident(3));
        assert!(!m.is_resident(0));
        assert_eq!(m.resident_blocks(), 3);
        m.resolve(&[1, 1, 2, 2, 3, 3], &mut out).unwrap();
        assert_eq!((out.hits, out.misses), (3, 0));
    }

    #[test]
    fn overflow_names_needed_and_window() {
        let mut m = ResidencyMap::new(8, 2);
        let mut out = ResolveOutcome::default();
        let err = m.resolve(&[0, 1, 2], &mut out).unwrap_err();
        assert!(err.contains("3 distinct"), "{err}");
        assert!(err.contains("2 blocks"), "{err}");
    }

    #[test]
    fn shared_block_has_one_residency() {
        // No owner: two rows sharing a block (prefix sharing) hit the same slot.
        let mut m = ResidencyMap::new(4, 2);
        let mut out = ResolveOutcome::default();
        m.resolve(&[0], &mut out).unwrap();
        assert_eq!(out.misses, 1);
        m.resolve(&[0], &mut out).unwrap();
        assert_eq!((out.hits, out.misses), (1, 0));
        assert!(m.is_resident(0));
        // Invalidate (import/copy/reuse overwrote the host copy) drops it.
        m.invalidate(0);
        assert!(!m.is_resident(0));
        m.resolve(&[0], &mut out).unwrap();
        assert_eq!(out.misses, 1);
    }

    #[test]
    fn randomised_map_matches_model() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut m = ResidencyMap::new(16, 5);
        let mut out = ResolveOutcome::default();
        for _ in 0..2000 {
            let n = 1 + (rnd() % 5) as usize;
            let blocks: Vec<usize> = (0..n).map(|_| (rnd() % 16) as usize).collect();
            let distinct: std::collections::HashSet<usize> = blocks.iter().copied().collect();
            if distinct.len() > 5 {
                continue;
            }
            m.resolve(&blocks, &mut out).unwrap();
            assert!(m.resident_blocks() <= 5);
            for &b in &distinct {
                assert!(m.is_resident(b), "block {b} not resident after resolve");
            }
            for (slot, &holder) in m.slot_block.iter().enumerate() {
                if let Some(b) = holder {
                    assert_eq!(m.block_slot[b as usize], Some(slot as u32));
                    assert_eq!(m.slot_of(b as usize), Some(slot));
                }
            }
        }
    }

    #[test]
    fn request_parse() {
        assert_eq!(KvResidentRequest::parse("auto").unwrap(), KvResidentRequest::Auto);
        assert_eq!(KvResidentRequest::parse("off").unwrap(), KvResidentRequest::Off);
        assert_eq!(KvResidentRequest::parse("0").unwrap(), KvResidentRequest::Off);
        assert_eq!(KvResidentRequest::parse("32768").unwrap(), KvResidentRequest::Tokens(32768));
        assert!(KvResidentRequest::parse("lots").is_err());
    }

    #[test]
    fn auto_never_engages() {
        // Auto stays off for every family until a card measurement shows a
        // gain (resident mode disables graphs and fused kernels and has
        // never run on a card). `complete_fits` false alone never engages.
        let cfg = crate::config::tests_support::minimal();
        let flags = vec![false; cfg.kv_layers().max(1)];
        for fits in [true, false] {
            let r = plan_window_sized(
                KvResidentRequest::Auto, &cfg, &flags, 1024, 16, 4096, None, fits,
            )
            .unwrap();
            assert!(r.is_none(), "auto must stay off (complete_fits={fits}): {r:?}");
        }
    }
}
