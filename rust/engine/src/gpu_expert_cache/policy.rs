//! The policy core: counts, slots, adaptation rounds and the price gate.

/// One routed expert of one layer, the key of every table in this file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert: usize,
}

/// What the cache may spend: the slot count is the binding limit, the byte budget of one adaptation round
/// keeps the uploads of that round inside the step they belong to.
#[derive(Clone, Copy, Debug)]
pub struct PolicyConfig {
    /// Decayed activation count of an expert: `count = count * decay + hits` per routing event that chose it,
    /// with the decay applied once per adaptation round (once per token step).
    pub decay: f32,
    /// A missing expert is promoted only when its count beats the coldest resident count by this factor
    /// (the victim's count times the margin, plus the floor). This is the hysteresis against thrashing:
    /// with equal counts nothing ever moves.
    pub margin: f32,
    /// Added to the victim's count before the comparison, so a never-used resident (count 0) is not
    /// replaced by a barely-used miss multiple times over.
    pub floor: f32,
    /// Most bytes one adaptation round may upload (promotions plus the fills of empty slots).
    pub max_bytes_per_round: u64,
    /// Most promotions in one round, whatever the bytes allow.
    pub max_promotions_per_round: usize,
    /// A resident expert admitted less than this many rounds (tokens) ago is not a victim (it was just
    /// promoted; give it time to prove itself before it can be thrown out again).
    pub min_resident_rounds: u64,
    /// Measured price of one staged promotion in seconds per byte uploaded (read the file bytes,
    /// convert them on the staging thread, copy them to the device). The decoder measures the
    /// staging thread and updates it ([`Policy::note_staged`]); the default is a measured
    /// 12 MiB staging (mean 7.66 ms), so a CPU back end measures its own (usually much smaller) value.
    /// `0` disables the price gate (tests with invented bytes).
    pub promote_cost_per_byte_s: f64,
    /// Measured cost of one missing expert on the host in seconds per byte of that expert: the
    /// host kernel reads the weights and multiplies one row by them, so the saving of a resident
    /// expert is its host time. The decoder measures the missing-expert pass and updates it
    /// ([`Policy::note_miss`]); the default is the OLMoE BF16 floor at the build machine's read
    /// rate (a 12 MiB expert at 8.8 GB/s single-thread read, the FLOOR.md rate for one thread).
    /// `0` disables the price gate.
    pub miss_cost_per_byte_s: f64,
    /// Most of the token time promotions may take, as a share (0 to 1). The budget is kept over a
    /// sliding window of rounds ([`Policy::plan_round`]): a burst (a new topic) may spend it at
    /// once, a steady stream of misses may not. `1` (or more) disables the bound; the default
    /// 0.25 keeps promotions a minority of the token time.
    pub max_promote_share: f64,
    /// Length of the share window in rounds (tokens). The share is the cost of the promotions
    /// named in the last `share_window` rounds over the wall time those rounds took (the decoder
    /// reports the round time with [`Policy::note_round_time`]; without reports the window counts
    /// rounds only and the bound is on the named bytes).
    pub share_window: usize,
    /// The expected saving must beat the price by this factor (the price of being wrong about how
    /// long the expert stays resident, and about the prices themselves).
    pub safety: f64,
    /// Tokens over which the expected saving of a promotion is counted: how long a promoted expert is assumed to stay hot.
    /// 64 is the longest that promotes nothing under uniform routing (80 already follows noise) and is never slower than the fixed
    /// set on a recorded OLMoE routing (docs/moe-streaming.md).
    pub horizon_tokens: f64,
    /// Decay of the slow evidence count the price gate reads (one per round, like `decay`).
    /// The fast count (half-life about 7 rounds) is too noisy to price a promotion on its own:
    /// under uniform routing its maximum over the missing experts is a fluctuation, not a hot
    /// expert. The slow count (half-life about 23 rounds) separates a steady rate from noise;
    /// the shrinkage in `shrunk` discounts what little noise remains.
    pub slow_decay: f32,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            // Half-life of a count: about seven routing events of its layer. Long enough that the
            // counts of one conversation are stable (a hot expert is chosen every few tokens), short
            // enough that the hot experts of a topic that has moved on fade within a dozen tokens and
            // give their slots to the new working set (measured in the trace replay test).
            decay: 0.90,
            margin: 1.2,
            floor: 0.5,
            max_bytes_per_round: 256 << 20,
            max_promotions_per_round: 8,
            min_resident_rounds: 4,
            promote_cost_per_byte_s: 7.66e-3 / (12u64 << 20) as f64,
            miss_cost_per_byte_s: 1.0 / 8.8e9,
            max_promote_share: 0.25,
            share_window: 32,
            safety: 2.0,
            horizon_tokens: 64.0,
            slow_decay: 0.97,
        }
    }
}

/// One promotion the caller has to perform: upload `incoming` into the slot `victim_slot` holds
/// (the victim is the expert that occupied it; for a fill of an empty slot `fill` is set and
/// `victim == incoming` with `victim_bytes == 0`). A planned promotion is staged, not yet applied:
/// the policy still counts the victim as resident and the incoming expert as missing until
/// [`Policy::apply`] moves the tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Promotion {
    pub incoming: ExpertKey,
    pub incoming_bytes: u64,
    pub victim: ExpertKey,
    pub victim_slot: usize,
    pub victim_bytes: u64,
    pub fill: bool,
}

/// The slot of one expert, or the reason it has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotOf {
    Resident(usize),
    Missing,
}

/// Counters for `/metrics` and the Studio status.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub slots_total: usize,
    pub slots_filled: usize,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub fills: u64,
    pub bytes_uploaded: u64,
    pub rounds: u64,
    pub failures: u64,
    /// Promotions emptied by a failed upload after the first bytes had landed (the mixed
    /// expert case): the slot is free, the victim is missing, nothing is resident there.
    pub emptied: u64,
    /// Failures by normalized reason (kind mismatch, oversize, upload error, staging, ...),
    /// sorted by reason. Bounded: reasons are normalized to a short key, so the map stays
    /// tiny however long the run.
    pub failures_by_reason: Vec<(String, u64)>,
    /// Promotions deferred because the price gate or the share bound refused them this round.
    pub deferred: u64,
    /// Measured staging price in seconds per byte (0 until the decoder measured one).
    pub promote_cost_per_byte_s: f64,
    /// Measured host miss price in seconds per byte (0 until the decoder measured one).
    pub miss_cost_per_byte_s: f64,
    /// Share of the token time the promotions named so far took (windowed, 0 without reports).
    pub promote_share: f64,
}

impl Stats {
    /// Share of routed (layer, expert) lookups that were resident.
    pub fn hit_ratio(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Append one routing event to the trace file named by `FLLM_TRACE_ROUTING` (nothing when
/// unset). One JSON object per line: `{"layer":L,"chosen":[..]}` in call order.
pub(crate) fn trace_routing_for_test(layer: usize, chosen: &[usize]) {
    trace_routing(layer, chosen)
}

fn trace_routing(layer: usize, chosen: &[usize]) {
    static TRACE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let path = TRACE.get_or_init(|| std::env::var("FLLM_TRACE_ROUTING").ok().filter(|v| !v.trim().is_empty()));
    let Some(path) = path.as_deref() else { return };
    use std::io::Write;
    let chosen_json = chosen.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
    let line = format!("{{\"layer\":{layer},\"chosen\":[{chosen_json}]}}\n");
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// Insert `(idx, count)` into a hottest-first list (higher count first, ties to the lower flat index),
/// keeping at most `keep` entries.
fn insert_hottest(list: &mut Vec<(usize, f32)>, idx: usize, count: f32, keep: usize) {
    let pos = list.iter().position(|&(i, c)| count > c || (count == c && idx < i)).unwrap_or(list.len());
    if pos < keep {
        list.insert(pos, (idx, count));
        list.truncate(keep);
    }
}

/// Insert `(idx, count)` into a coldest-first list (lower count first, ties to the lower flat index),
/// keeping at most `keep` entries.
fn insert_coldest(list: &mut Vec<(usize, f32)>, idx: usize, count: f32, keep: usize) {
    let pos = list.iter().position(|&(i, c)| count < c || (count == c && idx < i)).unwrap_or(list.len());
    if pos < keep {
        list.insert(pos, (idx, count));
        list.truncate(keep);
    }
}

/// The experts of every routed layer with their device size, the slot assignment and the counts.
///
/// Invariants the caller relies on:
/// * a slot holds at most one expert, an expert at most one slot (`slot_of` agrees with `resident`);
/// * a promotion only ever names a victim that is resident and not in flight; the caller marks experts in
///   flight with [`Policy::set_in_flight`] around the device work that reads them, and drops the marks when
///   the stream is synchronized, so a slot is never replaced under work that still reads it;
/// * adaptation never changes which experts are resident inside a routing event: promotions are computed
///   from the counts (`plan_round`) and applied by the caller after the staged bytes reached the device
///   (`apply`, or `cancel_staged` on failure), so one step always reads one residency table. While a
///   promotion is staged the victim still counts as resident and the incoming one as missing, and neither
///   is named again by the next round.
pub struct Policy {
    cfg: PolicyConfig,
    /// Experts per layer (position in these tables is the policy layer, 0-based over the routed layers).
    layers: Vec<usize>,
    /// Flat index of the first expert of every layer into the flat tables below.
    layer_start: Vec<usize>,
    /// Bytes one expert of each (layer, expert) takes on the device (the three projections together), flat.
    sizes: Vec<u64>,
    /// Device type ids (gate, up, down) of every expert, flat (`0` for a projection the expert
    /// does not have; the caller fills the gate slot with the up kind for plain experts, as the
    /// pool does). A promotion may only evict a victim of the incoming expert's kind profile:
    /// the pool slot keeps its buffers (sized and typed for its class), and a Q4_K_M model mixes
    /// Q4_K and Q6_K downs whose bytes differ but whose kernels must not be crossed. Empty when
    /// the caller passes no profiles (tests): then every victim is eligible, as before.
    kinds: Vec<[u32; 3]>,
    /// Slot of every expert (`None`: not resident), flat.
    slots: Vec<Option<usize>>,
    /// Expert in every slot (`None`: empty), as a flat expert index.
    resident: Vec<Option<usize>>,
    /// Round in which the expert entered its slot (victim protection), flat.
    admitted_round: Vec<u64>,
    /// Decayed activation counts, flat. Decayed once per round by [`Policy::plan_round`].
    counts: Vec<f32>,
    /// Slow evidence counts for the price gate (decay `cfg.slow_decay`), flat. Same picks,
    /// longer memory; only the price gate reads them.
    slow_counts: Vec<f32>,
    /// Experts the caller is still reading on the device (never victims), flat.
    in_flight: Vec<bool>,
    /// Flat indices of the experts named by staged (planned, not yet applied) promotions.
    staged_incoming: Vec<bool>,
    staged_victim: Vec<bool>,
    /// Empty slots a staged fill is on its way to: they are not offered a second time.
    staged_fill: Vec<bool>,
    /// Bytes of the occupants, for the metrics and the plan log.
    occupied_bytes: u64,
    round: u64,
    stats: Stats,
    /// The switch state: with adaptation off the resident set is fixed (the deterministic choice).
    adapt: bool,
    /// Number of routing events processed (the counted-operations hook of the cost test).
    ops: u64,
    /// Measured prices (seconds per byte), seeded from the config and measured by the decoder.
    promote_cost_per_byte_s: f64,
    miss_cost_per_byte_s: f64,
    /// Ring of the last `share_window` rounds: (promote cost seconds named, wall seconds).
    share_ring: std::collections::VecDeque<(f64, f64)>,
    /// Sums over the ring (kept so the share is O(1) per round).
    share_cost_s: f64,
    share_wall_s: f64,
    /// Seconds of the token step that just ran, reported by the decoder for the next round.
    pending_round_wall_s: f64,
    /// Deferred promotions of the last round (fills and swaps the price gate refused).
    last_deferred: u64,
    /// Kind profile of every pool slot (the class it was allocated for; a fill keeps it, an
    /// emptied slot keeps its dead occupant's). Empty when no profiles are set.
    slot_profiles: Vec<[u32; 3]>,
    /// Failures by normalized reason (see `Stats::failures_by_reason`).
    failure_reasons: std::collections::BTreeMap<String, u64>,
    /// Promotion cost the previous round named (charged into the share window next round).
    last_named_cost_s: f64,
    /// Earliest round an expert whose promotion failed transiently may be named again
    /// (0: no pause). A permanent failure blocks the expert for good instead.
    blocked_until: Vec<u64>,
    /// Experts whose promotion failed for a permanent reason (kind, size, refused
    /// conversion): never named again.
    blocked_permanent: Vec<bool>,
}

impl Policy {
    fn flat(&self, key: ExpertKey) -> Option<usize> {
        let start = *self.layer_start.get(key.layer)?;
        if key.expert < *self.layers.get(key.layer)? {
            Some(start + key.expert)
        } else {
            None
        }
    }

    fn key_of(&self, flat: usize) -> ExpertKey {
        // Layer starts are ascending; the layer of a flat index is the last start at or below it.
        let layer = self.layer_start.partition_point(|&s| s <= flat).saturating_sub(1);
        ExpertKey { layer, expert: flat - self.layer_start[layer] }
    }

    /// A policy for `layers[i]` experts of `sizes[i][e]` device bytes each, with `slot_count` slots.
    /// `initial` (a saved profile ranking, hottest first) seeds the resident set; any slots it leaves
    /// empty are then filled evenly (round-robin over the layers, striding inside a layer), so a profile
    /// that names fewer experts than there are slots still starts with a full pool. Without a profile
    /// the slots are filled evenly and then learn.
    pub fn new(layers: &[usize], sizes: &[Vec<u64>], slot_count: usize, initial: Option<&[ExpertKey]>, adapt: bool, cfg: PolicyConfig) -> Self {
        Self::with_kinds(layers, sizes, slot_count, initial, adapt, cfg, &[])
    }

    /// Like [`Policy::new`] with the device kind profile of every expert (see the `kinds`
    /// field): a promotion only ever evicts a same-profile victim.
    pub fn with_kinds(layers: &[usize], sizes: &[Vec<u64>], slot_count: usize, initial: Option<&[ExpertKey]>, adapt: bool, cfg: PolicyConfig, kinds: &[Vec<[u32; 3]>]) -> Self {
        assert_eq!(layers.len(), sizes.len(), "policy: layer and size tables differ");
        let total: usize = layers.iter().sum();
        let mut layer_start = Vec::with_capacity(layers.len());
        let mut acc = 0usize;
        for &n in layers {
            layer_start.push(acc);
            acc += n;
        }
        let flat_sizes: Vec<u64> = sizes.iter().flat_map(|row| row.iter().copied()).collect();
        let flat_kinds: Vec<[u32; 3]> = if kinds.len() == layers.len() {
            kinds.iter().flat_map(|row| row.iter().copied()).collect()
        } else {
            Vec::new()
        };
        // (nested rows flatten to one profile per expert, in layer order)
        assert!(flat_kinds.is_empty() || flat_kinds.len() == total, "policy: kind profiles do not cover every expert");
        let _ = &flat_kinds;
        let mut resident: Vec<Option<usize>> = vec![None; slot_count];
        let mut slots: Vec<Option<usize>> = vec![None; total];
        let mut occupied = 0u64;
        let mut next_free = 0usize;
        let put = |flat: usize, resident: &mut Vec<Option<usize>>, slots: &mut Vec<Option<usize>>, occupied: &mut u64, next_free: &mut usize| {
            while *next_free < resident.len() && resident[*next_free].is_some() {
                *next_free += 1;
            }
            if *next_free >= resident.len() || slots[flat].is_some() {
                return false;
            }
            let slot = *next_free;
            resident[slot] = Some(flat);
            slots[flat] = Some(slot);
            *occupied += flat_sizes[flat];
            true
        };
        if let Some(ranking) = initial {
            for &k in ranking {
                let Some(start) = layer_start.get(k.layer).copied() else { continue };
                if k.expert >= layers[k.layer] {
                    continue;
                }
                if !put(start + k.expert, &mut resident, &mut slots, &mut occupied, &mut next_free) && next_free >= resident.len() {
                    // No free slot left (put also fails on a duplicate, which leaves free slots for
                    // the even fill below); stop only when the pool is full.
                    if resident.iter().all(|s| s.is_some()) {
                        break;
                    }
                }
            }
        }
        let profile_filled = if initial.is_some() { resident.iter().filter(|s| s.is_some()).count() } else { 0 };
        if resident.iter().any(|s| s.is_none()) {
            // Fill the rest evenly: round-robin over the layers, inside a layer striding over its
            // experts, so no layer and no corner of the expert range is preferred.
            let mut stride = vec![0usize; layers.len()];
            let mut done = resident.iter().filter(|s| s.is_some()).count();
            while done < slot_count {
                let mut progressed = false;
                for l in 0..layers.len() {
                    if done >= slot_count {
                        break;
                    }
                    let n = layers[l];
                    if n == 0 {
                        continue;
                    }
                    for _ in 0..n {
                        let e = stride[l] % n;
                        stride[l] += 1;
                        let flat = layer_start[l] + e;
                        if slots[flat].is_none() {
                            if put(flat, &mut resident, &mut slots, &mut occupied, &mut next_free) {
                                done += 1;
                            }
                            progressed = true;
                            break;
                        }
                    }
                }
                if !progressed {
                    break;
                }
            }
        }
        let filled = resident.iter().filter(|s| s.is_some()).count();
        Self {
            cfg,
            layers: layers.to_vec(),
            layer_start,
            sizes: flat_sizes,
            kinds: flat_kinds,
            slots,
            resident,
            admitted_round: vec![0; total],
            counts: vec![0.0f32; total],
            slow_counts: vec![0.0f32; total],
            in_flight: vec![false; total],
            staged_incoming: vec![false; total],
            staged_victim: vec![false; total],
            staged_fill: vec![false; slot_count],
            occupied_bytes: occupied,
            // The initial set counts as long resident: victim protection is for experts a promotion
            // just brought in, not for the start set (which adaptation must be able to replace at once).
            round: cfg.min_resident_rounds,
            stats: Stats { slots_total: slot_count, slots_filled: filled, fills: filled.saturating_sub(profile_filled) as u64, ..Stats::default() },
            adapt,
            ops: 0,
            promote_cost_per_byte_s: cfg.promote_cost_per_byte_s,
            miss_cost_per_byte_s: cfg.miss_cost_per_byte_s,
            share_ring: std::collections::VecDeque::new(),
            share_cost_s: 0.0,
            share_wall_s: 0.0,
            pending_round_wall_s: 0.0,
            last_deferred: 0,
            last_named_cost_s: 0.0,
            slot_profiles: Vec::new(),
            failure_reasons: std::collections::BTreeMap::new(),
            blocked_until: vec![0; total],
            blocked_permanent: vec![false; total],
        }
    }

    /// The policy with no slots (a model whose experts do not fit at all, or a budget of 0).
    pub fn empty(layers: &[usize], sizes: &[Vec<u64>]) -> Self {
        Self::new(layers, sizes, 0, None, false, PolicyConfig::default())
    }

    pub fn slot_count(&self) -> usize {
        self.resident.len()
    }

    pub fn filled(&self) -> usize {
        self.resident.iter().filter(|s| s.is_some()).count()
    }

    pub fn occupied_bytes(&self) -> u64 {
        self.occupied_bytes
    }

    pub fn stats(&self) -> Stats {
        let mut s = self.stats.clone();
        s.slots_filled = self.filled();
        s.promote_cost_per_byte_s = self.promote_cost_per_byte_s;
        s.miss_cost_per_byte_s = self.miss_cost_per_byte_s;
        s.promote_share = self.promote_share();
        s.failures_by_reason = self.failure_reasons.iter().map(|(k, &v)| (k.clone(), v)).collect();
        s
    }

    /// Whether adaptation runs (promotions). Off means the resident set is fixed from the start.
    pub fn adapt(&self) -> bool {
        self.adapt
    }

    /// Routing events processed so far (the counted-operations hook of the cost test).
    pub fn ops(&self) -> u64 {
        self.ops
    }

    /// The slot of `key`, or [`SlotOf::Missing`].
    pub fn slot_of(&self, key: ExpertKey) -> SlotOf {
        match self.flat(key).and_then(|f| self.slots[f]) {
            Some(slot) => SlotOf::Resident(slot),
            None => SlotOf::Missing,
        }
    }

    /// The expert in `slot` (`None`: empty or out of range).
    pub fn resident(&self, slot: usize) -> Option<ExpertKey> {
        self.resident.get(slot).copied().flatten().map(|f| self.key_of(f))
    }

    /// Device bytes of one expert (0 outside the tables).
    pub fn expert_bytes(&self, key: ExpertKey) -> u64 {
        self.flat(key).map_or(0, |f| self.sizes[f])
    }

    /// The resident experts of one layer, ascending.
    pub fn resident_experts(&self, layer: usize) -> Vec<usize> {
        let Some(&start) = self.layer_start.get(layer) else { return Vec::new() };
        (0..self.layers[layer]).filter(|&e| self.slots[start + e].is_some()).collect()
    }

    /// A snapshot of the counts of one layer (the counts are materialized every round).
    pub fn counts(&self, layer: usize) -> Vec<f32> {
        let Some(&start) = self.layer_start.get(layer) else { return Vec::new() };
        self.counts[start..start + self.layers[layer]].to_vec()
    }

    /// Record one routing event of `layer`: the experts the routers chose (the union over the rows of the
    /// batch). Counts hits and misses against the resident set as it stands, and adds the decayed counts.
    /// Only the chosen experts are touched. With `FLLM_TRACE_ROUTING=FILE` set, the routing is
    /// appended as one JSON line per event (layer, chosen experts) for offline replay.
    pub fn on_route(&mut self, layer: usize, chosen: &[usize]) {
        trace_routing(layer, chosen);
        let Some(&start) = self.layer_start.get(layer) else { return };
        self.ops += 1;
        for &e in chosen {
            if e >= self.layers[layer] {
                continue;
            }
            self.counts[start + e] += 1.0;
            self.slow_counts[start + e] += 1.0;
            match self.slots[start + e] {
                Some(_) => self.stats.hits += 1,
                None => self.stats.misses += 1,
            }
        }
    }

    /// Mark an expert as read by work in flight (never a victim) or done with it.
    pub fn set_in_flight(&mut self, key: ExpertKey, on: bool) {
        if let Some(f) = self.flat(key) {
            self.in_flight[f] = on;
        }
    }

    pub fn is_in_flight(&self, key: ExpertKey) -> bool {
        self.flat(key).is_some_and(|f| self.in_flight[f])
    }

    /// Evidence-shrunk count for the price gate: `c^2 / (c + 2)`. A decayed count built from
    /// a few lucky picks is mostly noise (under uniform routing every count fluctuates
    /// between 0 and about 3 while every true rate is equal), so the expected saving prices
    /// the shrunk count, which discounts a count by its own evidence and tends to the count
    /// itself once the expert is routed often.
    fn shrunk(count: f64) -> f64 {
        let c = count.max(0.0);
        c * c / (c + 2.0)
    }

    /// The slow evidence count of a flat expert as a fast-count equivalent (same steady
    /// state: slow = rate / (1 - slow_decay), fast = rate / (1 - decay)).
    fn evidence(&self, flat: usize) -> f64 {
        let slow = self.cfg.slow_decay.clamp(0.0, 0.999) as f64;
        let fast = self.cfg.decay.clamp(0.0, 0.999) as f64;
        if fast >= 1.0 || slow >= 1.0 {
            return self.counts[flat] as f64;
        }
        self.slow_counts[flat] as f64 * (1.0 - slow) / (1.0 - fast)
    }

    /// Seconds one staged promotion of `bytes` device bytes costs (read, convert, upload):
    /// the measured staging price per byte times the bytes.
    pub fn promote_cost_s(&self, bytes: u64) -> f64 {
        bytes as f64 * self.promote_cost_per_byte_s
    }

    /// Seconds one missing expert of `bytes` costs on the host: the saving of a promotion on every later use of that expert. The host
    /// is the slower side of a layer with missing experts (a card reads the resident ones more than ten times faster), so the token
    /// gets the whole host time back.
    pub fn miss_cost_s(&self, bytes: u64) -> f64 {
        bytes as f64 * self.miss_cost_per_byte_s
    }

    /// Whether the measured prices are usable (both set and positive). With either at zero the
    /// price gate is off and the count margin alone decides (tests with invented bytes).
    pub fn priced(&self) -> bool {
        self.promote_cost_per_byte_s > 0.0 && self.miss_cost_per_byte_s > 0.0
    }

    /// Kind profile of a flat expert (`[0; 3]` when no profiles are set: everything matches).
    fn profile_of(&self, flat: usize) -> [u32; 3] {
        self.kinds.get(flat).copied().unwrap_or([0; 3])
    }

    /// Whether kind profiles restrict promotions at all.
    pub fn profiled(&self) -> bool {
        !self.kinds.is_empty()
    }

    /// Record the kind profile of every pool slot (the decoder knows each slot's class at
    /// pool build). Fills are then only planned into a free slot of the incoming expert's
    /// profile, swaps into a same-profile victim: a promotion can never fail the class kind
    /// check at apply time for a kind reason.
    pub fn note_slot_profiles(&mut self, profiles: Vec<[u32; 3]>) {
        if profiles.len() == self.resident.len() {
            self.slot_profiles = profiles;
        }
    }

    /// The share of the token time the promotions named in the window took (0 without reports).
    pub fn promote_share(&self) -> f64 {
        let share = if self.share_wall_s <= 0.0 {
            0.0
        } else {
            self.share_cost_s / self.share_wall_s
        };
        if share.is_finite() && share > 0.0 {
            share
        } else {
            0.0
        }
    }

    /// Report the wall time of the token step that just ran (the decoder measures the dispatch
    /// between adaptation rounds). The next round charges it against the share window.
    pub fn note_round_time(&mut self, secs: f64) {
        if secs.is_finite() && secs > 0.0 {
            self.pending_round_wall_s = secs;
        }
    }

    /// Report one measured staging: `secs` for `bytes` device bytes. Exponential average, so
    /// one slow first staging (page faults) does not price every later one, and a steady cache
    /// settles at its steady price.
    pub fn note_staged(&mut self, bytes: u64, secs: f64) {
        if bytes == 0 || !secs.is_finite() || secs <= 0.0 || self.cfg.promote_cost_per_byte_s <= 0.0 {
            return;
        }
        let sample = secs / bytes as f64;
        if self.promote_cost_per_byte_s > 0.0 {
            self.promote_cost_per_byte_s = 0.8 * self.promote_cost_per_byte_s + 0.2 * sample;
        } else {
            self.promote_cost_per_byte_s = sample;
        }
    }

    /// Report the measured host cost of the missing experts of one pass: `secs` for the
    /// `bytes` of missing experts it ran (the decoder times `moe_slots_host`).
    pub fn note_miss(&mut self, bytes: u64, secs: f64) {
        if bytes == 0 || !secs.is_finite() || secs <= 0.0 || self.cfg.miss_cost_per_byte_s <= 0.0 {
            return;
        }
        let sample = secs / bytes as f64;
        if self.miss_cost_per_byte_s > 0.0 {
            self.miss_cost_per_byte_s = 0.8 * self.miss_cost_per_byte_s + 0.2 * sample;
        } else {
            self.miss_cost_per_byte_s = sample;
        }
    }

    /// The configured prices (for the start log and `/metrics`).
    pub fn prices(&self) -> (f64, f64) {
        (self.promote_cost_per_byte_s, self.miss_cost_per_byte_s)
    }

    /// Promotions the price gate deferred in the last round.
    pub fn last_deferred(&self) -> u64 {
        self.last_deferred
    }

    /// One adaptation round (once per token step): decay every count, then in a single pass over the flat
    /// arrays collect the hottest missing experts, the coldest eligible residents and the empty slots,
    /// and name at most `max_promotions_per_round` promotions within `max_bytes_per_round`. The named
    /// promotions are staged, not applied: the victim still counts as resident and the incoming one as
    /// missing (and neither is named again) until [`Policy::apply`] or [`Policy::cancel_staged`]. Fills
    /// of empty slots come first (they evict nobody); the rest replace the coldest eligible resident
    /// only when the incoming count beats it by the margin. With adaptation off the round still decays
    /// (so the counts and the saved profile stay meaningful) but names nothing.
    pub fn plan_round(&mut self) -> Vec<Promotion> {
        self.stats.rounds += 1;
        self.round += 1;
        let decay = self.cfg.decay;
        for c in self.counts.iter_mut() {
            *c *= decay;
        }
        let slow_decay = self.cfg.slow_decay;
        for c in self.slow_counts.iter_mut() {
            *c *= slow_decay;
        }
        // Close the previous round in the share window: its named promotions against the wall
        // time the decoder reported for the step that named them (0 cost with no reports keeps
        // the bound a byte bound, see `share_room_s`).
        {
            let named = self.last_named_cost_s;
            let wall = self.pending_round_wall_s;
            self.pending_round_wall_s = 0.0;
            self.last_named_cost_s = 0.0;
            if self.cfg.share_window > 0 {
                self.share_ring.push_back((named, wall));
                self.share_cost_s += named;
                self.share_wall_s += wall;
                while self.share_ring.len() > self.cfg.share_window {
                    let (c, w) = self.share_ring.pop_front().expect("window ring full");
                    self.share_cost_s -= c;
                    self.share_wall_s -= w;
                }
            }
        }
        if !self.adapt || self.resident.is_empty() {
            return Vec::new();
        }
        let keep = self.cfg.max_promotions_per_round.max(1);
        let mut hot: Vec<(usize, f32)> = Vec::new();
        // Coldest eligible residents per kind profile (the whole list when no profiles are
        // set): a promotion only evicts a victim of the incoming expert's profile, because
        // the pool slot keeps the buffers and kinds of its class. Without the split every
        // incoming expert drew from one global cold list and most promotions of a mixed-type
        // model (Q4_K_M: Q4_K gate/up with Q6_K down in part of the layers) failed the class
        // kind check at apply time (879 failures on the T4, with no reason in the log).
        type ColdList = Vec<(usize, f32)>;
        let mut cold_by_profile: Vec<([u32; 3], ColdList)> = Vec::new();
        let mut empty: Vec<usize> = Vec::new();
        // Free slots by the profile of the class they were allocated for (recorded with
        // `note_slot_profiles`): a fill uploads into existing buffers, so it is restricted
        // to a same-profile slot exactly like a swap. Without recorded profiles every free
        // slot matches (the `[0; 3]` profile).
        let mut empty_by_profile: Vec<([u32; 3], Vec<usize>)> = Vec::new();
        for f in 0..self.counts.len() {
            match self.slots[f] {
                Some(_) => {
                    if !self.in_flight[f]
                        && !self.staged_victim[f]
                        && self.round.saturating_sub(self.admitted_round[f]) >= self.cfg.min_resident_rounds
                    {
                        let profile = self.profile_of(f);
                        let entry = cold_by_profile.iter_mut().find(|(p, _)| *p == profile);
                        match entry {
                            Some((_, list)) => insert_coldest(list, f, self.counts[f], keep),
                            None => cold_by_profile.push((profile, vec![(f, self.counts[f])])),
                        }
                    }
                }
                None => {
                    if !self.staged_incoming[f]
                        && !self.blocked_permanent[f]
                        && self.round >= self.blocked_until[f]
                        && self.counts[f] > 0.0
                    {
                        insert_hottest(&mut hot, f, self.counts[f], keep);
                    }
                }
            }
        }
        for (slot, cell) in self.resident.iter().enumerate() {
            if cell.is_none() && !self.staged_fill[slot] {
                empty.push(slot);
                let profile = self.slot_profiles.get(slot).copied().unwrap_or([0; 3]);
                match empty_by_profile.iter_mut().find(|(p, _)| *p == profile) {
                    Some((_, list)) => list.push(slot),
                    None => empty_by_profile.push((profile, vec![slot])),
                }
            }
        }
        // Per-profile cold positions (index into each profile's cold list).
        let mut cold_pos_by_profile: Vec<([u32; 3], usize)> = Vec::new();
        let mut out: Vec<Promotion> = Vec::new();
        let mut spent = 0u64;
        let mut fills_taken_by_profile: Vec<([u32; 3], usize)> = Vec::new();
        let mut deferred = 0u64;
        let mut named_cost_s = 0.0f64;
        // Expected uses over the stay: the decayed count is an exponentially weighted mean of
        // the per-round picks, so its steady state is rate / (1 - decay) and the pick rate per
        // token is count * (1 - decay). Over a stay of `horizon` tokens the expected uses are
        // count * (1 - decay) * horizon (the picks keep arriving; the count itself decays).
        // A swap additionally loses the victim's uses at the victim's byte price.
        let decay = self.cfg.decay.clamp(0.0, 0.999);
        let horizon = self.cfg.horizon_tokens.max(1.0);
        let horizon_factor: f64 = (1.0 - decay as f64) * horizon;
        for &(f, in_count) in &hot {
            if out.len() >= keep {
                break;
            }
            let bytes = self.sizes[f];
            if !out.is_empty() && spent + bytes > self.cfg.max_bytes_per_round {
                break;
            }
            let incoming = self.key_of(f);
            // Price gate (both prices measured): the expected saving over the stay must beat
            // the promotion price by the safety factor, and the share bound must have room.
            // A fill evicts nobody, so its net rate is the incoming count; a swap loses the
            // victim's predicted uses. Experts of different byte sizes price by their own
            // bytes (the host saving is per byte of the expert that would run on the host).
            let price = self.promote_cost_s(bytes);
            let share_ok = |named_cost_s: f64, price: f64| -> bool {
                if self.cfg.max_promote_share >= 1.0 || self.cfg.share_window == 0 {
                    return true;
                }
                if self.share_wall_s <= 0.0 {
                    // No wall reports yet: bound the named cost against the window's own cost
                    // scale (one token at the fixed-set speed implied by the prices is unknown,
                    // so only the burst cap applies: at most the share of one window).
                    return named_cost_s + price <= self.cfg.max_promote_share.max(0.0) * (self.cfg.share_window as f64)
                        || (self.share_ring.is_empty() && out.is_empty());
                }
                let room = self.cfg.max_promote_share * (self.share_wall_s + self.pending_round_wall_s.max(0.0));
                self.share_cost_s + named_cost_s + price <= room.max(0.0)
            };
            let in_profile = self.profile_of(f);
            let fill_slot = if self.profiled() && !self.slot_profiles.is_empty() {
                let taken = fills_taken_by_profile.iter().find(|(p, _)| *p == in_profile).map_or(0, |(_, n)| *n);
                empty_by_profile.iter().find(|(p, _)| *p == in_profile).and_then(|(_, list)| list.get(taken)).copied()
            } else {
                let taken = fills_taken_by_profile.iter().map(|(_, n)| *n).sum::<usize>();
                empty.get(taken).copied()
            };
            if let Some(slot) = fill_slot {
                if self.priced() {
                    let saving = (Self::shrunk(self.evidence(f)) * horizon_factor) * self.miss_cost_s(bytes);
                    if saving <= price * self.cfg.safety.max(1.0) || !share_ok(named_cost_s, price) {
                        deferred += 1;
                        continue;
                    }
                }
                out.push(Promotion { incoming, incoming_bytes: bytes, victim: incoming, victim_slot: slot, victim_bytes: 0, fill: true });
                spent += bytes;
                match fills_taken_by_profile.iter_mut().find(|(p, _)| *p == in_profile) {
                    Some((_, n)) => *n += 1,
                    None => fills_taken_by_profile.push((in_profile, 1)),
                }
                named_cost_s += price;
                continue;
            }
            let cold_pos = cold_pos_by_profile.iter().find(|(p, _)| *p == in_profile).map_or(0, |(_, n)| *n);
            let victim_of = cold_by_profile.iter().find(|(p, _)| *p == in_profile).and_then(|(_, list)| list.get(cold_pos)).copied();
            let Some((victim_flat, victim_count)) = victim_of else { continue };
            if in_count <= victim_count * self.cfg.margin + self.cfg.floor {
                // Not a break: the next hot expert may have a different profile with a
                // colder victim. (One global cold list made the break sound; per-profile
                // lists do not.)
                continue;
            }
            if self.priced() {
                let victim_bytes = self.sizes[victim_flat];
                // The victim becoming a miss costs its predicted uses at its own byte price;
                // the incoming becoming resident saves at the incoming price. Both scale with
                // the same counts, so the net saving rate is in_count*miss(bytes) -
                // victim_count*miss(victim_bytes), times the horizon uses.
                let net_saving = Self::shrunk(self.evidence(f)) * self.miss_cost_s(bytes) - Self::shrunk(self.evidence(victim_flat)) * self.miss_cost_s(victim_bytes);
                let expected = net_saving.max(0.0) * horizon_factor;
                if expected <= price * self.cfg.safety.max(1.0) || !share_ok(named_cost_s, price) {
                    deferred += 1;
                    continue;
                }
            }
            match cold_pos_by_profile.iter_mut().find(|(p, _)| *p == in_profile) {
                Some((_, n)) => *n += 1,
                None => cold_pos_by_profile.push((in_profile, 1)),
            }
            let victim = self.key_of(victim_flat);
            let slot = self.slots[victim_flat].expect("cold resident has a slot");
            let victim_bytes = self.sizes[victim_flat];
            out.push(Promotion { incoming, incoming_bytes: bytes, victim, victim_slot: slot, victim_bytes, fill: false });
            spent += bytes;
            named_cost_s += price;
        }
        self.last_deferred = deferred;
        self.stats.deferred += deferred;
        self.last_named_cost_s = named_cost_s;
        for promo in &out {
            if promo.fill {
                self.staged_fill[promo.victim_slot] = true;
            }
            if let Some(f) = self.flat(promo.incoming) {
                self.staged_incoming[f] = true;
            }
            if !promo.fill {
                if let Some(f) = self.flat(promo.victim) {
                    self.staged_victim[f] = true;
                }
            }
        }
        out
    }

    /// Apply staged promotions whose bytes reached the device: move the slot tables and the counters.
    /// Only the named promotions move; a promotion whose victim slot no longer holds the victim (it was
    /// cancelled or applied meanwhile) is skipped. The caller copies the incoming bytes into
    /// `victim_slot` in stream order and rewrites the two layers' table entries for `incoming` and
    /// `victim` (one entry, the same expert, for a fill).
    pub fn apply(&mut self, promos: &[Promotion]) {
        for promo in promos {
            let slot = promo.victim_slot;
            if slot >= self.resident.len() || promo.incoming.layer >= self.layers.len() || promo.incoming.expert >= self.layers[promo.incoming.layer] {
                continue;
            }
            let incoming_flat = self.layer_start[promo.incoming.layer] + promo.incoming.expert;
            if promo.fill {
                self.staged_fill[slot] = false;
                if self.resident[slot].is_some() || self.slots[incoming_flat].is_some() {
                    continue;
                }
                self.stats.fills += 1;
            } else {
                let Some(victim_flat) = self.flat(promo.victim) else { continue };
                if self.resident[slot] != Some(victim_flat) || self.slots[incoming_flat].is_some() {
                    continue;
                }
                self.slots[victim_flat] = None;
                self.staged_victim[victim_flat] = false;
                self.occupied_bytes = self.occupied_bytes.saturating_sub(promo.victim_bytes);
                self.stats.promotions += 1;
            }
            self.resident[slot] = Some(incoming_flat);
            self.slots[incoming_flat] = Some(slot);
            self.admitted_round[incoming_flat] = self.round;
            self.occupied_bytes += promo.incoming_bytes;
            self.stats.bytes_uploaded += promo.incoming_bytes;
            self.staged_incoming[incoming_flat] = false;
        }
    }

    /// Normalize a failure reason to the short key the counters use (the full reason still
    /// goes to the log, once per distinct full text).
    pub fn failure_reason_key(reason: &str) -> &'static str {
        let r = reason.strip_prefix("emptied:").unwrap_or(reason);
        if r.contains("does not match") && r.contains("kinds") {
            "kind_mismatch"
        } else if r.contains("does not fit") {
            "oversize"
        } else if r.contains("without a gate buffer") || r.contains("without device") || r.contains("missing") {
            "missing_buffer"
        } else if r.contains("wrong number of projections") {
            "bad_parts"
        } else if r.contains("out of range") {
            "out_of_range"
        } else if r.contains("non-MoE") {
            "not_moe"
        } else {
            "upload_error"
        }
    }

    /// Whether a failure reason can never succeed on a retry with the same bytes and slot:
    /// a kind or size mismatch, a refused conversion, a missing buffer or a wrong part
    /// count. Upload and staging errors may succeed later (device busy, transient fault).
    pub fn failure_is_permanent(reason: &str) -> bool {
        let r = reason.strip_prefix("emptied:").unwrap_or(reason);
        r.contains("does not match")
            || r.contains("does not fit")
            || r.contains("without a gate buffer")
            || r.contains("without device")
            || r.contains("wrong number of projections")
            || r.contains("staging")
            || r.contains("refuses")
            || r.contains("needs a repack")
            || r.contains("UnsupportedOperation")
            || r.contains("extra buffer the slot does not have")
    }

    /// Block the incoming expert of a failed promotion: forever for a permanent reason,
    /// for a pause of rounds for a transient one. The victim keeps its slot either way
    /// (or the slot stays empty for a fill).
    pub fn block_failed(&mut self, promo: &Promotion, permanent: bool) {
        let Some(f) = self.flat(promo.incoming) else { return };
        if permanent {
            self.blocked_permanent[f] = true;
        } else {
            self.blocked_until[f] = self.round.saturating_add(16);
        }
    }

    #[cfg(test)]
    pub fn unblock_all(&mut self) {
        self.blocked_permanent.fill(false);
        self.blocked_until.fill(0);
    }

    /// Promotions named and neither applied nor cancelled yet.
    #[cfg(test)]
    pub fn staged_count(&self) -> usize {
        self.staged_incoming.iter().filter(|&&on| on).count()
    }

    /// Whether this expert is blocked from promotion (permanent, or inside its pause).
    pub fn is_blocked(&self, key: ExpertKey) -> bool {
        self.flat(key).is_some_and(|f| self.blocked_permanent[f] || self.round < self.blocked_until[f])
    }

    /// Count one failure under its normalized reason.
    pub fn note_failure(&mut self, reason: &str) {
        let key = Self::failure_reason_key(reason).to_string();
        *self.failure_reasons.entry(key).or_insert(0) += 1;
    }

    /// Drop staged promotions that never reached the device (staging failed, or the caller gave up):
    /// the victim keeps its slot and the incoming expert stays missing, free to be named again.
    /// Counts the cancellations, so a cache that never adapts says why in `/metrics`.
    pub fn cancel_staged(&mut self, promos: &[Promotion]) {
        self.stats.failures += promos.len() as u64;
        for promo in promos {
            if let Some(f) = self.flat(promo.incoming) {
                self.staged_incoming[f] = false;
            }
            if promo.fill {
                self.release_fill(promo);
            } else if let Some(f) = self.flat(promo.victim) {
                self.staged_victim[f] = false;
            }
        }
    }

    fn release_fill(&mut self, promo: &Promotion) {
        if let Some(reserved) = self.staged_fill.get_mut(promo.victim_slot) {
            *reserved = false;
        }
    }

    /// Empty the slot of a promotion whose upload failed after the first bytes had landed:
    /// the slot holds a resolute mix of the victim and the incoming expert, so neither may be
    /// called resident. The victim becomes missing, the slot becomes free, the staged marks go,
    /// and the failure is counted as emptied (not as a plain cancel: the caller nulled the
    /// device tables for both experts). A fill that fails mid-upload empties its (already
    /// empty) slot the same way. Only the named promotion's slot moves; a slot that meanwhile
    /// holds somebody else is left alone.
    pub fn empty_slot(&mut self, promo: &Promotion) {
        self.stats.failures += 1;
        self.stats.emptied += 1;
        if let Some(f) = self.flat(promo.incoming) {
            self.staged_incoming[f] = false;
        }
        if promo.fill {
            self.release_fill(promo);
            return;
        }
        let Some(victim_flat) = self.flat(promo.victim) else { return };
        self.staged_victim[victim_flat] = false;
        if self.slots[victim_flat] == Some(promo.victim_slot) {
            self.slots[victim_flat] = None;
            if self.resident.get(promo.victim_slot).copied().flatten() == Some(victim_flat) {
                self.resident[promo.victim_slot] = None;
                self.occupied_bytes = self.occupied_bytes.saturating_sub(self.sizes[victim_flat]);
            }
        }
    }

    /// The resident set as a ranking (residents by count descending, then the rest by count descending):
    /// the saved profile. `layer` in every key is the policy position (0-based over the routed layers);
    /// the decoder translates to and from real layer numbers at the profile file boundary.
    pub fn ranking(&self) -> Vec<ExpertKey> {
        let mut all: Vec<usize> = (0..self.counts.len()).collect();
        all.sort_by(|&a, &b| {
            self.slots[b]
                .is_some()
                .cmp(&self.slots[a].is_some())
                .then_with(|| self.counts[b].total_cmp(&self.counts[a]))
                .then(a.cmp(&b))
        });
        all.into_iter().map(|f| self.key_of(f)).collect()
    }

    /// Seed the counts from a saved ranking (the learned frequencies of a previous run): the i-th expert
    /// of the ranking starts with a count that decays with its rank, so the hottest of the old run is the
    /// hottest here and adaptation continues from there instead of from zero.
    pub fn seed_counts(&mut self, ranking: &[ExpertKey]) {
        let len = ranking.len().max(1);
        for (rank, &k) in ranking.iter().enumerate() {
            if let Some(f) = self.flat(k) {
                let v = (ranking.len() - rank) as f32 / len as f32 * 8.0;
                if v > self.counts[f] {
                    self.counts[f] = v;
                    let slow = self.cfg.slow_decay.clamp(0.0, 0.999) as f64;
                    let fast = self.cfg.decay.clamp(0.0, 0.999) as f64;
                    if fast < 1.0 && slow < 1.0 {
                        self.slow_counts[f] = (v as f64 * (1.0 - fast) / (1.0 - slow)) as f32;
                    }
                }
            }
        }
    }
}
