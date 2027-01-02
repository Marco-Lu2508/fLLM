use crate::mem::block_allocator::{AllocatorError, BlockManager};
use crate::mem::prefix_cache::{PrefixCache, PrefixCacheError, PrefixEntry};
use std::collections::{HashMap, VecDeque};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    Allocator(AllocatorError),
    Prefix(PrefixCacheError),
    Value(String),
    Memory(String),
}
impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allocator(e) => write!(f, "{e}"),
            Self::Prefix(e) => write!(f, "{e}"),
            Self::Value(s) | Self::Memory(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for SchedulerError {}
impl From<AllocatorError> for SchedulerError {
    fn from(e: AllocatorError) -> Self {
        Self::Allocator(e)
    }
}
impl From<PrefixCacheError> for SchedulerError {
    fn from(e: PrefixCacheError) -> Self {
        Self::Prefix(e)
    }
}

#[derive(Debug, Clone)]
pub struct Sequence {
    pub seq_id: i64,
    pub req_id: String,
    pub tokens: Vec<i64>,
    pub output_len: usize,
    pub max_tokens: usize,
    pub temperature: f64,
    pub sampling: crate::sampling::SamplingParams,
    pub sampling_state: crate::sampling::SamplingState,
    pub constrained: bool,
    pub has_media: bool,
    pub num_computed: usize,
    pub state: String,
    pub prefill_target: usize,
    pub preempted: bool,
    pub cached_prompt_tokens: usize,
    pub choice_index: usize,
    pub blocks: Vec<usize>,
    pub block_hashes: Vec<Option<u64>>,
    /// Number of full blocks already registered in the prefix cache (and queued for disk spill).
    pub last_inserted_full_blocks: usize,
    /// Per-request salt (`cache_salt`): its blocks never match another salt's, even for the same prompt.
    pub prefix_salt: u64,
    /// Content hash of the media items of this prompt in prompt order
    /// (`vision::media_hash::hash_media`/`hash_overrides`); `None` for text-only prompts.
    /// A sequence with media but without a hash (`has_media` and `media_hash` is `None`)
    /// never touches the prefix cache, the checkpoints or the disk tier: no block of it may
    /// be shared, because its placeholder tokens do not name the picture. With a hash, each
    /// item hash is mixed into the first block that holds one of its placeholders
    /// (`chain_hashes`); blocks before it keep the plain text chain.
    pub media_hash: Option<u64>,
    /// Hash of each media item in prompt order with the prompt index of its first
    /// placeholder token (`MediaInputs::media_item_hashes`); empty without media.
    pub media_item_hashes: Vec<(usize, u64)>,
    /// Draft length controller of this sequence (see `SchedulerConfig::speculative_adaptive`).
    pub adaptive: crate::speculative::AdaptiveDraft,
    /// Order of arrival in the scheduler (ties of equal priority are served first come, first served).
    pub arrival: u64,
    /// Slot this sequence runs on, assigned when it is admitted (`None` while it waits or is preempted). The number `POST /slots/{id}` and completion answers use, so a client can address
    /// the slot of its request.
    pub assigned_slot: Option<usize>,
    pub enqueued: std::time::Instant,
    /// The request is aborted when it has not finished by then.
    pub deadline: Option<std::time::Instant>,
    /// Blocks of this sequence that wait in host memory (preemption by swap); 0 when its KV is on the device or was dropped.
    pub swapped_blocks: usize,
    /// A model with recurrent layers: `(chain hash of the state checkpoint, the shared cached first block, the sequence's own first block)`.
    /// The runtime copies the KV of the cached block into the own one and puts the checkpoint into the sequence's state before its first
    /// forward pass (the decoder keeps the state under the id of the first block, so that block must belong to this sequence alone).
    pub state_restore: Option<(u64, i64, i64)>,
    /// A model with recurrent layers: the block boundaries (tokens, chain hash; ascending) at which the state of this prompt is worth keeping:
    /// the end of the shared start the request announced (`share_prefix_tokens`), the last block boundary before the last user message
    /// (`boundary_prefix_tokens`), spread ones in a very long prompt, one near the end of the prompt, and the end of the prompt. The scheduler
    /// ends a prompt chunk exactly on each, and the runtime copies the state out when the chunk is done.
    pub ckpt_targets: Vec<(usize, u64)>,
    ngram_index: Option<HashMap<Vec<i64>, Vec<usize>>>,
    ngram_upto: usize,
}
impl Sequence {
    pub fn new(
        seq_id: i64,
        req_id: String,
        prompt: Vec<i64>,
        max_tokens: usize,
        temperature: f64,
    ) -> Self {
        Self::new_with_sampling(
            seq_id,
            req_id,
            prompt,
            max_tokens,
            crate::sampling::SamplingParams {
                temperature,
                ..Default::default()
            },
        )
    }

    pub fn new_with_sampling(
        seq_id: i64,
        req_id: String,
        prompt: Vec<i64>,
        max_tokens: usize,
        sampling: crate::sampling::SamplingParams,
    ) -> Self {
        let n = prompt.len();
        Self {
            seq_id,
            req_id,
            tokens: prompt,
            output_len: 0,
            max_tokens,
            temperature: sampling.temperature,
            sampling_state: crate::sampling::SamplingState::new(&sampling, seq_id),
            constrained: false,
            has_media: false,
            sampling,
            num_computed: 0,
            state: "waiting".into(),
            prefill_target: n,
            preempted: false,
            cached_prompt_tokens: 0,
            choice_index: 0,
            blocks: vec![],
            block_hashes: vec![],
            last_inserted_full_blocks: 0,
            prefix_salt: 0,
            media_hash: None,
            media_item_hashes: Vec::new(),
            adaptive: crate::speculative::AdaptiveDraft::new(1, 16),
            arrival: 0,
            assigned_slot: None,
            enqueued: std::time::Instant::now(),
            deadline: None,
            swapped_blocks: 0,
            state_restore: None,
            ckpt_targets: Vec::new(),
            ngram_index: None,
            ngram_upto: 0,
        }
    }
    /// Speculative decoding applies: not opted out, no mirostat (its state depends on the sampled sequence) and a single
    /// choice. Media prompts verify against the same embeddings and positions as plain decoding, so they qualify too.
    /// Stochastic and grammar-constrained requests qualify (see `speculative::verify_chain`).
    pub fn can_speculate(&self) -> bool {
        self.sampling.speculative && self.sampling.mirostat == 0 && self.sampling.choices == 1
    }
    /// Smaller values are scheduled first (vLLM's convention).
    pub fn priority(&self) -> i32 {
        self.sampling.priority
    }
    /// Whether the prefix cache may be used at all: a sequence with media but no media hash
    /// (a caller attached embeddings without going through `place_media`/`attach_media`)
    /// shares nothing, as media prompts did before media hashing existed.
    pub fn cacheable(&self) -> bool {
        !self.has_media || self.media_hash.is_some()
    }
    /// The prompt index of the first placeholder token of any media item (`usize::MAX`
    /// without media): blocks before it may go to the disk tier, their tokens name them.
    pub fn first_media_pos(&self) -> usize {
        self.media_item_hashes.iter().map(|(pos, _)| *pos).min().unwrap_or(usize::MAX)
    }
    pub fn num_tokens(&self) -> usize {
        self.tokens.len()
    }
    pub fn remaining_max(&self) -> usize {
        self.max_tokens.saturating_sub(self.output_len)
    }
    pub fn append_token(&mut self, t: i64) {
        self.tokens.push(t);
        self.output_len += 1;
    }
}
#[derive(Debug, Clone)]
pub struct ScheduledStep {
    pub prefill: Vec<(i64, usize, usize)>,
    pub decode: Vec<i64>,
    pub verify: Vec<(i64, Vec<i64>)>,
}
impl ScheduledStep {
    fn new() -> Self {
        Self {
            prefill: vec![],
            decode: vec![],
            verify: vec![],
        }
    }
}
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub block_size: usize,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub prefix_cache: bool,
    /// Attention-data-parallel size of the parallel group (1 = off): the block pool is split into this many
    /// replica segments and every sequence is placed on one replica for its whole life.
    pub attention_dp: usize,
    pub preemption: String,
    pub speculative_lookup: usize,
    pub speculative_window: usize,
    /// Shrink and grow the draft length per sequence from the acceptance rate.
    pub speculative_adaptive: bool,
    /// Draft tokens are proposed only while at most this many sequences run: with more users the verification passes cost more compute than the
    /// accepted tokens save (measured on a T4 with a 0.5B model: 4 users 22 % and 8 users 27 % less aggregate throughput with lookup drafts).
    /// `FLLM_SPEC_MAX_RUNNING` (0 = no limit).
    pub speculative_max_running: usize,
    pub policy: SchedulingPolicy,
    /// A new sequence is admitted only when this many blocks stay free for the running ones to grow (0 when nothing runs).
    pub watermark_blocks: usize,
    /// At most this many sequences prefill in one step (0 = no limit).
    pub max_partial_prefills: usize,
    /// Prompts longer than this count as long (0 = no distinction) ...
    pub long_prefill_threshold: usize,
    /// ... and at most this many long prompts prefill in one step, so shorter prompts interleave with them.
    pub max_long_partial_prefills: usize,
    /// Blocks of host memory for preemption by swap (`preemption == "swap"`); a preempted sequence that does not fit is recomputed.
    pub swap_blocks: usize,
    /// Reserve one token of every step's budget per decoding sequence before prompt chunks are scheduled, so a long prompt cannot
    /// starve the running sequences (inter-token latency); false = the prompt chunks come first.
    pub decode_first: bool,
    /// Cap on one prompt piece (rows) while another sequence is decoding, so a long prompt
    /// cannot hold a running stream behind a whole large piece: the piece shrinks to this
    /// many rows whenever a decoder is running (0 = no cap). The value comes from the
    /// stream-gap budget (backend::memory::PIECE_GAP_MS) and the measured prompt rate.
    pub prefill_chunk_cap_busy: usize,
    /// Decode steps the runtime may run per scheduler round while the batch does not change (`--multi-step`, 1 = off).
    /// The scheduler itself ignores it; `InferenceRuntime::step` reads it.
    pub multi_step: usize,
    /// At most this share of the KV pool (percent) may be pinned (`FLLM_PIN_MAX_PERCENT`, default 50; 0 switches pinning off). A pool
    /// that is pinned full leaves nothing for the requests that run.
    pub pin_max_percent: usize,
    /// A model with recurrent layers keeps checkpoints of its state (`mem::state_cache`), so a prompt that starts like an earlier one
    /// reads only what is new. Without it such a model has no prefix cache at all.
    pub state_checkpoints: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulingPolicy {
    /// First come, first served.
    Fcfs,
    /// Lower `priority` first; equal priorities first come, first served. A waiting request of better priority preempts the
    /// worst running sequence when all slots are taken or the KV pool is full.
    Priority,
}

impl SchedulingPolicy {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "fcfs" => Some(Self::Fcfs),
            "priority" => Some(Self::Priority),
            _ => None,
        }
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            block_size: 16,
            attention_dp: 1,
            max_num_seqs: 16,
            max_num_batched_tokens: 512,
            prefix_cache: true,
            preemption: "recompute".into(),
            speculative_lookup: 0,
            speculative_window: 0,
            speculative_adaptive: false,
            speculative_max_running: 0,
            policy: SchedulingPolicy::Fcfs,
            watermark_blocks: 0,
            max_partial_prefills: 0,
            long_prefill_threshold: 0,
            max_long_partial_prefills: 1,
            swap_blocks: 0,
            decode_first: false,
            prefill_chunk_cap_busy: 0,
            multi_step: 1,
            pin_max_percent: 50,
            state_checkpoints: false,
        }
    }
}

pub struct Scheduler {
    pub cfg: SchedulerConfig,
    pub bm: BlockManager,
    pub pc: Option<PrefixCache>,
    pub max_model_len: usize,
    pub waiting: VecDeque<i64>,
    pub running: Vec<i64>,
    pub sequences: HashMap<i64, Sequence>,
    pub requests: HashMap<String, Vec<i64>>,
    pub prefix_cache_hits: u64,
    /// Blocks that were just registered in the prefix cache and may be written to the disk tier. Drained by the runtime,
    /// which owns the decoder: the scheduler knows the block and its hash, but not the KV bytes.
    pub pending_spills: Vec<(u64, u64, i64, Vec<i64>)>,
    next_offset: HashMap<i64, usize>,
    pub external_drafts: HashMap<i64, Vec<i64>>,
    next_arrival: u64,
    /// Number of sequences preempted (their KV blocks dropped, to be recomputed) since the start.
    pub preemptions: u64,
    /// Seconds each admitted sequence waited in the queue; the owner drains it into its metrics.
    pub wait_times: Vec<f64>,
    /// Swap traffic the owner of the KV pool has to carry out before the next forward pass: blocks to export (their owner no longer holds
    /// them), blocks to import into, and sequences whose swapped data can be discarded.
    pending_swap_out: Vec<(i64, Vec<usize>)>,
    pending_swap_in: Vec<(i64, Vec<usize>)>,
    dropped_swaps: Vec<i64>,
    /// Blocks of host swap space in use.
    pub swap_used: usize,
    /// State checkpoints the runtime holds: chain hash of the tokens before the checkpoint -> number of tokens. The scheduler decides with
    /// this index at admission (how much of a prompt can be skipped); the runtime keeps the snapshots themselves.
    pub ckpt_index: HashMap<u64, usize>,
    /// Checkpoints the runtime holds on the disk tier (chain hash -> tokens): admission may restore one from there, and only there
    /// when the RAM copy was evicted. Salted checkpoints are never in this index.
    pub ckpt_disk: HashMap<u64, usize>,
    /// Checkpoints to take now: a prompt chunk ended on the boundary a sequence asked for. Drained by the runtime (sequence, hash, tokens).
    ckpt_wanted: Vec<(i64, u64, usize)>,
    /// Prompts that started from a state checkpoint, and the prompt tokens they did not read again because of it.
    pub state_cache_hits: u64,
    pub state_cache_tokens: u64,
    /// Slots a running sequence holds (`assigned_slot` is mirrored here for the admission check).
    slots_in_use: std::collections::HashSet<usize>,
    /// When each slot was given back, as a counter: the free slot that rests longest is taken next.
    slot_released: std::collections::HashMap<usize, u64>,
    slot_releases: u64,
}

/// Swap work for the KV pool's owner (see `Scheduler::take_swaps`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SwapWork {
    pub out: Vec<(i64, Vec<usize>)>,
    pub into: Vec<(i64, Vec<usize>)>,
    pub dropped: Vec<i64>,
}
impl Scheduler {
    pub fn new(
        cfg: SchedulerConfig,
        bm: BlockManager,
        pc: Option<PrefixCache>,
        max_model_len: usize,
    ) -> Self {
        Self {
            cfg,
            bm,
            pc,
            max_model_len,
            waiting: VecDeque::new(),
            running: vec![],
            sequences: HashMap::new(),
            requests: HashMap::new(),
            prefix_cache_hits: 0,
            pending_spills: Vec::new(),
            next_offset: HashMap::new(),
            external_drafts: HashMap::new(),
            next_arrival: 0,
            preemptions: 0,
            wait_times: Vec::new(),
            pending_swap_out: Vec::new(),
            pending_swap_in: Vec::new(),
            dropped_swaps: Vec::new(),
            swap_used: 0,
            ckpt_index: HashMap::new(),
            ckpt_disk: HashMap::new(),
            ckpt_wanted: Vec::new(),
            state_cache_hits: 0,
            state_cache_tokens: 0,
            slots_in_use: std::collections::HashSet::new(),
            slot_released: std::collections::HashMap::new(),
            slot_releases: 0,
        }
    }
    pub fn add_request(&mut self, req_id: String, sequences: Vec<Sequence>) {
        let ids = sequences.iter().map(|s| s.seq_id).collect::<Vec<_>>();
        for mut s in sequences {
            s.arrival = self.next_arrival;
            self.next_arrival += 1;
            self.waiting.push_back(s.seq_id);
            self.sequences.insert(s.seq_id, s);
        }
        self.requests.insert(req_id, ids);
    }
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }
    pub fn schedule(&mut self) -> Result<Option<ScheduledStep>, SchedulerError> {
        for _ in 0..4 {
            let mut step = ScheduledStep::new();
            self.admit_waiting()?;
            if self.running.is_empty() && self.waiting.is_empty() {
                return Ok(None);
            }
            let mut budget = self.cfg.max_num_batched_tokens;
            let decode_reserve: usize = self
                .running
                .iter()
                .filter_map(|sid| {
                    let s = self.sequences.get(sid)?;
                    if s.state == "running" && s.num_computed >= s.prefill_target && s.remaining_max() > 0 {
                        let draft_len = if s.can_speculate() {
                            self.external_drafts
                                .get(sid)
                                .map_or(0, |d| d.len().min(s.remaining_max().saturating_sub(1)))
                        } else {
                            0
                        };
                        Some(1 + draft_len)
                    } else {
                        None
                    }
                })
                .sum();
            // decode-first keeps one token (plus any pending speculative draft tokens) per running decoder out of the prompt chunks' reach
            let mut prefill_budget = if self.cfg.decode_first {
                budget.saturating_sub(decode_reserve)
            } else {
                budget
            };
            let mut long_prefills = 0;
            for sid in self.ordered_running() {
                if prefill_budget == 0 || budget == 0 {
                    break;
                }
                if self.cfg.max_partial_prefills > 0 && step.prefill.len() >= self.cfg.max_partial_prefills {
                    break;
                }
                let Some(seq) = self.sequences.get(&sid) else {
                    continue;
                };
                if seq.num_computed >= seq.prefill_target {
                    continue;
                }
                let start = *self.next_offset.get(&sid).unwrap_or(&seq.num_computed);
                let todo = seq.prefill_target.saturating_sub(start);
                if todo == 0 {
                    continue;
                }
                let long = self.cfg.long_prefill_threshold > 0 && seq.prefill_target > self.cfg.long_prefill_threshold;
                if long && long_prefills >= self.cfg.max_long_partial_prefills.max(1) {
                    continue;
                }
                let mut chunk = todo.min(prefill_budget);
                // A running stream must not wait for a whole large piece: while a decoder is
                // running, one prompt piece is capped (the stream-gap bound). The cap never
                // applies to the prompt of the only sequence, and never below one row.
                if self.cfg.prefill_chunk_cap_busy > 0 && decode_reserve > 0 {
                    chunk = chunk.min(self.cfg.prefill_chunk_cap_busy).max(1);
                }
                // the state of a recurrent model can only be copied out between two chunks: end one exactly on the boundary that is worth keeping
                if let Some(&(boundary, _)) = seq.ckpt_targets.iter().find(|(b, _)| *b > start) {
                    if start + chunk > boundary {
                        chunk = boundary - start;
                    }
                }
                let table = self.bm.get_table(sid)?;
                let need = (start + chunk).div_ceil(self.cfg.block_size);
                let need = need.saturating_sub(table.blocks.len());
                if need > self.bm.allocator.available() {
                    break;
                }
                step.prefill.push((sid, start, chunk));
                self.next_offset.insert(sid, start + chunk);
                budget -= chunk;
                prefill_budget -= chunk;
                long_prefills += usize::from(long);
            }
            for sid in self.ordered_running() {
                if budget == 0 {
                    break;
                }
                let Some(seq) = self.sequences.get(&sid) else {
                    continue;
                };
                if seq.state != "running"
                    || seq.num_computed < seq.prefill_target
                    || seq.remaining_max() == 0
                {
                    continue;
                }
                let remaining = seq.remaining_max();
                let crowded = self.cfg.speculative_max_running > 0 && self.running.len() > self.cfg.speculative_max_running;
                let mut draft = if seq.can_speculate() && !crowded {
                    if let Some(tokens) = self.external_drafts.get(&sid) {
                        Some(tokens.clone())
                    } else if self.cfg.speculative_lookup > 0 {
                        self.lookup_draft(sid)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(tokens) = &mut draft {
                    tokens.truncate(budget.saturating_sub(1).min(remaining.saturating_sub(1)));
                }
                if draft.as_ref().is_some_and(Vec::is_empty) {
                    draft = None;
                }
                let extra = 1 + draft.as_ref().map_or(0, Vec::len);
                if self.bm.allocator.available() < self.bm.num_blocks_needed(sid, extra as i64)? {
                    if self.evict_cache(extra)? == 0
                        && matches!(self.cfg.preemption.as_str(), "recompute" | "swap")
                        && self.running.len() > 1
                    {
                        let victim = self.preemption_victim(sid);
                        if victim != sid {
                            self.preempt(victim)?;
                            step.decode.retain(|x| *x != victim);
                            step.prefill.retain(|x| x.0 != victim);
                            self.evict_cache(1)?;
                        }
                    }
                    if self.bm.allocator.available()
                        < self.bm.num_blocks_needed(sid, extra as i64)?
                    {
                        continue;
                    }
                }
                self.bm.ensure_blocks(sid, extra as i64)?;
                self.external_drafts.remove(&sid);
                budget = budget.saturating_sub(extra);
                if let Some(d) = draft {
                    step.verify.push((sid, d))
                } else {
                    step.decode.push(sid)
                }
            }
            if !step.prefill.is_empty() || !step.decode.is_empty() || !step.verify.is_empty() {
                return Ok(Some(step));
            }
            if self.waiting.is_empty() {
                return Ok(None);
            }
            if self.evict_cache(1)? == 0 {
                return Ok(None);
            }
        }
        Ok(None)
    }
    /// Re-admit a sequence whose KV blocks wait in host memory: fresh blocks for the same number of tokens, filled by the owner of the pool
    /// from the swapped data. The sequence continues where it stopped.
    fn try_admit_swapped(&mut self, sid: i64) -> Result<bool, SchedulerError> {
        let blocks_needed = self.sequences[&sid].swapped_blocks;
        let watermark = if self.running.is_empty() { 0 } else { self.cfg.watermark_blocks };
        if self.bm.allocator.available() < blocks_needed + watermark {
            return Ok(false);
        }
        self.bm.new_table(sid)?;
        let mut blocks = Vec::with_capacity(blocks_needed);
        for _ in 0..blocks_needed {
            blocks.push(self.bm.append_block(sid)?);
        }
        let seq = self.sequences.get_mut(&sid).unwrap();
        self.bm.get_table_mut(sid)?.num_tokens = seq.num_tokens() as i64;
        seq.blocks = blocks.clone();
        seq.block_hashes = vec![None; blocks.len()];
        seq.last_inserted_full_blocks = 0;
        seq.swapped_blocks = 0;
        self.swap_used = self.swap_used.saturating_sub(blocks_needed);
        self.pending_swap_in.push((sid, blocks));
        Ok(true)
    }
    fn try_admit(&mut self, sid: i64) -> Result<bool, SchedulerError> {
        if self.sequences.get(&sid).is_some_and(|s| s.swapped_blocks > 0) {
            return self.try_admit_swapped(sid);
        }
        // Group followers already own a shared prompt table and copied final logits.
        if self
            .sequences
            .get(&sid)
            .is_some_and(|s| s.num_computed >= s.prefill_target)
            && self.bm.tables.contains_key(&sid)
        {
            return Ok(true);
        }
        let prompt = self
            .sequences
            .get(&sid)
            .ok_or_else(|| SchedulerError::Value(format!("unknown sequence {sid}")))?
            .tokens
            .clone();
        if prompt.len() > self.max_model_len {
            return Ok(false);
        }
        if !self.bm.tables.contains_key(&sid) {
            self.bm.new_table(sid)?
        }
        // Attention-data-parallel placement: the sequence keeps one replica for its whole life. Choose it by the
        // cached prefix it can reuse on that replica (longest leading run of chain hashes whose cached blocks sit
        // in the segment), then by free blocks in the segment, then by fewest running sequences there.
        if self.cfg.attention_dp > 1 && !self.bm.seq_replica.contains_key(&sid) {
            let n_full0 = prompt.len().saturating_sub(1) / self.cfg.block_size;
            let (salt0, items0) = {
                let seq = &self.sequences[&sid];
                (seq.prefix_salt, seq.media_item_hashes.clone())
            };
            let hashes0 = chain_hashes(&prompt, n_full0, self.cfg.block_size, prefix_seed() ^ salt0, &items0);
            let replica = self.place_replica(sid, &hashes0);
            self.bm.set_replica(sid, replica);
        }
        let n_full = prompt.len().saturating_sub(1) / self.cfg.block_size;
        // the chain of this prompt: the seed and salt at the root; the hash of a picture is
        // mixed into the first block that holds one of its placeholders, so everything before
        // it (system prompt, text, an earlier picture) keeps the plain text chain
        let (salt, items) = {
            let seq = &self.sequences[&sid];
            (seq.prefix_salt, seq.media_item_hashes.clone())
        };
        let hashes = chain_hashes(&prompt, n_full, self.cfg.block_size, prefix_seed() ^ salt, &items);
        let toks: Vec<Vec<i64>> = (0..n_full).map(|b| prompt[b * self.cfg.block_size..(b + 1) * self.cfg.block_size].to_vec()).collect();
        let cacheable = self.sequences[&sid].cacheable();
        let mut reused = 0;
        let mut restore = None;
        if self.cfg.prefix_cache && self.pc.is_some() && cacheable {
            // A model with recurrent layers can skip a prompt start only where it has a checkpoint of its state: the longest block boundary
            // whose chain hash is in the index. Its KV blocks (the attention layers of a hybrid model) must all still be in the prefix cache.
            let limit = if self.cfg.state_checkpoints {
                (1..=n_full).rev().find(|&k| self.ckpt_index.get(&hashes[k - 1]) == Some(&(k * self.cfg.block_size)) || self.ckpt_disk.get(&hashes[k - 1]) == Some(&(k * self.cfg.block_size))).unwrap_or(0)
            } else {
                n_full
            };
            // segmented pools: reuse stops at the placed replica's segment boundary (a cached block of another
            // replica is never claimed — `claim_block_for` would refuse it)
            let limit = if self.cfg.attention_dp > 1 {
                let replica = self.bm.replica_of(sid);
                let mut run = 0usize;
                if let Some(pc) = &self.pc {
                    for &h in &hashes[..limit] {
                        match pc.block_of(h) {
                            Some(bid) if bid >= 0 && self.bm.allocator.segment_of(bid as usize) == replica => run += 1,
                            _ => break,
                        }
                    }
                }
                run
            } else {
                limit
            };
            if limit > 0 {
                let (pc, bm) = (&mut self.pc, &mut self.bm);
                reused = pc
                    .as_mut()
                    .unwrap()
                    .match_blocks(&hashes[..limit], &toks[..limit], &mut |bid| {
                        bm.claim_block_for(sid, bid).map_err(PrefixCacheError::from)
                    })?;
                if self.cfg.state_checkpoints {
                    if reused == limit {
                        restore = Some(hashes[limit - 1]);
                    } else if reused > 0 {
                        // a block of the checkpointed start was evicted: the state cannot be used, read the prompt from the start
                        self.bm.drop_table(sid)?;
                        self.bm.new_table(sid)?;
                        reused = 0;
                    }
                }
            }
        }
        let fresh = prompt.len().saturating_sub(reused * self.cfg.block_size);
        // one block more for a sequence that starts from a state checkpoint: its first block is a private copy of the cached one
        let need = (fresh + 1).div_ceil(self.cfg.block_size) + usize::from(restore.is_some());
        let watermark = if self.running.is_empty() { 0 } else { self.cfg.watermark_blocks };
        if self.bm.allocator.available() < need + watermark {
            self.bm.drop_table(sid)?;
            return Ok(false);
        }
        {
            let table = self.bm.get_table_mut(sid)?;
            table.num_tokens = (reused * self.cfg.block_size) as i64;
        }
        self.bm.ensure_blocks(sid, (fresh + 1) as i64)?;
        self.bm.get_table_mut(sid)?.num_tokens = prompt.len() as i64;
        // the recurrent state is kept under the id of the sequence's first block: that block must not be one that other sequences share
        let restore = match restore {
            Some(hash) => {
                let shared = self.bm.get_table(sid)?.blocks[0] as i64;
                let own = self.bm.allocator.alloc()?;
                self.bm.get_table_mut(sid)?.blocks[0] = own;
                Some((hash, shared, own as i64))
            }
            None => None,
        };
        let blocks = self.bm.get_table(sid)?.blocks.clone();
        let seq = self.sequences.get_mut(&sid).unwrap();
        seq.blocks = blocks;
        seq.num_computed = reused * self.cfg.block_size;
        if !seq.preempted {
            seq.cached_prompt_tokens = seq.num_computed;
        }
        self.prefix_cache_hits += u64::from(reused > 0);
        seq.state_restore = restore;
        seq.ckpt_targets.clear();
        // counted by the runtime when the restore actually happens (`note_state_restored`): an admitted checkpoint whose
        // file turns out to be gone is a full read, not a hit
        // keep the state at well placed boundaries of this prompt, for the next prompt that starts the same way: the shared start and the
        // boundary before the last user message (a chat whose last message was edited resumes there), spread ones in a very long prompt,
        // one near the end of the prompt (a branch that diverges just before the end keeps almost everything), and the end of the prompt
        if self.cfg.state_checkpoints && self.cfg.prefix_cache && cacheable && n_full > 0 {
            let shared_blocks = (seq.sampling.share_prefix_tokens / self.cfg.block_size).min(n_full);
            let boundary_blocks = (seq.sampling.boundary_prefix_tokens / self.cfg.block_size).min(n_full);
            let mut wanted: Vec<usize> = vec![shared_blocks, boundary_blocks, n_full];
            // In a prompt longer than one chunk, two more kinds of boundaries are worth keeping, and in a shorter prompt neither is: it
            // fits in one chunk already, so a target inside it would only split that chunk for a checkpoint nothing can branch from
            // before the end checkpoint.
            let chunk_blocks = self.cfg.max_num_batched_tokens.div_ceil(self.cfg.block_size).max(1);
            if n_full > chunk_blocks {
                // the first block boundary inside one chunk of the end of the prompt (the Strata prompt-cache-tail rule): the last full
                // block minus the blocks of one chunk, so a branch that diverges in the last chunk resumes one chunk before the end
                wanted.push(n_full - chunk_blocks);
                // spread: checkpoints at the last blocks of the 1/2, 1/4, 3/4, 1/8, 3/8, 5/8 and 7/8 fractions, so that a branch anywhere
                // reuses most of the prompt instead of falling back to the shared start. Whole blocks only.
                if n_full >= 8 {
                    for (num, den) in [(1usize, 2usize), (1, 4), (3, 4), (1, 8), (3, 8), (5, 8), (7, 8)] {
                        wanted.push((n_full * num / den).max(1));
                    }
                }
            }
            wanted.sort_unstable();
            wanted.dedup();
            for blocks in wanted {
                let boundary = blocks * self.cfg.block_size;
                if blocks > 0
                    && seq.num_computed < boundary
                    && !self.ckpt_index.contains_key(&hashes[blocks - 1])
                    && !self.ckpt_disk.contains_key(&hashes[blocks - 1])
                    && seq.ckpt_targets.last().is_none_or(|(b, _)| *b < boundary)
                {
                    seq.ckpt_targets.push((boundary, hashes[blocks - 1]));
                }
            }
        }
        seq.block_hashes = hashes
            .iter()
            .take(reused)
            .map(|h| Some(*h))
            .chain(std::iter::repeat_n(
                None,
                self.bm.get_table(sid)?.blocks.len().saturating_sub(reused),
            ))
            .collect();
        seq.last_inserted_full_blocks = reused;
        Ok(true)
    }
    /// Scheduling key: the sequence with the smaller key goes first.
    fn key(&self, sid: i64) -> (i32, u64) {
        match self.cfg.policy {
            SchedulingPolicy::Fcfs => (0, self.sequences.get(&sid).map_or(u64::MAX, |s| s.arrival)),
            SchedulingPolicy::Priority => self.sequences.get(&sid).map_or((i32::MAX, u64::MAX), |s| (s.priority(), s.arrival)),
        }
    }
    /// Running sequences in scheduling order (arrival order under FCFS).
    fn ordered_running(&self) -> Vec<i64> {
        let mut ids = self.running.clone();
        if self.cfg.policy == SchedulingPolicy::Priority {
            ids.sort_by_key(|sid| self.key(*sid));
        }
        ids
    }
    /// Whether the request asked for a slot (`id_slot`) that another request runs on. It waits for that one, as in llama.cpp,
    /// and the requests behind it go first.
    fn waits_for_its_slot(&self, sid: i64) -> bool {
        self.sequences.get(&sid).and_then(|s| s.sampling.slot_hint).is_some_and(|slot| self.slots_in_use.contains(&slot))
    }

    fn pick_waiting(&self) -> Option<i64> {
        match self.cfg.policy {
            SchedulingPolicy::Fcfs => self.waiting.iter().copied().find(|sid| !self.waits_for_its_slot(*sid)),
            SchedulingPolicy::Priority => {
                self.waiting.iter().copied().filter(|sid| !self.waits_for_its_slot(*sid)).min_by_key(|sid| self.key(*sid))
            }
        }
    }
    /// The sequence to preempt for `needy`: the last arrival under FCFS, the worst-priority newest sequence otherwise.
    fn preemption_victim(&self, needy: i64) -> i64 {
        match self.cfg.policy {
            SchedulingPolicy::Fcfs => *self.running.last().unwrap(),
            SchedulingPolicy::Priority => self
                .running
                .iter()
                .copied()
                .filter(|sid| *sid != needy)
                .max_by_key(|sid| self.key(*sid))
                .unwrap_or(needy),
        }
    }
    /// The slot the next admitted sequence gets: its `id_slot` hint when that slot is free, otherwise the least recently
    /// used slot that is free (llama.cpp picks an empty, then the least recently used, free slot; a busy hinted slot
    /// defers the task there, here the request waits behind the running one instead of sharing its slot).
    /// `None` when every slot is busy.
    fn free_slot_for(&self, sid: i64) -> Option<usize> {
        let total = self.cfg.max_num_seqs.max(1);
        let hint = self.sequences.get(&sid).and_then(|s| s.sampling.slot_hint).filter(|h| *h < total);
        if let Some(h) = hint {
            if !self.slots_in_use.contains(&h) {
                return Some(h);
            }
        }
        (0..total)
            .filter(|slot| !self.slots_in_use.contains(slot))
            .min_by_key(|slot| (self.slot_released.get(slot).copied().unwrap_or(0), *slot))
    }

    /// Gives the slot of `sid` back (preemption, finish, cancel): the one place that frees it.
    fn release_slot(&mut self, sid: i64) {
        let slot = self.sequences.get_mut(&sid).and_then(|seq| seq.assigned_slot.take());
        if let Some(seq) = self.sequences.get_mut(&sid) {
            seq.state_restore = None;
        }
        if let Some(slot) = slot {
            let still_used = self.sequences.values().any(|s| s.assigned_slot == Some(slot));
            if !still_used {
                self.slots_in_use.remove(&slot);
                self.slot_releases += 1;
                self.slot_released.insert(slot, self.slot_releases);
            }
        }
    }

    /// Drops a pending state restore and gives the shared first block back: the one place that settles
    /// `(hash, shared, own)` on every way out that is not the restore itself. After admission the sequence's table
    /// holds the private `own` block in place of the shared one, so the shared reference is unclaimed here.
    /// Returns `Err` only from the block allocator.
    pub fn abandon_state_restore(&mut self, sid: i64) -> Result<(), SchedulerError> {
        let shared = self.sequences.get(&sid).and_then(|s| s.state_restore).map(|(_, shared, _)| shared);
        if let Some(seq) = self.sequences.get_mut(&sid) {
            seq.state_restore = None;
        }
        if let Some(shared) = shared {
            self.bm.allocator.dec_ref(shared)?;
        }
        Ok(())
    }

    /// Choose the attention-data-parallel replica for a new sequence: most cached prefix blocks reusable on the
    /// replica, then most free blocks in its segment, then fewest running sequences there. Deterministic.
    fn place_replica(&self, _sid: i64, hashes: &[u64]) -> usize {
        let dp = self.cfg.attention_dp.max(1);
        // leading cached run per replica: walk the chain while the cached block sits in one segment
        let mut best_prefix = vec![0usize; dp];
        if let Some(pc) = &self.pc {
            let mut run_seg: Option<usize> = None;
            let mut run_len = 0usize;
            for &h in hashes {
                match pc.block_of(h) {
                    Some(bid) if bid >= 0 => {
                        let seg = self.bm.allocator.segment_of(bid as usize);
                        match run_seg {
                            Some(s) if s == seg => run_len += 1,
                            _ => {
                                if let Some(s) = run_seg {
                                    best_prefix[s] = best_prefix[s].max(run_len);
                                }
                                run_seg = Some(seg);
                                run_len = 1;
                            }
                        }
                    }
                    _ => break,
                }
            }
            if let Some(s) = run_seg {
                best_prefix[s] = best_prefix[s].max(run_len);
            }
        }
        let mut running_on = vec![0usize; dp];
        for &s in &self.running {
            running_on[self.bm.replica_of(s).min(dp - 1)] += 1;
        }
        (0..dp)
            .max_by_key(|&r| (best_prefix[r], self.bm.allocator.available_for(r), std::cmp::Reverse(running_on[r]), std::cmp::Reverse(r)))
            .unwrap_or(0)
    }

    fn admit_waiting(&mut self) -> Result<(), SchedulerError> {
        while let Some(sid) = self.pick_waiting() {
            if self.running.len() >= self.cfg.max_num_seqs {
                // all slots taken: a waiting request of better priority takes the slot of the worst running sequence
                let victim = (self.cfg.policy == SchedulingPolicy::Priority)
                    .then(|| self.preemption_victim(sid))
                    .filter(|v| self.key(*v).0 > self.key(sid).0);
                let Some(victim) = victim else { break };
                self.preempt(victim)?;
            }
            let mut ok = self.try_admit(sid)?;
            if !ok {
                let target = self.sequences[&sid].prefill_target;
                let evicted = self.evict_cache(target.div_ceil(self.cfg.block_size) + 1)?;
                if evicted > 0 {
                    ok = self.try_admit(sid)?
                }
            }
            if !ok && self.cfg.policy == SchedulingPolicy::Priority && !self.running.is_empty() {
                // the pool is full: free the blocks of a running sequence of worse priority
                let victim = self.preemption_victim(sid);
                if self.key(victim).0 > self.key(sid).0 {
                    self.preempt(victim)?;
                    ok = self.try_admit(sid)?;
                }
            }
            if !ok {
                break;
            }
            if let Some(position) = self.waiting.iter().position(|x| *x == sid) {
                self.waiting.remove(position);
            }
            // assign the slot at admission: a free hinted slot, otherwise a free one (see `free_slot_for`)
            let slot = self.free_slot_for(sid);
            let seq = self.sequences.get_mut(&sid).unwrap();
            seq.state = "running".into();
            seq.assigned_slot = slot;
            if let Some(slot) = slot {
                self.slots_in_use.insert(slot);
            }
            self.wait_times.push(seq.enqueued.elapsed().as_secs_f64());
            self.running.push(sid);
        }
        Ok(())
    }
    /// The swap traffic accumulated by `schedule` since the last call. It must be carried out (exports first) before the forward pass of the
    /// step, even when `schedule` returned no work: the freed blocks may be rewritten by that pass.
    pub fn take_swaps(&mut self) -> SwapWork {
        SwapWork {
            out: std::mem::take(&mut self.pending_swap_out),
            into: std::mem::take(&mut self.pending_swap_in),
            dropped: std::mem::take(&mut self.dropped_swaps),
        }
    }
    /// Request ids with a sequence whose deadline has passed.
    pub fn expired_requests(&self, now: std::time::Instant) -> Vec<String> {
        let mut ids: Vec<String> = self
            .sequences
            .values()
            .filter(|s| s.deadline.is_some_and(|d| d <= now) && s.state != "finished")
            .map(|s| s.req_id.clone())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }
    fn evict_cache(&mut self, need: usize) -> Result<usize, SchedulerError> {
        let Some(pc) = self.pc.as_mut() else {
            return Ok(0);
        };
        let bm = &mut self.bm;
        Ok(pc.evict_for(need, &mut |bid| {
            let i = bid as usize;
            if bm.allocator.refcounts.get(i).copied() == Some(1) {
                bm.allocator.dec_ref(bid).map_err(PrefixCacheError::from)?;
                bm.block_hashes.remove(&i);
                Ok(true)
            } else {
                Ok(false)
            }
        })?)
    }
    /// Frees up to `need` cached prefix blocks that no sequence uses; returns how many were freed.
    pub fn reclaim_cache(&mut self, need: usize) -> usize {
        self.evict_cache(need).unwrap_or(0)
    }
    /// Takes the blocks the runtime should write to the disk tier. They stay alive (the cache holds a reference), so
    /// their KV is still valid when the runtime reads it.
    pub fn take_pending_spills(&mut self) -> Vec<(u64, u64, i64, Vec<i64>)> {
        const KEEP: usize = 4096;
        if self.pending_spills.len() > KEEP {
            let drop = self.pending_spills.len() - KEEP;
            self.pending_spills.drain(..drop);
        }
        std::mem::take(&mut self.pending_spills)
    }

    /// Keeps the cached blocks of the start of `tokens` out of eviction (the chain as `try_admit` looks it up, from `seed ^ salt`), or
    /// lets them go again. Returns how many blocks of the chain the cache holds and that were pinned (or unpinned): the chain stops at the
    /// first block the cache does not hold. Pinned blocks are not free memory: a pool that is pinned full makes new requests wait.
    pub fn pin_prompt(&mut self, tokens: &[i64], namespace: u64, pin: bool) -> (usize, bool) {
        let size = self.cfg.block_size;
        let limit = self.pin_limit_blocks();
        let Some(pc) = self.pc.as_mut() else { return (0, false) };
        let mut prev = prefix_seed() ^ namespace;
        let mut done = 0;
        for b in 0..tokens.len() / size {
            prev = PrefixCache::hash_chain(prev, &tokens[b * size..(b + 1) * size]);
            if pin && !pc.is_pinned(prev) && pc.pinned_len() >= limit {
                return (done, true);
            }
            let changed = if pin { pc.pin(prev) } else { pc.unpin(prev) };
            if !changed && !(pin && pc.is_pinned(prev)) {
                break;
            }
            done += 1;
        }
        (done, false)
    }

    /// How many blocks may be pinned: `pin_max_percent` of the pool (the null block does not count).
    pub fn pin_limit_blocks(&self) -> usize {
        self.bm.allocator.num_blocks.saturating_sub(1) * self.cfg.pin_max_percent.min(100) / 100
    }

    /// The last pinned block of every pinned chain (saved across a restart).
    pub fn pinned_heads(&self) -> Vec<u64> {
        self.pc.as_ref().map_or_else(Vec::new, PrefixCache::pinned_heads)
    }

    /// Pins the block with this hash and the way to the root, within `limit` pinned blocks. Returns how many were pinned newly.
    pub fn pin_chain_of(&mut self, head: u64, limit: usize) -> usize {
        self.pc.as_mut().map_or(0, |pc| pc.pin_to_root(head, limit))
    }

    /// How many blocks of the pool are pinned.
    pub fn pinned_blocks(&self) -> usize {
        self.pc.as_ref().map_or(0, PrefixCache::pinned_len)
    }

    /// A free block, for a block that is read back from the disk tier.
    pub fn alloc_free_block(&mut self) -> Result<i64, SchedulerError> {
        Ok(self.bm.allocator.alloc()? as i64)
    }

    /// Gives a block back that was allocated for a disk import and then not used.
    pub fn free_block(&mut self, bid: i64) {
        let _ = self.bm.allocator.dec_ref(bid);
    }

    /// The chain of the full blocks of `tokens` as the cache registers them (the registered chain starts from 0), with the block that holds
    /// each one when it is cached: `(chain hash, tokens of the block, block)`.
    pub fn cached_prompt_chain(&self, tokens: &[i64]) -> Vec<(u64, Vec<i64>, Option<i64>)> {
        let size = self.cfg.block_size;
        let mut prev = 0u64;
        (0..tokens.len() / size)
            .map(|b| {
                let seg = tokens[b * size..(b + 1) * size].to_vec();
                prev = PrefixCache::hash_chain(prev, &seg);
                (prev, seg, self.pc.as_ref().and_then(|pc| pc.block_of(prev)))
            })
            .collect()
    }

    /// The block a chain hash points at in the prefix cache.
    pub fn prefix_block_of(&self, hash: u64) -> Option<i64> {
        self.pc.as_ref().and_then(|pc| pc.block_of(hash))
    }

    /// Registers a chain whose blocks hold their KV already (the radix path from the root; blocks that are in the tree stay as they are).
    /// Unlike `register_prefix_chain` it also accepts a chain that starts with cached blocks. `false`: the prefix cache is off.
    pub fn extend_prefix_chain(&mut self, chain: &[(u64, Vec<i64>, i64)]) -> Result<bool, SchedulerError> {
        let Some(pc) = self.pc.as_mut() else {
            return Ok(false);
        };
        let entries: Vec<PrefixEntry> = chain
            .iter()
            .map(|(hash, tokens, block)| PrefixEntry { chain_hash: *hash, block_id: *block, tokens: tokens.clone() })
            .collect();
        let bm = &mut self.bm;
        let cell = std::cell::RefCell::new(&mut *bm);
        let mut claim = |bid: i64| cell.borrow_mut().allocator.inc_ref(bid).map_err(PrefixCacheError::from);
        let mut release = |bid: i64| cell.borrow_mut().allocator.dec_ref(bid).map_err(PrefixCacheError::from);
        pc.insert_path_from(prefix_seed(), &entries, &mut claim, &mut release)?;
        Ok(true)
    }

    pub fn has_prefix_hash(&self, hash: u64) -> bool {
        self.pc.as_ref().is_some_and(|pc| pc.contains(hash))
    }

    /// Registers a whole chain at once: the radix tree needs the path from its root, not single blocks side by side.
    pub fn register_prefix_chain(&mut self, chain: &[(u64, Vec<i64>, i64)]) -> Result<bool, SchedulerError> {
        let Some(pc) = self.pc.as_mut() else {
            return Ok(false);
        };
        if chain.is_empty() || pc.contains(chain[0].0) {
            return Ok(false);
        }
        let entries: Vec<PrefixEntry> = chain
            .iter()
            .map(|(hash, tokens, block)| PrefixEntry {
                chain_hash: *hash,
                block_id: *block,
                tokens: tokens.clone(),
            })
            .collect();
        let bm = &mut self.bm;
        let cell = std::cell::RefCell::new(&mut *bm);
        let mut claim = |bid: i64| {
            cell.borrow_mut()
                .allocator
                .inc_ref(bid)
                .map_err(PrefixCacheError::from)
        };
        let mut release = |bid: i64| {
            cell.borrow_mut()
                .allocator
                .dec_ref(bid)
                .map_err(PrefixCacheError::from)
        };
        pc.insert_path_from(prefix_seed(), &entries, &mut claim, &mut release)?;
        Ok(true)
    }

    /// Registers a block that already holds imported KV under `hash`. The parent has to be in the cache (or be `0`),
    /// otherwise the chain would claim a prefix it does not have.
    pub fn register_prefix_block(
        &mut self,
        hash: u64,
        parent: u64,
        tokens: Vec<i64>,
        block: i64,
    ) -> Result<bool, SchedulerError> {
        if parent != 0 && !self.has_prefix_hash(parent) {
            return Ok(false);
        }
        let Some(pc) = self.pc.as_mut() else {
            return Ok(false);
        };
        if pc.contains(hash) {
            return Ok(false);
        }
        let bm = &mut self.bm;
        let cell = std::cell::RefCell::new(&mut *bm);
        let mut claim = |bid: i64| {
            cell.borrow_mut()
                .allocator
                .inc_ref(bid)
                .map_err(PrefixCacheError::from)
        };
        let mut release = |bid: i64| {
            cell.borrow_mut()
                .allocator
                .dec_ref(bid)
                .map_err(PrefixCacheError::from)
        };
        pc.insert(hash, block, tokens, &mut claim, &mut release)?;
        Ok(true)
    }

    /// Empties the prefix cache and gives the blocks back to the allocator. Returns how many entries were dropped.
    pub fn clear_prefix_cache(&mut self) -> Result<usize, SchedulerError> {
        self.ckpt_index.clear();
        self.ckpt_disk.clear();
        let Some(pc) = self.pc.as_mut() else {
            return Ok(0);
        };
        let before = pc.len();
        let bm = &mut self.bm;
        pc.clear(&mut |bid| {
            let i = bid as usize;
            if bm.allocator.refcounts.get(i).copied() == Some(1) {
                bm.allocator.dec_ref(bid).map_err(PrefixCacheError::from)?;
                bm.block_hashes.remove(&i);
            }
            Ok(())
        })?;
        Ok(before)
    }

    fn preempt(&mut self, sid: i64) -> Result<(), SchedulerError> {
        // a preemption between admission and the state restore gives the shared block back here, not later
        self.abandon_state_restore(sid)?;
        self.release_slot(sid);
        let seq = self.sequences.get_mut(&sid).unwrap();
        seq.preempted = true;
        self.preemptions += 1;
        // swap preemption keeps KV in host memory for this sequence alone: safe for media too
        // (the blocks are never shared); recompute preemption drops them and re-admits below
        if self.cfg.preemption == "swap" && seq.num_computed > 0 {
            let blocks = self.bm.get_table(sid)?.blocks.clone();
            if !blocks.is_empty() && self.swap_used + blocks.len() <= self.cfg.swap_blocks {
                // keep the progress: the data leaves with the owner's export, the blocks are freed for others
                self.swap_used += blocks.len();
                seq.swapped_blocks = blocks.len();
                self.pending_swap_out.push((sid, blocks));
                self.bm.drop_table(sid)?;
                seq.blocks.clear();
                seq.block_hashes.clear();
                seq.last_inserted_full_blocks = 0;
                self.next_offset.remove(&sid);
                seq.state = "waiting".into();
                if let Some(i) = self.running.iter().position(|x| *x == sid) {
                    self.running.remove(i);
                }
                self.waiting.push_front(sid);
                return Ok(());
            }
        }
        self.bm.drop_table(sid)?;
        seq.blocks.clear();
        seq.block_hashes.clear();
        seq.last_inserted_full_blocks = 0;
        seq.num_computed = 0;
        seq.prefill_target = seq.num_tokens();
        self.next_offset.remove(&sid);
        seq.state = "waiting".into();
        if let Some(i) = self.running.iter().position(|x| *x == sid) {
            self.running.remove(i);
        }
        self.waiting.push_front(sid);
        Ok(())
    }
    pub fn commit_chunk(&mut self, sid: i64, n: usize) -> Result<(), SchedulerError> {
        let seq = self.sequences.get_mut(&sid).unwrap();
        seq.num_computed += n;
        let nt = seq.num_tokens();
        let table = self.bm.get_table_mut(sid)?;
        table.num_tokens = table.num_tokens.max(nt as i64);
        seq.blocks = table.blocks.clone();
        // a boundary that a chunk went past (a preempted sequence started again) is dropped: its state cannot be copied any more
        while let Some(&(boundary, hash)) = seq.ckpt_targets.first() {
            if seq.num_computed < boundary {
                break;
            }
            seq.ckpt_targets.remove(0);
            if seq.num_computed == boundary {
                self.ckpt_wanted.push((sid, hash, boundary));
            }
        }
        self.insert_full_blocks(sid)
    }
    /// State checkpoints to copy out now (sequence, chain hash, tokens); the runtime calls this right after `commit_chunk`.
    pub fn take_ckpt_wanted(&mut self) -> Vec<(i64, u64, usize)> {
        std::mem::take(&mut self.ckpt_wanted)
    }
    /// The runtime holds a checkpoint now.
    pub fn note_checkpoint(&mut self, hash: u64, tokens: usize) {
        self.ckpt_index.insert(hash, tokens);
    }

    /// Restarts a sequence whose state restore cannot be carried out (its checkpoint file is gone or broken) as a full read:
    /// shared blocks are given back, the progress counters go to zero and the sequence waits for re-admission, where admission
    /// will simply not find the checkpoint any more. Returns `Err` only for scheduler-internal failures.
    pub fn reset_sequence_full_read(&mut self, sid: i64) -> Result<(), SchedulerError> {
        // the shared first block is not in the table (admission replaced it by the private copy): give it back
        // through the one place that settles a pending restore, before the table is dropped
        self.abandon_state_restore(sid)?;
        self.release_slot(sid);
        // drop the table (shared claimed blocks return to the cache's reference count through drop_table's path)
        self.bm.drop_table(sid)?;
        let seq = self.sequences.get_mut(&sid).unwrap();
        seq.state_restore = None;
        seq.num_computed = 0;
        seq.cached_prompt_tokens = 0;
        seq.blocks.clear();
        seq.block_hashes.clear();
        seq.last_inserted_full_blocks = 0;
        seq.ckpt_targets.clear();
        seq.preempted = true;
        seq.state = "waiting".into();
        seq.prefill_target = seq.num_tokens();
        self.next_offset.remove(&sid);
        if let Some(i) = self.running.iter().position(|x| *x == sid) {
            self.running.remove(i);
        }
        if !self.waiting.contains(&sid) {
            self.waiting.push_front(sid);
        }
        Ok(())
    }

    /// The runtime restored a checkpoint of `tokens` tokens for this sequence: count the hit and the tokens not read again.
    pub fn note_state_restored(&mut self, tokens: usize) {
        self.state_cache_hits += 1;
        self.state_cache_tokens += tokens as u64;
    }

    /// The runtime dropped a checkpoint from RAM (its disk copy, if any, stays and keeps its index entry).
    pub fn forget_checkpoint(&mut self, hash: u64) {
        self.ckpt_index.remove(&hash);
    }
    /// The runtime holds a checkpoint on the disk tier now.
    pub fn note_checkpoint_on_disk(&mut self, hash: u64, tokens: usize) {
        self.ckpt_disk.insert(hash, tokens);
    }
    /// The runtime dropped a checkpoint from the disk tier.
    pub fn forget_checkpoint_on_disk(&mut self, hash: u64) {
        self.ckpt_disk.remove(&hash);
        self.ckpt_index.remove(&hash);
    }
    /// Registers the checkpoints a fresh runtime found on the disk tier (chain hash -> tokens), so its first prompts can restore
    /// them. Only entries whose KV blocks are also coming back (the warm-up registered them) are usable; admission checks that.
    pub fn note_disk_checkpoints(&mut self, entries: &[(u64, usize)]) {
        for &(hash, tokens) in entries {
            self.ckpt_disk.insert(hash, tokens);
        }
    }
    pub fn commit_decode(&mut self, sid: i64) -> Result<(), SchedulerError> {
        let nt = self.sequences[&sid].num_tokens();
        {
            let seq = self.sequences.get_mut(&sid).unwrap();
            seq.num_computed = nt - 1;
            seq.blocks = self.bm.get_table(sid)?.blocks.clone();
        }
        self.bm.get_table_mut(sid)?.num_tokens = nt as i64;
        // A block that has just become full holds what the model generated: register it, so the next turn of a conversation (the same
        // prompt, this answer, a new question) finds the answer in the cache instead of computing it again. Only when a block was
        // completed by this token: the registration walks the whole chain of the sequence.
        if (nt - 1).is_multiple_of(self.cfg.block_size) && nt > 1 {
            self.insert_full_blocks(sid)?;
        }
        self.ngram_upto(sid);
        Ok(())
    }
    /// Jump-forward: `forced` tokens were appended behind the token just sampled. Neither has a KV entry yet, so the sequence goes
    /// back to prefill for them: the next step computes all of them in one chunk and returns the logits of the last one.
    pub fn begin_jump(&mut self, sid: i64, forced: usize) -> Result<(), SchedulerError> {
        self.bm.ensure_blocks(sid, forced as i64)?;
        let blocks = self.bm.get_table(sid)?.blocks.clone();
        let seq = self.sequences.get_mut(&sid).ok_or_else(|| SchedulerError::Value(format!("unknown sequence {sid}")))?;
        seq.blocks = blocks;
        seq.prefill_target = seq.num_tokens();
        self.next_offset.remove(&sid);
        Ok(())
    }
    pub fn commit_verify(&mut self, sid: i64) -> Result<(), SchedulerError> {
        let nt = self.sequences[&sid].num_tokens();
        {
            let seq = self.sequences.get_mut(&sid).unwrap();
            seq.num_computed = nt - 1;
        }
        self.bm.get_table_mut(sid)?.num_tokens = nt as i64;
        self.trim_blocks(sid)?;
        self.sequences.get_mut(&sid).unwrap().blocks = self.bm.get_table(sid)?.blocks.clone();
        self.insert_full_blocks(sid)?;
        self.ngram_upto(sid);
        Ok(())
    }
    pub fn insert_full_blocks(&mut self, sid: i64) -> Result<(), SchedulerError> {
        if self.pc.is_none() || !self.cfg.prefix_cache || !self.sequences[&sid].cacheable() {
            return Ok(());
        }
        let table_len = self.bm.get_table(sid)?.blocks.len();
        let (full, start) = {
            let s = &self.sequences[&sid];
            // Full blocks: computed so far, in the table, and present as whole blocks in
            // the token list. Nothing beyond the token list is ever inserted (a chunk
            // cannot have computed tokens past the end of the prompt in a real run).
            let computed = (s.num_computed / self.cfg.block_size).min(table_len);
            let present = s.tokens.len() / self.cfg.block_size;
            let full = computed.min(present);
            let mut start = s.last_inserted_full_blocks.min(full);
            while start > 0 && s.block_hashes.get(start - 1).copied().flatten().is_none() {
                start -= 1;
            }
            (full, start)
        };
        if start >= full {
            return Ok(());
        }
        let tokens = self.sequences[&sid].tokens.clone();
        // the chain starts where the lookup in `try_admit` starts: the seed and the salt at
        // the root, one item hash mixed into the first block that holds its placeholders
        let (root, salt, first_media) = {
            let seq = &self.sequences[&sid];
            (prefix_seed() ^ seq.prefix_salt, seq.prefix_salt, seq.first_media_pos())
        };
        let items = self.sequences[&sid].media_item_hashes.clone();
        let expected = chain_hashes(&tokens, full, self.cfg.block_size, root, &items);
        let table = self.bm.get_table(sid)?;
        let mut entries = Vec::with_capacity(full);
        {
            let seq = self.sequences.get_mut(&sid).unwrap();
            if seq.block_hashes.len() < table.blocks.len() {
                seq.block_hashes.resize(table.blocks.len(), None)
            }
            for b in 0..full {
                let seg = tokens[b * self.cfg.block_size..(b + 1) * self.cfg.block_size].to_vec();
                let h = expected[b];
                seq.block_hashes[b] = Some(h);
                entries.push(PrefixEntry {
                    chain_hash: h,
                    block_id: table.blocks[b] as i64,
                    tokens: seg,
                });
            }
        }
        let inserted = entries.len();
        if inserted > start {
            let (pc, bm) = (&mut self.pc, &mut self.bm);
            let cell = std::cell::RefCell::new(&mut *bm);
            let mut claim = |bid| {
                cell.borrow_mut()
                    .allocator
                    .inc_ref(bid)
                    .map_err(PrefixCacheError::from)
            };
            let mut release = |bid| {
                cell.borrow_mut()
                    .allocator
                    .dec_ref(bid)
                    .map_err(PrefixCacheError::from)
            };
            // Register in runs: a run that holds a picture starts at its mixed parent
            // (chain_hashes mixes the item hash into that parent), but its nodes sit under
            // the previous block like every other block, so the walk starts at that node
            // (insert_path_at) while the hash recomputation starts at the mixed value.
            let mut run_start = 0usize;
            let mut run_parent = root;
            let mut run_node: Option<u64> = None;
            for b in 0..inserted {
                let mixed_here: Vec<u64> = items
                    .iter()
                    .filter(|(pos, _)| *pos >= b * self.cfg.block_size && *pos < (b + 1) * self.cfg.block_size)
                    .map(|(_, hash)| *hash)
                    .collect();
                if !mixed_here.is_empty() && b > run_start {
                    pc.as_mut().unwrap().insert_path_at(run_node, run_parent, &entries[run_start..b], &mut claim, &mut release)?;
                    run_start = b;
                    let mut mixed = entries[b - 1].chain_hash;
                    for hash in &mixed_here {
                        mixed = mix_media(mixed, *hash);
                    }
                    run_parent = mixed;
                    run_node = Some(entries[b - 1].chain_hash);
                } else if !mixed_here.is_empty() {
                    let mut mixed = run_parent;
                    for hash in &mixed_here {
                        mixed = mix_media(mixed, *hash);
                    }
                    run_parent = mixed;
                }
            }
            pc.as_mut().unwrap().insert_path_at(run_node, run_parent, &entries[run_start..], &mut claim, &mut release)?;
            // (own hash, parent hash, block, tokens) — the parent is what makes a chain rebuildable later. Only the blocks of requests
            // without a `cache_salt` go to the disk tier: the salt of a request is not known when the server starts again. A block that
            // holds a placeholder token does not go there either: its tokens alone do not say which picture it holds, so the disk chain
            // stops before the first picture. Blocks before it are plain text and may go.
            if salt == 0 {
                let disk_blocks = (first_media / self.cfg.block_size.max(1)).min(inserted);
                if disk_blocks > start {
                    let mut parent = if start > 0 {
                        entries[start - 1].chain_hash
                    } else {
                        prefix_seed()
                    };
                    for entry in &entries[start..disk_blocks] {
                        self.pending_spills.push((entry.chain_hash, parent, entry.block_id, entry.tokens.clone()));
                        parent = entry.chain_hash;
                    }
                }
            }
            self.sequences.get_mut(&sid).unwrap().last_inserted_full_blocks = inserted;
        }
        Ok(())
    }
    pub fn finish(&mut self, sid: i64) {
        // a sequence that leaves with a restore still pending (cancelled, timed out) gives the shared block back here
        if self.sequences.get(&sid).is_some_and(|s| s.state_restore.is_some()) {
            let _ = self.abandon_state_restore(sid);
        }
        self.release_slot(sid);
        if let Some(s) = self.sequences.get_mut(&sid) {
            s.state = "finished".into()
        }
        self.waiting.retain(|x| *x != sid);
        self.running.retain(|x| *x != sid);
        self.next_offset.remove(&sid);
    }
    pub fn release(&mut self, sid: i64) -> Result<(), SchedulerError> {
        self.bm.drop_table(sid)?;
        self.sequences.get_mut(&sid).unwrap().blocks.clear();
        self.finish(sid);
        Ok(())
    }
    pub fn free_request(&mut self, rid: &str) -> Result<(), SchedulerError> {
        let Some(ids) = self.requests.remove(rid) else {
            return Ok(());
        };
        for sid in ids {
            if self.bm.tables.contains_key(&sid) {
                self.release(sid)?
            } else {
                // never admitted (still queued): take it out of the queues, or the next step finds an id without a sequence
                self.finish(sid);
            }
            if let Some(seq) = self.sequences.get_mut(&sid) {
                if seq.swapped_blocks > 0 {
                    self.swap_used = self.swap_used.saturating_sub(seq.swapped_blocks);
                    seq.swapped_blocks = 0;
                    self.dropped_swaps.push(sid);
                }
            }
            self.waiting.retain(|x| *x != sid);
        }
        Ok(())
    }
    fn trim_blocks(&mut self, sid: i64) -> Result<(), SchedulerError> {
        let keep = (self.sequences[&sid].num_tokens().saturating_sub(1)) / self.cfg.block_size + 1;
        let extra = {
            let table = self.bm.get_table(sid)?;
            if table.blocks.len() <= keep {
                return Ok(());
            }
            table.blocks[keep..].to_vec()
        };
        for bid in &extra {
            self.bm.block_hashes.remove(bid);
            self.bm.allocator.dec_ref(*bid as i64)?;
        }
        self.bm.get_table_mut(sid)?.blocks.truncate(keep);
        let n = self.bm.get_table(sid)?.blocks.len();
        let seq = self.sequences.get_mut(&sid).unwrap();
        if seq.block_hashes.len() > n {
            seq.block_hashes.truncate(n);
        }
        seq.last_inserted_full_blocks = seq.last_inserted_full_blocks.min(n);
        Ok(())
    }
    fn lookup_draft(&mut self, sid: i64) -> Option<Vec<i64>> {
        let mut k = self.cfg.speculative_lookup;
        if self.cfg.speculative_adaptive {
            k = k.min(self.sequences[&sid].adaptive.length());
        }
        let wmax = self.cfg.speculative_window;
        let (tokens, index_init) = {
            let s = &self.sequences[&sid];
            (s.tokens.clone(), s.ngram_index.is_some())
        };
        let n = tokens.len();
        if n < 2 {
            return None;
        }
        if !index_init {
            let s = self.sequences.get_mut(&sid).unwrap();
            s.ngram_index = Some(HashMap::new());
            s.ngram_upto = 0;
        }
        self.ngram_upto(sid);
        let s = &self.sequences[&sid];
        let idx = s.ngram_index.as_ref()?;
        let mut best: Option<Vec<i64>> = None;
        for w in (1..=wmax.min(n - 1)).rev() {
            if let Some(positions) = idx.get(&tokens[n - w..n]) {
                for pos in positions {
                    if *pos >= n - 1 {
                        continue;
                    }
                    let draft = tokens[pos + 1..(pos + 1 + k).min(n)].to_vec();
                    if !draft.is_empty() && best.as_ref().is_none_or(|b| draft.len() > b.len()) {
                        best = Some(draft)
                    }
                    break;
                }
                if best.as_ref().is_some_and(|b| b.len() >= k) {
                    break;
                }
            }
        }
        best
    }
    fn ngram_upto(&mut self, sid: i64) {
        let s = &self.sequences[&sid];
        if s.ngram_index.is_none() {
            return;
        }
        let (tokens, upto) = (s.tokens.clone(), s.ngram_upto);
        let wm = self.cfg.speculative_window;
        let s = self.sequences.get_mut(&sid).unwrap();
        let idx = s.ngram_index.as_mut().unwrap();
        for i in upto..tokens.len() {
            for w in 1..=wm.min(i + 1) {
                idx.entry(tokens[i + 1 - w..=i].to_vec())
                    .or_default()
                    .push(i)
            }
        }
        s.ngram_upto = tokens.len();
    }
}

/// Mixes one media item hash into a chain value, away from every plain text chain value.
fn mix_media(prev: u64, item_hash: u64) -> u64 {
    // FNV-1a over a marker and the item hash, then one hash_chain step over a marker
    // token: the result is `hash_chain(mixed, [0])` for the mixed parent, so a block that
    // holds a placeholder can be registered with the plain radix walk from `mixed`, and
    // the chain hashes of `chain_hashes` are exactly what `insert_path_from` recomputes
    // when the mixed value is threaded through as the parent.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in b"media-v1".iter().chain(item_hash.to_le_bytes().iter()) {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // One hash_chain step over a marker token from the mixed value: the block hash that
    // holds the picture is then `hash_chain(chain_hashes(parent), tokens)` exactly, which
    // is what the radix insert recomputes from the parent hash.
    PrefixCache::hash_chain(prev ^ hash, &[i64::MIN])
}

/// The chain hashes of the first `full` blocks of `tokens`, from `root` (the seed and the
/// request salt). The hash of each media item is mixed into the parent of the first block
/// that holds one of its placeholder tokens (`items`: prompt index of the first placeholder
/// token, item hash; sorted by index): blocks before it keep the plain text chain, so a chat
/// that adds a second picture reuses everything before it, a text start is shared with text
/// prompts, and two different pictures of the same size share only what stands before the
/// first of them.
pub fn chain_hashes(tokens: &[i64], full: usize, block_size: usize, root: u64, items: &[(usize, u64)]) -> Vec<u64> {
    let size = block_size.max(1);
    let mut hashes = Vec::with_capacity(full);
    let mut prev = root;
    let mut at = 0usize;
    for b in 0..full {
        while at < items.len() && items[at].0 < (b + 1) * size {
            prev = mix_media(prev, items[at].1);
            at += 1;
        }
        prev = PrefixCache::hash_chain(prev, &tokens[b * size..(b + 1) * size]);
        hashes.push(prev);
    }
    hashes
}

/// The seed every prefix chain starts from. `FLLM_PREFIX_SALT` separates the block identities of two deployments, so a
/// tenant running its own server never reuses another tenant's KV blocks even when the prompt is identical.
pub fn prefix_seed() -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SEED.get_or_init(|| seed_of(std::env::var("FLLM_PREFIX_SALT").unwrap_or_default().trim()))
}

/// FNV-1a over the salt; an empty salt keeps the historical seed of `0`, so a single-user setup is unchanged.
fn seed_of(namespace: &str) -> u64 {
    if namespace.is_empty() {
        return 0;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in namespace.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod salt_tests {
    use super::*;

    #[test]
    fn a_salt_separates_block_identities() {
        assert_eq!(seed_of(""), 0, "without a salt nothing changes");
        assert_ne!(seed_of("tenant-a"), 0);
        assert_ne!(seed_of("tenant-a"), seed_of("tenant-b"), "two tenants must not share blocks");
        assert_eq!(seed_of("tenant-a"), seed_of("tenant-a"), "the same salt is stable across restarts");
        let tokens = [1i64, 2, 3];
        let a = PrefixCache::hash_chain(seed_of("tenant-a"), &tokens);
        let b = PrefixCache::hash_chain(seed_of("tenant-b"), &tokens);
        assert_ne!(a, b, "the chains of two tenants can never meet");
    }
}

#[cfg(test)]
mod shared_prompt_tests {
    use super::*;
    #[test]
    fn precomputed_follower_reuses_table_without_prefill() {
        let cfg = SchedulerConfig {
            block_size: 4,
            max_num_seqs: 2,
            max_num_batched_tokens: 8,
            prefix_cache: true,
            preemption: "recompute".into(),
            ..SchedulerConfig::default()
        };
        let mut scheduler = Scheduler::new(cfg, BlockManager::new(8, 4).unwrap(), None, 32);
        let mut sequence = Sequence::new(2, "group".into(), vec![1, 2, 3], 2, 0.0);
        sequence.num_computed = 3;
        sequence.choice_index = 1;
        scheduler.bm.new_table(2).unwrap();
        let block = scheduler.bm.append_block(2).unwrap();
        scheduler.bm.get_table_mut(2).unwrap().num_tokens = 3;
        scheduler.add_request("group".into(), vec![sequence]);
        let step = scheduler.schedule().unwrap().unwrap();
        assert!(step.prefill.is_empty());
        assert_eq!(step.decode, vec![2]);
        assert_eq!(scheduler.bm.get_table(2).unwrap().blocks, vec![block]);
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    use crate::sampling::SamplingParams;

    fn scheduler(cfg: SchedulerConfig, blocks: i64) -> Scheduler {
        Scheduler::new(cfg, BlockManager::new(blocks, 4).unwrap(), None, 256)
    }
    fn request(s: &mut Scheduler, id: i64, prompt: usize, priority: i32) {
        let sampling = SamplingParams { priority, ..Default::default() };
        let seq = Sequence::new_with_sampling(id, format!("r{id}"), (0..prompt as i64).collect(), 8, sampling);
        s.add_request(format!("r{id}"), vec![seq]);
    }
    fn cfg() -> SchedulerConfig {
        SchedulerConfig { block_size: 4, max_num_seqs: 2, max_num_batched_tokens: 16, prefix_cache: false, ..SchedulerConfig::default() }
    }

    #[test]
    fn fcfs_serves_in_arrival_order_and_priority_serves_the_smaller_value_first() {
        let mut s = scheduler(cfg(), 64);
        request(&mut s, 1, 4, 5);
        request(&mut s, 2, 4, 1);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![1, 2]);
        let mut s = scheduler(SchedulerConfig { max_num_seqs: 1, policy: SchedulingPolicy::Priority, ..cfg() }, 64);
        request(&mut s, 1, 4, 5);
        request(&mut s, 2, 4, 1);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![2], "the smaller priority value runs first");
    }

    #[test]
    fn a_better_priority_request_preempts_the_worst_running_sequence() {
        let mut s = scheduler(SchedulerConfig { max_num_seqs: 1, policy: SchedulingPolicy::Priority, ..cfg() }, 64);
        request(&mut s, 1, 4, 5);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![1]);
        request(&mut s, 2, 4, 0);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![2]);
        assert!(s.waiting.contains(&1));
        assert_eq!(s.preemptions, 1);
        assert_eq!(s.sequences[&1].num_computed, 0, "recompute preemption drops the progress");
        // an equal or worse priority never preempts
        request(&mut s, 3, 4, 0);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![2]);
        assert_eq!(s.preemptions, 1);
    }

    #[test]
    fn fcfs_never_preempts_for_a_waiting_request() {
        let mut s = scheduler(SchedulerConfig { max_num_seqs: 1, ..cfg() }, 64);
        request(&mut s, 1, 4, 9);
        s.schedule().unwrap();
        request(&mut s, 2, 4, -9);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![1]);
        assert_eq!(s.preemptions, 0);
    }

    #[test]
    fn a_full_pool_admits_by_priority_through_preemption() {
        // 4 blocks of 4 tokens: one 12-token prompt (3 blocks + 1) fills the pool
        let mut s = scheduler(SchedulerConfig { max_num_seqs: 4, policy: SchedulingPolicy::Priority, ..cfg() }, 4);
        request(&mut s, 1, 12, 5);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![1]);
        request(&mut s, 2, 12, 0);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![2]);
        assert_eq!(s.preemptions, 1);
    }

    #[test]
    fn the_watermark_keeps_blocks_free_for_running_sequences() {
        let mut s = scheduler(SchedulerConfig { max_num_seqs: 4, watermark_blocks: 3, ..cfg() }, 8);
        request(&mut s, 1, 8, 0); // 3 blocks
        s.schedule().unwrap();
        request(&mut s, 2, 8, 0); // needs 3 + watermark 3 > 5 free
        s.schedule().unwrap();
        assert_eq!(s.running, vec![1]);
        assert_eq!(s.waiting.len(), 1);
        // with nothing running the watermark does not block admission
        let mut s = scheduler(SchedulerConfig { watermark_blocks: 100, ..cfg() }, 8);
        request(&mut s, 1, 8, 0);
        s.schedule().unwrap();
        assert_eq!(s.running, vec![1]);
    }

    #[test]
    fn decode_first_leaves_budget_for_running_decoders() {
        let base = SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 8, ..cfg() };
        for (decode_first, expected_chunk) in [(false, 8), (true, 6)] {
            let mut s = scheduler(SchedulerConfig { decode_first, ..base.clone() }, 64);
            request(&mut s, 1, 4, 0);
            request(&mut s, 2, 4, 0);
            s.schedule().unwrap();
            for sid in [1, 2] {
                s.commit_chunk(sid, 4).unwrap();
            }
            request(&mut s, 3, 40, 0);
            let step = s.schedule().unwrap().unwrap();
            let chunk = step.prefill.iter().find(|p| p.0 == 3).map(|p| p.2).unwrap();
            assert_eq!(chunk, expected_chunk, "decode_first = {decode_first}");
            assert_eq!(step.decode.len(), if decode_first { 2 } else { 0 });
        }
    }


    #[test]
    fn a_busy_stream_caps_the_prompt_piece() {
        // One sequence decoding, one long prompt behind it: with the busy cap the prompt
        // piece is the cap, without it the whole budget. The decoder's token is reserved
        // either way (decode_first), so the cap is the only difference.
        let base = SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 64, decode_first: true, ..cfg() };
        for (cap, expected) in [(0usize, 63usize), (8, 8)] {
            let mut s = scheduler(SchedulerConfig { prefill_chunk_cap_busy: cap, ..base.clone() }, 256);
            request(&mut s, 1, 4, 0);
            s.schedule().unwrap();
            s.commit_chunk(1, 4).unwrap();
            request(&mut s, 2, 100, 0);
            let step = s.schedule().unwrap().unwrap();
            let chunk = step.prefill.iter().find(|p| p.0 == 2).map(|p| p.2).unwrap();
            assert_eq!(chunk, expected, "cap {cap}");
            assert_eq!(step.decode.len(), 1, "the running decoder keeps its token (cap {cap})");
        }
        // No decoder running: the cap does not apply (a single prompt runs whole pieces).
        let mut s = scheduler(SchedulerConfig { prefill_chunk_cap_busy: 8, ..base.clone() }, 256);
        request(&mut s, 2, 100, 0);
        let step = s.schedule().unwrap().unwrap();
        let chunk = step.prefill.iter().find(|p| p.0 == 2).map(|p| p.2).unwrap();
        assert_eq!(chunk, 64, "alone, the prompt piece is the whole budget");
    }

    #[test]
    fn a_decoder_starting_beside_a_long_prompt_caps_the_next_piece() {
        // The prompt starts alone and takes whole raised pieces. A decoder
        // that starts while it is still running cannot interrupt the piece
        // already in flight, but from the next piece on the busy cap applies:
        // the piece scheduled once the decoder is running is the cap, and the
        // decoder keeps its token in that same step. Steps are driven the way
        // the runtime drives them (schedule, then commit the chunk).
        fn drive(s: &mut Scheduler, want: i64) -> (usize, Vec<i64>, usize) {
            // (chunk of `want`, decode list, chunk of sequence 1 in that step)
            for _ in 0..16 {
                let step = s.schedule().unwrap().unwrap();
                let mut found = 0usize;
                let mut one = 0usize;
                for (sid, _, c) in &step.prefill {
                    if *c > 0 {
                        s.commit_chunk(*sid, *c).unwrap();
                    }
                    if *sid == want && *c > 0 {
                        found = *c;
                    }
                    if *sid == 1 && *c > 0 {
                        one = *c;
                    }
                }
                if found > 0 {
                    return (found, step.decode.clone(), one);
                }
            }
            (0, Vec::new(), 0)
        }
        let base = SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 8192, decode_first: true, policy: SchedulingPolicy::Priority, ..cfg() };
        let mut s = Scheduler::new(
            SchedulerConfig { prefill_chunk_cap_busy: 512, block_size: 4, ..base.clone() },
            BlockManager::new(8192, 4).unwrap(),
            None,
            32768,
        );
        request(&mut s, 1, 30000, 0);
        // Alone: a whole raised piece, cap notwithstanding.
        let (first, _, _) = drive(&mut s, 1);
        assert_eq!(first, 8192, "alone, the prompt runs whole pieces");
        // A second request arrives while the prompt is in progress. The piece
        // already in flight runs whole (the decoder is not running yet when
        // it was scheduled); once the second request has prefilled and is
        // decoding, the next piece of the long prompt is the busy cap.
        // Priority policy: the newcomer is ordered first, as a chat request
        // ahead of a batch prompt is.
        request(&mut s, 2, 4, -1);
        let (chunk2, _, _) = drive(&mut s, 2);
        assert_eq!(chunk2, 4);
        let (chunk1, decode, _) = drive(&mut s, 1);
        assert_eq!(chunk1, 512, "the running decoder caps the next piece of the long prompt");
        assert!(decode.contains(&2), "the decoder that started beside the prompt keeps its token: {decode:?}");
    }

    #[test]
    fn partial_prefill_limits_and_long_prompt_throttling() {
        let base = SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: 64, ..cfg() };
        let mut s = scheduler(SchedulerConfig { max_partial_prefills: 2, ..base.clone() }, 128);
        for id in 1..=4 {
            request(&mut s, id, 8, 0);
        }
        assert_eq!(s.schedule().unwrap().unwrap().prefill.len(), 2);
        // two long prompts and a short one: only one long prompt prefills, the short one interleaves
        let mut s = scheduler(SchedulerConfig { long_prefill_threshold: 16, max_long_partial_prefills: 1, ..base }, 128);
        request(&mut s, 1, 40, 0);
        request(&mut s, 2, 40, 0);
        request(&mut s, 3, 6, 0);
        let step = s.schedule().unwrap().unwrap();
        let ids: Vec<i64> = step.prefill.iter().map(|p| p.0).collect();
        assert_eq!(ids, vec![1, 3]);
    }

    #[test]
    fn deadlines_are_reported_per_request_and_waits_are_recorded() {
        let mut s = scheduler(cfg(), 64);
        request(&mut s, 1, 4, 0);
        request(&mut s, 2, 4, 0);
        s.sequences.get_mut(&1).unwrap().deadline = Some(std::time::Instant::now() - std::time::Duration::from_millis(1));
        s.sequences.get_mut(&2).unwrap().deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs(60));
        assert_eq!(s.expired_requests(std::time::Instant::now()), vec!["r1".to_string()]);
        s.schedule().unwrap();
        assert_eq!(s.wait_times.len(), 2);
    }
}

#[cfg(test)]
mod prefix_reuse_tests {
    use super::*;

    /// Agents send many requests that share a long prefix (system prompt and tool list): after the
    /// first one has computed it, the following ones reuse every full block and run together with it.
    #[test]
    fn requests_with_a_shared_prefix_reuse_full_blocks_and_run_together() {
        let cfg = SchedulerConfig {
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            prefix_cache: true,
            preemption: "recompute".into(),
            ..SchedulerConfig::default()
        };
        let pc = PrefixCache::new(64, true, true).unwrap();
        let mut s = Scheduler::new(cfg, BlockManager::new(64, 4).unwrap(), Some(pc), 256);
        let prompt = |tail: i64| {
            let mut p: Vec<i64> = (0..10).collect();
            p.push(tail);
            p
        };
        s.add_request("r1".into(), vec![Sequence::new(1, "r1".into(), prompt(100), 8, 0.0)]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 11).unwrap();
        // 11 tokens: two full blocks are cacheable (the last token is always computed)
        s.add_request("r2".into(), vec![Sequence::new(2, "r2".into(), prompt(200), 8, 0.0)]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&2].cached_prompt_tokens, 8, "two whole blocks come from the cache");
        assert_eq!(s.prefix_cache_hits, 1);
        assert_eq!(s.sequences[&1].cached_prompt_tokens, 0);
        assert!(s.running.contains(&1) && s.running.contains(&2), "both sequences are batched");
        // a different prefix does not hit
        let other: Vec<i64> = (50..61).collect();
        s.add_request("r3".into(), vec![Sequence::new(3, "r3".into(), other, 8, 0.0)]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&3].cached_prompt_tokens, 0);
    }

    /// Two prompts with the same placeholder tokens but different pictures (different item
    /// hashes at the same position) must never share the blocks from the picture on; the same
    /// picture again must hit; text before the picture is shared with every prompt.
    #[test]
    fn different_pictures_never_share_cache_blocks() {
        let cfg = SchedulerConfig {
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            prefix_cache: true,
            preemption: "recompute".into(),
            ..SchedulerConfig::default()
        };
        let pc = PrefixCache::new(64, true, true).unwrap();
        let mut s = Scheduler::new(cfg, BlockManager::new(64, 4).unwrap(), Some(pc), 256);
        // 16 tokens, placeholders at 4..8 (one picture of 4 tokens), text before and after
        let prompt: Vec<i64> = (0..16).collect();
        let media = |id: i64, hash: u64| {
            let mut seq = Sequence::new(id, format!("r{id}"), prompt.clone(), 8, 0.0);
            seq.has_media = true;
            seq.media_hash = Some(9000 + hash);
            seq.media_item_hashes = vec![(4, hash)];
            seq
        };
        s.add_request("r1".into(), vec![media(1, 111)]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 16).unwrap();
        // same token ids, different picture: only the text block before it is reused
        s.add_request("r2".into(), vec![media(2, 222)]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&2].cached_prompt_tokens, 4, "a different picture reuses only the text before it");
        s.commit_chunk(2, 12).unwrap();
        // same picture again: every full block is reused
        s.add_request("r3".into(), vec![media(3, 111)]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&3].cached_prompt_tokens, 12, "the same picture reuses its blocks");
        s.commit_chunk(3, 4).unwrap();
        // a text-only prompt with the same ids shares the text before the picture, never the rest
        let seq4 = Sequence::new(4, "r4".into(), prompt.clone(), 8, 0.0);
        s.add_request("r4".into(), vec![seq4]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&4].cached_prompt_tokens, 4, "a text prompt shares only the text before the picture");
        s.commit_chunk(4, 12).unwrap();
        s.free_request("r3").unwrap();
        s.free_request("r4").unwrap();
        // a second picture in a later turn: everything before it (text, first picture, the
        // answer and the question) is reused, the new picture is read
        let mut turn = (0..20).collect::<Vec<i64>>();
        turn[4..8].copy_from_slice(&prompt[4..8]);
        let mut seq5 = Sequence::new(5, "r5".into(), turn.clone(), 8, 0.0);
        seq5.has_media = true;
        seq5.media_hash = Some(9200);
        seq5.media_item_hashes = vec![(4, 111), (16, 333)];
        s.add_request("r5".into(), vec![seq5]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&5].cached_prompt_tokens, 16, "a second picture reuses everything the first turn inserted before it");
    }

    /// Media without a hash (a caller attached embeddings by hand) touches no cache at all:
    /// no lookup, no insert, no checkpoint, and no disk spill.
    #[test]
    fn media_without_a_hash_shares_nothing() {
        let cfg = SchedulerConfig {
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            prefix_cache: true,
            state_checkpoints: true,
            preemption: "recompute".into(),
            ..SchedulerConfig::default()
        };
        let pc = PrefixCache::new(64, true, true).unwrap();
        let mut s = Scheduler::new(cfg, BlockManager::new(64, 4).unwrap(), Some(pc), 256);
        let prompt: Vec<i64> = (0..16).collect();
        let mut seq1 = Sequence::new(1, "r1".into(), prompt.clone(), 8, 0.0);
        seq1.has_media = true;
        s.add_request("r1".into(), vec![seq1]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 16).unwrap();
        assert!(s.take_pending_spills().is_empty(), "an unhashed picture spills nothing");
        assert!(s.take_ckpt_wanted().is_empty(), "an unhashed picture keeps no checkpoint");
        // the identical prompt with a hash finds nothing either: nothing was inserted
        let mut seq2 = Sequence::new(2, "r2".into(), prompt.clone(), 8, 0.0);
        seq2.has_media = true;
        seq2.media_hash = Some(111);
        seq2.media_item_hashes = vec![(4, 111)];
        s.add_request("r2".into(), vec![seq2]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&2].cached_prompt_tokens, 0);
        // and an unhashed prompt after a hashed one reuses nothing, not even the text start
        let mut seq3 = Sequence::new(3, "r3".into(), prompt.clone(), 8, 0.0);
        seq3.has_media = true;
        s.add_request("r3".into(), vec![seq3]);
        s.schedule().unwrap().unwrap();
        assert_eq!(s.sequences[&3].cached_prompt_tokens, 0);
    }

    #[test]
    fn chain_hashes_mix_each_picture_into_its_first_block() {
        let tokens: Vec<i64> = (0..16).collect();
        let plain = chain_hashes(&tokens, 4, 4, 7, &[]);
        let one = chain_hashes(&tokens, 4, 4, 7, &[(4, 111)]);
        assert_eq!(one[0], plain[0], "the text before the picture keeps the plain chain");
        assert_ne!(one[1], plain[1]);
        let other = chain_hashes(&tokens, 4, 4, 7, &[(4, 222)]);
        assert_eq!(other[0], plain[0]);
        assert_ne!(other[1], one[1], "the same tokens with another picture never match");
        let second = chain_hashes(&tokens, 4, 4, 7, &[(4, 111), (12, 333)]);
        assert_eq!(&second[..3], &one[..3], "a second picture keeps everything before it");
        assert_ne!(second[3], one[3]);
        // a picture that starts inside a block mixes into that block
        let inside = chain_hashes(&tokens, 4, 4, 7, &[(6, 111)]);
        assert_eq!(inside[0], plain[0]);
        assert_ne!(inside[1], plain[1]);
    }

    #[test]
    fn decode_first_does_not_starve_decoders_or_strip_speculative_drafts() {
        let mut s = Scheduler::new(
            SchedulerConfig {
                block_size: 4,
                max_num_seqs: 8,
                max_num_batched_tokens: 4,
                prefix_cache: false,
                decode_first: true,
                ..SchedulerConfig::default()
            },
            BlockManager::new(64, 4).unwrap(),
            None,
            256,
        );
        for id in 1..=4 {
            s.add_request(format!("r{id}"), vec![Sequence::new(id, format!("r{id}"), (0..4).collect(), 8, 0.0)]);
        }
        s.schedule().unwrap().unwrap();
        for id in 1..=4 {
            s.commit_chunk(id, 4).unwrap();
        }
        s.add_request("r5".into(), vec![Sequence::new(5, "r5".into(), (0..8).collect(), 8, 0.0)]);
        let step = s.schedule().unwrap().unwrap();
        assert!(step.prefill.is_empty(), "decoders meeting budget leave 0 prefill tokens");
        assert_eq!(step.decode, vec![1, 2, 3, 4]);

        let mut s = Scheduler::new(
            SchedulerConfig {
                block_size: 4,
                max_num_seqs: 4,
                max_num_batched_tokens: 8,
                prefix_cache: false,
                decode_first: true,
                ..SchedulerConfig::default()
            },
            BlockManager::new(64, 4).unwrap(),
            None,
            256,
        );
        s.add_request("r1".into(), vec![Sequence::new(1, "r1".into(), (0..4).collect(), 16, 0.0)]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 4).unwrap();
        s.external_drafts.insert(1, vec![101, 102, 103, 104]);
        s.add_request("r2".into(), vec![Sequence::new(2, "r2".into(), (0..20).collect(), 8, 0.0)]);
        let step = s.schedule().unwrap().unwrap();
        assert_eq!(step.prefill, vec![(2, 0, 3)]);
        assert_eq!(step.verify, vec![(1, vec![101, 102, 103, 104])]);
    }

    #[test]
    fn external_drafts_are_kept_when_budget_or_blocks_prevent_scheduling() {
        let mut s = Scheduler::new(
            SchedulerConfig {
                block_size: 4,
                max_num_seqs: 4,
                max_num_batched_tokens: 4,
                prefix_cache: false,
                decode_first: false,
                ..SchedulerConfig::default()
            },
            BlockManager::new(64, 4).unwrap(),
            None,
            256,
        );
        s.add_request("r1".into(), vec![Sequence::new(1, "r1".into(), (0..4).collect(), 8, 0.0)]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 4).unwrap();
        s.add_request("r2".into(), vec![Sequence::new(2, "r2".into(), (0..8).collect(), 8, 0.0)]);
        s.external_drafts.insert(1, vec![10, 11]);
        let step = s.schedule().unwrap().unwrap();
        assert_eq!(step.prefill, vec![(2, 0, 4)]);
        assert!(step.decode.is_empty() && step.verify.is_empty());
        assert_eq!(s.external_drafts.get(&1), Some(&vec![10, 11]));

        let mut s = Scheduler::new(
            SchedulerConfig {
                block_size: 4,
                max_num_seqs: 2,
                max_num_batched_tokens: 16,
                prefix_cache: false,
                ..SchedulerConfig::default()
            },
            BlockManager::new(2, 4).unwrap(),
            None,
            256,
        );
        s.add_request("r1".into(), vec![Sequence::new(1, "r1".into(), (0..4).collect(), 16, 0.0)]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 4).unwrap();
        s.external_drafts.insert(1, vec![10, 11, 12, 13, 14]);
        let step = s.schedule().unwrap();
        assert!(step.is_none());
        assert_eq!(s.external_drafts.get(&1), Some(&vec![10, 11, 12, 13, 14]));
    }

    #[test]
    fn insert_full_blocks_avoids_duplicate_spills_across_chunks() {
        let cfg = SchedulerConfig {
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            prefix_cache: true,
            preemption: "recompute".into(),
            ..SchedulerConfig::default()
        };
        let pc = PrefixCache::new(64, true, true).unwrap();
        let mut s = Scheduler::new(cfg, BlockManager::new(64, 4).unwrap(), Some(pc), 256);
        s.add_request("r1".into(), vec![Sequence::new(1, "r1".into(), (0..12).collect(), 8, 0.0)]);
        s.schedule().unwrap().unwrap();
        s.commit_chunk(1, 4).unwrap();
        assert_eq!(s.sequences[&1].last_inserted_full_blocks, 1);
        assert_eq!(s.take_pending_spills().len(), 1);
        s.commit_chunk(1, 2).unwrap();
        assert_eq!(s.sequences[&1].last_inserted_full_blocks, 1);
        assert!(s.take_pending_spills().is_empty());
        s.commit_chunk(1, 6).unwrap();
        assert_eq!(s.sequences[&1].last_inserted_full_blocks, 3);
        let spills = s.take_pending_spills();
        assert_eq!(spills.len(), 2);
        assert_eq!(Some(spills[0].1), s.sequences[&1].block_hashes[0]);
        assert_eq!(spills[1].1, spills[0].0);
    }
}
