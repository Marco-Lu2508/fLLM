//! Runtime hook for block diffusion: owns the diffusion sessions of one `InferenceRuntime` and drives them with
//! the module loop in `generate.rs`.
//!
//! The scheduler's ordinary one-token step is not used for diffusion jobs (their KV writes are block-shaped); the
//! sessions live here, hand their committed tokens out as `TokenEvent`s (streaming sends finished parts), and are
//! removed from the queue (with their KV table) as soon as they finish or fail; the finish event carries the
//! counters, so no stats entry outlives its event. Each session keeps
//! its own settings; a group round never borrows another request's threshold. An error in one round finishes only
//! the failing request (recorded in `failures`, the same channel the server drains for beam searches); the other
//! requests in the round still run, and no placeholder is ever left behind. More requests than the KV pool holds
//! wait: only as many sessions as fit run in a round.

use super::generate::{diffusion_step, self_speculation_step, DiffusionJob, DiffusionRuntime, StopDecode};
use super::{DiffusionConfig, DiffusionMode, DiffusionRequest, DiffusionStats};
use crate::runtime::{InferenceRuntime, TokenEvent};
use std::collections::HashMap;
use std::time::Instant;

/// One diffusion request attached to a runtime: its job plus the settings it was submitted with.
/// (Top-k/top-p live on the job; the session only repeats what the round needs per request.)
pub struct DiffusionSession {
    pub job: DiffusionJob,
    pub mode: DiffusionMode,
    pub max_passes: usize,
    pub threshold: Option<f32>,
    pub emitted: usize,
    pub started_at: Instant,
    pub finished: bool,
    /// Request timeout (`timeout_secs` of the request), checked by `expire_requests` like the
    /// scheduler deadlines. `None` never expires.
    pub deadline: Option<Instant>,
    /// Whole KV blocks of the prompt reused from the prefix cache at submission (the scheduler's
    /// admission rule, on the diffusion block size when the model block differs is impossible: the
    /// cache chain is keyed by the scheduler block size, so reuse stops at whole scheduler blocks).
    pub cached_prefix: usize,
    /// `cache_salt` of the request (0: none), kept for registering this request's blocks.
    pub prefix_salt: u64,
    /// Finished blocks of prompt+generated text, registered in the prefix cache as they commit, so
    /// the next request of the same conversation reuses them (prompt blocks included; the tail of an
    /// SDAR prompt only registers once its block is finished and stored).
    pub registered: usize,
    /// Set when the deadline passed: the finish event carries `timed_out` so the reply answers 408.
    pub timed_out: bool,
}

pub struct DiffusionSessions {
    pub cfg: DiffusionConfig,
    pub queue: Vec<DiffusionSession>,
    pub outbox: std::collections::VecDeque<TokenEvent>,
    /// How many queue heads the last round admitted (for the running/waiting metrics split).
    pub admitted: usize,
    /// Requests that failed mid-round, `(request_id, reason)`, drained by the server after each step.
    pub failures: Vec<(String, String)>,
    /// Requests that hit their deadline this round: the server answers them 408 from their finish
    /// event (see `take_timed_out`); ordinary scheduler timeouts ride `TokenEvent::timed_out` instead.
    pub timed_out: Vec<String>,
    /// The stop-string decoder, built lazily on the first request that has stop strings (building
    /// it parses the whole tokenizer; it must not run per request nor for requests without stops).
    pub stop_decode: Option<std::sync::Arc<dyn StopDecode>>,
}

/// The sessions of a model, created when its GGUF carries diffusion metadata.
pub fn diffusion_sessions_for(model: &crate::GgufModel) -> Option<DiffusionSessions> {
    let cfg = super::DiffusionConfig::from_gguf(model.mapping())?;
    Some(DiffusionSessions::new(cfg))
}

impl DiffusionSessions {
    pub fn new(cfg: DiffusionConfig) -> Self {
        DiffusionSessions {
            cfg,
            queue: Vec::new(),
            outbox: std::collections::VecDeque::new(),
            admitted: 0,
            failures: Vec::new(),
            timed_out: Vec::new(),
            stop_decode: None,
        }
    }

    pub fn has_work(&self) -> bool {
        self.queue.iter().any(|s| !s.finished)
    }

    /// Hand out one finished (or failed) chunk: its tokens, then a finish event on the last token.
    /// An empty chunk gets a finish event with token_id -1 (no client renders it as a token; the
    /// streaming reply ignores it and ends the stream, the plain reply ends with an error). A
    /// failed request carries no stats; a finished one carries its counters on the finish event.
    /// `cached` (whole prompt blocks reused from the prefix cache) rides the first event so the
    /// usage numbers name it; `timed_out` marks a deadline finish (the reply answers 408).
    #[allow(clippy::too_many_arguments)]
    fn emit_chunk(&mut self, sid: i64, request_id: &str, chunk: &[i64], finished: bool, reason: Option<&'static str>, stats: Option<DiffusionStats>, cached: usize, timed_out: bool) {
        for (k, &token) in chunk.iter().enumerate() {
            self.outbox.push_back(TokenEvent {
                request_id: request_id.to_string(),
                sequence_id: sid,
                token_id: token,
                finished: false,
                finish_reason: None,
                logprobs: None,
                cached_prompt_tokens: if k == 0 { cached } else { 0 },
                id_slot: None,
                choice_index: 0,
                request_finished: false,
                diffusion_stats: None,
                timed_out: false,
            });
        }
        if finished {
            match self.outbox.back_mut() {
                Some(event) if event.sequence_id == sid && !chunk.is_empty() => {
                    event.finished = true;
                    event.finish_reason = reason;
                    event.request_finished = true;
                    event.diffusion_stats = stats;
                    event.timed_out = timed_out;
                }
                _ => {
                    self.outbox.push_back(TokenEvent {
                        request_id: request_id.to_string(),
                        sequence_id: sid,
                        token_id: -1,
                        finished: true,
                        finish_reason: reason,
                        logprobs: None,
                        cached_prompt_tokens: cached,
                        id_slot: None,
                        choice_index: 0,
                        request_finished: true,
                        diffusion_stats: stats,
                        timed_out,
                    });
                }
            }
        }
    }

    /// Take one job back from a finished step round and hand its chunk out: the shared tail of the
    /// batch path and the single-retry path. Returns true when the job finished in this round.
    fn hand_out(&mut self, session_idx: usize, mut job: DiffusionJob, newly_finished: bool) -> bool {
        let chunk: Vec<i64> = std::mem::take(&mut job.outbox);
        let reason = if newly_finished { job.finish_reason } else { None };
        let (sid, request_id) = (job.sid, job.request_id.clone());
        let stats = if newly_finished {
            let mut st = job.stats.clone();
            st.trace = job.trace.iter().map(|t| (t.pass, t.tokens.clone(), t.confs.clone())).collect();
            Some(st)
        } else {
            None
        };
        let cached = self.queue[session_idx].cached_prefix;
        // Only the first chunk of the request carries the reused-prefix count.
        self.queue[session_idx].cached_prefix = 0;
        self.queue[session_idx].job = job;
        self.queue[session_idx].emitted += chunk.len();
        if newly_finished {
            self.queue[session_idx].finished = true;
        }
        if newly_finished {
            self.emit_chunk(sid, &request_id, &chunk, true, reason, stats, cached, false);
            true
        } else {
            if !chunk.is_empty() {
                self.emit_chunk(sid, &request_id, &chunk, false, None, None, cached, false);
            }
            false
        }
    }
}

/// The model's tokenizer bundle as a job's stop-string decoder. The bundle is the server's own
/// (built once at startup); a test wraps the bundle it built for its tiny model the same way.
pub struct RuntimeStopDecode {
    inner: std::sync::Arc<crate::tokenizer::TokenizerBundle>,
}

impl RuntimeStopDecode {
    pub fn new(inner: std::sync::Arc<crate::tokenizer::TokenizerBundle>) -> Self {
        RuntimeStopDecode { inner }
    }
}

/// A stop decoder that decodes nothing: attached when a request has no stop strings, so the
/// job still carries a decoder slot without one being built.
pub struct NoStopDecode;

impl StopDecode for NoStopDecode {
    fn decode_i64(&self, _ids: &[i64]) -> String {
        String::new()
    }
}

impl StopDecode for RuntimeStopDecode {
    fn decode_i64(&self, ids: &[i64]) -> String {
        let kept: Vec<u32> = ids.iter().filter(|&&id| id >= 0).map(|&id| id as u32).collect();
        self.inner.decode(&kept, true).unwrap_or_default()
    }
}

impl InferenceRuntime {
    /// Diffusion model settings of the loaded model (`None` for an ordinary causal model).
    pub fn diffusion_config(&self) -> Option<&DiffusionConfig> {
        self.diffusion.as_ref().map(|d| &d.cfg)
    }

    /// Whether the loaded model is a block diffusion model.
    pub fn is_diffusion_model(&self) -> bool {
        self.diffusion.is_some()
    }

    /// Queue one block-diffusion request. `features` names requested capabilities (`grammar`, `logprobs`, `draft`,
    /// `penalties`, ...) that diffusion mode cannot honour; any of them refuses the request with the reason.
    /// `prefix_salt` keys the prefix cache chain like the ordinary path (0: no isolation).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_diffusion(
        &mut self,
        request_id: String,
        prompt_tokens: Vec<i64>,
        max_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
        timeout_secs: Option<f64>,
        req: &DiffusionRequest,
        features: &[(bool, &str)],
        prefix_salt: u64,
    ) -> Result<i64, String> {
        let cfg = self
            .diffusion
            .as_ref()
            .map(|d| d.cfg.clone())
            .ok_or_else(|| "this model is not a block diffusion model".to_string())?;
        crate::diffusion_lm::generate::refuse_unsupported(&cfg, req, features)?;
        if prompt_tokens.is_empty() || max_tokens == 0 {
            return Err("prompt tokens and max_tokens must be non-empty".into());
        }
        if prompt_tokens.len().saturating_add(max_tokens) > self.model.max_context() {
            return Err("prompt plus max_tokens exceeds the configured context".into());
        }
        {
            let vocab = self.model.vocab_size() as i64;
            if let Some(&bad) = prompt_tokens.iter().find(|&&t| t < 0 || t >= vocab) {
                return Err(format!("prompt token {bad} is outside the vocabulary (0..{vocab})"));
            }
        }
        let (mode, max_passes, threshold) = req.resolved(&cfg);
        if cfg.family == "sdar" || cfg.family == "sdar_moe" {
            if let Some(bad) = [prompt_tokens.last().copied().unwrap_or(-1)]
                .iter()
                .copied()
                .find(|&t| t == cfg.mask_token_id)
            {
                return Err(format!("prompt ends with the SDAR mask token {bad}; a request must not contain the mask token as its last token"));
            }
            if prompt_tokens.contains(&cfg.mask_token_id) {
                return Err(format!("prompt contains the SDAR mask token {}; it cannot be told from an open position", cfg.mask_token_id));
            }
        }
        // Refuse what can never fit the KV pool instead of waiting forever: the pool size is known
        // at submission (the null block is never handed out).
        {
            let need_tokens = prompt_tokens.len() + max_tokens + cfg.block_size;
            let need_blocks = need_tokens.div_ceil(self.model.block_size().max(1));
            let pool = self.model.pool_blocks().saturating_sub(1);
            if need_blocks > pool {
                return Err(format!(
                    "prompt plus max_tokens needs {need_blocks} KV blocks but the pool holds only {pool}; reduce max_tokens or raise --ctx/--max-seqs"
                ));
            }
        }
        if mode != DiffusionMode::Autoregressive {
            // Visible-length attention is the paged kernel with another lengths array, so every KV
            // flavour the paged kernel takes (f16, q8, ...) works; only a backend without paged
            // attention at all is refused, here instead of failing mid-pass.
            if let Some(backend) = self.decoder.as_ref().and_then(|d| d.accelerator_backend()) {
                if !backend.capabilities().supports_paged_attention {
                    return Err(format!(
                        "block diffusion ({}) needs a backend with paged attention; run on the CPU backend",
                        cfg.family
                    ));
                }
            }
        }
        let sid = self.next_sequence_id;
        self.next_sequence_id = sid.checked_add(1).ok_or("sequence id space exhausted")?;
        let mut job = DiffusionJob::new(
            sid,
            request_id,
            prompt_tokens,
            max_tokens,
            temperature,
            seed.unwrap_or_else(|| {
                // Like the ordinary path (`SamplingState::new`): without a seed, derive one from the
                // sequence id so consecutive sampled answers differ instead of all using seed 0.
                0x8a5cd789635d2dffu64 ^ (sid as u64).wrapping_mul(0x9e3779b97f4a7c15)
            }),
            self.eos_ids.clone(),
        );
        job.top_k = req.top_k;
        job.top_p = req.top_p;
        job.trace_enabled = crate::diffusion_lm::generate::trace_enabled();
        job.prefix_salt = prefix_salt;
        self.scheduler.bm.new_table(sid).map_err(|e| e.to_string())?;
        // Prefix-cache reuse: whole scheduler blocks of this prompt may already hold KV (a previous
        // turn of the same conversation). Claim them into this table and start the prefill past
        // them; the chain is keyed exactly like the scheduler's (deployment seed xor salt), and a
        // salted request never shares blocks. The last prompt block is never reused (the scheduler
        // keeps the final block private too, and the SDAR tail / Nemotron seed row must be computed).
        let cached_prefix = self.diffusion_cached_prefix(sid, &job.prompt, prefix_salt);
        job.cached_prefix = cached_prefix;
        let session = DiffusionSession {
            job,
            mode,
            max_passes,
            threshold,
            emitted: 0,
            started_at: Instant::now(),
            finished: false,
            deadline: timeout_secs.map(|secs| Instant::now() + std::time::Duration::from_secs_f64(secs)),
            cached_prefix,
            prefix_salt,
            registered: cached_prefix,
            timed_out: false,
        };
        match self.diffusion.as_mut() {
            Some(d) => d.queue.push(session),
            None => return Err("diffusion sessions are not initialised".into()),
        }
        Ok(sid)
    }

    /// Whether the KV of one cache block depends only on the tokens its key covers. SDAR rows see their whole model block, so with model
    /// blocks larger than a cache block (SDAR-b32 and b64 on 16 tokens) two prompts with equal first 16 tokens have different KV there:
    /// such models do not use the prefix cache. Nemotron writes the stored KV causally, any block size fits.
    fn diffusion_blocks_fit_cache(&self, size: usize) -> bool {
        self.diffusion_config().is_some_and(|cfg| !matches!(cfg.family, "sdar" | "sdar_moe") || size.is_multiple_of(cfg.block_size.max(1)))
    }

    /// Whole prompt blocks already in the prefix cache for `prompt` (the scheduler's chains), claimed
    /// into `sid`'s table. Returns the token count reused. All-or-nothing per block: a partial claim
    /// rolls back (the table goes back to empty), so a job never starts with a half-written prefix.
    fn diffusion_cached_prefix(&mut self, sid: i64, prompt: &[i64], prefix_salt: u64) -> usize {
        let size = self.scheduler.cfg.block_size.max(1);
        let full = prompt.len().saturating_sub(1) / size;
        if !self.diffusion_blocks_fit_cache(size) {
            return 0;
        }
        if full == 0 || !self.scheduler.cfg.prefix_cache || self.scheduler.pc.is_none() {
            return 0;
        }
        let root = crate::scheduler::prefix_seed() ^ prefix_salt;
        let mut hashes = Vec::with_capacity(full);
        let mut segs = Vec::with_capacity(full);
        let mut prev = root;
        for b in 0..full {
            let seg = prompt[b * size..(b + 1) * size].to_vec();
            prev = crate::mem::prefix_cache::PrefixCache::hash_chain(prev, &seg);
            hashes.push(prev);
            segs.push(seg);
        }
        let claimed = {
            let (pc, bm) = (&mut self.scheduler.pc, &mut self.scheduler.bm);
            pc.as_mut().unwrap().match_blocks(&hashes, &segs, &mut |bid| {
                bm.claim_block_for(sid, bid).map_err(crate::mem::prefix_cache::PrefixCacheError::from)
            }).unwrap_or_default()
        };
        if claimed == 0 {
            // match_blocks may have claimed some blocks before failing: dropping the table hands them back
            let _ = self.scheduler.bm.drop_table(sid);
            let _ = self.scheduler.bm.new_table(sid);
            return 0;
        }
        claimed * size
    }

    /// Register the finished whole blocks of `job` (prompt + committed text, the tokens its KV table
    /// now holds cleanly) in the prefix cache, so the next request of the same conversation reuses
    /// them. Only blocks whose KV is stored count: for SDAR that is the finished block once its
    /// joined store pass ran (or the last block, which is never stored and never registered); for
    /// Nemotron the causal store pass. A block is registered only when the whole KV block lies
    /// inside finished text (`job.context_len` past the block) and its tokens are the committed ones.
    fn diffusion_register_finished(&mut self, session_idx: usize) {
        let (sid, salt, done, tokens, already) = {
            let Some(sessions) = self.diffusion.as_ref() else { return };
            let s = &sessions.queue[session_idx];
            let mut all = s.job.prompt.clone();
            all.extend_from_slice(&s.job.emitted_ids);
            (s.job.sid, s.prefix_salt, s.job.stored_len, all, s.registered)
        };
        let size = self.scheduler.cfg.block_size.max(1);
        let stored = done.min(tokens.len());
        let full = stored / size;
        if full == 0 || !self.scheduler.cfg.prefix_cache || !self.diffusion_blocks_fit_cache(size) {
            return;
        }
        // Register through the scheduler's own path so the radix pages, hashes and salt root are
        // exactly the admission rule's. A throwaway sequence record carries this job's tokens and
        // stored length into `insert_full_blocks`; it never enters the waiting queue.
        let keys: Vec<i64> = self.scheduler.sequences.keys().copied().collect();
        let probe_id = keys.iter().copied().chain(std::iter::once(sid)).max().unwrap_or(sid) + 1;
        let old_table = self.scheduler.bm.get_table(sid).map(|t| t.blocks.clone()).unwrap_or_default();
        let mut seq = crate::scheduler::Sequence::new(probe_id, format!("diffusion-register-{sid}"), tokens.clone(), 0, 0.0);
        seq.prefix_salt = salt;
        seq.num_computed = stored;
        seq.last_inserted_full_blocks = already / size;
        self.scheduler.sequences.insert(probe_id, seq);
        if self.scheduler.bm.new_table(probe_id).is_ok() {
            for &b in &old_table {
                let _ = self.scheduler.bm.claim_block_for(probe_id, b as i64);
            }
            let _ = self.scheduler.insert_full_blocks(probe_id);
            let _ = self.scheduler.bm.drop_table(probe_id);
        }
        self.scheduler.sequences.remove(&probe_id);
        if let Some(sessions) = self.diffusion.as_mut() {
            sessions.queue[session_idx].registered = (full * size).max(sessions.queue[session_idx].registered);
        }
    }

    /// One diffusion round over the admitted sessions. Returns the token events produced this round. A round
    /// error finishes only the failing request (see `failures`); it never propagates as a whole-step error, so
    /// one bad request cannot wedge the queue or starve the scheduler.
    pub fn diffusion_step_events(&mut self) -> Result<Vec<TokenEvent>, String> {
        let cfg = match self.diffusion.as_ref() {
            Some(d) if !d.queue.is_empty() => d.cfg.clone(),
            _ => return Ok(Vec::new()),
        };
        let max_batched = self.scheduler.cfg.max_num_batched_tokens.max(1);
        let stride = self.model.table_stride();
        let vocab = self.model.vocab_size();
        let max_seqs = self.scheduler.cfg.max_num_seqs.max(1);
        // Admit in submission order, at most `max_seqs` unfinished sessions per round. A session that does
        // not fit the free KV blocks stops admission for this round (the older waiting request is served
        // first; a large one must not starve behind smaller later ones, and the head itself cannot starve
        // because submission already refused requests that can never fit the pool).
        let mut runnable: Vec<i64> = Vec::new();
        {
            let sessions = self.diffusion.as_ref().unwrap();
            for s in &sessions.queue {
                if s.finished || runnable.len() >= max_seqs {
                    continue;
                }
                let need = (s.job.prompt.len() + s.job.remaining() + cfg.block_size + 1) as i64;
                match self.scheduler.bm.ensure_blocks(s.job.sid, need) {
                    Ok(_) => runnable.push(s.job.sid),
                    Err(_) => break,
                }
            }
        }
        if let Some(sessions) = self.diffusion.as_mut() {
            sessions.admitted = runnable.len();
        }
        if runnable.is_empty() {
            return Ok(Vec::new());
        }
        let mut tables: HashMap<i64, Vec<i64>> = HashMap::new();
        {
            let sessions = self.diffusion.as_ref().unwrap();
            for s in &sessions.queue {
                if !runnable.contains(&s.job.sid) {
                    continue;
                }
                let blocks = self
                    .scheduler
                    .bm
                    .get_table(s.job.sid)
                    .map_err(|e| e.to_string())?
                    .blocks
                    .clone();
                let mut row = vec![-1i64; stride];
                for (i, &b) in blocks.iter().enumerate().take(stride) {
                    row[i] = b as i64;
                }
                tables.insert(s.job.sid, row);
            }
        }
        let decoder = Self::decoder(&self.decoder)?;
        let mut finished_sids: Vec<i64> = Vec::new();
        {
            let sessions = self.diffusion.as_mut().unwrap();
            let mut slots: Vec<Option<DiffusionJob>> = sessions.queue.iter_mut().map(|s| {
                if s.finished || !runnable.contains(&s.job.sid) {
                    None
                } else {
                    Some(std::mem::replace(&mut s.job, DiffusionJob::placeholder()))
                }
            }).collect();
            let modes: Vec<DiffusionMode> = sessions.queue.iter().map(|s| s.mode).collect();
            let settings: Vec<(usize, Option<f32>)> = sessions
                .queue
                .iter()
                .map(|s| (s.max_passes, s.threshold))
                .collect();
            let mut rt = DiffusionRuntime {
                decoder,
                key: &mut self.key,
                value: &mut self.value,
                tables: &tables,
                stride,
                vocab,
                max_batched_tokens: max_batched,
            };
            let mut by_mode: Vec<DiffusionMode> = Vec::new();
            for &m in &modes {
                if !by_mode.contains(&m) {
                    by_mode.push(m);
                }
            }
            for mode in by_mode {
                // Each request keeps its own settings: group by (mode, max_passes, threshold).
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for i in 0..slots.len() {
                    if modes[i] != mode || slots[i].is_none() {
                        continue;
                    }
                    let key = settings[i];
                    match groups.iter_mut().find(|g| settings[g[0]] == key) {
                        Some(g) => g.push(i),
                        None => groups.push(vec![i]),
                    }
                }
                for group in groups {
                    if group.is_empty() {
                        continue;
                    }
                    let mut jobs: Vec<DiffusionJob> = group
                        .iter()
                        .map(|&i| slots[i].take().expect("job slot"))
                        .collect();
                    let (max_passes, threshold) = settings[group[0]];
                    let result = match mode {
                        DiffusionMode::SelfSpeculation => self_speculation_step(&mut rt, &mut jobs, &cfg, threshold),
                        _ => diffusion_step(&mut rt, &mut jobs, &cfg, mode, max_passes, threshold),
                    };
                    match result {
                        Ok(finished_idx) => {
                            for (k, &gi) in group.iter().enumerate() {
                                let job = std::mem::replace(&mut jobs[k], DiffusionJob::placeholder());
                                let sid = job.sid;
                                if sessions.hand_out(gi, job, finished_idx.contains(&k)) {
                                    finished_sids.push(sid);
                                }
                            }
                        }
                        Err(_error) => {
                            // A batch failure ends only the guilty request: run the members one by one. Those
                            // that now pass keep their jobs and progress; the one that fails again gets its own
                            // error and a finish event (token -1 when it produced nothing).
                            for (k, &gi) in group.iter().enumerate() {
                                let mut one: Vec<DiffusionJob> = vec![std::mem::replace(&mut jobs[k], DiffusionJob::placeholder())];
                                let retry = match mode {
                                    DiffusionMode::SelfSpeculation => self_speculation_step(&mut rt, &mut one, &cfg, threshold),
                                    _ => diffusion_step(&mut rt, &mut one, &cfg, mode, max_passes, threshold),
                                };
                                match retry {
                                    Ok(finished_idx) => {
                                        let job = one.into_iter().next().unwrap_or_else(DiffusionJob::placeholder);
                                        let sid = job.sid;
                                        if sessions.hand_out(gi, job, finished_idx.contains(&0)) {
                                            finished_sids.push(sid);
                                        }
                                    }
                                    Err(e) => {
                                        let mut job = std::mem::replace(&mut one[0], DiffusionJob::placeholder());
                                        let chunk: Vec<i64> = std::mem::take(&mut job.outbox);
                                        let (sid, request_id) = (job.sid, job.request_id.clone());
                                        sessions.queue[gi].job = job;
                                        sessions.queue[gi].finished = true;
                                        sessions.failures.push((request_id.clone(), e));
                                        sessions.emit_chunk(sid, &request_id, &chunk, true, Some("error"), None, sessions.queue[gi].cached_prefix, false);
                                        finished_sids.push(sid);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (i, slot) in slots.iter_mut().enumerate() {
                if let Some(job) = slot.take() {
                    sessions.queue[i].job = job;
                }
            }
            // Finished or failed sessions leave the queue now; their counters ride the finish
            // event handed out above, so nothing is kept for a later read.
        }
        for sid in finished_sids {
            // Register the finished blocks before the table goes: the cache takes its own reference,
            // so the blocks stay alive for the next request of this conversation.
            if let Some(pos) = self.diffusion.as_ref().and_then(|d| d.queue.iter().position(|s| s.job.sid == sid)) {
                self.diffusion_register_finished(pos);
            }
            let _ = self.scheduler.bm.drop_table(sid);
        }
        // Remove finished sessions from the queue (their counters already rode the finish events).
        if let Some(sessions) = self.diffusion.as_mut() {
            sessions.queue.retain(|s| !s.finished);
        }
        Ok(std::mem::take(&mut self.diffusion.as_mut().unwrap().outbox).into())
    }

    /// Diffusion requests whose deadline passed and that were finished here with a `timed_out` finish
    /// event (the server answers 408). The runtime has already released their sessions and KV tables.
    pub fn take_timed_out(&mut self) -> Vec<String> {
        match self.diffusion.as_mut() {
            Some(sessions) => std::mem::take(&mut sessions.timed_out),
            None => Vec::new(),
        }
    }

    /// Diffusion requests that failed after they were accepted, `(request_id, reason)`. The runtime has already
    /// released their sessions and KV tables.
    pub fn take_diffusion_failures(&mut self) -> Vec<(String, String)> {
        match self.diffusion.as_mut() {
            Some(sessions) => std::mem::take(&mut sessions.failures),
            None => Vec::new(),
        }
    }

    /// Drop the sessions of one request (abort), freeing their KV tables.
    pub fn cancel_diffusion(&mut self, request_id: &str) -> Result<(), String> {
        let Some(sessions) = self.diffusion.as_mut() else { return Ok(()) };
        let mut sids = Vec::new();
        sessions.queue.retain(|s| {
            if s.job.request_id == request_id {
                sids.push(s.job.sid);
                false
            } else {
                true
            }
        });
        for sid in sids {
            let _ = self.scheduler.bm.drop_table(sid);
        }
        Ok(())
    }

    /// Finish the sessions whose deadline passed with a `timed_out` finish event (408 at the reply
    /// path), freeing their KV tables. Called by `expire_requests` so a diffusion timeout answers
    /// exactly like a scheduler timeout, never with a bare error string.
    pub fn expire_diffusion(&mut self) -> Vec<String> {
        let now = Instant::now();
        let Some(sessions) = self.diffusion.as_mut() else { return Vec::new() };
        let mut expired: Vec<String> = Vec::new();
        for s in sessions.queue.iter_mut() {
            if !s.finished && s.deadline.is_some_and(|d| d <= now) {
                s.finished = true;
                s.timed_out = true;
                expired.push(s.job.request_id.clone());
            }
        }
        let mut done: Vec<(i64, String, usize)> = Vec::new();
        for s in sessions.queue.iter() {
            if s.timed_out {
                done.push((s.job.sid, s.job.request_id.clone(), s.cached_prefix));
            }
        }
        let mut sids = Vec::new();
        for (sid, request_id, cached) in done {
            let chunk: Vec<i64> = Vec::new();
            sessions.emit_chunk(sid, &request_id, &chunk, true, Some("error"), None, cached, true);
            sids.push(sid);
            sessions.timed_out.push(request_id);
        }
        sessions.queue.retain(|s| !s.timed_out);
        for sid in sids {
            let _ = self.scheduler.bm.drop_table(sid);
        }
        expired
    }
}
