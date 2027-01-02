use crate::mem::block_allocator::BlockManager;
use crate::mem::prefix_cache::PrefixCache;
use crate::scheduler::{Scheduler, SchedulerConfig, Sequence};
use crate::GgufModel;
use std::sync::atomic::Ordering;
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub struct TokenEvent {
    pub request_id: String,
    pub sequence_id: i64,
    pub token_id: i64,
    pub finished: bool,
    pub finish_reason: Option<&'static str>,
    pub logprobs: Option<crate::sampling::TokenLogprobs>,
    pub cached_prompt_tokens: usize,
    /// Slot this sequence ran on, assigned at admission (the request's `id_slot` hint when free, otherwise a free
    /// slot); `None` for answers that never held a slot (beam hypotheses, output-cache replays). The number
    /// `POST /slots/{id}` and completion answers use, so a client can address the slot of its request.
    pub id_slot: Option<usize>,
    pub choice_index: usize,
    pub request_finished: bool,
    /// Block-diffusion counters of a finished request, carried on its finish event so the reply
    /// (streamed or not) reads them without a second worker round trip. `None` for ordinary requests.
    pub diffusion_stats: Option<crate::diffusion_lm::DiffusionStats>,
    /// The request exceeded its `timeout`: the finish event carries this instead of an error string, so
    /// the reply path answers 408 (an ordinary timeout is the request's own deadline, not a server fault).
    pub timed_out: bool,
}

/// One sequence the runtime is currently holding, without any text: what the monitor's Requests
/// view and the telemetry snapshot show. Token counts and age only, never the words.
#[derive(Debug, Clone)]
pub struct SlotRow {
    pub slot: Option<usize>,
    pub state: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub age_s: f64,
    pub tokens_per_s: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchStats {
    pub forward_calls: usize,
    pub rows_total: usize,
    pub calls_with_multiple_rows: usize,
    pub max_rows: usize,
    pub prefill_rows: usize,
    pub decode_rows: usize,
    /// Decode rounds that reused the previous round's batch without asking the scheduler (`--multi-step`).
    pub replayed_rounds: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    /// Tokens the grammar forced and the engine appended without sampling (jump-forward decoding).
    pub forced_tokens: usize,
    /// Steps after which forced tokens were appended.
    pub jumps: usize,
    pub scheduler_ns: u64,
    pub batch_build_ns: u64,
    pub model_forward_ns: u64,
    pub postprocess_ns: u64,
}

/// A beam search in flight: the search state plus what the runtime needs to feed it.
struct BeamRun {
    search: crate::beam::BeamSearch,
    sampling: crate::sampling::SamplingParams,
    /// Prompt tokens served from the prefix cache, for the usage numbers.
    cached: usize,
    leader: i64,
}

struct BatchRow {
    sequence_id: i64,
    token_id: i64,
    length: i64,
    table: std::sync::Arc<Vec<i64>>,
    embedding: Option<Vec<f32>>,
}

/// Scheduler-driven inference over the memory-mapped GGUF model.
/// One shared paged KV pool backs every active sequence; each scheduler step is
/// evaluated as one ragged batch by the Rust decoder.
/// What a pin or an unpin did: how many blocks of the prompt it applied to, of how many full blocks the prompt has, whether the share of the
/// pool that may be pinned (`FLLM_PIN_MAX_PERCENT`) cut it short, and what that share is in blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinOutcome {
    pub blocks: usize,
    pub full_blocks: usize,
    pub limited: bool,
    pub limit_blocks: usize,
}

/// Blocks the reload reads back per scheduling round while sequences run, and while none does.
const RELOAD_BUSY_BLOCKS: usize = 256;
const RELOAD_IDLE_BLOCKS: usize = 16_384;
/// Blocks per waiting prompt that are queued for the prefetch thread at once.
const PREFETCH_BLOCKS: usize = 4_096;

/// What `DraftPolicy` chose for one sequence this round, scored after verification. `draft_ms` is the measured time of
/// generating the proposal; the verification share is added when the round is scored.
struct SpecPending {
    source: crate::speculative::DraftSource,
    match_len: usize,
    probs: Vec<f32>,
    draft_ms: f64,
}

fn spec_policy_enabled() -> bool {
    !matches!(std::env::var("FLLM_SPEC_POLICY").as_deref(), Ok("0") | Ok("off"))
}

fn spec_fixed_costs() -> Option<Vec<f64>> {
    let text = std::env::var("FLLM_SPEC_FIXED_COSTS").ok()?;
    let table: Vec<f64> = text.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    (!table.is_empty() && table.iter().all(|v| *v > 0.0)).then_some(table)
}

/// `(chain hash, tokens, block the prefix cache holds)` for each full block of a prompt.
type PromptChain = Vec<(u64, Vec<i64>, Option<i64>)>;

/// The sidecar ranking of `RustDecoder::mtp_candidate_rank`, re-exported for the Hub sidecar fetch
/// (`hub::resolve_mtp_sidecar_from_repo`), which must rank repository files by the same rule.
pub fn mtp_candidate_rank_pub(path: &str) -> u8 {
    crate::rust_decoder::RustDecoder::mtp_candidate_rank(path)
}

/// Where the NextN block of a `--speculative mtp` run comes from. Only a file the user named
/// (`--mtp-file`) may stop the server by not fitting the model; files found beside the model are
/// candidates the model may simply not use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpSource {
    /// No sidecar: the block in the model file itself, or none.
    InFile,
    /// The user named this file (`--mtp-file`). It must fit this model, or enabling MTP is an error.
    Named(String),
    /// Sidecar files found beside the model (or fetched from its Hub repository), best first by
    /// `mtp_candidate_rank`. The first that fits this model is used; when none fits, the run continues
    /// without a sidecar, with one log line. Never an error.
    Discovered(Vec<String>),
}

/// How a supervised group relaunch ended ([`InferenceRuntime::restart_parallel_group`]):
/// the group is back and serving, or a requested shutdown (Ctrl-C / SIGTERM)
/// ended the wait, which the caller answers with a clean stop (exit code 0,
/// one plain line) instead of an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRestart {
    Restarted,
    Shutdown,
}

pub struct InferenceRuntime {
    pub model: GgufModel,
    /// Typed `--kv-resident` option (no environment bridge): request plus
    /// the planner's complete-fits verdict, applied at attach.
    kv_resident_request: crate::kv_resident::KvResidentRequest,
    kv_resident_complete_fits: bool,
    pub(crate) scheduler: Scheduler,
    pub(crate) key: Vec<u16>,
    pub(crate) value: Vec<u16>,
    pending_logits: std::collections::HashMap<i64, Vec<f32>>,
    pending_choices: std::collections::HashMap<i64, Vec<Sequence>>,
    shared_choices_cpu: bool,
    constraints: std::collections::HashMap<i64, llguidance::Matcher>,
    /// Jump-forward decoding for constrained sequences (None: off).
    jump_forward: Option<std::sync::Arc<crate::structured::JumpForward>>,
    draft: Option<crate::draft::DraftEngine>,
    mtp: Option<crate::draft::MtpEngine>,
    suffix: Option<crate::speculative::SuffixCache>,
    spec_head: Option<crate::draft::SpecHeadEngine>,
    dspine: Option<crate::dspine::DSpineEngine>,
    /// Distributions the draft model drew this step's draft tokens from (only for sequences with a draft model proposal).
    draft_q: std::collections::HashMap<i64, Vec<Option<crate::speculative::Dist>>>,
    /// A parallel group error killed the ranks' shared state for good:
    /// every later step would fail the same way, so the server stops (a supervisor
    /// restarts it) instead of answering "ok" with a dead group.
    group_dead: std::sync::atomic::AtomicBool,
    /// A supervised group restart is in flight on the worker thread (`restart_parallel_group`):
    /// the HTTP threads answer 503 with `Retry-After` for new requests instead of queueing them
    /// behind a worker that cannot read its queue until the group is back. Set before the restart,
    /// cleared when a decoder attaches (or the restart is spent and the process ends).
    group_restarting: std::sync::atomic::AtomicBool,
    /// The named cause of the group's death, for the 503 of new requests while it restarts.
    /// Shared with the server's metrics ([`Self::share_group_cause`]), so `/health` shows a
    /// cause that is found out while the worker thread is inside the restart.
    group_dead_cause: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    /// The failure rule of the supervised restarts of this process (see
    /// `parallel::group::FailureBook`): own failures count against the
    /// budget, losses of other ranks do not. It lives on the runtime so
    /// the count survives between two losses of the group.
    group_failures: std::sync::Mutex<crate::parallel::group::FailureBook>,
    /// How the parallel group was launched (`attach_compute`): device string and config, for a supervised
    /// relaunch after a lost rank (`restart_parallel_group`). `None` on a single decoder.
    par_device: Option<String>,
    par_cfg: Option<crate::parallel::config::ParallelConfig>,
    /// First KV blocks with an outstanding group snapshot: taken at candidate
    /// build, released after the verdict; anything left at round start belongs to a
    /// sequence that ended, was cancelled or was preempted and is released then.
    held_firsts: std::collections::HashSet<i64>,
    /// Beam searches in flight, by request id (see `submit_beam`).
    beams: std::collections::HashMap<String, BeamRun>,
    /// The request a beam sequence belongs to.
    beam_seq: std::collections::HashMap<i64, String>,
    /// Finished beam hypotheses waiting to be handed out as token events (the output channel has a bounded size).
    beam_outbox: std::collections::HashMap<String, std::collections::VecDeque<TokenEvent>>,
    beam_results: std::collections::HashMap<String, Vec<crate::beam::Hypothesis>>,
    beam_failures: Vec<(String, String)>,
    beam_steps: u64,
    /// The decode batch of the last round when it was a plain decode round (the input of multi-step scheduling).
    plain_round: Option<Vec<i64>>,
    spec_method: crate::speculative::SpeculativeMethod,
    /// Largest number of draft tokens per verification (`--num-speculative-tokens`).
    spec_tokens: usize,
    /// Per-round arbitration between prompt lookup, the model draft source and plain decoding (`speculative::DraftPolicy`);
    /// present when a combinable source (suffix, draft model or MTP) is attached and `FLLM_SPEC_POLICY` is not `off`.
    spec_policy: Option<crate::speculative::DraftPolicy>,
    /// The policy of seeded, sampled requests. A draft decides how many random numbers a round consumes, so its choices must not
    /// depend on how long a pass took: this one has fixed prices and learns only from the tokens of the sequence itself.
    spec_policy_seeded: Option<crate::speculative::DraftPolicy>,
    /// Most lookup drafts offered to the policy per round (`--lookup-max-t`).
    spec_lookup_max: usize,
    /// Most tokens the MTP block chains per round (its depth; `--num-speculative-tokens` for `--speculative mtp`).
    spec_mtp_depth: usize,
    /// Confidence floor for extending an MTP chain (`--spec-min-p`).
    spec_min_p: f32,
    /// What the policy chose for each sequence this round, to be scored after verification.
    spec_pending: std::collections::HashMap<i64, SpecPending>,
    spec_stats: crate::speculative::SpecStats,
    /// Statistics since the last flush to the metrics.
    spec_delta: crate::speculative::SpecStats,
    pub(crate) decoder: Option<crate::rust_decoder::RustDecoder>,
    /// The disk tier for cached prefix blocks (off unless `FLLM_KV_DISK_DIR` is set).
    kv_tier: std::sync::Arc<crate::mem::kv_tier::KvTier>,
    /// Copies of the recurrent state at block boundaries of prompts read before (`mem::state_cache`); empty for a model without such layers.
    state_ckpts: crate::mem::state_cache::StateCheckpoints<crate::rust_decoder::CachedSequenceSnapshot>,
    /// Chain hashes whose checkpoint is also expected on the disk tier (unsalted requests): a RAM eviction drops the RAM copy and the
    /// next prompt that starts there reads it back from disk (`load_state_checkpoint`).
    state_on_disk: std::collections::HashSet<u64>,
    /// Weights identity of this runtime (`set_cache_identity`), the fingerprint state files are written and read under.
    cache_weights: String,
    /// Directory of `POST /slots/{id}` save/restore/erase (`--slot-save-path`); `None`: the actions answer that they are off.
    slot_dir: Option<std::path::PathBuf>,
    /// Last finished prompt per slot (`POST /slots/{id}`): the prompt tokens, its salt and
    /// whether it carried media (the slot file names cache blocks by hash alone, so a prompt
    /// with media -- whose placeholder tokens do not name the picture -- cannot be saved
    /// faithfully; see `slot_save`). Keyed by the slot the sequence was admitted on, so the
    /// map holds at most `max_seqs` entries and a new slot number can never grow it.
    slot_saved: std::collections::HashMap<usize, (Vec<i64>, u64, bool)>,
    /// Blocks the disk tier gave back to a waiting request after the prefix cache had dropped them (`reload_for_waiting`).
    kv_reloaded: u64,
    /// Writes for the disk tier, off the step path: file I/O must never delay a token. Bounded in bytes
    /// (`SpillQueue`): a job that does not fit is dropped (and counted), never queued without limit.
    spill_tx: Option<std::sync::Arc<SpillSender>>,
    /// Hashes whose state files the spill thread deleted to make room, drained each step into the scheduler index.
    state_evictions_rx: Option<std::sync::mpsc::Receiver<Vec<u64>>>,
    /// State checkpoints queued for the disk tier whose write has not settled yet (hash -> covered tokens):
    /// the disk index follows the file, corrected here when the write fails instead of when it is queued.
    state_pending_on_disk: std::collections::HashMap<u64, usize>,
    /// Blocks handed to the spill thread since the tier was set; with `KvTier::spills` and the drops it says when all of them were written.
    spill_sent: u64,
    /// Pokes the prefetch thread (see `spawn_prefetcher`).
    prefetch_tx: Option<std::sync::mpsc::SyncSender<()>>,
    /// Set for the duration of one reload round while sequences run and the prefetch thread exists: only blocks in memory are read.
    reload_memory_only: bool,
    kv_warmed: bool,
    /// The suffix cache on disk (`FLLM_SUFFIX_DIR`): the file of this model and the state of the last write.
    suffix_file: Option<SuffixFile>,
    /// KV data of the sequences preempted by swap, one export per block in table order.
    swap_store: std::collections::HashMap<i64, Vec<Vec<u8>>>,
    /// n > 1 can fork sequences on this backend (host arrays, or device pools whose block copy passed its self check).
    fork_ok: bool,
    swap_out_blocks: u64,
    swap_in_blocks: u64,
    image_embeddings: std::collections::HashMap<i64, std::collections::HashMap<usize, Vec<f32>>>,
    /// Three-axis (M-RoPE) position ids of sequences whose prompt holds images or video.
    mrope_positions: std::collections::HashMap<i64, crate::vision::mrope::MropePositions>,
    /// DeepStack features of sequences with media: per prompt index, one row per decoder layer.
    deepstack: std::collections::HashMap<i64, std::collections::HashMap<usize, Vec<Vec<f32>>>>,
    /// Custom visible lengths for attention (bidirectional image attention, prefix-LM mask).
    visible_lengths: std::collections::HashMap<i64, Vec<usize>>,
    /// The loaded vision tower (the one strong owner between requests, weak inside):
    /// set beside `vision` at start by `serve`; `take`n by an idle unload, put back by
    /// the first picture. Nothing else holds a strong handle after an encode ends, so
    /// the unload really frees the tower.
    pub vision_tower: Option<crate::vision::LoadedTower>,
    /// The reload source of the tower (the device it first loaded on too): kept after
    /// an idle unload while `vision_tower` is `None`, so the next picture reloads
    /// exactly as at start. `None` when the model has no tower at all.
    pub vision_source: Option<crate::vision::TowerSource>,
    /// The device the tower first loaded on (the start's `--device`, cpu-fallback
    /// resolved by `serve`): a reload uses it, never a hardcoded `auto`.
    pub vision_device: String,
    /// When the tower was last used (an encode or the start): the idle clock of
    /// `--vision-idle-unload`.
    pub vision_last_used: std::time::Instant,
    /// Generation of the loaded tower (worker-owned, bumped on every load past the
    /// start): reported back by the unload ask, so the HTTP side clears its weak
    /// mirror only for the generation it dropped.
    pub vision_generation: std::sync::Mutex<u64>,
    /// The Qwen3-ASR tower behind `vision`, when the loaded model has one
    /// (the concrete handle transcription and realtime speech-to-text need).
    pub asr: Option<std::sync::Arc<crate::asr::Qwen3AsrEncoder>>,
    pub(crate) eos_ids: Vec<i64>,
    pub(crate) next_sequence_id: i64,
    batch_stats: BatchStats,
    /// Exponential average of the prompt rate over steps that carried prompt
    /// work (`PromptRate`): the source of the busy-piece cap. Decode steps
    /// never update it, so a long generation cannot shrink the next prompt's
    /// pieces.
    prompt_rate: PromptRate,
    /// Piece (rows) in force before the automatic planner raised it: the user's
    /// `--max-batched-tokens` or the scheduler default. The busy cap never goes
    /// below it (`PromptRate::cap` floors at this value), and is 0 (no cap)
    /// when the planner did not raise the piece.
    piece_floor: usize,
    metrics: Option<std::sync::Arc<crate::metrics::Metrics>>,
    /// Block-diffusion sessions (empty for ordinary causal models).
    pub(crate) diffusion: Option<crate::diffusion_lm::runtime_hook::DiffusionSessions>,
}

/// Outcome of one `POST /slots/{id}` action: prompt tokens saved/restored/erased and file bytes written/read.
#[derive(Debug, Clone, Copy)]
pub struct SlotOutcome {
    pub n_tokens: usize,
    pub n_bytes: usize,
}

impl InferenceRuntime {
    pub fn new(
        model: GgufModel,
        max_sequences: usize,
        max_batched_tokens: usize,
        eos_ids: Vec<i64>,
    ) -> Result<Self, String> {
        if max_sequences == 0 || max_sequences > model.max_sequences() || max_batched_tokens == 0 {
            return Err(
                "scheduler capacities must be positive and within the model KV pool".into(),
            );
        }
        Self::with_speculative(model, max_sequences, max_batched_tokens, eos_ids, 0, 0)
    }

    /// Set the typed `--kv-resident` option before `attach_compute`.
    pub fn set_kv_resident(&mut self, request: crate::kv_resident::KvResidentRequest, complete_fits: bool) {
        self.kv_resident_request = request;
        self.kv_resident_complete_fits = complete_fits;
    }

    /// Arm the stream-gap cap for prompt pieces the planner raised above the
    /// piece in force before it (`piece_floor`): from now on the busy cap is
    /// at least that floor, measured rate or not. 0 (no cap) when the planner
    /// raised nothing, including an explicit `--max-batched-tokens`: the cap
    /// then never narrows a piece a user or the old default chose.
    pub fn set_piece_floor(&mut self, piece_floor: usize) {
        self.piece_floor = piece_floor;
        self.refresh_busy_cap();
    }

    /// The busy cap in force (rows per piece while a decoder runs, 0 = no cap).
    pub fn busy_cap(&self) -> usize {
        self.scheduler.cfg.prefill_chunk_cap_busy
    }

    /// Recompute the busy cap from the measured prompt rate: gap budget at the
    /// recent prompt rate (`PromptRate::cap`), floored at the piece in force
    /// before the planner raised it. While no usable rate is measured yet the
    /// cap is that floor itself, so the first prompt beside a stream is bounded
    /// by the pre-raise piece; nothing is capped only when no piece was raised.
    fn refresh_busy_cap(&mut self) {
        self.scheduler.cfg.prefill_chunk_cap_busy = if self.piece_floor > 0 {
            self.prompt_rate.cap(crate::backend::memory::PIECE_GAP_MS, self.piece_floor)
        } else {
            0
        };
    }

    pub fn with_speculative(
        model: GgufModel,
        max_sequences: usize,
        max_batched_tokens: usize,
        eos_ids: Vec<i64>,
        speculative_lookup: usize,
        speculative_window: usize,
    ) -> Result<Self, String> {
        if max_sequences == 0 || max_sequences > model.max_sequences() || max_batched_tokens == 0 {
            return Err(
                "scheduler capacities must be positive and within the model KV pool".into(),
            );
        }
        let block_size = model.block_size();
        let pool_blocks = model.pool_blocks();
        let mut bm =
            BlockManager::new(pool_blocks as i64, block_size as i64).map_err(|e| e.to_string())?;
        // The last block of the pool is never handed to a sequence: the padding rows of the decoder's CUDA graphs write their
        // key/value pair there (the same "null block" idea as in vLLM).
        if pool_blocks >= 2 {
            let null_block = pool_blocks - 1;
            bm.allocator.free_blocks.retain(|&b| b != null_block);
            bm.allocator.refcounts[null_block] = 1;
        }
        let stateful = model.is_stateful();
        // FLLM_PREFIX_CACHE=off: no shared KV blocks between requests (a tenant that must not share)
        let prefix_off = matches!(
            std::env::var("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(),
            "off" | "0" | "no" | "false"
        );
        // FLLM_STATE_CACHE=auto|off|<size>: a model with recurrent layers keeps checkpoints of its state, so that it reads only what is new
        let state_mode = crate::mem::state_cache::StateCacheMode::from_env();
        let pc = PrefixCache::new(pool_blocks as i64, true, true).map_err(|e| e.to_string())?;
        let config = SchedulerConfig {
            block_size,
            max_num_seqs: max_sequences,
            max_num_batched_tokens: max_batched_tokens,
            // a model with recurrent layers shares a prompt start only through a state checkpoint (see `SchedulerConfig::state_checkpoints`)
            prefix_cache: (!stateful || state_mode.enabled()) && !prefix_off,
            state_checkpoints: stateful && state_mode.enabled() && !prefix_off,
            // FLLM_PREEMPTION=swap: a preempted sequence's KV goes to host memory instead of being recomputed
            preemption: match std::env::var("FLLM_PREEMPTION").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
                "swap" => "swap".to_string(),
                _ => "recompute".to_string(),
            },
            speculative_lookup,
            speculative_window: if speculative_lookup > 0 && speculative_window == 0 {
                32
            } else {
                speculative_window
            },
            speculative_adaptive: !matches!(std::env::var("FLLM_SPEC_ADAPTIVE").as_deref(), Ok("0")),
            speculative_max_running: std::env::var("FLLM_SPEC_MAX_RUNNING").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2),
            // the share of the pool that may be pinned (percent); 0 switches pinning off
            pin_max_percent: std::env::var("FLLM_PIN_MAX_PERCENT").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(50, |v| v.min(100)),
            ..SchedulerConfig::default()
        };
        let diffusion_sessions = crate::diffusion_lm::runtime_hook::diffusion_sessions_for(&model);
        let scheduler = Scheduler::new(config, bm, Some(pc), model.max_context());
        let key_len = model.key_buffer_len()?;
        let value_len = model.value_buffer_len()?;
        // the disk tier writes on its own thread: file I/O must never sit between two tokens
        let kv_tier = std::sync::Arc::new(crate::mem::kv_tier::KvTier::from_env());
        let (spill_tx, state_evictions_rx) = spawn_spill_writer_ev(std::sync::Arc::clone(&kv_tier), spill_queue_budget(state_mode.budget())).map(|(tx, rx)| (Some(tx), Some(rx))).unwrap_or((None, None));
        let prefetch_tx = spawn_prefetcher(std::sync::Arc::clone(&kv_tier));
        Ok(Self {
            model,
            kv_resident_request: crate::kv_resident::KvResidentRequest::Off,
            kv_resident_complete_fits: true,
            scheduler,
            key: vec![0; key_len],
            value: vec![0; value_len],
            pending_logits: std::collections::HashMap::new(),
            pending_choices: Default::default(),
            shared_choices_cpu: false,
            constraints: std::collections::HashMap::new(),
            jump_forward: None,
            draft: None,
            mtp: None,
            suffix: None,
            spec_head: None,
            dspine: None,
            draft_q: Default::default(),
            held_firsts: Default::default(),
            group_dead: std::sync::atomic::AtomicBool::new(false),
            group_restarting: std::sync::atomic::AtomicBool::new(false),
            group_dead_cause: std::sync::Arc::default(),
            group_failures: std::sync::Mutex::new(crate::parallel::group::FailureBook::new()),
            par_device: None,
            par_cfg: None,
            beams: Default::default(),
            beam_seq: Default::default(),
            beam_outbox: Default::default(),
            beam_results: Default::default(),
            beam_failures: Vec::new(),
            beam_steps: 0,
            plain_round: None,
            spec_method: if speculative_lookup > 0 {
                crate::speculative::SpeculativeMethod::Ngram
            } else {
                crate::speculative::SpeculativeMethod::Off
            },
            spec_tokens: speculative_lookup,
            spec_policy: None,
            spec_policy_seeded: None,
            spec_lookup_max: 12,
            spec_mtp_depth: 4,
            spec_min_p: 0.5,
            spec_pending: Default::default(),
            spec_stats: Default::default(),
            spec_delta: Default::default(),
            decoder: None,
            kv_tier,
            state_ckpts: crate::mem::state_cache::StateCheckpoints::new(state_mode.budget()),
            state_on_disk: std::collections::HashSet::new(),
            cache_weights: String::new(),
            slot_dir: None,
            slot_saved: std::collections::HashMap::new(),
            kv_reloaded: 0,
            spill_tx,
            state_evictions_rx,
            state_pending_on_disk: std::collections::HashMap::new(),
            prefetch_tx,
            spill_sent: 0,
            reload_memory_only: false,
            kv_warmed: false,
            suffix_file: None,
            swap_store: Default::default(),
            fork_ok: false,
            swap_out_blocks: 0,
            swap_in_blocks: 0,
            image_embeddings: Default::default(),
            mrope_positions: Default::default(),
            deepstack: Default::default(),
            visible_lengths: Default::default(),
            vision_tower: None,
            vision_source: None,
            vision_device: "cpu".to_string(),
            vision_last_used: std::time::Instant::now(),
            vision_generation: std::sync::Mutex::new(1),
            asr: None,
            eos_ids,
            next_sequence_id: 1,
            batch_stats: BatchStats::default(),
            prompt_rate: PromptRate::new(),
            piece_floor: 0,
            metrics: None,
            diffusion: diffusion_sessions,
        })
    }

    /// Copies a running sequence together with its KV, so two continuations can be explored from the same point. The copy
    /// is independent: a token appended to one never touches the other. This is the primitive beam search needs.
    pub fn fork_sequence(&mut self, source: i64) -> Result<i64, String> {
        let source_seq = self
            .scheduler
            .sequences
            .get(&source)
            .cloned()
            .ok_or_else(|| format!("unknown sequence to fork: {source}"))?;
        if self.model.is_stateful() {
            return Err("cannot fork a sequence of a stateful model".into());
        }
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) {
            return Err("cannot fork a sequence of a model split over several devices (the copied tail block would come from the first stage only)".into());
        }
        let (blocks, table_tokens) = {
            let table = self.scheduler.bm.get_table(source).map_err(|error| error.to_string())?;
            (table.blocks.clone(), table.num_tokens)
        };
        if blocks.is_empty() {
            return Err("cannot fork a sequence without KV blocks".into());
        }
        // Blocks that are completely computed are never written again (a sequence only appends), so the fork shares them by
        // reference count: this is the copy-on-write of the block manager. Only the block that holds the computed tail is
        // copied, because the source and the fork both write into it next.
        let block_size = self.model.block_size();
        let computed = source_seq.num_computed;
        let shared = (computed / block_size).min(blocks.len());
        let tail = (!computed.is_multiple_of(block_size) && shared < blocks.len()).then(|| blocks[shared]);
        if tail.is_some() && self.available_blocks() < 1 && self.scheduler.reclaim_cache(1) == 0 {
            return Err("not enough free KV blocks to fork".into());
        }
        let new_id = self.next_sequence_id;
        self.next_sequence_id = new_id.checked_add(1).ok_or("sequence id space exhausted")?;
        self.scheduler
            .bm
            .new_table(new_id)
            .map_err(|error| error.to_string())?;
        // a failure gives every block back (dropping the table releases the shared ones and the copy), so a fork either
        // happens or it does not
        let built = (|| -> Result<(), String> {
            for &block in blocks.iter().take(shared) {
                self.scheduler.bm.claim_block_for(new_id, block as i64).map_err(|error| error.to_string())?;
            }
            if let Some(source_tail) = tail {
                let copy = self.scheduler.bm.append_block(new_id).map_err(|error| error.to_string())?;
                self.copy_prompt_block(source_tail, copy)?;
            }
            Ok(())
        })();
        if let Err(error) = built {
            let _ = self.scheduler.bm.drop_table(new_id);
            return Err(error);
        }
        let new_blocks = self.scheduler.bm.get_table(new_id).map_err(|error| error.to_string())?.blocks.clone();
        self.scheduler.bm.get_table_mut(new_id).map_err(|error| error.to_string())?.num_tokens = table_tokens;
        let mut sequence = source_seq;
        sequence.seq_id = new_id;
        sequence.blocks = new_blocks;
        sequence.block_hashes.truncate(shared);
        sequence.state = "waiting".into();
        // the copy is already computed, so admission has nothing to schedule for it
        sequence.num_computed = sequence.num_computed.max(sequence.prefill_target);
        self.scheduler.requests.entry(sequence.req_id.clone()).or_default().push(new_id);
        self.scheduler.sequences.insert(new_id, sequence);
        self.scheduler.waiting.push_back(new_id);
        Ok(new_id)
    }

    /// Sets the per-request prefix salt (`cache_salt`): requests with different salts never share KV blocks.
    pub fn set_request_prefix_salt(&mut self, request_id: &str, namespace: u64) {
        if namespace == 0 {
            return;
        }
        for sequence in self.scheduler.sequences.values_mut() {
            if sequence.req_id == request_id {
                sequence.prefix_salt = namespace;
            }
        }
    }

    /// Sets the content hash of the pictures of a request and where each item starts
    /// (`vision::media_hash`, `MediaInputs`): its prefix blocks and state checkpoints are
    /// shared only with prompts that carry the same pictures. Must be set before the first
    /// admission computes the chain.
    pub fn set_request_media_hash(&mut self, request_id: &str, hash: Option<u64>, items: &[(usize, u64)]) {
        for sequence in self.scheduler.sequences.values_mut() {
            if sequence.req_id == request_id {
                sequence.media_hash = hash;
                if !items.is_empty() {
                    sequence.media_item_hashes = items.to_vec();
                }
            }
        }
    }

    pub fn submit(
        &mut self,
        request_id: String,
        prompt_tokens: Vec<i64>,
        max_tokens: usize,
        temperature: f64,
    ) -> Result<i64, String> {
        self.submit_with_sampling(
            request_id,
            prompt_tokens,
            max_tokens,
            crate::sampling::SamplingParams {
                temperature,
                ..Default::default()
            },
        )
    }

    pub fn submit_with_sampling(
        &mut self,
        request_id: String,
        prompt_tokens: Vec<i64>,
        max_tokens: usize,
        sampling: crate::sampling::SamplingParams,
    ) -> Result<i64, String> {
        if request_id.is_empty() || prompt_tokens.is_empty() || max_tokens == 0 {
            return Err("request id, prompt tokens, and max_tokens must be non-empty".into());
        }
        if prompt_tokens.len().saturating_add(max_tokens) > self.model.max_context() {
            return Err("prompt plus max_tokens exceeds the configured model context".into());
        }
        if self.scheduler.requests.contains_key(&request_id) {
            return Err(format!("request id already active: {request_id}"));
        }
        if let Some(hint) = sampling.slot_hint {
            if hint >= self.scheduler.cfg.max_num_seqs {
                return Err(format!("id_slot {hint} is out of range: this server has {} slots (0..{})", self.scheduler.cfg.max_num_seqs, self.scheduler.cfg.max_num_seqs));
            }
        }
        if sampling.choices == 0 || sampling.choices > 16 {
            return Err("n must be between 1 and 16".into());
        }
        if sampling.choices > 1 && (!self.supports_shared_choices() || self.model.is_stateful()) {
            return Err(
                "n > 1 requires a stateless model on a backend with KV block copy and no draft/MTP engine".into(),
            );
        }
        if sampling.choices > 1
            && prompt_tokens.len().div_ceil(self.model.block_size()) + sampling.choices
                > self.model.pool_blocks()
        {
            return Err("prompt and n choices exceed the KV pool capacity".into());
        }
        if sampling.choices > 1 && self.model.kv_kind() != 1 {
            // every region of a block (codes, scales, ...) must be a whole number of words to copy the tail block
            self.kv_block_regions(true)?;
            self.kv_block_regions(false)?;
        }
        if sampling.choices > 1 && self.available_blocks() < sampling.choices - 1 {
            return Err("insufficient free KV tail blocks for n choices".into());
        }
        let seq_id = self.next_sequence_id;
        self.next_sequence_id = self
            .next_sequence_id
            .checked_add(1)
            .ok_or_else(|| "sequence id space exhausted".to_owned())?;
        let sequence = Sequence::new_with_sampling(
            seq_id,
            request_id.clone(),
            prompt_tokens,
            max_tokens,
            sampling,
        );
        let mut sequence = sequence;
        sequence.deadline = sequence
            .sampling
            .timeout_secs
            .map(|secs| Instant::now() + std::time::Duration::from_secs_f64(secs));
        let mut followers = Vec::new();
        for index in 1..sequence.sampling.choices {
            let id = self.next_sequence_id;
            self.next_sequence_id = id.checked_add(1).ok_or("sequence id space exhausted")?;
            let mut params = sequence.sampling.clone();
            params.seed = params
                .seed
                .map(|seed| seed.wrapping_add((index as u64).wrapping_mul(0x9e3779b97f4a7c15)));
            let mut follower = Sequence::new_with_sampling(
                id,
                request_id.clone(),
                sequence.tokens.clone(),
                max_tokens,
                params,
            );
            follower.choice_index = index;
            follower.deadline = sequence.deadline;
            self.scheduler.bm.new_table(id).map_err(|e| e.to_string())?;
            self.scheduler
                .bm
                .append_block(id)
                .map_err(|e| e.to_string())?;
            followers.push(follower);
        }
        if !followers.is_empty() {
            self.pending_choices.insert(seq_id, followers);
        }
        self.scheduler.add_request(request_id, vec![sequence]);
        Ok(seq_id)
    }

    pub fn supports_shared_choices(&self) -> bool {
        self.fork_ok
            && !self.model.is_stateful()
            && self.draft.is_none()
            && self.mtp.is_none()
            && self.dspine.is_none()
    }

    /// The session's tower (an `Arc` clone out of the slot), or the tower reloaded from
    /// its source after an idle unload. Reload errors are named (the picture is refused,
    /// never answered without it). Only the session slot keeps the tower alive between
    /// requests: nothing else holds a strong handle after the caller drops its clone at
    /// the end of the encode, so an idle unload really frees it.
    pub fn vision_encoder(&mut self) -> Result<std::sync::Arc<dyn crate::vision::MultimodalEncoder>, String> {
        if let Some(encoder) = self.vision_tower.as_ref().map(|t| t.encoder.0.clone()) {
            self.vision_last_used = std::time::Instant::now();
            return Ok(encoder);
        }
        let Some(source) = self.vision_source.clone() else {
            return Err("this server has no vision model loaded".into());
        };
        let threads = self.model.threads().max(1) as usize;
        let device = self.vision_device.clone();
        let (encoder, asr) = crate::vision::reload_tower(&source, self.model.mapping(), threads, &device)?;
        self.vision_tower = Some(crate::vision::LoadedTower { encoder: (encoder.clone(), asr.clone()), source });
        self.asr = asr;
        self.vision_last_used = std::time::Instant::now();
        Ok(encoder)
    }

    /// Drop the vision tower after its idle time (`--vision-idle-unload`): the session
    /// slot goes, and with it the last strong handle. For an mmproj tower the
    /// mapping's last `Arc` (every packed weight's `TensorBytes`) dies with it, so
    /// the file pages leave with the munmap; for an in-model tower the mapping
    /// stays for the language model and the tower's tensor pages are paged out
    /// (`evict_tower_ranges`). The freed heap is trimmed back to the OS. The
    /// reload source stays, so the next picture reloads the tower exactly as at
    /// start. Returns whether a tower was dropped.
    pub fn unload_vision_idle(&mut self, idle: std::time::Duration) -> bool {
        if self.vision_tower.is_none() {
            return false;
        }
        if self.vision_last_used.elapsed() < idle {
            return false;
        }
        let source = self.vision_source.clone();
        self.vision_tower = None;
        self.asr = None;
        if let Some(crate::vision::TowerSource::InModel { family }) = &source {
            let advised = crate::vision::evict_tower_ranges(self.model.mapping(), family);
            if advised > 0 {
                tracing::info!("vision tower unloaded: paged out {advised} bytes of the in-model tower");
            }
        }
        crate::vision::trim_heap();
        true
    }

    /// Whether a vision tower is loaded right now.
    pub fn vision_loaded(&self) -> bool {
        self.vision_tower.is_some()
    }

    pub fn accelerator_backend(&self) -> Option<std::sync::Arc<dyn crate::backend::Backend>> {
        self.decoder.as_ref().and_then(|d| d.accelerator_backend())
    }

    /// Free memory of the model's device right now (0 when the backend cannot name it):
    /// the figure an elastic grow-back sizes itself from.
    pub fn free_device_bytes(&self) -> u64 {
        self.accelerator_backend().map_or(0, |b| b.free_device_bytes())
    }

    /// Switch the prefix cache off for this runtime (the test harness setting
    /// instead of the process-wide `FLLM_PREFIX_CACHE` env): no shared KV blocks
    /// between requests and no state checkpoints from shared prompt starts.
    pub fn set_prefix_cache(&mut self, on: bool) {
        self.scheduler.cfg.prefix_cache = on;
        self.scheduler.cfg.state_checkpoints = on && self.scheduler.cfg.state_checkpoints;
    }

    /// Elastic VRAM (`docs/vram-elastic.md`): the loaded model's resize state, or
    /// `None` when it has no hot-expert slot pool (nothing to give back).
    pub fn elastic_status(&self) -> Option<crate::rust_decoder::ElasticStatus> {
        self.decoder.as_ref().and_then(|d| d.elastic_status())
    }

    /// Elastic VRAM resize (`docs/vram-elastic.md`), between steps on the worker
    /// thread: see `RustDecoder::resize_expert_slots` (the free figure comes from
    /// the model's backend, asked there at the moment of the resize).
    pub fn resize_expert_slots(&self, target_free_bytes: u64, reserve_mib: u64) -> Result<crate::rust_decoder::ElasticOutcome, crate::rust_decoder::ElasticRefused> {
        if crate::parallel::config::global().is_some() {
            return Err(crate::rust_decoder::ElasticRefused::from_parts(
                400,
                "elastic VRAM resize is refused in a parallel group: each rank owns its own slot pool and free figure, and a leader-only resize would desynchronise the pools; resize every rank together with a coordinated resize, or run one rank".into(),
            ));
        }
        match self.decoder.as_ref() {
            Some(decoder) => decoder.resize_expert_slots(target_free_bytes, reserve_mib),
            None => Err(crate::rust_decoder::ElasticRefused::from_parts(
                400,
                "this model has no hot-expert slot pool, so there is no VRAM to give back".to_string(),
            )),
        }
    }
    /// Starts a beam search (`use_beam_search`): `params.width` beams that share the prompt's KV blocks, pruned after every token
    /// by the summed log-probability (see `beam.rs` for the exact scoring). The finished hypotheses come out as token events
    /// through `take_beam_events` (`choice_index` = rank, best first), all at once when the search ends.
    ///
    /// Refused with `beam::REFUSED` (can never run) or `beam::BUSY` (try again later) in the error text instead of being queued
    /// into a state that cannot finish: the beams need `width` sequence slots and, in the worst case, their own KV tails.
    pub fn submit_beam(
        &mut self,
        request_id: String,
        prompt_tokens: Vec<i64>,
        max_tokens: usize,
        mut sampling: crate::sampling::SamplingParams,
        params: crate::beam::BeamParams,
    ) -> Result<i64, String> {
        use crate::beam::{BeamSearch, BUSY, MAX_BEAMS, REFUSED};
        if params.width == 0 || params.width > MAX_BEAMS {
            return Err(format!("{REFUSED}the beam width must be between 1 and {MAX_BEAMS}"));
        }
        if params.returned == 0 || params.returned > params.width {
            return Err(format!("{REFUSED}n must be between 1 and the beam width"));
        }
        if !params.length_penalty.is_finite() {
            return Err(format!("{REFUSED}length_penalty must be a finite number"));
        }
        // a width of one never forks, so it only needs the engines that watch every token to be absent
        let unsupported = if params.width > 1 {
            !self.supports_shared_choices()
        } else {
            self.draft.is_some() || self.mtp.is_some() || self.dspine.is_some()
        };
        if unsupported {
            return Err(format!(
                "{REFUSED}it needs a stateless model on a backend with KV block copy and no draft/MTP engine"
            ));
        }
        if sampling.logprobs.is_some() {
            return Err(format!("{REFUSED}logprobs are not available"));
        }
        if (sampling.repetition_penalty - 1.0).abs() > 1e-6
            || sampling.presence_penalty != 0.0
            || sampling.frequency_penalty != 0.0
            || sampling.dry_multiplier > 0.0
            || sampling.mirostat != 0
        {
            return Err(format!(
                "{REFUSED}repetition/presence/frequency penalties, DRY and mirostat change the distribution per beam and are not supported"
            ));
        }
        let slots = self.scheduler.cfg.max_num_seqs;
        if params.width > slots {
            return Err(format!("{REFUSED}a width of {} needs that many sequence slots, the server has {slots}", params.width));
        }
        let block_size = self.model.block_size();
        let needed = prompt_tokens.len().div_ceil(block_size) + params.width * (max_tokens.div_ceil(block_size) + 1);
        let usable = self.model.pool_blocks().saturating_sub(1);
        if needed > usable {
            return Err(format!(
                "{REFUSED}in the worst case it needs {needed} KV blocks (prompt plus {} beams of {max_tokens} tokens) and the pool has {usable}; lower max_tokens or the beam width",
                params.width
            ));
        }
        let reserved: usize = self.beams.values().map(|run| run.search.params().width).sum();
        if reserved + params.width > slots {
            return Err(format!("{BUSY}other beam searches hold {reserved} of the {slots} sequence slots; try again shortly"));
        }
        sampling.choices = 1;
        sampling.speculative = false;
        let leader = self.submit_with_sampling(request_id.clone(), prompt_tokens, max_tokens, sampling.clone())?;
        let mut finishing = sampling.stop_token_ids.clone();
        if !sampling.ignore_eos {
            finishing.extend(self.eos_ids.iter().copied());
        }
        let search = BeamSearch::new(params, leader, max_tokens, sampling.min_tokens, finishing);
        self.beam_seq.insert(leader, request_id.clone());
        self.beams.insert(request_id, BeamRun { search, sampling, cached: 0, leader });
        Ok(leader)
    }

    /// Runs a beam search to the end and returns the `n` best hypotheses, best first (it steps the whole runtime, so other
    /// requests make progress too). For library callers and tests; the server uses `submit_beam` and `take_beam_events`.
    pub fn run_beam_search(
        &mut self,
        request_id: &str,
        prompt_tokens: Vec<i64>,
        max_tokens: usize,
        sampling: crate::sampling::SamplingParams,
        mut params: crate::beam::BeamParams,
    ) -> Result<Vec<crate::beam::Hypothesis>, String> {
        params.keep_result = true;
        self.submit_beam(request_id.to_owned(), prompt_tokens, max_tokens, sampling, params)?;
        while self.beams.contains_key(request_id) {
            let progress = (self.batch_stats.forward_calls, self.beam_steps);
            self.step()?;
            if let Some(position) = self.beam_failures.iter().position(|(id, _)| id == request_id) {
                return Err(self.beam_failures.remove(position).1);
            }
            if progress == (self.batch_stats.forward_calls, self.beam_steps) && self.beams.contains_key(request_id) {
                self.cancel_request(request_id)?;
                return Err("scheduler could not make progress with the available KV pool".into());
            }
        }
        self.beam_outbox.remove(request_id);
        self.beam_results.remove(request_id).ok_or_else(|| "the beam search ended without a result".to_owned())
    }

    /// Requests whose finished beam hypotheses wait to be sent as token events.
    pub fn beam_outbox_requests(&self) -> Vec<String> {
        self.beam_outbox.keys().cloned().collect()
    }

    /// Up to `max` of the token events of a finished beam search, in order; the last event of the request has
    /// `request_finished` set.
    pub fn take_beam_events(&mut self, request_id: &str, max: usize) -> Vec<TokenEvent> {
        let Some(queue) = self.beam_outbox.get_mut(request_id) else {
            return Vec::new();
        };
        let take = max.min(queue.len());
        let events: Vec<TokenEvent> = queue.drain(..take).collect();
        if queue.is_empty() {
            self.beam_outbox.remove(request_id);
        }
        events
    }

    /// Beam searches that failed after they were accepted (the KV pool ran out while forking), with the reason. The runtime
    /// has already released their sequences.
    pub fn take_failures(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.beam_failures)
    }

    /// A beam is ready for the next search step when its KV covers every token and the logits that follow are in hand.
    fn beam_ready(&self, sid: i64) -> bool {
        self.pending_logits.contains_key(&sid)
            && self.scheduler.bm.get_table(sid).is_ok()
            && self
                .scheduler
                .sequences
                .get(&sid)
                .is_some_and(|s| s.state == "running" && s.swapped_blocks == 0 && s.num_computed == s.tokens.len())
    }

    /// Advances every beam search whose beams are all ready. A search that cannot continue (the pool ran out) fails alone.
    fn drive_beams(&mut self) {
        let mut requests: Vec<String> = self.beams.keys().cloned().collect();
        requests.sort();
        for request in requests {
            if let Err(error) = self.advance_beam(&request) {
                tracing::warn!("beam search {request} failed: {error}");
                let _ = self.cancel_request(&request);
                self.beam_failures.push((request, error));
            }
        }
    }

    fn advance_beam(&mut self, request: &str) -> Result<(), String> {
        let Some(mut run) = self.beams.remove(request) else {
            return Ok(());
        };
        let outcome = self.advance_beam_run(request, &mut run);
        // a finished search is gone; a running one stays, and so does a failed one until the caller cancels it
        if !(outcome.is_ok() && run.search.is_done()) {
            self.beams.insert(request.to_owned(), run);
        }
        outcome
    }

    fn advance_beam_run(&mut self, request: &str, run: &mut BeamRun) -> Result<(), String> {
        let old: Vec<i64> = run.search.alive.iter().map(|beam| beam.seq).collect();
        if !old.iter().all(|&sid| self.beam_ready(sid)) {
            return Ok(());
        }
        let vocab = self.model.vocab_size();
        let mut logits = Vec::with_capacity(old.len());
        for (beam, &sid) in run.search.alive.iter().zip(&old) {
            let mut row = self.pending_logits.get(&sid).cloned().ok_or("missing beam logits")?;
            if row.len() != vocab {
                return Err("LM head returned an invalid vocabulary row".into());
            }
            for &(id, bias) in &run.sampling.logit_bias {
                if let Some(value) = row.get_mut(id) {
                    *value += bias;
                }
            }
            let history = self.scheduler.sequences.get(&sid).map(|s| s.tokens.clone()).unwrap_or_default();
            crate::sampling::apply_generation_controls(&mut row, &run.sampling, &self.eos_ids, beam.tokens.len(), &history);
            logits.push(row);
            if let Some(sequence) = self.scheduler.sequences.get(&sid) {
                run.cached = run.cached.max(sequence.cached_prompt_tokens);
            }
        }
        self.beam_steps += 1;
        let selections = run.search.advance(&logits);
        drop(logits);
        if run.search.is_done() {
            for &sid in &old {
                self.beam_seq.remove(&sid);
                self.finish_choice(request, sid)?;
            }
            self.queue_beam_events(request, run);
            return Ok(());
        }
        // beams that no hypothesis continues give their blocks back first, so the forks have room
        let mut used = vec![false; old.len()];
        for selection in &selections {
            used[selection.parent] = true;
        }
        for (index, &sid) in old.iter().enumerate() {
            if !used[index] {
                self.beam_seq.remove(&sid);
                self.finish_choice(request, sid)?;
            }
        }
        // the first child continues its parent's sequence, further children fork it (before the parent moves on)
        let mut taken = vec![false; old.len()];
        let mut children = Vec::with_capacity(selections.len());
        for selection in &selections {
            if !taken[selection.parent] {
                taken[selection.parent] = true;
                children.push(old[selection.parent]);
            } else {
                let child = self.fork_sequence(old[selection.parent])?;
                self.beam_seq.insert(child, request.to_owned());
                children.push(child);
            }
        }
        for (index, (&sid, selection)) in children.iter().zip(&selections).enumerate() {
            run.search.set_seq(index, sid);
            self.pending_logits.remove(&sid);
            self.scheduler
                .sequences
                .get_mut(&sid)
                .ok_or("missing beam sequence")?
                .append_token(selection.token);
            self.scheduler.commit_decode(sid).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Turns the finished hypotheses into token events, one choice per hypothesis in rank order.
    fn queue_beam_events(&mut self, request: &str, run: &BeamRun) {
        let best = run.search.best();
        let mut queue = std::collections::VecDeque::new();
        let last_choice = best.len().saturating_sub(1);
        for (choice, hypothesis) in best.iter().enumerate() {
            let last = hypothesis.tokens.len().saturating_sub(1);
            for (index, &token) in hypothesis.tokens.iter().enumerate() {
                let finished = index == last;
                queue.push_back(TokenEvent {
                    request_id: request.to_owned(),
                    sequence_id: run.leader,
                    token_id: token,
                    finished,
                    finish_reason: finished.then_some(hypothesis.finish_reason),
                    logprobs: None,
                    cached_prompt_tokens: run.cached,
                    id_slot: None,
                    choice_index: choice,
                    request_finished: finished && choice == last_choice,
                    diffusion_stats: None,
                    timed_out: false,
                });
            }
        }
        if run.search.params().keep_result {
            self.beam_results.insert(request.to_owned(), best);
        }
        self.beam_outbox.insert(request.to_owned(), queue);
    }

    /// Group-wide recurrent decision: the leader's own layers say nothing
    /// about later stages. From the capabilities exchanged at start-up; a single
    /// decoder (or a group that has not exchanged, in tests) falls back to its own.
    fn group_recurrent(&self, decoder: &crate::rust_decoder::RustDecoder) -> bool {
        match decoder.par_ctx().and_then(|par| par.caps()) {
            Some(caps) => caps.any_recurrent,
            None => decoder.has_recurrent_state(),
        }
    }

    fn group_checkpoints(&self, decoder: &crate::rust_decoder::RustDecoder) -> bool {
        match decoder.par_ctx().and_then(|par| par.caps()) {
            Some(caps) => caps.all_checkpoints && decoder.step_checkpoints_supported(),
            None => decoder.step_checkpoints_supported(),
        }
    }

    /// Release a finished/cancelled/preempted sequence's held snapshot on every
    /// rank: no rollback will ever name it again, workers must not keep it.
    fn release_sequence_state(&mut self, first: i64) {
        self.held_firsts.remove(&first);
        if let Some(decoder) = &self.decoder {
            // only a group with recurrent layers ever holds anything to release;
            // other models must not pay a broadcast per finished request
            if decoder.is_parallel() && self.group_recurrent(decoder) {
                decoder.release_sequence_state_group(first);
                decoder.clear_step_checkpoints(first);
            }
        }
    }

    fn finish_choice(&mut self, request: &str, sid: i64) -> Result<(), String> {
        if let Some(first) = self.scheduler.sequences.get(&sid).and_then(|s| s.blocks.first()).map(|b| *b as i64) {
            self.release_sequence_state(first);
        }
        self.record_slot(sid);
        self.scheduler.release(sid).map_err(|e| e.to_string())?;
        self.scheduler.sequences.remove(&sid);
        self.pending_logits.remove(&sid);
        self.constraints.remove(&sid);
        if let Some(ids) = self.scheduler.requests.get_mut(request) {
            ids.retain(|id| *id != sid);
        }
        if self
            .scheduler
            .requests
            .get(request)
            .is_some_and(Vec::is_empty)
        {
            self.scheduler.requests.remove(request);
        }
        Ok(())
    }
    /// Fork only after the complete prompt has been computed once. Full blocks are
    /// immutable shared cache entries; each writable tail gets its own physical block.
    fn fork_prompt_choices(&mut self, source: i64) -> Result<(), String> {
        let Some(mut followers) = self.pending_choices.remove(&source) else {
            return Ok(());
        };
        let leader = self
            .scheduler
            .sequences
            .get(&source)
            .ok_or("missing choice leader")?;
        let prompt_len = leader.prefill_target;
        let cached = leader.cached_prompt_tokens;
        let request = leader.req_id.clone();
        let block_size = self.model.block_size();
        let full = prompt_len / block_size;
        let partial = !prompt_len.is_multiple_of(block_size);
        let blocks = self
            .scheduler
            .bm
            .get_table(source)
            .map_err(|e| e.to_string())?
            .blocks
            .clone();
        let logits = self
            .pending_logits
            .get(&source)
            .ok_or("missing shared prompt logits")?
            .clone();
        for mut follower in followers.drain(..) {
            let id = follower.seq_id;
            let tail = self
                .scheduler
                .bm
                .get_table(id)
                .map_err(|e| e.to_string())?
                .blocks
                .first()
                .copied()
                .ok_or("missing reserved choice tail")?;
            self.scheduler
                .bm
                .get_table_mut(id)
                .map_err(|e| e.to_string())?
                .blocks
                .clear();
            for &block in blocks.iter().take(full) {
                self.scheduler
                    .bm
                    .claim_block_for(id, block as i64)
                    .map_err(|e| e.to_string())?;
            }
            self.scheduler
                .bm
                .get_table_mut(id)
                .map_err(|e| e.to_string())?
                .blocks
                .push(tail);
            if partial {
                let old = *blocks.get(full).ok_or("missing shared prompt tail block")?;
                self.copy_prompt_block(old, tail)?;
            }
            self.scheduler
                .bm
                .get_table_mut(id)
                .map_err(|e| e.to_string())?
                .num_tokens = prompt_len as i64;
            follower.num_computed = prompt_len;
            follower.cached_prompt_tokens = cached;
            follower.blocks = self
                .scheduler
                .bm
                .get_table(id)
                .map_err(|e| e.to_string())?
                .blocks
                .clone();
            self.pending_logits.insert(id, logits.clone());
            self.scheduler
                .requests
                .get_mut(&request)
                .ok_or("missing grouped request")?
                .push(id);
            self.scheduler.waiting.push_back(id);
            self.scheduler.sequences.insert(id, follower);
        }
        Ok(())
    }
    /// `copy_prompt_block` for models whose layers differ in KV geometry: every layer that owns a cache is copied with its own layout.
    fn copy_prompt_block_layered(&mut self, src: usize, dst: usize) -> Result<(), String> {
        let cfg = self.model.config().clone();
        let (fmt_k, fmt_v) = self.model.kv_formats();
        let layout = self.model.kv_pool_layout();
        let slots = self.model.pool_blocks() * self.model.block_size();
        let (pool_blocks, block_size) = (self.model.pool_blocks(), self.model.block_size());
        if src >= pool_blocks || dst >= pool_blocks {
            return Err("invalid shared KV block geometry".into());
        }
        for l in (0..cfg.layers).filter(|&l| cfg.layer_kv_source(l).is_none()) {
            let heads = cfg.layer_kv_heads(l);
            for (cache, fmt, dim, offset, words) in [
                (&mut self.key, fmt_k, cfg.layer_head_dim(l), layout.key_offsets[l], layout.key_words[l]),
                (&mut self.value, fmt_v, cfg.layer_value_dim(l), layout.value_offsets[l], layout.value_words[l]),
            ] {
                let regions = crate::kv_format::KvLayout::new(fmt, slots, heads, dim)
                    .block_regions(block_size)
                    .ok_or_else(|| format!("shared choices need KV blocks of whole words for {}", fmt.name()))?;
                let region = cache.get_mut(offset..offset + words).ok_or("shared KV buffer does not match layer geometry")?;
                copy_cache_regions(region, src, dst, pool_blocks, 1, words, &regions)?;
            }
        }
        Ok(())
    }

    fn copy_prompt_block(&mut self, src: usize, dst: usize) -> Result<(), String> {
        if let Some(d) = self.decoder.as_ref() {
            // the indexer keys of sparse-attention layers live beside the KV pools
            d.dsa_copy_block(src, dst);
        }
        if !self.model.config().uniform_geometry() {
            return self.copy_prompt_block_layered(src, dst);
        }
        if let Some(result) = self.decoder.as_ref().and_then(|d| d.device_kv_copy(src, dst)) {
            return result;
        }
        let generic = !matches!(self.model.kv_kind(), 1 | 2);
        let region_sets = if generic {
            [self.kv_block_regions(true)?, self.kv_block_regions(false)?]
        } else {
            [Vec::new(), Vec::new()]
        };
        let cfg = self.model.config();
        let (fmt_k, fmt_v) = self.model.kv_formats();
        for (index, (cache, dim, fmt)) in [
            (&mut self.key, cfg.head_dim, fmt_k),
            (&mut self.value, cfg.value_dim, fmt_v),
        ]
        .into_iter()
        .enumerate()
        {
            let kv = cfg.kv_heads * dim;
            if generic {
                let slots = self.model.pool_blocks() * self.model.block_size();
                let layer_words = fmt.layer_words(slots, cfg.kv_heads, dim);
                let pool_blocks = self.model.pool_blocks();
                copy_cache_regions(cache, src, dst, pool_blocks, cfg.kv_layers(), layer_words, &region_sets[index])?;
                continue;
            }
            let scales = if self.model.kv_kind() == 2 {
                let group = if dim.is_multiple_of(32) { 32 } else { dim };
                self.model.block_size() * (kv / group)
            } else {
                0
            };
            copy_cache_block(
                cache,
                src,
                dst,
                self.model.pool_blocks(),
                cfg.kv_layers(),
                self.model.block_size() * kv,
                scales,
            )?;
        }
        Ok(())
    }

    /// The pieces of block `block` in the host arrays.
    fn host_block_pieces(&self, block: usize) -> Result<crate::kv_blocks::BlockPieces, String> {
        // layer by layer: a model with layers that have no cache of their own (the recurrent layers of Qwen3.5 and the hybrids) or with a
        // different geometry per layer has a pool that is not `layers` equal slices
        let cfg = self.model.config();
        let (fmt_k, fmt_v) = self.model.kv_formats();
        let slots = self.model.pool_blocks() * self.model.block_size();
        let layout = self.model.kv_pool_layout_for(cfg);
        let mut out = crate::kv_blocks::BlockPieces { keys: Vec::new(), values: Vec::new() };
        for layer in 0..cfg.kv_layers() {
            if layout.key_words.get(layer).copied().unwrap_or(0) == 0 {
                continue;
            }
            let heads = cfg.layer_kv_heads(layer);
            for (pieces, fmt, dim, start) in [
                (&mut out.keys, fmt_k, cfg.layer_head_dim(layer), layout.key_offsets[layer]),
                (&mut out.values, fmt_v, cfg.layer_value_dim(layer), layout.value_offsets[layer]),
            ] {
                let regions = crate::kv_format::KvLayout::new(fmt, slots, heads, dim)
                    .block_regions(self.model.block_size())
                    .ok_or_else(|| format!("shared choices need KV blocks of whole words for {}", fmt.name()))?;
                pieces.extend(regions.iter().map(|&(offset, per_block)| (start + offset + block * per_block, per_block)));
            }
        }
        Ok(out)
    }
    /// Export the KV data of a block (all layers, keys and values) to host memory.
    fn kv_export_block(&mut self, block: usize) -> Result<Vec<u8>, String> {
        let mut data = match self.decoder.as_ref().and_then(|d| d.device_kv_export(block)) {
            Some(result) => result?,
            None => crate::kv_blocks::host_export(&self.key, &self.value, &self.host_block_pieces(block)?)?,
        };
        if let Some(d) = self.decoder.as_ref() {
            d.dsa_export_block(block, &mut data);
        }
        Ok(data)
    }
    fn kv_import_block(&mut self, block: usize, data: &[u8]) -> Result<(), String> {
        // sparse-attention layers append their indexer keys to an exported block
        let extra = self.decoder.as_ref().map_or(0, |d| d.dsa_block_bytes());
        let (data, tail) = data.split_at(data.len().saturating_sub(extra));
        if extra > 0 {
            if let Some(d) = self.decoder.as_ref() {
                d.dsa_import_block(block, tail);
            }
        }
        if let Some(result) = self.decoder.as_ref().and_then(|d| d.device_kv_import(block, data)) {
            return result;
        }
        let pieces = self.host_block_pieces(block)?;
        crate::kv_blocks::host_import(&mut self.key, &mut self.value, &pieces, data)
    }
    /// Drops the scheduler's disk index entries whose files the spill thread deleted to make room (called every step),
    /// and corrects the disk index for the writes that settle now: a queued checkpoint joins the index only once its
    /// file is there, a failed write never does (and the settle counter keeps `state_writes_settled` from waiting).
    fn drain_state_evictions(&mut self) {
        if !self.state_pending_on_disk.is_empty() {
            let pending: Vec<u64> = self.state_pending_on_disk.keys().copied().collect();
            for hash in pending {
                if self.kv_tier.has_state(hash) {
                    if let Some(tokens) = self.state_pending_on_disk.remove(&hash) {
                        self.state_on_disk.insert(hash);
                        self.scheduler.note_checkpoint_on_disk(hash, tokens);
                    }
                } else if self.kv_tier.state_writes_settled() {
                    // every queued write settled and this file is not there: the write failed, the index stays clean
                    self.state_pending_on_disk.remove(&hash);
                }
            }
        }
        let Some(rx) = self.state_evictions_rx.as_ref() else { return };
        let mut batches: Vec<Vec<u64>> = Vec::new();
        while let Ok(batch) = rx.try_recv() {
            batches.push(batch);
        }
        for batch in batches {
            for hash in batch {
                self.scheduler.forget_checkpoint_on_disk(hash);
                self.state_on_disk.remove(&hash);
            }
        }
    }

    /// A prompt that starts like an earlier one on a model with recurrent layers: its first block becomes a private copy of the cached one
    /// (the decoder keeps the recurrent state under the id of that block, and other sequences may share the cached block), and the state
    /// the earlier prompt had at that point goes back in. Runs right after the scheduler admitted the sequence, before any forward pass.
    fn restore_state_checkpoints(&mut self, step: &mut crate::scheduler::ScheduledStep) -> Result<(), String> {
        self.drain_state_evictions();
        if !self.scheduler.cfg.state_checkpoints {
            return Ok(());
        }
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) {
            // a checkpoint's bytes live on the leader's stage only; restoring them
            // would leave the other stages on a wrong state. Sequences read their
            // prompt in full instead (the plain way, always correct).
            return Ok(());
        }
        let pending: Vec<(i64, u64, i64, i64)> =
            self.scheduler.sequences.iter().filter_map(|(sid, seq)| seq.state_restore.map(|(hash, shared, own)| (*sid, hash, shared, own))).collect();
        for (sid, hash, shared, own) in pending {
            if !self.state_ckpts.contains(hash) {
                self.load_state_checkpoint(hash);
            }
            // every way out of this loop settles the shared block in one place: success frees it below, the rest go
            // through `reset_sequence_full_read` (which calls `abandon_state_restore`)
            if !self.state_ckpts.contains(hash) {
                // the file is gone or broken (deleted to make room, another server on the folder, a bad disk): this request
                // reads the prompt in full instead of failing; the index entry goes with the file
                tracing::warn!("state checkpoint {hash:016x} is not available any more; sequence {sid} reads its prompt in full");
                self.scheduler.forget_checkpoint_on_disk(hash);
                self.state_on_disk.remove(&hash);
                self.scheduler.reset_sequence_full_read(sid).map_err(|e| e.to_string())?;
                step.prefill.retain(|p| p.0 != sid);
                step.decode.retain(|d| *d != sid);
                step.verify.retain(|v| v.0 != sid);
                continue;
            }
            let memory_only = self.reload_memory_only;
            let bytes = if memory_only {
                match self.kv_export_block(shared as usize) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        tracing::warn!("cached first block of sequence {sid} unavailable ({error}); it reads its prompt in full");
                        self.scheduler.reset_sequence_full_read(sid).map_err(|e| e.to_string())?;
                        step.prefill.retain(|p| p.0 != sid);
                        step.decode.retain(|d| *d != sid);
                        step.verify.retain(|v| v.0 != sid);
                        continue;
                    }
                }
            } else {
                match self.kv_export_block(shared as usize) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        tracing::warn!("cached first block of sequence {sid} unavailable ({error}); it reads its prompt in full");
                        self.scheduler.reset_sequence_full_read(sid).map_err(|e| e.to_string())?;
                        step.prefill.retain(|p| p.0 != sid);
                        step.decode.retain(|d| *d != sid);
                        step.verify.retain(|v| v.0 != sid);
                        continue;
                    }
                }
            };
            if let Err(error) = self.kv_import_block(own as usize, &bytes) {
                tracing::warn!("copying the cached first block of sequence {sid} failed ({error}); it reads its prompt in full");
                self.scheduler.reset_sequence_full_read(sid).map_err(|e| e.to_string())?;
                step.prefill.retain(|p| p.0 != sid);
                step.decode.retain(|d| *d != sid);
                step.verify.retain(|v| v.0 != sid);
                continue;
            }
            self.scheduler.free_block(shared);
            let (cached, _tokens) = match self.state_ckpts.take_copy(hash) {
                Some(cached) => cached,
                None => {
                    // the shared block was given back above; only the table still has to go (the pending restore is
                    // already settled, so `reset_sequence_full_read` frees nothing twice)
                    tracing::warn!("state checkpoint {hash:016x} vanished while restoring sequence {sid}; it reads its prompt in full");
                    self.scheduler.reset_sequence_full_read(sid).map_err(|e| e.to_string())?;
                    step.prefill.retain(|p| p.0 != sid);
                    step.decode.retain(|d| *d != sid);
                    step.verify.retain(|v| v.0 != sid);
                    continue;
                }
            };
            let snapshot = cached.restore_exact();
            if let Err(error) = Self::decoder(&self.decoder).and_then(|d| d.restore_state(own, &snapshot)) {
                tracing::warn!("restoring the state of sequence {sid} failed ({error}); it reads its prompt in full");
                if let Some(seq) = self.scheduler.sequences.get_mut(&sid) {
                    seq.state_restore = None;
                }
                self.scheduler.reset_sequence_full_read(sid).map_err(|e| e.to_string())?;
                step.prefill.retain(|p| p.0 != sid);
                step.decode.retain(|d| *d != sid);
                step.verify.retain(|v| v.0 != sid);
                continue;
            }
            self.scheduler.note_state_restored(_tokens);
            if let Some(seq) = self.scheduler.sequences.get_mut(&sid) {
                seq.state_restore = None;
            }
        }
        Ok(())
    }
    /// A prompt chunk ended on the block boundary that was worth keeping: copy the recurrent state of that sequence out. For a
    /// request without a `cache_salt` the exact state also goes to the disk tier, through the spill thread (bounded queue): file
    /// I/O must never delay a token, and encoding a large state must not sit on the step thread either, so only the snapshot copy
    /// happens here and the bytes are built on the writer thread (the job carries the exact snapshot bytes).
    fn take_state_checkpoints(&mut self) -> Result<(), String> {
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) {
            // see restore_state_checkpoints: no checkpoint is taken from one stage
            // of a split model, so none is ever restored on the others
            self.scheduler.take_ckpt_wanted();
            return Ok(());
        }
        let compress = crate::rust_decoder::state_tier_enabled();
        for (sid, hash, tokens) in self.scheduler.take_ckpt_wanted() {
            let Some(first) = self.scheduler.sequences.get(&sid).and_then(|seq| seq.blocks.first().copied()) else { continue };
            let salted = self.scheduler.sequences.get(&sid).is_some_and(|seq| seq.prefix_salt != 0);
            // a checkpoint at or after the first placeholder token names a picture: such a
            // state only belongs to this same picture (its chain hash mixes the item hash in),
            // so it stays in RAM; a checkpoint before it is plain text and may go to disk
            let first_media = self.scheduler.sequences.get(&sid).map_or(usize::MAX, |seq| seq.first_media_pos());
            let has_media = tokens > first_media;
            let Some(snapshot) = Self::decoder(&self.decoder)?.snapshot_state(first as i64)? else { continue };
            if !salted && !has_media && self.kv_tier.dir().is_some() {
                // exact bytes only (the file format); the spill thread encodes and writes them. The disk index is
                // only corrected when the write settles (see `drain_state_evictions`): it is not updated here.
                let exact = crate::rust_decoder::CachedSequenceSnapshot::encode_exact(&snapshot);
                let job = SpillJob { hash, parent: 0, tokens: Vec::new(), bytes: Vec::new(), state_job: Some((self.state_fingerprint(), tokens, exact)) };
                let queued = self.spill_tx.as_ref().is_some_and(|queue| queue.try_push(job));
                if queued {
                    self.kv_tier.note_state_queued();
                    self.state_pending_on_disk.insert(hash, tokens);
                } else {
                    tracing::warn!("could not queue the recurrent-state checkpoint {hash:016x} for the disk tier (queue full or tier off); it stays in RAM only");
                }
            }
            if compress {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("FLLM_STATE_TIER is on: the state copies of recurrent layers are rounded to 8 bits, so an answer that continues from one can differ from a full read (off: exact copies, about four times the memory each)"));
            }
            let cached = crate::rust_decoder::CachedSequenceSnapshot::compress_resting(snapshot, compress);
            let bytes = cached.bytes();
            let group = {
                let seq = self.scheduler.sequences.get(&sid);
                match seq {
                    Some(seq) if !seq.tokens.is_empty() => {
                        let root = crate::scheduler::prefix_seed() ^ seq.prefix_salt;
                        let first_block: Vec<i64> = seq.tokens.iter().take(self.scheduler.cfg.block_size).copied().collect();
                        let items: Vec<(usize, u64)> = seq.media_item_hashes.iter().copied().filter(|(pos, _)| *pos < self.scheduler.cfg.block_size).collect();
                        crate::scheduler::chain_hashes(&seq.tokens, 1, self.scheduler.cfg.block_size, root, &items).first().copied().unwrap_or_else(|| crate::mem::prefix_cache::PrefixCache::hash_chain(root, &first_block))
                    }
                    _ => hash,
                }
            };
            for gone in self.state_ckpts.insert_grouped(hash, group, tokens, bytes, cached) {
                self.scheduler.forget_checkpoint(gone);
            }
            self.scheduler.note_checkpoint(hash, tokens);
        }
        Ok(())
    }

    /// The identity a recurrent-state file is written under and read back with (weights plus KV geometry, see `mem::state_disk`).
    pub fn state_fingerprint(&self) -> String {
        let weights = if self.cache_weights.is_empty() { self.kv_fingerprint() } else { format!("{}|{}", self.cache_weights, self.kv_fingerprint()) };
        crate::mem::state_disk::fingerprint(&weights)
    }

    /// Reads the checkpoint of `hash` back from the disk tier into RAM (exact), so the next prompt that starts there restores it
    /// instead of reading the prompt again. A missing, foreign or broken file is logged and leaves the prompt to a full read.
    fn load_state_checkpoint(&mut self, hash: u64) -> bool {
        if self.state_ckpts.contains(hash) {
            return true;
        }
        match crate::mem::state_disk::read(&self.kv_tier, &self.state_fingerprint(), hash) {
            Ok(file) => match crate::rust_decoder::CachedSequenceSnapshot::decode_exact(&file.payload) {
                Ok(snapshot) => {
                    let bytes = snapshot.bytes();
                    let cached = crate::rust_decoder::CachedSequenceSnapshot::Exact(snapshot);
                    for gone in self.state_ckpts.insert(hash, file.tokens, bytes, cached) {
                        self.scheduler.forget_checkpoint(gone);
                    }
                    self.scheduler.note_checkpoint(hash, file.tokens);
                    true
                }
                Err(error) => {
                    tracing::warn!("state checkpoint {hash:016x} from disk refused: {error}");
                    false
                }
            },
            Err(error) => {
                if error != "no state file" {
                    tracing::warn!("{error}");
                }
                false
            }
        }
    }
    /// Carry out the swap traffic of the scheduler: exports first (the freed blocks may be rewritten by this step's forward pass), then
    /// imports into the newly allocated blocks.
    fn carry_out_swaps(&mut self) -> Result<(), String> {
        let work = self.scheduler.take_swaps();
        for (sid, blocks) in work.out {
            let mut data = Vec::with_capacity(blocks.len());
            for block in blocks {
                data.push(self.kv_export_block(block)?);
            }
            self.swap_out_blocks += data.len() as u64;
            self.swap_store.insert(sid, data);
        }
        for sid in work.dropped {
            self.swap_store.remove(&sid);
        }
        for (sid, blocks) in work.into {
            let data = self.swap_store.remove(&sid).ok_or("swapped KV data is missing")?;
            if data.len() != blocks.len() {
                return Err("swapped KV data does not match the new blocks".into());
            }
            self.swap_in_blocks += data.len() as u64;
            for (block, bytes) in blocks.into_iter().zip(data) {
                self.kv_import_block(block, &bytes)?;
            }
        }
        Ok(())
    }
    /// Block copy on an accelerator is verified once on the device itself: copy block 0 to block 1 and compare the exports. A failure
    /// (or a backend without the operations) keeps n > 1 and swapping off for this run.
    fn device_fork_self_check(&mut self) -> bool {
        if self.model.pool_blocks() < 3 {
            return false;
        }
        let check = (|| -> Result<bool, String> {
            let Some(copied) = self.decoder.as_ref().and_then(|d| d.device_kv_copy(0, 1)) else { return Ok(false) };
            copied?;
            let a = self.kv_export_block(0)?;
            let b = self.kv_export_block(1)?;
            let c = self.kv_export_block(2)?;
            self.kv_import_block(2, &a)?;
            Ok(a == b && self.kv_export_block(2)? == a && c.len() == a.len())
        })();
        match check {
            Ok(true) => true,
            Ok(false) => false,
            Err(e) => {
                eprintln!("[fllm-rs] KV block copy is not available on this device ({e}); n > 1 and swap preemption stay off");
                false
            }
        }
    }

    /// `(offset, words per block)` of the regions of a key (`true`) or value pool block.
    fn kv_block_regions(&self, key: bool) -> Result<Vec<(usize, usize)>, String> {
        let cfg = self.model.config();
        let (fmt_k, fmt_v) = self.model.kv_formats();
        let (fmt, dim) = if key { (fmt_k, cfg.head_dim) } else { (fmt_v, cfg.value_dim) };
        let slots = self.model.pool_blocks() * self.model.block_size();
        crate::kv_format::KvLayout::new(fmt, slots, cfg.kv_heads, dim)
            .block_regions(self.model.block_size())
            .ok_or_else(|| format!("shared choices need KV blocks of whole words for {}", fmt.name()))
    }

    /// Whether KV blocks can be copied and exported on this backend, which `n > 1` and preemption by swap need.
    pub fn kv_block_ops_available(&self) -> bool {
        self.fork_ok
    }
    /// Sequences preempted so far, and the KV blocks swapped out to and back in from host memory.
    /// Empties the prefix cache; returns how many entries it held.
    /// Runs a few synthetic requests before the first real one, so that what an accelerator builds on first use exists when the server answers:
    /// a CUDA graph for every decode batch size a server of `--max-seqs` sequences can reach, the plans and kernels of the prompt chunks of 128 to
    /// 2048 tokens, and the sampler. vLLM and SGLang do the same at start-up; without it the first requests of a fresh server paid for that (an A100,
    /// 40 users: the first run of a cell was 12 % slower than the second). Nothing of it stays: the prefix cache is cleared and the counters are
    /// put back. `FLLM_WARMUP=0` skips it; the host CPU path skips it itself. Returns the number of requests run.
    pub fn warm_up(&mut self) -> Result<usize, String> {
        if std::env::var("FLLM_WARMUP").is_ok_and(|v| matches!(v.as_str(), "0" | "off" | "false")) {
            return Ok(0);
        }
        if !self.decoder.as_ref().is_some_and(|d| d.uses_accelerator()) {
            return Ok(0);
        }
        self.run_warm_up()
    }

    fn run_warm_up(&mut self) -> Result<usize, String> {
        if !self.scheduler.requests.is_empty() {
            return Ok(0);
        }
        let saved = self.batch_stats;
        let max_seqs = self.scheduler.cfg.max_num_seqs.max(1);
        let room = self.model.max_context();
        // ordinary token ids: the special ones sit at the end of the vocabulary, the first few hundred are control bytes in most of them
        let vocab = self.model.config().vocab as i64;
        let (base, span) = if vocab > 1000 { (100, (vocab / 2).min(20_000)) } else { (1, (vocab / 2).max(4)) };
        // (requests at once, prompt tokens each, new tokens each, sampled)
        let mut plan: Vec<(usize, usize, usize, bool)> = Vec::new();
        for rows in crate::rust_decoder::graph_warm_sizes(max_seqs) {
            plan.push((rows, 8, 4, false));
        }
        plan.push((1, 8, 4, true));
        plan.push((max_seqs.min(16), 8, 4, true));
        let budget = self.scheduler.cfg.max_num_batched_tokens.max(1);
        // many prompts at once: a prompt chunk made of several sequences (block tables, attention work space and scratch grow with them), then
        // decoding all of them together
        for prompt_len in [150usize, 1000] {
            let count = (budget / prompt_len).clamp(1, max_seqs);
            if count > 1 && prompt_len + 4 <= room {
                plan.push((count, prompt_len, 4, false));
            }
        }
        for tokens in crate::rust_decoder::PREFILL_GRAPH_BUCKETS {
            if tokens + 8 <= room && tokens <= budget {
                plan.push((1, tokens, 1, false));
            }
        }
        let mut ran = 0usize;
        let mut serial = 0i64;
        for (count, prompt_len, new_tokens, sampled) in plan {
            let mut ids = Vec::new();
            for _ in 0..count {
                if prompt_len + new_tokens > room {
                    break;
                }
                serial += 1;
                // distinct prompts (no prefix hit, no shared blocks), token ids far from the special ones
                let prompt: Vec<i64> = (0..prompt_len as i64).map(|j| base + (serial * 131 + j * 17) % span).collect();
                let id = format!("__warmup_{serial}");
                let sampling = crate::sampling::SamplingParams {
                    temperature: if sampled { 0.7 } else { 0.0 },
                    top_p: if sampled { 0.9 } else { 1.0 },
                    ignore_eos: true,
                    ..Default::default()
                };
                if self.submit_with_sampling(id.clone(), prompt, new_tokens, sampling).is_ok() {
                    ids.push(id);
                }
            }
            let mut rounds = 0usize;
            while ids.iter().any(|id| self.scheduler.requests.contains_key(id)) && rounds < 4096 {
                rounds += 1;
                match self.step() {
                    Ok(_) => {}
                    Err(error) => {
                        for id in &ids {
                            let _ = self.cancel_request(id);
                        }
                        self.batch_stats = saved;
                        let _ = self.clear_prefix_cache();
                        return Err(format!("warm-up step failed: {error}"));
                    }
                }
            }
            for id in &ids {
                if self.scheduler.requests.contains_key(id) {
                    let _ = self.cancel_request(id);
                }
            }
            ran += ids.len();
        }
        let _ = self.clear_prefix_cache();
        self.batch_stats = saved;
        Ok(ran)
    }

    pub fn clear_prefix_cache(&mut self) -> Result<usize, String> {
        let dropped = self.scheduler.clear_prefix_cache().map_err(|e| e.to_string())?;
        self.state_ckpts.clear();
        self.state_on_disk.clear();
        self.save_pins();
        Ok(dropped)
    }

    /// The chain hashes of the blocks the prefix cache holds, newest first
    /// (`GET /admin/prefix-blocks` for the router). Empty when the cache is off.
    pub fn prefix_block_hashes(&self) -> Vec<u64> {
        match self.scheduler.pc.as_ref() {
            None => Vec::new(),
            Some(pc) => pc.entries_lru().into_iter().map(|entry| entry.chain_hash).collect(),
        }
    }

    /// The prefix block size of this runtime (for /admin/prefix-blocks and the router).
    pub fn prefix_block_size(&self) -> usize {
        self.scheduler.cfg.block_size.max(1)
    }

    /// What the prefix cache holds, for `GET /admin/prefix-cache`.
    pub fn prefix_cache_report(&self) -> serde_json::Value {
        let hits = self.scheduler.prefix_cache_hits;
        // a model with recurrent layers: how many prompt starts came from a state checkpoint and what the checkpoints weigh
        let raw_bytes: usize = self.state_ckpts.values().map(crate::rust_decoder::CachedSequenceSnapshot::raw_bytes).sum();
        let bytes = self.state_ckpts.bytes();
        let ratio = if bytes > 0 { raw_bytes as f64 / bytes as f64 } else { 1.0 };
        let states = serde_json::json!({
            "enabled": self.scheduler.cfg.state_checkpoints,
            "compressed_tier": crate::rust_decoder::state_tier_enabled(),
            "entries": self.state_ckpts.len(),
            "bytes": bytes,
            "raw_bytes": raw_bytes,
            "compression_ratio": ratio,
            "budget_bytes": self.state_ckpts.budget(),
            "hits": self.scheduler.state_cache_hits,
            "tokens_skipped": self.scheduler.state_cache_tokens,
            "stored": self.state_ckpts.stored,
            "evicted": self.state_ckpts.evicted,
        });
        match self.scheduler.pc.as_ref() {
            None => serde_json::json!({"enabled": false, "hits": hits, "state_checkpoints": states}),
            Some(pc) => serde_json::json!({
                "state_checkpoints": states,
                "enabled": self.scheduler.cfg.prefix_cache,
                "entries": pc.len(),
                "pinned": pc.pinned_len(),
                "hits": hits,
                "blocks": pc.entries_lru().iter().map(|entry| serde_json::json!({
                    "hash": format!("{:016x}", entry.chain_hash),
                    "tokens": entry.tokens.len(),
                })).collect::<Vec<_>>(),
                "tree": pc.tree_snapshot(),
            }),
        }
    }

    pub fn preemption_stats(&self) -> (u64, u64, u64) {
        (self.scheduler.preemptions, self.swap_out_blocks, self.swap_in_blocks)
    }

    /// Scheduler settings (policy, watermark, prefill limits); change them before the first request.
    pub fn scheduler_config_mut(&mut self) -> &mut SchedulerConfig {
        &mut self.scheduler.cfg
    }

    /// Abort the requests whose `timeout` has passed and return their ids; their KV blocks are released.
    /// Diffusion sessions carry the same deadline (set at submission from `timeout_secs`).
    pub fn expire_requests(&mut self) -> Vec<String> {
        let mut expired = self.scheduler.expired_requests(Instant::now());
        // Diffusion sessions finish here with a `timed_out` finish event (the server answers 408),
        // like a scheduler timeout, instead of vanishing through cancel_request with a bare error.
        let diffusion_expired = self.expire_diffusion();
        expired.extend(diffusion_expired);
        expired.sort();
        expired.dedup();
        for id in &expired {
            let _ = self.cancel_request(id);
            if let Some(metrics) = &self.metrics {
                metrics.timeout();
            }
        }
        expired
    }

    /// Request ids the scheduler still holds (for tests that cancel everything left at the end).
    #[cfg(test)]
    pub(crate) fn active_request_ids(&self) -> Vec<String> {
        self.scheduler.requests.keys().cloned().collect()
    }

    pub fn active_requests(&self) -> usize {
        // a finished beam search still has events to hand out; diffusion sessions run beside the scheduler but
        // never in the same step (see `step`)
        self.scheduler.requests.len()
            + self.beam_outbox.len()
            + self.diffusion.as_ref().map_or(0, |d| d.queue.iter().filter(|s| !s.finished).count())
    }

    /// Switch jump-forward decoding on (`Some`) or off (`None`). It applies to grammar-constrained sequences only; see
    /// `structured::JumpForward` for the rules and `docs/server-api.md` (Jump-forward decoding) for what it does and does not change.
    pub fn set_jump_forward(&mut self, jump: Option<std::sync::Arc<crate::structured::JumpForward>>) {
        self.jump_forward = jump;
    }

    /// After a sampled token of a constrained sequence: if the grammar forces the next bytes, append them as tokens (events like
    /// sampled ones) and send the sequence back to prefill so that one forward pass computes the KV entries of the sampled token and
    /// all forced tokens and returns the logits for the token after them. Nothing changes for sequences that cannot jump safely.
    fn jump_forward_after(&mut self, sid: i64, last: i64, events: &mut Vec<TokenEvent>) -> Result<(), String> {
        /// Tokens worth of KV blocks that must be free before a jump is tried.
        const RESERVE: usize = 1024;
        let Some(jump) = self.jump_forward.clone() else {
            return Ok(());
        };
        // Draft models, MTP, DSpine, and speculative heads keep per-token state of their own that forced tokens would bypass.
        if self.draft.is_some() || self.mtp.is_some() || self.spec_head.is_some() || self.dspine.is_some() {
            return Ok(());
        }
        let Some(sequence) = self.scheduler.sequences.get(&sid) else {
            return Ok(());
        };
        let s = &sequence.sampling;
        // Settings whose per-token effect is not a pure function of the one allowed token decide by plain decoding.
        if !sequence.constrained
            || sequence.has_media
            || s.choices != 1
            || s.mirostat != 0
            || s.logprobs.is_some()
            || !s.logit_bias.is_empty()
            || !s.allowed_token_ids.is_empty()
            || !s.bad_word_ids.is_empty()
            || sequence.output_len < s.min_tokens
        {
            return Ok(());
        }
        let remaining = sequence.remaining_max();
        if remaining == 0 {
            return Ok(());
        }
        let bm = &self.scheduler.bm;
        let needed = bm.num_blocks_needed(sid, remaining.min(RESERVE) as i64).map_err(|e| e.to_string())?;
        if needed > bm.allocator.available() {
            return Ok(());
        }
        let Some(matcher) = self.constraints.get_mut(&sid) else {
            return Ok(());
        };
        let forced = jump.plan(matcher, last as u32, remaining);
        if forced.is_empty() {
            return Ok(());
        }
        let slot = self.slot_of(sid);
        let sequence = self.scheduler.sequences.get_mut(&sid).ok_or("missing jump sequence")?;
        let request_id = sequence.req_id.clone();
        let choice_index = sequence.choice_index;
        let cached_prompt_tokens = sequence.cached_prompt_tokens;
        let stop_at = forced.iter().position(|&t| sequence.sampling.stops_on_token(i64::from(t), &self.eos_ids));
        let mut appended = 0usize;
        let mut finished = false;
        for (j, &token) in forced.iter().enumerate() {
            let token = i64::from(token);
            sequence.append_token(token);
            appended += 1;
            let hit_eos = stop_at == Some(j);
            let hit_limit = sequence.remaining_max() == 0;
            finished = hit_eos || hit_limit;
            events.push(TokenEvent {
                request_id: request_id.clone(),
                sequence_id: sid,
                token_id: token,
                finished,
                finish_reason: if hit_eos {
                    Some("stop")
                } else if hit_limit {
                    Some("length")
                } else {
                    None
                },
                logprobs: None,
                cached_prompt_tokens,
                id_slot: slot,
                choice_index,
                request_finished: false,
                diffusion_stats: None,
                timed_out: false,
            });
            if finished {
                break;
            }
        }
        self.batch_stats.forced_tokens += appended;
        self.batch_stats.jumps += 1;
        if let Some(metrics) = &self.metrics {
            metrics.jump_forward(appended);
        }
        if finished {
            self.finish_choice(&request_id, sid)?;
            let done = !self.scheduler.requests.contains_key(&request_id);
            if let Some(event) = events.last_mut() {
                event.request_finished = done;
            }
        } else {
            self.scheduler.begin_jump(sid, appended).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn set_constraint(
        &mut self,
        sequence_id: i64,
        matcher: llguidance::Matcher,
    ) -> Result<(), String> {
        let sequence = self
            .scheduler
            .sequences
            .get_mut(&sequence_id)
            .ok_or("unknown constrained sequence")?;
        if sequence.sampling.choices > 1 {
            return Err("shared choices cannot use grammar constraints".into());
        }
        sequence.constrained = true;
        self.constraints.insert(sequence_id, matcher);
        Ok(())
    }

    /// Cancel an active request and release its scheduler sequence and KV blocks.
    pub fn cancel_request(&mut self, request_id: &str) -> Result<(), String> {
        // A diffusion request lives beside the scheduler; cancelling only the scheduler side left it
        // running (and its KV table allocated) after the client had gone away.
        self.cancel_diffusion(request_id)?;
        self.beams.remove(request_id);
        self.beam_seq.retain(|_, request| request != request_id);
        self.beam_outbox.remove(request_id);
        self.beam_results.remove(request_id);
        let sequence_ids = self
            .scheduler
            .requests
            .get(request_id)
            .cloned()
            .unwrap_or_default();
        for sid in &sequence_ids {
            self.record_slot(*sid);
        }
        self.scheduler
            .free_request(request_id)
            .map_err(|e| e.to_string())?;
        for sequence_id in sequence_ids {
            if let Some(first) = self.scheduler.sequences.get(&sequence_id).and_then(|s| s.blocks.first()).map(|b| *b as i64) {
                self.release_sequence_state(first);
            }
            self.scheduler.sequences.remove(&sequence_id);
            self.swap_store.remove(&sequence_id);
            self.pending_logits.remove(&sequence_id);
            if let Some(followers) = self.pending_choices.remove(&sequence_id) {
                for follower in followers {
                    self.scheduler
                        .bm
                        .drop_table(follower.seq_id)
                        .map_err(|e| e.to_string())?;
                }
            }
            self.constraints.remove(&sequence_id);
            self.image_embeddings.remove(&sequence_id);
        }
        Ok(())
    }

    pub fn available_blocks(&self) -> usize {
        self.scheduler.bm.allocator.available()
    }

    pub fn metrics_snapshot(&self) -> (usize, usize, usize, usize, u64) {
        // Diffusion sessions run beside the scheduler: the admitted ones (the queue heads the last
        // round ran) count as running, the rest as waiting, so /metrics shows the real load.
        let (d_running, d_waiting) = match self.diffusion.as_ref() {
            Some(d) => {
                let admitted = d.admitted.min(d.queue.len());
                (admitted, d.queue.len().saturating_sub(admitted))
            }
            None => (0, 0),
        };
        (
            self.scheduler.running.len() + d_running,
            self.scheduler.waiting.len() + d_waiting,
            self.available_blocks(),
            self.model.pool_blocks(),
            self.scheduler.prefix_cache_hits,
        )
    }

    pub fn attach_metrics(&mut self, metrics: std::sync::Arc<crate::metrics::Metrics>) {
        self.metrics = Some(metrics);
    }

    /// Pool contextual hidden states using isolated KV blocks. Existing generation
    /// requests and their prefix cache never share these temporary allocations.
    pub fn embedding(&mut self, tokens: &[i64], pooling: &str) -> Result<Vec<f32>, String> {
        if tokens.is_empty() || tokens.len() > self.model.max_context() {
            return Err("embedding input must fit the model context".into());
        }
        if !matches!(pooling, "mean" | "last") {
            return Err("pooling must be mean or last".into());
        }
        let mut output = vec![0.0f32; self.model.hidden_size()];
        self.in_own_blocks(tokens.len(), |this, table| {
            this.states_of(table, tokens, 0, |_, row| {
                if pooling == "last" {
                    output.copy_from_slice(row);
                } else {
                    for (dst, value) in output.iter_mut().zip(row) {
                        *dst += value / tokens.len() as f32;
                    }
                }
            })
        })?;
        let norm = output.iter().map(|n| (*n as f64).powi(2)).sum::<f64>().sqrt() as f32;
        if norm > 0.0 {
            for value in &mut output {
                *value /= norm;
            }
        }
        if output.iter().any(|v| !v.is_finite()) {
            return Err("embedding produced a non-finite value".into());
        }
        Ok(output)
    }

    /// The hidden states (after the output norm) at some positions of every prompt, in the order of its positions. What all prompts start
    /// with is computed once: the sequence is then taken back to that point for each of them. Also returns the length of that start.
    #[allow(clippy::type_complexity)]
    pub fn hidden_states(&mut self, prompts: &[(Vec<i64>, Vec<usize>)]) -> Result<(Vec<Vec<Vec<f32>>>, usize), String> {
        let longest = prompts.iter().map(|(tokens, _)| tokens.len()).max().unwrap_or(0);
        if longest > self.model.max_context() || prompts.iter().any(|(tokens, _)| tokens.is_empty()) {
            return Err("the prompt must fit the model context".into());
        }
        if prompts.iter().any(|(tokens, positions)| positions.iter().any(|p| *p >= tokens.len())) {
            return Err("a requested position is outside the prompt".into());
        }
        let Some((first, others)) = prompts.split_first() else { return Ok((Vec::new(), 0)) };
        // every prompt keeps the positions it is asked about, and at least one token, for itself
        let own = prompts.iter().map(|(tokens, positions)| positions.iter().copied().min().unwrap_or(tokens.len() - 1)).min().unwrap_or(0);
        let common = |tokens: &[i64]| first.0.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        let mut shared = if others.is_empty() { 0 } else { others.iter().map(|(tokens, _)| common(tokens)).min().unwrap_or(0).min(own) };
        self.in_own_blocks(longest, |this, table| {
            let block = table[0];
            let mut start_state = None;
            if shared > 0 {
                this.states_of(table, &first.0[..shared], 0, |_, _| {})?;
                let decoder = Self::decoder(&this.decoder)?;
                // group snapshot: every rank keeps the shared-prefix state, not
                // only the leader's stage (a later prompt must restore on all stages)
                start_state = decoder.snapshot_state_group(block)?;
                if start_state.is_none() && this.group_recurrent(decoder) {
                    if let Ok(decoder) = Self::decoder(&this.decoder) {
                        decoder.release_state_group(block);
                    }
                    shared = 0; // this state cannot be taken back: read every prompt from its start
                }
            }
            let mut out = Vec::with_capacity(prompts.len());
            for (index, (tokens, positions)) in prompts.iter().enumerate() {
                if index > 0 {
                    Self::decoder(&this.decoder)?.restore_state_group(block, start_state.as_ref())?;
                    // the group restore consumed the held copies; re-snapshot for the next prompt
                    if start_state.is_some() {
                        start_state = Self::decoder(&this.decoder)?.snapshot_state_group(block)?;
                    }
                }
                let mut rows = vec![Vec::new(); positions.len()];
                this.states_of(table, &tokens[shared..], shared, |at, row| {
                    for (slot, _) in rows.iter_mut().zip(positions).filter(|(_, p)| **p == at) {
                        *slot = row.to_vec();
                    }
                })?;
                out.push(rows);
            }
            if shared > 0 {
                if let Ok(decoder) = Self::decoder(&this.decoder) {
                    decoder.release_state_group(block);
                }
            }
            Ok((out, shared))
        })
    }

    /// One whole prompt through the CPU decision pass (see `rust_decoder::decision_pass`): no KV
    /// cache, zeroed recurrent state. Returns every hidden row after the final norm.
    pub fn decision_hidden(&mut self, kind: crate::rust_decoder::decision_pass::PassKind, tokens: &[i64], scopes: &[i32]) -> Result<Vec<f32>, String> {
        self.decision_hidden_layers(kind, tokens, scopes, 0)
    }

    pub fn decision_hidden_layers(&mut self, kind: crate::rust_decoder::decision_pass::PassKind, tokens: &[i64], scopes: &[i32], backbone_layers: usize) -> Result<Vec<f32>, String> {
        Ok(self.decision_hidden_prefix(kind, tokens, scopes, backbone_layers, None, 0)?.0)
    }

    /// Like `decision_hidden_layers`, with a causal-prefix continuation: `prefix`
    /// (when it covers the prompt start) skips recomputing the shared start, and
    /// `fill_rows > 0` records that many leading rows into the returned state.
    /// A refusal (recurrent layer) answers with the plain pass and no state, so
    /// the caller never sees a wrong answer, only a slower one.
    pub fn decision_hidden_prefix(
        &mut self,
        kind: crate::rust_decoder::decision_pass::PassKind,
        tokens: &[i64],
        scopes: &[i32],
        backbone_layers: usize,
        prefix: Option<&crate::rust_decoder::decision_pass::PrefixState>,
        fill_rows: usize,
    ) -> Result<(Vec<f32>, Option<crate::rust_decoder::decision_pass::PrefixState>), String> {
        if tokens.is_empty() || tokens.len() > self.model.max_context() {
            return Err("the decision prompt must fit the model context".into());
        }
        let decoder = Self::decoder(&self.decoder)?;
        // The pass runs on the decoder's own pool: every kernel it calls reads
        // `rayon::current_num_threads()`, so this install is what honours
        // `--threads`, `--threads auto`, the container quota and `--pool-cores`.
        // Decided before the pass: a recurrent layer cannot continue (its
        // state depends on the whole prompt), so run the plain pass.
        let recurrent = crate::rust_decoder::decision_pass::has_recurrent_layer(decoder);
        if let Some(state) = prefix.filter(|s| s.covers(tokens) && s.usable_rows(tokens.len()) > 0).filter(|_| !recurrent) {
            let opts = crate::rust_decoder::decision_pass::PassOpts { scopes, backbone_layers, overrides: &[], switch_slots: &[], switch: None, prefix: Some(state), fill: None };
            return match decoder.decision_pool(tokens.len()).install(|| crate::rust_decoder::decision_pass::whole_prompt(decoder, kind, tokens, &opts)) {
                Ok(hidden) => Ok((hidden, None)),
                Err(e) => Err(e),
            };
        }
        self.decision_hidden_record(kind, tokens, scopes, backbone_layers, fill_rows)
    }

    fn decision_hidden_plain(&mut self, kind: crate::rust_decoder::decision_pass::PassKind, tokens: &[i64], scopes: &[i32], backbone_layers: usize) -> Result<Vec<f32>, String> {
        let decoder = Self::decoder(&self.decoder)?;
        let opts = crate::rust_decoder::decision_pass::PassOpts { scopes, backbone_layers, overrides: &[], switch_slots: &[], switch: None, prefix: None, fill: None };
        decoder.decision_pool(tokens.len()).install(|| crate::rust_decoder::decision_pass::whole_prompt(decoder, kind, tokens, &opts))
    }

    fn decision_hidden_record(
        &mut self,
        kind: crate::rust_decoder::decision_pass::PassKind,
        tokens: &[i64],
        scopes: &[i32],
        backbone_layers: usize,
        fill_rows: usize,
    ) -> Result<(Vec<f32>, Option<crate::rust_decoder::decision_pass::PrefixState>), String> {
        let decoder = Self::decoder(&self.decoder)?;
        if fill_rows == 0 || crate::rust_decoder::decision_pass::has_recurrent_layer(decoder) {
            return self.decision_hidden_plain(kind, tokens, scopes, backbone_layers).map(|h| (h, None));
        }
        let mut state = crate::rust_decoder::decision_pass::PrefixState::new();
        state.rows = fill_rows;
        let opts = crate::rust_decoder::decision_pass::PassOpts { scopes, backbone_layers, overrides: &[], switch_slots: &[], switch: None, prefix: None, fill: Some(&mut state) };
        match decoder.decision_pool(tokens.len()).install(|| crate::rust_decoder::decision_pass::whole_prompt(decoder, kind, tokens, &opts)) {
            Ok(hidden) => Ok((hidden, (state.rows > 0).then_some(state))),
            Err(e) => Err(e),
        }
    }

    /// Like `decision_hidden`, with granite-switch slot weights.
    pub fn decision_hidden_switch(&mut self, tokens: &[i64], slots: &[usize], switch: &std::sync::Arc<crate::server::decision::switch::SwitchWeights>) -> Result<Vec<f32>, String> {
        Ok(self.decision_hidden_switch_prefix(tokens, slots, switch, None, 0)?.0)
    }

    /// The switch twin of `decision_hidden_prefix`: the same exact continuation
    /// over the switched (slot-LoRA) projections. The recorded K/V already carry
    /// the slot deltas of the start rows; tail slots ride `slots` directly.
    pub fn decision_hidden_switch_prefix(
        &mut self,
        tokens: &[i64],
        slots: &[usize],
        switch: &std::sync::Arc<crate::server::decision::switch::SwitchWeights>,
        prefix: Option<&crate::rust_decoder::decision_pass::PrefixState>,
        fill_rows: usize,
    ) -> Result<(Vec<f32>, Option<crate::rust_decoder::decision_pass::PrefixState>), String> {
        if tokens.is_empty() || tokens.len() > self.model.max_context() {
            return Err("the decision prompt must fit the model context".into());
        }
        if slots.len() != tokens.len() {
            return Err("granite-switch slots do not match the prompt length".into());
        }
        let decoder = Self::decoder(&self.decoder)?;
        let recurrent = crate::rust_decoder::decision_pass::has_recurrent_layer(decoder);
        if let Some(state) = prefix.filter(|s| s.covers(tokens) && s.usable_rows(tokens.len()) > 0).filter(|_| !recurrent) {
            let opts = crate::rust_decoder::decision_pass::PassOpts { scopes: &[], backbone_layers: 0, overrides: &[], switch_slots: slots, switch: Some(&**switch), prefix: Some(state), fill: None };
            return match decoder.decision_pool(tokens.len()).install(|| crate::rust_decoder::decision_pass::whole_prompt(decoder, crate::rust_decoder::decision_pass::PassKind::CausalBackbone, tokens, &opts)) {
                Ok(hidden) => Ok((hidden, None)),
                Err(e) => Err(e),
            };
        }
        if fill_rows == 0 || recurrent {
            return self.decision_hidden_switch_plain(tokens, slots, switch).map(|h| (h, None));
        }
        let mut state = crate::rust_decoder::decision_pass::PrefixState::new();
        state.rows = fill_rows;
        let opts = crate::rust_decoder::decision_pass::PassOpts { scopes: &[], backbone_layers: 0, overrides: &[], switch_slots: slots, switch: Some(&**switch), prefix: None, fill: Some(&mut state) };
        match decoder.decision_pool(tokens.len()).install(|| crate::rust_decoder::decision_pass::whole_prompt(decoder, crate::rust_decoder::decision_pass::PassKind::CausalBackbone, tokens, &opts)) {
            Ok(hidden) => Ok((hidden, (state.rows > 0).then_some(state))),
            Err(e) => Err(e),
        }
    }

    fn decision_hidden_switch_plain(&mut self, tokens: &[i64], slots: &[usize], switch: &std::sync::Arc<crate::server::decision::switch::SwitchWeights>) -> Result<Vec<f32>, String> {
        let decoder = Self::decoder(&self.decoder)?;
        let opts = crate::rust_decoder::decision_pass::PassOpts { scopes: &[], backbone_layers: 0, overrides: &[], switch_slots: slots, switch: Some(&**switch), prefix: None, fill: None };
        decoder.decision_pool(tokens.len()).install(|| crate::rust_decoder::decision_pass::whole_prompt(decoder, crate::rust_decoder::decision_pass::PassKind::CausalBackbone, tokens, &opts))
    }

    /// Logits of the given rows (row indices into a `rows x hidden` hidden tensor).
    pub fn decision_logits_rows(&mut self, hidden: &[f32], rows: &[usize]) -> Result<Vec<f32>, String> {
        let decoder = Self::decoder(&self.decoder)?;
        decoder.decision_pool(rows.len()).install(|| crate::rust_decoder::decision_pass::head_logits_rows(decoder, hidden, rows))
    }

    /// Whether the whole-prompt decision pass would run on the CPU although a device is attached.
    /// True exactly when a device backend is loaded: the pass then stays on the CPU (no device
    /// whole-prompt kernels yet), which the worker logs once.
    pub fn decision_runs_on_cpu(&self) -> bool {
        self.decoder.as_ref().is_some_and(|d| d.backend_is_some())
    }

    /// Call `run` with the block table of a temporary sequence of `tokens` tokens.
    fn in_own_blocks<T>(&mut self, tokens: usize, run: impl FnOnce(&mut Self, &[i64]) -> Result<T, String>) -> Result<T, String> {
        let sid = self.next_sequence_id;
        self.next_sequence_id = sid.checked_add(1).ok_or("sequence id space exhausted")?;
        self.scheduler.bm.new_table(sid).map_err(|e| e.to_string())?;
        let result = (|| {
            self.scheduler.bm.ensure_blocks(sid, tokens as i64).map_err(|e| e.to_string())?;
            let table = self.table_row(sid)?;
            run(self, &table)
        })();
        self.scheduler.bm.drop_table(sid).map_err(|e| e.to_string())?;
        result
    }

    /// Run `tokens`, which follow `offset` computed ones, and hand out the hidden state of every position.
    fn states_of(&mut self, table: &[i64], tokens: &[i64], offset: usize, mut visit: impl FnMut(usize, &[f32])) -> Result<(), String> {
        let hidden = self.model.hidden_size();
        let chunk_size = self.scheduler.cfg.max_num_batched_tokens;
        for start in (0..tokens.len()).step_by(chunk_size) {
            let end = (start + chunk_size).min(tokens.len());
            let lengths: Vec<i64> = (offset + start + 1..=offset + end).map(|n| n as i64).collect();
            let tables = table.repeat(end - start);
            let states = Self::decoder(&self.decoder)?.forward(&tokens[start..end], &lengths, &tables, &mut self.key, &mut self.value, &[], true)?;
            for (i, row) in states.chunks_exact(hidden).enumerate() {
                visit(offset + start + i, row);
            }
        }
        Ok(())
    }

    pub fn batch_stats(&self) -> BatchStats {
        self.batch_stats
    }

    /// Test hook: the draft tokens the next scheduler step verifies for `sid` (what a draft source would have proposed).
    #[cfg(test)]
    pub(crate) fn set_test_draft(&mut self, sid: i64, tokens: Vec<i64>) {
        self.scheduler.external_drafts.insert(sid, tokens);
    }

    /// Speculation method in use, the draft length it was configured with and the cumulative statistics.
    pub fn speculative_status(&self) -> (crate::speculative::SpeculativeMethod, usize, crate::speculative::SpecStats) {
        (self.spec_method, self.spec_tokens, self.spec_stats)
    }

    /// Create the draft policy when a combinable source is attached and the policy is not switched off. The window cap
    /// is the largest draft count among the attached sources, at least the lookup cap.
    fn ensure_spec_policy(&mut self) {
        if self.spec_policy.is_some() || !spec_policy_enabled() {
            return;
        }
        let mut cap = self.spec_lookup_max.max(1);
        if self.mtp.is_some() {
            cap = cap.max(self.spec_mtp_depth.max(1));
        }
        if self.draft.is_some() {
            cap = cap.max(self.spec_tokens.max(1));
        }
        let max_t = (cap + 1).min(crate::speculative::SPEC_MAX_WINDOW);
        let mut policy = crate::speculative::DraftPolicy::new(max_t, 0.03);
        if matches!(std::env::var("FLLM_SPEC_ADAPTIVE").as_deref(), Ok("0")) {
            policy.set_fixed_windows(true);
        }
        if let Some(table) = spec_fixed_costs() {
            policy.set_fixed_costs(&table);
        }
        let mut seeded = policy.clone();
        if !seeded.fixed() {
            // no table: the relative prices of `speculative::prior_shape`
            seeded.set_fixed_costs(&[]);
        }
        self.spec_policy_seeded = Some(seeded);
        self.spec_policy = Some(policy);
    }

    /// Whether the text of a request depends on the number of random numbers its rounds consume and must be the same on every run.
    fn needs_repeatable_drafts(sampling: &crate::sampling::SamplingParams) -> bool {
        sampling.seed.is_some() && !sampling.is_greedy() && !sampling.argmax_only()
    }

    /// The draft policy that decides for a sequence: the one with fixed prices when `repeatable`.
    fn spec_policy_for(&mut self, repeatable: bool) -> Option<&mut crate::speculative::DraftPolicy> {
        if repeatable { self.spec_policy_seeded.as_mut() } else { self.spec_policy.as_mut() }
    }

    /// The policy knobs of `bin/serve.rs`: the lookup window cap, the MTP chain depth and its confidence floor.
    pub fn set_spec_policy_knobs(&mut self, lookup_max: usize, mtp_depth: usize, min_p: f32) {
        self.spec_lookup_max = lookup_max.clamp(1, 32);
        self.spec_mtp_depth = mtp_depth.clamp(1, 32);
        self.spec_min_p = min_p.clamp(0.0, 1.0);
    }

    /// Whether the draft policy currently arbitrates between sources.
    pub fn spec_policy_active(&self) -> bool {
        self.spec_policy.is_some()
    }

    /// Pretend every window size had been measured at `ms` (windows 1, 2, ... rows), as on a machine of that speed.
    #[cfg(test)]
    pub(crate) fn pretend_measured_costs(&mut self, ms: &[f64]) {
        self.ensure_spec_policy();
        if let Some(policy) = &mut self.spec_policy {
            policy.pretend_measured(ms);
        }
    }

    /// Fix the window prices of the draft policy (what `FLLM_SPEC_FIXED_COSTS` does), so a test does not depend on the speed of the machine.
    #[cfg(test)]
    pub(crate) fn fix_spec_costs(&mut self, ms: &[f64]) {
        self.ensure_spec_policy();
        if let Some(policy) = &mut self.spec_policy {
            policy.set_fixed_costs(ms);
        }
    }

    fn policy_conflict(&self) -> bool {
        self.spec_head.is_some() || self.dspine.is_some() || self.scheduler.cfg.speculative_lookup > 0
    }

    /// Suffix-match speculation across the conversation and recent generations (`--speculative suffix`). It combines
    /// with a draft model or the MTP block: the draft policy then picks the source per round.
    pub fn enable_suffix(&mut self, tokens: usize, config: crate::speculative::SuffixConfig) -> Result<(), String> {
        if crate::parallel::config::global().is_some() {
            return Err("suffix speculation is refused in a parallel group: the draft engines keep per-token state on the leader's decoder only, and the workers would verify a different stream; run the group without --speculative, or one rank".into());
        }
        if self.policy_conflict() || self.suffix.is_some() {
            return Err("speculative methods are mutually exclusive".into());
        }
        if tokens == 0 || tokens > 32 {
            return Err("the number of speculative tokens must be between 1 and 32".into());
        }
        self.suffix = Some(crate::speculative::SuffixCache::new(config));
        self.spec_tokens = tokens;
        // The lookup proposal length is `tokens` (an explicit `--num-speculative-tokens`, or the caller's
        // default of 6 on the CPU and 10 on CUDA); the policy cap (`spec_lookup_max`, from `--lookup-max-t` or
        // the same length) is set by `set_spec_policy_knobs` and is not clamped by the proposal length here.
        if self.spec_method == crate::speculative::SpeculativeMethod::Off {
            self.spec_method = crate::speculative::SpeculativeMethod::Suffix;
        }
        self.ensure_spec_policy();
        Ok(())
    }

    /// Keeps the suffix cache in `dir` across restarts, in the file of the model with this digest (`ModelFacts::digest`). The documents of
    /// an earlier run are read now; `save_suffix_cache` writes the finished generations back. Without `--speculative suffix` there is
    /// nothing to keep and the call is a no-op. Returns how many documents were restored.
    pub fn persist_suffix_cache(&mut self, dir: &std::path::Path, digest: &str) -> usize {
        let Some(suffix) = self.suffix.as_mut() else { return 0 };
        let Some(path) = crate::mem::suffix_tier::path_for(dir, digest) else {
            tracing::warn!("the model digest is not usable as a file name; the suffix cache is not kept on disk");
            return 0;
        };
        let restored = suffix.restore(&crate::mem::suffix_tier::load(&path, digest));
        self.suffix_file = Some(SuffixFile { path, digest: digest.to_owned(), saved_docs: restored, saved_at: Instant::now() });
        restored
    }

    /// Writes the finished generations when there are new ones and the last write is older than `min_age` (a restart or a shutdown asks
    /// with zero). The file is small (the budget of the cache bounds it) and written in one piece under a temporary name.
    pub fn save_suffix_cache(&mut self, min_age: std::time::Duration) -> bool {
        let (Some(suffix), Some(file)) = (self.suffix.as_mut(), self.suffix_file.as_mut()) else { return false };
        if file.saved_at.elapsed() < min_age {
            return false;
        }
        // A generation that has just ended is archived by the next scheduling round, and there is none once the last request is
        // done (an idle worker, or one that is shutting down): archive what no longer runs before looking at the archive.
        let live = self.scheduler.sequences.keys().copied().collect();
        suffix.retain_live(&live);
        let docs = suffix.archived_documents();
        if docs.len() == file.saved_docs && file.saved_docs > 0 {
            return false;
        }
        file.saved_at = Instant::now();
        match crate::mem::suffix_tier::save(&file.path, &file.digest, &docs) {
            Ok(()) => {
                file.saved_docs = docs.len();
                true
            }
            Err(error) => {
                tracing::warn!("could not write the suffix cache: {error}");
                false
            }
        }
    }

    pub fn enable_mtp(&mut self, depth: usize) -> Result<(), String> {
        self.enable_mtp_source(depth, MtpSource::InFile)
    }

    /// As `enable_mtp`, with a separate NextN sidecar file (Qwen3.8-Flash-Next). A file the user named
    /// (`MtpSource::Named`) must fit this model or it is an error; a file found beside the model
    /// (`MtpSource::Discovered`) that does not fit is skipped with one log line, never an error: one folder
    /// routinely holds the sidecars of several models. The model file's own block, when it has one, always wins.
    pub fn enable_mtp_file(&mut self, depth: usize, mtp_file: Option<&str>) -> Result<(), String> {
        self.enable_mtp_source(depth, match mtp_file {
            Some(path) => MtpSource::Named(path.to_owned()),
            None => MtpSource::InFile,
        })
    }

    /// Enable MTP taking a user-named sidecar, a list of discovered candidates, or only the in-file block
    /// (`MtpSource`). Discovered candidates are tried best-first (see `mtp_candidate_rank`); the first that
    /// fits this model's architecture, width, vocabulary and layer number is used, the rest are ignored.
    pub fn enable_mtp_source(&mut self, depth: usize, source: MtpSource) -> Result<(), String> {
        if crate::parallel::config::global().is_some() {
            return Err("MTP speculation is refused in a parallel group: the NextN block's KV and recurrent state live on the leader's decoder only, and the workers would verify a different stream; run the group without --speculative, or one rank".into());
        }
        if self.policy_conflict() || self.mtp.is_some() {
            return Err("speculative methods are mutually exclusive".into());
        }
        if depth == 0 || depth > 32 {
            return Err("the MTP chain depth must be between 1 and 32".into());
        }
        if self.decoder.is_some() {
            return Err("enable MTP before attaching compute".into());
        }
        let engine = crate::draft::MtpEngine::new(&self.model)?;
        let engine = match Self::resolve_mtp_sidecar(&self.model, &source)? {
            Some(mapping) => engine.with_mtp_file(mapping)?,
            None => engine,
        };
        self.mtp = Some(engine);
        self.spec_method = crate::speculative::SpeculativeMethod::Mtp;
        self.spec_tokens = depth;
        self.spec_mtp_depth = depth;
        // Main-model prefix hits cannot restore the corresponding MTP KV and
        // residual states. Warm both paths from the prompt until that is supported.
        self.scheduler.cfg.prefix_cache = false;
        self.scheduler.pc = None;
        self.ensure_spec_policy();
        Ok(())
    }
    /// Whether a separate NextN file is worth fetching: the model is one whose block is published as a file of its own
    /// (Qwen3.8), it carries no block itself, and none of the `found` files beside it fits.
    pub fn needs_mtp_file(&self, found: &[String]) -> bool {
        use crate::rust_decoder::RustDecoder;
        let cfg = self.model.config();
        cfg.qwen4.is_some()
            && RustDecoder::q4_mtp_block(self.model.mapping(), cfg.layers).is_none()
            && !found.iter().any(|path| crate::import::open_model(std::path::Path::new(path)).is_ok_and(|m| RustDecoder::q4_mtp_fits(&m, &self.model).is_ok()))
    }

    /// The sidecar NextN file for this model, under the `source` rules on `enable_mtp_file`. `None` when the
    /// model carries its block itself (always sufficient, whatever sidecars lie around), when no candidate fits,
    /// or - `InFile` - when there is no sidecar at all. A named file that does not fit is the only error here.
    fn resolve_mtp_sidecar(model: &crate::GgufModel, source: &MtpSource) -> Result<Option<fllm_gguf_probe::MappedGguf>, String> {
        use std::path::Path;
        let cfg = model.config();
        if crate::rust_decoder::RustDecoder::q4_mtp_block(model.mapping(), cfg.layers).is_some() {
            if matches!(source, MtpSource::Named(path) if !path.is_empty()) {
                tracing::warn!("MTP: the model file carries its own NextN block; the named --mtp-file is not used");
            }
            return Ok(None);
        }
        match source {
            MtpSource::InFile => Ok(None),
            MtpSource::Named(path) => {
                let mapping = crate::import::open_model(Path::new(path))?;
                if let Err(reason) = crate::rust_decoder::RustDecoder::q4_mtp_fits(&mapping, model) {
                    return Err(format!("MTP: the --mtp-file {path} does not fit this model: {reason}"));
                }
                Ok(Some(mapping))
            }
            MtpSource::Discovered(paths) => {
                let mut ranked: Vec<(u8, String)> = paths
                    .iter()
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| (crate::rust_decoder::RustDecoder::mtp_candidate_rank(p), p.clone()))
                    .collect();
                ranked.sort();
                let mut skipped = 0usize;
                for (_, path) in &ranked {
                    let mapping = match crate::import::open_model(Path::new(path)) {
                        Ok(mapping) => mapping,
                        Err(error) => {
                            skipped += 1;
                            tracing::debug!("MTP: sidecar candidate {path} is not readable ({error}); skipped");
                            continue;
                        }
                    };
                    match crate::rust_decoder::RustDecoder::q4_mtp_fits(&mapping, model) {
                        Ok(()) => {
                            if skipped > 0 {
                                tracing::info!("MTP: using sidecar {path} ({skipped} other file(s) beside the model did not fit)");
                            }
                            return Ok(Some(mapping));
                        }
                        Err(reason) => {
                            skipped += 1;
                            tracing::debug!("MTP: sidecar candidate {path} does not fit this model ({reason}); skipped");
                        }
                    }
                }
                if skipped > 0 {
                    tracing::info!("MTP: no NextN sidecar beside the model fits it ({skipped} candidate(s) skipped); continuing with the block in the model file, if any");
                }
                Ok(None)
            }
        }
    }

    pub fn enable_draft(&mut self, model: GgufModel, tokens: usize) -> Result<(), String> {
        if crate::parallel::config::global().is_some() {
            return Err("a draft model is refused in a parallel group: it runs on the leader's decoder only, and the workers would verify a different stream; run the group without --speculative, or one rank".into());
        }
        let target = &self.model.mapping().index().metadata;
        let draft = &model.mapping().index().metadata;
        for key in [
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
        ] {
            if target.get(key) != draft.get(key) {
                return Err(format!(
                    "draft model must use the same token IDs as the target ({key})"
                ));
            }
        }
        if self.policy_conflict() || self.draft.is_some() {
            return Err("speculative methods are mutually exclusive".into());
        }
        self.draft = Some(crate::draft::DraftEngine::new(model, tokens)?);
        self.spec_method = crate::speculative::SpeculativeMethod::Draft;
        self.spec_tokens = tokens;
        self.ensure_spec_policy();
        Ok(())
    }

    /// Enable Medusa, EAGLE, or EAGLE-3 speculative draft head.
    pub fn enable_spec_head(
        &mut self,
        model: GgufModel,
        method: crate::speculative::SpeculativeMethod,
        tokens: usize,
    ) -> Result<(), String> {
        if crate::parallel::config::global().is_some() {
            return Err("a speculative head is refused in a parallel group: it reads the leader's hidden states only, and the workers would verify a different stream; run the group without --speculative, or one rank".into());
        }
        if self.draft.is_some() || self.mtp.is_some() || self.suffix.is_some() || self.spec_head.is_some() || self.dspine.is_some() || self.scheduler.cfg.speculative_lookup > 0 {
            return Err("speculative methods are mutually exclusive".into());
        }
        if tokens == 0 || tokens > 32 {
            return Err("the number of speculative tokens must be between 1 and 32".into());
        }
        self.spec_head = Some(crate::draft::SpecHeadEngine::new(&model, method)?);
        self.spec_method = method;
        self.spec_tokens = tokens;
        self.scheduler.cfg.prefix_cache = false;
        self.scheduler.pc = None;
        Ok(())
    }

    /// Enable DSpine (`DSpineDraftModel`) or DFlash (`DFlashDraftModel`) parallel speculative draft model.
    pub fn enable_dspine(&mut self, model: GgufModel, tokens: Option<usize>) -> Result<(), String> {
        if crate::parallel::config::global().is_some() {
            return Err("DSpine/DFlash speculation is refused in a parallel group: the draft block runs on the leader's decoder only, and the workers would verify a different stream; run the group without --speculative, or one rank".into());
        }
        if self.draft.is_some()
            || self.mtp.is_some()
            || self.suffix.is_some()
            || self.spec_head.is_some()
            || self.dspine.is_some()
            || self.scheduler.cfg.speculative_lookup > 0
        {
            return Err("speculative methods are mutually exclusive".into());
        }
        let mut engine = crate::dspine::DSpineEngine::new(&model)?;
        let target_cfg = self.model.config();
        engine.validate_target(target_cfg.layers, target_cfg.hidden, target_cfg.vocab)?;
        let max_draft = engine.block_size().saturating_sub(1);
        let spec_tokens = tokens.unwrap_or(max_draft);
        if spec_tokens == 0 || spec_tokens > max_draft {
            return Err(format!(
                "the number of speculative tokens for {} must be between 1 and {max_draft} (block_size {})",
                engine.cfg.arch,
                engine.block_size()
            ));
        }
        if let Some(backend) = self.decoder.as_ref().and_then(|d| d.accelerator_backend()) {
            engine.init_backend(backend)?;
        }
        self.spec_method = if engine.cfg.has_bridge {
            crate::speculative::SpeculativeMethod::Dspine
        } else {
            crate::speculative::SpeculativeMethod::Dflash
        };
        if std::env::var_os("FLLM_SPEC_MAX_RUNNING").is_none() && engine.is_dspark() {
            self.scheduler.cfg.speculative_max_running = self.scheduler.cfg.speculative_max_running.max(4);
        }
        self.spec_tokens = spec_tokens;
        // Main-model prefix hits would skip computing target hidden states needed by the draft context KV.
        self.scheduler.cfg.prefix_cache = false;
        self.scheduler.pc = None;
        self.dspine = Some(engine);
        Ok(())
    }
    /// Load the decoder weights for `device` ("cpu" or a GPU backend). Must be called once before
    /// any request is processed.
    pub fn attach_compute(&mut self, device: &str) -> Result<(), String> {
        let Some((key_format, value_format)) = crate::kv_format::unpack_kind(self.model.kv_kind()) else {
            return Err("unknown KV cache format".into());
        };
        for l in 0..self.model.config().layers {
            key_format.check_dim(self.model.config().layer_head_dim(l))?;
            value_format.check_dim(self.model.config().layer_value_dim(l))?;
        }
        // one decoder, or rank 0 of the group the command line asked for (`--tensor-parallel-size`, `--pipeline-parallel-size`, `--device a,b`)
        // `load_main` attaches the device inside `RustDecoder::load`
        // (`attach_accelerator` -> `init_backend`), so the typed request
        // must reach the decoder BEFORE that call. `load_main` therefore
        // takes the request as a parameter (see `parallel::load_main_req`);
        // setting it afterwards errors in `set_kv_resident`.
        self.decoder = Some(crate::parallel::load_main_req(&self.model, device, self.kv_resident_request, self.kv_resident_complete_fits)?);
        if let Some(dec) = self.decoder.as_mut() {
            dec.set_kv_resident_complete_fits(self.kv_resident_complete_fits);
        }
        // remember how the group was launched, so a lost rank can be relaunched under supervision
        // (`restart_parallel_group`); a single decoder leaves these unset
        self.par_device = Some(device.to_owned());
        self.par_cfg = crate::parallel::config::global().filter(|c| c.is_parallel());
        self.attach_launched_decoder(true)
    }

    /// Everything `attach_compute` does with a freshly loaded decoder, split out so a supervised restart
    /// can attach a relaunched group decoder the same way: segment the KV pool for attention DP, recompute
    /// the host/fork choices, and (only on the first attach) attach the draft/MTP/DSpine engines.
    fn attach_launched_decoder(&mut self, attach_extras: bool) -> Result<(), String> {
        let device = self.par_device.clone().unwrap_or_default();
        // attention data parallelism: split the block pool into replica segments now (before any sequence is
        // admitted): every sequence is placed on one replica and only ever draws blocks from its segment
        if let Some(dp) = self.decoder.as_ref().and_then(|d| d.par_ctx()).map(|p| p.attn_dp()).filter(|&dp| dp > 1) {
            if !self.scheduler.bm.tables.is_empty() || !self.scheduler.sequences.is_empty() {
                return Err("attention data parallelism cannot be switched on after sequences were admitted".into());
            }
            let pool_blocks = self.model.pool_blocks();
            let mut bm = crate::mem::block_allocator::BlockManager::with_replicas(pool_blocks as i64, self.scheduler.cfg.block_size as i64, dp).map_err(|e| e.to_string())?;
            if pool_blocks >= 2 {
                let null_block = pool_blocks - 1;
                let seg = bm.allocator.segment_of(null_block);
                if let Some(s) = bm.allocator.segments.get_mut(seg) {
                    s.retain(|&b| b != null_block);
                }
                bm.allocator.refcounts[null_block] = 1;
            }
            self.scheduler.bm = bm;
            self.scheduler.cfg.attention_dp = dp;
            eprintln!("[fllm-rs] attention data parallelism x{dp}: the KV pool is split into {dp} replica segments; requests are placed by cached prefix, free blocks and load");
        }
        // the host CPU runs the model unless an accelerator backend took it (`auto` falls back to the CPU on machines without a usable GPU);
        // a parallel group keeps the KV of every layer on the rank that runs it, so block copies on rank 0 alone would be wrong
        self.shared_choices_cpu = self.decoder.as_ref().is_some_and(|decoder| !decoder.uses_accelerator() && !decoder.is_parallel());
        if self.model.mla_latent() && self.shared_choices_cpu {
            return Err("FLLM_MLA=latent runs on the CUDA backend only, and the model is on the host; unset FLLM_MLA or use FLLM_MLA=expanded".into());
        }
        // a split model's KV lives per stage; block copy/export here would see the
        // first stage only, so fork (n > 1) and swap preemption stay off for it
        self.fork_ok = !self.decoder.as_ref().is_some_and(|d| d.is_parallel()) && (self.shared_choices_cpu || self.device_fork_self_check());
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) && self.scheduler.cfg.preemption == "swap" {
            // swap exports/imports KV blocks of the leader's stage only: recompute instead
            self.scheduler.cfg.preemption = "recompute".into();
            eprintln!("[fllm-rs] swap preemption stays off for a model split over several devices (KV blocks live per stage); preempted sequences are recomputed");
        }
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) && self.kv_tier.enabled() {
            // The prefix cache itself only claims block numbers — every rank
            // computed its own KV under the same numbers — so reuse stays on.
            // What must stay off is everything that moves block *bytes* through
            // the leader's buffers (disk/memory tier spill, reload, prefetch,
            // warm-up, state checkpoints): those are gated on `is_parallel` in
            // their own functions.
            eprintln!("[fllm-rs] the KV disk/memory tier stays off for a model split over several devices (blocks live per stage); the in-memory prefix cache still applies");
        }
        if attach_extras {
            if let Some(draft) = &mut self.draft {
                draft.attach_compute(&device)?;
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.attach_compute(&self.model, &device)?;
            }
            if let Some(dspine) = &mut self.dspine {
                let shared = self.decoder.as_ref().and_then(|d| d.accelerator_backend());
                dspine.attach_compute(&device, shared)?;
            }
        }
        Ok(())
    }

    /// Relaunch a dead parallel group under supervision and keep serving on
    /// it: the dead decoder is dropped (which ends the group), the scheduler
    /// built over the dead group's KV pool is dropped whole (see
    /// `reset_scheduler_for_relaunch`), and
    /// `parallel::group::supervised_attempt` relaunches the group with
    /// backoff under a fresh attempt identity (minted by the leader-side
    /// counter that lives for the life of this process, so no identity is
    /// ever published twice), closing and clearing the dead attempt before
    /// the new one is visible, so a follower that is started again joins
    /// exactly the attempt the leader waits in. While it runs, new requests
    /// get 503 (`group_unavailable`) from the HTTP threads instead of
    /// queueing behind this thread. Only a complete group that then died
    /// counts against the restart limit (`FLLM_PAR_RESTARTS`); a place
    /// where the group stayed healthy for the reset window (see
    /// `parallel::group`) starts the counter over. Returns the distinct
    /// [`GroupRestart::Shutdown`] when a requested shutdown (Ctrl-C /
    /// SIGTERM) ends the wait, so the caller stops cleanly with exit code 0
    /// instead of reporting the restart as spent.
    pub fn restart_parallel_group(&mut self) -> Result<GroupRestart, String> {
        let (Some(device), Some(cfg)) = (self.par_device.clone(), self.par_cfg.clone()) else {
            return Err("no parallel group was launched by attach_compute; nothing to restart".into());
        };
        self.group_restarting.store(true, std::sync::atomic::Ordering::Relaxed);
        // the loss that brought us here: the dead group's abort cause,
        // read before its decoder is dropped. It is the one loss the
        // relaunch loop below never sees (a relaunched group that attaches
        // answers Ok), so note it on the book here — counted only when it
        // is this node's own rank, named here and in /health otherwise.
        if let Some(cause) = self.decoder.as_ref().and_then(|d| d.par_ctx()).and_then(|par| par.control.abort_cause()) {
            let own = crate::parallel::group::own_ranks(&cfg);
            let failure = crate::parallel::group::failure_of(&cause);
            let mut book = self.group_failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let wait = book.note(&failure, &own, true);
            let spent = book.own_failures();
            let (restarts_now, _) = crate::parallel::group::restart_policy_pub();
            if wait.is_zero() {
                if let Some(rank) = failure.rank {
                    let count = book.losses_of(rank);
                    eprintln!("[fllm-rs] parallel group lost ({cause}); rank {rank} was lost {count} time(s) in this process; relaunching at once, it costs this node no restart");
                    drop(book);
                    *self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(format!("rank {rank} lost ({count} time(s) in this process): {cause}"));
                }
            } else if spent > restarts_now {
                drop(book);
                self.group_restarting.store(false, std::sync::atomic::Ordering::Relaxed);
                *self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cause.clone());
                return Err(format!("the parallel group failed {spent} times and is not restarted again: {cause}"));
            } else {
                eprintln!("[fllm-rs] parallel group failed ({cause}); restarting it in {} ms (own failures {spent}/{restarts_now})", wait.as_millis());
                drop(book);
                *self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cause);
                std::thread::sleep(wait);
            }
        }
        self.decoder = None;
        self.reset_scheduler_for_relaunch();
        self.group_dead.store(false, std::sync::atomic::Ordering::Relaxed);
        let model = self.model.duplicate()?;
        let (restarts, backoff_ms) = crate::parallel::group::restart_policy_pub();
        let own = crate::parallel::group::own_ranks(&cfg);
        let mut attached = false;
        let mut last_error: String;
        loop {
            if crate::server::restart_aborted() {
                let shutdown = GroupRestart::Shutdown;
                self.group_restarting.store(false, std::sync::atomic::Ordering::Relaxed);
                return Ok(shutdown);
            }
            // a group that completed its mesh hands its decoder to the
            // closure below, which records the completion on this
            // process's book before attaching: health is measured from
            // the moment a group was complete, never from a wait before it
            let outcome = crate::parallel::group::supervised_attempt(&model, &device, &cfg, |decoder| {
                self.group_failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner).note_completed();
                self.decoder = Some(decoder);
                match self.attach_launched_decoder(false) {
                    Ok(()) => {
                        attached = true;
                        Ok(())
                    }
                    Err(e) => {
                        self.decoder = None;
                        Err(e)
                    }
                }
            });
            match outcome {
                Ok(()) if attached => {
                    self.group_restarting.store(false, std::sync::atomic::Ordering::Relaxed);
                    *self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                    return Ok(GroupRestart::Restarted);
                }
                Ok(()) => {
                    last_error = "the relaunched group attached no decoder".into();
                    let mut book = self.group_failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let wait = book.note(&crate::parallel::group::failure_of(&last_error), &own, true);
                    let spent = book.own_failures();
                    drop(book);
                    if spent > restarts {
                        break;
                    }
                    eprintln!("[fllm-rs] parallel group failed ({last_error}); restarting it in {} ms (own failures {spent}/{restarts})", wait.as_millis());
                    std::thread::sleep(wait);
                }
                Err(crate::comm::tcp::StartOutcome::Permanent(message)) => {
                    last_error = message;
                    break;
                }
                Err(crate::comm::tcp::StartOutcome::NeverJoined(message)) => {
                    // never joined (a node is missing): the next attempt publishes a new
                    // identity and the leader waits again; nothing was tried, so the
                    // restart limit is untouched. The sleep is sliced so a shutdown
                    // request (Ctrl-C / SIGTERM) ends the server within seconds instead
                    // of after the rendezvous wait.
                    last_error = message;
                    eprintln!("[fllm-rs] parallel group rendezvous did not complete ({last_error}); publishing a new attempt and waiting for the missing node");
                    if crate::server::restart_aborted() {
                        self.group_restarting.store(false, std::sync::atomic::Ordering::Relaxed);
                        return Ok(GroupRestart::Shutdown);
                    }
                    let backoff = std::time::Duration::from_millis(backoff_ms.min(250));
                    let slept = std::time::Instant::now();
                    while slept.elapsed() < backoff {
                        if crate::server::restart_aborted() {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                    if crate::server::restart_aborted() {
                        self.group_restarting.store(false, std::sync::atomic::Ordering::Relaxed);
                        return Ok(GroupRestart::Shutdown);
                    }
                }
                Err(crate::comm::tcp::StartOutcome::JoinedThenDied(message)) => {
                    last_error = message.clone();
                    let failure = crate::parallel::group::failure_of(&message);
                    let mut book = self.group_failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let wait = book.note(&failure, &own, true);
                    let spent = book.own_failures();
                    if wait.is_zero() {
                        // another rank was lost: no count, no wait — follow
                        // at once, and name the rank in the 503 and the log
                        if let Some(rank) = failure.rank {
                            let count = book.losses_of(rank);
                            let named = format!("rank {rank} lost ({count} time(s) in this process): {message}");
                            eprintln!("[fllm-rs] parallel group lost ({message}); rank {rank} was lost {count} time(s) in this process; relaunching at once, it costs this node no restart");
                            drop(book);
                            *self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(named);
                            continue;
                        }
                        eprintln!("[fllm-rs] parallel group lost ({message}); relaunching at once, it costs this node no restart");
                        drop(book);
                        continue;
                    }
                    if spent > restarts {
                        break;
                    }
                    eprintln!("[fllm-rs] parallel group failed ({last_error}); restarting it in {} ms (own failures {spent}/{restarts})", wait.as_millis());
                    drop(book);
                    std::thread::sleep(wait);
                }
            }
        }
        self.group_restarting.store(false, std::sync::atomic::Ordering::Relaxed);
        *self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(last_error.clone());
        Err(format!("the parallel group failed {} times and is not restarted again: {last_error}", self.group_failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner).own_failures()))
    }

    /// Everything a relaunched group needs fresh, because the relaunched ranks' KV memory is
    /// empty: the block manager (reference counts of the aborted requests included, so the pool
    /// is whole again after every failure, with or without attention data parallelism), the
    /// prefix cache and its block hashes (a hit would skip exactly the computation the new ranks
    /// still owe and answer from zeros), the waiting/running queues, the slot bookkeeping, the
    /// state-checkpoint indexes, the pins and the per-sequence side tables (deadlines ride on the
    /// sequences). `attach_launched_decoder` then re-segments the pool for attention DP.
    fn reset_scheduler_for_relaunch(&mut self) {
        let pool_blocks = self.model.pool_blocks();
        let block_size = self.scheduler.cfg.block_size;
        let pc = crate::mem::prefix_cache::PrefixCache::new(pool_blocks as i64, true, true).ok();
        let mut bm_result = crate::mem::block_allocator::BlockManager::new(pool_blocks as i64, block_size as i64);
        // the last block of the pool is never handed to a sequence (the padding rows of the
        // decoder's graphs write there): reserve it exactly as the constructor does, or the
        // relaunched pool would be one block larger than a fresh start and hand that block out
        if let Ok(bm) = bm_result.as_mut() {
            if pool_blocks >= 2 {
                let null_block = pool_blocks - 1;
                bm.allocator.free_blocks.retain(|&b| b != null_block);
                bm.allocator.refcounts[null_block] = 1;
            }
        }
        match bm_result {
            Ok(bm) => {
                let mut fresh = crate::scheduler::Scheduler::new(self.scheduler.cfg.clone(), bm, pc, self.scheduler.max_model_len);
                // keep the counters a restart does not reset (metrics continuity); the pool and
                // every index over it are new
                fresh.prefix_cache_hits = self.scheduler.prefix_cache_hits;
                fresh.preemptions = self.scheduler.preemptions;
                fresh.wait_times = std::mem::take(&mut self.scheduler.wait_times);
                fresh.state_cache_hits = self.scheduler.state_cache_hits;
                fresh.state_cache_tokens = self.scheduler.state_cache_tokens;
                self.scheduler = fresh;
            }
            Err(e) => {
                eprintln!("[fllm-rs] cannot rebuild the KV block pool for the relaunch ({e}); keeping the old scheduler");
            }
        }
        self.pending_logits.clear();
        self.pending_choices.clear();
        self.constraints.clear();
        self.draft_q.clear();
        self.held_firsts.clear();
        self.beams.clear();
        self.beam_seq.clear();
        self.beam_outbox.clear();
        self.beam_results.clear();
        self.beam_failures.clear();
        self.plain_round = None;
        self.spec_pending.clear();
        self.image_embeddings.clear();
        self.mrope_positions.clear();
        self.deepstack.clear();
        self.visible_lengths.clear();
        self.swap_store.clear();
        self.state_on_disk.clear();
        self.state_pending_on_disk.clear();
        self.kv_warmed = false;
        self.reload_memory_only = false;
        // the spill thread's in-flight writes name blocks of the dead pool; the spill queue is
        // drained by the next round (the tier is off in a group, so nothing is queued)
        self.spill_sent = 0;
        self.kv_reloaded = 0;
    }
    pub(crate) fn decoder(
        slot: &Option<crate::rust_decoder::RustDecoder>,
    ) -> Result<&crate::rust_decoder::RustDecoder, String> {
        slot.as_ref()
            .ok_or_else(|| "model compute is not initialized (call attach_compute)".to_owned())
    }
    pub fn attach_image_embeddings(
        &mut self,
        sid: i64,
        embeddings: Vec<(usize, Vec<f32>)>,
    ) -> Result<(), String> {
        if embeddings.is_empty() {
            return Ok(());
        }
        Self::decoder(&self.decoder)?;
        let seq = self
            .scheduler
            .sequences
            .get_mut(&sid)
            .ok_or("unknown media sequence")?;
        if embeddings.iter().any(|(p, x)| {
            *p >= seq.prefill_target
                || x.len() != self.model.hidden_size()
                || x.iter().any(|v| !v.is_finite())
        }) {
            return Err("invalid image embeddings".into());
        }
        if seq.sampling.choices > 1 {
            return Err("shared choices cannot use image embeddings".into());
        }
        seq.has_media = true;
        seq.constrained = true;
        // embeddings attached by hand carry no picture hash: derive one from the overrides
        // themselves, so this sequence can never share blocks with another picture. The
        // server path (attach_media) overwrites it with the per-item hashes of place_media.
        if seq.media_hash.is_none() {
            seq.media_hash = Some(crate::vision::media_hash::hash_overrides(&embeddings));
            let mut first: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
            for (position, row) in &embeddings {
                let key = row.iter().map(|v| u64::from(v.to_bits())).fold(0u64, |a, b| a.wrapping_mul(0x100000001b3) ^ b);
                first.entry(key).and_modify(|p| *p = (*p).min(*position)).or_insert(*position);
            }
            seq.media_item_hashes = first.values().copied().map(|pos| (pos, seq.media_hash.unwrap())).collect();
            seq.media_item_hashes.sort_unstable();
        }
        self.image_embeddings
            .insert(sid, embeddings.into_iter().collect());
        Ok(())
    }

    /// Attaches the embeddings and position ids of a prompt with media to a submitted sequence.
    pub fn attach_media(
        &mut self,
        sid: i64,
        inputs: crate::vision::pipeline::MediaInputs,
    ) -> Result<(), String> {
        if let Some(positions) = &inputs.mrope {
            if !Self::decoder(&self.decoder)?.supports_mrope() {
                return Err("this model has no multimodal rotary (M-RoPE) sections; re-convert the checkpoint with this version of fllm-rs".into());
            }
            let length = self.scheduler.sequences.get(&sid).map(|s| s.prefill_target);
            if length != Some(positions.prompt.len()) {
                return Err("multimodal positions do not match the prompt".into());
            }
        }
        if !inputs.deepstack.is_empty() {
            let layers = Self::decoder(&self.decoder)?.layer_count();
            let hidden = self.model.hidden_size();
            if inputs.deepstack.len() > layers
                || inputs.deepstack.iter().flatten().any(|(_, v)| v.len() != hidden || v.iter().any(|x| !x.is_finite()))
            {
                return Err("invalid DeepStack features".into());
            }
        }
        // the hash of the pictures rides with the inputs (place_media computed it from the
        // embeddings): set it on the sequence before anything can be admitted, so a caller
        // cannot attach media and forget it
        if inputs.media_hash.is_some() {
            if let Some(seq) = self.scheduler.sequences.get_mut(&sid) {
                seq.media_hash = inputs.media_hash;
            }
        }
        if !inputs.media_item_hashes.is_empty() {
            if let Some(seq) = self.scheduler.sequences.get_mut(&sid) {
                seq.media_item_hashes = inputs.media_item_hashes.clone();
            }
        }
        self.attach_image_embeddings(sid, inputs.overrides)?;
        if let Some(positions) = inputs.mrope {
            self.mrope_positions.insert(sid, positions);
        }
        if let Some(vis) = inputs.visible_lengths {
            self.visible_lengths.insert(sid, vis);
        }
        if !inputs.deepstack.is_empty() {
            let mut by_position: std::collections::HashMap<usize, Vec<Vec<f32>>> = Default::default();
            for (level, rows) in inputs.deepstack.into_iter().enumerate() {
                for (position, values) in rows {
                    let entry = by_position.entry(position).or_default();
                    entry.resize(level + 1, Vec::new());
                    entry[level] = values;
                }
            }
            self.deepstack.insert(sid, by_position);
        }
        Ok(())
    }

    /// What the disk tier holds, for `GET /admin/kv-tier`.
    /// Spills of the disk tier that are queued or running (the tests wait for them after a save).
    pub fn kv_tier_writes_pending(&self) -> u64 {
        self.spill_sent.saturating_sub(self.kv_tier.writes_done()) + self.kv_tier.writes_in_flight()
    }

    /// Whether the disk tier holds a recurrent-state checkpoint of `hash` (tests and the admin report).
    pub fn kv_tier_has_state(&self, hash: u64) -> bool {
        self.kv_tier.has_state(hash)
    }

    /// The state files of the disk tier (hash, fingerprint, tokens): what a restart would find.
    pub fn kv_tier_state_entries(&self) -> Vec<(u64, String, usize)> {
        crate::mem::state_disk::entries(&self.kv_tier)
    }

    /// The directory of the disk tier (its model-identity folder), for tests that damage a state file.
    pub fn kv_tier_dir(&self) -> Option<std::path::PathBuf> {
        self.kv_tier.dir().map(|d| d.to_path_buf())
    }

    pub fn kv_tier_stats(&self) -> serde_json::Value {
        let mut stats = self.kv_tier.stats();
        stats["reloaded_blocks"] = serde_json::json!(self.kv_reloaded);
        if let Some(queue) = &self.spill_tx {
            stats["spill_queue_bytes"] = serde_json::json!(queue.queued_bytes());
            stats["spill_queue_dropped"] = serde_json::json!(queue.dropped());
        }
        stats
    }

    /// Whether every state write handed to the spill thread has settled (written or failed): the shutdown flush waits on it.
    pub fn state_writes_settled(&self) -> bool {
        self.kv_tier.state_writes_settled()
    }

    /// Whether everything handed to the writer thread is on the disk: the states and the KV blocks they start from. A state without its blocks
    /// is of no use after a restart, so a normal stop waits for both.
    pub fn disk_writes_settled(&self) -> bool {
        self.state_writes_settled() && self.spills_settled()
    }

    /// The KV blocks of the disk tier: hash, tokens and bytes of KV of each.
    #[cfg(test)]
    pub(crate) fn kv_tier_blocks(&self) -> Vec<(u64, usize, usize)> {
        self.kv_tier.entries().into_iter().map(|b| (b.hash, b.tokens.len(), self.kv_tier.load(b.hash).map_or(0, |kv| kv.len()))).collect()
    }

    /// Empties the disk tier; returns how many blocks were removed.
    pub fn clear_kv_tier(&mut self) -> usize {
        self.state_pending_on_disk.clear();
        let removed = self.kv_tier.clear();
        self.state_on_disk.clear();
        self.scheduler.ckpt_disk.clear();
        removed
    }

    /// Reads cached blocks back from the disk tier and registers them in the prefix cache, parents before children, so a
    /// prompt can hit the cache right after a restart. Returns how many blocks were taken.
    /// Whether this decoder is one stage of a split model: byte-moving KV paths
    /// (tier spill/reload/prefetch/warm, checkpoint restore, transfer, swap) see
    /// the leader's buffers only and stay off then; block *numbers* (the prefix
    /// cache, the scheduler) are rank-local and safe.
    fn split_decoder(&self) -> bool {
        self.decoder.as_ref().is_some_and(|d| d.is_parallel())
    }

    pub fn warm_prefix_cache(&mut self, limit: usize) -> Result<usize, String> {
        if !self.kv_tier.enabled() || self.split_decoder() {
            return Ok(0);
        }
        // recurrent-state checkpoints of this identity are usable once their KV blocks are back (admission checks the blocks);
        // register them here too, for a tier that was set without `use_tier_for`
        let mine = self.state_fingerprint();
        let found: Vec<(u64, usize)> = crate::mem::state_disk::entries(&self.kv_tier).into_iter().filter(|(_, fp, _)| *fp == mine).map(|(h, _, tokens)| (h, tokens)).collect();
        if !found.is_empty() {
            self.state_on_disk.extend(found.iter().map(|(h, _)| *h));
            self.scheduler.note_disk_checkpoints(&found);
        }
        let stored = self.kv_tier.entries();
        // every stored block by its hash, and which hashes are the parent of another block: the leaves are the ones that are not
        let mut by_hash: std::collections::HashMap<u64, crate::mem::kv_tier::Stored> = std::collections::HashMap::new();
        let mut has_child: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for block in stored {
            has_child.insert(block.parent);
            by_hash.insert(block.hash, block);
        }
        let seed = crate::scheduler::prefix_seed();
        let mut leaves: Vec<u64> = by_hash.keys().copied().filter(|hash| !has_child.contains(hash)).collect();
        leaves.sort_unstable();
        let mut registered = 0usize;
        // Every path from the root to a leaf is read back (the cache is a tree: prompts that share a start share its blocks, and a block
        // that is in the cache already is not read again). It used to follow one single path, so a restart gave back one chain only.
        for leaf in leaves {
            if registered >= limit {
                break;
            }
            let mut path: Vec<&crate::mem::kv_tier::Stored> = Vec::new();
            let mut cursor = leaf;
            let rooted = loop {
                let Some(block) = by_hash.get(&cursor) else { break false };
                path.push(block);
                if block.parent == seed {
                    break true;
                }
                cursor = block.parent;
                if path.len() > by_hash.len() {
                    break false; // a loop in damaged files
                }
            };
            // a chain whose start is not on the tier cannot be verified: without the root the hash chain is unverifiable
            if !rooted {
                continue;
            }
            path.reverse();
            let Some(first) = path.iter().position(|block| self.scheduler.prefix_block_of(block.hash).is_none()) else { continue };
            // blocks first: a block has to hold its KV before the tree may point at it
            let room = limit - registered;
            let mut taken: Vec<i64> = Vec::new();
            for block in &path[first..] {
                if taken.len() >= room {
                    break;
                }
                let Some(bytes) = self.kv_tier.load_for(block.hash, &block.tokens) else { break };
                let Ok(bid) = self.scheduler.alloc_free_block() else { break };
                if self.kv_import_block(bid as usize, &bytes).is_err() {
                    self.scheduler.free_block(bid);
                    break;
                }
                taken.push(bid);
            }
            if taken.is_empty() {
                continue;
            }
            let mut entries: Vec<(u64, Vec<i64>, i64)> =
                path[..first].iter().filter_map(|block| self.scheduler.prefix_block_of(block.hash).map(|bid| (block.hash, block.tokens.clone(), bid))).collect();
            entries.extend(taken.iter().zip(&path[first..]).map(|(bid, block)| (block.hash, block.tokens.clone(), *bid)));
            let registered_now = matches!(self.scheduler.extend_prefix_chain(&entries), Ok(true));
            // the cache took its own reference on every block it registered; give back the one from the allocation, or the cache can
            // neither evict these blocks nor clear them and the pool a restart warmed is lost for good
            for bid in &taken {
                self.scheduler.free_block(*bid);
            }
            if registered_now {
                registered += taken.len();
            }
        }
        Ok(registered)
    }

    /// Tells the KV tiers which model they hold blocks for. `weights` names what the weights are (the digest of the model file, plus
    /// whatever changes them after loading, like adapters); the KV cache format and the block size are added here. Blocks on disk then
    /// go into a folder of that identity, so a server with another quantization on the same folder neither reads nor deletes them.
    /// Call it before the first step.
    #[cfg(test)]
    pub(crate) fn set_cache_identity_for_test(&mut self, weights: &str) {
        self.cache_weights = weights.to_owned();
    }

    pub fn set_cache_identity(&mut self, weights: &str) {
        self.cache_weights = weights.to_owned();
        if !self.kv_tier.enabled() {
            return;
        }
        let tier = crate::mem::kv_tier::KvTier::from_env();
        self.use_tier_for(tier, weights);
    }

    /// Makes `tier` the KV tier of this runtime, for the identity of these weights and this runtime's KV cache format and block size.
    pub(crate) fn use_tier_for(&mut self, tier: crate::mem::kv_tier::KvTier, weights: &str) {
        self.cache_weights = weights.to_owned();
        let identity = format!("{weights}|{}", self.kv_fingerprint());
        let tier = std::sync::Arc::new(tier.with_identity(&identity));
        let mine = crate::mem::state_disk::fingerprint(&identity);
        let found: Vec<(u64, usize)> = crate::mem::state_disk::entries(&tier).into_iter().filter(|(_, fp, _)| *fp == mine).map(|(h, _, tokens)| (h, tokens)).collect();
        self.state_on_disk = found.iter().map(|(h, _)| *h).collect();
        self.scheduler.note_disk_checkpoints(&found);
        let (spill_tx, state_evictions_rx) = spawn_spill_writer_ev(std::sync::Arc::clone(&tier), spill_queue_budget(self.state_ckpts.budget())).map(|(tx, rx)| (Some(tx), Some(rx))).unwrap_or((None, None));
        self.spill_tx = spill_tx;
        self.state_evictions_rx = state_evictions_rx;
        self.prefetch_tx = spawn_prefetcher(std::sync::Arc::clone(&tier));
        self.spill_sent = 0;
        self.kv_tier = tier;
    }


    /// Sets the directory of `POST /slots/{id}` save/restore/erase (`--slot-save-path`); without it the actions are off.
    pub fn set_slot_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.slot_dir = dir;
    }

    /// Whether slot save/restore/erase is configured.
    pub fn slot_dir_enabled(&self) -> bool {
        self.slot_dir.is_some()
    }


    fn slot_path(&self, filename: &str) -> Result<std::path::PathBuf, String> {
        let dir = self.slot_dir.as_ref().ok_or_else(|| "slot save/restore is not configured (start the server with --slot-save-path DIR)".to_string())?;
        if filename.is_empty() || filename.contains('/') || filename.contains('\\') || filename == "." || filename == ".." || filename.contains('\0') {
            return Err(format!("invalid slot filename '{filename}': a plain file name without path separators is required"));
        }
        Ok(dir.join(filename))
    }

    /// `POST /slots/{id}?action=save`: writes the prompt cache of slot `slot` (the prompt of the sequence that ran there, with its
    /// KV blocks and, for a recurrent model, its state checkpoint at the last full block) to `filename` in the slot directory.
    /// Returns `(prompt tokens saved, bytes written)`. The save goes through the prefix cache, so the prompt must have been
    /// prefilled on this server; a salted prompt is refused by name.
    pub fn slot_save(&mut self, slot: usize, filename: &str) -> Result<(usize, usize), String> {
        let path = self.slot_path(filename)?;
        let (tokens, salted, has_media) = self
            .slot_prompt(slot)
            .ok_or_else(|| format!("slot {slot} holds no finished prompt to save; run a prompt on it first"))?;
        if salted {
            return Err(format!("slot {slot}: its prompt was read under a cache_salt and cannot be saved (the file would name blocks nobody else may reuse)"));
        }
        // a prompt with media cannot be saved faithfully: the file names blocks by the hash
        // of their tokens alone, and placeholder tokens do not say which picture they hold,
        // so a restore could hand another picture's KV to a same-sized placeholder
        if has_media {
            return Err(format!("slot {slot}: its prompt carries media and cannot be saved (placeholder tokens do not name the picture, so a restored block could belong to another picture)"));
        }
        let chain = self.kv_export_prompt(&tokens)?;
        if chain.blocks.is_empty() {
            return Err(format!("slot {slot}: none of its prompt blocks are in the cache any more; run the prompt again before saving"));
        }
        let (mut payload, mut checkpoint_tokens) = (Vec::new(), 0usize);
        if self.scheduler.cfg.state_checkpoints {
            let covered = chain.blocks.len() * self.scheduler.cfg.block_size;
            let mut prev = crate::scheduler::prefix_seed();
            let mut hash = 0u64;
            for block in &chain.blocks {
                hash = crate::mem::prefix_cache::PrefixCache::hash_chain(prev, &block.tokens);
                prev = hash;
            }
            if let Some((cached, tokens_covered)) = self.state_ckpts.take_copy(hash) {
                if tokens_covered == covered {
                    let snapshot = cached.restore_exact();
                    payload = crate::rust_decoder::CachedSequenceSnapshot::encode_exact(&snapshot);
                    checkpoint_tokens = covered;
                }
            }
            if payload.is_empty() {
                return Err(format!("slot {slot}: the recurrent state checkpoint at {covered} tokens is not held any more; run the prompt again before saving"));
            }
        }
        let n_saved = chain.blocks.len() * self.scheduler.cfg.block_size;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("creating {}: {e}", parent.display()))?;
        }
        let bytes = crate::mem::slot_file::encode(&self.state_fingerprint(), self.scheduler.cfg.block_size, &tokens, &chain, &payload, checkpoint_tokens);
        let written = bytes.len();
        let temporary = path.with_extension("slot.part");
        std::fs::File::create(&temporary)
            .and_then(|mut file| {
                use std::io::Write;
                file.write_all(&bytes)?;
                file.sync_data()
            })
            .map_err(|e| format!("writing {}: {e}", temporary.display()))?;
        std::fs::rename(&temporary, &path).map_err(|e| format!("renaming {} to {}: {e}", temporary.display(), path.display()))?;
        Ok((n_saved, written))
    }

    /// `POST /slots/{id}?action=restore`: reads `filename` from the slot directory, imports its KV blocks, and (for a recurrent
    /// model) puts its state checkpoint into RAM and into the scheduler index, so the next prompt that starts like the saved one
    /// resumes from it. Returns `(prompt tokens restored, bytes read)`.
    pub fn slot_restore(&mut self, _slot: usize, filename: &str) -> Result<(usize, usize), String> {
        let path = self.slot_path(filename)?;
        let bytes = std::fs::read(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let read_bytes = bytes.len();
        let file = crate::mem::slot_file::decode(&bytes, &self.state_fingerprint(), self.scheduler.cfg.block_size)?;
        if file.tokens.is_empty() {
            return Err("slot file holds no prompt".into());
        }
        let (imported, _present) = self.kv_import_chain(&file.chain)?;
        if imported == 0 && !file.chain.blocks.is_empty() {
            // every block was already cached: the import still succeeded, the prompt is usable
        }
        let restored = file.chain.blocks.len() * file.block_size;
        if !file.state_payload.is_empty() {
            if !self.scheduler.cfg.state_checkpoints {
                return Err("slot file holds a recurrent state, but this server keeps no state checkpoints (the model has no recurrent layers, FLLM_STATE_CACHE=off, or the prefix cache is off)".into());
            }
            let snapshot = crate::rust_decoder::CachedSequenceSnapshot::decode_exact(&file.state_payload)
                .map_err(|e| format!("slot file state refused: {e}"))?;
            let mut prev = crate::scheduler::prefix_seed();
            let mut hash = 0u64;
            for block in &file.chain.blocks {
                hash = crate::mem::prefix_cache::PrefixCache::hash_chain(prev, &block.tokens);
                prev = hash;
            }
            let covered = file.chain.blocks.len() * file.block_size;
            if file.checkpoint_tokens != covered {
                return Err(format!("slot file checkpoint covers {} tokens, its chain {} blocks", file.checkpoint_tokens, file.chain.blocks.len()));
            }
            let bytes_held = snapshot.bytes();
            let cached = crate::rust_decoder::CachedSequenceSnapshot::Exact(snapshot);
            for gone in self.state_ckpts.insert(hash, covered, bytes_held, cached) {
                self.scheduler.forget_checkpoint(gone);
            }
            self.scheduler.note_checkpoint(hash, covered);
        }
        Ok((restored, read_bytes))
    }

    /// `POST /slots/{id}?action=erase`: drops the saved prompt of slot `slot` and its checkpoint from the caches. Returns how
    /// many prompt tokens the slot held (0 when it held none).
    pub fn slot_erase(&mut self, slot: usize) -> Result<usize, String> {
        let Some((tokens, salt, has_media)) = self.slot_saved.get(&slot).map(|(t, s, m)| (t.clone(), *s, *m)) else { return Ok(0) };
        let n_erased = tokens.len();
        // a prompt with media: its blocks were keyed with the picture hashes, which a slot
        // file does not store, so its checkpoint hash cannot be recomputed here; the RAM
        // checkpoint of a media prompt is dropped when its group is evicted instead
        if has_media {
            return Ok(n_erased);
        }
        let mut prev = crate::scheduler::prefix_seed();
        // a salted prompt's hashes are under its salt: recompute them the same way admission does; only the RAM checkpoint goes
        prev ^= salt;
        let mut n_full = tokens.len().saturating_sub(1) / self.scheduler.cfg.block_size;
        if n_full == 0 {
            n_full = tokens.len() / self.scheduler.cfg.block_size;
        }
        let mut hash = prev;
        for b in 0..n_full {
            hash = crate::mem::prefix_cache::PrefixCache::hash_chain(hash, &tokens[b * self.scheduler.cfg.block_size..(b + 1) * self.scheduler.cfg.block_size]);
        }
        self.state_ckpts.forget_one(hash);
        self.scheduler.forget_checkpoint(hash);
        Ok(n_erased)
    }

    /// Records the finished sequence as the last prompt of its slot (the slot it was admitted on, see `slot_of`).
    fn record_slot(&mut self, sid: i64) {
        let Some(seq) = self.scheduler.sequences.get(&sid) else { return };
        // the prompt is the token list without the generated answer
        let prompt_len = seq.tokens.len().saturating_sub(seq.output_len);
        if prompt_len == 0 {
            return;
        }
        let Some(slot) = seq.assigned_slot else { return };
        let prompt = seq.tokens[..prompt_len].to_vec();
        let salt = seq.prefix_salt;
        let has_media = seq.has_media;
        self.slot_saved.insert(slot, (prompt, salt, has_media));
    }

    /// The slot a sequence runs on: assigned at admission (its `id_slot` hint when free, otherwise a free slot,
    /// see `Scheduler::free_slot_for`). `None` while it waits or after it left, so beam hypotheses and output-cache
    /// replays that never held a slot report none instead of slot 0.
    fn slot_of(&self, sid: i64) -> Option<usize> {
        self.scheduler.sequences.get(&sid).and_then(|s| s.assigned_slot)
    }

    /// The slots the scheduler currently runs on, for `GET /slots` (a slot is processing while a sequence holds it).
    pub fn running_slots(&self) -> Vec<usize> {
        self.scheduler.running.iter().filter_map(|sid| self.scheduler.sequences.get(sid).and_then(|s| s.assigned_slot)).collect()
    }

    /// Every sequence the scheduler holds right now (running first, then waiting), as text-free
    /// rows for the telemetry snapshot and the monitor. The per-request rate is the generated
    /// count over the age since it was enqueued; a just-admitted sequence reports 0.
    pub fn slot_rows(&self) -> Vec<SlotRow> {
        let mut rows: Vec<SlotRow> = Vec::new();
        let push = |seq: &Sequence, rows: &mut Vec<SlotRow>| {
            let age_s = seq.enqueued.elapsed().as_secs_f64();
            let generated = seq.output_len;
            rows.push(SlotRow {
                slot: seq.assigned_slot,
                state: seq.state.clone(),
                prompt_tokens: seq.tokens.len().saturating_sub(seq.output_len),
                generated_tokens: generated,
                age_s,
                tokens_per_s: if age_s > 0.0 { generated as f64 / age_s } else { 0.0 },
            });
        };
        for sid in &self.scheduler.running {
            if let Some(seq) = self.scheduler.sequences.get(sid) {
                push(seq, &mut rows);
            }
        }
        for sid in &self.scheduler.waiting {
            if let Some(seq) = self.scheduler.sequences.get(sid) {
                push(seq, &mut rows);
            }
        }
        rows
    }

    /// The prompt, whether it was salted and whether it carried media, of the last finished
    /// sequence on `slot`.
    fn slot_prompt(&self, slot: usize) -> Option<(Vec<i64>, bool, bool)> {
        self.slot_saved.get(&slot).map(|(tokens, salt, media)| (tokens.clone(), *salt != 0, *media))
    }


    /// Geometry of this server's KV cache: a chain exported by another server is only taken when this matches.
    pub fn kv_fingerprint(&self) -> String {
        let (key_format, value_format) = self.model.kv_formats();
        let cfg = self.model.config();
        format!(
            "{}:{}x{}x{}x{}:{}:{}:{}",
            cfg.arch,
            cfg.layers,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.value_dim,
            self.model.block_size(),
            key_format.name(),
            value_format.name()
        )
    }

    /// Disaggregated serving, prefill side: the full KV blocks the prefix cache holds for the start of `tokens` (a prompt this server has
    /// just prefilled), exported to host memory. Stops at the first block that is not cached.
    pub fn kv_export_prompt(&mut self, tokens: &[i64]) -> Result<crate::kv_transfer::KvChain, String> {
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) {
            return Err("KV export is not available for a model split over several devices (blocks live per stage)".into());
        }
        let mut blocks = Vec::new();
        for (_, segment, block) in self.scheduler.cached_prompt_chain(tokens) {
            let Some(block) = block else { break };
            blocks.push(crate::kv_transfer::KvBlock { tokens: segment, bytes: self.kv_export_block(block as usize)? });
        }
        Ok(crate::kv_transfer::KvChain { fingerprint: self.kv_fingerprint(), salt: 0, block_size: self.scheduler.cfg.block_size, blocks })
    }

    /// Disaggregated serving, decode side: take a chain exported by a prefill server into this server's paged cache and prefix cache.
    /// Returns `(blocks imported, blocks that were cached already)`. A request for the same prompt then reuses all of them.
    pub fn kv_import_chain(&mut self, chain: &crate::kv_transfer::KvChain) -> Result<(usize, usize), String> {
        if self.decoder.as_ref().is_some_and(|d| d.is_parallel()) {
            return Err("KV import is not available for a model split over several devices (blocks live per stage)".into());
        }
        if chain.fingerprint != self.kv_fingerprint() || chain.block_size != self.scheduler.cfg.block_size {
            return Err(format!(
                "the KV chain comes from a different cache layout ({}, blocks of {}); this server has {}, blocks of {}",
                chain.fingerprint,
                chain.block_size,
                self.kv_fingerprint(),
                self.scheduler.cfg.block_size
            ));
        }
        if crate::scheduler::prefix_seed() != 0 || chain.salt != 0 {
            return Err("disaggregated serving needs the default prefix identity (no FLLM_PREFIX_SALT and no cache_salt): blocks under another identity would never be reused".into());
        }
        if !self.scheduler.cfg.prefix_cache {
            return Err("this server runs without a prefix cache; imported blocks could not be reused".into());
        }
        let mut path: Vec<(u64, Vec<i64>, i64)> = Vec::new();
        let mut taken: Vec<i64> = Vec::new();
        let mut prev = 0u64;
        let (mut present, mut stopped) = (0usize, None);
        for block in &chain.blocks {
            if block.tokens.len() != chain.block_size {
                return Err("the KV chain holds a block of the wrong size".into());
            }
            prev = crate::mem::prefix_cache::PrefixCache::hash_chain(prev, &block.tokens);
            if let Some(existing) = self.scheduler.prefix_block_of(prev) {
                path.push((prev, block.tokens.clone(), existing));
                present += 1;
                continue;
            }
            let Ok(fresh) = self.scheduler.alloc_free_block() else {
                stopped = Some("no free KV block left");
                break;
            };
            if let Err(error) = self.kv_import_block(fresh as usize, &block.bytes) {
                self.scheduler.free_block(fresh);
                stopped = Some("a block could not be written");
                tracing::warn!("KV import stopped: {error}");
                break;
            }
            path.push((prev, block.tokens.clone(), fresh));
            taken.push(fresh);
        }
        let registered = self.scheduler.extend_prefix_chain(&path).map_err(|e| e.to_string());
        // the cache took its own reference on every block it registered; give back the one from the allocation
        for block in &taken {
            self.scheduler.free_block(*block);
        }
        registered?;
        if let Some(why) = stopped {
            tracing::warn!("KV import took {} of {} blocks: {why}", taken.len(), chain.blocks.len());
        }
        Ok((taken.len(), present))
    }

    /// The disk tier, pulled through while the server runs: a waiting request whose prompt starts with blocks that the prefix cache dropped
    /// under memory pressure gets them back from disk before it is admitted, instead of computing them again. (The tier writes every block
    /// when it is registered, so a dropped block is still there as long as the disk budget keeps it.) Only chains without a `cache_salt` are
    /// on disk. At most 256 blocks a round, and never so many that the free pool is used up: a block the cache holds can be evicted again,
    /// one a running sequence needs cannot. The read happens on the worker thread, between two rounds.
    /// For the requests that wait behind the first one: the blocks of their prompts that the cache dropped and the disk has are queued for
    /// the prefetch thread, which moves them into memory while the worker computes. When the request is admitted, the reload then finds
    /// them in memory instead of reading the disk. Returns how many blocks were queued.
    fn prefetch_for_waiting(&mut self) -> usize {
        if self.split_decoder() || self.prefetch_tx.is_none() || !self.scheduler.cfg.prefix_cache || self.scheduler.waiting.is_empty() {
            return 0;
        }
        let waiting: Vec<i64> = self.scheduler.waiting.iter().copied().collect();
        let mut hashes = Vec::new();
        for sid in waiting {
            let Some(sequence) = self.scheduler.sequences.get(&sid) else { continue };
            // only the plain text chain is on disk: a salted prompt and media without a hash
            // have nothing there; for a prompt with media the chain stops before its first
            // picture (its blocks before it are on the tier and keep the plain chain)
            if sequence.prefix_salt != 0 || !sequence.cacheable() {
                continue;
            }
            let tokens = sequence.tokens.clone();
            let full = (tokens.len().saturating_sub(1) / self.scheduler.cfg.block_size).min(sequence.first_media_pos() / self.scheduler.cfg.block_size.max(1));
            let chain = self.chain_of(&tokens, full);
            // what the cache holds is not needed; the rest of the chain is, from the first block it lacks
            if let Some(first) = chain.iter().position(|(_, _, block)| block.is_none()) {
                hashes.extend(chain[first..].iter().map(|(hash, _, _)| *hash).take(PREFETCH_BLOCKS));
            }
        }
        let queued = self.kv_tier.request_prefetch(&hashes);
        if queued > 0 {
            if let Some(tx) = &self.prefetch_tx {
                let _ = tx.try_send(());
            }
        }
        queued
    }

    fn reload_for_waiting(&mut self) {
        // While sequences run, a long read would hold up their next token; with nobody running there is nobody to hold up, and a
        // long prefix (a whole codebase) should come back in one go.
        let per_round = if self.scheduler.running.is_empty() { RELOAD_IDLE_BLOCKS } else { RELOAD_BUSY_BLOCKS };
        if self.split_decoder() || !self.kv_tier.enabled() || !self.scheduler.cfg.prefix_cache || self.scheduler.waiting.is_empty() {
            return;
        }
        let waiting: Vec<i64> = self.scheduler.waiting.iter().copied().collect();
        let mut budget = per_round;
        // While sequences run, the disk belongs to the prefetch thread: the worker takes what is in memory already and leaves the rest
        // to be moved there, so a slow disk never sits between two tokens. Without a prefetch thread (no memory tier) the worker reads the
        // disk itself, as it did before; with nobody running there is nobody to hold up either.
        self.reload_memory_only = !self.scheduler.running.is_empty() && self.prefetch_tx.is_some();
        for sid in waiting {
            if budget == 0 {
                break;
            }
            budget -= self.reload_prompt(sid, budget);
        }
        self.reload_memory_only = false;
    }

    /// Returns how many blocks of the prompt of `sid` were taken from the disk tier.
    /// The chain of the first `full` blocks of `tokens` as `try_admit` looks it up, each with the block the cache holds for it.
    fn chain_of(&self, tokens: &[i64], full: usize) -> PromptChain {
        let size = self.scheduler.cfg.block_size;
        let mut prev = crate::scheduler::prefix_seed();
        let mut chain = Vec::with_capacity(full);
        for b in 0..full {
            let segment = tokens[b * size..(b + 1) * size].to_vec();
            prev = crate::mem::prefix_cache::PrefixCache::hash_chain(prev, &segment);
            chain.push((prev, segment, self.scheduler.prefix_block_of(prev)));
        }
        chain
    }

    fn reload_prompt(&mut self, sid: i64, budget: usize) -> usize {
        let size = self.scheduler.cfg.block_size;
        let Some(sequence) = self.scheduler.sequences.get(&sid) else { return 0 };
        // a request that is not on the tier at all (a `cache_salt`, media without a hash) has
        // nothing to read back. For a prompt with media only the blocks before its first
        // picture are on disk: their tokens name them, a picture block's tokens do not.
        if sequence.prefix_salt != 0 || !sequence.cacheable() {
            return 0;
        }
        let full = (sequence.tokens.len().saturating_sub(1) / size).min(sequence.first_media_pos() / size.max(1));
        let tokens = sequence.tokens.clone();
        self.reload_tokens(&tokens, full, budget)
    }

    /// Reads the blocks of the first `full` blocks of `tokens` that the prefix cache dropped back from the tiers. Returns how many.
    /// With `reload_memory_only` only the blocks that are in memory are taken (the chain stops at the first that is not).
    fn reload_tokens(&mut self, tokens: &[i64], full: usize, budget: usize) -> usize {
        let mut chain = self.chain_of(tokens, full);
        // the cache is a tree, so what is missing is the end of the chain; its first missing block has a cached parent
        let Some(first) = chain.iter().position(|(_, _, block)| block.is_none()) else { return 0 };
        // how many blocks from there the disk really has: a prompt the server has never seen has none, and then nothing may be touched
        let memory_only = self.reload_memory_only;
        let on_disk = chain[first..]
            .iter()
            .take(budget)
            .take_while(|(hash, _, _)| if memory_only { self.kv_tier.has_in_memory(*hash) } else { self.kv_tier.has(*hash) })
            .count();
        if on_disk == 0 {
            return 0;
        }
        // The pool of a busy server is full of cached blocks nobody uses, so the free blocks alone would allow almost nothing (measured: 6
        // of 35 blocks). Make room by dropping the oldest cached blocks no sequence holds, which is what admitting the request would do
        // anyway, but keep the reserve: the request needs a block of its own for what it computes.
        let reserve = self.scheduler.cfg.watermark_blocks + 1;
        let available = self.scheduler.bm.allocator.available();
        let (first, chain) = if available < on_disk + reserve {
            self.scheduler.reclaim_cache(on_disk + reserve - available);
            // the blocks that were dropped may have been the start of this very chain
            chain = self.chain_of(tokens, full);
            let Some(first) = chain.iter().position(|(_, _, block)| block.is_none()) else { return 0 };
            (first, chain)
        } else {
            (first, chain)
        };
        let spare = self.scheduler.bm.allocator.available().saturating_sub(reserve);
        let limit = budget.min(spare);
        let mut taken: Vec<i64> = Vec::new();
        for (hash, segment, cached) in &chain[first..] {
            if taken.len() >= limit || cached.is_some() {
                break;
            }
            let Some(bytes) = self.kv_tier.load_for(*hash, segment) else { break };
            let Ok(fresh) = self.scheduler.alloc_free_block() else { break };
            if self.kv_import_block(fresh as usize, &bytes).is_err() {
                self.scheduler.free_block(fresh);
                break;
            }
            taken.push(fresh);
        }
        if taken.is_empty() {
            return 0;
        }
        let mut path: Vec<(u64, Vec<i64>, i64)> = chain[..first].iter().filter_map(|(h, s, b)| b.map(|b| (*h, s.clone(), b))).collect();
        path.extend(taken.iter().zip(&chain[first..]).map(|(bid, (h, s, _))| (*h, s.clone(), *bid)));
        let registered = self.scheduler.extend_prefix_chain(&path);
        // the cache took its own reference on every block it registered; give back the one from the allocation
        for bid in &taken {
            self.scheduler.free_block(*bid);
        }
        match registered {
            Ok(true) => {
                self.kv_reloaded += taken.len() as u64;
                taken.len()
            }
            _ => 0,
        }
    }

    /// Whether every block handed to the spill thread has been written (to memory and, with a folder, to disk). Used by the tests to know
    /// when the tier is at rest; the server never waits for it.
    pub fn spills_settled(&self) -> bool {
        self.kv_tier.writes_done() >= self.spill_sent && self.kv_tier.writes_in_flight() == 0
    }

    /// Keeps the prefix cache's blocks of the start of `tokens` out of eviction (`pin`), or lets them go. A pin first reads back what the
    /// cache dropped from the tiers, so a prefix that was written to memory or disk before can be pinned again after a restart. Returns
    /// `(blocks pinned or unpinned, full blocks of the prompt)`; the chain stops at the first block that is nowhere. Only requests
    /// without a `cache_salt` can be pinned: their blocks are the ones that are shared.
    pub fn pin_prefix(&mut self, tokens: &[i64], pin: bool) -> Result<PinOutcome, String> {
        if !self.scheduler.cfg.prefix_cache {
            return Err("this server runs without a prefix cache; there is nothing to pin".into());
        }
        let full = tokens.len() / self.scheduler.cfg.block_size;
        if pin && self.kv_tier.enabled() {
            self.reload_memory_only = false;
            let mut budget = RELOAD_IDLE_BLOCKS;
            while budget > 0 {
                let read = self.reload_tokens(tokens, full, budget);
                if read == 0 {
                    break;
                }
                budget = budget.saturating_sub(read);
            }
        }
        let (done, limited) = self.scheduler.pin_prompt(tokens, 0, pin);
        self.save_pins();
        Ok(PinOutcome { blocks: done, full_blocks: full, limited, limit_blocks: self.scheduler.pin_limit_blocks() })
    }

    /// Writes the pinned chains to the tier, so that a restart pins them again (`restore_pins`).
    fn save_pins(&self) {
        if self.kv_tier.enabled() {
            self.kv_tier.save_pins(&self.scheduler.pinned_heads());
        }
    }

    /// Pins again what was pinned before the restart. The blocks were read back by `warm_prefix_cache`; a chain that is not in the cache
    /// (it did not fit, or its files are gone) is skipped. Returns how many blocks were pinned.
    fn restore_pins(&mut self) -> usize {
        if self.split_decoder() {
            return 0;
        }
        let limit = self.scheduler.pin_limit_blocks();
        self.kv_tier.load_pins().into_iter().map(|head| self.scheduler.pin_chain_of(head, limit)).sum()
    }

    /// How many blocks of the prefix cache are pinned.
    pub fn pinned_blocks(&self) -> usize {
        self.scheduler.pinned_blocks()
    }

    /// Writes the blocks the scheduler just registered in the prefix cache to the disk tier, when one is configured.
    /// They are alive (the cache holds a reference), so their KV is still exactly what belongs to their hash.
    fn spill_pending(&mut self) {
        if self.split_decoder() {
            // exporting blocks would write the first stage's bytes to the tier
            self.scheduler.take_pending_spills();
            return;
        }
        // export on this thread (it owns the decoder), write on another (it owns the file I/O)
        let Some(tx) = self.spill_tx.clone() else {
            self.scheduler.take_pending_spills();
            return;
        };
        for (hash, parent, block, tokens) in self.scheduler.take_pending_spills() {
            if block < 0 {
                continue;
            }
            let bytes = match self.kv_export_block(block as usize) {
                Ok(bytes) => bytes,
                Err(error) => {
                    tracing::warn!("could not export block {block} for the disk tier: {error}");
                    continue;
                }
            };
            // a full queue drops the block: losing a cache entry is better than delaying a token
            if tx.try_push(SpillJob { hash, parent, tokens, bytes, state_job: None }) {
                self.spill_sent += 1;
            }
        }
    }

    /// One scheduler round, plus up to `multi_step - 1` further decode rounds on the same batch while it does not change (see
    /// `multi_step_batch`). The events of the rounds come back in order, so a sequence's tokens are never reordered; a sequence
    /// that stops (end token, `max_tokens`) leaves the batch, which ends the run of extra rounds before it could decode past
    /// its stop.
    /// Whether the parallel group is dead for good: asked from the control
    /// channel itself (its fabric was aborted), never from error wording — so
    /// errors outside `step()` count too, and a leader's own failed step (which
    /// aborts the group in `par_forward`) is seen at once.
    pub fn group_dead(&self) -> bool {
        if self.group_dead.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        self.decoder.as_ref().and_then(|d| d.par_ctx()).is_some_and(|par| par.control.aborted())
    }

    /// Whether a supervised group restart is in flight on the worker thread: new requests get
    /// 503 with `Retry-After` instead of queueing behind a worker that cannot read its queue
    /// until the group is back (the HTTP threads read this flag; it needs no lock).
    pub fn group_restarting(&self) -> bool {
        self.group_restarting.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The named cause of the group's death, for the 503 of new requests while it restarts.
    pub fn group_dead_cause(&self) -> Option<String> {
        self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Keep the cause of a dead group in `slot` from now on (the server hands in the one its
    /// HTTP threads read).
    pub(crate) fn share_group_cause(&mut self, slot: std::sync::Arc<std::sync::Mutex<Option<String>>>) {
        self.group_dead_cause = slot;
    }

    /// Mark the group dead with its cause (called by the worker loop when a step fails or the
    /// heartbeat aborts the fabric), so the 503 of new requests names why the group is away.
    pub fn name_group_dead(&self, cause: &str) {
        let mut slot = self.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(cause.to_owned());
        }
    }

    /// End the live group at once (abort the control fabric, which wakes every rank's wait with
    /// the named cause): used when a shutdown is requested during a supervised restart or a
    /// request timeout, so the worker thread stops between steps instead of waiting for a
    /// rendezvous that the other node may never answer. The decoder itself stays attached (the
    /// restart drops and relaunches it); a no-op without a parallel decoder.
    pub fn abort_live_group(&self, cause: &str) {
        if let Some(par) = self.decoder.as_ref().and_then(|d| d.par_ctx()) {
            par.control.abort_with(&format!("rank {}: {cause}", par.rank));
        }
    }

    pub fn step(&mut self) -> Result<Vec<TokenEvent>, String> {
        // Block-diffusion sessions run their own loop (block-shaped KV writes the scheduler step cannot express),
        // but they never starve the scheduler: when scheduler requests are active, one scheduler round and one
        // diffusion round run back to back in every step, so both make progress. With no scheduler work the
        // diffusion loop runs alone, which is the common single-model case.
        let has_diffusion = self.diffusion.as_ref().is_some_and(|d| d.has_work());
        let has_scheduler = !self.scheduler.requests.is_empty() || !self.scheduler.sequences.is_empty();
        if has_diffusion && has_scheduler {
            let mut events = self.step_round(None)?;
            events.extend(self.diffusion_step_events()?);
            return Ok(events);
        }
        if has_diffusion {
            return self.diffusion_step_events();
        }
        let mut events = self.step_round(None)?;
        for _ in 1..self.scheduler.cfg.multi_step.max(1) {
            let Some(batch) = self.multi_step_batch() else { break };
            events.extend(self.step_round(Some(batch))?);
            self.batch_stats.replayed_rounds += 1;
        }
        Ok(events)
    }

    /// Enables `rounds` decode rounds per scheduler round (`--multi-step`). Returns the number in effect: 1 (off) on an
    /// accelerator, because the multi-round path has only been verified on the host CPU backend; `FLLM_MULTI_STEP_UNVERIFIED=1`
    /// overrides that. Call after `attach_compute`.
    pub fn set_multi_step(&mut self, rounds: usize) -> Result<usize, String> {
        if rounds == 0 || rounds > 16 {
            return Err("multi-step must be between 1 and 16".into());
        }
        if self.decoder.is_none() {
            return Err("enable multi-step after attaching compute".into());
        }
        let unverified = matches!(std::env::var("FLLM_MULTI_STEP_UNVERIFIED").as_deref(), Ok("1"));
        let effective = if rounds > 1 && !self.shared_choices_cpu && !unverified { 1 } else { rounds };
        self.scheduler.cfg.multi_step = effective;
        Ok(effective)
    }

    /// The batch for another decode round, when the previous round was a plain decode round and nothing about it changed:
    /// the same sequences are running, nobody waits for admission, every sequence still has a token to decode and a free
    /// slot in its last block (or a block to take), and no request timed out. Anything that needs a decision between two
    /// tokens (speculation, grammar, media, beam search, a prompt still being computed) keeps the ordinary single step.
    fn multi_step_batch(&mut self) -> Option<crate::scheduler::ScheduledStep> {
        let decode = self.plain_round.take()?;
        if self.draft.is_some()
            || self.mtp.is_some()
            || self.suffix.is_some()
            || self.spec_head.is_some()
            || self.dspine.is_some()
            || self.scheduler.cfg.speculative_lookup > 0
            || !self.beams.is_empty()
            || !self.pending_choices.is_empty()
            || !self.scheduler.waiting.is_empty()
            || self.scheduler.running.len() != decode.len()
            || !self.scheduler.expired_requests(Instant::now()).is_empty()
        {
            return None;
        }
        let mut blocks = 0usize;
        for sid in &decode {
            let sequence = self.scheduler.sequences.get(sid)?;
            if sequence.state != "running"
                || !self.scheduler.running.contains(sid)
                || sequence.constrained
                || sequence.has_media
                || self.constraints.contains_key(sid)
                || self.pending_logits.contains_key(sid)
                || sequence.remaining_max() == 0
                || sequence.num_computed + 1 != sequence.tokens.len()
            {
                return None;
            }
            blocks += self.scheduler.bm.num_blocks_needed(*sid, 1).ok()?;
        }
        if blocks > self.scheduler.bm.allocator.available() {
            return None;
        }
        for sid in &decode {
            self.scheduler.bm.ensure_blocks(*sid, 1).ok()?;
        }
        Some(crate::scheduler::ScheduledStep { prefill: Vec::new(), decode, verify: Vec::new() })
    }

    /// The most sequences that may run while drafts are proposed (0: no limit; default 2, `FLLM_SPEC_MAX_RUNNING`).
    #[cfg(test)]
    pub(crate) fn set_speculative_max_running(&mut self, limit: usize) {
        self.scheduler.cfg.speculative_max_running = limit;
    }

    /// One round: schedule (or take the given batch), run the forward pass, sample, commit.
    fn step_round(&mut self, replay: Option<crate::scheduler::ScheduledStep>) -> Result<Vec<TokenEvent>, String> {
        self.plain_round = None;
        self.spill_pending();
        if !self.kv_warmed {
            self.kv_warmed = true;
            // a restart gives the whole chain back that the pool can hold (a fraction stays free for the first requests)
            let limit = self.scheduler.bm.allocator.available().saturating_sub((self.model.pool_blocks() / 8).max(8));
            match self.warm_prefix_cache(limit) {
                Ok(0) => {}
                Ok(count) => tracing::info!("warmed {count} prefix blocks from the disk tier"),
                Err(error) => tracing::warn!("could not warm the prefix cache from disk: {error}"),
            }
            match self.restore_pins() {
                0 => {}
                count => tracing::info!("pinned {count} prefix blocks again, as before the restart"),
            }
        }
        self.prefetch_for_waiting();
        self.reload_for_waiting();
        self.image_embeddings
            .retain(|sid, _| self.scheduler.sequences.contains_key(sid));
        self.draft_q.clear();
        let adaptive = self.scheduler.cfg.speculative_adaptive;
        let crowded = self.scheduler.cfg.speculative_max_running > 0
            && self.scheduler.running.len() > self.scheduler.cfg.speculative_max_running;
        self.mrope_positions
            .retain(|sid, _| self.scheduler.sequences.contains_key(sid));
        self.deepstack
            .retain(|sid, _| self.scheduler.sequences.contains_key(sid));
        self.visible_lengths
            .retain(|sid, _| self.scheduler.sequences.contains_key(sid));
        // Held group snapshots whose sequence ended, was cancelled or was
        // preempted since (its first block changed or is gone) are released on
        // every rank before this round snapshots anything new
        if !self.held_firsts.is_empty() {
            let live: std::collections::HashSet<i64> = self
                .scheduler
                .sequences
                .values()
                .filter_map(|s| s.blocks.first().map(|b| *b as i64))
                .collect();
            let stale: Vec<i64> = self.held_firsts.difference(&live).copied().collect();
            for first in stale {
                self.held_firsts.remove(&first);
                self.release_sequence_state(first);
            }
        }
        self.spec_pending.clear();
        if self.spec_policy.is_some() && self.spec_head.is_none() && self.dspine.is_none() {
            // One arbitration for every combinable source: prompt lookup (the suffix cache) against the model source
            // (a draft model or the chained MTP block) against plain decoding, decided per sequence and round by the
            // measured expected tokens per millisecond. The suffix cache is fed every round whether or not it wins, so
            // its index never goes stale while the model source carries the text.
            let started = Instant::now();
            let active = self.scheduler.sequences.keys().copied().collect::<std::collections::HashSet<_>>();
            for policy in [&mut self.spec_policy, &mut self.spec_policy_seeded].into_iter().flatten() {
                policy.retain(&active);
            }
            if let Some(draft) = &mut self.draft {
                draft.retain(&active)?;
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.retain(&active)?;
            }
            if let Some(suffix) = &mut self.suffix {
                suffix.retain_live(&active);
                for &sid in &self.scheduler.running {
                    let sequence = &self.scheduler.sequences[&sid];
                    suffix.observe_salted(sid, sequence.prefix_salt, &sequence.tokens);
                }
            }
            self.scheduler.external_drafts.clear();
            if !crowded {
                let running = self.scheduler.running.clone();
                for sid in running {
                    let (eligible, remaining, tokens_snapshot, salt, sampling) = {
                        let sequence = &self.scheduler.sequences[&sid];
                        (
                            sequence.num_computed >= sequence.prefill_target
                                && sequence.can_speculate()
                                && !self.pending_logits.contains_key(&sid),
                            sequence.remaining_max(),
                            sequence.tokens.clone(),
                            sequence.prefix_salt,
                            sequence.sampling.clone(),
                        )
                    };
                    if !eligible || remaining <= 1 {
                        continue;
                    }
                    let lookup_max = self.spec_lookup_max.min(remaining - 1);
                    let (lookup_tokens, match_len) = match &self.suffix {
                        Some(suffix) => suffix.propose_salted(sid, salt, &tokens_snapshot, lookup_max),
                        None => (Vec::new(), 0),
                    };
                    let model_cap = if self.mtp.is_some() {
                        self.spec_mtp_depth.min(remaining - 1)
                    } else if self.draft.is_some() {
                        self.spec_tokens.min(remaining - 1)
                    } else {
                        0
                    };
                    let repeatable = Self::needs_repeatable_drafts(&sampling);
                    let pick = match self.spec_policy_for(repeatable) {
                        Some(policy) => policy.choose(sid, lookup_tokens.len(), match_len, model_cap),
                        None => continue,
                    };
                    let Some(source) = pick.source else { continue };
                    let t0 = Instant::now();
                    match source {
                        crate::speculative::DraftSource::Lookup => {
                            let drafted: Vec<i64> = lookup_tokens.into_iter().take(pick.drafts).collect();
                            if !drafted.is_empty() {
                                self.scheduler.external_drafts.insert(sid, drafted);
                                self.spec_pending.insert(
                                    sid,
                                    SpecPending { source, match_len, probs: Vec::new(), draft_ms: t0.elapsed().as_secs_f64() * 1000.0 },
                                );
                            }
                        }
                        crate::speculative::DraftSource::Model => {
                            if let Some(draft) = &mut self.draft {
                                let cap = pick.drafts.min(remaining - 1);
                                let (tokens, q) = draft.propose(sid, &tokens_snapshot, remaining, cap, &sampling)?;
                                if !tokens.is_empty() {
                                    self.scheduler.external_drafts.insert(sid, tokens);
                                    self.draft_q.insert(sid, q);
                                    self.spec_pending.insert(
                                        sid,
                                        SpecPending { source, match_len: 0, probs: Vec::new(), draft_ms: t0.elapsed().as_secs_f64() * 1000.0 },
                                    );
                                }
                            } else if let Some(mtp) = &mut self.mtp {
                                let draft_policy = if repeatable { &self.spec_policy_seeded } else { &self.spec_policy };
                                let mut chain_state = crate::speculative::MtpChainState::default();
                                let (mut tokens, mut probs) = mtp.propose_chain(
                                    sid,
                                    &tokens_snapshot,
                                    remaining,
                                    pick.drafts,
                                    self.spec_min_p,
                                    &mut |idx, p, cap_rows| match draft_policy {
                                        Some(pol) => pol.keep_draft(sid, &mut chain_state, idx, p, cap_rows),
                                        None => true,
                                    },
                                )?;
                                // The cost-aware rule may have kept a shorter window than was computed.
                                tokens.truncate(chain_state.kept);
                                probs.truncate(chain_state.kept);
                                if !tokens.is_empty() {
                                    self.scheduler.external_drafts.insert(sid, tokens);
                                    self.spec_pending.insert(
                                        sid,
                                        SpecPending { source, match_len: 0, probs, draft_ms: t0.elapsed().as_secs_f64() * 1000.0 },
                                    );
                                }
                            }
                        }
                    }
                }
            }
            self.spec_delta.draft_ns += started.elapsed().as_nanos() as u64;
        } else {
            if let Some(draft) = &mut self.draft {
                let started = Instant::now();
                let active = self.scheduler.sequences.keys().copied().collect();
                draft.retain(&active)?;
                self.scheduler.external_drafts.clear();
                if !crowded {
                    for &sid in &self.scheduler.running {
                        let sequence = &self.scheduler.sequences[&sid];
                        if sequence.num_computed >= sequence.prefill_target
                            && sequence.can_speculate()
                            && !self.pending_logits.contains_key(&sid)
                        {
                            let limit = if adaptive { sequence.adaptive.length() } else { usize::MAX };
                            let (tokens, q) = draft.propose(sid, &sequence.tokens, sequence.remaining_max(), limit, &sequence.sampling)?;
                            if !tokens.is_empty() {
                                self.scheduler.external_drafts.insert(sid, tokens);
                                self.draft_q.insert(sid, q);
                            }
                        }
                    }
                }
                self.spec_delta.draft_ns += started.elapsed().as_nanos() as u64;
            }
            if let Some(suffix) = &mut self.suffix {
                let started = Instant::now();
                let live = self.scheduler.sequences.keys().copied().collect();
                suffix.retain_live(&live);
                self.scheduler.external_drafts.clear();
                for &sid in &self.scheduler.running {
                    let sequence = &self.scheduler.sequences[&sid];
                    suffix.observe_salted(sid, sequence.prefix_salt, &sequence.tokens);
                    if !crowded
                        && sequence.num_computed >= sequence.prefill_target
                        && sequence.can_speculate()
                        && !self.pending_logits.contains_key(&sid)
                    {
                        let limit = if adaptive { sequence.adaptive.length() } else { usize::MAX };
                        let count = self.spec_tokens.min(limit).min(sequence.remaining_max().saturating_sub(1));
                        let (tokens, _) = suffix.propose_salted(sid, sequence.prefix_salt, &sequence.tokens, count);
                        if !tokens.is_empty() {
                            self.scheduler.external_drafts.insert(sid, tokens);
                        }
                    }
                }
                self.spec_delta.draft_ns += started.elapsed().as_nanos() as u64;
            }
            if let Some(mtp) = &mut self.mtp {
                let active = self.scheduler.sequences.keys().copied().collect();
                mtp.retain(&active)?;
                self.scheduler.external_drafts.clear();
                if !crowded {
                    for &sid in &self.scheduler.running {
                        let sequence = &self.scheduler.sequences[&sid];
                        if sequence.num_computed >= sequence.prefill_target
                            && sequence.can_speculate()
                            && !self.pending_logits.contains_key(&sid)
                        {
                            let (tokens, _) = mtp.propose_chain(
                                sid,
                                &sequence.tokens,
                                sequence.remaining_max(),
                                self.spec_mtp_depth,
                                self.spec_min_p,
                                &mut |_, _, _| true,
                            )?;
                            if !tokens.is_empty() {
                                self.scheduler.external_drafts.insert(sid, tokens);
                            }
                        }
                    }
                }
            }
        }
        let schedule_started = Instant::now();
        if let Some(spec_head) = &mut self.spec_head {
            let started = Instant::now();
            let active = self.scheduler.sequences.keys().copied().collect();
            spec_head.retain(&active)?;
            self.scheduler.external_drafts.clear();
            if !crowded {
                for &sid in &self.scheduler.running {
                    let sequence = &self.scheduler.sequences[&sid];
                    if sequence.num_computed >= sequence.prefill_target
                        && sequence.can_speculate()
                        && !self.pending_logits.contains_key(&sid)
                    {
                        let limit = if adaptive { sequence.adaptive.length() } else { usize::MAX };
                        let count = self.spec_tokens.min(limit).min(sequence.remaining_max().saturating_sub(1));
                        let tokens = spec_head.propose(sid, count);
                        if !tokens.is_empty() {
                            self.scheduler.external_drafts.insert(sid, tokens);
                        }
                    }
                }
            }
            self.spec_delta.draft_ns += started.elapsed().as_nanos() as u64;
        }
        let mut dspine_pending: Vec<(i64, crate::dspine::DSpineSeqSnapshot, crate::sampling::SamplingState)> = Vec::new();
        if let Some(dspine) = &mut self.dspine {
            if let Some(target_decoder) = &self.decoder {
                let started = Instant::now();
                let active: std::collections::HashSet<u64> =
                    self.scheduler.sequences.keys().map(|&id| id as u64).collect();
                dspine.retain(&active);
                self.scheduler.external_drafts.clear();
                if !crowded {
                    let running = self.scheduler.running.clone();
                    for sid in running {
                        let pending = self.pending_logits.contains_key(&sid);
                        let Some(sequence) = self.scheduler.sequences.get(&sid) else {
                            continue;
                        };
                        if sequence.num_computed >= sequence.prefill_target
                            && sequence.can_speculate()
                            && !pending
                        {
                            if let Some(&anchor) = sequence.tokens.last() {
                                let limit = if adaptive { sequence.adaptive.length() } else { usize::MAX };
                                let count = self
                                    .spec_tokens
                                    .min(limit)
                                    .min(sequence.remaining_max().saturating_sub(1));
                                let remaining = sequence.remaining_max().saturating_sub(1);
                                let sampling = sequence.sampling.clone();
                                let mut proposed_sampling = sequence.sampling_state.clone();
                                let history = sequence.tokens.clone();
                                let snap = dspine.snapshot_seq(sid as u64);
                                let (tokens, q) = dspine.propose(
                                    sid as u64,
                                    anchor,
                                    count,
                                    remaining,
                                    &sampling,
                                    &mut proposed_sampling,
                                    &history,
                                    target_decoder,
                                )?;
                                dspine_pending.push((sid, snap, proposed_sampling));
                                if !tokens.is_empty() {
                                    self.scheduler.external_drafts.insert(sid, tokens);
                                    self.draft_q.insert(sid, q);
                                }
                            }
                        }
                    }
                }
                self.spec_delta.draft_ns += started.elapsed().as_nanos() as u64;
            }
        }
        let mut scheduled = match replay {
            Some(batch) => Some(batch),
            None => self.scheduler.schedule().map_err(|e| e.to_string())?,
        };
        self.carry_out_swaps()?;
        if let Some(step) = scheduled.as_mut() {
            self.restore_state_checkpoints(step)?;
        }
        if let Some(metrics) = &self.metrics {
            let (running, waiting, free, total, hits) = self.metrics_snapshot();
            metrics.snapshot(running, waiting, free, total, hits);
            if let Some((h, m, b, e, _, _)) = self.decoder.as_ref().and_then(|d| d.kv_resident_counters()) {
                metrics.set_kv_resident(h, m, b, e);
            }
        }
        self.batch_stats.scheduler_ns += schedule_started.elapsed().as_nanos() as u64;
        if let Some(metrics) = &self.metrics {
            for wait in self.scheduler.wait_times.drain(..) {
                metrics.queue_wait(wait);
            }
            metrics.set_preemptions(self.scheduler.preemptions);
        } else {
            self.scheduler.wait_times.clear();
        }
        let Some(mut step) = scheduled else {
            if let Some(dspine) = &mut self.dspine {
                for (sid, snap, _) in dspine_pending {
                    dspine.restore_seq(sid as u64, snap);
                    self.draft_q.remove(&sid);
                    self.scheduler.external_drafts.remove(&sid);
                }
            }
            self.drive_beams();
            return Ok(Vec::new());
        };
        // A sequence whose prompt logits are still pending takes its next token from them: it is a plain decode step, whatever draft
        // the lookup source attached.
        let pending: Vec<i64> = step.verify.iter().map(|v| v.0).filter(|sid| self.pending_logits.contains_key(sid)).collect();
        if !pending.is_empty() {
            step.verify.retain(|v| !pending.contains(&v.0));
            step.decode.extend(pending);
        }
        if !dspine_pending.is_empty() {
            let verifying: std::collections::HashMap<i64, usize> = step.verify.iter().map(|(sid, d)| (*sid, d.len())).collect();
            for (sid, snap, proposed_sampling) in dspine_pending {
                if verifying.get(&sid).copied().unwrap_or(0) > 0 {
                    if let Some(seq) = self.scheduler.sequences.get_mut(&sid) {
                        seq.sampling_state = proposed_sampling;
                    }
                } else {
                    if let Some(dspine) = &mut self.dspine {
                        dspine.restore_seq(sid as u64, snap);
                    }
                    self.draft_q.remove(&sid);
                    self.scheduler.external_drafts.remove(&sid);
                }
            }
        }
        let cached_counts: std::collections::HashMap<_, _> = self
            .scheduler
            .sequences
            .iter()
            .map(|(&id, s)| (id, s.cached_prompt_tokens))
            .collect();
        let build_started = Instant::now();
        struct VerifyCandidate {
            sid: i64,
            draft: Vec<i64>,
            q: Vec<Option<crate::speculative::Dist>>,
            base_row: usize,
            draft_rows: Vec<usize>,
            token_id: i64,
            position: usize,
            table: std::sync::Arc<Vec<i64>>,
            state_snapshot: Option<Option<crate::rust_decoder::VerifySnapshot>>,
            /// the pass copies the recurrent state at every possible accepted length (`RustDecoder::want_step_checkpoints`)
            step_ckpt: bool,
            first_block: Option<i64>,
        }
        let mut verify_candidates = Vec::<VerifyCandidate>::new();
        let mut rows = Vec::<BatchRow>::new();
        let mut prefill_commits = Vec::<(i64, usize, Option<usize>)>::new();
        let mut decode_row = std::collections::HashMap::<i64, usize>::new();
        let mut logit_rows = Vec::<usize>::new();
        let mut prefill_rows = 0usize;
        let mut decode_rows = 0usize;

        let mut logit_sids = Vec::new();
        for (sid, start, count) in &step.prefill {
            let sequence = self
                .scheduler
                .sequences
                .get(sid)
                .ok_or_else(|| format!("scheduler returned unknown sequence {sid}"))?;
            let end = start
                .checked_add(*count)
                .ok_or("prefill position overflow")?;
            if *count == 0 || end > sequence.prefill_target || end > sequence.tokens.len() {
                return Err(format!("invalid prefill slice for sequence {sid}"));
            }
            let table = std::sync::Arc::new(self.table_row(*sid)?);
            for position in *start..end {
                let completes_prompt = end == sequence.prefill_target && position + 1 == end;
                let row = rows.len();
                rows.push(BatchRow {
                    sequence_id: *sid,
                    token_id: sequence.tokens[position],
                    length: (position + 1) as i64,
                    table: table.clone(),
                    embedding: self
                        .image_embeddings
                        .get(sid)
                        .and_then(|values| values.get(&position))
                        .cloned(),
                });
                prefill_rows += 1;
                if completes_prompt {
                    prefill_commits.push((*sid, *count, Some(row)));
                    logit_rows.push(row);
                    logit_sids.push(*sid);
                }
            }
            if !prefill_commits.iter().any(|item| item.0 == *sid) {
                prefill_commits.push((*sid, *count, None));
            }
        }

        for sid in &step.decode {
            if self.pending_logits.contains_key(sid) {
                continue;
            }
            let sequence = self
                .scheduler
                .sequences
                .get(sid)
                .ok_or_else(|| format!("scheduler returned unknown sequence {sid}"))?;
            let position = sequence.num_computed;
            let token_id = *sequence.tokens.get(position).ok_or_else(|| {
                format!("decode position {position} is missing for sequence {sid}")
            })?;
            let row = rows.len();
            rows.push(BatchRow {
                sequence_id: *sid,
                token_id,
                length: (position + 1) as i64,
                table: std::sync::Arc::new(self.table_row(*sid)?),
                embedding: None,
            });
            decode_rows += 1;
            decode_row.insert(*sid, row);
            logit_rows.push(row);
            logit_sids.push(*sid);
        }

        for (sid, draft) in &step.verify {
            let sequence = self
                .scheduler
                .sequences
                .get(sid)
                .ok_or_else(|| format!("scheduler returned unknown sequence {sid}"))?;
            let position = sequence.num_computed;
            let token_id = *sequence.tokens.get(position).ok_or_else(|| {
                format!("verify position {position} is missing for sequence {sid}")
            })?;
            let table = std::sync::Arc::new(self.table_row(*sid)?);
            let base_row = rows.len();
            rows.push(BatchRow {
                sequence_id: *sid,
                token_id,
                length: (position + 1) as i64,
                table: table.clone(),
                embedding: None,
            });
            logit_rows.push(base_row);
            decode_rows += 1;

            let mut d_rows = Vec::with_capacity(draft.len());
            for (idx, &d_tok) in draft.iter().enumerate() {
                let d_row = rows.len();
                rows.push(BatchRow {
                    sequence_id: *sid,
                    token_id: d_tok,
                    length: (position + 2 + idx) as i64,
                    table: table.clone(),
                    embedding: None,
                });
                logit_rows.push(d_row);
                d_rows.push(d_row);
                decode_rows += 1;
            }
            let first_block = sequence.blocks.first().copied().map(|b| b as i64);
            // A model with recurrent layers cannot truncate its state like a KV cache. Where every recurrent layer can leave a copy of
            // its state inside the pass (host DeltaNet layers), the pass copies it after the verified token and after each draft token
            // but the last, and a rejection puts back the copy at the accepted length. Otherwise the whole state is copied now, so that
            // the rejected draft tokens can be undone (restore, then run the accepted prefix again) after the verification pass.
            // Skipping the copy would leave the state ahead of the sequence after a rejection, so a missing copy is an error.
            let step_ckpt = match (&self.decoder, first_block) {
                (Some(decoder), Some(first)) if self.group_recurrent(decoder) && self.group_checkpoints(decoder) && !draft.is_empty() => {
                    decoder.want_step_checkpoints(first, (1..=draft.len()).map(|k| position + k).collect())?;
                    if decoder.is_parallel() {
                        decoder.par_broadcast_state_op(&crate::parallel::ctx::StateOp::WantCheckpoints { first, points: (1..=draft.len()).map(|k| position + k).collect() })?;
                    }
                    true
                }
                _ => false,
            };
            let state_snapshot = match (&self.decoder, first_block) {
                // `Some(None)`: group recurrent but leader's stage holds no state
                // (recurrent layers only on a later stage) — every rank still
                // snapshots via the broadcast; only the leader's copy is absent.
                (Some(decoder), Some(first)) if self.group_recurrent(decoder) && !step_ckpt => Some(
                    decoder.snapshot_verify_group(first)?,
                ),
                _ => None,
            };
            if state_snapshot.is_some() {
                if let Some(first) = first_block {
                    self.held_firsts.insert(first);
                }
            }
            let mut q = self.draft_q.remove(sid).unwrap_or_default();
            q.resize(draft.len(), None);
            verify_candidates.push(VerifyCandidate {
                sid: *sid,
                draft: draft.clone(),
                q,
                base_row,
                draft_rows: d_rows,
                token_id,
                position,
                table: table.clone(),
                state_snapshot,
                step_ckpt,
                first_block,
            });
            self.batch_stats.draft_proposed += draft.len();
            if self.mtp.is_some() {
                if let Some(metrics) = &self.metrics {
                    metrics.mtp_proposed(draft.len());
                }
            }
        }

        if !rows.is_empty() {
            self.batch_stats.forward_calls += 1;
            self.batch_stats.rows_total += rows.len();
            self.batch_stats.calls_with_multiple_rows += usize::from(rows.len() > 1);
            self.batch_stats.max_rows = self.batch_stats.max_rows.max(rows.len());
        }
        self.batch_stats.prefill_rows += prefill_rows;
        self.batch_stats.decode_rows += decode_rows;
        // Stream-gap bound for large prompt pieces: one piece at the measured
        // prompt rate is capped while a decoder runs, so a long prompt cannot
        // hold its tokens. The rate is an average over steps that carried
        // prompt work only (below, where this step's forward seconds are
        // known) and the cap never goes below the piece in force before the
        // planner raised it; with no raise there is no cap at all.
        self.batch_stats.batch_build_ns += build_started.elapsed().as_nanos() as u64;
        let forward_started = Instant::now();
        let mut hidden_capture = Vec::new();
        let mut dspine_tapped: Option<Vec<f32>> = None;
        // Any completed prompt that immediately enters decode (no beam search, multi-choice fork, or zero max_tokens) can be sampled
        // on the device alongside the decode rows in `logit_sids` order, avoiding downloading 20+ MB logits on mixed staggered steps.
        let prefill_finals_to_decode = prefill_commits.iter().all(|(sid, _, final_row)| {
            final_row.is_none()
                || (!self.beam_seq.contains_key(sid)
                    && !self.pending_choices.contains_key(sid)
                    && self
                        .scheduler
                        .sequences
                        .get(sid)
                        .is_some_and(|s| s.remaining_max() > 0))
        });
        let crowded_decode_only = step.prefill.is_empty()
            && step.verify.is_empty()
            && self.scheduler.cfg.speculative_max_running > 0
            && self.scheduler.running.len() > self.scheduler.cfg.speculative_max_running;
        let verify_logit_rows: usize = verify_candidates.iter().map(|c| 1 + c.draft_rows.len()).sum();
        let verify_greedy_ok = verify_candidates.iter().all(|c| {
            !self.pending_logits.contains_key(&c.sid)
                && !self.beam_seq.contains_key(&c.sid)
                && !self.constraints.contains_key(&c.sid)
                && self.scheduler.sequences.get(&c.sid).is_some_and(|s| {
                    s.sampling.argmax_only()
                        && s.sampling.logprobs.is_none()
                        && s.output_len >= s.sampling.min_tokens
                })
        });
        let decode_greedy_ok = logit_sids.iter().all(|sid| {
            !self.pending_logits.contains_key(sid)
                && !self.beam_seq.contains_key(sid)
                && !self.constraints.contains_key(sid)
                && self.scheduler.sequences.get(sid).is_some_and(|s| {
                    s.sampling.argmax_only() && s.sampling.logprobs.is_none() && s.output_len >= s.sampling.min_tokens
                })
        });
        let use_greedy_ids = !rows.is_empty()
            && !logit_rows.is_empty()
            && self.mtp.is_none()
            && logit_rows.len() == logit_sids.len() + verify_logit_rows
            && prefill_finals_to_decode
            && decode_greedy_ok
            && verify_greedy_ok;
        // Sampled rows (decode and completed-prompt immediate decode) can be sampled on the device as well (FLLM_DEVICE_SAMPLING=1, CUDA):
        // the same eligibility as above, but any sampler setting except mirostat / DRY is allowed.
        let device_job = if !use_greedy_ids
            && crate::rust_decoder::device_sampling_enabled()
            && !rows.is_empty()
            && !logit_rows.is_empty()
            && verify_candidates.is_empty()
            && self.mtp.is_none()
            && (self.dspine.is_none() || crowded_decode_only)
            && logit_rows.len() == logit_sids.len()
            && prefill_finals_to_decode
            && logit_sids.iter().all(|sid| {
                !self.pending_logits.contains_key(sid) && !self.beam_seq.contains_key(sid) && !self.constraints.contains_key(sid)
            })
        {
            self.device_sample_job(&logit_sids, false)
        } else {
            None
        };
        // the step after this one, if it is going to be the same batch one token further (see `AheadKind`)
        let plain_decode = step.prefill.is_empty()
            && verify_candidates.is_empty()
            && self.mtp.is_none()
            && (self.dspine.is_none() || crowded_decode_only)
            && self.mrope_positions.is_empty()
            && self.deepstack.is_empty()
            && self.visible_lengths.is_empty()
            && rows.iter().all(|row| row.embedding.is_none());
        let ahead = self.ahead_kind(plain_decode, use_greedy_ids, device_job.as_ref(), &step.decode);
        if use_greedy_ids {
            crate::rust_decoder::RustDecoder::request_greedy_ids();
        }
        let device_job_rows = device_job.as_ref().map(|j| j.rows.len());
        if let Some(job) = device_job {
            crate::rust_decoder::RustDecoder::request_device_sample(job);
        }
        if let Ok(kind) = ahead {
            crate::rust_decoder::RustDecoder::request_ahead(kind);
        }
        let batch_logits = if rows.is_empty() {
            Vec::new()
        } else {
            // the verification of draft tokens must give each row the bits single-token decoding gives it (see `BatchInvariant`)
            let on_gpu = self.decoder.as_ref().is_some_and(|d| d.uses_accelerator());
            let exact_verify = if on_gpu {
                crate::speculative::exact_verification_explicit()
            } else {
                crate::speculative::exact_verification()
            };
            let _invariant = (!verify_candidates.is_empty() && exact_verify).then(crate::cpu_kernels::BatchInvariant::enter);
            let mut ids = Vec::with_capacity(rows.len());
            let mut lengths = Vec::with_capacity(rows.len());
            // each row's table is `stride` entries (the room for the longest context); the decoder reads the blocks of the longest row of the batch,
            // so only those are copied: for 2000 token rows of a 98k-token server that is 1 KB instead of 49 KB per row
            let stride = self.model.table_stride();
            let block_size = self.model.block_size();
            let width = rows.iter().map(|row| (row.length.max(1) as usize + usize::from(self.mtp.is_some())).div_ceil(block_size)).max().unwrap_or(1).clamp(1, stride);
            let mut table = Vec::with_capacity(rows.len() * width);
            for row in &rows {
                ids.push(row.token_id);
                lengths.push(row.length);
                table.extend_from_slice(&row.table[..width]);
            }
            let overrides = rows
                .iter()
                .enumerate()
                .filter_map(|(r, row)| row.embedding.as_ref().map(|x| (r, x.clone())))
                .collect::<Vec<_>>();
            // sequences with media use three-axis positions; the other rows of the batch get the ordinary ones on every axis
            let positions3 = (!self.mrope_positions.is_empty()
                && rows.iter().any(|row| self.mrope_positions.contains_key(&row.sequence_id)))
            .then(|| {
                rows.iter()
                    .map(|row| {
                        let index = (row.length - 1) as usize;
                        self.mrope_positions
                            .get(&row.sequence_id)
                            .map_or([index as u32; 3], |m| m.at(index))
                    })
                    .collect::<Vec<_>>()
            });
            // DeepStack features of the rows of this batch, grouped by decoder layer
            let mut levels: Vec<Vec<(usize, Vec<f32>)>> = Vec::new();
            if !self.deepstack.is_empty() {
                for (r, row) in rows.iter().enumerate() {
                    if let Some(per_level) = self
                        .deepstack
                        .get(&row.sequence_id)
                        .and_then(|m| m.get(&(row.length as usize - 1)))
                    {
                        for (level, values) in per_level.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
                            if levels.len() <= level {
                                levels.resize(level + 1, Vec::new());
                            }
                            levels[level].push((r, values.clone()));
                        }
                    }
                }
            }
            let visible_lengths = (!self.visible_lengths.is_empty()
                && rows.iter().any(|row| self.visible_lengths.contains_key(&row.sequence_id)))
            .then(|| {
                rows.iter()
                    .map(|row| {
                        let index = (row.length - 1) as usize;
                        self.visible_lengths
                            .get(&row.sequence_id)
                            .and_then(|v| v.get(index).copied())
                            .unwrap_or(row.length as usize)
                    })
                    .collect::<Vec<_>>()
            });
            let decoder = Self::decoder(&self.decoder)?;
            decoder.set_row_positions3(positions3);
            decoder.set_row_deepstack((!levels.is_empty()).then_some(levels));
            decoder.set_row_visible_lengths(visible_lengths);
            // attention-data-parallel replica of every row (the sequence's placement, kept for its whole life)
            let row_replicas = (self.scheduler.cfg.attention_dp > 1)
                .then(|| rows.iter().map(|row| self.scheduler.bm.replica_of(row.sequence_id) as u32).collect::<Vec<u32>>());
            decoder.set_row_replicas(row_replicas);
            let crowded_decode_only = step.prefill.is_empty()
                && step.verify.is_empty()
                && self.scheduler.cfg.speculative_max_running > 0
                && self.scheduler.running.len() > self.scheduler.cfg.speculative_max_running;
            if let Some(d) = self.dspine.as_ref().filter(|_| !crowded_decode_only) {
                decoder.set_layer_tap(d.target_layer_ids());
            } else {
                decoder.clear_layer_tap();
            }
            let forwarded = decoder.forward_with_hidden(
                &ids,
                &lengths,
                &table,
                &mut self.key,
                &mut self.value,
                &logit_rows,
                false,
                &overrides,
                if self.mtp.is_some() || self.spec_head.is_some() {
                    Some(&mut hidden_capture)
                } else {
                    None
                },
            );
            decoder.set_row_positions3(None);
            decoder.set_row_replicas(None);
            decoder.set_row_deepstack(None);
            decoder.set_row_visible_lengths(None);
            dspine_tapped = if self.dspine.is_some() && !crowded_decode_only {
                let tapped = decoder.take_layer_tap();
                decoder.clear_layer_tap();
                Some(tapped)
            } else {
                decoder.clear_layer_tap();
                None
            };
            forwarded?
        };
        crate::rust_decoder::RustDecoder::clear_ahead_request();
        let greedy_ids = if use_greedy_ids {
            crate::rust_decoder::RustDecoder::take_greedy_ids()
        } else {
            None
        };
        let device_sampled = if device_job_rows.is_some() {
            crate::rust_decoder::RustDecoder::take_device_sample()
        } else {
            None
        };
        let forward_ns_step = forward_started.elapsed().as_nanos() as u64;
        self.batch_stats.model_forward_ns += forward_ns_step;
        // Feed the stream-gap rate only from steps that carried a prompt piece:
        // decode-only steps contribute nothing, so the cap cannot sink while a
        // stream runs. Only a raised piece needs the rate.
        if prefill_rows > 0 && self.piece_floor > 0 {
            self.prompt_rate.observe(prefill_rows, decode_rows, forward_ns_step as f64 / 1e9, self.piece_floor);
            self.refresh_busy_cap();
        }
        let postprocess_started = Instant::now();

        let mut immediate_decode = Vec::new();
        for (sid, count, final_row) in prefill_commits {
            self.scheduler
                .commit_chunk(sid, count)
                .map_err(|e| e.to_string())?;
            if let Some(row) = final_row {
                if !self.beam_seq.contains_key(&sid)
                    && !self.pending_choices.contains_key(&sid)
                    && self
                        .scheduler
                        .sequences
                        .get(&sid)
                        .is_some_and(|s| s.remaining_max() > 0)
                {
                    decode_row.insert(sid, row);
                    immediate_decode.push(sid);
                } else {
                    let compact_row = logit_rows
                        .binary_search(&row)
                        .map_err(|_| "missing prompt LM-head result")?;
                    self.pending_logits
                        .insert(sid, self.logit_row(&batch_logits, compact_row));
                    self.fork_prompt_choices(sid)?;
                }
            }
        }
        self.take_state_checkpoints()?;

        let vocab = self.model.vocab_size();
        let mut events = Vec::new();
        // the next round may reuse this batch when it was nothing but plain decode rows
        if step.prefill.is_empty()
            && step.verify.is_empty()
            && !step.decode.is_empty()
            && step.decode.iter().all(|sid| !self.beam_seq.contains_key(sid))
        {
            self.plain_round = Some(step.decode.clone());
        }
        let mut decode_sids = step.decode;
        decode_sids.extend(immediate_decode);
        for sid in decode_sids {
            if self.beam_seq.contains_key(&sid) {
                // a beam does not sample: its logits wait until every beam of the search has them (`drive_beams`)
                if let std::collections::hash_map::Entry::Vacant(slot) = self.pending_logits.entry(sid) {
                    let row = *decode_row.get(&sid).ok_or_else(|| format!("missing decode result for {sid}"))?;
                    let compact_row = logit_rows
                        .binary_search(&row)
                        .map_err(|_| format!("missing decode LM-head result for {sid}"))?;
                    let offset = compact_row * vocab;
                    if offset + vocab > batch_logits.len() {
                        return Err("LM head returned an invalid vocabulary row".into());
                    }
                    slot.insert(batch_logits[offset..offset + vocab].to_vec());
                    self.scheduler.commit_chunk(sid, 1).map_err(|e| e.to_string())?;
                }
                continue;
            }
            let (sampling, tokens_history) = self
                .scheduler
                .sequences
                .get(&sid)
                .map(|s| (s.sampling.clone(), s.tokens.clone()))
                .unwrap_or_else(|| (crate::sampling::SamplingParams::default(), Vec::new()));
            let greedy_token = greedy_ids.as_ref().and_then(|ids| {
                let row = decode_row.get(&sid)?;
                let compact_row = logit_rows.binary_search(row).ok()?;
                ids.get(compact_row).map(|&id| i64::from(id))
            });
            let device_pick = device_sampled.as_ref().and_then(|out| {
                let row = decode_row.get(&sid)?;
                let compact = logit_rows.binary_search(row).ok()?;
                Some((out, compact))
            });
            let mut processed_dist: Option<Vec<(usize, f32)>> = None;
            let mut label_logits: Option<crate::sampling::TokenLogprobs> = None;
            // Read-only requests (`prefill_only` with `read_tokens`): the answer
            // is the label logits at this row; no token is sampled and the
            // sequence ends here. `token` stays a sentinel the finish path
            // below never appends (it checks `sampling.prefill_only`).
            let (token, original_logits) = if sampling.prefill_only && !sampling.read_tokens.is_empty() {
                let row = *decode_row.get(&sid).ok_or_else(|| format!("missing decode result for {sid}"))?;
                let compact_row = logit_rows.binary_search(&row).map_err(|_| format!("missing decode LM-head result for {sid}"))?;
                let off = compact_row * vocab;
                if off + vocab > batch_logits.len() {
                    return Err("LM head returned an invalid vocabulary row".into());
                }
                label_logits = Some(crate::sampling::read_logits(&batch_logits[off..off + vocab], &sampling.read_tokens)?);
                (-1i64, None)
            } else if let Some((out, compact)) = device_pick {
                let id = out.ids[compact];
                if id < 0 {
                    return Err("generation controls leave no valid next token".into());
                }
                if let Some(sequence) = self.scheduler.sequences.get_mut(&sid) {
                    // the device draws number `draws` of the request's stream for every sampled (non-greedy) row
                    if sampling.temperature > 1e-5 {
                        sequence.sampling_state.draws += 1;
                    }
                }
                (i64::from(id), None)
            } else if let Some(token) = greedy_token {
                (token, None)
            } else {
            // borrowed from the batch result unless a stop-token, grammar or logprob step has to change or keep a copy
            let mut logits: std::borrow::Cow<'_, [f32]> = if let Some(logits) = self.pending_logits.remove(&sid) {
                if logits.len() != vocab {
                    return Err("LM head returned an invalid vocabulary row".into());
                }
                std::borrow::Cow::Owned(logits)
            } else {
                let row = *decode_row
                    .get(&sid)
                    .ok_or_else(|| format!("missing decode result for {sid}"))?;
                let compact_row = logit_rows
                    .binary_search(&row)
                    .map_err(|_| format!("missing decode LM-head result for {sid}"))?;
                let offset = compact_row * vocab;
                if offset + vocab > batch_logits.len() {
                    return Err("LM head returned an invalid vocabulary row".into());
                }
                std::borrow::Cow::Borrowed(&batch_logits[offset..offset + vocab])
            };
            if !sampling.read_tokens.is_empty() {
                label_logits = Some(crate::sampling::read_logits(&logits, &sampling.read_tokens)?);
            }
            let original_logits = sampling.logprobs.filter(|_| !sampling.logprobs_processed && label_logits.is_none()).map(|_| logits.to_vec());
            let generated = self
                .scheduler
                .sequences
                .get(&sid)
                .map_or(0, |s| s.output_len);
            if generated < sampling.min_tokens || !sampling.allowed_token_ids.is_empty() || !sampling.bad_word_ids.is_empty() {
                crate::sampling::apply_generation_controls(logits.to_mut(), &sampling, &self.eos_ids, generated, &tokens_history);
            }
            if !logits.iter().any(|v| v.is_finite()) {
                return Err("generation controls leave no valid next token".into());
            }
            if let Some(matcher) = self.constraints.get_mut(&sid) {
                let mask = matcher
                    .compute_mask_or_eos()
                    .map_err(|e| format!("grammar mask failed: {e}"))?;
                for (id, logit) in logits.to_mut().iter_mut().enumerate() {
                    if !mask.is_allowed(id as u32) {
                        *logit = f32::NEG_INFINITY;
                    }
                }
                if !logits.iter().any(|v| v.is_finite()) {
                    return Err("grammar has no valid next token".into());
                }
            }
            let sequence = self
                .scheduler
                .sequences
                .get_mut(&sid)
                .ok_or("missing sampling sequence")?;
            if sampling.logprobs.is_some() && sampling.logprobs_processed {
                processed_dist = Some(crate::sampling::processed_distribution(
                    &logits,
                    &tokens_history,
                    &sampling,
                    sequence.sampling_state.mirostat_mu,
                ));
            }
            let token = crate::sampling::sample_with_state(
                &logits,
                &tokens_history,
                &sampling,
                &mut sequence.sampling_state,
            );
            (token, original_logits)
            };
            if let Some(matcher) = self.constraints.get_mut(&sid) {
                // An accepting grammar ends on EOS. The parser has no byte
                // extension for that control token and must not consume it.
                if !self.eos_ids.contains(&token) {
                    matcher
                        .consume_token(token as u32)
                        .map_err(|e| format!("grammar token rejected: {e}"))?;
                }
            }
            let slot = self.slot_of(sid);
            let sequence = self
                .scheduler
                .sequences
                .get_mut(&sid)
                .ok_or_else(|| format!("unknown sequence {sid}"))?;
            let request_id = sequence.req_id.clone();
            let choice_index = sequence.choice_index;
            // Read-only requests append no token: their budget is the prompt
            // itself, finished at the prefill row (see `prefill_only` above).
            let read_only = sampling.prefill_only && !sampling.read_tokens.is_empty();
            if !read_only {
                sequence.append_token(token);
            }
            let hit_eos = read_only || sampling.stops_on_token(token, &self.eos_ids);
            let cached_prompt_tokens = sequence.cached_prompt_tokens;
            let logprobs = if label_logits.is_some() {
                label_logits
            } else if let (Some(out), Some(row)) = (device_sampled.as_ref(), decode_row.get(&sid)) {
                // log-probabilities computed on the device, from the raw logits
                match (sampling.logprobs, logit_rows.binary_search(row)) {
                    (Some(_), Ok(compact)) => {
                        let stride = out.top_ids.len() / out.ids.len().max(1);
                        Some(crate::sampling::TokenLogprobs {
                            logprob: f64::from(out.logprobs[compact]),
                            top: (0..stride)
                                .map(|j| (out.top_ids[compact * stride + j], out.top_logprobs[compact * stride + j]))
                                .filter(|(id, _)| *id >= 0)
                                .map(|(id, lp)| (id as u32, f64::from(lp)))
                                .collect(),
                        })
                    }
                    _ => None,
                }
            } else if let Some(dist) = &processed_dist {
                Some(crate::sampling::processed_logprobs(dist, token as usize, sampling.logprobs.unwrap_or(0)))
            } else {
                original_logits
                    .as_ref()
                    .map(|logits| {
                        crate::sampling::raw_logprobs(
                            logits,
                            token as usize,
                            sampling.logprobs.unwrap_or(0),
                        )
                    })
                    .transpose()?
            };
            let hit_limit = sequence.remaining_max() == 0;
            if self.spec_policy.is_some() && !self.spec_pending.contains_key(&sid) {
                // A plain round: its measured time prices the baseline every draft source must beat.
                let total_rows = rows.len().max(1) as f64;
                let ms = forward_started.elapsed().as_secs_f64() * 1000.0 / total_rows;
                let policy = if Self::needs_repeatable_drafts(&sampling) { &mut self.spec_policy_seeded } else { &mut self.spec_policy };
                if let Some(policy) = policy {
                    policy.observe_plain(sid, ms);
                }
            }
            self.scheduler
                .commit_decode(sid)
                .map_err(|e| e.to_string())?;
            let finished = hit_eos || hit_limit;
            let finish_reason = if hit_eos {
                Some("stop")
            } else if hit_limit {
                Some("length")
            } else {
                None
            };
            if finished {
                self.finish_choice(&request_id, sid)?;
            }
            events.push(TokenEvent {
                request_id: request_id.clone(),
                sequence_id: sid,
                token_id: token,
                finished,
                finish_reason,
                logprobs,
                cached_prompt_tokens,
                id_slot: slot,
                choice_index,
                request_finished: finished && !self.scheduler.requests.contains_key(&request_id),
                diffusion_stats: None,
                timed_out: false,
            });
            if !finished {
                self.jump_forward_after(sid, token, &mut events)?;
            }
        }

        self.drive_beams();
        let had_verify = !verify_candidates.is_empty();
        for mut cand in verify_candidates {
            let sid = cand.sid;
            let (sampling, mut sstate, history, generated, request_id, choice_index) = {
                let s = self
                    .scheduler
                    .sequences
                    .get(&sid)
                    .ok_or_else(|| format!("unknown sequence {sid}"))?;
                (s.sampling.clone(), s.sampling_state.clone(), s.tokens.clone(), s.output_len, s.req_id.clone(), s.choice_index)
            };
            let logits_at = |i: usize| -> Result<&[f32], String> {
                let row = if i == 0 { cand.base_row } else { cand.draft_rows[i - 1] };
                let compact = logit_rows
                    .binary_search(&row)
                    .map_err(|_| format!("missing verify LM-head result for {sid}"))?;
                batch_logits
                    .get(compact * vocab..(compact + 1) * vocab)
                    .ok_or_else(|| "LM head returned an invalid vocabulary row".to_owned())
            };
            // The target distribution at draft position i is the one plain decoding would sample from after the accepted draft
            // tokens: same hard controls, grammar mask, penalties and filters. The grammar advances with every accepted token.
            let mut failure: Option<String> = None;
            // the processed distributions per position, kept when the request wants processed log-probabilities
            let capture = sampling.logprobs.is_some() && sampling.logprobs_processed;
            let mut captured: Vec<Vec<(usize, f32)>> = Vec::new();
            let mut hist = history;
            let mut matcher = self.constraints.get_mut(&sid);
            let eos_ids = &self.eos_ids;
            let outcome = if let Some(ids) = greedy_ids.as_ref().filter(|_| {
                sampling.argmax_only()
                    && sampling.logprobs.is_none()
                    && generated >= sampling.min_tokens
                    && matcher.is_none()
            }) {
                let mut accepted = 0usize;
                let mut next = None;
                for i in 0..=cand.draft.len() {
                    let row = if i == 0 { cand.base_row } else { cand.draft_rows[i - 1] };
                    let compact = logit_rows
                        .binary_search(&row)
                        .map_err(|_| format!("missing verify LM-head result for {sid}"))?;
                    let target = *ids
                        .get(compact)
                        .ok_or_else(|| format!("missing verify greedy result for {sid}"))?;
                    let target = i64::from(target);
                    if i < cand.draft.len() && cand.draft[i] == target {
                        accepted += 1;
                    } else {
                        next = Some(target);
                        break;
                    }
                }
                crate::speculative::ChainOutcome {
                    accepted,
                    next: next.ok_or_else(|| format!("missing verify next token for {sid}"))?,
                }
            } else {
                crate::speculative::verify_chain(
                    &cand.draft,
                    &cand.q,
                    |i| {
                        if i > 0 {
                            let token = cand.draft[i - 1];
                            hist.push(token);
                            if let Some(m) = matcher.as_mut() {
                                if !eos_ids.contains(&token) {
                                    if let Err(e) = m.consume_token(token as u32) {
                                        failure.get_or_insert(format!("grammar token rejected: {e}"));
                                    }
                                }
                            }
                        }
                        let mut logits = match logits_at(i) {
                            Ok(row) => row.to_vec(),
                            Err(e) => {
                                failure.get_or_insert(e);
                                return vec![(0, 1.0)];
                            }
                        };
                        crate::sampling::apply_generation_controls(&mut logits, &sampling, eos_ids, generated + i, &hist);
                        if let Some(m) = matcher.as_mut() {
                            match m.compute_mask_or_eos() {
                                Ok(mask) => {
                                    for (id, logit) in logits.iter_mut().enumerate() {
                                        if !mask.is_allowed(id as u32) {
                                            *logit = f32::NEG_INFINITY;
                                        }
                                    }
                                }
                                Err(e) => {
                                    failure.get_or_insert(format!("grammar mask failed: {e}"));
                                }
                            }
                        }
                        if !logits.iter().any(|v| v.is_finite()) {
                            failure.get_or_insert("generation controls leave no valid next token".to_owned());
                            return vec![(0, 1.0)];
                        }
                        let dist = crate::sampling::processed_distribution(&logits, &hist, &sampling, 0.0);
                        if capture {
                            captured.push(dist.clone());
                        }
                        dist
                    },
                    || sstate.next_uniform(),
                )
            };
            if let Some(e) = failure {
                return Err(e);
            }
            if let Some(m) = matcher.as_mut() {
                if !eos_ids.contains(&outcome.next) {
                    m.consume_token(outcome.next as u32)
                        .map_err(|e| format!("grammar token rejected: {e}"))?;
                }
            }
            let accepted = outcome.accepted;
            self.batch_stats.draft_accepted += accepted;
            if self.mtp.is_some() {
                if let Some(metrics) = &self.metrics {
                    metrics.mtp_accepted(accepted);
                }
            }
            self.spec_delta.record(cand.draft.len(), accepted);
            if let Some(pending) = self.spec_pending.remove(&sid) {
                let policy = if Self::needs_repeatable_drafts(&sampling) { &mut self.spec_policy_seeded } else { &mut self.spec_policy };
                if let Some(policy) = policy {
                    // The forward pass is shared by the batch: charge this sequence its rows' share of its time,
                    // plus the measured time of generating its proposal.
                    let total_rows = rows.len().max(1) as f64;
                    let share_ms = forward_started.elapsed().as_secs_f64() * 1000.0
                        * (1.0 + cand.draft.len() as f64)
                        / total_rows;
                    let round_ms = pending.draft_ms + share_ms;
                    match pending.source {
                        crate::speculative::DraftSource::Lookup => {
                            policy.observe_lookup(sid, cand.draft.len() + 1, accepted, pending.match_len, round_ms)
                        }
                        crate::speculative::DraftSource::Model => {
                            policy.observe_model(sid, cand.draft.len() + 1, accepted, &pending.probs, round_ms)
                        }
                    }
                }
            }
            let slot = self.slot_of(sid);
            let sequence = self
                .scheduler
                .sequences
                .get_mut(&sid)
                .ok_or_else(|| format!("unknown sequence {sid}"))?;
            sequence.sampling_state = sstate;
            sequence.adaptive.update(cand.draft.len(), accepted);
            let mut emitted: Vec<i64> = cand.draft[..accepted].to_vec();
            emitted.push(outcome.next);
            let mut finished = false;
            for (j, &token) in emitted.iter().enumerate() {
                sequence.append_token(token);
                let hit_eos = sampling.stops_on_token(token, eos_ids);
                let hit_limit = sequence.remaining_max() == 0;
                // logprobs describe the target model at the emitted token's position, never the draft
                let logprobs = match sampling.logprobs {
                    Some(top) if sampling.logprobs_processed => {
                        captured.get(j).map(|dist| crate::sampling::processed_logprobs(dist, token as usize, top))
                    }
                    Some(top) => Some(crate::sampling::raw_logprobs(logits_at(j)?, token as usize, top)?),
                    None => None,
                };
                finished = hit_eos || hit_limit;
                events.push(TokenEvent {
                    request_id: request_id.clone(),
                    sequence_id: sid,
                    token_id: token,
                    finished,
                    finish_reason: if hit_eos {
                        Some("stop")
                    } else if hit_limit {
                        Some("length")
                    } else {
                        None
                    },
                    logprobs,
                    cached_prompt_tokens: 0,
                    id_slot: slot,
                    choice_index,
                    request_finished: false,
                    diffusion_stats: None,
                    timed_out: false,
                });
                if finished {
                    break;
                }
            }
            if accepted < cand.draft.len() && cand.step_ckpt {
                if let (Some(decoder), Some(first)) = (&self.decoder, cand.first_block) {
                    // the state the pass left after the verified token and the accepted draft tokens
                    if !decoder.restore_checkpoint_group(first, cand.position + 1 + accepted)? {
                        return Err(format!("sequence {sid}: the verification pass left no state copy at {} tokens", cand.position + 1 + accepted));
                    }
                }
            } else if accepted < cand.draft.len() {
                if let (Some(snap), Some(first)) = (&cand.state_snapshot, cand.first_block) {
                    if let Some(decoder) = &self.decoder {
                        decoder.restore_verify_group(first, snap.as_ref())?;
                        let exact_replay = if decoder.uses_accelerator() {
                            crate::speculative::exact_verification_explicit()
                        } else {
                            crate::speculative::exact_verification()
                        };
                        let _invariant = exact_replay.then(crate::cpu_kernels::BatchInvariant::enter);
                        let mut adv_ids = Vec::with_capacity(1 + accepted);
                        let mut adv_lens = Vec::with_capacity(1 + accepted);
                        adv_ids.push(cand.token_id);
                        adv_lens.push((cand.position + 1) as i64);
                        for (idx, &d_tok) in cand.draft[..accepted].iter().enumerate() {
                            adv_ids.push(d_tok);
                            adv_lens.push((cand.position + 2 + idx) as i64);
                        }
                        let adv_table = cand.table.repeat(adv_ids.len());
                        // the tokens of the accepted prefix go through the layers again, now alone: state and KV end at the sequence
                        decoder.forward_with_hidden(
                            &adv_ids,
                            &adv_lens,
                            &adv_table,
                            &mut self.key,
                            &mut self.value,
                            &[],
                            false,
                            &[],
                            None,
                        )?;
                    }
                }
            } else if cand.step_ckpt {
                if let (Some(decoder), Some(first)) = (&self.decoder, cand.first_block) {
                    decoder.clear_step_checkpoints(first);
                    if decoder.is_parallel() {
                        let _ = decoder.par_broadcast_state_op(&crate::parallel::ctx::StateOp::ClearCheckpoints { first });
                    }
                }
            }
            if let Some(snap) = cand.state_snapshot.take() {
                if let Some(first) = cand.first_block {
                    self.held_firsts.remove(&first);
                }
                if let Some(decoder) = &self.decoder {
                    if let Some(first) = cand.first_block {
                        decoder.release_verify_group(first, snap);
                    } else if let Some(snap) = snap {
                        decoder.release_verify_state(snap);
                    }
                }
            }
            self.scheduler
                .commit_verify(sid)
                .map_err(|e| e.to_string())?;
            if cand.step_ckpt {
                if let (Some(decoder), Some(first)) = (&self.decoder, cand.first_block) {
                    decoder.clear_step_checkpoints(first);
                    if decoder.is_parallel() {
                        let _ = decoder.par_broadcast_state_op(&crate::parallel::ctx::StateOp::ClearCheckpoints { first });
                    }
                }
            }
            if finished {
                self.finish_choice(&request_id, sid)?;
                let done = !self.scheduler.requests.contains_key(&request_id);
                if let Some(last) = events.last_mut() {
                    last.request_finished = done;
                }
            } else if let Some(&last_token) = emitted.last() {
                self.jump_forward_after(sid, last_token, &mut events)?;
            }
        }
        if had_verify {
            self.spec_delta.verify_ns += forward_started.elapsed().as_nanos() as u64;
        }
        if let Some(spec_head) = &mut self.spec_head {
            let width = spec_head.hidden_size;
            if hidden_capture.len() == rows.len() * width {
                for (index, row) in rows.iter().enumerate().rev() {
                    if let Some(sequence) = self.scheduler.sequences.get(&row.sequence_id) {
                        let position = row.length as usize - 1;
                        if position < sequence.num_computed
                            && sequence.tokens.get(position) == Some(&row.token_id)
                        {
                            spec_head.observe(
                                row.sequence_id,
                                &hidden_capture[index * width..(index + 1) * width],
                            );
                            break;
                        }
                    }
                }
            }
        }
        if let Some(mtp) = &mut self.mtp {
            let width = self.model.hidden_size();
            if hidden_capture.len() != rows.len() * width {
                return Err("invalid target hidden capture for MTP".into());
            }
            let mut captures = std::collections::HashMap::<i64, Vec<(usize, Vec<f32>)>>::new();
            for (index, row) in rows.iter().enumerate() {
                if let Some(sequence) = self.scheduler.sequences.get(&row.sequence_id) {
                    let position = row.length as usize - 1;
                    // Keep only target rows whose tokens survived verification.
                    if position < sequence.num_computed
                        && sequence.tokens.get(position) == Some(&row.token_id)
                    {
                        captures.entry(row.sequence_id).or_default().push((
                            position,
                            hidden_capture[index * width..(index + 1) * width].to_vec(),
                        ));
                    }
                }
            }
            for (&sid, sequence) in &self.scheduler.sequences {
                mtp.observe(
                    sid,
                    &sequence.tokens,
                    sequence.num_computed,
                    captures.remove(&sid).unwrap_or_default(),
                )?;
            }
        }
        if let Some(dspine) = &mut self.dspine {
            if let Some(tapped) = dspine_tapped {
                let width = dspine.target_layer_ids().len() * dspine.cfg.target_hidden;
                if tapped.len() != rows.len() * width {
                    return Err(format!(
                        "invalid target layer capture for DSpine/DFlash: expected {} floats for {} rows, got {}",
                        rows.len() * width,
                        rows.len(),
                        tapped.len()
                    ));
                }
                let mut per_seq: std::collections::HashMap<i64, Vec<(usize, &[f32])>> =
                    std::collections::HashMap::new();
                for (index, row) in rows.iter().enumerate() {
                    if let Some(sequence) = self.scheduler.sequences.get(&row.sequence_id) {
                        let position = row.length as usize - 1;
                        if position < sequence.num_computed
                            && sequence.tokens.get(position) == Some(&row.token_id)
                        {
                            per_seq.entry(row.sequence_id).or_default().push((
                                position,
                                &tapped[index * width..(index + 1) * width],
                            ));
                        }
                    }
                }
                for (sid, mut items) in per_seq {
                    items.sort_by_key(|(pos, _)| *pos);
                    let count = items.len();
                    let mut pos_vec = Vec::with_capacity(count);
                    let mut buf = Vec::with_capacity(count * width);
                    for (pos, slice) in items {
                        pos_vec.push(pos);
                        buf.extend_from_slice(slice);
                    }
                    dspine.observe_target_hidden_at(sid as u64, &pos_vec, &buf)?;
                }
            }
        }
        if self.spec_delta != crate::speculative::SpecStats::default() {
            self.spec_stats.add(&self.spec_delta);
            if let Some(metrics) = &self.metrics {
                metrics.speculative(&self.spec_delta);
            }
            self.spec_delta = Default::default();
        }
        self.batch_stats.postprocess_ns += postprocess_started.elapsed().as_nanos() as u64;
        self.image_embeddings
            .retain(|sid, _| self.scheduler.sequences.contains_key(sid));
        for event in &mut events {
            event.cached_prompt_tokens =
                cached_counts.get(&event.sequence_id).copied().unwrap_or(0);
        }
        // (id_slot was filled when the events were built; sequences finished this round already left the scheduler)
        Ok(events)
    }

    pub fn run_until_request_done(&mut self, request_id: &str) -> Result<Vec<i64>, String> {
        let mut tokens = Vec::new();
        while self.scheduler.requests.contains_key(request_id) {
            let progress = (self.batch_stats.forward_calls, self.beam_steps);
            let events = self.step()?;
            if events.is_empty()
                && progress == (self.batch_stats.forward_calls, self.beam_steps)
                && self.scheduler.requests.contains_key(request_id)
            {
                return Err("scheduler could not make progress with the available KV pool".into());
            }
            for event in events.into_iter().filter(|e| e.request_id == request_id) {
                tokens.push(event.token_id);
            }
        }
        Ok(tokens)
    }

    /// The device sampling job of a decode-only step, or `None` when a sequence needs something the device does not do (mirostat, DRY, the
    /// xorshift generator). Rows follow the order of `decode`, which is the order of the logit rows.
    /// What the decode step after this one will ask the decoder for when every sequence goes on with the token sampled now (the decoder launches it
    /// before this step's result is on the host): greedy ids again, or this step's sampler job with the draw numbers one further. `None` when the next
    /// step is not predictable: a sequence ends with the next token (token budget), the penalties, bad words or `min_tokens` make the next job depend on the
    /// sampled token, or the step is not plain decode. A wrong guess costs a step of the device but never changes a result: the decoder compares the
    /// request it receives with this one.
    fn ahead_kind(
        &self,
        plain_decode: bool,
        greedy: bool,
        job: Option<&crate::rust_decoder::DeviceSampleJob>,
        decode: &[i64],
    ) -> Result<crate::rust_decoder::AheadKind, &'static str> {
        use crate::rust_decoder::AheadKind;
        if !crate::rust_decoder::async_scheduling_enabled() {
            return Err("off");
        }
        if !plain_decode || decode.is_empty() {
            return Err("not a plain decode step");
        }
        for sid in decode {
            if self.scheduler.sequences.get(sid).ok_or("unknown sequence")?.remaining_max() < 2 {
                return Err("a sequence ends with the next token");
            }
        }
        if greedy {
            return Ok(AheadKind::Greedy);
        }
        job.ok_or("neither greedy ids nor a sampler job")?;
        let next = self.device_sample_job(decode, true).ok_or("penalty window, bad words or min_tokens")?;
        Ok(AheadKind::Sample(next))
    }

    #[cfg(test)]
    pub(crate) fn sequence_for_tests(&mut self, sid: i64) -> Option<&mut crate::scheduler::Sequence> {
        self.scheduler.sequences.get_mut(&sid)
    }

    /// `ahead`: the job of the step after the one being built, as far as it can be known before the sampler of this one has run (see `ahead_kind`).
    pub(crate) fn device_sample_job(&self, decode: &[i64], ahead: bool) -> Option<crate::rust_decoder::DeviceSampleJob> {
        let vocab = self.model.vocab_size();
        let words = vocab.div_ceil(32);
        let mut job = crate::rust_decoder::DeviceSampleJob { mask_words: words, ..Default::default() };
        for sid in decode {
            let s = self.scheduler.sequences.get(sid)?;
            let p = &s.sampling;
            if !p.device_samplable() || s.sampling_state.kind != crate::sampling::RngKind::Philox {
                return None;
            }
            // the step after this one draws one number further for a sampled row; its penalty window holds one token more, which the device adds
            let draws = s.sampling_state.draws + u64::from(ahead && p.temperature > 1e-5);
            let mut row = p.device_row(s.sampling_state.rng, draws);
            row.pen_off = job.pen.len() as i32;
            if (p.repetition_penalty - 1.0).abs() >= 1e-5 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
                if ahead {
                    // an empty window stays empty (nothing joins it)
                    if p.repeat_last_n == 0 {
                        return None;
                    }
                    job.pen.extend(crate::sampling::penalty_pairs_ahead(&s.tokens, p.repeat_last_n, vocab));
                    job.append_last = true;
                } else {
                    job.pen.extend(crate::sampling::penalty_pairs(&s.tokens, p.repeat_last_n, vocab));
                }
            }
            row.pen_len = job.pen.len() as i32 - row.pen_off;
            // bias, the controls that forbid tokens (as -inf) and single-token bad words, merged per token
            let mut bias = std::collections::BTreeMap::<i32, f32>::new();
            for &(id, value) in &p.logit_bias {
                if id < vocab {
                    *bias.entry(id as i32).or_default() += value;
                }
            }
            let mut forbid = |id: i64| {
                if id >= 0 && (id as usize) < vocab {
                    bias.insert(id as i32, f32::NEG_INFINITY);
                }
            };
            if s.output_len < p.min_tokens {
                if ahead {
                    return None;
                }
                self.eos_ids.iter().chain(&p.stop_token_ids).for_each(|&id| forbid(id));
            }
            if ahead && !p.bad_word_ids.is_empty() {
                return None;
            }
            for word in &p.bad_word_ids {
                if let Some((&last, prefix)) = word.split_last() {
                    if s.tokens.len() >= prefix.len() && s.tokens[s.tokens.len() - prefix.len()..] == *prefix {
                        forbid(last);
                    }
                }
            }
            row.bias_off = job.bias.len() as i32;
            job.bias.extend(bias);
            row.bias_len = job.bias.len() as i32 - row.bias_off;
            if !p.allowed_token_ids.is_empty() {
                row.mask_row = (job.mask.len() / words) as i32;
                let mut bits = vec![0u32; words];
                for &id in &p.allowed_token_ids {
                    if id < vocab {
                        bits[id >> 5] |= 1 << (id & 31);
                    }
                }
                job.mask.extend(bits);
            }
            if let Some(top) = p.logprobs {
                row.logprobs_mode = if p.logprobs_processed { 2 } else { 1 };
                row.top_n = top.min(20) as i32;
                job.top_stride = job.top_stride.max(top.min(20));
            }
            job.rows.push(row);
        }
        Some(job)
    }

    fn table_row(&self, sid: i64) -> Result<Vec<i64>, String> {
        let blocks = &self
            .scheduler
            .bm
            .get_table(sid)
            .map_err(|e| e.to_string())?
            .blocks;
        if blocks.len() > self.model.table_stride() {
            return Err(format!("sequence {sid} has too many KV blocks"));
        }
        let mut row = vec![-1; self.model.table_stride()];
        for (i, bid) in blocks.iter().enumerate() {
            row[i] = i64::try_from(*bid).map_err(|_| "KV block id exceeds C ABI range")?;
        }
        Ok(row)
    }

    fn logit_row(&self, logits: &[f32], row: usize) -> Vec<f32> {
        let start = row * self.model.vocab_size();
        logits[start..start + self.model.vocab_size()].to_vec()
    }
}

/// Copy slot-major data and, for q8, the separate scale plane of every layer.
fn copy_cache_block(
    cache: &mut [u16],
    src: usize,
    dst: usize,
    blocks: usize,
    layers: usize,
    block_values: usize,
    scales: usize,
) -> Result<(), String> {
    if src >= blocks
        || dst >= blocks
        || layers == 0
        || block_values == 0
        || scales > 0 && !block_values.is_multiple_of(2)
    {
        return Err("invalid shared KV block geometry".into());
    }
    let data = if scales > 0 {
        block_values / 2
    } else {
        block_values
    };
    let words = data
        .checked_add(scales)
        .and_then(|n| n.checked_mul(blocks))
        .ok_or("shared KV block size overflow")?;
    let total = words
        .checked_mul(layers)
        .ok_or("shared KV buffer size overflow")?;
    if cache.len() != total {
        return Err("shared KV buffer does not match layer geometry".into());
    }
    for layer in 0..layers {
        let offset = layer * words;
        cache.copy_within(
            offset + src * data..offset + (src + 1) * data,
            offset + dst * data,
        );
        if scales > 0 {
            let offset = offset + blocks * data;
            cache.copy_within(
                offset + src * scales..offset + (src + 1) * scales,
                offset + dst * scales,
            );
        }
    }
    Ok(())
}

/// Copy block `src` to `dst` in every region of every layer (`regions`: offset and words per block of each region).
fn copy_cache_regions(
    cache: &mut [u16],
    src: usize,
    dst: usize,
    blocks: usize,
    layers: usize,
    layer_words: usize,
    regions: &[(usize, usize)],
) -> Result<(), String> {
    if src >= blocks || dst >= blocks || layers == 0 || cache.len() != layer_words * layers {
        return Err("invalid shared KV block geometry".into());
    }
    for layer in 0..layers {
        for &(offset, words) in regions {
            let base = layer * layer_words + offset;
            if base + blocks * words > (layer + 1) * layer_words {
                return Err("shared KV region exceeds its layer".into());
            }
            cache.copy_within(base + src * words..base + (src + 1) * words, base + dst * words);
        }
    }
    Ok(())
}

#[cfg(test)]
fn argmax(logits: &[f32]) -> usize {
    crate::sampling::argmax(logits)
}

/// The bounded spill queue: bytes on their way to the disk tier may not exceed a quarter of the state budget. Jobs carry
/// whole states, so the bound is in bytes, not in jobs: 256 whole states of a 9B model would otherwise pile up to many GiB
/// behind a slow disk. An empty queue takes a job of any size.
const SPILL_QUEUE_SHARE: u64 = 4;
/// Plain KV blocks use the queue as well, also without state checkpoints (budget 0), so there is a lower limit.
const SPILL_QUEUE_MIN: u64 = 256 << 20;

fn spill_queue_budget(state_budget: u64) -> u64 {
    (state_budget / SPILL_QUEUE_SHARE).max(SPILL_QUEUE_MIN)
}

struct SpillQueue {
    queue: std::sync::Mutex<std::collections::VecDeque<SpillJob>>,
    cond: std::sync::Condvar,
    budget: u64,
    queued_bytes: std::sync::atomic::AtomicU64,
    dropped: std::sync::atomic::AtomicU64,
    closed: std::sync::atomic::AtomicBool,
}

/// The sending side of a `SpillQueue`. Dropping the last one ends the writer thread once the waiting jobs are written.
struct SpillSender(std::sync::Arc<SpillQueue>);

impl std::ops::Deref for SpillSender {
    type Target = SpillQueue;
    fn deref(&self) -> &SpillQueue {
        &self.0
    }
}

impl Drop for SpillSender {
    fn drop(&mut self) {
        let _waiting = self.0.queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.0.closed.store(true, Ordering::SeqCst);
        self.0.cond.notify_all();
    }
}

impl SpillQueue {
    fn new(budget: u64) -> Self {
        Self { queue: std::sync::Mutex::new(std::collections::VecDeque::new()), cond: std::sync::Condvar::new(), budget, queued_bytes: std::sync::atomic::AtomicU64::new(0), dropped: std::sync::atomic::AtomicU64::new(0), closed: std::sync::atomic::AtomicBool::new(false) }
    }
    fn job_bytes(job: &SpillJob) -> u64 {
        let mut bytes = (job.bytes.len() + 8 * job.tokens.len()) as u64;
        if let Some((_, _, exact)) = &job.state_job {
            bytes += exact.len() as u64;
        }
        bytes.max(1)
    }
    /// Queues `job` when the waiting bytes stay within the budget (one job always fits, so a single state is
    /// never refused for its size alone). `false` when the job has to wait: the caller drops the least useful
    /// state (it keeps its RAM copy) instead of delaying a token.
    fn try_push(&self, job: SpillJob) -> bool {
        let bytes = Self::job_bytes(&job);
        let mut queue = self.queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let waiting = queue.iter().map(Self::job_bytes).sum::<u64>();
        if waiting > 0 && waiting.saturating_add(bytes) > self.budget {
            self.dropped.fetch_add(1, Ordering::SeqCst);
            return false;
        }
        queue.push_back(job);
        self.queued_bytes.store(queue.iter().map(Self::job_bytes).sum(), Ordering::SeqCst);
        self.cond.notify_one();
        true
    }
    /// The next job; `None` when the sending side is gone and nothing waits.
    fn pop(&self) -> Option<SpillJob> {
        let mut queue = self.queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let job = loop {
            if let Some(job) = queue.pop_front() {
                break job;
            }
            if self.closed.load(Ordering::SeqCst) {
                return None;
            }
            queue = self.cond.wait(queue).unwrap_or_else(|poisoned| poisoned.into_inner());
        };
        self.queued_bytes.store(queue.iter().map(Self::job_bytes).sum(), Ordering::SeqCst);
        Some(job)
    }
    fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::SeqCst)
    }
    fn queued_bytes(&self) -> u64 {
        self.queued_bytes.load(Ordering::SeqCst)
    }
}

/// One block on its way to the disk tier.
struct SpillJob {
    hash: u64,
    parent: u64,
    tokens: Vec<i64>,
    bytes: Vec<u8>,
    /// Recurrent-state job for the same hash (empty for a plain KV block): the writer thread encodes the file from the exact
    /// snapshot bytes, so neither encoding nor file I/O sits on the step thread.
    state_job: Option<(String, usize, Vec<u8>)>,
}

/// The thread that moves blocks from the disk into memory ahead of the request that will want them (`KvTier::request_prefetch`). It sleeps
/// until the worker pokes it and works through the queue, so the worker never waits for the disk while sequences run. Without a memory tier
/// and a folder there is nothing to do and no thread.
fn spawn_prefetcher(tier: std::sync::Arc<crate::mem::kv_tier::KvTier>) -> Option<std::sync::mpsc::SyncSender<()>> {
    if !tier.prefetch_possible() {
        return None;
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
    std::thread::Builder::new()
        .name("fllm-kv-prefetch".into())
        .spawn(move || {
            for () in rx {
                while tier.prefetch_next() {}
            }
        })
        .ok()?;
    Some(tx)
}

/// Starts the writer thread and returns its queue. The queue is bounded in bytes (see `SpillQueue`): a job
/// that does not fit is dropped by the caller, because a cache entry is worth less than a token.
fn spawn_spill_writer_ev(
    tier: std::sync::Arc<crate::mem::kv_tier::KvTier>,
    budget: u64,
) -> Option<(std::sync::Arc<SpillSender>, std::sync::mpsc::Receiver<Vec<u64>>)> {
    if !tier.enabled() {
        return None;
    }
    let queue = std::sync::Arc::new(SpillQueue::new(budget));
    let writer_queue = std::sync::Arc::clone(&queue);
    let (ev_tx, ev_rx) = std::sync::mpsc::channel::<Vec<u64>>();
    std::thread::Builder::new()
        .name("fllm-kv-disk".into())
        .spawn(move || {
            while let Some(job) = writer_queue.pop() {
                // a state has the hash of the KV block it ends at and carries no KV: written as a block it would put an empty one in its place
                let Some((fingerprint, covered, exact)) = &job.state_job else {
                    tier.spill(job.hash, job.parent, &job.tokens, &job.bytes);
                    continue;
                };
                let file_bytes = crate::mem::state_disk::encode_file(fingerprint, job.hash, *covered, false, exact);
                let evicted = tier.spill_state(job.hash, &file_bytes);
                if !evicted.is_empty() {
                    let _ = ev_tx.send(evicted);
                }
            }
        })
        .ok()?;
    Some((std::sync::Arc::new(SpillSender(queue)), ev_rx))
}

/// Test-shaped writer queue over the same bounded queue (drops nothing the budget allows).
#[cfg(test)]
fn spawn_spill_writer(tier: std::sync::Arc<crate::mem::kv_tier::KvTier>) -> Option<std::sync::Arc<SpillSender>> {
    spawn_spill_writer_ev(tier, 1 << 30).map(|(queue, _)| queue)
}

/// The file of the suffix cache on disk and what was written last.
struct SuffixFile {
    path: std::path::PathBuf,
    digest: String,
    saved_docs: usize,
    saved_at: Instant,
}

#[cfg(test)]
mod spill_queue_tests {
    use super::*;
    fn job(hash: u64, bytes: usize) -> SpillJob {
        SpillJob { hash, parent: 0, tokens: Vec::new(), bytes: vec![0; bytes], state_job: None }
    }
    #[test]
    fn a_held_back_writer_drops_beyond_the_byte_budget_and_counts() {
        // budget 1000 bytes: two 400-byte jobs wait, the third is dropped (and counted), one oversized job always fits
        let queue = SpillQueue::new(1000);
        assert!(queue.try_push(job(1, 400)));
        assert!(queue.try_push(job(2, 400)));
        assert!(!queue.try_push(job(3, 400)), "the waiting bytes would exceed the budget");
        assert_eq!(queue.dropped(), 1);
        assert!(queue.queued_bytes() <= 1000);
        let big = SpillQueue::new(16);
        assert!(big.try_push(job(9, 1_000_000)), "one whole state always fits");
    }
    #[test]
    fn the_budget_is_a_share_of_the_state_budget() {
        assert_eq!(spill_queue_budget(4 << 30), 1 << 30);
        assert_eq!(spill_queue_budget(0), SPILL_QUEUE_MIN, "KV blocks go to the disk without state checkpoints too");
    }
    #[test]
    fn the_writer_ends_after_the_last_job_when_the_runtime_is_gone() {
        let dir = std::env::temp_dir().join(format!("fllm-spill-end-{}", std::process::id()));
        let tier = std::sync::Arc::new(crate::mem::kv_tier::KvTier::at(dir.clone(), 1 << 20));
        let sender = spawn_spill_writer(std::sync::Arc::clone(&tier)).unwrap();
        for hash in 1..=20 {
            assert!(sender.try_push(job(hash, 64)));
        }
        drop(sender);
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while std::sync::Arc::strong_count(&tier) > 1 && std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(std::sync::Arc::strong_count(&tier), 1, "the writer thread still holds the tier");
        assert_eq!(tier.stats()["spills"], 20, "what waited is written first");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Fraction of the previous EMA kept and rate of a new sample mixed in
/// ([`PromptRate::observe`]): a prompt rate is a slowly moving machine
/// quantity, so one sample moves it only a little.
pub const EMA_KEEP: f64 = 0.9;

/// Exponential average of the rows per second of steps that carried a prompt
/// piece. Decode-only steps never touch it, so a long decode cannot drag the
/// measured rate down.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PromptRate {
    rate: f64,
}

impl PromptRate {
    pub fn new() -> Self {
        Self::default()
    }
    /// Fold one step: its prompt and decode rows and the seconds of its
    /// forward. The rate counts every row of the step, because the seconds do
    /// too, and the whole step is what a running stream waits for.
    ///
    /// A step with fewer than half of `piece_floor` prompt rows is ignored,
    /// before and after the first sample: its seconds are mostly the fixed
    /// cost of a step, so a server with many short prompts would sink the rate.
    /// The bound follows the floor because a piece beside a stream starts at
    /// exactly the floor; it has to count, or the cap could never leave it.
    /// Non-positive or non-finite seconds are ignored as well.
    pub fn observe(&mut self, prompt_rows: usize, decode_rows: usize, secs: f64, piece_floor: usize) {
        if prompt_rows == 0 || prompt_rows < piece_floor.div_ceil(2) || !secs.is_finite() || secs <= 0.0 {
            return;
        }
        let sample = (prompt_rows + decode_rows) as f64 / secs;
        self.rate = if self.rate > 0.0 { EMA_KEEP * self.rate + (1.0 - EMA_KEEP) * sample } else { sample };
    }
    /// Measured rows per second, 0 until a prompt step was observed.
    pub fn rate(&self) -> f64 {
        self.rate
    }
    /// Cap of one prompt piece while a decoder runs: the rows the prompt
    /// computes in `gap_ms` at the measured rate, never below
    /// `piece_floor`. While no usable rate is measured (nothing observed yet,
    /// or only steps far below the floor), the cap is exactly `piece_floor`:
    /// the piece in force before the planner raised it, so the first long
    /// prompt beside a running stream is bounded by the old piece instead of
    /// running a whole raised piece. `piece_floor == 0` (no raise) is no cap.
    pub fn cap(&self, gap_ms: f64, piece_floor: usize) -> usize {
        if piece_floor == 0 {
            return 0;
        }
        if self.rate <= 0.0 || !self.rate.is_finite() || !gap_ms.is_finite() || gap_ms <= 0.0 {
            return piece_floor;
        }
        let c = self.rate * gap_ms / 1000.0;
        if !c.is_finite() || c <= 0.0 {
            return piece_floor;
        }
        (c as usize).max(piece_floor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_f16_tail_copy_preserves_other_blocks_and_layers() {
        let mut cache = (0..24).collect::<Vec<u16>>();
        let before = cache.clone();
        let mut expected = before.clone();
        expected[8..12].copy_from_slice(&before[0..4]);
        expected[20..24].copy_from_slice(&before[12..16]);
        copy_cache_block(&mut cache, 0, 2, 3, 2, 4, 0).unwrap();
        assert_eq!(cache, expected);
    }
    #[test]
    fn shared_q8_tail_copy_includes_the_scale_plane() {
        let mut cache = (0..36).collect::<Vec<u16>>();
        let before = cache.clone();
        let mut expected = before.clone();
        expected[8..12].copy_from_slice(&before[4..8]);
        expected[16..18].copy_from_slice(&before[14..16]);
        expected[26..30].copy_from_slice(&before[22..26]);
        expected[34..36].copy_from_slice(&before[32..34]);
        copy_cache_block(&mut cache, 1, 2, 3, 2, 8, 2).unwrap();
        assert_eq!(cache, expected);
        assert!(copy_cache_block(&mut cache, 1, 3, 3, 2, 8, 2).is_err());
        assert!(copy_cache_block(&mut cache, 1, 2, 3, 2, 7, 2).is_err());
        assert!(copy_cache_block(&mut cache, 1, 2, 3, 3, 8, 2).is_err());
    }
    #[test]
    fn shared_tail_copy_works_for_every_kv_format() {
        use crate::kv_format::{KvFormat, KvLayout};
        let (blocks, block_size, heads, dim, layers) = (3usize, 16usize, 2usize, 64usize, 2usize);
        for &format in &KvFormat::ALL {
            let layout = KvLayout::new(format, blocks * block_size, heads, dim);
            let regions = layout.block_regions(block_size).expect("whole-word blocks");
            let mut cache = vec![0u16; layout.words * layers];
            for layer in 0..layers {
                for slot in 0..block_size {
                    let row: Vec<f32> = (0..heads * dim)
                        .map(|c| ((layer * 31 + slot * 7 + c * 3) % 17) as f32 - 8.0)
                        .collect();
                    layout.encode_slot(&mut cache[layer * layout.words..(layer + 1) * layout.words], slot, &row);
                }
            }
            copy_cache_regions(&mut cache, 0, 2, blocks, layers, layout.words, &regions).unwrap();
            for layer in 0..layers {
                let words = &cache[layer * layout.words..(layer + 1) * layout.words];
                for slot in 0..block_size {
                    let (mut a, mut b) = (vec![0.0f32; heads * dim], vec![0.0f32; heads * dim]);
                    layout.decode_slot(words, slot, &mut a);
                    layout.decode_slot(words, 2 * block_size + slot, &mut b);
                    assert_eq!(a, b, "{} layer {layer} slot {slot}", format.name());
                }
            }
        }
    }
    #[test]
    fn argmax_keeps_the_first_index_when_maxima_tie() {
        assert_eq!(argmax(&[1.0, 5.0, 5.0, 3.0]), 1);
        assert_eq!(argmax(&[5.0, 4.0, 5.0]), 0);
    }

    #[test]
    fn prompt_rate_ignores_decode_time() {
        use super::PromptRate;
        let gap = crate::backend::memory::PIECE_GAP_MS;
        let mut pr = PromptRate::new();
        pr.observe(8000, 0, 4.0, 512);
        assert_eq!(pr.rate(), 2000.0);
        assert_eq!(pr.cap(gap, 512), 512, "2000 rows/s x 250 ms = 500, floored at the piece 512");
        // Decode-only steps and garbage seconds do not move it.
        for (prompt, decode, secs) in [(0, 0, 240.0), (0, 2048, 10.0), (512, 0, f64::NAN), (512, 0, 0.0), (512, 0, -1.0)] {
            pr.observe(prompt, decode, secs, 512);
            assert_eq!(pr.rate(), 2000.0, "{prompt} prompt rows, {decode} decode rows, {secs} s");
        }
        // A slow sample moves the average a little, never to the sample.
        pr.observe(800, 0, 4.0, 512);
        assert_eq!(pr.rate(), 0.9 * 2000.0 + 0.1 * 200.0);
        // No measurement yet: the cap is the piece before the raise. Without a raise there is none.
        assert_eq!(PromptRate::new().cap(gap, 512), 512);
        assert_eq!(PromptRate::new().cap(gap, 0), 0);
    }

    #[test]
    fn short_prompts_do_not_move_the_prompt_rate() {
        // 20 ms fixed cost per step and 50 us per row. A chat server runs a
        // thousand short prompts after one long one: the rate stays that of the
        // long prompt, and short prompts alone never set one.
        use super::PromptRate;
        let secs = |rows: usize| 0.02 + 0.00005 * rows as f64;
        let mut pr = PromptRate::new();
        pr.observe(100, 0, secs(100), 512);
        assert_eq!(pr.rate(), 0.0, "a short prompt must not set the rate");
        pr.observe(4096, 0, secs(4096), 512);
        let long = pr.rate();
        for _ in 0..1000 {
            pr.observe(20, 4, secs(24), 512);
        }
        assert_eq!(pr.rate(), long);
        // The bound is half the floor.
        pr.observe(255, 0, secs(255), 512);
        assert_eq!(pr.rate(), long);
        pr.observe(256, 0, secs(256), 512);
        assert!(pr.rate() < long);
    }

    #[test]
    fn decode_rows_beside_a_prompt_piece_do_not_distort_the_rate() {
        // 1 ms per row, prompt or decode: 64 streams beside every piece leave the rate at 1000 rows/s.
        use super::PromptRate;
        let mut pr = PromptRate::new();
        for _ in 0..50 {
            pr.observe(512, 64, 0.576, 512);
        }
        assert!((pr.rate() - 1000.0).abs() < 1e-6, "{}", pr.rate());
    }

    #[test]
    fn busy_cap_settles_when_the_rate_falls_with_the_piece() {
        // The loop rate -> cap -> piece -> rate: a streamed piece takes a
        // fixed streaming time plus compute per row, so the measured prompt
        // rate rises with the piece (streaming amortises over more rows) and
        // the cap is 250 ms of piece at the EMA rate (EMA_KEEP = 0.9), floored
        // at the pre-raise piece.
        //
        // Model of one piece of N rows: t(N) = S + c*N seconds (S the fixed
        // streaming seconds of the piece, c the compute seconds per row).
        // One round is r' = 0.9r + 0.1*N/(S+cN), N' = max(floor, r'*0.25).
        // The sample N/(S+cN) saturates at 1/c as N grows and the EMA damps
        // every step by 0.9, so the map contracts: successive pieces approach
        // a fixed point instead of oscillating between two of them.
        use super::PromptRate;
        let simulate = |seed_rows: usize, stream_s: f64, per_row_s: f64, floor: usize, steps: usize| -> Vec<usize> {
            let mut pr = PromptRate::new();
            if seed_rows > 0 {
                pr.observe(seed_rows, 0, stream_s + per_row_s * seed_rows as f64, floor);
            }
            let mut pieces = Vec::new();
            for _ in 0..steps {
                let cap = pr.cap(250.0, floor);
                let piece = if cap == 0 { 8192 } else { cap };
                pieces.push(piece);
                pr.observe(piece, 0, stream_s + per_row_s * piece as f64, floor);
            }
            pieces
        };
        // Streaming-heavy piece: 1.5 s of streaming per piece, 0.25 ms per
        // row. Even at the 8192 piece the rate is 8192/3.548 = 2309 rows/s,
        // 250 ms of that is 577 rows; at smaller pieces the rate falls (the
        // streaming seconds are spread over fewer rows) and the cap sinks to
        // the floor and stays there: the fixed point of the unfloored map
        // (S + cN = 0.25) does not exist below S = 1.5 s, so the floor binds.
        let settled = simulate(8192, 1.5, 0.00025, 512, 80);
        assert!(settled[settled.len() - 20..].iter().all(|&p| p == 512), "piece must settle at the floor: {:?}", &settled[settled.len() - 8..]);
        // Compute-heavy piece: 0.05 s streaming, 1 ms per row. The rate
        // saturates near 1000 rows/s; 250 ms of it is 250 rows, below the
        // floor, so the cap settles at the floor too.
        let settled = simulate(8192, 0.05, 0.001, 512, 80);
        assert!(settled[settled.len() - 20..].iter().all(|&p| p == 512), "piece must settle at the floor: {:?}", &settled[settled.len() - 8..]);
        // Interior fixed point above the floor: S = 0.10 s, c = 0.2 ms/row.
        // Fixed point: N = 0.25*N/(0.10+0.0002N) gives 0.10+0.0002N = 0.25,
        // N = 750. Seeded with one 8192-row step, the iteration lands in a narrow band around 750 and
        // successive settled pieces differ by at most the whole-row
        // truncation: no two-cycle, no hunting.
        let settled = simulate(8192, 0.10, 0.0002, 512, 160);
        let tail = &settled[settled.len() - 40..];
        assert!(tail.iter().all(|&p| (700..=820).contains(&p)), "interior fixed point band: {tail:?}");
        let max_step = tail.windows(2).map(|w| w[0].abs_diff(w[1])).max().unwrap_or(0);
        assert!(max_step <= 2, "settled pieces must not oscillate: {tail:?}");
        // The same point is reached from every start: a prompt that ran alone
        // before (1024, 2048 or 8192 rows), or none at all (0), where the first
        // piece is the floor and the rate is learned beside the stream.
        for seed in [0usize, 1024, 2048, 8192] {
            let settled = simulate(seed, 0.10, 0.0002, 512, 160);
            let tail = &settled[settled.len() - 40..];
            assert!(tail.iter().all(|&p| (700..=820).contains(&p)), "seed {seed} band: {tail:?}");
        }
    }

    #[test]
    fn busy_cap_does_not_sink_after_long_decoding() {
        // The busy cap comes from prompt steps only and never goes below the
        // piece in force before the planner raised it: decoding a stream for
        // a minute moves neither the rate nor the cap, and an unraised piece
        // is never capped at all.
        use crate::sampling::SamplingParams;
        use std::path::PathBuf;
        use std::sync::OnceLock;
        static P: OnceLock<PathBuf> = OnceLock::new();
        let path = P
            .get_or_init(|| {
                let dir = std::env::temp_dir().join(format!("fllm-cap-tests-{}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                let path = dir.join("tiny.gguf");
                crate::tiny_model::write_gguf(&path, &crate::tiny_model::Options::default()).unwrap();
                path
            })
            .clone();
        let make = |piece: usize| {
            let model = GgufModel::load(path.to_str().unwrap(), 4096, 8, 2).unwrap();
            let mut rt = InferenceRuntime::with_speculative(model, 8, piece, Vec::new(), 0, 0).unwrap();
            rt.attach_compute("cpu").unwrap();
            rt
        };
        let vocab = crate::tiny_model::vocab_size();
        let prompt = |n: usize| (0..n).map(|i| (i % vocab.max(1)) as i64).collect::<Vec<_>>();
        // Raised piece: floor 512, planner piece 8192. Seeding the rate with
        // real prompt work moves the cap; a long decode afterwards must not.
        let mut raised = make(8192);
        raised.set_piece_floor(512);
        assert_eq!(raised.busy_cap(), 512, "no prompt measured yet: the cap is the piece before the raise");
        let seed_sampling = SamplingParams { ignore_eos: true, ..SamplingParams::default() };
        raised.submit_with_sampling("seed".into(), prompt(600), 1, seed_sampling.clone()).unwrap();
        let mut guard = 0;
        while raised.active_requests() > 0 && guard < 20_000 {
            guard += 1;
            let _ = raised.step().unwrap();
        }
        let (after_seed, seeded) = (raised.busy_cap(), raised.prompt_rate.rate());
        assert!(seeded > 0.0, "the prompt set no rate, the rest of this test would compare nothing");
        assert!(after_seed >= 512, "cap {after_seed} below the pre-raise piece 512");
        // A stream that runs a long time (many decode steps) beside the next
        // prompt: the cap after it is the seeded cap, not a sunk one.
        raised.submit_with_sampling("stream".into(), vec![3], 400, seed_sampling.clone()).unwrap();
        for _ in 0..1200 {
            let _ = raised.step().unwrap();
        }
        let after_decode = raised.busy_cap();
        // Neither the decode steps nor the stream's own 1-row prompt step move it.
        assert_eq!(raised.prompt_rate.rate(), seeded);
        assert_eq!(after_decode, after_seed);
        // Unraised piece (default 512, no floor armed): never capped, even
        // after prompt work and a long decode.
        let mut plain = make(512);
        assert_eq!(plain.busy_cap(), 0);
        plain.submit_with_sampling("p".into(), prompt(600), 1, seed_sampling.clone()).unwrap();
        let mut guard = 0;
        while plain.active_requests() > 0 && guard < 20_000 {
            guard += 1;
            let _ = plain.step().unwrap();
        }
        plain.submit_with_sampling("s".into(), vec![3], 400, seed_sampling).unwrap();
        for _ in 0..600 {
            let _ = plain.step().unwrap();
        }
        assert_eq!(plain.busy_cap(), 0, "an unraised piece must never be capped");
    }

    #[test]
    fn relaunch_reset_gives_every_block_back_and_empties_the_prefix_cache() {
        // Twenty requests die mid-flight (the parallel-group failure: sequences cleared, tables
        // cleared, reference counts stranded). The relaunch reset rebuilds the block manager and
        // the prefix cache whole: free blocks equal the pool start after every failure, and no
        // prefix entry survives to answer from the relaunched ranks' empty KV memory.
        let dir = std::env::temp_dir().join(format!("fllm-relaunch-reset-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::tiny_model::write_gguf(&path, &crate::tiny_model::Options::default()).unwrap();
        let model = crate::GgufModel::load(path.to_str().unwrap(), 256, 4, 2).unwrap();
        let mut runtime = InferenceRuntime::new(model, 4, 128, vec![0]).unwrap();
        runtime.attach_compute("cpu").unwrap();
        let prompt: Vec<i64> = (0..40i64).map(|i| i % 97 + 3).collect();
        // a first finished request fills the prefix cache
        runtime.submit("warm".into(), prompt.clone(), 1, 0.0).unwrap();
        let mut guard = 0;
        while runtime.active_requests() > 0 && guard < 20_000 {
            guard += 1;
            let _ = runtime.step().unwrap();
        }
        assert!(runtime.scheduler.pc.as_ref().is_some_and(|pc| !pc.is_empty()), "the warm request must fill the prefix cache");
        let mut fresh = InferenceRuntime::new(crate::GgufModel::load(path.to_str().unwrap(), 256, 4, 2).unwrap(), 4, 128, vec![0]).unwrap();
        fresh.attach_compute("cpu").unwrap();
        let whole_pool = fresh.available_blocks();
        assert!(whole_pool > 0);
        for round in 0..20 {
            // a request that allocates blocks and is then dropped the way a group death drops it:
            // sequences and tables cleared, reference counts stranded
            let req = format!("doomed-{round}");
            runtime.submit(req.clone(), prompt.clone(), 8, 0.0).unwrap();
            for _ in 0..3 {
                let _ = runtime.step().unwrap();
            }
            runtime.scheduler.sequences.clear();
            runtime.scheduler.requests.clear();
            runtime.scheduler.bm.tables.clear();
            runtime.scheduler.running.clear();
            runtime.reset_scheduler_for_relaunch();
            // the pool is whole again (every block but the null block free), the same after
            // every failure: nothing is stranded by an aborted request
            assert_eq!(runtime.available_blocks(), whole_pool, "free blocks after failure {round} differ from a fresh pool");
            assert_eq!(runtime.scheduler.pc.as_ref().map(|pc| pc.len()), Some(0), "the prefix cache must be empty after the relaunch reset (round {round})");
            assert!(runtime.scheduler.sequences.is_empty() && runtime.scheduler.waiting.is_empty() && runtime.scheduler.running.is_empty());
        }
    }

    #[test]
    fn scheduler_config_accepts_speculative_lookahead() {
        let cfg = SchedulerConfig {
            block_size: 16,
            max_num_seqs: 4,
            max_num_batched_tokens: 128,
            prefix_cache: true,
            preemption: "recompute".into(),
            speculative_lookup: 3,
            speculative_window: 32,
            speculative_adaptive: false,
            ..SchedulerConfig::default()
        };
        assert_eq!(cfg.speculative_lookup, 3);
        assert_eq!(cfg.speculative_window, 32);
    }

    /// A tower double whose only job is to be alive or dead: the unload must free it
    /// (a `Weak` taken before the unload is dead after), and a reload from a missing
    /// mmproj path must be an `Err` naming the path, never a panic.
    struct TowerDouble;
    impl crate::vision::MultimodalEncoder for TowerDouble {
        fn family(&self) -> &'static str {
            "tower-double"
        }
        fn output_hidden(&self) -> usize {
            2
        }
        fn marker(&self, kind: crate::vision::MediaKind) -> Option<&str> {
            match kind {
                crate::vision::MediaKind::Image => Some("<img>"),
                crate::vision::MediaKind::Video => Some("<vid>"),
                crate::vision::MediaKind::Audio => None,
            }
        }
        fn expand(&self, media: &crate::vision::EncodedMedia) -> String {
            format!("[ {} ]", vec!["IMG"; media.embeddings.len()].join(" "))
        }
        fn token_id(&self, kind: crate::vision::MediaKind) -> Option<i64> {
            match kind {
                crate::vision::MediaKind::Image => Some(100),
                crate::vision::MediaKind::Video => Some(200),
                crate::vision::MediaKind::Audio => None,
            }
        }
        fn encode_image(&self, _: &[u8]) -> Result<crate::vision::EncodedMedia, String> {
            Err("tower double".into())
        }
    }

    fn runtime_with_double(source: crate::vision::TowerSource) -> InferenceRuntime {
        let dir = std::env::temp_dir().join(format!("fllm-vision-unload-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::tiny_model::write_gguf(&path, &crate::tiny_model::Options::default()).unwrap();
        let model = crate::GgufModel::load(path.to_str().unwrap(), 256, 4, 2).unwrap();
        let mut runtime = InferenceRuntime::new(model, 4, 128, vec![0]).unwrap();
        let tower: std::sync::Arc<dyn crate::vision::MultimodalEncoder> = std::sync::Arc::new(TowerDouble);
        runtime.vision_tower = Some(crate::vision::LoadedTower { encoder: (tower, None), source: source.clone() });
        runtime.vision_source = Some(source);
        runtime.vision_device = "cpu".into();
        runtime.vision_last_used = std::time::Instant::now() - std::time::Duration::from_secs(3600);
        runtime
    }

    #[test]
    fn idle_unload_frees_the_tower_and_keeps_the_source() {
        let source = crate::vision::TowerSource::Fixed { reason: "test double".into() };
        let mut runtime = runtime_with_double(source.clone());
        let weak = std::sync::Arc::downgrade(&runtime.vision_tower.as_ref().unwrap().encoder.0);
        assert!(weak.upgrade().is_some(), "the tower starts loaded");
        assert!(runtime.unload_vision_idle(std::time::Duration::ZERO), "the unload drops the loaded tower");
        assert!(weak.upgrade().is_none(), "the tower is freed by the unload (only the session slot held it)");
        assert!(!runtime.vision_loaded());
        // The source stays: the next picture asks for a reload and gets the reason,
        // never a silent no-picture answer and never a panic.
        let refused = runtime.vision_encoder().err().expect("a fixed tower refuses its reload");
        assert!(refused.contains("test double"), "{refused}");
        assert_eq!(runtime.vision_source.as_ref().map(|s| matches!(s, crate::vision::TowerSource::Fixed { .. })), Some(true));
    }

    #[test]
    fn reload_of_a_missing_mmproj_is_an_error_not_a_panic() {
        let missing = std::env::temp_dir().join(format!("fllm-missing-mmproj-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&missing);
        let source = crate::vision::TowerSource::Mmproj {
            path: missing.to_string_lossy().into_owned(),
            image_token_id: 100,
            video_token_id: Some(200),
        };
        let mut runtime = runtime_with_double(source);
        runtime.vision_tower = None;
        let refused = runtime.vision_encoder().err().expect("a missing mmproj refuses its reload");
        assert!(refused.contains("no longer loads"), "{refused}");
        assert!(refused.contains("fllm-missing-mmproj"), "the path is named: {refused}");
    }
}

#[cfg(test)]
#[path = "beam_tests.rs"]
mod beam_tests;

#[cfg(test)]
#[path = "kv_transfer_tests.rs"]
mod kv_transfer_tests;
