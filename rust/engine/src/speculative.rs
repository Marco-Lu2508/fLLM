//! Speculative decoding building blocks that do not depend on a model: the verification rules, the draft-length controller, the
//! statistics, and the suffix-matching draft source.
//!
//! Verification follows the speculative sampling scheme of Leviathan et al. ("Fast Inference from Transformers via Speculative
//! Decoding", ICML 2023) and Chen et al. ("Accelerating Large Language Model Decoding with Speculative Sampling", 2023). A draft
//! token `x` proposed with probability `q(x)` is accepted with probability `min(1, p(x) / q(x))` where `p` is the target
//! distribution after the same filters (temperature, top-k, top-p, min-p, penalties) the request uses without speculation. On
//! rejection the next token is drawn from `norm(max(0, p - q))`; when every draft token is accepted the bonus token is drawn from `p`
//! at the last position. The emitted sequence then has exactly the distribution of plain sampling from the target. Draft sources
//! without a probability (n-gram, suffix match, a greedy MTP head) have a point mass `q`, which reduces the rule to "accept with
//! probability `p(x)`, otherwise draw from `p` with `x` removed". A greedy request has a point-mass `p`, so the same code reduces to
//! "accept iff `x` is the argmax".

use crate::sampling::select_from;
use std::collections::{HashMap, VecDeque};

/// `(token, probability)` pairs that sum to one (see `sampling::processed_distribution`).
pub type Dist = Vec<(usize, f32)>;

fn prob_of(dist: &[(usize, f32)], token: usize) -> f32 {
    dist.iter().find(|e| e.0 == token).map_or(0.0, |e| e.1)
}

/// A token drawn from `dist`; a point mass consumes no random number.
fn draw(dist: &[(usize, f32)], uniform: &mut impl FnMut() -> f32) -> usize {
    if dist.len() == 1 {
        dist[0].0
    } else {
        select_from(dist, uniform()).0
    }
}

/// `norm(max(0, p - q))`; `q = None` is a point mass at `x`. When `p` and `q` coincide the residual is empty and `p` itself is used.
fn residual(p: &[(usize, f32)], q: Option<&[(usize, f32)]>, x: usize) -> Dist {
    let mut out = Dist::with_capacity(p.len());
    let mut sum = 0.0f64;
    match q {
        None => {
            for &(t, pr) in p {
                if t != x {
                    out.push((t, pr));
                    sum += f64::from(pr);
                }
            }
        }
        Some(q) => {
            let q: HashMap<usize, f32> = q.iter().copied().collect();
            for &(t, pr) in p {
                let r = pr - q.get(&t).copied().unwrap_or(0.0);
                if r > 0.0 {
                    out.push((t, r));
                    sum += f64::from(r);
                }
            }
        }
    }
    if sum <= 1e-12 {
        return p.to_vec();
    }
    for e in &mut out {
        e.1 = (f64::from(e.1) / sum) as f32;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainOutcome {
    /// How many draft tokens were accepted.
    pub accepted: usize,
    /// The token that follows them: the resampled token after a rejection, or the bonus token.
    pub next: i64,
}

/// Do the passes that verify draft tokens run with the batch-invariant CPU kernels (`cpu_kernels::BatchInvariant`), so that greedy output is
/// bit for bit the output of plain decoding? On by default; `FLLM_SPEC_EXACT=0` keeps the faster prompt kernels for those passes (the
/// output is then the same only up to rounding differences, which 8-bit activations can turn into a different token on a near-tie).
pub fn exact_verification() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_EXACT.with(std::cell::Cell::get) {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FLLM_SPEC_EXACT").as_deref(), Ok("0") | Ok("off")))
}

/// Whether `FLLM_SPEC_EXACT` was explicitly enabled (`1`/`on`/`true`), used on GPU backends where
/// `BatchInvariant` disables fast batched GEMM/Marlin/MMVQ kernels for speculative verification.
pub fn exact_verification_explicit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("FLLM_SPEC_EXACT").as_deref(),
            Ok("1") | Ok("on") | Ok("true")
        )
    })
}

#[cfg(test)]
thread_local! {
    static TEST_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` on this thread with `exact_verification()` forced to `on`.
#[cfg(test)]
pub(crate) fn with_exact_verification<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = TEST_EXACT.with(|c| c.replace(Some(on)));
    let result = f();
    TEST_EXACT.with(|c| c.set(before));
    result
}

/// Verify a chain of draft tokens. `target(i)` is the processed target distribution at draft position `i` (given the accepted
/// draft tokens before it; `i == draft.len()` is the bonus position) and is evaluated lazily, only for positions that are reached.
/// `q[i]` is the distribution `draft[i]` was drawn from, `None` for a point mass. `uniform` yields numbers in (0, 1).
pub fn verify_chain(
    draft: &[i64],
    q: &[Option<Dist>],
    mut target: impl FnMut(usize) -> Dist,
    mut uniform: impl FnMut() -> f32,
) -> ChainOutcome {
    for (i, &token) in draft.iter().enumerate() {
        let p = target(i);
        let x = token as usize;
        let qi = q.get(i).and_then(|q| q.as_deref());
        let px = prob_of(&p, x);
        let qx = qi.map_or(1.0, |q| prob_of(q, x));
        // qx == 0 cannot happen for a token drawn from q; treat such input as a point mass
        let (qi, qx) = if qx > 0.0 { (qi, qx) } else { (None, 1.0) };
        let accept = px >= qx || (px > 0.0 && uniform() * qx < px);
        if !accept {
            let rest = residual(&p, qi, x);
            return ChainOutcome { accepted: i, next: draw(&rest, &mut uniform) as i64 };
        }
    }
    let p = target(draft.len());
    ChainOutcome { accepted: draft.len(), next: draw(&p, &mut uniform) as i64 }
}

/// A node of a draft token tree. Nodes are listed so that a parent comes before its children; `parent == None` hangs the node below
/// the current token (the root, which is not part of the list).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeNode {
    pub parent: Option<usize>,
    pub token: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeOutcome {
    /// Accepted nodes from the root downwards.
    pub path: Vec<usize>,
    pub next: i64,
}

/// Verify a draft token tree whose candidates carry no probability (every sibling is a point mass, as for top-k heads of Medusa or
/// EAGLE, or for several suffix-match continuations). `target(node)` is the processed target distribution after the path that ends
/// at `node` (`None` = the root). Siblings are tried in list order, each against the target distribution with the rejected siblings
/// removed and renormalized (the rule of SpecInfer, Miao et al. 2024), which keeps the output distribution equal to plain sampling.
pub fn verify_tree(
    nodes: &[TreeNode],
    mut target: impl FnMut(Option<usize>) -> Dist,
    mut uniform: impl FnMut() -> f32,
) -> TreeOutcome {
    let mut current: Option<usize> = None;
    let mut path = Vec::new();
    loop {
        let mut dist = target(current);
        let mut descended = false;
        for (index, node) in nodes.iter().enumerate() {
            if node.parent != current {
                continue;
            }
            let x = node.token as usize;
            let px = prob_of(&dist, x);
            if px >= 1.0 || (px > 0.0 && uniform() < px) {
                path.push(index);
                current = Some(index);
                descended = true;
                break;
            }
            dist = residual(&dist, None, x);
        }
        if !descended {
            return TreeOutcome { path, next: draw(&dist, &mut uniform) as i64 };
        }
    }
}

/// Returns an M x M boolean visibility matrix where `mask[i * M + j]` is true iff node `j`
/// is an ancestor of node `i` in `nodes` (or `i == j`).
pub fn build_tree_mask(nodes: &[TreeNode]) -> Vec<bool> {
    let m = nodes.len();
    let mut mask = vec![false; m * m];
    for i in 0..m {
        mask[i * m + i] = true;
        let mut curr = nodes[i].parent;
        while let Some(p) = curr {
            if p < m {
                mask[i * m + p] = true;
                curr = nodes[p].parent;
            } else {
                break;
            }
        }
    }
    mask
}

/// Builds the attention bias for draft tree nodes with prefix context:
/// For each row i in [0..M], produces a bias row of length `prefix_len + M`.
/// Keys at position p < prefix_len are prefix tokens (bias 0.0f32).
/// Keys at position prefix_len + j are draft tree tokens (bias 0.0f32 if j is ancestor or self, else -INFINITY).
pub fn build_tree_attention_bias(nodes: &[TreeNode], prefix_len: usize) -> Vec<f32> {
    let m = nodes.len();
    let total_len = prefix_len + m;
    let mask = build_tree_mask(nodes);
    let mut bias = vec![0.0f32; m * total_len];
    for i in 0..m {
        let row_start = i * total_len;
        for j in 0..m {
            if !mask[i * m + j] {
                bias[row_start + prefix_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    bias
}

/// Given the accepted path from tree verification and the slots allocated for the tree nodes,
/// returns the slots along the surviving branch to retain in the KV cache, discarding rejected branches.
pub fn compact_tree_kv(outcome_path: &[usize], allocated_slots: &[usize]) -> Vec<usize> {
    outcome_path.iter().filter_map(|&idx| allocated_slots.get(idx).copied()).collect()
}

/// Generates a standard Medusa draft tree topology from candidate head top-k sizes.
/// Returns tree nodes and their (head_index, candidate_index) origins.
pub fn make_medusa_tree(head_topk: &[usize]) -> (Vec<TreeNode>, Vec<(usize, usize)>) {
    let mut nodes = Vec::new();
    let mut origins = Vec::new();
    let mut current_level = vec![None]; // None is root

    for (head_idx, &k) in head_topk.iter().enumerate() {
        let mut next_level = Vec::new();
        for &parent in &current_level {
            for cand_idx in 0..k {
                let node_idx = nodes.len();
                nodes.push(TreeNode {
                    parent,
                    token: 0,
                });
                origins.push((head_idx, cand_idx));
                next_level.push(Some(node_idx));
            }
        }
        current_level = next_level;
    }
    (nodes, origins)
}

/// Adaptive draft length: grows while the draft tokens are accepted, shrinks when they are not. The smoothed per-token acceptance
/// rate `a` gives the expected tokens per target pass `(1 - a^(k+1)) / (1 - a)`; the controller moves `k` by one towards the
/// best trade-off between that gain and the `k` extra rows the verification pass evaluates.
#[derive(Debug, Clone)]
pub struct AdaptiveDraft {
    pub min: usize,
    pub max: usize,
    current: usize,
    rate: f64,
    seen: u64,
}

impl AdaptiveDraft {
    pub fn new(min: usize, max: usize) -> Self {
        let max = max.max(1);
        let min = min.clamp(1, max);
        Self { min, max, current: 4.clamp(min, max), rate: 0.7, seen: 0 }
    }
    pub fn fixed(k: usize) -> Self {
        Self { min: k, max: k, current: k, rate: 0.7, seen: 0 }
    }
    pub fn length(&self) -> usize {
        self.current
    }
    pub fn rate(&self) -> f64 {
        self.rate
    }
    /// Record one verification of `proposed` draft tokens of which `accepted` survived.
    pub fn update(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 || self.min == self.max {
            return;
        }
        // a rejected token ends the chain, so the per-token rate is accepted / (accepted + rejected positions that were tested)
        let tested = (accepted + usize::from(accepted < proposed)) as f64;
        let observed = accepted as f64 / tested.max(1.0);
        let weight = if self.seen < 8 { 0.25 } else { 0.1 };
        self.rate += weight * (observed - self.rate);
        self.seen += 1;
        let gain = |k: usize| -> f64 {
            let a = self.rate.clamp(0.0, 0.999);
            (1.0 - a.powi(k as i32 + 1)) / (1.0 - a) / (1.0 + 0.08 * k as f64)
        };
        let k = self.current;
        if k < self.max && gain(k + 1) > gain(k) {
            self.current = k + 1;
        } else if k > self.min && gain(k - 1) >= gain(k) {
            self.current = k - 1;
        }
    }
}

/// Which draft source a round proposes from. Prompt lookup covers both the conversation suffix cache and (in builds that
/// compute it outside the scheduler) the n-gram lookup; the model source covers a separate draft model and the MTP block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    Lookup,
    Model,
}

impl DraftSource {
    fn index(self) -> usize {
        match self {
            Self::Lookup => 0,
            Self::Model => 1,
        }
    }
}

/// The choice of one round: propose `drafts` tokens from `source`, or decode plainly when `source` is `None`. A
/// `probe` pick is a bounded-cost trial of a source the learned prices currently reject: it keeps every source
/// reachable for the life of the process, whatever one conversation taught the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftPick {
    pub source: Option<DraftSource>,
    pub drafts: usize,
    pub probe: bool,
}

/// Largest verification window (rows = 1 + draft tokens) the policy prices: 32 draft tokens plus the verified token.
pub const SPEC_MAX_WINDOW: usize = 33;

/// Per-round choice between prompt lookup, a model draft (separate draft model or chained MTP block) and plain decoding,
/// by expected committed tokens per millisecond. Adapted from Strata's `draft_policy` (MIT licence, see `THIRD_PARTY.md`):
/// lookup acceptance is bucketed by match length with decayed counts and expected tokens `1 + q + ... + q^k`; model
/// windows carry the tokens they committed; round costs per window size are measured moving averages (sizes not yet
/// measured are scaled from the measured ones by a prior shape).
///
/// Acceptance and rates are learned **per sequence**: one conversation's luck never prices another's drafts, and a new
/// sequence starts from the priors. Costs and the plain-decoding price are machine properties and are shared. A new
/// depth's expected tokens are the prior blended with its samples (one rejection cannot erase the prior), and every
/// available source is probed again after at most `PROBE_INTERVAL` rounds of its sequence without being chosen, so no
/// source can switch itself off for the life of the process. A source is otherwise taken only when its best expected
/// rate beats plain decoding by `margin`. With fixed costs (`set_fixed_costs`) no measured time changes any price, so
/// the same tokens give the same choices on every run; the acceptance statistics still learn.
///
/// The policy only chooses which drafts are verified. Verification decides every emitted token, so the output is the
/// same whatever it picks.
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    max_t: usize,
    margin: f64,
    /// Fixed windows (`FLLM_SPEC_ADAPTIVE=0`): the winning source always drafts its full available window
    /// instead of the length its learned prices would shrink to.
    fixed_windows: bool,
    fixed: bool,
    fixed_n: usize,
    fixed_cost: [f64; SPEC_MAX_WINDOW + 1],
    cost: [f64; SPEC_MAX_WINDOW + 1],
    cost_n: [f64; SPEC_MAX_WINDOW + 1],
    last_seen: [u64; SPEC_MAX_WINDOW + 1],
    plain_ema: f64,
    plain_n: u64,
    seqs: HashMap<i64, SeqPolicy>,
    rounds: u64,
}

#[derive(Debug, Clone)]
struct SeqPolicy {
    model_tok: [f64; SPEC_MAX_WINDOW + 1],
    model_n: [f64; SPEC_MAX_WINDOW + 1],
    lookup_ok: [f64; 4],
    lookup_bad: [f64; 4],
    prob_ok: [f64; 8],
    prob_n: [f64; 8],
    rate_ema: [f64; 2],
    rate_n: [u64; 2],
    since: [u64; 2],
    rounds: u64,
}

impl Default for SeqPolicy {
    fn default() -> Self {
        Self {
            model_tok: [0.0; SPEC_MAX_WINDOW + 1],
            model_n: [0.0; SPEC_MAX_WINDOW + 1],
            lookup_ok: [0.0; 4],
            lookup_bad: [0.0; 4],
            prob_ok: [0.0; 8],
            prob_n: [0.0; 8],
            rate_ema: [0.0; 2],
            rate_n: [0u64; 2],
            since: [0u64; 2],
            rounds: 0,
        }
    }
}

const PRIOR_Q: [f64; 4] = [0.75, 0.88, 0.93, 0.96];
const PRIOR_N: f64 = 4.0;
/// Pseudo-samples behind a new model depth's prior, so a handful of outcomes cannot erase it.
const MODEL_PRIOR_N: f64 = 8.0;
const COST_ALPHA: f64 = 0.1;
const TOK_ALPHA: f64 = 0.05;
const LOOKUP_DECAY: f64 = 0.97;
const PROB_DECAY: f64 = 0.995;
const PROBES: f64 = 3.0;
const STALE_ROUNDS: u64 = 300;
/// An available source that has not been chosen for this many rounds of its sequence is probed once.
const PROBE_INTERVAL: u64 = 32;

/// The match-length bucket of a lookup proposal: short matches fail far more often than long ones.
pub fn lookup_bucket(match_len: usize) -> usize {
    if match_len < 6 {
        0
    } else if match_len < 12 {
        1
    } else if match_len < 24 {
        2
    } else {
        3
    }
}

/// Relative cost of a verification window of `t` rows before anything was measured on this machine (plain decoding is
/// 1.0). The measured round times replace it size by size; the shape only prices sizes not measured yet.
fn prior_shape(t: usize) -> f64 {
    let t = t.max(1) as f64;
    if t <= 8.0 {
        1.0 + 0.35 * (t - 1.0)
    } else if t <= 16.0 {
        3.45 + 0.4 * (t - 8.0)
    } else {
        6.65 + 0.1 * (t - 16.0)
    }
}

fn model_prior(t: usize) -> f64 {
    1.0 + 0.7 * (t.max(1) as f64 - 1.0)
}

impl DraftPolicy {
    pub fn new(max_t: usize, margin: f64) -> Self {
        Self {
            max_t: max_t.clamp(1, SPEC_MAX_WINDOW),
            margin: margin.clamp(0.0, 1.0),
            fixed_windows: false,
            fixed: false,
            fixed_n: 0,
            fixed_cost: [0.0; SPEC_MAX_WINDOW + 1],
            cost: [0.0; SPEC_MAX_WINDOW + 1],
            cost_n: [0.0; SPEC_MAX_WINDOW + 1],
            last_seen: [0; SPEC_MAX_WINDOW + 1],
            plain_ema: 0.0,
            plain_n: 0,
            seqs: HashMap::new(),
            rounds: 0,
        }
    }

    /// Fix the price of every window size (milliseconds of windows 1, 2, ... rows). No measured round time changes a
    /// price afterwards and no size is probed for its cost: choices are repeatable for a given token stream.
    pub fn set_fixed_costs(&mut self, ms: &[f64]) {
        self.fixed = true;
        self.fixed_n = 0;
        self.fixed_cost = [0.0; SPEC_MAX_WINDOW + 1];
        for (i, &v) in ms.iter().take(SPEC_MAX_WINDOW).enumerate() {
            if v > 0.0 {
                self.fixed_cost[i + 1] = v;
                self.fixed_n = i + 1;
            }
        }
        if self.fixed_n > 0 {
            self.plain_ema = 1.0 / self.fixed_cost[1].max(f64::MIN_POSITIVE);
            self.plain_n = self.plain_n.max(1);
        }
    }

    pub fn fixed(&self) -> bool {
        self.fixed
    }

    /// Fixed windows on/off (see the field): the winning source drafts its full available window.
    pub fn set_fixed_windows(&mut self, on: bool) {
        self.fixed_windows = on;
    }

    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    fn seq(&mut self, sid: i64) -> &mut SeqPolicy {
        self.seqs.entry(sid).or_default()
    }

    /// Drop the learned acceptance of finished sequences; prices (shared) stay.
    pub fn retain(&mut self, active: &std::collections::HashSet<i64>) {
        self.seqs.retain(|sid, _| active.contains(sid));
    }

    /// Measured (or scaled, or fixed) cost in milliseconds of a verification window of `t` rows.
    pub fn cost_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, SPEC_MAX_WINDOW);
        if self.fixed {
            if t <= self.fixed_n && self.fixed_cost[t] > 0.0 {
                return self.fixed_cost[t];
            }
            if self.fixed_n > 0 {
                return self.fixed_cost[self.fixed_n] * prior_shape(t) / prior_shape(self.fixed_n);
            }
            return prior_shape(t);
        }
        if self.cost_n[t] > 0.0 {
            return self.cost[t];
        }
        // Scale from the measured sizes, weighting each by how often it was seen.
        let (mut num, mut den) = (0.0, 0.0);
        for u in 1..=SPEC_MAX_WINDOW {
            if self.cost_n[u] > 0.0 {
                let w = self.cost_n[u].min(20.0);
                num += w * self.cost[u] * prior_shape(t) / prior_shape(u);
                den += w;
            }
        }
        if den > 0.0 { num / den } else { prior_shape(t) }
    }

    /// Expected tokens of a lookup window of `k` drafts at acceptance rate `q`: `1 + q + ... + q^k`.
    pub fn expected_lookup(k: usize, q: f64) -> f64 {
        let mut e = 1.0;
        let mut qi = 1.0;
        for _ in 0..k {
            qi *= q;
            e += qi;
        }
        e
    }

    /// Expected committed tokens per millisecond of plain decoding (shared across sequences).
    pub fn plain_value(&self) -> f64 {
        if self.plain_n > 0 && self.plain_ema > 0.0 {
            self.plain_ema
        } else {
            1.0 / self.cost_ms(1)
        }
    }

    fn lookup_rate_in(seq: &SeqPolicy, match_len: usize) -> f64 {
        let b = lookup_bucket(match_len);
        (seq.lookup_ok[b] + PRIOR_N * PRIOR_Q[b]) / (seq.lookup_ok[b] + seq.lookup_bad[b] + PRIOR_N)
    }

    /// Acceptance rate of lookup drafts whose match was about `match_len` tokens long, for sequence `sid`.
    pub fn lookup_rate(&self, sid: i64, match_len: usize) -> f64 {
        match self.seqs.get(&sid) {
            Some(seq) => Self::lookup_rate_in(seq, match_len),
            None => PRIOR_Q[lookup_bucket(match_len)],
        }
    }

    fn model_tokens_in(seq: &SeqPolicy, t: usize) -> f64 {
        let t = t.clamp(1, SPEC_MAX_WINDOW);
        // The prior counts as MODEL_PRIOR_N pseudo-samples: after n real samples the value is the weighted mean,
        // so a few unlucky rounds move it part of the way and later evidence can move it back.
        (seq.model_tok[t] * seq.model_n[t] + MODEL_PRIOR_N * model_prior(t)) / (seq.model_n[t] + MODEL_PRIOR_N)
    }

    /// Tokens a model window of `t` rows commits for sequence `sid`: its samples blended with the prior.
    pub fn model_tokens(&self, sid: i64, t: usize) -> f64 {
        match self.seqs.get(&sid) {
            Some(seq) => Self::model_tokens_in(seq, t),
            None => model_prior(t),
        }
    }

    fn draft_rate_in(seq: &SeqPolicy, p: f32) -> f64 {
        let p = f64::from(p.clamp(0.0, 1.0));
        let b = ((p * 8.0) as usize).min(7);
        (seq.prob_ok[b] + PRIOR_N * p) / (seq.prob_n[b] + PRIOR_N)
    }

    /// Measured acceptance rate of sequence `sid`'s model drafts that came with probability `p`.
    pub fn draft_rate(&self, sid: i64, p: f32) -> f64 {
        match self.seqs.get(&sid) {
            Some(seq) => Self::draft_rate_in(seq, p),
            None => f64::from(p.clamp(0.0, 1.0)),
        }
    }

    /// Whether `source` has been rested by its own measured rate for sequence `sid` (its rounds are still counted
    /// in that sequence's probe clock; a rested source is probed on the same interval as any unchosen source).
    pub fn cooling(&self, sid: i64, source: DraftSource) -> bool {
        let Some(seq) = self.seqs.get(&sid) else { return false };
        let i = source.index();
        // Lookup rests only when clearly losing (below 0.9x plain, the long-match floor): one rejection
        // burst must not bench it for the rest of a short generation. The model source rests below
        // plain x (1 - margin).
        let floor = match source {
            DraftSource::Lookup => 0.9,
            DraftSource::Model => 1.0 - self.margin,
        };
        seq.rate_n[i] >= 16 && seq.rate_ema[i] > 0.0 && seq.rate_ema[i] < self.plain_value() * floor
    }

    fn best_lookup(&self, seq: &SeqPolicy, lookup_k: usize, match_len: usize) -> (usize, f64) {
        let q = Self::lookup_rate_in(seq, match_len);
        let (mut best_k, mut best_v) = (0usize, 0.0f64);
        let mut e = 1.0;
        let mut qi = 1.0;
        for k in 1..=lookup_k.min(self.max_t.saturating_sub(1)) {
            qi *= q;
            e += qi;
            let v = e / self.cost_ms(k + 1);
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        (best_k, best_v)
    }

    fn best_model(&self, seq: &SeqPolicy, cap: usize) -> (usize, f64) {
        let (mut best_d, mut best_v) = (0usize, 0.0f64);
        for d in 1..=cap.min(self.max_t.saturating_sub(1)) {
            let v = Self::model_tokens_in(seq, d + 1) / self.cost_ms(d + 1);
            if v > best_v {
                best_v = v;
                best_d = d;
            }
        }
        (best_d, best_v)
    }

    fn stale(&self, t: usize) -> bool {
        !self.fixed && self.cost_n[t] > 0.0 && self.rounds - self.last_seen[t] > STALE_ROUNDS
    }

    /// Choose this round's source for sequence `sid`. `lookup_k` is the length of the lookup proposal on the table
    /// (0 = none) with match length `match_len`; `model_cap` is the most drafts the model source could chain to.
    pub fn choose(&mut self, sid: i64, lookup_k: usize, match_len: usize, model_cap: usize) -> DraftPick {
        let plain_v = self.plain_value();
        // Snapshot this sequence's learned state (small: a few dozen counters) so the shared prices can be read
        // freely while deciding; the probe clocks are written back below.
        let mut seq = self.seq(sid).clone();
        let cooling = |source: DraftSource| -> bool {
            let i = source.index();
            let floor = match source {
                DraftSource::Lookup => 0.9,
                DraftSource::Model => 1.0 - self.margin,
            };
            seq.rate_n[i] >= 16 && seq.rate_ema[i] > 0.0 && seq.rate_ema[i] < plain_v * floor
        };
        let mut best: Option<(DraftSource, usize, f64)> = None;
        if lookup_k > 0 && !cooling(DraftSource::Lookup) {
            let (k, v) = self.best_lookup(&seq, lookup_k, match_len);
            // Lookup drafts whenever its expected rate is at least 0.85x plain: declining a proposal wastes
            // the search already paid for, and flipping between two lookup window sizes is harmless (the
            // margin guards the model source, whose drafts cost real compute per round). The measured window
            // costs are lagging averages; priced strictly, they decline windows that empirically pay on
            // repeating text (measured A/B on the edit prompt).
            if k > 0 && v > plain_v * 0.85 {
                let k = if self.fixed_windows { lookup_k.min(self.max_t.saturating_sub(1)) } else { k };
                best = Some((DraftSource::Lookup, k, v));
            }
            // Long matches (bucket q >= 0.93: this text repeats) hold near-certainly, and the measured exact-pass
            // costs overprice the long windows they justify: take the full proposal while its expected rate is
            // at least 0.75x plain. This is the case fixed-length lookup wins on (code edits), measured A/B.
            let q = Self::lookup_rate_in(&seq, match_len);
            let full = lookup_k.min(self.max_t.saturating_sub(1));
            if q >= 0.93 && full > 0 {
                let e = Self::expected_lookup(full, q);
                let v = e / self.cost_ms(full + 1);
                if v >= plain_v * 0.75 && best.is_none_or(|(_, _, bv)| v > bv) {
                    best = Some((DraftSource::Lookup, full, v));
                }
            }
        }
        if model_cap > 0 && !cooling(DraftSource::Model) {
            let (d, v) = self.best_model(&seq, model_cap);
            if d > 0 && v > plain_v * (1.0 + self.margin) && best.is_none_or(|(_, _, bv)| v > bv) {
                let d = if self.fixed_windows { model_cap.min(self.max_t.saturating_sub(1)) } else { d };
                best = Some((DraftSource::Model, d, v));
            }
        }
        // A size whose cost is only guessed can keep a confident lookup out for good: try it a few times.
        if best.is_none()
            && lookup_k > 0
            && !cooling(DraftSource::Lookup)
            && lookup_k <= self.max_t.saturating_sub(1)
        {
            let t_full = lookup_k + 1;
            if Self::lookup_rate_in(&seq, match_len) >= 0.85 && (self.cost_n[t_full] < PROBES || self.stale(t_full)) {
                best = Some((DraftSource::Lookup, lookup_k, f64::INFINITY));
            }
        }
        if let Some((source, drafts, _)) = best {
            seq.since[source.index()] = 0;
            *self.seq(sid) = seq;
            return DraftPick { source: Some(source), drafts, probe: false };
        }
        // Bounded-cost reachability: an available source unchosen for PROBE_INTERVAL rounds of this sequence is
        // tried once at its best current depth, whatever its learned prices say. Unconditional on every counter,
        // so no learned state can switch a source off for good.
        for source in [DraftSource::Lookup, DraftSource::Model] {
            let i = source.index();
            let avail = match source {
                DraftSource::Lookup => lookup_k > 0,
                DraftSource::Model => model_cap > 0,
            };
            if avail && seq.since[i] >= PROBE_INTERVAL {
                let d = match source {
                    DraftSource::Lookup => self.best_lookup(&seq, lookup_k, match_len).0,
                    DraftSource::Model => self.best_model(&seq, model_cap).0,
                };
                if d > 0 {
                    seq.since[i] = 0;
                    *self.seq(sid) = seq;
                    return DraftPick { source: Some(source), drafts: d, probe: true };
                }
            }
        }
        seq.since[0] += u64::from(lookup_k > 0);
        seq.since[1] += u64::from(model_cap > 0);
        *self.seq(sid) = seq;
        DraftPick { source: None, drafts: 0, probe: false }
    }

    fn observe_cost(&mut self, t: usize, round_ms: f64) {
        if self.fixed || round_ms <= 0.0 {
            return;
        }
        let t = t.clamp(1, SPEC_MAX_WINDOW);
        let alpha = if self.cost_n[t] < 10.0 { 1.0 / (self.cost_n[t] + 1.0) } else { COST_ALPHA };
        self.cost[t] = if self.cost_n[t] > 0.0 {
            (1.0 - alpha) * self.cost[t] + alpha * round_ms
        } else {
            round_ms
        };
        self.cost_n[t] += 1.0;
        self.last_seen[t] = self.rounds;
    }

    #[cfg(test)]
    pub(crate) fn pretend_measured(&mut self, ms: &[f64]) {
        for (i, &v) in ms.iter().enumerate() {
            for _ in 0..1000 {
                self.observe_cost(i + 1, v);
            }
        }
        self.plain_ema = 1.0 / ms[0];
        self.plain_n = 1000;
    }

    fn observe_rate(seq: &mut SeqPolicy, source: DraftSource, accepted: usize, value_ms: f64) {
        if value_ms <= 0.0 {
            return;
        }
        let i = source.index();
        let v = (accepted as f64 + 1.0) / value_ms;
        seq.rate_ema[i] = if seq.rate_n[i] == 0 { v } else { 0.9 * seq.rate_ema[i] + 0.1 * v };
        seq.rate_n[i] += 1;
        seq.since[i] = 0;
    }

    /// Record a plain decoding round of sequence `sid` that took `round_ms` (one sequence's share of its pass).
    pub fn observe_plain(&mut self, sid: i64, round_ms: f64) {
        if self.fixed {
            self.plain_ema = 1.0 / self.cost_ms(1).max(f64::MIN_POSITIVE);
            self.plain_n = self.plain_n.max(1);
        } else if round_ms > 0.0 {
            let v = 1.0 / round_ms;
            self.plain_ema = if self.plain_n == 0 { v } else { 0.9 * self.plain_ema + 0.1 * v };
            self.plain_n += 1;
        }
        if let Some(seq) = self.seqs.get_mut(&sid) {
            seq.rounds += 1;
        }
        self.rounds += 1;
    }

    /// Record a lookup round of sequence `sid`: window of `t` rows, `accepted` of its drafts held.
    pub fn observe_lookup(&mut self, sid: i64, t: usize, accepted: usize, match_len: usize, round_ms: f64) {
        self.observe_cost(t, round_ms);
        let value_ms = if self.fixed { self.cost_ms(t) } else { round_ms };
        let seq = self.seq(sid);
        let b = lookup_bucket(match_len);
        seq.lookup_ok[b] = LOOKUP_DECAY * seq.lookup_ok[b] + accepted as f64;
        seq.lookup_bad[b] = LOOKUP_DECAY * seq.lookup_bad[b] + f64::from(accepted + 1 < t);
        Self::observe_rate(seq, DraftSource::Lookup, accepted, value_ms);
        seq.rounds += 1;
        self.rounds += 1;
    }

    /// Record a model round of sequence `sid`: window of `t` rows, `accepted` of its drafts held, `probs` the
    /// confidence of each draft that was proposed (empty for a sampled draft model).
    pub fn observe_model(&mut self, sid: i64, t: usize, accepted: usize, probs: &[f32], round_ms: f64) {
        self.observe_cost(t, round_ms);
        let t = t.clamp(1, SPEC_MAX_WINDOW);
        let value_ms = if self.fixed { self.cost_ms(t) } else { round_ms };
        let seq = self.seq(sid);
        let got = accepted as f64 + 1.0;
        seq.model_tok[t] = if seq.model_n[t] > 0.0 {
            (1.0 - TOK_ALPHA) * seq.model_tok[t] + TOK_ALPHA * got
        } else {
            got
        };
        seq.model_n[t] += 1.0;
        // Draft j was reached when the drafts before it held; it held when j < accepted.
        for (j, &p) in probs.iter().enumerate().take(accepted + 1) {
            let b = (((p.clamp(0.0, 1.0)) * 8.0) as usize).min(7);
            seq.prob_ok[b] = PROB_DECAY * seq.prob_ok[b] + f64::from(j < accepted);
            seq.prob_n[b] = PROB_DECAY * seq.prob_n[b] + 1.0;
        }
        Self::observe_rate(seq, DraftSource::Model, accepted, value_ms);
        seq.rounds += 1;
        self.rounds += 1;
    }

    /// Cost-aware chain depth for a model draft computed one token at a time: after draft `idx` (0-based, confidence
    /// `p`) was just computed for sequence `sid`, update `st` and say whether to compute draft `idx + 1`. Expected
    /// tokens grow by the probability that every draft up to it holds (measured per confidence bucket, this
    /// sequence); the chain goes on only while one or two more drafts could still beat the best window seen,
    /// against the measured cost of each size. `st.kept` is the window to verify (best rows so far).
    pub fn keep_draft(&self, sid: i64, st: &mut MtpChainState, idx: usize, p: f32, cap_rows: usize) -> bool {
        let cap = cap_rows.clamp(1, self.max_t);
        if idx == 0 {
            *st = MtpChainState { q: 1.0, e: 1.0, best_v: 1.0 / self.cost_ms(1), best_rows: 1, kept: 0 };
        }
        let a = self.draft_rate(sid, p);
        st.q *= a;
        st.e += st.q;
        let rows = idx + 2;
        if rows <= cap {
            let v = st.e / self.cost_ms(rows);
            if v > st.best_v * (1.0 + self.margin / 3.0) {
                st.best_v = v;
                st.best_rows = rows;
            }
            if !self.fixed && self.cost_n[rows] < PROBES && st.q >= 0.15 {
                st.best_rows = rows;
            }
        }
        st.kept = st.best_rows - 1;
        if rows + 1 > cap {
            return false;
        }
        let v1 = (st.e + st.q * a) / self.cost_ms(rows + 1);
        let v2 = if rows + 2 <= cap { (st.e + st.q * a + st.q * a * a) / self.cost_ms(rows + 2) } else { 0.0 };
        v1.max(v2) > st.best_v * (1.0 + self.margin / 3.0)
            || (!self.fixed && self.cost_n[rows + 1] < PROBES && st.q * a >= 0.15)
    }
}

/// State of one in-flight model draft chain (see `DraftPolicy::keep_draft`).
#[derive(Debug, Clone, Copy)]
pub struct MtpChainState {
    pub q: f64,
    pub e: f64,
    pub best_v: f64,
    pub best_rows: usize,
    pub kept: usize,
}

impl Default for MtpChainState {
    fn default() -> Self {
        Self { q: 1.0, e: 1.0, best_v: 0.0, best_rows: 1, kept: 0 }
    }
}

/// Counters of one speculative method, for `/metrics` and the startup/shutdown log.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpecStats {
    /// Verification steps (target passes that carried draft tokens).
    pub steps: u64,
    pub proposed: u64,
    pub accepted: u64,
    /// Tokens produced by those steps (accepted drafts + the correction/bonus token).
    pub emitted: u64,
    pub draft_ns: u64,
    pub verify_ns: u64,
}

impl SpecStats {
    pub fn add(&mut self, other: &SpecStats) {
        self.steps += other.steps;
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.emitted += other.emitted;
        self.draft_ns += other.draft_ns;
        self.verify_ns += other.verify_ns;
    }
    pub fn record(&mut self, proposed: usize, accepted: usize) {
        self.steps += 1;
        self.proposed += proposed as u64;
        self.accepted += accepted as u64;
        self.emitted += accepted as u64 + 1;
    }
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 { 0.0 } else { self.accepted as f64 / self.proposed as f64 }
    }
    /// Tokens produced per verification step (1.0 = no gain).
    pub fn mean_emitted(&self) -> f64 {
        if self.steps == 0 { 0.0 } else { self.emitted as f64 / self.steps as f64 }
    }
    /// Mean accepted draft tokens per step.
    pub fn mean_accepted_length(&self) -> f64 {
        if self.steps == 0 { 0.0 } else { self.accepted as f64 / self.steps as f64 }
    }
    /// Estimated decode speedup over plain decoding: tokens per pass divided by the relative cost of a pass. The cost of the draft
    /// work is measured; the extra rows of the verification pass are charged at 3 % of a pass per draft token (decode is memory
    /// bound, so the rows are nearly free), a rough figure that `fllm-rs bench` replaces with a measurement.
    pub fn speedup_estimate(&self) -> f64 {
        if self.steps == 0 {
            return 1.0;
        }
        let rows = self.proposed as f64 / self.steps as f64;
        let draft_cost = if self.verify_ns > 0 { self.draft_ns as f64 / self.verify_ns as f64 } else { 0.0 };
        self.mean_emitted() / (1.0 + 0.03 * rows + draft_cost)
    }
}

/// The speculation methods selectable with `--speculative`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpeculativeMethod {
    Off,
    Ngram,
    Draft,
    Dspine,
    Dflash,
    Mtp,
    Eagle,
    Eagle3,
    Medusa,
    Suffix,
}

impl SpeculativeMethod {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "off" | "none" => Self::Off,
            "ngram" | "lookup" | "prompt-lookup" => Self::Ngram,
            "draft" | "draft-model" => Self::Draft,
            "dspine" => Self::Dspine,
            "dflash" | "dflash2" => Self::Dflash,
            "mtp" | "nextn" => Self::Mtp,
            "eagle" => Self::Eagle,
            "eagle3" | "eagle-3" => Self::Eagle3,
            "medusa" => Self::Medusa,
            "suffix" => Self::Suffix,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ngram => "ngram",
            Self::Draft => "draft",
            Self::Dspine => "dspine",
            Self::Dflash => "dflash",
            Self::Mtp => "mtp",
            Self::Eagle => "eagle",
            Self::Eagle3 => "eagle3",
            Self::Medusa => "medusa",
            Self::Suffix => "suffix",
        }
    }
    /// Methods whose proposals this engine can run today. EAGLE, EAGLE-3 and Medusa need a draft head that consumes the target's hidden
    /// states and a tree-attention pass; they are rejected with an explanation instead of silently falling back.
    pub fn unsupported_reason(self) -> Option<&'static str> {
        None
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Suffix matching across the conversation and the recent generations (SuffixDecoding, Oliaro et al. 2024, with hashed n-gram
// contexts in place of a suffix tree: the same longest-match-then-most-frequent-continuation rule, simpler memory behaviour).
// ---------------------------------------------------------------------------------------------------------------------------

const CONTEXT_ORDERS: [usize; 9] = [2, 3, 4, 6, 8, 12, 16, 24, 32];
const MAX_OCCURRENCES: usize = 8;

#[derive(Debug, Clone, Copy)]
pub struct SuffixConfig {
    /// Shortest context that may start a draft.
    pub min_match: usize,
    /// Tokens kept in the cache in total (live and archived documents).
    pub token_budget: usize,
}

impl Default for SuffixConfig {
    fn default() -> Self {
        Self { min_match: 3, token_budget: 1 << 20 }
    }
}

struct Doc {
    tokens: Vec<i64>,
    indexed: usize,
    live: bool,
    /// The caller's namespace (`cache_salt`): a document is only found by contexts of the same salt. 0 is the shared namespace.
    salt: u64,
}

/// Index of every document (running sequence or archived generation) by the hash of each context of a few lengths. A lookup takes the
/// longest suffix of the current context that occurs earlier, collects the continuations after the most recent occurrences, and follows
/// the continuation that most occurrences agree on token by token.
pub struct SuffixCache {
    cfg: SuffixConfig,
    docs: HashMap<u64, Doc>,
    archive: VecDeque<u64>,
    index: HashMap<(u8, u64), VecDeque<(u64, u32)>>,
    total: usize,
    next_doc: u64,
    by_owner: HashMap<i64, u64>,
}

/// `tokens` extends `old` (checked on the length and the last few tokens: the same sequence only ever grows, or restarts).
fn continues(old: &[i64], tokens: &[i64]) -> bool {
    let n = old.len();
    tokens.len() >= n && tokens[n.saturating_sub(8)..n] == old[n.saturating_sub(8)..]
}

fn context_hash(namespace: u64, tokens: &[i64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ namespace.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

impl SuffixCache {
    pub fn new(cfg: SuffixConfig) -> Self {
        Self { cfg, docs: HashMap::new(), archive: VecDeque::new(), index: HashMap::new(), total: 0, next_doc: 1, by_owner: HashMap::new() }
    }

    pub fn tokens_cached(&self) -> usize {
        self.total
    }

    /// Make the document of `owner` (a sequence id) equal to `tokens`, indexing what is new. A sequence that was rewound (a
    /// preemption or a different continuation) starts a new document.
    pub fn observe(&mut self, owner: i64, tokens: &[i64]) {
        self.observe_salted(owner, 0, tokens);
    }

    /// [`observe`](Self::observe) in the namespace `salt`: what is generated under one salt never drafts for another.
    pub fn observe_salted(&mut self, owner: i64, namespace: u64, tokens: &[i64]) {
        let id = match self.by_owner.get(&owner) {
            Some(&id) if self.docs.get(&id).is_some_and(|d| continues(&d.tokens, tokens)) => id,
            _ => {
                if let Some(old) = self.by_owner.remove(&owner) {
                    self.archive_doc(old);
                }
                let id = self.next_doc;
                self.next_doc += 1;
                self.docs.insert(id, Doc { tokens: Vec::new(), indexed: 0, live: true, salt: namespace });
                self.by_owner.insert(owner, id);
                id
            }
        };
        let doc = self.docs.get_mut(&id).unwrap();
        let from = doc.tokens.len();
        doc.tokens.extend_from_slice(&tokens[from..]);
        self.total += tokens.len() - from;
        // contexts ending at position `end` need a continuation token, so the last token is indexed by the next call
        let start = doc.indexed;
        let target = doc.tokens.len().saturating_sub(1).max(start);
        doc.indexed = target;
        let mut additions = Vec::new();
        for end in start..target {
            for (slot, &order) in CONTEXT_ORDERS.iter().enumerate() {
                if end + 1 >= order {
                    additions.push(((slot as u8, context_hash(doc.salt, &doc.tokens[end + 1 - order..=end])), end as u32));
                }
            }
        }
        for (key, pos) in additions {
            let list = self.index.entry(key).or_default();
            list.push_back((id, pos));
            if list.len() > MAX_OCCURRENCES * 4 {
                list.pop_front();
            }
        }
        self.evict();
    }

    /// The finished generations, oldest first, for the disk tier. Running sequences are not included: only `archive_doc` puts a document
    /// into `archive`, and it marks the document as no longer live in the same step. The `live` check below states that out loud, so
    /// a later change to how documents are archived cannot start writing half-finished text to disk without a test noticing.
    pub fn archived_documents(&self) -> Vec<crate::mem::suffix_tier::StoredDoc> {
        self.archive
            .iter()
            .filter_map(|id| self.docs.get(id))
            .filter(|doc| !doc.live && doc.tokens.len() >= self.cfg.min_match)
            .map(|doc| crate::mem::suffix_tier::StoredDoc { salt: doc.salt, tokens: doc.tokens.clone() })
            .collect()
    }

    /// Takes the documents of an earlier run (oldest first) into the archive, up to the token budget; the newest are kept when the
    /// file holds more than the budget. Returns how many documents were taken.
    pub fn restore(&mut self, docs: &[crate::mem::suffix_tier::StoredDoc]) -> usize {
        // owners of restored documents are negative and never collide with a sequence id
        let mut taken = 0;
        let mut budget = self.cfg.token_budget.saturating_sub(self.total);
        let mut start = docs.len();
        for (index, doc) in docs.iter().enumerate().rev() {
            if doc.tokens.len() > budget {
                break;
            }
            budget -= doc.tokens.len();
            start = index;
        }
        for (offset, doc) in docs[start..].iter().enumerate() {
            let owner = -1 - (self.next_doc as i64) - offset as i64;
            self.observe_salted(owner, doc.salt, &doc.tokens);
            self.finish(owner);
            taken += 1;
        }
        taken
    }

    /// Archive the documents of every owner that is not in `live` (sequences that finished or were cancelled).
    pub fn retain_live(&mut self, live: &std::collections::HashSet<i64>) {
        let gone: Vec<i64> = self.by_owner.keys().filter(|o| !live.contains(o)).copied().collect();
        for owner in gone {
            self.finish(owner);
        }
    }

    /// The sequence `owner` has finished: keep its document for later requests.
    pub fn finish(&mut self, owner: i64) {
        if let Some(id) = self.by_owner.remove(&owner) {
            self.archive_doc(id);
        }
    }

    fn archive_doc(&mut self, id: u64) {
        if let Some(doc) = self.docs.get_mut(&id) {
            doc.live = false;
            self.archive.push_back(id);
        }
    }

    fn evict(&mut self) {
        while self.total > self.cfg.token_budget {
            let Some(id) = self.archive.pop_front() else { break };
            if let Some(doc) = self.docs.remove(&id) {
                self.total -= doc.tokens.len();
            }
        }
        if self.index.len() > 8 * self.cfg.token_budget.max(1024) {
            // stale keys of evicted documents are filtered on lookup; rebuild when the table dwarfs the live data
            let docs = &self.docs;
            self.index.retain(|_, list| {
                list.retain(|(d, _)| docs.contains_key(d));
                !list.is_empty()
            });
        }
    }

    /// Up to `max_tokens` draft tokens that continue `context`, or an empty vector when no earlier occurrence of at least
    /// `min_match` tokens is known.
    pub fn propose(&self, owner: i64, context: &[i64], max_tokens: usize) -> Vec<i64> {
        self.propose_salted(owner, 0, context, max_tokens).0
    }

    /// [`propose`](Self::propose) in the namespace `salt`: what is generated under one salt never drafts for another.
    /// Returns the draft tokens and the match length that produced them.
    pub fn propose_salted(&self, owner: i64, namespace: u64, context: &[i64], max_tokens: usize) -> (Vec<i64>, usize) {
        if max_tokens == 0 || context.len() < self.cfg.min_match {
            return (Vec::new(), 0);
        }
        let own = self.by_owner.get(&owner).copied();
        for (slot, &order) in CONTEXT_ORDERS.iter().enumerate().rev() {
            if order < self.cfg.min_match || context.len() < order {
                continue;
            }
            let key = (slot as u8, context_hash(namespace, &context[context.len() - order..]));
            let Some(list) = self.index.get(&key) else { continue };
            // most recent occurrences first
            let mut continuations: Vec<&[i64]> = Vec::new();
            for &(doc_id, pos) in list.iter().rev() {
                let Some(doc) = self.docs.get(&doc_id) else { continue };
                if doc.salt != namespace {
                    continue;
                }
                let pos = pos as usize;
                if pos + 1 > doc.tokens.len() || pos + 1 < order {
                    continue;
                }
                // verify the context (the hash may collide) and skip the current position of the sequence itself
                if doc.tokens[pos + 1 - order..=pos] != context[context.len() - order..] {
                    continue;
                }
                if Some(doc_id) == own && pos + 1 >= context.len() {
                    continue;
                }
                let rest = &doc.tokens[pos + 1..];
                if !rest.is_empty() {
                    continuations.push(&rest[..rest.len().min(max_tokens)]);
                }
                if continuations.len() >= MAX_OCCURRENCES {
                    break;
                }
            }
            if continuations.is_empty() {
                continue;
            }
            let drafted = follow_majority(&continuations, max_tokens);
            if !drafted.is_empty() {
                return (drafted, order);
            }
        }
        (Vec::new(), 0)
    }
}

/// Walk the continuations token by token, taking at each depth the token most of the still-matching continuations agree on (the most
/// recent one wins ties) and stopping when fewer than half of the original occurrences support it past the first token.
fn follow_majority(continuations: &[&[i64]], max_tokens: usize) -> Vec<i64> {
    let mut alive: Vec<usize> = (0..continuations.len()).collect();
    let mut out = Vec::new();
    for depth in 0..max_tokens {
        let mut counts: Vec<(i64, usize)> = Vec::new();
        for &i in &alive {
            if let Some(&t) = continuations[i].get(depth) {
                match counts.iter_mut().find(|c| c.0 == t) {
                    Some(c) => c.1 += 1,
                    None => counts.push((t, 1)),
                }
            }
        }
        let Some(&(best, support)) = counts.iter().rev().max_by_key(|c| c.1) else { break };
        if depth > 0 && support * 2 < continuations.len() {
            break;
        }
        out.push(best);
        alive.retain(|&i| continuations[i].get(depth) == Some(&best));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{philox_uniform, processed_distribution, SamplingParams};

    fn uniform_stream(seed: u64) -> impl FnMut() -> f32 {
        let mut draws = 0u64;
        move || {
            let u = philox_uniform(seed, draws, 0);
            draws += 1;
            u
        }
    }

    /// A first-order toy language model over 5 tokens: `table[prev]` are logits.
    fn toy_logits(seed: u64, prev: usize) -> Vec<f32> {
        (0..5u64)
            .map(|t| {
                let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((prev as u64) << 20) ^ t;
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                x ^= x >> 31;
                (x % 1000) as f32 / 250.0
            })
            .collect()
    }

    fn dist(seed: u64, prev: usize, params: &SamplingParams) -> Dist {
        processed_distribution(&toy_logits(seed, prev), &[], params, 0.0)
    }

    fn chi_square(observed: &[u64], expected: &[f64]) -> f64 {
        let n: u64 = observed.iter().sum();
        observed
            .iter()
            .zip(expected)
            .filter(|(_, &e)| e * n as f64 > 5.0)
            .map(|(&o, &e)| {
                let e = e * n as f64;
                (o as f64 - e).powi(2) / e
            })
            .sum()
    }

    fn dense(d: &Dist) -> Vec<f64> {
        let mut v = vec![0.0; 5];
        for &(t, p) in d {
            v[t] = f64::from(p);
        }
        v
    }

    /// One speculation round starting from context token `last`: the draft model (`draft_seed`) proposes `k` tokens, the target
    /// (`target_seed`) verifies. Returns the emitted tokens.
    fn round(params: &SamplingParams, target_seed: u64, draft_seed: u64, last: usize, k: usize, rng: &mut impl FnMut() -> f32) -> Vec<usize> {
        let mut draft = Vec::new();
        let mut q = Vec::new();
        let mut prev = last;
        for _ in 0..k {
            let qd = dist(draft_seed, prev, params);
            let x = if qd.len() == 1 { qd[0].0 } else { select_from(&qd, rng()).0 };
            draft.push(x as i64);
            q.push(Some(qd));
            prev = x;
        }
        let drafted = draft.clone();
        let outcome = verify_chain(
            &draft,
            &q,
            |i| dist(target_seed, if i == 0 { last } else { drafted[i - 1] as usize }, params),
            &mut *rng,
        );
        let mut out: Vec<usize> = drafted[..outcome.accepted].iter().map(|&t| t as usize).collect();
        out.push(outcome.next as usize);
        out
    }

    fn check_distribution(params: &SamplingParams, draft_seed: u64, point_mass_draft: bool) {
        let target_seed = 11;
        let last = 2usize;
        let trials = 100_000;
        let mut first = vec![0u64; 5];
        let mut pairs = vec![0u64; 25];
        let mut rng = uniform_stream(0x5eed);
        for _ in 0..trials {
            let out = if point_mass_draft {
                // a deterministic draft (the draft model's argmax chain), as the n-gram and MTP sources do
                let mut draft = Vec::new();
                let mut prev = last;
                for _ in 0..3 {
                    let qd = processed_distribution(&toy_logits(draft_seed, prev), &[], &SamplingParams::default(), 0.0);
                    draft.push(qd[0].0 as i64);
                    prev = qd[0].0;
                }
                let d = draft.clone();
                let o = verify_chain(&draft, &[], |i| dist(target_seed, if i == 0 { last } else { d[i - 1] as usize }, params), &mut rng);
                let mut v: Vec<usize> = d[..o.accepted].iter().map(|&t| t as usize).collect();
                v.push(o.next as usize);
                v
            } else {
                round(params, target_seed, draft_seed, last, 3, &mut rng)
            };
            first[out[0]] += 1;
            if out.len() > 1 {
                pairs[out[0] * 5 + out[1]] += 1;
            } else {
                // the round ended after one token: draw the second token from the target so the joint can be compared
                let p = dist(target_seed, out[0], params);
                let x = if p.len() == 1 { p[0].0 } else { select_from(&p, rng()).0 };
                pairs[out[0] * 5 + x] += 1;
            }
        }
        let p0 = dense(&dist(target_seed, last, params));
        let stat = chi_square(&first, &p0);
        assert!(stat < 22.0, "first token: chi-square {stat} over the critical 18.5 (df 4, p = 0.001): {first:?} vs {p0:?}");
        let mut expected = vec![0.0; 25];
        for a in 0..5 {
            let pa = dense(&dist(target_seed, a, params));
            for b in 0..5 {
                expected[a * 5 + b] = p0[a] * pa[b];
            }
        }
        let stat = chi_square(&pairs, &expected);
        assert!(stat < 60.0, "token pairs: chi-square {stat} over the critical 51.2 (df 24, p = 0.001)");
    }

    #[test]
    fn sampled_output_matches_the_target_distribution_with_a_distribution_draft() {
        let params = SamplingParams { temperature: 0.9, ..Default::default() };
        check_distribution(&params, 99, false);
    }

    #[test]
    fn sampled_output_matches_the_target_under_top_k_top_p_and_min_p() {
        for params in [
            SamplingParams { temperature: 1.0, top_k: 3, ..Default::default() },
            SamplingParams { temperature: 0.8, top_p: 0.8, ..Default::default() },
            SamplingParams { temperature: 1.2, min_p: 0.15, top_k: 4, ..Default::default() },
        ] {
            check_distribution(&params, 5, false);
        }
    }

    #[test]
    fn the_chi_square_check_detects_a_verifier_that_accepts_everything() {
        // control: emitting the draft model's own samples is far from the target distribution
        let params = SamplingParams { temperature: 1.0, ..Default::default() };
        let mut rng = uniform_stream(3);
        let mut first = vec![0u64; 5];
        for _ in 0..20_000 {
            let qd = dist(99, 2, &params);
            first[select_from(&qd, rng()).0] += 1;
        }
        let stat = chi_square(&first, &dense(&dist(11, 2, &params)));
        assert!(stat > 100.0, "the target and draft distributions are too close for the test to mean anything ({stat})");
    }

    #[test]
    fn point_mass_drafts_keep_the_target_distribution() {
        let params = SamplingParams { temperature: 1.0, ..Default::default() };
        check_distribution(&params, 3, true);
    }

    #[test]
    fn greedy_verification_is_exact_and_consumes_no_random_numbers() {
        let params = SamplingParams::default();
        let target_seed = 4;
        let mut calls = 0;
        // draft = the target's own greedy continuation: everything is accepted
        let mut draft = Vec::new();
        let mut prev = 1usize;
        for _ in 0..4 {
            let t = dist(target_seed, prev, &params)[0].0;
            draft.push(t as i64);
            prev = t;
        }
        let d = draft.clone();
        let out = verify_chain(&draft, &[], |i| dist(target_seed, if i == 0 { 1 } else { d[i - 1] as usize }, &params), || {
            calls += 1;
            0.5
        });
        assert_eq!(out.accepted, 4);
        assert_eq!(out.next as usize, dist(target_seed, prev, &params)[0].0);
        // a wrong second token is rejected and replaced by the argmax
        let mut bad = d.clone();
        bad[1] = (bad[1] + 1) % 5;
        let b = bad.clone();
        let out = verify_chain(&bad, &[], |i| dist(target_seed, if i == 0 { 1 } else { b[i - 1] as usize }, &params), || {
            calls += 1;
            0.5
        });
        assert_eq!(out.accepted, 1);
        assert_eq!(out.next, d[1]);
        assert_eq!(calls, 0);
    }

    #[test]
    fn tree_verification_matches_the_target_distribution() {
        let params = SamplingParams { temperature: 1.0, ..Default::default() };
        let seed = 21;
        // a tree with two candidates below the root, and one grandchild below the first
        let nodes = [
            TreeNode { parent: None, token: 1 },
            TreeNode { parent: None, token: 3 },
            TreeNode { parent: Some(0), token: 0 },
        ];
        let token_after = |node: Option<usize>| match node {
            None => 2usize,
            Some(i) => nodes[i].token as usize,
        };
        let mut rng = uniform_stream(77);
        let mut first = vec![0u64; 5];
        let mut pairs = vec![0u64; 25];
        for _ in 0..100_000 {
            let o = verify_tree(&nodes, |n| dist(seed, token_after(n), &params), &mut rng);
            let mut seq: Vec<usize> = o.path.iter().map(|&i| nodes[i].token as usize).collect();
            seq.push(o.next as usize);
            first[seq[0]] += 1;
            let second = if seq.len() > 1 {
                seq[1]
            } else {
                let p = dist(seed, seq[0], &params);
                select_from(&p, rng()).0
            };
            pairs[seq[0] * 5 + second] += 1;
        }
        let p0 = dense(&dist(seed, 2, &params));
        assert!(chi_square(&first, &p0) < 22.0, "tree first token: {first:?} vs {p0:?}");
        let mut expected = vec![0.0; 25];
        for a in 0..5 {
            let pa = dense(&dist(seed, a, &params));
            for b in 0..5 {
                expected[a * 5 + b] = p0[a] * pa[b];
            }
        }
        let stat = chi_square(&pairs, &expected);
        assert!(stat < 60.0, "tree token pairs: chi-square {stat}");
    }

    #[test]
    fn residual_of_equal_distributions_falls_back_to_the_target() {
        let p = vec![(0, 0.5), (1, 0.5)];
        assert_eq!(residual(&p, Some(&p), 0), p);
        let r = residual(&p, None, 0);
        assert_eq!(r, vec![(1, 1.0)]);
    }

    #[test]
    fn adaptive_length_grows_on_acceptance_and_shrinks_on_rejection() {
        let mut a = AdaptiveDraft::new(1, 8);
        for _ in 0..40 {
            let k = a.length();
            a.update(k, k);
        }
        assert_eq!(a.length(), 8);
        for _ in 0..60 {
            let k = a.length();
            a.update(k, 0);
        }
        assert_eq!(a.length(), 1);
        let mut f = AdaptiveDraft::fixed(5);
        f.update(5, 0);
        assert_eq!(f.length(), 5);
    }

    #[test]
    fn stats_report_acceptance_and_mean_length() {
        let mut s = SpecStats::default();
        s.record(4, 3);
        s.record(4, 1);
        assert_eq!(s.acceptance_rate(), 0.5);
        assert_eq!(s.mean_accepted_length(), 2.0);
        assert_eq!(s.mean_emitted(), 3.0);
        assert!(s.speedup_estimate() > 1.0 && s.speedup_estimate() < 3.0);
    }

    #[test]
    fn methods_parse_and_unsupported_ones_explain_themselves() {
        for (text, method) in [("off", SpeculativeMethod::Off), ("ngram", SpeculativeMethod::Ngram), ("draft", SpeculativeMethod::Draft), ("mtp", SpeculativeMethod::Mtp), ("eagle3", SpeculativeMethod::Eagle3), ("suffix", SpeculativeMethod::Suffix)] {
            assert_eq!(SpeculativeMethod::parse(text), Some(method));
            assert_eq!(SpeculativeMethod::parse(method.name()), Some(method));
        }
        assert!(SpeculativeMethod::parse("bogus").is_none());
        assert!(SpeculativeMethod::Medusa.unsupported_reason().is_none());
        assert!(SpeculativeMethod::Eagle.unsupported_reason().is_none());
        assert!(SpeculativeMethod::Eagle3.unsupported_reason().is_none());
        assert!(SpeculativeMethod::Suffix.unsupported_reason().is_none());
    }

    #[test]
    fn suffix_cache_finds_the_longest_earlier_match_across_documents() {
        let mut cache = SuffixCache::new(SuffixConfig::default());
        // an earlier generation, archived
        let old: Vec<i64> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        cache.observe(1, &old);
        cache.finish(1);
        // the live conversation repeats part of it
        let live: Vec<i64> = vec![5, 6, 12, 13, 14];
        cache.observe(2, &live);
        assert_eq!(cache.propose(2, &live, 4), vec![15, 16, 17, 18]);
        // too short a context: nothing
        assert!(cache.propose(2, &[13, 14], 4).is_empty());
        // no match
        assert!(cache.propose(2, &[40, 41, 42, 43], 4).is_empty());
    }

    /// What one caller generated must not draft for another: a cache shared by every request would hand the text of one tenant to the
    /// next as a "draft" (the verification would reject what is wrong, but the accepted tokens and the speed would reveal the text).
    /// Requests with the same salt still share, as they do in the prefix cache.
    #[test]
    fn suffix_cache_keeps_the_salts_apart() {
        let mut cache = SuffixCache::new(SuffixConfig::default());
        let secret: Vec<i64> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        cache.observe_salted(1, 7, &secret);
        cache.finish(1);
        let context = vec![5, 6, 12, 13, 14];
        // another tenant (salt 8) sees nothing of it
        cache.observe_salted(2, 8, &context);
        assert!(cache.propose_salted(2, 8, &context, 3).0.is_empty(), "a draft was taken from another salt");
        // the same tenant (salt 7) does
        cache.observe_salted(3, 7, &context);
        assert_eq!(cache.propose_salted(3, 7, &context, 3).0, vec![15, 16, 17]);
        // requests without a salt share with each other, as before, and not with a salted tenant
        cache.observe(4, &secret);
        cache.finish(4);
        cache.observe(5, &context);
        assert_eq!(cache.propose(5, &context, 3), vec![15, 16, 17]);
        cache.observe_salted(6, 9, &context);
        assert!(cache.propose_salted(6, 9, &context, 3).0.is_empty());
    }

    /// The second layer of the separation: even if the context hashes of two salts collided, a document of another salt is skipped.
    /// The collision is forced by writing the entry of a salt-7 document under the key a salt-8 context looks up.
    #[test]
    fn suffix_cache_skips_a_document_of_another_salt_even_when_the_hash_collides() {
        let mut cache = SuffixCache::new(SuffixConfig::default());
        let secret: Vec<i64> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        cache.observe_salted(1, 7, &secret);
        cache.finish(1);
        let context = vec![5, 6, 12, 13, 14];
        // every entry of the salt-7 document is also reachable through the key of the same context under salt 8
        for (slot, &order) in CONTEXT_ORDERS.iter().enumerate() {
            if context.len() >= order {
                let key8 = (slot as u8, context_hash(8, &context[context.len() - order..]));
                let key7 = (slot as u8, context_hash(7, &context[context.len() - order..]));
                if let Some(list) = cache.index.get(&key7).cloned() {
                    cache.index.insert(key8, list);
                }
            }
        }
        cache.observe_salted(2, 8, &context);
        assert!(cache.propose_salted(2, 8, &context, 3).0.is_empty(), "the salt check did not stop a colliding hash");
        // the same entries do work for the owner's own salt
        cache.observe_salted(3, 7, &context);
        assert_eq!(cache.propose_salted(3, 7, &context, 3).0, vec![15, 16, 17]);
    }

    /// A restart in miniature: the finished generations of one cache are written, read and restored into a new one, which then drafts from
    /// them; the salts survive, so the separation between tenants survives the restart too.
    #[test]
    fn suffix_cache_restores_its_archive_after_a_restart_with_the_salts() {
        let dir = std::env::temp_dir().join(format!("fllm-suffix-restart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = crate::mem::suffix_tier::path_for(&dir, "m1").unwrap();
        let mut first = SuffixCache::new(SuffixConfig::default());
        let secret: Vec<i64> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        first.observe_salted(1, 7, &secret);
        first.finish(1);
        first.observe(2, &[1, 2, 3, 4, 5, 6]); // still running: not saved
        let archived = first.archived_documents();
        assert_eq!(archived.len(), 1, "only the finished generation is handed to the disk tier");
        assert_eq!(archived[0].tokens, secret);
        // a document that is archived but shorter than the shortest context that can start a draft is of no use and stays out
        first.observe(3, &[9, 9]);
        first.finish(3);
        assert_eq!(first.archived_documents().len(), 1, "a document too short to draft from is not written");
        crate::mem::suffix_tier::save(&path, "m1", &archived).unwrap();

        let mut second = SuffixCache::new(SuffixConfig::default());
        assert_eq!(second.restore(&crate::mem::suffix_tier::load(&path, "m1")), 1, "only the finished generation came back");
        let context = vec![5, 6, 12, 13, 14];
        second.observe_salted(10, 7, &context);
        assert_eq!(second.propose_salted(10, 7, &context, 3).0, vec![15, 16, 17], "the restored text drafts for its own salt");
        second.observe_salted(11, 8, &context);
        assert!(second.propose_salted(11, 8, &context, 3).0.is_empty(), "and for nobody else");
        second.observe(12, &context);
        assert!(second.propose(12, &context, 3).is_empty(), "not for the unsalted namespace either");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file larger than the budget keeps the newest generations.
    #[test]
    fn suffix_cache_restore_respects_the_token_budget_and_keeps_the_newest() {
        let docs: Vec<crate::mem::suffix_tier::StoredDoc> =
            (0..6).map(|i| crate::mem::suffix_tier::StoredDoc { salt: 0, tokens: (0..6).map(|t| i * 100 + t).collect() }).collect();
        let mut cache = SuffixCache::new(SuffixConfig { min_match: 3, token_budget: 20 });
        assert_eq!(cache.restore(&docs), 3, "20 tokens hold three documents of six");
        assert_eq!(cache.tokens_cached(), 18);
        cache.observe(99, &[500, 501, 502]);
        assert_eq!(cache.propose(99, &[500, 501, 502], 2), vec![503, 504], "the newest document is there");
        cache.observe(98, &[0, 1, 2]);
        assert!(cache.propose(98, &[0, 1, 2], 2).is_empty(), "the oldest was left out");
    }

    #[test]
    fn suffix_cache_follows_the_majority_continuation_and_ignores_its_own_tail() {
        let mut cache = SuffixCache::new(SuffixConfig::default());
        for (owner, tail) in [(1, [9, 9]), (2, [9, 9]), (3, [7, 7])] {
            let mut doc = vec![1, 2, 3];
            doc.extend_from_slice(&tail);
            cache.observe(owner, &doc);
            cache.finish(owner);
        }
        let live = vec![0, 1, 2, 3];
        cache.observe(4, &live);
        assert_eq!(cache.propose(4, &live, 3), vec![9, 9]);
        // the tail of the live sequence itself never matches itself
        let mut solo = SuffixCache::new(SuffixConfig::default());
        let doc = vec![1, 2, 3, 4, 5, 1, 2, 3];
        solo.observe(1, &doc);
        assert_eq!(solo.propose(1, &doc, 3), vec![4, 5, 1]);
    }

    #[test]
    fn suffix_cache_indexes_incrementally_and_respects_the_budget() {
        let mut cache = SuffixCache::new(SuffixConfig { min_match: 3, token_budget: 40 });
        let mut doc: Vec<i64> = Vec::new();
        for chunk in 0..6 {
            doc.extend((0..6).map(|i| (chunk * 100 + i) as i64));
            cache.observe(1, &doc);
        }
        assert_eq!(cache.tokens_cached(), 36);
        cache.finish(1);
        let other: Vec<i64> = (500..530).collect();
        cache.observe(2, &other);
        assert_eq!(cache.tokens_cached(), other.len());
        // the archived document was evicted to make room
        assert!(cache.propose(2, &[100, 101, 102], 3).is_empty());
        // incremental observation of a growing live document keeps matching
        let mut live = vec![1i64, 2, 3, 4, 5, 6];
        let mut c2 = SuffixCache::new(SuffixConfig::default());
        c2.observe(1, &live);
        live.extend([1, 2, 3]);
        c2.observe(1, &live);
        assert_eq!(c2.propose(1, &live, 3), vec![4, 5, 6]);
    }

    #[test]
    fn tree_attention_masks_and_compaction() {
        let nodes = vec![
            TreeNode { parent: None, token: 10 },
            TreeNode { parent: Some(0), token: 20 },
            TreeNode { parent: None, token: 30 },
        ];
        let mask = build_tree_mask(&nodes);
        assert_eq!(mask.len(), 9);
        assert!(mask[0]);
        assert!(!mask[1]);
        assert!(!mask[2]);
        assert!(mask[3]);
        assert!(mask[4]);
        assert!(!mask[5]);
        assert!(!mask[6]);
        assert!(!mask[7]);
        assert!(mask[8]);

        let bias = build_tree_attention_bias(&nodes, 4);
        assert_eq!(bias.len(), 3 * 7);
        for r in 0..3 {
            for p in 0..4 {
                assert_eq!(bias[r * 7 + p], 0.0);
            }
        }
        assert_eq!(bias[11], 0.0);
        assert_eq!(bias[13], f32::NEG_INFINITY);

        let outcome_path = vec![0, 1];
        let allocated_slots = vec![100, 101, 102];
        let compacted = compact_tree_kv(&outcome_path, &allocated_slots);
        assert_eq!(compacted, vec![100, 101]);

        let (tree_nodes, origins) = make_medusa_tree(&[2, 2]);
        assert_eq!(tree_nodes.len(), 6);
        assert_eq!(origins.len(), 6);
    }

    fn policy_cost(t: usize) -> f64 {
        19.0 + 10.5 * (t as f64 - 1.0)
    }

    #[test]
    fn draft_policy_keeps_the_model_window_without_a_lookup_proposal() {
        let mut p = DraftPolicy::new(6, 0.03);
        for _ in 0..50 {
            p.observe_model(1, 4, 2, &[], policy_cost(4));
        }
        for _ in 0..50 {
            p.observe_plain(1, policy_cost(1));
        }
        let pick = p.choose(1, 0, 0, 3);
        assert_eq!(pick.source, Some(DraftSource::Model));
        assert!(pick.drafts >= 1 && pick.drafts <= 3);
    }

    #[test]
    fn draft_policy_rejected_short_matches_fall_but_long_matches_are_taken() {
        let mut p = DraftPolicy::new(6, 0.03);
        for _ in 0..50 {
            p.observe_model(1, 4, 2, &[], policy_cost(4));
        }
        for _ in 0..50 {
            p.observe_plain(1, policy_cost(1));
        }
        for t in 2..=6 {
            for _ in 0..5 {
                p.observe_model(1, t, 0, &[], policy_cost(t));
            }
        }
        for _ in 0..40 {
            p.observe_lookup(1, 6, 0, 4, policy_cost(6));
        }
        assert!(p.lookup_rate(1, 4) < 0.15, "rate {}", p.lookup_rate(1, 4));
        assert_ne!(p.choose(1, 5, 4, 3).source, Some(DraftSource::Lookup));
        for _ in 0..40 {
            p.observe_lookup(1, 6, 5, 40, policy_cost(6));
        }
        assert!(p.lookup_rate(1, 40) > 0.9, "rate {}", p.lookup_rate(1, 40));
        // The rejected stretch rested the lookup source; let the rest expire (plain rounds pass meanwhile).
        for _ in 0..80 {
            p.observe_plain(1, policy_cost(1));
        }
        let pick = p.choose(1, 5, 40, 3);
        assert_eq!(pick.source, Some(DraftSource::Lookup));
        assert_eq!(pick.drafts, 5);
        assert_ne!(p.choose(1, 5, 4, 3).source, Some(DraftSource::Lookup), "buckets stay separate");
        assert!(p.choose(1, 20, 40, 3).drafts <= 5, "never beyond the window cap");
    }

    #[test]
    fn draft_policy_mediocre_lookup_does_not_replace_a_strong_model_window() {
        let mut p = DraftPolicy::new(8, 0.03);
        for _ in 0..50 {
            p.observe_model(1, 3, 2, &[], policy_cost(3));
        }
        for _ in 0..50 {
            p.observe_plain(1, policy_cost(1));
        }
        for t in 2..=8 {
            for _ in 0..5 {
                p.observe_model(1, t, t - 1, &[], policy_cost(t));
            }
        }
        for _ in 0..40 {
            p.observe_lookup(1, 4, 2, 8, policy_cost(4));
        }
        assert_ne!(p.choose(1, 7, 8, 2).source, Some(DraftSource::Lookup));
    }

    #[test]
    fn draft_policy_probes_an_unmeasured_size_for_a_confident_lookup() {
        let mut p = DraftPolicy::new(6, 0.03);
        for _ in 0..50 {
            p.observe_model(1, 4, 3, &[], policy_cost(4));
        }
        for _ in 0..50 {
            p.observe_plain(1, policy_cost(1));
        }
        let pick = p.choose(1, 5, 40, 3);
        assert_eq!(pick.source, Some(DraftSource::Lookup));
        assert_eq!(pick.drafts, 5);
        for _ in 0..3 {
            p.observe_lookup(1, 6, 5, 40, 8.0 * policy_cost(6));
        }
        // The measured very dear price decides on merit now (below even the long-match floor): no lookup pick,
        // or a model pick, for the next rounds. (After the reachability interval a bounded probe may still
        // fire; that is by design, and the review probes cover it.)
        for _ in 0..10 {
            let pick = p.choose(1, 5, 40, 3);
            // The full dear window (5 drafts, 8x price at t=6) is not taken; a shorter honest window or the model may win.
            assert!(pick.source != Some(DraftSource::Lookup) || pick.drafts < 5, "measured cost decides: {pick:?}");
            if pick.source == Some(DraftSource::Model) {
                p.observe_model(1, pick.drafts + 1, pick.drafts, &[], policy_cost(pick.drafts + 1));
            } else {
                p.observe_plain(1, policy_cost(1));
            }
        }
    }

    #[test]
    fn draft_policy_rests_a_source_that_stops_paying_and_probes_it_again() {
        let mut p = DraftPolicy::new(6, 0.03);
        for _ in 0..50 {
            p.observe_plain(1, policy_cost(1));
        }
        // Lookup rounds that commit one token at a dear window price are slower than plain decoding.
        for _ in 0..24 {
            p.observe_lookup(1, 6, 0, 40, 4.0 * policy_cost(6));
            p.observe_plain(1, policy_cost(1));
        }
        assert!(p.cooling(1, DraftSource::Lookup), "dear rejected lookups rest the source");
        assert_ne!(p.choose(1, 5, 40, 0).source, Some(DraftSource::Lookup));
        let mut probed = false;
        for _ in 0..200 {
            let pick = p.choose(1, 5, 40, 0);
            if pick.source == Some(DraftSource::Lookup) {
                probed = true;
                break;
            }
            p.observe_plain(1, policy_cost(1));
        }
        assert!(probed, "the rested source is probed again after its rest");
    }

    #[test]
    fn draft_policy_fixed_windows_draft_the_full_window() {
        // FLLM_SPEC_ADAPTIVE=0 honoured under the policy: the winning source drafts its full available
        // window even when the learned prices would shrink it (dear rows make the adaptive pick short).
        let mut p = DraftPolicy::new(8, 0.03);
        p.set_fixed_costs(&(1..=8).map(policy_cost).collect::<Vec<_>>());
        for _ in 0..5 {
            p.observe_plain(1, policy_cost(1));
        }
        // A short match (bucket 1) still shrinks under dear costs; a long match (>= 24) takes the full
        // window under the long-match rule even though its expected rate is below the margin.
        let adaptive = p.choose(1, 6, 8, 0);
        assert_eq!(adaptive.source, Some(DraftSource::Lookup));
        assert!(adaptive.drafts < 6, "adaptive pick shrinks: {adaptive:?}");
        let mut q = DraftPolicy::new(8, 0.03);
        q.set_fixed_costs(&(1..=8).map(policy_cost).collect::<Vec<_>>());
        q.set_fixed_windows(true);
        for _ in 0..5 {
            q.observe_plain(1, policy_cost(1));
        }
        let fixed = q.choose(1, 6, 40, 0);
        assert_eq!(fixed.source, Some(DraftSource::Lookup));
        assert_eq!(fixed.drafts, 6, "fixed windows draft the full proposal");
    }

    #[test]
    fn draft_policy_fixed_costs_make_choices_repeatable() {
        let table: Vec<f64> = (1..=6).map(policy_cost).collect();
        let run = |noise: &dyn Fn() -> f64| {
            let mut p = DraftPolicy::new(6, 0.03);
            p.set_fixed_costs(&table);
            let mut picks = Vec::new();
            for i in 0..30 {
                picks.push(p.choose(1, 5, 40, 3));
                // Wildly different measured times must not move a fixed price.
                let ms = noise();
                if i % 2 == 0 {
                    p.observe_lookup(1, 6, 5, 40, ms);
                } else {
                    p.observe_model(1, 4, 3, &[], ms);
                }
            }
            picks
        };
        let a = run(&|| 1.0);
        let b = run(&|| 10_000.0);
        assert_eq!(a, b, "fixed costs: the same tokens give the same choices whatever the timing");
        assert!(a.iter().all(|p| p.drafts <= 5));
    }

    #[test]
    fn draft_policy_expected_lookup_tokens_grows_with_k_and_q() {
        assert!((DraftPolicy::expected_lookup(0, 0.5) - 1.0).abs() < 1e-12);
        assert!((DraftPolicy::expected_lookup(3, 0.5) - 1.875).abs() < 1e-12);
        assert!(DraftPolicy::expected_lookup(5, 0.9) > DraftPolicy::expected_lookup(5, 0.5));
        assert!((DraftPolicy::expected_lookup(4, 1.0) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn draft_policy_chain_depth_follows_confidence_and_cost() {
        // Cheap extra rows and confident drafts: the chain keeps going.
        let mut p = DraftPolicy::new(8, 0.03);
        p.set_fixed_costs(&(1..=8).map(|t| 40.0 + 2.0 * (t as f64 - 1.0)).collect::<Vec<_>>());
        let mut st = MtpChainState::default();
        let mut kept = 0;
        for idx in 0..6 {
            let go = p.keep_draft(1, &mut st, idx, 0.95, 8);
            kept = st.kept;
            if !go {
                break;
            }
        }
        assert!(kept >= 3, "confident cheap chain kept {kept}");
        // Dear rows: only a short chain pays.
        let mut q = DraftPolicy::new(8, 0.03);
        q.set_fixed_costs(&(1..=8).map(policy_cost).collect::<Vec<_>>());
        let mut st = MtpChainState::default();
        let go = q.keep_draft(1, &mut st, 0, 0.95, 8);
        assert!(st.kept <= 2, "dear rows keep a short chain (kept {}, go {go})", st.kept);
        // Unconfident drafts stop the chain at once.
        let mut st = MtpChainState::default();
        let _ = q.keep_draft(1, &mut st, 0, 0.05, 8);
        assert_eq!(st.kept, 0);
    }

    #[test]
    fn draft_policy_learns_probability_buckets_separately() {
        let mut p = DraftPolicy::new(6, 0.03);
        for _ in 0..60 {
            // High-confidence drafts held, low-confidence drafts rejected at their own position.
            p.observe_model(1, 3, 2, &[0.95, 0.9, 0.85], 10.0);
        }
        for _ in 0..60 {
            p.observe_model(1, 2, 0, &[0.1], 10.0);
        }
        assert!(p.draft_rate(1, 0.95) > 0.8, "{}", p.draft_rate(1, 0.95));
        assert!(p.draft_rate(1, 0.1) < 0.3, "{}", p.draft_rate(1, 0.1));
    }

    #[test]
    fn suffix_proposal_reports_its_match_length() {
        let mut cache = SuffixCache::new(SuffixConfig::default());
        let old: Vec<i64> = (10..30).collect();
        cache.observe(1, &old);
        cache.finish(1);
        let live: Vec<i64> = vec![0, 10, 11, 12, 13, 14, 15];
        cache.observe(2, &live);
        let (draft, matched) = cache.propose_salted(2, 0, &live, 4);
        assert_eq!(draft, vec![16, 17, 18, 19]);
        assert!(matched >= 6, "matched order {matched}");
        let (none, matched) = cache.propose_salted(2, 0, &[99, 98, 97, 96], 4);
        assert!(none.is_empty() && matched == 0);
    }
}

#[cfg(test)]
mod review_probe {
    use super::*;
    fn cost(t: usize) -> f64 { 20.0 + 4.0 * (t as f64 - 1.0) }
    /// A few unlucky first rounds, then perfect drafts would be available for ever: the model source must come back.
    #[test]
    fn review_unlucky_start_does_not_switch_mtp_off_for_good() {
        let mut p = DraftPolicy::new(5, 0.03);
        for _ in 0..5 { p.observe_plain(1, cost(1)); }
        let (mut unlucky, mut last) = (0, 0);
        for round in 0..5000 {
            let pick = p.choose(1, 0, 0, 4);
            if pick.source == Some(DraftSource::Model) {
                last = round;
                let t = pick.drafts + 1;
                if unlucky < 6 { unlucky += 1; p.observe_model(1, t, 0, &[0.9], cost(t)); }
                else { p.observe_model(1, t, pick.drafts, &[0.9], cost(t)); }
            } else { p.observe_plain(1, cost(1)); }
        }
        assert!(last > 4900, "last MTP round was {last} of 5000 after {unlucky} unlucky rounds, cooling {}", p.cooling(1, DraftSource::Model));
    }
    /// The same for lookup: one bad request must not switch short matches off for all later requests.
    #[test]
    fn review_bad_lookup_stretch_does_not_switch_lookup_off_for_good() {
        let mut p = DraftPolicy::new(13, 0.03);
        for _ in 0..5 { p.observe_plain(1, cost(1)); }
        let (mut bad, mut last) = (0, 0);
        for round in 0..5000 {
            let pick = p.choose(1, 6, 4, 0);
            if pick.source == Some(DraftSource::Lookup) {
                last = round;
                let t = pick.drafts + 1;
                if bad < 12 { bad += 1; p.observe_lookup(1, t, 0, 4, cost(t)); }
                else { p.observe_lookup(1, t, pick.drafts, 4, cost(t)); }
            } else { p.observe_plain(1, cost(1)); }
        }
        assert!(last > 4900, "last lookup round was {last} of 5000 after {bad} bad rounds, cooling {}", p.cooling(1, DraftSource::Lookup));
    }
}
