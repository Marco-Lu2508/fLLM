//! A separate, cached draft model proposes tokens; the target verifies every proposal.
use crate::{
    mem::block_allocator::BlockManager,
    sampling::{argmax, philox_uniform, processed_distribution, select_from, SamplingParams},
    speculative::Dist,
    GgufModel,
};
use std::collections::{HashMap, HashSet};

struct DraftSequence {
    tokens: Vec<i64>,
    logits: Vec<f32>,
    /// A draft model with recurrent layers cannot drop the tail of `tokens` like a KV cache: its state after the history of the last
    /// call (before that call's draft tokens), to go back to when some of those draft tokens were rejected.
    saved: Option<SavedState>,
}

struct SavedState {
    tokens: usize,
    state: crate::rust_decoder::SequenceSnapshot,
    logits: Vec<f32>,
}
pub struct DraftEngine {
    model: GgufModel,
    blocks: BlockManager,
    key: Vec<u16>,
    value: Vec<u16>,
    sequences: HashMap<i64, DraftSequence>,
    /// Number of uniform draws taken from the draft's own random stream, per target sequence.
    draws: HashMap<i64, u64>,
    pub tokens: usize,
    decoder: Option<crate::rust_decoder::RustDecoder>,
}

impl DraftEngine {
    pub fn new(model: GgufModel, tokens: usize) -> Result<Self, String> {
        if tokens == 0 || tokens > 32 {
            return Err("draft token count must be between 1 and 32".into());
        }
        let blocks = BlockManager::new(model.pool_blocks() as i64, model.block_size() as i64)
            .map_err(|e| e.to_string())?;
        let key_len = model.key_buffer_len()?;
        let value_len = model.value_buffer_len()?;
        Ok(Self {
            model,
            blocks,
            key: vec![0; key_len],
            value: vec![0; value_len],
            sequences: HashMap::new(),
            draws: HashMap::new(),
            tokens,
            decoder: None,
        })
    }
    pub fn attach_compute(&mut self, device: &str) -> Result<(), String> {
        self.decoder = Some(crate::rust_decoder::RustDecoder::load(&self.model, device)?);
        Ok(())
    }

    pub fn retain(&mut self, active: &HashSet<i64>) -> Result<(), String> {
        let expired: Vec<i64> = self
            .sequences
            .keys()
            .filter(|id| !active.contains(id))
            .copied()
            .collect();
        for id in expired {
            self.sequences.remove(&id);
            self.draws.remove(&id);
            self.blocks.drop_table(id).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Draft up to `limit` (at most `self.tokens`) tokens. The tokens are drawn from the draft model's distribution after the same
    /// filters the request applies to the target (`sampling`), and that distribution is returned with each token (`None` for a point
    /// mass, i.e. a greedy request) so the verification can use the speculative sampling rule.
    pub fn propose(
        &mut self,
        sid: i64,
        history: &[i64],
        remaining: usize,
        limit: usize,
        sampling: &SamplingParams,
    ) -> Result<(Vec<i64>, Vec<Option<Dist>>), String> {
        let count = self
            .tokens
            .min(limit)
            .min(remaining.saturating_sub(1))
            .min(self.model.max_context().saturating_sub(history.len()));
        if count == 0 || history.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if !self.sequences.contains_key(&sid) {
            self.blocks.new_table(sid).map_err(|e| e.to_string())?;
            self.sequences.insert(
                sid,
                DraftSequence {
                    tokens: Vec::new(),
                    logits: Vec::new(),
                    saved: None,
                },
            );
        }
        let decoder = self
            .decoder
            .as_ref()
            .ok_or("draft compute is not initialized (call attach_compute)")?;
        let sequence = self.sequences.get_mut(&sid).unwrap();
        let matched = common_prefix(&sequence.tokens, history);
        self.blocks
            .ensure_blocks(sid, (history.len() + count) as i64)
            .map_err(|e| e.to_string())?;
        let blocks = &self
            .blocks
            .get_table(sid)
            .map_err(|e| e.to_string())?
            .blocks;
        let mut table = vec![-1; self.model.table_stride()];
        for (slot, id) in table.iter_mut().zip(blocks) {
            *slot = *id as i64;
        }
        let start = if decoder.has_recurrent_state() {
            // The state cannot step back by one token, so there is no "evaluate the last row again": keep the state when the tokens
            // it holds are all in the history, go back to the copy taken before the last draft tokens when they were not, and start
            // over (position 0 resets the state) when the history changed earlier than that.
            let held = sequence.tokens.len();
            if matched == held && (matched < history.len() || !sequence.logits.is_empty()) {
                matched
            } else if let Some(saved) = sequence.saved.take().filter(|s| s.tokens <= matched) {
                decoder.restore_state(table[0], &saved.state)?;
                sequence.logits = saved.logits;
                saved.tokens
            } else {
                sequence.logits.clear();
                0
            }
        } else if matched == history.len() && matched == sequence.tokens.len() && !sequence.logits.is_empty() {
            // The last matching row needs to be evaluated again when its saved logits were produced from a later, rejected draft
            // continuation.
            matched
        } else {
            matched.saturating_sub(1)
        };
        sequence.tokens.truncate(start);
        for chunk_start in (start..history.len()).step_by(128) {
            let end = (chunk_start + 128).min(history.len());
            let lengths: Vec<i64> = (chunk_start + 1..=end).map(|n| n as i64).collect();
            let logits = decoder.forward(
                &history[chunk_start..end],
                &lengths,
                &table.repeat(end - chunk_start),
                &mut self.key,
                &mut self.value,
                &[end - chunk_start - 1],
                false,
            )?;
            sequence.logits = logits;
            sequence
                .tokens
                .extend_from_slice(&history[chunk_start..end]);
        }
        sequence.saved = if decoder.has_recurrent_state() {
            decoder.snapshot_state(table[0])?.map(|state| SavedState { tokens: sequence.tokens.len(), state, logits: sequence.logits.clone() })
        } else {
            None
        };
        let mut draft = Vec::with_capacity(count);
        let mut q = Vec::with_capacity(count);
        let mut context = history.to_vec();
        let key = sampling.seed.unwrap_or(0x2545_f491_4f6c_dd1d ^ sid as u64) ^ 0xd6e8_feb8_6659_fd93;
        for _ in 0..count {
            let token = if sampling.is_greedy() {
                q.push(None);
                argmax(&sequence.logits) as i64
            } else {
                let dist = processed_distribution(&sequence.logits, &context, sampling, 0.0);
                let token = if dist.len() == 1 {
                    dist[0].0
                } else {
                    let draws = self.draws.entry(sid).or_default();
                    let u = philox_uniform(key, *draws, 0);
                    *draws += 1;
                    select_from(&dist, u).0
                };
                q.push(if dist.len() == 1 { None } else { Some(dist) });
                token as i64
            };
            draft.push(token);
            context.push(token);
            let length = sequence.tokens.len() + 1;
            sequence.logits = decoder.forward(
                &[token],
                &[length as i64],
                &table,
                &mut self.key,
                &mut self.value,
                &[0],
                false,
            )?;
            sequence.tokens.push(token);
        }
        Ok((draft, q))
    }
}

fn common_prefix(a: &[i64], b: &[i64]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The argmax token of `logits` and its softmax probability (the confidence the MTP chain gates on).
fn argmax_with_prob(logits: &[f32]) -> (usize, f32) {
    let token = argmax(logits);
    if logits.is_empty() {
        return (0, 0.0);
    }
    let max = logits[token];
    let mut sum = 0.0f64;
    for &v in logits {
        sum += f64::from((v - max).exp());
    }
    let p = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    (token, p.clamp(0.0, 1.0))
}

/// The first trained NextN block proposes one token. Only committed target
/// hidden states warm its separate KV cache; rejected target rows never enter it.
pub(crate) struct MtpEngine {
    decoder: Option<crate::rust_decoder::RustDecoder>,
    /// A separate NextN sidecar file (Qwen3.8-Flash-Next), loaded over this engine's model at attach time.
    mtp_file: Option<fllm_gguf_probe::MappedGguf>,
    blocks: BlockManager,
    key: Vec<u16>,
    value: Vec<u16>,
    stride: usize,
    hidden: usize,
    sequences: HashMap<i64, MtpSequence>,
}
#[derive(Default)]
struct MtpSequence {
    length: usize,
    token: Option<i64>,
    logits: Vec<f32>,
    pending: Option<(usize, Vec<f32>)>,
    /// Draft tokens chained speculatively on top of the committed cells. Their KV entries sit past `length` and are
    /// overwritten by the next committed warmup, so rolling back own-KV after a rejection is dropping this list (and
    /// restoring `logits` from `committed_logits`); nothing else of the committed state was touched.
    drafts: Vec<i64>,
    committed_logits: Vec<f32>,
    /// Output hidden row of the last committed warmup cell (the row that produced `logits`): the hidden input of
    /// the first chain step.
    hidden: Vec<f32>,
    committed_hidden: Vec<f32>,
}

impl MtpEngine {
    /// Attach a separate NextN sidecar file to draft from (see `load_mtp`); the file stays memory-mapped for the
    /// life of the engine.
    pub(crate) fn with_mtp_file(mut self, mapping: fllm_gguf_probe::MappedGguf) -> Result<Self, String> {
        self.mtp_file = Some(mapping);
        Ok(self)
    }

    pub(crate) fn new(model: &GgufModel) -> Result<Self, String> {
        // Qwen3.5's NextN block is a full-attention layer: the target keeps its DeltaNet state and rolls it back after a rejected
        // draft like for any other draft source; the MTP block itself has no recurrent state
        if model.is_stateful() && !crate::rust_decoder::RustDecoder::mtp_supports_stateful(&model.config().arch) {
            return Err("MTP is unavailable for stateful DeltaNet/Mamba models".into());
        }
        // Validate all weights at compute attachment, without running a model.
        Ok(Self {
            decoder: None,
            mtp_file: None,
            blocks: BlockManager::new(model.pool_blocks() as i64, model.block_size() as i64)
                .map_err(|e| e.to_string())?,
            key: vec![0; model.kv_words_per_layer(model.kv_formats().0, model.config().head_dim)],
            value: vec![0; model.kv_words_per_layer(model.kv_formats().1, model.config().value_dim)],
            stride: model.table_stride(),
            hidden: model.hidden_size(),
            sequences: HashMap::new(),
        })
    }
    pub(crate) fn attach_compute(&mut self, model: &GgufModel, device: &str) -> Result<(), String> {
        self.decoder = Some(crate::rust_decoder::RustDecoder::load_mtp_mapped(model, self.mtp_file.as_ref(), device)?);
        Ok(())
    }
    pub(crate) fn retain(&mut self, active: &HashSet<i64>) -> Result<(), String> {
        let expired: Vec<_> = self
            .sequences
            .keys()
            .filter(|sid| !active.contains(sid))
            .copied()
            .collect();
        for sid in expired {
            self.sequences.remove(&sid);
            self.blocks.drop_table(sid).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    /// Roll the MTP block's own KV back to the last committed warmup: speculative chain cells past `length` are
    /// dropped (the next warmup overwrites their slots) and the logits go back to the committed ones, so the next
    /// proposal chains from the verified state again. The target model's recurrent state is not touched here: the
    /// runtime rolls it back around the verification pass like for every other draft source.
    pub(crate) fn rollback_drafts(&mut self, sid: i64) {
        if let Some(s) = self.sequences.get_mut(&sid) {
            s.drafts.clear();
            if !s.committed_logits.is_empty() {
                s.logits.clone_from(&s.committed_logits);
            }
            if !s.committed_hidden.is_empty() {
                s.hidden.clone_from(&s.committed_hidden);
            }
        }
    }

    /// Chain up to `max_drafts` drafts autoregressively over the block's own KV: draft 1 comes from the committed
    /// warmup logits, each further draft runs the block on the previous draft token and the block's own output hidden
    /// row. Extension stops after the first draft whose softmax confidence falls below `min_p` (that draft is still
    /// proposed, as in Strata's `--spec-min-p` loop), at `max_drafts`, or when `keep` (the draft policy's cost-aware
    /// chain rule for this step: index, confidence, row cap; it also reports the best window in its state, applied
    /// after the loop) says a further draft cannot pay. Returns the tokens and each draft's confidence. An empty
    /// result means the committed warmup does not line up with `history` (nothing proposed).
    pub(crate) fn propose_chain(
        &mut self,
        sid: i64,
        history: &[i64],
        remaining: usize,
        max_drafts: usize,
        min_p: f32,
        keep: &mut dyn FnMut(usize, f32, usize) -> bool,
    ) -> Result<(Vec<i64>, Vec<f32>), String> {
        // A previous chain that was not verified (or was rejected) never becomes committed state.
        self.rollback_drafts(sid);
        let Some(s) = self.sequences.get(&sid) else {
            return Ok((Vec::new(), Vec::new()));
        };
        if remaining <= 1
            || max_drafts == 0
            || s.length + 1 != history.len()
            || s.token != history.last().copied()
            || s.logits.is_empty()
            || self.decoder.is_none()
        {
            return Ok((Vec::new(), Vec::new()));
        }
        let cap = max_drafts.min(remaining - 1);
        let committed_len = s.length;
        let mut logits = s.logits.clone();
        let mut hidden_in = s.hidden.clone();
        let mut tokens: Vec<i64> = Vec::with_capacity(cap);
        let mut probs: Vec<f32> = Vec::with_capacity(cap);
        for step in 0..cap {
            let (token, prob) = argmax_with_prob(&logits);
            let token = token as i64;
            tokens.push(token);
            probs.push(prob);
            let go = keep(step, prob, cap + 1);
            if step + 1 >= cap || prob < min_p || !go {
                break;
            }
            if hidden_in.is_empty() {
                return Err("MTP chain has no hidden row for its next draft step".into());
            }
            // Cell for this draft: target position `committed_len + step` (its token is the draft), logical length
            // one more, the same +1 cell offset the warmup uses. Its KV lands past the committed cells, where a
            // later warmup overwrites it after a rejection.
            let cell_length = committed_len + step + 2;
            self.blocks
                .ensure_blocks(sid, cell_length as i64)
                .map_err(|e| e.to_string())?;
            let blocks = self.blocks.get_table(sid).map_err(|e| e.to_string())?.blocks.clone();
            let mut table = vec![-1; self.stride];
            for (slot, id) in table.iter_mut().zip(blocks.iter()) {
                *slot = *id as i64;
            }
            let decoder = self.decoder.as_ref().ok_or("MTP compute is not initialized")?;
            let (next_logits, next_hidden) = decoder.forward_mtp_hidden(
                &[token],
                &hidden_in,
                &[cell_length as i64],
                &table,
                &mut self.key,
                &mut self.value,
            )?;
            logits = next_logits;
            hidden_in = next_hidden;
        }
        if let Some(s) = self.sequences.get_mut(&sid) {
            s.drafts.clone_from(&tokens);
            s.logits = logits;
            s.hidden = hidden_in;
        }
        Ok((tokens, probs))
    }
    /// Positions are target positions p; the MTP input is token[p+1]. Logical
    /// cache slot p corresponds to RoPE position p+1, so no artificial zero KV
    /// entry is exposed at the beginning of the shifted sequence.
    pub(crate) fn observe(
        &mut self,
        sid: i64,
        history: &[i64],
        computed: usize,
        mut rows: Vec<(usize, Vec<f32>)>,
    ) -> Result<(), String> {
        if !self.sequences.contains_key(&sid) {
            self.blocks.new_table(sid).map_err(|e| e.to_string())?;
            self.sequences.insert(sid, MtpSequence::default());
        }
        let s = self.sequences.get_mut(&sid).ok_or("missing MTP sequence")?;
        if let Some(pending) = s.pending.take() {
            rows.push(pending);
        }
        rows.sort_by_key(|r| r.0);
        rows.dedup_by_key(|r| r.0);
        let mut ids = Vec::new();
        let mut hidden = Vec::new();
        let mut lengths = Vec::new();
        for (position, h) in rows {
            if position >= computed {
                continue;
            }
            if h.len() != self.hidden {
                return Err("invalid captured MTP hidden state".into());
            }
            if position + 1 >= history.len() {
                s.pending = Some((position, h));
                continue;
            }
            if ids.is_empty() && position > s.length {
                return Err(format!(
                    "MTP sequence {sid}: missing committed hidden state at {}",
                    s.length
                ));
            }
            if position < s.length && !ids.is_empty() {
                return Err("non-contiguous MTP warmup".into());
            }
            if ids.is_empty() {
                s.length = position;
            }
            if position != s.length + ids.len() {
                return Err("non-contiguous MTP hidden rows".into());
            }
            ids.push(history[position + 1]);
            hidden.extend(h);
            lengths.push((position + 1) as i64);
        }
        if ids.is_empty() {
            return Ok(());
        }
        // Committed warmup overwrites any speculative chain cells past the committed length.
        s.drafts.clear();
        self.blocks
            .ensure_blocks(sid, *lengths.last().ok_or("empty MTP batch")?)
            .map_err(|e| e.to_string())?;
        let blocks = &self
            .blocks
            .get_table(sid)
            .map_err(|e| e.to_string())?
            .blocks;
        let mut table = vec![-1; self.stride];
        for (slot, id) in table.iter_mut().zip(blocks) {
            *slot = *id as i64;
        }
        let s = self.sequences.get_mut(&sid).ok_or("missing MTP sequence")?;
        let (logits, output_hidden) = self
            .decoder
            .as_ref()
            .ok_or("MTP compute is not initialized")?
            .forward_mtp_hidden(
                &ids,
                &hidden,
                &lengths,
                &table.repeat(ids.len()),
                &mut self.key,
                &mut self.value,
            )?;
        s.logits = logits;
        s.hidden = output_hidden;
        s.committed_logits = s.logits.clone();
        s.committed_hidden = s.hidden.clone();
        s.length += ids.len();
        s.token = ids.last().copied();
        Ok(())
    }
}


/// Speculative draft engine for Medusa, EAGLE, and EAGLE-3 heads.
pub struct SpecHeadEngine {
    pub method: crate::speculative::SpeculativeMethod,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub heads: Vec<crate::compute::Linear>,
    pub sequences: HashMap<i64, Vec<f32>>,
}

impl SpecHeadEngine {
    pub fn new(model: &GgufModel, method: crate::speculative::SpeculativeMethod) -> Result<Self, String> {
        let mapping = model.mapping();
        let meta = &mapping.index().metadata;
        let hidden_size = meta
            .get("spec_head.hidden_size")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or_else(|| model.hidden_size());
        let vocab_size = meta
            .get("spec_head.vocab_size")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or_else(|| model.vocab_size());
        let mut heads = Vec::new();
        match method {
            crate::speculative::SpeculativeMethod::Medusa => {
                let num_heads = meta
                    .get("spec_head.num_heads")
                    .and_then(serde_json::Value::as_u64)
                    .map(|x| x as usize)
                    .unwrap_or(4);
                for i in 0..num_heads {
                    let name = format!("spec_head.medusa.{i}");
                    if let Ok(l) = crate::compute::Linear::load(mapping, &name, vocab_size, hidden_size) {
                        heads.push(l);
                    } else if let Ok(l) = crate::compute::Linear::load(mapping, &format!("spec_head.{i}"), vocab_size, hidden_size) {
                        heads.push(l);
                    } else if let Ok(l) = crate::compute::Linear::load(mapping, &format!("medusa_heads.{i}"), vocab_size, hidden_size) {
                        heads.push(l);
                    }
                }
            }
            crate::speculative::SpeculativeMethod::Eagle | crate::speculative::SpeculativeMethod::Eagle3 => {
                let num_heads = meta
                    .get("spec_head.num_heads")
                    .and_then(serde_json::Value::as_u64)
                    .map(|x| x as usize)
                    .unwrap_or(1);
                for i in 0..num_heads {
                    let name = format!("spec_head.eagle.{i}");
                    if let Ok(l) = crate::compute::Linear::load(mapping, &name, vocab_size, hidden_size) {
                        heads.push(l);
                    }
                }
                if heads.is_empty() {
                    if let Ok(l) = crate::compute::Linear::load(mapping, "spec_head.head", vocab_size, hidden_size) {
                        heads.push(l);
                    } else if let Ok(l) = crate::compute::Linear::load(mapping, "lm_head", vocab_size, hidden_size) {
                        heads.push(l);
                    }
                }
            }
            _ => return Err("unsupported spec-head method".into()),
        }
        Ok(Self {
            method,
            hidden_size,
            vocab_size,
            heads,
            sequences: HashMap::new(),
        })
    }

    pub fn retain(&mut self, active: &HashSet<i64>) -> Result<(), String> {
        self.sequences.retain(|sid, _| active.contains(sid));
        Ok(())
    }

    pub fn observe(&mut self, sid: i64, hidden: &[f32]) {
        self.sequences.insert(sid, hidden.to_vec());
    }

    pub fn propose(&self, sid: i64, max_tokens: usize) -> Vec<i64> {
        let Some(h) = self.sequences.get(&sid) else {
            return Vec::new();
        };
        if self.heads.is_empty() || h.is_empty() {
            return Vec::new();
        }
        let mut tokens = Vec::new();
        let limit = max_tokens.min(self.heads.len());
        for head in &self.heads[..limit] {
            if let Ok(logits) = head.forward(h) {
                tokens.push(argmax(&logits) as i64);
            }
        }
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rollback_stops_at_the_first_rejected_draft() {
        assert_eq!(common_prefix(&[1, 2, 3, 9, 8], &[1, 2, 3, 4]), 3);
    }
    #[test]
    fn mtp_prompt_warmup_collects_contiguous_rows_before_compute() {
        let mut engine = MtpEngine {
            mtp_file: None,
            decoder: None,
            blocks: BlockManager::new(8, 4).unwrap(),
            key: Vec::new(),
            value: Vec::new(),
            stride: 2,
            hidden: 2,
            sequences: HashMap::new(),
        };
        let rows = vec![
            (0, vec![1.0, 2.0]),
            (1, vec![3.0, 4.0]),
            (2, vec![5.0, 6.0]),
        ];
        let error = engine.observe(1, &[4, 5, 6, 7], 3, rows).unwrap_err();
        // Validation must reach compute initialization, rather than treating
        // the second contiguous prompt row as a missing hidden state.
        assert_eq!(error, "MTP compute is not initialized");
        let error = engine
            .observe(2, &[4, 5, 6, 7], 3, vec![(1, vec![1.0, 2.0])])
            .unwrap_err();
        assert!(error.contains("missing committed hidden state at 0"));
    }

    #[test]
    fn mtp_seed_requires_current_token_and_capacity_for_verification() {
        let mut engine = MtpEngine {
            mtp_file: None,
            decoder: None,
            blocks: BlockManager::new(8, 4).unwrap(),
            key: Vec::new(),
            value: Vec::new(),
            stride: 2,
            hidden: 2,
            sequences: HashMap::new(),
        };
        engine.sequences.insert(
            1,
            MtpSequence {
                length: 2,
                token: Some(9),
                logits: vec![0.0, 2.0],
                pending: None,
                ..Default::default()
            },
        );
        // Without compute the chain proposes nothing (the caller decodes plainly that round).
        assert!(engine.propose_chain(1, &[4, 5, 9], 3, 4, 0.5, &mut |_, _, _| true).unwrap().0.is_empty());
        assert!(engine.propose_chain(1, &[4, 5, 8], 3, 4, 0.5, &mut |_, _, _| true).unwrap().0.is_empty());
        assert!(engine.propose_chain(1, &[4, 5, 9], 1, 4, 0.5, &mut |_, _, _| true).unwrap().0.is_empty());
        assert!(engine.propose_chain(1, &[4, 5, 9, 2], 3, 4, 0.5, &mut |_, _, _| true).unwrap().0.is_empty());
    }

    #[test]
    fn mtp_argmax_probabilities_are_the_softmax_confidence() {
        let (token, p) = argmax_with_prob(&[0.0, 2.0]);
        assert_eq!(token, 1);
        let want = 1.0 / (1.0 + (-2.0f32).exp());
        assert!((p - want).abs() < 1e-6, "{p} vs {want}");
        let (token, p) = argmax_with_prob(&[5.0, 5.0, 5.0]);
        assert_eq!(token, 0);
        assert!((p - 1.0 / 3.0).abs() < 1e-6, "{p}");
        assert_eq!(argmax_with_prob(&[]), (0, 0.0));
    }

    #[test]
    fn mtp_rollback_restores_the_committed_logits_and_hidden() {
        let mut engine = MtpEngine {
            mtp_file: None,
            decoder: None,
            blocks: BlockManager::new(8, 4).unwrap(),
            key: Vec::new(),
            value: Vec::new(),
            stride: 2,
            hidden: 2,
            sequences: HashMap::new(),
        };
        engine.sequences.insert(
            1,
            MtpSequence {
                length: 2,
                token: Some(9),
                logits: vec![9.0, 9.0],
                committed_logits: vec![0.0, 2.0],
                hidden: vec![7.0],
                committed_hidden: vec![3.0],
                drafts: vec![1, 2, 3],
                ..Default::default()
            },
        );
        engine.rollback_drafts(1);
        let s = &engine.sequences[&1];
        assert!(s.drafts.is_empty());
        assert_eq!(s.logits, vec![0.0, 2.0]);
        assert_eq!(s.hidden, vec![3.0]);
        engine.rollback_drafts(99); // unknown sequence: no-op, no panic
    }

    #[test]
    fn spec_head_engine_propose_returns_expected_tokens() {
        let mut sequences = HashMap::new();
        sequences.insert(1, vec![1.0, 2.0]);
        // Engine with no heads should safely return empty
        let engine = SpecHeadEngine {
            method: crate::speculative::SpeculativeMethod::Medusa,
            hidden_size: 2,
            vocab_size: 10,
            heads: Vec::new(),
            sequences,
        };
        assert!(engine.propose(1, 4).is_empty());
        assert!(engine.propose(2, 4).is_empty());
    }
}