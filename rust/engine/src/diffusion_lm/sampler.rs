//! Pure sampler logic for block diffusion language models: no model access, so it is tested alone.
//!
//! The samplers mirror the reference implementations they were written against:
//! * `LldaSchedule` (Nemotron-Labs-Diffusion `generate`, SDAR/JetEngine `low_confidence_dynamic`): masked-block
//!   denoising that commits the most confident positions each pass (`_get_num_transfer_tokens` /
//!   `_get_transfer_index` in `modeling_nemotron_labs_diffusion.py`).

/// A deterministic 64-bit generator (splitmix64). Used for sampling throughout the block loop, so a
/// fixed seed reproduces a run exactly on every platform.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, bound)`.
    pub fn below(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        ((self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) * bound as f64) as usize % bound.max(1)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = p.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for v in &mut p {
            *v /= sum;
        }
    }
    p
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best
}

/// Draw one token from `probs` (must sum to about 1).
pub fn sample_from_probs(rng: &mut Rng, probs: &[f32]) -> usize {
    let u = rng.unit() as f32;
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}



/// How many masked positions each of `steps` passes commits: an even split of the masked count, remainder
/// front-loaded (Nemotron `_get_num_transfer_tokens`).
pub fn transfer_schedule(mask_count: usize, steps: usize) -> Vec<usize> {
    if steps == 0 {
        return Vec::new();
    }
    let base = mask_count / steps;
    let remainder = mask_count % steps;
    (0..steps).map(|i| base + usize::from(i < remainder)).collect()
}

/// Temperature, top-k and top-p filtered probabilities of one row, in the order of the SDAR reference
/// (`sample_with_temperature_topk_topp`): divide by temperature, keep the top-k logits, then the smallest set of
/// the remaining tokens whose cumulative probability reaches `top_p` (the first token is always kept). Greedy
/// (`temperature <= 0`) returns a point mass on the argmax for the DRAW; the greedy confidence is a different
/// quantity (see [`sample_filtered`]), never this point mass.
pub fn filtered_probs(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Vec<f32> {
    if temperature <= 0.0 {
        let mut p = vec![0.0f32; logits.len()];
        if !logits.is_empty() {
            p[argmax(logits)] = 1.0;
        }
        return p;
    }
    let mut scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();
    if top_k > 0 && top_k < scaled.len() {
        // torch.topk threshold semantics: every token at or above the k-th largest logit survives, ties
        // included (the reference keeps tied maxima, so a tied row splits its probability mass).
        let kth = {
            let mut vals: Vec<f32> = scaled.clone();
            vals.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
            vals[top_k - 1]
        };
        for v in scaled.iter_mut() {
            if *v < kth {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let probs = softmax(&scaled);
        let mut order: Vec<usize> = (0..scaled.len()).collect();
        order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        let mut cum = 0.0f32;
        let mut kept = vec![false; scaled.len()];
        for &i in &order {
            kept[i] = true;
            let over = cum > top_p;
            cum += probs[i];
            if over {
                kept[i] = false;
                break;
            }
        }
        for (i, v) in scaled.iter_mut().enumerate() {
            if !kept[i] {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    softmax(&scaled)
}

/// Draw one token and its confidence from one row.
///
/// Greedy (`temperature <= 0`): the token is the argmax and the confidence is its probability under the plain
/// (unfiltered, temperature 1) softmax. This is the rule of both references: LMDeploy's `_get_scores`
/// (softmax of the unfiltered logits, gathered at the chosen token, with `do_sample=False` taking the most
/// likely one) and Nemotron's `_get_transfer_index` (`p = softmax(logits)`, confidence gathered at the
/// sampled/argmax token). The earlier SDAR probe that filtered with `top_k = 1` first made every greedy
/// confidence 1.0 and the threshold meaningless; that rule is gone.
///
/// Sampled (`temperature > 0`): the token is drawn from the filtered distribution (temperature, top-k with
/// ties kept, top-p, in the SDAR `generate.py` order) and the confidence is the drawn token's probability
/// under that same filtered distribution, which is what `generate.py` commits by (`x0_p` from
/// `sample_with_temperature_topk_topp`). With SDAR's model defaults (top_k 20, top_p 0.95, temperature 0.6)
/// the filtered distribution is concentrated on the nucleus, so sampled confidences run higher than the
/// unfiltered ones and more positions pass a fixed threshold on the first pass; with no filters set the two
/// choices coincide. LMDeploy instead scores after its own sampler with the unfiltered softmax; fLLM keeps
/// the `generate.py` rule because SDAR's published loop is that file, and documents the choice here and in
/// `docs/diffusion-language-models.md`.
pub fn sample_filtered(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> (usize, f32) {
    if temperature <= 0.0 {
        let token = argmax(logits);
        let conf = softmax(logits).get(token).copied().unwrap_or(0.0);
        return (token, conf);
    }
    let probs = filtered_probs(logits, temperature, top_k, top_p);
    let token = sample_from_probs(rng, &probs);
    let conf = probs.get(token).copied().unwrap_or(0.0);
    (token, conf)
}

/// Sample one token from a row at `temperature` with the top-k/top-p filters (temperature 0 draws the argmax).
/// Used for seed and bonus tokens, which carry no confidence.
pub fn sampled_token(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> usize {
    if temperature <= 0.0 {
        return argmax(logits);
    }
    sample_from_probs(rng, &filtered_probs(logits, temperature, top_k, top_p))
}

/// One committed token (or the choice kept at a position) of a masked-block sampler.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Commit {
    /// Token chosen at this position.
    pub token: i64,
    /// Probability of the chosen token under the pass logits (its confidence).
    pub confidence: f32,
}

/// LLaDA-style confidence sampler for a masked block (Nemotron diffusion mode, SDAR `low_confidence_dynamic`).
///
/// `logits` is `[positions, vocab]`, `open[i]` is true for positions still holding the mask token. Returns the chosen
/// token and its confidence at every open position (greedy argmax when `temperature == 0`, otherwise a sample from the
/// temperature-scaled distribution) and the positions to commit this pass: the `budget` most confident ones, further
/// restricted to confidence `>= threshold` when `threshold` is `Some`. When a threshold leaves nothing, the caller
/// forces progress by committing the single most confident position (see `forced_position`); the reference does the
/// same in its self-speculation draft loop.
pub fn masked_block_step(
    logits: &[f32],
    vocab: usize,
    open: &[bool],
    temperature: f32,
    budget: usize,
    threshold: Option<f32>,
    rng: &mut Rng,
) -> (Vec<Commit>, Vec<bool>) {
    masked_block_step_filters(logits, vocab, open, temperature, 0, 1.0, budget, threshold, rng)
}

/// [`masked_block_step`] with per-position top-k / top-p filters (see [`filtered_probs`]).
#[allow(clippy::too_many_arguments)]
pub fn masked_block_step_filters(
    logits: &[f32],
    vocab: usize,
    open: &[bool],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    budget: usize,
    threshold: Option<f32>,
    rng: &mut Rng,
) -> (Vec<Commit>, Vec<bool>) {
    let positions = open.len();
    let mut choice: Vec<Commit> = Vec::with_capacity(positions);
    let mut confidence: Vec<f32> = vec![f32::NEG_INFINITY; positions];
    for i in 0..positions {
        if !open[i] || i * vocab >= logits.len() {
            choice.push(Commit { token: 0, confidence: 0.0 });
            continue;
        }
        let row = &logits[i * vocab..(i + 1) * vocab];
        let (token, conf) = sample_filtered(row, temperature, top_k, top_p, rng);
        confidence[i] = conf;
        choice.push(Commit { token: token as i64, confidence: conf });
    }
    let mut commit = vec![false; positions];
    if budget == 0 {
        return (choice, commit);
    }
    let mut ranked: Vec<usize> = (0..positions).filter(|&i| open[i]).collect();
    ranked.sort_by(|&a, &b| {
        confidence[b]
            .partial_cmp(&confidence[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut picked = 0usize;
    for &i in &ranked {
        if picked >= budget {
            break;
        }
        if let Some(t) = threshold {
            if confidence[i] < t {
                continue;
            }
        }
        commit[i] = true;
        picked += 1;
    }
    (choice, commit)
}

/// The most confident open position, or `None` when nothing is open. Used to force progress when a threshold pass
/// would commit nothing.
pub fn forced_position(confidence: &[f32], open: &[bool]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for i in 0..open.len() {
        if open[i] && best.is_none_or(|b| confidence[i] > confidence[b]) {
            best = Some(i);
        }
    }
    best
}

/// SDAR `low_confidence_dynamic` commit (see `generate_ref.py`): every open position whose confidence is strictly
/// above `threshold` commits when there are at least `budget` of them, otherwise the `budget` most confident open
/// positions commit (ties in position order, as `torch.topk` on the row). `confidence[i]` is the filtered
/// probability of the chosen token; non-open positions never commit.
pub fn sdar_dynamic_commit(confidence: &[f32], open: &[bool], threshold: f32, budget: usize) -> Vec<bool> {
    let open_count = open.iter().filter(|&&o| o).count();
    let budget = budget.min(open_count);
    let mut commit = vec![false; open.len()];
    if budget == 0 || open_count == 0 {
        return commit;
    }
    let high: Vec<usize> = (0..open.len()).filter(|&i| open[i] && confidence[i] > threshold).collect();
    if high.len() >= budget {
        for i in high {
            commit[i] = true;
        }
        return commit;
    }
    let mut ranked: Vec<usize> = (0..open.len()).filter(|&i| open[i]).collect();
    ranked.sort_by(|&a, &b| confidence[b].total_cmp(&confidence[a]).then(a.cmp(&b)));
    for &i in ranked.iter().take(budget) {
        commit[i] = true;
    }
    commit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_schedule_splits_and_front_loads() {
        assert_eq!(transfer_schedule(32, 32), vec![1; 32]);
        assert_eq!(transfer_schedule(5, 2), vec![3, 2]);
        assert_eq!(transfer_schedule(0, 3), vec![0, 0, 0]);
        assert_eq!(transfer_schedule(7, 0), Vec::<usize>::new());
        assert_eq!(transfer_schedule(4, 4).iter().sum::<usize>(), 4);
    }

    #[test]
    fn masked_step_commits_most_confident() {
        // two positions, vocab 3: position 0 is sure (conf ~0.9), position 1 is not
        let logits = [4.0f32, 0.0, 0.0, 0.0, 0.1, 0.2];
        let mut rng = Rng::new(1);
        let (choice, commit) = masked_block_step(&logits, 3, &[true, true], 0.0, 1, None, &mut rng);
        assert_eq!(choice[0].token, 0);
        assert_eq!(commit, vec![true, false]);
        assert!(choice[0].confidence > choice[1].confidence);
    }

    #[test]
    fn masked_step_threshold_and_forced_progress() {
        let logits = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut rng = Rng::new(2);
        let (choice, commit) = masked_block_step(&logits, 3, &[true, true], 0.0, 2, Some(0.9), &mut rng);
        assert_eq!(commit, vec![false, false]);
        assert_eq!(forced_position(&[choice[0].confidence, choice[1].confidence], &[true, true]), Some(0));
        assert_eq!(forced_position(&[0.0, 0.0], &[false, false]), None);
    }

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut r = Rng::new(7);
        for _ in 0..1000 {
            assert!(r.below(13) < 13);
            let u = r.unit();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn filtered_sampler_matches_reference_rules() {
        // OFFLINE reference by hand (SDAR sample_with_temperature_topk_topp): logits [2,1,0,-1] at temp 1.
        // top_k 2 keeps tokens 0,1; top_p 0.9 on the full row keeps 0,1,2 (cum 0.644, 0.881, 0.968: the mask
        // rule keeps a token while the cumulative before it is <= p, so token 2 stays and token 3 goes).
        let probs = filtered_probs(&[2.0, 1.0, 0.0, -1.0], 1.0, 0, 0.9);
        assert!(probs[3] < 1e-6 && probs[0] > probs[1] && probs[1] > probs[2], "{probs:?}");
        let probs = filtered_probs(&[2.0, 1.0, 0.0, -1.0], 1.0, 2, 1.0);
        assert!(probs[2] < 1e-6 && probs[3] < 1e-6, "{probs:?}");
        // greedy is a point mass whatever the filters say (temperature 0, the reference argmax).
        let probs = filtered_probs(&[0.0, 5.0, 1.0], 0.0, 20, 0.95);
        assert_eq!(probs, vec![0.0, 1.0, 0.0]);
        // tied maxima under top_k 1 (the SDAR reference probe, temperature 1): both survive, mass splits.
        let probs = filtered_probs(&[2.0, 2.0, 0.0], 1.0, 1, 1.0);
        assert!((probs[0] - 0.5).abs() < 1e-6 && (probs[1] - 0.5).abs() < 1e-6, "{probs:?}");
        let mut rng = Rng::new(7);
        // Greedy confidence is the plain softmax probability of the argmax, NOT a top_k=1 point mass:
        // a tied row [2,2,0] gives conf 0.4223 (e^2 / (e^2+e^2+1)), never 0.5 or 1.0.
        let (tok, conf) = sample_filtered(&[2.0, 2.0, 0.0], 0.0, 0, 1.0, &mut rng);
        assert_eq!(tok, 0);
        let want = (2.0f32).exp() / (2.0 * (2.0f32).exp() + 1.0);
        assert!((conf - want).abs() < 1e-6, "greedy confidence {conf} want {want}");
        // filters never change the greedy confidence either.
        let (tok2, conf2) = sample_filtered(&[2.0, 2.0, 0.0], 0.0, 20, 0.95, &mut rng);
        assert_eq!((tok2, conf2), (tok, conf));
        // temperature 0.6 / top_k 20 / top_p 0.95 (the SDAR-1.7B generation_config) always returns a draw.
        let mut rng = Rng::new(3);
        let (tok, conf) = sample_filtered(&[2.0, 1.0, 0.0, -1.0], 0.6, 20, 0.95, &mut rng);
        assert!(tok < 4 && conf > 0.0);
    }

    #[test]
    fn sdar_dynamic_commit_matches_reference() {
        // budget 1, threshold 0.9: nobody above -> the single best; two above -> both.
        let open = [true, true, true];
        assert_eq!(sdar_dynamic_commit(&[0.5, 0.95, 0.2], &open, 0.9, 1), vec![false, true, false]);
        assert_eq!(sdar_dynamic_commit(&[0.95, 0.99, 0.2], &open, 0.9, 1), vec![true, true, false]);
        // confidence exactly at the threshold does not count as high (strict >).
        assert_eq!(sdar_dynamic_commit(&[0.9, 0.1, 0.2], &open, 0.9, 1), vec![true, false, false]);
        // closed positions never commit.
        assert_eq!(sdar_dynamic_commit(&[1.0, 0.5, 0.5], &[false, true, true], 0.0, 1), vec![false, true, true]);
    }
}
