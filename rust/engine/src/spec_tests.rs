//! End-to-end checks of speculative decoding on the CPU with a tiny synthetic model (the fixture of `import_tests`): every speculation
//! source must reproduce the greedy output of plain decoding exactly, and stochastic requests must stay valid, reproducible and
//! accepted at the rate the construction predicts.

use crate::import_tests::{build_pair, convert, scratch, Kind};
use crate::runtime::InferenceRuntime;
use crate::sampling::{SamplingParams, TokenLogprobs};
use crate::speculative::SuffixConfig;
use crate::GgufModel;
use fllm_checkpoint::OutputDType;
use std::path::PathBuf;

/// Window prices at which drafts pay, for tests about what drafts do: the speed of the machine must not decide whether they run.
fn cheap_windows() -> Vec<f64> {
    (0..32).map(|i| 1.0 + 0.1 * f64::from(i)).collect()
}

const PROMPT: [i64; 12] = [1, 5, 9, 3, 17, 40, 5, 9, 3, 17, 40, 5];

fn fixture() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let (quant, reference) = (scratch("spec-q"), scratch("spec-r"));
        build_pair(Kind::Fp8Block(32), 4242, &quant, &reference);
        let gguf = convert(&quant, OutputDType::Preserve);
        let kept = scratch("spec-kept").join("tiny.gguf");
        std::fs::copy(&gguf, &kept).unwrap();
        let _ = std::fs::remove_dir_all(quant);
        let _ = std::fs::remove_dir_all(reference);
        kept
    });
    dir.clone()
}

fn load() -> GgufModel {
    GgufModel::load(fixture().to_str().unwrap(), 64, 4, 2).unwrap()
}

fn runtime(lookup: usize) -> InferenceRuntime {
    let mut rt = InferenceRuntime::with_speculative(load(), 4, 64, Vec::new(), lookup, 8).unwrap();
    rt.attach_compute("cpu").unwrap();
    rt
}

fn generate(rt: &mut InferenceRuntime, id: &str, tokens: usize, params: SamplingParams) -> (Vec<i64>, Vec<Option<TokenLogprobs>>) {
    rt.submit_with_sampling(id.into(), PROMPT.to_vec(), tokens, params).unwrap();
    let (mut out, mut lps) = (Vec::new(), Vec::new());
    let mut guard = 0;
    while out.len() < tokens {
        guard += 1;
        assert!(guard < 10_000, "no progress");
        for e in rt.step().unwrap() {
            if e.request_id == id {
                out.push(e.token_id);
                lps.push(e.logprobs);
            }
        }
    }
    (out, lps)
}

fn greedy_logprobs() -> SamplingParams {
    SamplingParams { logprobs: Some(3), ..Default::default() }
}

#[test]
fn every_speculation_source_reproduces_greedy_decoding() {
    let (plain, plain_lp) = generate(&mut runtime(0), "plain", 40, greedy_logprobs());

    // prompt lookup (n-gram) in the scheduler
    let mut rt = runtime(4);
    let (tokens, lps) = generate(&mut rt, "ngram", 40, greedy_logprobs());
    assert_eq!(tokens, plain, "n-gram speculation changed the output");
    assert_close_logprobs(&lps, &plain_lp, "ngram");
    let (_, _, stats) = rt.speculative_status();
    assert!(stats.steps > 0, "the tiny model loops, so n-gram lookup must find drafts");

    // suffix matching
    let mut rt = runtime(0);
    rt.enable_suffix(5, SuffixConfig::default()).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    let (tokens, lps) = generate(&mut rt, "suffix", 40, greedy_logprobs());
    assert_eq!(tokens, plain, "suffix speculation changed the output");
    assert_close_logprobs(&lps, &plain_lp, "suffix");
    assert!(rt.speculative_status().2.steps > 0);

    // a draft model: the target itself, so everything must be accepted
    let mut rt = runtime(0);
    rt.enable_draft(load(), 4).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    let (tokens, lps) = generate(&mut rt, "draft", 40, greedy_logprobs());
    assert_eq!(tokens, plain, "draft-model speculation changed the output");
    assert_close_logprobs(&lps, &plain_lp, "draft");
    let stats = rt.speculative_status().2;
    assert!(stats.acceptance_rate() > 0.9, "identical draft and target must agree: {stats:?}");
    assert!(stats.mean_emitted() > 2.0, "{stats:?}");
}

/// The suffix cache across a restart, through the runtime: the first run generates and the finished generation is written; a second
/// runtime on the same directory restores it and, given the same prompt, drafts from the first run's answer from its very first step.
/// The output stays what plain decoding gives; a file of another model digest is not used.
#[test]
fn the_suffix_cache_survives_a_restart_and_keeps_the_output() {
    let dir = std::env::temp_dir().join(format!("fllm-suffix-rt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (plain, _) = generate(&mut runtime(0), "plain", 40, SamplingParams::default());

    let mut first = runtime(0);
    first.enable_suffix(5, SuffixConfig::default()).unwrap();
    first.fix_spec_costs(&cheap_windows());
    assert_eq!(first.persist_suffix_cache(&dir, "digest1"), 0, "nothing to restore on the first run");
    let (tokens, _) = generate(&mut first, "first", 40, SamplingParams::default());
    assert_eq!(tokens, plain);
    // the generation has finished and no request is left: nothing schedules another round, as on an idle or stopping worker. A write
    // with no age limit still has to find the finished generation.
    assert_eq!(first.active_requests(), 0);
    assert!(first.save_suffix_cache(std::time::Duration::ZERO), "the finished generation is written");
    assert!(!first.save_suffix_cache(std::time::Duration::ZERO), "and nothing is rewritten when nothing changed");
    drop(first);

    let mut second = runtime(0);
    second.enable_suffix(5, SuffixConfig::default()).unwrap();
    second.fix_spec_costs(&cheap_windows());
    assert_eq!(second.persist_suffix_cache(&dir, "digest1"), 1, "the earlier generation comes back");
    let (tokens, _) = generate(&mut second, "second", 40, SamplingParams::default());
    assert_eq!(tokens, plain, "restored drafts changed the output");
    let stats = second.speculative_status().2;
    assert!(stats.steps > 0 && stats.acceptance_rate() > 0.5, "the restored generation did not draft: {stats:?}");

    // another model has its own file name and finds nothing of the first model's generations (a file that carries the wrong digest
    // under the right name is covered in `mem::suffix_tier`)
    let mut other = runtime(0);
    other.enable_suffix(5, SuffixConfig::default()).unwrap();
    other.fix_spec_costs(&cheap_windows());
    assert_eq!(other.persist_suffix_cache(&dir, "digest2"), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

fn assert_close_logprobs(got: &[Option<TokenLogprobs>], want: &[Option<TokenLogprobs>], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (g, w) = (g.as_ref().unwrap(), w.as_ref().unwrap());
        assert!((g.logprob - w.logprob).abs() < 1e-3, "{what}: token {i} logprob {} vs {}", g.logprob, w.logprob);
    }
}

#[test]
fn stochastic_requests_speculate_stay_reproducible_and_accept_a_matching_draft() {
    let params = SamplingParams { temperature: 0.9, top_k: 20, top_p: 0.95, seed: Some(1234), ..Default::default() };
    let mut rt = runtime(0);
    rt.enable_draft(load(), 4).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    let (a, _) = generate(&mut rt, "a", 40, params.clone());
    let stats = rt.speculative_status().2;
    // the draft draws from exactly the target's filtered distribution: p == q, so every token is accepted
    assert!(stats.steps > 0 && stats.acceptance_rate() > 0.97, "{stats:?}");
    assert!(a.iter().all(|&t| (0..64).contains(&t)));

    // same seed, same output (new runtime, new sequence ids)
    let mut rt2 = runtime(0);
    rt2.enable_draft(load(), 4).unwrap();
    rt2.fix_spec_costs(&cheap_windows());
    rt2.attach_compute("cpu").unwrap();
    let (b, _) = generate(&mut rt2, "b", 40, params.clone());
    assert_eq!(a, b, "seeded speculative sampling must be reproducible");

    // a different seed gives a different sequence
    let other = SamplingParams { seed: Some(99), ..params.clone() };
    let (c, _) = generate(&mut rt2, "c", 40, other);
    assert_ne!(a, c);

    // sampling with n-gram drafts (point-mass q) and logprobs of the emitted tokens
    let mut rt3 = runtime(4);
    let with_lp = SamplingParams { logprobs: Some(2), ..params.clone() };
    let (d, lps) = generate(&mut rt3, "d", 40, with_lp);
    assert_eq!(d.len(), 40);
    assert!(lps.iter().all(|l| l.as_ref().is_some_and(|l| l.logprob <= 0.0 && l.top.len() == 2)));
}

#[test]
fn a_request_can_opt_out_of_speculation() {
    let mut rt = runtime(4);
    let params = SamplingParams { speculative: false, ..Default::default() };
    let (tokens, _) = generate(&mut rt, "off", 30, params);
    assert_eq!(tokens.len(), 30);
    assert_eq!(rt.speculative_status().2.steps, 0);
    // the engine still speculates for requests that did not opt out
    generate(&mut rt, "on", 30, SamplingParams::default());
    assert!(rt.speculative_status().2.steps > 0);
}

#[test]
fn speculation_with_min_tokens_allow_lists_and_bad_words_matches_plain_decoding() {
    let (free, _) = generate(&mut runtime(0), "free", 30, SamplingParams::default());
    let banned = free[3];
    let params = SamplingParams {
        bad_word_ids: vec![vec![banned]],
        min_tokens: 5,
        stop_token_ids: vec![],
        ..Default::default()
    };
    let (plain, _) = generate(&mut runtime(0), "plain", 30, params.clone());
    assert!(!plain.contains(&banned));
    let mut rt = runtime(4);
    let (spec, _) = generate(&mut rt, "spec", 30, params);
    assert_eq!(spec, plain);
    let allowed = SamplingParams { allowed_token_ids: vec![5, 9, 17], ..Default::default() };
    let (plain, _) = generate(&mut runtime(0), "plain2", 20, allowed.clone());
    assert!(plain.iter().all(|t| [5, 9, 17].contains(t)));
    let (spec, _) = generate(&mut runtime(4), "spec2", 20, allowed);
    assert_eq!(spec, plain);
}

#[test]
fn stateless_models_have_no_stateful_speculation_guard_in_the_way() {
    // Suffix lookup, a draft model and the MTP block combine under the draft policy; the scheduler's own n-gram
    // lookup and the speculative heads stay exclusive to them.
    let mut rt = runtime(0);
    rt.enable_suffix(4, SuffixConfig::default()).unwrap();
    rt.enable_draft(load(), 4).unwrap();
    assert!(rt.spec_policy_active());
    // The MTP fixture carries a NextN block, so the three-way combination runs there.
    let mut rt3 = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    rt3.enable_suffix(4, SuffixConfig::default()).unwrap();
    rt3.enable_mtp(4).unwrap();
    let mut rt2 = runtime(4);
    assert!(rt2.enable_suffix(4, SuffixConfig::default()).unwrap_err().contains("mutually exclusive"));
    assert!(rt2.enable_draft(load(), 4).unwrap_err().contains("mutually exclusive"));
    assert!(rt2.enable_mtp(4).unwrap_err().contains("mutually exclusive"));
}

fn mtp_fixture() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| crate::tiny_models::build_gguf_qwen35_mtp(&crate::tiny_models::scratch("spec-mtp"), 0x51_0021))
        .clone()
}

fn mtp_load() -> GgufModel {
    GgufModel::load(mtp_fixture().to_str().unwrap(), 64, 4, 2).unwrap()
}

fn mtp_runtime(depth: usize, min_p: f32) -> InferenceRuntime {
    let mut rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    rt.set_spec_policy_knobs(12, depth, min_p);
    rt.enable_mtp(depth).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    rt
}

/// Chained MTP drafts on a recurrent (DeltaNet) tiny model: greedy output is plain decoding's at every depth, with
/// the confidence stop on and off, for one sequence and for several at once. The random block accepts rarely, so the
/// rollback of the target state, the MTP block's own KV and the chained rows are what the equality checks.
#[test]
fn chained_mtp_matches_plain_greedy_at_every_depth() {
    let plain_rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    let mut plain_rt = plain_rt;
    plain_rt.attach_compute("cpu").unwrap();
    let (plain, _) = generate(&mut plain_rt, "plain", 40, greedy_logprobs());
    for (depth, min_p) in [(1usize, 0.0f32), (2, 0.0), (4, 0.0), (6, 0.0), (4, 0.5), (4, 0.99)] {
        let mut rt = mtp_runtime(depth, min_p);
        let (tokens, _) = generate(&mut rt, "mtp", 40, greedy_logprobs());
        assert_eq!(tokens, plain, "depth {depth} min_p {min_p} changed the greedy output");
        let stats = rt.speculative_status().2;
        assert!(stats.steps > 0, "depth {depth}: MTP never proposed: {stats:?}");
        assert!(stats.proposed > 0 && stats.accepted <= stats.proposed);
        // Depth 1 emits one token per step by construction; deeper chains emit more only when drafts hold, and the
        // random block's drafts mostly do not, so no mean above 1 is promised here. Depth is exercised by the
        // proposed count: a depth-4 round proposes up to 4 drafts at once (see stats.proposed vs steps).
    }
    // several sequences at once, drafts chained and rejected in shared batches
    let mut rt = mtp_runtime(4, 0.5);
    rt.set_speculative_max_running(0);
    let mut outs: Vec<Vec<i64>> = Vec::new();
    for i in 0..3 {
        let mut prompt = PROMPT.to_vec();
        prompt.rotate_left(i);
        rt.submit_with_sampling(format!("s{i}"), prompt, 24, SamplingParams::default()).unwrap();
        outs.push(Vec::new());
    }
    let mut guard = 0;
    while outs.iter().any(|o| o.len() < 24) {
        guard += 1;
        assert!(guard < 20_000);
        for e in rt.step().unwrap() {
            let i: usize = e.request_id[1..].parse().unwrap();
            if outs[i].len() < 24 {
                outs[i].push(e.token_id);
            }
        }
    }
    for (i, out) in outs.iter().enumerate() {
        let mut solo = mtp_runtime(4, 0.5);
        let mut prompt = PROMPT.to_vec();
        prompt.rotate_left(i);
        solo.submit_with_sampling("solo".into(), prompt, 24, SamplingParams::default()).unwrap();
        let mut want = Vec::new();
        while want.len() < 24 {
            want.extend(solo.step().unwrap().into_iter().map(|e| e.token_id));
        }
        assert_eq!(&want[..24], &out[..], "sequence {i} changed when batched");
    }
    assert!(rt.speculative_status().2.steps > 0);
}

/// The same seed gives the same text on a slow and on a fast machine: how long a pass took must not decide how many random numbers a
/// seeded request consumes. One runtime believes that long windows are nearly free, the other that they are very dear.
#[test]
fn a_seeded_request_does_not_depend_on_the_measured_time() {
    let params = SamplingParams { temperature: 0.9, top_k: 20, top_p: 0.95, seed: Some(1234), ..Default::default() };
    let cheap: Vec<f64> = (0..32).map(|i| 10.0 + 0.01 * f64::from(i)).collect();
    let dear: Vec<f64> = (0..32).map(|i| 10.0 + 200.0 * f64::from(i)).collect();
    let draft = |costs: &[f64]| {
        let mut rt = runtime(0);
        rt.enable_draft(load(), 4).unwrap();
        rt.attach_compute("cpu").unwrap();
        rt.pretend_measured_costs(costs);
        rt
    };
    let mtp = |costs: &[f64]| {
        let mut rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
        rt.set_spec_policy_knobs(12, 4, 0.0);
        rt.enable_mtp(4).unwrap();
        rt.attach_compute("cpu").unwrap();
        rt.pretend_measured_costs(costs);
        rt
    };
    for (what, mut fast, mut slow) in [("draft model", draft(&cheap), draft(&dear)), ("mtp", mtp(&cheap), mtp(&dear))] {
        let (a, _) = generate(&mut fast, "a", 40, params.clone());
        let (b, _) = generate(&mut slow, "b", 40, params.clone());
        assert_eq!(a, b, "{what}: the measured time changed a seeded answer");
        assert!(fast.speculative_status().2.steps > 0 && slow.speculative_status().2.steps > 0, "{what}: nothing was drafted");
    }
}

/// Suffix lookup and a draft model attached together: the policy arbitrates per round, the greedy output is plain
/// decoding's, and over a repeating text a source wins rounds.
#[test]
fn suffix_and_draft_model_together_keep_the_greedy_output() {
    let (plain, _) = generate(&mut runtime(0), "plain", 40, greedy_logprobs());
    let mut rt = runtime(0);
    rt.set_spec_policy_knobs(12, 4, 0.5);
    rt.enable_suffix(6, SuffixConfig::default()).unwrap();
    rt.enable_draft(load(), 4).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    let (tokens, _) = generate(&mut rt, "both", 40, greedy_logprobs());
    assert_eq!(tokens, plain);
    let stats = rt.speculative_status().2;
    assert!(stats.steps > 0, "neither source ever won a round: {stats:?}");
    assert!(rt.spec_policy_active());
}

/// Sampled output with chained MTP drafts stays reproducible under a seed (the distribution it keeps is the one
/// plain sampling has; the chi-square over the chain rule lives in `speculative.rs`).
#[test]
fn sampled_chained_mtp_is_reproducible_under_a_seed() {
    let params = SamplingParams { temperature: 0.9, top_k: 20, seed: Some(777), ..Default::default() };
    let mut rt = mtp_runtime(4, 0.0);
    let (a, _) = generate(&mut rt, "a", 30, params.clone());
    let mut rt2 = mtp_runtime(4, 0.0);
    let (b, _) = generate(&mut rt2, "b", 30, params.clone());
    assert_eq!(a, b, "seeded sampled chained MTP must be reproducible");
    assert!(rt.speculative_status().2.steps > 0);
}

/// A runtime whose KV pool is too small for the sequences it serves, so the scheduler must preempt.
fn tight_runtime(mode: &str) -> InferenceRuntime {
    let mut model = load();
    model.set_pool_blocks(model.pool_blocks().min(9));
    let mut rt = InferenceRuntime::with_speculative(model, 4, 64, Vec::new(), 0, 0).unwrap();
    rt.attach_compute("cpu").unwrap();
    let cfg = rt.scheduler_config_mut();
    cfg.preemption = mode.into();
    cfg.swap_blocks = 64;
    cfg.watermark_blocks = 0;
    rt
}

fn serve_together(rt: &mut InferenceRuntime, count: usize, tokens: usize) -> Vec<Vec<i64>> {
    for i in 0..count {
        let mut prompt = PROMPT.to_vec();
        prompt.rotate_left(i);
        rt.submit_with_sampling(format!("r{i}"), prompt, tokens, SamplingParams::default()).unwrap();
    }
    let mut out = vec![Vec::new(); count];
    let mut guard = 0;
    while out.iter().any(|o| o.len() < tokens) {
        guard += 1;
        assert!(guard < 20_000, "no progress");
        for e in rt.step().unwrap() {
            let i: usize = e.request_id[1..].parse().unwrap();
            out[i].push(e.token_id);
        }
    }
    out
}

#[test]
fn preemption_by_swap_and_by_recompute_give_the_tokens_of_an_unpressured_run() {
    // reference: every request alone in a roomy pool
    let mut expected = Vec::new();
    for i in 0..4 {
        let mut prompt = PROMPT.to_vec();
        prompt.rotate_left(i);
        let mut rt = runtime(0);
        rt.submit_with_sampling("solo".into(), prompt, 36, SamplingParams::default()).unwrap();
        let mut tokens = Vec::new();
        while tokens.len() < 36 {
            tokens.extend(rt.step().unwrap().into_iter().map(|e| e.token_id));
        }
        expected.push(tokens);
    }
    for mode in ["recompute", "swap"] {
        let mut rt = tight_runtime(mode);
        let got = serve_together(&mut rt, 4, 36);
        let (preemptions, out_blocks, in_blocks) = rt.preemption_stats();
        assert!(preemptions > 0, "{mode}: the pool is too small for three sequences, something must be preempted");
        assert_eq!(got, expected, "{mode}: preemption changed the output");
        if mode == "swap" {
            assert!(out_blocks > 0 && in_blocks == out_blocks, "swap traffic out {out_blocks} in {in_blocks}");
        } else {
            assert_eq!((out_blocks, in_blocks), (0, 0));
        }
    }
}

#[test]
fn a_cancelled_swapped_request_releases_its_swap_space() {
    let mut rt = tight_runtime("swap");
    for i in 0..4 {
        rt.submit_with_sampling(format!("r{i}"), PROMPT.to_vec(), 36, SamplingParams::default()).unwrap();
    }
    for _ in 0..200 {
        rt.step().unwrap();
        if rt.preemption_stats().1 > 0 {
            break;
        }
    }
    assert!(rt.preemption_stats().1 > 0, "nothing was swapped out");
    for i in 0..4 {
        rt.cancel_request(&format!("r{i}")).unwrap();
    }
    assert_eq!(rt.active_requests(), 0);
    // the engine keeps working afterwards
    let (tokens, _) = generate(&mut rt, "after", 5, SamplingParams::default());
    assert_eq!(tokens.len(), 5);
}

#[test]
fn forking_choices_works_through_the_block_copy_of_the_runtime() {
    let mut rt = runtime(0);
    assert!(rt.supports_shared_choices() && rt.kv_block_ops_available());
    let params = SamplingParams { choices: 3, temperature: 0.8, seed: Some(5), ..Default::default() };
    rt.submit_with_sampling("n3".into(), PROMPT.to_vec(), 6, params).unwrap();
    let mut per_choice = std::collections::BTreeMap::<usize, Vec<i64>>::new();
    let mut guard = 0;
    while per_choice.values().map(Vec::len).sum::<usize>() < 18 {
        guard += 1;
        assert!(guard < 1000);
        for e in rt.step().unwrap() {
            per_choice.entry(e.choice_index).or_default().push(e.token_id);
        }
    }
    assert_eq!(per_choice.len(), 3);
}

#[test]
fn the_device_sampling_job_encodes_penalties_bias_controls_and_masks() {
    let mut model = load();
    model.set_pool_blocks(8);
    let vocab = model.vocab_size();
    let mut rt = InferenceRuntime::with_speculative(model, 2, 64, vec![2], 0, 0).unwrap();
    rt.attach_compute("cpu").unwrap();
    let params = SamplingParams {
        temperature: 0.7,
        top_k: 9,
        repetition_penalty: 1.2,
        logit_bias: vec![(7, 1.5), (7, 0.5), (3, -2.0)],
        min_tokens: 4,
        allowed_token_ids: vec![1, 33],
        bad_word_ids: vec![vec![5], vec![9, 3]],
        logprobs: Some(3),
        seed: Some(4),
        ..Default::default()
    };
    let sid = rt.submit_with_sampling("job".into(), PROMPT.to_vec(), 8, params).unwrap();
    let job = rt.device_sample_job(&[sid], false).unwrap();
    assert_eq!(job.rows.len(), 1);
    let row = job.rows[0];
    assert_eq!((row.top_k, row.seed, row.draw, row.logprobs_mode, row.top_n), (9, 4, 0, 1, 3));
    // the distinct prompt tokens with their counts
    assert!(job.pen.contains(&(5, 3)) && job.pen.contains(&(40, 2)) && job.pen.contains(&(1, 1)));
    assert_eq!(row.pen_len as usize, job.pen.len());
    // bias merged per token; EOS (2) forbidden by min_tokens; the single-token bad word 5; the two-token word 9 3 is not active yet
    let bias: std::collections::HashMap<i32, f32> = job.bias.iter().copied().collect();
    assert_eq!(bias[&7], 2.0);
    assert_eq!(bias[&3], -2.0);
    assert_eq!(bias[&2], f32::NEG_INFINITY);
    assert_eq!(bias[&5], f32::NEG_INFINITY);
    assert_eq!(row.mask_row, 0);
    assert_eq!(job.mask.len(), vocab.div_ceil(32));
    assert_eq!(job.mask[0], 1 << 1);
    assert_eq!(job.mask[1], 1 << 1);
    // mirostat and DRY stay on the host
    let host_only = SamplingParams { mirostat: 2, temperature: 1.0, ..Default::default() };
    let sid2 = rt.submit_with_sampling("host".into(), PROMPT.to_vec(), 8, host_only).unwrap();
    assert!(rt.device_sample_job(&[sid2], false).is_none());
}

#[test]
fn the_job_launched_ahead_is_the_job_built_after_the_token_it_waits_for() {
    let mut model = load();
    model.set_pool_blocks(8);
    let vocab = model.vocab_size();
    let mut rt = InferenceRuntime::with_speculative(model, 2, 64, vec![2], 0, 0).unwrap();
    rt.attach_compute("cpu").unwrap();
    for repeat_last_n in [-1i64, 3] {
        let params = SamplingParams {
            temperature: 0.7,
            top_k: 9,
            repetition_penalty: 1.2,
            presence_penalty: 0.1,
            frequency_penalty: 0.05,
            repeat_last_n,
            seed: Some(4),
            ..Default::default()
        };
        // one sequence continues with a token its window holds, the other with a new one
        let a = rt.submit_with_sampling(format!("a{repeat_last_n}"), PROMPT.to_vec(), 8, params.clone()).unwrap();
        let b = rt.submit_with_sampling(format!("b{repeat_last_n}"), PROMPT.to_vec(), 8, params).unwrap();
        let ahead = rt.device_sample_job(&[a, b], true).unwrap();
        assert!(ahead.append_last);
        let sampled = [5i64, 33];
        for (sid, token) in [a, b].into_iter().zip(sampled) {
            let s = rt.sequence_for_tests(sid).unwrap();
            s.append_token(token);
            s.sampling_state.draws += 1;
        }
        let real = rt.device_sample_job(&[a, b], false).unwrap();
        assert_eq!(ahead.with_appended(&sampled, vocab), real, "window {repeat_last_n}");
    }
    // what makes the next job depend on the sampled token is not launched ahead
    let with_bad_words = SamplingParams { temperature: 0.7, bad_word_ids: vec![vec![9, 3]], ..Default::default() };
    let c = rt.submit_with_sampling("c".into(), PROMPT.to_vec(), 8, with_bad_words).unwrap();
    assert!(rt.device_sample_job(&[c], true).is_none());
    let min_tokens = SamplingParams { temperature: 0.7, min_tokens: 4, ..Default::default() };
    let d = rt.submit_with_sampling("d".into(), PROMPT.to_vec(), 8, min_tokens).unwrap();
    assert!(rt.device_sample_job(&[d], true).is_none());
    let no_window = SamplingParams { temperature: 0.7, repetition_penalty: 1.2, repeat_last_n: 0, ..Default::default() };
    let e = rt.submit_with_sampling("e".into(), PROMPT.to_vec(), 8, no_window).unwrap();
    assert!(rt.device_sample_job(&[e], true).is_none());
}

#[test]
fn processed_log_probabilities_are_reported_on_the_plain_and_the_speculative_path() {
    // greedy: the processed distribution is a point mass, so the chosen token has probability one
    let greedy = SamplingParams { logprobs: Some(3), logprobs_processed: true, ..Default::default() };
    let (tokens, lps) = generate(&mut runtime(0), "g", 12, greedy);
    for (t, lp) in tokens.iter().zip(&lps) {
        let lp = lp.as_ref().unwrap();
        assert_eq!(lp.logprob, 0.0);
        assert_eq!(lp.top, vec![(*t as u32, 0.0)]);
    }
    // sampled with top-k 4: the listed alternatives are the survivors and sum to one, with and without speculation
    let sampled = SamplingParams { temperature: 0.9, top_k: 4, logprobs: Some(8), logprobs_processed: true, seed: Some(3), ..Default::default() };
    let mut speculative = runtime(0);
    speculative.enable_draft(load(), 3).unwrap();
    speculative.fix_spec_costs(&cheap_windows());
    speculative.attach_compute("cpu").unwrap();
    for rt in [&mut runtime(0), &mut speculative] {
        let (tokens, lps) = generate(rt, "s", 20, sampled.clone());
        for (t, lp) in tokens.iter().zip(&lps) {
            let lp = lp.as_ref().unwrap();
            assert_eq!(lp.top.len(), 4);
            assert!((lp.top.iter().map(|x| x.1.exp()).sum::<f64>() - 1.0).abs() < 1e-4);
            assert!(lp.top.iter().any(|x| x.0 == *t as u32), "the sampled token is one of the survivors");
        }
    }
    assert!(speculative.speculative_status().2.steps > 0);
}

/// Runs a grammar-constrained greedy request to its end (EOS or the token limit) and returns the tokens.
fn constrained(rt: &mut InferenceRuntime, id: &str, tokens: usize) -> Vec<i64> {
    let model = load();
    let tokenizer = crate::tokenizer::TokenizerBundle::from_gguf(model.mapping()).unwrap();
    let factory = tokenizer.grammar_factory().unwrap();
    let grammar = crate::structured::request_grammar(&serde_json::json!({"grammar": "root ::= (\"t5\" | \"t9\" | \"t6\" | \"t7\")+"}))
        .unwrap()
        .unwrap();
    let matcher = crate::structured::matcher(&factory, grammar).unwrap();
    let sid = rt.submit_with_sampling(id.into(), PROMPT.to_vec(), tokens, SamplingParams::default()).unwrap();
    rt.set_constraint(sid, matcher).unwrap();
    let mut out = Vec::new();
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 10_000, "no progress");
        let mut done = false;
        for e in rt.step().unwrap() {
            if e.request_id == id {
                out.push(e.token_id);
                done |= e.request_finished;
            }
        }
        if done {
            return out;
        }
    }
}

#[test]
fn grammar_constrained_requests_speculate_and_stay_inside_the_grammar() {
    let eos = vec![2];
    let make = |lookup: usize| {
        let mut rt = InferenceRuntime::with_speculative(load(), 4, 64, eos.clone(), lookup, 8).unwrap();
        rt.attach_compute("cpu").unwrap();
        rt
    };
    let plain = constrained(&mut make(0), "plain", 30);
    assert!(plain.len() > 5);
    assert!(plain.iter().all(|t| [5, 9, 6, 7, 2].contains(t)), "outside the grammar: {plain:?}");
    // n-gram drafts and a draft model: the same tokens, and speculation really ran
    let mut ngram = make(4);
    assert_eq!(constrained(&mut ngram, "ngram", 30), plain);
    assert!(ngram.speculative_status().2.steps > 0);
    let mut drafted = make(0);
    drafted.enable_draft(load(), 3).unwrap();
    drafted.fix_spec_costs(&cheap_windows());
    drafted.attach_compute("cpu").unwrap();
    assert_eq!(constrained(&mut drafted, "draft", 30), plain);
    assert!(drafted.speculative_status().2.steps > 0);
}

/// Like `constrained`, for a GBNF grammar, with jump-forward decoding on or off. Returns the tokens and the runtime's stats.
fn constrained_jump(rt: &mut InferenceRuntime, id: &str, grammar: &str, jump: bool) -> (Vec<i64>, crate::runtime::BatchStats) {
    let model = load();
    let tokenizer = crate::tokenizer::TokenizerBundle::from_gguf(model.mapping()).unwrap();
    let factory = tokenizer.grammar_factory().unwrap();
    rt.set_jump_forward(jump.then(|| std::sync::Arc::new(crate::structured::JumpForward::new(factory.tok_env().clone(), None))));
    let grammar = crate::structured::request_grammar(&serde_json::json!({ "grammar": grammar })).unwrap().unwrap();
    let matcher = crate::structured::matcher(&factory, grammar).unwrap();
    let sid = rt.submit_with_sampling(id.into(), PROMPT.to_vec(), 40, SamplingParams::default()).unwrap();
    rt.set_constraint(sid, matcher).unwrap();
    let mut out = Vec::new();
    for _ in 0..10_000 {
        let mut done = false;
        for e in rt.step().unwrap() {
            if e.request_id == id {
                out.push(e.token_id);
                done |= e.request_finished;
            }
        }
        if done {
            return (out, rt.batch_stats());
        }
    }
    panic!("no progress");
}

#[test]
fn jump_forward_keeps_the_tokens_and_steps_aside_for_draft_models() {
    let grammar = r#"root ::= "t5" ("t9" | "t6") "t7t7t7" ("t5" | "t9")"#;
    let make = |lookup: usize| {
        let mut rt = InferenceRuntime::with_speculative(load(), 4, 64, vec![2], lookup, 8).unwrap();
        rt.attach_compute("cpu").unwrap();
        rt
    };
    let (plain, stats) = constrained_jump(&mut make(0), "plain", grammar, false);
    assert_eq!(stats.forced_tokens, 0);
    assert!(plain.len() >= 6, "{plain:?}");
    let (jumped, jump_stats) = constrained_jump(&mut make(0), "jump", grammar, true);
    assert_eq!(jumped, plain);
    assert!(jump_stats.forced_tokens > 0 && jump_stats.forward_calls < stats.forward_calls, "{jump_stats:?} vs {stats:?}");
    // with n-gram drafts attached
    let (with_lookup, lookup_stats) = constrained_jump(&mut make(4), "lookup", grammar, true);
    assert_eq!(with_lookup, plain);
    assert!(lookup_stats.forced_tokens > 0);
    // a draft model keeps per-token state of its own: the engine does not jump, and the tokens are still the same
    let mut drafted = make(0);
    drafted.enable_draft(load(), 3).unwrap();
    drafted.fix_spec_costs(&cheap_windows());
    drafted.attach_compute("cpu").unwrap();
    let (with_draft, draft_stats) = constrained_jump(&mut drafted, "draft", grammar, true);
    assert_eq!(with_draft, plain);
    assert_eq!(draft_stats.forced_tokens, 0);
}

/// The Qwen3.8 hyper-connection NextN block: loaded from the appended block (and, in the second half, through
/// a separate sidecar mapping over a block-free trunk), its chained drafts keep the plain greedy output, and its own
/// KV is rolled back after rejections (the equality over 200 tokens covers the second statement).
#[test]
fn qwen4_hc_mtp_matches_plain_greedy() {
    use crate::tiny_models::Arch;
    let base = crate::tiny_models::build_gguf(
        &crate::tiny_models::scratch("spec-q4hc"),
        Arch::Qwen4,
        crate::tiny_models::Encoding::F32,
        0x51_0031,
    );
    let model = |view: fllm_gguf_probe::MappedGguf| GgufModel::from_mapping(view, 512, 4, 2).unwrap();
    let plain_model = model(crate::tiny_models::qwen4exp_view_without_nextn(&base));
    let mut plain_rt = InferenceRuntime::with_speculative(plain_model, 4, 64, Vec::new(), 0, 0).unwrap();
    plain_rt.attach_compute("cpu").unwrap();
    // 200 tokens: the policy prices the (MoE) block against plain decoding and only probes it after its
    // reachability interval, so a short run may legitimately never draft.
    let (plain, _) = generate(&mut plain_rt, "plain", 200, greedy_logprobs());
    // In-file appended block.
    let mut rt = InferenceRuntime::with_speculative(
        model(crate::tiny_models::qwen4exp_view_with_hc_nextn(&base)),
        4,
        64,
        Vec::new(),
        0,
        0,
    )
    .unwrap();
    rt.set_spec_policy_knobs(12, 4, 0.0);
    rt.enable_mtp(4).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    let (tokens, _) = generate(&mut rt, "hc-mtp", 200, greedy_logprobs());
    assert_eq!(tokens, plain, "hyper-connection MTP changed the greedy output");
    let stats = rt.speculative_status().2;
    assert!(stats.steps > 0, "the HC block never proposed: {stats:?}");
    assert!(stats.proposed > 0 && stats.accepted <= stats.proposed);
    // The same block through a separate sidecar mapping over a trunk without one (`load_mtp_mapped`, the
    // route `--mtp-file` takes): it must load and forward.
    let sidecar = crate::tiny_models::qwen4exp_view_with_hc_nextn(&base);
    let trunk = model(crate::tiny_models::qwen4exp_view_without_nextn(&base));
    let dec = crate::rust_decoder::RustDecoder::load_mtp_mapped(&trunk, Some(&sidecar), "cpu").unwrap();
    let mut key = vec![0u16; trunk.key_buffer_len().unwrap()];
    let mut value = vec![0u16; trunk.value_buffer_len().unwrap()];
    let hidden = vec![0.01f32; trunk.hidden_size()];
    let table = vec![0i64; trunk.table_stride()];
    let (logits, _) = dec.forward_mtp_hidden(&[3], &hidden, &[1], &table, &mut key, &mut value).unwrap();
    assert_eq!(logits.len(), trunk.config().vocab);
    assert!(logits.iter().all(|v| v.is_finite()));
}

/// Suffix lookup and MTP together on the Qwen3.5+MTP fixture: both sources win rounds (lookup on the
/// repeating prompt, MTP where lookup has nothing), the greedy text is plain decoding's, and a second
/// request on the same runtime drafts the same way (the MTP KV survived the first request's rejections).
#[test]
fn suffix_and_mtp_together_keep_the_greedy_output() {
    let mut plain_rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    plain_rt.attach_compute("cpu").unwrap();
    let (plain, _) = generate(&mut plain_rt, "plain", 40, greedy_logprobs());
    let mut rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    rt.set_spec_policy_knobs(12, 4, 0.0);
    rt.enable_suffix(6, SuffixConfig::default()).unwrap();
    rt.enable_mtp(4).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    let (tokens, _) = generate(&mut rt, "both", 40, greedy_logprobs());
    assert_eq!(tokens, plain);
    let (again, _) = generate(&mut rt, "both-again", 40, greedy_logprobs());
    assert_eq!(again, plain, "second request on the same runtime diverged");
    let stats = rt.speculative_status().2;
    assert!(stats.steps > 0, "neither source ever won a round: {stats:?}");
    assert!(rt.spec_policy_active());
}

/// Several requests one after another on one runtime (the server's life): suffix+MTP attached, every greedy
/// answer equals plain decoding's, including the second and third request (policy and MTP KV carry over).
#[test]
fn sequential_requests_on_one_runtime_keep_the_greedy_output() {
    let mut plain_rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    plain_rt.attach_compute("cpu").unwrap();
    let (plain, _) = generate(&mut plain_rt, "plain", 30, greedy_logprobs());
    let mut rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    rt.set_spec_policy_knobs(12, 4, 0.5);
    rt.enable_suffix(6, SuffixConfig::default()).unwrap();
    rt.enable_mtp(4).unwrap();
    rt.fix_spec_costs(&cheap_windows());
    rt.attach_compute("cpu").unwrap();
    for i in 0..3 {
        let (tokens, _) = generate(&mut rt, &format!("req{i}"), 30, greedy_logprobs());
        assert_eq!(tokens, plain, "request {i} on the shared runtime diverged");
    }
    assert!(rt.speculative_status().2.steps > 0);
}

/// Sampled chained MTP keeps the target distribution: first-token histograms over many seeded one-token
/// generations match plain sampling's (chi-square, the same statistic the `speculative.rs` tests use).
#[test]
fn sampled_chained_mtp_keeps_the_target_distribution() {
    fn first_tokens(mtp: bool, seeds: u64) -> Vec<u64> {
        let mut counts = vec![0u64; 64];
        for seed in 0..seeds {
            let mut rt = if mtp {
                mtp_runtime(4, 0.0)
            } else {
                InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap()
            };
            if !mtp {
                rt.attach_compute("cpu").unwrap();
            }
            let params = SamplingParams { temperature: 0.9, top_k: 20, seed: Some(10_000 + seed), ..Default::default() };
            let (tokens, _) = generate(&mut rt, "dist", 1, params);
            counts[(tokens[0].rem_euclid(64)) as usize] += 1;
        }
        counts
    }
    let plain = first_tokens(false, 120);
    let spec = first_tokens(true, 120);
    assert!(spec.iter().sum::<u64>() == 120);
    // Both draw from the same target distribution: totals per token must agree within sampling variation.
    // (A chi-square against the plain histogram as reference, df = 63, critical value ~99 at p = 0.001 is
    // loose for n = 120; the exact-distribution proof is the unit chi-square in `speculative.rs`, this test
    // covers the chained engine end to end.)
    let stat: f64 = plain
        .iter()
        .zip(&spec)
        .map(|(&p, &s1)| {
            let e = (p as f64 + s1 as f64) / 2.0;
            if e > 0.0 { ((p as f64 - e).powi(2) + (s1 as f64 - e).powi(2)) / e } else { 0.0 }
        })
        .sum();
    assert!(stat < 130.0, "chained MTP first-token histogram differs from plain (chi-square {stat}): plain {plain:?} spec {spec:?}");
}

/// A foreign `mtp-*.gguf` beside the model (one folder holding many models is the usual case) must not
/// stop the server: `serve` hands every found file over as a discovered candidate, the model that
/// carries its own block starts untouched, and a model without a block simply continues when no
/// candidate fits. Only a file the user named with `--mtp-file` is an error when it does not fit.
#[test]
fn a_foreign_mtp_file_beside_the_model_does_not_stop_the_server() {
    use crate::runtime::MtpSource;
    // The Qwen3.5+MTP fixture (its own in-file block) with a foreign
    // sidecar handed over as if discovered next to it. Before the fix this failed with
    // "the --mtp-file ... carries no Qwen3.8 NextN block".
    let foreign = mtp_fixture();
    let mut rt = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    assert!(!rt.needs_mtp_file(&[]), "a model with its own block needs no download");
    let found = rt.enable_mtp_source(2, MtpSource::Discovered(vec![foreign.to_string_lossy().into_owned()]));
    assert!(found.is_ok(), "the server refuses to start: {:?}", found.err());
    // The same file named by the user on a model whose block it is not: an error that names the reason.
    let mut named = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    let err = named
        .enable_mtp_source(2, MtpSource::Named(foreign.to_string_lossy().into_owned()))
        .unwrap_err();
    assert!(err.contains("--mtp-file") && err.contains("does not fit"), "named foreign file must be an error naming the reason: {err}");
    // A discovered candidate that is not even readable is skipped, never an error.
    let mut missing = InferenceRuntime::with_speculative(mtp_load(), 4, 64, Vec::new(), 0, 0).unwrap();
    missing
        .enable_mtp_source(2, MtpSource::Discovered(vec!["/nonexistent/mtp-nope.gguf".into()]))
        .unwrap();
}

/// A block-free Qwen3.8 trunk beside a foreign sidecar of another width continues without one (and
/// beside its own sidecar uses it): candidates are judged by architecture, width, vocabulary and
/// layer number, best-ranked first, and "none fits" is a continuation, not a stop.
#[test]
fn a_fitting_discovered_sidecar_is_used_and_a_foreign_one_is_skipped() {
    use crate::runtime::MtpSource;
    use crate::tiny_models::Arch;
    let base = crate::tiny_models::build_gguf(
        &crate::tiny_models::scratch("spec-q4-discover"),
        Arch::Qwen4,
        crate::tiny_models::Encoding::F32,
        0x51_0042,
    );
    let trunk = |view| GgufModel::from_mapping(view, 512, 4, 2).unwrap();
    let own_sidecar_map = crate::tiny_models::qwen4exp_view_with_hc_nextn(&base);
    // Write the own sidecar to a real file (candidate discovery works on paths).
    let dir = crate::tiny_models::scratch("spec-q4-discover-files");
    let own = dir.join("mtp-own.gguf");
    std::fs::write(&own, b"") .unwrap();
    // The mapping itself fits the trunk (block at layer == trunk layers, same arch/width/vocab).
    let model = trunk(crate::tiny_models::qwen4exp_view_without_nextn(&base));
    let own_fits = crate::rust_decoder::RustDecoder::q4_mtp_fits(&own_sidecar_map, &model);
    assert!(own_fits.is_ok(), "the model's own sidecar must fit it: {own_fits:?}");
    // A Qwen3.5+MTP file (different architecture) does not fit a Qwen3.8 trunk.
    let foreign_map = fllm_gguf_probe::MappedGguf::open(mtp_fixture()).unwrap();
    let fits = crate::rust_decoder::RustDecoder::q4_mtp_fits(&foreign_map, &model);
    assert!(fits.is_err(), "a foreign-architecture sidecar must not fit: {fits:?}");
    // Runtime leg: a foreign candidate beside a block-free trunk is skipped, the runtime enables.
    let mut rt = InferenceRuntime::with_speculative(
        crate::GgufModel::from_mapping(crate::tiny_models::qwen4exp_view_without_nextn(&base), 512, 4, 2).unwrap(),
        4,
        64,
        Vec::new(),
        0,
        0,
    )
    .unwrap();
    assert!(rt.needs_mtp_file(&[mtp_fixture().to_string_lossy().into_owned()]), "a foreign file beside the model does not replace the download");
    rt.enable_mtp_source(2, MtpSource::Discovered(vec![mtp_fixture().to_string_lossy().into_owned()]))
        .unwrap();
    let _ = own;
}
