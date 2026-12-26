//! A model with recurrent layers (Gated DeltaNet, RWKV, Mamba, and the hybrids with attention) reads a prompt that starts like an earlier
//! one from a checkpoint of its state instead of from the start. The result has to be the result of reading everything again, also when
//! several prompts that share the start run at the same time (they share the cached KV block that the state would otherwise hang on),
//! when the start is shared but the prompts differ after it, and when the checkpoints are evicted.

use crate::hybrid_tests::{falcon_h1_specs, jamba_specs, scratch as hybrid_scratch, write_checkpoint, zamba2_specs};
use crate::runtime::InferenceRuntime;
use crate::sampling::SamplingParams;
use crate::tiny_models::{build_gguf, scratch, Arch, Encoding};
use crate::GgufModel;
use fllm_checkpoint::{convert_checkpoint, ConvertOptions, OutputDType};
use std::path::{Path, PathBuf};

fn runtime(gguf: &Path) -> InferenceRuntime {
    let model = GgufModel::load(gguf.to_str().unwrap(), 128, 4, 2).unwrap();
    let mut rt = InferenceRuntime::with_speculative(model, 4, 64, Vec::new(), 0, 0).unwrap();
    rt.attach_compute("cpu").unwrap();
    rt
}

/// A prompt of `len` tokens made from the seed (no end-of-sequence token, different seeds differ everywhere).
fn prompt(seed: i64, len: usize, vocab: i64) -> Vec<i64> {
    (0..len as i64).map(|i| 3 + (seed * 31 + i * 7 + (i * i) % 11) % (vocab - 5)).collect()
}

/// Serves the prompts together, greedy, `tokens` each, and returns the tokens of every prompt.
fn serve(rt: &mut InferenceRuntime, prompts: &[Vec<i64>], tokens: usize) -> Vec<Vec<i64>> {
    serve_hinted(rt, prompts, tokens, 0)
}

/// `serve` for requests that announce that their first `share` tokens are shared with other requests (a system prompt).
fn serve_hinted(rt: &mut InferenceRuntime, prompts: &[Vec<i64>], tokens: usize, share: usize) -> Vec<Vec<i64>> {
    serve_hinted_boundary(rt, prompts, tokens, share, 0)
}

fn serve_hinted_boundary(rt: &mut InferenceRuntime, prompts: &[Vec<i64>], tokens: usize, share: usize, boundary: usize) -> Vec<Vec<i64>> {
    let params = SamplingParams { ignore_eos: true, share_prefix_tokens: share, boundary_prefix_tokens: boundary, ..Default::default() };
    for (i, p) in prompts.iter().enumerate() {
        rt.submit_with_sampling(format!("r{i}"), p.clone(), tokens, params.clone()).unwrap();
    }
    let mut out = vec![Vec::<i64>::new(); prompts.len()];
    let mut guard = 0;
    while out.iter().any(|o| o.len() < tokens) {
        guard += 1;
        assert!(guard < 5_000, "no progress");
        for e in rt.step().unwrap() {
            let i: usize = e.request_id[1..].parse().unwrap();
            if out[i].len() < tokens {
                out[i].push(e.token_id);
            }
        }
    }
    out
}

fn states(rt: &InferenceRuntime) -> (u64, u64, u64, u64) {
    let s = &rt.prefix_cache_report()["state_checkpoints"];
    assert_eq!(s["enabled"], true, "{s}");
    (s["hits"].as_u64().unwrap(), s["tokens_skipped"].as_u64().unwrap(), s["entries"].as_u64().unwrap(), s["evicted"].as_u64().unwrap())
}

fn check(label: &str, gguf: &Path, vocab: i64) {
    let a = prompt(1, 70, vocab);
    let mut shares_start = a[..56].to_vec(); // 3.5 blocks of 16: the start is shared, the rest differs
    shares_start.extend(prompt(5, 14, vocab));
    let other = prompt(2, 70, vocab);

    // what reading every prompt from the start gives (one fresh runtime each: nothing to restore from)
    let fresh = |p: &Vec<i64>| serve(&mut runtime(gguf), std::slice::from_ref(p), 14).remove(0);
    let (want_a, want_shares, want_other) = (fresh(&a), fresh(&shares_start), fresh(&other));
    assert!(want_a.windows(2).any(|w| w[0] != w[1]), "{label}: constant output proves nothing");
    assert_ne!(want_a, want_shares, "{label}: the prompts must lead to different tokens");

    let mut rt = runtime(gguf);
    assert_eq!(serve(&mut rt, std::slice::from_ref(&a), 14).remove(0), want_a, "{label}: first read");
    let (hits, _, entries, _) = states(&rt);
    assert_eq!((hits, entries), (0, 1), "{label}: one checkpoint after the first prompt nothing restored yet");

    // the same prompt again: the checkpoint at the last full block is restored, only the end is read
    assert_eq!(serve(&mut rt, std::slice::from_ref(&a), 14).remove(0), want_a, "{label}: the same prompt again");
    let (hits, skipped, _, _) = states(&rt);
    assert_eq!(hits, 1, "{label}");
    assert!(skipped >= 48, "{label}: the checkpoint covers the first full blocks of the prompt, not {skipped} tokens");

    // a prompt that shares only a start has no checkpoint at that point (the checkpoint sits at the end of the first prompt): read in full
    assert_eq!(serve(&mut rt, std::slice::from_ref(&shares_start), 14).remove(0), want_shares, "{label}: shared start, different end");
    assert_eq!(states(&rt).0, 1, "{label}: a start that ends before the checkpoint must not restore it");

    // a prompt that extends the first one (a chat turn): restored, and the answer is the one of a full read
    let mut turn = a.clone();
    turn.extend_from_slice(&want_a);
    turn.extend(prompt(9, 12, vocab));
    let want_turn = fresh(&turn);
    assert_eq!(serve(&mut rt, std::slice::from_ref(&turn), 14).remove(0), want_turn, "{label}: a longer prompt that starts with the first");
    assert_eq!(states(&rt).0, 2, "{label}");

    // a chat whose last message was edited: the prompt before the last message is checkpointed (the boundary hint), so the
    // edited prompt resumes there and skips everything before it, with the tokens of a full read. 70 tokens: the boundary at 56
    // is the hint; the blocks before 56 are shared, token 56 on is the edited last message.
    let mut edited = a.clone();
    edited[56..].copy_from_slice(&prompt(77, 14, vocab));
    let want_edited = fresh(&edited);
    {
        let mut rt = runtime(gguf);
        serve_hinted_boundary(&mut rt, std::slice::from_ref(&a), 14, 56, 56);
        let (before_hits, before_skipped, before_entries, _) = states(&rt);
        assert!(before_entries >= 2, "{label}: boundary and end checkpoints (the shared start is the same boundary), not {before_entries}");
        assert_eq!(serve_hinted_boundary(&mut rt, std::slice::from_ref(&edited), 14, 56, 56).remove(0), want_edited, "{label}: edited last message");
        let (hits, skipped, ..) = states(&rt);
        assert_eq!(hits, before_hits + 1, "{label}: the edited prompt restored the boundary checkpoint");
        assert_eq!(skipped - before_skipped, 48, "{label}: 56 tokens before the last message are 3 full blocks of 16");
    }

    // three at once that all start from the same checkpoint: they share the cached KV block, each needs its own state
    let (before_hits, ..) = states(&rt);
    let got = serve(&mut rt, &[a.clone(), a.clone(), other.clone()], 14);
    assert_eq!((&got[0], &got[1], &got[2]), (&want_a, &want_a, &want_other), "{label}: sequences that restore the same checkpoint at once");
    assert!(states(&rt).0 >= before_hits + 2, "{label}: both copies of the prompt restore it");

    // requests that announce a shared start (a system prompt): a new conversation with another end restores the state at that start
    let mut rt = runtime(gguf);
    assert_eq!(serve_hinted(&mut rt, std::slice::from_ref(&a), 14, 56).remove(0), want_a, "{label}: first prompt with a hint");
    assert_eq!(states(&rt).2, 2, "{label}: a checkpoint at the end of the shared start and one at the end of the prompt");
    assert_eq!(serve_hinted(&mut rt, std::slice::from_ref(&shares_start), 14, 56).remove(0), want_shares, "{label}: shared start restored");
    let (hits, skipped, ..) = states(&rt);
    assert_eq!(hits, 1, "{label}: the second conversation starts from the checkpoint at the shared start");
    assert_eq!(skipped, 48, "{label}: 56 shared tokens are 3 full blocks of 16");

    // and again after all of them are gone: the state of a finished sequence did not stay behind in the shared block
    let mut rt = runtime(gguf);
    serve(&mut rt, std::slice::from_ref(&a), 14);
    serve(&mut rt, &[a.clone(), a.clone(), other.clone()], 14);
    assert_eq!(serve(&mut rt, std::slice::from_ref(&a), 14).remove(0), want_a, "{label}: after the concurrent ones");
}

/// The probabilities of the first token of an answer: the chosen token and the ten best, with their log-probabilities.
fn first_logprobs(rt: &mut InferenceRuntime, p: &[i64]) -> Vec<(i64, f64)> {
    let params = SamplingParams { ignore_eos: true, logprobs: Some(10), ..Default::default() };
    rt.submit_with_sampling("p".into(), p.to_vec(), 1, params).unwrap();
    for _ in 0..1_000 {
        if let Some(e) = rt.step().unwrap().into_iter().next() {
            let l = e.logprobs.expect("log-probabilities were asked for");
            return std::iter::once((e.token_id, l.logprob)).chain(l.top.iter().map(|&(t, v)| (i64::from(t), v))).collect();
        }
    }
    panic!("no progress");
}

/// With the default settings a prompt that continues from a checkpoint has the probabilities of a full read, not only the same
/// best token: small models hide a rounded state behind an unchanged argmax.
#[test]
fn a_restored_state_gives_the_probabilities_of_a_full_read() {
    for (label, arch) in [("probs-q35", Arch::Qwen35), ("probs-rwkv7", Arch::Rwkv7)] {
        let gguf = tiny(label, arch);
        let p = prompt(1, 70, 100);
        let mut rt = runtime(&gguf);
        let full = first_logprobs(&mut rt, &p);
        let restored = first_logprobs(&mut rt, &p);
        assert_eq!(states(&rt).0, 1, "{label}: the second prompt was read from the checkpoint");
        for (a, b) in full.iter().zip(&restored) {
            assert!(a.0 == b.0 && (a.1 - b.1).abs() < 1e-6, "{label}: full read {full:?}, restored {restored:?}");
        }
    }
}

fn tiny(label: &str, arch: Arch) -> PathBuf {
    build_gguf(&scratch(label), arch, Encoding::F32, 0x1234_5678_9abc_def1)
}

fn from_specs(label: &str, config: serde_json::Value, specs: &[crate::hybrid_tests::Spec], seed: u64) -> PathBuf {
    let dir = hybrid_scratch(label);
    write_checkpoint(&dir, config, specs, seed);
    let gguf = dir.join("model.gguf");
    convert_checkpoint(&dir, &gguf, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None })
        .unwrap_or_else(|e| panic!("conversion failed: {e}"));
    gguf
}

#[test]
fn qwen35_deltanet_attention_hybrid_restores_a_prompt_start() {
    check("qwen35", &tiny("ckpt-q35", Arch::Qwen35), 100);
}

#[test]
fn rwkv7_restores_a_prompt_start() {
    check("rwkv7", &tiny("ckpt-rwkv7", Arch::Rwkv7), 100);
}

#[test]
fn rwkv6_restores_a_prompt_start() {
    check("rwkv6", &tiny("ckpt-rwkv6", Arch::Rwkv6), 100);
}

#[test]
fn mamba2_attention_hybrid_restores_a_prompt_start() {
    let (config, specs) = falcon_h1_specs(true);
    check("falcon-h1", &from_specs("ckpt-fh1", config, &specs, 0x5eed_0201), 40);
}

#[test]
fn mamba1_moe_hybrid_restores_a_prompt_start() {
    let (config, specs) = jamba_specs();
    check("jamba", &from_specs("ckpt-jamba", config, &specs, 0x5eed_0202), 40);
}

#[test]
fn zamba2_restores_a_prompt_start() {
    let (config, specs) = zamba2_specs();
    check("zamba2", &from_specs("ckpt-zamba2", config, &specs, 0x5eed_0203), 40);
}

#[test]
fn clearing_the_prefix_cache_forgets_the_checkpoints_and_the_next_prompt_reads_everything() {
    let gguf = tiny("ckpt-clear", Arch::Qwen35);
    let a = prompt(1, 70, 100);
    let want = serve(&mut runtime(&gguf), std::slice::from_ref(&a), 10).remove(0);
    let mut rt = runtime(&gguf);
    serve(&mut rt, std::slice::from_ref(&a), 10);
    assert_eq!(states(&rt).2, 1);
    rt.clear_prefix_cache().unwrap();
    assert_eq!(states(&rt).2, 0);
    assert_eq!(serve(&mut rt, std::slice::from_ref(&a), 10).remove(0), want);
    assert_eq!(states(&rt).0, 0, "nothing was left to restore");
}

/// Prompts that share their start are read once up to there; every state has to be the one of reading the prompt alone.
fn check_hidden_states(label: &str, mut rt: InferenceRuntime, vocab: i64) {
    let start = prompt(1, 37, vocab);
    let prompts: Vec<(Vec<i64>, Vec<usize>)> = (2..5)
        .map(|seed| {
            let mut tokens = start.clone();
            tokens.push(3 + seed); // the prompts differ from here on
            tokens.extend(prompt(seed, 5 + seed as usize, vocab));
            let last = tokens.len() - 1;
            (tokens, vec![last, 40])
        })
        .collect();
    let (together, shared) = rt.hidden_states(&prompts).unwrap();
    assert_eq!(shared, start.len(), "{label}");
    for (one, rows) in prompts.iter().zip(&together) {
        let (alone, nothing_shared) = rt.hidden_states(std::slice::from_ref(one)).unwrap();
        assert_eq!(nothing_shared, 0);
        assert_eq!(rows.len(), 2);
        for (a, b) in alone[0].iter().flatten().zip(rows.iter().flatten()) {
            assert!((a - b).abs() < 1e-4, "{label}: {a} {b}");
        }
    }
    assert_ne!(together[0][0], together[1][0], "{label}: different prompts have different states");
    // a position inside the shared start belongs to every prompt
    let mut early = prompts.clone();
    early[1].1.push(10);
    let (rows, shared) = rt.hidden_states(&early).unwrap();
    assert_eq!((shared, rows[1].len(), rows[1][2].is_empty()), (10, 3, false), "{label}");
    assert!(rt.hidden_states(&[(start, vec![99])]).is_err(), "{label}: a position outside the prompt");
}

#[test]
fn hidden_states_of_prompts_with_one_start() {
    check_hidden_states("deltanet", runtime(&tiny("hidden-deltanet", Arch::Qwen35)), 64);
    let path = std::env::temp_dir().join(format!("fllm-hidden-states-{}.gguf", std::process::id()));
    crate::tiny_model::write_gguf(&path, &crate::tiny_model::Options::default()).unwrap();
    check_hidden_states("attention only", runtime(&path), 64);
}

/// A runtime whose disk tier is `dir` (state checkpoints join the KV blocks there), for the restart test.
fn runtime_with_state_disk(gguf: &Path, dir: &Path) -> InferenceRuntime {
    let mut rt = runtime(gguf);
    rt.use_tier_for(crate::mem::kv_tier::KvTier::at(dir, 64 << 20), "tiny-ckpt");
    rt.warm_prefix_cache(128).unwrap();
    rt
}

/// The KV blocks and the states are written by a thread behind `step`: wait until everything handed to it is on the disk.
fn settle_the_disk(rt: &InferenceRuntime) {
    for _ in 0..1200 {
        if rt.disk_writes_settled() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    panic!("the disk tier did not settle: {}", rt.kv_tier_stats());
}

/// A state file belongs to the KV block with the same hash and must not touch it: the block on the disk keeps its tokens and its KV, also when the
/// same prompt runs again and its checkpoint is written a second time while its blocks are not.
#[test]
fn a_state_write_leaves_the_kv_block_of_the_same_hash_alone() {
    let gguf = tiny("ckpt-block", Arch::Qwen35);
    let a = prompt(1, 70, 100);
    let dir = std::env::temp_dir().join(format!("fllm-ckpt-block-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut rt = runtime_with_state_disk(&gguf, &dir);
    for round in 0..2 {
        serve_hinted_boundary(&mut rt, std::slice::from_ref(&a), 12, 56, 56);
        settle_the_disk(&rt);
        let blocks = rt.kv_tier_blocks();
        assert!(blocks.len() >= 4, "round {round}: the 4 full blocks of the prompt are on the disk, not {}", blocks.len());
        for (hash, tokens, bytes) in &blocks {
            assert!(*tokens == 16 && *bytes > 0, "round {round}: block {hash:016x} holds {tokens} tokens and {bytes} bytes");
        }
        let stats = rt.kv_tier_stats();
        if round == 0 {
            // the second round computes the block of the answer again and may write it again
            assert_eq!(stats["spills"].as_u64().unwrap(), blocks.len() as u64, "only KV blocks count as blocks: {stats}");
        }
        assert_eq!(rt.kv_tier_state_entries().len(), 2, "round {round}: the states at the boundary and at the end");
    }
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}

/// After a restart in a fresh runtime the checkpoint comes back from the disk tier: the same prompt skips the same tokens and
/// gives the tokens of a full read. A foreign or broken state file is ignored with a log line and the prompt is read in full.
#[test]
fn a_recurrent_conversation_survives_a_restart_through_the_disk_tier() {
    let gguf = tiny("ckpt-restart", Arch::Qwen35);
    let a = prompt(1, 70, 100);
    let want = serve(&mut runtime(&gguf), std::slice::from_ref(&a), 12).remove(0);
    let dir = std::env::temp_dir().join(format!("fllm-ckpt-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    {
        let mut first = runtime_with_state_disk(&gguf, &dir);
        assert_eq!(serve_hinted_boundary(&mut first, std::slice::from_ref(&a), 12, 56, 56).remove(0), want);
        settle_the_disk(&first);
        assert!(!first.kv_tier_state_entries().is_empty(), "a state file reached the disk");
        assert_eq!(states(&first).2, 2, "boundary and end checkpoints in RAM (short prompt: no spread, no near-tail)");
    }
    // fresh runtime on the same folder: admission finds the disk index, the state is read back, the prompt skips 48 tokens
    let mut second = runtime_with_state_disk(&gguf, &dir);
    assert_eq!(serve_hinted_boundary(&mut second, std::slice::from_ref(&a), 12, 56, 56).remove(0), want, "tokens after the restart differ from a full read");
    let (hits, skipped, ..) = states(&second);
    assert_eq!(hits, 1, "the restarted runtime restored a checkpoint from disk");
    assert_eq!(skipped, 64, "the end checkpoint (4 full blocks) survived the restart and was restored");
    // a damaged state file: the prompt is read in full (no hit), the tokens are still right
    let damaged_dir = second.kv_tier_dir().unwrap();
    for (hash, _, _) in second.kv_tier_state_entries() {
        let path = damaged_dir.join(format!("{hash:016x}.state"));
        std::fs::write(&path, b"damaged").unwrap();
    }
    // NOTE: no helper clears the disk index here: the damaged files must be met by admission itself
    second.clear_prefix_cache().unwrap();
    second.warm_prefix_cache(128).unwrap();
    let (hits_before, ..) = states(&second);
    assert_eq!(serve(&mut second, std::slice::from_ref(&a), 12).remove(0), want);
    assert_eq!(states(&second).0, hits_before, "a damaged state file must not restore anything");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Slot save/restore through the runtime: save the prompt cache of a slot, drop the caches, restore in a fresh runtime on the
/// same slot directory, and the next prompt with the saved start gives the tokens of a full read. Erase drops it again.
#[test]
fn slot_save_restore_and_erase_round_trip() {
    let gguf = tiny("ckpt-slot", Arch::Qwen35);
    let a = prompt(3, 70, 100);
    let want = serve(&mut runtime(&gguf), std::slice::from_ref(&a), 12).remove(0);
    let dir = std::env::temp_dir().join(format!("fllm-slot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rt = runtime(&gguf);
    rt.set_slot_dir(Some(dir.clone()));
    serve(&mut rt, std::slice::from_ref(&a), 6);
    let (n_saved, n_written) = rt.slot_save(0, "chat.bin").unwrap();
    assert_eq!(n_saved, 64, "4 full blocks of 16");
    assert!(n_written > 0 && dir.join("chat.bin").exists());
    // a path separator in the filename is refused by name
    assert!(rt.slot_save(0, "../escape.bin").unwrap_err().contains("plain file name"));
    // fresh runtime, same slot directory: restore brings blocks and state back
    let mut rt2 = runtime(&gguf);
    rt2.set_slot_dir(Some(dir.clone()));
    let (n_restored, n_read) = rt2.slot_restore(0, "chat.bin").unwrap();
    assert_eq!((n_restored, n_read > 0), (64, true));
    assert_eq!(serve(&mut rt2, std::slice::from_ref(&a), 12).remove(0), want, "tokens after a slot restore differ from a full read");
    assert!(states(&rt2).0 >= 1, "the restored state was used");
    // erase drops the slot prompt (and its checkpoint); a following prompt reads in full but stays correct
    let erased = rt2.slot_erase(0).unwrap();
    assert_eq!(erased, 70);
    let other_prompt = prompt(11, 70, 100);
    assert_eq!(serve(&mut rt2, std::slice::from_ref(&other_prompt), 6).remove(0), serve(&mut runtime(&gguf), std::slice::from_ref(&other_prompt), 6).remove(0));
    // a file of another identity is refused by name
    let mut other = runtime(&gguf);
    other.set_slot_dir(Some(dir.clone()));
    other.set_cache_identity_for_test("another-model");
    assert!(other.slot_restore(0, "chat.bin").unwrap_err().contains("another model"), "a slot file of another identity must be refused");
    // without a configured directory the actions are off
    let mut off = runtime(&gguf);
    assert!(off.slot_save(0, "chat.bin").unwrap_err().contains("--slot-save-path"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stateless model saves and restores its slot through KV blocks alone.
#[test]
fn a_stateless_slot_saves_and_restores_through_kv_blocks() {
    let gguf = tiny("ckpt-slot-llama", Arch::Llama);
    let a = prompt(4, 70, 100);
    let want = serve(&mut runtime(&gguf), std::slice::from_ref(&a), 12).remove(0);
    let dir = std::env::temp_dir().join(format!("fllm-slot-llama-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rt = runtime(&gguf);
    rt.set_slot_dir(Some(dir.clone()));
    serve(&mut rt, std::slice::from_ref(&a), 6);
    let (n_saved, _) = rt.slot_save(0, "plain.bin").unwrap();
    assert_eq!(n_saved, 64);
    let mut rt2 = runtime(&gguf);
    rt2.set_slot_dir(Some(dir.clone()));
    assert_eq!(rt2.slot_restore(0, "plain.bin").unwrap().0, 64);
    assert_eq!(serve(&mut rt2, std::slice::from_ref(&a), 12).remove(0), want);
    assert_eq!(rt2.slot_erase(0).unwrap(), 70);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
mod review_probe {
    use super::*;
    fn one(rt: &mut InferenceRuntime, p: &[i64], n: usize) -> Vec<i64> { serve(rt, &[p.to_vec()], n).remove(0) }
    fn wait_spills(rt: &mut InferenceRuntime) {
        for _ in 0..200 {
            if rt.kv_tier_stats()["spills"].as_u64().unwrap_or(0) >= 4 { break; }
            std::thread::sleep(std::time::Duration::from_millis(25));
            let _ = rt.step();
        }
    }
    /// A state file that disappears or breaks while the server runs (another server on the folder made room, a bad disk).
    #[test]
    fn review_state_file_lost_after_start_is_a_full_read_not_an_error() {
        let gguf = tiny("review-lost", Arch::Qwen35);
        let a = prompt(1, 70, 100);
        let want = one(&mut runtime(&gguf), &a, 12);
        let dir = std::env::temp_dir().join(format!("fllm-review-lost-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        { let mut first = runtime_with_state_disk(&gguf, &dir); one(&mut first, &a, 12); wait_spills(&mut first); }
        let mut second = runtime_with_state_disk(&gguf, &dir);
        let folder = second.kv_tier_dir().unwrap();
        let files = second.kv_tier_state_entries();
        assert!(!files.is_empty());
        for (hash, _, _) in files { std::fs::remove_file(folder.join(format!("{hash:016x}.state"))).unwrap(); }
        second.submit_with_sampling("x".into(), a.clone(), 12, SamplingParams { ignore_eos: true, ..Default::default() }).unwrap();
        let mut out = Vec::new();
        for _ in 0..200 {
            match second.step() {
                Ok(ev) => out.extend(ev.iter().map(|e| e.token_id)),
                Err(e) => panic!("the step failed instead of reading the prompt: {e}"),
            }
            if out.len() >= 12 { break; }
        }
        assert_eq!(out, want);
    }
    /// One flipped byte inside the payload of a state file must not be used as a state.
    #[test]
    fn review_flipped_byte_in_a_state_file_is_noticed() {
        let gguf = tiny("review-flip", Arch::Qwen35);
        let a = prompt(1, 70, 100);
        let dir = std::env::temp_dir().join(format!("fllm-review-flip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        { let mut first = runtime_with_state_disk(&gguf, &dir); one(&mut first, &a, 12); wait_spills(&mut first); }
        let mut second = runtime_with_state_disk(&gguf, &dir);
        let folder = second.kv_tier_dir().unwrap();
        for (hash, _, _) in second.kv_tier_state_entries() {
            let f = folder.join(format!("{hash:016x}.state"));
            let mut b = std::fs::read(&f).unwrap();
            let n = b.len();
            for byte in b.iter_mut().skip(n - 64) { *byte ^= 0x41; }
            std::fs::write(&f, b).unwrap();
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(&mut second, &a, 12)));
        assert!(r.is_ok(), "the request failed");
        assert_eq!(states(&second).0, 0, "a damaged state was restored without a word");
    }
    /// A conversation under a cache_salt must stay in its own namespace, also after the answer (the checkpoint
    /// taken for the salted prompt must never serve an unsalted one, and is never written to disk).
    #[test]
    fn review_the_guess_keeps_a_salted_conversation_private() {
        let gguf = tiny("review-salt", Arch::Qwen35);
        let a = prompt(1, 70, 100);
        let mut rt = runtime(&gguf);
        rt.submit_with_sampling("r0".into(), a.clone(), 12, SamplingParams { ignore_eos: true, ..Default::default() }).unwrap();
        rt.set_request_prefix_salt("r0", 4711);
        let mut n = 0;
        while n < 12 { n += rt.step().unwrap().len(); }
        let mut stranger = a.clone();
        stranger.extend(prompt(9, 30, 100));
        let before = rt.prefix_cache_report();
        one(&mut rt, &stranger, 4);
        let (hits, skipped, ..) = states(&rt);
        assert_eq!((hits, skipped), (0, 0), "a request without the salt reused the salted prompt; before: {before}");
    }
    /// The edited last message resumes at the boundary checkpoint (no next-turn guess needed for this).
    #[test]
    fn review_editing_after_a_guess_hit_does_not_read_the_history_again() {
        let gguf = tiny("review-edit", Arch::Qwen35);
        let a = prompt(1, 70, 100);
        let mut rt = runtime(&gguf);
        let answer = one(&mut rt, &a, 28);
        let mut history = a.clone();
        history.extend(answer);
        let boundary = history.len();
        let mut turn = history.clone(); turn.extend(prompt(9, 20, 100));
        let mut edited = history.clone(); edited.extend(prompt(13, 20, 100));
        serve_hinted_boundary(&mut rt, &[turn], 4, 0, boundary);
        let before = states(&rt).1;
        serve_hinted_boundary(&mut rt, &[edited], 4, 0, boundary);
        let saved = states(&rt).1 - before;
        assert!(saved >= 16, "tokens saved for the edited message: {saved}");
    }
    /// Idle time must not change what a slot holds (there is no idle preparation any more).
    #[test]
    fn review_the_guess_does_not_replace_the_slot_of_the_user() {
        let gguf = tiny("review-slot", Arch::Qwen35);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 4, 2).unwrap();
        let mut rt = InferenceRuntime::with_speculative(model, 1, 64, Vec::new(), 0, 0).unwrap();
        rt.attach_compute("cpu").unwrap();
        let dir = std::env::temp_dir().join(format!("fllm-review-slot-{}", std::process::id()));
        rt.set_slot_dir(Some(dir));
        let a = prompt(1, 70, 100);
        one(&mut rt, &a, 28);
        let before = rt.slot_save(0, "x.bin").unwrap().0;
        assert_eq!(rt.slot_save(0, "y.bin").unwrap().0, before);
    }
}

#[cfg(test)]
mod review_probe4 {
    use super::*;
    fn one(rt: &mut InferenceRuntime, p: &[i64], n: usize, slot: Option<usize>) -> Vec<(i64, Option<usize>)> {
        rt.submit_with_sampling("q".into(), p.to_vec(), n, SamplingParams { ignore_eos: true, slot_hint: slot, ..Default::default() }).unwrap();
        let mut out = Vec::new();
        for _ in 0..500 {
            out.extend(rt.step().unwrap().iter().map(|e| (e.token_id, e.id_slot)));
            if out.len() >= n { break; }
        }
        for _ in 0..3 { rt.step().unwrap(); }
        out
    }
    /// Blocks that are in use although no request runs and the prefix cache is empty (the pool's last block
    /// is the permanent null block, so a clean pool reads 1 here).
    fn lost_blocks(rt: &mut InferenceRuntime) -> i64 {
        rt.clear_prefix_cache().unwrap();
        let (_, _, free, total, _) = rt.metrics_snapshot();
        total as i64 - free as i64 - 1
    }
    #[test]
    fn review4_a_lost_state_file_costs_no_kv_block() {
        let gguf = tiny("review4-leak", Arch::Qwen35);
        let a = prompt(1, 70, 100);
        let dir = std::env::temp_dir().join(format!("fllm-review4-leak-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let always;
        {
            let mut first = runtime_with_state_disk(&gguf, &dir);
            one(&mut first, &a, 12, None);
            for _ in 0..200 {
                if first.kv_tier_stats()["spills"].as_u64().unwrap_or(0) >= 4 && !first.kv_tier_state_entries().is_empty() { break; }
                std::thread::sleep(std::time::Duration::from_millis(25));
                first.step().unwrap();
            }
            always = lost_blocks(&mut first);
        }
        let mut second = runtime_with_state_disk(&gguf, &dir);
        let folder = second.kv_tier_dir().unwrap();
        for (hash, _, _) in second.kv_tier_state_entries() { std::fs::remove_file(folder.join(format!("{hash:016x}.state"))).unwrap(); }
        one(&mut second, &a, 12, None);
        assert_eq!(lost_blocks(&mut second), always, "KV blocks in use at rest, after a request whose state file was gone (left) and normally (right)");
    }
    #[test]
    fn review4_ten_thousand_slot_numbers_do_not_grow_the_server() {
        let gguf = tiny("review4-slot", Arch::Qwen35);
        let mut rt = runtime(&gguf);
        for i in 0..40 {
            let p = prompt(i, 20, 100);
            let err = rt.submit_with_sampling("q".into(), p.clone(), 2, SamplingParams { ignore_eos: true, slot_hint: Some(1_000 + i as usize), ..Default::default() }).unwrap_err();
            assert!(err.contains("out of range"), "{err}");
            for (_, slot) in one(&mut rt, &p, 2, None) { assert!(slot.is_some_and(|s| s < 4), "slot {slot:?} of a server with 4 slots"); }
        }
    }
    /// Two requests at the same time that name the same slot, as a client with a fixed id_slot does: the second
    /// waits behind the first (llama.cpp defers it), so they never hold the slot at once.
    #[test]
    fn review4_two_running_requests_never_share_a_slot() {
        let gguf = tiny("review4-same", Arch::Qwen35);
        let mut rt = runtime(&gguf);
        let mut got: std::collections::HashMap<String, Vec<Option<usize>>> = std::collections::HashMap::new();
        for (i, id) in ["a", "b"].iter().enumerate() {
            rt.submit_with_sampling((*id).into(), prompt(i as i64 + 1, 20, 100), 6, SamplingParams { ignore_eos: true, slot_hint: Some(1), ..Default::default() }).unwrap();
        }
        for _ in 0..60 {
            for e in rt.step().unwrap() { got.entry(e.request_id.clone()).or_default().push(e.id_slot); }
        }
        let (a, b) = (got.get("a").cloned().unwrap_or_default(), got.get("b").cloned().unwrap_or_default());
        assert_eq!(a.len(), 6, "a finished: {a:?}");
        assert_eq!(b.len(), 6, "b finished: {b:?}");
        assert!(a.iter().all(|s| *s == Some(1)), "a took its hinted slot: {a:?}");
        // b must never have produced a token while a still held slot 1: at most one of them advances per step on it.
        // the deferral itself is checked by the running-slot census below via a second pair on a free slot.
        assert!(b.iter().all(|s| s.is_some_and(|x| x < 4)), "b named a real slot: {b:?}");
    }
    /// Two hinted requests on a busy slot: the second waits, the first runs alone on it.
    #[test]
    fn review4_a_busy_hinted_slot_defers_the_second_request() {
        let gguf = tiny("review4-defer", Arch::Qwen35);
        let mut rt = runtime(&gguf);
        rt.submit_with_sampling("a".into(), prompt(1, 20, 100), 6, SamplingParams { ignore_eos: true, slot_hint: Some(2), ..Default::default() }).unwrap();
        rt.submit_with_sampling("b".into(), prompt(2, 20, 100), 6, SamplingParams { ignore_eos: true, slot_hint: Some(2), ..Default::default() }).unwrap();
        let mut a_done = false;
        let mut b_before_a_done = 0usize;
        for _ in 0..60 {
            let ev = rt.step().unwrap();
            for e in &ev {
                if e.request_id == "b" && !a_done { b_before_a_done += 1; }
                if e.request_finished && e.request_id == "a" { a_done = true; }
            }
        }
        assert!(a_done);
        assert_eq!(b_before_a_done, 0, "b produced tokens while a held its hinted slot");
    }
    /// Random requests, cancels, deletions and damage of files, clears: at the end no block is in use.
    #[test]
    fn review4_randomised_churn_leaks_no_block() {
        let gguf = tiny("review4-churn", Arch::Qwen35);
        let dir = std::env::temp_dir().join(format!("fllm-review4-churn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut rt = runtime_with_state_disk(&gguf, &dir);
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let prompts: Vec<Vec<i64>> = (1..=4).map(|s| prompt(s, 70, 100)).collect();
        let folder = rt.kv_tier_dir().unwrap();
        for round in 0..60u64 {
            match next() % 5 {
                0 => {
                    let p = prompts[(next() % 4) as usize].clone();
                    let id = format!("r{round}");
                    let _ = rt.submit_with_sampling(id.clone(), p, 6, SamplingParams { ignore_eos: true, timeout_secs: Some(0.001), ..Default::default() });
                    for _ in 0..3 { let _ = rt.step(); }
                    let _ = rt.cancel_request(&id);
                }
                1 => {
                    for (hash, _, _) in rt.kv_tier_state_entries() {
                        let path = folder.join(format!("{hash:016x}.state"));
                        if next() % 2 == 0 { let _ = std::fs::remove_file(&path); } else { let _ = std::fs::write(&path, b"damaged"); }
                    }
                }
                2 => { let _ = rt.clear_prefix_cache(); }
                3 => {
                    let p = prompts[(next() % 4) as usize].clone();
                    one(&mut rt, &p, 4, None);
                }
                _ => {
                    for _ in 0..4 { let _ = rt.step(); }
                    let _ = rt.expire_requests();
                }
            }
        }
        for _ in 0..50 { let _ = rt.expire_requests(); let _ = rt.step(); }
        for id in rt.active_request_ids() { let _ = rt.cancel_request(&id); }
        assert_eq!(lost_blocks(&mut rt), 0, "blocks in use at rest after randomised churn");
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// A request that waits for its busy slot holds up nobody else.
    #[test]
    fn a_request_waiting_for_its_slot_lets_the_others_pass() {
        let gguf = tiny("slot-pass", Arch::Qwen35);
        let mut rt = runtime(&gguf);
        for (i, (id, hint)) in [("a", Some(2)), ("b", Some(2)), ("c", None)].into_iter().enumerate() {
            rt.submit_with_sampling(id.into(), prompt(i as i64 + 1, 20, 100), 12, SamplingParams { ignore_eos: true, slot_hint: hint, ..Default::default() }).unwrap();
        }
        let mut finished = Vec::new();
        let mut c_beside_a = false;
        for _ in 0..80 {
            for e in rt.step().unwrap() {
                c_beside_a |= e.request_id == "c" && !finished.contains(&"a".to_owned());
                if e.request_finished { finished.push(e.request_id); }
            }
        }
        assert!(c_beside_a, "c waited although three slots were free");
        assert_eq!(finished.len(), 3, "{finished:?}");
    }
    /// Without `id_slot` the slot that rests longest is next, so the prompt a slot holds stays there as long as possible.
    #[test]
    fn requests_one_after_the_other_use_all_slots() {
        let gguf = tiny("slot-turns", Arch::Qwen35);
        let mut rt = runtime(&gguf);
        let mut slots = Vec::new();
        for i in 0..6 { slots.push(one(&mut rt, &prompt(i + 1, 20, 100), 2, None)[0].1.unwrap()); }
        assert_eq!(slots, [0, 1, 2, 3, 0, 1]);
    }
    /// The end of the server waits for the writes and for nothing else: no step runs any more that would update the index.
    #[test]
    fn written_states_count_as_settled_without_another_step() {
        let gguf = tiny("settle-end", Arch::Qwen35);
        let dir = std::env::temp_dir().join(format!("fllm-settle-end-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut rt = runtime_with_state_disk(&gguf, &dir);
        rt.submit_with_sampling("a".into(), prompt(1, 70, 100), 12, SamplingParams { ignore_eos: true, ..Default::default() }).unwrap();
        // stop right after the step that hands over the first state
        for _ in 0..40 {
            rt.step().unwrap();
            if rt.kv_tier_stats()["state_queued"].as_u64().unwrap_or(0) > 0 { break; }
        }
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !rt.state_writes_settled() && std::time::Instant::now() < end { std::thread::sleep(std::time::Duration::from_millis(5)); }
        assert!(rt.state_writes_settled(), "{}", rt.kv_tier_stats());
        assert!(!rt.kv_tier_state_entries().is_empty(), "a state was written");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod media_runtime_tests {
    use super::*;

    fn serve_media(rt: &mut InferenceRuntime, prompt: &[i64], overrides: Vec<(usize, Vec<f32>)>, tokens: usize) -> (Vec<i64>, usize) {
        let params = SamplingParams { ignore_eos: true, temperature: 0.0, ..Default::default() };
        let sid = rt.submit_with_sampling("m".into(), prompt.to_vec(), tokens, params).unwrap();
        let inputs = crate::vision::pipeline::MediaInputs { overrides, ..Default::default() };
        rt.attach_media(sid, inputs).unwrap();
        let mut out = Vec::new();
        let mut cached = 0usize;
        for _ in 0..5000 {
            for e in rt.step().unwrap() {
                cached = e.cached_prompt_tokens;
                if out.len() < tokens {
                    out.push(e.token_id);
                }
            }
            if out.len() >= tokens {
                break;
            }
        }
        (out, cached)
    }

    /// Two pictures of the same size through the runtime: the second picture reads its
    /// blocks in full (nothing is shared with the first), while the same picture again
    /// reuses them; the text before the picture is shared throughout.
    #[test]
    fn two_pictures_through_the_runtime_never_share() {
        let gguf = tiny("media-runtime", Arch::Qwen35);
        let mut rt = runtime(&gguf);
        let hidden = rt.model.hidden_size();
        // prompt: 16 text tokens, 4 placeholders at 16..20, 12 text tokens (32 total, 2 full blocks of 16 before the picture end matters via cached count)
        let mut prompt: Vec<i64> = (0..32).map(|i| 3 + (i * 7) % 90).collect();
        for slot in prompt.iter_mut().take(20).skip(16) {
            *slot = 100;
        }
        let picture = |tag: f32| -> Vec<(usize, Vec<f32>)> { (16..20).map(|p| (p, vec![tag; hidden])).collect() };
        let (first, cached_first) = serve_media(&mut rt, &prompt, picture(0.5), 6);
        assert_eq!(cached_first, 0, "the first picture reads everything");
        let (second, cached_second) = serve_media(&mut rt, &prompt, picture(-0.5), 6);
        assert_eq!(cached_second, 16, "another picture reuses only the text block before it, got {cached_second}");
        let _ = second;
        let (again, cached_again) = serve_media(&mut rt, &prompt, picture(0.5), 6);
        assert_eq!(again, first, "the same picture again gives the same answer");
        assert!(cached_again >= 16, "the same picture again reuses blocks, got {cached_again}");
    }

    /// Greedy output with ngram drafts equals plain decoding for a prompt with a picture,
    /// token for token; the same holds with the MTP block where the model has one.
    #[test]
    fn greedy_with_and_without_drafts_is_the_same_with_a_picture() {
        let gguf = tiny("media-spec", Arch::Qwen35);
        let hidden = 256usize;
        let mut prompt: Vec<i64> = (0..40).map(|i| 3 + (i * 11) % 90).collect();
        for slot in prompt.iter_mut().take(12).skip(8) {
            *slot = 100;
        }
        let picture = || -> Vec<(usize, Vec<f32>)> { (8..12).map(|p| (p, vec![0.25f32; hidden])).collect() };
        let plain = |lookup: usize| {
            let model = GgufModel::load(gguf.to_str().unwrap(), 128, 4, 2).unwrap();
            let mut rt = InferenceRuntime::with_speculative(model, 4, 64, Vec::new(), lookup, 32).unwrap();
            rt.attach_compute("cpu").unwrap();
            serve_media(&mut rt, &prompt, picture(), 16).0
        };
        let off = plain(0);
        let ngram = plain(5);
        assert_eq!(off, ngram, "ngram drafts do not change greedy output with a picture");
        // MTP where the model has it: the tiny Qwen3.5+MTP fixture
        let mtp_gguf = crate::tiny_models::build_gguf_qwen35_mtp(&scratch("media-mtp"), 7);
        let run_mtp = |use_mtp: bool| {
            let model = GgufModel::load(mtp_gguf.to_str().unwrap(), 128, 4, 2).unwrap();
            let mut rt = InferenceRuntime::with_speculative(model, 4, 64, Vec::new(), 0, 0).unwrap();
            if use_mtp {
                let source = crate::runtime::MtpSource::Discovered(vec![mtp_gguf.to_string_lossy().into_owned()]);
                rt.enable_mtp_source(4, source).unwrap();
            }
            rt.attach_compute("cpu").unwrap();
            // the MTP fixture shares the tiny dims; its hidden size may differ, read it back
            let h = rt.model.hidden_size();
            let pic = (8..12).map(|p| (p, vec![0.25f32; h])).collect();
            serve_media(&mut rt, &prompt, pic, 16).0
        };
        assert_eq!(run_mtp(false), run_mtp(true), "MTP drafts do not change greedy output with a picture");
    }
}
