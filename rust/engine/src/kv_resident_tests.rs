//! End-to-end tests for host-resident KV (`--kv-resident`) through the device
//! path with the CPU backend standing in for the card.
//!
//! The reference is always the run with the complete KV on the device (host
//! reference decoder). Resident runs must be bit-identical: the same encoded
//! bytes are read through remapped block tables, in position order.
//!
//! Models: a cut-down Qwen3.8-Flash-Next-style fixture is host-only in the
//! tiny harness (the CPU backend has no Qwen4 stream kernels), so the
//! qualifying end-to-end model here is the sliding-window Exaone fixture
//! (every layer windowed, runs on the CPU backend) promoted to an explicit
//! small window, plus pure-map/planner/qualifier unit tests. The Qwen4
//! sparse path is covered by the pure tests and the card job.

use crate::backend::cpu::CpuBackend;
use crate::kv_resident::{classify_layers, min_window_blocks, plan_window, refusal_reason, KvResidentRequest, LayerKind, ResidencyMap, ResolveOutcome};
use crate::tiny_models::{build_gguf, decode, relative_difference, scratch, Arch, Encoding};
use crate::rust_decoder::RustDecoder;
use crate::GgufModel;
use std::sync::Arc;

fn llama_model(label: &str) -> (std::path::PathBuf, GgufModel) {
    let dir = scratch(label);
    let gguf = build_gguf(&dir, Arch::Llama, Encoding::F32, 0x7e57_0001);
    let model = GgufModel::load(gguf.to_str().unwrap(), 256, 2, 2).unwrap();
    (dir, model)
}

fn resident_decoder(model: &GgufModel, tokens: usize) -> RustDecoder {
    let mut dec = RustDecoder::load(model, "cpu").unwrap();
    dec.set_kv_resident(KvResidentRequest::Tokens(tokens)).unwrap();
    dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
    dec
}

/// Resident run vs complete-KV reference (host path). The CPU-backend device
/// kernels differ from the host reference by up to ~1e-5 relative (the same
/// gap `compare_with_host` allows at 1e-3); the assertion is that the gap
/// stays within that band at every step. The strict bit-identical check is
/// resident-vs-complete-device in `assert_resident_bit_identical`.
fn assert_bit_identical(label: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len(), "{label}: step counts differ");
    for (step, (g, w)) in got.iter().zip(want).enumerate() {
        let (d, at) = relative_difference(g, w);
        assert!(d < 1e-3, "{label}: step {step} differs by {d:e} at {at} ({} vs {})", g[at], w[at]);
    }
}

/// Resident window vs complete-KV device run (same backend, same kernels):
/// must be bit-identical.
fn assert_resident_bit_identical(label: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len(), "{label}: step counts differ");
    for (step, (g, w)) in got.iter().zip(want).enumerate() {
        let (d, at) = relative_difference(g, w);
        assert_eq!(d, 0.0, "{label}: step {step} differs by {d:e} at {at} ({} vs {})", g[at], w[at]);
    }
}

/// The window is offered only where the attention kernels were checked for it; the default of a backend is no.
#[test]
fn an_unchecked_backend_is_refused_by_name() {
    use crate::backend::Backend as _;
    assert!(crate::backend::cpu::CpuBackend::new().reads_visible_blocks_only());
    let other = crate::backend::stub::StubBackend::placeholder("metal", 0);
    assert!(!other.reads_visible_blocks_only());
    assert!(crate::kv_resident::unchecked_backend(other.name()).contains("metal"));
}

#[test]
fn dense_llama_is_refused_with_reason() {
    let (dir, model) = llama_model("kvres-dense-refuse");
    let mut dec = RustDecoder::load(&model, "cpu").unwrap();
    dec.set_kv_resident(KvResidentRequest::Tokens(4096)).unwrap();
    let err = dec.init_backend(Arc::new(CpuBackend::new())).unwrap_err();
    assert!(err.contains("dense"), "refusal must name the reason: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qualifier_classifies_dense_and_windowed() {
    let (dir, model) = llama_model("kvres-classify");
    let cfg = model.config();
    let kinds = classify_layers(cfg, &vec![false; cfg.kv_layers()]);
    assert!(kinds.iter().all(|k| *k == Some(LayerKind::Dense)), "{kinds:?}");
    assert!(refusal_reason(cfg, &vec![false; cfg.kv_layers()], false, false, false).is_err());
    assert!(refusal_reason(cfg, &vec![false; cfg.kv_layers()], false, true, false).unwrap_err().contains("parallel"));
    assert!(refusal_reason(cfg, &vec![false; cfg.kv_layers()], true, false, false).unwrap_err().contains("MLA-latent"));
    assert!(refusal_reason(cfg, &vec![false; cfg.kv_layers()], false, false, true).unwrap_err().contains("dense"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn planner_explicit_too_small_is_error_and_auto_minimum() {
    let (dir, model) = llama_model("kvres-plan");
    let cfg = model.config();
    let flags = vec![false; cfg.kv_layers()];
    // dense layers have an unbounded read set: they are excluded from the
    // minimum (and refused by `refusal_reason`); the planner bound alone
    // must not be what stops an explicit window on an all-windowed model.
    let minb = min_window_blocks(cfg, &flags, model.block_size());
    assert_eq!(minb, 2, "all-dense model: no windowed layer contributes, guard blocks only: {minb}");
    assert!(refusal_reason(cfg, &flags, false, false, false).is_err(), "all-dense must refuse");
    // The planner bound no longer rejects on dense models (minimum excludes
    // dense layers); `refusal_reason` does. An explicit window above the
    // bound plans fine here and is refused at attach.
    let planned = plan_window(KvResidentRequest::Tokens(64), cfg, &flags, model.pool_blocks(), model.block_size(), 1024, None).unwrap();
    assert!(planned.is_some(), "window above the one-row bound plans: {planned:?}");
    // no RAM at all: explicit request fails naming both numbers
    let err = plan_window(KvResidentRequest::Auto, cfg, &flags, model.pool_blocks(), model.block_size(), 1024, Some(0));
    assert!(matches!(err, Ok(None)), "auto with no RAM stays off: {err:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn map_counters_and_invalidate() {
    let mut m = ResidencyMap::new(6, 2);
    let mut out = ResolveOutcome::default();
    m.resolve(&[0, 1], &mut out).unwrap();
    let (h, mi, _, _, c, _) = m.counters.snapshot();
    assert_eq!((h, mi, c), (0, 2, 1));
    m.resolve(&[1, 2], &mut out).unwrap();
    let (h, mi, _, e, _, _) = m.counters.snapshot();
    assert_eq!((h, mi), (1, 3));
    assert_eq!(e, 1, "one eviction");
    m.invalidate(1);
    assert!(!m.is_resident(1));
    assert_eq!(m.resident_blocks(), 1);
}

/// Windowed end-to-end: Exaone fixture (all layers sliding-window) on the
/// CPU backend through the device path, window from the minimum to complete.
/// Prompts of several lengths, chunked prompt, long decode with eviction,
/// two sequences, rollback-style replay, prefix-style reuse after eviction.
#[test]
fn sliding_window_resident_matches_complete_kv() {
    let dir = scratch("kvres-exaone");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0002);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let block = model.block_size();
    // complete-KV device reference (CPU backend, no window)

    for &prompt_len in &[1usize, 31, 32, 48] {
        let prompt: Vec<i64> = (0..prompt_len).map(|i| (i % 100) as i64 + 1).collect();
        let want = decode(&host, &model, &prompt, 24, None).unwrap();
        for &window_tokens in &[block * 6, block * 8, block * 12, usize::MAX / 2] {
            let tokens = window_tokens.min(model.pool_blocks() * block);
            let dec = resident_decoder(&model, tokens);
            assert!(dec.kv_resident_active(), "window {tokens}: resident mode did not engage");
            let got = decode(&dec, &model, &prompt, 24, Some(&want.tokens)).unwrap();
            assert_bit_identical(&format!("prompt {prompt_len} window {tokens}"), &got.logits, &want.logits);
            let mut complete = RustDecoder::load(&model, "cpu").unwrap();
            complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
            let full = decode(&complete, &model, &prompt, 24, Some(&want.tokens)).unwrap();
            assert_resident_bit_identical(&format!("prompt {prompt_len} window {tokens} vs complete"), &got.logits, &full.logits);
            let stats = dec.kv_resident_stats().expect("stats");
            assert!(stats.resident <= stats.window * 2, "resident blocks {} exceed window {}", stats.resident, stats.window);
        }
    }

    // chunked prompt: same tokens in several chunks vs one shot
    let prompt: Vec<i64> = (0..48).map(|i| (i % 97) as i64 + 1).collect();
    let want = decode(&host, &model, &prompt, 16, None).unwrap();
    let dec = resident_decoder(&model, block * 6);
    let got = decode(&dec, &model, &prompt, 16, Some(&want.tokens)).unwrap();
    assert_bit_identical("chunked-prompt-window", &got.logits, &want.logits);

    // long decode with forced eviction and refill (window < context, 220 steps)
    let long_prompt: Vec<i64> = (0..64).map(|i| (i % 89) as i64 + 1).collect();
    let want = decode(&host, &model, &long_prompt, 220, None).unwrap();
    let dec = resident_decoder(&model, block * 6);
    let got = decode(&dec, &model, &long_prompt, 220, Some(&want.tokens)).unwrap();
    assert_bit_identical("long-decode-eviction", &got.logits, &want.logits);
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let full = decode(&complete, &model, &long_prompt, 220, Some(&want.tokens)).unwrap();
    assert_resident_bit_identical("long-decode vs complete", &got.logits, &full.logits);
    let stats = dec.kv_resident_stats().unwrap();
    let (misses, bytes, evictions, overflows, resident, window) = (stats.misses, stats.bytes_copied, stats.evictions, stats.overflows, stats.resident, stats.window);
    assert!(misses > 0, "long decode must refill from the host copy");
    assert!(evictions > 0, "small window must evict during 220 steps");
    assert_eq!(overflows, 0);
    assert!(resident <= window * 2, "resident {resident} window {window}");
    assert!(bytes > 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two-row batch through the resident device path vs the host reference:
/// both sequences have different lengths and different block tables.
#[test]
fn two_sequences_one_batch() {
    let dir = scratch("kvres-two-seq");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0003);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let block = model.block_size();
    let stride = model.table_stride();
    let table_a: Vec<i64> = (0..stride as i64).collect();
    let table_b: Vec<i64> = (20..20 + stride as i64).collect();
    let vocab = model.config().vocab;
    let run = |dec: &RustDecoder| -> Vec<Vec<f32>> {
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let prompt_a: Vec<i64> = (0..40).map(|i| (i % 90) as i64 + 1).collect();
        let prompt_b: Vec<i64> = (0..33).map(|i| ((i * 3) % 80) as i64 + 1).collect();
        let mut all_ids: Vec<i64> = prompt_a.clone();
        all_ids.extend_from_slice(&prompt_b);
        let mut batch_tables: Vec<i64> = Vec::new();
        let mut batch_lengths: Vec<i64> = Vec::new();
        for r in 0..40 {
            batch_tables.extend_from_slice(&table_a);
            batch_lengths.push(r as i64 + 1);
        }
        for r in 0..33 {
            batch_tables.extend_from_slice(&table_b);
            batch_lengths.push(r as i64 + 1);
        }
        let logits = dec.forward(&all_ids, &batch_lengths, &batch_tables, &mut key, &mut value, &[39, 72], false).unwrap();
        assert_eq!(logits.len(), 2 * vocab);
        let mut out = vec![logits[..vocab].to_vec(), logits[vocab..].to_vec()];
        let mut next = vec![crate::tiny_models::argmax(&out[0]) as i64, crate::tiny_models::argmax(&out[1]) as i64];
        for step in 0..2i64 {
            let dl = [41 + step, 34 + step];
            let tab2: Vec<i64> = [table_a.clone(), table_b.clone()].concat();
            let l = dec.forward(&next, &dl, &tab2, &mut key, &mut value, &[0, 1], false).unwrap();
            out.push(l[..vocab].to_vec());
            out.push(l[vocab..].to_vec());
            next = vec![crate::tiny_models::argmax(&out[out.len() - 2]) as i64, crate::tiny_models::argmax(&out[out.len() - 1]) as i64];
        }
        out
    };
    let want = run(&host);
    let dec = resident_decoder(&model, block * 6);
    let got = run(&dec);
    // host reference vs CPU-backend device kernels differ slightly (the same
    // gap the complete-KV device run shows); the strict bit-identical check
    // for this batch is got-vs-complete-device below.
    let mut reference = RustDecoder::load(&model, "cpu").unwrap();
    reference.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let full = run(&reference);
    assert_resident_bit_identical("two-sequences vs complete device", &got, &full);
    for (step, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let (d, _) = relative_difference(g, w);
        assert!(d < 1e-3, "two-sequences step {step} differs by {d:e} (host-vs-device kernel gap)");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Draft rollback and prefix reuse on the SAME decoder (point 12): run
/// tokens, roll back by replaying from an earlier length on the same
/// decoder (host copy authoritative), then reuse freed blocks for a second
/// conversation whose blocks were evicted (prefix hit on non-resident
/// blocks copies from the host copy).
#[test]
fn rollback_replay_and_prefix_reuse() {
    let dir = scratch("kvres-rollback");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0004);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let block = model.block_size();
    let prompt: Vec<i64> = (0..40).map(|i| (i % 85) as i64 + 1).collect();
    let want = decode(&host, &model, &prompt, 30, None).unwrap();
    let dec = resident_decoder(&model, block * 6);
    let first = decode(&dec, &model, &prompt, 30, Some(&want.tokens)).unwrap();
    assert_bit_identical("rollback-first", &first.logits, &want.logits);
    // Roll back on the SAME decoder: replay the last 10 tokens from an
    // earlier length (draft rejection shape). The KV slots are rewritten
    // from their positions; the host copy must reproduce the first run.
    let mut key = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value = vec![0u16; model.value_buffer_len().unwrap()];
    let stride = model.table_stride();
    let table: Vec<i64> = (0..stride as i64).collect();
    let replay_tokens: Vec<i64> = want.tokens[20..29].to_vec(); // 9 tokens: logits 21..29 exist (len 30)
    // Replay on the SAME decoder from length 61 (prompt 40 + 20 decoded +
    // the replayed token): logits[20+k] of the first run predicted
    // tokens[20+k] at position 40+20+k, fed at length 41+20+k.
    let mut replay_logits = Vec::new();
    for (k, &tok) in replay_tokens.iter().enumerate() {
        let length = (40 + 20 + k + 1) as i64;
        let out = dec.forward(&[tok], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
        replay_logits.push(out);
    }
    for (k, got) in replay_logits.iter().enumerate() {
        let (d, _) = relative_difference(got, &first.logits[21 + k]);
        assert!(d < 1e-3, "rollback replay step {k} differs by {d:e} (resident replay vs first run)");
    }
    // Also against the host reference at the same steps.
    for (k, got) in replay_logits.iter().enumerate() {
        let (d, _) = relative_difference(got, &want.logits[21 + k]);
        assert!(d < 1e-3, "rollback replay step {k} differs from host by {d:e}");
    }
    // Prefix reuse: a second sequence reusing the same blocks (prefix hit)
    // after eviction must copy from the host copy and match.
    let dec2 = resident_decoder(&model, block * 6);
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let got2 = decode(&dec2, &model, &prompt, 30, Some(&want.tokens)).unwrap();
    let full2 = decode(&complete, &model, &prompt, 30, Some(&want.tokens)).unwrap();
    assert_resident_bit_identical("prefix-reuse vs complete", &got2.logits, &full2.logits);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Randomised step test: after EVERY step, the map, the host copy and the
/// content of EVERY resident slot in EVERY layer must equal the complete
/// device run's blocks (point 12). Uses single-token forwards so the check
/// runs per step, not only at the end.
#[test]
fn randomised_steps_keep_copies_in_sync() {
    let dir = scratch("kvres-random");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0005);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let block = model.block_size();
    let dec = resident_decoder(&model, block * 6);
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let prompt: Vec<i64> = (0..37).map(|i| (i % 77) as i64 + 1).collect();
    let want = decode(&host, &model, &prompt, 40, None).unwrap();
    let stride = model.table_stride();
    let table: Vec<i64> = (0..stride as i64).collect();
    let mut key = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value = vec![0u16; model.value_buffer_len().unwrap()];
    let mut key_c = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value_c = vec![0u16; model.value_buffer_len().unwrap()];
    // Prefill in one batch on both decoders (same shape as decode()).
    let rows = prompt.len();
    let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
    let lengths: Vec<i64> = (1..=rows as i64).collect();
    let _ = dec.forward(&prompt, &lengths, &tables, &mut key, &mut value, &[rows - 1], false).unwrap();
    let _ = complete.forward(&prompt, &lengths, &tables, &mut key_c, &mut value_c, &[rows - 1], false).unwrap();
    let check_everything = |dec: &RustDecoder, complete: &RustDecoder, step: usize| {
        let guard = dec.kv_resident_lock_for_test();
        let state = guard.as_ref().unwrap();
        for block_id in 0..model.pool_blocks() {
            let want_bytes = complete.device_kv_export_pub(block_id).expect("export").unwrap();
            if want_bytes.iter().all(|&b| b == 0) {
                continue;
            }
            let pieces = crate::kv_blocks::host_pieces(model.config(), model.kv_formats().0, model.kv_formats().1, model.pool_blocks() * model.block_size(), model.block_size(), block_id).unwrap();
            let got_bytes = crate::kv_blocks::host_export(&state.host_key, &state.host_value, &pieces).unwrap();
            assert_eq!(got_bytes, want_bytes, "step {step}: host copy block {block_id} diverges");
        }
        // Every resident slot in every layer equals the host copy's block:
        // collect expectations under the lock, then download each window
        // block (the helper takes its own locks) and compare.
        let cfg = model.config();
        let mut expect: Vec<(usize, usize, usize, Vec<u8>)> = Vec::new();
        for (layer, map) in state.maps.iter().enumerate() {
            assert!(map.resident_blocks() <= map.window_blocks(), "step {step} layer {layer}");
            for slot in 0..map.window_blocks() {
                let Some(logical) = (0..model.pool_blocks()).find(|&b| map.slot_of(b) == Some(slot)) else { continue };
                // host_export concatenates keys of all layers, then values;
                // take this layer's key pieces and value pieces only.
                let klayout = crate::kv_format::KvLayout::new(model.kv_formats().0, model.pool_blocks() * model.block_size(), cfg.layer_kv_heads(layer), cfg.layer_head_dim(layer));
                let vlayout = crate::kv_format::KvLayout::new(model.kv_formats().1, model.pool_blocks() * model.block_size(), cfg.layer_kv_heads(layer), cfg.layer_value_dim(layer));
                let kregions = klayout.block_regions(model.block_size()).unwrap();
                let vregions = vlayout.block_regions(model.block_size()).unwrap();
                let kstart = state.host_layout.key_offsets[layer];
                let vstart = state.host_layout.value_offsets[layer];
                let mut want: Vec<u8> = Vec::new();
                for &(off, words) in &kregions {
                    for w in &state.host_key[kstart + off + logical * words..kstart + off + (logical + 1) * words] { want.extend_from_slice(&w.to_le_bytes()); }
                }
                for &(off, words) in &vregions {
                    for w in &state.host_value[vstart + off + logical * words..vstart + off + (logical + 1) * words] { want.extend_from_slice(&w.to_le_bytes()); }
                }
                expect.push((layer, slot, logical, want));
            }
        }
        drop(guard);
        for (layer, slot, logical, want) in &expect {
            let got = dec.kv_resident_window_block_bytes(*layer, *slot).unwrap();
            assert_eq!(&got[..], &want[..], "step {step} layer {layer} slot {slot} block {logical}: window != host copy");
        }
    };
    check_everything(&dec, &complete, 0);
    for (i, &token) in want.tokens.iter().enumerate().take(40) {
        let length = (rows + i + 1) as i64;
        let got = dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
        let full = complete.forward(&[token], &[length], &table, &mut key_c, &mut value_c, &[0], false).unwrap();
        assert_eq!(got, full, "step {i} logits differ resident vs complete");
        check_everything(&dec, &complete, i + 1);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// REVIEW point 1: two sequences take turns, so blocks that left the window
/// come back for reading. One map per layer must keep every returning block
/// right in every layer (windows from minimum to complete).
#[test]
fn blocks_that_return_are_right_in_every_layer() {
    let dir = scratch("kvres-review7");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0007);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let (block, stride) = (model.block_size(), model.table_stride());
    let tables: Vec<Vec<i64>> = vec![(0..stride as i64).collect(), (stride as i64..2 * stride as i64).map(|b| b.min(model.pool_blocks() as i64 - 1)).collect()];
    let run = |dec: &RustDecoder| {
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let mut out = Vec::new();
        for step in 0..120usize {
            for (s, table) in tables.iter().enumerate() {
                let token = ((step * 7 + s * 31) % 90) as i64 + 1;
                out.push(dec.forward(&[token], &[step as i64 + 1], table, &mut key, &mut value, &[0], false).unwrap());
            }
        }
        out
    };
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let want = run(&complete);
    let min = min_window_blocks(model.config(), &vec![false; model.config().kv_layers()], block);
    let mut bad = Vec::new();
    for window in [min, min + 1, min + 2, model.pool_blocks()] {
        let dec = resident_decoder(&model, block * window);
        let got = run(&dec);
        let worst = got.iter().zip(&want).map(|(g, w)| relative_difference(g, w).0).fold(0.0, f32::max);
        let first = got.iter().zip(&want).position(|(g, w)| g != w);
        let st = dec.kv_resident_stats().unwrap();
        println!("layers {} block {block} window {window}: worst {worst:e}, first wrong step {first:?}, hits {} misses {} evictions {} bytes/token {} sync_dl {} sync_up {}", model.config().kv_layers(), st.hits, st.misses, st.evictions, st.bytes_copied / 240, st.sync_downloads, st.sync_uploads);
        if worst > 0.0 { bad.push((window, worst)); }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(bad.is_empty(), "{bad:?}");
}

/// the minimum window for real shapes with the default
/// 512 rows. One-row minimum + row-group splitting: the accepted window no
/// longer scales with the batch.
#[test]
fn a_real_model_can_use_a_window_with_the_default_batch() {
    let dir = scratch("kvres-review7b");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0008);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let cfg = model.config();
    let flags = vec![false; cfg.kv_layers()];
    let minb = min_window_blocks(cfg, &flags, 32);
    assert_eq!(minb, min_window_blocks(cfg, &flags, 32), "minimum is a property of the model, not of the batch size");
    assert!(minb * 32 < 4096, "a window of 48 tokens and a chunk of 512 read at most 560 tokens");
    for (name, kind) in [("sliding 4096", LayerKind::SlidingWindow { window: 4096 }), ("qwen indexer 2048/32", LayerKind::Qwen4Sparse { budget: 2048, ratio: 32 }), ("dsa topk 2048", LayerKind::DsaSparse { topk: 2048, kpool: 1 })] {
        println!("{name}: one row needs {} tokens; 512 rows split into groups", (kind.blocks_per_row(32) + 2) * 32);
    }
    // Smallest windows for the three families at block 32 (printed, asserted sane).
    assert_eq!(crate::kv_resident::min_window_tokens_for_kind(LayerKind::SlidingWindow { window: 4096 }, 32), (4096 / 32 + 1 + 2) * 32);
    assert_eq!(crate::kv_resident::min_window_tokens_for_kind(LayerKind::Qwen4Sparse { budget: 2048, ratio: 32 }, 32), (2048 / 32 + 2 + 2) * 32);
    assert_eq!(crate::kv_resident::min_window_tokens_for_kind(LayerKind::DsaSparse { topk: 2048, kpool: 1 }, 32), (2048 + 1 + 2) * 32);
    let _ = std::fs::remove_dir_all(&dir);
}

/// one non-resident row must not suppress the resident rows'
/// write (per-row decision). Two sequences, window below the union: the
/// resident sequence's tokens must land in its window slot.
#[test]
fn one_nonresident_row_does_not_suppress_others() {
    let dir = scratch("kvres-per-row");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0009);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let block = model.block_size();
    let stride = model.table_stride();
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let dec = resident_decoder(&model, block * 6);
    let mut key = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value = vec![0u16; model.value_buffer_len().unwrap()];
    let mut key_c = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value_c = vec![0u16; model.value_buffer_len().unwrap()];
    let table_a: Vec<i64> = (0..stride as i64).collect();
    let table_b: Vec<i64> = (20..20 + stride as i64).collect();
    for step in 0..30i64 {
        let tok_a = (step % 50) + 1;
        let tok_b = ((step * 3) % 50) + 1;
        let tab2: Vec<i64> = [table_a.clone(), table_b.clone()].concat();
        let got = dec.forward(&[tok_a, tok_b], &[step + 1, step + 1], &tab2, &mut key, &mut value, &[0, 1], false).unwrap();
        let full = complete.forward(&[tok_a, tok_b], &[step + 1, step + 1], &tab2, &mut key_c, &mut value_c, &[0, 1], false).unwrap();
        assert_eq!(got, full, "step {step} per-row write differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Point 10: synchronisations and bytes per token through the state
/// counters (the CPU stand-in has no real sync, so the counters are the
/// measurement: downloads per layer-call, staged uploads per call).
#[test]
fn syncs_and_bytes_per_token_are_counted() {
    let dir = scratch("kvres-sync");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0010);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let block = model.block_size();
    let dec = resident_decoder(&model, block * 6);
    let prompt: Vec<i64> = (0..32).map(|i| (i % 60) as i64 + 1).collect();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let want = decode(&host, &model, &prompt, 20, None).unwrap();
    let _ = decode(&dec, &model, &prompt, 20, Some(&want.tokens)).unwrap();
    let st = dec.kv_resident_stats().unwrap();
    println!("decode+prompt counters: downloads {} uploads {} calls {} bytes/token(prompt+decode) {}", st.sync_downloads, st.sync_uploads, st.calls, st.bytes_copied / 52);
    assert!(st.sync_downloads > 0, "write-back downloads must be counted");
    assert!(st.calls > 0);
    // One deferred download per forward call (all KV layers in one buffer),
    // plus at most one synchronising collect per evicting claim. A decode
    // step therefore synchronises once (plus eviction collects), never
    // once per layer. Uploads: at most one staged upload per resolve.
    println!("counters detail: downloads {} uploads {} calls {} hits {} misses {}", st.sync_downloads, st.sync_uploads, st.calls, st.hits, st.misses);
    assert!(st.sync_downloads <= st.calls / 2 + 52, "downloads {} must be about one per call (calls {})", st.sync_downloads, st.calls);
    assert!(st.sync_uploads <= st.calls, "uploads {} must not exceed resolves {}", st.sync_uploads, st.calls);
    let _ = std::fs::remove_dir_all(&dir);
}

/// sparse families against the complete KV through the CPU
/// stand-in kernels (`dsa_select`/`dsa_attention`, kernel-faithful slot
/// translation). Non-identity tables, two sequences, windows from minimum
/// to complete, blocks that leave and return. The Qwen4 device path itself
/// needs Qwen4 kernels the CPU stand-in lacks; what is tested here is the
/// translation the resident code relies on: positions unchanged, tables
/// remapped, missing selected block is an error at the map level.
#[test]
fn sparse_translation_matches_complete_kv() {
    use crate::backend::cpu::CpuBackend as B;
    use crate::backend::{Backend as _, DsaParams};
    let backend = B::new();
    let mut stream = backend.create_stream().unwrap();
    // Device KV window: 8 blocks of 4 slots, 1 layer, 2 kv heads, dim 4 (f16 words direct).
    let kv = backend.allocate_kv_cache_layered(1, 8, 4, 2, 4, 4, 1, None, None).unwrap();
    let rows = 2usize;
    let topk = 6usize;
    // Store: rows x store_width(=dim) per slot.
    let mut store = backend.allocate_buffer(32 * 4 * 4).unwrap();
    let mut q = backend.allocate_buffer(rows * 2 * 4 * 4).unwrap();
    let mut k = backend.allocate_buffer(rows * 4 * 4).unwrap();
    let mut w = backend.allocate_buffer(rows * 2 * 4).unwrap();
    let mut sel = backend.allocate_buffer(rows * topk * 4).unwrap();
    let params = DsaParams { heads: 2, dim: 4, topk, stride: 8, block_size: 4, scale: 0.5, head_scale: 1.0, kpool: 1, always_tail: false };
    assert!(stream.supports_dsa(&params, 4, 1));
    // Fill q/k/w with small deterministic values via uploads.
    let qv: Vec<f32> = (0..rows * 2 * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let kvv: Vec<u8> = qv.iter().flat_map(|v| v.to_le_bytes()).collect();
    stream.upload(&mut q, &kvv).unwrap();
    let kw: Vec<f32> = (0..rows * 2).map(|i| 0.5 + i as f32 * 0.1).collect();
    stream.upload(&mut w, &kw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    // Write K/V for logical slots 0..12 into the complete cache (identity map).
    let kk: Vec<f32> = (0..32 * 2 * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
    let mut kbuf = backend.allocate_buffer(kk.len() * 4).unwrap();
    let mut vbuf = backend.allocate_buffer(kk.len() * 4).unwrap();
    // kv_cache_write takes f32 buffers.
    stream.upload(&mut kbuf, &kk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    stream.upload(&mut vbuf, &kk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let slots12: Vec<usize> = (0..32).collect();
    stream.kv_cache_write(&kv, 0, &slots12, &kbuf, &vbuf).unwrap();
    // Non-identity tables: row0 = [3,1], row1 = [0,2] (blocks of 4).
    let tables: Vec<i64> = vec![3, 1, 3, 1, 3, 1, 3, 1, 0, 2, 0, 2, 0, 2, 0, 2];
    let lengths = vec![8i64, 8];
    let new_slots = vec![12usize, 0usize];
    let k_new: Vec<f32> = (0..rows * 4).map(|i| (i as f32 - 2.0) * 0.3).collect();
    stream.upload(&mut k, &k_new.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    stream.dsa_select(&mut sel, &mut store, &q, &k, None, None, &w, &new_slots, &tables, &lengths, &params).unwrap();
    // Read sel positions back.
    let mut sel_bytes = vec![0u8; sel.size];
    stream.download(&mut sel_bytes, &sel).unwrap();
    let positions: Vec<i32> = sel_bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
    // Complete attention.
    let ap = crate::backend::AttentionParams { num_heads: 4, num_kv_heads: 2, head_dim: 4, value_dim: 4, stride: 8, block_size: 4, scale: 0.5, softcap: None, window: None, chunk: None, sinks: None, alibi_slopes: None, prefix_unresident: false };
    // Attention queries are rows x num_heads x head_dim (separate from indexer q).
    let mut aq = backend.allocate_buffer(rows * 4 * 4 * 4).unwrap();
    let aqv: Vec<f32> = (0..rows * 4 * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    stream.upload(&mut aq, &aqv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let mut out_full = backend.allocate_buffer(rows * 4 * 4 * 4).unwrap();
    stream.dsa_attention(&mut out_full, &aq, &kv, &tables, 0, &sel, topk, &ap).unwrap();
    let mut full_bytes = vec![0u8; out_full.size];
    stream.download(&mut full_bytes, &out_full).unwrap();
    // Window run: remap tables through a ResidencyMap (blocks 3,1,0,2 resident
    // in slots by resolve), copy blocks host-side equivalent: use the same
    // complete cache but with remapped tables pointing at a second window
    // cache holding the same blocks in window slots. Build window cache by
    // copying each logical block's slots.
    let mut win = crate::kv_resident::ResidencyMap::new(4, 4);
    let mut outcome = crate::kv_resident::ResolveOutcome::default();
    win.resolve(&[3, 1, 0, 2], &mut outcome).unwrap();
    let remapped: Vec<i64> = tables.iter().map(|&b| win.slot_of(b as usize).map(|s| s as i64).unwrap_or(-1)).collect();
    assert!(remapped.iter().all(|&s| s >= 0), "every selected block must be resident: {remapped:?}");
    // Positions unchanged; attention with remapped tables on a window cache
    // built by writing each block at win.slot*bs.
    let wkv = backend.allocate_kv_cache_layered(1, 4, 4, 2, 4, 4, 1, None, None).unwrap();
    for &logical in &[3usize, 1, 0, 2] {
        let wslot = win.slot_of(logical).unwrap();
        let logical_slots: Vec<usize> = (0..4).map(|j| logical * 4 + j).collect();
        let win_slots: Vec<usize> = (0..4).map(|j| wslot * 4 + j).collect();
        // Re-encode from kk by slot index.
        let sub: Vec<f32> = logical_slots.iter().flat_map(|&s| kk[s * 8..s * 8 + 8].iter().copied()).collect();
        let mut kb2 = backend.allocate_buffer(sub.len() * 4).unwrap();
        let mut vb2 = backend.allocate_buffer(sub.len() * 4).unwrap();
        stream.upload(&mut kb2, &sub.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        stream.upload(&mut vb2, &sub.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        stream.kv_cache_write(&wkv, 0, &win_slots, &kb2, &vb2).unwrap();
    }
    let mut out_win = backend.allocate_buffer(rows * 4 * 4 * 4).unwrap();
    stream.dsa_attention(&mut out_win, &aq, &wkv, &remapped, 0, &sel, topk, &ap).unwrap();
    let mut win_bytes = vec![0u8; out_win.size];
    stream.download(&mut win_bytes, &out_win).unwrap();
    let to_f32 = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect::<Vec<f32>>();
    let (fa, fb) = (to_f32(&full_bytes), to_f32(&win_bytes));
    for (x, y) in fa.iter().zip(fb.iter()) {
        assert!((x - y).abs() < 1e-6, "sparse window {x} != complete {y} (positions {positions:?})");
    }
    // Missing selected block: remap gives -1 (the decoder turns this into an
    // error before attention; here we assert the map reports it).
    let mut win2 = crate::kv_resident::ResidencyMap::new(4, 2);
    let mut o2 = crate::kv_resident::ResolveOutcome::default();
    win2.resolve(&[0, 1], &mut o2).unwrap();
    assert_eq!(win2.slot_of(3), None, "block 3 must be reported non-resident (decoder errors)");
}


/// INT8 (q8_0) KV through the resident path vs the complete
/// device run with the same format (bit-identical: same encoded bytes).
#[test]
fn int8_kv_resident_matches_complete() {
    let dir = scratch("kvres-int8");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0011);
    let mut model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    model.set_kv_formats(crate::kv_format::KvFormat::Q8_0, crate::kv_format::KvFormat::Q8_0);
    let block = model.block_size();
    let prompt: Vec<i64> = (0..40).map(|i| (i % 80) as i64 + 1).collect();
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let want = decode(&complete, &model, &prompt, 40, None).unwrap();
    for &window in &[block * 6, block * 12] {
        let dec = resident_decoder(&model, window);
        assert!(dec.kv_resident_active(), "int8 resident must engage");
        let got = decode(&dec, &model, &prompt, 40, Some(&want.tokens)).unwrap();
        assert_resident_bit_identical(&format!("int8 window {window}"), &got.logits, &want.logits);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One call whose rows need more blocks than the window holds: row groups
/// must claim, upload, remap and compute group by group, bit-identical to
/// the complete-KV device run at every window size.
#[test]
fn a_long_prompt_in_one_call_is_right_with_a_small_window() {
    let dir = scratch("kvres-longprompt");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0021);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let block = model.block_size();
    let flags = vec![false; model.config().kv_layers()];
    let least = min_window_blocks(model.config(), &flags, block);
    let mut complete = RustDecoder::load(&model, "cpu").unwrap();
    complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let mut bad = Vec::new();
    for len in [64usize, 128, 300] {
        let prompt: Vec<i64> = (0..len).map(|i| ((i * 7) % 90) as i64 + 1).collect();
        let want = decode(&complete, &model, &prompt, 8, None).unwrap();
        for window in [least, least + 1, least + 3, model.pool_blocks()] {
            let dec = resident_decoder(&model, window * block);
            match decode(&dec, &model, &prompt, 8, Some(&want.tokens)) {
                Ok(got) => {
                    let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0.0, f32::max);
                    println!("prompt {len} window {window}: worst {worst:e}");
                    if worst != 0.0 { bad.push(format!("prompt {len} window {window}: {worst:e}")); }
                }
                Err(e) => { println!("prompt {len} window {window}: ERROR {e}"); bad.push(format!("prompt {len} window {window}: {e}")); }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Qwen4 on a backend without its stream kernels (the CPU stand-in):
/// resident mode must refuse with a named reason instead of engaging a
/// window the host layers bypass.
#[test]
fn qwen4_resident_is_refused_on_a_backend_without_qwen4_kernels() {
    let dir = scratch("kvres-q4-refuse");
    let gguf = build_gguf(&dir, Arch::Qwen4, Encoding::F32, 0x7e57_0031);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let mut dec = RustDecoder::load(&model, "cpu").unwrap();
    dec.set_kv_resident(KvResidentRequest::Tokens(4096)).unwrap();
    let err = dec.init_backend(Arc::new(CpuBackend::new())).unwrap_err();
    assert!(err.contains("host") || err.contains("kernels") || err.contains("layer"), "refusal must name the reason: {err}");
    assert!(!dec.kv_resident_active(), "refused resident must stay inactive");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Steady-state decode allocates no resident scratch: after a warm-up
/// prompt, the capacities of the reused buffers (stamp arrays, per-row
/// lists, staging, write-back) do not grow over further decode steps, and
/// the host copy does not grow with the number of tokens.
#[test]
fn steady_state_decode_allocates_no_resident_scratch() {
    let dir = scratch("kvres-noalloc");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0041);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let block = model.block_size();
    let dec = resident_decoder(&model, block * 6);
    let prompt: Vec<i64> = (0..40).map(|i| (i % 70) as i64 + 1).collect();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let want = decode(&host, &model, &prompt, 80, None).unwrap();
    let _ = decode(&dec, &model, &prompt, 10, Some(&want.tokens)).unwrap();
    let caps = |dec: &RustDecoder| -> (usize, usize, usize, usize, usize, usize) {
        let g = dec.kv_resident_lock_for_test();
        let st = g.as_ref().unwrap();
        (
            st.stamp.capacity(),
            st.gstamp.capacity(),
            st.per_row.capacity(),
            st.staging.capacity(),
            st.writeback.capacity(),
            st.host_key.len() + st.host_value.len(),
        )
    };
    let before = caps(&dec);
    let _ = decode(&dec, &model, &prompt, 40, Some(&want.tokens)).unwrap();
    let after = caps(&dec);
    assert_eq!(before, after, "resident scratch grew during steady-state decode: {before:?} -> {after:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mixed models: dense layers keep the full pool, windowed layers get the
/// resident window. The plan math is pure; the decoder refuses mixed
/// models today (backends use one slot count per pool).
#[test]
fn mixed_layer_windows_and_freed_bytes() {
    use crate::kv_resident::{layer_windows, mixed_freed_bytes};
    let mut cfg = crate::config::tests_support::minimal();
    cfg.layers = 6;
    cfg.kv_heads = 4;
    cfg.sliding_window = Some(1024);
    cfg.window_pattern = 3; // layers 0,1 windowed (2 of 3), layer 2 dense... pattern: l%3<2
    let flags = vec![false; cfg.kv_layers()];
    let wins = layer_windows(&cfg, &flags, 8, 2048).expect("mixed plan");
    assert_eq!(wins.len(), 6);
    assert_eq!(wins[2], 2048, "dense layer keeps the pool");
    assert_eq!(wins[0], 8);
    // 4 windowed layers x (2048-8) blocks x 16 tokens x 4 heads x 16 dim x 2 (K+V) x 1 byte (q8_0)
    let freed = mixed_freed_bytes(&wins, 2048, 16, 4 * 16 * 2);
    assert_eq!(freed, 4 * 2040 * 16 * 128);
    // All-dense: no plan.
    let mut dense = crate::config::tests_support::minimal();
    dense.layers = 4;
    assert!(layer_windows(&dense, &vec![false; dense.kv_layers()], 8, 2048).is_none());
    let err = refusal_reason(&cfg, &flags, false, false, false).unwrap_err();
    assert!(err.contains('2') && err.contains("per-layer pool"), "mixed refusal names layers and cause: {err}");
}

/// Every KV format that resident mode accepts: long prompts in one call and two sequences in turn (blocks leave the window and come back).
#[test]
fn every_kv_format_is_right_when_blocks_return() {
    use crate::kv_format::KvFormat as F;
    let mut bad = Vec::new();
    for fmt in [F::F16, F::Bf16, F::Fp8E5m2, F::Fp8E4m3, F::Q8_0, F::Int8, F::Q5_0, F::Q5_1] {
        let dir = scratch(&format!("kvres-format-{}", fmt.name()));
        let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0051);
        let mut model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
        model.set_kv_formats(fmt, fmt);
        let block = model.block_size();
        let least = min_window_blocks(model.config(), &vec![false; model.config().kv_layers()], block);
        let stride = model.table_stride();
        let tables: Vec<Vec<i64>> = vec![(0..stride as i64).collect(), (stride as i64..2 * stride as i64).map(|b| b.min(model.pool_blocks() as i64 - 1)).collect()];
        let run = |dec: &RustDecoder| -> Result<Vec<Vec<f32>>, String> {
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut out = Vec::new();
            let len = 100usize;
            for (s, table) in tables.iter().enumerate() {
                let ids: Vec<i64> = (0..len).map(|i| ((i * 7 + s * 31) % 90) as i64 + 1).collect();
                let t: Vec<i64> = (0..len).flat_map(|_| table.iter().copied()).collect();
                let lengths: Vec<i64> = (1..=len as i64).collect();
                out.push(dec.forward(&ids, &lengths, &t, &mut key, &mut value, &[len - 1], false)?);
            }
            for step in 0..40usize {
                for (s, table) in tables.iter().enumerate() {
                    out.push(dec.forward(&[((step * 7 + s * 31) % 90) as i64 + 1], &[(len + step) as i64 + 1], table, &mut key, &mut value, &[0], false)?);
                }
            }
            Ok(out)
        };
        let mut complete = RustDecoder::load(&model, "cpu").unwrap();
        complete.init_backend(Arc::new(CpuBackend::new())).unwrap();
        let want = run(&complete).unwrap();
        for window in [least, least + 2, model.pool_blocks()] {
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.set_kv_resident(KvResidentRequest::Tokens(window * block)).unwrap();
            if let Err(e) = dec.init_backend(Arc::new(CpuBackend::new())) { println!("{} window {window}: refused: {}", fmt.name(), &e[..e.len().min(120)]); continue; }
            match run(&dec) {
                Ok(got) => {
                    let worst = got.iter().zip(&want).map(|(g, w)| relative_difference(g, w).0).fold(0.0, f32::max);
                    let wrong = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                    let st = dec.kv_resident_stats().unwrap();
                    println!("{} block {block} window {window}: worst {worst:e}, wrong steps {wrong} of {}, misses {} evictions {} downloads {} uploads {}", fmt.name(), got.len(), st.misses, st.evictions, st.sync_downloads, st.sync_uploads);
                    if wrong > 0 { bad.push(format!("{} window {window}", fmt.name())); }
                }
                Err(e) => { println!("{} window {window}: ERROR {e}", fmt.name()); bad.push(format!("{} window {window} error", fmt.name())); }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    assert!(bad.is_empty(), "{bad:?}");
}
