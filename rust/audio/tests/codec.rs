#![allow(clippy::chunks_exact_to_as_chunks)]
//! Codec acceptance against the QwenLM/Qwen3-TTS reference (Apache-2.0).
//!
//! - Tiny random model: committed fixture (`tests/fixtures/tiny.safetensors`,
//!   built by the reference Python code with a shrunk config, plus fixed code
//!   and waveform vectors). Decode and encode must match the reference to
//!   1e-3 relative; streaming decode must join to the one-shot result.
//! - Real weights: gated behind `FLLM_AUDIO_CODEC_TEST_DIR` (a directory with
//!   `model.safetensors`, `real_codes.bin` i64 [16][50], `real_ref.bin` f32),
//!   because the 0.68 GB Hub file and its outputs do not belong in the repo.
//!   The RTF test in the same gate reports wall time for 1 and 8 threads.

use fllm_audio::codec::{decode, encode, CodecConfig, CodecWeights, StreamingDecoder};
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read_f32(name: &str) -> Vec<f32> {
    let d = std::fs::read(fixtures().join(name)).unwrap();
    d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_i64(name: &str) -> Vec<i32> {
    let d = std::fs::read(fixtures().join(name)).unwrap();
    d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect()
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let denom = b.iter().cloned().fold(0.0f32, f32::max) - b.iter().cloned().fold(0.0f32, f32::min);
    let denom = if denom > 0.0 { denom } else { 1.0 };
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) / denom
}

fn tiny_weights(threads: usize) -> CodecWeights {
    let cfg = CodecConfig::tiny().with_threads(threads);
    CodecWeights::load(fixtures().join("tiny.safetensors").to_str().unwrap(), cfg).unwrap()
}

#[test]
fn tiny_decode_matches_reference() {
    let w = tiny_weights(1);
    let codes = read_i64("tiny_codes.bin"); // [4][37]
    let refr = read_f32("tiny_ref.bin");
    let got = decode(&w, &codes, 37).unwrap();
    assert_eq!(got.len(), refr.len(), "tiny decode length {} vs {}", got.len(), refr.len());
    let e = rel_err(&got, &refr);
    assert!(e <= 1e-3, "tiny decode rel err {e} > 1e-3 (max abs diff shown via rel)");
    // Silence codes must decode to near-silence through the same path? No: with
    // random weights, arbitrary codes give arbitrary small output; instead the
    // negative control is that a different code frame changes the waveform.
    let mut codes2 = codes.clone();
    codes2[0] = (codes2[0] + 5) % 32;
    let got2 = decode(&w, &codes2, 37).unwrap();
    assert!(rel_err(&got, &got2) > 1e-3, "decode must depend on the codes");
}

#[test]
fn tiny_streaming_decode_joins_to_one_shot() {
    let w = tiny_weights(1);
    let codes = read_i64("tiny_codes.bin");
    let whole = decode(&w, &codes, 37).unwrap();
    let mut sd = StreamingDecoder::new(w.clone());
    let mut joined = Vec::new();
    // Frames in chunks of 5, 1, 31 (codes are [K][T], slice per chunk).
    let k = 4;
    for (a, b) in [(0usize, 5usize), (5, 6), (6, 37)] {
        let mut chunk = Vec::new();
        for ki in 0..k {
            chunk.extend_from_slice(&codes[ki * 37 + a..ki * 37 + b]);
        }
        joined.extend(sd.push(&chunk, b - a).unwrap());
    }
    joined.extend(sd.finish().unwrap());
    assert_eq!(joined.len(), whole.len(), "streamed {} vs one-shot {}", joined.len(), whole.len());
    let e = rel_err(&joined, &whole);
    assert!(e <= 1e-3, "streaming join rel err {e} > 1e-3");
    let refr = read_f32("tiny_ref.bin");
    let e2 = rel_err(&joined, &refr);
    assert!(e2 <= 1e-3, "streaming vs reference rel err {e2} > 1e-3");
}

#[test]
fn tiny_encode_matches_reference_codes() {
    let w = tiny_weights(1);
    let audio = read_f32("tiny_audio.bin");
    let expect = read_i64("tiny_audio_codes.bin"); // [4][37]
    let got = encode(&w, &audio).unwrap();
    assert_eq!(got.len(), expect.len(), "encode codes {} vs {}", got.len(), expect.len());
    let same = got.iter().zip(&expect).filter(|(a, b)| a == b).count();
    // Nearest-centroid ties at the boundary can flip a code; require near-exact.
    assert!(same as f32 / expect.len() as f32 > 0.98, "encode code agreement {same}/{}", expect.len());
}

#[test]
fn threads_do_not_change_results() {
    let codes = read_i64("tiny_codes.bin");
    let refr = read_f32("tiny_ref.bin");
    for t in [1usize, 2, 8] {
        let w = tiny_weights(t);
        let got = decode(&w, &codes, 37).unwrap();
        let e = rel_err(&got, &refr);
        assert!(e <= 1e-3, "threads={t} rel err {e}");
    }
}

fn real_dir() -> Option<PathBuf> {
    std::env::var("FLLM_AUDIO_CODEC_TEST_DIR").ok().map(PathBuf::from)
}

#[test]
fn real_weights_decode_matches_reference() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: FLLM_AUDIO_CODEC_TEST_DIR not set");
        return;
    };
    let w = CodecWeights::load(dir.join("model.safetensors").to_str().unwrap(), CodecConfig::default()).unwrap();
    let codes_raw = std::fs::read(dir.join("real_codes.bin")).unwrap();
    let codes: Vec<i32> = codes_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect();
    let refr_raw = std::fs::read(dir.join("real_ref.bin")).unwrap();
    let refr: Vec<f32> = refr_raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let got = decode(&w, &codes, 50).unwrap();
    assert_eq!(got.len(), refr.len());
    let e = rel_err(&got, &refr);
    assert!(e <= 1e-3, "real decode rel err {e} > 1e-3");
}

#[test]
fn real_weights_rtf_report() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: FLLM_AUDIO_CODEC_TEST_DIR not set");
        return;
    };
    let codes_raw = std::fs::read(dir.join("real_codes.bin")).unwrap();
    let codes: Vec<i32> = codes_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect();
    for t in [1usize, 8] {
        let w = CodecWeights::load(dir.join("model.safetensors").to_str().unwrap(), CodecConfig::default().with_threads(t)).unwrap();
        let start = std::time::Instant::now();
        let got = decode(&w, &codes, 50).unwrap();
        let secs = start.elapsed().as_secs_f64();
        let audio_secs = got.len() as f64 / 24000.0;
        eprintln!("threads={t} decode 50 frames ({} samples, {:.2}s audio) in {secs:.3}s => RTF {:.3}", got.len(), audio_secs, secs / audio_secs);
    }
}

#[test]
fn real_weights_encode_public_speech_matches_reference() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: FLLM_AUDIO_CODEC_TEST_DIR not set");
        return;
    };
    let w = CodecWeights::load(dir.join("model.safetensors").to_str().unwrap(), CodecConfig::default()).unwrap();
    let in_raw = std::fs::read(dir.join("real_speech_in.bin")).unwrap();
    let input: Vec<f32> = in_raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let codes_raw = std::fs::read(dir.join("real_speech_codes.bin")).unwrap();
    let expect: Vec<i32> = codes_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect();
    let got = fllm_audio::codec::encode(&w, &input).unwrap();
    eprintln!("encode frames: got {} codes, expect {}", got.len(), expect.len());
    assert_eq!(got.len(), expect.len());
    let same = got.iter().zip(&expect).filter(|(a, b)| a == b).count();
    eprintln!("code agreement {same}/{}", expect.len());
    for ki in 0..16 {
        let (mut a, mut b) = (0usize, 0usize);
        for t in 0..44 { b += 1; if got[ki*44+t] == expect[ki*44+t] { a += 1; } }
        eprintln!("codebook {ki}: {a}/{b}");
    }
    assert_eq!(same, expect.len(), "encode must match the reference codes exactly");
    // Decode those codes and compare with the reference decode of them.
    let frames = expect.len() / 16;
    let wav = decode(&w, &expect, frames).unwrap();
    let ref_raw = std::fs::read(dir.join("real_speech_ref.bin")).unwrap();
    let refr: Vec<f32> = ref_raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(wav.len(), refr.len(), "decoded {} vs ref {}", wav.len(), refr.len());
    let e = rel_err(&wav, &refr);
    assert!(e <= 1e-3, "speech decode rel err {e}");
}
