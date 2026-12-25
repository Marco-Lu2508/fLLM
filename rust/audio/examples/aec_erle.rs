#![allow(clippy::chunks_exact_to_as_chunks)]
//! ERLE measurement of the in-tree AEC on synthetic echo files.
//! Usage: AEC_DIR=... cargo run --release -p fllm-audio --example aec_erle
//! (aec_mic.bin / aec_far.bin are f32 mono 16 kHz; prints ERLE in dB over
//! the second half, after convergence.)

use fllm_audio::aec::{echo_reduction_db, EchoCanceller};

fn read_f32(path: &str) -> Vec<f32> {
    let d = std::fs::read(path).unwrap();
    d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let dir = std::env::var("AEC_DIR").expect("AEC_DIR not set");
    let mic = read_f32(&format!("{dir}/aec_mic.bin"));
    let far = read_f32(&format!("{dir}/aec_far.bin"));
    let mut aec = EchoCanceller::new(16_000, 2048).unwrap();
    let cleaned = aec.process(&mic, &far).unwrap();
    let half = mic.len() / 2;
    let erle = echo_reduction_db(&mic[half..], &cleaned[half..]);
    eprintln!("ERLE second half: {erle:.1} dB");
    println!("{erle:.2}");
}
