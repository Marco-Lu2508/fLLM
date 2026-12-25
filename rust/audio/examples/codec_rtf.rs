#![allow(clippy::chunks_exact_to_as_chunks)]
//! RTF measurement for the codec decoder on real weights.
//! Usage: FLLM_AUDIO_TEST_DIR=... cargo run --release --example codec_rtf [threads] [frames]

//! With env STREAM_FRAMES=1, measures one-frame-at-a-time streaming
//! (first-chunk latency and steady RTF) instead of one-shot decode.

use fllm_audio::codec::{decode, CodecConfig, CodecWeights, StreamingDecoder};

fn main() {
    let dir = std::env::var("FLLM_AUDIO_TEST_DIR").expect("FLLM_AUDIO_TEST_DIR not set");
    let args: Vec<String> = std::env::args().collect();
    let threads: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
    let w = CodecWeights::load(&format!("{dir}/model.safetensors"), CodecConfig::default().with_threads(threads)).unwrap();
    let codes_raw = std::fs::read(format!("{dir}/real_codes.bin")).unwrap();
    let all: Vec<i32> = codes_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect();
    let k = 16;
    let mut codes = Vec::new();
    for ki in 0..k {
        codes.extend_from_slice(&all[ki * 50..ki * 50 + frames.min(50)]);
    }
    if frames > 50 {
        // tile frames to reach the requested count
        let mut tiled = Vec::new();
        let mut done = 0;
        while done < frames {
            let take = (frames - done).min(50);
            for ki in 0..k {
                tiled.extend_from_slice(&all[ki * 50..ki * 50 + take]);
            }
            done += take;
        }
        codes = tiled;
    }
    if std::env::var_os("STREAM_FRAMES").is_some() {
        // Streaming: one code frame (80 ms of audio) at a time.
        let mut dec = StreamingDecoder::new(w);
        let mut total_samples = 0usize;
        let mut first_latency_ms = 0.0f64;
        let t_all = std::time::Instant::now();
        // the first call gets one frame, the later ones STREAM_FRAMES
        let step: usize = std::env::var("STREAM_FRAMES").unwrap().parse().unwrap();
        let mut f = 0;
        while f < frames {
            let n = if f == 0 { 1 } else { step.min(frames - f) };
            let frame: Vec<i32> = (0..k).flat_map(|ki| codes[ki * frames + f..ki * frames + f + n].to_vec()).collect();
            let t0 = std::time::Instant::now();
            let wav = dec.push(&frame, n).unwrap();
            if f == 0 {
                first_latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            total_samples += wav.len();
            f += n;
        }
        let secs = t_all.elapsed().as_secs_f64();
        let audio = total_samples as f64 / 24000.0;
        eprintln!(
            "stream threads={threads} frames={frames} samples={total_samples} wall={secs:.3}s audio={audio:.2}s RTF={:.3} first_chunk_ms={first_latency_ms:.1}",
            secs / audio
        );
        println!("{:.6}", secs / audio);
        return;
    }
    let t0 = std::time::Instant::now();
    let wav = decode(&w, &codes, frames).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let audio = wav.len() as f64 / 24000.0;
    eprintln!("threads={threads} frames={frames} samples={} wall={secs:.3}s audio={audio:.2}s RTF={:.3}", wav.len(), secs / audio);
    println!("{:.6}", secs / audio);
}
