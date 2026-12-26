//! ASR stage bench: loads a tower (converted GGUF or mmproj) and times
//! the full transcription path per stage (`FLLM_ASR_PROFILE` is always
//! on here and printed at exit), for clips of 3, 10 and 25 seconds at
//! 1, 4 and 8 threads. Each clip is transcribed three times; the best
//! run per (clip, threads) is reported as wall time, the stage totals
//! are reset between runs, and the median stage row is printed.
//!
//! Usage: bench-asr --model MODEL.gguf [--mmproj FILE] [--threads N]
//!                [--clips DIR] [--clip SECONDS]...
//! Clips without `--clips` are synthetic voiced signals (the server
//! test's formant signal, tiled to length), so no files are committed.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut model: Option<String> = None;
    let mut mmproj: Option<String> = None;
    let mut threads: Vec<usize> = Vec::new();
    let mut clips_dir: Option<String> = None;
    let mut clip_secs: Vec<f32> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model = args.get(i).cloned(); }
            "--mmproj" => { i += 1; mmproj = args.get(i).cloned(); }
            "--threads" => { i += 1; if let Some(v) = args.get(i) { threads.push(v.parse().unwrap_or(8)); } }
            "--clips" => { i += 1; clips_dir = args.get(i).cloned(); }
            "--clip" => { i += 1; if let Some(v) = args.get(i) { clip_secs.push(v.parse().unwrap_or(10.0)); } }
            other => return Err(format!("unknown bench-asr argument {other:?}")),
        }
        i += 1;
    }
    let model = model.ok_or("--model is required")?;
    if threads.is_empty() {
        threads = vec![8];
    }
    if clip_secs.is_empty() {
        clip_secs = vec![10.0];
    }
    let mapping = fllm_gguf_probe::MappedGguf::open(&model).map_err(|e| e.to_string())?;
    let tokenizer = fllm_engine::tokenizer::TokenizerBundle::from_gguf(&mapping)?;
    let samples_by_secs: Vec<(f32, Vec<f32>)> = match &clips_dir {
        Some(dir) => clip_secs
            .iter()
            .map(|&secs| {
                let name = format!("clip{secs:.0}s.wav");
                let path = std::path::Path::new(dir).join(&name);
                let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                let decoded = fllm_engine::asr::decode::decode_audio(&bytes)?;
                Ok::<_, String>((secs, decoded.samples))
            })
            .collect::<Result<Vec<_>, _>>()?,
        None => clip_secs.iter().map(|&secs| (secs, voiced_signal(secs))).collect(),
    };

    for &th in &threads {
        let tower = match &mmproj {
            Some(path) => {
                let audio_token = tokenizer.special_token_id("<|audio_pad|>").ok_or("no <|audio_pad|> token")?;
                let audio_start = tokenizer.special_token_id("<|audio_start|>").ok_or("no <|audio_start|> token")?;
                let audio_end = tokenizer.special_token_id("<|audio_end|>").ok_or("no <|audio_end|> token")?;
                std::sync::Arc::new(fllm_engine::asr::Qwen3AsrEncoder::load_mmproj(
                    path,
                    th,
                    "cpu",
                    i64::from(audio_token),
                    i64::from(audio_start),
                    i64::from(audio_end),
                )?)
            }
            None => {
                let meta = &mapping.index().metadata;
                let cfg_text = meta
                    .get("fllm.vision.config")
                    .and_then(|v| v.as_str())
                    .ok_or("model has no fllm.vision.config; use --mmproj for a llama.cpp file")?;
                let config: serde_json::Value = serde_json::from_str(cfg_text).map_err(|e| e.to_string())?;
                std::sync::Arc::new(fllm_engine::asr::Qwen3AsrEncoder::load(&mapping, &config, th, "cpu")?)
            }
        };
        let gen = ScriptedGenerator;
        let options = fllm_engine::asr::transcribe::TranscribeOptions { max_tokens: 0, ..Default::default() };
        let cancel = AtomicBool::new(false);
        for (secs, samples) in &samples_by_secs {
            let audio = fllm_engine::asr::decode::DecodedAudio {
                samples: samples.clone(),
                format: "bench".into(),
                skipped_packets: 0,
            };
            let mut best: Option<(f64, Vec<(&str, f64)>)> = None;
            for _run in 0..3 {
                let _ = fllm_engine::asr::profile::take_report_ms();
                let t0 = Instant::now();
                let r = fllm_engine::asr::transcribe::transcribe_decoded(&tower, &tokenizer, &gen, &audio, &options, &cancel)?;
                let wall = t0.elapsed().as_secs_f64();
                let stages = fllm_engine::asr::profile::take_report_ms();
                if best.as_ref().map_or(true, |(b, _)| wall < *b) {
                    best = Some((wall, stages));
                }
                let _ = &r;
            }
            let (wall, stages) = best.unwrap();
            let stage_text: Vec<String> = stages.iter().map(|(l, ms)| format!("{l}={ms:.1}")).collect();
            eprintln!(
                "bench-asr threads={th} clip={secs:.0}s wall={wall:.3}s rtf={:.3} {}",
                wall / (*secs as f64),
                stage_text.join(" ")
            );
        }
    }
    Ok(())
}

/// Scripted generator for the bench: returns three fixed tokens, so the
/// decoder time measured is the runtime's queue/prefill of the bench
/// process itself (the tower and its stages are the point here; the
/// server's tokens-per-second is measured through HTTP separately).
struct ScriptedGenerator;

impl fllm_engine::asr::transcribe::Generator for ScriptedGenerator {
    fn generate(
        &self,
        _prompt: &[i64],
        _media: fllm_engine::vision::pipeline::MediaInputs,
        _max_tokens: usize,
        _sampling: fllm_engine::sampling::SamplingParams,
        _cancel: &AtomicBool,
    ) -> Result<fllm_engine::asr::transcribe::Generated, String> {
        Ok((vec![198, 198, 198], vec![None, None, None]))
    }
}

/// Voiced-like synthetic signal of the given length (the server test's
/// formant signal, tiled), accepted as speech by the bundled VAD.
fn voiced_signal(seconds: f32) -> Vec<f32> {
    fn resonator(x: &[f32], fc: f32, r: f32) -> Vec<f32> {
        let w = 2.0 * std::f32::consts::PI * fc / 16000.0;
        let (a1, a2) = (2.0 * r * w.cos(), -r * r);
        let mut y = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut v = x[i];
            if i >= 1 {
                v += a1 * y[i - 1];
            }
            if i >= 2 {
                v += a2 * y[i - 2];
            }
            y[i] = v;
        }
        y
    }
    let total = (seconds * 16000.0) as usize;
    let n = 32_000usize;
    let mut src = vec![0.0f32; n];
    let mut phase = 0.0f32;
    let mut seed = 3u32;
    for (i, slot) in src.iter_mut().enumerate().take(n) {
        let t = i as f32 / 16000.0;
        let f0 = 110.0 + 15.0 * (2.0 * std::f32::consts::PI * 0.7 * t).sin() + 8.0 * (2.0 * std::f32::consts::PI * 2.3 * t).sin();
        phase += f0 / 16000.0;
        *slot = if phase.fract() < 0.10 { 0.9 } else { -0.1 };
    }
    let f1 = resonator(&src, 730.0, 0.94);
    let f2 = resonator(&src, 1090.0, 0.92);
    let f3 = resonator(&src, 2440.0, 0.90);
    let mut sig: Vec<f32> = Vec::with_capacity(total);
    let mut peak = 0.0f32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed % 2000) as f32 / 1000.0 - 1.0
    };
    while sig.len() < total {
        for i in 0..n {
            if sig.len() >= total {
                break;
            }
            let t = i as f32 / 16000.0;
            let mut am = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.7 * t).sin();
            if t % 5.0 > 4.6 {
                am = 0.05;
            }
            let v = (f1[i] + 0.6 * f2[i] + 0.3 * f3[i]) * am + 0.01 * rnd();
            peak = peak.max(v.abs());
            sig.push(v);
        }
    }
    for v in &mut sig {
        *v = *v / (peak + 1e-9) * 0.85;
    }
    sig
}
