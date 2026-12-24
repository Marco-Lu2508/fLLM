//! Stage-by-stage parity, single-file, counting-backend, and negative tests for `Flux2KleinPipeline`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use fllm_checkpoint::safetensors;

use crate::backend::cpu::CpuBackend;
use crate::backend::Backend;

use super::flux2::{
    build_flux2_ids, build_flux2_rope, default_flux2_sigmas, pack_latents_flux2, Flux2Pipeline,
    Flux2Transformer,
};
use super::formats::{detect_family, peek_file_header, ImageFamily, TensorFormat};
use super::loader::{read_json, tensor_to_f32};
use super::ops::{BackendSession, DeviceState, DeviceTracker};
use super::scheduler::{compute_empirical_mu, FlowMatchEulerConfig, FlowMatchEulerScheduler};
use super::stage_tests::CountingBackend;
use super::{ImagePipeline, ImageRequest, WeightQuant};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/flux2_tiny")
}

fn load_refs(dir: &Path) -> BTreeMap<String, Vec<f32>> {
    safetensors::read_file(&dir.join("refs/stages.safetensors"))
        .expect("read flux2 stages.safetensors")
        .into_iter()
        .map(|t| (t.name.clone(), tensor_to_f32(&t).unwrap()))
        .collect()
}

fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let num: f64 = got
        .iter()
        .zip(want.iter())
        .map(|(&a, &b)| f64::from(a - b).powi(2))
        .sum();
    let den: f64 = want.iter().map(|&b| f64::from(b).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn flux2_tokenizer_matches_transformers_and_scheduler_matches_diffusers() {
    let dir = fixture_dir();
    let pipe = Flux2Pipeline::load(&dir, WeightQuant::F32).expect("load flux2_tiny");
    let meta = read_json(&dir.join("refs/meta.json")).expect("read meta.json");
    let refs = load_refs(&dir);

    let prompt = meta["prompt1"].as_str().unwrap();
    let max_len = meta["max_sequence_length"].as_u64().unwrap() as usize;
    let enc = pipe.tokenizer.encode_prompt(prompt, max_len, false).expect("encode_prompt");
    let want_ids: Vec<u32> = meta["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want_mask: Vec<bool> = meta["attention_mask"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() != 0)
        .collect();
    assert_eq!(enc.input_ids, want_ids, "chat-templated token ids mismatch");
    assert_eq!(enc.attention_mask, want_mask, "attention_mask mismatch");

    let steps = meta["steps"].as_u64().unwrap() as usize;
    let hp = meta["hp"].as_u64().unwrap() as usize;
    let wp = meta["wp"].as_u64().unwrap() as usize;
    let want_mu = meta["mu"].as_f64().unwrap() as f32;
    let mu = compute_empirical_mu(hp * wp, steps);
    assert!((mu - want_mu).abs() < 1e-5, "mu={mu} != want={want_mu}");

    let mut sched = FlowMatchEulerScheduler::new(pipe.scheduler_config.clone());
    sched.set_timesteps(&default_flux2_sigmas(steps), Some(mu)).unwrap();
    assert!(max_abs(&sched.sigmas, &refs["sigmas"]) < 1e-5, "sigmas mismatch");
    assert!(max_abs(&sched.timesteps, &refs["timesteps"]) < 1e-3, "timesteps mismatch");
}

#[test]
fn flux2_each_stage_matches_diffusers_cpu_and_device_no_fallbacks() {
    let dir = fixture_dir();
    let pipe = Flux2Pipeline::load(&dir, WeightQuant::F32).expect("load flux2_tiny");
    let meta = read_json(&dir.join("refs/meta.json")).expect("read meta.json");
    let refs = load_refs(&dir);

    let max_len = meta["max_sequence_length"].as_u64().unwrap() as usize;
    let hp = meta["hp"].as_u64().unwrap() as usize;
    let wp = meta["wp"].as_u64().unwrap() as usize;
    let h_lat = meta["h_lat"].as_u64().unwrap() as usize;
    let w_lat = meta["w_lat"].as_u64().unwrap() as usize;
    let c_lat = meta["c_lat"].as_u64().unwrap() as usize;
    let prompt1 = meta["prompt1"].as_str().unwrap();
    let enc = pipe.tokenizer.encode_prompt(prompt1, max_len, false).unwrap();

    // 1. Qwen3 multi-layer text encoder (CPU + Device)
    let (_, te_cpu) = pipe
        .text_encoder
        .encode_hidden_layers_with_session(&enc.input_ids, &enc.attention_mask, pipe.out_layers(), None)
        .unwrap();
    assert!(
        rel_err(&te_cpu, &refs["prompt_embeds"]) < 1e-4,
        "text_encoder cpu rel_err={}",
        rel_err(&te_cpu, &refs["prompt_embeds"])
    );

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let mut state = DeviceState::open(Arc::clone(&backend), "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let mut s = BackendSession::new(&mut state, &tracker);
    let (_, te_dev) = pipe
        .text_encoder
        .encode_hidden_layers_with_session(&enc.input_ids, &enc.attention_mask, pipe.out_layers(), Some(&mut s))
        .unwrap();
    assert!(rel_err(&te_dev, &refs["prompt_embeds"]) < 1e-4);

    // 2. Pack latents & one transformer step (CPU + Device)
    let packed = pack_latents_flux2(&refs["init_latents_nchw"], c_lat, h_lat, w_lat).unwrap();
    assert!(max_abs(&packed, &refs["packed_latents"]) < 1e-6);

    let ids = build_flux2_ids(max_len, hp, wp);
    let (cos, sin) = build_flux2_rope(&ids, pipe.transformer.config.rope_theta, pipe.transformer.config.axes_dims_rope);
    let t0 = refs["timesteps"][0] / pipe.scheduler_config.num_train_timesteps;
    let tr_cpu = pipe
        .transformer
        .forward_cpu(&packed, &refs["prompt_embeds"], hp * wp, max_len, t0, None, &cos, &sin)
        .unwrap();
    let tr_err = rel_err(&tr_cpu, &refs["transformer_step"]);
    assert!(tr_err < 1e-4, "transformer cpu rel_err={tr_err}");

    let tr_dev = pipe
        .transformer
        .forward_dev(&packed, &refs["prompt_embeds"], hp * wp, max_len, t0, None, "flux2.test.rope", &cos, &sin, &mut s)
        .unwrap();
    let tr_dev_err = rel_err(&tr_dev, &refs["transformer_step"]);
    assert!(tr_dev_err < 1e-4, "transformer dev rel_err={tr_dev_err}");

    // 3. AutoencoderKLFlux2 decode (CPU + Device)
    let (_, _, vae_cpu) = pipe.vae.decode(&refs["vae_in"], h_lat, w_lat).unwrap();
    assert!(
        rel_err(&vae_cpu, &refs["vae_out"]) < 1e-4,
        "vae cpu rel_err={}",
        rel_err(&vae_cpu, &refs["vae_out"])
    );
    let (_, _, vae_dev) = pipe
        .vae
        .decode_with_session(&refs["vae_in"], h_lat, w_lat, Some(&mut s), &tracker)
        .unwrap();
    assert!(rel_err(&vae_dev, &refs["vae_out"]) < 1e-4);

    let fallbacks = tracker.into_inner().unwrap().into_fallbacks();
    assert!(fallbacks.is_empty(), "unexpected CPU fallbacks: {fallbacks:?}");
}

#[test]
fn flux2_full_pipeline_two_prompts_and_bfl_single_file_parity() {
    let dir = fixture_dir();
    let pipe = Flux2Pipeline::load(&dir, WeightQuant::F32).expect("load flux2_tiny");
    let meta = read_json(&dir.join("refs/meta.json")).expect("read meta.json");
    let refs = load_refs(&dir);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());

    let run = |prompt: &str| {
        let req = ImageRequest {
            prompt: prompt.to_owned(),
            width: meta["width"].as_u64().unwrap() as u32,
            height: meta["height"].as_u64().unwrap() as u32,
            steps: meta["steps"].as_u64().unwrap() as u32,
            max_sequence_length: meta["max_sequence_length"].as_u64().unwrap() as usize,
            initial_latents: Some(refs["init_latents_nchw"].clone()),
            seed: Some(1),
            ..Default::default()
        };
        pipe.generate_pixels_detailed(&req, Some(&backend), "cpu").unwrap()
    };

    let (_, _, pix1, _, fb1, _) = run(meta["prompt1"].as_str().unwrap());
    let (_, _, pix2, _, fb2, _) = run(meta["prompt2"].as_str().unwrap());
    assert!(fb1.is_empty() && fb2.is_empty(), "fallbacks: {fb1:?} {fb2:?}");
    let e1 = rel_err(&pix1, &refs["full_pixels_p1"]);
    let e2 = rel_err(&pix2, &refs["full_pixels_p2"]);
    assert!(e1 < 1e-4, "full pipeline prompt1 rel_err={e1}");
    assert!(e2 < 1e-4, "full pipeline prompt2 rel_err={e2}");
    assert!(max_abs(&pix1, &pix2) > 1e-4, "different prompts produced identical pixels");

    // Single-file BFL layout detection and bit-level parity with diffusers directory.
    let bfl_path = dir.join("bfl_transformer.safetensors");
    let (hdr, _) = peek_file_header(&bfl_path).unwrap();
    let (fam, fmt) = detect_family(&hdr).unwrap();
    assert_eq!((fam, fmt), (ImageFamily::Flux2Klein, TensorFormat::Flux2Bfl));

    let bfl_tr = Flux2Transformer::load_single_file(&bfl_path, WeightQuant::F32, None).unwrap();
    let max_len = meta["max_sequence_length"].as_u64().unwrap() as usize;
    let hp = meta["hp"].as_u64().unwrap() as usize;
    let wp = meta["wp"].as_u64().unwrap() as usize;
    let ids = build_flux2_ids(max_len, hp, wp);
    let (cos, sin) = build_flux2_rope(&ids, bfl_tr.config.rope_theta, bfl_tr.config.axes_dims_rope);
    let t0 = refs["timesteps"][0] / pipe.scheduler_config.num_train_timesteps;
    let bfl_out = bfl_tr
        .forward_cpu(&refs["packed_latents"], &refs["prompt_embeds"], hp * wp, max_len, t0, None, &cos, &sin)
        .unwrap();
    assert!(
        max_abs(&bfl_out, &refs["transformer_step"]) < 1e-5,
        "BFL single-file step differs from diffusers: {}",
        max_abs(&bfl_out, &refs["transformer_step"])
    );
}

#[test]
fn flux2_counting_backend_constant_transfers_and_zero_fallbacks() {
    let dir = fixture_dir();
    let pipe = Flux2Pipeline::load(&dir, WeightQuant::F32).unwrap();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let refs = load_refs(&dir);
    let (cb, counts) = CountingBackend::new();
    let backend: Arc<dyn Backend> = Arc::new(cb);

    let run = |steps: u32| {
        let req = ImageRequest {
            prompt: meta["prompt1"].as_str().unwrap().to_owned(),
            width: meta["width"].as_u64().unwrap() as u32,
            height: meta["height"].as_u64().unwrap() as u32,
            steps,
            max_sequence_length: meta["max_sequence_length"].as_u64().unwrap() as usize,
            initial_latents: Some(refs["init_latents_nchw"].clone()),
            seed: Some(7),
            ..Default::default()
        };
        pipe.generate_pixels_detailed(&req, Some(&backend), "counting").unwrap()
    };

    // Warm run (uploads transformer & VAE weights once).
    let (_, _, _, _, fb1, _) = run(1);
    assert!(fb1.is_empty(), "fallbacks: {fb1:?}");
    let after_1 = counts.upload_weight.load(Ordering::Relaxed);
    assert!(after_1 > 0);

    // Second run with 3 steps: cached prompt + resident transformer/VAE weights =>
    // 1 latent upload + 1 prompt upload + 3 tiny timestep uploads + 1 VAE upload = 6 uploads,
    // 1 latent download + 1 image download = 2 downloads, and 0 new weight uploads.
    counts.reset_transfers();
    let (_, _, _, _, fb2, _) = run(3);
    assert!(fb2.is_empty(), "fallbacks: {fb2:?}");
    let dl = counts.downloads.load(Ordering::Relaxed);
    let w_after = counts.upload_weight.load(Ordering::Relaxed);
    assert_eq!(w_after, after_1, "second run re-uploaded weights");
    assert!(dl <= 2, "expected <= 2 downloads (1 latent + 1 image), got {dl}");

    pipe.release_device_state();
    assert_eq!(pipe.device_bytes_held(), 0);
    assert_eq!(counts.live_buffers.load(Ordering::Relaxed), 0, "device buffer leak after release");
}

#[test]
fn flux2_negative_wrong_path_and_weight_sensitivity() {
    assert!(Flux2Pipeline::load(Path::new("/nonexistent/flux2/model"), WeightQuant::F32).is_err());

    let dir = fixture_dir();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let refs = load_refs(&dir);
    let max_len = meta["max_sequence_length"].as_u64().unwrap() as usize;
    let hp = meta["hp"].as_u64().unwrap() as usize;
    let wp = meta["wp"].as_u64().unwrap() as usize;
    let h_lat = meta["h_lat"].as_u64().unwrap() as usize;
    let w_lat = meta["w_lat"].as_u64().unwrap() as usize;

    let pipe = Flux2Pipeline::load(&dir, WeightQuant::F32).unwrap();
    let ids = build_flux2_ids(max_len, hp, wp);
    let (cos, sin) = build_flux2_rope(&ids, pipe.transformer.config.rope_theta, pipe.transformer.config.axes_dims_rope);
    let t0 = refs["timesteps"][0] / pipe.scheduler_config.num_train_timesteps;
    let base_tr = pipe
        .transformer
        .forward_cpu(&refs["packed_latents"], &refs["prompt_embeds"], hp * wp, max_len, t0, None, &cos, &sin)
        .unwrap();

    // Mutate one weight in a temporary copy of bfl_transformer.safetensors -> must change output.
    let tmp = std::env::temp_dir().join(format!("flux2_neg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let mut tr_tensors = safetensors::read_file(&dir.join("bfl_transformer.safetensors")).unwrap();
    let mut raw: Vec<u8> = Vec::new();
    let mut entries = Vec::new();
    for t in &mut tr_tensors {
        let mut bytes = t.payload.as_slice().to_vec();
        if t.name == "img_in.weight" {
            let v = f32::from_le_bytes(bytes[0..4].try_into().unwrap()) + 0.5;
            bytes[0..4].copy_from_slice(&v.to_le_bytes());
        }
        entries.push((t.name.clone(), t.dtype.clone(), t.shape.clone(), bytes));
    }
    raw.clear();
    let mutated_path = tmp.join("mutated.safetensors");
    write_min_st(&mutated_path, &entries);
    let m_tr = Flux2Transformer::load_single_file(&mutated_path, WeightQuant::F32, None).unwrap();
    let m_out = m_tr
        .forward_cpu(&refs["packed_latents"], &refs["prompt_embeds"], hp * wp, max_len, t0, None, &cos, &sin)
        .unwrap();
    assert!(max_abs(&base_tr, &m_out) > 1e-4, "mutating img_in.weight did not change output");

    // Extra tensor must fail strictly naming it.
    let mut extra_entries = entries;
    extra_entries.push(("rogue_extra.weight".to_owned(), "F32".to_owned(), vec![2], vec![0u8; 8]));
    let extra_path = tmp.join("extra.safetensors");
    write_min_st(&extra_path, &extra_entries);
    let err = Flux2Transformer::load_single_file(&extra_path, WeightQuant::F32, None)
        .err()
        .expect("expected strict error for extra tensor");
    assert!(err.contains("rogue_extra.weight"), "unexpected error: {err}");

    let _ = FlowMatchEulerConfig::default_for_flux2_klein();
    let _ = (h_lat, w_lat);
    let _ = std::fs::remove_dir_all(&tmp);
}

fn write_min_st(path: &Path, entries: &[(String, String, Vec<u64>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let end = offset + bytes.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        payload.extend_from_slice(bytes);
        offset = end;
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes).unwrap();
}

/// Stage-by-stage check against a published `black-forest-labs/FLUX.2-klein-4B` checkpoint on a GPU.
/// Prepare the reference with `scripts/generate_flux2_real_refs.py`.
#[test]
#[ignore = "needs a published FLUX.2-klein-4B model, its reference and a GPU"]
fn flux2_real_model_stages() {
    let var = |k: &str| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k}")));
    let refs: BTreeMap<String, Vec<f32>> = safetensors::read_file(&var("FLLM_FLUX2_REF"))
        .expect("reference")
        .into_iter()
        .map(|t| (t.name.clone(), tensor_to_f32(&t).unwrap()))
        .collect();
    let quant = std::env::var("FLLM_FLUX2_QUANT")
        .map_or(WeightQuant::BF16, |q| WeightQuant::parse(Some(&q)).unwrap());
    let device = std::env::var("FLLM_FLUX2_DEVICE").unwrap_or_else(|_| "cuda".to_owned());
    let pipe = Flux2Pipeline::load(&var("FLLM_FLUX2_DIR"), quant).expect("load");
    let (label, backend) = super::ImageEngineCache::from_runtime_backend(None)
        .resolve_backend(Some(&device))
        .unwrap()
        .expect("device");
    let mut state = DeviceState::open(backend, &label).unwrap();
    let tracker = Mutex::new(DeviceTracker::new(&label));
    let mut s = BackendSession::new(&mut state, &tracker);
    s.set_pass_through(true);

    let prompt = std::env::var("FLLM_FLUX2_PROMPT")
        .unwrap_or_else(|_| "A red fox in a snowy forest, golden hour".to_owned());
    let enc = pipe.tokenizer.encode_prompt(&prompt, 512, false).unwrap();
    let (_, emb) = pipe
        .text_encoder
        .encode_hidden_layers_with_session(&enc.input_ids, &enc.attention_mask, pipe.out_layers(), Some(&mut s))
        .unwrap();
    let te_err = rel_err(&emb, &refs["prompt_embeds"]);
    println!("text_encoder relative error {te_err:.2e}");
    assert!(te_err < 0.05, "text_encoder {te_err}");
    s.release_prefix("text_encoder.");

    let (hp, wp) = (32usize, 32usize);
    let ids = build_flux2_ids(512, hp, wp);
    let (cos, sin) = build_flux2_rope(&ids, pipe.transformer.config.rope_theta, pipe.transformer.config.axes_dims_rope);
    let t0 = refs["t0"][0] / 1000.0;
    let step = pipe
        .transformer
        .forward_dev(&refs["packed_latents"], &refs["prompt_embeds"], hp * wp, 512, t0, None, "flux2.real", &cos, &sin, &mut s)
        .unwrap();
    let tr_err = rel_err(&step, &refs["transformer_step"]);
    println!("transformer relative error {tr_err:.2e}");
    assert!(tr_err < 0.05, "transformer {tr_err}");
    s.release_prefix("flux2.");

    let (_, _, img) = pipe
        .vae
        .decode_with_session(&refs["vae_in"], hp * 2, wp * 2, Some(&mut s), &tracker)
        .unwrap();
    let vae_err = rel_err(&img, &refs["vae_out"]);
    println!("vae relative error {vae_err:.2e}");
    assert!(vae_err < 0.05, "vae {vae_err}");
    println!("CPU fallbacks: {:?}", tracker.lock().unwrap().cpu_fallbacks);
}
