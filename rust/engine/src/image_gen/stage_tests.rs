//! Per-stage parity tests against `diffusers`/`transformers` fixtures, `Backend`-trait parity
//! checks, and negative tests (weight perturbations, prompt sensitivity, strict loader errors).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use fllm_checkpoint::safetensors;
use serde_json::json;

use crate::backend::cpu::CpuBackend;
use crate::backend::Backend;

use super::loader::{read_json, tensor_to_f32};
use super::ops::DeviceTracker;
use super::scheduler::{calculate_shift, default_z_image_sigmas, FlowMatchEulerConfig, FlowMatchEulerScheduler};
use super::z_image::ZImagePipeline;
use super::{open_pipeline_dir, ImagePipeline, ImageRequest, WeightQuant};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/z_image_tiny")
}

fn load_ref_f32(path: &Path) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    let list = safetensors::read_file(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut map = HashMap::new();
    for t in list {
        if t.dtype == "F32" || t.dtype == "F16" || t.dtype == "BF16" {
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let data = tensor_to_f32(&t).unwrap();
            map.insert(t.name, (shape, data));
        }
    }
    map
}

fn load_ref_i64(path: &Path, key: &str) -> Vec<i64> {
    let list = safetensors::read_file(path).unwrap();
    let t = list.into_iter().find(|t| t.name == key).unwrap();
    assert_eq!(t.dtype, "I64");
    t.payload
        .as_slice()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn load_ref_u8(path: &Path, key: &str) -> Vec<u8> {
    let list = safetensors::read_file(path).unwrap();
    let t = list.into_iter().find(|t| t.name == key).unwrap();
    assert_eq!(t.dtype, "U8");
    t.payload.as_slice().to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fllm_zimage_test_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let ty = entry.file_type().unwrap();
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&from, &to);
        } else {
            fs::copy(&from, &to).unwrap();
        }
    }
}

/// Rewrites a safetensors file while optionally modifying, removing, or appending one tensor.
fn rewrite_safetensors(
    path: &Path,
    mutate: Option<(&str, f32)>,
    drop_key: Option<&str>,
    extra_key: Option<&str>,
) {
    let tensors = safetensors::read_file(path).unwrap();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::<u8>::new();
    for t in tensors {
        if drop_key == Some(t.name.as_str()) {
            continue;
        }
        let mut bytes = t.payload.as_slice().to_vec();
        if let Some((target, delta)) = mutate {
            if t.name == target {
                assert_eq!(t.dtype, "F32");
                for chunk in bytes.as_chunks_mut::<4>().0 {
                    let v = f32::from_le_bytes(*chunk) + delta;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let start = payload.len();
        payload.extend_from_slice(&bytes);
        let end = payload.len();
        header.insert(
            t.name,
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    if let Some(name) = extra_key {
        let start = payload.len();
        payload.extend_from_slice(&1.0f32.to_le_bytes());
        let end = payload.len();
        header.insert(
            name.to_owned(),
            json!({
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [start, end],
            }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).unwrap();
}

#[test]
fn stage_a_scheduler_matches_diffusers() {
    let dir = fixture_dir();
    let cfg = FlowMatchEulerConfig::load(&dir.join("scheduler/scheduler_config.json")).unwrap();
    let ref_json = read_json(&dir.join("refs/scheduler.json")).unwrap();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();

    let steps = ref_json["steps"].as_u64().unwrap() as usize;
    let h_lat = meta["h_lat"].as_u64().unwrap() as usize;
    let w_lat = meta["w_lat"].as_u64().unwrap() as usize;
    let image_seq_len = (h_lat / 2) * (w_lat / 2);
    let mu = calculate_shift(
        image_seq_len,
        cfg.base_image_seq_len,
        cfg.max_image_seq_len,
        cfg.base_shift,
        cfg.max_shift,
    );
    let ref_mu = ref_json["mu"].as_f64().unwrap() as f32;
    assert!((mu - ref_mu).abs() < 1e-6, "mu mismatch: {mu} vs {ref_mu}");

    let raw = default_z_image_sigmas(steps);
    let mut sched = FlowMatchEulerScheduler::new(cfg);
    sched.set_timesteps(&raw, Some(mu)).unwrap();

    let ref_sigmas: Vec<f32> = ref_json["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let ref_ts: Vec<f32> = ref_json["timesteps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();

    let sig_err = max_abs_diff(&sched.sigmas, &ref_sigmas);
    let ts_err = max_abs_diff(&sched.timesteps, &ref_ts);
    assert!(sig_err <= 1e-5, "sigmas max abs err {sig_err} > 1e-5");
    assert!(ts_err <= 1e-3, "timesteps max abs err {ts_err} > 1e-3");
}

#[test]
fn stage_b_tokenizer_and_text_encoder_match_diffusers() {
    let dir = fixture_dir();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let prompt = meta["prompt"].as_str().unwrap();
    let expected_rendered = meta["rendered_prompt"].as_str().unwrap();
    let max_seq = meta["max_sequence_length"].as_u64().unwrap() as usize;

    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let encoded = pipe.tokenizer.encode_prompt(prompt, max_seq, true).unwrap();
    assert_eq!(encoded.rendered_text, expected_rendered);

    let te_ref_path = dir.join("refs/text_encoder.safetensors");
    let ref_ids: Vec<u32> = load_ref_i64(&te_ref_path, "input_ids")
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let ref_mask: Vec<bool> = load_ref_u8(&te_ref_path, "attention_mask")
        .into_iter()
        .map(|x| x != 0)
        .collect();
    assert_eq!(encoded.input_ids, ref_ids);
    assert_eq!(encoded.attention_mask, ref_mask);

    let te_f32 = load_ref_f32(&te_ref_path);
    let (exp_shape, exp_emb) = &te_f32["prompt_embeds"];
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let (valid_len, got_emb) = pipe
        .text_encoder
        .encode_penultimate(&encoded.input_ids, &encoded.attention_mask, None, &tracker)
        .unwrap();
    assert_eq!(valid_len, exp_shape[0]);
    assert_eq!(got_emb.len(), exp_emb.len());
    let err = max_abs_diff(&got_emb, exp_emb);
    assert!(err < 1e-4, "text_encoder prompt_embeds max abs err {err} >= 1e-4");
}

#[test]
fn stage_c_transformer_step_matches_diffusers() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let refs = load_ref_f32(&dir.join("refs/transformer_step.safetensors"));
    let (lat_shape, latent_in) = &refs["latent_in"];
    let (_, t_norm) = &refs["t_norm"];
    let (cap_shape, cap_feats) = &refs["cap_feats"];
    let (_, exp_out) = &refs["model_out"];

    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let got = pipe
        .transformer
        .forward_single(
            latent_in,
            lat_shape[1],
            lat_shape[2],
            t_norm[0],
            cap_feats,
            cap_shape[0],
            None,
            &tracker,
        )
        .unwrap();
    let err = max_abs_diff(&got, exp_out);
    assert!(err < 1e-4, "transformer model_out max abs err {err} >= 1e-4");
}

#[test]
fn stage_d_vae_decode_matches_diffusers() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let refs = load_ref_f32(&dir.join("refs/vae_decode.safetensors"));
    let (lat_shape, latent_in) = &refs["latent_in"];
    let (exp_shape, exp_pixels) = &refs["decoded_pixels"];

    let (h, w, got) = pipe
        .vae
        .decode_scaled(latent_in, lat_shape[1], lat_shape[2])
        .unwrap();
    assert_eq!([3, h, w], [exp_shape[0], exp_shape[1], exp_shape[2]]);
    let err = max_abs_diff(&got, exp_pixels);
    assert!(err < 1e-4, "vae decoded_pixels max abs err {err} >= 1e-4");
}

#[test]
fn stage_e_full_pipeline_matches_diffusers_and_differs_per_prompt() {
    let dir = fixture_dir();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let refs = load_ref_f32(&dir.join("refs/pipeline.safetensors"));
    let (_, init_lat) = &refs["initial_latents"];
    let (_, exp1) = &refs["pixels_prompt1"];
    let (_, exp2) = &refs["pixels_prompt2"];

    let req1 = ImageRequest {
        prompt: meta["prompt"].as_str().unwrap().to_owned(),
        width: meta["width"].as_u64().unwrap() as u32,
        height: meta["height"].as_u64().unwrap() as u32,
        steps: meta["steps"].as_u64().unwrap() as u32,
        cfg_scale: meta["cfg_scale"].as_f64().unwrap() as f32,
        max_sequence_length: meta["max_sequence_length"].as_u64().unwrap() as usize,
        initial_latents: Some(init_lat.clone()),
        ..Default::default()
    };
    let mut req2 = req1.clone();
    req2.prompt = meta["prompt2"].as_str().unwrap().to_owned();

    let (w1, h1, px1, _) = pipe.generate_pixels(&req1, None, "cpu").unwrap();
    let (w2, h2, px2, _) = pipe.generate_pixels(&req2, None, "cpu").unwrap();
    assert_eq!((w1, h1), (16, 16));
    assert_eq!((w2, h2), (16, 16));

    // `output_type="np"` clips decoded output to [-1, 1] before converting to [0, 1].
    let clamped1: Vec<f32> = px1.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let clamped2: Vec<f32> = px2.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let err1 = max_abs_diff(&clamped1, exp1);
    let err2 = max_abs_diff(&clamped2, exp2);
    assert!(err1 < 1e-4, "pipeline prompt1 max abs err {err1} >= 1e-4");
    assert!(err2 < 1e-4, "pipeline prompt2 max abs err {err2} >= 1e-4");

    let prompt_diff = max_abs_diff(&px1, &px2);
    assert!(
        prompt_diff > 1e-3,
        "different prompts with identical initial latents produced nearly identical pixels (diff={prompt_diff})"
    );
}

#[test]
fn backend_trait_path_matches_cpu_and_reports_only_missing_ops() {
    let dir = fixture_dir();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let refs = load_ref_f32(&dir.join("refs/pipeline.safetensors"));
    let (_, init_lat) = &refs["initial_latents"];

    let req = ImageRequest {
        prompt: meta["prompt"].as_str().unwrap().to_owned(),
        width: meta["width"].as_u64().unwrap() as u32,
        height: meta["height"].as_u64().unwrap() as u32,
        steps: meta["steps"].as_u64().unwrap() as u32,
        cfg_scale: 0.0,
        max_sequence_length: meta["max_sequence_length"].as_u64().unwrap() as usize,
        initial_latents: Some(init_lat.clone()),
        ..Default::default()
    };

    let (_, _, cpu_px, cpu_fb) = pipe.generate_pixels(&req, None, "cpu").unwrap();
    assert!(cpu_fb.is_empty(), "pure cpu label should report no fallbacks, got {cpu_fb:?}");

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let (_, _, dev_px, dev_fb) = pipe
        .generate_pixels(&req, Some(&backend), "backend-cpu-test")
        .unwrap();
    let err = max_abs_diff(&cpu_px, &dev_px);
    assert!(err < 1e-4, "Backend-trait path differs from CPU ref: {err}");

    let expected_missing = vec![
        "text_encoder.attention_causal".to_owned(),
        "transformer.adaln_modulate".to_owned(),
        "transformer.tanh_gate_residual".to_owned(),
        "vae.conv2d".to_owned(),
        "vae.group_norm".to_owned(),
        "vae.upsample_nearest_2x".to_owned(),
    ];
    assert_eq!(
        dev_fb, expected_missing,
        "unexpected cpu_fallbacks reported by Backend path: {dev_fb:?}"
    );
}

#[test]
fn quantized_q8_0_and_q4_k_load_and_generate() {
    let dir = fixture_dir();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let refs = load_ref_f32(&dir.join("refs/pipeline.safetensors"));
    let (_, init_lat) = &refs["initial_latents"];
    let req = ImageRequest {
        prompt: meta["prompt"].as_str().unwrap().to_owned(),
        width: 16,
        height: 16,
        steps: 3,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        initial_latents: Some(init_lat.clone()),
        ..Default::default()
    };

    let p_f32 = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let p_q8 = ZImagePipeline::load(&dir, WeightQuant::Q8_0).unwrap();
    let p_q4 = ZImagePipeline::load(&dir, WeightQuant::Q4K).unwrap();

    let (_, _, px_f32, _) = p_f32.generate_pixels(&req, None, "cpu").unwrap();
    let (_, _, px_q8, _) = p_q8.generate_pixels(&req, None, "cpu").unwrap();
    let (_, _, px_q4, _) = p_q4.generate_pixels(&req, None, "cpu").unwrap();

    let diff_q8 = max_abs_diff(&px_f32, &px_q8);
    let diff_q4 = max_abs_diff(&px_f32, &px_q4);
    assert!(diff_q8 < 0.25, "Q8_0 pipeline diff too large: {diff_q8}");
    assert!(diff_q4 < 0.25, "Q4_K pipeline diff too large: {diff_q4}");
}

#[test]
fn negative_mutating_one_weight_in_each_component_changes_output() {
    let src = fixture_dir();
    let meta = read_json(&src.join("refs/meta.json")).unwrap();
    let refs = load_ref_f32(&src.join("refs/pipeline.safetensors"));
    let (_, init_lat) = &refs["initial_latents"];
    let req = ImageRequest {
        prompt: meta["prompt"].as_str().unwrap().to_owned(),
        width: 16,
        height: 16,
        steps: 3,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        initial_latents: Some(init_lat.clone()),
        ..Default::default()
    };

    let base_pipe = ZImagePipeline::load(&src, WeightQuant::F32).unwrap();
    let (_, _, base_px, _) = base_pipe.generate_pixels(&req, None, "cpu").unwrap();

    let cases = [
        (
            "text_encoder",
            "text_encoder/model.safetensors",
            "layers.0.self_attn.q_proj.weight",
        ),
        (
            "transformer",
            "transformer/diffusion_pytorch_model.safetensors",
            "layers.0.feed_forward.w2.weight",
        ),
        (
            "vae",
            "vae/diffusion_pytorch_model.safetensors",
            "decoder.conv_out.weight",
        ),
    ];

    for (label, rel_file, tensor_name) in cases {
        let tmp = TempDir::new(label);
        copy_dir_recursive(&src, tmp.path());
        rewrite_safetensors(&tmp.path().join(rel_file), Some((tensor_name, 0.25)), None, None);
        let mutated = ZImagePipeline::load(tmp.path(), WeightQuant::F32).unwrap();
        let (_, _, mod_px, _) = mutated.generate_pixels(&req, None, "cpu").unwrap();
        let diff = max_abs_diff(&base_px, &mod_px);
        assert!(
            diff > 1e-4,
            "mutating {label} tensor '{tensor_name}' did not change pipeline output (diff={diff})"
        );
    }
}

#[test]
fn negative_loader_rejects_missing_and_extra_tensors_and_bad_dirs() {
    let src = fixture_dir();

    // Missing model_index.json
    let empty = TempDir::new("empty");
    let err = open_pipeline_dir(empty.path(), WeightQuant::F32)
        .err()
        .expect("empty dir must fail");
    assert!(err.contains("model_index.json"), "got: {err}");

    // Missing tensor in transformer
    let tmp_missing = TempDir::new("missing");
    copy_dir_recursive(&src, tmp_missing.path());
    rewrite_safetensors(
        &tmp_missing.path().join("transformer/diffusion_pytorch_model.safetensors"),
        None,
        Some("layers.0.feed_forward.w2.weight"),
        None,
    );
    let err_missing = open_pipeline_dir(tmp_missing.path(), WeightQuant::F32)
        .err()
        .expect("missing tensor must fail");
    assert!(
        err_missing.contains("layers.0.feed_forward.w2.weight"),
        "error should name missing tensor, got: {err_missing}"
    );

    // Extra unconsumed tensor in vae
    let tmp_extra = TempDir::new("extra");
    copy_dir_recursive(&src, tmp_extra.path());
    rewrite_safetensors(
        &tmp_extra.path().join("vae/diffusion_pytorch_model.safetensors"),
        None,
        None,
        Some("decoder.unexpected_extra_weight"),
    );
    let err_extra = open_pipeline_dir(tmp_extra.path(), WeightQuant::F32)
        .err()
        .expect("extra tensor must fail");
    assert!(
        err_extra.contains("decoder.unexpected_extra_weight"),
        "error should name extra tensor, got: {err_extra}"
    );
}

// ---------------------------------------------------------------------------
// Counting fake Backend wrapping CpuBackend (for review item A & B tests)
// ---------------------------------------------------------------------------

use crate::backend::{
    BackendCapabilities, BackendError, DeviceBuffer, DeviceKvCache, DeviceWeight, QuantType,
    Stream,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
struct BackendCounts {
    create_stream: AtomicUsize,
    upload_weight: AtomicUsize,
    allocate_buffer: AtomicUsize,
    free_buffer: AtomicUsize,
    live_buffers: AtomicUsize,
    uploaded_keys: Mutex<Vec<String>>,
}

struct CountingBackend {
    inner: CpuBackend,
    counts: Arc<BackendCounts>,
}

impl CountingBackend {
    fn new() -> (Self, Arc<BackendCounts>) {
        let counts = Arc::new(BackendCounts::default());
        (
            Self {
                inner: CpuBackend::new(),
                counts: Arc::clone(&counts),
            },
            counts,
        )
    }
}

impl Backend for CountingBackend {
    fn name(&self) -> &str {
        "counting-cpu"
    }
    fn device_id(&self) -> usize {
        0
    }
    fn capabilities(&self) -> &BackendCapabilities {
        self.inner.capabilities()
    }
    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        self.counts.create_stream.fetch_add(1, Ordering::Relaxed);
        self.inner.create_stream()
    }
    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        let buf = self.inner.allocate_buffer(size)?;
        self.counts.allocate_buffer.fetch_add(1, Ordering::Relaxed);
        self.counts.live_buffers.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }
    fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError> {
        self.counts.free_buffer.fetch_add(1, Ordering::Relaxed);
        self.counts.live_buffers.fetch_sub(1, Ordering::Relaxed);
        self.inner.free_buffer(buffer)
    }
    fn upload_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        let w = self
            .inner
            .upload_weight(name, raw_bytes, quant_type, rows, cols, bias)?;
        self.counts.upload_weight.fetch_add(1, Ordering::Relaxed);
        // Track underlying allocations (buffer + optional bias) for leak-free drop verification.
        let n_bufs = 1 + usize::from(w.bias.is_some());
        self.counts.allocate_buffer.fetch_add(n_bufs, Ordering::Relaxed);
        self.counts.live_buffers.fetch_add(n_bufs, Ordering::Relaxed);
        self.counts
            .uploaded_keys
            .lock()
            .unwrap()
            .push(name.to_owned());
        Ok(w)
    }
    fn allocate_kv_cache(
        &self,
        layers: usize,
        pool_blocks: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        kv_kind: i32,
    ) -> Result<DeviceKvCache, BackendError> {
        self.inner.allocate_kv_cache(
            layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind,
        )
    }
}

#[test]
fn review_a_weights_and_stream_are_reused_across_steps_and_freed_on_drop() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let (fake, counts) = CountingBackend::new();
    let backend: Arc<dyn Backend> = Arc::new(fake);

    let req = ImageRequest {
        prompt: "red cat".into(),
        width: 16,
        height: 16,
        steps: 3,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(7),
        ..Default::default()
    };

    let _ = pipe.generate_pixels(&req, Some(&backend), "counting-cpu:0").unwrap();
    let streams_after_1 = counts.create_stream.load(Ordering::Relaxed);
    let uploads_after_1 = counts.upload_weight.load(Ordering::Relaxed);
    assert_eq!(streams_after_1, 1, "expected exactly 1 stream creation");
    assert!(uploads_after_1 > 0, "expected weights to be uploaded on first call");

    // Second generation call (and all 3 denoising steps inside it) must reuse weights & stream.
    let _ = pipe.generate_pixels(&req, Some(&backend), "counting-cpu:0").unwrap();
    assert_eq!(
        counts.create_stream.load(Ordering::Relaxed),
        streams_after_1,
        "second call must not create a new stream"
    );
    assert_eq!(
        counts.upload_weight.load(Ordering::Relaxed),
        uploads_after_1,
        "second call must upload zero weights"
    );

    drop(pipe);
    assert_eq!(
        counts.live_buffers.load(Ordering::Relaxed),
        0,
        "dropping pipeline must free all device weight and scratch buffers (alloc={}, free={})",
        counts.allocate_buffer.load(Ordering::Relaxed),
        counts.free_buffer.load(Ordering::Relaxed),
    );
}

#[test]
fn review_b_bf16_parity_memory_selection_oom_check_and_text_encoder_offload() {
    let dir = fixture_dir();
    let refs = load_ref_f32(&dir.join("refs/pipeline.safetensors"));
    let (_, init_lat) = &refs["initial_latents"];
    let req = ImageRequest {
        prompt: "red cat".into(),
        width: 16,
        height: 16,
        steps: 3,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        initial_latents: Some(init_lat.clone()),
        ..Default::default()
    };

    // BF16 parity vs F32
    let p_f32 = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let p_bf16 = ZImagePipeline::load(&dir, WeightQuant::BF16).unwrap();
    let (_, _, px_f32, _) = p_f32.generate_pixels(&req, None, "cpu").unwrap();
    let (_, _, px_bf16, _) = p_bf16.generate_pixels(&req, None, "cpu").unwrap();
    let diff = max_abs_diff(&px_f32, &px_bf16);
    assert!(diff < 0.05, "BF16 pipeline diff too large: {diff}");

    // Auto quant selection & pre-load OOM rejection
    let big_plan = super::select_weight_quant(&dir, None, Some(64 * 1024 * 1024), Some(64 * 1024 * 1024)).unwrap();
    assert_eq!(big_plan.quant, WeightQuant::BF16);
    assert!(!big_plan.offload_text_encoder);

    let zero_dev_err = super::select_weight_quant(&dir, None, Some(0), Some(64 * 1024 * 1024))
        .expect_err("device with 0 free bytes must error");
    assert!(zero_dev_err.contains("0 bytes free"), "got: {zero_dev_err}");

    let zero_host_err = super::select_weight_quant(&dir, None, None, Some(0))
        .expect_err("host with 0 free bytes must error");
    assert!(zero_host_err.contains("0 bytes free"), "got: {zero_host_err}");

    let oom_err = super::select_weight_quant(&dir, None, Some(1024), Some(1024))
        .expect_err("tiny memory budget must fail before loading");
    assert!(
        oom_err.contains("exceeding"),
        "expected clear OOM error, got: {oom_err}"
    );

    // Tight device budget where text encoder + transformer don't fit together triggers offload_text_encoder.
    let f32_plan = super::select_weight_quant(&dir, Some(WeightQuant::F32), None, Some(64 * 1024 * 1024)).unwrap();
    let tight_dev = ((f32_plan.transformer_bytes + f32_plan.vae_bytes) as f64 * 1.15) as u64;
    let offload_plan =
        super::select_weight_quant(&dir, Some(WeightQuant::F32), Some(tight_dev), Some(64 * 1024 * 1024))
            .unwrap();
    assert!(
        offload_plan.offload_text_encoder,
        "expected offload_text_encoder=true when device cannot fit both components"
    );

    // Verify offloaded pipeline actually releases `text_encoder.*` weights during generation.
    let p_off = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
    let (fake, counts) = CountingBackend::new();
    let backend: Arc<dyn Backend> = Arc::new(fake);
    let _ = p_off.generate_pixels(&req, Some(&backend), "counting-cpu:0").unwrap();
    let uploads_1 = counts.upload_weight.load(Ordering::Relaxed);
    let _ = p_off.generate_pixels(&req, Some(&backend), "counting-cpu:0").unwrap();
    let uploads_2 = counts.upload_weight.load(Ordering::Relaxed);
    assert!(
        uploads_2 > uploads_1,
        "with offload_text_encoder=true, text_encoder weights must be released after step 1 and re-uploaded on call 2"
    );
    drop(p_off);
    assert_eq!(counts.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn review_c_tokenizer_loads_chat_template_jinja_and_rejects_missing_template() {
    let src = fixture_dir().join("tokenizer");

    // 1. Copy tokenizer WITHOUT chat_template in tokenizer_config.json, WITH chat_template.jinja
    let tmp_jinja = TempDir::new("tok_jinja");
    fs::copy(src.join("tokenizer.json"), tmp_jinja.path().join("tokenizer.json")).unwrap();
    fs::copy(src.join("chat_template.jinja"), tmp_jinja.path().join("chat_template.jinja")).unwrap();
    let mut cfg = read_json(&src.join("tokenizer_config.json")).unwrap();
    cfg.as_object_mut().unwrap().remove("chat_template");
    fs::write(
        tmp_jinja.path().join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let tok_jinja = super::tokenizer::DiffusersTokenizer::load_with_options(tmp_jinja.path(), true).unwrap();
    let encoded = tok_jinja.encode_prompt_checked("red cat", 32, true, true).unwrap();
    let te_ref_path = fixture_dir().join("refs/text_encoder.safetensors");
    let ref_ids: Vec<u32> = load_ref_i64(&te_ref_path, "input_ids")
        .into_iter()
        .map(|x| x as u32)
        .collect();
    assert_eq!(encoded.input_ids, ref_ids);

    // 2. Remove chat_template.jinja as well -> must error when required.
    let _ = fs::remove_file(tmp_jinja.path().join("chat_template.jinja"));
    let err = super::tokenizer::DiffusersTokenizer::load_with_options(tmp_jinja.path(), true)
        .err()
        .expect("missing chat template must error when required");
    assert!(
        err.contains("chat template"),
        "expected error mentioning chat template, got: {err}"
    );
}

#[test]
fn review_d_text_encoder_skips_trailing_padding_identically() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let e32 = pipe.tokenizer.encode_prompt_checked("red cat", 32, true, true).unwrap();
    let e256 = pipe.tokenizer.encode_prompt_checked("red cat", 256, true, true).unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let (l32, emb32) = pipe
        .text_encoder
        .encode_penultimate(&e32.input_ids, &e32.attention_mask, None, &tracker)
        .unwrap();
    let (l256, emb256) = pipe
        .text_encoder
        .encode_penultimate(&e256.input_ids, &e256.attention_mask, None, &tracker)
        .unwrap();
    assert_eq!(l32, l256);
    assert_eq!(max_abs_diff(&emb32, &emb256), 0.0);
}

#[test]
fn review_e_vae_tiled_decode_and_stage_timings() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let refs = load_ref_f32(&dir.join("refs/vae_decode.safetensors"));
    let (lat_shape, latent_in) = &refs["latent_in"];
    let (h_lat, w_lat) = (lat_shape[1], lat_shape[2]);

    // Single tile covering the whole latent must match untiled decode exactly.
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let (fh, fw, full_px) = pipe.vae.decode_scaled(latent_in, h_lat, w_lat).unwrap();
    let (th1, tw1, tile_full) = pipe
        .vae
        .decode_tiled_scaled_with_session(latent_in, h_lat, w_lat, 16, 2, None, &tracker)
        .unwrap();
    assert_eq!((fh, fw), (th1, tw1));
    assert!(max_abs_diff(&full_px, &tile_full) < 1e-5);

    // Multi-tile decode with overlap produces exact shape and finite output.
    let (th2, tw2, tile_multi) = pipe
        .vae
        .decode_tiled_scaled_with_session(latent_in, h_lat, w_lat, 6, 2, None, &tracker)
        .unwrap();
    assert_eq!((fh, fw), (th2, tw2));
    assert!(tile_multi.iter().all(|v| v.is_finite()));

    // Pipeline response reports per-stage timings.
    let out = pipe
        .generate(
            &ImageRequest {
                prompt: "red cat".into(),
                width: 16,
                height: 16,
                steps: 2,
                max_sequence_length: 32,
                seed: Some(11),
                ..Default::default()
            },
            None,
            "cpu",
        )
        .unwrap();
    assert_eq!(out.elapsed_ms, out.stage_ms.total_ms);
    assert_eq!(out.seed, 11);
}

#[test]
fn review_f_transformer_rejects_mismatched_n_kv_heads() {
    let dir = fixture_dir();
    let mut cfg = read_json(&dir.join("transformer/config.json")).unwrap();
    cfg["n_kv_heads"] = json!(2);
    let err = super::z_image::ZImageTransformerConfig::from_json(&cfg)
        .expect_err("n_kv_heads != n_heads must be rejected");
    assert!(
        err.contains("n_kv_heads") && err.contains("n_heads"),
        "expected error naming n_kv_heads and n_heads, got: {err}"
    );
}

#[test]
fn review_h_omitted_seed_is_random_and_returned() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let req = ImageRequest {
        prompt: "red cat".into(),
        width: 16,
        height: 16,
        steps: 2,
        max_sequence_length: 32,
        seed: None,
        ..Default::default()
    };
    let out1 = pipe.generate(&req, None, "cpu").unwrap();
    let out2 = pipe.generate(&req, None, "cpu").unwrap();
    assert_ne!(out1.seed, out2.seed, "omitted seed must be random per call");
    assert_ne!(
        out1.png_bytes, out2.png_bytes,
        "different random seeds should produce different images"
    );

    let mut det = req;
    det.seed = Some(123456);
    let d1 = pipe.generate(&det, None, "cpu").unwrap();
    let d2 = pipe.generate(&det, None, "cpu").unwrap();
    assert_eq!(d1.seed, 123456);
    assert_eq!(d2.seed, 123456);
    assert_eq!(d1.png_bytes, d2.png_bytes);
}
