//! Per-stage parity tests against `diffusers`/`transformers` fixtures, `Backend`-trait parity
//! checks, and negative tests (weight perturbations, prompt sensitivity, strict loader errors).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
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

pub(super) fn load_ref_f32(path: &Path) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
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

pub(super) fn load_ref_i64(path: &Path, key: &str) -> Vec<i64> {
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

pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub(super) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub(super) fn new(tag: &str) -> Self {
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

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn copy_dir_recursive(src: &Path, dst: &Path) {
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
pub(super) fn rewrite_safetensors(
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

    assert!(
        dev_fb.is_empty(),
        "expected no cpu_fallbacks on CpuBackend now that all 8 image_gen ops are in Backend::Stream, got: {dev_fb:?}"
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
    AttentionParams, BackendCapabilities, BackendError, DeviceBuffer, DeviceKvCache, DeviceWeight,
    QuantType, RopeParams, SamplingParams, Stream,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
pub(super) struct BackendCounts {
    pub(super) create_stream: AtomicUsize,
    pub(super) upload_weight: AtomicUsize,
    pub(super) allocate_buffer: AtomicUsize,
    pub(super) free_buffer: AtomicUsize,
    pub(super) live_buffers: AtomicUsize,
    pub(super) uploads: AtomicUsize,
    pub(super) downloads: AtomicUsize,
    pub(super) upload_bytes: AtomicUsize,
    pub(super) download_bytes: AtomicUsize,
    pub(super) uploaded_keys: Mutex<Vec<String>>,
}

impl BackendCounts {
    pub(super) fn reset_transfers(&self) {
        self.uploads.store(0, Ordering::Relaxed);
        self.downloads.store(0, Ordering::Relaxed);
        self.upload_bytes.store(0, Ordering::Relaxed);
        self.download_bytes.store(0, Ordering::Relaxed);
    }
}

struct CountingStream {
    inner: Box<dyn Stream>,
    counts: Arc<BackendCounts>,
    fp16_linear: bool,
}

impl CountingStream {
    /// Rounds the values of a buffer to FP16, as a kernel does that converts its activations.
    fn round_to_fp16(&mut self, buf: &DeviceBuffer) -> Result<DeviceBuffer, BackendError> {
        let mut raw = vec![0u8; buf.size];
        self.inner.download(&mut raw, buf)?;
        for v in raw.chunks_mut(4) {
            let f = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            v.copy_from_slice(&half::f16::from_f32(f).to_f32().to_le_bytes());
        }
        let mut rounded = CpuBackend::new().allocate_buffer(buf.size)?;
        self.inner.upload(&mut rounded, &raw)?;
        Ok(rounded)
    }
}

impl Stream for CountingStream {
    fn synchronize(&mut self) -> Result<(), BackendError> {
        self.inner.synchronize()
    }
    fn upload(&mut self, dst: &mut DeviceBuffer, src: &[u8]) -> Result<(), BackendError> {
        self.counts.uploads.fetch_add(1, Ordering::Relaxed);
        self.counts.upload_bytes.fetch_add(src.len(), Ordering::Relaxed);
        self.inner.upload(dst, src)
    }
    fn download(&mut self, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError> {
        self.counts.downloads.fetch_add(1, Ordering::Relaxed);
        self.counts.download_bytes.fetch_add(dst.len(), Ordering::Relaxed);
        self.inner.download(dst, src)
    }
    fn copy_buffer(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        self.inner.copy_buffer(dst, src)
    }
    fn embedding_lookup(
        &mut self,
        out: &mut DeviceBuffer,
        ids: &[i64],
        weight: &DeviceWeight,
    ) -> Result<(), BackendError> {
        self.inner.embedding_lookup(out, ids, weight)
    }
    fn rms_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
    ) -> Result<(), BackendError> {
        self.inner.rms_norm(out, x, weight, eps)
    }
    fn layer_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        eps: f32,
    ) -> Result<(), BackendError> {
        self.inner.layer_norm(out, x, weight, bias, eps)
    }
    fn rope(
        &mut self,
        q: &mut DeviceBuffer,
        k: &mut DeviceBuffer,
        positions: &[usize],
        params: &RopeParams,
    ) -> Result<(), BackendError> {
        self.inner.rope(q, k, positions, params)
    }
    fn quantized_linear(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
    ) -> Result<(), BackendError> {
        if !self.fp16_linear {
            return self.inner.quantized_linear(out, x, weight, bias);
        }
        let x = self.round_to_fp16(x)?;
        self.inner.quantized_linear(out, &x, weight, bias)?;
        let y = self.round_to_fp16(out)?;
        self.inner.copy_buffer(out, &y)
    }
    fn swiglu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        self.inner.swiglu(out, gate, up)
    }
    fn geglu(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        self.inner.geglu(out, gate, up)
    }
    fn supports_arch_ops(&self) -> bool {
        self.inner.supports_arch_ops()
    }
    fn activation(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        mode: i32,
    ) -> Result<(), BackendError> {
        self.inner.activation(out, x, mode)
    }
    fn residual_add(
        &mut self,
        x: &mut DeviceBuffer,
        residual: &DeviceBuffer,
        scale: f32,
    ) -> Result<(), BackendError> {
        self.inner.residual_add(x, residual, scale)
    }
    fn attn_encoder(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        cu_seqlens: &[i32],
        batch_size: usize,
        total_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window: Option<usize>,
        global_tokens: Option<&[i32]>,
    ) -> Result<(), BackendError> {
        self.inner.attn_encoder(
            out, q, k, v, cu_seqlens, batch_size, total_tokens, heads, kv_heads, head_dim, scale,
            window, global_tokens,
        )
    }
    fn attn_encoder_causal(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        valid_mask: Option<&[u8]>,
    ) -> Result<(), BackendError> {
        self.inner.attn_encoder_causal(
            out, q, k, v, seq_len, heads, kv_heads, head_dim, scale, valid_mask,
        )
    }
    fn adaln_modulate(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        self.inner.adaln_modulate(out, x, scale, rows, dim)
    }
    fn tanh_gate_residual(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        self.inner.tanh_gate_residual(x, branch, gate, rows, dim)
    }
    fn conv2d_nchw(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        pad: usize,
    ) -> Result<(), BackendError> {
        self.inner
            .conv2d_nchw(out, x, weight, bias, c_in, h, w, c_out, kh, kw, pad)
    }
    fn group_norm_nchw(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
        num_groups: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        self.inner
            .group_norm_nchw(out, x, weight, bias, c, h, w, num_groups, eps)
    }
    fn upsample_nearest_2x(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), BackendError> {
        self.inner.upsample_nearest_2x(out, x, c, h, w)
    }
    fn copy_range(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_off: usize,
        src: &DeviceBuffer,
        src_off: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        self.inner.copy_range(dst, dst_off, src, src_off, len)
    }
    fn transpose_2d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        self.inner.transpose_2d(out, x, rows, cols)
    }
    fn attention_paged(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        self.inner
            .attention_paged(out, q, kv, block_tables, lengths, layer_idx, params)
    }
    fn kv_cache_write(
        &mut self,
        kv: &DeviceKvCache,
        layer_idx: usize,
        slots: &[usize],
        k: &DeviceBuffer,
        v: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        self.inner.kv_cache_write(kv, layer_idx, slots, k, v)
    }
    fn moe_route(
        &mut self,
        weights_out: &mut DeviceBuffer,
        indices_out: &mut DeviceBuffer,
        router_logits: &DeviceBuffer,
        num_experts: usize,
        top_k: usize,
    ) -> Result<(), BackendError> {
        self.inner
            .moe_route(weights_out, indices_out, router_logits, num_experts, top_k)
    }
    fn moe_expert_gemm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        expert_weights: &[DeviceWeight],
        expert_indices: &DeviceBuffer,
        expert_weights_buf: &DeviceBuffer,
        top_k: usize,
    ) -> Result<(), BackendError> {
        self.inner.moe_expert_gemm(
            out,
            x,
            expert_weights,
            expert_indices,
            expert_weights_buf,
            top_k,
        )
    }
    fn sampling_logits(
        &mut self,
        token_ids_out: &mut [u32],
        logits: &DeviceBuffer,
        params: &SamplingParams,
    ) -> Result<(), BackendError> {
        self.inner.sampling_logits(token_ids_out, logits, params)
    }
    fn relative_l1(&mut self, a: &DeviceBuffer, b: &DeviceBuffer, elems: usize) -> Result<f32, BackendError> {
        self.inner.relative_l1(a, b, elems)
    }
    fn row_add_broadcast(
        &mut self,
        x: &mut DeviceBuffer,
        bias: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        self.inner.row_add_broadcast(x, bias, rows, dim)
    }
    fn row_gate_residual(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        self.inner.row_gate_residual(x, branch, gate, rows, dim)
    }
    fn quick_gelu(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        self.inner.quick_gelu(out, x)
    }
    fn attn_bias(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        bias: &DeviceBuffer,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        self.inner
            .attn_bias(out, q, k, v, bias, seq_len, heads, kv_heads, head_dim, scale)
    }
}

pub(super) struct CountingBackend {
    inner: CpuBackend,
    counts: Arc<BackendCounts>,
    fp16_linear: bool,
}

impl CountingBackend {
    pub(super) fn new() -> (Self, Arc<BackendCounts>) {
        let counts = Arc::new(BackendCounts::default());
        (
            Self {
                inner: CpuBackend::new(),
                counts: Arc::clone(&counts),
                fp16_linear: false,
            },
            counts,
        )
    }

    /// A device whose linear kernels take and return FP16 activations.
    pub(super) fn with_fp16_linear() -> Self {
        Self { fp16_linear: true, ..Self::new().0 }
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
        let inner = self.inner.create_stream()?;
        Ok(Box::new(CountingStream {
            inner,
            counts: Arc::clone(&self.counts),
            fp16_linear: self.fp16_linear,
        }))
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

fn clone_transformer_with_extra_layers(src: &Path, dst: &Path, target_layers: usize) {
    copy_dir_recursive(src, dst);
    let cfg_path = dst.join("transformer/config.json");
    let mut cfg = read_json(&cfg_path).unwrap();
    let orig_layers = cfg["n_layers"].as_u64().unwrap() as usize;
    assert!(target_layers > orig_layers);
    cfg["n_layers"] = json!(target_layers);
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    let st_path = dst.join("transformer/diffusion_pytorch_model.safetensors");
    let tensors = safetensors::read_file(&st_path).unwrap();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::<u8>::new();
    for t in &tensors {
        let start = payload.len();
        payload.extend_from_slice(t.payload.as_slice());
        let end = payload.len();
        header.insert(
            t.name.clone(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    for new_i in orig_layers..target_layers {
        let src_i = new_i % orig_layers;
        let src_prefix = format!("layers.{src_i}.");
        let dst_prefix = format!("layers.{new_i}.");
        for t in &tensors {
            if let Some(rest) = t.name.strip_prefix(&src_prefix) {
                let start = payload.len();
                payload.extend_from_slice(t.payload.as_slice());
                let end = payload.len();
                header.insert(
                    format!("{dst_prefix}{rest}"),
                    json!({
                        "dtype": t.dtype,
                        "shape": t.shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
        }
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    drop(tensors); // (Windows does not write to a file that is still mapped)
    fs::write(st_path, out).unwrap();
}

fn measure_transfers_for_layers(dir: &Path, expected_n_layers: usize) -> (usize, usize, usize, usize) {
    let pipe = ZImagePipeline::load(dir, WeightQuant::F32).unwrap();
    assert_eq!(pipe.transformer.config.n_layers, expected_n_layers);
    let (fake, counts) = CountingBackend::new();
    let backend: Arc<dyn Backend> = Arc::new(fake);
    let base_req = ImageRequest {
        prompt: "red cat".into(),
        width: 16,
        height: 16,
        steps: 1,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(42),
        ..Default::default()
    };

    // Warm-up call uploads weights, norm vectors, pad tokens, and creates 1 stream.
    let (_, _, _, fb0) = pipe
        .generate_pixels(&base_req, Some(&backend), "counting-cpu:0")
        .unwrap();
    assert!(fb0.is_empty(), "expected zero fallbacks on CountingBackend, got {fb0:?}");
    let streams_after_warm = counts.create_stream.load(Ordering::Relaxed);
    let weights_after_warm = counts.upload_weight.load(Ordering::Relaxed);
    assert_eq!(streams_after_warm, 1);

    // 1 denoising step (a new prompt: a known one skips the text encoder)
    counts.reset_transfers();
    let mut r1 = base_req.clone();
    r1.steps = 1;
    r1.prompt = "blue dog".into();
    let _ = pipe
        .generate_pixels(&r1, Some(&backend), "counting-cpu:0")
        .unwrap();
    let up1 = counts.uploads.load(Ordering::Relaxed);
    let dl1 = counts.downloads.load(Ordering::Relaxed);

    counts.reset_transfers();
    let _ = pipe.generate_pixels(&r1, Some(&backend), "counting-cpu:0").unwrap();
    assert_eq!(counts.downloads.load(Ordering::Relaxed), dl1 - 1, "a known prompt needs no text encoder");

    // 4 denoising steps
    counts.reset_transfers();
    let mut r4 = base_req;
    r4.steps = 4;
    r4.prompt = "grey cat".into();
    let _ = pipe
        .generate_pixels(&r4, Some(&backend), "counting-cpu:0")
        .unwrap();
    let up4 = counts.uploads.load(Ordering::Relaxed);
    let dl4 = counts.downloads.load(Ordering::Relaxed);

    assert_eq!(counts.create_stream.load(Ordering::Relaxed), streams_after_warm);
    assert_eq!(counts.upload_weight.load(Ordering::Relaxed), weights_after_warm);

    drop(pipe);
    assert_eq!(counts.live_buffers.load(Ordering::Relaxed), 0);
    (up1, dl1, up4, dl4)
}

#[test]
fn point_4_constant_uploads_and_downloads_per_denoising_step() {
    let dir = fixture_dir();
    let orig_layers = read_json(&dir.join("transformer/config.json")).unwrap()["n_layers"]
        .as_u64()
        .unwrap() as usize;
    let doubled = TempDir::new("doubled_layers");
    clone_transformer_with_extra_layers(&dir, doubled.path(), orig_layers * 2);

    // Measure original and doubled layer counts: transfers per step must be identical & constant.
    let (up1_a, dl1_a, up4_a, dl4_a) = measure_transfers_for_layers(&dir, orig_layers);
    let (up1_b, dl1_b, up4_b, dl4_b) = measure_transfers_for_layers(doubled.path(), orig_layers * 2);

    // Per call with cfg_scale=0:
    //   text_encoder: 0 float uploads, 1 download
    //   prepare_caption_dev: 1 upload, 0 downloads
    //   per denoising step: 2 uploads (t_emb + x_padded), 1 download (unpatchified output)
    //   vae: 1 upload, 1 download
    assert_eq!((up1_a, dl1_a), (4, 3), "1-step full pipeline transfers ({orig_layers} layers)");
    assert_eq!((up4_a, dl4_a), (10, 6), "4-step full pipeline transfers ({orig_layers} layers)");
    assert_eq!((up4_a - up1_a) / 3, 2, "uploads per step must be 2");
    assert_eq!((dl4_a - dl1_a) / 3, 1, "downloads per step must be 1");

    assert_eq!(
        (up1_b, dl1_b, up4_b, dl4_b),
        (up1_a, dl1_a, up4_a, dl4_a),
        "doubling n_layers from {orig_layers} to {} must not increase uploads/downloads",
        orig_layers * 2
    );

    // Also verify standalone text_encoder (0 uploads, 1 download) and vae (1 upload, 1 download).
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let (fake, counts) = CountingBackend::new();
    let backend: Arc<dyn Backend> = Arc::new(fake);
    let tok = pipe.tokenizer.encode_prompt_checked("red cat", 32, true, true).unwrap();
    let mut state = super::ops::DeviceState::open(Arc::clone(&backend), "counting-cpu:0").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu:0"));
    {
        let mut s = super::ops::BackendSession::new(&mut state, &tracker);
        // Warm up static norm/conv weights.
        let _ = pipe.text_encoder.encode_penultimate_with_session(&tok.input_ids, &tok.attention_mask, Some(&mut s)).unwrap();
        let dummy_lat = vec![0.0f32; pipe.vae.config.latent_channels * 2 * 2];
        let _ = pipe.vae.decode_with_session(&dummy_lat, 2, 2, Some(&mut s), &tracker).unwrap();

        counts.reset_transfers();
        let _ = pipe.text_encoder.encode_penultimate_with_session(&tok.input_ids, &tok.attention_mask, Some(&mut s)).unwrap();
        assert_eq!(counts.uploads.load(Ordering::Relaxed), 0, "text_encoder must do 0 float uploads");
        assert_eq!(counts.downloads.load(Ordering::Relaxed), 1, "text_encoder must do 1 download");

        counts.reset_transfers();
        let _ = pipe.vae.decode_with_session(&dummy_lat, 2, 2, Some(&mut s), &tracker).unwrap();
        assert_eq!(counts.uploads.load(Ordering::Relaxed), 1, "vae must do 1 upload");
        assert_eq!(counts.downloads.load(Ordering::Relaxed), 1, "vae must do 1 download");
    }
    drop(state);
    assert_eq!(counts.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn point_6_release_host_weights_keeps_device_generation_working() {
    let dir = fixture_dir();
    let req = ImageRequest {
        prompt: "red cat".into(),
        width: 16,
        height: 16,
        steps: 2,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(99),
        ..Default::default()
    };

    // 1. Non-offloaded discrete backend: both text_encoder and transformer host copies drop automatically.
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let (fake, counts) = CountingBackend::new();
    let backend: Arc<dyn Backend> = Arc::new(fake);
    let (_, _, px1, fb1) = pipe.generate_pixels(&req, Some(&backend), "counting-cpu:0").unwrap();
    assert!(fb1.is_empty());
    assert!(pipe.transformer.is_host_released(), "transformer host copy should be released after device upload");
    assert!(pipe.text_encoder.is_host_released(), "text_encoder host copy should be released when offload=false");
    assert_eq!(pipe.release_host_weights(), 0, "second release_host_weights must report 0 bytes");

    let uploads_after_1 = counts.upload_weight.load(Ordering::Relaxed);
    let (_, _, px2, fb2) = pipe.generate_pixels(&req, Some(&backend), "counting-cpu:0").unwrap();
    assert!(fb2.is_empty());
    assert_eq!(counts.upload_weight.load(Ordering::Relaxed), uploads_after_1);
    assert!(max_abs_diff(&px1, &px2) < 1e-5, "device generation after host release must match identically");

    // Switching back to CPU after host release must fail explicitly instead of silently miscomputing.
    let err = pipe
        .generate_pixels(&req, None, "cpu")
        .expect_err("CPU execution after releasing host weight copies must error");
    assert!(
        err.contains("host copy was already released"),
        "expected clear released-host error, got: {err}"
    );
    drop(pipe);
    assert_eq!(counts.live_buffers.load(Ordering::Relaxed), 0);

    // 2. With offload_text_encoder=true, both transformer and text_encoder keep host weights so
    // request #2 can release transformer.* from VRAM before re-uploading text_encoder.*.
    let p_off = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
    let (fake2, counts2) = CountingBackend::new();
    let backend2: Arc<dyn Backend> = Arc::new(fake2);
    let _ = p_off.generate_pixels(&req, Some(&backend2), "counting-cpu:0").unwrap();
    assert!(
        !p_off.transformer.is_host_released(),
        "offloaded pipeline must retain transformer host weights so repeat prompts can evict transformer before re-uploading text_encoder"
    );
    assert!(
        !p_off.text_encoder.is_host_released(),
        "offloaded text_encoder must retain host weights so it can re-upload on the next prompt"
    );
    let _ = p_off.generate_pixels(&req, Some(&backend2), "counting-cpu:0").unwrap();
    drop(p_off);
    assert_eq!(counts2.live_buffers.load(Ordering::Relaxed), 0);
}

#[derive(Default)]
pub(super) struct BudgetState {
    cap_bytes: AtomicU64,
    used_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    live_buffers: AtomicUsize,
    fail_on_alloc: Mutex<Option<usize>>,
}

impl BudgetState {
    pub(super) fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes: AtomicU64::new(cap_bytes),
            ..Default::default()
        }
    }

    fn try_reserve(&self, bytes: u64) -> Result<(), BackendError> {
        {
            let mut countdown = self.fail_on_alloc.lock().unwrap();
            if let Some(left) = countdown.as_mut() {
                if *left == 0 {
                    *countdown = None;
                    return Err(BackendError::OutOfMemory {
                        requested: bytes as usize,
                        available: 0,
                    });
                }
                *left -= 1;
            }
        }
        let cap = self.cap_bytes.load(Ordering::Relaxed);
        let mut cur = self.used_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_add(bytes);
            if next > cap {
                return Err(BackendError::OutOfMemory {
                    requested: bytes as usize,
                    available: cap.saturating_sub(cur) as usize,
                });
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let mut peak = self.peak_bytes.load(Ordering::Relaxed);
                    while next > peak {
                        match self.peak_bytes.compare_exchange_weak(
                            peak,
                            next,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        ) {
                            Ok(_) => break,
                            Err(actual) => peak = actual,
                        }
                    }
                    return Ok(());
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, bytes: u64) {
        self.used_bytes.fetch_sub(bytes, Ordering::SeqCst);
    }

    pub(super) fn free_bytes(&self) -> u64 {
        let cap = self.cap_bytes.load(Ordering::Relaxed);
        let used = self.used_bytes.load(Ordering::Relaxed);
        cap.saturating_sub(used)
    }
}

pub(super) struct BudgetBackend {
    inner: CpuBackend,
    state: Arc<BudgetState>,
}

impl BudgetBackend {
    pub(super) fn new(cap_bytes: u64) -> (Self, Arc<BudgetState>) {
        let state = Arc::new(BudgetState::new(cap_bytes));
        (
            Self {
                inner: CpuBackend::new(),
                state: Arc::clone(&state),
            },
            state,
        )
    }
}

impl Backend for BudgetBackend {
    fn name(&self) -> &str {
        "budget-cpu"
    }
    fn device_id(&self) -> usize {
        0
    }
    fn capabilities(&self) -> &BackendCapabilities {
        self.inner.capabilities()
    }
    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        self.inner.create_stream()
    }
    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        self.state.try_reserve(size as u64)?;
        match self.inner.allocate_buffer(size) {
            Ok(buf) => {
                self.state.live_buffers.fetch_add(1, Ordering::SeqCst);
                Ok(buf)
            }
            Err(e) => {
                self.state.release(size as u64);
                Err(e)
            }
        }
    }
    fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError> {
        let size = buffer.size as u64;
        let res = self.inner.free_buffer(buffer);
        self.state.live_buffers.fetch_sub(1, Ordering::SeqCst);
        self.state.release(size);
        res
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
        let bias_bytes = bias.map_or(0u64, |b| (b.len() * 4) as u64);
        let w_bytes = raw_bytes.len() as u64;
        self.state.try_reserve(w_bytes)?;
        if bias_bytes > 0 {
            if let Err(e) = self.state.try_reserve(bias_bytes) {
                self.state.release(w_bytes);
                return Err(e);
            }
        }
        match self.inner.upload_weight(name, raw_bytes, quant_type, rows, cols, bias) {
            Ok(w) => {
                let n = 1 + usize::from(w.bias.is_some());
                self.state.live_buffers.fetch_add(n, Ordering::SeqCst);
                Ok(w)
            }
            Err(e) => {
                self.state.release(w_bytes + bias_bytes);
                Err(e)
            }
        }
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
fn memory_cuda_device_weight_bytes_matches_real_layouts() {
    use crate::backend::cuda_device_weight_bytes;
    let (rows, cols) = (512usize, 512usize);
    // Q4_K with Marlin enabled on sm_89 (L4): dual raw (0.5625) + Marlin (0.625) = 1.1875 bytes/weight
    let q4k_dual = cuda_device_weight_bytes(QuantType::Q4_K, rows, cols, 89, false, false, true, true);
    assert_eq!(q4k_dual, (rows * cols * 19 / 16) as u64, "Q4_K dual Marlin must be 1.1875 B/elem");
    // Q4_K without Marlin: raw 144/256 = 0.5625 B/elem
    let q4k_raw = cuda_device_weight_bytes(QuantType::Q4_K, rows, cols, 89, false, false, false, true);
    assert_eq!(q4k_raw, (rows * (cols / 256) * 144) as u64);
    // Q8_0 Marlin on sm_89: align256(rows*cols) + (cols/32)*rows*2
    let q8_marlin = cuda_device_weight_bytes(QuantType::Q8_0, rows, cols, 89, false, false, true, true);
    let q8_expected = ((rows * cols).div_ceil(256) * 256 + (cols / 32) * rows * 2) as u64;
    assert_eq!(q8_marlin, q8_expected);
    // Q8_0 non-Marlin (e.g. BF16 activations or ROCm) with cols=300 padded to 512 (16 blocks)
    let q8_padded = cuda_device_weight_bytes(QuantType::Q8_0, 128, 320, 89, true, false, false, false);
    assert_eq!(q8_padded, (128 * 16 * 34) as u64);
    // Q6_K padded from 210 to 224 bytes per super-block
    let q6k = cuda_device_weight_bytes(QuantType::Q6_K, 256, 512, 89, false, false, false, false);
    assert_eq!(q6k, (256 * 2 * 224) as u64);
    // BF16 and F16 stay 2 B/elem; F32 is 4 B/elem
    assert_eq!(cuda_device_weight_bytes(QuantType::BF16, rows, cols, 75, false, false, true, true), (rows * cols * 2) as u64);
    assert_eq!(cuda_device_weight_bytes(QuantType::F32, rows, cols, 89, false, false, true, true), (rows * cols * 4) as u64);
}

/// A device that stores a matrix in half the bytes when nothing but matrix products read it.
struct LinearOnlyBackend(CpuBackend, Mutex<Vec<(String, bool)>>);

impl Backend for LinearOnlyBackend {
    fn name(&self) -> &str {
        "linear-only"
    }
    fn device_id(&self) -> usize {
        0
    }
    fn capabilities(&self) -> &BackendCapabilities {
        self.0.capabilities()
    }
    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        self.0.create_stream()
    }
    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        self.0.allocate_buffer(size)
    }
    fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError> {
        self.0.free_buffer(buffer)
    }
    fn device_weight_bytes(&self, _: QuantType, rows: usize, cols: usize) -> u64 {
        (rows * cols * 2) as u64
    }
    fn device_linear_weight_bytes(&self, _: QuantType, rows: usize, cols: usize) -> u64 {
        (rows * cols) as u64
    }
    fn upload_weight(&self, name: &str, raw: &[u8], quant: QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<DeviceWeight, BackendError> {
        self.1.lock().unwrap().push((name.to_owned(), false));
        self.0.upload_weight(name, raw, quant, rows, cols, bias)
    }
    fn upload_linear_weight(&self, name: &str, raw: &[u8], quant: QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<DeviceWeight, BackendError> {
        self.1.lock().unwrap().push((name.to_owned(), true));
        self.0.upload_weight(name, raw, quant, rows, cols, bias)
    }
    fn allocate_kv_cache(&self, layers: usize, blocks: usize, size: usize, heads: usize, dim: usize, value_dim: usize, kind: i32) -> Result<DeviceKvCache, BackendError> {
        self.0.allocate_kv_cache(layers, blocks, size, heads, dim, value_dim, kind)
    }
}

#[test]
fn only_the_token_embeddings_are_uploaded_and_planned_with_every_layout() {
    let dir = fixture_dir();
    let backend = Arc::new(LinearOnlyBackend(CpuBackend::new(), Mutex::new(Vec::new())));
    let req = ImageRequest {
        prompt: "red cat".into(),
        width: 16,
        height: 16,
        steps: 1,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(3),
        ..Default::default()
    };
    let device: Arc<dyn Backend> = backend.clone();
    ZImagePipeline::load(&dir, WeightQuant::F32).unwrap().generate_pixels(&req, Some(&device), "linear-only:0").unwrap();
    let uploads = backend.1.lock().unwrap().clone();
    let full: Vec<&str> = uploads.iter().filter(|(_, linear)| !linear).map(|(name, _)| name.as_str()).collect();
    assert_eq!(full, ["text_encoder.embed_tokens"]);
    assert!(uploads.len() > 20, "{uploads:?}");

    let elements = |part: &str, embedding: bool| -> u64 {
        let shapes = super::loader::component_tensor_shapes(&dir.join(part)).unwrap();
        shapes.iter().filter(|(n, s)| s.len() == 2 && n.contains("embed_tokens") == embedding).map(|(_, s)| (s[0] * s[1]) as u64).sum()
    };
    let vectors = |part: &str| -> u64 {
        let shapes = super::loader::component_tensor_shapes(&dir.join(part)).unwrap();
        shapes.iter().filter(|(_, s)| s.len() != 2).map(|(_, s)| 4 * s.iter().product::<usize>() as u64).sum()
    };
    let plan = super::plan_image_memory(&dir, Some(WeightQuant::F32), None, None, Some(device.as_ref()), 16, 16, 32).unwrap();
    assert_eq!(plan.text_encoder_bytes, elements("text_encoder", false) + 2 * elements("text_encoder", true) + vectors("text_encoder"));
    assert_eq!(plan.transformer_bytes, elements("transformer", false) + vectors("transformer"));
}

#[test]
fn memory_activation_planning_selects_tiling_offload_and_smaller_quant() {
    let dir = fixture_dir();
    let small = super::plan_image_memory(&dir, Some(WeightQuant::BF16), Some(512 << 20), None, None, 16, 16, 32).unwrap();
    let large = super::plan_image_memory(&dir, Some(WeightQuant::BF16), Some(512 << 20), None, None, 1024, 1024, 256).unwrap();
    assert!(
        large.activation_bytes > small.activation_bytes * 100,
        "1024x1024 activations ({}) must dwarf 16x16 ({})",
        large.activation_bytes,
        small.activation_bytes
    );
    assert!(large.vae_act_bytes > 0 && large.transformer_act_bytes > 0);
    // Plenty of budget fits untiled BF16 resident.
    let untiled_peak = large.total_host_bytes + large.activation_bytes;
    let fits_untiled = super::plan_image_memory(&dir, Some(WeightQuant::BF16), Some((untiled_peak as f64 * 1.15) as u64), None, None, 1024, 1024, 256).unwrap();
    assert_eq!(fits_untiled.vae_tile_size, None);
    assert!(!fits_untiled.offload_text_encoder);
    // Tight budget below `total_host + peak_act` (at 16x16 where weights dominate) must trigger offload.
    let small_f32 = super::plan_image_memory(&dir, Some(WeightQuant::F32), None, None, None, 16, 16, 32).unwrap();
    let tight_for_resident = ((small_f32.transformer_bytes + small_f32.vae_bytes + small_f32.activation_bytes) as f64 * 1.15) as u64;
    let replanned = super::plan_image_memory(&dir, Some(WeightQuant::F32), Some(tight_for_resident), None, None, 16, 16, 32).unwrap();
    assert!(
        replanned.offload_text_encoder,
        "tight budget must trigger offload_text_encoder, got: {replanned:?}"
    );
    // Test automatic VAE tiling using the actual tiny fixture dimensions where untiled VAE dominates.
    let vae_untiled = super::estimate_vae_act_bytes(&dir.join("vae"), 160, 160, None).2;
    let vae_tiled_32 = super::estimate_vae_act_bytes(&dir.join("vae"), 160, 160, Some(32)).2;
    assert!(
        vae_tiled_32 < vae_untiled,
        "tile_size=32 ({vae_tiled_32}) must use less VAE memory than default tile=64 ({vae_untiled})"
    );
    // When requested=None and budget is tighter than BF16, planner downgrades to Q8_0 or Q4_K.
    let w_bf16 = super::plan_image_memory(&dir, Some(WeightQuant::BF16), None, None, None, 16, 16, 32).unwrap();
    let cap_below_bf16 = (w_bf16.total_host_bytes as f64 * 0.95) as u64;
    let downgraded = super::plan_image_memory(&dir, None, Some(cap_below_bf16), None, None, 16, 16, 32).unwrap();
    assert!(
        matches!(downgraded.quant, WeightQuant::Q8_0 | WeightQuant::Q4K),
        "expected downgrade below BF16, got {:?}",
        downgraded.quant
    );
}

#[test]
fn memory_budget_backend_offload_second_request_replan_prune_and_error_recovery() {
    let dir = fixture_dir();
    let req_small = ImageRequest {
        prompt: "red cat".into(),
        model: Some(dir.to_str().unwrap().to_owned()),
        width: 16,
        height: 16,
        steps: 2,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(11),
        ..Default::default()
    };

    // 1. Second request with offload_text_encoder=true under a hard cap SMALLER than resident total!
    let f32_plan = super::plan_image_memory(&dir, Some(WeightQuant::F32), None, None, None, 16, 16, 32).unwrap();
    // Measure exact peak of offloaded mode on an unbounded BudgetBackend first, then cap right above it
    // (strictly below the non-offloaded peak so resident mode MUST fail with OutOfMemory).
    let (probe_be, probe_state) = BudgetBackend::new(64 << 20);
    let probe_arc: Arc<dyn Backend> = Arc::new(probe_be);
    let p_probe = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
    p_probe.generate_pixels(&req_small, Some(&probe_arc), "budget-cpu:0").unwrap();
    let off_peak = probe_state.peak_bytes.load(Ordering::Relaxed);
    drop(p_probe);

    let (res_probe, res_state) = BudgetBackend::new(64 << 20);
    let res_arc: Arc<dyn Backend> = Arc::new(res_probe);
    let p_res = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, false).unwrap();
    p_res.generate_pixels(&req_small, Some(&res_arc), "budget-cpu:0").unwrap();
    let res_peak = res_state.peak_bytes.load(Ordering::Relaxed);
    drop(p_res);

    assert!(
        off_peak < res_peak,
        "offloaded peak ({off_peak}) must be strictly smaller than resident peak ({res_peak})"
    );
    let cap_offload = off_peak + 1024;
    assert!(cap_offload < res_peak, "cap {cap_offload} must reject resident mode ({res_peak})");

    // Resident mode MUST OOM under cap_offload.
    let (res_fail_be, _) = BudgetBackend::new(cap_offload);
    let res_fail_arc: Arc<dyn Backend> = Arc::new(res_fail_be);
    let p_fail = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, false).unwrap();
    let res_err = p_fail
        .generate_pixels(&req_small, Some(&res_fail_arc), "budget-cpu:0")
        .expect_err("resident mode must OOM under offload-sized cap");
    assert!(res_err.contains("Out of memory"), "got: {res_err}");
    drop(p_fail);

    // Offloaded mode MUST succeed on BOTH request #1 AND request #2 under the same cap!
    let (budget, bstate) = BudgetBackend::new(cap_offload);
    let backend: Arc<dyn Backend> = Arc::new(budget);
    let pipe = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
    pipe.generate_pixels(&req_small, Some(&backend), "budget-cpu:0").unwrap();
    pipe.generate_pixels(&req_small, Some(&backend), "budget-cpu:0").unwrap();
    assert!(
        bstate.peak_bytes.load(Ordering::Relaxed) <= cap_offload,
        "peak {} exceeded cap {cap_offload}",
        bstate.peak_bytes.load(Ordering::Relaxed)
    );
    assert!(f32_plan.total_host_bytes > 0);
    drop(pipe);
    assert_eq!(bstate.live_buffers.load(Ordering::SeqCst), 0);
    assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 0);

    // 2. Scratch & RoPE pruning across different image sizes and prompt lengths.
    let (prune_be, prune_state) = BudgetBackend::new(64 << 20);
    let prune_arc: Arc<dyn Backend> = Arc::new(prune_be);
    let pipe_p = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let req_big = ImageRequest {
        width: 32,
        height: 32,
        max_sequence_length: 64,
        prompt: "a very long descriptive prompt about a green frog sitting on a lily pad in sunshine".into(),
        ..req_small.clone()
    };
    pipe_p.generate_pixels(&req_small, Some(&prune_arc), "budget-cpu:0").unwrap();
    let used_after_small = prune_state.used_bytes.load(Ordering::SeqCst);
    let live_after_small = prune_state.live_buffers.load(Ordering::SeqCst);
    pipe_p.generate_pixels(&req_big, Some(&prune_arc), "budget-cpu:0").unwrap();
    // Run the small size again: all large scratch/RoPE buffers from req_big must be pruned!
    pipe_p.generate_pixels(&req_small, Some(&prune_arc), "budget-cpu:0").unwrap();
    let used_after_return = prune_state.used_bytes.load(Ordering::SeqCst);
    let live_after_return = prune_state.live_buffers.load(Ordering::SeqCst);
    assert_eq!(
        (live_after_return, used_after_return),
        (live_after_small, used_after_small),
        "unused scratch buffers from larger request must be pruned (before: {live_after_small} bufs/{used_after_small} B, after: {live_after_return} bufs/{used_after_return} B)"
    );

    // 3. Error rollback: inject mid-request OOM after warm-up and verify zero leaked bytes + recovery.
    let used_before_err = prune_state.used_bytes.load(Ordering::SeqCst);
    let live_before_err = prune_state.live_buffers.load(Ordering::SeqCst);
    *prune_state.fail_on_alloc.lock().unwrap() = Some(3);
    let err = pipe_p
        .generate_pixels(&req_small, Some(&prune_arc), "budget-cpu:0")
        .expect_err("injected OOM must fail the request");
    assert!(err.contains("Out of memory"), "got: {err}");
    // end_request() also prunes scratch buffers that the aborted request never reached.
    assert!(
        prune_state.live_buffers.load(Ordering::SeqCst) <= live_before_err,
        "failed request must not leak buffers (before: {live_before_err}, after: {})",
        prune_state.live_buffers.load(Ordering::SeqCst)
    );
    assert!(
        prune_state.used_bytes.load(Ordering::SeqCst) <= used_before_err,
        "failed request must not leak bytes (before: {used_before_err}, after: {})",
        prune_state.used_bytes.load(Ordering::SeqCst)
    );
    // Next request after the failed one succeeds cleanly and restores exact steady-state usage.
    pipe_p.generate_pixels(&req_small, Some(&prune_arc), "budget-cpu:0").unwrap();
    assert_eq!(prune_state.live_buffers.load(Ordering::SeqCst), live_before_err);
    assert_eq!(prune_state.used_bytes.load(Ordering::SeqCst), used_before_err);
    drop(pipe_p);
    assert_eq!(prune_state.used_bytes.load(Ordering::SeqCst), 0);

    // 4. ImageEngineCache replans cleanly when a later request needs more memory than the loaded plan.
    let (cache_be, cache_state) = BudgetBackend::new(64 << 20);
    let cache_arc: Arc<dyn Backend> = Arc::new(cache_be);
    let mut cache = super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), cache_arc)));
    // First request at 16x16 fits BF16 resident with plenty of headroom.
    let out1 = super::generate_with_cache_and_memory(&req_small, &mut cache, |_| {
        (Some(cache_state.free_bytes()), Some(64 << 20))
    })
    .unwrap();
    assert_eq!((out1.width, out1.height, out1.weight_quant.as_str()), (16, 16, "bf16"));
    // Second request at 32x32 with artificially tight remaining free memory triggers replan!
    let mut probe_calls = 0usize;
    let out2 = super::generate_with_cache_and_memory(&req_big, &mut cache, |_| {
        probe_calls += 1;
        if probe_calls == 1 {
            // Remaining free memory looks too small to grow in-place -> forces drop & replan.
            (Some(1024), Some(64 << 20))
        } else {
            (Some(cache_state.free_bytes()), Some(64 << 20))
        }
    })
    .unwrap();
    assert_eq!((out2.width, out2.height), (32, 32));
    assert!(probe_calls >= 2, "expected cache to drop and replan against freed memory");
    let plan2 = cache.loaded_plan().unwrap();
    assert_eq!((plan2.planned_width, plan2.planned_height), (32, 32));
    drop(cache);
    assert_eq!(cache_state.live_buffers.load(Ordering::SeqCst), 0);
    assert_eq!(cache_state.used_bytes.load(Ordering::SeqCst), 0);
}

#[test]
fn scratch_slot_reuses_and_replaces_without_overlap() {
    use super::ops::{BackendSession, DeviceState, DeviceTracker};
    use std::sync::Mutex;

    // Budget is strictly less than 4096 + 8192 = 12288, so if the old buffer were not
    // freed BEFORE allocating the larger replacement, the second scratch_buf would OOM.
    let (be, bstate) = BudgetBackend::new(8192);
    let be_arc: Arc<dyn Backend> = Arc::new(be);
    let mut ds = DeviceState::open(be_arc, "budget-cpu:0").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("budget-cpu:0"));

    {
        let mut s = BackendSession::new(&mut ds, &tracker);
        // 1. Allocate 1024 floats (4096 B) in slot "vae_a" and return it.
        let b1 = s.scratch_buf("vae_a", 1024).unwrap();
        assert_eq!(b1.size, 4096);
        assert_eq!(b1.capacity, 4096);
        s.return_scratch("vae_a", b1);
        assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 4096);
        assert_eq!(s.allocated_bytes(), 4096);

        // 2. Request smaller 256 floats (1024 B): reuses buffer, narrows logical size, keeps capacity.
        let b2 = s.scratch_buf("vae_a", 256).unwrap();
        assert_eq!(b2.size, 1024, "logical size must match requested elements");
        assert_eq!(b2.capacity, 4096, "capacity must remain preserved");
        assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 4096);
        s.return_scratch("vae_a", b2);
        assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 4096);

        // 3. Request larger 2048 floats (8192 B): must free 4096 B BEFORE allocating 8192 B.
        let b3 = s.scratch_buf("vae_a", 2048).unwrap();
        assert_eq!(b3.size, 8192);
        assert_eq!(b3.capacity, 8192);
        assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 8192);
        s.return_scratch("vae_a", b3);

        // 4. Multiple resolutions keep only 1 cached buffer per slot.
        let b4 = s.scratch_buf("vae_a", 512).unwrap();
        assert_eq!(b4.size, 2048);
        assert_eq!(b4.capacity, 8192);
        s.return_scratch("vae_a", b4);
        assert_eq!(s.allocated_bytes(), 8192);

        // 5. Release all scratch frees full capacity (restoring size = capacity before free_buffer).
        assert_eq!(s.release_all_scratch(), 1);
        assert_eq!(s.allocated_bytes(), 0);
        assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(bstate.live_buffers.load(Ordering::SeqCst), 0);
    }
    assert_eq!(ds.scratch_count(), 0);
    // Also verify Drop restores capacity when a narrowed view is put back and dropped.
    let mut s = BackendSession::new(&mut ds, &tracker);
    let b = s.scratch_buf("vae_t1", 1024).unwrap();
    s.return_scratch("vae_t1", b);
    let _narrow = s.scratch_buf("vae_t1", 128).unwrap();
    s.return_scratch("vae_t1", _narrow);
    drop(ds);
    assert_eq!(bstate.live_buffers.load(Ordering::SeqCst), 0);
    assert_eq!(bstate.used_bytes.load(Ordering::SeqCst), 0);
}

#[test]
fn estimate_vae_act_bytes_tracks_prev_c_at_upsampled_res() {
    let tmp = std::env::temp_dir().join(format!("fllm_vae_est_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(
        tmp.join("config.json"),
        r#"{"block_out_channels":[128,256,512,512],"mid_block_add_attention":true}"#,
    )
    .unwrap();
    let (h_lat, w_lat, vae_bytes) = super::estimate_vae_act_bytes(&tmp, 512, 512, None);
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!((h_lat, w_lat), (64, 64));
    // Stage 3 runs resnets[0] with prev_c=256 and out_c=128 at 512x512:
    // 3 * 256 MiB + 128 MiB = 896 MiB feature maps (+ <= 128 MiB im2col).
    let expected_maps = (3u64 * 256 + 128) * 512 * 512 * 4;
    assert!(vae_bytes >= expected_maps, "vae_bytes={vae_bytes} < expected_maps={expected_maps}");
    assert!(
        vae_bytes <= expected_maps + (128 << 20),
        "vae_bytes={vae_bytes} exceeds maps + 128 MiB im2col"
    );
}

/// Zero-RAM virtual accounting backend that tracks exact live bytes and per-stage high-water
/// marks without allocating gigabytes of host RAM, so real 512x512 and 1024x1024 Z-Image-Turbo
/// stage plans can be verified directly against `DeviceState`/`BackendSession` behavior.
struct AccountingBackend {
    inner: CpuBackend,
    next_id: AtomicU64,
    used_bytes: AtomicU64,
    stage_hwm: AtomicU64,
    global_hwm: AtomicU64,
}

impl AccountingBackend {
    fn new() -> Self {
        Self {
            inner: CpuBackend::new(),
            next_id: AtomicU64::new(1),
            used_bytes: AtomicU64::new(0),
            stage_hwm: AtomicU64::new(0),
            global_hwm: AtomicU64::new(0),
        }
    }

    fn reset_stage_hwm(&self) {
        self.stage_hwm.store(self.used_bytes.load(Ordering::SeqCst), Ordering::SeqCst);
    }

    fn add_bytes(&self, bytes: u64) {
        let cur = self.used_bytes.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.stage_hwm.fetch_max(cur, Ordering::SeqCst);
        self.global_hwm.fetch_max(cur, Ordering::SeqCst);
    }

    fn sub_bytes(&self, bytes: u64) {
        self.used_bytes.fetch_sub(bytes, Ordering::SeqCst);
    }
}

impl Backend for AccountingBackend {
    fn name(&self) -> &str {
        "accounting-cpu"
    }
    fn device_id(&self) -> usize {
        0
    }
    fn capabilities(&self) -> &BackendCapabilities {
        self.inner.capabilities()
    }
    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        self.inner.create_stream()
    }
    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.add_bytes(size as u64);
        Ok(DeviceBuffer::new(id, size, 0, Arc::new(())))
    }
    fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError> {
        assert_eq!(
            buffer.size, buffer.capacity,
            "DeviceState must restore size == capacity before Backend::free_buffer"
        );
        self.sub_bytes(buffer.capacity.max(buffer.size) as u64);
        Ok(())
    }
    fn upload_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        _quant_type: QuantType,
        _rows: usize,
        _cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        let b = raw_bytes.len() as u64 + bias.map_or(0, |x| (x.len() * 4) as u64);
        self.add_bytes(b);
        Ok(DeviceWeight {
            name: name.to_owned(),
            buffer: DeviceBuffer::new(
                self.next_id.fetch_add(1, Ordering::Relaxed),
                b as usize,
                0,
                Arc::new(()),
            ),
            quant_type: QuantType::F32,
            rows: 1,
            cols: 1,
            bias: None,
            scale: 1.0,
            perm: None,
        })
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

fn write_fake_safetensors(path: &Path, tensors: &[(&str, &[usize])]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape) in tensors {
        let elems: usize = shape.iter().product();
        let bytes = elems * 2;
        let end = offset + bytes;
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let h_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut file = Vec::with_capacity(8 + h_bytes.len());
    file.extend_from_slice(&(h_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&h_bytes);
    std::fs::write(path, file).unwrap();
}

#[test]
fn memory_stage_hwm_matches_plan_for_512_and_1024_all_quants() {
    use super::ops::{BackendSession, DeviceState, DeviceTracker};
    use std::sync::Mutex;

    // Build a minimal directory whose config.json and safetensors headers mirror Z-Image-Turbo
    // (Qwen3 text encoder, ZImage 3840-dim transformer, 4-stage [128, 256, 512, 512] VAE).
    let root = std::env::temp_dir().join(format!("fllm_hwm_plan_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for sub in ["text_encoder", "transformer", "vae"] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    let (te_h, te_inter, te_nh, te_nkv, te_hd) = (2560usize, 9728usize, 32usize, 8usize, 128usize);
    std::fs::write(
        root.join("text_encoder/config.json"),
        format!(
            r#"{{"hidden_size":{te_h},"intermediate_size":{te_inter},"num_attention_heads":{te_nh},"num_key_value_heads":{te_nkv},"head_dim":{te_hd}}}"#
        ),
    )
    .unwrap();
    write_fake_safetensors(
        &root.join("text_encoder/model.safetensors"),
        &[("model.layers.0.mlp.gate_proj.weight", &[te_inter, te_h])],
    );

    let (tr_dim, tr_ffn, patch) = (3840usize, 10240usize, 2usize);
    std::fs::write(
        root.join("transformer/config.json"),
        format!(r#"{{"dim":{tr_dim},"all_patch_size":[{patch}]}}"#),
    )
    .unwrap();
    write_fake_safetensors(
        &root.join("transformer/model.safetensors"),
        &[("layers.0.feed_forward.w1.weight", &[tr_ffn, tr_dim])],
    );

    let vae_channels = [128usize, 256, 512, 512];
    std::fs::write(
        root.join("vae/config.json"),
        r#"{"block_out_channels":[128,256,512,512],"mid_block_add_attention":true}"#,
    )
    .unwrap();
    write_fake_safetensors(
        &root.join("vae/model.safetensors"),
        &[("decoder.conv_in.weight", &[512, 16, 3, 3])],
    );

    let max_seq = 512usize;
    let ceil32 = |n: usize| n.div_ceil(32) * 32;

    for quant in [WeightQuant::BF16, WeightQuant::Q8_0, WeightQuant::Q4K] {
        let use_half = !matches!(quant, WeightQuant::F32 | WeightQuant::BF16);
        for (width, height) in [(512u32, 512u32), (1024u32, 1024u32)] {
            for offload in [false, true] {
                let acct = Arc::new(AccountingBackend::new());
                let be_arc: Arc<dyn Backend> = acct.clone();
                let mut ds = DeviceState::open(be_arc, "accounting-cpu:0").unwrap();
                let tracker = Mutex::new(DeviceTracker::new("accounting-cpu:0"));

                // Plan with an unbounded device budget first to read the per-stage numbers,
                // and verify against the real resident/offload stage peak formula.
                let plan = super::plan_image_memory(
                    &root,
                    Some(quant),
                    None,
                    None,
                    None,
                    width,
                    height,
                    max_seq,
                )
                .unwrap();
                let te_w = plan.text_encoder_bytes;
                let tr_w = plan.transformer_bytes;
                let vae_w = plan.vae_bytes;

                let mut s = BackendSession::new(&mut ds, &tracker);
                // --- Stage 1: text_encoder (Qwen3) ---
                acct.reset_stage_hwm();
                let mut te_w_buf = Some(s.alloc_buf((te_w as usize).div_ceil(4)).unwrap());
                let q_dim = te_nh * te_hd;
                let kv_dim = te_nkv * te_hd;
                let h_dev = s.alloc_buf(max_seq * te_h).unwrap();
                let mut borrowed = vec![
                    ("te_norm", s.scratch_buf("te_norm", max_seq * te_h).unwrap()),
                    ("te_q", s.scratch_buf("te_q", max_seq * q_dim).unwrap()),
                    ("te_k", s.scratch_buf("te_k", max_seq * kv_dim).unwrap()),
                    ("te_v", s.scratch_buf("te_v", max_seq * kv_dim).unwrap()),
                    ("te_attn", s.scratch_buf("te_attn", max_seq * q_dim).unwrap()),
                    ("te_proj", s.scratch_buf("te_proj", max_seq * te_h).unwrap()),
                    ("te_gate", s.scratch_buf("te_gate", max_seq * te_inter).unwrap()),
                    ("te_up", s.scratch_buf("te_up", max_seq * te_inter).unwrap()),
                    ("te_inter", s.scratch_buf("te_inter", max_seq * te_inter).unwrap()),
                    ("te_qn", s.scratch_buf("te_qn", max_seq * q_dim).unwrap()),
                    ("te_kn", s.scratch_buf("te_kn", max_seq * kv_dim).unwrap()),
                ];
                if use_half {
                    let hx = s.scratch_buf("half_range.x", max_seq * te_h.max(te_inter)).unwrap();
                    s.return_scratch("half_range.x", hx);
                }
                for (slot, buf) in borrowed.drain(..) {
                    s.return_scratch(slot, buf);
                }
                s.free_buf(h_dev);
                let te_hwm = acct.stage_hwm.load(Ordering::SeqCst);
                let _ = s.release_scratch_prefix("te_");
                let _ = s.release_scratch_prefix("half_range.");
                if offload {
                    if let Some(b) = te_w_buf.take() {
                        s.free_buf(b);
                    }
                }

                // --- Stage 2: transformer (ZImage) ---
                acct.reset_stage_hwm();
                let mut tr_w_buf = Some(s.alloc_buf((tr_w as usize).div_ceil(4)).unwrap());
                let h_lat = (height as usize) / 8;
                let w_lat = (width as usize) / 8;
                let x_len = ceil32((h_lat / patch) * (w_lat / patch));
                let cap_len = ceil32(max_seq);
                let u_len = x_len + cap_len;
                let cap_dev = s.alloc_buf(cap_len * tr_dim).unwrap();
                let tr_borrowed = vec![
                    ("tr_x", s.scratch_buf("tr_x", x_len * tr_dim).unwrap()),
                    ("tr_unified", s.scratch_buf("tr_unified", u_len * tr_dim).unwrap()),
                    ("tr_x_final", s.scratch_buf("tr_x_final", x_len * tr_dim).unwrap()),
                    ("tr_norm", s.scratch_buf("tr_norm", u_len * tr_dim).unwrap()),
                    ("tr_h", s.scratch_buf("tr_h", u_len * tr_dim).unwrap()),
                    ("tr_q", s.scratch_buf("tr_q", u_len * tr_dim).unwrap()),
                    ("tr_k", s.scratch_buf("tr_k", u_len * tr_dim).unwrap()),
                    ("tr_v", s.scratch_buf("tr_v", u_len * tr_dim).unwrap()),
                    ("tr_attn", s.scratch_buf("tr_attn", u_len * tr_dim).unwrap()),
                    ("tr_out", s.scratch_buf("tr_out", u_len * tr_dim).unwrap()),
                    ("tr_qn", s.scratch_buf("tr_qn", u_len * tr_dim).unwrap()),
                    ("tr_kn", s.scratch_buf("tr_kn", u_len * tr_dim).unwrap()),
                    ("tr_g1", s.scratch_buf("tr_g1", u_len * tr_ffn).unwrap()),
                    ("tr_g3", s.scratch_buf("tr_g3", u_len * tr_ffn).unwrap()),
                    ("tr_gated", s.scratch_buf("tr_gated", u_len * tr_ffn).unwrap()),
                ];
                if use_half {
                    let hx = s.scratch_buf("half_range.x", u_len * tr_ffn.max(tr_dim)).unwrap();
                    s.return_scratch("half_range.x", hx);
                }
                for (slot, buf) in tr_borrowed {
                    s.return_scratch(slot, buf);
                }
                s.free_buf(cap_dev);
                let tr_hwm = acct.stage_hwm.load(Ordering::SeqCst);
                let _ = s.release_scratch_prefix("tr_");
                let _ = s.release_scratch_prefix("half_range.");
                if offload {
                    if let Some(b) = tr_w_buf.take() {
                        s.free_buf(b);
                    }
                }

                // --- Stage 3: VAE (4 stages [128, 256, 512, 512], tiled to DEFAULT_TILE_SIZE=64) ---
                acct.reset_stage_hwm();
                let vae_w_buf = s.alloc_buf((vae_w as usize).div_ceil(4)).unwrap();
                let mut cur_h = super::vae::AutoencoderKl::tile_edge(h_lat, None);
                let mut cur_w = super::vae::AutoencoderKl::tile_edge(w_lat, None);
                let mut cur_slot = "vae_a";
                let next_slot = |c: &'static str| if c == "vae_a" { "vae_b" } else { "vae_a" };
                let mut x = s.scratch_buf(cur_slot, vae_channels[3] * cur_h * cur_w).unwrap();
                // MidAttention at latent resolution releases vae_q/vae_k/vae_v immediately after.
                {
                    let mid_e = vae_channels[3] * cur_h * cur_w;
                    let t1 = s.scratch_buf("vae_t1", mid_e).unwrap();
                    let t2 = s.scratch_buf("vae_t2", mid_e).unwrap();
                    let q = s.scratch_buf("vae_q", mid_e).unwrap();
                    let k = s.scratch_buf("vae_k", mid_e).unwrap();
                    let v = s.scratch_buf("vae_v", mid_e).unwrap();
                    s.return_scratch("vae_q", q);
                    s.return_scratch("vae_k", k);
                    s.return_scratch("vae_v", v);
                    s.return_scratch("vae_t1", t1);
                    s.return_scratch("vae_t2", t2);
                    let _ = s.release_scratch_prefix("vae_q");
                    let _ = s.release_scratch_prefix("vae_k");
                    let _ = s.release_scratch_prefix("vae_v");
                }
                let mut prev_c = vae_channels[3];
                for (i, &c) in vae_channels.iter().rev().enumerate() {
                    let hw = cur_h * cur_w;
                    // resnets[0]: prev_c -> c
                    let n1 = s.scratch_buf("vae_t1", prev_c * hw).unwrap();
                    let a1 = s.scratch_buf("vae_t2", prev_c * hw).unwrap();
                    s.return_scratch("vae_t1", n1);
                    let c1 = s.scratch_buf("vae_t1", c * hw).unwrap();
                    s.return_scratch("vae_t2", a1);
                    let n2 = s.scratch_buf("vae_t2", c * hw).unwrap();
                    s.return_scratch("vae_t1", c1);
                    let a2 = s.scratch_buf("vae_t1", c * hw).unwrap();
                    s.return_scratch("vae_t2", n2);
                    let ns = next_slot(cur_slot);
                    let c2 = s.scratch_buf(ns, c * hw).unwrap();
                    s.return_scratch("vae_t1", a2);
                    s.return_scratch(cur_slot, x);
                    cur_slot = ns;
                    x = c2;
                    if i + 1 < vae_channels.len() {
                        let ns = next_slot(cur_slot);
                        let up_buf = s.scratch_buf("vae_t1", c * 4 * hw).unwrap();
                        s.return_scratch(cur_slot, x);
                        cur_h *= 2;
                        cur_w *= 2;
                        let next_x = s.scratch_buf(ns, c * cur_h * cur_w).unwrap();
                        s.return_scratch("vae_t1", up_buf);
                        cur_slot = ns;
                        x = next_x;
                    }
                    prev_c = c;
                }
                s.return_scratch(cur_slot, x);
                let vae_hwm = acct.stage_hwm.load(Ordering::SeqCst);
                let _ = s.release_scratch_prefix("vae_");
                s.free_buf(vae_w_buf);
                if let Some(b) = te_w_buf.take() {
                    s.free_buf(b);
                }
                if let Some(b) = tr_w_buf.take() {
                    s.free_buf(b);
                }
                drop(ds);
                assert_eq!(acct.used_bytes.load(Ordering::SeqCst), 0);

                // Compare exact planned per-stage peak vs real recorded HWM.
                let (plan_te, plan_tr, plan_vae) = if !offload {
                    (
                        te_w + plan.text_encoder_act_bytes,
                        te_w + tr_w + plan.transformer_act_bytes,
                        te_w + tr_w + vae_w + plan.vae_act_bytes,
                    )
                } else {
                    (
                        te_w + plan.text_encoder_act_bytes,
                        tr_w + plan.transformer_act_bytes,
                        vae_w + plan.vae_act_bytes,
                    )
                };
                for (name, hwm, planned) in [
                    ("te", te_hwm, plan_te),
                    ("tr", tr_hwm, plan_tr),
                    ("vae", vae_hwm, plan_vae),
                ] {
                    assert!(
                        hwm <= planned,
                        "{quant:?} {width}x{height} offload={offload} stage={name}: hwm ({hwm}) > planned ({planned})"
                    );
                    assert!(
                        planned as f64 <= hwm as f64 * 1.25,
                        "{quant:?} {width}x{height} offload={offload} stage={name}: planned ({planned}) > 1.25 * hwm ({hwm}), ratio={:.3}",
                        planned as f64 / hwm as f64
                    );
                }

                // Single-file plan must infer the same encoder, transformer, and VAE activation
                // estimates from the header (never 0) and match the exact same HWM bounds.
                let sf_path = root.join("zimage_single.safetensors");
                if !sf_path.exists() {
                    write_fake_safetensors(
                        &sf_path,
                        &[
                            ("x_embedder.weight", &[tr_dim, 64]),
                            ("layers.0.feed_forward.w1.weight", &[tr_ffn, tr_dim]),
                        ],
                    );
                }
                let sf_shapes = vec![
                    ("x_embedder.weight".to_owned(), vec![tr_dim, 64]),
                    ("layers.0.feed_forward.w1.weight".to_owned(), vec![tr_ffn, tr_dim]),
                ];
                let sf_plan = super::plan_single_file_memory_from_header(
                    &sf_path,
                    super::formats::ImageFamily::ZImage,
                    &sf_shapes,
                    Some(quant),
                    None,
                    None,
                    width,
                    height,
                    max_seq,
                );
                assert!(sf_plan.text_encoder_act_bytes > 0, "single-file te act must be non-zero");
                assert!(sf_plan.transformer_act_bytes > 0, "single-file tr act must be non-zero");
                assert!(sf_plan.vae_act_bytes > 0, "single-file vae act must be non-zero");
                assert_eq!(sf_plan.text_encoder_act_bytes, plan.text_encoder_act_bytes);
                assert_eq!(sf_plan.transformer_act_bytes, plan.transformer_act_bytes);
                assert_eq!(sf_plan.vae_act_bytes, plan.vae_act_bytes);
                assert_eq!(sf_plan.activation_bytes, plan.activation_bytes);
                for (name, hwm, planned) in [
                    ("sf_te", te_hwm, te_w + sf_plan.text_encoder_act_bytes),
                    (
                        "sf_tr",
                        tr_hwm,
                        if offload { tr_w } else { te_w + tr_w } + sf_plan.transformer_act_bytes,
                    ),
                    (
                        "sf_vae",
                        vae_hwm,
                        if offload { vae_w } else { te_w + tr_w + vae_w } + sf_plan.vae_act_bytes,
                    ),
                ] {
                    assert!(
                        hwm <= planned,
                        "single-file {quant:?} {width}x{height} offload={offload} stage={name}: hwm ({hwm}) > planned ({planned})"
                    );
                    assert!(
                        planned as f64 <= hwm as f64 * 1.25,
                        "single-file {quant:?} {width}x{height} offload={offload} stage={name}: planned ({planned}) > 1.25 * hwm ({hwm}), ratio={:.3}",
                        planned as f64 / hwm as f64
                    );
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn oom_retry_steps_to_offload_and_never_changes_requested_quant() {
    let dir = fixture_dir();
    let req = ImageRequest {
        prompt: "red cat".into(),
        model: Some(dir.to_str().unwrap().to_owned()),
        quant: Some(WeightQuant::F32),
        width: 16,
        height: 16,
        steps: 2,
        cfg_scale: 0.0,
        max_sequence_length: 32,
        seed: Some(7),
        ..Default::default()
    };

    // Measure exact peaks for offloaded vs resident mode on the tiny fixture.
    let (off_probe, off_state) = BudgetBackend::new(64 << 20);
    let p_off = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
    p_off
        .generate_pixels(&req, Some(&(Arc::new(off_probe) as Arc<dyn Backend>)), "budget-cpu:0")
        .unwrap();
    let off_peak = off_state.peak_bytes.load(Ordering::Relaxed);
    drop(p_off);

    let (res_probe, res_state) = BudgetBackend::new(64 << 20);
    let p_res = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, false).unwrap();
    p_res
        .generate_pixels(&req, Some(&(Arc::new(res_probe) as Arc<dyn Backend>)), "budget-cpu:0")
        .unwrap();
    let res_peak = res_state.peak_bytes.load(Ordering::Relaxed);
    drop(p_res);

    let cap = off_peak + 1024;
    assert!(cap < res_peak, "cap {cap} must force OOM in resident mode ({res_peak})");

    // 1. Optimistic first probe picks resident F32 -> OOM -> frees all -> re-probes -> retries once
    // with offload=true and exact SAME quant=f32!
    let (be, state) = BudgetBackend::new(cap);
    let mut cache = super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), Arc::new(be))));
    let mut probes = 0usize;
    let out = super::generate_with_cache_and_memory(&req, &mut cache, |_| {
        probes += 1;
        if probes == 1 {
            (Some(64 << 20), Some(64 << 20))
        } else {
            assert_eq!(
                state.used_bytes.load(Ordering::SeqCst),
                0,
                "device memory must be freed before re-probing on OOM retry"
            );
            (Some(state.free_bytes()), Some(64 << 20))
        }
    })
    .expect("OOM retry with offload=true must succeed");
    assert_eq!(probes, 2, "expected exactly one re-probe on OOM retry");
    assert_eq!(out.weight_quant, "f32", "retry must never change requested quant");
    assert!(out.text_encoder_offloaded, "retry must step to offloaded mode");
    drop(cache);
    assert_eq!(state.used_bytes.load(Ordering::SeqCst), 0);

    // 2. When cap is strictly below even offloaded F32, return Err and NEVER downgrade quant.
    let (tiny_be, tiny_state) = BudgetBackend::new(off_peak / 2);
    let mut tiny_cache =
        super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), Arc::new(tiny_be))));
    let err = super::generate_with_cache_and_memory(&req, &mut tiny_cache, |_| {
        (Some(64 << 20), Some(64 << 20))
    })
    .expect_err("explicit F32 must fail rather than downgrade below budget");
    assert!(super::is_oom_error(&err), "expected OOM error, got: {err}");
    drop(tiny_cache);
    assert_eq!(tiny_state.used_bytes.load(Ordering::SeqCst), 0);
}

#[test]
fn is_oom_error_matches_whole_phrases_only() {
    for yes in [
        "CUDA out of memory",
        "HIP_ERROR_OUT_OF_MEMORY",
        "CUDA_ERROR_OUT_OF_MEMORY",
        "alloc(268435456): failed",
        "allocation failed for buffer",
        "backend OOM during step 2",
        "[oom]: device full",
    ] {
        assert!(super::is_oom_error(yes), "should match OOM: {yes:?}");
    }
    for no in [
        "/models/living-room/model.safetensors: missing",
        "/models/bloom-7b/config.json not found",
        "mushroom_lora.safetensors has bad header",
        "zoom level unsupported",
        "bedroom preset failed to parse",
    ] {
        assert!(!super::is_oom_error(no), "must NOT match OOM: {no:?}");
    }
}

/// (threshold, steps, reused passes, pixels with the cache, pixels without it) as diffusers computed them.
pub(super) fn step_cache_reference(dir: &Path) -> (f32, u32, u32, Vec<f32>, Vec<f32>) {
    let meta = read_json(&dir.join("refs/step_cache.json")).unwrap();
    let mut refs = load_ref_f32(&dir.join("refs/step_cache.safetensors"));
    (
        meta["threshold"].as_f64().unwrap() as f32,
        meta["steps"].as_u64().unwrap() as u32,
        meta["reused"].as_u64().unwrap() as u32,
        refs.remove("pixels").unwrap().1,
        refs.remove("pixels_full").unwrap().1,
    )
}

/// (request, backend, label) -> (pixels, fallbacks, reused passes)
pub(super) type PictureFn<'a> = &'a dyn Fn(&ImageRequest, Option<&Arc<dyn Backend>>, &str) -> (Vec<f32>, Vec<String>, u32);

/// Runs `run` with and without the cache on both paths and compares pictures and reused passes with diffusers.
pub(super) fn check_step_cache(dir: &Path, base: &ImageRequest, run: PictureFn<'_>) {
    let (threshold, steps, reused, expected, full) = step_cache_reference(dir);
    let off = ImageRequest { steps, step_cache: None, ..base.clone() };
    let on = ImageRequest { step_cache: Some(threshold), ..off.clone() };
    let clamp = |px: &[f32]| px.iter().map(|v| v.clamp(-1.0, 1.0)).collect::<Vec<f32>>();
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    for (backend, label) in [(None, "cpu"), (Some(&backend), "backend-cpu-test")] {
        // the cached request runs twice: nothing of the first run may be left for the second one
        for (req, want, passes) in [(&on, &expected, reused), (&on, &expected, reused), (&off, &full, 0)] {
            let (px, fallbacks, got) = run(req, backend, label);
            assert!(fallbacks.is_empty(), "{label}: {fallbacks:?}");
            assert_eq!(got, passes, "{label}: reused passes, threshold {:?}", req.step_cache);
            let err = max_abs_diff(&clamp(&px), want);
            assert!(err < 1e-4, "{label}: threshold {:?} differs from diffusers by {err}", req.step_cache);
        }
    }
    assert!(max_abs_diff(&expected, &full) > 1e-3, "the reference must show the effect of the cache");
}

fn z_image_reference_request() -> ImageRequest {
    let dir = fixture_dir();
    let meta = read_json(&dir.join("refs/meta.json")).unwrap();
    let mut refs = load_ref_f32(&dir.join("refs/pipeline.safetensors"));
    ImageRequest {
        prompt: meta["prompt"].as_str().unwrap().to_owned(),
        width: meta["width"].as_u64().unwrap() as u32,
        height: meta["height"].as_u64().unwrap() as u32,
        max_sequence_length: meta["max_sequence_length"].as_u64().unwrap() as usize,
        initial_latents: Some(refs.remove("initial_latents").unwrap().1),
        ..Default::default()
    }
}

#[test]
fn step_cache_matches_first_block_cache_of_diffusers() {
    let dir = fixture_dir();
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    check_step_cache(&dir, &z_image_reference_request(), &|req, backend, label| {
        let (_, _, px, _, fallbacks, stages) = pipe.generate_pixels_detailed(req, backend, label).unwrap();
        (px, fallbacks, stages.steps_reused)
    });
}

#[test]
fn step_cache_keeps_a_state_per_guidance_branch() {
    let pipe = ZImagePipeline::load(&fixture_dir(), WeightQuant::F32).unwrap();
    let req = ImageRequest {
        negative_prompt: "a quite different and longer text".into(),
        cfg_scale: 3.0,
        steps: 12,
        ..z_image_reference_request()
    };
    let run = |step_cache, backend: Option<&Arc<dyn Backend>>, label| {
        let req = ImageRequest { step_cache, ..req.clone() };
        let (_, _, px, _, _, stages) = pipe.generate_pixels_detailed(&req, backend, label).unwrap();
        (px, stages.steps_reused)
    };
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let (full, _) = run(None, None, "cpu");
    // a threshold that nothing meets changes no bit and reuses nothing
    let (px, reused) = run(Some(1e-9), None, "cpu");
    assert_eq!((max_abs_diff(&px, &full), reused), (0.0, 0));
    let (host, host_reused) = run(Some(0.9), None, "cpu");
    let (dev, dev_reused) = run(Some(0.9), Some(&backend), "backend-cpu-test");
    assert!(host_reused > 0 && host_reused < 24, "{host_reused}");
    assert_eq!(host_reused, dev_reused);
    let err = max_abs_diff(&host, &dev);
    assert!(err < 1e-4, "device path differs from the host path by {err}");
}

#[test]
fn step_cache_without_memory_is_dropped_before_anything_else() {
    let off = ImageRequest {
        model: Some(fixture_dir().to_str().unwrap().to_owned()),
        quant: Some(WeightQuant::F32),
        steps: 6,
        ..z_image_reference_request()
    };
    let on = ImageRequest { step_cache: Some(1.0), ..off.clone() };
    let run = |req: &ImageRequest, cap: u64| {
        let (backend, state) = BudgetBackend::new(cap);
        let mut cache = super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), Arc::new(backend))));
        let out = super::generate_with_cache_and_memory(req, &mut cache, |_| (Some(64 << 20), Some(64 << 20))).unwrap();
        assert!(!out.text_encoder_offloaded, "the cache goes first, not the text encoder");
        drop(cache);
        assert_eq!(state.used_bytes.load(Ordering::SeqCst), 0, "every buffer is freed");
        (out.png_bytes, out.steps_reused, state.peak_bytes.load(Ordering::Relaxed))
    };
    let (full, _, peak) = run(&off, 64 << 20);
    let (cached, reused, _) = run(&on, 64 << 20);
    assert!(reused > 0 && cached != full);
    let (picture, reused, _) = run(&on, peak);
    assert!(picture == full && reused == 0, "reused {reused}");
}

#[test]
fn step_cache_threshold_is_checked_and_its_buffers_are_planned() {
    let req = ImageRequest { prompt: "x".into(), model: Some("/nonexistent".into()), ..Default::default() };
    for bad in [0.0, -0.1, 1.5, f32::NAN, f32::INFINITY] {
        let req = ImageRequest { step_cache: Some(bad), ..req.clone() };
        let err = super::generate_with_cache(&req, &mut super::ImageEngineCache::new(None)).unwrap_err();
        assert!(err.contains("step_cache"), "{bad}: {err}");
    }
    assert_eq!(super::step_cache::reserve_bytes(&req), 0);
    let on = ImageRequest { step_cache: Some(0.1), max_sequence_length: 512, ..req };
    let one = super::step_cache::reserve_bytes(&on);
    assert!(one >= 3 * 4 * (64 * 64 + 512) * 3840, "{one}");
    assert_eq!(super::step_cache::reserve_bytes(&ImageRequest { cfg_scale: 4.0, ..on }), 2 * one);
}

/// A device that runs full in any allocation of a request keeps nothing of it: later requests get the same memory and picture.
#[test]
fn an_allocation_that_fails_anywhere_leaves_no_buffer_behind() {
    let dir = fixture_dir();
    let req = ImageRequest { steps: 2, step_cache: Some(0.5), ..z_image_reference_request() };
    let (backend, state) = BudgetBackend::new(64 << 20);
    let backend: Arc<dyn Backend> = Arc::new(backend);
    let pipe = ZImagePipeline::load(&dir, WeightQuant::F32).unwrap();
    let picture = |req: &ImageRequest| pipe.generate_pixels(req, Some(&backend), "budget-cpu:0");
    let (_, _, want, _) = picture(&req).unwrap();
    let held = state.used_bytes.load(Ordering::SeqCst);
    let peak = state.peak_bytes.load(Ordering::Relaxed);
    let mut failures = 0;
    for part in 0..40 {
        state.cap_bytes.store(held + (peak - held) * part / 40, Ordering::SeqCst);
        if let Err(e) = picture(&req) {
            assert!(super::is_oom_error(&e), "{e}");
            failures += 1;
            let left = state.used_bytes.load(Ordering::SeqCst);
            assert!(left <= held, "limit {part}/40: {left} bytes left, {held} before");
        }
        state.cap_bytes.store(64 << 20, Ordering::SeqCst);
        let (_, _, px, _) = picture(&req).unwrap();
        assert_eq!(max_abs_diff(&px, &want), 0.0);
        assert_eq!(state.used_bytes.load(Ordering::SeqCst), held);
    }
    assert!(failures > 10, "{failures}");
    drop(pipe);
    assert_eq!(state.used_bytes.load(Ordering::SeqCst), 0);
}

/// The transformer and the VAE stay on the device, the text encoder goes through layer by layer: same picture, less memory than with everything on the
/// device, and the next prompt uploads nothing but text encoder weights.
#[test]
fn an_image_model_that_stays_on_the_device_draws_the_same_picture_and_is_uploaded_once() {
    type Open = fn(&Path, bool) -> Box<dyn super::ImagePipeline>;
    let z: Open = |dir, offload| Box::new(ZImagePipeline::load_with_offload(dir, WeightQuant::F32, offload).unwrap());
    let flux: Open = |dir, offload| Box::new(super::flux::FluxPipeline::load_with_offload(dir, WeightQuant::F32, offload).unwrap());
    let testdata = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata");
    for (name, open, cfg_scale) in [("z_image_tiny", z, 0.0), ("z_image_tiny", z, 3.0), ("flux_tiny_dev", flux, 3.5)] {
        let dir = testdata.join(name);
        let req = |prompt: &str| ImageRequest {
            prompt: prompt.into(),
            negative_prompt: "blurry".into(),
            width: 16,
            height: 16,
            steps: 2,
            cfg_scale,
            max_sequence_length: 32,
            seed: Some(5),
            ..Default::default()
        };
        // (peak memory, pictures, weight uploads per picture)
        let run = |offload: bool, keep: bool| {
            let pipe = open(&dir, offload);
            pipe.set_keep_image_model(keep);
            let (be, state) = BudgetBackend::new(1 << 30);
            let backend: Arc<dyn Backend> = Arc::new(be);
            let pictures: Vec<Vec<u8>> = ["red cat", "blue dog", "red cat"]
                .iter()
                .map(|p| {
                    let out = pipe.generate(&req(p), Some(&backend), "budget-cpu:0").unwrap();
                    assert!(out.cpu_fallbacks.is_empty(), "{:?}", out.cpu_fallbacks);
                    out.png_bytes
                })
                .collect();
            let held = pipe.device_bytes_held();
            drop(pipe);
            assert_eq!(state.live_buffers.load(Ordering::SeqCst), 0);
            (state.peak_bytes.load(Ordering::SeqCst), held, pictures)
        };
        let (all_peak, all_held, all) = run(false, false);
        let (keep_peak, keep_held, keep) = run(true, true);
        let (stage_peak, stage_held, stage) = run(true, false);
        assert!(all == keep && all == stage, "{name}: the pictures differ");
        assert!(all[0] != all[1] && all[0] == all[2], "{name}: the prompt has no effect");
        assert!(stage_peak < all_peak && keep_peak < all_peak, "{name}: peaks {stage_peak} {keep_peak} {all_peak}");
        assert!(stage_held < keep_held && keep_held < all_held, "{name}: held {stage_held} {keep_held} {all_held}");

        let pipe = open(&dir, true);
        pipe.set_keep_image_model(true);
        let (fake, counts) = CountingBackend::new();
        let backend: Arc<dyn Backend> = Arc::new(fake);
        let uploads = |prompt: &str| {
            let before = counts.upload_weight.load(Ordering::SeqCst);
            pipe.generate(&req(prompt), Some(&backend), "counting-cpu:0").unwrap();
            counts.upload_weight.load(Ordering::SeqCst) - before
        };
        let first = uploads("red cat");
        let second = uploads("blue dog");
        assert!(0 < second && second < first, "{name}: {second} of {first}");
        assert_eq!(uploads("red cat"), 0, "{name}: a known prompt uploads no weight");
    }
}

#[test]
fn the_plan_keeps_the_image_model_only_when_the_passing_encoder_fits_beside_it() {
    const GIB: u64 = 1 << 30;
    // FLUX.1 Q4_K with T5-XXL in 16 bit
    let plan = super::MemoryPlan {
        quant: WeightQuant::BF16,
        text_encoder_bytes: GIB / 4,
        text_encoder_2_bytes: 9 * GIB,
        transformer_bytes: 6 * GIB,
        vae_bytes: GIB / 2,
        text_encoder_act_bytes: 0,
        text_encoder_2_act_bytes: GIB / 8,
        transformer_act_bytes: GIB,
        vae_act_bytes: 3 * GIB,
        activation_bytes: 3 * GIB,
        total_host_bytes: 16 * GIB,
        peak_device_bytes: 0,
        offload_text_encoder: true,
        keep_image_model: false,
        vae_tile_size: None,
        planned_width: 1024,
        planned_height: 1024,
        planned_max_seq: 256,
    };
    let stage = super::MemoryPlan { peak_device_bytes: plan.stage_peak(), ..plan };
    assert_eq!(stage.peak_device_bytes, 9 * GIB + GIB / 8);
    let need = 6 * GIB + GIB / 2 + 3 * GIB;
    let kept = stage.keep_if_it_fits(Some(need));
    assert!(kept.keep_image_model);
    assert_eq!(kept.peak_device_bytes, need);
    let tight = stage.keep_if_it_fits(Some(need - 1));
    assert!(!tight.keep_image_model);
    assert_eq!(tight.peak_device_bytes, stage.peak_device_bytes);
    // a larger picture replans from the kept plan
    assert!(!kept.keep_if_it_fits(Some(need - 1)).keep_image_model);
    // a model that is on the device as a whole has nothing to keep, and without a device there is no budget
    assert!(!super::MemoryPlan { offload_text_encoder: false, ..stage }.keep_if_it_fits(Some(100 * GIB)).keep_image_model);
    assert!(!stage.keep_if_it_fits(None).keep_image_model);
}

#[test]
fn a_picture_is_refused_only_when_the_strictest_plan_does_not_fit_the_free_memory() {
    let dir = fixture_dir();
    let plan = |free: Option<u64>| super::plan_image_memory(&dir, Some(WeightQuant::F32), free, None, None, 16, 16, 32);
    let all = plan(None).unwrap();
    let least = super::MemoryPlan { offload_text_encoder: true, ..all }.stage_peak();
    let free = |share: f64| Some((least as f64 / share) as u64 + 8);
    assert!(plan(free(0.90)).unwrap().offload_text_encoder);
    let tight = plan(free(0.95)).unwrap();
    assert!(tight.offload_text_encoder && !tight.keep_image_model);
    assert!(plan(free(1.0)).unwrap_err().contains("exceeding device budget"));
}

/// The planner, the pipeline and the retry together: the image model stays while it fits, a LoRA takes its place, and a card that is fuller than planned
/// ends in the plan that releases every stage.
#[test]
fn a_request_keeps_the_image_model_as_long_as_the_budget_allows() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/flux_tiny_dev");
    let req = |prompt: &str| ImageRequest {
        prompt: prompt.into(),
        model: Some(dir.to_str().unwrap().to_owned()),
        quant: Some(WeightQuant::F32),
        width: 16,
        height: 16,
        steps: 1,
        cfg_scale: 3.5,
        max_sequence_length: 16,
        seed: Some(7),
        ..Default::default()
    };
    let free = super::plan_image_memory(&dir, Some(WeightQuant::F32), None, None, None, 16, 16, 16).unwrap();
    let stage = super::MemoryPlan { offload_text_encoder: true, ..free };
    let kept = stage.keep_if_it_fits(Some(u64::MAX));
    let resident = free.total_host_bytes + free.activation_bytes;
    assert!(stage.stage_peak() < kept.peak_device_bytes && kept.peak_device_bytes < resident);
    let budget = |peak: u64| (peak as f64 / 0.9) as u64 + 16;

    for (planned, card, keeps) in [
        (budget(kept.peak_device_bytes), 1 << 30, true),
        (budget(stage.stage_peak()), 1 << 30, false),
    ] {
        let (be, state) = BudgetBackend::new(card);
        let mut cache = super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), Arc::new(be))));
        for prompt in ["red cat", "blue dog"] {
            let out = super::generate_with_cache_and_memory(&req(prompt), &mut cache, |_| (Some(planned), None)).unwrap();
            assert!(out.text_encoder_offloaded);
        }
        let plan = cache.loaded_plan().unwrap();
        assert_eq!((plan.offload_text_encoder, plan.keep_image_model), (true, keeps));
        drop(cache);
        assert_eq!(state.live_buffers.load(Ordering::SeqCst), 0);
    }

    // the card is as full as the strict plan needs it, although the planner was told more
    let strict = {
        let (be, state) = BudgetBackend::new(1 << 30);
        let pipe = super::flux::FluxPipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(be);
        for prompt in ["red cat", "blue dog"] {
            pipe.generate_pixels(&req(prompt), Some(&backend), "budget-cpu:0").unwrap();
        }
        state.peak_bytes.load(Ordering::SeqCst)
    };
    let (be, _state) = BudgetBackend::new(strict);
    let mut cache = super::ImageEngineCache::new(Some(("budget-cpu:0".to_owned(), Arc::new(be))));
    for prompt in ["red cat", "blue dog"] {
        super::generate_with_cache_and_memory(&req(prompt), &mut cache, |_| (Some(budget(kept.peak_device_bytes)), None)).unwrap();
    }
    let plan = cache.loaded_plan().unwrap();
    assert_eq!((plan.offload_text_encoder, plan.keep_image_model, plan.vae_tile_size), (true, false, None));
}
