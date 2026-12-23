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

    // 1 denoising step
    counts.reset_transfers();
    let mut r1 = base_req.clone();
    r1.steps = 1;
    let _ = pipe
        .generate_pixels(&r1, Some(&backend), "counting-cpu:0")
        .unwrap();
    let up1 = counts.uploads.load(Ordering::Relaxed);
    let dl1 = counts.downloads.load(Ordering::Relaxed);

    // 4 denoising steps
    counts.reset_transfers();
    let mut r4 = base_req;
    r4.steps = 4;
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

    // 2. With offload_text_encoder=true, transformer host copy is released while text_encoder stays in host RAM.
    let p_off = ZImagePipeline::load_with_offload(&dir, WeightQuant::F32, true).unwrap();
    let (fake2, counts2) = CountingBackend::new();
    let backend2: Arc<dyn Backend> = Arc::new(fake2);
    let _ = p_off.generate_pixels(&req, Some(&backend2), "counting-cpu:0").unwrap();
    assert!(p_off.transformer.is_host_released());
    assert!(
        !p_off.text_encoder.is_host_released(),
        "offloaded text_encoder must retain host weights so it can re-upload on the next prompt"
    );
    let _ = p_off.generate_pixels(&req, Some(&backend2), "counting-cpu:0").unwrap();
    drop(p_off);
    assert_eq!(counts2.live_buffers.load(Ordering::Relaxed), 0);
}

