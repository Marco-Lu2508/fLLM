use std::collections::BTreeMap;
use crate::image_gen::loader::read_json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use fllm_checkpoint::safetensors;

use crate::backend::cpu::CpuBackend;
use crate::backend::{
    AttentionParams, Backend, BackendCapabilities, BackendError, DeviceBuffer, DeviceKvCache,
    DeviceWeight, QuantType, RopeParams, SamplingParams, Stream,
};
use crate::image_gen::loader::tensor_to_f32;
use crate::image_gen::ops::{BackendSession, DeviceState, DeviceTracker};
use crate::image_gen::t5_encoder::T5Encoder;
use crate::image_gen::WeightQuant;

use super::scheduler::{UniPcConfig, UniPcScheduler};
use super::wan_tokenizer::WanTokenizer;
use super::wan_transformer::{compute_wan_rope_3d, WanTransformer, WanTransformerConfig};
use super::wan_vae::WanVae;
use super::{generate_video_with_cache, quant_for, VideoEngineCache, VideoRequest};
use super::{missing_video_model_error, VideoPipeline, WanPipeline};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/wan21_tiny")
}

fn load_ref_f32() -> BTreeMap<String, Vec<f32>> {
    let path = fixture_dir().join("reference/reference.safetensors");
    let list = safetensors::read_file(&path).expect("read reference.safetensors");
    let mut out = BTreeMap::new();
    for t in list {
        if t.dtype == "F32" || t.dtype == "F16" || t.dtype == "BF16" {
            let vals = tensor_to_f32(&t).expect("tensor_to_f32");
            out.insert(t.name, vals);
        }
    }
    out
}

fn load_ref_i32(name: &str) -> Vec<i32> {
    let path = fixture_dir().join("reference/reference.safetensors");
    let list = safetensors::read_file(&path).expect("read reference.safetensors");
    let t = list.into_iter().find(|t| t.name == name).expect(name);
    t.payload
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

fn load_ref_i64(name: &str) -> Vec<i64> {
    let path = fixture_dir().join("reference/reference.safetensors");
    let list = safetensors::read_file(&path).expect("read reference.safetensors");
    let t = list.into_iter().find(|t| t.name == name).expect(name);
    t.payload
        .as_slice()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect()
}

fn max_rel_err(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "length mismatch: {} vs {}", got.len(), want.len());
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let ae = (g - w).abs();
        let re = ae / w.abs().max(1e-2);
        if ae > max_abs {
            max_abs = ae;
        }
        if re > max_rel {
            max_rel = re;
        }
    }
    (max_abs, max_rel)
}

#[test]
fn wan_umt5_matches_diffusers_fixture() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let ids: Vec<u32> = load_ref_i32("umt5_input_ids").iter().map(|&x| x as u32).collect();
    let mask: Vec<bool> = load_ref_i32("umt5_attention_mask").iter().map(|&x| x != 0).collect();

    let te = T5Encoder::load(&dir.join("text_encoder"), WeightQuant::F32).expect("load UMT5");
    assert!(te.is_umt5(), "fixture text_encoder must be detected as UMT5");
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let mut state = DeviceState::open(backend, "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let got = {
        let mut session = BackendSession::new(&mut state, &tracker);
        te.encode_masked_with_session(&ids, &mask, Some(&mut session))
            .expect("UMT5 encode")
    };
    let (ae, re) = max_rel_err(&got, &refs["umt5_hidden_wan"]);
    assert!(re <= 1e-4, "UMT5 mismatch: max_abs={ae:.3e} max_rel={re:.3e}");
}

#[test]
fn wan_scheduler_matches_diffusers_fixture() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let cfg = UniPcConfig::from_dir(&dir.join("scheduler")).expect("scheduler config");
    let mut sch = UniPcScheduler::new(cfg);
    sch.set_timesteps(4).expect("set_timesteps");

    let (ae_s, re_s) = max_rel_err(&sch.sigmas, &refs["sched_sigmas"]);
    assert!(re_s <= 1e-4, "sigmas mismatch: max_abs={ae_s:.3e} max_rel={re_s:.3e}");
    assert_eq!(sch.timesteps, load_ref_i64("sched_timesteps"), "timesteps mismatch");

    let mut sample = refs["sched_latents_init"].clone();
    let n = sample.len();
    let model_outs = &refs["sched_model_outs"];
    let want_outs = &refs["sched_step_outs"];
    for i in 0..4 {
        sample = sch.step(&model_outs[i * n..(i + 1) * n], &sample).expect("step");
        let (ae, re) = max_rel_err(&sample, &want_outs[i * n..(i + 1) * n]);
        assert!(re <= 1e-4, "scheduler step {i} mismatch: max_abs={ae:.3e} max_rel={re:.3e}");
    }
}

#[test]
fn wan_rope_3d_matches_diffusers_fixture() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let tr = WanTransformer::load(&dir, WeightQuant::F32, "test.tr").expect("load transformer");
    let rope = compute_wan_rope_3d(&tr.config, 3, 4, 4).expect("rope");
    let hd = tr.config.attention_head_dim;
    let half = hd / 2;
    let mut cos_full = Vec::with_capacity(rope.tokens * hd);
    let mut sin_full = Vec::with_capacity(rope.tokens * hd);
    for t in 0..rope.tokens {
        for i in 0..half {
            let c = rope.cos_half[t * half + i];
            let s = rope.sin_half[t * half + i];
            cos_full.extend_from_slice(&[c, c]);
            sin_full.extend_from_slice(&[s, s]);
        }
    }
    let (ae_c, re_c) = max_rel_err(&cos_full, &refs["tr_rot_cos"]);
    let (ae_s, re_s) = max_rel_err(&sin_full, &refs["tr_rot_sin"]);
    assert!(re_c <= 1e-5, "rot_cos mismatch: max_abs={ae_c:.3e} max_rel={re_c:.3e}");
    assert!(re_s <= 1e-5, "rot_sin mismatch: max_abs={ae_s:.3e} max_rel={re_s:.3e}");
}

#[test]
fn wan_transformer_step_matches_diffusers_fixture() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let tr = WanTransformer::load(&dir, WeightQuant::F32, "test.tr").expect("load transformer");
    let ts = load_ref_i64("tr_timestep")[0] as f32;
    let lat = &refs["tr_latents"];
    let enc = &refs["tr_enc_hidden"];
    let want = &refs["tr_out"];

    let cpu_out = tr.forward_cpu(lat, 3, 4, 4, ts, enc, 6).expect("forward_cpu");
    let (ae, re) = max_rel_err(&cpu_out, want);
    assert!(
        ae <= 1e-5 || re <= 1e-4,
        "transformer CPU mismatch: max_abs={ae:.3e} max_rel={re:.3e}"
    );

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let mut state = DeviceState::open(backend, "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let rope = compute_wan_rope_3d(&tr.config, 3, 4, 4).unwrap();
    let dev_out = {
        let mut session = BackendSession::new(&mut state, &tracker);
        let ckv = tr.cache_cross_kv_dev(&mut session, enc, 6).expect("cache kv");
        let o = tr
            .forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &ckv, None)
            .expect("forward_dev");
        ckv.release(&mut session);
        o
    };
    let (ae_d, re_d) = max_rel_err(&dev_out, want);
    assert!(
        ae_d <= 1e-5 || re_d <= 1e-4,
        "transformer dev mismatch: max_abs={ae_d:.3e} max_rel={re_d:.3e}"
    );
}

#[test]
fn wan_vae_decode_multichunk_matches_diffusers_fixture() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let vae = WanVae::load_decoder(&dir).expect("load VAE");
    let z = &refs["vae_latents_norm"];
    let want = &refs["vae_decoded"];

    let cpu_out = vae.decode_cpu(z, 3, 4, 4, false);
    let (ae, re) = max_rel_err(&cpu_out, want);
    assert!(re <= 1e-4, "VAE CPU mismatch: max_abs={ae:.3e} max_rel={re:.3e}");

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let mut state = DeviceState::open(backend, "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let dev_out = {
        let mut session = BackendSession::new(&mut state, &tracker);
        vae.decode_dev(&mut session, z, 3, 4, 4, false).expect("decode_dev").0
    };
    let (ae_d, re_d) = max_rel_err(&dev_out, want);
    assert!(re_d <= 1e-4, "VAE dev mismatch: max_abs={ae_d:.3e} max_rel={re_d:.3e}");
}

#[test]
fn wan_full_pipeline_matches_diffusers_fixture() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let pos_ids: Vec<u32> = load_ref_i32("full_pos_ids").iter().map(|&x| x as u32).collect();
    let neg_ids: Vec<u32> = load_ref_i32("full_neg_ids").iter().map(|&x| x as u32).collect();
    let init = &refs["full_latents_init"];

    let pipe = WanPipeline::load_dir(&dir, WeightQuant::F32).expect("load WanPipeline");
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let mut state = DeviceState::open(backend, "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let plan = pipe.plan_memory(8, 8, 5, None);
    let cancel = AtomicBool::new(false);
    let mut steps_seen = Vec::new();
    let (lat_final, video, _timings) = pipe
        .generate_raw_with_ids(
            &pos_ids,
            &neg_ids,
            init,
            3,
            4,
            4,
            2,
            3.5,
            &plan,
            &mut state,
            &tracker,
            &cancel,
            &mut |p| steps_seen.push((p.stage, p.step)),
        )
        .expect("generate_raw_with_ids");
    assert!(steps_seen.contains(&("denoise", 1)));
    assert!(steps_seen.contains(&("denoise", 2)));

    let (ae_l, re_l) = max_rel_err(&lat_final, &refs["full_latents_final"]);
    assert!(re_l <= 1e-4, "full latents mismatch: max_abs={ae_l:.3e} max_rel={re_l:.3e}");
    let (ae_v, re_v) = max_rel_err(&video, &refs["full_video"]);
    assert!(re_v <= 1e-4, "full video mismatch: max_abs={ae_v:.3e} max_rel={re_v:.3e}");
}

#[derive(Default)]
struct Counters {
    uploads: AtomicUsize,
    upload_sizes: Mutex<Vec<usize>>,
    downloads: AtomicUsize,
    weight_uploads: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
    live_buffers: AtomicUsize,
}

impl Counters {
    fn reset_io(&self) {
        self.uploads.store(0, Ordering::Relaxed);
        self.upload_sizes.lock().unwrap().clear();
        self.downloads.store(0, Ordering::Relaxed);
        self.weight_uploads.store(0, Ordering::Relaxed);
    }
    fn add_live(&self, bytes: usize) {
        let cur = self.live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.live_buffers.fetch_add(1, Ordering::Relaxed);
        let mut prev = self.peak_bytes.load(Ordering::Relaxed);
        while cur > prev {
            match self
                .peak_bytes
                .compare_exchange_weak(prev, cur, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(p) => prev = p,
            }
        }
    }
    fn sub_live(&self, bytes: usize) {
        self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
        self.live_buffers.fetch_sub(1, Ordering::Relaxed);
    }
}

struct CountingBackend {
    inner: CpuBackend,
    c: Arc<Counters>,
}

struct CountingStream {
    inner: Box<dyn Stream>,
    c: Arc<Counters>,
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
    fn shares_host_memory(&self) -> bool {
        false
    }
    fn allocate_buffer(&self, bytes: usize) -> Result<DeviceBuffer, BackendError> {
        let b = self.inner.allocate_buffer(bytes)?;
        self.c.add_live(b.capacity.max(b.size));
        Ok(b)
    }
    fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError> {
        self.c.sub_live(buffer.capacity.max(buffer.size));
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
        self.c.weight_uploads.fetch_add(1, Ordering::Relaxed);
        let w = self.inner.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)?;
        self.c.add_live(w.buffer.capacity.max(w.buffer.size));
        if let Some(ref b) = w.bias {
            self.c.add_live(b.capacity.max(b.size));
        }
        Ok(w)
    }
    fn allocate_kv_cache(
        &self,
        num_layers: usize,
        num_blocks: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        kv_kind: i32,
    ) -> Result<DeviceKvCache, BackendError> {
        self.inner.allocate_kv_cache(num_layers, num_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)
    }
    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        Ok(Box::new(CountingStream {
            inner: self.inner.create_stream()?,
            c: Arc::clone(&self.c),
        }))
    }
}

impl Stream for CountingStream {
    fn upload(&mut self, dst: &mut DeviceBuffer, data: &[u8]) -> Result<(), BackendError> {
        self.c.uploads.fetch_add(1, Ordering::Relaxed);
        self.c.upload_sizes.lock().unwrap().push(data.len());
        self.inner.upload(dst, data)
    }
    fn download(&mut self, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError> {
        self.c.downloads.fetch_add(1, Ordering::Relaxed);
        self.inner.download(dst, src)
    }
    fn copy_buffer(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        self.inner.copy_buffer(dst, src)
    }
    fn copy_range(&mut self, dst: &mut DeviceBuffer, doff: usize, src: &DeviceBuffer, soff: usize, len: usize) -> Result<(), BackendError> {
        self.inner.copy_range(dst, doff, src, soff, len)
    }
    fn zero_buffer(&mut self, buf: &mut DeviceBuffer) -> Result<(), BackendError> {
        self.inner.zero_buffer(buf)
    }
    fn synchronize(&mut self) -> Result<(), BackendError> {
        self.inner.synchronize()
    }
    fn embedding_lookup(&mut self, out: &mut DeviceBuffer, ids: &[i64], table: &DeviceWeight) -> Result<(), BackendError> {
        self.inner.embedding_lookup(out, ids, table)
    }
    fn rms_norm(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, w: &DeviceBuffer, eps: f32) -> Result<(), BackendError> {
        self.inner.rms_norm(out, x, w, eps)
    }
    fn layer_norm(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, w: &DeviceBuffer, b: Option<&DeviceBuffer>, eps: f32) -> Result<(), BackendError> {
        self.inner.layer_norm(out, x, w, b, eps)
    }
    fn rope(&mut self, q: &mut DeviceBuffer, k: &mut DeviceBuffer, pos: &[usize], p: &RopeParams) -> Result<(), BackendError> {
        self.inner.rope(q, k, pos, p)
    }
    fn quantized_linear(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, w: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        self.inner.quantized_linear(out, x, w, bias)
    }
    fn swiglu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer) -> Result<(), BackendError> {
        self.inner.swiglu(out, gate, up)
    }
    fn geglu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer) -> Result<(), BackendError> {
        self.inner.geglu(out, gate, up)
    }
    fn activation(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, mode: i32) -> Result<(), BackendError> {
        self.inner.activation(out, x, mode)
    }
    fn supports_arch_ops(&self) -> bool {
        self.inner.supports_arch_ops()
    }
    fn residual_add(&mut self, x: &mut DeviceBuffer, branch: &DeviceBuffer, scale: f32) -> Result<(), BackendError> {
        self.inner.residual_add(x, branch, scale)
    }
    fn adaln_modulate(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, scale: &DeviceBuffer, rows: usize, dim: usize) -> Result<(), BackendError> {
        self.inner.adaln_modulate(out, x, scale, rows, dim)
    }
    fn row_add_broadcast(&mut self, x: &mut DeviceBuffer, bias: &DeviceBuffer, rows: usize, dim: usize) -> Result<(), BackendError> {
        self.inner.row_add_broadcast(x, bias, rows, dim)
    }
    fn row_gate_residual(&mut self, x: &mut DeviceBuffer, branch: &DeviceBuffer, gate: &DeviceBuffer, rows: usize, dim: usize) -> Result<(), BackendError> {
        self.inner.row_gate_residual(x, branch, gate, rows, dim)
    }
    fn attn_encoder(&mut self, out: &mut DeviceBuffer, q: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, cu: &[i32], b: usize, total: usize, h: usize, kh: usize, d: usize, sc: f32, win: Option<usize>, glob: Option<&[i32]>) -> Result<(), BackendError> {
        self.inner.attn_encoder(out, q, k, v, cu, b, total, h, kh, d, sc, win, glob)
    }
    fn attn_bias(&mut self, out: &mut DeviceBuffer, q: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, bias: &DeviceBuffer, seq: usize, h: usize, kh: usize, d: usize, sc: f32) -> Result<(), BackendError> {
        self.inner.attn_bias(out, q, k, v, bias, seq, h, kh, d, sc)
    }
    fn wan_rope_3d(&mut self, x: &mut DeviceBuffer, cos_t: &DeviceBuffer, sin_t: &DeviceBuffer, tok: usize, h: usize, d: usize) -> Result<(), BackendError> {
        self.inner.wan_rope_3d(x, cos_t, sin_t, tok, h, d)
    }
    fn wan_attn_cross(&mut self, out: &mut DeviceBuffer, q: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, ql: usize, kl: usize, h: usize, kh: usize, d: usize, sc: f32) -> Result<(), BackendError> {
        self.inner.wan_attn_cross(out, q, k, v, ql, kl, h, kh, d, sc)
    }
    fn wan_rms_norm_channel(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, g: &DeviceBuffer, c: usize, s: usize, eps: f32) -> Result<(), BackendError> {
        self.inner.wan_rms_norm_channel(out, x, g, c, s, eps)
    }
    fn wan_modulate_token(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, sc: &DeviceBuffer, sh: &DeviceBuffer, n: usize) -> Result<(), BackendError> {
        self.inner.wan_modulate_token(out, x, sc, sh, n)
    }
    fn wan_gate_residual_token(&mut self, x: &mut DeviceBuffer, b: &DeviceBuffer, g: &DeviceBuffer, n: usize) -> Result<(), BackendError> {
        self.inner.wan_gate_residual_token(x, b, g, n)
    }
    fn wan_conv2d_s2_pad0101(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, w: &DeviceBuffer, b: Option<&DeviceBuffer>, ci: usize, h: usize, ww: usize, co: usize) -> Result<(), BackendError> {
        self.inner.wan_conv2d_s2_pad0101(out, x, w, b, ci, h, ww, co)
    }
    fn wan_dup_up_3d(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, ic: usize, oc: usize, h: usize, w: usize, ft: usize, fs: usize, df: usize) -> Result<(), BackendError> {
        self.inner.wan_dup_up_3d(out, x, ic, oc, h, w, ft, fs, df)
    }
    fn wan_avg_down_3d(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, ic: usize, oc: usize, t: usize, h: usize, w: usize, ft: usize, fs: usize) -> Result<(), BackendError> {
        self.inner.wan_avg_down_3d(out, x, ic, oc, t, h, w, ft, fs)
    }
    fn conv2d_nchw(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, w: &DeviceBuffer, b: &DeviceBuffer, ci: usize, h: usize, ww: usize, co: usize, kh: usize, kw: usize, pad: usize) -> Result<(), BackendError> {
        self.inner.conv2d_nchw(out, x, w, b, ci, h, ww, co, kh, kw, pad)
    }
    fn upsample_nearest_2x(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, c: usize, h: usize, w: usize) -> Result<(), BackendError> {
        self.inner.upsample_nearest_2x(out, x, c, h, w)
    }
    fn transpose_2d(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, rows: usize, cols: usize) -> Result<(), BackendError> {
        self.inner.transpose_2d(out, x, rows, cols)
    }
    fn relative_l1(&mut self, a: &DeviceBuffer, b: &DeviceBuffer, elems: usize) -> Result<f32, BackendError> {
        self.inner.relative_l1(a, b, elems)
    }
    fn norm_then(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, w: Option<&DeviceBuffer>, then: crate::backend::NormThen<'_>, rows: usize, dim: usize, eps: f32) -> Result<bool, BackendError> {
        self.inner.norm_then(out, x, w, then, rows, dim, eps)
    }
    fn attention_paged(&mut self, o: &mut DeviceBuffer, q: &DeviceBuffer, kv: &DeviceKvCache, bt: &[i64], l: &[i64], li: usize, p: &AttentionParams) -> Result<(), BackendError> {
        self.inner.attention_paged(o, q, kv, bt, l, li, p)
    }
    fn kv_cache_write(&mut self, kv: &DeviceKvCache, li: usize, s: &[usize], k: &DeviceBuffer, v: &DeviceBuffer) -> Result<(), BackendError> {
        self.inner.kv_cache_write(kv, li, s, k, v)
    }
    fn moe_route(&mut self, w: &mut DeviceBuffer, idx: &mut DeviceBuffer, l: &DeviceBuffer, e: usize, k: usize) -> Result<(), BackendError> {
        self.inner.moe_route(w, idx, l, e, k)
    }
    fn moe_expert_gemm(&mut self, o: &mut DeviceBuffer, x: &DeviceBuffer, ew: &[DeviceWeight], idx: &DeviceBuffer, wb: &DeviceBuffer, k: usize) -> Result<(), BackendError> {
        self.inner.moe_expert_gemm(o, x, ew, idx, wb, k)
    }
    fn sampling_logits(&mut self, ids: &mut [u32], l: &DeviceBuffer, p: &SamplingParams) -> Result<(), BackendError> {
        self.inner.sampling_logits(ids, l, p)
    }
}

#[test]
fn wan_counting_backend_constant_transfers_offload_and_no_leaks() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let tr = WanTransformer::load(&dir, WeightQuant::F32, "cnt.tr").expect("load tr");
    let rope = compute_wan_rope_3d(&tr.config, 3, 4, 4).unwrap();
    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));
    {
        let mut session = BackendSession::new(&mut state, &tracker);
        let ckv = tr.cache_cross_kv_dev(&mut session, &refs["tr_enc_hidden"], 6).unwrap();
        let _ = tr
            .forward_dev_with_cached_kv(&mut session, &refs["tr_latents"], 3, 4, 4, 500.0, &rope, &ckv, None)
            .unwrap();
        c.reset_io();
        let _ = tr
            .forward_dev_with_cached_kv(&mut session, &refs["tr_latents"], 3, 4, 4, 250.0, &rope, &ckv, None)
            .unwrap();
        let fbs = tracker.lock().unwrap().cpu_fallbacks.clone();
        assert!(fbs.is_empty(), "unexpected CPU fallbacks: {fbs:?}");
        assert_eq!(c.weight_uploads.load(Ordering::Relaxed), 0, "second step must upload 0 weights");
        let sizes = c.upload_sizes.lock().unwrap().clone();
        assert_eq!(
            c.uploads.load(Ordering::Relaxed),
            2,
            "expected constant 2 uploads per step (latents + packed mod), sizes={sizes:?} fallbacks={fbs:?}"
        );
        assert_eq!(c.downloads.load(Ordering::Relaxed), 1, "constant 1 download per step");
        ckv.release(&mut session);
        session.release_prefix("cnt.tr");
    }
    state.end_request();
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0, "every device buffer must be freed");
    assert_eq!(c.live_bytes.load(Ordering::Relaxed), 0, "zero leaked bytes at end");
}

#[test]
fn wan_counting_backend_offload_and_cancel() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let pos_ids: Vec<u32> = load_ref_i32("full_pos_ids").iter().map(|&x| x as u32).collect();
    let neg_ids: Vec<u32> = load_ref_i32("full_neg_ids").iter().map(|&x| x as u32).collect();
    let pipe = WanPipeline::load_dir(&dir, WeightQuant::F32).expect("load WanPipeline");
    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));

    let plan = pipe.plan_memory(8, 8, 5, Some(1));
    assert!(plan.offload_text_encoder);
    assert!(plan.offload_transformer);

    let cancel = AtomicBool::new(false);
    let _ = pipe
        .generate_raw_with_ids(
            &pos_ids,
            &neg_ids,
            &refs["full_latents_init"],
            3,
            4,
            4,
            2,
            3.5,
            &plan,
            &mut state,
            &tracker,
            &cancel,
            &mut |_| {},
        )
        .expect("offloaded run");
    assert_eq!(state.cached_weight_count(), 0, "offload must free all component weights");
    assert_eq!(state.scratch_count(), 0, "end_request frees unused scratch");

    let pre_cancel = AtomicBool::new(true);
    let err = pipe
        .generate_raw_with_ids(
            &pos_ids,
            &neg_ids,
            &refs["full_latents_init"],
            3,
            4,
            4,
            2,
            3.5,
            &plan,
            &mut state,
            &tracker,
            &pre_cancel,
            &mut |_| {},
        )
        .unwrap_err();
    assert!(err.contains("cancelled"), "unexpected cancel err: {err}");
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn wan_negative_errors_and_weight_mutation() {
    let err = missing_video_model_error(Some("/nonexistent/wan"));
    assert!(err.contains("/nonexistent/wan") && err.contains("no built-in placeholder"));
    assert!(WanPipeline::load_dir(Path::new("/nonexistent/wan"), WeightQuant::F32).is_err());

    let src = fixture_dir();
    let tmp = std::env::temp_dir().join(format!("fllm_wan_mut_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    fn copy_dir(a: &Path, b: &Path) {
        std::fs::create_dir_all(b).unwrap();
        for e in std::fs::read_dir(a).unwrap() {
            let e = e.unwrap();
            let dst = b.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                copy_dir(&e.path(), &dst);
            } else {
                std::fs::copy(e.path(), dst).unwrap();
            }
        }
    }
    copy_dir(&src, &tmp);

    let refs = load_ref_f32();
    let pos_ids: Vec<u32> = load_ref_i32("full_pos_ids").iter().map(|&x| x as u32).collect();
    let neg_ids: Vec<u32> = load_ref_i32("full_neg_ids").iter().map(|&x| x as u32).collect();
    let run_once = |d: &Path| -> Vec<f32> {
        let pipe = WanPipeline::load_dir(d, WeightQuant::F32).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let mut state = DeviceState::open(backend, "cpu").unwrap();
        let tracker = Mutex::new(DeviceTracker::new("cpu"));
        let plan = pipe.plan_memory(8, 8, 5, None);
        let cancel = AtomicBool::new(false);
        pipe.generate_raw_with_ids(
            &pos_ids, &neg_ids, &refs["full_latents_init"], 3, 4, 4, 2, 3.5, &plan, &mut state, &tracker, &cancel, &mut |_| {},
        )
        .unwrap()
        .1
    };
    let baseline = run_once(&tmp);

    for rel in [
        "text_encoder/model.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ] {
        let p = tmp.join(rel);
        let orig = std::fs::read(&p).unwrap();
        let hdr_len = u64::from_le_bytes(orig[0..8].try_into().unwrap()) as usize;
        let data_off = 8 + hdr_len;
        let mut mod_bytes = orig.clone();
        let v = f32::from_le_bytes(mod_bytes[data_off..data_off + 4].try_into().unwrap());
        let nv = v + 0.25;
        mod_bytes[data_off..data_off + 4].copy_from_slice(&nv.to_le_bytes());
        std::fs::write(&p, &mod_bytes).unwrap();
        let mutated = run_once(&tmp);
        std::fs::write(&p, &orig).unwrap();
        let diff: f32 = baseline
            .iter()
            .zip(mutated.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff > 1e-5, "mutating {rel} did not change output (max diff={diff})");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn wan_tokenizer_loads_fixture() {
    let tok = WanTokenizer::load(&fixture_dir().join("tokenizer")).expect("load WanTokenizer");
    let (ids, mask) = tok.encode("hello   world", 6).expect("encode");
    assert_eq!(ids.len(), 6);
    assert_eq!(mask.len(), 6);
    assert!(ids.contains(&tok.eos_id));
}

#[test]
fn weights_are_as_exact_as_the_memory_allows() {
    let cfg = |heads, layers, channels, ffn_dim| WanTransformerConfig {
        num_attention_heads: heads,
        attention_head_dim: 128,
        num_layers: layers,
        in_channels: channels,
        out_channels: channels,
        ffn_dim,
        ..WanTransformerConfig::load(&fixture_dir().join("transformer")).unwrap()
    };
    let (small, large) = (cfg(12, 30, 16, 8960), cfg(40, 40, 16, 13824));
    let req = |width, height, num_frames| VideoRequest { width, height, num_frames, ..tiny_request() };
    let gib = |n: u64| Some(n << 30);
    for (cfg, r, free, want) in [
        (&small, req(832, 480, 81), gib(14), WeightQuant::BF16),
        (&small, req(832, 480, 81), gib(7), WeightQuant::Q8_0),
        (&small, req(832, 480, 81), gib(4), WeightQuant::Q4K),
        (&large, req(832, 480, 17), gib(14), WeightQuant::Q4K),
        (&large, req(832, 480, 17), gib(23), WeightQuant::Q8_0),
        (&large, req(832, 480, 17), gib(47), WeightQuant::BF16),
        (&large, req(832, 480, 17), None, WeightQuant::BF16),
    ] {
        assert_eq!(quant_for(cfg, &r, free), want, "{} frames, {free:?}", r.num_frames);
    }
}

fn tiny_request() -> VideoRequest {
    VideoRequest {
        model: None,
        model_low_noise: None,
        prompt: "a fox".into(),
        negative_prompt: String::new(),
        width: 16,
        height: 16,
        num_frames: 5,
        fps: 8,
        steps: 1,
        guidance_scale: 1.0,
        seed: Some(1),
        quant: None,
        response_format: "apng".into(),
        max_sequence_length: 8,
        image: None,
        step_cache: None,
        loras: Vec::new(),
    }
}

#[test]
fn a_file_of_another_model_fails_before_anything_is_fetched() {
    let file = std::env::temp_dir().join(format!("fllm_not_wan_{}.safetensors", std::process::id()));
    write_test_safetensors(&file, &[("lm_head.weight".to_owned(), "F32".to_owned(), vec![1], vec![0; 4])]);
    let run = |req: &VideoRequest| {
        let mut cache = VideoEngineCache::from_runtime_backend(Some(Arc::new(CpuBackend::new())));
        generate_video_with_cache(&mut cache, req, &AtomicBool::new(false), &mut |_| {}).unwrap_err()
    };
    let mut req = VideoRequest { model: Some(file.display().to_string()), ..tiny_request() };
    let err = run(&req);
    assert!(err.contains("lm_head.weight"), "{err}");
    req.model = Some(fixture_dir().display().to_string());
    req.model_low_noise = Some(file.display().to_string());
    let err = run(&req);
    assert!(err.contains("model_low_noise"), "{err}");
    let _ = std::fs::remove_file(&file);
}

/// Every stage of a published Wan 2.1 model on a GPU against `scripts/generate_wan_real_refs.py`: `FLLM_WAN_DIR` is the model, `FLLM_WAN_REF` the reference.
/// Prints the relative error of each stage; the limits only catch a wrong computation, not a rounding.
#[test]
#[ignore = "needs a published Wan model, its reference and a GPU"]
fn wan_real_model_stages() {
    let var = |k: &str| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k}")));
    let refs: BTreeMap<String, (Vec<usize>, Vec<f32>)> = safetensors::read_file(&var("FLLM_WAN_REF"))
        .expect("reference")
        .into_iter()
        .map(|t| (t.name.clone(), (t.shape.iter().map(|&d| d as usize).collect(), tensor_to_f32(&t).unwrap())))
        .collect();
    let quant = std::env::var("FLLM_WAN_QUANT").map_or(WeightQuant::BF16, |q| WeightQuant::parse(Some(&q)).unwrap());
    let device = std::env::var("FLLM_WAN_DEVICE").unwrap_or_else(|_| "cuda".to_owned());
    let pipe = WanPipeline::load_dir(&var("FLLM_WAN_DIR"), quant).expect("load");
    let (label, backend) = crate::image_gen::ImageEngineCache::from_runtime_backend(None).resolve_backend(Some(&device)).unwrap().expect("device");
    let mut state = DeviceState::open(backend, &label).unwrap();
    let tracker = Mutex::new(DeviceTracker::new(&label));
    let mut s = BackendSession::new(&mut state, &tracker);
    let mut bad = Vec::new();
    let mut check = |stage: &str, got: &[f32], limit: f64| {
        let want = &refs[stage].1;
        assert_eq!(got.len(), want.len(), "{stage}");
        let sum = |f: &dyn Fn(usize) -> f64| (0..want.len()).map(f).sum::<f64>();
        let err = (sum(&|i| f64::from(got[i] - want[i]).powi(2)) / sum(&|i| f64::from(want[i]).powi(2))).sqrt();
        println!("{stage:10} relative error {err:.2e}");
        if err > limit {
            bad.push(format!("{stage}: {err:.2e} > {limit:.0e}"));
        }
    };

    s.set_pass_through(true);
    for (name, text) in [
        ("pos_emb", "A red fox runs through a snowy forest, golden hour, cinematic"),
        ("neg_emb", "Bright tones, overexposed, static, blurred details, subtitles, worst quality, low quality"),
    ] {
        let (ids, mask) = pipe.tokenizer.encode(text, 512).unwrap();
        let emb = pipe.text_encoder.encode_masked_with_session(&ids, &mask, Some(&mut s)).unwrap();
        check(name, &emb, 0.05);
    }
    s.release_prefix("text_encoder_2.");

    // The later stages start from the reference, so that every error belongs to one stage.
    let (shape, start) = &refs["start"];
    let (t, h, w) = (shape[1], shape[2], shape[3]);
    let rope = compute_wan_rope_3d(&pipe.transformer.config, t, h, w).unwrap();
    for (name, emb) in [("eps_pos", "pos_emb"), ("eps_neg", "neg_emb")] {
        let kv = pipe.transformer.cache_cross_kv_dev(&mut s, &refs[emb].1, 512).unwrap();
        let eps = pipe.transformer.forward_dev_with_cached_kv(&mut s, start, t, h, w, refs["t"].1[0], &rope, &kv, None).unwrap();
        kv.release(&mut s);
        check(name, &eps, 0.05);
    }
    let video = pipe.vae.decode_dev(&mut s, &refs["final"].1, t, h, w, false).unwrap().0;
    check("video", &video, 0.05);
    println!("CPU fallbacks: {:?}", tracker.lock().unwrap().cpu_fallbacks);
    assert!(bad.is_empty(), "{bad:?}");
}

/// The tokenizer of the published models against the ids of `transformers`: `FLLM_WAN_TOKENIZER` is its folder, with `ids.json` (`[[text, ids], ..]`) beside it.
#[test]
#[ignore = "needs the tokenizer of a published Wan model"]
fn wan_real_tokenizer_matches_transformers() {
    let dir = PathBuf::from(std::env::var("FLLM_WAN_TOKENIZER").expect("FLLM_WAN_TOKENIZER"));
    let tok = WanTokenizer::load(&dir).expect("load WanTokenizer");
    let cases = read_json(&dir.with_file_name("ids.json")).expect("ids.json");
    for case in cases.as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let want: Vec<u32> = case[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let (ids, _) = tok.encode(text, 512).expect("encode");
        assert_eq!(&ids[..want.len()], &want[..], "{text}");
        assert!(ids[want.len()..].iter().all(|&i| i == tok.pad_id), "{text}");
    }
}

fn wan22_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/wan22_tiny")
}

fn load_ref_f32_from(dir: &Path) -> BTreeMap<String, Vec<f32>> {
    let path = dir.join("reference/reference.safetensors");
    let list = safetensors::read_file(&path).expect("read reference.safetensors");
    let mut out = BTreeMap::new();
    for t in list {
        if t.dtype == "F32" || t.dtype == "F16" || t.dtype == "BF16" {
            let vals = tensor_to_f32(&t).expect("tensor_to_f32");
            out.insert(t.name, vals);
        }
    }
    out
}

#[test]
fn wan22_vae_encode_and_residual_decode_match_diffusers_fixture() {
    let dir = wan22_fixture_dir();
    let refs = load_ref_f32_from(&dir);

    let enc = super::wan_vae::WanVaeEncoder::load(&dir).expect("load Wan2.2 VAE encoder");
    assert!(enc.config.is_residual);
    assert_eq!(enc.config.patch_size, Some(2));
    let (mean, norm) = enc.encode_cpu(&refs["img_in"], 1, 16, 16);
    let (ae_m, re_m) = max_rel_err(&mean, &refs["enc_mean"]);
    assert!(ae_m <= 1e-5 || re_m <= 1e-4, "Wan2.2 VAE enc_mean mismatch: abs={ae_m:.3e} rel={re_m:.3e}");
    let (ae_n, re_n) = max_rel_err(&norm, &refs["enc_norm"]);
    assert!(ae_n <= 1e-5 || re_n <= 1e-4, "Wan2.2 VAE enc_norm mismatch: abs={ae_n:.3e} rel={re_n:.3e}");

    let dec = WanVae::load_decoder(&dir).expect("load Wan2.2 VAE decoder");
    let cpu_out = dec.decode_cpu(&refs["z_norm"], 3, 2, 2, false);
    let want = &refs["vae_decoded"];
    for t in 0..5 {
        let mut ma = 0.0f32;
        for c in 0..3 {
            for s in 0..256 {
                let idx = (c * 5 + t) * 256 + s;
                ma = ma.max((cpu_out[idx] - want[idx]).abs());
            }
        }
        eprintln!("wan22 dec frame {t}: max_abs={ma:.3e}");
    }
    let (ae_d, re_d) = max_rel_err(&cpu_out, want);
    assert!(ae_d <= 1e-5 || re_d <= 1e-4, "Wan2.2 VAE decode CPU mismatch: abs={ae_d:.3e} rel={re_d:.3e}");

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let mut state = DeviceState::open(backend, "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let dev_out = {
        let mut session = BackendSession::new(&mut state, &tracker);
        dec.decode_dev(&mut session, &refs["z_norm"], 3, 2, 2, false).expect("decode_dev").0
    };
    let (ae_dd, re_dd) = max_rel_err(&dev_out, &refs["vae_decoded"]);
    assert!(ae_dd <= 1e-5 || re_dd <= 1e-4, "Wan2.2 VAE decode dev mismatch: abs={ae_dd:.3e} rel={re_dd:.3e}");
}

#[test]
fn wan22_transformer_expand_timesteps_matches_diffusers_fixture() {
    let dir = wan22_fixture_dir();
    let refs = load_ref_f32_from(&dir);
    let tr = WanTransformer::load(&dir, WeightQuant::F32, "w22.tr").expect("load Wan2.2 tr");
    let lat = &refs["tr_latents"];
    let enc = &refs["tr_enc_hidden"];
    let ts_tok = &refs["tr_timestep_tok"];
    let want = &refs["tr_out"];

    let cpu_out = tr.forward_cpu_expanded(lat, 3, 4, 4, ts_tok, enc, 6).expect("forward_cpu_expanded");
    let (ae, re) = max_rel_err(&cpu_out, want);
    assert!(ae <= 1e-5 || re <= 1e-4, "Wan2.2 tr CPU mismatch: abs={ae:.3e} rel={re:.3e}");

    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));
    let rope = compute_wan_rope_3d(&tr.config, 3, 4, 4).unwrap();
    let dev_out = {
        let mut session = BackendSession::new(&mut state, &tracker);
        let ckv = tr.cache_cross_kv_dev(&mut session, enc, 6).unwrap();
        let _ = tr.forward_dev_expanded_with_cached_kv(&mut session, lat, 3, 4, 4, ts_tok, &rope, &ckv, None).unwrap();
        c.reset_io();
        let o = tr.forward_dev_expanded_with_cached_kv(&mut session, lat, 3, 4, 4, ts_tok, &rope, &ckv, None).unwrap();
        let fbs = tracker.lock().unwrap().cpu_fallbacks.clone();
        assert!(fbs.is_empty(), "unexpected Wan2.2 CPU fallbacks: {fbs:?}");
        assert_eq!(c.weight_uploads.load(Ordering::Relaxed), 0);
        assert_eq!(c.uploads.load(Ordering::Relaxed), 2);
        assert_eq!(c.downloads.load(Ordering::Relaxed), 1);
        ckv.release(&mut session);
        session.release_prefix("w22.tr");
        o
    };
    let (ae_d, re_d) = max_rel_err(&dev_out, want);
    assert!(ae_d <= 1e-5 || re_d <= 1e-4, "Wan2.2 tr dev mismatch: abs={ae_d:.3e} rel={re_d:.3e}");
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

fn diffusers_key_to_comfy(k: &str) -> String {
    match k {
        "patch_embedding.weight" | "patch_embedding.bias" => k.to_owned(),
        "condition_embedder.text_embedder.linear_1.weight" => "text_embedding.0.weight".to_owned(),
        "condition_embedder.text_embedder.linear_1.bias" => "text_embedding.0.bias".to_owned(),
        "condition_embedder.text_embedder.linear_2.weight" => "text_embedding.2.weight".to_owned(),
        "condition_embedder.text_embedder.linear_2.bias" => "text_embedding.2.bias".to_owned(),
        "condition_embedder.time_embedder.linear_1.weight" => "time_embedding.0.weight".to_owned(),
        "condition_embedder.time_embedder.linear_1.bias" => "time_embedding.0.bias".to_owned(),
        "condition_embedder.time_embedder.linear_2.weight" => "time_embedding.2.weight".to_owned(),
        "condition_embedder.time_embedder.linear_2.bias" => "time_embedding.2.bias".to_owned(),
        "condition_embedder.time_proj.weight" => "time_projection.1.weight".to_owned(),
        "condition_embedder.time_proj.bias" => "time_projection.1.bias".to_owned(),
        "proj_out.weight" => "head.head.weight".to_owned(),
        "proj_out.bias" => "head.head.bias".to_owned(),
        "scale_shift_table" => "head.modulation".to_owned(),
        _ if k.starts_with("blocks.") => {
            let rest = k.strip_prefix("blocks.").unwrap();
            let (idx, tail) = rest.split_once('.').unwrap();
            let mapped = match tail {
                "scale_shift_table" => "modulation",
                "norm2.weight" => "norm3.weight",
                "norm2.bias" => "norm3.bias",
                "attn1.to_q.weight" => "self_attn.q.weight",
                "attn1.to_q.bias" => "self_attn.q.bias",
                "attn1.to_k.weight" => "self_attn.k.weight",
                "attn1.to_k.bias" => "self_attn.k.bias",
                "attn1.to_v.weight" => "self_attn.v.weight",
                "attn1.to_v.bias" => "self_attn.v.bias",
                "attn1.to_out.0.weight" => "self_attn.o.weight",
                "attn1.to_out.0.bias" => "self_attn.o.bias",
                "attn1.norm_q.weight" => "self_attn.norm_q.weight",
                "attn1.norm_k.weight" => "self_attn.norm_k.weight",
                "attn2.to_q.weight" => "cross_attn.q.weight",
                "attn2.to_q.bias" => "cross_attn.q.bias",
                "attn2.to_k.weight" => "cross_attn.k.weight",
                "attn2.to_k.bias" => "cross_attn.k.bias",
                "attn2.to_v.weight" => "cross_attn.v.weight",
                "attn2.to_v.bias" => "cross_attn.v.bias",
                "attn2.to_out.0.weight" => "cross_attn.o.weight",
                "attn2.to_out.0.bias" => "cross_attn.o.bias",
                "attn2.norm_q.weight" => "cross_attn.norm_q.weight",
                "attn2.norm_k.weight" => "cross_attn.norm_k.weight",
                "ffn.net.0.proj.weight" => "ffn.0.weight",
                "ffn.net.0.proj.bias" => "ffn.0.bias",
                "ffn.net.2.weight" => "ffn.2.weight",
                "ffn.net.2.bias" => "ffn.2.bias",
                other => panic!("unexpected diffusers key tail: {other}"),
            };
            format!("blocks.{idx}.{mapped}")
        }
        other => panic!("unexpected diffusers key: {other}"),
    }
}

fn write_test_safetensors(path: &Path, tensors: &[(String, String, Vec<u64>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len() as u64;
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
        );
        data.extend_from_slice(bytes);
        offset = end;
    }
    let hdr_bytes = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

fn write_test_gguf(path: &Path, arch: &str, tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    let put_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    put_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut hdr, arch);
    let mut rel = 0u64;
    for (name, py_shape, tid, raw) in tensors {
        put_str(&mut hdr, name);
        hdr.extend_from_slice(&(py_shape.len() as u32).to_le_bytes());
        for &d in py_shape.iter().rev() {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&tid.to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
        rel = (rel.checked_add(raw.len() as u64).unwrap() + 31) & !31;
    }
    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    let mut out = hdr;
    for (_, _, _, raw) in tensors {
        out.extend_from_slice(raw);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn wan_single_file_comfy_safetensors_and_gguf_match_diffusers_and_reject_bad_keys() {
    use crate::video_gen::wan_formats::{detect_wan_family, load_wan_transformer_file, WanModelFamily};
    use std::collections::BTreeMap;

    // 1. Verify family detection on real production shapes (independent of file name).
    let make_shapes = |in_ch: usize, dim: usize, layers: usize| {
        let mut m = BTreeMap::new();
        m.insert("patch_embedding.weight".to_owned(), vec![dim, in_ch, 1, 2, 2]);
        m.insert("proj_out.weight".to_owned(), vec![in_ch * 4, dim]);
        m.insert("blocks.0.ffn.net.0.proj.weight".to_owned(), vec![dim * 4, dim]);
        m.insert("condition_embedder.text_embedder.linear_1.weight".to_owned(), vec![dim, 4096]);
        m.insert("condition_embedder.time_embedder.linear_1.weight".to_owned(), vec![dim, 256]);
        for i in 0..layers {
            m.insert(format!("blocks.{i}.attn1.to_q.weight"), vec![dim, dim]);
        }
        m
    };
    assert_eq!(detect_wan_family(&make_shapes(16, 1536, 30)).unwrap().0, WanModelFamily::Wan21_1_3B);
    assert_eq!(detect_wan_family(&make_shapes(16, 5120, 40)).unwrap().0, WanModelFamily::Wan14B);
    assert_eq!(detect_wan_family(&make_shapes(48, 3072, 30)).unwrap().0, WanModelFamily::Wan22Ti2v5B);

    // 2. Convert wan21_tiny transformer into ComfyUI safetensors (with model.diffusion_model. prefix)
    //    and GGUF v3 (city96/QuantStack/unsloth layout) under deliberately misleading file names.
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let st_src = dir.join("transformer").join("diffusion_pytorch_model.safetensors");
    let raw_bytes = std::fs::read(&st_src).expect("read wan21_tiny transformer");
    let hdr_len = u64::from_le_bytes(raw_bytes[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&raw_bytes[8..8 + hdr_len]).unwrap();
    let data_base = 8 + hdr_len;

    let mut comfy_tensors = Vec::new();
    let mut gguf_tensors = Vec::new();
    for (k, v) in hdr.as_object().unwrap() {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().unwrap().to_owned();
        let shape: Vec<u64> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        let offs = v["data_offsets"].as_array().unwrap();
        let s0 = data_base + offs[0].as_u64().unwrap() as usize;
        let s1 = data_base + offs[1].as_u64().unwrap() as usize;
        let bytes = raw_bytes[s0..s1].to_vec();
        let comfy_k = diffusers_key_to_comfy(k);
        comfy_tensors.push((format!("model.diffusion_model.{comfy_k}"), dtype, shape.clone(), bytes.clone()));
        gguf_tensors.push((comfy_k, shape, 0u32, bytes)); // 0 = GGML_TYPE_F32
    }

    let tmp_dir = std::env::temp_dir().join(format!("fllm_wan_fmt_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let comfy_path = tmp_dir.join("definitely_not_wan.safetensors");
    let gguf_path = tmp_dir.join("mystery_weights.gguf");
    write_test_safetensors(&comfy_path, &comfy_tensors);
    write_test_gguf(&gguf_path, "wan", &gguf_tensors);

    let lat = &refs["tr_latents"];
    let enc = &refs["tr_enc_hidden"];
    let ts = load_ref_i64("tr_timestep")[0] as f32;
    let want = &refs["tr_out"];

    let (_fam_st, tr_st) = load_wan_transformer_file(&comfy_path, WeightQuant::F32, "st.tr").expect("load comfy safetensors");
    let out_st = tr_st.forward_cpu(lat, 3, 4, 4, ts, enc, 6).expect("comfy forward_cpu");
    let (ae_s, re_s) = max_rel_err(&out_st, want);
    assert!(ae_s <= 1e-5 || re_s <= 1e-4, "comfy safetensors mismatch: abs={ae_s:.3e} rel={re_s:.3e}");

    let (_fam_g, tr_g) = load_wan_transformer_file(&gguf_path, WeightQuant::F32, "gg.tr").expect("load gguf");
    let out_g = tr_g.forward_cpu(lat, 3, 4, 4, ts, enc, 6).expect("gguf forward_cpu");
    let (ae_g, re_g) = max_rel_err(&out_g, want);
    assert!(ae_g <= 1e-5 || re_g <= 1e-4, "gguf mismatch: abs={ae_g:.3e} rel={re_g:.3e}");

    // The whole pipeline out of one file gives the video of the folder; two files give a model that changes its transformer.
    let pipe = WanPipeline::load_files(&gguf_path, None, &dir, &dir.join("text_encoder"), WeightQuant::F32).expect("pipeline from a file");
    assert!(pipe.transformer_2.is_none() && pipe.boundary_ratio.is_none());
    let ids = |key: &str| load_ref_i32(key).iter().map(|&x| x as u32).collect::<Vec<u32>>();
    let mut state = DeviceState::open(Arc::new(CpuBackend::new()), "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let plan = pipe.plan_memory(8, 8, 5, None);
    let (_, video, _) = pipe
        .generate_raw_with_ids(
            &ids("full_pos_ids"), &ids("full_neg_ids"), &refs["full_latents_init"], 3, 4, 4, 2, 3.5, &plan,
            &mut state, &tracker, &AtomicBool::new(false), &mut |_| {},
        )
        .expect("video from a file");
    let (ae_v, re_v) = max_rel_err(&video, &refs["full_video"]);
    assert!(re_v <= 1e-4, "video from a file: max_abs={ae_v:.3e} max_rel={re_v:.3e}");
    let two = WanPipeline::load_files(&gguf_path, Some(&comfy_path), &dir, &dir.join("text_encoder"), WeightQuant::F32).expect("two files");
    assert_eq!((two.transformer_2.is_some(), two.boundary_ratio), (true, Some(0.875)));

    // 3. Negative test: unknown tensor must fail naming it.
    let mut bad_extra = comfy_tensors.clone();
    bad_extra.push(("model.diffusion_model.rogue_extra_tensor".to_owned(), "F32".to_owned(), vec![1], vec![0; 4]));
    let bad_extra_path = tmp_dir.join("bad_extra.safetensors");
    write_test_safetensors(&bad_extra_path, &bad_extra);
    let err_extra = load_wan_transformer_file(&bad_extra_path, WeightQuant::F32, "x").err().expect("must reject extra tensor");
    assert!(err_extra.contains("rogue_extra_tensor"), "unexpected error: {err_extra}");

    // 4. Negative test: missing tensor must fail naming it.
    let bad_miss: Vec<_> = comfy_tensors.into_iter().filter(|(k, _, _, _)| !k.ends_with("head.head.bias")).collect();
    let bad_miss_path = tmp_dir.join("bad_miss.safetensors");
    write_test_safetensors(&bad_miss_path, &bad_miss);
    let err_miss = load_wan_transformer_file(&bad_miss_path, WeightQuant::F32, "x").err().expect("must reject missing tensor");
    assert!(err_miss.contains("proj_out.bias"), "unexpected error: {err_miss}");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn wan_a14b_boundary_switch_keeps_only_one_transformer_resident() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;

    #[derive(Default)]
    struct OverlapTracker {
        live: Mutex<HashMap<u64, &'static str>>,
        saw_tr1: AtomicBool,
        saw_tr2: AtomicBool,
        both_resident: AtomicBool,
    }

    struct OverlapBackend {
        inner: CpuBackend,
        t: Arc<OverlapTracker>,
    }

    impl Backend for OverlapBackend {
        fn name(&self) -> &str { "overlap-cpu" }
        fn device_id(&self) -> usize { 0 }
        fn capabilities(&self) -> &BackendCapabilities { self.inner.capabilities() }
        fn shares_host_memory(&self) -> bool { false }
        fn allocate_buffer(&self, bytes: usize) -> Result<DeviceBuffer, BackendError> {
            self.inner.allocate_buffer(bytes)
        }
        fn free_buffer(&self, buffer: DeviceBuffer) -> Result<(), BackendError> {
            self.t.live.lock().unwrap().remove(&buffer.id);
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
            let w = self.inner.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)?;
            let tag = if name.starts_with("wan.tr2.") {
                self.t.saw_tr2.store(true, Ordering::Relaxed);
                Some("tr2")
            } else if name.starts_with("wan.tr.") {
                self.t.saw_tr1.store(true, Ordering::Relaxed);
                Some("tr1")
            } else {
                None
            };
            if let Some(tg) = tag {
                let mut map = self.t.live.lock().unwrap();
                map.insert(w.buffer.id, tg);
                let has1 = map.values().any(|&v| v == "tr1");
                let has2 = map.values().any(|&v| v == "tr2");
                if has1 && has2 {
                    self.t.both_resident.store(true, Ordering::Relaxed);
                }
            }
            Ok(w)
        }
        fn allocate_kv_cache(
            &self, nl: usize, nb: usize, bs: usize, kvh: usize, hd: usize, vd: usize, kk: i32,
        ) -> Result<DeviceKvCache, BackendError> {
            self.inner.allocate_kv_cache(nl, nb, bs, kvh, hd, vd, kk)
        }
        fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
            self.inner.create_stream()
        }
    }

    let dir = fixture_dir();
    let refs = load_ref_f32();
    let base = WanPipeline::load_dir(&dir, WeightQuant::F32).expect("load wan21_tiny");
    let tr2 = WanTransformer::load(&dir, WeightQuant::F32, "wan.tr2").expect("load tr2");
    let pipe = WanPipeline::with_second_transformer(base, tr2, 0.875);
    assert_eq!(pipe.family(), "wan2.2-a14b");

    let ot = Arc::new(OverlapTracker::default());
    let backend: Arc<dyn Backend> = Arc::new(OverlapBackend {
        inner: CpuBackend::new(),
        t: Arc::clone(&ot),
    });
    let mut state = DeviceState::open(backend, "overlap-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("overlap-cpu"));
    let plan = pipe.plan_memory(32, 32, 5, Some(1024 * 1024));
    let cancel = AtomicBool::new(false);
    let mut on_progress = |_p: super::VideoProgress| {};
    let pos_ids = [1u32, 2, 3, 4];
    let neg_ids = [1u32, 2, 3, 4];
    let _ = pipe
        .generate_raw_with_ids(
            &pos_ids,
            &neg_ids,
            &refs["tr_latents"],
            3,
            4,
            4,
            4,
            1.0,
            &plan,
            &mut state,
            &tracker,
            &cancel,
            &mut on_progress,
        )
        .expect("A14B boundary run");
    assert!(ot.saw_tr1.load(Ordering::Relaxed), "expected high-noise transformer (wan.tr.) to run");
    assert!(ot.saw_tr2.load(Ordering::Relaxed), "expected low-noise transformer (wan.tr2.) to run after boundary");
    assert!(
        !ot.both_resident.load(Ordering::Relaxed),
        "wan.tr. and wan.tr2. must NEVER be resident on device at the same time"
    );
    assert!(
        ot.live.lock().unwrap().is_empty(),
        "all transformer weights must be released after generation"
    );
}

#[test]
fn wan_video_worker_persists_across_14s_pause() {
    use crate::image_gen::worker::on_image_thread;
    let first = on_image_thread(|| std::thread::current().id()).expect("first worker call");
    std::thread::sleep(std::time::Duration::from_secs(14));
    let second = on_image_thread(|| std::thread::current().id()).expect("second worker call after 14s");
    assert_eq!(first, second, "video/image worker thread must persist across 14s idle pause");
}

#[test]
fn wan22_expanded_modulation_upload_bytes_independent_of_tokens() {
    let dir = wan22_fixture_dir();
    let refs = load_ref_f32_from(&dir);
    let tr = WanTransformer::load(&dir, WeightQuant::F32, "w22.exp").expect("load Wan2.2 tr");
    let enc = &refs["tr_enc_hidden"];
    let dim = tr.config.dim();
    let n_blk = tr.config.num_layers;
    let one_ts_bytes = (n_blk * 6 + 2) * dim * 4;

    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));

    let mut session = BackendSession::new(&mut state, &tracker);
    let ckv = tr.cache_cross_kv_dev(&mut session, enc, 6).unwrap();

    // Case 1: t=3 -> 12 tokens, 2 distinct timesteps (pinned frame 0 at t=0, rest at t=500).
    let lat3 = &refs["tr_latents"];
    let ts3 = vec![0.0, 0.0, 0.0, 0.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0];
    let rope3 = compute_wan_rope_3d(&tr.config, 3, 4, 4).unwrap();
    // Warm up one-time cached norm/ones/rope vectors.
    let _ = tr.forward_dev_expanded_with_cached_kv(&mut session, lat3, 3, 4, 4, &ts3, &rope3, &ckv, None).unwrap();
    c.reset_io();
    let out3 = tr
        .forward_dev_expanded_with_cached_kv(&mut session, lat3, 3, 4, 4, &ts3, &rope3, &ckv, None)
        .unwrap();
    let sizes3 = c.upload_sizes.lock().unwrap().clone();
    assert_eq!(sizes3.len(), 2, "expected exactly 2 uploads (patches + packed mod)");
    assert_eq!(
        sizes3[1],
        2 * one_ts_bytes,
        "2 distinct timesteps must upload 2 * (6*L+2) * dim * 4 bytes, got {}",
        sizes3[1]
    );
    let (ae, re) = max_rel_err(&out3, &refs["tr_out"]);
    assert!(ae <= 1e-5 || re <= 1e-4, "Wan2.2 dev parity mismatch: abs={ae:.3e} rel={re:.3e}");

    // Case 2: t=5 -> 20 tokens (67% more tokens!), still 2 distinct timesteps -> EXACT same mod upload bytes!
    let lat5 = vec![0.1f32; tr.config.in_channels * 5 * 4 * 4];
    let mut ts5 = vec![0.0f32; 4];
    ts5.resize(20, 500.0);
    let rope5 = compute_wan_rope_3d(&tr.config, 5, 4, 4).unwrap();
    let _ = tr.forward_dev_expanded_with_cached_kv(&mut session, &lat5, 5, 4, 4, &ts5, &rope5, &ckv, None).unwrap();
    c.reset_io();
    let _ = tr
        .forward_dev_expanded_with_cached_kv(&mut session, &lat5, 5, 4, 4, &ts5, &rope5, &ckv, None)
        .unwrap();
    let sizes5 = c.upload_sizes.lock().unwrap().clone();
    assert_eq!(sizes5.len(), 2);
    assert_eq!(
        sizes5[1], sizes3[1],
        "modulation upload bytes must NOT grow with token count ({} vs {})",
        sizes5[1], sizes3[1]
    );

    // Case 3: all timesteps equal -> delegates to plain path -> 1 * one_ts_bytes!
    let ts_same = vec![500.0f32; 12];
    c.reset_io();
    let _ = tr
        .forward_dev_expanded_with_cached_kv(&mut session, lat3, 3, 4, 4, &ts_same, &rope3, &ckv, None)
        .unwrap();
    let sizes_same = c.upload_sizes.lock().unwrap().clone();
    assert_eq!(sizes_same.len(), 2);
    assert_eq!(
        sizes_same[1], one_ts_bytes,
        "equal timesteps must upload only 1 * (6*L+2) * dim * 4 bytes, got {}",
        sizes_same[1]
    );

    ckv.release(&mut session);
    session.release_prefix("w22.exp");
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn wan_step_cache_matches_diffusers_ref() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let sc_meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("reference").join("step_cache.json"))
            .expect("step_cache.json"),
    )
    .expect("parse step_cache.json");
    let steps = sc_meta["steps"].as_u64().unwrap() as usize;
    let guidance = sc_meta["guidance"].as_f64().unwrap() as f32;
    let threshold = sc_meta["threshold"].as_f64().unwrap() as f32;
    let expected_reused = sc_meta["reused"].as_u64().unwrap() as u32;

    let sc_list = safetensors::read_file(&dir.join("reference").join("step_cache.safetensors"))
        .expect("read step_cache.safetensors");
    let load_f32 = |name: &str| -> Vec<f32> {
        let t = sc_list.iter().find(|t| t.name == name).expect(name);
        tensor_to_f32(t).expect("tensor_to_f32")
    };
    let lat_full_ref = load_f32("latents_full");
    let lat_cached_ref = load_f32("latents_cached");

    let pos_ids: Vec<u32> = load_ref_i32("full_pos_ids").into_iter().map(|v| v as u32).collect();
    let neg_ids: Vec<u32> = load_ref_i32("full_neg_ids").into_iter().map(|v| v as u32).collect();
    let init_lat = &refs["full_latents_init"];

    let pipe = WanPipeline::load_dir(&dir, WeightQuant::F32).expect("load wan21_tiny");
    let plan = pipe.plan_memory(64, 64, 5, None);
    let mut state = DeviceState::open(Arc::new(CpuBackend::new()), "cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("cpu"));
    let cancel = AtomicBool::new(false);

    let (lat_full, _, _, reused_off) = pipe
        .generate_raw_with_ids_i2v(
            &pos_ids, &neg_ids, init_lat, 3, 4, 4, steps, guidance, None, None, &plan, &mut state,
            &tracker, &cancel, &mut |_| {},
        )
        .expect("full run");
    assert_eq!(reused_off, 0);
    let (ae_f, re_f) = max_rel_err(&lat_full, &lat_full_ref);
    assert!(ae_f <= 1e-4 || re_f <= 1e-4, "full latents mismatch: abs={ae_f:.3e} rel={re_f:.3e}");

    let (lat_cached, _, _, reused_on) = pipe
        .generate_raw_with_ids_i2v(
            &pos_ids,
            &neg_ids,
            init_lat,
            3,
            4,
            4,
            steps,
            guidance,
            None,
            Some(threshold),
            &plan,
            &mut state,
            &tracker,
            &cancel,
            &mut |_| {},
        )
        .expect("cached run");
    assert_eq!(
        reused_on, expected_reused,
        "reused count mismatch: got {reused_on}, expected {expected_reused} (diffusers FirstBlockCacheConfig)"
    );
    let (ae_c, re_c) = max_rel_err(&lat_cached, &lat_cached_ref);
    assert!(
        ae_c <= 1e-4 || re_c <= 1e-4,
        "cached latents mismatch: abs={ae_c:.3e} rel={re_c:.3e}"
    );
}

#[test]
fn wan_step_cache_a14b_reset_and_validation() {
    assert!(crate::image_gen::check_step_cache(Some(0.0)).is_err());
    assert!(crate::image_gen::check_step_cache(Some(-0.1)).is_err());
    assert!(crate::image_gen::check_step_cache(Some(1.5)).is_err());
    assert!(crate::image_gen::check_step_cache(Some(f32::NAN)).is_err());
    assert!(crate::image_gen::check_step_cache(None).is_ok());

    let dir = fixture_dir();
    let refs = load_ref_f32();
    let pos_ids: Vec<u32> = load_ref_i32("full_pos_ids").into_iter().map(|v| v as u32).collect();
    let neg_ids: Vec<u32> = load_ref_i32("full_neg_ids").into_iter().map(|v| v as u32).collect();
    let init_lat = &refs["full_latents_init"];

    // Attach a second transformer with boundary_ratio=0.875 so the cache resets at the switch.
    let tr2 = WanTransformer::load(&dir, WeightQuant::F32, "wan.tr2").expect("load tr2");
    let pipe = WanPipeline::load_dir(&dir, WeightQuant::F32)
        .expect("load wan21_tiny")
        .with_second_transformer(tr2, 0.875);
    let plan = pipe.plan_memory(64, 64, 5, None);
    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));
    let cancel = AtomicBool::new(false);

    // Threshold 1.0 would reuse every step after priming (14 of 16 passes across 8 steps),
    // except A14B MUST reset both branch caches at the transformer switch -> at most 12 reused!
    let (_, _, _, reused) = pipe
        .generate_raw_with_ids_i2v(
            &pos_ids,
            &neg_ids,
            init_lat,
            3,
            4,
            4,
            8,
            3.5,
            None,
            Some(1.0),
            &plan,
            &mut state,
            &tracker,
            &cancel,
            &mut |_| {},
        )
        .expect("A14B cached run");
    assert_eq!(reused, 12, "A14B must prime both branches again after transformer switch (16 - 4 = 12)");
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn wan22_vae_encode_dev_one_upload_one_download_and_no_fallbacks() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/wan22_tiny");
    let enc = super::wan_vae::WanVaeEncoder::load(&dir).expect("load wan22 encoder");
    let list = safetensors::read_file(&dir.join("reference/reference.safetensors")).expect("read wan22 refs");
    let ref_of = |name: &str| -> Vec<f32> {
        let t = list.iter().find(|t| t.name == name).expect(name);
        tensor_to_f32(t).unwrap()
    };
    let img_in = ref_of("img_in");
    let mean_ref = ref_of("enc_mean");
    let norm_ref = ref_of("enc_norm");

    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));

    {
        let mut session = BackendSession::new(&mut state, &tracker);
        // Warm up cached encoder weights once so the second call measures pure activation I/O.
        let (mean0, norm0) = enc.encode_dev(&mut session, &img_in, 1, 16, 16).expect("encode_dev warmup");
        let (ae_m, re_m) = max_rel_err(&mean0, &mean_ref);
        assert!(ae_m <= 1e-4 || re_m <= 1e-4, "encode_dev mean mismatch: abs={ae_m:.3e} rel={re_m:.3e}");
        let (ae_n, re_n) = max_rel_err(&norm0, &norm_ref);
        assert!(ae_n <= 1e-4 || re_n <= 1e-4, "encode_dev norm mismatch: abs={ae_n:.3e} rel={re_n:.3e}");

        // Second call: ZERO weight uploads, EXACTLY 1 image upload, EXACTLY 1 mean download, ZERO CPU fallbacks!
        c.reset_io();
        tracker.lock().unwrap().cpu_fallbacks.clear();
        let (mean1, norm1) = enc.encode_dev(&mut session, &img_in, 1, 16, 16).expect("encode_dev measured");
        assert_eq!(c.uploads.load(Ordering::Relaxed), 1, "encode_dev must upload the image exactly once");
        assert_eq!(c.downloads.load(Ordering::Relaxed), 1, "encode_dev must download the mean exactly once");
        assert_eq!(c.weight_uploads.load(Ordering::Relaxed), 0);
        let fbs = tracker.lock().unwrap().cpu_fallbacks.clone();
        assert!(fbs.is_empty(), "encode_dev recorded CPU fallbacks: {fbs:?}");
        assert_eq!(mean0, mean1);
        assert_eq!(norm0, norm1);
        session.release_prefix("wan_vae_enc.");
    }
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn wan_vae_decode_dev_frame_io_and_no_fallbacks() {
    for (subdir, ref_name, h_lat, w_lat, t_lat, out_frames) in [
        ("testdata/wan21_tiny", "vae_latents_norm", 4usize, 4usize, 3usize, 5usize),
        ("testdata/wan22_tiny", "z_norm", 2usize, 2usize, 3usize, 5usize),
    ] {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(subdir);
        let vae = WanVae::load_decoder(&dir).expect("load decoder");
        let list = safetensors::read_file(&dir.join("reference/reference.safetensors")).expect("read refs");
        let ref_of = |name: &str| -> Vec<f32> {
            let t = list.iter().find(|t| t.name == name).expect(name);
            tensor_to_f32(t).unwrap()
        };
        let z_norm = ref_of(ref_name);
        let expected = ref_of("vae_decoded");

        let c = Arc::new(Counters::default());
        let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
            inner: CpuBackend::new(),
            c: Arc::clone(&c),
        });
        let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
        let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));

        {
            let mut session = BackendSession::new(&mut state, &tracker);
            // Warm up cached decoder weights once.
            let out0 = vae.decode_dev(&mut session, &z_norm, t_lat, h_lat, w_lat, false).expect("decode_dev warmup").0;
            let (ae, re) = max_rel_err(&out0, &expected);
            assert!(ae <= 1e-4 || re <= 1e-4, "{subdir} decode_dev mismatch: abs={ae:.3e} rel={re:.3e}");

            c.reset_io();
            tracker.lock().unwrap().cpu_fallbacks.clear();
            let _out1 = vae.decode_dev(&mut session, &z_norm, t_lat, h_lat, w_lat, false).expect("decode_dev measured");
            assert_eq!(
                c.uploads.load(Ordering::Relaxed),
                t_lat,
                "{subdir}: decode_dev must upload exactly 1 latent frame per step ({t_lat})"
            );
            assert_eq!(
                c.downloads.load(Ordering::Relaxed),
                out_frames,
                "{subdir}: decode_dev must download exactly 1 finished frame per output frame ({out_frames})"
            );
            assert_eq!(c.weight_uploads.load(Ordering::Relaxed), 0);
            let fbs = tracker.lock().unwrap().cpu_fallbacks.clone();
            assert!(fbs.is_empty(), "{subdir}: decode_dev recorded CPU fallbacks: {fbs:?}");
            session.release_prefix("wan_vae.");
        }
        drop(state);
        assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn wan_full_pipeline_zero_cpu_fallbacks() {
    let dir = fixture_dir();
    let refs = load_ref_f32();
    let pos_ids: Vec<u32> = load_ref_i32("full_pos_ids").into_iter().map(|v| v as u32).collect();
    let neg_ids: Vec<u32> = load_ref_i32("full_neg_ids").into_iter().map(|v| v as u32).collect();
    let init_lat = &refs["full_latents_init"];

    let pipe = WanPipeline::load_dir(&dir, WeightQuant::F32).expect("load wan21_tiny");
    let plan = pipe.plan_memory(64, 64, 5, None);
    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));
    let cancel = AtomicBool::new(false);

    let (_, _, _, _) = pipe
        .generate_raw_with_ids_i2v(
            &pos_ids, &neg_ids, init_lat, 3, 4, 4, 2, 3.5, None, None, &plan, &mut state, &tracker, &cancel, &mut |_| {},
        )
        .expect("full pipeline on counting backend");
    let fbs = tracker.lock().unwrap().cpu_fallbacks.clone();
    assert!(fbs.is_empty(), "Wan pipeline (text_encoder + transformer + vae) recorded CPU fallbacks: {fbs:?}");
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn wan_lora_diffusers_and_comfy_match_merged_fp32_and_zero_extra_transfers() {
    use super::wan_lora::{with_active_wan_loras, WanLoraSet};
    use crate::image_gen::lora::LoraSpec;

    let dir = fixture_dir();
    let ref_dir = dir.join("reference");
    let refs = load_ref_f32();
    let ts = load_ref_i64("tr_timestep")[0] as f32;
    let lat = &refs["tr_latents"];
    let enc = &refs["tr_enc_hidden"];

    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(ref_dir.join("lora_meta.json")).expect("lora_meta.json"),
    )
    .expect("parse lora_meta.json");
    let strength = meta["strength"].as_f64().unwrap() as f32;
    let expected_targets = meta["targets"].as_u64().unwrap() as usize;

    let lora_list = safetensors::read_file(&ref_dir.join("lora_ref.safetensors")).expect("lora_ref");
    let ref_of = |name: &str| -> Vec<f32> {
        tensor_to_f32(lora_list.iter().find(|t| t.name == name).expect(name)).unwrap()
    };
    let out_base_ref = ref_of("out_base");
    let out_merged_ref = ref_of("out_merged");

    let tr = WanTransformer::load(&dir, WeightQuant::F32, "wan.lora_t").expect("load tr");
    let layers = tr.linear_layers();
    let rope = compute_wan_rope_3d(&tr.config, 3, 4, 4).unwrap();

    // 1. Load both diffusers and ComfyUI LoRAs and validate against real linear layers.
    let diff_path = ref_dir.join("lora_diffusers.safetensors");
    let comfy_path = ref_dir.join("lora_comfy.safetensors");

    let (diff_set, diff_rep) = WanLoraSet::load_and_validate(
        &[LoraSpec { path: diff_path.display().to_string(), strength }],
        &layers,
    )
    .expect("diffusers lora");
    assert_eq!(diff_rep.applied, expected_targets);
    assert!(diff_rep.skipped.is_empty(), "unexpected skipped: {:?}", diff_rep.skipped);
    let diff_arc = Arc::new(diff_set.expect("non-empty diff lora"));
    assert!(diff_arc.device_bytes() > 0);

    let (comfy_set, comfy_rep) = WanLoraSet::load_and_validate(
        &[LoraSpec { path: comfy_path.display().to_string(), strength }],
        &layers,
    )
    .expect("comfy lora");
    assert_eq!(comfy_rep.applied, expected_targets);
    assert_eq!(comfy_rep.skipped.len(), 1, "expected text encoder dummy key skipped: {:?}", comfy_rep.skipped);
    assert!(comfy_rep.skipped[0].contains("text encoder"));
    let comfy_arc = Arc::new(comfy_set.expect("non-empty comfy lora"));

    // 2. Compare both against exact PyTorch merged-FP32 reference AND verify zero extra transfers per step!
    let c = Arc::new(Counters::default());
    let backend: Arc<dyn Backend> = Arc::new(CountingBackend {
        inner: CpuBackend::new(),
        c: Arc::clone(&c),
    });
    let mut state = DeviceState::open(backend, "counting-cpu").unwrap();
    let tracker = Mutex::new(DeviceTracker::new("counting-cpu"));
    let mut session = BackendSession::new(&mut state, &tracker);

    let base_kv = tr.cache_cross_kv_dev(&mut session, enc, 6).unwrap();
    let base_out = tr.forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &base_kv, None).unwrap();
    c.reset_io();
    let _ = tr.forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &base_kv, None).unwrap();
    let base_uploads = c.uploads.load(Ordering::Relaxed);
    let base_downloads = c.downloads.load(Ordering::Relaxed);
    base_kv.release(&mut session);

    for (label, arc) in [("diffusers", Arc::clone(&diff_arc)), ("comfy", Arc::clone(&comfy_arc))] {
        let (out_lora, up, down) = with_active_wan_loras(Some(arc), || {
            let kv = tr.cache_cross_kv_dev(&mut session, enc, 6).unwrap();
            // Warm up LoRA A/B device weight upload once.
            let _ = tr.forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &kv, None).unwrap();
            c.reset_io();
            let o = tr.forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &kv, None).unwrap();
            let u = c.uploads.load(Ordering::Relaxed);
            let d = c.downloads.load(Ordering::Relaxed);
            kv.release(&mut session);
            (o, u, d)
        });
        assert_eq!(up, base_uploads, "{label}: LoRA added host->device uploads per step ({up} vs {base_uploads})");
        assert_eq!(down, base_downloads, "{label}: LoRA added device->host downloads per step ({down} vs {base_downloads})");
        assert_eq!(c.weight_uploads.load(Ordering::Relaxed), 0);
        let (ae, re) = max_rel_err(&out_lora, &out_merged_ref);
        assert!(ae <= 1e-4 || re <= 1e-4, "{label} LoRA vs merged FP32 mismatch: abs={ae:.3e} rel={re:.3e}");
        let fbs = tracker.lock().unwrap().cpu_fallbacks.clone();
        assert!(fbs.is_empty(), "{label} LoRA recorded CPU fallbacks: {fbs:?}");
    }

    // 3. Verify base weights are completely unmutated after removing LoRA.
    let after_kv = tr.cache_cross_kv_dev(&mut session, enc, 6).unwrap();
    let after_out = tr.forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &after_kv, None).unwrap();
    after_kv.release(&mut session);
    assert_eq!(base_out, after_out, "base weights must remain unchanged after LoRA overlay");
    let (ae_b, re_b) = max_rel_err(&after_out, &out_base_ref);
    assert!(ae_b <= 1e-4 || re_b <= 1e-4, "base mismatch: abs={ae_b:.3e} rel={re_b:.3e}");

    // 4. Verify strength=0 produces base output, and stacking +strength / -strength cancels out!
    let (zero_set, _) = WanLoraSet::load_and_validate(
        &[LoraSpec { path: diff_path.display().to_string(), strength: 0.0 }],
        &layers,
    )
    .unwrap();
    assert!(zero_set.is_none());

    let (cancel_set, cancel_rep) = WanLoraSet::load_and_validate(
        &[
            LoraSpec { path: diff_path.display().to_string(), strength },
            LoraSpec { path: comfy_path.display().to_string(), strength: -strength },
        ],
        &layers,
    )
    .unwrap();
    assert_eq!(cancel_rep.applied, 2 * expected_targets);
    let cancel_out = with_active_wan_loras(cancel_set.map(Arc::new), || {
        let kv = tr.cache_cross_kv_dev(&mut session, enc, 6).unwrap();
        let o = tr.forward_dev_with_cached_kv(&mut session, lat, 3, 4, 4, ts, &rope, &kv, None).unwrap();
        kv.release(&mut session);
        o
    });
    let (ae_z, re_z) = max_rel_err(&cancel_out, &out_base_ref);
    assert!(ae_z <= 1e-4 || re_z <= 1e-4, "stacked +s/-s LoRAs must cancel: abs={ae_z:.3e} rel={re_z:.3e}");

    session.release_prefix("wan_lora.");
    session.release_prefix("wan.lora_t");
    drop(state);
    assert_eq!(c.live_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn wan_lora_rejects_wrong_family_wrong_shape_and_non_finite_strength() {
    use super::wan_lora::WanLoraSet;
    use crate::image_gen::lora::LoraSpec;

    let dir = fixture_dir();
    let tr = WanTransformer::load(&dir, WeightQuant::F32, "wan.lora_neg").expect("load tr");
    let layers = tr.linear_layers();
    let tmp = std::env::temp_dir().join(format!("fllm_wan_lora_neg_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    // Non-finite strength.
    let diff_path = dir.join("reference/lora_diffusers.safetensors");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = WanLoraSet::load_and_validate(
            &[LoraSpec { path: diff_path.display().to_string(), strength: bad }],
            &layers,
        )
        .unwrap_err();
        assert!(err.contains("finite"), "{err}");
    }

    // Wrong family (Z-Image / FLUX keys).
    let wrong_fam = tmp.join("flux_lora.safetensors");
    let z_a = vec![0.0f32; 4 * 16];
    let z_b = vec![0.0f32; 16 * 4];
    write_safetensors_f32(&wrong_fam, &[
        ("transformer_blocks.0.attn.to_q.lora_A.weight", &[4, 16], &z_a),
        ("transformer_blocks.0.attn.to_q.lora_B.weight", &[16, 4], &z_b),
    ]);
    let err = WanLoraSet::load_and_validate(
        &[LoraSpec { path: wrong_fam.display().to_string(), strength: 1.0 }],
        &layers,
    )
    .unwrap_err();
    assert!(err.contains("wan") && err.contains("0 layers"), "unexpected err: {err}");

    // Wrong shape on a matching Wan target.
    let wrong_sh = tmp.join("bad_shape.safetensors");
    let ba = vec![0.0f32; 4 * 7];
    let bb = vec![0.0f32; 7 * 4];
    write_safetensors_f32(&wrong_sh, &[
        ("blocks.0.attn1.to_q.lora_A.weight", &[4, 7], &ba),
        ("blocks.0.attn1.to_q.lora_B.weight", &[7, 4], &bb),
    ]);
    let err = WanLoraSet::load_and_validate(
        &[LoraSpec { path: wrong_sh.display().to_string(), strength: 1.0 }],
        &layers,
    )
    .unwrap_err();
    assert!(err.contains("shape mismatch"), "unexpected err: {err}");

    let _ = std::fs::remove_dir_all(&tmp);
}

fn write_safetensors_f32(path: &Path, items: &[(&str, &[usize], &[f32])]) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for &(name, shape, vals) in items {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}


