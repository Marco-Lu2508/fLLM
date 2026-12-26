//! A mixture-of-experts layer on a stream with FP16 activations. The experts of most weight formats run in FP32 there, everything around them in
//! FP16, so every array has to be read in the type it was written in. The stream below stores FP16 like the CUDA one does (the values fill the
//! first half of buffers that are sized for FP32) and computes with the CPU reference operations; the CUDA kernels themselves are checked by
//! `selftest-gpu`.
use super::*;
use crate::backend::act_dtype::ActDtype;
use crate::backend::cpu::{CpuBackend, CpuStream};
use crate::backend::{
    AttentionParams, Backend, BackendError, BufferPool, DeviceBuffer, DeviceKvCache, DeviceWeight, MoeGrouped, MoeRoute, MoeSort, QuantType, RopeParams, SamplingParams, Stream,
};
use crate::tiny_models::{build_gguf, scratch, Arch, Encoding, HIDDEN};
use half::f16;

type Done = Result<(), BackendError>;

struct NarrowStream {
    inner: CpuStream,
    backend: CpuBackend,
    act: ActDtype,
    /// The grouped products fail (a lost device, no memory).
    broken: bool,
}

impl NarrowStream {
    fn new(act: ActDtype) -> Self {
        Self { inner: CpuStream::default(), backend: CpuBackend::new(), act, broken: false }
    }
    fn wide(&mut self, src: &DeviceBuffer) -> Result<DeviceBuffer, BackendError> {
        let mut dst = self.backend.allocate_buffer(src.size)?;
        self.widen_activations(&mut dst, src)?;
        Ok(dst)
    }
    /// `op` with FP32 copies of its inputs and output when the stream is narrow.
    fn bridged(&mut self, out: &mut DeviceBuffer, inputs: &[&DeviceBuffer], op: impl FnOnce(&mut CpuStream, &mut DeviceBuffer, &[&DeviceBuffer]) -> Done) -> Done {
        if !self.act.is_narrow() {
            return op(&mut self.inner, out, inputs);
        }
        let copies = inputs.iter().map(|b| self.wide(b)).collect::<Result<Vec<_>, _>>()?;
        let mut wide_out = self.backend.allocate_buffer(out.size)?;
        op(&mut self.inner, &mut wide_out, &copies.iter().collect::<Vec<_>>())?;
        self.narrow_activations(out, &wide_out)
    }
}

impl Stream for NarrowStream {
    fn act_dtype(&self) -> ActDtype {
        self.act
    }
    fn set_act_dtype(&mut self, dtype: ActDtype) -> bool {
        self.act = dtype;
        true
    }
    fn widen_activations(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Done {
        if !self.act.is_narrow() {
            return self.inner.copy_buffer(dst, src);
        }
        let count = dst.size.min(src.size) / 4;
        let mut bytes = vec![0u8; src.size];
        self.inner.download(&mut bytes, src)?;
        let wide: Vec<u8> = bytes.as_chunks::<2>().0[..count].iter().flat_map(|b| f16::from_le_bytes(*b).to_f32().to_le_bytes()).collect();
        self.inner.upload(dst, &wide)
    }
    fn narrow_activations(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Done {
        if !self.act.is_narrow() {
            return self.inner.copy_buffer(dst, src);
        }
        let count = dst.size.min(src.size) / 4;
        let mut bytes = vec![0u8; src.size];
        self.inner.download(&mut bytes, src)?;
        // the second half keeps a pattern no reader may see
        let mut narrow: Vec<u8> = bytes.as_chunks::<4>().0[..count].iter().flat_map(|b| f16::from_f32(f32::from_le_bytes(*b)).to_le_bytes()).collect();
        narrow.resize(count * 4, 0x7e);
        self.inner.upload(dst, &narrow)
    }
    fn synchronize(&mut self) -> Done {
        self.inner.synchronize()
    }
    fn upload(&mut self, dst: &mut DeviceBuffer, src: &[u8]) -> Done {
        self.inner.upload(dst, src)
    }
    fn download(&mut self, dst: &mut [u8], src: &DeviceBuffer) -> Done {
        self.inner.download(dst, src)
    }
    fn copy_buffer(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Done {
        self.inner.copy_buffer(dst, src)
    }
    fn quantized_linear(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Done {
        self.bridged(out, &[x], |s, o, i| s.quantized_linear(o, i[0], weight, bias))
    }
    fn swiglu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer) -> Done {
        self.bridged(out, &[gate, up], |s, o, i| s.swiglu(o, i[0], i[1]))
    }
    fn moe_route_ex(&mut self, logits: &DeviceBuffer, bias: Option<&DeviceBuffer>, ids: &mut DeviceBuffer, weights: &mut DeviceBuffer, rows: usize, experts: usize, k: usize, route: &MoeRoute) -> Done {
        self.inner.moe_route_ex(logits, bias, ids, weights, rows, experts, k, route)
    }
    fn moe_align(&mut self, ids: &DeviceBuffer, sort: &mut MoeSort, expert_offset: usize, num_local: usize) -> Done {
        self.inner.moe_align(ids, sort, expert_offset, num_local)
    }
    /// FP32 in every state of the stream: the CUDA kernels take FP16 only for repacked 4-bit experts.
    fn moe_grouped_linear(&mut self, call: MoeGrouped<'_>) -> Done {
        if self.broken {
            return Err(BackendError::DriverError("the device is gone".into()));
        }
        self.inner.moe_grouped_linear(call)
    }
    fn moe_combine_ex(&mut self, out: &mut DeviceBuffer, y: &DeviceBuffer, weights: Option<&DeviceBuffer>, shared: Option<&DeviceBuffer>, gate: Option<&DeviceBuffer>, tokens: usize, k: usize, hidden: usize) -> Done {
        let inputs: Vec<&DeviceBuffer> = std::iter::once(y).chain(shared).collect();
        self.bridged(out, &inputs, |s, o, i| s.moe_combine_ex(o, i[0], weights, i.get(1).copied(), gate, tokens, k, hidden))
    }
    /// The scale is an FP32 value per row, like the routing weights; only `x` has the type of the stream.
    fn moe_gate_scale(&mut self, gate: &mut DeviceBuffer, x: &DeviceBuffer, g: &DeviceBuffer, tokens: usize, hidden: usize) -> Done {
        let copy = if self.act.is_narrow() { Some(self.wide(x)?) } else { None };
        self.inner.moe_gate_scale(gate, copy.as_ref().unwrap_or(x), g, tokens, hidden)
    }

    fn upload_activations(&mut self, dst: &mut DeviceBuffer, src: &[f32]) -> Done {
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut wide = self.backend.allocate_buffer(bytes.len())?;
        self.inner.upload(&mut wide, &bytes)?;
        self.narrow_activations(dst, &wide)
    }
    /// The logits head: FP32 on both sides.
    fn quantized_linear_wide(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Done {
        self.inner.quantized_linear(out, x, weight, bias)
    }
    fn begin_step(&mut self) {
        self.inner.begin_step();
    }
    fn end_step(&mut self) {
        self.inner.end_step();
    }
    fn rms_norm(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceBuffer, eps: f32) -> Done {
        self.bridged(out, &[x], |s, o, i| s.rms_norm(o, i[0], weight, eps))
    }
    fn rope(&mut self, q: &mut DeviceBuffer, k: &mut DeviceBuffer, positions: &[usize], params: &RopeParams) -> Done {
        if !self.act.is_narrow() {
            return self.inner.rope(q, k, positions, params);
        }
        let (mut wq, mut wk) = (self.wide(q)?, self.wide(k)?);
        self.inner.rope(&mut wq, &mut wk, positions, params)?;
        self.narrow_activations(q, &wq)?;
        self.narrow_activations(k, &wk)
    }
    fn residual_add(&mut self, x: &mut DeviceBuffer, y: &DeviceBuffer, scale: f32) -> Done {
        if !self.act.is_narrow() {
            return self.inner.residual_add(x, y, scale);
        }
        let (mut wx, wy) = (self.wide(x)?, self.wide(y)?);
        self.inner.residual_add(&mut wx, &wy, scale)?;
        self.narrow_activations(x, &wx)
    }
    fn attention_paged(&mut self, out: &mut DeviceBuffer, q: &DeviceBuffer, kv: &DeviceKvCache, tables: &[i64], lengths: &[i64], layer: usize, params: &AttentionParams) -> Done {
        self.bridged(out, &[q], |s, o, i| s.attention_paged(o, i[0], kv, tables, lengths, layer, params))
    }
    fn kv_cache_write(&mut self, kv: &DeviceKvCache, layer: usize, slots: &[usize], k: &DeviceBuffer, v: &DeviceBuffer) -> Done {
        if !self.act.is_narrow() {
            return self.inner.kv_cache_write(kv, layer, slots, k, v);
        }
        let (wk, wv) = (self.wide(k)?, self.wide(v)?);
        self.inner.kv_cache_write(kv, layer, slots, &wk, &wv)
    }

    // not used by the tests
    fn embedding_lookup(&mut self, _: &mut DeviceBuffer, _: &[i64], _: &DeviceWeight) -> Done {
        unreachable!()
    }
    fn layer_norm(&mut self, _: &mut DeviceBuffer, _: &DeviceBuffer, _: &DeviceBuffer, _: Option<&DeviceBuffer>, _: f32) -> Done {
        unreachable!()
    }
    fn geglu(&mut self, _: &mut DeviceBuffer, _: &DeviceBuffer, _: &DeviceBuffer) -> Done {
        unreachable!()
    }
    fn moe_route(&mut self, _: &mut DeviceBuffer, _: &mut DeviceBuffer, _: &DeviceBuffer, _: usize, _: usize) -> Done {
        unreachable!()
    }
    fn moe_expert_gemm(&mut self, _: &mut DeviceBuffer, _: &DeviceBuffer, _: &[DeviceWeight], _: &DeviceBuffer, _: &DeviceBuffer, _: usize) -> Done {
        unreachable!()
    }
    fn sampling_logits(&mut self, _: &mut [u32], _: &DeviceBuffer, _: &SamplingParams) -> Done {
        unreachable!()
    }
}

/// Layer 0 of `dec` on the CPU backend, with one of its experts as the shared one and a gate vector for it when asked.
fn device_layer(dec: &RustDecoder, backend: &CpuBackend, shared: bool, shared_gate: bool) -> DeviceMoe {
    let Ffn::Moe(moe) = &dec.layers[0].ffn else { panic!("the fixture has experts in every layer") };
    let up = |l: &Linear| {
        let (kind, bytes) = l.packed_weights().expect("packed weights");
        backend.upload_weight("w", bytes, QuantType::from_gguf_type_id(kind), l.rows, l.cols, None).unwrap()
    };
    let expert = |e: &Expert| DeviceExpert { gate: e.gate.as_ref().map(up), up: up(&e.up), down: up(&e.down) };
    let experts: Vec<DeviceExpert> = moe.experts.iter().map(expert).collect();
    let table = |f: fn(&DeviceExpert) -> &DeviceWeight| backend.upload_pointer_table(&experts.iter().map(f).collect::<Vec<_>>()).unwrap();
    let kinds = [experts[0].gate.as_ref().unwrap().quant_type, experts[0].up.quant_type, experts[0].down.quant_type];
    let gate_vector: Vec<u8> = (0..HIDDEN).flat_map(|i| ((i % 5) as f32 * 0.1 - 0.15).to_le_bytes()).collect();
    let shared_gate = shared_gate.then(|| {
        let mut b = backend.allocate_buffer(gate_vector.len()).unwrap();
        let mut cpu = CpuStream::default();
        cpu.upload(&mut b, &gate_vector).unwrap();
        b
    });
    let cfg = dec.cfg.moe.as_ref().unwrap();
    let fast = DeviceMoeFast {
        router: up(&moe.router),
        gate: Some(table(|e| e.gate.as_ref().unwrap())),
        up: table(|e| &e.up),
        down: table(|e| &e.down),
        gate_bias: None,
        up_bias: None,
        down_bias: None,
        gate_scales: None,
        up_scales: None,
        down_scales: None,
        same_gate_up_scales: true,
        kinds,
        ff: experts[0].up.rows,
        dp4a: false,
        device: Some(DeviceMoeDevice {
            route: MoeRoute { sigmoid: false, normalize: cfg.normalize, scale: cfg.weight_scale, eps: 0.0, groups: 0, groups_used: 0, group_top2: false },
            bias: None,
            shared_gate,
            grouped: true,
            latent: None,
        }),
    };
    DeviceMoe { experts: experts.into_iter().map(Some).collect(), shared: shared.then(|| expert(&moe.experts[1])), fast: Some(fast), slots: None }
}

/// The layer for `rows` tokens on a stream with activations of type `act`.
fn run(dec: &RustDecoder, dm: &DeviceMoe, act: ActDtype, rows: usize, broken: bool) -> (Result<Vec<f32>, String>, ActDtype) {
    let backend = CpuBackend::new();
    let mut stream = NarrowStream { broken, ..NarrowStream::new(act) };
    let mut pool = BufferPool::new(Arc::new(CpuBackend::new()));
    // values that FP16 stores exactly, so both types start from the same input
    let x: Vec<u8> = (0..rows * HIDDEN).flat_map(|i| (((i * 37) % 65) as f32 / 32.0 - 1.0).to_le_bytes()).collect();
    let mut wide = backend.allocate_buffer(x.len()).unwrap();
    stream.upload(&mut wide, &x).unwrap();
    let mut input = backend.allocate_buffer(x.len()).unwrap();
    stream.narrow_activations(&mut input, &wide).unwrap();
    let out = dec.moe_fast(&mut stream, &mut pool, 0, dm, &input, rows).map(|out| {
        let out = out.expect("the layer qualifies for the device path");
        let mut back = backend.allocate_buffer(x.len()).unwrap();
        stream.widen_activations(&mut back, &out).unwrap();
        let mut bytes = vec![0u8; x.len()];
        stream.download(&mut bytes, &back).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    });
    (out, stream.act)
}

#[test]
fn experts_without_a_narrow_kernel_give_the_fp32_result_on_a_narrow_stream() {
    let dir = scratch("moe-narrow");
    let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::Quant("q8_0"), 0x5eed);
    let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 1).unwrap();
    let dec = RustDecoder::load(&model, "cpu").unwrap();
    let backend = CpuBackend::new();
    for (name, shared, gate) in [("routed experts", false, false), ("a shared expert", true, false), ("a gated shared expert", true, true)] {
        let dm = device_layer(&dec, &backend, shared, gate);
        for rows in [1usize, 5, 33] {
            let want = run(&dec, &dm, ActDtype::F32, rows, false).0.unwrap();
            let (got, after) = run(&dec, &dm, ActDtype::F16, rows, false);
            let got = got.unwrap();
            assert_eq!(after, ActDtype::F16, "{name}: the stream keeps its type");
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(top > 0.01, "{name}: the reference is empty");
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                // two roundings to FP16 around FP32 arithmetic (one more for the shared expert's chain)
                assert!((a - b).abs() <= top * 4e-3, "{name}, {rows} rows: value {i} is {a}, FP32 gives {b}");
            }
        }
    }
    drop(dec);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failed_expert_product_leaves_the_stream_in_its_type() {
    let dir = scratch("moe-narrow-fail");
    let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::Quant("q8_0"), 0x5eed);
    let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 1).unwrap();
    let dec = RustDecoder::load(&model, "cpu").unwrap();
    let dm = device_layer(&dec, &CpuBackend::new(), true, true);
    let (result, after) = run(&dec, &dm, ActDtype::F16, 5, true);
    assert!(result.unwrap_err().contains("the device is gone"));
    assert_eq!(after, ActDtype::F16, "the next request reads its activations in this type");
    drop(dec);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn norms_and_activations_without_a_narrow_kernel_keep_the_model_in_fp32() {
    let dir = scratch("narrow-blockers");
    let gguf = build_gguf(&dir, Arch::Llama, Encoding::Quant("q8_0"), 0x5eed);
    let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 1).unwrap();
    let mut dec = RustDecoder::load(&model, "cpu").unwrap();
    let backend = CpuBackend::new();
    let reasons = vec![None; dec.layers.len()];
    assert_eq!(dec.narrow_blocker(&backend, &reasons), None);
    dec.groups = 2;
    assert_eq!(dec.narrow_blocker(&backend, &reasons), Some("grouped RMS norm"));
    dec.groups = 1;
    dec.cfg.situ = Some((1.0, 0.5));
    assert_eq!(dec.narrow_blocker(&backend, &reasons), Some("clamped gated activation"));
    drop(dec);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The whole model with FP16 activations: a KV window that splits a prompt into groups of rows gives the bits of the complete cache.
#[test]
fn a_kv_window_is_right_on_a_narrow_stream() {
    use crate::kv_resident::{min_window_blocks, KvResidentRequest};
    let dir = scratch("kv-window-narrow");
    let gguf = build_gguf(&dir, Arch::ExaoneWindowed, Encoding::F32, 0x7e57_0021);
    let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
    let block = model.block_size();
    let least = min_window_blocks(model.config(), &vec![false; model.config().kv_layers()], block);
    let decoder = |window: Option<usize>, act: ActDtype| {
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        if let Some(blocks) = window {
            dec.set_kv_resident(KvResidentRequest::Tokens(blocks * block)).unwrap();
        }
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        assert_eq!(dec.kv_resident_active(), window.is_some());
        dec.backend_stream = Some(std::sync::Mutex::new(Box::new(NarrowStream::new(act))));
        dec
    };
    for len in [64usize, 300] {
        let prompt: Vec<i64> = (0..len).map(|i| ((i * 7) % 90) as i64 + 1).collect();
        let want = crate::tiny_models::decode(&decoder(None, ActDtype::F16), &model, &prompt, 40, None).unwrap();
        let wide = crate::tiny_models::decode(&decoder(None, ActDtype::F32), &model, &prompt, 40, Some(&want.tokens)).unwrap();
        for (a, b) in want.logits.iter().zip(&wide.logits) {
            let (worst, _) = crate::tiny_models::relative_difference(a, b);
            assert!(worst < 0.05, "prompt of {len}: FP16 is {worst} away from FP32");
        }
        for window in [least, least + 1, least + 3] {
            let got = crate::tiny_models::decode(&decoder(Some(window), ActDtype::F16), &model, &prompt, 40, Some(&want.tokens)).unwrap();
            assert!(got.logits == want.logits, "prompt of {len}, window of {window} blocks: the logits differ");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
