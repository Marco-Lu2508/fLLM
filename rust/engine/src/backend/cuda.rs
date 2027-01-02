//! CUDA backend (Cargo feature `cuda`).
//!
//! The kernels live in `rust/engine/cuda/` and are compiled by `build.rs` with `nvcc` into a
//! static library that links the CUDA runtime statically. The binary only needs the NVIDIA driver
//! (`libcuda`) at run time, which the runtime loads lazily: without it `list_devices` reports no
//! CUDA device and fLLM continues on the CPU or another backend.
//!
//! Semantics follow the other backends (see `Backend` / `Stream` in `mod.rs`): activations are
//! f32, weights keep their GGUF block layout on the device, the KV cache uses the shared 16-bit
//! word layout. `fllm-rs selftest-gpu --device cuda` checks every operation against the CPU
//! reference.

use super::act_dtype::ActDtype;
use super::cpu::{CpuBackend, CpuStream};
use super::*;
use crate::devices::{DeviceInfo, DeviceType};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicU64, Ordering};

mod hopper_arch;
pub use hopper_arch::device_report;
pub(crate) mod hopper_attn;
pub mod hopper_fp8;
pub mod hopper_gemm;
mod hopper_mla;
pub use hopper_mla::latent_supported as mla_latent_supported;
pub(crate) mod moe;

#[repr(C)]
struct RawStream {
    _private: [u8; 0],
}

/// Layout of one KV pool for the kernels in `cuda/kv_quant.cu` (mirrors `FllmKvDesc`).
#[repr(C)]
#[derive(Clone, Copy)]
struct KvDesc {
    fmt: c_int,
    kv: c_int,
    group: c_int,
    dim: c_int,
    gshift: c_int,
    gps: c_int,
    hi_off: i64,
    scale_off: i64,
    min_off: i64,
}

impl KvDesc {
    fn new(layout: &crate::kv_format::KvLayout) -> Self {
        Self {
            fmt: layout.fmt.code(),
            kv: layout.kv as c_int,
            group: layout.group as c_int,
            dim: layout.dim as c_int,
            gshift: if layout.group < layout.dim { layout.group.trailing_zeros() as c_int } else { -1 },
            gps: (layout.kv / layout.group) as c_int,
            hi_off: layout.hi_off as i64,
            scale_off: layout.scale_off as i64,
            min_off: layout.min_off as i64,
        }
    }
}

extern "C" {
    fn fllm_cuda_tree_attention(
        st: *mut RawStream,
        q: *const f32,
        kpool_layer: *const u16,
        vpool_layer: *const u16,
        out: *mut f32,
        tables: *const i64,
        lengths: *const i64,
        tree_mask: *const u8,
        prefix_len: c_int,
        num_nodes: c_int,
        rows: c_int,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        kind: c_int,
        scale: f32,
        softcap: f32,
    ) -> c_int;
    fn fllm_cuda_spec_verify(
        st: *mut RawStream,
        draft: *const i32,
        target: *const i32,
        num_draft: c_int,
        out_accepted: *mut i32,
        out_next: *mut i32,
        seq_length: *mut i64,
    ) -> c_int;
    fn fllm_cuda_last_error() -> *const c_char;
    fn fllm_cuda_device_count() -> c_int;
    /// hip/hip_device.cu: 0 when the AMD device runs the code objects of this binary, else 1 and `msg` says why.
    #[cfg(feature = "hip")]
    fn fllm_hip_selfcheck(dev: c_int, msg: *mut c_char, msg_len: usize, info: *mut c_int) -> c_int;
    fn fllm_cuda_device_info(
        dev: c_int,
        name: *mut c_char,
        name_len: usize,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
        free_bytes: *mut usize,
        total_bytes: *mut usize,
        sm_count: *mut c_int,
    ) -> c_int;
    fn fllm_cuda_malloc(dev: c_int, ptr: *mut *mut c_void, bytes: usize) -> c_int;
    fn fllm_cuda_free(ptr: *mut c_void) -> c_int;
    fn fllm_cuda_h2d_sync(dev: c_int, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn fllm_cuda_staging_open(dev: c_int, bytes: usize, a: *mut *mut c_void, b: *mut *mut c_void) -> c_int;
    fn fllm_cuda_staging_send(dev: c_int, which: c_int, dst: *mut c_void, bytes: usize) -> c_int;
    fn fllm_cuda_staging_wait(dev: c_int, which: c_int) -> c_int;
    fn fllm_cuda_memset(dev: c_int, ptr: *mut c_void, value: c_int, bytes: usize) -> c_int;
    fn fllm_cuda_stream_create(dev: c_int) -> *mut RawStream;
    fn fllm_cuda_stream_destroy(st: *mut RawStream);
    fn fllm_cuda_stream_sync(st: *mut RawStream) -> c_int;
    fn fllm_cuda_device_sync(dev: c_int) -> c_int;
    fn fllm_cuda_stream_wait_stream(waiter: *mut RawStream, target: *mut RawStream) -> c_int;
    fn fllm_cuda_stream_native(st: *mut RawStream) -> *mut c_void;
    fn fllm_cuda_upload(st: *mut RawStream, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn fllm_cuda_download(st: *mut RawStream, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn fllm_cuda_download_async(st: *mut RawStream, slot: c_int, src: *const c_void, bytes: usize) -> c_int;
    fn fllm_cuda_download_wait(st: *mut RawStream, slot: c_int, dst: *mut c_void, bytes: usize) -> c_int;
    fn fllm_cuda_copy(st: *mut RawStream, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn fllm_cuda_linear(
        st: *mut RawStream,
        w: *const c_void,
        kind: c_int,
        x: *const f32,
        y: *mut f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
    ) -> c_int;
    fn fllm_cuda_linear_scaled(
        st: *mut RawStream,
        w: *const c_void,
        kind: c_int,
        x: *const f32,
        y: *mut f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        x_scale: f32,
        y_scale: f32,
    ) -> c_int;
    fn fllm_cuda_linear_q4z(
        st: *mut RawStream,
        w: *const c_void,
        group: c_int,
        x: *const f32,
        y: *mut f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        perm: *const c_int,
    ) -> c_int;
    /// Packed EXL2 / EXL3 blobs (exl.cu), read in place.
    fn fllm_cuda_linear_exl(
        st: *mut RawStream,
        w: *const c_void,
        kind: c_int,
        x: *const f32,
        y: *mut f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
    ) -> c_int;
    fn fllm_cuda_q4z_repack(dev: c_int, awq_words: *const c_void, out: *mut c_void, k: c_int, n: c_int) -> c_int;
    fn fllm_cuda_q4z_supported(rows: c_int, cols: c_int, group: c_int) -> c_int;
    fn fllm_cuda_q4z_accumulate(on: c_int, scale: f32) -> c_int;
    fn fllm_cuda_q4z_f16out(on: c_int) -> c_int;
    fn fllm_cuda_nvfp4_accumulate(on: c_int, scale: f32) -> c_int;
    fn fllm_cuda_nvfp4_f16out(on: c_int) -> c_int;
    fn fllm_cuda_marlin_q4k_alone(on: c_int) -> c_int;
    fn fllm_cuda_glu_f16(st: *mut RawStream, gate16: *const c_void, up16: *const c_void, out: *mut f32, count: usize, mode: c_int) -> c_int;
    fn fllm_cuda_nvfp4_cutlass_ok(x: *const f32, y: *const f32, bias: *const f32, rows: c_int, cols: c_int, batch: c_int, mode: c_int) -> c_int;
    fn fllm_cuda_rope_kv_f16(
        st: *mut RawStream,
        q16: *const u16,
        k16: *const u16,
        v16: *const u16,
        qb: *const f32,
        kb: *const f32,
        vb: *const f32,
        q_out: *mut f32,
        pool_k_layer: *mut u16,
        pool_v_layer: *mut u16,
        positions: *const i32,
        slots: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        half_: c_int,
        neox: c_int,
    ) -> c_int;
    fn fllm_cuda_add_rms_norm(
        st: *mut RawStream,
        x: *mut f32,
        branch: *const f32,
        scale: f32,
        w: *const f32,
        out: *mut f32,
        rows: c_int,
        cols: c_int,
        eps: f32,
        quant: c_int,
        kind: c_int,
        next_w: *const c_void,
        next_rows: c_int,
    ) -> c_int;
    fn fllm_cuda_linear_q4z_add_norm(
        st: *mut RawStream,
        w: *const c_void,
        group: c_int,
        act: *const f32,
        res: *mut f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        perm: *const c_int,
        scale: f32,
        nw: *const f32,
        out: *mut f32,
        eps: f32,
        quant: c_int,
        kind: c_int,
    ) -> c_int;
    fn fllm_cuda_rope_kv_f32(
        st: *mut RawStream,
        q: *mut f32,
        k: *const f32,
        v: *const f32,
        pool_k_layer: *mut u16,
        pool_v_layer: *mut u16,
        positions: *const i32,
        slots: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        half_: c_int,
        neox: c_int,
    ) -> c_int;
    fn fllm_cuda_set_fuse(which: c_int, on: c_int) -> c_int;
    fn fllm_cuda_force_smem(bytes: c_int) -> c_int;
    fn fllm_cuda_gptq_repack(dev: c_int, words: *const c_void, out: *mut c_void, k: c_int, n: c_int) -> c_int;
    fn fllm_cuda_linear_fp8_marlin(
        st: *mut RawStream,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
    ) -> c_int;
    fn fllm_cuda_fp8_marlin_repack(dev: c_int, words: *const c_void, out: *mut c_void, k: c_int, n: c_int) -> c_int;
    fn fllm_cuda_q8z_supported(rows: c_int, cols: c_int, group: c_int) -> c_int;
    fn fllm_cuda_fp8_marlin_supported(rows: c_int, cols: c_int) -> c_int;
    fn fllm_cuda_argmax(st: *mut RawStream, logits: *const f32, rows: c_int, vocab: c_int, host_out: *mut i32) -> c_int;
    fn fllm_cuda_argmax_prob(st: *mut RawStream, logits: *const f32, rows: c_int, vocab: c_int, host_ids: *mut i32, host_probs: *mut f32) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_sample(
        st: *mut RawStream,
        logits: *const f32,
        rows: c_int,
        vocab: c_int,
        params: *const c_void,
        pen_ids: *const i32,
        pen_counts: *const i32,
        pen_total: c_int,
        bias_ids: *const i32,
        bias_vals: *const f32,
        bias_total: c_int,
        mask: *const u32,
        mask_total: c_int,
        mask_words: c_int,
        top_stride: c_int,
        ids_out: *mut i32,
        logprob_out: *mut f32,
        top_ids_out: *mut i32,
        top_logprob_out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_argmax_async(st: *mut RawStream, logits: *const f32, rows: c_int, vocab: c_int, slot: c_int, allow_grow: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_sample_async(
        st: *mut RawStream,
        logits: *const f32,
        rows: c_int,
        vocab: c_int,
        params: *const c_void,
        pen_ids: *const i32,
        pen_counts: *const i32,
        pen_total: c_int,
        bias_ids: *const i32,
        bias_vals: *const f32,
        bias_total: c_int,
        mask: *const u32,
        mask_total: c_int,
        mask_words: c_int,
        top_stride: c_int,
        slot: c_int,
        allow_grow: c_int,
        append_last: c_int,
    ) -> c_int;
    fn fllm_cuda_async_wait(
        st: *mut RawStream,
        slot: c_int,
        rows: c_int,
        stride: c_int,
        ids_out: *mut i32,
        logprob_out: *mut f32,
        top_ids_out: *mut i32,
        top_logprob_out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_async_discard(st: *mut RawStream, slot: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_embed_gather(
        st: *mut RawStream,
        table: *const c_void,
        kind: c_int,
        table_rows: c_int,
        x: *mut c_void,
        out_mode: c_int,
        real_rows: c_int,
        rows: c_int,
        hidden: c_int,
        scale: f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_embed_gather_ids(
        st: *mut RawStream,
        table: *const c_void,
        kind: c_int,
        table_rows: c_int,
        ids: *const c_void,
        x: *mut c_void,
        out_mode: c_int,
        rows: c_int,
        hidden: c_int,
        scale: f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_linear_group(
        st: *mut RawStream,
        dt: c_int,
        kind: c_int,
        n: c_int,
        w: *const *const c_void,
        y: *const *mut c_void,
        bias: *const *const c_void,
        rows: *const c_int,
        cols: c_int,
        batch: c_int,
        x: *const c_void,
    ) -> c_int;
    fn fllm_cuda_step_begin(st: *mut RawStream) -> c_int;
    fn fllm_cuda_step_end(st: *mut RawStream) -> c_int;
    fn fllm_cuda_get_opt(id: c_int) -> c_int;
    fn fllm_cuda_set_opt(id: c_int, value: c_int) -> c_int;
    fn fllm_cuda_graph_supported(st: *mut RawStream) -> c_int;
    fn fllm_cuda_graph_begin(st: *mut RawStream, id: c_int, pos: usize, slot: usize, table: usize, len: usize, conv: usize, max_len: c_int) -> c_int;
    fn fllm_cuda_graph_end(st: *mut RawStream, id: c_int, abort: c_int) -> c_int;
    fn fllm_cuda_graph_set(st: *mut RawStream, id: c_int, kind: c_int, data: *const c_void, bytes: usize) -> c_int;
    fn fllm_cuda_graph_launch(st: *mut RawStream, id: c_int) -> c_int;
    fn fllm_cuda_linear_nvfp4(
        st: *mut RawStream,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        bias: *const f32,
        gscale: f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
    ) -> c_int;
    fn fllm_cuda_embedding(
        st: *mut RawStream,
        w: *const c_void,
        kind: c_int,
        ids: *const i64,
        n: c_int,
        out: *mut f32,
        cols: c_int,
    ) -> c_int;
    fn fllm_cuda_rms_norm(
        st: *mut RawStream,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_rms_norm_grouped(
        st: *mut RawStream,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        rows: c_int,
        cols: c_int,
        groups: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_layer_norm(
        st: *mut RawStream,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        out: *mut f32,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_gather_rows(st: *mut RawStream, dst: *mut f32, src: *const f32, idx: *const i32, w: *const f32, n: c_int, row_len: c_int) -> c_int;
    fn fllm_cuda_scatter_add_rows(st: *mut RawStream, dst: *mut f32, src: *const f32, idx: *const i32, w: *const f32, n: c_int, row_len: c_int) -> c_int;
    fn fllm_cuda_zero(st: *mut RawStream, ptr: *mut c_void, bytes: usize) -> c_int;
    fn fllm_cuda_host_register(dev: c_int, ptr: *mut c_void, bytes: usize) -> c_int;
    fn fllm_cuda_host_unregister(ptr: *mut c_void) -> c_int;
    fn fllm_cuda_moe_route(st: *mut RawStream, logits: *const f32, ids: *mut i32, w: *mut f32, rows: c_int, experts: c_int, k: c_int, normalize: c_int, scale: f32) -> c_int;
    fn fllm_cuda_moe_combine(st: *mut RawStream, out: *mut f32, y: *const f32, w: *const f32, tokens: c_int, k: c_int, hidden: c_int) -> c_int;
    fn fllm_cuda_swiglu_oai(st: *mut RawStream, gate: *const f32, up: *const f32, out: *mut f32, count: usize, alpha: f32, limit: f32) -> c_int;
    fn fllm_cuda_moe_linear_scaled(st: *mut RawStream, tab: *const *const c_void, btab: *const *const c_void, w_scales: *const f32, kind: c_int, ids: *const i32, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, slots: c_int, xdiv: c_int, act_dt: c_int) -> c_int;
    #[allow(dead_code)]
    fn fllm_cuda_moe_marlin_expert_bytes(rows: c_int, cols: c_int, group: c_int) -> usize;
    #[allow(dead_code)]
    fn fllm_cuda_moe_marlin_pack(dev: c_int, raw_arena: *const c_void, raw_stride: usize, dst_arena: *mut c_void, dst_stride: usize, experts: c_int, rows: c_int, cols: c_int, group: c_int) -> c_int;
    fn fllm_cuda_moe_linear_glu_scaled(st: *mut RawStream, wtab_gate: *const *const c_void, wtab_up: *const *const c_void, btab_gate: *const *const c_void, btab_up: *const *const c_void, w_scales: *const f32, kind: c_int, ids: *const i32, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, slots: c_int, xdiv: c_int, glu_mode: c_int, alpha: f32, limit: f32, act_dt: c_int) -> c_int;
    fn fllm_cuda_set_exact(on: c_int) -> c_int;
    fn fllm_cuda_repack(st: *mut RawStream, dst: *mut c_void, src: *const c_void, kind: c_int, rows: usize, cols: usize) -> c_int;
    fn fllm_cuda_glu(
        st: *mut RawStream,
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        count: usize,
        mode: c_int,
    ) -> c_int;
    fn fllm_cuda_residual(st: *mut RawStream, x: *mut f32, res: *const f32, count: usize, scale: f32) -> c_int;
    fn fllm_cuda_split_q_gate(
        st: *mut RawStream,
        qg: *const f32,
        q: *mut f32,
        gate: *mut f32,
        rows: c_int,
        heads: c_int,
        dk: c_int,
        per_head: c_int,
    ) -> c_int;
    fn fllm_cuda_sigmoid_mul(st: *mut RawStream, x: *mut f32, g: *const f32, n: usize) -> c_int;
    fn fllm_cuda_mla_latent(st: *mut RawStream, kv_a: *const f32, latent: *mut f32, rows: c_int, kv_lora: c_int, width: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_mla_assemble(
        st: *mut RawStream,
        q_full: *const f32,
        kv_a: *const f32,
        kv: *const f32,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        rows: c_int,
        heads: c_int,
        nope: c_int,
        rope: c_int,
        value: c_int,
        kv_lora: c_int,
    ) -> c_int;
    fn fllm_cuda_mamba2_supported(inner: c_int, state: c_int, heads: c_int, groups: c_int, ksz: c_int, norm_groups: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_mamba2_layer(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        rows: c_int,
        inner: c_int,
        state: c_int,
        heads: c_int,
        groups: c_int,
        ksz: c_int,
        norm_groups: c_int,
        norm_mode: c_int,
        step_min: f32,
        eps: f32,
        state_off: usize,
        rec_bytes: usize,
        proj: *const f32,
        convw: *const f32,
        convb: *const f32,
        dt_bias: *const f32,
        decay: *const f32,
        skip: *const f32,
        norm: *const f32,
        mixed: *mut f32,
        out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_shortconv_supported(hidden: c_int, ksz: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_shortconv_layer(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        hidden: c_int,
        ksz: c_int,
        state_off: usize,
        proj: *const c_void,
        convw: *const f32,
        convb: *const f32,
        out: *mut c_void,
        dt: c_int,
        max_n: c_int,
    ) -> c_int;
    fn fllm_cuda_mamba1_supported(inner: c_int, state: c_int, rank: c_int, ksz: c_int) -> c_int;
    fn fllm_cuda_xlstm_supported(heads: c_int, dqk: c_int, dv: c_int) -> c_int;
    fn fllm_cuda_rglru_supported(width: c_int, kernel: c_int, blocks: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_rglru_cell(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        width: c_int,
        kernel: c_int,
        blocks: c_int,
        state_off: usize,
        xin: *const f32,
        gate_y: *const f32,
        wts: *const f32,
        out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_xlstm_cell(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        heads: c_int,
        dqk: c_int,
        dv: c_int,
        state_off: usize,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        o: *const f32,
        ig: *const f32,
        fg: *const f32,
        nw: *const f32,
        cap: f32,
        eps: f32,
        norm_eps: f32,
        out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_mamba1_conv(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        inner: c_int,
        ksz: c_int,
        state_off: usize,
        rec_bytes: usize,
        proj: *const f32,
        convw: *const f32,
        convb: *const f32,
        mixed: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_mamba1_prep(
        st: *mut RawStream,
        split: *mut f32,
        dt_in: *mut f32,
        rows: c_int,
        rank: c_int,
        state: c_int,
        eps: f32,
        w_dt: *const f32,
        w_b: *const f32,
        w_c: *const f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_mamba1_scan(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        inner: c_int,
        state: c_int,
        rank: c_int,
        state_off: usize,
        split: *const f32,
        dt: *const f32,
        mixed: *const f32,
        proj: *const f32,
        decay: *const f32,
        skip: *const f32,
        out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_act(st: *mut RawStream, x: *const f32, out: *mut f32, n: usize, mode: c_int) -> c_int;
    fn fllm_cuda_xielu(st: *mut RawStream, x: *const f32, out: *mut f32, n: usize, ap: f32, an: f32, beta: f32, eps: f32) -> c_int;
    fn fllm_cuda_attn_res_mix(st: *mut RawStream, out: *mut f32, prefix: *const f32, blocks: *const f32, score: *const f32, rows: usize, hidden: c_int, nb: c_int, eps: f32) -> c_int;
    fn fllm_cuda_moa_permute(st: *mut RawStream, out: *mut f32, src: *const f32, rows: usize, kv_heads: c_int, top_k: c_int, d: c_int, inverse: c_int) -> c_int;
    fn fllm_cuda_diff_expand_v(st: *mut RawStream, out: *mut f32, v: *const f32, rows: usize, kv_heads: c_int, d: c_int) -> c_int;
    fn fllm_cuda_channel_scale(st: *mut RawStream, x: *mut f32, scale: *const f32, rows: usize, width: c_int) -> c_int;
    fn fllm_cuda_channel_affine(st: *mut RawStream, x: *mut f32, scale: *const f32, bias: *const f32, rows: usize, width: c_int) -> c_int;
    fn fllm_cuda_zaya_supported(heads: c_int, kv_heads: c_int, hd: c_int, k0: c_int, k1: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_zaya_cca(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        heads: c_int,
        kv_heads: c_int,
        hd: c_int,
        k0: c_int,
        k1: c_int,
        state_off: usize,
        q_in: *const f32,
        k_in: *const f32,
        v_cur: *const f32,
        v_del: *const f32,
        wts: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        v_out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_doge_cdmoe(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        router: *const f32,
        down: *const f32,
        up: *const f32,
        rows: usize,
        hidden: c_int,
        keys: c_int,
        top_k: c_int,
        norm: c_int,
        act: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_doge_attention(
        st: *mut RawStream,
        q: *const f32,
        kpool_layer: *const u16,
        vpool_layer: *const u16,
        out: *mut f32,
        tables_host: *const i64,
        tables_len: usize,
        lengths_host: *const i64,
        rows: c_int,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        kind: c_int,
        kgroup: c_int,
        vgroup: c_int,
        kscale_base: c_int,
        vscale_base: c_int,
        scale: f32,
        dtw: *const f32,
        keep: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_diff_attn_mix(st: *mut RawStream, out: *mut f32, attn: *const f32, rows: usize, heads: c_int, width: c_int, lambda: f32, scale: f32, eps: f32) -> c_int;
    fn fllm_cuda_act_glu(st: *mut RawStream, gate: *const f32, up: *const f32, out: *mut f32, n: usize, mode: c_int) -> c_int;
    fn fllm_cuda_softplus_mul(st: *mut RawStream, x: *mut f32, g: *const f32, n: usize, beta: f32) -> c_int;
    fn fllm_cuda_head_gate_mul(st: *mut RawStream, dt: c_int, x: *mut c_void, g: *const c_void, n: usize, dv: usize, beta: f32) -> c_int;
    fn fllm_cuda_scale(st: *mut RawStream, x: *mut f32, n: usize, factor: f32) -> c_int;
    fn fllm_cuda_logit_cap(st: *mut RawStream, x: *mut f32, n: usize, scale: f32, cap: f32) -> c_int;
    fn fllm_cuda_logit_row_scale(st: *mut RawStream, x: *mut f32, scales: *const f32, rows: usize, cols: usize) -> c_int;
    fn fllm_cuda_glu_ext(st: *mut RawStream, gate: *const f32, up: *const f32, out: *mut f32, n: usize, kind: c_int, p0: f32, p1: f32) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_hc_mix(
        st: *mut RawStream,
        streams: *const f32,
        mixes: *const f32,
        base: *const f32,
        scale: *const f32,
        post: *mut f32,
        comb: *mut f32,
        collapsed: *mut f32,
        rows: c_int,
        hc: c_int,
        hidden: c_int,
        mode: c_int,
        iters: c_int,
        eps: f32,
        magnitude: f32,
    ) -> c_int;
    fn fllm_cuda_hc_combine(st: *mut RawStream, streams: *mut f32, post: *const f32, comb: *const f32, block: *const f32, rows: c_int, hc: c_int, hidden: c_int) -> c_int;
    fn fllm_cuda_hc_supported(hc: c_int) -> c_int;
    fn fllm_cuda_rotate_heads(st: *mut RawStream, x: *const f32, out: *mut f32, count: usize, dim: c_int, shift: c_int) -> c_int;
    fn fllm_cuda_dsa_keys(st: *mut RawStream, store: *mut f32, k: *const f32, gate: *const f32, slots: *const i32, rows: c_int, dim: c_int, width: c_int) -> c_int;
    fn fllm_cuda_dsa_pool_supported(dim: c_int, kpool: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_dsa_select(
        st: *mut RawStream,
        q: *const f32,
        w: *const f32,
        store: *const f32,
        ape: *const f32,
        tables: *const i64,
        tables_len: usize,
        lengths: *const i64,
        scores: *mut f32,
        score_stride: usize,
        sel: *mut i32,
        psel: *mut i32,
        rows: c_int,
        heads: c_int,
        dim: c_int,
        width: c_int,
        topk: c_int,
        kpool: c_int,
        always_tail: c_int,
        stride: c_int,
        block_size: c_int,
        scale: f32,
        head_scale: f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_dsa_attention(
        st: *mut RawStream,
        q: *const f32,
        kpool: *const u16,
        vpool: *const u16,
        out: *mut f32,
        sel: *const i32,
        tables: *const i64,
        tables_len: usize,
        sinks: *const f32,
        rows: c_int,
        topk: c_int,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        scale: f32,
    ) -> c_int;
    fn fllm_cuda_dsa_supported(heads: c_int, dim: c_int, topk: c_int, dk: c_int) -> c_int;
    fn fllm_cuda_block_sparse_supported(heads: c_int, dim: c_int, topk: c_int, block: c_int, dk: c_int) -> c_int;
    fn fllm_cuda_conv_resid_supported(channels: c_int, taps: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_conv_resid(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        channels: c_int,
        taps: c_int,
        state_off: usize,
        x: *const f32,
        convw: *const f32,
        out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_rel_attention_supported(hd: c_int, d_rel: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_rel_attention(
        st: *mut RawStream,
        q: *const f32,
        rel: *const f32,
        profile: *const f32,
        kpool: *const u16,
        vpool: *const u16,
        out: *mut f32,
        tables: *const i64,
        tables_len: usize,
        lengths: *const i64,
        rows: c_int,
        heads: c_int,
        kv_heads: c_int,
        hd: c_int,
        d_rel: c_int,
        extent: c_int,
        window: c_int,
        log_floor: c_int,
        log_alpha: f32,
        scale: f32,
        stride: c_int,
        block_size: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments, dead_code)]
    fn fllm_cuda_conv_resid2(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        channels: c_int,
        taps: c_int,
        state_off: usize,
        x: *const f32,
        convw: *const f32,
        dyn_w: *const f32,
        dyn_heads: c_int,
        out_scale: f32,
        out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_conv_resid2_ckpt(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        channels: c_int,
        taps: c_int,
        state_off: usize,
        x: *const f32,
        convw: *const f32,
        dyn_w: *const f32,
        dyn_heads: c_int,
        out_scale: f32,
        out: *mut f32,
        ckpt_ptrs: *const u64,
        ckpt_stride: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_rel_attention2(
        st: *mut RawStream,
        q: *const f32,
        rel: *const f32,
        profile: *const f32,
        sinks: *const f32,
        kpool: *const u16,
        vpool: *const u16,
        out: *mut f32,
        tables: *const i64,
        tables_len: usize,
        lengths: *const i64,
        rows: c_int,
        heads: c_int,
        kv_heads: c_int,
        hd: c_int,
        d_rel: c_int,
        extent: c_int,
        window: c_int,
        log_floor: c_int,
        log_alpha: f32,
        scale: f32,
        stride: c_int,
        block_size: c_int,
    ) -> c_int;
    fn fllm_cuda_ink2_clip(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        scale: *const f32,
        n_vecs: c_int,
        dim: c_int,
        scale_len: c_int,
        threshold: f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_ink2_mix(
        st: *mut RawStream,
        out: *mut f32,
        states: *const *const c_void,
        n_states: c_int,
        query: *const f32,
        rows: c_int,
        n_queries: c_int,
        hidden: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_ink2_pair_norm(
        st: *mut RawStream,
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        rows: c_int,
        hidden: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_ink2_blend(
        st: *mut RawStream,
        out: *mut f32,
        cur: *const f32,
        msg: *const f32,
        forget: *const f32,
        gain: *const f32,
        count: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_ink2_loop_ctrl(
        st: *mut RawStream,
        out: *mut f32,
        cur: *const f32,
        msg: *const f32,
        w_down: *const f32,
        w_gain: *const f32,
        w_forget: *const f32,
        work: *mut f32,
        rows: c_int,
        hidden: c_int,
        rank: c_int,
        eps: f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_dspark_prep(
        st: *mut RawStream,
        state: *const f32,
        w1: *const c_void,
        w1_kind: c_int,
        w1_rows: c_int,
        w1_scale: f32,
        tok_dev: *const i32,
        tail_row: *const f32,
        f_rnn: *const f32,
        jp_in: *mut f32,
        rank: c_int,
        hidden: c_int,
    ) -> c_int;
    fn fllm_cuda_dspark_gru(
        st: *mut RawStream,
        jp_out: *const f32,
        state: *mut f32,
        markov: *mut f32,
        rank: c_int,
    ) -> c_int;
    fn fllm_cuda_dspark_argmax_add(
        st: *mut RawStream,
        a: *const f32,
        b: *const f32,
        vocab: c_int,
        out_dev: *mut i32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_block_select(
        st: *mut RawStream,
        q: *const f32,
        store: *const f32,
        scores: *mut f32,
        sel: *mut i32,
        tables: *const i64,
        tables_len: usize,
        lengths: *const i64,
        rows: c_int,
        chunk: c_int,
        heads: c_int,
        dim: c_int,
        block: c_int,
        topk: c_int,
        local: c_int,
        stride: c_int,
        block_size: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_block_attention(
        st: *mut RawStream,
        q: *const f32,
        kpool: *const u16,
        vpool: *const u16,
        out: *mut f32,
        sel: *const i32,
        tables: *const i64,
        tables_len: usize,
        lengths: *const i64,
        rows: c_int,
        topk: c_int,
        groups: c_int,
        block: c_int,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        scale: f32,
    ) -> c_int;
    fn fllm_cuda_v4_supported(head_dim: c_int, rope: c_int, window: c_int, heads: c_int, o_groups: c_int) -> c_int;
    fn fllm_cuda_v4_rope(st: *mut RawStream, x: *mut f32, cs: *const f32, rows: c_int, groups: c_int, dim: c_int, rope: c_int, sign: f32) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_v4_compress(
        st: *mut RawStream,
        state: *mut f32,
        kv: *const f32,
        gate: *const f32,
        pos: *const f32,
        norm: *const f32,
        cs: *const f32,
        row0: c_int,
        n: c_int,
        position0: c_int,
        dim: c_int,
        coff: c_int,
        ratio: c_int,
        rope: c_int,
        eps: f32,
        off_buf_kv: usize,
        off_buf_gate: usize,
        off_ov_kv: usize,
        off_ov_gate: usize,
        off_entries: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_v4_attention(
        st: *mut RawStream,
        out: *mut f32,
        q: *const f32,
        kv: *const f32,
        state: *const f32,
        sinks: *const f32,
        sel: *const i32,
        cs: *const f32,
        row0: c_int,
        n: c_int,
        position0: c_int,
        heads: c_int,
        hd: c_int,
        rope: c_int,
        window: c_int,
        ratio: c_int,
        topk: c_int,
        o_groups: c_int,
        rows_total: c_int,
        off_ring: usize,
        off_entries: usize,
        scale: f32,
    ) -> c_int;
    fn fllm_cuda_v4_ring(st: *mut RawStream, state: *mut f32, kv: *const f32, row0: c_int, n: c_int, position0: c_int, hd: c_int, window: c_int, off_ring: usize) -> c_int;
    fn fllm_cuda_q4_supported(hc: c_int, kernel: c_int, dilation: c_int) -> c_int;
    fn fllm_cuda_q4_pool_supported(dim: c_int, rope_half: c_int) -> c_int;
    fn fllm_cuda_q4_act(st: *mut RawStream, x: *mut f32, n: usize, mode: c_int, scale: f32, factor: f32) -> c_int;
    fn fllm_cuda_q4_gate_mix(st: *mut RawStream, out: *mut f32, normed: *const f32, gates: *const f32, rows: c_int, hc: c_int, hidden: c_int) -> c_int;
    fn fllm_cuda_q4_ple_gate(st: *mut RawStream, out: *mut f32, key: *const f32, query: *const f32, value: *const f32, rows: c_int, hc: c_int, hidden: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_q4_ple_conv(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        width: c_int,
        kernel: c_int,
        dilation: c_int,
        state_off: usize,
        gated: *const f32,
        normed: *const f32,
        convw: *const f32,
        out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_q4_pool_keys(
        st: *mut RawStream,
        out: *mut f32,
        k: *const f32,
        store: *const f32,
        norm: *const f32,
        cs: *const f32,
        sn: *const f32,
        meta: *const i32,
        rows: c_int,
        dim: c_int,
        width: c_int,
        ratio: c_int,
        rope_half: c_int,
        neox: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_clamp(st: *mut RawStream, x: *mut f32, n: usize, limit: f32) -> c_int;
    fn fllm_cuda_kda_supported(heads: c_int, head_dim: c_int, ksz: c_int) -> c_int;
    fn fllm_cuda_copy_cols(st: *mut RawStream, dst: *mut f32, src: *const f32, rows: c_int, width: c_int, dst_stride: c_int, dst_col: c_int) -> c_int;
    fn fllm_cuda_take_cols(st: *mut RawStream, dst: *mut f32, src: *const f32, rows: c_int, width: c_int, src_stride: c_int, src_col: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_kda_layer(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        max_n: c_int,
        heads: c_int,
        head_dim: c_int,
        ksz: c_int,
        bounded: c_int,
        lower_bound: f32,
        eps: f32,
        state_off: usize,
        rec_bytes: usize,
        qkv: *const f32,
        forget: *const f32,
        beta: *const f32,
        gate: *const f32,
        convw: *const f32,
        dt_bias: *const f32,
        rate: *const f32,
        norm: *const f32,
        mixed: *mut f32,
        out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_rwkv_supported(hidden: c_int, head_size: c_int) -> c_int;
    fn fllm_cuda_rwkv_shift(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        total_rows: c_int,
        hidden: c_int,
        shift_off: usize,
        x: *const f32,
        shift: *mut f32,
    ) -> c_int;
    fn fllm_cuda_rwkv_lerp(
        st: *mut RawStream,
        x: *const f32,
        shift: *const f32,
        mix: *const f32,
        delta: *const f32,
        out: *mut f32,
        count: usize,
        hidden: c_int,
    ) -> c_int;
    fn fllm_cuda_rwkv_act(st: *mut RawStream, x: *mut f32, gate: *const f32, count: usize, mode: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_rwkv7(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        heads: c_int,
        head_size: c_int,
        hidden: c_int,
        eps: f32,
        state_off: usize,
        r: *const f32,
        k: *const f32,
        v: *const f32,
        w: *const f32,
        a: *const f32,
        vres: *const f32,
        gate: *const f32,
        norm_w: *const f32,
        norm_b: *const f32,
        k_k: *const f32,
        k_a: *const f32,
        r_k: *const f32,
        v_first: *mut f32,
        out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_rwkv6(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        heads: c_int,
        head_size: c_int,
        hidden: c_int,
        eps: f32,
        state_off: usize,
        r: *const f32,
        k: *const f32,
        v: *const f32,
        w: *const f32,
        gate: *const f32,
        norm_w: *const f32,
        norm_b: *const f32,
        first: *const f32,
        out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_delta_supported(kh: c_int, vh: c_int, hk: c_int, hv: c_int, ksz: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn fllm_cuda_delta_layer(
        st: *mut RawStream,
        runs: *const c_void,
        nruns: c_int,
        max_n: c_int,
        kh: c_int,
        vh: c_int,
        hk: c_int,
        hv: c_int,
        ksz: c_int,
        tiled: c_int,
        sigmoid_gate: c_int,
        beta_scale: f32,
        eps: f32,
        state_off: usize,
        rec_bytes: usize,
        qkv: *const f32,
        z: *const f32,
        beta: *const f32,
        alpha: *const f32,
        convw: *const f32,
        dt_bias: *const f32,
        decay: *const f32,
        norm: *const f32,
        mixed: *mut f32,
        out: *mut f32,
    ) -> c_int;
    fn fllm_cuda_rope(
        st: *mut RawStream,
        q: *mut f32,
        k: *mut f32,
        positions: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        half_: c_int,
        neox: c_int,
    ) -> c_int;
    fn fllm_cuda_kv_write(
        st: *mut RawStream,
        src: *const f32,
        pool_layer: *mut u16,
        slots: *const i32,
        rows: c_int,
        kv: c_int,
        kind: c_int,
        group: c_int,
        scale_base_words: c_int,
    ) -> c_int;
    fn fllm_cuda_kvq_write(
        st: *mut RawStream,
        src: *const f32,
        pool_layer: *mut u16,
        slots: *const i32,
        rows: c_int,
        desc: *const KvDesc,
    ) -> c_int;
    fn fllm_cuda_kvq_attention(
        st: *mut RawStream,
        q: *const f32,
        kpool_layer: *const u16,
        vpool_layer: *const u16,
        out: *mut f32,
        tables_host: *const i64,
        tables_len: usize,
        lengths_host: *const i64,
        rows: c_int,
        sinks: *const f32,
        alibi: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        kd: *const KvDesc,
        vd: *const KvDesc,
        scale: f32,
        softcap: f32,
        window: c_int,
        chunk: c_int,
    ) -> c_int;
        fn fllm_cuda_attn_encoder(
        st: *mut RawStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        cu_seqlens_host: *const i32,
        batch_size: c_int,
        total_tokens: c_int,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
        window: c_int,
        global_tokens_host: *const i32,
        num_global: c_int,
    ) -> c_int;
    fn fllm_cuda_attn_encoder_causal(
        st: *mut RawStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        seq_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
        valid_mask_host: *const u8,
        has_mask: c_int,
    ) -> c_int;
    fn fllm_cuda_adaln_modulate(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        scale: *const f32,
        rows: c_int,
        dim: c_int,
    ) -> c_int;
    fn fllm_cuda_norm_then(
        st: *mut RawStream,
        x: *const f32,
        w: *const f32,
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        rows: c_int,
        cols: c_int,
        eps: f32,
        layer_norm: c_int,
        tanh_gate: c_int,
    ) -> c_int;
    fn fllm_cuda_norm_rope(
        st: *mut RawStream,
        q: *const f32,
        k: *const f32,
        qw: *const f32,
        kw: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        positions: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        heads: c_int,
        dim: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_concat_gelu(st: *mut RawStream, a: *const f32, b: *const f32, out: *mut f32, rows: c_int, a_cols: c_int, b_cols: c_int) -> c_int;
    fn fllm_cuda_tanh_gate_residual(
        st: *mut RawStream,
        x: *mut f32,
        branch: *const f32,
        gate: *const f32,
        rows: c_int,
        dim: c_int,
    ) -> c_int;
    fn fllm_cuda_conv2d_nchw(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        c_in: c_int,
        h: c_int,
        w: c_int,
        c_out: c_int,
        kh: c_int,
        kw: c_int,
        pad: c_int,
    ) -> c_int;
    fn fllm_cuda_conv2d_free_scratch(dev: c_int);
    fn fllm_cuda_product_free_scratch(dev: c_int);
    fn fllm_cuda_group_norm_nchw(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        c: c_int,
        h: c_int,
        w: c_int,
        num_groups: c_int,
        eps: f32,
        silu: c_int,
    ) -> c_int;
    fn fllm_cuda_upsample_nearest_2x(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        c: c_int,
        h: c_int,
        w: c_int,
    ) -> c_int;
    fn fllm_cuda_copy_range(
        st: *mut RawStream,
        dst: *mut c_void,
        dst_off: usize,
        src: *const c_void,
        src_off: usize,
        len: usize,
    ) -> c_int;
    fn fllm_cuda_transpose_2d(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        rows: c_int,
        cols: c_int,
    ) -> c_int;
    fn fllm_cuda_dequant_gemm_ready() -> c_int;
    fn fllm_cuda_relative_l1(st: *mut RawStream, a: *const f32, b: *const f32, n: usize, out: *mut f32) -> c_int;
    fn fllm_cuda_row_add_broadcast(
        st: *mut RawStream,
        x: *mut f32,
        bias: *const f32,
        rows: c_int,
        dim: c_int,
    ) -> c_int;
    fn fllm_cuda_row_gate_residual(
        st: *mut RawStream,
        x: *mut f32,
        branch: *const f32,
        gate: *const f32,
        rows: c_int,
        dim: c_int,
    ) -> c_int;
    fn fllm_cuda_quick_gelu(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        n: usize,
    ) -> c_int;
    fn fllm_cuda_attn_bias(
        st: *mut RawStream,
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        bias: *const f32,
        seq_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
    ) -> c_int;
    fn fllm_cuda_wan_rope_3d(
        st: *mut RawStream,
        x: *mut f32,
        cos_t: *const f32,
        sin_t: *const f32,
        tokens: c_int,
        heads: c_int,
        head_dim: c_int,
    ) -> c_int;
    fn fllm_cuda_wan_attn_cross(
        st: *mut RawStream,
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        q_len: c_int,
        kv_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
    ) -> c_int;
    fn fllm_cuda_wan_rms_norm_channel(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        gamma: *const f32,
        channels: c_int,
        spatial: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_wan_modulate_token(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        scale: *const f32,
        shift: *const f32,
        count: usize,
    ) -> c_int;
    fn fllm_cuda_wan_gate_residual_token(
        st: *mut RawStream,
        x: *mut f32,
        branch: *const f32,
        gate: *const f32,
        count: usize,
    ) -> c_int;
    fn fllm_cuda_wan_conv2d_s2_pad0101(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        c_in: c_int,
        h: c_int,
        w: c_int,
        c_out: c_int,
    ) -> c_int;
    fn fllm_cuda_conv2d_s2_pad1(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        c_in: c_int,
        h: c_int,
        w: c_int,
        c_out: c_int,
    ) -> c_int;
    fn fllm_cuda_wan_dup_up_3d(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        in_c: c_int,
        out_c: c_int,
        h: c_int,
        w: c_int,
        ft: c_int,
        fs: c_int,
        df: c_int,
    ) -> c_int;
    fn fllm_cuda_wan_avg_down_3d(
        st: *mut RawStream,
        out: *mut f32,
        x: *const f32,
        in_c: c_int,
        out_c: c_int,
        t: c_int,
        h: c_int,
        w: c_int,
        ft: c_int,
        fs: c_int,
    ) -> c_int;

fn fllm_cuda_attention(
        st: *mut RawStream,
        q: *const f32,
        kpool_layer: *const u16,
        vpool_layer: *const u16,
        out: *mut f32,
        tables_host: *const i64,
        tables_len: usize,
        lengths_host: *const i64,
        rows: c_int,
        sinks: *const f32,
        alibi: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        kind: c_int,
        kgroup: c_int,
        vgroup: c_int,
        kscale_base: c_int,
        vscale_base: c_int,
        scale: f32,
        softcap: f32,
        window: c_int,
        chunk: c_int,
    ) -> c_int;
}

// Narrow activations (cuda/act_api.inc, FLLM_ACT_DTYPE). dt: 0 FP32, 1 FP16, 2 BF16.
extern "C" {
    fn fllm_cuda_na_convert(st: *mut RawStream, src: *const c_void, src_dt: c_int, dst: *mut c_void, dst_dt: c_int, n: usize) -> c_int;
    fn fllm_cuda_na_rms_norm(
        st: *mut RawStream,
        dt: c_int,
        x: *mut c_void,
        branch: *const c_void,
        scale: f32,
        w: *const f32,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_na_residual(st: *mut RawStream, dt: c_int, x: *mut c_void, res: *const c_void, count: usize, scale: f32) -> c_int;
    fn fllm_cuda_na_glu(st: *mut RawStream, dt: c_int, gate: *const c_void, up: *const c_void, out: *mut c_void, count: usize, mode: c_int) -> c_int;
    fn fllm_cuda_na_rope(
        st: *mut RawStream,
        dt: c_int,
        q: *mut c_void,
        k: *mut c_void,
        positions: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        half_: c_int,
        neox: c_int,
    ) -> c_int;
    fn fllm_cuda_na_kv_write(st: *mut RawStream, dt: c_int, src: *const c_void, pool: *mut u16, slots: *const i32, rows: c_int, kv: c_int) -> c_int;
    fn fllm_cuda_na_rope_kv(
        st: *mut RawStream,
        dt: c_int,
        q: *mut c_void,
        k: *const c_void,
        v: *const c_void,
        pool_k: *mut u16,
        pool_v: *mut u16,
        positions: *const i32,
        slots: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        qw: *const f32,
        kw: *const f32,
        eps: f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        half_: c_int,
        neox: c_int,
    ) -> c_int;
    fn fllm_cuda_na_linear_q4z(
        st: *mut RawStream,
        dt: c_int,
        w: *const c_void,
        group: c_int,
        x: *const c_void,
        y: *mut c_void,
        res: *mut c_void,
        res_scale: f32,
        bias: *const f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        norm_w: *const f32,
        norm_out: *mut c_void,
        eps: f32,
    ) -> c_int;
    fn fllm_cuda_na_check(st: *mut RawStream, dt: c_int, x: *const c_void, count: usize, max_abs: *mut f32, bad: *mut c_int) -> c_int;
    fn fllm_cuda_na_linear_kquant(st: *mut RawStream, dt: c_int, w: *const c_void, kind: c_int, x: *const c_void, y: *mut f32, bias: *const f32, rows: c_int, cols: c_int, batch: c_int) -> c_int;
    fn fllm_cuda_na_attention(
        st: *mut RawStream,
        dt: c_int,
        q: *const c_void,
        kpool_layer: *const u16,
        vpool_layer: *const u16,
        out: *mut c_void,
        tables_host: *const i64,
        tables_len: usize,
        lengths_host: *const i64,
        rows: c_int,
        sinks: *const f32,
        alibi: *const f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        stride: c_int,
        block_size: c_int,
        kind: c_int,
        kgroup: c_int,
        vgroup: c_int,
        kscale_base: c_int,
        vscale_base: c_int,
        scale: f32,
        softcap: f32,
        window: c_int,
        chunk: c_int,
    ) -> c_int;
    fn fllm_cuda_na_linear_dense(st: *mut RawStream, dt: c_int, w: *const c_void, kind: c_int, x: *const c_void, y: *mut c_void, bias: *const f32, rows: c_int, cols: c_int, batch: c_int) -> c_int;
    fn fllm_cuda_reserve_workspace(st: *mut RawStream, rows: c_int, cols: c_int, out_cols: c_int) -> c_int;
    fn fllm_cuda_na_split3(st: *mut RawStream, dt: c_int, src: *const c_void, d0: *mut c_void, d1: *mut c_void, d2: *mut c_void, rows: c_int, n0: c_int, n1: c_int, n2: c_int) -> c_int;
    fn fllm_cuda_na_glu_merged(st: *mut RawStream, dt: c_int, gu: *const c_void, out: *mut c_void, rows: c_int, ff: c_int, mode: c_int) -> c_int;
    fn fllm_cuda_na_rope_kv_qkv(
        st: *mut RawStream,
        dt: c_int,
        q_dst: *mut c_void,
        qkv: *const c_void,
        pool_k: *mut u16,
        pool_v: *mut u16,
        positions: *const i32,
        slots: *const i32,
        rows: c_int,
        cs: *const f32,
        sn: *const f32,
        qw: *const f32,
        kw: *const f32,
        bias: *const f32,
        eps: f32,
        heads: c_int,
        kv_heads: c_int,
        dk: c_int,
        dv: c_int,
        half_: c_int,
        neox: c_int,
    ) -> c_int;
}

/// Weight formats the kernels decode natively; every other type is converted on upload. The 256-value formats Q2_K, Q3_K and
/// IQ1_S .. IQ3_S (ids 10, 11, 16-19, 21, 22, 29) use the generic decoders of `iq_decode.cuh`. TQ1_0 / TQ2_0 (ids 34, 35, blocks of 256 ternary values; written for the same generic path, never run on a GPU) and Q2_0 (id 42, blocks of 64 values) are read as stored
/// through `decode16` in `common.cuh` (generic FP32 and tensor-core kernels and the grouped MoE GEMM; no integer dot-product kernel yet).
const NATIVE_KINDS: [u32; 23] = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 29, 30, 34, 35, 42];
/// Widest attention head the kernel holds in shared memory.
const MAX_ATTENTION_DIM: usize = 512;

fn last_error() -> String {
    // SAFETY: the library returns a NUL-terminated buffer owned by thread-local storage.
    unsafe { CStr::from_ptr(fllm_cuda_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The byte budget for page-locked host memory of one stream (docs/moe-streaming.md): pinning keeps
/// every range it locks until the stream dies, so without a bound a model larger than RAM ends up
/// locking more than the machine has and the page cache loses every other page. `FLLM_PIN_BUDGET_MB`
/// sizes it (0 disables pinning); the default is a quarter of host memory, at most 2 GiB.
/// Bytes of the model whose tensors pinning may touch (set by the server from its memory plan;
/// `u64::MAX` until then, which keeps the bounded default below).
static PIN_MODEL_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Record the byte size of the model this process streams (the memory plan's estimate), so the
/// pin budget can follow the model: everything when it fits into the free RAM, a bounded part else.
pub fn set_pin_model_bytes(bytes: u64) {
    PIN_MODEL_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

fn pin_budget_bytes() -> usize {
    // Not cached as a whole: the model size arrives with the memory plan after the backend exists,
    // and the budget must follow it. The environment part is read once.
    static NO_PIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static EXPLICIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if *NO_PIN.get_or_init(|| std::env::var_os("FLLM_NO_HOST_PIN").is_some()) {
        return 0;
    }
    let explicit = *EXPLICIT.get_or_init(|| std::env::var("FLLM_PIN_BUDGET_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()));
    let model = PIN_MODEL_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    crate::backend::memory::pin_budget_for(model, host_free_bytes(), explicit) as usize
}

fn host_free_bytes() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.trim().trim_end_matches(" kB").parse().unwrap_or(0);
                if kb > 0 {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    host_total_bytes() as u64 / 2
}

fn host_total_bytes() -> usize {
    // /proc/meminfo on Linux; elsewhere the budget stays at the 2 GiB cap (pinning is an optimisation).
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: usize = rest
                    .trim()
                    .trim_end_matches(" kB")
                    .trim()
                    .parse()
                    .unwrap_or(0);
                if kb > 0 {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    8 << 30
}

#[track_caller]
fn check(code: c_int) -> Result<(), BackendError> {
    if code == 0 {
        Ok(())
    } else {
        let mut message = last_error();
        if message.is_empty() {
            // a kernel entry point that gave up without recording why: name the call site and the code instead of an empty "Driver error:"
            let at = std::panic::Location::caller();
            message = format!("device call at {}:{} returned code {code} without an error message", at.file(), at.line());
        }
        // the ROCm build has stubs for the kernels that exist for NVIDIA only (device MoE routing, GPU sampling, latent MLA ...): that is "not supported
        // here", which callers answer with their host path and the self test skips, not a failed driver call
        if message.contains("needs an NVIDIA GPU") || message.contains("not available in the ROCm build") {
            Err(BackendError::UnsupportedOperation(message))
        } else {
            Err(BackendError::DriverError(message))
        }
    }
}

fn invalid(msg: impl Into<String>) -> BackendError {
    BackendError::InvalidShape(msg.into())
}

/// Answer of a fused kernel entry point: 0 = launched, 3 = declined (nothing was launched), anything else is an error.
fn fused_result(code: c_int) -> Result<bool, BackendError> {
    match code {
        0 => Ok(true),
        3 => Ok(false),
        other => check(other).map(|()| true),
    }
}

/// What the GEMM of `weight` reads: `(quant, kind)` for the fused norm kernels. 1 = FP16 activations of the Marlin 4-bit GEMM (no
/// activation permutation), 2 = NVFP4 blocks, 3 = int8 blocks of the K-quant GEMVs (`kind` is the GGUF type), 0 = nothing to prepare.
fn next_activation_format(weight: Option<&DeviceWeight>) -> (c_int, c_int) {
    let Some(w) = weight else {
        return (0, 0);
    };
    let kind = w.quant_type.to_gguf_type_id();
    if kind == 40 {
        (2, 0)
    } else if w.quant_type.marlin_group_arg().is_some() {
        if w.perm.is_some() {
            (0, 0)
        } else {
            (1, 0)
        }
    } else if matches!(kind, 12..=14) {
        (3, kind as c_int)
    } else if matches!(kind, 2 | 3 | 6 | 7 | 8 | 20 | 39) {
        // the legacy formats (a Q4_K_M model keeps Q5_0 / Q8_0 for the tensors whose rows are not a multiple of 256): the int8 kernels of `fllm_mmvq_leg_try`
        // read the same layout, so the norm quantizes for them as well
        (3, kind as c_int)
    } else if matches!(kind, 1 | 30) {
        // dense 16-bit weights: the norm writes the 16-bit copy that cuBLASLt multiplies (BF16 4, FP16 5; the kernel decides by the rows whether it does),
        // and the kind tells it that dense weights take the fused add + norm at any number of rows
        (if kind == 30 { 4 } else { 5 }, kind as c_int)
    } else {
        (0, 0)
    }
}

/// The fused decode kernels (docs/gpu-backends.md, "Fewer kernels per decode token").
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fusion {
    /// residual add + RMSNorm (+ activation conversion of the next GEMM), `FLLM_FUSE_ADD_NORM`
    AddNorm = 0,
    /// RMSNorm + activation quantization of the next GEMM, `FLLM_FUSE_NORM_QUANT`
    NormQuant = 1,
    /// rotary embedding + KV cache write, `FLLM_FUSE_ROPE_KV`
    RopeKv = 2,
    /// gated activation + int8 quantization, `FLLM_FUSE_GLU_Q8`
    GluQ8 = 3,
}

/// Force a fusion on or off (self test); `None` returns to the environment.
pub fn set_fusion(which: Fusion, on: Option<bool>) {
    // SAFETY: plain setter of a process-wide flag.
    unsafe { fllm_cuda_set_fuse(which as c_int, on.map_or(-1, c_int::from)) };
}

/// Make the kernels believe the device allows `bytes` of dynamic shared memory per block (`None`: the real limit). Self test only: it runs the tile choices
/// of a smaller device (Turing: 64 KB) on this one.
pub fn force_shared_memory(bytes: Option<usize>) {
    // SAFETY: plain setter of a process-wide value.
    unsafe { fllm_cuda_force_smem(bytes.map_or(0, |b| c_int::try_from(b).unwrap_or(c_int::MAX))) };
}

fn to_c(n: usize, what: &str) -> Result<c_int, BackendError> {
    c_int::try_from(n).map_err(|_| invalid(format!("{what} ({n}) exceeds the 32-bit kernel limit")))
}

/// Device allocation owned by an [`Arc`] shared by every window into it.
struct CudaAlloc {
    ptr: *mut c_void,
}
// SAFETY: a device pointer is just an address; the CUDA runtime is thread safe.
unsafe impl Send for CudaAlloc {}
unsafe impl Sync for CudaAlloc {}
impl Drop for CudaAlloc {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `fllm_cuda_malloc` and is freed exactly once.
        unsafe { fllm_cuda_free(self.ptr) };
    }
}

/// The run records the RWKV kernels read (the layout of `DeltaRun` in `cuda/rwkv.cu`).
#[repr(C)]
struct RwkvRun {
    state: u64,
    row0: i32,
    n: i32,
    reset: i32,
    pad: i32,
}

fn rwkv_runs(runs: &[DeltaRun<'_>]) -> Result<Vec<RwkvRun>, BackendError> {
    let mut list = Vec::with_capacity(runs.len());
    for r in runs {
        list.push(RwkvRun {
            state: dev_ptr(r.state)? as u64,
            row0: to_c(r.first_row, "run start")?,
            n: to_c(r.rows, "run length")?,
            reset: i32::from(r.reset),
            pad: 0,
        });
    }
    Ok(list)
}

fn dev_ptr(buf: &DeviceBuffer) -> Result<*mut u8, BackendError> {
    let alloc = buf
        .handle
        .downcast_ref::<CudaAlloc>()
        .ok_or_else(|| BackendError::BufferError("buffer does not belong to the CUDA backend".into()))?;
    // SAFETY: `offset` stays inside the allocation (checked by `DeviceBuffer::slice`).
    Ok(unsafe { (alloc.ptr as *mut u8).add(buf.offset) })
}

/// CUDA devices as inventory entries, numbered from `first_index`.
pub fn list_devices(first_index: usize) -> Vec<DeviceInfo> {
    // AMD: decide before the runtime starts which code object each GPU will get (HSA_OVERRIDE_GFX_VERSION, FLLM_HIP_ARCH_OVERRIDE)
    #[cfg(feature = "hip")]
    crate::backend::hip_arch::prepare_runtime();
    // Windows HIP build: the runtime DLL is loaded lazily and may be missing (then no AMD device is listed, the other backends stay)
    #[cfg(feature = "hip")]
    if let Err(message) = crate::backend::hip_runtime::check() {
        crate::backend::hip_runtime::note_missing_once(&message);
        return Vec::new();
    }
    // SAFETY: plain queries; a missing driver makes the count negative.
    let count = unsafe { fllm_cuda_device_count() };
    (0..count.max(0))
        .filter_map(|dev| {
            let mut name = [0 as c_char; 256];
            let (mut major, mut minor, mut sms) = (0, 0, 0);
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: all pointers are valid for the sizes passed.
            let code = unsafe {
                fllm_cuda_device_info(dev, name.as_mut_ptr(), name.len(), &mut major, &mut minor, &mut free, &mut total, &mut sms)
            };
            if code != 0 {
                return None;
            }
            // SAFETY: `fllm_cuda_device_info` wrote a NUL-terminated name.
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
            // an AMD GPU: the HIP runtime loads the exact or the generic code object of its chip; a small check on the device (hip/hip_device.cu)
            // proves that the code runs before the GPU counts as a device. One that fails is "present but not usable" (fllm-rs devices, the
            // placement ledger), never a silent skip, and the model runs on the next device.
            #[cfg(feature = "hip")]
            if major == 0 {
                use crate::backend::hip_arch;
                let arch = crate::backend::hip::device_info::gcn_arch(&name).unwrap_or_default();
                let mut msg = [0 as c_char; 320];
                let mut info = [0 as c_int; 6];
                // SAFETY: `msg` and `info` are valid for the sizes passed; the function writes a NUL-terminated message.
                let rc = unsafe { fllm_hip_selfcheck(dev, msg.as_mut_ptr(), msg.len(), info.as_mut_ptr()) };
                if rc != 0 {
                    // SAFETY: `fllm_hip_selfcheck` wrote a NUL-terminated message.
                    let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy().into_owned();
                    hip_arch::note_unusable(dev as usize, &name, &arch, &reason);
                    return None;
                }
                static LOGGED: std::sync::Mutex<Vec<c_int>> = std::sync::Mutex::new(Vec::new());
                if let Ok(mut logged) = LOGGED.lock() {
                    if !logged.contains(&dev) {
                        logged.push(dev);
                        let code = match hip_arch::coverage(&arch, &hip_arch::built_archs()) {
                            hip_arch::Coverage::Exact => "its own code object".to_owned(),
                            hip_arch::Coverage::Generic(g) => format!("the generic {g} code object"),
                            hip_arch::Coverage::Missing => "another chip's code object (HSA_OVERRIDE_GFX_VERSION)".to_owned(),
                        };
                        eprintln!(
                            "[fllm-rs] hip: {name}: {code}, wave{}, kernels: {} ({}; matrix-core check {})",
                            info[1],
                            hip_arch::KernelSet::from_code(info[5]).label(),
                            match info[2] { 2 => "dp4a v_dot4_i32_iu8", 1 => "dp4a v_dot4_i32_i8", _ => "no dot product, byte loop" },
                            match info[4] { 1 => "passed", 0 => "failed: plain kernels", _ => "not applicable" },
                        );
                    }
                }
            }
            Some(DeviceInfo {
                index: first_index + dev as usize,
                name,
                description: if major == 0 { format!("CUDA/ROCm, {sms} CUs") } else { format!("CUDA, sm_{major}{minor}, {sms} SMs") },
                // an AMD APU (the C++ side sets `minor` to 1): its memory is the system's
                dev_type: if major == 0 && minor == 1 { DeviceType::IntegratedGpu } else { DeviceType::Gpu },
                free_memory_bytes: free as u64,
                total_memory_bytes: total as u64,
            })
        })
        .collect()
}

/// Weight formats the CUDA kernels read as they are stored in the GGUF file.
pub fn native_formats() -> Vec<String> {
    NATIVE_KINDS
        .iter()
        .map(|&k| format!("{:?}", QuantType::from_gguf_type_id(k)))
        .collect()
}

pub struct CudaBackend {
    device: i32,
    name: String,
    /// Blackwell (sm_12x): the FP4 tensor cores read NVFP4 weights directly.
    fp4: bool,
    /// Compute capability as major * 10 + minor (0 when unknown).
    cc: u32,
    /// AMD GPU (HIP build of the kernels): no compute capability, but the Q4Z kernels of hip/hip_q4z.cu.
    rocm: bool,
    capabilities: BackendCapabilities,
    next_id: AtomicU64,
    perm_cache: std::sync::Mutex<std::collections::HashMap<Vec<u8>, DeviceBuffer>>,
    /// `ActDtype::code()` of the activation type streams and 4-bit weights are created for (`set_activation_dtype`).
    act: std::sync::atomic::AtomicU8,
}

impl CudaBackend {
    pub fn new(device: usize) -> Result<Self, BackendError> {
        #[cfg(feature = "hip")]
        crate::backend::hip_arch::prepare_runtime();
        #[cfg(feature = "hip")]
        crate::backend::hip_runtime::check().map_err(BackendError::DeviceNotFound)?;
        // SAFETY: plain query.
        let count = unsafe { fllm_cuda_device_count() };
        if count < 0 {
            return Err(BackendError::DeviceNotFound(format!("no CUDA driver: {}", last_error())));
        }
        if device >= count as usize {
            return Err(BackendError::DeviceNotFound(format!(
                "CUDA device {device} requested, {count} present"
            )));
        }
        // (by ordinal: a GPU left out of the list, see `list_devices`, must not shift the others)
        let info = list_devices(0).into_iter().find(|d| d.index == device).ok_or_else(|| {
            #[cfg(feature = "hip")]
            if let Some(reason) = crate::backend::hip_arch::unusable_reason(device) {
                return BackendError::DeviceNotFound(format!("AMD GPU {device} is present but not usable: {reason}"));
            }
            BackendError::DeviceNotFound(format!("CUDA device {device} cannot be queried"))
        })?;
        let cc = info
            .description
            .split("sm_")
            .nth(1)
            .and_then(|t| t.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|t| t.parse::<u32>().ok())
            .unwrap_or(0);
        let mut supported_quants: Vec<QuantType> = NATIVE_KINDS.iter().map(|&k| QuantType::from_gguf_type_id(k)).collect();
        // bitsandbytes NF4 / FP4 / int8 blocks are read as they are stored (cuda/bnb.cuh, decode16 in common.cuh)
        supported_quants.extend([QuantType::Nf4B64, QuantType::Nf4B128, QuantType::Fp4B64, QuantType::Fp4B128, QuantType::Int8Row]);
        // AMD GPUs (the HIP build of the kernels lists them as "CUDA/ROCm"): 4-bit weights run through hip/hip_q4z.cu
        let rocm = info.description.starts_with("CUDA/ROCm");
        if cc >= 75 || rocm {
            // 4-bit AWQ / GPTQ weights run through the Marlin GEMM of vLLM
            supported_quants.extend([QuantType::Q4Z32, QuantType::Q4Z64, QuantType::Q4Z128]);
        }
        if !rocm {
            // block-wise FP8 stays 8-bit on every NVIDIA GPU (FP32 GEMV; tensor cores for prompts from sm_75); the HIP build expands it to F16
            supported_quants.push(QuantType::Fp8Block);
        }
        if cc >= 75 && !rocm {
            // 8-bit GPTQ weights (Q8Z) run through the 8-bit Marlin GEMM of vLLM (symmetric ones; the others are expanded on upload)
            supported_quants.extend(QuantType::q8z_common());
        }
        if !rocm {
            // MLX affine group-quantized weights (cuda/mlx_affine.cu); AMD GPUs get them expanded to f16 by the decoder
            supported_quants.extend(QuantType::mlx_affine_common());
        }
        if cc >= 60 && !rocm {
            // packed ExLlamaV2 / ExLlamaV3 matrices: CUDA-core kernels (cuda/exl.cu); AMD and older GPUs get them expanded on upload
            supported_quants.extend([QuantType::Exl2, QuantType::Exl3]);
        }
        let capabilities = BackendCapabilities {
            name: info.name.clone(),
            supported_quants,
            supports_rms_norm: true,
            supports_grouped_rms_norm: true,
            supports_layer_norm: true,
            supports_rope: true,
            supports_swiglu: true,
            supports_geglu: true,
            supports_paged_attention: true,
            supports_kv_cache_write: true,
            supports_embedding_lookup: true,
            supports_device_sampling: false, // host fallback
            sample_on_device: true,
            supports_residual_add: true,
            supports_moe: !rocm && cc >= 75 && moe::moe_enabled(), // device routing, sorting and grouped GEMM (FLLM_CUDA_MOE=0 switches them off)
            max_batch_size: 4096,
            max_context: 1 << 20,
        };
        Ok(Self {
            device: device as i32,
            // sm_120 always (the FP4 kernels are in every binary that has the target); other 12.x (sm_121: DGX Spark) only when this binary has the cubin
            fp4: info.description.starts_with("CUDA, sm_120,")
                || (info.description.starts_with("CUDA, sm_12") && hopper_arch::nvfp4_mma_native(device as i32))
                || hopper_arch::nvfp4_sm100_native(device as i32),
            cc,
            rocm,
            name: info.name,
            capabilities,
            next_id: AtomicU64::new(1),
            perm_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            act: std::sync::atomic::AtomicU8::new(0),
        })
    }

    /// Whether the Marlin GEMM takes every batch of a `rows x cols` Q4_K weight, so that the plain blocks can stay off the device.
    /// Whether a weight for matrix products only stays in its GGUF blocks: a product of many rows unpacks the matrix once to FP16 and runs on
    /// cuBLASLt (T4: 42 TFLOP/s), while the Marlin GEMMs unpack it again for every block of rows (22 TFLOP/s).
    fn keeps_blocks(&self, quant_type: QuantType, rows: usize, cols: usize) -> bool {
        let block = match quant_type {
            QuantType::Q8_0 => 32,
            QuantType::Q4_K => 256,
            _ => return false,
        };
        // SAFETY: plain call; it loads cuBLASLt once.
        !self.rocm && !self.act().is_narrow() && rows.is_multiple_of(8) && cols.is_multiple_of(block) && unsafe { fllm_cuda_dequant_gemm_ready() } != 0
    }

    fn q4k_marlin_alone(&self, rows: usize, cols: usize) -> bool {
        !self.rocm
            && self.cc >= 75
            && rows.is_multiple_of(256)
            && cols.is_multiple_of(256)
            && !self.act().is_narrow()
            && is_marlin_q4k_enabled()
            && !is_exact_math()
    }

    fn act(&self) -> ActDtype {
        match self.act.load(Ordering::Relaxed) {
            1 => ActDtype::F16,
            2 => ActDtype::Bf16,
            _ => ActDtype::F32,
        }
    }

    fn alloc(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer.
        check(unsafe { fllm_cuda_malloc(self.device, &mut ptr, size) }).map_err(|e| match e {
            BackendError::DriverError(msg) => {
                BackendError::OutOfMemory { requested: size, available: 0 }.also_log(&msg)
            }
            other => other,
        })?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer::new(id, size, self.device as usize, Arc::new(CudaAlloc { ptr })))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_q4z(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        group: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        let groups = cols / group;
        let q4z_bytes = rows * groups * (group / 2 + 3);
        let (blocks_bytes, perm_buf) = if quant_type.is_q4zp() {
            let perm_bytes = cols * 4;
            if raw_bytes.len() != q4z_bytes + perm_bytes {
                return Err(invalid(format!(
                    "{name}: {} bytes are not {rows} x {cols} {quant_type:?} (expected {})",
                    raw_bytes.len(),
                    q4z_bytes + perm_bytes
                )));
            }
            let (b, p) = raw_bytes.split_at(q4z_bytes);
            let mut cache = self.perm_cache.lock().unwrap();
            let p_buf = if let Some(existing) = cache.get(p) {
                existing.clone()
            } else {
                let buf = self.alloc(perm_bytes)?;
                self.upload_sync(&buf, p)?;
                cache.insert(p.to_vec(), buf.clone());
                buf
            };
            (b, Some(p_buf))
        } else {
            if raw_bytes.len() != q4z_bytes {
                return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} {quant_type:?}", raw_bytes.len())));
            }
            (raw_bytes, None)
        };
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias does not have {rows} values")));
        }
        let (awq, scales, zeros) = super::q4z::marlin_arrays(blocks_bytes, rows, cols, group);
        let align = |v: usize| v.div_ceil(256) * 256;
        let scale_rows = rows.div_ceil(64) * 64;
        let qbytes = rows.div_ceil(8) * 8 * cols.div_ceil(8) * 4;
        let scale_at = align(qbytes);
        let zero_at = scale_at + align(groups * scale_rows * 2);
        let buffer = self.alloc(zero_at + groups * scale_rows / 2)?;
        {
            let staging = self.alloc(qbytes)?;
            // SAFETY: little-endian host; the u32 words are reinterpreted as their bytes.
            let awq_bytes = unsafe { std::slice::from_raw_parts(awq.as_ptr().cast::<u8>(), awq.len() * 4) };
            self.upload_sync(&staging, awq_bytes)?;
            // SAFETY: both buffers are live device allocations of the sizes the kernel reads and writes.
            check(unsafe {
                fllm_cuda_q4z_repack(self.device, dev_ptr(&staging)?.cast(), dev_ptr(&buffer)?.cast(), to_c(cols, "cols")?, to_c(rows, "rows")?)
            })?;
        }
        // BF16 activations: the Marlin kernels of that type read BF16 scales (same order, same positions)
        let bf16_scales = self.act() == ActDtype::Bf16;
        let scale_bytes: Vec<u8> = scales
            .iter()
            .flat_map(|&v| if bf16_scales { half::bf16::from_f32(half::f16::from_bits(v).to_f32()).to_bits() } else { v }.to_le_bytes())
            .collect();
        self.upload_sync(&buffer.slice(scale_at, scale_bytes.len())?, &scale_bytes)?;
        // SAFETY: little-endian host; the u32 words are reinterpreted as their bytes.
        let zero_bytes = unsafe { std::slice::from_raw_parts(zeros.as_ptr().cast::<u8>(), zeros.len() * 4) };
        self.upload_sync(&buffer.slice(zero_at, zero_bytes.len())?, zero_bytes)?;
        let bias = match bias {
            Some(b) => {
                let buf = self.alloc(b.len() * 4)?;
                let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_sync(&buf, &raw)?;
                Some(buf)
            }
            None => None,
        };
        Ok(DeviceWeight {
            name: name.to_string(),
            buffer,
            quant_type,
            rows,
            cols,
            bias,
            scale: 1.0,
            perm: perm_buf,
        })
    }

    /// NVFP4 weights on GPUs without FP4 tensor cores: vLLM's Marlin W4A16 path (see `upload_q4z`): Marlin tiles, the scales in the
    /// S0E5M3 form, then one float, the per-tensor factor times 2^7.
    fn upload_nvfp4_marlin(
        &self,
        name: &str,
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        scale: f32,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias does not have {rows} values")));
        }
        log_once(
            "cuda-nvfp4-marlin",
            &format!("NVFP4 weights run through the Marlin W4A16 kernel on this GPU (first: {name})"),
        );
        let (words, scales) = super::q4z::nvfp4_marlin_arrays(raw_bytes, rows, cols);
        let align = |v: usize| v.div_ceil(256) * 256;
        let qbytes = rows * cols / 2;
        let scale_at = align(qbytes);
        let global_at = scale_at + align(cols / 16 * rows);
        let buffer = self.alloc(global_at + 16)?;
        {
            let staging = self.alloc(qbytes)?;
            // SAFETY: little-endian host; the u32 words are reinterpreted as their bytes.
            let word_bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
            self.upload_sync(&staging, word_bytes)?;
            // SAFETY: both buffers are live device allocations of the sizes the kernel reads and writes.
            check(unsafe {
                fllm_cuda_gptq_repack(self.device, dev_ptr(&staging)?.cast(), dev_ptr(&buffer)?.cast(), to_c(cols, "cols")?, to_c(rows, "rows")?)
            })?;
        }
        self.upload_sync(&buffer.slice(scale_at, scales.len())?, &scales)?;
        let mut global = [0u8; 16];
        global[..4].copy_from_slice(&(scale * 128.0).to_le_bytes());
        self.upload_sync(&buffer.slice(global_at, 16)?, &global)?;
        let bias = match bias {
            Some(b) => {
                let buf = self.alloc(b.len() * 4)?;
                let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_sync(&buf, &raw)?;
                Some(buf)
            }
            None => None,
        };
        Ok(DeviceWeight { name: name.to_string(), buffer, quant_type: QuantType::Nvfp4Marlin, rows, cols, bias, scale: 1.0, perm: None })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_q8_marlin_words(
        &self,
        name: &str,
        words: &[u32],
        scales: &[u16],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        groups: usize,
        bias: Option<&[f32]>,
        perm: Option<DeviceBuffer>,
    ) -> Result<DeviceWeight, BackendError> {
        let align = |v: usize| v.div_ceil(256) * 256;
        let qbytes = rows * cols;
        let scale_at = align(qbytes);
        let buffer = self.alloc(scale_at + groups * rows * 2)?;
        {
            let staging = self.alloc(qbytes)?;
            // SAFETY: little-endian host; the u32 words are reinterpreted as their bytes.
            let words_bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
            self.upload_sync(&staging, words_bytes)?;
            // SAFETY: both buffers are live device allocations of the sizes the kernel reads and writes.
            check(unsafe {
                fllm_cuda_fp8_marlin_repack(self.device, dev_ptr(&staging)?.cast(), dev_ptr(&buffer)?.cast(), to_c(cols, "cols")?, to_c(rows, "rows")?)
            })?;
        }
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_sync(&buffer.slice(scale_at, scale_bytes.len())?, &scale_bytes)?;
        let bias = match bias {
            Some(b) => {
                let buf = self.alloc(b.len() * 4)?;
                let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_sync(&buf, &raw)?;
                Some(buf)
            }
            None => None,
        };
        Ok(DeviceWeight { name: name.to_string(), buffer, quant_type, rows, cols, bias, scale: 1.0, perm })
    }

    /// 8-bit GPTQ weights (Q8Z / Q8ZP): vLLM's 8-bit Marlin GEMM (`uint8b128`). Marlin tiles of the codes, then the fp16 group scales in the Marlin order.
    /// `None` when the zero points cannot be shifted to 128 cleanly.
    #[allow(clippy::too_many_arguments)]
    fn upload_q8z(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        group: usize,
        bias: Option<&[f32]>,
    ) -> Result<Option<DeviceWeight>, BackendError> {
        let groups = cols / group;
        let q8z_bytes = rows * groups * (group + 3);
        let (blocks_bytes, perm_buf) = if quant_type.is_q8zp() {
            let perm_bytes = cols * 4;
            if raw_bytes.len() != q8z_bytes + perm_bytes {
                return Err(invalid(format!(
                    "{name}: {} bytes are not {rows} x {cols} {quant_type:?} (expected {})",
                    raw_bytes.len(),
                    q8z_bytes + perm_bytes
                )));
            }
            let (b, p) = raw_bytes.split_at(q8z_bytes);
            let mut cache = self.perm_cache.lock().unwrap();
            let p_buf = if let Some(existing) = cache.get(p) {
                existing.clone()
            } else {
                let buf = self.alloc(perm_bytes)?;
                self.upload_sync(&buf, p)?;
                cache.insert(p.to_vec(), buf.clone());
                buf
            };
            (b, Some(p_buf))
        } else {
            if raw_bytes.len() != q8z_bytes {
                return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} {quant_type:?} (expected {q8z_bytes})", raw_bytes.len())));
            }
            (raw_bytes, None)
        };
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias does not have {rows} values")));
        }
        let Some((words, scales)) = super::q4z::q8z_marlin_arrays(blocks_bytes, rows, cols, group) else {
            return Ok(None);
        };
        self.upload_q8_marlin_words(name, &words, &scales, QuantType::q8z_marlin_quant(group), rows, cols, groups, bias, perm_buf)
            .map(Some)
    }

    fn upload_q8_0_marlin(
        &self,
        name: &str,
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<Option<DeviceWeight>, BackendError> {
        let groups = cols / 32;
        if raw_bytes.len() != rows * groups * 34 {
            return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} Q8_0", raw_bytes.len())));
        }
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias does not have {rows} values")));
        }
        let Some((words, scales)) = super::q4z::q8_0_marlin_arrays(raw_bytes, rows, cols) else {
            return Ok(None);
        };
        self.upload_q8_marlin_words(name, &words, &scales, QuantType::q8z_marlin_quant(32), rows, cols, groups, bias, None)
            .map(Some)
    }

    fn upload_q8_0_raw(
        &self,
        name: &str,
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        if !cols.is_multiple_of(32) || raw_bytes.len() != rows * (cols / 32) * 34 {
            return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} Q8_0", raw_bytes.len())));
        }
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias has {} values for {rows} rows", bias.map_or(0, <[f32]>::len))));
        }
        let converted = q8_0_device_layout(raw_bytes, rows, cols);
        let buffer = self.alloc(converted.len())?;
        self.upload_sync(&buffer, &converted)?;
        let bias = match bias {
            Some(b) => {
                let buf = self.alloc(b.len() * 4)?;
                let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_sync(&buf, &raw)?;
                Some(buf)
            }
            None => None,
        };
        Ok(DeviceWeight {
            name: name.to_string(),
            buffer,
            quant_type: QuantType::Q8_0,
            rows,
            cols,
            bias,
            scale: 1.0,
            perm: None,
        })
    }

    fn upload_fp8_marlin(
        &self,
        name: &str,
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        let qbytes = rows * cols;
        let expected_bytes = qbytes + rows * 2;
        if raw_bytes.len() != expected_bytes {
            return Err(invalid(format!(
                "{name}: {} bytes are not {rows} x {cols} FP8M (expected {expected_bytes})",
                raw_bytes.len()
            )));
        }
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias does not have {rows} values")));
        }
        let (weight_bytes, scale_raw) = raw_bytes.split_at(qbytes);
        let words = super::q4z::fp8_marlin_words(weight_bytes, rows, cols);
        let scales = super::q4z::fp8_marlin_scales(scale_raw, rows);
        let align = |v: usize| v.div_ceil(256) * 256;
        let scale_at = align(qbytes);
        let buffer = self.alloc(scale_at + rows * 2)?;
        {
            let staging = self.alloc(qbytes)?;
            let words_bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
            self.upload_sync(&staging, words_bytes)?;
            check(unsafe {
                fllm_cuda_fp8_marlin_repack(self.device, dev_ptr(&staging)?.cast(), dev_ptr(&buffer)?.cast(), to_c(cols, "cols")?, to_c(rows, "rows")?)
            })?;
        }
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_sync(&buffer.slice(scale_at, scale_bytes.len())?, &scale_bytes)?;
        let bias_buf = if let Some(b) = bias {
            let buf = self.alloc(rows * 4)?;
            let bytes = unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u8>(), rows * 4) };
            self.upload_sync(&buf, bytes)?;
            Some(buf)
        } else {
            None
        };
        Ok(DeviceWeight {
            name: name.to_string(),
            quant_type: QuantType::Fp8Marlin,
            rows,
            cols,
            buffer,
            bias: bias_buf,
            scale: 1.0,
            perm: None,
        })
    }

    fn upload_sync(&self, dst: &DeviceBuffer, src: &[u8]) -> Result<(), BackendError> {
        if self.upload_filled(dst, src.len(), &|at, out| out.copy_from_slice(&src[at..at + out.len()]))? {
            return Ok(());
        }
        // SAFETY: `dst` holds at least `src.len()` bytes (callers size it from `src`).
        check(unsafe { fllm_cuda_h2d_sync(self.device, dev_ptr(dst)? as *mut c_void, src.as_ptr().cast(), src.len()) })
    }
}

/// Device facts an expert host conversion reads without a device call (compute capability, ROCm
/// build, FP4 tensor cores, activation type and the Marlin switches). Split out of `CudaBackend`
/// so the conversion functions are plain Rust and testable without a card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CudaExpertFacts {
    pub cc: u32,
    pub rocm: bool,
    pub fp4: bool,
    pub bf16_act: bool,
    pub marlin_q4k: bool,
    pub marlin_q8: bool,
    pub exact: bool,
    pub bf16_as_f16: bool,
}

impl CudaExpertFacts {
    fn of(backend: &CudaBackend) -> Self {
        Self {
            cc: backend.cc,
            rocm: backend.rocm,
            fp4: backend.fp4,
            bf16_act: backend.act() == ActDtype::Bf16,
            marlin_q4k: is_marlin_q4k_enabled(),
            marlin_q8: !std::env::var("FLLM_Q8_0_MARLIN").is_ok_and(|v| v.trim() == "0") && !is_exact_math() && hopper_fp8::int8_gemm_mode() != 1,
            exact: is_exact_math(),
            bf16_as_f16: !std::env::var("FLLM_BF16_AS_F16").is_ok_and(|v| v.trim() == "0"),
        }
    }
}

/// The outcome of the host part of an expert upload: the device type, the device bytes, any
/// extra bytes (a permutation or an FP32 scale table), and the tensor scale the device weight
/// carries. Whether the upload needs a repack step on the device is part of the typed result
/// (`ExpertHostPart::NeedsRepack`), never of an error message.
#[derive(Clone, Debug)]
pub(crate) struct CudaExpertHostPart {
    pub quant_type: QuantType,
    pub bytes: Vec<u8>,
    pub extra: Option<Vec<u8>>,
    pub scale: f32,
    pub perm_bytes: Option<Vec<u8>>,
}

/// Typed result of the host part: converted bytes, or a format whose upload needs a repack
/// kernel on the device (a Marlin shadow). A promotion refuses the second; the first upload
/// runs the repack in stream order.
#[derive(Clone, Debug)]
pub(crate) enum ExpertHostPart {
    Converted(Box<CudaExpertHostPart>),
    NeedsRepack,
}

fn expert_shape_err(name: &str, raw_len: usize, rows: usize, cols: usize, quant_type: QuantType) -> BackendError {
    invalid(format!("{name}: {raw_len} bytes are not {rows} x {cols} {quant_type:?}"))
}

/// Whether the grouped MoE Marlin packing of Q4Z experts is switched off (`FLLM_MOE_MARLIN`),
/// read the same way by the arena upload and by the host conversion.
pub(crate) fn marlin_q4z_disabled() -> bool {
    matches!(std::env::var("FLLM_MOE_MARLIN").ok().as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Total bytes of one Q4Z expert in Marlin words layout (`cuda/moe_marlin.cu` `mm_offsets`).
pub(crate) fn q4z_marlin_bytes_host(rows: usize, cols: usize, group: usize) -> usize {
    let align256 = |v: usize| v.div_ceil(256) * 256;
    let b_bytes = cols * rows / 2;
    let groups = cols / group;
    let s_off = b_bytes;
    let z_off = s_off + align256(groups * rows * 2);
    z_off + align256(groups * (rows / 8) * 4)
}

/// Pack one Q4Z expert on the host into the Marlin words layout the grouped kernels read
/// (`cuda/moe_marlin.cu`: `moe_q4z_to_marlin_b_kernel` and `moe_q4z_to_marlin_sz_kernel`).
/// Requires `rows % 64 == 0`, `cols % 128 == 0`, `group` in {32, 64, 128}.
pub(crate) fn q4z_marlin_pack_host(raw: &[u8], rows: usize, cols: usize, group: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let block = group / 2 + 3;
    let row_bytes = (cols / group) * block;
    let align256 = |v: usize| v.div_ceil(256) * 256;
    let total = q4z_marlin_bytes_host(rows, cols, group);
    let mut out = vec![0u8; total];
    let b_bytes = cols * rows / 2;
    let groups = cols / group;
    let s_off = b_bytes;
    let z_off = s_off + align256(groups * rows * 2);
    let nib = |row: usize, k: usize| -> u32 {
        let blk = k / group;
        let off = k % group;
        let b = raw[row * row_bytes + blk * block + (off >> 1)];
        if off & 1 != 0 { (b >> 4) as u32 } else { (b & 15) as u32 }
    };
    let n_tiles = rows / 64;
    // B plane: uint4 words at ((kt * n_tiles + nt) * 32 + lane), lane = threadIdx.x of the kernel.
    out[..b_bytes].par_chunks_mut(16).enumerate().for_each(|(word_idx, dst)| {
        let lane = word_idx % 32;
        let within = word_idx / 32;
        let nt = within % n_tiles;
        let kt = within / n_tiles;
        let k0 = kt * 16 + (lane & 3) * 2;
        let mut words = [0u32; 4];
        for (w, slot) in words.iter_mut().enumerate() {
            let c = nt * 64 + w * 16 + (lane >> 2);
            *slot = nib(c, k0)
                | (nib(c, k0 + 8) << 4)
                | (nib(c + 8, k0) << 8)
                | (nib(c + 8, k0 + 8) << 12)
                | (nib(c, k0 + 1) << 16)
                | (nib(c, k0 + 9) << 20)
                | (nib(c + 8, k0 + 1) << 24)
                | (nib(c + 8, k0 + 9) << 28);
        }
        for (i, wd) in words.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&wd.to_le_bytes());
        }
    });
    // Scales plane: one run of 64 values per tile, all tiles of a group behind each other.
    out[s_off..s_off + groups * rows * 2].par_chunks_mut(128).enumerate().for_each(|(run, dst)| {
        let (g, nt) = (run / n_tiles, run % n_tiles);
        for (idx, value) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let row = nt * 64 + (idx >> 3) + 8 * (idx & 7);
            let src = row * row_bytes + g * block + group / 2;
            value.copy_from_slice(&raw[src..src + 2]);
        }
    });
    // Zeros plane: one run of 8 words per tile, in the order of the scales; a word holds the zero points of 8 rows.
    const INTERLEAVE: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    out[z_off..z_off + groups * (rows / 8) * 4].par_chunks_mut(32).enumerate().for_each(|(run, dst)| {
        let (g, nt) = (run / n_tiles, run % n_tiles);
        for (idx, value) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut word = 0u32;
            for (i, &inter) in INTERLEAVE.iter().enumerate() {
                let row = nt * 64 + idx + 8 * inter;
                word |= u32::from(raw[row * row_bytes + g * block + group / 2 + 2] & 15) << (4 * i);
            }
            *value = word.to_le_bytes();
        }
    });
    out
}

/// The host part of the CUDA expert upload, mirroring `upload_expert_weight` branch for branch
/// (54f3650): file bytes, type, shape and scale -> device bytes and device type, with no device call except
/// the plain shape queries (`fllm_cuda_q4z_supported` and friends are host predicates over the
/// shape and the device's compute capability). First upload and promotion both use this part, so
/// they cannot differ. Where the upload needs a repack kernel on the device the result is
/// `NeedsRepack` and the caller decides: the first upload runs the repack, a promotion refuses
/// the shadow and the layer stays unslotted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_expert_host_part(
    facts: &CudaExpertFacts,
    name: &str,
    raw_bytes: &[u8],
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
    _scale: f32,
    _input_scale: f32,
) -> Result<ExpertHostPart, BackendError> {
    let kind = quant_type.to_gguf_type_id();
    let ok = |bytes: Vec<u8>, device_type: QuantType| -> Result<ExpertHostPart, BackendError> {
        Ok(ExpertHostPart::Converted(Box::new(CudaExpertHostPart { quant_type: device_type, bytes, extra: None, scale: 1.0, perm_bytes: None })))
    };
    let refuse = |_why: &str| -> Result<ExpertHostPart, BackendError> { Ok(ExpertHostPart::NeedsRepack) };
    if let Some(b) = bias {
        if b.len() != rows {
            return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len())));
        }
    }
    // BF16 on a GPU below sm_80 is stored as FP16 (same size).
    if quant_type == QuantType::BF16 && !facts.rocm && facts.cc < 80 && facts.bf16_as_f16 && raw_bytes.len() == rows * cols * 2 {
        return ok(super::bf16_bytes_as_f16(raw_bytes), QuantType::F16);
    }
    // FP8B: the tensor as stored, except the HIP build and the unaligned case expand to F16.
    if fllm_gguf_probe::fp8b_type(kind) {
        if facts.rocm {
            let values = crate::compute::dequantize(raw_bytes, kind, rows * cols).map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
            return ok(values.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect(), QuantType::F16);
        }
        let layout = fllm_gguf_probe::Fp8bLayout::parse(kind, raw_bytes).map_err(|e| invalid(format!("{name}: {e}")))?;
        if layout.slabs != 1 || layout.rows != rows || layout.cols != cols {
            return Err(invalid(format!(
                "{name}: the FP8B tensor holds {} matrices of {} x {}, a single {rows} x {cols} matrix was expected",
                layout.slabs, layout.rows, layout.cols
            )));
        }
        if !(rows * cols).is_multiple_of(4) {
            let values = crate::compute::dequantize(raw_bytes, kind, rows * cols).map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
            return ok(values.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect(), QuantType::F16);
        }
        return ok(raw_bytes.to_vec(), quant_type);
    }
    // FP8M: W8A8 on sm_89+ (raw bytes plus FP32 row scales in the extra buffer), the Marlin
    // repack where the kernel takes the shape, block FP8 otherwise, Q5_K or F32 where nothing fits.
    if quant_type == QuantType::Fp8Marlin {
        let qbytes = rows * cols;
        if raw_bytes.len() != qbytes + rows * 2 {
            return Err(expert_shape_err(name, raw_bytes.len(), rows, cols, quant_type));
        }
        let w8a8 = !facts.rocm
            && facts.cc >= 89
            && !facts.exact
            && rows > 0
            && cols > 0
            && cols.is_multiple_of(128)
            && std::env::var("FLLM_FP8_GEMM").map_or(true, |v| v.trim() != "0");
        if w8a8 {
            let scale_raw = &raw_bytes[qbytes..];
            let scales: Vec<u8> = scale_raw.as_chunks::<2>().0.iter().flat_map(|c| half::f16::from_le_bytes(*c).to_f32().to_le_bytes()).collect();
            return Ok(ExpertHostPart::Converted(Box::new(CudaExpertHostPart { quant_type: QuantType::Fp8Marlin, bytes: raw_bytes.to_vec(), extra: Some(scales), scale: 1.0, perm_bytes: None })));
        }
        let marlin_ok = !facts.rocm && facts.cc >= 75 && cols.is_multiple_of(128) && rows.is_multiple_of(128);
        if marlin_ok {
            return refuse("FP8M (Marlin W8A16)");
        }
        if !facts.rocm {
            if let Some((block_kind, block_bytes)) = crate::cpu_fp8::fp8m_as_fp8b(raw_bytes, rows, cols) {
                return ok(block_bytes, QuantType::from_gguf_type_id(block_kind));
            }
        }
        // AMD, or too wide for a tile: requantized or expanded by the last branches of this function
    }
    // Q8_0 expert path (old `upload_expert_weight`, 54f3650): every shape with cols % 32 == 0
    // outside ROCm goes through `upload_q8_0_raw` (the padded device layout), whatever the shape;
    // the Marlin branch of `upload_weight` is dense-only and never taken for an expert.
    if quant_type == QuantType::Q8_0 && !facts.rocm && cols.is_multiple_of(32) {
        if raw_bytes.len() != rows * (cols / 32) * 34 {
            return Err(expert_shape_err(name, raw_bytes.len(), rows, cols, quant_type));
        }
        return ok({ let mut v = q8_0_device_layout(raw_bytes, rows, cols); v.resize(v.len().max(1).div_ceil(256) * 256, 0); v }, QuantType::Q8_0);
    }
    // 8-bit GPTQ (Q8Z, not permuted): the old expert path kept the raw blocks for every shape
    // with cols % group == 0 outside ROCm (`upload_expert_weight` at 54f3650, raw_only arm);
    // the Marlin branch of `upload_weight` is dense-only. Permuted Q8ZP needs the repack.
    if let Some(group) = quant_type.q8z_group() {
        let q8z_len = rows * (cols / group) * (group + 3);
        if quant_type.is_q8zp() {
            if raw_bytes.len() != q8z_len + cols * 4 {
                return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} {quant_type:?} (expected {})", raw_bytes.len(), q8z_len + cols * 4)));
            }
            return refuse("Q8ZP");
        }
        if raw_bytes.len() != q8z_len {
            return Err(expert_shape_err(name, raw_bytes.len(), rows, cols, quant_type));
        }
        if !facts.rocm && cols.is_multiple_of(group) {
            let stride = raw_bytes.len().max(1).div_ceil(256) * 256;
            let mut padded = vec![0u8; stride];
            padded[..raw_bytes.len()].copy_from_slice(raw_bytes);
            return ok(padded, quant_type);
        }
        let values = crate::compute::dequantize(raw_bytes, kind, rows * cols).map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
        return ok(values.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect(), QuantType::F16);
    }
    // 4-bit AWQ/GPTQ (Q4Z): the old expert path (`upload_expert_weight` at 54f3650) keeps the
    // raw blocks only where the grouped GEMM runs them (`moe_grouped_supported`); otherwise the
    // dense `upload_weight` branch runs the Marlin repack, which a promotion cannot do, so the
    // host part refuses it and the first upload takes the old way. The permuted Q4ZP always needs the repack.
    if let Some(group) = quant_type.q4z_group() {
        if quant_type.is_q4zp() || quant_type == QuantType::Nvfp4Marlin {
            return refuse("Q4ZP / NVFP4 Marlin words as a file type");
        }
        let q4z_bytes = rows * (cols / group) * (group / 2 + 3);
        if raw_bytes.len() != q4z_bytes {
            return Err(expert_shape_err(name, raw_bytes.len(), rows, cols, quant_type));
        }
        let grouped_ok = !facts.rocm && facts.cc >= 75 && moe::grouped_supported(facts.cc, quant_type, cols, 16);
        if grouped_ok {
            if facts.cc >= 75 && rows.is_multiple_of(64) && cols.is_multiple_of(128) && cols.is_multiple_of(group) && matches!(group, 32 | 64 | 128) && !marlin_q4z_disabled() {
                let mut bytes = q4z_marlin_pack_host(raw_bytes, rows, cols, group);
                bytes.resize(bytes.len().max(1).div_ceil(256) * 256, 0);
                let device_type = match group {
                    32 => QuantType::Other(0x8000_0110),
                    64 => QuantType::Other(0x8000_0111),
                    _ => QuantType::Other(0x8000_0112),
                };
                return Ok(ExpertHostPart::Converted(Box::new(CudaExpertHostPart { quant_type: device_type, bytes, extra: None, scale: 1.0, perm_bytes: None })));
            }
            let stride = raw_bytes.len().max(1).div_ceil(256) * 256;
            let mut padded = vec![0u8; stride];
            padded[..raw_bytes.len()].copy_from_slice(raw_bytes);
            return Ok(ExpertHostPart::Converted(Box::new(CudaExpertHostPart { quant_type, bytes: padded, extra: None, scale: 1.0, perm_bytes: None })));
        }
        return refuse("Q4Z Marlin");
    }
    // NVFP4: the first upload folds the tensor scale into the device weight (`upload_weight_scaled`
    // at 54f3650 passes 1.0 here for an expert, and the scale tables carry the scale too), while a
    // promotion would convert with the tensor scale and scale twice; without FP4 tensor cores the
    // old way expands through `upload_weight`, which the host part does not mirror. Refused for the
    // cache; the first upload takes the old way.
    if quant_type == QuantType::NvFp4 {
        // The arena packs NVFP4 raw; a first upload folds the tensor scale without FP4 cores
        // (F16 expansion) or through the Marlin words kernel, so no single host layout matches
        // every upload. Refused for slots; the layer stays unslotted.
        return refuse("NVFP4 (tensor scale)");
    }
    // MLX affine: three planes on the device, refused where the shape does not fit.
    if let Some(m) = quant_type.mlx_affine() {
        // no native MLX kernels on AMD, as in `upload_weight`: the decoder expands the weights before the upload
        if facts.rocm || !super::mlx::device_shape_ok(m, rows, cols) {
            return Err(BackendError::UnsupportedQuant(quant_type));
        }
        let bytes = super::mlx::device_planes(raw_bytes, m, rows, cols).map_err(|e| invalid(format!("{name}: {e}")))?;
        return ok(bytes, quant_type);
    }
    // IQ4_NL / IQ4_XS run as IQ4_NL blocks in the legacy device layout; MXFP4 through the same grid.
    if (kind == 20 && cols.is_multiple_of(32)) || (kind == 23 && cols.is_multiple_of(256)) {
        let blocks = rows * cols / 32;
        let nl = if kind == 20 { raw_bytes.to_vec() } else { iq4_xs_to_nl(raw_bytes, rows * cols / 256) };
        if nl.len() != blocks * 18 {
            return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} {quant_type:?}", raw_bytes.len())));
        }
        return ok({ let mut v = legacy_device_layout(&nl, rows, cols, 2); v.resize(v.len().max(1).div_ceil(256) * 256, 0); v }, QuantType::IQ4_NL);
    }
    if kind == 39 && cols.is_multiple_of(32) {
        if raw_bytes.len() != rows * (cols / 32) * 17 {
            return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} MXFP4", raw_bytes.len())));
        }
        return ok({ let mut v = legacy_device_layout(&mxfp4_to_nl(raw_bytes), rows, cols, 2); v.resize(v.len().max(1).div_ceil(256) * 256, 0); v }, QuantType::Mxfp4);
    }
    if matches!(quant_type, QuantType::Exl2 | QuantType::Exl3) && facts.cc >= 60 && !facts.rocm {
        crate::cpu_exl::validate(raw_bytes, kind, rows, cols).map_err(|e| invalid(format!("{name}: {e}")))?;
        return ok(raw_bytes.to_vec(), quant_type);
    }
    if NATIVE_KINDS.contains(&kind) || (kind == 40 && facts.fp4) || quant_type.is_bnb() {
        let (block, width) = (quant_type.block_size(), quant_type.block_bytes());
        if block == 0 || !cols.is_multiple_of(block) || raw_bytes.len() != rows * (cols / block) * width {
            return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} {quant_type:?}", raw_bytes.len())));
        }
        if kind == 14 {
            let blocks = raw_bytes.len() / 210;
            let mut padded = vec![0u8; blocks * 224];
            for b in 0..blocks {
                padded[b * 224..b * 224 + 210].copy_from_slice(&raw_bytes[b * 210..(b + 1) * 210]);
            }
            padded.resize(padded.len().max(1).div_ceil(256) * 256, 0);
            return ok(padded, quant_type);
        }
        if matches!(kind, 2 | 3 | 6 | 7) && cols.is_multiple_of(32) {
            return ok({ let mut v = legacy_device_layout(raw_bytes, rows, cols, kind); v.resize(v.len().max(1).div_ceil(256) * 256, 0); v }, quant_type);
        }
        if kind == 8 && cols.is_multiple_of(32) {
            return ok({ let mut v = q8_0_device_layout(raw_bytes, rows, cols); v.resize(v.len().max(1).div_ceil(256) * 256, 0); v }, quant_type);
        }
        if kind == 12 || kind == 34 || kind == 35 {
            // The slot holds the raw blocks only: the grouped and decode kernels of a slotted layer
            // read them, and the prompt Marlin shadow is a dense-only extra the slot path never
            // reads. Staging the shadow would only waste host time and uploads.
            let stride = raw_bytes.len().max(1).div_ceil(256) * 256;
            let mut padded = vec![0u8; stride];
            padded[..raw_bytes.len()].copy_from_slice(raw_bytes);
            return ok(padded, quant_type);
        }
        {
            let stride = raw_bytes.len().max(1).div_ceil(256) * 256;
            let mut padded = vec![0u8; stride];
            padded[..raw_bytes.len()].copy_from_slice(raw_bytes);
            return ok(padded, quant_type);
        }
    }
    // The terminal branches of old `upload_weight` (54f3650): requantize to Q5_K where cols is a
    // multiple of 256, else expand to F32. NVFP4 never reaches here (refused above).
    if cols.is_multiple_of(256) {
        use rayon::prelude::*;
        let values = crate::compute::dequantize(raw_bytes, kind, rows * cols).map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
        let row_bytes = cols / 256 * 176;
        let mut out = vec![0u8; rows * row_bytes];
        out.par_chunks_mut(row_bytes).zip(values.par_chunks(cols)).for_each(|(dst, src)| {
            let mut row = Vec::with_capacity(row_bytes);
            fllm_checkpoint::quantize_row(fllm_checkpoint::QType::Q5K, src, &mut row);
            dst.copy_from_slice(&row);
        });
        return ok(out, QuantType::Q5_K);
    }
    let values = crate::compute::dequantize(raw_bytes, kind, rows * cols).map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
    Ok(ExpertHostPart::Converted(Box::new(CudaExpertHostPart {
        quant_type: QuantType::F32,
        bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        extra: None,
        scale: 1.0,
        perm_bytes: None,
    })))
}

/// Exact device bytes of [`cuda_expert_host_part`] for every format that needs no repack kernel,
/// from the shape alone. `None` for a format the host part refuses (the planner then applies the
/// same refusal at load).
pub(crate) fn cuda_expert_device_bytes(facts: &CudaExpertFacts, quant_type: QuantType, rows: usize, cols: usize) -> Option<u64> {
    let kind = quant_type.to_gguf_type_id();
    match quant_type {
        QuantType::F32 => Some((rows as u64).saturating_mul(cols as u64).saturating_mul(4)),
        QuantType::F16 | QuantType::BF16 => { let raw = (rows as u64).saturating_mul(cols as u64).saturating_mul(2); Some(raw.max(1).div_ceil(256).saturating_mul(256)) }
        QuantType::Q4_K => {
            let raw = (rows as u64).saturating_mul(cols.div_ceil(256) as u64).saturating_mul(144);
            Some(raw.max(1).div_ceil(256).saturating_mul(256))
        }
        QuantType::Q8_0 => {
            // Old expert path: raw padded layout for every cols % 32 == 0 shape outside ROCm.
            if !facts.rocm && cols.is_multiple_of(32) {
                let raw = (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(34);
                Some(raw.max(1).div_ceil(256).saturating_mul(256))
            } else {
                Some(super::default_device_weight_bytes(quant_type, rows, cols))
            }
        }
        QuantType::Q6_K if cols.is_multiple_of(256) => { let raw = (rows as u64).saturating_mul((cols / 256) as u64).saturating_mul(224); Some(raw.max(1).div_ceil(256).saturating_mul(256)) }
        QuantType::Q4_0 | QuantType::Q4_1 | QuantType::Q5_0 | QuantType::Q5_1 if cols.is_multiple_of(32) => {
            let raw = (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(quant_type.block_bytes() as u64);
            Some(raw.max(1).div_ceil(256).saturating_mul(256))
        }
        QuantType::IQ4_NL if cols.is_multiple_of(32) => { let raw = (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(18); Some(raw.max(1).div_ceil(256).saturating_mul(256)) }
        QuantType::IQ4_XS if cols.is_multiple_of(256) => { let raw = (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(18); Some(raw.max(1).div_ceil(256).saturating_mul(256)) }
        QuantType::Mxfp4 if cols.is_multiple_of(32) => { let raw = (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(18); Some(raw.max(1).div_ceil(256).saturating_mul(256)) }
        QuantType::NvFp4 => None,
        QuantType::Fp8Marlin => {
            if !facts.rocm && facts.cc >= 89 && !facts.exact && cols.is_multiple_of(128) && rows > 0 {
                Some((rows as u64).saturating_mul(cols as u64).saturating_add((rows as u64).saturating_mul(2)))
            } else if !facts.rocm && facts.cc >= 75 && cols.is_multiple_of(128) && rows.is_multiple_of(128) {
                None
            } else if let Some(layout) = fllm_gguf_probe::fp8b_type_id(1, cols.next_power_of_two())
                .filter(|_| !facts.rocm)
                .and_then(|id| fllm_gguf_probe::Fp8bLayout::new(id, cols, rows, 1))
            {
                // `fp8m_as_fp8b`: codes, one FP32 scale per row and the trailer
                Some(layout.total_len() as u64)
            } else if cols.is_multiple_of(256) {
                Some((rows as u64).saturating_mul((cols / 256) as u64).saturating_mul(176))
            } else {
                Some((rows as u64).saturating_mul(cols as u64).saturating_mul(4))
            }
        }
        _ => {
            if let Some(group) = quant_type.q8z_group() {
                if quant_type.is_q8zp() {
                    // Permuted Q8ZP needs the repack (dense `upload_weight` branch).
                    return None;
                }
                // Non-permuted Q8Z experts keep the raw blocks for every cols % group == 0 shape.
                if facts.rocm {
                    Some((rows as u64).saturating_mul(cols as u64).saturating_mul(2))
                } else if cols.is_multiple_of(group) {
                    let raw = (rows as u64).saturating_mul((cols / group) as u64).saturating_mul((group + 3) as u64);
                    Some(raw.max(1).div_ceil(256).saturating_mul(256))
                } else {
                    Some((rows as u64).saturating_mul(cols as u64).saturating_mul(2))
                }
            } else if let Some(group) = quant_type.q4z_group() {
                if quant_type == QuantType::Nvfp4Marlin || quant_type.is_q4zp() {
                    return None;
                }
                let grouped_ok = !facts.rocm && facts.cc >= 75 && moe::grouped_supported(facts.cc, quant_type, cols, 16);
                if grouped_ok {
                    if facts.cc >= 75 && rows.is_multiple_of(64) && cols.is_multiple_of(128) && cols.is_multiple_of(group) && matches!(group, 32 | 64 | 128) && !marlin_q4z_disabled() {
                        let m = q4z_marlin_bytes_host(rows, cols, group) as u64;
                        Some(m.max(1).div_ceil(256).saturating_mul(256))
                    } else {
                        let raw = (rows as u64).saturating_mul((cols / group) as u64).saturating_mul((group / 2 + 3) as u64);
                        Some(raw.max(1).div_ceil(256).saturating_mul(256))
                    }
                } else {
                    // Dense Q4Z experts take the Marlin repack on the old way; refused for slots.
                    None
                }
            } else if quant_type.mlx_affine().is_some() {
                let m = quant_type.mlx_affine().unwrap();
                if !facts.rocm && super::mlx::device_shape_ok(m, rows, cols) {
                    Some(super::mlx::planes(m, rows, cols).total as u64)
                } else {
                    None
                }
            } else if fllm_gguf_probe::fp8b_type(kind) {
                if facts.rocm || !(rows * cols).is_multiple_of(4) {
                    Some((rows as u64).saturating_mul(cols as u64).saturating_mul(2))
                } else {
                    // codes, scales and trailer as in the file
                    fllm_gguf_probe::Fp8bLayout::new(kind, cols, rows, 1).map(|layout| layout.total_len() as u64)
                }
            } else if NATIVE_KINDS.contains(&kind) {
                // The arena slice is the 256-aligned stride of the converted bytes.
                let base = match kind {
                    14 if cols.is_multiple_of(256) => (rows as u64).saturating_mul((cols / 256) as u64).saturating_mul(224),
                    8 if cols.is_multiple_of(32) && !facts.rocm => (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(34),
                    2 | 3 | 6 | 7 if cols.is_multiple_of(32) => (rows as u64).saturating_mul((cols.div_ceil(256) * 8) as u64).saturating_mul(quant_type.block_bytes() as u64),
                    _ => super::default_device_weight_bytes(quant_type, rows, cols),
                };
                Some(base.max(1).div_ceil(256).saturating_mul(256))
            } else if cols.is_multiple_of(256) {
                Some((rows as u64).saturating_mul((cols / 256) as u64).saturating_mul(176))
            } else {
                Some((rows as u64).saturating_mul(cols as u64).saturating_mul(4))
            }
        }
    }
}

/// Size of one of the two pinned buffers of an upload, and of the pieces that the threads fill (a multiple of every element size).
const STAGING_BYTES: usize = 16 << 20;
const STAGING_PIECE: usize = 1 << 20;
/// Smaller uploads are over before two buffers can overlap.
const STAGING_MIN: usize = 4 << 20;

impl CudaBackend {
    fn upload_floats(&self, values: &[f32]) -> Result<DeviceBuffer, BackendError> {
        let buf = self.alloc(values.len() * 4)?;
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_sync(&buf, &raw)?;
        Ok(buf)
    }

    /// Uploads `len` bytes that `fill(offset, out)` writes, on all cores, straight into pinned memory: one buffer is filled while the other is on its way.
    /// Returns when everything is on the device. `false`: nothing was uploaded (a small weight, no pinned memory, or another thread is uploading), and the
    /// caller copies from its own memory.
    fn upload_filled(&self, dst: &DeviceBuffer, len: usize, fill: &(dyn Fn(usize, &mut [u8]) + Sync)) -> Result<bool, BackendError> {
        use rayon::prelude::*;
        static OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("FLLM_CUDA_STAGED_UPLOAD").is_ok_and(|v| v.trim() == "0"));
        static BUSY: [Mutex<()>; 16] = [const { Mutex::new(()) }; 16];
        if len < STAGING_MIN || *OFF {
            return Ok(false);
        }
        // Never wait for the lock: the thread may be a rayon worker that took this upload over while it waits inside of another one.
        let Some(Ok(_guard)) = usize::try_from(self.device).ok().and_then(|d| BUSY.get(d)).map(Mutex::try_lock) else {
            return Ok(false);
        };
        let mut host = [std::ptr::null_mut::<c_void>(); 2];
        let [a, b] = &mut host;
        // SAFETY: the lock of the device is held; the two pointers are written before a return value of 0.
        if unsafe { fllm_cuda_staging_open(self.device, STAGING_BYTES, a, b) } != 0 {
            return Ok(false);
        }
        let base = dev_ptr(dst)?;
        let mut sent = [false; 2];
        let mut result = Ok(());
        for (i, at) in (0..len).step_by(STAGING_BYTES).enumerate() {
            let (which, n) = (i % 2, STAGING_BYTES.min(len - at));
            if sent[which] {
                // SAFETY: the event was recorded by the send of this buffer.
                result = check(unsafe { fllm_cuda_staging_wait(self.device, which as c_int) });
                sent[which] = false;
            }
            if result.is_err() {
                break;
            }
            // SAFETY: a live pinned allocation of STAGING_BYTES that no copy reads any more and only the holder of the lock writes.
            let out = unsafe { std::slice::from_raw_parts_mut(host[which].cast::<u8>(), n) };
            out.par_chunks_mut(STAGING_PIECE).enumerate().for_each(|(k, piece)| fill(at + k * STAGING_PIECE, piece));
            // SAFETY: `dst` holds at least `len` bytes (callers size it from the source) and `at + n <= len`.
            result = check(unsafe { fllm_cuda_staging_send(self.device, which as c_int, base.add(at).cast(), n) });
            if result.is_err() {
                break;
            }
            sent[which] = true;
        }
        for (which, sent) in sent.into_iter().enumerate() {
            if sent {
                // SAFETY: as above.
                let arrived = check(unsafe { fllm_cuda_staging_wait(self.device, which as c_int) });
                result = result.and(arrived);
            }
        }
        result.map(|()| true)
    }
}

trait AlsoLog {
    fn also_log(self, msg: &str) -> Self;
}
impl AlsoLog for BackendError {
    fn also_log(self, msg: &str) -> Self {
        log_once("cuda-oom", &format!("CUDA allocation failed: {msg}"));
        self
    }
}

impl Backend for CudaBackend {
    fn reads_visible_blocks_only(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn device_id(&self) -> usize {
        self.device as usize
    }

    fn capabilities(&self) -> &BackendCapabilities {
        &self.capabilities
    }

    fn set_activation_dtype(&self, dtype: ActDtype) -> bool {
        // narrow activations need the Marlin kernels of that type and a GPU with them (sm_75 for FP16, sm_80 for BF16)
        let ok = match dtype {
            ActDtype::F32 => true,
            ActDtype::F16 => self.cc >= 75,
            ActDtype::Bf16 => self.cc >= 80,
        };
        if ok {
            self.act.store(dtype.code() as u8, Ordering::Relaxed);
        }
        ok
    }

    fn supports_merged_projections(&self) -> bool {
        // the merged results are read by the narrow-activation kernels (cuda/act_narrow.cu); sm_75 is the floor of the Marlin GEMM
        self.cc >= 75
    }

    fn create_stream(&self) -> Result<Box<dyn Stream>, BackendError> {
        // SAFETY: plain constructor.
        let raw = unsafe { fllm_cuda_stream_create(self.device) };
        if raw.is_null() {
            return Err(BackendError::DriverError(last_error()));
        }
        Ok(Box::new(CudaStream {
            raw,
            device: self.device,
            cc: self.cc,
            tables: HashMap::new(),
            cpu: CpuBackend::new(),
            cpu_stream: CpuStream::default(),
            next_id: Arc::new(AtomicU64::new(1 << 40)),
            staging: None,
            staging_raw: None,
            staging_bias: None,
            pinned: std::collections::BTreeMap::new(),
            pin_failed: std::env::var_os("FLLM_NO_HOST_PIN").is_some(),
            step_open: false,
            blocks_checked: None,
            act: self.act(),
            wide: [None, None, None],
            wide_retired: Vec::new(),
            dsa_scores: None,
            dsa_psel: None,
            capturing: false,
        }))
    }

    fn allocate_buffer(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        self.alloc(size)
    }

    fn free_buffer(&self, _buffer: DeviceBuffer) -> Result<(), BackendError> {
        Ok(())
    }

    fn synchronize_device(&self) -> Result<(), BackendError> {
        // SAFETY: plain device synchronization of this backend's device.
        check(unsafe { fllm_cuda_device_sync(self.device) })
    }

    fn free_device_bytes(&self) -> u64 {
        let mut name = [0 as c_char; 256];
        let (mut major, mut minor, mut sms) = (0, 0, 0);
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: all pointers are valid for the sizes passed.
        let code = unsafe { fllm_cuda_device_info(self.device, name.as_mut_ptr(), name.len(), &mut major, &mut minor, &mut free, &mut total, &mut sms) };
        if code == 0 { free as u64 } else { 0 }
    }

    fn release_conv_scratch(&self) {
        // SAFETY: mutex-guarded per-device cleanup synchronizing before freeing im2col scratch.
        unsafe {
            fllm_cuda_conv2d_free_scratch(self.device);
            fllm_cuda_product_free_scratch(self.device);
        }
    }

    fn device_weight_bytes(&self, quant_type: QuantType, rows: usize, cols: usize) -> u64 {
        let marlin_q8 = !std::env::var("FLLM_Q8_0_MARLIN").is_ok_and(|v| v.trim() == "0")
            && !is_exact_math()
            && hopper_fp8::int8_gemm_mode() != 1;
        let expert = cuda_expert_device_bytes(&CudaExpertFacts::of(self), quant_type, rows, cols);
        let dense = super::cuda_device_weight_bytes(
            quant_type,
            rows,
            cols,
            self.cc,
            self.rocm,
            self.act() == ActDtype::Bf16,
            is_marlin_q4k_enabled(),
            marlin_q8,
        );
        // A slot holds the expert conversion's bytes; the dense layout (with its Marlin
        // shadow) is a different upload that slots never take, so it must not inflate the
        // slot size. Only a format the conversion refuses falls back to the dense bound.
        expert.unwrap_or(dense)
    }
    fn device_linear_weight_bytes(&self, quant_type: QuantType, rows: usize, cols: usize) -> u64 {
        if self.keeps_blocks(quant_type, rows, cols) {
            super::cuda_device_weight_bytes(quant_type, rows, cols, self.cc, self.rocm, false, false, false)
        } else if quant_type == QuantType::Q4_K && self.q4k_marlin_alone(rows, cols) {
            q4k_marlin_bytes(rows, cols) as u64
        } else {
            self.device_weight_bytes(quant_type, rows, cols)
        }
    }

    fn upload_linear_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        let keep = self.keeps_blocks(quant_type, rows, cols);
        if keep && quant_type == QuantType::Q8_0 {
            return self.upload_q8_0_raw(name, raw_bytes, rows, cols, bias);
        }
        if quant_type != QuantType::Q4_K || !(keep || self.q4k_marlin_alone(rows, cols)) || raw_bytes.len() != rows * (cols / 256) * 144 {
            return self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias);
        }
        if let Some(b) = bias.filter(|b| b.len() != rows) {
            return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len())));
        }
        let marlin = (!keep).then(|| q4_k_marlin_device_layout(raw_bytes, rows, cols));
        let words = marlin.as_deref().unwrap_or(raw_bytes);
        let buffer = self.alloc(words.len())?;
        self.upload_sync(&buffer, words)?;
        let quant_type = if keep { QuantType::Q4_K } else { QuantType::Q4_K_Marlin };
        let bias = match bias {
            Some(b) => {
                let buf = self.alloc(b.len() * 4)?;
                let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_sync(&buf, &raw)?;
                Some(buf)
            }
            None => None,
        };
        Ok(DeviceWeight { name: name.to_string(), buffer, quant_type, rows, cols, bias, scale: 1.0, perm: None })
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
        // GPUs below sm_80 have no BF16 tensor cores: the BF16 GEMM there is a generic kernel (Tesla T4, Qwen2.5-0.5B: 2.2k tokens/s prefill against 10k with
        // quantized weights). Like vLLM does for `--dtype auto` on such GPUs, the weights are stored as FP16 (round to nearest, saturating at +-65504; weights of
        // language models are far inside that range). `FLLM_BF16_AS_F16=0` keeps BF16.
        if quant_type == QuantType::BF16
            && !self.rocm
            && self.cc < 80
            && raw_bytes.len() == rows * cols * 2
            && !std::env::var("FLLM_BF16_AS_F16").is_ok_and(|v| v.trim() == "0")
        {
            log_once("cuda-bf16-as-f16", &format!("BF16 weights are stored as FP16 on this GPU (compute capability {} has no BF16 tensor cores; first: {name}); FLLM_BF16_AS_F16=0 keeps BF16", self.cc));
            if raw_bytes.len() >= STAGING_MIN && bias.is_none_or(|b| b.len() == rows) {
                // converted straight into the pinned buffers: a copy of the matrix in between costs more time than the conversion
                let buffer = self.alloc(raw_bytes.len())?;
                if self.upload_filled(&buffer, raw_bytes.len(), &|at, out| super::bf16_piece_as_f16(&raw_bytes[at..at + out.len()], out))? {
                    let bias = bias.map(|b| self.upload_floats(b)).transpose()?;
                    return Ok(DeviceWeight { name: name.to_string(), buffer, quant_type: QuantType::F16, rows, cols, bias, scale: 1.0, perm: None });
                }
            }
            return self.upload_weight(name, &super::bf16_bytes_as_f16(raw_bytes), QuantType::F16, rows, cols, bias);
        }
        let kind = quant_type.to_gguf_type_id();
        if fllm_gguf_probe::fp8b_type(kind) {
            return hopper_fp8::upload_fp8_block(self, name, raw_bytes, kind, rows, cols, bias);
        }
        if quant_type == QuantType::Fp8Marlin {
            if let Some(weight) = hopper_fp8::try_upload_w8a8(self, name, raw_bytes, rows, cols, bias)? {
                return Ok(weight);
            }
            let ok = unsafe { fllm_cuda_fp8_marlin_supported(to_c(rows, "rows")?, to_c(cols, "cols")?) } != 0;
            if self.cc >= 75 && ok {
                return self.upload_fp8_marlin(name, raw_bytes, rows, cols, bias);
            }
            // no Marlin FP8 kernel for this GPU or shape: the per-row scales become tiles one row high and the block-wise FP8 kernels run the weight
            // 8-bit (FP32 GEMV for decode, FP16 tensor cores for prompts from sm_75)
            if !self.rocm {
                if let Some((block_kind, block_bytes)) = crate::cpu_fp8::fp8m_as_fp8b(raw_bytes, rows, cols) {
                    log_once(
                        "cuda-fp8m-as-blocks",
                        &format!("FP8M weights without a Marlin FP8 kernel on this GPU run through the block-wise FP8 kernels, 8-bit (first: {name}); Marlin FP8 needs sm_75 and 128-aligned shapes"),
                    );
                    return hopper_fp8::upload_fp8_block(self, name, &block_bytes, block_kind, rows, cols, bias);
                }
            }
            log_once(
                "cuda-fp8m-fallback",
                &format!("FP8M weights are expanded to F32 on this GPU (first: {name}); Marlin FP8 needs sm_75 and 128-aligned shapes"),
            );
        }
        if quant_type == QuantType::Q8_0
            && !self.rocm
            && self.cc >= 75
            && self.act() != ActDtype::Bf16
            && !is_exact_math()
            && hopper_fp8::int8_gemm_mode() != 1
            && !std::env::var("FLLM_Q8_0_MARLIN").is_ok_and(|v| v.trim() == "0")
        {
            // SAFETY: plain shape check.
            let shape_ok = unsafe { fllm_cuda_q8z_supported(to_c(rows, "rows")?, to_c(cols, "cols")?, 32) } != 0;
            if shape_ok {
                if let Some(weight) = self.upload_q8_0_marlin(name, raw_bytes, rows, cols, bias)? {
                    return Ok(weight);
                }
            }
        }
        if let Some(group) = quant_type.q8z_group() {
            // SAFETY: plain shape check.
            let shape_ok = unsafe { fllm_cuda_q8z_supported(to_c(rows, "rows")?, to_c(cols, "cols")?, group as c_int) } != 0;
            if self.cc >= 75 && !self.rocm && shape_ok && self.act() != ActDtype::Bf16 && !is_exact_math() {
                if let Some(weight) = self.upload_q8z(name, raw_bytes, quant_type, rows, cols, group, bias)? {
                    return Ok(weight);
                }
            }
            // asymmetric zero points, unaligned shapes or BF16 activations: non-permuted Q8Z runs natively in 8-bit via decode16/tc_gemm/moe
            let q8z_len = rows * (cols / group) * (group + 3);
            if !quant_type.is_q8zp() && !self.rocm && cols.is_multiple_of(group) && raw_bytes.len() == q8z_len {
                let buffer = self.alloc(raw_bytes.len())?;
                self.upload_sync(&buffer, raw_bytes)?;
                let bias = match bias {
                    Some(b) if b.len() != rows => return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len()))),
                    Some(b) => {
                        let buf = self.alloc(b.len() * 4)?;
                        let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                        self.upload_sync(&buf, &raw)?;
                        Some(buf)
                    }
                    None => None,
                };
                return Ok(DeviceWeight {
                    name: name.to_string(),
                    buffer,
                    quant_type,
                    rows,
                    cols,
                    bias,
                    scale: 1.0,
                    perm: None,
                });
            }
            // unshiftable/unaligned Q8ZP act-order or unsupported platform: expand to F16 (never re-quantized)
            log_once(
                "cuda-q8z-fallback",
                &format!("8-bit GPTQ {quant_type:?} weights are expanded to F16 on this GPU (first: {name}); the 8-bit Marlin GEMM needs sm_75, non-BF16 activations, 128-aligned shapes and zero points shiftable to 128"),
            );
            let values = crate::compute::dequantize(raw_bytes, kind, rows * cols).map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
            let halves: Vec<u8> = values.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect();
            return self.upload_weight(name, &halves, QuantType::F16, rows, cols, bias);
        }
        if let Some(group) = quant_type.q4z_group() {
            // SAFETY: plain shape check.
            let ok = unsafe { fllm_cuda_q4z_supported(to_c(rows, "rows")?, to_c(cols, "cols")?, group as c_int) } != 0;
            if (self.cc >= 75 || self.rocm) && ok {
                return self.upload_q4z(name, raw_bytes, quant_type, rows, cols, group, bias);
            }
            let q4z_len = rows * (cols / group) * (group / 2 + 3);
            if !quant_type.is_q4zp() && !self.rocm && cols.is_multiple_of(group) && raw_bytes.len() == q4z_len {
                log_once(
                    "cuda-q4z-raw",
                    &format!("4-bit {quant_type:?} weights without Marlin alignment run natively in 4-bit (first: {name})"),
                );
                let buffer = self.alloc(raw_bytes.len().max(4))?;
                self.upload_sync(&buffer, raw_bytes)?;
                let bias_buf = match bias {
                    Some(b) if b.len() != rows => return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len()))),
                    Some(b) => {
                        let buf = self.alloc(b.len() * 4)?;
                        let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                        self.upload_sync(&buf, &raw)?;
                        Some(buf)
                    }
                    None => None,
                };
                return Ok(DeviceWeight {
                    name: name.to_string(),
                    buffer,
                    quant_type: QuantType::Other(quant_type.to_gguf_type_id() | 0x200),
                    rows,
                    cols,
                    bias: bias_buf,
                    scale: 1.0,
                    perm: None,
                });
            }
            log_once(
                "cuda-q4z-fallback",
                &format!("4-bit {quant_type:?} weights are expanded to F32 on this GPU (first: {name}); the Marlin GEMM needs sm_75 and 128-aligned shapes"),
            );
        }
        let converted: Vec<u8>;
        let native_mlx = quant_type.mlx_affine().filter(|m| !self.rocm && super::mlx::device_shape_ok(*m, rows, cols));
        if quant_type.mlx_affine().is_some() && native_mlx.is_none() {
            // never re-quantized: the decoder expands MLX weights that a backend cannot take natively
            return Err(BackendError::UnsupportedQuant(quant_type));
        }
        let (bytes, quant_type): (&[u8], QuantType) = if let Some(m) = native_mlx {
            // packed words, scales and biases as three planes (backend/mlx.rs): the kernels read the codes as 32-bit words
            converted = super::mlx::device_planes(raw_bytes, m, rows, cols).map_err(|e| invalid(format!("{name}: {e}")))?;
            (&converted, quant_type)
        } else if (kind == 20 && cols.is_multiple_of(32)) || (kind == 23 && cols.is_multiple_of(256)) {
            // IQ4_NL / IQ4_XS run natively as 32-value blocks with an fp16 scale and a 16-entry grid (IQ4_NL layout)
            let blocks = rows * cols / 32;
            let nl = if kind == 20 {
                raw_bytes.to_vec()
            } else {
                iq4_xs_to_nl(raw_bytes, rows * cols / 256)
            };
            if nl.len() != blocks * 18 {
                return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} {quant_type:?}", raw_bytes.len())));
            }
            converted = legacy_device_layout(&nl, rows, cols, 2);
            (&converted, QuantType::IQ4_NL)
        } else if kind == 39 && cols.is_multiple_of(32) {
            // MXFP4 decodes through the 16-entry grid of the IQ4_NL kernels: blocks become `[f16 scale][16 quant bytes]`
            if raw_bytes.len() != rows * (cols / 32) * 17 {
                return Err(invalid(format!("{name}: {} bytes are not {rows} x {cols} MXFP4", raw_bytes.len())));
            }
            converted = legacy_device_layout(&mxfp4_to_nl(raw_bytes), rows, cols, 2);
            (&converted, QuantType::Mxfp4)
        } else if matches!(quant_type, QuantType::Exl2 | QuantType::Exl3) && self.cc >= 60 && !self.rocm {
            // packed EXL blob: stays packed on the device, decoded by exl.cu while multiplying (validated here, once)
            crate::cpu_exl::validate(raw_bytes, kind, rows, cols).map_err(|e| invalid(format!("{name}: {e}")))?;
            (raw_bytes, quant_type)
        } else if NATIVE_KINDS.contains(&kind) || (kind == 40 && self.fp4) || quant_type.is_bnb() {
            let (block, width) = (quant_type.block_size(), quant_type.block_bytes());
            if !cols.is_multiple_of(block) || raw_bytes.len() != rows * (cols / block) * width {
                return Err(invalid(format!(
                    "{name}: {} bytes are not {rows} x {cols} {quant_type:?}",
                    raw_bytes.len()
                )));
            }
            if kind == 14 {
                // Q6_K super-blocks (210 bytes) are padded to 224 so every field is 16-byte aligned
                // for the asynchronous copies of the GEMM kernels.
                let blocks = raw_bytes.len() / 210;
                let mut padded = vec![0u8; blocks * 224];
                for b in 0..blocks {
                    padded[b * 224..b * 224 + 210].copy_from_slice(&raw_bytes[b * 210..(b + 1) * 210]);
                }
                converted = padded;
                (&converted, quant_type)
            } else if matches!(kind, 2 | 3 | 6 | 7) && cols.is_multiple_of(32) {
                converted = legacy_device_layout(raw_bytes, rows, cols, kind);
                (&converted, quant_type)
            } else if kind == 8 && cols.is_multiple_of(32) {
                converted = q8_0_device_layout(raw_bytes, rows, cols);
                (&converted, quant_type)
            } else if kind == 12 && cols.is_multiple_of(64) && rows.is_multiple_of(256) && self.cc >= 75 && is_marlin_q4k_enabled() {
                let marlin_bytes = q4_k_marlin_device_layout(raw_bytes, rows, cols);
                let mut dual = Vec::with_capacity(raw_bytes.len() + marlin_bytes.len());
                dual.extend_from_slice(raw_bytes);
                dual.extend_from_slice(&marlin_bytes);
                converted = dual;
                (&converted, quant_type)
            } else if kind == 40 && cols.is_multiple_of(256) && rows.is_multiple_of(16) {
                converted = nvfp4_device_layout(raw_bytes, rows, cols, super::take_next_nvfp4_scales());
                (&converted, quant_type)
            } else {
                (raw_bytes, quant_type)
            }
        } else if cols.is_multiple_of(256) {
            // Formats without a CUDA decoder (Q2_K, Q3_K, the IQ family ...) are re-quantized once to Q5_K: 5.5 bits per
            // weight, an order of magnitude finer than the 2-4 bit grids they came from, and served by the fast kernels.
            use rayon::prelude::*;
            let values = crate::compute::dequantize(raw_bytes, kind, rows * cols)
                .map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
            let row_bytes = cols / 256 * 176;
            let mut out = vec![0u8; rows * row_bytes];
            out.par_chunks_mut(row_bytes).zip(values.par_chunks(cols)).for_each(|(dst, src)| {
                let mut row = Vec::with_capacity(row_bytes);
                fllm_checkpoint::quantize_row(fllm_checkpoint::QType::Q5K, src, &mut row);
                dst.copy_from_slice(&row);
            });
            log_once(
                &format!("cuda-requant-{kind}"),
                &format!(
                    "{quant_type:?} weights have no CUDA decoder; re-quantized to Q5_K on upload (first: {name}, {} MiB)",
                    out.len() >> 20
                ),
            );
            converted = out;
            (&converted, QuantType::Q5_K)
        } else {
            // One-time conversion; costs 4 bytes per weight instead of the quantized size.
            let values = crate::compute::dequantize(raw_bytes, kind, rows * cols)
                .map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
            log_once(
                &format!("cuda-dequant-{kind}"),
                &format!(
                    "{quant_type:?} weights have no CUDA decoder; converted to F32 on upload \
                     (first: {name}, {} MiB)",
                    (values.len() * 4) >> 20
                ),
            );
            converted = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (&converted, QuantType::F32)
        };
        let buffer = self.alloc(bytes.len())?;
        self.upload_sync(&buffer, bytes)?;
        let bias = match bias {
            Some(b) if b.len() != rows => {
                return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len())))
            }
            Some(b) => {
                let buf = self.alloc(b.len() * 4)?;
                let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_sync(&buf, &raw)?;
                Some(buf)
            }
            None => None,
        };
        Ok(DeviceWeight {
            name: name.to_string(),
            buffer,
            quant_type,
            rows,
            cols,
            bias,
            scale: 1.0,
            perm: None,
        })
    }

    fn upload_weight_scaled(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
        scale: f32,
    ) -> Result<DeviceWeight, BackendError> {
        if scale == 1.0 && quant_type != QuantType::NvFp4 {
            return self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias);
        }
        if quant_type == QuantType::NvFp4 && self.cc >= 75 && (!self.fp4 || std::env::var_os("FLLM_NVFP4_MARLIN").is_some()) {
            // SAFETY: plain shape check.
            let ok = unsafe { fllm_cuda_q4z_supported(to_c(rows, "rows")?, to_c(cols, "cols")?, 16) } != 0;
            if ok && raw_bytes.len() == rows * (cols / 64) * 36 {
                return self.upload_nvfp4_marlin(name, raw_bytes, rows, cols, scale, bias);
            }
        }
        if quant_type == QuantType::NvFp4 && self.fp4 && cols.is_multiple_of(256) && rows.is_multiple_of(16) && raw_bytes.len() == rows * (cols / 64) * 36 {
            let input_scale = super::take_next_nvfp4_input_scale();
            if input_scale <= 0.0 {
                log_once(
                    "cuda-nvfp4-no-input-scale",
                    &format!(
                        "NVFP4 weights without an input_scale tensor (first: {name}): activations are quantized without the checkpoint's per-tensor factor (convert with a llama.cpp that keeps <name>.input_scale, or try FLLM_NVFP4_ACT_SCALE=dynamic)"
                    ),
                );
            }
            super::set_next_nvfp4_scales(scale, input_scale);
            let mut weight = self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)?;
            weight.scale = scale;
            return Ok(weight);
        }
        // no FP4 tensor cores here: fold the scale into half-precision weights
        let values = crate::compute::dequantize(raw_bytes, quant_type.to_gguf_type_id(), rows * cols)
            .map_err(|e| BackendError::UnsupportedOperation(format!("{name}: {e}")))?;
        log_once(
            "cuda-nvfp4-fallback",
            &format!(
                "{quant_type:?} weights with a tensor scale are expanded to F16 on this GPU (first: {name}, {rows} x {cols}); NVFP4 would need FP4 tensor cores (sm_120)"
            ),
        );
        let bytes: Vec<u8> = values.iter().flat_map(|v| f32_to_f16_bits(v * scale).to_le_bytes()).collect();
        self.upload_weight(name, &bytes, QuantType::F16, rows, cols, bias)
    }

    fn expert_device_part(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
        scale: f32,
        input_scale: f32,
    ) -> Result<crate::backend::ExpertDevicePart, BackendError> {
        let facts = CudaExpertFacts::of(self);
        match cuda_expert_host_part(&facts, name, raw_bytes, quant_type, rows, cols, bias, scale, input_scale)? {
            ExpertHostPart::Converted(part) => {
                let bytes = part.bytes;
                let mut extra = part.extra;
                if let Some(perm) = part.perm_bytes {
                    match &mut extra {
                        Some(e) => e.extend_from_slice(&perm),
                        None => extra = Some(perm),
                    }
                }
                Ok((part.quant_type, bytes, extra))
            }
            ExpertHostPart::NeedsRepack => Err(BackendError::UnsupportedOperation(format!(
                "{name}: {quant_type:?} needs a repack step on the device; the hot-expert cache refuses it for now"
            ))),
        }
    }

    fn upload_expert_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        let facts = CudaExpertFacts::of(self);
        match cuda_expert_host_part(&facts, name, raw_bytes, quant_type, rows, cols, bias, 1.0, 0.0) {
            Ok(ExpertHostPart::Converted(part)) => {
                let buffer = self.alloc(part.bytes.len().max(4))?;
                self.upload_sync(&buffer, &part.bytes)?;
                let bias_buf = bias.map(|b| self.upload_floats(b)).transpose()?;
                let perm = match (&part.perm_bytes, &part.extra) {
                    (Some(p), _) => {
                        let buf = self.alloc(p.len().max(4))?;
                        self.upload_sync(&buf, p)?;
                        Some(buf)
                    }
                    (None, Some(e)) => {
                        let buf = self.alloc(e.len().max(4))?;
                        self.upload_sync(&buf, e)?;
                        Some(buf)
                    }
                    (None, None) => None,
                };
                Ok(DeviceWeight {
                    name: name.to_string(),
                    buffer,
                    quant_type: part.quant_type,
                    rows,
                    cols,
                    bias: bias_buf,
                    scale: part.scale,
                    perm,
                })
            }
            // A format the host part refuses takes the old way through the dense upload, whose
            // repack kernels run in stream order here; a promotion refuses it (the layer is
            // unslotted), so first upload and promotion can never differ in bytes.
            Ok(ExpertHostPart::NeedsRepack) => self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias),
            Err(e) => Err(e),
        }
    }

    fn upload_embedding_weight(
        &self,
        name: &str,
        raw_bytes: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<DeviceWeight, BackendError> {
        if quant_type == QuantType::Q8_0 && !self.rocm && cols.is_multiple_of(32) {
            return self.upload_q8_0_raw(name, raw_bytes, rows, cols, bias);
        }
        if let Some(group) = quant_type.q4z_group().filter(|_| !quant_type.is_q4zp()) {
            let expected = rows * (cols / group) * (group / 2 + 3);
            if !self.rocm && cols.is_multiple_of(group) && raw_bytes.len() == expected {
                let buffer = self.alloc(raw_bytes.len())?;
                self.upload_sync(&buffer, raw_bytes)?;
                let bias_buf = match bias {
                    Some(b) if b.len() != rows => return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len()))),
                    Some(b) => {
                        let buf = self.alloc(b.len() * 4)?;
                        let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                        self.upload_sync(&buf, &raw)?;
                        Some(buf)
                    }
                    None => None,
                };
                return Ok(DeviceWeight {
                    name: name.to_string(),
                    buffer,
                    quant_type: QuantType::Other(quant_type.to_gguf_type_id() | 0x200),
                    rows,
                    cols,
                    bias: bias_buf,
                    scale: 1.0,
                    perm: None,
                });
            }
        }
        if let Some(group) = quant_type.q8z_group().filter(|_| !quant_type.is_q8zp()) {
            let expected = rows * (cols / group) * (group + 3);
            if !self.rocm && cols.is_multiple_of(group) && raw_bytes.len() == expected {
                let buffer = self.alloc(raw_bytes.len())?;
                self.upload_sync(&buffer, raw_bytes)?;
                let bias = match bias {
                    Some(b) if b.len() != rows => {
                        return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len())))
                    }
                    Some(b) => {
                        let buf = self.alloc(b.len() * 4)?;
                        let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                        self.upload_sync(&buf, &raw)?;
                        Some(buf)
                    }
                    None => None,
                };
                return Ok(DeviceWeight {
                    name: name.to_string(),
                    buffer,
                    quant_type,
                    rows,
                    cols,
                    bias,
                    scale: 1.0,
                    perm: None,
                });
            }
        }
        if quant_type == QuantType::Q4_K && cols.is_multiple_of(256) && raw_bytes.len() == rows * (cols / 256) * 144 {
            let buffer = self.alloc(raw_bytes.len())?;
            self.upload_sync(&buffer, raw_bytes)?;
            let bias = match bias {
                Some(b) if b.len() != rows => return Err(invalid(format!("{name}: bias has {} values for {rows} rows", b.len()))),
                Some(b) => {
                    let buf = self.alloc(b.len() * 4)?;
                    let raw: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
                    self.upload_sync(&buf, &raw)?;
                    Some(buf)
                }
                None => None,
            };
            return Ok(DeviceWeight {
                name: name.to_string(),
                buffer,
                quant_type,
                rows,
                cols,
                bias,
                scale: 1.0,
                perm: None,
            });
        }
        if quant_type == QuantType::Q8_0 && cols.is_multiple_of(32) && raw_bytes.len() == rows * (cols / 32) * 34 {
            return self.upload_q8_0_raw(name, raw_bytes, rows, cols, bias);
        }
        self.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
    }

    fn upload_expert_projection(
        &self,
        name: &str,
        experts: &[(&[u8], Option<&[f32]>)],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Vec<DeviceWeight>>, BackendError> {
        if experts.is_empty() || !self.moe_grouped_supported(quant_type, cols, 16) {
            return Ok(None);
        }
        let all_bias = experts.iter().all(|(_, b)| b.is_some());
        let any_bias = experts.iter().any(|(_, b)| b.is_some());
        if any_bias && !all_bias {
            return Ok(None);
        }
        let kind = quant_type.to_gguf_type_id();
        let (arena, expert_stride, expert_len, out_quant) = if let Some((group, is_q8z)) = quant_type
            .q4z_group()
            .filter(|_| !quant_type.is_q4zp())
            .map(|g| (g, false))
            .or_else(|| quant_type.q8z_group().filter(|_| !quant_type.is_q8zp()).map(|g| (g, true)))
        {
            let raw_len = rows * (cols / group) * if is_q8z { group + 3 } else { group / 2 + 3 };
            for (idx, (bytes, bias)) in experts.iter().enumerate() {
                if bytes.len() != raw_len {
                    return Err(invalid(format!("{name}.exp{idx}: {} bytes are not {rows} x {cols} {quant_type:?}", bytes.len())));
                }
                if bias.is_some_and(|b| b.len() != rows) {
                    return Err(invalid(format!("{name}.exp{idx}: bias does not have {rows} values")));
                }
            }
            let stride = raw_len.max(1).div_ceil(256) * 256;
            let mut packed = vec![0u8; experts.len() * stride];
            for (idx, (bytes, _)) in experts.iter().enumerate() {
                let at = idx * stride;
                packed[at..at + raw_len].copy_from_slice(bytes);
            }
            let use_marlin = !is_q8z
                && !self.rocm
                && self.cc >= 75
                && rows.is_multiple_of(64)
                && cols.is_multiple_of(128)
                && cols.is_multiple_of(group)
                && matches!(group, 32 | 64 | 128)
                && !marlin_q4z_disabled();
            if use_marlin {
                // Packed on the host by the same function the promotion stages with: the arena
                // and a slot hold identical bytes, and no device repack pass is needed.
                let mstride = q4z_marlin_bytes_host(rows, cols, group);
                let aligned = mstride.max(1).div_ceil(256) * 256;
                let mut marlin_packed = vec![0u8; experts.len() * aligned];
                for (idx, (bytes, _)) in experts.iter().enumerate() {
                    marlin_packed[idx * aligned..idx * aligned + mstride].copy_from_slice(&q4z_marlin_pack_host(bytes, rows, cols, group));
                }
                let marlin_arena = self.alloc(marlin_packed.len().max(1))?;
                self.upload_sync(&marlin_arena, &marlin_packed)?;
                let mq = match group {
                    32 => QuantType::Other(0x8000_0110),
                    64 => QuantType::Other(0x8000_0111),
                    128 => QuantType::Other(0x8000_0112),
                    _ => unreachable!(),
                };
                (marlin_arena, aligned, aligned, mq)
            } else {
                let arena = self.alloc(packed.len().max(1))?;
                self.upload_sync(&arena, &packed)?;
                (arena, stride, stride, quant_type)
            }
        } else if matches!(kind, 0 | 1 | 2 | 3 | 6 | 7 | 8 | 10..=14 | 16..=22 | 29 | 30 | 34 | 35 | 39 | 40 | 42)
            && !(kind == 30 && self.cc < 80)
        {
            let (block, width) = (quant_type.block_size(), quant_type.block_bytes());
            if !cols.is_multiple_of(block) {
                return Ok(None);
            }
            let raw_len = rows * (cols / block) * width;
            let dev_len = if kind == 14 {
                (raw_len / 210) * 224
            } else if kind == 8 {
                rows * padded_blocks(cols) * 34
            } else if matches!(kind, 2 | 3 | 6 | 7) {
                rows * padded_blocks(cols) * width
            } else if matches!(kind, 20 | 39) {
                rows * padded_blocks(cols) * 18
            } else {
                raw_len
            };
            for (idx, (bytes, bias)) in experts.iter().enumerate() {
                if bytes.len() != raw_len {
                    return Err(invalid(format!("{name}.exp{idx}: {} bytes are not {rows} x {cols} {quant_type:?}", bytes.len())));
                }
                if bias.is_some_and(|b| b.len() != rows) {
                    return Err(invalid(format!("{name}.exp{idx}: bias does not have {rows} values")));
                }
            }
            let stride = dev_len.max(1).div_ceil(256) * 256;
            let mut packed = vec![0u8; experts.len() * stride];
            for (idx, (bytes, _)) in experts.iter().enumerate() {
                let dst = &mut packed[idx * stride..idx * stride + dev_len];
                if kind == 14 {
                    for (b, chunk) in bytes.as_chunks::<210>().0.iter().enumerate() {
                        dst[b * 224..b * 224 + 210].copy_from_slice(chunk);
                    }
                } else if kind == 8 {
                    dst.copy_from_slice(&q8_0_device_layout(bytes, rows, cols));
                } else if matches!(kind, 2 | 3 | 6 | 7) {
                    dst.copy_from_slice(&legacy_device_layout(bytes, rows, cols, kind));
                } else if kind == 20 {
                    dst.copy_from_slice(&legacy_device_layout(bytes, rows, cols, 2));
                } else if kind == 39 {
                    dst.copy_from_slice(&legacy_device_layout(&mxfp4_to_nl(bytes), rows, cols, 2));
                } else {
                    dst.copy_from_slice(bytes);
                }
            }
            let arena = self.alloc(packed.len().max(1))?;
            self.upload_sync(&arena, &packed)?;
            (arena, stride, stride, quant_type)
        } else {
            return Ok(None);
        };
        let bias_arena = if all_bias {
            let bstride = (rows * 4).max(1).div_ceil(256) * 256;
            let mut bpacked = vec![0u8; experts.len() * bstride];
            for (idx, (_, bias)) in experts.iter().enumerate() {
                if let Some(b) = bias {
                    let at = idx * bstride;
                    for (j, &v) in b.iter().enumerate() {
                        bpacked[at + j * 4..at + (j + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let bbuf = self.alloc(bpacked.len().max(1))?;
            self.upload_sync(&bbuf, &bpacked)?;
            Some((bbuf, bstride))
        } else {
            None
        };
        let mut out = Vec::with_capacity(experts.len());
        for idx in 0..experts.len() {
            let bias = match &bias_arena {
                Some((bbuf, bstride)) => Some(bbuf.slice(idx * *bstride, rows * 4)?),
                None => None,
            };
            out.push(DeviceWeight {
                name: format!("{name}.exp{idx}"),
                buffer: arena.slice(idx * expert_stride, expert_len)?,
                quant_type: out_quant,
                rows,
                cols,
                bias,
                scale: 1.0,
                perm: None,
            });
        }
        Ok(Some(out))
    }

    fn moe_device_available(&self) -> bool {
        !self.rocm && self.cc >= 75 && moe::moe_enabled()
    }

    fn moe_slot_ops_supported(&self) -> bool {
        self.moe_device_available()
    }

    fn moe_linear_supported(&self, quant_type: QuantType, cols: usize) -> bool {
        let kind = quant_type.to_gguf_type_id();
        if matches!(kind, 0x8000_0110..=0x8000_0112) {
            return !self.rocm && self.cc >= 75 && cols.is_multiple_of(128);
        }
        let k_quant = matches!(kind, 10..=14 | 16..=19 | 21 | 22 | 34 | 35);
        if let Some(group) = quant_type.q4z_group() {
            return !quant_type.is_q4zp() && cols.is_multiple_of(group);
        }
        if let Some(group) = quant_type.q8z_group() {
            return !quant_type.is_q8zp() && cols.is_multiple_of(group);
        }
        if kind == 40 || kind == 42 {
            return cols.is_multiple_of(64);
        }
        (k_quant || matches!(kind, 2 | 3 | 6 | 7 | 8 | 20 | 39)) && cols.is_multiple_of(if k_quant { 256 } else { 32 })
    }

    fn moe_linear_scales_supported(&self) -> bool {
        true
    }

    fn moe_grouped_supported(&self, quant_type: QuantType, cols: usize, block: usize) -> bool {
        self.moe_device_available() && moe::grouped_supported(self.cc, quant_type, cols, block)
    }

    fn upload_bias_table(&self, weights: &[&DeviceWeight]) -> Result<DeviceBuffer, BackendError> {
        let mut table = Vec::with_capacity(weights.len() * 8);
        for w in weights {
            let bias = w.bias.as_ref().ok_or_else(|| invalid("upload_bias_table: weight without a bias"))?;
            table.extend_from_slice(&(dev_ptr(bias)? as usize as u64).to_le_bytes());
        }
        let buf = self.alloc(table.len().max(8))?;
        self.upload_sync(&buf, &table)?;
        Ok(buf)
    }

    fn upload_pointer_table(&self, weights: &[&DeviceWeight]) -> Result<DeviceBuffer, BackendError> {
        let mut table = Vec::with_capacity(weights.len() * 8);
        for w in weights {
            table.extend_from_slice(&(dev_ptr(&w.buffer)? as usize as u64).to_le_bytes());
        }
        let buf = self.alloc(table.len().max(8))?;
        self.upload_sync(&buf, &table)?;
        Ok(buf)
    }

    fn upload_pointer_table_opt(&self, entries: &[Option<&DeviceWeight>]) -> Result<DeviceBuffer, BackendError> {
        let mut table = Vec::with_capacity(entries.len() * 8);
        for w in entries {
            let ptr = match w {
                Some(w) => dev_ptr(&w.buffer)? as usize as u64,
                None => 0,
            };
            table.extend_from_slice(&ptr.to_le_bytes());
        }
        let buf = self.alloc(table.len().max(8))?;
        self.upload_sync(&buf, &table)?;
        Ok(buf)
    }

    fn upload_bias_table_opt(&self, entries: &[Option<&DeviceWeight>]) -> Result<DeviceBuffer, BackendError> {
        let mut table = Vec::with_capacity(entries.len() * 8);
        for w in entries {
            let ptr = match w {
                Some(w) => {
                    let bias = w.bias.as_ref().ok_or_else(|| invalid("upload_bias_table_opt: weight without a bias"))?;
                    dev_ptr(bias)? as usize as u64
                }
                None => 0,
            };
            table.extend_from_slice(&ptr.to_le_bytes());
        }
        let buf = self.alloc(table.len().max(8))?;
        self.upload_sync(&buf, &table)?;
        Ok(buf)
    }

    fn write_pool_entry(&self, table: &DeviceBuffer, index: usize, buffer: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        let value: u64 = match buffer {
            Some(b) => dev_ptr(b)? as usize as u64,
            None => 0,
        };
        self.write_table_entries(table, index * 8, &value.to_le_bytes())
    }

    fn write_table_entries(&self, dst: &DeviceBuffer, offset: usize, bytes: &[u8]) -> Result<(), BackendError> {
        if offset.checked_add(bytes.len()).is_none_or(|end| end > dst.size) {
            return Err(invalid("write_table_entries: past the end of the table"));
        }
        // SAFETY: `offset` and `bytes` stay inside `dst` (checked above).
        let base = unsafe { dev_ptr(dst)?.add(offset) };
        check(unsafe { fllm_cuda_h2d_sync(self.device, base.cast(), bytes.as_ptr().cast(), bytes.len()) })
    }

    fn device_sync(&self) -> Result<(), BackendError> {
        check(unsafe { fllm_cuda_device_sync(self.device) })
    }

    #[allow(clippy::too_many_arguments)]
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
        let (words_per_layer_k, words_per_layer_v) =
            DeviceKvCache::geometry(layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)?;
        let key_pool = self.alloc((layers * words_per_layer_k * 2).div_ceil(4) * 4)?;
        let value_pool = self.alloc((layers * words_per_layer_v * 2).div_ceil(4) * 4)?;
        for pool in [&key_pool, &value_pool] {
            // SAFETY: the pool is a live allocation of `pool.size` bytes.
            check(unsafe { fllm_cuda_memset(self.device, dev_ptr(pool)? as *mut c_void, 0, pool.size) })?;
        }
        Ok(DeviceKvCache {
            key_pool,
            value_pool,
            kv_kind,
            layers,
            pool_blocks,
            block_size,
            kv_heads,
            head_dim,
            value_dim,
            words_per_layer_k,
            words_per_layer_v,
            layout: None,
            layer_geoms: None,
        })
    }

    fn allocate_kv_cache_layered(
        &self,
        layers: usize,
        pool_blocks: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        kv_kind: i32,
        layout: Option<crate::kv_geometry::KvPoolLayout>,
        layer_geoms: Option<Vec<crate::config::LayerGeom>>,
    ) -> Result<DeviceKvCache, BackendError> {
        let (words_per_layer_k, words_per_layer_v) =
            DeviceKvCache::geometry(layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)?;
        let key_words = layout.as_ref().map_or(layers * words_per_layer_k, |l| l.key_total);
        let value_words = layout.as_ref().map_or(layers * words_per_layer_v, |l| l.value_total);
        let key_pool = self.alloc((key_words * 2).div_ceil(4) * 4)?;
        let value_pool = self.alloc((value_words * 2).div_ceil(4) * 4)?;
        for pool in [&key_pool, &value_pool] {
            // SAFETY: the pool is a live allocation of `pool.size` bytes.
            check(unsafe { fllm_cuda_memset(self.device, dev_ptr(pool)? as *mut c_void, 0, pool.size) })?;
        }
        Ok(DeviceKvCache {
            key_pool,
            value_pool,
            kv_kind,
            layers,
            pool_blocks,
            block_size,
            kv_heads,
            head_dim,
            value_dim,
            words_per_layer_k,
            words_per_layer_v,
            layout,
            layer_geoms,
        })
    }
}

pub struct CudaStream {
    raw: *mut RawStream,
    device: i32,
    /// Compute capability times ten of the device (0 when unknown, or AMD).
    cc: u32,
    /// Device copies of constant host tables (rope cos/sin, sinks, ALiBi slopes), by `Arc` address.
    tables: HashMap<usize, (Arc<Vec<f32>>, DeviceBuffer)>,
    cpu: CpuBackend,
    cpu_stream: CpuStream,
    next_id: Arc<AtomicU64>,
    /// Device buffers that weights streamed from host memory pass through (`host_linear`): the weight in its
    /// device layout, and the raw GGUF bytes for formats that are converted on the device.
    staging: Option<DeviceBuffer>,
    staging_raw: Option<DeviceBuffer>,
    staging_bias: Option<DeviceBuffer>,
    /// Page ranges (start -> end) of host weight memory that is page-locked for fast copies.
    pinned: std::collections::BTreeMap<usize, usize>,
    pin_failed: bool,
    /// A forward pass is running (`begin_step`) and the library caches the host data of its attention calls.
    step_open: bool,
    /// Block tables (address, length) and lengths (address, length) whose blocks were walked by `attention_paged` in this step.
    blocks_checked: Option<[usize; 4]>,
    /// Type of the activation buffers (`FLLM_ACT_DTYPE`). Operations without a narrow kernel run on FP32 copies (`bridge`).
    act: ActDtype,
    /// Persistent FP32 copies for those operations (grown on demand, never per call once warm).
    wide: [Option<DeviceBuffer>; 3],
    /// the FP32 copies a graph recorded before a slot grew still points to: kept alive, never freed while the stream lives
    wide_retired: Vec<DeviceBuffer>,
    /// Scores of the lightning indexer (`dsa_select`), grown on demand.
    dsa_scores: Option<DeviceBuffer>,
    /// Chosen pools of the k-pool indexer (`dsa_select`).
    dsa_psel: Option<DeviceBuffer>,
    /// True while `graph_begin`..`graph_end` is actively capturing this stream into a CUDA graph.
    capturing: bool,
}

// SAFETY: the raw stream is only used through `&mut self`.
unsafe impl Send for CudaStream {}

impl Drop for CudaStream {
    fn drop(&mut self) {
        for &start in self.pinned.keys() {
            // SAFETY: only ranges registered by `pin` are released.
            unsafe { fllm_cuda_host_unregister(start as *mut c_void) };
        }
        // SAFETY: `raw` is owned by this struct.
        unsafe { fllm_cuda_stream_destroy(self.raw) };
    }
}

impl CudaStream {
    /// Copies host bytes to the device. The weights of a host-streamed layer are page-locked piece by piece (`pin`): a tensor whose first or last page
    /// belongs to its neighbour is covered by several registered pieces. Neither runtime copies across pieces: the HSA runtime of ROCm refuses it
    /// ("invalid argument", seen on a Radeon 840M with MoE experts) and so does CUDA 13 (driver 580, measured on a T4 and an L4 with a Q8_0 model and a
    /// Qwen3-30B-A3B whose feed-forward weights stayed in host memory: every prompt step failed with "upload: invalid argument"; the same run with
    /// `FLLM_NO_HOST_PIN=1` was fine). A copy that touches a registered piece is therefore done piece by piece on every backend.
    fn upload_host(&mut self, dst: *mut u8, src: &[u8]) -> Result<(), BackendError> {
        if self.pinned.is_empty() || src.is_empty() {
            // SAFETY: the callers sized `dst` for `src`.
            return check(unsafe { fllm_cuda_upload(self.raw, dst.cast(), src.as_ptr().cast(), src.len()) });
        }
        let (start, end) = (src.as_ptr() as usize, src.as_ptr() as usize + src.len());
        let mut cur = start;
        while cur < end {
            let next = match self.pinned.range(..=cur).next_back() {
                Some((_, &e)) if e > cur => e,
                _ => self.pinned.range(cur..).next().map_or(end, |(&s, _)| s),
            };
            let stop = next.min(end).max(cur + 1);
            // SAFETY: `cur - start .. stop - start` lies inside `src`, and `dst` holds `src.len()` bytes.
            check(unsafe { fllm_cuda_upload(self.raw, dst.add(cur - start).cast(), cur as *const c_void, stop - cur) })?;
            cur = stop;
        }
        Ok(())
    }

    /// Page-lock the pages of `raw` that are not locked yet (read-only file mappings qualify). Failure disables pinning:
    /// copies from pageable memory work too, at about half the speed.
    fn pin(&mut self, raw: &[u8]) {
        use std::ops::Bound::Excluded;
        if self.pin_failed || raw.is_empty() {
            return;
        }
        // Bound the locked memory by the budget (docs/moe-streaming.md): pinning used to keep every
        // range it ever locked until the stream died, which on a model larger than RAM pinned more
        // host memory than the machine has and forced the mapping out of the page cache. Past the
        // budget copies run from pageable memory (about half the speed, but the model keeps
        // streaming from the SSD). `FLLM_PIN_BUDGET_MB` sizes the budget; 0 disables pinning.
        let budget_bytes = pin_budget_bytes();
        if budget_bytes == 0 {
            return;
        }
        let pinned_total0: usize = self.pinned.iter().map(|(&s, &e)| e.saturating_sub(s)).sum();
        if pinned_total0 >= budget_bytes {
            return;
        }
        let mut pinned_total = pinned_total0;
        const PAGE: usize = 4096;
        let (start, end) = (raw.as_ptr() as usize, raw.as_ptr() as usize + raw.len());
        // Model tensors (megabytes of a read-only file mapping) are rounded outwards so that one range covers the whole tensor. A
        // small buffer (a heap vector) shares its first and last page with other allocations: only the pages it fills completely
        // may be locked read-only, otherwise a later device-to-host copy into a neighbour fails with "invalid argument".
        let (a, b) = if raw.len() >= 1 << 20 {
            (start & !(PAGE - 1), (end + PAGE - 1) & !(PAGE - 1))
        } else {
            ((start + PAGE - 1) & !(PAGE - 1), end & !(PAGE - 1))
        };
        if a >= b {
            return;
        }
        let mut cur = a;
        if let Some((_, &end)) = self.pinned.range(..=a).next_back() {
            cur = cur.max(end);
        }
        let mut pieces = Vec::new();
        for (&s, &e) in self.pinned.range((Excluded(a), Excluded(b))) {
            if s > cur {
                pieces.push((cur, s));
            }
            cur = cur.max(e);
        }
        if cur < b {
            pieces.push((cur, b));
        }
        for (s, e) in pieces {
            if pinned_total + (e - s) > budget_bytes {
                // Past the budget: leave the rest pageable (the copies still work, slower).
                break;
            }
            // SAFETY: the range lies inside the caller's live mapping (page-rounded outwards, never unmapped while the
            // model is loaded).
            if unsafe { fllm_cuda_host_register(self.device, s as *mut c_void, e - s) } != 0 {
                self.pin_failed = true;
                return;
            }
            self.pinned.insert(s, e);
            pinned_total += e - s;
        }
    }

    fn alloc(&self, size: usize) -> Result<DeviceBuffer, BackendError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        check(unsafe { fllm_cuda_malloc(self.device, &mut ptr, size) })?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer::new(id, size, self.device as usize, Arc::new(CudaAlloc { ptr })))
    }

    /// Device copy of a constant table, uploaded once per `Arc`.
    fn table(&mut self, values: &Arc<Vec<f32>>) -> Result<*const f32, BackendError> {
        let key = Arc::as_ptr(values) as usize;
        if let Some((_, buf)) = self.tables.get(&key) {
            return Ok(dev_ptr(buf)? as *const f32);
        }
        let buf = self.alloc(values.len().max(1) * 4)?;
        // SAFETY: `buf` holds `values.len() * 4` bytes.
        check(unsafe {
            fllm_cuda_upload(self.raw, dev_ptr(&buf)?.cast(), values.as_ptr().cast(), values.len() * 4)
        })?;
        // pageable host memory is staged before the call returns; the Arc keeps the table alive.
        let ptr = dev_ptr(&buf)? as *const f32;
        self.tables.insert(key, (Arc::clone(values), buf));
        Ok(ptr)
    }

    fn copy_to_host(&mut self, buf: &DeviceBuffer) -> Result<DeviceBuffer, BackendError> {
        let mut bytes = vec![0u8; buf.size];
        self.download(&mut bytes, buf)?;
        let mut host = self.cpu.allocate_buffer(buf.size)?;
        self.cpu_stream.upload(&mut host, &bytes)?;
        Ok(host)
    }

    fn weight_to_host(&mut self, w: &DeviceWeight) -> Result<DeviceWeight, BackendError> {
        let mut buffer = self.copy_to_host(&w.buffer)?;
        let id = w.quant_type.to_gguf_type_id();
        // the device stores the GGUF blocks of these formats in its own aligned layout; the CPU backend reads the GGUF one
        if matches!(id, 2 | 3 | 6 | 7 | 8 | 14 | 20) && w.cols.is_multiple_of(if id == 14 { 256 } else { 32 }) {
            let mut bytes = vec![0u8; buffer.size];
            self.cpu_stream.download(&mut bytes, &buffer)?;
            let (rows, cols) = (w.rows, w.cols);
            let back = match id {
                8 => q8_0_from_device_layout(&bytes, rows, cols),
                14 => bytes.as_chunks::<224>().0.iter().flat_map(|b| b[..210].iter().copied()).collect(),
                20 => legacy_from_device_layout(&bytes, rows, cols, 2),
                k => legacy_from_device_layout(&bytes, rows, cols, k),
            };
            let mut host = self.cpu.allocate_buffer(back.len())?;
            self.cpu_stream.upload(&mut host, &back)?;
            buffer = host;
        }
        Ok(DeviceWeight {
            buffer,
            bias: w.bias.as_ref().map(|b| self.copy_to_host(b)).transpose()?,
            perm: w.perm.as_ref().map(|p| self.copy_to_host(p)).transpose()?,
            scale: 1.0,
            ..w.clone()
        })
    }

    fn copy_from_host(&mut self, host: &DeviceBuffer, dst: &mut DeviceBuffer) -> Result<(), BackendError> {
        let mut bytes = vec![0u8; dst.size.min(host.size)];
        self.cpu_stream.download(&mut bytes, host)?;
        self.upload(dst, &bytes)
    }

    /// Persistent FP32 scratch `slot`: a view of exactly `bytes` (the buffer is shared and grown on demand). The view must not be longer than
    /// the request: the FP32 operations it feeds derive the batch from `size` (`quantized_linear` wants `x.size` to be `batch * cols * 4`).
    fn wide_slot(&mut self, slot: usize, bytes: usize) -> Result<DeviceBuffer, BackendError> {
        if self.wide[slot].as_ref().is_none_or(|b| b.size < bytes) {
            // a CUDA graph recorded earlier may still point into the old buffer: it stays allocated
            if let Some(old) = self.wide[slot].take() {
                self.wide_retired.push(old);
            }
            self.wide[slot] = Some(self.alloc((bytes * 5 / 4).max(256))?);
        }
        self.wide[slot].as_ref().expect("allocated above").slice(0, bytes)
    }

    /// `dst` (FP32) = the first `count` values of the activation buffer `src`.
    fn widen_into(&mut self, dst: &DeviceBuffer, src: &DeviceBuffer, count: usize) -> Result<(), BackendError> {
        // SAFETY: both buffers hold `count` values of their types (activation buffers are sized for FP32).
        check(unsafe { fllm_cuda_na_convert(self.raw, dev_ptr(src)?.cast(), self.act.code(), dev_ptr(dst)?.cast(), 0, count) })
    }

    /// The activation buffer `dst` = the first `count` values of `src` (FP32).
    fn narrow_into(&mut self, dst: &DeviceBuffer, src: &DeviceBuffer, count: usize) -> Result<(), BackendError> {
        // SAFETY: as above.
        check(unsafe { fllm_cuda_na_convert(self.raw, dev_ptr(src)?.cast(), 0, dev_ptr(dst)?.cast(), self.act.code(), count) })
    }

    /// Run `f` as an FP32 stream (the operations of this file then read and write FP32 buffers).
    fn bridge<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved = self.act;
        self.act = ActDtype::F32;
        let r = f(self);
        self.act = saved;
        r
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tree_attention_paged(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        tree_mask: &[u8],
        prefix_len: usize,
        num_nodes: usize,
        layer_idx: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        let (dk, dv, heads) = (params.head_dim, params.value_dim, params.num_heads);
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        let tbl_bytes = unsafe { std::slice::from_raw_parts(block_tables.as_ptr().cast::<u8>(), block_tables.len() * 8) };
        let len_bytes = unsafe { std::slice::from_raw_parts(lengths.as_ptr().cast::<u8>(), lengths.len() * 8) };
        let mut dev_tables = self.alloc(tbl_bytes.len())?;
        self.upload(&mut dev_tables, tbl_bytes)?;
        let mut dev_lengths = self.alloc(len_bytes.len())?;
        self.upload(&mut dev_lengths, len_bytes)?;
        let mut dev_mask = self.alloc(tree_mask.len().max(1))?;
        self.upload(&mut dev_mask, tree_mask)?;
        check(unsafe {
            fllm_cuda_tree_attention(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                dev_ptr(&dev_tables)?.cast(),
                dev_ptr(&dev_lengths)?.cast(),
                dev_ptr(&dev_mask)?.cast(),
                to_c(prefix_len, "prefix_len")?,
                to_c(num_nodes, "num_nodes")?,
                to_c(rows, "rows")?,
                to_c(heads, "heads")?,
                to_c(params.num_kv_heads, "kv heads")?,
                to_c(dk, "key width")?,
                to_c(dv, "value width")?,
                to_c(params.stride, "stride")?,
                to_c(params.block_size, "block size")?,
                kv.kv_kind,
                params.scale,
                params.softcap.unwrap_or(0.0),
            )
        })
    }

    pub fn spec_verify_device(
        &mut self,
        draft: &[i32],
        target: &[i32],
        seq_length: i64,
    ) -> Result<(i32, i32, i64), BackendError> {
        let draft_bytes = unsafe { std::slice::from_raw_parts(draft.as_ptr().cast::<u8>(), draft.len() * 4) };
        let target_bytes = unsafe { std::slice::from_raw_parts(target.as_ptr().cast::<u8>(), target.len() * 4) };
        let seq_len_bytes = seq_length.to_ne_bytes();
        let mut dev_draft = self.alloc(draft_bytes.len())?;
        self.upload(&mut dev_draft, draft_bytes)?;
        let mut dev_target = self.alloc(target_bytes.len())?;
        self.upload(&mut dev_target, target_bytes)?;
        let dev_accepted = self.alloc(4)?;
        let dev_next = self.alloc(4)?;
        let mut dev_len = self.alloc(8)?;
        self.upload(&mut dev_len, &seq_len_bytes)?;
        check(unsafe {
            fllm_cuda_spec_verify(
                self.raw,
                dev_ptr(&dev_draft)?.cast(),
                dev_ptr(&dev_target)?.cast(),
                to_c(draft.len(), "num_draft")?,
                dev_ptr(&dev_accepted)?.cast(),
                dev_ptr(&dev_next)?.cast(),
                dev_ptr(&dev_len)?.cast(),
            )
        })?;
        let mut host_acc = [0u8; 4];
        let mut host_next = [0u8; 4];
        let mut host_len = [0u8; 8];
        self.download(&mut host_acc, &dev_accepted)?;
        self.download(&mut host_next, &dev_next)?;
        self.download(&mut host_len, &dev_len)?;
        Ok((
            i32::from_ne_bytes(host_acc),
            i32::from_ne_bytes(host_next),
            i64::from_ne_bytes(host_len),
        ))
    }

    fn glu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer, mode: c_int) -> Result<(), BackendError> {
        if gate.size != up.size || !gate.size.is_multiple_of(4) || out.size < gate.size {
            return Err(invalid("gated activation operands differ in size"));
        }
        if self.act.is_narrow() {
            // SAFETY: sizes checked above (buffers are sized for FP32, the narrow values fill the first half).
            return check(unsafe {
                fllm_cuda_na_glu(self.raw, self.act.code(), dev_ptr(gate)?.cast(), dev_ptr(up)?.cast(), dev_ptr(out)?.cast(), gate.size / 4, mode)
            });
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_glu(self.raw, dev_ptr(gate)?.cast(), dev_ptr(up)?.cast(), dev_ptr(out)?.cast(), gate.size / 4, mode)
        })
    }
}

impl CudaStream {
    /// `out = x * weight + bias` on narrow activations: the Marlin 4-bit GEMM reads and writes them as they are; every other weight format runs on FP32
    /// copies.
    fn narrow_linear(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
            return Err(invalid("linear input dimensions do not match"));
        }
        let batch = x.size / (cols * 4);
        if batch == 0 {
            return Ok(());
        }
        if out.size < batch * rows * 4 || bias.is_some_and(|b| b.size < rows * 4) {
            return Err(invalid("linear output or bias smaller than batch x rows"));
        }
        if let Some(group) = self.narrow_q4z_group(weight) {
            let bias_ptr = match bias {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            };
            // SAFETY: sizes checked above; the weight was uploaded by `upload_q4z` with scales of this activation type.
            let rc = unsafe {
                fllm_cuda_na_linear_q4z(
                    self.raw,
                    self.act.code(),
                    dev_ptr(&weight.buffer)?.cast(),
                    group as c_int,
                    dev_ptr(x)?.cast(),
                    dev_ptr(out)?.cast(),
                    std::ptr::null_mut(),
                    0.0,
                    bias_ptr,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0.0,
                )
            };
            match rc {
                0 => return Ok(()),
                3 => {
                    if self.act == ActDtype::Bf16 {
                        return Err(invalid(format!(
                            "{}: BF16 activations need the Marlin GEMM for 4-bit weights, which cannot take {rows}x{cols}; use FLLM_ACT_DTYPE=f32",
                            weight.name
                        )));
                    }
                }
                _ => return check(rc),
            }
        }
        let (xn, on) = (batch * cols, batch * rows);
        let kind = weight.quant_type.to_gguf_type_id();
        // dense 16-bit weights of the activations' own type: GEMV / cuBLASLt on the narrow arrays, no conversion either side
        if (kind == 30 && self.act == ActDtype::Bf16) || (kind == 1 && self.act == ActDtype::F16) {
            let bias_ptr = match bias {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            };
            // SAFETY: sizes checked above; the entry point validates alignment and declines (returns 3) without launching.
            let rc = unsafe {
                fllm_cuda_na_linear_dense(
                    self.raw,
                    self.act.code(),
                    dev_ptr(&weight.buffer)?.cast(),
                    kind as c_int,
                    dev_ptr(x)?.cast(),
                    dev_ptr(out)?.cast(),
                    bias_ptr,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                )
            };
            match rc {
                0 => return Ok(()),
                3 => {}
                _ => return check(rc),
            }
        }
        // K-quant weights at decode batch sizes: the int8 quantization of the integer dot-product kernel reads the narrow activations itself
        if matches!(kind, 12..=14) {
            let of = self.wide_slot(1, on * 4)?;
            let bias_ptr = match bias {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            };
            // SAFETY: sizes checked above; `of` holds `on` floats.
            let rc = unsafe {
                fllm_cuda_na_linear_kquant(
                    self.raw,
                    self.act.code(),
                    dev_ptr(&weight.buffer)?.cast(),
                    kind as c_int,
                    dev_ptr(x)?.cast(),
                    dev_ptr(&of)?.cast(),
                    bias_ptr,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                )
            };
            match rc {
                0 => return self.narrow_into(out, &of, on),
                3 => {}
                _ => return check(rc),
            }
        }
        let xf = self.wide_slot(0, xn * 4)?;
        let mut of = self.wide_slot(1, on * 4)?;
        self.widen_into(&xf, x, xn)?;
        self.bridge(|s| s.quantized_linear(&mut of, &xf, weight, bias))?;
        self.narrow_into(out, &of, on)
    }

    /// The group size (with bit 8 set for 8-bit Marlin) when the narrow GEMM takes this weight cleanly.
    fn narrow_q4z_group(&self, weight: &DeviceWeight) -> Option<usize> {
        if weight.perm.is_some() || weight.quant_type == QuantType::Nvfp4Marlin {
            return None;
        }
        if let Some(g) = weight.quant_type.q4z_group() {
            return matches!(g, 32 | 64 | 128).then_some(g);
        }
        if self.act != ActDtype::Bf16 {
            return weight.quant_type.q8z_marlin_group().filter(|g| matches!(g, 32 | 64 | 128)).map(|g| g | 256);
        }
        None
    }

    /// `residual += scale * (x * weight + bias)`; `false` when this weight needs the caller's linear + add.
    fn narrow_linear_add(&mut self, residual: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>, scale: f32) -> Result<bool, BackendError> {
        let Some(group) = self.narrow_q4z_group(weight) else {
            return Ok(false);
        };
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) || scale == 0.0 {
            return Ok(false);
        }
        let batch = x.size / (cols * 4);
        if batch == 0 || residual.size < batch * rows * 4 || bias.is_some_and(|b| b.size < rows * 4) {
            return Ok(false);
        }
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        // SAFETY: sizes checked above.
        let rc = unsafe {
            fllm_cuda_na_linear_q4z(
                self.raw,
                self.act.code(),
                dev_ptr(&weight.buffer)?.cast(),
                group as c_int,
                dev_ptr(x)?.cast(),
                std::ptr::null_mut(),
                dev_ptr(residual)?.cast(),
                scale,
                bias_ptr,
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
                to_c(batch, "batch")?,
                std::ptr::null(),
                std::ptr::null_mut(),
                0.0,
            )
        };
        match rc {
            0 => Ok(true),
            3 => Ok(false),
            _ => check(rc).map(|()| true),
        }
    }

    /// `residual += scale * (x * weight + bias)` and `out = rms_norm(residual) * norm` in two kernels (the add rides in the norm); `false` when this
    /// weight needs the caller's separate operations.
    #[allow(clippy::too_many_arguments)]
    fn narrow_linear_add_norm(
        &mut self,
        residual: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
        scale: f32,
        norm: &DeviceBuffer,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<bool, BackendError> {
        let Some(group) = self.narrow_q4z_group(weight) else {
            return Ok(false);
        };
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) || scale == 0.0 || norm.size != rows * 4 {
            return Ok(false);
        }
        let batch = x.size / (cols * 4);
        if batch == 0 || residual.size < batch * rows * 4 || out.size < batch * rows * 4 || bias.is_some_and(|b| b.size < rows * 4) {
            return Ok(false);
        }
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        // SAFETY: sizes checked above.
        let rc = unsafe {
            fllm_cuda_na_linear_q4z(
                self.raw,
                self.act.code(),
                dev_ptr(&weight.buffer)?.cast(),
                group as c_int,
                dev_ptr(x)?.cast(),
                std::ptr::null_mut(),
                dev_ptr(residual)?.cast(),
                scale,
                bias_ptr,
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
                to_c(batch, "batch")?,
                dev_ptr(norm)?.cast(),
                dev_ptr(out)?.cast(),
                eps,
            )
        };
        match rc {
            0 => Ok(true),
            3 => Ok(false),
            _ => check(rc).map(|()| true),
        }
    }

    /// Rotary embedding (with the per-head RMS norm of q and k in front when the weights are given) and the f16 KV cache write of narrow q, k and v.
    #[allow(clippy::too_many_arguments)]
    fn narrow_rope_kv(
        &mut self,
        q: &mut DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        q_norm: Option<&DeviceBuffer>,
        k_norm: Option<&DeviceBuffer>,
        eps: f32,
        kv: &DeviceKvCache,
        layer_idx: usize,
        positions: &[usize],
        slots: &[usize],
        params: &RopeParams,
    ) -> Result<bool, BackendError> {
        if kv.kv_kind != 1 || params.rope_dim == 0 || params.rope_dim > params.dim || positions.len() != slots.len() {
            return Ok(false);
        }
        let rows = positions.len();
        if rows == 0 {
            return Ok(true);
        }
        let (dk, dv) = (kv.head_dim, kv.value_dim);
        if dk != params.dim || kv.kv_heads != params.kv_heads {
            return Ok(false);
        }
        params.validate(positions, q.size, k.size)?;
        validate_kv_write(kv, layer_idx, slots, k.size, v.size)?;
        let cos = self.table(&params.cos)?;
        let sin = self.table(&params.sin)?;
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let slot_ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let norm_ptr = |w: Option<&DeviceBuffer>| -> Result<*const f32, BackendError> {
            Ok(match w {
                Some(w) if w.size == dk * 4 => dev_ptr(w)? as *const f32,
                Some(_) => return Err(invalid("the fused QK norm needs per-head norm weights")),
                None => std::ptr::null(),
            })
        };
        // SAFETY: sizes, table coverage and slot ranges validated above; positions and slots are staged by the library before the launch.
        let rc = unsafe {
            fllm_cuda_na_rope_kv(
                self.raw,
                self.act.code(),
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                pos.as_ptr(),
                slot_ids.as_ptr(),
                to_c(rows, "rows")?,
                cos,
                sin,
                norm_ptr(q_norm)?,
                norm_ptr(k_norm)?,
                eps,
                to_c(params.heads, "heads")?,
                to_c(kv.kv_heads, "kv heads")?,
                to_c(dk, "head width")?,
                to_c(dv, "value width")?,
                to_c(params.rope_dim / 2, "rope width")?,
                c_int::from(params.neox),
            )
        };
        fused_result(rc)
    }
}

impl CudaStream {
    /// The scoring and the top-k selection of `dsa_select` once the keys are in the store (shapes checked by the callers).
    #[allow(clippy::too_many_arguments)]
    fn dsa_scores_topk(
        &mut self,
        sel: &mut DeviceBuffer,
        store: &DeviceBuffer,
        q: &DeviceBuffer,
        w: &DeviceBuffer,
        ape: Option<&DeviceBuffer>,
        block_tables: &[i64],
        lengths: &[i64],
        p: &DsaParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        let (heads, dim, topk) = (p.heads, p.dim, p.topk);
        let width = p.store_width();
        let sel_width = p.sel_width();
        let pooled = p.kpool > 1;
        let max_len = lengths.iter().map(|&n| n as usize).max().unwrap_or(1);
        // rows that need scores are scored in chunks of at most 4M (row, position) pairs, so that one launch stays short (display watchdogs)
        let chunk = if max_len > topk { (4usize << 20).div_euclid(max_len).clamp(1, rows) } else { rows };
        let score_bytes = if max_len > topk { chunk * max_len * 4 } else { 16 };
        if self.dsa_scores.as_ref().is_none_or(|b| b.size < score_bytes) {
            self.dsa_scores = None;
            self.dsa_scores = Some(self.alloc(score_bytes.max(256))?);
        }
        let psel_bytes = if pooled { rows * (topk / p.kpool).max(1) * 4 } else { 16 };
        if self.dsa_psel.as_ref().is_none_or(|b| b.size < psel_bytes) {
            self.dsa_psel = None;
            self.dsa_psel = Some(self.alloc(psel_bytes.max(256))?);
        }
        let scores = self.dsa_scores.as_ref().ok_or_else(|| invalid("score buffer"))?;
        let psel = self.dsa_psel.as_ref().ok_or_else(|| invalid("pool selection buffer"))?;
        let ape_ptr = match ape {
            Some(a) if pooled => dev_ptr(a)?.cast_const().cast(),
            _ => std::ptr::null(),
        };
        let mut r0 = 0;
        while r0 < rows {
            let r1 = (r0 + chunk).min(rows);
            let tables = &block_tables[r0 * p.stride..r1 * p.stride];
            // SAFETY: the pointers address rows r0..r1 of buffers checked above; the host arrays are staged before the call returns.
            check(unsafe {
                fllm_cuda_dsa_select(
                    self.raw,
                    dev_ptr(q)?.add(r0 * heads * dim * 4).cast(),
                    dev_ptr(w)?.add(r0 * heads * 4).cast(),
                    dev_ptr(store)?.cast(),
                    ape_ptr,
                    tables.as_ptr(),
                    tables.len(),
                    lengths[r0..r1].as_ptr(),
                    dev_ptr(scores)?.cast(),
                    max_len,
                    dev_ptr(sel)?.add(r0 * sel_width * 4).cast(),
                    dev_ptr(psel)?.add(r0 * (topk / p.kpool.max(1)).max(1) * 4).cast(),
                    to_c(r1 - r0, "rows")?,
                    to_c(heads, "heads")?,
                    to_c(dim, "dim")?,
                    to_c(width, "width")?,
                    to_c(topk, "top-k")?,
                    to_c(p.kpool.max(1), "pool size")?,
                    c_int::from(p.always_tail),
                    to_c(p.stride, "block table stride")?,
                    to_c(p.block_size, "block size")?,
                    p.scale,
                    p.head_scale,
                )
            })?;
            r0 = r1;
        }
        Ok(())
    }
}

impl Stream for CudaStream {
    fn act_dtype(&self) -> ActDtype {
        self.act
    }

    fn set_act_dtype(&mut self, dtype: ActDtype) -> bool {
        let ok = match dtype {
            ActDtype::F32 => true,
            ActDtype::F16 => self.cc >= 75,
            ActDtype::Bf16 => self.cc >= 80,
        };
        if ok {
            self.act = dtype;
        }
        ok
    }

    fn upload_activations(&mut self, dst: &mut DeviceBuffer, src: &[f32]) -> Result<(), BackendError> {
        use rayon::prelude::*;
        let bits: Vec<u16> = match self.act {
            ActDtype::F32 => {
                // SAFETY: an f32 slice is plain bytes.
                let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) };
                return self.upload(dst, bytes);
            }
            ActDtype::F16 => src.par_iter().map(|&v| half::f16::from_f32(v).to_bits()).collect(),
            ActDtype::Bf16 => src.par_iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect(),
        };
        // SAFETY: a u16 slice is plain bytes.
        let bytes = unsafe { std::slice::from_raw_parts(bits.as_ptr().cast::<u8>(), bits.len() * 2) };
        self.upload(dst, bytes)
    }

    fn widen_activations(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        if !self.act.is_narrow() {
            return self.copy_buffer(dst, src);
        }
        let count = dst.size.min(src.size) / 4;
        self.widen_into(dst, src, count)
    }

    fn narrow_activations(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        if !self.act.is_narrow() {
            return self.copy_buffer(dst, src);
        }
        let count = dst.size.min(src.size) / 4;
        self.narrow_into(dst, src, count)
    }

    fn check_activations(&mut self, buf: &DeviceBuffer, count: usize) -> Result<Option<(f32, u32)>, BackendError> {
        let (mut max_abs, mut bad) = (0f32, 0 as c_int);
        // SAFETY: `buf` holds at least `count` values of the stream's activation type (callers pass rows x width).
        check(unsafe { fllm_cuda_na_check(self.raw, self.act.code(), dev_ptr(buf)?.cast(), count, &mut max_abs, &mut bad) })?;
        Ok(Some((max_abs, bad.max(0) as u32)))
    }

    fn split_columns(&mut self, dst: [&mut DeviceBuffer; 3], src: &DeviceBuffer, rows: usize, widths: [usize; 3]) -> Result<bool, BackendError> {
        let total = rows * widths.iter().sum::<usize>();
        let [d0, d1, d2] = dst;
        if rows == 0 || src.size < total * 4 || d0.size < rows * widths[0] * 4 || d1.size < rows * widths[1] * 4 || d2.size < rows * widths[2] * 4 {
            return Err(invalid("column split: buffers smaller than rows x widths"));
        }
        // SAFETY: sizes checked above (narrow arrays fill the first half of FP32-sized buffers).
        check(unsafe {
            fllm_cuda_na_split3(
                self.raw,
                self.act.code(),
                dev_ptr(src)?.cast(),
                dev_ptr(d0)?.cast(),
                dev_ptr(d1)?.cast(),
                dev_ptr(d2)?.cast(),
                to_c(rows, "rows")?,
                to_c(widths[0], "width")?,
                to_c(widths[1], "width")?,
                to_c(widths[2], "width")?,
            )
        })?;
        Ok(true)
    }

    fn glu_merged(&mut self, out: &mut DeviceBuffer, gu: &DeviceBuffer, rows: usize, ff: usize, geglu: bool) -> Result<bool, BackendError> {
        if rows == 0 || gu.size < rows * 2 * ff * 4 || out.size < rows * ff * 4 {
            return Err(invalid("merged gated activation: buffers smaller than rows x ff"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_na_glu_merged(self.raw, self.act.code(), dev_ptr(gu)?.cast(), dev_ptr(out)?.cast(), to_c(rows, "rows")?, to_c(ff, "ff")?, c_int::from(geglu)) })?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write_qkv(
        &mut self,
        q_out: &mut DeviceBuffer,
        qkv: &DeviceBuffer,
        widths: [usize; 3],
        bias: Option<&DeviceBuffer>,
        q_norm: Option<&DeviceBuffer>,
        k_norm: Option<&DeviceBuffer>,
        eps: f32,
        kv: &DeviceKvCache,
        layer_idx: usize,
        positions: &[usize],
        slots: &[usize],
        params: &RopeParams,
    ) -> Result<bool, BackendError> {
        if kv.kv_kind != 1 || params.rope_dim == 0 || params.rope_dim > params.dim || positions.len() != slots.len() {
            return Ok(false);
        }
        let rows = positions.len();
        if rows == 0 {
            return Ok(true);
        }
        let (dk, dv) = (kv.head_dim, kv.value_dim);
        let total: usize = widths.iter().sum();
        if dk != params.dim
            || kv.kv_heads != params.kv_heads
            || widths != [params.heads * dk, kv.kv_heads * dk, kv.kv_heads * dv]
            || qkv.size < rows * total * 4
            || q_out.size < rows * widths[0] * 4
            || bias.is_some_and(|b| b.size < total * 4)
        {
            return Ok(false);
        }
        let k_bytes = rows * widths[1] * 4;
        validate_kv_write(kv, layer_idx, slots, k_bytes, rows * widths[2] * 4)?;
        let cos = self.table(&params.cos)?;
        let sin = self.table(&params.sin)?;
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let slot_ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let ptr_or_null = |w: Option<&DeviceBuffer>| -> Result<*const f32, BackendError> {
            Ok(match w {
                Some(w) => dev_ptr(w)? as *const f32,
                None => std::ptr::null(),
            })
        };
        if q_norm.is_some_and(|w| w.size != dk * 4) || k_norm.is_some_and(|w| w.size != dk * 4) {
            return Ok(false);
        }
        // SAFETY: sizes, table coverage and slot ranges validated above; positions and slots are staged by the library before the launch.
        let rc = unsafe {
            fllm_cuda_na_rope_kv_qkv(
                self.raw,
                self.act.code(),
                dev_ptr(q_out)?.cast(),
                dev_ptr(qkv)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                pos.as_ptr(),
                slot_ids.as_ptr(),
                to_c(rows, "rows")?,
                cos,
                sin,
                ptr_or_null(q_norm)?,
                ptr_or_null(k_norm)?,
                ptr_or_null(bias)?,
                eps,
                to_c(params.heads, "heads")?,
                to_c(kv.kv_heads, "kv heads")?,
                to_c(dk, "head width")?,
                to_c(dv, "value width")?,
                to_c(params.rope_dim / 2, "rope width")?,
                c_int::from(params.neox),
            )
        };
        fused_result(rc)
    }

    fn reserve_workspace(&mut self, rows: usize, cols: usize, out_cols: usize) -> Result<(), BackendError> {
        // SAFETY: plain call on a live stream.
        check(unsafe { fllm_cuda_reserve_workspace(self.raw, to_c(rows, "rows")?, to_c(cols, "cols")?, to_c(out_cols, "out cols")?) })
    }

    fn quantized_linear_wide(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        self.bridge(|s| s.quantized_linear(out, x, weight, bias))
    }

    fn begin_step(&mut self) {
        // SAFETY: plain call on a live stream.
        let ok = unsafe { fllm_cuda_step_begin(self.raw) } == 0;
        self.step_open = ok && prefill_switch(PrefillSwitch::StepCache) != 0;
        self.blocks_checked = None;
    }

    fn end_step(&mut self) {
        // SAFETY: plain call on a live stream.
        unsafe { fllm_cuda_step_end(self.raw) };
        self.step_open = false;
        self.blocks_checked = None;
    }

    fn synchronize(&mut self) -> Result<(), BackendError> {
        // SAFETY: live stream.
        check(unsafe { fllm_cuda_stream_sync(self.raw) })
    }

    fn raw_stream_ptr(&mut self) -> *mut std::ffi::c_void {
        self.raw.cast()
    }

    fn device_all_reduce(&mut self, buf: &mut DeviceBuffer, len: usize, group: &dyn crate::comm::DeviceCollectives) -> Result<bool, BackendError> {
        use crate::comm::DType;
        let dtype = match self.act {
            ActDtype::F32 => DType::F32,
            ActDtype::F16 => DType::F16,
            ActDtype::Bf16 => DType::Bf16,
        };
        if len == 0 {
            return Ok(true);
        }
        if len * dtype.size() > buf.size {
            return Err(invalid(format!("all-reduce of {len} values on a {} byte buffer", buf.size)));
        }
        let ptr = dev_ptr(buf)? as u64;
        // SAFETY: live stream; the call enqueues the deferred work of the stream and returns the native handle (null on error).
        let native = unsafe { fllm_cuda_stream_native(self.raw) };
        if native.is_null() {
            return Err(BackendError::BufferError("cannot get the native stream for the all-reduce".into()));
        }
        group.all_reduce(ptr, len, dtype, native as u64).map_err(BackendError::BufferError)?;
        Ok(true)
    }

    /// The attention-DP branch gather's device all-gather over this stream (the FP32 activations).
    fn device_all_gather(
        &mut self,
        buf: &DeviceBuffer,
        len: usize,
        recv: &mut DeviceBuffer,
        group: &dyn crate::comm::DeviceCollectives,
    ) -> Result<bool, BackendError> {
        use crate::comm::DType;
        if self.act != ActDtype::F32 {
            return Ok(false);
        }
        if len == 0 {
            return Ok(true);
        }
        let recv_values = recv.size / 4;
        if !recv_values.is_multiple_of(len) {
            return Err(invalid(format!("all-gather recv buffer of {recv_values} values is not a whole multiple of the per-rank count {len}")));
        }
        if len * 4 > buf.size {
            return Err(invalid(format!("all-gather of {len} values per rank on {} / {} byte buffers", buf.size, recv.size)));
        }
        let send_ptr = dev_ptr(buf)? as u64;
        let recv_ptr = dev_ptr(recv)? as u64;
        // SAFETY: live stream; the call enqueues the deferred work of the stream and returns the native handle (null on error).
        let native = unsafe { fllm_cuda_stream_native(self.raw) };
        if native.is_null() {
            return Err(BackendError::BufferError("cannot get the native stream for the all-gather".into()));
        }
        group.all_gather(send_ptr, recv_ptr, len, DType::F32, native as u64).map_err(BackendError::BufferError)?;
        Ok(true)
    }

    /// The expert dispatch's device all-to-all over this stream (the FP32 activations of the grouped shape).
    fn device_all_to_all(
        &mut self,
        send: &DeviceBuffer,
        send_counts: &[usize],
        recv: &mut DeviceBuffer,
        recv_counts: &[usize],
        group: &dyn crate::comm::DeviceCollectives,
    ) -> Result<bool, BackendError> {
        use crate::comm::DType;
        if self.act != ActDtype::F32 {
            return Ok(false);
        }
        let send_total: usize = send_counts.iter().sum();
        let recv_total: usize = recv_counts.iter().sum();
        if send_total * 4 > send.size || recv_total * 4 > recv.size {
            return Err(invalid(format!("all-to-all of {send_total} sent / {recv_total} received values on {} / {} byte buffers", send.size, recv.size)));
        }
        let send_ptr = dev_ptr(send)? as u64;
        let recv_ptr = dev_ptr(recv)? as u64;
        // SAFETY: live stream; the call enqueues the deferred work of the stream and returns the native handle (null on error).
        let native = unsafe { fllm_cuda_stream_native(self.raw) };
        if native.is_null() {
            return Err(BackendError::BufferError("cannot get the native stream for the all-to-all".into()));
        }
        group.all_to_all(send_ptr, send_counts, recv_ptr, recv_counts, DType::F32, native as u64).map_err(BackendError::BufferError)?;
        Ok(true)
    }

    fn wait_stream(&mut self, other: &mut dyn Stream) -> Result<(), BackendError> {
        let other_ptr = other.raw_stream_ptr() as *mut RawStream;
        if !other_ptr.is_null() {
            // SAFETY: both streams are live.
            check(unsafe { fllm_cuda_stream_wait_stream(self.raw, other_ptr) })?;
        }
        Ok(())
    }

    fn upload(&mut self, dst: &mut DeviceBuffer, src: &[u8]) -> Result<(), BackendError> {
        if src.len() > dst.size {
            return Err(BackendError::BufferError(format!(
                "upload of {} bytes into a {} byte buffer",
                src.len(),
                dst.size
            )));
        }
        self.upload_host(dev_ptr(dst)?, src)
    }

    fn download(&mut self, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError> {
        if dst.len() > src.size {
            return Err(BackendError::BufferError(format!(
                "download of {} bytes from a {} byte buffer",
                dst.len(),
                src.size
            )));
        }
        // SAFETY: bounds checked above; the call returns after the copy completed.
        check(unsafe { fllm_cuda_download(self.raw, dst.as_mut_ptr().cast(), dev_ptr(src)?.cast(), dst.len()) })
    }

    fn download_async(&mut self, slot: usize, dst: &mut [u8], src: &DeviceBuffer) -> Result<(), BackendError> {
        if slot > 1 {
            return Err(BackendError::BufferError(format!("download slot {slot} out of range (0 or 1)")));
        }
        if dst.len() > src.size {
            return Err(BackendError::BufferError(format!(
                "download of {} bytes from a {} byte buffer",
                dst.len(),
                src.size
            )));
        }
        // The copy lands in the slot's pinned buffer; `dst` is only the size
        // witness here (its bytes are filled by download_collect).
        check(unsafe { fllm_cuda_download_async(self.raw, slot as c_int, dev_ptr(src)?.cast(), dst.len()) })
    }

    fn download_collect(&mut self, slot: usize, dst: &mut [u8]) -> Result<(), BackendError> {
        if slot > 1 {
            return Err(BackendError::BufferError(format!("download slot {slot} out of range (0 or 1)")));
        }
        check(unsafe { fllm_cuda_download_wait(self.raw, slot as c_int, dst.as_mut_ptr().cast(), dst.len()) })
    }

    fn copy_buffer(&mut self, dst: &mut DeviceBuffer, src: &DeviceBuffer) -> Result<(), BackendError> {
        let bytes = dst.size.min(src.size);
        // SAFETY: both buffers hold at least `bytes`.
        check(unsafe { fllm_cuda_copy(self.raw, dev_ptr(dst)?.cast(), dev_ptr(src)?.cast(), bytes) })
    }

    fn embedding_lookup(&mut self, out: &mut DeviceBuffer, ids: &[i64], weight: &DeviceWeight) -> Result<(), BackendError> {
        let kind = weight.quant_type.to_gguf_type_id();
        let raw_q4z = matches!(kind, 0x8000_0210..=0x8000_0212);
        let raw_q8z = weight.quant_type.q8z_group().is_some() && !weight.quant_type.is_q8zp() && weight.quant_type.q8z_marlin_group().is_none();
        if !NATIVE_KINDS.contains(&kind) && kind != 20 && kind != 39 && !weight.quant_type.is_bnb() && !raw_q4z && !raw_q8z {
            return Err(BackendError::UnsupportedQuant(weight.quant_type));
        }
        if let Some(&id) = ids.iter().find(|&&id| id < 0 || id as usize >= weight.rows) {
            return Err(invalid(format!("embedding token id {id} out of bounds")));
        }
        if ids.is_empty() {
            return Ok(());
        }
        if out.size < ids.len() * weight.cols * 4 {
            return Err(invalid("embedding output smaller than ids x hidden"));
        }
        let cuda_kind = if raw_q4z { kind & !0x200 } else { kind };
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_embedding(
                self.raw,
                dev_ptr(&weight.buffer)?.cast(),
                cuda_kind as c_int,
                ids.as_ptr(),
                to_c(ids.len(), "token count")?,
                dev_ptr(out)?.cast(),
                to_c(weight.cols, "hidden size")?,
            )
        })
    }

    fn rms_norm(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceBuffer, eps: f32) -> Result<(), BackendError> {
        let cols = weight.size / 4;
        if cols == 0 || !x.size.is_multiple_of(cols * 4) || out.size < x.size {
            return Err(invalid("rms_norm input is not rows of the weight width"));
        }
        let rows = x.size / (cols * 4);
        if self.act.is_narrow() {
            // SAFETY: sizes checked above; activation buffers are sized for FP32, the narrow rows fill the first half.
            return check(unsafe {
                fllm_cuda_na_rms_norm(
                    self.raw,
                    self.act.code(),
                    dev_ptr(x)?.cast(),
                    std::ptr::null(),
                    0.0,
                    dev_ptr(weight)?.cast(),
                    dev_ptr(out)?.cast(),
                    to_c(rows, "rows")?,
                    to_c(cols, "width")?,
                    eps,
                )
            });
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_rms_norm(self.raw, dev_ptr(x)?.cast(), dev_ptr(weight)?.cast(), dev_ptr(out)?.cast(), to_c(rows, "rows")?, to_c(cols, "width")?, eps)
        })
    }

    fn rms_norm_grouped(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        groups: usize,
    ) -> Result<(), BackendError> {
        if groups == 0 {
            return Err(invalid("rms_norm_grouped requires groups > 0"));
        }
        if groups == 1 {
            return self.rms_norm(out, x, weight, eps);
        }
        let cols = weight.size / 4;
        if cols == 0 || !x.size.is_multiple_of(cols * 4) || out.size < x.size {
            return Err(invalid("rms_norm_grouped input is not rows of the weight width"));
        }
        if !cols.is_multiple_of(groups) {
            return Err(invalid("rms_norm_grouped weight width is not divisible by groups"));
        }
        let rows = x.size / (cols * 4);
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_rms_norm_grouped(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(weight)?.cast(),
                dev_ptr(out)?.cast(),
                to_c(rows, "rows")?,
                to_c(cols, "width")?,
                to_c(groups, "groups")?,
                eps,
            )
        })
    }

    fn layer_norm(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        eps: f32,
    ) -> Result<(), BackendError> {
        let cols = weight.size / 4;
        if cols == 0 || !x.size.is_multiple_of(cols * 4) || out.size < x.size {
            return Err(invalid("layer_norm input is not rows of the weight width"));
        }
        if bias.is_some_and(|b| b.size < cols * 4) {
            return Err(invalid("layer_norm bias width differs from weight"));
        }
        let rows = x.size / (cols * 4);
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_layer_norm(self.raw, dev_ptr(x)?.cast(), dev_ptr(weight)?.cast(), bias_ptr, dev_ptr(out)?.cast(), to_c(rows, "rows")?, to_c(cols, "width")?, eps)
        })
    }

    fn rope(&mut self, q: &mut DeviceBuffer, k: &mut DeviceBuffer, positions: &[usize], params: &RopeParams) -> Result<(), BackendError> {
        params.validate(positions, q.size, k.size)?;
        if positions.is_empty() {
            return Ok(());
        }
        let cos = self.table(&params.cos)?;
        let sin = self.table(&params.sin)?;
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        if self.act.is_narrow() {
            // SAFETY: `validate` checked table coverage and buffer sizes (narrow rows fill the first half of FP32-sized buffers).
            return check(unsafe {
                fllm_cuda_na_rope(
                    self.raw,
                    self.act.code(),
                    dev_ptr(q)?.cast(),
                    dev_ptr(k)?.cast(),
                    pos.as_ptr(),
                    to_c(positions.len(), "rows")?,
                    cos,
                    sin,
                    to_c(params.heads, "heads")?,
                    to_c(params.kv_heads, "kv heads")?,
                    to_c(params.dim, "head width")?,
                    to_c(params.rope_dim / 2, "rope width")?,
                    c_int::from(params.neox),
                )
            });
        }
        // SAFETY: `validate` checked table coverage and buffer sizes.
        check(unsafe {
            fllm_cuda_rope(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                pos.as_ptr(),
                to_c(positions.len(), "rows")?,
                cos,
                sin,
                to_c(params.heads, "heads")?,
                to_c(params.kv_heads, "kv heads")?,
                to_c(params.dim, "head width")?,
                to_c(params.rope_dim / 2, "rope width")?,
                c_int::from(params.neox),
            )
        })
    }

    fn moe_topk(
        &mut self,
        logits: &DeviceBuffer,
        ids: &mut DeviceBuffer,
        weights: &mut DeviceBuffer,
        rows: usize,
        experts: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(), BackendError> {
        if logits.size < rows * experts * 4 || ids.size < rows * k * 4 || weights.size < rows * k * 4 {
            return Err(invalid("moe_topk: buffers too small"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_moe_route(
                self.raw,
                dev_ptr(logits)?.cast(),
                dev_ptr(ids)?.cast(),
                dev_ptr(weights)?.cast(),
                to_c(rows, "rows")?,
                to_c(experts, "experts")?,
                to_c(k, "k")?,
                c_int::from(normalize),
                scale,
            )
        })
    }

    fn swiglu_oai(
        &mut self,
        out: &mut DeviceBuffer,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        alpha: f32,
        limit: f32,
    ) -> Result<(), BackendError> {
        let count = gate.size / 4;
        if up.size < count * 4 || out.size < count * 4 {
            return Err(invalid("swiglu_oai: buffers too small"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_swiglu_oai(self.raw, dev_ptr(gate)?.cast(), dev_ptr(up)?.cast(), dev_ptr(out)?.cast(), count, alpha, limit)
        })
    }

    fn moe_linear(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        table: &DeviceBuffer,
        bias_table: Option<&DeviceBuffer>,
        ids: &DeviceBuffer,
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        slots: usize,
        x_div: usize,
    ) -> Result<(), BackendError> {
        self.moe_linear_scaled(out, x, table, bias_table, None, ids, quant_type, rows, cols, slots, x_div)
    }

    fn moe_linear_scaled(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        table: &DeviceBuffer,
        bias_table: Option<&DeviceBuffer>,
        w_scales: Option<&DeviceBuffer>,
        ids: &DeviceBuffer,
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        slots: usize,
        x_div: usize,
    ) -> Result<(), BackendError> {
        let kind = quant_type.to_gguf_type_id();
        let q4zm = matches!(kind, 0x8000_0110..=0x8000_0112);
        let k_quant = matches!(kind, 10..=14 | 16..=19 | 21 | 22);
        let q4z_group = quant_type.q4z_group().filter(|_| !quant_type.is_q4zp());
        let q8z_group = quant_type.q8z_group().filter(|_| !quant_type.is_q8zp());
        let align = if q4zm {
            128
        } else if kind == 40 || kind == 42 {
            64
        } else {
            k_quant.then_some(256).or(q4z_group).or(q8z_group).unwrap_or(32)
        };
        if !(q4zm || k_quant || q4z_group.is_some() || q8z_group.is_some() || kind == 40 || kind == 42 || matches!(kind, 2 | 3 | 6 | 7 | 8 | 20 | 39))
            || !cols.is_multiple_of(align)
            || (q4zm && !rows.is_multiple_of(64))
            || x_div == 0
        {
            return Err(BackendError::UnsupportedQuant(quant_type));
        }
        if (q4zm || kind == 14) && w_scales.is_some() {
            return Err(invalid("moe_linear_scaled: weight format does not support per-expert scales"));
        }
        let inputs = slots.div_ceil(x_div);
        if x.size < inputs * cols * 4 || out.size < slots * rows * 4 || ids.size < slots * 4 {
            return Err(invalid("moe_linear: buffers too small"));
        }
        let act_dt = c_int::from(q4zm && self.act == ActDtype::F16);
        // SAFETY: sizes checked above; the table was built by `upload_pointer_table` for weights of `quant_type`.
        check(unsafe {
            fllm_cuda_moe_linear_scaled(
                self.raw,
                dev_ptr(table)?.cast(),
                match bias_table {
                    Some(b) => dev_ptr(b)?.cast(),
                    None => std::ptr::null(),
                },
                match w_scales {
                    Some(s) => dev_ptr(s)?.cast(),
                    None => std::ptr::null(),
                },
                kind as c_int,
                dev_ptr(ids)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(out)?.cast(),
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
                to_c(slots, "slots")?,
                to_c(x_div, "x_div")?,
                act_dt,
            )
        })
    }

    fn moe_linear_glu(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        table_gate: &DeviceBuffer,
        table_up: &DeviceBuffer,
        bias_gate: Option<&DeviceBuffer>,
        bias_up: Option<&DeviceBuffer>,
        ids: &DeviceBuffer,
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        slots: usize,
        x_div: usize,
        glu: MoeGlu,
    ) -> Result<bool, BackendError> {
        self.moe_linear_glu_scaled(out, x, table_gate, table_up, bias_gate, bias_up, None, ids, quant_type, rows, cols, slots, x_div, glu)
    }

    fn moe_linear_glu_scaled(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        table_gate: &DeviceBuffer,
        table_up: &DeviceBuffer,
        bias_gate: Option<&DeviceBuffer>,
        bias_up: Option<&DeviceBuffer>,
        w_scales: Option<&DeviceBuffer>,
        ids: &DeviceBuffer,
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        slots: usize,
        x_div: usize,
        glu: MoeGlu,
    ) -> Result<bool, BackendError> {
        let kind = quant_type.to_gguf_type_id();
        let is_marlin = matches!(kind, 0x8000_0110..=0x8000_0112) && rows.is_multiple_of(64) && cols.is_multiple_of(128) && w_scales.is_none() && glu.mode != 3;
        let is_q4k = matches!(kind, 10 | 11 | 12 | 16 | 17 | 18 | 19 | 21 | 22)
            && self.act == ActDtype::F32
            && cols.is_multiple_of(256)
            && !is_exact_math();
        if self.cc < 75 || (!is_marlin && !is_q4k) || x_div == 0 {
            return Ok(false);
        }
        let inputs = slots.div_ceil(x_div);
        if x.size < inputs * cols * 4 || out.size < slots * rows * 4 || ids.size < slots * 4 {
            return Err(invalid("moe_linear_glu: buffers too small"));
        }
        let act_dt = c_int::from(self.act == ActDtype::F16);
        check(unsafe {
            fllm_cuda_moe_linear_glu_scaled(
                self.raw,
                dev_ptr(table_gate)?.cast(),
                dev_ptr(table_up)?.cast(),
                match bias_gate {
                    Some(b) => dev_ptr(b)?.cast(),
                    None => std::ptr::null(),
                },
                match bias_up {
                    Some(b) => dev_ptr(b)?.cast(),
                    None => std::ptr::null(),
                },
                match w_scales {
                    Some(s) => dev_ptr(s)?.cast(),
                    None => std::ptr::null(),
                },
                kind as c_int,
                dev_ptr(ids)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(out)?.cast(),
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
                to_c(slots, "slots")?,
                to_c(x_div, "x_div")?,
                glu.mode as c_int,
                glu.alpha,
                glu.limit,
                act_dt,
            )
        })?;
        Ok(true)
    }

    fn moe_combine(
        &mut self,
        out: &mut DeviceBuffer,
        y: &DeviceBuffer,
        weights: &DeviceBuffer,
        tokens: usize,
        k: usize,
        hidden: usize,
    ) -> Result<(), BackendError> {
        if out.size < tokens * hidden * 4 || y.size < tokens * k * hidden * 4 || weights.size < tokens * k * 4 {
            return Err(invalid("moe_combine: buffers too small"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_moe_combine(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(y)?.cast(),
                dev_ptr(weights)?.cast(),
                to_c(tokens, "tokens")?,
                to_c(k, "k")?,
                to_c(hidden, "hidden")?,
            )
        })
    }

    fn moe_route_ex(
        &mut self,
        logits: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        ids: &mut DeviceBuffer,
        weights: &mut DeviceBuffer,
        rows: usize,
        experts: usize,
        k: usize,
        route: &MoeRoute,
    ) -> Result<(), BackendError> {
        moe::route_ex(self.raw, logits, bias, ids, weights, rows, experts, k, route)
    }

    fn moe_align(&mut self, ids: &DeviceBuffer, sort: &mut MoeSort, expert_offset: usize, num_local: usize) -> Result<(), BackendError> {
        moe::align(self.raw, ids, sort, expert_offset, num_local)
    }

    fn moe_align_masked_host(&mut self, ids_h: &[i32], resident_mask: &[bool], sort: &mut MoeSort) -> Result<(), BackendError> {
        moe::align_masked_host(self, ids_h, resident_mask, sort)
    }

    fn moe_grouped_linear(&mut self, call: MoeGrouped<'_>) -> Result<(), BackendError> {
        let act_dt = c_int::from(self.act == ActDtype::F16 && matches!(call.quant_type.to_gguf_type_id(), 0x8000_0110..=0x8000_0112));
        moe::grouped(self.raw, self.cc, act_dt, call)
    }

    fn moe_combine_ex(
        &mut self,
        out: &mut DeviceBuffer,
        y: &DeviceBuffer,
        weights: Option<&DeviceBuffer>,
        shared: Option<&DeviceBuffer>,
        gate: Option<&DeviceBuffer>,
        tokens: usize,
        k: usize,
        hidden: usize,
    ) -> Result<(), BackendError> {
        if self.act == ActDtype::Bf16 {
            let yn = tokens * k * hidden;
            let hn = tokens * hidden;
            let yf = self.wide_slot(0, yn * 4)?;
            self.widen_into(&yf, y, yn)?;
            let mut of = self.wide_slot(1, hn * 4)?;
            let sf = if let Some(sh) = shared {
                let b = self.wide_slot(2, hn * 4)?;
                self.widen_into(&b, sh, hn)?;
                Some(b)
            } else {
                None
            };
            self.bridge(|s| s.moe_combine_ex(&mut of, &yf, weights, sf.as_ref(), gate, tokens, k, hidden))?;
            return self.narrow_into(out, &of, hn);
        }
        let act_dt = c_int::from(self.act == ActDtype::F16);
        moe::combine_ex(self.raw, act_dt, out, y, weights, shared, gate, tokens, k, hidden)
    }

    fn moe_gate_scale(&mut self, gate: &mut DeviceBuffer, x: &DeviceBuffer, g: &DeviceBuffer, tokens: usize, hidden: usize) -> Result<(), BackendError> {
        if self.act == ActDtype::Bf16 {
            let xn = tokens * hidden;
            let xf = self.wide_slot(0, xn * 4)?;
            self.widen_into(&xf, x, xn)?;
            return self.bridge(|s| s.moe_gate_scale(gate, &xf, g, tokens, hidden));
        }
        let act_dt = c_int::from(self.act == ActDtype::F16);
        moe::gate_scale(self.raw, act_dt, gate, x, g, tokens, hidden)
    }

    fn moe_zero_fold(
        &mut self,
        zero_scale: &mut DeviceBuffer,
        ids: &mut DeviceBuffer,
        weights: &mut DeviceBuffer,
        rows: usize,
        k: usize,
        routed: usize,
        rewrite: bool,
    ) -> Result<(), BackendError> {
        moe::zero_fold(self.raw, zero_scale, ids, weights, rows, k, routed, rewrite)
    }

    fn supports_moe_zero(&self) -> bool {
        self.cc >= 75 && moe::moe_enabled()
    }

    fn gather_rows(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        idx: &[i32],
        weights: Option<&[f32]>,
        row_len: usize,
    ) -> Result<(), BackendError> {
        let n = idx.len();
        if n == 0 {
            return Ok(());
        }
        if weights.is_some_and(|w| w.len() != n) || dst.size < n * row_len * 4 {
            return Err(invalid("gather_rows: operand sizes do not match"));
        }
        let max = idx.iter().copied().max().unwrap_or(0);
        if max < 0 || idx.iter().any(|&i| i < 0) || (max as usize + 1) * row_len * 4 > src.size {
            return Err(invalid("gather_rows: row index out of range"));
        }
        // SAFETY: bounds checked above; the index arrays are staged by the call.
        check(unsafe {
            fllm_cuda_gather_rows(
                self.raw,
                dev_ptr(dst)?.cast(),
                dev_ptr(src)?.cast(),
                idx.as_ptr(),
                weights.map_or(std::ptr::null(), |w| w.as_ptr()),
                to_c(n, "rows")?,
                to_c(row_len, "row length")?,
            )
        })
    }

    fn scatter_add_rows(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        idx: &[i32],
        weights: Option<&[f32]>,
        row_len: usize,
    ) -> Result<(), BackendError> {
        let n = idx.len();
        if n == 0 {
            return Ok(());
        }
        if weights.is_some_and(|w| w.len() != n) || src.size < n * row_len * 4 {
            return Err(invalid("scatter_add_rows: operand sizes do not match"));
        }
        let max = idx.iter().copied().max().unwrap_or(0);
        if max < 0 || idx.iter().any(|&i| i < 0) || (max as usize + 1) * row_len * 4 > dst.size {
            return Err(invalid("scatter_add_rows: row index out of range"));
        }
        // SAFETY: bounds checked above; the index arrays are staged by the call.
        check(unsafe {
            fllm_cuda_scatter_add_rows(
                self.raw,
                dev_ptr(dst)?.cast(),
                dev_ptr(src)?.cast(),
                idx.as_ptr(),
                weights.map_or(std::ptr::null(), |w| w.as_ptr()),
                to_c(n, "rows")?,
                to_c(row_len, "row length")?,
            )
        })
    }

    fn zero_buffer(&mut self, buf: &mut DeviceBuffer) -> Result<(), BackendError> {
        // SAFETY: the buffer owns `size` bytes at its pointer.
        check(unsafe { fllm_cuda_zero(self.raw, dev_ptr(buf)?.cast(), buf.size) })
    }

    fn supports_host_linear(&self, quant_type: QuantType) -> bool {
        matches!(quant_type.to_gguf_type_id(), 8 | 12 | 13 | 14 | 39)
    }

    fn host_linear(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        raw: &[u8],
        quant_type: QuantType,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
    ) -> Result<(), BackendError> {
        let kind = quant_type.to_gguf_type_id();
        if !self.supports_host_linear(quant_type) || !cols.is_multiple_of(if matches!(kind, 8 | 39) { 32 } else { 256 }) {
            return Err(BackendError::UnsupportedQuant(quant_type));
        }
        let (block, width) = (quant_type.block_size(), quant_type.block_bytes());
        if raw.len() != rows * (cols / block) * width {
            return Err(invalid(format!("host weight of {} bytes is not {rows} x {cols} {quant_type:?}", raw.len())));
        }
        self.pin(raw);
        let converted = matches!(kind, 14 | 8 | 39);
        let device_bytes = match kind {
            14 => raw.len() / 210 * 224,
            8 => rows * padded_blocks(cols) * 34,
            39 => rows * padded_blocks(cols) * 18,
            _ => raw.len(),
        };
        let need = |buf: &Option<DeviceBuffer>, bytes: usize| buf.as_ref().is_none_or(|b| b.size < bytes);
        if need(&self.staging, device_bytes) {
            // the freed buffer may still be read by queued kernels: cudaFree waits for them
            self.staging = None;
            self.staging = Some(self.alloc((device_bytes + device_bytes / 4 + 255) & !255)?);
        }
        let staging = self.staging.as_ref().ok_or_else(|| invalid("staging buffer missing"))?.slice(0, device_bytes)?;
        if converted {
            if need(&self.staging_raw, raw.len()) {
                self.staging_raw = None;
                self.staging_raw = Some(self.alloc((raw.len() + raw.len() / 4 + 255) & !255)?);
            }
            let tmp = self.staging_raw.as_ref().ok_or_else(|| invalid("staging buffer missing"))?;
            // `tmp` holds at least `raw.len()` bytes; pageable memory is staged before the call returns.
            let tmp = dev_ptr(tmp)?;
            self.upload_host(tmp, raw)?;
            let tmp = self.staging_raw.as_ref().ok_or_else(|| invalid("staging buffer missing"))?;
            // SAFETY: both buffers cover the converted weight.
            check(unsafe {
                fllm_cuda_repack(self.raw, dev_ptr(&staging)?.cast(), dev_ptr(tmp)?.cast(), kind as c_int, rows, cols)
            })?;
        } else {
            // `staging` holds `raw.len()` bytes.
            self.upload_host(dev_ptr(&staging)?, raw)?;
        }
        let weight = DeviceWeight {
            name: String::from("host-streamed"),
            buffer: staging,
            quant_type,
            rows,
            cols,
            bias: None,
            scale: 1.0,
            perm: None,
        };
        let bias_buf = match bias {
            Some(b) if b.len() == rows => {
                if need(&self.staging_bias, rows * 4) {
                    self.staging_bias = None;
                    self.staging_bias = Some(self.alloc((rows * 4 + 255) & !255)?);
                }
                let buf = self.staging_bias.as_ref().ok_or_else(|| invalid("staging buffer missing"))?.slice(0, rows * 4)?;
                // SAFETY: `buf` holds `rows` floats; pageable memory is staged before the call returns.
                check(unsafe { fllm_cuda_upload(self.raw, dev_ptr(&buf)?.cast(), b.as_ptr().cast(), rows * 4) })?;
                Some(buf)
            }
            Some(_) => return Err(invalid("host_linear: bias length does not match the rows")),
            None => None,
        };
        self.quantized_linear(out, x, &weight, bias_buf.as_ref())
    }

    fn quantized_linear(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight, bias: Option<&DeviceBuffer>) -> Result<(), BackendError> {
        if self.act.is_narrow() {
            return self.narrow_linear(out, x, weight, bias);
        }
        let kind = weight.quant_type.to_gguf_type_id();
        if fllm_gguf_probe::fp8b_type(kind) {
            return hopper_fp8::linear_fp8_block(self, out, x, weight, bias);
        }
        if matches!(weight.quant_type, QuantType::Exl2 | QuantType::Exl3) {
            let (rows, cols) = (weight.rows, weight.cols);
            if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
                return Err(invalid("linear input dimensions do not match"));
            }
            let batch = x.size / (cols * 4);
            if batch == 0 {
                return Ok(());
            }
            if out.size < batch * rows * 4 || bias.is_some_and(|b| b.size < rows * 4) {
                return Err(invalid("linear output or bias smaller than batch x rows"));
            }
            let bias_ptr = match bias {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            };
            // SAFETY: sizes checked above; the weight was validated and uploaded as a packed blob by `upload_weight`.
            return check(unsafe {
                fllm_cuda_linear_exl(
                    self.raw,
                    dev_ptr(&weight.buffer)?.cast(),
                    kind as c_int,
                    dev_ptr(x)?.cast(),
                    dev_ptr(out)?.cast(),
                    bias_ptr,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                )
            });
        }
        if weight.quant_type == QuantType::Fp8Marlin {
            if weight.perm.is_some() {
                return hopper_fp8::linear_w8a8(self, out, x, weight, bias);
            }
            let (rows, cols) = (weight.rows, weight.cols);
            if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
                return Err(invalid("linear input dimensions do not match"));
            }
            let batch = x.size / (cols * 4);
            if batch == 0 {
                return Ok(());
            }
            if out.size < batch * rows * 4 {
                return Err(invalid("linear output smaller than batch x rows"));
            }
            if bias.is_some_and(|b| b.size < rows * 4) {
                return Err(invalid("linear bias shorter than the output rows"));
            }
            let bias_ptr = match bias {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            };
            return check(unsafe {
                fllm_cuda_linear_fp8_marlin(
                    self.raw,
                    dev_ptr(&weight.buffer)?.cast(),
                    dev_ptr(x)?.cast(),
                    dev_ptr(out)?.cast(),
                    bias_ptr,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                )
            });
        }
        if let Some(group) = weight.quant_type.marlin_group_arg() {
            let (rows, cols) = (weight.rows, weight.cols);
            if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
                return Err(invalid("linear input dimensions do not match"));
            }
            let batch = x.size / (cols * 4);
            if batch == 0 {
                return Ok(());
            }
            if out.size < batch * rows * 4 || bias.is_some_and(|b| b.size < rows * 4) {
                return Err(invalid("linear output or bias smaller than batch x rows"));
            }
            let bias_ptr = match bias {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            };
            let perm_ptr = match &weight.perm {
                Some(p) => dev_ptr(p)? as *const c_int,
                None => std::ptr::null(),
            };
            // SAFETY: sizes checked above; the weight was uploaded by `upload_q4z`.
            return check(unsafe {
                fllm_cuda_linear_q4z(
                    self.raw,
                    dev_ptr(&weight.buffer)?.cast(),
                    group as c_int,
                    dev_ptr(x)?.cast(),
                    dev_ptr(out)?.cast(),
                    bias_ptr,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                    perm_ptr,
                )
            });
        }
        let raw_q4z = matches!(kind, 0x8000_0210..=0x8000_0212);
        let raw_q8z = weight.quant_type.q8z_group().is_some() && !weight.quant_type.is_q8zp() && weight.quant_type.q8z_marlin_group().is_none();
        if !NATIVE_KINDS.contains(&kind) && kind != 40 && kind != 20 && kind != 39 && kind != 41 && !weight.quant_type.is_bnb() && weight.quant_type.mlx_affine().is_none() && !raw_q4z && !raw_q8z {
            return Err(BackendError::UnsupportedQuant(weight.quant_type));
        }
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
            return Err(invalid("linear input dimensions do not match"));
        }
        let batch = x.size / (cols * 4);
        if batch == 0 {
            return Ok(());
        }
        if out.size < batch * rows * 4 {
            return Err(invalid("linear output smaller than batch x rows"));
        }
        if bias.is_some_and(|b| b.size < rows * 4) {
            return Err(invalid("linear bias shorter than the output rows"));
        }
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        if kind == 40 {
            // SAFETY: sizes checked above; the weight was uploaded by `upload_weight_scaled`.
            return check(unsafe {
                fllm_cuda_linear_nvfp4(
                    self.raw,
                    dev_ptr(&weight.buffer)?.cast(),
                    dev_ptr(x)?.cast(),
                    dev_ptr(out)?.cast(),
                    bias_ptr,
                    weight.scale,
                    to_c(rows, "rows")?,
                    to_c(cols, "cols")?,
                    to_c(batch, "batch")?,
                )
            });
        }
        let (weight_ptr, effective_kind) = if kind == 12 && batch >= marlin_q4k_min_batch(self.cc) && !is_exact_math() {
            let raw_bytes_len = rows * (cols / 256) * 144;
            let marlin_bytes_len = (cols * rows / 2) + (cols * rows / 8);
            if weight.buffer.size >= raw_bytes_len + marlin_bytes_len {
                let ptr = unsafe { (dev_ptr(&weight.buffer)? as *const u8).add(raw_bytes_len) };
                (ptr as *const std::ffi::c_void, 41 /* KIND_Q4_K_MARLIN */)
            } else {
                (dev_ptr(&weight.buffer)? as *const std::ffi::c_void, kind as c_int)
            }
        } else {
            let cuda_kind = if raw_q4z { kind & !0x200 } else { kind };
            (dev_ptr(&weight.buffer)? as *const std::ffi::c_void, cuda_kind as c_int)
        };
        let alone = weight.quant_type == QuantType::Q4_K_Marlin;
        if alone && weight.buffer.size < q4k_marlin_bytes(rows, cols) {
            return Err(invalid("Marlin Q4_K weight smaller than its shape"));
        }
        let (x_ptr, out_ptr) = (dev_ptr(x)?, dev_ptr(out)?);
        let (rows, cols, batch) = (to_c(rows, "rows")?, to_c(cols, "cols")?, to_c(batch, "batch")?);
        // SAFETY: sizes checked above; the setter only changes a thread-local flag of the CUDA library, which is off again after the call.
        check(unsafe {
            fllm_cuda_marlin_q4k_alone(c_int::from(alone));
            let rc = fllm_cuda_linear(self.raw, weight_ptr, effective_kind, x_ptr.cast(), out_ptr.cast(), bias_ptr, rows, cols, batch);
            fllm_cuda_marlin_q4k_alone(0);
            rc
        })
    }

    fn linear_half_scaled(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
        x_scale: f32,
        y_scale: f32,
    ) -> Result<bool, BackendError> {
        // (the library declines every other format)
        if self.act.is_narrow() || weight.perm.is_some() {
            return Ok(false);
        }
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
            return Ok(false);
        }
        let batch = x.size / (cols * 4);
        if batch < 9 || out.size < batch * rows * 4 {
            return Ok(false);
        }
        let bias_ptr = match bias {
            Some(b) if b.size >= rows * 4 => dev_ptr(b)?.cast(),
            Some(_) => return Err(invalid("bias buffer smaller than output rows")),
            None => std::ptr::null(),
        };
        let kind = weight.quant_type.to_gguf_type_id() as c_int;
        let rc = unsafe {
            fllm_cuda_linear_scaled(
                self.raw,
                dev_ptr(&weight.buffer)?.cast(),
                kind,
                dev_ptr(x)?.cast(),
                dev_ptr(out)?.cast(),
                bias_ptr,
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
                to_c(batch, "batch")?,
                x_scale,
                y_scale,
            )
        };
        if rc < 0 {
            Ok(false)
        } else {
            check(rc).map(|()| true)
        }
    }

    fn linear_f16_out(&mut self, out16: &mut DeviceBuffer, x: &DeviceBuffer, weight: &DeviceWeight) -> Result<bool, BackendError> {
        if self.act.is_narrow() {
            return Ok(false);
        }
        if weight.quant_type.to_gguf_type_id() == 40 {
            // NVFP4 prompts: the CUTLASS epilogue writes halves (the decode kernels cannot, they decline)
            if super::env_flag_once!("FLLM_NO_F16_NVFP4") {
                return Ok(false);
            }
            let (rows, cols) = (weight.rows, weight.cols);
            if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
                return Ok(false);
            }
            let batch = x.size / (cols * 4);
            // the halves are written through quantized_linear, which wants a buffer sized for FP32 results (the decoder's q/k/v and gate/up buffers are)
            if batch == 0 || out16.size < batch * rows * 4 {
                return Ok(false);
            }
            // SAFETY: pointers of live device buffers and sizes checked above; the call only inspects its arguments.
            let ok = unsafe {
                fllm_cuda_nvfp4_cutlass_ok(dev_ptr(x)?.cast(), dev_ptr(out16)?.cast(), std::ptr::null(), to_c(rows, "rows")?, to_c(cols, "cols")?, to_c(batch, "batch")?, 2)
            };
            if ok == 0 {
                return Ok(false);
            }
            // SAFETY: plain setter of a thread-local flag in the CUDA library.
            unsafe { fllm_cuda_nvfp4_f16out(1) };
            let result = self.quantized_linear(out16, x, weight, None);
            // SAFETY: as above.
            unsafe { fllm_cuda_nvfp4_f16out(0) };
            return result.map(|()| true);
        }
        if weight.quant_type.marlin_group_arg().is_none() || weight.perm.is_some() || super::env_flag_once!("FLLM_NO_FUSED_QKV") {
            return Ok(false);
        }
        // SAFETY: plain setter of a thread-local flag in the CUDA library.
        unsafe { fllm_cuda_q4z_f16out(1) };
        let result = self.quantized_linear(out16, x, weight, None);
        // SAFETY: as above.
        unsafe { fllm_cuda_q4z_f16out(0) };
        result.map(|()| true)
    }

    fn glu_f16(&mut self, out: &mut DeviceBuffer, gate16: &DeviceBuffer, up16: &DeviceBuffer, geglu: bool) -> Result<bool, BackendError> {
        if gate16.size != up16.size || !gate16.size.is_multiple_of(4) || out.size < gate16.size {
            return Err(invalid("gated activation operands differ in size"));
        }
        // SAFETY: sizes checked above; gate16 and up16 hold count halves each in buffers sized for FP32.
        check(unsafe {
            fllm_cuda_glu_f16(self.raw, dev_ptr(gate16)?.cast(), dev_ptr(up16)?.cast(), dev_ptr(out)?.cast(), gate16.size / 4, c_int::from(geglu))
        })
        .map(|()| true)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write_f16(
        &mut self,
        q_out: &mut DeviceBuffer,
        q16: &DeviceBuffer,
        k16: &DeviceBuffer,
        v16: &DeviceBuffer,
        biases: [Option<&DeviceBuffer>; 3],
        kv: &DeviceKvCache,
        layer_idx: usize,
        positions: &[usize],
        slots: &[usize],
        params: &RopeParams,
    ) -> Result<bool, BackendError> {
        if kv.kv_kind != 1 || params.rope_dim == 0 || params.rope_dim > params.dim || positions.len() != slots.len() {
            return Ok(false);
        }
        let rows = positions.len();
        if rows == 0 {
            return Ok(true);
        }
        let (dk, dv) = (kv.head_dim, kv.value_dim);
        if q_out.size < rows * params.heads * dk * 4
            || q16.size < rows * params.heads * dk * 2
            || k16.size < rows * kv.kv_heads * dk * 2
            || v16.size < rows * kv.kv_heads * dv * 2
            || dk != params.dim
        {
            return Err(invalid("fused rope and cache write: buffers smaller than rows x heads x dim"));
        }
        validate_kv_write(kv, layer_idx, slots, rows * kv.kv_heads * dk * 4, rows * kv.kv_heads * dv * 4)?;
        let cos = self.table(&params.cos)?;
        let sin = self.table(&params.sin)?;
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let slot_ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let bias_ptr = |b: Option<&DeviceBuffer>| -> Result<*const f32, BackendError> {
            Ok(match b {
                Some(b) => dev_ptr(b)? as *const f32,
                None => std::ptr::null(),
            })
        };
        // SAFETY: sizes and slot ranges validated above; positions and slots are staged by the library before the launch.
        check(unsafe {
            fllm_cuda_rope_kv_f16(
                self.raw,
                dev_ptr(q16)?.cast(),
                dev_ptr(k16)?.cast(),
                dev_ptr(v16)?.cast(),
                bias_ptr(biases[0])?,
                bias_ptr(biases[1])?,
                bias_ptr(biases[2])?,
                dev_ptr(q_out)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                pos.as_ptr(),
                slot_ids.as_ptr(),
                to_c(rows, "rows")?,
                cos,
                sin,
                to_c(params.heads, "heads")?,
                to_c(kv.kv_heads, "kv heads")?,
                to_c(dk, "head width")?,
                to_c(dv, "value width")?,
                to_c(params.rope_dim / 2, "rope width")?,
                c_int::from(params.neox),
            )
        })?;
        Ok(true)
    }

    fn quantized_linear_add(
        &mut self,
        residual: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
        scale: f32,
    ) -> Result<bool, BackendError> {
        if self.act.is_narrow() {
            // Marlin GEMM into scratch, then the residual add; other weight formats: the caller runs the linear and the add
            return self.narrow_linear_add(residual, x, weight, bias, scale);
        }
        if weight.quant_type.to_gguf_type_id() == 40 {
            // NVFP4 prompts: the CUTLASS epilogue adds scale * (product) to the residual stream (the decode kernels cannot, they decline)
            if bias.is_some() || scale == 0.0 || super::env_flag_once!("FLLM_NO_FUSED_ADD") {
                return Ok(false);
            }
            let (rows, cols) = (weight.rows, weight.cols);
            if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) {
                return Ok(false);
            }
            let batch = x.size / (cols * 4);
            if batch == 0 || residual.size < batch * rows * 4 {
                return Ok(false);
            }
            // SAFETY: pointers of live device buffers and sizes checked above; the call only inspects its arguments.
            let ok = unsafe {
                fllm_cuda_nvfp4_cutlass_ok(dev_ptr(x)?.cast(), dev_ptr(residual)?.cast(), std::ptr::null(), to_c(rows, "rows")?, to_c(cols, "cols")?, to_c(batch, "batch")?, 1)
            };
            if ok == 0 {
                return Ok(false);
            }
            // SAFETY: plain setter of a thread-local flag in the CUDA library.
            unsafe { fllm_cuda_nvfp4_accumulate(1, scale) };
            let result = self.quantized_linear(residual, x, weight, None);
            // SAFETY: as above.
            unsafe { fllm_cuda_nvfp4_accumulate(0, 0.0) };
            return result.map(|()| true);
        }
        if weight.quant_type.marlin_group_arg().is_none() || super::env_flag_once!("FLLM_NO_FUSED_ADD") {
            return Ok(false);
        }
        // SAFETY: plain setter of a thread-local flag in the CUDA library.
        unsafe { fllm_cuda_q4z_accumulate(1, scale) };
        let result = self.quantized_linear(residual, x, weight, bias);
        // SAFETY: as above.
        unsafe { fllm_cuda_q4z_accumulate(0, 0.0) };
        result.map(|()| true)
    }

    fn add_rms_norm(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        scale: f32,
        weight: &DeviceBuffer,
        eps: f32,
        out: &mut DeviceBuffer,
        next: Option<&DeviceWeight>,
    ) -> Result<bool, BackendError> {
        let cols = weight.size / 4;
        if cols == 0 || !x.size.is_multiple_of(cols * 4) || branch.size < x.size || out.size < x.size {
            return Ok(false);
        }
        let rows = x.size / (cols * 4);
        if self.act.is_narrow() {
            // x = round(x + scale * branch); out = rms_norm(x) (the activation format of the next GEMM does not matter: narrow Marlin reads these rows as they are)
            // SAFETY: sizes checked above.
            check(unsafe {
                fllm_cuda_na_rms_norm(
                    self.raw,
                    self.act.code(),
                    dev_ptr(x)?.cast(),
                    dev_ptr(branch)?.cast(),
                    scale,
                    dev_ptr(weight)?.cast(),
                    dev_ptr(out)?.cast(),
                    to_c(rows, "rows")?,
                    to_c(cols, "width")?,
                    eps,
                )
            })?;
            return Ok(true);
        }
        let (quant, kind) = next_activation_format(next);
        // the NVFP4 weight that reads the result: the fused kernel takes its activation factor from the weight trailer
        let (next_w, next_rows): (*const c_void, usize) = match next {
            Some(w) if quant == 2 => (dev_ptr(&w.buffer)?.cast(), w.rows),
            _ => (std::ptr::null(), 0),
        };
        // SAFETY: sizes checked above; the entry point validates alignment and shape and declines (returns 3) without launching.
        fused_result(unsafe {
            fllm_cuda_add_rms_norm(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(branch)?.cast(),
                scale,
                dev_ptr(weight)?.cast(),
                dev_ptr(out)?.cast(),
                to_c(rows, "rows")?,
                to_c(cols, "width")?,
                eps,
                quant,
                kind,
                next_w,
                to_c(next_rows, "rows")?,
            )
        })
    }

    fn quantized_linear_add_norm(
        &mut self,
        residual: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceWeight,
        bias: Option<&DeviceBuffer>,
        scale: f32,
        norm: &DeviceBuffer,
        eps: f32,
        out: &mut DeviceBuffer,
        next: Option<&DeviceWeight>,
    ) -> Result<bool, BackendError> {
        if self.act.is_narrow() {
            return self.narrow_linear_add_norm(residual, x, weight, bias, scale, norm, eps, out);
        }
        let Some(group) = weight.quant_type.marlin_group_arg() else {
            return Ok(false);
        };
        if scale == 0.0 || std::env::var_os("FLLM_NO_FUSED_ADD").is_some() {
            return Ok(false);
        }
        let (rows, cols) = (weight.rows, weight.cols);
        if rows == 0 || cols == 0 || !x.size.is_multiple_of(cols * 4) || norm.size != rows * 4 {
            return Ok(false);
        }
        let batch = x.size / (cols * 4);
        if batch == 0 || residual.size < batch * rows * 4 || out.size < batch * rows * 4 || bias.is_some_and(|b| b.size < rows * 4) {
            return Ok(false);
        }
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        let perm_ptr = match &weight.perm {
            Some(p) => dev_ptr(p)? as *const c_int,
            None => std::ptr::null(),
        };
        let (quant, kind) = next_activation_format(next);
        // SAFETY: sizes checked above; the weight was uploaded by `upload_q4z`; the entry point declines (returns 3) before launching anything
        // when the alignment or the width does not suit the fused kernel.
        fused_result(unsafe {
            fllm_cuda_linear_q4z_add_norm(
                self.raw,
                dev_ptr(&weight.buffer)?.cast(),
                group as c_int,
                dev_ptr(x)?.cast(),
                dev_ptr(residual)?.cast(),
                bias_ptr,
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
                to_c(batch, "batch")?,
                perm_ptr,
                scale,
                dev_ptr(norm)?.cast(),
                dev_ptr(out)?.cast(),
                eps,
                quant,
                kind,
            )
        })
    }

    fn rope_kv_write(
        &mut self,
        q: &mut DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        kv: &DeviceKvCache,
        layer_idx: usize,
        positions: &[usize],
        slots: &[usize],
        params: &RopeParams,
    ) -> Result<bool, BackendError> {
        if self.act.is_narrow() {
            return self.narrow_rope_kv(q, k, v, None, None, 0.0, kv, layer_idx, positions, slots, params);
        }
        if kv.kv_kind != 1 || params.rope_dim == 0 || params.rope_dim > params.dim || positions.len() != slots.len() {
            return Ok(false);
        }
        let rows = positions.len();
        if rows == 0 {
            return Ok(true);
        }
        let (dk, dv) = (kv.head_dim, kv.value_dim);
        if dk != params.dim || kv.kv_heads != params.kv_heads {
            return Ok(false);
        }
        params.validate(positions, q.size, k.size)?;
        validate_kv_write(kv, layer_idx, slots, k.size, v.size)?;
        let cos = self.table(&params.cos)?;
        let sin = self.table(&params.sin)?;
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let slot_ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        // SAFETY: sizes, table coverage and slot ranges validated above; positions and slots are staged by the library before the launch.
        fused_result(unsafe {
            fllm_cuda_rope_kv_f32(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                pos.as_ptr(),
                slot_ids.as_ptr(),
                to_c(rows, "rows")?,
                cos,
                sin,
                to_c(params.heads, "heads")?,
                to_c(kv.kv_heads, "kv heads")?,
                to_c(dk, "head width")?,
                to_c(dv, "value width")?,
                to_c(params.rope_dim / 2, "rope width")?,
                c_int::from(params.neox),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write_qknorm(
        &mut self,
        q: &mut DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        q_norm: Option<&DeviceBuffer>,
        k_norm: Option<&DeviceBuffer>,
        eps: f32,
        kv: &DeviceKvCache,
        layer_idx: usize,
        positions: &[usize],
        slots: &[usize],
        params: &RopeParams,
    ) -> Result<bool, BackendError> {
        // the same kernel serves the FP32 pipeline (code 0) and the narrow ones
        self.narrow_rope_kv(q, k, v, q_norm, k_norm, eps, kv, layer_idx, positions, slots, params)
    }

    fn graph_supported(&self) -> bool {
        // SAFETY: plain query on a live stream.
        unsafe { fllm_cuda_graph_supported(self.raw) != 0 }
    }

    fn graph_begin(&mut self, id: usize, sizes: [usize; 5], max_len: usize) -> Result<(), BackendError> {
        // SAFETY: plain call on a live stream.
        let r = check(unsafe {
            fllm_cuda_graph_begin(self.raw, to_c(id, "graph id")?, sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], to_c(max_len, "context")?)
        });
        if r.is_ok() {
            self.capturing = true;
        }
        r
    }

    fn buffer_device_addr(&self, buf: &DeviceBuffer) -> Option<u64> {
        dev_ptr(buf).ok().map(|p| p as u64)
    }

    fn graph_capturing(&self) -> bool {
        self.capturing
    }

    fn graph_end(&mut self, id: usize, abort: bool) -> Result<(), BackendError> {
        self.capturing = false;
        // SAFETY: plain call on a live stream.
        check(unsafe { fllm_cuda_graph_end(self.raw, to_c(id, "graph id")?, c_int::from(abort)) })
    }

    fn graph_set(&mut self, id: usize, array: usize, data: &[u8]) -> Result<(), BackendError> {
        // SAFETY: `data` is valid for its length; the library copies it before returning.
        check(unsafe { fllm_cuda_graph_set(self.raw, to_c(id, "graph id")?, to_c(array, "array")?, data.as_ptr().cast(), data.len()) })
    }

    fn graph_launch(&mut self, id: usize) -> Result<bool, BackendError> {
        // SAFETY: plain call on a live stream.
        match unsafe { fllm_cuda_graph_launch(self.raw, to_c(id, "graph id")?) } {
            0 => Ok(true),
            2 => Ok(false),
            code => check(code).map(|()| true),
        }
    }

    fn argmax_rows(&mut self, logits: &DeviceBuffer, rows: usize, vocab: usize) -> Result<Vec<i32>, BackendError> {
        if rows == 0 || vocab == 0 || logits.size < rows * vocab * 4 {
            return Err(invalid("argmax input smaller than rows x vocab"));
        }
        let mut ids = vec![0i32; rows];
        // SAFETY: sizes checked above; `ids` has room for `rows` ints and the call returns after the copy completed.
        check(unsafe { fllm_cuda_argmax(self.raw, dev_ptr(logits)?.cast(), to_c(rows, "rows")?, to_c(vocab, "vocab")?, ids.as_mut_ptr()) })?;
        Ok(ids)
    }

    fn argmax_prob_rows(&mut self, logits: &DeviceBuffer, rows: usize, vocab: usize) -> Result<Vec<(i32, f32)>, BackendError> {
        if rows == 0 || vocab == 0 || logits.size < rows * vocab * 4 {
            return Err(invalid("argmax_prob_rows input smaller than rows x vocab"));
        }
        let mut ids = vec![0i32; rows];
        let mut probs = vec![0.0f32; rows];
        // SAFETY: sizes checked above; both outputs have room for `rows` values and the call
        // returns after the copies completed.
        check(unsafe {
            fllm_cuda_argmax_prob(
                self.raw,
                dev_ptr(logits)?.cast(),
                to_c(rows, "rows")?,
                to_c(vocab, "vocab")?,
                ids.as_mut_ptr(),
                probs.as_mut_ptr(),
            )
        })?;
        Ok(ids.into_iter().zip(probs).collect())
    }

    fn sample_rows(&mut self, logits: &DeviceBuffer, vocab: usize, batch: &SampleBatch) -> Result<SampleOutput, BackendError> {
        batch.validate(vocab)?;
        let rows = batch.rows.len();
        if rows == 0 || vocab == 0 || logits.size < rows * vocab * 4 {
            return Err(invalid("sample_rows: the logits buffer is smaller than rows x vocab"));
        }
        let pen_ids: Vec<i32> = batch.pen.iter().map(|p| p.0).collect();
        let pen_counts: Vec<i32> = batch.pen.iter().map(|p| p.1).collect();
        let bias_ids: Vec<i32> = batch.bias.iter().map(|p| p.0).collect();
        let bias_vals: Vec<f32> = batch.bias.iter().map(|p| p.1).collect();
        let stride = batch.top_stride;
        let mut out = SampleOutput {
            ids: vec![0; rows],
            logprobs: vec![0.0; rows],
            top_ids: vec![-1; rows * stride],
            top_logprobs: vec![f32::NEG_INFINITY; rows * stride],
        };
        // SAFETY: `SampleRowParams` is repr(C) with the 80-byte layout of FllmSampleRow; every array has the length the call is given, the
        // outputs have room for rows (and rows x stride) values, and the call returns after the results were copied back.
        check(unsafe {
            fllm_cuda_sample(
                self.raw,
                dev_ptr(logits)?.cast(),
                to_c(rows, "rows")?,
                to_c(vocab, "vocab")?,
                batch.rows.as_ptr().cast(),
                pen_ids.as_ptr(),
                pen_counts.as_ptr(),
                to_c(pen_ids.len(), "penalty list")?,
                bias_ids.as_ptr(),
                bias_vals.as_ptr(),
                to_c(bias_ids.len(), "bias list")?,
                batch.mask.as_ptr(),
                to_c(batch.mask.len(), "grammar bitmask")?,
                to_c(batch.mask_words, "bitmask words")?,
                to_c(stride, "top stride")?,
                out.ids.as_mut_ptr(),
                out.logprobs.as_mut_ptr(),
                out.top_ids.as_mut_ptr(),
                out.top_logprobs.as_mut_ptr(),
            )
        })?;
        // the kernel writes only the alternatives a row asked for
        for (r, p) in batch.rows.iter().enumerate() {
            let wanted = if p.logprobs_mode == 0 { 0 } else { p.top_n as usize };
            for j in wanted..stride {
                out.top_ids[r * stride + j] = -1;
                out.top_logprobs[r * stride + j] = f32::NEG_INFINITY;
            }
        }
        Ok(out)
    }

    fn async_launches(&self) -> bool {
        true
    }

    fn argmax_rows_async(&mut self, logits: &DeviceBuffer, rows: usize, vocab: usize, slot: usize, allow_grow: bool) -> Result<bool, BackendError> {
        if rows == 0 || vocab == 0 || logits.size < rows * vocab * 4 {
            return Err(invalid("argmax input smaller than rows x vocab"));
        }
        // SAFETY: sizes checked above; the results go to pinned memory owned by the stream.
        let rc = unsafe {
            fllm_cuda_argmax_async(self.raw, dev_ptr(logits)?.cast(), to_c(rows, "rows")?, to_c(vocab, "vocab")?, to_c(slot, "slot")?, c_int::from(allow_grow))
        };
        if rc == 3 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    fn sample_rows_async(
        &mut self,
        logits: &DeviceBuffer,
        vocab: usize,
        batch: &SampleBatch,
        slot: usize,
        allow_grow: bool,
        append_last: bool,
    ) -> Result<bool, BackendError> {
        batch.validate(vocab)?;
        let rows = batch.rows.len();
        if rows == 0 || vocab == 0 || logits.size < rows * vocab * 4 {
            return Err(invalid("sample_rows: the logits buffer is smaller than rows x vocab"));
        }
        let pen_ids: Vec<i32> = batch.pen.iter().map(|p| p.0).collect();
        let pen_counts: Vec<i32> = batch.pen.iter().map(|p| p.1).collect();
        let bias_ids: Vec<i32> = batch.bias.iter().map(|p| p.0).collect();
        let bias_vals: Vec<f32> = batch.bias.iter().map(|p| p.1).collect();
        // SAFETY: as in `sample_rows`; the lists are copied to the device before the call returns (pageable memory is staged by the driver), and the results
        // go to pinned memory owned by the stream.
        let rc = unsafe {
            fllm_cuda_sample_async(
                self.raw,
                dev_ptr(logits)?.cast(),
                to_c(rows, "rows")?,
                to_c(vocab, "vocab")?,
                batch.rows.as_ptr().cast(),
                pen_ids.as_ptr(),
                pen_counts.as_ptr(),
                to_c(pen_ids.len(), "penalty list")?,
                bias_ids.as_ptr(),
                bias_vals.as_ptr(),
                to_c(bias_ids.len(), "bias list")?,
                batch.mask.as_ptr(),
                to_c(batch.mask.len(), "grammar bitmask")?,
                to_c(batch.mask_words, "bitmask words")?,
                to_c(batch.top_stride, "top stride")?,
                to_c(slot, "slot")?,
                c_int::from(allow_grow),
                c_int::from(append_last),
            )
        };
        if rc == 3 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    fn async_collect(&mut self, slot: usize, rows: usize, top_stride: usize, params: &[SampleRowParams]) -> Result<SampleOutput, BackendError> {
        let mut out = SampleOutput {
            ids: vec![0; rows],
            logprobs: vec![0.0; rows],
            top_ids: vec![-1; rows * top_stride],
            top_logprobs: vec![f32::NEG_INFINITY; rows * top_stride],
        };
        // SAFETY: the outputs have room for rows (and rows x stride) values.
        check(unsafe {
            fllm_cuda_async_wait(
                self.raw,
                to_c(slot, "slot")?,
                to_c(rows, "rows")?,
                to_c(top_stride, "top stride")?,
                out.ids.as_mut_ptr(),
                out.logprobs.as_mut_ptr(),
                out.top_ids.as_mut_ptr(),
                out.top_logprobs.as_mut_ptr(),
            )
        })?;
        // the kernel writes only the alternatives a row asked for
        for (r, p) in params.iter().enumerate() {
            let wanted = if p.logprobs_mode == 0 { 0 } else { p.top_n as usize };
            for j in wanted..top_stride {
                out.top_ids[r * top_stride + j] = -1;
                out.top_logprobs[r * top_stride + j] = f32::NEG_INFINITY;
            }
        }
        Ok(out)
    }

    fn async_discard(&mut self, slot: usize) -> Result<(), BackendError> {
        // SAFETY: plain call on a live stream.
        check(unsafe { fllm_cuda_async_discard(self.raw, to_c(slot, "slot")?) })
    }

    fn embed_gather_sampled(
        &mut self,
        table: &DeviceBuffer,
        kind: u32,
        x: &mut DeviceBuffer,
        real_rows: usize,
        rows: usize,
        hidden: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let width = match kind {
            0 => 4,
            1 | 30 => 2,
            _ => return Err(invalid("embed_gather_sampled: the table must be F32, F16 or BF16")),
        };
        if rows == 0 || hidden == 0 || real_rows > rows || x.size < rows * hidden * 4 || table.size < hidden * width || !table.size.is_multiple_of(hidden * width) {
            return Err(invalid("embed_gather_sampled: sizes"));
        }
        let out_mode = match self.act {
            ActDtype::F32 => 0,
            ActDtype::F16 => 1,
            ActDtype::Bf16 => 2,
        };
        // SAFETY: the output holds rows x hidden values of the activation format (checked); the ids are the device output of the last sampler launch, and
        // the kernel reads row 0 for an id outside the table.
        check(unsafe {
            fllm_cuda_embed_gather(
                self.raw,
                dev_ptr(table)?.cast(),
                to_c(kind as usize, "kind")?,
                to_c(table.size / (hidden * width), "table rows")?,
                dev_ptr(x)?.cast(),
                out_mode,
                to_c(real_rows, "rows")?,
                to_c(rows, "rows")?,
                to_c(hidden, "hidden")?,
                scale,
            )
        })
    }

    fn linear_group(
        &mut self,
        outs: &mut [&mut DeviceBuffer],
        x: &DeviceBuffer,
        weights: &[&DeviceWeight],
        biases: &[Option<&DeviceBuffer>],
    ) -> Result<bool, BackendError> {
        let n = outs.len();
        if !(2..=3).contains(&n) || weights.len() != n || biases.len() != n {
            return Ok(false);
        }
        let quant_ok = match self.act {
            ActDtype::F32 => matches!(weights[0].quant_type, QuantType::BF16 | QuantType::F16),
            ActDtype::F16 => weights[0].quant_type == QuantType::F16,
            ActDtype::Bf16 => weights[0].quant_type == QuantType::BF16,
        };
        let kind = weights[0].quant_type.to_gguf_type_id();
        let cols = weights[0].cols;
        if !quant_ok
            || weights.iter().any(|w| w.quant_type != weights[0].quant_type || w.cols != cols || w.rows == 0 || w.perm.is_some())
            || cols == 0
            || !x.size.is_multiple_of(cols * 4)
        {
            return Ok(false);
        }
        let batch = x.size / (cols * 4);
        if batch == 0 || batch > 16 {
            return Ok(false);
        }
        let mut w_ptrs = [std::ptr::null::<c_void>(); 3];
        let mut y_ptrs = [std::ptr::null_mut::<c_void>(); 3];
        let mut b_ptrs = [std::ptr::null::<c_void>(); 3];
        let mut rows = [0 as c_int; 3];
        for i in 0..n {
            let r = weights[i].rows;
            if outs[i].size < batch * r * 4 || biases[i].is_some_and(|b| b.size < r * 4) {
                return Err(invalid("linear group output or bias smaller than batch x rows"));
            }
            w_ptrs[i] = dev_ptr(&weights[i].buffer)?.cast();
            y_ptrs[i] = dev_ptr(&*outs[i])?.cast();
            b_ptrs[i] = match biases[i] {
                Some(b) => dev_ptr(b)?.cast(),
                None => std::ptr::null(),
            };
            rows[i] = to_c(r, "rows")?;
        }
        // SAFETY: the pointers are live device buffers of the sizes checked above; the call launches nothing and returns 0 for shapes the kernel does not take.
        let rc = unsafe {
            fllm_cuda_linear_group(
                self.raw,
                self.act.code(),
                to_c(kind as usize, "kind")?,
                to_c(n, "n")?,
                w_ptrs.as_ptr(),
                y_ptrs.as_ptr(),
                b_ptrs.as_ptr(),
                rows.as_ptr(),
                to_c(cols, "cols")?,
                to_c(batch, "batch")?,
                dev_ptr(x)?.cast(),
            )
        };
        if rc < 0 {
            check(rc)?;
        }
        Ok(rc == 1)
    }

    fn embed_gather_ids(
        &mut self,
        table: &DeviceBuffer,
        kind: u32,
        ids: &DeviceBuffer,
        x: &mut DeviceBuffer,
        rows: usize,
        hidden: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let width = match kind {
            0 => 4,
            1 | 30 => 2,
            _ => return Err(invalid("embed_gather_ids: the table must be F32, F16 or BF16")),
        };
        if rows == 0 || hidden == 0 || ids.size < rows * 4 || x.size < rows * hidden * 4 || table.size < hidden * width || !table.size.is_multiple_of(hidden * width) {
            return Err(invalid("embed_gather_ids: sizes"));
        }
        let out_mode = match self.act {
            ActDtype::F32 => 0,
            ActDtype::F16 => 1,
            ActDtype::Bf16 => 2,
        };
        // SAFETY: the ids are `rows` int32 values and the output holds rows x hidden values of the activation format (checked); the kernel reads row 0
        // for an id outside the table.
        check(unsafe {
            fllm_cuda_embed_gather_ids(
                self.raw,
                dev_ptr(table)?.cast(),
                to_c(kind as usize, "kind")?,
                to_c(table.size / (hidden * width), "table rows")?,
                dev_ptr(ids)?.cast(),
                dev_ptr(x)?.cast(),
                out_mode,
                to_c(rows, "rows")?,
                to_c(hidden, "hidden")?,
                scale,
            )
        })
    }

    fn swiglu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer) -> Result<(), BackendError> {
        self.glu(out, gate, up, 0)
    }

    fn geglu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer) -> Result<(), BackendError> {
        self.glu(out, gate, up, 1)
    }

    fn residual_add(&mut self, x: &mut DeviceBuffer, residual: &DeviceBuffer, scale: f32) -> Result<(), BackendError> {
        if !x.size.is_multiple_of(4) || residual.size < x.size {
            return Err(invalid("residual shorter than its target"));
        }
        if self.act.is_narrow() {
            // SAFETY: sizes checked above (narrow values fill the first half of FP32-sized buffers).
            return check(unsafe { fllm_cuda_na_residual(self.raw, self.act.code(), dev_ptr(x)?.cast(), dev_ptr(residual)?.cast(), x.size / 4, scale) });
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_residual(self.raw, dev_ptr(x)?.cast(), dev_ptr(residual)?.cast(), x.size / 4, scale) })
    }

    #[allow(clippy::too_many_arguments)]
    fn split_q_gate(
        &mut self,
        q: &mut DeviceBuffer,
        gate: &mut DeviceBuffer,
        projected: &DeviceBuffer,
        rows: usize,
        heads: usize,
        dk: usize,
        per_head: bool,
    ) -> Result<(), BackendError> {
        if self.act.is_narrow() {
            let n = rows * heads * dk;
            let pf = self.wide_slot(0, n * 2 * 4)?;
            self.widen_into(&pf, projected, n * 2)?;
            let mut qf = self.wide_slot(1, n * 4)?;
            let mut gf = self.wide_slot(2, n * 4)?;
            self.bridge(|s| s.split_q_gate(&mut qf, &mut gf, &pf, rows, heads, dk, per_head))?;
            self.narrow_into(q, &qf, n)?;
            return self.narrow_into(gate, &gf, n);
        }
        let width = rows * heads * dk * 4;
        if q.size < width || gate.size < width || projected.size < 2 * width {
            return Err(invalid("query/gate split: buffers smaller than rows x heads x head width"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_split_q_gate(
                self.raw,
                dev_ptr(projected)?.cast(),
                dev_ptr(q)?.cast(),
                dev_ptr(gate)?.cast(),
                to_c(rows, "rows")?,
                to_c(heads, "heads")?,
                to_c(dk, "head width")?,
                c_int::from(per_head),
            )
        })
    }

    fn sigmoid_gate_mul(&mut self, x: &mut DeviceBuffer, gate: &DeviceBuffer) -> Result<(), BackendError> {
        if self.act.is_narrow() {
            let n = x.size / 2;
            let mut xf = self.wide_slot(0, n * 4)?;
            let gf = self.wide_slot(1, n * 4)?;
            self.widen_into(&xf, x, n)?;
            self.widen_into(&gf, gate, n)?;
            self.bridge(|s| s.sigmoid_gate_mul(&mut xf, &gf))?;
            return self.narrow_into(x, &xf, n);
        }
        if !x.size.is_multiple_of(4) || gate.size < x.size {
            return Err(invalid("attention gate shorter than its target"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_sigmoid_mul(self.raw, dev_ptr(x)?.cast(), dev_ptr(gate)?.cast(), x.size / 4) })
    }

    fn supports_attention_gate(&self) -> bool {
        true
    }

    fn supports_arch_ops(&self) -> bool {
        true
    }

    fn mla_latent(&mut self, latent: &mut DeviceBuffer, kv_a: &DeviceBuffer, rows: usize, kv_lora: usize, width: usize) -> Result<(), BackendError> {
        if latent.size < rows * kv_lora * 4 || kv_a.size < rows * width * 4 || kv_lora > width {
            return Err(invalid("MLA latent copy: buffers smaller than rows x width"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_mla_latent(self.raw, dev_ptr(kv_a)?.cast(), dev_ptr(latent)?.cast(), to_c(rows, "rows")?, to_c(kv_lora, "latent width")?, to_c(width, "width")?)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_assemble(
        &mut self,
        q: &mut DeviceBuffer,
        k: &mut DeviceBuffer,
        v: &mut DeviceBuffer,
        q_full: &DeviceBuffer,
        kv_a: &DeviceBuffer,
        kv: &DeviceBuffer,
        rows: usize,
        s: &MlaShape,
    ) -> Result<(), BackendError> {
        let dk = s.nope + s.rope;
        if q.size < rows * s.heads * dk * 4
            || k.size < rows * s.heads * dk * 4
            || v.size < rows * s.heads * s.value * 4
            || q_full.size < rows * s.heads * dk * 4
            || kv_a.size < rows * (s.kv_lora + s.rope) * 4
            || kv.size < rows * s.heads * (s.nope + s.value) * 4
        {
            return Err(invalid("MLA assembly: buffers smaller than the layer needs"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_mla_assemble(
                self.raw,
                dev_ptr(q_full)?.cast(),
                dev_ptr(kv_a)?.cast(),
                dev_ptr(kv)?.cast(),
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                to_c(rows, "rows")?,
                to_c(s.heads, "heads")?,
                to_c(s.nope, "nope width")?,
                to_c(s.rope, "rope width")?,
                to_c(s.value, "value width")?,
                to_c(s.kv_lora, "latent width")?,
            )
        })
    }

    fn supports_mla_latent(&self, shape: &MlaShape, key_format: crate::kv_format::KvFormat) -> bool {
        let m = crate::config::MlaConfig { q_lora: None, kv_lora: shape.kv_lora, nope: shape.nope, rope: shape.rope, value: shape.value, rotary: true };
        hopper_mla::latent_supported(self.device as usize, &m, key_format)
    }

    fn mla_latent_kv(
        &mut self,
        k_row: &mut DeviceBuffer,
        kv_a: &DeviceBuffer,
        latent: &DeviceBuffer,
        positions: &[usize],
        shape: &MlaShape,
        rope: &RopeParams,
    ) -> Result<(), BackendError> {
        hopper_mla::kv(self, k_row, kv_a, latent, positions, shape, rope)
    }

    fn mla_latent_query(
        &mut self,
        q_lat: &mut DeviceBuffer,
        q_full: &DeviceBuffer,
        w_kvb: &DeviceBuffer,
        positions: &[usize],
        shape: &MlaShape,
        rope: &RopeParams,
    ) -> Result<(), BackendError> {
        hopper_mla::query(self, q_lat, q_full, w_kvb, positions, shape, rope)
    }

    fn mla_latent_attention(
        &mut self,
        o_lat: &mut DeviceBuffer,
        q_lat: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
        shape: &MlaShape,
        reference: bool,
    ) -> Result<(), BackendError> {
        hopper_mla::attention(self, o_lat, q_lat, kv, block_tables, lengths, layer_idx, params, shape, reference)
    }

    fn mla_latent_output(&mut self, out: &mut DeviceBuffer, o_lat: &DeviceBuffer, w_kvb: &DeviceBuffer, rows: usize, shape: &MlaShape) -> Result<(), BackendError> {
        hopper_mla::output(self, out, o_lat, w_kvb, rows, shape)
    }

    fn supports_mamba2(&self, s: &MambaShape) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        let dims = [s.inner, s.state, s.heads, s.groups, s.conv_kernel, s.norm_groups].map(|n| c_int::try_from(n).unwrap_or(0));
        // SAFETY: plain arithmetic on the arguments.
        unsafe { fllm_cuda_mamba2_supported(dims[0], dims[1], dims[2], dims[3], dims[4], dims[5]) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba2_layer(
        &mut self,
        s: &MambaShape,
        w: &MambaWeights<'_>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        projected: &DeviceBuffer,
        mixed: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_mamba2(s) {
            return Err(BackendError::UnsupportedOperation("mamba2_layer for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let conv_dim = s.conv_dim();
        let width = s.inner + conv_dim + s.heads;
        let state_end = state_offset + s.layer_state_bytes();
        if projected.size < rows * width * 4
            || mixed.size < rows * conv_dim * 4
            || out.size < rows * s.inner * 4
            || w.conv.size < conv_dim * s.conv_kernel * 4
            || w.conv_bias.is_some_and(|b| b.size < conv_dim * 4)
            || w.dt_bias.size < s.heads * 4
            || w.decay.size < s.heads * 4
            || w.skip.size < s.heads * 4
            || w.norm.size < s.inner * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("Mamba-2 buffers smaller than the layer needs"));
        }
        // mirrors SsmRun in mamba2.cu
        #[repr(C)]
        struct RunC {
            state: u64,
            row0: i32,
            n: i32,
            reset: i32,
            pad: i32,
        }
        let mut list = Vec::with_capacity(runs.len());
        for r in runs {
            list.push(RunC {
                state: dev_ptr(r.state)? as u64,
                row0: to_c(r.first_row, "run start")?,
                n: to_c(r.rows, "run length")?,
                reset: i32::from(r.reset),
                pad: 0,
            });
        }
        let bias_ptr = match w.conv_bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_mamba2_layer(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(rows, "rows")?,
                to_c(s.inner, "inner width")?,
                to_c(s.state, "state size")?,
                to_c(s.heads, "heads")?,
                to_c(s.groups, "groups")?,
                to_c(s.conv_kernel, "convolution kernel")?,
                to_c(s.norm_groups, "norm groups")?,
                c_int::from(s.norm_mode),
                s.step_min,
                s.eps,
                state_offset,
                s.rec_bytes(),
                dev_ptr(projected)?.cast(),
                dev_ptr(w.conv)?.cast(),
                bias_ptr,
                dev_ptr(w.dt_bias)?.cast(),
                dev_ptr(w.decay)?.cast(),
                dev_ptr(w.skip)?.cast(),
                dev_ptr(w.norm)?.cast(),
                dev_ptr(mixed)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    fn supports_shortconv(&self, hidden: usize, kernel: usize) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        // SAFETY: plain arithmetic on the arguments.
        unsafe {
            fllm_cuda_shortconv_supported(c_int::try_from(hidden).unwrap_or(0), c_int::try_from(kernel).unwrap_or(0)) != 0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn shortconv_layer(
        &mut self,
        hidden: usize,
        kernel: usize,
        conv: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        projected: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_shortconv(hidden, kernel) {
            return Err(BackendError::UnsupportedOperation("shortconv_layer for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + hidden * (kernel - 1) * 4;
        if projected.size < rows * 3 * hidden * 4
            || out.size < rows * hidden * 4
            || conv.size < hidden * kernel * 4
            || bias.is_some_and(|b| b.size < hidden * 4)
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("ShortConv buffers smaller than the layer needs"));
        }
        // mirrors ConvRun in shortconv.cu
        #[repr(C)]
        struct RunC {
            state: u64,
            row0: i32,
            n: i32,
            reset: i32,
            pad: i32,
        }
        let mut list = Vec::with_capacity(runs.len());
        for r in runs {
            list.push(RunC {
                state: dev_ptr(r.state)? as u64,
                row0: to_c(r.first_row, "run start")?,
                n: to_c(r.rows, "run length")?,
                reset: i32::from(r.reset),
                pad: 0,
            });
        }
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        let max_n = runs.iter().map(|r| r.rows).max().unwrap_or(0);
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_shortconv_layer(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(hidden, "width")?,
                to_c(kernel, "convolution kernel")?,
                state_offset,
                dev_ptr(projected)?.cast(),
                dev_ptr(conv)?.cast(),
                bias_ptr,
                dev_ptr(out)?.cast(),
                self.act.code(),
                to_c(max_n, "max run")?,
            )
        })
    }

    fn supports_mamba1(&self, s: &Mamba1Shape) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        let dims = [s.inner, s.state, s.rank, s.conv_kernel].map(|n| c_int::try_from(n).unwrap_or(0));
        // SAFETY: plain arithmetic on the arguments.
        unsafe { fllm_cuda_mamba1_supported(dims[0], dims[1], dims[2], dims[3]) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba1_conv(
        &mut self,
        s: &Mamba1Shape,
        conv: &DeviceBuffer,
        conv_bias: Option<&DeviceBuffer>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        proj: &DeviceBuffer,
        mixed: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_mamba1(s) {
            return Err(BackendError::UnsupportedOperation("mamba1_conv for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + s.layer_state_bytes();
        if proj.size < rows * 2 * s.inner * 4
            || mixed.size < rows * s.inner * 4
            || conv.size < s.inner * s.conv_kernel * 4
            || conv_bias.is_some_and(|b| b.size < s.inner * 4)
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("Mamba-1 buffers smaller than the layer needs"));
        }
        let list = ssm_runs(runs)?;
        let bias_ptr = match conv_bias {
            Some(b) => dev_ptr(b)? as *const f32,
            None => std::ptr::null(),
        };
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_mamba1_conv(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.inner, "inner width")?,
                to_c(s.conv_kernel, "convolution kernel")?,
                state_offset,
                s.rec_bytes(),
                dev_ptr(proj)?.cast(),
                dev_ptr(conv)?.cast(),
                bias_ptr,
                dev_ptr(mixed)?.cast(),
            )
        })
    }

    fn mamba1_prep(
        &mut self,
        s: &Mamba1Shape,
        split: &mut DeviceBuffer,
        dt_in: &mut DeviceBuffer,
        rows: usize,
        norms: Option<[&DeviceBuffer; 3]>,
    ) -> Result<(), BackendError> {
        if split.size < rows * (s.rank + 2 * s.state) * 4 || dt_in.size < rows * s.rank * 4 {
            return Err(invalid("Mamba-1 projection buffers smaller than the layer needs"));
        }
        let mut weight_ptrs = [std::ptr::null::<f32>(); 3];
        if let Some(weights) = norms {
            for ((slot, w), len) in weight_ptrs.iter_mut().zip(weights).zip([s.rank, s.state, s.state]) {
                if w.size < len * 4 {
                    return Err(invalid("Mamba-1 norm weights smaller than the layer needs"));
                }
                *slot = dev_ptr(w)?.cast::<f32>().cast_const();
            }
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_mamba1_prep(
                self.raw,
                dev_ptr(split)?.cast(),
                dev_ptr(dt_in)?.cast(),
                to_c(rows, "rows")?,
                to_c(s.rank, "time step rank")?,
                to_c(s.state, "state size")?,
                s.bc_rms_eps.unwrap_or(0.0),
                weight_ptrs[0],
                weight_ptrs[1],
                weight_ptrs[2],
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba1_scan(
        &mut self,
        s: &Mamba1Shape,
        decay: &DeviceBuffer,
        skip: &DeviceBuffer,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        split: &DeviceBuffer,
        dt: &DeviceBuffer,
        mixed: &DeviceBuffer,
        proj: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + s.layer_state_bytes();
        if split.size < rows * (s.rank + 2 * s.state) * 4
            || dt.size < rows * s.inner * 4
            || mixed.size < rows * s.inner * 4
            || proj.size < rows * 2 * s.inner * 4
            || out.size < rows * s.inner * 4
            || decay.size < s.inner * s.state * 4
            || skip.size < s.inner * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("Mamba-1 buffers smaller than the layer needs"));
        }
        let list = ssm_runs(runs)?;
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_mamba1_scan(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.inner, "inner width")?,
                to_c(s.state, "state size")?,
                to_c(s.rank, "time step rank")?,
                state_offset,
                dev_ptr(split)?.cast(),
                dev_ptr(dt)?.cast(),
                dev_ptr(mixed)?.cast(),
                dev_ptr(proj)?.cast(),
                dev_ptr(decay)?.cast(),
                dev_ptr(skip)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    fn supports_zaya(&self, s: &ZayaShape) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        let d = [s.heads, s.kv_heads, s.head_dim, s.k0, s.k1].map(|n| c_int::try_from(n).unwrap_or(0));
        // SAFETY: plain arithmetic on the arguments.
        unsafe { fllm_cuda_zaya_supported(d[0], d[1], d[2], d[3], d[4]) != 0 }
    }

    fn channel_affine(&mut self, x: &mut DeviceBuffer, scale: &DeviceBuffer, bias: &DeviceBuffer, rows: usize, width: usize) -> Result<(), BackendError> {
        if x.size < rows * width * 4 || scale.size < width * 4 || bias.size < width * 4 {
            return Err(invalid("channel affine buffers are smaller than rows x width"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_channel_affine(self.raw, dev_ptr(x)?.cast(), dev_ptr(scale)?.cast(), dev_ptr(bias)?.cast(), rows, to_c(width, "width")?) })
    }

    #[allow(clippy::too_many_arguments)]
    fn zaya_cca(
        &mut self,
        s: &ZayaShape,
        weights: &DeviceBuffer,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        q_in: &DeviceBuffer,
        k_in: &DeviceBuffer,
        v_current: &DeviceBuffer,
        v_delayed: &DeviceBuffer,
        q_out: &mut DeviceBuffer,
        k_out: &mut DeviceBuffer,
        v_out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_zaya(s) {
            return Err(BackendError::UnsupportedOperation("zaya_cca for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + s.layer_state_bytes();
        let (q_len, k_len, half) = (rows * s.heads * s.head_dim * 4, rows * s.kv_heads * s.head_dim * 4, rows * s.value_width() / 2 * 4);
        if q_in.size < q_len
            || q_out.size < q_len
            || k_in.size < k_len
            || k_out.size < k_len
            || v_out.size < k_len
            || v_current.size < half
            || v_delayed.size < half
            || weights.size < s.weight_floats() * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("ZAYA buffers smaller than the layer needs"));
        }
        let list = ssm_runs(runs)?;
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_zaya_cca(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.heads, "heads")?,
                to_c(s.kv_heads, "key heads")?,
                to_c(s.head_dim, "head width")?,
                to_c(s.k0, "depthwise kernel")?,
                to_c(s.k1, "grouped kernel")?,
                state_offset,
                dev_ptr(q_in)?.cast(),
                dev_ptr(k_in)?.cast(),
                dev_ptr(v_current)?.cast(),
                dev_ptr(v_delayed)?.cast(),
                dev_ptr(weights)?.cast(),
                dev_ptr(q_out)?.cast(),
                dev_ptr(k_out)?.cast(),
                dev_ptr(v_out)?.cast(),
            )
        })
    }

    fn supports_doge(&self, max_context: usize) -> bool {
        !self.act.is_narrow() && max_context <= 8192
    }

    fn channel_scale(&mut self, x: &mut DeviceBuffer, scale: &DeviceBuffer, rows: usize, width: usize) -> Result<(), BackendError> {
        if x.size < rows * width * 4 || scale.size < width * 4 {
            return Err(invalid("channel scale buffers are smaller than rows x width"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_channel_scale(self.raw, dev_ptr(x)?.cast(), dev_ptr(scale)?.cast(), rows, to_c(width, "width")?) })
    }

    #[allow(clippy::too_many_arguments)]
    fn doge_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        params: &AttentionParams,
        dt: &Arc<Vec<f32>>,
        keep: usize,
    ) -> Result<(), BackendError> {
        params.validate(kv, block_tables, lengths, layer_idx)?;
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        let (dk, dv, heads) = (params.head_dim, params.value_dim, params.num_heads);
        if q.size < rows * heads * dk * 4 || out.size < rows * heads * dv * 4 || !matches!(kv.kv_kind, 1 | 2) || dk > MAX_ATTENTION_DIM || dv > MAX_ATTENTION_DIM {
            return Err(invalid("Doge attention buffers or cache format outside what the kernel reads"));
        }
        if dt.len() < params.num_heads + params.num_heads * params.num_kv_heads * dv {
            return Err(invalid("Doge decay weights shorter than the layer needs"));
        }
        let slots = kv.slots();
        let (kk, kvv) = (kv.kv_heads * dk, kv.kv_heads * dv);
        let dtw = self.table(dt)?;
        // SAFETY: `validate` checked the block tables, lengths and parameters against the cache; the pool pointers address the requested layer.
        check(unsafe {
            fllm_cuda_doge_attention(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                lengths.as_ptr(),
                to_c(rows, "rows")?,
                to_c(heads, "heads")?,
                to_c(params.num_kv_heads, "kv heads")?,
                to_c(dk, "key width")?,
                to_c(dv, "value width")?,
                to_c(params.stride, "block table stride")?,
                to_c(params.block_size, "block size")?,
                kv.kv_kind,
                to_c(kv_quant_group(dk), "key group")?,
                to_c(kv_quant_group(dv), "value group")?,
                to_c((slots * kk).div_ceil(2), "key scale base")?,
                to_c((slots * kvv).div_ceil(2), "value scale base")?,
                params.scale,
                dtw,
                to_c(keep, "keep window")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn doge_cdmoe(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        router: &DeviceBuffer,
        down: &DeviceBuffer,
        up: &DeviceBuffer,
        rows: usize,
        hidden: usize,
        keys: usize,
        top_k: usize,
        norm: bool,
        act: u32,
    ) -> Result<(), BackendError> {
        if x.size < rows * hidden * 4
            || out.size < rows * hidden * 4
            || router.size < 2 * keys * hidden * 4
            || down.size < keys * keys * hidden * 4
            || up.size < keys * keys * hidden * 4
        {
            return Err(invalid("Doge expert buffers are smaller than the layer needs"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_doge_cdmoe(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(router)?.cast(),
                dev_ptr(down)?.cast(),
                dev_ptr(up)?.cast(),
                rows,
                to_c(hidden, "hidden")?,
                to_c(keys, "keys")?,
                to_c(top_k, "experts per token")?,
                i32::from(norm),
                act as c_int,
            )
        })
    }

    fn supports_diff_attn(&self) -> bool {
        !self.act.is_narrow()
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_res_mix(&mut self, out: &mut DeviceBuffer, prefix: &DeviceBuffer, blocks: &DeviceBuffer, score: &DeviceBuffer, rows: usize, hidden: usize, nb: usize, eps: f32) -> Result<(), BackendError> {
        if nb > 63 || prefix.size < rows * hidden * 4 || out.size < rows * hidden * 4 || blocks.size < nb * rows * hidden * 4 || score.size < hidden * 4 {
            return Err(invalid("attention residual buffers are smaller than the layer needs, or more than 64 candidates"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_attn_res_mix(self.raw, dev_ptr(out)?.cast(), dev_ptr(prefix)?.cast(), dev_ptr(blocks)?.cast(), dev_ptr(score)?.cast(), rows, to_c(hidden, "hidden")?, to_c(nb, "blocks")?, eps) })
    }

    fn moa_permute(&mut self, out: &mut DeviceBuffer, src: &DeviceBuffer, rows: usize, kv_heads: usize, top_k: usize, d: usize, inverse: bool) -> Result<(), BackendError> {
        let bytes = rows * kv_heads * top_k * d * 4;
        if src.size < bytes || out.size < bytes {
            return Err(invalid("mixture-of-attention-heads buffers are smaller than the layer needs"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_moa_permute(self.raw, dev_ptr(out)?.cast(), dev_ptr(src)?.cast(), rows, to_c(kv_heads, "key heads")?, to_c(top_k, "experts used")?, to_c(d, "head width")?, i32::from(inverse)) })
    }

    fn diff_expand_v(&mut self, out: &mut DeviceBuffer, v: &DeviceBuffer, rows: usize, kv_heads: usize, d: usize) -> Result<(), BackendError> {
        if kv_heads < 2 || !kv_heads.is_multiple_of(2) || v.size < rows * kv_heads * d * 4 || out.size < rows * kv_heads * 2 * d * 4 {
            return Err(invalid("differential attention values smaller than the layer needs"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_diff_expand_v(self.raw, dev_ptr(out)?.cast(), dev_ptr(v)?.cast(), rows, to_c(kv_heads, "key heads")?, to_c(d, "head width")?) })
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_attn_mix(&mut self, out: &mut DeviceBuffer, attn: &DeviceBuffer, rows: usize, heads: usize, width: usize, lambda: f32, scale: f32, eps: f32) -> Result<(), BackendError> {
        if heads < 2 || !heads.is_multiple_of(2) || attn.size < rows * heads * width * 4 || out.size < rows * (heads / 2) * width * 4 {
            return Err(invalid("differential attention output smaller than the layer needs"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_diff_attn_mix(self.raw, dev_ptr(out)?.cast(), dev_ptr(attn)?.cast(), rows, to_c(heads, "heads")?, to_c(width, "width")?, lambda, scale, eps)
        })
    }

    fn supports_rglru(&self, s: &RgLruShape) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        let dims = [s.width, s.kernel, s.blocks].map(|n| c_int::try_from(n).unwrap_or(0));
        // SAFETY: plain arithmetic on the arguments.
        unsafe { fllm_cuda_rglru_supported(dims[0], dims[1], dims[2]) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn rglru_cell(
        &mut self,
        s: &RgLruShape,
        weights: &DeviceBuffer,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        xin: &DeviceBuffer,
        gate_y: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_rglru(s) {
            return Err(BackendError::UnsupportedOperation("rglru_cell for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + s.layer_state_bytes();
        if xin.size < rows * s.width * 4
            || gate_y.size < rows * s.width * 4
            || out.size < rows * s.width * 4
            || weights.size < s.weight_floats() * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("RG-LRU buffers smaller than the layer needs"));
        }
        let list = ssm_runs(runs)?;
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_rglru_cell(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.width, "width")?,
                to_c(s.kernel, "kernel")?,
                to_c(s.blocks, "blocks")?,
                state_offset,
                dev_ptr(xin)?.cast(),
                dev_ptr(gate_y)?.cast(),
                dev_ptr(weights)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    fn supports_xlstm(&self, s: &XlstmShape) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        let dims = [s.heads, s.dqk, s.dv].map(|n| c_int::try_from(n).unwrap_or(0));
        // SAFETY: plain arithmetic on the arguments.
        unsafe { fllm_cuda_xlstm_supported(dims[0], dims[1], dims[2]) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn xlstm_cell(
        &mut self,
        s: &XlstmShape,
        norm: &DeviceBuffer,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        o: &DeviceBuffer,
        i: &DeviceBuffer,
        f: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_xlstm(s) {
            return Err(BackendError::UnsupportedOperation("xlstm_cell for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + s.layer_state_bytes();
        let (qk_len, v_len) = (rows * s.heads * s.dqk * 4, rows * s.heads * s.dv * 4);
        if q.size < qk_len
            || k.size < qk_len
            || v.size < v_len
            || o.size < v_len
            || out.size < v_len
            || i.size < rows * s.heads * 4
            || f.size < rows * s.heads * 4
            || norm.size < s.heads * s.dv * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("xLSTM buffers smaller than the layer needs"));
        }
        let list = ssm_runs(runs)?;
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_xlstm_cell(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.heads, "heads")?,
                to_c(s.dqk, "query width")?,
                to_c(s.dv, "value width")?,
                state_offset,
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(o)?.cast(),
                dev_ptr(i)?.cast(),
                dev_ptr(f)?.cast(),
                dev_ptr(norm)?.cast(),
                s.gate_cap,
                s.eps,
                s.norm_eps,
                dev_ptr(out)?.cast(),
            )
        })
    }

    fn activation(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, mode: i32) -> Result<(), BackendError> {
        if self.act.is_narrow() {
            let n = x.size.min(out.size) / 4;
            let xf = self.wide_slot(0, n * 4)?;
            let mut of = self.wide_slot(1, n * 4)?;
            self.widen_into(&xf, x, n)?;
            self.bridge(|s| s.activation(&mut of, &xf, mode))?;
            return self.narrow_into(out, &of, n);
        }
        if !x.size.is_multiple_of(4) || out.size < x.size {
            return Err(invalid("activation output smaller than its input"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_act(self.raw, dev_ptr(x)?.cast(), dev_ptr(out)?.cast(), x.size / 4, mode) })
    }

    fn supports_xielu(&self) -> bool {
        true
    }

    fn xielu(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, params: [f32; 4]) -> Result<(), BackendError> {
        if self.act.is_narrow() {
            let n = x.size.min(out.size) / 4;
            let xf = self.wide_slot(0, n * 4)?;
            let mut of = self.wide_slot(1, n * 4)?;
            self.widen_into(&xf, x, n)?;
            self.bridge(|s| s.xielu(&mut of, &xf, params))?;
            return self.narrow_into(out, &of, n);
        }
        if !x.size.is_multiple_of(4) || out.size < x.size {
            return Err(invalid("xielu output smaller than its input"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_xielu(self.raw, dev_ptr(x)?.cast(), dev_ptr(out)?.cast(), x.size / 4, params[0], params[1], params[2], params[3]) })
    }

    fn activation_glu(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer, mode: i32) -> Result<(), BackendError> {
        if self.act.is_narrow() {
            let n = gate.size.min(up.size).min(out.size) / 4;
            let gf = self.wide_slot(0, n * 4)?;
            let uf = self.wide_slot(1, n * 4)?;
            let mut of = self.wide_slot(2, n * 4)?;
            self.widen_into(&gf, gate, n)?;
            self.widen_into(&uf, up, n)?;
            self.bridge(|s| s.activation_glu(&mut of, &gf, &uf, mode))?;
            return self.narrow_into(out, &of, n);
        }
        if !gate.size.is_multiple_of(4) || up.size < gate.size || out.size < gate.size {
            return Err(invalid("gated activation buffers differ in size"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_act_glu(self.raw, dev_ptr(gate)?.cast(), dev_ptr(up)?.cast(), dev_ptr(out)?.cast(), gate.size / 4, mode)
        })
    }

    fn softplus_gate_mul(&mut self, x: &mut DeviceBuffer, gate: &DeviceBuffer, beta: f32) -> Result<(), BackendError> {
        if !x.size.is_multiple_of(4) || gate.size < x.size || beta <= 0.0 {
            return Err(invalid("attention gate shorter than its target"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_softplus_mul(self.raw, dev_ptr(x)?.cast(), dev_ptr(gate)?.cast(), x.size / 4, beta) })
    }

    fn head_gate_mul(&mut self, x: &mut DeviceBuffer, gate: &DeviceBuffer, dv: usize, softplus_beta: Option<f32>) -> Result<(), BackendError> {
        let beta = softplus_beta.unwrap_or(0.0);
        if !x.size.is_multiple_of(4) || dv == 0 || !(x.size / 4).is_multiple_of(dv) || gate.size < x.size / dv || softplus_beta.is_some_and(|b| b <= 0.0) {
            return Err(invalid("per-head attention gate does not fit its target"));
        }
        // SAFETY: the gate holds one float per `dv` values of x (checked above).
        check(unsafe { fllm_cuda_head_gate_mul(self.raw, self.act.code(), dev_ptr(x)?.cast(), dev_ptr(gate)?.cast(), x.size / 4, dv, beta) })
    }

    fn scale_inplace(&mut self, x: &mut DeviceBuffer, factor: f32) -> Result<(), BackendError> {
        if !x.size.is_multiple_of(4) {
            return Err(invalid("scale target is not a whole number of floats"));
        }
        // SAFETY: the buffer is a whole number of floats.
        check(unsafe { fllm_cuda_scale(self.raw, dev_ptr(x)?.cast(), x.size / 4, factor) })
    }

    fn logit_cap_inplace(&mut self, x: &mut DeviceBuffer, scale: f32, cap: Option<f32>) -> Result<(), BackendError> {
        if !x.size.is_multiple_of(4) {
            return Err(invalid("logit target is not a whole number of floats"));
        }
        if cap.is_some_and(|c| c <= 0.0 || !c.is_finite()) || !scale.is_finite() {
            return Err(invalid("logit cap must be positive and finite"));
        }
        // SAFETY: the buffer is a whole number of floats.
        check(unsafe { fllm_cuda_logit_cap(self.raw, dev_ptr(x)?.cast(), x.size / 4, scale, cap.unwrap_or(0.0)) })
    }

    fn supports_logit_cap(&self) -> bool {
        true
    }

    fn logit_row_scale_inplace(&mut self, x: &mut DeviceBuffer, scales: &DeviceBuffer, rows: usize, cols: usize) -> Result<(), BackendError> {
        if x.size != rows * cols * 4 || scales.size != cols * 4 {
            return Err(invalid("logit row scale shape mismatch"));
        }
        // SAFETY: both buffers are whole numbers of floats of the checked sizes.
        check(unsafe { fllm_cuda_logit_row_scale(self.raw, dev_ptr(x)?.cast(), dev_ptr(scales)?.cast(), rows, cols) })
    }

    fn supports_logit_row_scale(&self) -> bool {
        true
    }

    fn supports_head_gate(&self) -> bool {
        true
    }

    fn rotate_heads(&mut self, out: &mut DeviceBuffer, x: &DeviceBuffer, dim: usize, shift: usize) -> Result<(), BackendError> {
        if dim == 0 || shift >= dim || !x.size.is_multiple_of(dim * 4) || out.size < x.size {
            return Err(invalid("head rotation does not fit its buffers"));
        }
        // SAFETY: both buffers hold `x.size / 4` floats (checked above).
        check(unsafe { fllm_cuda_rotate_heads(self.raw, dev_ptr(x)?.cast(), dev_ptr(out)?.cast(), x.size / 4, to_c(dim, "dim")?, to_c(shift, "shift")?) })
    }

    fn supports_rotate_heads(&self) -> bool {
        !self.act.is_narrow()
    }

    fn glu_clamped(&mut self, out: &mut DeviceBuffer, gate: &DeviceBuffer, up: &DeviceBuffer, kind: ClampedGlu) -> Result<(), BackendError> {
        if !out.size.is_multiple_of(4) || gate.size < out.size || up.size < out.size {
            return Err(invalid("clamped gated activation does not fit its buffers"));
        }
        let (code, p0, p1) = match kind {
            ClampedGlu::Clamp(limit) => (0, limit, 0.0),
            ClampedGlu::Situ(beta, linear_beta) => (1, beta, linear_beta),
        };
        // SAFETY: the three buffers hold at least `out.size / 4` floats (checked above).
        check(unsafe { fllm_cuda_glu_ext(self.raw, dev_ptr(gate)?.cast(), dev_ptr(up)?.cast(), dev_ptr(out)?.cast(), out.size / 4, code, p0, p1) })
    }

    fn supports_glu_clamped(&self) -> bool {
        !self.act.is_narrow()
    }

    fn supports_hc(&self, hc: usize) -> bool {
        // SAFETY: plain arithmetic on the argument.
        !self.act.is_narrow() && unsafe { fllm_cuda_hc_supported(hc as c_int) } != 0
    }

    fn hc_mix(
        &mut self,
        collapsed: &mut DeviceBuffer,
        post: &mut DeviceBuffer,
        comb: &mut DeviceBuffer,
        streams: &DeviceBuffer,
        mixes: Option<&DeviceBuffer>,
        base: Option<&DeviceBuffer>,
        scale: Option<&DeviceBuffer>,
        rows: usize,
        hc: usize,
        hidden: usize,
        mode: HcMode,
        eps: f32,
    ) -> Result<(), BackendError> {
        let width = mode.mix_width(hc);
        let (code, iters, magnitude) = match mode {
            HcMode::Independent { magnitude } => (0, 0, magnitude),
            HcMode::Sinkhorn { iters } => (1, iters.max(1), 0.0),
            HcMode::Head => (2, 0, 0.0),
            HcMode::Mean => (3, 0, 0.0),
        };
        if rows == 0 {
            return Ok(());
        }
        let needs_comb = matches!(mode, HcMode::Sinkhorn { .. });
        if streams.size < rows * hc * hidden * 4
            || collapsed.size < rows * hidden * 4
            || (!matches!(mode, HcMode::Head | HcMode::Mean) && post.size < rows * hc * 4)
            || (needs_comb && comb.size < rows * hc * hc * 4)
            || (width > 0 && (mixes.is_none_or(|m| m.size < rows * width * 4) || base.is_none_or(|b| b.size < width * 4) || scale.is_none()))
        {
            return Err(invalid("hyper-connection buffers do not fit the batch"));
        }
        let null = std::ptr::null();
        let ptr = |b: Option<&DeviceBuffer>| -> Result<*const f32, BackendError> { b.map_or(Ok(null), |b| dev_ptr(b).map(|p| p.cast_const().cast())) };
        // SAFETY: sizes were checked above; the pointers of unused operands stay null and are not read in that mode.
        check(unsafe {
            fllm_cuda_hc_mix(
                self.raw,
                dev_ptr(streams)?.cast(),
                ptr(mixes)?,
                ptr(base)?,
                ptr(scale)?,
                dev_ptr(post)?.cast(),
                dev_ptr(comb)?.cast(),
                dev_ptr(collapsed)?.cast(),
                to_c(rows, "rows")?,
                to_c(hc, "streams")?,
                to_c(hidden, "hidden")?,
                code,
                to_c(iters, "iterations")?,
                eps,
                magnitude,
            )
        })
    }

    fn hc_combine(
        &mut self,
        streams: &mut DeviceBuffer,
        post: &DeviceBuffer,
        comb: Option<&DeviceBuffer>,
        block: &DeviceBuffer,
        rows: usize,
        hc: usize,
        hidden: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        if streams.size < rows * hc * hidden * 4 || post.size < rows * hc * 4 || block.size < rows * hidden * 4 || comb.is_some_and(|c| c.size < rows * hc * hc * 4) {
            return Err(invalid("hyper-connection buffers do not fit the batch"));
        }
        let comb_ptr = match comb {
            Some(c) => dev_ptr(c)?.cast_const().cast(),
            None => std::ptr::null(),
        };
        // SAFETY: sizes were checked above.
        check(unsafe { fllm_cuda_hc_combine(self.raw, dev_ptr(streams)?.cast(), dev_ptr(post)?.cast(), comb_ptr, dev_ptr(block)?.cast(), to_c(rows, "rows")?, to_c(hc, "streams")?, to_c(hidden, "hidden")?) })
    }

    fn supports_dsa(&self, params: &DsaParams, key_dim: usize, kv_kind: i32) -> bool {
        !self.act.is_narrow()
            && kv_kind == 1
            && params.topk > 0
            && params.heads > 0
            && params.dim > 0
            && (params.kpool <= 1 || (params.topk >= params.kpool && unsafe { fllm_cuda_dsa_pool_supported(params.dim as c_int, params.kpool as c_int) } != 0))
            // SAFETY: plain arithmetic on the arguments.
            && unsafe { fllm_cuda_dsa_supported(params.heads as c_int, params.dim as c_int, params.topk as c_int, key_dim as c_int) } != 0
    }

    fn dsa_select(
        &mut self,
        sel: &mut DeviceBuffer,
        store: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        gate: Option<&DeviceBuffer>,
        ape: Option<&DeviceBuffer>,
        w: &DeviceBuffer,
        slots: &[usize],
        block_tables: &[i64],
        lengths: &[i64],
        p: &DsaParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        let (heads, dim) = (p.heads, p.dim);
        let width = p.store_width();
        let sel_width = p.sel_width();
        let pooled = p.kpool > 1;
        if pooled && (gate.is_none_or(|g| g.size < rows * dim * 4) || ape.is_none_or(|a| a.size < p.kpool * dim * 4)) {
            return Err(invalid("k-pool indexer: gate scores or position bias missing"));
        }
        let store_slots = store.size / (width * 4);
        if slots.len() != rows
            || block_tables.len() != rows * p.stride
            || q.size < rows * heads * dim * 4
            || k.size < rows * dim * 4
            || w.size < rows * heads * 4
            || sel.size < rows * sel_width * 4
            || slots.iter().any(|&s| s >= store_slots)
            || lengths.iter().any(|&n| n <= 0 || (n as usize).div_ceil(p.block_size) > p.stride)
            || lengths.iter().enumerate().any(|(r, &n)| block_tables[r * p.stride..][..(n as usize).div_ceil(p.block_size)].iter().any(|&b| b < 0 || (b as usize + 1) * p.block_size > store_slots))
        {
            return Err(invalid("lightning indexer: buffers, slots, lengths or block tables do not fit the batch"));
        }
        let ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        // SAFETY: the sizes were checked above; the slot list is copied before the call returns.
        let gate_ptr = match gate {
            Some(g) if pooled => dev_ptr(g)?.cast_const().cast(),
            _ => std::ptr::null(),
        };
        check(unsafe { fllm_cuda_dsa_keys(self.raw, dev_ptr(store)?.cast(), dev_ptr(k)?.cast(), gate_ptr, ids.as_ptr(), to_c(rows, "rows")?, to_c(dim, "dim")?, to_c(width, "width")?) })?;
        self.dsa_scores_topk(sel, store, q, w, ape, block_tables, lengths, p)
    }

    fn dsa_score_select(
        &mut self,
        sel: &mut DeviceBuffer,
        store: &DeviceBuffer,
        q: &DeviceBuffer,
        w: &DeviceBuffer,
        block_tables: &[i64],
        lengths: &[i64],
        p: &DsaParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        let store_slots = store.size / (p.dim * 4);
        if p.kpool > 1
            || block_tables.len() != rows * p.stride
            || q.size < rows * p.heads * p.dim * 4
            || w.size < rows * p.heads * 4
            || sel.size < rows * p.topk * 4
            || lengths.iter().any(|&n| n <= 0 || (n as usize).div_ceil(p.block_size) > p.stride)
            || lengths.iter().enumerate().any(|(r, &n)| block_tables[r * p.stride..][..(n as usize).div_ceil(p.block_size)].iter().any(|&b| b < 0 || (b as usize + 1) * p.block_size > store_slots))
        {
            return Err(invalid("lightning indexer: buffers, lengths or block tables do not fit the batch"));
        }
        self.dsa_scores_topk(sel, store, q, w, None, block_tables, lengths, p)
    }

    fn supports_v4(&self, s: &V4Shape) -> bool {
        // SAFETY: plain arithmetic on the arguments.
        !self.act.is_narrow()
            && unsafe { fllm_cuda_v4_supported(s.head_dim as c_int, s.rope as c_int, s.window as c_int, s.heads as c_int, s.o_groups as c_int) } != 0
            && s.index.is_none_or(|i| self.supports_dsa(&DsaParams { heads: i.heads, dim: i.dim, topk: i.topk, stride: 1, block_size: 1, scale: 1.0, head_scale: 1.0, kpool: 1, always_tail: false }, s.head_dim, 1))
    }

    fn v4_rope(&mut self, x: &mut DeviceBuffer, cs: &DeviceBuffer, rows: usize, groups: usize, dim: usize, rope: usize, sign: f32) -> Result<(), BackendError> {
        if rows == 0 || groups == 0 {
            return Ok(());
        }
        if rope == 0 || rope > dim || !rope.is_multiple_of(2) || x.size < rows * groups * dim * 4 || cs.size < rows * (rope / 2) * 8 {
            return Err(invalid("DeepSeek-V4 rotation does not fit its buffers"));
        }
        // SAFETY: sizes were checked above.
        check(unsafe { fllm_cuda_v4_rope(self.raw, dev_ptr(x)?.cast(), dev_ptr(cs)?.cast(), to_c(rows, "rows")?, to_c(groups, "groups")?, to_c(dim, "dim")?, to_c(rope, "rope")?, sign) })
    }

    fn v4_compress(
        &mut self,
        which: V4Pool,
        shape: &V4Shape,
        runs: &[V4Run<'_>],
        state_offset: usize,
        kv: &DeviceBuffer,
        gate: &DeviceBuffer,
        pos: &DeviceBuffer,
        norm: &DeviceBuffer,
        cs_entry: &DeviceBuffer,
        eps: f32,
    ) -> Result<(), BackendError> {
        let (dim, coff, ratio) = match which {
            V4Pool::Attention => (shape.head_dim, shape.coff(), shape.ratio),
            V4Pool::Index => (shape.index.map_or(0, |i| i.dim), 2, shape.ratio),
        };
        let rows = runs.iter().map(|r| r.first_row + r.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(());
        }
        let lay = shape.layout();
        let state_end = state_offset + lay.total * 4;
        let w = coff * dim;
        if dim == 0 || ratio == 0 || kv.size < rows * w * 4 || gate.size < rows * w * 4 || pos.size < ratio * w * 4 || norm.size < dim * 4 || cs_entry.size < rows * (shape.rope / 2) * 8 || runs.iter().any(|r| r.state.size < state_end) {
            return Err(invalid("DeepSeek-V4 compressor buffers are smaller than the layer needs"));
        }
        let (buf_kv, buf_gate, ov_kv, ov_gate, entries) = match which {
            V4Pool::Attention => (lay.buf_kv, lay.buf_gate, lay.ov_kv, lay.ov_gate, lay.entries),
            V4Pool::Index => (lay.index_buf_kv, lay.index_buf_gate, lay.index_ov_kv, lay.index_ov_gate, lay.index_entries),
        };
        let base = state_offset / 4;
        for run in runs.iter().filter(|r| r.rows > 0) {
            // SAFETY: sizes were checked above; the offsets lie inside the state of the layer.
            check(unsafe {
                fllm_cuda_v4_compress(
                    self.raw,
                    dev_ptr(run.state)?.cast(),
                    dev_ptr(kv)?.cast(),
                    dev_ptr(gate)?.cast(),
                    dev_ptr(pos)?.cast(),
                    dev_ptr(norm)?.cast(),
                    dev_ptr(cs_entry)?.cast(),
                    to_c(run.first_row, "run start")?,
                    to_c(run.rows, "run length")?,
                    to_c(run.position, "position")?,
                    to_c(dim, "dim")?,
                    to_c(coff, "series")?,
                    to_c(ratio, "ratio")?,
                    to_c(shape.rope, "rope")?,
                    eps,
                    base + buf_kv,
                    base + buf_gate,
                    base + ov_kv,
                    base + ov_gate,
                    base + entries,
                )
            })?;
        }
        Ok(())
    }

    fn v4_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceBuffer,
        shape: &V4Shape,
        runs: &[V4Run<'_>],
        state_offset: usize,
        sinks: &DeviceBuffer,
        sel: Option<&DeviceBuffer>,
        cs: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        let rows = runs.iter().map(|r| r.first_row + r.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(());
        }
        let (heads, hd) = (shape.heads, shape.head_dim);
        let lay = shape.layout();
        let topk = shape.index.map_or(0, |i| i.topk);
        let state_end = state_offset + lay.total * 4;
        if q.size < rows * heads * hd * 4
            || kv.size < rows * hd * 4
            || out.size < rows * heads * hd * 4
            || sinks.size < heads * 4
            || cs.size < rows * (shape.rope / 2) * 8
            || sel.is_some_and(|s| topk == 0 || s.size < rows * topk * 4)
            || runs.iter().any(|r| r.state.size < state_end)
        {
            return Err(invalid("DeepSeek-V4 attention buffers are smaller than the batch needs"));
        }
        let sel_ptr = match sel {
            Some(s) => dev_ptr(s)?.cast_const().cast(),
            None => std::ptr::null(),
        };
        let base = state_offset / 4;
        let scale = (hd as f32).powf(-0.5);
        for run in runs.iter().filter(|r| r.rows > 0) {
            // SAFETY: sizes were checked above; the ring and entries lie inside the state of the layer.
            check(unsafe {
                fllm_cuda_v4_attention(
                    self.raw,
                    dev_ptr(out)?.cast(),
                    dev_ptr(q)?.cast(),
                    dev_ptr(kv)?.cast(),
                    dev_ptr(run.state)?.cast_const().cast(),
                    dev_ptr(sinks)?.cast(),
                    sel_ptr,
                    dev_ptr(cs)?.cast(),
                    to_c(run.first_row, "run start")?,
                    to_c(run.rows, "run length")?,
                    to_c(run.position, "position")?,
                    to_c(heads, "heads")?,
                    to_c(hd, "head width")?,
                    to_c(shape.rope, "rope")?,
                    to_c(shape.window, "window")?,
                    to_c(shape.ratio, "ratio")?,
                    to_c(topk, "top-k")?,
                    to_c(shape.o_groups, "groups")?,
                    to_c(rows, "rows")?,
                    base + lay.ring,
                    base + lay.entries,
                    scale,
                )
            })?;
        }
        Ok(())
    }

    fn v4_ring_write(&mut self, shape: &V4Shape, runs: &[V4Run<'_>], state_offset: usize, kv: &DeviceBuffer) -> Result<(), BackendError> {
        let rows = runs.iter().map(|r| r.first_row + r.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(());
        }
        let lay = shape.layout();
        if kv.size < rows * shape.head_dim * 4 || runs.iter().any(|r| r.state.size < state_offset + lay.total * 4) {
            return Err(invalid("DeepSeek-V4 ring buffers are smaller than the layer needs"));
        }
        for run in runs.iter().filter(|r| r.rows > 0) {
            // SAFETY: sizes were checked above.
            check(unsafe {
                fllm_cuda_v4_ring(
                    self.raw,
                    dev_ptr(run.state)?.cast(),
                    dev_ptr(kv)?.cast(),
                    to_c(run.first_row, "run start")?,
                    to_c(run.rows, "run length")?,
                    to_c(run.position, "position")?,
                    to_c(shape.head_dim, "head width")?,
                    to_c(shape.window, "window")?,
                    state_offset / 4 + lay.ring,
                )
            })?;
        }
        Ok(())
    }

    fn dsa_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        layer_idx: usize,
        sel: &DeviceBuffer,
        topk: usize,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        if kv.kv_kind != 1 || params.stride == 0 || block_tables.is_empty() || !block_tables.len().is_multiple_of(params.stride) {
            return Err(invalid("sparse attention needs an f16 cache and whole block table rows"));
        }
        let rows = block_tables.len() / params.stride;
        let (heads, dk, dv) = (params.num_heads, params.head_dim, params.value_dim);
        if q.size < rows * heads * dk * 4 || out.size < rows * heads * dv * 4 || sel.size < rows * topk * 4 || params.num_kv_heads == 0 || !heads.is_multiple_of(params.num_kv_heads) {
            return Err(invalid("sparse attention q / out / selection smaller than the batch"));
        }
        // the positions in `sel` come from `dsa_select`, which checked the blocks of the visible tokens
        if params.sinks.as_ref().is_some_and(|s| s.len() < heads) {
            return Err(invalid("sparse attention: fewer sink values than heads"));
        }
        let sinks = match &params.sinks {
            Some(s) => self.table(s)?,
            None => std::ptr::null(),
        };
        // SAFETY: sizes were checked above; the pool pointers address the requested layer.
        check(unsafe {
            fllm_cuda_dsa_attention(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                dev_ptr(sel)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                sinks,
                to_c(rows, "rows")?,
                to_c(topk, "top-k")?,
                to_c(heads, "heads")?,
                to_c(params.num_kv_heads, "kv heads")?,
                to_c(dk, "key width")?,
                to_c(dv, "value width")?,
                to_c(params.stride, "block table stride")?,
                to_c(params.block_size, "block size")?,
                params.scale,
            )
        })
    }

    fn supports_block_sparse(&self, p: &BlockSparseParams, heads: usize, kv_heads: usize, head_dim: usize, kv_kind: i32) -> bool {
        !self.act.is_narrow()
            && kv_kind == 1
            && p.heads > 0
            && heads.is_multiple_of(p.heads.max(1))
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            // SAFETY: plain arithmetic on the arguments.
            && unsafe { fllm_cuda_block_sparse_supported(p.heads as c_int, p.dim as c_int, p.topk as c_int, p.block as c_int, head_dim as c_int) } != 0
    }

    fn block_select(
        &mut self,
        sel: &mut DeviceBuffer,
        store: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        slots: &[usize],
        block_tables: &[i64],
        lengths: &[i64],
        p: &BlockSparseParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        let (heads, dim) = (p.heads, p.dim);
        let store_slots = store.size / (dim * 4);
        if slots.len() != rows
            || block_tables.len() != rows * p.stride
            || q.size < rows * heads * dim * 4
            || k.size < rows * dim * 4
            || sel.size < rows * heads * p.topk * 4
            || slots.iter().any(|&s| s >= store_slots)
            || lengths.iter().any(|&n| n <= 0 || (n as usize).div_ceil(p.block_size) > p.stride)
            || lengths.iter().enumerate().any(|(r, &n)| block_tables[r * p.stride..][..(n as usize).div_ceil(p.block_size)].iter().any(|&b| b < 0 || (b as usize + 1) * p.block_size > store_slots))
        {
            return Err(invalid("block indexer: buffers smaller than the batch, or a block outside the key store"));
        }
        let ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        // SAFETY: the sizes were checked above; the slot list is copied before the call returns.
        check(unsafe { fllm_cuda_dsa_keys(self.raw, dev_ptr(store)?.cast(), dev_ptr(k)?.cast(), std::ptr::null(), ids.as_ptr(), to_c(rows, "rows")?, to_c(dim, "dim")?, to_c(dim, "width")?) })?;
        let max_len = lengths.iter().map(|&n| n as usize).max().unwrap_or(1);
        let nb = max_len.div_ceil(p.block);
        // rows are scored in chunks of at most 1M (row, head, position) triples (about 1.3e8 multiply-adds at 128 values), so that one launch stays short (display watchdogs)
        let chunk = (1usize << 20).div_euclid(max_len * heads).clamp(1, rows);
        let score_bytes = chunk * heads * nb * 4;
        if self.dsa_scores.as_ref().is_none_or(|b| b.size < score_bytes) {
            self.dsa_scores = None;
            self.dsa_scores = Some(self.alloc(score_bytes.max(256))?);
        }
        let scores = self.dsa_scores.as_ref().ok_or_else(|| invalid("score buffer"))?;
        // SAFETY: sizes checked above; the tables and lengths are staged by the call, `scores` holds a chunk of block scores.
        check(unsafe {
            fllm_cuda_block_select(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(store)?.cast(),
                dev_ptr(scores)?.cast(),
                dev_ptr(sel)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                lengths.as_ptr(),
                to_c(rows, "rows")?,
                to_c(chunk, "chunk")?,
                to_c(heads, "indexer heads")?,
                to_c(dim, "dim")?,
                to_c(p.block, "block")?,
                to_c(p.topk, "top-k")?,
                to_c(p.local, "local blocks")?,
                to_c(p.stride, "block table stride")?,
                to_c(p.block_size, "page size")?,
            )
        })
    }

    fn block_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        sel: &DeviceBuffer,
        p: &BlockSparseParams,
        params: &AttentionParams,
    ) -> Result<(), BackendError> {
        if kv.kv_kind != 1 || params.stride == 0 || block_tables.is_empty() || !block_tables.len().is_multiple_of(params.stride) {
            return Err(invalid("block-sparse attention needs an f16 cache and whole block table rows"));
        }
        let rows = block_tables.len() / params.stride;
        let (heads, dk, dv) = (params.num_heads, params.head_dim, params.value_dim);
        if lengths.len() != rows
            || q.size < rows * heads * dk * 4
            || out.size < rows * heads * dv * 4
            || sel.size < rows * p.heads * p.topk * 4
            || params.num_kv_heads == 0
            || !heads.is_multiple_of(params.num_kv_heads)
            || p.heads == 0
            || !heads.is_multiple_of(p.heads)
        {
            return Err(invalid("block-sparse attention q / out / selection smaller than the batch"));
        }
        // SAFETY: sizes were checked above; the pool pointers address the requested layer; `sel` comes from `block_select` for the same rows.
        check(unsafe {
            fllm_cuda_block_attention(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                dev_ptr(sel)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                lengths.as_ptr(),
                to_c(rows, "rows")?,
                to_c(p.topk, "top-k")?,
                to_c(p.heads, "indexer heads")?,
                to_c(p.block, "block")?,
                to_c(heads, "heads")?,
                to_c(params.num_kv_heads, "kv heads")?,
                to_c(dk, "key width")?,
                to_c(dv, "value width")?,
                to_c(params.stride, "block table stride")?,
                to_c(params.block_size, "page size")?,
                params.scale,
            )
        })
    }

    fn supports_conv_resid(&self, channels: usize, taps: usize) -> bool {
        // SAFETY: plain arithmetic on the arguments.
        !self.act.is_narrow() && ssm_enabled_on_build() && unsafe { fllm_cuda_conv_resid_supported(channels as c_int, taps as c_int) } != 0
    }

    fn conv_resid(
        &mut self,
        channels: usize,
        taps: usize,
        weights: &DeviceBuffer,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_conv_resid(channels, taps) {
            return Err(BackendError::UnsupportedOperation("conv_resid for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + channels * (taps - 1) * 4;
        if x.size < rows * channels * 4 || out.size < rows * channels * 4 || weights.size < channels * taps * 4 || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows) {
            return Err(invalid("convolution buffers smaller than the layer needs"));
        }
        // mirrors InkRun in inkling.cu
        #[repr(C)]
        struct RunC {
            state: u64,
            row0: i32,
            n: i32,
            reset: i32,
            pad: i32,
        }
        let mut list = Vec::with_capacity(runs.len());
        for r in runs {
            list.push(RunC { state: dev_ptr(r.state)? as u64, row0: to_c(r.first_row, "run start")?, n: to_c(r.rows, "run length")?, reset: i32::from(r.reset), pad: 0 });
        }
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_conv_resid(self.raw, list.as_ptr().cast(), to_c(list.len(), "runs")?, to_c(channels, "channels")?, to_c(taps, "taps")?, state_offset, dev_ptr(x)?.cast(), dev_ptr(weights)?.cast(), dev_ptr(out)?.cast())
        })
    }

    fn supports_rel_attention(&self, p: &RelAttnParams, kv_kind: i32) -> bool {
        // SAFETY: plain arithmetic on the arguments.
        !self.act.is_narrow()
            && kv_kind == 1
            && p.kv_heads > 0
            && p.heads.is_multiple_of(p.kv_heads)
            && unsafe { fllm_cuda_rel_attention_supported(p.head_dim as c_int, p.d_rel as c_int) } != 0
    }

    fn rel_attention(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        rel: &DeviceBuffer,
        profile: &DeviceBuffer,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        p: &RelAttnParams,
    ) -> Result<(), BackendError> {
        if kv.kv_kind != 1 || p.stride == 0 || block_tables.is_empty() || !block_tables.len().is_multiple_of(p.stride) {
            return Err(invalid("relative-position attention needs an f16 cache and whole block table rows"));
        }
        let rows = block_tables.len() / p.stride;
        if lengths.len() != rows
            || q.size < rows * p.heads * p.head_dim * 4
            || out.size < rows * p.heads * p.head_dim * 4
            || rel.size < rows * p.heads * p.d_rel * 4
            || profile.size < p.d_rel * p.extent * 4
            || !self.supports_rel_attention(p, kv.kv_kind)
        {
            return Err(invalid("relative-position attention buffers smaller than the batch"));
        }
        // SAFETY: sizes were checked above; the pool pointers address the requested layer.
        check(unsafe {
            fllm_cuda_rel_attention(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(rel)?.cast(),
                dev_ptr(profile)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                lengths.as_ptr(),
                to_c(rows, "rows")?,
                to_c(p.heads, "heads")?,
                to_c(p.kv_heads, "kv heads")?,
                to_c(p.head_dim, "head width")?,
                to_c(p.d_rel, "relative channels")?,
                to_c(p.extent, "extent")?,
                to_c(p.window, "window")?,
                to_c(p.log_floor, "log floor")?,
                p.log_alpha,
                p.scale,
                to_c(p.stride, "block table stride")?,
                to_c(p.block_size, "page size")?,
            )
        })
    }

    fn supports_inkling2(&self) -> bool {
        !cfg!(feature = "hip") && !self.act.is_narrow()
    }

    fn conv_resid2(
        &mut self,
        channels: usize,
        taps: usize,
        weights: &DeviceBuffer,
        dyn_weights: Option<&DeviceBuffer>,
        dyn_heads: usize,
        out_scale: f32,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        self.conv_resid2_ckpt(channels, taps, weights, dyn_weights, dyn_heads, out_scale, runs, state_offset, x, out, &[], 0)
    }

    fn conv_resid2_ckpt(
        &mut self,
        channels: usize,
        taps: usize,
        weights: &DeviceBuffer,
        dyn_weights: Option<&DeviceBuffer>,
        dyn_heads: usize,
        out_scale: f32,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        ckpt_ptrs: &[u64],
        ckpt_stride: usize,
    ) -> Result<(), BackendError> {
        if runs.is_empty() || channels == 0 {
            return Ok(());
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if x.size < rows * channels * 4 || out.size < rows * channels * 4 || weights.size < channels * taps * 4 {
            return Err(invalid("conv_resid2: buffers too small"));
        }
        if let Some(d) = dyn_weights {
            if dyn_heads == 0 || !channels.is_multiple_of(dyn_heads) || d.size < rows * dyn_heads * taps * 4 {
                return Err(invalid("conv_resid2: dynamic weights do not match channels and heads"));
            }
        }
        if ckpt_stride > 0 && ckpt_ptrs.len() < runs.len() * ckpt_stride {
            return Err(invalid("conv_resid2_ckpt: checkpoint pointer table too small"));
        }
        #[repr(C)]
        struct Ink2Run {
            state: u64,
            x0: i32,
            pad: i32,
            n: i32,
            reset: i32,
        }
        let packed: Vec<Ink2Run> = runs
            .iter()
            .map(|r| {
                Ok(Ink2Run {
                    state: dev_ptr(r.state)? as u64,
                    x0: to_c(r.first_row, "first_row")?,
                    pad: 0,
                    n: to_c(r.rows, "rows")?,
                    reset: i32::from(r.reset),
                })
            })
            .collect::<Result<Vec<_>, BackendError>>()?;
        let ckpt_ptr = if ckpt_stride > 0 { ckpt_ptrs.as_ptr() } else { std::ptr::null() };
        check(unsafe {
            fllm_cuda_conv_resid2_ckpt(
                self.raw,
                packed.as_ptr().cast(),
                to_c(packed.len(), "runs")?,
                to_c(channels, "channels")?,
                to_c(taps, "taps")?,
                state_offset,
                dev_ptr(x)?.cast(),
                dev_ptr(weights)?.cast(),
                dyn_weights.map(|b| Ok::<_, BackendError>(dev_ptr(b)?.cast_const().cast())).transpose()?.unwrap_or(std::ptr::null()),
                to_c(dyn_heads, "dyn_heads")?,
                out_scale,
                dev_ptr(out)?.cast(),
                ckpt_ptr,
                to_c(ckpt_stride, "ckpt_stride")?,
            )
        })
    }

    fn rel_attention2(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        rel: &DeviceBuffer,
        profile: &DeviceBuffer,
        sinks: Option<&DeviceBuffer>,
        kv: &DeviceKvCache,
        block_tables: &[i64],
        lengths: &[i64],
        layer_idx: usize,
        p: &RelAttnParams,
    ) -> Result<(), BackendError> {
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        if kv.kv_kind != 1 || p.block_size != kv.block_size || block_tables.len() < rows * p.stride {
            return Err(invalid("rel_attention2: cache format or block table shape does not match"));
        }
        if q.size < rows * p.heads * p.head_dim * 4
            || out.size < rows * p.heads * p.head_dim * 4
            || rel.size < rows * p.heads * p.d_rel * 4
            || profile.size < p.d_rel * p.extent * 4
            || sinks.is_some_and(|s| s.size < rows * p.heads * 4)
        {
            return Err(invalid("rel_attention2: buffers too small"));
        }
        check(unsafe {
            fllm_cuda_rel_attention2(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(rel)?.cast(),
                dev_ptr(profile)?.cast(),
                sinks.map(|s| Ok::<_, BackendError>(dev_ptr(s)?.cast_const().cast())).transpose()?.unwrap_or(std::ptr::null()),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                lengths.as_ptr(),
                to_c(rows, "rows")?,
                to_c(p.heads, "heads")?,
                to_c(p.kv_heads, "kv heads")?,
                to_c(p.head_dim, "head width")?,
                to_c(p.d_rel, "relative channels")?,
                to_c(p.extent, "extent")?,
                to_c(p.window, "window")?,
                to_c(p.log_floor, "log floor")?,
                p.log_alpha,
                p.scale,
                to_c(p.stride, "block table stride")?,
                to_c(p.block_size, "page size")?,
            )
        })
    }

    fn ink2_clip(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: Option<&DeviceBuffer>,
        n_vecs: usize,
        dim: usize,
        scale_len: usize,
        threshold: f32,
    ) -> Result<(), BackendError> {
        if n_vecs == 0 || dim == 0 {
            return Ok(());
        }
        if x.size < n_vecs * dim * 4 || out.size < n_vecs * dim * 4 {
            return Err(invalid("ink2_clip: buffers too small"));
        }
        let (sc_ptr, sc_len): (*const f32, usize) = match scale {
            Some(s) => {
                if scale_len == 0 || s.size < scale_len * 4 || !(n_vecs * dim).is_multiple_of(scale_len) {
                    return Err(invalid("ink2_clip: invalid scale buffer"));
                }
                (dev_ptr(s)?.cast_const().cast(), scale_len)
            }
            None => (std::ptr::null(), 1),
        };
        check(unsafe {
            fllm_cuda_ink2_clip(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                sc_ptr,
                to_c(n_vecs, "n_vecs")?,
                to_c(dim, "dim")?,
                to_c(sc_len, "scale_len")?,
                threshold,
            )
        })
    }

    fn ink2_mix(
        &mut self,
        out: &mut DeviceBuffer,
        states: &[&DeviceBuffer],
        query: &DeviceBuffer,
        rows: usize,
        n_queries: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if rows == 0 || states.is_empty() || n_queries == 0 {
            return Ok(());
        }
        if out.size < n_queries * rows * hidden * 4 || query.size < n_queries * hidden * 4 {
            return Err(invalid("ink2_mix: buffers too small"));
        }
        let mut ptrs: Vec<*const std::ffi::c_void> = Vec::with_capacity(states.len());
        for s in states {
            if s.size < rows * hidden * 4 {
                return Err(invalid("ink2_mix: state buffer too small"));
            }
            ptrs.push(dev_ptr(s)?.cast_const().cast());
        }
        check(unsafe {
            fllm_cuda_ink2_mix(
                self.raw,
                dev_ptr(out)?.cast(),
                ptrs.as_ptr(),
                to_c(ptrs.len(), "n_states")?,
                dev_ptr(query)?.cast(),
                to_c(rows, "rows")?,
                to_c(n_queries, "n_queries")?,
                to_c(hidden, "hidden")?,
                eps,
            )
        })
    }

    fn ink2_pair_norm(
        &mut self,
        out: &mut DeviceBuffer,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        if a.size < rows * hidden * 4 || b.size < rows * hidden * 4 || out.size < rows * 2 * hidden * 4 {
            return Err(invalid("ink2_pair_norm: buffers too small"));
        }
        check(unsafe {
            fllm_cuda_ink2_pair_norm(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(a)?.cast(),
                dev_ptr(b)?.cast(),
                to_c(rows, "rows")?,
                to_c(hidden, "hidden")?,
                eps,
            )
        })
    }

    fn ink2_blend(
        &mut self,
        out: &mut DeviceBuffer,
        cur: &DeviceBuffer,
        msg: &DeviceBuffer,
        forget: &DeviceBuffer,
        gain: &DeviceBuffer,
        count: usize,
    ) -> Result<(), BackendError> {
        if count == 0 {
            return Ok(());
        }
        if [out.size, cur.size, msg.size, forget.size, gain.size].iter().any(|&s| s < count * 4) {
            return Err(invalid("ink2_blend: buffers too small"));
        }
        check(unsafe {
            fllm_cuda_ink2_blend(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(cur)?.cast(),
                dev_ptr(msg)?.cast(),
                dev_ptr(forget)?.cast(),
                dev_ptr(gain)?.cast(),
                count,
            )
        })
    }

    fn supports_ink2_loop_ctrl(&self) -> bool {
        !cfg!(feature = "hip") && !self.act.is_narrow()
    }

    fn ink2_loop_ctrl(
        &mut self,
        out: &mut DeviceBuffer,
        cur: &DeviceBuffer,
        msg: &DeviceBuffer,
        w_down: &DeviceWeight,
        w_gain: &DeviceWeight,
        w_forget: &DeviceWeight,
        work: &mut DeviceBuffer,
        rows: usize,
        hidden: usize,
        rank: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if rows == 0 || hidden == 0 || rank == 0 {
            return Ok(());
        }
        if out.size < rows * hidden * 4
            || cur.size < rows * hidden * 4
            || msg.size < rows * hidden * 4
            || work.size < rows * (rank + 2) * 4
            || w_down.quant_type != QuantType::F32
            || w_gain.quant_type != QuantType::F32
            || w_forget.quant_type != QuantType::F32
            || w_down.rows != rank
            || w_down.cols != 2 * hidden
            || w_gain.rows != hidden
            || w_gain.cols != rank
            || w_forget.rows != hidden
            || w_forget.cols != rank
            || w_down.buffer.size < rank * 2 * hidden * 4
            || w_gain.buffer.size < hidden * rank * 4
            || w_forget.buffer.size < hidden * rank * 4
        {
            return Err(invalid("ink2_loop_ctrl: buffers or weight shapes do not match"));
        }
        check(unsafe {
            fllm_cuda_ink2_loop_ctrl(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(cur)?.cast(),
                dev_ptr(msg)?.cast(),
                dev_ptr(&w_down.buffer)?.cast(),
                dev_ptr(&w_gain.buffer)?.cast(),
                dev_ptr(&w_forget.buffer)?.cast(),
                dev_ptr(work)?.cast(),
                to_c(rows, "rows")?,
                to_c(hidden, "hidden")?,
                to_c(rank, "rank")?,
                eps,
            )
        })
    }

    fn supports_dspark_device(&self) -> bool {
        !self.act.is_narrow()
    }

    fn dspark_prep(
        &mut self,
        state: &DeviceBuffer,
        w1: &DeviceWeight,
        tok_dev: &DeviceBuffer,
        tok_offset_bytes: usize,
        tail_row: &DeviceBuffer,
        f_rnn: &DeviceBuffer,
        jp_in: &mut DeviceBuffer,
        rank: usize,
        hidden: usize,
    ) -> Result<(), BackendError> {
        if rank == 0 || hidden == 0 {
            return Ok(());
        }
        if state.size < rank * 4
            || tok_dev.size < tok_offset_bytes + 4
            || !tok_offset_bytes.is_multiple_of(4)
            || tail_row.size < hidden * 4
            || f_rnn.size < hidden * 4
            || jp_in.size < (2 * rank + 2 * hidden) * 4
            || w1.cols != rank
        {
            return Err(invalid("dspark_prep: buffers do not match shape"));
        }
        let kind = w1.quant_type.to_gguf_type_id();
        check(unsafe {
            let tok_ptr = dev_ptr(tok_dev)?.cast::<u8>().add(tok_offset_bytes).cast::<i32>();
            fllm_cuda_dspark_prep(
                self.raw,
                dev_ptr(state)?.cast(),
                dev_ptr(&w1.buffer)?.cast(),
                to_c(kind as usize, "w1_kind")?,
                to_c(w1.rows, "w1_rows")?,
                w1.scale,
                tok_ptr,
                dev_ptr(tail_row)?.cast(),
                dev_ptr(f_rnn)?.cast(),
                dev_ptr(jp_in)?.cast(),
                to_c(rank, "rank")?,
                to_c(hidden, "hidden")?,
            )
        })
    }

    fn dspark_gru_step(
        &mut self,
        jp_out: &DeviceBuffer,
        state: &mut DeviceBuffer,
        markov: &mut DeviceBuffer,
        rank: usize,
    ) -> Result<(), BackendError> {
        if rank == 0 {
            return Ok(());
        }
        if jp_out.size < 3 * rank * 4 || state.size < rank * 4 || markov.size < rank * 4 {
            return Err(invalid("dspark_gru_step: buffers too small"));
        }
        check(unsafe {
            fllm_cuda_dspark_gru(
                self.raw,
                dev_ptr(jp_out)?.cast(),
                dev_ptr(state)?.cast(),
                dev_ptr(markov)?.cast(),
                to_c(rank, "rank")?,
            )
        })
    }

    fn dspark_pick_token(
        &mut self,
        w2_logits: &DeviceBuffer,
        base_logits: Option<&DeviceBuffer>,
        vocab: usize,
        out_tok_dev: &mut DeviceBuffer,
        out_offset_bytes: usize,
    ) -> Result<(), BackendError> {
        if vocab == 0 {
            return Err(invalid("dspark_pick_token: empty vocab"));
        }
        if w2_logits.size < vocab * 4
            || base_logits.is_some_and(|b| b.size < vocab * 4)
            || out_tok_dev.size < out_offset_bytes + 4
            || !out_offset_bytes.is_multiple_of(4)
        {
            return Err(invalid("dspark_pick_token: buffers too small"));
        }
        let b_ptr = match base_logits {
            Some(b) => dev_ptr(b)?.cast(),
            None => std::ptr::null(),
        };
        check(unsafe {
            let out_ptr = dev_ptr(out_tok_dev)?.cast::<u8>().add(out_offset_bytes).cast::<i32>();
            fllm_cuda_dspark_argmax_add(
                self.raw,
                dev_ptr(w2_logits)?.cast(),
                b_ptr,
                to_c(vocab, "vocab")?,
                out_ptr,
            )
        })
    }

    fn supports_qwen4(&self, hc: usize, kernel: usize, dilation: usize) -> bool {
        let c = |n: usize| c_int::try_from(n).unwrap_or(0);
        // SAFETY: plain arithmetic on the arguments.
        !self.act.is_narrow() && unsafe { fllm_cuda_q4_supported(c(hc), c(kernel), c(dilation)) } != 0
    }

    fn q4_act(&mut self, x: &mut DeviceBuffer, mode: i32, scale: f32, factor: f32) -> Result<(), BackendError> {
        if !x.size.is_multiple_of(4) || !(0..=1).contains(&mode) {
            return Err(invalid("q4_act: not a whole number of floats, or an unknown activation"));
        }
        // SAFETY: the buffer holds `x.size / 4` floats.
        check(unsafe { fllm_cuda_q4_act(self.raw, dev_ptr(x)?.cast(), x.size / 4, mode, scale, factor) })
    }

    fn q4_gate_mix(&mut self, out: &mut DeviceBuffer, normed: &DeviceBuffer, gates: &DeviceBuffer, rows: usize, hc: usize, hidden: usize) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        if out.size < rows * hidden * 4 || normed.size < rows * hc * hidden * 4 || gates.size < rows * hc * hidden * 4 {
            return Err(invalid("q4_gate_mix buffers do not fit the batch"));
        }
        // SAFETY: sizes checked above.
        check(unsafe { fllm_cuda_q4_gate_mix(self.raw, dev_ptr(out)?.cast(), dev_ptr(normed)?.cast(), dev_ptr(gates)?.cast(), to_c(rows, "rows")?, to_c(hc, "streams")?, to_c(hidden, "hidden")?) })
    }

    fn q4_ple_gate(&mut self, out: &mut DeviceBuffer, key: &DeviceBuffer, query: &DeviceBuffer, value: &DeviceBuffer, rows: usize, hc: usize, hidden: usize) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        if out.size < rows * hc * hidden * 4 || key.size < rows * hc * hidden * 4 || query.size < rows * hc * hidden * 4 || value.size < rows * hidden * 4 {
            return Err(invalid("q4_ple_gate buffers do not fit the batch"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_q4_ple_gate(self.raw, dev_ptr(out)?.cast(), dev_ptr(key)?.cast(), dev_ptr(query)?.cast(), dev_ptr(value)?.cast(), to_c(rows, "rows")?, to_c(hc, "streams")?, to_c(hidden, "hidden")?)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_ple_conv(
        &mut self,
        out: &mut DeviceBuffer,
        gated: &DeviceBuffer,
        normed: &DeviceBuffer,
        conv: &DeviceBuffer,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        width: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<(), BackendError> {
        if !self.supports_qwen4(1, kernel, dilation) {
            return Err(BackendError::UnsupportedOperation("q4_ple_conv for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let state_end = state_offset + width * (kernel - 1) * dilation * 4;
        if out.size < rows * width * 4
            || gated.size < rows * width * 4
            || normed.size < rows * width * 4
            || conv.size < width * kernel * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("q4_ple_conv buffers smaller than the layer needs"));
        }
        // mirrors Q4Run in qwen4.cu
        #[repr(C)]
        struct RunC {
            state: u64,
            row0: i32,
            n: i32,
            reset: i32,
            pad: i32,
        }
        let mut list = Vec::with_capacity(runs.len());
        for r in runs {
            list.push(RunC { state: dev_ptr(r.state)? as u64, row0: to_c(r.first_row, "run start")?, n: to_c(r.rows, "run length")?, reset: i32::from(r.reset), pad: 0 });
        }
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_q4_ple_conv(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(width, "width")?,
                to_c(kernel, "convolution kernel")?,
                to_c(dilation, "dilation")?,
                state_offset,
                dev_ptr(gated)?.cast(),
                dev_ptr(normed)?.cast(),
                dev_ptr(conv)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_pool_keys(
        &mut self,
        out: &mut DeviceBuffer,
        k: &DeviceBuffer,
        store: &DeviceBuffer,
        store_width: usize,
        norm: &DeviceBuffer,
        rope: &RopeParams,
        meta: &[i32],
        ratio: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let (dim, half) = (rope.dim, rope.rope_dim / 2);
        if ratio == 0 || meta.is_empty() || !meta.len().is_multiple_of(ratio + 1) {
            return Err(invalid("q4_pool_keys: the metadata is not whole rows"));
        }
        let rows = meta.len() / (ratio + 1);
        // SAFETY: plain arithmetic on the arguments.
        if unsafe { fllm_cuda_q4_pool_supported(to_c(dim, "key width")?, to_c(half, "rotary width")?) } == 0 || store_width < dim || self.act.is_narrow() {
            return Err(BackendError::UnsupportedOperation("q4_pool_keys for this key width".into()));
        }
        let table_rows = rope.cos.len().checked_div(half).unwrap_or(0);
        let in_range = |p: i32| p < 0 || (p as usize) < table_rows;
        if out.size < rows * dim * 4 || k.size < rows * dim * 4 || norm.size < dim * 4 || !store.size.is_multiple_of(store_width * 4) || !meta.chunks(ratio + 1).all(|m| in_range(m[0])) {
            return Err(invalid("q4_pool_keys buffers or positions do not fit the batch"));
        }
        let slots = store.size / (store_width * 4);
        if meta.chunks(ratio + 1).any(|m| m[0] >= 0 && m[1..].iter().any(|&s| (s >= 0 && s as usize >= rows) || (s < 0 && (-1 - s) as usize >= slots))) {
            return Err(invalid("q4_pool_keys: a source lies outside the batch or the key store"));
        }
        let (cs, sn) = (self.table(&rope.cos)?, self.table(&rope.sin)?);
        // SAFETY: sizes and sources checked above; the metadata is staged before the call returns.
        check(unsafe {
            fllm_cuda_q4_pool_keys(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(store)?.cast(),
                dev_ptr(norm)?.cast(),
                cs,
                sn,
                meta.as_ptr(),
                to_c(rows, "rows")?,
                to_c(dim, "key width")?,
                to_c(store_width, "store width")?,
                to_c(ratio, "block size")?,
                to_c(half, "rotary width")?,
                c_int::from(rope.neox),
                eps,
            )
        })
    }

    /// The MiMo-V2 attention layers (per-layer KV head counts, sinks, a value width of half the key width) differ from the host reference
    /// on AMD GPUs in decode steps of the tiny test model, with or without the value scale (CUDA and Vulkan agree; prefill agrees), so
    /// they stay on the host there until that is understood. `FLLM_HIP_VALUE_SCALE=1` runs them on the device anyway.
    fn supports_value_scale(&self) -> bool {
        self.cc != 0 || std::env::var_os("FLLM_HIP_VALUE_SCALE").is_some()
    }

    fn clamp(&mut self, x: &mut DeviceBuffer, limit: f32) -> Result<(), BackendError> {
        // SAFETY: the buffer is a whole number of floats.
        check(unsafe { fllm_cuda_clamp(self.raw, dev_ptr(x)?.cast(), x.size / 4, limit) })
    }

    fn supports_delta(&self, s: &DeltaShape) -> bool {
        if !ssm_enabled_on_build() {
            return false;
        }
        let dims = [s.k_heads, s.v_heads, s.k_dim, s.v_dim, s.conv_kernel].map(|n| c_int::try_from(n).unwrap_or(0));
        // SAFETY: plain arithmetic on the arguments.
        unsafe { fllm_cuda_delta_supported(dims[0], dims[1], dims[2], dims[3], dims[4]) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_layer(
        &mut self,
        s: &DeltaShape,
        w: &DeltaWeights<'_>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        qkv: &DeviceBuffer,
        z: &DeviceBuffer,
        beta: &DeviceBuffer,
        alpha: &DeviceBuffer,
        mixed: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_delta(s) {
            return Err(BackendError::UnsupportedOperation("delta_layer for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let (conv_dim, value_dim) = (s.conv_dim(), s.value_dim());
        let state_end = state_offset + s.layer_state_bytes();
        if qkv.size < rows * conv_dim * 4
            || mixed.size < rows * conv_dim * 4
            || z.size < rows * value_dim * 4
            || out.size < rows * value_dim * 4
            || beta.size < rows * s.v_heads * 4
            || alpha.size < rows * s.v_heads * 4
            || w.conv.size < conv_dim * s.conv_kernel * 4
            || w.dt_bias.size < s.v_heads * 4
            || w.decay.size < s.v_heads * 4
            || w.norm.size < s.v_dim * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("DeltaNet buffers smaller than the layer needs"));
        }
        // mirrors DeltaRun in deltanet.cu
        #[repr(C)]
        struct RunC {
            state: u64,
            row0: i32,
            n: i32,
            reset: i32,
            pad: i32,
        }
        let mut list = Vec::with_capacity(runs.len());
        for r in runs {
            list.push(RunC {
                state: dev_ptr(r.state)? as u64,
                row0: to_c(r.first_row, "run start")?,
                n: to_c(r.rows, "run length")?,
                reset: i32::from(r.reset),
                pad: 0,
            });
        }
        let max_n = runs.iter().map(|r| r.rows).max().unwrap_or(0);
        // SAFETY: sizes checked above; `list` outlives the call (the C side copies it before returning).
        check(unsafe {
            fllm_cuda_delta_layer(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(max_n, "run length")?,
                to_c(s.k_heads, "key heads")?,
                to_c(s.v_heads, "value heads")?,
                to_c(s.k_dim, "key width")?,
                to_c(s.v_dim, "value width")?,
                to_c(s.conv_kernel, "convolution kernel")?,
                c_int::from(s.tiled_heads),
                c_int::from(s.sigmoid_gate),
                s.beta_scale,
                s.eps,
                state_offset,
                s.rec_bytes(),
                dev_ptr(qkv)?.cast(),
                dev_ptr(z)?.cast(),
                dev_ptr(beta)?.cast(),
                dev_ptr(alpha)?.cast(),
                dev_ptr(w.conv)?.cast(),
                dev_ptr(w.dt_bias)?.cast(),
                dev_ptr(w.decay)?.cast(),
                dev_ptr(w.norm)?.cast(),
                dev_ptr(mixed)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    fn supports_kda(&self, s: &KdaShape) -> bool {
        let dims = [s.heads, s.head_dim, s.conv_kernel].map(|n| c_int::try_from(n).unwrap_or(0));
        unsafe { fllm_cuda_kda_supported(dims[0], dims[1], dims[2]) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_layer(
        &mut self,
        s: &KdaShape,
        w: &KdaWeights<'_>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        qkv: &DeviceBuffer,
        forget: &DeviceBuffer,
        beta: &DeviceBuffer,
        gate: &DeviceBuffer,
        mixed: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_kda(s) {
            return Err(BackendError::UnsupportedOperation("kda_layer for this shape".into()));
        }
        let rows: usize = runs.iter().map(|r| r.rows).sum();
        if rows == 0 {
            return Ok(());
        }
        let width = s.heads * s.head_dim;
        let conv_dim = s.conv_dim();
        let state_end = state_offset + s.layer_state_bytes();
        if qkv.size < rows * conv_dim * 4
            || mixed.size < rows * conv_dim * 4
            || forget.size < rows * width * 4
            || beta.size < rows * s.heads * 4
            || gate.size < rows * width * 4
            || out.size < rows * width * 4
            || w.conv.size < conv_dim * s.conv_kernel * 4
            || w.dt_bias.size < width * 4
            || w.rate.size < s.heads * 4
            || w.norm.size < s.head_dim * 4
            || runs.iter().any(|r| r.state.size < state_end || r.first_row + r.rows > rows)
        {
            return Err(invalid("KDA buffers smaller than the layer needs"));
        }
        #[repr(C)]
        struct RunC {
            state: u64,
            row0: i32,
            n: i32,
            reset: i32,
            pad: i32,
        }
        let mut list = Vec::with_capacity(runs.len());
        for r in runs {
            list.push(RunC {
                state: dev_ptr(r.state)? as u64,
                row0: to_c(r.first_row, "run start")?,
                n: to_c(r.rows, "run length")?,
                reset: i32::from(r.reset),
                pad: 0,
            });
        }
        let max_n = runs.iter().map(|r| r.rows).max().unwrap_or(0);
        let (bounded, lower_bound) = (i32::from(s.lower_bound.is_some()), s.lower_bound.unwrap_or(0.0));
        check(unsafe {
            fllm_cuda_kda_layer(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(max_n, "run length")?,
                to_c(s.heads, "heads")?,
                to_c(s.head_dim, "head_dim")?,
                to_c(s.conv_kernel, "conv_kernel")?,
                bounded,
                lower_bound,
                s.eps,
                state_offset,
                s.rec_bytes(),
                dev_ptr(qkv)?.cast(),
                dev_ptr(forget)?.cast(),
                dev_ptr(beta)?.cast(),
                dev_ptr(gate)?.cast(),
                dev_ptr(w.conv)?.cast(),
                dev_ptr(w.dt_bias)?.cast(),
                dev_ptr(w.rate)?.cast(),
                dev_ptr(w.norm)?.cast(),
                dev_ptr(mixed)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
        fn supports_copy_columns(&self) -> bool {
        true
    }

    fn copy_columns(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_stride: usize,
        dst_col: usize,
        src: &DeviceBuffer,
        rows: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 || width == 0 {
            return Ok(());
        }
        if dst_col + width > dst_stride || src.size < rows * width * 4 || dst.size < rows * dst_stride * 4 {
            return Err(invalid("copy_columns operands do not fit"));
        }
        check(unsafe {
            fllm_cuda_copy_cols(
                self.raw,
                dev_ptr(dst)?.cast(),
                dev_ptr(src)?.cast(),
                to_c(rows, "rows")?,
                to_c(width, "width")?,
                to_c(dst_stride, "stride")?,
                to_c(dst_col, "column")?,
            )
        })
    }

    fn supports_take_columns(&self) -> bool {
        true
    }

    fn take_columns(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        src_stride: usize,
        src_col: usize,
        rows: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 || width == 0 {
            return Ok(());
        }
        if src_col + width > src_stride || src.size < rows * src_stride * 4 || dst.size < rows * width * 4 {
            return Err(invalid("take_columns operands do not fit"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_take_cols(
                self.raw,
                dev_ptr(dst)?.cast(),
                dev_ptr(src)?.cast(),
                to_c(rows, "rows")?,
                to_c(width, "width")?,
                to_c(src_stride, "stride")?,
                to_c(src_col, "column")?,
            )
        })
    }

    fn supports_rwkv(&self, s: &RwkvShape) -> bool {
        let dims = [s.hidden, s.head_size].map(|n| c_int::try_from(n).unwrap_or(0));
        unsafe { fllm_cuda_rwkv_supported(dims[0], dims[1]) != 0 }
    }

    fn rwkv_shift(
        &mut self,
        hidden: usize,
        runs: &[DeltaRun<'_>],
        shift_offset: usize,
        x: &DeviceBuffer,
        shift: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let rows = runs.iter().map(|r| r.first_row + r.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(());
        }
        if x.size < rows * hidden * 4 || shift.size < rows * hidden * 4 || runs.iter().any(|r| r.state.size < shift_offset + hidden * 4) {
            return Err(invalid("RWKV shift buffers smaller than the layer needs"));
        }
        let list = rwkv_runs(runs)?;
        check(unsafe {
            fllm_cuda_rwkv_shift(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(rows, "rows")?,
                to_c(hidden, "hidden")?,
                shift_offset,
                dev_ptr(x)?.cast(),
                dev_ptr(shift)?.cast(),
            )
        })
    }

    fn rwkv_lerp(
        &mut self,
        hidden: usize,
        x: &DeviceBuffer,
        shift: &DeviceBuffer,
        mix: &DeviceBuffer,
        delta: Option<&DeviceBuffer>,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        let count = (x.size / 4).min(shift.size / 4).min(out.size / 4);
        if count == 0 {
            return Ok(());
        }
        if mix.size < hidden * 4 || delta.is_some_and(|d| d.size < count * 4) {
            return Err(invalid("RWKV interpolation buffers smaller than the layer needs"));
        }
        let delta_ptr = match delta {
            Some(d) => dev_ptr(d)?.cast::<f32>().cast_const(),
            None => std::ptr::null(),
        };
        check(unsafe {
            fllm_cuda_rwkv_lerp(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(shift)?.cast(),
                dev_ptr(mix)?.cast(),
                delta_ptr,
                dev_ptr(out)?.cast(),
                count,
                to_c(hidden, "hidden")?,
            )
        })
    }

    fn rwkv_act(&mut self, x: &mut DeviceBuffer, gate: Option<&DeviceBuffer>, mode: i32) -> Result<(), BackendError> {
        let count = x.size / 4;
        if count == 0 {
            return Ok(());
        }
        if gate.is_some_and(|g| g.size < x.size) || (mode == 4 && gate.is_none()) || !(0..=5).contains(&mode) {
            return Err(invalid("RWKV activation operands do not fit"));
        }
        let gate_ptr = match gate {
            Some(g) => dev_ptr(g)?.cast::<f32>().cast_const(),
            None => std::ptr::null(),
        };
        check(unsafe { fllm_cuda_rwkv_act(self.raw, dev_ptr(x)?.cast(), gate_ptr, count, mode) })
    }

    fn rwkv7_wkv(
        &mut self,
        s: &RwkvShape,
        w: &RwkvWeights<'_>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        inputs: &Rwkv7Inputs<'_>,
        v_first: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_rwkv(s) {
            return Err(BackendError::UnsupportedOperation("rwkv7_wkv for this shape".into()));
        }
        let rows = runs.iter().map(|r| r.first_row + r.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(());
        }
        let (k_a, r_k) = (w.k_a.ok_or_else(|| invalid("rwkv7_wkv needs k_a"))?, w.r_k.ok_or_else(|| invalid("rwkv7_wkv needs r_k"))?);
        let need = rows * s.hidden * 4;
        let mut inputs_all = vec![inputs.r, inputs.k, inputs.v, inputs.w, inputs.a, inputs.gate];
        inputs_all.extend(inputs.v_res);
        if inputs_all.iter().any(|b| b.size < need)
            || v_first.size < need
            || out.size < need
            || [w.norm_weight, w.norm_bias, w.k_k, k_a, r_k].iter().any(|b| b.size < s.hidden * 4)
            || runs.iter().any(|r| r.state.size < state_offset + s.rec_bytes())
        {
            return Err(invalid("RWKV-7 buffers smaller than the layer needs"));
        }
        let list = rwkv_runs(runs)?;
        let v_res_ptr = match inputs.v_res {
            Some(b) => dev_ptr(b)?.cast::<f32>().cast_const(),
            None => std::ptr::null(),
        };
        check(unsafe {
            fllm_cuda_rwkv7(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.heads(), "heads")?,
                to_c(s.head_size, "head_size")?,
                to_c(s.hidden, "hidden")?,
                s.group_eps,
                state_offset,
                dev_ptr(inputs.r)?.cast(),
                dev_ptr(inputs.k)?.cast(),
                dev_ptr(inputs.v)?.cast(),
                dev_ptr(inputs.w)?.cast(),
                dev_ptr(inputs.a)?.cast(),
                v_res_ptr,
                dev_ptr(inputs.gate)?.cast(),
                dev_ptr(w.norm_weight)?.cast(),
                dev_ptr(w.norm_bias)?.cast(),
                dev_ptr(w.k_k)?.cast(),
                dev_ptr(k_a)?.cast(),
                dev_ptr(r_k)?.cast(),
                dev_ptr(v_first)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    fn rwkv6_wkv(
        &mut self,
        s: &RwkvShape,
        w: &RwkvWeights<'_>,
        runs: &[DeltaRun<'_>],
        state_offset: usize,
        r: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        decay: &DeviceBuffer,
        gate: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), BackendError> {
        if !self.supports_rwkv(s) {
            return Err(BackendError::UnsupportedOperation("rwkv6_wkv for this shape".into()));
        }
        let rows = runs.iter().map(|r| r.first_row + r.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(());
        }
        let need = rows * s.hidden * 4;
        if [r, k, v, decay, gate].iter().any(|b| b.size < need)
            || out.size < need
            || [w.norm_weight, w.norm_bias, w.k_k].iter().any(|b| b.size < s.hidden * 4)
            || runs.iter().any(|r| r.state.size < state_offset + s.rec_bytes())
        {
            return Err(invalid("RWKV-6 buffers smaller than the layer needs"));
        }
        let list = rwkv_runs(runs)?;
        check(unsafe {
            fllm_cuda_rwkv6(
                self.raw,
                list.as_ptr().cast(),
                to_c(list.len(), "runs")?,
                to_c(s.heads(), "heads")?,
                to_c(s.head_size, "head_size")?,
                to_c(s.hidden, "hidden")?,
                s.group_eps,
                state_offset,
                dev_ptr(r)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(decay)?.cast(),
                dev_ptr(gate)?.cast(),
                dev_ptr(w.norm_weight)?.cast(),
                dev_ptr(w.norm_bias)?.cast(),
                dev_ptr(w.k_k)?.cast(),
                dev_ptr(out)?.cast(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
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
        check(unsafe {
            fllm_cuda_attn_encoder(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(out)?.cast(),
                cu_seqlens.as_ptr(),
                to_c(batch_size, "batch_size")?,
                to_c(total_tokens, "total_tokens")?,
                to_c(heads, "heads")?,
                to_c(kv_heads, "kv_heads")?,
                to_c(head_dim, "head_dim")?,
                scale,
                window.map_or(0, |w| w as c_int),
                global_tokens.map_or(std::ptr::null(), |g| g.as_ptr()),
                global_tokens.map_or(0, |g| g.len() as c_int),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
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
        check(unsafe {
            fllm_cuda_attn_encoder_causal(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(out)?.cast(),
                to_c(seq_len, "seq_len")?,
                to_c(heads, "heads")?,
                to_c(kv_heads, "kv_heads")?,
                to_c(head_dim, "head_dim")?,
                scale,
                valid_mask.map_or(std::ptr::null(), |m| m.as_ptr()),
                c_int::from(valid_mask.is_some()),
            )
        })
    }

    fn adaln_modulate(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_adaln_modulate(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(scale)?.cast(),
                to_c(rows, "rows")?,
                to_c(dim, "dim")?,
            )
        })
    }

    fn supports_block_fusions(&self) -> bool {
        !self.act.is_narrow()
    }

    fn norm_then(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: Option<&DeviceBuffer>,
        then: NormThen<'_>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<bool, BackendError> {
        if self.act.is_narrow() {
            return Ok(false);
        }
        let (a, b, gate_mode) = match then {
            NormThen::Modulate { scale, shift } => (scale, shift, 0),
            NormThen::TanhGate(gate) => (gate, None, 1),
            NormThen::PlainGate(gate) => (gate, None, 2),
        };
        let short = |v: Option<&DeviceBuffer>| v.is_some_and(|v| v.size < dim * 4);
        if x.size < rows * dim * 4 || out.size < rows * dim * 4 || short(weight) || short(Some(a)) || short(b) {
            return Err(invalid("norm_then buffer smaller than rows x dim / dim"));
        }
        let vector = |v: Option<&DeviceBuffer>| v.map_or(Ok(std::ptr::null()), |v| dev_ptr(v).map(|p| p as *const f32));
        // SAFETY: sizes checked above.
        let rc = unsafe {
            fllm_cuda_norm_then(
                self.raw,
                dev_ptr(x)?.cast(),
                vector(weight)?,
                vector(Some(a))?,
                vector(b)?,
                dev_ptr(out)?.cast(),
                to_c(rows, "rows")?,
                to_c(dim, "dim")?,
                eps,
                c_int::from(weight.is_none()),
                gate_mode,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc).map(|()| true)
    }

    fn norm_rope(
        &mut self,
        out: (&mut DeviceBuffer, &mut DeviceBuffer),
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        norms: (&DeviceBuffer, &DeviceBuffer),
        positions: &[usize],
        params: &RopeParams,
        eps: f32,
    ) -> Result<bool, BackendError> {
        if self.act.is_narrow() || params.neox || params.rope_dim != params.dim || params.heads != params.kv_heads || positions.is_empty() {
            return Ok(false);
        }
        params.validate(positions, q.size, k.size)?;
        if out.0.size < q.size || out.1.size < k.size || norms.0.size < params.dim * 4 || norms.1.size < params.dim * 4 {
            return Err(invalid("norm_rope buffer smaller than its input / the head width"));
        }
        let cos = self.table(&params.cos)?;
        let sin = self.table(&params.sin)?;
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        // SAFETY: `validate` checked table coverage and the sizes of q and k, the others are checked above.
        let rc = unsafe {
            fllm_cuda_norm_rope(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(norms.0)?.cast(),
                dev_ptr(norms.1)?.cast(),
                dev_ptr(out.0)?.cast(),
                dev_ptr(out.1)?.cast(),
                pos.as_ptr(),
                to_c(positions.len(), "rows")?,
                cos,
                sin,
                to_c(params.heads, "heads")?,
                to_c(params.dim, "head width")?,
                eps,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc).map(|()| true)
    }

    fn concat_gelu(
        &mut self,
        out: &mut DeviceBuffer,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        rows: usize,
        a_dim: usize,
        b_dim: usize,
    ) -> Result<bool, BackendError> {
        if self.act.is_narrow() {
            return Ok(false);
        }
        if a.size < rows * a_dim * 4 || b.size < rows * b_dim * 4 || out.size < rows * (a_dim + b_dim) * 4 {
            return Err(invalid("concat_gelu buffer smaller than its rows"));
        }
        // SAFETY: sizes checked above.
        let rc = unsafe {
            fllm_cuda_concat_gelu(
                self.raw,
                dev_ptr(a)?.cast(),
                dev_ptr(b)?.cast(),
                dev_ptr(out)?.cast(),
                to_c(rows, "rows")?,
                to_c(a_dim, "width")?,
                to_c(b_dim, "width")?,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc).map(|()| true)
    }

    fn tanh_gate_residual(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_tanh_gate_residual(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(branch)?.cast(),
                dev_ptr(gate)?.cast(),
                to_c(rows, "rows")?,
                to_c(dim, "dim")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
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
        check(unsafe {
            fllm_cuda_conv2d_nchw(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(weight)?.cast(),
                dev_ptr(bias)?.cast(),
                to_c(c_in, "c_in")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(c_out, "c_out")?,
                to_c(kh, "kh")?,
                to_c(kw, "kw")?,
                to_c(pad, "pad")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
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
        check(unsafe {
            fllm_cuda_group_norm_nchw(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(weight)?.cast(),
                dev_ptr(bias)?.cast(),
                to_c(c, "c")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(num_groups, "num_groups")?,
                eps,
                0,
            )
        })
    }

    fn group_norm_silu_nchw(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        shape: (usize, usize, usize),
        num_groups: usize,
        eps: f32,
    ) -> Result<bool, BackendError> {
        let (c, h, w) = shape;
        if self.act.is_narrow() {
            return Ok(false);
        }
        if x.size < c * h * w * 4 || out.size < c * h * w * 4 || weight.size < c * 4 || bias.size < c * 4 {
            return Err(invalid("group_norm_silu_nchw buffer smaller than the picture / its channels"));
        }
        // SAFETY: sizes checked above.
        check(unsafe {
            fllm_cuda_group_norm_nchw(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(weight)?.cast(),
                dev_ptr(bias)?.cast(),
                to_c(c, "c")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(num_groups, "num_groups")?,
                eps,
                1,
            )
        })
        .map(|()| true)
    }

    fn upsample_nearest_2x(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_upsample_nearest_2x(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                to_c(c, "c")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
            )
        })
    }

    fn copy_range(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_off: usize,
        src: &DeviceBuffer,
        src_off: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        if src_off.checked_add(len).is_none_or(|e| e > src.size)
            || dst_off.checked_add(len).is_none_or(|e| e > dst.size)
        {
            return Err(invalid("copy_range out of bounds"));
        }
        check(unsafe {
            fllm_cuda_copy_range(
                self.raw,
                dev_ptr(dst)?.cast(),
                dst_off,
                dev_ptr(src)?.cast(),
                src_off,
                len,
            )
        })
    }

    fn transpose_2d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_transpose_2d(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                to_c(rows, "rows")?,
                to_c(cols, "cols")?,
            )
        })
    }

    fn relative_l1(&mut self, a: &DeviceBuffer, b: &DeviceBuffer, elems: usize) -> Result<f32, BackendError> {
        if a.size / 4 < elems || b.size / 4 < elems {
            return Err(invalid("relative_l1 buffer smaller than elems"));
        }
        let mut out = 0.0f32;
        // SAFETY: sizes checked above; the call waits for the result.
        check(unsafe { fllm_cuda_relative_l1(self.raw, dev_ptr(a)?.cast(), dev_ptr(b)?.cast(), elems, &mut out) })?;
        Ok(out)
    }

    fn row_add_broadcast(
        &mut self,
        x: &mut DeviceBuffer,
        bias: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_row_add_broadcast(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(bias)?.cast(),
                to_c(rows, "rows")?,
                to_c(dim, "dim")?,
            )
        })
    }

    fn row_gate_residual(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_row_gate_residual(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(branch)?.cast(),
                dev_ptr(gate)?.cast(),
                to_c(rows, "rows")?,
                to_c(dim, "dim")?,
            )
        })
    }

    fn quick_gelu(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_quick_gelu(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                x.size / 4,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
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
        check(unsafe {
            fllm_cuda_attn_bias(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                dev_ptr(bias)?.cast(),
                to_c(seq_len, "seq_len")?,
                to_c(heads, "heads")?,
                to_c(kv_heads, "kv_heads")?,
                to_c(head_dim, "head_dim")?,
                scale,
            )
        })
    }

    fn wan_rope_3d(
        &mut self,
        x: &mut DeviceBuffer,
        cos_t: &DeviceBuffer,
        sin_t: &DeviceBuffer,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_rope_3d(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(cos_t)?.cast(),
                dev_ptr(sin_t)?.cast(),
                to_c(tokens, "tokens")?,
                to_c(heads, "heads")?,
                to_c(head_dim, "head_dim")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_attn_cross(
        &mut self,
        out: &mut DeviceBuffer,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        q_len: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_attn_cross(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(q)?.cast(),
                dev_ptr(k)?.cast(),
                dev_ptr(v)?.cast(),
                to_c(q_len, "q_len")?,
                to_c(kv_len, "kv_len")?,
                to_c(heads, "heads")?,
                to_c(kv_heads, "kv_heads")?,
                to_c(head_dim, "head_dim")?,
                scale,
            )
        })
    }

    fn wan_rms_norm_channel(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        channels: usize,
        spatial: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_rms_norm_channel(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(gamma)?.cast(),
                to_c(channels, "channels")?,
                to_c(spatial, "spatial")?,
                eps,
            )
        })
    }

    fn wan_modulate_token(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        scale: &DeviceBuffer,
        shift: &DeviceBuffer,
        count: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_modulate_token(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(scale)?.cast(),
                dev_ptr(shift)?.cast(),
                count,
            )
        })
    }

    fn wan_gate_residual_token(
        &mut self,
        x: &mut DeviceBuffer,
        branch: &DeviceBuffer,
        gate: &DeviceBuffer,
        count: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_gate_residual_token(
                self.raw,
                dev_ptr(x)?.cast(),
                dev_ptr(branch)?.cast(),
                dev_ptr(gate)?.cast(),
                count,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_conv2d_s2_pad0101(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: Option<&DeviceBuffer>,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
    ) -> Result<(), BackendError> {
        let bias_ptr = match bias {
            Some(b) => dev_ptr(b)?.cast(),
            None => std::ptr::null(),
        };
        check(unsafe {
            fllm_cuda_wan_conv2d_s2_pad0101(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(weight)?.cast(),
                bias_ptr,
                to_c(c_in, "c_in")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(c_out, "c_out")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_s2_pad1(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_conv2d_s2_pad1(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                dev_ptr(weight)?.cast(),
                dev_ptr(bias)?.cast(),
                to_c(c_in, "c_in")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(c_out, "c_out")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_dup_up_3d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        in_c: usize,
        out_c: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
        df: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_dup_up_3d(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                to_c(in_c, "in_c")?,
                to_c(out_c, "out_c")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(ft, "ft")?,
                to_c(fs, "fs")?,
                to_c(df, "df")?,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn wan_avg_down_3d(
        &mut self,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        in_c: usize,
        out_c: usize,
        t: usize,
        h: usize,
        w: usize,
        ft: usize,
        fs: usize,
    ) -> Result<(), BackendError> {
        check(unsafe {
            fllm_cuda_wan_avg_down_3d(
                self.raw,
                dev_ptr(out)?.cast(),
                dev_ptr(x)?.cast(),
                to_c(in_c, "in_c")?,
                to_c(out_c, "out_c")?,
                to_c(t, "t")?,
                to_c(h, "h")?,
                to_c(w, "w")?,
                to_c(ft, "ft")?,
                to_c(fs, "fs")?,
            )
        })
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
        // the blocks of a step are the same for all its layers: they are walked for the first attention call only
        let key = [block_tables.as_ptr() as usize, block_tables.len(), lengths.as_ptr() as usize, lengths.len()];
        let walked = self.step_open && self.blocks_checked == Some(key);
        params.validate_blocks(kv, block_tables, lengths, layer_idx, !walked)?;
        if self.step_open {
            self.blocks_checked = Some(key);
        }
        let (dk, dv, heads) = (params.head_dim, params.value_dim, params.num_heads);
        let rows = lengths.len();
        if rows == 0 {
            return Ok(());
        }
        if q.size < rows * heads * dk * 4 || out.size < rows * heads * dv * 4 {
            return Err(invalid("attention q/out smaller than rows x heads x dim"));
        }
        if self.act.is_narrow() && matches!(kv.kv_kind, 1 | 2) && dk <= MAX_ATTENTION_DIM && dv <= MAX_ATTENTION_DIM {
            // the decode kernel and FlashInfer read and write the narrow arrays (the entry point widens around the kernels that only take FP32)
            let slots = kv.slots();
            let (kk, kvv) = (kv.kv_heads * dk, kv.kv_heads * dv);
            let sinks = match &params.sinks {
                Some(s) => self.table(s)?,
                None => std::ptr::null(),
            };
            let alibi = match &params.alibi_slopes {
                Some(s) => self.table(s)?,
                None => std::ptr::null(),
            };
            // SAFETY: `validate_blocks` checked the block tables, lengths and parameters against the cache; the pool pointers address the requested layer.
            return check(unsafe {
                fllm_cuda_na_attention(
                    self.raw,
                    self.act.code(),
                    dev_ptr(q)?.cast(),
                    dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                    dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                    dev_ptr(out)?.cast(),
                    block_tables.as_ptr(),
                    block_tables.len(),
                    lengths.as_ptr(),
                    to_c(rows, "rows")?,
                    sinks,
                    alibi,
                    to_c(heads, "heads")?,
                    to_c(params.num_kv_heads, "kv heads")?,
                    to_c(dk, "key width")?,
                    to_c(dv, "value width")?,
                    to_c(params.stride, "block table stride")?,
                    to_c(params.block_size, "block size")?,
                    kv.kv_kind,
                    to_c(kv_quant_group(dk), "key group")?,
                    to_c(kv_quant_group(dv), "value group")?,
                    to_c((slots * kk).div_ceil(2), "key scale base")?,
                    to_c((slots * kvv).div_ceil(2), "value scale base")?,
                    params.scale,
                    params.softcap.unwrap_or(0.0),
                    params.window.map_or(0, |w| w.min(c_int::MAX as usize) as c_int),
                    params.chunk.map_or(0, |c| c.min(c_int::MAX as usize) as c_int),
                )
            });
        }
        if self.act.is_narrow() {
            // the attention kernels read FP32 queries and write FP32: widen q, narrow the result
            let (qn, on) = (rows * heads * dk, rows * heads * dv);
            let qf = self.wide_slot(0, qn * 4)?;
            let mut of = self.wide_slot(1, on * 4)?;
            self.widen_into(&qf, q, qn)?;
            self.bridge(|s| s.attention_paged(&mut of, &qf, kv, block_tables, lengths, layer_idx, params))?;
            return self.narrow_into(out, &of, on);
        }
        if dk > MAX_ATTENTION_DIM || dv > MAX_ATTENTION_DIM {
            crate::backend::fallback_checked(
                "attention_paged",
                &format!("head width {dk}/{dv} exceeds the CUDA kernel's {MAX_ATTENTION_DIM}; the whole KV pool is copied every call"),
            )?;
            let cq = self.copy_to_host(q)?;
            let host_kv = DeviceKvCache {
                key_pool: self.copy_to_host(&kv.key_pool)?,
                value_pool: self.copy_to_host(&kv.value_pool)?,
                ..kv.clone()
            };
            let mut co = self.cpu.allocate_buffer(out.size)?;
            self.cpu_stream.attention_paged(&mut co, &cq, &host_kv, block_tables, lengths, layer_idx, params)?;
            return self.copy_from_host(&co, out);
        }
        let slots = kv.slots();
        let (kk, kvv) = (kv.kv_heads * dk, kv.kv_heads * dv);
        let sinks = match &params.sinks {
            Some(s) => self.table(s)?,
            None => std::ptr::null(),
        };
        let alibi = match &params.alibi_slopes {
            Some(s) => self.table(s)?,
            None => std::ptr::null(),
        };
        if !matches!(kv.kv_kind, 1 | 2) {
            let (key_layout, value_layout) = kv.layouts();
            let (kd, vd) = (KvDesc::new(&key_layout), KvDesc::new(&value_layout));
            // SAFETY: as below; the descriptors live across the call and describe the pools of this cache.
            return check(unsafe {
                fllm_cuda_kvq_attention(
                    self.raw,
                    dev_ptr(q)?.cast(),
                    dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                    dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                    dev_ptr(out)?.cast(),
                    block_tables.as_ptr(),
                    block_tables.len(),
                    lengths.as_ptr(),
                    to_c(rows, "rows")?,
                    sinks,
                    alibi,
                    to_c(heads, "heads")?,
                    to_c(params.num_kv_heads, "kv heads")?,
                    to_c(dk, "key width")?,
                    to_c(dv, "value width")?,
                    to_c(params.stride, "block table stride")?,
                    to_c(params.block_size, "block size")?,
                    &kd,
                    &vd,
                    params.scale,
                    params.softcap.unwrap_or(0.0),
                    params.window.map_or(0, |w| w.min(c_int::MAX as usize) as c_int),
                    params.chunk.map_or(0, |c| c.min(c_int::MAX as usize) as c_int),
                )
            });
        }
        // SAFETY: `validate` checked the block tables, lengths and parameters against the cache;
        // pool pointers address the requested layer inside the allocations.
        check(unsafe {
            fllm_cuda_attention(
                self.raw,
                dev_ptr(q)?.cast(),
                dev_ptr(&kv.key_pool)?.add(kv.layer_key_offset(layer_idx) * 2).cast(),
                dev_ptr(&kv.value_pool)?.add(kv.layer_value_offset(layer_idx) * 2).cast(),
                dev_ptr(out)?.cast(),
                block_tables.as_ptr(),
                block_tables.len(),
                lengths.as_ptr(),
                to_c(rows, "rows")?,
                sinks,
                alibi,
                to_c(heads, "heads")?,
                to_c(params.num_kv_heads, "kv heads")?,
                to_c(dk, "key width")?,
                to_c(dv, "value width")?,
                to_c(params.stride, "block table stride")?,
                to_c(params.block_size, "block size")?,
                kv.kv_kind,
                to_c(kv_quant_group(dk), "key group")?,
                to_c(kv_quant_group(dv), "value group")?,
                to_c((slots * kk).div_ceil(2), "key scale base")?,
                to_c((slots * kvv).div_ceil(2), "value scale base")?,
                params.scale,
                params.softcap.unwrap_or(0.0),
                params.window.map_or(0, |w| w.min(c_int::MAX as usize) as c_int),
                params.chunk.map_or(0, |c| c.min(c_int::MAX as usize) as c_int),
            )
        })
    }

    fn kv_cache_write(&mut self, kv: &DeviceKvCache, layer_idx: usize, slots: &[usize], k: &DeviceBuffer, v: &DeviceBuffer) -> Result<(), BackendError> {
        validate_kv_write(kv, layer_idx, slots, k.size, v.size)?;
        if slots.is_empty() {
            return Ok(());
        }
        if self.act.is_narrow() {
            if kv.kv_kind == 1 {
                let ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
                let rows = to_c(slots.len(), "rows")?;
                for (src, pool, start, width) in [(k, &kv.key_pool, kv.layer_key_offset(layer_idx), kv.layer_head_dim(layer_idx)), (v, &kv.value_pool, kv.layer_value_offset(layer_idx), kv.layer_value_dim(layer_idx))] {
                    // SAFETY: `validate_kv_write` checked sources and slot ranges.
                    check(unsafe {
                        fllm_cuda_na_kv_write(
                            self.raw,
                            self.act.code(),
                            dev_ptr(src)?.cast(),
                            dev_ptr(pool)?.add(start * 2).cast(),
                            ids.as_ptr(),
                            rows,
                            to_c(kv.kv_heads * width, "kv width")?,
                        )
                    })?;
                }
                return Ok(());
            }
            // other cache formats: their writers read FP32
            let (kn, vn) = (slots.len() * kv.kv_heads * kv.head_dim, slots.len() * kv.kv_heads * kv.value_dim);
            let kf = self.wide_slot(0, kn * 4)?;
            let vf = self.wide_slot(1, vn * 4)?;
            self.widen_into(&kf, k, kn)?;
            self.widen_into(&vf, v, vn)?;
            return self.bridge(|s| s.kv_cache_write(kv, layer_idx, slots, &kf, &vf));
        }
        let ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let total = kv.slots();
        let rows = to_c(slots.len(), "rows")?;
        let kh = kv.layer_kv_heads(layer_idx);
        let kd = kv.layer_head_dim(layer_idx);
        let vd = kv.layer_value_dim(layer_idx);
        let (fmt_k, fmt_v) = kv.formats();
        let key_layout = crate::kv_format::KvLayout::new(fmt_k, kv.slots(), kh, kd);
        let value_layout = crate::kv_format::KvLayout::new(fmt_v, kv.slots(), kh, vd);
        for (src, pool, offset, width, layout) in [
            (k, &kv.key_pool, kv.layer_key_offset(layer_idx), kd, key_layout),
            (v, &kv.value_pool, kv.layer_value_offset(layer_idx), vd, value_layout),
        ] {
            let kvw = kh * width;
            if !layout.fmt.is_legacy() {
                let desc = KvDesc::new(&layout);
                // SAFETY: `validate_kv_write` checked sources and slot ranges; the descriptor matches the pool.
                check(unsafe {
                    fllm_cuda_kvq_write(
                        self.raw,
                        dev_ptr(src)?.cast(),
                        dev_ptr(pool)?.add(offset * 2).cast(),
                        ids.as_ptr(),
                        rows,
                        &desc,
                    )
                })?;
                continue;
            }
            // SAFETY: `validate_kv_write` checked sources and slot ranges.
            check(unsafe {
                fllm_cuda_kv_write(
                    self.raw,
                    dev_ptr(src)?.cast(),
                    dev_ptr(pool)?.add(offset * 2).cast(),
                    ids.as_ptr(),
                    rows,
                    to_c(kvw, "kv width")?,
                    layout.fmt.code(),
                    to_c(kv_quant_group(width), "kv group")?,
                    to_c((total * kvw).div_ceil(2), "scale base")?,
                )
            })?;
        }
        Ok(())
    }

    fn moe_route(&mut self, weights_out: &mut DeviceBuffer, indices_out: &mut DeviceBuffer, router_logits: &DeviceBuffer, num_experts: usize, top_k: usize) -> Result<(), BackendError> {
        if moe::moe_enabled() && self.cc >= 75 && num_experts > 0 && top_k > 0 && top_k <= num_experts && router_logits.size >= num_experts * 4 {
            // softmax, best `top_k`, renormalised: the semantics of the CPU reference
            let rows = router_logits.size / (num_experts * 4);
            if rows * top_k * 4 <= indices_out.size && rows * top_k * 4 <= weights_out.size {
                return moe::route_ex(self.raw, router_logits, None, indices_out, weights_out, rows, num_experts, top_k, &MoeRoute::softmax(true, 1.0));
            }
        }
        crate::backend::fallback_checked("moe_route", "device routing is off (FLLM_CUDA_MOE=0), not available for this shape or GPU")?;
        let cl = self.copy_to_host(router_logits)?;
        let mut cw = self.cpu.allocate_buffer(weights_out.size)?;
        let mut ci = self.cpu.allocate_buffer(indices_out.size)?;
        self.cpu_stream.moe_route(&mut cw, &mut ci, &cl, num_experts, top_k)?;
        self.copy_from_host(&cw, weights_out)?;
        self.copy_from_host(&ci, indices_out)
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
        if self.expert_gemm_device(out, x, expert_weights, expert_indices, expert_weights_buf, top_k)? {
            return Ok(());
        }
        crate::backend::fallback_checked("moe_expert_gemm", "no grouped kernel for this weight type or GPU (or FLLM_CUDA_MOE=0)?; expert weights are copied every call")?;
        let cx = self.copy_to_host(x)?;
        let cidx = self.copy_to_host(expert_indices)?;
        let cwts = self.copy_to_host(expert_weights_buf)?;
        let experts = expert_weights.iter().map(|w| self.weight_to_host(w)).collect::<Result<Vec<_>, _>>()?;
        let mut co = self.cpu.allocate_buffer(out.size)?;
        self.cpu_stream.moe_expert_gemm(&mut co, &cx, &experts, &cidx, &cwts, top_k)?;
        self.copy_from_host(&co, out)
    }

    fn sampling_logits(&mut self, token_ids_out: &mut [u32], logits: &DeviceBuffer, params: &SamplingParams) -> Result<(), BackendError> {
        crate::backend::fallback_checked("sampling_logits", "no CUDA sampling kernel yet")?;
        let cl = self.copy_to_host(logits)?;
        self.cpu_stream.sampling_logits(token_ids_out, &cl, params)
    }
}

/// IEEE half bits of `v` (round to nearest even), used to expand weights on GPUs without FP4 support.
fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let man = x & 0x007f_ffff;
    if ((x >> 23) & 0xff) == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x0fff + ((m >> 13) & 1)) >> 13) as u16;
    }
    let half = ((exp as u32) << 10) | (man >> 13);
    let rounded = half + (((man & 0x1fff) + 0x0fff + ((man >> 13) & 1)) >> 13);
    sign | rounded as u16
}

/// GGUF NVFP4 rows are `[4 scales + 32 nibble bytes]` per 64 values (inside a 16-value sub-block byte j holds element j
/// in the low and element j + 8 in the high nibble). The device layout is the one of CUTLASS block-scaled GEMMs, so the
/// same weights serve the small-batch kernel in `nvfp4.cu` and the CUTLASS GEMM for prompts:
/// `[rows x cols / 2 bytes: element 2i in the low nibble of byte i]`, padded to 256 bytes, then the UE4M3 scales in the
/// swizzled atom layout (`nvfp4_scale_index`), `ceil(rows / 128) * cols / 64 * 512` bytes. `rows` and `cols` must be
/// multiples of 16 and 256. The scales are followed (at the next multiple of 256) by the 16-byte trailer of `nvfp4_trailer`.
fn nvfp4_device_layout(raw: &[u8], rows: usize, cols: usize, (weight_scale, input_scale): (f32, f32)) -> Vec<u8> {
    use rayon::prelude::*;
    let blocks = cols / 64;
    let row_bytes = blocks * 36;
    let nibble_bytes = rows * cols / 2;
    let scale_offset = nibble_bytes.div_ceil(256) * 256;
    let scales_end = scale_offset + rows.div_ceil(128) * blocks * 512;
    let trailer_offset = scales_end.div_ceil(256) * 256;
    let mut out = vec![0u8; trailer_offset + NVFP4_TRAILER_BYTES];
    let (nibbles, rest) = out.split_at_mut(scale_offset);
    let scales = &mut rest[..scales_end - scale_offset];
    nibbles[..nibble_bytes].par_chunks_mut(cols / 2).enumerate().for_each(|(r, dst)| {
        for b in 0..blocks {
            let block = &raw[r * row_bytes + b * 36..][..36];
            for sub in 0..4 {
                for j in 0..8 {
                    let byte = block[4 + sub * 8 + j];
                    for (e, nib) in [(sub * 16 + j, byte & 15), (sub * 16 + j + 8, byte >> 4)] {
                        dst[b * 32 + e / 2] |= nib << (4 * (e % 2));
                    }
                }
            }
        }
    });
    for r in 0..rows {
        for b in 0..blocks {
            for i in 0..4 {
                scales[nvfp4_scale_index(r, b * 4 + i, blocks)] = raw[r * row_bytes + b * 36 + i];
            }
        }
    }
    out[trailer_offset..].copy_from_slice(&nvfp4_trailer(weight_scale, input_scale));
    out
}

/// Bytes behind the swizzled scales of a device NVFP4 weight (at the next multiple of 256): four little-endian floats
/// `{gs, alpha, weight_scale_2, valid}` that the kernels read through device pointers (`Nvfp4Trailer` in nvfp4_quant.cuh):
/// `gs = 1 / input_scale` multiplies the activations before their FP4 quantization (ModelOpt / vLLM `input_global_scale`) and
/// `alpha = weight_scale_2 * input_scale` is the factor of the GEMM result. A checkpoint without `input_scale` (0) gets `gs = 1`,
/// `alpha = weight_scale_2`, which is what fLLM computed before the activation factor existed.
const NVFP4_TRAILER_BYTES: usize = 16;

fn nvfp4_trailer(weight_scale: f32, input_scale: f32) -> [u8; NVFP4_TRAILER_BYTES] {
    let (gs, alpha, valid) = if input_scale.is_finite() && input_scale > 0.0 {
        (1.0 / input_scale, weight_scale * input_scale, 1.0)
    } else {
        (1.0, weight_scale, 0.0)
    };
    let mut out = [0u8; NVFP4_TRAILER_BYTES];
    for (i, v) in [gs, alpha, weight_scale, valid].into_iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Offset of the scale of 16-value block `kb` of row `n` in the swizzled layout (CUTLASS `Sm1xxBlkScaledConfig`): atoms of
/// 128 rows x 4 blocks (512 bytes), atom columns consecutive along K, atom rows `blocks_per_row / 4` atoms apart; inside an
/// atom row `n` sits at `(n % 32) * 16 + (n / 32 % 4) * 4`, the four blocks are adjacent.
fn nvfp4_scale_index(n: usize, kb: usize, blocks_per_row: usize) -> usize {
    (n / 128) * blocks_per_row * 512 + (kb / 4) * 512 + (n % 32) * 16 + (n / 32 % 4) * 4 + kb % 4
}

static TOTAL_REPACK_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn total_repack_ms() -> f64 {
    TOTAL_REPACK_US.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0
}

/// Size of [`q4_k_marlin_device_layout`]: 4 bits per weight, an FP16 scale and an FP16 minimum per 32 weights.
fn q4k_marlin_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 8 * 5
}

fn q4_k_marlin_device_layout(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let t_repack_start = std::time::Instant::now();

    let blocks_per_row = cols / 256;
    let k_tiles = cols / 16;
    let n_tiles = rows / 64;

    let w_bytes = cols * rows / 2;
    let s_bytes = cols * rows / 16;
    let m_bytes = cols * rows / 16;
    let total_bytes = w_bytes + s_bytes + m_bytes;

    let mut out = vec![0u8; total_bytes];

    // 1 & 2. Extract and directly write transposed scales & mins using sequential row access
    let (_, sm_out) = out.split_at_mut(w_bytes);
    let (scales_out, mins_out) = sm_out.split_at_mut(s_bytes);

    let row_bytes = blocks_per_row * 144;
    let s_ptr = scales_out.as_mut_ptr() as usize;
    let m_ptr = mins_out.as_mut_ptr() as usize;

    raw.par_chunks_exact(row_bytes)
        .enumerate()
        .for_each(|(r, row_raw)| {
            let c64 = r / 64;
            let rem = r % 64;
            let i = rem / 8;
            let j = rem % 8;
            let base_in_kg = c64 * 64 + j * 8 + i;
            let s_dst = s_ptr as *mut u16;
            let m_dst = m_ptr as *mut u16;

            for b in 0..blocks_per_row {
                let blk_offset = b * 144;
                let d_bits = u16::from_le_bytes([row_raw[blk_offset], row_raw[blk_offset + 1]]);
                let dmin_bits = u16::from_le_bytes([row_raw[blk_offset + 2], row_raw[blk_offset + 3]]);
                let d = half::f16::from_bits(d_bits).to_f32();
                let dmin = half::f16::from_bits(dmin_bits).to_f32();
                let scales = &row_raw[blk_offset + 4..blk_offset + 16];

                for g in 0..8 {
                    let (sc, mn) = if g < 4 {
                        (scales[g] & 63, scales[g + 4] & 63)
                    } else {
                        (
                            (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4),
                            (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4),
                        )
                    };
                    let s_val = f32_to_f16_bits(d * sc as f32);
                    let m_val = f32_to_f16_bits(-(dmin * mn as f32));

                    let kg = b * 8 + g;
                    let dst_idx = kg * rows + base_in_kg;
                    unsafe {
                        *s_dst.add(dst_idx) = s_val;
                        *m_dst.add(dst_idx) = m_val;
                    }
                }
            }
        });

    // 3. Repack weights into 16x64 tiles with precomputed block offsets
    let w_u32 = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u32, k_tiles * n_tiles * 128)
    };

    const TC_OFFSETS: [usize; 4] = [0, 1, 8, 9];
    const PACK_IDX: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

    w_u32.par_chunks_exact_mut(n_tiles * 128)
        .enumerate()
        .for_each(|(kt, k_slice)| {
            let cur_k = kt * 16;

            let mut precomp = [(0usize, false); 16];
            for tc_idx in 0..4 {
                let tc_row = tc_idx * 2;
                for i in 0..4 {
                    let r = cur_k + tc_row + TC_OFFSETS[i];
                    let blk = r / 256;
                    let elem = r % 256;
                    let group = elem / 32;
                    let j = elem % 32;
                    let offset = blk * 144 + 16 + (group / 2) * 32 + j;
                    let is_hi = !group.is_multiple_of(2);
                    precomp[tc_idx * 4 + i] = (offset, is_hi);
                }
            }

            for nt in 0..n_tiles {
                let tile = &mut k_slice[nt * 128..(nt + 1) * 128];
                let cur_n_base = nt * 64;

                for warp_id in 0..4 {
                    let warp_n = cur_n_base + warp_id * 16;
                    for th_id in 0..32 {
                        let tc_col = th_id / 4;
                        let tc_idx = th_id % 4;
                        let cur_n = warp_n + tc_col;

                        let row_off_0 = cur_n * row_bytes;
                        let row_off_8 = (cur_n + 8) * row_bytes;

                        let p_base = tc_idx * 4;
                        let mut vals = [0u8; 8];
                        for i in 0..4 {
                            let (off, is_hi) = precomp[p_base + i];
                            let b0 = raw[row_off_0 + off];
                            let b8 = raw[row_off_8 + off];
                            vals[i] = if is_hi { b0 >> 4 } else { b0 & 0x0f };
                            vals[4 + i] = if is_hi { b8 >> 4 } else { b8 & 0x0f };
                        }

                        let mut res = 0u32;
                        for i in 0..8 {
                            res |= ((vals[PACK_IDX[i]] & 0x0f) as u32) << (4 * i);
                        }

                        tile[th_id * 4 + warp_id] = res;
                    }
                }
            }
        });

    TOTAL_REPACK_US.fetch_add(t_repack_start.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

/// GGUF Q8_0 blocks are `[f16 scale, 32 x i8]` (34 bytes, only 2-byte aligned). For widths that are a multiple
/// of 256 the device stores each row as `[scales: blocks * 2][quants: blocks * 32]` (same size) so every
/// quant vector starts on a 16-byte boundary.
fn q8_0_device_layout(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let blocks = cols / 32;
    let padded = padded_blocks(cols);
    let (row_bytes, out_row) = (blocks * 34, padded * 34);
    let mut out = vec![0u8; rows * out_row];
    if blocks == 0 {
        return out;
    }
    out.par_chunks_mut(out_row).zip(raw.par_chunks(row_bytes)).for_each(|(dst, src)| {
        for b in 0..blocks {
            dst[b * 2..b * 2 + 2].copy_from_slice(&src[b * 34..b * 34 + 2]);
            dst[padded * 2 + b * 32..padded * 2 + (b + 1) * 32].copy_from_slice(&src[b * 34 + 2..(b + 1) * 34]);
        }
    });
    out
}

/// The GGUF blocks back out of `q8_0_device_layout`.
fn q8_0_from_device_layout(dev: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let blocks = cols / 32;
    let padded = padded_blocks(cols);
    let (row_bytes, in_row) = (blocks * 34, padded * 34);
    let mut out = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let src = &dev[r * in_row..(r + 1) * in_row];
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks {
            dst[b * 34..b * 34 + 2].copy_from_slice(&src[b * 2..b * 2 + 2]);
            dst[b * 34 + 2..(b + 1) * 34].copy_from_slice(&src[padded * 2 + b * 32..padded * 2 + (b + 1) * 32]);
        }
    }
    out
}

/// The GGUF blocks back out of `legacy_device_layout`.
fn legacy_from_device_layout(dev: &[u8], rows: usize, cols: usize, kind: u32) -> Vec<u8> {
    let affine = matches!(kind, 3 | 7);
    let five = matches!(kind, 6 | 7);
    let blocks = cols / 32;
    let padded = padded_blocks(cols);
    let block_bytes = 2 + if affine { 2 } else { 0 } + if five { 4 } else { 0 } + 16;
    let (row_bytes, in_row) = (blocks * block_bytes, padded * block_bytes);
    let m_off = padded * 2;
    let qh_off = padded * 2 * if affine { 2 } else { 1 };
    let qs_off = qh_off + if five { padded * 4 } else { 0 };
    let mut out = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let src = &dev[r * in_row..(r + 1) * in_row];
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks {
            let blk = &mut dst[b * block_bytes..(b + 1) * block_bytes];
            blk[..2].copy_from_slice(&src[b * 2..b * 2 + 2]);
            let mut at = 2;
            if affine {
                blk[at..at + 2].copy_from_slice(&src[m_off + b * 2..m_off + b * 2 + 2]);
                at += 2;
            }
            if five {
                blk[at..at + 4].copy_from_slice(&src[qh_off + b * 4..qh_off + b * 4 + 4]);
                at += 4;
            }
            blk[at..at + 16].copy_from_slice(&src[qs_off + b * 16..qs_off + b * 16 + 16]);
        }
    }
    out
}

/// 32-value blocks per row in the device layouts: the width rounded up to a multiple of 256 (zero blocks), so every
/// array of a row starts on a 16-byte boundary (`pad256` in `common.cuh`).
fn padded_blocks(cols: usize) -> usize {
    cols.div_ceil(256) * 8
}

/// Q4_0 / Q4_1 / Q5_0 / Q5_1 blocks (`d [m] [qh] qs`, 18-24 bytes) are stored per row as separate arrays
/// `[d][m][qh][qs]` (same size) so every array starts on a 16-byte boundary; see `qgemm_leg.cu`.
fn legacy_device_layout(raw: &[u8], rows: usize, cols: usize, kind: u32) -> Vec<u8> {
    let affine = matches!(kind, 3 | 7);
    let five = matches!(kind, 6 | 7);
    let blocks = cols / 32;
    let padded = padded_blocks(cols);
    let block_bytes = 2 + if affine { 2 } else { 0 } + if five { 4 } else { 0 } + 16;
    let (row_bytes, out_row) = (blocks * block_bytes, padded * block_bytes);
    let m_off = padded * 2;
    let qh_off = padded * 2 * if affine { 2 } else { 1 };
    let qs_off = qh_off + if five { padded * 4 } else { 0 };
    let mut out = vec![0u8; rows * out_row];
    for r in 0..rows {
        let src = &raw[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut out[r * out_row..(r + 1) * out_row];
        for b in 0..blocks {
            let blk = &src[b * block_bytes..(b + 1) * block_bytes];
            dst[b * 2..b * 2 + 2].copy_from_slice(&blk[..2]);
            let mut at = 2;
            if affine {
                dst[m_off + b * 2..m_off + b * 2 + 2].copy_from_slice(&blk[at..at + 2]);
                at += 2;
            }
            if five {
                dst[qh_off + b * 4..qh_off + b * 4 + 4].copy_from_slice(&blk[at..at + 4]);
                at += 4;
            }
            dst[qs_off + b * 16..qs_off + b * 16 + 16].copy_from_slice(&blk[at..at + 16]);
        }
    }
    out
}

/// IQ4_XS super-blocks (`d: f16, scales_h: u16, scales_l: [u8; 4], qs: [u8; 128]`, 256 values) rewritten as eight
/// IQ4_NL blocks (`d: f16, qs: [u8; 16]`) each: the 6-bit sub-block scales are folded into the fp16 block scale.
fn iq4_xs_to_nl(raw: &[u8], superblocks: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(superblocks * 8 * 18);
    for sb in raw.as_chunks::<136>().0.iter().take(superblocks) {
        let d = crate::quant_iq::f16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        let scales_h = u16::from_le_bytes([sb[2], sb[3]]);
        for ib in 0..8 {
            let lo = (sb[4 + ib / 2] >> (4 * (ib % 2))) & 0xf;
            let hi = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (lo | (hi << 4)) as i32 - 32;
            out.extend_from_slice(&f32_to_f16_bits(d * ls as f32).to_le_bytes());
            out.extend_from_slice(&sb[8 + 16 * ib..8 + 16 * ib + 16]);
        }
    }
    out
}

static EXACT_MATH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MARLIN_Q4K_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Switch between the exact FP32 kernels and the fast ones (tensor cores, integer dot products) at run time.
pub fn set_exact_math(on: bool) {
    EXACT_MATH.store(on, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: plain setter of a process-wide flag.
    unsafe { fllm_cuda_set_exact(c_int::from(on)) };
}

pub fn is_exact_math() -> bool {
    // FLLM_CUDA_EXACT is also read by the CUDA library itself: both sides must agree, or a dual-layout Q4_K weight is sent to a
    // kernel that the library refuses in exact mode
    EXACT_MATH.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("FLLM_CUDA_EXACT").is_some()
}

/// The switches of the prefill host-work reductions and kernel fusions (docs/performance-notes.md). The environment variables give the start
/// values; `set_prefill_switch` overrides them at run time (selftest-gpu compares the variants on one device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillSwitch {
    /// `FLLM_PREFILL_STEP_CACHE`
    StepCache = 0,
    /// `FLLM_FUSE_PREFILL_ADD_NORM`
    FuseAddNorm = 1,
    /// `FLLM_FUSE_PREFILL_NORM_F16`
    FuseNormF16 = 2,
    /// `FLLM_FUSE_PREFILL_ATTN_F16`
    FuseAttnF16 = 3,
    /// `FLLM_MARLIN_PREFILL_CFG` (0: vllm, 1: fllm)
    MarlinCfg = 4,
    /// `FLLM_CHUNKED_SCAN` (0: the recurrent layers always run their prompts through the serial kernels, 1: the faster form is measured per layer shape, 2: the
    /// chunk-parallel scan for every run of 64 rows and more)
    ChunkedScan = 5,
}

pub fn prefill_switch(which: PrefillSwitch) -> i32 {
    // SAFETY: plain getter of a process-wide flag.
    unsafe { fllm_cuda_get_opt(which as c_int) }
}

pub fn set_prefill_switch(which: PrefillSwitch, value: i32) {
    // SAFETY: plain setter of a process-wide flag.
    unsafe { fllm_cuda_set_opt(which as c_int, value) };
}

pub fn set_marlin_q4k_enabled(enabled: bool) {
    MARLIN_Q4K_ENABLED.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub fn is_marlin_q4k_enabled() -> bool {
    if std::env::var_os("FLLM_CUDA_NO_MARLIN_Q4K").is_some() || std::env::var_os("FLLM_CUDA_NO_MARLIN").is_some() {
        return false;
    }
    MARLIN_Q4K_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

fn marlin_q4k_min_batch(cc: u32) -> usize {
    static MINB: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *MINB.get_or_init(|| {
        std::env::var("FLLM_CUDA_MARLIN_Q4K_MINB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.max(1))
    });
    env.unwrap_or(if cc < 80 { 49 } else { 16 })
}

/// MXFP4 blocks `[e8m0 scale][16 bytes: element j low, element j + 16 high nibble]` as IQ4_NL-style blocks
/// `[f16 d][16 bytes]` with d = 2^(e - 128) (the kernels' grid holds twice the E2M1 values).
fn mxfp4_to_nl(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 17 * 18);
    for block in raw.as_chunks::<17>().0 {
        let d = 2f32.powi(i32::from(block[0]) - 128);
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        out.extend_from_slice(&block[1..]);
    }
    out
}

/// Mirrors SsmRun in mamba2.cu / mamba1.cu.
#[repr(C)]
struct SsmRunC {
    state: u64,
    row0: i32,
    n: i32,
    reset: i32,
    pad: i32,
}

fn ssm_runs(runs: &[DeltaRun<'_>]) -> Result<Vec<SsmRunC>, BackendError> {
    runs.iter()
        .map(|r| {
            Ok(SsmRunC {
                state: dev_ptr(r.state)? as u64,
                row0: to_c(r.first_row, "run start")?,
                n: to_c(r.rows, "run length")?,
                reset: i32::from(r.reset),
                pad: 0,
            })
        })
        .collect()
}

/// Whether the SSM / DeltaNet / Mamba-1/2 / ShortConv device paths are enabled on HIP/ROCm given `FLLM_HIP_SSM` and `FLLM_HIP_NO_SSM`.
/// On by default on HIP since the kernels passed `selftest-gpu` and the tiny-model texts on a gfx1153 GPU; `FLLM_HIP_SSM=0` or `FLLM_HIP_NO_SSM=1` turns them off (`FLLM_HIP_NO_SSM=1` wins).
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn hip_ssm_enabled_for_env(hip_ssm: Option<&str>, hip_no_ssm: Option<&str>) -> bool {
    if hip_no_ssm.is_some_and(|v| v.starts_with('1')) {
        return false;
    }
    hip_ssm.is_none_or(|v| !v.starts_with('0'))
}

#[inline]
fn ssm_enabled_on_build() -> bool {
    #[cfg(feature = "hip")]
    {
        let ssm = std::env::var("FLLM_HIP_SSM").ok();
        let no_ssm = std::env::var("FLLM_HIP_NO_SSM").ok();
        if !hip_ssm_enabled_for_env(ssm.as_deref(), no_ssm.as_deref()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod nvfp4_layout_tests {
    use super::*;

    /// Nibble of element `k` of row `r` in the GGUF block layout (inside a 16-value sub-block byte j holds element j in the
    /// low and element j + 8 in the high nibble).
    fn gguf_element(raw: &[u8], row_bytes: usize, r: usize, k: usize) -> u8 {
        let block = &raw[r * row_bytes + (k / 64) * 36..][..36];
        let (sub, i) = ((k % 64) / 16, k % 16);
        let byte = block[4 + sub * 8 + i % 8];
        if i < 8 { byte & 15 } else { byte >> 4 }
    }

    #[test]
    fn nvfp4_device_layout_is_natural_order_with_swizzled_scales() {
        let (rows, cols) = (160, 512);
        let blocks = cols / 64;
        let row_bytes = blocks * 36;
        let raw: Vec<u8> = (0..rows * row_bytes).map(|i: usize| (i.wrapping_mul(2_654_435_761) >> 7) as u8).collect();
        let out = nvfp4_device_layout(&raw, rows, cols, (0.5, 0.25));
        let scale_offset = (rows * cols / 2).div_ceil(256) * 256;
        let scales_end = scale_offset + rows.div_ceil(128) * blocks * 512;
        let trailer = scales_end.div_ceil(256) * 256;
        assert_eq!(out.len(), trailer + NVFP4_TRAILER_BYTES);
        let floats: Vec<f32> = out[trailer..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(floats, [4.0, 0.125, 0.5, 1.0]);
        let none: Vec<f32> = nvfp4_trailer(0.5, 0.0).as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(none, [1.0, 0.5, 0.5, 0.0]);
        for r in 0..rows {
            for k in 0..cols {
                let nibble = (out[r * cols / 2 + k / 2] >> (4 * (k % 2))) & 15;
                assert_eq!(nibble, gguf_element(&raw, row_bytes, r, k), "row {r} element {k}");
            }
        }
        let mut seen = std::collections::HashSet::new();
        for r in 0..rows {
            for kb in 0..cols / 16 {
                let at = nvfp4_scale_index(r, kb, blocks);
                assert!(seen.insert(at), "scale of row {r} block {kb} collides");
                assert_eq!(out[scale_offset + at], raw[r * row_bytes + (kb / 4) * 36 + kb % 4], "scale of row {r} block {kb}");
            }
        }
    }

    #[test]
    fn hip_ssm_is_on_by_default_and_controlled_by_env_switches() {
        assert!(hip_ssm_enabled_for_env(None, None));
        assert!(!hip_ssm_enabled_for_env(Some("0"), None));
        assert!(hip_ssm_enabled_for_env(Some("1"), None));
        assert!(!hip_ssm_enabled_for_env(Some("1"), Some("1")));
        assert!(!hip_ssm_enabled_for_env(None, Some("1")));
    }
}

#[cfg(test)]
mod cuda_expert_conversion_tests {
    use super::*;

    fn facts(cc: u32) -> CudaExpertFacts {
        CudaExpertFacts { cc, rocm: false, fp4: false, bf16_act: false, marlin_q4k: true, marlin_q8: true, exact: false, bf16_as_f16: true }
    }

    fn bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(37).wrapping_add(11) >> 3) as u8).collect()
    }

    fn converted(r: Result<ExpertHostPart, BackendError>) -> CudaExpertHostPart {
        match r.unwrap() {
            ExpertHostPart::Converted(c) => *c,
            ExpertHostPart::NeedsRepack => panic!("host part refused (needs a repack)"),
        }
    }

    fn file_len(kind: QuantType, rows: usize, cols: usize) -> usize {
        let (block, width) = (kind.block_size(), kind.block_bytes());
        rows * (cols / block) * width
    }

    #[test]
    fn slot_bytes_are_exact_for_fp8_and_amd_takes_no_mlx_weights() {
        for (rows, cols) in [(1024usize, 2048usize), (256, 512), (128, 128), (100, 256), (16, 64)] {
            let mut raw = bytes(rows * cols);
            raw.extend((0..rows).flat_map(|_| half::f16::from_f32(0.5).to_le_bytes()));
            for cc in [70u32, 75, 80, 89] {
                let f = facts(cc);
                match cuda_expert_host_part(&f, "fp8m", &raw, QuantType::Fp8Marlin, rows, cols, None, 1.0, 0.0).unwrap() {
                    ExpertHostPart::Converted(c) => {
                        assert_eq!(cuda_expert_device_bytes(&f, QuantType::Fp8Marlin, rows, cols), Some(c.bytes.len() as u64), "FP8M {rows}x{cols} cc{cc}")
                    }
                    ExpertHostPart::NeedsRepack => assert_eq!(cuda_expert_device_bytes(&f, QuantType::Fp8Marlin, rows, cols), None),
                }
                let (id, block) = crate::cpu_fp8::fp8m_as_fp8b(&raw, rows, cols).unwrap();
                let kind = QuantType::from_gguf_type_id(id);
                let c = converted(cuda_expert_host_part(&f, "fp8b", &block, kind, rows, cols, None, 1.0, 0.0));
                assert_eq!(cuda_expert_device_bytes(&f, kind, rows, cols), Some(c.bytes.len() as u64), "FP8B {rows}x{cols} cc{cc}");
            }
        }
        let amd = CudaExpertFacts { rocm: true, ..facts(0) };
        for (rows, cols, kind) in [(256usize, 512usize, QuantType::Q5_K), (16, 64, QuantType::F32)] {
            let mut raw = bytes(rows * cols);
            raw.extend((0..rows).flat_map(|_| half::f16::from_f32(0.5).to_le_bytes()));
            let c = converted(cuda_expert_host_part(&amd, "fp8m", &raw, QuantType::Fp8Marlin, rows, cols, None, 1.0, 0.0));
            assert_eq!((c.quant_type, cuda_expert_device_bytes(&amd, QuantType::Fp8Marlin, rows, cols)), (kind, Some(c.bytes.len() as u64)));
        }
        for kind in QuantType::mlx_affine_common() {
            let raw = bytes(file_len(kind, 256, 512));
            assert!(cuda_expert_host_part(&amd, "mlx", &raw, kind, 256, 512, None, 1.0, 0.0).is_err(), "{kind:?}");
            assert_eq!(cuda_expert_device_bytes(&amd, kind, 256, 512), None, "{kind:?}");
        }
    }

    /// For every format and shape: the slot size function (`cuda_expert_device_bytes`, also the
    /// `device_weight_bytes` maximum) is at least the converted size from the host part, or the
    /// host part refuses the format (then the planner must refuse it too, which the `None`
    /// comparison asserts). This is the proof that a slot can never be too small.
    #[test]
    fn slot_bytes_cover_the_converted_size_for_every_format() {
        let shapes = [(16usize, 256usize), (64, 512), (128, 256), (256, 512), (33, 768)];
        let kinds = [
            QuantType::F32,
            QuantType::F16,
            QuantType::BF16,
            QuantType::Q4_0,
            QuantType::Q4_1,
            QuantType::Q5_0,
            QuantType::Q5_1,
            QuantType::Q8_0,
            QuantType::Q2_K,
            QuantType::Q3_K,
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
            QuantType::IQ4_NL,
            QuantType::IQ4_XS,
            QuantType::Mxfp4,
            QuantType::NvFp4,
            QuantType::Q2_0,
            QuantType::Tq1_0,
            QuantType::Tq2_0,
        ];
        for cc in [70u32, 75, 80, 89, 100] {
            for &kind in &kinds {
                for &(rows, cols) in &shapes {
                    if kind.block_size() == 0 || !cols.is_multiple_of(kind.block_size()) {
                        continue;
                    }
                    let raw = bytes(file_len(kind, rows, cols));
                    let part = cuda_expert_host_part(&facts(cc), "probe", &raw, kind, rows, cols, None, 1.0, 0.0);
                    let estimate = cuda_expert_device_bytes(&facts(cc), kind, rows, cols);
                    let part = part.map(|host| match host { ExpertHostPart::Converted(c) => Some(c), ExpertHostPart::NeedsRepack => None });
                    match (part, estimate) {
                        (Ok(Some(part)), Some(estimate)) => {
                            assert!(
                                (part.bytes.len() as u64) <= estimate,
                                "{kind:?} {rows}x{cols} cc{cc}: converted {} bytes exceed the slot estimate {estimate}",
                                part.bytes.len()
                            );
                            assert!(
                                estimate >= file_len(kind, rows, cols) as u64,
                                "{kind:?} {rows}x{cols} cc{cc}: slot estimate {estimate} below the file size"
                            );
                        }
                        (Ok(None), None) => {}
                        (Err(_), None) => {}
                        (Ok(Some(part)), None) => panic!("{kind:?} {rows}x{cols} cc{cc}: converts to {} bytes but the slot estimate refuses it", part.bytes.len()),
                        (Ok(None), Some(estimate)) => panic!("{kind:?} {rows}x{cols} cc{cc}: refused for a repack but the slot estimate is {estimate}"),
                        (Err(e), Some(estimate)) => panic!("{kind:?} {rows}x{cols} cc{cc}: refused ({e}) but the slot estimate is {estimate}"),
                    }
                }
            }
        }
    }

    /// Experts of ordinary models have sizes that are multiples of 128. Before the common host part, `upload_expert_weight` kept Q8_0 and
    /// Q8Z experts as raw blocks for the grouped kernels, whatever the shape.
    #[test]
    fn q8_experts_of_real_shapes_stay_raw() {
        for cc in [75u32, 80, 89] {
            for (rows, cols) in [(1024usize, 2048usize), (2048, 1024), (768, 2048)] {
                let raw = bytes(file_len(QuantType::Q8_0, rows, cols));
                let part = converted(cuda_expert_host_part(&facts(cc), "q8", &raw, QuantType::Q8_0, rows, cols, None, 1.0, 0.0));
                assert_eq!((part.quant_type, part.bytes == q8_0_device_layout(&raw, rows, cols)), (QuantType::Q8_0, true));
            }
        }
    }

    /// The Marlin-shadow formats are refused by the host part (a promotion cannot run their
    /// repack kernel), and the slot estimate refuses them with them. Q8_0 and non-permuted Q8Z
    /// experts are NOT refused: the old expert path kept their raw blocks for every shape.
    #[test]
    fn marlin_shadow_formats_are_refused_for_promotions() {
        // Q4ZP and NVFP4 are refused (the old code never stored their raw blocks for experts).
        for kind in [QuantType::Q4ZP128, QuantType::NvFp4] {
            let raw = bytes(file_len(kind, 256, 512));
            match cuda_expert_host_part(&facts(80), "probe", &raw, kind, 256, 512, None, 1.0, 0.0).unwrap() {
                ExpertHostPart::NeedsRepack => {}
                other => panic!("{kind:?} must refuse for a repack, got {other:?}"),
            }
            assert_eq!(cuda_expert_device_bytes(&facts(80), kind, 256, 512), None, "{kind:?}");
        }
        // FP8M Marlin on sm_80 (no W8A8): refused.
        let raw = bytes(256 * 256 + 256 * 2);
        match cuda_expert_host_part(&facts(80), "probe", &raw, QuantType::Fp8Marlin, 256, 256, None, 1.0, 0.0)
            .unwrap()
        {
            ExpertHostPart::NeedsRepack => {}
            other => panic!("FP8M on sm_80 must refuse for a repack, got {other:?}"),
        }
        assert_eq!(cuda_expert_device_bytes(&facts(80), QuantType::Fp8Marlin, 256, 256), None);
        // FP8M W8A8 on sm_89: raw bytes plus the FP32 scale table as extra.
        let part = converted(cuda_expert_host_part(&facts(89), "probe", &raw, QuantType::Fp8Marlin, 256, 256, None, 1.0, 0.0));
        assert_eq!(part.bytes, raw);
        assert_eq!(part.extra.as_ref().unwrap().len(), 256 * 4);
    }

    /// Pins the device type and bytes the OLD expert upload (54f3650 `upload_expert_weight` +
    /// `upload_weight`) produced, branch by branch, for real shapes at cc 70/75/80/89 and ROCm.
    /// Compared against: BF16-as-F16 in `upload_weight`; FP8B via `hopper_fp8::upload_fp8_block`;
    /// FP8M W8A8/block/F32 in `upload_weight`; Q8_0 raw via `upload_q8_0_raw`; Q8Z raw arm of
    /// `upload_expert_weight`; Q4Z grouped arm of `upload_expert_weight` (Q4ZP refused);
    /// NVFP4 refused (tensor scale in `upload_weight_scaled`); MLX planes; IQ4_NL/IQ4_XS/MXFP4
    /// legacy layouts; EXL packed; NATIVE_KINDS raw with Q6_K padding, legacy kinds 2/3/6/7,
    /// Q8_0 device layout and the Q4_K host dual; terminal Q5_K requantize / F32 expansion.
    #[test]
    fn old_expert_upload_is_pinned_for_every_format() {
        let shapes = [(256usize, 512usize), (128, 256), (1024, 2048)];
        let pin = |kind: QuantType, rows: usize, cols: usize, f: &CudaExpertFacts, expect: &Expect| {
            let raw = bytes(file_len(kind, rows, cols));
            let got = cuda_expert_host_part(f, "pin", &raw, kind, rows, cols, None, 1.0, 0.0).unwrap();
            match (got, expect) {
                (ExpertHostPart::NeedsRepack, Expect::Repack) => {}
                (ExpertHostPart::Converted(c), Expect::Converted(dt, make)) => {
                    assert_eq!(c.quant_type, *dt, "{kind:?} {rows}x{cols} cc{} rocm={}", f.cc, f.rocm);
                    assert_eq!(c.bytes, make(&raw, rows, cols), "{kind:?} {rows}x{cols} bytes");
                }
                (g, e) => panic!("{kind:?} {rows}x{cols} cc{} rocm={}: got {g:?}, expected {e:?}", f.cc, f.rocm),
            }
        };
        #[derive(Debug)]
        enum Expect {
            Repack,
            Converted(QuantType, fn(&[u8], usize, usize) -> Vec<u8>),
        }
        let raw_of = |b: &[u8], _: usize, _: usize| b.to_vec();
        fn bf16_as_f16(b: &[u8], _: usize, _: usize) -> Vec<u8> {
            super::super::bf16_bytes_as_f16(b)
        }
        fn q6k_padded(b: &[u8], rows: usize, cols: usize) -> Vec<u8> {
            let blocks = rows * (cols / 256);
            let mut out = vec![0u8; blocks * 224];
            for i in 0..blocks {
                out[i * 224..i * 224 + 210].copy_from_slice(&b[i * 210..(i + 1) * 210]);
            }
            out
        }
        for cc in [70u32, 75, 80, 89] {
            let f = &facts(cc);
            for &(rows, cols) in &shapes {
                // BF16 (upload_weight BF16 branch): F16 below sm_80, BF16 at/above.
                {
                    let expect = if cc < 80 {
                        &Expect::Converted(QuantType::F16, bf16_as_f16)
                    } else {
                        &Expect::Converted(QuantType::BF16, raw_of)
                    };
                    pin(QuantType::BF16, rows, cols, f, expect);
                }
                // F16, F32: raw (NATIVE_KINDS / default).
                pin(QuantType::F16, rows, cols, f, &Expect::Converted(QuantType::F16, raw_of));
                pin(QuantType::F32, rows, cols, f, &Expect::Converted(QuantType::F32, raw_of));
                // Q8_0 expert: upload_q8_0_raw for every shape (never the Marlin branch).
                pin(QuantType::Q8_0, rows, cols, f, &Expect::Converted(QuantType::Q8_0, q8_0_device_layout));
                // Q6_K: 210 -> 224 padding in the NATIVE_KINDS arm.
                pin(QuantType::Q6_K, rows, cols, f, &Expect::Converted(QuantType::Q6_K, q6k_padded));
                // Q5_K: native raw. Q2_K/Q3_K/IQ3_S: no decoder -> Q5_K requantize at cols%256==0.
                pin(QuantType::Q5_K, rows, cols, f, &Expect::Converted(QuantType::Q5_K, raw_of));
                // NVFP4: refused (tensor scale).
                pin(QuantType::NvFp4, rows, cols, f, &Expect::Repack);
                // Q4ZP128: refused (permuted Q4ZP needs the repack; grouped_kind 0x8000_0010..=12
                // covers the non-permuted Q4Z32/64/128 only, while 0x8000_0018..=1A are Q8Z32/64/128).
                pin(QuantType::Q4ZP128, rows, cols, f, &Expect::Repack);
            }
        }
        // ROCm facts: Q8_0 falls to the default native arm (device layout), BF16 stays BF16.
        let rocm = &CudaExpertFacts { rocm: true, ..facts(75) };
        for &(rows, cols) in &shapes {
            pin(QuantType::BF16, rows, cols, rocm, &Expect::Converted(QuantType::BF16, raw_of));
            pin(QuantType::Q8_0, rows, cols, rocm, &Expect::Converted(QuantType::Q8_0, q8_0_device_layout));
        }
        // Q6_K padding and legacy layouts, checked byte-for-byte.
        for &(rows, cols) in &shapes {
            let f = facts(80);
            let raw = bytes(file_len(QuantType::Q6_K, rows, cols));
            let c = converted(cuda_expert_host_part(&f, "pin", &raw, QuantType::Q6_K, rows, cols, None, 1.0, 0.0));
            assert_eq!(c.bytes.len(), rows * (cols / 256) * 224);
            for kind in [QuantType::Q4_0, QuantType::Q4_1, QuantType::Q5_0, QuantType::Q5_1] {
                let raw = bytes(file_len(kind, rows, cols));
                let c = converted(cuda_expert_host_part(&f, "pin", &raw, kind, rows, cols, None, 1.0, 0.0));
                assert_eq!(c.quant_type, kind);
                assert_eq!(c.bytes, legacy_device_layout(&raw, rows, cols, kind.to_gguf_type_id()), "{kind:?}");
            }
        }
    }

    /// The packing of Q4Z experts on the host against the loops of the two packing kernels in `cuda/moe_marlin.cu`, written
    /// out one thread after the other: the kernels that read this layout were built for that order.
    #[test]
    fn the_host_packs_q4z_experts_like_the_kernels_of_the_card() {
        for group in [32usize, 64, 128] {
            for (rows, cols) in [(64usize, 128usize), (64, 384), (128, 256), (192, 128), (256, 512), (1408, 384)] {
                let block = group / 2 + 3;
                let (row_bytes, groups) = (cols / group * block, cols / group);
                let mut seed = 0x9E37_79B9u32 ^ (rows * cols + group) as u32;
                let raw: Vec<u8> = (0..rows * row_bytes)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        (seed >> 24) as u8
                    })
                    .collect();
                let nib = |row: usize, k: usize| {
                    let b = raw[row * row_bytes + k / group * block + (k % group) / 2];
                    u32::from(if k % 2 == 1 { b >> 4 } else { b & 15 })
                };
                let mut want = vec![0u8; q4z_marlin_bytes_host(rows, cols, group)];
                let s_off = rows * cols / 2;
                let z_off = s_off + (groups * rows * 2).div_ceil(256) * 256;
                let n_tiles = rows / 64;
                for nt in 0..n_tiles {
                    for kt in 0..cols / 16 {
                        for lane in 0..32 {
                            let k0 = kt * 16 + (lane & 3) * 2;
                            for w in 0..4 {
                                let c = nt * 64 + w * 16 + (lane >> 2);
                                let places = [(c, k0), (c, k0 + 8), (c + 8, k0), (c + 8, k0 + 8), (c, k0 + 1), (c, k0 + 9), (c + 8, k0 + 1), (c + 8, k0 + 9)];
                                let word = places.iter().enumerate().fold(0u32, |v, (n, (row, k))| v | nib(*row, *k) << (4 * n));
                                let at = ((kt * n_tiles + nt) * 32 + lane) * 16 + w * 4;
                                want[at..at + 4].copy_from_slice(&word.to_le_bytes());
                            }
                        }
                    }
                    for g in 0..groups {
                        for idx in 0..64 {
                            let from = (nt * 64 + (idx >> 3) + 8 * (idx & 7)) * row_bytes + g * block + group / 2;
                            let at = s_off + (g * rows + nt * 64 + idx) * 2;
                            want[at..at + 2].copy_from_slice(&raw[from..from + 2]);
                        }
                        for idx in 0..8 {
                            let word = [0usize, 2, 4, 6, 1, 3, 5, 7].iter().enumerate().fold(0u32, |v, (i, inter)| {
                                v | u32::from(raw[(nt * 64 + idx + 8 * inter) * row_bytes + g * block + group / 2 + 2] & 15) << (4 * i)
                            });
                            let at = z_off + (g * (rows / 8) + nt * 8 + idx) * 4;
                            want[at..at + 4].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
                let got = q4z_marlin_pack_host(&raw, rows, cols, group);
                assert_eq!(got.len(), want.len());
                let differ = got.iter().zip(&want).position(|(a, b)| a != b);
                assert_eq!(differ, None, "group {group}, {rows} x {cols}: scales begin at {s_off}, zero points at {z_off}");
            }
        }
    }

    /// A slot must hold exactly what a first upload stores, for every format, shape and compute
    /// capability. The arena upload (`upload_expert_projection`) and the host conversion the
    /// promotion stages (`cuda_expert_host_part`) are compared in-process: the arena slice the
    /// upload builds (stride, length, type, packed bytes) against the conversion result, and
    /// the slot estimate (`cuda_expert_device_bytes`) against both. Where the arena would pack
    /// by a device kernel the host cannot mirror, the conversion must refuse and the estimate
    /// must be `None`, so the layer is left unslotted at load.
    #[test]
    fn a_slot_holds_what_a_first_upload_stores() {
        fn arena_expect(cc: u32, rocm: bool, kind: QuantType, rows: usize, cols: usize, raw: &[u8]) -> Option<(QuantType, Vec<u8>)> {
            // Mirrors the layout rules of `upload_expert_projection`: grouped formats only.
            let grouped = !rocm && cc >= 75 && moe::grouped_supported(cc, kind, cols, 16);
            if !grouped {
                return None;
            }
            let kid = kind.to_gguf_type_id();
            if let Some((group, is_q8z)) = kind.q4z_group().filter(|_| !kind.is_q4zp()).map(|g| (g, false)).or_else(|| kind.q8z_group().filter(|_| !kind.is_q8zp()).map(|g| (g, true))) {
                if is_q8z {
                    let raw_len = rows * (cols / group) * (group + 3);
                    if raw.len() != raw_len {
                        return None;
                    }
                    let stride = raw_len.max(1).div_ceil(256) * 256;
                    let mut padded = vec![0u8; stride];
                    padded[..raw_len].copy_from_slice(raw);
                    return Some((kind, padded));
                }
                let use_marlin = rows.is_multiple_of(64) && cols.is_multiple_of(128) && cols.is_multiple_of(group) && matches!(group, 32 | 64 | 128) && !marlin_q4z_disabled();
                if use_marlin {
                    let mut packed = q4z_marlin_pack_host(raw, rows, cols, group);
                    packed.resize(packed.len().max(1).div_ceil(256) * 256, 0);
                    let mq = match group {
                        32 => QuantType::Other(0x8000_0110),
                        64 => QuantType::Other(0x8000_0111),
                        _ => QuantType::Other(0x8000_0112),
                    };
                    return Some((mq, packed));
                }
                let raw_len = rows * (cols / group) * (group / 2 + 3);
                let stride = raw_len.max(1).div_ceil(256) * 256;
                let mut padded = vec![0u8; stride];
                padded[..raw_len].copy_from_slice(raw);
                return Some((kind, padded));
            }
            if matches!(kid, 0 | 1 | 2 | 3 | 6 | 7 | 8 | 10..=14 | 16..=22 | 29 | 30 | 39 | 42) && !(kid == 30 && cc < 80) {
                let (block, width) = (kind.block_size(), kind.block_bytes());
                if !cols.is_multiple_of(block) {
                    return None;
                }
                let raw_len = rows * (cols / block) * width;
                if raw.len() != raw_len {
                    return None;
                }
                let dev: Vec<u8> = if kid == 14 {
                    let blocks = raw_len / 210;
                    let mut padded = vec![0u8; blocks * 224];
                    for b in 0..blocks {
                        padded[b * 224..b * 224 + 210].copy_from_slice(&raw[b * 210..(b + 1) * 210]);
                    }
                    padded
                } else if kid == 8 {
                    q8_0_device_layout(raw, rows, cols)
                } else if matches!(kid, 2 | 3 | 6 | 7) {
                    legacy_device_layout(raw, rows, cols, kid)
                } else if kid == 20 {
                    legacy_device_layout(raw, rows, cols, 2)
                } else if kid == 39 {
                    legacy_device_layout(&mxfp4_to_nl(raw), rows, cols, 2)
                } else {
                    raw.to_vec()
                };
                let stride = dev.len().max(1).div_ceil(256) * 256;
                let mut padded = vec![0u8; stride];
                padded[..dev.len()].copy_from_slice(&dev);
                return Some((kind, padded));
            }
            None
        }
        let mut kinds: Vec<QuantType> = vec![
            QuantType::F32, QuantType::F16, QuantType::BF16, QuantType::Q4_0, QuantType::Q4_1, QuantType::Q5_0, QuantType::Q5_1, QuantType::Q8_0,
            QuantType::Q2_K, QuantType::Q3_K, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K, QuantType::IQ4_NL, QuantType::IQ4_XS, QuantType::Tq1_0, QuantType::Tq2_0,
            QuantType::Q2_0, QuantType::Mxfp4, QuantType::NvFp4, QuantType::Q4Z32, QuantType::Q4Z64, QuantType::Q4Z128, QuantType::Q4ZP32, QuantType::Q4ZP64,
            QuantType::Q4ZP128, QuantType::Nf4B64, QuantType::Nf4B128, QuantType::Fp4B64, QuantType::Fp4B128, QuantType::Int8Row, QuantType::Fp8E4m3, QuantType::Fp8E5m2,
            QuantType::Fp8Marlin, QuantType::Fp8Block,
        ];
        kinds.extend(QuantType::q8z_common());
        kinds.extend(QuantType::mlx_affine_common());
        let shapes = [(1024usize, 2048usize), (2048, 1024), (256, 512), (128, 256), (128, 128), (64, 256), (96, 768), (100, 256), (33, 320), (16, 64), (7, 96)];
        let mut bad: Vec<String> = Vec::new();
        let mut covered = std::collections::BTreeMap::new();
        for (cc, rocm, fp4) in [(75u32, false, false), (80, false, false), (86, false, false), (89, false, false), (120, false, true), (0, true, false)] {
            for bf16_act in [false, true] {
                let _ = bf16_act;
                let mut f = facts(cc);
                f.rocm = rocm;
                f.fp4 = fp4;
                f.bf16_act = bf16_act;
                set_marlin_q4k_enabled(true);
                for &kind in &kinds {
                    for &(rows, cols) in &shapes {
                        if !cols.is_multiple_of(kind.block_size()) {
                            continue;
                        }
                        let mut len = rows * (cols / kind.block_size()) * kind.block_bytes();
                        if kind.is_q4zp() || kind.is_q8zp() {
                            len += cols * 4;
                        }
                        if kind == QuantType::Fp8Marlin {
                            len = rows * cols + rows * 2;
                        }
                        let mut x = 0x9e37_79b9u32 ^ (rows * 31 + cols) as u32;
                        let mut raw: Vec<u8> = (0..len).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x >> 9) as u8 }).collect();
                        if kind.is_q4zp() || kind.is_q8zp() {
                            for c in 0..cols {
                                let at = len - cols * 4 + c * 4;
                                raw[at..at + 4].copy_from_slice(&((cols - 1 - c) as u32).to_le_bytes());
                            }
                        }
                        let mut kind = kind;
                        if kind == QuantType::Fp8Block {
                            raw = (0..rows * cols + rows * 2).map(|i| if i < rows * cols { raw[i % raw.len()] } else { [0x00u8, 0x3c][(i - rows * cols) % 2] }).collect();
                            let Some((id, bytes)) = crate::cpu_fp8::fp8m_as_fp8b(&raw, rows, cols) else { continue };
                            raw = bytes;
                            kind = QuantType::from_gguf_type_id(id);
                        }
                        let at = format!("{kind:?} {rows}x{cols} cc{cc} rocm {rocm} bf16 {bf16_act}");
                        let part = cuda_expert_host_part(&f, "w", &raw, kind, rows, cols, None, 1.0, 0.0);
                        let slot_bytes = cuda_expert_device_bytes(&f, kind, rows, cols);
                        let arena = arena_expect(cc, rocm, kind, rows, cols, &raw);
                        match (part, arena) {
                            (Ok(ExpertHostPart::Converted(c)), Some((atyp, abytes))) => {
                                if c.quant_type != atyp || c.bytes != abytes {
                                    bad.push(format!("{at}: promotion {:?} {} B, arena {atyp:?} {} B", c.quant_type, c.bytes.len(), abytes.len()));
                                    continue;
                                }
                                match slot_bytes {
                                    Some(s) if s as usize == c.bytes.len() => {}
                                    other => bad.push(format!("{at}: slot estimate {other:?} for {} promotion bytes", c.bytes.len())),
                                }
                                covered.entry(format!("{kind:?}")).or_insert_with(Vec::new).push(format!("cc{cc} {rows}x{cols} -> {:?} {} B", c.quant_type, c.bytes.len()));
                            }
                            (Ok(ExpertHostPart::Converted(_)), None) => {
                                // No grouped arena: the per-expert upload layout is the host part itself.
                                match slot_bytes {
                                    Some(s) => covered.entry(format!("{kind:?}")).or_insert_with(Vec::new).push(format!("cc{cc} {rows}x{cols} (per-expert) {} B est {s}", 0)),
                                    None => bad.push(format!("{at}: converts but the slot estimate refuses it")),
                                }
                            }
                            (Ok(ExpertHostPart::NeedsRepack), Some(_)) => bad.push(format!("{at}: arena packs it but the host conversion refuses it")),
                            (Ok(ExpertHostPart::NeedsRepack), None) => {
                                if slot_bytes.is_some() {
                                    bad.push(format!("{at}: refused for promotion but the slot estimate claims {:?}", slot_bytes));
                                }
                            }
                            (Err(_), Some(_)) => bad.push(format!("{at}: arena packs it but the host conversion errors")),
                            _ => {}
                        }
                    }
                }
            }
        }
        for (k, v) in &covered {
            let first = v.first().cloned().unwrap_or_default();
            println!("slot {k}: {} cases, first {first}", v.len());
        }
        let mut by = std::collections::BTreeMap::<String, (usize, String)>::new();
        for l in &bad {
            let k = l.split(' ').next().unwrap().to_owned();
            let e = by.entry(k).or_insert((0, l.clone()));
            e.0 += 1;
        }
        for (k, (n, first)) in &by {
            println!("DIFF {k} x{n}: {first}");
        }
        assert!(bad.is_empty(), "{} slot differences", bad.len());
    }

    /// BF16 below sm_80 becomes FP16 (the T4 case), Q6_K pads 210 to 224, the legacy formats take
    /// the padded device layout, IQ4_XS becomes IQ4_NL blocks, and a dual Q4_K carries its shadow.
    #[test]
    fn the_host_part_converts_each_format() {
        // BF16 as FP16 below sm_80, kept above.
        let raw = bytes(64 * 256 * 2);
        let part = converted(cuda_expert_host_part(&facts(75), "probe", &raw, QuantType::BF16, 64, 256, None, 1.0, 0.0));
        assert_eq!(part.quant_type, QuantType::F16);
        assert_eq!(part.bytes, super::super::bf16_bytes_as_f16(&raw));
        let part = converted(cuda_expert_host_part(&facts(80), "probe", &raw, QuantType::BF16, 64, 256, None, 1.0, 0.0));
        assert_eq!(part.quant_type, QuantType::BF16);
        assert_eq!(part.bytes, raw);
        // Q6_K padding.
        let raw = bytes(file_len(QuantType::Q6_K, 16, 256));
        let part = converted(cuda_expert_host_part(&facts(80), "probe", &raw, QuantType::Q6_K, 16, 256, None, 1.0, 0.0));
        assert_eq!(part.bytes.len(), 16 * 224);
        assert_eq!(&part.bytes[..210], &raw[..210]);
        assert!(part.bytes[210..224].iter().all(|&b| b == 0));
        // Legacy padded layouts.
        for kind in [QuantType::Q4_0, QuantType::Q4_1, QuantType::Q5_0, QuantType::Q5_1] {
            let raw = bytes(file_len(kind, 16, 256));
            let part = converted(cuda_expert_host_part(&facts(80), "probe", &raw, kind, 16, 256, None, 1.0, 0.0));
            let want = legacy_device_layout(&raw, 16, 256, kind.to_gguf_type_id());
            assert_eq!(&part.bytes[..want.len()], &want[..], "{kind:?}");
        }
        // IQ4_XS: 136-byte super-blocks become eight 18-byte IQ4_NL blocks.
        let raw = bytes(file_len(QuantType::IQ4_XS, 16, 256));
        let part = converted(cuda_expert_host_part(&facts(80), "probe", &raw, QuantType::IQ4_XS, 16, 256, None, 1.0, 0.0));
        assert_eq!(part.quant_type, QuantType::IQ4_NL);
        assert_eq!(part.bytes.len(), 16 * padded_blocks(256) * 18);
        // Q4_K slot layout on a Marlin shape: the raw blocks only (the dense Marlin shadow is
        // a prompt-only extra outside slots), padded to the arena stride.
        let raw = bytes(file_len(QuantType::Q4_K, 256, 512));
        let part = converted(cuda_expert_host_part(&facts(80), "probe", &raw, QuantType::Q4_K, 256, 512, None, 1.0, 0.0));
        assert_eq!(part.quant_type, QuantType::Q4_K);
        assert_eq!(&part.bytes[..raw.len()], &raw[..]);
        assert!(part.bytes[raw.len()..].iter().all(|&b| b == 0), "slot tail is zero padding");
        // NVFP4 is refused for the cache (the tensor scale would be folded twice).
        let raw = bytes(file_len(QuantType::NvFp4, 16, 256));
        match cuda_expert_host_part(&facts(80), "probe", &raw, QuantType::NvFp4, 16, 256, None, 2.0, 0.0).unwrap() {
            ExpertHostPart::NeedsRepack => {}
            other => panic!("NVFP4 must refuse for a repack, got {other:?}"),
        }
        assert_eq!(cuda_expert_device_bytes(&facts(80), QuantType::NvFp4, 16, 256), None);
    }
}
