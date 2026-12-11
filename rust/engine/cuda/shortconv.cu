// fLLM CUDA backend: LFM2 / LFM2.5 / LFM3 gated short convolution on the device.
//
// Mirrors `shortconv_forward` in rust/engine/src/rust_decoder.rs (the reference): the input projection yields [b | c | x] per token;
// current = b * x goes through a depthwise causal convolution (the last kernel - 1 inputs of every channel are the layer's state in
// the sequence's device buffer) and the result is multiplied by c.
//
// Decode (max_n <= 1): single launch of shortconv_serial_kernel (supports CUDA graph capture via staged ConvRun array).
// Prefill (max_n > 1): time-tiled shortconv_tiled_kernel (BLOCK_T=32 over grid.z) + shortconv_hist_kernel so long prompts occupy
// all SMs in parallel without racing on the in-place state update.
// Supports dt = 0 (F32), 1 (F16), 2 (BF16) for proj and out; weights and conv state remain FP32.
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif
#include "common.cuh"
#include "fllm_cuda_internal.h"

// Rows of one sequence that are handled together (mirrors DeltaRun in backend/mod.rs).
struct ConvRun {
    unsigned long long state;
    int row0;
    int n;
    int reset;
    int pad;
};

#define CONV_MAX_KERNEL 8
#define CONV_BLOCK_T 32

namespace {

template <int DT>
struct ScElem;

template <>
struct ScElem<0> {
    using T = float;
    static __device__ __forceinline__ float ld(T v) { return v; }
    static __device__ __forceinline__ T st(float v) { return v; }
};

#if !defined(__HIPCC__)
template <>
struct ScElem<1> {
    using T = __half;
    static __device__ __forceinline__ float ld(T v) { return __half2float(v); }
    static __device__ __forceinline__ T st(float v) { return __float2half_rn(v); }
};

template <>
struct ScElem<2> {
    using T = __nv_bfloat16;
    static __device__ __forceinline__ float ld(T v) { return __bfloat162float(v); }
    static __device__ __forceinline__ T st(float v) { return __float2bfloat16_rn(v); }
};
#endif

template <int DT, int KSZ>
__global__ void __launch_bounds__(128) shortconv_serial_kernel(const typename ScElem<DT>::T *__restrict__ proj,
                                                               const float *__restrict__ convw,
                                                               const float *__restrict__ convb,
                                                               const ConvRun *__restrict__ runs,
                                                               typename ScElem<DT>::T *__restrict__ out,
                                                               int hidden, int ksz_arg, size_t state_off) {
    using T = typename ScElem<DT>::T;
    const int ksz = KSZ > 0 ? KSZ : ksz_arg;
    const ConvRun run = runs[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float *hist = reinterpret_cast<float *>(reinterpret_cast<char *>(run.state) + state_off) + (size_t)c * (ksz - 1);
    float w[KSZ > 0 ? KSZ : CONV_MAX_KERNEL], h[KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1];
#pragma unroll
    for (int k = 0; k < (KSZ > 0 ? KSZ : CONV_MAX_KERNEL); k++) {
        if (KSZ > 0 || k < ksz) w[k] = __ldg(&convw[(size_t)c * ksz + k]);
    }
    const float bias = convb ? __ldg(&convb[c]) : 0.f;
#pragma unroll
    for (int j = 0; j < (KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1); j++) {
        if (KSZ > 0 || j < ksz - 1) h[j] = run.reset ? 0.f : hist[j];
    }
    for (int t = 0; t < run.n; t++) {
        const T *row = proj + (size_t)(run.row0 + t) * 3 * hidden;
        const float b = ScElem<DT>::ld(row[c]);
        const float g = ScElem<DT>::ld(row[hidden + c]);
        const float cur = b * ScElem<DT>::ld(row[2 * hidden + c]);
        float value = bias;
#pragma unroll
        for (int j = 0; j < (KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1); j++) {
            if (KSZ > 0 || j < ksz - 1) value += w[j] * h[j];
        }
        value += w[ksz - 1] * cur;
        out[(size_t)(run.row0 + t) * hidden + c] = ScElem<DT>::st(g * value);
#pragma unroll
        for (int j = 0; j < (KSZ > 0 ? KSZ - 2 : CONV_MAX_KERNEL - 2); j++) {
            if (KSZ > 0 || j + 1 < ksz - 1) h[j] = h[j + 1];
        }
        h[ksz - 2] = cur;
    }
#pragma unroll
    for (int j = 0; j < (KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1); j++) {
        if (KSZ > 0 || j < ksz - 1) hist[j] = h[j];
    }
}

template <int DT, int KSZ>
__global__ void __launch_bounds__(128) shortconv_tiled_kernel(const typename ScElem<DT>::T *__restrict__ proj,
                                                              const float *__restrict__ convw,
                                                              const float *__restrict__ convb,
                                                              const ConvRun *__restrict__ runs,
                                                              typename ScElem<DT>::T *__restrict__ out,
                                                              int hidden, int ksz_arg, size_t state_off) {
    using T = typename ScElem<DT>::T;
    const int ksz = KSZ > 0 ? KSZ : ksz_arg;
    const ConvRun run = runs[blockIdx.y];
    const int t0 = (int)blockIdx.z * CONV_BLOCK_T;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden || t0 >= run.n) return;
    const float *hist = reinterpret_cast<const float *>(reinterpret_cast<const char *>(run.state) + state_off) + (size_t)c * (ksz - 1);
    float w[KSZ > 0 ? KSZ : CONV_MAX_KERNEL], h[KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1];
#pragma unroll
    for (int k = 0; k < (KSZ > 0 ? KSZ : CONV_MAX_KERNEL); k++) {
        if (KSZ > 0 || k < ksz) w[k] = __ldg(&convw[(size_t)c * ksz + k]);
    }
    const float bias = convb ? __ldg(&convb[c]) : 0.f;
#pragma unroll
    for (int j = 0; j < (KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1); j++) {
        if (KSZ > 0 || j < ksz - 1) {
            const int src_t = t0 - (ksz - 1) + j;
            if (src_t < 0) {
                h[j] = run.reset ? 0.f : hist[src_t + (ksz - 1)];
            } else {
                const T *row = proj + (size_t)(run.row0 + src_t) * 3 * hidden;
                h[j] = ScElem<DT>::ld(row[c]) * ScElem<DT>::ld(row[2 * hidden + c]);
            }
        }
    }
    const int t_end = t0 + CONV_BLOCK_T < run.n ? t0 + CONV_BLOCK_T : run.n;
    for (int t = t0; t < t_end; t++) {
        const T *row = proj + (size_t)(run.row0 + t) * 3 * hidden;
        const float b = ScElem<DT>::ld(row[c]);
        const float g = ScElem<DT>::ld(row[hidden + c]);
        const float cur = b * ScElem<DT>::ld(row[2 * hidden + c]);
        float value = bias;
#pragma unroll
        for (int j = 0; j < (KSZ > 0 ? KSZ - 1 : CONV_MAX_KERNEL - 1); j++) {
            if (KSZ > 0 || j < ksz - 1) value += w[j] * h[j];
        }
        value += w[ksz - 1] * cur;
        out[(size_t)(run.row0 + t) * hidden + c] = ScElem<DT>::st(g * value);
#pragma unroll
        for (int j = 0; j < (KSZ > 0 ? KSZ - 2 : CONV_MAX_KERNEL - 2); j++) {
            if (KSZ > 0 || j + 1 < ksz - 1) h[j] = h[j + 1];
        }
        h[ksz - 2] = cur;
    }
}

template <int DT>
__global__ void __launch_bounds__(128) shortconv_hist_kernel(const typename ScElem<DT>::T *__restrict__ proj,
                                                             const ConvRun *__restrict__ runs,
                                                             int hidden, int ksz, size_t state_off) {
    using T = typename ScElem<DT>::T;
    const ConvRun run = runs[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float *hist = reinterpret_cast<float *>(reinterpret_cast<char *>(run.state) + state_off) + (size_t)c * (ksz - 1);
    float new_h[CONV_MAX_KERNEL - 1];
    for (int j = 0; j < ksz - 1; j++) {
        const int pos = run.n - (ksz - 1) + j;
        if (pos < 0) {
            new_h[j] = run.reset ? 0.f : hist[pos + (ksz - 1)];
        } else {
            const T *row = proj + (size_t)(run.row0 + pos) * 3 * hidden;
            new_h[j] = ScElem<DT>::ld(row[c]) * ScElem<DT>::ld(row[2 * hidden + c]);
        }
    }
    for (int j = 0; j < ksz - 1; j++) hist[j] = new_h[j];
}

template <int DT>
int launch_dt(cudaStream_t s, const void *runs, int nruns, int hidden, int ksz, size_t state_off, const void *proj,
              const float *convw, const float *convb, void *out, int max_n) {
    using T = typename ScElem<DT>::T;
    const dim3 grid_ch((hidden + 127) / 128, nruns);
    if (max_n <= 1) {
        const int bsz = (nruns * ((hidden + 127) / 128) < 32 && hidden >= 128) ? 64 : 128;
        const dim3 grid_ser((hidden + bsz - 1) / bsz, nruns);
        if (ksz == 4) {
            shortconv_serial_kernel<DT, 4><<<grid_ser, bsz, 0, s>>>(
                static_cast<const T *>(proj), convw, convb, static_cast<const ConvRun *>(runs), static_cast<T *>(out), hidden, ksz, state_off);
        } else {
            shortconv_serial_kernel<DT, 0><<<grid_ser, bsz, 0, s>>>(
                static_cast<const T *>(proj), convw, convb, static_cast<const ConvRun *>(runs), static_cast<T *>(out), hidden, ksz, state_off);
        }
        return fllm_check_launch("shortconv");
    }
    const int z = (max_n + CONV_BLOCK_T - 1) / CONV_BLOCK_T;
    const dim3 grid_tiled((hidden + 127) / 128, nruns, z);
    if (ksz == 4) {
        shortconv_tiled_kernel<DT, 4><<<grid_tiled, 128, 0, s>>>(
            static_cast<const T *>(proj), convw, convb, static_cast<const ConvRun *>(runs), static_cast<T *>(out), hidden, ksz, state_off);
    } else {
        shortconv_tiled_kernel<DT, 0><<<grid_tiled, 128, 0, s>>>(
            static_cast<const T *>(proj), convw, convb, static_cast<const ConvRun *>(runs), static_cast<T *>(out), hidden, ksz, state_off);
    }
    if (int e = fllm_check_launch("shortconv tiled")) return e;
    shortconv_hist_kernel<DT><<<grid_ch, 128, 0, s>>>(
        static_cast<const T *>(proj), static_cast<const ConvRun *>(runs), hidden, ksz, state_off);
    return fllm_check_launch("shortconv hist");
}

}  // namespace

int fllm_shortconv_supported(int hidden, int ksz) { return hidden > 0 && ksz >= 2 && ksz <= CONV_MAX_KERNEL; }

int fllm_shortconv_launch_dt(cudaStream_t s, const void *runs, int nruns, int hidden, int ksz, size_t state_off, const void *proj,
                             const float *convw, const float *convb, void *out, int dt, int max_n) {
    if (!fllm_shortconv_supported(hidden, ksz)) return fllm_set_error("shortconv: unsupported shape");
    if (nruns <= 0) return 0;
    if (dt == 0) return launch_dt<0>(s, runs, nruns, hidden, ksz, state_off, proj, convw, convb, out, max_n);
#if !defined(__HIPCC__)
    if (dt == 1) return launch_dt<1>(s, runs, nruns, hidden, ksz, state_off, proj, convw, convb, out, max_n);
    if (dt == 2) return launch_dt<2>(s, runs, nruns, hidden, ksz, state_off, proj, convw, convb, out, max_n);
#endif
    return fllm_set_error("shortconv: unsupported activation type %d", dt);
}

int fllm_shortconv_launch(cudaStream_t s, const void *runs, int nruns, int hidden, int ksz, size_t state_off, const float *proj,
                          const float *convw, const float *convb, float *out) {
    return fllm_shortconv_launch_dt(s, runs, nruns, hidden, ksz, state_off, proj, convw, convb, out, 0, 1);
}
