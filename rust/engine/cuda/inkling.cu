// fLLM CUDA backend: the convolutions and the relative-position attention of Inkling (the reference is `inkling_layers` of rust_decoder/inkling.rs).
//
//   conv_resid   out = x + depthwise causal convolution of x; the last taps - 1 inputs of every channel are the layer's state in the sequence's device buffer
//                (one thread per channel walks the tokens of a run, like shortconv.cu)
//   rel_attn     attention of (row, head) over an f16 KV cache without rotary embeddings: score = dot(q * tau, k) * scale + tau * sum_d rel[d] * profile[d][distance]
//                (the bias exists for distances below `extent`), optionally over the last `window` keys only; tau = 1 + alpha * ln(max(1, (position + 1) / floor))
//
// FP32 CUDA-core code with block-level primitives only, so the same file builds for AMD GPUs.
#include <math.h>
#include "common.cuh"
#include "fllm_cuda_internal.h"

// Rows of one sequence that are handled together (mirrors DeltaRun in backend/mod.rs).
struct InkRun {
    unsigned long long state;
    int row0;
    int n;
    int reset;
    int pad;
};

#define INK_MAX_TAPS 8
#define INK_THREADS 128
#define INK_MAX_DK 512
#define INK_MAX_REL 128

int fllm_conv_resid_supported(int channels, int taps) { return channels > 0 && taps >= 2 && taps <= INK_MAX_TAPS; }

// grid (ceil(channels / 128), runs), block 128
__global__ void __launch_bounds__(INK_THREADS) conv_resid_kernel(const float *__restrict__ x, const float *__restrict__ convw, const InkRun *__restrict__ runs,
                                                                 float *__restrict__ out, int channels, int taps, size_t state_off) {
    const InkRun run = runs[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float *hist = reinterpret_cast<float *>(reinterpret_cast<char *>(run.state) + state_off) + (size_t)c * (taps - 1);
    float w[INK_MAX_TAPS], h[INK_MAX_TAPS - 1];
    for (int k = 0; k < taps; k++) w[k] = convw[(size_t)c * taps + k];
    for (int j = 0; j < taps - 1; j++) h[j] = run.reset ? 0.f : hist[j];
    for (int t = 0; t < run.n; t++) {
        const float cur = x[(size_t)(run.row0 + t) * channels + c];
        float value = 0.f;
        for (int j = 0; j < taps - 1; j++) value += w[j] * h[j];
        value += w[taps - 1] * cur;
        out[(size_t)(run.row0 + t) * channels + c] = value + cur;
        for (int j = 0; j + 1 < taps - 1; j++) h[j] = h[j + 1];
        h[taps - 2] = cur;
    }
    for (int j = 0; j < taps - 1; j++) hist[j] = h[j];
}

int fllm_conv_resid_launch(cudaStream_t s, const void *runs, int nruns, int channels, int taps, size_t state_off, const float *x, const float *convw, float *out) {
    if (!fllm_conv_resid_supported(channels, taps)) return fllm_set_error("conv_resid: unsupported shape");
    if (nruns <= 0) return 0;
    conv_resid_kernel<<<dim3((channels + INK_THREADS - 1) / INK_THREADS, nruns), INK_THREADS, 0, s>>>(x, convw, static_cast<const InkRun *>(runs), out, channels, taps,
                                                                                                   state_off);
    return fllm_check_launch("conv_resid");
}

__device__ __forceinline__ float ink_block_max(float v, float *red) {
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] = fmaxf(red[t], red[t + off]);
        __syncthreads();
    }
    const float out = red[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float ink_block_sum(float v, float *red) {
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float out = red[0];
    __syncthreads();
    return out;
}

int fllm_rel_attention_supported(int hd, int d_rel) { return hd > 0 && hd <= INK_MAX_DK && d_rel > 0 && d_rel <= INK_MAX_REL; }

// grid (heads, rows), block 128: tiles of 128 keys with an online softmax
__global__ void __launch_bounds__(INK_THREADS)
rel_attn_kernel(const float *__restrict__ q, const float *__restrict__ rel, const float *__restrict__ profile, const uint16_t *__restrict__ kpool,
                const uint16_t *__restrict__ vpool, float *__restrict__ out, const int64_t *__restrict__ tables, const int64_t *__restrict__ lengths, int heads,
                int kv_heads, int hd, int d_rel, int extent, int window, int log_floor, float log_alpha, float scale, int stride, int block_size) {
    __shared__ float qs[INK_MAX_DK];
    __shared__ float rs[INK_MAX_REL];
    __shared__ float tile_p[INK_THREADS];
    __shared__ int tile_slot[INK_THREADS];
    __shared__ float red[INK_THREADS];
    const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const int kh = h / (heads / kv_heads);
    const int n = (int)lengths[r];
    const int position = n - 1;
    const float tau = log_floor > 0 ? 1.f + log_alpha * logf(fmaxf((float)(position + 1) / (float)log_floor, 1.f)) : 1.f;
    const int first = (window > 0 && n > window) ? n - window : 0;
    for (int i = t; i < hd; i += blockDim.x) qs[i] = q[((size_t)r * heads + h) * hd + i] * tau;
    for (int i = t; i < d_rel; i += blockDim.x) rs[i] = rel[((size_t)r * heads + h) * d_rel + i];
    __syncthreads();
    float m = -3.0e38f, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t0 = first; t0 < n; t0 += INK_THREADS) {
        const int j = t0 + t;
        float s = -3.0e38f;
        int slot = 0;
        if (j < n) {
            slot = (int)(tables[(size_t)r * stride + j / block_size] * block_size + j % block_size);
            const uint16_t *key = kpool + (size_t)slot * kv_heads * hd + (size_t)kh * hd;
            float dot = 0.f;
            for (int d = 0; d < hd; d++) dot += qs[d] * h2f_bits(key[d]);
            const int dist = position - j;
            float bias = 0.f;
            if (dist < extent) {
                for (int d = 0; d < d_rel; d++) bias += rs[d] * profile[(size_t)d * extent + dist];
                bias *= tau;
            }
            s = dot * scale + bias;
        }
        tile_slot[t] = slot;
        const float tmax = ink_block_max(s, red);
        const float mn = fmaxf(m, tmax);
        const float corr = expf(m - mn);
        const float pj = j < n ? expf(s - mn) : 0.f;
        tile_p[t] = pj;
        const float tsum = ink_block_sum(pj, red);
        l = l * corr + tsum;
        for (int i = 0; i < 4; i++) {
            const int d = t + i * INK_THREADS;
            if (d < hd) {
                float a = acc[i] * corr;
                for (int jj = 0; jj < INK_THREADS; jj++) {
                    const float pw = tile_p[jj];
                    if (pw != 0.f) a += pw * h2f_bits(vpool[(size_t)tile_slot[jj] * kv_heads * hd + (size_t)kh * hd + d]);
                }
                acc[i] = a;
            }
        }
        __syncthreads();
        m = mn;
    }
    for (int i = 0; i < 4; i++) {
        const int d = t + i * INK_THREADS;
        if (d < hd) out[((size_t)r * heads + h) * hd + d] = l > 0.f ? acc[i] / l : 0.f;
    }
}

int fllm_rel_attention_launch(cudaStream_t s, const float *q, const float *rel, const float *profile, const uint16_t *kpool, const uint16_t *vpool, float *out,
                              const int64_t *tables, const int64_t *lengths, int rows, int heads, int kv_heads, int hd, int d_rel, int extent, int window,
                              int log_floor, float log_alpha, float scale, int stride, int block_size) {
    if (rows <= 0) return 0;
    if (!fllm_rel_attention_supported(hd, d_rel)) return fllm_set_error("rel_attention: head width %d or %d relative channels are not supported", hd, d_rel);
    dim3 grid(heads, rows);
    rel_attn_kernel<<<grid, INK_THREADS, 0, s>>>(q, rel, profile, kpool, vpool, out, tables, lengths, heads, kv_heads, hd, d_rel, extent, window, log_floor, log_alpha,
                                                scale, stride, block_size);
    return fllm_check_launch("rel_attention");
}

// ---------------------------------------------------------------------------------------------
// Inkling 2 / Inkling2-Loop primitives (conv_resid2 with dynamic taps & out_scale,
// rel_attn2 with per-query sink logits and zero-padded dist >= extent, clip, depth mix, loop control).
// ---------------------------------------------------------------------------------------------
struct Ink2Run {
    void *state;
    int32_t x0;
    int32_t pad;
    int32_t n;
    int32_t reset;
};

__global__ void conv_resid2_kernel(const Ink2Run *__restrict__ runs, int nruns, int channels, int taps, size_t state_off,
                                   const float *__restrict__ x, const float *__restrict__ convw, const float *__restrict__ dyn,
                                   int dyn_heads, float out_scale, float *__restrict__ out,
                                   const uint64_t *__restrict__ ckpt_ptrs, int ckpt_stride) {
    const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int r = (int)blockIdx.y;
    if (r >= nruns || c >= channels) return;
    const Ink2Run run = runs[r];
    if (run.n <= 0) return;
    float *hist = reinterpret_cast<float *>(static_cast<char *>(run.state) + state_off) + (size_t)c * (taps - 1);
    float h[64];
    for (int d = 0; d < taps - 1; ++d) {
        h[d] = run.reset ? 0.f : hist[d];
    }
    const int ch_per_head = dyn_heads > 0 ? (channels / dyn_heads) : channels;
    const int head = dyn ? (c / ch_per_head) : 0;
    if (taps == 4) {
        const float4 cw = __ldg(reinterpret_cast<const float4 *>(convw) + c);
        const float w3 = cw.x, w2 = cw.y, w1 = cw.z, w0 = cw.w;
        for (int i = 0; i < run.n; ++i) {
            const int row = run.x0 + i;
            const float xi = x[(size_t)row * channels + c];
            float acc;
            if (dyn) {
                const float4 dw = __ldg(reinterpret_cast<const float4 *>(dyn + ((size_t)row * dyn_heads + head) * 4));
                acc = xi * (w0 + dw.x) + h[0] * (w1 + dw.y) + h[1] * (w2 + dw.z) + h[2] * (w3 + dw.w);
            } else {
                acc = xi * w0 + h[0] * w1 + h[1] * w2 + h[2] * w3;
            }
            h[2] = h[1];
            h[1] = h[0];
            h[0] = xi;
            if (ckpt_ptrs && i < ckpt_stride) {
                const uint64_t dst_addr = ckpt_ptrs[(size_t)r * ckpt_stride + i];
                if (dst_addr != 0) {
                    float *dhist = reinterpret_cast<float *>(reinterpret_cast<char *>(static_cast<uintptr_t>(dst_addr)) + state_off) + (size_t)c * 3;
                    dhist[0] = h[0];
                    dhist[1] = h[1];
                    dhist[2] = h[2];
                }
            }
            out[(size_t)row * channels + c] = (xi + acc) * out_scale;
        }
        hist[0] = h[0];
        hist[1] = h[1];
        hist[2] = h[2];
        return;
    }
    for (int i = 0; i < run.n; ++i) {
        const int row = run.x0 + i;
        const float xi = x[(size_t)row * channels + c];
        const float *dyn_p = dyn ? (dyn + ((size_t)row * dyn_heads + head) * taps) : nullptr;
        float acc = 0.f;
        for (int d = 0; d < taps; ++d) {
            const float s_val = (d == 0) ? xi : h[d - 1];
            const float w_val = convw[(size_t)c * taps + (taps - 1 - d)] + (dyn_p ? dyn_p[d] : 0.f);
            acc += s_val * w_val;
        }
        for (int d = taps - 2; d >= 1; --d) h[d] = h[d - 1];
        if (taps > 1) h[0] = xi;
        if (ckpt_ptrs && i < ckpt_stride) {
            const uint64_t dst_addr = ckpt_ptrs[(size_t)r * ckpt_stride + i];
            if (dst_addr != 0) {
                float *dhist = reinterpret_cast<float *>(reinterpret_cast<char *>(static_cast<uintptr_t>(dst_addr)) + state_off) + (size_t)c * (taps - 1);
                for (int d = 0; d < taps - 1; ++d) dhist[d] = h[d];
            }
        }
        out[(size_t)row * channels + c] = (xi + acc) * out_scale;
    }
    for (int d = 0; d < taps - 1; ++d) {
        hist[d] = h[d];
    }
}

int fllm_conv_resid2_launch(cudaStream_t s, const void *runs, int nruns, int channels, int taps, size_t state_off,
                            const float *x, const float *convw, const float *dyn, int dyn_heads, float out_scale, float *out,
                            const uint64_t *ckpt_ptrs, int ckpt_stride) {
    if (nruns <= 0 || channels <= 0) return 0;
    if (taps < 2 || taps > 64) return fllm_set_error("conv_resid2: taps %d out of range", taps);
    if (dyn && (dyn_heads <= 0 || (channels % dyn_heads) != 0))
        return fllm_set_error("conv_resid2: invalid dyn_heads %d for %d channels", dyn_heads, channels);
    const int threads = nruns <= 4 ? 64 : 256;
    const dim3 grid((channels + threads - 1) / threads, nruns);
    conv_resid2_kernel<<<grid, threads, 0, s>>>(static_cast<const Ink2Run *>(runs), nruns, channels, taps, state_off, x, convw, dyn, dyn_heads, out_scale, out,
                                                ckpt_ptrs, ckpt_stride);
    return fllm_check_launch("conv_resid2");
}

template <int GQA>
__global__ void __launch_bounds__(128)
rel_attn2_hd128_kernel(const float *__restrict__ q, const float *__restrict__ rel, const float *__restrict__ profile,
                       const float *__restrict__ sinks, const uint16_t *__restrict__ kpool, const uint16_t *__restrict__ vpool,
                       float *__restrict__ out, const int64_t *__restrict__ tables, const int64_t *__restrict__ lengths,
                       int heads, int kv_heads, int d_rel, int extent, int window, int log_floor, float log_alpha,
                       float scale, int stride, int block_size) {
    const int bx = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int hw = t >> 4;    // 0..7 half-warp index
    const int sub = t & 15;   // 0..15 lane inside half-warp (handles dims sub*8 .. sub*8+7)
    const int d0 = sub * 8;
    const int ratio = heads / kv_heads;
    const int h0 = (GQA == 1) ? bx : (bx * GQA);
    const int kh = (GQA == 1) ? (bx / ratio) : bx;
    const int L = (int)lengths[r];
    if (L <= 0) {
#pragma unroll
        for (int g = 0; g < GQA; ++g) out[((size_t)r * heads + h0 + g) * 128 + t] = 0.f;
        return;
    }
    const int kv_dim = kv_heads * 128;
    const int64_t *tab = tables + (size_t)r * stride;
    const int pos_q = L - 1;
    const int start = (window > 0 && L > window) ? (L - window) : 0;
    const float tau = (log_alpha > 0.f && log_floor > 0) ? (1.f + log_alpha * logf(fmaxf(1.f, (float)L / (float)log_floor))) : 1.f;

    __shared__ float s_r[GQA][32];
    __shared__ float s_sink[GQA];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][132];

    float my_q[GQA][8];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float4 q0 = __ldg(reinterpret_cast<const float4 *>(q + ((size_t)r * heads + h0 + g) * 128 + d0));
        const float4 q1 = __ldg(reinterpret_cast<const float4 *>(q + ((size_t)r * heads + h0 + g) * 128 + d0 + 4));
        my_q[g][0] = q0.x * tau; my_q[g][1] = q0.y * tau; my_q[g][2] = q0.z * tau; my_q[g][3] = q0.w * tau;
        my_q[g][4] = q1.x * tau; my_q[g][5] = q1.y * tau; my_q[g][6] = q1.z * tau; my_q[g][7] = q1.w * tau;
        if (t < d_rel) s_r[g][t] = rel[((size_t)r * heads + h0 + g) * d_rel + t] * tau;
        if (t == 0) s_sink[g] = sinks ? sinks[(size_t)r * heads + h0 + g] : -INFINITY;
    }
    __syncthreads();

    float m_hw[GQA], l_hw[GQA];
    float acc_hw[GQA][8];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        m_hw[g] = -INFINITY;
        l_hw[g] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc_hw[g][j] = 0.f;
    }

    for (int kp_base = start; kp_base < L; kp_base += 8) {
        const int kp = kp_base + hw;
        const bool valid = kp < L;
        uint4 ku = {0, 0, 0, 0}, vu = {0, 0, 0, 0};
        float p0 = 0.f, p1 = 0.f;
        if (valid) {
            const int64_t blk = tab[kp / block_size];
            const int64_t off = (blk * block_size + (kp % block_size)) * (int64_t)kv_dim + (int64_t)kh * 128 + d0;
            ku = __ldg(reinterpret_cast<const uint4 *>(kpool + off));
            vu = __ldg(reinterpret_cast<const uint4 *>(vpool + off));
            const int dist = pos_q - kp;
            if (dist >= 0 && dist < extent) {
                if (sub < d_rel) p0 = __ldg(&profile[(size_t)sub * extent + dist]);
                if (sub + 16 < d_rel) p1 = __ldg(&profile[(size_t)(sub + 16) * extent + dist]);
            }
        }
        const __half2 *kh2 = reinterpret_cast<const __half2 *>(&ku);
        const __half2 *vh2 = reinterpret_cast<const __half2 *>(&vu);
        float kf[8], vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fk = __half22float2(kh2[j]);
            const float2 fv = __half22float2(vh2[j]);
            kf[2 * j] = fk.x; kf[2 * j + 1] = fk.y;
            vf[2 * j] = fv.x; vf[2 * j + 1] = fv.y;
        }
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot += my_q[g][j] * kf[j];
            float rb = 0.f;
            if (valid) {
                if (sub < d_rel) rb += s_r[g][sub] * p0;
                if (sub + 16 < d_rel) rb += s_r[g][sub + 16] * p1;
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, o, 16);
                rb += __shfl_xor_sync(0xffffffffu, rb, o, 16);
            }
            if (valid) {
                const float s = scale * dot + rb;
                const float mn = fmaxf(m_hw[g], s);
                const float alpha = (l_hw[g] > 0.f) ? expf(m_hw[g] - mn) : 0.f;
                const float w = expf(s - mn);
                l_hw[g] = l_hw[g] * alpha + w;
                m_hw[g] = mn;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc_hw[g][j] = acc_hw[g][j] * alpha + w * vf[j];
            }
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (sub == 0) {
            s_m[hw] = m_hw[g];
            s_l[hw] = l_hw[g];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) s_acc[hw][d0 + j] = acc_hw[g][j];
        __syncthreads();
        float m_tot = s_sink[g];
#pragma unroll
        for (int w = 0; w < 8; ++w) m_tot = fmaxf(m_tot, s_m[w]);
        if (m_tot == -INFINITY) {
            out[((size_t)r * heads + h0 + g) * 128 + t] = 0.f;
        } else {
            float l_tot = sinks ? expf(s_sink[g] - m_tot) : 0.f;
            float w_sc[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float sw = (s_l[w] > 0.f) ? expf(s_m[w] - m_tot) : 0.f;
                w_sc[w] = sw;
                l_tot += s_l[w] * sw;
            }
            const float inv_l = (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
            float res = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) res += w_sc[w] * s_acc[w][t];
            out[((size_t)r * heads + h0 + g) * 128 + t] = res * inv_l;
        }
        if constexpr (GQA > 1) __syncthreads();
    }
}

template <int HD_MAX>
__global__ void rel_attn2_kernel(const float *__restrict__ q, const float *__restrict__ rel, const float *__restrict__ profile,
                                 const float *__restrict__ sinks, const uint16_t *__restrict__ kpool, const uint16_t *__restrict__ vpool,
                                 float *__restrict__ out, const int64_t *__restrict__ tables, const int64_t *__restrict__ lengths,
                                 int heads, int kv_heads, int hd, int d_rel, int extent, int window, int log_floor, float log_alpha,
                                 float scale, int stride, int block_size) {
    const int h = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int L = (int)lengths[r];
    if (L <= 0) {
        for (int i = 0; i < HD_MAX / INK_THREADS; ++i) {
            const int d = t + i * INK_THREADS;
            if (d < hd) out[((size_t)r * heads + h) * hd + d] = 0.f;
        }
        return;
    }
    const int kh = h / (heads / kv_heads);
    const int kv_dim = kv_heads * hd;
    const int64_t *tab = tables + (size_t)r * stride;
    const int pos_q = L - 1;
    const int start = (window > 0 && L > window) ? (L - window) : 0;
    const float tau = (log_alpha > 0.f && log_floor > 0) ? (1.f + log_alpha * logf(fmaxf(1.f, (float)L / (float)log_floor))) : 1.f;

    __shared__ float s_q[HD_MAX];
    __shared__ float s_r[32];
    __shared__ float s_z[32];
    __shared__ float s_w[32];
    __shared__ float s_alpha;
    __shared__ __half s_v[32 * HD_MAX];
    __shared__ int64_t s_koff[32];

    for (int i = t; i < hd; i += INK_THREADS) {
        s_q[i] = q[((size_t)r * heads + h) * hd + i] * tau;
    }
    if (t < d_rel) {
        s_r[t] = rel[((size_t)r * heads + h) * d_rel + t] * tau;
    }
    __syncthreads();

    float m = sinks ? sinks[(size_t)r * heads + h] : -INFINITY;
    float l = sinks ? 1.f : 0.f;
    float acc[HD_MAX / INK_THREADS];
#pragma unroll
    for (int i = 0; i < HD_MAX / INK_THREADS; ++i) acc[i] = 0.f;

    for (int base = start; base < L; base += 32) {
        const int cnt = (base + 32 <= L) ? 32 : (L - base);
        if (t < cnt) {
            const int kp = base + t;
            const int64_t blk = tab[kp / block_size];
            s_koff[t] = (blk * block_size + (kp % block_size)) * (int64_t)kv_dim + (int64_t)kh * hd;
        }
        __syncthreads();
        for (int j = warp; j < cnt; j += (INK_THREADS >> 5)) {
            const int kp = base + j;
            const int64_t off = s_koff[j];
            float dot = 0.f;
            for (int d = lane; d < hd; d += 32) {
                const uint16_t kb = kpool[off + d];
                const uint16_t vb = vpool[off + d];
                s_v[j * hd + d] = *reinterpret_cast<const __half *>(&vb);
                dot += s_q[d] * __half2float(*reinterpret_cast<const __half *>(&kb));
            }
            const int dist = pos_q - kp;
            float rb = 0.f;
            if (dist >= 0 && dist < extent && lane < d_rel) {
                rb = s_r[lane] * profile[(size_t)lane * extent + dist];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
                rb += __shfl_xor_sync(0xffffffffu, rb, o);
            }
            if (lane == 0) {
                s_z[j] = scale * dot + rb;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float zv = (lane < cnt) ? s_z[lane] : -INFINITY;
            float mt = zv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            mt = fmaxf(mt, m);
            const float wj = (lane < cnt) ? expf(zv - mt) : 0.f;
            if (lane < cnt) s_w[lane] = wj;
            float wsum = wj;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
            if (lane == 0) {
                const float alpha = (l > 0.f) ? expf(m - mt) : 0.f;
                l = l * alpha + wsum;
                m = mt;
                s_alpha = alpha;
            }
        }
        __syncthreads();
        const float alpha = s_alpha;
#pragma unroll
        for (int i = 0; i < HD_MAX / INK_THREADS; ++i) {
            const int d = t + i * INK_THREADS;
            if (d < hd) {
                float a = acc[i] * alpha;
                for (int j = 0; j < cnt; ++j) {
                    a += s_w[j] * __half2float(s_v[j * hd + d]);
                }
                acc[i] = a;
            }
        }
        __syncthreads();
    }
    const float inv_l = (warp == 0 && lane == 0) ? (l > 0.f ? (1.f / l) : 0.f) : 0.f;
    if (warp == 0 && lane == 0) s_alpha = inv_l;
    __syncthreads();
    const float out_scale = s_alpha;
#pragma unroll
    for (int i = 0; i < HD_MAX / INK_THREADS; ++i) {
        const int d = t + i * INK_THREADS;
        if (d < hd) out[((size_t)r * heads + h) * hd + d] = acc[i] * out_scale;
    }
}

int fllm_rel_attention2_launch(cudaStream_t s, const float *q, const float *rel, const float *profile, const float *sinks,
                               const uint16_t *kpool, const uint16_t *vpool, float *out, const int64_t *tables,
                               const int64_t *lengths, int rows, int heads, int kv_heads, int hd, int d_rel, int extent, int window,
                               int log_floor, float log_alpha, float scale, int stride, int block_size) {
    if (rows <= 0) return 0;
    if (hd <= 0 || hd > 256 || (hd > 128 && hd > 256) || d_rel <= 0 || d_rel > 32 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0)
        return fllm_set_error("rel_attention2: unsupported head width %d or d_rel %d", hd, d_rel);
    if (hd == 128 && ((reinterpret_cast<uintptr_t>(kpool) | reinterpret_cast<uintptr_t>(vpool) | reinterpret_cast<uintptr_t>(q)) & 15) == 0) {
        const int ratio = heads / kv_heads;
        if (rows >= 8 && ratio >= 2 && ratio <= 4) {
            const dim3 grid(kv_heads, rows);
            if (ratio == 2)
                rel_attn2_hd128_kernel<2><<<grid, 128, 0, s>>>(q, rel, profile, sinks, kpool, vpool, out, tables, lengths, heads, kv_heads, d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
            else if (ratio == 3)
                rel_attn2_hd128_kernel<3><<<grid, 128, 0, s>>>(q, rel, profile, sinks, kpool, vpool, out, tables, lengths, heads, kv_heads, d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
            else
                rel_attn2_hd128_kernel<4><<<grid, 128, 0, s>>>(q, rel, profile, sinks, kpool, vpool, out, tables, lengths, heads, kv_heads, d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
            return fllm_check_launch("rel_attention2");
        }
        const dim3 grid(heads, rows);
        rel_attn2_hd128_kernel<1><<<grid, 128, 0, s>>>(q, rel, profile, sinks, kpool, vpool, out, tables, lengths, heads, kv_heads, d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
        return fllm_check_launch("rel_attention2");
    }
    const dim3 grid(heads, rows);
    if (hd <= 128) {
        rel_attn2_kernel<128><<<grid, INK_THREADS, 0, s>>>(q, rel, profile, sinks, kpool, vpool, out, tables, lengths, heads, kv_heads, hd,
                                                          d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
    } else {
        rel_attn2_kernel<256><<<grid, INK_THREADS, 0, s>>>(q, rel, profile, sinks, kpool, vpool, out, tables, lengths, heads, kv_heads, hd,
                                                          d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
    }
    return fllm_check_launch("rel_attention2");
}

__global__ void ink2_clip_kernel(float *__restrict__ out, const float *__restrict__ x, const float *__restrict__ scale,
                                 int n_vecs, int dim, int scale_len, float threshold) {
    const int v = (int)blockIdx.x;
    if (v >= n_vecs) return;
    const int t = (int)threadIdx.x;
    const int base_scale = scale ? ((v * dim) % scale_len) : 0;
    float ssq = 0.f;
    for (int d = t; d < dim; d += blockDim.x) {
        float val = x[(size_t)v * dim + d];
        if (scale) val *= scale[base_scale + d];
        ssq += val * val;
    }
    __shared__ float s_red[8];
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
    if ((t & 31) == 0) s_red[t >> 5] = ssq;
    __syncthreads();
    if (t == 0) {
        float tot = 0.f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_red[w];
        const float norm = sqrtf(tot);
        s_red[0] = (norm > threshold && norm > 0.f) ? (threshold / norm) : 1.f;
    }
    __syncthreads();
    const float fac = s_red[0];
    for (int d = t; d < dim; d += blockDim.x) {
        float val = x[(size_t)v * dim + d];
        if (scale) val *= scale[base_scale + d];
        out[(size_t)v * dim + d] = val * fac;
    }
}

int fllm_ink2_clip_launch(cudaStream_t s, float *out, const float *x, const float *scale, int n_vecs, int dim, int scale_len, float threshold) {
    if (n_vecs <= 0 || dim <= 0) return 0;
    const int threads = dim <= 32 ? 32 : (dim <= 64 ? 64 : 128);
    ink2_clip_kernel<<<n_vecs, threads, 0, s>>>(out, x, scale, n_vecs, dim, scale_len, threshold);
    return fllm_check_launch("ink2_clip");
}

struct Ink2StatePtrs {
    const float *p[32];
};

template <int NQ>
__global__ void __launch_bounds__(256)
ink2_mix_fast_kernel(float *__restrict__ out, Ink2StatePtrs states, int n_states,
                     const float *__restrict__ query, int rows, int hidden, float eps) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int n4 = hidden >> 2;
    const float inv_sqrt_h = rsqrtf((float)hidden);

    __shared__ float s_inv[32];
    __shared__ float s_w[NQ * 32];
    __shared__ float s_red[2][8][NQ + 1];

    // hidden <= 3072 -> n4 <= 768 -> at most 3 float4 iterations per thread (256 threads)
    float4 q4[NQ][3];
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx = t + it * 256;
        if (idx < n4) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                q4[q][it] = __ldg(reinterpret_cast<const float4 *>(query + (size_t)q * hidden) + idx);
            }
        }
    }

    for (int s_idx = 0; s_idx < n_states; ++s_idx) {
        const float4 *src4 = reinterpret_cast<const float4 *>(states.p[s_idx] + (size_t)r * hidden);
        float ssq = 0.f;
        float dots[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) dots[q] = 0.f;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = t + it * 256;
            if (idx < n4) {
                const float4 v = __ldg(src4 + idx);
                ssq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 qv = q4[q][it];
                    dots[q] += v.x * qv.x + v.y * qv.y + v.z * qv.z + v.w * qv.w;
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
#pragma unroll
            for (int q = 0; q < NQ; ++q) dots[q] += __shfl_xor_sync(0xffffffffu, dots[q], o);
        }
        const int buf = s_idx & 1;
        if (lane == 0) {
            s_red[buf][warp][0] = ssq;
#pragma unroll
            for (int q = 0; q < NQ; ++q) s_red[buf][warp][q + 1] = dots[q];
        }
        __syncthreads();
        if (t == 0) {
            float tot_ssq = 0.f;
            float tot_d[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) tot_d[q] = 0.f;
            for (int w = 0; w < 8; ++w) {
                tot_ssq += s_red[buf][w][0];
#pragma unroll
                for (int q = 0; q < NQ; ++q) tot_d[q] += s_red[buf][w][q + 1];
            }
            const float inv = rsqrtf(tot_ssq / (float)hidden + eps);
            s_inv[s_idx] = inv;
#pragma unroll
            for (int q = 0; q < NQ; ++q) s_w[q * 32 + s_idx] = (tot_d[q] * inv) * inv_sqrt_h;
        }
    }
    __syncthreads();

    if (t < NQ) {
        const int q = t;
        float mx = -INFINITY;
        for (int s_idx = 0; s_idx < n_states; ++s_idx) mx = fmaxf(mx, s_w[q * 32 + s_idx]);
        float sum = 0.f;
        for (int s_idx = 0; s_idx < n_states; ++s_idx) {
            const float e = expf(s_w[q * 32 + s_idx] - mx);
            s_w[q * 32 + s_idx] = e;
            sum += e;
        }
        const float inv_sum = 1.f / sum;
        for (int s_idx = 0; s_idx < n_states; ++s_idx) s_w[q * 32 + s_idx] *= inv_sum * s_inv[s_idx];
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx = t + it * 256;
        if (idx < n4) {
            float4 acc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) acc[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int s_idx = 0; s_idx < n_states; ++s_idx) {
                const float4 v = __ldg(reinterpret_cast<const float4 *>(states.p[s_idx] + (size_t)r * hidden) + idx);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float w = s_w[q * 32 + s_idx];
                    acc[q].x += w * v.x;
                    acc[q].y += w * v.y;
                    acc[q].z += w * v.z;
                    acc[q].w += w * v.w;
                }
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                reinterpret_cast<float4 *>(out + ((size_t)q * rows + r) * hidden)[idx] = acc[q];
            }
        }
    }
}

__global__ void ink2_mix_kernel(float *__restrict__ out, Ink2StatePtrs states, int n_states,
                                const float *__restrict__ query, int rows, int n_queries, int hidden, float eps) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int nwarps = blockDim.x >> 5;
    const float inv_sqrt_h = rsqrtf((float)hidden);

    // supports up to 32 depth states and 4 queries per mix call cleanly in shared memory
    __shared__ float s_inv[32];
    __shared__ float s_w[4 * 32];
    __shared__ float s_red[8];

    for (int s_idx = 0; s_idx < n_states; ++s_idx) {
        const float *src = states.p[s_idx] + (size_t)r * hidden;
        float ssq = 0.f;
        for (int h = t; h < hidden; h += blockDim.x) {
            const float v = src[h];
            ssq += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        if (lane == 0) s_red[warp] = ssq;
        __syncthreads();
        if (t == 0) {
            float tot = 0.f;
            for (int w = 0; w < nwarps; ++w) tot += s_red[w];
            s_inv[s_idx] = rsqrtf(tot / (float)hidden + eps);
        }
        __syncthreads();

        const float inv = s_inv[s_idx];
        for (int q = 0; q < n_queries; ++q) {
            const float *qv = query + (size_t)q * hidden;
            float dot = 0.f;
            for (int h = t; h < hidden; h += blockDim.x) {
                dot += (src[h] * inv) * qv[h];
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) s_red[warp] = dot;
            __syncthreads();
            if (t == 0) {
                float tot = 0.f;
                for (int w = 0; w < nwarps; ++w) tot += s_red[w];
                s_w[q * 32 + s_idx] = tot * inv_sqrt_h;
            }
            __syncthreads();
        }
    }

    if (t < n_queries) {
        const int q = t;
        float mx = -INFINITY;
        for (int s_idx = 0; s_idx < n_states; ++s_idx) mx = fmaxf(mx, s_w[q * 32 + s_idx]);
        float sum = 0.f;
        for (int s_idx = 0; s_idx < n_states; ++s_idx) {
            const float e = expf(s_w[q * 32 + s_idx] - mx);
            s_w[q * 32 + s_idx] = e;
            sum += e;
        }
        const float inv_sum = 1.f / sum;
        for (int s_idx = 0; s_idx < n_states; ++s_idx) s_w[q * 32 + s_idx] *= inv_sum;
    }
    __syncthreads();

    for (int h = t; h < hidden; h += blockDim.x) {
        for (int q = 0; q < n_queries; ++q) {
            float acc = 0.f;
            for (int s_idx = 0; s_idx < n_states; ++s_idx) {
                acc += (s_w[q * 32 + s_idx] * s_inv[s_idx]) * states.p[s_idx][(size_t)r * hidden + h];
            }
            out[((size_t)q * rows + r) * hidden + h] = acc;
        }
    }
}

int fllm_ink2_mix_launch(cudaStream_t s, float *out, const float *const *states_host, int n_states, const float *query, int rows,
                         int n_queries, int hidden, float eps) {
    if (rows <= 0 || n_states <= 0 || n_queries <= 0) return 0;
    if (n_states > 32 || n_queries > 4) return fllm_set_error("ink2_mix: n_states %d > 32 or n_queries %d > 4", n_states, n_queries);
    Ink2StatePtrs ptrs{};
    for (int i = 0; i < n_states; ++i) ptrs.p[i] = states_host[i];
    if ((hidden & 3) == 0 && hidden <= 3072 &&
        ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(query)) & 15) == 0) {
        switch (n_queries) {
            case 1: ink2_mix_fast_kernel<1><<<rows, 256, 0, s>>>(out, ptrs, n_states, query, rows, hidden, eps); break;
            case 2: ink2_mix_fast_kernel<2><<<rows, 256, 0, s>>>(out, ptrs, n_states, query, rows, hidden, eps); break;
            case 3: ink2_mix_fast_kernel<3><<<rows, 256, 0, s>>>(out, ptrs, n_states, query, rows, hidden, eps); break;
            default: ink2_mix_fast_kernel<4><<<rows, 256, 0, s>>>(out, ptrs, n_states, query, rows, hidden, eps); break;
        }
        return fllm_check_launch("ink2_mix");
    }
    ink2_mix_kernel<<<rows, 256, 0, s>>>(out, ptrs, n_states, query, rows, n_queries, hidden, eps);
    return fllm_check_launch("ink2_mix");
}

__global__ void ink2_pair_norm_kernel(float *__restrict__ out, const float *__restrict__ a, const float *__restrict__ b,
                                      int rows, int hidden, float eps) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31, nwarps = blockDim.x >> 5;
    __shared__ float s_red[8];
    const float *srcs[2] = {a + (size_t)r * hidden, b + (size_t)r * hidden};
    for (int p = 0; p < 2; ++p) {
        float ssq = 0.f;
        for (int h = t; h < hidden; h += blockDim.x) {
            const float v = srcs[p][h];
            ssq += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        if (lane == 0) s_red[warp] = ssq;
        __syncthreads();
        if (t == 0) {
            float tot = 0.f;
            for (int w = 0; w < nwarps; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot / (float)hidden + eps);
        }
        __syncthreads();
        const float inv = s_red[0];
        float *dst = out + (size_t)r * (2 * hidden) + (size_t)p * hidden;
        for (int h = t; h < hidden; h += blockDim.x) {
            dst[h] = srcs[p][h] * inv;
        }
        __syncthreads();
    }
}

int fllm_ink2_pair_norm_launch(cudaStream_t s, float *out, const float *a, const float *b, int rows, int hidden, float eps) {
    if (rows <= 0 || hidden <= 0) return 0;
    ink2_pair_norm_kernel<<<rows, 256, 0, s>>>(out, a, b, rows, hidden, eps);
    return fllm_check_launch("ink2_pair_norm");
}

__global__ void ink2_blend_kernel(float *__restrict__ out, const float *__restrict__ cur, const float *__restrict__ msg,
                                  const float *__restrict__ forget, const float *__restrict__ gain, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float c = cur[i];
        out[i] = (c - tanhf(forget[i]) * c) + tanhf(gain[i]) * msg[i];
    }
}

int fllm_ink2_blend_launch(cudaStream_t s, float *out, const float *cur, const float *msg, const float *forget, const float *gain, size_t n) {
    if (n == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((n + threads - 1) / threads);
    ink2_blend_kernel<<<blocks, threads, 0, s>>>(out, cur, msg, forget, gain, n);
    return fllm_check_launch("ink2_blend");
}

// ---------------------------------------------------------------------------------------------
// Fused Inkling2 Loop Controller:
//   pair = [norm(cur), norm(msg)], gate = w_down * pair,
//   g = w_gain * gate, f = w_forget * gate, out = cur * (1 - tanh(f)) + tanh(g) * msg.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
ink2_ctrl_down_small_kernel(float *__restrict__ gate, const float *__restrict__ cur, const float *__restrict__ msg,
                            const float *__restrict__ w_down, int hidden, int rank, float eps) {
    const int r = (int)blockIdx.x;
    const int tok = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const float *cp = cur + (size_t)tok * hidden;
    const float *mp = msg + (size_t)tok * hidden;
    const float *wc = w_down + (size_t)r * (2 * hidden);
    const float *wm = wc + hidden;

    float ssc = 0.f, ssm = 0.f, dc = 0.f, dm = 0.f;
    if ((hidden & 3) == 0 && (((uintptr_t)cp | (uintptr_t)mp | (uintptr_t)wc) & 15) == 0) {
        const int n4 = hidden >> 2;
        const float4 *cp4 = reinterpret_cast<const float4 *>(cp);
        const float4 *mp4 = reinterpret_cast<const float4 *>(mp);
        const float4 *wc4 = reinterpret_cast<const float4 *>(wc);
        const float4 *wm4 = reinterpret_cast<const float4 *>(wm);
        for (int i = t; i < n4; i += 256) {
            const float4 c = __ldg(cp4 + i), m = __ldg(mp4 + i);
            const float4 ac = __ldg(wc4 + i), am = __ldg(wm4 + i);
            ssc += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            ssm += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dc += c.x * ac.x + c.y * ac.y + c.z * ac.z + c.w * ac.w;
            dm += m.x * am.x + m.y * am.y + m.z * am.z + m.w * am.w;
        }
    } else {
        for (int i = t; i < hidden; i += 256) {
            const float c = cp[i], m = mp[i];
            ssc += c * c;
            ssm += m * m;
            dc += c * wc[i];
            dm += m * wm[i];
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        ssc += __shfl_xor_sync(0xffffffffu, ssc, o);
        ssm += __shfl_xor_sync(0xffffffffu, ssm, o);
        dc += __shfl_xor_sync(0xffffffffu, dc, o);
        dm += __shfl_xor_sync(0xffffffffu, dm, o);
    }
    __shared__ float s_red[8][4];
    if (lane == 0) {
        s_red[warp][0] = ssc;
        s_red[warp][1] = ssm;
        s_red[warp][2] = dc;
        s_red[warp][3] = dm;
    }
    __syncthreads();
    if (t == 0) {
        float sc = 0.f, sm = 0.f, gc = 0.f, gm = 0.f;
        for (int w = 0; w < 8; ++w) {
            sc += s_red[w][0];
            sm += s_red[w][1];
            gc += s_red[w][2];
            gm += s_red[w][3];
        }
        gate[(size_t)tok * rank + r] = rsqrtf(sc / (float)hidden + eps) * gc + rsqrtf(sm / (float)hidden + eps) * gm;
    }
}

template <int NB>
__global__ void __launch_bounds__(128)
ink2_ctrl_up_small_kernel(float *__restrict__ out, const float *__restrict__ cur, const float *__restrict__ msg,
                          const float *__restrict__ gate, const float *__restrict__ w_gain, const float *__restrict__ w_forget,
                          int rows, int hidden, int rank) {
    __shared__ float s_gate[NB][128];
    const int n_gate = rows * rank;
    for (int i = (int)threadIdx.x; i < n_gate; i += 128) {
        s_gate[i / rank][i % rank] = __ldg(gate + i);
    }
    __syncthreads();

    const int hw = (int)threadIdx.x >> 4;
    const int sub = (int)threadIdx.x & 15;
    const int ch = (int)blockIdx.x * 8 + hw;
    if (ch >= hidden) return;

    const float4 *wg4 = reinterpret_cast<const float4 *>(w_gain + (size_t)ch * rank);
    const float4 *wf4 = reinterpret_cast<const float4 *>(w_forget + (size_t)ch * rank);
    float fg[NB], ff[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) { fg[b] = 0.f; ff[b] = 0.f; }

    const int r4 = rank >> 2;
    for (int k4 = sub; k4 < r4; k4 += 16) {
        const float4 vg = __ldg(wg4 + k4);
        const float4 vf = __ldg(wf4 + k4);
        const int k = k4 * 4;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= rows) break;
            const float *gp = s_gate[b] + k;
            fg[b] += vg.x * gp[0] + vg.y * gp[1] + vg.z * gp[2] + vg.w * gp[3];
            ff[b] += vf.x * gp[0] + vf.y * gp[1] + vf.z * gp[2] + vf.w * gp[3];
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            fg[b] += __shfl_xor_sync(0xffffffffu, fg[b], o, 16);
            ff[b] += __shfl_xor_sync(0xffffffffu, ff[b], o, 16);
        }
    }
    if (sub < rows) {
        const size_t idx = (size_t)sub * hidden + ch;
        const float c = cur[idx], m = msg[idx];
        out[idx] = (c - tanhf(ff[sub]) * c) + tanhf(fg[sub]) * m;
    }
}

__global__ void __launch_bounds__(256)
ink2_pair_inv_kernel(float *__restrict__ inv_out, const float *__restrict__ cur, const float *__restrict__ msg, int hidden, float eps) {
    const int tok = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const float *cp = cur + (size_t)tok * hidden;
    const float *mp = msg + (size_t)tok * hidden;
    float ssc = 0.f, ssm = 0.f;
    if ((hidden & 3) == 0 && (((uintptr_t)cp | (uintptr_t)mp) & 15) == 0) {
        const int n4 = hidden >> 2;
        const float4 *cp4 = reinterpret_cast<const float4 *>(cp);
        const float4 *mp4 = reinterpret_cast<const float4 *>(mp);
        for (int i = t; i < n4; i += 256) {
            const float4 c = __ldg(cp4 + i), m = __ldg(mp4 + i);
            ssc += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            ssm += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        }
    } else {
        for (int i = t; i < hidden; i += 256) {
            const float c = cp[i], m = mp[i];
            ssc += c * c;
            ssm += m * m;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        ssc += __shfl_xor_sync(0xffffffffu, ssc, o);
        ssm += __shfl_xor_sync(0xffffffffu, ssm, o);
    }
    __shared__ float s_red[8][2];
    if (lane == 0) {
        s_red[warp][0] = ssc;
        s_red[warp][1] = ssm;
    }
    __syncthreads();
    if (t == 0) {
        float sc = 0.f, sm = 0.f;
        for (int w = 0; w < 8; ++w) { sc += s_red[w][0]; sm += s_red[w][1]; }
        inv_out[(size_t)tok * 2 + 0] = rsqrtf(sc / (float)hidden + eps);
        inv_out[(size_t)tok * 2 + 1] = rsqrtf(sm / (float)hidden + eps);
    }
}

__global__ void __launch_bounds__(128)
ink2_ctrl_down_tiled_kernel(float *__restrict__ gate, const float *__restrict__ cur, const float *__restrict__ msg,
                            const float *__restrict__ w_down, const float *__restrict__ inv_cm,
                            int rows, int hidden, int rank) {
    // tile BT=16 tokens x BR=32 ranks, K-chunk BK=32 (8 float4s per row)
    constexpr int BT = 16, BR = 32, BK = 32;
    __shared__ float s_cur[BT][BK + 4];
    __shared__ float s_msg[BT][BK + 4];
    __shared__ float s_wc[BR][BK + 4];
    __shared__ float s_wm[BR][BK + 4];

    const int t = (int)threadIdx.x;
    const int r0 = (int)blockIdx.x * BR;
    const int t0 = (int)blockIdx.y * BT;

    // 128 threads compute 16 x 32 = 512 outputs -> 4 outputs per thread: token = t & 15, r_grp = t >> 4 (0..7 -> r = r_grp*4 .. +3)
    const int my_t = t & 15;
    const int my_rg = t >> 4;
    float ac[4] = {0.f, 0.f, 0.f, 0.f};
    float am[4] = {0.f, 0.f, 0.f, 0.f};

    // load map for s_cur/s_msg: 16 rows x 8 float4 = 128 float4s (1 per thread)
    const int xt = t >> 3, xk = (t & 7) << 2;
    // load map for s_wc/s_wm: 32 rows x 8 float4 = 256 float4s (2 per thread: row = t>>3 (0..15) and +16)
    const int wr0 = t >> 3, wk = (t & 7) << 2;

    for (int k0 = 0; k0 < hidden; k0 += BK) {
        if (t0 + xt < rows && k0 + xk < hidden) {
            const float4 c = __ldg(reinterpret_cast<const float4 *>(cur + (size_t)(t0 + xt) * hidden + k0 + xk));
            const float4 m = __ldg(reinterpret_cast<const float4 *>(msg + (size_t)(t0 + xt) * hidden + k0 + xk));
            *reinterpret_cast<float4 *>(&s_cur[xt][xk]) = c;
            *reinterpret_cast<float4 *>(&s_msg[xt][xk]) = m;
        } else {
            *reinterpret_cast<float4 *>(&s_cur[xt][xk]) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4 *>(&s_msg[xt][xk]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int sr = wr0 + s * 16;
            const int gr = r0 + sr;
            if (gr < rank && k0 + wk < hidden) {
                const float *wp = w_down + (size_t)gr * (2 * hidden) + k0 + wk;
                *reinterpret_cast<float4 *>(&s_wc[sr][wk]) = __ldg(reinterpret_cast<const float4 *>(wp));
                *reinterpret_cast<float4 *>(&s_wm[sr][wk]) = __ldg(reinterpret_cast<const float4 *>(wp + hidden));
            } else {
                *reinterpret_cast<float4 *>(&s_wc[sr][wk]) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4 *>(&s_wm[sr][wk]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float cv = s_cur[my_t][kk];
            const float mv = s_msg[my_t][kk];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int sr = my_rg * 4 + j;
                ac[j] = fmaf(cv, s_wc[sr][kk], ac[j]);
                am[j] = fmaf(mv, s_wm[sr][kk], am[j]);
            }
        }
        __syncthreads();
    }

    if (t0 + my_t < rows) {
        const float ic = inv_cm[(size_t)(t0 + my_t) * 2 + 0];
        const float im = inv_cm[(size_t)(t0 + my_t) * 2 + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = r0 + my_rg * 4 + j;
            if (gr < rank) {
                gate[(size_t)(t0 + my_t) * rank + gr] = ic * ac[j] + im * am[j];
            }
        }
    }
}

__global__ void __launch_bounds__(128)
ink2_ctrl_up_tiled_kernel(float *__restrict__ out, const float *__restrict__ cur, const float *__restrict__ msg,
                          const float *__restrict__ gate, const float *__restrict__ w_gain, const float *__restrict__ w_forget,
                          int rows, int hidden, int rank) {
    // tile BT=16 tokens x BH=32 channels, rank chunk BK=64
    constexpr int BT = 16, BH = 32, BK = 64;
    __shared__ float s_gate[BT][BK + 4];
    __shared__ float s_wg[BH][BK + 4];
    __shared__ float s_wf[BH][BK + 4];

    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;  // lane = channel offset 0..31; warp 0..3 handles 4 tokens
    const int c0 = (int)blockIdx.x * BH;
    const int t0 = (int)blockIdx.y * BT;
    const int ch = c0 + lane;

    float fg[4] = {0.f, 0.f, 0.f, 0.f};
    float ff[4] = {0.f, 0.f, 0.f, 0.f};

    // load map for s_wg/s_wf: 32 rows x 16 float4 = 512 float4s -> 4 float4s per thread (row = t>>4, k4 = t&15)
    const int wr_base = t >> 4, wk4 = (t & 15) << 2;
    // load map for s_gate: 16 rows x 16 float4 = 256 float4s -> 2 float4s per thread (gt = t>>4, gk4 = t&15)
    const int gt_base = t >> 4, gk4 = (t & 15) << 2;

    for (int k0 = 0; k0 < rank; k0 += BK) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int gt = gt_base + s * 8;
            if (t0 + gt < rows && k0 + gk4 < rank) {
                *reinterpret_cast<float4 *>(&s_gate[gt][gk4]) = __ldg(reinterpret_cast<const float4 *>(gate + (size_t)(t0 + gt) * rank + k0 + gk4));
            } else {
                *reinterpret_cast<float4 *>(&s_gate[gt][gk4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int sr = wr_base + s * 8;
            const int gc = c0 + sr;
            if (gc < hidden && k0 + wk4 < rank) {
                *reinterpret_cast<float4 *>(&s_wg[sr][wk4]) = __ldg(reinterpret_cast<const float4 *>(w_gain + (size_t)gc * rank + k0 + wk4));
                *reinterpret_cast<float4 *>(&s_wf[sr][wk4]) = __ldg(reinterpret_cast<const float4 *>(w_forget + (size_t)gc * rank + k0 + wk4));
            } else {
                *reinterpret_cast<float4 *>(&s_wg[sr][wk4]) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4 *>(&s_wf[sr][wk4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();
        const int klim = min(BK, rank - k0);
        for (int kk = 0; kk < klim; ++kk) {
            const float vg = s_wg[lane][kk];
            const float vf = s_wf[lane][kk];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gtok = s_gate[warp * 4 + j][kk];
                fg[j] = fmaf(vg, gtok, fg[j]);
                ff[j] = fmaf(vf, gtok, ff[j]);
            }
        }
        __syncthreads();
    }

    if (ch < hidden) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tok = t0 + warp * 4 + j;
            if (tok < rows) {
                const size_t idx = (size_t)tok * hidden + ch;
                const float c = cur[idx], m = msg[idx];
                out[idx] = (c - tanhf(ff[j]) * c) + tanhf(fg[j]) * m;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
ink2_ctrl_up_generic_kernel(float *__restrict__ out, const float *__restrict__ cur, const float *__restrict__ msg,
                            const float *__restrict__ gate, const float *__restrict__ w_gain, const float *__restrict__ w_forget,
                            int rows, int hidden, int rank) {
    const int ch = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = (int)blockIdx.y;
    if (ch >= hidden || tok >= rows) return;
    const float *gp = gate + (size_t)tok * rank;
    const float *wg = w_gain + (size_t)ch * rank;
    const float *wf = w_forget + (size_t)ch * rank;
    float g = 0.f, f = 0.f;
    for (int k = 0; k < rank; ++k) {
        const float gk = gp[k];
        g += wg[k] * gk;
        f += wf[k] * gk;
    }
    const size_t idx = (size_t)tok * hidden + ch;
    const float c = cur[idx], m = msg[idx];
    out[idx] = (c - tanhf(f) * c) + tanhf(g) * m;
}

int fllm_ink2_loop_ctrl_launch(cudaStream_t s, float *out, const float *cur, const float *msg,
                               const float *w_down, const float *w_gain, const float *w_forget,
                               float *work, int rows, int hidden, int rank, float eps) {
    if (rows <= 0 || hidden <= 0 || rank <= 0) return 0;
    float *gate = work;
    float *inv_cm = work + (size_t)rows * rank;
    const bool aligned = ((hidden & 3) == 0) && ((rank & 3) == 0) &&
                         (((uintptr_t)cur | (uintptr_t)msg | (uintptr_t)w_down | (uintptr_t)w_gain | (uintptr_t)w_forget | (uintptr_t)work | (uintptr_t)out) & 15) == 0;
    if (rows <= 8) {
        ink2_ctrl_down_small_kernel<<<dim3(rank, rows), 256, 0, s>>>(gate, cur, msg, w_down, hidden, rank, eps);
        if (aligned && rank <= 128) {
            const dim3 g((hidden + 7) / 8, 1);
            if (rows == 1) ink2_ctrl_up_small_kernel<1><<<g, 128, 0, s>>>(out, cur, msg, gate, w_gain, w_forget, rows, hidden, rank);
            else if (rows <= 4) ink2_ctrl_up_small_kernel<4><<<g, 128, 0, s>>>(out, cur, msg, gate, w_gain, w_forget, rows, hidden, rank);
            else ink2_ctrl_up_small_kernel<8><<<g, 128, 0, s>>>(out, cur, msg, gate, w_gain, w_forget, rows, hidden, rank);
        } else {
            ink2_ctrl_up_generic_kernel<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(out, cur, msg, gate, w_gain, w_forget, rows, hidden, rank);
        }
        return fllm_check_launch("ink2_loop_ctrl");
    }
    if (aligned) {
        ink2_pair_inv_kernel<<<rows, 256, 0, s>>>(inv_cm, cur, msg, hidden, eps);
        ink2_ctrl_down_tiled_kernel<<<dim3((rank + 31) / 32, (rows + 15) / 16), 128, 0, s>>>(gate, cur, msg, w_down, inv_cm, rows, hidden, rank);
        ink2_ctrl_up_tiled_kernel<<<dim3((hidden + 31) / 32, (rows + 15) / 16), 128, 0, s>>>(out, cur, msg, gate, w_gain, w_forget, rows, hidden, rank);
    } else {
        ink2_ctrl_down_small_kernel<<<dim3(rank, rows), 256, 0, s>>>(gate, cur, msg, w_down, hidden, rank, eps);
        ink2_ctrl_up_generic_kernel<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(out, cur, msg, gate, w_gain, w_forget, rows, hidden, rank);
    }
    return fllm_check_launch("ink2_loop_ctrl");
}


