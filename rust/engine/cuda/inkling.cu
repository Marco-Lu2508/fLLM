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
    const dim3 grid((channels + 255) / 256, nruns);
    conv_resid2_kernel<<<grid, 256, 0, s>>>(static_cast<const Ink2Run *>(runs), nruns, channels, taps, state_off, x, convw, dyn, dyn_heads, out_scale, out,
                                            ckpt_ptrs, ckpt_stride);
    return fllm_check_launch("conv_resid2");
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

