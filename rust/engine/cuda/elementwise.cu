// fLLM CUDA backend: normalisation, rotary embedding, gated activations, residual, KV writes.
#include "common.cuh"
#include "fllm_cuda_internal.h"

__device__ __forceinline__ float block_sum(float v, float *scratch) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < warps; i++) total += scratch[i];
    return total;
}

// One block per row. out = x * rsqrt(mean(x^2) + eps) * weight
// Rows of up to 8192 columns (multiple of 4) stay in registers: one read of x, one write.
__global__ void rms_norm_kernel(const float *x, const float *w, float *out, int cols, float eps) {
    __shared__ float scratch[32];
    const float *xr = x + (size_t)blockIdx.x * cols;
    float *orow = out + (size_t)blockIdx.x * cols;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum = fmaf(xr[c], xr[c], sum);
    const float total = block_sum(sum, scratch);
    const float inv = 1.0f / sqrtf(total / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) orow[c] = xr[c] * (inv * w[c]);
}

template <int PER>
__global__ void __launch_bounds__(256) rms_norm_vec_kernel(const float *x, const float *w, float *out, int cols4,
                                                           float eps, float inv_cols) {
    __shared__ float scratch[32];
    const float4 *xr = reinterpret_cast<const float4 *>(x) + (size_t)blockIdx.x * cols4;
    float4 *orow = reinterpret_cast<float4 *>(out) + (size_t)blockIdx.x * cols4;
    const float4 *w4 = reinterpret_cast<const float4 *>(w);
    float4 v[PER];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        v[i] = c < cols4 ? xr[c] : make_float4(0.f, 0.f, 0.f, 0.f);
        sum = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, sum))));
    }
    const float total = block_sum(sum, scratch);
    const float inv = 1.0f / sqrtf(total * inv_cols + eps);
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        if (c < cols4) {
            const float4 g = __ldg(w4 + c);
            orow[c] = make_float4(v[i].x * (inv * g.x), v[i].y * (inv * g.y), v[i].z * (inv * g.z), v[i].w * (inv * g.w));
        }
    }
}
// One block per (row, group).
__global__ void rms_norm_grouped_kernel(const float *x, const float *w, float *out, int cols, int groups, int group_size, float eps) {
    __shared__ float scratch[32];
    const int r = blockIdx.x / groups;
    const int g = blockIdx.x % groups;
    const float *xr = x + (size_t)r * cols + (size_t)g * group_size;
    const float *wr = w + (size_t)g * group_size;
    float *orow = out + (size_t)r * cols + (size_t)g * group_size;
    float sum = 0.f;
    for (int c = threadIdx.x; c < group_size; c += blockDim.x) sum = fmaf(xr[c], xr[c], sum);
    const float total = block_sum(sum, scratch);
    const float inv = 1.0f / sqrtf(total / (float)group_size + eps);
    for (int c = threadIdx.x; c < group_size; c += blockDim.x) orow[c] = xr[c] * (inv * wr[c]);
}

template <int PER>
__global__ void __launch_bounds__(256) rms_norm_grouped_vec_kernel(const float *x, const float *w, float *out,
                                                                   int cols4, int groups, int group_size4,
                                                                   float eps, float inv_group_size) {
    __shared__ float scratch[32];
    const int r = blockIdx.x / groups;
    const int g = blockIdx.x % groups;
    const float4 *xr = reinterpret_cast<const float4 *>(x) + (size_t)r * cols4 + (size_t)g * group_size4;
    const float4 *wr = reinterpret_cast<const float4 *>(w) + (size_t)g * group_size4;
    float4 *orow = reinterpret_cast<float4 *>(out) + (size_t)r * cols4 + (size_t)g * group_size4;
    float4 v[PER];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        v[i] = c < group_size4 ? xr[c] : make_float4(0.f, 0.f, 0.f, 0.f);
        sum = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, sum))));
    }
    const float total = block_sum(sum, scratch);
    const float inv = 1.0f / sqrtf(total * inv_group_size + eps);
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        if (c < group_size4) {
            const float4 gw = __ldg(wr + c);
            orow[c] = make_float4(v[i].x * (inv * gw.x), v[i].y * (inv * gw.y), v[i].z * (inv * gw.z), v[i].w * (inv * gw.w));
        }
    }
}


// Prompt batches: rms_norm_vec_kernel with two additions that fold the neighbouring elementwise kernels into the norm pass (what vLLM's
// fused_add_rms_norm does). With ADD the input is the residual stream that a Marlin GEMM leaves pending, x += scale * (y16 + bias)
// (the arithmetic of f16_to_f32_acc_kernel), and the sum is written back to x before it is normalised. With OUT16 the normalised row
// is also written as FP16 (the conversion kernel of the next Marlin GEMM, __floats2half2_rn of the stored FP32 value). The reduction
// order is that of rms_norm_vec_kernel, so the results are bit-identical to the separate kernels.
template <int PER, bool ADD, bool OUT16>
__global__ void __launch_bounds__(256) rms_norm_prompt_kernel(const __half2 *__restrict__ y16, const float *__restrict__ bias, float *x,
                                                              float scale, const float *__restrict__ w, float *out,
                                                              __half2 *__restrict__ out16, int cols4, float eps, float inv_cols) {
    __shared__ float scratch[32];
    float4 *xr = reinterpret_cast<float4 *>(x) + (size_t)blockIdx.x * cols4;
    float4 *orow = reinterpret_cast<float4 *>(out) + (size_t)blockIdx.x * cols4;
    const float4 *w4 = reinterpret_cast<const float4 *>(w);
    float4 v[PER];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        if (c < cols4) {
            v[i] = xr[c];
            if constexpr (ADD) {
                const size_t k = (size_t)blockIdx.x * cols4 + c;
                const float2 a = __half22float2(y16[2 * k]), b = __half22float2(y16[2 * k + 1]);
                float4 r = make_float4(a.x, a.y, b.x, b.y);
                if (bias) {
                    r.x += bias[4 * c];
                    r.y += bias[4 * c + 1];
                    r.z += bias[4 * c + 2];
                    r.w += bias[4 * c + 3];
                }
                v[i].x += scale * r.x;
                v[i].y += scale * r.y;
                v[i].z += scale * r.z;
                v[i].w += scale * r.w;
                xr[c] = v[i];
            }
        } else {
            v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        sum = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, sum))));
    }
    const float total = block_sum(sum, scratch);
    const float inv = 1.0f / sqrtf(total * inv_cols + eps);
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        if (c < cols4) {
            const float4 g = __ldg(w4 + c);
            const float4 o = make_float4(v[i].x * (inv * g.x), v[i].y * (inv * g.y), v[i].z * (inv * g.z), v[i].w * (inv * g.w));
            orow[c] = o;
            if constexpr (OUT16) {
                const size_t k = (size_t)blockIdx.x * cols4 + c;
                out16[2 * k] = __floats2half2_rn(o.x, o.y);
                out16[2 * k + 1] = __floats2half2_rn(o.z, o.w);
            }
        }
    }
}

// out = (x - mean) * rsqrt(var + eps) * weight + bias, biased variance (matches the CPU backend).
__global__ void layer_norm_kernel(const float *x, const float *w, const float *b, float *out, int cols, float eps) {
    __shared__ float scratch[32];
    const float *xr = x + (size_t)blockIdx.x * cols;
    float *orow = out + (size_t)blockIdx.x * cols;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += xr[c];
    const float mean = block_sum(sum, scratch) / (float)cols;
    float sq = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sq += (xr[c] - mean) * (xr[c] - mean);
    const float var = block_sum(sq, scratch) / (float)cols;
    const float inv = 1.0f / sqrtf(var + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        orow[c] = (xr[c] - mean) * inv * w[c] + (b ? b[c] : 0.f);
}

__global__ void glu_kernel(const float *gate, const float *up, float *out, size_t count, int mode) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = fllm_glu(gate[i], up[i], mode);
    }
}

// out = glu(gate, up) of FP16 gate and up, two values per thread (count is even)
__global__ void glu_f16_kernel(const __half2 *gate, const __half2 *up, float2 *out, size_t pairs, int mode) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += (size_t)gridDim.x * blockDim.x) {
        const float2 g = __half22float2(gate[i]), u = __half22float2(up[i]);
        out[i] = make_float2(fllm_glu(g.x, u.x, mode), fllm_glu(g.y, u.y, mode));
    }
}

__global__ void residual_kernel(float *x, const float *res, size_t count, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
        x[i] = x[i] + res[i] * scale;
}

// One thread rotates one pair. Query heads first, then key heads.
__global__ void rope_kernel(float *q, float *k, const int32_t *pos, const float *cs, const float *sn, int rows,
                            int heads, int kv_heads, int dim, int half_, int neox) {
    const int per_row = (heads + kv_heads) * half_;
    const size_t total = (size_t)rows * per_row;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / per_row), rem = (int)(i % per_row);
        const int h = rem / half_, d = rem % half_;
        const int p = pos[r];
        const float c = cs[(size_t)p * half_ + d], s = sn[(size_t)p * half_ + d];
        const int ia = neox ? d : 2 * d, ib = neox ? d + half_ : 2 * d + 1;
        if (h < heads) {
            float *base = q + ((size_t)r * heads + h) * dim;
            const float a = base[ia], b = base[ib];
            float ra, rb;
            rope_pair(a, b, c, s, ra, rb);
            base[ia] = ra;
            base[ib] = rb;
        } else {
            float *base = k + ((size_t)r * kv_heads + (h - heads)) * dim;
            const float a = base[ia], b = base[ib];
            float ra, rb;
            rope_pair(a, b, c, s, ra, rb);
            base[ia] = ra;
            base[ib] = rb;
        }
    }
}

// KV cache write. f16: one value per thread. q8: one thread per group of `group` values:
// d = amax / 127, scale = f16(d), q = round-half-away(x / d) clamped to +-127 (CPU encoder).
__global__ void kv_write_f16_kernel(const float *src, uint16_t *pool, const int32_t *slots, int rows, int kv) {
    const size_t total = (size_t)rows * kv;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const size_t slot = (size_t)slots[i / kv];
        pool[slot * kv + i % kv] = f2h_bits(src[i]);
    }
}

__global__ void kv_write_q8_kernel(const float *src, uint16_t *pool, const int32_t *slots, int rows, int kv,
                                   int group, int scale_base_words) {
    const int groups = kv / group;
    const size_t total = (size_t)rows * groups;
    int8_t *qbytes = reinterpret_cast<int8_t *>(pool);
    uint16_t *scales = pool + scale_base_words;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / groups), g = (int)(i % groups);
        const size_t slot = (size_t)slots[r];
        const float *s = src + (size_t)r * kv + (size_t)g * group;
        float amax = 0.f;
        for (int j = 0; j < group; j++) amax = fmaxf(amax, fabsf(s[j]));
        const float d = amax / 127.0f;
        scales[slot * groups + g] = f2h_bits(d);
        int8_t *dst = qbytes + slot * kv + (size_t)g * group;
        for (int j = 0; j < group; j++) {
            float q = 0.f;
            if (d != 0.f) {
                const float t = s[j] / d;
                q = fminf(fmaxf(copysignf(floorf(fabsf(t) + 0.5f), t), -127.f), 127.f);
            }
            dst[j] = (int8_t)(int)q;
        }
    }
}

// The norm of an image block together with the step behind it, in one pass over the memory. Every block takes NT_ROWS rows, so the vectors that belong to
// the columns (weight, scale, shift, gate) are read and the tanh is computed once for all of them.
//   THEN 0: out = norm(x) * (1 + a) + b      THEN 1: out += tanh(a) * norm(x)      THEN 2: out += a * norm(x)
// norm: x * w / rms, or with LN (x - mean) / std without weights.
constexpr int NT_ROWS = 8;
static __device__ __forceinline__ float nt_tanh(float v) {  // to float precision, see tanh_precise in api.cu
    const float e = expm1f(2.0f * fminf(fmaxf(v, -9.0f), 9.0f));
    return e / (e + 2.0f);
}
template <int PER, bool LN, int THEN>
__global__ void __launch_bounds__(256) norm_then_kernel(const float4 *__restrict__ x, const float4 *__restrict__ w, const float4 *__restrict__ a,
                                                        const float4 *__restrict__ b, float4 *out, int rows, int cols4, float eps, float inv_cols) {
    __shared__ float scratch[32];
    float4 f[PER], add[PER];  // factor and offset of the columns of this thread
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = threadIdx.x + i * 256;
        f[i] = add[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c >= cols4) continue;
        const float4 g = a[c];
        f[i] = THEN == 1 ? make_float4(nt_tanh(g.x), nt_tanh(g.y), nt_tanh(g.z), nt_tanh(g.w))
               : THEN == 2 ? g
                           : make_float4(1.f + g.x, 1.f + g.y, 1.f + g.z, 1.f + g.w);
        if (!LN) {
            const float4 k = w[c];
            f[i] = make_float4(f[i].x * k.x, f[i].y * k.y, f[i].z * k.z, f[i].w * k.w);
        }
        if (THEN == 0 && b) add[i] = b[c];
    }
    for (int r = blockIdx.x * NT_ROWS; r < rows && r < (int)(blockIdx.x + 1) * NT_ROWS; r++) {
        const float4 *xr = x + (size_t)r * cols4;
        float4 *orow = out + (size_t)r * cols4;
        float4 v[PER];
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = threadIdx.x + i * 256;
            v[i] = c < cols4 ? xr[c] : make_float4(0.f, 0.f, 0.f, 0.f);
            if (LN) sum += v[i].x + v[i].y + v[i].z + v[i].w;
            else sum = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, sum))));
        }
        float total = block_sum(sum, scratch);  // (it waits for all threads before it writes: the scratch of the last row is free then)
        if (LN) {
            const float mean = total * inv_cols;
            sum = 0.f;
#pragma unroll
            for (int i = 0; i < PER; i++) {
                if (threadIdx.x + i * 256 >= cols4) continue;
                v[i] = make_float4(v[i].x - mean, v[i].y - mean, v[i].z - mean, v[i].w - mean);
                sum = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, sum))));
            }
            total = block_sum(sum, scratch);
        }
        const float inv = 1.0f / sqrtf(total * inv_cols + eps);
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = threadIdx.x + i * 256;
            if (c >= cols4) continue;
            const float4 o = THEN >= 1 ? orow[c] : add[i];
            orow[c] = make_float4(fmaf(v[i].x * inv, f[i].x, o.x), fmaf(v[i].y * inv, f[i].y, o.y), fmaf(v[i].z * inv, f[i].z, o.z),
                                  fmaf(v[i].w * inv, f[i].w, o.w));
        }
    }
}

// RMS norm of every head vector (at most 128 values) and its rotation in adjacent pairs: one warp per vector.
__global__ void __launch_bounds__(256) norm_rope_kernel(const float4 *__restrict__ x, const float4 *__restrict__ w, float4 *__restrict__ out,
                                                        const int32_t *__restrict__ pos, const float2 *__restrict__ cs, const float2 *__restrict__ sn,
                                                        size_t vectors, int heads, int dim4, float eps, float inv_dim) {
    const int lane = threadIdx.x & 31;
    const bool in = lane < dim4;
    const float4 g = in ? w[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5); i < vectors; i += (size_t)gridDim.x * 8) {
        const float4 v = in ? x[i * dim4 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        const float total = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float inv = 1.0f / sqrtf(total * inv_dim + eps);
        if (!in) continue;
        const size_t t = (size_t)pos[i / heads] * dim4 + lane;
        const float2 c = cs[t], s = sn[t];
        float4 o;
        rope_pair(v.x * (inv * g.x), v.y * (inv * g.y), c.x, s.x, o.x, o.y);
        rope_pair(v.z * (inv * g.z), v.w * (inv * g.w), c.y, s.y, o.z, o.w);
        out[i * dim4 + lane] = o;
    }
}

// out[r] = [a[r], gelu_tanh(b[r])]
__global__ void concat_gelu_kernel(const float4 *__restrict__ a, const float4 *__restrict__ b, float4 *__restrict__ out, size_t rows, int a4, int b4) {
    const int cols = a4 + b4;
    const size_t total = rows * cols;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / cols;
        const int c = (int)(i - r * cols);
        if (c < a4) {
            out[i] = a[r * a4 + c];
        } else {
            const float4 v = b[r * b4 + (c - a4)];
            out[i] = make_float4(fllm_glu(v.x, 1.f, 1), fllm_glu(v.y, 1.f, 1), fllm_glu(v.z, 1.f, 1),
                                 fllm_glu(v.w, 1.f, 1));
        }
    }
}

static unsigned grid_for(size_t n, int block) {
    size_t g = (n + block - 1) / block;
    return (unsigned)(g > 65535 ? 65535 : (g == 0 ? 1 : g));
}

// (-1: operands that the vector kernels do not take, nothing was launched)
int fllm_norm_then_launch(cudaStream_t s, const float *x, const float *w, const float *a, const float *b, float *out, int rows, int cols, float eps,
                          bool layer_norm, int gate_mode) {
    if (rows <= 0) return 0;
    const uintptr_t all = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
                          reinterpret_cast<uintptr_t>(out);
    if (all % 16 != 0 || cols % 4 != 0 || cols > 4096 || (!layer_norm && !w) || gate_mode < 0 || gate_mode > 2) return -1;
#define FLLM_NORM_THEN(LN, THEN)                                                                                                                            \
    norm_then_kernel<4, LN, THEN><<<(rows + NT_ROWS - 1) / NT_ROWS, 256, 0, s>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<const float4 *>(w), \
                                                                                 reinterpret_cast<const float4 *>(a), reinterpret_cast<const float4 *>(b), \
                                                                                 reinterpret_cast<float4 *>(out), rows, cols / 4, eps, 1.0f / (float)cols)
    if (layer_norm) {
        if (gate_mode == 1) FLLM_NORM_THEN(true, 1);
        else if (gate_mode == 2) FLLM_NORM_THEN(true, 2);
        else FLLM_NORM_THEN(true, 0);
    } else {
        if (gate_mode == 1) FLLM_NORM_THEN(false, 1);
        else if (gate_mode == 2) FLLM_NORM_THEN(false, 2);
        else FLLM_NORM_THEN(false, 0);
    }
#undef FLLM_NORM_THEN
    return fllm_check_launch(gate_mode == 0 ? "norm+modulate" : "norm+gate");
}
int fllm_norm_rope_launch(cudaStream_t s, const float *x, const float *w, float *out, const int32_t *pos, const float *cs, const float *sn, int rows,
                          int heads, int dim, float eps) {
    if (rows <= 0) return 0;
    const size_t vectors = (size_t)rows * heads;
    norm_rope_kernel<<<grid_for(vectors, 8), 256, 0, s>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<const float4 *>(w), reinterpret_cast<float4 *>(out),
                                                          pos, reinterpret_cast<const float2 *>(cs), reinterpret_cast<const float2 *>(sn), vectors, heads,
                                                          dim / 4, eps, 1.0f / (float)dim);
    return fllm_check_launch("norm+rope");
}
int fllm_concat_gelu_launch(cudaStream_t s, const float *a, const float *b, float *out, int rows, int a_cols, int b_cols) {
    if (rows <= 0) return 0;
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) % 16 != 0 || a_cols % 4 != 0 || b_cols % 4 != 0) return -1;
    concat_gelu_kernel<<<grid_for((size_t)rows * (a_cols + b_cols) / 4, 256), 256, 0, s>>>(reinterpret_cast<const float4 *>(a), reinterpret_cast<const float4 *>(b),
                                                                                          reinterpret_cast<float4 *>(out), (size_t)rows, a_cols / 4, b_cols / 4);
    return fllm_check_launch("concat+gelu");
}

int fllm_rms_norm_launch(cudaStream_t s, const float *x, const float *w, float *out, int rows, int cols, float eps) {
    if (rows <= 0) return 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
                          reinterpret_cast<uintptr_t>(out)) % 16 == 0;
    if (aligned && cols % 4 == 0 && cols <= 8192) {
        const int c4 = cols / 4;
        if (c4 <= 1024) rms_norm_vec_kernel<4><<<rows, 256, 0, s>>>(x, w, out, c4, eps, 1.0f / (float)cols);
        else rms_norm_vec_kernel<8><<<rows, 256, 0, s>>>(x, w, out, c4, eps, 1.0f / (float)cols);
    } else {
        rms_norm_kernel<<<rows, 256, 0, s>>>(x, w, out, cols, eps);
    }
    return fllm_check_launch("rms_norm");
}
int fllm_rms_norm_grouped_launch(cudaStream_t s, const float *x, const float *w, float *out, int rows, int cols, int groups, float eps) {
    if (rows <= 0) return 0;
    if (groups <= 0 || cols <= 0 || cols % groups != 0) return fllm_set_error("rms_norm_grouped: invalid dimensions");
    if (groups == 1) return fllm_rms_norm_launch(s, x, w, out, rows, cols, eps);
    const int group_size = cols / groups;
    const unsigned total_blocks = (unsigned)(rows * groups);
    const bool aligned = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
                          reinterpret_cast<uintptr_t>(out)) % 16 == 0;
    if (aligned && cols % 4 == 0 && group_size % 4 == 0 && group_size <= 8192) {
        const int gs4 = group_size / 4;
        const int cols4 = cols / 4;
        const float inv_gs = 1.0f / (float)group_size;
        if (gs4 <= 1024) rms_norm_grouped_vec_kernel<4><<<total_blocks, 256, 0, s>>>(x, w, out, cols4, groups, gs4, eps, inv_gs);
        else rms_norm_grouped_vec_kernel<8><<<total_blocks, 256, 0, s>>>(x, w, out, cols4, groups, gs4, eps, inv_gs);
    } else {
        rms_norm_grouped_kernel<<<total_blocks, 256, 0, s>>>(x, w, out, cols, groups, group_size, eps);
    }
    return fllm_check_launch("rms_norm_grouped");
}

// Can fllm_rms_norm_prompt_launch run these operands (the vectorised norm kernel's conditions)?
bool fllm_rms_norm_prompt_ok(const float *x, const float *w, const float *out, int cols) {
    return (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) % 16 == 0 && cols % 4 == 0 &&
           cols <= 8192;
}
// rms_norm of `rows` rows of x (see rms_norm_prompt_kernel). `y16` != null: x += scale * (y16 + bias) first (written back to x).
// `out16` != null: the normalised rows are also written as FP16.
int fllm_rms_norm_prompt_launch(cudaStream_t s, const void *y16, const float *bias, float scale, float *x, const float *w, float *out,
                                void *out16, int rows, int cols, float eps) {
    if (rows <= 0) return 0;
    if (!fllm_rms_norm_prompt_ok(x, w, out, cols)) return fllm_set_error("rms_norm_prompt: unsupported operands");
    const int c4 = cols / 4;
    const float inv_cols = 1.0f / (float)cols;
    const __half2 *yh = static_cast<const __half2 *>(y16);
    __half2 *oh = static_cast<__half2 *>(out16);
#define FLLM_NORM_PROMPT(PER, ADD, OUT16) \
    rms_norm_prompt_kernel<PER, ADD, OUT16><<<rows, 256, 0, s>>>(yh, bias, x, scale, w, out, oh, c4, eps, inv_cols)
    if (c4 <= 1024) {
        if (y16) { if (out16) FLLM_NORM_PROMPT(4, true, true); else FLLM_NORM_PROMPT(4, true, false); }
        else { if (out16) FLLM_NORM_PROMPT(4, false, true); else FLLM_NORM_PROMPT(4, false, false); }
    } else {
        if (y16) { if (out16) FLLM_NORM_PROMPT(8, true, true); else FLLM_NORM_PROMPT(8, true, false); }
        else { if (out16) FLLM_NORM_PROMPT(8, false, true); else FLLM_NORM_PROMPT(8, false, false); }
    }
#undef FLLM_NORM_PROMPT
    return fllm_check_launch("rms_norm_prompt");
}
int fllm_layer_norm_launch(cudaStream_t s, const float *x, const float *w, const float *b, float *out, int rows,
                           int cols, float eps) {
    if (rows <= 0) return 0;
    layer_norm_kernel<<<rows, 256, 0, s>>>(x, w, b, out, cols, eps);
    return fllm_check_launch("layer_norm");
}
// Greedy sampling on the device (vLLM: Sampler.greedy_sample = logits.argmax(dim=-1)): one block per row, the first index of the
// largest value wins, NaN never does.
__global__ void argmax_rows_kernel(const float *__restrict__ logits, int vocab, int *__restrict__ out) {
    __shared__ float sval[1024];
    __shared__ int sidx[1024];
    const float *row = logits + (size_t)blockIdx.x * vocab;
    float best = -INFINITY;
    int besti = 0;
    if ((vocab & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
        // 16-byte loads: a thread takes four neighbours at a time (the first of equal values wins within a thread as well)
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        for (int i = threadIdx.x; i < (vocab >> 2); i += blockDim.x) {
            const float4 v = row4[i];
            const int base = i << 2;
            if (v.x > best) { best = v.x; besti = base; }
            if (v.y > best) { best = v.y; besti = base + 1; }
            if (v.z > best) { best = v.z; besti = base + 2; }
            if (v.w > best) { best = v.w; besti = base + 3; }
        }
    } else {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const float v = row[i];
            if (v > best) {
                best = v;
                besti = i;
            }
        }
    }
    sval[threadIdx.x] = best;
    sidx[threadIdx.x] = besti;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = sval[threadIdx.x + stride];
            const int oi = sidx[threadIdx.x + stride];
            if (ov > sval[threadIdx.x] || (ov == sval[threadIdx.x] && oi < sidx[threadIdx.x])) {
                sval[threadIdx.x] = ov;
                sidx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sidx[0];
}
int fllm_argmax_launch(cudaStream_t s, const float *logits, int rows, int vocab, int *out) {
    argmax_rows_kernel<<<rows, 1024, 0, s>>>(logits, vocab, out);
    return fllm_check_launch("argmax");
}

// Greedy choice with its plain-softmax probability: one block per row. The block first finds the
// maximum (the first index wins a tie, NaN never wins, as in the argmax kernel), then sums
// exp(value - maximum) over the row, one partial sum per thread, reduced in shared memory. The
// order of the f32 sum differs from the host, so the probability can differ in the last bits.
// A row with a NaN gets probability 0.
__global__ void argmax_prob_rows_kernel(const float *__restrict__ logits, int vocab, int *__restrict__ out_ids, float *__restrict__ out_probs) {
    __shared__ float sval[1024];
    __shared__ int sidx[1024];
    __shared__ float ssum[1024];
    const float *row = logits + (size_t)blockIdx.x * vocab;
    float best = -INFINITY;
    int besti = 0;
    if ((vocab & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        for (int i = threadIdx.x; i < (vocab >> 2); i += blockDim.x) {
            const float4 v = row4[i];
            const int base = i << 2;
            if (v.x > best) { best = v.x; besti = base; }
            if (v.y > best) { best = v.y; besti = base + 1; }
            if (v.z > best) { best = v.z; besti = base + 2; }
            if (v.w > best) { best = v.w; besti = base + 3; }
        }
    } else {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const float v = row[i];
            if (v > best) {
                best = v;
                besti = i;
            }
        }
    }
    sval[threadIdx.x] = best;
    sidx[threadIdx.x] = besti;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = sval[threadIdx.x + stride];
            const int oi = sidx[threadIdx.x + stride];
            if (ov > sval[threadIdx.x] || (ov == sval[threadIdx.x] && oi < sidx[threadIdx.x])) {
                sval[threadIdx.x] = ov;
                sidx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    const float peak = sval[0];
    const int peak_i = sidx[0];
    float local = 0.0f;
    if ((vocab & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        for (int i = threadIdx.x; i < (vocab >> 2); i += blockDim.x) {
            const float4 v = row4[i];
            local += expf(v.x - peak) + expf(v.y - peak) + expf(v.z - peak) + expf(v.w - peak);
        }
    } else {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) local += expf(row[i] - peak);
    }
    ssum[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_ids[blockIdx.x] = peak_i;
        const float total = ssum[0];
        out_probs[blockIdx.x] = (total > 0.0f && isfinite(total)) ? 1.0f / total : 0.0f;
    }
}

int fllm_argmax_prob_launch(cudaStream_t s, const float *logits, int rows, int vocab, int *out_ids, float *out_probs) {
    argmax_prob_rows_kernel<<<rows, 1024, 0, s>>>(logits, vocab, out_ids, out_probs);
    return fllm_check_launch("argmax_prob");
}

__global__ void dspark_gru_step_kernel(const float *__restrict__ jp_out, float *__restrict__ state, float *__restrict__ markov, int rank) {
    for (int i = (int)blockIdx.x * blockDim.x + threadIdx.x; i < rank; i += (int)gridDim.x * blockDim.x) {
        const float cand = tanhf(jp_out[rank + i]);
        const float gate = 1.f / (1.f + expf(-jp_out[i]));
        state[i] = cand + gate * (state[i] - cand);
        markov[i] = tanhf(jp_out[2 * rank + i]);
    }
}

int fllm_dspark_gru_launch(cudaStream_t s, const float *jp_out, float *state, float *markov, int rank) {
    if (rank <= 0) return 0;
    const int block = rank <= 256 ? 256 : 512;
    const unsigned grid = (unsigned)((rank + block - 1) / block);
    dspark_gru_step_kernel<<<grid, block, 0, s>>>(jp_out, state, markov, rank);
    return fllm_check_launch("dspark_gru");
}

__global__ void argmax_sum_rows_kernel(const float *__restrict__ a, const float *__restrict__ b, int vocab, int *__restrict__ out) {
    __shared__ float sval[1024];
    __shared__ int sidx[1024];
    const float *ra = a + (size_t)blockIdx.x * vocab;
    const float *rb = b + (size_t)blockIdx.x * vocab;
    float best = -INFINITY;
    int besti = 0;
    if ((vocab & 3) == 0 && (reinterpret_cast<uintptr_t>(ra) & 15) == 0 && (reinterpret_cast<uintptr_t>(rb) & 15) == 0) {
        const float4 *a4 = reinterpret_cast<const float4 *>(ra);
        const float4 *b4 = reinterpret_cast<const float4 *>(rb);
        for (int i = threadIdx.x; i < (vocab >> 2); i += blockDim.x) {
            const float4 va = a4[i];
            const float4 vb = b4[i];
            const int base = i << 2;
            const float s0 = va.x + vb.x, s1 = va.y + vb.y, s2 = va.z + vb.z, s3 = va.w + vb.w;
            if (s0 > best) { best = s0; besti = base; }
            if (s1 > best) { best = s1; besti = base + 1; }
            if (s2 > best) { best = s2; besti = base + 2; }
            if (s3 > best) { best = s3; besti = base + 3; }
        }
    } else {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const float v = ra[i] + rb[i];
            if (v > best) {
                best = v;
                besti = i;
            }
        }
    }
    sval[threadIdx.x] = best;
    sidx[threadIdx.x] = besti;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = sval[threadIdx.x + stride];
            const int oi = sidx[threadIdx.x + stride];
            if (ov > sval[threadIdx.x] || (ov == sval[threadIdx.x] && oi < sidx[threadIdx.x])) {
                sval[threadIdx.x] = ov;
                sidx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sidx[0];
}

int fllm_dspark_argmax_add_launch(cudaStream_t s, const float *a, const float *b, int vocab, int32_t *out_dev) {
    if (b) {
        argmax_sum_rows_kernel<<<1, 1024, 0, s>>>(a, b, vocab, out_dev);
        return fllm_check_launch("dspark_argmax_add");
    }
    return fllm_argmax_launch(s, a, 1, vocab, out_dev);
}

// x[r] = scale * embedding[ids[r]] for the first `real_rows` rows, token 0 for the rest (the rows that pad a decode step to its graph size). The table holds
// `table_rows` rows of `hidden` values in F32 (kind 0), F16 (kind 1) or BF16 (kind 30); the ids are on the device (the output of the sampler of the step
// before) and an id outside the table (the sampler returns -1 when its controls leave no token) reads row 0. `out_mode` is the format of the activations:
// 0 F32, 1 F16, 2 BF16 (rounded to nearest even like the host conversion; narrow values fill the first half of the buffer).
__global__ void embed_gather_kernel(const void *__restrict__ table, int kind, int table_rows, const int32_t *__restrict__ ids, void *__restrict__ x,
                                    int out_mode, int real_rows, int rows, int hidden, float scale) {
    const size_t total = (size_t)rows * hidden;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / hidden), c = (int)(i % hidden);
        size_t id = r < real_rows ? (size_t)(uint32_t)ids[r] : 0;
        if (id >= (size_t)table_rows) id = 0;
        float v;
        if (kind == 0) {
            v = static_cast<const float *>(table)[id * hidden + c];
        } else if (kind == 1) {
            v = __half2float(__ushort_as_half(static_cast<const unsigned short *>(table)[id * hidden + c]));
        } else {
            v = __uint_as_float((uint32_t)static_cast<const unsigned short *>(table)[id * hidden + c] << 16);
        }
        v *= scale;
        if (out_mode == 0) {
            static_cast<float *>(x)[i] = v;
        } else if (out_mode == 1) {
            static_cast<unsigned short *>(x)[i] = __half_as_ushort(__float2half_rn(v));
        } else {
            uint32_t u = __float_as_uint(v);
            // NaN keeps a payload bit (quiet NaN), everything else rounds to nearest even
            const uint32_t bits = (u & 0x7fffffffu) > 0x7f800000u ? ((u >> 16) | 0x40u) : ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            static_cast<unsigned short *>(x)[i] = (unsigned short)bits;
        }
    }
}
int fllm_embed_gather_launch(cudaStream_t s, const void *table, int kind, int table_rows, const int32_t *ids, void *x, int out_mode, int real_rows, int rows,
                             int hidden, float scale) {
    if (rows <= 0 || hidden <= 0) return 0;
    embed_gather_kernel<<<grid_for((size_t)rows * hidden, 256), 256, 0, s>>>(table, kind, table_rows, ids, x, out_mode, real_rows, rows, hidden, scale);
    return fllm_check_launch("embed_gather");
}

int fllm_glu_launch(cudaStream_t s, const float *gate, const float *up, float *out, size_t count, int mode) {
    if (count == 0) return 0;
    glu_kernel<<<grid_for(count, 256), 256, 0, s>>>(gate, up, out, count, mode);
    return fllm_check_launch("glu");
}
// Gated attention (Qwen3.5): the query projection holds query and gate of every head, side by side per head (llama.cpp files) or as all
// queries followed by all gates (fLLM's own conversion); attention runs on the queries and its output is multiplied by sigmoid(gate).
__global__ void split_q_gate_kernel(const float *__restrict__ qg, float *__restrict__ q, float *__restrict__ gate, size_t total, int heads,
                                    int dk, int per_head) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const size_t width = (size_t)heads * dk;
        const size_t r = i / width;
        const size_t rem = i % width;
        const size_t h = rem / dk, d = rem % dk;
        const size_t base = r * 2 * width;
        const size_t sq = per_head ? base + h * 2 * dk + d : base + h * dk + d;
        const size_t sg = per_head ? sq + dk : base + width + h * dk + d;
        q[i] = qg[sq];
        gate[i] = qg[sg];
    }
}
__global__ void sigmoid_mul_kernel(float *__restrict__ x, const float *__restrict__ g, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        x[i] *= 1.f / (1.f + expf(-g[i]));
}
int fllm_split_q_gate_launch(cudaStream_t s, const float *qg, float *q, float *gate, int rows, int heads, int dk, int per_head) {
    const size_t total = (size_t)rows * heads * dk;
    if (total == 0) return 0;
    split_q_gate_kernel<<<grid_for(total, 256), 256, 0, s>>>(qg, q, gate, total, heads, dk, per_head);
    return fllm_check_launch("split_q_gate");
}
int fllm_sigmoid_mul_launch(cudaStream_t s, float *x, const float *g, size_t n) {
    if (n == 0) return 0;
    sigmoid_mul_kernel<<<grid_for(n, 256), 256, 0, s>>>(x, g, n);
    return fllm_check_launch("sigmoid_mul");
}
int fllm_glu_launch_f16(cudaStream_t s, const void *gate16, const void *up16, float *out, size_t count, int mode) {
    if (count == 0) return 0;
    glu_f16_kernel<<<grid_for(count / 2, 256), 256, 0, s>>>(static_cast<const __half2 *>(gate16), static_cast<const __half2 *>(up16),
                                                           reinterpret_cast<float2 *>(out), count / 2, mode);
    return fllm_check_launch("glu_f16");
}
int fllm_residual_launch(cudaStream_t s, float *x, const float *res, size_t count, float scale) {
    if (count == 0) return 0;
    residual_kernel<<<grid_for(count, 256), 256, 0, s>>>(x, res, count, scale);
    return fllm_check_launch("residual");
}
// q, k and v as the Marlin GEMMs leave them (FP16, no bias) to what attention and the cache need, in one pass (vLLM runs
// rotary_embedding and reshape_and_cache as two kernels after separate conversions): bias added in FP32, q rotated into `q_out`
// (FP32, read by attention), k rotated and v copied into the f16 cache pools of the layer. Work item = one rotation pair, one
// unrotated tail element or one value element.
__global__ void rope_kv_f16_kernel(const uint16_t *q16, const uint16_t *k16, const uint16_t *v16, const float *qb, const float *kb,
                                   const float *vb, float *q_out, uint16_t *pool_k, uint16_t *pool_v, const int32_t *pos,
                                   const int32_t *slots, const float *cs, const float *sn, int rows, int heads, int kv_heads, int dk,
                                   int dv, int half_, int neox) {
    const int pairs = (heads + kv_heads) * half_;
    const int tail = dk - 2 * half_;
    const int tails = (heads + kv_heads) * tail;
    const int vcount = kv_heads * dv;
    const int per_row = pairs + tails + vcount;
    const size_t total = (size_t)rows * per_row;
    const int kv_k = kv_heads * dk, kv_v = kv_heads * dv;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / per_row);
        int rem = (int)(i % per_row);
        const size_t slot = (size_t)slots[r];
        if (rem < pairs) {
            const int h = rem / half_, d = rem % half_;
            const int p = pos[r];
            const float c = cs[(size_t)p * half_ + d], s = sn[(size_t)p * half_ + d];
            const int ia = neox ? d : 2 * d, ib = neox ? d + half_ : 2 * d + 1;
            if (h < heads) {
                const size_t base = ((size_t)r * heads + h) * dk;
                const float a = h2f_bits(q16[base + ia]) + (qb ? qb[(size_t)h * dk + ia] : 0.f);
                const float b = h2f_bits(q16[base + ib]) + (qb ? qb[(size_t)h * dk + ib] : 0.f);
                q_out[base + ia] = a * c - b * s;
                q_out[base + ib] = b * c + a * s;
            } else {
                const int hk = h - heads;
                const size_t base = ((size_t)r * kv_heads + hk) * dk;
                const float a = h2f_bits(k16[base + ia]) + (kb ? kb[(size_t)hk * dk + ia] : 0.f);
                const float b = h2f_bits(k16[base + ib]) + (kb ? kb[(size_t)hk * dk + ib] : 0.f);
                pool_k[slot * kv_k + (size_t)hk * dk + ia] = f2h_bits(a * c - b * s);
                pool_k[slot * kv_k + (size_t)hk * dk + ib] = f2h_bits(b * c + a * s);
            }
            continue;
        }
        rem -= pairs;
        if (rem < tails) {
            const int h = rem / tail, d = 2 * half_ + rem % tail;
            if (h < heads) {
                const size_t at = ((size_t)r * heads + h) * dk + d;
                q_out[at] = h2f_bits(q16[at]) + (qb ? qb[(size_t)h * dk + d] : 0.f);
            } else {
                const int hk = h - heads;
                const float v = h2f_bits(k16[((size_t)r * kv_heads + hk) * dk + d]) + (kb ? kb[(size_t)hk * dk + d] : 0.f);
                pool_k[slot * kv_k + (size_t)hk * dk + d] = f2h_bits(v);
            }
            continue;
        }
        rem -= tails;
        const float v = h2f_bits(v16[(size_t)r * kv_v + rem]) + (vb ? vb[rem] : 0.f);
        pool_v[slot * kv_v + rem] = f2h_bits(v);
    }
}
int fllm_rope_kv_f16_launch(cudaStream_t s, const uint16_t *q16, const uint16_t *k16, const uint16_t *v16, const float *qb,
                            const float *kb, const float *vb, float *q_out, uint16_t *pool_k, uint16_t *pool_v, const int32_t *pos,
                            const int32_t *slots, const float *cs, const float *sn, int rows, int heads, int kv_heads, int dk, int dv,
                            int half_, int neox) {
    const size_t total = (size_t)rows * ((size_t)(heads + kv_heads) * dk + (size_t)kv_heads * dv - (size_t)(heads + kv_heads) * half_);
    if (total == 0) return 0;
    rope_kv_f16_kernel<<<grid_for(total, 256), 256, 0, s>>>(q16, k16, v16, qb, kb, vb, q_out, pool_k, pool_v, pos, slots, cs, sn, rows,
                                                           heads, kv_heads, dk, dv, half_, neox);
    return fllm_check_launch("rope_kv");
}
int fllm_rope_launch(cudaStream_t s, float *q, float *k, const int32_t *pos, const float *cs, const float *sn, int rows,
                     int heads, int kv_heads, int dim, int half_, int neox) {
    const size_t total = (size_t)rows * (heads + kv_heads) * half_;
    if (total == 0) return 0;
    rope_kernel<<<grid_for(total, 256), 256, 0, s>>>(q, k, pos, cs, sn, rows, heads, kv_heads, dim, half_, neox);
    return fllm_check_launch("rope");
}
int fllm_kv_write_launch(cudaStream_t s, const float *src, uint16_t *pool, const int32_t *slots, int rows, int kv,
                         int kind, int group, int scale_base_words) {
    if (rows <= 0) return 0;
    if (kind == 1) {
        kv_write_f16_kernel<<<grid_for((size_t)rows * kv, 256), 256, 0, s>>>(src, pool, slots, rows, kv);
    } else {
        kv_write_q8_kernel<<<grid_for((size_t)rows * (kv / group), 128), 128, 0, s>>>(src, pool, slots, rows, kv,
                                                                                    group, scale_base_words);
    }
    return fllm_check_launch("kv_write");
}

// ---------------------------------------------------------------------------------------------
// Weights streamed from host memory arrive in the GGUF layout; two formats need their device layout (backend/cuda.rs):
// Q6_K blocks are padded from 210 to 224 bytes, Q8_0 rows become [fp16 scales][int8 quants].
// ---------------------------------------------------------------------------------------------
__global__ void repack_q6k_kernel(uint16_t *dst, const uint16_t *src, size_t words) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) {
        const size_t b = i / 112;
        const int w = (int)(i % 112);
        dst[i] = w < 105 ? src[b * 105 + w] : (uint16_t)0;
    }
}

// Q8_0 rows become [fp16 scales][int8 quants] over a width padded to 256; the padding blocks are zero.
__global__ void repack_q8_kernel(uint8_t *dst, const uint8_t *src, size_t rows, size_t nb, size_t nbp) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * nbp; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / nbp, b = i % nbp;
        uint8_t *row = dst + r * nbp * 34;
        uint16_t *dscale = reinterpret_cast<uint16_t *>(row + b * 2);
        uint16_t *q = reinterpret_cast<uint16_t *>(row + nbp * 2 + b * 32);
        if (b < nb) {
            const uint16_t *s = reinterpret_cast<const uint16_t *>(src + (r * nb + b) * 34);
            *dscale = s[0];
#pragma unroll
            for (int k = 0; k < 16; k++) q[k] = s[1 + k];
        } else {
            *dscale = 0;
#pragma unroll
            for (int k = 0; k < 16; k++) q[k] = 0;
        }
    }
}

// MXFP4 blocks [e8m0][16 bytes] become IQ4_NL-style arrays [fp16 d = 2^(e - 128)][quants] over a padded width.
__global__ void repack_mxfp4_kernel(uint8_t *dst, const uint8_t *src, size_t rows, size_t nb, size_t nbp) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * nbp; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / nbp, b = i % nbp;
        uint8_t *row = dst + r * nbp * 18;
        uint8_t *q = row + nbp * 2 + b * 16;
        if (b < nb) {
            const uint8_t *s = src + (r * nb + b) * 17;
            *reinterpret_cast<__half *>(row + b * 2) = __float2half_rn(ldexpf(1.f, (int)s[0] - 128));
#pragma unroll
            for (int k = 0; k < 16; k++) q[k] = s[1 + k];
        } else {
            *reinterpret_cast<uint16_t *>(row + b * 2) = 0;
#pragma unroll
            for (int k = 0; k < 16; k++) q[k] = 0;
        }
    }
}

int fllm_repack_launch(cudaStream_t s, void *dst, const void *src, int kind, size_t rows, size_t cols) {
    if (kind == KIND_Q6_K) {
        const size_t blocks = rows * (cols / 256), words = blocks * 112;
        repack_q6k_kernel<<<grid_for(words, 256), 256, 0, s>>>(static_cast<uint16_t *>(dst), static_cast<const uint16_t *>(src), words);
    } else if (kind == KIND_Q8_0 || kind == KIND_MXFP4) {
        const size_t nb = cols / 32, nbp = (size_t)pad256((int)cols) / 32;
        if (kind == KIND_Q8_0)
            repack_q8_kernel<<<grid_for(rows * nbp, 256), 256, 0, s>>>(static_cast<uint8_t *>(dst), static_cast<const uint8_t *>(src), rows, nb, nbp);
        else
            repack_mxfp4_kernel<<<grid_for(rows * nbp, 256), 256, 0, s>>>(static_cast<uint8_t *>(dst), static_cast<const uint8_t *>(src), rows, nb, nbp);
    } else {
        return fllm_set_error("repack: unsupported weight type %d", kind);
    }
    return fllm_check_launch("repack");
}

// ---------------------------------------------------------------------------------------------
// Row gather / weighted scatter-add for mixture-of-experts layers whose expert weights are streamed from the host.
// ---------------------------------------------------------------------------------------------
__global__ void gather_rows_kernel(float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len) {
    const size_t total = (size_t)n * row_len;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / row_len), c = (int)(i % row_len);
        const float v = src[(size_t)idx[r] * row_len + c];
        dst[i] = w ? v * w[r] : v;
    }
}

// The rows of one call have distinct destinations, so plain read-modify-write is enough.
__global__ void scatter_add_rows_kernel(float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len) {
    const size_t total = (size_t)n * row_len;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / row_len), c = (int)(i % row_len);
        dst[(size_t)idx[r] * row_len + c] += (w ? w[r] : 1.f) * src[i];
    }
}

int fllm_gather_rows_launch(cudaStream_t s, float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len) {
    const size_t total = (size_t)n * row_len;
    gather_rows_kernel<<<grid_for(total, 256), 256, 0, s>>>(dst, src, idx, w, n, row_len);
    return fllm_check_launch("gather_rows");
}
int fllm_scatter_add_rows_launch(cudaStream_t s, float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len) {
    const size_t total = (size_t)n * row_len;
    scatter_add_rows_kernel<<<grid_for(total, 256), 256, 0, s>>>(dst, src, idx, w, n, row_len);
    return fllm_check_launch("scatter_add_rows");
}

// ---------------------------------------------------------------------------------------------
// Mixture-of-experts routing on the device (softmax gating, top-k by score with ties to the lower index, optional
// renormalisation of the selected scores) and the weighted sum of the experts' outputs.
// ---------------------------------------------------------------------------------------------
__global__ void moe_route_kernel(const float *logits, int32_t *ids, float *w, int experts, int k, int normalize, float scale) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const float *l = logits + (size_t)row * experts;
    float m = -3.0e38f;
    for (int e = lane; e < experts; e += 32) m = fmaxf(m, l[e]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
    for (int e = lane; e < experts; e += 32) sum += expf(l[e] - m);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    int32_t chosen[16];
    float score[16];
    float total = 0.f;
    for (int j = 0; j < k; j++) {
        float best = -3.0e38f;
        int bi = 0x7fffffff;
        for (int e = lane; e < experts; e += 32) {
            bool taken = false;
            for (int i = 0; i < j; i++) taken |= chosen[i] == e;
            if (!taken && (l[e] > best || (l[e] == best && e < bi))) {
                best = l[e];
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ob > best || (ob == best && oi < bi)) {
                best = ob;
                bi = oi;
            }
        }
        chosen[j] = bi;
        score[j] = expf(best - m) / sum;
        total += score[j];
    }
    if (lane < k) {
        // every lane holds the full list; lane j writes entry j
        int32_t id = 0;
        float sc = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (j == lane) {
                id = chosen[j];
                sc = score[j];
            }
        ids[(size_t)row * k + lane] = id;
        w[(size_t)row * k + lane] = (normalize ? sc / total : sc) * scale;
    }
}

__global__ void moe_combine_kernel(float *out, const float *y, const float *w, int tokens, int k, int hidden) {
    const size_t total = (size_t)tokens * hidden;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(i / hidden), h = (int)(i % hidden);
        float acc = 0.f;
        for (int j = 0; j < k; j++) acc += w[(size_t)t * k + j] * y[((size_t)t * k + j) * hidden + h];
        out[i] = acc;
    }
}

int fllm_moe_route_launch(cudaStream_t s, const float *logits, int32_t *ids, float *w, int rows, int experts, int k,
                          int normalize, float scale) {
    if (k < 1 || k > 16 || experts < k) return fllm_set_error("moe_route: unsupported expert counts");
    moe_route_kernel<<<rows, 32, 0, s>>>(logits, ids, w, experts, k, normalize, scale);
    return fllm_check_launch("moe_route");
}
int fllm_moe_combine_launch(cudaStream_t s, float *out, const float *y, const float *w, int tokens, int k, int hidden) {
    const size_t total = (size_t)tokens * hidden;
    moe_combine_kernel<<<grid_for(total, 256), 256, 0, s>>>(out, y, w, tokens, k, hidden);
    return fllm_check_launch("moe_combine");
}

// gpt-oss: out = (min(g, limit) * sigmoid(alpha * min(g, limit))) * (clamp(u, -limit, limit) + 1)
__global__ void swiglu_oai_kernel(const float *gate, const float *up, float *out, size_t count, float alpha, float limit) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        const float g = fminf(gate[i], limit);
        const float u = fminf(fmaxf(up[i], -limit), limit);
        out[i] = (u + 1.f) * g / (1.f + expf(-alpha * g));
    }
}
int fllm_swiglu_oai_launch(cudaStream_t s, const float *gate, const float *up, float *out, size_t count, float alpha, float limit) {
    swiglu_oai_kernel<<<grid_for(count, 256), 256, 0, s>>>(gate, up, out, count, alpha, limit);
    return fllm_check_launch("swiglu_oai");
}
