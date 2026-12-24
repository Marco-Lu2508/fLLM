// fLLM CUDA/HIP backend: Wan video diffusion primitives (3D complex RoPE, bidirectional cross-attention,
// channel-first WanRMS_norm, causal 3D convolution with temporal feature cache, and per-token modulation).
//
// Portable across NVIDIA CUDA and AMD HIP (compiled via hip_compat.h). Every kernel uses finite sentinels
// (no INFINITY / isfinite()) so -ffast-math on HIP remains well-defined.

#include "common.cuh"
#include "fllm_cuda_internal.h"

namespace {

// 1. In-place 3D complex/pair RoPE: x [tokens, heads * head_dim], cos/sin [tokens, head_dim / 2].
__global__ void wan_rope_3d_kernel(float *__restrict__ x, const float *__restrict__ cos_t,
                                   const float *__restrict__ sin_t, int tokens, int heads, int head_dim) {
    const int half = head_dim >> 1;
    const size_t total = (size_t)tokens * heads * half;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const int i = (int)(idx % half);
        const size_t tmp = idx / half;
        const int h = (int)(tmp % heads);
        const int tok = (int)(tmp / heads);
        const float c = cos_t[(size_t)tok * half + i];
        const float s = sin_t[(size_t)tok * half + i];
        const size_t off = ((size_t)tok * heads + h) * head_dim + (size_t)(i << 1);
        const float x0 = x[off];
        const float x1 = x[off + 1];
        x[off] = x0 * c - x1 * s;
        x[off + 1] = x0 * s + x1 * c;
    }
}

// 2. Tiled online-softmax bidirectional cross-attention (q_len != kv_len, GQA/MHA, head_dim <= 256).
//    One warp per query row; BR warps cooperate to load K/V tiles of BC tokens into shared memory.
constexpr float WAN_LOG2E = 1.44269504088896340736f;

template <int BR, int BC, int MAX_D>
__global__ void __launch_bounds__(BR * FLLM_WARP) wan_attn_cross_kernel(
    const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
    float *__restrict__ out, int q_len, int kv_len, int heads, int kv_heads, int head_dim, float scale) {
    __shared__ float s_k[BC][MAX_D];
    __shared__ float s_v[BC][MAX_D];

    const int tid = threadIdx.x;
    const int warp = tid / FLLM_WARP;
    const int lane = tid % FLLM_WARP;
    const int n_threads = BR * FLLM_WARP;
    const int head_id = blockIdx.y;
    const int qi = blockIdx.x * BR + warp;
    if (head_id >= heads) return;
    const bool active = qi < q_len;
    const int kh = head_id / (heads / kv_heads);

    constexpr int REGS = (MAX_D + FLLM_WARP - 1) / FLLM_WARP;
    float q_reg[REGS];
    float acc[REGS];
    #pragma unroll
    for (int i = 0; i < REGS; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }
    const float scale_log2 = scale * WAN_LOG2E;
    if (active) {
        const size_t q_base = ((size_t)qi * heads + head_id) * head_dim;
        #pragma unroll
        for (int i = 0; i < REGS; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < head_dim) q_reg[i] = q[q_base + d] * scale_log2;
        }
    }

    float m = -1e38f;
    bool has_m = false;
    float l = 0.0f;
    const size_t kv_stride = (size_t)kv_heads * head_dim;
    const size_t kh_off = (size_t)kh * head_dim;

    for (int j0 = 0; j0 < kv_len; j0 += BC) {
        const int tile_len = (kv_len - j0 < BC) ? (kv_len - j0) : BC;
        const int total_elems = tile_len * head_dim;
        for (int idx = tid; idx < total_elems; idx += n_threads) {
            const int tj = idx / head_dim;
            const int d = idx - tj * head_dim;
            const size_t off = (size_t)(j0 + tj) * kv_stride + kh_off + d;
            s_k[tj][d] = k[off];
            s_v[tj][d] = v[off];
        }
        __syncthreads();

        if (active && tile_len > 0) {
            float scores[BC];
            float tile_max = -1e38f;
            for (int tj = 0; tj < tile_len; ++tj) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < REGS; ++i) {
                    const int d = i * FLLM_WARP + lane;
                    if (d < head_dim) dot += q_reg[i] * s_k[tj][d];
                }
                const float s = warp_sum(dot);
                scores[tj] = s;
                if (tj == 0 || s > tile_max) tile_max = s;
            }
            const float m_new = has_m ? fmaxf(m, tile_max) : tile_max;
            const float alpha = has_m ? exp2f(m - m_new) : 0.0f;
            #pragma unroll
            for (int i = 0; i < REGS; ++i) acc[i] *= alpha;
            float l_new = l * alpha;
            for (int tj = 0; tj < tile_len; ++tj) {
                const float p = exp2f(scores[tj] - m_new);
                l_new += p;
                #pragma unroll
                for (int i = 0; i < REGS; ++i) {
                    const int d = i * FLLM_WARP + lane;
                    if (d < head_dim) acc[i] += p * s_v[tj][d];
                }
            }
            m = m_new;
            has_m = true;
            l = l_new;
        }
        __syncthreads();
    }

    if (active) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t out_base = ((size_t)qi * heads + head_id) * head_dim;
        #pragma unroll
        for (int i = 0; i < REGS; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < head_dim) out[out_base + d] = acc[i] * inv_l;
        }
    }
}

// 3. WanRMS_norm (channel-first): F.normalize(x, dim=0, eps=1e-12) * sqrt(C) * gamma[c]
//    x shape: [channels, spatial] (planar C x S). One thread per spatial element.
__global__ void wan_rms_norm_channel_kernel(const float *__restrict__ x, const float *__restrict__ gamma,
                                            float *__restrict__ out, int channels, int spatial, float eps) {
    const int s = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= spatial) return;
    double sq = 0.0;
    for (int c = 0; c < channels; ++c) {
        const float v = x[(size_t)c * spatial + s];
        sq += (double)v * (double)v;
    }
    const float norm = (float)fmax(sqrt(sq), (double)eps);
    const float scale = sqrtf((float)channels) / norm;
    for (int c = 0; c < channels; ++c) {
        out[(size_t)c * spatial + s] = x[(size_t)c * spatial + s] * scale * gamma[c];
    }
}

// 5. Per-token AdaLN modulation / gated residual (Wan2.2 TI2V expand_timesteps):
//    modulate:      out[t, d] = x[t, d] * (1 + scale[t, d]) + shift[t, d]
//    gate_residual: x[t, d]  += gate[t, d] * branch[t, d]
__global__ void wan_modulate_token_kernel(float *__restrict__ out, const float *__restrict__ x,
                                          const float *__restrict__ scale, const float *__restrict__ shift,
                                          size_t count) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = x[i] * (1.0f + scale[i]) + shift[i];
    }
}

__global__ void wan_gate_residual_token_kernel(float *__restrict__ x, const float *__restrict__ branch,
                                               const float *__restrict__ gate, size_t count) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        x[i] += branch[i] * gate[i];
    }
}

}  // namespace

int fllm_wan_rope_3d_launch(cudaStream_t s, float *x, const float *cos_t, const float *sin_t,
                            int tokens, int heads, int head_dim) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return fllm_set_error("wan_rope_3d: invalid dimensions");
    }
    const size_t total = (size_t)tokens * heads * (head_dim >> 1);
    const unsigned grid = (unsigned)((total + 255) / 256 > 65535 ? 65535 : (total + 255) / 256);
    wan_rope_3d_kernel<<<grid, 256, 0, s>>>(x, cos_t, sin_t, tokens, heads, head_dim);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_rope_3d: %s", cudaGetErrorString(e));
}

int fllm_wan_attn_cross_launch(cudaStream_t s, const float *q, const float *k, const float *v, float *out,
                               int q_len, int kv_len, int heads, int kv_heads, int head_dim, float scale) {
    if (q_len <= 0 || kv_len <= 0 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256) {
        return fllm_set_error("wan_attn_cross: invalid dimensions");
    }
    if (head_dim <= 128) {
        constexpr int BR = 8;
        dim3 grid((q_len + BR - 1) / BR, heads);
        wan_attn_cross_kernel<BR, 16, 128><<<grid, BR * FLLM_WARP, 0, s>>>(
            q, k, v, out, q_len, kv_len, heads, kv_heads, head_dim, scale);
    } else {
        constexpr int BR = 4;
        dim3 grid((q_len + BR - 1) / BR, heads);
        wan_attn_cross_kernel<BR, 8, 256><<<grid, BR * FLLM_WARP, 0, s>>>(
            q, k, v, out, q_len, kv_len, heads, kv_heads, head_dim, scale);
    }
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_attn_cross: %s", cudaGetErrorString(e));
}

int fllm_wan_rms_norm_channel_launch(cudaStream_t s, const float *x, const float *gamma, float *out,
                                     int channels, int spatial, float eps) {
    if (channels <= 0 || spatial <= 0) {
        return fllm_set_error("wan_rms_norm_channel: invalid dimensions");
    }
    const unsigned grid = (unsigned)((spatial + 255) / 256);
    wan_rms_norm_channel_kernel<<<grid, 256, 0, s>>>(x, gamma, out, channels, spatial, eps);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_rms_norm_channel: %s", cudaGetErrorString(e));
}

int fllm_wan_modulate_token_launch(cudaStream_t s, float *out, const float *x, const float *scale,
                                   const float *shift, size_t count) {
    if (count == 0) return 0;
    const unsigned grid = (unsigned)((count + 255) / 256 > 65535 ? 65535 : (count + 255) / 256);
    wan_modulate_token_kernel<<<grid, 256, 0, s>>>(out, x, scale, shift, count);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_modulate_token: %s", cudaGetErrorString(e));
}

int fllm_wan_gate_residual_token_launch(cudaStream_t s, float *x, const float *branch, const float *gate,
                                        size_t count) {
    if (count == 0) return 0;
    const unsigned grid = (unsigned)((count + 255) / 256 > 65535 ? 65535 : (count + 255) / 256);
    wan_gate_residual_token_kernel<<<grid, 256, 0, s>>>(x, branch, gate, count);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_gate_residual_token: %s", cudaGetErrorString(e));
}
