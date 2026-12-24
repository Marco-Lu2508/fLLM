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

// 4. WanCausalConv3d:
//    x:        [C_in, T_in, H_in, W_in]
//    cache_in: optional [C_in, cache_t, H_in, W_in] prepended along time
//    weight:   [C_out, C_in, kt, kh, kw]
//    bias:     optional [C_out]
//    out:      [C_out, T_out, H_in, W_in]
//    padding = (left=pad_w, right=pad_w, top=pad_h, bottom=pad_h, front=2*pad_t, back=0)
//    total_t = cache_t + T_in + (2*pad_t - cache_t) = T_in + 2*pad_t; T_out = (total_t - kt) / stride_t + 1.
__global__ void wan_causal_conv3d_kernel(const float *__restrict__ x, const float *__restrict__ cache_in,
                                         const float *__restrict__ w, const float *__restrict__ bias,
                                         float *__restrict__ out, int c_in, int t_in, int cache_t,
                                         int h, int wd, int c_out, int kt, int kh, int kw,
                                         int stride_t, int pad_t, int pad_h, int pad_w, int t_out) {
    const size_t total = (size_t)c_out * t_out * h * wd;
    const int front_zero = (2 * pad_t > cache_t) ? (2 * pad_t - cache_t) : 0;
    const int hw = h * wd;
    const int thw_in = t_in * hw;
    const int thw_cache = cache_t * hw;
    const int k_khw = kh * kw;
    const int k_tkhw = kt * k_khw;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const int ow = (int)(idx % wd);
        size_t tmp = idx / wd;
        const int oh = (int)(tmp % h);
        tmp /= h;
        const int ot = (int)(tmp % t_out);
        const int oc = (int)(tmp / t_out);

        float sum = bias ? bias[oc] : 0.0f;
        const size_t w_oc = (size_t)oc * c_in * k_tkhw;
        for (int ic = 0; ic < c_in; ++ic) {
            const size_t w_ic = w_oc + (size_t)ic * k_tkhw;
            const size_t x_ic = (size_t)ic * thw_in;
            const size_t c_ic = (size_t)ic * thw_cache;
            for (int dt = 0; dt < kt; ++dt) {
                const int vt = ot * stride_t + dt;  // index into [front_zero zeros | cache_in | x]
                if (vt < front_zero) continue;
                const int src_t = vt - front_zero;
                const bool in_cache = src_t < cache_t;
                const int local_t = in_cache ? src_t : (src_t - cache_t);
                if (!in_cache && local_t >= t_in) continue;
                const float *src_base = in_cache ? (cache_in + c_ic + (size_t)local_t * hw)
                                                 : (x + x_ic + (size_t)local_t * hw);
                const size_t w_dt = w_ic + (size_t)dt * k_khw;
                for (int dh = 0; dh < kh; ++dh) {
                    const int ih = oh + dh - pad_h;
                    if (ih < 0 || ih >= h) continue;
                    const int row_off = ih * wd;
                    const size_t w_dh = w_dt + (size_t)dh * kw;
                    for (int dw = 0; dw < kw; ++dw) {
                        const int iw = ow + dw - pad_w;
                        if (iw < 0 || iw >= wd) continue;
                        sum += src_base[row_off + iw] * w[w_dh + dw];
                    }
                }
            }
        }
        out[idx] = sum;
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

// Add bias (or fill bias when zero_init=true) to one output frame [c_out, hw] with channel stride `out_stride_hw`.
__global__ void wan_add_bias_frame_kernel(float *__restrict__ out_frame, const float *__restrict__ bias,
                                          size_t out_stride_hw, size_t hw, int c_out, int zero_init) {
    const size_t total = (size_t)c_out * hw;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int oc = (int)(idx / hw);
        const size_t p = idx - (size_t)oc * hw;
        const float b = bias ? bias[oc] : 0.0f;
        float *dst = &out_frame[(size_t)oc * out_stride_hw + p];
        *dst = zero_init ? b : (*dst + b);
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

int fllm_wan_causal_conv3d_launch(cudaStream_t s, const float *x, const float *cache_in, const float *w,
                                  const float *bias, float *out, int c_in, int t_in, int cache_t,
                                  int h, int wd, int c_out, int kt, int kh, int kw,
                                  int stride_t, int pad_t, int pad_h, int pad_w, int t_out) {
    if (c_in <= 0 || t_in <= 0 || cache_t < 0 || h <= 0 || wd <= 0 || c_out <= 0 ||
        kt <= 0 || kh <= 0 || kw <= 0 || stride_t <= 0 || t_out <= 0) {
        return fllm_set_error("wan_causal_conv3d: invalid dimensions");
    }
    if (cache_t > 0 && !cache_in) {
        return fllm_set_error("wan_causal_conv3d: cache_t > 0 with null cache_in");
    }
    const size_t hw = (size_t)h * (size_t)wd;
    const size_t out_stride_hw = (size_t)t_out * hw;
    const size_t work = (size_t)c_out * out_stride_hw * (size_t)c_in * (size_t)kt * (size_t)kh * (size_t)kw;

    // Fast path: decompose causal 3D conv into `kt` 2D spatial taps through the shared FP16 tensor-core
    // GEMM helper (`fllm_cuda_conv2d_tap_gemm`), reading strided temporal frames directly (zero gather,
    // zero cudaMalloc/cudaFree sync). Exact pass stays on the direct FP32 kernel.
    if (!fllm_exact_math() && fllm_cc() >= 75 && stride_t == 1 && work >= 16384 &&
        h + 2 * pad_h - kh + 1 == h && wd + 2 * pad_w - kw + 1 == wd) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            const int front_zero = (2 * pad_t > cache_t) ? (2 * pad_t - cache_t) : 0;
            const size_t x_c_stride = (size_t)t_in * hw;
            const size_t cache_c_stride = (size_t)cache_t * hw;
            const unsigned bg = (unsigned)(((size_t)c_out * hw + 255) / 256 > 65535 ? 65535 : ((size_t)c_out * hw + 255) / 256);
            bool ok = true;
            for (int ot = 0; ot < t_out && ok; ++ot) {
                float *out_frame = out + (size_t)ot * hw;
                bool first = true;
                for (int dt = 0; dt < kt && ok; ++dt) {
                    const int vt = ot + dt;
                    if (vt < front_zero) continue;
                    const int src_t = vt - front_zero;
                    const bool in_cache = src_t < cache_t;
                    const int local_t = in_cache ? src_t : (src_t - cache_t);
                    if (!in_cache && local_t >= t_in) continue;
                    const float *x_tap = in_cache ? (cache_in + (size_t)local_t * hw)
                                                  : (x + (size_t)local_t * hw);
                    const size_t tap_stride = in_cache ? cache_c_stride : x_c_stride;
                    const int tap_rc = fllm_cuda_conv2d_tap_gemm(
                        s, dev, out_frame, out_stride_hw, x_tap, tap_stride, w,
                        c_in, h, wd, c_out, kh, kw, pad_h, pad_w,
                        kt, dt, first ? 0.0f : 1.0f);
                    if (tap_rc > 0) {
                        return tap_rc;
                    }
                    if (tap_rc < 0) {
                        // Nothing was computed for this tap; if an earlier tap already wrote into out_frame,
                        // falling back to the full direct kernel would overwrite/double-add those frames.
                        if (ot > 0 || !first) {
                            return fllm_set_error("wan_causal_conv3d: tap GEMM declined mid-convolution");
                        }
                        ok = false;
                        break;
                    }
                    first = false;
                }
                if (ok && (first || bias != nullptr)) {
                    wan_add_bias_frame_kernel<<<bg, 256, 0, s>>>(
                        out_frame, bias, out_stride_hw, hw, c_out, first ? 1 : 0);
                    if (cudaGetLastError() != cudaSuccess) ok = false;
                }
            }
            if (ok) return 0;
        }
    }

    const size_t total = (size_t)c_out * t_out * h * wd;
    const unsigned grid = (unsigned)((total + 255) / 256 > 65535 ? 65535 : (total + 255) / 256);
    wan_causal_conv3d_kernel<<<grid, 256, 0, s>>>(
        x, cache_in, w, bias, out, c_in, t_in, cache_t, h, wd, c_out, kt, kh, kw,
        stride_t, pad_t, pad_h, pad_w, t_out);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_causal_conv3d: %s", cudaGetErrorString(e));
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
