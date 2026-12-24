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

// 6. Downsampler spatial conv2d: ZeroPad2d((0, 1, 0, 1)) followed by Conv2d(k=3x3, stride=2, pad=0).
//    x [c_in, h, w], weight [c_out, c_in, 3, 3], bias [c_out], out [c_out, h_out, w_out].
__global__ void wan_conv2d_s2_pad0101_kernel(
    const float *__restrict__ x, const float *__restrict__ weight, const float *__restrict__ bias,
    float *__restrict__ out, int c_in, int h, int w, int c_out, int h_out, int w_out, int pad) {
    const size_t total = (size_t)c_out * h_out * w_out;
    const size_t hw = (size_t)h * w;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const int ox = (int)(idx % w_out);
        const size_t tmp = idx / w_out;
        const int oy = (int)(tmp % h_out);
        const int oc = (int)(tmp / h_out);
        float sum = bias ? bias[oc] : 0.0f;
        const size_t w_oc = (size_t)oc * c_in * 9;
        for (int ic = 0; ic < c_in; ++ic) {
            const float *xp = x + (size_t)ic * hw;
            const float *wp = weight + w_oc + (size_t)ic * 9;
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int iy = oy * 2 + kh - pad;
                if (iy >= 0 && iy < h) {
                    const float *row = xp + (size_t)iy * w;
                    #pragma unroll
                    for (int kw = 0; kw < 3; ++kw) {
                        const int ix = ox * 2 + kw - pad;
                        if (ix >= 0 && ix < w) {
                            sum += row[ix] * wp[kh * 3 + kw];
                        }
                    }
                }
            }
        }
        out[idx] = sum;
    }
}

// 7. Wan2.2 residual upsampler shortcut gather (single input frame t=1, output frame df in 0..ft):
//    out [out_c, h * fs, w * fs] gathered from x [in_c, h, w].
__global__ void wan_dup_up_3d_kernel(
    const float *__restrict__ x, float *__restrict__ out,
    int in_c, int out_c, int h, int w, int ft, int fs, int df, int repeats) {
    const int ho = h * fs;
    const int wo = w * fs;
    const size_t total = (size_t)out_c * ho * wo;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const int ow = (int)(idx % wo);
        const size_t tmp = idx / wo;
        const int oh = (int)(tmp % ho);
        const int oc = (int)(tmp / ho);
        const int ih = oh / fs;
        const int dh = oh - ih * fs;
        const int iw = ow / fs;
        const int dw = ow - iw * fs;
        const int rep_idx = (((oc * ft + df) * fs + dh) * fs) + dw;
        const int ic = rep_idx / repeats;
        out[idx] = x[((size_t)ic * h + ih) * w + iw];
    }
}

// 8. Wan2.2 residual downsampler shortcut gather-average:
//    out [out_c, to, ho, wo] averaged from x [in_c, t, h, w] with leading zero-pad pad_t = (ft - t % ft) % ft.
__global__ void wan_avg_down_3d_kernel(
    const float *__restrict__ x, float *__restrict__ out,
    int in_c, int out_c, int t, int h, int w, int ft, int fs, int pad_t, int to, int ho, int wo, int group_size) {
    const size_t total = (size_t)out_c * to * ho * wo;
    const int factor = ft * fs * fs;
    const int fs2 = fs * fs;
    const float inv_g = 1.0f / (float)group_size;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const int ow = (int)(idx % wo);
        size_t tmp = idx / wo;
        const int oh = (int)(tmp % ho);
        tmp /= ho;
        const int ot = (int)(tmp % to);
        const int oc = (int)(tmp / to);
        float sum = 0.0f;
        const int base_flat = oc * group_size;
        for (int g = 0; g < group_size; ++g) {
            const int flat = base_flat + g;
            const int ic = flat / factor;
            const int rem1 = flat - ic * factor;
            const int df = rem1 / fs2;
            const int rem2 = rem1 - df * fs2;
            const int dh = rem2 / fs;
            const int dw = rem2 - dh * fs;
            const int st = ot * ft + df;
            if (st >= pad_t) {
                const int lt = st - pad_t;
                const int ih = oh * fs + dh;
                const int iw = ow * fs + dw;
                sum += x[(((size_t)ic * t + lt) * h + ih) * w + iw];
            }
        }
        out[idx] = sum * inv_g;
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

int fllm_wan_conv2d_s2_pad0101_launch(cudaStream_t s, float *out, const float *x, const float *weight,
                                     const float *bias, int c_in, int h, int w, int c_out) {
    if (c_in <= 0 || c_out <= 0 || h < 2 || w < 2) {
        return fllm_set_error("wan_conv2d_s2_pad0101: invalid dimensions");
    }
    const int h_out = (h + 1 - 3) / 2 + 1;
    const int w_out = (w + 1 - 3) / 2 + 1;
    const size_t total = (size_t)c_out * h_out * w_out;
    const unsigned grid = (unsigned)((total + 255) / 256 > 65535 ? 65535 : (total + 255) / 256);
    wan_conv2d_s2_pad0101_kernel<<<grid, 256, 0, s>>>(x, weight, bias, out, c_in, h, w, c_out, h_out, w_out, 0);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_conv2d_s2_pad0101: %s", cudaGetErrorString(e));
}

// Conv2d(k=3x3, stride=2, pad=1), the downsampler of a UNet.
int fllm_conv2d_s2_pad1_launch(cudaStream_t s, float *out, const float *x, const float *weight,
                               const float *bias, int c_in, int h, int w, int c_out) {
    if (c_in <= 0 || c_out <= 0 || h < 1 || w < 1) {
        return fllm_set_error("conv2d_s2_pad1: invalid dimensions");
    }
    const int h_out = (h + 1) / 2;
    const int w_out = (w + 1) / 2;
    const size_t total = (size_t)c_out * h_out * w_out;
    const unsigned grid = (unsigned)((total + 255) / 256 > 65535 ? 65535 : (total + 255) / 256);
    wan_conv2d_s2_pad0101_kernel<<<grid, 256, 0, s>>>(x, weight, bias, out, c_in, h, w, c_out, h_out, w_out, 1);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("conv2d_s2_pad1: %s", cudaGetErrorString(e));
}

int fllm_wan_dup_up_3d_launch(cudaStream_t s, float *out, const float *x,
                              int in_c, int out_c, int h, int w, int ft, int fs, int df) {
    if (in_c <= 0 || out_c <= 0 || h <= 0 || w <= 0 || ft <= 0 || fs <= 0 || df < 0 || df >= ft) {
        return fllm_set_error("wan_dup_up_3d: invalid dimensions");
    }
    const int factor = ft * fs * fs;
    if ((out_c * factor) % in_c != 0) {
        return fllm_set_error("wan_dup_up_3d: out_c * ft * fs * fs must be divisible by in_c");
    }
    const int repeats = (out_c * factor) / in_c;
    const size_t total = (size_t)out_c * (h * fs) * (w * fs);
    const unsigned grid = (unsigned)((total + 255) / 256 > 65535 ? 65535 : (total + 255) / 256);
    wan_dup_up_3d_kernel<<<grid, 256, 0, s>>>(x, out, in_c, out_c, h, w, ft, fs, df, repeats);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_dup_up_3d: %s", cudaGetErrorString(e));
}

int fllm_wan_avg_down_3d_launch(cudaStream_t s, float *out, const float *x,
                                int in_c, int out_c, int t, int h, int w, int ft, int fs) {
    if (in_c <= 0 || out_c <= 0 || t <= 0 || h <= 0 || w <= 0 || ft <= 0 || fs <= 0 ||
        (h % fs) != 0 || (w % fs) != 0) {
        return fllm_set_error("wan_avg_down_3d: invalid dimensions");
    }
    const int factor = ft * fs * fs;
    if ((in_c * factor) % out_c != 0) {
        return fllm_set_error("wan_avg_down_3d: in_c * ft * fs * fs must be divisible by out_c");
    }
    const int pad_t = (ft - (t % ft)) % ft;
    const int to = (t + pad_t) / ft;
    const int ho = h / fs;
    const int wo = w / fs;
    const int group_size = (in_c * factor) / out_c;
    const size_t total = (size_t)out_c * to * ho * wo;
    const unsigned grid = (unsigned)((total + 255) / 256 > 65535 ? 65535 : (total + 255) / 256);
    wan_avg_down_3d_kernel<<<grid, 256, 0, s>>>(x, out, in_c, out_c, t, h, w, ft, fs, pad_t, to, ho, wo, group_size);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fllm_set_error("wan_avg_down_3d: %s", cudaGetErrorString(e));
}
