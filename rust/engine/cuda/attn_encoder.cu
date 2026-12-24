// fLLM CUDA backend: bidirectional variable-length encoder attention with sequence packing.
//
// Handles:
// - Packed sequence batches (cu_seqlens: start offsets for each sequence in the batch)
// - Full bidirectional attention or local sliding-window attention (window parameter)
// - Global attention tokens (e.g. ModernBERT CLS or unpadded tokens)
// - GQA/MHA with arbitrary heads / kv_heads
// - Numerically stable online softmax without allocating full S x S attention matrix

#include "common.cuh"
#include "fllm_cuda_internal.h"
#include "mma_util.cuh"

#define ENC_WARPS 4
#define ENC_MAX_D 512
// Without a window: one head over all channels of an image or video decoder (Wan 2.2: 1024).
#define ENC_FULL_MAX_D 1024
// (T4 at its power limit, 4128 tokens: 17.3 TFLOP/s with 4 warps, 16.9 with 8; 32760 tokens: 20.1 and 20.8)
#define ENC_TC_WARPS 4

struct EncoderAttnArgs {
    const float *q;              // [total_tokens, heads * head_dim]
    const float *k;              // [total_tokens, kv_heads * head_dim]
    const float *v;              // [total_tokens, kv_heads * head_dim]
    float *out;                  // [total_tokens, heads * head_dim]
    const int32_t *cu_seqlens;   // [batch_size + 1] on device
    int batch_size;
    int total_tokens;            // queries, and keys unless kv_tokens says otherwise
    int kv_tokens = 0;           // keys and values (the tensor-core kernel; one sequence when it differs from total_tokens)
    int heads;
    int kv_heads;
    int head_dim;
    float scale;
    int window;                  // 0 or negative = full attention; > 0 = local window size
    const int32_t *global_tokens;// optional array of token indices that attend globally
    int num_global;
    // keys and values packed by encoder_pack_kv_kernel, nullptr: the attention kernel converts them itself
    const __half *kp = nullptr;       // [kv_heads][tiles][32][D_PAD]
    const __half *vp = nullptr;       // [kv_heads][tiles][D_PAD][32]
    const float *k_max = nullptr;     // [kv_heads][tiles], largest key of a tile
    const float *v_max = nullptr;     // [kv_heads], largest value of a head
};

__device__ __forceinline__ bool is_token_global(int token_idx, const int32_t *globals, int n_globals) {
    if (n_globals <= 0 || globals == nullptr) return false;
    for (int g = 0; g < n_globals; ++g) {
        if (globals[g] == token_idx) return true;
    }
    return false;
}

__global__ void __launch_bounds__(ENC_WARPS * 32) encoder_attention_kernel(EncoderAttnArgs a) {
    __shared__ float s_q[ENC_MAX_D];
    __shared__ float wm[ENC_WARPS], wl[ENC_WARPS];
    __shared__ float wacc[ENC_WARPS][ENC_MAX_D];

    const int item = blockIdx.x; // total_tokens * heads
    if (item >= a.total_tokens * a.heads) return;

    const int token_idx = item / a.heads;
    const int h = item % a.heads;
    const int kh = h / (a.heads / a.kv_heads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Load query row into shared memory
    const size_t q_base = (size_t)token_idx * (a.heads * a.head_dim) + (size_t)h * a.head_dim;
    for (int d = threadIdx.x; d < a.head_dim; d += blockDim.x) {
        s_q[d] = a.q[q_base + d];
    }
    __syncthreads();

    // Find sequence b for token_idx using cu_seqlens
    int b = 0;
    while (b < a.batch_size && a.cu_seqlens[b + 1] <= token_idx) {
        b++;
    }
    const int seq_start = a.cu_seqlens[b];
    const int seq_end = a.cu_seqlens[b + 1];
    const int seq_len = seq_end - seq_start;
    const int local_i = token_idx - seq_start;

    const bool i_global = is_token_global(token_idx, a.global_tokens, a.num_global);

    float m = -1e38f;
    float l = 0.0f;
    float acc[ENC_MAX_D / 32];
    #pragma unroll
    for (int i = 0; i < ENC_MAX_D / 32; i++) acc[i] = 0.0f;

    // Iterate through all key tokens in the sequence
    for (int j = seq_start + warp; j < seq_end; j += ENC_WARPS) {
        const int local_j = j - seq_start;
        // Check window visibility:
        bool visible = true;
        if (a.window > 0 && a.window < seq_len) {
            const bool j_global = is_token_global(j, a.global_tokens, a.num_global);
            if (!i_global && !j_global) {
                int dist = local_i - local_j;
                if (dist < 0) dist = -dist;
                if (dist > (a.window / 2)) {
                    visible = false;
                }
            }
        }
        if (!visible) continue;

        // Compute dot product s_q . k[j]
        const size_t k_base = (size_t)j * (a.kv_heads * a.head_dim) + (size_t)kh * a.head_dim;
        float score = 0.0f;
        for (int d = lane; d < a.head_dim; d += 32) {
            score += s_q[d] * a.k[k_base + d];
        }
        score = warp_sum(score) * a.scale;

        // Online softmax
        const float m_prev = m;
        m = fmaxf(m, score);
        const float alpha = expf(m_prev - m);
        const float beta = expf(score - m);
        l = l * alpha + beta;

        const size_t v_base = (size_t)j * (a.kv_heads * a.head_dim) + (size_t)kh * a.head_dim;
        for (int i = 0; i < (a.head_dim + 31) / 32; i++) {
            const int d = i * 32 + lane;
            float v_val = (d < a.head_dim) ? a.v[v_base + d] : 0.0f;
            acc[i] = acc[i] * alpha + beta * v_val;
        }
    }

    // Lane 0 holds warp's m and l; accumulators are in lanes
    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
    for (int i = 0; i < (a.head_dim + 31) / 32; i++) {
        const int d = i * 32 + lane;
        if (d < a.head_dim) {
            wacc[warp][d] = acc[i];
        }
    }
    __syncthreads();

    // Warp 0 merges results from all 4 warps
    if (warp == 0) {
        float global_m = -1e38f;
        for (int w = 0; w < ENC_WARPS; w++) {
            global_m = fmaxf(global_m, wm[w]);
        }
        float global_l = 0.0f;
        for (int w = 0; w < ENC_WARPS; w++) {
            if (wm[w] > -1e37f) {
                global_l += wl[w] * expf(wm[w] - global_m);
            }
        }
        const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

        const size_t out_base = (size_t)token_idx * (a.heads * a.head_dim) + (size_t)h * a.head_dim;
        for (int d = lane; d < a.head_dim; d += 32) {
            float sum = 0.0f;
            for (int w = 0; w < ENC_WARPS; w++) {
                if (wm[w] > -1e37f) {
                    sum += wacc[w][d] * expf(wm[w] - global_m);
                }
            }
            a.out[out_base + d] = sum * inv_l;
        }
    }
}

// Tiled bidirectional online-softmax attention (no global SxS matrix).
// Each CTA processes BR query rows (one FLLM_WARP-lane warp per query row) and streams
// K/V tiles of BC tokens into shared memory once for all BR queries (BRx less K/V traffic).
// Scores are computed in tile chunks so acc is rescaled once per BC keys using exp2f.
constexpr float ENC_LOG2E = 1.44269504088896340736f;

template <int BR, int BC, int MAX_D>
__global__ void __launch_bounds__(BR * FLLM_WARP) encoder_attention_tiled_kernel(EncoderAttnArgs a) {
    __shared__ float s_k[BC][MAX_D];
    __shared__ float s_v[BC][MAX_D];

    const int tid = threadIdx.x;
    const int warp = tid / FLLM_WARP;
    const int lane = tid % FLLM_WARP;
    const int n_threads = BR * FLLM_WARP;

    const int total_pairs = a.total_tokens * a.heads;
    const int head_id = blockIdx.y;
    const int q_block = blockIdx.x;
    if (head_id >= a.heads) return;

    const int qi_base = q_block * BR;
    const int qi = qi_base + warp;
    const bool active = qi < a.total_tokens;
    const int kh = head_id / (a.heads / a.kv_heads);

    // Find sequence bounds for this block's query rows. For packed batches where a tile spans
    // multiple sequences, each warp enforces its own [seq_start, seq_end).
    int seq_start = 0;
    int seq_end = a.total_tokens;
    if (a.batch_size > 1 && active) {
        int b = 0;
        while (b < a.batch_size && a.cu_seqlens[b + 1] <= qi) b++;
        seq_start = a.cu_seqlens[b];
        seq_end = a.cu_seqlens[b + 1];
    }

    int tile_start = seq_start;
    int tile_end = seq_end;
    if (a.batch_size > 1) {
        int b0 = 0;
        while (b0 < a.batch_size && a.cu_seqlens[b0 + 1] <= qi_base) b0++;
        int last_q = qi_base + BR - 1;
        if (last_q >= a.total_tokens) last_q = a.total_tokens - 1;
        int b1 = b0;
        while (b1 < a.batch_size && a.cu_seqlens[b1 + 1] <= last_q) b1++;
        tile_start = a.cu_seqlens[b0];
        tile_end = a.cu_seqlens[b1 + 1];
    }

    constexpr int REGS = (MAX_D + FLLM_WARP - 1) / FLLM_WARP;
    float q_reg[REGS];
    float acc[REGS];
    #pragma unroll
    for (int i = 0; i < REGS; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }
    const float scale_log2 = a.scale * ENC_LOG2E;
    if (active) {
        const size_t q_base = (size_t)qi * ((size_t)a.heads * a.head_dim) + (size_t)head_id * a.head_dim;
        #pragma unroll
        for (int i = 0; i < REGS; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < a.head_dim) q_reg[i] = a.q[q_base + d] * scale_log2;
        }
    }

    float m = -1e38f;
    bool has_m = false;
    float l = 0.0f;
    const size_t kv_stride = (size_t)a.kv_heads * a.head_dim;
    const size_t kh_off = (size_t)kh * a.head_dim;

    for (int j0 = tile_start; j0 < tile_end; j0 += BC) {
        const int tile_len = (tile_end - j0 < BC) ? (tile_end - j0) : BC;
        const int total_elems = tile_len * a.head_dim;
        // Cooperative coalesced load of K and V tile into shared memory.
        for (int idx = tid; idx < total_elems; idx += n_threads) {
            const int tj = idx / a.head_dim;
            const int d = idx - tj * a.head_dim;
            const size_t off = (size_t)(j0 + tj) * kv_stride + kh_off + d;
            s_k[tj][d] = a.k[off];
            s_v[tj][d] = a.v[off];
        }
        __syncthreads();

        if (active) {
            float scores[BC];
            bool valid[BC];
            float tile_max = -1e38f;
            bool has_tile = false;
            for (int tj = 0; tj < tile_len; ++tj) {
                const int j = j0 + tj;
                if (j < seq_start || j >= seq_end) {
                    valid[tj] = false;
                    scores[tj] = 0.0f;
                    continue;
                }
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < REGS; ++i) {
                    const int d = i * FLLM_WARP + lane;
                    if (d < a.head_dim) dot += q_reg[i] * s_k[tj][d];
                }
                const float s = warp_sum(dot);
                scores[tj] = s;
                valid[tj] = true;
                if (!has_tile || s > tile_max) {
                    tile_max = s;
                    has_tile = true;
                }
            }
            if (has_tile) {
                const float m_new = has_m ? fmaxf(m, tile_max) : tile_max;
                const float alpha = has_m ? exp2f(m - m_new) : 0.0f;
                #pragma unroll
                for (int i = 0; i < REGS; ++i) acc[i] *= alpha;
                float l_new = l * alpha;
                for (int tj = 0; tj < tile_len; ++tj) {
                    const float p = valid[tj] ? exp2f(scores[tj] - m_new) : 0.0f;
                    l_new += p;
                    #pragma unroll
                    for (int i = 0; i < REGS; ++i) {
                        const int d = i * FLLM_WARP + lane;
                        if (d < a.head_dim) acc[i] += p * s_v[tj][d];
                    }
                }
                m = m_new;
                has_m = true;
                l = l_new;
            }
        }
        __syncthreads();
    }

    if (active && total_pairs > 0) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t out_base = (size_t)qi * ((size_t)a.heads * a.head_dim) + (size_t)head_id * a.head_dim;
        #pragma unroll
        for (int i = 0; i < REGS; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < a.head_dim) a.out[out_base + d] = acc[i] * inv_l;
        }
    }
}

#if !defined(__HIPCC__)
template <bool B>
struct EncBool {
    static constexpr bool value = B;
};
__device__ __forceinline__ uint32_t enc_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&h);
}

// Packs tiles of 32 keys and values for encoder_attention_tc_kernel: FP16, scaled into [-16, 16], the values transposed, every tile in one piece.
// The attention reads each tile once per block of queries, so the conversion is done once here instead of there, and a tile takes half the bytes.
// Two passes (FIND_MAX first): the keys are scaled per tile, the values per head, so that the attention can sum them up in one unit.
template <int D_PAD, bool FIND_MAX>
__global__ void __launch_bounds__(128) encoder_pack_kv_kernel(EncoderAttnArgs a, __half *kp, __half *vp, float *k_max, float *v_max) {
#if FLLM_TC
    constexpr int N = 32 * D_PAD / 128;
    const int tid = threadIdx.x, tile = blockIdx.x, kh = blockIdx.y;
    const int tiles = (a.total_tokens + 31) / 32;
    const size_t src = (size_t)kh * a.head_dim, stride = (size_t)a.kv_heads * a.head_dim;
    const size_t at = (size_t)kh * tiles + tile, base = at * 32 * D_PAD;
    float kr[N], vr[N];
    float km = 0.f, vm = 0.f;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int idx = tid + i * 128, j = tile * 32 + idx / D_PAD, d = idx % D_PAD;
        const bool in = j < a.total_tokens && d < a.head_dim;
        const size_t off = (size_t)j * stride + src + d;
        kr[i] = in ? a.k[off] : 0.f;
        vr[i] = in ? a.v[off] : 0.f;
        km = fmaxf(km, fabsf(kr[i]));
        vm = fmaxf(vm, fabsf(vr[i]));
    }
    if constexpr (FIND_MAX) {
        km = warp_max(km);
        vm = warp_max(vm);
        if ((tid & 31) == 0) {
            atomicMax(reinterpret_cast<int *>(k_max + at), __float_as_int(km));  // (floats that are not negative order like their bits)
            atomicMax(reinterpret_cast<int *>(v_max + kh), __float_as_int(vm));
        }
    } else {
        km = k_max[at];
        vm = v_max[kh];
        const float ik = (km > 1e-30f) ? (16.f / km) : 0.f, iv = (vm > 1e-30f) ? (16.f / vm) : 0.f;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            const int idx = tid + i * 128;
            kp[base + idx] = __float2half_rn(kr[i] * ik);
            vp[base + (size_t)(idx % D_PAD) * 32 + idx / D_PAD] = __float2half_rn(vr[i] * iv);
        }
    }
#endif
}

// FlashAttention-style bidirectional attention on tensor cores (sm_75+, Turing via two m16n8k8 in mma_util.cuh).
// BR=16 queries per warp (ENC_TC_WARPS warps), BC=32 keys/tile, Q/S/P kept in registers (no SxS or S/P smem round-trip).
// Per-row Q scale and per-tile K/V scale keep all FP16 operands inside [-16, 16] with FP32 online softmax & accumulation.
// PACKED: the tiles come from encoder_pack_kv_kernel; the next one is fetched into registers while the current one is multiplied.
template <int D_PAD, bool PACKED, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) encoder_attention_tc_kernel(EncoderAttnArgs a) {
#if FLLM_TC
    constexpr int THREADS = WARPS * 32;
    constexpr int BR = WARPS * 16;
    constexpr int BC = 32;
    constexpr int DT = D_PAD / 16;
    constexpr int K_LD = D_PAD + 8;  // 16B-aligned padded stride (half)
    constexpr int V_LD = BC + 8;     // 40 halfs = 80 bytes (16B-aligned)

    __shared__ __align__(16) __half s_k[BC][K_LD];
    __shared__ __align__(16) __half s_vt[D_PAD][V_LD];
    __shared__ float s_q_scale[BR];
    __shared__ float s_kmax[WARPS];
    __shared__ float s_vmax[WARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q_block = blockIdx.x;
    const int head_id = blockIdx.y;
    if (head_id >= a.heads) return;

    const int qi_base = q_block * BR;
    const int kh = head_id / (a.heads / a.kv_heads);
    const size_t q_stride = (size_t)a.heads * a.head_dim;
    const size_t kv_stride = (size_t)a.kv_heads * a.head_dim;
    const size_t q_head_off = (size_t)head_id * a.head_dim;
    const size_t kv_head_off = (size_t)kh * a.head_dim;

    // Load Q [BR, D_PAD] into per-warp register fragments qf[DT][4] using s_k [32, K_LD] as staging.
    uint32_t qf[DT][4];
    #pragma unroll
    for (int chunk = 0; chunk < BR / 32; ++chunk) {
        for (int row_in_chunk = warp; row_in_chunk < 32; row_in_chunk += WARPS) {
            const int r_local = chunk * 32 + row_in_chunk;
            const int qi = qi_base + r_local;
            float qv[D_PAD / 32];
            float rmax = 0.f;
            #pragma unroll
            for (int i = 0; i < D_PAD / 32; ++i) {
                const int d = i * 32 + lane;
                float val = 0.f;
                if (qi < a.total_tokens && d < a.head_dim) {
                    val = a.q[(size_t)qi * q_stride + q_head_off + d];
                }
                qv[i] = val;
                rmax = fmaxf(rmax, fabsf(val));
            }
            rmax = warp_max(rmax);
            const float q_s = (rmax > 1e-30f) ? (rmax * (1.f / 16.f)) : 1.f;
            const float inv_qs = (rmax > 1e-30f) ? (16.f / rmax) : 0.f;
            if (lane == 0) s_q_scale[r_local] = q_s;
            #pragma unroll
            for (int i = 0; i < D_PAD / 32; ++i) {
                const int d = i * 32 + lane;
                s_k[row_in_chunk][d] = __float2half_rn(qv[i] * inv_qs);
            }
        }
        __syncthreads();
        if ((warp >> 1) == chunk) {
            const int s_row_off = (warp & 1) * 16;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                ldmatrix4(qf[dt][0], qf[dt][1], qf[dt][2], qf[dt][3],
                          &s_k[s_row_off + (lane & 15)][dt * 16 + (lane >> 4) * 8]);
            }
        }
        __syncthreads();
    }

    const int r0 = qi_base + warp * 16 + g;
    const int r1 = r0 + 8;
    const bool act0 = r0 < a.total_tokens;
    const bool act1 = r1 < a.total_tokens;
    const float scale_log2 = a.scale * ENC_LOG2E;
    const float s0_scale = s_q_scale[warp * 16 + g] * scale_log2;
    const float s1_scale = s_q_scale[warp * 16 + g + 8] * scale_log2;

    int seq_s0 = 0, seq_e0 = a.kv_tokens;
    int seq_s1 = 0, seq_e1 = a.kv_tokens;
    int tile_start = 0, tile_end = a.kv_tokens;
    if (a.batch_size > 1) {
        if (act0) {
            int b = 0;
            while (b < a.batch_size && a.cu_seqlens[b + 1] <= r0) b++;
            seq_s0 = a.cu_seqlens[b];
            seq_e0 = a.cu_seqlens[b + 1];
        }
        if (act1) {
            int b = 0;
            while (b < a.batch_size && a.cu_seqlens[b + 1] <= r1) b++;
            seq_s1 = a.cu_seqlens[b];
            seq_e1 = a.cu_seqlens[b + 1];
        }
        int b0 = 0;
        while (b0 < a.batch_size && a.cu_seqlens[b0 + 1] <= qi_base) b0++;
        int last_q = qi_base + BR - 1;
        if (last_q >= a.total_tokens) last_q = a.total_tokens - 1;
        int b1 = b0;
        while (b1 < a.batch_size && a.cu_seqlens[b1 + 1] <= last_q) b1++;
        tile_start = a.cu_seqlens[b0];
        tile_end = a.cu_seqlens[b1 + 1];
    }

    float m0 = -1e38f, m1 = -1e38f;
    float l0 = 0.f, l1 = 0.f;
    float acc[2 * DT][4];
    #pragma unroll
    for (int dn = 0; dn < 2 * DT; ++dn)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[dn][c] = 0.f;

    // packed tiles start at multiples of 32, whatever the sequence starts with: keys of other sequences are masked below
    if constexpr (PACKED) tile_start &= ~(BC - 1);
    constexpr int CHUNKS = BC * D_PAD / 8 / THREADS;  // 16-byte pieces of a tile per thread
    int4 k_next[CHUNKS], v_next[CHUNKS];
    const size_t head_tiles = (size_t)kh * ((a.kv_tokens + BC - 1) / BC);
    auto fetch = [&](int j) {
        const int4 *ks = reinterpret_cast<const int4 *>(a.kp + (head_tiles + j / BC) * BC * D_PAD);
        const int4 *vs = reinterpret_cast<const int4 *>(a.vp + (head_tiles + j / BC) * BC * D_PAD);
        #pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            k_next[i] = ks[tid + i * THREADS];
            v_next[i] = vs[tid + i * THREADS];
        }
    };
    if constexpr (PACKED) {
        if (tile_start < tile_end) fetch(tile_start);
    }

    for (int j0 = tile_start; j0 < tile_end; j0 += BC) {
        const int tile_len = (tile_end - j0 < BC) ? (tile_end - j0) : BC;
        float k_s, v_s;
        if constexpr (PACKED) {
            #pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                const int c = tid + i * THREADS;
                *reinterpret_cast<int4 *>(&s_k[c / (D_PAD / 8)][(c % (D_PAD / 8)) * 8]) = k_next[i];
                *reinterpret_cast<int4 *>(&s_vt[c / (BC / 8)][(c % (BC / 8)) * 8]) = v_next[i];
            }
            k_s = a.k_max[head_tiles + j0 / BC] * (1.f / 16.f);
            v_s = 1.f;  // (the sum is in units of the head, see the end)
            if (j0 + BC < tile_end) fetch(j0 + BC);
            __syncthreads();
        } else {
        const int total_kv = tile_len * a.head_dim;

        // Pass 1: find per-tile max(|K|) and max(|V|) (L1-resident for the scaled FP16 load right after).
        float lkmax = 0.f, lvmax = 0.f;
        for (int idx = tid; idx < total_kv; idx += THREADS) {
            const int tj = idx / a.head_dim;
            const int d = idx - tj * a.head_dim;
            const size_t off = (size_t)(j0 + tj) * kv_stride + kv_head_off + d;
            lkmax = fmaxf(lkmax, fabsf(a.k[off]));
            lvmax = fmaxf(lvmax, fabsf(a.v[off]));
        }
        lkmax = warp_max(lkmax);
        lvmax = warp_max(lvmax);
        if (lane == 0) {
            s_kmax[warp] = lkmax;
            s_vmax[warp] = lvmax;
        }
        __syncthreads();

        float kmax = 0.f, vmax = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            kmax = fmaxf(kmax, s_kmax[w]);
            vmax = fmaxf(vmax, s_vmax[w]);
        }
        k_s = (kmax > 1e-30f) ? (kmax * (1.f / 16.f)) : 1.f;
        const float inv_ks = (kmax > 1e-30f) ? (16.f / kmax) : 0.f;
        v_s = (vmax > 1e-30f) ? (vmax * (1.f / 16.f)) : 1.f;
        const float inv_vs = (vmax > 1e-30f) ? (16.f / vmax) : 0.f;

        // Pass 2: load scaled K -> s_k[tj][d] and transposed scaled V -> s_vt[d][tj] (zero-padded).
        const __half zero_h = __float2half_rn(0.f);
        for (int idx = tid; idx < BC * D_PAD; idx += THREADS) {
            const int tj = idx / D_PAD;
            const int d = idx - tj * D_PAD;
            if (tj < tile_len && d < a.head_dim) {
                const size_t off = (size_t)(j0 + tj) * kv_stride + kv_head_off + d;
                s_k[tj][d] = __float2half_rn(a.k[off] * inv_ks);
                s_vt[d][tj] = __float2half_rn(a.v[off] * inv_vs);
            } else {
                s_k[tj][d] = zero_h;
                s_vt[d][tj] = zero_h;
            }
        }
        __syncthreads();
        }

        // S = Q @ K^T -> s_acc[4][4] (16 rows x 32 keys per warp, exact mma16816 C layout).
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int c = 0; c < 4; ++c) s_acc[nt][c] = 0.f;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            uint32_t kf[4][2];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix4(kf[np * 2][0], kf[np * 2][1], kf[np * 2 + 1][0], kf[np * 2 + 1][1],
                          &s_k[np * 16 + (lane & 7) + ((lane >> 4) << 3)][dt * 16 + ((lane >> 3) & 1) * 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mma16816(s_acc[nt], qf[dt], kf[nt][0], kf[nt][1]);
            }
        }

        // Register-resident online softmax over 4 lanes (t = 0..3) per query row. Only the first and the last tiles of a sequence need the masks.
        const float sc0 = s0_scale * k_s;
        const float sc1 = s1_scale * k_s;
        uint32_t pf[2][4];
        auto softmax = [&](auto masked) {
            constexpr bool MASKED = decltype(masked)::value;
            float tm0 = -1e38f, tm1 = -1e38f;
            bool val0[4][2], val1[4][2];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float v0 = s_acc[nt][c] * sc0;
                    const float v1 = s_acc[nt][c + 2] * sc1;
                    s_acc[nt][c] = v0;
                    s_acc[nt][c + 2] = v1;
                    if constexpr (MASKED) {
                        const int tj = nt * 8 + 2 * t + c;
                        const int j = j0 + tj;
                        val0[nt][c] = act0 && tj < tile_len && j >= seq_s0 && j < seq_e0;
                        val1[nt][c] = act1 && tj < tile_len && j >= seq_s1 && j < seq_e1;
                        if (val0[nt][c]) tm0 = fmaxf(tm0, v0);
                        if (val1[nt][c]) tm1 = fmaxf(tm1, v1);
                    } else {
                        tm0 = fmaxf(tm0, v0);
                        tm1 = fmaxf(tm1, v1);
                    }
                }
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            // (most tiles bring no new maximum for any of the rows; a row without a valid key so far has the maximum -1e38 and the sum 0)
            if (tm0 > m0 || tm1 > m1) {
                const float m0_new = fmaxf(m0, tm0), m1_new = fmaxf(m1, tm1);
                const float alpha0 = exp2f(m0 - m0_new), alpha1 = exp2f(m1 - m1_new);
                m0 = m0_new;
                m1 = m1_new;
                l0 *= alpha0;
                l1 *= alpha1;
                #pragma unroll
                for (int dn = 0; dn < 2 * DT; ++dn) {
                    acc[dn][0] *= alpha0;
                    acc[dn][1] *= alpha0;
                    acc[dn][2] *= alpha1;
                    acc[dn][3] *= alpha1;
                }
            }

            float tl0 = 0.f, tl1 = 0.f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float e0[2], e1[2];
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    e0[c] = exp2f(s_acc[nt][c] - m0);
                    e1[c] = exp2f(s_acc[nt][c + 2] - m1);
                    if constexpr (MASKED) {
                        if (!val0[nt][c]) e0[c] = 0.f;
                        if (!val1[nt][c]) e1[c] = 0.f;
                    }
                    tl0 += e0[c];
                    tl1 += e1[c];
                }
                // P [16, 32] goes directly into the A operand registers of mma16816 (no round trip through shared memory)
                pf[nt >> 1][(nt & 1) * 2] = enc_pack_h2(e0[0], e0[1]);
                pf[nt >> 1][(nt & 1) * 2 + 1] = enc_pack_h2(e1[0], e1[1]);
            }
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
            l0 += tl0;
            l1 += tl1;
        };
        if (tile_len == BC && a.batch_size == 1) softmax(EncBool<false>{});
        else softmax(EncBool<true>{});

        // acc += P @ V, in the unit of the head (packed) or of the tile
        #pragma unroll
        for (int dp = 0; dp < DT; ++dp) {
            float ot0[4] = {0.f, 0.f, 0.f, 0.f};
            float ot1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                uint32_t vf0[2], vf1[2];
                ldmatrix4(vf0[0], vf0[1], vf1[0], vf1[1],
                          &s_vt[dp * 16 + (lane & 7) + ((lane >> 4) << 3)][kp * 16 + ((lane >> 3) & 1) * 8]);
                mma16816(PACKED ? acc[dp * 2] : ot0, pf[kp], vf0[0], vf0[1]);
                mma16816(PACKED ? acc[dp * 2 + 1] : ot1, pf[kp], vf1[0], vf1[1]);
            }
            if constexpr (!PACKED) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[dp * 2][c] += ot0[c] * v_s;
                    acc[dp * 2 + 1][c] += ot1[c] * v_s;
                }
            }
        }
        __syncthreads();
    }

    const float unit = PACKED ? a.v_max[kh] * (1.f / 16.f) : 1.f;
    const float inv_l0 = (l0 > 0.f) ? (unit / l0) : 0.f;
    const float inv_l1 = (l1 > 0.f) ? (unit / l1) : 0.f;
    const size_t out0 = (size_t)r0 * q_stride + q_head_off;
    const size_t out1 = (size_t)r1 * q_stride + q_head_off;
    #pragma unroll
    for (int dn = 0; dn < 2 * DT; ++dn) {
        const int d0 = dn * 8 + 2 * t;
        const int d1 = d0 + 1;
        if (act0) {
            if (d0 < a.head_dim) a.out[out0 + d0] = acc[dn][0] * inv_l0;
            if (d1 < a.head_dim) a.out[out0 + d1] = acc[dn][1] * inv_l0;
        }
        if (act1) {
            if (d0 < a.head_dim) a.out[out1 + d0] = acc[dn][2] * inv_l1;
            if (d1 < a.head_dim) a.out[out1 + d1] = acc[dn][3] * inv_l1;
        }
    }
#endif
}

// Heads of more than 128 values (the image decoder: one of 512): the scores of a chunk of queries with all keys, their softmax and the product with the
// values are three steps over FP16 products of cuBLASLt. The activations are divided by 64 for FP16, as everywhere in the image models.
constexpr float ENC_WIDE_SCALE = 64.f;
template <bool TRANSPOSE>
__global__ void enc_wide_half_kernel(const float *__restrict__ x, __half *__restrict__ out, int rows, int stride, int dim) {
    const size_t total = (size_t)rows * dim;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int major = (int)(i / (TRANSPOSE ? rows : dim)), minor = (int)(i - (size_t)major * (TRANSPOSE ? rows : dim));
        const size_t at = TRANSPOSE ? (size_t)minor * stride + major : (size_t)major * stride + minor;
        out[i] = __float2half_rn(x[at] * (1.f / ENC_WIDE_SCALE));
    }
}
// p = exp(score - largest score of the row); inv_sum of the row scales the product with the values afterwards
__global__ void __launch_bounds__(256) enc_wide_softmax_kernel(const float *__restrict__ score, __half *__restrict__ p, float *__restrict__ inv_sum, int keys) {
    __shared__ float w[8];
    const float *row = score + (size_t)blockIdx.x * keys;
    __half *to = p + (size_t)blockIdx.x * keys;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float m = -1e38f;
    for (int i = threadIdx.x; i < keys; i += 256) m = fmaxf(m, row[i]);
    m = warp_max(m);
    if (lane == 0) w[warp] = m;
    __syncthreads();
    for (int i = 0; i < 8; ++i) m = fmaxf(m, w[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < keys; i += 256) {
        const float e = expf(row[i] - m);
        sum += e;
        to[i] = __float2half_rn(e);
    }
    sum = warp_sum(sum);
    if (lane == 0) w[warp] = sum;
    __syncthreads();
    if (threadIdx.x != 0) return;
    sum = 0.f;
    for (int i = 0; i < 8; ++i) sum += w[i];
    inv_sum[blockIdx.x] = 1.f / sum;
}
__global__ void enc_wide_scale_kernel(float *__restrict__ out, const float *__restrict__ factor, int rows, int stride, int dim) {
    const size_t total = (size_t)rows * dim;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / dim), d = (int)(i - (size_t)r * dim);
        out[(size_t)r * stride + d] *= factor[r];
    }
}
static bool encoder_wide(int total_tokens, int heads, int kv_heads, int head_dim, int window, int num_global) {
    static const bool no_tc = getenv("FLLM_CUDA_NO_ATTN_TC") != nullptr;
    return !no_tc && window <= 0 && num_global <= 0 && fllm_cc() >= 75 && !fllm_exact_math() && head_dim > 128 && head_dim <= ENC_FULL_MAX_D && head_dim % 8 == 0 &&
           total_tokens >= 256 && kv_heads > 0 && heads % kv_heads == 0;
}
// Queries per chunk: at most 8 million scores (48 MB) at a time.
static int encoder_wide_chunk(int total_tokens) {
    const int rows = ((8 << 20) / total_tokens) & ~63;
    return rows < 64 ? 64 : (rows > total_tokens ? total_tokens : rows);
}
static size_t encoder_wide_bytes(int total_tokens, int head_dim) {
    const size_t chunk = encoder_wide_chunk(total_tokens), scores = chunk * total_tokens;
    return 3 * (size_t)total_tokens * head_dim * sizeof(__half) + scores * (sizeof(float) + sizeof(__half)) + (chunk + 64) * sizeof(float);
}
// 0: done, -1: the library has no product for this (nothing was written), otherwise an error
static int encoder_attention_wide(cudaStream_t s, const EncoderAttnArgs &a, void *ws) {
    const int n = a.total_tokens, dim = a.head_dim, chunk = encoder_wide_chunk(n);
    const size_t half_bytes = (size_t)n * dim;
    float *score = static_cast<float *>(ws), *inv_sum = score + (size_t)chunk * n;  // (the larger types first: every part is aligned)
    __half *qh = reinterpret_cast<__half *>(inv_sum + ((chunk + 63) & ~63)), *kt = qh + half_bytes, *vh = kt + half_bytes, *p = vh + half_bytes;
    const auto grid = [](size_t values) { const size_t g = (values + 255) / 256; return (unsigned)(g > 65535 ? 65535 : g); };
    const int q_stride = a.heads * dim, kv_stride = a.kv_heads * dim, per_kv = a.heads / a.kv_heads;
    for (int h = 0; h < a.heads; ++h) {
        const int kh = h / per_kv;
        enc_wide_half_kernel<false><<<grid(half_bytes), 256, 0, s>>>(a.q + (size_t)h * dim, qh, n, q_stride, dim);
        if (h % per_kv == 0) {
            enc_wide_half_kernel<true><<<grid(half_bytes), 256, 0, s>>>(a.k + (size_t)kh * dim, kt, n, kv_stride, dim);
            enc_wide_half_kernel<false><<<grid(half_bytes), 256, 0, s>>>(a.v + (size_t)kh * dim, vh, n, kv_stride, dim);
        }
        for (int from = 0; from < n; from += chunk) {
            const int rows = n - from < chunk ? n - from : chunk;
            float *out = a.out + (size_t)from * q_stride + (size_t)h * dim;
            if (fllm_cublaslt_hgemm_nn_fp32_try(s, kt, n, qh + (size_t)from * dim, dim, score, n, n, rows, dim, a.scale * ENC_WIDE_SCALE * ENC_WIDE_SCALE, 0.f) != 0)
                return h == 0 && from == 0 ? -1 : fllm_set_error("encoder attention: no product for %d x %d scores", rows, n);
            enc_wide_softmax_kernel<<<rows, 256, 0, s>>>(score, p, inv_sum, n);
            if (fllm_cublaslt_hgemm_nn_fp32_try(s, vh, dim, p, n, out, q_stride, dim, rows, n, ENC_WIDE_SCALE, 0.f) != 0)
                return h == 0 && from == 0 ? -1 : fllm_set_error("encoder attention: no product for %d x %d values", rows, dim);
            enc_wide_scale_kernel<<<grid((size_t)rows * dim), 256, 0, s>>>(out, inv_sum, rows, q_stride, dim);
        }
    }
    return fllm_check_launch("encoder attention");
}
#endif  // !__HIPCC__

// The tensor-core attention takes this call: full attention, heads of at most 128 values.
static bool encoder_tc(int heads, int kv_heads, int head_dim, int window, int num_global) {
    static const bool no_tc = getenv("FLLM_CUDA_NO_ATTN_TC") != nullptr;
    return !no_tc && window <= 0 && num_global <= 0 && fllm_cc() >= 75 && !fllm_exact_math() && head_dim > 0 && head_dim <= 128 && kv_heads > 0 &&
           heads % kv_heads == 0;
}
static size_t encoder_packed_values(int total_tokens, int kv_heads, int head_dim) {
    return (size_t)((total_tokens + 31) / 32) * 32 * kv_heads * (head_dim <= 64 ? 64 : 128);
}
size_t fllm_attn_encoder_ws_bytes(int total_tokens, int heads, int kv_heads, int head_dim, int window, int num_global) {
#if !defined(__HIPCC__)
    if (encoder_wide(total_tokens, heads, kv_heads, head_dim, window, num_global)) return encoder_wide_bytes(total_tokens, head_dim);
#endif
    static const bool no_pack = getenv("FLLM_CUDA_NO_ATTN_PACK") != nullptr;
    // (up to 64 queries a tile is read once, packing it first would only add work)
    if (no_pack || total_tokens <= 64 || !encoder_tc(heads, kv_heads, head_dim, window, num_global)) return 0;
    return 2 * encoder_packed_values(total_tokens, kv_heads, head_dim) * sizeof(__half) + ((size_t)((total_tokens + 31) / 32) + 1) * kv_heads * sizeof(float);
}

#if !defined(__HIPCC__)
// `ws`: room for the packed keys and values, nullptr: the attention kernel converts them itself.
static int encoder_tc_launch(cudaStream_t s, EncoderAttnArgs a, void *ws) {
    if (ws) {
        const size_t n = encoder_packed_values(a.kv_tokens, a.kv_heads, a.head_dim);
        __half *kp = static_cast<__half *>(ws), *vp = kp + n;
        const dim3 tiles((a.kv_tokens + 31) / 32, a.kv_heads);
        float *k_max = reinterpret_cast<float *>(vp + n), *v_max = k_max + (size_t)tiles.x * a.kv_heads;
        cudaMemsetAsync(k_max, 0, ((size_t)tiles.x + 1) * a.kv_heads * sizeof(float), s);
        EncoderAttnArgs kv = a;
        kv.total_tokens = a.kv_tokens;
        if (a.head_dim <= 64) {
            encoder_pack_kv_kernel<64, true><<<tiles, 128, 0, s>>>(kv, kp, vp, k_max, v_max);
            encoder_pack_kv_kernel<64, false><<<tiles, 128, 0, s>>>(kv, kp, vp, k_max, v_max);
        } else {
            encoder_pack_kv_kernel<128, true><<<tiles, 128, 0, s>>>(kv, kp, vp, k_max, v_max);
            encoder_pack_kv_kernel<128, false><<<tiles, 128, 0, s>>>(kv, kp, vp, k_max, v_max);
        }
        a.kp = kp;
        a.vp = vp;
        a.k_max = k_max;
        a.v_max = v_max;
    }
    constexpr int W = ENC_TC_WARPS, BR = W * 16;
    dim3 grid((a.total_tokens + BR - 1) / BR, a.heads);
    if (a.head_dim <= 64) {
        if (ws) encoder_attention_tc_kernel<64, true, W><<<grid, W * 32, 0, s>>>(a);
        else encoder_attention_tc_kernel<64, false, W><<<grid, W * 32, 0, s>>>(a);
    } else {
        if (ws) encoder_attention_tc_kernel<128, true, W><<<grid, W * 32, 0, s>>>(a);
        else encoder_attention_tc_kernel<128, false, W><<<grid, W * 32, 0, s>>>(a);
    }
    return fllm_check_launch("encoder attention");
}
#endif

// Every query with all keys of another sequence (text conditioning of a video model). -1: not for these shapes or this card, nothing was launched.
size_t fllm_attn_cross_ws_bytes(int kv_len, int heads, int kv_heads, int head_dim) {
    return head_dim > 128 ? 0 : fllm_attn_encoder_ws_bytes(kv_len > 64 ? kv_len : 65, heads, kv_heads, head_dim, 0, 0);
}
int fllm_attn_cross_launch(cudaStream_t s, const float *q, const float *k, const float *v, float *out, int q_len, int kv_len, int heads, int kv_heads,
                           int head_dim, float scale, void *ws, size_t ws_bytes) {
#if !defined(__HIPCC__)
    if (q_len <= 0 || kv_len <= 0 || !encoder_tc(heads, kv_heads, head_dim, 0, 0)) return -1;
    EncoderAttnArgs a{};
    a.q = q;
    a.k = k;
    a.v = v;
    a.out = out;
    a.batch_size = 1;
    a.total_tokens = q_len;
    a.kv_tokens = kv_len;
    a.heads = heads;
    a.kv_heads = kv_heads;
    a.head_dim = head_dim;
    a.scale = scale;
    const size_t need = fllm_attn_cross_ws_bytes(kv_len, heads, kv_heads, head_dim);
    return encoder_tc_launch(s, a, need > 0 && ws_bytes >= need ? ws : nullptr);
#else
    return -1;
#endif
}

int fllm_attn_encoder_launch(cudaStream_t s, const float *q, const float *k, const float *v, float *out,
                             const int32_t *cu_seqlens, int batch_size, int total_tokens,
                             int heads, int kv_heads, int head_dim, float scale, int window,
                             const int32_t *global_tokens, int num_global, void *ws, size_t ws_bytes) {
    if (total_tokens <= 0 || heads <= 0 || head_dim <= 0 || head_dim > (window <= 0 && num_global <= 0 ? ENC_FULL_MAX_D : ENC_MAX_D)) {
        return fllm_set_error("invalid dimensions for encoder attention");
    }
    EncoderAttnArgs a;
    a.q = q;
    a.k = k;
    a.v = v;
    a.out = out;
    a.cu_seqlens = cu_seqlens;
    a.batch_size = batch_size;
    a.total_tokens = a.kv_tokens = total_tokens;
    a.heads = heads;
    a.kv_heads = kv_heads;
    a.head_dim = head_dim;
    a.scale = scale;
    a.window = window;
    a.global_tokens = global_tokens;
    a.num_global = num_global;

    // Fast bidirectional attention (Z-Image, FLUX, VAE MidAttention).
    if (window <= 0 && num_global <= 0) {
#if !defined(__HIPCC__)
        if (encoder_tc(heads, kv_heads, head_dim, window, num_global)) {
            const size_t need = fllm_attn_encoder_ws_bytes(total_tokens, heads, kv_heads, head_dim, window, num_global);
            return encoder_tc_launch(s, a, need > 0 && ws_bytes >= need ? ws : nullptr);
        }
        if (batch_size == 1 && ws && encoder_wide(total_tokens, heads, kv_heads, head_dim, window, num_global) &&
            ws_bytes >= encoder_wide_bytes(total_tokens, head_dim)) {
            if (const int rc = encoder_attention_wide(s, a, ws); rc != -1) return rc;
        }
#endif
        if (head_dim <= 128) {
            constexpr int BR = 8;
            dim3 grid((total_tokens + BR - 1) / BR, heads);
            encoder_attention_tiled_kernel<BR, 16, 128><<<grid, BR * FLLM_WARP, 0, s>>>(a);
        } else if (head_dim <= 256) {
            constexpr int BR = 4;
            dim3 grid((total_tokens + BR - 1) / BR, heads);
            encoder_attention_tiled_kernel<BR, 8, 256><<<grid, BR * FLLM_WARP, 0, s>>>(a);
        } else if (head_dim > 512) {
            constexpr int BR = 2;
            dim3 grid((total_tokens + BR - 1) / BR, heads);
            encoder_attention_tiled_kernel<BR, 2, ENC_FULL_MAX_D><<<grid, BR * FLLM_WARP, 0, s>>>(a);
        } else {
            constexpr int BR = 4;
            dim3 grid((total_tokens + BR - 1) / BR, heads);
            encoder_attention_tiled_kernel<BR, 4, 512><<<grid, BR * FLLM_WARP, 0, s>>>(a);
        }
    } else {
        int blocks = total_tokens * heads;
        encoder_attention_kernel<<<blocks, ENC_WARPS * 32, 0, s>>>(a);
    }
    return fllm_check_launch("encoder attention");
}
