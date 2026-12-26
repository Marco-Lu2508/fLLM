// fLLM CUDA backend: mixture-of-experts on the device. Routing for every gating variant the host path knows (softmax or sigmoid
// scores, selection bias, group-limited selection, renormalisation, scale), the sort of token-expert pairs into expert-major
// blocks, a grouped tensor-core GEMM that serves all experts of a projection in one launch, and the weighted combination with the
// shared expert.
//
// The algorithms follow the structure of vLLM's MoE path (Apache-2.0, https://github.com/vllm-project/vllm): `grouped_topk` and
// `topk_softmax` for the routing, `moe_align_block_size` for the sort/pad step (sorted_token_ids, expert_ids per block,
// num_tokens_post_padded) and `fused_moe` for the "one launch, expert-major tiles" GEMM. No code is copied; the kernels are written for
// this engine's weight layouts (the `decode16` decoders of common.cuh feed shared memory exactly as in tc_gemm.cu) and activations
// (FP32 in, FP32 out). All shapes that depend on the routing are padded to upper bounds, nothing is read back by the host, so every
// launch can be recorded in a CUDA graph.
//
//   routing:   logits[row][E] -> ids[row][k], weights[row][k]
//   align:     ids -> sorted[pair slots] (pair p = token * k + j, padded per expert to multiples of the tile), block_expert[block],
//              num_post (the padded length)
//   gemm:      Y[p][m] = sum_c W[e(p)][m][c] * X[p / xdiv][c]  (optionally: gate/up in one pass with the GLU applied in the epilogue)
//   combine:   out[t] = sum_j w[t][j] * y[t * k + j] (+ gate[t] * shared[t])
#include <float.h>
#include <limits.h>

#include "common.cuh"
#include "fllm_cuda_internal.h"
#include "mma_util.cuh"

// ---------------------------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------------------------
constexpr int MOE_ROUTE_WARPS = 4;
constexpr int MOE_MAX_EXPERTS = 1024;
constexpr int MOE_MAX_GROUPS = 64;
constexpr int MOE_MAX_K = 32;

__host__ __device__ constexpr size_t moe_route_warp_bytes(int experts) {
    return (size_t)(2 * experts + MOE_MAX_GROUPS + MOE_MAX_K) * 4 + (size_t)((experts + 3) & ~3);
}

// One warp per token. Scores = softmax or sigmoid of the logits; the selection value adds the bias; with groups the best
// `groups_used` groups (by their top score, or the sum of their two best when `top2`) stay eligible; the k best selection values win
// (ties to the lower expert index); the weights are the scores without bias, optionally divided by their sum (+ eps), times `scale`.
__global__ void __launch_bounds__(MOE_ROUTE_WARPS * 32)
moe_route2_kernel(const float *__restrict__ logits, const float *__restrict__ bias, int32_t *__restrict__ ids, float *__restrict__ w,
                  int rows, int experts, int k, int sigmoid, int normalize, float scale, float eps, int groups, int groups_used,
                  int top2) {
    extern __shared__ __align__(16) unsigned char moe_route_smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * MOE_ROUTE_WARPS + warp;
    if (row >= rows) return;
    unsigned char *base = moe_route_smem + (size_t)warp * moe_route_warp_bytes(experts);
    float *scores = reinterpret_cast<float *>(base);
    float *sel = scores + experts;
    float *gval = sel + experts;
    int32_t *chosen = reinterpret_cast<int32_t *>(gval + MOE_MAX_GROUPS);
    unsigned char *taken = reinterpret_cast<unsigned char *>(chosen + MOE_MAX_K);
    const float *l = logits + (size_t)row * experts;

    if (!sigmoid) {
        float m = -3.0e38f;
        for (int e = lane; e < experts; e += 32) m = fmaxf(m, l[e]);
        m = warp_max(m);
        float sum = 0.f;
        for (int e = lane; e < experts; e += 32) {
            const float x = expf(l[e] - m);
            scores[e] = x;
            sum += x;
        }
        sum = warp_sum(sum);
        for (int e = lane; e < experts; e += 32) scores[e] = scores[e] / sum;
    } else {
        for (int e = lane; e < experts; e += 32) scores[e] = 1.0f / (1.0f + expf(-l[e]));
    }
    for (int e = lane; e < experts; e += 32) {
        sel[e] = scores[e] + (bias ? bias[e] : 0.f);
        taken[e] = 0;
    }
    __syncwarp();

    if (groups > 1) {
        const int per = experts / groups;
        for (int g = lane; g < groups; g += 32) {
            float t1 = -INFINITY, t2 = -INFINITY;
            for (int j = 0; j < per; j++) {
                const float v = sel[g * per + j];
                if (v > t1) {
                    t2 = t1;
                    t1 = v;
                } else if (v > t2) {
                    t2 = v;
                }
            }
            gval[g] = (top2 && per >= 2) ? t1 + t2 : t1;
        }
        __syncwarp();
        const int keep = groups_used < groups ? groups_used : groups;
        for (int g = lane; g < groups; g += 32) {
            int rank = 0;
            for (int h = 0; h < groups; h++)
                if (gval[h] > gval[g] || (gval[h] == gval[g] && h < g)) rank++;
            if (rank >= keep)
                for (int j = 0; j < per; j++) sel[g * per + j] = -INFINITY;
        }
        __syncwarp();
    }

    for (int j = 0; j < k; j++) {
        float best = -INFINITY;
        int bi = INT_MAX;
        for (int e = lane; e < experts; e += 32) {
            if (taken[e]) continue;
            const float v = sel[e];
            if (v > best || (v == best && e < bi)) {
                best = v;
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
        if (lane == 0) {
            if (bi < experts) taken[bi] = 1;
            chosen[j] = bi < experts ? bi : 0;
        }
        __syncwarp();
    }

    float total = 0.f;
    for (int j = 0; j < k; j++) total += scores[chosen[j]];
    total += eps;
    if (lane < k) {
        const int id = chosen[lane];
        const float sc = scores[id];
        ids[(size_t)row * k + lane] = id;
        w[(size_t)row * k + lane] = (normalize ? sc / total : sc) * scale;
    }
}

int fllm_moe_route2_launch(cudaStream_t s, const float *logits, const float *bias, int32_t *ids, float *w, int rows, int experts, int k,
                           int sigmoid, int normalize, float scale, float eps, int groups, int groups_used, int top2) {
    if (rows <= 0) return 0;
    if (k < 1 || k > MOE_MAX_K || experts < k || experts > MOE_MAX_EXPERTS) return fllm_set_error("moe_route: unsupported expert counts (%d experts, k %d)", experts, k);
    if (groups > 1 && (groups > MOE_MAX_GROUPS || experts % groups != 0 || groups_used < 1))
        return fllm_set_error("moe_route: unsupported group counts (%d experts, %d groups, %d used)", experts, groups, groups_used);
    const size_t smem = moe_route_warp_bytes(experts) * MOE_ROUTE_WARPS;
    if (smem > 48 * 1024) return fllm_set_error("moe_route: too many experts");
    moe_route2_kernel<<<(rows + MOE_ROUTE_WARPS - 1) / MOE_ROUTE_WARPS, MOE_ROUTE_WARPS * 32, smem, s>>>(
        logits, bias, ids, w, rows, experts, k, sigmoid, normalize, scale, eps, groups, groups_used, top2);
    return fllm_check_launch("moe_route2");
}

// ---------------------------------------------------------------------------------------------
// Sort / align (one block): pairs grouped by (local) expert, every expert padded to a multiple of `block`.
// Experts outside [expert_offset, expert_offset + num_local) are dropped (their rows of y stay as they were).
// ---------------------------------------------------------------------------------------------
__global__ void moe_align_kernel(const int32_t *__restrict__ ids, int32_t *__restrict__ sorted, int32_t *__restrict__ block_expert,
                                 int32_t *__restrict__ num_post, int pairs, int expert_offset, int num_local, int block,
                                 int max_padded) {
    extern __shared__ int moe_align_smem[];
    int *cnt = moe_align_smem;               // [num_local]
    int *start = cnt + num_local;            // [num_local + 1]
    int *cur = start + num_local + 1;        // [num_local]
    for (int e = threadIdx.x; e < num_local; e += blockDim.x) {
        cnt[e] = 0;
        cur[e] = 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p] - expert_offset;
        if ((unsigned)e < (unsigned)num_local) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < num_local; e++) {
            start[e] = acc;
            acc += ((cnt[e] + block - 1) / block) * block;
        }
        start[num_local] = acc;
        num_post[0] = acc;
    }
    __syncthreads();
    const int max_blocks = max_padded / block;
    for (int i = threadIdx.x; i < max_padded; i += blockDim.x) sorted[i] = pairs;
    for (int b = threadIdx.x; b < max_blocks; b += blockDim.x) block_expert[b] = -1;
    __syncthreads();
    for (int e = threadIdx.x; e < num_local; e += blockDim.x)
        for (int b = start[e] / block; b < start[e + 1] / block; b++) block_expert[b] = e;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p] - expert_offset;
        if ((unsigned)e < (unsigned)num_local) sorted[start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

int fllm_moe_align_launch(cudaStream_t s, const int32_t *ids, int32_t *sorted, int32_t *block_expert, int32_t *num_post, int pairs,
                          int expert_offset, int num_local, int block) {
    if (pairs <= 0) return 0;
    if (num_local < 1 || block < 1) return fllm_set_error("moe_align: invalid expert count or block size");
    const size_t smem = (size_t)(3 * num_local + 1) * sizeof(int);
    if (smem > 48 * 1024) return fllm_set_error("moe_align: too many experts");
    const int max_padded = (int)((((size_t)pairs + (size_t)num_local * (block - 1)) + block - 1) / block * block);
    moe_align_kernel<<<1, 1024, smem, s>>>(ids, sorted, block_expert, num_post, pairs, expert_offset, num_local, block, max_padded);
    return fllm_check_launch("moe_align");
}

// Resident-mask sort (one block): pairs grouped by expert, pairs whose expert is missing
// (mask[e] == 0) dropped exactly like experts outside the local range. The mask is one byte per
// expert (any nonzero value counts as resident).
__global__ void moe_align_masked_kernel(const int32_t *__restrict__ ids, const signed char *__restrict__ mask,
                                        int32_t *__restrict__ sorted, int32_t *__restrict__ block_expert,
                                        int32_t *__restrict__ num_post, int pairs, int num_local, int block,
                                        int max_padded) {
    extern __shared__ int moe_align_masked_smem[];
    int *cnt = moe_align_masked_smem;               // [num_local]
    int *start = cnt + num_local;                   // [num_local + 1]
    int *cur = start + num_local + 1;               // [num_local]
    for (int e = threadIdx.x; e < num_local; e += blockDim.x) {
        cnt[e] = 0;
        cur[e] = 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        if ((unsigned)e < (unsigned)num_local && mask[e] != 0) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < num_local; e++) {
            start[e] = acc;
            acc += ((cnt[e] + block - 1) / block) * block;
        }
        start[num_local] = acc;
        num_post[0] = acc;
    }
    __syncthreads();
    const int max_blocks = max_padded / block;
    for (int i = threadIdx.x; i < max_padded; i += blockDim.x) sorted[i] = pairs;
    for (int b = threadIdx.x; b < max_blocks; b += blockDim.x) block_expert[b] = -1;
    __syncthreads();
    for (int e = threadIdx.x; e < num_local; e += blockDim.x)
        for (int b = start[e] / block; b < start[e + 1] / block; b++) block_expert[b] = e;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        if ((unsigned)e < (unsigned)num_local && mask[e] != 0) sorted[start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

int fllm_moe_align_masked_launch(cudaStream_t s, const int32_t *ids, const signed char *mask, int32_t *sorted,
                                 int32_t *block_expert, int32_t *num_post, int pairs, int num_local, int block) {
    if (pairs <= 0) return 0;
    if (!mask || num_local < 1 || block < 1) return fllm_set_error("moe_align_masked: invalid mask or expert count");
    const size_t smem = (size_t)(3 * num_local + 1) * sizeof(int);
    if (smem > 48 * 1024) return fllm_set_error("moe_align_masked: too many experts");
    const int max_padded = (int)((((size_t)pairs + (size_t)num_local * (block - 1)) + block - 1) / block * block);
    moe_align_masked_kernel<<<1, 1024, smem, s>>>(ids, mask, sorted, block_expert, num_post, pairs, num_local, block, max_padded);
    return fllm_check_launch("moe_align_masked");
}

// ---------------------------------------------------------------------------------------------
// Grouped GEMM over the experts (tensor cores, FP16 inputs, FP32 accumulation). Same scheme as tc_gemm.cu: the weight tile of the
// block is decoded straight into shared memory, the activation tile is converted from FP32, mma.sync m16n8k16. The block takes one
// run of `BN` sorted pairs of one expert; blocks past num_post and padding slots do nothing.
// ---------------------------------------------------------------------------------------------
template <int BN>
struct MoeTile {
    static constexpr int BM = 128, BK = 64, LD = BK + 8;
    static constexpr int WM = BN >= 64 ? 2 : 4;
    static constexpr int WN = BN / 16;
    static constexpr int NT = WM * WN * 32;
    static constexpr int MI = BM / WM / 16;
    static constexpr int NI = BN / WN / 8;
    static constexpr int APT = BM * BK / 16 / NT;
    static constexpr int RPK = BK / 16;
    static constexpr int BRUNS = BN * RPK;
    static constexpr int BPT = (BRUNS + NT - 1) / NT;
    static constexpr size_t SMEM = (size_t)(BM + BN) * LD * sizeof(__half);
    static_assert(NI == 2 && MI >= 2 && MI % 2 == 0 && APT >= 1, "tile shape");
};

__device__ __forceinline__ void moe_load16_x_h2(const float *p, int e0, int cols, float scale, bool has_pw, __half2 *out) {
    if (e0 + 16 <= cols) {
        const float4 *q = reinterpret_cast<const float4 *>(p + e0);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float4 v = __ldg(q + i);
            if (has_pw) {
                v.x *= scale;
                v.y *= scale;
                v.z *= scale;
                v.w *= scale;
            }
            out[2 * i] = __floats2half2_rn(v.x, v.y);
            out[2 * i + 1] = __floats2half2_rn(v.z, v.w);
        }
    } else {
        float x[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float v = e0 + i < cols ? __ldg(p + e0 + i) : 0.f;
            x[i] = has_pw ? v * scale : v;
        }
#pragma unroll
        for (int i = 0; i < 8; i++) out[i] = __floats2half2_rn(x[2 * i], x[2 * i + 1]);
    }
}

template <int GROUP>
__device__ __forceinline__ void moe_decode16_q4z_h2(const uint8_t *rp, int run, __half2 *out) {
    constexpr int width = GROUP / 2 + 3;
    const int blk = (run * 16) / GROUP;
    const uint8_t *b = rp + (size_t)blk * width;
    const uint16_t d_bits = ld16_a1(b + GROUP / 2);
    const uint32_t z = (uint32_t)(b[GROUP / 2 + 2] & 15u);
    const __half2 hs = __half2half2(__ushort_as_half(d_bits));
    const __half2 hnb = __half2half2(__ushort_as_half((uint16_t)(0xE400u | z)));
    const int off = (run * 16) % GROUP;
    const uint8_t *qs = b + off / 2;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(qs);
    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    const uint32_t shift = (uint32_t)(addr & 3u) * 8u;
    uint32_t lo32 = p32[0], hi32 = p32[1];
    if (shift) {
        const uint32_t w2 = p32[2];
        lo32 = __funnelshift_r(lo32, hi32, shift);
        hi32 = __funnelshift_r(hi32, w2, shift);
    }
    const uint32_t words[2] = {lo32, hi32};
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t w = words[i];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t bx = (w >> (j * 8)) & 0xffu;
            const __half2 q = __halves2half2(__ushort_as_half((uint16_t)(0x6400u | (bx & 15u))),
                                              __ushort_as_half((uint16_t)(0x6400u | (bx >> 4))));
            out[i * 4 + j] = __hmul2(__hadd2(q, hnb), hs);
        }
    }
}

__device__ __forceinline__ void moe_decode16_q4k_h2(const uint8_t *rp, int run, __half2 *out) {
    const uint8_t *b = rp + (size_t)(run >> 4) * 144;
    const int local = (run & 15) * 16, g = local >> 5;
    const float d = h2f_bits(ld16_a1(b)), dmin = h2f_bits(ld16_a1(b + 2));
    float sc, mn;
    scale_min_k4(b + 4, g, sc, mn);
    const __half2 hds = __half2half2(__float2half(d * sc));
    const __half2 hneg_dm = __half2half2(__float2half(-dmin * mn));
    const __half2 hm1024 = __half2half2(__ushort_as_half(0xE400u));
    const uint8_t *qs = b + 16 + (g >> 1) * 32 + (local & 31);
    uint32_t words[4];
    if ((reinterpret_cast<uintptr_t>(qs) & 15) == 0) {
        const uint4 v = *reinterpret_cast<const uint4 *>(qs);
        words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
    } else {
        memcpy(words, qs, 16);
    }
    const int shift = (g & 1) * 4;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t x = (words[k] >> shift) & 0x0F0F0F0Fu;
        const __half2 q0 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | (x & 15u))),
                                                  __ushort_as_half((uint16_t)(0x6400u | ((x >> 8) & 15u)))),
                                   hm1024);
        const __half2 q1 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | ((x >> 16) & 15u))),
                                                  __ushort_as_half((uint16_t)(0x6400u | (x >> 24)))),
                                   hm1024);
        out[2 * k] = __hfma2(q0, hds, hneg_dm);
        out[2 * k + 1] = __hfma2(q1, hds, hneg_dm);
    }
}

__device__ __forceinline__ void moe_decode16_q8_0_h2(const uint8_t *rp, int run, int cols, __half2 *out) {
    const int blk = run >> 1, nb = ((cols + 255) & ~255) >> 5;
    const __half2 hd = __half2half2(__ushort_as_half(ld16_a1(rp + (size_t)blk * 2)));
    const __half2 hm1152 = __half2half2(__ushort_as_half(0xE480u));
    const uint8_t *qs = rp + (size_t)nb * 2 + (size_t)blk * 32 + (run & 1) * 16;
    uint32_t words[4];
    memcpy(words, qs, 16);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t x = words[k] ^ 0x80808080u;
        const __half2 q0 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | (x & 0xffu))),
                                                  __ushort_as_half((uint16_t)(0x6400u | ((x >> 8) & 0xffu)))),
                                   hm1152);
        const __half2 q1 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | ((x >> 16) & 0xffu))),
                                                  __ushort_as_half((uint16_t)(0x6400u | (x >> 24)))),
                                   hm1152);
        out[2 * k] = __hmul2(q0, hd);
        out[2 * k + 1] = __hmul2(q1, hd);
    }
}

__device__ __forceinline__ uint32_t moe_x_vsub4(uint32_t a, uint32_t b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
__device__ __forceinline__ uint32_t moe_x_sign_mask(uint32_t bits) { return ((bits * 0x00204081u) & 0x01010101u) * 0xffu; }
__device__ __forceinline__ uint32_t moe_x_negate(uint32_t g, uint32_t mask) { return moe_x_vsub4(g ^ mask, mask); }

__device__ __forceinline__ void moe_s8_4_to_h2(uint32_t w4, __half2 hm1152, __half2 *out) {
    const uint32_t x = w4 ^ 0x80808080u;
    const __half2 q0 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | (x & 0xffu))),
                                              __ushort_as_half((uint16_t)(0x6400u | ((x >> 8) & 0xffu)))),
                               hm1152);
    const __half2 q1 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | ((x >> 16) & 0xffu))),
                                              __ushort_as_half((uint16_t)(0x6400u | (x >> 24)))),
                               hm1152);
    out[0] = q0;
    out[1] = q1;
}

template <int KIND>
struct MoeIqSmem {
    static constexpr int N = KIND == KIND_IQ2_XXS ? 256 : (KIND == KIND_IQ2_XS ? 512 : (KIND == KIND_IQ2_S ? 1024 : 1));
    static constexpr int IQ1N = KIND == KIND_IQ1_S ? 2048 : 1;
    static constexpr bool NEED_SIGNS = (KIND == KIND_IQ2_XXS || KIND == KIND_IQ2_XS);
    uint32_t lo[N];
    uint32_t hi[N];
    uint16_t iq1s[IQ1N];
    uint8_t signs[NEED_SIGNS ? 128 : 1];
};

template <int KIND>
__device__ __forceinline__ void moe_iq_load_smem(MoeIqSmem<KIND> &sm) {
    if constexpr (KIND == KIND_IQ2_XXS) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            const uint64_t g = kIq2xxsGrid[i];
            sm.lo[i] = (uint32_t)g;
            sm.hi[i] = (uint32_t)(g >> 32);
        }
    } else if constexpr (KIND == KIND_IQ2_XS) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            const uint64_t g = kIq2xsGrid[i];
            sm.lo[i] = (uint32_t)g;
            sm.hi[i] = (uint32_t)(g >> 32);
        }
    } else if constexpr (KIND == KIND_IQ2_S) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
            const uint64_t g = kIq2sGrid[i];
            sm.lo[i] = (uint32_t)g;
            sm.hi[i] = (uint32_t)(g >> 32);
        }
    } else if constexpr (KIND == KIND_IQ1_S) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const uint64_t v = kIq1sGrid[i];
            uint32_t packed = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) packed |= ((uint32_t)(v >> (8 * j)) & 3u) << (2 * j);
            sm.iq1s[i] = (uint16_t)packed;
        }
    }
    if constexpr (MoeIqSmem<KIND>::NEED_SIGNS) {
        if (threadIdx.x < 128) sm.signs[threadIdx.x] = kIqSigns[threadIdx.x];
    }
}

__device__ __forceinline__ void moe_decode16_q2_0_h2(const uint8_t *rp, int run, __half2 *out) {
    const uint8_t *b = rp + (size_t)(run >> 2) * 18;
    const __half2 hd = __half2half2(__ushort_as_half(ld16(b)));
    const __half2 hm1025 = __half2half2(__ushort_as_half(0xE401u));
    const uint32_t qword = iq_ld32(b + 2 + (run & 3) * 4);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t qb = (qword >> (8 * i)) & 0xffu;
        const __half2 q0 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | (qb & 3u))),
                                                  __ushort_as_half((uint16_t)(0x6400u | ((qb >> 2) & 3u)))),
                                   hm1025);
        const __half2 q1 = __hadd2(__halves2half2(__ushort_as_half((uint16_t)(0x6400u | ((qb >> 4) & 3u))),
                                                  __ushort_as_half((uint16_t)(0x6400u | ((qb >> 6) & 3u)))),
                                   hm1025);
        out[2 * i] = __hmul2(q0, hd);
        out[2 * i + 1] = __hmul2(q1, hd);
    }
}

template <uint32_t KIND>
__device__ __forceinline__ void moe_decode16_iq_h2(const uint8_t *rp, int run, const MoeIqSmem<KIND> &sm, __half2 *out) {
    const uint8_t *b = rp + (size_t)(run >> 4) * kind_iq_block_bytes(KIND);
    const int local = (run & 15) * 16;
    const float d = h2f_bits(ld16(b));
    const int ib32 = local >> 5, l0 = (local >> 3) & 3;
    const __half2 hm1152 = __half2half2(__ushort_as_half(0xE480u));
    if constexpr (KIND == KIND_IQ2_XXS) {
        const uint32_t lo = iq_ld32(b + 2 + ib32 * 8), hi = iq_ld32(b + 2 + ib32 * 8 + 4);
        const __half2 hsc = __float2half2_rn(d * (0.5f + (float)(hi >> 28)) * 0.25f);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t gidx = (lo >> (8 * l)) & 0xffu;
            const uint32_t sg = sm.signs[(hi >> (7 * l)) & 0x7fu];
            const uint32_t w0 = moe_x_negate(sm.lo[gidx], moe_x_sign_mask(sg & 15u));
            const uint32_t w1 = moe_x_negate(sm.hi[gidx], moe_x_sign_mask((sg >> 4) & 15u));
            moe_s8_4_to_h2(w0, hm1152, out + 4 * e);
            moe_s8_4_to_h2(w1, hm1152, out + 4 * e + 2);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) out[j] = __hmul2(out[j], hsc);
    } else if constexpr (KIND == KIND_IQ2_XS) {
        const uint32_t sc = b[66 + ib32];
        const __half2 hsc = __float2half2_rn(d * (0.5f + (float)(l0 >= 2 ? sc >> 4 : sc & 15u)) * 0.25f);
        const uint32_t v2 = iq_ld32(b + 2 + ib32 * 8 + l0 * 2);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t v = (v2 >> (16 * e)) & 0xffffu;
            const uint32_t gidx = v & 0x1ffu;
            const uint32_t sg = sm.signs[v >> 9];
            const uint32_t w0 = moe_x_negate(sm.lo[gidx], moe_x_sign_mask(sg & 15u));
            const uint32_t w1 = moe_x_negate(sm.hi[gidx], moe_x_sign_mask((sg >> 4) & 15u));
            moe_s8_4_to_h2(w0, hm1152, out + 4 * e);
            moe_s8_4_to_h2(w1, hm1152, out + 4 * e + 2);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) out[j] = __hmul2(out[j], hsc);
    } else if constexpr (KIND == KIND_IQ2_S) {
        const uint32_t sc = b[74 + ib32], qh = b[66 + ib32];
        const __half2 hsc = __float2half2_rn(d * (0.5f + (float)(l0 >= 2 ? sc >> 4 : sc & 15u)) * 0.25f);
        const uint32_t qs2 = ld16(b + 2 + ib32 * 4 + l0);
        const uint32_t sg2 = ld16(b + 34 + ib32 * 4 + l0);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t gidx = ((qs2 >> (8 * e)) & 0xffu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint32_t sg = (sg2 >> (8 * e)) & 0xffu;
            const uint32_t w0 = moe_x_negate(sm.lo[gidx], moe_x_sign_mask(sg & 15u));
            const uint32_t w1 = moe_x_negate(sm.hi[gidx], moe_x_sign_mask((sg >> 4) & 15u));
            moe_s8_4_to_h2(w0, hm1152, out + 4 * e);
            moe_s8_4_to_h2(w1, hm1152, out + 4 * e + 2);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) out[j] = __hmul2(out[j], hsc);
    } else if constexpr (KIND == KIND_IQ1_S) {
        const uint32_t qh = ld16(b + 34 + ib32 * 2);
        const float sc = d * (float)(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const __half2 hsc = __float2half2_rn(sc);
        const __half2 hdm = __float2half2_rn(sc * delta);
        const uint32_t qs2 = ld16(b + 2 + ib32 * 4 + l0);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t gidx = ((qs2 >> (8 * e)) & 0xffu) | (((qh >> (3 * l)) & 7u) << 8);
            const uint16_t packed = sm.iq1s[gidx];
            const uint32_t b0 = packed & 0xffu;
            const uint32_t m0 = (b0 & 0x03u) | ((b0 & 0x0Cu) << 6) | ((b0 & 0x30u) << 12) | ((b0 & 0xC0u) << 18);
            const uint32_t w0 = m0 | (((m0 & 0x02020202u) >> 1) * 0xfeu);
            const uint32_t b1 = packed >> 8;
            const uint32_t m1 = (b1 & 0x03u) | ((b1 & 0x0Cu) << 6) | ((b1 & 0x30u) << 12) | ((b1 & 0xC0u) << 18);
            const uint32_t w1 = m1 | (((m1 & 0x02020202u) >> 1) * 0xfeu);
            moe_s8_4_to_h2(w0, hm1152, out + 4 * e);
            moe_s8_4_to_h2(w1, hm1152, out + 4 * e + 2);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) out[j] = __hfma2(out[j], hsc, hdm);
    }
}

__device__ __forceinline__ void moe_store16_h2(__half *dst, const __half2 *v) {
    const uint4 *src = reinterpret_cast<const uint4 *>(v);
    uint4 *d = reinterpret_cast<uint4 *>(dst);
    d[0] = src[0];
    d[1] = src[1];
}

// glu_mode 0: SwiGLU, 1: GeGLU (tanh), 2: gpt-oss clamped SwiGLU (alpha, limit), 3: SiTU (alpha=beta, limit=linear_beta)
__device__ __forceinline__ float moe_glu(float g, float u, int mode, float alpha, float limit) {
    if (mode == 2) {
        const float gc = fminf(g, limit);
        const float uc = fminf(fmaxf(u, -limit), limit);
        return (uc + 1.f) * gc / (1.f + expf(-alpha * gc));
    }
    if (mode == 3) {
        const float ub = limit > 0.f ? limit * tanhf(u / limit) : u;
        return alpha * tanhf(g / alpha) / (1.f + expf(-g)) * ub;
    }
    return fllm_glu(g, u, mode);
}

template <uint32_t KIND, int BN, bool GLU>
__global__ void __launch_bounds__(MoeTile<BN>::NT)
moe_tc_kernel(const uint8_t *const *__restrict__ wtab, const uint8_t *const *__restrict__ wtab2, const float *const *__restrict__ btab,
              const float *const *__restrict__ btab2, const float *__restrict__ w_scales, const float *__restrict__ X,
              const float *__restrict__ pw, float *__restrict__ Y, const int32_t *__restrict__ sorted,
              const int32_t *__restrict__ block_expert, const int32_t *__restrict__ num_post, int rows, int cols, int pairs,
              int xdiv, int glu_mode, float alpha, float limit) {
#if FLLM_TC
    using T = MoeTile<BN>;
    if ((int)blockIdx.y * BN >= num_post[0]) return;
    const int e = block_expert[blockIdx.y];
    if (e < 0) return;
    __shared__ MoeIqSmem<(int)KIND> iq_sm;
    if constexpr (KIND == KIND_IQ2_XXS || KIND == KIND_IQ2_XS || KIND == KIND_IQ2_S || KIND == KIND_IQ1_S) {
        moe_iq_load_smem<(int)KIND>(iq_sm);
        __syncthreads();
    }
    extern __shared__ __align__(16) unsigned char moe_tc_smem[];
    __half *As = reinterpret_cast<__half *>(moe_tc_smem);       // [BM][LD]
    __half *Bs = As + (size_t)T::BM * T::LD;                    // [BN][LD]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % T::WM, wn = warp / T::WM;
    constexpr int HALF = T::BM / T::WM / 2;  // gate rows (and up rows) per warp when the two projections share the tile
    const int m0 = blockIdx.x * (GLU ? T::BM / 2 : T::BM);
    const size_t row_bytes = kind_row_bytes(KIND, cols);
    const int ktiles = (cols + T::BK - 1) / T::BK;
    const int32_t *my_sorted = sorted + (size_t)blockIdx.y * BN;

    const uint8_t *wrow[T::APT];
    const float *srow[T::APT];  // FP8B: the tile scales (128 x 128 tiles) of the row, behind the codes of the expert matrix
    {
        const uint8_t *Wg = wtab[e];
        if (!Wg) return;
        const uint8_t *Wu = GLU ? wtab2[e] : nullptr;
#pragma unroll
        for (int i = 0; i < T::APT; i++) {
            const int s = (tid + i * T::NT) / T::RPK;
            int row;
            const uint8_t *Wb = Wg;
            if (GLU) {
                const int wmi = s / (2 * HALF), tt = s % (2 * HALF);
                row = m0 + wmi * HALF + tt % HALF;
                if (tt >= HALF) Wb = Wu;
            } else {
                row = m0 + s;
            }
            wrow[i] = row < rows ? Wb + (size_t)row * row_bytes : nullptr;
            srow[i] = nullptr;
            if constexpr (KIND == KIND_FP8B) {
                if (row < rows) srow[i] = reinterpret_cast<const float *>(Wb + (size_t)rows * cols) + (size_t)(row >> 7) * ((cols + 127) >> 7);
            }
        }
    }
    const float *xrow[T::BPT];
    float xsc[T::BPT];
#pragma unroll
    for (int i = 0; i < T::BPT; i++) {
        const int run = tid + i * T::NT;
        const int p = run < T::BRUNS ? my_sorted[run / T::RPK] : pairs;
        xrow[i] = p < pairs ? X + (size_t)(p / xdiv) * cols : nullptr;
        xsc[i] = (pw && p < pairs) ? pw[p] : 1.f;
    }

    float acc[T::MI][T::NI][4];
#pragma unroll
    for (int a = 0; a < T::MI; a++)
#pragma unroll
        for (int b = 0; b < T::NI; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;

    alignas(16) __half2 wv[T::APT][8];
    alignas(16) __half2 xv[T::BPT][8];
    auto fetch = [&](int kt) {
#pragma unroll
        for (int i = 0; i < T::APT; i++) {
            const int k = kt * T::BK + ((tid + i * T::NT) % T::RPK) * 16;
            if (wrow[i]) {
                if constexpr (KIND == KIND_Q4Z32) {
                    moe_decode16_q4z_h2<32>(wrow[i], k >> 4, wv[i]);
                } else if constexpr (KIND == KIND_Q4Z64) {
                    moe_decode16_q4z_h2<64>(wrow[i], k >> 4, wv[i]);
                } else if constexpr (KIND == KIND_Q4Z128) {
                    moe_decode16_q4z_h2<128>(wrow[i], k >> 4, wv[i]);
                } else if constexpr (KIND == KIND_Q4_K) {
                    moe_decode16_q4k_h2(wrow[i], k >> 4, wv[i]);
                } else if constexpr (KIND == KIND_Q8_0) {
                    moe_decode16_q8_0_h2(wrow[i], k >> 4, cols, wv[i]);
                } else if constexpr (KIND == KIND_Q2_0) {
                    moe_decode16_q2_0_h2(wrow[i], k >> 4, wv[i]);
                } else if constexpr (KIND == KIND_IQ2_XXS || KIND == KIND_IQ2_XS || KIND == KIND_IQ2_S || KIND == KIND_IQ1_S) {
                    moe_decode16_iq_h2<KIND>(wrow[i], k >> 4, iq_sm, wv[i]);
                } else {
                    float tmp[16];
                    decode16<KIND>(wrow[i], k >> 4, cols, tmp);
                    if constexpr (KIND == KIND_FP8B) {
                        // the tile scale of the 16 codes (a run never straddles two 128-wide tiles); past the end of the row the activations are zero
                        const float sc = k < cols ? __ldg(srow[i] + (k >> 7)) : 0.f;
#pragma unroll
                        for (int j = 0; j < 16; j++) tmp[j] *= sc;
                    }
#pragma unroll
                    for (int j = 0; j < 8; j++) wv[i][j] = __floats2half2_rn(tmp[2 * j], tmp[2 * j + 1]);
                }
            } else {
                const __half2 zero = __halves2half2(__ushort_as_half(0), __ushort_as_half(0));
#pragma unroll
                for (int j = 0; j < 8; j++) wv[i][j] = zero;
            }
        }
#pragma unroll
        for (int i = 0; i < T::BPT; i++) {
            const int k = kt * T::BK + ((tid + i * T::NT) % T::RPK) * 16;
            if (xrow[i]) {
                moe_load16_x_h2(xrow[i], k, cols, xsc[i], pw != nullptr, xv[i]);
            } else {
                const __half2 zero = __halves2half2(__ushort_as_half(0), __ushort_as_half(0));
#pragma unroll
                for (int j = 0; j < 8; j++) xv[i][j] = zero;
            }
        }
    };
    auto stash = [&]() {
#pragma unroll
        for (int i = 0; i < T::APT; i++) {
            const int run = tid + i * T::NT;
            moe_store16_h2(As + (size_t)(run / T::RPK) * T::LD + (run % T::RPK) * 16, wv[i]);
        }
#pragma unroll
        for (int i = 0; i < T::BPT; i++) {
            const int run = tid + i * T::NT;
            if (run < T::BRUNS) moe_store16_h2(Bs + (size_t)(run / T::RPK) * T::LD + (run % T::RPK) * 16, xv[i]);
        }
    };

    fetch(0);
    stash();
    __syncthreads();
    for (int kt = 0; kt < ktiles; kt++) {
        if (kt + 1 < ktiles) fetch(kt + 1);
#pragma unroll
        for (int kk = 0; kk < T::BK; kk += 16) {
            uint32_t af[T::MI][4], bf[T::NI][2];
#pragma unroll
            for (int mi = 0; mi < T::MI; mi++)
                ldmatrix4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                          As + (size_t)(wm * (T::BM / T::WM) + mi * 16 + (lane & 15)) * T::LD + kk + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < T::NI / 2; np++)
                ldmatrix4(bf[np * 2][0], bf[np * 2][1], bf[np * 2 + 1][0], bf[np * 2 + 1][1],
                          Bs + (size_t)(wn * (BN / T::WN) + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * T::LD + kk +
                              ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int mi = 0; mi < T::MI; mi++)
#pragma unroll
                for (int ni = 0; ni < T::NI; ni++) mma16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
        }
        if (kt + 1 < ktiles) {
            __syncthreads();
            stash();
            __syncthreads();
        }
    }

    const int g = lane >> 2, t = lane & 3;
    const float ws = w_scales ? w_scales[e] : 1.f;
    const float *bg = btab ? btab[e] : nullptr;
    if (!GLU) {
#pragma unroll
        for (int mi = 0; mi < T::MI; mi++)
#pragma unroll
            for (int ni = 0; ni < T::NI; ni++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int m = m0 + wm * (T::BM / T::WM) + mi * 16 + g + (c >> 1) * 8;
                    const int p = my_sorted[wn * (BN / T::WN) + ni * 8 + 2 * t + (c & 1)];
                    if (m < rows && p < pairs) Y[(size_t)p * rows + m] = acc[mi][ni][c] * ws + (bg ? bg[m] : 0.f);
                }
    } else {
        const float *bu = btab2 ? btab2[e] : nullptr;
#pragma unroll
        for (int mi = 0; mi < T::MI / 2; mi++)
#pragma unroll
            for (int ni = 0; ni < T::NI; ni++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int m = m0 + wm * HALF + mi * 16 + g + (c >> 1) * 8;
                    const int p = my_sorted[wn * (BN / T::WN) + ni * 8 + 2 * t + (c & 1)];
                    if (m < rows && p < pairs) {
                        const float gv = acc[mi][ni][c] * ws + (bg ? bg[m] : 0.f);
                        const float uv = acc[mi + T::MI / 2][ni][c] * ws + (bu ? bu[m] : 0.f);
                        Y[(size_t)p * rows + m] = moe_glu(gv, uv, glu_mode, alpha, limit);
                    }
                }
    }
#endif
}

struct MoeGemmArgs {
    const void *const *wtab, *const *wtab2, *const *btab, *const *btab2;
    const float *w_scales, *X, *pw;
    float *Y;
    const int32_t *sorted, *block_expert, *num_post;
    int rows, cols, pairs, xdiv, max_blocks, glu_mode;
    float alpha, limit;
};

template <uint32_t KIND, int BN, bool GLU>
static int moe_tc_run(cudaStream_t s, const MoeGemmArgs &a) {
    using T = MoeTile<BN>;
    if (T::SMEM > (size_t)fllm_smem_limit()) return fllm_set_error("moe_grouped: the device offers too little shared memory");
    static bool configured[16] = {false};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && !configured[dev]) {
        cudaFuncSetAttribute(moe_tc_kernel<KIND, BN, GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)T::SMEM);
        configured[dev] = true;
    }
    const int per_block = GLU ? T::BM / 2 : T::BM;
    const dim3 grid((a.rows + per_block - 1) / per_block, a.max_blocks), block(T::NT);
    moe_tc_kernel<KIND, BN, GLU><<<grid, block, T::SMEM, s>>>(
        reinterpret_cast<const uint8_t *const *>(a.wtab), reinterpret_cast<const uint8_t *const *>(a.wtab2),
        reinterpret_cast<const float *const *>(a.btab), reinterpret_cast<const float *const *>(a.btab2), a.w_scales, a.X, a.pw, a.Y,
        a.sorted, a.block_expert, a.num_post, a.rows, a.cols, a.pairs, a.xdiv, a.glu_mode, a.alpha, a.limit);
    return fllm_check_launch("moe_grouped");
}

template <int BN, bool GLU>
static int moe_tc_kind(cudaStream_t s, uint32_t kind, const MoeGemmArgs &a) {
    switch (kind) {
        case KIND_F16: return moe_tc_run<KIND_F16, BN, GLU>(s, a);
        case KIND_BF16: return moe_tc_run<KIND_BF16, BN, GLU>(s, a);
        case KIND_Q4_0: return moe_tc_run<KIND_Q4_0, BN, GLU>(s, a);
        case KIND_Q4_1: return moe_tc_run<KIND_Q4_1, BN, GLU>(s, a);
        case KIND_Q5_0: return moe_tc_run<KIND_Q5_0, BN, GLU>(s, a);
        case KIND_Q5_1: return moe_tc_run<KIND_Q5_1, BN, GLU>(s, a);
        case KIND_Q8_0: return moe_tc_run<KIND_Q8_0, BN, GLU>(s, a);
        case KIND_IQ4_NL: return moe_tc_run<KIND_IQ4_NL, BN, GLU>(s, a);
        case KIND_MXFP4: return moe_tc_run<KIND_MXFP4, BN, GLU>(s, a);
        case KIND_Q4_K: return moe_tc_run<KIND_Q4_K, BN, GLU>(s, a);
        case KIND_Q5_K: return moe_tc_run<KIND_Q5_K, BN, GLU>(s, a);
        case KIND_Q6_K: return moe_tc_run<KIND_Q6_K, BN, GLU>(s, a);
        case KIND_Q2_K: return moe_tc_run<KIND_Q2_K, BN, GLU>(s, a);
        case KIND_Q2_0: return moe_tc_run<KIND_Q2_0, BN, GLU>(s, a);
        case KIND_Q3_K: return moe_tc_run<KIND_Q3_K, BN, GLU>(s, a);
        case KIND_IQ2_XXS: return moe_tc_run<KIND_IQ2_XXS, BN, GLU>(s, a);
        case KIND_IQ2_XS: return moe_tc_run<KIND_IQ2_XS, BN, GLU>(s, a);
        case KIND_IQ3_XXS: return moe_tc_run<KIND_IQ3_XXS, BN, GLU>(s, a);
        case KIND_IQ1_S: return moe_tc_run<KIND_IQ1_S, BN, GLU>(s, a);
        case KIND_IQ3_S: return moe_tc_run<KIND_IQ3_S, BN, GLU>(s, a);
        case KIND_IQ2_S: return moe_tc_run<KIND_IQ2_S, BN, GLU>(s, a);
        case KIND_IQ1_M: return moe_tc_run<KIND_IQ1_M, BN, GLU>(s, a);
        case KIND_NVFP4: return moe_tc_run<KIND_NVFP4, BN, GLU>(s, a);
        case KIND_Q4Z32: return moe_tc_run<KIND_Q4Z32, BN, GLU>(s, a);
        case KIND_Q4Z64: return moe_tc_run<KIND_Q4Z64, BN, GLU>(s, a);
        case KIND_Q4Z128: return moe_tc_run<KIND_Q4Z128, BN, GLU>(s, a);
        case KIND_Q8Z32: return moe_tc_run<KIND_Q8Z32, BN, GLU>(s, a);
        case KIND_Q8Z64: return moe_tc_run<KIND_Q8Z64, BN, GLU>(s, a);
        case KIND_Q8Z128: return moe_tc_run<KIND_Q8Z128, BN, GLU>(s, a);
        case KIND_FP8B: return moe_tc_run<KIND_FP8B, BN, GLU>(s, a);
        default: return fllm_set_error("moe_grouped: unsupported weight type %d", kind);
    }
}

__device__ __forceinline__ void moe_qs_mma(int &c0, int &c1, uint32_t a, uint32_t b) {
#if FLLM_TC
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#else
    (void)c0; (void)c1; (void)a; (void)b;
#endif
}

__device__ __forceinline__ uint32_t moe_qs_byte(const uint4 &h, int i) {
    const uint32_t w = i < 4 ? h.y : (i < 8 ? h.z : h.w);
    return (w >> ((i & 3) * 8)) & 0xffu;
}

__device__ __forceinline__ void moe_qs_scmin(const uint4 &h, int g, float &sc, float &mn) {
    if (g < 4) {
        sc = (float)(moe_qs_byte(h, g) & 63u);
        mn = (float)(moe_qs_byte(h, g + 4) & 63u);
    } else {
        sc = (float)((moe_qs_byte(h, g + 4) & 15u) | ((moe_qs_byte(h, g - 4) >> 6) << 4));
        mn = (float)((moe_qs_byte(h, g + 4) >> 4) | ((moe_qs_byte(h, g) >> 6) << 4));
    }
}

static __global__ void moe_qs_quant_kernel(const float *__restrict__ x, int8_t *__restrict__ xq, float2 *__restrict__ xs, size_t groups) {
    const size_t gid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gid >= groups) return;
    const float v = x[gid * 32 + lane];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dx = amax / 127.f;
    const int q = amax > 0.f ? __float2int_rn(v * (127.f / amax)) : 0;
    float xsum = v;
    for (int o = 16; o > 0; o >>= 1) xsum += __shfl_xor_sync(0xffffffffu, xsum, o);
    xq[gid * 32 + lane] = (int8_t)q;
    if (lane == 0) xs[gid] = make_float2(dx, xsum);
}

template <int BLOCK_BN, int NT, int R, int W, bool GLU>
__global__ void __launch_bounds__(W * 32)
moe_qs_q4k_kernel(const uint8_t *const *__restrict__ wtab, const uint8_t *const *__restrict__ wtab2,
                  const float *const *__restrict__ btab, const float *const *__restrict__ btab2,
                  const int8_t *__restrict__ Xq, const float2 *__restrict__ Xs, const float *__restrict__ pw, float *__restrict__ Y,
                  const int32_t *__restrict__ sorted, const int32_t *__restrict__ block_expert, const int32_t *__restrict__ num_post,
                  int rows, int cols, int pairs, int xdiv, int glu_mode, float alpha, float limit) {
#if FLLM_TC
    constexpr int SUB = BLOCK_BN / 16;
    const int blk = SUB > 1 ? (blockIdx.y / SUB) : blockIdx.y;
    const int sub = SUB > 1 ? (blockIdx.y % SUB) : 0;
    if (blk * BLOCK_BN >= num_post[0]) return;
    const int e = block_expert[blk];
    if (e < 0) return;
    const int32_t *sub_sorted = sorted + (size_t)blk * BLOCK_BN + sub * 16;
    if (sub && sub_sorted[0] >= pairs) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kq = lane & 3, rr = lane >> 2;
    const int nsb = cols >> 8, sg = cols >> 5;
    const size_t rowb = (size_t)nsb * 144;
    const int row_base = (blockIdx.x * W + warp) * (8 * R);
    if (row_base >= rows) return;

    const bool use_nt1 = NT > 1 && (sub_sorted[8] < pairs);
    const uint8_t *Wg = wtab[e];
    if (!Wg) return;
    const uint8_t *Wu = GLU ? wtab2[e] : nullptr;
    const uint8_t *rpg[R], *rpu[GLU ? R : 1];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int row = row_base + r * 8 + rr;
        const size_t off = (size_t)(row < rows ? row : rows - 1) * rowb;
        rpg[r] = Wg + off;
        if constexpr (GLU) rpu[r] = Wu + off;
    }

    const int p0 = sub_sorted[rr];
    const bool tv0 = p0 < pairs;
    const int8_t *xp0 = Xq + (size_t)(tv0 ? (p0 / xdiv) : 0) * cols + 8 * kq;
    const int ps0a = sub_sorted[kq * 2], ps0b = sub_sorted[kq * 2 + 1];
    const int px0a = ps0a < pairs ? (ps0a / xdiv) : -1;
    const int px0b = ps0b < pairs ? (ps0b / xdiv) : -1;

    const int p1 = use_nt1 ? sub_sorted[8 + rr] : pairs;
    const bool tv1 = p1 < pairs;
    const int8_t *xp1 = Xq + (size_t)(tv1 ? (p1 / xdiv) : 0) * cols + 8 * kq;
    const int ps1a = use_nt1 ? sub_sorted[8 + kq * 2] : pairs;
    const int ps1b = use_nt1 ? sub_sorted[8 + kq * 2 + 1] : pairs;
    const int px1a = ps1a < pairs ? (ps1a / xdiv) : -1;
    const int px1b = ps1b < pairs ? (ps1b / xdiv) : -1;

    float accg[R][2][2] = {};
    float accu[GLU ? R : 1][2][2] = {};

    for (int sb = 0; sb < nsb; sb++) {
        uint4 hg[R], hu[GLU ? R : 1];
#pragma unroll
        for (int r = 0; r < R; r++) {
            hg[r] = __ldg(reinterpret_cast<const uint4 *>(rpg[r] + (size_t)sb * 144));
            if constexpr (GLU) hu[r] = __ldg(reinterpret_cast<const uint4 *>(rpu[r] + (size_t)sb * 144));
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint2 qvg[R], qvu[GLU ? R : 1];
#pragma unroll
            for (int r = 0; r < R; r++) {
                qvg[r] = __ldg(reinterpret_cast<const uint2 *>(rpg[r] + (size_t)sb * 144 + 16 + 32 * j + 8 * kq));
                if constexpr (GLU) qvu[r] = __ldg(reinterpret_cast<const uint2 *>(rpu[r] + (size_t)sb * 144 + 16 + 32 * j + 8 * kq));
            }
#pragma unroll
            for (int hi = 0; hi < 2; hi++) {
                const int q = j * 2 + hi;
                const uint2 xb0 = tv0 ? __ldg(reinterpret_cast<const uint2 *>(xp0 + (size_t)sb * 256 + 64 * j + 32 * hi)) : make_uint2(0u, 0u);
                const float2 s0a = px0a >= 0 ? __ldg(Xs + (size_t)px0a * sg + sb * 8 + q) : make_float2(0.f, 0.f);
                const float2 s0b = px0b >= 0 ? __ldg(Xs + (size_t)px0b * sg + sb * 8 + q) : make_float2(0.f, 0.f);
                uint2 xb1 = make_uint2(0u, 0u);
                float2 s1a = make_float2(0.f, 0.f), s1b = make_float2(0.f, 0.f);
                if (use_nt1) {
                    xb1 = tv1 ? __ldg(reinterpret_cast<const uint2 *>(xp1 + (size_t)sb * 256 + 64 * j + 32 * hi)) : make_uint2(0u, 0u);
                    s1a = px1a >= 0 ? __ldg(Xs + (size_t)px1a * sg + sb * 8 + q) : make_float2(0.f, 0.f);
                    s1b = px1b >= 0 ? __ldg(Xs + (size_t)px1b * sg + sb * 8 + q) : make_float2(0.f, 0.f);
                }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const uint32_t wx = hi ? (qvg[r].x >> 4) & 0x0F0F0F0Fu : qvg[r].x & 0x0F0F0F0Fu;
                    const uint32_t wy = hi ? (qvg[r].y >> 4) & 0x0F0F0F0Fu : qvg[r].y & 0x0F0F0F0Fu;
                    float sc, mn;
                    moe_qs_scmin(hg[r], q, sc, mn);
                    const float ds = h2f_bits((uint16_t)(hg[r].x & 0xffffu)) * sc;
                    const float dm = h2f_bits((uint16_t)(hg[r].x >> 16)) * mn;
                    {
                        int ia0 = 0, ia1 = 0;
                        moe_qs_mma(ia0, ia1, wx, xb0.x);
                        moe_qs_mma(ia0, ia1, wy, xb0.y);
                        accg[r][0][0] += ds * s0a.x * (float)ia0 - dm * s0a.y;
                        accg[r][0][1] += ds * s0b.x * (float)ia1 - dm * s0b.y;
                    }
                    if (use_nt1) {
                        int ia0 = 0, ia1 = 0;
                        moe_qs_mma(ia0, ia1, wx, xb1.x);
                        moe_qs_mma(ia0, ia1, wy, xb1.y);
                        accg[r][1][0] += ds * s1a.x * (float)ia0 - dm * s1a.y;
                        accg[r][1][1] += ds * s1b.x * (float)ia1 - dm * s1b.y;
                    }
                    if constexpr (GLU) {
                        const uint32_t uwx = hi ? (qvu[r].x >> 4) & 0x0F0F0F0Fu : qvu[r].x & 0x0F0F0F0Fu;
                        const uint32_t uwy = hi ? (qvu[r].y >> 4) & 0x0F0F0F0Fu : qvu[r].y & 0x0F0F0F0Fu;
                        float usc, umn;
                        moe_qs_scmin(hu[r], q, usc, umn);
                        const float uds = h2f_bits((uint16_t)(hu[r].x & 0xffffu)) * usc;
                        const float udm = h2f_bits((uint16_t)(hu[r].x >> 16)) * umn;
                        {
                            int ia0 = 0, ia1 = 0;
                            moe_qs_mma(ia0, ia1, uwx, xb0.x);
                            moe_qs_mma(ia0, ia1, uwy, xb0.y);
                            accu[r][0][0] += uds * s0a.x * (float)ia0 - udm * s0a.y;
                            accu[r][0][1] += uds * s0b.x * (float)ia1 - udm * s0b.y;
                        }
                        if (use_nt1) {
                            int ia0 = 0, ia1 = 0;
                            moe_qs_mma(ia0, ia1, uwx, xb1.x);
                            moe_qs_mma(ia0, ia1, uwy, xb1.y);
                            accu[r][1][0] += uds * s1a.x * (float)ia0 - udm * s1a.y;
                            accu[r][1][1] += uds * s1b.x * (float)ia1 - udm * s1b.y;
                        }
                    }
                }
            }
        }
    }
    const float *bg = btab ? btab[e] : nullptr;
    const float *bu = (GLU && btab2) ? btab2[e] : nullptr;
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int row = row_base + r * 8 + rr;
        if (row >= rows) continue;
        const float b_g = bg ? bg[row] : 0.f;
        const float b_u = bu ? bu[row] : 0.f;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int p = sub_sorted[kq * 2 + c];
            if (p < pairs) {
                const float psc = pw ? pw[p] : 1.f;
                const float gv = accg[r][0][c] * psc + b_g;
                if constexpr (GLU) {
                    const float uv = accu[r][0][c] * psc + b_u;
                    Y[(size_t)p * rows + row] = moe_glu(gv, uv, glu_mode, alpha, limit);
                } else {
                    Y[(size_t)p * rows + row] = gv;
                }
            }
            if (use_nt1) {
                const int p2 = sub_sorted[8 + kq * 2 + c];
                if (p2 < pairs) {
                    const float psc = pw ? pw[p2] : 1.f;
                    const float gv = accg[r][1][c] * psc + b_g;
                    if constexpr (GLU) {
                        const float uv = accu[r][1][c] * psc + b_u;
                        Y[(size_t)p2 * rows + row] = moe_glu(gv, uv, glu_mode, alpha, limit);
                    } else {
                        Y[(size_t)p2 * rows + row] = gv;
                    }
                }
            }
        }
    }
#else
    (void)wtab; (void)wtab2; (void)btab; (void)btab2; (void)Xq; (void)Xs; (void)pw; (void)Y;
    (void)sorted; (void)block_expert; (void)num_post; (void)rows; (void)cols; (void)pairs; (void)xdiv;
    (void)glu_mode; (void)alpha; (void)limit;
#endif
}

template <int BLOCK_BN, int R, int W, bool GLU>
__global__ void __launch_bounds__(W * 32)
moe_qs_q6k_kernel(const uint8_t *const *__restrict__ wtab, const uint8_t *const *__restrict__ wtab2,
                  const float *const *__restrict__ btab, const float *const *__restrict__ btab2,
                  const int8_t *__restrict__ Xq, const float2 *__restrict__ Xs, const float *__restrict__ pw, float *__restrict__ Y,
                  const int32_t *__restrict__ sorted, const int32_t *__restrict__ block_expert, const int32_t *__restrict__ num_post,
                  int rows, int cols, int pairs, int xdiv, int glu_mode, float alpha, float limit) {
#if FLLM_TC
    constexpr int SUB = BLOCK_BN / 16;
    const int blk = SUB > 1 ? (blockIdx.y / SUB) : blockIdx.y;
    const int sub = SUB > 1 ? (blockIdx.y % SUB) : 0;
    if (blk * BLOCK_BN >= num_post[0]) return;
    const int e = block_expert[blk];
    if (e < 0) return;
    const int32_t *sub_sorted = sorted + (size_t)blk * BLOCK_BN + sub * 16;
    if (sub && sub_sorted[0] >= pairs) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kq = lane & 3, rr = lane >> 2;
    const int nsb = cols >> 8, sg = cols >> 5;
    const size_t rowb = (size_t)nsb * 224;
    const int row_base = (blockIdx.x * W + warp) * (8 * R);
    const uint8_t *Wg = wtab[e];
    if (!Wg || (GLU && !wtab2[e])) return;
    const uint8_t *Wu = GLU ? wtab2[e] : nullptr;
    const uint8_t *rpg[R], *rpu[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const size_t off = (size_t)min(row_base + r * 8 + rr, rows - 1) * rowb;
        rpg[r] = Wg + off;
        rpu[r] = GLU ? (Wu + off) : nullptr;
    }

    const int p0 = sub_sorted[rr];
    const bool tv0 = p0 < pairs;
    const int8_t *xp0 = tv0 ? (Xq + (size_t)(p0 / xdiv) * cols) : nullptr;
    const bool use_nt1 = sub_sorted[8] < pairs;
    const int p1 = use_nt1 ? sub_sorted[8 + rr] : pairs;
    const bool tv1 = p1 < pairs;
    const int8_t *xp1 = tv1 ? (Xq + (size_t)(p1 / xdiv) * cols) : nullptr;

    const int pa0 = sub_sorted[kq * 2], pb0 = sub_sorted[kq * 2 + 1];
    const int pa1 = sub_sorted[8 + kq * 2], pb1 = sub_sorted[8 + kq * 2 + 1];
    const float2 *xs0a = pa0 < pairs ? (Xs + (size_t)(pa0 / xdiv) * sg) : nullptr;
    const float2 *xs0b = pb0 < pairs ? (Xs + (size_t)(pb0 / xdiv) * sg) : nullptr;
    const float2 *xs1a = (use_nt1 && pa1 < pairs) ? (Xs + (size_t)(pa1 / xdiv) * sg) : nullptr;
    const float2 *xs1b = (use_nt1 && pb1 < pairs) ? (Xs + (size_t)(pb1 / xdiv) * sg) : nullptr;

    float accg[R][2][2], accu[R][2][2];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            accg[r][nt][0] = accg[r][nt][1] = 0.f;
            if constexpr (GLU) accu[r][nt][0] = accu[r][nt][1] = 0.f;
        }

    for (int sb = 0; sb < nsb; sb++) {
        uint4 sc_g[R], sc_u[R];
        float d_g[R], d_u[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bpg = rpg[r] + (size_t)sb * 224;
            sc_g[r] = __ldg(reinterpret_cast<const uint4 *>(bpg + 192));
            d_g[r] = h2f_bits(ld16(bpg + 208));
            if constexpr (GLU) {
                const uint8_t *bpu = rpu[r] + (size_t)sb * 224;
                sc_u[r] = __ldg(reinterpret_cast<const uint4 *>(bpu + 192));
                d_u[r] = h2f_bits(ld16(bpu + 208));
            }
        }
#pragma unroll
        for (int n = 0; n < 2; n++) {
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const size_t x_off0 = (size_t)(sb * 256 + n * 128 + g * 32) + 4 * kq;
                const uint32_t xb0_0 = tv0 ? __ldg(reinterpret_cast<const uint32_t *>(xp0 + x_off0)) : 0u;
                const uint32_t xb0_1 = tv0 ? __ldg(reinterpret_cast<const uint32_t *>(xp0 + x_off0 + 16)) : 0u;
                const uint32_t xb1_0 = (use_nt1 && tv1) ? __ldg(reinterpret_cast<const uint32_t *>(xp1 + x_off0)) : 0u;
                const uint32_t xb1_1 = (use_nt1 && tv1) ? __ldg(reinterpret_cast<const uint32_t *>(xp1 + x_off0 + 16)) : 0u;
                const int xsg = sb * 8 + n * 4 + g;
                const float dx0a = xs0a ? __ldg(&xs0a[xsg].x) : 0.f;
                const float dx0b = xs0b ? __ldg(&xs0b[xsg].x) : 0.f;
                const float dx1a = xs1a ? __ldg(&xs1a[xsg].x) : 0.f;
                const float dx1b = xs1b ? __ldg(&xs1b[xsg].x) : 0.f;
                const int lsh = (g >> 1) * 4, hsh = g * 2;
                const int ql_off = n * 64 + (g & 1) * 32 + 4 * kq;
                const int qh_off = 128 + n * 32 + 4 * kq;
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const uint8_t *bpg = rpg[r] + (size_t)sb * 224;
                    const uint32_t ql0 = __ldg(reinterpret_cast<const uint32_t *>(bpg + ql_off));
                    const uint32_t ql1 = __ldg(reinterpret_cast<const uint32_t *>(bpg + ql_off + 16));
                    const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t *>(bpg + qh_off));
                    const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t *>(bpg + qh_off + 16));
                    const uint32_t q6_0 = ((ql0 >> lsh) & 0x0F0F0F0Fu) | (((qh0 >> hsh) & 0x03030303u) << 4);
                    const uint32_t q6_1 = ((ql1 >> lsh) & 0x0F0F0F0Fu) | (((qh1 >> hsh) & 0x03030303u) << 4);
                    const uint32_t w0 = (q6_0 + 0x60606060u) ^ 0x80808080u;
                    const uint32_t w1 = (q6_1 + 0x60606060u) ^ 0x80808080u;
                    const uint32_t scw = (n == 0) ? ((g < 2) ? sc_g[r].x : sc_g[r].y) : ((g < 2) ? sc_g[r].z : sc_g[r].w);
                    const int sc0 = (int)(int8_t)((scw >> ((g & 1) * 16)) & 0xffu);
                    const int sc1 = (int)(int8_t)((scw >> ((g & 1) * 16 + 8)) & 0xffu);
                    int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
                    moe_qs_mma(a0, a1, w0, xb0_0);
                    moe_qs_mma(b0, b1, w1, xb0_1);
                    accg[r][0][0] += (d_g[r] * dx0a) * (float)(sc0 * a0 + sc1 * b0);
                    accg[r][0][1] += (d_g[r] * dx0b) * (float)(sc0 * a1 + sc1 * b1);
                    if (use_nt1) {
                        int c0 = 0, c1 = 0, e0 = 0, e1 = 0;
                        moe_qs_mma(c0, c1, w0, xb1_0);
                        moe_qs_mma(e0, e1, w1, xb1_1);
                        accg[r][1][0] += (d_g[r] * dx1a) * (float)(sc0 * c0 + sc1 * e0);
                        accg[r][1][1] += (d_g[r] * dx1b) * (float)(sc0 * c1 + sc1 * e1);
                    }
                    if constexpr (GLU) {
                        const uint8_t *bpu = rpu[r] + (size_t)sb * 224;
                        const uint32_t uql0 = __ldg(reinterpret_cast<const uint32_t *>(bpu + ql_off));
                        const uint32_t uql1 = __ldg(reinterpret_cast<const uint32_t *>(bpu + ql_off + 16));
                        const uint32_t uqh0 = __ldg(reinterpret_cast<const uint32_t *>(bpu + qh_off));
                        const uint32_t uqh1 = __ldg(reinterpret_cast<const uint32_t *>(bpu + qh_off + 16));
                        const uint32_t uq6_0 = ((uql0 >> lsh) & 0x0F0F0F0Fu) | (((uqh0 >> hsh) & 0x03030303u) << 4);
                        const uint32_t uq6_1 = ((uql1 >> lsh) & 0x0F0F0F0Fu) | (((uqh1 >> hsh) & 0x03030303u) << 4);
                        const uint32_t uw0 = (uq6_0 + 0x60606060u) ^ 0x80808080u;
                        const uint32_t uw1 = (uq6_1 + 0x60606060u) ^ 0x80808080u;
                        const uint32_t uscw = (n == 0) ? ((g < 2) ? sc_u[r].x : sc_u[r].y) : ((g < 2) ? sc_u[r].z : sc_u[r].w);
                        const int usc0 = (int)(int8_t)((uscw >> ((g & 1) * 16)) & 0xffu);
                        const int usc1 = (int)(int8_t)((uscw >> ((g & 1) * 16 + 8)) & 0xffu);
                        int ua0 = 0, ua1 = 0, ub0 = 0, ub1 = 0;
                        moe_qs_mma(ua0, ua1, uw0, xb0_0);
                        moe_qs_mma(ub0, ub1, uw1, xb0_1);
                        accu[r][0][0] += (d_u[r] * dx0a) * (float)(usc0 * ua0 + usc1 * ub0);
                        accu[r][0][1] += (d_u[r] * dx0b) * (float)(usc0 * ua1 + usc1 * ub1);
                        if (use_nt1) {
                            int uc0 = 0, uc1 = 0, ue0 = 0, ue1 = 0;
                            moe_qs_mma(uc0, uc1, uw0, xb1_0);
                            moe_qs_mma(ue0, ue1, uw1, xb1_1);
                            accu[r][1][0] += (d_u[r] * dx1a) * (float)(usc0 * uc0 + usc1 * ue0);
                            accu[r][1][1] += (d_u[r] * dx1b) * (float)(usc0 * uc1 + usc1 * ue1);
                        }
                    }
                }
            }
        }
    }

    const float *bg = btab ? btab[e] : nullptr;
    const float *bu = (GLU && btab2) ? btab2[e] : nullptr;
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int row = row_base + r * 8 + rr;
        if (row >= rows) continue;
        const float b_g = bg ? bg[row] : 0.f;
        const float b_u = bu ? bu[row] : 0.f;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int p = sub_sorted[kq * 2 + c];
            if (p < pairs) {
                const float psc = pw ? pw[p] : 1.f;
                const float gv = accg[r][0][c] * psc + b_g;
                if constexpr (GLU) {
                    const float uv = accu[r][0][c] * psc + b_u;
                    Y[(size_t)p * rows + row] = moe_glu(gv, uv, glu_mode, alpha, limit);
                } else {
                    Y[(size_t)p * rows + row] = gv;
                }
            }
            if (use_nt1) {
                const int p2 = sub_sorted[8 + kq * 2 + c];
                if (p2 < pairs) {
                    const float psc = pw ? pw[p2] : 1.f;
                    const float gv = accg[r][1][c] * psc + b_g;
                    if constexpr (GLU) {
                        const float uv = accu[r][1][c] * psc + b_u;
                        Y[(size_t)p2 * rows + row] = moe_glu(gv, uv, glu_mode, alpha, limit);
                    } else {
                        Y[(size_t)p2 * rows + row] = gv;
                    }
                }
            }
        }
    }
#else
    (void)wtab; (void)wtab2; (void)btab; (void)btab2; (void)Xq; (void)Xs; (void)pw; (void)Y;
    (void)sorted; (void)block_expert; (void)num_post; (void)rows; (void)cols; (void)pairs; (void)xdiv;
    (void)glu_mode; (void)alpha; (void)limit;
#endif
}

int fllm_moe_grouped_supported(uint32_t kind, int cols, int block) {
    switch (kind) {
        case KIND_F16: case KIND_BF16: case KIND_Q4_0: case KIND_Q4_1: case KIND_Q5_0: case KIND_Q5_1: case KIND_Q8_0:
        case KIND_IQ4_NL: case KIND_MXFP4: case KIND_Q4_K: case KIND_Q5_K: case KIND_Q6_K:
        case KIND_Q2_K: case KIND_Q3_K: case KIND_IQ2_XXS: case KIND_IQ2_XS: case KIND_IQ3_XXS: case KIND_IQ1_S:
        case KIND_IQ3_S: case KIND_IQ2_S: case KIND_IQ1_M: case KIND_NVFP4: case KIND_Q2_0:
        case KIND_Q4Z32: case KIND_Q4Z64: case KIND_Q4Z128:
        case KIND_Q8Z32: case KIND_Q8Z64: case KIND_Q8Z128:
        case KIND_FP8B: break;  // 128 x 128 tiles; FP8M (row scales behind the codes, or the W8A8 / Marlin layouts) has no grouped kernel
        default: return 0;
    }
    return (block == 16 || block == 64) && (cols & 15) == 0 && (cols % kind_block_elems(kind)) == 0 && fllm_cc() >= 75;
}

int fllm_moe_grouped_launch(cudaStream_t s, uint32_t kind, int glu, const void *const *wtab, const void *const *wtab2,
                            const void *const *btab, const void *const *btab2, const float *w_scales, const float *X, const float *pw, float *Y,
                            const int32_t *sorted, const int32_t *block_expert, const int32_t *num_post, int rows, int cols, int pairs,
                            int xdiv, int block, int max_blocks, int glu_mode, float alpha, float limit, void *scratch, size_t scratch_bytes) {
    if (pairs <= 0 || rows <= 0) return 0;
    if (!fllm_moe_grouped_supported(kind, cols, block) || xdiv < 1 || max_blocks < 1 || (glu && !wtab2))
        return fllm_set_error("moe_grouped: unsupported shape or weight type (kind %d, cols %d, block %d)", kind, cols, block);
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0) return fllm_set_error("moe_grouped: unaligned activations");
#if !defined(__HIPCC__)
    static const bool no_moe_qs = getenv("FLLM_CUDA_NO_MOE_QS") != nullptr;
    if ((kind == KIND_Q4_K || kind == KIND_Q6_K) && !no_moe_qs && !fllm_exact_math() && scratch && (cols & 255) == 0 && (block == 16 || block == 64) && !w_scales) {
        const int inputs = (pairs + xdiv - 1) / xdiv;
        const size_t xq_bytes = ((size_t)inputs * cols + 255) & ~size_t(255);
        const size_t need = xq_bytes + (size_t)inputs * (cols / 32) * sizeof(float2);
        if (need <= scratch_bytes) {
            fllm_x16_filled = false;
            fllm_x8_filled = false;
            int8_t *xq = static_cast<int8_t *>(scratch);
            float2 *xs = reinterpret_cast<float2 *>(static_cast<char *>(scratch) + xq_bytes);
            const size_t groups = (size_t)inputs * cols / 32;
            moe_qs_quant_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(X, xq, xs, groups);
            const uint8_t *const *wt = reinterpret_cast<const uint8_t *const *>(wtab);
            const uint8_t *const *wt2 = reinterpret_cast<const uint8_t *const *>(wtab2);
            const float *const *bt = reinterpret_cast<const float *const *>(btab);
            const float *const *bt2 = reinterpret_cast<const float *const *>(btab2);
            const int sub_blocks = max_blocks * (block == 64 ? 4 : 1);
            const dim3 grid((rows + 63) / 64, sub_blocks), blk(128);
            if (kind == KIND_Q4_K) {
                if (block == 16) {
                    if (glu) moe_qs_q4k_kernel<16, 2, 2, 4, true><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                    else moe_qs_q4k_kernel<16, 2, 2, 4, false><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                } else {
                    if (glu) moe_qs_q4k_kernel<64, 2, 2, 4, true><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                    else moe_qs_q4k_kernel<64, 2, 2, 4, false><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                }
            } else {
                if (block == 16) {
                    if (glu) moe_qs_q6k_kernel<16, 2, 4, true><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                    else moe_qs_q6k_kernel<16, 2, 4, false><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                } else {
                    if (glu) moe_qs_q6k_kernel<64, 2, 4, true><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                    else moe_qs_q6k_kernel<64, 2, 4, false><<<grid, blk, 0, s>>>(wt, wt2, bt, bt2, xq, xs, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, glu_mode, alpha, limit);
                }
            }
            return fllm_check_launch("moe_grouped_qs");
        }
    }
#endif
    MoeGemmArgs a{wtab, wtab2, btab, btab2, w_scales, X, pw, Y, sorted, block_expert, num_post, rows, cols, pairs, xdiv, max_blocks, glu_mode, alpha, limit};
    if (glu) return block == 16 ? moe_tc_kind<16, true>(s, kind, a) : moe_tc_kind<64, true>(s, kind, a);
    return block == 16 ? moe_tc_kind<16, false>(s, kind, a) : moe_tc_kind<64, false>(s, kind, a);
}

// ---------------------------------------------------------------------------------------------
// Combination: out[t][h] = sum_j w[t][j] * y[t * k + j][h] (+ shared[t][h] * gate[t]). A null `w` means weight 1 (Llama 4 scales the
// expert input instead); a null `gate` means 1. Summation order is fixed, so the result does not depend on the sort.
// ---------------------------------------------------------------------------------------------
template <bool F16_IO>
__global__ void moe_combine2_kernel(float *__restrict__ out, const float *__restrict__ y, const float *__restrict__ w,
                                    const float *__restrict__ shared, const float *__restrict__ gate, int tokens, int k, int hidden) {
    const size_t total = (size_t)tokens * hidden;
    const __half *yh = F16_IO ? reinterpret_cast<const __half *>(y) : nullptr;
    const __half *sh = (F16_IO && shared) ? reinterpret_cast<const __half *>(shared) : nullptr;
    __half *oh = F16_IO ? reinterpret_cast<__half *>(out) : nullptr;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(i / hidden), h = (int)(i % hidden);
        float acc = 0.f;
        for (int j = 0; j < k; j++) {
            const size_t yidx = ((size_t)t * k + j) * hidden + h;
            const float yv = F16_IO ? __half2float(yh[yidx]) : y[yidx];
            acc += (w ? w[(size_t)t * k + j] : 1.f) * yv;
        }
        if (shared) {
            const float sv = F16_IO ? __half2float(sh[i]) : shared[i];
            acc += sv * (gate ? gate[t] : 1.f);
        }
        if constexpr (F16_IO) oh[i] = __float2half(acc);
        else out[i] = acc;
    }
}

int fllm_moe_combine2_launch(cudaStream_t s, float *out, const float *y, const float *w, const float *shared, const float *gate, int tokens,
                             int k, int hidden, int act_dt) {
    const size_t total = (size_t)tokens * hidden;
    if (total == 0) return 0;
    if (act_dt != 0 && act_dt != 1) return fllm_set_error("moe_combine2: unsupported activation dtype");
    const size_t blocks = (total + 255) / 256;
    const unsigned grid = (unsigned)(blocks < 65535 * 4 ? blocks : 65535 * 4);
    if (act_dt == 1) moe_combine2_kernel<true><<<grid, 256, 0, s>>>(out, y, w, shared, gate, tokens, k, hidden);
    else moe_combine2_kernel<false><<<grid, 256, 0, s>>>(out, y, w, shared, gate, tokens, k, hidden);
    return fllm_check_launch("moe_combine2");
}

// gate[t] = sigmoid(g . x[t]) for the gated shared expert (Qwen2-MoE, Qwen3-Next)
template <bool F16_IO>
__global__ void moe_gate_scale_kernel(float *__restrict__ gate, const float *__restrict__ x, const float *__restrict__ g, int hidden) {
    const float *xt = F16_IO ? nullptr : (x + (size_t)blockIdx.x * hidden);
    const __half *xh = F16_IO ? (reinterpret_cast<const __half *>(x) + (size_t)blockIdx.x * hidden) : nullptr;
    float sum = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float xv = F16_IO ? __half2float(xh[i]) : xt[i];
        sum += xv * g[i];
    }
    sum = warp_sum(sum);
    __shared__ float part[8];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int i = 0; i < (int)(blockDim.x >> 5); i++) total += part[i];
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-total));
    }
}

int fllm_moe_gate_scale_launch(cudaStream_t s, float *gate, const float *x, const float *g, int tokens, int hidden, int act_dt) {
    if (tokens <= 0) return 0;
    if (act_dt != 0 && act_dt != 1) return fllm_set_error("moe_gate_scale: unsupported activation dtype");
    if (act_dt == 1) moe_gate_scale_kernel<true><<<tokens, 256, 0, s>>>(gate, x, g, hidden);
    else moe_gate_scale_kernel<false><<<tokens, 256, 0, s>>>(gate, x, g, hidden);
    return fllm_check_launch("moe_gate_scale");
}

// Zero experts of the LongCat-Flash router: ids >= routed return their input. zs[r] = sum of the weights of those pairs of row r (in pair order); with
// `rewrite` the pairs are redirected to expert 0 with weight 0 (the decode kernels index the expert tables by id).
__global__ void moe_zero_fold_kernel(int32_t *__restrict__ ids, float *__restrict__ w, float *__restrict__ zs, int rows, int k, int routed, int rewrite) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float sum = 0.f;
    for (int j = 0; j < k; j++) {
        const size_t p = (size_t)r * k + j;
        if (ids[p] >= routed) {
            sum += w[p];
            if (rewrite) {
                ids[p] = 0;
                w[p] = 0.f;
            }
        }
    }
    zs[r] = sum;
}

int fllm_moe_zero_fold_launch(cudaStream_t s, float *zs, int32_t *ids, float *w, int rows, int k, int routed, int rewrite) {
    if (rows <= 0) return 0;
    moe_zero_fold_kernel<<<(rows + 127) / 128, 128, 0, s>>>(ids, w, zs, rows, k, routed, rewrite);
    return fllm_check_launch("moe_zero_fold");
}
