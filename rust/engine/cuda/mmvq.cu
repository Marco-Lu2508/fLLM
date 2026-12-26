// fLLM CUDA backend: integer dot-product kernels for narrow batches (2..4 tokens) of Q4_K and Q6_K.
//
// The activations are quantized to int8 with one scale per 32 values (the Q8_1 layout) so that the
// weight nibbles can be multiplied with `dp4a`: four multiply-adds per instruction and no float
// conversion of the weights. One decoded weight word serves all tokens of the batch, and the int8
// activations are a quarter of the L1 traffic of the FP32 kernels in gemv2.cu. The 8-bit rounding of
// the activations costs about 1% relative error per output, the same trade llama.cpp makes; the
// single-token path keeps FP32 activations.
//
//   sum_k w x = dx * (d * sc * sum(q xq) - dmin * mn * sum(xq))          (Q4_K, per 32-value sub-block)
//   sum_k w x = dx * d * sc * (sum(q xq) - 32 * sum(xq))                 (Q6_K, per 16 values)
#include "common.cuh"
#include "fllm_cuda_internal.h"

// xq[n][k] = round(x / dx) per 32-group, xs[n][g] = {dx, dx * sum(xq)}. One warp per group.
__global__ void quantize_x8_kernel(const float *__restrict__ x, int8_t *__restrict__ xq, float2 *__restrict__ xs,
                                   size_t groups) {
    const size_t gid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gid >= groups) return;
    const float v = x[gid * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dx = amax / 127.f;
    const int q = amax > 0.f ? __float2int_rn(v * (127.f / amax)) : 0;
    int s = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    xq[gid * 32 + lane] = (int8_t)q;
    if (lane == 0) xs[gid] = make_float2(dx, dx * (float)s);
}

__device__ __forceinline__ uint32_t mv_byte(const uint4 &h, int i) {  // scale bytes live in h.y..h.w
    const uint32_t w = i < 4 ? h.y : (i < 8 ? h.z : h.w);
    return (w >> ((i & 3) * 8)) & 0xffu;
}
__device__ __forceinline__ void mv_scmin(const uint4 &h, int g, float &sc, float &mn) {
    if (g < 4) {
        sc = (float)(mv_byte(h, g) & 63u);
        mn = (float)(mv_byte(h, g + 4) & 63u);
    } else {
        sc = (float)((mv_byte(h, g + 4) & 15u) | ((mv_byte(h, g - 4) >> 6) << 4));
        mn = (float)((mv_byte(h, g + 4) >> 4) | ((mv_byte(h, g) >> 6) << 4));
    }
}

// Q4_K: chunk = 16 bytes of nibbles = 16 values of sub-block 2j (low) and of sub-block 2j + 1 (high).
template <int NB, int R, bool FIVE>
__global__ void __launch_bounds__(128)
mmvq_q4k_kernel(const uint8_t *W_, const int8_t *Xq_, const float2 *Xs_, float *Y_, const float *bias_,
                int rows, int cols, int batch, const uint8_t *const *wtab = nullptr, const int32_t *ids = nullptr,
                int xdiv = 1, const float *const *btab = nullptr, const float *w_scales = nullptr) {
    const float *bias = bias_;
    // mixture-of-experts: blockIdx.y picks the slot; its expert's weights come from `wtab`, its input vector is the
    // slot's token (slot / xdiv), its output row block follows the slot
    const uint8_t *W = W_;
    const int8_t *Xq = Xq_;
    const float2 *Xs = Xs_;
    float *Y = Y_;
    if (wtab) {
        const int slot = blockIdx.y;
        const int e = ids[slot];
        Y += (size_t)slot * rows;
        if (e < 0 || !wtab[e]) {
            if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y[r] = 0.f;
            return;
        }
        W = wtab[e];
        Xq += (size_t)(slot / xdiv) * cols;
        Xs += (size_t)(slot / xdiv) * (cols >> 5);
        if (btab) bias = btab[e];
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;
    const int nb = cols >> 8, nchunks = nb * 8, sg = cols >> 5;
    constexpr int BB = FIVE ? 176 : 144;
    const size_t rowb = (size_t)nb * BB;
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) rp[r] = W + (size_t)min(row0 + r, rows - 1) * rowb;
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = 0.f;

    for (int c0 = lane; c0 < nchunks; c0 += 64) {
        uint4 q[2][R], h[2][R], hb[2][R];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int c = c0 + 32 * u;
            if (c < nchunks) {
                const int blk = c >> 3, cc = c & 7;
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const uint8_t *bp = rp[r] + (size_t)blk * BB;
                    h[u][r] = __ldg(reinterpret_cast<const uint4 *>(bp));
                    q[u][r] = __ldg(reinterpret_cast<const uint4 *>(bp + (FIVE ? 48 : 16) + (cc >> 1) * 32 + (cc & 1) * 16));
                    if (FIVE) hb[u][r] = __ldg(reinterpret_cast<const uint4 *>(bp + 16 + (cc & 1) * 16));
                }
            }
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int c = c0 + 32 * u;
            if (c >= nchunks) break;
            const int blk = c >> 3, cc = c & 7, j = cc >> 1, t = (cc & 1) * 16;
            const int g0 = 2 * j, g1 = 2 * j + 1;
            const bool first = (cc & 1) == 0;  // this lane also carries the minimum term of its sub-blocks
            uint32_t lo[R][4], hi[R][4];
            float ds0[R], ds1[R], dm0[R], dm1[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint32_t qw[4] = {q[u][r].x, q[u][r].y, q[u][r].z, q[u][r].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    lo[r][k] = qw[k] & 0x0F0F0F0Fu;
                    hi[r][k] = (qw[k] >> 4) & 0x0F0F0F0Fu;
                    if (FIVE) {
                        const uint32_t hw = k == 0 ? hb[u][r].x : (k == 1 ? hb[u][r].y : (k == 2 ? hb[u][r].z : hb[u][r].w));
                        lo[r][k] |= ((hw >> (2 * j)) & 0x01010101u) << 4;
                        hi[r][k] |= ((hw >> (2 * j + 1)) & 0x01010101u) << 4;
                    }
                }
                const float d = h2f_bits((uint16_t)(h[u][r].x & 0xffffu));
                const float dmin = h2f_bits((uint16_t)(h[u][r].x >> 16));
                float sc0, mn0, sc1, mn1;
                mv_scmin(h[u][r], g0, sc0, mn0);
                mv_scmin(h[u][r], g1, sc1, mn1);
                ds0[r] = d * sc0;
                ds1[r] = d * sc1;
                dm0[r] = first ? dmin * mn0 : 0.f;
                dm1[r] = first ? dmin * mn1 : 0.f;
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if (b >= batch) break;
                const int8_t *xp = Xq + (size_t)b * cols + blk * 256;
                const uint4 xl = __ldg(reinterpret_cast<const uint4 *>(xp + g0 * 32 + t));
                const uint4 xh = __ldg(reinterpret_cast<const uint4 *>(xp + g1 * 32 + t));
                const float2 s0 = __ldg(Xs + (size_t)b * sg + blk * 8 + g0);
                const float2 s1 = __ldg(Xs + (size_t)b * sg + blk * 8 + g1);
                const uint32_t xlw[4] = {xl.x, xl.y, xl.z, xl.w}, xhw[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
                for (int r = 0; r < R; r++) {
                    int dl = 0, dh = 0;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        dl = __dp4a((int)lo[r][k], (int)xlw[k], dl);
                        dh = __dp4a((int)hi[r][k], (int)xhw[k], dh);
                    }
                    acc[r][b] += ds0[r] * s0.x * (float)dl + ds1[r] * s1.x * (float)dh - dm0[r] * s0.y - dm1[r] * s1.y;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = warp_sum(acc[r][b]);
    if (lane == 0) {
        const float ws = (wtab && w_scales) ? w_scales[ids[blockIdx.y]] : 1.f;
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r >= rows) break;
            const float bv = bias ? bias[row0 + r] : 0.f;
#pragma unroll
            for (int b = 0; b < NB; b++)
                if (b < batch) Y[(size_t)b * rows + row0 + r] = acc[r][b] * ws + bv;
        }
    }
}

// Q6_K (224-byte blocks): chunk = (half n, group g) = 32 values; ql bytes n*64 + (g&1)*32 (nibble g>>1),
// qh bytes n*32 (2 bits at 2g), two scales per chunk (16 values each).
template <int NB, int R>
__global__ void __launch_bounds__(128)
mmvq_q6k_kernel(const uint8_t *W_, const int8_t *Xq_, const float2 *Xs_, float *Y_, const float *bias_,
                int rows, int cols, int batch, const uint8_t *const *wtab = nullptr, const int32_t *ids = nullptr,
                int xdiv = 1, const float *const *btab = nullptr) {
    const float *bias = bias_;
    // mixture-of-experts: blockIdx.y picks the slot; its expert's weights come from `wtab`, its input vector is the
    // slot's token (slot / xdiv), its output row block follows the slot
    const uint8_t *W = W_;
    const int8_t *Xq = Xq_;
    const float2 *Xs = Xs_;
    float *Y = Y_;
    if (wtab) {
        const int slot = blockIdx.y;
        const int e = ids[slot];
        Y += (size_t)slot * rows;
        if (e < 0 || !wtab[e]) {
            if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y[r] = 0.f;
            return;
        }
        W = wtab[e];
        Xq += (size_t)(slot / xdiv) * cols;
        Xs += (size_t)(slot / xdiv) * (cols >> 5);
        if (btab) bias = btab[e];
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;
    const int nb = cols >> 8, nchunks = nb * 8, sg = cols >> 5;
    const size_t rowb = (size_t)nb * 224;
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) rp[r] = W + (size_t)min(row0 + r, rows - 1) * rowb;
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = 0.f;

    for (int c = lane; c < nchunks; c += 32) {
        const int blk = c >> 3, cc = c & 7, n = cc >> 2, g = cc & 3;
        uint4 ql[R][2], qh[R][2];
        uint32_t sc2[R];
        float d[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bp = rp[r] + (size_t)blk * 224;
            ql[r][0] = __ldg(reinterpret_cast<const uint4 *>(bp + n * 64 + (g & 1) * 32));
            ql[r][1] = __ldg(reinterpret_cast<const uint4 *>(bp + n * 64 + (g & 1) * 32 + 16));
            qh[r][0] = __ldg(reinterpret_cast<const uint4 *>(bp + 128 + n * 32));
            qh[r][1] = __ldg(reinterpret_cast<const uint4 *>(bp + 128 + n * 32 + 16));
            sc2[r] = ld16(bp + 192 + n * 8 + g * 2);
            d[r] = h2f_bits(ld16(bp + 208));
        }
        const int lsh = (g >> 1) * 4, hsh = g * 2;
        uint32_t q4[R][8];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint32_t qlw[8] = {ql[r][0].x, ql[r][0].y, ql[r][0].z, ql[r][0].w, ql[r][1].x, ql[r][1].y, ql[r][1].z, ql[r][1].w};
            const uint32_t qhw[8] = {qh[r][0].x, qh[r][0].y, qh[r][0].z, qh[r][0].w, qh[r][1].x, qh[r][1].y, qh[r][1].z, qh[r][1].w};
#pragma unroll
            for (int k = 0; k < 8; k++)
                q4[r][k] = ((qlw[k] >> lsh) & 0x0F0F0F0Fu) | (((qhw[k] >> hsh) & 0x03030303u) << 4);
        }
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b >= batch) break;
            const int8_t *xp = Xq + (size_t)b * cols + blk * 256 + n * 128 + g * 32;
            const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xp));
            const uint4 x1 = __ldg(reinterpret_cast<const uint4 *>(xp + 16));
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            const float2 s = __ldg(Xs + (size_t)b * sg + blk * 8 + n * 4 + g);
            // (q - 32) x needs the sums of the two 16-value halves of x: dp4a against the constant 1
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s0 = __dp4a(0x01010101, (int)xw[k], s0);
                s1 = __dp4a(0x01010101, (int)xw[k + 4], s1);
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                int p0 = 0, p1 = 0;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    p0 = __dp4a((int)q4[r][k], (int)xw[k], p0);
                    p1 = __dp4a((int)q4[r][k + 4], (int)xw[k + 4], p1);
                }
                const float sc0 = (float)(int8_t)(sc2[r] & 0xffu), sc1 = (float)(int8_t)(sc2[r] >> 8);
                acc[r][b] += d[r] * s.x * (sc0 * (float)(p0 - 32 * s0) + sc1 * (float)(p1 - 32 * s1));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = warp_sum(acc[r][b]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r >= rows) break;
            const float bv = bias ? bias[row0 + r] : 0.f;
#pragma unroll
            for (int b = 0; b < NB; b++)
                if (b < batch) Y[(size_t)b * rows + row0 + r] = acc[r][b] + bv;
        }
    }
}

int fllm_mmvq_maxb() {
#if defined(__HIPCC__)
    // AMD: the integer-dot kernel beats the FP32 GEMV (4x on a Radeon 840M at 8 tokens) and the matrix-core GEMM (2x at 16 tokens) up to 16 tokens
    static const int v = getenv("FLLM_CUDA_MMVQ_MAXB") ? atoi(getenv("FLLM_CUDA_MMVQ_MAXB")) : 16;
#else
    static const int v = getenv("FLLM_CUDA_MMVQ_MAXB") ? atoi(getenv("FLLM_CUDA_MMVQ_MAXB")) : 4;
#endif
    return v > 16 ? 16 : v;
}
// Largest batch the int8 kernels take for a K-quant: Turing runs Q4_K up to 8 tokens on the int8 tensor-core kernel (9..16: the FP16 GEMM of qgemm4k.cu is as fast or faster, measured) (qmma_small.cu)
int fllm_qs_maxb(int kind) {
#if defined(__HIPCC__)
    (void)kind;
    return fllm_mmvq_maxb();
#else
    static const bool off = getenv("FLLM_CUDA_QS") == nullptr;  // opt-in: slower than the FP16 GEMM end to end on a T4 (docs/benchmarks.md)
    if (kind == KIND_Q4_K && !off && fllm_cc() < 80) return 8;
    return fllm_mmvq_maxb();
#endif
}
#ifndef MMVQ_MAXB
#define MMVQ_MAXB 4
#endif
#ifndef MMVQ_R
#define MMVQ_R 2
#endif

template <int KIND, int NB>
static void mmvq_launch(cudaStream_t s, const uint8_t *W, const int8_t *xq, const float2 *xs, float *Y,
                        const float *bias, int rows, int cols, int batch) {
    const dim3 block(128), grid((rows + 4 * MMVQ_R - 1) / (4 * MMVQ_R));
    if (KIND == KIND_Q4_K) mmvq_q4k_kernel<NB, MMVQ_R, false><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch);
    else if (KIND == KIND_Q5_K) mmvq_q4k_kernel<NB, MMVQ_R, true><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch);
    else mmvq_q6k_kernel<NB, MMVQ_R><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch);
}

template <int KIND>
static int mmvq_run(cudaStream_t s, const uint8_t *W, const int8_t *xq, const float2 *xs, float *Y, const float *bias,
                    int rows, int cols, int batch) {
    switch (batch) {
        case 1: mmvq_launch<KIND, 1>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 2: mmvq_launch<KIND, 2>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 3: mmvq_launch<KIND, 3>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 4: mmvq_launch<KIND, 4>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 5: mmvq_launch<KIND, 5>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 6: mmvq_launch<KIND, 6>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 7: mmvq_launch<KIND, 7>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 8: mmvq_launch<KIND, 8>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        case 9: case 10: case 11: case 12: mmvq_launch<KIND, 12>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
        default: mmvq_launch<KIND, 16>(s, W, xq, xs, Y, bias, rows, cols, batch); break;
    }
    return 1;
}

// `scratch` holds batch * cols bytes of int8 followed by batch * cols / 32 float2 scales (it is the same
// buffer the FP16 GEMM uses for its activations, which is always large enough).
int fllm_mmvq_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows,
                  int cols, int batch, void *scratch, size_t scratch_bytes) {
    if (batch < 1 || batch > fllm_qs_maxb(kind) || (cols & 255) != 0) return 0;
    if (kind != KIND_Q4_K && kind != KIND_Q5_K && kind != KIND_Q6_K) return 0;
    const size_t xq_bytes = ((size_t)batch * cols + 255) & ~size_t(255);
    const size_t need = xq_bytes + (size_t)batch * (cols / 32) * sizeof(float2);
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 15) != 0 || need > scratch_bytes)
        return 0;
    fllm_x16_filled = false;
    int8_t *xq = static_cast<int8_t *>(scratch);
    float2 *xs = reinterpret_cast<float2 *>(static_cast<char *>(scratch) + xq_bytes);
    fllm_x8_filled = true;
    if (!fllm_x8_reuse) {
        const size_t groups = (size_t)batch * cols / 32;
#if !defined(__HIPCC__)
        if (fllm_glu_up) {  // X is the gate of a gated activation that this quantization computes (FLLM_FUSE_GLU_Q8)
            fllm_quantize_x8_glu_launch(s, X, fllm_glu_up, fllm_glu_mode, xq, xs, groups, fllm_glu_half);
        } else
#endif
        {
            quantize_x8_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(X, xq, xs, groups);
        }
    }
    const uint8_t *w = static_cast<const uint8_t *>(W);
#if !defined(__HIPCC__)
    if (kind == KIND_Q4_K && batch > 4 && fllm_cc() < 80) {  // 5..8 tokens: int8 tensor cores, split-K partials in the rest of the scratch
        const size_t used = (need + 255) & ~size_t(255);
        if (fllm_qs_q4k_run(s, W, xq, xs, Y, bias, rows, cols, batch, reinterpret_cast<float *>(static_cast<char *>(scratch) + used),
                            scratch_bytes > used ? scratch_bytes - used : 0))
            return fllm_check_launch("qs_q4k");
        return 0;
    }
#endif
    if (kind == KIND_Q5_K) return mmvq_run<KIND_Q5_K>(s, w, xq, xs, Y, bias, rows, cols, batch);
    return kind == KIND_Q4_K ? mmvq_run<KIND_Q4_K>(s, w, xq, xs, Y, bias, rows, cols, batch)
                             : mmvq_run<KIND_Q6_K>(s, w, xq, xs, Y, bias, rows, cols, batch);
}

// Will fllm_mmvq_try take a K-quant product of this width and batch (the order of the branches in launch_kind, linear.cu)? Used by the
// kernels that quantize the activations of the next GEMM themselves (fused.cu).
bool fllm_mmvq_prep_ok(int kind, int cols, int batch) {
#if defined(__HIPCC__)
    (void)kind; (void)cols; (void)batch;
    return false;
#else
    if (fllm_exact_math() || (kind != KIND_Q4_K && kind != KIND_Q5_K && kind != KIND_Q6_K) || (cols & 255) != 0 || batch < 1 ||
        batch > fllm_qs_maxb(kind))
        return false;
    static const bool no_mmvq = getenv("FLLM_CUDA_NO_MMVQ") != nullptr;
    static const bool mmvq1 = getenv("FLLM_CUDA_NO_MMVQ1") == nullptr && !no_mmvq;
    static const bool old_gemv = getenv("FLLM_CUDA_OLD_GEMV") != nullptr;
    static const int gemv_max_batch = getenv("FLLM_CUDA_GEMV_MAXB") ? atoi(getenv("FLLM_CUDA_GEMV_MAXB")) : 1;
    if (batch == 1) return mmvq1;
    return !no_mmvq && !(!old_gemv && batch <= gemv_max_batch);
#endif
}

// ---------------------------------------------------------------------------------------------
// Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / Q8_0 in the device layouts of backend/cuda.rs (width a multiple of 256). A lane
// owns one block of 32 weights: 8 dp4a with the 32 int8 activations of the block.
//   Q4_0: d (dx sum(q xq) - 8 dx sum(xq))   Q5_0: ... - 16 ...   Q4_1 / Q5_1: d dx sum(q xq) + m dx sum(xq)
//   IQ4_NL: d dx sum(grid[q] xq)             Q8_0: d dx sum(q xq)
// ---------------------------------------------------------------------------------------------
template <int KIND, int NB, int R>
__global__ void __launch_bounds__(128)
mmvq_leg_kernel(const uint8_t *W_, const int8_t *Xq_, const float2 *Xs_, float *Y_, const float *bias_, int rows,
                int cols, int batch, const uint8_t *const *wtab = nullptr, const int32_t *ids = nullptr, int xdiv = 1,
                const float *const *btab = nullptr, const float *w_scales = nullptr) {
    // mixture-of-experts: see mmvq_q4k_kernel
    const uint8_t *W = W_;
    const int8_t *Xq = Xq_;
    const float2 *Xs = Xs_;
    float *Y = Y_;
    const float *bias = bias_;
    if (wtab) {
        const int slot = blockIdx.y;
        const int e = ids[slot];
        Y += (size_t)slot * rows;
        if (e < 0 || !wtab[e]) {
            if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y[r] = 0.f;
            return;
        }
        W = wtab[e];
        Xq += (size_t)(slot / xdiv) * cols;
        Xs += (size_t)(slot / xdiv) * (cols >> 5);
        if (btab) bias = btab[e];
    }
    constexpr bool AFF = KIND == KIND_Q4_1 || KIND == KIND_Q5_1;
    constexpr bool FIVE = KIND == KIND_Q5_0 || KIND == KIND_Q5_1;
    constexpr bool Q8 = KIND == KIND_Q8_0;
    constexpr float OFF = KIND == KIND_Q4_0 ? 8.f : (KIND == KIND_Q5_0 ? 16.f : 0.f);
    constexpr int U = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;
    const int nb = cols >> 5, nbp = pad256(cols) >> 5;
    const size_t rowb = (size_t)nbp * kind_block_bytes(KIND);
    const size_t m_off = (size_t)nbp * 2;
    const size_t qh_off = (size_t)nbp * 2 * (AFF ? 2 : 1);
    const size_t qs_off = Q8 ? (size_t)nbp * 2 : qh_off + (FIVE ? (size_t)nbp * 4 : 0);
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) rp[r] = W + (size_t)min(row0 + r, rows - 1) * rowb;
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = 0.f;

    for (int blk0 = lane; blk0 < nb; blk0 += 32 * U) {
        uint4 q[U][R][Q8 ? 2 : 1];
        float d[U][R], mm[U][R];
        uint32_t qh[U][R];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int blk = blk0 + 32 * u;
            if (blk < nb) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (Q8) {
                        q[u][r][0] = __ldg(reinterpret_cast<const uint4 *>(rp[r] + qs_off + (size_t)blk * 32));
                        q[u][r][Q8 ? 1 : 0] = __ldg(reinterpret_cast<const uint4 *>(rp[r] + qs_off + (size_t)blk * 32 + 16));
                    } else {
                        q[u][r][0] = __ldg(reinterpret_cast<const uint4 *>(rp[r] + qs_off + (size_t)blk * 16));
                    }
                    d[u][r] = h2f_bits(ld16(rp[r] + (size_t)blk * 2));
                    mm[u][r] = AFF ? h2f_bits(ld16(rp[r] + m_off + (size_t)blk * 2)) : 0.f;
                    qh[u][r] = FIVE ? __ldg(reinterpret_cast<const uint32_t *>(rp[r] + qh_off + (size_t)blk * 4)) : 0u;
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int blk = blk0 + 32 * u;
            if (blk >= nb) break;
            uint32_t qa[R][8];  // the 32 weights of each row as int8 (or unsigned nibbles) in 8 words
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (Q8) {
                    qa[r][0] = q[u][r][0].x; qa[r][1] = q[u][r][0].y; qa[r][2] = q[u][r][0].z; qa[r][3] = q[u][r][0].w;
                    qa[r][4] = q[u][r][Q8 ? 1 : 0].x; qa[r][5] = q[u][r][Q8 ? 1 : 0].y;
                    qa[r][6] = q[u][r][Q8 ? 1 : 0].z; qa[r][7] = q[u][r][Q8 ? 1 : 0].w;
                } else {
                    const uint32_t qw[4] = {q[u][r][0].x, q[u][r][0].y, q[u][r][0].z, q[u][r][0].w};
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        uint32_t lo = qw[k] & 0x0F0F0F0Fu, hi = (qw[k] >> 4) & 0x0F0F0F0Fu;
                        if (FIVE) {
                            lo |= (((((qh[u][r] >> (4 * k)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4);
                            hi |= (((((qh[u][r] >> (16 + 4 * k)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4);
                        }
                        if (FLLM_LUT_KIND(KIND)) {
                            lo = lut4t<KIND, 0>(lo);
                            hi = lut4t<KIND, 0>(hi);
                        }
                        qa[r][k] = lo;
                        qa[r][4 + k] = hi;
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if (b >= batch) break;
                const int8_t *xp = Xq + (size_t)b * cols + (size_t)blk * 32;
                const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xp)), x1 = __ldg(reinterpret_cast<const uint4 *>(xp + 16));
                const float2 sx = __ldg(Xs + (size_t)b * nb + blk);
                const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int r = 0; r < R; r++) {
                    int dot = 0;
#pragma unroll
                    for (int k = 0; k < 8; k++) dot = __dp4a((int)qa[r][k], (int)xw[k], dot);
                    float v = d[u][r] * (sx.x * (float)dot);
                    if (OFF != 0.f) v -= d[u][r] * OFF * sx.y;
                    if (AFF) v += mm[u][r] * sx.y;
                    acc[r][b] += v;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = warp_sum(acc[r][b]);
    if (lane == 0) {
        const float ws = (wtab && w_scales) ? w_scales[ids[blockIdx.y]] : 1.f;
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r >= rows) break;
            const float bv = bias ? bias[row0 + r] : 0.f;
#pragma unroll
            for (int b = 0; b < NB; b++)
                if (b < batch) Y[(size_t)b * rows + row0 + r] = acc[r][b] * ws + bv;
        }
    }
}

template <int KIND>
static int mmvq_leg_run(cudaStream_t s, const uint8_t *W, const int8_t *xq, const float2 *xs, float *Y, const float *bias,
                        int rows, int cols, int batch) {
    const dim3 block(128);
    switch (batch) {
        case 1: mmvq_leg_kernel<KIND, 1, 2><<<(rows + 7) / 8, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        case 2: mmvq_leg_kernel<KIND, 2, 1><<<(rows + 3) / 4, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        case 3: mmvq_leg_kernel<KIND, 3, 1><<<(rows + 3) / 4, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        default: mmvq_leg_kernel<KIND, 4, 1><<<(rows + 3) / 4, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
    }
    return 1;
}

__device__ __forceinline__ int q2_unpack4(uint32_t c) {
    const uint32_t u = ((c | (c << 12)) & 0x00030003u) | (((c << 6) | (c << 18)) & 0x03000300u);
    return (int)((u + 0x7f7f7f7fu) ^ 0x80808080u);
}

template <int NB, int R>
__global__ void __launch_bounds__(128)
mmvq_q2_0_kernel(const uint8_t *W_, const int8_t *Xq_, const float2 *Xs_, float *Y_, const float *bias_,
                 int rows, int cols, int batch, const uint8_t *const *wtab = nullptr, const int32_t *ids = nullptr,
                 int xdiv = 1, const float *const *btab = nullptr, const float *w_scales = nullptr) {
    const uint8_t *W = W_;
    const int8_t *Xq = Xq_;
    const float2 *Xs = Xs_;
    float *Y = Y_;
    const float *bias = bias_;
    float ws = 1.f;
    if (wtab) {
        const int slot = blockIdx.y;
        const int e = ids[slot];
        Y += (size_t)slot * rows;
        if (e < 0 || !wtab[e]) {
            if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y[r] = 0.f;
            return;
        }
        W = wtab[e];
        Xq += (size_t)(slot / xdiv) * cols;
        Xs += (size_t)(slot / xdiv) * (cols >> 5);
        if (btab) bias = btab[e];
        if (w_scales) ws = w_scales[e];
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;
    const int nb = cols >> 6, sg = cols >> 5;
    const size_t rowb = (size_t)nb * 18;
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) rp[r] = W + (size_t)min(row0 + r, rows - 1) * rowb;
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = 0.f;

    for (int blk = lane; blk < nb; blk += 32) {
        uint32_t q_words[R][4];
        float d[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bp = rp[r] + (size_t)blk * 18;
            d[r] = h2f_bits(ld16(bp));
            q_words[r][0] = ld32_a1(bp + 2);
            q_words[r][1] = ld32_a1(bp + 6);
            q_words[r][2] = ld32_a1(bp + 10);
            q_words[r][3] = ld32_a1(bp + 14);
        }
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b >= batch) break;
            const int8_t *xp = Xq + (size_t)b * cols + (size_t)blk * 64;
            const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xp));
            const uint4 x1 = __ldg(reinterpret_cast<const uint4 *>(xp + 16));
            const uint4 x2 = __ldg(reinterpret_cast<const uint4 *>(xp + 32));
            const uint4 x3 = __ldg(reinterpret_cast<const uint4 *>(xp + 48));
            const float dx0 = __ldg(&Xs[(size_t)b * sg + blk * 2].x);
            const float dx1 = __ldg(&Xs[(size_t)b * sg + blk * 2 + 1].x);
#pragma unroll
            for (int r = 0; r < R; r++) {
                int dot0 = 0, dot1 = 0;
                const uint32_t w0 = q_words[r][0], w1 = q_words[r][1], w2 = q_words[r][2], w3 = q_words[r][3];
                dot0 = __dp4a(q2_unpack4(w0 & 0xffu), (int)x0.x, dot0);
                dot0 = __dp4a(q2_unpack4((w0 >> 8) & 0xffu), (int)x0.y, dot0);
                dot0 = __dp4a(q2_unpack4((w0 >> 16) & 0xffu), (int)x0.z, dot0);
                dot0 = __dp4a(q2_unpack4(w0 >> 24), (int)x0.w, dot0);
                dot0 = __dp4a(q2_unpack4(w1 & 0xffu), (int)x1.x, dot0);
                dot0 = __dp4a(q2_unpack4((w1 >> 8) & 0xffu), (int)x1.y, dot0);
                dot0 = __dp4a(q2_unpack4((w1 >> 16) & 0xffu), (int)x1.z, dot0);
                dot0 = __dp4a(q2_unpack4(w1 >> 24), (int)x1.w, dot0);
                dot1 = __dp4a(q2_unpack4(w2 & 0xffu), (int)x2.x, dot1);
                dot1 = __dp4a(q2_unpack4((w2 >> 8) & 0xffu), (int)x2.y, dot1);
                dot1 = __dp4a(q2_unpack4((w2 >> 16) & 0xffu), (int)x2.z, dot1);
                dot1 = __dp4a(q2_unpack4(w2 >> 24), (int)x2.w, dot1);
                dot1 = __dp4a(q2_unpack4(w3 & 0xffu), (int)x3.x, dot1);
                dot1 = __dp4a(q2_unpack4((w3 >> 8) & 0xffu), (int)x3.y, dot1);
                dot1 = __dp4a(q2_unpack4((w3 >> 16) & 0xffu), (int)x3.z, dot1);
                dot1 = __dp4a(q2_unpack4(w3 >> 24), (int)x3.w, dot1);
                acc[r][b] += d[r] * (dx0 * (float)dot0 + dx1 * (float)dot1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[r][b] = warp_sum(acc[r][b]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r >= rows) break;
            const float bv = bias ? bias[row0 + r] : 0.f;
#pragma unroll
            for (int b = 0; b < NB; b++)
                if (b < batch) Y[(size_t)b * rows + row0 + r] = acc[r][b] * ws + bv;
        }
    }
}

int fllm_mmvq_leg_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows,
                      int cols, int batch, void *scratch, size_t scratch_bytes) {
    if (batch < 1 || batch > 4 || (cols & (kind == KIND_Q2_0 ? 63 : 31)) != 0) return 0;
    const size_t xq_bytes = ((size_t)batch * cols + 255) & ~size_t(255);
    const size_t need = xq_bytes + (size_t)batch * (cols / 32) * sizeof(float2);
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 15) != 0 || need > scratch_bytes)
        return 0;
    switch (kind) {
        case KIND_Q4_0: case KIND_Q4_1: case KIND_Q5_0: case KIND_Q5_1: case KIND_IQ4_NL: case KIND_MXFP4: case KIND_Q8_0: case KIND_Q2_0: break;
        default: return 0;
    }
    fllm_x16_filled = false;
    int8_t *xq = static_cast<int8_t *>(scratch);
    float2 *xs = reinterpret_cast<float2 *>(static_cast<char *>(scratch) + xq_bytes);
    fllm_x8_filled = true;
    if (!fllm_x8_reuse) {
        const size_t groups = (size_t)batch * cols / 32;
        quantize_x8_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(X, xq, xs, groups);
    }
    const uint8_t *w = static_cast<const uint8_t *>(W);
    switch (kind) {
        case KIND_Q4_0: return mmvq_leg_run<KIND_Q4_0>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_Q4_1: return mmvq_leg_run<KIND_Q4_1>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_Q5_0: return mmvq_leg_run<KIND_Q5_0>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_Q5_1: return mmvq_leg_run<KIND_Q5_1>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ4_NL: return mmvq_leg_run<KIND_IQ4_NL>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_MXFP4: return mmvq_leg_run<KIND_MXFP4>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_Q2_0: {
            const dim3 block(128);
            switch (batch) {
                case 1: mmvq_q2_0_kernel<1, 2><<<(rows + 7) / 8, block, 0, s>>>(w, xq, xs, Y, bias, rows, cols, batch); break;
                case 2: mmvq_q2_0_kernel<2, 1><<<(rows + 3) / 4, block, 0, s>>>(w, xq, xs, Y, bias, rows, cols, batch); break;
                case 3: mmvq_q2_0_kernel<3, 1><<<(rows + 3) / 4, block, 0, s>>>(w, xq, xs, Y, bias, rows, cols, batch); break;
                default: mmvq_q2_0_kernel<4, 1><<<(rows + 3) / 4, block, 0, s>>>(w, xq, xs, Y, bias, rows, cols, batch); break;
            }
            return 1;
        }
        default: return mmvq_leg_run<KIND_Q8_0>(s, w, xq, xs, Y, bias, rows, cols, batch);
    }
}

// ---------------------------------------------------------------------------------------------
// Mixture-of-experts: y[slot] = W[ids[slot]] x[slot / xdiv] for Q4_K / Q5_K / Q6_K / Q4Z / legacy experts whose device weights are
// listed in a pointer table; the int8 activations are quantized once per input vector.
// ---------------------------------------------------------------------------------------------
template <int GROUP, int R, bool Q8 = false>
__global__ void __launch_bounds__(128)
moe_q4z_gemv_kernel(const float *__restrict__ X_, float *__restrict__ Y_, int rows, int cols,
                    const uint8_t *const *wtab, const int32_t *ids, int xdiv, const float *const *btab,
                    const float *w_scales = nullptr) {
    const int slot = blockIdx.y;
    const int e = ids[slot];
    float *Y = Y_ + (size_t)slot * rows;
    if (e < 0 || !wtab[e]) {
        if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y[r] = 0.f;
        return;
    }
    const uint8_t *W = wtab[e];
    const float *X = X_ + (size_t)(slot / xdiv) * cols;
    const float *bias = btab ? btab[e] : nullptr;
    const float ws = w_scales ? w_scales[e] : 1.f;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;

    constexpr int SPB = GROUP >> 5;
    constexpr int WIDTH = Q8 ? (GROUP + 3) : (GROUP / 2 + 3);
    const int sg = cols >> 5;
    const size_t rowb = (size_t)(cols / GROUP) * WIDTH;
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) rp[r] = W + (size_t)min(row0 + r, rows - 1) * rowb;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;

    for (int g = lane; g < sg; g += 32) {
        const int blk = g / SPB;
        const int sub = g % SPB;
        const float4 *xp = reinterpret_cast<const float4 *>(X + (size_t)g * 32);
        const float4 xv0 = __ldg(xp + 0), xv1 = __ldg(xp + 1), xv2 = __ldg(xp + 2), xv3 = __ldg(xp + 3);
        const float4 xv4 = __ldg(xp + 4), xv5 = __ldg(xp + 5), xv6 = __ldg(xp + 6), xv7 = __ldg(xp + 7);
        const float4 xv[8] = {xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7};
        const float xsum = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w)
                         + (xv2.x + xv2.y + xv2.z + xv2.w) + (xv3.x + xv3.y + xv3.z + xv3.w)
                         + (xv4.x + xv4.y + xv4.z + xv4.w) + (xv5.x + xv5.y + xv5.z + xv5.w)
                         + (xv6.x + xv6.y + xv6.z + xv6.w) + (xv7.x + xv7.y + xv7.z + xv7.w);
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bp = rp[r] + (size_t)blk * WIDTH;
            if constexpr (Q8) {
                const float d = h2f_bits(ld16_a1(bp + GROUP));
                const float dm = (float)bp[GROUP + 2] * d;
                const uint8_t *qs = bp + sub * 32;
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint32_t p = ld32_a1(qs + j * 4);
                    const float4 a = xv[j];
                    s0 = fmaf((float)(p & 0xffu), a.x, s0);
                    s1 = fmaf((float)((p >> 8) & 0xffu), a.y, s1);
                    s2 = fmaf((float)((p >> 16) & 0xffu), a.z, s2);
                    s3 = fmaf((float)(p >> 24), a.w, s3);
                }
                acc[r] += d * ((s0 + s1) + (s2 + s3)) - dm * xsum;
            } else {
                const float d = h2f_bits(ld16_a1(bp + GROUP / 2));
                const float dm = (float)(bp[GROUP / 2 + 2] & 15u) * d;
                const uint8_t *qs = bp + sub * 16;
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t p = ld32_a1(qs + j * 4);
                    const float4 a = xv[2 * j];
                    const float4 b = xv[2 * j + 1];
                    const uint32_t b0 = p & 0xffu, b1 = (p >> 8) & 0xffu, b2 = (p >> 16) & 0xffu, b3 = p >> 24;
                    s0 = fmaf((float)(b0 & 15u), a.x, s0);
                    s1 = fmaf((float)(b0 >> 4), a.y, s1);
                    s0 = fmaf((float)(b1 & 15u), a.z, s0);
                    s1 = fmaf((float)(b1 >> 4), a.w, s1);
                    s0 = fmaf((float)(b2 & 15u), b.x, s0);
                    s1 = fmaf((float)(b2 >> 4), b.y, s1);
                    s0 = fmaf((float)(b3 & 15u), b.z, s0);
                    s1 = fmaf((float)(b3 >> 4), b.w, s1);
                }
                acc[r] += d * (s0 + s1) - dm * xsum;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = warp_sum(acc[r]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r < rows) Y[row0 + r] = acc[r] * ws + (bias ? bias[row0 + r] : 0.f);
        }
    }
}

__device__ __forceinline__ float mv_ue4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    return e == 0 ? (float)m * (1.0f / 512.0f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
}

template <int R>
__global__ void __launch_bounds__(128)
moe_nvfp4_gemv_kernel(const uint8_t *const *__restrict__ wtab, const int8_t *__restrict__ Xq_, const float2 *__restrict__ Xs_,
                      float *__restrict__ Y_, const int32_t *__restrict__ ids, int rows, int cols, int xdiv,
                      const float *const *__restrict__ btab, const float *__restrict__ w_scales) {
    const int slot = blockIdx.y;
    const int e = ids[slot];
    float *Y0 = Y_ + (size_t)slot * rows;
    if (e < 0 || !wtab[e]) {
        if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y0[r] = 0.f;
        return;
    }
    const uint8_t *W = wtab[e];
    const int8_t *Xq = Xq_ + (size_t)(slot / xdiv) * cols;
    const float2 *Xs = Xs_ + (size_t)(slot / xdiv) * (cols >> 5);
    float *Y = Y_ + (size_t)slot * rows;
    const float *bias = btab ? btab[e] : nullptr;
    const float ws = w_scales ? w_scales[e] : 1.f;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;

    const int nb = cols >> 6;
    const size_t rowb = (size_t)nb * 36;
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) rp[r] = W + (size_t)min(row0 + r, rows - 1) * rowb;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;

    for (int blk = lane; blk < nb; blk += 32) {
        const uint4 *xp = reinterpret_cast<const uint4 *>(Xq + (size_t)blk * 64);
        const uint4 xs_arr[4] = {__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3)};
        const float dx0 = __ldg(&Xs[(size_t)blk * 2 + 0].x);
        const float dx1 = __ldg(&Xs[(size_t)blk * 2 + 1].x);
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bp = rp[r] + (size_t)blk * 36;
            const uint32_t sc4 = ld32_a1(bp);
#pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                const uint32_t w0 = ld32_a1(bp + 4 + sub * 8);
                const uint32_t w1 = ld32_a1(bp + 4 + sub * 8 + 4);
                const uint32_t q0 = lut4t<KIND_MXFP4, 0>(w0 & 0x0F0F0F0Fu);
                const uint32_t q1 = lut4t<KIND_MXFP4, 0>(w1 & 0x0F0F0F0Fu);
                const uint32_t q2 = lut4t<KIND_MXFP4, 0>((w0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t q3 = lut4t<KIND_MXFP4, 0>((w1 >> 4) & 0x0F0F0F0Fu);
                const uint4 xv = xs_arr[sub];
                int dot = __dp4a((int)q0, (int)xv.x, 0);
                dot = __dp4a((int)q1, (int)xv.y, dot);
                dot = __dp4a((int)q2, (int)xv.z, dot);
                dot = __dp4a((int)q3, (int)xv.w, dot);
                const float sc = mv_ue4m3((sc4 >> (sub * 8)) & 0xffu);
                const float dx = sub < 2 ? dx0 : dx1;
                acc[r] += (0.5f * sc * dx) * (float)dot;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = warp_sum(acc[r]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r < rows) Y[row0 + r] = acc[r] * ws + (bias ? bias[row0 + r] : 0.f);
        }
    }
}

static int fllm_moe_linear_x_launch(cudaStream_t s, const void *const *tab, int kind, const int32_t *ids, const int8_t *xq,
                                    const float2 *xs, float *Y, int rows, int cols, int slots, int xdiv, const void *const *btab,
                                    const float *w_scales);
static int fllm_moe_linear_glu_x_launch(cudaStream_t s, const void *const *wtab_gate, const void *const *wtab_up,
                                        const void *const *btab_gate, const void *const *btab_up, int kind, const int32_t *ids,
                                        const int8_t *xq, const float2 *xs, float *Y, int rows, int cols, int slots, int xdiv,
                                        int glu_mode, float alpha, float limit, const float *w_scales);

int fllm_moe_linear_launch(cudaStream_t s, const void *const *tab, int kind, const int32_t *ids, const float *X, float *Y,
                           int rows, int cols, int slots, int xdiv, const void *const *btab, void *scratch, size_t scratch_bytes,
                           const float *w_scales) {
    const bool k_quant = kind == KIND_Q4_K || kind == KIND_Q5_K || kind == KIND_Q6_K || kind_is_iq_or_kextra(kind);
    const int align = k_quant ? 256 : (kind == KIND_Q4Z128 || kind == KIND_Q8Z128) ? 128 : (kind == KIND_Q4Z64 || kind == KIND_Q8Z64 || kind == KIND_NVFP4 || kind == KIND_Q2_0) ? 64 : 32;
    if ((cols & (align - 1)) != 0 || slots <= 0 || xdiv <= 0) return fllm_set_error("moe_linear: unsupported shape");
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0)
        return fllm_set_error("moe_linear: activations unaligned");
    const uint8_t *const *wt = reinterpret_cast<const uint8_t *const *>(tab);
    const float *const *bt = reinterpret_cast<const float *const *>(btab);
    if (kind == KIND_Q4Z32 || kind == KIND_Q4Z64 || kind == KIND_Q4Z128 || kind == KIND_Q8Z32 || kind == KIND_Q8Z64 || kind == KIND_Q8Z128) {
        const dim3 block(128), lgrid((rows + 7) / 8, slots);
        if (kind == KIND_Q4Z32) moe_q4z_gemv_kernel<32, 2><<<lgrid, block, 0, s>>>(X, Y, rows, cols, wt, ids, xdiv, bt, w_scales);
        else if (kind == KIND_Q4Z64) moe_q4z_gemv_kernel<64, 2><<<lgrid, block, 0, s>>>(X, Y, rows, cols, wt, ids, xdiv, bt, w_scales);
        else if (kind == KIND_Q4Z128) moe_q4z_gemv_kernel<128, 2><<<lgrid, block, 0, s>>>(X, Y, rows, cols, wt, ids, xdiv, bt, w_scales);
        else if (kind == KIND_Q8Z32) moe_q4z_gemv_kernel<32, 2, true><<<lgrid, block, 0, s>>>(X, Y, rows, cols, wt, ids, xdiv, bt, w_scales);
        else if (kind == KIND_Q8Z64) moe_q4z_gemv_kernel<64, 2, true><<<lgrid, block, 0, s>>>(X, Y, rows, cols, wt, ids, xdiv, bt, w_scales);
        else moe_q4z_gemv_kernel<128, 2, true><<<lgrid, block, 0, s>>>(X, Y, rows, cols, wt, ids, xdiv, bt, w_scales);
        return fllm_check_launch("moe_linear");
    }
    const int inputs = (slots + xdiv - 1) / xdiv;
    const size_t xq_bytes = ((size_t)inputs * cols + 255) & ~size_t(255);
    const size_t need = xq_bytes + (size_t)inputs * (cols / 32) * sizeof(float2);
    if (need > scratch_bytes)
        return fllm_set_error("moe_linear: scratch too small or activations unaligned");
    fllm_x16_filled = false;
    fllm_x8_filled = false;
    int8_t *xq = static_cast<int8_t *>(scratch);
    float2 *xs = reinterpret_cast<float2 *>(static_cast<char *>(scratch) + xq_bytes);
    const size_t groups = (size_t)inputs * cols / 32;
    quantize_x8_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(X, xq, xs, groups);
    const dim3 block(128), grid((rows + 4 * MMVQ_R - 1) / (4 * MMVQ_R), slots);
    if (kind == KIND_Q4_K) mmvq_q4k_kernel<1, MMVQ_R, false><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales);
    else if (kind == KIND_Q5_K) mmvq_q4k_kernel<1, MMVQ_R, true><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales);
    else if (kind == KIND_Q6_K) {
        if (w_scales) return fllm_set_error("moe_linear: Q6_K does not support per-expert tensor scales");
        mmvq_q6k_kernel<1, MMVQ_R><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt);
    } else if (kind == KIND_NVFP4) {
        const dim3 lgrid((rows + 7) / 8, slots);
        moe_nvfp4_gemv_kernel<2><<<lgrid, block, 0, s>>>(wt, xq, xs, Y, ids, rows, cols, xdiv, bt, w_scales);
    } else if (kind == KIND_Q2_0) {
        const dim3 lgrid((rows + 7) / 8, slots);
        mmvq_q2_0_kernel<1, 2><<<lgrid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales);
    } else if (kind_is_iq_or_kextra(kind) && kind != KIND_IQ1_M) {
        return fllm_moe_linear_x_launch(s, tab, kind, ids, xq, xs, Y, rows, cols, slots, xdiv, btab, w_scales);
    } else {
        // 32-value formats: one lane per block, two rows per warp
        const dim3 lgrid((rows + 7) / 8, slots);
#define MOE_LEG(K) mmvq_leg_kernel<K, 1, 2><<<lgrid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales)
        switch (kind) {
            case KIND_Q4_0: MOE_LEG(KIND_Q4_0); break;
            case KIND_Q4_1: MOE_LEG(KIND_Q4_1); break;
            case KIND_Q5_0: MOE_LEG(KIND_Q5_0); break;
            case KIND_Q5_1: MOE_LEG(KIND_Q5_1); break;
            case KIND_IQ4_NL: MOE_LEG(KIND_IQ4_NL); break;
            case KIND_MXFP4: MOE_LEG(KIND_MXFP4); break;
            case KIND_Q8_0: MOE_LEG(KIND_Q8_0); break;
            default: return fllm_set_error("moe_linear: unsupported weight type %d", kind);
        }
#undef MOE_LEG
    }
    return fllm_check_launch("moe_linear");
}

template <int R>
__global__ void __launch_bounds__(128)
mmvq_q4k_glu_kernel(const uint8_t *const *wtab_gate, const uint8_t *const *wtab_up, const float *const *btab_gate,
                    const float *const *btab_up, const int8_t *Xq_, const float2 *Xs_, float *Y_, const int32_t *ids,
                    int rows, int cols, int xdiv, int glu_mode, float alpha, float limit, const float *w_scales = nullptr) {
    const int slot = blockIdx.y;
    const int e = ids[slot];
    float *Y = Y_ + (size_t)slot * rows;
    if (e < 0 || !wtab_gate[e] || !wtab_up[e]) {
        if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y[r] = 0.f;
        return;
    }
    const uint8_t *Wg = wtab_gate[e];
    const uint8_t *Wu = wtab_up[e];
    const int8_t *Xq = Xq_ + (size_t)(slot / xdiv) * cols;
    const float2 *Xs = Xs_ + (size_t)(slot / xdiv) * (cols >> 5);
    const float *bg = btab_gate ? btab_gate[e] : nullptr;
    const float *bu = btab_up ? btab_up[e] : nullptr;
    const float ws = w_scales ? w_scales[e] : 1.f;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    if (row0 >= rows) return;
    const int nb = cols >> 8, nchunks = nb * 8;
    const size_t rowb = (size_t)nb * 144;
    const uint8_t *rpg[R], *rpu[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const size_t off = (size_t)min(row0 + r, rows - 1) * rowb;
        rpg[r] = Wg + off;
        rpu[r] = Wu + off;
    }
    float accg[R], accu[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        accg[r] = 0.f;
        accu[r] = 0.f;
    }

    for (int c = lane; c < nchunks; c += 32) {
        const int blk = c >> 3, cc = c & 7, j = cc >> 1, t = (cc & 1) * 16;
        const int g0 = 2 * j, g1 = 2 * j + 1;
        const bool first = (cc & 1) == 0;
        uint4 qg[R], hg[R], qu[R], hu[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bpg = rpg[r] + (size_t)blk * 144;
            const uint8_t *bpu = rpu[r] + (size_t)blk * 144;
            hg[r] = __ldg(reinterpret_cast<const uint4 *>(bpg));
            qg[r] = __ldg(reinterpret_cast<const uint4 *>(bpg + 16 + j * 32 + t));
            hu[r] = __ldg(reinterpret_cast<const uint4 *>(bpu));
            qu[r] = __ldg(reinterpret_cast<const uint4 *>(bpu + 16 + j * 32 + t));
        }
        const int8_t *xp = Xq + (size_t)blk * 256;
        const uint4 xl = __ldg(reinterpret_cast<const uint4 *>(xp + g0 * 32 + t));
        const uint4 xh = __ldg(reinterpret_cast<const uint4 *>(xp + g1 * 32 + t));
        const float2 s0 = __ldg(Xs + blk * 8 + g0);
        const float2 s1 = __ldg(Xs + blk * 8 + g1);
        const uint32_t xlw[4] = {xl.x, xl.y, xl.z, xl.w}, xhw[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint32_t gqw[4] = {qg[r].x, qg[r].y, qg[r].z, qg[r].w};
            const uint32_t uqw[4] = {qu[r].x, qu[r].y, qu[r].z, qu[r].w};
            int dgl = 0, dgh = 0, dul = 0, duh = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                dgl = __dp4a((int)(gqw[k] & 0x0F0F0F0Fu), (int)xlw[k], dgl);
                dgh = __dp4a((int)((gqw[k] >> 4) & 0x0F0F0F0Fu), (int)xhw[k], dgh);
                dul = __dp4a((int)(uqw[k] & 0x0F0F0F0Fu), (int)xlw[k], dul);
                duh = __dp4a((int)((uqw[k] >> 4) & 0x0F0F0F0Fu), (int)xhw[k], duh);
            }
            const float gd = h2f_bits((uint16_t)(hg[r].x & 0xffffu)), gdm = h2f_bits((uint16_t)(hg[r].x >> 16));
            float gsc0, gmn0, gsc1, gmn1;
            mv_scmin(hg[r], g0, gsc0, gmn0);
            mv_scmin(hg[r], g1, gsc1, gmn1);
            accg[r] += (gd * gsc0) * s0.x * (float)dgl + (gd * gsc1) * s1.x * (float)dgh
                     - (first ? gdm * gmn0 * s0.y : 0.f) - (first ? gdm * gmn1 * s1.y : 0.f);

            const float ud = h2f_bits((uint16_t)(hu[r].x & 0xffffu)), udm = h2f_bits((uint16_t)(hu[r].x >> 16));
            float usc0, umn0, usc1, umn1;
            mv_scmin(hu[r], g0, usc0, umn0);
            mv_scmin(hu[r], g1, usc1, umn1);
            accu[r] += (ud * usc0) * s0.x * (float)dul + (ud * usc1) * s1.x * (float)duh
                     - (first ? udm * umn0 * s0.y : 0.f) - (first ? udm * umn1 * s1.y : 0.f);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        accg[r] = warp_sum(accg[r]);
        accu[r] = warp_sum(accu[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r >= rows) break;
            const float g = accg[r] * ws + (bg ? bg[row0 + r] : 0.f);
            const float u = accu[r] * ws + (bu ? bu[row0 + r] : 0.f);
            float val;
            if (glu_mode == 2) {
                const float gc = fminf(g, limit);
                const float uc = fminf(fmaxf(u, -limit), limit);
                val = (uc + 1.f) * gc / (1.f + expf(-alpha * gc));
            } else if (glu_mode == 3) {
                const float ub = limit > 0.f ? limit * tanhf(u / limit) : u;
                val = alpha * tanhf(g / alpha) / (1.f + expf(-g)) * ub;
            } else {
                val = fllm_glu(g, u, glu_mode);
            }
            Y[row0 + r] = val;
        }
    }
}

int fllm_moe_linear_glu_launch(cudaStream_t s, const void *const *wtab_gate, const void *const *wtab_up,
                               const void *const *btab_gate, const void *const *btab_up, int kind, const int32_t *ids,
                               const float *X, float *Y, int rows, int cols, int slots, int xdiv, int glu_mode, float alpha,
                               float limit, void *scratch, size_t scratch_bytes, const float *w_scales) {
    const bool is_x = kind_is_iq_or_kextra(kind) && kind != KIND_IQ1_M;
    if ((kind != KIND_Q4_K && !is_x) || (cols & 255) != 0 || slots <= 0 || xdiv <= 0 || !wtab_gate || !wtab_up)
        return fllm_set_error("moe_linear_glu: unsupported shape or weight type");
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0)
        return fllm_set_error("moe_linear_glu: activations unaligned");
    const int inputs = (slots + xdiv - 1) / xdiv;
    const size_t xq_bytes = ((size_t)inputs * cols + 255) & ~size_t(255);
    const size_t need = xq_bytes + (size_t)inputs * (cols / 32) * sizeof(float2);
    if (!scratch || need > scratch_bytes)
        return fllm_set_error("moe_linear_glu: scratch too small");
    fllm_x16_filled = false;
    fllm_x8_filled = false;
    int8_t *xq = static_cast<int8_t *>(scratch);
    float2 *xs = reinterpret_cast<float2 *>(static_cast<char *>(scratch) + xq_bytes);
    const size_t groups = (size_t)inputs * cols / 32;
    quantize_x8_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(X, xq, xs, groups);
    if (is_x) {
        return fllm_moe_linear_glu_x_launch(s, wtab_gate, wtab_up, btab_gate, btab_up, kind, ids, xq, xs, Y, rows, cols, slots, xdiv,
                                            glu_mode, alpha, limit, w_scales);
    }
    const dim3 block(128), grid((rows + 7) / 8, slots);
    mmvq_q4k_glu_kernel<2><<<grid, block, 0, s>>>(reinterpret_cast<const uint8_t *const *>(wtab_gate),
                                                  reinterpret_cast<const uint8_t *const *>(wtab_up),
                                                  reinterpret_cast<const float *const *>(btab_gate),
                                                  reinterpret_cast<const float *const *>(btab_up),
                                                  xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales);
    return fllm_check_launch("moe_linear_glu");
}

#include "mmvq_x.cuh"
