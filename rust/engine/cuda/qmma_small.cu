// fLLM CUDA backend: int8 tensor-core GEMM for K-quants / Q8_0 with 1 to 32 tokens (decode of several concurrent users), built to stream the weights at the memory bandwidth.
//
// Why this kernel exists. For 5 to 32 tokens the FP16 tensor-core kernels of qgemm*.cu stage weights and activations through shared memory in a two-stage pipeline: one
// 64-row block fits per SM (4 warps, one per scheduler), a scheduler issues every 3.5 cycles and DRAM sits at 30 % (Nsight Compute, scripts/cuda_microbench). The dp4a kernels
// of mmvq.cu are instruction-bound from the second token on. Here:
//   * the weights go from global memory straight into registers (no shared-memory pipeline, no barrier in the main loop), many warps per SM hide the latency;
//   * the 4-bit nibbles are the A operand of `mma.m8n8k16.s8` unchanged (a mask and a shift), the activations (int8, one scale per 32 values, the Q8_1 layout of mmvq.cu)
//     the B operand; the sub-block scale and minimum are applied to the int32 result;
//   * a warp owns 8 * R rows, the lane layout is chosen so that the 16 k-slots of one mma all lie in one 32-value sub-block (one scale), and the 4 lanes of a row read 32
//     contiguous bytes per chunk.
// The activations are rounded to 8 bits (about 1 % relative error per output), the same trade as mmvq.cu for 1 to 4 tokens.
#include "common.cuh"
#include "fllm_cuda_internal.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define QS_TC 1
#else
#define QS_TC 0
#endif

__device__ __forceinline__ void qs_mma(int &c0, int &c1, uint32_t a, uint32_t b) {
#ifdef QS_DBG_NOMMA
    c0 += (int)(a ^ b); c1 += (int)(a + b);
#elif QS_TC
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#else
    (void)c0; (void)c1; (void)a; (void)b;
#endif
}

// xq[n][k] = round(x / dx) per 32-group, xs[n][g] = {dx, dx * sum(xq)}. One warp per group.
__global__ void qs_quant_kernel(const float *__restrict__ x, int8_t *__restrict__ xq, float2 *__restrict__ xs, size_t groups) {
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

__device__ __forceinline__ uint32_t qs_byte(const uint4 &h, int i) {  // the 12 scale bytes of a Q4_K block live in h.y .. h.w
    const uint32_t w = i < 4 ? h.y : (i < 8 ? h.z : h.w);
    return (w >> ((i & 3) * 8)) & 0xffu;
}
__device__ __forceinline__ void qs_scmin(const uint4 &h, int g, float &sc, float &mn) {
    if (g < 4) {
        sc = (float)(qs_byte(h, g) & 63u);
        mn = (float)(qs_byte(h, g + 4) & 63u);
    } else {
        sc = (float)((qs_byte(h, g + 4) & 15u) | ((qs_byte(h, g - 4) >> 6) << 4));
        mn = (float)((qs_byte(h, g + 4) >> 4) | ((qs_byte(h, g) >> 6) << 4));
    }
}

// Q4_K (144-byte blocks: d, dmin, 12 scale bytes, 128 nibble bytes). NT: tiles of 8 tokens, R: tiles of 8 rows per warp, W: warps of a block that share the k range.
// grid.x = row blocks of 8 * R rows, grid.y = k slices (split-K: then Y holds splits partial results, summed by qs_reduce_kernel).
// IND: the W warps of a block are independent (each owns 8 * R rows and the whole k slice, no reduction); else they share the rows and split the k slice
template <int NT, int R, int W, bool PF, bool IND>
__global__ void __launch_bounds__(W * 32)
qs_q4k_kernel(const uint8_t *__restrict__ Wt, const int8_t *__restrict__ Xq, const float2 *__restrict__ Xs, float *__restrict__ Y, const float *__restrict__ bias,
              int rows, int cols, int batch) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kq = lane & 3, rr = lane >> 2;
    const int nsb = cols >> 8, sg = cols >> 5;
    const size_t rowb = (size_t)nsb * 144;
    const int row_base = IND ? (blockIdx.x * W + warp) * (8 * R) : blockIdx.x * (8 * R);
    const uint8_t *rp[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int row = row_base + r * 8 + rr;
        rp[r] = Wt + (size_t)(row < rows ? row : rows - 1) * rowb;
    }
    bool tv[NT];
    const int8_t *xp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        const int t = nt * 8 + rr;
        tv[nt] = t < batch;
        xp[nt] = Xq + (size_t)(tv[nt] ? t : 0) * cols + 8 * kq;
    }
    const int splits = gridDim.y;
    const int per = (nsb + splits - 1) / splits;
    const int sb_lo = blockIdx.y * per, sb_hi = min(nsb, sb_lo + per);
    float acc[R][NT][2];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc[r][nt][0] = acc[r][nt][1] = 0.f;

    // each warp takes a contiguous run of super-blocks: the 144-byte blocks of a row are then read one after the other by the same warp
    const int wper = IND ? (sb_hi - sb_lo) : (sb_hi - sb_lo + W - 1) / W;
    const int w_lo = IND ? sb_lo : sb_lo + warp * wper, w_hi = IND ? sb_hi : min(sb_hi, w_lo + wper);
    uint4 hdr[R], hdr_n[R];
    uint2 qv[R][4], qv_n[R][4];
    auto load_tile = [&](int sb, uint4 (&h)[R], uint2 (&q)[R][4]) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *bp = rp[r] + (size_t)sb * 144;
            h[r] = __ldg(reinterpret_cast<const uint4 *>(bp));
#pragma unroll
            for (int j = 0; j < 4; j++) q[r][j] = __ldg(reinterpret_cast<const uint2 *>(bp + 16 + 32 * j + 8 * kq));
        }
    };
    if (w_lo < w_hi) load_tile(w_lo, hdr, qv);
    for (int sb = w_lo; sb < w_hi; sb++) {
        // the next block is requested before the current one is multiplied: its latency hides behind the mma and the scale arithmetic
        if (PF && sb + 1 < w_hi) load_tile(sb + 1, hdr_n, qv_n);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int j = q >> 1, hi = q & 1;
            uint2 xb[NT];
            float2 sx[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
#ifdef QS_DBG_NOX
                xb[nt] = make_uint2(0x01010101u * (unsigned)(q + 1), 0x01010101u);
#else
                xb[nt] = tv[nt] ? __ldg(reinterpret_cast<const uint2 *>(xp[nt] + (size_t)sb * 256 + 64 * j + 32 * hi)) : make_uint2(0u, 0u);
#endif
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const int t = nt * 8 + kq * 2 + c;
#ifdef QS_DBG_NOX
                    sx[nt][c] = make_float2(0.5f, 0.25f);
#else
                    sx[nt][c] = t < batch ? __ldg(Xs + (size_t)t * sg + sb * 8 + q) : make_float2(0.f, 0.f);
#endif
                }
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint32_t wx = hi ? (qv[r][j].x >> 4) & 0x0F0F0F0Fu : qv[r][j].x & 0x0F0F0F0Fu;
                const uint32_t wy = hi ? (qv[r][j].y >> 4) & 0x0F0F0F0Fu : qv[r][j].y & 0x0F0F0F0Fu;
                int ia[NT][2];
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    ia[nt][0] = ia[nt][1] = 0;
                    qs_mma(ia[nt][0], ia[nt][1], wx, xb[nt].x);
                    qs_mma(ia[nt][0], ia[nt][1], wy, xb[nt].y);
                }
                const float d = h2f_bits((uint16_t)(hdr[r].x & 0xffffu)), dmin = h2f_bits((uint16_t)(hdr[r].x >> 16));
                float sc, mn;
                qs_scmin(hdr[r], q, sc, mn);
                const float ds = d * sc, dm = dmin * mn;
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int c = 0; c < 2; c++) {
#ifdef QS_DBG_NOSC
                        acc[r][nt][c] += (float)ia[nt][c];
#else
                        acc[r][nt][c] += ds * sx[nt][c].x * (float)ia[nt][c] - dm * sx[nt][c].y;
#endif
                    }
            }
        }
        if (PF) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                hdr[r] = hdr_n[r];
#pragma unroll
                for (int j = 0; j < 4; j++) qv[r][j] = qv_n[r][j];
            }
        } else if (sb + 1 < w_hi) {
            load_tile(sb + 1, hdr, qv);
        }
    }
    // the W warps of the block hold partial sums of the same outputs
    __shared__ float red[(!IND && W > 1) ? W - 1 : 1][R * NT * 2][32];
    if (!IND && W > 1) {
        if (warp > 0) {
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int c = 0; c < 2; c++) red[warp - 1][(r * NT + nt) * 2 + c][lane] = acc[r][nt][c];
        }
        __syncthreads();
        if (warp > 0) return;
#pragma unroll
        for (int w = 0; w < W - 1; w++)
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int c = 0; c < 2; c++) acc[r][nt][c] += red[w][(r * NT + nt) * 2 + c][lane];
    }
    float *out = Y + (size_t)blockIdx.y * batch * rows * (gridDim.y > 1 ? 1 : 0);
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int row = row_base + r * 8 + rr;
        if (row >= rows) continue;
        const float bv = (bias && gridDim.y == 1) ? bias[row] : 0.f;
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int t = nt * 8 + kq * 2 + c;
                if (t < batch) out[(size_t)t * rows + row] = acc[r][nt][c] + bv;
            }
    }
}

__global__ void qs_reduce_kernel(const float *__restrict__ part, float *__restrict__ Y, const float *__restrict__ bias, int rows, size_t count, int splits) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        float s = bias ? bias[i % rows] : 0.f;
        for (int z = 0; z < splits; z++) s += part[(size_t)z * count + i];
        Y[i] = s;
    }
}

static int qs_sm_count() {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 40;
    }
    return sms;
}

// target: at least `bpsm` blocks per SM (FLLM_QS_BPSM, default 3), split along k where the rows alone do not give that
static int qs_default_bpsm() {
    static const int v = [] {
        const char *e = getenv("FLLM_QS_BPSM");
        const int n = e ? atoi(e) : 3;
        return n >= 1 && n <= 16 ? n : 3;
    }();
    return v;
}

template <int NT, int R, int W, bool PF = true, bool IND = false>
static int qs_launch_q4k(cudaStream_t s, const uint8_t *w, const int8_t *xq, const float2 *xs, float *Y, const float *bias, int rows, int cols, int batch, float *part,
                         size_t part_bytes, int bpsm = qs_default_bpsm()) {
    const int row_blocks = (rows + 8 * R * (IND ? W : 1) - 1) / (8 * R * (IND ? W : 1));
    const int nsb = cols >> 8;
    int splits = (bpsm * qs_sm_count() + row_blocks - 1) / row_blocks;
    if (splits > 8) splits = 8;
    const int kmin = IND ? 2 : 2 * W;
    if (splits > nsb / kmin && nsb / kmin >= 1) splits = nsb / kmin;
    if (splits < 1) splits = 1;
    while (splits > 1 && (size_t)splits * batch * rows * sizeof(float) > part_bytes) splits--;
    const dim3 grid(row_blocks, splits), block(W * 32);
    qs_q4k_kernel<NT, R, W, PF, IND><<<grid, block, 0, s>>>(w, xq, xs, splits > 1 ? part : Y, bias, rows, cols, batch);
    if (splits > 1) {
        const size_t count = (size_t)batch * rows;
        qs_reduce_kernel<<<(unsigned)((count + 255) / 256), 256, 0, s>>>(part, Y, bias, rows, count, splits);
    }
    return 1;
}

// Q4_K, `batch` 1..32 tokens; xq / xs are the int8 activations (qs_quant_kernel layout), `part` is room for split-K partial results. 1: launched, 0: not taken.
int fllm_qs_q4k_run(cudaStream_t s, const void *W, const int8_t *xq, const float2 *xs, float *Y, const float *bias, int rows, int cols, int batch, float *part,
                    size_t part_bytes) {
    if (batch < 1 || batch > 32 || (cols & 255) != 0 || rows <= 0) return 0;
    const uint8_t *w = static_cast<const uint8_t *>(W);
    if ((reinterpret_cast<uintptr_t>(w) & 15) != 0) return 0;
    if (batch <= 8) return qs_launch_q4k<1, 4, 2>(s, w, xq, xs, Y, bias, rows, cols, batch, part, part_bytes);
    if (batch <= 16) return qs_launch_q4k<2, 4, 2>(s, w, xq, xs, Y, bias, rows, cols, batch, part, part_bytes);
    return qs_launch_q4k<4, 2, 2>(s, w, xq, xs, Y, bias, rows, cols, batch, part, part_bytes);
}
