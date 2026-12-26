// fLLM CUDA backend: integer dot-product kernel for narrow batches (1..16 tokens) of the formats decoded by iq_decode.cuh
// (Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S). Included at the end of mmvq.cu, which owns the int8
// activation layout (`quantize_x8_kernel`).
//
// A lane takes one run of 16 weights: `x_run` produces them as four words of signed 8-bit integers plus two floats such that
//   weight = scale * q - off
// and the dot product with the int8 activations xq (scale dx per 32 values) is
//   dx * (scale * dp4a(q, xq) - off * sum(xq)).
// The decoding rules are those of decode16_iq (iq_decode.cuh); selftest-gpu compares the result with the CPU reference.
#pragma once

// per-byte (a - b) without borrows between the bytes
__device__ __forceinline__ uint32_t x_vsub4(uint32_t a, uint32_t b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
// bits 0..3 of `bits` as bytes 0x00 / 0xFF
__device__ __forceinline__ uint32_t x_sign_mask(uint32_t bits) { return ((bits * 0x00204081u) & 0x01010101u) * 0xffu; }
// negate the bytes of g (values < 128) where the mask byte is 0xFF
__device__ __forceinline__ uint32_t x_negate(uint32_t g, uint32_t mask) { return x_vsub4(g ^ mask, mask); }
// eight grid bytes with the signs of `signs` (bit j = byte j) as two words
__device__ __forceinline__ void x_entry8(uint32_t *q, uint64_t grid, uint32_t signs) {
    q[0] = x_negate((uint32_t)grid, x_sign_mask(signs & 15u));
    q[1] = x_negate((uint32_t)(grid >> 32), x_sign_mask((signs >> 4) & 15u));
}
__device__ __forceinline__ void x_entry8_3(uint32_t *q, uint32_t g0, uint32_t g1, uint32_t signs) {
    q[0] = x_negate(g0, x_sign_mask(signs & 15u));
    q[1] = x_negate(g1, x_sign_mask((signs >> 4) & 15u));
}

__device__ __forceinline__ void iq1s_unpack(uint16_t packed, uint32_t &lo, uint32_t &hi) {
    const uint32_t b0 = packed & 0xffu;
    const uint32_t m0 = (b0 & 0x03u) | ((b0 & 0x0Cu) << 6) | ((b0 & 0x30u) << 12) | ((b0 & 0xC0u) << 18);
    lo = m0 | (((m0 & 0x02020202u) >> 1) * 0xfeu);
    const uint32_t b1 = packed >> 8;
    const uint32_t m1 = (b1 & 0x03u) | ((b1 & 0x0Cu) << 6) | ((b1 & 0x30u) << 12) | ((b1 & 0xC0u) << 18);
    hi = m1 | (((m1 & 0x02020202u) >> 1) * 0xfeu);
}

template <int KIND>
__device__ __forceinline__ void x_run(const uint8_t *rp, int run, uint32_t *q, float &scale, float &off,
                                      const uint32_t *grid_lo = nullptr, const uint32_t *grid_hi = nullptr,
                                      const uint8_t *signs = kIqSigns, const uint16_t *iq1s_lut = nullptr) {
    const uint8_t *b = rp + (size_t)(run >> 4) * kind_block_bytes(KIND);
    const int local = (run & 15) * 16;
    off = 0.f;
    if (KIND == KIND_Q2_K) {
        const float d = h2f_bits(ld16(b + 80)), dmin = h2f_bits(ld16(b + 82));
        const int n = local >> 7, s = (local & 127) >> 5, hg = (local >> 4) & 1;
        const uint32_t sc = b[n * 8 + s * 2 + hg];
        scale = d * (float)(sc & 15u);
        off = dmin * (float)(sc >> 4);
        const uint8_t *p = b + 16 + n * 32 + hg * 16;
#pragma unroll
        for (int k = 0; k < 4; k++) q[k] = (iq_ld32(p + 4 * k) >> (2 * s)) & 0x03030303u;
        return;
    }
    if (KIND == KIND_Q3_K) {
        const float d = h2f_bits(ld16(b + 108));
        const int n = local >> 7, sub = (local & 127) >> 5, side = (local >> 4) & 1;
        const int idx = n * 8 + sub * 2 + side, i = idx & 3, quad = idx >> 2;
        const uint32_t hi = b[96 + i], lo = b[100 + i], packed = b[104 + i];
        const uint32_t nib = (quad & 1 ? lo : hi) >> (quad >= 2 ? 4 : 0);
        scale = d * (float)((int)((nib & 15u) | (((packed >> (2 * quad)) & 3u) << 4)) - 32);
        off = 4.f * scale;  // value = scale * (low + 4 * highbit - 4)
        const uint8_t *p = b + 32 + n * 32 + side * 16, *hm = b + side * 16;
        const int bit = n * 4 + sub;
#pragma unroll
        for (int k = 0; k < 4; k++)
            q[k] = ((iq_ld32(p + 4 * k) >> (2 * sub)) & 0x03030303u) | (((iq_ld32(hm + 4 * k) >> bit) & 0x01010101u) << 2);
        return;
    }
    const float d = h2f_bits(ld16(b));
    const int ib32 = local >> 5, l0 = (local >> 3) & 3;
    if (KIND == KIND_IQ2_XXS) {
        const uint32_t lo = iq_ld32(b + 2 + ib32 * 8), hi = iq_ld32(b + 2 + ib32 * 8 + 4);
        scale = d * (0.5f + (float)(hi >> 28)) * 0.25f;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t gidx = (lo >> (8 * l)) & 0xffu;
            if (grid_lo) {
                x_entry8_3(q + 2 * e, grid_lo[gidx], grid_hi[gidx], signs[(hi >> (7 * l)) & 0x7fu]);
            } else {
                x_entry8(q + 2 * e, kIq2xxsGrid[gidx], signs[(hi >> (7 * l)) & 0x7fu]);
            }
        }
        return;
    }
    if (KIND == KIND_IQ2_XS) {
        const uint32_t sc = b[66 + ib32];
        scale = d * (0.5f + (float)(l0 >= 2 ? sc >> 4 : sc & 15u)) * 0.25f;
        const uint32_t v2 = iq_ld32(b + 2 + ib32 * 8 + l0 * 2);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t v = (v2 >> (16 * e)) & 0xffffu;
            const uint32_t gidx = v & 0x1ffu;
            if (grid_lo) {
                x_entry8_3(q + 2 * e, grid_lo[gidx], grid_hi[gidx], signs[v >> 9]);
            } else {
                x_entry8(q + 2 * e, kIq2xsGrid[gidx], signs[v >> 9]);
            }
        }
        return;
    }
    if (KIND == KIND_IQ2_S) {
        const uint32_t sc = b[74 + ib32], qh = b[66 + ib32];
        scale = d * (0.5f + (float)(l0 >= 2 ? sc >> 4 : sc & 15u)) * 0.25f;
        const uint32_t qs2 = ld16(b + 2 + ib32 * 4 + l0);
        const uint32_t sg2 = ld16(b + 34 + ib32 * 4 + l0);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t gidx = ((qs2 >> (8 * e)) & 0xffu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint32_t sgn = (sg2 >> (8 * e)) & 0xffu;
            if (grid_lo) {
                x_entry8_3(q + 2 * e, grid_lo[gidx], grid_hi[gidx], sgn);
            } else {
                x_entry8(q + 2 * e, kIq2sGrid[gidx], sgn);
            }
        }
        return;
    }
    if (KIND == KIND_IQ3_XXS) {
        const uint32_t ss = iq_ld32(b + 66 + ib32 * 4);
        scale = d * (0.5f + (float)(ss >> 28)) * 0.5f;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            x_entry8_3(q + 2 * e, kIq3xxsGrid[b[2 + ib32 * 8 + l * 2]], kIq3xxsGrid[b[2 + ib32 * 8 + l * 2 + 1]],
                       signs[(ss >> (7 * l)) & 0x7fu]);
        }
        return;
    }
    if (KIND == KIND_IQ3_S) {
        const uint32_t s4 = b[106 + (ib32 >> 1)], qh = b[66 + ib32];
        scale = d * (float)(1 + 2 * (int)((ib32 & 1) ? (s4 >> 4) : (s4 & 15u)));
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t q0 = b[2 + ib32 * 8 + l * 2] | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t q1 = b[2 + ib32 * 8 + l * 2 + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
            x_entry8_3(q + 2 * e, kIq3sGrid[q0], kIq3sGrid[q1], b[74 + ib32 * 4 + l]);
        }
        return;
    }
    if (KIND == KIND_IQ1_S) {
        const uint32_t qh = ld16(b + 34 + ib32 * 2);
        scale = d * (float)(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        off = -scale * delta;  // value = scale * (grid + delta)
        const uint32_t qs2 = ld16(b + 2 + ib32 * 4 + l0);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int l = l0 + e;
            const uint32_t gidx = ((qs2 >> (8 * e)) & 0xffu) | (((qh >> (3 * l)) & 7u) << 8);
            if (iq1s_lut) {
                iq1s_unpack(iq1s_lut[gidx], q[2 * e], q[2 * e + 1]);
            } else {
                const uint64_t g = kIq1sGrid[gidx];
                q[2 * e] = (uint32_t)g;
                q[2 * e + 1] = (uint32_t)(g >> 32);
            }
        }
        return;
    }
}

template <int KIND>
struct XGridSmem {
    static constexpr int N = KIND == KIND_IQ2_XXS ? 256 : (KIND == KIND_IQ2_XS ? 512 : (KIND == KIND_IQ2_S ? 1024 : 1));
    static constexpr int IQ1N = KIND == KIND_IQ1_S ? 2048 : 1;
    static constexpr bool NEED_SIGNS = (KIND == KIND_IQ2_XXS || KIND == KIND_IQ2_XS || KIND == KIND_IQ3_XXS);
    uint32_t lo[N];
    uint32_t hi[N];
    uint16_t iq1s[IQ1N];
    uint8_t signs[NEED_SIGNS ? 128 : 1];
};

template <int KIND>
__device__ __forceinline__ void x_grid_load_smem(XGridSmem<KIND> &sm) {
    if constexpr (KIND == KIND_IQ2_XXS) {
#pragma unroll
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            const uint64_t g = kIq2xxsGrid[i];
            sm.lo[i] = (uint32_t)g;
            sm.hi[i] = (uint32_t)(g >> 32);
        }
    } else if constexpr (KIND == KIND_IQ2_XS) {
#pragma unroll
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            const uint64_t g = kIq2xsGrid[i];
            sm.lo[i] = (uint32_t)g;
            sm.hi[i] = (uint32_t)(g >> 32);
        }
    } else if constexpr (KIND == KIND_IQ2_S) {
#pragma unroll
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
    if constexpr (XGridSmem<KIND>::NEED_SIGNS) {
        if (threadIdx.x < 128) sm.signs[threadIdx.x] = kIqSigns[threadIdx.x];
    }
}

template <int KIND, int NB>
__global__ void __launch_bounds__(128)
mmvq_x_kernel(const uint8_t *__restrict__ W, const int8_t *__restrict__ Xq, const float2 *__restrict__ Xs,
              float *__restrict__ Y, const float *__restrict__ bias, int rows, int cols, int batch,
              const uint8_t *const *wtab = nullptr, const int32_t *ids = nullptr, int xdiv = 1,
              const float *const *btab = nullptr, const float *w_scales = nullptr) {
    __shared__ XGridSmem<KIND> sm;
    x_grid_load_smem<KIND>(sm);
    __shared__ uint4 s_xq[256];
    __shared__ float s_xs[128];
    __shared__ int s_xsum[256];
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
    const int runs = cols >> 4, sg = cols >> 5;
    const bool cache_x = (batch == 1) && (runs <= 256);
    if (cache_x) {
        for (int run = threadIdx.x; run < runs; run += blockDim.x) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(Xq + (size_t)run * 16));
            s_xq[run] = xv;
            int xsum = __dp4a(0x01010101, (int)xv.x, 0);
            xsum = __dp4a(0x01010101, (int)xv.y, xsum);
            xsum = __dp4a(0x01010101, (int)xv.z, xsum);
            s_xsum[run] = __dp4a(0x01010101, (int)xv.w, xsum);
        }
        for (int g = threadIdx.x; g < sg; g += blockDim.x) s_xs[g] = __ldg(&Xs[g].x);
    }
    __syncthreads();
    const uint32_t *glo = XGridSmem<KIND>::N > 1 ? sm.lo : nullptr;
    const uint32_t *ghi = XGridSmem<KIND>::N > 1 ? sm.hi : nullptr;
    const uint8_t *signs = XGridSmem<KIND>::NEED_SIGNS ? sm.signs : kIqSigns;
    const uint16_t *iq1s = KIND == KIND_IQ1_S ? sm.iq1s : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const uint8_t *rp = W + (size_t)row * kind_row_bytes(KIND, cols);
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.f;
    for (int run = lane; run < runs; run += 32) {
        uint32_t q[4];
        float scale, off;
        x_run<KIND>(rp, run, q, scale, off, glo, ghi, signs, iq1s);
        if (cache_x) {
            const uint4 xv = s_xq[run];
            const float dx = s_xs[run >> 1];
            int dot = __dp4a((int)q[0], (int)xv.x, 0);
            dot = __dp4a((int)q[1], (int)xv.y, dot);
            dot = __dp4a((int)q[2], (int)xv.z, dot);
            dot = __dp4a((int)q[3], (int)xv.w, dot);
            float v = scale * (float)dot;
            if (off != 0.f) v -= off * (float)s_xsum[run];
            acc[0] += dx * v;
        } else {
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if (b >= batch) break;
                const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(Xq + (size_t)b * cols + (size_t)run * 16));
                const float dx = __ldg(&Xs[(size_t)b * sg + (run >> 1)].x);
                int dot = __dp4a((int)q[0], (int)xv.x, 0);
                dot = __dp4a((int)q[1], (int)xv.y, dot);
                dot = __dp4a((int)q[2], (int)xv.z, dot);
                dot = __dp4a((int)q[3], (int)xv.w, dot);
                float v = scale * (float)dot;
                if (off != 0.f) {
                    int xsum = __dp4a(0x01010101, (int)xv.x, 0);
                    xsum = __dp4a(0x01010101, (int)xv.y, xsum);
                    xsum = __dp4a(0x01010101, (int)xv.z, xsum);
                    xsum = __dp4a(0x01010101, (int)xv.w, xsum);
                    v -= off * (float)xsum;
                }
                acc[b] += dx * v;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = warp_sum(acc[b]);
    if (lane == 0) {
        const float bv = bias ? bias[row] : 0.f;
#pragma unroll
        for (int b = 0; b < NB; b++)
            if (b < batch) Y[(size_t)b * rows + row] = acc[b] * ws + bv;
    }
}

template <int KIND>
static int mmvq_x_run(cudaStream_t s, const uint8_t *W, const int8_t *xq, const float2 *xs, float *Y, const float *bias,
                      int rows, int cols, int batch) {
    const dim3 block(128), grid((rows + 3) / 4);
    switch (batch) {
        case 1: mmvq_x_kernel<KIND, 1><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        case 2: mmvq_x_kernel<KIND, 2><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        case 3: mmvq_x_kernel<KIND, 3><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        case 4: mmvq_x_kernel<KIND, 4><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        // 5..16 tokens (several users decoding together): the run is decoded once per lane and used for every token, instead of the
        // generic kernels that decode it again for every group of four tokens or go through FP16 tiles
        case 5: case 6: case 7: case 8: mmvq_x_kernel<KIND, 8><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
        default: mmvq_x_kernel<KIND, 16><<<grid, block, 0, s>>>(W, xq, xs, Y, bias, rows, cols, batch); break;
    }
    return 1;
}

// Widest batch the kernel above takes: FLLM_CUDA_MMVQX_MAXB (1..16, default 16).
int fllm_mmvq_x_maxb() {
    static const int v = [] {
        const char *e = getenv("FLLM_CUDA_MMVQX_MAXB");
        const int n = e ? atoi(e) : 16;
        return n < 1 ? 1 : n > 16 ? 16 : n;
    }();
    return v;
}

int fllm_mmvq_x_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows, int cols,
                    int batch, void *scratch, size_t scratch_bytes) {
    if (batch < 1 || batch > fllm_mmvq_x_maxb() || (cols & 255) != 0 || !kind_is_iq_or_kextra(kind)) return 0;
    const size_t xq_bytes = ((size_t)batch * cols + 255) & ~size_t(255);
    const size_t need = xq_bytes + (size_t)batch * (cols / 32) * sizeof(float2);
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 3) != 0 || need > scratch_bytes) return 0;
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
        case KIND_Q2_K: return mmvq_x_run<KIND_Q2_K>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_Q3_K: return mmvq_x_run<KIND_Q3_K>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ2_XXS: return mmvq_x_run<KIND_IQ2_XXS>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ2_XS: return mmvq_x_run<KIND_IQ2_XS>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ2_S: return mmvq_x_run<KIND_IQ2_S>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ3_XXS: return mmvq_x_run<KIND_IQ3_XXS>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ3_S: return mmvq_x_run<KIND_IQ3_S>(s, w, xq, xs, Y, bias, rows, cols, batch);
        case KIND_IQ1_S: return mmvq_x_run<KIND_IQ1_S>(s, w, xq, xs, Y, bias, rows, cols, batch);
        default: return 0;  // IQ1_M: its two 8-value entries of a run carry different deltas, left to the generic kernels
    }
}

static int fllm_moe_linear_x_launch(cudaStream_t s, const void *const *tab, int kind, const int32_t *ids, const int8_t *xq,
                                    const float2 *xs, float *Y, int rows, int cols, int slots, int xdiv, const void *const *btab,
                                    const float *w_scales) {
    const dim3 block(128), grid((rows + 3) / 4, slots);
    const uint8_t *const *wt = reinterpret_cast<const uint8_t *const *>(tab);
    const float *const *bt = reinterpret_cast<const float *const *>(btab);
    switch (kind) {
        case KIND_Q2_K: mmvq_x_kernel<KIND_Q2_K, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_Q3_K: mmvq_x_kernel<KIND_Q3_K, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_IQ2_XXS: mmvq_x_kernel<KIND_IQ2_XXS, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_IQ2_XS: mmvq_x_kernel<KIND_IQ2_XS, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_IQ2_S: mmvq_x_kernel<KIND_IQ2_S, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_IQ3_XXS: mmvq_x_kernel<KIND_IQ3_XXS, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_IQ3_S: mmvq_x_kernel<KIND_IQ3_S, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        case KIND_IQ1_S: mmvq_x_kernel<KIND_IQ1_S, 1><<<grid, block, 0, s>>>(nullptr, xq, xs, Y, nullptr, rows, cols, 1, wt, ids, xdiv, bt, w_scales); break;
        default: return fllm_set_error("moe_linear: unsupported weight type %d", kind);
    }
    return fllm_check_launch("moe_linear_x");
}

template <int KIND>
__global__ void __launch_bounds__(128)
mmvq_x_glu_kernel(const uint8_t *const *wtab_g, const uint8_t *const *wtab_u, const float *const *btab_g,
                  const float *const *btab_u, const int8_t *__restrict__ Xq, const float2 *__restrict__ Xs,
                  float *__restrict__ Y, const int32_t *__restrict__ ids, int rows, int cols, int xdiv, int glu_mode,
                  float alpha, float limit, const float *w_scales) {
    __shared__ XGridSmem<KIND> sm;
    x_grid_load_smem<KIND>(sm);
    __shared__ uint4 s_xq[256];
    __shared__ float s_xs[128];
    __shared__ int s_xsum[256];
    const int slot = blockIdx.y;
    const int e = ids[slot];
    float *Y0 = Y + (size_t)slot * rows;
    if (e < 0 || !wtab_g[e] || !wtab_u[e]) {
        if (threadIdx.x == 0) for (int r = 0; r < rows; r++) Y0[r] = 0.f;
        return;
    }
    const uint8_t *Wg = wtab_g[e], *Wu = wtab_u[e];
    const float *bg = btab_g ? btab_g[e] : nullptr;
    const float *bu = btab_u ? btab_u[e] : nullptr;
    const float ws = w_scales ? w_scales[e] : 1.f;
    Xq += (size_t)(slot / xdiv) * cols;
    Xs += (size_t)(slot / xdiv) * (cols >> 5);
    Y += (size_t)slot * rows;
    const int runs = cols >> 4, sg_cnt = cols >> 5;
    const bool cache_x = runs <= 256;
    if (cache_x) {
        for (int run = threadIdx.x; run < runs; run += blockDim.x) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(Xq + (size_t)run * 16));
            s_xq[run] = xv;
            int xsum = __dp4a(0x01010101, (int)xv.x, 0);
            xsum = __dp4a(0x01010101, (int)xv.y, xsum);
            xsum = __dp4a(0x01010101, (int)xv.z, xsum);
            s_xsum[run] = __dp4a(0x01010101, (int)xv.w, xsum);
        }
        for (int g = threadIdx.x; g < sg_cnt; g += blockDim.x) s_xs[g] = __ldg(&Xs[g].x);
    }
    __syncthreads();
    const uint32_t *glo = XGridSmem<KIND>::N > 1 ? sm.lo : nullptr;
    const uint32_t *ghi = XGridSmem<KIND>::N > 1 ? sm.hi : nullptr;
    const uint8_t *signs = XGridSmem<KIND>::NEED_SIGNS ? sm.signs : kIqSigns;
    const uint16_t *iq1s = KIND == KIND_IQ1_S ? sm.iq1s : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const size_t rb = kind_row_bytes(KIND, cols);
    const uint8_t *rpg = Wg + (size_t)row * rb;
    const uint8_t *rpu = Wu + (size_t)row * rb;
    float accg = 0.f, accu = 0.f;
    for (int run = lane; run < runs; run += 32) {
        const uint4 xv = cache_x ? s_xq[run] : __ldg(reinterpret_cast<const uint4 *>(Xq + (size_t)run * 16));
        const float dx = cache_x ? s_xs[run >> 1] : __ldg(&Xs[run >> 1].x);
        const int xsum = cache_x
            ? s_xsum[run]
            : __dp4a(0x01010101, (int)xv.x, __dp4a(0x01010101, (int)xv.y,
                     __dp4a(0x01010101, (int)xv.z, __dp4a(0x01010101, (int)xv.w, 0))));
        uint32_t qg[4], qu[4];
        float sg, og, su, ou;
        x_run<KIND>(rpg, run, qg, sg, og, glo, ghi, signs, iq1s);
        x_run<KIND>(rpu, run, qu, su, ou, glo, ghi, signs, iq1s);
        int dg = __dp4a((int)qg[0], (int)xv.x, __dp4a((int)qg[1], (int)xv.y,
                 __dp4a((int)qg[2], (int)xv.z, __dp4a((int)qg[3], (int)xv.w, 0))));
        int du = __dp4a((int)qu[0], (int)xv.x, __dp4a((int)qu[1], (int)xv.y,
                 __dp4a((int)qu[2], (int)xv.z, __dp4a((int)qu[3], (int)xv.w, 0))));
        accg += dx * (sg * (float)dg - (og != 0.f ? og * (float)xsum : 0.f));
        accu += dx * (su * (float)du - (ou != 0.f ? ou * (float)xsum : 0.f));
    }
    accg = warp_sum(accg);
    accu = warp_sum(accu);
    if (lane == 0) {
        const float g = accg * ws + (bg ? bg[row] : 0.f);
        const float u = accu * ws + (bu ? bu[row] : 0.f);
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
        Y[row] = val;
    }
}

static int fllm_moe_linear_glu_x_launch(cudaStream_t s, const void *const *wtab_gate, const void *const *wtab_up,
                                        const void *const *btab_gate, const void *const *btab_up, int kind, const int32_t *ids,
                                        const int8_t *xq, const float2 *xs, float *Y, int rows, int cols, int slots, int xdiv,
                                        int glu_mode, float alpha, float limit, const float *w_scales) {
    const dim3 block(128), grid((rows + 3) / 4, slots);
    const uint8_t *const *wtg = reinterpret_cast<const uint8_t *const *>(wtab_gate);
    const uint8_t *const *wtu = reinterpret_cast<const uint8_t *const *>(wtab_up);
    const float *const *btg = reinterpret_cast<const float *const *>(btab_gate);
    const float *const *btu = reinterpret_cast<const float *const *>(btab_up);
    switch (kind) {
        case KIND_Q2_K: mmvq_x_glu_kernel<KIND_Q2_K><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_Q3_K: mmvq_x_glu_kernel<KIND_Q3_K><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_IQ2_XXS: mmvq_x_glu_kernel<KIND_IQ2_XXS><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_IQ2_XS: mmvq_x_glu_kernel<KIND_IQ2_XS><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_IQ2_S: mmvq_x_glu_kernel<KIND_IQ2_S><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_IQ3_XXS: mmvq_x_glu_kernel<KIND_IQ3_XXS><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_IQ3_S: mmvq_x_glu_kernel<KIND_IQ3_S><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        case KIND_IQ1_S: mmvq_x_glu_kernel<KIND_IQ1_S><<<grid, block, 0, s>>>(wtg, wtu, btg, btu, xq, xs, Y, ids, rows, cols, xdiv, glu_mode, alpha, limit, w_scales); break;
        default: return fllm_set_error("moe_linear_glu: unsupported weight type %d", kind);
    }
    return fllm_check_launch("moe_linear_glu_x");
}

