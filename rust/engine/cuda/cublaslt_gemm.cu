// fLLM CUDA backend: dense FP16 / BF16 GEMM through cuBLASLt, loaded at run time.
//
// Hopper (wgmma + TMA) and datacenter Blackwell (tcgen05) kernels for the weights of non-quantized models come with the CUDA libraries; fLLM does
// not link them. libcublasLt is opened with dlopen (LoadLibrary on Windows) the first time a prompt-sized product asks for it; when the library is
// missing, a symbol is absent or any call fails, the function declines (-1) and the caller keeps the built-in tensor-core GEMM (tc_gemm.cu).
// Only the declarations of <cublasLt.h> are used at build time, nothing is linked.
//
//   Y[token][row] = sum_k X[token][k] * W[row][k] + bias[row]     (W: FP16 or BF16 [rows][cols], X and Y: FP32 in the engine's buffers)
//
// The FP32 activations are converted to the weight's 16-bit format in a scratch buffer, the product accumulates in FP32 and is written as FP32.
// Switch FLLM_CUBLASLT = auto | 0 | 1 (fllm_cublaslt_set_mode overrides it): unset and auto use cuBLASLt on every device of compute capability 8.0 and
// newer for batches of 9 tokens and more, 1 does the same, 0 never. Measured on an A100-SXM4-40GB (the self test group `hgemm` with
// FLLM_SELFTEST_BENCH=1, 60 checks ok): 14.6 against 1.7 TFLOPS at 16 tokens, 108.9 against 25.0 at 256, 209.0 against 48.0 at 4096 (F16, 4096x4096),
// and a 7B BF16 model at 16 users went from 161 to 671 tokens/s. Hopper and Blackwell run the same code path and are not measured.
//
// Test level: the self test group `hgemm` checks it on a device (A100).
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

#include <cuda_bf16.h>
#include <cublasLt.h>

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "common.cuh"
#include "fllm_cuda_internal.h"
#include "hopper_util.h"

void fllm_cublaslt_set_mode(int mode);
int fllm_cublaslt_gemm_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows, int cols, int batch);

namespace {

struct Api {
    decltype(&cublasLtCreate) create = nullptr;
    decltype(&cublasLtMatmulDescCreate) desc_create = nullptr;
    decltype(&cublasLtMatmulDescDestroy) desc_destroy = nullptr;
    decltype(&cublasLtMatmulDescSetAttribute) desc_set = nullptr;
    decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
    decltype(&cublasLtMatrixLayoutDestroy) layout_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceCreate) pref_create = nullptr;
    decltype(&cublasLtMatmulPreferenceDestroy) pref_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set = nullptr;
    decltype(&cublasLtMatmulAlgoGetHeuristic) heuristic = nullptr;
    decltype(&cublasLtMatmul) matmul = nullptr;
    bool ok = false;
};

void *open_library() {
    const char *forced = getenv("FLLM_CUBLASLT_LIB");
#if defined(_WIN32)
    const char *names[] = {forced, "cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll"};
    for (const char *n : names)
        if (n && *n)
            if (void *h = (void *)LoadLibraryA(n)) return h;
#else
    const char *names[] = {forced, "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11", "libcublasLt.so"};
    for (const char *n : names)
        if (n && *n)
            if (void *h = dlopen(n, RTLD_NOW | RTLD_LOCAL)) return h;
#endif
    return nullptr;
}

template <class F>
bool load(void *lib, const char *name, F &out) {
#if defined(_WIN32)
    out = reinterpret_cast<F>(GetProcAddress((HMODULE)lib, name));
#else
    out = reinterpret_cast<F>(dlsym(lib, name));
#endif
    return out != nullptr;
}

const Api &api() {
    static const Api a = [] {
        Api r;
        void *lib = open_library();
        if (!lib) return r;
        r.ok = load(lib, "cublasLtCreate", r.create) && load(lib, "cublasLtMatmulDescCreate", r.desc_create) &&
               load(lib, "cublasLtMatmulDescDestroy", r.desc_destroy) && load(lib, "cublasLtMatmulDescSetAttribute", r.desc_set) &&
               load(lib, "cublasLtMatrixLayoutCreate", r.layout_create) && load(lib, "cublasLtMatrixLayoutDestroy", r.layout_destroy) &&
               load(lib, "cublasLtMatmulPreferenceCreate", r.pref_create) && load(lib, "cublasLtMatmulPreferenceDestroy", r.pref_destroy) &&
               load(lib, "cublasLtMatmulPreferenceSetAttribute", r.pref_set) && load(lib, "cublasLtMatmulAlgoGetHeuristic", r.heuristic) &&
               load(lib, "cublasLtMatmul", r.matmul);
        return r;
    }();
    return a;
}

constexpr size_t kWorkspace = (size_t)32 << 20;

struct Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo;
    size_t workspace = 0;
    bool biased = false;  // the bias is added by the epilogue of the product (its pointer is set before every launch)
};

// Per thread and device: the handle, the workspace, the converted activations, and the plan of every product shape.
struct Context {
    cublasLtHandle_t handle = nullptr;
    void *workspace = nullptr;
    void *x16 = nullptr;
    size_t x16_bytes = 0;
    void *w16 = nullptr;
    size_t w16_bytes = 0;
    std::map<std::tuple<int, int, int, int, int, int>, Plan> plans;  // (rows, cols, batch, kind, with bias, c_ld)
    // what x16 holds: the conversion of this input (pointer, count, kind, scale) as of this generation of the activations (fllm_x_gen); 0: nothing usable
    const float *tag_x = nullptr;
    size_t tag_n = 0;
    int tag_kind = -1;
    float tag_scale = 1.f;
    uint64_t tag_gen = 0;
    size_t workspace_bytes = 0;
};

void log_lt_once(const char *tag, const char *msg) {
    static std::mutex mu;
    static std::map<std::string, bool> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (seen[tag]) return;
    seen[tag] = true;
    fprintf(stderr, "[fllm-cublaslt] %s\n", msg);
}

__global__ void to_half_vec_kernel(const float4 *__restrict__ x, uint2 *__restrict__ y, size_t n4, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = x[i];
        const __half2 lo = __floats2half2_rn(v.x * scale, v.y * scale);
        const __half2 hi = __floats2half2_rn(v.z * scale, v.w * scale);
        uint2 r;
        r.x = *reinterpret_cast<const uint32_t *>(&lo);
        r.y = *reinterpret_cast<const uint32_t *>(&hi);
        y[i] = r;
    }
}
__global__ void to_bf16_vec_kernel(const float4 *__restrict__ x, uint2 *__restrict__ y, size_t n4, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = x[i];
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * scale, v.y * scale);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * scale, v.w * scale);
        uint2 r;
        r.x = *reinterpret_cast<const uint32_t *>(&lo);
        r.y = *reinterpret_cast<const uint32_t *>(&hi);
        y[i] = r;
    }
}
__global__ void to_half_kernel(const float *__restrict__ x, __half *__restrict__ y, size_t n, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __float2half_rn(x[i] * scale);
}
__global__ void to_bf16_kernel(const float *__restrict__ x, __nv_bfloat16 *__restrict__ y, size_t n, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __float2bfloat16_rn(x[i] * scale);
}
// out = 16-bit(glu(gate, up)), four values per thread (the count is a multiple of four, all three arrays 16-byte aligned): the gated activation of a
// feed-forward block goes straight into the GEMM's input, without the FP32 array in between
template <bool BF16>
__global__ void glu_to16_kernel(const float4 *__restrict__ gate, const float4 *__restrict__ up, uint2 *__restrict__ out, size_t n4, int mode) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 g = gate[i], u = up[i];
        const float a = fllm_glu(g.x, u.x, mode), b = fllm_glu(g.y, u.y, mode), c = fllm_glu(g.z, u.z, mode), d = fllm_glu(g.w, u.w, mode);
        uint2 r;
        if (BF16) {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b), hi = __floats2bfloat162_rn(c, d);
            r.x = *reinterpret_cast<const uint32_t *>(&lo);
            r.y = *reinterpret_cast<const uint32_t *>(&hi);
        } else {
            const __half2 lo = __floats2half2_rn(a, b), hi = __floats2half2_rn(c, d);
            r.x = *reinterpret_cast<const uint32_t *>(&lo);
            r.y = *reinterpret_cast<const uint32_t *>(&hi);
        }
        out[i] = r;
    }
}

__global__ void add_bias_kernel(float *__restrict__ y, const float *__restrict__ bias, size_t n, int rows, int ld) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t b = i / rows, r = i % rows;
        y[b * ld + r] += bias[r];
    }
}

std::atomic_int g_mode{-2};
std::atomic_bool g_failed{false};  // a plan or call failed once: stay with the built-in GEMM

int mode() {
    const int forced = g_mode.load();
    if (forced >= 0) return forced;
    // unset = auto: on from compute capability 8.0 for 9 tokens and more (measured on an A100), for FP16 weights from 7.5 (Tesla T4: see docs); FLLM_CUBLASLT=0 switches it off
    static const int env = [] {
        const char *v = getenv("FLLM_CUBLASLT");
        return v == nullptr || *v == 0 ? -1 : fllm_env_tri("FLLM_CUBLASLT");
    }();
    return env;
}

// one context per thread and device, shared by the product and by the norm kernels that fill its activations
Context &context_for(int dev) {
    static thread_local std::map<int, Context> contexts;
    return contexts[dev];
}

bool make_plan_with_compute(const Api &api, Context &ctx, Plan &p, cublasComputeType_t compute, int rows, int cols, int batch, cudaDataType in,
                            bool biased, bool narrow_out, cudaStream_t s, const void *W, const void *X_buf, void *Y, const float *bias, int c_ld, bool tune, float alpha) {
    if (c_ld <= 0) c_ld = rows;
    if (api.desc_create(&p.desc, compute, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    const cublasOperation_t trans = CUBLAS_OP_T, none = CUBLAS_OP_N;
    if (api.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof trans) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &none, sizeof none) != CUBLAS_STATUS_SUCCESS)
        return false;
    if (biased) {
        // D = A * B + bias[row] in the epilogue (one value per row of the column-major result = per output feature): no separate add_bias_kernel
        const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
        const cudaDataType bt = CUDA_R_32F;
        if (api.desc_set(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set(p.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt) != CUBLAS_STATUS_SUCCESS)
            return false;
        p.biased = true;
    }
    // column-major view of the row-major operands: A = W^T is cols x rows (ld cols), B = X^T is cols x batch (ld cols), D = Y^T is rows x batch (ld c_ld)
    if (api.layout_create(&p.a, in, cols, rows, cols) != CUBLAS_STATUS_SUCCESS || api.layout_create(&p.b, in, cols, batch, cols) != CUBLAS_STATUS_SUCCESS ||
        api.layout_create(&p.c, narrow_out ? in : CUDA_R_32F, rows, batch, c_ld) != CUBLAS_STATUS_SUCCESS)
        return false;
    cublasLtMatmulPreference_t pref = nullptr;
    if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    const uint64_t ws = ctx.workspace ? ctx.workspace_bytes : 0;
    cublasLtMatmulHeuristicResult_t results[8];
    int found = 0;
    // Time up to 8 heuristic candidates, once per shape, for few rows and for callers that repeat a large shape many times (`tune`, diffusion models:
    // on sm_75 the first candidate for 1056..4128 rows can be a slow one). Not for the prompts of language models: nearly every prompt has another
    // length, and the measurement would cost far more than the product.
    const int want = ((batch <= 64 || tune) && W && X_buf && Y) ? 8 : 1;
    bool ok = api.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == CUBLAS_STATUS_SUCCESS &&
              api.heuristic(ctx.handle, p.desc, p.a, p.b, p.c, p.c, pref, want, results, &found) == CUBLAS_STATUS_SUCCESS && found > 0 &&
              results[0].state == CUBLAS_STATUS_SUCCESS;
    api.pref_destroy(pref);
    if (!ok) return false;
    int best = 0;
    if (want > 1 && found > 1 && (!p.biased || (bias && api.desc_set(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias) == CUBLAS_STATUS_SUCCESS))) {
        const float beta = 0.f;  // (`alpha` is the one of the product: the best candidate for 1 can take twice as long with another factor)
        float best_ms = 1e30f;
        cudaEvent_t ea = nullptr, eb = nullptr;
        if (cudaEventCreate(&ea) == cudaSuccess && cudaEventCreate(&eb) == cudaSuccess) {
            for (int k = 0; k < found; k++) {
                if (results[k].state != CUBLAS_STATUS_SUCCESS) continue;
                void *wsp = results[k].workspaceSize ? ctx.workspace : nullptr;
                if (api.matmul(ctx.handle, p.desc, &alpha, W, p.a, X_buf, p.b, &beta, Y, p.c, Y, p.c, &results[k].algo, wsp, results[k].workspaceSize, s) !=
                    CUBLAS_STATUS_SUCCESS) {
                    cudaGetLastError();
                    continue;
                }
                if (cudaEventRecord(ea, s) != cudaSuccess) break;
                for (int it = 0; it < 3; it++) {
                    if (api.matmul(ctx.handle, p.desc, &alpha, W, p.a, X_buf, p.b, &beta, Y, p.c, Y, p.c, &results[k].algo, wsp, results[k].workspaceSize, s) !=
                        CUBLAS_STATUS_SUCCESS)
                        break;
                }
                if (cudaEventRecord(eb, s) == cudaSuccess && cudaEventSynchronize(eb) == cudaSuccess) {
                    float ms = 1e30f;
                    if (cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess && ms < best_ms) {
                        best_ms = ms;
                        best = k;
                    }
                }
            }
        }
        if (ea) cudaEventDestroy(ea);
        if (eb) cudaEventDestroy(eb);
    }
    p.algo = results[best].algo;
    p.workspace = results[best].workspaceSize;
    return true;
}

bool make_plan(const Api &api, Context &ctx, Plan &p, int rows, int cols, int batch, cudaDataType in, bool biased, bool narrow_out = false,
               cudaStream_t s = nullptr, const void *W = nullptr, const void *X_buf = nullptr, void *Y = nullptr, const float *bias = nullptr, int c_ld = 0,
               bool tune = false, float alpha = 1.f) {
    if (make_plan_with_compute(api, ctx, p, CUBLAS_COMPUTE_32F, rows, cols, batch, in, biased, narrow_out, s, W, X_buf, Y, bias, c_ld, tune, alpha)) {
        return true;
    }
    if (p.desc) api.desc_destroy(p.desc);
    if (p.a) api.layout_destroy(p.a);
    if (p.b) api.layout_destroy(p.b);
    if (p.c) api.layout_destroy(p.c);
    p = Plan();
    if (in == CUDA_R_16F && make_plan_with_compute(api, ctx, p, CUBLAS_COMPUTE_32F_FAST_16F, rows, cols, batch, in, biased, narrow_out, s, W, X_buf, Y, bias, c_ld, tune, alpha)) {
        log_lt_once("fast16f", "using CUBLAS_COMPUTE_32F_FAST_16F fallback for FP16 GEMM");
        return true;
    }
    return false;
}

bool ensure_workspace(Context &ctx) {
    if (ctx.workspace) return true;
    const size_t tries[] = {kWorkspace, (size_t)4 << 20};
    for (size_t sz : tries) {
        if (cudaMalloc(&ctx.workspace, sz) == cudaSuccess) {
            ctx.workspace_bytes = sz;
            return true;
        }
        cudaGetLastError();
    }
    ctx.workspace = nullptr;
    ctx.workspace_bytes = 0;
    log_lt_once("ws-oom", "workspace allocation failed; continuing with zero-workspace cuBLASLt heuristic");
    return false;
}

}  // namespace

void *fllm_cublaslt_x16_buffer(cudaStream_t s, size_t bytes) {
    // Turing (sm_75) takes FP16 weights too: its FP16 tensor cores are what cuBLASLt picks there (BF16 needs sm_80)
    if (mode() == 0 || g_failed.load() || fllm_exact_math() || fllm_cc() < 75) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    Context &ctx = context_for(dev);
    if (ctx.x16 && ctx.x16_bytes >= bytes) return ctx.x16;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return nullptr;
    }
    // (not freed, like the growth in fllm_cublaslt_gemm_try: a captured graph may hold the old pointer)
    void *p = nullptr;
    const size_t want = bytes > 2 * ctx.x16_bytes ? bytes : 2 * ctx.x16_bytes;
    if (cudaMalloc(&p, want) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    ctx.x16 = p;
    ctx.x16_bytes = want;
    return p;
}

void *fllm_cublaslt_w16_buffer(cudaStream_t s, size_t bytes) {
    if (mode() == 0 || g_failed.load() || fllm_exact_math() || fllm_cc() < 75) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    Context &ctx = context_for(dev);
    if (ctx.w16 && ctx.w16_bytes >= bytes) return ctx.w16;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return nullptr;
    }
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (ctx.w16) cudaFree(ctx.w16);
    ctx.w16 = p;
    ctx.w16_bytes = bytes;
    return p;
}

void fllm_cublaslt_x16_tag(const void *x, size_t n, int kind, uint64_t gen) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    Context &ctx = context_for(dev);
    ctx.tag_x = static_cast<const float *>(x);
    ctx.tag_n = n;
    ctx.tag_kind = kind;
    ctx.tag_scale = 1.f;
    ctx.tag_gen = gen;
}

// FLLM_ACT_DTYPE: the same product on narrow activations (X [batch, cols] and Y [batch, rows] are BF16 for BF16 weights, FP16 for FP16 weights): no conversion of the
// input, the result is written narrow, and the bias (FP32) comes from the epilogue or, when cuBLASLt has no algorithm with one, from a small kernel afterwards.
// Returns 0 when the product was computed, -1 when the caller has to use another way, > 0 on a launch error.
int fllm_cublaslt_gemm_narrow_try(cudaStream_t s, const void *W, int kind, const void *X, void *Y, const float *bias, int rows, int cols, int batch) {
    if (mode() == 0 || g_failed.load() || (kind != KIND_F16 && kind != KIND_BF16) || fllm_exact_math() || fllm_cc() < 75 || (fllm_cc() < 80 && kind == KIND_BF16)) return -1;
    if (batch < 9 || rows <= 0 || cols <= 0 || (cols & 7) != 0 || (rows & 7) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(W) & 15) != 0 || (reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(Y) & 15) != 0) return -1;
    const Api &lt = api();
    if (!lt.ok) {
        g_failed = true;
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    Context &ctx = context_for(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
    cudaGetLastError();
    if (!ctx.handle || !ctx.workspace) {
        if (capturing) return -1;  // allocation and library start-up are not allowed inside a graph capture; the first uncaptured call does them
        if (!ctx.handle && lt.create(&ctx.handle) != CUBLAS_STATUS_SUCCESS) {
            g_failed = true;
            return -1;
        }
        if (!ctx.workspace && cudaMalloc(&ctx.workspace, kWorkspace) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
    }
    static const bool no_epilogue = getenv("FLLM_CUBLASLT_NO_BIAS_EPILOGUE") != nullptr;
    const bool want_bias = bias != nullptr && !no_epilogue && (reinterpret_cast<uintptr_t>(bias) & 15) == 0;
    const char *x_lo = reinterpret_cast<const char *>(X), *x_hi = x_lo + (size_t)batch * cols * 2;
    const char *y_lo = reinterpret_cast<const char *>(Y), *y_hi = y_lo + (size_t)batch * rows * 2;
    const void *x_bench = (y_lo >= x_hi || x_lo >= y_hi) ? X : nullptr;
    const auto key = std::make_tuple(rows, cols, batch, kind, 2 | (want_bias ? 1 : 0), rows);
    auto it = ctx.plans.find(key);
    if (it == ctx.plans.end()) {
        if (capturing) return -1;
        Plan p;
        const cudaDataType in = kind == KIND_F16 ? CUDA_R_16F : CUDA_R_16BF;
        if (!make_plan(lt, ctx, p, rows, cols, batch, in, want_bias, true, s, W, x_bench, Y, bias, rows)) {
            if (want_bias) {
                if (p.desc) lt.desc_destroy(p.desc);
                p = Plan();
                if (!make_plan(lt, ctx, p, rows, cols, batch, in, false, true, s, W, x_bench, Y, nullptr, rows)) p.desc = nullptr;
            } else {
                p.desc = nullptr;
            }
        }
        it = ctx.plans.emplace(key, p).first;
    }
    const Plan &p = it->second;
    if (!p.desc) return -1;
    if (p.biased && lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias) != CUBLAS_STATUS_SUCCESS) {
        g_failed = true;
        return -1;
    }
    const float alpha = 1.f, beta = 0.f;
    const cublasStatus_t st = lt.matmul(ctx.handle, p.desc, &alpha, W, p.a, X, p.b, &beta, Y, p.c, Y, p.c, &p.algo, p.workspace ? ctx.workspace : nullptr, p.workspace, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        g_failed = true;
        return -1;
    }
    if (bias && !p.biased) {
        if (int e = fllm_na_bias_launch(s, kind == KIND_BF16 ? 2 : 1, Y, bias, rows, batch)) return e;
    }
    return fllm_check_launch("cublasLt gemm (narrow)");
}

void fllm_cublaslt_set_mode(int mode_value) { g_mode.store(mode_value < -1 || mode_value > 1 ? -1 : mode_value); }

// Returns 0 when the product was computed, -1 when the caller has to use another kernel, > 0 on a launch error.
static int cublaslt_gemm_scaled_strided_impl(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias,
                                             int rows, int cols, int batch, int c_ld, float x_scale, float y_scale,
                                             void *x16_fallback, size_t x16_fallback_bytes) {
    if (c_ld <= 0) c_ld = rows;
    const int m = mode();
    if (m == 0 || g_failed.load() || (kind != KIND_F16 && kind != KIND_BF16) || fllm_exact_math() || fllm_cc() < 75 || (fllm_cc() < 80 && kind == KIND_BF16)) return -1;
    if (batch < 9 || rows <= 0 || cols <= 0 || (cols & 7) != 0 || (rows & 3) != 0 || c_ld < rows) return -1;
    // a pending gated activation (X = gate, fllm_glu_up = up) is folded into the conversion of the activations; the caller computes it itself when this
    // function declines or fails (the pending state stays set until the product has been launched)
    const bool glu = fllm_glu_up != nullptr;
    if (glu && (fllm_glu_half || x_scale != 1.f || (reinterpret_cast<uintptr_t>(fllm_glu_up) & 15) != 0)) return -1;
    if ((reinterpret_cast<uintptr_t>(W) & 15) != 0 || (reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(Y) & 15) != 0) return -1;
    const Api &lt = api();
    if (!lt.ok) {
        log_lt_once("dlopen", "libcublasLt.so could not be loaded (or is missing required symbols); falling back to built-in GEMM");
        g_failed = true;
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    Context &ctx = context_for(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
    cudaGetLastError();
    const size_t x_bytes = (size_t)batch * cols * 2;
    void *x16_ptr = ctx.x16;
    bool using_fallback_x16 = false;
    if (!ctx.handle || (!ctx.workspace && ctx.workspace_bytes == 0) || x_bytes > ctx.x16_bytes) {
        if (capturing && (!ctx.handle || x_bytes > ctx.x16_bytes)) return -1;
        if (!ctx.handle && lt.create(&ctx.handle) != CUBLAS_STATUS_SUCCESS) {
            log_lt_once("create", "cublasLtCreate failed; falling back to built-in GEMM");
            g_failed = true;
            return -1;
        }
        if (!capturing && !ctx.workspace) {
            ensure_workspace(ctx);
        }
        if (x_bytes > ctx.x16_bytes) {
            // Try reusing caller's already-allocated stream x16 scratch if ctx.x16 cannot grow under tight VRAM.
            void *p = nullptr;
            const size_t want = x_bytes > 2 * ctx.x16_bytes ? x_bytes : 2 * ctx.x16_bytes;
            if (cudaMalloc(&p, want) == cudaSuccess) {
                ctx.x16 = p;
                ctx.x16_bytes = want;
                x16_ptr = p;
            } else {
                cudaGetLastError();
                if (want > x_bytes && cudaMalloc(&p, x_bytes) == cudaSuccess) {
                    ctx.x16 = p;
                    ctx.x16_bytes = x_bytes;
                    x16_ptr = p;
                } else {
                    cudaGetLastError();
                    if (x16_fallback && x16_fallback_bytes >= x_bytes) {
                        x16_ptr = x16_fallback;
                        using_fallback_x16 = true;
                        log_lt_once("x16-fallback", "ctx.x16 allocation failed; reusing stream x16 scratch");
                    } else {
                        log_lt_once("x16-oom", "x16 scratch allocation failed; falling back to built-in GEMM");
                        return -1;
                    }
                }
            }
        }
    }
    // (the epilogue needs a 16-byte aligned bias; FLLM_CUBLASLT_NO_BIAS_EPILOGUE keeps the separate kernel)
    static const bool no_epilogue = getenv("FLLM_CUBLASLT_NO_BIAS_EPILOGUE") != nullptr;
    const bool want_bias = bias != nullptr && !no_epilogue && (reinterpret_cast<uintptr_t>(bias) & 15) == 0;
    const bool tune = x_scale != 1.f;  // only the products of the image models come with a scale
    // (bit 1 is the narrow product; a scaled product has a plan of its own, timed with its factor)
    const auto key = std::make_tuple(rows, cols, batch, kind, (want_bias ? 1 : 0) | (tune ? 4 : 0), c_ld);
    auto it = ctx.plans.find(key);
    if (it == ctx.plans.end() && capturing) return -1;
    const size_t n = (size_t)batch * cols;
    const unsigned grid = (unsigned)((n + 255) / 256 > 4096 ? 4096 : (n + 255) / 256);
    // the projections of one input follow each other (q, k, v; gate, up): the conversion of the first one serves the others while nothing ran in between
    static const bool no_reuse = getenv("FLLM_CUDA_NO_X16_REUSE") != nullptr;
    // (a product that writes into the input of the conversion makes it stale)
    const char *y_lo = reinterpret_cast<const char *>(Y), *y_hi = y_lo + (size_t)batch * c_ld * sizeof(float);
    const char *x_lo = reinterpret_cast<const char *>(X), *x_hi = x_lo + n * sizeof(float);
    const bool overlap = y_lo < x_hi && x_lo < y_hi;
    const bool tracked = fllm_x_gen != 0 && !using_fallback_x16;
    const bool reuse = !glu && !no_reuse && tracked && !overlap && ctx.tag_gen == fllm_x_gen && ctx.tag_x == X && ctx.tag_n == n &&
                       ctx.tag_kind == kind && ctx.tag_scale == x_scale;
    ctx.tag_gen = 0;
    if (reuse) {
        // (nothing to convert)
    } else if (glu) {
        const unsigned g4 = (unsigned)((n / 4 + 255) / 256 > 4096 ? 4096 : (n / 4 + 255) / 256);
        if (kind == KIND_F16) glu_to16_kernel<false><<<g4, 256, 0, s>>>(reinterpret_cast<const float4 *>(X), reinterpret_cast<const float4 *>(fllm_glu_up), static_cast<uint2 *>(x16_ptr), n / 4, fllm_glu_mode);
        else glu_to16_kernel<true><<<g4, 256, 0, s>>>(reinterpret_cast<const float4 *>(X), reinterpret_cast<const float4 *>(fllm_glu_up), static_cast<uint2 *>(x16_ptr), n / 4, fllm_glu_mode);
    } else if ((n & 3) == 0) {
        const size_t n4 = n / 4;
        const unsigned g4 = (unsigned)((n4 + 255) / 256 > 4096 ? 4096 : (n4 + 255) / 256);
        if (kind == KIND_F16) to_half_vec_kernel<<<g4, 256, 0, s>>>(reinterpret_cast<const float4 *>(X), static_cast<uint2 *>(x16_ptr), n4, x_scale);
        else to_bf16_vec_kernel<<<g4, 256, 0, s>>>(reinterpret_cast<const float4 *>(X), static_cast<uint2 *>(x16_ptr), n4, x_scale);
    } else if (kind == KIND_F16) {
        to_half_kernel<<<grid, 256, 0, s>>>(X, static_cast<__half *>(x16_ptr), n, x_scale);
    } else {
        to_bf16_kernel<<<grid, 256, 0, s>>>(X, static_cast<__nv_bfloat16 *>(x16_ptr), n, x_scale);
    }
    if (!glu && !overlap && tracked) {
        ctx.tag_x = X;
        ctx.tag_n = n;
        ctx.tag_kind = kind;
        ctx.tag_scale = x_scale;
        ctx.tag_gen = fllm_x_gen;
    }
    if (it == ctx.plans.end()) {
        Plan p;
        const cudaDataType in = kind == KIND_F16 ? CUDA_R_16F : CUDA_R_16BF;
        if (!make_plan(lt, ctx, p, rows, cols, batch, in, want_bias, false, s, W, x16_ptr, Y, bias, c_ld, tune, y_scale)) {
            // no algorithm with the epilogue: the plan without it and the separate bias kernel; no algorithm at all: remember that with an empty plan
            if (want_bias) {
                if (p.desc) lt.desc_destroy(p.desc);
                p = Plan();
                if (!make_plan(lt, ctx, p, rows, cols, batch, in, false, false, s, W, x16_ptr, Y, nullptr, c_ld, tune, y_scale)) p.desc = nullptr;
            } else {
                p.desc = nullptr;
            }
        }
        if (!p.desc) {
            log_lt_once("no-plan", "cuBLASLt returned no algorithm for FP16/BF16 GEMM shape; falling back to built-in GEMM");
        }
        it = ctx.plans.emplace(key, p).first;
    }
    const Plan &p = it->second;
    if (!p.desc) return -1;
    if (p.biased && lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias) != CUBLAS_STATUS_SUCCESS) {
        log_lt_once("bias-ptr", "cublasLtMatmulDescSetAttribute(BIAS_POINTER) failed; falling back to built-in GEMM");
        g_failed = true;
        return -1;
    }
    const float alpha = y_scale, beta = 0.f;
    const cublasStatus_t st = lt.matmul(ctx.handle, p.desc, &alpha, W, p.a, x16_ptr, p.b, &beta, Y, p.c, Y, p.c, &p.algo,
                                        p.workspace ? ctx.workspace : nullptr, p.workspace, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        char msg[128];
        snprintf(msg, sizeof msg, "cublasLtMatmul failed (status=%d, rows=%d, cols=%d, batch=%d); falling back to built-in GEMM", (int)st, rows, cols, batch);
        log_lt_once("matmul-fail", msg);
        cudaGetLastError();
        g_failed = true;
        return -1;
    }
    if (glu) fllm_glu_up = nullptr;
    if (bias && !p.biased) {
        const size_t total = (size_t)batch * rows;
        add_bias_kernel<<<(unsigned)((total + 255) / 256 > 4096 ? 4096 : (total + 255) / 256), 256, 0, s>>>(Y, bias, total, rows, c_ld);
    }
    return fllm_check_launch("cublasLt gemm");
}

int fllm_cublaslt_gemm_try_strided(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows, int cols, int batch, int c_ld) {
    return cublaslt_gemm_scaled_strided_impl(s, W, kind, X, Y, bias, rows, cols, batch, c_ld, 1.f, 1.f, nullptr, 0);
}

int fllm_cublaslt_gemm_scaled_strided_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows, int cols, int batch, int c_ld,
                                          float x_scale, float y_scale) {
    return cublaslt_gemm_scaled_strided_impl(s, W, kind, X, Y, bias, rows, cols, batch, c_ld, x_scale, y_scale, nullptr, 0);
}

// Whether GGUF weights are better kept in their own blocks for products of many rows (qdequant_cublaslt_try in linear.cu).
extern "C" int fllm_cuda_dequant_gemm_ready() {
    static const bool disabled = getenv("FLLM_CUDA_NO_QDEQUANT_LT") != nullptr;
    return !disabled && mode() != 0 && !g_failed.load() && !fllm_exact_math() && fllm_cc() >= 75 && api().ok;
}

int fllm_cublaslt_gemm_scaled_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows, int cols, int batch,
                                  float x_scale, float y_scale, void *x16_fallback, size_t x16_fallback_bytes) {
    return cublaslt_gemm_scaled_strided_impl(s, W, kind, X, Y, bias, rows, cols, batch, rows, x_scale, y_scale, x16_fallback, x16_fallback_bytes);
}

int fllm_cublaslt_gemm_try(cudaStream_t s, const void *W, int kind, const float *X, float *Y, const float *bias, int rows, int cols, int batch) {
    return cublaslt_gemm_scaled_strided_impl(s, W, kind, X, Y, bias, rows, cols, batch, rows, 1.f, 1.f, nullptr, 0);
}

// Column-major FP32 SGEMM: C[m, n] = A[m, k] * B[k, n] + beta * C[m, n] (no transposes).
// Used by conv2d_nchw (1x1 direct and 3x3 chunked im2col) for exact FP32 accuracy at full
// cuBLASLt speed. Returns 0 on success, -1 to fall back to the built-in tiled GEMM kernel.
int fllm_cublaslt_sgemm_nn_try(cudaStream_t s, const float *A, int lda, const float *B, int ldb,
                               float *C, int ldc, int m, int n, int k, float beta) {
    if (mode() == 0 || g_failed.load() || m <= 0 || n <= 0 || k <= 0) return -1;
    if (lda < m || ldb < k || ldc < m) return -1;
    const Api &lt = api();
    if (!lt.ok) {
        g_failed = true;
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    Context &ctx = context_for(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
    cudaGetLastError();
    if (!ctx.handle || !ctx.workspace) {
        if (capturing) return -1;
        if (!ctx.handle && lt.create(&ctx.handle) != CUBLAS_STATUS_SUCCESS) {
            g_failed = true;
            return -1;
        }
        if (!ctx.workspace && cudaMalloc(&ctx.workspace, kWorkspace) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
    }
    static thread_local std::map<std::tuple<int, int, int, int, int, int, int>, Plan> s_plans;
    const auto key = std::make_tuple(dev, m, n, k, lda, ldb, ldc);
    auto it = s_plans.find(key);
    if (it == s_plans.end()) {
        if (capturing) return -1;
        Plan p;
        bool ok = lt.desc_create(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
        const cublasOperation_t op_n = CUBLAS_OP_N;
        if (ok) {
            ok = lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof op_n) == CUBLAS_STATUS_SUCCESS &&
                 lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof op_n) == CUBLAS_STATUS_SUCCESS &&
                 lt.layout_create(&p.a, CUDA_R_32F, m, k, lda) == CUBLAS_STATUS_SUCCESS &&
                 lt.layout_create(&p.b, CUDA_R_32F, k, n, ldb) == CUBLAS_STATUS_SUCCESS &&
                 lt.layout_create(&p.c, CUDA_R_32F, m, n, ldc) == CUBLAS_STATUS_SUCCESS;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res;
        int found = 0;
        const uint64_t ws = kWorkspace;
        if (ok && lt.pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
            ok = lt.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == CUBLAS_STATUS_SUCCESS &&
                 lt.heuristic(ctx.handle, p.desc, p.a, p.b, p.c, p.c, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS &&
                 found > 0 && res.state == CUBLAS_STATUS_SUCCESS;
            lt.pref_destroy(pref);
        } else {
            ok = false;
        }
        if (ok) {
            p.algo = res.algo;
            p.workspace = res.workspaceSize;
        } else {
            if (p.a) lt.layout_destroy(p.a);
            if (p.b) lt.layout_destroy(p.b);
            if (p.c) lt.layout_destroy(p.c);
            if (p.desc) lt.desc_destroy(p.desc);
            p = Plan();
        }
        it = s_plans.emplace(key, p).first;
    }
    const Plan &p = it->second;
    if (!p.desc) return -1;
    const float alpha = 1.0f;
    const cublasStatus_t st = lt.matmul(ctx.handle, p.desc, &alpha, A, p.a, B, p.b, &beta, C, p.c, C, p.c, &p.algo,
                                        p.workspace ? ctx.workspace : nullptr, p.workspace, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        return -1;
    }
    return fllm_check_launch("cublasLt sgemm_nn");
}

// Column-major FP16->FP32 Tensor-Core GEMM: C[m, n] = alpha * (A_f16[m, k] * B_f16[k, n]) + beta * C[m, n].
// Shared by conv2d_nchw and wan_causal_conv3d in fast mode so convolutions run on FP16 tensor cores
// (65 TFLOP/s peak / ~43 TFLOP/s measured on T4) instead of FP32 CUDA cores (8.1 TFLOP/s peak / ~2.5-3.1 TFLOP/s).
int fllm_cublaslt_hgemm_nn_fp32_try(cudaStream_t s, const void *A_f16, int lda, const void *B_f16, int ldb,
                                    float *C, int ldc, int m, int n, int k, float alpha, float beta) {
    if (mode() == 0 || g_failed.load() || fllm_exact_math() || fllm_cc() < 75 || m <= 0 || n <= 0 || k <= 0) {
        return -1;
    }
    if (lda < m || ldb < k || ldc < m) return -1;
    const Api &lt = api();
    if (!lt.ok) {
        g_failed = true;
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    Context &ctx = context_for(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
    cudaGetLastError();
    if (!ctx.handle || !ctx.workspace) {
        if (capturing) return -1;
        if (!ctx.handle && lt.create(&ctx.handle) != CUBLAS_STATUS_SUCCESS) {
            g_failed = true;
            return -1;
        }
        if (!ctx.workspace && cudaMalloc(&ctx.workspace, kWorkspace) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
    }
    static thread_local std::map<std::tuple<int, int, int, int, int, int, int>, Plan> s_plans;
    const auto key = std::make_tuple(dev, m, n, k, lda, ldb, ldc);
    auto it = s_plans.find(key);
    if (it == s_plans.end()) {
        if (capturing) return -1;
        Plan p;
        bool ok = lt.desc_create(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
        const cublasOperation_t op_n = CUBLAS_OP_N;
        if (ok) {
            ok = lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof op_n) == CUBLAS_STATUS_SUCCESS &&
                 lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof op_n) == CUBLAS_STATUS_SUCCESS &&
                 lt.layout_create(&p.a, CUDA_R_16F, m, k, lda) == CUBLAS_STATUS_SUCCESS &&
                 lt.layout_create(&p.b, CUDA_R_16F, k, n, ldb) == CUBLAS_STATUS_SUCCESS &&
                 lt.layout_create(&p.c, CUDA_R_32F, m, n, ldc) == CUBLAS_STATUS_SUCCESS;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res[8];
        int found = 0, best = 0;
        const uint64_t ws = ctx.workspace_bytes ? ctx.workspace_bytes : kWorkspace;
        // A decoder repeats few shapes many times: time the candidates once with the real operands and factor. Only for beta = 0, the runs overwrite C
        // (the first product of a sum has it, the others find the plan).
        const int want = beta == 0.f ? 8 : 1;
        if (ok && lt.pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
            ok = lt.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == CUBLAS_STATUS_SUCCESS &&
                 lt.heuristic(ctx.handle, p.desc, p.a, p.b, p.c, p.c, pref, want, res, &found) == CUBLAS_STATUS_SUCCESS &&
                 found > 0 && res[0].state == CUBLAS_STATUS_SUCCESS;
            lt.pref_destroy(pref);
        } else {
            ok = false;
        }
        cudaEvent_t ea = nullptr, eb = nullptr;
        if (ok && found > 1 && cudaEventCreate(&ea) == cudaSuccess && cudaEventCreate(&eb) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int c = 0; c < found; c++) {
                if (res[c].state != CUBLAS_STATUS_SUCCESS) continue;
                bool ran = true;
                for (int it = 0; it < 3 && ran; it++) {
                    if (it == 1) ran = cudaEventRecord(ea, s) == cudaSuccess;  // (the first run is the warm-up)
                    ran = ran && lt.matmul(ctx.handle, p.desc, &alpha, A_f16, p.a, B_f16, p.b, &beta, C, p.c, C, p.c, &res[c].algo,
                                           res[c].workspaceSize ? ctx.workspace : nullptr, res[c].workspaceSize, s) == CUBLAS_STATUS_SUCCESS;
                }
                float ms = 1e30f;
                if (ran && cudaEventRecord(eb, s) == cudaSuccess && cudaEventSynchronize(eb) == cudaSuccess && cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess &&
                    ms < best_ms) {
                    best_ms = ms;
                    best = c;
                }
            }
            cudaGetLastError();
        }
        if (ea) cudaEventDestroy(ea);
        if (eb) cudaEventDestroy(eb);
        if (ok) {
            p.algo = res[best].algo;
            p.workspace = res[best].workspaceSize;
        } else {
            if (p.a) lt.layout_destroy(p.a);
            if (p.b) lt.layout_destroy(p.b);
            if (p.c) lt.layout_destroy(p.c);
            if (p.desc) lt.desc_destroy(p.desc);
            p = Plan();
        }
        it = s_plans.emplace(key, p).first;
    }
    const Plan &p = it->second;
    if (!p.desc) return -1;
    const cublasStatus_t st = lt.matmul(ctx.handle, p.desc, &alpha, A_f16, p.a, B_f16, p.b, &beta, C, p.c, C, p.c, &p.algo,
                                        p.workspace ? ctx.workspace : nullptr, p.workspace, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        return -1;
    }
    return fllm_check_launch("cublasLt hgemm_nn_fp32");
}
