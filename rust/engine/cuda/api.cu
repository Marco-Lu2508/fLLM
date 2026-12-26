// fLLM CUDA backend: C API used by the Rust side (rust/engine/src/backend/cuda.rs).
//
// All functions return 0 on success and a non-zero code on failure; `fllm_cuda_last_error`
// describes the last failure of the calling thread. The library links the CUDA runtime
// statically and loads the driver (libcuda) lazily, so a binary built with it still starts on a
// machine without NVIDIA drivers (device_count then reports an error and fLLM falls back).
#include <algorithm>
#include <climits>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <utility>
#include <map>
#include <vector>

#include "common.cuh"
#include "fllm_cuda.h"
#include "fllm_cuda_internal.h"
#if !defined(__HIPCC__)
#include "fp8_gemm.h"
void fllm_cublaslt_set_mode(int mode);
#endif

#include "mla_latent.h"

static thread_local char g_error[512] = "";
static std::atomic<uint64_t> g_x_gen{1};
static inline uint64_t next_x_gen() { return g_x_gen.fetch_add(1, std::memory_order_relaxed) + 1; }

// state of the NVFP4 / Marlin FP16 paths (declared in fllm_cuda_internal.h; defined outside of extern "C" like fllm_glu_up)
thread_local bool fllm_fp4_acc = false;
thread_local float fllm_fp4_acc_scale = 0.f;
thread_local bool fllm_fp4_f16out = false;
thread_local bool fllm_marlin_q4k_alone = false;
thread_local bool fllm_glu_half = false;
// FLLM_FUSE_NVFP4_ATTN_OUT / FLLM_FUSE_NVFP4_NORM (see fllm_cuda_internal.h): off unless set to something other than 0
thread_local FllmPendingAttn fllm_pending_attn;
thread_local const void *fllm_x_half = nullptr;
static bool env_switch(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0") != 0;
}
bool fllm_fuse_nvfp4_attn_out() {
    static const bool on = env_switch("FLLM_FUSE_NVFP4_ATTN_OUT");
    return on;
}
bool fllm_fuse_nvfp4_norm() {
    static const bool on = env_switch("FLLM_FUSE_NVFP4_NORM");
    return on;
}
// state of the Marlin 4-bit path (same rule: the header declares these with C++ linkage, so they must not be defined inside extern "C")
thread_local bool fllm_q4z_f16out = false;
thread_local bool fllm_q4z_skip_result = false;
thread_local bool fllm_q4z_acc = false;
thread_local float fllm_q4z_acc_scale = 0.f;
thread_local bool fllm_q4z_defer_acc = false;
thread_local bool fllm_q4z_deferred = false;
thread_local const void *fllm_q4z_y16 = nullptr;
// prompt attention: when fllm_attn_x16 is set the FlashInfer path also writes its result as FP16 there and reports it in fllm_attn_x16_written
thread_local void *fllm_attn_x16 = nullptr;
thread_local bool fllm_attn_x16_written = false;

int fllm_set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_error, sizeof g_error, fmt, ap);
    va_end(ap);
    return 1;
}
// FLLM_CUDA_PROFILE=all: wall time between consecutive launches, charged to the operation named by the check that ends it (the device is synchronised at every
// check, so the run is much slower; gaps above 100 ms are collected in a row of their own: idle time or a long host phase). A table is printed to stderr every 4000 checks.
static void profile_all(const char *what) {
    static const bool on = getenv("FLLM_CUDA_PROFILE") != nullptr && strcmp(getenv("FLLM_CUDA_PROFILE"), "all") == 0;
    if (!on) return;
    struct Row { double ms = 0; long calls = 0; };
    static std::mutex lock;
    static std::vector<std::pair<std::string, Row>> rows;
    static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    static long checks = 0;
    cudaDeviceSynchronize();
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> guard(lock);
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    const char *label = ms > 100.0 ? "(gap above 100 ms)" : what;  // idle time between requests, or a long host phase
    Row *row = nullptr;
    for (auto &r : rows)
        if (r.first == label) row = &r.second;
    if (!row) {
        rows.emplace_back(label, Row());
        row = &rows.back().second;
    }
    row->ms += ms;
    row->calls++;
    if (++checks % 4000 == 0) {
        double total = 0;
        for (const auto &r : rows) total += r.second.ms;
        fprintf(stderr, "[fllm-gpu-profile-all] operation, calls, ms per call, share of %.0f ms\n", total);
        for (const auto &r : rows)
            fprintf(stderr, "[fllm-gpu-profile-all] %-24s %7ld %9.3f ms %5.1f %%\n", r.first.c_str(), r.second.calls, r.second.ms / r.second.calls, 100.0 * r.second.ms / total);
    }
}
int fllm_check_launch(const char *what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return fllm_set_error("%s: %s", what, cudaGetErrorString(e));
    profile_all(what);
    return 0;
}
static int fail(const char *what, cudaError_t e) {
    // Clear a caught allocation failure so the sticky thread error cannot poison the next unrelated fllm_check_launch (e.g. embedding).
    if (e == cudaErrorMemoryAllocation) cudaGetLastError();
    return fllm_set_error("%s: %s", what, cudaGetErrorString(e));
}
#define CHECK(call, what)                    \
    do {                                     \
        const cudaError_t e_ = (call);       \
        if (e_ != cudaSuccess) return fail(what, e_); \
    } while (0)

// Compute capability (major * 10 + minor) of the current device; FLLM_CUDA_FORCE_CC overrides it (testing the fallbacks).
int fllm_cc() {
    static int cache[16] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cache[dev] == 0) {
        if (const char *forced = getenv("FLLM_CUDA_FORCE_CC")) {
            cache[dev] = atoi(forced);
        } else {
#if defined(__HIPCC__)
            cache[dev] = 10;  // not an NVIDIA architecture: the tensor-core kernels (cc >= 75) stay off
#else
            cudaDeviceProp p;
            cache[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess ? p.major * 10 + p.minor : 1;
#endif
        }
    }
    return cache[dev];
}

// Largest dynamic shared memory per block the current device allows (opt-in maximum); FLLM_CUDA_FORCE_SMEM overrides it
// (testing a smaller device).
static std::atomic<int> g_forced_smem{0};
int fllm_smem_limit() {
    static int cache[16] = {0};
    int dev = 0;
    // (the self test sets it at run time to check the paths of a device with less shared memory than this one, such as Turing's 64 KB)
    if (const int forced = g_forced_smem.load(std::memory_order_relaxed)) return forced;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 48 * 1024;
    if (cache[dev] == 0) {
        if (const char *forced = getenv("FLLM_CUDA_FORCE_SMEM")) {
            cache[dev] = atoi(forced);
        } else {
            int v = 0;
            cache[dev] = cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0 ? v : 48 * 1024;
        }
    }
    return cache[dev];
}

// Prefill switches (see FllmOpt): the environment gives the start value, fllm_cuda_set_opt overrides it (selftest-gpu compares variants).
static std::atomic<int> g_opt[FLLM_OPT_COUNT];
static std::atomic<bool> g_opt_init{false};
static void opt_init() {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (g_opt_init.load()) return;
    auto flag = [](const char *name) {
        const char *v = getenv(name);
        return v == nullptr || (strcmp(v, "0") != 0 && strcmp(v, "off") != 0 && strcmp(v, "false") != 0);
    };
    g_opt[FLLM_OPT_STEP_CACHE] = flag("FLLM_PREFILL_STEP_CACHE");
    g_opt[FLLM_OPT_FUSE_ADD_NORM] = flag("FLLM_FUSE_PREFILL_ADD_NORM");
    g_opt[FLLM_OPT_FUSE_NORM_F16] = flag("FLLM_FUSE_PREFILL_NORM_F16");
    g_opt[FLLM_OPT_FUSE_ATTN_F16] = flag("FLLM_FUSE_PREFILL_ATTN_F16");
    const char *cfg = getenv("FLLM_MARLIN_PREFILL_CFG");
    g_opt[FLLM_OPT_MARLIN_CFG] = cfg != nullptr && strcmp(cfg, "fllm") == 0;
    {
        const char *scan = getenv("FLLM_CHUNKED_SCAN");
        int mode = 1;  // auto
        if (scan && (!strcmp(scan, "0") || !strcmp(scan, "off") || !strcmp(scan, "false"))) mode = 0;
        else if (scan && (!strcmp(scan, "1") || !strcmp(scan, "on") || !strcmp(scan, "true") || !strcmp(scan, "always"))) mode = 2;
        g_opt[FLLM_OPT_CHUNKED_SCAN] = mode;
    }
    g_opt_init.store(true);
}
int fllm_opt(int id) {
    if (id < 0 || id >= FLLM_OPT_COUNT) return 0;
    if (!g_opt_init.load(std::memory_order_acquire)) opt_init();
    return g_opt[id].load(std::memory_order_relaxed);
}

// the generation of the activations and the scratch of the split GEMV (declared in fllm_cuda_internal.h; defined outside of extern "C" like the state above)
thread_local uint64_t fllm_x_gen = 0;
thread_local float *fllm_skinny_part = nullptr;
thread_local size_t fllm_skinny_part_bytes = 0;

extern "C" {

const char *fllm_cuda_last_error(void) { return g_error; }

int fllm_cuda_get_opt(int id) { return fllm_opt(id); }
int fllm_cuda_set_opt(int id, int value) {
    if (id < 0 || id >= FLLM_OPT_COUNT) return fllm_set_error("unknown prefill switch %d", id);
    if (!g_opt_init.load()) opt_init();
    g_opt[id] = value;
    return 0;
}

int fllm_cuda_device_count(void) {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) {
        cudaGetLastError();
        fllm_set_error("cudaGetDeviceCount: %s", cudaGetErrorString(e));
        return -1;
    }
    return n;
}

int fllm_cuda_device_info(int dev, char *name, size_t name_len, int *cc_major, int *cc_minor, size_t *free_bytes,
                          size_t *total_bytes, int *sm_count) {
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, dev), "cudaGetDeviceProperties");
#if defined(__HIPCC__)
    snprintf(name, name_len, "%s (%s)", p.name, p.gcnArchName);
    *cc_major = 0;  // the Rust side prints "CUDA/ROCm" for 0
    *cc_minor = p.integrated ? 1 : 0;  // 1: an APU, its memory is the system's
#else
    snprintf(name, name_len, "%s", p.name);
    *cc_major = p.major;
    *cc_minor = p.minor;
#endif
    *sm_count = p.multiProcessorCount;
    int prev = 0;
    cudaGetDevice(&prev);
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    CHECK(cudaMemGetInfo(free_bytes, total_bytes), "cudaMemGetInfo");
    cudaSetDevice(prev);
#if defined(__HIPCC__)
    // An APU reports the whole shared memory as free, but the ROCm runtime hands out only about three quarters of it to one process (a Radeon 840M with
    // 7.7 GB reported failed with "HSA exception: MemoryRegion::BlockAllocator::alloc failed" at about 6 GB, and ran with 5.4 GB).
    // (FLLM_HIP_FULL_APU_MEMORY=1 keeps the figures of the runtime, for a driver that hands out what it reports, such as a large dedicated block on Windows)
    const char *full = getenv("FLLM_HIP_FULL_APU_MEMORY");
    if (p.integrated && !(full && *full && full[0] != '0')) {
        *free_bytes = *free_bytes / 4 * 3;
        *total_bytes = *total_bytes / 4 * 3;
    }
#endif
    return 0;
}

int fllm_cuda_malloc(int dev, void **ptr, size_t bytes) {
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    CHECK(cudaMalloc(ptr, bytes ? bytes : 1), "cudaMalloc");
    return 0;
}
int fllm_cuda_free(void *ptr) { CHECK(cudaFree(ptr), "cudaFree"); return 0; }
int fllm_cuda_h2d_sync(int dev, void *dst, const void *src, size_t bytes) {
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    // A synchronous copy from pageable memory may return once the data is staged, with the DMA to the device still queued in the legacy default
    // stream, and the compute streams are non-blocking, so nothing orders their kernels after it: wait for the legacy stream so that a weight (or its
    // NVFP4 trailer, the last bytes of the buffer) is complete when the first GEMM reads it.
    CHECK(cudaStreamSynchronize(0), "cudaStreamSynchronize(legacy)");
    return 0;
}
// Large uploads go through two pinned buffers: the host fills one while the other is on its way (backend/cuda.rs, `upload_filled`). A copy from pageable
// memory runs through a small buffer of the driver with one thread and reaches a fraction of the bus. The caller holds the lock of the device.
struct UploadStaging {
    void *buf[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    cudaStream_t s = nullptr;
    int state = 0;  // 0: not tried, 1: ready, -1: no pinned memory
};
static UploadStaging g_staging[16];
int fllm_cuda_staging_open(int dev, size_t bytes, void **a, void **b) {
    if (dev < 0 || dev >= 16) return 1;
    UploadStaging &st = g_staging[dev];
    if (st.state == 0) {
        bool ok = cudaSetDevice(dev) == cudaSuccess && cudaStreamCreateWithFlags(&st.s, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; i < 2 && ok; i++)
            ok = cudaHostAlloc(&st.buf[i], bytes, cudaHostAllocDefault) == cudaSuccess && cudaEventCreateWithFlags(&st.done[i], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            for (int i = 0; i < 2; i++) {
                if (st.buf[i]) cudaFreeHost(st.buf[i]);
                if (st.done[i]) cudaEventDestroy(st.done[i]);
            }
            if (st.s) cudaStreamDestroy(st.s);
            st = UploadStaging();
            cudaGetLastError();  // (the caller copies from pageable memory)
        }
        st.state = ok ? 1 : -1;
    }
    *a = st.buf[0];
    *b = st.buf[1];
    return st.state == 1 ? 0 : 1;
}
// Starts the copy of buffer `which`; `fllm_cuda_staging_wait` returns when it has arrived.
int fllm_cuda_staging_send(int dev, int which, void *dst, size_t bytes) {
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    UploadStaging &st = g_staging[dev];
    CHECK(cudaMemcpyAsync(dst, st.buf[which], bytes, cudaMemcpyHostToDevice, st.s), "cudaMemcpyAsync(staging)");
    const cudaError_t e = cudaEventRecord(st.done[which], st.s);
    if (e != cudaSuccess) {
        cudaStreamSynchronize(st.s);  // (the buffer must not be filled again while the copy reads it)
        return fail("cudaEventRecord(staging)", e);
    }
    return 0;
}
int fllm_cuda_staging_wait(int dev, int which) {
    CHECK(cudaEventSynchronize(g_staging[dev].done[which]), "cudaEventSynchronize(staging)");
    return 0;
}
int fllm_cuda_memset(int dev, void *ptr, int value, size_t bytes) {
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    CHECK(cudaMemset(ptr, value, bytes), "cudaMemset");
    CHECK(cudaStreamSynchronize(0), "cudaStreamSynchronize(legacy)");  // as above: the compute streams are not ordered after the legacy stream
    return 0;
}

// Per-step host data of a captured decode step (positions, cache slots, block tables, lengths): a device buffer the kernels read, and a
// pinned mirror that a copy node of the graph uploads at every launch.
struct GraphSlot {
    // The staged array lives on the device (`dev`, what the recorded kernels read) and is filled from the pinned buffer `cur` right before every launch (a
    // copy outside the graph: as a node it made the kernel behind it wait); two buffers, so that the host can prepare the next step while the copies of
    // the one launched before are still queued.
    void *dev = nullptr, *pinned[2] = {nullptr, nullptr};
    int cur = 0;
    size_t cap = 0, bytes = 0;
    bool staged = false;
};
struct FllmGraph {
    void *exec = nullptr;  // cudaGraphExec_t
    GraphSlot slot[5];
    int max_len = 0;       // attention sizes its splits for this context length instead of the one in the batch
    unsigned epoch = 0;
};

static void graph_free(FllmGraph *g);

struct FllmStream {
    int dev;
    cudaStream_t s;
    void *arena;      // ring of per-call metadata (positions, slots, block tables ...)
    size_t cap, off;
    float *ws;        // scratch for split-KV attention partials
    size_t ws_bytes;
    float *scan_ws = nullptr;  // scratch of the chunk-parallel scan of the recurrent layers (scan.cu), grown on demand
    void *enc_ws = nullptr;    // packed keys and values of the bidirectional attention (attn_encoder.cu), grown on demand
    size_t enc_ws_bytes = 0;
    double *l1_out = nullptr;  // partial sums of fllm_cuda_relative_l1, allocated by its first call
    size_t scan_floats = 0;
    void *x16;        // FP16 copy of the activations for the tensor-core GEMM
    size_t x16_bytes;
    // recently staged metadata: layers of one step upload identical positions, slots, tables and lengths
    struct Staged {
        std::vector<unsigned char> data;
        void *dev = nullptr;
    } staged[8];
    int staged_next = 0;
    // activations of the last NVFP4 linear are already quantized in `x16` (q, k and v share their input)
    const float *fp4_x = nullptr;
    int fp4_batch = 0, fp4_cols = 0;
    bool fp4_ready = false;
    // activations of the last linear are already converted in `x16`
    const float *x16_x = nullptr;
    int x16_batch = 0, x16_cols = 0;
    bool x16_ready = false;
    uint64_t x_gen = next_x_gen();  // counts the operations that may change the activations a linear reads (every place that clears x16_ready): see fllm_x_gen
    const float *x8_x = nullptr;
    int x8_batch = 0, x8_cols = 0;
    bool x8_ready = false;  // the scratch holds the int8 activations of x8_x (mmvq.cu)
    // a glu is only launched when something else needs its result: a following GEMM folds it into its activation
    // conversion (see fllm_cuda_glu)
    const float *glu_gate = nullptr, *glu_up = nullptr;
    float *glu_out = nullptr;
    size_t glu_count = 0;
    int glu_mode = 0;
    bool glu_pending = false;
    bool glu_half = false;  // the pending glu reads FP16 gate and up (cast to float pointers): only an NVFP4 CUTLASS GEMM folds it in
    // a prompt RMSNorm that has not run yet: the NVFP4 CUTLASS GEMM that reads its result runs it fused with the activation quantization (FLLM_FUSE_NVFP4_NORM)
    struct {
        bool pending = false;
        const float *x = nullptr, *w = nullptr;
        float *out = nullptr;
        int rows = 0, cols = 0;
        float eps = 0.f;
    } norm;
    // Marlin (Q4Z weights): FP16 activations and result, split-K partials and the lock workspace (zero between calls)
    void *q4z_io = nullptr, *q4z_ctmp = nullptr, *q4z_ws = nullptr;
    size_t q4z_io_bytes = 0, q4z_ctmp_bytes = 0, q4z_ws_bytes = 0;
    int sms = 0;
    int *argmax_out = nullptr;  // device ids of the last argmax (rows x int)
    size_t argmax_cap = 0;
    float *argmax_prob_out = nullptr;  // probabilities (cap x float), then ids (cap x int) of the last argmax_prob
    size_t argmax_prob_cap = 0;
    void *sample_scratch = nullptr;  // parameters, lists and results of the last sample call, and the work copy of the logits
    size_t sample_cap = 0;
    // Results of argmax / sample launches that the host collects later (fllm_cuda_argmax_async, fllm_cuda_sample_async): two slots in pinned memory, each with
    // the event that marks the copy back as done, so that the next step can be launched while the host still waits for the previous one.
    struct AsyncOut {
        int *ids = nullptr;
        float *lp = nullptr;
        int *top_ids = nullptr;
        float *top_lp = nullptr;
        size_t cap_rows = 0, cap_top = 0;
        cudaEvent_t ev = nullptr;
        bool pending = false;
    } aout[2];
    // Asynchronous downloads into pinned slots (fllm_cuda_download_async): each slot owns
    // one pinned buffer and one event, so a copy can be in flight while the host keeps
    // computing and is collected later with fllm_cuda_download_wait.
    struct AsyncDl {
        void *host = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
        bool pending = false;
    } adl[2];
    const int *last_ids_dev = nullptr;  // device ids of the last argmax / sample launch: the input of fllm_cuda_embed_gather
    // CUDA graphs of whole decode steps (see fllm_cuda_graph_begin): the one being captured, and a counter that is bumped whenever a
    // scratch buffer a captured kernel may point to is freed (a graph captured before that is stale)
    std::vector<struct FllmGraph *> graphs;
    struct FllmGraph *capture = nullptr;
    unsigned epoch = 1;
    // the FP16 activations in q4z_io are those of q4z_x (q, k and v, and gate and up, share their input)
    const float *q4z_x = nullptr;
    int q4z_batch = 0, q4z_cols = 0;
    const int *q4z_perm = nullptr;
    bool q4z_ready = false;
    // Host data of one forward pass (fllm_cuda_step_begin): block tables and lengths are staged once and the layout of the prompt rows is
    // computed once, instead of once per layer. A slot is valid while the staging ring has not been wrapped or reallocated (arena_gen).
    struct StepSlot {
        const void *host = nullptr;
        size_t bytes = 0;
        unsigned gen = 0;
        void *dev = nullptr;
    };
    struct Step {
        bool open = false;
        StepSlot tables, lengths, compact;
        const int64_t *run_tables = nullptr, *run_lengths = nullptr;
        int run_rows = 0, run_stride = 0;
        std::vector<std::pair<int, int>> runs;  // rows [first, end) that share one block table and grow by one position per row
        std::vector<int64_t> compact_tables;    // the block table of the first row of every run, back to back
    } step;
    unsigned arena_gen = 1;
    // The output projection of a Marlin GEMM leaves `x += scale * (y16 + bias)` pending when the RMS norm that follows can do it in its
    // own pass (FLLM_FUSE_PREFILL_ADD_NORM); anything else that comes first flushes it (flush_add).
    struct PendingAdd {
        bool on = false;
        const void *y16 = nullptr;
        const float *bias = nullptr;
        float *x = nullptr;
        int width = 0, batch = 0, in_cols = 0;
        float scale = 0.f;
    } add;
    // FLLM_ACT_DTYPE (act_api.inc): scratch for the conversions around operations without a narrow kernel and for the narrow Marlin result, and the device
    // counters of FLLM_ACT_CHECK
    void *act_tmp[3] = {nullptr, nullptr, nullptr};
    size_t act_tmp_bytes[3] = {0, 0, 0};
    int *act_check = nullptr;
    // arenas replaced by a larger one: pointers into them may still be held by the call that grew the ring (an attention call stages its
    // lengths, then its block tables), so they are freed with the stream
    std::vector<void *> retired_arenas;
};

static int flush_add(FllmStream *st) {
    if (!st->add.on) return 0;
    st->add.on = false;
    return fllm_q4z_acc_launch(st->s, st->add.y16, st->add.bias, st->add.x, st->add.width, st->add.batch, st->add.scale);
}
static int flush_glu(FllmStream *st) {
    if (int e = flush_add(st)) return e;
    if (st->norm.pending) {  // a deferred RMSNorm (fllm_cuda_rms_norm): nobody fused it, run it now
        st->norm.pending = false;
        if (int e = fllm_rms_norm_launch(st->s, st->norm.x, st->norm.w, st->norm.out, st->norm.rows, st->norm.cols, st->norm.eps)) return e;
    }
    if (fllm_pending_attn.o16) {  // FP16 attention output nobody quantized directly
        const FllmPendingAttn p = fllm_pending_attn;
        fllm_pending_attn = FllmPendingAttn();
        if (int e = fllm_flashinfer_expand_half(st->s, p.o16, p.out, p.count)) return e;
    }
    if (!st->glu_pending) return 0;
    st->glu_pending = false;
    if (st->glu_half) return fllm_glu_launch_f16(st->s, st->glu_gate, st->glu_up, st->glu_out, st->glu_count, st->glu_mode);
    return fllm_glu_launch(st->s, st->glu_gate, st->glu_up, st->glu_out, st->glu_count, st->glu_mode);
}

FllmStream *fllm_cuda_stream_create(int dev) {
    if (cudaSetDevice(dev) != cudaSuccess) { fllm_set_error("cudaSetDevice(%d) failed", dev); return nullptr; }
    auto *st = new FllmStream{dev, nullptr, nullptr, 8u << 20, 0, nullptr, 0, nullptr, 0, {}, 0};
    if (cudaStreamCreateWithFlags(&st->s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&st->arena, st->cap) != cudaSuccess) {
        fllm_set_error("cannot create CUDA stream: %s", cudaGetErrorString(cudaGetLastError()));
        delete st;
        return nullptr;
    }
    return st;
}
void fllm_cuda_stream_destroy(FllmStream *st) {
    if (!st) return;
    cudaSetDevice(st->dev);
    cudaStreamSynchronize(st->s);
    cudaFree(st->arena);
    for (void *p : st->retired_arenas) cudaFree(p);
    cudaFree(st->ws);
    cudaFree(st->scan_ws);
    cudaFree(st->enc_ws);
    cudaFree(st->x16);
        st->epoch++;
    cudaFree(st->q4z_io);
            st->epoch++;
    cudaFree(st->q4z_ctmp);
            st->epoch++;
    cudaFree(st->q4z_ws);
            st->epoch++;
    cudaFree(st->argmax_out);
    cudaFree(st->argmax_prob_out);
    cudaFree(st->l1_out);
    for (void *p : st->act_tmp) cudaFree(p);
    cudaFree(st->act_check);
    cudaFree(st->sample_scratch);
    for (auto &o : st->aout) {
        cudaFreeHost(o.ids);
        cudaFreeHost(o.lp);
        cudaFreeHost(o.top_ids);
        cudaFreeHost(o.top_lp);
        if (o.ev) cudaEventDestroy(o.ev);
    }
    for (auto &d : st->adl) {
        cudaFreeHost(d.host);
        if (d.ev) cudaEventDestroy(d.ev);
    }
    for (auto *g : st->graphs) {
        if (g) {
            graph_free(g);
            delete g;
        }
    }
    cudaStreamDestroy(st->s);
    delete st;
}
// A forward pass of the decoder: the host arrays that its attention layers receive (block tables, lengths) do not change until fllm_cuda_step_end,
// so they are staged and analysed once instead of once per layer (FLLM_PREFILL_STEP_CACHE).
int fllm_cuda_step_begin(FllmStream *st) {
    st->step = FllmStream::Step{};
    st->step.open = true;
    return 0;
}
int fllm_cuda_step_end(FllmStream *st) {
    st->step = FllmStream::Step{};
    return 0;
}
int fllm_cuda_stream_sync(FllmStream *st) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = flush_glu(st)) return e;
    CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
    return 0;
}
// The native stream handle of an fLLM stream (cudaStream_t / hipStream_t) after the deferred work (fused add, norm, GLU) has been enqueued, so that
// a collective of the communication layer (NCCL / RCCL, src/comm) can be ordered behind everything the stream has been given so far.
void *fllm_cuda_stream_native(FllmStream *st) {
    if (!st) return nullptr;
    if (cudaSetDevice(st->dev) != cudaSuccess) return nullptr;
    if (flush_glu(st)) return nullptr;
    return (void *)st->s;
}
int fllm_cuda_stream_wait_stream(FllmStream *waiter, FllmStream *target) {
    if (!waiter || !target) return 0;
    if (waiter == target) return 0;
    CHECK(cudaSetDevice(waiter->dev), "cudaSetDevice");
    if (int e = flush_glu(waiter)) return e;
    if (int e = flush_glu(target)) return e;
    cudaEvent_t ev;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        return fllm_set_error("cudaEventCreate failed");
    }
    cudaEventRecord(ev, target->s);
    cudaStreamWaitEvent(waiter->s, ev, 0);
    cudaEventDestroy(ev);
    return fllm_check_launch("stream_wait_stream");
}

// Stage host data for a kernel. The arena is a ring: stream order guarantees that earlier kernels
// have finished before a later copy overwrites their metadata.
static int stage(FllmStream *st, int kind, const void *host, size_t bytes, void **dev) {
    if (st->capture) {
        // while a graph is captured the data goes through the fixed buffers of the graph (kind: 0 positions, 1 slots, 2 tables, 3 lengths, 4 conv runs)
        if (kind < 0 || kind > 4) return fllm_set_error("graph capture: this operation stages data that is not part of a decode step");
        GraphSlot &sl = st->capture->slot[kind];
        if (!sl.dev || bytes > sl.cap) return fllm_set_error("graph capture: staged data of kind %d does not fit its buffer", kind);
        if (!sl.staged) {
            memcpy(sl.pinned[sl.cur], host, bytes);
            sl.bytes = bytes;
            sl.staged = true;
        } else if (bytes != sl.bytes) {
            return fllm_set_error("graph capture: staged data of kind %d changes size", kind);
        }
        *dev = sl.dev;
        return 0;
    }
    const size_t need = (bytes + 255) & ~size_t(255);
    // a block larger than half the ring could be overwritten by the next stage of the same call (block tables of a
    // 512-row batch at 32k context are 8 MB; the lengths staged right after them would wrap onto them)
    if (need > st->cap / 2) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        // not freed yet: the caller may hold a pointer staged into it a moment ago (the lengths of the attention call whose block tables
        // are staged now); freeing it made the next kernel read released memory ("illegal memory access" with many rows at long contexts)
        if (st->arena) st->retired_arenas.push_back(st->arena);
        st->epoch++;
        st->cap = need * 4;
        st->arena = nullptr;
        CHECK(cudaMalloc(&st->arena, st->cap), "cudaMalloc(arena)");
        st->off = 0;
        st->arena_gen++;
        for (auto &e : st->staged) e.dev = nullptr;
    }
    if (st->off + need > st->cap) {
        st->off = 0;
        st->arena_gen++;
        for (auto &e : st->staged) e.dev = nullptr;
    }
    for (auto &e : st->staged)
        if (e.dev && e.data.size() == bytes && memcmp(e.data.data(), host, bytes) == 0) {
            *dev = e.dev;
            return 0;
        }
    *dev = static_cast<char *>(st->arena) + st->off;
    st->off += need;
    CHECK(cudaMemcpyAsync(*dev, host, bytes, cudaMemcpyHostToDevice, st->s), "cudaMemcpyAsync(stage)");
    auto &e = st->staged[st->staged_next];
    st->staged_next = (st->staged_next + 1) % 8;
    e.data.assign(static_cast<const unsigned char *>(host), static_cast<const unsigned char *>(host) + bytes);
    e.dev = *dev;
    return 0;
}

// `stage` for host arrays that stay unchanged during one forward pass (the block tables and lengths its attention layers receive): the
// first layer stages them, the others take the device copy without comparing the (rows x stride) table with the staged one again.
static bool step_cached(const FllmStream *st) { return st->step.open && !st->capture && fllm_opt(FLLM_OPT_STEP_CACHE) != 0; }
static int stage_step(FllmStream *st, FllmStream::StepSlot &slot, int kind, const void *host, size_t bytes, void **dev) {
    if (step_cached(st)) {
        if (slot.dev && slot.host == host && slot.bytes == bytes && slot.gen == st->arena_gen) {
            *dev = slot.dev;
            return 0;
        }
        if (int e = stage(st, kind, host, bytes, dev)) return e;
        slot = FllmStream::StepSlot{host, bytes, st->arena_gen, *dev};
        return 0;
    }
    return stage(st, kind, host, bytes, dev);
}
// Rows [first, end) of a prompt that belong to one sequence: same block table, one more position per row. Computed once per forward pass.
static void step_runs(FllmStream *st, const int64_t *tables, const int64_t *lengths, int rows, int stride) {
    auto &s = st->step;
    if (s.run_tables == tables && s.run_lengths == lengths && s.run_rows == rows && s.run_stride == stride) return;
    s.runs.clear();
    s.compact_tables.clear();
    for (int r0 = 0; r0 < rows;) {
        int r1 = r0 + 1;
        while (r1 < rows && lengths[r1] == lengths[r1 - 1] + 1 &&
               memcmp(tables + (size_t)r1 * stride, tables + (size_t)r0 * stride, (size_t)stride * sizeof(int64_t)) == 0)
            r1++;
        s.runs.emplace_back(r0, r1);
        s.compact_tables.insert(s.compact_tables.end(), tables + (size_t)r0 * stride, tables + (size_t)(r0 + 1) * stride);
        r0 = r1;
    }
    s.run_tables = tables;
    s.run_lengths = lengths;
    s.run_rows = rows;
    s.run_stride = stride;
    s.compact = FllmStream::StepSlot{};
}
#define PREP(st) \
    do { \
        if (int e_ = flush_glu(st)) return e_; \
        (st)->fp4_ready = false; \
        (st)->q4z_ready = false; \
        (st)->x16_ready = false; \
        (st)->x_gen = next_x_gen(); \
        (st)->x8_ready = false; \
        CHECK(cudaSetDevice((st)->dev), "cudaSetDevice"); \
    } while (0)

int fllm_cuda_upload(FllmStream *st, void *dst, const void *src, size_t bytes) {
    PREP(st);
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st->s);
    if (e != cudaSuccess) {
        // "invalid argument" seen on an AMD APU (HIP): say what the two pointers are
        cudaPointerAttributes a{}, b{};
        const cudaError_t pd = cudaPointerGetAttributes(&a, dst);
        cudaGetLastError();
        const cudaError_t ps = cudaPointerGetAttributes(&b, src);
        cudaGetLastError();
        return fllm_set_error("upload: %s (dst %p: %s type %d device %d, src %p: %s type %d, %zu bytes, stream device %d)", cudaGetErrorString(e), dst,
                              pd == cudaSuccess ? "known" : cudaGetErrorString(pd), pd == cudaSuccess ? (int)a.type : -1, pd == cudaSuccess ? a.device : -1,
                              src, ps == cudaSuccess ? "known" : cudaGetErrorString(ps), ps == cudaSuccess ? (int)b.type : -1, bytes, st->dev);
    }
    return 0;
}
int fllm_cuda_download(FllmStream *st, void *dst, const void *src, size_t bytes) {
    PREP(st);
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, st->s);
    if (e != cudaSuccess) {
        // rare "invalid argument" seen on a Tesla T4 selftest (1 run in 3): say what the two pointers are
        cudaPointerAttributes a{};
        const cudaError_t pe = cudaPointerGetAttributes(&a, src);
        cudaGetLastError();
        return fllm_set_error("download: %s (src %p: %s type %d device %d, dst %p, %zu bytes, stream device %d)", cudaGetErrorString(e), src,
                              pe == cudaSuccess ? "known" : cudaGetErrorString(pe), pe == cudaSuccess ? (int)a.type : -1,
                              pe == cudaSuccess ? a.device : -1, dst, bytes, st->dev);
    }
    CHECK(cudaStreamSynchronize(st->s), "download sync");
    return 0;
}
int fllm_cuda_copy(FllmStream *st, void *dst, const void *src, size_t bytes) {
    PREP(st);
    CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st->s), "copy");
    return 0;
}

// Enqueue a download into the pinned buffer of slot `slot` (0 or 1) and return at once;
// the event records when the copy is done. fllm_cuda_download_wait collects it into the
// caller's buffer. A slot still pending is an error.
int fllm_cuda_download_async(FllmStream *st, int slot, const void *src, size_t bytes) {
    PREP(st);
    if (slot < 0 || slot > 1) return fllm_set_error("download_async: slot %d out of range (0 or 1)", slot);
    FllmStream::AsyncDl &d = st->adl[slot];
    if (d.pending) return fllm_set_error("download_async: slot %d is still pending", slot);
    if (bytes > d.cap) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFreeHost(d.host);
        d.host = nullptr;
        d.cap = 0;
        CHECK(cudaHostAlloc(&d.host, bytes > 0 ? bytes : 1, cudaHostAllocDefault), "cudaHostAlloc(download_async)");
        d.cap = bytes;
    }
    if (!d.ev) CHECK(cudaEventCreateWithFlags(&d.ev, cudaEventDisableTiming), "cudaEventCreate(download_async)");
    CHECK(cudaMemcpyAsync(d.host, src, bytes, cudaMemcpyDeviceToHost, st->s), "download_async");
    CHECK(cudaEventRecord(d.ev, st->s), "cudaEventRecord(download_async)");
    d.pending = true;
    return 0;
}

// Wait for the asynchronous download of `slot` and copy its bytes into `dst`. A finished
// (or never enqueued) slot is a no-op success.
int fllm_cuda_download_wait(FllmStream *st, int slot, void *dst, size_t bytes) {
    if (slot < 0 || slot > 1) return fllm_set_error("download_wait: slot %d out of range (0 or 1)", slot);
    FllmStream::AsyncDl &d = st->adl[slot];
    if (!d.pending) return 0;
    CHECK(cudaEventSynchronize(d.ev), "download_wait");
    d.pending = false;
    if (bytes > d.cap) return fllm_set_error("download_wait: %zu bytes into a %zu byte slot", bytes, d.cap);
    if (dst && dst != d.host) memcpy(dst, d.host, bytes);
    return 0;
}

// Can the GEMM of a (pending) glu's consumer read gate and up itself? Only the tensor-core paths that convert the
// activations as their first step qualify; everything else needs the glu result in memory.
static bool glu_fusable(FllmStream *st, int kind, const void *w, const float *x, const float *y, int cols, int batch, int rows = 0) {
    if (!st->glu_pending || x != st->glu_out || (const void *)y == (const void *)x || (size_t)batch * cols != st->glu_count)
        return false;
    if (st->glu_half && kind != 40 && kind != 8) return false;
    if ((reinterpret_cast<uintptr_t>(st->glu_gate) & 15) != 0 || (reinterpret_cast<uintptr_t>(st->glu_up) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 15) != 0)
        return false;
    const bool narrow_ok = kind == 2 || kind == 3 || kind == 6 || kind == 7 || kind == 8 || kind == 20 || kind == 39;
    if ((cols & (narrow_ok ? 31 : 255)) != 0) return false;
    if (kind == 40) return true;
    // dense 16-bit weights: cuBLASLt converts gate and up itself for 17 tokens and more (cublaslt_gemm.cu), the linear launcher computes the activation when it declines
    // (9 to 16 tokens: when the tensor-core GEMV declines the shape - the tall inputs of a down projection - cuBLASLt takes it and folds the activation)
    if (kind == 1 || kind == 30) {
        if (fllm_exact_math() || fllm_cc() < 80) return false;
        return batch >= 17 || (batch >= 9 && rows > 0 && fllm_dense_skinny_variant(rows, cols, batch) == 0);
    }
    static const bool no_qgemm = getenv("FLLM_CUDA_NO_QGEMM") != nullptr;
    // Turing (sm_75): the tile shapes of the quantized GEMMs do not all fit its shared memory, and a GEMM that gives up after the fused conversion hands the raw
    // gate to the next kernel (checked on a T4: Llama-3.2-3B Q4_K_M wrote nonsense, the same run was right with FLLM_CUDA_NO_GLU_FUSE=1)
    if (batch < 16 || no_qgemm || fllm_exact_math() || fllm_cc() < 80) return false;
    switch (kind) {
        case 2: case 3: case 6: case 7: case 8: case 12: case 13: case 14: case 20: return true;
        default: return false;
    }
}

// A pending gated activation feeding a K-quant GEMV: the int8 quantization of its input computes the activation itself (FLLM_FUSE_GLU_Q8)
static bool glu_q8_fusable(FllmStream *st, int kind, const void *w, const float *x, const float *y, int cols, int batch) {
#if defined(__HIPCC__)
    (void)st; (void)kind; (void)w; (void)x; (void)y; (void)cols; (void)batch;
    return false;
#else
    if (!st->glu_pending || x != st->glu_out || (const void *)y == (const void *)x || (size_t)batch * cols != st->glu_count)
        return false;
    if (!fllm_fuse_enabled(FLLM_FUSE_GLU_Q8)) return false;
    if ((reinterpret_cast<uintptr_t>(st->glu_gate) & 15) != 0 || (reinterpret_cast<uintptr_t>(st->glu_up) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 15) != 0)
        return false;
    return fllm_mmvq_prep_ok(kind, cols, batch);
#endif
}

int fllm_cuda_linear(FllmStream *st, const void *w, int kind, const float *x, float *y, const float *bias, int rows,
                     int cols, int batch) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = flush_add(st)) return e;
    st->q4z_ready = false;
    st->fp4_ready = false;
    const bool fuse = glu_fusable(st, kind, w, x, y, cols, batch, rows) || glu_q8_fusable(st, kind, w, x, y, cols, batch);
    if (!fuse) {
        if (int e = flush_glu(st)) return e;
    }
    // activations as FP16 (256-byte aligned) plus room for split-K partials of narrow batches
    // (kind 41, the Marlin Q4_K GEMM, also keeps split-K partials of 32 KiB per 256 output rows and the locks of its tiles here: 4 MiB held 128 of
    // them, and a tall projection such as the output head of a 262k vocabulary made it decline)
    // (without the plain blocks there is nothing to fall back to: the full room that the GEMM asks for, 128 KiB per 256 rows)
    const size_t marlin_room = kind == 41 ? (size_t)(rows / 256) * ((size_t)(fllm_marlin_q4k_alone ? 128 : 32) << 10) + ((size_t)(rows / 256) * 64 + 255) : 0;
    const size_t need = (((size_t)batch * pad256(cols) * 2 + 255) & ~size_t(255)) + (batch <= 64 ? (size_t)4 << 20 : (size_t)16 << 20) + marlin_room;
    if (need > st->x16_bytes && !fllm_exact_math()) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->x16);
        st->epoch++;
        st->x16 = nullptr;
        const size_t grown = (need * 2 + 255) & ~size_t(255);
        st->x16_bytes = grown < (size_t(32) << 20) ? (size_t(32) << 20) : grown;
        CHECK(cudaMalloc(&st->x16, st->x16_bytes), "cudaMalloc(activation scratch)");
        st->x16_ready = false;
        st->x_gen = next_x_gen();
        st->x8_ready = false;
    }
    static const bool no_reuse = getenv("FLLM_CUDA_NO_X16_REUSE") != nullptr;
    fllm_x16_reuse = !fuse && !no_reuse && st->x16_ready && st->x16_x == x && st->x16_batch == batch && st->x16_cols == cols;
    fllm_x8_reuse = !fuse && !no_reuse && st->x8_ready && st->x8_x == x && st->x8_batch == batch && st->x8_cols == cols;
    fllm_x16_filled = false;
    fllm_x8_filled = false;
    if (fuse) {
        fllm_glu_up = st->glu_up;
        fllm_glu_dst = const_cast<float *>(x);
        fllm_glu_mode = st->glu_mode;
        st->glu_pending = false;
    }
    fllm_x_gen = st->x_gen;
    fllm_skinny_part = st->ws;
    fllm_skinny_part_bytes = st->ws_bytes;
    const int rc = fllm_linear_launch(st->s, w, kind, fuse ? st->glu_gate : x, y, bias, rows, cols, batch, st->x16, st->x16_bytes);
    fllm_glu_up = nullptr;
    fllm_glu_dst = nullptr;
    fllm_x_gen = 0;
    fllm_skinny_part = nullptr;
    fllm_skinny_part_bytes = 0;
    fllm_x16_reuse = false;
    fllm_x8_reuse = false;
    st->x16_x = x;
    st->x16_batch = batch;
    st->x16_cols = cols;
    st->x16_ready = fllm_x16_filled && (const void *)y != (const void *)x;
    st->x8_x = x;
    st->x8_batch = batch;
    st->x8_cols = cols;
    st->x8_ready = fllm_x8_filled && (const void *)y != (const void *)x;
    return rc;
}

int fllm_cuda_linear_scaled(FllmStream *st, const void *w, int kind, const float *x, float *y, const float *bias, int rows,
                            int cols, int batch, float x_scale, float y_scale) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    const bool dense = kind == (int)KIND_F16 || kind == (int)KIND_BF16;
    if (batch < 9 || fllm_exact_math()) return -1;
    if (int e = flush_add(st)) return e;
    if (int e = flush_glu(st)) return e;
    st->q4z_ready = false;
    st->fp4_ready = false;
    fllm_x_gen = st->x_gen;
    const int rc = dense ? fllm_cublaslt_gemm_scaled_try(st->s, w, kind, x, y, bias, rows, cols, batch, x_scale, y_scale, st->x16, st->x16_bytes)
                         : fllm_linear_qdequant_scaled(st->s, w, kind, x, y, bias, rows, cols, batch, x_scale, y_scale);
    fllm_x_gen = 0;
    if (rc == 0) {
        st->x16_ready = false;
        st->x8_ready = false;
    }
    return rc;
}

// Two or three projections of the same activations (q, k, v; gate, up) in one launch of the tensor-core GEMV (linear.cu). 1: launched, 0: the shapes or the
// alignment are not the ones that kernel takes (nothing was launched, the caller runs the projections one by one), negative: error.
int fllm_cuda_linear_group(FllmStream *st, int dt, int kind, int n, const void *const *w, void *const *y, const void *const *bias, const int *rows, int cols,
                           int batch, const void *x) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if ((kind != (int)KIND_BF16 && kind != (int)KIND_F16) || n < 2 || n > 3 || batch < 1 || batch > 16 || fllm_exact_math()) return 0;
    const bool narrow = dt != 0;
    if (narrow && !((dt == 1 && kind == (int)KIND_F16) || (dt == 2 && kind == (int)KIND_BF16))) return 0;
    if (int e = flush_add(st)) return e;
    if (int e = flush_glu(st)) return e;
    if (!fllm_dense_skinny_group_try(st->s, (uint32_t)kind, n, w, y, bias, rows, cols, batch, x, narrow, narrow)) return 0;
    if (int e = fllm_check_launch("linear group")) return e;
    st->q4z_ready = false;
    st->fp4_ready = false;
    st->x16_ready = false;
    st->x8_ready = false;
    return 1;
}

// Packed EXL2 / EXL3 weights (exl.cu): CUDA-core kernels that decode the codes while multiplying. Any pending fused work is flushed first, the
// activation caches are invalidated (the scratch of EXL3 is the FP16 activation buffer).
int fllm_cuda_linear_exl(FllmStream *st, const void *w, int kind, const float *x, float *y, const float *bias, int rows, int cols, int batch) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = flush_glu(st)) return e;
    st->q4z_ready = false;
    st->fp4_ready = false;
    st->x16_ready = false;
    st->x_gen = next_x_gen();
    st->x8_ready = false;
    const size_t need = kind == (int)0x80000031 ? fllm_exl3_scratch_bytes(rows, cols, batch) : 0;
    if (need > st->x16_bytes) {
        if (st->capture) {
            return fllm_set_error("EXL3 linear: scratch buffer must not reallocate during graph capture (needs %zu, has %zu)", need, st->x16_bytes);
        }
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->x16);
        st->epoch++;
        st->x16 = nullptr;
        st->x16_bytes = (need * 2 + 255) & ~size_t(255);
        CHECK(cudaMalloc(&st->x16, st->x16_bytes), "cudaMalloc(activation scratch)");
    }
    return fllm_exl_launch(st->s, kind, w, x, y, bias, rows, cols, batch, st->x16, st->x16_bytes);
}
// Switch the accumulate mode of the Marlin 4-bit GEMM on or off (vLLM fuses the residual add into the norm that follows; here it is
// the conversion of the FP16 result that does it).
int fllm_cuda_q4z_accumulate(int on, float scale) {
    fllm_q4z_acc = on != 0;
    fllm_q4z_acc_scale = scale;
    return 0;
}
// 4-bit group-quantized weights (Q4Z) through the Marlin GEMM; `w` is the device layout built by fllm_q4z_repack and the host
int fllm_cuda_linear_q4z(FllmStream *st, const void *w, int group, const float *x, float *y, const float *bias, int rows, int cols,
                         int batch, const int *perm) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = flush_add(st)) return e;
    // a pending gated activation feeding this GEMM is folded into the conversion of the activations to FP16
    static const bool no_glu_fuse = getenv("FLLM_CUDA_NO_GLU_FUSE") != nullptr;
    // (an FP16 gate and up are folded in only without an activation permutation: that conversion kernel reads FP32)
    const bool fuse = !no_glu_fuse && st->glu_pending && (!st->glu_half || perm == nullptr) && x == st->glu_out && (const void *)y != (const void *)x &&
                      (size_t)batch * cols == st->glu_count && (reinterpret_cast<uintptr_t>(st->glu_gate) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(st->glu_up) & 15) == 0;
    if (!fuse) {
        if (int e = flush_glu(st)) return e;
    }
    st->fp4_ready = false;
    st->x16_ready = false;
    st->x_gen = next_x_gen();
    st->x8_ready = false;
    if (!fllm_q4z_supported(rows, cols, group))
        return fllm_set_error("Marlin 4-bit GEMM unsupported for %d x %d (group %d)", rows, cols, group);
    if (st->sms == 0) {
        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, st->dev), "cudaGetDeviceProperties");
        st->sms = prop.multiProcessorCount;
    }
    const size_t io = fllm_q4z_io_bytes(rows, cols, batch), ctmp = fllm_q4z_ctmp_bytes(batch, st->sms), ws = fllm_q4z_workspace_bytes(rows);
    if (io > st->q4z_io_bytes || ctmp > st->q4z_ctmp_bytes || ws > st->q4z_ws_bytes) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        if (io > st->q4z_io_bytes) {
            cudaFree(st->q4z_io);
            st->epoch++;
            st->q4z_io = nullptr;
            st->q4z_io_bytes = io * 2;
            st->q4z_ready = false;
            CHECK(cudaMalloc(&st->q4z_io, st->q4z_io_bytes), "cudaMalloc(Marlin activations)");
        }
        if (ctmp > st->q4z_ctmp_bytes) {
            cudaFree(st->q4z_ctmp);
            st->epoch++;
            st->q4z_ctmp = nullptr;
            st->q4z_ctmp_bytes = ctmp;
            CHECK(cudaMalloc(&st->q4z_ctmp, ctmp), "cudaMalloc(Marlin partials)");
        }
        if (ws > st->q4z_ws_bytes) {
            cudaFree(st->q4z_ws);
            st->epoch++;
            st->q4z_ws = nullptr;
            st->q4z_ws_bytes = ws * 2;
            CHECK(cudaMalloc(&st->q4z_ws, st->q4z_ws_bytes), "cudaMalloc(Marlin locks)");
            CHECK(cudaMemsetAsync(st->q4z_ws, 0, st->q4z_ws_bytes, st->s), "cudaMemset(Marlin locks)");
        }
    }
    static const bool no_reuse = getenv("FLLM_CUDA_NO_X16_REUSE") != nullptr;
    const bool reuse = !fuse && !no_reuse && st->q4z_ready && st->q4z_x == x && st->q4z_batch == batch && st->q4z_cols == cols && st->q4z_perm == perm;
    fllm_glu_half = fuse && st->glu_half;
    // the residual add of an output projection waits for the RMS norm that follows (see PendingAdd)
    const bool defer = fllm_q4z_acc && !fllm_q4z_f16out && batch >= FLLM_PREFILL_MIN_ROWS && !st->capture && !st->add.on && fllm_opt(FLLM_OPT_FUSE_ADD_NORM) != 0;
    fllm_q4z_defer_acc = defer;
    fllm_q4z_deferred = false;
    const int rc = fllm_q4z_launch(st->s, st->dev, st->sms, w, group, x, y, bias, rows, cols, batch, st->q4z_io, st->q4z_ctmp, st->q4z_ws,
                                   fuse ? st->glu_gate : nullptr, fuse ? st->glu_up : nullptr, st->glu_mode, reuse, perm);
    fllm_glu_half = false;
    fllm_q4z_defer_acc = false;
    if (rc == 0 && fllm_q4z_deferred) {
        st->add = FllmStream::PendingAdd{true, fllm_q4z_y16, bias, y, rows, batch, cols, fllm_q4z_acc_scale};
        fllm_q4z_deferred = false;
    }
    if (fuse) st->glu_pending = false;
    st->q4z_x = x;
    st->q4z_batch = batch;
    st->q4z_cols = cols;
    st->q4z_perm = perm;
    st->q4z_ready = rc == 0 && (const void *)y != (const void *)x;
    if (rc == -1 || rc == -2)
        return fllm_set_error("Marlin 4-bit GEMM rejected %d x %d, batch %d, group %d (alignment or configuration)", rows, cols, batch, group);
    return rc;
}

// 8-bit GPTQ weights (Q8Z) use fllm_cuda_linear_q4z and its relatives with `group | 256`: the same activation conversion, fusions and scratch, the 8-bit Marlin kernel
int fllm_cuda_q8z_supported(int rows, int cols, int group) { return fllm_q8z_supported(rows, cols, group) ? 1 : 0; }
// Marlin tiles from the AutoAWQ-ordered int4 matrix `awq_words` [k, n / 8] (both device pointers), synchronous
int fllm_cuda_q4z_repack(int dev, const void *awq_words, void *out, int k, int n) { return fllm_q4z_repack(dev, awq_words, out, k, n); }
int fllm_cuda_gptq_repack(int dev, const void *words, void *out, int k, int n) { return fllm_q4z_gptq_repack(dev, words, out, k, n); }
int fllm_cuda_q4z_supported(int rows, int cols, int group) { return fllm_q4z_supported(rows, cols, group) ? 1 : 0; }
int fllm_cuda_fp8_marlin_supported(int rows, int cols) { return fllm_fp8_marlin_supported(rows, cols) ? 1 : 0; }
int fllm_cuda_fp8_marlin_repack(int dev, const void *words, void *out, int k, int n) { return fllm_fp8_marlin_repack(dev, words, out, k, n); }
int fllm_cuda_linear_fp8_marlin(FllmStream *st, const void *w, const float *x, float *y, const float *bias, int rows, int cols, int batch) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = flush_add(st)) return e;
    static const bool no_glu_fuse = getenv("FLLM_CUDA_NO_GLU_FUSE") != nullptr;
    const bool fuse = !no_glu_fuse && st->glu_pending && !st->glu_half && x == st->glu_out && (const void *)y != (const void *)x &&
                      (size_t)batch * cols == st->glu_count && (reinterpret_cast<uintptr_t>(st->glu_gate) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(st->glu_up) & 15) == 0;
    if (!fuse) {
        if (int e = flush_glu(st)) return e;
    }
    st->fp4_ready = false;
    st->x16_ready = false;
    st->x_gen = next_x_gen();
    st->x8_ready = false;
    if (!fllm_fp8_marlin_supported(rows, cols))
        return fllm_set_error("Marlin FP8 GEMM unsupported for %d x %d", rows, cols);
    if (st->sms == 0) {
        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, st->dev), "cudaGetDeviceProperties");
        st->sms = prop.multiProcessorCount;
    }
    const size_t io = fllm_q4z_io_bytes(rows, cols, batch), ctmp = fllm_q4z_ctmp_bytes(batch, st->sms), ws = fllm_q4z_workspace_bytes(rows);
    if (io > st->q4z_io_bytes || ctmp > st->q4z_ctmp_bytes || ws > st->q4z_ws_bytes) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        if (io > st->q4z_io_bytes) {
            cudaFree(st->q4z_io);
            st->epoch++;
            st->q4z_io = nullptr;
            st->q4z_io_bytes = io * 2;
            st->q4z_ready = false;
            CHECK(cudaMalloc(&st->q4z_io, st->q4z_io_bytes), "cudaMalloc(Marlin activations)");
        }
        if (ctmp > st->q4z_ctmp_bytes) {
            cudaFree(st->q4z_ctmp);
            st->epoch++;
            st->q4z_ctmp = nullptr;
            st->q4z_ctmp_bytes = ctmp;
            CHECK(cudaMalloc(&st->q4z_ctmp, ctmp), "cudaMalloc(Marlin partials)");
        }
        if (ws > st->q4z_ws_bytes) {
            cudaFree(st->q4z_ws);
            st->epoch++;
            st->q4z_ws = nullptr;
            st->q4z_ws_bytes = ws * 2;
            CHECK(cudaMalloc(&st->q4z_ws, st->q4z_ws_bytes), "cudaMalloc(Marlin locks)");
            CHECK(cudaMemsetAsync(st->q4z_ws, 0, st->q4z_ws_bytes, st->s), "cudaMemset(Marlin locks)");
        }
    }
    static const bool no_reuse = getenv("FLLM_CUDA_NO_X16_REUSE") != nullptr;
    const bool reuse = !fuse && !no_reuse && st->q4z_ready && st->q4z_x == x && st->q4z_batch == batch && st->q4z_cols == cols && st->q4z_perm == nullptr;
    const int rc = fllm_fp8_marlin_launch(st->s, st->dev, st->sms, w, x, y, bias, rows, cols, batch, st->q4z_io, st->q4z_ctmp, st->q4z_ws,
                                          fuse ? st->glu_gate : nullptr, fuse ? st->glu_up : nullptr, st->glu_mode, reuse);
    if (fuse) st->glu_pending = false;
    st->q4z_x = x;
    st->q4z_batch = batch;
    st->q4z_cols = cols;
    st->q4z_perm = nullptr;
    st->q4z_ready = rc == 0 && (const void *)y != (const void *)x;
    if (rc == -1 || rc == -2)
        return fllm_set_error("Marlin FP8 GEMM rejected %d x %d, batch %d (alignment or configuration)", rows, cols, batch);
    return rc;
}
// ---- FP8 / int8 W8A8 GEMMs (fp8_gemm.cu, int8_gemm.cu) ----
// 1 when an FP8M weight of rows x cols on device `dev` is to be uploaded in the W8A8 layout (row-major E4M3 bytes, FP32 scales)
int fllm_cuda_fp8_gemm_enabled(int dev, int rows, int cols) {
#if defined(__HIPCC__)
    (void)dev; (void)rows; (void)cols;
    return 0;
#else
    if (cudaSetDevice(dev) != cudaSuccess) return 0;
    return fllm_fp8_w8a8_enabled(rows, cols) ? 1 : 0;
#endif
}
// mode: -1 environment (FLLM_FP8_GEMM), 0 off, 1 mma.sync, 2 CUTLASS; the self test flips it before it uploads a weight
int fllm_cuda_fp8_gemm_set_mode(int mode) {
#if !defined(__HIPCC__)
    fllm_fp8_gemm_set_mode(mode);
#else
    (void)mode;
#endif
    return 0;
}
int fllm_cuda_int8_gemm_set_mode(int mode) {
#if !defined(__HIPCC__)
    fllm_int8_gemm_set_mode(mode);
#else
    (void)mode;
#endif
    return 0;
}
int fllm_cuda_int8_gemm_mode() {
#if !defined(__HIPCC__)
    return fllm_int8_gemm_mode();
#else
    return 0;
#endif
}
int fllm_cuda_cublaslt_set_mode(int mode) {
#if !defined(__HIPCC__)
    fllm_cublaslt_set_mode(mode);
#else
    (void)mode;
#endif
    return 0;
}
// W8A8 product of FP8 weights in the W8A8 layout; wblock, amode: see fllm_fp8_w8a8_gemm
int fllm_cuda_linear_fp8_w8a8(FllmStream *st, const void *w, const float *wscale, int wblock, const float *x, float *y, const float *bias, int rows,
                              int cols, int batch, int amode, float static_scale) {
#if defined(__HIPCC__)
    (void)st; (void)w; (void)wscale; (void)wblock; (void)x; (void)y; (void)bias; (void)rows; (void)cols; (void)batch; (void)amode; (void)static_scale;
    return fllm_set_error("FP8 W8A8 GEMM is not available in the ROCm build");
#else
    PREP(st);
    const int rc = fllm_fp8_w8a8_gemm(st->s, w, wscale, wblock, x, y, bias, rows, cols, batch, amode, static_scale);
    if (rc < 0) return fllm_set_error("FP8 W8A8 GEMM rejected %d x %d, batch %d (device, alignment or scale mode)", rows, cols, batch);
    return rc;
#endif
}
// Block-wise FP8 weight (FP8B; fp8_block.cu): `w` is the device buffer of the weight, tiles of 2^lbr rows x 2^lbc columns
int fllm_cuda_linear_fp8_block(FllmStream *st, const void *w, const float *x, float *y, const float *bias, int rows, int cols, int batch, int lbr,
                               int lbc) {
#if defined(__HIPCC__)
    (void)st; (void)w; (void)x; (void)y; (void)bias; (void)rows; (void)cols; (void)batch; (void)lbr; (void)lbc;
    return fllm_set_error("block-wise FP8 weights are not available in the ROCm build");
#else
    PREP(st);
    return fllm_fp8_block_gemm(st->s, w, x, y, bias, rows, cols, batch, lbr, lbc);
#endif
}
// int8 weights [rows][cols] with one FP32 scale per row, per-token activations (the SmoothQuant / compressed-tensors layout)
int fllm_cuda_linear_int8_plain(FllmStream *st, const void *w, const float *wscale, const float *x, float *y, const float *bias, int rows, int cols,
                                int batch) {
#if defined(__HIPCC__)
    (void)st; (void)w; (void)wscale; (void)x; (void)y; (void)bias; (void)rows; (void)cols; (void)batch;
    return fllm_set_error("int8 W8A8 GEMM is not available in the ROCm build");
#else
    PREP(st);
    const int rc = fllm_int8_plain_gemm(st->s, w, wscale, x, y, bias, rows, cols, batch);
    if (rc < 0) return fllm_set_error("int8 W8A8 GEMM rejected %d x %d, batch %d (device or alignment)", rows, cols, batch);
    return rc;
#endif
}
int fllm_cuda_linear_nvfp4(FllmStream *st, const void *w, const float *x, float *y, const float *bias, float gscale,
                           int rows, int cols, int batch) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = flush_add(st)) return e;
    st->q4z_ready = false;
    // a deferred RMSNorm / FP16 attention output whose result this GEMM reads: fused into the activation quantization when the CUTLASS GEMM takes the product
    const int cutlass_mode = (fllm_fp4_acc ? 1 : 0) | (fllm_fp4_f16out ? 2 : 0);
    const bool glu_first = st->glu_pending;
    bool norm_fused = false;
    const void *attn_half = nullptr;
    if (!glu_first && st->norm.pending && st->norm.out == x && st->norm.rows == batch && st->norm.cols == cols && bias == nullptr) {
        st->norm.pending = false;
        norm_fused = fllm_nvfp4_norm_quant_try(st->s, st->norm.x, st->norm.w, st->norm.out, batch, cols, st->norm.eps, w, rows, cutlass_mode) != 0;
        if (!norm_fused) {
            if (int e = fllm_rms_norm_launch(st->s, st->norm.x, st->norm.w, st->norm.out, st->norm.rows, st->norm.cols, st->norm.eps)) return e;
        } else {
            st->fp4_ready = true;
            st->fp4_x = x;
            st->fp4_batch = batch;
            st->fp4_cols = cols;
        }
    } else if (!glu_first && fllm_pending_attn.o16 && fllm_pending_attn.out == x && fllm_pending_attn.count == (size_t)batch * cols && bias == nullptr &&
               fllm_nvfp4_cutlass_ok(x, y, bias, rows, cols, batch, cutlass_mode)) {
        attn_half = fllm_pending_attn.o16;
        fllm_pending_attn = FllmPendingAttn();
    }
    bool fuse = glu_fusable(st, 40, w, x, y, cols, batch);
    // an FP16 glu is only folded into the CUTLASS GEMM (the built-in kernels read FP32): any other case computes it first
    if (fuse && st->glu_half && !fllm_nvfp4_cutlass_ok(st->glu_gate, y, bias, rows, cols, batch, fllm_fp4_acc ? 1 : 0)) fuse = false;
    if (!fuse) {
        if (int e = flush_glu(st)) return e;
    }
    // quantized activations (nibbles + one scale byte per 16 values) and split-K partials of narrow batches
    const size_t need = (((size_t)batch * (cols >> 1) + 255) & ~size_t(255)) + (((size_t)batch * (cols >> 4) + 255) & ~size_t(255)) +
                        (batch <= 64 ? (size_t)4 << 20 : (size_t)16 << 20);
    if (need > st->x16_bytes) {
        if (st->capture) {
            return fllm_set_error("cuda_moe_linear: scratch buffer must not reallocate during graph capture (needs %zu, has %zu)", need, st->x16_bytes);
        }
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->x16);
        st->epoch++;
        st->x16 = nullptr;
        st->x16_bytes = (need * 2 + 255) & ~size_t(255);
        CHECK(cudaMalloc(&st->x16, st->x16_bytes), "cudaMalloc(activation scratch)");
        st->fp4_ready = false;
    }
    st->x16_ready = false;
    st->x_gen = next_x_gen();
    st->x8_ready = false;
    const bool reuse = !fuse && st->fp4_ready && st->fp4_x == x && st->fp4_batch == batch && st->fp4_cols == cols;
    if (fuse) {
        fllm_glu_up = st->glu_up;
        fllm_glu_mode = st->glu_mode;
        fllm_glu_half = st->glu_half;
        st->glu_pending = false;
    }
    fllm_x_half = attn_half;
    const bool ok = fllm_nvfp4_try(st->s, w, fuse ? st->glu_gate : x, y, bias, gscale, rows, cols, batch, st->x16, st->x16_bytes, reuse ? 0 : 1) != 0;
    fllm_x_half = nullptr;
    fllm_glu_up = nullptr;
    fllm_glu_half = false;
    if (!ok)
        return fllm_set_error("NVFP4 GEMM unsupported for %d x %d (needs sm_12x and k %% 256 == 0)", rows, cols);
    st->fp4_x = x;
    st->fp4_batch = batch;
    st->fp4_cols = cols;
    st->fp4_ready = (const void *)y != (const void *)x;
    return fllm_check_launch("nvfp4");
}
int fllm_cuda_embedding(FllmStream *st, const void *w, int kind, const int64_t *ids, int n, float *out, int cols) {
    if (n <= 0) return 0;
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, -1, ids, (size_t)n * sizeof(int64_t), &d)) return e;
    return fllm_embedding_launch(st->s, w, kind, static_cast<const int64_t *>(d), out, cols, n);
}
// ---- CUDA graphs: a decode step is captured once per batch size and replayed (vLLM captures its forward the same way, with fixed input
// buffers; here the buffers are the four staging slots above). The kernels of a step are about 700 small launches; one graph launch
// replaces them.
static void graph_free(FllmGraph *g) {
    if (g->exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g->exec));
    g->exec = nullptr;
    for (auto &sl : g->slot) {
        cudaFree(sl.dev);
        cudaFreeHost(sl.pinned[0]);
        cudaFreeHost(sl.pinned[1]);
        sl = GraphSlot();
    }
}
int fllm_cuda_graph_supported(FllmStream *st) {
    int v = 0;
#if defined(__HIPCC__)
    // hipGraph capture of the decode step has never run on an AMD GPU (test level L0): opt in with FLLM_HIP_GRAPH=1 (the Rust side then
    // follows the rules of the CUDA graphs, FLLM_CUDA_GRAPH=0 still switches them off)
    const char *opt = getenv("FLLM_HIP_GRAPH");
    return opt && opt[0] == '1' && hipRuntimeGetVersion(&v) == hipSuccess && v >= 60000000 ? 1 : 0;
#else
    return cudaDriverGetVersion(&v) == cudaSuccess && v >= 12000 ? 1 : 0;
#endif
}
// Start recording the work of the stream into graph `id`. `sizes` are the byte sizes of the five staged arrays; `max_len` is the
// context length the attention kernels are sized for.
int fllm_cuda_graph_begin(FllmStream *st, int id, size_t pos_bytes, size_t slot_bytes, size_t table_bytes, size_t len_bytes, size_t conv_bytes, int max_len) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (st->capture) return fllm_set_error("a graph capture is already running");
    if (id < 0) return fllm_set_error("invalid graph id");
    if (int e = flush_glu(st)) return e;
    CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
    if ((size_t)id >= st->graphs.size()) st->graphs.resize((size_t)id + 1, nullptr);
    if (!st->graphs[id]) st->graphs[id] = new FllmGraph();
    FllmGraph *g = st->graphs[id];
    graph_free(g);
    const size_t sizes[5] = {pos_bytes, slot_bytes, table_bytes, len_bytes, conv_bytes};
    for (int k = 0; k < 5; k++) {
        const size_t n = sizes[k] > 16 ? sizes[k] : 16;
        CHECK(cudaMalloc(&g->slot[k].dev, n), "cudaMalloc(graph slot)");
        CHECK(cudaHostAlloc(&g->slot[k].pinned[0], n, cudaHostAllocDefault), "cudaHostAlloc(graph slot)");
        CHECK(cudaHostAlloc(&g->slot[k].pinned[1], n, cudaHostAllocDefault), "cudaHostAlloc(graph slot)");
        g->slot[k].cap = n;
    }
    g->max_len = max_len;
    // nothing cached from earlier calls may be baked into the graph
    st->fp4_ready = st->x16_ready = st->x8_ready = st->q4z_ready = false;
    st->x_gen = next_x_gen();
    cudaError_t e = cudaStreamBeginCapture(st->s, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) {
        graph_free(g);
        return fllm_set_error("cudaStreamBeginCapture: %s", cudaGetErrorString(e));
    }
    st->capture = g;
    return 0;
}
// Finish (or, with `abort`, drop) the capture and make the graph launchable.
int fllm_cuda_graph_end(FllmStream *st, int id, int abort) {
    FllmGraph *g = st->capture;
    if (!g || id < 0 || (size_t)id >= st->graphs.size() || st->graphs[id] != g) return fllm_set_error("no graph capture is running for id %d", id);
    int rc = abort ? 0 : flush_glu(st);
    st->glu_pending = false;
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(st->s, &graph);
    st->capture = nullptr;
    st->fp4_ready = st->x16_ready = st->x8_ready = st->q4z_ready = false;
    st->x_gen = next_x_gen();
    if (abort || rc != 0 || e != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        graph_free(g);
        cudaGetLastError();
        if (abort) return 0;
        return rc != 0 ? rc : fllm_set_error("graph capture failed: %s", cudaGetErrorString(e));
    }
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess) {
        graph_free(g);
        return fllm_set_error("cudaGraphInstantiate: %s", cudaGetErrorString(e));
    }
    g->exec = exec;
    g->epoch = st->epoch;
    return 0;
}
// New contents of one staged array for the next launch (same size as during the capture).
int fllm_cuda_graph_set(FllmStream *st, int id, int kind, const void *data, size_t bytes) {
    if (id < 0 || (size_t)id >= st->graphs.size() || !st->graphs[id] || !st->graphs[id]->exec || kind < 0 || kind > 4)
        return fllm_set_error("graph %d is not ready", id);
    GraphSlot &sl = st->graphs[id]->slot[kind];
    if (bytes != sl.bytes) return fllm_set_error("graph %d: array %d has %zu bytes, %zu were captured", id, kind, bytes, sl.bytes);
    memcpy(sl.pinned[sl.cur], data, bytes);
    return 0;
}
// Returns 0 on success and 2 when the graph is stale (a buffer it points to was reallocated): capture it again.
int fllm_cuda_graph_launch(FllmStream *st, int id) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (id < 0 || (size_t)id >= st->graphs.size() || !st->graphs[id] || !st->graphs[id]->exec) return fllm_set_error("graph %d is not ready", id);
    FllmGraph *g = st->graphs[id];
    if (g->epoch != st->epoch) return 2;
    if (int e = flush_glu(st)) return e;
    st->fp4_ready = st->x16_ready = st->x8_ready = st->q4z_ready = false;
    st->x_gen = next_x_gen();
    // the staged arrays (positions, slots, block tables, lengths) go up in front of the graph, from the buffer the host filled last
    for (auto &sl : g->slot) {
        if (sl.staged && sl.bytes > 0) CHECK(cudaMemcpyAsync(sl.dev, sl.pinned[sl.cur], sl.bytes, cudaMemcpyHostToDevice, st->s), "cudaMemcpyAsync(graph stage)");
        sl.cur ^= 1;
    }
    CHECK(cudaGraphLaunch(static_cast<cudaGraphExec_t>(g->exec), st->s), "cudaGraphLaunch");
    return 0;
}

// Switch the accumulate mode of the NVFP4 CUTLASS GEMM on or off: the next product is multiplied by `scale` and added to y (the residual
// stream) by the epilogue. The caller asks fllm_cuda_nvfp4_cutlass_ok first; a GEMM that cannot do it fails instead of overwriting y.
int fllm_cuda_nvfp4_accumulate(int on, float scale) {
    fllm_fp4_acc = on != 0;
    fllm_fp4_acc_scale = scale;
    return 0;
}
int fllm_cuda_marlin_q4k_alone(int on) {
    fllm_marlin_q4k_alone = on != 0;
    return 0;
}
int fllm_cuda_nvfp4_f16out(int on) {
    fllm_fp4_f16out = on != 0;
    return 0;
}
// mode: bit 0 = the product is added to y, bit 1 = the result is FP16 (see fllm_nvfp4_cutlass_ok)
int fllm_cuda_nvfp4_cutlass_ok(const float *x, const float *y, const float *bias, int rows, int cols, int batch, int mode) {
    return fllm_nvfp4_cutlass_ok(x, y, bias, rows, cols, batch, mode);
}
int fllm_cuda_q4z_f16out(int on) {
    fllm_q4z_f16out = on != 0;
    return 0;
}
// Bias, rotation and cache write of the FP16 q/k/v left by three Marlin GEMMs (see rope_kv_f16_kernel).
int fllm_cuda_rope_kv_f16(FllmStream *st, const uint16_t *q16, const uint16_t *k16, const uint16_t *v16, const float *qb, const float *kb,
                          const float *vb, float *q_out, uint16_t *pool_k_layer, uint16_t *pool_v_layer, const int32_t *positions,
                          const int32_t *slots, int rows, const float *cs, const float *sn, int heads, int kv_heads, int dk, int dv,
                          int half_, int neox) {
    PREP(st);
    void *dp = nullptr, *ds = nullptr;
    if (int e = stage(st, 0, positions, (size_t)rows * sizeof(int32_t), &dp)) return e;
    if (int e = stage(st, 1, slots, (size_t)rows * sizeof(int32_t), &ds)) return e;
    return fllm_rope_kv_f16_launch(st->s, q16, k16, v16, qb, kb, vb, q_out, pool_k_layer, pool_v_layer, static_cast<const int32_t *>(dp),
                                   static_cast<const int32_t *>(ds), cs, sn, rows, heads, kv_heads, dk, dv, half_, neox);
}
#if !defined(__HIPCC__)
// ---- fused decode kernels (fused.cu): 3 = declined (nothing was launched, the caller runs the unfused kernels), 0 = done
static const int FLLM_DECLINED = 3;

// Where the quantized activations of the GEMM that follows go (q0, q1) and which format: the quant argument if it applies, else 0.
static int fused_quant_target(FllmStream *st, int quant, int kind, int rows, int cols, void **q0, void **q1, const void *next_w = nullptr,
                              int next_rows = 0, const float **gs = nullptr) {
    if (quant == 0 || !fllm_fuse_enabled(FLLM_FUSE_NORM_QUANT)) return 0;
    if (quant == 1) {
        if (!st->q4z_io || (size_t)rows * cols * 2 > st->q4z_io_bytes) return 0;
        *q0 = st->q4z_io;
        return 1;
    }
    if (quant == 4 || quant == 5) {
        // dense 16-bit weights: the 16-bit copy that cuBLASLt multiplies (BF16 4, FP16 5); only where cuBLASLt takes every projection (17 rows and more)
        if (rows < 17 || (quant == 4 && kind != 30) || (quant == 5 && kind != 1)) return 0;
        void *buf = fllm_cublaslt_x16_buffer(st->s, (size_t)rows * cols * 2);
        if (!buf) return 0;
        *q0 = buf;
        return quant;
    }
    if (!st->x16) return 0;
    if (quant == 2) {
        if (!fllm_nvfp4_prep_ok(cols, rows)) return 0;
        // the activation factor of the weight that reads the result (FLLM_NVFP4_ACT_SCALE): the fused kernel must quantize exactly like nvfp4_quantize_kernel
        const float *gs_dev = nullptr;
        if (gs == nullptr || !fllm_nvfp4_prep_scale(next_w, next_rows, cols, &gs_dev)) return 0;
        *gs = gs_dev;
        const size_t xq = ((size_t)rows * (cols >> 1) + 255) & ~size_t(255), xs = ((size_t)rows * (cols >> 4) + 255) & ~size_t(255);
        if (xq + xs > st->x16_bytes) return 0;
        *q0 = st->x16;
        *q1 = static_cast<char *>(st->x16) + xq;
        return 2;
    }
    if (quant == 3) {
        // K-quants: the int8 kernels of fllm_mmvq_try; legacy formats: those of fllm_mmvq_leg_try (decode batches of up to 4 rows, width a multiple of 32)
        const bool legacy = kind == KIND_Q4_0 || kind == KIND_Q4_1 || kind == KIND_Q5_0 || kind == KIND_Q5_1 || kind == KIND_Q8_0 || kind == KIND_IQ4_NL || kind == KIND_MXFP4;
        if (legacy ? (rows < 1 || rows > 4 || (cols & 31) != 0 || fllm_exact_math() || getenv("FLLM_CUDA_NO_MMVQ") != nullptr) : !fllm_mmvq_prep_ok(kind, cols, rows)) return 0;
        const size_t xq = ((size_t)rows * cols + 255) & ~size_t(255);
        if (xq + (size_t)rows * (cols / 32) * sizeof(float2) > st->x16_bytes) return 0;
        *q0 = st->x16;
        *q1 = static_cast<char *>(st->x16) + xq;
        return 3;
    }
    return 0;
}
// the next GEMM finds its activations prepared when it reads `out`
static void fused_quant_done(FllmStream *st, int quant, const float *out, int rows, int cols) {
    if (quant == 4 || quant == 5) {
        fllm_cublaslt_x16_tag(out, (size_t)rows * cols, quant == 4 ? 30 : 1, st->x_gen);
    } else if (quant == 1) {
        st->q4z_x = out;
        st->q4z_batch = rows;
        st->q4z_cols = cols;
        st->q4z_perm = nullptr;
        st->q4z_ready = true;
    } else if (quant == 2) {
        st->fp4_x = out;
        st->fp4_batch = rows;
        st->fp4_cols = cols;
        st->fp4_ready = true;
        fllm_nvfp4_scratch_filled();
    } else if (quant == 3) {
        st->x8_x = out;
        st->x8_batch = rows;
        st->x8_cols = cols;
        st->x8_ready = true;
    }
}

// x += scale * branch; out = rms_norm(x) * w; the activations of the next GEMM quantized (see fused.cu)
int fllm_cuda_add_rms_norm(FllmStream *st, float *x, const float *branch, float scale, const float *w, float *out, int rows, int cols,
                           float eps, int quant, int kind, const void *next_w, int next_rows) {
    // decode batches only: from FLLM_PREFILL_MIN_ROWS rows on, the prompt path (rms_norm_prompt_kernel, FLLM_FUSE_PREFILL_*) owns this fusion
    // (the next GEMM of dense 16-bit weights (kind 1 or 30) converts its input itself and has no fusion of its own at 16 to 63 rows, so those batches take it too)
    // (a decode graph of 64 rows - 33 to 64 users - is a decode batch too; the prompt graphs start at 128 rows)
    // (dense 16-bit weights have no prompt-path norm of their own: any number of rows)
    const int max_rows = (quant == 0 || quant == 4 || quant == 5) && (kind == 1 || kind == 30) ? INT_MAX : FLLM_PREFILL_MIN_ROWS;
    if (!fllm_fuse_enabled(FLLM_FUSE_ADD_NORM) || rows <= 0 || rows >= max_rows || cols <= 0 || (cols & 3) != 0 || cols > 8192) return FLLM_DECLINED;
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(branch) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) % 16 != 0)
        return FLLM_DECLINED;
    PREP(st);
    void *q0 = nullptr, *q1 = nullptr;
    const float *gs = nullptr;
    const int q = fused_quant_target(st, quant, kind, rows, cols, &q0, &q1, next_w, next_rows, &gs);
    if (fllm_add_rms_norm_launch(st->s, x, branch, 1, nullptr, scale, w, out, rows, cols, eps, q, q0, q1, gs) != 0) return FLLM_DECLINED;
    if (int e = fllm_check_launch("add_rms_norm")) return e;
    fused_quant_done(st, q, out, rows, cols);
    return 0;
}

// Marlin 4-bit output projection and residual update, norm and activation conversion of the next GEMM in two kernels: the GEMM leaves
// its FP16 result in the io buffer, the norm kernel adds scale * (result + bias) to `res`, normalizes and converts. rows = output width
// (= the width of the norm), cols = input width.
int fllm_cuda_linear_q4z_add_norm(FllmStream *st, const void *w, int group, const float *act, float *res, const float *bias, int rows,
                                  int cols, int batch, const int *perm, float scale, const float *nw, float *out, float eps, int quant,
                                  int kind) {
    // decode batches only (see fllm_cuda_add_rms_norm): prompt batches leave the residual add pending for the prompt RMS norm (PendingAdd)
    if (!fllm_fuse_enabled(FLLM_FUSE_ADD_NORM) || rows <= 0 || cols <= 0 || batch <= 0 || batch >= FLLM_PREFILL_MIN_ROWS || (rows & 3) != 0 || rows > 8192)
        return FLLM_DECLINED;
    if ((reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(nw) | reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(bias)) % 16 != 0)
        return FLLM_DECLINED;
    fllm_q4z_skip_result = true;
    const int rc = fllm_cuda_linear_q4z(st, w, group, act, res, nullptr, rows, cols, batch, perm);
    fllm_q4z_skip_result = false;
    if (rc != 0) return rc;
    // the FP16 result sits behind the converted activations of the GEMM; the converted activations of the next GEMM (batch x rows halves
    // from the start of the buffer) must not reach it
    const size_t y16_off = ((size_t)batch * cols * 2 + 255) & ~size_t(255);
    const uint8_t *y16 = static_cast<const uint8_t *>(st->q4z_io) + y16_off;
    void *q0 = nullptr, *q1 = nullptr;
    int q = (size_t)batch * rows * 2 <= y16_off ? fused_quant_target(st, quant, kind, batch, rows, &q0, &q1) : 0;
    if (q != 1) q = 0;  // only the Marlin conversion shares this buffer; the other formats would need their own scratch
    if (fllm_add_rms_norm_launch(st->s, res, y16, 2, bias, scale, nw, out, batch, rows, eps, q, q0, q1) != 0)
        return fllm_set_error("fused Marlin output projection and norm: unsupported shape after the GEMM ran");
    if (int e = fllm_check_launch("q4z add_rms_norm")) return e;
    fused_quant_done(st, q, out, batch, rows);
    return 0;
}

// rotary embedding of q (in place) and the KV cache write of k and v in one kernel (f16 cache)
int fllm_cuda_rope_kv_f32(FllmStream *st, float *q, const float *k, const float *v, uint16_t *pool_k_layer, uint16_t *pool_v_layer,
                          const int32_t *positions, const int32_t *slots, int rows, const float *cs, const float *sn, int heads,
                          int kv_heads, int dk, int dv, int half_, int neox) {
    if (!fllm_fuse_enabled(FLLM_FUSE_ROPE_KV)) return FLLM_DECLINED;
    PREP(st);
    void *dp = nullptr, *ds = nullptr;
    if (int e = stage(st, 0, positions, (size_t)rows * sizeof(int32_t), &dp)) return e;
    if (int e = stage(st, 1, slots, (size_t)rows * sizeof(int32_t), &ds)) return e;
    return fllm_rope_kv_f32_launch(st->s, q, k, v, pool_k_layer, pool_v_layer, static_cast<const int32_t *>(dp), static_cast<const int32_t *>(ds),
                                   cs, sn, rows, heads, kv_heads, dk, dv, half_, neox);
}
#else
int fllm_cuda_add_rms_norm(FllmStream *, float *, const float *, float, const float *, float *, int, int, float, int, int, const void *, int) {
    return 3;
}
int fllm_cuda_linear_q4z_add_norm(FllmStream *, const void *, int, const float *, float *, const float *, int, int, int, const int *, float,
                                  const float *, float *, float, int, int) {
    return 3;
}
int fllm_cuda_rope_kv_f32(FllmStream *, float *, const float *, const float *, uint16_t *, uint16_t *, const int32_t *, const int32_t *, int,
                          const float *, const float *, int, int, int, int, int, int) {
    return 3;
}
#endif
int fllm_cuda_set_fuse(int which, int on) {
    fllm_fuse_force(which, on);
    return 0;
}
// Self test: pretend the device allows `bytes` of dynamic shared memory per block (0: the real limit).
int fllm_cuda_force_smem(int bytes) {
    g_forced_smem.store(bytes > 0 ? bytes : 0, std::memory_order_relaxed);
    return 0;
}
// The index of the largest logit of each row, copied to `host_out` (rows ints): greedy sampling without moving the logits.
int fllm_cuda_argmax(FllmStream *st, const float *logits, int rows, int vocab, int *host_out) {
    PREP(st);
    if (rows <= 0 || vocab <= 0) return fllm_set_error("argmax: empty input");
    if ((size_t)rows > st->argmax_cap) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->argmax_out);
        st->argmax_out = nullptr;
        st->argmax_cap = (size_t)rows * 2 > 1024 ? (size_t)rows * 2 : 1024;
        CHECK(cudaMalloc(&st->argmax_out, st->argmax_cap * sizeof(int)), "cudaMalloc(argmax)");
    }
    if (int e = fllm_argmax_launch(st->s, logits, rows, vocab, st->argmax_out)) return e;
    CHECK(cudaMemcpyAsync(host_out, st->argmax_out, (size_t)rows * sizeof(int), cudaMemcpyDeviceToHost, st->s), "argmax download");
    CHECK(cudaStreamSynchronize(st->s), "argmax sync");
    return 0;
}
// The index of the largest logit of each row with its plain-softmax probability, copied to
// `host_ids` (rows ints) and `host_probs` (rows floats): greedy diffusion passes without moving
// the logits. The device buffer has its own size and is kept between calls.
int fllm_cuda_argmax_prob(FllmStream *st, const float *logits, int rows, int vocab, int *host_ids, float *host_probs) {
    PREP(st);
    if (rows <= 0 || vocab <= 0) return fllm_set_error("argmax_prob: empty input");
    if ((size_t)rows > st->argmax_prob_cap) {
        const size_t cap = (size_t)rows * 2 > 1024 ? (size_t)rows * 2 : 1024;
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->argmax_prob_out);
        st->argmax_prob_out = nullptr;
        st->argmax_prob_cap = 0;
        CHECK(cudaMalloc(&st->argmax_prob_out, cap * (sizeof(float) + sizeof(int))), "cudaMalloc(argmax_prob)");
        st->argmax_prob_cap = cap;
    }
    int *ids = reinterpret_cast<int *>(st->argmax_prob_out + st->argmax_prob_cap);
    if (int e = fllm_argmax_prob_launch(st->s, logits, rows, vocab, ids, st->argmax_prob_out)) return e;
    CHECK(cudaMemcpyAsync(host_ids, ids, (size_t)rows * sizeof(int), cudaMemcpyDeviceToHost, st->s), "argmax_prob ids download");
    CHECK(cudaMemcpyAsync(host_probs, st->argmax_prob_out, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost, st->s), "argmax_prob probs download");
    CHECK(cudaStreamSynchronize(st->s), "argmax_prob sync");
    return 0;
}
// Sampling a batch of rows on the device (sampling.cu). `params` is `rows` FllmSampleRow structs on the host; the lists are host arrays
// that the call uploads. The logits stay unchanged: the kernel works on a copy, a few rows at a time (at most 64 MiB of work space).
// Results are copied back.
// The launches of a sample call (parameters and lists uploaded, kernels enqueued); the device arrays of the results are handed back. With `allow_grow`
// false a scratch buffer that is too small makes the call return 3 without doing anything (growing it waits for the stream and frees the old buffer, which
// a launch made ahead of time must not do: the ids it reads sit in that buffer).
static int sample_run(FllmStream *st, const float *logits, int rows, int vocab, const void *params, const int32_t *pen_ids, const int32_t *pen_counts,
                      int pen_total, const int32_t *bias_ids, const float *bias_vals, int bias_total, const uint32_t *mask, int mask_total, int mask_words,
                      int top_stride, bool allow_grow, bool append_last, int32_t **d_ids_out, float **d_lp_out, int32_t **d_top_ids_out,
                      float **d_top_lp_out) {
    PREP(st);
    if (rows <= 0 || vocab <= 0) return fllm_set_error("sample: empty input");
    if (st->capture) return fllm_set_error("sample: not allowed while a CUDA graph is recorded");
    auto up = [](size_t n) { return (n + 255) & ~(size_t)255; };
    const size_t params_b = up((size_t)rows * 80), pen_b = up((size_t)(pen_total > 0 ? pen_total : 1) * 4),
                 bias_b = up((size_t)(bias_total > 0 ? bias_total : 1) * 4), mask_b = up((size_t)(mask_total > 0 ? mask_total : 1) * 4),
                 ids_b = up((size_t)rows * 4), lp_b = up((size_t)rows * 4), top_b = up((size_t)rows * (top_stride > 0 ? top_stride : 1) * 4);
    size_t chunk = (size_t)64 << 20;
    chunk = chunk / ((size_t)vocab * 4);
    if (chunk < 1) chunk = 1;
    if (chunk > (size_t)rows) chunk = (size_t)rows;
    const size_t work_b = up(chunk * (size_t)vocab * 4);
    const size_t total = params_b + 2 * pen_b + 2 * bias_b + mask_b + 2 * ids_b + lp_b + 2 * top_b + work_b;
    // `append_last`: the ids the launch before this one produced join the penalty lists in the kernel (see sample_rows_kernel)
    const int32_t *prev_src = append_last ? st->last_ids_dev : nullptr;
    if (append_last && !prev_src) return fllm_set_error("sample: no sampled ids on the device to append to the penalty lists");
    if (total > st->sample_cap) {
        if (!allow_grow) return 3;
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->sample_scratch);
        st->sample_scratch = nullptr;
        st->sample_cap = total + total / 4;
        CHECK(cudaMalloc(&st->sample_scratch, st->sample_cap), "cudaMalloc(sample)");
    }
    char *d_params = static_cast<char *>(st->sample_scratch);
    int32_t *d_pen_ids = reinterpret_cast<int32_t *>(d_params + params_b);
    int32_t *d_pen_counts = reinterpret_cast<int32_t *>(reinterpret_cast<char *>(d_pen_ids) + pen_b);
    int32_t *d_bias_ids = reinterpret_cast<int32_t *>(reinterpret_cast<char *>(d_pen_counts) + pen_b);
    float *d_bias_vals = reinterpret_cast<float *>(reinterpret_cast<char *>(d_bias_ids) + bias_b);
    uint32_t *d_mask = reinterpret_cast<uint32_t *>(reinterpret_cast<char *>(d_bias_vals) + bias_b);
    int32_t *d_ids = reinterpret_cast<int32_t *>(reinterpret_cast<char *>(d_mask) + mask_b);
    float *d_lp = reinterpret_cast<float *>(reinterpret_cast<char *>(d_ids) + ids_b);
    int32_t *d_top_ids = reinterpret_cast<int32_t *>(reinterpret_cast<char *>(d_lp) + lp_b);
    float *d_top_lp = reinterpret_cast<float *>(reinterpret_cast<char *>(d_top_ids) + top_b);
    int32_t *d_prev = reinterpret_cast<int32_t *>(reinterpret_cast<char *>(d_top_lp) + top_b);
    float *d_work = reinterpret_cast<float *>(reinterpret_cast<char *>(d_prev) + ids_b);
    if (append_last) CHECK(cudaMemcpyAsync(d_prev, prev_src, (size_t)rows * 4, cudaMemcpyDeviceToDevice, st->s), "sample previous ids copy");
    CHECK(cudaMemcpyAsync(d_params, params, (size_t)rows * 80, cudaMemcpyHostToDevice, st->s), "sample params upload");
    if (pen_total > 0) {
        CHECK(cudaMemcpyAsync(d_pen_ids, pen_ids, (size_t)pen_total * 4, cudaMemcpyHostToDevice, st->s), "sample penalties upload");
        CHECK(cudaMemcpyAsync(d_pen_counts, pen_counts, (size_t)pen_total * 4, cudaMemcpyHostToDevice, st->s), "sample penalties upload");
    }
    if (bias_total > 0) {
        CHECK(cudaMemcpyAsync(d_bias_ids, bias_ids, (size_t)bias_total * 4, cudaMemcpyHostToDevice, st->s), "sample bias upload");
        CHECK(cudaMemcpyAsync(d_bias_vals, bias_vals, (size_t)bias_total * 4, cudaMemcpyHostToDevice, st->s), "sample bias upload");
    }
    if (mask_total > 0) CHECK(cudaMemcpyAsync(d_mask, mask, (size_t)mask_total * 4, cudaMemcpyHostToDevice, st->s), "sample mask upload");
    for (size_t first = 0; first < (size_t)rows; first += chunk) {
        const int n = (int)(((size_t)rows - first) < chunk ? ((size_t)rows - first) : chunk);
        if (int e = fllm_sample_launch(st->s, logits + first * (size_t)vocab, d_work, n, vocab, d_params + first * 80, d_pen_ids, d_pen_counts,
                                       d_bias_ids, d_bias_vals, d_mask, mask_words, d_ids + first, d_lp + first,
                                       d_top_ids + first * (size_t)(top_stride > 0 ? top_stride : 1),
                                       d_top_lp + first * (size_t)(top_stride > 0 ? top_stride : 1), top_stride > 0 ? top_stride : 1,
                                       append_last ? d_prev + first : nullptr))
            return e;
    }
    st->last_ids_dev = d_ids;
    *d_ids_out = d_ids;
    *d_lp_out = d_lp;
    *d_top_ids_out = d_top_ids;
    *d_top_lp_out = d_top_lp;
    return 0;
}

int fllm_cuda_sample(FllmStream *st, const float *logits, int rows, int vocab, const void *params, const int32_t *pen_ids,
                     const int32_t *pen_counts, int pen_total, const int32_t *bias_ids, const float *bias_vals, int bias_total,
                     const uint32_t *mask, int mask_total, int mask_words, int top_stride, int32_t *ids_out, float *logprob_out,
                     int32_t *top_ids_out, float *top_logprob_out) {
    int32_t *d_ids = nullptr, *d_top_ids = nullptr;
    float *d_lp = nullptr, *d_top_lp = nullptr;
    if (int e = sample_run(st, logits, rows, vocab, params, pen_ids, pen_counts, pen_total, bias_ids, bias_vals, bias_total, mask, mask_total, mask_words,
                           top_stride, true, false, &d_ids, &d_lp, &d_top_ids, &d_top_lp))
        return e;
    CHECK(cudaMemcpyAsync(ids_out, d_ids, (size_t)rows * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
    CHECK(cudaMemcpyAsync(logprob_out, d_lp, (size_t)rows * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
    if (top_stride > 0) {
        CHECK(cudaMemcpyAsync(top_ids_out, d_top_ids, (size_t)rows * top_stride * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
        CHECK(cudaMemcpyAsync(top_logprob_out, d_top_lp, (size_t)rows * top_stride * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
    }
    CHECK(cudaStreamSynchronize(st->s), "sample sync");
    return 0;
}

// Pinned result slot `slot` with room for `rows` ids and `rows x stride` alternatives.
static int async_slot(FllmStream *st, int slot, int rows, int stride) {
    if (slot < 0 || slot > 1) return fllm_set_error("async result slot %d", slot);
    FllmStream::AsyncOut &o = st->aout[slot];
    if (o.pending) return fllm_set_error("async result slot %d is still waiting for its collection", slot);
    if ((size_t)rows > o.cap_rows) {
        cudaFreeHost(o.ids);
        cudaFreeHost(o.lp);
        o.ids = nullptr;
        o.lp = nullptr;
        o.cap_rows = (size_t)rows * 2 > 256 ? (size_t)rows * 2 : 256;
        CHECK(cudaHostAlloc(reinterpret_cast<void **>(&o.ids), o.cap_rows * 4, cudaHostAllocDefault), "cudaHostAlloc(async ids)");
        CHECK(cudaHostAlloc(reinterpret_cast<void **>(&o.lp), o.cap_rows * 4, cudaHostAllocDefault), "cudaHostAlloc(async logprobs)");
    }
    const size_t top = (size_t)rows * (size_t)(stride > 0 ? stride : 0);
    if (top > o.cap_top) {
        cudaFreeHost(o.top_ids);
        cudaFreeHost(o.top_lp);
        o.top_ids = nullptr;
        o.top_lp = nullptr;
        o.cap_top = top * 2;
        CHECK(cudaHostAlloc(reinterpret_cast<void **>(&o.top_ids), o.cap_top * 4, cudaHostAllocDefault), "cudaHostAlloc(async top ids)");
        CHECK(cudaHostAlloc(reinterpret_cast<void **>(&o.top_lp), o.cap_top * 4, cudaHostAllocDefault), "cudaHostAlloc(async top logprobs)");
    }
    if (!o.ev) CHECK(cudaEventCreateWithFlags(&o.ev, cudaEventDisableTiming), "cudaEventCreate(async)");
    return 0;
}

// Argmax of `rows` rows like fllm_cuda_argmax, but the ids are copied to a pinned slot and the call returns at once: fllm_cuda_async_wait collects them.
// Returns 3 (nothing done) when `allow_grow` is false and the device buffer of the ids would have to grow.
int fllm_cuda_argmax_async(FllmStream *st, const float *logits, int rows, int vocab, int slot, int allow_grow) {
    PREP(st);
    if (rows <= 0 || vocab <= 0) return fllm_set_error("argmax: empty input");
    if (int e = async_slot(st, slot, rows, 0)) return e;
    if ((size_t)rows > st->argmax_cap) {
        if (!allow_grow) return 3;
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->argmax_out);
        st->argmax_out = nullptr;
        st->argmax_cap = (size_t)rows * 2 > 1024 ? (size_t)rows * 2 : 1024;
        CHECK(cudaMalloc(&st->argmax_out, st->argmax_cap * sizeof(int)), "cudaMalloc(argmax)");
    }
    if (int e = fllm_argmax_launch(st->s, logits, rows, vocab, st->argmax_out)) return e;
    FllmStream::AsyncOut &o = st->aout[slot];
    CHECK(cudaMemcpyAsync(o.ids, st->argmax_out, (size_t)rows * 4, cudaMemcpyDeviceToHost, st->s), "argmax download");
    CHECK(cudaEventRecord(o.ev, st->s), "cudaEventRecord(async)");
    o.pending = true;
    st->last_ids_dev = st->argmax_out;
    return 0;
}

// fllm_cuda_sample without the wait; see fllm_cuda_argmax_async.
int fllm_cuda_sample_async(FllmStream *st, const float *logits, int rows, int vocab, const void *params, const int32_t *pen_ids,
                           const int32_t *pen_counts, int pen_total, const int32_t *bias_ids, const float *bias_vals, int bias_total,
                           const uint32_t *mask, int mask_total, int mask_words, int top_stride, int slot, int allow_grow, int append_last) {
    if (rows <= 0 || vocab <= 0) return fllm_set_error("sample: empty input");
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (int e = async_slot(st, slot, rows, top_stride)) return e;
    int32_t *d_ids = nullptr, *d_top_ids = nullptr;
    float *d_lp = nullptr, *d_top_lp = nullptr;
    if (int e = sample_run(st, logits, rows, vocab, params, pen_ids, pen_counts, pen_total, bias_ids, bias_vals, bias_total, mask, mask_total, mask_words,
                           top_stride, allow_grow != 0, append_last != 0, &d_ids, &d_lp, &d_top_ids, &d_top_lp))
        return e;
    FllmStream::AsyncOut &o = st->aout[slot];
    CHECK(cudaMemcpyAsync(o.ids, d_ids, (size_t)rows * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
    CHECK(cudaMemcpyAsync(o.lp, d_lp, (size_t)rows * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
    if (top_stride > 0) {
        CHECK(cudaMemcpyAsync(o.top_ids, d_top_ids, (size_t)rows * top_stride * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
        CHECK(cudaMemcpyAsync(o.top_lp, d_top_lp, (size_t)rows * top_stride * 4, cudaMemcpyDeviceToHost, st->s), "sample download");
    }
    CHECK(cudaEventRecord(o.ev, st->s), "cudaEventRecord(async)");
    o.pending = true;
    return 0;
}

// Wait for the launch that filled `slot` and copy its results out (the outputs the launch did not produce are left alone). `ids_out` has room for
// `rows` values, the alternatives for `rows x stride`.
int fllm_cuda_async_wait(FllmStream *st, int slot, int rows, int stride, int32_t *ids_out, float *logprob_out, int32_t *top_ids_out, float *top_logprob_out) {
    if (slot < 0 || slot > 1 || !st->aout[slot].pending) return fllm_set_error("async result slot %d has no launch to collect", slot);
    FllmStream::AsyncOut &o = st->aout[slot];
    CHECK(cudaEventSynchronize(o.ev), "async wait");
    o.pending = false;
    if (rows > 0 && ids_out) memcpy(ids_out, o.ids, (size_t)rows * 4);
    if (rows > 0 && logprob_out && o.lp) memcpy(logprob_out, o.lp, (size_t)rows * 4);
    if (stride > 0 && rows > 0 && top_ids_out && o.top_ids) memcpy(top_ids_out, o.top_ids, (size_t)rows * stride * 4);
    if (stride > 0 && rows > 0 && top_logprob_out && o.top_lp) memcpy(top_logprob_out, o.top_lp, (size_t)rows * stride * 4);
    return 0;
}
// Wait for the launch that filled `slot` and drop its results.
int fllm_cuda_async_discard(FllmStream *st, int slot) {
    if (slot < 0 || slot > 1 || !st->aout[slot].pending) return 0;
    CHECK(cudaEventSynchronize(st->aout[slot].ev), "async wait");
    st->aout[slot].pending = false;
    return 0;
}
// The embedding rows of the ids that the last argmax / sample launch produced, into `x` (the input of a decode graph), enqueued behind that launch.
int fllm_cuda_embed_gather(FllmStream *st, const void *table, int kind, int table_rows, void *x, int out_mode, int real_rows, int rows, int hidden,
                           float scale) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (!st->last_ids_dev) return fllm_set_error("embed gather: no sampled ids on the device");
    if (kind != 0 && kind != 1 && kind != 30) return fllm_set_error("embed gather: table kind %d", kind);
    if (out_mode < 0 || out_mode > 2) return fllm_set_error("embed gather: output format %d", out_mode);
    return fllm_embed_gather_launch(st->s, table, kind, table_rows, st->last_ids_dev, x, out_mode, real_rows, rows, hidden, scale);
}
// The embedding rows of `rows` token ids in device memory (int32) into `x`, in the activation format: a prompt chunk without the host gathering, converting and
// uploading rows x hidden values (an id outside the table reads row 0).
int fllm_cuda_embed_gather_ids(FllmStream *st, const void *table, int kind, int table_rows, const void *ids, void *x, int out_mode, int rows, int hidden,
                               float scale) {
    CHECK(cudaSetDevice(st->dev), "cudaSetDevice");
    if (kind != 0 && kind != 1 && kind != 30) return fllm_set_error("embed gather: table kind %d", kind);
    if (out_mode < 0 || out_mode > 2) return fllm_set_error("embed gather: output format %d", out_mode);
    return fllm_embed_gather_launch(st->s, table, kind, table_rows, static_cast<const int32_t *>(ids), x, out_mode, rows, rows, hidden, scale);
}

int fllm_cuda_rms_norm(FllmStream *st, const float *x, const float *w, float *out, int rows, int cols, float eps) {
    // Prompt batches: the residual add that an output projection left pending (FLLM_FUSE_PREFILL_ADD_NORM) and the FP16 copy of the result
    // that the next Marlin GEMM would convert itself (FLLM_FUSE_PREFILL_NORM_F16) are done in the norm pass. Both are bit-identical to the
    // separate kernels (see rms_norm_prompt_kernel).
    if (rows >= FLLM_PREFILL_MIN_ROWS && !st->capture && cudaSetDevice(st->dev) == cudaSuccess && fllm_cc() >= 75 &&
        fllm_rms_norm_prompt_ok(x, w, out, cols)) {
        const FllmStream::PendingAdd pend = st->add;
        const bool add = pend.on && pend.x == x && pend.batch == rows && pend.width == cols && fllm_opt(FLLM_OPT_FUSE_ADD_NORM) != 0;
        const size_t bytes16 = (size_t)rows * cols * 2;
        // the FP16 rows go to the start of the Marlin activation scratch, which must not overlap the pending FP16 result
        bool f16 = fllm_opt(FLLM_OPT_FUSE_NORM_F16) != 0 && st->q4z_io != nullptr && bytes16 <= st->q4z_io_bytes;
        if (f16 && add) f16 = bytes16 <= (size_t)(static_cast<const char *>(pend.y16) - static_cast<const char *>(st->q4z_io));
        if (add || f16) {
            if (add) st->add.on = false;
            PREP(st);
            if (int e = fllm_rms_norm_prompt_launch(st->s, add ? pend.y16 : nullptr, pend.bias, pend.scale, const_cast<float *>(x), w, out,
                                                    f16 ? st->q4z_io : nullptr, rows, cols, eps))
                return e;
            if (f16) {
                st->q4z_x = out;
                st->q4z_batch = rows;
                st->q4z_cols = cols;
                st->q4z_perm = nullptr;
                st->q4z_ready = true;
            }
            return 0;
        }
    }
    PREP(st);
    // prompt-sized batches of NVFP4 models: wait for the GEMM that reads the result, which quantizes it in the same kernel (fllm_nvfp4_norm_quant_try)
    if (fllm_fuse_nvfp4_norm() && rows > 64 && cols % 256 == 0 && cols <= 8192 && !st->capture) {
        st->norm.pending = true;
        st->norm.x = x;
        st->norm.w = w;
        st->norm.out = out;
        st->norm.rows = rows;
        st->norm.cols = cols;
        st->norm.eps = eps;
        return 0;
    }
    return fllm_rms_norm_launch(st->s, x, w, out, rows, cols, eps);
}
int fllm_cuda_rms_norm_grouped(FllmStream *st, const float *x, const float *w, float *out, int rows, int cols, int groups, float eps) {
    PREP(st);
    return fllm_rms_norm_grouped_launch(st->s, x, w, out, rows, cols, groups, eps);
}
int fllm_cuda_layer_norm(FllmStream *st, const float *x, const float *w, const float *b, float *out, int rows, int cols,
                         float eps) {
    PREP(st);
    return fllm_layer_norm_launch(st->s, x, w, b, out, rows, cols, eps);
}
int fllm_cuda_glu(FllmStream *st, const float *gate, const float *up, float *out, size_t count, int mode) {
    PREP(st);
    static const bool no_fuse = getenv("FLLM_CUDA_NO_GLU_FUSE") != nullptr;
    if (no_fuse) return fllm_glu_launch(st->s, gate, up, out, count, mode);
    st->glu_gate = gate;
    st->glu_up = up;
    st->glu_out = out;
    st->glu_count = count;
    st->glu_mode = mode;
    st->glu_half = false;
    st->glu_pending = true;
    return 0;
}
// glu of FP16 gate and up (the results of NVFP4 GEMMs run with fllm_cuda_nvfp4_f16out): folded into the activation quantization of the CUTLASS GEMM
// that follows, or computed (FP32 result) when anything else needs it.
int fllm_cuda_glu_f16(FllmStream *st, const void *gate16, const void *up16, float *out, size_t count, int mode) {
    PREP(st);
    static const bool no_fuse = getenv("FLLM_CUDA_NO_GLU_FUSE") != nullptr;
    if (no_fuse) return fllm_glu_launch_f16(st->s, gate16, up16, out, count, mode);
    st->glu_gate = static_cast<const float *>(gate16);
    st->glu_up = static_cast<const float *>(up16);
    st->glu_out = out;
    st->glu_count = count;
    st->glu_mode = mode;
    st->glu_half = true;
    st->glu_pending = true;
    return 0;
}
int fllm_cuda_repack(FllmStream *st, void *dst, const void *src, int kind, size_t rows, size_t cols) {
    PREP(st);
    return fllm_repack_launch(st->s, dst, src, kind, rows, cols);
}
// idx (n int32) and, when `w` is not null, the n row weights travel in one staged block.
static int stage_rows(FllmStream *st, const int32_t *idx, const float *w, int n, const int32_t **dev_idx, const float **dev_w) {
    std::vector<int32_t> packed((size_t)n * (w ? 2 : 1));
    memcpy(packed.data(), idx, (size_t)n * sizeof(int32_t));
    if (w) memcpy(packed.data() + n, w, (size_t)n * sizeof(float));
    void *d = nullptr;
    if (int e = stage(st, -1, packed.data(), packed.size() * sizeof(int32_t), &d)) return e;
    *dev_idx = static_cast<const int32_t *>(d);
    *dev_w = w ? reinterpret_cast<const float *>(static_cast<const int32_t *>(d) + n) : nullptr;
    return 0;
}
int fllm_cuda_gather_rows(FllmStream *st, float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len) {
    PREP(st);
    const int32_t *di = nullptr;
    const float *dw = nullptr;
    if (int e = stage_rows(st, idx, w, n, &di, &dw)) return e;
    return fllm_gather_rows_launch(st->s, dst, src, di, dw, n, row_len);
}
int fllm_cuda_scatter_add_rows(FllmStream *st, float *dst, const float *src, const int32_t *idx, const float *w, int n, int row_len) {
    PREP(st);
    const int32_t *di = nullptr;
    const float *dw = nullptr;
    if (int e = stage_rows(st, idx, w, n, &di, &dw)) return e;
    return fllm_scatter_add_rows_launch(st->s, dst, src, di, dw, n, row_len);
}
int fllm_cuda_zero(FllmStream *st, void *ptr, size_t bytes) {
    PREP(st);
    CHECK(cudaMemsetAsync(ptr, 0, bytes, st->s), "cudaMemsetAsync");
    return 0;
}
// Page-lock host memory (a read-only file mapping) so host-to-device copies from it run asynchronously at full speed.
int fllm_cuda_host_register(int dev, void *ptr, size_t bytes) {
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    cudaError_t e = cudaHostRegister(ptr, bytes, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return fllm_set_error("cudaHostRegister: %s", cudaGetErrorString(e));
    }
    return 0;
}
int fllm_cuda_host_unregister(void *ptr) {
    cudaHostUnregister(ptr);
    cudaGetLastError();
    return 0;
}
int fllm_cuda_moe_route(FllmStream *st, const float *logits, int32_t *ids, float *w, int rows, int experts, int k,
                        int normalize, float scale) {
    PREP(st);
    return fllm_moe_route_launch(st->s, logits, ids, w, rows, experts, k, normalize, scale);
}
int fllm_cuda_moe_combine(FllmStream *st, float *out, const float *y, const float *w, int tokens, int k, int hidden) {
    PREP(st);
    return fllm_moe_combine_launch(st->s, out, y, w, tokens, k, hidden);
}
int fllm_cuda_moe_linear_scaled(FllmStream *st, const void *const *tab, const void *const *btab, const float *w_scales, int kind,
                                const int32_t *ids, const float *x, float *y, int rows, int cols, int slots, int xdiv, int act_dt) {
    PREP(st);
#if !defined(__HIPCC__)
    const uint32_t uk = (uint32_t)kind;
    if (uk == 0x80000110u || uk == 0x80000111u || uk == 0x80000112u) {
        if (w_scales) return fllm_set_error("moe_linear: Q4ZM Marlin does not support per-expert tensor scales");
        return fllm_moe_marlin_linear_launch(st->s, tab, btab, kind, ids, x, y, rows, cols, slots, xdiv, act_dt);
    }
    if (act_dt != 0) return fllm_set_error("moe_linear: narrow activations require Q4ZM Marlin experts");
    if (uk == KIND_Q4Z32 || uk == KIND_Q4Z64 || uk == KIND_Q4Z128) {
        return fllm_moe_linear_launch(st->s, tab, kind, ids, x, y, rows, cols, slots, xdiv, btab, nullptr, 0, w_scales);
    }
#else
    if (act_dt != 0) return fllm_set_error("moe_linear: narrow activations require Q4ZM Marlin experts");
#endif
    // the int8 activations live in the same scratch as the FP16 copies of the GEMMs
    const int inputs = (slots + xdiv - 1) / xdiv;
    const size_t need = (((size_t)inputs * cols + 255) & ~size_t(255)) + (size_t)inputs * (cols / 32) * 8 + ((size_t)4 << 20);
    if (need > st->x16_bytes) {
        if (st->capture) {
            return fllm_set_error("cuda_moe_linear: scratch buffer must not reallocate during graph capture (needs %zu, has %zu)", need, st->x16_bytes);
        }
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->x16);
        st->epoch++;
        st->x16 = nullptr;
        const size_t grown = (need * 2 + 255) & ~size_t(255);
        st->x16_bytes = grown < (size_t(32) << 20) ? (size_t(32) << 20) : grown;
        CHECK(cudaMalloc(&st->x16, st->x16_bytes), "cudaMalloc(activation scratch)");
    }
    return fllm_moe_linear_launch(st->s, tab, kind, ids, x, y, rows, cols, slots, xdiv, btab, st->x16, st->x16_bytes, w_scales);
}
int fllm_cuda_moe_linear(FllmStream *st, const void *const *tab, const void *const *btab, int kind, const int32_t *ids,
                         const float *x, float *y, int rows, int cols, int slots, int xdiv, int act_dt) {
    return fllm_cuda_moe_linear_scaled(st, tab, btab, nullptr, kind, ids, x, y, rows, cols, slots, xdiv, act_dt);
}
size_t fllm_cuda_moe_marlin_expert_bytes(int rows, int cols, int group) {
#if !defined(__HIPCC__)
    return fllm_moe_marlin_expert_bytes(rows, cols, group);
#else
    (void)rows; (void)cols; (void)group;
    return 0;
#endif
}
int fllm_cuda_moe_marlin_pack(int dev, const void *raw_arena, size_t raw_stride, void *dst_arena, size_t dst_stride, int experts,
                              int rows, int cols, int group) {
#if !defined(__HIPCC__)
    CHECK(cudaSetDevice(dev), "cudaSetDevice");
    int rc = fllm_moe_marlin_pack_launch(nullptr, raw_arena, raw_stride, dst_arena, dst_stride, experts, rows, cols, group);
    if (rc != 0) return rc;
    CHECK(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
    return 0;
#else
    (void)dev; (void)raw_arena; (void)raw_stride; (void)dst_arena; (void)dst_stride; (void)experts; (void)rows; (void)cols; (void)group;
    return fllm_set_error("moe_marlin_pack needs NVIDIA CUDA");
#endif
}
int fllm_cuda_moe_linear_glu_scaled(FllmStream *st, const void *const *wtab_gate, const void *const *wtab_up,
                                    const void *const *btab_gate, const void *const *btab_up, const float *w_scales, int kind,
                                    const int32_t *ids, const float *x, float *y, int rows, int cols, int slots, int xdiv, int glu_mode,
                                    float alpha, float limit, int act_dt) {
    PREP(st);
    const uint32_t uk = (uint32_t)kind;
    if (uk == KIND_Q4_K || (kind_is_iq_or_kextra(uk) && uk != KIND_IQ1_M)) {
        if (act_dt != 0) return fllm_set_error("moe_linear_glu: quantized DP4A requires F32 activations");
        const int inputs = (slots + xdiv - 1) / xdiv;
        const size_t need = (((size_t)inputs * cols + 255) & ~size_t(255)) + (size_t)inputs * (cols / 32) * 8 + ((size_t)4 << 20);
        if (need > st->x16_bytes) {
            if (st->capture) {
                return fllm_set_error("cuda_moe_linear_glu: scratch buffer must not reallocate during graph capture (needs %zu, has %zu)", need, st->x16_bytes);
            }
            CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
            cudaFree(st->x16);
            st->epoch++;
            st->x16 = nullptr;
            const size_t grown_g = (need * 2 + 255) & ~size_t(255);
            st->x16_bytes = grown_g < (size_t(32) << 20) ? (size_t(32) << 20) : grown_g;
            CHECK(cudaMalloc(&st->x16, st->x16_bytes), "cudaMalloc(activation scratch)");
        }
        st->x16_ready = false;
        st->x8_ready = false;
        st->x_gen = next_x_gen();
        return fllm_moe_linear_glu_launch(st->s, wtab_gate, wtab_up, btab_gate, btab_up, kind, ids, x, y, rows, cols, slots, xdiv, glu_mode, alpha, limit, st->x16, st->x16_bytes, w_scales);
    }
    if (w_scales) return fllm_set_error("moe_linear_glu: Q4ZM Marlin does not support per-expert tensor scales");
#if !defined(__HIPCC__)
    return fllm_moe_marlin_linear_glu_launch(st->s, wtab_gate, wtab_up, btab_gate, btab_up, kind, ids, x, y, rows, cols, slots, xdiv,
                                             glu_mode, alpha, limit, act_dt);
#else
    (void)wtab_gate; (void)wtab_up; (void)btab_gate; (void)btab_up; (void)kind; (void)ids; (void)x; (void)y;
    (void)rows; (void)cols; (void)slots; (void)xdiv; (void)glu_mode; (void)alpha; (void)limit; (void)act_dt;
    return fllm_set_error("moe_marlin_linear_glu needs NVIDIA CUDA");
#endif
}
int fllm_cuda_moe_marlin_linear_glu(FllmStream *st, const void *const *wtab_gate, const void *const *wtab_up,
                                    const void *const *btab_gate, const void *const *btab_up, int kind, const int32_t *ids,
                                    const float *x, float *y, int rows, int cols, int slots, int xdiv, int glu_mode, float alpha,
                                    float limit, int act_dt) {
    return fllm_cuda_moe_linear_glu_scaled(st, wtab_gate, wtab_up, btab_gate, btab_up, nullptr, kind, ids, x, y, rows, cols, slots, xdiv,
                                           glu_mode, alpha, limit, act_dt);
}
int fllm_cuda_moe_route2(FllmStream *st, const float *logits, const float *bias, int32_t *ids, float *w, int rows, int experts, int k,
                         int sigmoid, int normalize, float scale, float eps, int groups, int groups_used, int top2) {
    PREP(st);
    return fllm_moe_route2_launch(st->s, logits, bias, ids, w, rows, experts, k, sigmoid, normalize, scale, eps, groups, groups_used, top2);
}
int fllm_cuda_moe_align(FllmStream *st, const int32_t *ids, int32_t *sorted, int32_t *block_expert, int32_t *num_post, int pairs,
                        int expert_offset, int num_local, int block) {
    PREP(st);
    return fllm_moe_align_launch(st->s, ids, sorted, block_expert, num_post, pairs, expert_offset, num_local, block);
}
int fllm_cuda_moe_align_masked(FllmStream *st, const int32_t *ids, const signed char *mask, int32_t *sorted, int32_t *block_expert,
                             int32_t *num_post, int pairs, int num_local, int block) {
    PREP(st);
    return fllm_moe_align_masked_launch(st->s, ids, mask, sorted, block_expert, num_post, pairs, num_local, block);
}
int fllm_cuda_device_sync(int dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return fllm_set_error("device sync: cudaSetDevice failed");
    if (cudaDeviceSynchronize() != cudaSuccess) return fllm_set_error("device sync: cudaDeviceSynchronize failed");
    return 0;
}
int fllm_cuda_moe_grouped_supported(int kind, int cols, int block) {
#if !defined(__HIPCC__)
    const uint32_t uk = (uint32_t)kind;
    if (uk == 0x80000110u || uk == 0x80000111u || uk == 0x80000112u) {
        return (block == 16 || block == 64) && (cols & 127) == 0 && fllm_cc() >= 75;
    }
#endif
    return fllm_moe_grouped_supported((uint32_t)kind, cols, block);
}
int fllm_cuda_moe_grouped(FllmStream *st, int kind, int glu, const void *const *wtab, const void *const *wtab2, const void *const *btab,
                          const void *const *btab2, const float *w_scales, const float *x, const float *pw, float *y, const int32_t *sorted,
                          const int32_t *block_expert, const int32_t *num_post, int rows, int cols, int pairs, int xdiv, int block,
                          int max_blocks, int glu_mode, float alpha, float limit, int act_dt) {
    PREP(st);
#if !defined(__HIPCC__)
    const uint32_t uk = (uint32_t)kind;
    if (uk == 0x80000110u || uk == 0x80000111u || uk == 0x80000112u) {
        if (w_scales) return fllm_set_error("moe_grouped: Q4ZM Marlin does not support per-expert tensor scales");
        return fllm_moe_marlin_grouped_launch(st->s, uk, glu, wtab, wtab2, btab, btab2, x, pw, y, sorted, block_expert, num_post, rows,
                                              cols, pairs, xdiv, block, max_blocks, glu_mode, alpha, limit, act_dt);
    }
#endif
    if (act_dt != 0) return fllm_set_error("moe_grouped: narrow activations require Q4ZM Marlin experts");
#if !defined(__HIPCC__)
    if ((uk == KIND_Q4_K || uk == KIND_Q6_K) && (block == 16 || block == 64) && !fllm_exact_math() && (cols & 255) == 0 && pairs > 0 && rows > 0 && xdiv >= 1 && !w_scales) {
        const int inputs = (pairs + xdiv - 1) / xdiv;
        const size_t need = (((size_t)inputs * cols + 255) & ~size_t(255)) + (size_t)inputs * (cols / 32) * 8 + ((size_t)4 << 20);
        if (need > st->x16_bytes && !st->capture) {
            CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
            cudaFree(st->x16);
            st->epoch++;
            st->x16 = nullptr;
            const size_t grown_gr = (need * 2 + 255) & ~size_t(255);
            st->x16_bytes = grown_gr < (size_t(32) << 20) ? (size_t(32) << 20) : grown_gr;
            CHECK(cudaMalloc(&st->x16, st->x16_bytes), "cudaMalloc(activation scratch)");
        }
        st->x16_ready = false;
        st->x8_ready = false;
        st->x_gen = next_x_gen();
    }
#endif
    return fllm_moe_grouped_launch(st->s, (uint32_t)kind, glu, wtab, wtab2, btab, btab2, w_scales, x, pw, y, sorted, block_expert, num_post,
                                   rows, cols, pairs, xdiv, block, max_blocks, glu_mode, alpha, limit, st->x16, st->x16_bytes);
}
int fllm_cuda_moe_combine2(FllmStream *st, float *out, const float *y, const float *w, const float *shared, const float *gate, int tokens,
                           int k, int hidden, int act_dt) {
    PREP(st);
    return fllm_moe_combine2_launch(st->s, out, y, w, shared, gate, tokens, k, hidden, act_dt);
}
int fllm_cuda_moe_gate_scale(FllmStream *st, float *gate, const float *x, const float *g, int tokens, int hidden, int act_dt) {
    PREP(st);
    return fllm_moe_gate_scale_launch(st->s, gate, x, g, tokens, hidden, act_dt);
}
int fllm_cuda_moe_zero_fold(FllmStream *st, float *zs, int32_t *ids, float *w, int rows, int k, int routed, int rewrite) {
    PREP(st);
    return fllm_moe_zero_fold_launch(st->s, zs, ids, w, rows, k, routed, rewrite);
}
int fllm_cuda_swiglu_oai(FllmStream *st, const float *gate, const float *up, float *out, size_t count, float alpha, float limit) {
    PREP(st);
    return fllm_swiglu_oai_launch(st->s, gate, up, out, count, alpha, limit);
}
int fllm_cuda_residual(FllmStream *st, float *x, const float *res, size_t count, float scale) {
    PREP(st);
    return fllm_residual_launch(st->s, x, res, count, scale);
}
int fllm_cuda_split_q_gate(FllmStream *st, const float *qg, float *q, float *gate, int rows, int heads, int dk, int per_head) {
    PREP(st);
    return fllm_split_q_gate_launch(st->s, qg, q, gate, rows, heads, dk, per_head);
}
// AMD build: the SSM / DeltaNet / Mamba / ShortConv kernels are on by default (they passed selftest-gpu and the tiny-model texts on a gfx1153 GPU);
// FLLM_HIP_NO_SSM=1 or FLLM_HIP_SSM=0 keeps those layers on the host path. The Rust side (hip_ssm_enabled_for_env) reads the same switches.
static bool ssm_kernels_off() {
#if defined(__HIPCC__)
    static const bool off = [] {
        const char *no_ssm = getenv("FLLM_HIP_NO_SSM");
        if (no_ssm && no_ssm[0] == '1') return true;
        const char *ssm = getenv("FLLM_HIP_SSM");
        return ssm && ssm[0] == '0';
    }();
    return off;
#else
    return false;
#endif
}
int fllm_cuda_delta_supported(int kh, int vh, int hk, int hv, int ksz) { return !ssm_kernels_off() && fllm_delta_supported(kh, vh, hk, hv, ksz); }

} // extern "C"

// ---- chunk-parallel scan of the recurrent layers (scan.cu) -------------------------------------------------------------------------------------------
// Runs of at least FLLM_CHUNKED_SCAN_MIN rows (default 64) may take it. FLLM_CHUNKED_SCAN=0 keeps the serial kernels for everything, =1 (or "always") takes the scan
// for every such run, unset or "auto" lets the device decide: the chunked form does more arithmetic than the serial one and wins where the serial kernels are bound by
// the per-token dependency chain (many SMs idle, per-token reductions) and loses where the device is already busy with them, so the first calls of every layer
// shape are timed (a warm-up call and a timed call of the serial kernels, a warm-up call and a timed call of the scan, on the rows of the prompt itself) and the faster one is kept
// for the rest of the process (the scan has to be at least 8 % faster). The same switch at run time: FLLM_OPT_CHUNKED_SCAN (0, 1, 2).
static int scan_min_rows(const FllmStream *st) {
    if (st->capture || fllm_opt(FLLM_OPT_CHUNKED_SCAN) == 0) return 0;
    static const int rows = [] {
        const char *e = getenv("FLLM_CHUNKED_SCAN_MIN");
        const int v = e ? atoi(e) : 64;
        return v > 0 ? v : 64;
    }();
    return rows;
}

struct ScanTune {
    int stage = 0;  // 0 warm-up (serial), 1 serial timed, 2 warm-up (scan), 3 scan timed, 4 decided
    int rows = 0;   // rows of the timed serial call
    double serial_ms = 0;
    bool chunked = false;
    int tries = 0;
};
static std::mutex g_tune_mu;
static std::map<std::string, ScanTune> g_tune;

// What one call of a layer does with its long runs, and the timing of it when the call is one of the measured ones.
struct ScanChoice {
    bool chunked = false;
    bool timed = false;
    std::string key;
    int rows = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    ScanChoice() = default;
    ScanChoice(const ScanChoice &) = delete;
    ScanChoice &operator=(const ScanChoice &) = delete;
    ~ScanChoice() { release(); }
    void release() {
        for (auto &e : ev)
            if (e) cudaEventDestroy(e);
        ev[0] = ev[1] = nullptr;
        timed = false;
    }
    // call right before the first launch of the layer
    void begin(cudaStream_t stream) {
        s = stream;
        if (!timed) return;
        if (cudaEventCreate(&ev[0]) != cudaSuccess || cudaEventCreate(&ev[1]) != cudaSuccess) {
            cudaGetLastError();
            release();
            return;
        }
        cudaEventRecord(ev[0], s);
    }
    // call right after the last launch of the recurrence (serial kernels or scan windows)
    void end(bool ok) {
        if (!timed || !ev[0]) return;
        cudaEventRecord(ev[1], s);
        float ms = 0.f;
        if (ok && cudaEventSynchronize(ev[1]) == cudaSuccess && cudaEventElapsedTime(&ms, ev[0], ev[1]) == cudaSuccess) {
            std::lock_guard<std::mutex> lock(g_tune_mu);
            ScanTune &t = g_tune[key];
            if (chunked) {
                const bool same_rows = std::abs(rows - t.rows) <= t.rows / 10;
                if (same_rows) {
                    t.chunked = ms < 0.92 * t.serial_ms;
                    t.stage = 4;
                    if (getenv("FLLM_CHUNKED_SCAN_LOG"))
                        fprintf(stderr, "[fllm-rs] chunked scan %s: serial %.3f ms, chunked %.3f ms for %d rows -> %s\n", key.c_str(), t.serial_ms, ms, rows,
                                t.chunked ? "chunked" : "serial");
                } else if (++t.tries >= 4) {
                    t.chunked = false;
                    t.stage = 4;
                } else {
                    t.stage = 1;  // the batches differed: measure again
                }
            } else {
                t.rows = rows;
                t.serial_ms = ms;
                t.stage = 2;
            }
        } else {
            cudaGetLastError();
        }
        release();
    }
};

// `key`: layer kind and shape; `long_rows`: rows of the runs of min_rows rows and more in this call.
static void scan_choose(ScanChoice &c, const FllmStream *st, const char *kind, int a, int b, int d, int e, int long_rows) {
    char key[96];
    snprintf(key, sizeof(key), "%s/%d/%d/%d/%d/%d", kind, st->dev, a, b, d, e);
    c.key = key;
    c.rows = long_rows;
    if (long_rows <= 0) return;
    if (fllm_opt(FLLM_OPT_CHUNKED_SCAN) == 2) {
        c.chunked = true;
        return;
    }
    std::lock_guard<std::mutex> lock(g_tune_mu);
    ScanTune &t = g_tune[c.key];
    switch (t.stage) {
        case 0:  // the first call of a shape pays for first-launch costs: not timed
            t.stage = 1;
            break;
        case 1:
            c.timed = true;
            break;
        case 2:  // the first call of the scan loads its kernels: not timed
            c.chunked = true;
            t.stage = 3;
            break;
        case 3:
            c.chunked = true;
            c.timed = true;
            break;
        default:
            c.chunked = t.chunked;
            break;
    }
}

constexpr size_t SCAN_BUDGET_FLOATS = size_t(48) << 20;
constexpr int SCAN_MAX_WINDOW_CHUNKS = 16;

static int scan_reserve(FllmStream *st, size_t floats) {
    if (floats <= st->scan_floats) return 0;
    CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
    cudaFree(st->scan_ws);
    st->scan_ws = nullptr;
    st->scan_floats = 0;
    CHECK(cudaMalloc(&st->scan_ws, floats * sizeof(float)), "cudaMalloc(scan scratch)");
    st->scan_floats = floats;
    return 0;
}

// Cuts the long runs into windows (a window holds at most `cw` chunks of every run, the scratch of its chunk slots at most SCAN_BUDGET_FLOATS) and calls
// each(window runs, number of runs, longest run in chunks, slots) for each one in order; the state of a run carries over from window to window.
// `floats(slots)`: scratch floats the architecture needs for that many chunk slots.
template <class Floats, class Each>
static int scan_for_windows(const std::vector<FllmRun> &longr, Floats floats, Each each) {
    const size_t per_slot = floats(1);
    const int cap = (int)std::max<size_t>(1, SCAN_BUDGET_FLOATS / std::max<size_t>(per_slot, 1));
    for (size_t g0 = 0; g0 < longr.size(); g0 += cap) {
        const size_t g1 = std::min(longr.size(), g0 + cap);
        const int cw = std::min(SCAN_MAX_WINDOW_CHUNKS, std::max(1, cap / (int)(g1 - g0)));
        int longest = 0;
        for (size_t i = g0; i < g1; i++) longest = std::max(longest, longr[i].n);
        for (int start = 0; start < longest; start += cw * 64) {
            std::vector<FllmRun> win;
            int slots = 0, max_chunks = 0;
            for (size_t i = g0; i < g1; i++) {
                if (longr[i].n <= start) continue;
                FllmRun r = longr[i];
                r.row0 += start;
                r.n = std::min(cw * 64, longr[i].n - start);
                r.reset = start == 0 ? longr[i].reset : 0;
                r.pad = slots;
                const int chunks = (r.n + 63) / 64;
                slots += chunks;
                max_chunks = std::max(max_chunks, chunks);
                win.push_back(r);
            }
            if (win.empty()) continue;
            if (int e = each(win, (int)win.size(), max_chunks, slots)) return e;
        }
    }
    return 0;
}

// Reserves the scratch of the largest window before anything of the layer is launched; false (and the runs stay on the serial kernels) when the device has no
// memory left for it.
template <class Floats>
static bool scan_preflight(FllmStream *st, const std::vector<FllmRun> &longr, Floats floats) {
    size_t most = 0;
    scan_for_windows(longr, floats, [&](const std::vector<FllmRun> &, int, int, int slots) {
        most = std::max(most, floats(slots));
        return 0;
    });
    if (scan_reserve(st, most) == 0) return true;
    cudaGetLastError();
    return false;
}

template <class Floats, class Launch>
static int scan_windows(FllmStream *st, const std::vector<FllmRun> &longr, Floats floats, Launch launch) {
    return scan_for_windows(longr, floats, [&](const std::vector<FllmRun> &win, int n, int chunks, int slots) {
        if (int e = scan_reserve(st, floats(slots))) return e;
        void *d = nullptr;
        if (int e = stage(st, 4, win.data(), win.size() * sizeof(FllmRun), &d)) return e;
        return launch(win, d, n, chunks, slots);
    });
}

extern "C" {

// Gated DeltaNet layer: `runs` is nruns DeltaRun records (24 bytes each, see deltanet.cu) in host memory.
int fllm_cuda_delta_layer(FllmStream *st, const void *runs, int nruns, int max_n, int kh, int vh, int hk, int hv, int ksz, int tiled,
                          int sigmoid_gate, float beta_scale, float eps, size_t state_off, size_t rec_bytes, const float *qkv,
                          const float *z, const float *beta, const float *alpha, const float *convw, const float *dt_bias, const float *decay,
                          const float *norm, float *mixed, float *out) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int min_rows = fllm_scan_delta_supported(kh, vh, hk, hv) ? scan_min_rows(st) : 0;
    ScanChoice pick;
    if (min_rows > 0) {
        int long_rows = 0;
        for (int i = 0; i < nruns; i++) long_rows += hr[i].n >= min_rows ? hr[i].n : 0;
        scan_choose(pick, st, "delta", kh * 1000 + vh, hk, hv, tiled, long_rows);
        if (!pick.chunked) min_rows = 0;
    }
    std::vector<FllmRun> shortr, longr;
    for (int i = 0; i < nruns; i++) (min_rows > 0 && hr[i].n >= min_rows ? longr : shortr).push_back(hr[i]);
    if (!longr.empty() && !scan_preflight(st, longr, [&](int slots) { return fllm_scan_delta_floats(vh, hk, hv, slots); })) {
        shortr.insert(shortr.end(), longr.begin(), longr.end());
        longr.clear();
        pick.release();
    }
    pick.begin(st->s);
    int max_short = 0;
    for (const FllmRun &r : shortr) max_short = std::max(max_short, r.n);
    void *d = nullptr, *ds = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    if (!shortr.empty() && shortr.size() == (size_t)nruns) ds = d;
    else if (!shortr.empty()) {
        if (int e = stage(st, 4, shortr.data(), shortr.size() * sizeof(FllmRun), &ds)) return e;
    }
    if (int e = fllm_delta_launch(st->s, d, nruns, max_n, ds, (int)shortr.size(), kh, vh, hk, hv, ksz, tiled, sigmoid_gate, beta_scale, eps, state_off, rec_bytes,
                                  qkv, z, beta, alpha, convw, dt_bias, decay, norm, mixed, out))
        return e;
    const int rc = scan_windows(
        st, longr, [&](int slots) { return fllm_scan_delta_floats(vh, hk, hv, slots); },
        [&](const std::vector<FllmRun> &win, void *dw, int n, int chunks, int) {
            return fllm_scan_delta_launch(st->s, st->scan_ws, win.data(), dw, n, chunks, kh, vh, hk, hv, tiled, sigmoid_gate, beta_scale, eps, state_off, mixed, z,
                                          beta, alpha, dt_bias, decay, norm, out);
        });
    pick.end(rc == 0);
    return rc;
}
int fllm_cuda_kda_supported(int heads, int head_dim, int ksz) { return fllm_kda_supported(heads, head_dim, ksz); }
int fllm_cuda_copy_cols(FllmStream *st, float *dst, const float *src, int rows, int width, int dst_stride, int dst_col) {
    PREP(st);
    return fllm_copy_cols_launch(st->s, dst, src, rows, width, dst_stride, dst_col);
}
int fllm_cuda_take_cols(FllmStream *st, float *dst, const float *src, int rows, int width, int src_stride, int src_col) {
    PREP(st);
    return fllm_take_cols_launch(st->s, dst, src, rows, width, src_stride, src_col);
}
// Kimi Delta Attention (KDA) layer: `runs` is nruns DeltaRun records in host memory.
int fllm_cuda_kda_layer(FllmStream *st, const void *runs, int nruns, int max_n, int heads, int head_dim, int ksz,
                        int bounded, float lower_bound, float eps, size_t state_off, size_t rec_bytes,
                        const float *qkv, const float *forget, const float *beta, const float *gate,
                        const float *convw, const float *dt_bias, const float *rate, const float *norm,
                        float *mixed, float *out) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int min_rows = fllm_scan_kda_supported(heads, head_dim) ? scan_min_rows(st) : 0;
    ScanChoice pick;
    if (min_rows > 0) {
        int long_rows = 0;
        for (int i = 0; i < nruns; i++) long_rows += hr[i].n >= min_rows ? hr[i].n : 0;
        scan_choose(pick, st, "kda", heads, head_dim, bounded, 0, long_rows);
        if (!pick.chunked) min_rows = 0;
    }
    std::vector<FllmRun> shortr, longr;
    for (int i = 0; i < nruns; i++) (min_rows > 0 && hr[i].n >= min_rows ? longr : shortr).push_back(hr[i]);
    if (!longr.empty() && !scan_preflight(st, longr, [&](int slots) { return fllm_scan_kda_floats(heads, head_dim, slots); })) {
        shortr.insert(shortr.end(), longr.begin(), longr.end());
        longr.clear();
        pick.release();
    }
    pick.begin(st->s);
    void *d = nullptr, *ds = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    if (shortr.size() == (size_t)nruns) {
        ds = d;
    } else if (!shortr.empty()) {
        if (int e = stage(st, 4, shortr.data(), shortr.size() * sizeof(FllmRun), &ds)) return e;
    }
    if (int e = fllm_kda_launch(st->s, d, nruns, max_n, ds, (int)shortr.size(), heads, head_dim, ksz, bounded, lower_bound, eps, state_off, rec_bytes,
                                qkv, forget, beta, gate, convw, dt_bias, rate, norm, mixed, out))
        return e;
    const int rc = scan_windows(
        st, longr, [&](int slots) { return fllm_scan_kda_floats(heads, head_dim, slots); },
        [&](const std::vector<FllmRun> &win, void *dw, int n, int chunks, int) {
            return fllm_scan_kda_launch(st->s, st->scan_ws, win.data(), dw, n, chunks, heads, head_dim, bounded, lower_bound, eps, state_off, mixed, forget,
                                        beta, gate, dt_bias, rate, norm, out);
        });
    pick.end(rc == 0);
    return rc;
}
int fllm_cuda_rwkv_supported(int hidden, int head_size) { return fllm_rwkv_supported(hidden, head_size); }
int fllm_cuda_rwkv_shift(FllmStream *st, const void *runs, int nruns, int total_rows, int hidden, size_t shift_off, const float *x, float *shift) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_rwkv_shift_launch(st->s, d, nruns, total_rows, hidden, shift_off, x, shift);
}
int fllm_cuda_rwkv_lerp(FllmStream *st, const float *x, const float *shift, const float *mix, const float *delta, float *out, size_t count, int hidden) {
    PREP(st);
    return fllm_rwkv_lerp_launch(st->s, x, shift, mix, delta, out, count, hidden);
}
int fllm_cuda_rwkv_act(FllmStream *st, float *x, const float *gate, size_t count, int mode) {
    PREP(st);
    return fllm_rwkv_act_launch(st->s, x, gate, count, mode);
}
int fllm_cuda_rwkv7(FllmStream *st, const void *runs, int nruns, int heads, int head_size, int hidden, float eps, size_t state_off,
                    const float *r, const float *k, const float *v, const float *w, const float *a, const float *vres, const float *gate,
                    const float *norm_w, const float *norm_b, const float *k_k, const float *k_a, const float *r_k, float *v_first, float *out) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int min_rows = fllm_scan_rwkv_supported(hidden, head_size) ? scan_min_rows(st) : 0;
    ScanChoice pick;
    if (min_rows > 0) {
        int long_rows = 0;
        for (int i = 0; i < nruns; i++) long_rows += hr[i].n >= min_rows ? hr[i].n : 0;
        scan_choose(pick, st, "rwkv7", heads, head_size, 0, 0, long_rows);
        if (!pick.chunked) min_rows = 0;
    }
    std::vector<FllmRun> shortr, longr;
    for (int i = 0; i < nruns; i++) (min_rows > 0 && hr[i].n >= min_rows ? longr : shortr).push_back(hr[i]);
    if (!longr.empty() && !scan_preflight(st, longr, [&](int slots) { return fllm_scan_rwkv7_floats(heads, head_size, slots); })) {
        shortr.insert(shortr.end(), longr.begin(), longr.end());
        longr.clear();
        pick.release();
    }
    pick.begin(st->s);
    if (!shortr.empty()) {
        void *d = nullptr;
        if (int e = stage(st, 4, shortr.data(), shortr.size() * sizeof(FllmRun), &d)) return e;
        if (int e = fllm_rwkv7_launch(st->s, d, (int)shortr.size(), heads, head_size, hidden, eps, state_off, r, k, v, w, a, vres, gate, norm_w, norm_b, k_k, k_a,
                                      r_k, v_first, out))
            return e;
    }
    const int rc = scan_windows(
        st, longr, [&](int slots) { return fllm_scan_rwkv7_floats(heads, head_size, slots); },
        [&](const std::vector<FllmRun> &win, void *dw, int n, int chunks, int) {
            return fllm_scan_rwkv7_launch(st->s, st->scan_ws, win.data(), dw, n, chunks, heads, head_size, hidden, eps, state_off, r, k, v, w, a, vres, gate,
                                          norm_w, norm_b, k_k, k_a, r_k, v_first, out);
        });
    pick.end(rc == 0);
    return rc;
}
int fllm_cuda_rwkv6(FllmStream *st, const void *runs, int nruns, int heads, int head_size, int hidden, float eps, size_t state_off,
                    const float *r, const float *k, const float *v, const float *w, const float *gate, const float *norm_w,
                    const float *norm_b, const float *first, float *out) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int min_rows = fllm_scan_rwkv_supported(hidden, head_size) ? scan_min_rows(st) : 0;
    ScanChoice pick;
    if (min_rows > 0) {
        int long_rows = 0;
        for (int i = 0; i < nruns; i++) long_rows += hr[i].n >= min_rows ? hr[i].n : 0;
        scan_choose(pick, st, "rwkv6", heads, head_size, 0, 0, long_rows);
        if (!pick.chunked) min_rows = 0;
    }
    std::vector<FllmRun> shortr, longr;
    for (int i = 0; i < nruns; i++) (min_rows > 0 && hr[i].n >= min_rows ? longr : shortr).push_back(hr[i]);
    if (!longr.empty() && !scan_preflight(st, longr, [&](int slots) { return fllm_scan_rwkv6_floats(heads, head_size, slots); })) {
        shortr.insert(shortr.end(), longr.begin(), longr.end());
        longr.clear();
        pick.release();
    }
    pick.begin(st->s);
    if (!shortr.empty()) {
        void *d = nullptr;
        if (int e = stage(st, 4, shortr.data(), shortr.size() * sizeof(FllmRun), &d)) return e;
        if (int e = fllm_rwkv6_launch(st->s, d, (int)shortr.size(), heads, head_size, hidden, eps, state_off, r, k, v, w, gate, norm_w, norm_b, first, out)) return e;
    }
    const int rc = scan_windows(
        st, longr, [&](int slots) { return fllm_scan_rwkv6_floats(heads, head_size, slots); },
        [&](const std::vector<FllmRun> &win, void *dw, int n, int chunks, int) {
            return fllm_scan_rwkv6_launch(st->s, st->scan_ws, win.data(), dw, n, chunks, heads, head_size, hidden, eps, state_off, r, k, v, w, gate, norm_w,
                                          norm_b, first, out);
        });
    pick.end(rc == 0);
    return rc;
}
int fllm_cuda_act(FllmStream *st, const float *x, float *out, size_t n, int mode) {
    PREP(st);
    return fllm_act_launch(st->s, x, out, n, mode);
}
int fllm_cuda_xielu(FllmStream *st, const float *x, float *out, size_t n, float ap, float an, float beta, float eps) {
    PREP(st);
    return fllm_xielu_launch(st->s, x, out, n, ap, an, beta, eps);
}
int fllm_cuda_channel_affine(FllmStream *st, float *x, const float *scale, const float *bias, size_t rows, int width) {
    PREP(st);
    return fllm_channel_affine_launch(st->s, x, scale, bias, rows, width);
}
int fllm_cuda_zaya_supported(int heads, int kv_heads, int hd, int k0, int k1) { return !ssm_kernels_off() && fllm_zaya_supported(heads, kv_heads, hd, k0, k1); }
// ZAYA compressed convolutional attention; `runs` is nruns SsmRun records (24 bytes each) in host memory.
int fllm_cuda_zaya_cca(FllmStream *st, const void *runs, int nruns, int heads, int kv_heads, int hd, int k0, int k1, size_t state_off, const float *q_in,
                       const float *k_in, const float *v_cur, const float *v_del, const float *wts, float *q_out, float *k_out, float *v_out) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_zaya_cca_launch(st->s, d, nruns, heads, kv_heads, hd, k0, k1, state_off, q_in, k_in, v_cur, v_del, wts, q_out, k_out, v_out);
}
int fllm_cuda_channel_scale(FllmStream *st, float *x, const float *scale, size_t rows, int width) {
    PREP(st);
    return fllm_channel_scale_launch(st->s, x, scale, rows, width);
}
int fllm_cuda_doge_cdmoe(FllmStream *st, float *out, const float *x, const float *router, const float *down, const float *up, size_t rows, int hidden, int keys,
                         int top_k, int norm, int act) {
    PREP(st);
    return fllm_doge_cdmoe_launch(st->s, out, x, router, down, up, rows, hidden, keys, top_k, norm, act);
}
// Doge attention: the block tables and lengths are staged from host memory like those of fllm_cuda_attention.
int fllm_cuda_doge_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer, const uint16_t *vpool_layer, float *out, const int64_t *tables_host,
                             size_t tables_len, const int64_t *lengths_host, int rows, int heads, int kv_heads, int dk, int dv, int stride, int block_size,
                             int kind, int kgroup, int vgroup, int kscale_base, int vscale_base, float scale, const float *dtw, int keep) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage(st, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, 3, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    int max_len = 1;
    for (int r = 0; r < rows; r++) max_len = lengths_host[r] > max_len ? (int)lengths_host[r] : max_len;
    return fllm_doge_attention_launch(st->s, q, kpool_layer, vpool_layer, out, static_cast<const int64_t *>(dt), static_cast<const int64_t *>(dl), max_len, rows, heads,
                                      kv_heads, dk, dv, stride, block_size, kind, kgroup, vgroup, kscale_base, vscale_base, scale, dtw, keep);
}
int fllm_cuda_attn_res_mix(FllmStream *st, float *out, const float *prefix, const float *blocks, const float *score, size_t rows, int hidden, int nb, float eps) {
    PREP(st);
    return fllm_attn_res_mix_launch(st->s, out, prefix, blocks, score, rows, hidden, nb, eps);
}
int fllm_cuda_moa_permute(FllmStream *st, float *out, const float *src, size_t rows, int kv_heads, int top_k, int d, int inverse) {
    PREP(st);
    return fllm_moa_permute_launch(st->s, out, src, rows, kv_heads, top_k, d, inverse);
}
int fllm_cuda_diff_expand_v(FllmStream *st, float *out, const float *v, size_t rows, int kv_heads, int d) {
    PREP(st);
    return fllm_diff_expand_v_launch(st->s, out, v, rows, kv_heads, d);
}
int fllm_cuda_diff_attn_mix(FllmStream *st, float *out, const float *attn, size_t rows, int heads, int width, float lambda, float scale, float eps) {
    PREP(st);
    return fllm_diff_attn_mix_launch(st->s, out, attn, rows, heads, width, lambda, scale, eps);
}
int fllm_cuda_act_glu(FllmStream *st, const float *gate, const float *up, float *out, size_t n, int mode) {
    PREP(st);
    return fllm_act_glu_launch(st->s, gate, up, out, n, mode);
}
int fllm_cuda_softplus_mul(FllmStream *st, float *x, const float *g, size_t n, float beta) {
    PREP(st);
    return fllm_softplus_mul_launch(st->s, x, g, n, beta);
}
int fllm_cuda_head_gate_mul(FllmStream *st, int dt, void *x, const void *g, size_t n, size_t dv, float beta) {
    PREP(st);
    if (dt == 0) return fllm_head_gate_launch(st->s, static_cast<float *>(x), static_cast<const float *>(g), n, dv, beta);
#if !defined(__HIPCC__)
    return fllm_na_head_gate_launch(st->s, dt, x, g, n, dv, beta);
#else
    return fllm_set_error("narrow head gate requires CUDA");
#endif
}
int fllm_cuda_glu_ext(FllmStream *st, const float *gate, const float *up, float *out, size_t n, int kind, float p0, float p1) {
    PREP(st);
    return fllm_glu_ext_launch(st->s, gate, up, out, n, kind, p0, p1);
}
int fllm_cuda_scale(FllmStream *st, float *x, size_t n, float factor) {
    PREP(st);
    return fllm_scale_launch(st->s, x, n, factor);
}
int fllm_cuda_logit_cap(FllmStream *st, float *x, size_t n, float scale, float cap) {
    PREP(st);
    return fllm_logit_cap_launch(st->s, x, n, scale, cap);
}
int fllm_cuda_hc_mix(FllmStream *st, const float *streams, const float *mixes, const float *base, const float *scale, float *post, float *comb,
                     float *collapsed, int rows, int hc, int hidden, int mode, int iters, float eps, float magnitude) {
    PREP(st);
    return fllm_hc_mix_launch(st->s, streams, mixes, base, scale, post, comb, collapsed, rows, hc, hidden, mode, iters, eps, magnitude);
}
int fllm_cuda_hc_combine(FllmStream *st, float *streams, const float *post, const float *comb, const float *block, int rows, int hc, int hidden) {
    PREP(st);
    return fllm_hc_combine_launch(st->s, streams, post, comb, block, rows, hc, hidden);
}
int fllm_cuda_hc_supported(int hc) { return fllm_hc_supported(hc); }
int fllm_cuda_rotate_heads(FllmStream *st, const float *x, float *out, size_t count, int dim, int shift) {
    PREP(st);
    return fllm_rotate_heads_launch(st->s, x, out, count, dim, shift);
}
int fllm_cuda_dsa_pool_supported(int dim, int kpool) { return fllm_dsa_pool_supported(dim, kpool); }
int fllm_cuda_dsa_keys(FllmStream *st, float *store, const float *k, const float *gate, const int32_t *slots_host, int rows, int dim, int width) {
    PREP(st);
    void *ds = nullptr;
    if (int e = stage(st, -1, slots_host, (size_t)rows * sizeof(int32_t), &ds)) return e;
    return fllm_dsa_keys_launch(st->s, store, k, gate, static_cast<const int32_t *>(ds), rows, dim, width);
}
int fllm_cuda_dsa_select(FllmStream *st, const float *q, const float *w, const float *store, const float *ape, const int64_t *tables_host, size_t tables_len,
                         const int64_t *lengths_host, float *scores, size_t score_stride, int32_t *sel, int32_t *psel, int rows, int heads, int dim, int width,
                         int topk, int kpool, int always_tail, int stride, int block_size, float scale, float head_scale) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage(st, -1, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, -1, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    int max_len = 1;
    for (int r = 0; r < rows; r++) max_len = lengths_host[r] > max_len ? (int)lengths_host[r] : max_len;
    return fllm_dsa_select_launch(st->s, q, w, store, ape, static_cast<const int64_t *>(dt), static_cast<const int64_t *>(dl), scores, score_stride, sel, psel,
                                  rows, max_len, heads, dim, width, topk, kpool, always_tail, stride, block_size, scale, head_scale);
}
int fllm_cuda_dsa_attention(FllmStream *st, const float *q, const uint16_t *kpool, const uint16_t *vpool, float *out, const int32_t *sel,
                            const int64_t *tables_host, size_t tables_len, const float *sinks, int rows, int topk, int heads, int kv_heads, int dk, int dv,
                            int stride, int block_size, float scale) {
    PREP(st);
    void *dt = nullptr;
    if (int e = stage(st, -1, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    return fllm_dsa_attention_launch(st->s, q, kpool, vpool, out, sel, static_cast<const int64_t *>(dt), sinks, rows, topk, heads, kv_heads, dk, dv, stride,
                                     block_size, scale);
}
int fllm_cuda_v4_supported(int head_dim, int rope, int window, int heads, int o_groups) { return fllm_v4_supported(head_dim, rope, window, heads, o_groups); }
int fllm_cuda_v4_rope(FllmStream *st, float *x, const float *cs, int rows, int groups, int dim, int rope, float sign) {
    PREP(st);
    return fllm_v4_rope_launch(st->s, x, cs, rows, groups, dim, rope, sign);
}
int fllm_cuda_v4_compress(FllmStream *st, float *state, const float *kv, const float *gate, const float *pos, const float *norm, const float *cs, int row0, int n,
                          int position0, int dim, int coff, int ratio, int rope, float eps, size_t off_buf_kv, size_t off_buf_gate, size_t off_ov_kv,
                          size_t off_ov_gate, size_t off_entries) {
    PREP(st);
    return fllm_v4_compress_launch(st->s, state, kv, gate, pos, norm, cs, row0, n, position0, dim, coff, ratio, rope, eps, off_buf_kv, off_buf_gate, off_ov_kv,
                                   off_ov_gate, off_entries);
}
int fllm_cuda_v4_attention(FllmStream *st, float *out, const float *q, const float *kv, const float *state, const float *sinks, const int32_t *sel,
                           const float *cs, int row0, int n, int position0, int heads, int hd, int rope, int window, int ratio, int topk, int o_groups,
                           int rows_total, size_t off_ring, size_t off_entries, float scale) {
    PREP(st);
    return fllm_v4_attention_launch(st->s, out, q, kv, state, sinks, sel, cs, row0, n, position0, heads, hd, rope, window, ratio, topk, o_groups, rows_total,
                                    off_ring, off_entries, scale);
}
int fllm_cuda_v4_ring(FllmStream *st, float *state, const float *kv, int row0, int n, int position0, int hd, int window, size_t off_ring) {
    PREP(st);
    return fllm_v4_ring_launch(st->s, state, kv, row0, n, position0, hd, window, off_ring);
}
int fllm_cuda_dsa_supported(int heads, int dim, int topk, int dk) { return fllm_dsa_scores_supported(heads, dim) && fllm_dsa_attention_supported(topk, dk); }
int fllm_cuda_block_sparse_supported(int heads, int dim, int topk, int block, int dk) { return fllm_block_sparse_supported(heads, dim, topk, block, dk); }
// MiniMax-M3 block selection for `rows` rows: block scores in chunks of `chunk` rows (`scores` holds chunk * heads * ceil(max_len / block) floats), then the top-k blocks
// of every (row, head) into `sel` (rows * heads * topk ints).
int fllm_cuda_block_select(FllmStream *st, const float *q, const float *store, float *scores, int32_t *sel, const int64_t *tables_host, size_t tables_len,
                           const int64_t *lengths_host, int rows, int chunk, int heads, int dim, int block, int topk, int local, int stride, int block_size) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr, *dn = nullptr;
    if (int e = stage(st, -1, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, -1, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    int64_t max_len = 1;
    std::vector<int64_t> blocks((size_t)rows * heads);
    for (int r = 0; r < rows; r++) {
        max_len = lengths_host[r] > max_len ? lengths_host[r] : max_len;
        for (int h = 0; h < heads; h++) blocks[(size_t)r * heads + h] = (lengths_host[r] + block - 1) / block;
    }
    if (int e = stage(st, -1, blocks.data(), blocks.size() * sizeof(int64_t), &dn)) return e;
    const int nb = (int)((max_len + block - 1) / block);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        const int n = rows - r0 < chunk ? rows - r0 : chunk;
        if (int e = fllm_block_scores_launch(st->s, q, store, static_cast<const int64_t *>(dt), static_cast<const int64_t *>(dl), scores, (size_t)nb, r0, n, nb, heads, dim,
                                             block, local, stride, block_size))
            return e;
        if (int e = fllm_dsa_topk_launch(st->s, scores, (size_t)nb, static_cast<const int64_t *>(dn) + (size_t)r0 * heads, sel + (size_t)r0 * heads * topk, n * heads, topk, 1))
            return e;
    }
    return 0;
}
int fllm_cuda_block_attention(FllmStream *st, const float *q, const uint16_t *kpool, const uint16_t *vpool, float *out, const int32_t *sel, const int64_t *tables_host,
                              size_t tables_len, const int64_t *lengths_host, int rows, int topk, int groups, int block, int heads, int kv_heads, int dk, int dv,
                              int stride, int block_size, float scale) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage(st, -1, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, -1, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    return fllm_block_attention_launch(st->s, q, kpool, vpool, out, sel, static_cast<const int64_t *>(dt), static_cast<const int64_t *>(dl), rows, topk, groups, block, heads,
                                       kv_heads, dk, dv, stride, block_size, scale);
}
int fllm_cuda_conv_resid_supported(int channels, int taps) { return !ssm_kernels_off() && fllm_conv_resid_supported(channels, taps); }
// Inkling convolution: `runs` is nruns InkRun records (24 bytes each, see inkling.cu) in host memory.
int fllm_cuda_conv_resid(FllmStream *st, const void *runs, int nruns, int channels, int taps, size_t state_off, const float *x, const float *convw, float *out) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_conv_resid_launch(st->s, d, nruns, channels, taps, state_off, x, convw, out);
}
int fllm_cuda_rel_attention_supported(int hd, int d_rel) { return fllm_rel_attention_supported(hd, d_rel); }
int fllm_cuda_rel_attention(FllmStream *st, const float *q, const float *rel, const float *profile, const uint16_t *kpool, const uint16_t *vpool, float *out,
                            const int64_t *tables_host, size_t tables_len, const int64_t *lengths_host, int rows, int heads, int kv_heads, int hd, int d_rel,
                            int extent, int window, int log_floor, float log_alpha, float scale, int stride, int block_size) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage(st, -1, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, -1, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    return fllm_rel_attention_launch(st->s, q, rel, profile, kpool, vpool, out, static_cast<const int64_t *>(dt), static_cast<const int64_t *>(dl), rows, heads, kv_heads,
                                     hd, d_rel, extent, window, log_floor, log_alpha, scale, stride, block_size);
}
int fllm_cuda_conv_resid2_ckpt(FllmStream *st, const void *runs, int nruns, int channels, int taps, size_t state_off,
                               const float *x, const float *convw, const float *dyn, int dyn_heads, float out_scale, float *out,
                               const uint64_t *ckpt_ptrs_host, int ckpt_stride) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    const uint64_t *dc = nullptr;
    if (ckpt_ptrs_host && ckpt_stride > 0) {
        void *cp = nullptr;
        if (int e = stage(st, -1, ckpt_ptrs_host, (size_t)nruns * ckpt_stride * sizeof(uint64_t), &cp)) return e;
        dc = static_cast<const uint64_t *>(cp);
    }
    return fllm_conv_resid2_launch(st->s, d, nruns, channels, taps, state_off, x, convw, dyn, dyn_heads, out_scale, out, dc, ckpt_stride);
}
int fllm_cuda_conv_resid2(FllmStream *st, const void *runs, int nruns, int channels, int taps, size_t state_off,
                          const float *x, const float *convw, const float *dyn, int dyn_heads, float out_scale, float *out) {
    return fllm_cuda_conv_resid2_ckpt(st, runs, nruns, channels, taps, state_off, x, convw, dyn, dyn_heads, out_scale, out, nullptr, 0);
}
int fllm_cuda_rel_attention2(FllmStream *st, const float *q, const float *rel, const float *profile, const float *sinks,
                             const uint16_t *kpool, const uint16_t *vpool, float *out, const int64_t *tables_host,
                             size_t tables_len, const int64_t *lengths_host, int rows, int heads, int kv_heads, int hd, int d_rel,
                             int extent, int window, int log_floor, float log_alpha, float scale, int stride, int block_size) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage(st, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, 3, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    return fllm_rel_attention2_launch(st->s, q, rel, profile, sinks, kpool, vpool, out, static_cast<const int64_t *>(dt),
                                      static_cast<const int64_t *>(dl), rows, heads, kv_heads, hd, d_rel, extent, window,
                                      log_floor, log_alpha, scale, stride, block_size);
}
int fllm_cuda_ink2_clip(FllmStream *st, float *out, const float *x, const float *scale, int n_vecs, int dim, int scale_len, float threshold) {
    PREP(st);
    return fllm_ink2_clip_launch(st->s, out, x, scale, n_vecs, dim, scale_len, threshold);
}
int fllm_cuda_ink2_mix(FllmStream *st, float *out, const void *const *states_host, int n_states, const float *query, int rows,
                       int n_queries, int hidden, float eps) {
    PREP(st);
    return fllm_ink2_mix_launch(st->s, out, reinterpret_cast<const float *const *>(states_host), n_states, query, rows, n_queries, hidden, eps);
}
int fllm_cuda_ink2_pair_norm(FllmStream *st, float *out, const float *a, const float *b, int rows, int hidden, float eps) {
    PREP(st);
    return fllm_ink2_pair_norm_launch(st->s, out, a, b, rows, hidden, eps);
}
int fllm_cuda_ink2_blend(FllmStream *st, float *out, const float *cur, const float *msg, const float *forget, const float *gain, size_t count) {
    PREP(st);
    return fllm_ink2_blend_launch(st->s, out, cur, msg, forget, gain, count);
}
int fllm_cuda_ink2_loop_ctrl(FllmStream *st, float *out, const float *cur, const float *msg, const float *w_down, const float *w_gain,
                             const float *w_forget, float *work, int rows, int hidden, int rank, float eps) {
    PREP(st);
    return fllm_ink2_loop_ctrl_launch(st->s, out, cur, msg, w_down, w_gain, w_forget, work, rows, hidden, rank, eps);
}
int fllm_cuda_dspark_prep(FllmStream *st, const float *state, const void *w1, int w1_kind, int w1_rows, float w1_scale,
                          const int32_t *tok_dev, const float *tail_row, const float *f_rnn, float *jp_in, int rank, int hidden) {
    PREP(st);
    return fllm_dspark_prep_launch(st->s, state, w1, w1_kind, w1_rows, w1_scale, tok_dev, tail_row, f_rnn, jp_in, rank, hidden);
}
int fllm_cuda_dspark_gru(FllmStream *st, const float *jp_out, float *state, float *markov, int rank) {
    PREP(st);
    return fllm_dspark_gru_launch(st->s, jp_out, state, markov, rank);
}
int fllm_cuda_dspark_argmax_add(FllmStream *st, const float *a, const float *b, int vocab, int32_t *out_dev) {
    PREP(st);
    return fllm_dspark_argmax_add_launch(st->s, a, b, vocab, out_dev);
}
// Qwen3.8-Flash-Next (qwen4.cu)
int fllm_cuda_q4_supported(int hc, int kernel, int dilation) { return !ssm_kernels_off() && fllm_q4_supported(hc, kernel, dilation); }
int fllm_cuda_q4_pool_supported(int dim, int rope_half) { return fllm_q4_pool_supported(dim, rope_half); }
int fllm_cuda_q4_act(FllmStream *st, float *x, size_t n, int mode, float scale, float factor) {
    PREP(st);
    return fllm_q4_act_launch(st->s, x, n, mode, scale, factor);
}
int fllm_cuda_q4_gate_mix(FllmStream *st, float *out, const float *normed, const float *gates, int rows, int hc, int hidden) {
    PREP(st);
    return fllm_q4_gate_mix_launch(st->s, out, normed, gates, rows, hc, hidden);
}
int fllm_cuda_q4_ple_gate(FllmStream *st, float *out, const float *key, const float *query, const float *value, int rows, int hc, int hidden) {
    PREP(st);
    return fllm_q4_ple_gate_launch(st->s, out, key, query, value, rows, hc, hidden);
}
// `runs` is nruns Q4Run records (24 bytes each, see qwen4.cu) in host memory.
int fllm_cuda_q4_ple_conv(FllmStream *st, const void *runs, int nruns, int width, int kernel, int dilation, size_t state_off, const float *gated,
                          const float *normed, const float *convw, float *out) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int max_n = 1;
    for (int i = 0; i < nruns; i++)
        if (hr[i].n > max_n) max_n = hr[i].n;
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_q4_ple_conv_launch_n(st->s, d, nruns, width, kernel, dilation, state_off, gated, normed, convw, out, max_n);
}
int fllm_cuda_q4_pool_keys(FllmStream *st, float *out, const float *k, const float *store, const float *norm, const float *cs, const float *sn,
                           const int32_t *meta_host, int rows, int dim, int width, int ratio, int rope_half, int neox, float eps) {
    PREP(st);
    void *dm = nullptr;
    if (int e = stage(st, -1, meta_host, (size_t)rows * (ratio + 1) * sizeof(int32_t), &dm)) return e;
    return fllm_q4_pool_keys_launch(st->s, out, k, store, norm, cs, sn, static_cast<const int32_t *>(dm), rows, dim, width, ratio, rope_half, neox, eps);
}
int fllm_cuda_clamp(FllmStream *st, float *x, size_t n, float limit) {
    PREP(st);
    return fllm_clamp_launch(st->s, x, n, limit);
}
int fllm_cuda_mla_latent(FllmStream *st, const float *kv_a, float *latent, int rows, int kv_lora, int width) {
    PREP(st);
    return fllm_mla_latent_launch(st->s, kv_a, latent, rows, kv_lora, width);
}
int fllm_cuda_mla_assemble(FllmStream *st, const float *q_full, const float *kv_a, const float *kv, float *q, float *k, float *v, int rows,
                           int heads, int nope, int rope, int value, int kv_lora) {
    PREP(st);
    return fllm_mla_assemble_launch(st->s, q_full, kv_a, kv, q, k, v, rows, heads, nope, rope, value, kv_lora);
}
int fllm_cuda_mamba2_supported(int inner, int state, int heads, int groups, int ksz, int norm_groups) {
    return !ssm_kernels_off() && fllm_mamba2_supported(inner, state, heads, groups, ksz, norm_groups);
}
// Mamba-2 layer: `runs` is nruns SsmRun records (24 bytes each, see mamba2.cu) in host memory.
int fllm_cuda_mamba2_layer(FllmStream *st, const void *runs, int nruns, int rows, int inner, int state, int heads, int groups, int ksz,
                           int norm_groups, int norm_mode, float step_min, float eps, size_t state_off, size_t rec_bytes, const float *proj,
                           const float *convw, const float *convb, const float *dt_bias, const float *decay, const float *skip,
                           const float *norm, float *mixed, float *out) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int max_n = 1;
    for (int i = 0; i < nruns; i++)
        if (hr[i].n > max_n) max_n = hr[i].n;
    int min_rows = fllm_scan_mamba2_supported(inner, state, heads, groups) ? scan_min_rows(st) : 0;
    ScanChoice pick;
    if (min_rows > 0) {
        int long_rows = 0;
        for (int i = 0; i < nruns; i++) long_rows += hr[i].n >= min_rows ? hr[i].n : 0;
        scan_choose(pick, st, "mamba2", inner / heads, state, heads, groups, long_rows);
        if (!pick.chunked) min_rows = 0;
    }
    std::vector<FllmRun> shortr, longr;
    for (int i = 0; i < nruns; i++) (min_rows > 0 && hr[i].n >= min_rows ? longr : shortr).push_back(hr[i]);
    if (!longr.empty() && !scan_preflight(st, longr, [&](int slots) { return fllm_scan_mamba2_floats(inner, state, heads, slots); })) {
        shortr.insert(shortr.end(), longr.begin(), longr.end());
        longr.clear();
        pick.release();
    }
    pick.begin(st->s);
    void *d = nullptr, *ds = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    if (shortr.size() == (size_t)nruns) {
        ds = d;
    } else if (!shortr.empty()) {
        if (int e = stage(st, 4, shortr.data(), shortr.size() * sizeof(FllmRun), &ds)) return e;
    }
    if (int e = fllm_mamba2_launch_n(st->s, d, nruns, ds, (int)shortr.size(), inner, state, heads, groups, ksz, norm_groups, state_off, rec_bytes, step_min, proj,
                                     convw, convb, dt_bias, decay, skip, mixed, out, max_n))
        return e;
    const int conv_dim = inner + 2 * groups * state, width = inner + conv_dim + heads;
    if (int e = scan_windows(
            st, longr, [&](int slots) { return fllm_scan_mamba2_floats(inner, state, heads, slots); },
            [&](const std::vector<FllmRun> &win, void *dw, int n, int chunks, int) {
                return fllm_scan_mamba2_launch(st->s, st->scan_ws, win.data(), dw, n, chunks, inner, state, heads, groups, step_min, state_off, proj, width,
                                               inner + conv_dim, mixed, conv_dim, dt_bias, decay, skip, out);
            }))
        return e;
    pick.end(true);
    return fllm_mamba2_norm_launch(st->s, rows, inner, heads, norm_groups, norm_mode, eps, conv_dim, proj, norm, out);
}
int fllm_cuda_shortconv_supported(int hidden, int ksz) { return !ssm_kernels_off() && fllm_shortconv_supported(hidden, ksz); }
// ShortConv layer: `runs` is nruns ConvRun records (24 bytes each, see shortconv.cu) in host memory.
int fllm_cuda_shortconv_layer(FllmStream *st, const void *runs, int nruns, int hidden, int ksz, size_t state_off, const void *proj,
                              const float *convw, const float *convb, void *out, int dt, int max_n) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_shortconv_launch_dt(st->s, d, nruns, hidden, ksz, state_off, proj, convw, convb, out, dt, max_n);
}
int fllm_cuda_mamba1_supported(int inner, int state, int rank, int ksz) { return !ssm_kernels_off() && fllm_mamba1_supported(inner, state, rank, ksz); }
// Mamba-1 layer, three launches around the GEMMs of x_proj and dt_proj; `runs` is nruns SsmRun records (24 bytes each) in host memory.
int fllm_cuda_mamba1_conv(FllmStream *st, const void *runs, int nruns, int inner, int ksz, size_t state_off, size_t rec_bytes, const float *proj,
                          const float *convw, const float *convb, float *mixed) {
    PREP(st);
    const FllmRun *hr = static_cast<const FllmRun *>(runs);
    int max_n = 1;
    for (int i = 0; i < nruns; i++)
        if (hr[i].n > max_n) max_n = hr[i].n;
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_mamba1_conv_launch_n(st->s, d, nruns, inner, ksz, state_off, rec_bytes, proj, convw, convb, mixed, max_n);
}
int fllm_cuda_mamba1_prep(FllmStream *st, float *split, float *dt_in, int rows, int rank, int state, float eps, const float *w_dt, const float *w_b,
                          const float *w_c) {
    PREP(st);
    return fllm_mamba1_prep_launch(st->s, split, dt_in, rows, rank, state, eps, w_dt, w_b, w_c);
}
int fllm_cuda_mamba1_scan(FllmStream *st, const void *runs, int nruns, int inner, int state, int rank, size_t state_off, const float *split,
                          const float *dt, const float *mixed, const float *proj, const float *decay, const float *skip, float *out) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_mamba1_scan_launch(st->s, d, nruns, inner, state, rank, state_off, split, dt, mixed, proj, decay, skip, out);
}
int fllm_cuda_rglru_supported(int width, int kernel, int blocks) { return !ssm_kernels_off() && fllm_rglru_supported(width, kernel, blocks); }
// RG-LRU core of one RecurrentGemma block; `runs` is nruns SsmRun records (24 bytes each) in host memory.
int fllm_cuda_rglru_cell(FllmStream *st, const void *runs, int nruns, int width, int kernel, int blocks, size_t state_off, const float *xin,
                         const float *gate_y, const float *wts, float *out) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_rglru_cell_launch(st->s, d, nruns, width, kernel, blocks, state_off, xin, gate_y, wts, out);
}
int fllm_cuda_xlstm_supported(int heads, int dqk, int dv) { return !ssm_kernels_off() && fllm_xlstm_supported(heads, dqk, dv); }
// xLSTM cell of one layer; `runs` is nruns SsmRun records (24 bytes each) in host memory.
int fllm_cuda_xlstm_cell(FllmStream *st, const void *runs, int nruns, int heads, int dqk, int dv, size_t state_off, const float *q, const float *k,
                         const float *v, const float *o, const float *ig, const float *fg, const float *nw, float cap, float eps, float norm_eps,
                         float *out) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 4, runs, (size_t)nruns * 24, &d)) return e;
    return fllm_xlstm_cell_launch(st->s, d, nruns, heads, dqk, dv, state_off, q, k, v, o, ig, fg, nw, cap, eps, norm_eps, out);
}
int fllm_cuda_sigmoid_mul(FllmStream *st, float *x, const float *g, size_t n) {
    PREP(st);
    return fllm_sigmoid_mul_launch(st->s, x, g, n);
}
int fllm_cuda_rope(FllmStream *st, float *q, float *k, const int32_t *positions, int rows, const float *cs,
                   const float *sn, int heads, int kv_heads, int dim, int half_, int neox) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 0, positions, (size_t)rows * sizeof(int32_t), &d)) return e;
    return fllm_rope_launch(st->s, q, k, static_cast<const int32_t *>(d), cs, sn, rows, heads, kv_heads, dim, half_, neox);
}
int fllm_cuda_kv_write(FllmStream *st, const float *src, uint16_t *pool_layer, const int32_t *slots, int rows, int kv,
                       int kind, int group, int scale_base_words) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 1, slots, (size_t)rows * sizeof(int32_t), &d)) return e;
    return fllm_kv_write_launch(st->s, src, pool_layer, static_cast<const int32_t *>(d), rows, kv, kind, group,
                                scale_base_words);
}
int fllm_cuda_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer, const uint16_t *vpool_layer,
                        float *out, const int64_t *tables_host, size_t tables_len, const int64_t *lengths_host,
                        int rows, const float *sinks, const float *alibi, int heads, int kv_heads, int dk, int dv,
                        int stride, int block_size, int kind, int kgroup, int vgroup, int kscale_base,
                        int vscale_base, float scale, float softcap, int window, int chunk) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    const bool cached = step_cached(st);
    // (inside a forward pass the tables are staged once, and only when an attention kernel needs the table of every row)
    if (!cached) {
        if (int e = stage(st, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
        if (int e = stage(st, 3, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    } else {
        if (int e = stage_step(st, st->step.lengths, 3, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    }
    static const bool old_attention = getenv("FLLM_CUDA_OLD_ATTN") != nullptr;
    if (!old_attention && dk == dv && (kind == 1 || kind == 2)) {
        if (!st->ws) {
            st->ws_bytes = 16u << 20;
            CHECK(cudaMalloc(reinterpret_cast<void **>(&st->ws), st->ws_bytes), "cudaMalloc(attention workspace)");
        }
        // sliding window / soft cap / sinks, ragged batches, tensor-core decode and cascade attention through FlashInfer (fi_attn.cu; off by default)
        if (!st->capture) {
            const int rcf = fllm_fi_attention_try(st->s, q, kpool_layer, vpool_layer, out, tables_host, lengths_host, rows, sinks, alibi != nullptr, heads,
                                                  kv_heads, dk, dv, stride, block_size, kind, scale, softcap, window, chunk);
            if (rcf >= 0) return rcf;
        }
        static const bool no_flash = getenv("FLLM_CUDA_NO_FLASH") != nullptr;
        // The per-row decode kernels (attention4, attention2) for rows [r0, r1) of the batch: rows that are no part of a run of 16 or more
        // rows of one sequence (decode rows and verify rows), or all rows when the tensor-core kernel does not cover the shape.
        auto decode_rows = [&](int r0, int r1) -> int {
            if (cached && !dt) {
                if (int e = stage_step(st, st->step.tables, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
            }
            int max_len = 1;
            for (int r = r0; r < r1; r++) max_len = lengths_host[r] > max_len ? (int)lengths_host[r] : max_len;
            if (st->capture) max_len = st->capture->max_len;  // a graph is replayed with other lengths: size the splits for the longest context
            const int64_t *tabs = static_cast<const int64_t *>(dt) + (size_t)r0 * stride;
            const int64_t *lens = static_cast<const int64_t *>(dl) + r0;
            const float *qr = q + (size_t)r0 * heads * dk;
            float *outr = out + (size_t)r0 * heads * dv;
            const int rc4 = fllm_attention4_try(st->s, qr, kpool_layer, vpool_layer, outr, tabs, lens, max_len, sinks, alibi, r1 - r0, heads, kv_heads, dk, dv,
                                                stride, block_size, kind, scale, softcap, window, chunk, st->ws, st->ws_bytes, kscale_base, vscale_base);
            if (rc4 >= 0) return rc4;
            const int rc = fllm_attention2_try(st->s, qr, kpool_layer, vpool_layer, outr, tabs, lens, max_len, sinks, alibi, r1 - r0, heads, kv_heads, dk, dv,
                                               stride, block_size, kind, scale, softcap, window, chunk, st->ws, st->ws_bytes, kscale_base, vscale_base);
            if (rc >= 0) return rc;
            // neither decode kernel covers the shape (head width 16 or 80, say): the general kernel takes the rows. Returning -1 here made the caller
            // of a batch of 16 or more rows of such a model fail with an empty driver error.
            return fllm_attention_launch(st->s, qr, kpool_layer, vpool_layer, outr, tabs, lens, sinks, alibi, r1 - r0, heads, kv_heads, dk, dv, stride,
                                         block_size, kind, kgroup, vgroup, kscale_base, vscale_base, scale, softcap, window, chunk);
        };
        if (!st->capture && !no_flash && !alibi && softcap == 0.f && window == 0 && chunk == 0 && rows >= 16 && !fllm_exact_math()) {
            // rows of one sequence (same block table, lengths growing by one) go to the tensor-core kernel; the other rows of the batch
            // (the decode rows next to a prompt chunk) go to the decode kernels, so a running request does not slow a prompt down
            std::vector<std::pair<int, int>> rest;  // row ranges for the decode kernels
            auto later = [&](int r0, int r1) {
                if (!rest.empty() && rest.back().second == r0) rest.back().second = r1;
                else rest.emplace_back(r0, r1);
            };
            if (cached) {
                // the rows are grouped once per forward pass; a run needs only its first block table, so one table per run is staged
                step_runs(st, tables_host, lengths_host, rows, stride);
                const auto &runs = st->step.runs;
                bool all = true, any = false;
                for (const auto &run : runs) {
                    if (run.second - run.first < 16) all = false;
                    else any = true;
                }
                void *dc = nullptr;
                if (any) {
                    auto &compact = st->step.compact_tables;
                    if (int e = stage_step(st, st->step.compact, 2, compact.data(), compact.size() * sizeof(int64_t), &dc)) return e;
                }
                // the FP16 attention result is also left in the Marlin scratch when one run covers all rows and the output projection
                // comes next (FLLM_FUSE_PREFILL_ATTN_F16)
                const size_t out16 = (size_t)rows * heads * dv * 2;
                const bool f16 = all && runs.size() == 1 && fllm_opt(FLLM_OPT_FUSE_ATTN_F16) != 0 && st->q4z_io != nullptr && out16 <= st->q4z_io_bytes;
                for (size_t i = 0; any && i < runs.size(); i++) {
                    const int r0 = runs[i].first, r1 = runs[i].second;
                    if (r1 - r0 < 16) {
                        later(r0, r1);
                        continue;
                    }
                    fllm_attn_x16 = f16 ? st->q4z_io : nullptr;
                    fllm_attn_x16_written = false;
                    const int rc = fllm_attention3_try(st->s, q + (size_t)r0 * heads * dk, kpool_layer, vpool_layer,
                                                       out + (size_t)r0 * heads * dv, static_cast<const int64_t *>(dc) + i * (size_t)stride,
                                                       static_cast<const int64_t *>(dl) + r0, sinks, r1 - r0, heads, kv_heads, dk, dv,
                                                       stride, block_size, kind, scale, kscale_base, vscale_base,
                                                       (int)lengths_host[r1 - 1]);
                    fllm_attn_x16 = nullptr;
                    if (rc < 0) {
                        later(r0, r1);
                        continue;
                    }
                    if (rc > 0) return rc;
                    if (fllm_attn_x16_written) {
                        st->q4z_x = out;
                        st->q4z_batch = rows;
                        st->q4z_cols = heads * dv;
                        st->q4z_perm = nullptr;
                        st->q4z_ready = true;
                    }
                }
                if (any) {
                    for (const auto &range : rest) {
                        const int rc = decode_rows(range.first, range.second);
                        if (rc != 0) return rc;
                    }
                    return 0;
                }
            } else {
                int r0 = 0;
                bool any = false;
                while (r0 < rows) {
                    int r1 = r0 + 1;
                    while (r1 < rows && lengths_host[r1] == lengths_host[r1 - 1] + 1 &&
                           memcmp(tables_host + (size_t)r1 * stride, tables_host + (size_t)r0 * stride,
                                  (size_t)stride * sizeof(int64_t)) == 0)
                        r1++;
                    const int n = r1 - r0;
                    int rc = -1;
                    if (n >= 16)
                        rc = fllm_attention3_try(st->s, q + (size_t)r0 * heads * dk, kpool_layer, vpool_layer,
                                                 out + (size_t)r0 * heads * dv,
                                                 static_cast<const int64_t *>(dt) + (size_t)r0 * stride,
                                                 static_cast<const int64_t *>(dl) + r0, sinks, n, heads, kv_heads, dk, dv,
                                                 stride, block_size, kind, scale, kscale_base, vscale_base,
                                                 (int)lengths_host[r1 - 1]);
                    if (rc < 0) {
                        later(r0, r1);
                    } else {
                        if (rc > 0) return rc;
                        any = true;
                    }
                    r0 = r1;
                }
                if (any) {
                    for (const auto &range : rest) {
                        const int rc = decode_rows(range.first, range.second);
                        if (rc != 0) return rc;
                    }
                    return 0;
                }
            }
        }
        {
            const int rc = decode_rows(0, rows);
            if (rc >= 0) return rc;
        }
    }
    if (cached && !dt) {
        if (int e = stage_step(st, st->step.tables, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    }
    return fllm_attention_launch(st->s, q, kpool_layer, vpool_layer, out, static_cast<const int64_t *>(dt),
                                 static_cast<const int64_t *>(dl), sinks, alibi, rows, heads, kv_heads, dk, dv, stride,
                                 block_size, kind, kgroup, vgroup, kscale_base, vscale_base, scale, softcap, window,
                                 chunk);
}

int fllm_cuda_kvq_write(FllmStream *st, const float *src, uint16_t *pool_layer, const int32_t *slots, int rows,
                        const FllmKvDesc *desc) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 1, slots, (size_t)rows * sizeof(int32_t), &d)) return e;
    return fllm_kvq_write_launch(st->s, src, pool_layer, static_cast<const int32_t *>(d), rows, *desc);
}
int fllm_cuda_kvq_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer, const uint16_t *vpool_layer,
                            float *out, const int64_t *tables_host, size_t tables_len, const int64_t *lengths_host,
                            int rows, const float *sinks, const float *alibi, int heads, int kv_heads, int dk, int dv,
                            int stride, int block_size, const FllmKvDesc *kd, const FllmKvDesc *vd, float scale,
                            float softcap, int window, int chunk) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage_step(st, st->step.tables, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage_step(st, st->step.lengths, 3, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    if (!st->ws) {
        st->ws_bytes = 16u << 20;
        CHECK(cudaMalloc(reinterpret_cast<void **>(&st->ws), st->ws_bytes), "cudaMalloc(attention workspace)");
    }
    return fllm_kvq_attention(st->s, st, q, kpool_layer, vpool_layer, out, static_cast<const int64_t *>(dt),
                              static_cast<const int64_t *>(dl), tables_host, lengths_host, sinks, alibi, rows, heads, kv_heads,
                              dk, dv, stride, block_size, *kd, *vd, scale, softcap, window, chunk, st->ws, st->ws_bytes,
                              st->capture != nullptr, st->capture ? st->capture->max_len : 0);
}

#if !defined(__HIPCC__)
#include "act_api.inc"
#endif

// ---- latent-cache MLA (mla_latent.cu, mla_decode.cu; docs/changes/hopper-mla.md) ----
int fllm_cuda_mla_latent_supported(int dev, int kv_lora, int rope, int nope, int value, int kv_fmt) {
    if (cudaSetDevice(dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return fllm_mla_latent_supported(kv_lora, rope, nope, value, kv_fmt);
}
int fllm_cuda_mla_kv(FllmStream *st, const float *kv_a, const float *latent, const int32_t *positions, const float *cs, const float *sn, float *k_row,
                     int rows, int kv_lora, int rope, int neox) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 0, positions, (size_t)rows * sizeof(int32_t), &d)) return e;
    return fllm_mla_kv_launch(st->s, kv_a, latent, static_cast<const int32_t *>(d), cs, sn, k_row, rows, kv_lora, rope, neox);
}
int fllm_cuda_mla_query(FllmStream *st, const float *q_full, const uint16_t *w, const int32_t *positions, const float *cs, const float *sn, uint16_t *q_lat,
                        int rows, int heads, int nope, int rope, int value, int kv_lora, int neox) {
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 0, positions, (size_t)rows * sizeof(int32_t), &d)) return e;
    return fllm_mla_query_launch(st->s, q_full, w, static_cast<const int32_t *>(d), cs, sn, q_lat, rows, heads, nope, rope, value, kv_lora, neox);
}
int fllm_cuda_mla_output(FllmStream *st, const uint16_t *o_lat, const uint16_t *w, float *out, int rows, int heads, int nope, int value, int kv_lora) {
    PREP(st);
    return fllm_mla_output_launch(st->s, o_lat, w, out, rows, heads, nope, value, kv_lora);
}
int fllm_cuda_mla_attention(FllmStream *st, const uint16_t *q_lat, const uint16_t *pool, uint16_t *o_lat, const int64_t *tables_host, size_t tables_len,
                            const int64_t *lengths_host, int rows, int heads, int kv_lora, int rope, int stride, int block_size, const FllmKvDesc *kd,
                            float scale, int mode) {
    PREP(st);
    void *dt = nullptr, *dl = nullptr;
    if (int e = stage(st, 2, tables_host, tables_len * sizeof(int64_t), &dt)) return e;
    if (int e = stage(st, 3, lengths_host, (size_t)rows * sizeof(int64_t), &dl)) return e;
    const int rc = fllm_mla_attention_launch(st->s, q_lat, pool, o_lat, static_cast<const int64_t *>(dt), static_cast<const int64_t *>(dl), tables_host,
                                             lengths_host, rows, heads, kv_lora, rope, stride, block_size, kd, scale, mode);
    if (rc < 0) return fllm_set_error("latent MLA attention does not cover %d + %d values per token in cache format %d", kv_lora, rope, kd->fmt);
    return rc;
}
int fllm_cuda_tree_attention(FllmStream *st, const float *q, const uint16_t *kpool_layer,
                             const uint16_t *vpool_layer, float *out, const int64_t *tables,
                             const int64_t *lengths, const uint8_t *tree_mask, int prefix_len,
                             int num_nodes, int rows, int heads, int kv_heads, int dk, int dv,
                             int stride, int block_size, int kind, float scale, float softcap) {
    PREP(st);
    return fllm_tree_attention_launch(st->s, q, kpool_layer, vpool_layer, out, tables, lengths,
                                      tree_mask, prefix_len, num_nodes, rows, heads, kv_heads,
                                      dk, dv, stride, block_size, kind, scale, softcap);
}

int fllm_cuda_spec_verify(FllmStream *st, const int32_t *draft, const int32_t *target,
                          int num_draft, int32_t *out_accepted, int32_t *out_next,
                          int64_t *seq_length) {
    PREP(st);
    return fllm_spec_verify_launch(st->s, draft, target, num_draft, out_accepted, out_next, seq_length);
}

}  // extern "C"

// Room for the packed keys and values of the attention kernels; without memory for it the stream keeps none and they work without.
static int reserve_enc_ws(FllmStream *st, size_t need) {
    if (need > st->enc_ws_bytes && !st->capture) {
        CHECK(cudaStreamSynchronize(st->s), "cudaStreamSynchronize");
        cudaFree(st->enc_ws);
        st->enc_ws = nullptr;
        st->enc_ws_bytes = 0;
        st->epoch++;  // (a captured graph may hold the old pointer)
        // no memory left: the kernel that converts the tiles per block needs none
        if (cudaMalloc(&st->enc_ws, need) == cudaSuccess) st->enc_ws_bytes = need;
        else {
            cudaGetLastError();
            st->enc_ws = nullptr;
        }
    }
    return 0;
}

int fllm_cuda_attn_encoder(FllmStream *st, const float *q, const float *k, const float *v, float *out,
                           const int32_t *cu_seqlens_host, int batch_size, int total_tokens,
                           int heads, int kv_heads, int head_dim, float scale, int window,
                           const int32_t *global_tokens_host, int num_global) {
    PREP(st);
    void *d_cu = nullptr;
    if (int e = stage(st, 4, cu_seqlens_host, (size_t)(batch_size + 1) * sizeof(int32_t), &d_cu)) return e;
    void *d_globals = nullptr;
    if (num_global > 0 && global_tokens_host != nullptr) {
        if (int e = stage(st, 4, global_tokens_host, (size_t)num_global * sizeof(int32_t), &d_globals)) return e;
    }
    const size_t need = fllm_attn_encoder_ws_bytes(total_tokens, heads, kv_heads, head_dim, window, num_global);
    if (int e = reserve_enc_ws(st, need)) return e;
    return fllm_attn_encoder_launch(st->s, q, k, v, out, static_cast<const int32_t *>(d_cu), batch_size,
                                    total_tokens, heads, kv_heads, head_dim, scale, window,
                                    static_cast<const int32_t *>(d_globals), num_global, st->enc_ws, st->enc_ws_bytes);
}

// ---------------------------------------------------------------------------
// Diffusion / image generation kernels (shared by CUDA and HIP via hip_compat.h)
// ---------------------------------------------------------------------------

namespace {

constexpr float IMG_LOG2E = 1.44269504088896340736f;

__global__ void attn_encoder_causal_warp_kernel(
    const float *q, const float *k, const float *v, float *out,
    int seq_len, int heads, int kv_heads, int head_dim, float scale,
    const uint8_t *valid_mask, int has_mask) {
    const int warp_global = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) / FLLM_WARP);
    const int lane = threadIdx.x % FLLM_WARP;
    const int total = seq_len * heads;
    if (warp_global >= total) return;

    const int qi = warp_global / heads;
    const int h = warp_global - qi * heads;
    const int kh = h / (heads / kv_heads);
    const size_t q_base = ((size_t)qi * heads + h) * head_dim;
    const size_t kv_stride = (size_t)kv_heads * head_dim;
    const size_t kh_off = (size_t)kh * head_dim;
    const float scale_log2 = scale * IMG_LOG2E;

    constexpr int REGS = (512 + FLLM_WARP - 1) / FLLM_WARP;
    float q_reg[REGS];
    float acc[REGS];
    #pragma unroll
    for (int i = 0; i < REGS; ++i) {
        const int d = i * FLLM_WARP + lane;
        q_reg[i] = (d < head_dim) ? (q[q_base + d] * scale_log2) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -1e38f;
    bool has_m = false;
    float l = 0.0f;
    for (int ki = 0; ki <= qi; ++ki) {
        if (has_mask && valid_mask[ki] == 0) continue;
        const float *k_vec = k + (size_t)ki * kv_stride + kh_off;
        float dot = 0.0f;
        for (int i = 0; i < (head_dim + FLLM_WARP - 1) / FLLM_WARP; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < head_dim) dot += q_reg[i] * k_vec[d];
        }
        const float s = warp_sum(dot);
        const float m_new = has_m ? fmaxf(m, s) : s;
        const float alpha = has_m ? exp2f(m - m_new) : 0.0f;
        const float beta = exp2f(s - m_new);
        l = l * alpha + beta;
        const float *v_vec = v + (size_t)ki * kv_stride + kh_off;
        for (int i = 0; i < (head_dim + FLLM_WARP - 1) / FLLM_WARP; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * v_vec[d];
        }
        m = m_new;
        has_m = true;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float *dst = out + q_base;
    for (int i = 0; i < (head_dim + FLLM_WARP - 1) / FLLM_WARP; ++i) {
        const int d = i * FLLM_WARP + lane;
        if (d < head_dim) dst[d] = acc[i] * inv_l;
    }
}

__global__ void attn_encoder_causal_kernel(
    const float *q, const float *k, const float *v, float *out,
    int seq_len, int heads, int kv_heads, int head_dim, float scale,
    const uint8_t *valid_mask, int has_mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq_len * heads;
    if (idx >= total) return;
    const int qi = idx / heads;
    const int h = idx - qi * heads;
    const int gqa = heads / kv_heads;
    const int kh = h / gqa;
    const float *q_vec = q + ((size_t)qi * heads + h) * head_dim;
    float *dst = out + ((size_t)qi * heads + h) * head_dim;

    // Two-pass softmax using O(1) registers (pass 1: max & sum_exp; pass 2: weighted V sum).
    float max_s = -1e38f;
    bool has_max = false;
    for (int ki = 0; ki <= qi; ++ki) {
        if (has_mask && valid_mask[ki] == 0) continue;
        const float *k_vec = k + ((size_t)ki * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_vec[d] * k_vec[d];
        const float s = dot * scale;
        if (!has_max || s > max_s) {
            max_s = s;
            has_max = true;
        }
    }
    if (!has_max) {
        for (int d = 0; d < head_dim; ++d) dst[d] = 0.0f;
        return;
    }
    float sum_exp = 0.0f;
    for (int d = 0; d < head_dim; ++d) dst[d] = 0.0f;
    for (int ki = 0; ki <= qi; ++ki) {
        if (has_mask && valid_mask[ki] == 0) continue;
        const float *k_vec = k + ((size_t)ki * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_vec[d] * k_vec[d];
        const float p = expf(dot * scale - max_s);
        sum_exp += p;
        const float *v_vec = v + ((size_t)ki * kv_heads + kh) * head_dim;
        for (int d = 0; d < head_dim; ++d) dst[d] += p * v_vec[d];
    }
    const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int d = 0; d < head_dim; ++d) dst[d] *= inv;
}

__global__ void adaln_modulate_kernel(
    float *out, const float *x, const float *scale, size_t total, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = x[i] * (1.0f + scale[i % (size_t)dim]);
}

// tanhf becomes the hardware approximation (about 11 bits) under --use_fast_math on compute capability 8.0 and newer; the gates of a
// diffusion block scale every value of a layer, so they are computed to float precision.
static __device__ __forceinline__ float tanh_precise(float v) {
    const float c = fminf(fmaxf(v, -9.0f), 9.0f);
    const float e = expm1f(2.0f * c);
    return e / (e + 2.0f);
}

__global__ void tanh_gate_residual_kernel(
    float *x, const float *branch, const float *gate, size_t total, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] += tanh_precise(gate[i % (size_t)dim]) * branch[i];
}

__global__ void conv2d_nchw_kernel(
    float *out, const float *x, const float *weight, const float *bias,
    int c_in, int h, int w, int c_out, int kh, int kw, int pad, int h_out, int w_out) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t hw_out = (size_t)h_out * w_out;
    const size_t total = (size_t)c_out * hw_out;
    if (idx >= total) return;
    const int oc = (int)(idx / hw_out);
    const size_t rem = idx - (size_t)oc * hw_out;
    const int oy = (int)(rem / w_out);
    const int ox = (int)(rem - (size_t)oy * w_out);
    const size_t hw_in = (size_t)h * w;
    const float *w_oc = weight + (size_t)oc * c_in * kh * kw;
    float acc = bias[oc];
    for (int ic = 0; ic < c_in; ++ic) {
        const float *x_ic = x + (size_t)ic * hw_in;
        const float *w_ic = w_oc + (size_t)ic * kh * kw;
        for (int ky = 0; ky < kh; ++ky) {
            const int iy = oy + ky - pad;
            if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < kw; ++kx) {
                const int ix = ox + kx - pad;
                if (ix < 0 || ix >= w) continue;
                acc += x_ic[(size_t)iy * w + ix] * w_ic[ky * kw + kx];
            }
        }
    }
    out[idx] = acc;
}

// Writes col[k_idx, c_idx] (column-major A[chunk, k_dim] with lda = chunk) for output pixels [p0, p0 + chunk).
__global__ void im2col_nchw_chunk_kernel(
    float *col, const float *x, int c_in, int h, int w, int kh, int kw, int pad,
    int w_out, int p0, int chunk) {
    const size_t k_dim = (size_t)c_in * kh * kw;
    const size_t total = k_dim * (size_t)chunk;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int k_idx = (int)(idx / (size_t)chunk);
    const int c_idx = (int)(idx - (size_t)k_idx * chunk);
    const int k2 = kh * kw;
    const int ic = k_idx / k2;
    const int rem = k_idx - ic * k2;
    const int ky = rem / kw;
    const int kx = rem - ky * kw;
    const int p = p0 + c_idx;
    const int oy = p / w_out;
    const int ox = p - oy * w_out;
    const int iy = oy + ky - pad;
    const int ix = ox + kx - pad;
    col[idx] = (iy >= 0 && iy < h && ix >= 0 && ix < w)
                   ? x[((size_t)ic * h + iy) * w + ix]
                   : 0.0f;
}

// Direct FP16 im2col (half the bytes of FP32 col, zero separate FP32->FP16 pass).
// Scales inputs by inv_scale (1/64 in fast mode, matching linear_half_range_dev) so activations
// up to ~4.19M fit safely inside FP16 without host sync.
__global__ void im2col_nchw_chunk_f16_kernel(
    __half *col, const float *x, size_t x_c_stride, int c_in, int h, int w, int kh, int kw, int pad_h, int pad_w,
    int w_out, int p0, int chunk, float inv_scale) {
    // One block per column (channel and position in the kernel), four pixels per thread: a block for 256 values spent its time on being started.
    const int k_idx = blockIdx.x;
    const int k2 = kh * kw;
    const int ic = k_idx / k2;
    const int rem = k_idx - ic * k2;
    const int ky = rem / kw;
    const int kx = rem - ky * kw;
    const float *src = x + (size_t)ic * x_c_stride;
    __half *dst = col + (size_t)k_idx * chunk;
    const bool whole = (chunk & 3) == 0;  // (four halves are written at once: every column starts at a multiple of 8 bytes)
    for (int c = (int)threadIdx.x * 4; c < chunk; c += (int)blockDim.x * 4) {
        int oy = (p0 + c) / w_out;
        int ox = (p0 + c) - oy * w_out;
        __align__(8) __half v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int iy = oy + ky - pad_h;
            const int ix = ox + kx - pad_w;
            v[i] = __float2half_rn((c + i < chunk && iy >= 0 && iy < h && ix >= 0 && ix < w) ? src[(size_t)iy * w + ix] * inv_scale : 0.0f);
            if (++ox == w_out) {
                ox = 0;
                ++oy;
            }
        }
        if (whole) {
            *reinterpret_cast<uint2 *>(dst + c) = *reinterpret_cast<const uint2 *>(v);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (c + i < chunk) dst[c + i] = v[i];
        }
    }
}

// The columns of a 3x3 convolution that keeps the size (`w` a multiple of four, at most 512). One block takes 1024 pixels of a channel, reads them and
// their neighbours once and writes them into all nine columns; the kernel above reads every value nine times.
constexpr int COL_PIECE = 1024, COL_MAX_W = 512, PLANE_PIECE = 16384;
__global__ void __launch_bounds__(256) im2col_3x3_same_kernel(__half *__restrict__ col, const float *__restrict__ x, size_t x_c_stride, int h, int w,
                                                              int p0, int chunk, float inv_scale) {
    __shared__ __align__(8) __half near_[COL_PIECE + 2 * COL_MAX_W + 8];
    const int from = p0 + (int)blockIdx.x * COL_PIECE;
    const int n = p0 + chunk - from < COL_PIECE ? p0 + chunk - from : COL_PIECE;
    const float4 *src = reinterpret_cast<const float4 *>(x + (size_t)blockIdx.y * x_c_stride);
    const int base = from - w - 4, hw = h * w;  // pixel of near_[0], a multiple of four like `from`
    for (int i = threadIdx.x * 4; i < n + 2 * w + 8; i += COL_PIECE) {
        const int q = base + i;
        const float4 v = q >= 0 && q < hw ? src[q / 4] : make_float4(0.f, 0.f, 0.f, 0.f);
        near_[i] = __float2half_rn(v.x * inv_scale);
        near_[i + 1] = __float2half_rn(v.y * inv_scale);
        near_[i + 2] = __float2half_rn(v.z * inv_scale);
        near_[i + 3] = __float2half_rn(v.w * inv_scale);
    }
    __syncthreads();
    const int t = threadIdx.x * 4;
    if (t >= n) return;
    const int oy = (from + t) / w, ox = from + t - oy * w;
    const __half zero = __float2half_rn(0.f);
    __half *dst = col + (size_t)blockIdx.y * 9 * chunk + (from - p0 + t);
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const bool inside = oy + ky >= 1 && oy + ky <= h;
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const __half *p = near_ + t + 4 + ky * w + kx - 1;
            __align__(8) __half v[4];
            v[0] = inside && (kx != 0 || ox != 0) ? p[0] : zero;
            v[1] = inside ? p[1] : zero;
            v[2] = inside ? p[2] : zero;
            v[3] = inside && (kx != 2 || ox + 4 != w) ? p[3] : zero;
            *reinterpret_cast<uint2 *>(dst + (size_t)(ky * 3 + kx) * chunk) = *reinterpret_cast<const uint2 *>(v);
        }
    }
}

// The nine columns of a 3x3 convolution with stride 2, output pixels `p0` to `p0 + chunk`. One channel (or 16384 pixels of it) per block.
__global__ void im2col_3x3_s2_kernel(__half *__restrict__ col, const float *__restrict__ x, int h, int w, int w_out, int pad, int p0, int chunk, float inv_scale) {
    const float *src = x + (size_t)blockIdx.y * h * w;
    __half *dst = col + (size_t)blockIdx.y * 9 * chunk;
    const int from = blockIdx.x * PLANE_PIECE, to = chunk - from < PLANE_PIECE ? chunk : from + PLANE_PIECE;
    for (int i = from + threadIdx.x; i < to; i += blockDim.x) {
        const int oy = (p0 + i) / w_out, ox = p0 + i - oy * w_out;
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int iy = oy * 2 + k / 3 - pad, ix = ox * 2 + k % 3 - pad;
            dst[(size_t)k * chunk + i] = __float2half_rn(iy >= 0 && iy < h && ix >= 0 && ix < w ? src[(size_t)iy * w + ix] * inv_scale : 0.f);
        }
    }
}

__global__ void conv_to_f16_vec_kernel(uint2 *__restrict__ dst, const float4 *__restrict__ src, size_t n4, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 f = src[i];
        __align__(8) __half v[4];
        v[0] = __float2half_rn(f.x * scale);
        v[1] = __float2half_rn(f.y * scale);
        v[2] = __float2half_rn(f.z * scale);
        v[3] = __float2half_rn(f.w * scale);
        dst[i] = *reinterpret_cast<const uint2 *>(v);
    }
}

__global__ void conv_f32_to_f16_kernel(__half *dst, const float *src, size_t n, float scale) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2half_rn(src[idx] * scale);
}

// Convert tap `w_dt` from [c_out, c_in, w_kt, kh, kw] into contiguous [c_out, c_in * kh * kw] FP16.
__global__ void conv_tap_w_f32_to_f16_kernel(
    __half *dst, const float *src, int c_out, int c_in, int k2, int w_kt, int w_dt) {
    const size_t k_dim = (size_t)c_in * (size_t)k2;
    const size_t total = (size_t)c_out * k_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = (int)(idx / k_dim);
    const size_t rem = idx - (size_t)oc * k_dim;
    const int ic = (int)(rem / (size_t)k2);
    const int sp = (int)(rem - (size_t)ic * (size_t)k2);
    const size_t sidx = (((size_t)oc * (size_t)c_in + (size_t)ic) * (size_t)w_kt + (size_t)w_dt) * (size_t)k2 + (size_t)sp;
    dst[idx] = __float2half_rn(src[sidx]);
}

// Exact-pass helper: pack tap `w_dt` from [c_out, c_in, w_kt, kh, kw] into contiguous [c_out, c_in * kh * kw] FP32.
__global__ void conv_tap_w_f32_pack_kernel(
    float *dst, const float *src, int c_out, int c_in, int k2, int w_kt, int w_dt) {
    const size_t k_dim = (size_t)c_in * (size_t)k2;
    const size_t total = (size_t)c_out * k_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = (int)(idx / k_dim);
    const size_t rem = idx - (size_t)oc * k_dim;
    const int ic = (int)(rem / (size_t)k2);
    const int sp = (int)(rem - (size_t)ic * (size_t)k2);
    const size_t sidx = (((size_t)oc * (size_t)c_in + (size_t)ic) * (size_t)w_kt + (size_t)w_dt) * (size_t)k2 + (size_t)sp;
    dst[idx] = src[sidx];
}

// Tiled shared-memory column-major GEMM fallback (used on HIP or when libcublasLt is absent):
// C[m, n] = A[m, k] * B[k, n] + beta * C[m, n], lda/ldb/ldc column-major.
__global__ void conv2d_gemm_tiled_kernel(
    const float *A, int lda, const float *B, int ldb, float *C, int ldc, int m, int n, int k, float beta) {
    constexpr int T = 16;
    __shared__ float sA[T][T];
    __shared__ float sB[T][T];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.x * T + tx;
    const int col = blockIdx.y * T + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += T) {
        const int ak = k0 + ty;
        const int bk = k0 + tx;
        sA[ty][tx] = (row < m && ak < k) ? A[(size_t)ak * lda + row] : 0.0f;
        sB[ty][tx] = (col < n && bk < k) ? B[(size_t)col * ldb + bk] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < T; ++i) acc += sA[i][tx] * sB[ty][i];
        __syncthreads();
    }
    if (row < m && col < n) {
        float *dst = &C[(size_t)col * ldc + row];
        *dst = (beta != 0.0f) ? (*dst * beta + acc) : acc;
    }
}

// One channel (or 16384 pixels of it) per block.
template <bool VEC>
__global__ void conv2d_add_bias_kernel(float *__restrict__ out, const float *__restrict__ bias, int hw) {
    const float b = bias[blockIdx.y];
    float *p = out + (size_t)blockIdx.y * hw;
    const int from = blockIdx.x * PLANE_PIECE, to = hw - from < PLANE_PIECE ? hw : from + PLANE_PIECE;
    if constexpr (VEC) {
        for (int i = from + threadIdx.x * 4; i < to; i += blockDim.x * 4) {
            float4 v = *reinterpret_cast<const float4 *>(p + i);
            v.x += b;
            v.y += b;
            v.z += b;
            v.w += b;
            *reinterpret_cast<float4 *>(p + i) = v;
        }
    } else {
        for (int i = from + threadIdx.x; i < to; i += blockDim.x) p[i] += b;
    }
}

// Mutex-guarded per-device im2col scratch buffer (freed via fllm_cuda_conv2d_free_scratch when
// the pipeline drops or offloads its VAE, safe from any thread).
// Layout when used in fast FP16 TC mode: [col_f16 (<= 64 MiB)] + [w_f16] + [x_f16 for 1x1].
static std::mutex g_im2col_mu;
static std::map<int, std::pair<void *, size_t>> g_im2col_bufs;

static void *get_im2col_buf(int dev, size_t need_bytes) {
    std::lock_guard<std::mutex> lock(g_im2col_mu);
    auto &entry = g_im2col_bufs[dev];
    if (entry.second < need_bytes) {
        if (entry.first) cudaFree(entry.first);
        entry.first = nullptr;
        entry.second = 0;
        if (cudaMalloc(&entry.first, need_bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        entry.second = need_bytes;
    }
    return entry.first;
}

extern "C" void fllm_cuda_conv2d_free_scratch(int dev) {
    std::lock_guard<std::mutex> lock(g_im2col_mu);
    auto it = g_im2col_bufs.find(dev);
    if (it == g_im2col_bufs.end()) return;
    if (it->second.first) {
        cudaSetDevice(dev);
        cudaDeviceSynchronize();
        cudaFree(it->second.first);
    }
    g_im2col_bufs.erase(it);
}

// GroupNorm in three steps. The sums of x and x^2 come from pieces of GN_PIECE values that many blocks work on at once: a thread adds 256 values in FP32,
// the thread sums are added in FP64. The pieces are added in their order, so the result does not depend on the schedule.
constexpr int GN_PIECE = 65536;
static __device__ __forceinline__ double2 block_sum_pair(double2 v, double2 *scratch) {
    for (int d = 16; d > 0; d >>= 1) {
        v.x += __shfl_xor_sync(0xffffffffu, v.x, d);
        v.y += __shfl_xor_sync(0xffffffffu, v.y, d);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    double2 t = scratch[0];
    for (int i = 1; i < (int)(blockDim.x >> 5); ++i) {
        t.x += scratch[i].x;
        t.y += scratch[i].y;
    }
    return t;
}
template <bool VEC>
__global__ void __launch_bounds__(256) group_norm_sums_kernel(const float *__restrict__ x, double2 *__restrict__ sums, size_t n) {
    __shared__ double2 scratch[8];
    const size_t from = (size_t)blockIdx.x * GN_PIECE;
    const float *p = x + blockIdx.y * n + from;
    const int len = n - from < (size_t)GN_PIECE ? (int)(n - from) : GN_PIECE;
    float a = 0.f, b = 0.f;
    if constexpr (VEC) {
        for (int i = threadIdx.x * 4; i < len; i += 1024) {
            const float4 v = *reinterpret_cast<const float4 *>(p + i);
            a += (v.x + v.y) + (v.z + v.w);
            b += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    } else {
        for (int i = threadIdx.x; i < len; i += 256) {
            a += p[i];
            b += p[i] * p[i];
        }
    }
    const double2 t = block_sum_pair(make_double2(a, b), scratch);
    if (threadIdx.x == 0) sums[(size_t)blockIdx.y * gridDim.x + blockIdx.x] = t;
}
// (mean, 1 / sqrt(variance + eps)) of every group
__global__ void __launch_bounds__(256) group_norm_stats_kernel(const double2 *__restrict__ sums, float2 *__restrict__ stats, int pieces, size_t n, float eps) {
    __shared__ double2 scratch[8];
    double2 v = make_double2(0.0, 0.0);
    for (int i = threadIdx.x; i < pieces; i += 256) {
        const double2 q = sums[(size_t)blockIdx.x * pieces + i];
        v.x += q.x;
        v.y += q.y;
    }
    v = block_sum_pair(v, scratch);
    if (threadIdx.x != 0) return;
    const double mean = v.x / (double)n, var = v.y / (double)n - mean * mean;
    stats[blockIdx.x] = make_float2((float)mean, (float)(1.0 / sqrt((var > 0.0 ? var : 0.0) + (double)eps)));
}
template <bool VEC, bool SILU>
__global__ void __launch_bounds__(256) group_norm_apply_kernel(float *__restrict__ out, const float *__restrict__ x, const float *__restrict__ weight,
                                                               const float *__restrict__ bias, const float2 *__restrict__ stats, int cpg, int hw) {
    constexpr int PIECE = 16384;  // pixels of one channel per block
    const int ch = blockIdx.y, from = blockIdx.x * PIECE, to = hw - from < PIECE ? hw : from + PIECE;
    const float2 st = stats[ch / cpg];
    const float k = st.y * weight[ch], c = bias[ch], mean = st.x;
    const float *p = x + (size_t)ch * hw;
    float *q = out + (size_t)ch * hw;
    const auto f = [&](float v) {
        v = fmaf(v - mean, k, c);
        return SILU ? v / (1.0f + expf(-v)) : v;
    };
    if constexpr (VEC) {
        for (int i = from + threadIdx.x * 4; i < to; i += 1024) {
            const float4 v = *reinterpret_cast<const float4 *>(p + i);
            *reinterpret_cast<float4 *>(q + i) = make_float4(f(v.x), f(v.y), f(v.z), f(v.w));
        }
    } else {
        for (int i = from + threadIdx.x; i < to; i += 256) q[i] = f(p[i]);
    }
}

// Every thread reads one pixel and writes its four copies.
__global__ void upsample_nearest_2x_kernel(float *__restrict__ out, const float *__restrict__ x, int h, int w) {
    const int hw = h * w, from = blockIdx.x * PLANE_PIECE, to = hw - from < PLANE_PIECE ? hw : from + PLANE_PIECE;
    const float *src = x + (size_t)blockIdx.y * hw;
    float *dst = out + (size_t)blockIdx.y * hw * 4;
    for (int i = from + threadIdx.x; i < to; i += blockDim.x) {
        const int y = i / w;
        const float2 v = make_float2(src[i], src[i]);
        float2 *row = reinterpret_cast<float2 *>(dst + (size_t)y * w * 4) + (i - y * w);
        row[0] = v;
        row[w] = v;
    }
}

// Tiles of 32x32 through shared memory, whole rows of four values in and out; `rows` and `cols` are multiples of four.
__global__ void __launch_bounds__(256) transpose_2d_tiles_kernel(float *__restrict__ out, const float *__restrict__ x, int rows, int cols) {
    __shared__ __align__(16) float tile[32][32];
    const int r0 = blockIdx.y * 32, i = threadIdx.x >> 3, j = (threadIdx.x & 7) * 4;
    for (int c0 = blockIdx.x * 32; c0 < cols; c0 += gridDim.x * 32) {
        if (r0 + i < rows && c0 + j < cols) *reinterpret_cast<float4 *>(&tile[i][j]) = *reinterpret_cast<const float4 *>(x + (size_t)(r0 + i) * cols + c0 + j);
        __syncthreads();
        if (c0 + i < cols && r0 + j < rows)
            *reinterpret_cast<float4 *>(out + (size_t)(c0 + i) * rows + r0 + j) = make_float4(tile[j][i], tile[j + 1][i], tile[j + 2][i], tile[j + 3][i]);
        __syncthreads();
    }
}

__global__ void transpose_2d_kernel(
    float *out, const float *x, int rows, int cols) {
    const size_t total = (size_t)rows * cols;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx / cols);
    const int col = (int)(idx - (size_t)r * cols);
    out[(size_t)col * rows + r] = x[idx];
}

}  // namespace

static void conv_to_f16(cudaStream_t s, __half *dst, const float *src, size_t n, float scale) {
    if (n % 4 == 0 && reinterpret_cast<uintptr_t>(src) % 16 == 0) {
        const size_t blocks = (n / 4 + 255) / 256;
        conv_to_f16_vec_kernel<<<(unsigned)(blocks > 4096 ? 4096 : blocks), 256, 0, s>>>(reinterpret_cast<uint2 *>(dst), reinterpret_cast<const float4 *>(src), n / 4, scale);
    } else {
        conv_f32_to_f16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(dst, src, n, scale);
    }
}

static int conv2d_add_bias(cudaStream_t s, float *out, const float *bias, size_t hw, int c_out) {
    const dim3 grid((unsigned)((hw + PLANE_PIECE - 1) / PLANE_PIECE), c_out);
    if (hw % 4 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0) conv2d_add_bias_kernel<true><<<grid, 256, 0, s>>>(out, bias, (int)hw);
    else conv2d_add_bias_kernel<false><<<grid, 256, 0, s>>>(out, bias, (int)hw);
    return fllm_check_launch("conv bias");
}

// 3x3 convolution with stride 2 on the FP16 tensor cores, scaled like `fllm_cuda_conv2d_tap_gemm`; `pad` rows and columns of zeros in front.
// 0: computed, -1: not for this shape or card, the caller computes everything itself.
static int conv2d_s2_gemm(cudaStream_t s, int dev, float *out, const float *x, const float *w, const float *bias, int c_in, int h, int w_in, int c_out,
                          int h_out, int w_out, int pad) {
    if (c_in <= 0 || c_out <= 0 || h_out <= 0 || w_out <= 0 || fllm_exact_math() || fllm_cc() < 75) return -1;
    const size_t hw_out = (size_t)h_out * w_out, w_elems = (size_t)c_out * c_in * 9;
    if (hw_out > 0x7fffffff || (size_t)h * w_in > 0x7fffffff || hw_out * w_elems < 16384) return -1;
    const int k_dim = c_in * 9;
    constexpr size_t kColumns = (size_t)64 << 20;
    size_t piece = kColumns / ((size_t)k_dim * sizeof(__half)) & ~(size_t)63;
    if (piece > hw_out) piece = hw_out;
    if (piece == 0) return -1;
    const size_t w_bytes = (w_elems * sizeof(__half) + 255) & ~(size_t)255;
    auto *buf = static_cast<uint8_t *>(get_im2col_buf(dev, w_bytes + piece * k_dim * sizeof(__half)));
    if (!buf) return -1;
    auto *w16 = reinterpret_cast<__half *>(buf), *col = reinterpret_cast<__half *>(buf + w_bytes);
    conv_to_f16(s, w16, w, w_elems, 1.f);
    for (size_t p0 = 0; p0 < hw_out; p0 += piece) {
        const int chunk = (int)(hw_out - p0 < piece ? hw_out - p0 : piece);
        im2col_3x3_s2_kernel<<<dim3((chunk + PLANE_PIECE - 1) / PLANE_PIECE, c_in), 256, 0, s>>>(col, x, h, w_in, w_out, pad, (int)p0, chunk, 1.f / 64.f);
        if (fllm_check_launch("conv columns") != 0) return -1;
        if (fllm_cublaslt_hgemm_nn_fp32_try(s, col, chunk, w16, k_dim, out + p0, (int)hw_out, chunk, c_out, k_dim, 64.f, 0.f) != 0) return -1;
    }
    return bias ? conv2d_add_bias(s, out, bias, hw_out, c_out) : 0;
}

// Shared single-tap 2D convolution via chunked im2col + FP16 TC GEMM (fast mode) or FP32 SGEMM (exact mode).
// `w` may hold several taps, [c_out, c_in, w_kt, kh, kw]; w_dt picks one (w_kt=1, w_dt=0 for a plain 2D convolution).
// Returns 0 on success, -1 when nothing was computed (the caller takes the direct kernel), > 0 on an error in the middle.
int fllm_cuda_conv2d_tap_gemm(cudaStream_t s, int dev, float *out, size_t out_stride_hw,
                              const float *x, size_t x_c_stride, const float *w, int c_in, int h, int w_in,
                              int c_out, int kh, int kw, int pad_h, int pad_w,
                              int w_kt, int w_dt, float beta) {
    const int h_out = h + 2 * pad_h - kh + 1;
    const int w_out = w_in + 2 * pad_w - kw + 1;
    if (h_out <= 0 || w_out <= 0 || c_in <= 0 || c_out <= 0 || w_kt <= 0) return -1;
    const size_t hw_in = (size_t)h * (size_t)w_in;
    if (x_c_stride == 0) x_c_stride = hw_in;
    const size_t hw_out = (size_t)h_out * (size_t)w_out;
    if (hw_out > (size_t)0x7fffffff || out_stride_hw > (size_t)0x7fffffff) return -1;
    const int k2 = kh * kw;
    const int k_dim = c_in * k2;
    size_t start = 0;  // output pixels that the fast path finished before it had to give up: with beta = 1 they must not be added twice
    const size_t w_elems = (size_t)c_out * (size_t)k_dim;
    const auto align256 = [](size_t n) -> size_t { return (n + 255) & ~(size_t)255; };

    // Fast path: FP16->FP32 Tensor-Core GEMM (65 TFLOP/s peak / ~43 TFLOP/s measured on T4).
    // Scales input activations by 1/64 and multiplies GEMM output by alpha=64 (matches linear_half_range_dev).
    if (!fllm_exact_math() && fllm_cc() >= 75) {
        constexpr float kInvScale = 1.0f / 64.0f;
        constexpr float kAlpha = 64.0f;
        constexpr size_t kMaxFastBufBytes = (size_t)64 << 20;
        const size_t w_bytes = align256(w_elems * sizeof(__half));
        if (w_bytes < kMaxFastBufBytes) {
            // The weight of a UNet convolution (2560 -> 1280 channels: 59 MB) must not take the place of the columns: 64 pixels per product were left.
            const size_t avail_col = w_bytes > kMaxFastBufBytes / 4 ? kMaxFastBufBytes : kMaxFastBufBytes - w_bytes;
            size_t max_chunk = avail_col / ((size_t)k_dim * sizeof(__half));
            if (max_chunk > 65536) max_chunk = 65536;
            max_chunk &= ~(size_t)63;
            if (max_chunk > hw_out) max_chunk = hw_out;
            if (max_chunk >= 16) {
                // 1x1 conv with pad=0 and contiguous input can skip im2col when the whole frame fits.
                const bool direct_1x1 = (kh == 1 && kw == 1 && pad_h == 0 && pad_w == 0 && x_c_stride == hw_in);
                const size_t x_full_bytes = (size_t)k_dim * hw_out * sizeof(__half);
                const size_t col_bytes = direct_1x1 && x_full_bytes <= avail_col
                                             ? x_full_bytes
                                             : (size_t)k_dim * max_chunk * sizeof(__half);
                const size_t need_bytes = w_bytes + col_bytes;
                uint8_t *buf = static_cast<uint8_t *>(get_im2col_buf(dev, need_bytes));
                if (buf) {
                    __half *w_f16 = reinterpret_cast<__half *>(buf);
                    __half *col_f16 = reinterpret_cast<__half *>(buf + w_bytes);
                    const int wb = 256;
                    const int wg = (int)((w_elems + wb - 1) / wb);
                    const bool same_3x3 = kh == 3 && kw == 3 && pad_h == 1 && pad_w == 1 && w_in % 4 == 0 && w_in <= COL_MAX_W && x_c_stride % 4 == 0 &&
                                          reinterpret_cast<uintptr_t>(x) % 16 == 0;
                    if (w_kt == 1) {
                        conv_to_f16(s, w_f16, w, w_elems, 1.0f);
                    } else {
                        conv_tap_w_f32_to_f16_kernel<<<wg, wb, 0, s>>>(w_f16, w, c_out, c_in, k2, w_kt, w_dt);
                    }
                    if (cudaGetLastError() == cudaSuccess) {
                        if (direct_1x1 && x_full_bytes <= avail_col) {
                            const size_t x_elems = (size_t)k_dim * hw_out;
                            conv_to_f16(s, col_f16, x, x_elems, kInvScale);
                            if (cudaGetLastError() == cudaSuccess &&
                                fllm_cublaslt_hgemm_nn_fp32_try(s, col_f16, (int)hw_out, w_f16, k_dim,
                                                                out, (int)out_stride_hw, (int)hw_out, c_out, k_dim,
                                                                kAlpha, beta) == 0) {
                                return 0;
                            }
                        } else {
                            bool ok = true;
                            for (size_t p0 = 0; p0 < hw_out; p0 += max_chunk) {
                                const int chunk = (int)((hw_out - p0 < max_chunk) ? (hw_out - p0) : max_chunk);
                                if (same_3x3)
                                    im2col_3x3_same_kernel<<<dim3((chunk + COL_PIECE - 1) / COL_PIECE, c_in), 256, 0, s>>>(col_f16, x, x_c_stride, h, w_in, (int)p0, chunk,
                                                                                                                         kInvScale);
                                else
                                    im2col_nchw_chunk_f16_kernel<<<k_dim, 256, 0, s>>>(
                                        col_f16, x, x_c_stride, c_in, h, w_in, kh, kw, pad_h, pad_w,
                                        w_out, (int)p0, chunk, kInvScale);
                                if (fllm_check_launch("conv columns") != 0) {
                                    ok = false;
                                    break;
                                }
                                float *out_chunk = out + p0;
                                if (fllm_cublaslt_hgemm_nn_fp32_try(s, col_f16, chunk, w_f16, k_dim,
                                                                    out_chunk, (int)out_stride_hw, chunk, c_out, k_dim,
                                                                    kAlpha, beta) != 0) {
                                    ok = false;
                                    break;
                                }
                                start = p0 + chunk;
                            }
                            if (ok) return 0;
                        }
                    }
                }
            }
        }
    }

    // Exact / fallback FP32 path: chunked im2col (<= 128 MiB) + cublasLt SGEMM or tiled shared-memory GEMM.
    // (-1 lets the caller compute everything itself, which is right only while nothing was written)
    const int give_up = start == 0 ? -1 : fllm_set_error("conv2d: the product failed after %zu of %zu pixels", start, hw_out);
    if (pad_h != pad_w || x_c_stride != hw_in) return give_up;
    const int pad = pad_h;
    const bool direct_1x1 = (kh == 1 && kw == 1 && pad == 0 && w_kt == 1);
    if (direct_1x1) {
        const int lda = (int)hw_out, m = (int)(hw_out - start);
        x += start;
        out += start;
        if (fllm_cublaslt_sgemm_nn_try(s, x, lda, w, c_in, out, (int)out_stride_hw, m, c_out, c_in, beta) != 0) {
            dim3 block(16, 16);
            dim3 grid((m + 15) / 16, (c_out + 15) / 16);
            conv2d_gemm_tiled_kernel<<<grid, block, 0, s>>>(
                x, lda, w, c_in, out, (int)out_stride_hw, m, c_out, c_in, beta);
            if (cudaGetLastError() != cudaSuccess) return give_up;
        }
        return 0;
    }

    constexpr size_t kMaxColBytes = (size_t)128 << 20;
    const size_t w_f32_bytes = (w_kt == 1) ? 0 : align256(w_elems * sizeof(float));
    if (w_f32_bytes >= kMaxColBytes) return give_up;
    const size_t avail = kMaxColBytes - w_f32_bytes;
    size_t max_chunk = avail / ((size_t)k_dim * sizeof(float));
    if (max_chunk > 32768) max_chunk = 32768;
    if (max_chunk < 256) max_chunk = 256;
    if (max_chunk > hw_out) max_chunk = hw_out;
    const size_t col_bytes = (size_t)k_dim * max_chunk * sizeof(float);
    uint8_t *buf = static_cast<uint8_t *>(get_im2col_buf(dev, w_f32_bytes + col_bytes));
    if (!buf) return give_up;
    const float *w_use = w;
    if (w_kt != 1) {
        float *w_pack = reinterpret_cast<float *>(buf);
        const int wb = 256;
        const int wg = (int)((w_elems + wb - 1) / wb);
        conv_tap_w_f32_pack_kernel<<<wg, wb, 0, s>>>(w_pack, w, c_out, c_in, k2, w_kt, w_dt);
        if (cudaGetLastError() != cudaSuccess) return give_up;
        w_use = w_pack;
    }
    float *col = reinterpret_cast<float *>(buf + w_f32_bytes);
    for (size_t p0 = start; p0 < hw_out; p0 += max_chunk) {
        const int chunk = (int)((hw_out - p0 < max_chunk) ? (hw_out - p0) : max_chunk);
        const size_t col_elems = (size_t)k_dim * (size_t)chunk;
        const int ib = 256;
        const int ig = (int)((col_elems + ib - 1) / ib);
        im2col_nchw_chunk_kernel<<<ig, ib, 0, s>>>(
            col, x, c_in, h, w_in, kh, kw, pad, w_out, (int)p0, chunk);
        if (cudaGetLastError() != cudaSuccess) return p0 == 0 ? -1 : fllm_set_error("conv2d: im2col failed after %zu of %zu pixels", p0, hw_out);
        float *out_chunk = out + p0;
        if (fllm_cublaslt_sgemm_nn_try(s, col, chunk, w_use, k_dim, out_chunk, (int)out_stride_hw,
                                       chunk, c_out, k_dim, beta) != 0) {
            dim3 block(16, 16);
            dim3 grid((chunk + 15) / 16, (c_out + 15) / 16);
            conv2d_gemm_tiled_kernel<<<grid, block, 0, s>>>(
                col, chunk, w_use, k_dim, out_chunk, (int)out_stride_hw, chunk, c_out, k_dim, beta);
            if (cudaGetLastError() != cudaSuccess) return p0 == 0 ? -1 : fllm_set_error("conv2d: the product failed after %zu of %zu pixels", p0, hw_out);
        }
    }
    return 0;
}

extern "C" {

int fllm_cuda_attn_encoder_causal(FllmStream *st, const float *q, const float *k, const float *v, float *out,
                                  int seq_len, int heads, int kv_heads, int head_dim, float scale,
                                  const uint8_t *valid_mask_host, int has_mask) {
    PREP(st);
    const uint8_t *d_mask = nullptr;
    if (has_mask && valid_mask_host != nullptr && seq_len > 0) {
        void *tmp = nullptr;
        if (int e = stage(st, 4, valid_mask_host, (size_t)seq_len, &tmp)) return e;
        d_mask = static_cast<const uint8_t *>(tmp);
    }
    const int total = seq_len * heads;
    if (total == 0) return 0;
    if (head_dim <= 512) {
        constexpr int WARPS = 4;
        const int block = WARPS * FLLM_WARP;
        const int grid = (total + WARPS - 1) / WARPS;
        attn_encoder_causal_warp_kernel<<<grid, block, 0, st->s>>>(
            q, k, v, out, seq_len, heads, kv_heads, head_dim, scale, d_mask, has_mask);
    } else {
        const int block = 128;
        const int grid = (total + block - 1) / block;
        attn_encoder_causal_kernel<<<grid, block, 0, st->s>>>(
            q, k, v, out, seq_len, heads, kv_heads, head_dim, scale, d_mask, has_mask);
    }
    CHECK(cudaGetLastError(), "attn_encoder_causal");
    return 0;
}

int fllm_cuda_adaln_modulate(FllmStream *st, float *out, const float *x, const float *scale, int rows, int dim) {
    PREP(st);
    const size_t total = (size_t)rows * dim;
    if (total == 0) return 0;
    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    adaln_modulate_kernel<<<grid, block, 0, st->s>>>(out, x, scale, total, dim);
    CHECK(cudaGetLastError(), "adaln_modulate");
    return 0;
}

int fllm_cuda_norm_then(FllmStream *st, const float *x, const float *w, const float *a, const float *b, float *out, int rows, int cols, float eps,
                        int layer_norm, int gate_mode) {
    PREP(st);
    return fllm_norm_then_launch(st->s, x, w, a, b, out, rows, cols, eps, layer_norm != 0, gate_mode);
}

int fllm_cuda_norm_rope(FllmStream *st, const float *q, const float *k, const float *qw, const float *kw, float *q_out, float *k_out,
                        const int32_t *positions, int rows, const float *cs, const float *sn, int heads, int dim, float eps) {
    const uintptr_t vec = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(qw) | reinterpret_cast<uintptr_t>(kw) |
                          reinterpret_cast<uintptr_t>(q_out) | reinterpret_cast<uintptr_t>(k_out);
    if (vec % 16 != 0 || (reinterpret_cast<uintptr_t>(cs) | reinterpret_cast<uintptr_t>(sn)) % 8 != 0 || dim % 4 != 0 || dim > 128) return -1;
    PREP(st);
    void *d = nullptr;
    if (int e = stage(st, 0, positions, (size_t)rows * sizeof(int32_t), &d)) return e;
    const int32_t *pos = static_cast<const int32_t *>(d);
    if (int e = fllm_norm_rope_launch(st->s, q, qw, q_out, pos, cs, sn, rows, heads, dim, eps)) return e;
    return fllm_norm_rope_launch(st->s, k, kw, k_out, pos, cs, sn, rows, heads, dim, eps);
}

int fllm_cuda_concat_gelu(FllmStream *st, const float *a, const float *b, float *out, int rows, int a_cols, int b_cols) {
    PREP(st);
    return fllm_concat_gelu_launch(st->s, a, b, out, rows, a_cols, b_cols);
}

int fllm_cuda_tanh_gate_residual(FllmStream *st, float *x, const float *branch, const float *gate, int rows, int dim) {
    PREP(st);
    const size_t total = (size_t)rows * dim;
    if (total == 0) return 0;
    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    tanh_gate_residual_kernel<<<grid, block, 0, st->s>>>(x, branch, gate, total, dim);
    CHECK(cudaGetLastError(), "tanh_gate_residual");
    return 0;
}

int fllm_cuda_conv2d_nchw(FllmStream *st, float *out, const float *x, const float *weight, const float *bias,
                          int c_in, int h, int w, int c_out, int kh, int kw, int pad) {
    PREP(st);
    const int h_out = h + 2 * pad - kh + 1;
    const int w_out = w + 2 * pad - kw + 1;
    const size_t hw_out = (size_t)h_out * w_out;
    const size_t total = (size_t)c_out * hw_out;
    if (total == 0) return 0;
    const int k_dim = c_in * kh * kw;
    const size_t work = total * (size_t)k_dim;

    const int rc = work >= 16384 && h_out > 0 && w_out > 0
                       ? fllm_cuda_conv2d_tap_gemm(st->s, st->dev, out, hw_out, x, 0, weight, c_in, h, w, c_out, kh, kw, pad, pad, 1, 0, 0.0f)
                       : -1;
    if (rc > 0) return rc;
    if (rc == 0) {
        return conv2d_add_bias(st->s, out, bias, hw_out, c_out);
    }

    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    conv2d_nchw_kernel<<<grid, block, 0, st->s>>>(
        out, x, weight, bias, c_in, h, w, c_out, kh, kw, pad, h_out, w_out);
    CHECK(cudaGetLastError(), "conv2d_nchw");
    return 0;
}

int fllm_cuda_group_norm_nchw(FllmStream *st, float *out, const float *x, const float *weight, const float *bias,
                              int c, int h, int w, int num_groups, float eps, int silu) {
    PREP(st);
    if (num_groups <= 0 || c < num_groups || h <= 0 || w <= 0) return 0;
    const int cpg = c / num_groups, hw = h * w;
    const size_t n = (size_t)cpg * hw;
    const int pieces = (int)((n + GN_PIECE - 1) / GN_PIECE);
    // (the scratch of the convolutions: every kernel of this stream that used it is done when these run)
    const size_t sums_bytes = (size_t)pieces * num_groups * sizeof(double2);
    auto *sums = static_cast<double2 *>(get_im2col_buf(st->dev, sums_bytes + num_groups * sizeof(float2)));
    if (!sums) return fllm_set_error("group_norm_nchw: no memory for the sums");
    auto *stats = reinterpret_cast<float2 *>(reinterpret_cast<uint8_t *>(sums) + sums_bytes);
    const bool vec = hw % 4 == 0 && (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) % 16 == 0;
    const dim3 by_piece(pieces, num_groups), by_channel((hw + 16383) / 16384, cpg * num_groups);
    if (vec) group_norm_sums_kernel<true><<<by_piece, 256, 0, st->s>>>(x, sums, n);
    else group_norm_sums_kernel<false><<<by_piece, 256, 0, st->s>>>(x, sums, n);
    group_norm_stats_kernel<<<num_groups, 256, 0, st->s>>>(sums, stats, pieces, n, eps);
    if (vec && silu) group_norm_apply_kernel<true, true><<<by_channel, 256, 0, st->s>>>(out, x, weight, bias, stats, cpg, hw);
    else if (vec) group_norm_apply_kernel<true, false><<<by_channel, 256, 0, st->s>>>(out, x, weight, bias, stats, cpg, hw);
    else if (silu) group_norm_apply_kernel<false, true><<<by_channel, 256, 0, st->s>>>(out, x, weight, bias, stats, cpg, hw);
    else group_norm_apply_kernel<false, false><<<by_channel, 256, 0, st->s>>>(out, x, weight, bias, stats, cpg, hw);
    return fllm_check_launch("group norm");
}

int fllm_cuda_upsample_nearest_2x(FllmStream *st, float *out, const float *x, int c, int h, int w) {
    PREP(st);
    if (c <= 0 || h <= 0 || w <= 0) return 0;
    upsample_nearest_2x_kernel<<<dim3((h * w + PLANE_PIECE - 1) / PLANE_PIECE, c), 256, 0, st->s>>>(out, x, h, w);
    return fllm_check_launch("upsample_nearest_2x");
}

int fllm_cuda_copy_range(FllmStream *st, void *dst, size_t dst_off, const void *src, size_t src_off, size_t len) {
    PREP(st);
    if (len == 0) return 0;
    CHECK(cudaMemcpyAsync(static_cast<uint8_t *>(dst) + dst_off,
                          static_cast<const uint8_t *>(src) + src_off,
                          len,
                          cudaMemcpyDeviceToDevice,
                          st->s),
          "copy_range");
    return fllm_check_launch("copy_range");
}

int fllm_cuda_transpose_2d(FllmStream *st, float *out, const float *x, int rows, int cols) {
    PREP(st);
    const size_t total = (size_t)rows * cols;
    if (total == 0) return 0;
    if (rows % 4 == 0 && cols % 4 == 0 && (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) % 16 == 0) {
        const int tiles = (cols + 31) / 32;
        transpose_2d_tiles_kernel<<<dim3((tiles + 3) / 4, (rows + 31) / 32), 256, 0, st->s>>>(out, x, rows, cols);
        return fllm_check_launch("transpose_2d");
    }
    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    transpose_2d_kernel<<<grid, block, 0, st->s>>>(out, x, rows, cols);
    return fllm_check_launch("transpose_2d");
}

}  // extern "C"

namespace {

constexpr int L1_BLOCKS = 1024;

// Per block the sums of |a - b| and |b| over every gridDim.x-th group of 256 values; the host adds the blocks up.
// Each thread adds few values in FP32 (64 for 16.8 million), the partial sums are FP64.
__global__ void __launch_bounds__(256) relative_l1_kernel(double *out, const float *a, const float *b, size_t n) {
    __shared__ double s[256][2];
    const int tid = threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256;
    float diff = 0.f, base = 0.f;
    for (size_t i = (size_t)blockIdx.x * 256 + tid; i < n; i += stride) {
        const float y = b[i];
        diff += fabsf(a[i] - y);
        base += fabsf(y);
    }
    s[tid][0] = diff;
    s[tid][1] = base;
    __syncthreads();
    for (int half = 128; half > 0; half >>= 1) {
        if (tid < half) {
            s[tid][0] += s[tid + half][0];
            s[tid][1] += s[tid + half][1];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x * 2] = s[0][0];
        out[blockIdx.x * 2 + 1] = s[0][1];
    }
}

__global__ void row_add_broadcast_kernel(float *x, const float *bias, size_t total, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] += bias[i % (size_t)dim];
}

__global__ void row_gate_residual_kernel(float *x, const float *branch, const float *gate, size_t total, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] += gate[i % (size_t)dim] * branch[i];
}

__global__ void quick_gelu_kernel(float *out, const float *x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    out[i] = v / (1.0f + expf(-1.702f * v));
}

__global__ void attn_bias_warp_kernel(
    const float *q, const float *k, const float *v, const float *bias, float *out,
    int seq_len, int heads, int kv_heads, int head_dim, float scale) {
    const int warp_global = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) / FLLM_WARP);
    const int lane = threadIdx.x % FLLM_WARP;
    const int total = seq_len * heads;
    if (warp_global >= total) return;

    const int qi = warp_global / heads;
    const int h = warp_global - qi * heads;
    const int kh = h / (heads / kv_heads);
    const size_t q_base = ((size_t)qi * heads + h) * head_dim;
    const size_t kv_stride = (size_t)kv_heads * head_dim;
    const size_t kh_off = (size_t)kh * head_dim;
    const float *b_row = bias + ((size_t)h * seq_len + qi) * seq_len;
    const float scale_log2 = scale * IMG_LOG2E;

    constexpr int REGS = (512 + FLLM_WARP - 1) / FLLM_WARP;
    float q_reg[REGS];
    float acc[REGS];
    #pragma unroll
    for (int i = 0; i < REGS; ++i) {
        const int d = i * FLLM_WARP + lane;
        q_reg[i] = (d < head_dim) ? (q[q_base + d] * scale_log2) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -1e38f;
    bool has_m = false;
    float l = 0.0f;
    for (int ki = 0; ki < seq_len; ++ki) {
        const float *k_vec = k + (size_t)ki * kv_stride + kh_off;
        float dot = 0.0f;
        for (int i = 0; i < (head_dim + FLLM_WARP - 1) / FLLM_WARP; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < head_dim) dot += q_reg[i] * k_vec[d];
        }
        const float s = warp_sum(dot) + b_row[ki] * IMG_LOG2E;
        const float m_new = has_m ? fmaxf(m, s) : s;
        const float alpha = has_m ? exp2f(m - m_new) : 0.0f;
        const float beta = exp2f(s - m_new);
        l = l * alpha + beta;
        const float *v_vec = v + (size_t)ki * kv_stride + kh_off;
        for (int i = 0; i < (head_dim + FLLM_WARP - 1) / FLLM_WARP; ++i) {
            const int d = i * FLLM_WARP + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * v_vec[d];
        }
        m = m_new;
        has_m = true;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float *dst = out + q_base;
    for (int i = 0; i < (head_dim + FLLM_WARP - 1) / FLLM_WARP; ++i) {
        const int d = i * FLLM_WARP + lane;
        if (d < head_dim) dst[d] = acc[i] * inv_l;
    }
}

__global__ void attn_bias_kernel(
    const float *q, const float *k, const float *v, const float *bias, float *out,
    int seq_len, int heads, int kv_heads, int head_dim, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * heads) return;
    const int qi = idx / heads;
    const int h = idx - qi * heads;
    const int gqa = heads / kv_heads;
    const int kh = h / gqa;
    const float *q_vec = q + ((size_t)qi * heads + h) * head_dim;
    const float *b_row = bias + ((size_t)h * seq_len + qi) * seq_len;
    float *dst = out + ((size_t)qi * heads + h) * head_dim;

    float max_s = -1e38f;
    bool has_max = false;
    for (int ki = 0; ki < seq_len; ++ki) {
        const float *k_vec = k + ((size_t)ki * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_vec[d] * k_vec[d];
        const float s = dot * scale + b_row[ki];
        if (!has_max || s > max_s) {
            max_s = s;
            has_max = true;
        }
    }
    if (!has_max) {
        for (int d = 0; d < head_dim; ++d) dst[d] = 0.0f;
        return;
    }
    float sum_exp = 0.0f;
    for (int d = 0; d < head_dim; ++d) dst[d] = 0.0f;
    for (int ki = 0; ki < seq_len; ++ki) {
        const float *k_vec = k + ((size_t)ki * kv_heads + kh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_vec[d] * k_vec[d];
        const float p = expf(dot * scale + b_row[ki] - max_s);
        sum_exp += p;
        const float *v_vec = v + ((size_t)ki * kv_heads + kh) * head_dim;
        for (int d = 0; d < head_dim; ++d) dst[d] += p * v_vec[d];
    }
    const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int d = 0; d < head_dim; ++d) dst[d] *= inv;
}

}  // namespace

extern "C" {

int fllm_cuda_relative_l1(FllmStream *st, const float *a, const float *b, size_t n, float *host_out) {
    PREP(st);
    if (n == 0) return fllm_set_error("relative_l1: empty input");
    if (!st->l1_out) CHECK(cudaMalloc(&st->l1_out, 2 * L1_BLOCKS * sizeof(double)), "cudaMalloc(relative_l1)");
    const size_t groups = (n + 255) / 256;
    const int grid = groups < (size_t)L1_BLOCKS ? (int)groups : L1_BLOCKS;
    relative_l1_kernel<<<grid, 256, 0, st->s>>>(st->l1_out, a, b, n);
    CHECK(cudaGetLastError(), "relative_l1");
    double part[2 * L1_BLOCKS];
    CHECK(cudaMemcpyAsync(part, st->l1_out, (size_t)grid * 2 * sizeof(double), cudaMemcpyDeviceToHost, st->s), "relative_l1 download");
    CHECK(cudaStreamSynchronize(st->s), "relative_l1 sync");
    double diff = 0.0, base = 0.0;
    for (int i = 0; i < grid; ++i) {
        diff += part[2 * i];
        base += part[2 * i + 1];
    }
    *host_out = (float)(diff / base);
    return 0;
}

int fllm_cuda_row_add_broadcast(FllmStream *st, float *x, const float *bias, int rows, int dim) {
    PREP(st);
    const size_t total = (size_t)rows * dim;
    if (total == 0) return 0;
    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    row_add_broadcast_kernel<<<grid, block, 0, st->s>>>(x, bias, total, dim);
    CHECK(cudaGetLastError(), "row_add_broadcast");
    return 0;
}

int fllm_cuda_row_gate_residual(FllmStream *st, float *x, const float *branch, const float *gate, int rows, int dim) {
    PREP(st);
    const size_t total = (size_t)rows * dim;
    if (total == 0) return 0;
    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    row_gate_residual_kernel<<<grid, block, 0, st->s>>>(x, branch, gate, total, dim);
    CHECK(cudaGetLastError(), "row_gate_residual");
    return 0;
}

int fllm_cuda_quick_gelu(FllmStream *st, float *out, const float *x, size_t n) {
    PREP(st);
    if (n == 0) return 0;
    const int block = 256;
    const int grid = (int)((n + block - 1) / block);
    quick_gelu_kernel<<<grid, block, 0, st->s>>>(out, x, n);
    CHECK(cudaGetLastError(), "quick_gelu");
    return 0;
}

int fllm_cuda_attn_bias(FllmStream *st, float *out, const float *q, const float *k, const float *v,
                        const float *bias, int seq_len, int heads, int kv_heads, int head_dim, float scale) {
    PREP(st);
    const int total = seq_len * heads;
    if (total == 0) return 0;
    if (head_dim <= 512) {
        constexpr int WARPS = 4;
        const int block = WARPS * FLLM_WARP;
        const int grid = (total + WARPS - 1) / WARPS;
        attn_bias_warp_kernel<<<grid, block, 0, st->s>>>(q, k, v, bias, out, seq_len, heads, kv_heads, head_dim, scale);
    } else {
        const int block = 128;
        const int grid = (total + block - 1) / block;
        attn_bias_kernel<<<grid, block, 0, st->s>>>(q, k, v, bias, out, seq_len, heads, kv_heads, head_dim, scale);
    }
    CHECK(cudaGetLastError(), "attn_bias");
    return 0;
}

int fllm_cuda_wan_rope_3d(FllmStream *st, float *x, const float *cos_t, const float *sin_t,
                          int tokens, int heads, int head_dim) {
    PREP(st);
    return fllm_wan_rope_3d_launch(st->s, x, cos_t, sin_t, tokens, heads, head_dim);
}

int fllm_cuda_wan_attn_cross(FllmStream *st, float *out, const float *q, const float *k, const float *v,
                             int q_len, int kv_len, int heads, int kv_heads, int head_dim, float scale) {
    PREP(st);
    if (int e = reserve_enc_ws(st, fllm_attn_cross_ws_bytes(kv_len, heads, kv_heads, head_dim))) return e;
    const int rc = fllm_attn_cross_launch(st->s, q, k, v, out, q_len, kv_len, heads, kv_heads, head_dim, scale, st->enc_ws, st->enc_ws_bytes);
    return rc == -1 ? fllm_wan_attn_cross_launch(st->s, q, k, v, out, q_len, kv_len, heads, kv_heads, head_dim, scale) : rc;
}

int fllm_cuda_wan_rms_norm_channel(FllmStream *st, float *out, const float *x, const float *gamma,
                                   int channels, int spatial, float eps) {
    PREP(st);
    return fllm_wan_rms_norm_channel_launch(st->s, x, gamma, out, channels, spatial, eps);
}

int fllm_cuda_wan_modulate_token(FllmStream *st, float *out, const float *x, const float *scale,
                                 const float *shift, size_t count) {
    PREP(st);
    return fllm_wan_modulate_token_launch(st->s, out, x, scale, shift, count);
}

int fllm_cuda_wan_gate_residual_token(FllmStream *st, float *x, const float *branch, const float *gate,
                                      size_t count) {
    PREP(st);
    return fllm_wan_gate_residual_token_launch(st->s, x, branch, gate, count);
}

int fllm_cuda_wan_conv2d_s2_pad0101(FllmStream *st, float *out, const float *x, const float *weight,
                                    const float *bias, int c_in, int h, int w, int c_out) {
    PREP(st);
    if (h >= 2 && w >= 2)
        if (const int rc = conv2d_s2_gemm(st->s, st->dev, out, x, weight, bias, c_in, h, w, c_out, h / 2, w / 2, 0); rc != -1) return rc;
    return fllm_wan_conv2d_s2_pad0101_launch(st->s, out, x, weight, bias, c_in, h, w, c_out);
}

int fllm_cuda_conv2d_s2_pad1(FllmStream *st, float *out, const float *x, const float *weight,
                             const float *bias, int c_in, int h, int w, int c_out) {
    PREP(st);
    if (const int rc = conv2d_s2_gemm(st->s, st->dev, out, x, weight, bias, c_in, h, w, c_out, (h + 1) / 2, (w + 1) / 2, 1); rc != -1) return rc;
    return fllm_conv2d_s2_pad1_launch(st->s, out, x, weight, bias, c_in, h, w, c_out);
}

int fllm_cuda_wan_dup_up_3d(FllmStream *st, float *out, const float *x,
                            int in_c, int out_c, int h, int w, int ft, int fs, int df) {
    PREP(st);
    return fllm_wan_dup_up_3d_launch(st->s, out, x, in_c, out_c, h, w, ft, fs, df);
}

int fllm_cuda_wan_avg_down_3d(FllmStream *st, float *out, const float *x,
                              int in_c, int out_c, int t, int h, int w, int ft, int fs) {
    PREP(st);
    return fllm_wan_avg_down_3d_launch(st->s, out, x, in_c, out_c, t, h, w, ft, fs);
}

}  // extern "C"
