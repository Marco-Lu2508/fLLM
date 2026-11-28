// The engine entry point fllm_mmvq_try (mmvq.cu) for 1..16 tokens of Q4_K on a Turing card: the int8 tensor-core path (qmma_small.cu) against the dp4a kernels of mmvq.cu
// (FLLM_CUDA_NO_QS=1 as environment of the run switches the new path off for the reference row).
// Build from rust/engine/cuda:  nvcc -arch=sm_75 -O3 -std=c++17 -I. -w ../../../scripts/cuda_microbench/bench_try.cu -o /tmp/bench_try
#include "qgemm4k.cu"
#include "mmvq.cu"
#include "qmma_small.cu"

int fllm_smem_limit() { return 64 * 1024; }
int fllm_cc() { return 75; }
bool fllm_exact_math() { return false; }
thread_local bool fllm_glu_half = false;
thread_local bool fllm_x16_reuse = false, fllm_x16_filled = false;
thread_local bool fllm_x8_reuse = false, fllm_x8_filled = false;
thread_local const float *fllm_glu_up = nullptr;
int fllm_check_launch(const char *) { return 0; }
int fllm_set_error(const char *, ...) { return -1; }
void fllm_quantize_x8_glu_launch(cudaStream_t, const void *, const void *, int, int8_t *, float2 *, size_t, bool) {}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static float frand() { return (float)rand() / RAND_MAX * 2.f - 1.f; }

int main() {
    cudaStream_t s;
    cudaStreamCreate(&s);
    const int shapes[3][2] = {{8960, 1536}, {1536, 8960}, {1536, 1536}};
    const size_t scratch_bytes = 8u << 20;  // like the activation scratch of the engine
    void *scratch;
    cudaMalloc(&scratch, scratch_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    srand(5);
    for (auto &sh : shapes) {
        const int rows = sh[0], cols = sh[1], nsb = cols / 256;
        const size_t wbytes = (size_t)rows * nsb * 144;
        std::vector<uint8_t> hw(wbytes);
        for (int r = 0; r < rows * nsb; r++) {
            uint8_t *p = hw.data() + (size_t)r * 144;
            const unsigned short d = __half_as_ushort(__float2half(0.004f * (1.f + 0.5f * frand())));
            const unsigned short dm = __half_as_ushort(__float2half(0.003f * (1.f + 0.5f * frand())));
            memcpy(p, &d, 2);
            memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 144; i++) p[i] = (uint8_t)(rand() & 0xff);
        }
        uint8_t *W;
        cudaMalloc(&W, wbytes);
        cudaMemcpy(W, hw.data(), wbytes, cudaMemcpyHostToDevice);
        std::vector<float> hx(16 * (size_t)cols), hb(rows);
        for (auto &v : hx) v = frand();
        for (auto &v : hb) v = frand();
        float *X, *Y, *bias;
        cudaMalloc(&X, hx.size() * 4);
        cudaMalloc(&Y, (size_t)16 * rows * 4);
        cudaMalloc(&bias, rows * 4);
        cudaMemcpy(X, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(bias, hb.data(), rows * 4, cudaMemcpyHostToDevice);
        printf("shape %d x %d (%.2f MB)  [limit of the new path: %d tokens]\n", rows, cols, wbytes / 1e6, fllm_qs_maxb(KIND_Q4_K));
        for (int batch : {1, 2, 4, 5, 6, 8, 12, 16}) {
            std::vector<float> ref((size_t)batch * rows), got((size_t)batch * rows);
            // reference: the dp4a kernels, 4 tokens at a time, on the same quantized activations
            const size_t groups = (size_t)batch * cols / 32;
            int8_t *xq = (int8_t *)scratch;
            float2 *xs = (float2 *)((char *)scratch + (((size_t)batch * cols + 255) & ~size_t(255)));
            quantize_x8_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(X, xq, xs, groups);
            for (int b0 = 0; b0 < batch; b0 += 4) {
                const int n = batch - b0 < 4 ? batch - b0 : 4;
                mmvq_run<KIND_Q4_K>(s, W, xq + (size_t)b0 * cols, xs + (size_t)b0 * (cols / 32), Y + (size_t)b0 * rows, bias, rows, cols, n);
            }
            cudaMemcpy(ref.data(), Y, ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemset(Y, 0, (size_t)16 * rows * 4);
            const int ok = fllm_mmvq_try(s, W, KIND_Q4_K, X, Y, bias, rows, cols, batch, scratch, scratch_bytes);
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), Y, got.size() * 4, cudaMemcpyDeviceToHost);
            double maxd = 0, sumsq = 0;
            for (size_t i = 0; i < ref.size(); i++) { maxd = fmax(maxd, fabs((double)ref[i] - got[i])); sumsq += (double)ref[i] * ref[i]; }
            for (int i = 0; i < 5; i++) fllm_mmvq_try(s, W, KIND_Q4_K, X, Y, bias, rows, cols, batch, scratch, scratch_bytes);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 100; i++) fllm_mmvq_try(s, W, KIND_Q4_K, X, Y, bias, rows, cols, batch, scratch, scratch_bytes);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            // the GEMM the engine used for these batches before (qgemm4k.cu, FP16 mma, Turing tile)
            double us_old = -1;
            if (batch >= 2) {
                for (int i = 0; i < 5; i++) fllm_qgemm4k_try(s, W, X, Y, bias, rows, cols, batch, scratch, scratch_bytes);
                cudaEventRecord(e0, s);
                for (int i = 0; i < 100; i++) fllm_qgemm4k_try(s, W, X, Y, bias, rows, cols, batch, scratch, scratch_bytes);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms2;
                cudaEventElapsedTime(&ms2, e0, e1);
                us_old = ms2 * 10.0;
            }
            printf("  batch %2d: %s  fllm_mmvq_try %6.1f us (%4.0f GB/s)  err max/rms %.1e   qgemm4k %6.1f us\n", batch, ok ? "declined" : "ok      ", ms * 10.0,
                   wbytes / (ms * 10.0 * 1e-6) / 1e9, maxd / sqrt(sumsq / ref.size()), us_old);
        }
        cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(bias);
    }
    return 0;
}
