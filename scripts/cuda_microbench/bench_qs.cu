// Correctness and speed of the int8 tensor-core small-batch kernels (qmma_small.cu) against the dp4a kernels of mmvq.cu on the same int8 activations.
// Build from rust/engine/cuda:  nvcc -arch=sm_75 -O3 -std=c++17 -I. -w ../../../scripts/cuda_microbench/bench_qs.cu -o /tmp/bench_qs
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
    const int shapes[4][2] = {{8960, 1536}, {1536, 8960}, {1536, 1536}, {256, 1536}};
    const int batches[] = {1, 2, 3, 4, 5, 8, 12, 16, 24, 32};
    float *part;
    const size_t part_bytes = 64u << 20;
    cudaMalloc(&part, part_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    srand(7);
    for (auto &sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        const int nsb = cols / 256;
        const size_t wbytes = (size_t)rows * nsb * 144;
        std::vector<uint8_t> hw(wbytes);
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < nsb; b++) {
                uint8_t *p = hw.data() + ((size_t)r * nsb + b) * 144;
                const unsigned short d = __half_as_ushort(__float2half(0.004f * (1.f + 0.5f * frand())));
                const unsigned short dm = __half_as_ushort(__float2half(0.003f * (1.f + 0.5f * frand())));
                memcpy(p, &d, 2);
                memcpy(p + 2, &dm, 2);
                for (int i = 4; i < 144; i++) p[i] = (uint8_t)(rand() & 0xff);
            }
        uint8_t *W;
        cudaMalloc(&W, wbytes);
        cudaMemcpy(W, hw.data(), wbytes, cudaMemcpyHostToDevice);
        printf("shape %d x %d, weights %.2f MB\n", rows, cols, wbytes / 1e6);
        const int maxb = 32;
        std::vector<float> hx((size_t)maxb * cols);
        for (auto &v : hx) v = frand();
        float *xf;
        cudaMalloc(&xf, hx.size() * 4);
        cudaMemcpy(xf, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        int8_t *xq;
        float2 *xs;
        cudaMalloc(&xq, (size_t)maxb * cols);
        cudaMalloc(&xs, (size_t)maxb * (cols / 32) * sizeof(float2));
        const size_t groups = (size_t)maxb * cols / 32;
        qs_quant_kernel<<<(unsigned)((groups * 32 + 255) / 256), 256, 0, s>>>(xf, xq, xs, groups);
        float *Yref, *Ynew;
        cudaMalloc(&Yref, (size_t)maxb * rows * 4);
        cudaMalloc(&Ynew, (size_t)maxb * rows * 4);
        // pure read of the same bytes: the ceiling
        {
            float *o;
            cudaMalloc(&o, 4);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 100; i++) cudaMemcpyAsync(Ynew, W, 0, cudaMemcpyDeviceToDevice, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            cudaFree(o);
        }
        for (int batch : batches) {
            for (int b0 = 0; b0 < batch; b0 += 4) {
                const int n = batch - b0 < 4 ? batch - b0 : 4;
                mmvq_run<KIND_Q4_K>(s, W, xq + (size_t)b0 * cols, xs + (size_t)b0 * (cols / 32), Yref + (size_t)b0 * rows, nullptr, rows, cols, n);
            }
            cudaMemset(Ynew, 0, (size_t)maxb * rows * 4);
            const int ok = fllm_qs_q4k_run(s, W, xq, xs, Ynew, nullptr, rows, cols, batch, part, part_bytes);
            cudaStreamSynchronize(s);
            std::vector<float> a((size_t)batch * rows), b((size_t)batch * rows);
            cudaMemcpy(a.data(), Yref, a.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), Ynew, b.size() * 4, cudaMemcpyDeviceToHost);
            double maxd = 0, maxr = 0, sumsq = 0;
            for (size_t i = 0; i < a.size(); i++) {
                maxd = fmax(maxd, fabs((double)a[i] - b[i]));
                maxr = fmax(maxr, fabs((double)a[i]));
                sumsq += (double)a[i] * a[i];
            }
            const double rms = sqrt(sumsq / a.size());
            // time the new kernel
            for (int i = 0; i < 5; i++) fllm_qs_q4k_run(s, W, xq, xs, Ynew, nullptr, rows, cols, batch, part, part_bytes);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 100; i++) fllm_qs_q4k_run(s, W, xq, xs, Ynew, nullptr, rows, cols, batch, part, part_bytes);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = ms * 10.0;
            // time the reference (dp4a) for up to 4 tokens
            double us_ref = -1;
            if (batch <= 4) {
                for (int i = 0; i < 5; i++) mmvq_run<KIND_Q4_K>(s, W, xq, xs, Yref, nullptr, rows, cols, batch);
                cudaEventRecord(e0, s);
                for (int i = 0; i < 100; i++) mmvq_run<KIND_Q4_K>(s, W, xq, xs, Yref, nullptr, rows, cols, batch);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                us_ref = ms * 10.0;
            }
            printf("  batch %2d: new %6.1fus %4.0fGB/s  err max/rms %.2e (ref rms %.3g)%s", batch, us, wbytes / (us * 1e-6) / 1e9, maxd / rms, rms, ok ? "" : " DECLINED");
            if (us_ref > 0) printf("   dp4a %6.1fus %4.0fGB/s", us_ref, wbytes / (us_ref * 1e-6) / 1e9);
            printf("\n");
#ifndef QS_BENCH_ONLY
            // tuning sweep of the tile shape: rows per warp (R), warps per block (W), blocks per SM aimed at (bpsm)
            if (batch == 8 || batch == 16 || batch == 32) {
                printf("    sweep (R,W,bpsm -> us):");
                auto timeit = [&](auto f) {
                    for (int i = 0; i < 3; i++) f();
                    cudaEventRecord(e0, s);
                    for (int i = 0; i < 50; i++) f();
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float m;
                    cudaEventElapsedTime(&m, e0, e1);
                    return m * 20.0;
                };
                for (int bp : {2, 4, 8}) {
#define SW(NTV, RV, WV, PFV, INDV) printf(" %s%d,%d,%d,%d->%.0f", INDV ? "I" : "", RV, WV, (int)PFV, bp, timeit([&] { qs_launch_q4k<NTV, RV, WV, PFV, INDV>(s, (const uint8_t *)W, xq, xs, Ynew, nullptr, rows, cols, batch, part, part_bytes, bp); }))
                    if (batch == 8) { SW(1, 4, 2, true, false); SW(1, 1, 4, true, true); SW(1, 2, 4, true, true); SW(1, 4, 4, true, true); SW(1, 2, 4, false, true); SW(1, 1, 8, true, true); SW(1, 2, 8, true, true); }
                    if (batch == 16) { SW(2, 4, 2, true, false); SW(2, 1, 4, true, true); SW(2, 2, 4, true, true); SW(2, 2, 4, false, true); SW(2, 1, 8, true, true); SW(2, 2, 8, true, true); }
                    if (batch == 32) { SW(4, 2, 2, true, false); SW(4, 1, 4, true, true); SW(4, 2, 4, true, true); SW(4, 1, 8, true, true); }
#undef SW
                }
                printf("\n");
            }
#endif
        }
        cudaFree(W);
        cudaFree(xf);
        cudaFree(xq);
        cudaFree(xs);
        cudaFree(Yref);
        cudaFree(Ynew);
    }
    return 0;
}
