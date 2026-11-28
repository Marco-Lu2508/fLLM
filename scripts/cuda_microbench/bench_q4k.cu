// Micro-benchmark of the Q4_K kernels (see README.md in this directory).
// Build from rust/engine/cuda:  nvcc -arch=sm_75 -O3 -std=c++17 -I. -w ../../../scripts/cuda_microbench/bench_q4k.cu -o /tmp/bench_q4k
#include "qgemm4k.cu"
#include "mmvq.cu"

// the few symbols of the rest of the backend that these two files use
int fllm_smem_limit() { return 64 * 1024; }  // Turing; use the opt-in maximum of the card under test
int fllm_cc() { return 75; }
bool fllm_exact_math() { return false; }
thread_local bool fllm_glu_half = false;
int fllm_check_launch(const char *) { return 0; }
int fllm_set_error(const char *, ...) { return -1; }
void fllm_quantize_x8_glu_launch(cudaStream_t, const void *, const void *, int, int8_t *, float2 *, size_t, bool) {}

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

__global__ void readsum_kernel(const uint4 *p, size_t n, float *out) {
    float acc = 0.f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(p + i);
        acc += (float)(v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 1234.5f) out[0] = acc;
}

static void fill(void *p, size_t n, unsigned seed) {
    std::vector<unsigned char> h(n);
    srand(seed);
    for (auto &c : h) c = (unsigned char)(rand() & 0xff);
    cudaMemcpy(p, h.data(), n, cudaMemcpyHostToDevice);
}

int main() {
    cudaStream_t s;
    cudaStreamCreate(&s);
    // the projections of Qwen2.5-1.5B: gate / up, down, q / o, k / v
    const int shapes[4][2] = {{8960, 1536}, {1536, 8960}, {1536, 1536}, {256, 1536}};
    const int batches[] = {5, 8, 16, 24, 32};
    const size_t part_bytes = 64u << 20;
    float *part;
    cudaMalloc(&part, part_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (auto &sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        const size_t wbytes = (size_t)rows * (cols / 256) * 144;
        uint8_t *W;
        cudaMalloc(&W, wbytes);
        fill(W, wbytes, 1);
        printf("shape %d x %d, weights %.2f MB\n", rows, cols, wbytes / 1e6);
        {
            float *o;
            cudaMalloc(&o, 4);
            for (int blocksPerSm : {4, 8}) {
                cudaEventRecord(e0, s);
                for (int i = 0; i < 100; i++) readsum_kernel<<<40 * blocksPerSm, 256, 0, s>>>((const uint4 *)W, wbytes / 16, o);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                printf("  pure read (%d blocks/SM): %.1fus %.0fGB/s\n", blocksPerSm, ms * 10.0, wbytes / (ms * 10.0 * 1e-6) / 1e9);
            }
            cudaFree(o);
            int8_t *xq;
            float2 *xs;
            cudaMalloc(&xq, 4 * cols);
            cudaMalloc(&xs, 4 * (cols / 32) * 8);
            fill(xq, 4 * cols, 3);
            cudaMemset(xs, 0, 4 * (cols / 32) * 8);
            float *Y4;
            cudaMalloc(&Y4, 4 * rows * 4);
            for (int b = 1; b <= 4; b++) {
                for (int i = 0; i < 5; i++) mmvq_run<KIND_Q4_K>(s, W, xq, xs, Y4, nullptr, rows, cols, b);
                cudaEventRecord(e0, s);
                for (int i = 0; i < 100; i++) mmvq_run<KIND_Q4_K>(s, W, xq, xs, Y4, nullptr, rows, cols, b);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                printf("  mmvq batch %d: %.1fus %.0fGB/s\n", b, ms * 10.0, wbytes / (ms * 10.0 * 1e-6) / 1e9);
            }
            cudaFree(xq);
            cudaFree(xs);
            cudaFree(Y4);
        }
        for (int batch : batches) {
            __half *x16;
            cudaMalloc(&x16, (size_t)batch * cols * 2);
            fill(x16, (size_t)batch * cols * 2, 2);
            float *Y;
            cudaMalloc(&Y, (size_t)batch * rows * 4);
            struct Cfg {
                const char *name;
                std::function<int()> f;
            };
            std::vector<Cfg> cfgs;
            if (batch <= 16) {
                cfgs.push_back({"64,16,4,1,s2", [&] { return launch_sb<64, 16, 4, 1, 2>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"64,16,4,1,s3", [&] { return launch_sb<64, 16, 4, 1, 3>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"128,16,4,1,s2", [&] { return launch_sb<128, 16, 4, 1, 2>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"128,16,8,1,s2", [&] { return launch_sb<128, 16, 8, 1, 2>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
            } else {
                cfgs.push_back({"64,32,4,1,s2(now)", [&] { return launch_sb<64, 32, 4, 1, 2>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"64,16,4,1,s3 x2", [&] {
                                    int r = 1;
                                    for (int b0 = 0; b0 < batch; b0 += 16)
                                        r &= launch_sb<64, 16, 4, 1, 3>(s, W, x16 + (size_t)b0 * cols, Y + (size_t)b0 * rows, nullptr, rows, cols,
                                                                         batch - b0 < 16 ? batch - b0 : 16, part, part_bytes);
                                    return r;
                                }});
            }
            printf("  batch %2d:", batch);
            for (auto &c : cfgs) {
                int ok = 1;
                for (int i = 0; i < 5; i++) ok &= c.f();
                cudaEventRecord(e0, s);
                for (int i = 0; i < 100; i++) c.f();
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                const double us = ms * 10.0;
                // checksum of the result: variants of the kernel that claim to be bit-identical must print the same value
                std::vector<float> hy((size_t)batch * rows);
                cudaMemcpy(hy.data(), Y, hy.size() * 4, cudaMemcpyDeviceToHost);
                unsigned long long h = 1469598103934665603ull;
                for (float f : hy) { unsigned u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
                if (!ok) printf("  [%s: declined]", c.name);
                else printf("  [%s %.1fus %.0fGB/s #%08llx]", c.name, us, wbytes / (us * 1e-6) / 1e9, h & 0xffffffffull);
            }
            printf("\n");
            cudaFree(x16);
            cudaFree(Y);
        }
        cudaFree(W);
    }
    return 0;
}
