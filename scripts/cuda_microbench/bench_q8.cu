// Micro-benchmark of the Q8_0 GEMM kernels for 5..32 tokens (see README.md): time per call, GB/s of weights, checksum of the result.
#include "qgemm8.cu"
int fllm_smem_limit() { return 64 * 1024; }
int fllm_cc() { return 75; }
void fllm_convert_x16_pad(cudaStream_t, const float *, void *, int, int, int) {}
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
static void fill(void *p, size_t n, unsigned seed) {
    std::vector<unsigned char> h(n);
    srand(seed);
    for (auto &c : h) c = (unsigned char)(rand() & 0xff);
    cudaMemcpy(p, h.data(), n, cudaMemcpyHostToDevice);
}

int main() {
    cudaStream_t s;
    cudaStreamCreate(&s);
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
        const size_t wbytes = (size_t)rows * ((cols + 255) / 256 * 256 / 32) * 34;
        uint8_t *W;
        cudaMalloc(&W, wbytes);
        fill(W, wbytes, 1);
        printf("shape %d x %d, weights %.2f MB\n", rows, cols, wbytes / 1e6);
        for (int batch : batches) {
            __half *x16;
            cudaMalloc(&x16, (size_t)batch * cols * 2);
            fill(x16, (size_t)batch * cols * 2, 2);
            float *Y;
            cudaMalloc(&Y, (size_t)batch * rows * 4);
            struct Cfg { const char *name; std::function<int()> f; };
            std::vector<Cfg> cfgs;
            if (batch <= 16) {
                cfgs.push_back({"sb 64,16,4,1,s3->2(now)", [&] { return q8_launch<64, 16, 4, 1, 3, true>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"sb 32,16,2,1,s3", [&] { return q8_launch<32, 16, 2, 1, 3, true>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"plain 128,16,8,1,s3", [&] { return q8_launch<128, 16, 8, 1, 3, false>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"plain 128,16,4,1,s3", [&] { return q8_launch<128, 16, 4, 1, 3, false>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
            } else {
                cfgs.push_back({"sb 64,32,4,1,s2(now)", [&] { return q8_launch<64, 32, 4, 1, 2, true>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"sb 64,16,4,1,s3->2", [&] { return q8_launch<64, 16, 4, 1, 3, true>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"plain 128,32,8,1,s3", [&] { return q8_launch<128, 32, 8, 1, 3, false>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
                cfgs.push_back({"plain 128,32,4,1,s3", [&] { return q8_launch<128, 32, 4, 1, 3, false>(s, W, x16, Y, nullptr, rows, cols, batch, part, part_bytes); }});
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
