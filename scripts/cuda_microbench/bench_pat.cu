// Memory access patterns over the Q4_K weights of a 8960 x 1536 projection (7.74 MB): time and DRAM bytes (Nsight Compute) of each pattern, to find out which one reads the
// weights from DRAM once at the full bandwidth.
//   nvcc -arch=sm_75 -O3 -std=c++17 -w bench_pat.cu -o /tmp/bench_pat
//   ncu --kernel-name regex:pat_ --metrics dram__bytes_read.sum,gpu__time_duration.sum /tmp/bench_pat
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int ROWS = 8960, NSB = 6;
constexpr int ROWB = NSB * 144;

// pattern A: the qs layout of qmma_small.cu: a warp = 8 rows x R tiles, per super-block a 16-byte header and four 8-byte chunk loads per lane
template <int R, int W, bool HDR>
__global__ void __launch_bounds__(W * 32) pat_a(const uint8_t *__restrict__ w, unsigned *out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, kq = lane & 3, rr = lane >> 2;
    const uint8_t *rp[R];
    for (int r = 0; r < R; r++) rp[r] = w + (size_t)min(blockIdx.x * 8 * R + r * 8 + rr, ROWS - 1) * ROWB;
    const int per = (NSB + W - 1) / W, lo = warp * per, hi = min(NSB, lo + per);
    unsigned acc = 0;
    for (int sb = lo; sb < hi; sb++)
        for (int r = 0; r < R; r++) {
            const uint8_t *bp = rp[r] + sb * 144;
            if (HDR) { uint4 h = __ldg((const uint4 *)bp); acc ^= h.x ^ h.y ^ h.z ^ h.w; }
            for (int j = 0; j < 4; j++) { uint2 q = __ldg((const uint2 *)(bp + 16 + 32 * j + 8 * kq)); acc ^= q.x + q.y; }
        }
    if (acc == 0x12345678u) out[0] = acc;
}

// pattern B: like mmvq.cu: a warp reads two whole rows, consecutive lanes read consecutive 16-byte chunks along the row
__global__ void __launch_bounds__(128) pat_b(const uint8_t *__restrict__ w, unsigned *out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    unsigned acc = 0;
    for (int r = 0; r < 2; r++) {
        const uint8_t *rp = w + (size_t)min(row0 + r, ROWS - 1) * ROWB;
        for (int c = lane; c < ROWB / 16; c += 32) { uint4 v = __ldg((const uint4 *)(rp + 16 * c)); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
    if (acc == 0x12345678u) out[0] = acc;
}

// pattern C: the lanes of a row read 16 contiguous bytes each (64 bytes per row and load), 8 rows per warp, walking along the row
template <int R, int W>
__global__ void __launch_bounds__(W * 32) pat_c(const uint8_t *__restrict__ w, unsigned *out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, kq = lane & 3, rr = lane >> 2;
    const uint8_t *rp[R];
    for (int r = 0; r < R; r++) rp[r] = w + (size_t)min(blockIdx.x * 8 * R + r * 8 + rr, ROWS - 1) * ROWB;
    const int chunks = ROWB / 64;  // 13.5: the last 32 bytes are read by half of the loads
    const int per = (chunks + W - 1) / W, lo = warp * per, hi = min(chunks, lo + per);
    unsigned acc = 0;
    for (int c = lo; c < hi; c++)
        for (int r = 0; r < R; r++) { uint4 v = __ldg((const uint4 *)(rp[r] + 64 * c + 16 * kq)); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) out[0] = acc;
}

// pattern D: pure streaming, grid-stride, 16 bytes per lane: the ceiling
__global__ void pat_d(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) out[0] = acc;
}

template <typename F>
static void run(const char *name, F f) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 5; i++) f();
    cudaEventRecord(e0);
    for (int i = 0; i < 100; i++) f();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = ms * 10.0;
    printf("%-28s %6.1f us  %4.0f GB/s\n", name, us, (double)ROWS * ROWB / (us * 1e-6) / 1e9);
}

int main() {
    const size_t bytes = (size_t)ROWS * ROWB;
    std::vector<uint8_t> h(bytes);
    for (auto &c : h) c = (uint8_t)rand();
    uint8_t *w;
    unsigned *o;
    cudaMalloc(&w, bytes);
    cudaMalloc(&o, 4);
    cudaMemcpy(w, h.data(), bytes, cudaMemcpyHostToDevice);
    run("A R4 W2 hdr+chunks", [&] { pat_a<4, 2, true><<<ROWS / 32, 64>>>(w, o); });
    run("A R4 W2 chunks only", [&] { pat_a<4, 2, false><<<ROWS / 32, 64>>>(w, o); });
    run("A R2 W2 hdr+chunks", [&] { pat_a<2, 2, true><<<ROWS / 16, 64>>>(w, o); });
    run("A R4 W1 hdr+chunks", [&] { pat_a<4, 1, true><<<ROWS / 32, 32>>>(w, o); });
    run("B mmvq-like rows", [&] { pat_b<<<ROWS / 8, 128>>>(w, o); });
    run("C 64B per row, R4 W2", [&] { pat_c<4, 2><<<ROWS / 32, 64>>>(w, o); });
    run("D streaming 4 blocks/SM", [&] { pat_d<<<160, 256>>>((const uint4 *)w, bytes / 16, o); });
    run("D streaming 8 blocks/SM", [&] { pat_d<<<320, 256>>>((const uint4 *)w, bytes / 16, o); });
    return 0;
}
