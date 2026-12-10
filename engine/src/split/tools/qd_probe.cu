// tools/qd_probe.cu - what the decode kernels' primitives cost on this card, measured on their own (no model, no server):
// dp4a throughput, a coalesced read, and a random gather out of an 8 KB codebook table the size of iq2s_grid.  The
// decode dots do all three at once; the numbers say which of them an i-quant GEMV's ~100 GB/s is really up against.
//   build: nvcc -std=c++17 -O3 -arch=sm_75 -o /tmp/qd_probe tools/qd_probe.cu
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

// reported by run() when a probe does not start or does not finish
static bool probe_failed = false;

static __device__ __forceinline__ int dp4a_(int a, int b, int c) { return __dp4a(a, b, c); }

// A: independent dp4a chains over register values (the arithmetic alone)
template <int ACCS, int ITERS>
__global__ void k_dp4a(const int* __restrict__ src, int* sink) {
    int acc[ACCS];
    const int base = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
    for (int i = 0; i < ACCS; ++i) acc[i] = base + i;
    const int a0 = src[base & 0xffff], a1 = src[(base + 1) & 0xffff];
    for (int it = 0; it < ITERS; ++it) {
#pragma unroll
        for (int i = 0; i < ACCS; ++i) acc[i] = dp4a_(a0 + it, acc[i] ^ (a1 + it), acc[i]);
    }
    int s = 0;
#pragma unroll
    for (int i = 0; i < ACCS; ++i) s += acc[i];
    if (s == 0x7fffffff) *sink = s;
}

// B: coalesced 16-byte reads: the DRAM ceiling for a plain stream
__global__ void k_read(const uint4* p, size_t n16, unsigned* sink) {
    unsigned s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 0xdeadbeefu) *sink = s;
}

// C/D: gathers out of an 8 KB table at indices a hash produces (no index array: the gathers and nothing else are measured).
// C takes one 4-byte word per hash, D an 8-byte codebook entry - two ints at one index, which is what iq2s_grid's are.
__global__ void k_gather(const int* __restrict__ tab, size_t n, int* sink) {
    int s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned h = (unsigned) i * 2654435761u;
        h ^= h >> 13;
        s += tab[h & 2047u];
    }
    if (s == 0x7fffffff) *sink = s;
}

__global__ void k_gather8(const int* __restrict__ tab, size_t n, int* sink) {
    int s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned h = (unsigned) i * 2654435761u;
        h ^= h >> 13;
        const int p = (int) (h & 1023u) * 2;
        s += tab[p] + tab[p + 1];
    }
    if (s == 0x7fffffff) *sink = s;
}

static float median(std::vector<float> v) {
    for (size_t i = 1; i < v.size(); ++i)
        for (size_t j = i; j && v[j] < v[j - 1]; --j) { float t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("no device\n"); return 1; }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    int* sink = nullptr;
    CK(cudaMalloc(&sink, 4));
    int* src = nullptr;
    CK(cudaMalloc(&src, 64u << 20));
    CK(cudaMemset(src, 0x11, 64u << 20));
    int* tab = nullptr;                          // 8 KB codebook, like iq2s_grid
    CK(cudaMalloc(&tab, 8192));
    CK(cudaMemcpy(tab, src, 8192, cudaMemcpyDeviceToDevice));

    const int grid = 68 * 8, thr = 256;
    auto run = [&](const char* what, double work, const std::function<void()>& f) {
        if (probe_failed) return;
        f();
        if (cudaGetLastError() != cudaSuccess) { std::printf("%-34s  launch failed\n", what); probe_failed = true; return; }
        std::vector<float> ms;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(e0);
            f();
            cudaEventRecord(e1);
            if (cudaEventSynchronize(e1) != cudaSuccess) { std::printf("%-34s  sync error\n", what); probe_failed = true; return; }
            float v; cudaEventElapsedTime(&v, e0, e1);
            ms.push_back(v);
        }
        const double m = median(ms);
        std::printf("%-34s %9.2f ms  %10.2f G/s  %6.2f a SM per cycle at 1.3 GHz\n", what, m, work / (m * 1e-3) / 1e9,
                    work / (m * 1e-3) / 1e9 / 68.0 / 1.3e9);
    };

    run("dp4a, 4 chains a thread", (double) grid * thr * 4 * 4096, [&] { k_dp4a<4, 4096><<<grid, thr>>>(src, sink); });
    run("dp4a, 1 chain a thread", (double) grid * thr * 4096, [&] { k_dp4a<1, 4096><<<grid, thr>>>(src, sink); });
    const size_t n16 = (64u << 20) / 16;
    run("coalesced uint4 read of 64 MB", (double) n16 * 16, [&] { k_read<<<grid, thr>>>((const uint4*) src, n16, (unsigned*) sink); });
    const size_t ng = (size_t) grid * thr * 4096;
    run("4B gathers, random, 8 KB table", (double) ng, [&] { k_gather<<<grid, thr>>>(tab, ng, sink); });
    run("8B codebook entries, 8 KB table", (double) ng, [&] { k_gather8<<<grid, thr>>>(tab, ng, sink); });
    return 0;
}
