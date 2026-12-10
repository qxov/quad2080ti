// tools/iq2s_probe.cu - where an IQ2_S decode's time actually goes, measured without the engine: the same walk over the
// same bytes (eight lanes a weight block, four codebook lookups and eight dp4a a lane, as moe.cuh's job_rows does them),
// with one part turned off at a time.  The differences say what the i-quant GEMV's ~100 GB/s is spent on: the iq2s_grid
// gathers, the sign expansion, the dp4a chain, or the weight and activation loads themselves.
//   build: nvcc -std=c++17 -O3 -arch=sm_75 -I../../include -o /tmp/iq2s_probe tools/iq2s_probe.cu
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int ROWS = 320, COLS = 2560, NJOB = 10, NEXP = 256;   // one card's gate|up rows and columns
constexpr int VDR = 2;                                             // VDR_IQ2_S
constexpr int LANES = QI2_S / VDR;                               // 8 lanes a weight block (moe.cuh: qi / vdr)
constexpr int BPI = 32 / LANES;                                  // weight blocks a lane steps by (32 lanes a row)

static __device__ __forceinline__ int gid_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    return x16[2 * i32] | (x16[2 * i32 + 1] << 16);
}
static __device__ __forceinline__ int gid_b4(const void* x, int i32) { return ((const int*) x)[i32]; }

enum { M_FULL, M_NO_TABLE, M_NO_SIGN, M_NO_DP4A, M_LOADS_ONLY, M_COUNT };

// MODE 0: the IQ2_S decode as written. 1: the codebook gathers replaced by arithmetic on the index. 2: no sign
// expansion. 3: dp4a replaced by integer adds. 4: only the weight and activation loads.
template <int MODE>
__global__ void __launch_bounds__(256) k_decode(const char* __restrict__ wa, size_t expert_a, const block_q8_1* __restrict__ y,
                                                float* __restrict__ out) {
    const int gl = threadIdx.x & 31;
    const int row = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const char* wr = wa + (size_t) (blockIdx.y % NJOB) * expert_a + (size_t) (row % ROWS) * (COLS / QK_K * sizeof(block_iq2_s));
    const int bpr = COLS / QK_K;
    float acc = 0.f;
#pragma unroll 4
    for (int kbx = gl / LANES; kbx < bpr; kbx += BPI) {
        const int iqs = VDR * (gl % LANES), i2 = iqs / 2;
        const block_iq2_s* bq2 = (const block_iq2_s*) wr + kbx;
        const block_q8_1* bq8_1 = y + kbx * (QK_K / QK8_1) + i2;

        const int qs_packed = gid_b2(bq2->qs, i2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[i2];
        const int signs_packed_32 = gid_b2(bq2->qs, QK_K / 32 + i2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        const int ls0 = bq2->scales[i2] & 0x0F, ls1 = bq2->scales[i2] >> 4;
        const float wh = __half2float(bq2->d);

        if (MODE == M_LOADS_ONLY) {
            int s = qs_packed + signs_packed_32 + qh + ls0 + ls1;
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) s += gid_b4(bq8_1->qs, l0) + gid_b4(bq8_1->qs, l0 + 1);
            acc += (float) s * wh;
            continue;
        }

        int gw[4], gh[4];
#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const int index = qs[l0 / 2] | ((qh << (8 - l0)) & 0x300);
            int lo, hi;
            if (MODE == M_NO_TABLE) { lo = index * 2654435761; hi = index ^ 40503; }
            else { const int* g = (const int*) (iq2s_grid + index); lo = g[0]; hi = g[1]; }
            if (MODE == M_NO_SIGN) { gw[i] = lo; gh[i] = hi; continue; }
            const int s0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int s1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            gw[i] = __vsub4(lo ^ s0, s0);
            gh[i] = __vsub4(hi ^ s1, s1);
        }

        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const int u0 = gid_b4(bq8_1->qs, l0 + 0);
            const int u1 = gid_b4(bq8_1->qs, l0 + 1);
            if (MODE == M_NO_DP4A) { sumi0 += gw[i] + u0; sumi1 += gh[i] + u1; continue; }
            if (l0 < 4) { sumi0 = __dp4a(gw[i], u0, sumi0); sumi0 = __dp4a(gh[i], u1, sumi0); }
            else { sumi1 = __dp4a(gw[i], u0, sumi1); sumi1 = __dp4a(gh[i], u1, sumi1); }
        }
        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        acc += wh * __low2float(bq8_1->ds) * (float) sumi;
    }
    if (acc == 12345.678f) out[0] = acc;
}

float run(int mode, int reps, const char* wa, size_t expert_a, const block_q8_1* y, float* out) {
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const dim3 grid(ROWS / 8, NJOB);
    std::vector<float> ms;
    for (int r = 0; r <= reps; ++r) {
        cudaEventRecord(e0);
        switch (mode) {
            case M_FULL:     k_decode<M_FULL><<<grid, 256>>>(wa, expert_a, y, out); break;
            case M_NO_TABLE: k_decode<M_NO_TABLE><<<grid, 256>>>(wa, expert_a, y, out); break;
            case M_NO_SIGN:  k_decode<M_NO_SIGN><<<grid, 256>>>(wa, expert_a, y, out); break;
            case M_NO_DP4A:  k_decode<M_NO_DP4A><<<grid, 256>>>(wa, expert_a, y, out); break;
            default:         k_decode<M_LOADS_ONLY><<<grid, 256>>>(wa, expert_a, y, out); break;
        }
        cudaEventRecord(e1);
        if (cudaEventSynchronize(e1) != cudaSuccess) { std::printf("sync error\n"); cudaEventDestroy(e0); cudaEventDestroy(e1); return 0; }
        float v; cudaEventElapsedTime(&v, e0, e1);
        if (r) ms.push_back(v);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 40;
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("no device\n"); return 1; }
    const size_t row_a = (size_t) COLS / QK_K * sizeof(block_iq2_s), expert_a = (size_t) ROWS * row_a;
    printf("block_iq2_s: %zu bytes, row %zu bytes, lanes per block %d\n", sizeof(block_iq2_s), row_a, LANES);
    char* wa = nullptr;
    if (cudaMalloc(&wa, (size_t) NEXP * expert_a) != cudaSuccess) { std::printf("malloc failed\n"); return 1; }
    std::vector<char> h(expert_a);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (char) (i * 37 + 11);
    for (int e = 0; e < NEXP; ++e) cudaMemcpy(wa + (size_t) e * expert_a, h.data(), expert_a, cudaMemcpyHostToDevice);
    block_q8_1* y = nullptr;
    cudaMalloc(&y, (size_t) 8 * (COLS / QK8_1) * sizeof(block_q8_1));
    cudaMemset(y, 0x11, (size_t) 8 * (COLS / QK8_1) * sizeof(block_q8_1));
    float* out = nullptr;
    cudaMalloc(&out, 4);

    const double bytes = (double) NJOB * expert_a;
    const char* names[] = {"full IQ2_S decode", "no codebook gathers", "no sign expansion", "no dp4a", "loads only"};
    for (int m = 0; m < M_COUNT; ++m) {
        const float ms = run(m, reps, wa, expert_a, y, out);
        if (!ms) return 1;
        std::printf("%-22s %8.1f us  %7.1f GB/s of weights\n", names[m], ms * 1e3, bytes / (ms * 1e-3) / 1e9);
    }
    return 0;
}
