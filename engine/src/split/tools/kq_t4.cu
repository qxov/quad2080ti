// The T>1 question for native dense reads, with the candidates side by side on one card.
//
// Where the T=4 penalty is NOT (all measured, tools/kq_prof.cu):
//   - y traffic: y_stride=0 (one hot activation row for all 4 dots) costs exactly the same as 4 different rows
//   - the K-quant unpack: hoisting it out of the row loop (kq_gemv_multi) is no faster
//   - the dot's integer math: the Q8_0 diagnostic (5x cheaper dot, same bytes) regresses just as much (+27%)
//   - register pressure: no spills, 31..63 registers
// What is left is the shape of the kbx loop: each lane walks the whole row (10 blocks at 2560 columns) and each
// iteration's weight words are demanded, used, then demanded again - so at T=1 the dot's own work is what hides
// the DRAM round trip, and adding a second, third, fourth dot per block changes how much memory parallelism is
// in flight rather than adding cost. Two fixes for exactly that, plus the split that adds warps per row:
//
//   unroll<N>   the per-row form with the kbx loop unrolled: N blocks' weight words in flight at once
//   sk<KS>      split-K: KS blocks of lanes each take a slice of the columns and add their partials with
//               atomicAdd (more warps per row, shorter chains; sum order, and so the bits, change)
//   ladder      what kq_gemv does today
//
// build (dickpic, STRATA-TP-4/engine):
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 -DFNX_KPART=6 \
//     -Isrc/split/src -Iinclude src/split/tools/kq_t4.cu -o /tmp/kq_t4 -lcudart
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

#include "kernels/kquant.cu"     // q8_twins(): kcommon's twin_of() links against it
#include "kernels/kdense.cu"

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

namespace fnx {
namespace {

// the per-row form with an unrolled kbx loop: UN blocks' weight words demanded before their dots run
template <GgmlType type, int G, int UN>
__global__ void __launch_bounds__(MMVQ_THREADS) k_gemv_kq_u(const char* __restrict__ w, size_t row_bytes, int nrows, int ncols,
                                                            const block_q8_1* __restrict__ y, int y_stride, int n,
                                                            float* __restrict__ out, int out_stride) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * row_bytes;
    const int bpr = ncols / qk;
    float tmp[KQ_ROWS] = {};
    if (live) {
        int kbx = gl / per_block;
        const int kqs = vdr * (gl % per_block);
        for (; kbx + UN <= bpr; kbx += UN * bpi) {
#pragma unroll
            for (int u = 0; u < UN; ++u) {
                const block_q8_1* yb = y + (size_t) (kbx + u * bpi) * (qk / QK8_1);
#pragma unroll
                for (int j = 0; j < KQ_ROWS; ++j) {
                    if (j >= n) break;
                    tmp[j] += vdot<type>(wr, yb + (size_t) j * y_stride, kbx + u * bpi, kqs);
                }
            }
        }
        for (; kbx < bpr; kbx += bpi) {
            const block_q8_1* yb = y + (size_t) kbx * (qk / QK8_1);
#pragma unroll
            for (int j = 0; j < KQ_ROWS; ++j) {
                if (j >= n) break;
                tmp[j] += vdot<type>(wr, yb + (size_t) j * y_stride, kbx, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < KQ_ROWS; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) j * out_stride + row] = v;
    }
}

// split-K: KS groups of lanes split the row's blocks; the partials meet in an atomicAdd. Two consequences worth
// measuring separately: KS times more warps touch each row, and each lane's chain is KS times shorter.
template <GgmlType type, int G, int KS>
__global__ void __launch_bounds__(MMVQ_THREADS) k_gemv_kq_sk(const char* __restrict__ w, size_t row_bytes, int nrows, int ncols,
                                                             const block_q8_1* __restrict__ y, int y_stride, int n,
                                                             float* __restrict__ out, int out_stride) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int part = blockIdx.y;                     // which slice of the row's blocks
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * row_bytes;
    const int bpr = ncols / qk, chunk = (bpr + KS - 1) / KS;
    const int k0 = part * chunk, k1 = std::min(bpr, k0 + chunk);
    float tmp[KQ_ROWS] = {};
    if (live)
        for (int kbx = k0 + gl / per_block; kbx < k1; kbx += bpi) {
            const block_q8_1* yb = y + (size_t) kbx * (qk / QK8_1);
            const int kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < KQ_ROWS; ++j) {
                if (j >= n) break;
                tmp[j] += vdot<type>(wr, yb + (size_t) j * y_stride, kbx, kqs);
            }
        }
#pragma unroll
    for (int j = 0; j < KQ_ROWS; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) {
            if (KS == 1) out[(size_t) j * out_stride + row] = v;
            else atomicAdd(&out[(size_t) j * out_stride + row], v);
        }
    }
}

}  // namespace
}  // namespace fnx

// ---- launchers ------------------------------------------------------------
static float* g_out = nullptr;

template <fnx::GgmlType type, int G>
static void launch_u(const char* w, size_t rb, int nrows, int ncols, const block_q8_1* y, int ys, int T, int un) {
    const int rpb = fnx::MMVQ_THREADS / G;
    const dim3 grid((nrows + rpb - 1) / rpb);
#define FNX_UN(n)                                                                                                    \
    if (un == n) { fnx::k_gemv_kq_u<type, G, n><<<grid, fnx::MMVQ_THREADS, 0, 0>>>(w, rb, nrows, ncols, y, ys, T, g_out, nrows + 16); return; }
    FNX_UN(1) FNX_UN(2) FNX_UN(4) FNX_UN(8)
#undef FNX_UN
    printf("      no unroll %d\n", un);
}

template <fnx::GgmlType type, int G>
static void launch_sk(const char* w, size_t rb, int nrows, int ncols, const block_q8_1* y, int ys, int T, int ks) {
    const int rpb = fnx::MMVQ_THREADS / G;
    const dim3 grid((nrows + rpb - 1) / rpb, ks);
#define FNX_KS(k)                                                                                                    \
    if (ks == k) { fnx::k_gemv_kq_sk<type, G, k><<<grid, fnx::MMVQ_THREADS, 0, 0>>>(w, rb, nrows, ncols, y, ys, T, g_out, nrows + 16); return; }
    FNX_KS(1) FNX_KS(2) FNX_KS(4) FNX_KS(8)
#undef FNX_KS
    printf("      no split %d\n", ks);
}

// the type is runtime here: one switch per arm, same body
#define DISPATCH_T(TY, ...)                                                       \
    switch (TY) {                                                                 \
        case fnx::T_Q4_K:   { constexpr fnx::GgmlType t = fnx::T_Q4_K;   __VA_ARGS__; break; } \
        case fnx::T_Q5_K:   { constexpr fnx::GgmlType t = fnx::T_Q5_K;   __VA_ARGS__; break; } \
        case fnx::T_Q6_K:   { constexpr fnx::GgmlType t = fnx::T_Q6_K;   __VA_ARGS__; break; } \
        case fnx::T_Q8_0:   { constexpr fnx::GgmlType t = fnx::T_Q8_0;   __VA_ARGS__; break; } \
        default:            { printf("      type not wired\n"); break; }        \
    }

template <typename F>
static double timed(int reps, F&& launch, bool zero_out = false) {
    if (zero_out) CK(cudaMemset(g_out, 0, (size_t) 65536 * 4 * fnx::KQ_ROWS));
    launch();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) {
        if (zero_out) CK(cudaMemset(g_out, 0, (size_t) 65536 * 4 * fnx::KQ_ROWS));
        launch();
    }
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1e3 / reps;
}

struct TK { uint32_t type; const char* name; int per_block, block_bytes; };
static const TK TKS[] = {
    { fnx::T_Q6_K, "Q6_K", 256, 210 },
    { fnx::T_Q5_K, "Q5_K", 256, 176 },
    { fnx::T_Q4_K, "Q4_K", 256, 144 },
    { fnx::T_Q8_0, "Q8_0",  32,  34 },
};

int main(int argc, char** argv) {
    const int dev  = argc > 1 ? atoi(argv[1]) : 0;
    const int rows = argc > 2 ? atoi(argv[2]) : 14752;
    const int cols = argc > 3 ? atoi(argv[2 + 1]) : 2560;
    const int tki  = argc > 4 ? atoi(argv[4]) : 0;
    const int reps = argc > 5 ? atoi(argv[5]) : 25;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("device %d: %s SMs=%d  shape %dx%d %s  reps=%d\n", dev, prop.name, prop.multiProcessorCount, rows, cols,
           TKS[tki].name, reps);

    const size_t row_bytes = (size_t) (cols / TKS[tki].per_block) * TKS[tki].block_bytes;
    std::vector<char> h(row_bytes * rows);
    { std::mt19937 rng(7); for (auto& c : h) c = (char) (rng() & 0xff); }
    char* w; CK(cudaMalloc(&w, h.size())); CK(cudaMemcpy(w, h.data(), h.size(), cudaMemcpyHostToDevice));

    const int nb32 = cols / 32, ys = nb32;
    block_q8_1* y; CK(cudaMalloc(&y, sizeof(block_q8_1) * nb32 * fnx::KQ_ROWS));
    {
        std::vector<block_q8_1> hy((size_t) nb32 * fnx::KQ_ROWS);
        std::mt19937 r2(11);
        for (auto& b : hy) {
            float amax = 1.f;
            for (int j = 0; j < 32; ++j) { b.qs[j] = (int8_t) (r2() % 200 - 100); amax = std::max(amax, std::abs((float) b.qs[j])); }
            b.GGML_COMMON_AGGR_S.d = __float2half(1.f / amax);
            b.GGML_COMMON_AGGR_S.s = 0;
        }
        CK(cudaMemcpy(y, hy.data(), sizeof(block_q8_1) * nb32 * fnx::KQ_ROWS, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&g_out, (size_t) 65536 * 4 * fnx::KQ_ROWS));
    const double wbytes = (double) row_bytes * rows;

    printf("\n%-16s %8s %8s %8s %8s   %s\n", "arm", "T=1", "T=2", "T=3", "T=4", "T=4 GB/s");
    auto row_print = [&](const char* label, auto&& launch_for, bool zero) {
        double t[5] = {};
        for (int T = 1; T <= 4; ++T) t[T] = timed(reps, [&] { launch_for(T); }, zero);
        printf("%-16s %8.2f %8.2f %8.2f %8.2f   %8.0f\n", label, t[1], t[2], t[3], t[4], wbytes / (t[4] * 1e3));
    };

    row_print("ladder", [&](int T) { fnx::kq_gemv(TKS[tki].type, w, row_bytes, rows, cols, y, T, g_out, rows + 16, 0, nullptr); }, false);
    for (int un : {2, 4, 8})
        row_print((std::string("unroll") + std::to_string(un)).c_str(),
                  [&](int T) { DISPATCH_T(TKS[tki].type, launch_u<t, 32>(w, row_bytes, rows, cols, y, ys, T, un)); }, false);
    for (int ks : {2, 4, 8})
        row_print((std::string("splitK") + std::to_string(ks)).c_str(),
                  [&](int T) { DISPATCH_T(TKS[tki].type, launch_sk<t, 32>(w, row_bytes, rows, cols, y, ys, T, ks)); }, true);
    printf("\ny bytes per row %d, weights %.1f MiB\n", nb32 * (int) sizeof(block_q8_1), wbytes / (1024 * 1024));
    printf("done\n");
    return 0;
}
