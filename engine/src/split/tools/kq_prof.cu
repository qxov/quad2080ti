// Why does the native-read skeleton regress from T=1 to T=4 while the Q8S path does not?
//
// Measured with the Q8_0 diagnostic (kq_bench): same weight bytes as the Q8S arm, same shapes, kq skeleton
// 316 -> 402 us (+27%) while k_mmvq is 324 -> 327 (+1%). kq_gemv_multi (one weight-block load, T dots) is no
// better, and the kernels have no spills (STACK/LOCAL 0, 31..48 registers). So the cost is not the quant, not
// the unpack, not the register file. This tool separates the remaining candidates on one shape:
//
//   ladder   kq_gemv: the launcher's G ladder (for Q8_0 it reaches G=32, where the Q8S path stays at G=4)
//   G=...    k_gemv_kq<type,G>: forced lanes-per-row. For Q6_K per_block=32 so only G=32 is legal, which is
//            exactly why the G question can only be answered on the cheap dots
//   ys=0     all T activation rows are the same row (y_stride 0): if T=4 gets cheap here, the cost is touching
//            T different y rows (their loads/sectors), not the T dots themselves
//   T1 x T   T separate single-row launches: the reference for "what the weights cost again", and the shape the
//            engine would run if it never fused rows
//   multi    kq_gemv_multi: one weight-block load/unpack, T dots
//
// Nothing here touches the running server beyond what any bench on the card does: one matrix, no P2P, so ncu
// can replay it: ncu --clock-control none -k regex:k_gemv_kq -s <skip> -c 1 ...
//
// build (dickpic, STRATA-TP-4/engine):
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 -DFNX_KPART=6 \
//     -Isrc/split/src -Iinclude src/split/tools/kq_prof.cu -o /tmp/kq_prof -lcudart
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>

#include "kernels/kquant.cu"     // q8_twins(): kcommon's twin_of() links against it
#include "kernels/kdense.cu"

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static const char* TK_NAMES[] = { "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS" };
static uint32_t tk_type(int i) {
    switch (i) {
        case 0: return fnx::T_Q4_K;
        case 1: return fnx::T_Q5_K;
        case 2: return fnx::T_Q6_K;
        case 3: return fnx::T_Q8_0;
        case 4: return fnx::T_IQ4_NL;
        default: return fnx::T_IQ4_XS;
    }
}
// elements and bytes per ggml block, the file's layout (checked by tools/kq_ref.cu)
static void tk_geom(int i, int& per_block, int& block_bytes) {
    switch (i) {
        case 0:  per_block = 256; block_bytes = 144; break;
        case 1:  per_block = 256; block_bytes = 176; break;
        case 2:  per_block = 256; block_bytes = 210; break;
        case 3:  per_block = 32;  block_bytes = 34;  break;
        case 4:  per_block = 32;  block_bytes = 18;  break;
        default: per_block = 256; block_bytes = 136; break;
    }
}

static float* g_out = nullptr;

// one timed arm: `launch` is called reps times after one warmup
template <typename F>
static double timed(int reps, F&& launch) {
    launch();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) launch();
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1e3 / reps;
}

// forced-G launch of the per-row form; y_stride is a parameter so ys=0 (one shared activation row) is reachable
template <fnx::GgmlType type, int G>
static void launch_g(const char* w, size_t row_bytes, int nrows, int ncols, const block_q8_1* y, int ys, int T, int ostride) {
    constexpr int pb = fnx::qtraits<type>::qi / fnx::vdr_of<type>();
    if constexpr (G >= pb && G % pb == 0) {
        const int rpb = fnx::MMVQ_THREADS / G;
        fnx::k_gemv_kq<type, G, false><<<dim3((nrows + rpb - 1) / rpb), fnx::MMVQ_THREADS, 0, 0>>>(
            w, row_bytes, nrows, ncols, y, ys, T, g_out, ostride);
    }
}

template <fnx::GgmlType type>
static void launch_gs(const char* w, size_t row_bytes, int nrows, int ncols, const block_q8_1* y, int ys, int T, int G, int ostride) {
    switch (G) {
        case 2:  launch_g<type, 2>(w, row_bytes, nrows, ncols, y, ys, T, ostride); break;
        case 4:  launch_g<type, 4>(w, row_bytes, nrows, ncols, y, ys, T, ostride); break;
        case 8:  launch_g<type, 8>(w, row_bytes, nrows, ncols, y, ys, T, ostride); break;
        case 16: launch_g<type, 16>(w, row_bytes, nrows, ncols, y, ys, T, ostride); break;
        default: launch_g<type, 32>(w, row_bytes, nrows, ncols, y, ys, T, ostride); break;
    }
}

// the type is a runtime value here, so every arm goes through this switch; variadic so the call keeps its commas
#define DISPATCH_T(TY, ...)                                                       \
    switch (TY) {                                                                 \
        case fnx::T_Q4_K:   { constexpr fnx::GgmlType t = fnx::T_Q4_K;   __VA_ARGS__; break; } \
        case fnx::T_Q5_K:   { constexpr fnx::GgmlType t = fnx::T_Q5_K;   __VA_ARGS__; break; } \
        case fnx::T_Q6_K:   { constexpr fnx::GgmlType t = fnx::T_Q6_K;   __VA_ARGS__; break; } \
        case fnx::T_Q8_0:   { constexpr fnx::GgmlType t = fnx::T_Q8_0;   __VA_ARGS__; break; } \
        case fnx::T_IQ4_NL: { constexpr fnx::GgmlType t = fnx::T_IQ4_NL; __VA_ARGS__; break; } \
        default:            { constexpr fnx::GgmlType t = fnx::T_IQ4_XS; __VA_ARGS__; break; } \
    }

int main(int argc, char** argv) {
    const int dev   = argc > 1 ? atoi(argv[1]) : 0;
    const int rows  = argc > 2 ? atoi(argv[2]) : 14752;
    const int cols  = argc > 3 ? atoi(argv[3]) : 2560;
    const int tki   = argc > 4 ? atoi(argv[4]) : 2;
    const int reps  = argc > 5 ? atoi(argv[5]) : 30;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("device %d: %s SMs=%d   shape %dx%d %s   reps=%d\n", dev, prop.name, prop.multiProcessorCount,
           rows, cols, TK_NAMES[tki], reps);

    int per_blk, blk_bytes; tk_geom(tki, per_blk, blk_bytes);
    const size_t row_bytes = (size_t) (cols / per_blk) * blk_bytes;
    std::vector<char> h(row_bytes * rows);
    {
        std::mt19937 rng(7);
        for (auto& c : h) c = (char) (rng() & 0xff);
        // pin the f16 scale words so nothing is inf/nan (perf only, but a nan would change nothing here)
    }
    char* w; CK(cudaMalloc(&w, h.size())); CK(cudaMemcpy(w, h.data(), h.size(), cudaMemcpyHostToDevice));

    // KQ_ROWS activation rows, contiguous, plus their q8 twins (k_mmvq's twin path wants them)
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
    const size_t obytes = (size_t) (rows + 16) * 4 * fnx::KQ_ROWS;
    CK(cudaMalloc(&g_out, obytes));
    const double wbytes = (double) row_bytes * rows;
    printf("weights %.1f MiB, row_bytes %zu, y_stride %d\n\n", wbytes / (1024 * 1024), row_bytes, ys);

    const uint32_t type = tk_type(tki);
    printf("%-22s %9s %9s %11s\n", "arm", "T=1 us", "T=4 us", "T4 GB/s");

    // ladder (what kq_bench measures today)
    double n1 = timed(reps, [&] { fnx::kq_gemv(type, w, row_bytes, rows, cols, y, 1, g_out, rows + 16, 0, nullptr); });
    double n4 = timed(reps, [&] { fnx::kq_gemv(type, w, row_bytes, rows, cols, y, 4, g_out, rows + 16, 0, nullptr); });
    printf("%-22s %9.2f %9.2f %11.0f\n", "ladder (per-row)", n1, n4, wbytes / (n4 * 1e3));

    // multi (one weight-block load, T dots)
    double m1 = timed(reps, [&] { fnx::kq_gemv_multi(type, w, row_bytes, rows, cols, y, 1, g_out, rows + 16, nullptr); });
    double m4 = timed(reps, [&] { fnx::kq_gemv_multi(type, w, row_bytes, rows, cols, y, 4, g_out, rows + 16, nullptr); });
    printf("%-22s %9.2f %9.2f %11.0f\n", "multi (block once)", m1, m4, wbytes / (m4 * 1e3));

    // forced G, real y rows, and y rows collapsed onto one (ys=0)
    for (int G : {2, 4, 8, 16, 32}) {
        char label[64];
        const double g1 = timed(reps, [&] { DISPATCH_T(type, launch_gs<t>(w, row_bytes, rows, cols, y, ys, 1, G, rows + 16)); });
        const double g4 = timed(reps, [&] { DISPATCH_T(type, launch_gs<t>(w, row_bytes, rows, cols, y, ys, 4, G, rows + 16)); });
        snprintf(label, sizeof label, "G=%d", G);
        printf("%-22s %9.2f %9.2f %11.0f\n", label, g1, g4, wbytes / (g4 * 1e3));
        const double z1 = timed(reps, [&] { DISPATCH_T(type, launch_gs<t>(w, row_bytes, rows, cols, y, 0, 1, G, rows + 16)); });
        const double z4 = timed(reps, [&] { DISPATCH_T(type, launch_gs<t>(w, row_bytes, rows, cols, y, 0, 4, G, rows + 16)); });
        snprintf(label, sizeof label, "G=%d ys=0", G);
        printf("%-22s %9.2f %9.2f %11.0f\n", label, z1, z4, wbytes / (z4 * 1e3));
    }

    // T separate single-row launches: the cost of re-reading the weights instead of fusing rows
    const double f4 = 4.0 * timed(reps, [&] { fnx::kq_gemv(type, w, row_bytes, rows, cols, y, 1, g_out, rows + 16, 0, nullptr); });
    printf("%-22s %9s %9.2f %11.0f\n", "4 x T=1 launches", "-", f4, wbytes / (f4 * 1e3));
    printf("\ny bytes for 4 rows: %.1f KiB (weights %.1f MiB)\n", 4.0 * nb32 * sizeof(block_q8_1) / 1024.0, wbytes / (1024 * 1024));
    printf("done\n");
    return 0;
}
