// tools/moe_gemv_bench.cu - one routed expert's gate|up GEMV (moe.cuh's k_moe_gu_sd) measured alone, at the decode shapes:
// NJOB jobs of T rows each, 320 rows of N columns per card.  Prints the kernel's GB/s of weight bytes and, beside it, a
// plain streaming read of the same bytes: the gap between the two is what the type's decode arithmetic costs, which is
// what the decode path's ~170 GB/s has against.  Synthetic weights: no model, no server, no port.
//   build: see the note at the bottom; run: moe_gemv_bench [reps]
#include <algorithm>
#include <random>
#include <vector>

#include "../src/kernels_all.cu"      // the whole kernel world: dense.cuh and moe.cuh need kcommon.cuh's helpers

using namespace fnx;              // GgmlType, the block types and the launchers all live in fnx's anonymous namespace

namespace bmk {   // not anonymous: kernels.cu's own anonymous namespace would make the plain ones ambiguous

// the decode geometry per card: gate|up rows of one expert (2*FF split four ways), N columns
constexpr int ROWS = 320, COLS = 2560, NJOB = 10, NEXP = 256;   // NEXP experts: a working set no card's L2 holds, so the reads are DRAM reads

#define QK_CHECK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(_e)); std::exit(1); } } while (0)

// the bits of an output buffer: two builds of this file (FNX_MD=0 and FNX_MD=1) must print the same value
unsigned long long hash_bits(const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*) p;
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

// a plain read of the same bytes: 16-byte loads, nothing but a sum. The layout ceiling for the kernel below.
__global__ void k_read(const uint4* p, size_t n16, unsigned* sink) {
    unsigned s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 0xdeadbeefu) *sink = s;   // keep the loads
}

template <GgmlType T> struct Blk;
template <> struct Blk<T_IQ2_S>    { using type = block_iq2_s; };
template <> struct Blk<T_IQ3_XXS>  { using type = block_iq3_xxs; };
template <> struct Blk<T_IQ3_S>    { using type = block_iq3_s; };
template <> struct Blk<T_IQ4_NL>   { using type = block_iq4_nl; };

template <GgmlType TA>
void bench(int reps, int rows, const char* tag) {
    using B = typename Blk<TA>::type;
    const int qk = qtraits<TA>::qk;
    if (COLS % qk) { std::printf("%s: %d columns is not a whole number of %d-wide blocks\n", tag, COLS, qk); return; }
    const size_t row_a = (size_t) (COLS / qk) * sizeof(B), sa = (size_t) ROWS * row_a;
    char* wa = nullptr;
    QK_CHECK(cudaMalloc(&wa, (size_t) NEXP * sa));
    std::mt19937 g(12345);
    std::vector<char> h(sa);
    for (size_t i = 0; i < sa; ++i) h[i] = (char) (g() & 0xff);
    for (int e = 0; e < NEXP; ++e) QK_CHECK(cudaMemcpy(wa + (size_t) e * sa, h.data(), sa, cudaMemcpyHostToDevice));
    // the activations: T rows of q8_1 over COLS
    block_q8_1* y = nullptr;
    QK_CHECK(cudaMalloc(&y, (size_t) (rows + 1) * (COLS / QK8_1) * sizeof(block_q8_1)));
    QK_CHECK(cudaMemset(y, 0x11, (size_t) (rows + 1) * (COLS / QK8_1) * sizeof(block_q8_1)));
    std::vector<Job> jobs(NJOB);
    for (int j = 0; j < NJOB; ++j) {
        jobs[j] = Job{};
        jobs[j].n = rows;
        for (int k = 0; k < rows; ++k) { jobs[j].y[k] = k; jobs[j].out[k] = k * 4096 + j * ROWS; }
    }
    int* njobs = nullptr;
    QK_CHECK(cudaMalloc(&njobs, sizeof(int)));
    QK_CHECK(cudaMemcpy(njobs, &NJOB, sizeof(int), cudaMemcpyHostToDevice));
    Job* dj = nullptr;
    QK_CHECK(cudaMalloc(&dj, sizeof(Job) * NJOB));
    QK_CHECK(cudaMemcpy(dj, jobs.data(), sizeof(Job) * NJOB, cudaMemcpyHostToDevice));
    float* out = nullptr;
    QK_CHECK(cudaMalloc(&out, (size_t) (rows + 1) * 4096 * ROWS * sizeof(float)));
    QK_CHECK(cudaMemset(out, 0, (size_t) (rows + 1) * 4096 * ROWS * sizeof(float)));
    MoeW w;
    w.wa = wa; w.sa = sa; w.row_a = row_a; w.nrows = ROWS; w.ncols = COLS; w.ep = nullptr;
    ShexpDown sd{};                                   // no shared expert rows: the routed part alone
    cudaStream_t s = nullptr;
    gu_sd_launch<TA>(rows, w, dj, njobs, NJOB, y, out, s, sd);   // one warm-up
    QK_CHECK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        for (int j = 0; j < NJOB; ++j) jobs[j].w = (r * NJOB + j) % NEXP;      // a different set of experts every launch
        QK_CHECK(cudaMemcpy(dj, jobs.data(), sizeof(Job) * NJOB, cudaMemcpyHostToDevice));
        cudaEventRecord(e0, s);
        gu_sd_launch<TA>(rows, w, dj, njobs, NJOB, y, out, s, sd);
        cudaEventRecord(e1, s);
        QK_CHECK(cudaStreamSynchronize(s));
        float v; cudaEventElapsedTime(&v, e0, e1);
        ms.push_back(v);
    }
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    const double bytes = (double) NJOB * ROWS * COLS / qk * sizeof(B);
    std::printf("%-24s T=%-2d  %7.1f us  %7.1f GB/s  (%.3f B/weight)\n", tag, rows, med * 1e3, bytes / (med * 1e-3) / 1e9,
                (double) sa / ((double) ROWS * COLS));

    // the same bytes, read plainly: the layout's ceiling on this card
    unsigned* sink = nullptr;
    QK_CHECK(cudaMalloc(&sink, 4));
    const size_t n16 = (size_t) NEXP * sa / 16;
    cudaEventRecord(e0, s);
    for (int r = 0; r < reps; ++r) k_read<<<1024, 256, 0, s>>>((const uint4*) wa, n16, sink);
    cudaEventRecord(e1, s);
    QK_CHECK(cudaStreamSynchronize(s));
    float rd; cudaEventElapsedTime(&rd, e0, e1);
    const double bytes_all = (double) NEXP * ROWS * COLS / qk * sizeof(B);
    std::printf("%-24s        %7.1f us  %7.1f GB/s  (plain read of all %d experts)\n", "", rd * 1e3 / reps,
                bytes_all / (rd * 1e-3 / reps) / 1e9, NEXP);
    // the answers' bits: the same file built with FNX_MD=0 has to print the same number
    std::vector<float> ho((size_t) (rows + 1) * 4096 * ROWS);
    QK_CHECK(cudaMemcpy(ho.data(), out, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("%-24s        out bits: %016llx\n", "", hash_bits(ho.data(), ho.size() * sizeof(float)));
    cudaFree(wa); cudaFree(y); cudaFree(out); cudaFree(njobs); cudaFree(dj); cudaFree(sink);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// down: nrows of N over ffs columns, one thread per (row, 32-column unit) (moe.cuh's k_moe_down)
constexpr int D_ROWS = 2560, D_COLS = 160;

template <GgmlType TA>
void bench_down(int reps, int rows, const char* tag) {
    using B = typename Blk<TA>::type;
    const int qk = qtraits<TA>::qk;
    if (!unit_ok<TA>(DN_U) || D_COLS / DN_U > DN_MAXB) { std::printf("%s: the launcher refuses this shape\n", tag); return; }
    const size_t row_a = (size_t) (D_COLS / qk) * sizeof(B), sa = (size_t) D_ROWS * row_a;
    char* wa = nullptr;
    QK_CHECK(cudaMalloc(&wa, (size_t) NEXP * sa));
    std::mt19937 g(999);
    std::vector<char> h(sa);
    for (size_t i = 0; i < sa; ++i) h[i] = (char) (g() & 0xff);
    for (int e = 0; e < NEXP; ++e) QK_CHECK(cudaMemcpy(wa + (size_t) e * sa, h.data(), sa, cudaMemcpyHostToDevice));
    // the gate|up rows the pairs' h comes from: njobs * T rows of 2 * ffs floats
    float* gu = nullptr;
    QK_CHECK(cudaMalloc(&gu, (size_t) NJOB * rows * 2 * D_COLS * sizeof(float)));
    QK_CHECK(cudaMemset(gu, 0x11, (size_t) NJOB * rows * 2 * D_COLS * sizeof(float)));
    std::vector<Job> jobs(NJOB);
    for (int j = 0; j < NJOB; ++j) {
        jobs[j] = Job{};
        jobs[j].n = rows;
        for (int k = 0; k < rows; ++k) { jobs[j].y[k] = j * rows + k; jobs[j].out[k] = k * NJOB + j; }
    }
    int* njobs = nullptr;
    QK_CHECK(cudaMalloc(&njobs, sizeof(int)));
    QK_CHECK(cudaMemcpy(njobs, &NJOB, sizeof(int), cudaMemcpyHostToDevice));
    Job* dj = nullptr;
    QK_CHECK(cudaMalloc(&dj, sizeof(Job) * NJOB));
    float* out = nullptr;
    QK_CHECK(cudaMalloc(&out, (size_t) (rows * NJOB + 1) * D_ROWS * sizeof(float)));
    QK_CHECK(cudaMemset(out, 0, (size_t) (rows * NJOB + 1) * D_ROWS * sizeof(float)));
    MoeW w;
    w.wa = wa; w.sa = sa; w.row_a = row_a; w.nrows = D_ROWS; w.ncols = D_COLS; w.ep = nullptr;
    cudaStream_t s = nullptr;
    const int rpb = DN_THREADS / (D_COLS / DN_U), nh = NJOB * (D_COLS / DN_U);
    const dim3 grid((D_ROWS + rpb - 1) / rpb, NJOB);
    const size_t smem = sizeof(float) * rows * DN_THREADS;
    const auto launch = [&] { k_moe_down<TA, false><<<grid, DN_THREADS, smem, s>>>(w, dj, njobs, gu, out); };
    launch();
    QK_CHECK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        for (int j = 0; j < NJOB; ++j) jobs[j].w = (r * NJOB + j) % NEXP;
        QK_CHECK(cudaMemcpy(dj, jobs.data(), sizeof(Job) * NJOB, cudaMemcpyHostToDevice));
        cudaEventRecord(e0, s);
        launch();
        cudaEventRecord(e1, s);
        QK_CHECK(cudaStreamSynchronize(s));
        float v; cudaEventElapsedTime(&v, e0, e1);
        ms.push_back(v);
    }
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    const double bytes = (double) NJOB * D_ROWS * D_COLS / qk * sizeof(B);
    std::printf("%-24s T=%-2d  %7.1f us  %7.1f GB/s  (%.3f B/weight)\n", tag, rows, med * 1e3, bytes / (med * 1e-3) / 1e9,
                (double) sa / ((double) D_ROWS * D_COLS));
    unsigned* sink = nullptr;
    QK_CHECK(cudaMalloc(&sink, 4));
    cudaEventRecord(e0, s);
    for (int r = 0; r < reps; ++r) k_read<<<1024, 256, 0, s>>>((const uint4*) wa, (size_t) NEXP * sa / 16, sink);
    cudaEventRecord(e1, s);
    QK_CHECK(cudaStreamSynchronize(s));
    float rd; cudaEventElapsedTime(&rd, e0, e1);
    const double bytes_all = (double) NEXP * D_ROWS * D_COLS / qk * sizeof(B);
    std::printf("%-24s        %7.1f us  %7.1f GB/s  (plain read of all %d experts)\n", "", rd * 1e3 / reps,
                bytes_all / (rd * 1e-3 / reps) / 1e9, NEXP);
    std::vector<float> ho((size_t) (rows * NJOB + 1) * D_ROWS);
    QK_CHECK(cudaMemcpy(ho.data(), out, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("%-24s        out bits: %016llx\n", "", hash_bits(ho.data(), ho.size() * sizeof(float)));
    cudaFree(wa); cudaFree(gu); cudaFree(out); cudaFree(njobs); cudaFree(dj); cudaFree(sink);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

}  // namespace bmk

using namespace bmk;

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 60;
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("no device\n"); return 1; }
    std::printf("== FNX_MD=%d: %s ==\n", FNX_MD, FNX_MD ? "one decode per weight block, the window's rows against it"
                                                        : "a decode per row (the form before qdot_multi.cuh)");
    for (int T = 1; T <= 6; ++T) {
        bench<T_IQ2_S>(reps, T, "gate|up IQ2_S (22)");
        bench<T_IQ3_XXS>(reps, T, "gate|up IQ3_XXS (18)");
        bench<T_IQ3_S>(reps, T, "gate|up IQ3_S (28)");
        bench_down<T_IQ4_NL>(reps, T, "down IQ4_NL (20)");
    }
    return 0;
}

// build (out of tree, from engine/src/split; the same defines the tp4 build uses):
//   nvcc -std=c++17 -O3 -arch=sm_75 --use_fast_math --expt-relaxed-constexpr -DFNX_NCARD=4 -DFNX_ARCH=75 -DFNX_27B=0 \
//        -Isrc -Itools -I../../include -o /tmp/moe_gemv_bench tools/moe_gemv_bench.cu
