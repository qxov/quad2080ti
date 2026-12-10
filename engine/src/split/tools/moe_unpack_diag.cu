// tools/moe_unpack_diag.cu - attribution of the IQ3_S gate|up GEMV's gap to the plain-read ceiling.
//
// moe_gemv_bench measures the real kernel (moe.cuh's k_moe_gu_sd through qdot_multi.cuh's mq3s) far below a plain
// streaming read of the same bytes. This file runs the engine's own loop and the engine's own expressions with one
// stage switched off at a time, on the same geometry (NJOB experts x 320 rows x N columns, 32 lanes a row, 8 lanes
// share one 256-value block, the experts rotate every launch), so the gap can be placed:
//   MODE 0  the weight loads only - what mq3s::load reads from the block, nothing else
//   MODE 1  + the 8 iq3s_grid codebook gathers (indices from the data)
//   MODE 2  the gathers at a fixed index: same instruction count, no per-lane random sectors
//   MODE 3  + the sign fold (__vcmpne4 / __vsub4)
//   MODE 4  + the dot product against the window's q8_1 rows (= the real inner loop)
//   MODE 5  MODE 4 with the block read out of a decode-friendly repack instead of ggml's layout: the 64 qs bytes as one
//           8-byte load a lane, and the per-sub-block signs/qh/scale nibble packed into one 4-byte load (98 B of a
//           block instead of 110). Nothing else changes: same dp4a against the same values.
// MODE 0..3 are measurement only - their sums are deliberately not the model's answers.
// Build (as the engine's kernel objects):
//   cd engine/src/split && nvcc -std=c++17 -O3 -arch=sm_75 --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_NCARD=4 -DFNX_ARCH=75 -DFNX_27B=0 -DFNX_MD=1 \
//     -Isrc -Itools -I../../include -o /tmp/moe_unpack_diag tools/moe_unpack_diag.cu
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/kernels_all.cu"

using namespace fnx;

namespace bmk {

constexpr int B_ROWS = 320, B_COLS = 2560, B_NJOB = 10, B_NEXP = 256;   // one card's gate|up slice
#define QC(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(_e)); std::exit(1); } } while (0)

// a copy of qdot_multi.cuh's mq3s with the stages switchable
template <int MODE>
struct mq3s_probe {
    int gl[4], gh[4];
    int sc;
    float wh;
    int i2;

    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;

        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;

        const int qh = bq3->qh[iqs / 2];

        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;

        sc = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        wh = __half2float(bq3->d);
        i2 = iqs / 2;

        if (MODE == 0) {                        // the bytes of the block, nothing else
            gl[0] = qs[0] + qs[1] + qs[2] + qs[3] + qh + signs_packed_8[0] + sc + (int) wh;
            return;
        }
#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const int ia = MODE == 2 ? 0 : (qs[l0 + 0] | ((qh << (8 - l0)) & 0x100));
            const int ib = MODE == 2 ? 0 : (qs[l0 + 1] | ((qh << (7 - l0)) & 0x100));
            const int2 grid_pos = make_int2(iq3s_grid[ia], iq3s_grid[ib]);
            if (MODE == 1) { gl[i] = grid_pos.x; gh[i] = grid_pos.y; continue; }
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            gl[i] = __vsub4(grid_pos.x ^ signs0, signs0);
            gh[i] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
    }

    template <int MC, class Rows>
    __device__ __forceinline__ void add(Rows rows, int j0, int n, float* tmp) const {
#pragma unroll
        for (int j = j0; j < j0 + MC; ++j) {
            if (j >= n) break;
            const block_q8_1* bq8_1 = rows(j);
            if (MODE <= 3) { tmp[j] += (float) (gl[0] + gh[0] + bq8_1[i2].qs[0]); continue; }
            int sumi = 0;
#pragma unroll
            for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
                const int u0 = get_int_b4(bq8_1[i2].qs, l0 + 0);
                const int u1 = get_int_b4(bq8_1[i2].qs, l0 + 1);
                sumi = qd_dp4a(gl[i], u0, sumi);
                sumi = qd_dp4a(gh[i], u1, sumi);
            }
            sumi *= sc;
            tmp[j] += wh * __low2float(bq8_1[i2].ds) * sumi;
        }
    }
};

// MODE 5's repacked block: 8 sub-blocks, each with its 8 qs bytes and its 4 packed bytes (signs, qh, the scale), and
// the block's d on its own. 8*8 + 8*4 + 2 = 98 bytes of a block.
struct iq3s_d {
    uint64_t qs[8];
    uint32_t misc[8];        // bits 0..15 signs, 16..23 qh, 24..31 the scale (already 1 + 2*n)
    ggml_half d;
    uint16_t pad;
};
static_assert(sizeof(iq3s_d) == 104, "repacked block size");

// the repack's rule, in one place so the kernel and the host agree
__host__ __device__ __forceinline__ iq3s_d repack_iq3s(const block_iq3_s& b) {
    iq3s_d r{};
    for (int m = 0; m < 8; ++m) {
        uint64_t q = 0;
        for (int k = 0; k < 8; ++k) q |= (uint64_t) b.qs[8 * m + k] << (8 * k);
        r.qs[m] = q;
        const int sc = 1 + 2 * ((b.scales[m / 2] >> ((m << 1) & 0x04)) & 0x0F);
        r.misc[m] = (uint32_t) b.signs[2 * m] | ((uint32_t) b.signs[2 * m + 1] << 8) |
                    ((uint32_t) b.qh[m] << 16) | ((uint32_t) sc << 24);
    }
    r.d = b.d;
    return r;
}

template <int MODE>
struct mq3s_rep {
    int gl[4], gh[4];
    int sc;
    float wh;
    int i2;

    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const iq3s_d* bq = (const iq3s_d*) vbq + kbx;
        const uint64_t qp = bq->qs[iqs / 2];
        const uint8_t* qs = (const uint8_t*) &qp;
        const uint32_t mi = bq->misc[iqs / 2];
        sc = (int) (mi >> 24);
        const int qh = (int) ((mi >> 16) & 0xFF);
        const uint16_t signs16 = (uint16_t) (mi & 0xFFFF);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs16;
        wh = __half2float(bq->d);
        i2 = iqs / 2;
#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const int2 grid_pos = make_int2(
                iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            gl[i] = __vsub4(grid_pos.x ^ signs0, signs0);
            gh[i] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
    }

    template <int MC, class Rows>
    __device__ __forceinline__ void add(Rows rows, int j0, int n, float* tmp) const {
#pragma unroll
        for (int j = j0; j < j0 + MC; ++j) {
            if (j >= n) break;
            const block_q8_1* bq8_1 = rows(j);
            int sumi = 0;
#pragma unroll
            for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
                const int u0 = get_int_b4(bq8_1[i2].qs, l0 + 0);
                const int u1 = get_int_b4(bq8_1[i2].qs, l0 + 1);
                sumi = qd_dp4a(gl[i], u0, sumi);
                sumi = qd_dp4a(gh[i], u1, sumi);
            }
            sumi *= sc;
            tmp[j] += wh * __low2float(bq8_1[i2].ds) * sumi;
        }
    }
};

// job_rows' loop, with the probe's holder
template <int G, int TT, int MODE>
__device__ __forceinline__ void probe_rows(const char* wr, bool live, int ncols, int n, const block_q8_1* y,
                                           const int* ys, int y_stride, float* tmp) {
    constexpr int qk = qtraits<T_IQ3_S>::qk;
    constexpr int vdr = vdr_of<T_IQ3_S>();
    constexpr int per_block = per_block_of<T_IQ3_S>();
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    const int bsz = MODE == 5 ? sizeof(iq3s_d) : (int) sizeof(block_iq3_s);
    if (live)
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
            const char* vb = wr + (size_t) kbx * bsz;
            if constexpr (MODE == 5) {
                mq3s_rep<5> m;
                m.load(vb, 0, kqs);
                m.template add<1>([&](int j) { return y + (size_t) ys[j] * y_stride + kby; }, 0, n, tmp);
            } else {
                mq3s_probe<MODE> m;
                m.load(vb, 0, kqs);
                m.template add<1>([&](int j) { return y + (size_t) ys[j] * y_stride + kby; }, 0, n, tmp);
            }
        }
}

// k_moe_gu_sd's shape without the shared-expert blocks. STORE: reduce the row's lanes and write it out (the run's
// MODE 4 / MODE 5 equivalence check); otherwise the sum is kept live without a store.
template <int G, int TT, int MODE, bool STORE>
__global__ void __launch_bounds__(Q8S_THREADS) k_probe(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    probe_rows<G, TT, MODE>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    if (STORE) {
        float v = tmp[0];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (threadIdx.x % G == 0) out[(size_t) ji * w.nrows + row] = v;
    } else if (tmp[0] == 12345.678f && live) out[row] = tmp[0];       // keep the work live, no real store
}

template <int MODE>
double run(int reps, const char* wa, size_t sa, const std::vector<Job>& jobs_host, Job* dj, const int* njobs,
           const block_q8_1* y, float* out) {
    const int G = 32;
    const dim3 grid((B_ROWS + Q8S_THREADS / G - 1) / (Q8S_THREADS / G), B_NJOB);
    const size_t row_a = MODE == 5 ? (size_t) (B_COLS / QK_K) * sizeof(iq3s_d) : (size_t) (B_COLS / QK_K) * sizeof(block_iq3_s);
    auto launch = [&]() { k_probe<G, 1, MODE, false><<<grid, Q8S_THREADS>>>(MoeW{ wa, sa, row_a, B_ROWS, B_COLS, nullptr }, dj, njobs, y, out); };
    launch();
    QC(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) {
        std::vector<Job> j2 = jobs_host;
        for (int j = 0; j < B_NJOB; ++j) j2[j].w = (r * B_NJOB + j) % B_NEXP;   // new experts every launch: DRAM reads
        QC(cudaMemcpy(dj, j2.data(), sizeof(Job) * B_NJOB, cudaMemcpyHostToDevice));
        launch();
    }
    cudaEventRecord(e1);
    QC(cudaDeviceSynchronize());
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    const double bytes = (double) B_NJOB * B_ROWS * B_COLS / QK_K * (MODE == 5 ? sizeof(iq3s_d) : sizeof(block_iq3_s));
    return bytes / (ms * 1e-3 / reps) / 1e9;
}

// the repack has to be the same arithmetic: run MODE 4 and MODE 5 with stores on the same experts and compare
bool verify(const char* wa, size_t sa, const char* wa5, size_t sa5, Job* dj, const int* njobs,
            const block_q8_1* y, float* o4, float* o5) {
    const int G = 32;
    const dim3 grid((B_ROWS + Q8S_THREADS / G - 1) / (Q8S_THREADS / G), B_NJOB);
    k_probe<G, 1, 4, true><<<grid, Q8S_THREADS>>>(MoeW{ wa, sa, (size_t) (B_COLS / QK_K) * sizeof(block_iq3_s), B_ROWS, B_COLS, nullptr }, dj, njobs, y, o4);
    k_probe<G, 1, 5, true><<<grid, Q8S_THREADS>>>(MoeW{ wa5, sa5, (size_t) (B_COLS / QK_K) * sizeof(iq3s_d), B_ROWS, B_COLS, nullptr }, dj, njobs, y, o5);
    QC(cudaDeviceSynchronize());
    std::vector<float> a((size_t) B_NJOB * B_ROWS), b(a.size());
    QC(cudaMemcpy(a.data(), o4, sizeof(float) * a.size(), cudaMemcpyDeviceToHost));
    QC(cudaMemcpy(b.data(), o5, sizeof(float) * b.size(), cudaMemcpyDeviceToHost));
    int bad = 0; double worst = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0) { ++bad; worst = std::max(worst, std::fabs((double) a[i] - (double) b[i])); }
    std::printf("  repack equivalence: %d of %d rows differ, worst |delta| %.3g -> %s\n", bad, (int) a.size(), worst,
                bad ? "MISMATCH" : "identical bits");
    return bad == 0;
}

}  // namespace bmk

int main(int argc, char** argv) {
    using namespace bmk;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 40;
    QC(cudaSetDevice(0));
    const int bpr = B_COLS / QK_K;
    const size_t row_a = (size_t) bpr * sizeof(block_iq3_s), sa = (size_t) B_ROWS * row_a;
    const size_t row_a5 = (size_t) bpr * sizeof(iq3s_d), sa5 = (size_t) B_ROWS * row_a5;
    char* wa = nullptr;
    QC(cudaMalloc(&wa, (size_t) B_NEXP * sa));
    char* wa5 = nullptr;
    QC(cudaMalloc(&wa5, (size_t) B_NEXP * sa5));
    std::mt19937 g(12345);
    std::vector<char> h(sa);
    for (auto& c : h) c = (char) (g() & 0xff);
    std::vector<char> h5(sa5);                                    // the same values, decode-friendly layout
    {
        const block_iq3_s* src = (const block_iq3_s*) h.data();
        iq3s_d* dst = (iq3s_d*) h5.data();
        for (int b = 0; b < B_ROWS * bpr; ++b) dst[b] = repack_iq3s(src[b]);
    }
    for (int e = 0; e < B_NEXP; ++e) {
        QC(cudaMemcpy(wa + (size_t) e * sa, h.data(), sa, cudaMemcpyHostToDevice));
        QC(cudaMemcpy(wa5 + (size_t) e * sa5, h5.data(), sa5, cudaMemcpyHostToDevice));
    }

    std::vector<Job> jobs(B_NJOB);
    for (int j = 0; j < B_NJOB; ++j) { jobs[j] = Job{}; jobs[j].n = 1; jobs[j].y[0] = 0; jobs[j].out[0] = j * B_ROWS; }
    Job* dj = nullptr;
    QC(cudaMalloc(&dj, sizeof(Job) * B_NJOB));
    QC(cudaMemcpy(dj, jobs.data(), sizeof(Job) * B_NJOB, cudaMemcpyHostToDevice));
    int* njobs = nullptr;
    QC(cudaMalloc(&njobs, sizeof(int)));
    QC(cudaMemcpy(njobs, &B_NJOB, sizeof(int), cudaMemcpyHostToDevice));
    block_q8_1* y = nullptr;
    QC(cudaMalloc(&y, (size_t) (B_COLS / QK8_1) * sizeof(block_q8_1)));
    QC(cudaMemset(y, 0x11, (size_t) (B_COLS / QK8_1) * sizeof(block_q8_1)));
    float* out = nullptr;
    QC(cudaMalloc(&out, (size_t) B_NJOB * B_ROWS * sizeof(float)));
    float* out5 = nullptr;
    QC(cudaMalloc(&out5, (size_t) B_NJOB * B_ROWS * sizeof(float)));

    verify(wa, sa, wa5, sa5, dj, njobs, y, out, out5);

    std::printf("IQ3_S gate|up inner loop, T=1: %d experts x %d rows x %d cols per launch, reps %d\n", B_NJOB, B_ROWS, B_COLS, reps);
    std::printf("  MODE 0  block bytes only .......... %7.1f GB/s\n", run<0>(reps, wa, sa, jobs, dj, njobs, y, out));
    std::printf("  MODE 1  + codebook gathers ........ %7.1f GB/s\n", run<1>(reps, wa, sa, jobs, dj, njobs, y, out));
    std::printf("  MODE 2  gathers, fixed index ...... %7.1f GB/s\n", run<2>(reps, wa, sa, jobs, dj, njobs, y, out));
    std::printf("  MODE 3  + sign fold ............... %7.1f GB/s\n", run<3>(reps, wa, sa, jobs, dj, njobs, y, out));
    std::printf("  MODE 4  + dot product (= real) .... %7.1f GB/s\n", run<4>(reps, wa, sa, jobs, dj, njobs, y, out));
    std::printf("  MODE 5  repacked block + dot ...... %7.1f GB/s\n", run<5>(reps, wa5, sa5, jobs, dj, njobs, y, out));
    cudaFree(wa); cudaFree(wa5); cudaFree(dj); cudaFree(njobs); cudaFree(y); cudaFree(out); cudaFree(out5);
    return 0;
}
