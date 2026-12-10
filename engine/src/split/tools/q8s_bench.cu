// Standalone microbench for the dense Q8 GEMV (k_q8s) on the real per-card decode
// shapes taken from the production nsys geometry (grid -> rows):
//   <1,1,1,0> grid=320  rows=2560  cols=2560   x51/round  10.3us
//   <1,4,1,1> grid=416  rows=13312 cols=2560   x13/round  72.0us   (3 segs)
//   <1,4,1,0> grid=461  rows=14752 cols=2560   x1/round   78.9us
//   <1,4,1,0> grid=1940 rows=62080 cols=2560   x1/round  324.7us   (lm_head)
//   <1,1,1,0> grid=80   rows=640   cols=6144   x1/round    5.2us   (ssm_out)
// Each shape runs over M distinct weight copies (>> L2) so every launch streams
// from DRAM like production does; also reports a raw read-bandwidth probe.
//
// build (dickpic, STRATA-TP-4/engine):
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] \
//     --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 \
//     -DFNX_KPART=6 -Isrc -Itools -I../../include tools/q8s_bench.cu -o /tmp/q8s_bench -lcudart
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <random>

#include "kernels_all.cu"

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

// ---- raw read bandwidth probe ----
__global__ void read_probe(const int8_t* __restrict__ p, size_t n, int8_t* sink) {
    size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 16;
    size_t stride = (size_t) gridDim.x * blockDim.x * 16;
    int s = 0;
    for (; i + 16 <= n; i += stride) {
        longlong4 v = *((const longlong4*) (p + i));
        s += (int) (v.x + v.y + v.z + v.w);
    }
    if (s == 0x7f7f7f7f) *sink = 1;
}

static void bw_probe(int reps) {
    size_t n = 512ull << 20;  // 512 MiB
    int8_t* p; int8_t* sink;
    CK(cudaMalloc(&p, n));
    CK(cudaMalloc(&sink, 16));
    CK(cudaMemset(p, 1, n));
    read_probe<<<68 * 16, 256>>>(p, n, sink);
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) read_probe<<<68 * 16, 256>>>(p, n, sink);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    double gb = (double) n * reps / 1e9;
    printf("raw read probe:     %8.1f us/read  %7.1f GB/s\n", ms * 1e3 / reps, gb / (ms * 1e-3));
    cudaFree(p); cudaFree(sink);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

struct W {
    int rows, cols;
    size_t wq_bytes, wd_bytes;
    std::vector<int8_t*> q;
    std::vector<uint16_t*> d;
    void init(int r_, int c_, int m_, unsigned seed) {
        rows = r_; cols = c_;
        wq_bytes = (size_t) r_ * c_;
        wd_bytes = (size_t) r_ * (c_ / 32) * 2;
        q.resize(m_); d.resize(m_);
        std::vector<int8_t> hq(wq_bytes);
        std::vector<uint16_t> hd(wd_bytes / 2);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> qb(-127, 127);
        for (auto& v : hq) v = (int8_t) qb(rng);
        for (auto& v : hd) v = 0x3800;
        for (int i = 0; i < m_; ++i) {
            CK(cudaMalloc(&q[i], wq_bytes));
            CK(cudaMalloc(&d[i], wd_bytes));
            CK(cudaMemcpy(q[i], hq.data(), wq_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d[i], hd.data(), wd_bytes, cudaMemcpyHostToDevice));
        }
    }
    double bytes() const { return (double) wq_bytes + wd_bytes; }
};

static block_q8_1* act_for(int cols, int8_t** ptq, float** ptd) {
    int nb = cols / 32;                       // one token
    block_q8_1* a;
    CK(cudaMalloc(&a, sizeof(block_q8_1) * nb));
    std::vector<block_q8_1> h(nb);
    std::mt19937 rng(9);
    for (int i = 0; i < nb; ++i) {
        float amax = 1.f;
        for (int j = 0; j < 32; ++j) h[i].qs[j] = (int8_t) (rng() % 200 - 100);
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs((float) h[i].qs[j]));
        h[i].GGML_COMMON_AGGR_S.d = __float2half(32.0f / amax);
        h[i].GGML_COMMON_AGGR_S.s = 0;
    }
    CK(cudaMemcpy(a, h.data(), sizeof(block_q8_1) * nb, cudaMemcpyHostToDevice));
    int8_t* tq; float* td;
    CK(cudaMalloc(&tq, cols));
    CK(cudaMalloc(&td, (size_t) nb * 4));
    std::vector<int8_t> htq(cols);
    std::vector<float> htd(nb);
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < 32; ++j) htq[i * 32 + j] = h[i].qs[j];
        htd[i] = __half2float(h[i].GGML_COMMON_AGGR_S.d);
    }
    CK(cudaMemcpy(tq, htq.data(), cols, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(td, htd.data(), (size_t) nb * 4, cudaMemcpyHostToDevice));
    fnx::q8_twins().push_back({(const char*) a, sizeof(block_q8_1) * nb, tq, td});
    *ptq = tq; *ptd = td;
    return a;
}

static float* g_out;   // one big output slab

template <int R, bool SPLIT, bool SEG>
static void run_shape(const char* name, W& w, W* wsegs[3], int* seg_rows, const block_q8_1* y, int8_t* tq, float* td,
                      int T, int reps, cudaStream_t st) {
    const int nrows = SEG ? seg_rows[0] + seg_rows[1] + seg_rows[2] : w.rows;
    double bpd = 0;   // bytes per launch
    for (int s = 0; SEG && s < 3; ++s) bpd += (double) seg_rows[s] * w.cols * (1.0 + 2.0 / 32);
    if (!SEG) bpd = w.bytes();
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto launch = [&](int i) {
        fnx::Q8Segs g{};
        if (SEG) {
            int end = 0;
            for (int s = 0; s < 3; ++s) {
                end += seg_rows[s];
                g.q[s] = wsegs[s]->q[i], g.d[s] = wsegs[s]->d[i], g.out[s] = g_out + (size_t) s * 16384, g.end[s] = end, g.stride[s] = 16384;
            }
            for (int s = 3; s < fnx::Q8S_SEGS; ++s) g.q[s] = g.q[0], g.d[s] = g.d[0], g.out[s] = g.out[0], g.end[s] = end, g.stride[s] = 16384;
        } else {
            for (int s = 0; s < fnx::Q8S_SEGS; ++s) g.q[s] = w.q[i], g.d[s] = w.d[i], g.out[s] = g_out, g.end[s] = w.rows, g.stride[s] = w.rows;
        }
        if (SPLIT) fnx::q8s_launch<R, SPLIT, SEG>(g, nrows, w.cols, y, tq, td, T, st);
        else fnx::q8s_launch<R, SPLIT, SEG>(g, nrows, w.cols, y, (int8_t*) nullptr, (float*) nullptr, T, st);
    };
    launch(0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int m = (int) w.q.size();
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < reps; ++i) launch(i % m);
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    double us = ms * 1e3 / reps;
    printf("  %-34s %8.2f us   %7.1f GB/s\n", name, us, bpd / (us * 1e3));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    int reps = argc > 2 ? atoi(argv[2]) : 60;
    int probe = argc > 3 ? atoi(argv[3]) : 3;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    printf("device %d: %s SMs=%d mem=%dMHz busw=%dbit\n", dev, prop.name,
           prop.multiProcessorCount, prop.memoryClockRate / 1000, prop.memoryBusWidth);
    if (probe) bw_probe(probe);

    CK(cudaMalloc(&g_out, (size_t) 62080 * 4 * 2));

    // shape -> (rows, cols, copies)
    W w_ple, w_mid, w_lm, w_ssm, w_s0, w_s1, w_s2;
    w_ple.init(2560, 2560, 8, 11);      // grid 320
    w_s0.init(4096, 2560, 2, 13);       // grid 416 segs (3 distinct matrices, 13312 rows total)
    w_s1.init(4096, 2560, 2, 14);
    w_s2.init(5120, 2560, 2, 15);
    w_mid.init(14752, 2560, 2, 17);     // grid 461
    w_lm.init(62080, 2560, 1, 19);      // grid 1940
    w_ssm.init(640, 6144, 12, 23);      // grid 80

    int8_t *tq2560, *tq6144; float *td2560, *td6144;
    block_q8_1* y2560 = act_for(2560, &tq2560, &td2560);
    block_q8_1* y6144 = act_for(6144, &tq6144, &td6144);

    printf("\n== production-like (cycling >L2 weight copies, T=1) ==\n");
    run_shape<1, true, false>("ple 2560x2560 split", w_ple, nullptr, nullptr, y2560, tq2560, td2560, 1, reps, 0);
    run_shape<1, false, false>("ple 2560x2560 no-split", w_ple, nullptr, nullptr, y2560, nullptr, nullptr, 1, reps, 0);
    int segs[3] = { 4096, 4096, 5120 };
    W* wsegs[3] = { &w_s0, &w_s1, &w_s2 };
    run_shape<4, true, true>("qkvz segs 13312x2560 split", w_s0, wsegs, segs, y2560, tq2560, td2560, 1, reps, 0);
    run_shape<4, false, true>("qkvz segs 13312x2560 no-split", w_s0, wsegs, segs, y2560, nullptr, nullptr, 1, reps, 0);
    run_shape<4, true, false>("mid 14752x2560 split", w_mid, nullptr, nullptr, y2560, tq2560, td2560, 1, reps, 0);
    run_shape<4, true, false>("lm 62080x2560 split", w_lm, nullptr, nullptr, y2560, tq2560, td2560, 1, reps, 0);
    run_shape<1, true, false>("ssm_out 640x6144 split", w_ssm, nullptr, nullptr, y6144, tq6144, td6144, 1, reps, 0);
    run_shape<1, false, false>("ssm_out 640x6144 no-split", w_ssm, nullptr, nullptr, y6144, nullptr, nullptr, 1, reps, 0);

    printf("\n== verify-pass T=4 ==\n");
    run_shape<1, true, false>("ple 2560x2560 T4 split", w_ple, nullptr, nullptr, y2560, tq2560, td2560, 4, reps, 0);
    run_shape<4, true, false>("lm 62080x2560 T4 split", w_lm, nullptr, nullptr, y2560, tq2560, td2560, 4, reps, 0);

    printf("done\n");
    return 0;
}
