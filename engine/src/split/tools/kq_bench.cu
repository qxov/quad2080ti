// Native dense reads: k_q8s (the Q8_0 upscale convert_small_tensors makes) vs k_gemv_kq (the GGUF's own quant read
// in place) on the real per-card decode geometry, both in ONE run so clocks and L2 are shared:
//   lm_head   62080x2560  file Q6_K    Q8S 324.7us (production)
//   mid       14752x2560  file Q6_K    Q8S  78.9us
//   qkvz      13312x2560  three matrices fused into one q8s launch (segs): 72.0us; native reads cannot fuse, so the
//             bench times the three launches on their own and prints them apart
//   ssm_out     640x6144  file Q6_K    Q8S   5.2us
// Weight bytes are random (perf only). The correctness checks need no reference implementation:
//   a) y rows 0 and 1 identical, n=2   -> outputs bit-identical (y_stride is right)
//   b) y rows 0 and 1 different        -> outputs differ (the kernel does not read one y row twice)
//   c) first k rows vs all rows        -> those k rows agree (row/grid mapping is right)
//
// build (dickpic, STRATA-TP-4/engine):
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] \
//     --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 \
//     -DFNX_KPART=6 -Isrc -Itools -I../../include tools/kq_bench.cu -o /tmp/kq_bench -lcudart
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

// elements per ggml block and bytes per block for the dense native types
struct TK { int type; const char* name; int per_block; int block_bytes; };
static const TK TKS[] = {
    { fnx::T_Q6_K,   "Q6_K",   256, 210 },
    { fnx::T_Q5_K,   "Q5_K",   256, 176 },
    { fnx::T_Q4_K,   "Q4_K",   256, 144 },
    { fnx::T_IQ4_NL, "IQ4_NL", 128,  66 },
    { fnx::T_IQ4_XS, "IQ4_XS", 256, 132 },
    { fnx::T_Q8_0,   "Q8_0",    32,  34 },   // diagnostic: same bytes as the Q8S arm, kq skeleton, cheap dp4a dot
};

struct Q8W {                       // the Q8S split layout: int8 rows + f16 scale per 32
    int rows = 0, cols = 0;
    size_t qbytes = 0, dbytes = 0;
    std::vector<int8_t*> q;
    std::vector<uint16_t*> d;
    void init(int r_, int c_, int copies, unsigned seed) {
        rows = r_; cols = c_;
        qbytes = (size_t) r_ * c_;
        dbytes = (size_t) r_ * (c_ / 32) * 2;
        std::vector<int8_t> hq(qbytes);
        std::vector<uint16_t> hd(dbytes / 2);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> qb(-127, 127);
        for (auto& v : hq) v = (int8_t) qb(rng);
        for (auto& v : hd) v = 0x3800;
        for (int i = 0; i < copies; ++i) {
            int8_t* p; uint16_t* s;
            CK(cudaMalloc(&p, qbytes)); CK(cudaMalloc(&s, dbytes));
            CK(cudaMemcpy(p, hq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(s, hd.data(), dbytes, cudaMemcpyHostToDevice));
            q.push_back(p); d.push_back(s);
        }
    }
    double bytes() const { return (double) qbytes + dbytes; }
    void free_all() { for (auto p : q) cudaFree(p); for (auto p : d) cudaFree(p); }
};

struct KW {                        // native: the file's quant blocks, copied verbatim
    int rows = 0, cols = 0, type = 0, per_block = 0, block_bytes = 0;
    size_t row_bytes = 0;
    std::vector<char*> p;
    void init(int r_, int c_, const TK& tk, int copies, unsigned seed) {
        rows = r_; cols = c_; type = tk.type; per_block = tk.per_block; block_bytes = tk.block_bytes;
        if (cols % per_block) { printf("cols %d not a multiple of %d\n", c_, per_block); exit(1); }
        row_bytes = (size_t) (cols / per_block) * block_bytes;
        std::vector<char> h(row_bytes * rows);
        std::mt19937 rng(seed);
        for (auto& v : h) v = (char) (rng() & 0xff);
        for (int i = 0; i < copies; ++i) {
            char* cp;
            CK(cudaMalloc(&cp, row_bytes * rows));
            CK(cudaMemcpy(cp, h.data(), row_bytes * rows, cudaMemcpyHostToDevice));
            p.push_back(cp);
        }
    }
    double bytes() const { return (double) row_bytes * rows; }
    void free_all() { for (auto cp : p) cudaFree(cp); }
};

static block_q8_1* act_for(int cols, int8_t** ptq = nullptr, float** ptd = nullptr, bool dup_first_row = false) {   // KQ_ROWS rows of q8_1, contiguous
    const int nb = cols / 32;
    block_q8_1* a;
    CK(cudaMalloc(&a, sizeof(block_q8_1) * nb * fnx::KQ_ROWS));
    std::vector<block_q8_1> h((size_t) nb * fnx::KQ_ROWS);
    std::mt19937 rng(9);
    for (int r = 0; r < fnx::KQ_ROWS; ++r)
        for (int i = 0; i < nb; ++i) {
            const size_t at = (size_t) r * nb + i;
            if (dup_first_row && r) { std::memcpy(&h[at], &h[i], sizeof(block_q8_1)); continue; }
            float amax = 1.f;
            for (int j = 0; j < 32; ++j) h[at].qs[j] = (int8_t) (rng() % 200 - 100);
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs((float) h[at].qs[j]));
            h[at].GGML_COMMON_AGGR_S.d = __float2half(1.0f / amax);
            h[at].GGML_COMMON_AGGR_S.s = 0;
        }
    CK(cudaMemcpy(a, h.data(), sizeof(block_q8_1) * nb * fnx::KQ_ROWS, cudaMemcpyHostToDevice));
    if (ptq && ptd) {   // the split twins k_q8s<R,SPLIT=true> reads instead of the q8_1 blocks
        int8_t* tq; float* td;
        CK(cudaMalloc(&tq, (size_t) cols * fnx::KQ_ROWS));
        CK(cudaMalloc(&td, (size_t) nb * fnx::KQ_ROWS * 4));
        std::vector<int8_t> htq((size_t) cols * fnx::KQ_ROWS);
        std::vector<float> htd((size_t) nb * fnx::KQ_ROWS);
        for (int r = 0; r < fnx::KQ_ROWS; ++r)
            for (int i = 0; i < nb; ++i) {
                for (int j = 0; j < 32; ++j) htq[(size_t) r * cols + i * 32 + j] = h[(size_t) r * nb + i].qs[j];
                htd[(size_t) r * nb + i] = __half2float(h[(size_t) r * nb + i].GGML_COMMON_AGGR_S.d);
            }
        CK(cudaMemcpy(tq, htq.data(), htq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(td, htd.data(), htd.size() * 4, cudaMemcpyHostToDevice));
        fnx::q8_twins().push_back({(const char*) a, sizeof(block_q8_1) * nb * fnx::KQ_ROWS, tq, td});
        *ptq = tq; *ptd = td;
    }
    return a;
}

static float* g_out;

// raw read bandwidth in this process, at this moment: prod is live on these cards, so the probe says what the
// machine can actually stream while the bench runs and both arms are compared against the same ceiling
__global__ void read_probe(const int8_t* __restrict__ p, size_t n, int8_t* sink) {
    size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 16;
    const size_t stride = (size_t) gridDim.x * blockDim.x * 16;
    int s = 0;
    for (; i + 16 <= n; i += stride) {
        longlong4 v = *((const longlong4*) (p + i));
        s += (int) (v.x + v.y + v.z + v.w);
    }
    if (s == 0x7f7f7f7f) *sink = 1;
}

static double bw_probe(int reps) {
    const size_t n = 512ull << 20;
    int8_t* p; int8_t* sink;
    CK(cudaMalloc(&p, n)); CK(cudaMalloc(&sink, 16));
    CK(cudaMemset(p, 1, n));
    read_probe<<<68 * 16, 256>>>(p, n, sink);
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) read_probe<<<68 * 16, 256>>>(p, n, sink);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    const double gbs = (double) n * reps / 1e9 / (ms * 1e-3);
    printf("raw read probe now: %7.1f GB/s\n\n", gbs);
    cudaFree(p); cudaFree(sink);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return gbs;
}

template <int R, bool SPLIT>
static double run_q8s(Q8W& w, int reps, const block_q8_1* y, int8_t* tq, float* td, int T) {
    fnx::Q8Segs g{};
    for (int s = 0; s < fnx::Q8S_SEGS; ++s) g.q[s] = w.q[0], g.d[s] = w.d[0], g.out[s] = g_out, g.end[s] = w.rows, g.stride[s] = w.rows;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    fnx::q8s_launch<R, SPLIT, false>(g, w.rows, w.cols, y, tq, td, T, 0);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i)
        fnx::q8s_launch<R, SPLIT, false>(g, w.rows, w.cols, y, tq, td, T, 0);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1e3 / reps;
}

static double run_kq(KW& w, int reps, const block_q8_1* y, int T, float* out, int stride, int pref) {
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    fnx::kq_gemv(w.type, w.p[0], w.row_bytes, w.rows, w.cols, y, T, out, stride, pref, nullptr);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) fnx::kq_gemv(w.type, w.p[0], w.row_bytes, w.rows, w.cols, y, T, out, stride, pref, nullptr);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1e3 / reps;
}

// the multi-row form: one weight-block load/unpack, T dots
static double run_kq_m(KW& w, int reps, const block_q8_1* y, int T, float* out, int stride) {
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    fnx::kq_gemv_multi(w.type, w.p[0], w.row_bytes, w.rows, w.cols, y, T, out, stride, nullptr);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) fnx::kq_gemv_multi(w.type, w.p[0], w.row_bytes, w.rows, w.cols, y, T, out, stride, nullptr);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1e3 / reps;
}

static bool checks(KW& w, const block_q8_1* y_same, const block_q8_1* y, const char* tname) {
    const int all = w.rows, k = std::min(256, all), st = 1024;   // stride between the y rows' outputs
    std::vector<float> a(2 * st), b(2 * st), c1(k), c2(k);
    fnx::kq_gemv(w.type, w.p[0], w.row_bytes, k, w.cols, y_same, 2, g_out, st, 0, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), g_out, sizeof(float) * 2 * st, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < k; ++i) if (a[i] != a[st + i]) ++bad;
    fnx::kq_gemv(w.type, w.p[0], w.row_bytes, k, w.cols, y, 2, g_out, st, 0, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(b.data(), g_out, sizeof(float) * 2 * st, cudaMemcpyDeviceToHost));
    int same = 0;
    for (int i = 0; i < k; ++i) if (b[i] == b[st + i]) ++same;
    fnx::kq_gemv(w.type, w.p[0], w.row_bytes, k, w.cols, y, 1, g_out, st, 0, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(c1.data(), g_out, sizeof(float) * k, cudaMemcpyDeviceToHost));
    fnx::kq_gemv(w.type, w.p[0], w.row_bytes, all, w.cols, y, 1, g_out, st, 0, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(c2.data(), g_out, sizeof(float) * k, cudaMemcpyDeviceToHost));
    int mismatch = 0;
    for (int i = 0; i < k; ++i) if (c1[i] != c2[i]) ++mismatch;
    const bool ok = bad == 0 && same == 0 && mismatch == 0;
    printf("   checks %-8s: identical y rows differ %d/%d (want 0), different y rows equal %d/%d (want 0), "
           "row-grid mismatch %d/%d (want 0) -> %s\n",
           tname, bad, k, same, k, mismatch, k, ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    const int reps = argc > 2 ? atoi(argv[2]) : 60;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    printf("device %d: %s SMs=%d  reps=%d\n", dev, prop.name, prop.multiProcessorCount, reps);
    bw_probe(3);
    CK(cudaMalloc(&g_out, (size_t) 62080 * 4 * 8));

    int8_t *tq2560, *tq6144; float *td2560, *td6144;
    block_q8_1* y2560 = act_for(2560, &tq2560, &td2560);
    block_q8_1* y6144 = act_for(6144, &tq6144, &td6144);

    struct Case { const char* name; int rows, cols; int tk; bool ssm; };
    const Case cases[] = {
        { "lm_head  62080x2560", 62080, 2560, 0, false },
        { "mid      14752x2560", 14752, 2560, 0, false },
        { "qkvz-A    4096x2560",  4096, 2560, 1, false },
        { "qkvz-B    4096x2560",  4096, 2560, 0, false },
        { "qkvz-C    5120x2560",  5120, 2560, 2, false },
        { "ssm_out    640x6144",   640, 6144, 0, true  },
        // diagnostics: same bytes as the Q8S arm (1.0625 B/w) through the kq skeleton with the cheap dp4a dot:
        // if this holds at T=4, multi-row itself is fine and the K-quant loss is the vdot unpack ALU
        { "lm Q8_0diagnostic",   62080, 2560, 5, false },
        { "mid Q8_0diagnostic",  14752, 2560, 5, false },
    };

    printf("\n%-21s %-7s T=1: %9s %9s %9s %7s\n", "shape", "type", "Q8S us", "nat us", "multi us", "best");
    double tq = 0, tn = 0, tm = 0, bq = 0, bn = 0, tq4 = 0, tn4 = 0, tm4 = 0;
    for (const Case& c : cases) {
        Q8W wq; wq.init(c.rows, c.cols, 2, 11 + c.rows);
        KW  wn; wn.init(c.rows, c.cols, TKS[c.tk], 2, 71 + c.rows);
        const block_q8_1* y = c.ssm ? y6144 : y2560;
        const int8_t* tq_ = c.ssm ? tq6144 : tq2560;
        const float* td_ = c.ssm ? td6144 : td2560;
        const double q1 = c.ssm ? run_q8s<1, true>(wq, reps, y, (int8_t*) tq_, (float*) td_, 1) : run_q8s<4, true>(wq, reps, y, (int8_t*) tq_, (float*) td_, 1);
        const double n1 = run_kq(wn, reps, y, 1, g_out, 16384, 0);
        const double m1 = run_kq_m(wn, reps, y, 1, g_out, 16384);
        printf("%-21s %-7s T=1: %9.2f %9.2f %9.2f %6.1f%%\n", c.name, TKS[c.tk].name, q1, n1, m1,
               100.0 * (std::min(n1, m1) - q1) / q1);
        const double q4 = c.ssm ? run_q8s<1, true>(wq, reps, y, (int8_t*) tq_, (float*) td_, 4) : run_q8s<4, true>(wq, reps, y, (int8_t*) tq_, (float*) td_, 4);
        const double n4 = run_kq(wn, reps, y, 4, g_out, 16384, 0);
        const double m4 = run_kq_m(wn, reps, y, 4, g_out, 16384);
        printf("%-21s %-7s T=4: %9.2f %9.2f %9.2f %6.1f%%   GB/s: q8s %.0f, nat %.0f, multi %.0f\n", "", "",
               q4, n4, m4, 100.0 * (std::min(n4, m4) - q4) / q4,
               wn.bytes() / (q4 * 1e3), wn.bytes() / (n4 * 1e3), wn.bytes() / (m4 * 1e3));
        tq += q1; tn += n1; tm += m1; tq4 += q4; tn4 += n4; tm4 += m4;
        bq += wq.bytes(); bn += wn.bytes();
        if (c.rows == 640) checks(wn, act_for(6144, nullptr, nullptr, true), y6144, TKS[c.tk].name);
        wq.free_all(); wn.free_all();
    }
    printf("\nsums, T=1: q8s %.1f us, nat %.1f us (%+.1f%%), multi %.1f us (%+.1f%%); bytes %+.1f%%\n", tq, tn,
           100.0 * (tn - tq) / tq, tm, 100.0 * (tm - tq) / tq, 100.0 * (bn - bq) / bq);
    printf("sums, T=4: q8s %.1f us, nat %.1f us (%+.1f%%), multi %.1f us (%+.1f%%)\n", tq4, tn4,
           100.0 * (tn4 - tq4) / tq4, tm4, 100.0 * (tm4 - tq4) / tq4);
    printf("\nsums over the shapes, T=1: Q8S %.1f us, native best %.1f us (%+.1f%%); bytes %+.1f%%\n", tq, tn,
           100.0 * (tn - tq) / tq, 100.0 * (bn - bq) / bq);
    printf("done\n");
    return 0;
}
