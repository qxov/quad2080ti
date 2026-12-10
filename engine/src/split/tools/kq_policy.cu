// Which decode widths is a native-quant dense read actually worth?
//
// kq_bench showed T=1 native -13.6% and T=4 native +26%, and kq_prof showed why the T=4 case is not a traffic
// story: with y_stride=0 (all four activation rows the same row, so y is one hot L1 line set) T=4 costs exactly
// the same as with four different rows - the kernel pays for the T dots themselves, and at T=1 the weight stream
// already uses ~95% of what the card can read, so there is no slack left to hide them in. The Q8S path's dot is
// cheap enough to keep that slack (same bytes, 324 -> 327 us).
//
// So the loader question is a per-T table, not a kernel fix. This bench is that table: production's own Q8S
// launcher (fnx::q8s_gemv, which picks rows-per-warp by matrix size exactly as the engine does) against
// kq_gemv (the GGUF's own quant read in place) on the real per-card decode geometry, T=1..4, all arms in one
// process so the clocks and L2 are shared.
//
// The Q8S arm is what production runs today; the native arm is what it would run if the loader kept the file's
// quant (and saved the Q8_0 copy: 1.0625 B/weight -> 0.53..0.82 B/weight).
//
// build (dickpic, STRATA-TP-4/engine):
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 -DFNX_KPART=6 \
//     -Isrc/split/src -Iinclude src/split/tools/kq_policy.cu -o /tmp/kq_policy -lcudart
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

// elements and bytes per ggml block in the file's layout (sizes verified by tools/kq_ref.cu)
struct TK { uint32_t type; const char* name; int per_block, block_bytes; };
static const TK TKS[] = {
    { fnx::T_Q6_K,   "Q6_K",   256, 210 },
    { fnx::T_Q5_K,   "Q5_K",   256, 176 },
    { fnx::T_Q4_K,   "Q4_K",   256, 144 },
    { fnx::T_IQ4_XS, "IQ4_XS", 256, 136 },
    { fnx::T_IQ4_NL, "IQ4_NL",  32,  18 },
};

// the Q8S layout production reads: int8 payload + f16 scale per 32, in the split (tq/td) form the twin path uses
struct Q8W {
    int rows = 0, cols = 0;
    size_t nbytes = 0;
    std::vector<int8_t*> q;
    std::vector<uint16_t*> d;
    void init(int r_, int c_, unsigned seed) {
        rows = r_; cols = c_;
        nbytes = (size_t) r_ * c_ + (size_t) r_ * (c_ / 32) * 2;
        std::vector<int8_t> hq((size_t) r_ * c_);
        std::vector<uint16_t> hd((size_t) r_ * (c_ / 32));
        std::mt19937 rng(seed);
        for (auto& v : hq) v = (int8_t) ((rng() & 0xff) - 128);
        for (auto& v : hd) v = 0x3800;
        int8_t* p; uint16_t* s;
        CK(cudaMalloc(&p, hq.size())); CK(cudaMalloc(&s, hd.size() * sizeof(uint16_t)));
        CK(cudaMemcpy(p, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s, hd.data(), hd.size(), cudaMemcpyHostToDevice));
        q.push_back(p); d.push_back(s);
    }
    void free_all() { for (auto p : q) cudaFree(p); for (auto p : d) cudaFree(p); }
};

// native: the file's quant blocks, byte for byte
struct KW {
    int rows = 0, cols = 0; uint32_t type = 0;
    size_t row_bytes = 0;
    char* p = nullptr;
    void init(int r_, int c_, const TK& tk, unsigned seed) {
        rows = r_; cols = c_; type = tk.type;
        row_bytes = (size_t) (cols / tk.per_block) * tk.block_bytes;
        std::vector<char> h(row_bytes * rows);
        std::mt19937 rng(seed);
        for (auto& c : h) c = (char) (rng() & 0xff);
        CK(cudaMalloc(&p, h.size())); CK(cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    double bytes() const { return (double) row_bytes * rows; }
    void free_all() { if (p) cudaFree(p); p = nullptr; }
};

static float* g_out = nullptr;
static fnx::Q8S g_q8s{};                          // one matrix per Q8S slab, no segments

// KQ_ROWS activation rows of q8_1 plus the int8/f32 twins the split Q8S path reads
static block_q8_1* act_for(int cols) {
    const int nb = cols / 32;
    block_q8_1* a;
    CK(cudaMalloc(&a, sizeof(block_q8_1) * nb * fnx::KQ_ROWS));
    std::vector<block_q8_1> h((size_t) nb * fnx::KQ_ROWS);
    std::mt19937 rng(9);
    for (auto& b : h) {
        float amax = 1.f;
        for (int j = 0; j < 32; ++j) { b.qs[j] = (int8_t) (rng() % 200 - 100); amax = std::max(amax, std::abs((float) b.qs[j])); }
        b.GGML_COMMON_AGGR_S.d = __float2half(1.f / amax);
        b.GGML_COMMON_AGGR_S.s = 0;
    }
    CK(cudaMemcpy(a, h.data(), sizeof(block_q8_1) * nb * fnx::KQ_ROWS, cudaMemcpyHostToDevice));
    std::vector<int8_t> tq((size_t) cols * fnx::KQ_ROWS);
    std::vector<float> td((size_t) nb * fnx::KQ_ROWS);
    for (int r = 0; r < fnx::KQ_ROWS; ++r)
        for (int i = 0; i < nb; ++i) {
            for (int j = 0; j < 32; ++j) tq[(size_t) r * cols + i * 32 + j] = h[(size_t) r * nb + i].qs[j];
            td[(size_t) r * nb + i] = __half2float(h[(size_t) r * nb + i].GGML_COMMON_AGGR_S.d);
        }
    int8_t* p_tq; float* p_td;
    CK(cudaMalloc(&p_tq, tq.size())); CK(cudaMalloc(&p_td, td.size() * 4));
    CK(cudaMemcpy(p_tq, tq.data(), tq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p_td, td.data(), td.size() * 4, cudaMemcpyHostToDevice));
    fnx::q8_twins().push_back({(const char*) a, sizeof(block_q8_1) * nb * fnx::KQ_ROWS, p_tq, p_td});
    return a;
}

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

int main(int argc, char** argv) {
    const int dev  = argc > 1 ? atoi(argv[1]) : 0;
    const int reps = argc > 2 ? atoi(argv[2]) : 40;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("device %d: %s SMs=%d reps=%d\n", dev, prop.name, prop.multiProcessorCount, reps);

    struct Case { const char* name; int rows, cols, tk; };
    const Case cases[] = {
        { "lm_head   62080x2560", 62080, 2560, 0 },
        { "mid       14752x2560", 14752, 2560, 0 },
        { "qkvz-A     4096x2560",  4096, 2560, 1 },
        { "qkvz-B     4096x2560",  4096, 2560, 0 },
        { "qkvz-C     5120x2560",  5120, 2560, 2 },
        { "ssm_out     640x6144",   640, 6144, 0 },
        { "gate     14752x2560",  14752, 2560, 3 },   // IQ4_XS: what the cheapest dense weights cost
        { "gate_iq4 14752x2560",  14752, 2560, 4 },   // IQ4_NL
    };

    // q8s indexes out[j*stride] up to MAXT=16 rows even when only T of them are live, so the slab is sized for 16
    CK(cudaMalloc(&g_out, (size_t) 65536 * 4 * 16));
    std::vector<block_q8_1*> acts;
    for (int c : {2560, 6144}) acts.push_back(act_for(c));

    printf("\n%-20s %-7s  B/w    %s\n", "shape", "type", "B/elem",
           "T=1 q8s   nat   delta | T=2 q8s   nat   delta | T=3 q8s   nat   delta | T=4 q8s   nat   delta");
    double tsum[2][4] = {}, bsum[2] = {};
    for (const Case& c : cases) {
        Q8W wq; wq.init(c.rows, c.cols, 11 + c.rows);
        KW  wn; wn.init(c.rows, c.cols, TKS[c.tk], 71 + c.rows);
        const block_q8_1* y = acts[c.cols == 6144 ? 1 : 0];
        const int stride = c.rows + 16;
        printf("%-20s %-7s %.3f  ", c.name, TKS[c.tk].name, wn.bytes() / ((double) c.rows * c.cols));
        for (int T = 1; T <= 4; ++T) {
            const fnx::Q8S w8{ (int8_t*) wq.q[0], (uint16_t*) wq.d[0] };
            const double q = timed(reps, [&] { fnx::q8s_gemv(w8, c.rows, c.cols, y, g_out, stride, T, nullptr); });
            const double n = timed(reps, [&] { fnx::kq_gemv(wn.type, wn.p, wn.row_bytes, c.rows, c.cols, y, T, g_out, stride, 0, nullptr); });
            printf("| %7.2f %7.2f %6.1f%% ", q, n, 100.0 * (n - q) / q);
            tsum[0][T - 1] += q; tsum[1][T - 1] += n;
        }
        bsum[0] += (double) wq.nbytes; bsum[1] += wn.bytes();
        printf("\n");
        wq.free_all(); wn.free_all();
    }
    printf("\n%-20s %-7s       ", "sums", "");
    for (int T = 1; T <= 4; ++T)
        printf("| %7.1f %7.1f %6.1f%% ", tsum[0][T - 1], tsum[1][T - 1], 100.0 * (tsum[1][T - 1] - tsum[0][T - 1]) / tsum[0][T - 1]);
    printf("\nbytes: Q8S %.0f MiB, native %.0f MiB (%+.1f%%)\n", bsum[0] / (1024 * 1024), bsum[1] / (1024 * 1024),
           100.0 * (bsum[1] - bsum[0]) / bsum[0]);
    printf("done\n");
    return 0;
}
