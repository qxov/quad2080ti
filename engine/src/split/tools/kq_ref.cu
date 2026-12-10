// Correctness of the native-quant dense matxvec (k_gemv_kq / kq_gemv) against a host reference, on test vectors.
//
// The weights are small matrices in the file's own quant. The SAME reference the loader uses (tensor_convert.hpp's
// dequantize, checked against gguf-py) turns them into floats on the CPU; the activation rows are quantized to q8_1
// here with the arithmetic k_quantize uses (d = amax/127 kept as f16, q = roundf(x/d)); the dots are summed in
// double; and the kernel's fp32 answer is compared against them. A wrong block/row/lane is O(1) relative error,
// fp32 accumulation over a row is ~1e-5, so the line between a bug and rounding is wide.
//
// It therefore checks three things at once:
//  - the kernel's row/column/lane decomposition (columns ladder, rows that do not fill the grid, every legal G)
//  - that a row is found by row_bytes rather than a hardcoded stride (pad)
//  - that the DEVICE block structs match the FILE layout: the host dequantize() is the file's layout, so a device
//    struct that packed its fields differently shows up as a mismatch, not as a mystery
//
// Nothing here touches the running server: a few MB on one card.
//   run:  /tmp/kq_ref [card]            ordinary cases
//         /tmp/kq_ref [card] misalign   one case with a row not 4-byte aligned, last, so the sticky context error
//                                       it may raise cannot hide the results above
//
// build (dickpic, STRATA-TP-4/engine):
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 -DFNX_KPART=6 \
//     -Isrc/split/src tools/kq_ref.cu -o /tmp/kq_ref -lcudart
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <random>

#include "kernels/kquant.cu"     // q8_twins(): kcommon's twin_of() links against it
#include "kernels/kdense.cu"
#include "tensor_convert.hpp"

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

// A type: elements and bytes per block, plus the byte offsets of the block's f16 scale words. Random bytes are
// fine for the integer payloads, but a random f16 scale can be inf/nan, which would make host and device disagree
// by construction; those words get a fixed small value.
struct Ty {
    uint32_t type;
    const char* name;
    int qk, block_bytes;
    int noff[3], nhalf;
};
static const Ty TYS[] = {
    { fnx::T_Q8_0,   "Q8_0",    32,  34, {  0, 0, 0}, 1 },
    { fnx::T_IQ4_NL, "IQ4_NL",  32,  18, {  0, 0, 0}, 1 },
    { fnx::T_Q4_K,   "Q4_K",   256, 144, {  0, 2, 0}, 2 },
    { fnx::T_Q5_K,   "Q5_K",   256, 176, {  0, 2, 0}, 2 },
    { fnx::T_Q6_K,   "Q6_K",   256, 210, {208, 0, 0}, 1 },
    { fnx::T_IQ4_XS, "IQ4_XS", 256, 136, {  0, 0, 0}, 1 },
};
static const uint16_t D_HALF = 0x2C00, M_ZERO = 0x0000;   // 0.0625 and 0, as f16

struct Case {
    const Ty* ty;
    int rows, cols;
    int pad;    // extra bytes per row over blocks*block_bytes
    int T;
    int G;      // 0 = the launcher's ladder
};

struct Built {
    Case c;
    size_t row_bytes = 0;
    std::vector<char> w;                     // rows * row_bytes of weights
    std::vector<char> yb;                    // T rows of q8_1 (raw: the block type has no assignment)
    std::vector<double> wref;                // rows * cols, the file's values
    std::vector<double> yval;                // T * cols, the exact values the kernel multiplies by
    std::vector<double> ref;                 // T * rows in fp64
    std::vector<double> scale;               // T * rows of sum |w|*|y|: the tolerance yardstick
    const block_q8_1* y() const { return (const block_q8_1*) yb.data(); }
    block_q8_1* yw() { return (block_q8_1*) yb.data(); }
    int stride() const { return c.rows + 16; }
};

static Built build(const Case& c, unsigned seed) {
    Built b;
    b.c = c;
    const int nb = c.cols / c.ty->qk, nb32 = c.cols / 32;
    b.row_bytes = (size_t) nb * c.ty->block_bytes + c.pad;
    std::mt19937 rng(seed);
    b.w.assign((size_t) c.rows * b.row_bytes, 0);
    for (auto& ch : b.w) ch = (char) (rng() & 0xff);
    for (int r = 0; r < c.rows; ++r)
        for (int k = 0; k < nb; ++k) {
            char* blk = b.w.data() + (size_t) r * b.row_bytes + (size_t) k * c.ty->block_bytes;
            for (int h = 0; h < c.ty->nhalf; ++h) std::memcpy(blk + c.ty->noff[h], h ? &M_ZERO : &D_HALF, 2);
        }
    // the activation rows: x ~ U(-1,1) per 32-block, quantized the way k_quantize does (d as f16, q = roundf(x/d))
    b.yb.assign(sizeof(block_q8_1) * (size_t) c.T * nb32, 0);
    b.yval.assign((size_t) c.T * c.cols, 0.0);
    std::uniform_real_distribution<float> xu(-1.0f, 1.0f);
    for (int j = 0; j < c.T; ++j)
        for (int i = 0; i < nb32; ++i) {
            float x[32], amax = 0.f, sum = 0.f;
            for (int t = 0; t < 32; ++t) {
                x[t] = xu(rng);
                amax = std::max(amax, std::fabs(x[t]));
                sum += x[t];
            }
            const float d = amax / 127.0f;
            block_q8_1& y = b.yw()[(size_t) j * nb32 + i];
            const uint16_t dh = fnx::conv::f2h(d), sh = fnx::conv::f2h(sum), zz = 0;
            std::memcpy(&y.ds, &dh, 2);
            std::memcpy((char*) &y.ds + 2, &sh, 2);
            const double dback = (double) fnx::conv::h2f(dh);
            for (int t = 0; t < 32; ++t) {
                const int8_t q = amax == 0.f ? 0 : (int8_t) std::roundf(x[t] / d);
                y.qs[t] = q;
                b.yval[(size_t) j * c.cols + i * 32 + t] = dback * (double) q;
            }
        }
    // the weights as floats, through the loader's own reference dequantizer
    b.wref.assign((size_t) c.rows * c.cols, 0.0);
    for (int r = 0; r < c.rows; ++r) {
        std::vector<float> tmp(c.cols);
        fnx::conv::dequantize(c.ty->type, (const uint8_t*) b.w.data() + (size_t) r * b.row_bytes, c.cols, tmp.data());
        for (int k = 0; k < c.cols; ++k) b.wref[(size_t) r * c.cols + k] = (double) tmp[k];
    }
    b.ref.assign((size_t) c.T * c.rows, 0.0);
    b.scale.assign((size_t) c.T * c.rows, 0.0);
    for (int j = 0; j < c.T; ++j)
        for (int r = 0; r < c.rows; ++r) {
            double s = 0, a = 0;
            for (int k = 0; k < c.cols; ++k) {
                const double w = b.wref[(size_t) r * c.cols + k], y = b.yval[(size_t) j * c.cols + k];
                s += w * y;
                a += std::fabs(w) * std::fabs(y);
            }
            b.ref[(size_t) j * c.rows + r] = s;
            b.scale[(size_t) j * c.rows + r] = a;
        }
    return b;
}

static float* g_out = nullptr;
static bool g_multi = false;   // test the one-load-per-block form instead of the per-row dot
static char* g_w = nullptr;      // the case's weights and activation rows, uploaded
static char* g_y = nullptr;
static size_t g_wcap = 0, g_ycap = 0;

static void upload(char** p, size_t* cap, const void* src, size_t n) {
    if (*cap < n) {
        if (*p) CK(cudaFree(*p));
        CK(cudaMalloc(p, n));
        *cap = n;
    }
    CK(cudaMemcpy(*p, src, n, cudaMemcpyHostToDevice));
}

// copy the kernel's answers out and compare them with the fp64 reference: the worst relative error over the case
static double measure(const Built& b, int ncols, int nrows, std::vector<float>* got) {
    cudaError_t le = cudaGetLastError();
    if (le) { printf("      launch error: %s\n", cudaGetErrorString(le)); return 1e9; }
    cudaError_t se = cudaDeviceSynchronize();
    if (se) { printf("      sync error: %s\n", cudaGetErrorString(se)); return 1e9; }
    std::vector<float> h((size_t) b.c.T * b.stride());
    CK(cudaMemcpy(h.data(), g_out, sizeof(float) * h.size(), cudaMemcpyDeviceToHost));
    if (got) *got = h;
    double worst = 0;
    for (int j = 0; j < b.c.T; ++j)
        for (int r = 0; r < nrows; ++r) {
            const double k = h[(size_t) j * b.stride() + r];
            const double sc = b.scale[(size_t) j * b.c.rows + r];
            worst = std::max(worst, std::fabs(k - b.ref[(size_t) j * b.c.rows + r]) / std::max(sc, 1e-30));
        }
    return worst;
}

// G forced: the kernel template needs the type at compile time, so the type goes through the same switch the
// launcher uses. G combinations a type cannot use (G must cover a block) are dropped without instantiating.
template <fnx::GgmlType type, int G>
static double run_forced_g(const Built& b, int ncols, int nrows) {
    constexpr int pb = fnx::qtraits<type>::qi / fnx::vdr_of<type>();
    if constexpr (G >= pb && G % pb == 0) {
        const int rpb = fnx::MMVQ_THREADS / G;
        fnx::k_gemv_kq<type, G, false><<<dim3((nrows + rpb - 1) / rpb), fnx::MMVQ_THREADS, 0, 0>>>(
            g_w, b.row_bytes, nrows, ncols, (const block_q8_1*) g_y, ncols / QK8_1, b.c.T, g_out, b.stride());
    } else {
        printf("      G=%d cannot cover a %d-lane block\n", G, pb);
    }
    return measure(b, ncols, nrows, nullptr);
}

template <fnx::GgmlType type>
static double run_forced(const Built& b, int ncols, int nrows) {
    switch (b.c.G) {
        case 2:  return run_forced_g<type, 2>(b, ncols, nrows);
        case 4:  return run_forced_g<type, 4>(b, ncols, nrows);
        case 8:  return run_forced_g<type, 8>(b, ncols, nrows);
        case 16: return run_forced_g<type, 16>(b, ncols, nrows);
        default: return run_forced_g<type, 32>(b, ncols, nrows);
    }
}

static double run(const Built& b, int ncols, int nrows, std::vector<float>* got) {
    upload(&g_w, &g_wcap, b.w.data(), b.w.size());
    upload(&g_y, &g_ycap, b.yb.data(), b.yb.size());
    if (b.c.G == 0 && g_multi)
        fnx::kq_gemv_multi(b.c.ty->type, g_w, b.row_bytes, nrows, ncols, g_y, b.c.T, g_out, b.stride(), nullptr);
    else if (b.c.G == 0)
        fnx::kq_gemv(b.c.ty->type, g_w, b.row_bytes, nrows, ncols, g_y, b.c.T, g_out, b.stride(), 0, nullptr);
#define FNX_TQ(t) else if (b.c.ty->type == t) return run_forced<(fnx::GgmlType) t>(b, ncols, nrows);
    FNX_TQ(fnx::T_Q8_0) FNX_TQ(fnx::T_IQ4_NL) FNX_TQ(fnx::T_Q4_K) FNX_TQ(fnx::T_Q5_K) FNX_TQ(fnx::T_Q6_K)
    FNX_TQ(fnx::T_IQ4_XS)
#undef FNX_TQ
    else { printf("      no dispatch for type %u\n", b.c.ty->type); return 1e9; }
    return measure(b, ncols, nrows, got);
}

// where a failing case starts to fail: fewer blocks, then fewer rows, then the per-row pattern
static void localize(const Case& c) {
    const int nb = c.cols / c.ty->qk;
    for (int m = 1; m <= nb; ++m) {
        Case s = c;
        s.cols = m * c.ty->qk;
        const double e = run(build(s, 9000u + m), s.cols, s.rows, nullptr);
        if (e > 1e-3) { printf("      first failing at %d block(s) of %d, rel %.3g\n", m, c.ty->qk, e); break; }
    }
    for (int r : {1, 2, 4}) {
        Case s = c;
        s.rows = r;
        const double e = run(build(s, 9000u + r), s.cols, s.rows, nullptr);
        printf("      rows=%d rel %.3g\n", r, e);
    }
    const Built b = build(c, 9000u);
    std::vector<float> got;
    run(b, c.cols, c.rows, &got);
    const int stride = c.rows + 16;
    printf("      per row (rel):");
    for (int r = 0; r < c.rows && r < 32; ++r)
        printf(" %d:%.2g", r, std::fabs((double) got[r] - b.ref[r]) / std::max(b.scale[r], 1e-30));
    printf("\n");
}

// qtraits and VDR are compile-time, so asking them about a runtime type list goes through a switch like the launcher's
template <fnx::GgmlType type> static int traits_of_t(const char* name) {
    const int qi = fnx::qtraits<type>::qi, vdr = fnx::vdr_of<type>();
    printf(" %s qi %d vdr %d lanes/block %d;", name, qi, vdr, qi / vdr);
    return qi / vdr;
}
static int traits_of(uint32_t t, const char* name) {
#define FNX_TOT(tt) if (t == tt) return traits_of_t<(fnx::GgmlType) tt>(name);
    FNX_TOT(fnx::T_Q8_0) FNX_TOT(fnx::T_IQ4_NL) FNX_TOT(fnx::T_Q4_K) FNX_TOT(fnx::T_Q5_K) FNX_TOT(fnx::T_Q6_K)
    FNX_TOT(fnx::T_IQ4_XS)
#undef FNX_TOT
    return 0;
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    bool misalign = false;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "misalign")) misalign = true;
        if (!strcmp(argv[i], "multi")) g_multi = true;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("form under test: %s\n", g_multi ? "kq_gemv_multi (one weight-block load, T dots)" : "kq_gemv (per-row dot)");
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    printf("device %d: %s\n", dev, prop.name);

    // the device structs must be the file's layout, or every block pointer is off
    printf("sizeof: q8_0 %d (want 34), q8_1 %d (36), q4_K %d (144), q5_K %d (176), q6_K %d (210), iq4_nl %d (18), "
           "iq4_xs %d (136)\n",
           (int) sizeof(block_q8_0), (int) sizeof(block_q8_1), (int) sizeof(block_q4_K), (int) sizeof(block_q5_K),
           (int) sizeof(block_q6_K), (int) sizeof(block_iq4_nl), (int) sizeof(block_iq4_xs));
    printf("traits:");
    std::vector<int> pb;
    for (const Ty& t : TYS) pb.push_back(traits_of(t.type, t.name));
    printf("\nMMVQ_THREADS %d, KQ_ROWS %d\n\n", fnx::MMVQ_THREADS, fnx::KQ_ROWS);

    CK(cudaMalloc(&g_out, (size_t) 65536 * 4));

    std::vector<Case> cases;
    if (misalign) {
        // rows deliberately not a multiple of 4 bytes: the dots read ints out of the weight blocks, so this is
        // what the loader must never hand the kernel
        cases.push_back({&TYS[4], 64, 2560, 2, 1, 0});
        cases.push_back({&TYS[0], 64, 2560, 2, 1, 0});
    } else {
        for (size_t ti = 0; ti < sizeof(TYS) / sizeof(TYS[0]); ++ti) {
            const Ty& t = TYS[ti];
            for (int blocks : {1, 2, 4, 10}) cases.push_back({&t, 1, blocks * t.qk, 0, 1, 0});   // one row: pure lane test
            for (int T = 1; T <= fnx::KQ_ROWS; ++T) cases.push_back({&t, 67, 2560, 0, T, 0});
            cases.push_back({&t, 67, 2560, 32, 1, 0});    // rows padded by 32
            cases.push_back({&t, 8, 2560, 20, 3, 0});     // padded by 20, still 4-byte rows
            for (int g : {2, 4, 8, 16, 32})
                if (g >= pb[ti] && g % pb[ti] == 0) cases.push_back({&t, 67, 2560, 0, 2, g});
            cases.push_back({&t, 4096, 2560, 0, 1, 0});   // a production-sized slice
        }
    }

    int fails = 0;
    printf("%-8s %6s %6s %5s %3s %4s %6s %10s\n", "type", "rows", "cols", "pad", "T", "G", "row B", "rel err");
    for (const Case& c : cases) {
        const Built b = build(c, 1234u + (unsigned) (c.rows * 31 + c.cols + c.pad * 7 + c.T * 5 + c.G * 3));
        const double e = run(b, c.cols, c.rows, nullptr);
        const bool ok = e <= 1e-3;
        if (!ok) ++fails;
        printf("%-8s %6d %6d %5d %3d %4d %6zu %10.3g %s\n", c.ty->name, c.rows, c.cols, c.pad, c.T, c.G,
               b.row_bytes, e, ok ? "" : "FAIL");
        if (!ok) localize(c);
    }
    printf("\n%s: %d of %d cases over the 1e-3 line\n", fails ? "FAILURES" : "ALL OK", fails, (int) cases.size());
    return fails ? 1 : 0;
}
