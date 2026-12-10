// Dense Q8_0 matxvec: dense.cuh, the fused q8s+f32 kernel and the q8s_* launchers: one TU of the split
// kernels.cu.
#include "kcommon.cuh"

namespace fnx {
#include "dense.cuh"
namespace {

// a Q8_0 matrix (q8s) and a small f32 one (gemv_f32's block-per-row case) in one launch instead of two streams: the
// f32 rows' blocks first (short; they start at once), then the q8s blocks
template <int T, int R, bool SPLIT>
__global__ void __launch_bounds__(Q8S_THREADS) k_q8s_ab(const Q8Segs g, int rows, int cols, const block_q8_1* __restrict__ y,
                                                       const int8_t* __restrict__ tq, const float* __restrict__ td, const float* __restrict__ W,
                                                       const float* __restrict__ x, float* __restrict__ yf, int rf) {
    if ((int) blockIdx.x < rf) gemv4_block<T>(W, x, yf, rf, blockIdx.x);
    else q8s_block<T, R, SPLIT, false>(g, rows, cols, y, tq, td, blockIdx.x - rf);
}
}  // namespace

namespace {
template <int R, bool SPLIT, bool SEG>
void q8s_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, int T, cudaStream_t s) {
    const dim3 grid((rows + Q8S_THREADS / 32 * R - 1) / (Q8S_THREADS / 32 * R));
#define FNX_Q8S(t) k_q8s<t, R, SPLIT, SEG><<<grid, Q8S_THREADS, 0, s>>>(g, rows, cols, y, tq, td)
    switch (T) {
        case 1: FNX_Q8S(1); break;
        case 2: FNX_Q8S(2); break;
        case 3: FNX_Q8S(3); break;
        case 4: FNX_Q8S(4); break;
        case 5: FNX_Q8S(5); break;
        case 6: FNX_Q8S(6); break;
        case 7: FNX_Q8S(7); break;
        case 8: FNX_Q8S(8); break;
        case 9: FNX_Q8S(9); break;
        case 10: FNX_Q8S(10); break;
        case 11: FNX_Q8S(11); break;
        case 12: FNX_Q8S(12); break;
        case 13: FNX_Q8S(13); break;
        case 14: FNX_Q8S(14); break;
        case 15: FNX_Q8S(15); break;
        case 16: FNX_Q8S(16); break;
        default: throw std::runtime_error("q8s_gemv: T out of range");
    }
#undef FNX_Q8S
}
template <int R, bool SEG>
void q8s_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, int T, cudaStream_t s) {
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (tq) q8s_launch<R, true, SEG>(g, rows, cols, y, tq, td, T, s);
    else q8s_launch<R, false, SEG>(g, rows, cols, y, nullptr, nullptr, T, s);
}
template <bool SEG>
void q8s_run(const Q8Segs& g, int rows, int cols, const void* y, int T, void* st) {
    if (cols % 16) throw std::runtime_error("q8s_gemv: columns must be a multiple of 16");
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    // rows per warp: four for big matrices (activation loads shared by more rows), one when that leaves few blocks. The
    // segmented variant only for its one use, q/k/v (8192 rows and more): fewer kernels to compile
    if constexpr (SEG) {
        if (rows < 8192) throw std::runtime_error("q8s_gemv_segs: compiled for 8192 rows or more (q, k and v)");
        // from five rows the T>=5 schedule in q8s_block (weights first, one dot per activation line) keeps
        // the register set small enough that one row a warp streams as well as four (q8s_bench, card 3,
        // qkvz T=7: 92.6 us at R=4 -> 76.2 at R=1; R=2 loses 10% there)
        if (T <= 4) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
    } else {
#if FNX_27B
        // up to 4 rows by the window (the 27B's windows, bin/s27_run S27_BENCH=1: 1 row 19.4 -> 18.3 ms, 4 rows
        // 24.5 -> 22.3), past that by the matrix (5 to 16 rows: choosing by the window was no faster)
        if (T <= 2) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else if (T <= 4) q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        else if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
#else
        // rows >= 8192: four rows a warp while the window is four or fewer; from five rows the T>=5
        // schedule in q8s_block holds the weight stream with one row a warp (q8s_bench, card 3, lm T=7:
        // 392.8 us at R=4 -> 328.6 at R=1; T=5 and 6 run faster still)
        if (rows >= 8192) {
            if (T <= 4) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
            else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        }
#endif
        else if (rows >= 4096) {
            if (T <= 4) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
            else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        }
        else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
    }
    ck_launch("q8s_gemv");
}
}  // namespace

void q8s_gemv(const Q8S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, void* st) {
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = out, g.end[s] = rows, g.stride[s] = out_stride;
    q8s_run<false>(g, rows, cols, y, T, st);
}

void q8s_gemv_segs(const Q8S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols, const void* y, int T,
                   void* st) {
    if (n < 1 || n > Q8S_SEGS) throw std::runtime_error("q8s_gemv_segs: 1.." + std::to_string(Q8S_SEGS) + " matrices");
    Q8Segs g{};
    int end = 0;
    for (int s = 0; s < Q8S_SEGS; ++s) {
        const int k = std::min(s, n - 1);   // past n: the last segment again (no row reaches it)
        if (s < n) end += rows[s];
        g.q[s] = w[k].q, g.d[s] = w[k].d, g.out[s] = out[k], g.end[s] = end, g.stride[s] = out_stride[k];
    }
    q8s_run<true>(g, end, cols, y, T, st);
}
namespace {
template <int R, bool SPLIT>
void q8s_ab_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, const float* W,
                   const float* x, float* yf, int rf, int T, cudaStream_t s) {
    const dim3 grid(rf + (rows + Q8S_THREADS / 32 * R - 1) / (Q8S_THREADS / 32 * R));
#define FNX_QA(t) k_q8s_ab<t, R, SPLIT><<<grid, Q8S_THREADS, 0, s>>>(g, rows, cols, y, tq, td, W, x, yf, rf)
    switch (T) {
        case 1: FNX_QA(1); break;
        case 2: FNX_QA(2); break;
        case 3: FNX_QA(3); break;
        case 4: FNX_QA(4); break;
        case 5: FNX_QA(5); break;
        case 6: FNX_QA(6); break;
        case 7: FNX_QA(7); break;
        case 8: FNX_QA(8); break;
        case 9: FNX_QA(9); break;
        case 10: FNX_QA(10); break;
        case 11: FNX_QA(11); break;
        case 12: FNX_QA(12); break;
        case 13: FNX_QA(13); break;
        case 14: FNX_QA(14); break;
        case 15: FNX_QA(15); break;
        case 16: FNX_QA(16); break;
        default: throw std::runtime_error("q8s_gemv_f32: T out of range");
    }
#undef FNX_QA
}
template <int R>
void q8s_ab_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const float* W, const float* x, float* yf, int rf, int T,
                   cudaStream_t s) {
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (tq) q8s_ab_launch<R, true>(g, rows, cols, y, tq, td, W, x, yf, rf, T, s);
    else q8s_ab_launch<R, false>(g, rows, cols, y, nullptr, nullptr, W, x, yf, rf, T, s);
}
}  // namespace

void q8s_gemv_f32(const Q8S& w, int rows, int cols, const void* y, float* out, const float* W, const float* x, float* yf, int rf, int T,
                  void* st) {
    if (cols % 16) throw std::runtime_error("q8s_gemv_f32: columns must be a multiple of 16");
    if (rf < 1 || rf > 160) throw std::runtime_error("q8s_gemv_f32: the f32 matrix takes 1..160 rows (a block a row)");
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = out, g.end[s] = rows, g.stride[s] = rows;
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    // compiled for its one use, qkvz, as q8s_gemv alone would run them: 4096 to 8191 rows two a warp; the 27B's 8192
    // and more (on two cards) four
#if FNX_27B
    if (rows < 4096) throw std::runtime_error("q8s_gemv_f32: compiled for 4096 rows or more (qkvz)");
    if (rows >= 8192) q8s_ab_launch<4>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
#else
    if (rows < 4096 || rows >= 8192) throw std::runtime_error("q8s_gemv_f32: compiled for 4096..8191 rows (qkvz)");
    q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
#endif
    ck_launch("q8s_gemv_f32");
}

}  // namespace fnx

// ---------------------------------------------------------------- native-quant dense matxvec
// A dense matrix the GGUF already stores in its own quant (Q6_K / Q5_K / Q4_K / IQ4_NL / IQ4_XS): read it in place
// instead of the Q8_0 upscale convert_small_tensors makes (1.0625 B/w over the file's 0.5625..0.8125). k_mmvq's
// lanes-per-row split without the job indirection: a card's TP slice is whole rows, so every card sees full columns
// and the weight row is just blockIdx.x's; the T activation rows are y's rows in order (same rows quantize_q8_1
// writes for the q8s path), so up to KQ_ROWS of them ride one stream of weight bytes.
// Numerics: the file's own quant times the q8_1 activation, as llama.cpp does it. Not the same sums as the Q8S path
// (which requantizes the dequantized file values first): closer to the file, not bit-identical to today.
namespace fnx {
constexpr int KQ_ROWS = 4;   // activation rows one block holds; the window's T must not exceed it
constexpr int KQ_ROWS_M = 8;   // k_gemv_kq_m: activation rows riding one weight-block load (vdot_multi)

namespace {
// PREF: issue this lane's next-step weight block into L2 before the step's dots. sm_75 has no cp.async/TMA,
// prefetch.global.L2 is the manual form; costs no registers (unlike a register double-buffer) and its whole point
// is to raise the number of weight requests in flight per lane, which is what the T=4 runs are short of.
template <GgmlType type, int G, bool PREF>
__global__ void __launch_bounds__(MMVQ_THREADS) k_gemv_kq(const char* __restrict__ w, size_t row_bytes, int nrows, int ncols,
                                                          const block_q8_1* __restrict__ y, int y_stride, int n,
                                                          float* __restrict__ out, int out_stride) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;                  // lanes that share one weight block
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;                   // weight blocks a group advances per step
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * row_bytes;
    const int bpr = ncols / qk;
    const size_t blkb = row_bytes / (size_t) bpr;        // bytes of one quant block of this row
    float tmp[KQ_ROWS] = {};
    if (live)
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            if (PREF) {
                const int nxt = kbx + bpi;
                if (nxt < bpr) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr + (size_t) nxt * blkb));
            }
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
            if (n <= 2) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) j * y_stride + kby, kbx, kqs);
                }
            } else {
#pragma unroll
                for (int j = 0; j < KQ_ROWS; ++j) {
                    if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) j * y_stride + kby, kbx, kqs);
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

template <GgmlType type, bool PREF>
void kq_t(const char* w, size_t row_bytes, int nrows, int ncols, const block_q8_1* y, int n, float* out, int out_stride, cudaStream_t s) {
    constexpr int qk = qtraits<type>::qk, per_block = qtraits<type>::qi / vdr_of<type>();
    const int lanes = (ncols / qk) * per_block;          // lanes that keep every block of a row busy
    int G = per_block;
    while (G < lanes && G < 32) G *= 2;
    const int ys = ncols / QK8_1;
#define FNX_KQ(g) k_gemv_kq<type, g, PREF><<<dim3((nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g)), MMVQ_THREADS, 0, s>>>( \
        w, row_bytes, nrows, ncols, y, ys, n, out, out_stride)
    if constexpr (per_block <= 2) { if (G == 2) { FNX_KQ(2); return; } }
    if constexpr (per_block <= 4) { if (G == 4) { FNX_KQ(4); return; } }
    if constexpr (per_block <= 8) { if (G == 8) { FNX_KQ(8); return; } }
    if constexpr (per_block <= 16) { if (G == 16) { FNX_KQ(16); return; } }
    FNX_KQ(32);
#undef FNX_KQ
}
}  // namespace

// one dense matrix, stored in its file's quant: nrows x ncols, x as q8_1 rows (n <= KQ_ROWS), out[j][row]
void kq_gemv(uint32_t type, const void* w, size_t row_bytes, int nrows, int ncols, const void* y, int n, float* out,
             int out_stride, int pref, void* st) {
    if (n < 1 || n > KQ_ROWS) throw std::runtime_error("kq_gemv: 1.." + std::to_string(KQ_ROWS) + " activation rows");
    if (ncols % QK8_1) throw std::runtime_error("kq_gemv: columns must be a multiple of 32");
    cudaStream_t s = (cudaStream_t) st;
    const char* p = (const char*) w;
    const block_q8_1* yq = (const block_q8_1*) y;
#define FNX_KQT(t) if (pref) kq_t<t, true>(p, row_bytes, nrows, ncols, yq, n, out, out_stride, s); \
                   else kq_t<t, false>(p, row_bytes, nrows, ncols, yq, n, out, out_stride, s)
    switch (type) {
        case T_Q8_0:  FNX_KQT(T_Q8_0); break;
        case T_Q4_K:  FNX_KQT(T_Q4_K); break;
        case T_Q5_K:  FNX_KQT(T_Q5_K); break;
        case T_Q6_K:  FNX_KQT(T_Q6_K); break;
        case T_IQ4_NL: FNX_KQT(T_IQ4_NL); break;
        case T_IQ4_XS: FNX_KQT(T_IQ4_XS); break;
        default: throw std::runtime_error("kq_gemv: dense type " + std::to_string(type) + " stays Q8S");
    }
#undef FNX_KQT
    ck_launch("kq_gemv");
}
}  // namespace fnx

// ---------------------------------------------------------------- one weight block, T activation rows
// kq_gemv's T=4 runs measured 230-330 GB/s against T=1's 445-527 while the Q8S path does not regress at all
// (324.2 -> 326.8 us). A Q8_0 diagnostic through the same skeleton (cheap dp4a dot, same bytes) regresses too
// (316 -> 405 us), so it is not the K-quant unpack being re-done per row that costs: it is that the dot's whole
// weight side (the loads, the nibble/high-bit merge, the scale unpack) runs T times over the same block. The
// llama.cpp mmvq dots keep their scale unpack branchless precisely so the compiler can hoist it across a row
// loop; at VDR=1..4 per block it evidently does not hoist it across ours.
// vdot_multi says it explicitly: the weight block is loaded and unpacked once, then each of the n activation
// rows only pays its own y loads and the dot's integer math. Same numbers as vdot for one row (the same *_impl
// helpers with the same v/scales arrays), verified against the fp64 reference by tools/kq_ref.cu.
namespace fnx {
namespace {
template <GgmlType type> __device__ __forceinline__ void vdot_multi(
    const void* __restrict__ vbq, int kbx, int iqs, const block_q8_1* __restrict__ y0, int y_stride, int n,
    float* __restrict__ acc) {

    if constexpr (type == T_Q6_K) {
        const block_q6_K* q = (const block_q6_K*) vbq + kbx;
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int vl = get_int_b2(q->ql, iqs);
        const int vh = get_int_b2(q->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4))
                       >> (2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4)));
        const int8_t* scales = q->scales + (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
#pragma unroll
        for (int j = 0; j < KQ_ROWS; ++j) {
            if (j >= n) break;
            const block_q8_1* by = y0 + (size_t) j * y_stride;
            int u[QR6_K];
            float d8[QR6_K];
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                u[i]  = get_int_b4(by[bq8_offset + 2 * i].qs, iqs % QI8_1);
                d8[i] = __low2float(by[bq8_offset + 2 * i].ds);
            }
            acc[j] += fnx::vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, q->d, d8);
        }
    } else if constexpr (type == T_Q4_K) {
        const block_q4_K* q = (const block_q4_K*) vbq + kbx;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (q->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        int v[2];
        v[0] = ql[0];
        v[1] = ql[4];
        const uint16_t* sw = (const uint16_t*) q->scales;
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = sw[jm + 0], s2 = sw[jm + 2], s4 = sw[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* m  = sc + 2;
#pragma unroll
        for (int r = 0; r < KQ_ROWS; ++r) {
            if (r >= n) break;
            const block_q8_1* by = y0 + (size_t) r * y_stride;
            int u[2 * QR4_K];
            float d8[QR4_K];
#pragma unroll
            for (int i = 0; i < QR4_K; ++i) {
                const block_q8_1* bi = by + bq8_offset + i;
                d8[i] = __low2float(bi->ds);
                const int* q8 = (const int*) bi->qs + ((iqs / 2) % 4);
                u[2 * i + 0] = q8[0];
                u[2 * i + 1] = q8[4];
            }
            acc[r] += fnx::vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, q->dm, d8);
        }
    } else if constexpr (type == T_Q5_K) {
        const block_q5_K* q = (const block_q5_K*) vbq + kbx;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (q->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*) (q->qh + 4 * ((iqs / 2) % 4));
        int v[2], vh[2];
        v[0]  = ql[0];
        v[1]  = ql[4];
        vh[0] = qh[0] >> bq8_offset;
        vh[1] = qh[4] >> bq8_offset;
        const uint16_t* sw = (const uint16_t*) q->scales;
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = sw[jm + 0], s2 = sw[jm + 2], s4 = sw[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* m  = sc + 2;
#pragma unroll
        for (int r = 0; r < KQ_ROWS; ++r) {
            if (r >= n) break;
            const block_q8_1* by = y0 + (size_t) r * y_stride;
            int u[2 * QR5_K];
            float d8[QR5_K];
#pragma unroll
            for (int i = 0; i < QR5_K; ++i) {
                const block_q8_1* bi = by + bq8_offset + i;
                d8[i] = __low2float(bi->ds);
                const int* q8 = (const int*) bi->qs + ((iqs / 2) % 4);
                u[2 * i + 0] = q8[0];
                u[2 * i + 1] = q8[4];
            }
            acc[r] += fnx::vec_dot_q5_K_q8_1_impl_vmmq(v, vh, u, sc, m, q->dm, d8);
        }
    } else if constexpr (type == T_IQ4_XS) {
        const block_iq4_xs* q = (const block_iq4_xs*) vbq + kbx;
        int2 vv[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) vv[l] = get_int_from_table_16(get_int_b4(q->qs, iqs + l), kvalues_iq4nl);
        const int ls = ((q->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((q->scales_h >> (iqs / 2)) & 0x03) << 4);
        const float dw = __half2float(q->d);
        const int ys = iqs / 4;
#pragma unroll
        for (int r = 0; r < KQ_ROWS; ++r) {
            if (r >= n) break;
            const block_q8_1* bi = y0 + (size_t) r * y_stride + ys;
            const int* q8 = (const int*) bi->qs;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                sumi = qd_dp4a(vv[l].x, q8[l + 0], sumi);
                sumi = qd_dp4a(vv[l].y, q8[l + 4], sumi);
            }
            sumi *= ls - 32;
            acc[r] += dw * __low2float(bi->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ4_NL) {
        const block_iq4_nl* q = (const block_iq4_nl*) vbq + kbx;
        int2 vv[VDR_Q4_0];
#pragma unroll
        for (int l = 0; l < VDR_Q4_0; ++l) vv[l] = get_int_from_table_16(get_int_b2(q->qs, iqs + l), kvalues_iq4nl);
        const float dw = __half2float(q->d);
#pragma unroll
        for (int r = 0; r < KQ_ROWS; ++r) {
            if (r >= n) break;
            const block_q8_1* bi = y0 + (size_t) r * y_stride;
            const int* q8 = (const int*) bi->qs + iqs;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < VDR_Q4_0; ++l) {
                sumi = qd_dp4a(vv[l].x, q8[l + 0], sumi);
                sumi = qd_dp4a(vv[l].y, q8[l + 4], sumi);
            }
            acc[r] += dw * __low2float(bi->ds) * (float) sumi;
        }
    } else if constexpr (type == T_Q8_0) {
        const block_q8_0* q = (const block_q8_0*) vbq + kbx;
        int v[VDR_Q8_0];
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) v[i] = get_int_b2(q->qs, iqs + i);
#pragma unroll
        for (int r = 0; r < KQ_ROWS; ++r) {
            if (r >= n) break;
            const block_q8_1* bi = y0 + (size_t) r * y_stride;
            int u[VDR_Q8_0];
#pragma unroll
            for (int i = 0; i < VDR_Q8_0; ++i) u[i] = get_int_b4(bi->qs, iqs + i);
            acc[r] += fnx::vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0>(v, u, q->d, __low2half(bi->ds));
        }
    } else {
        // every other type: fall back to the single-row dot per activation row
#pragma unroll
        for (int r = 0; r < KQ_ROWS; ++r) {
            if (r >= n) break;
            acc[r] += vdot<type>(vbq, y0 + (size_t) r * y_stride, kbx, iqs);
        }
    }
}

template <GgmlType type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_gemv_kq_m(const char* __restrict__ w, size_t row_bytes, int nrows, int ncols,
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
    float tmp[KQ_ROWS_M] = {};
    if (live)
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi)
            vdot_multi<type>(wr, kbx, vdr * (gl % per_block), y + kbx * (qk / QK8_1), y_stride, n, tmp);
#pragma unroll
    for (int j = 0; j < KQ_ROWS_M; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) j * out_stride + row] = v;
    }
}

template <GgmlType type>
void kq_m_t(const char* w, size_t row_bytes, int nrows, int ncols, const block_q8_1* y, int n, float* out, int out_stride,
            cudaStream_t s) {
    constexpr int qk = qtraits<type>::qk, per_block = qtraits<type>::qi / vdr_of<type>();
    const int lanes = (ncols / qk) * per_block;
    int G = per_block;
    while (G < lanes && G < 32) G *= 2;
    const int ys = ncols / QK8_1;
#define FNX_KQM(g) k_gemv_kq_m<type, g><<<dim3((nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g)), MMVQ_THREADS, 0, s>>>( \
        w, row_bytes, nrows, ncols, y, ys, n, out, out_stride)
    if constexpr (per_block <= 2) { if (G == 2) { FNX_KQM(2); return; } }
    if constexpr (per_block <= 4) { if (G == 4) { FNX_KQM(4); return; } }
    if constexpr (per_block <= 8) { if (G == 8) { FNX_KQM(8); return; } }
    if constexpr (per_block <= 16) { if (G == 16) { FNX_KQM(16); return; } }
    FNX_KQM(32);
#undef FNX_KQM
}
}  // namespace

// the same matrix/vector product as kq_gemv, with the weight block loaded once for all n rows
void kq_gemv_multi(uint32_t type, const void* w, size_t row_bytes, int nrows, int ncols, const void* y, int n, float* out,
                   int out_stride, void* st) {
    if (n < 1 || n > KQ_ROWS_M) throw std::runtime_error("kq_gemv_multi: 1.." + std::to_string(KQ_ROWS_M) + " activation rows");
    if (ncols % QK8_1) throw std::runtime_error("kq_gemv_multi: columns must be a multiple of 32");
    cudaStream_t s = (cudaStream_t) st;
    const char* p = (const char*) w;
    const block_q8_1* yq = (const block_q8_1*) y;
#define FNX_KQMT(t) if (type == t) { kq_m_t<t>(p, row_bytes, nrows, ncols, yq, n, out, out_stride, s); return; }
    FNX_KQMT(T_Q8_0) FNX_KQMT(T_Q4_K) FNX_KQMT(T_Q5_K) FNX_KQMT(T_Q6_K) FNX_KQMT(T_IQ4_NL) FNX_KQMT(T_IQ4_XS)
#undef FNX_KQMT
    throw std::runtime_error("kq_gemv_multi: dense type " + std::to_string(type) + " stays Q8S");
}
}  // namespace fnx
