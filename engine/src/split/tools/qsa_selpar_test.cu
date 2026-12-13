// selpar.cu - split k_idx_select (QSA radix select) from one block per row to G blocks per row with
// global per-row histograms and arrival barriers, so a row's 65536-key select runs across G SMs instead
// of one. Bit-exact: the global bin histogram equals the reference's, the same warp scan derives the
// same (thr, want), and contiguous chunks preserve index order, so cells[]/n_cells[] match exactly.
// Usage: selpar [ctx] [reps]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#include "kcommon.cuh"

namespace fnx {
std::vector<Q8Twin>& q8_twins() { static std::vector<Q8Twin> v; return v; }   // the .cu family defines this; we only need it to link
namespace {
#include "qsa.cuh"

// ---------------------------------------------------------------- parallel select
// grid (G, T), QSA_SEL_THREADS threads. Per row scratch (u32): [0] generation, then two parity sets
// of [5 barrier counters | 3 global histograms], then pown[QSP_MAXG] (shared by both parities).
// Launch r uses set (r & 1) and zeroes set (r+1 & 1) for the next replay; block 0 bumps the
// generation after the last barrier, so graph replays alternate sets without the host.
// G * T must fit the resident CTAs (1024-thread blocks: one per SM => 68); the launcher enforces it.
constexpr int QSP_MAXG = 64;
constexpr long long QSP_TIMEOUT = 4000000000LL;
constexpr int QSP_SET = 6 + 4 * 256;                        // 6 barriers + 4 global histograms, per parity
constexpr int QSP_SCRATCH = 1 + 2 * QSP_SET + 2 * QSP_MAXG; // per row

// one arrival per BLOCK: tid 0 posts and spins, the rest wait on syncthreads
__device__ __forceinline__ bool qsp_arrive_block(volatile unsigned* bar, int G, unsigned* err) {
    __shared__ bool ok_s;
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd((unsigned*)bar, 1u);
        const long long t0 = clock64();
        while (*bar < (unsigned) G) {
            if (clock64() - t0 > QSP_TIMEOUT) { atomicOr(err, 16u); break; }
        }
        ok_s = *bar >= (unsigned) G;
        __threadfence();
    }
    __syncthreads();
    return ok_s;
}

__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select_par(const float* __restrict__ scores, int* __restrict__ cells,
                                                                    int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                    int card, LaneRows lr, unsigned* scratch, unsigned* err, int G) {
    const int t = blockIdx.y, b = blockIdx.x, tid = threadIdx.x;
    const int p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    unsigned* rs = scratch + (size_t) t * QSP_SCRATCH;
    const unsigned gen = *rs;
    if (nv <= QSA_TOP) {   // dense row: no select, but rotate + clean the parity like every launch
        if (b == 0) {
            unsigned* nx = rs + 1 + ((gen & 1u) ^ 1u) * QSP_SET;
            for (int x = tid; x < QSP_SET; x += QSA_SEL_THREADS) nx[x] = 0;
            if (tid == 0) { n_cells[t] = -1; *rs = gen + 1u; }
        }
        return;
    }
    unsigned* set = rs + 1 + (gen & 1u) * QSP_SET;          // this launch's barrier + histogram set
    if (b == 0) {                                          // clean the set the NEXT launch uses
        unsigned* nx = rs + 1 + ((gen & 1u) ^ 1u) * QSP_SET;
        for (int x = tid; x < QSP_SET; x += QSA_SEL_THREADS) nx[x] = 0;
    }
    volatile unsigned* bar = (volatile unsigned*) set;
    unsigned* ghist = set + 6;
    unsigned* pown = rs + 1 + 2 * QSP_SET;
    unsigned* peq = pown + QSP_MAXG;
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    const int chunk = (nv + G - 1) / G, cb = min(nv, b * chunk), ce = min(nv, cb + chunk);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int x = tid; x < 256; x += QSA_SEL_THREADS) hist[x] = 0;
        __syncthreads();
        for (int j0 = cb; j0 < ce; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < ce ? key[j] : 0u;
            const bool in = j < ce && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        for (int x = tid; x < 256; x += QSA_SEL_THREADS) if (hist[x]) atomicAdd(ghist + pass * 256 + x, hist[x]);
        if (!qsp_arrive_block(bar + pass, G, err)) return;
        if (tid < 32) {   // every block derives the same (prefix, want) from the same global histogram, as the reference
            const int lane = tid, hi = 255 - 8 * lane;
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += __ldcg(ghist + pass * 256 + hi - i);
            unsigned before = own;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int bb2 = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + __ldcg(ghist + pass * 256 + bb) >= want) { bb2 = bb; break; }
                    acc += __ldcg(ghist + pass * 256 + bb);
                }
                prefix_s = prefix | ((unsigned) bb2 << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
    }
    // the final pass: contiguous chunks over G * QSA_SEL_THREADS threads; exact integer scans keep the
    // reference's order (ties: the first `want` by index)
    const unsigned thr = prefix;
    const int tchunk = (nv + G * QSA_SEL_THREADS - 1) / (G * QSA_SEL_THREADS);
    const int pid = b * QSA_SEL_THREADS + tid;
    const int j0 = min(nv, pid * tchunk), j1 = min(nv, j0 + tchunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    const int eq_start_local = s_eq[tid] - n_eq, tot_eq = s_eq[QSA_SEL_THREADS - 1];
    if (tid == 0) peq[b] = (unsigned) tot_eq;
    if (!qsp_arrive_block(bar + 4, G, err)) return;
    if (tid == 0) {
        unsigned teq = 0;
        for (int x = 0; x < b; ++x) teq += __ldcg(peq + x);
        want_s = teq;                         // keys equal to thr in the blocks before this one
    }
    __syncthreads();
    const int eq_start = (int) want_s + eq_start_local;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && kv_card(j) == card;
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    if (tid == 0) pown[b] = (unsigned) s_gt[QSA_SEL_THREADS - 1];
    if (!qsp_arrive_block(bar + 5, G, err)) return;
    if (tid == 0) {
        unsigned tot = 0;
        for (int x = 0; x < b; ++x) tot += __ldcg(pown + x);
        prefix_s = tot;                       // owned selected blocks in the blocks before this one
    }
    __syncthreads();
    int out = (int) prefix_s + (s_gt[tid] - own);
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && kv_card(j) == card) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (b == G - 1 && tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: total count and the tail
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
    // bump the generation for the next replay: every block has already read `gen` (they all passed
    // barrier 5, which this one follows), and the next launch starts only when this kernel completes.
    if (b == 0 && tid == 0) *rs = gen + 1u;
}

}  // namespace
}  // namespace fnx

using namespace fnx;

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static const char* dist_name[] = {"uniform", "clustered", "ties", "constant"};

static void fill_scores(std::vector<float>& s, int n, int mode, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int i = 0; i < n; ++i) {
        float v;
        switch (mode) {
            case 0: v = u(rng); break;
            case 1: {   // clustered: like real scores (few distinct high bits)
                float a = u(rng);
                v = 0.5f + 0.001f * a + (float)(rng() % 8) * 1e-5f;
                break; }
            case 2: v = (float)(rng() % 3); break;              // tons of ties at the threshold
            default: v = 0.75f; break;                          // constant
        }
        s[i] = v;
    }
}

int main(int argc, char** argv) {
    const int ctx = argc > 1 ? atoi(argv[1]) : 130000;
    const int reps = argc > 2 ? atoi(argv[2]) : 60;
    const int max_pools = 65536;
    const int T = 16;
    printf("selpar: ctx=%d max_pools=%d reps=%d\n", ctx, max_pools, reps);

    float* scores; int *cells_a, *cells_b, *nc_a, *nc_b, *pos0; unsigned *scratch, *err;
    CK(cudaMalloc(&scores, (size_t) T * max_pools * 4));
    CK(cudaMalloc(&cells_a, (size_t) T * QSA_MAXSEL * 4));
    CK(cudaMalloc(&cells_b, (size_t) T * QSA_MAXSEL * 4));
    CK(cudaMalloc(&nc_a, T * 4));
    CK(cudaMalloc(&nc_b, T * 4));
    CK(cudaMalloc(&pos0, 4));
    CK(cudaMalloc(&scratch, (size_t) T * QSP_SCRATCH * 4));
    CK(cudaMemset(scratch, 0, (size_t) T * QSP_SCRATCH * 4));
    CK(cudaMalloc(&err, 4));
    CK(cudaMemset(err, 0, 4));

    std::vector<float> host((size_t) T * max_pools);
    // ---- bit-exactness: every distribution x several pos0 (tail shapes) x G, replayed (parity sets)
    const int gs[] = {2, 4, 8, 16, 32, 64};
    const int pos0s[] = {ctx, ctx - 1, ctx - 2, ctx - 3, 2099, 2100, 2101, 2102, 520, 65536 * 4 - 1};
    int bad = 0, tests = 0;
    for (int mode = 0; mode < 4; ++mode) {
        for (int p0 : pos0s) {
            fill_scores(host, T * max_pools, mode, 1234 + p0);
            CK(cudaMemcpy(scores, host.data(), (size_t) T * max_pools * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pos0, &p0, 4, cudaMemcpyHostToDevice));
            k_idx_select<<<T, QSA_SEL_THREADS>>>(scores, cells_a, nc_a, max_pools, pos0, 0, LaneRows{});
            CK(cudaDeviceSynchronize());
            for (int G : gs) {
                if (G * T > 68) continue;
                for (int replay = 0; replay < 3; ++replay) {   // exercise the parity/generation reset
                    CK(cudaMemset(cells_b, 0xff, (size_t) T * QSA_MAXSEL * 4));
                    CK(cudaMemset(err, 0, 4));
                    k_idx_select_par<<<dim3(G, T), QSA_SEL_THREADS>>>(scores, cells_b, nc_b, max_pools, pos0, 0, LaneRows{}, scratch, err, G);
                    CK(cudaDeviceSynchronize());
                    unsigned herr = 0;
                    CK(cudaMemcpy(&herr, err, 4, cudaMemcpyDeviceToHost));
                    std::vector<int> a(T * QSA_MAXSEL), b(T * QSA_MAXSEL);
                    std::vector<int> na(T), nb(T);
                    CK(cudaMemcpy(a.data(), cells_a, (size_t) T * QSA_MAXSEL * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(b.data(), cells_b, (size_t) T * QSA_MAXSEL * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(na.data(), nc_a, T * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(nb.data(), nc_b, T * 4, cudaMemcpyDeviceToHost));
                    ++tests;
                    bool ok = herr == 0 && na == nb;
                    if (ok)
                        for (int t = 0; t < T && ok; ++t) {
                            const int n = na[t];
                            if (n < 0) continue;
                            for (int i = 0; i < n; ++i) if (a[t * QSA_MAXSEL + i] != b[t * QSA_MAXSEL + i]) { ok = false; break; }
                        }
                    if (!ok) {
                        ++bad;
                        printf("MISMATCH mode=%s pos0=%d G=%d replay=%d err=0x%x n[0]=%d vs %d\n", dist_name[mode], p0, G, replay, herr, na[0], nb[0]);
                        std::vector<unsigned> scr(QSP_SCRATCH);
                        CK(cudaMemcpy(scr.data(), scratch, QSP_SCRATCH * 4, cudaMemcpyDeviceToHost));   // row 0
                        printf("  gen=%u pown:", scr[0]);
                        for (int x = 0; x < G; ++x) printf(" %u", scr[1 + 2 * QSP_SET + x]);
                        printf("  peq:");
                        for (int x = 0; x < G; ++x) printf(" %u", scr[1 + 2 * QSP_SET + QSP_MAXG + x]);
                        printf("  bars(s0):");
                        for (int x = 0; x < 6; ++x) printf(" %u", scr[1 + x]);
                        printf("  bars(s1):");
                        for (int x = 0; x < 6; ++x) printf(" %u", scr[1 + QSP_SET + x]);
                        printf("\n");
                        for (int t = 0; t < 1; ++t)
                            for (int i = 0; i < std::min(na[t], nb[t]); ++i)
                                if (a[t * QSA_MAXSEL + i] != b[t * QSA_MAXSEL + i]) { printf("  row %d first diff at %d: %d vs %d\n", t, i, a[t * QSA_MAXSEL + i], b[t * QSA_MAXSEL + i]); break; }
                    }
                }
            }
        }
    }
    printf("bit-exact: %d tests, %d mismatches\n\n", tests, bad);

    // ---- timing on a realistic (clustered) score distribution at the prod ctx
    {
        fill_scores(host, T * max_pools, 1, 99);
        CK(cudaMemcpy(scores, host.data(), (size_t) T * max_pools * 4, cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int Ts[] = {1, 3, 5, 16};
    for (int t : Ts) {
        int p0 = ctx - t;
        CK(cudaMemcpy(pos0, &p0, 4, cudaMemcpyHostToDevice));
        printf("--- T=%d (nv=%d)\n", t, (p0 + 1) / QSA_POOL);
        std::vector<float> tr;
        {   // reference
            std::vector<float> ts;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(e0);
                k_idx_select<<<t, QSA_SEL_THREADS>>>(scores, cells_a, nc_a, max_pools, pos0, 0, LaneRows{});
                cudaEventRecord(e1);
                CK(cudaDeviceSynchronize());
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            printf("ref          %8.2f us\n", ts[ts.size() / 2] * 1000.f);
            tr = ts;
        }
        for (int G : gs) {
            if (G * t > 68) continue;
            std::vector<float> ts;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(e0);
                k_idx_select_par<<<dim3(G, t), QSA_SEL_THREADS>>>(scores, cells_b, nc_b, max_pools, pos0, 0, LaneRows{}, scratch, err, G);
                cudaEventRecord(e1);
                CK(cudaDeviceSynchronize());
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            unsigned herr = 0;
            CK(cudaMemcpy(&herr, err, 4, cudaMemcpyDeviceToHost));
            printf("G=%-3d       %8.2f us  (%.2fx)  err=0x%x\n", G, ts[ts.size() / 2] * 1000.f,
                   tr[tr.size() / 2] / ts[ts.size() / 2], herr);
        }
    }
    return 0;
}
