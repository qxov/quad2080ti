// The hyper-connection read (build_hc_mix) in one launch of H_NS * H_RG = 80 blocks' work, with two grid barriers
// (included by kernels.cu). The Q8_0 mixes run on int8 activations with dp4a, as llama.cpp's CUDA path quantizes a
// Q8_0 matmul's input to q8_1.
//   down:   block (slice s of 512 columns, row group): R' = R + bo * 2 sigmoid(inj / HC) for the slice, xs = R' * w_norm,
//           its square sums, xs as int8 per 32; partial dots of the slice for the group's rows (the down rows, then the
//           four inject rows in bf16 on xs itself). Then the block issues its up weights' loads.
//   reduce: (after the first barrier) one warp per 32 rows of lo and token: rs per stream from the slices' square sums,
//           lo = silu(rs-weighted sum of the slices' partials / HC) as int8 per 32; the inject rows likewise.
//   up:     (after the second barrier) block b = 32 columns: every stream's up row of each column . lo, then
//           mixed = mean_c xn_c * sigmoid(.), R <- R' when a write was folded in, mixed as q8_1 when asked.
// The barriers need every block of the grid resident at once: the grid is one block per SM, up to 80 (hc_prepare), and a
// block of a card with fewer SMs (a 72-SM PG500-216) takes the down and up parts of 80 / SMs of them in turn, each the
// same sums in the same order, so the same bits. Nothing else may run on the card during a read (the engine's
// second-stream branches fork after it). A barrier that waits too long sets bit 4 of err.
//
// A second shape compiles by including this file a second time with FNX_HC_SHAPE set to its slice width: every name
// below then carries that width as a suffix, so both copies live in one TU without clashing (kernels.cu does exactly
// this for the 640-column shape FNX_HC640 picks at runtime). The shapes' sums group differently (the slice count
// changes), so their mixed differs by the odd ulp; the q8_1 form and the GEMVs that read it do not care.
#ifdef FNX_HC_SHAPE
#define HC_CAT2(a, b) a##b
#define HC_CAT(a, b) HC_CAT2(a, b)
#define HC_SUF(n) HC_CAT(n, HC_CAT(_, FNX_HC_SHAPE))
#define HC_SL_VALUE FNX_HC_SHAPE
#define H_SL HC_SUF(H_SL)
#define H_NS HC_SUF(H_NS)
#define H_SPS HC_SUF(H_SPS)
#define H_RPG HC_SUF(H_RPG)
#define H_ROWS HC_SUF(H_ROWS)
#define H_RG HC_SUF(H_RG)
#define H_TPRD HC_SUF(H_TPRD)
#define H_DT HC_SUF(H_DT)
#define H_BLOCKS HC_SUF(H_BLOCKS)
#define H_RPW HC_SUF(H_RPW)
#define H_UPC HC_SUF(H_UPC)
#define H_TPRU HC_SUF(H_TPRU)
#define H_UB HC_SUF(H_UB)
#define hc_bar_mod HC_SUF(hc_bar_mod)
#define HcArgs HC_SUF(HcArgs)
#define rprime HC_SUF(rprime)
#define dot8i HC_SUF(dot8i)
#define q8_block HC_SUF(q8_block)
#define grid_sync HC_SUF(grid_sync)
#define rs_of HC_SUF(rs_of)
#define HcUp HC_SUF(HcUp)
#define k_hc HC_SUF(k_hc)
#define hc_launch HC_SUF(hc_launch)
#else
#define HC_SL_VALUE 512
#endif
namespace {

// row groups of 96 rows: lo's quantization blocks (32 rows) never straddle two groups
constexpr int H_SL = HC_SL_VALUE, H_NS = D / H_SL, H_SPS = N / H_SL, H_RPG = 96;
constexpr int H_ROWS = LR + HC, H_RG = (H_ROWS + H_RPG - 1) / H_RPG;
static_assert(H_RPG % 32 == 0, "lo blocks inside a group");
constexpr int H_TPRD = 8, H_DT = (H_RPG * H_TPRD + 31) / 32 * 32, H_BLOCKS = H_NS * H_RG;
// FNX_HC_FLAT's windows: the live rows of every slice in one flat row space, H_RPW rows (one down pass' worth of
// threads) a window. H_NS * H_ROWS / H_RPW = 68 windows: on a 68-SM card no block does twice the others' rows.
constexpr int H_RPW = H_DT / H_TPRD;
// up: N / H_BLOCKS columns a block, H_TPRU lanes per column; lane b < LR / 32 takes lo's 32-value block b
constexpr int H_UPC = N / H_BLOCKS, H_TPRU = 16, H_UB = LR / 32;
static_assert(H_BLOCKS * H_UPC == N, "one up block per down block");
static_assert(H_UPC * H_TPRU <= H_DT && H_UB <= H_TPRU, "the up lanes");
// the grid barrier's counter runs modulo hc_bar_mod(g), a multiple of the grid size g, so every barrier's g arrivals
// stay in one generation [k * g, (k + 1) * g) across the wrap
__host__ __device__ constexpr unsigned hc_bar_mod(unsigned g) { return 0xffffffffu / g * g; }

struct HcArgs {
    float* R;
    const float* bo;
    const float* inj_prev;
    const float* w_norm;
    Q8S w_down;
    Q8S w_up;
    const uint16_t* w_inj;
    float eps;
    float* mixed;
    float* inject;
    float* part;   // [H_NS][T][H_ROWS]
    float* ssp;    // [T][H_NS]: the slices' square sums
    int8_t* loq;   // [T][LR]: lo as int8 per 32
    float* lod;    // [T][LR / 32]: their scales
    unsigned* bar;       // the grid barrier's counter (modulo hc_bar_mod(grid))
    unsigned* err;       // bit 4: a barrier timed out
    block_q8_1* q8;      // mixed as q8_1 too, or null
    int8_t* tq = nullptr;   // and its split twin, or null
    float* td = nullptr;
    unsigned long long* prof = nullptr;   // FNX_HC_PROFILE: per-block clock64 stamps [block][6], or null
    // FNX_HC_SPLIT: 0 the whole read in one launch (the barriers), 1 only the down part, 2 only the reduce and the up
    // part (the down part ran in an earlier launch on the same stream, so part / ssp are visible and no barrier is needed)
    int phase = 0;
    // FNX_HC_PROFILE: the profile buffer's row count (hc_prepare: the widest grid any launch on this card can have, so
    // the launch's aggregate tail sits past every shape's blocks). 0 without FNX_HC_PROFILE
    unsigned prof_rows = 0;
};

__device__ __forceinline__ float rprime(const HcArgs& a, int t, int c, int i) {
    float r = a.R[(size_t) t * D + c * N + i];
    if (a.bo) r = fmaf(a.bo[(size_t) t * N + i], 2.0f * sigm(a.inj_prev[t * HC + c] / (float) HC), r);
    return r;
}

// 8 int8 weights (uint2) . 8 int8 activations (two ints)
__device__ __forceinline__ int dot8i(const uint2 w, const int2 x) { return __dp4a((int) w.y, x.y, __dp4a((int) w.x, x.x, 0)); }

// one warp quantizes one 32-value block: lane i's value v -> q[i], the block's scale -> *d (lane 0)
__device__ __forceinline__ void q8_block(float v, int8_t* q, float* d) {
    const float amax = wmax(fabsf(v));
    const float sc = amax / 127.0f;
    q[threadIdx.x & 31] = amax == 0.0f ? 0 : (int8_t) roundf(v / sc);
    if ((threadIdx.x & 31) == 0) *d = sc;
}

// every block of the grid gets here before any goes on (the counter grows by the grid size g per barrier, modulo
// hc_bar_mod(g)). The block's last thread arrives and waits until the counter has left its barrier's generation: it is
// then 1 to 2 * g - 1 past the generation's start, as no block can pass the next barrier before this one does. A fence
// waits for the thread's own loads too, and that thread loads no up weights
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned* err, unsigned g) {
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) {
        __threadfence();
        const unsigned mod = hc_bar_mod(g);
        const unsigned old = atomicInc(bar, mod - 1u), base = old - old % g;
        const long long t0 = clock64();
        for (;;) {
            const unsigned cur = *(volatile unsigned*) bar;
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > 2000000000LL) {
                atomicOr(err, 4u);
                break;
            }
            __nanosleep(64);
        }
        __threadfence();
    }
    __syncthreads();
}

// rs for token k, stream c: 1 / sqrt(mean of R'^2 over the stream + eps), from the slices' square sums
__device__ __forceinline__ float rs_of(const HcArgs& a, int k, int c) {
    float v = 0.f;
    for (int ss = 0; ss < H_SPS; ++ss) v += __ldcg(a.ssp + (size_t) k * H_NS + c * H_SPS + ss);
    return rsqrtf(v / (float) N + a.eps);
}

// the up part's arrays (after the second barrier) in the down part's xs (done before the first): 16 rows fit 48 KB
template <int T> struct HcUp {
    int8_t lq[T][LR];
    float ld[T][LR / 32];
    float rs[T][HC];
    float ms[T][H_UPC];
    float gs[T][HC][H_UPC];
};

// ONE: one grid barrier instead of two: after it every block makes the whole of lo itself (the same sums in the same
// order, so the same bits) from the slices' partials in L2, and block 0 the inject rows; ~T * 77 KB of L2 reads a block,
// so for small windows only
// WALK: the grid is not exactly the share count, and each block takes the shares vb = blockIdx.x + k * gridDim.x in
// turn (a grid wider than the shares: the surplus blocks skip the share loops and only reach the barriers); else
// vb = blockIdx.x alone, without the loops (the walk costs a register over the 79 of 80 SMs' form, and a stack slot at
// T = 15)
// FLAT (T <= 8, the walk's case): the down part's shares as flat windows of H_RPW rows over the slices' live rows, so a
// short grid leaves no whole share for a second turn (see the down part below). Both forms' rows are one pass' worth of
// threads, so a window with fewer than H_RPW live rows has idle threads instead of a padded group
template <int T, bool ONE, bool WALK, bool FLAT>
__global__ void __launch_bounds__(H_DT, 1) k_hc(HcArgs a) {
    static_assert(sizeof(HcUp<T>) <= sizeof(float) * T * H_SL && LR % 16 == 0, "the up part's arrays inside xs, aligned");
    constexpr int NSL = FLAT ? 2 : 1;   // a flat window holds at most two slices' rows (H_RPW < H_ROWS / 2)
    __shared__ __align__(16) float xs[NSL][T][H_SL];
    __shared__ __align__(16) int8_t xq[NSL][T][H_SL];
    __shared__ float xd[NSL][T][H_SL / 32];
    __shared__ float red[NSL][T][H_DT / 32];
    HcUp<T>& up = *reinterpret_cast<HcUp<T>*>(&xs[0][0]);
    auto& lq = up.lq;
    auto& ld = up.ld;
    auto& rs = up.rs;
    auto& ms = up.ms;
    auto& gs = up.gs;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = WALK ? gridDim.x : (unsigned) H_BLOCKS;
    // FNX_HC_PROFILE: per-phase clock64 stamps, thread 0 only, synced so the thread is at the phase boundary
    unsigned long long c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0;
    // One profiled launch's six readings, by thread 0 at its end: the block's own row [blockIdx][6], and its five phase
    // deltas added to the card's running sums at [prof_rows*6 + 2 .. +6]. Block 0 also records the launch's T at +0, its
    // count at +1, its form at +7 (bit 0 the one-barrier form, bit 1 the flat down part, bit 2 the split's second
    // launch) and its own block count at +8. A block's readings share one SM's counter, so its phase's delta is one
    // trustworthy number; summing them over the grid and dividing by the launches needs no extra synchronization.
    // hc_profile_summary (khc.cu) reads the tail and clears the five sums.
    const auto prof_put = [&](unsigned long long x0, unsigned long long x1, unsigned long long x2, unsigned long long x3,
                              unsigned long long x4, unsigned long long x5) {
        unsigned long long* p = a.prof + (size_t) blockIdx.x * 6;
        p[0] = x0, p[1] = x1, p[2] = x2, p[3] = x3, p[4] = x4, p[5] = x5;
        const size_t tail = (size_t) (a.prof_rows ? a.prof_rows : gridDim.x) * 6;
        atomicAdd(a.prof + tail + 2, x1 - x0);   // down
        atomicAdd(a.prof + tail + 3, x2 - x1);   // the first barrier
        atomicAdd(a.prof + tail + 4, x3 - x2);   // reduce
        atomicAdd(a.prof + tail + 5, x4 - x3);   // the second barrier
        atomicAdd(a.prof + tail + 6, x5 - x4);   // up
        if (blockIdx.x == 0) {
            a.prof[tail] = (unsigned long long) T;
            a.prof[tail + 1] = atomicAdd(a.prof + tail + 1, 1ull) + 1ull;
            a.prof[tail + 7] = (unsigned long long) ((ONE ? 1 : 0) | (FLAT ? 2 : 0) | (a.phase == 2 ? 4 : 0));
            a.prof[tail + 8] = (unsigned long long) gridDim.x;
        }
    };
    if (a.prof) { __syncthreads(); if (t == 0) c0 = clock64(); }
    int vb = blockIdx.x;
    // FNX_HC_SPLIT phase 2: the down part ran in the earlier launch, so straight to the reduce and the up part; the
    // stream ordering publishes part / ssp, which is what the first barrier used to do
    if (a.phase == 2) {
    } else if constexpr (FLAT) {
        // the card's grid covers ceil(H_NS * nrows / H_RPW) = 68 windows, one each on a 68-SM card, where the shares
        // below leave 12 of the 80 shares for a second turn on 12 of the blocks (twice the rows, twice the prologues:
        // 192 rows' critical path instead of 96). A window's rows come from at most two slices (H_RPW < LR / 2), so it
        // quantizes both in its two slots; each row's dot still runs over the same 512 columns in the same order, and a
        // slice's square sums are made once, by the one window holding its row 0 (segment 2 of the window before it)
        const int nrows = a.w_inj ? H_ROWS : LR;
        const int nwin = (H_NS * nrows + H_RPW - 1) / H_RPW;
        for (int win = blockIdx.x; win < nwin; win += grid) {
            if (win != blockIdx.x) __syncthreads();   // the last window's dots are done with the slots
            const int f0 = win * H_RPW;
            const int s1 = f0 / nrows, r1 = f0 - s1 * nrows;
            const int n1 = H_RPW < nrows - r1 ? H_RPW : nrows - r1;
            const int s2 = s1 + 1, n2 = s2 < H_NS ? H_RPW - n1 : 0;
            const bool sq = r1 == 0;   // does this window start a slice, and so make its square sums?
            {
                float r[T];
                if (t < H_SL) {
                    const int col0 = s1 * H_SL, c = col0 / N, i0 = col0 - c * N;
                    const float wn = a.w_norm[col0 + t];
#pragma unroll
                    for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
                    for (int k = 0; k < T; ++k) xs[0][k][t] = r[k] * wn;
                }
                if (sq) {
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                        if (lane == 0) red[0][k][warp] = v;
                    }
                }
                __syncthreads();
                if (sq && t < T) {
                    float v = 0.f;
                    for (int w = 0; w < H_DT / 32; ++w) v += red[0][t][w];
                    a.ssp[(size_t) t * H_NS + s1] = v;
                }
                if (n2) {
                    if (t < H_SL) {
                        const int col0 = s2 * H_SL, c = col0 / N, i0 = col0 - c * N;
                        const float wn = a.w_norm[col0 + t];
#pragma unroll
                        for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
                        for (int k = 0; k < T; ++k) xs[1][k][t] = r[k] * wn;
                    }
                    if (!sq) {   // segment 2 starts the slice s2: its square sums, in the same r[] registers
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                            if (lane == 0) red[1][k][warp] = v;
                        }
                    }
                }
                __syncthreads();
                if (!sq && n2 && t < T) {
                    float v = 0.f;
                    for (int w = 0; w < H_DT / 32; ++w) v += red[1][t][w];
                    a.ssp[(size_t) t * H_NS + s2] = v;
                }
            }
            for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
                const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
                q8_block(xs[0][k][blk * 32 + lane], &xq[0][k][blk * 32], &xd[0][k][blk]);
            }
            if (n2)
                for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
                    const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
                    q8_block(xs[1][k][blk * 32 + lane], &xq[1][k][blk * 32], &xd[1][k][blk]);
                }
            __syncthreads();
            {
                constexpr int NQ = H_SL / 8 / H_TPRD;
                // one thread per row-lane of the window: idx = t / H_TPRD is the window's row, so the 8 lanes of a row
                // always share a slice (n1 and n2 are multiples of 4: so are f0 and nrows), and a row past the live ones
                // still runs the dot of row 0, as the grouped form's padded threads do
                const int j = t % H_TPRD, idx = t / H_TPRD;
                const bool seg2 = idx >= n1;
                const int sseg = seg2 ? s2 : s1, col0 = sseg * H_SL;
                const int row = seg2 ? idx - n1 : r1 + idx;
                const bool live = idx < n1 + n2;
                const int rr = live ? row : 0;
                int8_t* const xqs = &xq[seg2][0][0];
                float* const xds = &xd[seg2][0][0];
                float* const xss = &xs[seg2][0][0];
                if (rr < LR) {
                    const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
                    const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
                    uint2 u[NQ];
                    float sc[NQ];
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        u[q] = __ldg(w2 + q * H_TPRD + j);
                        sc[q] = f16(__ldg(wd + (q * H_TPRD + j) / 4));
                    }
#pragma unroll 1
                    for (int k = 0; k < T; ++k) {
                        float acc = 0.f;
#pragma unroll
                        for (int q = 0; q < NQ; ++q) {
                            const int ch = q * H_TPRD + j;
                            acc = fmaf(sc[q] * xds[k * (H_SL / 32) + ch / 4],
                                       (float) dot8i(u[q], *reinterpret_cast<const int2*>(xqs + k * H_SL + ch * 8)), acc);
                        }
                        for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                        if (live && j == 0) a.part[((size_t) sseg * T + k) * H_ROWS + row] = acc;
                    }
                } else {
                    const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR) * D + col0);
                    uint4 u[NQ];
#pragma unroll
                    for (int q = 0; q < NQ; ++q) u[q] = __ldg(w4 + q * H_TPRD + j);
#pragma unroll 1
                    for (int k = 0; k < T; ++k) {
                        float acc = 0.f;
#pragma unroll
                        for (int q = 0; q < NQ; ++q) {
                            const int ch = q * H_TPRD + j;
                            const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u[q]);
                            const float4 x0 = *reinterpret_cast<const float4*>(xss + k * H_SL + ch * 8);
                            const float4 x1 = *reinterpret_cast<const float4*>(xss + k * H_SL + ch * 8 + 4);
                            acc += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                                   bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                        }
                        for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                        if (live && j == 0) a.part[((size_t) sseg * T + k) * H_ROWS + row] = acc;
                    }
                }
            }
        }
    }
    // ---------------- down, for each of the block's shares vb
    // a grid wider than the shares (the 640 shape runs on the full 68-SM grid so the card stays locked to the read):
    // the surplus blocks skip the loops below and only arrive at the barriers, whose g is their gridDim
    else if (vb < H_BLOCKS) do {
    auto xsg = xs[0];   // the grouped form has one slot (NSL is 1 here)
    auto xqg = xq[0];
    auto xdg = xd[0];
    if (vb != blockIdx.x) __syncthreads();   // the last share's dots are done with xs / xq / xd
    const int s = vb / H_RG, grp = vb % H_RG;
    const int col0 = s * H_SL, c = col0 / N, i0 = col0 - c * N;
    // thread t < H_SL takes column t of every row, the rows' loads side by side (a row at a time, each cost a memory
    // latency: T of them on the group-0 blocks, which the others then waited for at the first barrier)
    static_assert(H_SL <= H_DT, "a thread per column");
    {
        float r[T];
        if (t < H_SL) {
            const float wn = a.w_norm[col0 + t];
#pragma unroll
            for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
            for (int k = 0; k < T; ++k) xsg[k][t] = r[k] * wn;
        }
        if (grp == 0) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                if (lane == 0) red[0][k][warp] = v;
            }
        }
    }
    __syncthreads();
    if (grp == 0 && t < T) {
        float v = 0.f;
        for (int w = 0; w < H_DT / 32; ++w) v += red[0][t][w];
        a.ssp[(size_t) t * H_NS + s] = v;
    }
    for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
        const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
        q8_block(xsg[k][blk * 32 + lane], &xqg[k][blk * 32], &xdg[k][blk]);
    }
    __syncthreads();
    {
        constexpr int NQ = H_SL / 8 / H_TPRD;
        const int j = t % H_TPRD, row = grp * H_RPG + t / H_TPRD;
        const int nrows = a.w_inj ? H_ROWS : LR;
        const bool live = t / H_TPRD < H_RPG && row < nrows;
        const int rr = live ? row : 0;
        // the thread's weights to registers, then one pass per row t (rolled: unrolled over T the kernel is tens of KB
        // of code, fetched cold at every launch)
        if (rr < LR) {
            const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
            const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
            uint2 u[NQ];
            float sc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                u[q] = __ldg(w2 + q * H_TPRD + j);
                sc[q] = f16(__ldg(wd + (q * H_TPRD + j) / 4));
            }
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    acc = fmaf(sc[q] * xdg[k][ch / 4], (float) dot8i(u[q], *reinterpret_cast<const int2*>(&xqg[k][ch * 8])), acc);
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR) * D + col0);
            uint4 u[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) u[q] = __ldg(w4 + q * H_TPRD + j);
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u[q]);
                    const float4 x0 = *reinterpret_cast<const float4*>(&xsg[k][ch * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xsg[k][ch * 8 + 4]);
                    acc += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                           bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        }
    }
    } while (WALK && (vb += grid) < H_BLOCKS);
    // FNX_HC_SPLIT phase 1: the down half ends here; the reduce and the up part follow in a later launch on the same
    // stream, whose ordering is the publish the grid barrier used to be. FNX_HC_PROFILE: this launch's whole life is the
    // down part, so its four later phases are stamped at the same reading and their deltas come out 0.
    if (a.phase == 1) {
        if (a.prof) { __syncthreads(); if (t == 0) { c1 = clock64(); c2 = c3 = c4 = c5 = c1; prof_put(c0, c1, c2, c3, c4, c5); } }
        return;
    }
    if (a.prof) { __syncthreads(); if (t == 0) c1 = clock64(); }
    // the up weights of share vb's 32 columns: lane uj < H_UB of column udd takes block uj of each stream's row. The
    // block's first share's are in flight through the reduction (nothing reads them before the barrier, so nothing
    // waits for them); a later share's load after the last share's up part
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    static_assert(H_UPC * H_TPRU < H_DT, "the block's last thread has no up lane (it runs the grid barrier)");
    uint4 wq[HC][2] = {};
    uint16_t wsh[HC] = {};
    const auto load_up = [&](int vb) {
        if (ulive)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const size_t urow = (size_t) cc * N + vb * H_UPC + udd;
                const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
                wq[cc][0] = __ldg(wp);
                wq[cc][1] = __ldg(wp + 1);
                wsh[cc] = __ldg(a.w_up.d + urow * (LR / 32) + uj);
            }
    };
    if (blockIdx.x < H_BLOCKS) load_up(blockIdx.x);   // surplus blocks of a wide grid load nothing
    if (a.phase != 2) grid_sync(a.bar, a.err, grid);   // FNX_HC_SPLIT phase 2: the stream already did the barrier's job
    if (a.prof) { __syncthreads(); if (t == 0) c2 = clock64(); }
    if constexpr (ONE) {
        if (a.prof && t == 0) c3 = c4 = c2;   // the one-barrier form has no second barrier
        // ---------------- reduce, in every block: rs, then lo per (token k, lo block b) a warp into lq / ld
        if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H_DT / 32) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            q8_block(silu_(sum / (float) HC), &lq[k][r & ~31], &ld[k][r / 32]);
        }
        if (blockIdx.x == 0 && a.w_inj && warp < T && lane < HC) {
            const int k = warp, r = LR + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            a.inject[k * HC + lane] = sum;
        }
        __syncthreads();
    } else {
    // ---------------- reduce: item (token k, lo block b) per warp, then each token's inject rows
    {
        constexpr int ITEMS = T * (LR / 32) + T;
        for (int it = blockIdx.x * (H_DT / 32) + warp; it < ITEMS; it += grid * (H_DT / 32)) {
            const bool inj_item = it >= T * (LR / 32);
            const int k = inj_item ? it - T * (LR / 32) : it / (LR / 32);
            // every lane runs the same path (q8_block shuffles across the warp); only an inject item's first HC lanes
            // have a row
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) a.inject[k * HC + lane] = sum;
            } else q8_block(silu_(sum / (float) HC), a.loq + k * LR + (r & ~31), a.lod + k * (LR / 32) + r / 32);
        }
    }
    if (a.prof) { __syncthreads(); if (t == 0) c3 = clock64(); }
    grid_sync(a.bar, a.err, grid);
    if (a.prof) { __syncthreads(); if (t == 0) c4 = clock64(); }
    // ---------------- up
    if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
    for (int e = t; e < T * LR / 4; e += H_DT) reinterpret_cast<int*>(&lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
    for (int e = t; e < T * (LR / 32); e += H_DT) ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
    __syncthreads();
    }
    // ---------------- up, share vb = 32 columns b
    vb = blockIdx.x;
    if (vb < H_BLOCKS) do {
    if (vb != blockIdx.x) {
        __syncthreads();   // the last share is done with gs / ms
        load_up(vb);
    }
    float wsc[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wsc[cc] = ulive ? f16(wsh[cc]) : 0.f;
    // one pass per row k, rolled (see the down part): the lane's block of lo against its block of each stream's row
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
        const int4 x0 = xp[0], x1 = xp[1];
        const float dl = ld[k][ulive ? uj : 0];
        float acc[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const uint4 w0 = wq[cc][0], w1 = wq[cc][1];
            int sacc = __dp4a((int) w0.x, x0.x, 0);
            sacc = __dp4a((int) w0.y, x0.y, sacc);
            sacc = __dp4a((int) w0.z, x0.z, sacc);
            sacc = __dp4a((int) w0.w, x0.w, sacc);
            sacc = __dp4a((int) w1.x, x1.x, sacc);
            sacc = __dp4a((int) w1.y, x1.y, sacc);
            sacc = __dp4a((int) w1.z, x1.z, sacc);
            sacc = __dp4a((int) w1.w, x1.w, sacc);
            acc[cc] = wsc[cc] * dl * (float) sacc;
        }
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc[cc] += __shfl_xor_sync(0xffffffffu, acc[cc], o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc[cc];   // the sigmoid below, once per element on
        }                                                                      // every lane (here a warp issued it for 2)
    }
    __syncthreads();
    // item (k, c, col): this block's 32 columns of stream c, row k, coalesced along the columns
    const int b = vb;
    for (int e = t; e < T * HC * H_UPC; e += H_DT) {
        const int col = e % H_UPC, cc = (e / H_UPC) % HC, k = e / (H_UPC * HC), dc = b * H_UPC + col;
        const float rv = rprime(a, k, cc, dc);
        if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
        gs[k][cc][col] = sigm(gs[k][cc][col]) * (rv * a.w_norm[cc * N + dc] * rs[k][cc]);
    }
    __syncthreads();
    for (int e = t; e < T * H_UPC; e += H_DT) {
        const int col = e % H_UPC, k = e / H_UPC;
        const float sum = (gs[k][0][col] + gs[k][1][col] + gs[k][2][col] + gs[k][3][col]) / (float) HC;
        a.mixed[(size_t) k * N + b * H_UPC + col] = sum;
        ms[k][col] = sum;
    }
    if (!a.q8) continue;
    __syncthreads();
    // the tail needs up blocks of exactly 32 columns: the GEMVs read mixed as q8_1, and its 32-value groups do not
    // align to wider blocks. A wider shape (FNX_HC640's 40) leaves mixed to a separate quantize_q8_1 launch instead.
    if constexpr (H_UPC == 32)
    if (warp < T) {
        const float xi = ms[warp][lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float dq = amax / 127.0f;
        block_q8_1& yq = a.q8[(size_t) warp * (N / 32) + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        yq.qs[lane] = qv;
        if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
        if (a.tq) {
            a.tq[(size_t) warp * N + b * 32 + lane] = qv;
            if (lane == 0) a.td[(size_t) warp * (N / 32) + b] = __half2float(__float2half(dq));
        }
    }
    } while (WALK && (vb += grid) < H_BLOCKS);
    if (a.prof) { __syncthreads(); if (t == 0) { c5 = clock64(); prof_put(c0, c1, c2, c3, c4, c5); } }
}

// one: k_hc's one-barrier form (built for windows of up to 8 rows); flat: its two-barrier form with the down part's
// flat windows (also T <= 8, and only worth it when the grid is short of H_BLOCKS, which is what makes the walk).
// split (FNX_HC_SPLIT up to 8 rows, FNX_HC_T16_SPLIT for 9..MAXT): two launches with no grid barrier at all, the down
// part then the one form's reduce + up part. grid: the card's, from hc_prepare
template <int T> void hc_launch(const HcArgs& a, cudaStream_t st, bool one, int grid, bool flat, bool split = false) {
    if (split) {
        // Every one of the H_BLOCKS shares runs once, in its own block: no spin barrier, and no walk's second turn (12 of
        // the 80 shares twice over on a 68-SM card). The down half lands part / ssp, and the stream's ordering hands them
        // to the reduce + up half; the reduce is the one form's, redone in each block (the same sums in the same order,
        // so the same mixed and inject bits as the single launch). The grid is H_BLOCKS, not the card's: nothing waits
        // for residency, so the surplus blocks simply start when an SM frees. prof stays on: each half stamps its own
        // row and adds its own five deltas, so a split read counts as two launches (the down half's four later phases are
        // 0, and the one form's reduce rides in the second half's up column).
        HcArgs d = a, u = a;
        d.phase = 1, u.phase = 2;
        k_hc<T, true, false, false><<<H_BLOCKS, H_DT, 0, st>>>(d);
        k_hc<T, true, false, false><<<H_BLOCKS, H_DT, 0, st>>>(u);
        return;
    }
    if constexpr (T <= 8) {
        // Flat pays off only on wide windows: one launch of each form in the harness measured grouped -> flat -3.0% at
        // T 2, -1.6% at T 4, -13.2% at T 6, -7.0% at T 8, and the no-spec ruler (T 1) measured a whole round 12.33 ms in
        // the one form against 12.88 ms in the flat one. The window count does not explain it (it follows the read's
        // rows, 68 either way): the flat form's two slots cost shared memory and a barrier a narrow read cannot
        // amortize. Take it from T 5 up, which is where the engine's verify windows actually live. And it cannot reach
        // far: its two slots put the block's static shared memory at 5'440 * T bytes (xs 4'096, xq 1'024, xd 128, red
        // 192) - ptxas measured 48'960 B at T 9, still inside the 49'152 a block gets without a dynamic-shared-memory
        // opt-in, and 54'400 B at T 10, past that budget and with only 11'136 B left of one block per SM's 64 KiB;
        // T 13's 70'720 B would not fit one block at all. (What a 54 KB static block does at launch was not measured:
        // no GPU ran here, so the flat form simply stays gated to T <= 8.) FNX_HC_T16_SPLIT takes the split form for
        // the wider windows instead: one slot, 2'720 * T bytes, and ptxas gives k_hc<16,true,false,false> 43'520 B of
        // shared memory in 78 registers - the same budget as the grouped k_hc<16,false,false,false> it replaces
        // (43'520 B, 80 registers).
        if (flat && !one && grid < H_BLOCKS && T >= 5) {
            k_hc<T, false, true, true><<<grid, H_DT, 0, st>>>(a);
            return;
        }
        if (one) {
            if (grid != H_BLOCKS) k_hc<T, true, true, false><<<grid, H_DT, 0, st>>>(a);
            else k_hc<T, true, false, false><<<grid, H_DT, 0, st>>>(a);
            return;
        }
    }
    if (grid != H_BLOCKS) k_hc<T, false, true, false><<<grid, H_DT, 0, st>>>(a);
    else k_hc<T, false, false, false><<<grid, H_DT, 0, st>>>(a);
}

}  // namespace
