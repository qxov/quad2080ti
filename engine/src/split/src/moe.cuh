// The routed experts in three launches (included by kernels.cu, after k_mmvq's helpers):
//   router + route: the logits, top-10 per token, their weights, and the job list (one job per distinct expert);
//   gate|up: every job's stacked [gate; up] rows for its tokens;
//   down: each block makes its job's silu(gate) * up rows as q8_1 in shared memory, then the down rows.
// Output rows: pair t*TOPK+k. The shared expert runs beside them as dense launches into rows T*TOPK+t; the weighted
// sum happens in the ring.
namespace {

// The IQ3_S decode reads the 512-entry codebook through the shared-memory table staged in k_moe_gu_sd
// (one parallel-bank read per lookup instead of a divergent constant load: 32 LDC replays). The table is
// filled from the device-const iq3s_grid_dev; that include is the source of the 512 values.
#include "iq_tables_dev.cuh"

// The router and the routing in one launch. logits rows of NEXP + 1: the router's, then the shared expert's gate,
// a warp per row. The last block to finish selects each token's top 10 by logit (softmax is monotonic; ties: the lower
// index), a warp per token, the weights the selected softmax renormalized (exp(l - l_max) over the ten), and builds
// the jobs; with an ExpertCache (ec.n_slots) its first warp then plans the layer's slots (cache_plan).
constexpr int RR_THREADS = 256, RR_WPR = 2, RR_ROWS = RR_THREADS / 32 / RR_WPR;   // two warps per logit row

// one warp: the layer's jobs whose experts are in a slot keep it (ref 2: not to be taken); each other one takes the
// slot of the layer's pool that the pool's CLOCK hand reaches first with ref 0 (a ref 1 it passes drops to 0), its old
// expert pointing back at RAM. The hand goes round the pool's slots past its lent ones. list: how many took a slot,
// then their ids
template <int T>
__device__ void cache_plan(const Job* jobs, int nj, int layer, const ExpertCache& ec, int* list) {
    const int lane = threadIdx.x & 31, base = layer * NEXP, p = ec.pool_of[layer], lent = ec.lent[p];
    if (ec.arena_full && (p != ec.arena_pool || lent == 0)) {
        if (lane == 0) list[0] = 0;
        return;
    }
    const int swap_thresh = ec.lent[EC_POOLS + 1];
    const int swap_cap = ec.lent[EC_POOLS + 2];
    int* freq = ec.slot_of + NL * NEXP;

    const int s0 = max(ec.hand[p], ec.s0[p] + lent), n = (ec.s0[p] + ec.n[p]) - s0;
    if (n <= 0) {
        if (lane == 0) list[0] = 0;
        return;
    }

    // 1. global decay: 1/8 decay (freq -= max(1, freq >> 3)) so a temporarily idle first-tier does not drop straight to 0
    for (int x = lane; x < NEXP; x += 32) {
        const int gx = base + x;
        const int f = freq[gx];
        if (f > 0) freq[gx] = f - max(1, f >> 3);
    }
    __syncwarp();

    // 2. per-layer 64B (NEXP/8 bytes = uint32_t x 16) streak-fire bitmask filter (no streak bonus carried over to experts that did not fire)
    __device__ static uint32_t win_mask[NL][16];
    __shared__ uint32_t step_mask[16];

    if (lane < 16) step_mask[lane] = 0u;
    __syncwarp();

    // a single fire is +80, a streak fire that was also in the previous step's 64B mask is +140 (three in a row reach 80->210->255)
    const int base_grav = 80;
    const int streak_bonus = 60;

    if (lane == 0) {
        for (int j = 0; j < nj; ++j) {
            const int w = jobs[j].w;
            if (w >= 0 && w < NEXP) {
                const int g = base + w;
                const int s = ec.slot_of[g];
                if (s >= s0) ec.ref[s] = 2; // lock the first-tier in use this step
                const uint32_t w_word = win_mask[layer][w >> 5];
                const int add_g = ((w_word >> (w & 31)) & 1u) ? (base_grav + streak_bonus) : base_grav;
                freq[g] = min(255, freq[g] + add_g);
                step_mask[w >> 5] |= (1u << (w & 31));
            }
        }
    }
    __syncwarp();

    // overwrite with the last step's fire bitmask (64B) (to prevent 512-bit saturation from OR accumulation)
    if (lane < 16) {
        win_mask[layer][lane] = step_mask[lane];
    }
    __syncwarp();

    // 3. promote experts whose score reached 255 (active first-tier protection wall: skip the in-use ref==2, swap only cold slots with min_sc < 64)
    const int cap = (swap_cap > 0) ? swap_cap : 1;
    int k = 0;
    if (lane == 0) {
        for (int j = 0; j < nj && k < cap; ++j) {
            const int w = jobs[j].w;
            const int g = base + w;
            if (ec.slot_of[g] >= 0) continue;
            if (freq[g] < 255) continue;

            int victim = -1;
            int min_sc = 999999;
            for (int i = 0; i < n; ++i) {
                const int cand = s0 + i;
                if (ec.ref[cand] == 2) continue; // never evict a first-tier that HIT this step (ref 2)
                const int co = ec.owner[cand];
                if (co == -2) continue;
                const char* cat = ec.pool[p] + (size_t) (cand - ec.s0[p]) * ec.slot_bytes[p];
                if (co >= 0 && ec.host_gu[co] == cat) continue;
                const int sc = (co < 0) ? -1 : (int) freq[co];
                if (sc < min_sc) {
                    min_sc = sc;
                    victim = cand;
                }
            }
            // if even the coldest first-tier scores 64 or more (active within roughly the last 10 steps), treat it as active and stop swapping
            if (victim < 0 || min_sc >= 64) break;

            if (const int o = ec.owner[victim]; o >= 0) {
                ec.slot_of[o] = -1;
                ec.ep_gu[o] = ec.host_gu[o];
                ec.ep_dn[o] = ec.host_dn[o];
                freq[o] = 32; // an evicted former first-tier keeps residual warmth, not a full 0
            }
            ec.owner[victim] = -2;
            ec.ref[victim] = 2;
            freq[g] = 192; // the newly promoted first-tier gets an initial protection score of 192
            list[1 + k] = (victim << 16) | (g & 0xffff);
            ++k;
        }
    }
    __syncwarp();

    for (int j = lane; j < nj; j += 32) {
        const int s = ec.slot_of[base + jobs[j].w];
        if (s >= s0) ec.ref[s] = 1;
    }
    if (lane == 0) list[0] = k;
}
template <int T, bool BF>
__global__ void __launch_bounds__(RR_THREADS, T == 1 ? 3 : 0) k_router_route(const void* __restrict__ Wv, const float* __restrict__ x,
                                                             float* __restrict__ logits, int* __restrict__ topi,
                                                             float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                             int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                             const ExpertCache ec, int layer, int* list, const ShexpUp su,
                                                             CpuMoeBox* d_cpu_box) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;   // float4 chunks per lane
    const int nrr = (int) gridDim.x - su.blocks;              // the router's own blocks; the shared expert's after them
    if ((int) blockIdx.x >= nrr) {
        shexp_up_block<T>(su, blockIdx.x - nrr);
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < L) {
        float4 wv[NC];
        if (!BF) {
            const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(Wv) + (size_t) row * N) + half * NC * 32;
#pragma unroll
            for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
        } else {
            // bf16 rows: uint2 = four consecutive weights, the same element groups as the f32 float4s, so the sums
            // run in the identical order and the logits are bit-identical to the f32 kernel's (bf16 -> f32 is exact)
            const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(Wv) + (size_t) row * N) + half * NC * 32;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const uint2 u = __ldg(w2 + i * 32 + lane);
                wv[i] = make_float4(__uint_as_float((u.x & 0xffffu) << 16), __uint_as_float(u.x & 0xffff0000u),
                                    __uint_as_float((u.y & 0xffffu) << 16), __uint_as_float(u.y & 0xffff0000u));
            }
        }
        // V6 (the rtail2 gate-free win): the trailing token's x, issued now so its latency overlaps the first pair's dot
        float4 b2[NC];
        if (T > 2) {
            const float4* x4b = reinterpret_cast<const float4*>(x + (size_t) (T - 1) * N) + half * NC * 32;
#pragma unroll
            for (int i = 0; i < NC; ++i) b2[i] = x4b[i * 32 + lane];
        }
        // unrolled over the tokens: each pair's x loads and sums run beside the others' (rolled, the pairs waited on
        // each other: one wave of blocks, so latency set the time). Each logit's summation order is unchanged
#pragma unroll
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + half * NC * 32;
            const float4* y4 = two ? x4 + N / 4 : x4;
            float a = 0.f, c = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = (T > 2 && !two) ? b2[i] : x4[i * 32 + lane], d = y4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                c += wv[i].x * d.x + wv[i].y * d.y + wv[i].z * d.z + wv[i].w * d.w;
            }
            a = wsum(a);
            c = wsum(c);
            if (lane == 0) {
                rsum[t][warp] = a;
                if (two) rsum[t + 1][warp] = c;
            }
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, r = q % RR_ROWS, lrow = blockIdx.x * RR_ROWS + r;
        if (lrow < L) logits[(size_t) t * L + lrow] = rsum[t][r * RR_WPR] + rsum[t][r * RR_WPR + 1];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // top 10 per token: warp w takes tokens w, w + 8, ...; lane l holds experts l + 32 i
    __shared__ int ex[MAXT * TOPK];
    static_assert(T * TOPK < RR_THREADS, "a thread per pick and one more (the job count) below");
#pragma unroll 1
    for (int t = warp; t < T; t += RR_THREADS / 32) {
        float v[NEXP / 32];
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i) v[i] = __ldcg(logits + (size_t) t * L + lane + 32 * i);
        unsigned taken = 0;
        float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (k == 0) top0 = bv;
            const float ek = __expf(bv - top0);
            z += ek;
            if (lane == k) {
                wk = ek;
                topi[t * TOPK + k] = bi;
                ex[t * TOPK + k] = bi;
            }
        }
        if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
    }
    __syncthreads();
    __syncthreads();
    __shared__ int nj;
    __shared__ int firstpair[NEXP], slots[NEXP], jobof[NEXP];
    __shared__ unsigned char first[MAXT * TOPK];
    // jobs: one per distinct expert, numbered in the order of each expert's first pick; a pair takes the next slot of
    // its expert's job (the order of a job's rows does not matter)
    if (T == 1) {
        // decode: the top-10 above picks 10 DISTINCT experts (each pick is marked taken), so no pair duplicates to
        // merge. Job k is expert ex[k] with its single pair (token 0). The general path costs ~0.7 us here in six
        // __syncthreads + shared-atomic round-trips for work that is trivially 10 global stores; skip all of it.
        if (e < TOPK) {
            gu[e].w = dn[e].w = ex[e];
            gu[e].n = dn[e].n = 1;
            gu[e].y[0] = 0;
            gu[e].out[0] = dn[e].y[0] = dn[e].out[0] = e;
        }
        if (e == 0) { njobs[0] = TOPK; nj = TOPK; *counter = 0u; }
    } else {
        constexpr int P = T * TOPK;
        for (int x2 = e; x2 < NEXP; x2 += RR_THREADS) {
            firstpair[x2] = P;
            slots[x2] = 0;
        }
        __syncthreads();
        if (e < P) atomicMin(&firstpair[ex[e]], e);
        __syncthreads();
        if (e < P) first[e] = firstpair[ex[e]] == e;
        __syncthreads();
        if (e < P && first[e]) {
            int j = 0;
            for (int q = 0; q < e; ++q) j += first[q];
            jobof[ex[e]] = j;
            gu[j].w = dn[j].w = ex[e];
        }
        __syncthreads();
        if (e < P) {
            const int j = jobof[ex[e]], s = atomicAdd(&slots[ex[e]], 1);
            gu[j].y[s] = e / TOPK;
            gu[j].out[s] = dn[j].y[s] = dn[j].out[s] = e;
        }
        __syncthreads();
        if (e < P && first[e]) gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = slots[ex[e]];
        if (e == P) {
            int n = 0;
            for (int q = 0; q < P; ++q) n += first[q];
            njobs[0] = nj = n;
            *counter = 0u;
        }
    }
    if (!ec.n_slots) {
        if (d_cpu_box && e == 0) d_cpu_box->n_miss = 0;
        return;
    }
    __syncthreads();
    if (warp == 0) cache_plan<T>(gu, nj, layer, ec, list);
    if (!d_cpu_box) return;
    __syncthreads();
    // Separate VRAM-resident jobs (for GPU) vs RAM-resident misses (for CPU Hybrid TP worker) in-place
    __shared__ int s_n_miss;
    if (e == 0) {
        int g_cnt = 0, m_cnt = 0;
        const int base = layer * NEXP;
        for (int j = 0; j < nj; ++j) {
            const Job jb_gu = gu[j];
            const Job jb_dn = dn[j];
            const int w = jb_gu.w;
            if (ec.slot_of[base + w] >= 0) {
                if (g_cnt != j) {
                    gu[g_cnt] = jb_gu;
                    dn[g_cnt] = jb_dn;
                }
                ++g_cnt;
            } else {
                d_cpu_box->miss_w[m_cnt] = w;
                d_cpu_box->miss_n[m_cnt] = jb_gu.n;
                for (int s = 0; s < jb_gu.n; ++s) {
                    d_cpu_box->miss_y[m_cnt][s] = jb_gu.y[s];
                    d_cpu_box->miss_out[m_cnt][s] = jb_gu.out[s];
                }
                ++m_cnt;
            }
        }
        s_n_miss = m_cnt;
        njobs[0] = g_cnt;
        d_cpu_box->layer = layer;
        d_cpu_box->T = T;
        d_cpu_box->n_miss = m_cnt;
    }
    __syncthreads();
    if (s_n_miss > 0) {
        for (int i = e; i < T * N; i += RR_THREADS) {
            d_cpu_box->x_in[i] = x[i];
        }
        __syncthreads();
        if (e == 0) {
            __threadfence_system();
            d_cpu_box->req_seq = d_cpu_box->req_seq + 1ULL;
            __threadfence_system();
        }
    }
}

// FNX_MD (kernels.cu): the window rows a weight block is decoded against at a time in the down kernels, whose job size
// is not a template argument. 8 is the widest single pass decode runs at (moe_launch makes h for the whole window when
// T <= 8); the extra words a held block costs stay in registers.
constexpr int MD_ROWS = 8;

// rows of one job: tmp[j] = W row . y[ys[j]] for j < n <= TT, G lanes per row. FNX_MD (the default) decodes a weight
// block once and runs the window's rows against it; FNX_MD=0 calls the single-row dot n times. The two agree in bits.
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                         int y_stride, float* tmp, const uint32_t* smtab = nullptr) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (live)
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#if FNX_MD
            if constexpr (multi_of<type> && TT >= FNX_MD_MIN) {
                vdots<type, TT>(wr, [&](int j) { return y + (size_t) ys[j] * y_stride + kby; }, kbx, kqs, n, tmp, smtab);
            } else
#endif
            {
#pragma unroll
                for (int j = 0; j < TT; ++j)
                    if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) ys[j] * y_stride + kby, kbx, kqs);
            }
        }
}

// The job's n activation rows (each y_stride q8_1 blocks) packed contiguously into shared memory, token j at
// offset j * y_stride: every weight-row of the block then reads the activation from shared (fast, no L1 sector
// split) instead of re-reading the same q8_1 blocks once per weight-row from L1. One cooperative pass, one sync.
template <int TH>
__device__ __forceinline__ void stage_act(const block_q8_1* y, const int* ys, int n, int y_stride, block_q8_1* s_act) {
    constexpr int BINT = (int) (sizeof(block_q8_1) / 4);   // 9
    const int* src = (const int*) y;
    int* dst = (int*) s_act;
    for (int b = threadIdx.x; b < n * y_stride; b += TH) {
        const int t = b / y_stride, blk = b - t * y_stride;
        const int* s = src + (size_t) ys[t] * y_stride * BINT + blk * BINT;
        int* d = dst + b * BINT;
#pragma unroll
        for (int i = 0; i < BINT; ++i) d[i] = s[i];
    }
}

// job_rows with the activation read from shared memory (s_act: token j at j * y_stride) instead of the global y.
// Same values, same term order -> bit-identical to job_rows.
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows_sm(const char* wr, bool live, int ncols, int n, const block_q8_1* s_act,
                                            int y_stride, float* tmp, const uint32_t* smtab = nullptr) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (live)
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#if FNX_MD
            if constexpr (multi_of<type> && TT >= FNX_MD_MIN) {
                vdots<type, TT>(wr, [&](int j) { return s_act + (size_t) j * y_stride + kby; }, kbx, kqs, n, tmp, smtab);
            } else
#endif
            {
#pragma unroll
                for (int j = 0; j < TT; ++j)
                    if (j < n) tmp[j] += vdot<type>(wr, s_act + (size_t) j * y_stride + kby, kbx, kqs);
            }
        }
}

// job_rows that stages the job's activation into shared memory first when use_smem (the block was launched with
// enough dynamic shared memory), else falls back to the global reads. Bit-identical either way. (Not a pointer
// check: a zero-size extern __shared__ pointer is non-null, so it cannot signal "no dynamic shared memory".)
template <GgmlType type, int G, int TT, int TH>
__device__ __forceinline__ void job_rows_act(const char* wr, bool live, int ncols, int n, const block_q8_1* y,
                                             const int* ys, int y_stride, block_q8_1* s_act, float* tmp, int use_smem,
                                             const uint32_t* smtab = nullptr) {
    if (use_smem) {
        stage_act<TH>(y, ys, n < TT ? n : TT, y_stride, s_act);   // the block allocated TT rows: nothing past that
        __syncthreads();
        job_rows_sm<type, G, TT>(wr, live, ncols, n, s_act, y_stride, tmp, smtab);
    } else
        job_rows<type, G, TT>(wr, live, ncols, n, y, ys, y_stride, tmp, smtab);
}

// TT: the most rows a job has in this launch (the window's T): the loop unrolls that far, not to MAXT
template <int G, int TT = MAXT>
__device__ __forceinline__ void job_store(const float* tmp, int n, bool live, int row, const int* outs, float* out, int out_stride) {
    const int gl = threadIdx.x % G;
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) outs[j] * out_stride + row] = v;
    }
}

// one thread's dot of U columns of a weight row (its unit `u`) with one q8_1 activation row
template <GgmlType type, int U>
__device__ __forceinline__ float unit_dot(const char* wrow, int u, const block_q8_1* y) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    float s = 0.f;
    if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i) s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
    return s;
}

#include "moe_w.cuh"

// gate|up: rows [0, 2 * ffs) of each job [0, *njobs)
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out, int use_smem) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    extern __shared__ block_q8_1 s_act[];
    job_rows_act<TA, G, TT, MMVQ_THREADS>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, s_act, tmp, use_smem);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// down: one block per (job, rows_per_block rows). The block first makes its tokens' h = silu(gate) * up (gu rows
// jb.y[j] of [gate (ffs) | up (ffs)]) as q8_1 in shared memory; thread (row, u) then dots its 32-column unit u of the
// row with each token's h, and the block sums a row's units into out row jb.out[j]
constexpr int DN_THREADS = 256, DN_U = 32, DN_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;   // DN_MAXB: ffs / 32 on any card

// every pair's h for k_moe_down, made once by k_moe_h (each of the ~70 down blocks of a job made its own). One MoE runs at
// a time on a card (its window's stream), so one buffer per card
__device__ block_q8_1 g_moe_hq[MAXT * TOPK][DN_MAXB];

// h = silu(gate) * up of pair row e of gu ([gate (ffs) | up (ffs)]) as q8_1, a warp per (pair, 32 columns)
__global__ void k_moe_h(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / DN_U, q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& h = g_moe_hq[e][b];
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

// PRE: the pairs' h made by k_moe_h (past 8 rows: kbench 16 rows 82.9 -> 70.7 us); else each block makes its own (the
// extra launch costs more than it saves: 5 rows 30.7 -> 31.7)
template <GgmlType TA, bool PRE>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    extern __shared__ float dn_part[];   // [the window's T][DN_THREADS] (launched with that much): MAXT's would halve the
    float(*part)[DN_THREADS] = reinterpret_cast<float(*)[DN_THREADS]>(dn_part);   // blocks an SM holds
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            reinterpret_cast<int*>(&hq[j][b])[q % 9] = reinterpret_cast<const int*>(&g_moe_hq[jb.y[j]][b])[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    if (live) {
        const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
#if FNX_MD
        if (multi_of<TA> && n >= FNX_MD_MIN_DN) {
            for (int b0 = 0; b0 < n; b0 += MD_ROWS) {
                const int nm = min(MD_ROWS, n - b0);      // nb is the block count: this chunk's row count is nm
                float s[MD_ROWS];
                unit_dots<TA, DN_U, MD_ROWS>(wr, u, &hq[b0][0], DN_MAXB, nm, s);
                for (int j = 0; j < nm; ++j) part[b0 + j][threadIdx.x] = s[j];
            }
        } else
#endif
        for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
        const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
        if (orow >= w.nrows) continue;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
        out[(size_t) jb.out[j] * w.nrows + orow] = s;
    }
}

template <GgmlType type> constexpr int per_block_of() { return qtraits<type>::qi / vdr_of<type>(); }
template <GgmlType type> constexpr bool unit_ok(int U) { return U % qtraits<type>::qk == 0; }

// lanes per row: enough to keep every block of a row busy (as mmvq picks them)
template <GgmlType TA> int moe_g(int ncols) {
    constexpr int pa = per_block_of<TA>();
    const int lanes = (ncols / qtraits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

// k_moe_gu for BigJobs: the job's pairs MAXT at a time through the row
template <GgmlType TA, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        job_rows<TA, G, MAXT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
        job_store<G>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

// k_moe_down for BigJobs: per MAXT pairs, their h into shared memory, the dots, the sums
template <GgmlType TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        if (live) {
#if FNX_MD
            if (multi_of<TA> && n >= FNX_MD_MIN_DN) {
                for (int b0 = 0; b0 < n; b0 += MD_ROWS) {
                    const int nm = min(MD_ROWS, n - b0);  // nb is the block count: this chunk's row count is nm
                    float s[MD_ROWS];
                    unit_dots<TA, DN_U, MD_ROWS>(wr, u, &hq[b0][0], DN_MAXB, nm, s);
                    for (int j = 0; j < nm; ++j) part[b0 + j][threadIdx.x] = s[j];
                }
            } else
#endif
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
        }
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

template <GgmlType TA>
void moe_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                    cudaStream_t s) {
    if (down) {
        if (!unit_ok<TA>(DN_U) || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / DN_U);
        k_moe_down_big<TA><<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        return;
    }
    const int G = moe_g<TA>(w.ncols);
#define FNX_MB(g)                                                                                                        \
    {                                                                                                                    \
        const dim3 grid((w.nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_cap);                              \
        k_moe_gu_big<TA, g><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, out);                 \
        return;                                                                                                          \
    }
    if constexpr (per_block_of<TA>() <= 4) { if (G == 4) FNX_MB(4) }
    if constexpr (per_block_of<TA>() <= 8) { if (G == 8) FNX_MB(8) }
    if constexpr (per_block_of<TA>() <= 16) { if (G == 16) FNX_MB(16) }
    FNX_MB(32)
#undef FNX_MB
}

// How much of a block's shared memory the staging may take. It shares the per-block window with the kernel's OWN
// static arrays, which grow with the window too: the fused gate|up (k_moe_gu_sd) carries dense.cuh's shexp_down_blocks
// arrays, tq[TT * SH_MAXF] and td[TT * SH_MAXF / 32], so its static shared memory is sizeof(Job) + pad + 288 * TT
// (measured with cudaFuncGetAttributes: 432 B at TT=1, 1584 B at TT=5, 4752 B at TT=16) against 144 B for k_moe_gu.
// The IQ3_S instances of k_moe_gu_sd additionally carry the P7 codebook (smtab, 512 x uint32 = 2048 B), so their
// static is 2192 + 288*TT (6800 B at TT=16): ptxas keeps smtab only where the dots read it, i.e. TA == T_IQ3_S,
// and the fused budget below reserves it for exactly those instances (2026-12-12: without the reservation the
// largest fused window overran the 49152 B block window and cudaLaunchKernel failed with cudaErrorInvalidValue).
// Asking for the staging plus more than the window leaves is what makes cudaLaunchKernel fail with
// cudaErrorInvalidValue ("invalid argument"), and the engine reads that at its next ck_launch (moe_mma.cu, which is a
// plain cudaGetLastError) and blames it on the kernel launched there. 0: the kernel reads the activation globally.
// (sm_75 gives 49152 B per block without a per-kernel opt-in and 65536 B with one: cudaFuncAttributeMaxDynamic-
// SharedMemorySize, which has to be set outside a graph capture. Setting it would keep the staging at TT=16 too; the
// plain window is used here because it needs no capture-sensitive host calls on the hot path.)
template <GgmlType TA>
inline size_t gu_smem_limit(int T, bool fused) {
    static const size_t blk = [] {                              // the device's per-block shared memory window
        int dev = 0, b = 49152;
        if (cudaGetDevice(&dev) == cudaSuccess) cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlock, dev);
        return (size_t) b;
    }();
    const size_t st = sizeof(Job) + 16
        + (fused ? (size_t) T * (SH_MAXF + sizeof(float) * (SH_MAXF / 32)) + (TA == T_IQ3_S ? 2048 : 0) : 0);
    return blk > st ? blk - st : 0;
}

// the gate|up kernel for a window of T rows (a job holds at most T)
template <GgmlType TA, int G>
void gu_launch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out) {
    // Stage the window's activation into shared memory (the decode's T-scaling wall): one copy per block, then
    // every weight-row reads it from shared. 0 when it does not fit -> the kernel falls back to the global reads.
    size_t smem = (size_t) T * (w.ncols / 32) * sizeof(block_q8_1);
    if (smem > gu_smem_limit<TA>(T, false)) smem = 0;
    const int use_smem = smem > 0;
    switch (T) {
        case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 4: k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 5: k_moe_gu<TA, G, 5><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 6: k_moe_gu<TA, G, 6><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 7: k_moe_gu<TA, G, 7><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 8: k_moe_gu<TA, G, 8><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 9: k_moe_gu<TA, G, 9><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 10: k_moe_gu<TA, G, 10><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 11: k_moe_gu<TA, G, 11><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 12: k_moe_gu<TA, G, 12><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 13: k_moe_gu<TA, G, 13><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 14: k_moe_gu<TA, G, 14><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 15: k_moe_gu<TA, G, 15><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        case 16: k_moe_gu<TA, G, 16><<<grid, MMVQ_THREADS, smem, s>>>(w, jobs, njobs, y, out, use_smem); break;
        default: throw std::runtime_error("moe gate|up: T out of range");
    }
}

// gate|up with the shared expert's swiglu and down as extra rows of blocks (the other expert types' version of k_moe_gu_q4k's sd rows): 256-thread blocks (the shared
// expert's q8s blocks are Q8S_THREADS wide), G lanes a row as k_moe_gu has them, so every row sums its terms in the same order and the answers are the same bits
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(Q8S_THREADS) k_moe_gu_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                         const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd, int sd_rows, int use_smem) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    extern __shared__ block_q8_1 s_act[];
    __shared__ uint32_t smtab[512];
    for (int t = threadIdx.x; t < 512; t += Q8S_THREADS) smtab[t] = iq3s_grid_dev[t];
    __syncthreads();
    job_rows_act<TA, G, TT, Q8S_THREADS>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, s_act, tmp, use_smem, smtab);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// SDQ: q8s blocks one shared expert block of the fused launch takes. The shared expert's down rows are the launch's
// cheapest work (0.44 MB of a T=1 launch's 3.06 MB) but they arrive as 8 rows of 40 blocks: 320 of its 720, and with 4
// blocks resident a SM on 68 SMs (272) that is what pushes a T=1 launch into a third, nearly empty wave. One row of
// blocks looping SDQ q8s blocks each runs the same per-row terms in 480 blocks (1.76 waves): shexp_down_blocks
// (dense.cuh) already grid-strides over its q8s blocks and every block makes its own swiglu in its own shared memory,
// so nothing but the launch's shape changes. Measured 12/13 (DEC-GEMV bench, card 3, prod live): 0.8-1.0 us off a T=1
// gate|up launch launched back to back, 1.8-2.8 us as a single launch, in all three gate|up types and 3.3% at T=16;
// the shared expert's down output compared bitwise against the prod kernel is identical.
constexpr int SDQ = 4;

template <GgmlType TA>
void gu_sd_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, cudaStream_t s, const ShexpDown& sd) {
    if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
    const int gx = (w.nrows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32), sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? ((sd_blocks + SDQ - 1) / SDQ + gx - 1) / gx : 0;          // SDQ q8s blocks a block: 8 rows of 40 blocks become 2
    const dim3 grid(gx, njobs_max + sd_rows);
    size_t smem = (size_t) T * (w.ncols / 32) * sizeof(block_q8_1);
    if (smem > gu_smem_limit<TA>(T, true)) smem = 0;      // fused: the swiglu/down arrays ride in the same block
    const int use_smem = smem > 0;
#define FNX_GS(t) case t: k_moe_gu_sd<TA, 32, t><<<grid, Q8S_THREADS, smem, s>>>(w, jobs, njobs, y, out, sd, sd_rows, use_smem); break;
    switch (T) {
        FNX_GS(1) FNX_GS(2) FNX_GS(3) FNX_GS(4) FNX_GS(5) FNX_GS(6) FNX_GS(7) FNX_GS(8)
        FNX_GS(9) FNX_GS(10) FNX_GS(11) FNX_GS(12) FNX_GS(13) FNX_GS(14) FNX_GS(15) FNX_GS(16)
        default: throw std::runtime_error("moe gate|up (shared expert): T out of range");
    }
#undef FNX_GS
}

template <GgmlType TA>
void moe_launch(bool down, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                cudaStream_t s, int T) {
    if (down) {
        if (!unit_ok<TA>(DN_U) || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / DN_U), nh = njobs_max * (w.ncols / DN_U);   // njobs_max: the window's pairs
        const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
        const size_t smem = sizeof(float) * T * DN_THREADS;
        if (T > 8) {
            if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
            k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
            k_moe_down<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        } else {
            k_moe_down<TA, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        }
        return;
    }
    // gate|up rows have N columns, where every type's lanes per row come to 32: only that variant is compiled (the
    // others, never used, were 192 of the file's kernels). Q4_K's gate|up has a kernel of its own (moe_q4k.cuh)
    if constexpr (TA == T_Q4_K) {
        throw std::runtime_error("moe gate|up: Q4_K runs gu_q4k_launch");
    } else {
        if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
        const dim3 grid((w.nrows + MMVQ_THREADS / 32 - 1) / (MMVQ_THREADS / 32), njobs_max);
        gu_launch<TA, 32>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, out);
    }
}


}  // namespace
