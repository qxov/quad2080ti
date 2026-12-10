// The MoE family: the multi-row decode dots, dense.cuh (moe_q4k's shexp down reuses its q8s_block),
// moe.cuh, moe_q4k.cuh, the routing/swiglu/combine kernels and the MoE launchers: route, the gate/up
// and down GEMV group, the router (with its cpu-MoE merge) and the expert-cache and probe launchers.
// One TU of the split kernels.cu.
#include "kcommon.cuh"
#include "../static_params.hpp"

namespace fnx {
#include "qdot_multi.cuh"
#include "dense.cuh"
#include "moe.cuh"
#include "moe_q4k.cuh"
namespace {

// ---------------------------------------------------------------- MoE routing, swiglu, combine
__global__ void k_topk(const float* logits, int* topi, float* topw) {
    __shared__ float p[NEXP];
    __shared__ float sh[32];
    __shared__ int si[32];
    const int t = blockIdx.x, e = threadIdx.x;
    const float l = logits[(size_t) t * NEXP + e];
    const float m = block_max(l, sh);
    const float ex = __expf(l - m);
    const float z = block_sum(ex, sh);
    p[e] = ex / z;
    __syncthreads();
    float sel_sum = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        // argmax of p over the block (ties: the lower index)
        float v = p[e];
        int idx = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        __syncthreads();
        if ((e & 31) == 0) { sh[e >> 5] = v; si[e >> 5] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = sh[0];
            int bi = si[0];
            for (int w = 1; w < NEXP / 32; ++w)
                if (sh[w] > bv || (sh[w] == bv && si[w] < bi)) { bv = sh[w]; bi = si[w]; }
            topi[t * TOPK + k] = bi;
            topw[t * TOPK + k] = bv;
            p[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (e == 0) {
        for (int k = 0; k < TOPK; ++k) sel_sum += topw[t * TOPK + k];
        for (int k = 0; k < TOPK; ++k) topw[t * TOPK + k] /= sel_sum;
    }
}

// one thread: distinct experts in first-seen order, each with the tokens (and pairs) that picked it
__global__ void k_jobs(const int* topi, int T, Job* gu, Job* dn, int* njobs) {
    int nj = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < TOPK; ++k) {
            const int e = topi[t * TOPK + k], pair = t * TOPK + k;
            int j = 0;
            while (j < nj && gu[j].w != e) ++j;
            if (j == nj) { gu[j].w = e; gu[j].n = 0; dn[j].w = e; dn[j].n = 0; ++nj; }
            gu[j].y[gu[j].n] = t;
            gu[j].out[gu[j].n] = pair;
            ++gu[j].n;
            dn[j].y[dn[j].n] = pair;
            dn[j].out[dn[j].n] = pair;
            ++dn[j].n;
        }
    njobs[0] = nj;
    njobs[1] = nj;
}

__global__ void k_swiglu_q8(const float* g, const float* u, block_q8_1* q, int n) {
    const int row = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    const size_t i = (size_t) row * n + b * 32 + lane;
    const float xi = silu_(g[i]) * u[i];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& y = q[(size_t) row * (n / 32) + b];
    y.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
}

__global__ void k_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
    out[(size_t) t * N + i] = s + sigm(sh_logit[t]) * sh[(size_t) t * N + i];
}
}  // namespace

void route(const float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_down, int* njobs, void* st) {
    k_topk<<<T, NEXP, 0, (cudaStream_t) st>>>(logits, topi, topw);
    k_jobs<<<1, 1, 0, (cudaStream_t) st>>>(topi, T, jobs_gu, jobs_down, njobs);
    ck_launch("route");
}

void swiglu_q8_1(const float* g, const float* u, void* q, int n, int rows, void* st) {
    k_swiglu_q8<<<dim3((n / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(g, u, (block_q8_1*) q, n);
    ck_launch("swiglu_q8_1");
}

void moe_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out, int T, void* st) {
    k_combine<<<dim3((N + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(part, topw, sh, sh_logit, out);
    ck_launch("moe_combine");
}
namespace {
// FNX_PREFETCH_PROBE: guess[t][k], the top 10 of logits row t (NEXP each; ties: the lower index), a warp per row
__global__ void k_probe_guess(const float* logits, int T, int* guess) {
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= T) return;
    float v[NEXP / 32];
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * NEXP + lane + 32 * i];
    unsigned taken = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NEXP;
        for (int i = 0; i < NEXP / 32; ++i)
            if (!(taken >> i & 1u) && v[i] > bv) bv = v[i], bi = lane + 32 * i;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (lane == 0) guess[t * TOPK + k] = bi;
    }
}
// the window's distinct experts picked (topi) and guessed: cnt[0] += picked, cnt[1] += guessed, cnt[2] += both,
// cnt[3] += 1 (layer-windows); with the layer's slots (slot_of, before the window's cache plan) cnt[4] += picked and
// not in a slot, cnt[5] += those guessed, cnt[6] += guessed and neither picked nor in a slot (copies a prefetch wastes)
__global__ void k_probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt) {
    __shared__ unsigned char a[NEXP], g[NEXP];
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) a[e] = g[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < T * TOPK; i += blockDim.x) {
        a[topi[i]] = 1;
        g[guess[i]] = 1;
    }
    __syncthreads();
    unsigned na = 0, ng = 0, nb = 0, nm = 0, nmg = 0, nw = 0;
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) {
        na += a[e];
        ng += g[e];
        nb += a[e] & g[e];
        if (slot_of && slot_of[e] < 0) {
            nm += a[e];
            nmg += a[e] & g[e];
            nw += g[e] & !a[e];
        }
    }
    atomicAdd(&cnt[0], (unsigned long long) na);
    atomicAdd(&cnt[1], (unsigned long long) ng);
    atomicAdd(&cnt[2], (unsigned long long) nb);
    if (threadIdx.x == 0) atomicAdd(&cnt[3], 1ull);
    atomicAdd(&cnt[4], (unsigned long long) nm);
    atomicAdd(&cnt[5], (unsigned long long) nmg);
    atomicAdd(&cnt[6], (unsigned long long) nw);
}
__global__ void k_route_count(const int* topi, int n, unsigned* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&cnt[topi[i]], 1u);
}
__global__ void k_route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long at = atomicAdd(len, 1ull);
    if (at < cap) trace[at] = (unsigned) layer << 16 | (unsigned) topi[i];
}
}  // namespace
namespace {
// the plan alone (cache_plan, moe.cuh), one warp
__global__ void __launch_bounds__(32) k_cache_plan(const Job* jobs, const int* njobs, int layer, ExpertCache ec, int* list) {
    cache_plan<1>(jobs, njobs[0], layer, ec, list);
}
// the listed experts' matrices (gu_bytes and dn_bytes each, multiples of 16: the layer's) from their host copies to
// their slots in pool p
__global__ void __launch_bounds__(256) k_cache_copy(ExpertCache ec, int p, const int* list, size_t gu_bytes, size_t dn_bytes) {
    const int n = list[0];
    const size_t ug = gu_bytes / 16, per = ug + dn_bytes / 16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) n * per; i += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (i / per);
        const size_t o = i % per;
        const unsigned int packed = (unsigned int) list[1 + k];
        const int g = (int) (packed & 0xffffu);
        const int slot = (int) (packed >> 16);
        const int target_slot = (slot > 0) ? slot : ec.slot_of[g];
        if (target_slot < ec.s0[p]) continue;
        char* at = ec.pool[p] + (size_t) (target_slot - ec.s0[p]) * ec.slot_bytes[p];
        if (o < ug) reinterpret_cast<uint4*>(at)[o] = reinterpret_cast<const uint4*>(ec.host_gu[g])[o];
        else reinterpret_cast<uint4*>(at + ec.dn_off[p])[o - ug] = reinterpret_cast<const uint4*>(ec.host_dn[g])[o - ug];
    }
}
}  // namespace
void cache_copy(const ExpertCache& ec, int p, const int* list, void* st) {
    k_cache_copy<<<640, 256, 0, (cudaStream_t) st>>>(ec, p, list, ec.dn_off[p], ec.slot_bytes[p] - ec.dn_off[p]);
    ck_launch("cache_copy");
}
__global__ void __launch_bounds__(32) k_cache_commit(ExpertCache ec, int p, const int* list) {
    const int n = list[0];
    for (int k = threadIdx.x; k < n; k += 32) {
        const int g = list[1 + k];
        const int s = ec.slot_of[g];
        if (s >= ec.s0[p]) {
            char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
            ec.ep_gu[g] = at;
            ec.ep_dn[g] = at + ec.dn_off[p];
        }
    }
}
__global__ void __launch_bounds__(32) k_dmz_commit(ExpertCache ec, int p, const int* list) {
    const int n = list[0];
    for (int k = threadIdx.x; k < n; k += 32) {
        const unsigned int packed = (unsigned int) list[1 + k];
        const int g = (int) (packed & 0xffffu);
        const int slot = (int) (packed >> 16);
        if (slot >= ec.s0[p]) {
            ec.owner[slot] = g;
            ec.slot_of[g] = slot;
            char* at = ec.pool[p] + (size_t) (slot - ec.s0[p]) * ec.slot_bytes[p];
            ec.ep_gu[g] = at;
            ec.ep_dn[g] = at + ec.dn_off[p];
        }
    }
}
void moe_cache(int layer, size_t gu_stride, size_t dn_stride, const ExpertCache& ec, int* list, void* st, const Job* jobs, const int* njobs) {
    const int p = ec.pool_of[layer];
    if (gu_stride != ec.dn_off[p] || ec.dn_off[p] + dn_stride != ec.slot_bytes[p])
        throw std::runtime_error("moe_cache: the layer's experts are not its pool's size");
    if (jobs) k_cache_plan<<<1, 32, 0, (cudaStream_t) st>>>(jobs, njobs, layer, ec, list);
    k_cache_copy<<<64, 256, 0, (cudaStream_t) st>>>(ec, p, list, gu_stride, dn_stride);
    k_dmz_commit<<<1, 32, 0, (cudaStream_t) st>>>(ec, p, list);
    ck_launch("moe_cache");
}
void moe_cache_commit(int layer, const ExpertCache& ec, const int* list, void* st) {
    const int p = ec.pool_of[layer];
    k_cache_commit<<<1, 32, 0, (cudaStream_t) st>>>(ec, p, list);
    ck_launch("moe_cache_commit");
}
namespace {
// the arena pool's slots [from, to) lent (their experts to RAM, the slots empty and ref 3), or [to, from) given back
// (empty, ref 0: the first misses take them); then lent[p] = to and the hand past the lent ones
__global__ void k_arena_slots(ExpertCache ec, int from, int to) {
    const int p = ec.arena_pool, s0 = ec.s0[p];
    const bool lend = to > from;
    for (int i = (lend ? from : to) + blockIdx.x * blockDim.x + threadIdx.x; i < (lend ? to : from); i += gridDim.x * blockDim.x) {
        const int s = s0 + i;
        if (const int o = ec.owner[s]; o >= 0) {
            ec.slot_of[o] = -1;
            ec.ep_gu[o] = ec.host_gu[o];
            ec.ep_dn[o] = ec.host_dn[o];
        }
        ec.owner[s] = -1;
        ec.ref[s] = lend ? 3 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ec.lent[p] = to;
        if (ec.hand[p] < s0 + to) ec.hand[p] = s0 + to;
    }
}
}  // namespace
void arena_slots(const ExpertCache& ec, int from, int to, void* st) {
    if (ec.arena_pool < 0 || from < 0 || to < 0 || from > ec.n[ec.arena_pool] || to > ec.n[ec.arena_pool])
        throw std::runtime_error("arena_slots: slots out of range");
    if (from == to) return;
    k_arena_slots<<<64, 256, 0, (cudaStream_t) st>>>(ec, from, to);
    ck_launch("arena_slots");
}
void route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap, void* st) {
    k_route_trace<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(topi, n, layer, trace, len, cap);
    ck_launch("route_trace");
}
void route_count(const int* topi, int n, unsigned* cnt, void* st) {
    k_route_count<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(topi, n, cnt);
    ck_launch("route_count");
}
void probe_guess(const float* logits, int T, int* guess, void* st) {
    k_probe_guess<<<1, 32 * MAXT, 0, (cudaStream_t) st>>>(logits, T, guess);
    ck_launch("probe_guess");
}
void probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt, void* st) {
    k_probe_score<<<1, 128, 0, (cudaStream_t) st>>>(topi, guess, T, slot_of, cnt);
    ck_launch("probe_score");
}
__global__ void __launch_bounds__(256) k_cpu_moe_merge(CpuMoeBox* box, float* part) {
    if (!box) return;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (box->n_miss > 0) {
            const unsigned long long target = box->req_seq;
            while (*(volatile const unsigned long long*) &box->done_seq < target) {
                __nanosleep(64);
            }
            __threadfence_system();
        }
    }
    __syncthreads();
    const int n_miss = box->n_miss;
    if (n_miss <= 0) return;
    int total_slots = 0;
    for (int m = 0; m < n_miss; ++m) {
        const int mn = box->miss_n[m];
        for (int s = 0; s < mn; ++s) {
            const int out_slot = box->miss_out[m][s];
            const float* src = box->y_out + (size_t) (total_slots + s) * N;
            float* dst = part + (size_t) out_slot * N;
            for (int i = threadIdx.x; i < N; i += 256) {
                dst[i] = src[i];
            }
        }
        total_slots += mn;
    }
}

void cpu_moe_merge(CpuMoeBox* d_cpu_box, float* part, void* st) {
    if (!d_cpu_box) return;
    k_cpu_moe_merge<<<1, 256, 0, (cudaStream_t) st>>>(d_cpu_box, part);
    ck_launch("cpu_moe_merge");
}

void router_route(const float* W, const uint16_t* Wbf, const float* x, float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_dn,
                  int* njobs, void* st, const ExpertCache* ec, int layer, int* list, const Q8S* sh_gu, int sh_rows, const void* sh_y,
                  float* sh_out, CpuMoeBox* d_cpu_box) {
    cudaStream_t s = (cudaStream_t) st;
    ShexpUp su;
    if (sh_gu) {
        if (sh_rows < 1 || sh_rows >= 4096) throw std::runtime_error("router_route: the shared gate|up takes 1..4095 rows");
        for (int k = 0; k < Q8S_SEGS; ++k) su.w.q[k] = sh_gu->q, su.w.d[k] = sh_gu->d, su.w.out[k] = sh_out, su.w.end[k] = sh_rows, su.w.stride[k] = sh_rows;
        su.rows = sh_rows, su.cols = N, su.blocks = (sh_rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
        su.y = (const block_q8_1*) sh_y;
        int8_t* tq;
        float* td;
        twin_of(sh_y, N, tq, td);
        su.tq = tq, su.td = td;
    }
    const int grid = (NEXP + 1 + RR_ROWS - 1) / RR_ROWS + su.blocks;
    unsigned* counter = (unsigned*) (njobs + 1);
    const ExpertCache none{};
    if (ec && (layer < 0 || layer >= NL || !list)) throw std::runtime_error("router_route: a cache plan needs its layer and list");
    static const bool rr_bf_env = stat::RR_BF16 != 0;   // bf16 rows: half the traffic, bit-identical logits; static (src/static_params.hpp)
    const bool rr_bf = Wbf && rr_bf_env;                            // read once: this is every layer's launch path
    static bool rr_said = false;                                    // one line, so an A/B run can prove which branch ran
    if (!rr_said) {
        rr_said = true;
        std::fprintf(stderr, "fnx: k_router_route rows: %s (bf16 copy %s, FNX_RR_BF16=%d)\n", rr_bf ? "BF16" : "F32",
                     Wbf ? "built" : "absent", (int) rr_bf_env);
    }
#define FNX_RR(t) do { \
    if (rr_bf) k_router_route<t, true><<<grid, RR_THREADS, 0, s>>>(Wbf, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su, d_cpu_box); \
    else k_router_route<t, false><<<grid, RR_THREADS, 0, s>>>(W, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su, d_cpu_box); \
} while (0)
    switch (T) {
        case 1: FNX_RR(1); break;
        case 2: FNX_RR(2); break;
        case 3: FNX_RR(3); break;
        case 4: FNX_RR(4); break;
        case 5: FNX_RR(5); break;
        case 6: FNX_RR(6); break;
        case 7: FNX_RR(7); break;
        case 8: FNX_RR(8); break;
        case 9: FNX_RR(9); break;
        case 10: FNX_RR(10); break;
        case 11: FNX_RR(11); break;
        case 12: FNX_RR(12); break;
        case 13: FNX_RR(13); break;
        case 14: FNX_RR(14); break;
        case 15: FNX_RR(15); break;
        case 16: FNX_RR(16); break;
        default: throw std::runtime_error("router_route: T out of range");
    }
#undef FNX_RR
    ck_launch("router_route");
}
namespace {
void moe_mm(bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, void* out,
            void* st, int tt = 0) {
    const int T = tt ? tt : njobs_max / TOPK;   // the most rows a job has
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K:
            if (down) moe_launch<T_Q4_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T);
            else gu_q4k_launch(T, w, jobs, njobs, njobs_max, (const block_q8_1*) in, (float*) out, s);
            break;
        case T_Q5_K: moe_launch<T_Q5_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_Q5_1: moe_launch<T_Q5_1>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_Q4_0: moe_launch<T_Q4_0>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_Q8_0: moe_launch<T_Q8_0>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_IQ4_NL: moe_launch<T_IQ4_NL>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_IQ4_XS: moe_launch<T_IQ4_XS>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_IQ3_S: moe_launch<T_IQ3_S>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_IQ3_XXS: moe_launch<T_IQ3_XXS>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        case T_IQ2_S: moe_launch<T_IQ2_S>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;
        default: throw std::runtime_error("moe: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch(down ? "moe_down" : "moe_gate_up");
}

__global__ void k_swiglu_stacked(const float* gu, block_q8_1* hq, int ffs, int8_t* tq, float* td) {
    const int t = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= ffs / 32) return;
    const float* g = gu + (size_t) t * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& y = hq[(size_t) t * (ffs / 32) + b];
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[(size_t) t * ffs + b * 32 + lane] = qv;
        if (lane == 0) td[(size_t) t * (ffs / 32) + b] = __half2float(__float2half(d));
    }
}
}  // namespace

void moe_gate_up(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st,
                 const Q8S* sh_down, int sh_ffs, const float* sh_gu, float* sh_out) {
    if (!sh_down) {
        moe_mm(false, A, sa, jobs, njobs, njobs_max, xq, gu, st);
        return;
    }
    if (sh_ffs < 32 || sh_ffs > SH_MAXF || sh_ffs % 32) throw std::runtime_error("moe_gate_up: the shared expert's FF slice");
    ShexpDown sd;
    for (int k = 0; k < Q8S_SEGS; ++k) sd.w.q[k] = sh_down->q, sd.w.d[k] = sh_down->d, sd.w.out[k] = sh_out, sd.w.end[k] = N, sd.w.stride[k] = N;
    sd.rows = N, sd.ffs = sh_ffs, sd.gu = sh_gu;
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    const int T = njobs_max / TOPK;
    cudaStream_t s = (cudaStream_t) st;
    const block_q8_1* y = (const block_q8_1*) xq;
    switch (A.type) {
        case T_Q4_K: gu_q4k_launch(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_Q5_K: gu_sd_launch<T_Q5_K>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_Q5_1: gu_sd_launch<T_Q5_1>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_Q4_0: gu_sd_launch<T_Q4_0>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_Q8_0: gu_sd_launch<T_Q8_0>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_IQ4_NL: gu_sd_launch<T_IQ4_NL>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_IQ4_XS: gu_sd_launch<T_IQ4_XS>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_IQ3_S: gu_sd_launch<T_IQ3_S>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_IQ3_XXS: gu_sd_launch<T_IQ3_XXS>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_IQ2_S: gu_sd_launch<T_IQ2_S>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        default: throw std::runtime_error("moe_gate_up: the shared expert rides in the launch of expert type " + std::to_string(A.type) + " only for the types moe_mm handles");
    }
    ck_launch("moe_gate_up (with the shared expert)");
}
namespace {
void moe_mm_big(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, void* out,
                void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K:
            if (down) moe_launch_big<T_Q4_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s);
            else {
                if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
                k_moe_gu_q4k_big<<<dim3((w.nrows + Q4K_ROWS - 1) / Q4K_ROWS, njobs_cap), Q4K_THREADS, 0, s>>>(w, jobs, njobs,
                                                                                                         (const block_q8_1*) in, (float*) out);
            }
            break;
        case T_Q5_K: moe_launch_big<T_Q5_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q5_1: moe_launch_big<T_Q5_1>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q4_0: moe_launch_big<T_Q4_0>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q8_0: moe_launch_big<T_Q8_0>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ4_NL: moe_launch_big<T_IQ4_NL>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ4_XS: moe_launch_big<T_IQ4_XS>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ3_S: moe_launch_big<T_IQ3_S>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ3_XXS: moe_launch_big<T_IQ3_XXS>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ2_S: moe_launch_big<T_IQ2_S>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        default: throw std::runtime_error("moe: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch(down ? "moe_down (big jobs)" : "moe_gate_up (big jobs)");
}
}  // namespace

void moe_gate_up_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st) {
    moe_mm_big(false, A, sa, jobs, njobs, njobs_cap, xq, gu, st);
}
void moe_down_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const float* gu, float* part, void* st) {
    moe_mm_big(true, A, sa, jobs, njobs, njobs_cap, gu, part, st);
}

void moe_gate_up_jobs(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st) {
    moe_mm(false, A, sa, jobs, njobs, njobs_cap, xq, gu, st, MAXT);
}
void moe_down(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st) {
    moe_mm(true, A, sa, jobs, njobs, njobs_max, gu, part, st);
}
void swiglu_stacked_q8_1(const float* gu, void* hq, int ffs, int T, void* st) {
    int8_t* tq;
    float* td;
    twin_of(hq, ffs, tq, td);
    k_swiglu_stacked<<<dim3((ffs / 32 + 7) / 8, T), 256, 0, (cudaStream_t) st>>>(gu, (block_q8_1*) hq, ffs, tq, td);
    ck_launch("swiglu_stacked_q8_1");
}

}  // namespace fnx
