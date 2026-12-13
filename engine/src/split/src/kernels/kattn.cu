// Attention: the attention kernels and their .cuh includes (qsa, the prompt path), the kv-append and
// merged attn_prep kernels and the attn/qsa/kv launchers: one TU of the split kernels.cu.
#include "kcommon.cuh"
#include "../static_params.hpp"

namespace fnx {
namespace {

// ---------------------------------------------------------------- attention
// per (t, head): RMS norm with the weight, then NEOX rotary on dims [0, NROT): pairs (i, i + NROT/2)
__device__ void norm_rope(float* x, const float* w, int pos, float eps, const Rope& base, float* sh) {
    const int i = threadIdx.x;   // HD threads
    const float v = x[i];
    const float ms = block_sum(v * v, sh) / (float) HD;
    const float y = v * rsqrtf(ms + eps) * w[i];
    __syncthreads();
    x[i] = y;
    __syncthreads();
    if (i < NROT / 2) {
        const float theta = (float) rope_pos(base, pos, i) * rope_unit_freq(base, i, NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = x[i], x1 = x[i + NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + NROT / 2] = x0 * sn + x1 * cs;
    }
}

__global__ void k_attn_prep(float* qg, float* k, const float* qn, const float* kn, int nq, int nkv, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.y, h = blockIdx.x, pos0 = *pos0p;
    __shared__ float sh[32];
    if (h < nq) norm_rope(qg + ((size_t) t * nq + h) * 2 * HD, qn, pos0 + t, eps, base, sh);
    else norm_rope(k + ((size_t) t * nkv + (h - nq)) * HD, kn, pos0 + t, eps, base, sh);
}

#include "qsa.cuh"

// split-K attention: block (split s, row t, local KV head kvl) takes positions [s * len, (s + 1) * len) of
// [0, pos0 + t] (len: the context over ATT_SPLITS, rounded up to ATT_CH) in chunks of ATT_CH, for the local q heads
// of that KV head, with an online softmax; it writes each head's running max, sum and HD accumulators. The combine
// (block per local head and row) weighs the splits by exp(max_s - max), divides, and applies sigmoid(gate).
constexpr int ATT_SPLITS = 16, ATT_CH = 32, ATT_QPK = NQH / NKVH, ATT_MAXH = ATT_QPK, ATT_OWN = NQH / NCARD;
constexpr int ATT_ROWS = 64;   // rows the attention's scratch and merge ring hold (a prompt group; windows use MAXT)
struct AttPart {
    float m, z;
};

// positions <= p that card owns (block j on card kv_card(j)): its blocks before p's block whole, then p's up to p
__device__ __forceinline__ int kv_owned(int p, int card) {
    const int b = p / 4;
    const int blocks = (b + NCARD - 1 - card) / NCARD;   // blocks j < b with j % NCARD == card
    return blocks * 4 + (kv_card(b) == card ? p % 4 + 1 : 0);
}

// The online softmax's warp butterflies, split so that the first step (offset CHH) happens in registers: the lane
// that keeps both positions p and p + CHH of its head adds them itself, and the rest (offsets CHH/2 .. 1) stays
// inside that half of the warp. mask: the CHH lanes of the half. The pairings and the order of combination are the
// same as in wsum/wmax over all 32 lanes, so the sums are bit-identical; max needs no order at all.
__device__ __forceinline__ float hsum_half(int chh, unsigned mask, float v) {
    for (int o = chh >> 1; o; o >>= 1) v += __shfl_xor_sync(mask, v, o);
    return v;
}
__device__ __forceinline__ float hmax_half(int chh, unsigned mask, float v) {
    for (int o = chh >> 1; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(mask, v, o));
    return v;
}

// The K rows of a chunk are staged in shared memory in TWO halves of CHH = ATT_CH / 2 rows: kk[CHH][HD + 1] instead of
// kk[ATT_CH][HD + 1] (16448 B instead of 32896), which puts the block's static shared memory at 30320 B: two blocks per
// SM on the 2080 Ti (64 KiB/SM) instead of one. Bit-for-bit the same output as the one-buffer version:
//   * every (head, position) score is still one thread's fmaf chain over d = 0..HD-1, same order, same operands
//     (a row of the staged half is the same value the full-chunk load wrote into row pp),
//   * still exactly one online-softmax step per ATT_CH-position chunk: the lane that scores position c0 + jl keeps that
//     score for c0 + jl + CHH as well and does the butterfly's offset-CHH step in registers (hsum_half/hmax_half),
//     so max, sum, scale and e[hh][pp] come out with the same values in the same places,
//   * the heads move from the k loop to the halves of the warp: lanes 0..CHH-1 keep head 2*warp, lanes CHH..31 keep
//     head 2*warp + 1, and each half carries that head's m and z for the whole block. Same number of FFMA issue
//     slots per chunk (nh loops of HD), all 32 lanes of an active warp stay busy.
// Four barriers per chunk (was two): the second half of the K rows overwrites the staging, so it has to wait for
// every warp to finish reading the first half.
__global__ void __launch_bounds__(HD) k_attn_part(const float* qg, const __half* kc, const __half* vc, KvPages g, float* acc_out,
                                                  AttPart* mz_out, int nq, int q0, int nkv, int kv0, const int* pos0p,
                                                  const int* __restrict__ cells, const int* __restrict__ n_cells, int card, LaneRows lr) {
    // t: the window's row; its position and pages: its lane's (lr), or the sequence's *pos0p + t
    const int s = blockIdx.x, t = blockIdx.y, kvl = blockIdx.z, i = threadIdx.x, lane = i & 31, warp = i >> 5;
    g = row_pages(g, lr, t);
    // the attended positions (local indices on this card): the selection's list, or every owned one up to the row's
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(row_pos(lr, pos0p, t), card);
    // the local q heads of KV head kv0 + kvl: global heads [(kv0 + kvl) * QPK, + QPK) within [q0, q0 + nq)
    const int g0 = max(q0, (kv0 + kvl) * ATT_QPK), g1 = min(q0 + nq, (kv0 + kvl + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int len = ((ctx + ATT_SPLITS - 1) / ATT_SPLITS + ATT_CH - 1) / ATT_CH * ATT_CH;
    const int p0 = s * len, p1 = min(ctx, p0 + len);
    constexpr int CHH = ATT_CH / 2;
    __shared__ float q[ATT_MAXH][HD];
    __shared__ float kk[CHH][HD + 1];
    __shared__ float e[ATT_MAXH][ATT_CH];
    __shared__ float scale[ATT_MAXH];
    for (int k = i; k < nh * HD; k += HD) q[k / HD][k % HD] = qg[((size_t) t * nq + h0 + k / HD) * 2 * HD + k % HD];
    // the head this lane's half keeps, and the lane's place in its half; mask: the CHH lanes of that half
    const int jl = lane & (CHH - 1), hg = lane / CHH, hhg = 2 * warp + hg;
    const bool act = hhg < nh;
    const unsigned hmask = ((1u << CHH) - 1u) << (hg * CHH);
    float m = -INFINITY, z = 0.f;
    float acc[ATT_MAXH] = {};
    __syncthreads();
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += ATT_CH) {
        const int np = min(ATT_CH, p1 - c0);
        // the chunk's positions in two sub-loads: [c0, c0 + CHH) then [c0 + CHH, c0 + ATT_CH)
        const int npa = min(CHH, np), npb = np - CHH;
        float vr[ATT_CH];
        float sv0 = 0.f;
        // sub-load A: the K rows of the chunk's first CHH positions, and this thread's dimension of their V rows
#pragma unroll
        for (int pp = 0; pp < CHH; ++pp) {
            const int pos = pp < npa ? (list ? list[c0 + pp] : c0 + pp) : 0;
            if (g.q8) {
                const size_t r = kvq_row(g, pos) + (size_t) kvl * HD + i, sc = kvq_scale(g, pos) + ((size_t) kvl * HD + i) / KV8_GROUP;
                kk[pp][i] = pp < npa ? reinterpret_cast<const int8_t*>(kc)[r] * __half2float(kc[sc]) : 0.f;
                vr[pp] = pp < npa ? reinterpret_cast<const int8_t*>(vc)[r] * __half2float(vc[sc]) : 0.f;
                continue;
            }
            const size_t r = kvp_row(g, pos) + (size_t) kvl * HD + i;   // nkv == NKVH: a row holds both heads
            kk[pp][i] = pp < npa ? __half2float(kc[r]) : 0.f;
            vr[pp] = pp < npa ? __half2float(vc[r]) : 0.f;
        }
        __syncthreads();
        // the scores of the first CHH positions: lanes jl of an active half score head hhg, position c0 + jl
        if (act) {
            const float* qr = q[hhg];
            float* kr = kk[jl];
            float sacc = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) sacc = fmaf(qr[d], kr[d], sacc);
            sv0 = jl < npa ? sacc * rsqrtf((float) HD) : -INFINITY;
        }
        __syncthreads();
        // sub-load B: the K rows of the chunk's last CHH positions overwrite the staging; their V rows go to registers
#pragma unroll
        for (int pp = 0; pp < CHH; ++pp) {
            const int pos = pp < npb ? (list ? list[c0 + CHH + pp] : c0 + CHH + pp) : 0;
            if (g.q8) {
                const size_t r = kvq_row(g, pos) + (size_t) kvl * HD + i, sc = kvq_scale(g, pos) + ((size_t) kvl * HD + i) / KV8_GROUP;
                kk[pp][i] = pp < npb ? reinterpret_cast<const int8_t*>(kc)[r] * __half2float(kc[sc]) : 0.f;
                vr[CHH + pp] = pp < npb ? reinterpret_cast<const int8_t*>(vc)[r] * __half2float(vc[sc]) : 0.f;
                continue;
            }
            const size_t r = kvp_row(g, pos) + (size_t) kvl * HD + i;
            kk[pp][i] = pp < npb ? __half2float(kc[r]) : 0.f;
            vr[CHH + pp] = pp < npb ? __half2float(vc[r]) : 0.f;
        }
        __syncthreads();
        // the scores of the last CHH positions, then the chunk's one online-softmax step over all ATT_CH positions
        if (act) {
            const float* qr = q[hhg];
            float* kr = kk[jl];
            float sacc = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) sacc = fmaf(qr[d], kr[d], sacc);
            const float sv1 = CHH + jl < np ? sacc * rsqrtf((float) HD) : -INFINITY;
            const float mn = fmaxf(m, hmax_half(CHH, hmask, fmaxf(sv0, sv1)));
            const float w0 = sv0 == -INFINITY ? 0.f : __expf(sv0 - mn);
            const float w1 = sv1 == -INFINITY ? 0.f : __expf(sv1 - mn);
            const float sc = m == -INFINITY ? 0.f : __expf(m - mn);
            z = z * sc + hsum_half(CHH, hmask, w0 + w1);
            m = mn;
            e[hhg][jl] = w0;
            e[hhg][jl + CHH] = w1;
            if (jl == 0) scale[hhg] = sc;
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < ATT_MAXH; ++hh)
            if (hh < nh) acc[hh] *= scale[hh];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp)
#pragma unroll
            for (int hh = 0; hh < ATT_MAXH; ++hh)
                if (hh < nh) acc[hh] = fmaf(e[hh][pp], vr[pp], acc[hh]);
    }
#pragma unroll
    for (int hh = 0; hh < ATT_MAXH; ++hh) {
        if (hh >= nh) break;
        const size_t slot = ((size_t) t * nq + h0 + hh) * ATT_SPLITS + s;
        acc_out[slot * HD + i] = acc[hh];
    }
    if (act && jl == 0) mz_out[((size_t) t * nq + h0 + hhg) * ATT_SPLITS + s] = AttPart{m, z};
}

// this card's splits of head h, row t, as one partial: part[(t * NQH + h) * (HD + 2)] = acc (HD), m, z
__global__ void __launch_bounds__(HD) k_attn_local(const float* acc_in, const AttPart* mz_in, float* part) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * NQH + h) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    float* o = part + ((size_t) t * NQH + h) * (HD + 2);
    o[i] = acc;
    if (i == 0) {
        o[HD] = mx;
        o[HD + 1] = z;
    }
}

// (m, z, a) merged with (m2, z2, a2): the softmax of the union of their positions
__device__ __forceinline__ void att_merge(float& m, float& z, float& a, float m2, float z2, float a2) {
    const float mn = fmaxf(m, m2);
    const float w1 = m == -INFINITY ? 0.f : __expf(m - mn), w2 = m2 == -INFINITY ? 0.f : __expf(m2 - mn);
    z = w1 * z + w2 * z2;
    a = w1 * a + w2 * a2;
    m = mn;
}

// the cards' partials reduced onto each head's card (chunk c: heads [ATT_OWN c, ATT_OWN (c + 1))) in NCARD - 1 hops on
// the ring: card g sends its partial of chunk g - 1 to g + 1; each card after merges its own into it and sends it on,
// until the chunk's card, which merges its own last and applies the gate: out[t][h - ATT_OWN g] for its heads. fp32 LL
// words, one receive slot per hop.
__global__ void __launch_bounds__(HD) k_att_merge(AttRing r, const float* qg, const float* part, float* out, int T,
                                                  const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, hl = blockIdx.x, t = blockIdx.y;   // head hl of a chunk (0..ATT_OWN-1), row t
    constexpr int W = HD + 2;
    const size_t slot_sz = (size_t) ATT_ROWS * ATT_OWN * W, set_sz = (NCARD - 1) * slot_sz;
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * set_sz;
    unsigned long long* nin = (unsigned long long*) r.next_in + (tag & 1) * set_sz;
    auto word = [&](unsigned long long* b, int step, int k) { return b + step * slot_sz + ((size_t) t * ATT_OWN + hl) * W + k; };
    auto mine = [&](int chunk, int k) { return part[((size_t) t * NQH + chunk * ATT_OWN + hl) * W + k]; };
    auto put = [&](unsigned long long* p, float v) {
        *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
    };
    auto take = [&](const unsigned long long* p) {
        const long long t0 = clock64();
        unsigned long long w;
        for (;;) {
            w = *(const volatile unsigned long long*) p;
            if ((unsigned) (w >> 32) == tag) break;
            if (clock64() - t0 > 4000000000LL) { atomicOr(r.err, 1u); break; }
        }
        return __uint_as_float((unsigned) w);
    };
    // hop 1: my partial of chunk g - 1
    {
        const int c = (g + NCARD - 1) % NCARD;
        put(word(nin, 0, i), mine(c, i));
        if (i == 0) {
            put(word(nin, 0, HD), mine(c, HD));
            put(word(nin, 0, HD + 1), mine(c, HD + 1));
        }
    }
    // hop s + 1: chunk g - 1 - s from g - 1, merged with mine, on towards its card
#pragma unroll
    for (int s = 1; s < NCARD - 1; ++s) {
        const int c = (g + 2 * NCARD - 1 - s) % NCARD;
        float m = take(word(in, s - 1, HD)), z = take(word(in, s - 1, HD + 1)), a = take(word(in, s - 1, i));
        att_merge(m, z, a, mine(c, HD), mine(c, HD + 1), mine(c, i));
        put(word(nin, s, i), a);
        if (i == 0) {
            put(word(nin, s, HD), m);
            put(word(nin, s, HD + 1), z);
        }
    }
    // my chunk: the others' merged partial, then mine; the gate
    {
        float m = take(word(in, NCARD - 2, HD)), z = take(word(in, NCARD - 2, HD + 1)), a = take(word(in, NCARD - 2, i));
        att_merge(m, z, a, mine(g, HD), mine(g, HD + 1), mine(g, i));
        const int hg = g * ATT_OWN + hl;
        out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
    }
}

// The same merge in ONE hop (NCARD > 2): card g pushes its partial of chunk c into owner c's receive slot (slot (g - c - 1) mod NCARD, one per
// sender, the ring's NCARD - 1 slots), then merges the chunk it owns: its own partial and the senders' in card order 0 .. NCARD - 1.
// A hop on HIP costs a cross-card flag round trip (13-20 us); the ring's NCARD - 1 of them were most of the merge's 360 us on four cards.
__global__ void __launch_bounds__(HD) k_att_merge_a2a(AttRing r, const float* qg, const float* part, float* out, int T,
                                                      const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, hl = blockIdx.x, t = blockIdx.y;
    constexpr int W = HD + 2;
    const size_t slot_sz = (size_t) ATT_ROWS * ATT_OWN * W, set_sz = (NCARD - 1) * slot_sz;
    auto slot_of = [&](int sender, int owner) { return ((sender - owner - 1) % NCARD + NCARD) % NCARD; };   // 0 .. NCARD - 2 for sender != owner
    auto word = [&](unsigned long long* b, int step, int k) { return b + step * slot_sz + ((size_t) t * ATT_OWN + hl) * W + k; };
    auto mine = [&](int chunk, int k) { return part[((size_t) t * NQH + chunk * ATT_OWN + hl) * W + k]; };
    auto put = [&](unsigned long long* p, float v) {
        *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
    };
    auto take = [&](const unsigned long long* p) {
        const long long t0 = clock64();
        unsigned long long w;
        for (;;) {
            w = *(const volatile unsigned long long*) p;
            if ((unsigned) (w >> 32) == tag) break;
            if (clock64() - t0 > 4000000000LL) { atomicOr(r.err, 1u); break; }
        }
        return __uint_as_float((unsigned) w);
    };
    for (int c = 0; c < NCARD; ++c) {   // push my partial of every other card's chunk to its owner
        if (c == g) continue;
        unsigned long long* in_c = (unsigned long long*) r.peer_in[c] + (tag & 1) * set_sz;
        const int sl = slot_of(g, c);
        put(word(in_c, sl, i), mine(c, i));
        if (i == 0) {
            put(word(in_c, sl, HD), mine(c, HD));
            put(word(in_c, sl, HD + 1), mine(c, HD + 1));
        }
    }
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * set_sz;
    float m = 0.f, z = 0.f, a = 0.f;
    for (int src = 0; src < NCARD; ++src) {   // merge in card order: the same on whichever card owns the chunk
        float m2, z2, a2;
        if (src == g) m2 = mine(g, HD), z2 = mine(g, HD + 1), a2 = mine(g, i);
        else {
            const int sl = slot_of(src, g);
            m2 = take(word(in, sl, HD)), z2 = take(word(in, sl, HD + 1)), a2 = take(word(in, sl, i));
        }
        if (src == 0) m = m2, z = z2, a = a2;
        else att_merge(m, z, a, m2, z2, a2);
    }
    const int hg = g * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

__global__ void __launch_bounds__(HD) k_attn_combine(const float* qg, const float* acc_in, const AttPart* mz_in, float* out,
                                                     int nq) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * nq + h) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    out[((size_t) t * nq + h) * HD + i] = acc / z * sigm(qg[((size_t) t * nq + h) * 2 * HD + HD + i]);
}

#include "attn_prompt.cuh"
#include "attn_prompt_i8.cuh"
namespace {
// row t (block y) of the window, if its position's block is this card's: both KV heads to the local index
__global__ void k_kv_append(const float* k, const float* v, __half* kc, __half* vc, KvPages g, int card, const int* pos0p) {
    const int t = blockIdx.y, p = *pos0p + t, j = p / 4;
    if (kv_card(j) != card) return;
    const int r = kv_local_block(j) * 4 + p % 4;
    if (g.q8) {
        // a warp's 32 elements are one group: d = max |x| / 127, q = round(x / d) (llama.cpp's q8_0)
        static_assert(KV8_GROUP == 32, "a group per warp");
        int8_t *kq = reinterpret_cast<int8_t*>(kc), *vq = reinterpret_cast<int8_t*>(vc);
        const size_t at = kvq_row(g, r), sc = kvq_scale(g, r);
        for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
            const float x[2] = {k[(size_t) t * NKVH * HD + e], v[(size_t) t * NKVH * HD + e]};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const float d = wmax(fabsf(x[w])) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                (w ? vq : kq)[at + e] = (int8_t) roundf(x[w] * id);
                if ((e & 31) == 0) (w ? vc : kc)[sc + e / KV8_GROUP] = __float2half_rn(d);
            }
        }
        return;
    }
    const size_t at = kvp_row(g, r);
    for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
        kc[at + e] = __float2half_rn(k[(size_t) t * NKVH * HD + e]);
        vc[at + e] = __float2half_rn(v[(size_t) t * NKVH * HD + e]);
    }
}

// k_attn_prep and k_kv_append in one launch: block (h, row t), HD threads; h < NQH: q head h normed and rotated; then
// the NKVH k heads, normed, rotated and appended; then the NKVH v heads, appended (a row whose position is another
// card's appends nothing). The same values as the two kernels
__global__ void __launch_bounds__(HD) k_attn_prep_append(float* qg, float* k, const float* v, const float* qn, const float* kn, __half* kc,
                                                         __half* vc, KvPages g, int card, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x, p = *pos0p + t, j = p / 4;
    __shared__ float sh[32];
    if (h < NQH) {
        norm_rope(qg + ((size_t) t * NQH + h) * 2 * HD, qn, p, eps, base, sh);
        return;
    }
    const bool is_k = h < NQH + NKVH;
    const int kh = h - NQH - (is_k ? 0 : NKVH), e = kh * HD + i;
    float x;
    if (is_k) {
        float* kr = k + ((size_t) t * NKVH + kh) * HD;
        norm_rope(kr, kn, p, eps, base, sh);
        __syncthreads();
        x = kr[i];
    } else {
        x = v[(size_t) t * NKVH * HD + e];
    }
    if (kv_card(j) != card) return;
    const int r = kv_local_block(j) * 4 + p % 4;
    __half* cache = is_k ? kc : vc;
    if (g.q8) {
        static_assert(KV8_GROUP == 32 && HD % 32 == 0, "a group per warp");
        const float d = wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row(g, r) + e] = (int8_t) roundf(x * id);
        if ((e & 31) == 0) cache[kvq_scale(g, r) + e / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row(g, r) + e] = __float2half_rn(x);
}
}  // namespace
}  // namespace

void attn_prep(float* qg, float* k, const float* q_norm, const float* k_norm, int nq, int nkv, const int* pos0, int T, float eps,
               Rope base, void* st) {
    k_attn_prep<<<dim3(nq + nkv, T), HD, 0, (cudaStream_t) st>>>(qg, k, q_norm, k_norm, nq, nkv, pos0, eps, base);
    ck_launch("attn_prep");
}
int qsa_maxsel() { return QSA_MAXSEL; }
// the raw-key ring holds a prompt chunk and the block before it (positions mod its rows): twice the chunk, 2048 at least
namespace {
int qsa_ring = 2048;
}
int qsa_ring_rows() { return qsa_ring; }
void set_prompt_rows(int rows) { qsa_ring = std::max(2048, 2 * rows); }

void qsa_index(const float* y, const float* qn, const float* kn, uint16_t* ring, uint16_t* pooled, const KvPages& g, float* q, const int* pos0, int T,
               float eps, Rope base, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (T + QSA_POOL - 1 > qsa_ring) throw std::runtime_error("qsa_index: more rows than the raw-key ring holds");
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    k_idx_prep<<<dim3(T, QSA_HEADS + 1), QSA_DIM, 0, s>>>(y, qn, r, qsa_ring, q, pos0, eps, base);
    k_idx_pool<<<T, QSA_DIM, 0, s>>>(r, qsa_ring, kn, pl, g, pos0, eps, base);
    ck_launch("qsa_index");
}

// the select, split over the card's SMs when the caller gave the kernel its scratch: G blocks per row
// (G * T stays within one block per SM), histograms summed in global memory. FNX_QSA_SELPAR_OFF=1
// screens the original one-block-per-row path.
static void qsa_sel(const float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, const LaneRows& lr,
                    int T, int card, unsigned* sel_scratch, unsigned* err, cudaStream_t s) {
    static const bool sel_off = env_flag("FNX_QSA_SELPAR_OFF");
    static const int sms = [] {
        int d = 0, n = 0;
        if (cudaGetDevice(&d) == cudaSuccess) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
        return n > 0 ? n : 68;
    }();
    const int G = (sel_scratch && err && !sel_off) ? std::max(1, std::min(16, sms / T)) : 0;   // G=16 beats 32/64: past that the barrier costs outweigh the split
    if (G > 1)
        k_idx_select_par<<<dim3(G, T), QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, lr, sel_scratch, err, G);
    else
        k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, lr);
}

size_t qsa_sel_scratch_words() { return (size_t) MAXT * QSP_SCRATCH; }

void qsa_select(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T,
                int card, void* st, unsigned* sel_scratch, unsigned* err) {
    cudaStream_t s = (cudaStream_t) st;
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    k_idx_score_tc<<<dim3((max_pools + QSC_KEYS - 1) / QSC_KEYS, (T + QSC_ROWS - 1) / QSC_ROWS), 256, 0, s>>>(q, pl, g, scores, max_pools,
                                                                                                         pos0, T);
    qsa_sel(scores, cells, n_cells, max_pools, pos0, LaneRows{}, T, card, sel_scratch, err, s);
    ck_launch("qsa_select");
}

void qsa_select_lanes(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools,
                      const LaneRows& lr, int T, int card, void* st, unsigned* sel_scratch, unsigned* err) {
    cudaStream_t s = (cudaStream_t) st;
    if (!lr.pos || !lr.pt) throw std::runtime_error("qsa_select_lanes: no lane rows");
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) T * sizeof(int), s);   // checked by ck_launch below
        ck_launch("qsa_select_lanes");
        return;
    }
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    k_idx_score<<<dim3((max_pools + 255) / 256, T), 256, 0, s>>>(q, pl, g, scores, max_pools, nullptr, lr);
    qsa_sel(scores, cells, n_cells, max_pools, nullptr, lr, T, card, sel_scratch, err, s);
    ck_launch("qsa_select_lanes");
}
int qsa_rows() { return QSA_ROWS; }

void qsa_proj(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int grid = (QSA_ROWS + 7) / 8;
#define FNX_QP(t) k_idx_proj<t><<<grid, 256, 0, s>>>(wq, wk, x, y)
    switch (T) {
        case 1: FNX_QP(1); break;
        case 2: FNX_QP(2); break;
        case 3: FNX_QP(3); break;
        case 4: FNX_QP(4); break;
        case 5: FNX_QP(5); break;
        case 6: FNX_QP(6); break;
        case 7: FNX_QP(7); break;
        case 8: FNX_QP(8); break;
        case 9: FNX_QP(9); break;
        case 10: FNX_QP(10); break;
        case 11: FNX_QP(11); break;
        case 12: FNX_QP(12); break;
        case 13: FNX_QP(13); break;
        case 14: FNX_QP(14); break;
        case 15: FNX_QP(15); break;
        case 16: FNX_QP(16); break;
        default: throw std::runtime_error("qsa: T out of range");
    }
#undef FNX_QP
    ck_launch("qsa proj");
}

void qsa(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const float* kn, uint16_t* ring,
         uint16_t* pooled, const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T, float eps,
         Rope base, int card, void* st, unsigned* sel_scratch, unsigned* err) {
    cudaStream_t s = (cudaStream_t) st;
    if (wq) qsa_proj(wq, wk, x, y, T, st);
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    if (T + QSA_POOL > qsa_ring) throw std::runtime_error("qsa: the ring is shorter than a window and a block");
    k_idx_prep_pool<<<dim3(T, QSA_HEADS + 2), QSA_DIM, 0, s>>>(y, qn, kn, r, qsa_ring, q, pl, g, pos0, eps, base);
    // FNX_QSA_DENSE=1 (for comparisons): no selection, every row attends every position
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) T * sizeof(int), s);   // checked by ck_launch below
        ck_launch("qsa");
        return;
    }
    k_idx_score<<<dim3((max_pools + 255) / 256, T), 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, LaneRows{});
    qsa_sel(scores, cells, n_cells, max_pools, pos0, LaneRows{}, T, card, sel_scratch, err, s);
    ck_launch("qsa");
}

size_t attn_scratch_floats(int) { return (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2) + (size_t) ATT_ROWS * NQH * (HD + 2); }
size_t att_ring_words() { return (size_t) 2 * (NCARD - 1) * ATT_ROWS * ATT_OWN * (HD + 2); }
int attn_rows() { return ATT_ROWS; }
int kv_rows_per_card(int n_ctx) { return (n_ctx / 4 + NCARD - 1) / NCARD * 4 + 4; }

void attn(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out, const AttRing& ar, const unsigned* tag,
          int call, const int* pos0, int T, float* scratch, void* st, const int* cells, const int* n_cells) {
    ring_call_check(call, "attn");
    float* acc = scratch;
    if (T > ATT_ROWS) throw std::runtime_error("attn: more rows than its buffers hold");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    const __half* kc = reinterpret_cast<const __half*>(kc16);
    const __half* vc = reinterpret_cast<const __half*>(vc16);
    cudaStream_t s = (cudaStream_t) st;
    k_attn_part<<<dim3(ATT_SPLITS, T, NKVH), HD, 0, s>>>(qg, kc, vc, g, acc, mz, NQH, 0, NKVH, 0, pos0, cells, n_cells, ar.card, LaneRows{});
    k_attn_local<<<dim3(NQH, T), HD, 0, s>>>(acc, mz, part);
    if (ar.onehop) k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn");
}

void attn_part_lanes(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, const LaneRows& lr, int T,
                     float* scratch, void* st, const int* cells, const int* n_cells, int card) {
    if (T > ATT_ROWS) throw std::runtime_error("attn: more rows than its buffers hold");
    if (!lr.pos || !lr.pt) throw std::runtime_error("attn_part_lanes: no lane rows");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    k_attn_part<<<dim3(ATT_SPLITS, T, NKVH), HD, 0, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc16),
                                                                       reinterpret_cast<const __half*>(vc16), g, scratch, mz, NQH, 0,
                                                                       NKVH, 0, nullptr, cells, n_cells, card, lr);
    ck_launch("attn lanes");
}

void attn_finish(const float* qg, float* out, const AttRing& ar, const unsigned* tag, int call, int T, float* scratch, void* st) {
    ring_call_check(call, "attn_finish");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    cudaStream_t s = (cudaStream_t) st;
    k_attn_local<<<dim3(NQH, T), HD, 0, s>>>(scratch, mz, part);
    if (ar.onehop) k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn finish");
}

size_t attn_prompt_block_floats(int C) { return (size_t) C * ATT_OWN * AP_W; }

void attn_prompt(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                 const int* n_cells, int card, int C, int r0, int T, float* part, void* st) {
    if (T == 0) return;   // an empty half of a one-row chunk
#if !FNX_HIP && FNX_ARCH >= 80
    // FNX_PFX_ATTN_I8: the INT8 tensor-core kernel (attn_prompt_i8.cuh) on int8 K/V pages, on by default on NVIDIA sm_80+ for the IQ3_S-type files and off for the others (UD-Q4_K_XL lost agent-A8 and A10 with it); FNX_PFX_ATTN_I8=0/1 overrides; HIP keeps the f16 kernel
    static const int i8_env = (int) env_int("FNX_PFX_ATTN_I8", -1);
    const bool i8 = i8_env >= 0 ? i8_env != 0 : attn_i8_default();
    if (i8 && g.q8) {
        static bool attr[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attr[dev]) {
            cudaFuncSetAttribute(k_pf_attn_i8, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // three blocks an SM
            cudaGetLastError();
            attr[dev] = true;
        }
        k_pf_attn_i8<<<dim3(T, NKVH), AI_THREADS, sizeof(AiSmem), (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0,
                                                                                       cells, n_cells, card, C, r0, part);
        ck_launch("attn_prompt (int8)");
        return;
    }
#endif
    k_pf_attn<<<dim3(T, NKVH), AP_THREADS, AP_SMEM, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc),
                                                                         reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells,
                                                                         card, C, r0, part);
    ck_launch("attn_prompt");
}

void attn_prompt_merge(const float* own, const float* recv, const float* qg, float* out, int C, int card, void* st) {
    k_pf_attn_merge<<<dim3(C, ATT_OWN), HD, 0, (cudaStream_t) st>>>(own, recv, qg, out, C, card);
    ck_launch("attn_prompt_merge");
}
// int8 K/V is prod's and the default; FNX_KV8=0: f16
bool kv_q8() {
    return stat::KV8 != 0;   // static (src/static_params.hpp): --kv int8 from the launch config
}
void kv_append(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const KvPages& g, int card, int T, const int* pos0, void* st) {
    k_kv_append<<<dim3(1, T), 256, 0, (cudaStream_t) st>>>(k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card,
                                                           pos0);
    ck_launch("kv_append");
}
void attn_prep_append(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                      const KvPages& g, int card, int T, const int* pos0, float eps, Rope base, void* st) {
    k_attn_prep_append<<<dim3(NQH + 2 * NKVH, T), HD, 0, (cudaStream_t) st>>>(qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc),
                                                                          reinterpret_cast<__half*>(vc), g, card, pos0, eps, base);
    ck_launch("attn_prep_append");
}

}  // namespace fnx
