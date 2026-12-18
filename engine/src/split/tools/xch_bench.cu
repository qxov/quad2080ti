// xch_bench: the four-card reduction schedules the split engine could run, measured on this box. Standalone: no model,
// no server, no port, synthetic payloads; the mailboxes are sized and wired the way engine.cu wires them.
//
// The shapes, looked up rather than guessed:
//   N      = 2560 words a row      src/static_params.hpp:169  (MODEL_N)
//   MAXT   = 16 rows a window      src/model.hpp:43
//   pf_c_  = 4096 prompt rows      src/engine.hpp:504, pinned as stat::PF_ROWS in src/static_params.hpp:70
//   DF2    = 8 rows x 2560         src/df2_bridge.hpp:17 (kRows), :20 (kNEmbd)  -> 8 rows x 2560 f32 = 81920 B = 80 KiB
// The sizes here are 8 x 2560 (one DF2 activation tile), 16 x 2560 (MAXT x N, a whole window), 64 x 2560 (four
// windows), 512 x 2560 (a quarter of the pf_c_ pass ring) and 4096 x 2560 (the whole pf_c_ pass ring, refused by
// --budget unless there is room: prod runs that one through k_ring_big's chunk path, kring.cu:415).
//
// The payload word is the ring's own LL word: the value in the low 32 bits, `tag << 32` above it, stored volatile
// behind a system fence (k_ring's rput at src/kernels/kring.cu:87, chain_publish at src/kernels/kchain.cuh:47-52).
// Every spin is BOUNDED by CHAIN_SPIN_CYCLES = 1500000 (src/kernels/kchain.cuh:26, ~1 ms at 1.5 GHz) and a take that
// never arrived sets err bit 32 (the chain's own bit, src/kernels.hpp:377 ChainMb::err) instead of hanging. Bit 64 is
// this bench only: a finished word that does not match the expected sum. Tags come from one counter for the whole run
// and never repeat, so a stale word of an earlier schedule can never pass as this round's.
//
// What prod does today (the baseline measured against):
//   src/engine.cu:386       ring.in is page-locked host memory (hxalloc, engine_parts.hpp:87) unless P2P into it works
//   src/engine.cu:609,613   ring.next_in = card (c+1)%NCARD's in; ring.peer_in[d] = card d's in
//   src/engine.cu:618       the one-hop all-to-all kernels are armed only when fullmesh_, so on this box they are off
//   src/engine.cu:175-181   bfly_ok wants both partner links (np, pp) peer-reachable in BOTH directions
//   src/kernels/kring.cu:139/205/233/267  k_ring (the 3-hop ring), k_ring_a2a (read the mailboxes), k_ring_a2a_push
//                           (store into the peers' device memory), k_ring_bfl (two-hop butterfly)
// The claim under test: a STAR through page-locked system memory beats the 3-hop ring, and P2P pairwise-parallel
// reduction is implementable here. Nothing has been measured on this box, so all of it is measured here.
//
// Schedules (one exchange = every card finishes with the sum of all NCARD partials of every one of the T*N words):
//   S1 ring3-host   3 hops around c -> (c+1)%NCARD over page-locked host mailboxes, the engine's own k_ring shape
//                   (reduce the columns chunk c, then carry the finished chunks around so every card has all of them)
//   S2 star-host    each card writes its words into its slot of ONE shared pinned region, then reads the other NCARD-1
//                   slots and sums them: 1 hop
//   S3 star-fold    as S2, but the card whose block published last (a system-scope atomic decides, per round) folds
//                   the NCARD partials into a result slot; the other cards only read that result: 1 hop + 1 broadcast
//   S4 a2a-p2p      each card stores its words straight into the other cards' DEVICE inboxes (k_ring_a2a_push's
//                   shape) and reads its own inbox. Compiled unconditionally; the host picks the pointer per directed
//                   pair from cudaDeviceCanAccessPeer, so a pair with no edge falls back to a pinned slot and the run
//                   says which pairs did that instead of assuming 0>1>2>3>0
//   S5 ring3-p2p    S1's ring with the mailboxes in the reader's own device memory (pxalloc's shape), per link
//   S6 copy-ring / copy-star / copy-fold
//                   S1, S2 and S3 again with cudaMemcpy(2D)Async instead of kernel stores: the copy engines move the
//                   raw payload (4 bytes a word, no tag), so there is nothing to spin on and the phases are ordered by
//                   a host-side stream sync between them. It measures the transport per hop, NOT a wait-free schedule.
//
// Measurements per schedule x size: the median and 95th percentile of the GPU round (the max over the four cards of a
// cudaEvent pair around the exchange), the spin cycles actually burned (a counter per card, read back from a separate
// pass, because counting them perturbs the timing), the fraction of iterations that set err bit 32 (or 64), and the
// aggregate wire bytes/s. Plus the peer matrix from cudaDeviceCanAccessPeer and probe_peer_stores-style timed stores
// between every ordered pair (src/peer_probe.hpp:26-33), so the edge latencies are measured, not assumed.
//
// build (dickpic, WT-OVERLAP/engine/src/split) - the flags are tools/embed_bench.cu:27-30 verbatim, plus -Wall and
// -Xptxas -v for the register/spill report:
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 -DFNX_KPART=6 -Xcompiler -Wall -Xptxas -v tools/xch_bench.cu -o /tmp/opencode/sfnx_xch/xch_bench -lcudart
// run (the bench lock is not optional, and never while a measurement window owns the cards):
//   flock /tmp/gpu_bench.lock timeout 900 /tmp/opencode/sfnx_xch/xch_bench
//   flock /tmp/gpu_bench.lock timeout 120 /tmp/opencode/sfnx_xch/xch_bench --sched=S2,S3 --size=8,16 --iters=400
// No cp.async and no int8 ldmatrix anywhere: this box is sm_75 and ptxas rejects cp.async.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifndef FNX_NCARD
#define FNX_NCARD 4
#endif

namespace xb {

constexpr int NCARD = FNX_NCARD;                        // the split engine's card count (-DFNX_NCARD)
constexpr int N = 2560;                                 // src/static_params.hpp:169  MODEL_N
constexpr int MAXT = 16;                                // src/model.hpp:43           rows a window
constexpr int PF_ROWS = 4096;                           // src/static_params.hpp:70   engine.cu:93 pf_c_
constexpr int DF2_ROWS = 8;                             // src/df2_bridge.hpp:17      kRows (kNEmbd = 2560, :20)
constexpr int RSTEPS = NCARD - 1;                       // src/kernels/kring.cu:72    the ring's hops
constexpr long long CHAIN_SPIN_CYCLES = 1500000LL;      // src/kernels/kchain.cuh:26  the bounded spin
constexpr long long kRingSpinCycles = 4000000000LL;     // src/kernels/kring.cu:99     rtake's own bound
constexpr unsigned kTagMax = (1u << 28) - 1u;           // ring_call_check's discipline, kernels.hpp:386-394
constexpr unsigned ERR_NOARRIVE = 32u;                  // src/kernels.hpp:377        a take that never came
constexpr unsigned ERR_VERIFY = 64u;                    // this bench: a wrong finished word
constexpr size_t PEER_PROBE_BYTES = 512u << 10;         // src/peer_probe.hpp:26
constexpr double PEER_SLOW_GBS = 1.0;                   // src/peer_probe.hpp:27
constexpr unsigned kAddend = 0x00100000u;               // card c's partial is (c+1) * kAddend + a per-element stamp

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); std::exit(2); } } while (0)

using clk = std::chrono::steady_clock;
double ms_since(const clk::time_point& t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

// ------------------------------------------------------------------ the exchange's words
// The engine publishes with a system fence between the payload and the word that carries the tag (chain_publish,
// kchain.cuh:47-52) and reads with a bounded spin that ORs an error bit when the tag never shows up (rtake,
// kring.cu:98; chain_take, kchain.cuh:57-67). SPIN adds the cycles actually waited to a counter; FENCE=0 leaves the
// fence out, which is what k_ring_a2a does (kring.cu:218: a tagged word needs no separate flag), so the cost of
// publishing the way the chain does is itself measurable.
__device__ __forceinline__ void xput(unsigned long long* p, unsigned val, unsigned tag, bool fence) {
    if (fence) __threadfence_system();
    *reinterpret_cast<volatile unsigned long long*>(p) = (unsigned long long) val | ((unsigned long long) tag << 32);
}

// The whole tagged word; 0 and ERR_NOARRIVE when the tag never showed up inside the round's spin bound. The bound is a
// run-time argument: the chain's merge waits 1.5e6 cycles (kchain.cuh:26) because it sits inside a graph the next round
// cannot start until, the ring itself waits 4e9 (rtake, kring.cu:99). With prod serving on the same cards a 1.5 ms
// bound turns a cold or descheduled round into a "never came", so the correctness pass uses the ring's patience.
// tout counts the takes that hit the bound: an error bit is sticky and says nothing about a rate, this says exactly how
// many words did not arrive.
__device__ __forceinline__ unsigned long long xtake(const unsigned long long* p, unsigned tag, unsigned* err,
                                                    unsigned long long& spin, bool count, long long bound,
                                                    unsigned long long* tout) {
    const long long t0 = clock64();
    unsigned long long w = 0;
    for (;;) {
        w = *reinterpret_cast<const volatile unsigned long long*>(p);
        if ((unsigned) (w >> 32) == tag) break;
        if (clock64() - t0 > bound) { atomicOr(err, ERR_NOARRIVE); if (tout) atomicAdd(tout, 1ull); w = 0; break; }
    }
    if (count) spin += (unsigned long long) (clock64() - t0);
    __threadfence_system();       // as rtake / chain_take do before using the payload
    return w;
}

// S3's "who folded" flag: tag in the high bits, the folding card's id + 1 in the low 3. Returns 0 when the flag never
// carried this round's tag (bounded, err bit 32), the chain's "a partner never published" case. The poll backs off:
// every block of every card reads this one pinned word, and a tight PCIe loop is what made the first run's S3 lines
// burn tens of seconds of spin rather than measure a fold.
__device__ __forceinline__ unsigned long long xwait_who(const unsigned long long* p, unsigned tag, unsigned* err,
                                                        unsigned long long& spin, bool count, long long bound,
                                                        unsigned long long* tout) {
    const long long t0 = clock64();
    for (;;) {
        const unsigned long long w = *reinterpret_cast<const volatile unsigned long long*>(p);
        if ((unsigned) (w >> 3) == tag) return w;
        if (clock64() - t0 > bound) { atomicOr(err, ERR_NOARRIVE); if (tout) atomicAdd(tout, 1ull); return 0ull; }
        __nanosleep(128u);
    }
}


// one card's view of one exchange: which buffers it writes and which it reads, exactly as engine.cu:609-614 wires
// next_in / peer_in / peer_pk, but per schedule and with the host-or-device choice already made per link
struct XBox {
    int card = 0;
    size_t TN = 0;                       // T * N words
    const unsigned* x = nullptr;         // this card's partial (device)
    unsigned* out = nullptr;             // the finished sum (device)
    unsigned long long* in = nullptr;    // ring: my receive slots [2 sets][RSTEPS][TN]
    unsigned long long* next_in = nullptr;
    unsigned long long* ag = nullptr;    // ring: my finished-chunk slot [2 sets][TN]
    unsigned long long* next_ag = nullptr;
    unsigned long long* pub = nullptr;   // star: the shared region [2 sets][NCARD][TN], my slot is [set][card]
    unsigned long long* dst[NCARD] = {}; // a2a: where my words for card d live (its device inbox, or the pinned fall-back)
    const unsigned long long* src[NCARD] = {};   // where card s's words for me live
    unsigned long long* res = nullptr;   // fold: the result slot [2 sets][TN]
    unsigned long long* arrive = nullptr;  // fold: [2] cards whose writes all landed, one increment per card
    unsigned long long* blk = nullptr;     // fold: [2][NCARD] blocks of this card that finished writing
    unsigned long long* who = nullptr;     // fold: [2] the folding card, tagged (0 or an older tag means not yet)
    unsigned* err = nullptr;             // bit 32: a take never came; bit 64: set by k_check
    unsigned long long* spin = nullptr;  // the cycles this kernel waited, when counting (a SUM over its threads)
    unsigned long long* tout = nullptr;  // the takes that hit the spin bound (one counter per card)
    long long spin_bound = CHAIN_SPIN_CYCLES;   // this round's bound: kchain.cuh:26 or kring.cu:99's 4e9
};

// the cycles this kernel waited, per card, when the run asked for them (counting them costs a few cycles a take, so
// the timing pass runs with count = 0 and a separate short pass turns the counting on)
__device__ __forceinline__ void spin_report(const XBox& b, unsigned long long sp, int count) {
    if (!count) return;
    __shared__ unsigned long long bsp;
    if (threadIdx.x == 0) bsp = 0;
    __syncthreads();
    if (sp != 0) atomicAdd(&bsp, sp);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(b.spin, bsp);
}

// ------------------------------------------------------------------ the exchange kernels
// S1 / S5: the engine's ring (k_ring, kring.cu:139) with u32 payload words. Column chunks as kring.cu:126-127
// (clo/chi), the same three reduce steps and the same carry of the finished chunks, so every card really ends up with
// every sum, which is what a window sum needs and what makes S1 comparable with S2.
__global__ void k_xring(XBox b, unsigned tag, int count, int fence) {
    const int g = b.card;
    const size_t in_set = (size_t) RSTEPS * b.TN, ag_set = b.TN;
    unsigned long long* in = b.in + (size_t) (tag & 1u) * in_set;
    unsigned long long* nin = b.next_in + (size_t) (tag & 1u) * in_set;
    unsigned long long* ag = b.ag + (size_t) (tag & 1u) * ag_set;
    unsigned long long* nag = b.next_ag + (size_t) (tag & 1u) * ag_set;
    const size_t n = (size_t) gridDim.x * blockDim.x;
    const int rows = (int) (b.TN / (size_t) N);
    unsigned long long sp = 0;
    auto xi_of = [](size_t e, int c) {
        const size_t lo = (size_t) c * N / NCARD, len = (size_t) (c + 1) * N / NCARD - lo;
        return (e / len) * (size_t) N + lo + (e % len);
    };
    auto cnt_of = [rows](int c) { return (size_t) rows * ((size_t) (c + 1) * N / NCARD - (size_t) c * N / NCARD); };
    {   // step 0: my part of my own chunk to the next card
        const int c = g;
        const size_t cnt = cnt_of(c);
        for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n) {
            const size_t xi = xi_of(e, c);
            xput(nin + xi, b.x[xi], tag, fence != 0);
        }
    }
    for (int s = 1; s < RSTEPS; ++s) {   // step s: chunk c-s arrived with s parts; add mine, on to the next card
        const int c = (g + NCARD - s) % NCARD;
        const size_t cnt = cnt_of(c);
        unsigned long long* from = in + (size_t) (s - 1) * b.TN;
        unsigned long long* to = nin + (size_t) s * b.TN;
        for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n) {
            const size_t xi = xi_of(e, c);
            const unsigned got = (unsigned) xtake(from + xi, tag, b.err, sp, count != 0, b.spin_bound, b.tout);
            xput(to + xi, got + b.x[xi], tag, fence != 0);
        }
    }
    {   // the finished chunk: keep it and send it on (kring.cu:172-176)
        const int c = (g + 1) % NCARD;
        const size_t cnt = cnt_of(c);
        const unsigned long long* from = in + (size_t) (RSTEPS - 1) * b.TN;
        for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n) {
            const size_t xi = xi_of(e, c);
            const unsigned v = (unsigned) xtake(from + xi, tag, b.err, sp, count != 0, b.spin_bound, b.tout) + b.x[xi];
            xput(ag + xi, v, tag, fence != 0);
            xput(nag + xi, v, tag, fence != 0);
        }
    }
    for (int f = 1; f < RSTEPS; ++f) {   // a finished chunk arrived from the previous card: forward it (kring.cu:185)
        const int c = (g + NCARD - f + 1) % NCARD;
        const size_t cnt = cnt_of(c);
        for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n) {
            const size_t xi = xi_of(e, c);
            xput(nag + xi, (unsigned) xtake(ag + xi, tag, b.err, sp, count != 0, b.spin_bound, b.tout), tag, fence != 0);
        }
    }
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < b.TN; e += n)   // every chunk is here now
        b.out[e] = (unsigned) xtake(ag + e, tag, b.err, sp, count != 0, b.spin_bound, b.tout);
    spin_report(b, sp, count);
}

// S2: the star over one shared pinned region (k_ring_a2a's read-the-mailboxes shape, kring.cu:205): publish my slot,
// then read the other cards' slots and add all NCARD values in card order. One hop instead of NCARD - 1.
__global__ void k_xstar(XBox b, unsigned tag, int count, int fence) {
    const int g = b.card;
    const size_t setoff = (size_t) (tag & 1u) * (size_t) NCARD * b.TN;
    unsigned long long* mine = b.pub + setoff + (size_t) g * b.TN;
    const size_t n = (size_t) gridDim.x * blockDim.x;
    unsigned long long sp = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < b.TN; e += n) {
        const unsigned v = b.x[e];
        xput(mine + e, v, tag, fence != 0);
        unsigned sum = v;
#pragma unroll
        for (int s = 0; s < NCARD; ++s)
            if (s != g)
                sum += (unsigned) xtake(b.src[s] + setoff + (size_t) s * b.TN + e, tag, b.err, sp, count != 0, b.spin_bound, b.tout);
        b.out[e] = sum;
    }
    spin_report(b, sp, count);
}

// S3: the star where only ONE card folds the partials. Publishing my slot is S2's; then this card's last block
// announces the card (a system-scope atomic on a pinned arrival counter, so a card is counted only once every one of
// its blocks has published), and the card whose announcement was the NCARD-th folds the partials into the result slot
// while the others only read that slot. The folding card is decided per round, not fixed. who[set] carries the tag
// with the folding card's id in its low 3 bits, so nothing has to be cleared first and an older round's answer can
// never be read as this round's. Every payload word carries its own tag, so a reader only ever adds words that really
// arrived: a wrong fold choice could only cost a spin, never a wrong sum.
__global__ void k_xfold(XBox b, unsigned tag, int count, int fence) {
    const int g = b.card;
    const size_t set = tag & 1u;
    const size_t setoff = set * (size_t) NCARD * b.TN;
    unsigned long long* mine = b.pub + setoff + (size_t) g * b.TN;
    const size_t n = (size_t) gridDim.x * blockDim.x;
    unsigned long long sp = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < b.TN; e += n)
        xput(mine + e, b.x[e], tag, fence != 0);
    if (threadIdx.x == 0) {   // this block's stores are behind this announcement (fence + the chain of barriers)
        __threadfence_system();
        const unsigned long long old = atomicAdd_system(&b.blk[set * (size_t) NCARD + g], 1ull);
        if (old + 1ull == (unsigned long long) gridDim.x) {   // the last block of this card has published
            *reinterpret_cast<volatile unsigned long long*>(&b.blk[set * (size_t) NCARD + g]) = 0ull;
            __threadfence_system();
            const unsigned long long a = atomicAdd_system(&b.arrive[set], 1ull);
            if (a + 1ull == (unsigned long long) NCARD) {     // the NCARD-th card: this block's card folds
                *reinterpret_cast<volatile unsigned long long*>(&b.arrive[set]) = 0ull;
                __threadfence_system();
                *reinterpret_cast<volatile unsigned long long*>(&b.who[set]) =
                    ((unsigned long long) tag << 3) | (unsigned long long) (g + 1);
            }
        }
    }
    unsigned long long w = 0;
    if (threadIdx.x == 0) w = xwait_who(&b.who[set], tag, b.err, sp, count != 0, b.spin_bound, b.tout);
    __shared__ unsigned fold;
    if (threadIdx.x == 0) fold = (w != 0ull && (unsigned) (w & 7ull) == (unsigned) (g + 1)) ? 1u : 0u;
    __syncthreads();
    unsigned long long* res = b.res + set * b.TN;
    if (fold) {   // single-owner add: read the NCARD slots, fold, publish the result once
        for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < b.TN; e += n) {
            unsigned sum = 0;
#pragma unroll
            for (int s = 0; s < NCARD; ++s)
                sum += (unsigned) xtake(b.pub + setoff + (size_t) s * b.TN + e, tag, b.err, sp, count != 0, b.spin_bound, b.tout);
            b.out[e] = sum;
            xput(res + e, sum, tag, fence != 0);
        }
    } else {      // the broadcast read
        for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < b.TN; e += n)
            b.out[e] = (unsigned) xtake(res + e, tag, b.err, sp, count != 0, b.spin_bound, b.tout);
    }
    spin_report(b, sp, count);
}

// S4: the one-hop all-to-all over P2P (k_ring_a2a_push, kring.cu:233): post my words into every other card's inbox and
// then read my own inbox. dst[d] / src[s] are device pointers only for pairs cudaDeviceCanAccessPeer said yes to; a
// pair without an edge gets the pinned fall-back, and the run says which pairs did that instead of assuming a mesh.
__global__ void k_xa2a(XBox b, unsigned tag, int count, int fence) {
    const int g = b.card;
    const size_t setoff = (size_t) (tag & 1u) * (size_t) NCARD * b.TN;
    const size_t n = (size_t) gridDim.x * blockDim.x;
    unsigned long long sp = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < b.TN; e += n) {
        const unsigned v = b.x[e];
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) xput(b.dst[d] + setoff + (size_t) g * b.TN + e, v, tag, fence != 0);
        unsigned sum = v;
#pragma unroll
        for (int s = 0; s < NCARD; ++s)
            if (s != g) sum += (unsigned) xtake(b.src[s] + setoff + (size_t) s * b.TN + e, tag, b.err, sp, count != 0, b.spin_bound, b.tout);
        b.out[e] = sum;
    }
    spin_report(b, sp, count);
}

// ------------------------------------------------------------------ the support kernels
// card c's partial of element e is (c + 1) * kAddend + stamp_of(e). The reference sum is therefore
// NCARD * (NCARD + 1) / 2 * kAddend + NCARD * stamp_of(e): FOUR stamps in a sum of four partials. The first run's
// check carried only ONE stamp, so every schedule - the ring, the star, the a2a, and the copy paths that never lost a
// single word - was reported [SUMS WRONG]. One stamp_of()/want_sum() now feeds both the fill and the check, so the two
// cannot drift again.
__device__ __forceinline__ unsigned stamp_of(size_t e) { return (unsigned) ((e * 2654435761ull) >> 40); }
__device__ __forceinline__ unsigned want_sum(size_t e) {
    return (unsigned) ((NCARD * (NCARD + 1)) / 2) * kAddend + (unsigned) NCARD * stamp_of(e);
}

__global__ void k_fill(unsigned* x, int card, size_t TN) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < TN; e += (size_t) gridDim.x * blockDim.x)
        x[e] = (unsigned) (card + 1) * kAddend + stamp_of(e);
}

// the finished sums, element by element, counted per card: how many words are right, how many are wrong, and the first
// wrong index with what it holds and what it should hold. A mismatch sets err bit 64.
struct ChkStat { unsigned ok; unsigned bad; unsigned first; unsigned got; unsigned want; };

__global__ void k_check(const unsigned* out, unsigned* err, ChkStat* st, size_t TN) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < TN; e += (size_t) gridDim.x * blockDim.x) {
        const unsigned got = out[e], want = want_sum(e);
        if (got == want) { if (st) atomicAdd(&st->ok, 1u); continue; }
        atomicOr(err, ERR_VERIFY);
        if (st) {
            atomicAdd(&st->bad, 1u);
            if (atomicMin(&st->first, (unsigned) e) > (unsigned) e) { st->got = got; st->want = want; }
        }
    }
}

// S6 only: fold what the copy engines brought into the card's accumulator over the chunk [lo, lo + len) of every row
// (the staging buffers are row-major packed copies of that chunk). assign != 0 replaces instead of adding, which is
// what the gather half of the ring needs: the word that arrives is already the whole sum.
__global__ void k_acc(unsigned* acc, const unsigned* s0, const unsigned* s1, const unsigned* s2, int nadd, int assign,
                      size_t cnt, size_t lo, size_t len) {
    const size_t n = (size_t) gridDim.x * blockDim.x;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n) {
        const size_t xi = (e / len) * (size_t) N + lo + (e % len);
        unsigned v = 0;
        if (nadd > 0) v += s0[e];
        if (nadd > 1) v += s1[e];
        if (nadd > 2) v += s2[e];
        acc[xi] = assign ? v : acc[xi] + v;
    }
}

// probe_peer_stores' shape (src/peer_probe.hpp:22-33): PEER_PROBE_BYTES of tagged words stored from one card into
// another, and the receiving card's own reads say when every one of them has landed.
__global__ void k_probe_wr(unsigned long long* dst, unsigned tag, size_t cnt, int fence) {
    const size_t n = (size_t) gridDim.x * blockDim.x;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n)
        xput(dst + e, (unsigned) e, tag, fence != 0);
}

__global__ void k_probe_rd(const unsigned long long* src, unsigned tag, size_t cnt, unsigned* err, long long bound) {
    const size_t n = (size_t) gridDim.x * blockDim.x;
    unsigned long long sp = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < cnt; e += n)
        xtake(src + e, tag, err, sp, false, bound, nullptr);
}

// ------------------------------------------------------------------ host side

// the ring's own grid rule (kring.cu:499): at most 40 blocks for a window, 240 for more rows
int grid_for(size_t words) {
    const long long by_elem = ((long long) words / NCARD + 255) / 256;
    const int cap = words > (size_t) MAXT * N ? 240 : 40;
    return (int) std::max<long long>(4, std::min<long long>(cap, by_elem));
}

enum SchedId { S1 = 0, S2, S3, S4, S5, S6R, S6S, S6F, NSCHED };
const char* kSchedName[NSCHED] = { "S1 ring3-host", "S2 star-host", "S3 star-fold", "S4 a2a-p2p",
                                   "S5 ring3-p2p", "S6a copy-ring", "S6b copy-star", "S6c copy-fold" };
const char* kSchedWhat[NSCHED] = {
    "3 hops around c -> (c+1)%4 over pinned mailboxes: prod's k_ring today",
    "write my slot of one pinned region, read the other 3, sum: 1 hop",
    "as S2, last publishing card folds into a result slot, others read it: 1 hop + 1 broadcast",
    "store into the other cards' device inboxes (k_ring_a2a_push), pinned fall-back per pair without an edge",
    "the same 3-hop ring with the mailboxes in device memory (pxalloc), per link",
    "S1 with cudaMemcpy2DAsync per hop + an add kernel; phases ordered by a host stream sync (transport only)",
    "S2 with 1 D2H + 3 H2D copies + one add kernel",
    "S3 with copies: one card folds the 4 slots, its result copied back out to the others",
};

struct Opts {
    int iters = 200;         // the timed iterations (>= 200 as asked)
    int warm = 24;           // untimed rounds first
    int spin_iters = 1;      // the separate pass that counts spin cycles
    long long budget_mib = 700;   // refuse a size whose mailboxes do not fit beside what is left on the card
    int fence = 1;           // publish behind __threadfence_system(), as chain_publish does
    bool probe = true;
    int probe_reps = 21;
    bool sched[NSCHED] = {};
    std::vector<int> sizes;
    bool check = false;          // correctness-first: one small shape, one round, per-card diagnostics
    long long spin_cycles = 0;   // 0 = the chain's 1.5e6 for timing, the ring's 4e9 for --check
    int copy_iters = -1;         // -1 = scale down for the big payloads (the copies move GiB a round)
    int max_seconds = 0;         // stop between shapes/schedules after this much wall time (0 = no limit)
};

Opts g_opt;   // the flags are read inside the launch helpers

// one card's buffers for one shape
struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    unsigned* x = nullptr;         // my partial (device)
    unsigned* out = nullptr;       // the finished sum (device)
    unsigned* acc = nullptr;       // S6 accumulator (device)
    unsigned* stg[3] = {};         // S6 staging (device)
    unsigned* err = nullptr;       // device
    unsigned long long* spin = nullptr;   // device [1]
    unsigned long long* tout = nullptr;   // device [1]: the takes that hit the spin bound
    ChkStat* chk = nullptr;               // device: this card's check tally
    unsigned long long* dv_ring = nullptr;   // S5: [2 sets][RSTEPS][TN]
    unsigned long long* dv_ag = nullptr;     // S5: [2 sets][TN]
    unsigned long long* dv_box = nullptr;    // S4: [2 sets][NCARD][TN]
};

struct Stats {
    bool ran = false;
    double med = 0, p95 = 0, best = 0, worst = 0;
    unsigned long long spin = 0, tout = 0;
    long long err_iters = 0, err_iters_total = 0, err_bits = 0;
    double wire_mib = 0, gbs = 0;
    bool sums_ok = false;
    int iters_used = 0;
    std::string path;
};

// the bytes that cross a link for one round of each schedule, u64 words (the copies move 4-byte payload words, their
// own line says so): the ring moves every card's payload over 3 reduce hops and the finished chunks over 2 carry
// waves; the star moves one write and NCARD - 1 reads a card; the fold moves one write, the folder's NCARD reads, one
// result write and NCARD - 1 result reads; a2a moves one write per (source, target) pair.
double wire_words(int sched, size_t TN) {
    switch (sched) {
        case S1: case S5: return 6.0 * (double) TN;                 // 4 cards x 1.5 TN (3 reduce + 3 carry stores)
        case S2: return 4.0 * (double) NCARD * TN;                  // 1 write + 3 reads, 4 cards
        case S3: return (double) (2 * NCARD + 4) * TN;              // writes + folder's reads + result + broadcast
        case S4: return (double) NCARD * (NCARD - 1) * TN;          // one store per directed pair, local reads free
        case S6R: return 6.0 * (double) TN * 0.5;                   // same hops, 4-byte words, no tag
        case S6S: return 4.0 * (double) NCARD * TN * 0.5;
        case S6F: return (double) (2 * NCARD + 4) * TN * 0.5;
        default: return 0;
    }
}

void sync_all(std::vector<Card>& cb) { for (Card& c : cb) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); } }

// The tag-parity sets, the arrival counters and the error/timeout counters, all cleared between rounds. The engine
// keeps its rings clean by tags that never repeat inside a window (kernels.hpp:386-394, ring_call_check) and clears
// them in clear_rings(); here the host clears them between rounds, which is race free because every round ends with
// all four streams synced. Without this a round that timed out left blk[] at gridDim and the NEXT round's first block
// believed itself to be the last publisher.
void zero_counters(std::vector<Card>& cb, unsigned long long* hx_arrive, unsigned long long* hx_blk,
                   unsigned long long* hx_who, bool spin_too) {
    if (hx_arrive) std::memset(hx_arrive, 0, 2 * sizeof(unsigned long long));
    if (hx_blk) std::memset(hx_blk, 0, 2 * (size_t) NCARD * sizeof(unsigned long long));
    if (hx_who) std::memset(hx_who, 0, 2 * sizeof(unsigned long long));
    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        CK(cudaMemset(c.err, 0, sizeof(unsigned)));
        CK(cudaMemset(c.tout, 0, sizeof(unsigned long long)));
        if (spin_too) CK(cudaMemset(c.spin, 0, sizeof(unsigned long long)));
    }
}

void launch_kernels(int sched, const std::vector<Card>& cb, const std::vector<XBox>& bx, unsigned tag, int count);

// one round of a kernel schedule with the counters cleared first, then all four cards waited for: this is what makes
// the per-round error and timeout counts mean what they say
void run_round(int sc, std::vector<Card>& cb, std::vector<XBox>& bx, unsigned tag,
               unsigned long long* hx_arrive, unsigned long long* hx_blk, unsigned long long* hx_who) {
    zero_counters(cb, hx_arrive, hx_blk, hx_who, false);
    launch_kernels(sc, cb, bx, tag, 0);
    sync_all(cb);
}

// ------------------------------------------------------------------ the links, measured not assumed
// cudaDeviceCanAccessPeer for every ordered pair, then probe_peer_stores' measurement (peer_probe.hpp:22-33):
// PEER_PROBE_BYTES of tagged words stored into the peer by a kernel, timed until the receiving card's own reads saw
// every one of them. The engine refuses to start when a probe's words do not all arrive; here they are counted and
// said, because the point of this file is to find out what the links do.
struct EdgeProbe { bool can = false; bool on = false; double us = -1; double gbs = 0; long long lost = 0; };
EdgeProbe g_edge[NCARD][NCARD];

// grid, blocks of 256 threads, sized to the probe's word count
constexpr int kProbeGrid = 128;

void map_peers() {
    EdgeProbe (&ep)[NCARD][NCARD] = g_edge;
    std::printf("\npeer matrix (cudaDeviceCanAccessPeer, then rank = cudaDevP2PAttrPerformanceRank):\n");
    std::printf("        ");
    for (int j = 0; j < NCARD; ++j) std::printf("   dev%-2d ", j);
    std::printf("\n");
    for (int i = 0; i < NCARD; ++i) {
        CK(cudaSetDevice(i));
        std::printf("dev%-3d ", i);
        for (int j = 0; j < NCARD; ++j) {
            if (i == j) { std::printf("   self  "); continue; }
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, i, j));
            ep[i][j].can = can != 0;
            int rank = -1;
            cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, i, j);
            std::printf("  %c/%-3d ", ep[i][j].can ? 'y' : 'n', rank);
        }
        std::printf("\n");
    }
    for (int i = 0; i < NCARD; ++i) {
        CK(cudaSetDevice(i));
        for (int j = 0; j < NCARD; ++j) {
            if (i == j || !ep[i][j].can) continue;
            const cudaError_t pe = cudaDeviceEnablePeerAccess(j, 0);
            if (pe == cudaSuccess) ep[i][j].on = true;
            else if (pe == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); ep[i][j].on = true; }
            else { cudaGetLastError(); ep[i][j].on = false; }
        }
    }
    std::printf("peer access enabled:");
    int on = 0;
    for (int i = 0; i < NCARD; ++i) for (int j = 0; j < NCARD; ++j) if (i != j && ep[i][j].on) { ++on; std::printf(" %d>%d", i, j); }
    std::printf("  (%d of %d ordered pairs)\n", on, NCARD * (NCARD - 1));

    bool ring_ok = true, full = true;
    for (int c = 0; c < NCARD; ++c) {
        if (!ep[c][(c + 1) % NCARD].on || !ep[(c + 1) % NCARD][c].on) ring_ok = false;
        for (int d = 0; d < NCARD; ++d) if (c != d && !ep[c][d].on) full = false;
    }
    // The butterfly verdict, read off the matrix: engine.cu:178-181 and kring.cu:267-271 use np = NCARD-1-c (the
    // NVLink partner) and pp = c^1 (the PHB partner), so for 4 cards the pairs are {0,3} and {1,2} over NVLink and
    // {0,1} and {2,3} over the PHB. It is NOT 0<->2 / 1<->3: those are exactly the pairs the butterfly never touches,
    // and on this box they are the two pairs with no peer access. Each pair is printed with its evidence.
    bool bfly = NCARD == 4;
    std::printf("butterfly partners (engine.cu:178-181: np = NCARD-1-c, pp = c^1):");
    for (int c = 0; c < NCARD; ++c) {
        const int np = NCARD - 1 - c, pp = c ^ 1;
        const bool e1 = ep[c][np].on && ep[np][c].on, e2 = ep[c][pp].on && ep[pp][c].on;
        if (!e1 || !e2) bfly = false;
        std::printf(" c%d{%d<->%d}%s{%d<->%d}%s", c, c, np, e1 ? "on" : "OFF", c, pp, e2 ? "on" : "OFF");
    }
    std::printf("\n  butterfly %s on this box. pairs with NO peer access:",
                bfly ? "POSSIBLE (all four partner pairs are up both ways)" : "impossible");
    for (int i = 0; i < NCARD; ++i)
        for (int j = 0; j < NCARD; ++j)
            if (i != j && !ep[i][j].on) std::printf(" %d>%d", i, j);
    std::printf("\nlinks: ring legs (c -> c+1) %s, full mesh %s; engine.cu:618 arms the one-hop kernels only on a full\n"
                "mesh, and k_ring_a2a would dereference the missing pairs, so prod runs the 3-hop ring here.\n",
                ring_ok ? "ok" : "BROKEN", full ? "yes" : "no");
}

void probe_stores(std::vector<Card>& cb, int reps) {
    EdgeProbe (&ep)[NCARD][NCARD] = g_edge;
    unsigned long long* buf = nullptr;
    const size_t cnt = PEER_PROBE_BYTES / sizeof(unsigned long long);
    std::printf("\nprobe_peer_stores: %zu KiB stored from row card into column card, median of %d rounds, until the\n"
                "receiver saw every tagged word (peer_probe.hpp:26-29; %g GB/s is its \"slow\" line):\n",
                PEER_PROBE_BYTES >> 10, reps, PEER_SLOW_GBS);
    std::printf("          dev0        dev1        dev2        dev3\n");
    for (int i = 0; i < NCARD; ++i) {
        std::printf("dev%-4d", i);
        for (int j = 0; j < NCARD; ++j) {
            if (i == j) { std::printf("      ---   "); continue; }
            if (!ep[i][j].on) { std::printf("     n/a   "); continue; }
            CK(cudaSetDevice(j));
            CK(cudaMalloc((void**) &buf, cnt * sizeof(unsigned long long)));
            CK(cudaMemset(buf, 0, cnt * sizeof(unsigned long long)));
            std::vector<double> t;
            long long lost = 0;
            for (int r = 0; r < reps; ++r) {
                const unsigned tag = (unsigned) (r + 1);
                CK(cudaSetDevice(j));
                CK(cudaEventRecord(cb[j].e0, cb[j].st));
                CK(cudaSetDevice(i));
                k_probe_wr<<<kProbeGrid, 256, 0, cb[i].st>>>(buf, tag, cnt, g_opt.fence);
                CK(cudaSetDevice(j));
                k_probe_rd<<<kProbeGrid, 256, 0, cb[j].st>>>(buf, tag, cnt, cb[j].err, kRingSpinCycles);
                CK(cudaEventRecord(cb[j].e1, cb[j].st));
                CK(cudaStreamSynchronize(cb[i].st));
                CK(cudaStreamSynchronize(cb[j].st));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, cb[j].e0, cb[j].e1));
                t.push_back((double) ms);
                unsigned e = 0;
                CK(cudaMemcpy(&e, cb[j].err, sizeof(unsigned), cudaMemcpyDeviceToHost));
                if (e & ERR_NOARRIVE) ++lost;
                CK(cudaMemset(cb[j].err, 0, sizeof(unsigned)));
            }
            std::sort(t.begin(), t.end());
            ep[i][j].us = t[t.size() / 2] * 1e3;
            ep[i][j].gbs = PEER_PROBE_BYTES / (ep[i][j].us * 1e3);     // peer_gbs, peer_probe.hpp:29
            ep[i][j].lost = lost;
            CK(cudaFree(buf));
            std::printf("  %7.2fus ", ep[i][j].us);
        }
        std::printf("\n");
    }
    std::printf("          dev0        dev1        dev2        dev3\n");
    for (int i = 0; i < NCARD; ++i) {
        std::printf("dev%-4d", i);
        for (int j = 0; j < NCARD; ++j) {
            if (i == j || !ep[i][j].on) { std::printf("      ---   "); continue; }
            std::printf("  %7.2f  ", ep[i][j].gbs);
        }
        std::printf("\n");
    }
    for (int i = 0; i < NCARD; ++i)
        for (int j = 0; j < NCARD; ++j)
            if (i != j && ep[i][j].on && ep[i][j].gbs < PEER_SLOW_GBS)
                std::printf("slow pair (said, not refused, as peer_probe.hpp:24-27 does): %d -> %d at %.3f GB/s\n",
                            i, j, ep[i][j].gbs);
    for (int i = 0; i < NCARD; ++i)
        for (int j = 0; j < NCARD; ++j)
            if (i != j && ep[i][j].lost != 0)
                std::printf("lost words: %d -> %d set err bit 32 in %lld of %d rounds\n", i, j, ep[i][j].lost, reps);
}

// ------------------------------------------------------------------ one schedule, one shape
// launch one round of a kernel schedule on every card, the way CardPool puts a window's graphs on the cards from one
// host thread; tags increase by one a round and never repeat over the whole run
void launch_kernels(int sched, const std::vector<Card>& cb, const std::vector<XBox>& bx, unsigned tag, int count) {
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(cb[c].dev));
        const int grid = grid_for(bx[c].TN);
        switch (sched) {
            case S1: case S5: k_xring<<<grid, 256, 0, cb[c].st>>>(bx[c], tag, count, g_opt.fence); break;
            case S2: k_xstar<<<grid, 256, 0, cb[c].st>>>(bx[c], tag, count, g_opt.fence); break;
            case S3: k_xfold<<<grid, 256, 0, cb[c].st>>>(bx[c], tag, count, g_opt.fence); break;
            case S4: k_xa2a<<<grid, 256, 0, cb[c].st>>>(bx[c], tag, count, g_opt.fence); break;
            default: break;
        }
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) { std::fprintf(stderr, "launch %s on card %d: %s\n", kSchedName[sched], c, cudaGetErrorString(le)); std::exit(2); }
    }
}

// the timed round: an event pair per card around the exchange, the round is the slowest card (the layer cannot go on
// before every card has its sum). errhist[c][i] captures card c's error word after round i, copied outside the event
// span, which is what makes "how often did a take never arrive" a fraction and not one sticky bit for the whole run.
void timed_kernel(int sched, std::vector<Card>& cb, std::vector<XBox>& bx, Stats& s, unsigned tag, int iters,
                  const std::vector<unsigned*>& errhist, const std::vector<unsigned long long*>& tothist,
                  unsigned long long* hx_arrive, unsigned long long* hx_blk, unsigned long long* hx_who) {
    std::vector<double> rounds;
    rounds.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        // per round, before the start stamp: the error word and the timeout counter describe THIS round. The first run
        // never cleared them, so one cold round at the head of a schedule reported 200/200 bad iterations.
        if (hx_arrive) std::memset(hx_arrive, 0, 2 * sizeof(unsigned long long));
        if (hx_blk) std::memset(hx_blk, 0, 2 * (size_t) NCARD * sizeof(unsigned long long));
        if (hx_who) std::memset(hx_who, 0, 2 * sizeof(unsigned long long));
        for (const Card& c : cb) {
            CK(cudaSetDevice(c.dev));
            CK(cudaMemsetAsync(c.err, 0, sizeof(unsigned), c.st));
            CK(cudaMemsetAsync(c.tout, 0, sizeof(unsigned long long), c.st));
        }
        for (const Card& c : cb) { CK(cudaSetDevice(c.dev)); CK(cudaEventRecord(c.e0, c.st)); }
        launch_kernels(sched, cb, bx, tag + (unsigned) i, 0);
        for (const Card& c : cb) { CK(cudaSetDevice(c.dev)); CK(cudaEventRecord(c.e1, c.st)); }
        double worst = 0;
        for (int d = 0; d < NCARD; ++d) {
            CK(cudaSetDevice(cb[d].dev));
            CK(cudaStreamSynchronize(cb[d].st));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, cb[d].e0, cb[d].e1));
            worst = std::max(worst, (double) ms);
            if (!errhist.empty()) {
                CK(cudaMemcpyAsync(errhist[d] + i, cb[d].err, sizeof(unsigned), cudaMemcpyDeviceToHost, cb[d].st));
                CK(cudaMemcpyAsync(tothist[d] + i, cb[d].tout, sizeof(unsigned long long), cudaMemcpyDeviceToHost, cb[d].st));
            }
        }
        rounds.push_back(worst);
    }
    for (const Card& c : cb) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
    std::sort(rounds.begin(), rounds.end());
    const size_t n = rounds.size();
    const size_t p95i = std::min(n - 1, (size_t) ((double) (n - 1) * 0.95 + 0.5));
    s.med = rounds[n / 2] * 1e3;
    s.p95 = rounds[p95i] * 1e3;
    s.best = rounds.front() * 1e3;
    s.worst = rounds.back() * 1e3;
    if (errhist.empty()) return;
    unsigned long long tout_tot = 0;
    for (int i = 0; i < iters; ++i) {
        unsigned acc = 0;
        for (int d = 0; d < NCARD; ++d) { acc |= errhist[d][i]; tout_tot += tothist[d][i]; }
        if (acc & (ERR_NOARRIVE | ERR_VERIFY)) ++s.err_iters;
        s.err_bits |= (long long) acc;
    }
    s.err_iters_total = iters;
    s.tout = tout_tot;
}

// the last round's sums, tallied per card: words right, words wrong, the first wrong index with what it holds and what
// it should hold, and the takes that never came. [SUMS OK] only when every card holds every exact sum.
bool check_sums(std::vector<Card>& cb, size_t TN, unsigned long long& tout_out, bool verbose) {
    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        const ChkStat init = {0u, 0u, 0xFFFFFFFFu, 0u, 0u};
        CK(cudaMemcpy(c.chk, &init, sizeof(ChkStat), cudaMemcpyHostToDevice));
    }
    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        k_check<<<grid_for(TN), 256, 0, c.st>>>(c.out, c.err, c.chk, TN);
    }
    sync_all(cb);
    bool all_ok = true;
    tout_out = 0;
    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        ChkStat t{};
        CK(cudaMemcpy(&t, c.chk, sizeof(ChkStat), cudaMemcpyDeviceToHost));
        unsigned e = 0;
        CK(cudaMemcpy(&e, c.err, sizeof(unsigned), cudaMemcpyDeviceToHost));
        unsigned long long tt = 0;
        CK(cudaMemcpy(&tt, c.tout, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        tout_out = std::max(tout_out, tt);
        if (t.bad != 0u || (e & ERR_NOARRIVE) != 0u) all_ok = false;
        if (verbose) {
            char idx[64];
            if (t.bad == 0u) std::snprintf(idx, sizeof idx, "-");
            else std::snprintf(idx, sizeof idx, "%u (got %u, want %u)", t.first, t.got, t.want);
            std::printf("      card %d: words right %u/%zu, wrong %u, first wrong %s, takes that never came %llu\n",
                        c.dev, t.ok, TN, t.bad, idx, tt);
        }
    }
    return all_ok;
}

// the same schedule with the spin counters on: counting cycles inside every take moves the timing, so it gets its own
// short pass and only its cycle counts are kept
unsigned long long spin_kernel(int sched, std::vector<Card>& cb, std::vector<XBox>& bx, unsigned tag, int iters) {
    zero_counters(cb, nullptr, nullptr, nullptr, true);
    for (int i = 0; i < iters; ++i) launch_kernels(sched, cb, bx, tag + (unsigned) i, 1);
    sync_all(cb);
    unsigned long long worst = 0;
    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        unsigned long long v = 0;
        CK(cudaMemcpy(&v, c.spin, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        worst = std::max(worst, v);
    }
    return worst;
}

// ------------------------------------------------------------------ S6 through the copy engines
// cudaMemcpy(2D)Async has no way to write a tag, so these phases cannot spin on one: the host orders them with a
// stream sync between the send phase and the receive phase. That is why S6's lines say what a copy-engine hop costs,
// not what a wait-free schedule costs, and why they carry 4 payload bytes a word where S1..S5 carry 8.
struct CopyBufs {
    unsigned* cx_ring[NCARD] = {};   // pinned, per card: [2 * RSTEPS][TN], a card's own send slots
    unsigned* cx_star = nullptr;     // pinned, shared: [NCARD][TN], one slot a source
    unsigned* cx_res = nullptr;      // pinned: [TN], the folding card's result
};

size_t lo_of(int c) { return (size_t) c * N / NCARD; }
size_t len_of(int c) { return (size_t) (c + 1) * N / NCARD - lo_of(c); }

void copy_ring(std::vector<Card>& cb, CopyBufs& hb, size_t TN, int T) {
    const int grid = grid_for(TN);
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpyAsync(cb[c].acc, cb[c].x, TN * sizeof(unsigned), cudaMemcpyDeviceToDevice, cb[c].st));
    }
    sync_all(cb);
    for (int s = 0; s < 2 * RSTEPS; ++s) {
        const bool gather = s >= RSTEPS;
        const int k = gather ? s - RSTEPS + 1 : 0;
        for (int c = 0; c < NCARD; ++c) {   // the send phase: my current partial of chunk `chunk` into my own pinned slot
            const int chunk = gather ? (c + 2 - k + 2 * NCARD) % NCARD : (c - s + NCARD) % NCARD;
            const size_t lo = lo_of(chunk), len = len_of(chunk);
            CK(cudaSetDevice(c));
            // always from acc: it starts as x (hop 0) and afterwards holds this card's PARTIAL of that chunk, which is
            // what a ring hop has to forward. Sending x again at hops 1 and 2 made S6a add the wrong addends.
            CK(cudaMemcpy2DAsync(hb.cx_ring[c] + (size_t) s * TN, len * sizeof(unsigned),
                                 cb[c].acc + lo, (size_t) N * sizeof(unsigned),
                                 len * sizeof(unsigned), (size_t) T, cudaMemcpyDeviceToHost, cb[c].st));
        }
        sync_all(cb);
        for (int c = 0; c < NCARD; ++c) {   // the receive phase: the previous card's slot into my staging, then fold it in
            const int from = (c + NCARD - 1) % NCARD;
            const int chunk = gather ? (from + 2 - k + 2 * NCARD) % NCARD : (from - s + NCARD) % NCARD;
            const size_t lo = lo_of(chunk), len = len_of(chunk);
            CK(cudaSetDevice(c));
            CK(cudaMemcpy2DAsync(cb[c].stg[0], len * sizeof(unsigned), hb.cx_ring[from] + (size_t) s * TN,
                                 len * sizeof(unsigned), len * sizeof(unsigned), (size_t) T,
                                 cudaMemcpyHostToDevice, cb[c].st));
            k_acc<<<grid, 256, 0, cb[c].st>>>(cb[c].acc, cb[c].stg[0], nullptr, nullptr, 1, gather ? 1 : 0,
                                              (size_t) T * len, lo, len);
        }
        sync_all(cb);
    }
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpyAsync(cb[c].out, cb[c].acc, TN * sizeof(unsigned), cudaMemcpyDeviceToDevice, cb[c].st));
    }
    sync_all(cb);
}

void copy_star(std::vector<Card>& cb, CopyBufs& hb, size_t TN) {
    const int grid = grid_for(TN);
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpyAsync(hb.cx_star + (size_t) c * TN, cb[c].x, TN * sizeof(unsigned), cudaMemcpyDeviceToHost, cb[c].st));
    }
    sync_all(cb);
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpyAsync(cb[c].out, cb[c].x, TN * sizeof(unsigned), cudaMemcpyDeviceToDevice, cb[c].st));
        int j = 0;
        for (int s = 0; s < NCARD; ++s)
            if (s != c) {
                CK(cudaMemcpyAsync(cb[c].stg[j++], hb.cx_star + (size_t) s * TN, TN * sizeof(unsigned),
                                   cudaMemcpyHostToDevice, cb[c].st));
            }
        k_acc<<<grid, 256, 0, cb[c].st>>>(cb[c].out, cb[c].stg[0], cb[c].stg[1], cb[c].stg[2], NCARD - 1, 0, TN, 0, (size_t) N);
    }
    sync_all(cb);
}

// the folding card is the host's choice here (card 0): with copies there is no in-kernel arrival atomic to elect the
// last publisher, which is the other thing S3 measures
void copy_fold(std::vector<Card>& cb, CopyBufs& hb, size_t TN) {
    const int grid = grid_for(TN);
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpyAsync(hb.cx_star + (size_t) c * TN, cb[c].x, TN * sizeof(unsigned), cudaMemcpyDeviceToHost, cb[c].st));
    }
    sync_all(cb);
    CK(cudaSetDevice(0));
    CK(cudaMemcpyAsync(cb[0].out, cb[0].x, TN * sizeof(unsigned), cudaMemcpyDeviceToDevice, cb[0].st));
    int j = 0;
    for (int s = 1; s < NCARD; ++s)
        CK(cudaMemcpyAsync(cb[0].stg[j++], hb.cx_star + (size_t) s * TN, TN * sizeof(unsigned), cudaMemcpyHostToDevice, cb[0].st));
    k_acc<<<grid, 256, 0, cb[0].st>>>(cb[0].out, cb[0].stg[0], cb[0].stg[1], cb[0].stg[2], NCARD - 1, 0, TN, 0, (size_t) N);
    CK(cudaMemcpyAsync(hb.cx_res, cb[0].out, TN * sizeof(unsigned), cudaMemcpyDeviceToHost, cb[0].st));
    sync_all(cb);
    for (int c = 1; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpyAsync(cb[c].out, hb.cx_res, TN * sizeof(unsigned), cudaMemcpyHostToDevice, cb[c].st));
    }
    sync_all(cb);
}

void timed_copy(int sched, std::vector<Card>& cb, CopyBufs& hb, size_t TN, int T, Stats& s, int iters,
                const std::vector<unsigned*>& errhist) {
    std::vector<double> rounds;
    rounds.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        for (const Card& c : cb) { CK(cudaSetDevice(c.dev)); CK(cudaEventRecord(c.e0, c.st)); }
        if (sched == S6R) copy_ring(cb, hb, TN, T);
        else if (sched == S6S) copy_star(cb, hb, TN);
        else copy_fold(cb, hb, TN);
        for (const Card& c : cb) { CK(cudaSetDevice(c.dev)); CK(cudaEventRecord(c.e1, c.st)); }
        double worst = 0;
        for (int d = 0; d < NCARD; ++d) {
            CK(cudaSetDevice(cb[d].dev));
            CK(cudaStreamSynchronize(cb[d].st));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, cb[d].e0, cb[d].e1));
            worst = std::max(worst, (double) ms);
        }
        rounds.push_back(worst);
    }
    std::sort(rounds.begin(), rounds.end());
    const size_t n = rounds.size();
    const size_t p95i = std::min(n - 1, (size_t) ((double) (n - 1) * 0.95 + 0.5));
    s.med = rounds[n / 2] * 1e3;
    s.p95 = rounds[p95i] * 1e3;
    s.best = rounds.front() * 1e3;
    s.worst = rounds.back() * 1e3;
    s.err_iters_total = iters;      // copies have no tag to time out on: the check pass is what says whether they moved
}

// ------------------------------------------------------------------ one shape, every schedule
struct Shape {
    int T;
    const char* why;
};

const Shape kShapes[] = {
    { DF2_ROWS, "DF2 activation tile: kRows x kNEmbd = 8 x 2560 f32 = 81920 B (df2_bridge.hpp:17,20)" },
    { MAXT,     "a whole window: MAXT x N = 16 x 2560 (model.hpp:43)" },
    { 64,       "four windows" },
    { 512,      "a quarter of the pf_c_ = 4096 prompt rows (engine.hpp:504, static_params.hpp:70)" },
    { PF_ROWS,  "the whole pf_c_ prompt pass ring (prod runs it through k_ring_big's chunk path, kring.cu:415)" },
};

// pinned, page-locked and mapped like hxalloc (engine_parts.hpp:87-88)
unsigned long long* hx_words(size_t words) {
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, words * sizeof(unsigned long long), cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) { cudaGetLastError(); return nullptr; }
    std::memset(p, 0, words * sizeof(unsigned long long));
    return (unsigned long long*) p;
}
unsigned* hx_u32(size_t words) {
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, words * sizeof(unsigned), cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) { cudaGetLastError(); return nullptr; }
    std::memset(p, 0, words * sizeof(unsigned));
    return (unsigned*) p;
}
// a device allocation for one shape: refused when it would leave the card with less than --budget free, because prod
// serves on these same cards (run1 had 1827 MiB free on card 0; taking 1.3 GiB of it is not this bench's to take)
unsigned long long* dv_words(int dev, size_t words) {
    CK(cudaSetDevice(dev));
    size_t f = 0, t = 0;
    CK(cudaMemGetInfo(&f, &t));
    const size_t want = words * sizeof(unsigned long long) + ((size_t) g_opt.budget_mib << 20);
    if (f < want) {
        std::printf("      dev alloc on card %d refused: %.0f MiB + %.0f MiB reserve against %.0f MiB free\n",
                    dev, (double) (words * sizeof(unsigned long long)) / (1 << 20), (double) g_opt.budget_mib,
                    (double) f / (1 << 20));
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, words * sizeof(unsigned long long)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    CK(cudaMemset(p, 0, words * sizeof(unsigned long long)));
    return (unsigned long long*) p;
}

// tags come from one counter for the whole run and never repeat, so no mailbox is ever cleared and a stale word of an
// older round (or of another schedule) can never pass as this round's. The engine keeps the same discipline with its
// tag*256 + call field and ring_call_check() refusing a call that would run into the next tag (kernels.hpp:386-394);
// here the guard is on the counter itself.
unsigned tag_alloc(unsigned& tag, unsigned n, const char* who) {
    if (tag + n > kTagMax) {
        std::fprintf(stderr, "xch_bench: %s would take the tag counter to %u, past the %u ceiling: stop\n", who,
                     tag + n, kTagMax);
        std::exit(3);
    }
    const unsigned first = tag;
    tag += n;                     // the batch consumes its tags: no two rounds of the run ever share one
    return first;
}

// the copy schedules move the payload several times a round (a 4096-row round is 40 MiB a card), so their iteration
// count scales down on its own: the lock is shared with prod and a long exclusive run is not acceptable
int copy_iters_for(size_t TN) {
    if (g_opt.copy_iters >= 0) return g_opt.copy_iters;
    const double mib = (double) TN * 4.0 / (1 << 20);
    if (mib <= 4.0) return g_opt.iters;
    return std::max(20, (int) ((double) g_opt.iters * 4.0 / mib));
}

clk::time_point g_deadline;
bool out_of_time() { return g_opt.max_seconds > 0 && clk::now() > g_deadline; }

// one shape: the mailboxes, then every enabled schedule over them
void run_shape(std::vector<Card>& cb, const Shape& sh, unsigned& tag_next, const std::vector<unsigned*>& errhist,
               const std::vector<unsigned long long*>& tothist) {
    const size_t TN = (size_t) sh.T * N;
    const size_t ring_w = 2 * (size_t) RSTEPS * TN;      // [2 sets][RSTEPS][TN] tagged words
    const size_t ag_w = 2 * TN;
    const size_t star_w = 2 * (size_t) NCARD * TN;       // [2 sets][NCARD sources][TN]
    std::printf("\n=== T=%d x N=%d (%s)\n", sh.T, N, sh.why);
    std::printf("    payload a card: %.1f KiB of f32, %.1f KiB as tagged u64 words (what S1..S5 move)\n",
                (double) TN * 4 / 1024.0, (double) TN * 8 / 1024.0);
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(cb[0].dev));
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("    card 0 free VRAM %.0f MiB of %.0f MiB; the run keeps %.0f MiB of it\n",
                (double) free_b / (1 << 20), (double) total_b / (1 << 20), (double) g_opt.budget_mib);

    // S1's pinned mailboxes (the engine's shape: in on the reader, written by the previous card, engine.cu:386,609)
    // only what the selected schedules need: run1 pinned and device-allocated ~1.3 GiB a card for every shape, whether
    // or not the schedule that uses it was even asked for
    bool need[NSCHED];
    for (int sc = 0; sc < NSCHED; ++sc) need[sc] = g_opt.sched[sc];
    unsigned long long* hx_ring[NCARD] = {};
    unsigned long long* hx_ag[NCARD] = {};
    bool s1_ok = need[S1];
    if (need[S1])
        for (int c = 0; c < NCARD; ++c) {
            hx_ring[c] = hx_words(ring_w);
            hx_ag[c] = hx_words(ag_w);
            if (!hx_ring[c] || !hx_ag[c]) s1_ok = false;
        }
    // S2/S3's shared pinned region and S3's result slot and counters
    unsigned long long* hx_star = (need[S2] || need[S3]) ? hx_words(star_w) : nullptr;
    unsigned long long* hx_res = (need[S2] || need[S3]) ? hx_words(2 * TN) : nullptr;
    unsigned long long* hx_arrive = (need[S2] || need[S3]) ? hx_words(2) : nullptr;
    unsigned long long* hx_blk = (need[S2] || need[S3]) ? hx_words(2 * (size_t) NCARD) : nullptr;
    unsigned long long* hx_who = (need[S2] || need[S3]) ? hx_words(2) : nullptr;
    const bool s23_ok = !need[S2] && !need[S3] ? false : (hx_star && hx_res && hx_arrive && hx_blk && hx_who);
    unsigned long long* hx_box = nullptr;   // S4's pinned fall-back for the pairs with no peer edge
    // S4's inboxes in the readers' device memory, and the pinned fall-back for the pairs without an edge
    unsigned long long* dv_box[NCARD] = {};
    bool s4_ok = need[S4];
    if (need[S4]) {
        for (int c = 0; c < NCARD; ++c) {
            dv_box[c] = dv_words(c, star_w);
            if (!dv_box[c]) s4_ok = false;
        }
        hx_box = hx_words(star_w);
        if (!hx_box) s4_ok = false;
    }
    // S5's ring mailboxes in the reader's own device memory (pxalloc's shape)
    unsigned long long* dv_ring[NCARD] = {}, *dv_ag[NCARD] = {};
    bool s5_ok = need[S5];
    if (need[S5])
        for (int c = 0; c < NCARD; ++c) {
            dv_ring[c] = dv_words(c, ring_w);
            dv_ag[c] = dv_words(c, ag_w);
            if (!dv_ring[c] || !dv_ag[c]) s5_ok = false;
        }
    // S6's pinned payload slots (4-byte words, no tags)
    CopyBufs cbuf;
    const bool any6 = need[S6R] || need[S6S] || need[S6F];
    bool s6_ok = any6;
    if (any6) {
        for (int c = 0; c < NCARD; ++c) { cbuf.cx_ring[c] = hx_u32(2 * (size_t) RSTEPS * TN); if (!cbuf.cx_ring[c]) s6_ok = false; }
        cbuf.cx_star = hx_u32((size_t) NCARD * TN);
        cbuf.cx_res = hx_u32(TN);
        if (!cbuf.cx_star || !cbuf.cx_res) s6_ok = false;
    }

    auto stat = [](bool wanted, bool ok) { return !wanted ? "not selected" : ok ? "allocated" : "REFUSED"; };
    std::printf("    %-16s %10s  %s\n", "buffer set", "MiB/card", "status");
    std::printf("    %-16s %10.1f  %s\n", "S1 pinned ring", (double) (ring_w + ag_w) * 8 / (1 << 20), stat(need[S1], s1_ok));
    std::printf("    %-16s %10.1f  %s\n", "S2/S3 pinned", (double) (star_w + 2 * TN) * 8 / (1 << 20), stat(need[S2] || need[S3], s23_ok));
    std::printf("    %-16s %10.1f  %s\n", "S4 device inboxes", (double) star_w * 8 / (1 << 20), stat(need[S4], s4_ok));
    std::printf("    %-16s %10.1f  %s\n", "S5 device ring", (double) (ring_w + ag_w) * 8 / (1 << 20), stat(need[S5], s5_ok));
    std::printf("    %-16s %10.1f  %s\n", "S6 pinned copies", (double) (2 * RSTEPS * TN + NCARD * TN + TN) * 4 / (1 << 20), stat(any6, s6_ok));

    Stats st[NSCHED];
    // this shape's partials: card c's every element says which card it came from
    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        k_fill<<<grid_for(TN), 256, 0, c.st>>>(c.x, c.dev, TN);
    }
    sync_all(cb);
    for (int sc = 0; sc < NSCHED; ++sc) {
        if (!g_opt.sched[sc]) { st[sc].path = "not selected"; continue; }
        const bool ok = (sc == S1) ? s1_ok : (sc == S2 || sc == S3) ? s23_ok : sc == S4 ? (s4_ok && hx_box)
                                       : sc == S5 ? s5_ok : s6_ok;
        if (!ok) { st[sc].path = "buffers refused: skipped"; continue; }
        st[sc].wire_mib = wire_words(sc, TN) * 8.0 / (1 << 20);
        if (sc <= S5) {
            std::vector<XBox> bx(NCARD);
            int p2p = 0, pinned = 0;
            for (int c = 0; c < NCARD; ++c) {
                XBox& b = bx[c];
                b.card = c; b.TN = TN; b.x = cb[c].x; b.out = cb[c].out; b.err = cb[c].err; b.spin = cb[c].spin;
                b.tout = cb[c].tout;
                b.spin_bound = g_opt.spin_cycles > 0 ? g_opt.spin_cycles
                                 : (g_opt.check ? kRingSpinCycles : CHAIN_SPIN_CYCLES);
                if (sc == S1 || sc == S5) {
                    // the mailbox lives where its writer can reach it: the ring leg into card c is c-1 -> c
                    const bool dev = (sc == S5) && g_edge[(c + NCARD - 1) % NCARD][c].on;
                    b.in = dev ? dv_ring[c] : hx_ring[c];
                    b.ag = dev ? dv_ag[c] : hx_ag[c];
                    if (dev) ++p2p; else ++pinned;
                }
                if (sc == S2 || sc == S3) { b.pub = hx_star; b.res = hx_res; b.arrive = hx_arrive; b.blk = hx_blk; b.who = hx_who; }
                if (sc == S4) {           // where my words for card d land: its inbox when the pair is a peer, else pinned
                    for (int d = 0; d < NCARD; ++d) {
                        if (d == c) { b.dst[d] = hx_box; continue; }   // never written: a card does not post to itself
                        const bool peer = g_edge[c][d].on && dv_box[d] != nullptr;
                        b.dst[d] = peer ? dv_box[d] : hx_box;
                        if (peer) ++p2p; else ++pinned;
                    }
                    for (int s2 = 0; s2 < NCARD; ++s2) {   // and where card s2's words for me landed
                        if (s2 == c) { b.src[s2] = hx_box; continue; }
                        const bool peer = g_edge[s2][c].on;
                        b.src[s2] = peer ? dv_box[c] : hx_box;
                    }
                } else if (sc == S2 || sc == S3) {
                    for (int s2 = 0; s2 < NCARD; ++s2) b.src[s2] = hx_star;
                } else if (sc == S1 || sc == S5) {
                    const bool dev = (sc == S5) && g_edge[(c + NCARD - 1) % NCARD][c].on;
                    for (int s2 = 0; s2 < NCARD; ++s2) b.src[s2] = dev ? dv_ring[c] : hx_ring[c];
                }
                if (sc == S1 || sc == S5) {
                    const int nx = (c + 1) % NCARD;
                    const bool devnx = (sc == S5) && g_edge[c][nx].on;
                    b.next_in = devnx ? dv_ring[nx] : hx_ring[nx];
                    b.next_ag = devnx ? dv_ag[nx] : hx_ag[nx];
                }
            }
            // every warm round is synced on its own, so cold effects (first kernel load, first touch of a pinned
            // mailbox) land in the warm phase instead of poisoning the first timed round
            for (int i = 0; i < g_opt.warm; ++i)
                run_round(sc, cb, bx, tag_alloc(tag_next, 1u, "warm"), hx_arrive, hx_blk, hx_who);
            timed_kernel(sc, cb, bx, st[sc], tag_alloc(tag_next, (unsigned) g_opt.iters, "timed"), g_opt.iters,
                         errhist, tothist, sc == S3 ? hx_arrive : nullptr, sc == S3 ? hx_blk : nullptr,
                         sc == S3 ? hx_who : nullptr);
            st[sc].iters_used = g_opt.iters;
            if (g_opt.spin_iters > 0)
                st[sc].spin = spin_kernel(sc, cb, bx, tag_alloc(tag_next, (unsigned) g_opt.spin_iters, "spin"),
                                          g_opt.spin_iters);
            if (sc == S1 || sc == S5)
                st[sc].path = sc == S1 ? "pinned links 4/4" : std::string("device links ") + std::to_string(p2p) + "/4, pinned " + std::to_string(pinned) + "/4";
            else if (sc == S4)
                st[sc].path = "p2p pairs " + std::to_string(p2p / NCARD) + "/" + std::to_string(NCARD - 1) + " a card, pinned " +
                              std::to_string(pinned / NCARD) + "/" + std::to_string(NCARD - 1);
        } else {
            if (sc == S6R) { for (int i = 0; i < g_opt.warm; ++i) { copy_ring(cb, cbuf, TN, sh.T); } }
            else if (sc == S6S) { for (int i = 0; i < g_opt.warm; ++i) copy_star(cb, cbuf, TN); }
            else { for (int i = 0; i < g_opt.warm; ++i) copy_fold(cb, cbuf, TN); }
            timed_copy(sc, cb, cbuf, TN, sh.T, st[sc], copy_iters_for(TN), errhist);
            st[sc].iters_used = copy_iters_for(TN);
            st[sc].path = "cudaMemcpy(2D)Async + k_acc; host sync between the phases";
        }
        // the last round's sums, checked element by element: a schedule that finished the wrong numbers is not a win,
        // and in --check mode every card says what it holds and where its first wrong word is
        if (g_opt.check)
            std::printf("    check %s, %d cards, %zu words a card, spin bound %lld cycles:\n", kSchedName[sc], NCARD, TN,
                        g_opt.spin_cycles > 0 ? g_opt.spin_cycles : kRingSpinCycles);
        unsigned long long tout_last = 0;
        const bool sums_ok = check_sums(cb, TN, tout_last, g_opt.check);
        st[sc].ran = true;
        st[sc].sums_ok = sums_ok;
        st[sc].gbs = (wire_words(sc, TN) * 8.0 / 1e9) / (st[sc].med * 1e-6);
        st[sc].path += sums_ok ? " [SUMS OK]" : " [SUMS WRONG]";
        if (g_opt.check)
            std::printf("      -> %s\n", sums_ok ? "[SUMS OK] every card holds the exact sum"
                                                 : "[SUMS WRONG] at least one card does not");
        if (out_of_time()) { std::printf("    --max-seconds reached: stopping after %s\n", kSchedName[sc]); break; }
    }

    std::printf("    %-16s %9s %9s %9s %9s %13s %9s %10s %9s %9s  %s\n",
                "schedule", "med us", "p95 us", "min us", "max us", "spin cycles", "tout/wd", "err iters", "wire MiB", "GB/s", "path");
    for (int sc = 0; sc < NSCHED; ++sc) {
        if (!g_opt.sched[sc]) { std::printf("    %-16s %9s\n", kSchedName[sc], "- (not selected)"); continue; }
        if (!st[sc].ran) { std::printf("    %-16s %9s  %s\n", kSchedName[sc], "-", st[sc].path.c_str()); continue; }
        const double tpr = st[sc].iters_used > 0 ? (double) st[sc].tout / (double) st[sc].iters_used : 0.0;
        std::printf("    %-16s %9.2f %9.2f %9.2f %9.2f %13llu %9.1f %6lld/%-3lld %9.2f %9.1f  %s\n",
                    kSchedName[sc], st[sc].med, st[sc].p95, st[sc].best, st[sc].worst, st[sc].spin, tpr,
                    st[sc].err_iters, st[sc].err_iters_total, st[sc].wire_mib, st[sc].gbs, st[sc].path.c_str());
    }
    std::printf("    (spin cycles is a SUM over the kernel's threads, not a latency; tout/wd counts the takes that hit\n"
                "     the spin bound; err iters counts rounds whose error word carried bit 32 or 64)\n");

    for (int c = 0; c < NCARD; ++c) {
        cudaFreeHost(hx_ring[c]); cudaFreeHost(hx_ag[c]); cudaFreeHost(cbuf.cx_ring[c]);
        if (dv_box[c]) { CK(cudaSetDevice(c)); cudaFree(dv_box[c]); }
        if (dv_ring[c]) { CK(cudaSetDevice(c)); cudaFree(dv_ring[c]); }
        if (dv_ag[c]) { CK(cudaSetDevice(c)); cudaFree(dv_ag[c]); }
    }
    cudaFreeHost(hx_star); cudaFreeHost(hx_res); cudaFreeHost(hx_arrive); cudaFreeHost(hx_blk); cudaFreeHost(hx_who);
    cudaFreeHost(hx_box);
    cudaFreeHost(cbuf.cx_star); cudaFreeHost(cbuf.cx_res);
}

// ------------------------------------------------------------------ the front end
void usage() {
    std::printf(
"xch_bench: the four-card reduction schedules the split engine could run, measured on this box (sm_75, %d cards).\n"
"Every schedule moves the same payload: T rows x %d words, each word a tagged u64 (value | tag << 32), the ring's own\n"
"LL word (kernels/kring.cu:87). Spins are bounded by CHAIN_SPIN_CYCLES = %lld (kernels/kchain.cuh:26) and a take that\n"
"never came sets err bit 32 (kernels.hpp:377). This file is a measurement tool: it touches the GPUs only when YOU run\n"
"it, and only under the bench lock.\n"
"\n"
"schedules (one exchange = every card ends holding the sum of all four cards' partials of every word):\n"
"  S1 ring3-host   3 hops around c -> (c+1%%4) over page-locked host mailboxes: what prod runs today (k_ring)\n"
"  S2 star-host    each card writes its slot of ONE shared pinned region, then reads the other 3 and sums: 1 hop\n"
"  S3 star-fold    as S2, and the card whose block published last (elected by a system-scope atomic, per round) folds\n"
"                  the 4 partials into a result slot while the others only read that slot: 1 hop + 1 broadcast read\n"
"  S4 a2a-p2p      each card stores its words into the other cards' DEVICE inboxes (k_ring_a2a_push, kring.cu:233);\n"
"                  compiled always, gated at run time on cudaDeviceCanAccessPeer, and the pairs without an edge are\n"
"                  reported and given a pinned fall-back instead of being assumed away\n"
"  S5 ring3-p2p    the S1 ring with the mailboxes in the reading card's own device memory (pxalloc's shape), per link\n"
"  S6a copy-ring   S1 with cudaMemcpy2DAsync per hop plus an add kernel\n"
"  S6b copy-star   S2 with 1 D2H + 3 H2D copies plus one add kernel\n"
"  S6c copy-fold   S3 with copies: one card folds the 4 slots and its result is copied back out to the others.\n"
"                  The copy engines cannot write a tag, so S6's phases are ordered by a host-side stream sync: S6\n"
"                  lines say what a copy-engine hop costs, not what a wait-free schedule costs.\n"
"\n"
"shapes (the real ones, looked up): 8 x %d the DF2 activation tile (df2_bridge.hpp:17,20; 80 KiB of f32), %d x %d a\n"
"whole window (MAXT, model.hpp:43), 64 x %d four windows, 512 x %d a quarter of the prompt pass ring, %d x %d the\n"
"whole pf_c_ = %d pass ring (engine.hpp:504, static_params.hpp:70) - the last is refused by --budget unless the cards\n"
"have room; prod runs that size through k_ring_big's chunk path (kring.cu:415).\n"
"\n"
"output: the peer matrix (cudaDeviceCanAccessPeer + the P2P performance rank), probe_peer_stores-style timed stores for\n"
"every ordered pair (peer_probe.hpp:22-33, %zu KiB, its median us and GB/s), then per shape and schedule: the median\n"
"and 95th percentile of the GPU round (the slowest of the four cards, an event pair around the exchange), the min and\n"
"max, the spin cycles actually burned (the busiest card, from its own pass), the iterations that hit err bits 32/64,\n"
"the wire MiB a round and the aggregate GB/s, and which links that schedule actually used.\n"
"\n"
"options:  --check (correctness first: T=8, one round, the ring's 4e9-cycle spin bound, per-card tallies: words right,\n"
"          words wrong, the first wrong index and what it holds, takes that never came, then [SUMS OK] per schedule)\n"
"          --iters=N (timed rounds, default 200)   --warm=N (untimed rounds, default 24)\n"
"          --spin-iters=N (the cycle-counting pass, default 1, 0 skips it)   --budget=MiB (free VRAM to leave a card, 700)\n"
"          --sizes=8,16,64,512,4096    --sched=S1,S2,S3,S4,S5,S6a,S6b,S6c  (S6 means all three)\n"
"          --nofence (publish without __threadfence_system(), as k_ring_a2a does: measures what that fence costs)\n"
"          --spin-cycles=N (the bound a take waits before it calls a word lost: 1.5e6 = the chain's, kchain.cuh:26;\n"
"          4e9 = the ring's, kring.cu:99)   --copy-iters=N (S6 rounds; by default they scale down for big payloads)\n"
"          --max-seconds=N (stop between schedules; prod is live, keep the lock short)   --no-probe / --probe\n"
"          --probe-reps=N (default 21)\n"
"\n"
"RUN THIS ONLY UNDER THE GPU BENCH LOCK, and never while a measurement window owns the cards:\n"
"  flock /tmp/gpu_bench.lock timeout 900 /tmp/opencode/sfnx_xch/xch_bench\n"
"  flock /tmp/gpu_bench.lock timeout 150 /tmp/opencode/sfnx_xch/xch_bench --sched=S2,S3 --sizes=8,16 --iters=400\n"
"  flock /tmp/gpu_bench.lock timeout 150 /tmp/opencode/sfnx_xch/xch_bench --sched=S4,S5 --sizes=8,16 --probe-reps=11\n",
        NCARD, N, CHAIN_SPIN_CYCLES, N, MAXT, N, N, N, PF_ROWS, N, PF_ROWS, PEER_PROBE_BYTES >> 10);
}

bool parse_sched(const char* v) {
    for (int i = 0; i < NSCHED; ++i) g_opt.sched[i] = false;
    std::string s(v);
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        const std::string tok = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        p = (q == std::string::npos) ? s.size() : q + 1;
        int hit = -1;
        if (tok == "S6") for (int i = S6R; i <= S6F; ++i) g_opt.sched[i] = true;
        else if (tok == "S1") hit = S1; else if (tok == "S2") hit = S2; else if (tok == "S3") hit = S3;
        else if (tok == "S4") hit = S4; else if (tok == "S5") hit = S5;
        else if (tok == "S6a" || tok == "S6R") hit = S6R;
        else if (tok == "S6b" || tok == "S6S") hit = S6S;
        else if (tok == "S6c" || tok == "S6F") hit = S6F;
        if (hit >= 0) g_opt.sched[hit] = true;
        else { std::fprintf(stderr, "unknown schedule '%s' (want S1..S5, S6a, S6b, S6c or S6)\n", tok.c_str()); return false; }
    }
    return true;
}

bool parse_sizes(const char* v) {
    g_opt.sizes.clear();
    std::string s(v);
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        const int t = std::atoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str());
        p = (q == std::string::npos) ? s.size() : q + 1;
        bool known = false;
        for (const Shape& sh : kShapes) if (sh.T == t) known = true;
        if (!known) {
            std::fprintf(stderr, "size %d is not one of the shapes this bench knows (", t);
            for (size_t i = 0; i < sizeof kShapes / sizeof kShapes[0]; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", kShapes[i].T);
            std::fprintf(stderr, ")\n");
            return false;
        }
        g_opt.sizes.push_back(t);
    }
    return true;
}

int main(int argc, char** argv) {
    for (int i = 0; i < NSCHED; ++i) g_opt.sched[i] = true;
    for (const Shape& sh : kShapes) g_opt.sizes.push_back(sh.T);
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        auto val = [&](const char* key) -> long long {
            const std::string k = std::string(key) + "=";
            return a.compare(0, k.size(), k) == 0 ? std::atoll(a.c_str() + k.size()) : -1;
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--nofence") g_opt.fence = 0;
        else if (a == "--check") g_opt.check = true;
        else if (a == "--probe") g_opt.probe = true;
        else if (a == "--no-probe") g_opt.probe = false;
        else if (a.rfind("--spin-cycles=", 0) == 0) g_opt.spin_cycles = val("--spin-cycles");
        else if (a.rfind("--copy-iters=", 0) == 0) g_opt.copy_iters = (int) val("--copy-iters");
        else if (a.rfind("--max-seconds=", 0) == 0) g_opt.max_seconds = (int) val("--max-seconds");
        else if (a.rfind("--iters=", 0) == 0) g_opt.iters = (int) val("--iters");
        else if (a.rfind("--warm=", 0) == 0) g_opt.warm = (int) val("--warm");
        else if (a.rfind("--spin-iters=", 0) == 0) g_opt.spin_iters = (int) val("--spin-iters");
        else if (a.rfind("--probe-reps=", 0) == 0) g_opt.probe_reps = (int) val("--probe-reps");
        else if (a.rfind("--budget=", 0) == 0) g_opt.budget_mib = val("--budget");
        else if (a.rfind("--sched=", 0) == 0) { if (!parse_sched(a.c_str() + 8)) return 1; }
        else if (a.rfind("--sizes=", 0) == 0) { if (!parse_sizes(a.c_str() + 8)) return 1; }
        else { std::fprintf(stderr, "unknown option '%s'\n\n", argv[i]); usage(); return 1; }
    }
    // correctness first: the smallest real shape, one round, the RING's spin patience (4e9 cycles, kring.cu:99) rather
    // than the chain's 1.5e6, because prod is serving on these cards and a 1 ms bound calls a descheduled round a
    // lost word. --probe can still be asked for.
    if (g_opt.check) {
        g_opt.sizes = { DF2_ROWS };
        g_opt.iters = 1;
        g_opt.warm = 2;
        g_opt.spin_iters = 0;
        g_opt.probe = false;
    }
    if (g_opt.iters < 1 || g_opt.warm < 0 || g_opt.spin_iters < 0 || g_opt.probe_reps < 1) {
        std::fprintf(stderr, "iters >= 1, warm >= 0, spin-iters >= 0, probe-reps >= 1\n");
        return 1;
    }
    if (!g_opt.check && g_opt.iters < 200)
        std::fprintf(stderr, "note: --iters=%d is below the 200 the report prefers\n", g_opt.iters);
    if (g_opt.max_seconds > 0) g_deadline = clk::now() + std::chrono::seconds(g_opt.max_seconds);

    int ndev = 0;
    const cudaError_t de = cudaGetDeviceCount(&ndev);
    if (de != cudaSuccess) { std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(de)); return 1; }
    if (ndev < NCARD) { std::fprintf(stderr, "this bench wants %d cards; the box shows %d\n", NCARD, ndev); return 1; }

    std::vector<Card> cb(NCARD);
    size_t tmax = 0;
    for (int t : g_opt.sizes) tmax = std::max(tmax, (size_t) t);
    const size_t TNmax = tmax * (size_t) N;
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaFree(0));                                       // the context
        cudaDeviceProp pr{};
        CK(cudaGetDeviceProperties(&pr, c));
        char bus[64] = "?";
        cudaDeviceGetPCIBusId(bus, sizeof bus, c);
        std::printf("card %d = dev %d, %s, %d MiB, PCI %s, cc %d.%d\n", c, c, pr.name, (int) (pr.totalGlobalMem >> 20),
                    bus, pr.major, pr.minor);
        CK(cudaStreamCreateWithFlags(&cb[c].st, cudaStreamNonBlocking));
        CK(cudaEventCreate(&cb[c].e0));
        CK(cudaEventCreate(&cb[c].e1));
        CK(cudaMalloc((void**) &cb[c].x, TNmax * sizeof(unsigned)));
        CK(cudaMalloc((void**) &cb[c].out, TNmax * sizeof(unsigned)));
        CK(cudaMalloc((void**) &cb[c].acc, TNmax * sizeof(unsigned)));
        for (int j = 0; j < 3; ++j) CK(cudaMalloc((void**) &cb[c].stg[j], TNmax * sizeof(unsigned)));
        CK(cudaMalloc((void**) &cb[c].err, sizeof(unsigned)));
        CK(cudaMemset(cb[c].err, 0, sizeof(unsigned)));
        CK(cudaMalloc((void**) &cb[c].spin, sizeof(unsigned long long)));
        CK(cudaMemset(cb[c].spin, 0, sizeof(unsigned long long)));
        CK(cudaMalloc((void**) &cb[c].tout, sizeof(unsigned long long)));
        CK(cudaMemset(cb[c].tout, 0, sizeof(unsigned long long)));
        CK(cudaMalloc((void**) &cb[c].chk, sizeof(ChkStat)));
        CK(cudaMemset(cb[c].chk, 0, sizeof(ChkStat)));
        cb[c].dev = c;
    }
    std::vector<unsigned*> errhist(NCARD, nullptr);
    std::vector<unsigned long long*> tothist(NCARD, nullptr);
    for (int c = 0; c < NCARD; ++c) {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, (size_t) g_opt.iters * sizeof(unsigned), cudaHostAllocPortable));
        std::memset(p, 0, (size_t) g_opt.iters * sizeof(unsigned));
        errhist[c] = (unsigned*) p;
        void* q = nullptr;
        CK(cudaHostAlloc(&q, (size_t) g_opt.iters * sizeof(unsigned long long), cudaHostAllocPortable));
        std::memset(q, 0, (size_t) g_opt.iters * sizeof(unsigned long long));
        tothist[c] = (unsigned long long*) q;
    }
    std::printf("publish %s__threadfence_system() before the tagged word (%s)\n",
                g_opt.fence ? "behind " : "WITHOUT ", g_opt.fence ? "chain_publish, kchain.cuh:47-52" : "k_ring_a2a, kring.cu:218");
    map_peers();
    if (g_opt.probe) probe_stores(cb, g_opt.probe_reps);

    unsigned tag_next = 1;    // one counter for the whole run: tags never repeat, so no mailbox is ever cleared
    const auto t0 = clk::now();
    for (const Shape& sh : kShapes) {
        bool want = false;
        for (int t : g_opt.sizes) if ((size_t) t == (size_t) sh.T) want = true;
        if (!want) continue;
        run_shape(cb, sh, tag_next, errhist, tothist);
    }
    std::printf("\nxch_bench done in %.1f s (tag counter at %u: every round had its own tag)\n", ms_since(t0) / 1e3, tag_next);
    std::printf("reminder: this tool must be run under the bench lock: flock /tmp/gpu_bench.lock ...\n");

    for (Card& c : cb) {
        CK(cudaSetDevice(c.dev));
        cudaFree(c.x); cudaFree(c.out); cudaFree(c.acc);
        for (int j = 0; j < 3; ++j) cudaFree(c.stg[j]);
        cudaFree(c.err); cudaFree(c.spin); cudaFree(c.tout); cudaFree(c.chk);
        cudaEventDestroy(c.e0); cudaEventDestroy(c.e1); cudaStreamDestroy(c.st);
    }
    for (unsigned* p : errhist) cudaFreeHost(p);
    for (unsigned long long* p : tothist) cudaFreeHost(p);
    return 0;
}

}  // namespace xb

int main(int argc, char** argv) { return xb::main(argc, argv); }
