// tools/ring_sum_bench.cu - one decode window sum across the four cards: the ring the production engine runs today,
// measured against the two-hop butterfly that is already compiled in (kernels.cu's k_ring_bfl) and armed by FNX_BFLY.
//
// Why: prod prints "mesh=ring, peer_parts=0", so the sums use k_ring - 2*(NCARD-1) dependent hops around the card
// ring. This box's ring legs are not equal (measured with p2p_probe: NVLink 0<->3 and 1<->2 at 46.5 GB/s and 4.5 us
// per 40 KiB read; the PHB leg 0<->1 at 10.3 GB/s; the PHB leg 2<->3 at 5.2 GB/s and 40 us for a 40 KiB read), and
// every hop is a dependency the next layer waits behind. The butterfly talks only to the two partner links
// (NVLink partner, PHB partner) and reads its own mailbox, so it should cost two steps instead of six.
//
// Synthetic mailboxes and values: no model, no server, no port. Buffers sized and wired exactly as engine.cu wires
// them (ring.in / ring.ag in device memory, next_in/next_ag of the next card, pk for the pushed paths).
//   build: cd engine/src/split && nvcc -std=c++17 -O3 -arch=sm_75 --use_fast_math --expt-relaxed-constexpr \
//            -DFNX_NCARD=4 -DFNX_ARCH=75 -DFNX_27B=0 -Isrc -I../../include \
//            -o /tmp/ring_sum_bench tools/ring_sum_bench.cu
//   run:   /tmp/ring_sum_bench [T] [reps]            # the ring, as prod runs it
//          FNX_BFLY=1 /tmp/ring_sum_bench [T] [reps] # the two-hop butterfly
#include <cstdlib>
#include <cstdio>
#include <vector>

#include "../src/kernels_all.cu"

using namespace fnx;

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(_e)); std::exit(1); } } while (0)

namespace rb {

struct Card {
    Ring r;
    int* ctl = nullptr;
    float* x = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
};

}  // namespace rb

int main(int argc, char** argv) {
    using namespace rb;
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 100;
    if (T < 1 || T > MAXT || reps < 1 || reps > 200) { std::fprintf(stderr, "T 1..%d, reps 1..200\n", MAXT); return 1; }

    // the peer edges, enabled the way the engine enables them
    bool edge[NCARD][NCARD] = {};
    for (int i = 0; i < NCARD; ++i) {
        CK(cudaSetDevice(i));
        for (int j = 0; j < NCARD; ++j) {
            if (i == j) continue;
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, i, j));
            if (!can) continue;
            cudaError_t pe = cudaDeviceEnablePeerAccess(j, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else if (pe != cudaSuccess) continue;
            edge[i][j] = true;
        }
    }
    bool ring_ok = true, fullmesh = true;
    for (int c = 0; c < NCARD; ++c) {
        if (!edge[c][(c + 1) % NCARD] || !edge[(c + 1) % NCARD][c]) ring_ok = false;
        for (int d = 0; d < NCARD; ++d) if (c != d && !edge[c][d]) fullmesh = false;
    }
    bool bfly_ok = NCARD == 4;
    for (int c = 0; c < NCARD && bfly_ok; ++c) {
        const int np = NCARD - 1 - c, pp = c ^ 1;
        if (!edge[c][np] || !edge[np][c] || !edge[c][pp] || !edge[pp][c]) bfly_ok = false;
    }
    std::printf("edges: ring_ok=%d fullmesh=%d bfly_ok=%d; T=%d, reps=%d\n", ring_ok, fullmesh, bfly_ok, T, reps);
    if (!ring_ok) return 1;

    std::vector<Card> cb(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        Card& b = cb[c];
        CK(cudaStreamCreateWithFlags(&b.st, cudaStreamNonBlocking));
        CK(cudaEventCreate(&b.e0)); CK(cudaEventCreate(&b.e1));
        CK(cudaMalloc(&b.ctl, 2 * sizeof(int)));
        CK(cudaMemset(b.ctl, 0, 2 * sizeof(int)));
        CK(cudaMalloc((void**) &b.r.in, ring_in_words(MAXT) * sizeof(unsigned long long)));
        CK(cudaMemset(b.r.in, 0, ring_in_words(MAXT) * sizeof(unsigned long long)));
        CK(cudaMalloc((void**) &b.r.ag, ring_ag_words(MAXT) * sizeof(unsigned long long)));
        CK(cudaMemset(b.r.ag, 0, ring_ag_words(MAXT) * sizeof(unsigned long long)));
        CK(cudaMalloc(&b.r.err, sizeof(unsigned)));
        CK(cudaMemset(b.r.err, 0, sizeof(unsigned)));
        CK(cudaMalloc((void**) &b.r.pk, (size_t) 4 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long)));
        CK(cudaMemset(b.r.pk, 0, (size_t) 4 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long)));
        CK(cudaMalloc(&b.x, (size_t) T * N * sizeof(float)));
        CK(cudaMemset(b.x, 0, (size_t) T * N * sizeof(float)));
        b.r.card = c;
        b.r.rows = MAXT;
        b.r.f32 = false;
        b.r.onehop = false;      // the one-hop kernels dereference every pair: this box is not a full mesh
        b.r.peer = false;
        b.r.bfly = bfly_ok && b.r.pk != nullptr && !b.r.f32;
        // card c's own value: (c+1) in every element, so the finished sum is 1+2+3+4
        std::vector<float> h((size_t) T * N, (float) (c + 1));
        CK(cudaMemcpy(b.x, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int c = 0; c < NCARD; ++c) {
        cb[c].r.next_in = cb[(c + 1) % NCARD].r.in;
        cb[c].r.next_ag = cb[(c + 1) % NCARD].r.ag;
        for (int d = 0; d < NCARD; ++d) {
            cb[c].r.peer_in[d] = cb[d].r.in;
            cb[c].r.peer_pk[d] = cb[d].r.pk;
        }
    }
    std::printf("sum path: %s\n", (bfly_ok && cb[0].r.bfly && std::getenv("FNX_BFLY")) ? "butterfly (k_ring_bfl)" : "ring (k_ring)");

    auto one = [&](int call, int c) {
        CK(cudaSetDevice(c));
        ring_sum(cb[c].r, cb[c].x, T, (const unsigned*) (cb[c].ctl + 1), call, cb[c].st);
    };

    // (1) latency of a single sum: all four launch, then everyone waits
    {
        double worst_total = 0, acc = 0;
        const int n = std::min(reps, 40);
        for (int rep = 0; rep < n; ++rep) {
            double worst = 0;
            for (int c = 0; c < NCARD; ++c) { CK(cudaSetDevice(c)); cudaEventRecord(cb[c].e0, cb[c].st); }
            for (int c = 0; c < NCARD; ++c) one(rep, c);
            for (int c = 0; c < NCARD; ++c) { CK(cudaSetDevice(c)); cudaEventRecord(cb[c].e1, cb[c].st); }
            for (int c = 0; c < NCARD; ++c) {
                CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cb[c].st));
                float ms; CK(cudaEventElapsedTime(&ms, cb[c].e0, cb[c].e1));
                worst = std::max(worst, (double) ms);
            }
            acc += worst; worst_total = std::max(worst_total, worst);
        }
        std::printf("  one window sum: mean %6.1f us, worst %6.1f us   -> x48 layers x 2 sums = %5.2f ms a round\n",
                    acc / n * 1e3, worst_total * 1e3, acc / n * 1e3 * 96 / 1e3);
    }

    // (2) pipelined: a chain of sums queued on every card, the way 48 layers put them back to back
    {
        for (int c = 0; c < NCARD; ++c) { CK(cudaSetDevice(c)); cudaEventRecord(cb[c].e0, cb[c].st); }
        for (int rep = 0; rep < reps; ++rep)
            for (int c = 0; c < NCARD; ++c) one(rep, c);
        for (int c = 0; c < NCARD; ++c) { CK(cudaSetDevice(c)); cudaEventRecord(cb[c].e1, cb[c].st); }
        double worst = 0;
        for (int c = 0; c < NCARD; ++c) {
            CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(cb[c].st));
            float ms; CK(cudaEventElapsedTime(&ms, cb[c].e0, cb[c].e1));
            worst = std::max(worst, (double) ms);
        }
        std::printf("  pipelined sums: %6.1f us per sum (slowest card) -> %5.2f ms a round for 96 of them\n",
                    worst / reps * 1e3, worst / reps * 1e3 * 96 / 1e3);
    }

    // (3) did the values actually cross? every card must hold the same finished sum
    {
        std::vector<float> h((size_t) T * N, 0.f);
        CK(cudaSetDevice(0));
        CK(cudaMemcpy(h.data(), cb[0].x, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        unsigned err = 0;
        CK(cudaMemcpy(&err, cb[0].r.err, sizeof(unsigned), cudaMemcpyDeviceToHost));
        std::printf("  card 0's sum: first values %.2f %.2f %.2f, last %.2f (expect 10: 1+2+3+4), ring err bits 0x%x\n",
                    h[0], h[1], h[2], h[h.size() - 1], err);
    }
    return 0;
}
