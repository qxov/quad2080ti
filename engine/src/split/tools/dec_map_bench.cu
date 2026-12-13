// /tmp/fx/decdense/map_bench2.cu - the decode round's per-layer launches, priced on the tree's own kernels with the
// prod per-card shapes (FNX_NCARD=4, Flash-Next: N=2560 D=10240 LR=320, nk=4 nv=12 HS=128, NQH=24 NKVH=2 HD=256,
// FF slice 160, NEXP=512 TOPK=10, 12 attention layers of 48, MAXT=16).
//
// Every weight set is allocated in `copies` distinct instances and cycled across reps, so a launch streams its
// weights from DRAM the way prod does (the expert GEMVs between reads leave nothing L2-hot).
// The K/V + pooled-QSA pool uses the real page layout (kvp_slot/kvp_page of kernels.hpp): a page holds 48 blocks,
// 13 slots (12 attention layers + the draft layer), int8 K/V rows with their f16 scales, then the 48 pooled keys.
// The cross-card arms (ring_sum, att_merge) run self-looped on one card: they measure the kernel's own work with
// the peer's words already there, NOT the NVLink hop. Labelled LOCALLY in the output.
//
// build (dickpic, DEC-DENSE/engine/src/split):
//   nice -19 nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math -expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 \
//     -Isrc -Itools -I../../include /tmp/fx/decdense/map_bench2.cu -o /tmp/fx/decdense/map_bench2 -lcudart
// run:  CUDA_VISIBLE_DEVICES=2 flock /tmp/fx/gpu_bench.lock nice -19 /tmp/fx/decdense/map_bench2 [reps] [ctx] [ctx_attn]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#include "kernels_all.cu"

using namespace fnx;

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static std::mt19937 rng(20261213);
static float frand(float lo, float hi) { return lo + (hi - lo) * ((float) rng() / 4294967295.0f); }

// a Q8_0 weight matrix in the split layout: int8 q [rows][cols], f16 d [rows][cols/32]
struct QW {
    int rows = 0, cols = 0;
    std::vector<Q8S> w;
    void init(int r, int c, int copies) {
        rows = r; cols = c;
        std::vector<int8_t> hq((size_t) r * c);
        std::vector<uint16_t> hd((size_t) r * (c / 32));
        std::uniform_int_distribution<int> qb(-127, 127);
        for (auto& v : hq) v = (int8_t) qb(rng);
        for (auto& v : hd) v = 0x3800;
        w.resize(copies);
        for (int i = 0; i < copies; ++i) {
            CK(cudaMalloc((void**) &w[i].q, hq.size()));
            CK(cudaMalloc((void**) &w[i].d, hd.size() * 2));
            CK(cudaMemcpy(w[i].q, hq.data(), hq.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w[i].d, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice));
        }
    }
    double bytes() const { return (double) rows * cols + (double) rows * (cols / 32) * 2; }
};

// q8_1 activation rows with their split twin registered (what the engine keeps for every activation buffer)
struct Act {
    block_q8_1* q = nullptr;
    int8_t* tq = nullptr;
    float* td = nullptr;
    void init(int cols, int rows) {
        const int nb = cols / 32;
        CK(cudaMalloc((void**) &q, sizeof(block_q8_1) * nb * rows));
        std::vector<block_q8_1> h((size_t) nb * rows);
        for (auto& blk : h) {
            float amax = 1.f;
            for (int j = 0; j < 32; ++j) { blk.qs[j] = (int8_t) (int) frand(-90.f, 90.f); amax = std::max(amax, std::abs((float) blk.qs[j])); }
            blk.GGML_COMMON_AGGR_S.d = __float2half(127.0f / amax);
            blk.GGML_COMMON_AGGR_S.s = 0;
        }
        CK(cudaMemcpy(q, h.data(), h.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**) &tq, (size_t) cols * rows));
        CK(cudaMalloc((void**) &td, (size_t) nb * rows * 4));
        std::vector<int8_t> ht((size_t) cols * rows);
        std::vector<float> hf((size_t) nb * rows);
        for (size_t r = 0; r < (size_t) rows; ++r)
            for (int b = 0; b < nb; ++b) {
                for (int j = 0; j < 32; ++j) ht[r * cols + b * 32 + j] = h[r * nb + b].qs[j];
                hf[r * nb + b] = __half2float(h[r * nb + b].GGML_COMMON_AGGR_S.d);
            }
        CK(cudaMemcpy(tq, ht.data(), ht.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(td, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        q8_twins().push_back({(const char*) q, sizeof(block_q8_1) * nb * rows, tq, td});
    }
};

static cudaEvent_t e0, e1;
static int g_reps = 60;

// name | us/launch | launches priced | GB/s at those bytes | blocks of the launch
template <class F>
static double bench(const char* name, double bytes, int launches, int blocks, F&& f) {
    f(0);
    cudaError_t le = cudaGetLastError();
    if (le) { printf("  %-36s LAUNCH ERR %s\n", name, cudaGetErrorString(le)); return 0; }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int r = 0; r < g_reps; ++r) f(r & 1);   // the lambda arg is the weight-copy index (all sets have 2 copies)
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = ms * 1e3 / g_reps;
    printf("  %-36s %9.2f us  %2d ln %6d blk %8.1f GB/s\n", name, us, launches, blocks, bytes / (us * 1e3));
    return us;
}

// the real page layout, filled with plausible int8 K/V rows + f16 scales + f16 pooled keys
struct Pool {
    uint16_t* base = nullptr;      // halves, as the engine's b.pool
    int pages = 0;
    size_t page_halves = 0;
    int* pt = nullptr;             // identity page table
    KvPages g;
    size_t k_off = 0, v_off = 0;   // halves into a slot
    void init(int ctx_pos, int copies_hint) {
        page_halves = kvp_page(0);
        pages = ctx_pos / KVP_POS + 2;
        CK(cudaMalloc(&base, page_halves * 2 * pages));
        // one page of pattern, copied over the whole pool
        std::vector<uint16_t> hp(page_halves);
        std::uniform_int_distribution<int> qb(-127, 127);
        for (size_t i = 0; i < page_halves; ++i) hp[i] = 0x3c00;                    // f16 1.0 (pooled keys, scales)
        int8_t* q8 = reinterpret_cast<int8_t*>(hp.data());
        const size_t nrows = (size_t) kvp_rows(0) * NKVH * HD;                      // int8 K rows of one slot
        for (size_t i = 0; i < nrows; ++i) q8[i] = (int8_t) qb(rng);                // K rows
        for (size_t i = 0; i < nrows; ++i) q8[nrows + i] = (int8_t) qb(rng);        // V rows: after K + its scales
        const size_t ksc = (size_t) kvp_rows(0) * NKVH * HD / 2;                    // K scales follow the K rows
        for (size_t i = 0; i < (size_t) kvp_rows(0) * NKVH * HD / KV8_GROUP; ++i) hp[ksc + i] = 0x3c00;
        const size_t vbase = ksc + (size_t) kvp_rows(0) * NKVH * HD / KV8_GROUP;
        int8_t* v8 = reinterpret_cast<int8_t*>(hp.data());
        for (size_t i = 0; i < nrows; ++i) v8[(vbase + i) * 2] = (int8_t) qb(rng);
        for (int p = 0; p < pages; ++p)
            CK(cudaMemcpy(base + p * page_halves, hp.data(), page_halves * 2, cudaMemcpyHostToDevice));
        std::vector<int> hpt(pages + 2);
        for (int i = 0; i < (int) hpt.size(); ++i) hpt[i] = i;
        CK(cudaMalloc(&pt, hpt.size() * sizeof(int)));
        CK(cudaMemcpy(pt, hpt.data(), hpt.size() * sizeof(int), cudaMemcpyHostToDevice));
        g.pt = pt;
        g.page = page_halves;
        g.rows = kvp_rows(0);
        g.q8 = 1;
        k_off = 0;
        v_off = kvp_rows_halves(0, true);
    }
    double bytes() const { return (double) page_halves * 2 * pages; }
};

// fill a ring/att mailbox buffer so every tagged word is already there (the local floor of an exchange)
static void prefill(void* p, size_t words, unsigned tag) {
    std::vector<uint64_t> h(words, ((uint64_t) tag << 32) | 0x3c003c00ull);
    CK(cudaMemcpy(p, h.data(), words * 8, cudaMemcpyHostToDevice));
}

// the row-start position cell: kernels read pos0[t] for every row t, so all MAXT rows get the value
static void set_pos0(int* pos0, int v) {
    int tab[MAXT];
    for (int i = 0; i < MAXT; ++i) tab[i] = v;
    CK(cudaMemcpy(pos0, tab, (size_t) MAXT * 4, cudaMemcpyHostToDevice));
}

int main(int argc, char** argv) {
    g_reps = argc > 1 ? atoi(argv[1]) : 40;
    const int ctx = argc > 2 ? atoi(argv[2]) : 130000;      // the QSA arms' position
    const int ctxa = argc > 3 ? atoi(argv[3]) : 24000;      // the attention arms' position (its cost is ctx-flat: 512 cells)
    CK(cudaSetDevice(0));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("device %s SMs=%d L2=%d MB reps=%d ctx=%d ctx_attn=%d\n", p.name, p.multiProcessorCount, p.l2CacheSize >> 20, g_reps, ctx, ctxa);
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    const int ffs = FF_CARD_MAX;                       // 160: this card's expert FF slice
    const int nv = NVH / NCARD, nk = khead_count(NCARD, 0), ch = (2 * nk + nv) * HS;   // 12, 4, 2560
    const int nq_own = NQH / NCARD;                    // 6 heads of output this card keeps

    float* bigout;                                     // dense GEMV output rows
    CK(cudaMalloc(&bigout, (size_t) MAXT * 65536 * 4));

    // ------------------------------------------------------------------ weights
    QW w_out, w_ssm, w_wo, w_qkvz, w_q, w_k, w_v, w_hcd, w_hcu, w_ple, w_shgu;
    w_out.init(62080, N, 1);                  // this card's vocabulary slice (grid 1940)
    w_ssm.init(N, nv * HS, 2);                // ssm_out [2560][1536] (grid 320)
    w_wo.init(N, nq_own * HD, 2);             // attn_output slice [2560][1536]
    w_qkvz.init((2 * nk + 2 * nv) * HS, N, 2);// qkvz rows 4096 x 2560 (grid 256 + the 24 ab rows)
    w_q.init(NQH * 2 * HD, N, 2);             // 12288 x 2560: every card projects every head
    w_k.init(NKVH * HD, N, 2);                // 512 x 2560
    w_v.init(NKVH * HD, N, 2);
    w_hcd.init(LR, D, 2);                     // hc down 320 x 10240
    w_hcu.init(D, LR, 2);                     // hc up 10240 x 320
    w_ple.init(N, N, 2);                      // ple_key / ple_value
    w_shgu.init(2 * ffs, N, 2);               // the shared expert's gate|up, fused into the router launch

    Act axq;                                  // the hc read's mixed, as q8_1 (what every dense GEMV reads)
    axq.init(N, MAXT);
    Act agdn;                                 // gdn_core's output: q8_1 rows of nv*HS
    agdn.init(nv * HS, MAXT);
    Act aatt;                                 // the attention output quantized for wo
    aatt.init(nq_own * HD, MAXT);

    std::vector<float> hz((size_t) MAXT * D, 0.f);
    for (auto& v : hz) v = frand(-1.f, 1.f);
    float *R, *bo, *inj, *wnorm, *mixed, *inject, *scratch, *q8buf;
    unsigned* err;
    CK(cudaMalloc(&R, (size_t) MAXT * D * 4));
    CK(cudaMemcpy(R, hz.data(), (size_t) MAXT * D * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&bo, (size_t) MAXT * N * 4));
    CK(cudaMalloc(&inj, (size_t) MAXT * HC * 4));
    CK(cudaMalloc(&wnorm, D * 4));
    CK(cudaMemset(wnorm, 0x3c, D * 4));
    CK(cudaMalloc(&mixed, (size_t) MAXT * N * 4));
    CK(cudaMemset(mixed, 0x3c, (size_t) MAXT * N * 4));
    CK(cudaMalloc(&inject, (size_t) MAXT * HC * 4));
    CK(cudaMalloc(&scratch, hc_scratch_floats(MAXT) * 4));
    CK(cudaMemset(scratch, 0, hc_scratch_floats(MAXT) * 4));
    CK(cudaMalloc(&err, 16));
    CK(cudaMemset(err, 0, 16));
    CK(cudaMalloc(&q8buf, q8_1_bytes(N) * MAXT));
    CK(cudaMemset(q8buf, 0, q8_1_bytes(N) * MAXT));
    {   // the hc read's q8 twin, as the engine registers b.xq
        int8_t* tq; float* td;
        CK(cudaMalloc((void**) &tq, (size_t) N * MAXT));
        CK(cudaMalloc((void**) &td, (size_t) (N / 32) * MAXT * 4));
        q8_twins().push_back({(const char*) q8buf, q8_1_bytes(N) * MAXT, tq, td});
    }
    const int hcgrid = hc_prepare(scratch, 0);
    printf("hc grid=%d\n", hcgrid);

    uint16_t* w_inj;
    CK(cudaMalloc(&w_inj, (size_t) HC * D * 2));
    CK(cudaMemset(w_inj, 0x3c, (size_t) HC * D * 2));

    // the bf16 indexer projection, its pooled keys and the score/select pair
    uint16_t *idxwq, *idxwk;
    CK(cudaMalloc(&idxwq, (size_t) QSA_HEADS * QSA_KEY * N * 2));
    CK(cudaMalloc(&idxwk, (size_t) QSA_KEY * N * 2));
    CK(cudaMemset(idxwq, 0x3c, (size_t) QSA_HEADS * QSA_KEY * N * 2));
    CK(cudaMemset(idxwk, 0x3c, (size_t) QSA_KEY * N * 2));
    float *idx_y, *idx_qn, *idx_kn, *idx_q, *scores, *ring;
    CK(cudaMalloc(&idx_y, (size_t) MAXT * (QSA_HEADS * QSA_KEY + QSA_KEY) * 4));
    CK(cudaMalloc(&idx_qn, QSA_KEY * 4));
    CK(cudaMalloc(&idx_kn, QSA_KEY * 4));
    CK(cudaMemset(idx_qn, 0x3c, QSA_KEY * 4));
    CK(cudaMemset(idx_kn, 0x3c, QSA_KEY * 4));
    CK(cudaMalloc(&idx_q, (size_t) MAXT * QSA_HEADS * QSA_KEY * 4));
    CK(cudaMalloc(&scores, (size_t) MAXT * 65536 * 4));
    CK(cudaMalloc(&ring, (size_t) 4096 * QSA_KEY * 2));
    int* cells;
    CK(cudaMalloc(&cells, (size_t) MAXT * qsa_maxsel() * 4));
    int* ncells;
    CK(cudaMalloc(&ncells, MAXT * 4));
    int* pos0;   // per-row start positions: kernels index pos0[t], t < MAXT
    CK(cudaMalloc(&pos0, (size_t) MAXT * 4));
    unsigned* ssel;   // the split select's scratch and its error cell
    CK(cudaMalloc(&ssel, (size_t) MAXT * QSP_SCRATCH * 4));
    CK(cudaMemset(ssel, 0, (size_t) MAXT * QSP_SCRATCH * 4));
    unsigned* serr;
    CK(cudaMalloc(&serr, 4));
    CK(cudaMemset(serr, 0, 4));

    // the K/V + pooled pool with the real page layout: one for the QSA arms (ctx), one for the attention arms (ctxa)
    Pool pq, pa;
    pq.init(ctx, 1);
    pa.init(ctxa, 1);
    printf("pool ctx=%d pages=%d bytes=%.1f MB; pool ctx_attn=%d pages=%d bytes=%.1f MB\n",
           ctx, pq.pages, pq.bytes() / 1e6, ctxa, pa.pages, pa.bytes() / 1e6);
    Rope base;
    base.base = 1e7f;
    uint16_t *kc, *vc, *pooled;
    kc = pa.base + pa.k_off;                          // layer slot 0 of every page
    vc = pa.base + pa.v_off;
    pooled = pq.base + 2 * kvp_rows_halves(0, true);  // slot 0's pooled keys
    {
        int p0 = ctxa - 1;
        set_pos0(pos0, p0);
        // the attention arms need a real selection over the attention pool
        qsa_proj(idxwq, idxwk, mixed, idx_y, MAXT, nullptr);
        k_idx_prep_pool<<<dim3(MAXT, QSA_HEADS + 2), QSA_DIM>>>(idx_y, idx_qn, idx_kn, (__half*) ring, 4096, idx_q,
                                                                (__half*) pooled, pa.g, pos0, 1e-6f, base);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
    }

    // GDN buffers (card 0's slice: 4 key heads, 12 value heads)
    float *qkvz, *abw, *abf, *ghist, *convw, *gdt, *ga, *gnw, *S, *gscratch, *snap, *hsnap, *y32;
    int* vmap;
    CK(cudaMalloc(&qkvz, (size_t) MAXT * ((2 * nk + nv) * HS + nv * HS) * 4));
    CK(cudaMalloc(&abw, (size_t) 2 * nv * N * 4));            // the f32 alpha|beta rows
    CK(cudaMemset(abw, 0x3e, (size_t) 2 * nv * N * 4));
    CK(cudaMalloc(&abf, (size_t) MAXT * 2 * nv * 4));
    CK(cudaMalloc(&ghist, (size_t) 2 * 3 * ch * 4));
    CK(cudaMemset(ghist, 0, (size_t) 2 * 3 * ch * 4));
    CK(cudaMalloc(&convw, (size_t) ch * 4 * 4));
    CK(cudaMemset(convw, 0x3c, (size_t) ch * 4 * 4));
    CK(cudaMalloc(&gdt, nv * 4));
    CK(cudaMalloc(&ga, nv * 4));
    CK(cudaMemset(gdt, 0x3c, nv * 4));
    CK(cudaMemset(ga, 0x3c, nv * 4));
    CK(cudaMalloc(&gnw, HS * 4));
    CK(cudaMemset(gnw, 0x3c, HS * 4));
    CK(cudaMalloc(&S, (size_t) nv * HS * HS * 4));
    CK(cudaMemset(S, 0x3c, (size_t) nv * HS * HS * 4));
    CK(cudaMalloc(&gscratch, gdn_scratch_floats(nv) * 4));
    CK(cudaMemset(gscratch, 0, gdn_scratch_floats(nv) * 4));
    CK(cudaMalloc(&snap, (size_t) (MAXT - 1) * nv * HS * HS * 4));
    CK(cudaMalloc(&hsnap, (size_t) MAXT * 3 * ch * 4));
    CK(cudaMalloc(&y32, (size_t) MAXT * nv * HS * 4));
    int* gctl;
    CK(cudaMalloc(&gctl, 2 * 4));
    int ctlv[2] = {ctx - 1, 0};
    CK(cudaMemcpy(gctl, ctlv, 8, cudaMemcpyHostToDevice));
    std::vector<int> hv(nv);
    for (int i = 0; i < nv; ++i) hv[i] = (i % nk) | ((i / nk) == 0 ? 1 << 8 : 0);
    CK(cudaMalloc(&vmap, nv * 4));
    CK(cudaMemcpy(vmap, hv.data(), nv * 4, cudaMemcpyHostToDevice));

    // the router and its job lists
    float* routef; uint16_t* routeb;
    CK(cudaMalloc(&routef, (size_t) (NEXP + 1) * N * 4));
    CK(cudaMalloc(&routeb, (size_t) (NEXP + 1) * N * 2));
    {
        std::vector<float> hf((size_t) (NEXP + 1) * N);
        for (auto& v : hf) v = frand(-0.05f, 0.05f);
        CK(cudaMemcpy(routef, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        std::vector<uint16_t> hb(hf.size());
        for (size_t i = 0; i < hf.size(); ++i) hb[i] = __half_as_ushort(__float2half_rn(hf[i]));
        CK(cudaMemcpy(routeb, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    }
    float* logits; CK(cudaMalloc(&logits, (size_t) MAXT * (NEXP + 1) * 4));
    int* topi; CK(cudaMalloc(&topi, MAXT * TOPK * 4));
    float* topw; CK(cudaMalloc(&topw, MAXT * TOPK * 4));
    Job* jobs_gu; CK(cudaMalloc(&jobs_gu, MAXT * TOPK * sizeof(Job)));
    Job* jobs_dn; CK(cudaMalloc(&jobs_dn, MAXT * TOPK * sizeof(Job)));
    int* njobs; CK(cudaMalloc(&njobs, 8));
    CK(cudaMemset(njobs, 0, 8));
    float* sh_out; CK(cudaMalloc(&sh_out, (size_t) MAXT * 2 * ffs * 4));

    // attention buffers
    float *qg, *kf, *vf, *att_out, *att_scratch;
    CK(cudaMalloc(&qg, (size_t) MAXT * NQH * 2 * HD * 4));
    CK(cudaMemset(qg, 0x3c, (size_t) MAXT * NQH * 2 * HD * 4));
    CK(cudaMalloc(&kf, (size_t) MAXT * NKVH * HD * 4));
    CK(cudaMalloc(&vf, (size_t) MAXT * NKVH * HD * 4));
    CK(cudaMemset(kf, 0x3c, (size_t) MAXT * NKVH * HD * 4));
    CK(cudaMemset(vf, 0x3c, (size_t) MAXT * NKVH * HD * 4));
    CK(cudaMalloc(&att_out, (size_t) MAXT * ATT_ROWS * NQH * HD * 4));
    CK(cudaMalloc(&att_scratch, attn_scratch_floats(NQH) * 4));
    CK(cudaMemset(att_scratch, 0, attn_scratch_floats(NQH) * 4));
    float* part_local;                                  // the merge's per-head partials (attn keeps them in scratch)
    CK(cudaMalloc(&part_local, (size_t) MAXT * NQH * (HD + 2) * 4));

    // the exchanges: self-looped ring and attention merge (local work only, the peer's words pre-filled)
    Ring rk{};
    rk.card = 0;
    rk.rows = MAXT;
    CK(cudaMalloc(&rk.in, ring_in_words(MAXT) * 8));
    CK(cudaMalloc(&rk.ag, ring_ag_words(MAXT) * 8));
    rk.next_in = rk.in; rk.next_ag = rk.ag;             // self loop
    rk.err = err;
    for (int c = 0; c < NCARD; ++c) rk.peer_in[c] = rk.in;
    AttRing ar{};
    ar.card = 0;
    CK(cudaMalloc(&ar.in, att_ring_words() * 8));
    ar.next_in = ar.in;
    for (int c = 0; c < NCARD; ++c) ar.peer_in[c] = ar.in;
    ar.err = err;
    unsigned* tagp; CK(cudaMalloc(&tagp, 4));
    unsigned tv = 256;   // kernel tag = tagp*256 + call + 1 = 256*256 + 7 + 1, matches the prefill below
    CK(cudaMemcpy(tagp, &tv, 4, cudaMemcpyHostToDevice));
    float* ring_x; CK(cudaMalloc(&ring_x, (size_t) MAXT * N * 4));
    CK(cudaMemset(ring_x, 0x3c, (size_t) MAXT * N * 4));
    RingMoe rm;
    rm.part = ring_x; rm.topw = topw; rm.logits = logits;
    // PLE buffers
    float *ple_key, *ple_val, *ple_hist, *ple_hsnap, *plenk, *plenq, *plenc, *pleconv;
    CK(cudaMalloc(&ple_key, (size_t) 3 * MAXT * D * 4));   // key + 2 * MAXT * D ple_post scratch
    CK(cudaMalloc(&ple_val, (size_t) MAXT * N * 4));
    CK(cudaMemset(ple_key, 0x3c, (size_t) 3 * MAXT * D * 4));
    CK(cudaMemset(ple_val, 0x3c, (size_t) MAXT * N * 4));
    CK(cudaMalloc(&ple_hist, (size_t) 9 * D * 4));
    CK(cudaMemset(ple_hist, 0, (size_t) 9 * D * 4));
    CK(cudaMalloc(&ple_hsnap, (size_t) MAXT * 9 * D * 4));
    // k_ple_gate indexes nk[c*N+i] with c = blockIdx.x < HC (4), not PLE_ORDERS (3)
    CK(cudaMalloc(&plenk, (size_t) HC * N * 4));
    CK(cudaMalloc(&plenq, (size_t) HC * N * 4));
    CK(cudaMalloc(&plenc, (size_t) HC * N * 4));
    CK(cudaMalloc(&pleconv, (size_t) PLE_ORDERS * PLE_HEADS * PLE_DIM * 4));
    CK(cudaMemset(plenk, 0x3c, (size_t) HC * N * 4));
    CK(cudaMemset(plenq, 0x3c, (size_t) HC * N * 4));
    CK(cudaMemset(plenc, 0x3c, (size_t) HC * N * 4));
    CK(cudaMemset(pleconv, 0x3c, (size_t) PLE_ORDERS * PLE_HEADS * PLE_DIM * 4));
    float *q_norm, *k_norm;
    CK(cudaMalloc(&q_norm, NQH * HD * 4));
    CK(cudaMalloc(&k_norm, NKVH * HD * 4));
    CK(cudaMemset(q_norm, 0x3c, NQH * HD * 4));
    CK(cudaMemset(k_norm, 0, NKVH * HD * 4));
    float* best_v; int* best_i; unsigned long long* am_keys;
    CK(cudaMalloc(&best_v, MAXT * 4));
    CK(cudaMalloc(&best_i, MAXT * 4));
    CK(cudaMalloc(&am_keys, MAXT * 8));
    CK(cudaMemset(am_keys, 0, MAXT * 8));

    printf("\n== per-round singletons (once a round) ==\n");
    bench("lm head 62080x2560 q8s", w_out.bytes(), 1, (w_out.rows + 8 * 4 - 1) / 32,
          [&](int) { q8s_gemv(w_out.w[0], w_out.rows, w_out.cols, axq.q, bigout, 65536, 1, nullptr); });
    bench("lm head 62080x2560 T=16", w_out.bytes(), 1, (w_out.rows + 8 - 1) / 8,
          [&](int) { q8s_gemv(w_out.w[0], w_out.rows, w_out.cols, axq.q, bigout, 65536, 16, nullptr); });
    bench("argmax 62080 T=16", (double) 62080 * 4, 1, 0,
          [&](int) { argmax(bigout, 62080, 16, 0, best_v, best_i, am_keys, err, nullptr); });
    bench("ple_key/value 2560x2560 x2", 2 * w_ple.bytes(), 2, 2 * (w_ple.rows / 8), [&](int c) {
        for (int i = 0; i < 2; ++i) q8s_gemv(w_ple.w[c], w_ple.rows, w_ple.cols, axq.q, bigout, 65536, 1, nullptr);
    });
    bench("ple_post T=16", (double) D * 16 * 4 * 4, 2, 0, [&](int) {
        ple_post(R, ple_key, ple_val, plenk, plenq, plenc, pleconv, ple_hist, ple_hsnap, 16, 1e-6f, nullptr,
                 ple_key + (size_t) MAXT * D);
    });
    bench("hc_write T=16", (double) D * 16 * 4 * 2, 1, (D + 255) / 256 * 16, [&](int) { hc_write(R, bo, inj, 16, nullptr); });

    for (int T : {1, 3, 5, 16}) {
        printf("\n================ T=%d ================\n", T);
        int p0 = ctx - T;
        set_pos0(pos0, p0);
        const int64_t nvq = ((int64_t) (p0 + T)) / QSA_POOL;

        // hc read: as prod (640 shape, split into 2 launches + the q8_1 quantize for T<=8; one launch with an
        // in-kernel q8 tail for T>8). 2 calls per layer.
        bench("hc_read (as prod, +q8)", w_hcd.bytes() + w_hcu.bytes() + (double) HC * D * 2, 1, hcgrid,
              [&](int c) { hc_read(R, bo, inj, wnorm, w_hcd.w[c], w_hcu.w[c], w_inj, 1e-6f, mixed, inject, scratch, err, T, nullptr, q8buf); });

        // ---- the 36 recurrent layers
        bench("qkvz+ab q8s_f32 4096x2560+f32", w_qkvz.bytes() + (double) 2 * nv * N * 4, 1,
              2 * nv + (w_qkvz.rows + 8 * (T <= 4 ? 2 : 1) - 1) / (8 * (T <= 4 ? 2 : 1)),
              [&](int c) { q8s_gemv_f32(w_qkvz.w[c], w_qkvz.rows, w_qkvz.cols, axq.q, qkvz, abw, mixed, abf, 2 * nv, T, nullptr); });
        bench("gdn_core nv=12 nk=4", (double) nv * HS * HS * 4 * 2, 1, 0, [&](int) {
            gdn_core(qkvz, abf, ghist, convw, gdt, ga, gnw, S, agdn.q, gctl, gscratch, snap, hsnap, nk, nv, vmap, T, 1e-6f, nullptr, y32);
        });
        bench("ssm_out 2560x1536 q8s", w_ssm.bytes(), 1, w_ssm.rows / 8, [&](int c) {
            q8s_gemv(w_ssm.w[c], w_ssm.rows, w_ssm.cols, axq.q, bigout, 65536, T, nullptr);
        });

        // ---- the 12 attention layers
        bench("idx_proj bf16 640x2560", (double) (QSA_HEADS + 1) * QSA_KEY * N * 2, 1, (QSA_ROWS + 7) / 8,
              [&](int) { qsa_proj(idxwq, idxwk, mixed, idx_y, T, nullptr); });
        bench("idx_prep_pool", (double) T * (QSA_HEADS + 2) * QSA_KEY * 4, 1, T * (QSA_HEADS + 2), [&](int) {
            k_idx_prep_pool<<<dim3(T, QSA_HEADS + 2), QSA_DIM>>>(idx_y, idx_qn, idx_kn, (__half*) ring, 4096, idx_q,
                                                                (__half*) pooled, pq.g, pos0, 1e-6f, base);
        });
        bench("idx_score (nv pools)", (double) nvq * QSA_DIM * 2 * T, 1, (65536 + 255) / 256 * T, [&](int) {
            k_idx_score<<<dim3((65536 + 255) / 256, T), 256>>>(idx_q, (const __half*) pooled, pq.g, scores, 65536, pos0, LaneRows{});
        });
        bench("idx_select", (double) nvq * 4 * T, 1, T, [&](int) {
            k_idx_select<<<T, QSA_SEL_THREADS>>>(scores, cells, ncells, 65536, pos0, 0, LaneRows{});
        });
        bench("idx_select_par", (double) nvq * 4 * T, 1, (T <= 4 ? 16 : 68 / T) * T, [&](int) {
            const int G = T <= 4 ? 16 : 68 / T;
            k_idx_select_par<<<dim3(G, T), QSA_SEL_THREADS>>>(scores, cells, ncells, 65536, pos0, 0, LaneRows{}, ssel, serr, G);
        });
        bench("qkv segs 12288+512+512 x2560", w_q.bytes() + w_k.bytes() + w_v.bytes(), 1,
              (w_q.rows + w_k.rows + w_v.rows + 8 * (T <= 4 ? 4 : 1) - 1) / (8 * (T <= 4 ? 4 : 1)), [&](int c) {
            const Q8S ws[3] = {w_q.w[c], w_k.w[c], w_v.w[c]};
            const int rows[3] = {w_q.rows, w_k.rows, w_v.rows};
            float* outs[3] = {bigout, bigout, bigout};
            const int str[3] = {65536, 65536, 65536};
            q8s_gemv_segs(ws, rows, outs, str, 3, N, axq.q, T, nullptr);
        });
        // the attention arms use the ctxa pool: switch the per-row start position once, outside the timed lambdas
        {
            int pa0 = ctxa - T;
            set_pos0(pos0, pa0);
        }
        bench("attn_prep_append", (double) T * (NQH + 2 * NKVH) * HD * 4, 1, (NQH + 2 * NKVH) * T, [&](int) {
            attn_prep_append(qg, kf, vf, q_norm, k_norm, kc, vc, pa.g, 0, T, pos0, 1e-6f, base, nullptr);
        });
        // a real selection over the attention pool so attn() reads 512 cells a row
        {
            int pa0 = ctxa - T;
            set_pos0(pos0, pa0);
            k_idx_select<<<T, QSA_SEL_THREADS>>>(scores, cells, ncells, 65536, pos0, 0, LaneRows{});
            CK(cudaDeviceSynchronize());
        }
        bench("attn_part (512 cells/row)", (double) T * NKVH * 512 * HD * 2, 1, ATT_SPLITS * T * NKVH, [&](int) {
            k_attn_part<<<dim3(ATT_SPLITS, T, NKVH), HD>>>(qg, (__half*) kc, (__half*) vc, pa.g, att_scratch,
                (AttPart*) (att_scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD), NQH, 0, NKVH, 0, pos0, cells, ncells, 0, LaneRows{});
        });
        bench("attn_local", (double) T * NQH * ATT_SPLITS * HD * 4, 1, NQH * T, [&](int) {
            k_attn_local<<<dim3(NQH, T), HD>>>(att_scratch,
                (const AttPart*) (att_scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD), part_local);
        });
        prefill(ar.in, att_ring_words(), (unsigned) (256u * 256u + 7 + 1));   // tag = tag_dev[0]*256 + call + 1
        bench("att_merge LOCALLY (no NVLink)", (double) T * NQH * (HD + 2) * 8, 1, (NQH / NCARD) * T, [&](int) {
            k_att_merge<<<dim3(NQH / NCARD, T), HD>>>(ar, qg, part_local, att_out, T, tagp, 7);
        });
        bench("quantize_q8_1 att 1536", (double) nq_own * HD * T * 4, 1, (nq_own * HD / 32) * T,
              [&](int) { quantize_q8_1(att_out, aatt.q, nq_own * HD, T, nullptr); });
        bench("wo 2560x1536 q8s", w_wo.bytes(), 1, w_wo.rows / 8, [&](int c) {
            q8s_gemv(w_wo.w[c], w_wo.rows, w_wo.cols, aatt.q, bigout, 65536, T, nullptr);
        });

        // ---- both halves
        bench("router_route +shexp bf16", (double) (NEXP + 1) * N * 2 + w_shgu.bytes(), 1,
              (NEXP + 1 + RR_ROWS - 1) / RR_ROWS + (2 * ffs + 8 - 1) / 8, [&](int) {
            router_route(routef, routeb, mixed, logits, T, topi, topw, jobs_gu, jobs_dn, njobs, nullptr,
                         nullptr, -1, nullptr, &w_shgu.w[0], 2 * ffs, axq.q, sh_out, nullptr);
        });
        // ring_sum is not benched here: the single-card self-loop cannot reproduce the cross-card hop.
        // The production price is 16.39 us per launch (96 launches per round), from the CUPTI.
    }
    int ce = 0, hc0 = 0;
    CK(cudaMemcpy(&ce, err, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hc0, ncells, 4, cudaMemcpyDeviceToHost));
    printf("\nerr bits=0x%x n_cells[0]=%d\n", ce, hc0);
    return 0;
}
