// router_bench: anatomy of the decode router launch (k_router_route) and what a split costs.
// One TU with the engine's kernels (src/kernels_all.cu: router_route), synthetic weights at real sizes.
// V1 router_route with the shared expert fused (the prod shape), V2 router_route without it,
// V3 the logits GEMV alone (no tail: no top-10, no jobs, no cache_plan; the engine's 2 warps a row),
// V4 the same GEMV with 4 warps a row + a separate tiny top-10 kernel. Prints per-launch us
// (warm L2) and compares the top-k picks of V1 vs V4. Build (on dickpic):
//   cd ~/projects/quad2080ti/tirex999/STRATA-TP-4/engine/src/split
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//        -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 \
//        -Isrc -Itools -I../../include tools/router_bench.cu -o /tmp/router_bench -lcudart
// Run: /tmp/router_bench [card]
#include "kernels_all.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace fnx {
namespace {

void* dz(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) { std::fprintf(stderr, "router_bench: cudaMalloc(%zu)\n", bytes); std::exit(2); }
    return p;
}

// f32 -> f16 bits on the host
uint16_t f2h(float v) {
    unsigned x;
    std::memcpy(&x, &v, 4);
    const unsigned sgn = x & 0x80000000u;
    const int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    unsigned m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t) (sgn >> 16 | 0x7c00u);
    if (e <= 0) return (uint16_t) (sgn >> 16);
    unsigned h = (unsigned) e << 10 | m >> 13;
    if (m & 0x1000u) ++h;
    return (uint16_t) (sgn >> 16 | h);
}

// the logits GEMV alone (V3/V4): L rows of N floats . x; WPR warps per row, 256-thread blocks
template <int WPR>
__global__ void __launch_bounds__(256) k_rr_gemv_only(const float* __restrict__ W, const float* __restrict__ x,
                                                      float* __restrict__ logits, int L) {
    constexpr int NC = N / 4 / 32 / WPR, RRW = 256 / 32 / WPR;   // rows a block
    const int rw = (threadIdx.x >> 5) / WPR, half = (threadIdx.x >> 5) % WPR, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RRW + rw;
    if (row >= L) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + half * NC * 32;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const float4 w = __ldg(w4 + i * 32 + lane), b = x4[i * 32 + lane];
        a += w.x * b.x + w.y * b.y + w.z * b.z + w.w * b.w;
    }
    a = wsum(a);
    if (lane == 0) logits[row] = a;   // T = 1
}

// a tiny top-10 of the logits (V4's second launch): one warp, the engine tail's pick rule
__global__ void k_rr_top10(const float* __restrict__ logits, int* __restrict__ topi, float* __restrict__ topw) {
    const int lane = threadIdx.x;
    float v[NEXP / 32];
#pragma unroll
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[lane + 32 * i];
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
        if (lane == k) { wk = ek; topi[k] = bi; }
    }
    if (lane < TOPK) topw[lane] = wk / z;
}

double bench(void (*launch)(void*), void* arg, int iters) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    launch(arg);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) launch(arg);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1000.0 / iters;
}

struct Fix {
    float *W, *x, *logits, *topw, *sh_out;
    uint16_t* Wb;   // the same rows raw bf16 (V5)
    int *topi, *njobs;
    Job *gu, *dn;
    int8_t* shq;
    uint16_t* shd;
    block_q8_1* yq;
    Q8S sh{};
};

void l_v1(void* a) {   // the prod shape: router + the shared expert's gate|up fused
    Fix& f = *(Fix*) a;
    router_route(f.W, nullptr, f.x, f.logits, 1, f.topi, f.topw, f.gu, f.dn, f.njobs, nullptr, nullptr, -1, nullptr,
                 &f.sh, 1280, f.yq, f.sh_out, nullptr);
}
void l_v2(void* a) {   // the router alone (no shared expert in the launch)
    Fix& f = *(Fix*) a;
    router_route(f.W, nullptr, f.x, f.logits, 1, f.topi, f.topw, f.gu, f.dn, f.njobs, nullptr, nullptr, -1, nullptr,
                 nullptr, 0, nullptr, nullptr, nullptr);
}
void l_v5(void* a) {   // V1 with bf16 rows (the FNX_RR_BF16 path): half the weight traffic
    Fix& f = *(Fix*) a;
    router_route(f.W, f.Wb, f.x, f.logits, 1, f.topi, f.topw, f.gu, f.dn, f.njobs, nullptr, nullptr, -1, nullptr,
                 &f.sh, 1280, f.yq, f.sh_out, nullptr);
}
void l_v3(void* a) {   // the logits GEMV alone, 2 warps a row like the engine's
    Fix& f = *(Fix*) a;
    constexpr int RRW = 256 / 32 / 2;
    k_rr_gemv_only<2><<<(NEXP + 1 + RRW - 1) / RRW, 256>>>(f.W, f.x, f.logits, NEXP + 1);
}
void l_v4(void* a) {   // GEMV with 4 warps a row + the separate top-10
    Fix& f = *(Fix*) a;
    constexpr int RRW = 256 / 32 / 4;
    k_rr_gemv_only<4><<<(NEXP + 1 + RRW - 1) / RRW, 256>>>(f.W, f.x, f.logits, NEXP + 1);
    k_rr_top10<<<1, 32>>>(f.logits, f.topi, f.topw);
}

}  // namespace

int run(int argc, char** argv) {
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    if (cudaSetDevice(card) != cudaSuccess) { std::fprintf(stderr, "router_bench: card %d\n", card); return 2; }
    std::printf("router_bench: card %d\n", card);

    Fix f{};
    const int L = NEXP + 1;
    f.W = (float*) dz((size_t) L * N * 4);
    f.Wb = (uint16_t*) dz((size_t) L * N * 2);
    f.x = (float*) dz((size_t) N * 4);
    f.logits = (float*) dz((size_t) L * 4);
    f.topi = (int*) dz(TOPK * 4);
    f.topw = (float*) dz(TOPK * 4);
    f.njobs = (int*) dz(8);       // njobs and its counter neighbour
    f.gu = (Job*) dz(sizeof(Job) * MAXT * TOPK);
    f.dn = (Job*) dz(sizeof(Job) * MAXT * TOPK);
    f.sh_out = (float*) dz((size_t) 1280 * 4);
    f.shq = (int8_t*) dz((size_t) 1280 * N);
    f.shd = (uint16_t*) dz((size_t) 1280 * N / 32 * 2);
    f.yq = (block_q8_1*) dz((size_t) (N / 32) * sizeof(block_q8_1));

    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> hw((size_t) L * N), hx(N);
    for (auto& v : hw) v = u(rng) * 0.02f;
    for (auto& v : hx) v = u(rng);
    std::vector<uint16_t> hwb(hw.size());
    for (size_t i = 0; i < hw.size(); ++i) {
        unsigned b;
        std::memcpy(&b, &hw[i], 4);
        hwb[i] = (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);   // f32 -> bf16 (round to nearest even)
        unsigned back = (unsigned) hwb[i] << 16;                          // the file's rows are bf16: the engine's f32 copy is this exact shift
        std::memcpy(&hw[i], &back, 4);
    }
    cudaMemcpy(f.W, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(f.Wb, hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(f.x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    std::vector<int8_t> hq((size_t) 1280 * N);
    for (auto& v : hq) v = (int8_t) (rng() % 255 - 127);
    cudaMemcpy(f.shq, hq.data(), hq.size(), cudaMemcpyHostToDevice);
    std::vector<uint16_t> hd((size_t) 1280 * N / 32);
    for (auto& v : hd) v = f2h(0.01f * u(rng));
    cudaMemcpy(f.shd, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice);
    std::vector<int8_t> hyq(N / 32);
    for (auto& v : hyq) v = (int8_t) (rng() % 255 - 127);
    cudaMemcpy(f.yq, hyq.data(), hyq.size(), cudaMemcpyHostToDevice);

    f.sh.q = f.shq;
    f.sh.d = f.shd;

    std::printf("  V1 router_route + shared expert : %7.2f us\n", bench(l_v1, &f, 200));
    std::printf("  V2 router_route alone           : %7.2f us\n", bench(l_v2, &f, 200));
    std::printf("  V3 logits GEMV alone (2 wpr)    : %7.2f us\n", bench(l_v3, &f, 500));
    std::printf("  V4 GEMV (4 wpr) + top-10        : %7.2f us\n", bench(l_v4, &f, 500));
    setenv("FNX_RR_BF16", "1", 1);
    std::printf("  V5 V1 with bf16 rows            : %7.2f us\n", bench(l_v5, &f, 200));

    std::vector<int> ti1(TOPK), ti5(TOPK), ti4(TOPK);
    std::vector<float> tw1(TOPK), tw5(TOPK), tw4(TOPK);
    setenv("FNX_RR_BF16", "0", 1);
    l_v1(&f); cudaDeviceSynchronize();
    cudaMemcpy(ti1.data(), f.topi, TOPK * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tw1.data(), f.topw, TOPK * 4, cudaMemcpyDeviceToHost);
    setenv("FNX_RR_BF16", "1", 1);
    l_v5(&f); cudaDeviceSynchronize();
    cudaMemcpy(ti5.data(), f.topi, TOPK * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tw5.data(), f.topw, TOPK * 4, cudaMemcpyDeviceToHost);
    std::printf("  V5 == V1 topi exact: %s, topw bit-exact: %s\n",
                ti1 == ti5 ? "yes" : "NO",
                std::memcmp(tw1.data(), tw5.data(), TOPK * 4) == 0 ? "yes" : "NO");
    setenv("FNX_RR_BF16", "0", 1);
    l_v4(&f); cudaDeviceSynchronize();
    cudaMemcpy(ti4.data(), f.topi, TOPK * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tw4.data(), f.topw, TOPK * 4, cudaMemcpyDeviceToHost);
    std::sort(ti1.begin(), ti1.end()); std::sort(ti4.begin(), ti4.end());
    std::printf("  V1 top-k set == V4 top-k set: %s\n", ti1 == ti4 ? "yes" : "NO");
    double md = 0;
    for (int k = 0; k < TOPK; ++k) md = std::max(md, (double) std::abs(tw1[k] - tw4[k]));
    std::printf("  topw max |diff|: %.2e\n", md);
    return 0;
}

}  // namespace fnx

int main(int argc, char** argv) { return fnx::run(argc, argv); }
