// hcflat: does k_hc's flat down part (FNX_HC_FLAT=1) make the same bits as the grouped shares it replaces, and what
// does one launch of each cost? One TU with the engine's kernels (src/kernels_all.cu), so it calls hc_launch directly on
// synthetic weights of the real sizes: every output the read writes (part, ssp, loq, lod, inject, mixed, q8_1 and R)
// compared bitwise, T 1..8, with and without the inject rows, with and without the folded write. Build (on dickpic):
//   cd ~/projects/quad2080ti/tirex999/STRATA-TP-4/engine/src/split
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//        -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 \
//        -Isrc -Itools -I../../include tools/hcflat.cu -o /tmp/hcflat -lcudart
// Run: /tmp/hcflat [card] [bench]
#include "kernels_all.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fnx {
namespace {

bool bench = false;   // argv "bench": also time one launch of each form (the weights warm in L2: an indication only)

void* dz(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        std::fprintf(stderr, "hcflat: cudaMalloc(%zu)\n", bytes);
        std::exit(2);
    }
    return p;
}

unsigned long long hash64(const void* p, size_t bytes) {
    const unsigned char* b = (const unsigned char*) p;
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

// f32 -> f16 bits on the host (nvcc 13 keeps half math on the device)
uint16_t f2h(float v) {
    unsigned x;
    std::memcpy(&x, &v, 4);
    const unsigned sgn = x & 0x80000000u;
    const int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    unsigned m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t) (sgn >> 16 | 0x7c00u);   // inf / overflow
    if (e <= 0) return (uint16_t) (sgn >> 16);              // flush the tiny scales
    unsigned h = (unsigned) e << 10 | m >> 13;
    if (m & 0x1000u) ++h;                                  // round to nearest
    return (uint16_t) (sgn >> 16 | h);
}

// the first byte where two buffers differ, or -1
long long first_diff(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) return (long long) i;
    return a.size() == b.size() ? -1 : (long long) n;
}

// one case: runs the read twice (grouped, then flat) on the same inputs, compares everything it wrote, times both
template <int T>
bool run_case(int seed, bool with_inj, bool with_bo, int grid) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::uniform_int_distribution<int> byte_d(0, 255), e_d(118, 130);

    const size_t nr = (size_t) MAXT, nn = (size_t) MAXT;
    std::vector<float> hR(nr * D), hbo(nn * N), hinj(nn * HC), hnorm(D);
    for (auto& v : hR) v = u(g);
    for (auto& v : hbo) v = u(g) * 0.1f;
    for (auto& v : hinj) v = u(g);
    for (auto& v : hnorm) v = 0.5f + u(g) * 0.1f;

    std::vector<int8_t> hdq((size_t) LR * D), huq((size_t) D * LR);
    std::vector<uint16_t> hdd((size_t) LR * (D / 32)), hud((size_t) D * (LR / 32)), hwj((size_t) HC * D);
    for (auto& v : hdq) v = (int8_t) byte_d(g);
    for (auto& v : huq) v = (int8_t) byte_d(g);
    for (auto& v : hdd) v = f2h(0.002f + 0.0001f * (float) byte_d(g));
    for (auto& v : hud) v = f2h(0.002f + 0.0001f * (float) byte_d(g));
    for (auto& v : hwj) v = (uint16_t) (((byte_d(g) & 0x80) ? 0x8000 : 0) | (e_d(g) << 7) | (byte_d(g) & 0x7f));

    // device
    float* dR = (float*) dz(nr * D * 4);
    float* dbo = (float*) dz(nn * N * 4);
    float* dinjp = (float*) dz(nn * HC * 4);
    float* dnorm = (float*) dz(D * 4);
    int8_t* ddq = (int8_t*) dz(hdq.size());
    uint16_t* ddd = (uint16_t*) dz(hdd.size() * 2);
    int8_t* duq = (int8_t*) dz(huq.size());
    uint16_t* dud = (uint16_t*) dz(hud.size() * 2);
    uint16_t* dwj = (uint16_t*) dz(hwj.size() * 2);
    float* dmixed = (float*) dz(nn * N * 4);
    float* dinject = (float*) dz(nn * HC * 4);
    block_q8_1* dq8 = (block_q8_1*) dz(nn * (N / 32) * sizeof(block_q8_1));
    float* dscr = (float*) dz(hc_scratch_floats(MAXT) * 4);
    unsigned* derr = (unsigned*) dz(4);

    cudaMemcpy(dR, hR.data(), nr * D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbo, hbo.data(), nn * N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinjp, hinj.data(), nn * HC * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dnorm, hnorm.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddq, hdq.data(), hdq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ddd, hdd.data(), hdd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(duq, huq.data(), huq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dud, hud.data(), hud.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwj, hwj.data(), hwj.size() * 2, cudaMemcpyHostToDevice);

    // the sizes of everything the read writes
    const size_t n_part = (size_t) H_NS * T * H_ROWS, n_ssp = (size_t) T * H_NS, n_loq = (size_t) T * LR,
                 n_lod = (size_t) T * (LR / 32);
    float* dpart = dscr;
    float* dssp = dpart + n_part;
    int8_t* dloq = (int8_t*) (dssp + n_ssp);
    float* dlod = dssp + n_ssp + n_loq / 4;
    unsigned* dbar = (unsigned*) (dscr + hc_scratch_floats(MAXT) - 1);

    const HcArgs base{dR, with_bo ? dbo : nullptr, dinjp, dnorm, Q8S{ddq, ddd}, Q8S{duq, dud},
                      with_inj ? dwj : nullptr, 1e-6f, dmixed, dinject, dpart, dssp, dloq, dlod, dbar, derr, dq8};

    std::vector<unsigned char> out[4];
    unsigned errs[4] = {};
    const char* form_nm[4] = {"grouped", "flat", "one", "split"};
    for (int run = 0; run < 4; ++run) {
        // the same inputs and the same zeros in every output
        cudaMemcpy(dR, hR.data(), nr * D * 4, cudaMemcpyHostToDevice);
        cudaMemset(dscr, 0, hc_scratch_floats(MAXT) * 4);
        cudaMemset(dmixed, 0, nn * N * 4);
        cudaMemset(dinject, 0, nn * HC * 4);
        cudaMemset(dq8, 0, nn * (N / 32) * sizeof(block_q8_1));
        cudaMemset(derr, 0, 4);

        HcArgs a = base;
        twin_of(dq8, N, a.tq, a.td);
        hc_launch<T>(a, 0, run == 2, grid, run == 1, run == 3);
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            std::fprintf(stderr, "hcflat: T %d launch: %s\n", T, cudaGetErrorString(le));
            return false;
        }
        cudaDeviceSynchronize();
        if (cudaMemcpy(&errs[run], derr, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;

        std::vector<unsigned char>& o = out[run];
        o.clear();
        auto take = [&](const void* p, size_t bytes) {
            const size_t at = o.size();
            o.resize(at + bytes);
            if (cudaMemcpy(&o[at], p, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "hcflat: T %d copy out\n", T);
                std::exit(2);
            }
        };
        take(dpart, n_part * 4);
        take(dssp, n_ssp * 4);
        take(dloq, n_loq);
        take(dlod, n_lod * 4);
        take(dinject, (size_t) T * HC * 4);
        take(dmixed, (size_t) T * N * 4);
        take(dq8, (size_t) T * (N / 32) * sizeof(block_q8_1));
        take(dR, (size_t) T * D * 4);
    }

    bool ok = errs[0] == 0 && errs[1] == 0 && errs[2] == 0 && errs[3] == 0;
    for (int r = 0; r < 4; ++r)
        if (errs[r])
            std::fprintf(stderr, "hcflat: T %d inj %d bo %d: %s err bits %u\n", T, (int) with_inj, (int) with_bo,
                         form_nm[r], errs[r]);
    const char* nm[8] = {"part", "ssp", "loq", "lod", "inject", "mixed", "q8_1", "R"};
    const size_t sz[8] = {n_part * 4, n_ssp * 4, n_loq, n_lod * 4, (size_t) T * HC * 4, (size_t) T * N * 4,
                          (size_t) T * (N / 32) * sizeof(block_q8_1), (size_t) T * D * 4};
    size_t off = 0;
    for (int f = 0; f < 8; ++f) {
        const std::vector<unsigned char> A(out[0].begin() + off, out[0].begin() + off + sz[f]);
        for (int r = 1; r < 4; ++r) {
            const std::vector<unsigned char> B(out[r].begin() + off, out[r].begin() + off + sz[f]);
            const long long d = first_diff(A, B);
            if (d >= 0) {
                ok = false;
                std::fprintf(stderr, "hcflat: T %d inj %d bo %d: %s vs %s: %s differs at byte %lld (of %zu): %02x vs %02x\n", T,
                             (int) with_inj, (int) with_bo, form_nm[0], form_nm[r], nm[f], d, sz[f], A[d], B[d]);
            }
        }
        off += sz[f];
    }
    std::fprintf(stderr, "hcflat: T %2d inj %d bo %d: %s  (hash %016llx)\n", T, (int) with_inj, (int) with_bo,
                 ok ? "same bits" : "DIFFERENT", hash64(out[0].data(), out[0].size()));

    if (bench && with_inj && with_bo) {   // 300 launches of each, the best of 4 trials: warm L2 and the server beside us, so the ratio is an
                   // indication and the engine's own bench is the verdict
        HcArgs a = base;
        twin_of(dq8, N, a.tq, a.td);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        double us[4] = {0, 0, 0, 0};
        const bool form_flat[4] = {false, true, false, false}, form_one[4] = {false, false, true, false},
                   form_split[4] = {false, false, false, true};
        for (int run = 0; run < 4; ++run) {
            const bool flat = form_flat[run], one = form_one[run], split = form_split[run];
            for (int i = 0; i < 30; ++i) hc_launch<T>(a, 0, one, grid, flat, split);
            cudaDeviceSynchronize();
            double best = 1e30;
            for (int trial = 0; trial < 4; ++trial) {
                cudaEventRecord(e0);
                for (int i = 0; i < 300; ++i) hc_launch<T>(a, 0, one, grid, flat, split);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms * 1000.0 / 300.0 < best) best = ms * 1000.0 / 300.0;
            }
            us[run] = best;
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        std::fprintf(stderr, "hcflat: T %2d inj %d bo %d: grouped %6.2fus  flat %6.2fus  one %6.2fus  split %6.2fus  (flat %+.1f%%, one %+.1f%%, split %+.1f%%)\n", T, (int) with_inj,
                     (int) with_bo, us[0], us[1], us[2], us[3], 100.0 * (us[1] - us[0]) / us[0], 100.0 * (us[2] - us[0]) / us[0],
                     100.0 * (us[3] - us[0]) / us[0]);
    }

    cudaFree(dR); cudaFree(dbo); cudaFree(dinjp); cudaFree(dnorm); cudaFree(ddq); cudaFree(ddd);
    cudaFree(duq); cudaFree(dud); cudaFree(dwj); cudaFree(dmixed); cudaFree(dinject); cudaFree(dq8);
    cudaFree(dscr); cudaFree(derr);
    return ok;
}

}  // namespace
}  // namespace fnx

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "hcflat: no card %d\n", dev);
        return 2;
    }
    for (int i = 2; i < argc; ++i)
        if (!std::strcmp(argv[i], "bench")) fnx::bench = true;
    float* scratch = (float*) fnx::dz(fnx::hc_scratch_floats(fnx::MAXT) * 4);
    const int grid = fnx::hc_prepare(scratch, 0);
    std::fprintf(stderr, "hcflat: card %d, the read's grid %d blocks of %d\n", dev, grid, fnx::H_BLOCKS);
    if (grid >= fnx::H_BLOCKS) {
        std::fprintf(stderr, "hcflat: this card runs the read without the walk: the flat form is not used\n");
        return 3;
    }
    bool ok = true;
    using namespace fnx;
    const bool ib[3][2] = {{true, true}, {true, false}, {false, true}};
#define RUN(T)                                              \
    for (const auto& p : ib) ok &= run_case<T>(7000 + T, p[0], p[1], grid);
    RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6) RUN(7) RUN(8)
#undef RUN
    std::fprintf(stderr, "hcflat: %s\n", ok ? "the flat down part makes the same bits" : "NOT the same bits");
    return ok ? 0 : 1;
}
