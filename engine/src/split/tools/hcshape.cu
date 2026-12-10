// hcshape: does the engine's FNX_HC640 path (khc.cu hc_read: the 640-column second k_hc copy, mixed then quantized
// by a separate quantize_q8_1) write what the 512 path writes? One TU with the engine's kernels (kernels_all.cu), calling
// fnx::hc_read itself (the real entry the engine uses: b.xq as q8, twin registry wired, hc_prepare's grid) on synthetic
// weights of the real sizes. Run the same binary twice, FNX_HC640=0 then =1, each dumping everything the read writes;
// the two dumps then compared: q8_1, its twin and lod expect equal bytes, mixed / R / inject only within a few ulps
// (the slice count regroups the sums: an allowed reordering, see hc.cuh's head).
// Build (on dickpic):
//   cd ~/projects/quad2080ti/tirex999/STRATA-TP-4/engine/src/split
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//        -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 \
//        -Isrc -Itools -I../../include tools/hcshape.cu -o /tmp/hcshape -lcudart
// Run: FNX_HC640=0 /tmp/hcshape [card] 0; FNX_HC640=1 /tmp/hcshape [card] 1   (then compare /tmp/hcshape_*_TAG)
#include "kernels_all.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fnx {
namespace {

void* dz(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        std::fprintf(stderr, "hcshape: cudaMalloc(%zu)\n", bytes);
        std::exit(2);
    }
    return p;
}

// f32 -> f16 bits on the host (nvcc 13 keeps half math on the device)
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

void dump(const char* what, const char* tag, const void* p, size_t bytes) {
    char path[96];
    std::snprintf(path, sizeof path, "/tmp/hcshape_%s_%s.bin", what, tag);
    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "hcshape: open %s\n", path);
        std::exit(2);
    }
    std::fwrite(p, 1, bytes, f);
    std::fclose(f);
    std::printf("   %s -> %s (%zu B)\n", what, path, bytes);
}

}  // namespace
}  // namespace fnx

int main(int argc, char** argv) {
    using namespace fnx;
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    const char* tag = argc > 2 ? argv[2] : "0";
    if (cudaSetDevice(card) != cudaSuccess) {
        std::fprintf(stderr, "hcshape: no card %d\n", card);
        return 2;
    }

    std::mt19937 g(4242);   // fixed: both runs see the same inputs
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::uniform_int_distribution<int> byte_d(0, 255), e_d(118, 130);

    std::vector<float> hR((size_t) MAXT * D), hbo((size_t) MAXT * N), hinj((size_t) MAXT * HC), hnorm(D);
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

    float* dR = (float*) dz((size_t) MAXT * D * 4);
    float* dbo = (float*) dz((size_t) MAXT * N * 4);
    float* dinjp = (float*) dz((size_t) MAXT * HC * 4);
    float* dnorm = (float*) dz(D * 4);
    int8_t* ddq = (int8_t*) dz(hdq.size());
    uint16_t* ddd = (uint16_t*) dz(hdd.size() * 2);
    int8_t* duq = (int8_t*) dz(huq.size());
    uint16_t* dud = (uint16_t*) dz(hud.size() * 2);
    uint16_t* dwj = (uint16_t*) dz(hwj.size() * 2);
    float* dmixed = (float*) dz((size_t) MAXT * N * 4);
    float* dinject = (float*) dz((size_t) MAXT * HC * 4);
    void* dq8 = dz((size_t) MAXT * q8_1_bytes(N));
    float* dscr = (float*) dz(hc_scratch_floats(MAXT) * 4);
    unsigned* derr = (unsigned*) dz(4);
    // the twin the GEMVs read, registered exactly as the engine's does for b.xq (q8_twin: kernels part 0, linked in)
    int8_t* dtq = (int8_t*) dz((size_t) MAXT * N);
    float* dtd = (float*) dz((size_t) MAXT * N / 32 * 4);
    q8_twin(dq8, (size_t) MAXT * q8_1_bytes(N), dtq, dtd);

    cudaMemcpy(dR, hR.data(), (size_t) MAXT * D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbo, hbo.data(), (size_t) MAXT * N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinjp, hinj.data(), (size_t) MAXT * HC * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dnorm, hnorm.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddq, hdq.data(), hdq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ddd, hdd.data(), hdd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(duq, huq.data(), huq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dud, hud.data(), hud.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwj, hwj.data(), hwj.size() * 2, cudaMemcpyHostToDevice);

    const int grid = hc_prepare(dscr);
    std::printf("hcshape: grid %d, H_BLOCKS %d / %d_640, hc640() %d\n", grid, hc_blocks(), H_BLOCKS_640, hc640());

    // argv 3 "seq": the warm-up's shape sequence on ONE shared barrier counter (the scratch's zeroing skips the
    // counter's float, so generations mix): wide 512 reads, then the narrow 640 ones the verify and draft warms do.
    // Reports the err bits after each read; bit 4 = the barrier. A hang there costs the kernel's own ~1 s timeout.
    if (argc > 3 && std::string(argv[3]) == "seq") {
        for (const int T : {16, 1, 2, 3, 4, 1, 2, 3, 4, 8, 16, 1}) {
            cudaMemcpy(dR, hR.data(), (size_t) MAXT * D * 4, cudaMemcpyHostToDevice);
            cudaMemset(dscr, 0, (hc_scratch_floats(MAXT) - 1) * 4);   // the outputs, not the barrier counter
            cudaMemset(dmixed, 0, (size_t) MAXT * N * 4);
            cudaMemset(dinject, 0, (size_t) MAXT * HC * 4);
            cudaMemset(dq8, 0, (size_t) MAXT * q8_1_bytes(N));
            cudaMemset(derr, 0, 4);
            hc_read(dR, dbo, dinjp, dnorm, Q8S{ddq, ddd}, Q8S{duq, dud}, dwj, 1e-6f, dmixed, dinject, dscr, derr, T, nullptr, dq8);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "seq: T %d: sync failed\n", T);
                return 2;
            }
            unsigned err = 0;
            cudaMemcpy(&err, derr, 4, cudaMemcpyDeviceToHost);
            std::printf("seq: T %d: err %u%s\n", T, err, err & 4u ? "  <-- BARRIER" : "");
        }
        return 0;
    }

    for (const int T : {1, 4}) {
        // fresh inputs and zeros for every output, both shapes
        cudaMemcpy(dR, hR.data(), (size_t) MAXT * D * 4, cudaMemcpyHostToDevice);
        cudaMemset(dscr, 0, hc_scratch_floats(MAXT) * 4);
        cudaMemset(dmixed, 0, (size_t) MAXT * N * 4);
        cudaMemset(dinject, 0, (size_t) MAXT * HC * 4);
        cudaMemset(dq8, 0, (size_t) MAXT * q8_1_bytes(N));
        cudaMemset(dtq, 0, (size_t) MAXT * N);
        cudaMemset(dtd, 0, (size_t) MAXT * N / 32 * 4);
        cudaMemset(derr, 0, 4);

        hc_read(dR, dbo, dinjp, dnorm, Q8S{ddq, ddd}, Q8S{duq, dud}, dwj, 1e-6f, dmixed, dinject, dscr, derr, T, nullptr, dq8);
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            std::fprintf(stderr, "hcshape: T %d: %s\n", T, cudaGetErrorString(le));
            return 2;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hcshape: T %d: sync failed\n", T);
            return 2;
        }
        unsigned err = 0;
        cudaMemcpy(&err, derr, 4, cudaMemcpyDeviceToHost);
        std::printf("T %d: err %u\n", T, err);
        std::vector<float> mixed((size_t) MAXT * N), inject((size_t) MAXT * HC), R((size_t) MAXT * D);
        std::vector<unsigned char> q8((size_t) MAXT * q8_1_bytes(N)), tq((size_t) MAXT * N);
        std::vector<float> td((size_t) MAXT * N / 32);
        cudaMemcpy(mixed.data(), dmixed, mixed.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(inject.data(), dinject, inject.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(R.data(), dR, R.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(q8.data(), dq8, q8.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(tq.data(), dtq, tq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(td.data(), dtd, td.size() * 4, cudaMemcpyDeviceToHost);
        const char tbuf[8] = {char('0' + T), 0};
        const std::string s = std::string(tbuf) + "_" + tag;
        dump("mixed", s.c_str(), mixed.data(), mixed.size() * 4);
        dump("inject", s.c_str(), inject.data(), inject.size() * 4);
        dump("R", s.c_str(), R.data(), R.size() * 4);
        dump("q8", s.c_str(), q8.data(), q8.size());
        dump("tq", s.c_str(), tq.data(), tq.size());
        dump("td", s.c_str(), td.data(), td.size() * 4);
    }
    return 0;
}
