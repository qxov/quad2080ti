// The hyper-connection read: hc.cuh's two shapes (the 512-column one and the 640-column copy
// FNX_HC640 picks) and their host side (hc_prepare, hc_read, the profile dump, hc_write): one TU of
// the split kernels.cu, so editing hc.cuh rebuilds this object alone.
#include "kcommon.cuh"
#include "../static_params.hpp"

namespace fnx {
namespace {

// ---------------------------------------------------------------- hyper-connection read
#include "hc.cuh"
// the same read's 640-column shape, renamed by hc.cuh's FNX_HC_SHAPE macros (see that file's head): 64 shares and a
// 40-column up part. hc_read picks it with FNX_HC640; everything above stays the 512 copy the engine used before.
#define FNX_HC_SHAPE 640
#include "hc.cuh"
#undef FNX_HC_SHAPE
// and the shape macros themselves: past this point the plain names mean the 512 copy again
#undef HC_CAT2
#undef HC_CAT
#undef HC_SUF
#undef HC_SL_VALUE
#undef H_SL
#undef H_NS
#undef H_SPS
#undef H_RPG
#undef H_ROWS
#undef H_RG
#undef H_TPRD
#undef H_DT
#undef H_BLOCKS
#undef H_RPW
#undef H_UPC
#undef H_TPRU
#undef H_UB
#undef hc_bar_mod
#undef HcArgs
#undef rprime
#undef dot8i
#undef q8_block
#undef grid_sync
#undef rs_of
#undef HcUp
#undef k_hc
#undef hc_launch
}  // namespace

size_t hc_scratch_floats(int T) { return (size_t) H_NS * T * H_ROWS + (size_t) T * H_NS + (size_t) T * LR / 4 + (size_t) T * LR / 32 + 1; }

// FNX_HC1=R: windows of up to R rows (at most 8) take k_hc's one-barrier form (default 3: kbench 1-2 us faster a read at
// 1-3 rows, the same at 4-5, slower at 8). Read once; the engine reads it when made, so a bad value fails at start
int hc1_rows() {
    static const int rows = [] {
        const long long r = env_int("FNX_HC1", 3);
        if (r < 0 || r > 8) throw std::runtime_error("FNX_HC1: 0 (off) .. 8 rows, got " + std::to_string(r));
        return (int) r;
    }();
    return rows;
}

// FNX_HC_FLAT=1: windows wider than FNX_HC1's take k_hc's flat down part (H_NS * nrows / H_RPW windows, one per SM,
// instead of H_BLOCKS shares that a card with fewer SMs than that walks in two turns: 12 of its blocks then do twice
// the rows while the rest wait at the barrier). The same sums in the same order, so the same bits.
int hc_flat() {
    static const int on = [] {
        const long long f = env_int("FNX_HC_FLAT", 0);
        if (f < 0 || f > 1) throw std::runtime_error("FNX_HC_FLAT: 0 (off) or 1, got " + std::to_string(f));
        return (int) f;
    }();
    return on;
}

// FNX_HC_SPLIT=1: windows of up to 8 rows take the read as two stream-ordered launches (the down part, then the one
// form's reduce and the up part): no grid barrier anywhere, all 80 shares one each. Cold-L2 ncu on the standalone
// bench put 55% of the one form's warp stalls on that barrier; the second launch buys the spin back. Static
// (src/static_params.hpp): the launch config runs with FNX_HC_SPLIT=1.
int hc_split() { return stat::HC_SPLIT; }

int hc_blocks() { return H_BLOCKS; }

// FNX_HC640=1: the read on 640-column slices (kernels.cu's second k_hc copy): 64 shares, so a 68-SM card runs them
// one each with no walk's second turn, and the up phase works 40 columns a block. The standalone harness measured
// 26.6 -> 22.5 us a read at T 1 (one form), which includes the separate quantize_q8_1 launch this shape needs in
// place of the in-kernel tail: the GEMVs read mixed as q8_1, whose 32-value groups do not align to 40 columns.
// Windows of more than 8 rows keep the 512 copy. The slice count regroups the mixed sums: they differ by the odd ulp.
// Static (src/static_params.hpp): the launch config runs with FNX_HC640=1.
int hc640() {
    static const bool said = [] {
        std::fprintf(stderr, "fnx: hc_read shape: %d columns, %d shares (%s)\n", stat::HC640 ? 640 : 512, stat::HC640 ? H_BLOCKS_640 : H_BLOCKS,
                     stat::HC640 ? "quantize_q8_1 after the read" : "in-kernel q8_1 tail");
        std::fflush(stderr);
        return true;
    }();
    (void) said;
    return stat::HC640;
}

// the read's grid on each card (0: hc_prepare not run there)
constexpr int HC_MAXDEV = 64;
int hc_grid_[HC_MAXDEV] = {};

// FNX_HC_PROFILE: a per-card buffer of k_hc's per-block clock64 phase stamps ([block][6]); allocated in hc_prepare,
// read and printed by hc_profile_summary() after a request. Off unless FNX_HC_PROFILE is set.
unsigned long long* hc_prof_[HC_MAXDEV] = {};
int hc_prof_devs_[HC_MAXDEV] = {};
int hc_prof_ndevs_ = 0;

int hc_dev() {
    int dev = -1;
    const cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc: cudaGetDevice: ") + cudaGetErrorString(e));
    if (dev < 0 || dev >= HC_MAXDEV) throw std::runtime_error("hc: card " + std::to_string(dev) + " past the " + std::to_string(HC_MAXDEV) + " it tracks");
    return dev;
}

int hc_grid() {
    const int dev = hc_dev();
    if (!hc_grid_[dev]) throw std::runtime_error("hc_read: hc_prepare was not run on card " + std::to_string(dev));
    return hc_grid_[dev];
}

int hc_prepare(float* scratch, int cap) {
    const int dev = hc_dev();
    int sms = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_prepare: SM count: ") + cudaGetErrorString(e));
    if (sms <= 0) throw std::runtime_error("hc_prepare: card " + std::to_string(dev) + " reports " + std::to_string(sms) + " SMs");
    // iron: the fixed stand (src/static_params.hpp). The probe stays as a check - the grid comes from the literal,
    // and a card whose SM count disagrees ends the start.
    if (sms != stat::IRON_SM_COUNT)
        throw std::runtime_error("fnx: CONFIG DRIFT: card " + std::to_string(dev) + " reports " + std::to_string(sms) +
                                 " SMs; this build pins the stand at " + std::to_string(stat::IRON_SM_COUNT) +
                                 " (src/static_params.hpp, IRON_SM_COUNT)");
    if (cap < 0 || cap > H_BLOCKS) throw std::runtime_error("hc_prepare: cap 1.." + std::to_string(H_BLOCKS) + " (0: none), got " + std::to_string(cap));
    hc_grid_[dev] = std::min(stat::IRON_SM_COUNT, cap ? cap : H_BLOCKS);
#if FNX_HIP
    // FNX_HC_GRID=n (screen): n blocks of the read resident at once instead of one per multiprocessor. An R9700 reports 32 (one per WGP of two CUs), so the 80 blocks of work
    // ran in 2-3 turns each; several blocks fit one WGP, and a barrier that waits too long sets err bit 4 rather than hang
    if (const long long g = env_int("FNX_HC_GRID", 0); g > 0) hc_grid_[dev] = (int) std::min<long long>(g, cap ? cap : H_BLOCKS);
#endif
    if (stat::HC_PROFILE && !hc_prof_[dev]) {   // FNX_HC_PROFILE: per-block phase stamps (static: on for this launch config)
        if (cudaMalloc(&hc_prof_[dev], (size_t) (hc_grid_[dev] * 6 + 10) * sizeof(unsigned long long)) != cudaSuccess)
            throw std::runtime_error(std::string("hc_profile: alloc: ") + cudaGetErrorString(cudaGetLastError()));
        cudaMemset(hc_prof_[dev], 0, (size_t) (hc_grid_[dev] * 6 + 10) * sizeof(unsigned long long));
        if (hc_prof_ndevs_ < HC_MAXDEV) hc_prof_devs_[hc_prof_ndevs_++] = dev;
    }
    // a counter left by another grid sits mid-generation for this one: its next barrier would let blocks through early
    const unsigned zero = 0;
    const cudaError_t z = cudaMemcpy(scratch + hc_scratch_floats(MAXT) - 1, &zero, sizeof zero, cudaMemcpyHostToDevice);
    if (z != cudaSuccess) throw std::runtime_error(std::string("hc_prepare: the barrier counter: ") + cudaGetErrorString(z));
    return hc_grid_[dev];
}

void hc_read(float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
             const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch, unsigned* err, int T, void* st,
             void* q8) {
    HcArgs a{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, eps, mixed, inject, nullptr, nullptr, nullptr, nullptr, nullptr, err,
             (block_q8_1*) q8};
    a.part = scratch;
    a.ssp = a.part + (size_t) H_NS * T * H_ROWS;
    a.loq = (int8_t*) (a.ssp + (size_t) T * H_NS);
    a.lod = a.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    // the barrier's counter: the last float of a scratch sized for MAXT rows, so it stays put whatever T is
    a.bar = (unsigned*) (scratch + hc_scratch_floats(MAXT) - 1);
    if (q8) twin_of(q8, N, a.tq, a.td);
    if (hc_prof_[hc_dev()]) a.prof = hc_prof_[hc_dev()];
    cudaStream_t s = (cudaStream_t) st;
    const bool one = T <= hc1_rows();
    const bool flat = T <= 8 && hc_flat() && !one;
    const bool split = T <= 8 && hc_split() != 0;
    const int grid = hc_grid();
    // FNX_HC640: the second copy's shape, T up to 8 (its one/flat/split forms; wider windows keep the 512 copy).
    // The scratch layout follows the 640 copy's H_NS; the buffer is sized on the 512 copy's, which is roomier.
    if (hc640() && T <= 8) {
        HcArgs_640 b{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, eps, mixed, inject, nullptr, nullptr, nullptr,
                     nullptr, nullptr, err, nullptr};
        b.part = scratch;
        b.ssp = b.part + (size_t) H_NS_640 * T * H_ROWS_640;
        b.loq = (int8_t*) (b.ssp + (size_t) T * H_NS_640);
        b.lod = b.ssp + (size_t) T * H_NS_640 + (size_t) T * LR / 4;
        b.bar = a.bar;
        b.prof = a.prof;
        // the launch takes the card's full grid, exactly like the 512 shape: all SMs busy means nothing else can run
        // on the card beside a read, and every read's barrier shares one generation (g = 68). The 4 surplus blocks
        // skip the share loops and only arrive at the barriers (guards in hc.cuh's loops)
        const int grid640 = grid;
        switch (T) {
            case 1: hc_launch_640<1>(b, s, one, grid640, flat, split); break;
            case 2: hc_launch_640<2>(b, s, one, grid640, flat, split); break;
            case 3: hc_launch_640<3>(b, s, one, grid640, flat, split); break;
            case 4: hc_launch_640<4>(b, s, one, grid640, flat, split); break;
            case 5: hc_launch_640<5>(b, s, one, grid640, flat, split); break;
            case 6: hc_launch_640<6>(b, s, one, grid640, flat, split); break;
            case 7: hc_launch_640<7>(b, s, one, grid640, flat, split); break;
            case 8: hc_launch_640<8>(b, s, one, grid640, flat, split); break;
        }
        ck_launch("hc_read");
        if (q8) quantize_q8_1(mixed, q8, N, T, st);   // this shape's stand-in for the in-kernel q8_1 tail
        return;
    }
    switch (T) {
        case 1: hc_launch<1>(a, s, one, grid, flat, split); break;
        case 2: hc_launch<2>(a, s, one, grid, flat, split); break;
        case 3: hc_launch<3>(a, s, one, grid, flat, split); break;
        case 4: hc_launch<4>(a, s, one, grid, flat, split); break;
        case 5: hc_launch<5>(a, s, one, grid, flat, split); break;
        case 6: hc_launch<6>(a, s, one, grid, flat, split); break;
        case 7: hc_launch<7>(a, s, one, grid, flat, split); break;
        case 8: hc_launch<8>(a, s, one, grid, flat, split); break;
        case 9: hc_launch<9>(a, s, one, grid, flat); break;
        case 10: hc_launch<10>(a, s, one, grid, flat); break;
        case 11: hc_launch<11>(a, s, one, grid, flat); break;
        case 12: hc_launch<12>(a, s, one, grid, flat); break;
        case 13: hc_launch<13>(a, s, one, grid, flat); break;
        case 14: hc_launch<14>(a, s, one, grid, flat); break;
        case 15: hc_launch<15>(a, s, one, grid, flat); break;
        case 16: hc_launch<16>(a, s, one, grid, flat); break;
        default: throw std::runtime_error("hc_read: T out of range");
    }
    ck_launch("hc_read");
}

void hc_preset_barrier(float* scratch, unsigned barriers_left) {
    const unsigned g = (unsigned) hc_grid(), mod = hc_bar_mod(g);
    if (barriers_left == 0 || barriers_left > mod / g)
        throw std::runtime_error("hc_preset_barrier: barriers_left must be 1.." + std::to_string(mod / g));
    const unsigned v = mod - barriers_left * g;
    const cudaError_t e = cudaMemcpy(scratch + hc_scratch_floats(MAXT) - 1, &v, sizeof v, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_preset_barrier: ") + cudaGetErrorString(e));
}

// FNX_HC_PROFILE: print the last k_hc launch's per-block clock64 phase stamps, aggregated. Called after a request
// (the stream is then synced, so the kernel's writes are visible).
void hc_profile_summary() {
    if (!stat::HC_PROFILE) return;   // static (src/static_params.hpp): FNX_HC_PROFILE=1 on this launch config
    int cur_dev = -1; cudaGetDevice(&cur_dev);
    for (int d = 0; d < hc_prof_ndevs_; ++d) {
        const int dev = hc_prof_devs_[d];
        unsigned long long* buf = hc_prof_[dev];
        if (!buf) continue;
        const int g = hc_grid_[dev];
        if (cudaSetDevice(dev) != cudaSuccess) continue;
        unsigned long long h[80 * 6];
        if (cudaMemcpy(h, buf, (size_t) g * 6 * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) continue;
        int clockKHz = 0; cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev);
        if (clockKHz <= 0) clockKHz = 1;
        const double clockMHz = clockKHz / 1000.0;   // clock64 counts SM clocks: cycles / MHz = microseconds
        double ph[5] = {0};   // max clock delta per phase: down, bar1, reduce, bar2, up
        for (int b = 0; b < g; ++b) {
            const unsigned long long* r = h + (size_t) b * 6;
            ph[0] = std::max(ph[0], (double) (r[1] - r[0]));
            ph[1] = std::max(ph[1], (double) (r[2] - r[1]));
            ph[2] = std::max(ph[2], (double) (r[3] - r[2]));
            ph[3] = std::max(ph[3], (double) (r[4] - r[3]));
            ph[4] = std::max(ph[4], (double) (r[5] - r[4]));
        }
        const char* nm[5] = {"down", "bar1", "reduce", "bar2", "up"};
        double tot = 0;
        for (int i = 0; i < 5; ++i) tot += ph[i];
        unsigned long long T_last = 0, seq = 0;
        {
            unsigned long long tail[2] = {};
            if (cudaMemcpy(tail, buf + (size_t) g * 6, sizeof tail, cudaMemcpyDeviceToHost) == cudaSuccess)
                T_last = tail[0], seq = tail[1];
        }
        double mn = 1e30, mx = 0;
        for (int b = 0; b < g; ++b) {
            const double sp = (double) (h[(size_t) b * 6 + 5] - h[(size_t) b * 6]);
            mn = std::min(mn, sp);
            mx = std::max(mx, sp);
        }
        std::fprintf(stderr, "fnx: hc_profile card %d grid %d (clock %d kHz) T %llu launch #%llu:", dev, g, clockKHz, T_last, seq);
        for (int i = 0; i < 5; ++i) std::fprintf(stderr, " %s %.2fus", nm[i], ph[i] / clockMHz);
        std::fprintf(stderr, "  = %.2fus total\n", tot / clockMHz);
        // the request's per-launch means: the sums each launch left, divided by the number of launches (then cleared)
        unsigned long long sums[8] = {};
        if (cudaMemcpy(sums, buf + (size_t) g * 6 + 2, sizeof sums, cudaMemcpyDeviceToHost) == cudaSuccess) {
            const double n = sums[1] ? (double) sums[1] : 1.0;
            double asum = 0;
            for (int i = 0; i < 5; ++i) asum += (double) sums[2 + i];
            std::fprintf(stderr, "fnx: hc_profile card %d per launch over %llu launch(es):", dev, sums[1]);
            for (int i = 0; i < 5; ++i) std::fprintf(stderr, " %s %.2fus", nm[i], (double) sums[2 + i] / n / clockMHz);
            std::fprintf(stderr, "  = %.2fus total\n", asum / n / clockMHz);
            unsigned long long reset[8] = {};
            cudaMemcpy(buf + (size_t) g * 6 + 2, reset, sizeof reset, cudaMemcpyHostToDevice);
        }
        const unsigned long long* b0 = h;
        std::fprintf(stderr, "  span(c5-c0) min %.2fus max %.2fus; block0 raw c0 %llu c1 %llu c2 %llu c3 %llu c4 %llu c5 %llu\n",
                     mn / clockMHz, mx / clockMHz, b0[0], b0[1], b0[2], b0[3], b0[4], b0[5]);
    }
    if (cur_dev >= 0) cudaSetDevice(cur_dev);
}
namespace {
__global__ void k_hc_write(float* R, const float* bo, const float* inj) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= D) return;
    const int c = e / N, i = e % N;
    R[(size_t) t * D + e] += bo[(size_t) t * N + i] * 2.0f / (1.0f + __expf(-inj[t * HC + c] / (float) HC));
}
}  // namespace
void hc_write(float* R, const float* bo, const float* inj, int T, void* st) {
    k_hc_write<<<dim3((D + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(R, bo, inj);
    ck_launch("hc_write");
}

}  // namespace fnx
