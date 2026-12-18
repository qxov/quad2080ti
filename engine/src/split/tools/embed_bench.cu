// embed_bench: is the input embedding cheap enough to live ON the card? (ov15 S1 feasibility spike, standalone)
//
// What prod pays today for every decode round's next-token embedding (one token, T=1):
//   Engine::embed_token   src/engine_common.cu:550-568   dequantize one Q8_0 row of token_embd.weight into a host f32 row
//   Engine::embed_into    src/engine.cu:1131-1138        memcpy that row into each of the HC=4 hyper-connection streams
//                                                        of the pinned h_.R0 (D = HC*N = 10240 floats)
//   Engine::rows_upload   src/engine.cu:1139-1142        cudaMemcpyAsync h_.R0 -> b.R (T*D floats) and h_.ple -> b.ple_emb
//   the table itself never reaches a card: src/model.hpp:246 keeps token_embd.weight in the loader's copy and
//   src/memlock.hpp only mlock's it (never cudaHostRegister; model.cpp:318 registers FNX_LOAD_PIPE's group buffer).
//
// CORRECTION to the plan's premise, found while reading the model file: in the ISTA IQ3_S set token_embd.weight is
// IQ4_XS in the GGUF, not Q8_0 (ne = [2560, 248320], type 23, row_bytes = ne0/256*136 = 1360). conv::wanted_type
// (src/tensor_convert.hpp:264) maps that name to T_Q8_0, so the Gguf load pass converts the whole table (dequantize +
// quantize_q8_0, tensor_convert.hpp:269-291) into a host std::vector and sets shard = -1. The 644 MiB Q8_0 table the
// host gathers rows from is therefore HEAP memory made at load, not the file mapping: a cudaHostRegister of "the mmap
// region" would register the wrong 644 MiB. This bench reproduces that conversion with the engine's own inline code
// (fnx::conv) for one card's row range [v0, v0+rows) and measures from there.
//
// The vocab split a device-resident shard would use is the lm_head's own: src/model.cpp:1893 vstep = (vocab + NCARD
// - 1)/NCARD = 62080 rows/card -> 62080 * 2720 = 168,857,600 B (161.0 MiB) of Q8_0 per card.
//
// The device-side dequant template is k_chain_embed (src/kernels/kchain.cuh:110-124): one thread per Q8_0 block of 32
// values, the row index read from device memory. Its scale widening chain_h2f (kchain.cuh:30-45) is copied here
// verbatim and compared against the host's h2f (engine_common.cu:35, used by embed_token at :566) for bit-exactness.
//
// build (dickpic, WT-OVERLAP/engine/src/split) -- the same line as tools/q8s_bench.cu:13-16:
//   nvcc -O3 -std=c++17 --generate-code=arch=compute_75,code=[sm_75] --use_fast_math --expt-relaxed-constexpr \
//     -DFNX_27B=0 -DFNX_ARCH=75 -DFNX_NCARD=4 -DFNX_PF_JOB=64 -DFNX_HOSTRING=1 -DFNX_KPART=6 \
//     -Isrc -Itools -I../../include tools/embed_bench.cu -o /tmp/opencode/sfnx_embed/embed_bench -lcudart
// run (one card, the least loaded, and only under the bench lock):
//   flock /tmp/gpu_bench.lock env CUDA_VISIBLE_DEVICES=<card> timeout 120 \
//     /tmp/opencode/sfnx_embed/embed_bench [gguf] [v0] [rows] [N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tensor_convert.hpp"   // fnx::conv::dequantize / quantize_q8_0 / h2f: the engine's own load-time conversion

namespace {

constexpr int kN = 2560;            // static_params.hpp:169  MODEL_N
constexpr int kHC = 4;              // static_params.hpp:170  MODEL_HC
constexpr int kD = 10240;           // static_params.hpp:171  MODEL_D = N * HC
constexpr int kVocab = 248320;      // static_params.hpp:185  MODEL_VOCAB
constexpr int kQ8RowBytes = kN / 32 * 34;   // 2720

const char* kModel = "/home/akuksov/projects/quad2080ti/tirex999/Strata-data/models/IQ3_S/"
                     "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";

#define CK(x) do { cudaError_t _e = (x); if (_e) { \
    std::printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); std::exit(2); } } while (0)

using clk = std::chrono::steady_clock;
double us_since(const clk::time_point& t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

void onalrm(int) { std::fprintf(stderr, "embed_bench: over the 60 s budget, aborting\n"); std::exit(3); }

// ---------------------------------------------------------------- device side
// verbatim from src/kernels/kchain.cuh:30-45
__device__ __forceinline__ float bench_h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    return __uint_as_float(u);
}

// k_chain_embed (kchain.cuh:111-124) with the batch index in a device buffer: one block per row, one thread per
// Q8_0 block of 32. HC f32 copies are written so the kernel can stand in for embed_into's HC fan-out as well.
template <int HC>
__global__ void k_embed_shard(const uint8_t* __restrict__ tab, const int* __restrict__ di, float* __restrict__ out) {
    const int b = threadIdx.x;                       // 0 .. N/32-1
    const uint8_t* row = tab + (size_t) di[blockIdx.x] * (size_t) kQ8RowBytes + b * 34;
    const uint16_t dh = (uint16_t) ((uint16_t) row[0] | ((uint16_t) row[1] << 8));
    const float d = bench_h2f(dh);
    float* o = out + (size_t) blockIdx.x * kN * HC + b * 32;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
#pragma unroll
        for (int j = 0; j < 32; ++j) o[c * kN + j] = d * (float) (int8_t) row[2 + j];
    }
}

// k_chain_embed reads one byte per thread per step with a 34 B stride, so a warp's 32 threads touch 32 different
// 32-byte sectors per instruction. This stages the row in shared memory first (coalesced uint4 loads) and writes the
// f32 row with float4 stores. The arithmetic is the same: d * (float) (int8_t) q, so the bits cannot change.
template <int HC>
__global__ void k_embed_smem(const uint8_t* __restrict__ tab, const int* __restrict__ di, float* __restrict__ out) {
    __shared__ uint8_t rb[kQ8RowBytes];
    const uint8_t* src = tab + (size_t) di[blockIdx.x] * (size_t) kQ8RowBytes;
    for (int i = threadIdx.x; i < kQ8RowBytes / 16; i += blockDim.x) ((uint4*) rb)[i] = ((const uint4*) src)[i];
    __syncthreads();
    for (int b = threadIdx.x; b < kN / 32; b += blockDim.x) {
        const uint8_t* p = rb + b * 34;
        const uint16_t dh = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
        const float d = bench_h2f(dh);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float4* o = (float4*) (out + (size_t) blockIdx.x * kN * HC + (size_t) c * kN + b * 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 v;
                v.x = d * (float) (int8_t) p[2 + 4 * j + 0];
                v.y = d * (float) (int8_t) p[2 + 4 * j + 1];
                v.z = d * (float) (int8_t) p[2 + 4 * j + 2];
                v.w = d * (float) (int8_t) p[2 + 4 * j + 3];
                o[j] = v;
            }
        }
    }
}

// read-bandwidth floor for the same traffic pattern, so the dequant kernel can be separated from the DRAM read
__global__ void k_read_probe(const uint8_t* __restrict__ tab, const int* __restrict__ di, uint8_t* sink, int rows) {
    const int r = blockIdx.x, t = threadIdx.x;
    const uint8_t* row = tab + (size_t) di[r] * (size_t) kQ8RowBytes;
    uint32_t v = 0;
    for (int i = t; i < kQ8RowBytes / 4; i += blockDim.x) v += *(const uint32_t*) (row + i * 4);
    if (v == 0xdeadbeefu) sink[r * blockDim.x + t] = (uint8_t) v;
}

// ---------------------------------------------------------------- host side
// the exact loop of Engine::embed_token, src/engine_common.cu:565-568 (h2f = engine_common.cu:35)
inline void host_dequant_q8(const uint8_t* row, float* out) {
    for (int b = 0; b < kN / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        const float d = fnx::conv::h2f(dh);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[b * 34 + 2 + j];
    }
}

// ---------------------------------------------------------------- gguf header (the layout rules of src/gguf.cpp:278-345)
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T> T get() {
        if (p + sizeof(T) > end) { std::fprintf(stderr, "gguf: truncated header\n"); std::exit(2); }
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end || n > (1ull << 26)) { std::fprintf(stderr, "gguf: bad string\n"); std::exit(2); }
        std::string s((const char*) p, (size_t) n);
        p += n;
        return s;
    }
};
int scalar_size(uint32_t t) {   // gguf.cpp:86-94
    switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2;
                 case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; }
    return -1;
}
// gguf.cpp:37-57 type_info() mirrored for the types this file's tensors use (the bench does not link gguf.cpp)
struct Blk { int block, bytes; };
Blk file_type_info(uint32_t t) {
    switch (t) {
        case fnx::T_F32: return {1, 4};
        case fnx::T_Q8_0: return {32, 34};
        case fnx::T_Q6_K: return {256, 210};
        case fnx::T_IQ4_NL: return {32, 18};
        case fnx::T_IQ4_XS: return {256, 136};
        default: std::fprintf(stderr, "embed_bench: file type %u not mirrored here\n", t); std::exit(2);
    }
}
struct Head { std::string name; uint32_t type = 0; int64_t ne[4] = {1, 1, 1, 1}; uint64_t off = 0; size_t hdr_end = 0; uint64_t align = 32; };
Head find_tensor(const uint8_t* base, size_t n, const std::string& want) {
    Cur c{base, base + n};
    if (std::memcmp(base, "GGUF", 4) != 0) { std::fprintf(stderr, "not GGUF\n"); std::exit(2); }
    c.p += 4;
    const uint32_t ver = c.get<uint32_t>();
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    Head h;
    h.align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t vt = c.get<uint32_t>();
        if (vt == 8) c.str();
        else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t cnt = c.get<uint64_t>();
            if (et == 8) for (uint64_t k = 0; k < cnt; ++k) c.str();
            else { const int sz = scalar_size(et); if (sz < 0) { std::fprintf(stderr, "nested array\n"); std::exit(2); } c.p += cnt * (uint64_t) sz; }
        } else if (vt == 6) c.get<float>();
        else if (vt == 12) c.get<double>();
        else if (key == "general.alignment" && (vt == 4 || vt == 5 || vt == 2 || vt == 3))
            h.align = (uint64_t) (vt == 4 ? c.get<uint32_t>() : vt == 5 ? (uint32_t) c.get<int32_t>()
                                                                        : vt == 2 ? c.get<uint16_t>() : c.get<int16_t>());
        else { const int sz = scalar_size(vt); if (sz < 0) { std::fprintf(stderr, "bad kv type\n"); std::exit(2); } c.p += sz; }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const std::string name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        int64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; ++d) ne[d] = (int64_t) c.get<uint64_t>();
        const uint32_t type = c.get<uint32_t>();
        const uint64_t off = c.get<uint64_t>();
        if (name == want) { h.name = name; h.type = type; std::memcpy(h.ne, ne, sizeof ne); h.off = off; }
    }
    h.hdr_end = (size_t) (c.p - base);   // the byte after the last tensor info: the tensor data starts at the next align boundary
    if (h.name.empty()) { std::fprintf(stderr, "tensor %s not found in the first %zu header bytes (ver %u, %llu tensors)\n",
                                        want.c_str(), n, ver, (unsigned long long) n_tensors); std::exit(2); }
    return h;
}

double gbs(double bytes, double us) { return us <= 0 ? 0.0 : bytes / us / 1000.0; }

void row(const char* tag, double us_per_row, double bytes_per_row) {
    std::printf("%-34s %9.3f us/row   %7.2f GB/s\n", tag, us_per_row, gbs(bytes_per_row, us_per_row));
    std::fflush(stdout);
}
void row2(const char* tag, double gpu_us_per_row, double host_us_per_row, double bytes_per_row) {
    std::printf("%-34s %9.3f us/row gpu  %9.3f us/row host-issued   %7.2f GB/s\n", tag, gpu_us_per_row, host_us_per_row,
                gbs(bytes_per_row, gpu_us_per_row));
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : kModel;
    const int v0 = argc > 2 ? std::atoi(argv[2]) : 0;               // the card's first vocabulary row (model.cpp:1906)
    const int rows = argc > 3 ? std::atoi(argv[3]) : kVocab / 4;    // 62080 = vstep
    const int NB = argc > 4 ? std::atoi(argv[4]) : 2048;            // rows per measurement
    if (rows <= 0 || NB <= 0) return 2;

    // ---- map only the file region this tensor's rows live in (never the whole 51 GiB file) ----
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror("open"); return 2; }
    struct stat sb;
    if (fstat(fd, &sb) != 0) return 2;
    const size_t HEAD = 24ull << 20;
    const uint8_t* hmap = (const uint8_t*) mmap(nullptr, HEAD, PROT_READ, MAP_PRIVATE, fd, 0);
    if (hmap == MAP_FAILED) { std::perror("mmap header"); return 2; }
    const Head th = find_tensor(hmap, HEAD, "token_embd.weight");
    munmap((void*) hmap, HEAD);
    const Blk ti = file_type_info(th.type);
    const size_t file_rb = (size_t) (th.ne[0] / ti.block) * ti.bytes;
    const size_t data_start = ((th.hdr_end + th.align - 1) / th.align) * th.align;
    const size_t tensor_abs = data_start + (size_t) th.off;      // gguf.cpp: the tensor's offset is relative to data_start
    const size_t file_abs = tensor_abs + (size_t) v0 * file_rb;  // rows [v0, v0+rows): contiguous in the file
    const size_t file_len = (size_t) rows * file_rb;
    if (file_abs + file_len > (size_t) sb.st_size) {
        std::fprintf(stderr, "embed_bench: rows [%d,%d) fall outside %s (%lld bytes)\n", v0, v0 + rows, path.c_str(),
                     (long long) sb.st_size);
        return 2;
    }
    const long pg = sysconf(_SC_PAGESIZE);
    const size_t amap_off = file_abs & ~(size_t) (pg - 1);
    const size_t amap_pad = file_abs - amap_off;
    std::printf("token_embd.weight: file type %u (block %d bytes %d) ne=[%lld,%lld] row_bytes=%zu\n", th.type, ti.block,
                ti.bytes, (long long) th.ne[0], (long long) th.ne[1], file_rb);
    std::printf("tensor bytes: data_start %zu + off %zu = %zu (align %llu), tensor total %zu\n", data_start,
                (size_t) th.off, tensor_abs, (unsigned long long) th.align, (size_t) th.ne[1] * file_rb);
    std::printf("shard rows [%d,%d): file bytes %zu..%zu (%.1f MiB), Q8_0 image %d rows x %d B = %.1f MiB\n", v0, v0 + rows,
                file_abs, file_abs + file_len, (double) file_len / (1 << 20), rows, kQ8RowBytes,
                (double) ((size_t) rows * kQ8RowBytes) / (1 << 20));
    const uint8_t* fmap = (const uint8_t*) mmap(nullptr, file_len + amap_pad, PROT_READ, MAP_PRIVATE, fd, (off_t) amap_off);
    if (fmap == MAP_FAILED) { std::perror("mmap region"); return 2; }
    const uint8_t* frows = fmap + amap_pad;

    // ---- the engine's own conversion: IQ4_XS rows -> f32 -> Q8_0 rows (tensor_convert.hpp:269-291) ----
    std::vector<uint8_t> q8((size_t) rows * kQ8RowBytes);
    const auto t_c0 = clk::now();
    {
        const int nt = 8;
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t)
            pool.emplace_back([&, t] {
                std::vector<float> f((size_t) kN);
                for (int r = t; r < rows; r += nt) {
                    fnx::conv::dequantize(th.type, frows + (size_t) r * file_rb, (size_t) kN, f.data());
                    fnx::conv::quantize_q8_0(f.data(), (size_t) kN, q8.data() + (size_t) r * kQ8RowBytes);
                }
            });
        for (auto& th2 : pool) th2.join();
    }
    const double conv_ms = us_since(t_c0) / 1000.0;
    std::printf("host IQ4_XS -> Q8_0 conversion of the shard: %.0f ms (%d threads, not part of a decode round)\n", conv_ms, 8);
    if (std::getenv("EMB_HOST_ONLY")) {   // no CUDA at all: check the header parse and the conversion first
        double s = 0, mx = 0;
        for (int r = 0; r < 16; ++r) {
            std::vector<float> f(kN);
            host_dequant_q8(q8.data() + (size_t) r * kQ8RowBytes, f.data());
            for (int j = 0; j < kN; ++j) { s += std::fabs(f[j]); mx = std::max(mx, (double) std::fabs(f[j])); }
        }
        std::printf("dequant of rows 0..15: mean |x| %.5f  max |x| %.4f  -> host-only mode, no GPU touched\n", s / (16.0 * kN), mx);
        return 0;
    }

    // ---- indices ----
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> dist(0, rows - 1);
    std::vector<int> hidx(NB);
    for (int& x : hidx) x = dist(rng);

    // ================= host path =================
    std::vector<float> hout((size_t) NB * kN);
    {   // (a) dequant only: read 2720, write 10240
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = clk::now();
            for (int i = 0; i < NB; ++i) host_dequant_q8(q8.data() + (size_t) hidx[i] * kQ8RowBytes, hout.data() + (size_t) i * kN);
            best = std::min(best, us_since(t0) / NB);
        }
        row("host dequant (Q8_0 -> f32)", best, (double) kQ8RowBytes + (double) kN * 4);
        // (a2) what embed_into adds on top: HC memcpys of the f32 row into h_.R0's streams (engine.cu:1135-1136)
        std::vector<float> r0((size_t) kD);
        double best2 = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = clk::now();
            for (int i = 0; i < NB; ++i) {
                host_dequant_q8(q8.data() + (size_t) hidx[i] * kQ8RowBytes, hout.data() + (size_t) i * kN);
                for (int c = 0; c < kHC; ++c)
                    std::memcpy(r0.data() + (size_t) c * kN, hout.data() + (size_t) i * kN, (size_t) kN * 4);
            }
            best2 = std::min(best2, us_since(t0) / NB);
        }
        row("host dequant + HC=4 memcpy into R0", best2, (double) kQ8RowBytes + (double) kN * 4 * (1 + 2 * kHC));
        std::printf("   HC fan-out alone: %.3f us/row\n", best2 - best);
    }

    // ================= device =================
    signal(SIGALRM, onalrm);
    alarm(55);   // the whole CUDA phase must stay under a minute
    CK(cudaFree(0));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    auto gpu_us = [&](int per) { float ms = 0.f; CK(cudaEventElapsedTime(&ms, ev0, ev1)); return (double) ms * 1000.0 / (double) per; };

    const size_t shard_bytes = (size_t) rows * kQ8RowBytes;
    uint8_t* d_shard = nullptr;
    CK(cudaMalloc((void**) &d_shard, shard_bytes));
    float* d_out = nullptr;                 // NB rows of f32 (and NB rows of HC copies for the fan-out variant)
    CK(cudaMalloc((void**) &d_out, (size_t) NB * kN * 4));
    float* d_out_hc = nullptr;
    CK(cudaMalloc((void**) &d_out_hc, (size_t) NB * kN * kHC * 4));
    int* d_idx = nullptr;
    CK(cudaMalloc((void**) &d_idx, (size_t) NB * sizeof(int)));
    CK(cudaMemcpy(d_idx, hidx.data(), (size_t) NB * sizeof(int), cudaMemcpyHostToDevice));
    uint8_t* d_raw = nullptr;               // raw Q8_0 rows uploaded instead of dequantized on the host
    CK(cudaMalloc((void**) &d_raw, (size_t) NB * kQ8RowBytes));
    float* d_r0 = nullptr;                  // the T=1 R0 row of one card (D floats) + its PLE row
    CK(cudaMalloc((void**) &d_r0, (size_t) (kD + kN) * 4));

    // (upload 1) the whole shard, from pageable heap memory
    {
        double ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            CK(cudaEventRecord(ev0, st));
            CK(cudaMemcpyAsync(d_shard, q8.data(), shard_bytes, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            ms = std::min(ms, gpu_us(1) / 1000.0);
        }
        std::printf("%-34s %9.1f ms total   %7.2f GB/s   (pageable host source)\n", "device shard upload", ms,
                    (double) shard_bytes / (ms * 1000.0) / 1000.0);
    }

    // (b) today's shape: f32 row from a pinned staging buffer
    float* pin_f32 = nullptr;
    CK(cudaHostAlloc((void**) &pin_f32, (size_t) NB * kN * 4, cudaHostAllocDefault));
    float* pin_r0 = nullptr;
    CK(cudaHostAlloc((void**) &pin_r0, (size_t) (kD + kN) * 4, cudaHostAllocDefault));
    uint8_t* pin_q8 = nullptr;              // a page-locked copy of the shard, for the raw-row DMA comparison
    if (cudaHostAlloc((void**) &pin_q8, shard_bytes, cudaHostAllocDefault) != cudaSuccess) {
        pin_q8 = nullptr;
        std::printf("cudaHostAlloc of the whole shard failed: skipping the page-locked raw-row comparison\n");
    } else std::memcpy(pin_q8, q8.data(), shard_bytes);
    CK(cudaMemcpy(d_out, pin_f32, (size_t) NB * kN * 4, cudaMemcpyHostToDevice));

    {   // f32 row + HC fan-out already in the pinned R0, then the per-card DMA of rows_upload (T=1: D + N floats)
        for (int i = 0; i < NB; ++i)
            host_dequant_q8(q8.data() + (size_t) hidx[i] * kQ8RowBytes, pin_f32 + (size_t) i * kN);
        double best = 1e30, bh = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = clk::now();
            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NB; ++i) {
                // embed_token's f32 row already staged, then embed_into's HC fan-out, both in pinned memory
                for (int c = 0; c < kHC; ++c) std::memcpy(pin_r0 + (size_t) c * kN, pin_f32 + (size_t) i * kN, (size_t) kN * 4);
                CK(cudaMemcpyAsync(d_r0, pin_r0, (size_t) (kD + kN) * 4, cudaMemcpyHostToDevice, st));
            }
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            best = std::min(best, gpu_us(NB));
            bh = std::min(bh, us_since(t0) / NB);
        }
        row2("pinned R0 DMA per card (T=1, D+N)", best, bh, (double) (kD + kN) * 4);
        double best3 = 1e30, bh3 = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = clk::now();
            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NB; ++i)
                CK(cudaMemcpyAsync(d_out + (size_t) i * kN, pin_f32 + (size_t) i * kN, (size_t) kN * 4, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            best3 = std::min(best3, gpu_us(NB));
            bh3 = std::min(bh3, us_since(t0) / NB);
        }
        row2("pinned 10 KB f32 row DMA", best3, bh3, (double) kN * 4);
    }
    {   // raw Q8_0 row DMA: pageable vs pinned, before and after cudaHostRegister of the heap table
        double best = 1e30, bh = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = clk::now();
            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NB; ++i)
                CK(cudaMemcpyAsync(d_raw + (size_t) i * kQ8RowBytes, q8.data() + (size_t) hidx[i] * kQ8RowBytes,
                                   kQ8RowBytes, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            best = std::min(best, gpu_us(NB));
            bh = std::min(bh, us_since(t0) / NB);
        }
        row2("raw Q8_0 row DMA (pageable)", best, bh, (double) kQ8RowBytes);
        if (pin_q8) {
            double bestp = 1e30, bhp = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t0 = clk::now();
                CK(cudaEventRecord(ev0, st));
                for (int i = 0; i < NB; ++i)
                    CK(cudaMemcpyAsync(d_raw + (size_t) i * kQ8RowBytes, pin_q8 + (size_t) hidx[i] * kQ8RowBytes,
                                       kQ8RowBytes, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev1, st));
                CK(cudaStreamSynchronize(st));
                bestp = std::min(bestp, gpu_us(NB));
                bhp = std::min(bhp, us_since(t0) / NB);
            }
            row2("raw Q8_0 row DMA (cudaHostAlloc)", bestp, bhp, (double) kQ8RowBytes);
        }

        // a second warm pass of the host dequant, so the pass below (after registration) has a fair comparison
        {
            double bw = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t0 = clk::now();
                for (int i = 0; i < NB; ++i) host_dequant_q8(q8.data() + (size_t) hidx[i] * kQ8RowBytes, hout.data() + (size_t) i * kN);
                bw = std::min(bw, us_since(t0) / NB);
            }
            row("host dequant (2nd pass, warm)", bw, (double) kQ8RowBytes + (double) kN * 4);
        }

        // (c) cudaHostRegister: the heap Q8_0 table (the mapping prod actually gathers from after conv::convert) and
        // the file mapping of the IQ4_XS rows (what the plan's wording asked for)
        const auto t_r0 = clk::now();
        const cudaError_t e1 = cudaHostRegister(q8.data(), shard_bytes, cudaHostRegisterDefault);
        const double ms_reg_heap = us_since(t_r0) / 1000.0;
        std::printf("%-34s %9.1f ms   %s\n", "cudaHostRegister Q8_0 heap slice", ms_reg_heap,
                    e1 == cudaSuccess ? "ok" : cudaGetErrorString(e1));
        const auto t_r1 = clk::now();
        const size_t reg_len = ((file_len + amap_pad + (size_t) pg - 1) / (size_t) pg) * (size_t) pg;
        const cudaError_t e2 = cudaHostRegister((void*) fmap, reg_len, cudaHostRegisterDefault);
        const double ms_reg_map = us_since(t_r1) / 1000.0;
        std::printf("%-34s %9.1f ms   %s\n", "cudaHostRegister IQ4_XS mmap", ms_reg_map,
                    e2 == cudaSuccess ? "ok" : cudaGetErrorString(e2));
        cudaGetLastError();   // clear a failed probe so it cannot look like a launch failure below
        if (e1 == cudaSuccess) {
            double best2 = 1e30, bh2 = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t0 = clk::now();
                CK(cudaEventRecord(ev0, st));
                for (int i = 0; i < NB; ++i)
                    CK(cudaMemcpyAsync(d_raw + (size_t) i * kQ8RowBytes, q8.data() + (size_t) hidx[i] * kQ8RowBytes,
                                       kQ8RowBytes, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev1, st));
                CK(cudaStreamSynchronize(st));
                best2 = std::min(best2, gpu_us(NB));
                bh2 = std::min(bh2, us_since(t0) / NB);
            }
            row2("raw Q8_0 row DMA (registered)", best2, bh2, (double) kQ8RowBytes);
            double ms = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaEventRecord(ev0, st));
                CK(cudaMemcpyAsync(d_shard, q8.data(), shard_bytes, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev1, st));
                CK(cudaStreamSynchronize(st));
                ms = std::min(ms, gpu_us(1) / 1000.0);
            }
            std::printf("%-34s %9.1f ms total   %7.2f GB/s   (registered host source)\n", "device shard upload", ms,
                        (double) shard_bytes / (ms * 1000.0) / 1000.0);
        }
        // and the host dequant of the registered table, to show registration changes nothing there
        {
            double best2 = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t0 = clk::now();
                for (int i = 0; i < NB; ++i) host_dequant_q8(q8.data() + (size_t) hidx[i] * kQ8RowBytes, hout.data() + (size_t) i * kN);
                best2 = std::min(best2, us_since(t0) / NB);
            }
            row("host dequant (registered table)", best2, (double) kQ8RowBytes + (double) kN * 4);
        }
    }

    // (2) device-resident dequant. Timed with CUDA events, not wall-clock syncs: this card is 80-95% busy with the
    // prod server, and a stream sync then waits whole timeslices (hundreds of us) for a 2 us kernel. Best group wins.
    {
        k_embed_shard<1><<<NB, kN / 32, 0, st>>>(d_shard, d_idx, d_out);   // warm
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        const int NG = 4, PER = 4;
        double best = 1e30, besthc = 1e30, probe = 1e30, smem = 1e30, smemhc = 1e30;
        for (int g = 0; g < NG; ++g) {
            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < PER; ++r) k_embed_shard<1><<<NB, kN / 32, 0, st>>>(d_shard, d_idx, d_out);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            best = std::min(best, gpu_us(PER * NB));

            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < PER; ++r) k_embed_shard<kHC><<<NB, kN / 32, 0, st>>>(d_shard, d_idx, d_out_hc);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            besthc = std::min(besthc, gpu_us(PER * NB));

            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < PER; ++r) k_read_probe<<<NB, 256, 0, st>>>(d_shard, d_idx, d_raw, NB);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            probe = std::min(probe, gpu_us(PER * NB));

            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < PER; ++r) k_embed_smem<1><<<NB, 128, 0, st>>>(d_shard, d_idx, d_out);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            smem = std::min(smem, gpu_us(PER * NB));

            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < PER; ++r) k_embed_smem<kHC><<<NB, 128, 0, st>>>(d_shard, d_idx, d_out_hc);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            smemhc = std::min(smemhc, gpu_us(PER * NB));
        }
        row("device dequant, 2048-row launch", best, (double) kQ8RowBytes + (double) kN * 4);
        row("device dequant + HC fan-out", besthc, (double) kQ8RowBytes + (double) kN * 4 * kHC);
        row("device dequant smem, batched", smem, (double) kQ8RowBytes + (double) kN * 4);
        row("device dequant smem + HC, batched", smemhc, (double) kQ8RowBytes + (double) kN * 4 * kHC);
        row("device read-only probe (floor)", probe, (double) kQ8RowBytes);

        // single row per launch, the row index read from device memory (k_chain_embed's shape)
        const int NS = 512;
        double bsa = 1e30, bshc = 1e30, bsrp = 1e30, api = 1e30, sync_each = 1e30, bs1 = 1e30, bs4 = 1e30;
        for (int g = 0; g < 3; ++g) {
            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NS; ++i) k_embed_shard<1><<<1, kN / 32, 0, st>>>(d_shard, d_idx + i, d_out);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            bsa = std::min(bsa, gpu_us(NS));

            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NS; ++i) k_embed_shard<kHC><<<1, kN / 32, 0, st>>>(d_shard, d_idx + i, d_out_hc);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            bshc = std::min(bshc, gpu_us(NS));

            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NS; ++i) k_read_probe<<<1, 256, 0, st>>>(d_shard, d_idx + i, d_raw, 1);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            bsrp = std::min(bsrp, gpu_us(NS));

            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NS; ++i) k_embed_smem<1><<<1, 128, 0, st>>>(d_shard, d_idx + i, d_out);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            bs1 = std::min(bs1, gpu_us(NS));

            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < NS; ++i) k_embed_smem<kHC><<<1, 128, 0, st>>>(d_shard, d_idx + i, d_out_hc);
            CK(cudaEventRecord(ev1, st));
            CK(cudaStreamSynchronize(st));
            bs4 = std::min(bs4, gpu_us(NS));

            // the host's own cudaLaunchKernel cost per round: the wall time of the calls, before the queue drains
            const auto t0 = clk::now();
            for (int i = 0; i < NS; ++i) k_embed_shard<1><<<1, kN / 32, 0, st>>>(d_shard, d_idx + i, d_out);
            const double host = us_since(t0) / NS;
            CK(cudaStreamSynchronize(st));
            api = std::min(api, host);

            const auto t1 = clk::now();
            for (int i = 0; i < 128; ++i) {
                k_embed_shard<1><<<1, kN / 32, 0, st>>>(d_shard, d_idx + i, d_out);
                CK(cudaStreamSynchronize(st));
            }
            sync_each = std::min(sync_each, us_since(t1) / 128.0);   // wall: includes waiting behind prod's kernels
        }
        row("device dequant, single-row GPU", bsa, (double) kQ8RowBytes + (double) kN * 4);
        row("device dequant + HC, single GPU", bshc, (double) kQ8RowBytes + (double) kN * 4 * kHC);
        row("device read probe, single GPU", bsrp, (double) kQ8RowBytes);
        row("device dequant smem, single GPU", bs1, (double) kQ8RowBytes + (double) kN * 4);
        row("device dequant smem + HC, single", bs4, (double) kQ8RowBytes + (double) kN * 4 * kHC);
        row("launch API cost per single row", api, (double) kQ8RowBytes + (double) kN * 4);
        row("single row + sync (contended)", sync_each, (double) kQ8RowBytes + (double) kN * 4);

        // what one card can move at all right now (a D2D copy of the same 84 MB the HC fan-out writes): the ceiling
        // the dequant kernel is measured against, on a card the prod server is using
        {
            double bw = 0.0;
            for (int g = 0; g < 3; ++g) {
                CK(cudaEventRecord(ev0, st));
                CK(cudaMemcpyAsync(d_out_hc, d_out, (size_t) NB * kN * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaEventRecord(ev1, st));
                CK(cudaStreamSynchronize(st));
                bw = std::max(bw, (double) ((size_t) NB * kN * 4 * 2) / gpu_us(1) / 1000.0);
            }
            std::printf("%-34s %12.2f GB/s   (21 MiB read + 21 MiB written, D2D)\n", "device copy ceiling right now", bw);
        }

        // (3) bit-exactness: 200 rows, device kernel vs host embed_token loop
        const int NX = 200;
        std::vector<int> x(NX);
        for (int& i : x) i = dist(rng);
        int* d_x = nullptr;
        CK(cudaMalloc((void**) &d_x, (size_t) NX * sizeof(int)));
        CK(cudaMemcpy(d_x, x.data(), (size_t) NX * sizeof(int), cudaMemcpyHostToDevice));
        float* d_xx = nullptr;
        CK(cudaMalloc((void**) &d_xx, (size_t) NX * kN * 4));
        k_embed_shard<1><<<NX, kN / 32, 0, st>>>(d_shard, d_x, d_xx);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        std::vector<float> back((size_t) NX * kN);
        for (int variant = 0; variant < 2; ++variant) {
            if (variant == 0) k_embed_shard<1><<<NX, kN / 32, 0, st>>>(d_shard, d_x, d_xx);
            else k_embed_smem<1><<<NX, 128, 0, st>>>(d_shard, d_x, d_xx);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(back.data(), d_xx, (size_t) NX * kN * 4, cudaMemcpyDeviceToHost));
            int mism = 0, first = -1;
            float hv = 0, dv = 0;
            for (int i = 0; i < NX; ++i) {
                std::vector<float> hh(kN);
                host_dequant_q8(q8.data() + (size_t) x[i] * kQ8RowBytes, hh.data());
                if (std::memcmp(hh.data(), back.data() + (size_t) i * kN, (size_t) kN * 4) != 0) {
                    ++mism;
                    if (first < 0)
                        for (int j = 0; j < kN; ++j)
                            if (hh[j] != back[(size_t) i * kN + j]) { first = j; hv = hh[j]; dv = back[(size_t) i * kN + j]; break; }
                }
            }
            std::printf("%-34s %d/%d rows differ", variant ? "bit-exactness, smem kernel (200)" : "bit-exactness (200 rows)",
                        mism, NX);
            if (first >= 0) std::printf("  first at col %d: host %.9g (%08x) device %.9g (%08x)", first, hv,
                                        *(unsigned*) &hv, dv, *(unsigned*) &dv);
            std::printf("\n");
        }

        CK(cudaFree(d_x));
        CK(cudaFree(d_xx));
    }

    alarm(0);
    size_t freeb = 0, totb = 0;
    cudaMemGetInfo(&freeb, &totb);
    std::printf("device memory at exit: %.0f MiB free of %.0f MiB\n", (double) freeb / (1 << 20), (double) totb / (1 << 20));
    std::printf("total bench wall: %.1f s\n", us_since(t_c0) / 1e6);
    return 0;
}
