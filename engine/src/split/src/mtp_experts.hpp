// src/mtp_experts.hpp - the draft layer's experts.bin unpack, as ONE function the engine and the byte-for-byte gate
// tool both compile (probes/q20m). It was a loop inside MtpFiles in model.cpp; moving it here costs model.cpp nothing
// and buys the gate a way to run the real unpack at 1, 8, 16 threads and compare the bytes.
//
// What the file holds: NEXP experts, one blob each (BLOB bytes, fixed by the geometry), and the blob is Q2_0-ish:
// gate/up rows interleaved (H/4 bytes each), then the down rows (F/4 bytes each), then the fp16 scales (gate/up rows
// first, 2 bytes per 64 values, then the down rows'). Every value pair is 2 bits, so a Q2_0 code is 0..3; the unpack
// writes Q4_0 blocks (18 bytes per 32 values: the scale, then 16 nibbles) with the code raised by 7, so the same scale
// serves both halves of a Q2_0 block and the decode kernels need no other change.
//
// Why the thread count cannot change a byte: an expert's rows depend on nothing but its own blob, and the three output
// buffers are indexed [expert][row], so the experts are dealt out in ranges that touch disjoint bytes. One thread reads
// the blobs in order with std::fread, as always; above one thread each range preads its own blobs. Same inputs per
// expert, same row function, same output addresses.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "env.hpp"

#ifdef _WIN32
#include <cstdio>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fnx {

// the geometry of Strata's experts.bin for one model shape: H = the model's width, F = an expert's FF width, NE = the
// experts per layer. Offsets inside one expert's blob, then the Q4_0 row sizes of the three output buffers.
struct MtpQ2Geom {
    int H, F, NE;
    size_t row_gu, row_d;      // a stored row: H/4 and F/4 bytes of codes
    size_t sc_gu, sc_d;        // a row's scales: H/64 and F/64 pairs of fp16 bits
    size_t o_d, o_gs, o_ds;    // where the down codes, the gate/up scales and the down scales start
    size_t blob;               // one expert
    size_t qrow_gu, qrow_d;    // one unpacked row: n/32 Q4_0 blocks of 18 bytes
};

inline constexpr MtpQ2Geom mtp_q2_geom(int H, int F, int NE) {
    // nvcc 12.4 (edg) rejects an uninitialized local in a constexpr function; the zero fill is then
    // overwritten by the twelve assignments below, so the value this returns is the same as before.
    MtpQ2Geom g{};
    g.H = H;
    g.F = F;
    g.NE = NE;
    g.row_gu = (size_t) H / 4;
    g.row_d = (size_t) F / 4;
    g.sc_gu = (size_t) H / 64;
    g.sc_d = (size_t) F / 64;
    g.o_d = 2ull * (size_t) F * g.row_gu;
    g.o_gs = g.o_d + (size_t) H * g.row_d;
    g.o_ds = g.o_gs + 2ull * (size_t) F * g.sc_gu * 2;
    g.blob = g.o_ds + (size_t) H * g.sc_d * 2;
    g.qrow_gu = (size_t) H / 32 * 18;
    g.qrow_d = (size_t) F / 32 * 18;
    return g;
}

// one row: codes (n/4 bytes) and n/64 fp16 scales in, n/32 Q4_0 blocks out. This is the engine's own row(), unchanged;
// both paths below call it, so no thread count can round a value differently.
inline void mtp_q2_row(const uint8_t* codes, const uint8_t* scales, int n, uint8_t* out) {
    for (int b = 0; b < n / 64; ++b) {
        uint16_t d;
        std::memcpy(&d, scales + b * 2, 2);
        const uint8_t* c = codes + b * 16;
        auto code = [&](int j) { return (c[j / 4] >> (2 * (j % 4))) & 3; };
        for (int h = 0; h < 2; ++h) {
            uint8_t* o = out + (size_t) (2 * b + h) * 18;
            std::memcpy(o, &d, 2);
            for (int i = 0; i < 16; ++i)
                o[2 + i] = (uint8_t) ((code(32 * h + i) + 7) | ((code(32 * h + 16 + i) + 7) << 4));
        }
    }
}

// one expert, already in `blob`: its gate/up/down rows into the three buffers at expert `e`. Every byte this writes is
// at [e][...], so experts never share a byte.
inline void mtp_q2_expert(const MtpQ2Geom& g, const uint8_t* blob, uint8_t* gate_b, uint8_t* up_b, uint8_t* down_b, int e) {
    for (int r = 0; r < g.F; ++r) {
        mtp_q2_row(&blob[(2 * r) * g.row_gu], &blob[g.o_gs + (2 * r) * g.sc_gu * 2], g.H, &gate_b[((size_t) e * g.F + r) * g.qrow_gu]);
        mtp_q2_row(&blob[(2 * r + 1) * g.row_gu], &blob[g.o_gs + (2 * r + 1) * g.sc_gu * 2], g.H, &up_b[((size_t) e * g.F + r) * g.qrow_gu]);
    }
    for (int r = 0; r < g.H; ++r)
        mtp_q2_row(&blob[g.o_d + r * g.row_d], &blob[g.o_ds + r * g.sc_d * 2], g.F, &down_b[((size_t) e * g.H + r) * g.qrow_d]);
}

// FNX_MTP_THREADS: how many threads unpack experts.bin. Unset or 0 (the default) is min(16, the machine's threads);
// 1 is the engine's standing single-thread loop, exactly the code this replaced. A value above the expert count is
// cut to it (there is nothing left to split), and a non-numeric value is the usual error naming the variable.
inline int mtp_q2_threads(int experts) {
    const long long want = env_int("FNX_MTP_THREADS", 0);
    long long n = want;
    if (n <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        n = std::min<long long>(16, hw ? (long long) hw : 1);
    }
    if (n > experts) n = experts;
    return (int) n;
}

// The whole file into gate_b / up_b / down_b, which this sizes. nthreads <= 1: the sequential std::fread loop, exactly
// as the engine has always run it. Above 1: the experts are split into contiguous ranges, one thread each, each with
// its own blob buffer read by pread. A short blob is the same error either way.
inline void mtp_q2_parse(const std::string& path, const MtpQ2Geom& g, int nthreads,
                         std::vector<uint8_t>& gate_b, std::vector<uint8_t>& up_b, std::vector<uint8_t>& down_b) {
    gate_b.resize((size_t) g.NE * g.F * g.qrow_gu);
    up_b.resize((size_t) g.NE * g.F * g.qrow_gu);
    down_b.resize((size_t) g.NE * g.H * g.qrow_d);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > g.NE) nthreads = g.NE;

    if (nthreads == 1) {   // the standing path, byte for byte what this loop always was
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path);
        std::vector<uint8_t> blob(g.blob);
        for (int e = 0; e < g.NE; ++e) {
            if (std::fread(blob.data(), 1, g.blob, f) != g.blob) {
                std::fclose(f);
                throw std::runtime_error("mtp: experts.bin is truncated");
            }
            mtp_q2_expert(g, blob.data(), gate_b.data(), up_b.data(), down_b.data(), e);
        }
        std::fclose(f);
        return;
    }

    // the ranges: NE experts over nthreads threads, the short ones first, so a thread never gets two more than another
    const int per = g.NE / nthreads, extra = g.NE % nthreads;
    std::vector<int> lo((size_t) nthreads + 1);
    for (int k = 0; k < nthreads; ++k)
        lo[(size_t) k + 1] = lo[(size_t) k] + per + (k < extra ? 1 : 0);
    std::vector<std::string> errs((size_t) nthreads);
    std::vector<std::thread> th;
    for (int k = 0; k < nthreads; ++k)
        th.emplace_back([&, k] {
            try {
#ifdef _WIN32
                std::FILE* f = std::fopen(path.c_str(), "rb");
                if (!f) throw std::runtime_error("mtp: cannot open " + path);
#else
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0) throw std::runtime_error("mtp: cannot open " + path);
#endif
                std::vector<uint8_t> blob(g.blob);
                for (int e = lo[(size_t) k]; e < lo[(size_t) k + 1]; ++e) {
#ifdef _WIN32
                    const bool ok = std::fseek(f, (long) ((off_t) (long long) e * (long long) g.blob), SEEK_SET) == 0 &&
                                    std::fread(blob.data(), 1, g.blob, f) == g.blob;
#else
                    size_t got = 0;
                    bool ok = true;
                    while (got < g.blob) {   // pread of a whole blob: a range's blobs are read in order, as one stream would
                        const ssize_t n = ::pread(fd, blob.data() + got, g.blob - got, (off_t) ((long long) e * (long long) g.blob + (long long) got));
                        if (n < 0 && errno == EINTR) continue;
                        if (n <= 0) { ok = false; break; }
                        got += (size_t) n;
                    }
#endif
                    if (!ok) {
#ifdef _WIN32
                        std::fclose(f);
#else
                        ::close(fd);
#endif
                        throw std::runtime_error("mtp: experts.bin is truncated");
                    }
                    mtp_q2_expert(g, blob.data(), gate_b.data(), up_b.data(), down_b.data(), e);
                }
#ifdef _WIN32
                std::fclose(f);
#else
                ::close(fd);
#endif
            } catch (const std::exception& ex) {
                errs[(size_t) k] = ex.what();
            } catch (...) {
                errs[(size_t) k] = "mtp: experts.bin: unknown error";
            }
        });
    for (std::thread& t : th) t.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
}

}  // namespace fnx
