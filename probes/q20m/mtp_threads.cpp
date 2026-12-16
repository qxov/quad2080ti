// probes/q20m/mtp_threads.cpp - the draft layer's experts.bin unpack is the one load phase this box waits on that is
// pure host work: 707 788 800 bytes read, 1.42 GiB of Q4_0 blocks written, one thread. FNX_MTP_THREADS raises that to
// several threads. This gate answers the only question that matters before using it: are the bytes the same?
//
// It compiles the ENGINE's own unpack - engine/src/split/src/mtp_experts.hpp, the file model.cpp calls - and runs it at
// 1, 8 and 16 threads over the real mtp/rt/experts.bin, then hashes each of the three buffers (gate, up, down) with
// MD5 and compares the buffers against the first run byte for byte. Equal hashes and no mismatch: the thread count does
// not touch a value. Any difference is named exactly: buffer, byte offset, which expert and row that offset is, the
// value each run wrote, and the surrounding bytes in hex.
//
// Why the answer should be yes, and what this proves anyway: an expert's rows are computed from its own blob and land
// at [expert][row] of each buffer, so the experts are dealt out in ranges that touch disjoint bytes - but the claim
// rests on the ranges being a partition and on both paths calling the same row() function, and a probe that reads the
// real file is cheaper than a wrong draft layer on four cards.
//
// Nothing here opens a card, and nothing here is linked into the engine.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mtp_experts.hpp"   // the engine's unpack: mtp_q2_geom, mtp_q2_parse, mtp_q2_threads

namespace {

// ---------------------------------------------------------------- MD5 (RFC 1321), the buffer hashes
// Small and standard because md5sum cannot be pointed at a buffer that never touches the disk. It is checked against
// the RFC's own vectors below before it is trusted with anything.
struct Md5 {
    uint32_t a = 0x67452301u, b = 0xefcdab89u, c = 0x98badcfeu, d = 0x10325476u;   // RFC 1321's four registers
    uint64_t bits = 0;
    uint8_t block[64];
    size_t have = 0;

    static uint32_t rol(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

    void step(const uint8_t* p) {
        static const uint32_t K[64] = {
            0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
            0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
            0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
            0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
            0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
            0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
            0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
            0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
        };
        static const int S[64] = {
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
            5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
            4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        };
        uint32_t w[16];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t) p[i * 4] | ((uint32_t) p[i * 4 + 1] << 8) | ((uint32_t) p[i * 4 + 2] << 16) |
                   ((uint32_t) p[i * 4 + 3] << 24);
        uint32_t A = a, B = b, C = c, D = d;
        for (int i = 0; i < 64; ++i) {
            uint32_t f;
            int g;
            if (i < 16) { f = (B & C) | (~B & D); g = i; }
            else if (i < 32) { f = (D & B) | (~D & C); g = (5 * i + 1) & 15; }
            else if (i < 48) { f = B ^ C ^ D; g = (3 * i + 5) & 15; }
            else { f = C ^ (B | ~D); g = (7 * i) & 15; }
            f = f + A + K[i] + w[g];
            A = D;
            D = C;
            C = B;
            B = B + rol(f, S[i]);
        }
        a += A;
        b += B;
        c += C;
        d += D;
    }

    void add(const uint8_t* p, size_t n) {
        bits += (uint64_t) n * 8;
        while (n) {
            const size_t k = std::min(n, 64 - have);
            std::memcpy(block + have, p, k);
            have += k;
            p += k;
            n -= k;
            if (have == 64) {
                step(block);
                have = 0;
            }
        }
    }

    std::string hex() {
        uint8_t tail[72];
        std::memset(tail, 0, sizeof tail);
        std::memcpy(tail, block, have);
        tail[have] = 0x80;
        const size_t pad = (have < 56) ? 64 : 128;
        const uint64_t bits_le = bits;
        for (int i = 0; i < 8; ++i) tail[pad - 8 + i] = (uint8_t) (bits_le >> (8 * i));
        for (size_t off = 0; off < pad; off += 64) step(tail + off);
        char out[33];
        const uint32_t v[4] = {a, b, c, d};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                std::snprintf(out + i * 8 + j * 2, 3, "%02x", (v[i] >> (8 * j)) & 0xffu);
        return out;
    }
};

std::string md5_of(const std::vector<uint8_t>& v) {
    Md5 m;
    constexpr size_t CHUNK = 1u << 20;
    for (size_t off = 0; off < v.size(); off += CHUNK) m.add(v.data() + off, std::min(CHUNK, v.size() - off));
    return m.hex();
}

// the RFC's two first vectors: the hash is only used below if this says ok
bool md5_selftest() {
    const char* names[2] = {"", "abc"};
    const char* want[2] = {"d41d8cd98f00b204e9800998ecf8427e", "900150983cd24fb0d6963f7d28e17f72"};
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        Md5 m;
        m.add((const uint8_t*) names[i], std::strlen(names[i]));
        const std::string got = m.hex();
        if (got != want[i]) {
            std::fprintf(stderr, "MTP md5 self-test FAILED on \"%s\": got %s, want %s\n", names[i], got.c_str(), want[i]);
            ok = false;
        }
    }
    return ok;
}

// ---------------------------------------------------------------- the three buffers, named
struct Buffers {
    std::vector<uint8_t> gate, up, down;
    std::string h_gate, h_up, h_down;
};

// which expert and row a byte offset of one buffer belongs to, so a mismatch names the model's piece, not an index
std::string where_gate(const fnx::MtpQ2Geom& g, size_t off) {
    const size_t per = (size_t) g.F * g.qrow_gu;
    const size_t e = off / per, r = (off % per) / g.qrow_gu, c = off % g.qrow_gu;
    char buf[128];
    std::snprintf(buf, sizeof buf, "expert %zu, row %zu, Q4_0 block %zu, byte %zu", e, r, c / 18, c % 18);
    return buf;
}
std::string where_down(const fnx::MtpQ2Geom& g, size_t off) {
    const size_t per = (size_t) g.H * g.qrow_d;
    const size_t e = off / per, r = (off % per) / g.qrow_d, c = off % g.qrow_d;
    char buf[128];
    std::snprintf(buf, sizeof buf, "expert %zu, row %zu, Q4_0 block %zu, byte %zu", e, r, c / 18, c % 18);
    return buf;
}

// the first differing bytes, as hex around the offset: what the two runs wrote and where they are
void report_diff(const char* name, const std::vector<uint8_t>& want, const std::vector<uint8_t>& got,
                 const fnx::MtpQ2Geom& g, bool down) {
    if (want.size() != got.size()) {
        std::printf("MISMATCH %s: sizes differ, %zu vs %zu\n", name, want.size(), got.size());
        return;
    }
    size_t n_diff = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (want[i] != got[i]) ++n_diff;
    size_t first = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (want[i] != got[i]) { first = i; break; }
    std::printf("MISMATCH %s: %zu byte(s) differ, first at offset 0x%zx (%s)\n", name, n_diff, first,
                (down ? where_down(g, first) : where_gate(g, first)).c_str());
    const size_t lo = first < 16 ? 0 : first - 16, hi = first + 16 <= want.size() ? first + 16 : want.size();
    std::printf("  want at 0x%zx:", lo);
    for (size_t i = lo; i < hi; ++i) std::printf(" %02x%s", want[i], i == first ? "*" : "");
    std::printf("\n  got  at 0x%zx:", lo);
    for (size_t i = lo; i < hi; ++i) std::printf(" %02x%s", got[i], i == first ? "*" : "");
    std::printf("\n");
}

// ---------------------------------------------------------------- one run
Buffers run(const std::string& path, const fnx::MtpQ2Geom& g, int threads, double* ms) {
    Buffers b;
    const auto t0 = std::chrono::steady_clock::now();
    fnx::mtp_q2_parse(path, g, threads, b.gate, b.up, b.down);
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    b.h_gate = md5_of(b.gate);
    b.h_up = md5_of(b.up);
    b.h_down = md5_of(b.down);
    return b;
}

// read the whole file once, discard: every measured run then sees the same page cache
double warm(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return -1.0;
    std::vector<uint8_t> buf(32u << 20);
    const auto t0 = std::chrono::steady_clock::now();
    size_t total = 0;
    for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;) total += n;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fclose(f);
    std::printf("MTP pre-read (not part of any measured run): %zu bytes in %.0f ms (%.2f GiB/s)\n", total, s * 1000.0,
                (double) total / (double) (1ull << 30) / (s > 0 ? s : 1.0));
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    std::string path = "/home/akuksov/projects/quad2080ti/tirex999/Strata-data/mtp/rt/experts.bin";
    std::vector<int> threads{1, 8, 16};
    int H = 2560, F = 640, NE = 512;
    bool do_warm = true;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", k.c_str()); std::exit(2); return ""; }
            return argv[++i];
        };
        if (k[0] != '-') path = k;
        else if (k == "--threads") {
            threads.clear();
            std::string v = val();
            for (size_t p = 0; p <= v.size();) {
                const size_t c = v.find(',', p);
                const std::string one = v.substr(p, c == std::string::npos ? std::string::npos : c - p);
                if (!one.empty()) threads.push_back(std::atoi(one.c_str()));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else if (k == "--geom") {   // H,F,NE
            const std::string v = val();
            std::sscanf(v.c_str(), "%d,%d,%d", &H, &F, &NE);
        } else if (k == "--no-warm") do_warm = false;
        else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); return 2; }
    }
    if (!md5_selftest()) return 2;
    const fnx::MtpQ2Geom g = fnx::mtp_q2_geom(H, F, NE);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "MTP: cannot open %s\n", path.c_str()); return 2; }
    std::fseek(f, 0, SEEK_END);
    const long long fsz = std::ftell(f);
    std::fclose(f);
    std::printf("MTP mode: file=%s bytes=%lld (want %lld for %d experts x %zu) geom H=%d F=%d NE=%d md5 self-test=ok\n",
                path.c_str(), fsz, (long long) g.blob * g.NE, NE, g.blob, H, F, NE);
    if (fsz != (long long) g.blob * g.NE) {
        std::fprintf(stderr, "MTP: %s holds %lld bytes, the geometry wants %lld\n", path.c_str(), fsz, (long long) g.blob * g.NE);
        return 2;
    }
    if (do_warm) warm(path);

    Buffers base;   // the first run's buffers: every later run is compared against these, then its own go out of scope
    double first_ms = 0.0;
    bool same = true, hashes_equal = true;
    for (size_t i = 0; i < threads.size(); ++i) {
        const int nth = threads[i];
        double ms = 0.0;
        Buffers now = run(path, g, nth, &ms);
        if (i == 0) {
            std::printf("MTP threads=%-3d gate=%s up=%s down=%s  %.1f ms  %.2f GiB/s of file  (every later run is compared "
                        "against this one)\n", nth, now.h_gate.c_str(), now.h_up.c_str(), now.h_down.c_str(), ms,
                        ((double) g.blob * g.NE / (1ULL << 30)) / (ms / 1000.0));
            first_ms = ms;
            base = std::move(now);
        } else {
            std::printf("MTP threads=%-3d gate=%s up=%s down=%s  %.1f ms  %.2f GiB/s of file  x%.2f against threads=%d\n", nth,
                        now.h_gate.c_str(), now.h_up.c_str(), now.h_down.c_str(), ms,
                        ((double) g.blob * g.NE / (1ULL << 30)) / (ms / 1000.0), first_ms / ms, threads[0]);
            const bool ok = base.gate == now.gate && base.up == now.up && base.down == now.down;
            if (!ok) {
                same = false;
                if (base.gate != now.gate) report_diff("gate", base.gate, now.gate, g, false);
                if (base.up != now.up) report_diff("up", base.up, now.up, g, false);
                if (base.down != now.down) report_diff("down", base.down, now.down, g, true);
            }
            std::printf("MTP compare threads=%d vs %d: %s\n", threads[0], nth, ok ? "byte-identical" : "MISMATCH");
            if (now.h_gate != base.h_gate || now.h_up != base.h_up || now.h_down != base.h_down) hashes_equal = false;
        }
    }
    std::printf("MTP mode: cases=%zu byte-identical=%d hashes-equal=%d\n", threads.size(),
                same ? (int) threads.size() - 1 : 0, hashes_equal);
    return (same && hashes_equal) ? 0 : 1;
}
