// The load-time split of a Q8_0 tensor into the split layout (src/kernels/kq8split.cu), checked byte for byte against
// the host loop it replaced in the loader (Up::dense): the same 34-byte blocks in, the two answers' q and d compared as
// bytes.  A permutation, so there is nothing to tolerate: one different byte is a bug in the kernel or in the slicing.
// Each case compares three: the loader's old loop, load_pipe.hpp's q8_split_host (EXP-LOAD-WT's split, the same loop
// before the upload instead of after it), and the card's kernel.
//
//   split_q8split_parity [MODEL.gguf [TENSOR]]        (exit 0: everything matched)
//
// The synthetic part draws its blocks from a fixed seed, so two runs ask the same question, and its block counts sit on
// the kernel's own run size (256 Q8_0 blocks), on the edges of it, and on the edges of the loader's slices (a slice is
// a whole number of 8-block runs).  Every case runs over the slices the loader would use (FNX_Q8SPLIT_CHUNK_MIB, 256
// MiB by default) and over smaller ones.
//
// With a GGUF on the command line the same comparison runs on real bytes: by default the largest Q8_0 tensor whose name
// reads like a dense matrix (attention, shared expert, output: never a routed one), its first bytes up to the cap
// below, so the card holds a little over half a GiB and the run is safe beside a loaded engine.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/gguf.hpp"
#include "../src/kernels.hpp"
#include "../src/load_pipe.hpp"   // q8_split_host: the EXP-LOAD-WT split, the same loop before the upload instead of after it

namespace {

constexpr size_t MIB = 1 << 20;
// the GGUF part takes at most this many Q8_0 bytes of the tensor: the card then holds those bytes plus the split ones
constexpr size_t GGUF_MAX_MIB = 256;

bool g_failed = false;

// the loader's host loop as it was: the scale out of the block's first two bytes, its 32 values out of the rest
void host_split(const uint8_t* h, size_t nblk, std::vector<int8_t>& q, std::vector<uint16_t>& d) {
    q.resize(nblk * 32);
    d.resize(nblk);
    for (size_t b = 0; b < nblk; ++b) {
        std::memcpy(&d[b], &h[b * 34], 2);
        std::memcpy(&q[b * 32], &h[b * 34 + 2], 32);
    }
}

std::string hex(const uint8_t* p, size_t n) {
    std::string s;
    char buf[8];
    for (size_t i = 0; i < n; ++i) {
        std::snprintf(buf, sizeof buf, "%02x", p[i]);
        s += buf;
    }
    return s;
}

// one case: the nblk blocks at h split on the host and on the card over slices of slice_bytes (0: one slice), every
// byte of q and of d compared.  Returns the number of bytes compared.
size_t run_case(const char* what, const uint8_t* h, size_t nblk, size_t slice_bytes) {
    std::vector<int8_t> hq;
    std::vector<uint16_t> hd;
    host_split(h, nblk, hq, hd);

    // EXP-LOAD-WT's split (load_pipe.hpp's q8_split_host) on the same bytes: it is that loop verbatim, run before the
    // upload instead of after it, so it has to agree with the loop above and with the card, byte for byte
    std::vector<int8_t> lq;
    std::vector<uint16_t> ld;
    fnx::q8_split_host(h, nblk * 34, lq, ld);
    size_t host_vs_host = 0;
    for (size_t i = 0; i < lq.size(); ++i) host_vs_host += (lq[i] != hq[i]);
    for (size_t i = 0; i < ld.size(); ++i) host_vs_host += ((const uint8_t*) ld.data())[i] != ((const uint8_t*) hd.data())[i];
    if (host_vs_host) {
        g_failed = true;
        std::printf("FAIL  %-12s nblk=%-8zu            %zu bytes of the host split before the upload differ from the loader's loop\n",
                    what, nblk, host_vs_host);
    }

    const size_t in = nblk * 34, oq = nblk * 32, od = nblk * 2;
    void *hs = nullptr, *dq = nullptr, *dd = nullptr;
    if (cudaMalloc(&hs, in ? in : 1) != cudaSuccess) throw std::runtime_error("cudaMalloc: the Q8_0 blocks");
    if (cudaMalloc(&dq, oq ? oq : 1) != cudaSuccess) throw std::runtime_error("cudaMalloc: q");
    if (cudaMalloc(&dd, od ? od : 1) != cudaSuccess) throw std::runtime_error("cudaMalloc: d");
    if (in && cudaMemcpy(hs, h, in, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("upload");
    fnx::q8_split_slices(hs, (int8_t*) dq, (uint16_t*) dd, nblk, slice_bytes, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the split kernel failed");
    std::vector<uint8_t> gq(oq), gd(od);
    if (oq && cudaMemcpy(gq.data(), dq, oq, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("read back q");
    if (od && cudaMemcpy(gd.data(), dd, od, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("read back d");
    cudaFree(hs);
    cudaFree(dq);
    cudaFree(dd);

    const size_t checked = oq + od;
    const uint8_t* hqb = (const uint8_t*) hq.data();
    const uint8_t* hdb = (const uint8_t*) hd.data();
    size_t bad = 0, fidx = 0;
    char fwhat = 'q';
    for (size_t i = 0; i < oq; ++i)
        if (gq[i] != hqb[i]) {
            if (!bad) { fidx = i; fwhat = 'q'; }
            ++bad;
        }
    for (size_t i = 0; i < od; ++i)
        if (gd[i] != hdb[i]) {
            if (!bad) { fidx = i; fwhat = 'd'; }
            ++bad;
        }
    if (bad) {
        g_failed = true;
        const size_t left = fwhat == 'q' ? oq - fidx : od - fidx, show = left < 8 ? left : 8;
        std::printf("FAIL  %-12s nblk=%-8zu slice=%-4zu MiB  %zu of %zu bytes differ: %c[%zu] host %s card %s\n", what, nblk,
                    slice_bytes / MIB, bad, checked, fwhat, fidx, hex(fwhat == 'q' ? hqb + fidx : hdb + fidx, show).c_str(),
                    hex(fwhat == 'q' ? gq.data() + fidx : gd.data() + fidx, show).c_str());
        return checked * 2;   // the same bytes twice: the loader's loop against load_pipe's split, and against the card
    }
    std::printf("ok    %-12s nblk=%-8zu slice=%-4zu MiB  %zu bytes\n", what, nblk, slice_bytes / MIB, checked);
    return checked * 2;
}

// the same over nblk blocks drawn from a fixed seed (splitmix64: a few lines, and the blocks are the same on every
// run and every compiler, which is what a parity check wants of its inputs)
size_t run_random(const char* what, size_t nblk, size_t slice_bytes, uint64_t seed) {
    std::vector<uint8_t> h(nblk * 34);
    uint64_t s = seed;
    for (size_t i = 0; i < h.size(); i += 8) {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        for (size_t j = 0; j < 8 && i + j < h.size(); ++j) h[i + j] = (uint8_t) (z >> (j * 8));
    }
    return run_case(what, h.data(), nblk, slice_bytes);
}

// the loader sends the attention, shared-expert and output matrices through Up::dense, never a routed one
bool dense_name(const std::string& n) {
    return n.find("exps") == std::string::npos &&
           (n.find("attn") != std::string::npos || n.find("shexp") != std::string::npos || n.find("_proj") != std::string::npos ||
            n == "output.weight" || n.find("output.") != std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
    const char* gguf_path = argc > 1 ? argv[1] : nullptr;
    const char* want = argc > 2 ? argv[2] : nullptr;
    size_t total = 0;
    try {
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess)
            std::printf("card: %.2f GiB free of %.2f (a live engine may hold the rest)\n", (double) free_b / (1024 * MIB),
                        (double) tot_b / (1024 * MIB));

        // one slice, and slices the loader can be given: 1 MiB and 3 MiB cross a run's edges on purpose, and the last is
        // the key's own value, the size Up::dense uses
        size_t chunk_mib = 256;
        if (const char* e = std::getenv("FNX_Q8SPLIT_CHUNK_MIB")) chunk_mib = (size_t) std::strtoll(e, nullptr, 10);
        const size_t slices[] = {0, 1 * MIB, 3 * MIB, chunk_mib * MIB};

        // 1, the edges of the kernel's 256-block run, 4096, and sizes that are not a multiple of a 1 MiB slice (a 1 MiB
        // slice holds 30840 whole blocks), and one big enough to need several of them
        const size_t nblks[] = {0,     1,     2,     7,     8,     9,     31,     33,    63,    64,    127,  255,   256,
                                257,   511,   512,   4095,  4096,  4097,  30839,  30840, 30841, 61680, 61681, 100000,
                                262144};
        for (size_t s : slices)
            for (size_t n : nblks) total += run_random("random", n, s, 20261215ull + n);

        if (gguf_path) {
            fnx::Gguf g(gguf_path);
            const fnx::Tensor* pick = nullptr;
            for (const auto& kv : g.tensors()) {
                const fnx::Tensor& t = kv.second;
                if (t.type != fnx::T_Q8_0) continue;
                if (want && kv.first != want) continue;
                if (!want && !dense_name(kv.first)) continue;
                if (!pick || t.nbytes > pick->nbytes) pick = &t;
            }
            if (!pick) {
                std::printf("note: %s has no %sQ8_0 tensor %s for the loader to split\n", gguf_path, want ? "named " : "dense ",
                            want ? want : "Up::dense would");
            } else {
                size_t nblk = pick->nbytes / 34;
                if (nblk * 34 > GGUF_MAX_MIB * MIB) nblk = (GGUF_MAX_MIB * MIB) / 34;
                std::printf("%s: Q8_0, %zu of its %zu bytes split\n", pick->name.c_str(), nblk * 34, pick->nbytes);
                for (size_t s : slices) total += run_case("gguf", pick->data, nblk, s);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q8split_parity: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %zu bytes of q and d compared\n", g_failed ? "FAIL" : "PASS", total);
    return g_failed ? 1 : 0;
}
