#include "model.hpp"
#include "card_check.hpp"
#include "env.hpp"
#include "kernels.hpp"      // q8_split_slices: the load-time split of a dense Q8_0 tensor, done on the card
#include "load_pipe.hpp"   // FNX_LOAD_PIPE: the host-side parts of the place chain (geometry, slot walk, Q8_0 split)
#include "static_params.hpp"
#include "expert_residency.hpp"
#include "memlock.hpp"
#include "mtp_experts.hpp"   // the draft layer's experts.bin unpack (the same function probes/q20m compares at 1/8/16 threads)
#include "rope_gguf.hpp"
#include "tensor_convert.hpp"   // conv::bf16_source / conv::convert_bf16: the router's bf16 rows (k_router_route's bf16 path)
#include "load_trace.hpp"       // FNX_LOAD_TRACE: the phase timers this file holds most of

#include "store.hpp"
#if FNX_HIP
#include "hip/selftest_policy.hpp"
#include "selftest.hpp"
#endif

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sys/stat.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>

#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <atomic>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace fnx {

// the static build (src/static_params.hpp): the compile-time geometry and the stand it was built for must agree
static_assert(N == stat::MODEL_N && HC == stat::MODEL_HC && D == stat::MODEL_D && LR == stat::MODEL_LR &&
              NL == stat::MODEL_NL && NEXP == stat::MODEL_NEXP && TOPK == stat::MODEL_TOPK &&
              FF == stat::MODEL_FF && FF_SH == stat::MODEL_FF_SH && NKH == stat::MODEL_NKH &&
              NVH == stat::MODEL_NVH && HS == stat::MODEL_HS && NQH == stat::MODEL_NQH &&
              NKVH == stat::MODEL_NKVH && HD == stat::MODEL_HD && NROT == stat::MODEL_NROT,
              "model.hpp's geometry must equal src/static_params.hpp's MODEL_ constants");
static_assert(NCARD == stat::IRON_CARDS, "this build is for the fixed four-card stand: FNX_NCARD != IRON_CARDS");
#if !FNX_HIP
static_assert(FNX_ARCH == stat::IRON_ARCH, "this build is for the fixed sm_75 stand: FNX_ARCH != IRON_ARCH");
#endif

static inline void advise_inner_pages(const char* ptr, size_t bytes, int advice) {
    if (!ptr || bytes < 4096) return;
    constexpr uintptr_t PG = 4096;
    const uintptr_t s = (reinterpret_cast<uintptr_t>(ptr) + PG - 1) & ~(PG - 1);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~(PG - 1);
    if (e > s) madvise(reinterpret_cast<void*>(s), e - s, advice);
}


namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if !FNX_HOSTRING && !defined(_WIN32)
// a card's PCI address in sysfs's spelling
std::string card_bdf(int dev) {
    char bus[32];
    ck(cudaDeviceGetPCIBusId(bus, sizeof bus, dev), "cudaDeviceGetPCIBusId");
    try {
        return sysfs_bdf(bus);
    } catch (const std::exception& e) {
        throw std::runtime_error("card " + std::to_string(dev) + ": " + e.what());
    }
}
// the ring stores straight into the next card's memory: with translated IOMMU domains every such write faults
// (dmesg: "DMAR: ... PTE Write access is not set") and the first window ends in a ring timeout that names nothing.
// Each card's IOMMU group must be identity (boot with iommu=pt); a card whose iommu_group link is absent has no IOMMU
// in the way. Only absent: a link that cannot be read or points nowhere (iommu_groups hidden from this process) is
// refused, as a translated domain behind it would look the same
void require_identity_iommu(int dev, const std::string& dir) {
    if (access(dir.c_str(), F_OK) != 0)
        throw std::runtime_error("card " + std::to_string(dev) + ": no " + dir + " to read its IOMMU group from");
    const std::string link = dir + "/iommu_group", path = link + "/type";
    struct stat st;
    if (lstat(link.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + link + ": " + std::strerror(errno));
    }
    std::FILE* f = std::fopen(path.c_str(), "r");
    char type[64] = {0};
    if (!f || !std::fgets(type, sizeof type, f)) {
        if (f) std::fclose(f);
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    }
    std::fclose(f);
    std::string t(type);
    while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
    if (t != "identity")
        throw std::runtime_error("card " + std::to_string(dev) + " is in an IOMMU group of type '" + t + "' (" + path +
                                 "): the ring's writes between cards need identity domains; boot with iommu=pt");
}
// the card's BAR1 from sysfs, held to its memory (require_bar1_covers)
void check_bar1(int dev, const std::string& bdf, const std::string& dir, const cudaDeviceProp& prop) {
    const std::string path = dir + "/resource";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("card " + std::to_string(dev) + ": cannot open " + path + " to read its BAR1 from");
    std::string text;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    const bool bad = std::ferror(f);
    std::fclose(f);
    if (bad) throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    require_bar1_covers(dev, bdf, prop.name, bar1_bytes(text, path), prop.totalGlobalMem, NCARD);
}
#endif
// the Makefile passes the arch the kernels were compiled for (ARCH): a default here would let a card of another one
// run them through the driver's PTX compiler unchecked
#ifndef FNX_ARCH
#error "FNX_ARCH is unset: build through the Makefile (make ARCH=70 or 86)"
#endif
// The cards are checked before anything is placed on them (src/card_check.hpp has the rules): a card that fails one
// would otherwise take the whole load first and then fail far from the cause, an sm_70 build on 24 GB cards out of
// memory, a short BAR1 as a ring that never completes. The IOMMU check comes before BAR1's, as it is the one that
// refuses a card with no sysfs directory: BAR1's would only say it cannot open the file
void check_cards() {
    const bool skip_bar1 = env_flag("FNX_SKIP_BAR1_CHECK");
    if (skip_bar1) std::fprintf(stderr, "fnx: FNX_SKIP_BAR1_CHECK=1: the cards' BAR1 is not checked against their memory\n");
    for (int dev = 0; dev < NCARD; ++dev) {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
#if FNX_HIP
        // the code objects in the binary: gfx1201 (R9700, RX 9070; run), gfx1200 (RX 9060) and gfx1100..1103 (RDNA3; not run on a multi-card PC): the card's gfx name, not a
        // compute capability. Any other card would find no kernels
        {
            bool built = false;
            for (const char* a : {"gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1102", "gfx1103"})
                if (std::strncmp(prop.gcnArchName, a, 7) == 0) built = true;
            if (!built)
                throw std::runtime_error("card " + std::to_string(dev) + " (" + prop.name + ") is " + prop.gcnArchName +
                                         " and this build has kernels for gfx1201, gfx1200 and gfx1100..gfx1103 only");
        }
        (void) FNX_ARCH;
#else
        require_card_arch(dev, prop.name, prop.major, prop.minor, FNX_ARCH);
        // iron: the fixed stand (src/static_params.hpp). The card's identity is pinned as literals; the properties
        // still come from the driver as validation, and a card that disagrees with the stand ends the start.
        if (std::strcmp(prop.name, stat::IRON_CARD_NAME) != 0)
            throw std::runtime_error("fnx: CONFIG DRIFT: card " + std::to_string(dev) + " is '" + prop.name + "', but this build pins the stand to '" +
                                     stat::IRON_CARD_NAME + "' (src/static_params.hpp, IRON_CARD_NAME)");
        if (prop.multiProcessorCount != stat::IRON_SM_COUNT)
            throw std::runtime_error("fnx: CONFIG DRIFT: card " + std::to_string(dev) + " has " + std::to_string(prop.multiProcessorCount) +
                                     " SMs, but this build pins the stand at " + std::to_string(stat::IRON_SM_COUNT) + " (IRON_SM_COUNT)");
        if ((long long) prop.totalGlobalMem < stat::IRON_VRAM_CUDA_MIN || (long long) prop.totalGlobalMem > stat::IRON_VRAM_CUDA_MAX)
            throw std::runtime_error("fnx: CONFIG DRIFT: card " + std::to_string(dev) + " reports " + std::to_string((long long) prop.totalGlobalMem / (1 << 20)) +
                                     " MiB in CUDA, outside the stand's window up to " + std::to_string(stat::IRON_VRAM_SMIB) +
                                     " MiB (nvidia-smi memory.total; IRON_VRAM_*)");
#endif
#if FNX_HOSTRING
        (void) skip_bar1;   // no card writes into another: the identity-domain and BAR1 requirements do not apply
#else
        const std::string bdf = card_bdf(dev), dir = "/sys/bus/pci/devices/" + bdf;
        require_identity_iommu(dev, dir);
        if (!skip_bar1) check_bar1(dev, bdf, dir, prop);
#endif
    }
#if FNX_HIP
    // a card Strata has not run the split on (anything but gfx1201): say so once, then check its kernels against a scalar reference before the model is loaded (hip/selftest_policy.hpp)
    {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        const SelftestDecision d = selftest_decide(prop.gcnArchName, std::getenv("FNX_SELFTEST"), std::getenv("FNX_SELFTEST_FAIL"), [&](std::string& covered) {
            for (int dev = 0; dev < NCARD; ++dev) {
                std::string c;
                const std::string bad = selftest_card(dev, c);
                if (!bad.empty()) return "card " + std::to_string(dev) + ": " + bad;
                covered += (covered.empty() ? "" : "; ") + c;
            }
            return std::string();
        });
        for (const std::string& line : d.lines) std::fprintf(stderr, "fnx: %s\n", line.c_str());
        if (!d.ok) throw std::runtime_error("the kernel self-test failed on " + std::string(prop.gcnArchName).substr(0, std::string(prop.gcnArchName).find(':')) + ", the split engine does not run on this card");
    }
#endif
}

float f16_to_f32(uint16_t h) {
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
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal or zero in f16
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u && ((m & ((1u << (shift - 1)) - 1)) || (h & 1u))) ++h;
        return (uint16_t) (s | h);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}

// f32_to_bf16 moved to tensor_convert.hpp (namespace fnx): conv::router_bf16_values and probes/q20c build a router's
// bf16 rows with it, and the bytes that probe hashes have to be the bytes a card gets.

// an F32 tensor's first n values, read on the host
const float* f32_data(const Tensor& t, size_t n) {
    if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
    if (t.nbytes < n * sizeof(float)) throw std::runtime_error(t.name + " holds fewer than " + std::to_string(n) + " values");
    return (const float*) t.data;
}

// The host-read tables locked in RAM as far as this machine lets the engine (memlock.hpp): the memory-lock limit raised as far as the hard limit allows, the free RAM
// respected, the parts locked in the order given, the rest read into memory by the same 16 threads. Never a failed start because of the lock. Returns the one log
// line (empty when everything is locked); it is printed here too.
std::string lock_tables(const std::vector<const Tensor*>& ts) {
    std::vector<LockPart> parts;
    uint64_t want = 0;
    for (const Tensor* t : ts) {
        LockPart p;
        p.name = t->name.c_str();
        p.data = t->data;
        p.nbytes = t->nbytes;
        parts.push_back(p);
        want += lock_page_ceil(t->nbytes) + kLockPage;
    }
    const LockEnv env = read_lock_env(want);
    const LockOutcome out = lock_parts(parts, env);
    const std::string line = lock_line(parts, out);
    if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    return line;
}

// the stager's groups for load_card: group l every tensor of layer l, group NL the output head's. The head is read
// through the page cache: the draft layer (Mtp) takes its rows of output.weight from the mapping after the load
std::vector<Stager::Group> stage_groups(const Gguf& g) {
#if FNX_27B
    // and group NL + 1 the draft layer, blk.NL (Flash-Next's comes from separate files, Mtp)
    std::vector<Stager::Group> gs(NL + 2);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l <= NL)
            gs[(size_t) (l < NL ? l : NL + 1)].names.push_back(kv.first);
    }
    gs[NL].names = {"output_norm.weight", "output.weight"};
#else
    std::vector<Stager::Group> gs(NL + 1);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < NL) gs[(size_t) l].names.push_back(kv.first);
    }
    gs[NL].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};
#endif
    gs[NL].cached = true;
    return gs;
}

// ---------------------------------------------------------------- FNX_LOAD_PIPE: page-locked group buffers
// The Stager reads a layer's tensors into one buffer that the four card threads slice and send to their cards. Plain
// memory means every one of those sends is the driver's bounce copy; page-locking the buffer once (there are only a
// few, reused from group to group) makes them DMA. The getter must return 4096-aligned bytes: the O_DIRECT reads ask
// for that. cudaHostRegister works on the aligned block directly; if the driver will not lock it, the buffer stays
// plain and the Stager reports that, and the loader keeps its old chain.
namespace {
std::mutex g_pipe_mu;
std::set<void*> g_pipe_locked;
// what the four card threads actually chose, for the line at the end of the load: a layer goes direct only when its
// own group buffer came back page-locked and none of its three expert tensors was converted on the way in.
std::atomic<int> g_direct_layers{0};
std::atomic<int> g_mapdma_layers{0};
std::atomic<int> g_mapdma_gate_fallback{0};
// the bf16 router rows the card threads put on their cards, for the same line. Built from the file's bf16 rows when it
// carried them, and from the router's values when it did not (a canonical file stores its routers F32: no backup).
std::atomic<long long> g_router_bf_rows{0};
}  // namespace

void* pipe_buf_get(size_t bytes, bool& locked) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
    const cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterDefault);
    if (e == cudaSuccess) {
        std::lock_guard<std::mutex> lk(g_pipe_mu);
        g_pipe_locked.insert(p);
        locked = true;
    } else
        std::fprintf(stderr, "fnx: FNX_LOAD_PIPE: %zu MiB of group buffer could not be page-locked (%s): plain memory\n",
                     bytes >> 20, cudaGetErrorString(e));
    return p;
}

void pipe_buf_put(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(g_pipe_mu);
    if (g_pipe_locked.erase(p)) cudaHostUnregister(p);
}

namespace {
// FNX_LOAD_MAPDMA's residency gate.  The copy engine is allowed to read a tensor only when its whole mapped range is
// already in memory; a cold mapping is 0.18 GB/s and would make the experiment slower than the pipe path.  The gate
// checks every page (not just a sample) and falls back to the Stager's page-locked group buffer when a page is absent.
constexpr uintptr_t kMapdmaPage = 4096;

bool mapdma_range_resident(const void* p, size_t bytes, std::vector<unsigned char>& inc) {
    if (p == nullptr || bytes == 0) return true;
    const uintptr_t a = (uintptr_t) p & ~(kMapdmaPage - 1);
    const uintptr_t e = (((uintptr_t) p + bytes) + kMapdmaPage - 1) & ~(kMapdmaPage - 1);
    const size_t n = (size_t) ((e - a) / kMapdmaPage);
    if (n == 0) return true;
#ifdef _WIN32
    (void) n;
    return false;
#else
    if (inc.size() < n) inc.resize(n);
    if (::mincore((void*) a, n * kMapdmaPage, inc.data()) != 0) return false;
    for (size_t i = 0; i < n; ++i)
        if ((inc[i] & 1) == 0) return false;
    return true;
#endif
}

bool mapdma_tensors_resident(const Gguf& g, const Tensor& a, const Tensor& b, const Tensor& c, std::vector<unsigned char>& inc) {
    return file_mapped_data(g, a) && mapdma_range_resident(a.data, a.nbytes, inc) &&
           file_mapped_data(g, b) && mapdma_range_resident(b.data, b.nbytes, inc) &&
           file_mapped_data(g, c) && mapdma_range_resident(c.data, c.nbytes, inc);
}

struct CudaStreamGuard {
    cudaStream_t s = nullptr;
    ~CudaStreamGuard() {
        if (s) cudaStreamDestroy(s);
    }
};
}  // namespace

// the column slicers' block32() and the place chain's geometry live in src/load_pipe.hpp, where the host-only probe
// (probes/q20c) runs the same functions the loader does

struct Up {
    CardW& c;
    Store* store = nullptr;               // the lab's holder: the shared memory instead of cudaMalloc / cudaHostAlloc
    std::vector<void*>* track = nullptr;  // a worker placing its experts: what it allocates (Model::free_experts)
    bool pipe = false;   // set by load_card: FNX_LOAD_PIPE, so its group bytes are page-locked and the experts can go direct
    bool mapdma = false;  // FNX_LOAD_MAPDMA on top of FNX_LOAD_PIPE: resident expert windows may come straight from the GGUF mapping
    template <typename T> T* alloc(size_t bytes) {
        void* d = nullptr;
        if (store) d = store->dev(c.dev, bytes);
        else ck(cudaMalloc(&d, bytes), "cudaMalloc");
        if (track) track->push_back(d);
        c.bytes += bytes;
        return (T*) d;
    }
    // With FNX_LOAD_PIPE the bytes being handed here are often already page-locked (the Stager's group buffer), and
    // cudaMemcpy from page-locked memory is the DMA itself: no driver bounce, no intermediate copy of the same bytes.
    // The routed experts skip this call entirely (load_card's direct placement writes their slots).
    template <typename T> T* put(const void* host, size_t bytes) {
        T* d = alloc<T>(bytes);
        ck(cudaMemcpy(d, host, bytes, cudaMemcpyDefault), "upload");
        return d;
    }
    // a norm as the window reads it: exactly n floats. A tensor of another width would feed garbage rows silently;
    // the whole tensor must match, so extra rows fail too (the window never reads them)
    float* f32(const Tensor& t, size_t n) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if (t.nbytes != n * 4)
            throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 4) + " floats, not the " + std::to_string(n) +
                                     " the window reads it at");
        return put<float>(t.data, t.nbytes);
    }
    // where a tensor's routed experts are assembled: with an ExpertCache (host_of) their mapped page-locked host copy,
    // else tmp
    uint8_t* expert_buf(size_t bytes, const char** host_of, std::vector<uint8_t>& tmp) {
        if (!host_of) {
            tmp.resize(bytes);
            return tmp.data();
        }
        void* hp = nullptr;
        const cudaError_t err = store ? (hp = store->host(c.dev, bytes), cudaSuccess) : cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        if (err != cudaSuccess)
            throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB of page-locked host memory for experts: " +
                                     cudaGetErrorString(err));
        c.host_bytes += bytes;
        return (uint8_t*) hp;
    }
    // routed experts (h from expert_buf: every expert's matrix, stride bytes apart): to VRAM at p, or with an
    // ExpertCache each one's address in host_of (the layer's row of the card's host addresses)
    void place(DW& w, const uint8_t* h, size_t bytes, size_t stride, const char** host_of) {
        if (!host_of) {
            w.p = put<uint8_t>(h, bytes);
            return;
        }
        void* dp = nullptr;
        if (store) dp = (void*) h;   // the shared host memory has one address for the CPU and the cards
        else ck(cudaHostGetDevicePointer(&dp, (void*) h, 0), "place: mapped pointer");
        for (size_t e = 0; e < bytes / stride; ++e) host_of[e] = (const char*) dp + e * stride;
    }
    // the card's ExpertCache: a slot for each resident expert (res) in its size's pool, filled from its host copy; the
    // layers' tables. With arena_score (FNX_ARENA) the largest pool's slots go coldest first and are neither allocated
    // nor filled here: the engine puts them in its arena (Engine::arena_fill); until then its experts point at RAM
    void expert_cache(const std::vector<std::vector<char>>& res, const std::vector<const char*>& hgu, const std::vector<const char*>& hdn,
                      const std::vector<double>* arena_score) {
        const auto t_ec = std::chrono::steady_clock::now();   // FNX_LOAD_TRACE phase 7: this card's cache, pools to tables
        int filled = 0;                                       // slots whose bytes were copied here (the rest were already slots)
        ExpertCache& ec = c.ec;
        const char* sw_env = std::getenv("FNX_SWAP_SLOTS");
        const int swap_slots = sw_env ? std::max(0, std::atoi(sw_env)) : 64;
        std::vector<std::pair<size_t, size_t>> sizes;
        for (int l = 0; l < NL; ++l) {
            const LayerW& L = c.L[(size_t) l];
            if (L.gu_e_stride % 16 || L.down_e_stride % 16) throw std::runtime_error("expert cache: expert strides not in 16-byte units");
            const std::pair<size_t, size_t> s{L.gu_e_stride, L.down_e_stride};
            auto it = std::find(sizes.begin(), sizes.end(), s);
            if (it == sizes.end()) {
                if (sizes.size() == EC_POOLS) throw std::runtime_error("expert cache: more than " + std::to_string(EC_POOLS) + " expert sizes");
                sizes.push_back(s);
                it = sizes.end() - 1;
            }
            ec.pool_of[l] = (int) (it - sizes.begin());
        }
        ec.n_pools = (int) sizes.size();
        if (arena_score) {
            size_t most = 0;
            for (int p = 0; p < ec.n_pools; ++p) {
                size_t b = 0;
                for (int l = 0; l < NL; ++l) b += ec.pool_of[l] == p ? (size_t) NEXP * (sizes[(size_t) p].first + sizes[(size_t) p].second) : 0;
                if (b > most) most = b, ec.arena_pool = p;
            }
        }
        std::vector<int> owner, slot_of((size_t) NL * NEXP, -1);
        int immortal[EC_POOLS] = {};
        for (int p = 0; p < ec.n_pools; ++p) {
            ec.s0[p] = (int) owner.size();
            for (int l = 0; l < NL; ++l)
                if (ec.pool_of[l] == p)
                    for (int e = 0; e < NEXP; ++e)
                        if (res[(size_t) l][(size_t) e]) owner.push_back(l * NEXP + e);
            if (p == ec.arena_pool)
                std::stable_sort(owner.begin() + ec.s0[p], owner.end(),
                                 [&](int a, int b) { return (*arena_score)[(size_t) a] < (*arena_score)[(size_t) b]; });
            for (int s = ec.s0[p]; s < (int) owner.size(); ++s) slot_of[(size_t) owner[(size_t) s]] = s;
            ec.n[p] = (int) owner.size() - ec.s0[p];
            if (ec.n[p] < EXPERT_WINDOW_SLOTS)
                throw std::runtime_error("expert cache: pool " + std::to_string(p) + " has " + std::to_string(ec.n[p]) + " slots, a window needs " +
                                         std::to_string(EXPERT_WINDOW_SLOTS) + " (fewer experts in RAM)");
            ec.dn_off[p] = sizes[(size_t) p].first;
            ec.slot_bytes[p] = sizes[(size_t) p].first + sizes[(size_t) p].second;
            if (p == ec.arena_pool) continue;
            if (!ec.pool[p]) {
                ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: slots");
                if (track) track->push_back(ec.pool[p]);
                c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
            }
            if (!arena_score && ec.n[p] > swap_slots) {
                immortal[p] = ec.n[p] - swap_slots;
            }
        }
        ec.n_slots = (int) owner.size();
        ec.arena_full = arena_score && ec.n_slots == NL * NEXP;
        std::vector<const char*> epg(hgu), epd(hdn);
        for (int s = 0; s < ec.n_slots; ++s) {
            const int i = owner[(size_t) s], p = ec.pool_of[i / NEXP];
            if (p == ec.arena_pool) continue;
            const LayerW& L = c.L[(size_t) (i / NEXP)];
            char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
            if (hgu[(size_t) i] != at) {
                ++filled;
                ck(cudaMemcpy(at, hgu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "expert cache: fill");
                ck(cudaMemcpy(at + ec.dn_off[p], hdn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "expert cache: fill");
            }
            epg[(size_t) i] = at;
            epd[(size_t) i] = at + ec.dn_off[p];
        }
        ec.ep_gu = put<const char*>(epg.data(), epg.size() * sizeof(char*));
        ec.ep_dn = put<const char*>(epd.data(), epd.size() * sizeof(char*));
        ec.host_gu = put<const char*>(hgu.data(), hgu.size() * sizeof(char*));
        ec.host_dn = put<const char*>(hdn.data(), hdn.size() * sizeof(char*));
        c.ec_host_gu = hgu;
        c.ec_host_dn = hdn;
        std::vector<int> slot_and_freq(slot_of.size() * 2, 0);
        std::copy(slot_of.begin(), slot_of.end(), slot_and_freq.begin());
        for (size_t idx = 0; idx < slot_of.size(); ++idx) {
            if (slot_of[idx] >= 0) slot_and_freq[slot_of.size() + idx] = 192;
        }
        ec.slot_of = put<int>(slot_and_freq.data(), slot_and_freq.size() * sizeof(int));
        c.ec_owner0 = owner;
        c.ec_slot0 = slot_of;
        ec.owner = put<int>(owner.data(), owner.size() * sizeof(int));
        const std::vector<unsigned char> ref((size_t) ec.n_slots, 0);
        ec.ref = put<unsigned char>(ref.data(), ref.size());
        int hand_init[EC_POOLS] = {};
        for (int p = 0; p < EC_POOLS; ++p) hand_init[p] = ec.s0[p] + immortal[p];
        ec.hand = put<int>(hand_init, sizeof hand_init);
        const char* th_env = std::getenv("FNX_SWAP_THRESH");
        const char* cp_env = std::getenv("FNX_SWAP_CAP");
        const int sw_thresh = (th_env && *th_env) ? std::max(1, std::atoi(th_env)) : 15;
        const int sw_cap = (cp_env && *cp_env) ? std::max(1, std::atoi(cp_env)) : 2;
        const int none[EC_POOLS + 4] = {0, 0, 0, 0, 0, sw_thresh, sw_cap, 0};
        ec.lent = put<int>(none, sizeof none);
        for (int l = 0; l < NL; ++l) {
            c.L[(size_t) l].gu_e.ep = ec.ep_gu + (size_t) l * NEXP;
            c.L[(size_t) l].down_e.ep = ec.ep_dn + (size_t) l * NEXP;
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "[DEBUG-FNX] card %d expert_cache DONE: pools=%d, total_slots=%d, gpu_used=%.2f GiB, host_pinned=%.2f GiB, free_vram=%.2f GiB%c",
                     c.dev, ec.n_pools, ec.n_slots, (double) c.bytes / (1ULL << 30), (double) c.host_bytes / (1ULL << 30), (double) free_b / (1ULL << 30), 10);
        if (trace::on()) {   // the pool bytes only add up for the line, so the loop runs with the switch on
            size_t slot_b = 0;
            for (int p = 0; p < ec.n_pools; ++p) slot_b += (size_t) ec.n[p] * ec.slot_bytes[p];
            FNX_TRACE_CARD(7, c.dev, "done", trace::ms_since(t_ec),
                           "%d pool(s), %d slots (%d of them copied from their host copy, the rest were DMA'd into place by the "
                           "loader), arena pool %d; %.2f GiB of slots on the card, %.2f GiB page-locked host, %.2f GiB of VRAM free after it",
                           ec.n_pools, ec.n_slots, filled, ec.arena_pool, (double) slot_b / (1ULL << 30),
                           (double) c.host_bytes / (1ULL << 30), (double) free_b / (1ULL << 30));
        }
    }
    // row r of t (counting every matrix's rows, in order), which must be one of its rows: a row list made from the model's
    // geometry would otherwise read the next tensor's bytes from the mapping when a GGUF's tensor is shorter than it
    static const uint8_t* row_of(const Tensor& t, int r, size_t row_bytes) {
        if (r < 0 || r >= t.nrows())
            throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
        return t.data + (size_t) r * row_bytes;
    }
    // rows `rows` of a 2-D F32 tensor (ne1 indexes rows)
    float* f32_rows(const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if ((size_t) t.ne[0] != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(t.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h(rows.size() * (size_t) t.ne[0]);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(&h[i * t.ne[0]], row_of(t, rows[i], (size_t) t.ne[0] * 4), (size_t) t.ne[0] * 4);
        return put<float>(h.data(), h.size() * 4);
    }
    // Q8_0 -> bf16, the whole tensor; F32 -> bf16 likewise
    uint16_t* bf16(const Tensor& t) {
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<uint16_t> h(n);
        if (t.type == T_F32) {
            const float* f = (const float*) t.data;
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        } else if (t.type == T_Q8_0) {
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) h[b * 32 + j] = f32_to_bf16(d * (float) (int8_t) blk[2 + j]);
            }
        } else if (t.type == T_BF16) {
            std::memcpy(h.data(), t.data, n * 2);
        } else {
            throw std::runtime_error(t.name + ": bf16 conversion supports F32, Q8_0 and BF16");
        }
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // a matrix gathered on the host and not on a card yet. dense() takes these and splits the Q8_0 ones here, so the
    // bytes cross the bus once instead of three times (up, back down so the host can split them, back up again).
    // rows()/rows2()/cols() gather with the very same code and upload the bytes unchanged.
    struct Host {
        DW w;                      // the shape the gatherer describes, w.p null until the bytes go up
        std::vector<uint8_t> h;    // exactly the bytes an upload would carry
    };
    // a dense matrix that is already on the card for q8s_gemv: Q8_0 slices move to the split layout (other types stay
    // as they are). The move is a permutation of the block bytes, so the card makes of them what the host loop used to:
    // the tensor stays where the upload put it, and q and d are written beside it. The old form brought the whole
    // tensor back and sent the two halves out again: three crossings of the bus, and the split's CPU time, for bytes
    // that only change place. The Q8_0 copy is freed once the split has read it, so the tensor costs its Q8_0 bytes and
    // its split bytes at the same time while both exist; the split walks the copy in slices of
    // FNX_Q8SPLIT_CHUNK_MIB (256) so that one launch holds a slice of it at a time.
    DW dense(DW w) {
        if (w.type != T_Q8_0) return w;
        const size_t bytes = (size_t) w.n_out * w.row_bytes, nblk = bytes / 34;
        const long long mib = env_int("FNX_Q8SPLIT_CHUNK_MIB", 256);
        if (mib < 0) throw std::runtime_error("FNX_Q8SPLIT_CHUNK_MIB: " + std::to_string(mib) + " is not a number of MiB");
        const size_t slice = (size_t) mib << 20;   // 0: the whole tensor in one slice
        w.s.q = alloc<int8_t>(nblk * 32);
        w.s.d = alloc<uint16_t>(nblk * 2);
        q8_split_slices(w.p, w.s.q, w.s.d, nblk, slice, nullptr);
        ck(cudaStreamSynchronize((cudaStream_t) 0), "dense: split");   // cudaFree only after the split has read the copy
        if (store) store->free_dev(c.dev, w.p, bytes);
        else ck(cudaFree(w.p), "dense: free");
        if (track) track->erase(std::remove(track->begin(), track->end(), (void*) w.p), track->end());   // not freed twice
        c.bytes -= bytes;
        w.p = nullptr;
        return w;
    }
    // the same matrix while it is still on the host: the Q8_0 split runs before the first upload, so these bytes cross
    // the bus once instead of three times. The two buffers are what dense() above ends up with - that one splits the
    // bytes it read back from the card, this one splits the bytes it is about to send, and the read-back and the send
    // are cudaMemcpy of the same bytes. The split itself (load_pipe.hpp's q8_split_host) is that loop, verbatim.
    DW dense(Host&& x) {
        if (x.w.type != T_Q8_0) return put_h(std::move(x));
        std::vector<int8_t> q;
        std::vector<uint16_t> d;
        q8_split_host(x.h.data(), x.h.size(), q, d);
        DW w = std::move(x.w);
        w.p = nullptr;
        w.s.q = put<int8_t>(q.data(), q.size());
        w.s.d = put<uint16_t>(d.data(), d.size() * 2);
        return w;
    }
    // bf16 values [n] as the split int8 layout (per 32 values: d = amax / 127, ggml's rounding)
    Q8S q8split_bf16(const uint16_t* v, size_t n) {
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            float x[32], amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) v[b * 32 + j] << 16;
                std::memcpy(&x[j], &u, 4);
                amax = std::max(amax, std::fabs(x[j]));
            }
            const float dd = amax / 127.0f, id = dd > 0.f ? 1.0f / dd : 0.f;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::lround(x[j] * id);
            d[b] = f32_to_f16(dd);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // a whole Q8_0 tensor as int8 values and f16 scales
    Q8S q8split(const Tensor& t) {
        if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8split needs Q8_0");
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = t.data + b * 34;
            std::memcpy(&d[b], blk, 2);
            std::memcpy(&q[b * 32], blk + 2, 32);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // the gathered matrix goes up as one buffer, exactly as rows()/rows2()/cols() uploaded it
    DW put_h(Host&& x) {
        x.w.p = put<uint8_t>(x.h.data(), x.h.size());
        return std::move(x.w);
    }
    // whole rows of a quantized 2-D tensor (or of matrix `mat` of a 3-D one)
    Host rows_h(const Tensor& t, const std::vector<int>& rows) {
        Host x;
        const MatGeo g = rows_geo(t, rows);
        x.w.type = g.type;
        x.w.n_in = g.n_in;
        x.w.n_out = g.n_out;
        x.w.row_bytes = g.row_bytes;
        x.h.resize(g.bytes);
        gather_rows(x.h.data(), t, g, rows);
        return x;
    }
    DW rows(const Tensor& t, const std::vector<int>& rows) { return put_h(rows_h(t, rows)); }
    // rows r1 of t1 then rows r2 of t2 (same type and row width), one matrix
    Host rows2_h(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
        Host x;
        const MatGeo g = rows2_geo(t1, r1, t2, r2);
        x.w.type = g.type;
        x.w.n_in = g.n_in;
        x.w.n_out = g.n_out;
        x.w.row_bytes = g.row_bytes;
        x.h.resize(g.bytes);
        gather_rows2(x.h.data(), t1, r1, t2, r2, g);
        return x;
    }
    DW rows2(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
        return put_h(rows2_h(t1, r1, t2, r2));
    }
#if FNX_27B
    // rows r1 of t1, r2 of t2, then r3 of t3, one matrix
    DW rows3(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2, const Tensor& t3,
             const std::vector<int>& r3) {
        for (const Tensor* t : {&t2, &t3})
            if (t1.type != t->type || t1.ne[0] != t->ne[0]) throw std::runtime_error(t1.name + " and " + t->name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size() + r3.size());
        w.row_bytes = t1.row_bytes();
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (const auto& [t, rs] : {std::pair{&t1, &r1}, std::pair{&t2, &r2}, std::pair{&t3, &r3}})
            for (int r : *rs) { std::memcpy(&h[o], row_of(*t, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#endif
    // rows `rows` of t1 then of t2 as f32 (F32 rows as they are, Q8_0 rows dequantized)
    float* f32_rows2(const Tensor& t1, const Tensor& t2, const std::vector<int>& rows, size_t row_floats) {
        std::vector<float> h;
        for (const Tensor* t : {&t1, &t2}) {
            const size_t n = (size_t) t->ne[0];
            if (n != row_floats)
                throw std::runtime_error(t->name + " is " + std::to_string(n) + " floats a row, not the " + std::to_string(row_floats) +
                                         " its reader takes");
            for (int r : rows) {
                if (t->type == T_F32) {
                    const float* row = (const float*) row_of(*t, r, n * 4);
                    h.insert(h.end(), row, row + n);
                } else if (t->type == T_Q8_0 && n % 32 == 0) {
                    const uint8_t* row = row_of(*t, r, t->row_bytes());
                    for (size_t b = 0; b < n / 32; ++b) {
                        uint16_t dh;
                        std::memcpy(&dh, row + b * 34, 2);
                        const float d = f16_to_f32(dh);
                        for (int j = 0; j < 32; ++j) h.push_back(d * (float) (int8_t) row[b * 34 + 2 + j]);
                    }
                } else {
                    throw std::runtime_error(t->name + " is neither F32 nor Q8_0");
                }
            }
        }
        return put<float>(h.data(), h.size() * 4);
    }
    // every row, keeping input blocks `blocks` (block indices along ne0) of each: a column slice
    Host cols_h(const Tensor& t, const std::vector<int>& blocks) {
        Host x;
        size_t block_bytes = 0;
        const MatGeo g = cols_geo(t, blocks, block_bytes);
        x.w.type = g.type;
        x.w.n_in = g.n_in;
        x.w.n_out = g.n_out;
        x.w.row_bytes = g.row_bytes;
        x.h.resize(g.bytes);
        gather_cols(x.h.data(), t, blocks, g, block_bytes);
        return x;
    }
    DW cols(const Tensor& t, const std::vector<int>& blocks) { return put_h(cols_h(t, blocks)); }
    // per expert: rows [r0, r1) (gate / up), expert-major
    static void row_range(const Tensor& t, int r0, int r1) {
        if (r0 < 0 || r1 <= r0 || r1 > t.ne[1])
            throw std::runtime_error(t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") asked for, it has " +
                                     std::to_string(t.ne[1]) + " a matrix");
    }
    DW expert_rows(const Tensor& t, int r0, int r1, size_t& stride) {
        row_range(t, r0, r1);
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = r1 - r0;
        w.row_bytes = t.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_mat = (size_t) t.ne[1] * w.row_bytes;
        std::vector<uint8_t> h((size_t) t.ne[2] * stride);
        for (int64_t e = 0; e < t.ne[2]; ++e) std::memcpy(&h[e * stride], t.data + e * src_mat + (size_t) r0 * w.row_bytes, stride);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) of t1 then of t2 (gate; up), expert-major
    DW expert_rows2(const Tensor& t1, const Tensor& t2, int r0, int r1, size_t& stride, const char** host_of = nullptr) {
        const GuGeo g = gu_geo(t1, t2, r0, r1);   // the checks and sizes of load_pipe.hpp, the same words as before
        DW w;
        w.type = g.type;
        w.n_in = g.n_in;
        w.n_out = g.n_out;
        w.row_bytes = g.row_bytes;
        stride = g.stride;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t1.ne[2] * g.stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t e = 0; e < t1.ne[2]; ++e) {
            std::memcpy(&h[e * g.stride], gu_window_a(g, t1, (size_t) e), g.half);
            std::memcpy(&h[e * g.stride + g.half], gu_window_b(g, t2, (size_t) e), g.half);
        }
        place(w, h, bytes, g.stride, host_of);
        return w;
    }
    // f32 tensors' rows one after another
    float* f32_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h((const float*) t1.data, (const float*) t1.data + t1.ne[0] * t1.ne[1]);
        h.insert(h.end(), (const float*) t2.data, (const float*) t2.data + t2.ne[0] * t2.ne[1]);
        return put<float>(h.data(), h.size() * 4);
    }
    // the same for a router whose GGUF rows were bf16 (their backup in the Gguf): the f32 matrix for the prefill and the probe,
    // plus w.bf the same rows as bf16 codes for k_router_route's bf16 path. Bit-identical either way: the unpack is exact.
    float* f32_cat_bf16(const Tensor& t1, const Tensor& t2, size_t row_floats, LayerW& w, const Gguf& gg) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h1, h2, h;
        std::vector<uint16_t> b1, b2;
        conv::convert_bf16(t1, gg, h1, b1);
        conv::convert_bf16(t2, gg, h2, b2);
        h = h1;
        h.insert(h.end(), h2.begin(), h2.end());
        float* f32 = put<float>(h.data(), h.size() * 4);
        std::vector<uint16_t> hb = b1;
        hb.insert(hb.end(), b2.begin(), b2.end());
        w.router_bf = put_router_bf(hb);
        return f32;
    }
    // the bf16 rows counted, so the line at the end of the load can say what the cards were given
    uint16_t* put_router_bf(const std::vector<uint16_t>& hb) {
        g_router_bf_rows += (long long) hb.size();
        return put<uint16_t>(hb.data(), hb.size() * 2);
    }
    // a router's bf16 rows when the file did not carry them (a canonical set stores its routers F32 or Q8_0): the one
    // builder conv::router_bf16_cat, which takes the file's rows from the loader's backup when it has them and rounds
    // the values when it does not. probes/q20c --mode routerbf hashes the same call, on both files.
    uint16_t* router_bf16(const Tensor& t1, const Tensor& t2, const Gguf& gg) {
        std::vector<uint16_t> hb;
        conv::router_bf16_cat(t1, t2, gg, hb);
        return put_router_bf(hb);
    }
    // per expert: every row, input blocks [b0, b1) (down), expert-major
    DW expert_cols(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of = nullptr) {
        const DnGeo g = dn_geo(t, b0, b1);   // the checks and sizes of load_pipe.hpp, the same words as before
        DW w;
        w.type = g.type;
        w.n_in = g.n_in;
        w.n_out = g.n_out;
        w.row_bytes = g.row_bytes;
        stride = g.stride;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t.ne[2] * g.stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t e = 0; e < t.ne[2]; ++e)
            for (int r = 0; r < w.n_out; ++r)
                std::memcpy(&h[e * g.stride + (size_t) r * g.row_bytes], dn_row(g, t, (size_t) e, r), g.row_bytes);
        place(w, h, bytes, g.stride, host_of);
        return w;
    }
};

std::vector<int> range(int a, int b) {
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

#if FNX_27B
// The 27B's layers on a card, from load_card's channel lists: the recurrent layers as Flash-Next's; attention split by
// heads (K/V too: each card keeps its own heads' cache, src/s27_attn.cuh), q | gate, K and V stacked in one matrix;
// the dense FFN by FF width; then the head, and the draft layer (blk.NL, stage group NL + 1). Every matrix q8s reads
// is Q8_0: the 27B's path has no other matvec
void load_layers_27b(Stager& st, CardW& c, Up& up, const std::vector<int>& conv_rows, const std::vector<int>& zrows,
                     const std::vector<int>& vblocks, const std::vector<int>& qrows, const std::vector<int>& kvrows,
                     const std::vector<int>& woblocks) {
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    const std::vector<int>& vheads = c.vheads;
    auto q8 = [](const DW& d, const std::string& what) {
        if (!d.s.q) throw std::runtime_error("27b: " + what + " is not Q8_0 (the 27B's matvecs read Q8_0 only)");
    };
    // the shape the window writes and reads it at (rows are the output stride; a wrong one would land at another)
    auto shape = [](const DW& d, int out, int in, const std::string& what) {
        if (d.n_out != out || d.n_in != in)
            throw std::runtime_error("27b: " + what + " is " + std::to_string(d.n_out) + " x " + std::to_string(d.n_in) + ", not " +
                                     std::to_string(out) + " x " + std::to_string(in));
    };
    const int ffs = c.fd1 - c.fd0, qkv = c.nq * 2 * HD + 2 * c.nkv * HD;
    auto attn = [&](LayerW& w, auto&& T) {
        w.wq = up.dense(up.rows3(T("attn_q.weight"), qrows, T("attn_k.weight"), kvrows, T("attn_v.weight"), kvrows));
        w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
        w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
        w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    };
    auto ffn = [&](LayerW& w, auto&& T) {
        w.attn_norm = up.f32(T("attn_norm.weight"), N);
        w.ffn_norm = up.f32(T("post_attention_norm.weight"), N);
        w.ffn_gu = up.dense(up.rows2(T("ffn_gate.weight"), range(c.fd0, c.fd1), T("ffn_up.weight"), range(c.fd0, c.fd1)));
        w.ffn_down = up.dense(up.cols(T("ffn_down.weight"), range(c.fd0 / 32, c.fd1 / 32)));
    };
    c.L.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        auto T = [&](const char* s) -> const Tensor& { return L(l, s); };
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2(T("attn_qkv.weight"), conv_rows, T("attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(T("ssm_alpha.weight"), T("ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols(T("ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(T("ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(T("ssm_a"), nh);
            const float* df = f32_data(T("ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(T("ssm_norm.weight"), HS);
            q8(w.qkvz, "layer " + std::to_string(l) + "'s qkv | gate"), q8(w.ssm_out, "layer " + std::to_string(l) + "'s ssm_out");
            shape(w.qkvz, c.conv_ch() + c.nv() * HS, N, "layer " + std::to_string(l) + "'s qkv | gate");
            shape(w.ssm_out, N, c.nv() * HS, "layer " + std::to_string(l) + "'s ssm_out");
        } else {
            attn(w, T);
            q8(w.wq, "layer " + std::to_string(l) + "'s q | k | v"), q8(w.wo, "layer " + std::to_string(l) + "'s attn_output");
            shape(w.wq, qkv, N, "layer " + std::to_string(l) + "'s q | k | v");
            shape(w.wo, N, c.nq * HD, "layer " + std::to_string(l) + "'s attn_output");
        }
        ffn(w, T);
        q8(w.ffn_gu, "layer " + std::to_string(l) + "'s gate | up"), q8(w.ffn_down, "layer " + std::to_string(l) + "'s down");
        shape(w.ffn_gu, 2 * ffs, N, "layer " + std::to_string(l) + "'s gate | up");
        shape(w.ffn_down, N, ffs, "layer " + std::to_string(l) + "'s down");
        st.done(l);
    }
    c.out_norm = up.f32(st.t(NL, "output_norm.weight"), N);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    q8(c.out, "output.weight");
    shape(c.out, c.v1 - c.v0, N, "output.weight's rows");
    st.done(NL);
    {
        auto T = [&](const char* s) -> const Tensor& { return st.t(NL + 1, "blk." + std::to_string(NL) + "." + s); };
        attn(c.mtp, T);
        ffn(c.mtp, T);
        c.mtp_eh = up.dense(up.rows(T("nextn.eh_proj.weight"), range(0, N)));   // every card the whole of it
        c.mtp_enorm = up.f32(T("nextn.enorm.weight"), N);
        c.mtp_hnorm = up.f32(T("nextn.hnorm.weight"), N);
        c.mtp_head_norm = up.f32(T("nextn.shared_head_norm.weight"), N);
        for (const DW* d : {&c.mtp.wq, &c.mtp.wo, &c.mtp.ffn_gu, &c.mtp.ffn_down, &c.mtp_eh}) q8(*d, "a draft layer matrix");
        shape(c.mtp.wq, qkv, N, "the draft layer's q | k | v");
        shape(c.mtp.wo, N, c.nq * HD, "the draft layer's attn_output");
        shape(c.mtp.ffn_gu, 2 * ffs, N, "the draft layer's gate | up");
        shape(c.mtp.ffn_down, N, ffs, "the draft layer's down");
        shape(c.mtp_eh, N, 2 * N, "the draft layer's eh_proj");
        st.done(NL + 1);
    }
}
#endif

// The tensors come from st: group l is layer l's, group NL the output head's (stage_groups); each group is given back
// once this card is through with it.
// host_experts: every routed expert to a host copy (an ExpertCache, or the lab's holder); store: the holder's shared memory
static std::vector<std::pair<size_t, size_t>> g_layer_exp_sizes;

void load_card(Stager& st, CardW& c, const std::vector<std::vector<char>>& resident, const std::vector<double>* arena_score,
               Store* store, bool host_experts, const Gguf& gg) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    const Gguf& gfile = gg;
    // FNX_LOAD_TRACE phase 6: this card's place chain, from its first tensor to its last. A card's thread waits inside
    // it for the Stager's groups, so the four cards' spans say who was reading and who was placing.
    const auto t_card = std::chrono::steady_clock::now();
    FNX_TRACE_CARD(6, c.dev, "start", trace::ms_from_start(t_card), "card %d's place chain begins (dev %d), %d layers", c.dev, c.dev, NL);
    int direct_here = 0;   // this card's layers whose experts went straight from the group buffer into their slots
    Up up{c, store};
    up.pipe = load_pipe() && !store;   // FNX_LOAD_PIPE: this card's layers may place their experts straight from the buffer
    up.mapdma = load_mapdma() && up.pipe;
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    // recurrent channel lists: q, k for this card's key heads; v for its value heads (s * NKH + k)
    std::vector<int> qch, kch, vch, vblocks;
    const std::vector<int>& vheads = c.vheads;
    for (int k = c.k0; k < c.k0 + c.nk; ++k)
        for (int i = 0; i < HS; ++i) { qch.push_back(k * HS + i); kch.push_back(NKH * HS + k * HS + i); }
    {
        std::vector<int> vmap;
        std::vector<bool> seen(c.nk, false);
        for (int h : vheads) {
            const int kl = h % NKH - c.k0;
            if (kl < 0 || kl >= c.nk) throw std::runtime_error("fnx: a value head whose key head is not on its card");
            vmap.push_back(kl | (seen[kl] ? 0 : 1 << 8));
            seen[kl] = true;
            for (int i = 0; i < HS; ++i) vch.push_back(2 * NKH * HS + h * HS + i);
            for (int b = 0; b < HS / 32; ++b) vblocks.push_back(h * HS / 32 + b);
        }
        for (int kl = 0; kl < c.nk; ++kl)
            if (!seen[kl]) throw std::runtime_error("fnx: a key head with no value head on its card");
        c.vmap = up.put<int>(vmap.data(), vmap.size() * 4);
    }
    std::vector<int> conv_rows = qch;
    conv_rows.insert(conv_rows.end(), kch.begin(), kch.end());
    conv_rows.insert(conv_rows.end(), vch.begin(), vch.end());
    std::vector<int> zrows;
    for (int ch : vch) zrows.push_back(ch - 2 * NKH * HS);
    // attention rows: q heads (q + gate, 2 * HD rows each), KV heads; wo input blocks of the q heads
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
#if FNX_27B
    (void) resident, (void) arena_score, (void) host_experts;
    load_layers_27b(st, c, up, conv_rows, zrows, vblocks, qrows, kvrows, woblocks);
    return;
#endif
    // FNX_LOAD_MAPDMA: one non-default place stream for this card.  With the switch on, resident mapping copies stay
    // queued here until one synchronize at the end of the layer walk.  A layer that falls back to the group buffer is
    // synchronized where it is, before that group can be given back to the Stager.
    CudaStreamGuard place_guard;
    if (up.mapdma) ck(cudaStreamCreateWithFlags(&place_guard.s, cudaStreamNonBlocking), "FNX_LOAD_MAPDMA: place stream");
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    c.L.resize(NL);
    std::vector<const char*> hgu(host_experts ? (size_t) NL * NEXP : 0), hdn(hgu.size());   // the experts' host copies
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        const char** hg = host_experts ? hgu.data() + (size_t) l * NEXP : nullptr;
        const char** hd = host_experts ? hdn.data() + (size_t) l * NEXP : nullptr;
        const char* hp[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            w.hc_norm[h] = up.f32(L(l, (std::string(hp[h]) + "norm.weight").c_str()), D);
            w.hc_down[h] = up.q8split(L(l, (std::string(hp[h]) + "down.weight").c_str()));
            w.hc_up[h] = up.q8split(L(l, (std::string(hp[h]) + "up.weight").c_str()));
            w.hc_inj[h] = up.bf16(L(l, (std::string(hp[h]) + "inject.weight").c_str()));
        }
        const Tensor& gi = L(l, "ffn_gate_inp.weight");
        const Tensor& gs = L(l, "ffn_gate_inp_shexp.weight");
        if (gi.ne[1] != NEXP || gs.ne[1] != 1)
            throw std::runtime_error("fnx: " + gi.name + " holds " + std::to_string(gi.ne[1]) + " rows and " + gs.name + " " +
                                     std::to_string(gs.ne[1]) + ", not the " + std::to_string(NEXP) +
                                     " gate rows and 1 shared row k_router_route reads");
        if (gi.type == T_BF16 && gs.type == T_BF16) {
            // bf16 in the file: keep the rows raw for the router kernel's bf16 path and make the f32 copy here
            std::vector<float> h((size_t) (NEXP + 1) * N);
            const uint16_t* a = (const uint16_t*) gi.data;
            for (size_t i = 0; i < (size_t) NEXP * N; ++i) { const uint32_t x = (uint32_t) a[i] << 16; std::memcpy(&h[i], &x, 4); }
            const uint16_t* b = (const uint16_t*) gs.data;
            for (size_t i = 0; i < (size_t) N; ++i) { const uint32_t x = (uint32_t) b[i] << 16; std::memcpy(&h[(size_t) NEXP * N + i], &x, 4); }
            w.router = up.put<float>(h.data(), h.size() * 4);
            std::vector<uint16_t> hb;
            conv::router_bf16_cat(gi, gs, gg, hb);   // the file's codes, copied: what those two memcpys did
            w.router_bf = up.put_router_bf(hb);
        } else if (conv::bf16_source(gg, gi.name) == (size_t) N * NEXP * 2 && conv::bf16_source(gg, gs.name) == (size_t) N * 2)
            // the GGUF carried bf16 rows, converted to F32 at load (the loader's backup): the decode router reads the
            // bf16 codes themselves, half the bus traffic; the f32 copy stays for the prefill's sgemm and the probe
            w.router = up.f32_cat_bf16(gi, gs, N, w, gg);
        else {
            // the file stored the routers in a type the engine reads as it is (a canonical set keeps them F32), so the
            // loader kept no bf16 copy of them. The f32 matrix is what it always was; the bf16 rows still go to the
            // card, built from those values by conv::router_bf16_rows, so k_router_route and the prefill's f16 router
            // take the same path as they do with a BF16 file. probes/q20c --mode routerbf says the two files match.
            w.router = up.f32_cat(gi, gs, N);
            w.router_bf = up.router_bf16(gi, gs, gg);
        }
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2_h(L(l, "attn_qkv.weight"), conv_rows, L(l, "attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(L(l, "ssm_alpha.weight"), L(l, "ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols_h(L(l, "ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(L(l, "ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(L(l, "ssm_a"), nh);
            const float* df = f32_data(L(l, "ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(L(l, "ssm_norm.weight"), HS);
        } else {
            w.wq = up.dense(up.rows_h(L(l, "attn_q.weight"), qrows_all));
            w.wk = up.dense(up.rows_h(L(l, "attn_k.weight"), kvrows_all));
            w.wv = up.dense(up.rows_h(L(l, "attn_v.weight"), kvrows_all));
            w.wo = up.dense(up.cols_h(L(l, "attn_output.weight"), woblocks));
            w.q_norm = up.f32(L(l, "attn_q_norm.weight"), HD);
            w.k_norm = up.f32(L(l, "attn_k_norm.weight"), HD);
            const Tensor& iq = L(l, "indexer.q_proj.weight");
            const Tensor& ik = L(l, "indexer.k_proj.weight");
            if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
                throw std::runtime_error("fnx: " + iq.name + " is " + std::to_string(iq.ne[0]) + " by " + std::to_string(iq.ne[1]) +
                                         " and " + ik.name + " is " + std::to_string(ik.ne[0]) + " by " + std::to_string(ik.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(QSA_HEADS * QSA_KEY) + " and " +
                                         std::to_string(N) + " by " + std::to_string(QSA_KEY) + " k_idx_proj reads");
            w.idx_wq = up.bf16(iq);
            w.idx_wk = up.bf16(ik);
            w.idx_qn = up.f32(L(l, "indexer.q_norm.weight"), QSA_KEY);
            w.idx_kn = up.f32(L(l, "indexer.k_norm.weight"), QSA_KEY);
        }
        if (!resident.empty() && !store && !arena_score && g_layer_exp_sizes.size() == (size_t) NL) {
            const char* sw_env = std::getenv("FNX_SWAP_SLOTS");
            const int swap_slots = sw_env ? std::max(0, std::atoi(sw_env)) : 64;
            const Tensor& tg = L(l, "ffn_gate_exps.weight");
            const Tensor& tu = L(l, "ffn_up_exps.weight");
            const Tensor& tdn = L(l, "ffn_down_exps.weight");
            // FNX_LOAD_MAPDMA: the same GGUF names, but the Gguf's own mapping descriptors.  They are used only when
            // their whole bytes are mapped file bytes and the mincore gate below says the mapping is already resident.
            const Tensor* fgu = up.mapdma ? file_mapped_tensor(gg, tg.name) : nullptr;
            const Tensor* fuu = up.mapdma ? file_mapped_tensor(gg, tu.name) : nullptr;
            const Tensor* fdn = up.mapdma ? file_mapped_tensor(gg, tdn.name) : nullptr;
            const GuGeo gg = gu_geo(tg, tu, c.ff0, c.ff1);
            const DnGeo gd = dn_geo(tdn, c.ff0 / 32, c.ff1 / 32);
            // FNX_LOAD_PIPE: with this group's bytes page-locked, one expert's gate | up and down go to their address
            // by DMA and neither temp in between exists: not the host gather of the whole layer, not the VRAM copy of
            // it. A layer whose experts the loader converted (a file's 2-bit ones) has its bytes in a malloc'd copy
            // rather than the group buffer: that layer keeps the gather, as every layer does with the switch off.
            const bool direct = up.pipe && st.locked_data(l, tg.name) && st.locked_data(l, tu.name) && st.locked_data(l, tdn.name);
            bool use_map = false;
            if (up.mapdma && direct && fgu && fuu && fdn) {
                std::vector<unsigned char> inc;
                use_map = mapdma_tensors_resident(gfile, *fgu, *fuu, *fdn, inc);
            }
            if (direct) { ++g_direct_layers; ++direct_here; }
            if (use_map) ++g_mapdma_layers;
            else if (up.mapdma && direct && fgu && fuu && fdn) ++g_mapdma_gate_fallback;
            if (!direct) {
                w.gu_e = up.expert_rows2(tg, tu, c.ff0, c.ff1, w.gu_e_stride, nullptr);
                w.down_e = up.expert_cols(tdn, c.ff0 / 32, c.ff1 / 32, w.down_e_stride, nullptr);
            } else {   // the shape expert_rows2 / expert_cols would describe; the bytes stay where the Stager put them
                w.gu_e.type = gg.type;
                w.gu_e.n_in = gg.n_in;
                w.gu_e.n_out = gg.n_out;
                w.gu_e.row_bytes = gg.row_bytes;
                w.gu_e.p = nullptr;
                w.gu_e_stride = gg.stride;
                w.down_e.type = gd.type;
                w.down_e.n_in = gd.n_in;
                w.down_e.n_out = gd.n_out;
                w.down_e.row_bytes = gd.row_bytes;
                w.down_e.p = nullptr;
                w.down_e_stride = gd.stride;
            }
            ExpertCache& ec = c.ec;
            if (l == 0) {
                std::vector<std::pair<size_t, size_t>> psizes;
                const size_t ff_slice = (size_t) (c.ff1 - c.ff0);
                for (int ll = 0; ll < NL; ++ll) {
                    const std::pair<size_t, size_t> s{
                        g_layer_exp_sizes[(size_t) ll].first * ff_slice / FF,
                        g_layer_exp_sizes[(size_t) ll].second * ff_slice / FF
                    };
                    auto it = std::find(psizes.begin(), psizes.end(), s);
                    if (it == psizes.end()) {
                        psizes.push_back(s);
                        it = psizes.end() - 1;
                    }
                    ec.pool_of[ll] = (int) (it - psizes.begin());
                }
                ec.n_pools = (int) psizes.size();
                int total_s = 0;
                for (int p = 0; p < ec.n_pools; ++p) {
                    ec.s0[p] = total_s;
                    int cnt = 0;
                    for (int ll = 0; ll < NL; ++ll)
                        if (ec.pool_of[ll] == p)
                            for (int ee = 0; ee < NEXP; ++ee)
                                if (resident[(size_t) ll][(size_t) ee]) ++cnt;
                    ec.n[p] = cnt;
                    total_s += cnt;
                    ec.dn_off[p] = psizes[(size_t) p].first;
                    ec.slot_bytes[p] = psizes[(size_t) p].first + psizes[(size_t) p].second;
                    ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: direct vram pool");
                    c.expert_mem.push_back(ec.pool[p]);
                    c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
                }
                ec.n_slots = total_s;
            }
            const int p = ec.pool_of[l];
            const SlotPlan plan = layer_slot_plan(resident, l, slots_before_layer(resident, ec.pool_of, l, p, NEXP),
                                                  ec.n[p], swap_slots, NEXP);
            const size_t exp_b = w.gu_e_stride + w.down_e_stride;
            char* h_block = nullptr;
            char* d_mapped = nullptr;
            if (plan.need_host > 0) {
                const size_t h_bytes = (size_t) plan.need_host * exp_b;
                ck(cudaHostAlloc((void**) &h_block, h_bytes, cudaHostAllocMapped), "direct loader: host swap buf");
                ck(cudaHostGetDevicePointer((void**) &d_mapped, (void*) h_block, 0), "direct loader: mapped ptr");
                c.host_bytes += h_bytes;
            }
            if (c.cpu_host_gu.size() < (size_t) NL * NEXP) {
                c.cpu_host_gu.resize((size_t) NL * NEXP, nullptr);
                c.cpu_host_dn.resize((size_t) NL * NEXP, nullptr);
            }
            // one expert's gate | up (dst: its pool slot, or its block of the layer's swap buffer): from the gather's
            // temp, exactly as before, or from the windows the Stager laid out, the same bytes at the same addresses.
            // FNX_LOAD_MAPDMA changes only the source of those same windows: the Gguf's own mapping descriptor, not
            // the group buffer, and one stream so all cards can leave their copies queued until the layer walk ends.
            const Tensor& src_gu_t = use_map ? *fgu : tg;
            const Tensor& src_up_t = use_map ? *fuu : tu;
            const Tensor& src_dn_t = use_map ? *fdn : tdn;
            const cudaMemcpyKind map_kind = use_map ? cudaMemcpyDefault : cudaMemcpyHostToDevice;
            const cudaStream_t place_stream = place_guard.s ? place_guard.s : (cudaStream_t) 0;
            auto put_gu = [&](char* dst, size_t pe, bool host_dst) {
                if (!direct) {
                    ck(cudaMemcpyAsync(dst, (const char*) w.gu_e.p + pe * w.gu_e_stride, w.gu_e_stride,
                                       host_dst ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, place_stream),
                       host_dst ? "direct loader: swap gu" : "direct loader: vram gu");
                    return;
                }
                if (host_dst) {   // page-locked destination: the gather's two memcpys, straight into the swap block
                    std::memcpy(dst, gu_window_a(gg, src_gu_t, pe), gg.half);
                    std::memcpy(dst + gg.half, gu_window_b(gg, src_up_t, pe), gg.half);
                    return;
                }
                ck(cudaMemcpyAsync(dst, gu_window_a(gg, src_gu_t, pe), gg.half, map_kind, place_stream),
                   use_map ? "mapdma: gate rows" : "pipe: gate rows");
                ck(cudaMemcpyAsync(dst + gg.half, gu_window_b(gg, src_up_t, pe), gg.half, map_kind, place_stream),
                   use_map ? "mapdma: up rows" : "pipe: up rows");
            };
            auto put_dn = [&](char* dst, size_t pe, bool host_dst) {
                if (!direct) {
                    ck(cudaMemcpyAsync(dst, (const char*) w.down_e.p + pe * w.down_e_stride, w.down_e_stride,
                                       host_dst ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, place_stream),
                       host_dst ? "direct loader: swap dn" : "direct loader: vram dn");
                    return;
                }
                if (host_dst) {
                    for (int r = 0; r < gd.n_out; ++r)
                        std::memcpy(dst + (size_t) r * gd.row_bytes, dn_row(gd, src_dn_t, pe, r), gd.row_bytes);
                    return;
                }
                // expert_cols' strided copy as one call: n_out rows of row_bytes, src_row apart in the file's layout
                ck(cudaMemcpy2DAsync(dst, gd.row_bytes, dn_window(gd, src_dn_t, pe), gd.src_row, gd.row_bytes, (size_t) gd.n_out,
                                     map_kind, place_stream), use_map ? "mapdma: down columns" : "pipe: down columns");
            };
            for (int e = 0; e < NEXP; ++e) {
                const size_t pe = (size_t) e;   // ship-all has no FNX_EXPERTS_HALF (the 3d672a9e2 experiment is not in this line): logical e is physical e
                char* at = plan.slot[e] >= 0 ? ec.pool[p] + (size_t) plan.slot[e] * ec.slot_bytes[p] : nullptr;
                if (at) {
                    put_gu(at, pe, false);
                    put_dn(at + ec.dn_off[p], pe, false);
                }
                if (plan.swap[e] >= 0) {
                    char* dst_h = h_block + (size_t) plan.swap[e] * exp_b;
                    char* dst_d = d_mapped + (size_t) plan.swap[e] * exp_b;
                    put_gu(dst_h, pe, true);
                    put_dn(dst_h + w.gu_e_stride, pe, true);
                    hg[e] = dst_d;
                    hd[e] = dst_d + w.gu_e_stride;
                    c.cpu_host_gu[(size_t) l * NEXP + e] = dst_h;
                    c.cpu_host_dn[(size_t) l * NEXP + e] = dst_h + w.gu_e_stride;
                } else {
                    hg[e] = at;
                    hd[e] = at + ec.dn_off[p];
                }
            }
            if (!use_map) {
                // Mapping copies wait for the one final synchronize below.  A pipe/gather layer may read the group
                // buffer that st.done() releases as soon as this loop continues, so it is synchronized where it was.
                ck(cudaStreamSynchronize(place_stream), "direct loader: sync (cudaStream_t)0");
                if (!direct) {   // the gather's two VRAM temporaries: this layer is through with them
                    ck(cudaFree(w.gu_e.p), "direct loader: free temp gu");
                    ck(cudaFree(w.down_e.p), "direct loader: free temp dn");
                    c.bytes -= (size_t) NEXP * (w.gu_e_stride + w.down_e_stride);
                }
            }
            w.gu_e.p = w.down_e.p = nullptr;
            if (c.dev == 0 && (l == 0 || l == 15 || l == 31 || l == 47)) {
                size_t free_b = 0, total_b = 0;
                cudaMemGetInfo(&free_b, &total_b);
                std::fprintf(stderr, "[DEBUG-FNX] Layer %2d/48 done: card0 gpu_alloc=%.2f GiB, host_pinned=%.2f GiB, free_vram=%.2f GiB%c",
                             l + 1, (double) c.bytes / (1ULL << 30), (double) c.host_bytes / (1ULL << 30), (double) free_b / (1ULL << 30), 10);
            }
        } else {
            w.gu_e = up.expert_rows2(L(l, "ffn_gate_exps.weight"), L(l, "ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, hg);
            w.down_e = up.expert_cols(L(l, "ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.down_e_stride, hd);
        }
        w.sh_gu = up.dense(up.rows2_h(L(l, "ffn_gate_shexp.weight"), range(c.ff0, c.ff1), L(l, "ffn_up_shexp.weight"), range(c.ff0, c.ff1)));
        w.sh_down = up.dense(up.cols_h(L(l, "ffn_down_shexp.weight"), range(c.ff0 / 32, c.ff1 / 32)));
        if (!w.sh_gu.s.q || !w.sh_down.s.q) throw std::runtime_error("fnx: the shared expert is not Q8_0");
        if (l == PLE_LAYER) {
            const Tensor& pk = L(l, "ple_key.weight");
            const Tensor& pv = L(l, "ple_value.weight");
            // dense() reads N-wide xq rows and writes D-float rows into b->ple_key, N-float into b->ple_val
            if (pk.ne[0] != N || pk.ne[1] != D)
                throw std::runtime_error("fnx: " + pk.name + " is " + std::to_string(pk.ne[0]) + " by " + std::to_string(pk.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(D) + " its dense into the ple_key rows reads");
            if (pv.ne[0] != N || pv.ne[1] != N)
                throw std::runtime_error("fnx: " + pv.name + " is " + std::to_string(pv.ne[0]) + " by " + std::to_string(pv.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(N) + " its dense into the ple_val rows reads");
            c.ple_key = up.dense(up.rows_h(pk, range(0, (int) pk.ne[1])));
            c.ple_value = up.dense(up.rows_h(pv, range(0, (int) pv.ne[1])));
            c.ple_norm_key = up.f32(L(l, "ple_norm_key.weight"), D);
            c.ple_norm_query = up.f32(L(l, "ple_norm_query.weight"), D);
            c.ple_norm_conv = up.f32(L(l, "ple_norm_conv.weight"), D);
            const Tensor& pc = L(l, "ple_conv1d.weight");   // k_ple_conv reads w[ch * 4 + k]: 4 a row, D of them
            if (pc.ne[0] != 4 || pc.ne[1] != D)
                throw std::runtime_error("fnx: " + pc.name + " is " + std::to_string(pc.ne[0]) + " by " + std::to_string(pc.ne[1]) +
                                         ", not the 4 by " + std::to_string(D) + " k_ple_conv reads");
            c.ple_conv = up.f32(pc, 4 * D);
        }
        st.done(l);
    }
    if (place_guard.s)
        ck(cudaStreamSynchronize(place_guard.s), "direct loader: final FNX_LOAD_MAPDMA sync");
    c.head_norm = up.f32(st.t(NL, "output_hc_norm.weight"), D);
    c.head_down = up.q8split(st.t(NL, "output_hc_down.weight"));
    c.head_up = up.q8split(st.t(NL, "output_hc_up.weight"));
    c.out = up.dense(up.rows_h(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    st.done(NL);
    FNX_TRACE_CARD(6, c.dev, "finish", trace::ms_since(t_card),
                   "%d of %d layers put their routed experts straight into their slots from the page-locked group buffer; "
                   "%.2f GiB on the card, %.2f GiB page-locked host; from +%.0f ms to +%.0f ms of the process",
                   direct_here, NL, (double) c.bytes / (1ULL << 30), (double) c.host_bytes / (1ULL << 30),
                   trace::ms_since(trace::t0, t_card), trace::ms_from_start());
    if (!resident.empty()) {   // tracked, so the engine can place them again with more in RAM (Engine: VRAM short)
        const size_t before = c.bytes;
        Up ue{c, store, &c.expert_mem};
        ue.expert_cache(resident, hgu, hdn, arena_score);
        c.expert_bytes = c.bytes - before;
    } else if (host_experts) c.ec_host_gu = hgu, c.ec_host_dn = hdn;   // the holder: placed by a worker
}

// ---------------------------------------------------------------- the draft layer
// Strata's runtime files: dense.txt lines "name kind rows cols offset bytes" into dense.bin (kind q8_0 | bf16 | f32)
struct MtpFiles {
    std::map<std::string, Tensor> t;
    void* base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    void* hfile = nullptr;
    void* hmap = nullptr;
#endif
    std::vector<uint8_t> gate_b, up_b, down_b;   // the experts' blocks: [512][640][2560], [512][640][2560], [512][2560][640]
    uint32_t etype = T_Q4_0;
    Tensor gate, up, down;
    // for FNX_LOAD_TRACE phase 9: how long the expert unpack took, how big it is, and on how many threads it ran
    double experts_ms = 0.0;
    size_t experts_b = 0;
    int experts_threads = 1;
    explicit MtpFiles(const std::string& dir) {
#ifdef _WIN32
        HANDLE hf = CreateFileA((dir + "/dense.bin").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot stat " + dir + "/dense.bin");
        }
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) {
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot map dense.bin");
        }
        base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!base) {
            CloseHandle(hm);
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot map dense.bin");
        }
        hfile = (void*) hf;
        hmap = (void*) hm;
        size = (size_t) fsz.QuadPart;
#else
        const int fd = ::open((dir + "/dense.bin").c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        size = (size_t) lseek(fd, 0, SEEK_END);
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mtp: cannot map dense.bin");
#endif
        std::ifstream idx(dir + "/dense.txt");
        if (!idx) throw std::runtime_error("mtp: cannot open " + dir + "/dense.txt");
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows, cols;
            uint64_t off, bytes;
            if (!(is >> name >> kind >> rows >> cols >> off >> bytes)) throw std::runtime_error("mtp: dense.txt: " + line);
            Tensor x;
            x.name = name;
            x.type = kind == "q8_0" ? T_Q8_0 : kind == "bf16" ? T_BF16 : kind == "f32" ? T_F32 : 0xffffffffu;
            if (x.type == 0xffffffffu) throw std::runtime_error("mtp: dense.txt: kind " + kind);
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.n_dims = 2;
            x.data = (const uint8_t*) base + off;
            x.nbytes = bytes;
            if (off + bytes > size || x.row_bytes() * rows != bytes) throw std::runtime_error("mtp: dense.txt: " + name + " does not fit");
            t[name] = x;
        }
        // FNX_MTP_EXPERTS: q2_0 is Strata's experts.bin (unpacked to Q4_0 blocks), q4_0 is tools/mtp_experts.py's
        // experts-q4_0.bin, made from the BF16 checkpoint; the same VRAM either way. Q8_0 drafted exactly as Q4_0 did
        // for ~420 MiB more a card, which the arena's reserve does not count: not offered.
        const char* ex_s = std::getenv("FNX_MTP_EXPERTS");
        const std::string ex = ex_s ? ex_s : "q2_0";   // strata-split: Strata's draft-layer files (mtp/rt), no download; FNX_MTP_EXPERTS=q4_0 for sFNX's
        if (ex == "q2_0") experts(dir + "/experts.bin");
        else if (ex == "q4_0") experts_blocks(dir + "/experts-q4_0.bin", T_Q4_0, 18);
        else throw std::runtime_error("mtp: FNX_MTP_EXPERTS=" + ex + ": q2_0 or q4_0");
        std::fprintf(stderr, "fnx: draft layer experts %s\n", ex.c_str());
        views();
    }
    ~MtpFiles() {
#ifdef _WIN32
        if (base) UnmapViewOfFile(base);
        if (hmap) CloseHandle((HANDLE) hmap);
        if (hfile && hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) hfile);
#else
        if (base) munmap(base, size);
#endif
    }
    const Tensor& operator[](const std::string& n) const {
        const auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("mtp: " + n + " is missing");
        return it->second;
    }
    // experts.bin: per expert codes (gate/up rows interleaved, 640 B each; then 2560 down rows of 160 B), then the
    // fp16 scales (gate/up rows, 40 each; down rows, 10 each). Q2_0: value j of a 64-value block is code j (byte j / 4,
    // bits 2 (j % 4)) minus one, times the scale. Q4_0 keeps 32 values per block: nibble = code + 7 (value i low,
    // i + 16 high), the same scale for both halves of a Q2_0 block.
    //
    // FNX_MTP_THREADS unpacks it on several threads (src/mtp_experts.hpp): each expert's rows come from its own blob and
    // land at [expert][row] in the three buffers, so the experts are dealt out in ranges that touch disjoint bytes and
    // the bytes cannot depend on the thread count; 1 is the loop this replaced, reading one stream in order. The gate
    // tool probes/q20m runs this same function at 1, 8 and 16 threads on the real file and hashes the three buffers.
    void experts(const std::string& path) {
        const auto t_ex = std::chrono::steady_clock::now();   // FNX_LOAD_TRACE phase 9's expert part
#if !FNX_27B
        static_assert(mtp_q2_geom(N, FF, NEXP).blob == 1382400, "Strata's Q2_0 expert blob");
#endif
        const MtpQ2Geom g = mtp_q2_geom(N, FF, NEXP);
        etype = T_Q4_0;
        experts_threads = mtp_q2_threads(g.NE);
        mtp_q2_parse(path, g, experts_threads, gate_b, up_b, down_b);
        experts_ms = trace::ms_since(t_ex);
        experts_b = gate_b.size() + up_b.size() + down_b.size();
        std::fprintf(stderr, "fnx: mtp experts.bin: %.2f GiB unpacked to Q4_0 in %.1f ms on %d thread(s) (%s)\n",
                     (double) g.blob * (double) g.NE / (1ULL << 30), experts_ms, experts_threads,
                     experts_threads == 1 ? "FNX_MTP_THREADS=1: the single-thread read" : "FNX_MTP_THREADS");
    }
    // experts-q4_0.bin / experts-q8_0.bin: gate, up, down, each [512][rows] rows of 32-value blocks of `bb` bytes
    void experts_blocks(const std::string& path, uint32_t type, size_t bb) {
        const size_t qrow_gu = (size_t) N / 32 * bb, qrow_d = (size_t) FF / 32 * bb;
        gate_b.resize((size_t) NEXP * FF * qrow_gu);
        up_b.resize((size_t) NEXP * FF * qrow_gu);
        down_b.resize((size_t) NEXP * N * qrow_d);
        etype = type;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path + " (tools/mtp_experts.py makes it)");
        const bool ok = std::fread(gate_b.data(), 1, gate_b.size(), f) == gate_b.size() &&
                        std::fread(up_b.data(), 1, up_b.size(), f) == up_b.size() &&
                        std::fread(down_b.data(), 1, down_b.size(), f) == down_b.size() && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) throw std::runtime_error("mtp: " + path + " is not " + std::to_string(gate_b.size() * 2 + down_b.size()) + " bytes");
    }
    void views() {
        constexpr int H = N, F = FF;
        auto view = [this](const char* name, std::vector<uint8_t>& v, int64_t cols, int64_t rows) {
            Tensor x;
            x.name = name;
            x.type = etype;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.ne[2] = NEXP;
            x.n_dims = 3;
            x.data = v.data();
            x.nbytes = v.size();
            return x;
        };
        gate = view("mtp gate", gate_b, H, F);
        up = view("mtp up", up_b, H, F);
        down = view("mtp down", down_b, F, H);
    }
};

void free_mtp_cards(std::vector<MtpCard>& cards) {
    for (MtpCard& mc : cards) {
        if (mc.allocs.empty()) continue;
        if (cudaSetDevice(mc.dev) != cudaSuccess) std::fprintf(stderr, "mtp: cudaSetDevice(%d) failed while freeing\n", mc.dev);
        for (size_t i = 0; i < mc.allocs.size(); ++i) {
            const cudaError_t e = cudaFree(mc.allocs[i]);
            if (e == cudaSuccess) continue;
            cudaGetLastError();
            cudaPointerAttributes at{};
            const cudaError_t ea = cudaPointerGetAttributes(&at, mc.allocs[i]);
            cudaGetLastError();
            std::fprintf(stderr, "mtp: card %d: cudaFree of allocation %zu of %zu (%p) failed: %s (%s); the pointer: %s, type %d, device %d\n",
                         mc.dev, i, mc.allocs.size(), mc.allocs[i], cudaGetErrorName(e), cudaGetErrorString(e),
                         ea == cudaSuccess ? "known" : cudaGetErrorName(ea), (int) at.type, at.device);
        }
        mc.allocs.clear();
    }
}

void load_mtp_card(const Model& m, const MtpFiles& f, const CardW& c, const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;   // Up counts bytes into a CardW
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    auto bf16_of = [&](const Tensor& t) {
        if (t.type != T_BF16) throw std::runtime_error("mtp: " + t.name + " is not bf16");
        return (const uint16_t*) t.data;
    };
    auto q8 = [&](const char* name) { return up.q8split_bf16(bf16_of(f[name]), (size_t) f[name].ne[0] * f[name].ne[1]); };
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    LayerW& w = mc.L;
    const char* hp[2] = {"attn_hyper_connection.", "mlp_hyper_connection."};
    for (int h = 0; h < 2; ++h) {
        const std::string p = hp[h];
        w.hc_norm[h] = up.f32(f[p + "hc_norm.weight"], D);
        w.hc_down[h] = q8((p + "input_mix_weight_down.weight").c_str());
        w.hc_up[h] = q8((p + "input_mix_weight_up.weight").c_str());
        const Tensor& inj = f[p + "block_inject_weight.weight"];
        w.hc_inj[h] = up.put<uint16_t>(bf16_of(inj), inj.nbytes);
    }
    {   // the router's rows, then the shared expert's gate, as f32
        const Tensor &r = f["mlp.gate.weight"], &sg = f["mlp.shared_expert_gate.weight"];
        if (r.ne[1] != NEXP || r.ne[0] != N)
            throw std::runtime_error("mtp: mlp.gate.weight is " + std::to_string(r.ne[0]) + " by " + std::to_string(r.ne[1]) +
                                     ", not the " + std::to_string(N) + " by " + std::to_string(NEXP) + " the router reads");
        if (sg.ne[0] != N || sg.ne[1] != 1)
            throw std::runtime_error("mtp: mlp.shared_expert_gate.weight is " + std::to_string(sg.ne[0]) + " by " +
                                     std::to_string(sg.ne[1]) + ", not the " + std::to_string(N) + " by 1 it reads");
        std::vector<float> h((size_t) (NEXP + 1) * N);
        const uint16_t* a = bf16_of(r);
        for (size_t i = 0; i < (size_t) NEXP * N; ++i) { const uint32_t u = (uint32_t) a[i] << 16; std::memcpy(&h[i], &u, 4); }
        const uint16_t* b = bf16_of(sg);
        for (size_t i = 0; i < (size_t) N; ++i) { const uint32_t u = (uint32_t) b[i] << 16; std::memcpy(&h[(size_t) NEXP * N + i], &u, 4); }
        w.router = up.put<float>(h.data(), h.size() * 4);
    }
    w.wq = up.dense(up.rows(f["self_attn.q_proj.weight"], qrows_all));
    w.wk = up.dense(up.rows(f["self_attn.k_proj.weight"], kvrows_all));
    w.wv = up.dense(up.rows(f["self_attn.v_proj.weight"], kvrows_all));
    w.wo = up.dense(up.cols(f["self_attn.o_proj.weight"], woblocks));
    w.q_norm = up.f32(f["self_attn.q_norm.weight"], HD);
    w.k_norm = up.f32(f["self_attn.k_norm.weight"], HD);
    const Tensor& iqk = f["self_attn.indexer.index_qk_proj.weight"];
    if (iqk.ne[1] != (QSA_HEADS + 1) * QSA_KEY || iqk.ne[0] != N)
        throw std::runtime_error("mtp: " + iqk.name + " is " + std::to_string(iqk.ne[0]) + " by " + std::to_string(iqk.ne[1]) + ", not the " +
                                 std::to_string(N) + " by " + std::to_string((QSA_HEADS + 1) * QSA_KEY) + " (queries then key) it reads");
    w.idx_qk = up.dense(up.rows(iqk, range(0, (QSA_HEADS + 1) * QSA_KEY)));
    w.idx_qn = up.f32(f["self_attn.indexer.q_layernorm.weight"], QSA_KEY);
    w.idx_kn = up.f32(f["self_attn.indexer.k_layernorm.weight"], QSA_KEY);
    w.gu_e = up.expert_rows2(f.gate, f.up, c.ff0, c.ff1, w.gu_e_stride);
    w.down_e = up.expert_cols(f.down, c.ff0 / 32, c.ff1 / 32, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(f["mlp.shared_expert.gate_proj.weight"], range(c.ff0, c.ff1), f["mlp.shared_expert.up_proj.weight"],
                                range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(f["mlp.shared_expert.down_proj.weight"], range(c.ff0 / 32, c.ff1 / 32)));
    mc.fc_emb = up.dense(up.rows(f["fc_embedding.weight"], range(0, N)));
    mc.fc_hid = up.dense(up.rows(f["fc_hidden.weight"], range(0, N)));
    mc.norm_emb = up.f32(f["pre_fc_norm_embedding.weight"], N);
    mc.norm_hid = up.f32(f["pre_fc_norm_hidden.weight"], D);
    mc.mix_norm = up.f32(f["hyper_connection_mixer.hc_norm.weight"], D);
    mc.mix_down = q8("hyper_connection_mixer.input_mix_weight_down.weight");
    mc.mix_up = q8("hyper_connection_mixer.input_mix_weight_up.weight");
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
    mc.head = up.dense(up.rows(*m.g.find("output.weight"), rows));
    for (const DW* d : {&mc.head, &w.wq, &w.wk, &w.wv, &w.wo, &w.idx_qk, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a projection is not Q8_0");
}

}  // namespace

#if FNX_27B
// the 27B's draft head: this card's rows of output.weight for its share of the draft vocabulary (the layer itself came
// with the model). dir names where the layer comes from, so a Flash-Next runtime directory in a 27B config fails here
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    if (dir != "nextn") throw std::runtime_error("mtp: the 27B's draft layer is the GGUF's own: its directory is \"nextn\", not \"" + dir + "\"");
    if (vocab_file.empty()) throw std::runtime_error("mtp: the 27B needs a draft vocabulary file");
    {
        std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vocab_file);
#ifdef _WIN32
        struct _stat64 stb{};
        const int st_ok = _fstat64(_fileno(f), &stb);
#else
        struct stat stb{};
        const int st_ok = fstat(fileno(f), &stb);
#endif
        if (st_ok != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vocab_file + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vocab_file + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vocab_file + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vocab_file + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
        th.emplace_back([&, c] {
            try {
                MtpCard& mc = cards[c];
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                CardW sink;   // Up counts bytes into a CardW
                sink.dev = mc.dev = m.cards[c].dev;
                Up up{sink, nullptr, &mc.allocs};
                mc.head = up.dense(up.rows(*m.g.find("output.weight"), std::vector<int>(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1)));
                if (!mc.head.s.q) throw std::runtime_error("mtp: output.weight is not Q8_0");
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    }
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#else
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    {
        const std::string vf = vocab_file.empty() ? dir + "/draft_vocab.bin" : vocab_file;
        std::FILE* f = std::fopen(vf.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vf);
#ifdef _WIN32
        struct _stat64 stb{};
        const int st_ok = _fstat64(_fileno(f), &stb);
#else
        struct stat stb{};
        const int st_ok = fstat(fileno(f), &stb);
#endif
        if (st_ok != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vf + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vf + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vf + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vf + " holds a token outside the vocabulary");
    }
    // FNX_LOAD_TRACE phase 9: the draft layer's files mapped, its dense.txt table read, its experts unpacked
    const auto t_mtp_read = std::chrono::steady_clock::now();
    const MtpFiles files(dir);
    FNX_TRACE(9, trace::ms_since(t_mtp_read), "%zu dense tensor(s) mapped from %s/dense.txt (%.2f GiB), its experts unpacked "
              "into %.2f GiB of gate/up/down in %.1f ms on %d thread(s); from +%.0f to +%.0f ms of the process",
              files.t.size(), dir.c_str(), (double) files.size / (1ULL << 30), (double) files.experts_b / (1ULL << 30),
              files.experts_ms, files.experts_threads, trace::ms_since(trace::t0, t_mtp_read), trace::ms_from_start());
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
    }
    // FNX_LOAD_TRACE phase 10: the draft layer onto the cards, one thread each
    const auto t_mtp_place = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            const auto t_mc = std::chrono::steady_clock::now();
            try { load_mtp_card(m, files, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
            FNX_TRACE_CARD(10, c, "done", trace::ms_since(t_mc), "card %d's draft layer (%d of the %zu draft vocabulary rows)",
                           m.cards[c].dev, cards[c].dv1 - cards[c].dv0, vocab.size());
        });
    for (auto& t : th) t.join();
    FNX_TRACE(10, trace::ms_since(t_mtp_place), "%d card threads, draft vocabulary %zu tokens; from +%.0f to +%.0f ms of the process",
              NCARD, vocab.size(), trace::ms_since(trace::t0, t_mtp_place), trace::ms_from_start());
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);   // no destructor runs for a constructor that throws
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#endif

Mtp::~Mtp() { free_mtp_cards(cards); }

// A file whose routed experts the engine has no kernel for is refused here, in one plain line, before anything is read into RAM or placed on
// the cards (the app's rule, strata_control/split_engine.py, refuses it earlier; this is the same check for a start that skipped the rule). The
// server then starts the normal layer split. Q2_0 is not listed: the Gguf has already repacked it to Q4_0.
static void check_supported(const Gguf& g) {
    const uint32_t ok[] = {T_Q4_K, T_Q5_K, T_Q5_1, T_Q8_0, T_Q4_0, T_IQ4_NL, T_IQ4_XS, T_IQ3_S, T_IQ3_XXS, T_IQ2_S};
    for (const auto& kv : g.tensors()) {
        const std::string& n = kv.first;
        if (n.find("_exps.weight") == std::string::npos || n.find("shexp") != std::string::npos) continue;
        if (std::find(std::begin(ok), std::end(ok), kv.second.type) == std::end(ok))
            throw std::runtime_error("the all-cards split engine does not read this model's routed experts (" + n + " is ggml type " +
                                     std::to_string(kv.second.type) + "); use the normal layer split");
    }
}

Model::Model(const std::string& path, Load how, Store* store, const std::string* image) : g(path) {
    // the cards first: reading the embeddings into RAM below takes seconds on a cold cache
    {
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        // a build for another count than the cards it is given is a config or build mistake (a 2-card binary on
        // prod's three would serve, slower): CUDA_VISIBLE_DEVICES (the config's "gpu") must name exactly NCARD
        if (ndev != NCARD)
            throw std::runtime_error("fnx: built for " + std::to_string(NCARD) + " cards (FNX_NCARD), " + std::to_string(ndev) +
                                     " visible: set CUDA_VISIBLE_DEVICES (a config's \"gpu\") to " + std::to_string(NCARD) +
                                     " of them, or build for " + std::to_string(ndev) + " (make FNX_NCARD=" + std::to_string(ndev) + ")");
        check_cards();
    }
    check_supported(g);
#if FNX_27B
    const std::string p = "qwen35.";
    // block_count holds the draft (nextn) layer too
    if (g.i(p + "block_count") != NL + g.i(p + "nextn_predict_layers") || g.i(p + "nextn_predict_layers") != 1 ||
        g.i(p + "embedding_length") != N || g.i(p + "feed_forward_length") != FFD || g.i(p + "ssm.group_count") != NKH ||
        g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "full_attention_interval") != 4 ||
        g.i(p + "attention.key_length") != HD || g.i(p + "attention.value_length") != HD || g.i(p + "ssm.state_size") != HS ||
        g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.conv_kernel") != 4 || g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("27b: this GGUF's geometry is not Qwen3.8-27B's");
#else
    const std::string p = "qwen4exp.";
    // the model is fixed (src/static_params.hpp): every GGUF dimension and knob is checked against the constants, and
    // a different model aborts the load here, before weights are placed anywhere
    if (g.s("general.architecture") != stat::MODEL_ARCH)
        throw std::runtime_error("fnx: this GGUF's general.architecture is '" + g.s("general.architecture") + "', the static build is for '" +
                                 stat::MODEL_ARCH + "' (Qwen3.8-Flash-Next)");
    if (g.i(p + "block_count") != NL || g.i(p + "embedding_length") != N || g.i(p + "expert_count") != NEXP ||
        g.i(p + "ssm.group_count") != NKH || g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "hyper_connection.count") != HC ||
        g.i(p + "hyper_connection.low_rank") != LR || g.i(p + "expert_feed_forward_length") != FF ||
        g.i(p + "expert_shared_feed_forward_length") != FF_SH || g.i(p + "attention.key_length") != HD ||
        g.i(p + "attention.value_length") != HD || g.i(p + "full_attention_interval") != stat::MODEL_FULL_ATT_INTERVAL ||
        g.i(p + "ssm.state_size") != HS || g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.conv_kernel") != stat::MODEL_CONV_KERNEL ||
        g.i(p + "attention.indexer.head_count") != QSA_HEADS || g.i(p + "attention.indexer.key_length") != QSA_KEY ||
        g.i(p + "attention.indexer.top_k") != QSA_TOP_K || g.i(p + "expert_used_count") != TOPK ||
        g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("fnx: this GGUF's geometry is not Flash-Next's (it must match src/static_params.hpp's MODEL_ constants)");
    // the shared expert is split by the routed experts' ff ranges (CardW ff0, ff1)
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (g.t(b + "ffn_gate_shexp.weight").ne[1] != FF || g.t(b + "ffn_up_shexp.weight").ne[1] != FF || g.t(b + "ffn_down_shexp.weight").ne[0] != FF)
            throw std::runtime_error("fnx: layer " + std::to_string(l) + "'s shared expert is not " + std::to_string(FF) + " wide");
    }
#endif
    eps = (float) g.f(p + "attention.layer_norm_rms_epsilon");
    if (eps != (float) stat::MODEL_EPS)
        throw std::runtime_error("fnx: this GGUF's attention.layer_norm_rms_epsilon is " + std::to_string(eps) +
                                 ", the static model's is " + std::to_string((float) stat::MODEL_EPS) + " (src/static_params.hpp)");
    rope_base = (float) g.f(p + "rope.freq_base");
    if (rope_base != (float) stat::MODEL_ROPE_BASE)
        throw std::runtime_error("fnx: this GGUF's rope.freq_base is " + std::to_string(rope_base) +
                                 ", the static model's is " + std::to_string((float) stat::MODEL_ROPE_BASE) + " (src/static_params.hpp)");
    // the trained length bounds the context (Engine refuses past it, or past it x FNX_ROPE_SCALE), so a model must name it
    {
        const int64_t n = g.i(p + "context_length");
        if (n <= 0 || n > INT32_MAX) throw std::runtime_error("fnx: " + p + "context_length " + std::to_string(n) + " is not a context length");
        if ((int) n != stat::MODEL_CTX_TRAIN)
            throw std::runtime_error("fnx: this GGUF's context_length is " + std::to_string(n) + ", the static model's is " +
                                     std::to_string(stat::MODEL_CTX_TRAIN) + " (src/static_params.hpp)");
        ctx_train = (int) n;
    }
    // the model's own rotary scaling, which Engine runs by default (choose_rope); what sFNX cannot follow throws here
    {
        const ModelRope mr = model_rope(g, p);
        yarn_factor = mr.yarn_factor;
        yarn_orig = mr.yarn_orig;
    }
    tok_embd = &g.t("token_embd.weight");
#if FNX_27B
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("27b: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    vocab = (int) tok_embd->ne[1];
    if (g.t("output.weight").ne[1] != vocab || g.t("output.weight").ne[0] != N)
        throw std::runtime_error("27b: output.weight is not [" + std::to_string(N) + "][" + std::to_string(vocab) + "] (token_embd's vocabulary)");
    {   // the host gathers its rows every window: a row read from the disk costs milliseconds, so keep it in RAM
        const auto t0 = std::chrono::steady_clock::now();
        const bool all = lock_tables({tok_embd}).empty();
        std::fprintf(stderr, "27b: %s (%.1f GB) %s in RAM in %.1f s\n", tok_embd->name.c_str(), tok_embd->nbytes / 1e9, all ? "locked" : "read",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
#else
    ple_table = &g.t("per_layer_token_embd.weight");
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("fnx: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    if (ple_table->type != T_IQ4_NL && ple_table->type != T_Q8_0)
        throw std::runtime_error("fnx: per_layer_token_embd.weight is neither IQ4_NL nor Q8_0 (the host's PLE rows read those)");
    vocab = (int) tok_embd->ne[1];
    if (vocab != stat::MODEL_VOCAB)
        throw std::runtime_error("fnx: this GGUF's vocabulary is " + std::to_string(vocab) + " rows, the static model's is " +
                                 std::to_string(stat::MODEL_VOCAB) + " (src/static_params.hpp)");
    // the host gathers rows of these two every window: a row read from the disk costs milliseconds, so keep them in RAM
    {
        const auto t0 = std::chrono::steady_clock::now();
        // the PLE table first: the host reads about 24 scattered rows of it a token against one row of the token embedding, so when only part fits it is the part
        // that matters (measured on 2x A6000: with the unlocked pages dropped, locking the token embedding alone left prompts at 160 tokens/s, 4K, against 2,996 locked)
        const bool all = lock_tables({ple_table, tok_embd}).empty();
        const double lock_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "fnx: %s and %s (%.1f GB) %s in RAM in %.1f s\n", tok_embd->name.c_str(), ple_table->name.c_str(),
                     (tok_embd->nbytes + ple_table->nbytes) / 1e9, all ? "locked" : "read", lock_s);
        FNX_TRACE(3, lock_s * 1000.0, "read and page-locked %s + %s: %.1f GB, %s; from +%.0f ms to +%.0f ms of the process",
                  tok_embd->name.c_str(), ple_table->name.c_str(), (tok_embd->nbytes + ple_table->nbytes) / 1e9,
                  all ? "all of it locked" : "only what the lock limit allowed", trace::ms_since(trace::t0, t0), trace::ms_from_start());
    }
    for (int64_t v : g.ia(p + "ple.layer_multipliers")) ple_mult.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_offsets")) ple_off.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_vocab_sizes")) ple_vocab.push_back((uint64_t) v);
    // the gather reads ple_mult[0..PLE_ORDERS) and a head h at mixed % ple_vocab[h] + ple_off[h]: the arrays must be that
    // long and every head's range must stay inside the table, or the gather reads rows (or zero-modulo) the metadata invented
    if (ple_mult.size() != PLE_ORDERS || ple_off.size() != PLE_HEADS || ple_vocab.size() != PLE_HEADS)
        throw std::runtime_error("fnx: the PLE metadata holds " + std::to_string(ple_mult.size()) + " multipliers and " +
                                 std::to_string(ple_off.size()) + " offsets and " + std::to_string(ple_vocab.size()) +
                                 " vocab sizes, want " + std::to_string(PLE_ORDERS) + " and " + std::to_string(PLE_HEADS) + " and " +
                                 std::to_string(PLE_HEADS));
    {
        // a zero multiplier drops its n-gram from the hash silently: the gather still runs, on fewer orders than the model trained with
        for (int j = 0; j < PLE_ORDERS; ++j)
            if (!ple_mult[j]) throw std::runtime_error("fnx: PLE multiplier " + std::to_string(j) + " is 0, which drops that n-gram from the hash");
        static_assert(PLE_HEADS * PLE_DIM == N, "the gather tiles PLE_HEADS rows of PLE_DIM into one embedding row");
        if (ple_table->ne[0] != PLE_DIM)
            throw std::runtime_error("fnx: " + ple_table->name + " is " + std::to_string(ple_table->ne[0]) + " a row, not the " +
                                     std::to_string(PLE_DIM) + " the gather tiles into the embedding");
        const uint64_t rows = (uint64_t) ple_table->ne[1];   // the gather reads rows of per_layer_token_embd, not the layer's key table
        for (int h = 0; h < PLE_HEADS; ++h) {
            // head h gathers rows [off, off+vocab): bound each side on its own so a negative offset (which wraps huge)
            // trips the check instead of slipping past a summed top
            if (!ple_vocab[h]) throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " has an empty vocabulary");
            if (ple_off[h] >= rows || ple_vocab[h] > rows - ple_off[h])
                throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " gathers from row " + std::to_string((int64_t) ple_off[h]) +
                                         " for " + std::to_string(ple_vocab[h]) + ", past " + ple_table->name + "'s " + std::to_string(rows));
        }
    }
    ple_eos = g.i(p + "ple.eos_token_id");
    ple_image = g.i(p + "ple.image_token_id");
    if (ple_eos != stat::MODEL_PLE_EOS || ple_image != stat::MODEL_PLE_IMAGE)
        throw std::runtime_error("fnx: this GGUF's PLE token ids are " + std::to_string(ple_eos) + " / " + std::to_string(ple_image) +
                                 ", the static model's are " + std::to_string(stat::MODEL_PLE_EOS) + " / " + std::to_string(stat::MODEL_PLE_IMAGE) +
                                 " (src/static_params.hpp)");
#endif
    cards.resize(NCARD);
    // key heads per card (their q and k), value heads (numbered s * NKH + k, listed ascending: the order the card's
    // slices are laid out in) and FF slices, by card_split.hpp's rule
    int kparts[NCARD][2], ffparts[NCARD][2];
    std::vector<std::vector<int>> vparts(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        kparts[c][0] = khead_first(NCARD, c);
        kparts[c][1] = khead_count(NCARD, c);
        ffparts[c][0] = ff_lo(NCARD, c);
        ffparts[c][1] = ff_hi(NCARD, c);
    }
    for (int v = 0; v < NVH; ++v) vparts[(size_t) vhead_card(NCARD, v)].push_back(v);
    for (int c = 0; c < NCARD; ++c) {
        const std::string slice = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(ffparts[c][0]) + ", " +
                                  std::to_string(ffparts[c][1]) + ")";
        if (ffparts[c][0] % 32 || ffparts[c][1] % 32) throw std::runtime_error("fnx: " + slice + " is not whole 32-value blocks");
        if (ffparts[c][1] - ffparts[c][0] > FF_CARD_MAX)
            throw std::runtime_error("fnx: " + slice + " is wider than FF_CARD_MAX (" + std::to_string(FF_CARD_MAX) + ")");
        if (ffparts[c][0] != (c ? ffparts[c - 1][1] : 0)) throw std::runtime_error("fnx: " + slice + " does not start where the last ended");
    }
    if (ffparts[NCARD - 1][1] != FF) throw std::runtime_error("fnx: the cards' FF slices do not cover the FF width");
    {   // every value head on exactly one card, beside its key head (value head v belongs to key head v % NKH)
        std::vector<int> seen(NVH, 0);
        for (int c = 0; c < NCARD; ++c)
            for (const int v : vparts[(size_t) c]) {
                if (v < 0 || v >= NVH) throw std::runtime_error("fnx: card " + std::to_string(c) + " lists value head " + std::to_string(v));
                ++seen[(size_t) v];
                const int k = v % NKH;
                if (k < kparts[c][0] || k >= kparts[c][0] + kparts[c][1])
                    throw std::runtime_error("fnx: card " + std::to_string(c) + " has value head " + std::to_string(v) + " without its key head " +
                                             std::to_string(k));
            }
        for (int v = 0; v < NVH; ++v)
            if (seen[(size_t) v] != 1)
                throw std::runtime_error("fnx: value head " + std::to_string(v) + " is on " + std::to_string(seen[(size_t) v]) + " cards");
    }
    const int vstep = (vocab + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        CardW& cw = cards[c];
        cw.dev = c;
        cw.k0 = kparts[c][0];
        cw.nk = kparts[c][1];
        cw.vheads = vparts[c];
        cw.q0 = c * (NQH / NCARD);
        cw.nq = NQH / NCARD;
        cw.kv0 = cw.q0 / (NQH / NKVH);
        cw.nkv = (cw.q0 + cw.nq - 1) / (NQH / NKVH) - cw.kv0 + 1;
        cw.ff0 = ffparts[c][0];
        cw.ff1 = ffparts[c][1];
        cw.v0 = c * vstep;
        cw.v1 = std::min(vocab, (c + 1) * vstep);
    }
#if FNX_27B
    for (int c = 0; c < NCARD; ++c) cards[c].fd0 = ffd_lo(NCARD, c), cards[c].fd1 = ffd_lo(NCARD, c + 1);
    if (cards[NCARD - 1].fd1 != FFD) throw std::runtime_error("27b: the cards' dense FF slices do not cover its width");
    {   // the image-pad token, whose runs in a prompt are a picture's cells (tools/sfnx.cpp, GENI)
        const std::vector<std::string>& toks = g.tokens();
        const auto it = std::find(toks.begin(), toks.end(), "<|image_pad|>");
        if (it == toks.end()) throw std::runtime_error("27b: the tokenizer has no <|image_pad|> token");
        ple_image = it - toks.begin();
        // the ids the engine process stops and starts turns on (tools/sfnx.cpp's EOS and 248045, front/engine_limits.py's
        // EOS_IDS), which are Flash-Next's tokenizer's: a GGUF tokenized otherwise would run past its turns' ends
        for (const auto& [id, want] : {std::pair{248044, "<|endoftext|>"}, std::pair{248045, "<|im_start|>"}, std::pair{248046, "<|im_end|>"}})
            if ((size_t) id >= toks.size() || toks[(size_t) id] != want)
                throw std::runtime_error("27b: token " + std::to_string(id) + " is '" + ((size_t) id < toks.size() ? toks[(size_t) id] : "") +
                                         "', the engine stops on it as " + want);
    }
    if (how != Load::PLAIN) throw std::runtime_error("27b: plain loads only (the lab's holder does not hold the 27B)");
#endif
    if (how == Load::ATTACH) {   // a lab worker: the holder's weights are mapped already; take its tables, place the experts
        if (!image) throw std::runtime_error("fnx: attaching needs the holder's image");
        if (!store) throw std::runtime_error("fnx: attaching needs the store the holder's memory is mapped in");
        restore(*image, *store);
        place_experts();
        return;
    }
    if (how == Load::HOLD && !store) throw std::runtime_error("fnx: holding needs a store");
#if !FNX_27B
    if (how == Load::PLAIN) {
        choose_residency();
        arena = false;
        g_layer_exp_sizes.resize((size_t) NL);
        size_t total_exp_b = 0;
        std::vector<std::pair<size_t, size_t>> pool_types;
        int layer_pool[NL] = {};
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const Tensor& tg = g.t(b + "ffn_gate_exps.weight");
            const Tensor& tu = g.t(b + "ffn_up_exps.weight");
            const Tensor& td = g.t(b + "ffn_down_exps.weight");
            const size_t gu_b = (tg.type == T_Q2_0 ? tg.nbytes * 2 : tg.nbytes) + (tu.type == T_Q2_0 ? tu.nbytes * 2 : tu.nbytes);
            const size_t dn_b = (td.type == T_Q2_0 ? td.nbytes * 2 : td.nbytes);
            g_layer_exp_sizes[(size_t) l] = {gu_b / NEXP, dn_b / NEXP};
            total_exp_b += gu_b + dn_b;
            auto it = std::find(pool_types.begin(), pool_types.end(), g_layer_exp_sizes[(size_t) l]);
            if (it == pool_types.end()) {
                pool_types.push_back(g_layer_exp_sizes[(size_t) l]);
                it = pool_types.end() - 1;
            }
            layer_pool[l] = (int) (it - pool_types.begin());
        }
        const auto t_cap = std::chrono::steady_clock::now();   // FNX_LOAD_TRACE phase 4: the probe and the auto-cap together
        double min_free_gib = 999.0;
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const double fg = (double) free_b / (double) (1ULL << 30);
                std::fprintf(stderr, "[DEBUG-FNX] GPU %d initial VRAM: free=%.2f GiB / total=%.2f GiB%c",
                             cards[c].dev, fg, (double) total_b / (double) (1ULL << 30), 10);
                if (fg < min_free_gib) min_free_gib = fg;
            }
        }
        // FNX_VRAM_RESERVE_GIB: static (src/static_params.hpp): 6 GiB on this launch config (the old code's own default was 6.8)
        const double reserve_gib = stat::VRAM_RESERVE_GIB;
        const double max_exp_per_card_gib = std::max(2.0, min_free_gib - reserve_gib);
        size_t max_total_vram_b = (size_t) (max_exp_per_card_gib * NCARD * (double) (1ULL << 30));
        if (resident.empty()) {
            resident.assign((size_t) NL, std::vector<char>((size_t) NEXP, 1));
        }
        const int min_pool_slots = EXPERT_WINDOW_SLOTS + 16;
        int pool_cnt[EC_POOLS] = {};
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NEXP; ++e)
                if (resident[(size_t) l][(size_t) e]) ++pool_cnt[layer_pool[l]];
        for (int p = 0; p < (int) pool_types.size(); ++p) {
            if (pool_cnt[p] < min_pool_slots) {
                std::vector<int> cand;
                for (int l = 0; l < NL; ++l)
                    if (layer_pool[l] == p)
                        for (int e = 0; e < NEXP; ++e)
                            if (!resident[(size_t) l][(size_t) e]) cand.push_back(l * NEXP + e);
                if (score.size() == (size_t) NL * NEXP) {
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
                }
                for (int idx : cand) {
                    if (pool_cnt[p] >= min_pool_slots) break;
                    resident[(size_t) (idx / NEXP)][(size_t) (idx % NEXP)] = 1;
                    ++pool_cnt[p];
                }
                std::fprintf(stderr, "[DEBUG-FNX] Promoted pool %d slots to %d (minimum window requirement >= %d)%c",
                             p, pool_cnt[p], EXPERT_WINDOW_SLOTS, 10);
            }
        }
        size_t cur_vram_b = 0;
        for (int l = 0; l < NL; ++l) {
            const size_t eb = g_layer_exp_sizes[(size_t) l].first + g_layer_exp_sizes[(size_t) l].second;
            for (int e = 0; e < NEXP; ++e)
                if (resident[(size_t) l][(size_t) e]) cur_vram_b += eb;
        }
        std::fprintf(stderr, "[DEBUG-FNX] Before auto-cap: total_experts=%.2f GiB, initial_vram_experts=%.2f GiB, target_vram_cap=%.2f GiB (%.2f GiB/card)%c",
                     (double) total_exp_b / (1ULL << 30), (double) cur_vram_b / (1ULL << 30),
                     (double) max_total_vram_b / (1ULL << 30), max_exp_per_card_gib, 10);
        if (cur_vram_b < max_total_vram_b) {
            std::vector<int> cold_idx;
            for (int l = 0; l < NL; ++l)
                for (int e = 0; e < NEXP; ++e)
                    if (!resident[(size_t) l][(size_t) e]) cold_idx.push_back(l * NEXP + e);
            if (score.size() == (size_t) NL * NEXP) {
                std::stable_sort(cold_idx.begin(), cold_idx.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
            }
            int promoted = 0;
            for (int idx : cold_idx) {
                const int l = idx / NEXP, e = idx % NEXP, p = layer_pool[l];
                const size_t eb = g_layer_exp_sizes[(size_t) l].first + g_layer_exp_sizes[(size_t) l].second;
                if (cur_vram_b + eb > max_total_vram_b) continue;
                resident[(size_t) l][(size_t) e] = 1;
                cur_vram_b += eb;
                ++pool_cnt[p];
                ++promoted;
            }
            if (promoted > 0) {
                std::fprintf(stderr, "[DEBUG-FNX] Auto-promoted %d experts into GPU VRAM -> VRAM_experts=%.2f GiB (%.2f GiB/card), Host_RAM_experts=%.2f GiB [pools: %d, %d, %d, %d]%c",
                             promoted, (double) cur_vram_b / (1ULL << 30), (double) cur_vram_b / NCARD / (1ULL << 30),
                             (double) (total_exp_b - cur_vram_b) / (1ULL << 30),
                             pool_cnt[0], pool_cnt[1], pool_cnt[2], pool_cnt[3], 10);
            }
        }
        if (cur_vram_b > max_total_vram_b) {
            std::vector<int> res_idx;
            for (int l = 0; l < NL; ++l)
                for (int e = 0; e < NEXP; ++e)
                    if (resident[(size_t) l][(size_t) e]) res_idx.push_back(l * NEXP + e);
            if (score.size() == (size_t) NL * NEXP) {
                std::stable_sort(res_idx.begin(), res_idx.end(), [&](int a, int b) { return score[(size_t) a] < score[(size_t) b]; });
            }
            int demoted = 0;
            for (int idx : res_idx) {
                if (cur_vram_b <= max_total_vram_b) break;
                const int l = idx / NEXP, e = idx % NEXP, p = layer_pool[l];
                if (pool_cnt[p] <= min_pool_slots) continue;
                const size_t eb = g_layer_exp_sizes[(size_t) l].first + g_layer_exp_sizes[(size_t) l].second;
                resident[(size_t) l][(size_t) e] = 0;
                cur_vram_b -= eb;
                --pool_cnt[p];
                ++demoted;
            }
            std::fprintf(stderr, "[DEBUG-FNX] Auto-offloaded %d experts -> VRAM_experts=%.2f GiB (%.2f GiB/card), Host_RAM_experts=%.2f GiB [pools: %d, %d, %d, %d]%c",
                         demoted, (double) cur_vram_b / (1ULL << 30), (double) cur_vram_b / NCARD / (1ULL << 30),
                         (double) (total_exp_b - cur_vram_b) / (1ULL << 30),
                         pool_cnt[0], pool_cnt[1], pool_cnt[2], pool_cnt[3], 10);
        }
        FNX_TRACE(4, trace::ms_since(t_cap), "%d cards' free VRAM probed (min %.2f GiB), then the auto-cap: %.2f GiB of the "
                  "%.2f GiB of routed experts left in VRAM, %.1f GiB a card kept free (FNX_VRAM_RESERVE_GIB)",
                  NCARD, min_free_gib, (double) cur_vram_b / (1ULL << 30), (double) total_exp_b / (1ULL << 30), reserve_gib);
    }   // the holder leaves that to its workers: every expert to a host copy
#endif
    const auto t0 = std::chrono::steady_clock::now();
    g_router_bf_rows = 0;   // counted per load: the line after the cards reports this load's rows
    // FNX_LOAD_PIPE: the Stager's group buffers come page-locked, so the bytes the four card threads send to their
    // cards are read by DMA instead of by the driver's bounce copy, and the loader may skip the temporaries between
    // the buffer and the card. Off by default; with it off every line of the place chain is what it was.
    const bool pipe = load_pipe();
    const bool mapdma = load_mapdma();
    if (pipe) Stager::set_host_allocator(pipe_buf_get, pipe_buf_put);
    Stager st(g, stage_groups(g), NCARD);
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                load_card(st, cards[c], resident, arena ? &score : nullptr, how == Load::HOLD ? store : nullptr,
                          how == Load::HOLD || !resident.empty(), g);
            } catch (const std::exception& e) {
                errs[c] = e.what();
                st.abort("card " + std::to_string(c) + " failed");   // the other cards wait on groups no one gives back
            }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
    {   // one line that proves the load path: the bf16 router rows the cards were given, counted from what the loaders
        // put up rather than from the file's backups - a canonical file keeps no bf16 rows of its routers, and its
        // cards get them anyway. Per card: four cards each get the same rows, and this line prints one copy.
        const long long nbf = g_router_bf_rows.load() * 2 / NCARD;
        std::fprintf(stderr, "fnx: router bf16 rows at load: %.1f MiB (%s)\n", nbf / 1e6,
                     nbf ? "a bf16 copy went to every card" : "no bf16 rows built: f32 only");
    }
    g.free_bf_backups();   // every card has its router's bf16 copy: the load-time backup is done
    // 1段目: madvise(MADV_DONTNEED) でプロセスのページテーブル(Mapped)からGGUF領域を切り離す
    // 2段目: PTEが外れた状態で posix_fadvise(POSIX_FADV_DONTNEED) を呼び、buff/cache からも即座に解放する
    //
    // FNX_KEEP_CACHE=1 skips both: the shards' pages stay in the page cache. The drop is today's behaviour and stays the
    // default (it is what keeps a start's buff/cache honest on a box that runs one model at a time); on a box with RAM to
    // spare it is also the reason the next start's first groups come off the disk. Nothing else changes either way, and
    // FNX_LOAD_TRACE's phase 8 prints in both cases so a start says which one it did.
    static const bool keep_cache = env_int("FNX_KEEP_CACHE", 0) != 0;
    const auto t_tail = std::chrono::steady_clock::now();   // FNX_LOAD_TRACE phase 8
    if (!keep_cache) {
        for (int s = 0; s < g.shards(); ++s) {
            advise_inner_pages((const char*) g.shard_base(s), g.shard_size(s), MADV_DONTNEED);
            int fd = ::open(g.shard_path(s).c_str(), O_RDONLY);
            if (fd >= 0) {
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
    }
    if (trace::on()) {
        size_t mapped_b = 0;
        for (int s = 0; s < g.shards(); ++s) mapped_b += g.shard_size(s);
        if (keep_cache)
            FNX_TRACE(8, trace::ms_since(t_tail), "%d shard(s), %.1f GiB of mapping KEPT: FNX_KEEP_CACHE=1, so no "
                      "MADV_DONTNEED and no POSIX_FADV_DONTNEED - the file's pages stay in the page cache; from +%.0f to "
                      "+%.0f ms of the process", g.shards(), (double) mapped_b / (1ULL << 30),
                      trace::ms_since(trace::t0, t_tail), trace::ms_from_start());
        else
            FNX_TRACE(8, trace::ms_since(t_tail), "%d shard(s): MADV_DONTNEED on %.1f GiB of mapping, then POSIX_FADV_DONTNEED on "
                      "the same files; from +%.0f to +%.0f ms of the process", g.shards(), (double) mapped_b / (1ULL << 30),
                      trace::ms_since(trace::t0, t_tail), trace::ms_from_start());
    }
    // the disk rate only when the disk gave nearly all of it (tools/lab.sh estimates its next cold loads from it)
    const double disk = st.disk_bytes() / 1e9, cache = st.cache_bytes() / 1e9;
    char rate[64] = "";
    if (cache < 0.05 * (disk + cache)) std::snprintf(rate, sizeof rate, " at %.2f GB/s", disk / st.read_seconds());
    std::fprintf(stderr, "fnx: weights read in %.1f s of reading (%.1f GB from the disk%s, %.1f GB from the page cache), placed in %.1f s\n",
                 st.read_seconds(), disk, rate, cache, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (pipe) {   // which place chain ran: the line an A/B of a load reads
        const int nl = g_direct_layers.load();
        std::fprintf(stderr, "fnx: FNX_LOAD_PIPE on: %d of %d card-layers put their routed experts straight into their slots"
                             " from the group buffer, which came back page-locked=%s\n",
                     nl, NL * NCARD, st.pinned() ? "yes" : "no");
        if (!nl) std::fprintf(stderr, "fnx: FNX_LOAD_PIPE: nothing went direct: the place chain ran as it does with the switch off\n");
    }
    if (mapdma) {
        std::fprintf(stderr, "fnx: FNX_LOAD_MAPDMA on: %d of %d card-layers read straight from the shard mapping"
                             " (mincore gate: %d layers fell back)\n",
                     g_mapdma_layers.load(), NL * NCARD, g_mapdma_gate_fallback.load());
        if (!g_mapdma_layers.load())
            std::fprintf(stderr, "fnx: FNX_LOAD_MAPDMA: no layer used the mapping path; the group-buffer FNX_LOAD_PIPE path ran\n");
    }
}

void Model::choose_residency() {
    resident.clear();
    score.clear();
    // prod's settings are the defaults: the arena, the coldest 3 GiB of experts in RAM, ranked by
    // data/expert-routes.bin (expert use tallied over an agentic code-review panel).
    // FNX_ARENA=0 and FNX_EXPERT_RAM_GIB=off together: every expert in VRAM, no expert cache.
    // Static (src/static_params.hpp): that combo is compiled in; enforce_static_config() already refused a server
    // that passed different FNX_ARENA / FNX_EXPERT_RAM_GIB values. (To move off it: change the constants; a numeric
    // FNX_EXPERT_RAM_GIB's GiB parse lives in the history.)
    arena = stat::ARENA != 0;
    const bool cache = std::strcmp(stat::EXPERT_RAM_GIB, "off") != 0;
    double ram_gib = 3.0;
    if (arena && !cache) throw std::runtime_error("fnx: FNX_EXPERT_RAM_GIB=off needs FNX_ARENA=0 (the arena lends the cache's slots)");
    if (cache) {
        const double want = ram_gib * (double) (1ull << 30);
        const char* prof_s = std::getenv("FNX_EXPERT_PROFILE");
        const std::string prof_d = std::string(FNX_DIR) + "/data/expert-routes.bin";
        const char* prof = prof_s ? prof_s : prof_d.c_str();
        std::vector<unsigned> cnt((size_t) 2 * NL * NEXP);
        {
            std::FILE* f = std::fopen(prof, "rb");
            if (!f || std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) != cnt.size() || std::fgetc(f) != EOF)
                throw std::runtime_error(std::string("fnx: FNX_EXPERT_PROFILE ") + prof + ": not " + std::to_string(cnt.size()) + " tallies");
            std::fclose(f);
        }
        // decode and prompt picks weighted equally (each kind's share of its total), per byte; the coldest go to RAM
        double td = 0, tp = 0;
        for (int i = 0; i < NL * NEXP; ++i) { td += cnt[(size_t) i]; tp += cnt[(size_t) (NL * NEXP + i)]; }
        std::vector<double> bytes(NL);
        std::vector<std::pair<size_t, size_t>> sizes(NL);
        score.assign((size_t) NL * NEXP, 0.0);
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            sizes[(size_t) l] = {(g.t(b + "ffn_gate_exps.weight").nbytes + g.t(b + "ffn_up_exps.weight").nbytes) / NEXP,
                                g.t(b + "ffn_down_exps.weight").nbytes / NEXP};
            bytes[(size_t) l] = (double) sizes[(size_t) l].first + sizes[(size_t) l].second;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                score[i] = (cnt[i] / std::max(1.0, td) + cnt[(size_t) NL * NEXP + i] / std::max(1.0, tp)) / bytes[(size_t) l];
            }
        }
        auto plan = expert_residency(sizes, score, NEXP, EXPERT_WINDOW_SLOTS, want, ram_extra);
        resident = std::move(plan.resident);
        std::fprintf(stderr, "fnx: %d of %d routed experts (%.1f GiB) in RAM, ranked by %s%s\n", plan.count, NL * NEXP, plan.moved / (1ull << 30), prof,
                     ram_extra ? (" (" + std::to_string(ram_extra) + " of them because VRAM was short)").c_str() : "");
    }
}

namespace {
template <typename F>
void each_card(std::vector<CardW>& cards, F f) {
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
                f(cards[c]);
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
}
}  // namespace

void Model::place_experts() {
    choose_residency();
    each_card(cards, [&](CardW& c) {
        if (c.ec_host_gu.size() != (size_t) NL * NEXP) throw std::runtime_error("fnx: placing experts needs their host copies");
        const size_t before = c.bytes;
        Up up{c, nullptr, &c.expert_mem};
        if (resident.empty()) {   // every expert in VRAM: each layer's host copy is one block
            for (int l = 0; l < NL; ++l) {
                LayerW& L = c.L[(size_t) l];
                L.gu_e.p = up.put<uint8_t>(c.ec_host_gu[(size_t) l * NEXP], (size_t) NEXP * L.gu_e_stride);
                L.down_e.p = up.put<uint8_t>(c.ec_host_dn[(size_t) l * NEXP], (size_t) NEXP * L.down_e_stride);
            }
        } else {
            const std::vector<const char*> hgu = c.ec_host_gu, hdn = c.ec_host_dn;
            up.expert_cache(resident, hgu, hdn, arena ? &score : nullptr);
        }
        c.expert_bytes = c.bytes - before;
    });
}

void Model::free_experts() {
    each_card(cards, [&](CardW& c) {
        for (void* p : c.expert_mem) ck(cudaFree(p), "free experts");
        c.expert_mem.clear();
        c.bytes -= c.expert_bytes;
        c.expert_bytes = 0;
        c.ec = ExpertCache{};
        c.ec_owner0.clear();
        c.ec_slot0.clear();
        for (LayerW& L : c.L) {
            L.gu_e.p = L.down_e.p = nullptr;
            L.gu_e.ep = L.down_e.ep = nullptr;
        }
    });
}

// ---------------------------------------------------------------- the holder's tables for a worker
// Per card what load_card stored (the geometry the constructor sets again): its pointers, the layers, the experts'
// host copies. card_fields lists them once for both directions; a field added to CardW without it fails the size check.
namespace {
static_assert(std::is_trivially_copyable<LayerW>::value && std::is_trivially_copyable<DW>::value, "layers copied as bytes");
struct Img {
    std::string s;
    size_t at = 0;
    template <typename T> void put(const T& v) { s.append((const char*) &v, sizeof v); }
    template <typename T> void get(T& v) {
        if (at + sizeof v > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        std::memcpy((void*) &v, s.data() + at, sizeof v);
        at += sizeof v;
    }
    template <typename T> void put_vec(const std::vector<T>& v) {
        put((uint64_t) v.size());
        s.append((const char*) v.data(), v.size() * sizeof(T));
    }
    template <typename T> void get_vec(std::vector<T>& v) {
        uint64_t n = 0;
        get(n);
        if (at + n * sizeof(T) > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        v.resize(n);
        std::memcpy((void*) v.data(), s.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};
template <typename F>
void card_fields(CardW& c, F f) {
    f(c.vmap), f(c.head_norm), f(c.head_down), f(c.head_up), f(c.out), f(c.ple_key), f(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv), f(c.bytes), f(c.host_bytes);
}
#if !FNX_27B   // the 27B has no holder (plain loads only)
static_assert(sizeof(CardW) == 944, "CardW changed: put what load_card stores in card_fields, then update this size");
#endif
// every address load_card stores, in a card and in a layer: a worker moves them to where it mapped the holder's memory
template <typename F>
void card_ptrs(CardW& c, F f) {
    auto q8 = [&](Q8S& s) { f(s.q), f(s.d); };
    auto dw = [&](DW& d) { f(d.p), q8(d.s), f(d.ep); };
    f(c.vmap), f(c.head_norm), q8(c.head_down), q8(c.head_up), dw(c.out), dw(c.ple_key), dw(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv);
    for (LayerW& w : c.L) {
        for (int h = 0; h < 2; ++h) f(w.hc_norm[h]), q8(w.hc_down[h]), q8(w.hc_up[h]), f(w.hc_inj[h]);
        f(w.router), f(w.router_bf), dw(w.qkv), dw(w.z), dw(w.ssm_out), dw(w.qkvz), f(w.ab), f(w.conv), f(w.alpha), f(w.beta), f(w.ssm_a),
            f(w.dt_bias), f(w.ssm_norm);
        dw(w.wq), dw(w.wk), dw(w.wv), dw(w.wo), f(w.q_norm), f(w.k_norm), f(w.idx_wq), f(w.idx_wk), dw(w.idx_qk), f(w.idx_qn),
            f(w.idx_kn);
        dw(w.gu_e), dw(w.down_e), dw(w.sh_gu), dw(w.sh_down);
    }
    for (const char*& p : c.ec_host_gu) f(p);
    for (const char*& p : c.ec_host_dn) f(p);
}
#if !FNX_27B
static_assert(sizeof(LayerW) == 960, "LayerW changed: put its new addresses in card_ptrs, then update this size");
#endif
}  // namespace

std::string Model::image() const {
    Img m;
    m.put((uint32_t) 0x31474d49);   // "IMG1"
    for (const CardW& cc : cards) {
        CardW& c = const_cast<CardW&>(cc);
        card_fields(c, [&](auto& v) { m.put(v); });
        m.put_vec(c.L);
        m.put_vec(c.ec_host_gu);
        m.put_vec(c.ec_host_dn);
    }
    return m.s;
}

void Model::restore(const std::string& image, const Store& store) {
    Img m{image};
    uint32_t magic = 0;
    m.get(magic);
    if (magic != 0x31474d49) throw std::runtime_error("fnx: not a holder's image");
    for (CardW& c : cards) {
        card_fields(c, [&](auto& v) { m.get(v); });
        m.get_vec(c.L);
        m.get_vec(c.ec_host_gu);
        m.get_vec(c.ec_host_dn);
        if (c.L.size() != (size_t) NL) throw std::runtime_error("fnx: the holder's image has another layer count");
        card_ptrs(c, [&](auto& p) { store.move_ptr(p); });
    }
    if (m.at != image.size()) throw std::runtime_error("fnx: the holder's image is longer than its cards");
}

}  // namespace fnx
