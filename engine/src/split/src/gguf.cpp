#include "gguf.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>

#include "env.hpp"
#include "load_trace.hpp"
#include "tensor_convert.hpp"

namespace fnx {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4};
        case T_F16: return {1, 2};
        case T_BF16: return {1, 2};
        case T_Q4_0: return {32, 18};
        case T_Q4_1: return {32, 20};
        case T_Q5_0: return {32, 22};
        case T_Q5_1: return {32, 24};
        case T_Q8_0: return {32, 34};
        case T_Q8_1: return {32, 36};
        case T_Q2_K: return {256, 84};
        case T_Q3_K: return {256, 110};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ4_NL: return {32, 18};
        case T_IQ3_XXS: return {256, 98};
        case T_IQ3_S: return {256, 110};
        case T_IQ2_S: return {256, 82};
        case T_IQ4_XS: return {256, 136};
        case T_Q2_0: return {64, 18};
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

namespace {
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T> T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*) p, n);
        p += n;
        return s;
    }
};

int scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return -1;
}

int64_t read_int(Cur& c, uint32_t t) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>();
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
    }
    throw std::runtime_error("gguf: not an integer type");
}
}  // namespace

// Threads for the load-time conversion: STRATA_CONVERT_THREADS (1 = the single-threaded loop), else the machine's threads up to 8 (each holds one tensor as
// floats, 2 GB for the embedding table), never more than there are tensors to convert.
static int convert_threads(int jobs) {
    int n = 0;
    if (const char* v = std::getenv("STRATA_CONVERT_THREADS")) n = std::atoi(v);
    if (n <= 0) n = (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    return std::max(1, std::min(n, jobs));
}

Gguf::Gguf(const std::string& first) {
    std::smatch m;
    static const std::regex split(R"((.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
    if (std::regex_match(first, m, split)) {
        const int n = std::stoi(m[4]);
        for (int i = 1; i <= n; ++i) {
            char num[8];
            std::snprintf(num, sizeof num, "%05d", i);
            load_shard(m[1].str() + num + m[3].str() + m[4].str() + m[5].str(), i == 1);
        }
    } else {
        load_shard(first, true);
    }
    const auto t_hdr = std::chrono::steady_clock::now();
    FNX_TRACE(1, trace::ms_from_start(t_hdr), "%zu shard(s), %zu tensor(s) in the tables; the process point is C++ dynamic "
                                              "init, before main", maps_.size(), tensors_.size());
    convert_small_tensors();
}

// A file with routed experts in the IQ types or Strata's 2-bit type (the ISTA IQ3_S set) also keeps its dense matrices, routers,
// embeddings and projections in K-quants, IQ4_XS and BF16, which the engine does not read. Those are dequantized and written
// again as Q8_0 (F32 for the small ones), once, here; the routed experts are left as they are. A file without such experts
// (UD-Q4_K_XL, Q8_0) is not touched at all: the check below is the only difference for it.
void Gguf::convert_small_tensors() {
    bool mixed = false;
    for (const auto& kv : tensors_)
        mixed |= kv.second.type == T_IQ2_S || kv.second.type == T_IQ3_XXS || kv.second.type == T_IQ3_S || kv.second.type == T_Q2_0;
    iq_experts_ = mixed;
    if (!mixed) {
        if (trace::on())
            trace::skipped(2, "the file's routed experts need no conversion: nothing here calls conv::convert");
        return;
    }
    // #5800: every tensor is converted on its own (its own input, its own output vector), so the conversions run on several threads: one thread took 62 s of
    // a 122 s cold load of the ISTA IQ3_S set on a 12-core Xeon.  The jobs and their output slots are made in the map's order first, so owned_ holds
    // the same vectors in the same order as before and the bytes do not depend on the thread count.  STRATA_CONVERT_THREADS=1 is the old single-threaded loop.
    struct Job {
        Tensor* t;
        uint32_t want;   // the type to convert to
        bool repack;     // the routed Q2_0 -> Q4_0 repack instead (F32 is type 0: it cannot mark it)
        std::vector<uint8_t>* out;
    };
    std::vector<Job> jobs;
    for (auto& kv : tensors_) {
        Tensor& t = kv.second;
        if (t.type == T_Q2_0) {   // the routed down experts of some layers: the same values as Q4_0 blocks
            owned_.emplace_back();
            jobs.push_back({&t, 0, true, &owned_.back()});
            continue;
        }
        const uint32_t want = conv::wanted_type(t.name);
        if (want == 0xFFFFFFFFu || want == t.type) continue;
        // a BF16 router converted to F32: keep the file's rows, the decode router kernel reads bf16 codes directly
        // (an exact unpack), so model.cpp can put a bf16 copy on each card without rounding a value anywhere. A file
        // whose routers are not BF16 keeps no backup here: model.cpp still gives its cards bf16 rows, built from the
        // values by conv::router_bf16_rows (tensor_convert.hpp).
        if (t.type == T_BF16 && want == T_F32 && conv::is_router_name(t.name)) bf_backups_[t.name].assign(t.data, t.data + t.nbytes);
        owned_.emplace_back();
        jobs.push_back({&t, want, false, &owned_.back()});
    }
    const int n_threads = convert_threads((int) jobs.size());
    const auto t_conv0 = std::chrono::steady_clock::now();
    size_t conv_src_b = 0;
    if (trace::on()) {
        for (const Job& j : jobs) conv_src_b += j.t->nbytes;
        FNX_TRACE_SUB(2, "start", trace::ms_from_start(t_conv0), "%zu job(s) on %d thread(s); %.2f GiB in the file's types "
                          "(the number here is the time since the process start)", jobs.size(), n_threads,
                      (double) conv_src_b / (1ull << 30));
    }
    std::atomic<size_t> next{0};
    std::exception_ptr failed;
    std::mutex failed_mu;
    auto work = [&] {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= jobs.size()) return;
            try {
                const Job& j = jobs[i];
                if (j.repack) conv::repack_q2_0_to_q4_0(*j.t, *j.out);
                else conv::convert(*j.t, j.want, *j.out);
            } catch (...) {
                std::lock_guard<std::mutex> lk(failed_mu);
                if (!failed) failed = std::current_exception();
                next.store(jobs.size());   // the others stop at their next tensor
                return;
            }
        }
    };
    if (n_threads <= 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        for (int k = 0; k < n_threads; ++k) pool.emplace_back(work);
        for (std::thread& th : pool) th.join();
    }
    if (failed) std::rethrow_exception(failed);
    converted_ = (int) jobs.size();
    if (trace::on()) {
        size_t conv_dst_b = 0;
        for (const Job& j : jobs) conv_dst_b += j.t->nbytes;   // convert() leaves the tensor holding its new bytes
        FNX_TRACE_SUB(2, "finish", trace::ms_since(t_conv0), "%zu job(s), %d thread(s), %.2f GiB read -> %.2f GiB written, "
                          "from +%.0f ms to +%.0f ms of the process", jobs.size(), n_threads,
                      (double) conv_src_b / (1ull << 30), (double) conv_dst_b / (1ull << 30),
                      trace::ms_since(trace::t0, t_conv0), trace::ms_since(trace::t0));
    }
    std::fprintf(stderr, "gguf: %d dense/small tensors converted to Q8_0/F32 at load (the file's routed experts keep their types)\n", converted_);
}

Gguf::~Gguf() {
    for (Map& mp : maps_) {
#ifdef _WIN32
        if (mp.base) UnmapViewOfFile(mp.base);
        if (mp.hmap) CloseHandle((HANDLE) mp.hmap);
        if (mp.hfile && mp.hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) mp.hfile);
#else
        if (mp.base) munmap(mp.base, mp.size);
        if (mp.fd >= 0) close(mp.fd);
#endif
    }
}

void Gguf::load_shard(const std::string& path, bool meta) {
    Map mp;
    mp.path = path;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: cannot stat " + path);
    }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: CreateFileMapping failed for " + path);
    }
    void* base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hm);
        CloseHandle(hf);
        throw std::runtime_error("gguf: MapViewOfFile failed for " + path);
    }
    mp.hfile = (void*) hf;
    mp.hmap = (void*) hm;
    mp.size = (size_t) fsz.QuadPart;
    mp.base = base;
#else
    mp.fd = open(path.c_str(), O_RDONLY);
    if (mp.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    fstat(mp.fd, &st);
    mp.size = (size_t) st.st_size;
    mp.base = mmap(nullptr, mp.size, PROT_READ, MAP_SHARED, mp.fd, 0);
    if (mp.base == MAP_FAILED) throw std::runtime_error("gguf: mmap failed for " + path);
#endif
    maps_.push_back(mp);
    Cur c{(const uint8_t*) mp.base, (const uint8_t*) mp.base + mp.size};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);
    c.get<uint32_t>();
    const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        if (meta) keys_.insert(key);
        const uint32_t vt = c.get<uint32_t>();
        if (vt == 8) {
            std::string v = c.str();
            if (meta) strs_[key] = std::move(v);
        } else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            if (et == 8) {
#if FNX_27B   // the tokenizer's tokens: the 27B finds its image-pad token there (Flash-Next's GGUF names it)
                if (meta && key == "tokenizer.ggml.tokens") {
                    std::vector<std::string> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = c.str();
                    str_arrays_[key] = std::move(v);
                } else
#endif
                for (uint64_t k = 0; k < n; ++k) c.str();
            } else {
                const int sz = scalar_size(et);
                if (sz < 0) throw std::runtime_error("gguf: nested array in " + key);
                if (meta && et != 6 && et != 12) {
                    std::vector<int64_t> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = read_int(c, et);
                    int_arrays_[key] = std::move(v);
                } else {
                    c.p += n * (uint64_t) sz;
                }
            }
        } else if (vt == 6) {
            const float v = c.get<float>();
            if (meta) floats_[key] = v;
        } else if (vt == 12) {
            const double v = c.get<double>();
            if (meta) floats_[key] = v;
        } else {
            const int64_t v = read_int(c, vt);
            if (meta) ints_[key] = v;
            if (key == "general.alignment") {
                if (v < 1) throw std::runtime_error("gguf: general.alignment " + std::to_string(v) + " in " + path);
                align = (uint64_t) v;
            }
        }
    }
    std::vector<Tensor> ts;
    std::vector<uint64_t> offs;
    for (uint64_t i = 0; i < n_t; ++i) {
        Tensor t;
        t.name = c.str();
        const uint32_t n_dims = c.get<uint32_t>();
        if (n_dims < 1 || n_dims > 4)
            throw std::runtime_error("gguf: tensor " + t.name + " has " + std::to_string(n_dims) + " dimensions in " +
                                     path + " (1 to 4 allowed)");
        t.n_dims = (int) n_dims;
        for (int d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = c.get<uint64_t>();
            if (ne < 1 || ne > (uint64_t) INT64_MAX)
                throw std::runtime_error("gguf: tensor " + t.name + " has size " + std::to_string(ne) +
                                         " in dimension " + std::to_string(d) + " in " + path);
            t.ne[d] = (int64_t) ne;
        }
        t.type = c.get<uint32_t>();
        offs.push_back(c.get<uint64_t>());
        ts.push_back(t);
    }
    const uint64_t data0 = ((uint64_t) (c.p - (const uint8_t*) mp.base) + align - 1) / align * align;
    for (size_t i = 0; i < ts.size(); ++i) {
        Tensor& t = ts[i];
        const TypeInfo ti = type_info(t.type);
        // element count, byte count and end offset in checked arithmetic: a wrapped product would pass the end check
        uint64_t n_el = 1, nbytes = 0, end = 0;
        for (int d = 0; d < 4; ++d)
            if (__builtin_mul_overflow(n_el, (uint64_t) t.ne[d], &n_el))
                throw std::runtime_error("gguf: tensor " + t.name + "'s element count overflows in " + path);
        if (__builtin_mul_overflow(n_el / ti.block, (uint64_t) ti.bytes, &nbytes) ||
            __builtin_add_overflow(data0, offs[i], &end) || __builtin_add_overflow(end, nbytes, &end) ||
            end > mp.size)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of " + path);
        t.nbytes = (size_t) nbytes;
        t.data = (const uint8_t*) mp.base + data0 + offs[i];
        t.shard = (int) maps_.size() - 1;
        t.offset = data0 + offs[i];
        tensors_[t.name] = t;
    }
}

const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    if (const Tensor* p = find(name)) return *p;
    throw std::runtime_error("gguf: no tensor " + name);
}
bool Gguf::has(const std::string& key) const { return ints_.count(key) || floats_.count(key) || int_arrays_.count(key); }
int64_t Gguf::i(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf: no integer key " + key);
    return it->second;
}
double Gguf::f(const std::string& key) const {
    auto it = floats_.find(key);
    if (it == floats_.end()) throw std::runtime_error("gguf: no float key " + key);
    return it->second;
}
const std::string& Gguf::s(const std::string& key) const {
    auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf: no string key " + key);
    return it->second;
}
#if FNX_27B
const std::vector<std::string>& Gguf::tokens() const {
    auto it = str_arrays_.find("tokenizer.ggml.tokens");
    if (it == str_arrays_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second;
}
#endif

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    auto it = int_arrays_.find(key);
    if (it == int_arrays_.end()) throw std::runtime_error("gguf: no integer array " + key);
    return it->second;
}

// ---------------------------------------------------------------- Stager
namespace {
constexpr uint64_t PAGE = 4096;
constexpr uint64_t PIECE = 16ull << 20;   // 4 threads x 16 MiB: 3.4 GB/s from the NVMe; more of either did not read faster
constexpr int READERS = 4;
constexpr uint64_t MERGE_GAP = 1ull << 20;   // tensors closer than this in a file are read as one range
Stager::BufGet g_buf_get = nullptr;   // the process-wide group-buffer allocator set_host_allocator installs
Stager::BufPut g_buf_put = nullptr;

// FNX_STAGER_AHEAD - how many groups the reader may hold past the consumers. Unset or 0 is the caller's number (the
// 3 every load of this line has run with); 1 is the load reading one group at a time. The number is a RAM request:
// one host buffer per group in flight, each as large as the biggest group, so the peak is ahead + 1 buffers, and the
// cap below takes half of /proc/meminfo's MemAvailable - the same process wants RAM after this point (the expert
// arena, the draft layer's buffers, the page cache the model lives in). A request that does not fit is cut to the
// largest that does; if even 1 does not fit, the caller's number stands and the line says so. A non-numeric value is
// env_int's error naming the variable. Nothing else about the Stager moves: the groups, their spans, how many bytes
// each read is and how many consumers each group waits for are untouched, so the place chain sees the same bytes at
// any ahead - which is what makes it safe to raise on a box that has the memory.
int stager_ahead(int call, size_t buf_bytes) {
    const long long want = env_int("FNX_STAGER_AHEAD", 0);
    if (want <= 0) return call;
    int n = (int) std::min<long long>(want, 64);   // no load wants dozens of groups in flight; past this it is a typo
#ifndef _WIN32
    long long avail_kib = -1;
    if (std::FILE* f = std::fopen("/proc/meminfo", "re")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                avail_kib = std::strtoll(line + 13, nullptr, 10);
                break;
            }
        std::fclose(f);
    }
#else
    const long long avail_kib = -1;
#endif
    if (avail_kib <= 0 || buf_bytes == 0) {   // no MemAvailable to measure against: the caller's number stands
        std::fprintf(stderr, "gguf: FNX_STAGER_AHEAD=%lld ignored: no MemAvailable to size %zu MiB group buffers "
                             "against; reading %d group(s) ahead as usual\n", want, buf_bytes >> 20, call);
        return call;
    }
    const unsigned long long budget = (unsigned long long) avail_kib * 1024ull / 2;
    const long long fit = (long long) (budget / buf_bytes) - 1;   // ahead + 1 buffers at the peak
    if (fit < 1) {
        std::fprintf(stderr, "gguf: FNX_STAGER_AHEAD=%lld ignored: %.2f GiB available, one group buffer is %.2f GiB, "
                             "so there is room for none; reading %d group(s) ahead as usual\n", want,
                             (double) avail_kib * 1024.0 / (1ULL << 30), (double) buf_bytes / (1ULL << 30), call);
        return call;
    }
    if (n > fit) {
        std::fprintf(stderr, "gguf: FNX_STAGER_AHEAD=%lld cut to %d: %.2f GiB available and half of it is the budget "
                             "for group buffers of %.2f GiB (%d in flight + 1)\n", want, (int) fit,
                             (double) avail_kib * 1024.0 / (1ULL << 30), (double) buf_bytes / (1ULL << 30), (int) fit);
        n = (int) fit;
    }
    if (n != call)
        std::fprintf(stderr, "gguf: stager reads %d group(s) ahead instead of %d: %.2f GiB per buffer, %.2f GiB of "
                             "host buffers at the peak (half of the %.2f GiB MemAvailable)\n", n, call,
                             (double) buf_bytes / (1ULL << 30), (double) ((size_t) n + 1) * buf_bytes / (1ULL << 30),
                             (double) avail_kib * 1024.0 / (1ULL << 30));
    return n;
}
}  // namespace

void Stager::set_host_allocator(BufGet get, BufPut put) {
    g_buf_get = get;
    g_buf_put = put;
}

Stager::Stager(const Gguf& g, std::vector<Group> groups, int consumers, int ahead) : g_(g), consumers_(consumers), ahead_(ahead) {
    if (consumers < 1 || ahead < 1) throw std::runtime_error("stager: needs a consumer and a group ahead");
    t_made_ = std::chrono::steady_clock::now();   // FNX_LOAD_TRACE's phase 5 counts from here
    buf_get_ = g_buf_get;   // page-locked buffers when a caller asked for them; the free must match the get
    buf_put_ = g_buf_put;
#ifdef _WIN32
    for (int s = 0; s < g.shards(); ++s) {
        HANDLE hf = CreateFileA(g.shard_path(s).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            for (void* h : plain_handle_) CloseHandle((HANDLE) h);
            plain_handle_.clear();
            throw std::runtime_error("stager: cannot open " + g.shard_path(s));
        }
        plain_handle_.push_back((void*) hf);
    }
#else
    bool no_direct = false;
    for (int s = 0; s < g.shards(); ++s) {
        const int pf = ::open(g.shard_path(s).c_str(), O_RDONLY);
        if (pf < 0) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        plain_fd_.push_back(pf);
        // a file system without O_DIRECT (tmpfs) is read through the page cache: the same bytes, only slower
        const int df = ::open(g.shard_path(s).c_str(), O_RDONLY | O_DIRECT);
        if (df < 0 && errno != EINVAL) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        no_direct |= df < 0;
        direct_fd_.push_back(df);
    }
    if (no_direct) std::fprintf(stderr, "gguf: the model's file system refuses O_DIRECT: read through the page cache\n");
#endif
    groups_.resize(groups.size());
    for (size_t i = 0; i < groups.size(); ++i) {
        G& gr = groups_[i];
        gr.spec = std::move(groups[i]);
        gr.left = consumers;
        std::vector<const Tensor*> ts;
        for (const std::string& n : gr.spec.names) {
            const Tensor& t = g.t(n);
            if (t.shard < 0) {
                if (!t.data) throw std::runtime_error("stager: " + n + " is not in a file");
                gr.t[n] = t;   // converted at load: nothing to read
                gr.fixed.insert(n);
                continue;
            }
            ts.push_back(&t);
        }
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset; });
        for (const Tensor* t : ts) {
            const uint64_t a = t->offset / PAGE * PAGE, e = (t->offset + t->nbytes + PAGE - 1) / PAGE * PAGE;
            Span* last = gr.spans.empty() ? nullptr : &gr.spans.back();
            if (last && last->shard == t->shard && a <= last->off + last->len + MERGE_GAP) {
                last->len = std::max(last->len, e - last->off);
            } else {
                if (last) gr.bytes += last->len;
                gr.spans.push_back(Span{t->shard, a, e - a, 0});
                gr.spans.back().at = gr.bytes;
            }
        }
        if (!gr.spans.empty()) gr.bytes += gr.spans.back().len;
        // each tensor's copy, its data an offset into the buffer until the buffer is there (read_group)
        for (const Tensor* t : ts) {
            const Span* sp = nullptr;
            for (const Span& s : gr.spans)
                if (s.shard == t->shard && t->offset >= s.off && t->offset + t->nbytes <= s.off + s.len) sp = &s;
            if (!sp) throw std::runtime_error("stager: " + t->name + " fell outside its group's ranges");
            Tensor c = *t;
            c.data = (const uint8_t*) (uintptr_t) (sp->at + (t->offset - sp->off));
            gr.t[t->name] = c;
        }
        buf_bytes_ = std::max(buf_bytes_, gr.bytes);
    }
    ahead_ = stager_ahead(ahead_, buf_bytes_);   // FNX_STAGER_AHEAD, capped by what the machine has (see above)
    reader_ = std::thread([this] { run(); });
}

Stager::~Stager() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = "stager: closed";
    }
    cv_.notify_all();
    reader_.join();
#ifdef _WIN32
    for (G& gr : groups_) if (gr.buf) _aligned_free(gr.buf);
    for (uint8_t* b : free_) if (b) _aligned_free(b);
    for (void* h : plain_handle_) CloseHandle((HANDLE) h);
#else
    for (G& gr : groups_) {
        if (buf_put_) buf_put_(gr.buf);
        else std::free(gr.buf);
    }
    for (uint8_t* b : free_) {
        if (buf_put_) buf_put_(b);
        else std::free(b);
    }
    for (int fd : plain_fd_) ::close(fd);
    for (int fd : direct_fd_)
        if (fd >= 0) ::close(fd);
#endif
}

void Stager::run() {
    for (G& gr : groups_) {
        uint8_t* buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return held_ < ahead_ || !error_.empty(); });
            if (!error_.empty()) return;
            ++held_;
            if (!free_.empty()) buf = free_.back(), free_.pop_back();
        }
        try {
            if (!buf) {
#ifdef _WIN32
                void* p = _aligned_malloc(std::max(buf_bytes_, PAGE), PAGE);
                if (!p)
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#else
                void* p = nullptr;
                bool locked = false;
                if (buf_get_) p = buf_get_(std::max(buf_bytes_, PAGE), locked);   // may hand back page-locked memory
                else if (posix_memalign(&p, PAGE, std::max(buf_bytes_, PAGE))) p = nullptr;
                if (!p)
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
                {
                    std::lock_guard<std::mutex> lk2(mu_);   // pinned() reads these two counters
                    ++bufs_;
                    if (locked) ++locked_bufs_;
                }
#endif
                buf = (uint8_t*) p;
            }
            gr.buf = buf;
            read_group(gr);
        } catch (const std::exception& e) {
            abort(e.what());
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gr.ready = true;
            if (trace::on() && !first_line_) {   // phase 5: the place chain's first bytes (once, for the first group)
                first_line_ = true;
                trace::phase(5, trace::ms_since(t_made_), "group %d of %zu, %.0f MiB into a %s buffer (every buffer is %zu MiB), "
                             "%d group(s) held, the reads so far %.0f MiB from the page cache and %.0f MiB from the disk",
                             (int) (&gr - groups_.data()), groups_.size(), (double) gr.bytes / (1ull << 20),
                             locked_bufs_ == bufs_ && bufs_ ? "page-locked" : "plain", buf_bytes_ >> 20, held_,
                             cache_bytes_.load() >> 20, disk_bytes_.load() >> 20);
            }
        }
        cv_.notify_all();
    }
}

// the group's ranges in PIECE-sized pieces, READERS threads taking the next piece: one wholly in the page cache read
// through it (no disk), any other past it, so a cold model does not also fill the page cache (the loader keeps its
// own copies; Q8_0's file and copies together do not fit in RAM)
void Stager::read_group(G& gr) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Piece { const Span* s; uint64_t k; };
    std::vector<Piece> pieces;
    for (const Span& s : gr.spans)
        for (uint64_t k = 0; k < s.len; k += PIECE) pieces.push_back(Piece{&s, k});
    std::atomic<size_t> next{0};
    std::vector<std::string> errs(READERS);
    std::vector<std::thread> th;
    for (int r = 0; r < READERS; ++r)
        th.emplace_back([&, r] {
#ifndef _WIN32
            std::vector<unsigned char> inc(PIECE / PAGE);
#endif
            try {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Span& s = *pieces[i].s;
                    const uint64_t fo = s.off + pieces[i].k, n = std::min(PIECE, s.len - pieces[i].k);
                    const uint64_t file = g_.shard_size(s.shard), valid = std::min(n, file - fo);   // the span's last page may pass the end
                    uint8_t* dst = gr.buf + s.at + pieces[i].k;
#ifdef _WIN32
                    HANDLE hf = (HANDLE) plain_handle_[(size_t) s.shard];
                    uint64_t got = 0;
                    while (got < valid) {
                        OVERLAPPED ov{};
                        const uint64_t pos = fo + got;
                        ov.Offset = (DWORD) (pos & 0xffffffffull);
                        ov.OffsetHigh = (DWORD) (pos >> 32);
                        const DWORD want = (DWORD) std::min<uint64_t>(valid - got, 16ull << 20);
                        DWORD rd = 0;
                        if (!ReadFile(hf, dst + got, want, &rd, &ov) || rd == 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(pos));
                        got += rd;
                    }
                    disk_bytes_ += valid;
#else
                    if (mincore((void*) (g_.shard_base(s.shard) + fo), valid, inc.data()) != 0)
                        throw std::runtime_error(std::string("stager: mincore: ") + std::strerror(errno));
                    bool cached = gr.spec.cached;
                    if (!cached) {
                        cached = true;
                        for (uint64_t p = 0; p < (valid + PAGE - 1) / PAGE; ++p) cached &= inc[p] & 1;
                    }
                    const int fd = cached || direct_fd_[(size_t) s.shard] < 0 ? plain_fd_[(size_t) s.shard] : direct_fd_[(size_t) s.shard];
                    uint64_t got = 0;
                    while (got < valid) {
                        // O_DIRECT reads whole pages: the last piece of a file asks past its end and gets what is there
                        const ssize_t k = ::pread(fd, dst + got, (size_t) (n - got), (off_t) (fo + got));
                        if (k < 0 && errno == EINTR) continue;
                        if (k <= 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(fo + got) + ": " +
                                                     (k < 0 ? std::strerror(errno) : "end of file"));
                        got += (uint64_t) k;
                    }
                    (cached ? cache_bytes_ : disk_bytes_) += valid;
#endif
                }
            } catch (const std::exception& e) {
                errs[(size_t) r] = e.what();
                next = pieces.size();
            }
        });
    for (auto& t : th) t.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    for (auto& [name, t] : gr.t)
        if (!gr.fixed.count(name)) t.data = gr.buf + (uintptr_t) t.data;
    read_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const Tensor& Stager::t(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    const auto it = gr.t.find(name);
    if (it == gr.t.end()) throw std::runtime_error("stager: " + name + " is not in group " + std::to_string(group));
    return it->second;
}

void Stager::done(int group) {
    G& gr = groups_.at((size_t) group);
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
        if (!error_.empty()) return;   // ending anyway: the buffers are freed by the destructor
        if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " given back twice");
        if (--gr.left) return;
        free_.push_back(gr.buf);
        gr.buf = nullptr;
        --held_;
    }
    cv_.notify_all();
}

bool Stager::pinned() {
    std::lock_guard<std::mutex> lk(mu_);
    return bufs_ != 0 && locked_bufs_ == bufs_;   // every buffer got so far is page-locked
}

bool Stager::locked_data(int group, const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    if (bufs_ == 0 || locked_bufs_ != bufs_) return false;
    const G& gr = groups_.at((size_t) group);
    return gr.fixed.count(name) == 0;   // a tensor the loader converted: its bytes are a malloc'd copy, not the buffer's
}

void Stager::abort(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why;
    }
    cv_.notify_all();
}

}  // namespace fnx
