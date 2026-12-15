// probes/q20c/place_equiv.cpp - the CPU half of the Q20c proof: the loader's place chain (branch exp-load) writes the
// same weight bytes to the same addresses as the loader at the baseline commit 8d7fa413c (split-depth, the branch
// prod runs). Host-only: no CUDA, no card is ever opened.
//
// What it links: the engine's real gguf.cpp (the real Gguf, the real convert_small_tensors, the model file's real
// tensor bytes) and the real engine/src/split/src/load_pipe.hpp - the geometry, the gathers, the expert slot walk and
// the Q8_0 split that model.cpp now calls. Against those it runs the baseline's code, typed out verbatim below with
// its baseline file:line, and compares byte for byte what the two produce. The engine and this probe sharing
// load_pipe.hpp is what makes the comparison say something about the engine.
//
//   ./q20c <first-shard.gguf> --mode q8 [--limit N]     the dense path: gather identity, and the Q8_0 split that
//                                                       used to happen after a bus round trip
//   ./q20c <first-shard.gguf> --mode plan [--tries N]   the expert slot walk: run twice (determinism) and against
//                                                       the baseline's inline walk
//   ./q20c <first-shard.gguf> --mode experts [--layers 0,1,2,13,47] [--card 0] [--ncard n]
//                    [--patterns all,none,sparse,rand]   one layer's routed experts: the whole destination memory
//                                                       (the VRAM pool's bytes and the host swap block's bytes) built
//                                                       by each path, compared
//   ./q20c <first-shard.gguf> --mode pin [--layers 0,1,8,13] [--card 0] [--ncard n]
//                    the Stager's page-locked group buffers: the file's own bytes in them, and which layers the loader
//                    is allowed to place straight from them (no CUDA here, so the lock is mlock instead of
//                    cudaHostRegister; the Stager's hook and answers are the engine's)
//   ./q20c <first-shard.gguf> --mode routerbf
//                    every layer's bf16 router rows, built by conv::router_bf16_cat - the same call model.cpp's loader
//                    hands to a card - counted and hashed. Run it on the ordinary GGUF and on the canonical one: the
//                    digests have to be equal, or the two files drive the router through different kernels. Pass the
//                    other file's digest as --expect <hex> and the mode says EQUAL / MISMATCH and exits non-zero.
//
// The card is represented by a byte buffer pre-filled with a pattern: a cudaMemcpy of bytes and a memcpy of the same
// bytes leave the same bytes, and a hole the loader does not touch shows up as a difference. Nothing here measures
// speed, and nothing here touches a GPU.

#include "gguf.hpp"
#include "load_pipe.hpp"
#include "tensor_convert.hpp"   // conv::router_bf16_cat: a router's bf16 rows, as model.cpp builds them

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/resource.h>
#endif

using namespace fnx;

// ------------------------------------------------------------------ helpers
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static bool cmp_buf(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t& at) {
    at = 0;
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            at = i;
            return false;
        }
    return true;
}

// the model's FF slice of card c: engine/src/split/src/card_split.hpp:25-26, FF from the file
static int ff_lo(int n, int c, int F) { return 32 * (c * (F / 32 / n) + (c < F / 32 % n ? c : F / 32 % n)); }
static int ff_hi(int n, int c, int F) { return ff_lo(n, c + 1, F); }

// where an expert's bytes ended up: >= 0 is an offset in the VRAM pool, < 0 an offset in the layer's host swap block
static long long tag_swap(size_t at) { return -((long long) at) - 1; }

// ------------------------------------------------------------------ the baseline, verbatim
// The pieces of the baseline's place chain this change moves, copied from
//   git show 8d7fa413c:engine/src/split/src/model.cpp
// with the baseline line numbers below. The only edits are those needed to run them here without CUDA and without the
// Up/CardW plumbing: cudaMemcpy becomes memcpy of the same bytes, and the sizes the code computes are returned.

// model.cpp:458-462 - Up::row_of
static const uint8_t* base_row_of(const Tensor& t, int r, size_t row_bytes) {
    if (r < 0 || r >= t.nrows())
        throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
    return t.data + (size_t) r * row_bytes;
}

// model.cpp:554-564 - Up::rows
static std::vector<uint8_t> base_rows(const Tensor& t, const std::vector<int>& rows) {
    const size_t row_bytes = t.row_bytes();
    std::vector<uint8_t> h(rows.size() * row_bytes);
    for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&h[i * row_bytes], base_row_of(t, rows[i], row_bytes), row_bytes);
    return h;
}

// model.cpp:627-644 - Up::cols
static std::vector<uint8_t> base_cols(const Tensor& t, const std::vector<int>& blocks) {
    const TypeInfo ti = type_info(t.type);   // block32()'s check
    const size_t row_bytes = blocks.size() * ti.bytes, src_row = t.row_bytes();
    std::vector<uint8_t> h((size_t) t.ne[1] * row_bytes);
    for (int r = 0; r < t.ne[1]; ++r)
        for (size_t b = 0; b < blocks.size(); ++b)
            std::memcpy(&h[(size_t) r * row_bytes + b * ti.bytes], t.data + (size_t) r * src_row + (size_t) blocks[b] * ti.bytes, ti.bytes);
    return h;
}

// model.cpp:497-516 - Up::dense, the split of the bytes that came back down from the card
static void base_dense_split(const uint8_t* h, size_t bytes, std::vector<int8_t>& q, std::vector<uint16_t>& d) {
    const size_t nblk = bytes / 34;
    q.resize(nblk * 32);
    d.resize(nblk);
    for (size_t b = 0; b < nblk; ++b) {
        std::memcpy(&d[b], &h[b * 34], 2);
        std::memcpy(&q[b * 32], &h[b * 34 + 2], 32);
    }
}

// model.cpp:666-686 - Up::expert_rows2's gather into the host temp
static void base_expert_gu(const Tensor& t1, const Tensor& t2, int r0, int r1, std::vector<uint8_t>& tmp, size_t stride) {
    const size_t row_bytes = t1.row_bytes();
    const size_t half = (size_t) (r1 - r0) * row_bytes, src_mat = (size_t) t1.ne[1] * row_bytes;
    tmp.resize((size_t) t1.ne[2] * stride);
    for (int64_t e = 0; e < t1.ne[2]; ++e) {
        std::memcpy(&tmp[e * stride], t1.data + e * src_mat + (size_t) r0 * row_bytes, half);
        std::memcpy(&tmp[e * stride + half], t2.data + e * src_mat + (size_t) r0 * row_bytes, half);
    }
}

// model.cpp:717-737 - Up::expert_cols's gather into the host temp
static void base_expert_dn(const Tensor& t, int b0, int b1, std::vector<uint8_t>& tmp, size_t stride) {
    const TypeInfo ti = type_info(t.type);
    const size_t row_bytes = (size_t) (b1 - b0) * ti.bytes, src_row = t.row_bytes(), src_mat = (size_t) t.ne[1] * src_row;
    tmp.resize((size_t) t.ne[2] * stride);
    for (int64_t e = 0; e < t.ne[2]; ++e)
        for (int r = 0; r < t.ne[1]; ++r)
            std::memcpy(&tmp[e * stride + (size_t) r * row_bytes], t.data + e * src_mat + (size_t) r * src_row + (size_t) b0 * ti.bytes,
                        row_bytes);
}

// model.cpp:999-1064 - load_card's direct branch: the slot walk, the swap block, and the per-expert copies out of the
// two VRAM temporaries. `pool` stands for the layer's VRAM pool, `swp` for its host swap block; hg/hd say where each
// expert's gate|up and down bytes landed, which is what the loader hands the ExpertCache. The loop that counted the
// slots earlier layers of the same pool took is here as its argument (load_pipe.hpp's slots_before_layer is that loop
// in the new code); everything else is the baseline's, unchanged.
static void base_place(int l, int slots_before, const std::vector<std::vector<char>>& resident, int nexp, int n_pool,
                       int swap_slots, size_t gu_stride, size_t dn_stride, size_t dn_off, size_t slot_bytes,
                       const std::vector<uint8_t>& vram_gu, const std::vector<uint8_t>& vram_dn, int experts_half,
                       std::vector<uint8_t>& pool, std::vector<uint8_t>& swp, std::vector<long long>& hg,
                       std::vector<long long>& hd) {
    int slot_in_p = slots_before;
    const int immortal_lim = n_pool > swap_slots ? (n_pool - swap_slots) : 0;
    int need_host = 0;
    int sim_slot = slot_in_p;
    for (int e = 0; e < nexp; ++e) {
        if (resident[(size_t) l][(size_t) e]) {
            if (sim_slot >= immortal_lim) ++need_host;
            ++sim_slot;
        } else {
            ++need_host;
        }
    }
    const size_t exp_b = gu_stride + dn_stride;
    swp.assign((size_t) need_host * exp_b, 0x5c);
    hg.assign((size_t) nexp, -1);
    hd.assign((size_t) nexp, -1);
    int h_idx = 0;
    for (int e = 0; e < nexp; ++e) {
        const size_t pe = experts_half ? (size_t) (e >> 1) : (size_t) e;   // FNX_EXPERTS_HALF: logical e aliases physical e>>1
        const uint8_t* src_gu = vram_gu.data() + pe * gu_stride;
        const uint8_t* src_dn = vram_dn.data() + pe * dn_stride;
        if (resident[(size_t) l][(size_t) e]) {
            size_t at = (size_t) slot_in_p * slot_bytes;
            std::memcpy(&pool[at], src_gu, gu_stride);
            std::memcpy(&pool[at + dn_off], src_dn, dn_stride);
            if (slot_in_p < immortal_lim) {
                hg[e] = (long long) at;
                hd[e] = (long long) (at + dn_off);
            } else {
                size_t dst_h = (size_t) h_idx * exp_b;
                ++h_idx;
                std::memcpy(&swp[dst_h], src_gu, gu_stride);
                std::memcpy(&swp[dst_h + gu_stride], src_dn, dn_stride);
                hg[e] = tag_swap(dst_h);
                hd[e] = tag_swap(dst_h + gu_stride);
            }
            ++slot_in_p;
        } else {
            size_t dst_h = (size_t) h_idx * exp_b;
            ++h_idx;
            std::memcpy(&swp[dst_h], src_gu, gu_stride);
            std::memcpy(&swp[dst_h + gu_stride], src_dn, dn_stride);
            hg[e] = tag_swap(dst_h);
            hd[e] = tag_swap(dst_h + gu_stride);
        }
    }
}

// ------------------------------------------------------------------ the new chain, same simulation
// model.cpp's pipe branch: SlotPlan for the addresses, load_pipe.hpp's windows for the bytes, no temp in between.
static void pipe_place(int nexp, const SlotPlan& plan, int experts_half, const GuGeo& gg, const DnGeo& gd, const Tensor& tg,
                       const Tensor& tu, const Tensor& tdn, size_t dn_off, size_t slot_bytes, std::vector<uint8_t>& pool,
                       std::vector<uint8_t>& swp, std::vector<long long>& hg, std::vector<long long>& hd) {
    const size_t exp_b = gg.stride + gd.stride;
    swp.assign((size_t) plan.need_host * exp_b, 0x5c);
    hg.assign((size_t) nexp, -1);
    hd.assign((size_t) nexp, -1);
    for (int e = 0; e < nexp; ++e) {
        const size_t pe = experts_half ? (size_t) (e >> 1) : (size_t) e;
        long long at = plan.slot[e] >= 0 ? (long long) ((size_t) plan.slot[e] * slot_bytes) : -1;
        if (at >= 0) {
            std::memcpy(&pool[(size_t) at], gu_window_a(gg, tg, pe), gg.half);
            std::memcpy(&pool[(size_t) at + gg.half], gu_window_b(gg, tu, pe), gg.half);
            for (int r = 0; r < gd.n_out; ++r)
                std::memcpy(&pool[(size_t) at + dn_off + (size_t) r * gd.row_bytes], dn_row(gd, tdn, pe, r), gd.row_bytes);
        }
        if (plan.swap[e] >= 0) {
            size_t dst_h = (size_t) plan.swap[e] * exp_b;
            std::memcpy(&swp[dst_h], gu_window_a(gg, tg, pe), gg.half);
            std::memcpy(&swp[dst_h + gg.half], gu_window_b(gg, tu, pe), gg.half);
            for (int r = 0; r < gd.n_out; ++r)
                std::memcpy(&swp[dst_h + gg.stride + (size_t) r * gd.row_bytes], dn_row(gd, tdn, pe, r), gd.row_bytes);
            hg[e] = tag_swap(dst_h);
            hd[e] = tag_swap(dst_h + gg.stride);
        } else {
            hg[e] = at;
            hd[e] = at + (long long) dn_off;
        }
    }
}

// ------------------------------------------------------------------ mode mapdma
static const uint8_t* file_bytes(const Gguf& g, const Tensor& t);   // defined with the pin section below

// The mapdma plan is the v1 GPU plan expressed without CUDA: for each card-layer it lists every copy the loader will
// issue (gate, up, and one strided down operation), the file offset the bytes come from, the destination slot or swap
// block, and the length.  The destination bytes are applied from the Gguf mapping and compared with the existing pipe
// path.  Coverage is checked independently, so a skipped expert slot or a byte written outside the expert block fails
// even if the final byte pattern happens to be equal by accident.

struct MapOp {
    std::string name;
    int shard = -1;
    uint64_t src = 0;       // byte offset in that shard's mapping
    size_t len = 0;         // bytes in one row
    int h = 1;              // 1 for gate/up, gd.n_out for down
    uint64_t src_pitch = 0; // source row stride; len for a contiguous op
    bool host = false;      // false: VRAM pool offset, true: this layer's host swap block
    long long dst = -1;     // offset in pool, or offset in swap block
};

struct MapPlan {
    std::vector<MapOp> ops;
    std::vector<long long> hg, hd;
    size_t pool_bytes = 0;
    size_t swp_bytes = 0;
    size_t bytes_planned = 0;
};

static bool build_map_plan(const Gguf& g, int nexp, const SlotPlan& plan, int experts_half, const GuGeo& gg, const DnGeo& gd,
                           const Tensor& fg, const Tensor& fu, const Tensor& fd, size_t dn_off, size_t slot_bytes,
                           MapPlan& mp, std::string& why) {
    const size_t exp_b = gg.stride + gd.stride;
    mp.pool_bytes = (size_t) nexp * slot_bytes;
    mp.swp_bytes = (size_t) plan.need_host * exp_b;
    mp.hg.assign((size_t) nexp, -1);
    mp.hd.assign((size_t) nexp, -1);
    mp.bytes_planned = 0;

    auto add_contig = [&](const Tensor& t, const uint8_t* src, size_t len, bool host, long long dst) -> bool {
        const uint8_t* f = file_bytes(g, t);
        if (!f || len == 0 || dst < 0) {
            why = t.name + ": source or destination is outside the mapping plan";
            return false;
        }
        if (src < f || src + len > f + t.nbytes) {
            why = t.name + ": source range is outside the tensor";
            return false;
        }
        const size_t dbytes = host ? mp.swp_bytes : mp.pool_bytes;
        if ((size_t) dst + len > dbytes) {
            why = t.name + ": destination range is outside its buffer";
            return false;
        }
        mp.ops.push_back(MapOp{t.name, t.shard, (uint64_t) (src - g.shard_base(t.shard)), len, 1, len, host, dst});
        mp.bytes_planned += len;
        return true;
    };
    auto add_strided = [&](const Tensor& t, const uint8_t* src, size_t len, int h, uint64_t src_pitch, bool host, long long dst) -> bool {
        const uint8_t* f = file_bytes(g, t);
        const size_t total = len * (size_t) h;
        if (!f || h <= 0 || dst < 0) {
            why = t.name + ": strided source or destination is outside the mapping plan";
            return false;
        }
        if (src < f || src + (size_t) (h - 1) * src_pitch + len > f + t.nbytes) {
            why = t.name + ": strided source range is outside the tensor";
            return false;
        }
        const size_t dbytes = host ? mp.swp_bytes : mp.pool_bytes;
        if ((size_t) dst + total > dbytes) {
            why = t.name + ": strided destination range is outside its buffer";
            return false;
        }
        mp.ops.push_back(MapOp{t.name, t.shard, (uint64_t) (src - g.shard_base(t.shard)), len, h, src_pitch, host, dst});
        mp.bytes_planned += total;
        return true;
    };

    for (int e = 0; e < nexp; ++e) {
        const size_t pe = experts_half ? (size_t) (e >> 1) : (size_t) e;
        if (plan.slot[e] >= 0) {
            const long long at = (long long) ((size_t) plan.slot[e] * slot_bytes);
            if (!add_contig(fg, gu_window_a(gg, fg, pe), gg.half, false, at)) return false;
            if (!add_contig(fu, gu_window_b(gg, fu, pe), gg.half, false, at + (long long) gg.half)) return false;
            if (!add_strided(fd, dn_window(gd, fd, pe), gd.row_bytes, gd.n_out, gd.src_row, false,
                             at + (long long) dn_off)) return false;
        }
        if (plan.swap[e] >= 0) {
            const long long dst_h = (long long) ((size_t) plan.swap[e] * exp_b);
            if (!add_contig(fg, gu_window_a(gg, fg, pe), gg.half, true, dst_h)) return false;
            if (!add_contig(fu, gu_window_b(gg, fu, pe), gg.half, true, dst_h + (long long) gg.half)) return false;
            if (!add_strided(fd, dn_window(gd, fd, pe), gd.row_bytes, gd.n_out, gd.src_row, true,
                             dst_h + (long long) gg.stride)) return false;
            mp.hg[(size_t) e] = tag_swap((size_t) dst_h);
            mp.hd[(size_t) e] = tag_swap((size_t) (dst_h + gg.stride));
        } else if (plan.slot[e] >= 0) {
            const long long at = (long long) ((size_t) plan.slot[e] * slot_bytes);
            mp.hg[(size_t) e] = at;
            mp.hd[(size_t) e] = at + (long long) dn_off;
        }
    }
    return true;
}

static bool apply_map_plan(const Gguf& g, const MapPlan& mp, std::vector<uint8_t>& pool, std::vector<uint8_t>& swp,
                           std::vector<char>& cover, std::string& why) {
    if (pool.size() != mp.pool_bytes || swp.size() != mp.swp_bytes) {
        why = "destination buffers do not match the plan";
        return false;
    }
    cover.assign(pool.size() + swp.size(), 0);
    for (const MapOp& op : mp.ops) {
        if (op.shard < 0 || op.shard >= g.shards()) {
            why = op.name + ": bad shard " + std::to_string(op.shard);
            return false;
        }
        const uint8_t* base = g.shard_base(op.shard);
        const size_t avail = g.shard_size(op.shard);
        if (!base) {
            why = op.name + ": shard base is null";
            return false;
        }
        const size_t src_total = op.src + (size_t) (op.h - 1) * op.src_pitch + op.len;
        if (op.src > avail || src_total > avail) {
            why = op.name + ": source range is outside the shard (" + std::to_string(src_total) + " > " +
                  std::to_string(avail) + ")";
            return false;
        }
        const uint8_t* src = base + op.src;
        uint8_t* dst = op.host ? swp.data() + (size_t) op.dst : pool.data() + (size_t) op.dst;
        const size_t dbytes = op.host ? mp.swp_bytes : mp.pool_bytes;
        if ((size_t) op.dst > dbytes || (size_t) op.dst + op.len * (size_t) op.h > dbytes) {
            why = op.name + ": destination range is outside the buffer";
            return false;
        }
        const size_t cover_off = op.host ? pool.size() + (size_t) op.dst : (size_t) op.dst;
        if (cover_off + op.len * (size_t) op.h > cover.size()) {
            why = op.name + ": coverage range is outside the coverage map";
            return false;
        }
        std::fill(cover.begin() + cover_off, cover.begin() + cover_off + op.len * (size_t) op.h, (char) 1);
        if (op.h == 1) {
            std::memcpy(dst, src, op.len);
        } else {
            for (int r = 0; r < op.h; ++r)
                std::memcpy(dst + (size_t) r * op.len, src + (size_t) r * op.src_pitch, op.len);
        }
    }
    return true;
}

static int mode_mapdma(const Gguf& g, const std::vector<int>& layers, const std::vector<int>& cards, int ncard,
                       int experts_half, const std::vector<std::string>& patterns) {
    int cases = 0, bytes_same = 0, slot_same = 0, coverage_same = 0, fails = 0;
    for (const int l : layers) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const Tensor& tg = g.t(b + "ffn_gate_exps.weight");
        const Tensor& tu = g.t(b + "ffn_up_exps.weight");
        const Tensor& tdn = g.t(b + "ffn_down_exps.weight");
        const int nexp = (int) tg.ne[2];
        for (const int card : cards) {
            const int r0 = ff_lo(ncard, card, (int) tg.ne[1]), r1 = ff_hi(ncard, card, (int) tg.ne[1]);
            const GuGeo gg = gu_geo(tg, tu, r0, r1);
            const DnGeo gd = dn_geo(tdn, r0 / 32, r1 / 32);
            const size_t exp_b = gg.stride + gd.stride;
            std::vector<std::vector<char>> res((size_t) l + 1, std::vector<char>((size_t) nexp, 1));
            unsigned seed = 7777 + (unsigned) card * 13 + (unsigned) l;
            for (const std::string& pat : patterns) {
                for (int e = 0; e < nexp; ++e) {
                    const char v = pat == "all"      ? (char) 1
                                   : pat == "none"   ? (char) 0
                                   : pat == "sparse" ? (char) (e % 3 == 0)
                                                     : (char) (((seed = seed * 1103515245u + 12345u) >> 16) % 100 < 88);
                    for (size_t ll = 0; ll < res.size(); ++ll) res[ll][(size_t) e] = v;
                }
                for (const int swap_slots : {64, 0, nexp}) {
                    // The loader's mapdma path uses dn_off = gu_stride and no gap.  Gap 0 is the production shape;
                    // gap 64 is also run here because coverage is a destination property, not a source property.
                    for (const int gap : {0, 64}) {
                        const size_t dn_off = gg.stride + (size_t) gap, slot_bytes = gg.stride + gd.stride + (size_t) gap * 2;
                        const SlotPlan plan = layer_slot_plan(res, l, 0, nexp, swap_slots, nexp);

                        const Tensor* fg = file_mapped_tensor(g, tg.name);
                        const Tensor* fu = file_mapped_tensor(g, tu.name);
                        const Tensor* fd = file_mapped_tensor(g, tdn.name);
                        if (!fg || !fu || !fd) {
                            std::printf("MAPDMA layer %2d card %d pat=%-6s swap=%3d gap=%d: not a mapping case: %s%s%s "
                                        "(the loader falls back to FNX_LOAD_PIPE's gathered path for this layer)\n",
                                        l, card, pat.c_str(), swap_slots, gap,
                                        fg ? "" : "gate ", fu ? "" : "up ", fd ? "" : "down ");
                            continue;
                        }
                        ++cases;
                        MapPlan mp;
                        std::string why;
                        if (!build_map_plan(g, nexp, plan, experts_half, gg, gd, *fg, *fu, *fd, dn_off, slot_bytes, mp, why)) {
                            ++fails;
                            std::printf("MAPDMA FAIL layer=%d card=%d pat=%s swap=%d gap=%d: %s\n", l, card, pat.c_str(),
                                        swap_slots, gap, why.c_str());
                            continue;
                        }

                        std::vector<uint8_t> map_pool(mp.pool_bytes, 0xa5), map_swp(mp.swp_bytes, 0x5c), pipe_pool(mp.pool_bytes, 0xa5), pipe_swp;
                        std::vector<char> cover, exp(mp.pool_bytes + mp.swp_bytes, 0);
                        std::vector<long long> phg, phd;
                        pipe_place(nexp, plan, experts_half, gg, gd, tg, tu, tdn, dn_off, slot_bytes, pipe_pool, pipe_swp, phg, phd);
                        if (pipe_swp.size() != mp.swp_bytes) {
                            ++fails;
                            std::printf("MAPDMA FAIL layer=%d card=%d pat=%s swap=%d gap=%d: swap size pipe=%zu map=%zu\n",
                                        l, card, pat.c_str(), swap_slots, gap, pipe_swp.size(), mp.swp_bytes);
                            continue;
                        }
                        if (!apply_map_plan(g, mp, map_pool, map_swp, cover, why)) {
                            ++fails;
                            std::printf("MAPDMA FAIL layer=%d card=%d pat=%s swap=%d gap=%d: %s\n", l, card, pat.c_str(),
                                        swap_slots, gap, why.c_str());
                            continue;
                        }

                        // expected coverage: exactly the destination blocks the slot plan says exist.
                        auto mark = [&](size_t abs, size_t len) -> bool {
                            if (abs > exp.size() || abs + len > exp.size()) return false;
                            std::fill(exp.begin() + abs, exp.begin() + abs + len, (char) 1);
                            return true;
                        };
                        bool cov = true;
                        size_t expected_bytes = 0;
                        for (int e = 0; e < nexp; ++e) {
                            if (plan.slot[e] >= 0) {
                                const size_t at = (size_t) plan.slot[e] * slot_bytes;
                                cov = mark(at, gg.half) && cov;
                                cov = mark(at + gg.half, gg.half) && cov;
                                cov = mark(at + dn_off, gd.stride) && cov;
                                expected_bytes += exp_b;
                            }
                            if (plan.swap[e] >= 0) {
                                const size_t at = mp.pool_bytes + (size_t) plan.swap[e] * exp_b;
                                cov = mark(at, gg.stride) && cov;
                                cov = mark(at + gg.stride, gd.stride) && cov;
                                expected_bytes += exp_b;
                            }
                        }
                        size_t cover_count = 0;
                        for (char c : cover) cover_count += (c != 0);

                        size_t b1 = 0, b2 = 0;
                        const bool pool_eq = cmp_buf(map_pool, pipe_pool, b1), swp_eq = cmp_buf(map_swp, pipe_swp, b2);
                        if (pool_eq && swp_eq) ++bytes_same;
                        else {
                            std::printf("MAPDMA BYTE MISMATCH layer=%d card=%d pat=%s swap=%d gap=%d", l, card, pat.c_str(),
                                        swap_slots, gap);
                            if (!pool_eq && (b1 < map_pool.size() && b1 < pipe_pool.size()))
                                std::printf(" pool@%zu map=%02x pipe=%02x", b1, map_pool[b1], pipe_pool[b1]);
                            if (!swp_eq && (b2 < map_swp.size() && b2 < pipe_swp.size()))
                                std::printf(" swap@%zu map=%02x pipe=%02x", b2, map_swp[b2], pipe_swp[b2]);
                            std::printf("\n");
                            ++fails;
                        }
                        if (mp.hg == phg && mp.hd == phd) ++slot_same;
                        else {
                            std::printf("MAPDMA SLOT MISMATCH layer=%d card=%d pat=%s swap=%d gap=%d\n", l, card, pat.c_str(),
                                        swap_slots, gap);
                            ++fails;
                        }
                        if (cov && cover == exp && mp.bytes_planned == expected_bytes && cover_count == expected_bytes)
                            ++coverage_same;
                        else {
                            size_t diff = 0;
                            while (diff < cover.size() && cover[diff] == exp[diff]) ++diff;
                            std::printf("MAPDMA COVERAGE MISMATCH layer=%d card=%d pat=%s swap=%d gap=%d plan_bytes=%zu expected=%zu cover=%zu diff@%zu\n",
                                        l, card, pat.c_str(), swap_slots, gap, mp.bytes_planned, expected_bytes, cover_count, diff);
                            ++fails;
                        }
                    }
                }
            }
            std::printf("MAPDMA layer %2d card %d: ff[%d,%d) gu_stride=%zu dn_stride=%zu half=%zu src_row=%zu\n",
                        l, card, r0, r1, gg.stride, gd.stride, gg.half, gd.src_row);
        }
    }
    std::printf("MAPDMA mode: cases=%d bytes-equal=%d slot-equal=%d coverage-equal=%d\n", cases, bytes_same, slot_same, coverage_same);
    return (cases == bytes_same && cases == slot_same && cases == coverage_same && fails == 0) ? 0 : 1;
}

// ------------------------------------------------------------------ the modes
static std::vector<std::string> split_list(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(sep, i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j + 1;
    }
    return out;
}

// the dense path: the gather is the same bytes, and the Q8_0 split gives the same q and d whether it runs before the
// upload or after a round trip through the card
static int mode_q8(const Gguf& g, int limit) {
    const char* suffixes[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_qkv.weight",
                              "attn_gate.weight", "ssm_out.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                              "ffn_down_shexp.weight", "ple_key.weight", "ple_value.weight", "output.weight"};
    int tensors = 0, q8 = 0, sliced = 0, gather_same = 0, cols_same = 0, split_same = 0;
    uint64_t all_old = 1, all_new = 1;
    for (const auto& kv : g.tensors()) {
        const Tensor& t = kv.second;
        bool hit = false;
        for (const char* s : suffixes)
            if (kv.first.size() >= strlen(s) && kv.first.compare(kv.first.size() - strlen(s), strlen(s), s) == 0) hit = true;
        if (!hit) continue;
        if (limit && tensors >= limit) break;
        ++tensors;
        // every row, which is a superset of any card's row list (the cards take contiguous ranges of these)
        std::vector<int> rows((size_t) t.ne[1]);
        for (int i = 0; i < t.ne[1]; ++i) rows[(size_t) i] = i;
        size_t at = 0;
        const MatGeo mg = rows_geo(t, rows);
        std::vector<uint8_t> neu(mg.bytes), old = base_rows(t, rows);
        gather_rows(neu.data(), t, mg, rows);
        if (cmp_buf(neu, old, at)) ++gather_same;
        else std::printf("MISMATCH gather %s at %zu\n", kv.first.c_str(), at);
        // and the column slice, whole blocks: the cards differ only in which blocks they list
        if (type_info(t.type).block == 32) {
            ++sliced;
            std::vector<int> blocks((size_t) (t.ne[0] / 32));
            for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = (int) i;
            size_t bb = 0;
            const MatGeo cg = cols_geo(t, blocks, bb);
            std::vector<uint8_t> cn(cg.bytes), cob = base_cols(t, blocks);
            gather_cols(cn.data(), t, blocks, cg, bb);
            if (cmp_buf(cn, cob, at)) ++cols_same;
            else std::printf("MISMATCH cols %s at %zu\n", kv.first.c_str(), at);
        }
        if (t.type != T_Q8_0) continue;
        ++q8;
        // OLD: up to the card and back down (a byte-for-byte round trip), then the split; NEW: the split first
        const std::vector<uint8_t> device = neu;
        std::vector<int8_t> qo, qn;
        std::vector<uint16_t> so, sn;
        base_dense_split(device.data(), device.size(), qo, so);
        q8_split_host(neu.data(), neu.size(), qn, sn);
        const bool eq = cmp_buf(std::vector<uint8_t>((const uint8_t*) qo.data(), (const uint8_t*) qo.data() + qo.size()),
                                std::vector<uint8_t>((const uint8_t*) qn.data(), (const uint8_t*) qn.data() + qn.size()), at) &&
                        cmp_buf(std::vector<uint8_t>((const uint8_t*) so.data(), (const uint8_t*) so.data() + so.size()),
                                std::vector<uint8_t>((const uint8_t*) sn.data(), (const uint8_t*) sn.data() + sn.size()), at);
        if (eq) ++split_same;
        else std::printf("MISMATCH split %s at %zu\n", kv.first.c_str(), at);
        all_old = fnv(qo.data(), qo.size() * sizeof(int8_t), fnv(so.data(), so.size() * sizeof(uint16_t), all_old));
        all_new = fnv(qn.data(), qn.size() * sizeof(int8_t), fnv(sn.data(), sn.size() * sizeof(uint16_t), all_new));
    }
    std::printf("Q8 mode: tensors=%d sliced=%d q8_0=%d gather_equal=%d cols_equal=%d split_equal=%d  digest old=%016llx new=%016llx\n",
                tensors, sliced, q8, gather_same, cols_same, split_same, (unsigned long long) all_old, (unsigned long long) all_new);
    return (gather_same == tensors && cols_same == sliced && split_same == q8 && all_old == all_new) ? 0 : 1;
}

// the slot walk: run twice (a plan that changes between two runs would move bytes between two loads), and against the
// baseline's inline walk
static int mode_plan(int tries, int nl, int nexp) {
    std::vector<std::vector<char>> resident((size_t) nl, std::vector<char>((size_t) nexp, 1));
    std::vector<int> pool_of((size_t) nl, 0);
    int cases = 0, same_runs = 0, same_base = 0;
    unsigned seed = 12345;
    for (int k = 0; k < tries; ++k) {
        for (int l = 0; l < nl; ++l)
            for (int e = 0; e < nexp; ++e)
                resident[(size_t) l][(size_t) e] =
                    (char) (k == 0 ? 1 : ((seed = seed * 1103515245u + 12345u) >> 16) % 100 < (k == 1 ? 100 : k == 2 ? 40 : 5));
        for (int l = 0; l < nl; ++l) pool_of[(size_t) l] = l % 4;
        const int l = nl - 1;
        for (int pool = 0; pool < 4; ++pool) {
            const int n_pool = slots_before_layer(resident, pool_of.data(), nl, pool, nexp);
            for (const int swap_slots : {64, 0, n_pool}) {
                const int before = slots_before_layer(resident, pool_of.data(), l, pool, nexp);
                const SlotPlan a = layer_slot_plan(resident, l, before, n_pool, swap_slots, nexp);
                const SlotPlan b = layer_slot_plan(resident, l, before, n_pool, swap_slots, nexp);
                ++cases;
                if (a.slot == b.slot && a.swap == b.swap && a.need_host == b.need_host) ++same_runs;
                else std::printf("MISMATCH plan runs try=%d pool=%d swap_slots=%d\n", k, pool, swap_slots);
                // the baseline's walk, verbatim
                std::vector<int> bslot((size_t) nexp, -1), bswap((size_t) nexp, -1);
                int slot_in_p = before;
                const int immortal_lim = n_pool > swap_slots ? (n_pool - swap_slots) : 0;
                int need_host = 0, sim_slot = slot_in_p;
                for (int e = 0; e < nexp; ++e) {
                    if (resident[(size_t) l][(size_t) e]) {
                        if (sim_slot >= immortal_lim) ++need_host;
                        ++sim_slot;
                    } else
                        ++need_host;
                }
                int h_idx = 0;
                for (int e = 0; e < nexp; ++e) {
                    if (resident[(size_t) l][(size_t) e]) {
                        bslot[e] = slot_in_p;
                        if (slot_in_p >= immortal_lim) bswap[e] = h_idx++;
                        ++slot_in_p;
                    } else
                        bswap[e] = h_idx++;
                }
                if (a.slot == bslot && a.swap == bswap && a.need_host == need_host) ++same_base;
                else std::printf("MISMATCH plan baseline try=%d pool=%d swap_slots=%d\n", k, pool, swap_slots);
            }
        }
    }
    std::printf("PLAN mode: cases=%d run-twice-equal=%d baseline-equal=%d\n", cases, same_runs, same_base);
    return (same_runs == cases && same_base == cases) ? 0 : 1;
}

// one layer's routed experts, end to end: the gather+upload+device copies of the baseline against the pipe's direct
// windows, with the pool and the swap block compared byte for byte afterwards
static int mode_experts(const Gguf& g, const std::vector<int>& layers, int card, int ncard, int experts_half,
                        const std::vector<std::string>& patterns) {
    int cases = 0, ok = 0;
    for (const int l : layers) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const Tensor& tg = g.t(b + "ffn_gate_exps.weight");
        const Tensor& tu = g.t(b + "ffn_up_exps.weight");
        const Tensor& tdn = g.t(b + "ffn_down_exps.weight");
        const int nexp = (int) tg.ne[2];
        const int r0 = ff_lo(ncard, card, (int) tg.ne[1]), r1 = ff_hi(ncard, card, (int) tg.ne[1]);
        const GuGeo gg = gu_geo(tg, tu, r0, r1);
        const DnGeo gd = dn_geo(tdn, r0 / 32, r1 / 32);
        std::vector<std::vector<char>> res((size_t) l + 1, std::vector<char>((size_t) nexp, 1));
        unsigned seed = 999;
        for (const std::string& pat : patterns) {
            for (int e = 0; e < nexp; ++e) {
                const char v = pat == "all"        ? (char) 1
                               : pat == "none"     ? (char) 0
                               : pat == "sparse"   ? (char) (e % 3 == 0)
                                                   : (char) (((seed = seed * 1103515245u + 12345u) >> 16) % 100 < 88);
                for (size_t ll = 0; ll < res.size(); ++ll) res[ll][(size_t) e] = v;
            }
            for (const int swap_slots : {64, 0, nexp}) {
                for (const int gap : {0, 64}) {   // a pool slot with hole bytes before the down bytes and after them
                    const size_t dn_off = gg.stride + (size_t) gap, slot_bytes = gg.stride + gd.stride + (size_t) gap * 2;
                    ++cases;
                    const SlotPlan plan = layer_slot_plan(res, l, 0, nexp, swap_slots, nexp);
                    // the new chain
                    std::vector<uint8_t> pool((size_t) nexp * slot_bytes, 0xa5), swp;
                    std::vector<long long> nhg, nhd;
                    pipe_place(nexp, plan, experts_half, gg, gd, tg, tu, tdn, dn_off, slot_bytes, pool, swp, nhg, nhd);
                    // the baseline chain: gather into host temps, upload them (a copy), then the per-expert device copies
                    std::vector<uint8_t> tmp_gu, tmp_dn, bpool = pool, bswp;
                    std::vector<long long> ohg, ohd;
                    base_expert_gu(tg, tu, r0, r1, tmp_gu, gg.stride);
                    base_expert_dn(tdn, r0 / 32, r1 / 32, tmp_dn, gd.stride);
                    base_place(l, 0, res, nexp, nexp, swap_slots, gg.stride, gd.stride, dn_off, slot_bytes, tmp_gu, tmp_dn, experts_half,
                               bpool, bswp, ohg, ohd);
                    size_t at = 0, at2 = 0;
                    const bool pool_eq = cmp_buf(pool, bpool, at), swap_eq = cmp_buf(swp, bswp, at2);
                    const bool hg_eq = fnv(nhg.data(), nhg.size() * sizeof(long long)) == fnv(ohg.data(), ohg.size() * sizeof(long long));
                    const bool hd_eq = fnv(nhd.data(), nhd.size() * sizeof(long long)) == fnv(ohd.data(), ohd.size() * sizeof(long long));
                    if (pool_eq && swap_eq && hg_eq && hd_eq) ++ok;
                    else
                        std::printf("MISMATCH layer=%d pat=%s swap_slots=%d gap=%d pool@%zu swap@%zu hg=%d hd=%d\n", l, pat.c_str(),
                                    swap_slots, gap, at, at2, (int) hg_eq, (int) hd_eq);
                }
            }
        }
        std::printf("layer %2d: nexp=%d ff[%d,%d) gu_stride=%zu dn_stride=%zu half=%zu src_row=%zu src_mat=%zu type=%u\n", l, nexp, r0,
                    r1, gg.stride, gd.stride, gg.half, gd.src_row, gd.src_mat, tg.type);
    }
    std::printf("EXPERTS mode: cases=%d byte-identical=%d\n", cases, ok);
    return ok == cases ? 0 : 1;
}

// ------------------------------------------------------------------ mode pin
// Every other mode reads a tensor through the Gguf's mapping. The loader reads it through the Stager: one buffer per
// layer, and with FNX_LOAD_PIPE that buffer comes from a process-wide getter (page-locked with cudaHostRegister in the
// engine; mlock'd here, where there is no card to register it with). This mode installs that same hook and asks the two
// questions the loader asks before it lets one expert's bytes go by DMA:
//   1. are those bytes really the group buffer's, and are they the file's own bytes at the descriptor's offset? The
//      buffer's address range is known because this probe handed it out; the file bytes are the reference.
//   2. does locked_data() answer true exactly for the expert tensors that were not converted on the way in?
// Then it runs one expert's windows twice over - once on the Stager's tensor, once on the file's descriptor - which is
// what the engine's DMA does: same functions, two independent sources of the bytes.
// The direct-layer count it prints, times the cards, is what "fnx: FNX_LOAD_PIPE on:" has to say in a load.
namespace {
std::mutex pin_mu;
std::map<void*, size_t> pin_size;
std::set<void*> pin_locked;
size_t pin_bytes = 0, pin_locked_bytes = 0, pin_gets = 0;

void* pin_get(size_t bytes, bool& locked) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
#ifdef _WIN32
    locked = VirtualLock(p, bytes) != 0;
#else
    locked = ::mlock(p, bytes) == 0;
#endif
    std::lock_guard<std::mutex> lk(pin_mu);
    ++pin_gets;
    pin_size[p] = bytes;
    pin_bytes += bytes;
    if (locked) {
        pin_locked.insert(p);
        pin_locked_bytes += bytes;
    }
    return p;
}

void pin_put(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(pin_mu);
    auto it = pin_size.find(p);
    const size_t bytes = it == pin_size.end() ? 0 : it->second;
    if (pin_locked.erase(p)) {
#ifdef _WIN32
        VirtualUnlock(p, bytes);
#else
        ::munlock(p, bytes);
#endif
    }
    pin_size.erase(p);
    std::free(p);
}

// is this address inside a buffer the hook gave out?
bool in_a_buffer(const void* p) {
    std::lock_guard<std::mutex> lk(pin_mu);
    for (const auto& kv : pin_size)
        if ((const uint8_t*) p >= (const uint8_t*) kv.first && (const uint8_t*) p < (const uint8_t*) kv.first + kv.second)
            return true;
    return false;
}
}  // namespace

// the engine's groups for load_card (model.cpp:274-294, the Flash-Next branch), NL counted from the file's names
static std::vector<Stager::Group> probe_groups(const Gguf& g, int nl) {
    std::vector<Stager::Group> gs((size_t) nl + 1);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < nl) gs[(size_t) l].names.push_back(kv.first);
    }
    gs[(size_t) nl].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};
    gs[(size_t) nl].cached = true;
    return gs;
}

// the file's own bytes behind a descriptor, or null when the Gguf already replaced them (a converted tensor)
static const uint8_t* file_bytes(const Gguf& g, const Tensor& t) {
    if (t.shard < 0 || t.data == nullptr) return nullptr;
    const Tensor& d = g.tensors().at(t.name);
    if (d.data != g.shard_base(d.shard) + d.offset) return nullptr;
    return g.shard_base(d.shard) + d.offset;
}

static int mode_pin(const Gguf& g, int card, int ncard, const std::vector<int>& window_layers) {
    int nl = 0;
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l + 1 > nl) nl = l + 1;
    }
    Stager::set_host_allocator(pin_get, pin_put);   // the same hook the engine installs when FNX_LOAD_PIPE is on
    Stager st(g, probe_groups(g, nl), 1, 3);   // one consumer, three groups ahead: the loader's walk, a card at a time
    int direct = 0, copied = 0, samples = 0, same = 0, win_cases = 0, win_same = 0, fails = 0;
    for (int l = 0; l < nl; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const Tensor& tg = st.t(l, p + "ffn_gate_exps.weight");
        const Tensor& tu = st.t(l, p + "ffn_up_exps.weight");
        const Tensor& tdn = st.t(l, p + "ffn_down_exps.weight");
        const bool lg = st.locked_data(l, tg.name), lu = st.locked_data(l, tu.name), ld = st.locked_data(l, tdn.name);
        const bool all_locked = st.pinned();
        // 1: bytes in the buffer, and the file's bytes under them
        for (const Tensor* t : {&tg, &tu, &tdn}) {
            const bool in_buf = in_a_buffer(t->data);
            const bool answer = t == &tg ? lg : t == &tu ? lu : ld;
            if (!in_buf) ++copied;
            if (answer != (in_buf && all_locked)) {
                ++fails;
                std::printf("MISMATCH locked_data %s: buffer=%d pinned=%d answer=%d\n", t->name.c_str(), (int) in_buf, (int) all_locked,
                            (int) answer);
            }
            const uint8_t* file = file_bytes(g, *t);
            if (!in_buf || !file || t->nbytes != g.tensors().at(t->name).nbytes) continue;   // its bytes are not the file's
            for (int k = 0; k < 8; ++k) {   // 1 MiB of each eighth of it: an offset mistake shows up here
                const size_t at = t->nbytes / 8 * (size_t) k;
                const size_t len = std::min<size_t>(1 << 20, t->nbytes - at);
                ++samples;
                if (std::memcmp(t->data + at, file + at, len) == 0) ++same;
                else {
                    ++fails;
                    std::printf("MISMATCH buffer vs file %s at +%zu\n", t->name.c_str(), at);
                }
            }
        }
        // 2: one expert's windows, from the Stager's tensor and from the file's descriptor
        const bool want = std::find(window_layers.begin(), window_layers.end(), l) != window_layers.end();
        if (lg && lu && ld) ++direct;
        if (want) {
            const Tensor& dg = g.tensors().at(tg.name), &du = g.tensors().at(tu.name), &dd = g.tensors().at(tdn.name);
            const int r0 = ff_lo(ncard, card, (int) tg.ne[1]), r1 = ff_hi(ncard, card, (int) tg.ne[1]);
            const GuGeo gg = gu_geo(tg, tu, r0, r1);
            const DnGeo gd = dn_geo(tdn, r0 / 32, r1 / 32);
            if (dg.data == file_bytes(g, dg) && du.data == file_bytes(g, du) && dd.data == file_bytes(g, dd)) {
                for (const long long pe : {0ll, 7ll, 255ll, (long long) tg.ne[2] - 1}) {
                    ++win_cases;
                    bool eq = std::memcmp(gu_window_a(gg, tg, (size_t) pe), gu_window_a(gg, dg, (size_t) pe), gg.half) == 0 &&
                              std::memcmp(gu_window_b(gg, tu, (size_t) pe), gu_window_b(gg, du, (size_t) pe), gg.half) == 0;
                    for (int r = 0; r < gd.n_out && eq; ++r)
                        eq = eq && std::memcmp(dn_row(gd, tdn, (size_t) pe, r), dn_row(gd, dd, (size_t) pe, r), gd.row_bytes) == 0;
                    if (eq) ++win_same;
                    else {
                        ++fails;
                        std::printf("MISMATCH windows layer=%d expert=%lld\n", l, pe);
                    }
                }
            }
        }
        std::printf("pin %2d: gate%s up%s down%s %s\n", l, lg ? " buffered+locked" : " not-locked",
                    lu ? " buffered+locked" : " not-locked", ld ? " buffered+locked" : " not-locked",
                    (lg && lu && ld) ? "direct" : "gather");
        st.done(l);
    }
    std::printf("PIN mode: layers=%d buffers=%zu (%.1f GiB, %.1f GiB page-locked) pinned=%d direct_layers=%d copied_tensors=%d "
                "buffer_vs_file=%d/%d windows=%d/%d fails=%d\n",
                nl, pin_gets, pin_bytes / 1e9, pin_locked_bytes / 1e9, (int) st.pinned(), direct, copied, same, samples,
                win_same, win_cases, fails);
    std::printf("PIN mode: a %d-card load must print \"fnx: FNX_LOAD_PIPE on: %d of %d card-layers ...\"\n", ncard, direct * ncard,
                nl * ncard);
    return fails == 0 ? 0 : 1;
}

// ------------------------------------------------------------------ routerbf: the router rows a card is given
// Every card's LayerW::router_bf: k_router_route reads it (FNX_RR_BF16) and the prefill turns it into its f16 router
// matrix. Those rows must be the same bytes whatever the file calls its router: the ordinary IQ3_S GGUF stores them
// BF16 (the loader copies the file's rows into bf_backups_ when it converts the tensor to F32), the canonical GGUF
// stores them F32 and has no such copy. The rows here come from conv::router_bf16_cat, the very function the engine's
// loader calls, in layer order 0..NL-1, the gate's rows then the shared expert's row - so two runs over the two files
// are comparable and equal digests mean the cards would be handed identical bytes either way.
//
// It also hashes the rows built from the values with the backup lookup switched off (conv::router_bf16_cat_values):
// for the BF16 file that pins the file's own codes against the codes fnx::f32_to_bf16 gets back out of the F32 tensor
// the loader made, which is the step that makes the canonical file's rows equal to the ordinary file's at all.
static const char* engine_type(uint32_t t) {
    switch (t) {
        case T_F32: return "F32";
        case T_F16: return "F16";
        case T_BF16: return "BF16";
        case T_Q8_0: return "Q8_0";
        case T_Q8_1: return "Q8_1";
        case T_Q4_0: return "Q4_0";
        case T_Q2_0: return "Q2_0";
        default: return "other";
    }
}

static int mode_routerbf(const Gguf& g, const std::string& expect) {
    int nl = 0;
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l + 1 > nl) nl = l + 1;
    }
    uint64_t h = 1469598103934665603ull, hv = 1469598103934665603ull;
    std::vector<uint16_t> rows, built;
    int nlay = 0, nten = 0, from_backup = 0, from_values = 0, fails = 0;
    size_t bytes = 0, not_bf16_exact = 0, values_seen = 0;
    std::map<uint32_t, int> stored;
    for (int l = 0; l < nl; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const Tensor* gi = g.find(p + "ffn_gate_inp.weight");
        const Tensor* gs = g.find(p + "ffn_gate_inp_shexp.weight");
        if (!gi || !gs) continue;   // a layer without a router: not this model
        conv::router_bf16_cat(*gi, *gs, g, rows);         // exactly the bytes a card's router_bf holds
        conv::router_bf16_cat_values(*gi, *gs, built);    // the same rows, every code from the values
        if (rows.size() != built.size()) {
            ++fails;
            std::printf("MISMATCH routerbf layer=%d: %zu rows against %zu built\n", l, rows.size(), built.size());
        } else if (std::memcmp(rows.data(), built.data(), rows.size() * 2) != 0) {
            ++fails;
            size_t at = 0;
            while (at < rows.size() && rows[at] == built[at]) ++at;
            std::printf("MISMATCH routerbf layer=%d: the file's rows and the rows built from the values differ at code %zu "
                        "(file %04x, built %04x)\n", l, at, rows[at], built[at]);
        }
        h = fnv(rows.data(), rows.size() * 2, h);
        hv = fnv(built.data(), built.size() * 2, hv);
        bytes += rows.size() * 2;
        ++nlay;
        nten += 2;
        for (const Tensor* t : {gi, gs}) {
            ++stored[t->type];
            if (g.bf_backups().count(t->name)) ++from_backup;
            else ++from_values;
            // an F32 router that came out of a BF16 tensor holds those codes shifted left 16: its low 16 bits are 0.
            // Values with low mantissa bits set are numbers bf16 cannot hold, so no bf16 file's rows can equal them.
            if (t->type == T_F32)
                for (size_t i = 0; i < (size_t) t->ne[0] * (size_t) t->ne[1] * (size_t) t->ne[2] * (size_t) t->ne[3]; ++i) {
                    uint32_t w;
                    std::memcpy(&w, t->data + i * 4, 4);
                    ++values_seen;
                    not_bf16_exact += (w & 0xffffu) ? 1 : 0;
                }
        }
    }
    std::string kinds;
    for (const auto& kv : stored) kinds += std::string(" ") + engine_type(kv.first) + "=" + std::to_string(kv.second);
    std::printf("ROUTERBF mode: layers=%d tensors=%d bf16_bytes=%zu (%.1f MiB) rows_from_backup=%d rows_from_values=%d digest=%016llx\n",
                nlay, nten, bytes, bytes / 1e6, from_backup, from_values, (unsigned long long) h);
    std::printf("ROUTERBF mode: the same rows built from the values the loader hands out: digest=%016llx equal=%d\n",
                (unsigned long long) hv, hv == h ? 1 : 0);
    // t->type is the type the *loader* hands out, and the ordinary file's BF16 routers are F32 by then: the backup
    // count says what the file itself carried.
    std::printf("ROUTERBF mode: the routers as the loader hands them out:%s; the file stored them as BF16 (a bf16 backup): "
                "%d of %d; first shard %s\n", kinds.c_str(), from_backup, nten, g.shard_path(0).c_str());
    std::printf("ROUTERBF mode: router values that are not bf16-exact (low 16 mantissa bits set): %zu of %zu\n",
                not_bf16_exact, values_seen);
    // --expect <hex>: the digest the other file printed. Equal digests are the claim: a card's router rows do not
    // depend on whether the file stores them BF16 or F32. Unequal ones are reported here, not left to a diff of logs.
    if (!expect.empty()) {
        const unsigned long long want = std::strtoull(expect.c_str(), nullptr, 16);
        const bool same = want == (unsigned long long) h;
        std::printf("ROUTERBF mode: against --expect %016llx: %s\n", want, same ? "EQUAL" : "MISMATCH");
        if (!same) ++fails;
    }
    return (fails == 0 && hv == h) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: q20c <first-shard.gguf> --mode q8|plan|experts|pin|mapdma|routerbf [--limit N] [--tries N] [--layers a,b,c] "
                    "[--card c] [--ncard n] [--experts-half] [--patterns all,none,sparse,rand] [--cards a,b,c] [--expect <hex>]\n");
        return 2;
    }
    const std::string path = argv[1];
    std::string mode = "q8";
    int limit = 0, tries = 6, card = 0, ncard = 4, experts_half = 0;
    std::string expect;
    std::vector<int> layers{0, 1, 2, 13, 47};
    std::vector<std::string> patterns{"all", "none", "sparse", "rand"};
    std::vector<int> cards;
    bool card_given = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) {
            if (i + 1 >= argc) throw std::runtime_error(std::string("no value for ") + what);
            return std::string(argv[++i]);
        };
        try {
            if (a == "--mode") mode = next("--mode");
            else if (a == "--limit") limit = std::stoi(next("--limit"));
            else if (a == "--tries") tries = std::stoi(next("--tries"));
            else if (a == "--layers") {
                layers.clear();
                for (const std::string& s : split_list(next("--layers"), ',')) layers.push_back(std::stoi(s));
            } else if (a == "--card") { card = std::stoi(next("--card")); card_given = true; }
            else if (a == "--ncard") ncard = std::stoi(next("--ncard"));
            else if (a == "--experts-half") experts_half = 1;
            else if (a == "--patterns") patterns = split_list(next("--patterns"), ',');
            else if (a == "--cards") {
                for (const std::string& s : split_list(next("--cards"), ',')) cards.push_back(std::stoi(s));
            }
            else if (a == "--expect") expect = next("--expect");
            else {
                std::printf("unknown argument %s\n", a.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            std::printf("bad argument %s: %s\n", a.c_str(), e.what());
            return 2;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
#ifndef _WIN32
    // the group buffers are 1 GiB each: mlock needs the memory-lock limit out of the way
    rlimit no_limit{RLIM_INFINITY, RLIM_INFINITY};
    if (::setrlimit(RLIMIT_MEMLOCK, &no_limit) != 0)
        std::printf("note: the memory-lock limit stays as it is: %s\n", std::strerror(errno));
#endif
    const Gguf g(path);   // the real reader: parse, descriptors and convert_small_tensors, as a prod load runs them
    std::printf("gguf: tensors=%zu converted=%d iq_experts=%d in %.1f s\n", g.tensors().size(), g.converted(), (int) g.iq_experts(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (mode == "q8") return mode_q8(g, limit);
    if (mode == "plan") return mode_plan(tries, 48, 512);
    if (mode == "experts") return mode_experts(g, layers, card, ncard, experts_half, patterns);
    if (cards.empty()) {
        if (card_given) cards.push_back(card);
        else for (int c = 0; c < ncard; ++c) cards.push_back(c);
    }
    if (mode == "pin") return mode_pin(g, card, ncard, layers);
    if (mode == "mapdma") return mode_mapdma(g, layers, cards, ncard, experts_half, patterns);
    if (mode == "routerbf") return mode_routerbf(g, expect);
    std::printf("unknown mode %s\n", mode.c_str());
    return 2;
}
