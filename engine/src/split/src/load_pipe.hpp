// src/split/src/load_pipe.hpp - the host-side parts of the loader's place chain (model.cpp, FNX_LOAD_PIPE): the Q8_0
// split that used to happen on the far side of a bus round trip, the routed experts' geometry, and the walk that says
// where one layer's experts land (their VRAM pool slot, or the layer's host swap block).
//
// Nothing here moves or computes a weight byte: it names the bytes (which window of which tensor) and the address they
// go to. It lives in a header, outside model.cpp, for one reason: a host-only probe (probes/q20c) runs these same
// functions over the real tensors of the real model and over the production residency, and compares them against the
// loop the loader ran before this change. The engine and the probe calling the same code is the equivalence proof;
// a re-typed copy in the probe would prove nothing.
//
// No CUDA, no GGUF writing: gguf.hpp's Tensor/TypeInfo plus env.hpp.
#pragma once

#include "env.hpp"
#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {

// the column slicers take block indices that the callers count in 32-value blocks (ff0 / 32, HS / 32, HD / 32)
inline TypeInfo block32(const Tensor& t) {
    const TypeInfo ti = type_info(t.type);
    if (ti.block != 32) throw std::runtime_error(t.name + ": sliced by columns, which needs 32-value blocks, not " + std::to_string(ti.block));
    return ti;
}

// FNX_LOAD_PIPE: 1 turns the place chain on - the Stager's group buffers page-locked, each routed expert's bytes read
// where the Stager put them instead of gathered into a host temp and uploaded through a VRAM temp, and the remaining
// host-to-card copies going through page-locked staging asynchronously. 0 (the default) keeps the old chain exactly.
// Both arms write the same bytes to the same addresses; probes/q20c is what says so.
inline bool load_pipe() { return env_flag("FNX_LOAD_PIPE"); }

// FNX_LOAD_MAPDMA: the experimental arm of the pipe path.  It is deliberately not a static pin: setting it is a
// runtime experiment, not a change to the engine's compiled configuration.  With FNX_LOAD_PIPE still on, the expert
// plan can read its bytes straight from the GGUF mapping instead of from the group buffer.
inline bool load_mapdma() { return env_flag("FNX_LOAD_MAPDMA"); }

// A descriptor whose bytes are still the file mapping's own bytes (nothing converted it): its data pointer is exactly
// base + offset.  The loader and the probe use this before they let one expert window be copied from the mapping.
inline const uint8_t* file_mapped_data(const Gguf& g, const Tensor& t) {
    if (t.shard < 0 || t.data == nullptr) return nullptr;
    const uint8_t* b = g.shard_base(t.shard);
    return t.data == b + t.offset ? t.data : nullptr;
}

// the Gguf's own descriptor for a tensor the Stager has handed out.  The name is the same; its data pointer is the
// file mapping, not the group buffer.
inline const Tensor* file_mapped_tensor(const Gguf& g, const std::string& name) {
    const Tensor* t = g.find(name);
    return t && file_mapped_data(g, *t) ? t : nullptr;
}

// a Q8_0 matrix the way q8s_gemv reads it: q = the 32 values of every 34-byte block, d = that block's f16 scale.
// This is model.cpp's dense() loop verbatim, run on the bytes before they are uploaded instead of on the bytes after
// they came back down: two memcpys per block, no arithmetic, so the two buffers are the same for the same input.
inline void q8_split_host(const uint8_t* src, size_t bytes, std::vector<int8_t>& q, std::vector<uint16_t>& d) {
    const size_t nblk = bytes / 34;
    q.resize(nblk * 32);
    d.resize(nblk);
    for (size_t b = 0; b < nblk; ++b) {
        std::memcpy(&d[b], src + b * 34, 2);
        std::memcpy(&q[b * 32], src + b * 34 + 2, 32);
    }
}

// ---------------------------------------------------------------- the row and column slicers
// The gather half of model.cpp's rows() / rows2() / cols(): same checks, same row arithmetic, the bytes written
// straight into a caller's buffer. The loader gathers into a host temp and uploads it; a probe gathers the same
// tensors and compares the bytes with what the loader's own code produced before this change.
struct MatGeo {
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
    size_t row_bytes = 0;
    size_t bytes = 0;      // n_out * row_bytes: the buffer the gather fills
};

// row r of t, which must be one of its rows: a row list made from the model's geometry would otherwise read the next
// tensor's bytes from the mapping when a GGUF's tensor is shorter than it (model.cpp's Up::row_of, the same words)
inline const uint8_t* row_at(const Tensor& t, int r, size_t row_bytes) {
    if (r < 0 || r >= t.nrows())
        throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
    return t.data + (size_t) r * row_bytes;
}

inline MatGeo rows_geo(const Tensor& t, const std::vector<int>& rows) {
    MatGeo g;
    g.type = t.type;
    g.n_in = (int) t.ne[0];
    g.n_out = (int) rows.size();
    g.row_bytes = t.row_bytes();
    g.bytes = (size_t) rows.size() * g.row_bytes;
    return g;
}

inline void gather_rows(uint8_t* h, const Tensor& t, const MatGeo& g, const std::vector<int>& rows) {
    for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&h[i * g.row_bytes], row_at(t, rows[i], g.row_bytes), g.row_bytes);
}

inline MatGeo rows2_geo(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
    if (t1.type != t2.type || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
    MatGeo g;
    g.type = t1.type;
    g.n_in = (int) t1.ne[0];
    g.n_out = (int) (r1.size() + r2.size());
    g.row_bytes = t1.row_bytes();
    g.bytes = (size_t) g.n_out * g.row_bytes;
    return g;
}

inline void gather_rows2(uint8_t* h, const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2,
                         const MatGeo& g) {
    size_t o = 0;
    for (int r : r1) { std::memcpy(&h[o], row_at(t1, r, g.row_bytes), g.row_bytes); o += g.row_bytes; }
    for (int r : r2) { std::memcpy(&h[o], row_at(t2, r, g.row_bytes), g.row_bytes); o += g.row_bytes; }
}

// a column slice: every row, keeping the input blocks (32-value blocks along ne0) the caller listed
inline MatGeo cols_geo(const Tensor& t, const std::vector<int>& blocks, size_t& block_bytes) {
    const TypeInfo ti = block32(t);
    MatGeo g;
    g.type = t.type;
    g.n_in = (int) blocks.size() * ti.block;
    g.n_out = (int) t.ne[1];
    g.row_bytes = blocks.size() * ti.bytes;
    g.bytes = (size_t) g.n_out * g.row_bytes;
    block_bytes = (size_t) ti.bytes;
    const size_t src_row = t.row_bytes();
    for (int b : blocks)
        if (b < 0 || (size_t) (b + 1) * ti.bytes > src_row)
            throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(src_row / ti.bytes));
    return g;
}

inline void gather_cols(uint8_t* h, const Tensor& t, const std::vector<int>& blocks, const MatGeo& g, size_t block_bytes) {
    const size_t src_row = t.row_bytes();
    for (int r = 0; r < g.n_out; ++r)
        for (size_t b = 0; b < blocks.size(); ++b)
            std::memcpy(&h[(size_t) r * g.row_bytes + b * block_bytes], t.data + (size_t) r * src_row + (size_t) blocks[b] * block_bytes,
                        block_bytes);
}

// ---------------------------------------------------------------- the routed experts' geometry
// gate | up per expert (model.cpp's expert_rows2). The checks and the sizes are the gatherer's own words, moved here
// so the gatherer and the pipe read the same shape and the probe can run either.
struct GuGeo {
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
    size_t row_bytes = 0;      // one row of the tensor as the file has it
    size_t stride = 0;         // one expert's gate | up: 2 * (r1 - r0) rows
    size_t half = 0;           // one tensor's share of that: (r1 - r0) rows
    size_t src_mat = 0;        // one expert's matrix inside one source tensor
    int r0 = 0;
};

inline void row_range(const Tensor& t, int r0, int r1) {
    if (r0 < 0 || r1 <= r0 || r1 > t.ne[1])
        throw std::runtime_error(t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") asked for, it has " +
                                 std::to_string(t.ne[1]) + " a matrix");
}

inline GuGeo gu_geo(const Tensor& t1, const Tensor& t2, int r0, int r1) {
    if (t1.type != t2.type || t1.ne[0] != t2.ne[0] || t1.ne[2] != t2.ne[2]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
    row_range(t1, r0, r1);
    row_range(t2, r0, r1);
    GuGeo g;
    g.type = t1.type;
    g.n_in = (int) t1.ne[0];
    g.n_out = 2 * (r1 - r0);
    g.row_bytes = t1.row_bytes();
    g.stride = (size_t) g.n_out * g.row_bytes;
    g.half = (size_t) (r1 - r0) * g.row_bytes;
    g.src_mat = (size_t) t1.ne[1] * g.row_bytes;
    g.r0 = r0;
    return g;
}

// down per expert, a column slice (model.cpp's expert_cols)
struct DnGeo {
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
    size_t row_bytes = 0;      // one row of the slice
    size_t stride = 0;         // one expert's slice
    size_t src_row = 0;        // one row of the source tensor
    size_t src_mat = 0;
    size_t block_bytes = 0;    // one 32-value block
    int b0 = 0;
};

inline DnGeo dn_geo(const Tensor& t, int b0, int b1) {
    const TypeInfo ti = block32(t);
    DnGeo g;
    g.type = t.type;
    g.n_in = (b1 - b0) * ti.block;
    g.n_out = (int) t.ne[1];
    g.row_bytes = (size_t) (b1 - b0) * ti.bytes;
    g.stride = (size_t) g.n_out * g.row_bytes;
    g.src_row = t.row_bytes();
    g.src_mat = (size_t) t.ne[1] * g.src_row;
    g.block_bytes = (size_t) ti.bytes;
    g.b0 = b0;
    if (b0 < 0 || b1 <= b0 || (size_t) b1 * ti.bytes > g.src_row)
        throw std::runtime_error(t.name + ": blocks [" + std::to_string(b0) + ", " + std::to_string(b1) + ") asked for, a row has " +
                                 std::to_string(g.src_row / ti.bytes));
    return g;
}

// the three reads of one physical expert's bytes in the tensors the Stager laid out: gate's rows [r0, r1) (contiguous),
// up's rows [r0, r1) (contiguous), and the down slice: n_out rows of row_bytes, src_row apart, from dn_window. The
// gatherer copies all three into a host temp, expert by expert; the pipe reads the same windows where they are and
// sends each one to the address that temp's expert would have arrived at.
inline const uint8_t* gu_window_a(const GuGeo& g, const Tensor& t1, size_t pe) { return t1.data + pe * g.src_mat + (size_t) g.r0 * g.row_bytes; }
inline const uint8_t* gu_window_b(const GuGeo& g, const Tensor& t2, size_t pe) { return t2.data + pe * g.src_mat + (size_t) g.r0 * g.row_bytes; }
inline const uint8_t* dn_window(const DnGeo& g, const Tensor& t, size_t pe) { return t.data + pe * g.src_mat + (size_t) g.b0 * g.block_bytes; }
inline const uint8_t* dn_row(const DnGeo& g, const Tensor& t, size_t pe, int r) { return dn_window(g, t, pe) + (size_t) r * g.src_row; }

// ---------------------------------------------------------------- where one layer's experts land
// The walk load_card carried inline: which pool slot a resident expert takes in its layer's pool, which experts get a
// block of the layer's host swap buffer as well, and which get only that block. A resident expert past the immortal
// window is written twice: its pool slot (the engine runs it from there) and its swap block (what the window lends
// slots to). slot[] and swap[] are per logical expert, -1 when that expert is not written there; need_host is the
// number of swap blocks the layer needs.
struct SlotPlan {
    std::vector<int> slot;
    std::vector<int> swap;
    int need_host = 0;
};

// slots_before: the slots this pool already gave to earlier layers, n_pool: the pool's whole slot count
inline SlotPlan layer_slot_plan(const std::vector<std::vector<char>>& resident, int l, int slots_before, int n_pool, int swap_slots,
                                int nexp) {
    SlotPlan sp;
    sp.slot.assign((size_t) nexp, -1);
    sp.swap.assign((size_t) nexp, -1);
    const int immortal_lim = n_pool > swap_slots ? (n_pool - swap_slots) : 0;
    int sim_slot = slots_before, h_idx = 0;
    for (int e = 0; e < nexp; ++e) {
        if (resident[(size_t) l][(size_t) e]) {
            sp.slot[e] = sim_slot;
            if (sim_slot >= immortal_lim) sp.swap[e] = h_idx++;
            ++sim_slot;
        } else
            sp.swap[e] = h_idx++;
    }
    sp.need_host = h_idx;
    return sp;
}

// the slots this layer starts at: the ones earlier layers of the same pool took
inline int slots_before_layer(const std::vector<std::vector<char>>& resident, const int* pool_of, int l, int pool, int nexp) {
    int n = 0;
    for (int ll = 0; ll < l; ++ll)
        if (pool_of[ll] == pool)
            for (int ee = 0; ee < nexp; ++ee)
                if (resident[(size_t) ll][(size_t) ee]) ++n;
    return n;
}

}  // namespace fnx
