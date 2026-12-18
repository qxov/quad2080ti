// The DFlash2 drafter for the all-cards split engine. strata::core::Dflash2Drafter (src/core/dflash2.cpp) is compiled in the strata world
// (src/split/CMakeLists.txt, library strata_split_df2) and this header is all the fnx world sees of it: raw pointers, plain C++, no strata header.
//
// One drafter per lane, all on ONE card (the pack and the draft head live there once; a lane owns a K/V ring of about 100 MiB). The taps it
// reads (the mean of the 4 hyper-connection streams after layers 5, 15, 25, 35, 45) are made by tap() inside the engine's window graphs.
//
// FNX_DF2_SPLIT=1 (the split engine's card spread, off by default): the drafter's five layers become one shard per card (core::shard_plan):
// the Bridge holds one core instance per shard and lane and drives a lane's shards in lockstep, so every shard of the lane sees the same
// sequence of context chunks and rounds and their exchange tags (d_meta_[20]) stay level. The landing (the taps a draft() reads) and the
// block's embedding staging stay on the entry card; the draft head's rows move to the selector card; the other shards take their context
// rows and block state through the mailbox (bound by set_mailbox): one inbox a shard a tile, in the reading card's own device memory when
// the directed peer edge from its writer is up - the ring's own device mailboxes, engine.cu:384-387 and 609 - and in the lane's page-locked
// block where that edge is missing, per hop (engine.cu:233-241). device() is then the entry shard's card and the taps' anchor is per card (anchor()).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fnx {
namespace df2 {

constexpr int kRows = 8;      // block rows: the anchor + 7 masks; also the most context rows a draft() takes
constexpr int kDrafts = 7;
constexpr int kTaps = 5;      // tapped layers
constexpr int kNEmbd = 2560;
constexpr int kRing = 2048;   // positions of taps the drafter looks back over
constexpr int kMaxShards = 8; // FNX_DF2_SPLIT: the most shard cards (FNX_NCARD_MAX)

/// FNX_DF2_SPLIT: the card spread's gate, read once here so every part of the spread asks the same question.
bool split_gate();

class Bridge {
public:
    Bridge();
    ~Bridge();
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    // pack: tools/dflash2_pack.py's file (Q8_0 or Q4_0 matrices); devices: the cards, in shard order (with FNX_DF2_SPLIT=1 one per
    // shard - entry first, the selector card last; the gate off uses devices[0] only); lanes: drafters (one per engine lane);
    // vocab: the draft vocabulary's token ids, head_rows: those tokens' rows of output.weight (Q8_0 blocks, vocab.size() * row_bytes, host);
    // embed(tok, out): the token's embedding row (N floats), host side. Everything is allocated here, before the engine sizes its K/V pool
    // peer_edge (empty: none): the engine's P2P table, card-major, so peer_edge[i * cards + j] says whether card i can store into
    // card j's memory - the same table the engine's own probe builds (engine.cu:142-200) and holds to src/static_params.hpp. FNX_DF2_SPLIT
    // puts a shard hop's inbox in the reader's device memory where that directed edge is up, and leaves the hop on the page-locked path where it is not.
    bool load(const std::string& pack, const std::vector<int>& devices, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes,
              int head_type, std::function<void(int, float*)> embed, std::string& err, const std::vector<char>& peer_edge = {});
    int device() const;                    // the entry shard's card (the taps' landing, the fc; the whole drafter with the gate off)
    bool sharded() const;                  // FNX_DF2_SPLIT: the round is divided between cards() shard cards
    int cards() const;                     // the shard cards: 1 with the gate off
    int card_of(int shard) const;          // FNX_DF2_SPLIT: the device shard c runs on (card order)
    int lanes() const;
    const std::vector<int>& tap_layers() const;   // {5, 15, 25, 35, 45}
    uint64_t vram_bytes() const;                  // everything it holds, across its cards
    uint64_t vram_on(int card) const;             // FNX_DF2_SPLIT: ... and what sits on one card (0 for a card it does not use)

    // FNX_DF2_SPLIT: how the shard exchange actually runs, per hop: the block tile goes shard (s - 1) -> s, and the entry card's
    // context rows go 0 -> s for every shard above it. true: that inbox sits in the reading shard's own device memory, reached by a
    // store over the peer edge; false: the hop fell back to the lane's page-locked region. mb_hops() is the same answer as one line.
    bool mb_hop_dev(int shard, bool ctx_rows) const;
    const std::string& mb_hops() const;

    // window taps: R (stride D = 4 N), bo (stride N) and inj (stride 4) of the card the drafter sits on, `rows` rows -> out rows (stride out_stride)
    // for tap slot `slot`. Enqueued on `stream`, so it can be captured into a graph
    static void tap(const float* R, const float* bo, const float* inj, int rows, int slot, float* out, int64_t out_stride, void* stream);

    float* landing(int lane) const;   // [kRows][kTaps][kNEmbd] on the entry card: the rows a draft() reads (its graphs are captured on it)
    float* anchor(int lane, int shard) const;   // FNX_DF2_SPLIT: the taps pointer shard's graphs capture on: the landing on the entry shard, its own card-local staging above it
    void* stream(int lane) const;               // the entry shard's stream for the lane
    void* stream(int lane, int shard) const;    // FNX_DF2_SPLIT: one shard's stream
    // the committed rows' taps (device, [n][kTaps * kNEmbd], read on the entry card) for positions pos0 ... into lane's ring; waits.
    // FNX_DF2_SPLIT: every shard of the lane runs the same chunks; the entry card quantizes the taps and publishes the rows, the others take them
    bool context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    // one round: rows 0..n_new-1 of landing(lane) are the committed rows at pos0 ..., anchor the last committed token (at pos0 + n_new)
    // FNX_DF2_SPLIT: queues the round on every shard of the lane, each on its own card and stream; the exchange tags stay level
    bool launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err);
    bool finish(int lane, int32_t* drafts, float* probs, std::string& err);   // kDrafts of each; every shard is waited, the picks come from the selector shard
    void reset(int lane);                      // the lane's ring is empty (a new sequence)
    int64_t ring_hi(int lane) const;           // one past the highest position its ring holds in this epoch
    void set_max_drafts(int n);
    bool prepare(std::string& err);            // every lane's round graphs captured now
    double ms_gpu(int lane) const;             // summed over the lane's shards (they run side by side, so it overstates the wall)
    long rounds(int lane) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace df2
}  // namespace fnx
