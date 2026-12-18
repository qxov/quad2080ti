// See df2_bridge.hpp. Compiled with the strata tree's headers (not the fnx ones).
#include "df2_bridge.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace fnx {
namespace df2 {

using strata::core::Dflash2Drafter;

// FNX_DF2_SPLIT: the card spread's gate. Unset or 0: one drafter on one card, exactly the path every run took before.
bool split_gate() {
    const char* e = ::getenv("FNX_DF2_SPLIT");
    return e != nullptr && e[0] != 0 && e[0] != '0';
}

struct Bridge::Impl {
    int device = -1;                                // the entry shard's card
    std::vector<int> devices;                       // one per shard, card order (one entry with the gate off)
    bool sharded = false;
    int nlanes = 0;
    std::vector<std::unique_ptr<Dflash2Drafter>> d; // shard-major: d[shard * nlanes + lane]
    std::vector<float*> stage;              // per lane: the block's embeddings [kRows][N] on the entry card (row 0 the anchor, the rest the mask token)
    std::vector<std::vector<float>> anchor; // per lane, host: the anchor's embedding row
    std::vector<float> mask;                // the mask token's embedding row
    std::function<void(int, float*)> embed;
    uint8_t* head = nullptr;                // the draft head's rows: on the selector shard's card (devices[0] with the gate off)
    int head_device = -1;
    std::vector<std::vector<float*>> anch;  // FNX_DF2_SPLIT: [shard][lane], shards above the entry: card-local taps staging [kRows][kTaps*N], the graphs' taps anchor
    std::vector<unsigned long long*> mb;    // FNX_DF2_SPLIT: per lane, its page-locked mapped fall-back regions (a hop with no peer edge)
    std::vector<std::pair<int, unsigned long long*>> dev_mb;   // FNX_DF2_SPLIT: the device inboxes (their card, the region), to free there
    std::vector<char> pedge;                // FNX_DF2_SPLIT: the engine's P2P table, card-major (see load())
    std::vector<char> hop_ctx, hop_blk;     // FNX_DF2_SPLIT: per shard, 1 = its inbox for that tile sits in its own device memory
    std::string hops;                       // FNX_DF2_SPLIT: the same answer as one line, printed by Engine::df2_attach
    std::vector<uint64_t> per_card;         // bytes this Impl holds on each shard card (the drafter instances' VRAM is counted from the drafters)
    std::vector<int> taps;
    Dflash2Drafter& at(int shard, int lane) { return *d[(size_t) shard * (size_t) nlanes + (size_t) lane]; }
    const Dflash2Drafter& at(int shard, int lane) const { return *d[(size_t) shard * (size_t) nlanes + (size_t) lane]; }
    float* anchor_for(int lane, int shard) { return shard <= 0 ? at(0, lane).landing() : anch[(size_t) shard][(size_t) lane]; }
    int lane_of(cudaStream_t cs) const {
        for (size_t i = 0; i < d.size(); ++i)
            if (d[i]->stream() == cs) return (int) (i % (size_t) nlanes);
        return -1;
    }
};

Bridge::Bridge() : p_(new Impl) {}

Bridge::~Bridge() {
    if (!p_) return;
    Impl& I = *p_;
    for (auto& dr : I.d)
        if (dr) { cudaSetDevice(dr->device()); dr.reset(); }   // (their streams and buffers first, each on its own card)
    if (I.head) { cudaSetDevice(I.head_device); cudaFree(I.head); }
    for (size_t c = 0; c < I.devices.size(); ++c) {
        if (cudaSetDevice(I.devices[c]) != cudaSuccess) continue;
        if (c == 0) for (float* s : I.stage) if (s) cudaFree(s);
        if (c < I.anch.size()) for (float* a : I.anch[c]) if (a) cudaFree(a);
    }
    for (unsigned long long* m : I.mb) if (m) cudaFreeHost(m);
    for (const std::pair<int, unsigned long long*>& r : I.dev_mb)   // FNX_DF2_SPLIT: the shard inboxes, on their own cards
        if (r.second && cudaSetDevice(r.first) == cudaSuccess) cudaFree(r.second);
}

bool Bridge::load(const std::string& pack, const std::vector<int>& devices, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes,
                  int head_type, std::function<void(int, float*)> embed, std::string& err, const std::vector<char>& peer_edge) {
    Impl& I = *p_;
    if (devices.empty() || lanes < 1) { err = "dflash2: no card or no lane to put the drafter on"; return false; }
    I.device = devices[0];
    I.nlanes = lanes;
    I.embed = std::move(embed);
    I.pedge = peer_edge;   // FNX_DF2_SPLIT: the engine's own P2P table (empty: the exchange stays on page-locked memory)
    // the ring log (host copies of the activation rows for a rebuild) is the main engine's way of resuming a conversation; the split starts a lane's ring over instead
#ifdef _WIN32
    if (!std::getenv("STRATA_DF2_RING_LOG")) _putenv_s("STRATA_DF2_RING_LOG", "0");
#else
    ::setenv("STRATA_DF2_RING_LOG", "0", 0);
#endif
    // FNX_DF2_SPLIT: the spread. The pack's five layers over the cards, card 0 the entry (fc + the first layers), the last card also the selector.
    I.sharded = split_gate() && devices.size() >= 2;
    I.devices = I.sharded ? devices : std::vector<int>{devices[0]};
    const int nc = (int) I.devices.size();
    I.per_card.assign((size_t) nc, 0);
    std::vector<Dflash2Drafter::Shard> plan;
    if (I.sharded) {
        plan = Dflash2Drafter::shard_plan(nc, kTaps);   // the pack is the drafter's: L_ = kTaps layers (the engine checks the tap list after)
        if ((int) plan.size() != nc) { err = "dflash2: FNX_DF2_SPLIT wants one shard a card and " + std::to_string(nc) + " cards leave a shard without a layer"; return false; }
    }
    std::vector<Dflash2Drafter*> parent((size_t) nc, nullptr);
    for (int c = 0; c < nc; ++c) {
        if (cudaSetDevice(I.devices[(size_t) c]) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
        I.d.emplace_back(new Dflash2Drafter);
        Dflash2Drafter& dr = *I.d.back();
        if (!dr.load(pack, I.devices[(size_t) c], err, I.sharded ? &plan[(size_t) c] : nullptr)) return false;   // the shard keeps only its tensors
        parent[(size_t) c] = &dr;
    }
    for (int c = 0; c < nc; ++c)
        for (int i = 1; i < lanes; ++i) {
            I.d.emplace_back(new Dflash2Drafter);
            if (!I.d.back()->clone_alloc(*parent[(size_t) c], err)) return false;   // the lane's shard of the same card (the pack is shared)
        }
    // the draft head's rows live where the head runs: the selector card, card 0 with the gate off
    const int sel_card = I.sharded ? nc - 1 : 0;
    if (cudaSetDevice(I.devices[(size_t) sel_card]) != cudaSuccess) { err = "dflash2: cannot select the head's card"; return false; }
    const size_t bytes = vocab.size() * row_bytes;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
    if (cudaMemcpy(I.head, head_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: the draft head's upload"; return false; }
    I.head_device = I.devices[(size_t) sel_card];
    I.per_card[(size_t) sel_card] += bytes;
    const int N = parent[0]->n_embd();
    I.mask.assign((size_t) N, 0.f);
    I.embed(parent[0]->mask_token(), I.mask.data());
    Impl* ip = &I;
    auto fn = [ip](const int32_t*, int n, float* out, cudaStream_t cs) {
        const int lane = ip->lane_of(cs);
        const int L = lane < 0 ? 0 : lane;
        cudaMemcpyAsync(out, ip->stage[(size_t) L], (size_t) n * (size_t) (ip->mask.size()) * 4, cudaMemcpyDeviceToDevice, cs);
    };
    if (cudaSetDevice(I.devices[0]) != cudaSuccess) { err = "dflash2: cannot select the entry card"; return false; }
    for (int i = 0; i < lanes; ++i) {
        float* s = nullptr;
        if (cudaMalloc((void**) &s, (size_t) kRows * (size_t) N * 4) != cudaSuccess) { err = "dflash2: the embedding staging does not fit"; return false; }
        I.per_card[0] += (size_t) kRows * (size_t) N * 4;
        std::vector<float> rows((size_t) kRows * (size_t) N);
        for (int r = 0; r < kRows; ++r) std::memcpy(rows.data() + (size_t) r * N, I.mask.data(), (size_t) N * 4);
        cudaMemcpy(s, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice);
        I.stage.push_back(s);
        I.anchor.emplace_back((size_t) N, 0.f);
    }
    // FNX_DF2_SPLIT: the shards above the entry need a taps pointer for their graphs (record_context reads the rows from the
    // mailbox instead); a card-local staging per lane is that anchor, and the engine keeps it current with the taps' D2D copy.
    if (I.sharded) {
        I.anch.assign((size_t) nc, std::vector<float*>((size_t) lanes, nullptr));
        for (int c = 1; c < nc; ++c) {
            if (cudaSetDevice(I.devices[(size_t) c]) != cudaSuccess) { err = "dflash2: cannot select a shard card"; return false; }
            for (int i = 0; i < lanes; ++i) {
                if (cudaMalloc((void**) &I.anch[(size_t) c][(size_t) i], (size_t) kRows * (size_t) kTaps * (size_t) N * 4) != cudaSuccess) {
                    err = "dflash2: the shard taps staging does not fit";
                    return false;
                }
                I.per_card[(size_t) c] += (size_t) kRows * (size_t) kTaps * (size_t) N * 4;
            }
        }
    }
    for (int c = 0; c < nc; ++c)
        if (!parent[(size_t) c]->bind_raw(fn, I.head, head_type, (int64_t) vocab.size(), vocab, err)) return false;   // only the selector shard reads the rows or keeps logits
    for (int c = 0; c < nc; ++c)
        for (int i = 1; i < lanes; ++i)
            if (!I.at(c, i).clone_bind(*parent[(size_t) c], err)) return false;
    for (auto& dr : I.d) dr->set_max_drafts(kDrafts);
    I.taps = parent[0]->tap_layers();
    // FNX_DF2_SPLIT: the mailbox, on the substrate the engine's own ring runs on. One inbox a shard a tile: the context rows
    // region the entry card publishes and every shard above it takes (one writer, readers never disturb each other), and one
    // region per step of the block boundary chain c -> c+1. A region is [2 parity sets][cap payload u64 words + the flag word];
    // the tag is the round's d_meta_[20]. Each one sits in the memory its writer reaches: the reading shard's own device memory
    // where the directed peer edge is up (ring.in's shape at engine.cu:384-387, with the writer holding the reader's pointer the
    // way engine.cu:609 holds ring.next_in - unified addressing makes a device pointer the same value on both cards, so nothing
    // here maps anything), or a page-locked mapped region for a hop whose edge is missing (the per-edge fall-back of
    // engine.cu:233-241). xch_bench measured the two on this stand: the same 3-hop ring with device mailboxes is 103.5 us a
    // round against the page-locked one's 171.7 at the DF2 tile, 145.6 against 269.4 at a window's, and its S4 line ran a mixed
    // path, a third of the pairs over the pinned fall-back. Peer access itself comes later, from the Engine's own probe
    // (engine.cu:142-160); under unified addressing every cudaMalloc of a peer becomes reachable the moment that is enabled, and
    // no shard runs a round before df2_attach.
    if (I.sharded) {
        const unsigned cap_ctx = Dflash2Drafter::mb_ctx_words(kRows, kTaps * N);
        const unsigned cap_blk = Dflash2Drafter::mb_blk_words(N);
        const auto edge = [&](int from, int to) {
            return I.pedge.size() == (size_t) nc * (size_t) nc && I.pedge[(size_t) from * (size_t) nc + to] != 0;
        };
        I.hop_ctx.assign((size_t) nc, 0);
        I.hop_blk.assign((size_t) nc, 0);
        for (int s = 1; s < nc; ++s) {   // directed: the exchange only ever stores downstream, one card at a time
            I.hop_ctx[s] = (char) (edge(0, s) ? 1 : 0);
            I.hop_blk[s] = (char) (edge(s - 1, s) ? 1 : 0);
        }
        for (int kind = 0; kind < 2; ++kind) {   // the line Engine::df2_attach prints, one hop per shard above the entry
            const std::vector<char>& hop = kind ? I.hop_blk : I.hop_ctx;
            std::string line;
            for (int s = 1; s < nc; ++s)
                line += (line.empty() ? "" : ", ") + std::to_string(kind ? s - 1 : 0) + ">" + std::to_string(s) +
                        (hop[s] ? std::string(" device P2P") : std::string(" host mailbox (no peer edge)"));
            I.hops += (I.hops.empty() ? std::string() : std::string("; ")) + (kind ? std::string("block tile ") : std::string("context rows ")) + line;
        }
        for (int i = 0; i < lanes; ++i) {
            auto inbox = [&](int s, bool dev, size_t words, const char* what, unsigned long long** outp) -> bool {
                *outp = nullptr;
                if (cudaSetDevice(I.devices[(size_t) s]) != cudaSuccess) { err = std::string("dflash2: cannot select the card of shard ") + std::to_string(s); return false; }
                if (dev) {
                    unsigned long long* p = nullptr;
                    if (cudaMalloc((void**) &p, words * 8) != cudaSuccess) { err = std::string("dflash2: ") + what + " does not fit on its card"; return false; }
                    I.dev_mb.emplace_back(I.devices[(size_t) s], p);   // recorded first: freed there whatever happens next
                    I.per_card[(size_t) s] += words * 8;
                    if (cudaMemset(p, 0, words * 8) != cudaSuccess) { err = std::string("dflash2: ") + what + " does not clear"; return false; }
                    *outp = p;
                } else {
                    void* h = nullptr;
                    if (cudaHostAlloc(&h, words * 8, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                        err = std::string("dflash2: ") + what + " does not fit in pinned memory";
                        return false;
                    }
                    unsigned long long* p = (unsigned long long*) h;
                    I.mb.push_back(p);
                    std::memset(p, 0, words * 8);
                    *outp = p;
                }
                return true;
            };
            std::vector<unsigned long long*> in_ctx((size_t) nc, nullptr), in_blk((size_t) nc, nullptr);
            const size_t wc = 2 * (size_t) (cap_ctx + 1), wb = 2 * (size_t) (cap_blk + 1);
            for (int s = 1; s < nc; ++s) {
                if (!inbox(s, I.hop_ctx[s] != 0, wc, "a shard's context inbox", &in_ctx[s])) return false;
                if (!inbox(s, I.hop_blk[s] != 0, wb, "a shard's block inbox", &in_blk[s])) return false;
            }
            for (int c = 0; c < nc; ++c) {
                Dflash2Drafter::Mailbox in{};
                in.cap_ctx = cap_ctx;
                in.cap_blk = cap_blk;
                if (c > 0) {
                    in.ctx = in_ctx[c];   in.dev_ctx = I.hop_ctx[c] != 0;   // the entry card's quantized context rows
                    in.blk = in_blk[c];   in.dev_blk = I.hop_blk[c] != 0;   // the card below's boundary tile
                }
                // and where this shard's tiles land: its context rows on every shard above it (the entry card only), its block
                // tile on the one card above - each in that shard's own inbox, reached over the edge or through pinned memory.
                std::vector<Dflash2Drafter::Mailbox> outs;
                for (int s = c + 1; s < nc; ++s) {
                    Dflash2Drafter::Mailbox o{};
                    o.cap_ctx = cap_ctx;
                    o.cap_blk = cap_blk;
                    if (c == 0) { o.ctx = in_ctx[s]; o.dev_ctx = I.hop_ctx[s] != 0; }
                    if (s == c + 1) { o.blk = in_blk[s]; o.dev_blk = I.hop_blk[s] != 0; }
                    outs.push_back(o);
                }
                if (!I.at(c, i).set_mailbox(in, std::move(outs), err)) return false;   // (its own mapped error word comes with it)
            }
        }
    }
    return true;
}

int Bridge::device() const { return p_->device; }
bool Bridge::sharded() const { return p_->sharded; }
int Bridge::cards() const { return (int) p_->devices.size(); }
int Bridge::card_of(int shard) const { return shard >= 0 && shard < (int) p_->devices.size() ? p_->devices[(size_t) shard] : -1; }
int Bridge::lanes() const { return p_->nlanes; }
const std::vector<int>& Bridge::tap_layers() const { return p_->taps; }

uint64_t Bridge::vram_bytes() const {
    uint64_t v = 0;
    for (const uint64_t c : p_->per_card) v += c;
    for (const auto& d : p_->d) v += d->vram_bytes();
    return v;
}

uint64_t Bridge::vram_on(int card) const {
    for (size_t c = 0; c < p_->devices.size(); ++c)
        if (p_->devices[c] == card) {
            uint64_t v = p_->per_card[c];
            for (int l = 0; l < p_->nlanes; ++l) v += p_->at((int) c, l).vram_bytes();
            return v;
        }
    return 0;
}

// FNX_DF2_SPLIT: which transport a shard hop took (see df2_bridge.hpp): hop_ctx is 0 -> shard, hop_blk shard-1 -> shard.
bool Bridge::mb_hop_dev(int shard, bool ctx_rows) const {
    const std::vector<char>& hop = ctx_rows ? p_->hop_ctx : p_->hop_blk;
    return shard >= 0 && shard < (int) hop.size() && hop[(size_t) shard] != 0;
}

const std::string& Bridge::mb_hops() const { return p_->hops; }

void Bridge::tap(const float* R, const float* bo, const float* inj, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_gr(R, 4 * kNEmbd, bo, kNEmbd, inj, 4, out + (size_t) slot * kNEmbd, out_stride, rows, kNEmbd, 4, stream);
}

float* Bridge::landing(int lane) const { return p_->at(0, lane).landing(); }
float* Bridge::anchor(int lane, int shard) const { return p_->anchor_for(lane, shard); }
void* Bridge::stream(int lane) const { return p_->at(0, lane).stream(); }
void* Bridge::stream(int lane, int shard) const { return p_->at(shard, lane).stream(); }

bool Bridge::context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    Impl& I = *p_;
    if (!I.sharded) return I.at(0, lane).context(taps_dev, n, pos0, err);
    // FNX_DF2_SPLIT: every shard of the lane runs the same chunk loop (same n, same positions, so the same tags): the entry
    // card quantizes the taps and publishes the rows while the cards above take them for their K/V projections. taps_dev is
    // only read on the entry card.
    for (int c = 0; c < (int) I.devices.size(); ++c)
        if (!I.at(c, lane).context(taps_dev, n, pos0, err)) return false;
    return true;
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    Impl& I = *p_;
    cudaSetDevice(I.device);
    std::vector<float>& a = I.anchor[(size_t) lane];
    I.embed(anchor, a.data());
    // row 0 of the lane's block staging (the rest stays the mask row); ordered before the graph on the entry shard's stream
    if (cudaMemcpyAsync(I.stage[(size_t) lane], a.data(), a.size() * 4, cudaMemcpyHostToDevice, I.at(0, lane).stream()) != cudaSuccess) {
        err = "dflash2: the anchor's embedding upload";
        return false;
    }
    // FNX_DF2_SPLIT: the round goes onto every shard of the lane, each on its own card and stream (draft_launch selects the
    // device itself). The entry card's graph reads the landing; a shard above takes its rows and boundary tile from the
    // mailbox, and its graphs are captured on the lane's card-local staging (anchor_for).
    for (int c = 0; c < (int) I.devices.size(); ++c)
        if (!I.at(c, lane).draft_launch(I.anchor_for(lane, c), n_new, pos0, anchor, err)) return false;
    return true;
}

// FNX_DF2_SPLIT: waits every shard of the lane (each draft_finish syncs its own stream); only the selector shard has picks to read.
bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err) {
    Impl& I = *p_;
    const int last = (int) I.devices.size() - 1;
    for (int c = 0; c <= last; ++c) {
        const bool sel = !I.sharded || c == last;
        if (!I.at(c, lane).draft_finish(sel ? drafts : nullptr, sel ? probs : nullptr, err)) return false;
    }
    return true;
}
void Bridge::reset(int lane) { for (int c = 0; c < (int) p_->devices.size(); ++c) p_->at(c, lane).reset(); }   // the lane's ring, on every shard of it
int64_t Bridge::ring_hi(int lane) const { return p_->at(0, lane).ring_hi(); }   // the lane's shards level: the entry's says where the ring stands
void Bridge::set_max_drafts(int n) { for (auto& d : p_->d) d->set_max_drafts(n); }
double Bridge::ms_gpu(int lane) const { double v = 0; for (int c = 0; c < (int) p_->devices.size(); ++c) v += p_->at(c, lane).ms_gpu; return v; }
long Bridge::rounds(int lane) const { return (long) p_->at(0, lane).rounds; }

bool Bridge::prepare(std::string& err) {
    Impl& I = *p_;
    for (int c = 0; c < (int) I.devices.size(); ++c)
        for (int l = 0; l < I.nlanes; ++l)
            if (!I.at(c, l).prepare(I.anchor_for(l, c), err)) return false;
    return true;
}

}  // namespace df2
}  // namespace fnx
