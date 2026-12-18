// src/static_params.hpp - this branch's split engine carries its iron, model and launch parameters as compile-time
// literals instead of reading them from the environment, the command line or a config at run time. The stand is fixed
// (this four-modded-RTX-2080 Ti box, CUDA_VISIBLE_DEVICES 3,0,1,2), the model is fixed (Qwen3.8-Flash-Next GSQ-RCO
// IQ3_S, qwen4exp), and the launch config is terminal/strata-iq3_s-tp4.clean.json as the python server passes it.
//
// The environment and command-line parsing itself still works: sfnx still accepts the same line and the server still
// passes the same env. enforce_static_config() compares every parameter that WAS given against the constant below and
// aborts the start with a loud CONFIG DRIFT error when one disagrees: drift stops the server instead of silently
// changing its behavior. Parameters that are not given take their value from here, and after the check the canonical
// strings are set back into the environment so code the split cannot edit (the shared strata_core / strata_kernels
// libraries' STRATA_* reads) also sees exactly these values.
//
// tools/static_params_check.cpp dumps both columns (the value the old parsing resolves, and the constant here); the
// before/after dumps of the same prod env+args are byte-identical (data/params_before.txt, params_after.txt), which is
// the equivalence proof for this change.
//
// Debug and one-shot switches (FNX_SELFTEST, FNX_PEER_PROBE_FAIL, FNX_DUMP_FIRST_LOGITS, FNX_PF_GEMM_LOG,
// FNX_RING_TAG_START, ...) stay runtime reads; see the classification in the branch notes.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "env.hpp"

namespace fnx {
namespace stat {

// ---------------------------------------------------------------------------
// SWEEP BUILD ONLY (branch split-sweep): the drafter's knobs are run time.
//
// Why: every A/B of the drafters otherwise costs a 30-minute build, and a sweep over a small integer range is
// the cheapest way to find where the draft depth stops paying. The mechanism row ("drafts offered a round") and
// the cost row (ms a round per generated token) both move with these four numbers and with --spec, and each is
// read best against the same traffic: one restart (about a minute) per value instead of one build.
//
// What this removes: FNX_SPEC_DRAFTS, FNX_DRAFT_ADAPT and FNX_LOOKUP_W are out of the env_pins() table, and
// --spec / --lookup / --draft are no longer compared to literals in sfnx.cpp (they are range-checked instead).
// Everything else stays pinned exactly as in production: the iron (cards, arch, NUMA), the model shape, the
// prompt-path sizes, the conversation cache, KV int8, CUDA_VISIBLE_DEVICES. So the drift gate still protects the
// thing that must not change silently; only the drafters are open, and the values are printed before any GPU
// work so a log always says which drafter it measured.
//
// The ranges come from the window's shape, not from taste: model.hpp MAXT = 16 rows a window, one of which is
// the verified row, so at most 15 drafts (session.cpp and batch.cpp check K + 1 <= MAXT again).
// ---------------------------------------------------------------------------
constexpr int DRAFT_K_MAX = 15;

inline int rt_knob(const char* name, int dflt, int lo, int hi) {
    const long long x = env_int(name, dflt);   // a non-integer value is an error naming the variable
    if (x < lo || x > hi)
        throw std::runtime_error(std::string(name) + "=" + std::to_string(x) + ": this build takes " +
                                 std::to_string(lo) + ".." + std::to_string(hi) +
                                 " (a window has MAXT=16 rows: one verified row and at most 15 drafts)");
    return (int) x;
}

// ---------------------------------------------------------------------------
// Launch parameters: the env block of strata-iq3_s-tp4.clean.json
// ---------------------------------------------------------------------------
constexpr int MAX_CTX = 262144;                  // FNX_MAX_CTX: the Engine's context ceiling (engine.cu)
constexpr int ARENA = 0;                         // FNX_ARENA: the K/V pool does not borrow the expert cache's slots (model.cpp)
constexpr const char* EXPERT_RAM_GIB = "off";    // FNX_EXPERT_RAM_GIB: every routed expert lives in VRAM (model.cpp)
constexpr double VRAM_RESERVE_GIB = 6.0;         // FNX_VRAM_RESERVE_GIB: what the expert auto-cap keeps free per card (model.cpp)
constexpr int PF_GDN_CHUNK = 0;                  // FNX_PF_GDN_CHUNK: the chunked GDN prompt scan is off (kgdn.cu)
constexpr int SPEC_DRAFTS = 6;                   // FNX_SPEC_DRAFTS: drafts per verify window (session.cpp, engine_common.cu). Sweep: run-time, 1..15.
constexpr int PF_ROWS = 4096;                    // FNX_PF_ROWS: prompt-path ring chunk in rows (engine.cu; was free-VRAM auto-picked)
constexpr int CPU_THREADS = 12;                  // FNX_CPU_THREADS: the CPU MoE lane's threads (engine.cu)
constexpr int CPU_MOE = 0;                       // FNX_CPU_MOE: no CPU MoE lane (engine.cu, session.cpp)
constexpr int PF_PASS = 4;                       // FNX_PF_PASS: chunks to a prompt pass (prefill.cu)
constexpr int PF_ATT_PIECES = 8;                 // FNX_PF_ATT_PIECES: the prompt attention's exchange pieces (prefill.cu)
constexpr int DRAFT_ADAPT = 0;                   // FNX_DRAFT_ADAPT: the MTP chain length stays at K (session.cpp). Sweep: run-time, 0..1.
constexpr int BATCH_FIXED = 2;                   // FNX_BATCH_FIXED: every lane gets min(2, offered) drafts (batch.cpp)
constexpr int RR_BF16 = 1;                       // FNX_RR_BF16: the router reads bf16 rows (kmoe.cu)
constexpr int HC640 = 1;                         // FNX_HC640: the hc read's 640-column, 64-share shape (khc.cu)
constexpr int HC_SPLIT = 1;                      // FNX_HC_SPLIT: the hc read as two launches for T<=8 (khc.cu)
constexpr int HC_T16_SPLIT = 0;                  // FNX_HC_T16_SPLIT: the same two-launch hc read for the wider windows, T 9..MAXT (khc.cu; 0 keeps the grouped two-barrier read). Sweep: run-time, 0..1.
constexpr int LOOKUP_W = 0;                      // FNX_LOOKUP_W: the scan walks the whole context and keeps the longest match (lookup.hpp:1-16)
constexpr int HC_PROFILE = 1;                    // FNX_HC_PROFILE: k_hc's per-block phase stamps (khc.cu)
constexpr int BATCH_STATS = 1;                   // FNX_BATCH_STATS: the window/capture stats block (engine_common.cu)
constexpr int KV8 = 1;                           // FNX_KV8: K/V stored int8 (kattn.cu; sfnx --kv int8 sets it)
constexpr int PEER = 1;                          // FNX_PEER: the P2P probe runs at start (engine.cu)
constexpr int PEER_PARTS = 0;                    // FNX_PEER_PARTS: pushed mailboxes off: the mesh is a ring, not whole (engine.cu)

// The run-time drafter (see the SWEEP note at the top of this header): the literals above stay as the defaults this
// build was configured with, and FNX_* overrides them within the window's shape. Nothing else is overridable.
struct Drafter {
    int spec_drafts;   // the window's truncation cap on drafts of every kind (session.cpp:468)
    int lookup_w;      // how many earlier matches the n-gram scan considers (lookup.hpp:1-16); 0 = all of them
    int lookup_min;    // the fewest n-gram drafts a round offers (lookup.cpp:37)
    int draft_adapt;   // 1: the MTP chain length follows acceptance instead of always being K (session.cpp:416)
};

inline const Drafter& drafter() {
    static const Drafter d{
        rt_knob("FNX_SPEC_DRAFTS", SPEC_DRAFTS, 1, DRAFT_K_MAX),
        rt_knob("FNX_LOOKUP_W", LOOKUP_W, 0, 8),
        rt_knob("FNX_LOOKUP_MIN", 3, 1, DRAFT_K_MAX),
        rt_knob("FNX_DRAFT_ADAPT", DRAFT_ADAPT, 0, 1),
    };
    return d;
}

// the env sfnx.cpp derives from its --conversation-cache-* arguments; consumed by session.cpp
constexpr long long CACHE_SLOTS = 32;            // FNX_CACHE_SLOTS  (--conversation-cache-slots)
constexpr long long PARK_MIN = 2048;             // FNX_PARK_MIN     (--conversation-cache-min-tokens)
constexpr long long PARK_GAIN = 512;             // FNX_PARK_GAIN    (--conversation-cache-park-gain)
// the STRATA_* switches of the env block, read by the shared strata_core / strata_kernels libraries this binary links:
// those sources are the main engine's too and are not edited; enforce_static_config() re-pins them through setenv, so
// every read there resolves to exactly these strings.
constexpr const char* STRATA_PF_FUSED = "1";
constexpr const char* STRATA_SM75_PERF = "1";
constexpr const char* STRATA_BF16_TC = "1";
constexpr const char* STRATA_SELECT_SIMT = "1";
constexpr const char* STRATA_SPEC_DEPTH = "1";
constexpr const char* STRATA_ROUTE_TAIL_SKIP = "0";

// ---------------------------------------------------------------------------
// Launch parameters: the args of strata-iq3_s-tp4.clean.json (sfnx's command line)
// ---------------------------------------------------------------------------
constexpr int ARG_MAX_CONTEXT = 262144;          // --max-context 262144
constexpr int ARG_SPEC_K = 2;                    // --spec 2
constexpr int ARG_LOOKUP = 15;                   // --lookup 15
constexpr int ARG_BATCH = 1;                     // --batch 1
constexpr long long ARG_CACHE_MIB = 65536;       // --conversation-cache-mib 65536
constexpr const char* ARG_KV = "int8";           // --kv int8
constexpr const char* ARG_LAYER_SPLIT = "auto";  // --layer-split auto (accepted; the split splits every layer)
constexpr const char* ARG_DRAFT = "mtp";         // the draft layer (FNX_DRAFT / --draft)
constexpr bool ARG_VISION = true;                // --vision
constexpr bool ARG_COUPLED_DRAFT = true;         // --coupled-draft (accepted and ignored by the split)

// ---------------------------------------------------------------------------
// Iron: the fixed stand (four modded RTX 2080 Ti; nvidia-smi 2026-12-09; the prod start's own probe lines)
// The runtime probes stay (card count against FNX_NCARD, the card checks, the P2P probe, hc_prepare's SM count):
// they validate this box against the constants and a mismatch aborts the start, but they no longer pick any value.
// ---------------------------------------------------------------------------
constexpr int IRON_CARDS = 4;                    // FNX_NCARD (static_assert in model.cpp); nvidia-smi says 4
constexpr int IRON_ARCH = 75;                    // FNX_ARCH / STRATA_SPLIT_ARCH (sm_75)
constexpr int IRON_PF_JOB = 64;                  // STRATA_SPLIT_PF_JOB
constexpr const char* IRON_CARD_NAME = "NVIDIA GeForce RTX 2080 Ti";
constexpr int IRON_SM_COUNT = 68;                // every card's multiProcessorCount (TU102)
constexpr long long IRON_VRAM_SMIB = 22528;      // nvidia-smi memory.total, MiB (the 22 GB mod)
constexpr long long IRON_VRAM_CUDA_MIN = 21400LL << 20;   // CUDA totalGlobalMem's window on this stand:
constexpr long long IRON_VRAM_CUDA_MAX = IRON_VRAM_SMIB << 20;   //   it reports 21.48 GiB beside nvidia-smi's 21.99
constexpr const char* IRON_CVD = "3,0,1,2";      // CUDA_VISIBLE_DEVICES as the server's "gpu" [3,0,1,2] exports it
constexpr const char* IRON_DEVICE_ORDER = "PCI_BUS_ID";   // CUDA_DEVICE_ORDER
// the host NUMA node each VISIBLE card sits on (sysfs numa_node of its BDF; visible order = 3,0,1,2)
constexpr int IRON_NUMA_VISIBLE[4] = {1, 0, 0, 1};
// the P2P probe's expected result in visible-index order (the prod log's P2P table: NVLink bridges on the ring edges
// 0>1, 1>2, 2>3, 3>0; the cross pairs 0>2 and 1>3 say no): engine.cu's probe must reproduce it, or the start aborts
constexpr bool IRON_P2P[4][4] = {
    /* 0 */ {false, true,  false, true },
    /* 1 */ {true,  false, true,  false},
    /* 2 */ {false, true,  false, true },
    /* 3 */ {true,  false, true,  false},
};
constexpr bool IRON_P2P_RING = true;             // peer_on: the ring's links are peers, so the rings push
constexpr bool IRON_P2P_FULLMESH = false;        // not every pair: no pushed mailboxes, no pf_peer device buffers
constexpr bool IRON_P2P_BFLY = true;             // the butterfly's partner links are all peers
// the link CLASS of every visible pair (engine.cu's ring partners come from this table, not from an index
// formula): nvidia-smi topo -m on this stand (2026-12-18), visible order 3,0,1,2 - C0=nv3, C1=nv0, C2=nv1,
// C3=nv2. NVLink NV2 (two links, ~45 GB/s each way): C0<->C1 (nv3<->nv0) and C2<->C3 (nv2<->nv1). PCIe PHB:
// C1<->C2 (nv0<->nv1, x16, NUMA0, 12-15 GB/s) and C0<->C3 (nv3<->nv2, x8, NUMA1). SYS (UPI, no P2P at all):
// C0<->C2 and C1<->C3. The class decides which pairs the sums may cross; a SYS pair has no P2P, and the
// probe's expected answer IRON_P2P is exactly this table's non-SYS view - asserted below, and the live
// cudaDeviceCanAccessPeer probe must reproduce IRON_P2P (engine.cu) or the start aborts.
enum : int { IRON_LINK_SYS = 0, IRON_LINK_X8 = 1, IRON_LINK_X16 = 2, IRON_LINK_NVLINK = 3 };
constexpr int IRON_LINK[4][4] = {
    /* 0 */ {IRON_LINK_SYS,      IRON_LINK_NVLINK, IRON_LINK_SYS,      IRON_LINK_X8     },
    /* 1 */ {IRON_LINK_NVLINK,   IRON_LINK_SYS,    IRON_LINK_X16,      IRON_LINK_SYS    },
    /* 2 */ {IRON_LINK_SYS,      IRON_LINK_X16,    IRON_LINK_SYS,      IRON_LINK_NVLINK },
    /* 3 */ {IRON_LINK_X8,       IRON_LINK_SYS,    IRON_LINK_NVLINK,   IRON_LINK_SYS    },
};
inline const char* iron_link_name(int cls) {
    return cls == IRON_LINK_NVLINK ? "nvlink" : cls == IRON_LINK_X16 ? "x16" : cls == IRON_LINK_X8 ? "x8" : "sys";
}
constexpr bool iron_link_agrees_with_p2p() {   // the two tables are one topology seen twice
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if ((IRON_LINK[i][j] != IRON_LINK_SYS) != IRON_P2P[i][j]) return false;
    return true;
}
static_assert(iron_link_agrees_with_p2p(), "IRON_LINK and IRON_P2P must agree: a SYS pair is a no-peer pair");

// ---------------------------------------------------------------------------
// Model: the GGUF's geometry and knobs (read from the file's own metadata on 2026-12-09). The load-time checks in
// model.cpp compare every one of these against the GGUF and abort on a different model; the split's working geometry
// constants are model.hpp's own N, D, LR, NL, ..., held equal to these by a static_assert in model.cpp.
// ---------------------------------------------------------------------------
constexpr const char* MODEL_ARCH = "qwen4exp";   // general.architecture
constexpr int MODEL_N = 2560;                    // qwen4exp.embedding_length                 (N)
constexpr int MODEL_HC = 4;                      // qwen4exp.hyper_connection.count           (HC)
constexpr int MODEL_D = 10240;                   // N * HC
constexpr int MODEL_LR = 320;                    // qwen4exp.hyper_connection.low_rank        (LR)
constexpr int MODEL_NL = 48;                     // qwen4exp.block_count                      (NL)
constexpr int MODEL_NEXP = 512;                  // qwen4exp.expert_count                     (NEXP)
constexpr int MODEL_TOPK = 10;                   // qwen4exp.expert_used_count                (TOPK)
constexpr int MODEL_FF = 640;                    // qwen4exp.expert_feed_forward_length       (FF)
constexpr int MODEL_FF_SH = 640;                 // qwen4exp.expert_shared_feed_forward_length (FF_SH)
constexpr int MODEL_NKH = 16;                    // qwen4exp.ssm.group_count                  (NKH)
constexpr int MODEL_NVH = 48;                    // qwen4exp.ssm.time_step_rank               (NVH)
constexpr int MODEL_HS = 128;                    // qwen4exp.ssm.state_size                   (HS)
constexpr int MODEL_NQH = 24;                    // qwen4exp.attention.head_count             (NQH)
constexpr int MODEL_NKVH = 2;                    // qwen4exp.attention.head_count_kv          (NKVH)
constexpr int MODEL_HD = 256;                    // qwen4exp.attention.key_length and value_length (HD)
constexpr int MODEL_NROT = 64;                   // qwen4exp.rope.dimension_count             (NROT)
constexpr int MODEL_VOCAB = 248320;              // token_embd.weight / output.weight rows
constexpr double MODEL_EPS = 9.999999974752427e-07;   // qwen4exp.attention.layer_norm_rms_epsilon
constexpr double MODEL_ROPE_BASE = 10000000.0;   // qwen4exp.rope.freq_base
constexpr int MODEL_CTX_TRAIN = 262144;          // qwen4exp.context_length
constexpr int MODEL_FULL_ATT_INTERVAL = 4;       // qwen4exp.full_attention_interval
constexpr int MODEL_CONV_KERNEL = 4;             // qwen4exp.ssm.conv_kernel
constexpr int MODEL_PLE_EOS = 248044;            // qwen4exp.ple.eos_token_id
constexpr int MODEL_PLE_IMAGE = 248056;          // qwen4exp.ple.image_token_id

// ---------------------------------------------------------------------------
// The drift gate
// ---------------------------------------------------------------------------
// A pinned environment variable: kind 0 compares text exactly, 1 a whole number, 2 a finite number. required: the
// variable must be present and match (the stand's CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER); the others may be absent
// (this header's value is used) but must match when the server passes one. as_str is the canonical text written back
// into the environment after the check.
struct EnvPin {
    const char* name;
    int kind;
    const char* as_str;
    long long as_int;
    double as_num;
    bool required;
};
#define STAT_PIN_S(nm, s)     { nm, 0, s, 0, 0.0, false }
#define STAT_PIN_R(nm, s)     { nm, 0, s, 0, 0.0, true }
#define STAT_PIN_I(nm, v, s)  { nm, 1, s, (long long)(v), 0.0, false }
#define STAT_PIN_D(nm, v, s)  { nm, 2, s, 0, (double)(v), false }

inline const EnvPin* env_pins(int& count) {
    static const EnvPin pins[] = {
        STAT_PIN_I("FNX_MAX_CTX", MAX_CTX, "262144"),
        STAT_PIN_S("FNX_ARENA", "0"),
        STAT_PIN_S("FNX_EXPERT_RAM_GIB", "off"),
        STAT_PIN_D("FNX_VRAM_RESERVE_GIB", VRAM_RESERVE_GIB, "6"),
        STAT_PIN_S("FNX_PF_GDN_CHUNK", "0"),
        // FNX_SPEC_DRAFTS, FNX_DRAFT_ADAPT and FNX_LOOKUP_W are deliberately NOT pins in this branch: the drafter
        // sweep needs them per restart, not per build. Range-checked in stat::drafter() and printed at start.
        STAT_PIN_I("FNX_PF_ROWS", PF_ROWS, "4096"),
        STAT_PIN_I("FNX_CPU_THREADS", CPU_THREADS, "12"),
        STAT_PIN_I("FNX_CPU_MOE", CPU_MOE, "0"),
        STAT_PIN_I("FNX_PF_PASS", PF_PASS, "4"),
        STAT_PIN_I("FNX_PF_ATT_PIECES", PF_ATT_PIECES, "8"),
        STAT_PIN_I("FNX_BATCH_FIXED", BATCH_FIXED, "2"),
        STAT_PIN_I("FNX_RR_BF16", RR_BF16, "1"),
        STAT_PIN_I("FNX_HC640", HC640, "1"),
        STAT_PIN_I("FNX_HC_SPLIT", HC_SPLIT, "1"),
        STAT_PIN_S("FNX_HC_PROFILE", "1"),
        STAT_PIN_S("FNX_BATCH_STATS", "1"),
        STAT_PIN_S("FNX_KV8", "1"),
        // FNX_LOAD_PIPE: the page-locked place chain (load_pipe.hpp, model.cpp). Measured 2026-12-15 on the live
        // box: placed 20.7 -> 10.1 s, loaded 42.3 -> 31.5 s, text and first-token logits pins identical (19 rows).
        // Pinned on: this build has no other place chain, and an arm that wants the old one wants a different image.
        STAT_PIN_S("FNX_LOAD_PIPE", "1"),
        STAT_PIN_I("FNX_PEER", PEER, "1"),
        STAT_PIN_I("FNX_CACHE_SLOTS", CACHE_SLOTS, "32"),
        STAT_PIN_I("FNX_PARK_MIN", PARK_MIN, "2048"),
        STAT_PIN_I("FNX_PARK_GAIN", PARK_GAIN, "512"),
        STAT_PIN_S("STRATA_PF_FUSED", STRATA_PF_FUSED),
        STAT_PIN_S("STRATA_SM75_PERF", STRATA_SM75_PERF),
        STAT_PIN_S("STRATA_BF16_TC", STRATA_BF16_TC),
        STAT_PIN_S("STRATA_SELECT_SIMT", STRATA_SELECT_SIMT),
        STAT_PIN_S("STRATA_SPEC_DEPTH", STRATA_SPEC_DEPTH),
        STAT_PIN_S("STRATA_ROUTE_TAIL_SKIP", STRATA_ROUTE_TAIL_SKIP),
        STAT_PIN_R("CUDA_VISIBLE_DEVICES", IRON_CVD),
        STAT_PIN_R("CUDA_DEVICE_ORDER", IRON_DEVICE_ORDER),
    };
    count = (int)(sizeof pins / sizeof pins[0]);
    return pins;
}

// Compare what the environment gave us against the constants; a disagreement is a big, loud error naming each one.
// Then write the canonical strings back so every reader in the process - including the shared libraries' STRATA_*
// getenv sites the split does not edit - resolves to exactly these values.
inline void enforce_static_config() {
    int npins = 0;
    const EnvPin* pins = env_pins(npins);
    std::string bad;
    for (int i = 0; i < npins; ++i) {
        const EnvPin& p = pins[i];
        const char* v = std::getenv(p.name);
        if (!v) {
            if (p.required)
                bad += std::string("  ") + p.name + ": not set; this build pins the stand to " + p.name + "=" + p.as_str + "\n";
            continue;
        }
        bool ok;
        if (p.kind == 0) ok = std::strcmp(v, p.as_str) == 0;
        else if (p.kind == 1) {
            long long x = 0;
            ok = fnx::parse_whole(v, x) && x == p.as_int;
        } else {
            double x = 0;
            ok = fnx::parse_number(v, x) && x == p.as_num;
        }
        if (!ok)
            bad += std::string("  ") + p.name + "=" + v + " was passed, but this build is compiled with " + p.name + "=" + p.as_str + "\n";
    }
    if (!bad.empty())
        throw std::runtime_error("CONFIG DRIFT: the environment disagrees with this build's static parameters "
                                 "(src/static_params.hpp, from terminal/strata-iq3_s-tp4.clean.json):\n" + bad +
                                 "refusing to start: rebuild with new constants or fix the environment; the values must not change silently.");
    for (int i = 0; i < npins; ++i)
#if defined(_WIN32)
        _putenv_s(pins[i].name, pins[i].as_str);
#else
        ::setenv(pins[i].name, pins[i].as_str, 1);
#endif
    std::fprintf(stderr, "sfnx: static build: %d environment parameters and the command line match src/static_params.hpp; "
                         "their values are compile-time literals\n", npins);
    // the sweep build's one exception, said out loud: the drafter's four numbers come from the environment now, and
    // a bad value (non-integer, or outside the window's shape) stopped the start above, before any GPU work.
    const Drafter& d = drafter();
    std::fprintf(stderr, "sfnx: SWEEP build, drafter knobs are run-time: FNX_SPEC_DRAFTS=%d (window cap, 1..%d), "
                         "FNX_LOOKUP_W=%d (0 walks the whole context), FNX_LOOKUP_MIN=%d, FNX_DRAFT_ADAPT=%d; "
                         "everything else above stays compile-time\n",
                 d.spec_drafts, DRAFT_K_MAX, d.lookup_w, d.lookup_min, d.draft_adapt);
    std::fflush(stderr);
}

// The command line's turn: called from sfnx's parse_args; a passed value that differs from the constant is drift and
// ends the start (parse_args' caller prints it and exits 2, before any GPU work).
inline void arg_pin_int(const char* what, long long got, long long want) {
    if (got != want)
        throw std::runtime_error(std::string("CONFIG DRIFT: ") + what + " " + std::to_string(got) +
                                 ", but this build is compiled with " + std::to_string(want) +
                                 " (src/static_params.hpp): refusing to start");
}
inline void arg_pin_str(const char* what, const std::string& got, const char* want) {
    if (got != want)
        throw std::runtime_error(std::string("CONFIG DRIFT: ") + what + " " + got +
                                 ", but this build is compiled with " + what + " " + want +
                                 " (src/static_params.hpp): refusing to start");
}
inline void arg_pin_flag(const char* what, bool given, bool want) {
    if (given != want)
        throw std::runtime_error(std::string("CONFIG DRIFT: ") + what + (given ? " was given" : " was NOT given") +
                                 ", but this build is compiled expecting " + (want ? "it given" : "it absent") +
                                 " (src/static_params.hpp): refusing to start");
}

}  // namespace stat
}  // namespace fnx
