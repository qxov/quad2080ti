// src/load_trace.hpp - FNX_LOAD_TRACE=1: honest timers for every phase of a start, from the process's own beginning
// to the end of the warm-up. Before this file the whole load said three numbers (weights read, placed, loaded), and
// everything else was arithmetic between them; that is how conv::convert, the MTP unpack, the card threads and the
// warm-up were sized in the load notes. Now each phase says its own.
//
// One line per phase, always the same shape, so a log greps and two starts diff:
//     fnx: T <NN> <name> <ms> (<extra>)
// A phase that did not run says so in the same shape ("skipped" stands where the number is), and report_missing()
// prints the phases that never reported, so every start with the switch on prints all fifteen lines:
//     fnx: T <NN> <name> skipped (<why>)
// Every other number is the phase's own duration; the ONE exception is a name ending in ".start" (phase 2 and 6's
// pair), whose number is the time since the process start, so the phases can be laid out on one axis.
//
// With the switch off (the default) none of this runs: FNX_TRACE / FNX_TRACE_SUB check trace::on() themselves, so
// the clock read, the strings and the line are never built, and on() is a function-local static const - one getenv
// for the whole process, not one per phase. Nothing in here allocates, takes a lock, or changes what a phase does.
//
// Not pinned in static_params.hpp: like the other measurement switches (FNX_ROUTE_TRACE, FNX_BATCH_STATS' old life),
// it is a debugging switch, and the numbers it prints change nothing.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>

#include "env.hpp"

namespace fnx {
namespace trace {

// The phases in load order. The name each number carries is phase_name()'s, and it is the same name a skipped line
// names, so the set of lines does not depend on which arms of the load ran.
enum Phase : int {
    PH_HEADER = 1,        // process start -> the shards' headers and tensor tables are read (before convert_small_tensors)
    PH_CONVERT = 2,       // conv::convert of the dense/small tensors: start/finish, job count, GiB in and out
    PH_MLOCK = 3,         // the token embedding and the PLE table read into RAM and page-locked (memlock.hpp)
    PH_AUTOCAP = 4,       // the cards' first free-VRAM probe and the expert auto-cap (its promotions and offloads)
    PH_GROUP1 = 5,        // the Stager's first group of layer tensors is in its buffer (the place chain can start)
    PH_PLACE = 6,         // the place chain, per card: start/finish and how many of its layers went straight by DMA
    PH_EXPERT_CACHE = 7,  // the ExpertCache of one card: pools allocated, slots filled, tables put on the card
    PH_CACHE_TAIL = 8,    // the madvise/posix_fadvise tail that drops the GGUF's pages (FNX_KEEP_CACHE=1: skipped)
    PH_MTP_PARSE = 9,     // the draft layer's dense.bin/dense.txt mapped and experts.bin unpacked (FNX_MTP_THREADS)
    PH_MTP_PLACE = 10,    // the draft layer placed on the cards
    PH_ENGINE = 11,       // Engine's ctor: the P2P probe, every card's buffers, the prompt stages, the K/V pool
    PH_WARM_PREFILL = 12, // warm_graphs(): the prompt path's chunks
    PH_WARM_VERIFY = 13,  // warm_graphs(): the verify windows T = 1 .. FNX_WARM_MAXT
    PH_WARM_DRAFT = 14,   // warm_graphs(): the draft windows, step() over 1..lanes, the batched precapture
    PH_TOTAL = 15,        // the process start to the "loaded in" line: what the front end waits for
};
constexpr int PH_FIRST = PH_HEADER;
constexpr int PH_LAST = PH_TOTAL;

inline const char* phase_name(int id) {
    static const char* const names[] = {
        "?",
        "process.gguf_header",     // 1
        "gguf.convert",            // 2
        "tables.mlock",            // 3
        "experts.vram_autocap",    // 4
        "stager.first_group",      // 5
        "cards.place",             // 6
        "cards.expert_cache",      // 7
        "gguf.cache_tail",         // 8
        "mtp.parse",               // 9
        "mtp.place",               // 10
        "engine.ctor",             // 11
        "warm.prefill",            // 12
        "warm.verify",             // 13
        "warm.draft_step",         // 14
        "load.total",              // 15
    };
    return (id >= PH_FIRST && id <= PH_LAST) ? names[id] : "?";
}

// the switch, read once for the process. A non-numeric value is the usual error naming the variable.
inline bool on() {
    static const bool v = env_flag("FNX_LOAD_TRACE");
    return v;
}

// The process's own start. Dynamic initialization runs before main, so this is as near the exec as a value the
// engine can hold without a linker trick; everything from _start to here (the loader mapping the binary, the C++
// runtime's own init) is below what the phases measure and is what phase 1 minus the loader's part leaves over.
inline const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

// ms between two points (now by default)
inline double ms_since(const std::chrono::steady_clock::time_point& a,
                       const std::chrono::steady_clock::time_point& b = std::chrono::steady_clock::now()) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
inline double ms_from_start(const std::chrono::steady_clock::time_point& b = std::chrono::steady_clock::now()) {
    return ms_since(t0, b);
}

// which phases have said their line, so report_missing() can name the rest
inline std::atomic<unsigned long long>& seen() {
    static std::atomic<unsigned long long> s{0};
    return s;
}

inline void say(int id, const char* sub, double ms, const char* fmt, va_list ap) {
    char extra[512];
    std::vsnprintf(extra, sizeof extra, fmt, ap);
    if (sub)
        std::fprintf(stderr, "fnx: T %02d %s.%s %.1f (%s)\n", id, phase_name(id), sub, ms, extra);
    else
        std::fprintf(stderr, "fnx: T %02d %s %.1f (%s)\n", id, phase_name(id), ms, extra);
    std::fflush(stderr);
    seen().fetch_or(1ull << (id - 1));
}

// one phase's line (its duration, then what it measured)
inline void phase(int id, double ms, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    say(id, nullptr, ms, fmt, ap);
    va_end(ap);
}
// the same phase seen per card / per piece: the name gets a suffix, and the phase counts as reported
inline void phase_sub(int id, const char* sub, double ms, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    say(id, sub, ms, fmt, ap);
    va_end(ap);
}
// per card: the suffix is "c<card>_<what>", built inside the function, so a call site needs no buffer of its own
inline void phase_card(int id, int card, const char* what, double ms, const char* fmt, ...) {
    char sub[32];
    std::snprintf(sub, sizeof sub, "c%d_%s", card, what);
    va_list ap;
    va_start(ap, fmt);
    say(id, sub, ms, fmt, ap);
    va_end(ap);
}
// a phase this start does not have
inline void skipped(int id, const char* why) {
    std::fprintf(stderr, "fnx: T %02d %s skipped (%s)\n", id, phase_name(id), why);
    std::fflush(stderr);
    seen().fetch_or(1ull << (id - 1));
}

// the phases that never reported, in load order: call it once the load is over, so the line set is complete
inline void report_missing() {
    if (!on()) return;
    const unsigned long long s = seen().load();
    for (int id = PH_FIRST; id <= PH_LAST; ++id)
        if (!(s & (1ull << (id - 1))))
            skipped(id, "this start never reached it");
}

}  // namespace trace
}  // namespace fnx

// A phase line, or nothing at all with FNX_LOAD_TRACE off: the if is in the macro, so the extra arguments are not
// even evaluated. `ms` is the phase's duration; the rest is a printf format and its arguments for the parentheses.
#define FNX_TRACE(id, ms, ...)                                        \
    do { if (::fnx::trace::on()) ::fnx::trace::phase((id), (ms), __VA_ARGS__); } while (0)
#define FNX_TRACE_SUB(id, sub, ms, ...)                               \
    do { if (::fnx::trace::on()) ::fnx::trace::phase_sub((id), (sub), (ms), __VA_ARGS__); } while (0)
// the same, for a phase reported per card: the line's name ends in ".c<card>_<what>"
#define FNX_TRACE_CARD(id, card, what, ms, ...)                       \
    do { if (::fnx::trace::on()) ::fnx::trace::phase_card((id), (card), (what), (ms), __VA_ARGS__); } while (0)
