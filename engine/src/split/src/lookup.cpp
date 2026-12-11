// src/lookup.cpp - see src/lookup.hpp. The w=1 path is the function as it stood in src/session.cpp, statement for
// statement, so the default build keeps drafting exactly what it drafted before; the longer-match rules hang off it.
#include "lookup.hpp"

#include <algorithm>

#include "env.hpp"
#include "static_params.hpp"

namespace fnx {

int lookup_w() {
    return stat::drafter().lookup_w;   // sweep build: FNX_LOOKUP_W at run time (read once, then a static), where
                                       // production compiles it as a literal
}

std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1, int w) {
    std::vector<int> r;
    if (lk <= 0 || (int) ctx.size() <= LOOKUP_N) return r;   // lk <= 0: off (a negative lk used to reach the assign below
                                                             // as a negative count and throw std::length_error)
    const size_t n0 = ctx.size() - LOOKUP_N;
    size_t best_s = 0;   // the place the drafts are read from
    int best_m = 0;      // how far back its two places agree (0: no match took the filter yet)
    int seen = 0;        // matches that took the d1 filter so far
    for (size_t s = n0; s-- > 0;)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (s + LOOKUP_N < ctx.size() && (d1 < 0 || ctx[s + LOOKUP_N] == d1)) {
                int m = LOOKUP_N;
                while (m < lk && (size_t) (m - LOOKUP_N) < s && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
                if (m > best_m) { best_m = m; best_s = s; }   // ties keep the more recent place
                if (w == 1) break;                            // the standing rule: the most recent match only
                if (w > 1 && ++seen >= w) break;              // ... or once w filtered matches were seen
            }
            if (w == 1) break;   // the standing rule stops at the first LOOKUP_N-gram, even when d1 refuses it
        }
    if (best_m > 0) {
        const int k = std::min(lk, std::max(stat::drafter().lookup_min, best_m));   // sweep build: FNX_LOOKUP_MIN at run time
        r.assign(ctx.begin() + best_s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), best_s + LOOKUP_N + k));
    }
    // an image cell is never a draft (nor anything after it)
    r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= LOOKUP_IMAGE_TOK; }), r.end());
    return r;
}

}  // namespace fnx
