// src/lookup.hpp - the prompt-lookup drafts: the tokens that followed an earlier occurrence of the context's last
// LOOKUP_N tokens. Which earlier occurrence to take is one setting, and it is the whole difference between a short
// proposal and a long one:
//
//   FNX_LOOKUP_W (default 1)  how many earlier matches the backward scan looks at before it settles.
//     1 (the default, exactly what the engine has always done): the most recent match only, and the scan stops at the
//       first LOOKUP_N-gram it finds even when that match's continuation disagrees with d1. A recent match is short
//       by construction: little follows it inside the context, which is why prod's lookup rounds offer about 3 drafts
//       (852 rounds / 103 lookup rounds / 1702 drafts offered on a 138k-token conversation: ~2 a round).
//     2..N: the N most recent matches that pass the d1 filter, the longest backward extension of them wins.
//     0: every earlier match, the longest wins (a tie goes to the most recent). The scan then always walks the whole
//       context: measured on this box 0.5 ns a token, 33 us at 65k, 64 us at 131k, 142 us at 262k, on the host thread
//       between two windows (a round is 15.4 ms at MTP K=2, so the worst case is under 1% of it).
//
// What a window costs grows with the rows it OFFERS (the note that used to sit above this function: 8 rows ~20 ms,
// 16 rows ~34 ms), so a longer match only pays when it stands. The batch path already trims what it offers to what
// stood before (BatchDecoder::draft_next's reach_of()); the session path offers all of it.
//
// Off the engine's headers on purpose: the CPU unit test src/split/tools/lookup_test.cpp builds this file alone,
// with a brute-force oracle, no CUDA, no model, no cards.
#pragma once

#include <vector>

namespace fnx {

constexpr int LOOKUP_N = 3;                 // n-gram length of the lookup drafts
constexpr int LOOKUP_MIN = 3;               // the fewest lookup drafts a round offers
constexpr int LOOKUP_IMAGE_TOK = 1 << 30;   // an image cell is never a draft (Engine::IMAGE_TOK)

// FNX_LOOKUP_W (env.hpp's env_int: a value that is not a whole number is an error naming the variable, and a negative
// value reads as 0). Read every round: one getenv and a parse against a 15 ms window
int lookup_w();

// the drafts of the next window over ctx: the tokens after an earlier occurrence of ctx's last LOOKUP_N tokens whose
// first token is d1 (d1 < 0: whatever it is), as many as the two places agree backwards, LOOKUP_MIN..lk; none when
// lk is 0 or negative (a negative lk used to reach the slice below as a negative length and throw) or nothing matches.
// w overrides FNX_LOOKUP_W (the unit test passes it; the engine does not).
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1, int w);
inline std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1) {
    return lookup_drafts(ctx, lk, d1, lookup_w());
}

}  // namespace fnx
