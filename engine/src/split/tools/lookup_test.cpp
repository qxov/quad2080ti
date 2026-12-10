// engine/src/split/tools/lookup_test.cpp - the prompt-lookup drafts of src/lookup.hpp: which earlier place of the
// context a window's drafts are read from, under every FNX_LOOKUP_W rule, with the d1 filter, the LOOKUP_MIN floor,
// the cut at the end of the context and the image-cell rule. Three independent checks:
//   * the w=1 path against a verbatim copy of the function as it stood in src/session.cpp (the default build must
//     draft exactly what it drafted before: the regression gate),
//   * the w=0 and w=k paths against the rule written out separately from the implementation (a brute-force oracle),
//   * hand-built contexts where the most recent match and the longest match are different places, so the two rules
//     can be told apart, and 400 random contexts carrying planted repeated blocks.
// CPU only: no CUDA, no model, no cards.  Exits 1 after reporting every difference.
//   bin/split_lookup_test
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/lookup.hpp"

namespace {

using fnx::LOOKUP_IMAGE_TOK;
using fnx::LOOKUP_MIN;
using fnx::LOOKUP_N;

int fails = 0;
void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++fails;
}

void check(bool ok, const char* what) { if (!ok) fail(what); }

std::string str(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s;
}

void eq(const std::vector<int>& got, const std::vector<int>& want, const char* what) {
    if (got != want) fail(std::string(what) + ": got {" + str(got) + "} want {" + str(want) + "}");
}

// the function exactly as it stood in src/session.cpp before FNX_LOOKUP_W existed, copied statement for statement
// (its LOOKUP_N / LOOKUP_MIN / Engine::IMAGE_TOK are the same numbers as lookup.hpp's)
std::vector<int> old_lookup(const std::vector<int>& ctx, int lk, int d1) {
    std::vector<int> r;
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    for (size_t s = n0; s-- > 0;)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (s + LOOKUP_N < ctx.size() && (d1 < 0 || ctx[s + LOOKUP_N] == d1)) {
                int m = LOOKUP_N;
                while (m < lk && (size_t) (m - LOOKUP_N) < s && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
                const int k = std::min(lk, std::max(LOOKUP_MIN, m));
                r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
            }
            break;
        }
    r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= LOOKUP_IMAGE_TOK; }), r.end());
    return r;
}

// the rule as documented in lookup.hpp, written out in another style: collect every earlier place that repeats the
// last LOOKUP_N tokens (most recent first), keep the first w of them (w = 1: the first place whether or not d1 takes
// it, w = 0: all of them), drop those whose first following token is not d1, measure how far back each still agrees
// with the query's place, take the longest (a tie keeps the most recent), and hand back LOOKUP_MIN..lk tokens from
// just after it, cut by the end of ctx
std::vector<int> oracle(const std::vector<int>& ctx, int lk, int d1, int w) {
    std::vector<int> r;
    if (lk <= 0 || (int) ctx.size() <= LOOKUP_N) return r;
    const size_t n = ctx.size();
    std::vector<size_t> places;
    for (size_t s = n - LOOKUP_N; s-- > 0;) {
        bool same = true;
        for (int i = 0; i < LOOKUP_N; ++i)
            if (ctx[s + i] != ctx[n - LOOKUP_N + i]) { same = false; break; }
        if (same) places.push_back(s);
    }
    if (places.empty()) return r;
    if (w == 1) places.resize(1);
    std::vector<std::pair<int, size_t>> cands;   // (how far back it agrees, its place)
    for (size_t s : places) {
        if (!(s + LOOKUP_N < n)) continue;
        if (d1 >= 0 && ctx[s + LOOKUP_N] != d1) continue;
        int m = LOOKUP_N;
        while (m < lk && (size_t) (m - LOOKUP_N) < s &&
               ctx[s - 1 - (m - LOOKUP_N)] == ctx[n - LOOKUP_N - 1 - (m - LOOKUP_N)]) ++m;
        cands.emplace_back(m, s);
        if (w > 1 && (int) cands.size() >= w) break;
    }
    if (cands.empty()) return r;
    size_t best = 0;
    for (size_t i = 1; i < cands.size(); ++i) if (cands[i].first > cands[best].first) best = i;
    const int k = std::min(lk, std::max(LOOKUP_MIN, cands[best].first));
    r.assign(ctx.begin() + cands[best].second + LOOKUP_N,
             ctx.begin() + std::min(n, cands[best].second + LOOKUP_N + k));
    r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= LOOKUP_IMAGE_TOK; }), r.end());
    return r;
}

// a context where the most recent match and the longest match are different places:
//   0..7   10..17        the left context of the old place
//   8..10  7,8,9         the old place: 8 more tokens agree before it, 4 follow it
//   11..14 20,21,22,23   what followed the old place once
//   15..17 99,98,97      filler, so the recent place has nothing in common before it
//   18..20 7,8,9         the recent place
//   21     30            what followed the recent place once
//   22..29 10..17        the left context of the query, the same 8 tokens as 0..7
//   30..32 7,8,9         the query (ctx's last LOOKUP_N tokens)
std::vector<int> two_places() {
    std::vector<int> c;
    for (int i = 10; i <= 17; ++i) c.push_back(i);
    c.insert(c.end(), {7, 8, 9});
    c.insert(c.end(), {20, 21, 22, 23});
    c.insert(c.end(), {99, 98, 97});
    c.insert(c.end(), {7, 8, 9});
    c.push_back(30);
    for (int i = 10; i <= 17; ++i) c.push_back(i);
    c.insert(c.end(), {7, 8, 9});
    return c;
}

void hand_cases() {
    const std::vector<int> c = two_places();
    // the standing rule: the recent place, 3 drafts, and the scan stops there
    eq(fnx::lookup_drafts(c, 15, -1, 1), {30, 10, 11}, "w=1 takes the most recent place");
    eq(fnx::lookup_drafts(c, 15, -1, 1), old_lookup(c, 15, -1), "w=1 is the session.cpp function");
    // the longest rule: the old place, 11 tokens of agreement back from it, 11 drafts
    eq(fnx::lookup_drafts(c, 15, -1, 0), {20, 21, 22, 23, 99, 98, 97, 7, 8, 9, 30}, "w=0 takes the longest place");
    // w=2 looks past the recent place and still picks the longer one
    eq(fnx::lookup_drafts(c, 15, -1, 2), {20, 21, 22, 23, 99, 98, 97, 7, 8, 9, 30}, "w=2 sees past the recent place");
    // the d1 filter: d1 = 20 is what followed the OLD place; the standing rule refuses the round (the recent place is
    // followed by 30), the longer rule finds the old place
    eq(fnx::lookup_drafts(c, 15, 20, 1), {}, "w=1: d1 disagrees with the recent place, nothing drafted");
    eq(fnx::lookup_drafts(c, 15, 20, 0), {20, 21, 22, 23, 99, 98, 97, 7, 8, 9, 30}, "w=0: d1 finds the old place");
    eq(fnx::lookup_drafts(c, 15, 31, 0), {}, "w=0: no place followed by d1, nothing drafted");
    // lk is the ceiling on the drafts a round offers
    eq(fnx::lookup_drafts(c, 2, -1, 0), {30, 10}, "lk caps the drafts");
    // a LOOKUP_N match with no agreement before it still offers LOOKUP_MIN drafts
    eq(fnx::lookup_drafts({5, 4, 9, 7, 5, 4, 9}, 15, -1, 1), {7, 5, 4}, "a LOOKUP_N match offers LOOKUP_MIN drafts");
    // nothing repeats the query's LOOKUP_N tokens
    eq(fnx::lookup_drafts({1, 2, 3, 4, 5, 6}, 15, -1, 0), {}, "no earlier place, nothing drafted");
    // a long match whose place sits so near the end that the context runs out under it: 6 tokens of agreement, only
    // the 3 that follow the place are inside ctx
    eq(fnx::lookup_drafts({2, 3, 4, 2, 3, 4, 2, 3, 4}, 15, -1, 1), {2, 3, 4}, "a match is cut by the end of the context");
    // an image cell is never a draft, nor anything behind it
    const std::vector<int> img_mid = {9, 4, 5, 6, 1, LOOKUP_IMAGE_TOK, 4, 5, 6};
    eq(fnx::lookup_drafts(img_mid, 15, -1, 1), {1}, "an image cell in the drafts drops it and everything behind it");
    const std::vector<int> img_head = {9, 4, 5, 6, LOOKUP_IMAGE_TOK, 1, 1, 1, 4, 5, 6};
    eq(fnx::lookup_drafts(img_head, 15, -1, 1), {}, "an image cell at the head of the drafts empties them");
    // the settings that turn it off
    eq(fnx::lookup_drafts({1, 2}, 15, -1, 0), {}, "a context of at most LOOKUP_N tokens drafts nothing");
    eq(fnx::lookup_drafts(two_places(), 0, -1, 0), {}, "lk = 0 turns the lookup off");
    eq(fnx::lookup_drafts(two_places(), -1, -1, 0), {}, "lk < 0 turns the lookup off");
    // the drafts are a slice of ctx, and ctx does not move
    const std::vector<int> before = two_places();
    const std::vector<int> got = fnx::lookup_drafts(before, 15, -1, 0);
    check(before == two_places(), "lookup_drafts changed its context");
    check(fnx::lookup_drafts(before, 15, -1, 0) == got, "the same context drafted differently twice");
}

void env_case() {
    // a value that is not a whole number is an error naming the variable (env.hpp), not a silent 0
    ::setenv("FNX_LOOKUP_W", "many", 1);
    bool threw = false;
    try {
        fnx::lookup_drafts(two_places(), 15, -1);
    } catch (const std::runtime_error& e) {
        threw = true;
        if (std::string(e.what()).find("FNX_LOOKUP_W") == std::string::npos)
            fail(std::string("the error does not name the variable: ") + e.what());
    }
    check(threw, "FNX_LOOKUP_W with a word in it was accepted");
    ::unsetenv("FNX_LOOKUP_W");
    // unset: the standing rule
    eq(fnx::lookup_drafts(two_places(), 15, -1), fnx::lookup_drafts(two_places(), 15, -1, 1),
       "FNX_LOOKUP_W unset drafts as w=1");
    // 16 is a window of its own, and a negative value reads as 0: every earlier match
    ::setenv("FNX_LOOKUP_W", "16", 1);
    eq(fnx::lookup_drafts(two_places(), 15, -1), fnx::lookup_drafts(two_places(), 15, -1, 16),
       "FNX_LOOKUP_W=16 drafts as w=16");
    ::setenv("FNX_LOOKUP_W", "-3", 1);
    check(fnx::lookup_w() == 0, "a negative FNX_LOOKUP_W does not read as 0");
    ::unsetenv("FNX_LOOKUP_W");
    check(fnx::lookup_w() == 1, "FNX_LOOKUP_W unset does not read as 1");
}

void random_cases() {
    std::mt19937 g(20261208u);
    int checked = 0, drafted = 0, longest_wins = 0;
    for (int t = 0; t < 400 && !fails; ++t) {
        const int alpha = 3 + (int) (g() % 14), len = 40 + (int) (g() % 300);
        std::vector<int> ctx;
        for (int i = 0; i < len; ++i) ctx.push_back((int) (g() % (size_t) alpha));
        if (t % 7 == 0 && ctx.size() > 8) ctx[ctx.size() / 3] = (int) (LOOKUP_IMAGE_TOK + g() % 4);
        if (t % 2 == 0) {
            // copy the tail of the context (the query's own LOOKUP_N tokens are its last three) to an earlier place,
            // so the longest match is planted while a coincidental LOOKUP_N match near the end stays the recent one
            const int bl = 6 + (int) (g() % 20);
            const size_t tail = ctx.size() - bl;
            if (tail > (size_t) bl * 2) {
                const size_t a = g() % (tail - bl);
                for (int i = 0; i < bl; ++i) ctx[a + i] = ctx[tail + i];
            }
        } else {
            // a block repeated somewhere inside the context: matches that the query does not share
            const int bl = 6 + (int) (g() % 20);
            if ((size_t) bl * 2 + 1 < ctx.size()) {
                std::vector<int> blk;
                for (int i = 0; i < bl; ++i) blk.push_back((int) (g() % (size_t) alpha));
                const size_t a = g() % (ctx.size() / 2), b = ctx.size() / 2 + g() % (ctx.size() / 2 - bl);
                for (int i = 0; i < bl; ++i) {
                    ctx[a + i] = blk[i];
                    if (b + i < ctx.size()) ctx[b + i] = blk[i];
                }
            }
        }
        for (const int lk : {1, 2, 3, 5, 15, 20})
            for (const int d1 : {-1, (int) (g() % (size_t) alpha), 999999})
                for (const int w : {1, 2, 3, 7, 0}) {
                    const std::vector<int> got = fnx::lookup_drafts(ctx, lk, d1, w);
                    const std::vector<int> want = oracle(ctx, lk, d1, w);
                    ++checked;
                    if (got != want) {
                        fail("random case " + std::to_string(t) + " lk=" + std::to_string(lk) +
                             " d1=" + std::to_string(d1) + " w=" + std::to_string(w) + ": got {" + str(got) +
                             "} want {" + str(want) + "} ctx {" + str(ctx) + "}");
                        break;
                    }
                    check((int) got.size() <= std::max(lk, 0), "a random case offered more than lk drafts");
                    for (int x : got) check(x < LOOKUP_IMAGE_TOK, "a random case kept an image cell");
                    if (!got.empty()) ++drafted;
                    if (w == 1) {
                        const std::vector<int> old = old_lookup(ctx, lk, d1);
                        if (got != old) {
                            fail("w=1 differs from the session.cpp function: {" + str(got) + "} vs {" + str(old) +
                                 "} ctx {" + str(ctx) + "}");
                            break;
                        }
                        if (fnx::lookup_drafts(ctx, lk, d1, 0).size() > got.size()) ++longest_wins;
                    }
                }
    }
    std::printf("lookup_test: %d drafts compared against the oracle, %d of them non-empty, the longer rule drafted "
                "more in %d of the w=1 rounds\n", checked, drafted, longest_wins);
    check(drafted > 0, "the random contexts never matched: the test would prove nothing");
    check(longest_wins > 0, "the longer rule never won on random contexts: the test would prove nothing");
}

}  // namespace

int main() {
    env_case();      // first: it sets and unsets FNX_LOOKUP_W around the calls that read it
    hand_cases();
    random_cases();
    std::printf("lookup_test: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
