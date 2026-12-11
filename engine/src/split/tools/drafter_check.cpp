// engine/src/split/tools/drafter_check.cpp - print the drafter knobs of this build, as the engine reads them.
//
// The split-sweep branch reads FNX_SPEC_DRAFTS / FNX_LOOKUP_W / FNX_LOOKUP_MIN / FNX_DRAFT_ADAPT at run time,
// with a range gate against the window's shape (MAXT rows: one verified row plus at most 15 drafts). Production
// cannot be exercised for that gate without four free cards, and arm_preflight.py hides the cards on purpose, so
// it stops on the CUDA pins before the knobs are read. This tool is the small piece that can be run anywhere:
// no CUDA, no model, no GPU. It reads the same header the engine does and reports the same thing the engine prints.
//
//   drafter_check                      the defaults this build was configured with
//   FNX_SPEC_DRAFTS=16 drafter_check   the refusal, with the range it names
//
// Exit 0 when the knobs resolve, 1 when the build refuses them: `for v in 0 1 4 6 15 16 x; do ...; done` is the
// test, and it is the only honest way to say the gate works without taking production down.

#include <cstdio>
#include <cstdlib>
#include <exception>

#include "static_params.hpp"

int main() {
    try {
        const fnx::stat::Drafter& d = fnx::stat::drafter();
        std::printf("ok: FNX_SPEC_DRAFTS=%d FNX_LOOKUP_W=%d FNX_LOOKUP_MIN=%d FNX_DRAFT_ADAPT=%d "
                    "(max drafts a window can hold: %d)\n",
                    d.spec_drafts, d.lookup_w, d.lookup_min, d.draft_adapt, fnx::stat::DRAFT_K_MAX);
        return 0;
    } catch (const std::exception& e) {
        std::printf("refused: %s\n", e.what());
        return 1;
    }
}
