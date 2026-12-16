# `FNX_WARM_DEFER=1` — the warm-up off the road to READY (2026-12-16)

Branch base `1048d48b7` (worktree `WT-WARM`), image
`WT-WARM/build/src/split/strata-split-4`, md5 `d7b85e5f9768341c697dccc903589ec6`.

## What the switch does

With the switch off (the default) a start warms everything before it says anything: `Server`'s constructor calls
`Engine::warm_graphs()` and only then does the process print `sfnx: loaded in ...`, `INFO` and `READY`. Measured on
this box with `FNX_LOAD_TRACE=1` (the prod image, md5 `82aa54299f9d67c57acc4716bafcdda0`):

```
T 12 warm.prefill    1173 ms
T 13 warm.verify      422 ms
T 14 warm.draft_step  916 ms
T 15 load.total     29419 ms      ->  engine ready 30711, httpd listening 30805, first /health 200 30810
```

With `FNX_WARM_DEFER=1` the warm-up is cut at a phase boundary that already exists in the code:

* `Engine::warm_prompt()` — phase 12, the prompt path's 1100-token read and every lane's rotary table — stays where it
  was, inside the `Server` constructor (`tools/sfnx.cpp:611`), before `loaded in` / `INFO` / `READY`;
* `Engine::warm_windows()` — phases 13 and 14, the verify / draft / step / batched-window graphs — runs on a detached
  thread started right after `READY` (`tools/sfnx.cpp:1360`), and prints one line when it ends:
  `fnx: warm: deferred, finished in <ms>`.

The front end blocks until the engine's `READY` line (`serve/server.py:982`, `:1386`: an engine is not alive before
READY), so READY is exactly the readiness signal, and it comes about `T13 + T14` (measured 1.34 s) earlier. The window
graphs that were not waited for are captured by the background thread or, if a request got there first, on first
sight — which is what a start with no warm-up at all does. For prod's `--batch 1` the deferred half is mostly the
`verify_rows` captures of 2..MAXT rows on one lane: the speculative windows the requests actually use.

## What serializes requests today (the anchor)

There is no mutex, no "engine busy" flag and no session queue. What serializes requests is that **one thread calls the
engine**: `Server::run()` (`engine/src/split/tools/sfnx.cpp:1150`) does every decoding window (`decode_step`), every
prompt read (`solo` / `admit` → `Session::read` / `Session::generate` → `Engine::step` / `prefill` / `verify_rows`),
every `park` / `unload` / `reload`, the `upkeep()` pass and the route counters — all on the process's main thread. The
only other thread of the process, the stdin reader (`tools/sfnx.cpp:1370`), never touches the engine: it queues lines
and sets the `STOP` / `BSTOP` / `BYIELD` atomics (`tools/sfnx_input.hpp:37`) that the engine path polls from inside its
own calls. Inside one call the engine fans its cards out to its pool threads (`CardPool`,
`engine/src/split/src/engine_common.cu:97`) and does card 0's work on the caller. "One caller at a time" is the
invariant everything rests on: the lanes (`cur_`, `pos_`, `history_`), the window tags, the per-window page-locked
buffers (`Engine::h_`) and the graph slots have no locks of their own.

## What the warm thread takes

That invariant is now written down: `Engine::engine_guard()` returns the nested `Engine::Gate`
(`engine/src/split/src/engine.hpp:177-188`; its state — `eng_mu_`, `eng_cv_`, `warm_claimed_`, `warm_running_`,
`warm_abort_` — is at `engine.hpp:404-408`):

* `Server::run()` takes the gate around every unit of engine work: `upkeep()` (`sfnx.cpp:1161`), the idle
  `decode_step()` (`:1164`), `admit()` / `solo()` (`:1194-1195`) and the interleaved window (`:1198`). It is dropped
  while `in.next()` waits for a line — that is the gap the warm-up runs in. Work nested inside a unit (the prompt
  read's `progress()` callback running `decode_step()`, `make_room()` parking a lane) needs no second take, so the
  mutex is never nested;
* `Engine::warm_windows_deferred()` (`engine/src/split/src/engine_common.cu:487`) takes the same gate before it starts
  and holds it to the end of the warm-up, so a request and the warm-up are never inside the engine together.

Two rules make that safe, and both come from what a warm-up does to the engine:

* **the warm-up goes first.** Its first act is `use_lane(0); reset()` and its last is a `reset()` of every lane, so it
  may only touch lanes no conversation has used yet. `warm_defer_start()` (`engine_common.cu:354`) claims the gate in
  the `Server` constructor, before READY, so no request unit can enter the engine before the warm-up has had its turn;
* **the warm-up gives way.** `engine_guard(true)` — the request path — raises `warm_abort_`, and the warm-up stops at
  its next pass boundary: between two `verify`/`commit`, `draft`, `step` or `verify_rows`/`commit_rows` calls, never
  inside a window. It then still runs its trailing per-lane reset, so it leaves every lane empty exactly as a finished
  warm-up does, and says `fnx: warm: the deferred warm-up gave way to a live request; ...`.

Failure keeps its old shape. A throw out of `warm_windows()` is not caught by `warm_windows_deferred()`: the gate is
left held (nothing starts a request on an engine whose state is unknown) and the thread's caller in `sfnx.cpp:1365`
runs the same `fail(ex)` a warm-up failure runs today — `ERR <why>` on stdout, `sfnx: failed: <why>` on stderr,
`_Exit(1)` — which is how the prod log's `sfnx: failed: prefill: ring error 2` ended a start. Shutdown: the thread is
detached and the process leaves through `_Exit()` as it always did (the stdin reader thread already works this way), so
nothing is joined and nothing can hang; `warm_defer_stop()` (`engine_common.cu:361`) only asks a running warm-up to
stop asking for GPU work once `srv.run()` returns.

## Why phase 12 is not deferred

cuBLAS is used only by the prompt path (`src/split/src/prefill.cu`; its handle at `prefill.cu:339`, and no
`cublasSetWorkspace` anywhere in the tree), and cuBLAS takes its workspace for the thread that first calls it. Running
the prompt read on the warm-up thread would put a second set of workspaces in VRAM — device memory the warm-up does not
allocate today — and would not warm the workspaces the requests then use. Phases 13 and 14 go through no cuBLAS, so
those are what moves off the critical path. The thread does card 0's work itself and `CardPool::run` sets the caller's
device, so no device state is shared between the two threads.

## What is proven offline

* `probes/q20c` (host only; the real `gguf.cpp` / `load_pipe.hpp`; shard1
  `Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`) — the load path this branch shares
  with prod did not move:
  ```
  PLAN mode: cases=72 run-twice-equal=72 baseline-equal=72
  Q8 mode: tensors=303 sliced=303 q8_0=303 gather_equal=303 cols_equal=303 split_equal=303  digest old=781319a0bce37a77 new=781319a0bce37a77
  EXPERTS mode: cases=120 byte-identical=120
  ```
  (`--mode plan --tries 6`; `--mode q8`; `--mode experts --layers 0,1,2,13,47 --card 0 --ncard 4`, exit 0 each)
* `probes/q20m` (host only; the real `mtp_experts.hpp` unpack over `Strata-data/mtp/rt/experts.bin`, threads 1/8/16):
  ```
  MTP mode: cases=3 byte-identical=2 hashes-equal=1
  ```
* the drift gate:
  ```
  exe constants: .../WT-WARM/engine/src/split/src/static_params.hpp pins 30 environment parameters and 3 launch arguments
  check-only: this config would start the exe without CONFIG DRIFT
  ```
  `static_params.hpp` is untouched: `FNX_WARM_DEFER` is a runtime switch outside the `env_pins()` table, like
  `FNX_LOAD_TRACE` and `FNX_WARM_MAXT`;
* the build: `make -j4 strata-split-4` ends `EXIT=0`. No warning names the changed files except the pre-existing
  `sfnx.cpp(827): #550-D: variable "acc_say" was set but never used`, which is in the untouched `FNX_BATCH_STATS` block.

None of that runs a card: the gates say the load and unpack bytes are unchanged. They say nothing about the window
graphs, about the gate under load, or about timing.

## What the live window has to show

1. order: `[boot] first /health 200` **before** `fnx: T 13 warm.verify` and `fnx: T 14 warm.draft_step`, and both of
   those plus `fnx: warm: deferred, finished in <ms>` after `READY`;
2. the win: `loaded in` and `first /health 200` down by about the deferred 1.3 s;
3. the pins: text pin `008c0210046d79855850f77bdd639a30` and first-token logit pin `4e046432d4afa92aca513ad26b610f4c`
   byte-identical to the standing image (the deferred half captures the same graphs, in the same order, on the same
   lanes, so nothing about what a window computes changes);
4. the gate under a real request: if a request arrives while the warm-up runs, its first window waits for the current
   pass, the `gave way` line appears, and that request pays the captures the warm-up did not reach — read its
   `sfnx: slot 0: ... prompt ... in ... ms` against the baseline;
5. the deferred warm-up actually finishes on an idle engine (`finished in` close to the old `T13+T14`, not a `gave way`
   line), and VRAM after it matches the baseline's: the `sfnx: loaded in ...` line now prints free VRAM and free K/V
   positions *before* the window graphs exist, so its numbers are expected to read higher than the baseline's by what
   those graphs take; the engine's own VRAM after `warm: deferred, finished in` must be the same as the baseline's at
   the same point.

## Risks

* A request that arrives during the deferred warm-up waits for the pass in flight (tens of ms for a verify window, up
  to a few hundred ms for a 16-row `verify_rows` capture), plus the trailing lane resets. That is the price of READY
  being early; it shows as a slow first token, not a failure.
* If requests keep holding the gate, the warm-up may give way before finishing and then never returns: the engine runs
  with captures on first sight — slower windows, same bytes. It runs once, so it can never touch a lane that carries a
  conversation.
* The gate costs one uncontended mutex per unit of engine work in every start, including starts with the switch off.
* `warm_capture_ms` (the mean capture cost the batch planner charges itself, `batch.cpp:87`) stays 0 when the warm-up
  gives way before its precapture pass, so the planner falls back to its default — the same value a no-warm-up start
  uses.
* A warm-up that hangs (the ring hazard `src/split/src/card_check.hpp:100` warns about) now hangs *after* READY: the
  process would look ready and every request would wait at the gate until the watchdog ends it. With the switch off it
  hangs before READY, where the watchdog sees it today.
