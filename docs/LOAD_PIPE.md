# Page-locked load pipeline (`FNX_LOAD_PIPE`)

The place half of the model load moves the routed experts three times through the CPU before they reach their slot in
the card's expert pool: the Stager reads a layer's bytes into a host buffer, `expert_rows2` / `expert_cols` gather a
card's slice of every expert into a host temporary, that temporary is uploaded to a VRAM temporary the size of the whole
layer, and each expert is copied again, device to device, into its pool slot (or back down to the swap block). With all
24576 experts resident on four cards that is about 48.8 GiB of expert bytes per load, and the gather, the upload and the
D2D each carry all of it.

With `FNX_LOAD_PIPE=1` the Stager's group buffers are allocated page-locked and one expert's `gate | up` and `down` go
from that buffer straight to its slot: two `cudaMemcpyAsync` calls for gate and up (contiguous in the file's layout) and
one `cudaMemcpy2DAsync` for down's rows. No host gather of the layer, no VRAM temporary, no second copy. A layer whose
expert bytes the loader rewrites on the way in (a file's 2-bit experts, repacked to Q4_0) does not live in the group
buffer, so that layer keeps the gather. Dense Q8_0 matrices are split into `q`/`d` on the host before the upload instead
of after a round trip through the card - the same loop over the same bytes, one bus round trip per matrix cheaper, and
that part needs no switch.

`FNX_LOAD_PIPE` defaults to off. Off, every line of the place chain is the line it was: plain buffers, gather, upload,
D2D. On, the loader decides per layer and per card, and falls back to the old chain whenever a buffer did not come back
locked or a tensor's bytes are not the buffer's.

## What may and may not change

Nothing about a weight's bytes, its address, or the order they are written in:

* the same tensors are visited in the same order, with the same `Stager::fetch` / group hand-off, one block boundary at a
  time;
* the slice geometry (`gu_geo`, `dn_geo`, `layer_slot_plan`) is the baseline's arithmetic, moved into
  `engine/src/split/src/load_pipe.hpp` so the probe can run the very functions the loader runs;
* the destination of every expert's bytes is the same pool slot or the same block of the layer's swap buffer, at the
  same offset;
* only *where the bytes are read from* (the group buffer instead of a gathered temporary) and *how many times they pass
  through the CPU* change.

`probes/q20c` proves the host-side halves of that claim on the real model file; a load window proves the card halves.

## Memory

A group buffer is the largest layer's bytes - about 1.35 GiB for this file - and the Stager keeps two of them. Page-
locking is done by `cudaHostRegister` in `pipe_buf_get` (model.cpp), which is installed as the Stager's host allocator
before the Stager is built. A card process therefore holds roughly 2.7 GiB of page-locked memory, four of them about
11 GiB. That needs the memory-lock limit out of the way: the prod runner already runs with `Max locked memory unlimited`
(`grep 'Max locked memory' /proc/<pid>/limits`).

If the registration fails the buffer is returned plain, `Stager::pinned()` reports it, `locked_data()` says false for
every tensor, and the whole place chain runs as it does with the switch off. The loader prints which chain ran:

```
fnx: FNX_LOAD_PIPE on: 156 of 192 card-layers put their routed experts straight into their slots from the group
buffer, which came back page-locked=yes
```

`192` is 48 layers x 4 cards; `156` is what the IQ3_S file should give - the nine layers whose `ffn_down_exps` the loader
repacks (1, 8, 10, 12, 13, 20, 21, 30, 36) keep the gather. A different number is the first thing to look at when a load
does not get faster; `fnx: FNX_LOAD_PIPE: nothing went direct` means the switch had no effect at all.

## A load window

Two binaries, one model, nothing else changed:

| arm | binary | switch |
|-----|--------|--------|
| A | `DEPTH-WT/build-pfpeer/src/split/strata-split-4`, md5 `d3f0be9ae28147c1ee9e937c2b6ce4c2` | - |
| B | `/tmp/fx/strata-split-4-load`, md5 `d226344a36c20bfecf69852805e928d1` | `FNX_LOAD_PIPE=1` |
| C | same as B | `FNX_LOAD_PIPE=0` (only worth running if a B is taken as this branch's baseline) |

Read from the load:

* `fnx: weights read in ... placed in ...` - the half this change targets;
* `sfnx: loaded in ...` - the whole load, the number the harness reports;
* the `fnx: FNX_LOAD_PIPE on: ...` line above, and `host_pinned=` in the `[DEBUG-FNX]` lines, which should go from
  ~0.14 GiB to ~2.7 GiB on a card process;
* the weight-identity check the Q20b window used: the same greedy-ping answer for every card, from `EXP-Q16-WT`'s
  `scripts/exp` probe set. The engine prints no weight hashes, so identity is proven by behaviour: an identical prompt's
  greedy continuation and the same ping tokens for both arms. A single byte moved between two slots would show up here.

The place half should come down from 20.7-23.0 s to roughly 8-11 s: the gather's memcpy and the D2D disappear (about
97 GiB of DRAM traffic per load off a 4-card box) and the upload stops being the driver's bounce copy. Reading the file
(~3.9 s warm) and the conversions (~15 s) are untouched, so `sfnx: loaded in` should go from ~48 s to the mid-30s.

Rollback is the environment: run arm A's binary, or the same binary with the switch off.

## Tests

CPU only, no card is opened: `probes/q20c/README.md` builds and runs the equivalence probe against the engine's real
`gguf.cpp` and `load_pipe.hpp` - the gather, the Q8_0 split, the slot walk, one layer's whole destination memory, and
the page-locked group buffers (`--mode pin`). Run it before scheduling a window: it says in advance what
`fnx: FNX_LOAD_PIPE on:` must print.
