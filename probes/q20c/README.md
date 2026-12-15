# `q20c` - the CPU half of the load-pipeline proof

`place_equiv.cpp` answers one question on the real model file, with no card attached: does the place chain of this branch
write **the same weight bytes to the same addresses** as the place chain at the baseline commit `8d7fa413c` (branch
`split-depth`, what prod runs)?

It links the engine's real `engine/src/split/src/gguf.cpp` (the real `Gguf`, the real `convert_small_tensors`, the file's
real tensor bytes) and the real `engine/src/split/src/load_pipe.hpp` - the geometry, the gathers, the expert slot walk,
the Q8_0 split and the expert windows that `model.cpp` now calls. Against those it runs the baseline's code, typed out
verbatim in the source with its baseline file:line, and compares what the two produce. The engine and this probe sharing
`load_pipe.hpp` is what makes the comparison say something about the engine.

Nothing here measures speed, and nothing here opens a GPU. What is *not* covered by a CPU probe is listed at the bottom.

## Build and run

```sh
cd probes/q20c && bash build.sh          # host code only: this TU + the engine's gguf.cpp, no CUDA
M=../../Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
./q20c $M --mode plan     --tries 6
./q20c $M --mode q8
./q20c $M --mode experts  --layers 0,1,2,13,47 --card 0 --ncard 4
./q20c $M --mode experts  --layers 1,8,10,12,13,20,21,30,36 --card 0 --ncard 4
./q20c $M --mode experts  --layers 0,13,47 --card 3 --ncard 4
./q20c $M --mode pin      --layers 0,3,9,17,25,33,41,47 --card 2 --ncard 4
./q20c $M --mode routerbf                                  # and the same on the canonical shard, --expect <digest>
```

The model takes 48 layers x 512 experts, FF 640, four cards. Every mode prints `MISMATCH ...` with the exact byte offset
for anything that differs and exits non-zero; a clean run prints only the summary lines below.

## What each mode compares, and what it said

`--mode plan --tries 6` - the expert slot walk (`layer_slot_plan`, `slots_before_layer`) against the baseline's inline
walk in `model.cpp:1019-1062`, for four residency patterns (all resident, none, 40%, 5%), three swap-slot settings
(64, 0, all) and four pools, run twice per pattern. A plan that changed between two runs would move bytes between two
loads of the same file.

```
PLAN mode: cases=72 run-twice-equal=72 baseline-equal=72
```

`--mode q8` - the dense (non-expert) path. For every gathered tensor of the file: the new gather (`rows_geo` +
`gather_rows`, `cols_geo` + `gather_cols`) against the baseline's, and the Q8_0 split both ways round - the baseline's
`dense()` splitting the bytes it read back off the card, and `q8_split_host` splitting them before the first upload.

```
Q8 mode: tensors=303 sliced=303 q8_0=303 gather_equal=303 cols_equal=303 split_equal=303  digest old=781319a0bce37a77 new=781319a0bce37a77
```

`--mode experts` - one layer's routed experts, for one card: the whole destination memory of the layer built twice, the
VRAM pool's bytes and the layer's host swap block's bytes, plus each expert's `hg`/`hd` address tag. New path:
`layer_slot_plan` + the baseline's walk; the bytes come from the gather windows. Baseline path: the inline walk and the
gather of `expert_rows2` / `expert_cols`. Resident patterns all / none / 40% / 5%, `swap_slots` 64 / 0 / all, and a gap
pattern that leaves holes in the pool. The card's FF slice is the engine's (`card_split.hpp:25-26`).

```
layers 0,1,2,13,47 card 0:                     cases=120 byte-identical=120
layers 1,8,10,12,13,20,21,30,36 card 0:        cases=216 byte-identical=216   (the file's 2-bit down experts, repacked)
layers 0,13,47 card 3 (ff[480,640)):           cases=72  byte-identical=72
```

`--mode pin` - the page-locked group buffers, without CUDA: the probe installs the Stager's host allocator hook (mlock
instead of the engine's `cudaHostRegister`) and walks all 48 groups the way `load_card` does. Three checks: a tensor's
bytes really lie in a buffer the hook handed out; those bytes are the file's own bytes at the descriptor's offset (8 x
1 MiB sampled per expert tensor, 1080 samples); and `Stager::locked_data()` answers true exactly where the tensor was not
converted on the way in. Finally one expert's windows - `gu_window_a` / `gu_window_b` / `dn_row` - are compared between
the Stager's tensor and the file's descriptor: same functions, two independent sources of the bytes.

```
PIN mode: layers=48 buffers=2 (2.7 GiB, 2.7 GiB page-locked) pinned=1 direct_layers=39 copied_tensors=9
          buffer_vs_file=1080/1080 windows=32/32 fails=0
PIN mode: a 4-card load must print "fnx: FNX_LOAD_PIPE on: 156 of 192 card-layers ..."
```

`--mode routerbf` - every layer's bf16 router rows (`LayerW::router_bf`: `k_router_route` reads them under the
`FNX_RR_BF16` pin, the prefill converts them into its f16 router matrix), built by `conv::router_bf16_cat` in
`engine/src/split/src/tensor_convert.hpp` - the same call the engine's loader makes, not a copy of it. The rows are
hashed in layer order 0..47, and the mode hashes again with the loader's BF16 backup switched off
(`conv::router_bf16_cat_values`): for a file that stores its routers BF16 that pins the file's own codes against the
codes `fnx::f32_to_bf16` gets back out of the F32 tensor the loader made. It also counts router F32 words that are not
bf16-exact (low mantissa bits set: values bf16 cannot hold), and `--expect <hex>` compares the digest with the other
file's and exits non-zero.

```
ordinary shard:  bf16_bytes=126074880 (126.1 MiB) rows_from_backup=96 rows_from_values=0  digest=81fcc45fd34c786a
                 the same rows built from the values: digest=81fcc45fd34c786a equal=1
                 router values that are not bf16-exact: 0 of 63037440
canon shard:     bf16_bytes=126074880 (126.1 MiB) rows_from_backup=0  rows_from_values=96 digest=2a5b0def0c3450a3
                 --expect 81fcc45fd34c786a: MISMATCH
```

Equal digests would mean a card's router rows do not depend on whether the file stores them BF16 or F32; they do not
match, because the canonical shard's router ranges hold other tensors' bytes (written to the wrong offsets by
EXP-Q16-WT `tools/canon_gguf`: `copy_file_range` does not advance the output descriptor's position, and the converted
tensors are written with `write()`). Details and the measured offsets in `docs/exp/canon_routerbf_2026-12-16.md`.

39 = 48 layers minus the nine whose `ffn_down_exps` the loader repacks (1, 8, 10, 12, 13, 20, 21, 30, 36): their bytes are
a malloc'd copy, not the group buffer's, so those layers keep the gather. That number, times the four cards, is what a
load with the switch on has to print: it is the earliest sign in a window of whether the pipeline actually ran.

## What a CPU probe cannot show

* that `cudaMemcpyAsync` / `cudaMemcpy2DAsync` move bytes unchanged - the driver's copy is byte preserving by definition;
  what is proven here is which bytes and how many of them;
* that the card's pool really receives them at the planned slot offset - proven for the plan (`--mode plan`) and for a
  byte buffer standing in for the pool (`--mode experts`), not for real VRAM;
* anything about speed: the 20.7-23.0 s of prod's `placed in` and the 8-11 s this is meant to reach are window numbers,
  see `docs/LOAD_PIPE.md`.
