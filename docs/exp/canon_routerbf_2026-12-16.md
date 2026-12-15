# The router's bf16 rows no longer depend on how the file stores the router (2026-12-16)

Worktree `WT-CANONBF`, detached at `16e90002d`. Host-only work: `probes/q20c` and a build. No GPU, no load of the full
model, no prod window.

## What was wrong

`k_router_route` runs two row types (the pin `FNX_RR_BF16`, `kernels/kmoe.cu:347-357`): bf16 rows (`LayerW::router_bf`,
half the bus traffic, bit-identical logits) or f32 rows. `prefill.cu:1768-1775` makes the same choice for the prefill:
with bf16 rows the router goes through `k_bf16_f16` into `pf_gemm`, without them through `k_f32_f16` / `pf_sgemm`.
Which one runs is decided by `router_bf != nullptr`, and `model.cpp:968-984` built it from exactly one source: the
file's own bf16 rows, kept by the loader in `bf_backups_` (`gguf.cpp:166`, which requires the file to *store* the router
as BF16). A canonical shard (`…-canon-0000N-of-00002.gguf`, EXP-Q16-WT `tools/canon_gguf`) already stores its routers
F32, so no backup is made, `conv::bf16_source()` answers 0, the branch falls through to `up.f32_cat` and `router_bf`
stays null:

```
canon:    fnx: router bf16 rows at load: 0.0 MiB (the file's routers were not BF16: f32 only)
ordinary: fnx: router bf16 rows at load: 126.1 MiB (a bf16 copy went to every card)
```

The same model, stored a second way, routed through another kernel - `fnx: k_router_route rows: F32 (bf16 copy absent,
FNX_RR_BF16=1)` against `rows: BF16`. That is the numeric-path difference this change removes.

## The fix: one builder, in the header the engine and the probe both include

`engine/src/split/src/tensor_convert.hpp`:

* `fnx::f32_to_bf16` - moved out of `model.cpp` (was `model.cpp:239-243`), so there is one rounding in the tree and the
  probe hashes the codes a card is actually given;
* `conv::router_bf16_values(t, bf)` - the tensor's values (F32, Q8_0, F16, BF16) read through the existing
  `conv::dequantize` and rounded to bf16;
* `conv::router_bf16_rows(t, g, bf)` - the loader's bf16 backup when it holds one of the right size (the file's own
  codes, unchanged), `router_bf16_values` otherwise;
* `conv::router_bf16_cat(gi, gs, g, bf)` - one layer's rows in card order (the gate's NEXP rows, then the shared
  expert's row); `conv::router_bf16_cat_values` is the same with the backup lookup switched off.

`model.cpp` uses it in all three router branches, and the end-of-load line counts what the loaders put up
(`g_router_bf_rows`, reset per load) instead of the file's backups, so both files print

```
fnx: router bf16 rows at load: 126.1 MiB (a bf16 copy went to every card)
```

A BF16 file changes nothing byte for byte: its branch still takes the file's codes from the backup. The cost on the
other branch is one pass over `(NEXP+1)*N` values per layer per card, 126.1 MiB of bf16 - not per-expert work.

## The gate: `--mode routerbf`

```
nice -n 19 WT/probes/q20c/q20c <first-shard.gguf> --mode routerbf [--expect <hex>]
```

Every layer's bf16 rows in layer order 0..47, built by `conv::router_bf16_cat` (the engine's call, not a copy of it),
hashed with FNV-1a/64; plus the rows hashed with the backup lookup off, the count of rows that came from the backup vs
from the values, and the count of router F32 words that are not bf16-exact (low 16 mantissa bits set - a value bf16
cannot hold, so no bf16 file's rows can equal it). `--expect <hex>` compares against the other file's digest and exits
non-zero. On both shard sets, 2026-12-16:

```
$ nice -n 19 …/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --mode routerbf        (17.3 s)
ROUTERBF mode: layers=48 tensors=96 bf16_bytes=126074880 (126.1 MiB) rows_from_backup=96 rows_from_values=0 digest=81fcc45fd34c786a
ROUTERBF mode: the same rows built from the values the loader hands out: digest=81fcc45fd34c786a equal=1
ROUTERBF mode: the routers as the loader hands them out: F32=96; the file stored them as BF16 (a bf16 backup): 96 of 96; first shard …/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
ROUTERBF mode: router values that are not bf16-exact (low 16 mantissa bits set): 0 of 63037440

$ nice -n 19 …/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-canon-00001-of-00002.gguf --mode routerbf   (0.6 s)
ROUTERBF mode: layers=48 tensors=96 bf16_bytes=126074880 (126.1 MiB) rows_from_backup=0 rows_from_values=96 digest=2a5b0def0c3450a3
ROUTERBF mode: the same rows built from the values the loader hands out: digest=2a5b0def0c3450a3 equal=1
ROUTERBF mode: the routers as the loader hands them out: F32=96; the file stored them as BF16 (a bf16 backup): 0 of 96; first shard …/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-canon-00001-of-00002.gguf
ROUTERBF mode: router values that are not bf16-exact (low 16 mantissa bits set): 8495456 of 63037440

$ nice -n 19 …-00001-of-00002.gguf --mode routerbf --expect 81fcc45fd34c786a        (the ordinary file against itself)
ROUTERBF mode: against --expect 81fcc45fd34c786a: EQUAL                                  (exit 0)

$ nice -n 19 …-canon-00001-of-00002.gguf --mode routerbf --expect 81fcc45fd34c786a
ROUTERBF mode: against --expect 81fcc45fd34c786a: MISMATCH                               (exit 1)
```

The two digests are **not** equal. What is equal, and what the code change had to guarantee, is the pair inside each
run: the rows taken from the file's own bf16 codes and the rows rounded from the values the loader hands out are the
same bytes (`81fcc45fd34c786a` both ways on the ordinary file, `0 of 63037440` values that are not bf16-exact). The
canon shard's router *numbers* are not the ordinary shard's numbers - see below.

The other gates of this line, same binary, both shard sets:

```
ordinary  Q8 mode: tensors=303 sliced=303 q8_0=303 gather_equal=303 cols_equal=303 split_equal=303  digest old=781319a0bce37a77 new=781319a0bce37a77
canon     Q8 mode: tensors=303 sliced=303 q8_0=303 gather_equal=303 cols_equal=303 split_equal=303  digest old=84723278a126de1b new=84723278a126de1b
ordinary  PLAN mode: cases=72 run-twice-equal=72 baseline-equal=72
canon     PLAN mode: cases=72 run-twice-equal=72 baseline-equal=72
ordinary  EXPERTS mode: cases=120 byte-identical=120        (--layers 0,1,2,13,47 --card 0 --ncard 4)
canon     EXPERTS mode: cases=120 byte-identical=120
```

`q20c --mode q8` digests the dense tensors as they sit behind the descriptors: the ordinary file's `781319a0bce37a77`
is the value the engine's own load-time conversion produces, the canon file's `84723278a126de1b` is what its
descriptors point at. They differ, and the difference is not this branch's.

## The canonical shard's routers hold other tensors' bytes

Reading both files through the engine's own `Gguf` (`/tmp/fx/xcheck.cpp`, and `/tmp/fx/xcheck4..6.cpp` for the placement
below). Sizes: ordinary shard 1 is 54 817 524 224 B, canon shard 1 is 57 932 301 824 B, and the two sets share shard 2 -
the canon name is a symlink to it (28 800 138 432 B). `data0 = 11024384` in both.

```
blk.0.ffn_gate_inp.weight  ordinary: 00004d3b 000093bc 0000a63b 0000cbbb  = 0.003128 -0.017944 0.005066 -0.006195
blk.0.ffn_gate_inp.weight  canon:    7fe712d9 d35ecac0 fb33e6a4 68ca5551  = -2.58e+15 -6.324 -9.98e-17 5.74e+10
blk.7.ffn_gate_inp.weight  canon:    00000000 00000000 … (the first 32 bytes are zero)
conv  blk.0.ffn_gate_inp.weight   same=131957/5242880 bytes (2.5%: chance level)
copy  blk.9.ffn_up_exps.weight    IDENTICAL
copy  per_layer_token_embd.weight IDENTICAL
copy  blk.0.ffn_up_exps.weight    DIFFERS at 0
copy  blk.3.ffn_gate_exps.weight  DIFFERS at 0
```

The right numbers are in the file, just not behind the descriptor. Comparing the ordinary file's converted
`blk.0.ffn_gate_inp.weight` (5 242 880 F32 bytes, the loader's own tensor) against the canon shard at two positions
(`/tmp/fx/xcheck6.cpp`):

```
at 2208180224  (where its descriptor points)   differs at byte 0
at 1415153664  (793 026 560 bytes earlier)     identical, all 5 242 880 bytes
```

So a router tensor of the canon shard holds full-precision floats that are not the model's router weights (13.5% of
them have mantissa bits bf16 cannot hold), and tensors the canon writer copies are byte-identical only where they sit
far enough into the data section.

The reason is in the canon writer, not here. `EXP-Q16-WT/tools/canon_gguf/canon_gguf.cpp:343` copies an unchanged
tensor with `copy_range()` → `copy_file_range(fd_in, &si, out_fd, &di, n, 0)`, explicit offsets; line 350 writes a
converted tensor with `write_buf(out_fd, …)` → `::write`, file-position based. `copy_file_range` does not advance the
output descriptor's position. Measured on this machine's ext4: after a copy whose `di` was 8192, the out fd position is
still 4096, and the next `write()` lands at 4096. So every converted tensor lands back-to-back from `out_data0` in
write order instead of at its own offset, and the copies that start the data section get overwritten. The arithmetic
fits shard 1 exactly (`data0 = 11024384`):

* `blk.0.ffn_gate_inp.weight`'s descriptor says file position **2208180224** - where the engine reads the garbage above;
* the packed position its converted bytes were written at (`out_data0` + the converted sizes before it) is
  **1415153664**, and searching the canon shard for the ordinary file's converted router bytes finds them there - one
  hit in 57 932 301 824 B, none in shard 2;
* shard 1's converted tensors are 9 701 191 680 B in total, so the first 9.7 GB of its data section was written twice,
  and 72 copied tensors (`blk.0.ffn_down_exps.weight`, `blk.0.ffn_gate_exps.weight`, `blk.0.ffn_up_exps.weight`, …) had
  their bytes overwritten.

`canon_gguf --verify` hashes `conv::` *outputs*, not where they land, which is why it reported 771/771 on a shard whose
descriptors point at the wrong bytes.

## What this proves, and what it does not

* proves: the bf16 rows a card gets are produced by one function for both storages; for the ordinary file the rows from
  the file's bf16 codes and the rows rounded from the loader's F32 tensor are the same bytes (`equal=1`), and its
  router values are 100% bf16-exact, so a shard that stored the same numbers as F32 would give the same digest;
* proves: with the canon shard the engine no longer silently drops to the f32 router path (`rows_from_values=96`, and
  the load line prints 126.1 MiB instead of 0.0 MiB);
* does not prove the two model files route identically - they do not: the canon shard's router bytes are wrong, so its
  digest is `2a5b0def0c3450a3` where `81fcc45fd34c786a` is expected. No engine change can make those equal;
* does not prove anything about `sfnx: failed: prefill: ring error 2`. A load-time byte gate cannot see a prefill ring.
  It is however the expected consequence of those bytes: router weights of `-2.6e+15` and zero, plus overwritten
  first-layer experts, is exactly what produces a non-finite or >65504 inter-card sum (`pf_common.cuh:117-147`). The
  order to try is: fix `canon_gguf`'s write (make `copy_range` advance the out fd position, or write everything through
  `pwrite`/`write_buf` at tracked offsets), re-canonicalize, re-run `--mode routerbf` until `--expect` says EQUAL, then
  load.
