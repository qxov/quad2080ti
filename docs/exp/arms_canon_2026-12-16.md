# Canon shard in a live window (2026-12-16, /tmp/fx/arms/w_20261216_093433)

Same exe for both arms: SHIP-ALL/build/src/split/strata-split-4, md5 `810a39d71badb3d2c2863cf5952b2193`
(the line with the router bf16 fix). Metric: `launch -> health 200`. Pins on every arm.

| arm | storage | wall, s | loaded in, s | placed, s | convert, ms | read, s (disk GB) | text md5 | logits0 md5 |
|---|---|---|---|---|---|---|---|---|
| A | plain shards | 37 | 29.7 | 10.6 | 12045.6 | 3.6 (0.0) | 008c0210046d79855850f77bdd639a30 | 4e046432d4afa92aca513ad26b610f4c |
| B | canon shard 1 | 25 | 18.0 | 8.2 | 0.0 | 4.3 (0.0) | 008c0210046d79855850f77bdd639a30 | (not dumped, see caveat) |

Arm B, phase map: T02 convert 0 (0 jobs), T03 tables.mlock 52.6 ms, T04 autocap 994.6 ms,
T05 first group 804.4 ms (group 1146 MiB, buffer 1377 MiB), T06 place 7.14/7.24/7.29/7.94 s per card with
**48 of 48** layers straight by DMA (`FNX_LOAD_PIPE on: 192 of 192 card-layers`), `router bf16 rows at load:
126.1 MiB`, T08 cache_tail 528 ms, `weights read in 4.3 s (0.0 GB from the disk, 57.2 GB from the page cache)`,
`placed in 8.2 s`, T09 mtp.parse 1379.8 ms, T10 mtp.place 3448.5 ms, T11 engine.ctor 1029.3 ms,
T12 1167.3, T13 416.7, T14 884.5, T15 load.total 31782.7 ms; `sfnx: loaded in 18.0 s`.

## What the canon buys, measured
- convert: 12.05 s -> 0.
- placement: 10.6 -> 8.2 s. The 9 repack layers are gone as a separate branch (48/48 straight DMA), which is
  the ~2.4 s the gather branch was worth; the read is 57.2 GB instead of 48.3 GB because the converted
  tensors are stored (Q8_0/Q4_0), so the read phase grows 3.6 -> 4.3 s.
- net: loaded in 29.7 -> 18.0 s (-11.7 s), launch->health200 37 -> 25 s.

## Two things this window proved about conditions, not about the model
1. A first canon arm with cold pages is not measurable: the earlier arm on the same image (w_20261216_092520)
   read `3.2 GB from the disk` and reported placed 19.3 s / loaded 31.8 s. The disk read was inside the
   Stager's wait, so place absorbed it. Only the arm with `0.0 GB from the disk` counts.
2. Canon is not currently page-locked. `~/.vmlock/node1.paths` names it, but the file was rewritten (new
   inode) and the worker (pid 11444) reports `files 26/27` and `VmLck 126.95 GiB / on-node 72.89 GiB` - the
   missing 54 GiB is the canonical shard. After the load, `T08 gguf.cache_tail` does MADV_DONTNEED +
   POSIX_FADV_DONTNEED, so the shard is gone: sampling right after a successful canon start gives
   4.3 s per GiB (~0.23 GB/s = spindle). The plain path does not have this problem because its shard 1 is
   mlocked by the worker, which is exactly why plain restarts read `0.0 GB from the disk`.
   Consequence: canon is only a prod win once the new inode is locked (and per docs/exp/numa_load_2026-12-16.md
   it should be locked on node0, where every engine thread is pinned).

## Caveat to close
Arm B's logits pin was not dumped: the driver's canon switch asserted because the live config already
pointed at the canon path, so the config edit (which sets FNX_DUMP_FIRST_LOGITS) aborted. The text pin is
byte-equal, and the offline gates (q8/plan/experts/mapdma/routerbf, digest 81fcc45fd34c786a) are equal on
both storages, but the first-logits digest on canon is still to be captured. The driver now takes canon as
idempotent and reverts to plain on request.
