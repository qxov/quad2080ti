# The 32 s of `loaded in`, in the engine's own order (2026-12-16)

Taken from the live boot of `prod-tp4-2026-12-15b` (engine log lines 153262-153261, 00:25:36 start),
read in the order the engine prints them — not subtracted from each other's timestamps. The phase
boundaries are the engine's own lines; only the two numbers the engine prints (`read`, `placed`) and the
separately measured `convert` are given as seconds.

| # | what | engine line | seconds | lever |
|---|---|---|---|---|
| 1 | convert 771 dense/small tensors to Q8_0/F32 (28 threads, `STRATA_CONVERT_THREADS=28`) | `gguf: 771 dense/small tensors converted …` | **11.4** (measured outside; 15.9 at 8 threads) | canon GGUF → 0 jobs (see below) |
| 2 | mlock of the two tables (29.5 GiB) | `token_embd.weight … locked in RAM in 0.1 s` | 0.1 | none |
| 3 | VRAM probe ×4 + expert auto-cap | `[DEBUG-FNX] GPU n initial VRAM` / `Before auto-cap` | <0.2 | — |
| 4 | placement: layer progress 1/16/32/48, then `expert_cache DONE` ×4 | `Layer 48/48 done` … `card n expert_cache DONE` | **10.4** (the `placed in` number) | MAPDMA (WT-MAPDMA), canon −2.4 |
| 5 | MTP draft layer: mmap + parse `mtp/rt/experts.bin` (707 788 800 B) in ONE thread + place | `draft layer experts q2_0` | **4–7** (estimate; the timers in WT-LOADFAST will replace it) | `FNX_MTP_THREADS` (WT-LOADFAST) |
| 6 | P2P probe + NVLink init + hc-read SM report | `P2P probe (devs 0 1 2 3)`, `NVLink P2P Direct Exchange build` | ~0.5 | — |
| 7 | warm: prompt path (1100 tokens) incl. ring S2 | `warm: prompt path …` → `done` | 1–3 | PRECAP / deferred warm |
| 8 | warm: verify windows 1..7 | `warm: verify n rows done` ×7 | 1–3 | deferred warm |
| 9 | everything to `loaded in` | `sfnx: loaded in 32.0 s` | **32.0 total** | |

Sum of the measured parts: 11.4 + 10.4 + ~5 (MTP) + ~0.7 + ~4 (warm) ≈ 31.5 → the 32.0 checks out.

## What each lever buys, by this table
- **canon GGUF** (EXP-Q16-WT `tools/canon_gguf`, verified 771/771 byte-match): phase 1 → 0, and phase 4
  measured **7.9–8.0 s** instead of 10.4 (the Q2_0→Q4_0 repack disappears from placement). Together ≈ **−13.8 s**.
  Blocked on: `sfnx: failed: prefill: ring error 2` at warm-up, the only occurrence of that string in the
  whole log history (1 hit). Diagnosis open.
- **MTP threads** (WT-LOADFAST): phase 5 4–7 s → ~1 s.
- **MAPDMA** (WT-MAPDMA): part of phase 4 (the extra host pass).
- **deferring phase 7–8 after `loaded in`/health**: 2–6 s, but changes when the service answers — a product
  decision, not a free win.

## Outside the engine (37 s wall)
`stop` (0.5–1 s) + python/venv + config + vision READY (1.4–1.5 s, serial before the engine spawn) + engine
spawn + the 32 s above + health poll. Server-side timers are `STRATA_BOOT_TRACE=1` (WT-SRVFAST) and the
vision serialisation is removed by `STRATA_VISION_BOOT=lazy` (WT-SRVFAST, 24 tests green).
