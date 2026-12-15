# Canon-GGUF window (2026-12-15 23:36–23:48): what it proved and what it broke

Two windows against the live prod (image unchanged: SHIP-ALL/arm-base, 16e90002d, md5 484eb87b…):
the config's two model paths (args[1], vision.model) switched to `…-canon-00001-of-00002.gguf`
(pre-converted by EXP-Q16-WT/tools/canon_gguf, --verify 771/771 byte-match).

## what moved (good)
- `weights read 4.1 s (57.2 GB from page cache)` vs `3.5 s (48.3 GB)` — reading +0.6 s for 9 GiB more file.
- `placed in 7.9–8.0 s` vs `10.3–10.5 s` — placement got FASTER on canon (the Q2_0→Q4_0 repack pass is gone).
- `convert_small_tensors` = 0 jobs (offline: `q20c --mode q8/plan/experts` on canon: PLAN 72/72 baseline-equal,
  EXPERTS byte-identical, Q8 digest equal old=new=84723278a126de1b).

## what failed (why the window rolled back)
- the boot died at warm-up: `fnx: warm: prompt path (1100 tokens) ...` → `sfnx: failed: prefill: ring error 2`
  (thrown at prefill.cu:1839; the S2 prompt ring announced device-P2P just before).
- the first attempt (23:36) was harness noise only: the config patch replaced the top-level keys, but the
  model lives in `args[1]` and `vision.model`; model paths switched: 0 → nothing changed, the logits gate had
  no dump, rollback restored the snapshot. Wall was clean, prod never hurt.
- rollback (23:47–23:48) restored `strata-iq3_s-tp4.clean.json.snapshot`; prod is on the original shards,
  health 200, text pin 008c0210046d79855850f77bdd639a30 reproduces on both boots.

## the smoking gun (from the two boots' own lines)
- `fnx: router bf16 rows at load: 0.0 MiB (the file's routers were not BF16: f32 only)` on canon, against
  `126.1 MiB (a bf16 copy went to every card)` + `k_router_route rows: BF16 (bf16 copy built, FNX_RR_BF16=1)`
  on the original shards: the canon file stores the routers already converted, so `bf_backups_` is empty
  (gguf.cpp:166 wants BF16 in the file) and the routers go through `up.f32_cat` instead (model.cpp:968-984).
  The pinned build still says FNX_RR_BF16=1 - the promise and the path disagree.
- `FNX_LOAD_PIPE on: 192 of 192 card-layers` on canon vs `156 of 192` on the originals: that is why placement
  dropped to 7.9 s - every card-layer can now go straight by DMA.
- `ring error 2` decodes (per the code reading) as bit 2 = a non-finite or >65504 value in an inter-card sum
  (pf_common.cuh:117/127/147/225/259, thrown prefill.cu:1836-1839); a timeout would have been bits 1/4/16 or the
  "a pass did not finish in 120 s" line. So the boot did not stall, it computed a bad number - consistent with
  the router path change, not with the ring transport itself. The ring geometry never reads GGUF bytes and has
  no Q2_0 assumption (the expert pool sizes Q2_0 as nbytes*2 == the Q4_0 repack, model.cpp:1834-1836).

## open question (diagnosis delegated)
`ring error 2` on canon but never on original shards: the ring transport is device-side, so a file-type change
should not reach it; but placement layouts differ (Q4_0 down windows). A/B diagnosis by code reading was
requested; until it returns, canon stays out of prod. The −16 s conversion and −2.4 s placement wins are real
and worth reopening once the ring question is answered.

## harness lessons (fixed)
- `start_prod watchdog` inside a stopped window re-arms the .on marker → the watchdog killed the window's own
  launch at t+20 s (62 s wall instead of 37). The watchdog now never auto-raises while the marker is .saved
  (the wrong-image deadman still restores prod if an experiment binary is left serving).
- windows publish their driver pid via /tmp/run_window.sh; the watchdog's deadman stays live.
