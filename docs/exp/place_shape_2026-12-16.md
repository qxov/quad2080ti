# Where placement's 10.5 s goes (code reading of the load path, 2026-12-16)

Tree: `WT-INTEG` (= ship-all code after the load merge). Measured live boot: place on card 0 = 10 554 ms,
`39 of 48 layers straight by DMA`, 14.46 GiB onto the card; the stand's single-DMA ceiling is 11.45 GiB/s,
so the bytes themselves need 1.26 s. Everything below is about the shape of the copies, not the bus.

## 1. convert and place are serialized organizationally, not by data
`conv::convert` runs in a thread pool joined inside the `Gguf` constructor: `gguf.cpp:137` (call),
`gguf.cpp:212` (`for (auto& th : pool) th.join()`). `Model`'s body starts with `: g(path)`
(`model.cpp:1697`), so at the join neither the Stager (`model.cpp:2052`) nor the card threads
(`model.cpp:2055-2065`) exist yet. The routed experts of the 39 direct layers are file bytes and do not
depend on convert at all; the Stager only marks converted tensors `fixed` from the header type
(`gguf.cpp:514-517`). Data dependencies of place on convert are only: the dense/small Q8_0/F32 tensors of
the same layer (`model.cpp:1024-1071`), the routers' bf16 backup (`gguf.cpp:175` read at
`model.cpp:1047,1050`) and the 9 Q2_0->Q4_0 repacks (`gguf.cpp:166-169`). So the wait is removable
(per-layer gating), worth up to ~8 s by arithmetic, realistically 4-6 s.

## 2. What a direct layer actually does per card
Per expert: 2 x `cudaMemcpyAsync` (gate, up; 176 000 B each) + 1 x `cudaMemcpy2DAsync` for down, all on the
legacy stream 0 (`model.cpp:1186`), then exactly one `cudaStreamSynchronize` per layer (`model.cpp:1244`).
That is ~1536 calls per layer-card, 48 synchronizations per card. Geometry: `gg.half = 160 x 1100 =
176 000 B` with source stride 704 000 B; down = **2560 rows of 90 B at source pitch 360 B**
(`card_split.hpp:25-26`, block sizes `type_info {256,110}` and `{32,18}` at `gguf.cpp:53,40`).
Per card that is 8.06 GiB of gate/up + 5.3 GiB of pitched down. At the 11.45 GiB/s ceiling gate/up would
take ~0.7 s, which leaves ~9.8 s for the pitched down copies = ~0.5 GiB/s - the candidate bottleneck
(inference from the measured totals; the microbench decides).
Also in the layer loop, without overlap with DMA: `q8_split_host` doing 2 memcpy per 34-byte block
(`load_pipe.hpp:62-70`, called from `model.cpp:633`) over ~1.1 GiB of Q8_0 per card, and ~20-25 blocking
`cudaMemcpy` calls per layer (`model.cpp:395`).

## 3. The 9 layers that do not go direct
`conv::repack_q2_0_to_q4_0` allocates `out.resize(nb*36)` and sets `t.shard = -1`, so
`Stager::locked_data()` says false (`gguf.cpp:733-737`) and `direct == false` (`model.cpp:1101`). Layers
1,8,10,12,13,20,21,30,36 (`probes/q20c/README.md`) - hence 156/192 rather than 192/192. That branch builds
the card's slice in pageable memory (`model.cpp:798-805, 846-852`), uploads it with one blocking
`cudaMemcpy` into a VRAM temporary the size of a layer (`model.cpp:395`), then two D2D copies per expert
(`model.cpp:1189, 1206`) and two `cudaFree` (`model.cpp:1246-1247`, and `cudaFree` synchronizes the whole
device). Measured difference: 10.55 s vs 7.9-8.0 s = ~2.6 s, ~290 ms per gather layer-card vs ~166 ms direct.

## 4. Levers, ranked, with places
1. Per-layer merged copies instead of the per-expert loop (`model.cpp:1220-1240`): gate/up is a box
   176 000 B x 512 at source pitch 704 000, down a 90 x 2560 x 512 box, when `plan.slot[e]` is increasing
   (`load_pipe.hpp:228-252`) - calls per card from 59 904 to ~117. Upper bound at the ceiling: 1.26 s.
2. Or CPU-gather the pitched down rows into the page-locked group buffer and upload contiguous (the gather
   is 2560 x 90 B per expert, cheap in RAM; the DMA becomes contiguous). Decided by the microbench.
3. Take the sync out of the layer loop and use a non-default stream (today `place_guard.s` exists only for
   MAPDMA, `model.cpp:1010-1011`; the pipe path is stream 0 + one sync per layer, which forbids preparing
   layer l+1 while layer l's DMA runs).
4. Start place before convert finishes (`gguf.cpp:137,212`), gating only per-layer dense tensors and the 9
   repacks: 4-6 s realistic.
5. Remove the 9 gather layers (pre-converted shard, or move the repack into the Stager with a page-locked
   receiver): ~2.6 s, already measured on the canon boot.
6. `FNX_STAGER_AHEAD`: ~0 here - reading takes 3.6 s inside a 10.55 s window, the carriages are not starving.

## 5. Why FNX_LOAD_MAPDMA measured slower (12.85 s vs 10.55 s)
Its source becomes the file mapping, i.e. pageable -> driver bounce (`model.cpp:1182-1185`); all copies pile
up before one final synchronization (`model.cpp:1288-1289`); the group buffer is read by the Stager anyway,
because `direct` still requires `st.locked_data` (`model.cpp:1101`), so the bytes are read from the page
cache twice; and the mincore residency gate walks all pages of the layer's three tensors per card
(`model.cpp:341-357`).

## 6. What is not measured yet
Only two independent numbers exist today: `Stager::read_seconds()` (`gguf.hpp:148`, printed at
`model.cpp:2111`) and the card's place span (`model.cpp:1295-1299`). Nothing separates CE busy time from
CPU issue time. Minimal additions: per-layer `t_dense` (before `model.cpp:1084`), `t_enq` (the
`1220-1240` loop), `t_sync` (`1244`), `t_gather` (`1111-1112`); separate call/byte counters for gate/up vs
down; `cudaEvent`s around a layer's first and last copy; and in
`tools/research/tools/ab-harnesses-2026-10/h2d_bench.cu` exactly two shapes - 176 000 B contiguous, and
90 B x 2560 rows at pitch 360. That one number says how much of section 4 to expect.
