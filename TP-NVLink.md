# TP over NVLink: the community strata-split patch on four 2080 Ti

Branch `split-tp-compat`, on top of `feature/split-p2p` (upstream v0.1.71).
Two commits: the community patch (+ the dsv41 CPU helpers it needs), and this repo's
ring-aware fixes + the TP2/TP4 run scripts.

## What the upstream patch is

`strata_tp_gravity_nccl.patch` (r/LocalLLM post `1y11a72`, u/uta-kei02, a mini-ITX rig with two
2080 Ti 22GB and an NVLink bridge): it takes the split engine (`engine/src/split`, sFNX-derived
tensor parallel), removes its `#if FNX_HIP` guards so the NVIDIA build gets the same peer mailbox
path AMD has, moves the ring mailboxes into device memory, probes and enables CUDA P2P, allows
sm_75 in `card_check.hpp`, adds a shared-smem fallback for the GDN prompt kernels on sm_75, a
MoE expert-cache "gravity wave" scheduler, host RAM-cache purges and a CPU hybrid TP lane.
Its tree is upstream ~2026-11-16, before the `src/` -> `engine/` restructure: apply with
`git apply --3way -p1 --directory=engine`.

What we changed on top of it, and why (dickpic: 4x 2080 Ti 22GB, NVLink bridges 0<->3 and 1<->2):

1. **dsv41 restore.** The patch's CPU MoE lane includes `dsv41/ds4_gguf_cpu.hpp`, deleted upstream
   in e5806740a. Restored from history: `ds4_gguf_cpu.{hpp,cpp}`, `ds4_gg_cpu.cpp`,
   `ds4_mx_kern.inc`, `strata/dsv41/exl3_cpu.hpp`, `dsv41/vendor/exl3_cpu.cpp`; added to the split
   CMake list.
2. **model.cpp conflict resolved to ours**: the patch's RAM-purge hacks (PLE lock, fadvise of the
   GGUF cache) target 64 GB rigs; this box has 499 GiB.
3. **Ring-aware P2P** (`engine.cu`, `engine_impl` wiring, `prefill.cu`): the patch demanded a full
   P2P mesh of all NCARD*(NCARD-1) directed pairs and turned P2P off entirely when one pair said
   no. On this box the PCIe-only pair (cards 0 and 2) never peers (GeForce), while the *ring*
   order 0,3,2,1 consists only of peerable links (measured: 0<->3, 1<->2 over the bridges and
   0<->1, 2<->3 over PCIe say yes, 0<->2 says no). Now:
   - every pair that supports peer access gets it, recorded in a per-link table;
   - P2P is on when the ring's links are all peers;
   - each card's ring mailboxes (`ring.in/ag`, `att_ring.in`) live in that card's device memory
     only when the cards storing into them are its peers (in a ring: its neighbours);
   - the one-hop a2a kernels (`k_ring_a2a`, `k_att_merge_a2a`, the pushed `pk` mailbox, the PF
     a2a boxes) dereference *every* pair, so they stay off unless the mesh is whole - `ring.onehop`
     now requires `fullmesh_`, and `FNX_PEER_PARTS`/`FNX_PF_PEER` default to off likewise;
   - NCCL is **off by default** in the NVIDIA branch (RCCL had it on): no libnccl on this box
     carries sm_75 code (checked 2.21.5 / 2.27.3 / 2.29.7: sm_52/60/61/70/80/90 only), and the
     engine would just hang in `ncclCommInitAll`. `FNX_PF_RCCL=1` + `FNX_RCCL_LIB=<path>` still
     enables it, but only with an NCCL compiled for Turing, e.g.
     `git clone --branch v2.18.x nccl && make -j SRC=build= ... NVCC_GENCODE="-gencode=arch=compute_75,code=sm_75"`.
4. **Author's rig overrides stay but are env-driven**: the constructor forces `lanes = 1` and
   `max_ctx = min(max_ctx, FNX_MAX_CTX default 32768)` - the run configs set `FNX_MAX_CTX=131072`;
   `rows = 1024; pf_pass_pick_ = 2` is overridable with `FNX_PF_ROWS`.

## Building

```
cmake -S . -B build-tp -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DSTRATA_CXX_COMPILER... (see build-tp/CMakeCache.txt) \
  -DSTRATA_BUILD_SPLIT=ON "-DSTRATA_SPLIT_CARDS=2;4" -DSTRATA_SPLIT_ARCH=75 \
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
cmake --build build-tp --target strata-split-2 strata-split-4 -j 20
```

Copy the results to `terminal/engine/strata-split-2-sm75` and `...-4-sm75` - that is the name the
auto-discovery (`terminal/strata_control/split_engine.py`) looks for on cc 7.5 cards.

## Running

- `terminal/run-tp2.sh` - TP2 on the 0+3 NVLink pair, port 8082.
- `terminal/run-tp4.sh` - TP4 on all four, card order `0,3,2,1` so every ring hop is a peerable
  link (two hops over the bridges, two over PCIe), port 8083.
- Stop the other strata servers first: the run wants its cards to itself.

What a good start says:

```
fnx: CUDA NVLink P2P enabled (mesh=ring, peer_parts=0, nccl_on=0, pf_peer=0): the window sums and the attention merge run as rings through the NVLink pairs
fnx: NVLink P2P Direct Exchange build: cards exchange directly through device memory over NVLink bridge (P2P=ON)
```

A `fnx: CUDA P2P unavailable, falling back to host exchange` line means the ring order lost a
link (check the per-pair table against the bridges) - it still runs, at host-exchange speed.

## Known limits on this box

- Full-mesh P2P is impossible (0<->2 is PCIe-only GeForce), so the one-hop sums (`FNX_ONEHOP`)
  and the NCCL/`pf_peer` prompt paths stay off: the four-card window sums walk the ring, three
  stores per chunk instead of one hop. TP2 (one bridge pair) keeps all the fast paths.
- `--split-engine on` is not automatic for four NVIDIA cards; the configs below set the exe
  directly, which bypasses the decision.
- The engine prints `4 cards builds ... not validated on hardware` (upstream caveat, unchanged).
## The vanilla option set on the split engine

`terminal/strata-iq3_s-tp4.json.qxov` (the full main-engine configuration) carries options the
split engine has no identical knob for. Rather than drop them, `sfnx`'s argument parser maps each
one onto the split's own setting, so one config drives either engine; every mapping prints what it
set on stderr at start:

| main-engine option | what the split does |
| --- | --- |
| `--prefill-pipe R` (R > 1) | `FNX_PF_ROWS` = R rounded to a multiple of 16, clamped 16..8192 |
| `--prefill N` (a number) | `FNX_PF_ROWS` = N (same rounding); `--prefill auto` leaves the split's free-VRAM sizing |
| `--pipeline-windows 0` | `FNX_PF_OVERLAP=0` (the prompt ring's chunk sums stop overlapping the compute) |
| `--pipeline-windows 1/2` | inherent: in tensor parallel every card runs every stage of every prompt chunk and decode window, so there are no stages to pipeline |
| `--kv int8` / `--kv fp16` | `FNX_KV8=1` / `FNX_KV8=0` |
| `--pool-workers N` | `FNX_CPU_THREADS` = min(N, 24) (the CPU MoE lane's clamp) |
| `--conversation-cache-slots N` | `FNX_CACHE_SLOTS=N`: cap the parked conversations, LRU-evicted |
| `--conversation-cache-min-tokens N` | `FNX_PARK_MIN=N`: a conversation shorter than N is re-read instead of parked |
| `--conversation-cache-park-gain N` | `FNX_PARK_GAIN=N`: skip a park that a new copy would supersede by fewer than N tokens |

The three `FNX_PARK_*`/`FNX_CACHE_SLOTS` knobs are read by the split's conversation cache
(`src/session.cpp`); their defaults keep the old behaviour (park from 1024 tokens, no gain
threshold, no slot cap). `--conversation-cache-mib` was already the split's `--conversation-cache-mib`.

Options the split genuinely has no counterpart for are still accepted, each with one accurate
line: `--pack`, `--ple-gguf`, `--ple-io`, `--expert-profile`, `--expert-cache` (every expert slice
is resident in the tensor split), `--kv-resident` (the whole K/V pool is in VRAM, sized from the
cards' free memory), `--spec-min-p` (the window grows by `FNX_SPEC_DRAFTS`), `--adapt-*` (placement
is static).

`FNX_CPU_MOE=1` (the CPU MoE lane for spilled experts) is built from `dsv41/ds4_gg_cpu.cpp` with
`STRATA_DSV41_TQ_CPU`/`STRATA_OWN_CPU_QUANT` and links `strata_quant`: the same quant layer the main
engine's CPU experts use. With `FNX_EXPERT_RAM_GIB=off` (all 48.82 GiB of TP4 experts resident in
59.41 GiB) the lane is never entered.
