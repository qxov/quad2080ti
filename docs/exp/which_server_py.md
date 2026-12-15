# Which server.py the box actually runs (trap, found 2026-12-16)

`terminal/run-tp4-clean.sh` execs
`…/STRATA/terminal/.venv/bin/python terminal/serve/server.py` **with cwd = STRATA-TP-4**, so:

| part | where it really lives |
|---|---|
| server code (prod) | `STRATA-TP-4/terminal/serve/server.py` — repo `STRATA-TP-4`, branch `split-tp-0.2.26`, HEAD `0994f0f67`; 10 577 lines; md5 `861a220323f7c82efad898274598dc0b` |
| interpreter + packages | `STRATA/terminal/.venv` (python 3.13.7, jinja2 3.1.6) — STRATA-TP-4's own `.venv` is an empty venv **without jinja2** and is not what prod uses |
| engine (prod) | `SHIP-ALL/arm-base/src/split/strata-split-4` (repo STRATA, branch `ship-all`) |

`STRATA/terminal/serve/server.py` (10 621 lines, md5 `c0224ee8856ea7425c6462d3990d7619`) is a newer file of the
same project on a different branch: patching it changes nothing for this box.

Consequence for the launch-latency work: the server-side changes (background picture reader
`STRATA_VISION_BOOT=lazy`, the `STRATA_BOOT_TRACE=1` marks) had to be re-applied against the TP4 file; they
live in the worktree `TP4-SRVFAST` (detached at `0994f0f67` of the STRATA-TP-4 repo). The first attempt in
`WT-SRVFAST` (STRATA `main` @ `7db50583b`, commits `773e5728b`, `dac8f3e87`) is correct code but for the wrong
tree; keep it only as the same patch for the upstream line.

Running the tests of the TP4 tree: `cd TP4-SRVFAST/terminal && STRATA/terminal/.venv/bin/python -m serve.<test>`.
With STRATA-TP-4's own `.venv` every test dies on `ModuleNotFoundError: jinja2` — that is the venv, not the code.
