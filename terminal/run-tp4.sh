#!/bin/sh
# TP4: Qwen3.8-Flash-Next IQ3_S, tensor parallel across all four 2080 Ti, ring order 0,3,2,1 so two
# of the four hops ride the NVLink bridges (pairs 0<->3 and 1<->2, 2x25.78 GB/s each), two go over PCIe.
# strata-split-4 + the community TP/NVLink patch (strata_tp_gravity, see split-tp-patch).
# ~19.5 GiB of weights per card: they fit next to the KV only with a tight reserve; if the start reports
# the experts do not fit, switch the config's env to the tp2 set (FNX_EXPERT_RAM_GIB=0 + FNX_SWAP_*).
# NCCL (FNX_PF_RCCL) stays OFF: the system libnccl 2.29.7 has no sm_75 kernels (needs an NCCL for Turing).
# The iq3_s (8080) / swift (8081) servers must be stopped first - the run wants all four cards.
# Listens on 0.0.0.0:8083. Stop: close this window, or: pkill -f 'serve/server.py.*strata-iq3_s-tp4'
cd /home/akuksov/projects/quad2080ti/tirex999/STRATA-TP || exit 1
exec /home/akuksov/projects/quad2080ti/tirex999/STRATA/terminal/.venv/bin/python terminal/serve/server.py \
  --engine strata --config terminal/strata-iq3_s-tp4.json --host 0.0.0.0 --port 8083 "$@"
