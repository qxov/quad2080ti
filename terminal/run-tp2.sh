#!/bin/sh
# TP2: Qwen3.8-Flash-Next IQ3_S, tensor parallel across cards 0+3 - one NVLink pair (2x25.78 GB/s).
# strata-split-2 + the community TP/NVLink patch (strata_tp_gravity, see split-tp-patch).
# The patched split keeps its inter-GPU sync on NVLink (cudaDeviceEnablePeerAccess; FNX_PEER=1 by default).
# NCCL (FNX_PF_RCCL=1 + FNX_RCCL_LIB) is left OFF: the system libnccl 2.29.7 has no sm_75 kernels -
# enable it only with an NCCL compiled for Turing, like the patch author built for his rig.
# The iq3_s (8080) / swift (8081) servers must be stopped first - the run wants the two cards to itself.
# Listens on 0.0.0.0:8082. Stop: close this window, or: pkill -f 'serve/server.py.*strata-iq3_s-tp2'
cd /home/akuksov/projects/quad2080ti/tirex999/STRATA-TP || exit 1
exec /home/akuksov/projects/quad2080ti/tirex999/STRATA/terminal/.venv/bin/python terminal/serve/server.py \
  --engine strata --config terminal/strata-iq3_s-tp2.json --host 0.0.0.0 --port 8082 "$@"
