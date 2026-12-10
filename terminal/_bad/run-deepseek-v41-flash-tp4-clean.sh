#!/bin/bash
# DeepSeek-V4.1-Flash marker runner for the 4x RTX 2080 Ti TP4 host.
#
# This runner deliberately does NOT start a server.  Current STRATA-TP-4 refuses DeepSeek
# configs through terminal/serve/server.py and strata_control/retired.py, and the installed
# branch has no working strata-dsv41 serving path here.  The local IQ2_XS set also reports
# tokenizer.ggml.pre = joyai-llm, which the current tokenizer builder does not support.
#
# Files referenced by the marker config stay untouched.
#   model: /home/akuksov/projects/cline-ai/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/
#   config: terminal/strata-deepseek-v41-flash-tp4.blocked.json
cd /home/akuksov/projects/quad2080ti/tirex999/STRATA-TP-4 || exit 1

cat >&2 <<BLOCKED
DeepSeek-V4.1-Flash is not runnable through this STRATA-TP-4 config.

Blocked:
  - terminal/serve/server.py refuses configs whose arch is deepseek41 or whose model_name is DeepSeek.
  - terminal/strata_control/retired.py names DeepSeek as retired in this branch.
  - this host has no installed strata-dsv41 serving engine for the IQ2_XS DeepSeek files.
  - the current tokenizer path does not support joyai-llm.

No server was started and no model file was touched.
BLOCKED

exit 1
