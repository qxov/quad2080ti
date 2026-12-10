#!/bin/bash
# Qwen4-35B-A3B official Q8_0 on the SM75 q4_lite engine, four cards, normal layer split.
# This is not the TP4 tensor-parallel strata-split-4 path: it uses build-q4lite/strata with
# --layer-split auto and the q4_lite native GGUF/pack args.
#
# The official Q8_0 download is not setup-pinned in STRATA-TP-4.  Before this runner can
# start, the 3-shard GGUF must be reduced to a 40-block split-tensor trunk view, packed, and
# given a 40 x 256 expert profile.  This runner only preflights those files; it never downloads.
#
# Use:
#   ./terminal/run-qwen4-35b-a3b-q8_0-q4lite-clean.sh --check-only
#   ./terminal/run-qwen4-35b-a3b-q8_0-q4lite-clean.sh
#
# Listens on 0.0.0.0:8084.  Stop: close this window, or:
#   pkill -f "serve/server.py.*strata-qwen4-35b-a3b-q8_0-q4lite.clean"
cd /home/akuksov/projects/quad2080ti/tirex999/STRATA-TP-4 || exit 1

CONFIG="terminal/strata-qwen4-35b-a3b-q8_0-q4lite.clean.json"
ENGINE="/home/akuksov/projects/quad2080ti/tirex999/STRATA/build-q4lite/strata"
MODEL_DIR="/home/akuksov/projects/cline-ai/models/Qwen4-35B-A3B-GGUF"
TRUNK="$MODEL_DIR/qwen4-35b-a3b-trunk40-q8_0.gguf"
PACK="$MODEL_DIR/pack-Q8_0"
PLE="$MODEL_DIR/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf"
PROFILE="$MODEL_DIR/expert-profile-40x256-q8_0.bin"

check_only=0
server_args=()
for arg in "$@"; do
  case "$arg" in
    --check-only) check_only=1 ;;
    *) server_args+=("$arg") ;;
  esac
done

status=0
missing=""
require_file() {
  local what="$1" path="$2"
  if [ ! -f "$path" ]; then
    echo "MISSING $what: $path" >&2
    missing="$missing $path"
    status=1
  fi
}
require_dir() {
  local what="$1" path="$2"
  if [ ! -d "$path" ]; then
    echo "MISSING $what: $path" >&2
    missing="$missing $path"
    status=1
  fi
}
require_exec() {
  local what="$1" path="$2"
  if [ ! -x "$path" ]; then
    echo "MISSING executable $what: $path" >&2
    missing="$missing $path"
    status=1
  fi
}

require_file "config" "$CONFIG"
require_exec "q4_lite engine" "$ENGINE"
require_file "Qwen4 tokenizer vocab" "/home/akuksov/projects/quad2080ti/nonstrata/strata-work/pack-trunk40/tokenizer/vocab.json"
require_file "official PLE shard" "$PLE"
require_file "prepared 40-block trunk view" "$TRUNK"
require_dir "prepared native pack" "$PACK"
require_file "prepared native pack completion marker" "$PACK/native_experts.txt"
require_file "native pack tokenizer" "$PACK/tokenizer/vocab.json"

if [ ! -f "$PROFILE" ]; then
  if [ "$check_only" -eq 1 ]; then
    echo "MISSING expert profile: $PROFILE" >&2
    echo "  it can be written by: python3 terminal/tools/qwen4_neutral_profile.py \"$PROFILE\"" >&2
    missing="$missing $PROFILE"
    status=1
  elif python3 terminal/tools/qwen4_neutral_profile.py "$PROFILE"; then
    echo "wrote neutral 40 x 256 expert profile: $PROFILE"
  else
    echo "MISSING expert profile, could not write it: $PROFILE" >&2
    missing="$missing $PROFILE"
    status=1
  fi
fi

if [ "$status" -ne 0 ]; then
  cat >&2 <<HOW
Official Q8_0 Qwen4 preparation is incomplete.

Current STRATA-TP-4 has the q4_lite qwen4exp engine and the documented Unsloth GGUF recipe, but the
official Q8_0 set is a 3-shard llama.cpp layout:
  shard 1: metadata, no tensors
  shard 2: routed experts plus per_layer_token_embd.weight
  shard 3: dense/embedding/output tensors
It also carries merged tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) that iq_pack.py refuses.

To make this config launchable later, prepare these paths:
  $TRUNK
  $PACK
  $PROFILE
Then rerun this script.  Nothing was downloaded and no server was started.
HOW
  exit 1
fi

if [ "$check_only" -eq 1 ]; then
  echo "Qwen4 official Q8_0 preflight passed."
  echo "Config:  $CONFIG"
  echo "Engine:  $ENGINE"
  echo "Port:    8083"
  echo "No server was started."
  exit 0
fi

exec /home/akuksov/projects/quad2080ti/tirex999/STRATA/terminal/.venv/bin/python terminal/serve/server.py \
  --engine strata --config "$CONFIG" --host 0.0.0.0 --port 8083 "${server_args[@]}"
