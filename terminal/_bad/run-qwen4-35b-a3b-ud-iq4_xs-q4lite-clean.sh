#!/bin/bash
# Qwen4-35B-A3B Unsloth UD-IQ4_XS on the SM75 q4_lite engine, four 22 GB cards, normal layer split.
#
# This uses the already-prepared Unsloth UD-IQ4_XS artifacts (the mix docs/QWEN4_35B.md measured):
#   19 GB 40-block trunk view, the native pack beside it, and the original shard 2 as the PLE table.
# It does not use the 3-shard official Q8_0 set, and it never downloads anything.
#
# Use:
#   ./terminal/run-qwen4-35b-a3b-ud-iq4_xs-q4lite-clean.sh --check-only
#   ./terminal/run-qwen4-35b-a3b-ud-iq4_xs-q4lite-clean.sh
#
# Listens on 0.0.0.0:8084.  Stop: close this window, or:
#   pkill -f "serve/server.py.*strata-qwen4-35b-a3b-ud-iq4_xs-q4lite.clean"
cd /home/akuksov/projects/quad2080ti/tirex999/STRATA-TP-4 || exit 1

CONFIG="terminal/strata-qwen4-35b-a3b-ud-iq4_xs-q4lite.clean.json"
ENGINE="/home/akuksov/projects/quad2080ti/tirex999/STRATA/build-q4lite/strata"
WORK="/home/akuksov/projects/quad2080ti/nonstrata/strata-work"
TRUNK="$WORK/trunk40.gguf"
PACK="$WORK/pack-trunk40"
PLE="/home/akuksov/projects/cline-ai/models/Qwen4-35B-A3B-GGUF-unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
PROFILE="$WORK/expert-profile-40x256.bin"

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
require_file "Qwen4 tokenizer vocab" "$WORK/pack-trunk40/tokenizer/vocab.json"
require_file "prepared 40-block trunk view" "$TRUNK"
require_dir "prepared native pack" "$PACK"
require_file "prepared native pack completion marker" "$PACK/native_experts.txt"
require_file "official PLE shard" "$PLE"
require_file "expert profile" "$PROFILE"

if [ "$status" -ne 0 ]; then
  cat >&2 <<HOW
Unsloth UD-IQ4_XS Qwen4 preparation is incomplete.

Expected the artifacts the docs/QWEN4_35B.md recipe already wrote:
  $TRUNK
  $PACK/native_experts.txt
  $PLE
  $PROFILE
Nothing was downloaded and no server was started.
HOW
  exit 1
fi

if [ "$check_only" -eq 1 ]; then
  echo "Qwen4 Unsloth UD-IQ4_XS preflight passed."
  echo "Config:  $CONFIG"
  echo "Engine:  $ENGINE"
  echo "Pack:    $PACK"
  echo "Trunk:   $TRUNK"
  echo "PLE:     $PLE"
  echo "Port:    8083"
  echo "No server was started."
  exit 0
fi

exec /home/akuksov/projects/quad2080ti/tirex999/STRATA/terminal/.venv/bin/python terminal/serve/server.py \
  --engine strata --config "$CONFIG" --host 0.0.0.0 --port 8083 "${server_args[@]}"
