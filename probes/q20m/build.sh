#!/usr/bin/env bash
# builds the q20m probe: this TU plus the engine's real experts.bin unpack (engine/src/split/src/mtp_experts.hpp),
# host code only, the engine's Release flags. Nothing here links CUDA: the probe never opens a card.
set -eu
cd "$(dirname "$0")"
nice -n 19 g++ -std=c++20 -O3 -DNDEBUG -pthread -Wall -Wextra \
    -I ../../engine/src/split/src \
    mtp_threads.cpp -o q20m
echo built: $(pwd)/q20m
