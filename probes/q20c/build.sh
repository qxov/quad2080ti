#!/usr/bin/env bash
# builds the q20c probe: host code only, one TU plus the engine's real gguf.cpp, the engine's Release flags.
# Nothing here links CUDA: the probe never opens a card.
set -eu
cd "$(dirname "$0")"
nice -n 19 g++ -std=c++20 -O3 -DNDEBUG -DFNX_27B=0 -pthread -Wall -Wextra \
    -I ../../engine/src/split/src \
    place_equiv.cpp ../../engine/src/split/src/gguf.cpp -o q20c
echo built: $(pwd)/q20c
