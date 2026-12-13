#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$e/build.sh"
san=(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g -fno-pie)
src=source/native/src/models/qwen3vl
for name in f32 vision_f32 vision_weights qwen3vl_config qwen3vl_tokens; do
  ccache g++-14 "${flags[@]}" "${san[@]}" -isystem source/native/third_party -c "$src/$name.cpp" -o "tmp/$name.o"
done
objs=(tmp/{f32,vision_f32,vision_weights,qwen3vl_config,qwen3vl_tokens}.o)
ccache g++-14 "${flags[@]}" "${san[@]}" -no-pie source/native/tests/volta/vision_tokens.cpp "${objs[@]}" "${libs[@]}" -o tmp/asan-rows
ccache g++-14 "${flags[@]}" "${san[@]}" -no-pie "$e/probe.cpp" "${objs[@]}" "${libs[@]}" -o tmp/asan-probe
ASAN_OPTIONS=detect_leaks=1 tmp/asan-rows source/native/assets/qwen2-tokenizer "$f/prompt.txt"
python3 locked.py env ASAN_OPTIONS=detect_leaks=1:protect_shadow_gap=0 tmp/asan-probe "${probe[@]:1}" lifecycle
ccache g++-14 "${flags[@]}" "${san[@]}" -no-pie -fno-fast-math -ffp-contract=off source/native/tests/volta/text.cpp "${objs[@]}" "${libs[@]}" -o tmp/asan-text
python3 locked.py env ASAN_OPTIONS=detect_leaks=1:protect_shadow_gap=0 tmp/asan-text
