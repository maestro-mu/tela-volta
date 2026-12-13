#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$e/build.sh"
ccache g++-14 "${flags[@]}" source/native/tests/volta/vision_tokens.cpp tmp/before.cpp "${libs[@]}" -o tmp/before
if tmp/before source/native/assets/qwen2-tokenizer "$f/prompt.txt" > logs/before.log 2>&1; then exit 1; fi
grep 'invalid tap' logs/before.log
ccache g++-14 "${flags[@]}" -fno-fast-math -ffp-contract=off tmp/text-before.cpp tmp/f32-before.cpp "${libs[@]}" -o tmp/text-before
if python3 locked.py tmp/text-before >logs/text-before.log 2>&1; then exit 1; fi
grep 'TE failure retained pinned staging' logs/text-before.log
