#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for name in B D; do
  for mode in one eight; do
    python3 locked.py "$b/test_volta_ref2va_request" "$checkpoint" "run/$name.safetensors" "run/$name-$mode" "$mode" >"logs/$name-$mode.log" 2>&1
    tail -3 "logs/$name-$mode.log"
  done
  python3 locked.py ./decode "$models" "run/$name-eight/result" "run/$name.mp4" 2>&1 | tee "logs/$name-decode.log"
done
