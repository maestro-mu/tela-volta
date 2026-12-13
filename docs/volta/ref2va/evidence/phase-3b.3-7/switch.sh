#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python3 locked.py env LD_LIBRARY_PATH="$PWD/observed-api" OBSERVE=switch TRACE_DIR="$PWD/run/full" \
  "$b/test_volta_ref2va_api" "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots" switch run/switch.mp4
cmp run/switch.mp4 run/release.mp4
sha256sum run/switch.mp4 run/full/*
