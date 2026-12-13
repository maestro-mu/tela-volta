#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
label=$1
test ! -e "run/$label.mp4"
case "$label" in
  B) saved="" ;;
  E|F) saved="run/$label.safetensors"; test -s "$saved" ;;
  *) exit 2 ;;
esac
python3 locked.py env TRACE_DIR="run/$label" COMPARE_REQUEST="$saved" ./capture "${res[@]}" "${ref[@]}" "${full[@]}" -o "run/$label.mp4"
cmp run/B/packed.safetensors "run/$label/packed.safetensors"
if [[ "$label" == B ]]; then
  cmp run/{res,B}.mp4
  cmp run/B/{packed,request}.safetensors
fi
sha256sum "run/$label.mp4" run/"$label"/*
