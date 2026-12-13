#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
prev=../tela-phase3b3-6/run
for kind in cli api; do
  name=run/short-$kind
  cmd=(observed/tela "${common[@]}" "${ref[@]}" "${short[@]}" -o "$name.mp4")
  if [[ $kind = api ]]; then
    cmd=(env LD_LIBRARY_PATH="$PWD/observed-api" "$b/test_volta_ref2va_api" "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots" short "$name.mp4")
  fi
  python3 locked.py env OBSERVE=short TRACE_DIR="$name" "${cmd[@]}" >logs/short-$kind.log 2>&1
  cmp "$name.mp4" "$prev/D.mp4"
  cmp "$name/request.safetensors" "$prev/D.safetensors"
  for file in "$prev/D-eight/result/"*.safetensors; do
    cmp "$file" "$name/result/${file##*/}"
  done
  for file in latent-0 prediction-0 reference; do
    cmp "$prev/D-one/result/$file.safetensors" "$name/result/$file.safetensors"
  done
  sha256sum "$name.mp4" "$name/request.safetensors" "$name/result/"*.safetensors
done
