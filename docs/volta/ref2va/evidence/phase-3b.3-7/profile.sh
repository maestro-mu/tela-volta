#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
label=$1
repeats=1
exe=$PWD/$b/tela
inputs=("${ref[@]}")
case "$label" in
  native) repeats=2; exe=$PWD/observed/tela ;;
  release) repeats=2 ;;
  toy|toy-observed)
    inputs=("${toy[@]}")
    common=("${common[@]:0:${#common[@]}-2}")
    if [[ $label = toy-observed ]]; then exe=$PWD/observed/tela; fi ;;
  *) exit 2 ;;
esac
test ! -e run/"$label".mp4
python3 locked.py python3 source/scripts/profile_mem.py --repeat "$repeats" --ram-cap 50G \
  --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom \
  --forbid-orphans --timeout-s 1200 --json "logs/$label-memory.json" -- "$exe" "${common[@]}" \
  "${inputs[@]}" "${full[@]}" -o "$PWD/run/$label.mp4"
sha256sum run/"$label"*.mp4
