#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
label=$1
case "$label" in
  res) args=("${res[@]}" "${ref[@]}"); repeats=2 ;;
  lcm-full) args=("${common[@]}" "${ref[@]}"); repeats=1 ;;
  toy) args=("${common[@]:0:${#common[@]}-2}" "${toy[@]}"); repeats=1 ;;
  *) exit 2 ;;
esac
test ! -e run/"$label".mp4
python3 locked.py python3 source/scripts/profile_mem.py --repeat "$repeats" --ram-cap 50G \
  --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom \
  --forbid-orphans --timeout-s 1200 --json "logs/$label-memory.json" -- "$PWD/$b/tela" "${args[@]}" \
  "${full[@]}" -o "$PWD/run/$label.mp4"
sha256sum run/"$label"*.mp4
case "$label" in
  res) cmp run/res{,_00001}.mp4 ;;
  lcm-full) cmp run/lcm-full.mp4 "$prior/release.mp4" ;;
  toy) cmp run/toy.mp4 "$prior/toy.mp4" ;;
esac
