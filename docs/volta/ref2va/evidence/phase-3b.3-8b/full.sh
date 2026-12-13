#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
source "$here/../phase-3b.3-7.1/env.sh"
archive=$HOME/tela-phase3b3-7.1/run
label=${1:?lcm-full, res or toy}
case "$label" in
  lcm-full) args=("${common[@]}" "${ref[@]}"); repeats=2 ;;
  res) args=("${res[@]}" "${ref[@]}"); repeats=2 ;;
  toy) args=("${common[@]:0:${#common[@]}-2}" "${toy[@]}"); repeats=1 ;;
  *) exit 2 ;;
esac
if [[ ${2:-} == observe ]]; then
  out="run/observed-$label.mp4"
  test ! -e "$out"
  python3 locked.py env OBSERVE=full observed/tela "${args[@]}" "${full[@]}" -o "$out"
  cmp "$out" "$archive/$label.mp4"
  sha256sum "$out"
  exit
fi
test ! -e "run/$label.mp4" && test ! -e "run/${label}_00001.mp4" || exit 1
python3 locked.py python3 source/scripts/profile_mem.py --repeat "$repeats" --ram-cap 50G \
  --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom \
  --forbid-orphans --timeout-s 1200 --json "logs/$label-memory.json" -- "$PWD/$b/tela" "${args[@]}" \
  "${full[@]}" -o "$PWD/run/$label.mp4"
cmp "run/$label.mp4" "$archive/$label.mp4"
sha256sum "run/$label.mp4"
if ((repeats == 2)); then
  cmp "run/$label.mp4" "run/${label}_00001.mp4"
  sha256sum "run/${label}_00001.mp4"
fi
"$py" -B "$here/media.py" "$label"
