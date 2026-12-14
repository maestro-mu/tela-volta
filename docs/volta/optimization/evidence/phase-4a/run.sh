#!/bin/bash
# Run in an isolated, private directory on sweet. Do not reuse an output name.
set -euo pipefail
umask 077
evidence=source/docs/volta/ref2va/evidence
source "$evidence/phase-3b.3-7.1/env.sh"
lock=(python3 "$evidence/phase-3b.3-5/locked.py")
case "$1" in
  warmup)
    test ! -e run/warmup.mp4
    "${lock[@]}" "$b/tela" "${common[@]}" "${ref[@]}" "${short[@]}" -o run/warmup.mp4
    cmp run/warmup.mp4 "$HOME/tela-phase3b3-8d/run/lcm-cli.mp4"
    sha256sum run/warmup.mp4
    ;;
  baseline) "${lock[@]}" python3 -u baseline.py ;;
  counters)
    "${lock[@]}" nvprof --metrics achieved_occupancy ./observed/reference counter
    ;;
  rates) "${lock[@]}" ./observed/reference ;;
  short|probe|full)
    test ! -e "run/$1.mp4" && test ! -e "$1.nvvp" || exit 1
    shape=("${short[@]}")
    reference=lcm-cli
    binary=$b/tela
    old_request=$HOME/tela-phase3b3-8d/run/lcm/request.safetensors
    if [[ "$1" != short ]]; then
      binary=observed/tela
      mkdir "run/$1"
      for item in stats.json shapes.json request.safetensors; do test ! -e "$item"; done
    fi
    if [[ "$1" == full ]]; then
      shape=("${full[@]}")
      reference=lcm-full
      old_request=$HOME/tela-phase3b3-7/run/full/request.safetensors
    fi
    "${lock[@]}" /usr/bin/time -f 'profile_wall_s=%e' nvprof --profile-api-trace all \
      --concurrent-kernels on --unified-memory-profiling off --export-profile "$1.nvvp" \
      "$binary" "${common[@]}" "${ref[@]}" "${shape[@]}" -o "run/$1.mp4"
    cmp "run/$1.mp4" "$HOME/tela-phase3b3-8d/run/$reference.mp4"
    sha256sum "run/$1.mp4" "$1.nvvp"
    if [[ "$1" != short ]]; then
      mv stats.json shapes.json request.safetensors "run/$1/"
      sha256sum "run/$1/"{request.safetensors,stats.json,shapes.json}
      cmp "run/$1/request.safetensors" "$old_request"
    fi
    ;;
  *) exit 2 ;;
esac
