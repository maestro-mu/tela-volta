#!/usr/bin/env bash
# Localize changes in elapsed time. This pair stays outside the five-process regression series.
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
sha256sum -c logs/base.sha256
sha256sum -c logs/b4.sha256
for exe in base/tela "$b/tela"; do
  tag=pair-${exe%/tela}
  output=$PWD/run/$tag.mp4
  test ! -e "$output"
  python3 locked.py python3 tmp/profile_mem.py --repeat 1 --ram-cap 50G \
    --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom \
    --forbid-orphans --timeout-s 1200 --json "logs/$tag.json" -- "$PWD/$exe" "${common[@]}" \
    "${ref[@]}" "${full[@]}" -o "$output"
  cmp "$output" run/lcm-full.mp4
  sha256sum "$output"
done
