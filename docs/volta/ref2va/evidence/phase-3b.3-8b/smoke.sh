#!/usr/bin/env bash
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
phase=${1:?phase}
dir=run/$phase
mkdir -p "$dir"
sha256sum "$b/tela" "$b/libtela.so"
if [[ $phase == b1 || $phase == before ]]; then
  python3 locked.py "$b/test_volta_pipeline" "$checkpoint" "$models" source/native/tests/fixtures/volta_t2va.txt \
    "$dir/pipeline" "$HOME/tela-phase3b3-2/fresh-fixture/inputs.safetensors" --request-only
  [[ $phase != before ]] || exit 1
fi
for label in lcm res1 toy-lcm toy-res; do
  case "$label" in
    lcm) args=("${common[@]}" "${ref[@]}") ;;
    res1) args=("${res[@]}" "${ref[@]}") ;;
    toy-lcm) args=("${common[@]}" "${toy[@]}") ;;
    toy-res) args=("${res[@]}" "${toy[@]}") ;;
  esac
  file=$dir/$label.mp4
  test ! -e "$file"
  python3 locked.py "$b/tela" "${args[@]}" "${short[@]}" -o "$file" >"logs/$phase-$label.log" 2>&1 || {
    tail -10 "logs/$phase-$label.log"
    exit 1
  }
  cmp "$file" "$HOME/tela-phase3b3-8a/run/$label-cli.mp4"
  sha256sum "$file"
done
