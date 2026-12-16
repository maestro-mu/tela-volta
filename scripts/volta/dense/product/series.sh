#!/usr/bin/env bash
# Run from a private evaluation directory prepared as in the Phase 4D.4 README.
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
lock=source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
for label in "$@"; do
  [[ $label =~ ^[ABC][LDK][123p]$ || $label =~ ^[AC]S[123]$ ]]
  unset TELA_VOLTA_V_QUANTIZATION
  case $label in
    ?S?) export TELA_VOLTA_DENSE_KERNEL=demand-k TELA_VOLTA_V_QUANTIZATION=serial ;;
    ?L?) export TELA_VOLTA_DENSE_KERNEL=legacy ;;
    ?D?) export TELA_VOLTA_DENSE_KERNEL=demand ;;
    ?K3) unset TELA_VOLTA_DENSE_KERNEL ;;
    ?K?) export TELA_VOLTA_DENSE_KERNEL=demand-k ;;
  esac
  file=logs/$label.log
  test ! -e "$file"
  echo "$(date -Is) $label ${TELA_VOLTA_DENSE_KERNEL:-default} V=${TELA_VOLTA_V_QUANTIZATION:-auto}"
  if [[ $label == ??p ]]; then
    python3 "$lock" python3 -u profile_product.py "${label:0:2}" >"$file" 2>&1
    output=profiles/${label:0:2}/clip.mp4
  else
    python3 "$lock" python3 -u run.py "$label" >"$file" 2>&1
    output=run/$label.mp4
  fi
  cmp "$output" "$HOME/tela-phase4c4/run/${label:0:1}1.mp4"
  tail -3 "$file"
done
echo "completed $*"
