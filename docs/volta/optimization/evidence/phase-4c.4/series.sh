#!/bin/bash
# Private evaluation directory on sweet, only new labels. One lock acquisition per CLI.
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
lock=$HOME/tela-phase4a/source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
for label in "$@"; do
  date
  echo "$label"
  file="logs/$label.log"
  test ! -e "$file"
  case "$label" in
    A[123]|B[123]|C[123]) cmd=(python3 -u run.py "$label") ;;
    detail-A|detail-B|detail-C|detail-Aalt|detail-Calt) cmd=(python3 -u detail.py "${label#detail-}") ;;
    boundary) cmd=(./build/test_volta_spark --quick) ;;
    *) exit 2 ;;
  esac
  python3 "$lock" "${cmd[@]}" > "$file" 2>&1
  tail -3 "$file"
done
echo done
