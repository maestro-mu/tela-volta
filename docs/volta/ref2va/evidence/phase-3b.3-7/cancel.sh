#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for stage in vision upload lm vae video audio; do
  log=logs/cancel-$stage.log
  python3 locked.py env LD_LIBRARY_PATH="$PWD/cancel" CANCEL_AT="$stage" "$b/test_volta_ref2va_api" \
    "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots" cancel - > "$log" 2>&1
  grep -F "cancel_at=$stage " "$log"
  grep 'refused .*cancel' "$log"
  for hit in 0 1; do
    grep "render frames=.*hit=$hit .*rgb=0ea83845286434bef4e42080cacdd9bb82f760c600d1da25638a721aa2b21aa5 pcm=c8d7df7f559b91c45e6809a36d7003e147282cb5744355ddb690cd4b22ef1196" "$log"
  done
  grep -q '^cache prompt=miss sheet=miss' "$log"
  grep -q '^cache prompt=hit sheet=hit' "$log"
done
