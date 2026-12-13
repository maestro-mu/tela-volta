#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exe=test_volta_ref2va_request
cmp base/"$exe" "$b"/"$exe"
for path in base "$b" ../tela-phase3b3-{6,3}/build-sm70; do
  sha256sum "$path/$exe"
  objcopy -O binary --only-section=.text "$path/$exe" tmp/fixed-text
  sha256sum tmp/fixed-text
done
other=../tela-phase3b3-3/reference-native-1/result
python3 locked.py "$b/$exe" "$checkpoint" "$f/full-request.safetensors" run/fixed eight
for path in "$other"/*.safetensors; do
  file="run/fixed/result/${path##*/}"
  cmp "$path" "$file"
  sha256sum "$file"
done
