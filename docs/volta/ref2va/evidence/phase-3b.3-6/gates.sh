#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
gate() {
  local name=$1
  shift
  echo "$name"
  python3 locked.py "$@" >"logs/$name.log" 2>&1 || { tail -22 "logs/$name.log"; exit 1; }
  tail -5 "logs/$name.log"
}
gate vision "$b/test_volta_vision"
gate l0 ctest --test-dir "$b" --output-on-failure -L l0 --no-tests=error
gate encoder-l1 ctest --test-dir "$b" --no-tests=error -R '^volta_encoder_shapes$' --output-on-failure
gate vae "$b/test_volta_video_encoder" "$models/vae/minimax_h3_video_vae_fp16.safetensors" "$old/reference" lifecycle
gate toy-request ./native-request encode "$checkpoint" "$models" source/native/tests/fixtures/volta_t2va.txt \
  "$HOME/tela-phase3b3-2/fresh-fixture/inputs.safetensors" toy
for file in inputs.safetensors request.safetensors; do
  cmp "toy/$file" "$HOME/tela-phase3b3-2/fresh-fixture/$file"
  sha256sum "toy/$file" >>logs/toy-request.log
done
for t in memcheck initcheck synccheck racecheck; do
  gate "$t" compute-sanitizer --error-exitcode 90 --tool "$t" "$b/test_volta_vision"
done
gate leak compute-sanitizer --error-exitcode 90 --tool memcheck --leak-check full "${probe[@]}" lifecycle
