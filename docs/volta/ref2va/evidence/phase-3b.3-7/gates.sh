#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
gate() {
  local name=$1
  shift
  echo "$name"
  python3 locked.py "$@" >"logs/$name.log" 2>&1 || { tail -18 "logs/$name.log"; exit 1; }
  tail -4 "logs/$name.log"
}
gate l0 ctest --test-dir "$b" --output-on-failure -L l0 --no-tests=error
gate encoder-l1 ctest --test-dir "$b" --no-tests=error -R '^volta_encoder_shapes$' --output-on-failure
gate vae "$b/test_volta_video_encoder" "$models/vae/minimax_h3_video_vae_fp16.safetensors" "$old/reference" lifecycle
gate pipeline "$b/test_volta_pipeline" "$checkpoint" "$models" source/native/tests/fixtures/volta_t2va.txt \
  run/pipeline "$HOME/tela-phase3b3-2/fresh-fixture/inputs.safetensors" --request-only
gate cli bash "$e/cli.sh"
gate toy-request ./native-request encode "$checkpoint" "$models" source/native/tests/fixtures/volta_t2va.txt \
  "$HOME/tela-phase3b3-2/fresh-fixture/inputs.safetensors" run/toy
for file in inputs.safetensors request.safetensors; do
  cmp "run/toy/$file" "$HOME/tela-phase3b3-2/fresh-fixture/$file"
  sha256sum "run/toy/$file" >>logs/toy-request.log
done
gate lifecycle-final "$b/test_volta_ref2va_api" "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots" lifecycle "$PWD/run/alias.safetensors"
for tool in memcheck initcheck synccheck racecheck; do
  gate "$tool" compute-sanitizer --error-exitcode 90 --tool "$tool" "$b/test_volta_vision"
done
gate vae-memcheck compute-sanitizer --error-exitcode 90 --tool memcheck --leak-check full "$b/test_volta_video_encoder" "$models/vae/minimax_h3_video_vae_fp16.safetensors" "$old/reference" lifecycle
gate leak env LD_LIBRARY_PATH="$PWD/cancel" CANCEL_AT=vae compute-sanitizer --error-exitcode 90 --tool memcheck --leak-check full --launch-count 256 \
  "$b/test_volta_ref2va_api" "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots" cancel -
