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
case $1 in
  core)
    gate l0 ctest --test-dir "$b" -L l0 --output-on-failure --no-tests=error
    for tool in memcheck initcheck synccheck racecheck; do
      gate "$tool" compute-sanitizer --error-exitcode 90 --tool "$tool" "$b/test_volta_trajectory"
    done ;;
  cli)
    gate reject bash "$e/reject.sh"
    for steps in 1 2; do
      gate "steps-$steps" "$b/tela" "${res[@]}" "${short[@]}" "${ref[@]}" --steps "$steps" -o "run/steps-$steps.mp4"
    done
    gate t2va "$b/tela" "${res[@]}" "${short[@]}" "${toy[@]}" -o run/t2va.mp4
    gate res-read "$b/tela" render --checkpoint "$checkpoint" --models "$models" --cuda-graph off --spark off --reuse off \
      --lora none --request run/res1/request.safetensors -o run/res-read.safetensors
    gate lcm-read "$b/tela" "${common[@]}" --request "$prior/short-cli/request.safetensors" -o run/lcm-read.safetensors
    "$py" -B - <<'PY'
from safetensors.numpy import load_file
for label, folder in [("res","res1"), ("lcm","lcm")]:
    video = load_file(f"run/{label}-read.safetensors")["video"]
    expected = load_file(f"run/{folder}/result/video.safetensors")["latent"][0]
    assert video.shape == expected.shape and video.tobytes() == expected.tobytes()
    print(label, "saved request video bit-exact")
PY
    ;;
  api)
    gate samplers "${api[@]}" samplers run/samplers.mp4
    cmp run/{samplers,short}.mp4
    gate lifecycle "$b/test_volta_ref2va_request" "$checkpoint" run/res1/request.safetensors run/lifecycle lifecycle
    for part in audio video; do
      cmp run/{res1,lifecycle}/result/"$part".safetensors
    done ;;
  leak)
    gate leak compute-sanitizer --tool memcheck --leak-check full --error-exitcode 90 \
      --kernel-name kns=step_linear_kernel "$b/test_volta_ref2va_request" "$checkpoint" run/res1/request.safetensors run/mem lifecycle ;;
  *) exit 2 ;;
esac
