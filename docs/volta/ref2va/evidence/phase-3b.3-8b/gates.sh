#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
source "$here/../phase-3b.3-7.1/env.sh"
a="$here/../phase-3b.3-8a"
gate() {
  local name=$1
  shift
  echo "$name"
  test ! -e "logs/$name.log"
  python3 locked.py "$@" >"logs/$name.log" 2>&1 || { tail -15 "logs/$name.log"; exit 1; }
  tail -4 "logs/$name.log"
}

case "${1:?suite}" in
  core|api|saved) bash "$a/gpu.sh" "$1" ;;
  short)
    bash "$a/gpu.sh" short
    python3 "$a/compare.py" >logs/short.json
    cmp "$a/short.json" logs/short.json
    gate short-api "${api[@]}" short run/short-api.mp4
    cmp run/{short-api,lcm-cli}.mp4
    ;;
  cancel) bash "$here/../phase-3b.3-7/cancel.sh" ;;
  memcheck)
    gate vae-memcheck compute-sanitizer --error-exitcode 90 --tool memcheck --leak-check full \
      "$b/test_volta_video_encoder" "$models/vae/minimax_h3_video_vae_fp16.safetensors" "$old/reference" lifecycle
    gate cancel-memcheck env LD_LIBRARY_PATH="$PWD/cancel" CANCEL_AT=vae compute-sanitizer --error-exitcode 90 \
      --tool memcheck --leak-check full --launch-count 256 "${api[@]}" cancel -
    bash "$e/gates.sh" leak
    ;;
  *) exit 2 ;;
esac
