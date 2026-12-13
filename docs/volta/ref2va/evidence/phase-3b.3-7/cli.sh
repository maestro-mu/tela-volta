#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
reject() {
  local name=$1 pattern=$2
  shift 2
  if "$b/tela" "${common[@]}" "${short[@]}" --prompt "$prompt" --seed 703033 -o "run/negative-$name.mp4" "$@" > "tmp/$name.log" 2>&1; then exit 1; fi
  test ! -e "run/negative-$name.mp4"
  echo "$name"
  grep -iE -- "$pattern" "tmp/$name.log" | tail -2
}
printf 'broken PNG' >tmp/broken.png
ffmpeg -nostdin -loglevel error -y -i run/final-api.mp4 -vn tmp/sound.wav
reject missing 'missing.png' --ref tmp/missing.png
reject corrupt 'broken.png|invalid data' --ref tmp/broken.png
reject dims 'positive' --ref "$f/reference.png:0x192"
reject multiple 'at most one sheet' --ref "$f/reference.png" --ref "$f/reference.png"
reject scoped 'unscoped' --ref "$f/reference.png:w0"
reject guide 'reference video and audio' --ref run/final-api.mp4
reject sound 'reference video and audio' --ref tmp/sound.wav
reject graph 'cuda-graph off' --ref "$f/reference.png" --cuda-graph on
reject first 'pins' --ref "$f/reference.png" --first-frame "$f/reference.png"
reject cfg 'CFG1|CFG disabled' --ref "$f/reference.png" --cfg 2
for ext in png mp4 wav; do
  reject "request-$ext" 'cannot be combined with raw references' --request tmp/missing.safetensors --ref "tmp/bad.$ext"
done
