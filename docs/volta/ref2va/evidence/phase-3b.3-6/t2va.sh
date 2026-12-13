#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
knots=1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0
python3 locked.py python3 source/scripts/profile_mem.py --repeat 1 --ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 --forbid-nonzero --forbid-oom --forbid-orphans --timeout-s 1200 --json logs/t2va-memory.json -- \
  "$PWD/$b/tela" render --checkpoint "$checkpoint" --models "$models" --prompt "@$PWD/source/native/tests/fixtures/volta_t2va.txt" \
  --size 640x1152 --frames 141 --seed 702026 --sampler lcm --knots "$knots" --cfg 1 --shift 12/3 --spark off --reuse off --audio generate --lora none \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=fp16 --cuda-graph off -o "$PWD/native.mp4"
sha256sum native.mp4
ffmpeg -v error -i native.mp4 -map 0:v:0 -pix_fmt rgb24 -f rawvideo - | sha256sum
ffmpeg -v error -i native.mp4 -map 0:a:0 -f f32le - | sha256sum
