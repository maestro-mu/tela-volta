#!/usr/bin/env bash
# Run in a dedicated disk directory on sweet with the two v_tiles files.
set -euo pipefail
src=${1:?specify the v0.1.0 repository root}
test "$(sha256sum "$src/native/src/kernels/attn/compat/prepare.cu" | cut -d' ' -f1)" = 51822f07816d752dec3f267c13a53ec955a55de42c0f6aea4a07781fdd088edf
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
/usr/local/cuda-12.9/bin/nvcc -O3 -std=c++20 -arch=sm_70 -ccbin=g++-14 \
  -I"$src/native/src" -I"$src/native/include" -Xcompiler=-ffunction-sections -Xlinker=--gc-sections \
  v_tiles.cu -o v_tiles
nvidia-smi --query-gpu=name,driver_version,memory.free,utilization.gpu,clocks.sm --format=csv
read -r free busy < <(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
if (( free < 30000 || busy > 1 )); then
  echo 'GPU in use. Exiting before benchmark.' >&2
  exit 2
fi
CUDA_VISIBLE_DEVICES=0 ./v_tiles
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
