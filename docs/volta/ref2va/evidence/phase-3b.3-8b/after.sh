#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/../phase-3b.3-7.1/env.sh"
archive=$HOME/tela-phase3b3-7.1/run
for label in lcm res1; do
  path="run/b5/$label-read.safetensors"
  python3 locked.py "$b/tela" render --checkpoint "$checkpoint" --models "$models" --cuda-graph off \
    --spark off --reuse off --lora none --request "$archive/$label/request.safetensors" -o "$path"
  cmp "$path" "run/$label-read.safetensors"
  sha256sum "$path"
done
python3 locked.py env LD_LIBRARY_PATH="$PWD/install/lib" "${api[@]}" short run/b5/installed-api.mp4
cmp run/b5/{installed-api,lcm}.mp4
sha256sum run/b5/installed-api.mp4
