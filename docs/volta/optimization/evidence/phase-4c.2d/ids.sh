#!/usr/bin/env bash
source env.sh
ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
  -Xptxas=-v ids.cu -o ids
sha256sum ids
cuobjdump --list-elf ids
python3 "$C/source/scripts/check_spills.py" ./ids --strict-hot --all --jobs 1 --json id-spills.json
