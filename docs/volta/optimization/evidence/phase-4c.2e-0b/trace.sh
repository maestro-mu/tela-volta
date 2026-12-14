#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
python3 -B trace.py
cd trace
ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
  --ftz=false --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v -lineinfo \
  -DPV_K=15 -include pv.cuh -I. -I"$E/phase-4c.2b" -I"$E/phase-4c.2a" \
  -I"$C/source/native/src" -I"$HOME/tela-phase2c-1cat/flash-attention-v100/kernel/h3" \
  -I"$HOME/tela-phase2c-cutlass/include" \
  -I"$HOME/tela-phase2c-cutlass/examples/41_fused_multi_head_attention" \
  l0.cu -o ../probe
