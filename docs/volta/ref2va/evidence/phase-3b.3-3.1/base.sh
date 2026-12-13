#!/usr/bin/env bash
set -euo pipefail
export TMPDIR="$PWD/tmp"
for dep in 1cat cutlass; do
  dir="$HOME/tela-phase2c-$dep"
  git -C "$dir" rev-parse HEAD
  test -z "$(git -C "$dir" status --porcelain --untracked-files=no)"
done
test "$(git -C "$HOME/tela-phase2c-1cat" rev-parse HEAD)" = d02a050666497ba88c9c048f656f46ae544fc170
test "$(git -C "$HOME/tela-phase2c-cutlass" rev-parse HEAD)" = da5e086dab31d63815acafdac9a9c5893b1c69e2
cmake -S source/native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DTELA_TESTS=ON -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
cmake --build build --parallel 4 --target tela_volta_dit
sha256sum build/libtela_{core,volta,volta_nn,volta_dit}.a
