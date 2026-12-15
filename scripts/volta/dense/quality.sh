#!/usr/bin/env bash
# Separate FP64 binary. Keep cuBLAS and real input handling out of the profiler.
set -euo pipefail
umask 077
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
export PATH=/usr/local/cuda-12.9/bin:$PATH TMPDIR=$PWD/tmp
read -ra variants <variants
symbol=$(nm prepare.o | awk '/ U .*compat8dispatch/ {print $2}')
test -n "$symbol"
flags=(-std=c++20 -O3 -DNDEBUG -I"${SRC:?}/native/src" -I"$SRC/native/include" -I/usr/local/cuda-12.9/include)
ccache nvcc -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 -Wno-deprecated-gpu-targets \
  "${flags[@]}" -Xptxas=-v -lineinfo -c reference.cu -o reference.o
ccache g++-14 "${flags[@]}" -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-missing-field-initializers \
  -DQUALITY -include reference.h -c bench.cpp -o quality.o
g++-14 quality.o reference.o compare.o scaled.o route.o component.o prepare.o "${variants[@]/%/.o}" \
  -Wl,--wrap="$symbol" "${CORE:?}" -L/usr/local/cuda-12.9/lib64 -Wl,-rpath,/usr/local/cuda-12.9/lib64 \
  -lcublas -lcudart -lpthread -ldl -o quality
sha256sum quality
