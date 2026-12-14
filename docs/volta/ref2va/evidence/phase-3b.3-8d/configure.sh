#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
b=$1; arch=$2; type=$3; tests=$4; shift 4
mkdir -p "$b/.cmake/api/v1/query"; touch "$b/.cmake/api/v1/query/codemodel-v2"
cmake -S source/native -B "$b" -DCMAKE_BUILD_TYPE="$type" -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS="$tests" \
  -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "$@"
