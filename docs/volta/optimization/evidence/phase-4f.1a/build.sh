#!/usr/bin/env bash
set -euo pipefail
b=${1:?SM70 build directory}
cuda=/usr/local/cuda-12.9
export PATH=$cuda/bin:$PATH TMPDIR=$PWD/tmp
mkdir -p tmp
grep -Eq '^CMAKE_CUDA_ARCHITECTURES:[^=]+=70$' "$b/CMakeCache.txt"
inc=(-Isource/native/src -Isource/native/include)
lib=(-L"$b" -ltela_kernels -ltela_gpu -ltela_kernels -ltela_core -L"$cuda/lib64" -lcudart -lcublas -lcublasLt -lpthread -ldl)
ccache nvcc -ccbin /usr/bin/g++-14 -std=c++20 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets \
  -Xcompiler=-fPIC,-Wall,-Wextra --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v \
  "${inc[@]}" -c probe.cu -o probe.cu.o
g++-14 -shared -o probe.so probe.cu.o "${lib[@]}" -Wl,-z,defs,-rpath,"$cuda/lib64"
ccache g++-14 -std=c++20 -O3 "${inc[@]}" -I"$cuda/include" -fPIC -Dmain=calibration_main \
  -c source/docs/volta/optimization/evidence/phase-4a/reference.cpp -o callback.o
g++-14 -std=c++20 -O3 -I"$cuda/include" -fPIC -shared capture.cpp callback.o "${lib[@]}" \
  -lcupti -o capture.so -Wl,-z,defs,-rpath,"$cuda/lib64"
python3 source/scripts/check_spills.py probe.cu.o "$b/CMakeFiles/tela_kernels.dir/src/kernels/linear/compat/a16.cu.o" \
  --strict-hot --jobs 1 --all --json resources.json
