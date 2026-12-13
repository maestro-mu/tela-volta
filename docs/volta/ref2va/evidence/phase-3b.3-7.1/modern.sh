#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cmake -S source/native -B modern -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DTELA_WARNINGS_AS_ERRORS=ON
cd modern
ninja -t targets all | grep -E '/(models/h3/(dit_sampler|dit_step)|tests/cpu/(engine_request|sampler_oracle))\.cpp.o:' | cut -d: -f1 >targets.txt
test "$(wc -l <targets.txt)" -eq 4
while read -r target; do
  cmd=$(ninja -t commands "$target" | tail -1)
  [[ "$cmd" == ccache* && "$cmd" == *-Werror* ]]
  if [[ "$target" == */dit_sampler.cpp.o ]]; then
    base=${cmd% -c *}
    if bash -c "$base -c ../base/dit_sampler.cpp" >../logs/modern-base.log 2>&1; then
      echo "baseline passed -O3"
      bash -c "$cmd"
    else
      grep 'error:' ../logs/modern-base.log
      if ! bash -c "$cmd" >../logs/modern-O3.log 2>&1; then
        diff <(grep 'error:' ../logs/modern-base.log) <(grep 'error:' ../logs/modern-O3.log)
        echo "same -O3 diagnostic as 876c4d7, testing -O2 -Werror"
        if ! bash -c "${cmd/-O3/-O2}" >../logs/modern-O2.log 2>&1; then
          diff <(grep 'error:' ../logs/modern-base.log) <(grep 'error:' ../logs/modern-O2.log)
          echo "same diagnostic at -O2, compiling at -O1 -Werror"
          bash -c "${cmd/-O3/-O1}"
        fi
      fi
    fi
  else
    bash -c "$cmd"
  fi
  sha256sum "$target"
done <targets.txt
