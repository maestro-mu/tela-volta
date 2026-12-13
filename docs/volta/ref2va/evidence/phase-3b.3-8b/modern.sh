#!/usr/bin/env bash
set -euo pipefail
label=${1:?base or final}
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
cmake -S source/native -B modern -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DTELA_WARNINGS_AS_ERRORS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cd modern
for name in models/h3/pipeline{,/conditioning,/modern,/encode} models/h3/{request,codecs} engine/registry \
            tests/cpu/{engine_registry,engine_request} tests/volta/contract models/h3/dit_sampler; do
  mapfile -t objects < <(ninja -t targets all | grep -F "/$name.cpp.o:" | cut -d: -f1)
  (("${#objects[@]}" > 0))
  for target in "${objects[@]}"; do
    cmd=$(ninja -t commands "$target" | tail -1)
    [[ "$cmd" == ccache* && "$cmd" == *-Werror* && "$cmd" == *-O3* ]]
    echo "$target -O3 -Werror"
    if [[ $name == models/h3/dit_sampler ]]; then
      log="../logs/sampler-$label.log"
      if ! bash -c "$cmd" >"$log" 2>&1; then
        grep 'build_h3_modes' "$log" | head -1
        grep 'error:' "$log" >"$log.errors"
        cat "$log.errors"
        if grep -vF '[-Werror=stringop-overflow=]' "$log.errors"; then exit 1; fi
        if [[ $label == final ]]; then cmp ../logs/sampler-{base,final}.log.errors; fi
        echo 'dit_sampler.cpp FAILED (GCC 14.3), excluded from compile passes'
        continue
      fi
    else
      bash -c "$cmd"
    fi
    sha256sum "$target"
  done
done
