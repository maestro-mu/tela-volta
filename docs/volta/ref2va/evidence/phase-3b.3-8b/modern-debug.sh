#!/usr/bin/env bash
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
b=modern-debug
cmake -S source/native -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DTELA_WARNINGS_AS_ERRORS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
if [[ "${1:-}" == before ]]; then
  # Use Ninja's exact object and link rules with the pre-8B test body.
  pushd "$b" >/dev/null
  target=CMakeFiles/test_volta_contract.dir/tests/volta/contract.cpp.o
  cmd=$(ninja -t commands "$target" | tail -1)
  cmd=${cmd//$target/contract-base.o}
  src=$(realpath ../source/native/tests/volta/contract.cpp)
  [[ "$cmd" == *"$src"* ]]
  bash -c "${cmd//$src/../base/contract.cpp}"
  link=$(ninja -t commands test_volta_contract | tail -1)
  link=${link//$target/contract-base.o}
  if bash -c "${link//-o test_volta_contract/-o contract-base}" >../logs/contract-base.log 2>&1; then exit 1; fi
  grep -m 4 'undefined reference' ../logs/contract-base.log | cut -c1-170
  popd >/dev/null
  if cmake --build "$b" --parallel 4 --target test_volta_contract >logs/contract-before.log 2>&1; then exit 1; fi
  grep -m 4 'undefined reference' logs/contract-before.log | cut -c1-170
  exit
fi
cmake --build "$b" --parallel 4 --target tela-cli libtela.so test_volta_contract \
  test_engine_{registry,request,geometry,cache,pack,modalities_samplers} test_sampler_oracle
ldd -r "$b/libtela.so" >logs/modern-load.log 2>&1
if grep -E 'not found|undefined symbol' logs/modern-load.log; then exit 1; fi
sha256sum "$b"/{libtela.so,tela,libtela_engine.a}
ctest --test-dir "$b" --output-on-failure -L cpu --no-tests=error \
  -R '^(volta_contract|engine_(registry|request|geometry|cache|pack|modalities_samplers)|sampler_oracle)$' >logs/modern-cpu.log
grep -F '100% tests passed, 0 tests failed out of 8' logs/modern-cpu.log
if grep -E 'Skipped|Not Run' logs/modern-cpu.log; then exit 1; fi
