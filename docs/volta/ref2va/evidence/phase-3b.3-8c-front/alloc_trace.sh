#!/usr/bin/env bash
# Time only the public CUDA allocation calls in each diagnostic CLI process.
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
cat >tmp/alloc_trace.cpp <<'CPP'
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <dlfcn.h>

using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
static const auto begin = Clock::now();

extern "C" cudaError_t cudaMalloc(void** ptr, std::size_t n) {
  static const auto call = reinterpret_cast<cudaError_t(*)(void**, std::size_t)>(dlsym(RTLD_NEXT,"cudaMalloc"));
  const auto start = Clock::now();
  const auto result = call(ptr, n);
  const double ms = Ms(Clock::now()-start).count();
  if (ms >= 1 || n >= 1024*1024*128)
    std::fprintf(stderr, "alloc at_ms=%.3f bytes=%zu ms=%.3f code=%d\n", Ms(start-begin).count(), n, ms, int(result));
  return result;
}

extern "C" cudaError_t cudaFree(void* ptr) {
  static const auto call = reinterpret_cast<cudaError_t(*)(void*)>(dlsym(RTLD_NEXT,"cudaFree"));
  const auto start = Clock::now();
  const auto result = call(ptr);
  const double ms = Ms(Clock::now()-start).count();
  if (ms >= 1)
    std::fprintf(stderr, "release at_ms=%.3f ms=%.3f code=%d\n", Ms(start-begin).count(), ms, int(result));
  return result;
}
CPP
ccache g++-14 -O2 -Wall -Wextra -Werror -shared -fPIC -std=c++20 -I/usr/local/cuda-12.9/include \
  tmp/alloc_trace.cpp -o tmp/alloc_trace.so -ldl
case "${1:-short}" in
  short) order=(base/tela "$b/tela"); params=("${short[@]}"); expected=lcm-cli; prefix=trace ;;
  full) order=("$b/tela" base/tela); params=("${full[@]}"); expected=lcm-full; prefix=trace-full ;;
  *) exit 2 ;;
esac
for exe in "${order[@]}"; do
  label=$prefix-${exe%/tela}
  file="run/$label.mp4"
  test ! -e "$file"
  python3 locked.py env LD_PRELOAD="$PWD/tmp/alloc_trace.so" "$exe" "${common[@]}" "${ref[@]}" "${params[@]}" \
    -o "$file" >"logs/$label.log" 2>&1
  cmp "$file" "run/$expected.mp4"
  sha256sum "$file"
  grep -E '^alloc |^release |^\[tela:perf\] pack|^clip i=|^exit |^idle ' "logs/$label.log"
done
