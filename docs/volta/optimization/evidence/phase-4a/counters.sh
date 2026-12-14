#!/bin/bash
# The SDK helpers are read in place, never copied or packaged.
set -euo pipefail
umask 077
cuda=/usr/local/cuda-12.9
samples=$cuda/extras/CUPTI/samples
flags=(-std=c++20 -Wall -Wextra -Werror -Wno-missing-field-initializers -I"$cuda/include")
libs=(-L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcupti -lcuda)
lock=(python3 source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py)
ccache g++-14 "${flags[@]}" access.cpp "${libs[@]}" -o access
"${lock[@]}" ./access
ccache g++-14 "${flags[@]}" -O3 -Iobserved -Isource/native/src -isystem "$samples/common" \
  -isystem "$samples/range_profiling" -c range.cpp -o observed/range.o
sym=$(awk '/SYMBOL_gemm/ {gsub(/"/,"",$3); print $3}' observed/symbols.h)
g++-14 observed/{range,reference}.o -Wl,--wrap="$sym" -Lbuild-sm70 -ltela_kernels -ltela_core \
  "${libs[@]}" -lcublasLt -lcudart -lrt -lpthread -ldl -o observed/range
"${lock[@]}" ./observed/range counter
