#!/usr/bin/env bash
set -euo pipefail
work=/home/mune/tela-phase3b3-3
source_dir=$work/source
build_dir=$work/build-sm70
export TMPDIR=$work/tmp
includes=(-I "$source_dir/native/tests" -I "$source_dir/native/src" -I "$source_dir/native/include" -I /usr/local/cuda-12.9/include)
libs=(-L "$build_dir" -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group -L /usr/local/cuda-12.9/lib64 -lcudart -lcublasLt -pthread -ldl -lrt)
ccache g++-14 -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -DTELA_VOLTA_DENSE=1 \
  -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-dangling-reference "${includes[@]}" \
  "$source_dir/native/tests/volta/contract.cpp" "$source_dir/native/src/models/h3/trajectory.cpp" \
  "$source_dir/native/src/models/h3/layout.cpp" "$source_dir/native/src/models/h3/timestep.cpp" \
  "${libs[@]}" -o "$work/host-contract-sanitized"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 "$work/host-contract-sanitized"
