#!/usr/bin/env bash
set -euo pipefail
work=/home/mune/tela-phase3b3-3
export TMPDIR=$work/tmp
for version in current old; do
  if [ "$version" = old ]; then
    source_dir=/home/mune/tela-phase3b3-2/source
    build_dir=/home/mune/tela-phase3b3-2/build-sm70
    extra=(-DPROBE_OLD)
  else
    source_dir=$work/source
    build_dir=$work/build-sm70
    extra=()
  fi
  ccache g++-14 -std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-dangling-reference \
    "${extra[@]}" -I "$source_dir/native/src" -I "$source_dir/native/include" -I /usr/local/cuda-12.9/include \
    "$work/refiner-probe.cpp" -L "$build_dir" -Wl,--start-group -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core \
    -Wl,--end-group -L /usr/local/cuda-12.9/lib64 -lcudart -lcublasLt -pthread -ldl -lrt -o "$work/refiner-probe-$version"
done
