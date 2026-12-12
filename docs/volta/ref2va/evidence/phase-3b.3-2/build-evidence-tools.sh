#!/usr/bin/env bash
set -euo pipefail
work=${1:?work directory}
source_dir=$work/source
build_dir=$work/build-sm70
export TMPDIR=$work/tmp
mkdir -p "$TMPDIR"
includes=(-I "$source_dir/native/tests" -I "$source_dir/native/src" -I "$source_dir/native/include" -I /usr/local/cuda-12.9/include)
libs=(-L "$build_dir" -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group -L /usr/local/cuda-12.9/lib64 -lcudart -lcublasLt -pthread -ldl -lrt)
flags=(-std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-dangling-reference)
ccache g++-14 "${flags[@]}" "${includes[@]}" "$work/native-request.cpp" "${libs[@]}" -o "$work/native-request"
ccache g++-14 "${flags[@]}" "${includes[@]}" "$work/fresh-cache.cpp" "${libs[@]}" -o "$work/fresh-cache"
ccache g++-14 "${flags[@]}" -ffunction-sections -fdata-sections "${includes[@]}" -I "$source_dir/native/tests/cpu" \
  "$work/inpaint-pack.cpp" -Wl,--gc-sections "${libs[@]}" -o "$work/inpaint-pack"
"$work/inpaint-pack" > "$work/logs/inpaint-pack.log" 2>&1
