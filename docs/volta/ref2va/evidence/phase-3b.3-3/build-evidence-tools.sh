#!/usr/bin/env bash
set -euo pipefail
work=/home/mune/tela-phase3b3-3
source_dir=$work/source
build_dir=$work/build-sm70
export TMPDIR=$work/tmp
includes=(-I "$source_dir/native/tests" -I "$source_dir/native/src" -I "$source_dir/native/include" -I /usr/local/cuda-12.9/include)
libs=(-L "$build_dir" -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group -L /usr/local/cuda-12.9/lib64 -lcudart -lcublasLt -pthread -ldl -lrt)
flags=(-std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-dangling-reference)
ccache g++-14 "${flags[@]}" "${includes[@]}" "$work/fixture-pack.cpp" "${libs[@]}" -o "$work/fixture-pack"
ccache g++-14 "${flags[@]}" "${includes[@]}" "$work/decode.cpp" "${libs[@]}" -o "$work/decode"
"$work/fixture-pack" "$work/fixture/conditioning.safetensors" /home/mune/tela-phase3b3-2/fresh-fixture/inputs.safetensors "$work/fixture"
