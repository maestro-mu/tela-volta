#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cuda=/usr/local/cuda-12.9
flags=(-std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -Wall -Wextra -Werror -Wno-missing-field-initializers
       -Wno-dangling-reference -I source/native/tests -I source/native/src -I source/native/include -I "$cuda/include")
libs=(-L build-sm70 -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs
      -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group
      -L "$cuda/lib64" -lcudart -lcublasLt -pthread -ldl -lrt)
ccache g++-14 "${flags[@]}" "$here/probe.cpp" "${libs[@]}" -o probe
ccache g++-14 "${flags[@]}" "$here/../phase-3b.3-3/decode.cpp" "${libs[@]}" -o decode
