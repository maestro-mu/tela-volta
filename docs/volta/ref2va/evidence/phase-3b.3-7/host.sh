#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
flags=(-O1 -g1 -std=c++20 -DTELA_STATIC -DTELA_VOLTA_DENSE=1 -fno-pie -no-pie -fsanitize=address,undefined
       -fno-sanitize-recover=all -fno-omit-frame-pointer -Wall -Wextra -Wno-dangling-reference -Wno-missing-field-initializers
       -Isource/native/src -Isource/native/include -Isource/native/tests -isystem source/native/third_party -I/usr/local/cuda-12.9/include)
libs=(-L "$b" -Wl,--start-group -ltela_engine -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs
      -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group
      -L /usr/local/cuda-12.9/lib64 -lcudart -lcublasLt -pthread -ldl -lrt)
src=(models/h3/{pipeline_dense,sheets,options,cache,geometry,pack} models/qwen3vl/f32 engine/c_api)
objs=()
pids=()
compile() {
  ccache g++-14 "${flags[@]}" -c "source/native/src/$1.cpp" -o "tmp/${1##*/}.o"
}
for file in "${src[@]}"; do
  compile "$file" &
  pids+=("$!")
  objs+=("tmp/${file##*/}.o")
  if (( ${#objs[@]} % 2 == 0 )); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
for name in cpu/text_precision cpu/engine_cache volta/ref2va_api; do
  ccache g++-14 "${flags[@]}" "source/native/tests/$name.cpp" "${objs[@]}" "${libs[@]}" -o "tmp/asan-${name##*/}"
done
export ASAN_OPTIONS=detect_leaks=1:protect_shadow_gap=0
tmp/asan-text_precision
tmp/asan-engine_cache
python3 locked.py tmp/asan-ref2va_api "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots" short run/asan.mp4
cmp run/asan.mp4 run/final-cli.mp4
