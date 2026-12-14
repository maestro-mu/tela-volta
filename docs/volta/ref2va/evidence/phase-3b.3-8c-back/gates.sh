#!/usr/bin/env bash
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
here=$(dirname "$0")
prev=$here/../phase-3b.3-8b
front=$here/../phase-3b.3-8c-front
case "$1" in
  build)
    bash "$prev/build.sh" b4
    cmake --build build-sm70 --parallel 4 --target test_volta_trajectory_api tela-volta-trajectory
    python3 "$here/observe.py" >logs/observe.log
    ;;
  clean)
    sed -e 's|here=$(dirname "$0")|here=source/docs/volta/ref2va/evidence/phase-3b.3-8b|' \
        -e 's|python3 "$here/observe.py"|python3 "$here/../phase-3b.3-8c-back/observe.py"|' \
        "$prev/build.sh" >tmp/clean.sh
    bash tmp/clean.sh
    cmake --build build-sm70 --parallel 4 --target test_volta_trajectory_api tela-volta-trajectory
    ;;
  short)
    bash "$here/short.sh" final
    cp logs/final-short.json logs/short.json
    source "$here/../phase-3b.3-7.1/env.sh"
    python3 locked.py "${api[@]}" short run/short-api.mp4 >logs/short-api.log 2>&1
    cmp run/{short-api,lcm-cli}.mp4
    ;;
  saved)
    cmake --build build-sm70 --parallel 2 --target test_volta_ref2va_request
    (
      cd build-sm70
      cfg=CMakeFiles/test_volta_ref2va_request.dir
      args=$(sed -n 's/^CXX_.* = //p' "$cfg/flags.make")
      for name in modulation rows; do
        ccache g++-14 $args -c "../$here/$name.cpp" -o "$name.o"
        link=$(sed "s|$cfg/tests/volta/ref2va_request.cpp.o -o test_volta_ref2va_request |$name.o -o $name |; s|,$cfg/link.d|,$name.d|" "$cfg/link.txt")
        eval "$link"
      done
    )
    build-sm70/modulation run/{lcm,res1,toy-lcm,toy-res}/request.safetensors >logs/modulation.log
    (
      source "$here/../phase-3b.3-6/env.sh"
      build-sm70/rows "$q" source/native/assets/qwen2-tokenizer "$old/reference/rgb.u8" "$f/prompt.txt" >logs/rows.log
    )
    bash "$prev/gates.sh" saved
    source "$here/../phase-3b.3-7.1/env.sh"
    python3 locked.py "$b/test_volta_ref2va_request" "$checkpoint" run/lcm/request.safetensors run/lcm-x0 eight >logs/lcm-x0.log 2>&1
    for part in audio video; do cmp run/{lcm,lcm-x0}/result/"$part".safetensors; done
    ;;
  views)
    sed -e 's|here=$(realpath "$(dirname "$0")")|here=source/docs/volta/ref2va/evidence/phase-3b.3-8c-front|' \
        -e 's|cp "$here/new.cpp" tmp/views.cpp|sed s/TrajectoryResult/TrajectoryStats/g "$here/new.cpp" >tmp/views.cpp|' \
        -e 's|-include "$here/views.h"|-include "../$here/views.h"|' "$front/views.sh" >tmp/views.sh
    bash tmp/views.sh invalid
    bash tmp/views.sh resident
    STAGE_REFINER=1 bash tmp/views.sh staged
    (
      cd logs
      for label in invalid resident staged; do
        echo "$label"
        grep -v '^view ' "$label-views.log"
        sha256sum "$label.tsv"
      done
    ) >logs/views.log
    ;;
  sanitizer)
    for tool in memcheck initcheck synccheck racecheck; do
      python3 locked.py compute-sanitizer --error-exitcode 90 --tool "$tool" build-sm70/test_volta_vision >"logs/$tool.log" 2>&1
      tail -4 "logs/$tool.log"
    done
    python3 locked.py compute-sanitizer --error-exitcode 90 --tool memcheck --leak-check full \
      build-sm70/test_volta_text >logs/lm-memcheck.log 2>&1
    tail -6 logs/lm-memcheck.log
    ;;
  *) exit 2 ;;
esac
