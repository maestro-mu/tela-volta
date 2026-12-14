#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
prev=$here/../phase-3b.3-8b
source "$here/../phase-3b.3-7.1/env.sh"
case "$1" in
  build)
    bash "$prev/build.sh" b4
    cmake --build "$b" --parallel 4 --target test_volta_trajectory_api
    python3 "$here/probes.py" observe >logs/observe.log
    ctest --test-dir "$b" -L cpu --no-tests=error --output-on-failure >logs/cpu.log
    grep -F '0 tests failed out of 13' logs/cpu.log
    if grep -E 'Skipped|Not Run' logs/cpu.log; then exit 1; fi
    ;;
  short)
    bash "$prev/gates.sh" short
    python3 "$prev/boundary.py" --short >logs/check-short.json
    ;;
  transfer)
    python3 locked.py env LD_LIBRARY_PATH="$PWD/cancel" CANCEL_AT=transfer "${api[@]}" transfer -
    ;;
  final)
    # Keep the pre-removal runs distinct. The final build uses the same flags and checks as 8B.
    mkdir logs/checked run/checked
    mv logs/{b4.sha256,b4-build.log,observe.log,cpu.log,short-suite.log,short.json,check-short.json,transfer.log} logs/checked/
    for name in lcm res1 toy-lcm toy-res; do
      mv logs/{"$name","$name"-cli}.log logs/checked/
      mv run/"$name" run/{"$name","$name"-cli}.mp4 run/checked/
    done
    mv logs/{short-api,base-toy-*}.log logs/checked/
    mv run/short-api.mp4 run/base-toy-* run/checked/
    bash "$here/gates.sh" build
    bash "$here/gates.sh" clean
    ;;
  clean)
    sed -e 's|here=$(dirname "$0")|here=source/docs/volta/ref2va/evidence/phase-3b.3-8b|' \
        -e 's|python3 "$here/observe.py"|python3 "$here/../phase-3b.3-8c-front/probes.py" observe|' \
        "$prev/build.sh" >tmp/clean.sh
    bash tmp/clean.sh
    cmake --build "$b" --parallel 4 --target test_volta_trajectory_api
    ;;
  full)
    sha256sum -c logs/b4.sha256
    cp "$prev/pcm.log" logs/pcm.log
    python3 "$here/probes.py" profile
    for label in lcm-full res toy; do
      echo "start $label $(date -Is)"
      bash tmp/full.sh "$label" >"logs/$label-profile.log" 2>&1
      tail -5 "logs/$label-profile.log"
    done
    for label in lcm-full res toy; do
      echo "observe $label $(date -Is)"
      bash "$prev/full.sh" "$label" observe >"logs/observed-$label.log" 2>&1
      tail -3 "logs/observed-$label.log"
    done
    python3 "$prev/boundary.py" >logs/boundary.json
    ;;
  *) exit 2 ;;
esac
