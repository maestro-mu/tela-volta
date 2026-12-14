#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
test "$(stat -c %a .)" = 700
test "$PWD" != "$D" && test "$PWD" != "$A"
test ! -L data
export PYTHONPATH="$PWD:$A:$PYTHONPATH"
mkdir -p export
# Reuse D's lock, idle checks and context snapshots, without its action dispatch.
source <(sed '/^case "\$1" in/,$d' "$D/gpu.sh")
case "$1" in
  bench)
    for name in full v qk mixed; do
      mkdir -p "data/$name"
      ln -sfn "$D/data/$name/fp" "data/$name/fp"
      cp "$D/data/$name/description" "data/$name/"
    done
    head -5 "$D/bench.jobs" | grep -v '^pair ' >bench.jobs
    for variant in k0 k15 k14 fp32; do
      nvidia-smi --query-gpu="$query" --format=csv
      echo "$variant"
      "./$variant" <bench.jobs >"export/$variant.bench.csv" 2>"export/$variant.memory"
      awk -F, 'NR>1 && ($6!=0 || $7!=0 || $8+$9!=56){exit 1} END{if(NR!=45)exit 1}' "export/$variant.bench.csv"
    done
    ;;
  numeric|corpus|sweep) python3 -B tests.py "$1" ;;
  tiles)
    ./tiles >tmp/tile.csv 2>export/tiles-time.csv
    for kind in memcheck initcheck racecheck synccheck; do
      echo "tiles $kind"
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./tiles check >/dev/null
    done
    ;;
  extra) python3 -B extra.py ;;
  micro) ./micro >export/micro.csv ;;
  sanitize)
    for variant in k15 fp32; do
      for kind in memcheck initcheck racecheck synccheck; do
        echo "$variant $kind"
        compute-sanitizer --tool "$kind" --error-exitcode 3 "./$variant" <sanitize.jobs
      done
    done
    ;;
  regression) ctest --test-dir "$PREV/tests70" --output-on-failure -R '^volta_component$' --no-tests=error ;;
  counters) bash profile.sh ;;
  *) exit 2 ;;
esac
sleep 2
snapshot "after $1"
