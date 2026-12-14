#!/usr/bin/env bash
set -euo pipefail
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
unset CACHE PROJECTION
case "$1" in
  smoke)
    printf 'zero_rb p20 normal dump D 1\nodd_rb p20 normal dump D 1\nrb_2-0-0 p20 normal dump D 1\n' |
      ./rb >tmp/smoke.csv ;;
  bench)
    for spec in off:64:11 off:32:11 fixed:64:11 direct:64:44 stage:64:44; do
      IFS=: read -r mode precision runs <<<"$spec"
      echo "bench p20 normal time D $runs" | CACHE="$mode" PROJECTION="$precision" ./rb \
        >"export/$mode$precision.csv" 2>"tmp/$mode$precision.log"
    done ;;
  compare|real) python3 -B compare_rb.py "$1" ;;
  cache)
    python3 -B pair_rb.py
    ./cache_test >export/cache.csv
    H3_HOST_PIN_LIMIT_MB=1 ./cache_test limited ;;
  memory)
    for mode in off stage; do
      CACHE="$mode" python3 -B source/scripts/profile_mem.py --repeat 2 --gpu-index 0 --forbid-nonzero \
        --forbid-oom --forbid-orphans --json "tmp/memory-$mode.json" -- ./rb full
    done ;;
  sanitize)
    for kind in memcheck initcheck racecheck synccheck; do
      echo "$kind"
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./rb <<<"zero_rb p20 normal dump D 1"
      PROJECTION=32 compute-sanitizer --tool "$kind" --error-exitcode 3 ./rb <<<"odd_rb p20 normal dump D 1"
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./cache_test small
    done ;;
  profile) bash profile.sh ;;
  *) exit 2 ;;
esac
