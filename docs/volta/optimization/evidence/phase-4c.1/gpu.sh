#!/usr/bin/env bash
# Run from a private directory on disk. Do not run this script as root.
set -euo pipefail
umask 077
export PATH=/usr/local/cuda-12.9/bin:$PATH CUDA_VISIBLE_DEVICES=0 TMPDIR=$PWD/tmp
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
query=timestamp,name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.free
nvidia-smi --query-gpu="$query" --format=csv
for attempt in 1 2 3; do
  read -r free busy < <(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  if (( free < 30000 || busy > 1 )); then echo 'GPU busy' >&2; exit 2; fi
  sleep 1
done
case "$1" in
  smoke)
    mkdir -p data/negative
    echo '65 1 empty' > data/negative/description
    printf '\0\0\1\0' > data/negative/empty
    rc=0
    ./l0 negative empty 2> tmp/negative.log || rc=$?
    test "$rc" = 1 && grep -Fx 'empty mask' tmp/negative.log || exit 1
    ./l0 forced p20
    ./l0 65 dense
    ;;
  bench)
    nvidia-smi -i 0 --query-gpu="$query" --format=csv,nounits -lms 200 > telemetry.csv 9>&- &
    monitor=$!
    cleanup() { kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; }
    trap cleanup EXIT
    python3 -c 'import json; print(*(r["name"] for r in json.load(open("fixtures.json"))))' |
      ./l0 > events.csv 2> memory.log
    cleanup
    trap - EXIT
    ;;
  sanitize)
    for kind in memcheck initcheck racecheck synccheck; do
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 129 all
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 forced p20
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 65 dense
    done
    ;;
  trace)
    out=$(mktemp -d tmp/nsys.XXXXXX)
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$out/short" ./l0 forced p20
    nsys stats --report cuda_gpu_kern_sum "$out/short.nsys-rep"
    rc=0
    ncu --query-metrics > tmp/list 2>&1 || rc=$?
    if grep -q ERR_NVGPUCTRPERM tmp/list; then
      cat tmp/list
    else
      test "$rc" = 0
      grep -E '^(sm__inst_executed_pipe_tensor|dram__bytes|sm__ctas_launched|sm__warps_active|lts__t_sector_hit_rate)\b' tmp/list
    fi
    ;;
  *) exit 2 ;;
esac
sleep 2
nvidia-smi --query-gpu="$query" --format=csv
