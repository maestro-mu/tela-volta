#!/usr/bin/env bash
# Run from a private directory on disk. Do not run this script as root.
set -euo pipefail
umask 077
export PATH=/usr/local/cuda-12.9/bin:$PATH CUDA_VISIBLE_DEVICES=0 TMPDIR=$PWD/tmp
test "$(id -u)" != 0
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
query=timestamp,name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.free
nvidia-smi --query-gpu="$query" --format=csv
for attempt in 1 2 3; do
  read -r free busy < <(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  if (( free < 30000 || busy > 0 )); then echo 'GPU busy' >&2; exit 2; fi
  sleep 1
done
# Idle resident contexts stay in place. Check per-process SM/memory activity too.
nvidia-smi pmon -i 0 -c 2 -s um | awk '!/^#/ {
  print "context", $3, "SM", $4, "memory", $5, "MiB", $10
  if ($4+0 || $5+0) exit 2
}'
snapshot() {
  echo "$1"
  nvidia-smi --query-gpu=timestamp,memory.total,memory.used,memory.free,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader |
    awk -F', ' '{n=split($2,p,"/");print $1,p[n],$3}'
  if pgrep -x 'l0|faults|observe|ncu|compute-sanitizer' >/dev/null; then echo 'test process remains'; exit 2; fi
  echo "no experiment process"
}
snapshot "before $1"
case "$1" in
  smoke|policy|bench|numeric|controls|accepted|pair|timed)
    ./l0 <"$1.jobs" >"$1.csv" 2>"$1.memory"
    ;;
  faults)
    compute-sanitizer --tool memcheck --error-exitcode 3 --log-file tmp/faults.log ./faults >faults.csv
    cat tmp/faults.log
    ;;
  regression)
    ctest --test-dir "$PREV/tests70" -V -R '^volta_component$' --no-tests=error
    ;;
  sanitize)
    for kind in memcheck initcheck racecheck synccheck; do
      echo "$kind"
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 <sanitize.jobs
    done
    ;;
  counters) bash counters.sh ;;
  final) sleep 5 ;;
  *) exit 2 ;;
esac
snapshot "end $1"
sleep 3
snapshot "after $1"
