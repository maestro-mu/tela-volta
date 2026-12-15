#!/usr/bin/env bash
# Same cooperative lock and idle checks as 4C.2D. Never evict resident clients.
set -euo pipefail
umask 077
test "$(id -u)" != 0
export PATH=/usr/local/cuda-12.9/bin:$PATH CUDA_VISIBLE_DEVICES=0 TMPDIR=$PWD/tmp
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
query=timestamp,name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used
snapshot() {
  echo "$1 $2"
  nvidia-smi -i 0 --query-gpu="$query" --format=csv
  grep -E 'MemAvailable|SwapFree' /proc/meminfo
  if pgrep -x 'l0|oracle|quality|ncu|ncu-ui|compute-sanitizer' >/dev/null; then exit 2; fi
}
snapshot before "$1"
for check in 1 2 3; do
  read -r free busy < <(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  (( free >= 30000 && busy == 0 )) || exit 2
  sleep 1
done
nvidia-smi pmon -i 0 -c 2 -s um | awk '!/^#/ {
  print "context", $3, "SM", $4, "memory", $5, "MiB", $10
  if ($4+0 || $5+0) exit 2
}'
read -ra variants <variants
case "$1" in
  resources)
    echo 'variant,scaling,qk,p,v,epilogue,score,output,warp_q,warp_k,global_q,global_k,warp_p,warp_v,global_v,part,params' >storage.csv
    ./l0 resources >occupancy.csv 2>>storage.csv ;;
  quality)
    ./quality quality "${CAPTURES:?4C.2B capture directory}" >quality.csv ;;
  edges|shapes|focus) ./l0 "$1" >"$1.csv" ;;
  real) ./l0 real "${CAPTURES:?4C.2B capture directory}" >real.csv ;;
  timing)
    nvidia-smi -i 0 --query-gpu="$query" --format=csv,noheader,nounits -lms 500 >telemetry.csv 9>&- &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" || true' EXIT
    ./l0 timing >samples.csv
    kill "$monitor"
    wait "$monitor" || true
    trap - EXIT
    ;;
  oracle)
    for i in "${variants[@]}"; do
      ./oracle "$i" >"tmp/oracle-$i.log" 2>&1 || { tail -12 "tmp/oracle-$i.log"; exit 3; }
      echo "$i"
      tail -2 "tmp/oracle-$i.log"
    done ;;
  sanitize)
    for kind in memcheck initcheck racecheck synccheck; do
      echo "$kind"
      compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 focus
    done ;;
  profile) bash profile.sh ;;
  *) exit 2 ;;
esac
sleep 3
snapshot after "$1"
