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
case "$1" in
  smoke)
    mkdir -p data/negative
    echo '65 1 empty' > data/negative/description
    printf '\0\0\1\0' > data/negative/empty
    reject() {
      rc=0
      ./l0 negative "$1" C 2> tmp/negative.log || rc=$?
      test "$rc" = 1 && grep -Fx "$2" tmp/negative.log || exit 1
    }
    reject empty 'empty mask'
    echo '1 1 all' > data/negative/description
    printf '\1' > data/negative/all
    for value in nan inf -inf 33; do
      python3 -c 'import struct,sys; print(sys.argv[1], file=sys.stderr); sys.stdout.buffer.write(struct.pack("<e",float(sys.argv[1])) + bytes(3*64*128*2-2))' "$value" > data/negative/qkv
      reject all 'nonfinite or excessive operand'
    done
    ./l0 forced p20 C
    ./l0 65 dense A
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
      for spec in "129 all C" "forced p20 C" "65 single F"; do
        echo "$kind $spec"
        read -r name mode variant <<< "$spec"
        compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 "$name" "$mode" "$variant"
      done
    done
    ;;
  regression)
    ctest --test-dir tests70 -V -R '^volta_component$' --no-tests=error
    ;;
  trace)
    out=$(mktemp -d tmp/nsys.XXXXXX)
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$out/short" ./l0 forced p20 C
    nsys stats --report cuda_gpu_kern_sum "$out/short.nsys-rep"
    ;;
  locality)
    echo locality | ./l0 > locality.csv
    ;;
  counters)
    bash counters.sh "${2:-main}"
    ;;
  *) exit 2 ;;
esac
sleep 2
nvidia-smi --query-gpu="$query" --format=csv
