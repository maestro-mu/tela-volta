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
  if pgrep -x 'l0|observe|ncu|compute-sanitizer' >/dev/null; then echo 'test process remains'; exit 2; fi
  echo "no experiment process"
}
snapshot "before $1"
case "$1" in
  smoke)
    mkdir -p data/negative
    cp data/65/{description,qkv,kv,bias,single,single.bits} data/negative/
    reject() {
      rc=0
      ./l0 negative single S 2> tmp/negative.log || rc=$?
      test "$rc" = 1 && grep -Fx "$1" tmp/negative.log || exit 1
    }
    for error in empty overlap hole padding nan inf -inf 33 bias; do
      echo "$error"
      cp data/65/{single,single.bits,qkv,bias} data/negative/
      python3 - "$error" <<'PY'
import sys, struct
from pathlib import Path
x = sys.argv[1]
file = {"empty":"single", "overlap":"single.bits", "hole":"single.bits",
        "padding":"single.bits", "bias":"bias"}.get(x, "qkv")
with (Path("data/negative")/file).open("r+b") as f:
    if file == "single.bits":
        f.write(struct.pack("<I", {"overlap":3, "hole":0, "padding":6}[x]))
    elif file == "single":
        f.write(bytes(2))
    elif file == "bias":
        f.write(struct.pack("<f", float("nan")))
    else:
        f.write(struct.pack("<e", float(x)))
PY
      case "$error" in
        empty) reject 'empty mask' ;;
        overlap|hole|padding) reject 'bad complement' ;;
        bias) reject 'bad bias' ;;
        *) reject 'nonfinite or excessive operand' ;;
      esac
    done
    ./l0 forced p20 S
    ./l0 anchor last S
    ;;
  bench)
    nvidia-smi -i 0 --query-gpu="$query" --format=csv,nounits -lms 200 > telemetry.csv 9>&- &
    monitor=$!
    cleanup() { kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; }
    trap cleanup EXIT
    python3 -c 'import json; print(*(r["case"] for r in json.load(open("packed.json"))))' |
      ./l0 > events.csv 2> memory.log
    cleanup
    trap - EXIT
    ;;
  sanitize)
    for kind in memcheck initcheck racecheck synccheck; do
      for spec in "129 all S" "forced p20 S" "65 single S"; do
        echo "$kind $spec"
        read -r name mode variant <<< "$spec"
        compute-sanitizer --tool "$kind" --error-exitcode 3 ./l0 "$name" "$mode" "$variant"
      done
    done
    ;;
  regression)
    ctest --test-dir tests70 -V -R '^volta_component$' --no-tests=error
    ;;
  repeat)
    # Independent runs. File input and fresh CUDA contexts are outside the Event intervals.
    nvidia-smi -i 0 --query-gpu=timestamp,memory.used,memory.free --format=csv,nounits -lms 100 > peak.csv 9>&- &
    monitor=$!
    cleanup() { kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; }
    trap cleanup EXIT
    for rep in {0..11}; do
      echo "repeat $rep"
      ./l0 full p20 S
      snapshot "exit $rep"
    done
    cleanup
    trap - EXIT
    ;;
  final) sleep 8 ;;
  counters)
    bash counters.sh "${2:-main}"
    ;;
  *) exit 2 ;;
esac
snapshot "end $1"
sleep 3
snapshot "after $1"
