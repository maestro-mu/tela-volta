#!/usr/bin/env bash
# Called only from gpu.sh under the shared lock. The shell and redirections stay unprivileged.
set -euo pipefail
test "$(id -u)" != 0
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
test "$(stat -c %a .)" = 700
test -n "${BENCH_SHA256:?verify l0 against build.log and supply its SHA-256}"
test ! -L l0
test -x l0
test "$(realpath /usr/local/bin/ncu)" = /opt/nvidia/nsight-compute/2025.2.1/ncu
ncu=/usr/local/bin/ncu
"$ncu" --config-file off --query-metrics --chips gv100 --query-metrics-mode all > tmp/gv100.txt
awk '/^[a-z0-9]+__/ {print $1}' tmp/gv100.txt | sort -u > tmp/names
flags=(--config-file off --clock-control none --cache-control all --replay-mode kernel
       --launch-count 1 --csv --print-units base)
work=$(mktemp -d "$PWD/tmp/ncu.XXXXXXXX")
cleanup() {
  if ! pgrep -x 'ncu|ncu-ui' >/dev/null && [[ -f "$work/nsight-compute-lock" &&
      ! -L "$work/nsight-compute-lock" && ! -s "$work/nsight-compute-lock" ]]; then
    unlink "$work/nsight-compute-lock"
  fi
  rmdir "$work"
}
trap cleanup EXIT

profile() {
  local path=$1 group=$2 case_name=$3 mode=$4 variant=$5
  if pgrep -x 'ncu|ncu-ui' >/dev/null; then echo "another profiler active"; exit 2; fi
  if lslocks -n -o PATH | grep -F 'nsight-compute-lock'; then exit 2; fi
  echo "$BENCH_SHA256  l0" | sha256sum -c -
  nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.free,utilization.gpu --format=csv
  echo "$path $case_name $mode $variant $group"
  local skip=0
  if [[ "$variant" == S ]]; then skip=1; fi
  sudo -n TMPDIR="$work" /usr/local/bin/ncu "${flags[@]}" --launch-skip "$skip" --metrics "$group" \
    "$PWD/l0" "$case_name" "$mode" "$variant" > "$path" 2>&1 || { cat "$path"; exit 1; }
  grep -Eq '^"[01]"' "$path"
  sleep 2
}

grep -Fxq sm__ctas_launched.sum tmp/names
profile tmp/cta.log sm__ctas_launched.sum forced p20 M
grep -F '"sm__ctas_launched.sum","block","54"' tmp/cta.log


collect() {
  local group=$1 metric
  shift
  local selected=()
  for metric in "$@"; do
    if grep -Fxq "$metric" tmp/names; then selected+=("$metric"); else echo "missing $metric"; fi
  done
  local IFS=,
  test "${#selected[@]}" -gt 0
  profile "tmp/$group-M.log" "${selected[*]}" full p20 M
  profile "tmp/$group-S.log" "${selected[*]}" full p20 S
}

collect compute sm__ctas_launched.sum sm__inst_executed_pipe_tensor_op_hmma.sum \
  sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
  sm__throughput.avg.pct_of_peak_sustained_elapsed sm__warps_active.avg.pct_of_peak_sustained_active \
  smsp__warps_active.avg.per_cycle_active smsp__warps_eligible.avg.per_cycle_active \
  smsp__issue_active.avg.pct_of_peak_sustained_active smsp__inst_executed.sum
collect memory dram__bytes_read.sum dram__bytes_write.sum dram__throughput.avg.pct_of_peak_sustained_elapsed \
  lts__t_sector_hit_rate.pct lts__throughput.avg.pct_of_peak_sustained_elapsed lts__t_sectors_op_read.sum \
  l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed \
  l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.per_second sm__sass_inst_executed_op_local.sum
mapfile -t stalls < <(grep -E '^smsp__warp_issue_stalled_.*_per_warp_active\.pct$' tmp/names)
collect stalls "${stalls[@]}"
