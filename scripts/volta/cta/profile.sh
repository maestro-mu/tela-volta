#!/usr/bin/env bash
# Invoke only from gpu.sh, after ordinary-user numerical and timing runs.
set -euo pipefail
test "$(id -u)" != 0
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
test "$(stat -c %a .)" = 700
test "$(stat -c %a tmp)" = 700
test -O l0 && test -x l0 && test ! -L l0
test -n "${BENCH_SHA256:?supply the independently checked l0 digest}"
test "$(wc -l <shapes.csv)" = 85
test "$(wc -l <samples.csv)" = 513
ncu=/usr/local/bin/ncu
target=/opt/nvidia/nsight-compute/2025.2.1/target/linux-desktop-glibc_2_11_3-x64/ncu
test "$(realpath "$ncu")" = /opt/nvidia/nsight-compute/2025.2.1/ncu
test "$(sha256sum "$ncu" | cut -d' ' -f1)" = a44ff2c735c4dcf66c78f3f430155805d6a0b1f74f26331f98ecec03bfbf3f1a
test "$(sha256sum "$target" | cut -d' ' -f1)" = da5e94a33c67f820e154da8a633755c44eb08b51a61e6fc3662ae592c5f59c82
"$ncu" --version
"$ncu" --config-file off --query-metrics --chips gv100 --query-metrics-mode all >tmp/gv100.txt
awk '/^[a-z0-9]+__/ {print $1}' tmp/gv100.txt | sort -u >tmp/names
metrics=(gpu__time_duration.sum sm__ctas_launched.sum sm__inst_executed_pipe_tensor_op_hmma.sum
  sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
  sm__warps_active.avg.pct_of_peak_sustained_active smsp__warps_eligible.avg.per_cycle_active
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
  dram__bytes_read.sum dram__bytes_write.sum lts__t_sector_hit_rate.pct
  sm__sass_inst_executed_op_local.sum smsp__inst_executed.sum smsp__inst_executed_pipe_alu.sum)
for metric in "${metrics[@]}"; do grep -Fxq "$metric" tmp/names || { echo "missing $metric"; exit 1; }; done
metrics+=(launch__registers_per_thread launch__shared_mem_per_block_dynamic launch__shared_mem_per_block_static)
group=$(IFS=,; echo "${metrics[*]}")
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
  local rows=$1 case_name=$2 index=$3 counters=$4 path=$5
  if pgrep -x 'ncu|ncu-ui' >/dev/null; then exit 2; fi
  if lslocks -n -o PATH | grep -F nsight-compute-lock; then exit 2; fi
  echo "$BENCH_SHA256  l0" | sha256sum -c -
  echo "$rows $case_name $index"
  # Same restricted sudo scope as 4C.2D. No input files or real captures.
  sudo -n TMPDIR="$work" /usr/local/bin/ncu --config-file off --clock-control none --cache-control all \
    --replay-mode kernel --launch-count 3 --csv --print-units base --kernel-name-base function \
    --kernel-name 'regex:^(mapped_)?(full|mixed_full|semantic)(<.*>)?$' --metrics "$counters" \
    "$PWD/l0" profile "$rows" "$case_name" "$index" >"$path" 2>&1 || { tail -15 "$path"; exit 1; }
  test "$(grep -c '"sm__ctas_launched.sum"' "$path")" = 3 || { tail -10 "$path"; exit 1; }
  if grep -Eq '==ERROR==|"n/a"' "$path"; then tail -15 "$path"; exit 1; fi
}
profile 734 ordinary current sm__ctas_launched.sum tmp/probe.log
test "$(grep -Fc '"sm__ctas_launched.sum","block","672"' tmp/probe.log)" = 3
if [[ ${REPEAT:-0} == 1 ]]; then
  # Repeat the two controls and placement contrasts in reverse and forward order.
  for rep in 2 3; do
    order=(current query head g64 q64)
    if (( rep == 2 )); then order=(q64 g64 head query current); fi
    for index in "${order[@]}"; do
      profile 30950 ordinary "$index" "$group" "tmp/30950-ordinary-$index-$rep.log"
    done
  done
  exit 0
fi
for rows in 734 30950; do
  for index in current query head g4 g16 g64 g128 q64; do
    for case_name in ordinary mixed; do
      profile "$rows" "$case_name" "$index" "$group" "tmp/$rows-$case_name-$index.log"
    done
  done
done
