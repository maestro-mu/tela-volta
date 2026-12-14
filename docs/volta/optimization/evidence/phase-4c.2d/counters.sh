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

sha256sum -c synthetic.sha256
test "$(sha256sum "$ncu" | cut -d' ' -f1)" = a44ff2c735c4dcf66c78f3f430155805d6a0b1f74f26331f98ecec03bfbf3f1a
target=/opt/nvidia/nsight-compute/2025.2.1/target/linux-desktop-glibc_2_11_3-x64/ncu
test "$(sha256sum "$target" | cut -d' ' -f1)" = da5e94a33c67f820e154da8a633755c44eb08b51a61e6fc3662ae592c5f59c82

profile() {
  local input=$1 kernel=$2 group=$3 skip=${4:-0}
  local path="tmp/$input-$kernel-$skip.log"
  if pgrep -x 'ncu|ncu-ui' >/dev/null; then echo "another profiler active"; exit 2; fi
  if lslocks -n -o PATH | grep -F 'nsight-compute-lock'; then exit 2; fi
  echo "$BENCH_SHA256  l0" | sha256sum -c -
  nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.free,utilization.gpu --format=csv
  echo "$input $kernel $group"
  sudo -n TMPDIR="$work" /usr/local/bin/ncu "${flags[@]}" --kernel-name-base function \
    --launch-skip "$skip" --kernel-name "$kernel" --metrics "$group" "$PWD/l0" "$input" > "$path" 2>&1 ||
    { cat "$path"; exit 1; }
  grep -Eq '^"[01]"' "$path" || { cat "$path"; exit 1; }
  sleep 2
}

metrics=(sm__ctas_launched.sum sm__inst_executed_pipe_tensor_op_hmma.sum
  sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
  sm__warps_active.avg.pct_of_peak_sustained_active smsp__warps_eligible.avg.per_cycle_active
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
  dram__bytes_read.sum dram__bytes_write.sum lts__t_sector_hit_rate.pct
  l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed
  l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.per_second sm__sass_inst_executed_op_local.sum
  l1tex__data_pipe_lsu_wavefronts_mem_shared_op_atom.sum
  l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum l1tex__t_requests_pipe_lsu_mem_global_op_red.sum)
for metric in "${metrics[@]}"; do grep -Fxq "$metric" tmp/names || { echo "missing $metric"; exit 1; }; done
profile forced means sm__ctas_launched.sum
grep -F '"sm__ctas_launched.sum","block","54"' tmp/forced-means-0.log
group=$(IFS=,; echo "${metrics[*]}")
profile full means "$group"
profile full means "$group" 1
profile full anchor "$group"
profile full scores "$group"
profile full select_keys "$group"
profile full complement "$group"
profile full summarize "$group"
profile full convert "$group"
