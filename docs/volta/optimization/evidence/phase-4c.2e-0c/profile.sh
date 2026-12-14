#!/usr/bin/env bash
# The previously verified profiler is the only privileged executable.
set -euo pipefail
test "$(id -u)" != 0
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
echo "99d8230a554d98c96d5b7c155803b65a325dcad6c2680fe588fa49190b624c90  $D/counters.sh" | sha256sum -c -
root=$PWD
dir=$(mktemp -d "$root/tmp/measure.XXXXXXXX")
cd "$dir"
mkdir -p tmp data/{full,forced}
for test_name in forced full; do
  cp "$D/data/$test_name"/{description,fp} "data/$test_name/"
done
cp "$D/synthetic.sha256" .
sha256sum -c synthetic.sha256
cp "$root/repair" l0
export BENCH_SHA256=$(awk '$2=="repair" && length($1)==64 {print $1}' "$root/rebuild.raw")
echo "$BENCH_SHA256  l0" | sha256sum -c -
test -O l0 && test ! -L l0
test "$(stat -c %a l0)" = 700
! readelf -d l0 | grep -E 'RPATH|RUNPATH' || exit 2
ldd ./l0
for test_name in forced full; do
  ./l0 "$test_name" >tmp/check.csv
  grep -q "^$test_name,D,p20,normal,0,0,0," tmp/check.csv
done
sed '/^profile forced means/,$d' "$D/counters.sh" >measure.sh
cat >>measure.sh <<'EOF'
profile forced means sm__ctas_launched.sum
grep -F '"sm__ctas_launched.sum","block","54"' tmp/forced-means-0.log
group=sm__ctas_launched.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__sass_inst_executed_op_local.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,sm__sass_thread_inst_executed_ops_dadd_dmul_dfma_pred_on.sum,sm__sass_thread_inst_executed_ops_fadd_fmul_ffma_pred_on.sum
for kernel in head_peak detect compact replay install_rows fast merge_scaled; do
  profile full "$kernel" "$group"
done
EOF
bash measure.sh
for log in tmp/full-*-0.log; do
  grep -E '^"[01]"' "$log" >"$root/tmp/$(basename "$log")"
done
