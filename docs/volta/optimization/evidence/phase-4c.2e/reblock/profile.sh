#!/usr/bin/env bash
# Only the pinned ncu command from the previously validated D wrapper may use sudo.
set -euo pipefail
test "$(id -u)" != 0
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
echo "99d8230a554d98c96d5b7c155803b65a325dcad6c2680fe588fa49190b624c90  $D/counters.sh" | sha256sum -c -
root=$PWD
dir=$(mktemp -d "$root/tmp/profile.XXXXXXXX")
cd "$dir"
mkdir -p tmp data/full
cp "$root"/data/bench/{fp,table,description} data/full/
cat >synthetic.sha256 <<'EOF'
c8e530c4cf58c3d8690e596d6114da602ec871edcf2c38cb87b8dedd8acb8e9c  data/full/description
5757e3ead0d0167cb60a40b0db14682f699528925f0900b2ed8315c5f1f9f895  data/full/fp
faaf8a33ab0f655fb1eac83184ccf37a48ab8094c8fa67318a541e0a57c83830  data/full/table
EOF
sha256sum -c synthetic.sha256
cp "$root/rb" l0
export BENCH_SHA256=$(awk '$2=="rb" && length($1)==64 {print $1}' "$root/build.raw")
echo "$BENCH_SHA256  l0" | sha256sum -c -
test -O l0 && test ! -L l0
test "$(stat -c %a l0)" = 700
! readelf -d l0 | grep -E 'RPATH|RUNPATH' || exit 2
ldd ./l0
./l0 full >tmp/check.csv
grep -q '^full,D,p20,normal,0,0,0,' tmp/check.csv
sed '/^profile forced means/,$d' "$D/counters.sh" >measure.sh
cat >>measure.sh <<'EOF'
group=sm__ctas_launched.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__sass_inst_executed_op_local.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,sm__sass_thread_inst_executed_ops_dadd_dmul_dfma_pred_on.sum,sm__sass_thread_inst_executed_ops_fadd_fmul_ffma_pred_on.sum
for kernel in cholesky pack_k norms landmarks row_scores route gather scatter fast merge_scaled; do
  profile full "$kernel" "$group"
done
profile full route "$group" 1
profile full landmarks "$group" 8
EOF
bash measure.sh
for log in tmp/full-*.log; do
  grep -E '^"[01]"' "$log" >"$root/tmp/$(basename "$log")"
done
