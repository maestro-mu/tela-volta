#!/usr/bin/env bash
# Called by run.sh under the exclusive GPU lock. Only the pinned ncu is privileged.
set -euo pipefail
test "$(id -u)" != 0
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
echo "99d8230a554d98c96d5b7c155803b65a325dcad6c2680fe588fa49190b624c90  $D/counters.sh" | sha256sum -c -
root=$PWD
# D's reviewed driver invokes l0 with the literal fixture names forced and full.
# Each invocation sees only two regular synthetic inputs. In the second directory
# 'full' contains D/qk so that selected<false> owns all heads.
for fixture in full qk; do
  dir=$(mktemp -d "$root/tmp/measure.XXXXXXXX")
  cd "$dir"
  mkdir -p tmp data/{full,forced}
  cp "$D"/data/forced/{description,fp} data/forced/
  cp "$D/data/$fixture"/{description,fp} data/full/
  cp "$D/synthetic.sha256" synthetic.sha256
  if [[ $fixture = qk ]]; then
    sed -i 's/^10f5677c5f8e7cea3898c4f973bf675635170a846c76ffa1293c8b239c33c297/132cc4c81e01c80fd1ac44feb2421009eaeaec36e99258d5e9868e52b4a94061/' synthetic.sha256
  fi
  sha256sum -c synthetic.sha256
  sed '/^profile forced means/,$d' "$D/counters.sh" >measure.sh
  cat >>measure.sh <<'EOF'
group=sm__ctas_launched.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__sass_inst_executed_op_local.sum
if [[ $1 = full ]]; then
  profile forced means sm__ctas_launched.sum
  grep -F '"sm__ctas_launched.sum","block","54"' tmp/forced-means-0.log
  profile full fast "$group"
  profile full merge_scaled "$group"
else
  profile full selected "$group"
fi
EOF
  for v in k0 k15 fp32; do
    echo "$fixture $v"
    cp "$root/$v" l0
    if [[ $v = k0 ]]; then
      BENCH_SHA256=54d992bddce89e775839737f718a39cdef38c3ac9be719506552b072d4347bca
    else
      BENCH_SHA256=$(awk -v v="$v" '$2==v && length($1)==64 {print $1}' "$root/build.raw")
    fi
    export BENCH_SHA256
    echo "$BENCH_SHA256  l0" | sha256sum -c -
    test -O l0 && test ! -L l0
    test "$(stat -c %a l0)" = 700
    ! readelf -d l0 | grep -E 'RPATH|RUNPATH' || exit 2
    ldd ./l0
    for test_name in forced full; do
      ./l0 "$test_name" >tmp/check.csv
      grep -q "^$test_name,D,p20,normal,0,0,0," tmp/check.csv
    done
    bash measure.sh "$fixture"
    for log in tmp/full-*-0.log; do
      grep -E '^"[01]"' "$log" >"$root/export/$v.$fixture.$(basename "$log")"
    done
  done
done
