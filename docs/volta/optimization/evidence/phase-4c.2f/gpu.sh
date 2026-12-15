#!/usr/bin/env bash
set -euo pipefail
umask 077
test "$(stat -c %a .)" = 700
test "$PWD" != "$R" && test ! -L data
source "$D/env.sh"
unset FIXED_INPUT OPT PROJECTION CACHE
export PYTHONPATH="$PWD:$B:$A:$PYTHONPATH:$HP"
echo "cde0379c1a83f45608b125f7fd61d08ff7773d6ae8617fdb966ad9a6ecc9b159  $D/gpu.sh" | sha256sum -c -
source <(sed '/^case "\$1" in/,$d' "$D/gpu.sh")
case "$1" in
  local)
cp rb.build trial.build; cp rb trial
for v in overlap sinks striped compact limited; do
  echo "bench p20 normal check D 1" | OPT=$v ./trial >tmp/check-$v.csv
  for what in out lse; do cmp data/bench/D.p20.normal.$what "$R/data/bench/D.p20.normal.$what"; done
  echo "$v identical"
  echo "bench p20 normal time D 22" | OPT=pair+$v ./trial >tmp/$v.csv 2>tmp/$v.log
done
    ;;
  middle)
cp rb tmp/middle-bin; cp rb.build variant.build
for item in bench:ids bench:reuse bench:fuse bench:shadow f_mixed:tile f_few:tile f_scaled:tile; do
  IFS=: read -r x v <<<"$item"
  pol=normal
  if [[ $v == shadow ]]; then pol=diagnostic; fi
  echo "$x p20 $pol check D 1" | OPT=overlap+$v ./tmp/middle-bin >tmp/new-$x-$v.csv
  for what in out lse; do
    mv "data/$x/D.p20.$pol.$what" "tmp/$x.$what"
  done
  echo "$x p20 $pol check D 1" | "$R/rb" >tmp/old-$x-$v.csv
  diff <(cut -d, -f1-22 tmp/old-$x-$v.csv) <(cut -d, -f1-22 tmp/new-$x-$v.csv)
  for what in out lse; do cmp "data/$x/D.p20.$pol.$what" "tmp/$x.$what"; done
  echo "$x $v identical"
  echo "$x p20 $pol time D 22" | OPT=pair+overlap+group+$v ./tmp/middle-bin >tmp/$x-$v.csv 2>tmp/$x-$v.log
done
    ;;
  downstream)
cp rb tmp/connected-bin
cp rb.build downstream.build
bash inspect.sh >inspect.raw 2>&1
export OPT=overlap+ids+fuse+shadow+tile+dual+balance+mapped+scatter+arena
bash exercise.sh smoke
python3 -B compare_rb.py compare
bash exercise.sh cache
for item in fuse dual balance values mapped scatter; do
  opt=pair+overlap+ids+group+tile+$item
  if [[ $item != fuse ]]; then opt=$opt+fuse+always; fi
  if [[ $item == mapped || $item == scatter ]]; then opt=$opt+parallel; fi
  echo "bench p20 normal time D 22" | OPT=$opt ./rb >tmp/test-$item.csv 2>tmp/test-$item.log
  echo "done $item"
done
for x in bench f_mixed; do
  echo "$x p20 normal check D 1" | ./rb >tmp/check-$x.csv
  for what in out lse; do cmp "data/$x/D.p20.normal.$what" "$([[ $x == bench ]] && echo "$R/data/bench/D.p20.normal.$what" || echo "tmp/$x.$what")"; done
  echo "$x arena identical"
done
    ;;
  regress)
bash inspect.sh >inspect.raw 2>&1
cp rb k15
FIXED_INPUT=1 python3 -B fixed.py
ctest --test-dir "$PREV/tests70" --output-on-failure -R '^volta_component$' --no-tests=error
bash exercise.sh smoke
bash exercise.sh compare
bash exercise.sh cache
    ;;
  negative)
cp rb tmp/before-guard
cp build.raw before.raw
cp export/rb.sass.log tmp/before.sass
python3 -B - <<'PY'
from pathlib import Path
import numpy as np
from inputs_rb import save
x = np.ones((3,152,2,128),'f4')
x[2,5,1,0] = np.nan
save("v_nan",x,133,np.arange(152))
PY
echo "v_nan p20 normal check D 1" | ./rb >tmp/nan.csv
echo "v_nan p20 normal time D 2" | ./rb >tmp/retry.csv
cut -d, -f1-10 tmp/nan.csv tmp/retry.csv
    ;;
  post)
bash inspect.sh >inspect.raw 2>&1
cmp tmp/before.sass export/rb.sass.log
cp rb k15
python3 -B - <<'PY'
from pathlib import Path
import numpy as np
from inputs_rb import save
x = np.ones((3,152,2,128),'f4')
x[2,5,1,0] = np.nan
save("v_nan",x,133,np.arange(152))
PY
echo "v_nan p20 normal check D 1" | ./rb >tmp/nan.csv
if echo "v_nan p20 normal time D 2" | ./rb >tmp/rejected.csv 2>tmp/rejected.log; then exit 1; fi
grep -Fx "invalid input before repeat" tmp/rejected.log
test "$(wc -l <tmp/rejected.csv)" = 1
cut -d, -f1-10 tmp/nan.csv
for pol in strict diagnostic; do
  echo "v_nan p20 $pol check D 1" | ./rb >tmp/nan-$pol.csv
  cut -d, -f1-10 tmp/nan-$pol.csv
done
python3 -B - <<'PY'
import numpy as np
for p in ['normal','strict','diagnostic']:
    for f in ('out','lse'):
        a = np.fromfile('data/v_nan/D.p20.'+p+'.'+f,'f4')
        assert a.size and np.isnan(a).all()
print("all rejected and invalidated")
PY
    ;;
  finaltests)
for x in bench f_mixed f_scaled f_few; do
  echo "$x p20 normal check D 1" | ./rb >tmp/final-$x.csv
  for what in out lse; do
    if [[ $x == bench ]]; then cmp data/$x/D.p20.normal.$what "$R/data/bench/D.p20.normal.$what"
    else cmp data/$x/D.p20.normal.$what tmp/$x.$what; fi
  done
  if [[ $x == bench ]]; then
    for field in perm engine_y engine_lse; do cmp data/bench/$field "$R/data/bench/$field"; done
  fi
  echo "$x final identical"
done
for spec in off:64:11 off:32:11 direct:64:44 plain:64:11 mixed:64:11; do
  IFS=: read -r mode precision reps <<<"$spec"
  cache=$mode; name=bench; params=overlap+ids+fuse+tile+shadow+dual+balance+mapped+scatter+arena
  if [[ $mode == plain ]]; then cache=off; params=${params%+arena}; fi
  if [[ $mode == mixed ]]; then cache=off; name=f_mixed; fi
  echo "$name p20 normal time D $reps" | CACHE="$cache" PROJECTION="$precision" OPT="$params" ./rb >tmp/$mode$precision.csv 2>tmp/$mode$precision.log
  echo "$spec done"
done
    ;;
  sanitize)
for kind in memcheck initcheck racecheck synccheck; do
  echo "$kind"
  compute-sanitizer --tool "$kind" --error-exitcode 3 ./rb <<<"zero_rb p20 normal check D 1"
  PROJECTION=32 compute-sanitizer --tool "$kind" --error-exitcode 3 ./rb <<<"odd_rb p20 normal check D 1"
  compute-sanitizer --tool "$kind" --error-exitcode 3 ./rb <<<"span_rb p20 diagnostic check D 1"
  compute-sanitizer --tool "$kind" --error-exitcode 3 ./cache_test small
done
    ;;
  memory)
for spec in base plain shared; do
  params=overlap+ids+fuse+tile+shadow+dual+balance+mapped+scatter
  if [[ $spec == base ]]; then params=base; fi
  if [[ $spec == shared ]]; then params=$params+arena; fi
  CACHE=direct OPT="$params" python3 -B source/scripts/profile_mem.py --repeat 2 --gpu-index 0 --forbid-nonzero \
      --forbid-oom --forbid-orphans --json "tmp/memory-$spec.json" -- ./rb full
done
    ;;
  profile)
sed -e 's/for kernel in cholesky .*; do/for kernel in cluster fused apply dual reuse_scores pack_values quantize_rows restore_scatter; do/' \
    -e '/^profile full route /d' "$R/profile.sh" >tmp/profile-f.sh
bash tmp/profile-f.sh
    ;;
  real)
bash exercise.sh real
    ;;
  full)
python3 -B full_rb.py
    ;;
  repeat)
for v in dual balance values mapped scatter; do
  params=overlap+ids+fuse+tile+$v
  if [[ $v == scatter ]]; then params=$params+parallel; fi
  echo "bench p20 normal check D 1" | OPT=$params ./tmp/connected-bin >tmp/single-$v.csv
  for what in out lse; do cmp data/bench/D.p20.normal.$what "$R/data/bench/D.p20.normal.$what"; done
  echo "single $v identical"
done
for v in repeat2 repeat3; do
  echo "bench p20 normal time D 44" | CACHE=direct ./rb >tmp/$v.csv 2>tmp/$v.log
done
    ;;
  *) exit 2 ;;
esac
sleep 2
snapshot "after $1"
! pgrep -x 'rb|k15|cache_test|variant|trial'
