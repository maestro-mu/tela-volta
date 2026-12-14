#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
export PYTHONPATH="$PWD:$B:$A:$PYTHONPATH"
test "$(stat -c %a .)" = 700
test "$PWD" != "$D" && test "$PWD" != "$A" && test "$PWD" != "$B"
test ! -L data
unset PERMILLE NARROW
echo "cde0379c1a83f45608b125f7fd61d08ff7773d6ae8617fdb966ad9a6ecc9b159  $D/gpu.sh" | sha256sum -c -
source <(sed '/^case "\$1" in/,$d' "$D/gpu.sh")
case "$1" in
  bench)
    mkdir -p data/full
    for f in fp description; do ln -sfn "$D/data/full/$f" data/full/; done
    for v in k0 k15 fp32; do
      echo "$v"
      echo 'full p20 normal time D 11' | ./"$v" >"export/$v.csv" 2>"export/$v.memory"
    done
    for rate in 0 1 10 50 100 1000; do
      echo "repair $rate"
      echo 'full p20 normal time D 11' | PERMILLE=$rate ./repair >"export/r$rate.csv" 2>"export/r$rate.memory"
    done ;;
  corpus|numeric|extra|wide|real) python3 -B suite.py "$1" ;;
  regression) ctest --test-dir "$PREV/tests70" --output-on-failure -R '^volta_component$' --no-tests=error ;;
  memory)
    python3 -B "$C/source/scripts/profile_mem.py" --repeat 2 --gpu-index 0 --forbid-nonzero \
      --forbid-oom --forbid-orphans --json tmp/memory.json -- ./repair full ;;
  sanitize)
    cat >tmp/small.jobs <<'EOF'
sweep_309 p20 normal dump D 1
sweep_224 all normal dump D 1
EOF
    cp tmp/small.jobs tmp/check.jobs
    cat >>tmp/check.jobs <<'EOF'
sweep_312 all diagnostic check D 1
fast_summary all strict check D 1
bad3 p20 normal fault3 D 1
EOF
    for kind in memcheck initcheck racecheck synccheck; do
      for v in repair narrow observe; do
        echo "$kind $v"
        cmd=./repair
        jobs=tmp/check.jobs
        unset NARROW
        if [[ $v = narrow ]]; then export NARROW=1; fi
        if [[ $v = observe ]]; then cmd=./observe; jobs=tmp/small.jobs; fi
        compute-sanitizer --tool "$kind" --error-exitcode 3 "$cmd" <"$jobs"
      done
    done ;;
  challenge) python3 -B challenge.py ;;
  profile) bash profile.sh ;;
  *) exit 2 ;;
esac
sleep 2
snapshot "after $1"
! pgrep -x 'repair|observe|k15|k0|fp32'
