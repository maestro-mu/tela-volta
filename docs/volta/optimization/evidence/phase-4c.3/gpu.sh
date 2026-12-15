set -euo pipefail
source "$D/env.sh"
function build() { cmake --build build --parallel 4 --target "$@"; }
export PYTHONPATH="$F:$B:$A:$PYTHONPATH:$HP"
source <(sed '/^case "\$1" in/,$d' "$D/gpu.sh")
mkdir -p logs metrics run
case "$1" in
 first)
    H3_HOST_PIN_LIMIT_MB=1 ./build/test_volta_spark --pin-limit
    ctest -V --test-dir build -R '^(volta_spark|volta_component|volta_integration|volta_ref2va|volta_trajectory)$' --output-on-failure --no-tests=error
    ;;
 sanitize)
    for tool in memcheck initcheck synccheck racecheck; do
      echo "$tool"
      compute-sanitizer --tool "$tool" --error-exitcode 3 ./build/test_volta_spark --quick
    done ;;
 extra)
    mkdir -p extra/data extra/export
    cd extra
    cp "$F"/{k15,cases.json} .
    FIXED_INPUT=1 python3 -B -c 'from decimal import localcontext; import fixed
with localcontext() as ctx:
    ctx.prec = 150
    fixed.extra()'
    cmp export/extra.csv "$F/public/extra.csv"
    cd .. ;;
 baseline)
    mkdir -p legacy/data legacy/export
    cd legacy
    cp "$F"/{k15,dense,cases.json} .
    FIXED_INPUT=1 python3 -B -c 'import fixed; fixed.t.controls_and_limits()'
    for group in limits attention policy; do cmp "export/$group.csv" "$F/public/$group.csv"; done
    cd .. ;;
 memory)
    python3 -B source/scripts/profile_mem.py --repeat 2 --gpu-index 0 --forbid-nonzero --forbid-oom --forbid-orphans --warm-max-write-mb 2 --ram-cap 8G --json metrics/memory.json -- ./build/test_volta_spark ;;
 bench)
    echo "mode,index,hit,load_ms,transform_ms,reblock_ms,prepare_ms,attention_ms,finish_ms,store_ms,total_ms,host_ms,status_ms" >metrics/samples.csv
    printf "%s bench normal -\n%s rms normal -\n" "$R/data/bench" "$R/data/bench" | ./build/test_volta_spark --replay >>metrics/samples.csv ;;
 wide)
    build test_volta_spark >logs/harness.log 2>&1
    python3 -Bu audit_gpu.py "$1"
    python3 -Bu controls_gpu.py controls ;;
 numeric|project)
    python3 -Bu audit_gpu.py "$1" ;;
 smoke)
    bash smoke.sh "$2" ;;
esac
sleep 2
snapshot "after $1"
