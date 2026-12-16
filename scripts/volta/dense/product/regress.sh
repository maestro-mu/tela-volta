#!/usr/bin/env bash
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
lock=source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
cases=$PWD/source/scripts/volta/dense/product
mkdir -p logs public run
run_locked() {
  local label=$1
  shift
  echo "$(date -Is) $label"
  python3 "$lock" "$@" >"logs/$label.log" 2>&1 || { tail -10 "logs/$label.log"; return 1; }
  tail -2 "logs/$label.log"
}
for task in "$@"; do
  case "$task" in
    build)
      python3 "$cases/build.py" build
      (cd source && python3 scripts/style_scan.py . --include-tests --strict) >logs/style.log
      (cd source && python3 scripts/perf_lint.py --strict) >logs/perf.log
      python3 source/scripts/check_spills.py build --strict-hot --all --json spills.json >logs/spills.log
      mapfile -t cpu < <(ctest --test-dir build -N -L '^cpu$' | awk '/Test +#[0-9]+: / {print "test_"$NF}')
      test "${#cpu[@]}" -gt 0
      cmake --build build --parallel 4 --target "${cpu[@]}" >logs/cpu-build.log 2>&1
      ctest --test-dir build -L '^cpu$' --no-tests=error --output-on-failure >logs/cpu.log
      ! grep -E 'Skipped|Not Run|did not run' logs/cpu.log ;;
    gpu|all-gpu)
      filter=(-R '^(volta_spark|volta_component|volta_integration|volta_ref2va|volta_trajectory)$')
      if [[ $task == all-gpu ]]; then filter=(-L '^(l0|l1)$'); fi
      run_locked ctest ctest --test-dir build "${filter[@]}" --no-tests=error --output-on-failure
      ! grep -E 'Skipped|Not Run|did not run' logs/ctest.log || exit 1
      run_locked final-oracle ./build/test_volta_component
      run_locked final-quick ./build/test_volta_spark --quick
      run_locked pin env H3_HOST_PIN_LIMIT_MB=1 ./build/test_volta_spark --pin-limit ;;
    numeric)
      export CAPTURES=${CAPTURES:?4C.2B stored inputs}
      for group in focus edges real shapes timing; do
        run_locked "$group" bash -c './product "$1" "$CAPTURES" >"public/$1.csv"' _ "$group"
      done ;;
    values)
      export CAPTURES=${CAPTURES:?4C.2B stored inputs}
      for group in values v-focus v-edges v-real v-shapes; do
        run_locked "${group#v-}" bash -c './product "$1" "$CAPTURES" >"public/${1#v-}.csv"' _ "$group"
      done ;;
    sanitizer|v-sanitizer)
      focus=focus
      if [[ $task == v-sanitizer ]]; then focus=v-focus; fi
      for kind in memcheck initcheck racecheck synccheck; do
        run_locked "dense-$kind" compute-sanitizer --tool "$kind" --error-exitcode 3 ./product "$focus"
      done
      run_locked spark-memcheck compute-sanitizer --tool memcheck --error-exitcode 3 ./build/test_volta_spark --quick ;;
    memory)
      run_locked memory python3 source/scripts/profile_mem.py --repeat 2 --gpu-index 0 --forbid-nonzero --forbid-oom --forbid-orphans --warm-max-write-mb 2 --ram-cap 8G --json memory.json -- ./build/test_volta_spark ;;
    trajectory)
      run_locked trajectory ./build/test_volta_trajectory_api "$CHECKPOINT" "$SAFETY" run/trajectory "$PRIOR/views-old" ;;
    short)
      run_locked requests ./build/test_volta_pipeline "$CHECKPOINT" "$MODELS" source/native/tests/fixtures/volta_t2va.txt run/pipeline "$REQUEST_INPUTS" --request-only
      run_locked short python3 "$PWD/short.py" ;;
    api)
      unset TELA_VOLTA_DENSE_KERNEL
      knots=$(python3 -c 'import run; c=run.command("A1"); print(c[c.index("--knots")+1])')
      api=(./build/test_volta_ref2va_api "$CHECKPOINT" "$MODELS" "$FIXTURE/reference.png" "$FIXTURE/prompt.txt" "$knots")
      test ! -e run/switch.mp4
      run_locked switch "${api[@]}" switch run/switch.mp4
      cmp run/switch.mp4 "$HOME/tela-phase4c4/run/A1.mp4"
      ln -s "$CHECKPOINT" run/alias.safetensors
      run_locked lifecycle "${api[@]}" lifecycle "$PWD/run/alias.safetensors" ;;
    *) exit 2 ;;
  esac
done
