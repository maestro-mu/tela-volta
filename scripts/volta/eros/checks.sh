#!/usr/bin/env bash
# Execute after the first review renders. No concurrent heavy build or benchmark.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source source/docs/volta/optimization/evidence/phase-4f.1b/lab.sh
export PYTHONPATH=$prior:$lab
mkdir -p public
cp small.json public/
python3 "$here/relink.py"
compile "$here/hold.cpp" -o hold
sed 's/a16::NumericPolicy::strict/a16::NumericPolicy::diagnostic/' "$lab/probe.cpp" >diagnostic.cpp
compile -shared diagnostic.cpp -o diagnostic.so
cmake --build build --parallel 4 >logs/build-tests.log 2>&1
sha256sum build/tela observed/tela probe.so diagnostic.so hold inspect >public/after.sha256
ctest --test-dir build -L '^cpu$' --no-tests=error --output-on-failure >logs/cpu.log 2>&1
locked ctest --test-dir build -L '^l[01]$' --no-tests=error --output-on-failure >logs/gpu.log 2>&1
for t in memcheck initcheck synccheck racecheck; do
  locked compute-sanitizer --tool "$t" --error-exitcode 86 build/test_volta_w4a16 --linear >"logs/$t.log" 2>&1
done
locked compute-sanitizer --tool memcheck --error-exitcode 86 build/test_volta_w4a16 --block >logs/block.log 2>&1
packed=$PWD/private/eros-v1-orthfix-w4-r32.safetensors
{ locked ./inspect w8 "$CHECKPOINT"; locked ./inspect w4 "$packed"; } >logs/layout.log 2>&1
locked build/test_volta_trajectory_api "$packed" "$SAFETY" private/trajectory w4a16 >logs/trajectory.log 2>&1
for format in int8 w4a16; do
  file=$CHECKPOINT
  if [ "$format" = w4a16 ]; then file=$packed; fi
  args=(render --checkpoint "$file" --models "$MODELS" --quant "dit=$format" --quant text=int8
        --spark off --reuse off --cfg 1 --shift 12/3 --cuda-graph off --request "$FIXTURE/short-request.safetensors"
        -o "private/request-$format.safetensors")
  locked python3 source/scripts/profile_mem.py --repeat 2 --ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 \
    --warm-max-write-mb 10 --forbid-nonzero --forbid-oom --forbid-orphans --timeout-s 600 \
    --json "logs/request-$format.json" -- "$PWD/build/tela" "${args[@]}" >"logs/request-$format.log" 2>&1
done
(cd source; python3 scripts/style_scan.py . --include-tests --strict; python3 scripts/perf_lint.py --strict) >logs/style.log 2>&1
python3 source/scripts/check_spills.py build --strict-hot >logs/spills.log 2>&1
OPENBLAS_NUM_THREADS=12 locked "$FP64_PYTHON" "$prior/exhaustive.py" >logs/exhaustive.log 2>&1
cp exhaustive.json public/
python3 - <<'PY'
import json
for name in ("small.json", "exhaustive.json"):
    assert json.load(open(name)) == json.load(open("source/docs/volta/optimization/evidence/phase-4f.1b/"+name))
PY
OPENBLAS_NUM_THREADS=3 locked "$FP64_PYTHON" "$here/projections.py" compare >logs/projections.log 2>&1
OPENBLAS_NUM_THREADS=3 locked "$FP64_PYTHON" "$here/strict.py" >logs/strict.log 2>&1
echo checks-done
