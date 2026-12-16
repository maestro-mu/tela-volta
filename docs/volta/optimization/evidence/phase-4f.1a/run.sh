#!/usr/bin/env bash
set -euo pipefail
umask 077
b=${1:?SM70 build directory}
blas_python=${2:-python3}
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH=/usr/local/cuda-12.9/bin:$PATH
lock=source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
mkdir -p tmp
test ! -e balanced.nvvp
test ! -e bench.json
python3 oracle.py >cpu.json
bash build.sh "$b" >build.log 2>&1
for t in small first bench; do
  python3 "$lock" python3 experiment.py "$t" >"$t.log" 2>&1
done
python3 "$lock" nvprof --profile-api-trace all --concurrent-kernels on --unified-memory-profiling off \
  --export-profile balanced.nvvp python3 experiment.py trace >trace.log 2>&1
python3 "$lock" python3 audit.py >audit.log 2>&1
for t in memcheck initcheck synccheck racecheck; do
  python3 "$lock" compute-sanitizer --tool "$t" --error-exitcode 86 python3 experiment.py small >"$t.log" 2>&1
done
OPENBLAS_NUM_THREADS=12 python3 "$lock" "$blas_python" exhaustive.py >all.log 2>&1
python3 summarize.py --inputs >estimate.json
cat summary.csv estimate.json
