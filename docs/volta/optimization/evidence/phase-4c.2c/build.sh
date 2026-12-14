#!/usr/bin/env bash
set -euo pipefail
umask 077
src=${1:?pass repository root with unmodified compat header}
catroot=${CAT_ROOT:-$HOME/tela-phase2c-1cat}
cutlass=${CUTLASS_ROOT:-$HOME/tela-phase2c-cutlass}
export PATH=/usr/local/cuda-12.9/bin:$PATH
pin() {
  test "$(git -C "$1" rev-parse HEAD)" = "$2"
  changes=$(git -C "$1" status --porcelain --ignore-submodules=none)
  test -z "$changes"
  echo "$2 clean"
}
pin "$catroot" d02a050666497ba88c9c048f656f46ae544fc170
pin "$cutlass" da5e086dab31d63815acafdac9a9c5893b1c69e2
test "$(git hash-object "$src/native/src/kernels/attn/compat/kernel.cuh")" = e408cee65c48ae2c27c406b72a4e33311d6cc47d
test "$(git hash-object "$src/scripts/check_spills.py")" = b3c72a92f8be5784bf0f3286e1330fd962461545
nvcc --version | grep V12.9.86
g++-14 -dumpfullversion
prev=$src/docs/volta/optimization/evidence/phase-4c.2a
(cd "$prev" && sha256sum -c sources.sha256)
base=$src/docs/volta/optimization/evidence/phase-4c.2b
(cd "$base" && sha256sum -c sources.sha256)
python3 share.py "$src"
sha256sum l0.cu scaled.cuh merge.cuh shared.inc "$prev/mask.cuh" "$base/summary.cuh"
mkdir -p tmp
export TMPDIR=$PWD/tmp
input=l0
if [[ ${2:-} == faults ]]; then input=faults; fi
ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
  --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v -lineinfo \
  -I"$base" -I"$prev" -I"$src/native/src" -I"$catroot/flash-attention-v100/kernel/h3" \
  -I"$cutlass/include" -I"$cutlass/examples/41_fused_multi_head_attention" \
  "$input.cu" -o "$input"
sha256sum "$input"
if [[ $input == faults ]]; then exit 0; fi
readelf -d l0 | grep -E "NEEDED|RPATH|RUNPATH"
ldd l0
cuobjdump --list-elf l0
cuobjdump --dump-sass l0 | awk '
  /Function :/ {fn=$3; seen[fn]=1}
  /HMMA\.884/ {h[fn]++; if (!example[fn]) example[fn]=$0}
  / (LDL|STL)[. ]/ {local[fn]++}
  END {for (f in seen) {print f, "HMMA.884", h[f]+0, "LDL/STL", local[f]+0, example[f]
       if (h[f]) {tc++; if (local[f]) bad++}}
       if (tc != 6 || bad) exit 1}' > sass.log
python3 "$src/scripts/check_spills.py" ./l0 --strict-hot --all --jobs 1 --json spills.json
