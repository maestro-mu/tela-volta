#!/usr/bin/env bash
# Run from a fresh private directory on disk containing only the L0 sources.
set -euo pipefail
umask 077
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
export PATH=/usr/local/cuda-12.9/bin:$PATH TMPDIR=$PWD/tmp
mkdir -p tmp
src=${SRC:?set SRC to the baseline repository}
core=${CORE:?set CORE to its SM70 libtela_core.a}
catroot=${CAT_ROOT:-$HOME/tela-phase2c-1cat}
cutlass=${CUTLASS_ROOT:-$HOME/tela-phase2c-cutlass}
h3=$catroot/flash-attention-v100/kernel/h3
compat=$src/native/src/kernels/attn/compat
pin() {
  test "$(git -C "$1" rev-parse HEAD)" = "$2"
  changes=$(git -C "$1" status --porcelain --ignore-submodules=none)
  test -z "$changes"
  echo "$2 clean"
}
pin "$catroot" d02a050666497ba88c9c048f656f46ae544fc170
pin "$cutlass" da5e086dab31d63815acafdac9a9c5893b1c69e2
nvcc --version | grep V12.9.86
g++-14 -dumpfullversion
python3 -B generate.py "$src" "$h3"
flags=(-std=c++20 -O3 -DNDEBUG -I"$src/native/src" -I"$src/native/include" -I/usr/local/cuda-12.9/include)
cuda=(ccache nvcc -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 -Wno-deprecated-gpu-targets
  --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v -lineinfo
  -I"$h3" -I"$cutlass/include" -I"$cutlass/examples/41_fused_multi_head_attention" "${flags[@]}")
host=(ccache g++-14 "${flags[@]}" -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-missing-field-initializers)
read -ra variants <variants
compile() {
  local name=$1 file=$1.cu
  if [[ $name == prepare ]]; then file=$compat/prepare.cu; fi
  "${cuda[@]}" --keep --keep-dir tmp -c "$file" -o "$name.o" >"tmp/$name.log" 2>&1 || {
    tail -40 "tmp/$name.log"; return 1;
  }
}
if [[ ${1:-} != host ]]; then
  queue=("${variants[@]}" prepare compare late)
  if [[ ${SERIES:-} == pairs && -n ${ORIGINAL:-} ]]; then
    for name in current demand prepare compare late; do
      cmp "$name.cu" "$ORIGINAL/$name.cu" 2>/dev/null || test "$name" = prepare
      cp "$ORIGINAL/$name.o" .
      cp "$ORIGINAL/tmp/$name."{log,ptx} tmp/
    done
    cmp demand_fmha.h "$ORIGINAL/demand_fmha.h"
    cmp occupancy.h "$ORIGINAL/occupancy.h"
    queue=(direct shared)
  fi
  for ((i=0; i<${#queue[@]}; i+=3)); do
    jobs=()
    for name in "${queue[@]:i:3}"; do compile "$name" & jobs+=("$!"); done
    failed=0
    for job in "${jobs[@]}"; do wait "$job" || failed=1; done
    test "$failed" = 0
  done
  "${host[@]}" -c "$compat/component.cpp" -o component.o
fi
for name in "${variants[@]}" prepare compare late; do cat "tmp/$name.log"; done
sha256sum *_fmha.h *.cu "$core"
if [[ ${1:-} == objects ]]; then exit 0; fi
compile scaled
symbol=$(nm prepare.o | awk '/ U .*compat8dispatch/ {print $2}')
test -n "$symbol"
libs=(-Wl,--wrap="$symbol" component.o prepare.o scaled.o "${variants[@]/%/.o}" "$core" -L/usr/local/cuda-12.9/lib64
  -Wl,-rpath,/usr/local/cuda-12.9/lib64 -lcudart -lpthread -ldl)
"${host[@]}" -DSYMBOL="\"$symbol\"" -c route.cpp -o route.o
"${host[@]}" -c bench.cpp -o main.o
"${host[@]}" main.o route.o compare.o "${libs[@]}" -o l0
"${host[@]}" -I"$src/native/tests" -isystem "$src/native/third_party" -DTELA_VOLTA_DENSE=1 \
  -Dmain=component_suite -c "$src/native/tests/volta/component.cpp" -o suite.o
"${host[@]}" -DORACLE -DSYMBOL="\"$symbol\"" route.cpp suite.o "${libs[@]}" -o oracle
sha256sum l0 oracle
readelf -d l0 | grep -E 'NEEDED|RPATH|RUNPATH'
ldd l0
cuobjdump --list-elf l0
python3 "$src/scripts/check_spills.py" ./l0 --strict-hot --all --jobs 1 --json spills.json
for name in "${variants[@]}"; do
  (cd tmp; cuobjdump -xelf all "../$name.o"; nvdisasm -g "$name.sm_70.cubin" >"$name.sass")
done
