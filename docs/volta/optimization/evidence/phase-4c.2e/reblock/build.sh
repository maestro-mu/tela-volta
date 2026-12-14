#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
test "$(stat -c %a .)" = 700
test "$(id -u)" != 0
for item in 1cat:d02a050666497ba88c9c048f656f46ae544fc170 cutlass:da5e086dab31d63815acafdac9a9c5893b1c69e2; do
  repo=$HOME/tela-phase2c-${item%:*}
  test "$(git -C "$repo" rev-parse HEAD)" = "${item#*:}"
  test -z "$(git -C "$repo" status --porcelain)"
  echo "$item clean"
done
nvcc --version | grep release
g++-14 -dumpfullversion
mkdir -p export
src=$PWD/source/native/src
cp "$B"/{generate.cuh,merge.cuh,scaled.cuh,shared.inc,default_fmha.h,fmha.h,pv.cuh} .
sha256sum *.cuh *.h shared.inc "$B/l0.cu" "$src/plan/cache.cu" "$PREV/tests70/libtela_core.a"
echo "a5e6eedbaa1f9034c9ad7e4f809d79c2143716a7ce653074f4364c64e5ca6ac9  $B/l0.cu" | sha256sum -c -
{ echo 'constexpr int k_leaf = 64;'
  sed -n '/^std::pair<.* hilbert_distance(/,/^}/p; /^std::vector<.* hilbert_samples(/,/^}/p' "$src/kernels/attn/spark/reblock_project.cu"
} >samples.inc
sed -e '/^#include <memory>/a #include "runner.cuh"' \
    -e '/^  fp.upload(input.data());/c\  rb::Runner runner(rows,heads,sparse,path,input.data(),dump);' \
    -e 's/(!timed \&\& job.repeats != 1)/(!timed \&\& job.repeats != 1 \&\& !(dump \&\& job.name == "sequence" \&\& (job.repeats == 3 || job.repeats == 4)))/' \
    -e 's/job.repeats > 1 ? 2 : 0/timed \&\& job.repeats > 1 ? 4 : 0/' \
    -e '/^    times\[0\].record();/i\    if (dump \&\& run == 2) runner.engine.upload(read_exact<float>(path+"next",3*valid).data());' \
    -e '/^    times\[0\].record();/i\    runner.begin(fp.ptr,run+warm,dump);\n    if (dump \&\& run >= 2 \&\& !runner.hit) throw std::runtime_error("missed synthetic hit");' \
    -e '/^    times\[15\].record();/a\    runner.finish(out.ptr,lse.ptr,e.admission);' \
    -e 's/cudaEventSynchronize(times\[15\]/cudaEventSynchronize(runner.time[39]/' \
    -e '/^    const auto readback/i\    runner.report(run,path,dump,times[15]);\n    if (dump) fp.save(path+"gathered");' "$B/l0.cu" >connected.cu
nv=(ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70
    --ftz=false --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v -lineinfo
    -I. -I"$src" -I"$src/../include")
link=("$PREV/tests70/libtela_core.a" -ldl -Xcompiler -pthread)
"${nv[@]}" -c "$src/plan/cache.cu" -o cache.o >cache.build 2>&1 || { head -40 cache.build; exit 1; }
"${nv[@]}" -DPV_K=15 -include pv.cuh -I"$E/phase-4c.2b" -I"$E/phase-4c.2a" \
    -I"$HOME/tela-phase2c-1cat/flash-attention-v100/kernel/h3" \
    -I"$HOME/tela-phase2c-cutlass/include" \
    -I"$HOME/tela-phase2c-cutlass/examples/41_fused_multi_head_attention" \
    connected.cu cache.o "${link[@]}" -lcublas -o rb >rb.build 2>&1 ||
    { head -28 rb.build; tail -15 rb.build; exit 1; }
sha256sum rb
if [[ -f cache_test.cu ]]; then
  "${nv[@]}" cache_test.cu cache.o "${link[@]}" -Xlinker --wrap=cudaMalloc -o cache_test >test.build 2>&1 ||
    { head -30 test.build; exit 1; }
  sha256sum cache_test
fi
