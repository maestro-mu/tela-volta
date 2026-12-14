#!/usr/bin/env bash
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
prev=source/docs/volta/ref2va/evidence/phase-3b.3-8b
case "$1" in
  debug)
    sed 's/--parallel 4/--parallel 2/g' "$prev/modern-debug.sh" >tmp/debug.sh
    bash tmp/debug.sh >logs/modern-debug.log 2>&1
    cmake --build modern-debug --parallel 2 --target test_convrot_quant_ssot test_model_pdd test_model_w4a4_checkpoint >logs/modern-extra-build.log 2>&1
    ctest --test-dir modern-debug -L cpu --no-tests=error --output-on-failure \
      -R '^(convrot_quant_ssot|model_pdd|model_w4a4_checkpoint)$' >logs/modern-extra.log
    grep -F '0 tests failed out of 3' logs/modern-extra.log
    ;;
  capacity)
    names=(core_arena core_safetensors text_states model_linears model_controlnet model_modulation
           model_nvfp4_cache plan_make vram_pick residency)
    cmake --build modern-debug --parallel 2 --target "${names[@]/#/test_}" >logs/modern-plan-build.log 2>&1
    regex=$(IFS='|'; echo "${names[*]}")
    ctest --test-dir modern-debug -L cpu --no-tests=error --output-on-failure \
      -R "^($regex)$" >logs/modern-plan.log
    grep -F '0 tests failed out of 10' logs/modern-plan.log
    if grep -E 'Skipped|Not Run' logs/modern-{extra,plan}.log; then exit 1; fi
    ;;
  release)
    sed 's|for name in models/h3/pipeline.*|for name in models/common/{checkpoint,quantize} kernels/linear/linear models/h3/{checkpoint,dit_store,dit_weights,dit,dit_quantize,dit_linears,controlnet,dit_io,dit_branch,dit_graph,dit_step,dit_windowed,pipeline} \\|' "$prev/modern.sh" >tmp/release.sh
    cp "$prev/sampler-final.log.errors" logs/sampler-base.log.errors
    bash tmp/release.sh final
    ;;
  baseline)
    target=CMakeFiles/tela_h3_dit.dir/src/models/h3/dit_sampler.cpp.o
    base=$PWD/base/native
    test -f "$base/src/models/h3/dit_sampler.cpp"
    src=$PWD/source/native
    cd modern
    cmd=$(ninja -t commands "$target" | tail -1)
    cmd=${cmd//"$src"/"$base"}
    if bash -c "${cmd//"$target"/sampler-start.o}" >../logs/sampler-start.log 2>&1; then exit 1; fi
    grep 'build_h3_modes' ../logs/sampler-start.log | head -1
    grep 'error:' ../logs/sampler-start.log >../logs/sampler-start.log.errors
    cmp ../logs/sampler-{start,final}.log.errors
    ;;
esac
