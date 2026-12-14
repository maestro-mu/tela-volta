#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
here=$(dirname "$0")
front=$here/../phase-3b.3-8c-front
prev=$here/../phase-3b.3-8b
case "$1" in
  debug)
    bash "$front/modern.sh" debug
    bash "$front/modern.sh" capacity
    ;;
  release)
    sed '/^cd modern/,$d' "$prev/modern.sh" >tmp/configure.sh
    bash tmp/configure.sh final
    cmake --build modern --parallel 2 --target tela-cli libtela.so >logs/modern-release.log 2>&1
    ldd -r modern/libtela.so >logs/modern-release-load.log 2>&1
    if grep -E 'not found|undefined symbol' logs/modern-release-load.log; then exit 1; fi
    ;;
  reproduce)
    target=CMakeFiles/tela_h3_dit.dir/src/models/h3/dit_sampler.cpp.o
    src=$(realpath source/native)
    base=$(realpath base/native)
    cd modern
    cmd=$(ninja -t commands "$target" | tail -1)
    [[ "$cmd" == ccache* && "$cmd" == *-Werror* && "$cmd" == *-O3* && "$cmd" == *"$src"* ]]
    old=${cmd//"$src"/"$base"}
    if bash -c "${old//"$target"/sampler-base.o}" >../logs/sampler-base.log 2>&1; then exit 1; fi
    grep -m1 'build_h3_modes' ../logs/sampler-base.log
    grep 'error:' ../logs/sampler-base.log >../logs/sampler-base.log.errors
    if grep -v 'Werror=stringop-overflow' ../logs/sampler-base.log.errors; then exit 1; fi
    cat ../logs/sampler-base.log.errors
    bash -c "${cmd//"$target"/sampler-final.o}"
    sha256sum sampler-final.o
    ;;
  cpu)
    names=(text_encoder_{nvfp4,tokenizer,tokens,w4a8} volta_contract engine_{registry,request,geometry,cache,pack,modalities_samplers}
           sampler_oracle convrot_quant_ssot model_pdd model_w4a4_checkpoint core_arena core_safetensors text_states
           model_linears model_controlnet model_modulation model_nvfp4_cache plan_make vram_pick residency)
    regex=$(IFS='|'; echo "${names[*]}")
    for b in modern-debug modern; do
      cmake --build "$b" --parallel 2 --target "${names[@]/#/test_}" >"logs/$b-25-build.log" 2>&1
      ctest --test-dir "$b" --output-on-failure -L cpu --no-tests=error -R "^($regex)$" >"logs/$b-25.log"
      grep -F '0 tests failed out of 25' "logs/$b-25.log"
      if grep -E 'Skipped|Not Run' "logs/$b-25.log"; then exit 1; fi
      sha256sum "$b"/{tela,libtela.so,libtela_engine.a}
    done
    ;;
  *) exit 2 ;;
esac
