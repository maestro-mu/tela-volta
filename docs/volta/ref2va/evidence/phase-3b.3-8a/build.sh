#!/usr/bin/env bash
set -euo pipefail
umask 077
e=source/docs/volta/ref2va/evidence/phase-3b.3-8a
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
b=build-sm70
dense=CMakeFiles/tela_volta_pipeline.dir/src/models/h3/pipeline_dense.cpp.o
modern=CMakeFiles/tela_h3_pipeline.dir/src/models/h3/pipeline.cpp.o
targets=(tela-cli tela test_volta_pipeline test_volta_ref2va_api test_volta_ref2va_request test_sampler_oracle
  test_kernels_conv_prepare test_volta_contract test_text_precision test_text_states test_layout_regroup test_model_modulation
  test_engine_pack test_engine_request test_engine_cache test_model_blob_store test_engine_geometry
  test_volta_{video_plan,a16,text,video_ops,component,ref2va,trajectory,integration,encoder_conv,vision,vision_tokens,video_encoder})
case "$1" in
  base)
    for d in "$b" modern; do mkdir -p "$d/.cmake/api/v1/query"; touch "$d/.cmake/api/v1/query/codemodel-v2"; done
    cp "$e/../phase-3b.3-5/locked.py" .
    sha256sum -c "$e/../phase-3b.3-7/inputs.log" > logs/inputs.log
    cmake -S source/native -B "$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DTELA_WARNINGS_AS_ERRORS=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
      -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" >logs/configure.log
    cmake --build "$b" --parallel 4 --target tela-cli tela >logs/base-build.log 2>&1
    cp "$b"/{tela,libtela.so} "$b/$dense" base/
    bash "$e/modern.sh" base >logs/modern-base.log 2>&1
    cp "modern/$modern" base/
    python3 "$e/closure.py" >logs/closure.json
    ;;
  final)
    cmake --build "$b" --parallel 4 --target "${targets[@]}" >logs/final-build.log 2>&1
    ctest --test-dir "$b" --output-on-failure -L cpu --no-tests=error >logs/cpu.log
    grep -F '100% tests passed, 0 tests failed out of 13' logs/cpu.log
    ! grep -E 'Skipped|Not Run' logs/cpu.log || exit 1
    cmake --install "$b" --prefix "$PWD/install" >logs/install.log
    for path in base "$b" install/lib; do
      nm -D --defined-only "$path/libtela.so" | awk '{print $3}' | sort > "$path/exports"
      cmp base/exports "$path/exports"
    done
    test "$(wc -l <base/exports)" -eq 21
    grep '^#define TELA_ABI_VERSION 5u' source/native/include/tela/engine.h
    cat base/exports
    for path in LICENSE THIRD_PARTY_NOTICES.txt; do cmp "source/$path" "install/share/tela/licenses/$path"; done
    for path in 1Cat-FlashAttention-BSD3.txt CUTLASS-BSD3.txt; do
      cmp "$b/notices/$path" "install/share/tela/licenses/$path"
    done
    diff -qr source/native/include/tela install/include/tela
    diff -qr source/native/assets install/assets
    diff -qr source/native/presets install/presets
    sha256sum install/share/tela/licenses/*
    for path in tela libtela.so "$dense"; do
      sha256sum "base/${path##*/}" "$b/$path"
      cmp "base/${path##*/}" "$b/$path"
    done
    bash "$e/modern.sh" final >logs/modern-final.log 2>&1
    sha256sum base/pipeline.cpp.o modern/"$modern"
    python3 "$e/closure.py" > logs/closure-final.json
    cmp "$e/closure.json" logs/closure-final.json
    python3 "$e/../phase-3b.3-7/observe.py" >logs/observe.log
    python3 source/scripts/check_spills.py "$b" --strict-hot --jobs 3 --json logs/spills.json >logs/spills.log 2>&1
    tail -5 logs/spills.log
    ;;
  *) exit 2 ;;
esac
