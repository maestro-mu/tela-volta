#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON)
cmake -S source/native -B "$b" "${common[@]}" -DCMAKE_CUDA_ARCHITECTURES=70 -DTELA_WARNINGS_AS_ERRORS=OFF \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" >logs/configure.log
cmake --build "$b" --parallel 4 --target tela-cli tela test_volta_ref2va_api test_volta_pipeline test_volta_ref2va_request test_volta_video_plan \
  test_kernels_conv_prepare test_volta_contract test_text_precision test_text_states test_layout_regroup test_model_modulation \
  test_engine_pack test_engine_request test_engine_cache test_model_blob_store test_engine_geometry \
  test_volta_{a16,text,video_ops,component,ref2va,trajectory,integration,encoder_conv,video_encoder,vision,vision_tokens} >logs/build.log 2>&1
ctest --test-dir "$b" --output-on-failure -L cpu --no-tests=error >logs/cpu.log
python3 locked.py ctest --test-dir "$b" -V -R '^volta_vision_tokens$' --no-tests=error >logs/rows.log
cmake -S source/native -B modern-final -G Ninja "${common[@]}" '-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real' \
  -DTELA_WARNINGS_AS_ERRORS=ON >logs/modern.log
ninja -C modern-final -t targets all | grep -E '/(models/qwen3vl/.*(cpp|cu)|models/h3/(prompt_encode|codecs|cache|geometry|options|pipeline|pipeline/encode|sheets|pack).cpp|apps/tela/render.cpp|tests/cpu/engine_options.cpp).o:' | cut -d: -f1 >logs/modern-objects.txt
cat logs/modern-objects.txt >>logs/modern.log
python3 "$e/modern.py" >>logs/modern.log 2>&1
sha256sum $(sed 's|^|modern-final/|' logs/modern-objects.txt) >>logs/modern.log
python3 source/scripts/check_spills.py "$b" --strict-hot --jobs 4 --json logs/spills.json >logs/spills.log 2>&1
ccache g++-14 -std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -I source/native/src -I source/native/include -I /usr/local/cuda-12.9/include \
  "$e/../phase-3b.3-3/native-request.cpp" -L "$b" -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs \
  -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group \
  -L /usr/local/cuda-12.9/lib64 -lcudart -lcublasLt -pthread -ldl -lrt -o native-request
