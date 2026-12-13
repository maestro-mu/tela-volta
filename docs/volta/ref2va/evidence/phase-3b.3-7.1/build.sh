#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cmake --build "$b" --parallel 4 --target tela-cli tela test_volta_ref2va_api test_volta_ref2va_request test_sampler_oracle \
  test_kernels_conv_prepare test_volta_contract test_text_precision test_text_states test_layout_regroup test_model_modulation \
  test_engine_pack test_engine_request test_engine_cache test_model_blob_store test_engine_geometry \
  test_volta_{video_plan,a16,text,video_ops,component,ref2va,trajectory,integration,encoder_conv,vision,vision_tokens}
ctest --test-dir "$b" --output-on-failure -L cpu --no-tests=error > logs/cpu.log
python3 "$e/capture.py"
python3 source/scripts/check_spills.py "$b" --strict-hot --jobs 3 --json logs/spills.json >logs/spills.log 2>&1
for path in base "$b"; do
  nm -D --defined-only "$path/libtela.so" | awk '{print $3}' | sort >"logs/$path.exports"
done
cmp logs/{base,build-sm70}.exports
test "$(wc -l <logs/build-sm70.exports)" -eq 21
cat logs/build-sm70.exports
sha256sum base/{libtela.so,tela} "$b"/{libtela.so,tela,test_volta_trajectory,test_volta_ref2va_api,test_volta_ref2va_request,test_sampler_oracle} capture observed/tela
