#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
b=build-sm70
targets=(tela-cli tela test_volta_pipeline test_volta_ref2va_api test_volta_ref2va_request test_sampler_oracle
  test_kernels_conv_prepare test_volta_contract test_text_precision test_text_states test_layout_regroup test_model_modulation
  test_engine_pack test_engine_request test_engine_cache test_model_blob_store test_engine_geometry
  test_volta_{video_plan,a16,text,video_ops,component,ref2va,trajectory,integration,encoder_conv,vision,vision_tokens,video_encoder})
if [[ ${1:-} == b4 ]]; then
  cmake --build "$b" --parallel 4 --target "${targets[@]}" >logs/b4-build.log 2>&1
  sha256sum "$b"/{tela,libtela.so,libtela_engine.a} > logs/b4.sha256
  exit
fi
sha256sum -c logs/b4.sha256
cmake --build "$b" --target clean
cmake -S source/native -B "$b" >logs/final-configure.log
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
sha256sum -c logs/b4.sha256
ldd -r install/lib/libtela.so >logs/load.log 2>&1
readelf -d install/lib/libtela.so | grep -E 'RUNPATH|RPATH'
if grep -E 'not found|undefined symbol' logs/load.log; then exit 1; fi
gcc -std=c11 -Wall -Wextra -Werror -Iinstall/include "$here/abi.c" -Linstall/lib -ltela -o tmp/abi
for path in base "$b" install/lib; do
  LD_LIBRARY_PATH="$PWD/$path" tmp/abi >"$path/abi.txt"
  cmp base/abi.txt "$path/abi.txt"
done
cat base/abi.txt
install/bin/tela --help >logs/help.log 2>&1
for file in "$b"/{tela,libtela.so}; do
  nm -C "$file" >tmp/nm
  grep -m 1 -F 'H3Pipeline::render(' tmp/nm | cut -c1-200
  if grep -E 'Dense(Pipeline|Codecs)|models::(seedvr2|relayvsr)::family' tmp/nm; then exit 1; fi
done
python3 "$here/observe.py" >logs/relink.log
cmp logs/{observe,relink}.log
python3 source/scripts/check_spills.py "$b" --strict-hot --jobs 3 --json logs/spills.json >logs/spills.log 2>&1
tail -6 logs/spills.log
