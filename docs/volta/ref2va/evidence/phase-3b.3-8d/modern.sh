#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin
for mode in Release Debug; do
  b=modern
  if [[ $mode == Debug ]]; then b=modern-debug; fi
  bash "$here/configure.sh" "$b" 86 "$mode" ON -G Ninja -DTELA_WARNINGS_AS_ERRORS=ON >"logs/$b-config.log"
  cmake --build "$b" --parallel 2 --target tela-cli tela_engine_core libtela.so tela_w4a4 tela-validate >"logs/$b-build.log" 2>&1
  if ninja -C "$b" -t targets all | grep -F 'tela-bench:'; then
    cmake --build "$b" --parallel 2 --target tela-bench >>"logs/$b-build.log" 2>&1
  fi
  ldd -r "$b/libtela.so" >"logs/$b-load.log" 2>&1
  if grep -E 'undefined symbol|not found' "logs/$b-load.log"; then exit 1; fi
  if [[ $mode == Release ]]; then
    cmake --install "$b" --prefix "$PWD/install" >logs/modern-install.log
    bash "$here/install.sh" 86 >logs/modern-audit.log
  fi
done
bash "$here/../phase-3b.3-8c-back/modern.sh" cpu
bash "$here/configure.sh" modern-off 86 Release OFF -G Ninja -DTELA_WARNINGS_AS_ERRORS=ON >logs/modern-off-config.log
cmake --build modern-off --parallel 2 --target tela-cli libtela.so >logs/modern-off.log 2>&1
for obj in tela libtela.so libtela_engine.a; do cmp "modern/$obj" "modern-off/$obj"; done
