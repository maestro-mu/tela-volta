#!/usr/bin/env bash
# Relink only the CPU observer against the very same GPU objects.
set -euo pipefail
umask 077
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
export TMPDIR=$PWD/tmp
python3 -B observer.py
read -ra variants <variants
symbol=$(nm prepare.o | awk '/ U .*compat8dispatch/ {print $2}')
test -n "$symbol"
host=(ccache g++-14 -std=c++20 -O3 -DNDEBUG -I"$SRC/native/src" -I"$SRC/native/include"
  -I/usr/local/cuda-12.9/include -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-missing-field-initializers)
"${host[@]}" -I"$SRC/native/tests" -isystem "$SRC/native/third_party" -DTELA_VOLTA_DENSE=1 \
  -Dmain=component_suite -c suite.cpp -o observed.o
"${host[@]}" -DORACLE -DSYMBOL="\"$symbol\"" observed.cpp observed.o -Wl,--wrap="$symbol" \
  component.o prepare.o pack.o "${variants[@]/%/.o}" "$CORE" -L/usr/local/cuda-12.9/lib64 \
  -Wl,-rpath,/usr/local/cuda-12.9/lib64 -lcudart -lpthread -ldl -o oracle
sha256sum suite.cpp observed.cpp oracle >>build.log
