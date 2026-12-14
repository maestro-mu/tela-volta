#!/usr/bin/env bash
# Compare two fresh prefixes on the same host. The C consumer uses installed headers.
set -euo pipefail
here=$(dirname "$0")
arch=${1:?70 or 86}
export LC_ALL=C TMPDIR=$PWD/tmp
for prefix in old-install install; do
  (
    cd "$prefix"
    find . -type f -printf '%P\n' | sort >"../logs/$prefix-files"
    find include assets presets -type f -print0 | sort -z | xargs -0 sha256sum >"../logs/$prefix-data"
    bin/tela --help >"../logs/$prefix-help" 2>&1
  )
  diff -qr source/native/include/tela "$prefix/include/tela"
  diff -qr source/native/assets "$prefix/assets"
  diff -qr source/native/presets "$prefix/presets"
  nm -D --defined-only "$prefix/lib/libtela.so" | awk '{print $3}' | sort >"logs/$prefix-exports"
  test "$(wc -l <"logs/$prefix-exports")" -eq 21
  gcc -std=c11 -Wall -Wextra -Werror -I"$prefix/include" "$here/../phase-3b.3-8b/abi.c" \
      -L"$prefix/lib" -ltela -o tmp/abi
  LD_LIBRARY_PATH="$PWD/$prefix/lib" tmp/abi >"logs/$prefix-abi"
  grep -Fx 'ABI 5' "logs/$prefix-abi"
  : >"logs/$prefix-deps"
  for obj in "$prefix/bin/tela" "$prefix"/lib/*.so; do
    echo "${obj#*/}" >>"logs/$prefix-deps"
    readelf -d "$obj" | grep -E 'NEEDED|RPATH|RUNPATH' >>"logs/$prefix-deps"
    ldd -r "$obj" >"logs/$prefix-${obj##*/}.ldd" 2>&1
    if grep -E 'not found|undefined symbol' "logs/$prefix-${obj##*/}.ldd"; then exit 1; fi
    sha256sum "$obj"
  done
  sha256sum "logs/$prefix-"{help,data}
done
for check in abi exports data help deps; do diff -u "logs/old-install-$check" "logs/install-$check"; done
cat logs/install-{abi,exports,deps}
for file in LICENSE THIRD_PARTY_NOTICES.txt; do cmp "source/$file" "install/share/tela/licenses/$file"; done
if [[ $arch == 70 ]]; then
  diff -u logs/{old-install,install}-files
  diff -qr old-install/share install/share
  cmp "$HOME/tela-phase2c-1cat/flash-attention-v100/LICENSE" install/share/tela/licenses/1Cat-FlashAttention-BSD3.txt
  cmp "$HOME/tela-phase2c-cutlass/LICENSE.txt" install/share/tela/licenses/CUTLASS-BSD3.txt
else
  diff -u logs/old-install-files <(grep -v '^share/tela/licenses/' logs/install-files)
  test -f install/lib/libtela_w4a4.so
fi
wc -l logs/{old-install,install}-files
sha256sum install/share/tela/licenses/*
