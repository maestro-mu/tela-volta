#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$D/env.sh"
test "$(stat -c %a .)" = 700
test ! -L data
test "$PWD" != "$D" && test "$PWD" != "$B" && test "$PWD" != "$HP"
echo "cde0379c1a83f45608b125f7fd61d08ff7773d6ae8617fdb966ad9a6ecc9b159  $D/gpu.sh" | sha256sum -c -
export PYTHONPATH="$PWD:$B:$A:$PYTHONPATH:$HP"
source <(sed '/^case "\$1" in/,$d' "$D/gpu.sh")
case "$1" in
  fixed)
    cp "$B"/{k15,dense,cases.json} .
    echo '46407a7ccc276f9f15d66944609646f5f0a7ab5eaef30fdc723555a75ed6a9f3  k15' | sha256sum -c -
    python3 -B fixed.py
    ctest --test-dir "$PREV/tests70" --output-on-failure -R '^volta_component$' --no-tests=error ;;
  full) python3 -B full_rb.py ;;
  extra) python3 -B -c 'import fixed
with fixed.localcontext() as ctx:
    ctx.prec = 150
    fixed.extra()' ;;
  *) bash exercise.sh "$1" ;;
esac
sleep 2
snapshot "after $1"
! pgrep -x 'rb|k15|cache_test'
