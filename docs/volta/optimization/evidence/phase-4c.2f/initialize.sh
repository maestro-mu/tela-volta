#!/usr/bin/env bash
set -euo pipefail
umask 077
test "$(stat -c %a .)" = 700
test "$PWD" != "$R"
test ! -e data
cp -r "$R/source" .
cp "$R"/{compare_rb.py,inputs_rb.py,fixed.py,full_rb.py,pair_rb.py,exercise.sh,inspect.sh} .
cp "$B/dense" .
source "$D/env.sh"
mkdir -p export public
bash "$B/regress.sh" >cpu.raw 2>&1
export PYTHONPATH="$PWD:$B:$A:$PYTHONPATH:$HP"
for name in full forced; do
  mkdir -p data/"$name"
  cp "$D/data/$name/description" "data/$name/"
done
python3 -B inputs_rb.py
python3 -B f_shapes.py
