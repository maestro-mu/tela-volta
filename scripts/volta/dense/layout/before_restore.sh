#!/usr/bin/env bash
# Same device code. This binary is for numeric checks only, never profiling.
set -euo pipefail
umask 077
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
exec 9<>/tmp/tela-volta-phase2a.lock
flock -n 9
export TMPDIR=$PWD/tmp
python3 -B before_restore.py
read -ra variants <variants
symbol=$(nm prepare.o | awk '/ U .*compat8dispatch/ {print $2}')
test -n "$symbol"
ccache g++-14 -std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off \
  -I"$SRC/native/src" -I"$SRC/native/include" -I/usr/local/cuda-12.9/include \
  -DSYMBOL="\"$symbol\"" before/bench.cpp before/route.cpp -Wl,--wrap="$symbol" \
  component.o compare.o prepare.o pack.o "${variants[@]/%/.o}" "$CORE" -L/usr/local/cuda-12.9/lib64 \
  -Wl,-rpath,/usr/local/cuda-12.9/lib64 -lcudart -lpthread -ldl -o before/l0
sha256sum before/l0
exec 9>&-
for stage in edges shapes real; do
  (cd before && bash gpu.sh "$stage" >"$stage.log" 2>&1)
done
python3 -B - <<'PY'
import csv
from pathlib import Path
import hashlib

fields = "case rows policy variant before_words before_diff".split()
with open("public/before.csv", "x", newline="") as fp:
    out = csv.DictWriter(fp, fields, lineterminator="\n")
    out.writeheader()
    for name in ("edges", "shapes", "real"):
        a = list(csv.DictReader(open(name + ".csv")))
        b = csv.DictReader(open("before/" + name + ".csv"))
        for row, snapshot in zip(a, b, strict=True):
            if any(snapshot[k] != v for k, v in row.items()):
                raise ValueError(row)
            out.writerow({k: snapshot[k] for k in fields})
with open("public/before.log", "x") as fp:
    print(hashlib.sha256(Path("before/l0").read_bytes()).hexdigest(), " before/l0", file=fp)
    for name in ("edges", "shapes", "real"):
        log = Path("before/" + name + ".log").read_text().splitlines()
        if "after " + name not in log:
            raise ValueError(name)
        for line in log:
            if line.startswith(("before ", "after ", "2026/", "SwapFree:")):
                print(line.rstrip(), file=fp)
PY
