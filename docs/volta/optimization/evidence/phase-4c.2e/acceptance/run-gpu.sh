#!/usr/bin/env bash
# No rebuild or privileged profiling. Use the previously verified SM70-only executable.
set -euo pipefail
umask 077
: "${D:?retained phase-4c.2d directory}"
[[ "$(pwd -P)/" != "$(realpath "$D")/"* ]]
test ! -e data
mkdir -p tmp
cp "$D/l0" "$D/gpu.sh" .
sha256sum -c <<'EOF'
54d992bddce89e775839737f718a39cdef38c3ac9be719506552b072d4347bca  l0
cde0379c1a83f45608b125f7fd61d08ff7773d6ae8617fdb966ad9a6ecc9b159  gpu.sh
EOF
python3 -B controls.py
bash gpu.sh numeric
# "all dump" builds representatives for inspection. Check the actual no-merge
# execution too, where the conversion of unused representatives is skipped.
mkdir plain
cd plain
cp ../l0 .
python3 -B ../controls.py
sed -i 's/ dump / check /' numeric.jobs
bash ../gpu.sh numeric
