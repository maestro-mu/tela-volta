#!/usr/bin/env bash
# Run as an ordinary user, only after validating the synthetic runs.
set -euo pipefail
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
test ! -L l0
sha256sum l0 /usr/local/bin/ncu
readelf -d ./l0
ldd ./l0
dpkg-query -S "$(realpath /usr/local/bin/ncu)"
/usr/local/bin/ncu --version
awk '$2=="l0" && length($1)==64 {print}' build.log | sha256sum -c -
for input in forced full v qk; do
  grep -q "^$input,p20,normal,0,0,0," numeric.csv
  for file in data/"$input"/{description,fp,p20,p20.bits,expected,kv64,bias64}; do
    test "$(realpath "$file")" = "$PWD/$file"
    test -f "$file"
    test -O "$file"
    test "$(stat -c %a "$file")" = 600
    sha256sum "$file"
  done
done > synthetic.sha256
