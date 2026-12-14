#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
source "$here/../phase-3b.3-7.1/env.sh"
safety=$HOME/tela-phase3a/build-phase3a/safety-fixture
sha256sum "$safety/inputs.safetensors"
cmake --build "$b" --parallel 4 --target tela-volta-trajectory >"logs/$1-probe-build.log" 2>&1
if [[ $1 == old ]]; then
  sed '/^  Events events(5)/r '"$here"'/old.inc' source/native/src/models/h3/trajectory.cpp >tmp/views.cpp
else
  cp "$here/new.cpp" tmp/views.cpp
fi
(
  cd "$b"
  args=$(sed -n 's/^CXX_.* = //p' CMakeFiles/tela_volta_dit.dir/flags.make)
  g++-14 $args -include "$here/views.h" -c ../tmp/views.cpp -o views.o
  link=$(sed 's/ -o tela-volta-trajectory / views.o -o views -l:libcrypto.so.3 /' CMakeFiles/tela-volta-trajectory.dir/link.txt)
  if [[ $1 != old ]]; then link=$(echo "$link" | sed 's/"CMakeFiles[^"]*trajectory.cpp.o"//'); fi
  eval "$link"
)
if [[ $1 == invalid ]]; then
  INVALID_CASES=$(mktemp -d "$PWD/tmp/invalid.XXXXXXXX")
  export INVALID_CASES
  trap 'rm -rf -- "$INVALID_CASES"' EXIT
  python3 "$here/invalid.py" "$checkpoint" "$INVALID_CASES"
fi
python3 locked.py "$b/views" "$checkpoint" "$safety" "run/views-$1" 2 50 1 >"logs/$1-views.log" 2>&1
grep '^view ' "logs/$1-views.log" | LC_ALL=C sort >"logs/$1.tsv"
awk '{sum+=$6}END{print NR,sum;exit NR!=740 || sum!=20206999648}' "logs/$1.tsv"
cmp logs/old.tsv "logs/$1.tsv"
