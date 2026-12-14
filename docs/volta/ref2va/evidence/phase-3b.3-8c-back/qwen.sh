#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(realpath "$(dirname "$0")")
source "$here/../phase-3b.3-6/env.sh"
tag=${1:?before or after}
out=run/qwen-$tag
mkdir "$out"
sed -e '/^void pack(/,/^}/d' -e '/if (name=="lm" && i>3/d' \
    -e '/^      pack(fixture,result,check::read/,/^      pack(fixture,result,std::move/d' "$e/probe.cpp" >tmp/probe.cpp
cp "$here/payload.inc" tmp/payload.inc
if [[ $tag == before ]]; then
  sed -i -e 's/verify(l.qkv,/verify(l.qkv.weight,/' -e 's/verify(l.o,/verify(l.out.weight,/' \
    -e 's/verify(l.gate_up,/verify(l.up.weight,/' -e 's/verify(l.down,/verify(l.down.weight,/' \
    -e 's/l.ln1/l.norm1/g;s/l.ln2/l.norm2/g' tmp/payload.inc
fi
sed -e '1i#include "core/sha256.h"\n#include <iostream>' -e '/^  resident.work.resize/i#include "payload.inc"' \
  source/native/src/models/qwen3vl/f32.cpp >tmp/encoder.cpp
source <(sed -n '/^cuda=/,/^      -L /p' "$e/build.sh")
ccache g++-14 "${flags[@]}" -isystem source/native/third_party -c tmp/encoder.cpp -o tmp/encoder.o
ccache g++-14 "${flags[@]}" tmp/probe.cpp tmp/encoder.o "${libs[@]}" -o tmp/probe
ccache g++-14 "${flags[@]}" source/native/apps/volta/text.cpp tmp/encoder.o "${libs[@]}" -o tmp/toy
probe[0]=tmp/probe
probe[6]=$out
python3 locked.py env CHECK_PAYLOAD=1 "${probe[@]}" trace
python3 locked.py env CHECK_PAYLOAD=1 tmp/toy "$q" source/native/assets/qwen2-tokenizer \
  source/native/tests/fixtures/volta_t2va.txt "$out/toy.safetensors"
for path in "$out"/*.f32; do
  name=$(basename "$path")
  if [[ -f "$HOME/tela-phase3b3-6/run/$name" ]]; then cmp "$path" "$HOME/tela-phase3b3-6/run/$name"; echo "phase6 $name"; fi
done
(cd "$out"; sha256sum *.f32 toy.safetensors) >"logs/qwen-$tag.sha256"
if [[ $tag == after ]]; then
  diff -qr run/qwen-before "$out"
  cmp logs/qwen-{before,after}.sha256
  python3 locked.py "${probe[@]}" bench
  python3 locked.py "${probe[@]}" lifecycle
fi
