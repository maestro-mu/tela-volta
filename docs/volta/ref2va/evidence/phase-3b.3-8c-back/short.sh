#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
front=$here/../phase-3b.3-8c-front
a=$here/../phase-3b.3-8a
phase=${1:?phase}
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
if [[ $phase != final ]]; then
  cmake --build build-sm70 --parallel 4 --target tela-cli tela >"logs/$phase-build.log" 2>&1
  sha256sum build-sm70/{tela,libtela.so} >"logs/$phase.sha256"
  if [[ $phase == c4 || $phase == loop ]]; then
    python3 "$front/probes.py" observe >"logs/$phase-observe.log"
  else
    python3 "$here/observe.py" >"logs/$phase-observe.log"
  fi
fi
prev=$HOME/tela-phase3b3-8c-front
for label in toy-lcm toy-res; do
  if [[ ! -e run/base-$label ]]; then
    ln -s "$prev/run/base-$label" run/
    ln -s "$prev/run/base-$label.mp4" run/
    ln -s "$prev/logs/base-$label.log" logs/
  fi
done
sed '/gate "base-\$label"/d' "$a/gpu.sh" >tmp/short.sh
bash tmp/short.sh short
python3 "$a/compare.py" >"logs/$phase-short.json"
cmp "$front/short.json" "logs/$phase-short.json"
python3 "$a/../phase-3b.3-8b/boundary.py" --short >"logs/$phase-boundary.json"
if [[ $phase != final ]]; then
  mkdir "run/$phase" "logs/$phase"
  for name in lcm res1 toy-lcm toy-res; do
    mv logs/{"$name","$name"-cli}.log "logs/$phase/"
    mv run/"$name" run/{"$name","$name"-cli}.mp4 "run/$phase/"
  done
fi
