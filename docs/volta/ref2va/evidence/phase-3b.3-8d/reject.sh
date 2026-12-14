#!/usr/bin/env bash
# Run in a new scratch directory alongside source/. Only the private copies are modified.
set -euo pipefail
here=$(dirname "$0")
work=$(mktemp -d "$PWD/negative.XXXXXXXX")
fmha=$work/fmha
cutlass=$work/cutlass
cp -a "$HOME/tela-phase2c-1cat" "$fmha"
cp -a "$HOME/tela-phase2c-cutlass" "$cutlass"
for dir in "$fmha" "$cutlass"; do
  test -d "$dir/.git"
  git -C "$dir" rev-parse HEAD
  test -z "$(git -C "$dir" status --porcelain=v1 -uall)"
done
configure() {
  local name=$1 arch=$2 root1=$3 root2=$4
  shift 4
  bash "$here/configure.sh" "$work/$name" "$arch" Release OFF \
    -DTELA_VOLTA_FMHA_ROOT="$root1" -DTELA_VOLTA_CUTLASS_ROOT="$root2" "$@"
}
reject() {
  local pattern=$1
  shift
  if configure "$@" >"$work/$1.log" 2>&1; then echo "unexpected acceptance $1"; exit 1; fi
  printf '%s: ' "$1"
  grep -Fm1 "$pattern" "$work/$1.log"
}
configure correct 70 "$fmha" "$cutlass" >"$work/correct.log"
echo 'clean fixed pair accepted'
reject 'requires both pinned' neither 70 '' ''
reject 'requires both pinned' only-fmha 70 "$fmha" ''
reject 'requires both pinned' only-cutlass 70 '' "$cutlass"
reject 'revision mismatch' wrong-fmha 70 "$cutlass" "$cutlass"
reject 'revision mismatch' wrong-cutlass 70 "$fmha" "$fmha"
reject 'checkout root' subdir 70 "$fmha/flash-attention-v100" "$cutlass"
reject 'sm70-only' mixed '70;86' "$fmha" "$cutlass"
reject 'sm70-only' mixed-real '86;70-real' "$fmha" "$cutlass"
reject 'sm70-only' mixed-all all "$fmha" "$cutlass"
# Exercise the actual project guard with a simulated compiler version after language detection.
echo 'set(CMAKE_CUDA_COMPILER_VERSION 13.0)' >"$work/version.cmake"
reject 'CUDA 13 removed' simulated-cuda13 70 "$fmha" "$cutlass" -DCMAKE_PROJECT_tela_INCLUDE="$work/version.cmake"
touch "$fmha/flash-attention-v100/kernel/h3/extra.hpp"
reject 'tree modified' untracked 70 "$fmha" "$cutlass"
rm "$fmha/flash-attention-v100/kernel/h3/extra.hpp"
echo extra >>"$cutlass/LICENSE.txt"
reject 'tree modified' tracked-cutlass 70 "$fmha" "$cutlass"
echo extra >>"$fmha/flash-attention-v100/LICENSE"
reject "tree modified" tracked-fmha 70 "$fmha" "$HOME/tela-phase2c-cutlass"
