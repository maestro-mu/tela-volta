#!/usr/bin/env bash
# sweet, after the SM70 Release build and the RGB24 Encoder run.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "usage: bash request-run.sh SOURCE_ROOT SM70_BUILD NATIVE_LATENT_F32 NEW_DISK_DIR" >&2
  exit 2
fi
source_dir=$(realpath "$1")
build=$(realpath "$2")
latent=$(realpath "$3")
work=$(realpath -m "$4")
here=$(dirname "$(realpath "$0")")
cuda=/usr/local/cuda-12.9
models=$HOME/ComfyUI/models
checkpoint=$models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
fixture=$HOME/tela-phase3b3-3/fixture
dit=$build/test_volta_ref2va_request
run=$work/run
umask 077
mkdir "$work"
mkdir "$work/tmp"
export TMPDIR=$work/tmp
flags=(-std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -Wall -Wextra -Werror -Wno-missing-field-initializers
       -Wno-dangling-reference -I "$source_dir/native/tests" -I "$source_dir/native/src"
       -I "$source_dir/native/include" -I "$cuda/include")
libs=(-L "$build" -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs
      -ltela_volta_dit -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group
      -L "$cuda/lib64" -lcudart -lcublasLt -pthread -ldl -lrt)
ccache g++-14 "${flags[@]}" "$here/request-pack.cpp" "${libs[@]}" -o "$work/request-pack"
ccache g++-14 "${flags[@]}" "$here/../phase-3b.3-3/decode.cpp" "${libs[@]}" -o "$work/decode"
"$work/request-pack" "$fixture" "$latent" "$run" | tee "$work/request-pack.log"
sha256sum "$latent" "$work/request-pack" "$dit" "$work/decode" "$run"/*-request.safetensors > "$work/request.sha256"
for name in fixed native; do
  for mode in one eight; do
    python3 "$here/locked.py" "$dit" "$checkpoint" "$run/$name-request.safetensors" "$run/$name-$mode" "$mode" \
      2>&1 | tee "$work/request-$name-$mode.log"
  done
  python3 "$here/locked.py" "$work/decode" "$models" "$run/$name-eight/result" "$run/$name.mp4" \
    2>&1 | tee "$work/request-$name-decode.log"
done
"$HOME/venvs/comfy-v100/bin/python" -B "$here/request-compare.py" "$run" > "$work/request-comparison.json"
sha256sum --check "$work/request.sha256"
