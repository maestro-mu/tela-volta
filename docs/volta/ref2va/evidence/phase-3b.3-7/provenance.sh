#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for dir in "$HOME/tela-phase2c-1cat" "$HOME/tela-phase2c-cutlass"; do
  git -C "$dir" rev-parse HEAD
  test -z "$(git -C "$dir" status --porcelain)"
  echo "clean $dir"
done
g++-14 --version | head -1
nvcc --version
cmake --version | head -1
ffmpeg -version | head -1
"$py" -B -c "import numpy, scipy, PIL, safetensors; print(numpy.__version__, scipy.__version__, PIL.__version__, safetensors.__version__)"
grep -E '^CMAKE_(CUDA_ARCHITECTURES|BUILD_TYPE|CXX_COMPILER_LAUNCHER|CUDA_COMPILER_LAUNCHER|CUDA_HOST_COMPILER)|^TELA_(WARNINGS_AS_ERRORS|TESTS|VOLTA.*_ROOT)' "$b/CMakeCache.txt"
(cd source && sha256sum -c ../"$e"/source.sha256)
sha256sum locked.py native-request "$b"/{tela,libtela.so,test_volta_ref2va_api,test_volta_ref2va_request} "$b"/libtela_volta*.a observed/tela {observed-api,cancel}/libtela.so
sha256sum "$f"/{short,full}-request.safetensors ../tela-phase3b3-3/reference-native-1/result/{video,audio}.safetensors ../tela-phase3b3-6/run/D.{mp4,safetensors}
