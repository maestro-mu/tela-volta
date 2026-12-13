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
grep -E '^CMAKE_(CUDA_ARCHITECTURES|BUILD_TYPE|CXX_COMPILER_LAUNCHER|CUDA_COMPILER_LAUNCHER|CUDA_HOST_COMPILER)|^TELA_(WARNINGS_AS_ERRORS|TESTS|VOLTA.*_ROOT)' "$b/CMakeCache.txt"
(cd source; sha256sum -c ../"$e/source.sha256")
sha256sum locked.py "$comfy"/{signals.py,charts.py,listen-template.html,comparison.json,comfy-initial.safetensors}
cmp "$comfy/comparison.json" "$e/../phase-3b.3-7-sampler/comparison.json"
git -C "$HOME/ComfyUI" rev-parse HEAD
"$py" -B - "$comfy" <<'PY'
import hashlib, json, sys
from pathlib import Path
from importlib.metadata import version
for pkg in ("torch","numpy","scipy","safetensors","Pillow","soundfile"):
    print(pkg, version(pkg))
root = Path(sys.argv[1])
data = json.loads((root / "comparison.json").read_text())
for path, expected in data["comfy_source_sha256"].items():
    got = hashlib.sha256((Path.home()/"ComfyUI"/path).read_bytes()).hexdigest()
    assert got == expected, path
    print("verified", path)
for letter in ("B","C","N"):
    got = hashlib.sha256((root/"review"/(letter+".mp4")).read_bytes()).hexdigest()
    assert got == data["cases"][letter]["mp4_sha256"]
    print(letter, got)
PY
