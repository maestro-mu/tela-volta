#!/usr/bin/env bash
# Execute in a fresh disk directory containing the evidence tree and four read-only inputs.
set -euo pipefail
umask 077
p=docs/volta/ref2va/evidence/phase-3b.3-5
e=$p.1
py="$HOME/venvs/comfy-v100/bin/python"
export PATH="/usr/local/cuda-12.9/bin:$PATH" TMPDIR="$PWD/tmp"
mkdir tmp
python3 "$p/baseline.py" > tmp/baseline.json
cmp "$p/baseline.json" tmp/baseline.json
cmp "$p/limits.json" reference/limits.json
manifest="$PWD/$p/source.sha256"
(cd source && sha256sum -c "$manifest")
ccache g++-14 -std=c++20 -O3 -fPIC -shared -mfma -ffp-contract=off -Wall -Wextra "$e/moments.cpp" -o tmp/moments.so
"$py" -B "$e/common.py"
python3 -B "$e/probe.py"
python3 "$p/locked.py" tmp/probe "$HOME/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors" reference profile
for stage in observe replay local; do
  python3 "$p/locked.py" "$py" -B "$e/$stage.py"
done
"$py" -B "$e/experiment.py" cpuA cpuB cpuC cpuD cpuH
python3 "$p/locked.py" "$py" -B "$e/experiment.py" A B C D H S T E
python3 "$p/locked.py" "$py" -B "$e/spatial.py"
"$py" -B "$e/summary.py"
