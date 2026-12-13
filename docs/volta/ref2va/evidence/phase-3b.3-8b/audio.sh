#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/../phase-3b.3-7.1/env.sh"
latent="$HOME/tela-phase3b3-2/baseline-latents/audio.safetensors"
cmake --build "$b" --parallel 4 --target tela-volta-codecs >logs/codec-probe-build.log 2>&1
sha256sum "$latent" "$b/tela-volta-codecs"
python3 locked.py "$b/tela-volta-codecs" audio "$models/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "$latent" latent run/pcm.safetensors
"$py" -B - "$latent" <<'PY'
import hashlib
import sys
from safetensors.numpy import load_file

z = load_file(sys.argv[1])["latent"]
pcm = load_file("run/pcm.safetensors")["output"]
assert z.shape == (1, 32, 2, 235) and pcm.shape == (188000, 2)
assert z.dtype == pcm.dtype == "float32"
print("audio=" + hashlib.sha256(z.tobytes()).hexdigest(), "pcm=" + hashlib.sha256(pcm.tobytes()).hexdigest())
PY
