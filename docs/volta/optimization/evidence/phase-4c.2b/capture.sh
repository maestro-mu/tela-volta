#!/usr/bin/env bash
# No decoding or media output. Use the 4A native Request, not the old imported request.
set -euo pipefail
umask 077
e=source/docs/volta/ref2va/evidence
request=$HOME/tela-phase4a/run/full/request.safetensors
test ! -e private
echo "86b9acf5cb46cdf23284e652b594d8850d9575cd397197ebb30d571bdedad7d3  $request" | sha256sum -c -
checkpoint=$(awk 'NR==1 {print $2}' "$e/phase-3b.3-7/inputs.log")
sha256sum -c "$e/phase-3b.3-7/inputs.log" > inputs.log
python3 "$e/phase-3b.3-5/locked.py" ./observe "$checkpoint" "$request"
python3 - <<'PY'
import json
from pathlib import Path
ref = json.loads(Path("source/docs/volta/optimization/evidence/phase-4a/full-stats.json").read_text())
got = json.loads(Path("capture.json").read_text())
for key in ("video_sha256", "raw_audio_sha256", "refiner_status"):
    if ref[key] != got[key]:
        raise ValueError(key)
    print(key, got[key])
if got["step_status"] != [r["status"] for r in ref["steps"]]:
    raise ValueError("step status")
print("step status matches")
PY
