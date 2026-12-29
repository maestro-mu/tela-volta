#!/usr/bin/env bash
# sweet only, from a fresh private directory containing source.tgz and the LF analysis scripts in analysis/.
set -euo pipefail
umask 077
job=$PWD
base=$HOME/tela-phase0b-i16e.gm4RnLjo
old=$HOME/tela-phase4f1c
orig=$old/review/20261216-175225.RGf2UQ
prior=$HOME/tela-phase0b.Xp4EBwjs
lab=$job/source/scripts/volta/eros
ev=$job/source/docs/volta/optimization/evidence
py=$HOME/venvs/comfy-v100/bin/python
lock=$job/source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
export PYTHONPATH=$lab:$job/source/scripts:$ev/phase-4f.1a:$ev/phase-4f.1b
export TMPDIR=$job/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export CHECKPOINT=$HOME/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
export FIXTURE=$HOME/tela-phase3b3-3/fixture MODELS=$HOME/ComfyUI/models PATH=/usr/local/cuda-12.9/bin:$PATH
unset DETAIL CAPTURE CALIBRATION PYTHONOPTIMIZE
red=$HOME/red-mug-20261218-145653.qF2l7JxN
export REVIEW=$job/review

if [[ "$#" == 1 && $1 == audit ]]; then
    exec "$py" -B "$lab/i16e_full_audit.py"
fi
[[ "$#" == 1 && $1 == render && ! -e data && ! -e review && ! -e evidence ]]
df -B1 .
free -b
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
mkdir tmp log source review data evidence
tar -xzf source.tgz -C source
cp analysis/i16e_full*.py analysis/i16e_stripes.py "$lab/"
ln -s "$base/build" build
ln -s "$old/private" private
ln -s "$ev/phase-4f.1c" public
ln -s "$old/source/native/assets" assets
python3 -B "$ev/phase-0b-i16e/verify.py" | tee log/previous.txt
sha256sum source.tgz build/tela build/libtela.so "$base"/read/work/*.safetensors "$CHECKPOINT" \
    private/eros-v1-orthfix-w4-r32.safetensors "$prior"/work/*.safetensors | tee log/models.sha256
sha256sum "$MODELS"/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
    "$MODELS"/vae/minimax_h3_{video_vae_fp16,audio_vae_fp32}.safetensors "$FIXTURE"/{prompt.txt,reference.png} \
    "$old"/source/native/tests/fixtures/volta_t2va.txt assets/qwen2-tokenizer/{MANIFEST.json,merges.txt,tokenizer_config.json,vocab.json} >log/inputs.sha256
python3 -B "$lab/i16e_full_observe.py" build >log/build 2>&1
python3 -B "$lock" python3 -B "$lab/i16e_full_observe.py" smoke >log/smoke 2>&1
"$py" -B "$lab/i16e_full_inputs.py"
"$py" -B - <<'PY' | tee log/old-decode
from i16e_full_inputs import *
from media import inspect
doc={}
for case, methods in read(OUT/"inputs.json")["controls"].items():
    doc[case]={}
    for method, info in methods.items():
        path=Path(info["movie"])
        expected=read(RED/(B_FILE+"-media.json")) if method=="B" else read(REF/(case+"-media.json"))["movies"][str(path.relative_to(ORIG))]
        m=inspect(path)
        assert all(m[k]==expected[k] for k in ("sha256","pcm","rgb"))
        doc[case][method]=m
save(OUT/"old_decode.json",doc)
PY
"$py" -B "$lab/i16e_stripes.py"
# Schedule CPU-only analysis outside timed intervals in a replay.
"$py" -B "$lab/i16e_full_screen.py" controls >log/screen
"$py" -B "$lab/i16e_full_regions.py" before
set -- 0 1 2 3 4
for i in "$@"; do
    df -B1 .
    python3 -B "$lock" "$py" -B "$lab/i16e_full.py" launch "$i" >"log/run$i" 2>&1 || { tail -18 "log/run$i"; exit 1; }
    tail -4 "log/run$i"
done
date -Iseconds
for scene in mug_dense mug_spark_cache boat_dense; do
    "$py" -B "$lab/i16e_full_tables.py" "$scene"
    "$py" -B "$lab/i16e_full_screen.py" "$scene" I16E
    if [[ $scene == mug* ]]; then
        "$py" -B "$lab/i16e_full_regions.py" "$scene"
    fi
    "$py" -B "$lab/i16e_full_review.py" "$scene"
done
"$py" -B "$lab/i16e_full_tables.py" performance
"$py" -B "$lab/i16e_full_audit.py"
