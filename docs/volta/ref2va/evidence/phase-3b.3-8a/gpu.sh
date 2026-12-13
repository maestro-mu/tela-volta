#!/usr/bin/env bash
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
archive=$HOME/tela-phase3b3-7.1
gate() {
  local name=$1
  shift
  echo "$name"
  test ! -e "logs/$name.log"
  python3 locked.py "$@" >"logs/$name.log" 2>&1 || { tail -15 "logs/$name.log"; exit 1; }
  tail -4 "logs/$name.log"
}

case "$1" in
  core)
    gate l0 ctest --test-dir "$b" --output-on-failure -L l0 --no-tests=error
    grep -F '0 tests failed out of 10' logs/l0.log
    gate shapes ctest --test-dir "$b" -R '^volta_encoder_shapes$' --no-tests=error --output-on-failure
    if grep -E 'Skipped|Not Run' logs/{l0,shapes}.log; then exit 1; fi
    gate vae "$b/test_volta_video_encoder" "$models/vae/minimax_h3_video_vae_fp16.safetensors" "$old/reference" lifecycle
    gate pipeline "$b/test_volta_pipeline" "$checkpoint" "$models" source/native/tests/fixtures/volta_t2va.txt \
      run/pipeline "$HOME/tela-phase3b3-2/fresh-fixture/inputs.safetensors" --request-only
    ;;
  short)
    for label in lcm res1 toy-lcm toy-res; do
      case "$label" in
        lcm) args=("${common[@]}" "${ref[@]}"); previous="$archive/run/lcm" ;;
        res1) args=("${res[@]}" "${ref[@]}"); previous="$archive/run/res1" ;;
        toy-lcm) args=("${common[@]}" "${toy[@]}"); previous=run/base-toy-lcm ;;
        toy-res) args=("${res[@]}" "${toy[@]}"); previous=run/base-toy-res ;;
      esac
      if [[ $label == toy-* ]]; then
        gate "base-$label" env OBSERVE=short TRACE_DIR="$previous" "$archive/observed/tela" "${args[@]}" "${short[@]}" -o "$previous.mp4"
        before="logs/base-$label.log"
      else
        before="$e/$label.log"
      fi
      gate "$label" env OBSERVE=short TRACE_DIR="run/$label" observed/tela "${args[@]}" "${short[@]}" -o "run/$label.mp4"
      diff -qr "$previous" "run/$label"
      pattern='^(prompt rows=|sheet h=|layout rows=|raw rgb=|trajectory ref_unchanged=)'
      diff <(grep -E "$pattern" "$before" | sed -E 's/vram_bytes=[0-9]+ //') \
           <(grep -E "$pattern" "logs/$label.log" | sed -E 's/vram_bytes=[0-9]+ //')
      gate "$label-cli" "$b/tela" "${args[@]}" "${short[@]}" -o "run/$label-cli.mp4"
      cmp "run/$label-cli.mp4" "run/$label.mp4"
      cmp "run/$label.mp4" "$previous.mp4"
      if [[ $label == toy-res ]]; then cmp "run/$label.mp4" "$archive/run/t2va.mp4"; fi
      echo "byte match $label: $(find "run/$label" -type f | wc -l) diagnostic files, raw hashes and MP4"
      sha256sum "run/$label-cli.mp4"
    done
    ;;
  saved)
    gate reject bash "$e/reject.sh"
    for label in lcm res1; do
      gate "$label-read" "$b/tela" render --checkpoint "$checkpoint" --models "$models" --cuda-graph off \
        --spark off --reuse off --lora none --request "$archive/run/$label/request.safetensors" -o "run/$label-read.safetensors"
    done
    "$py" -B - <<'PY'
from safetensors.numpy import load_file
for label in ("lcm", "res1"):
    got = load_file(f"run/{label}-read.safetensors")["video"]
    direct = load_file(f"run/{label}/result/video.safetensors")["latent"][0]
    assert (got.dtype, got.shape, got.tobytes()) == (direct.dtype, direct.shape, direct.tobytes())
    print(label, "archived request vs direct: video bit-exact")
PY
    gate request "$b/test_volta_ref2va_request" "$checkpoint" run/res1/request.safetensors run/lifecycle lifecycle
    for part in audio video; do cmp run/{res1,lifecycle}/result/"$part".safetensors; done
    echo 'retry: both latent files bit-exact'
    ;;
  api)
    gate samplers "${api[@]}" samplers run/samplers.mp4
    cmp run/{samplers,res1-cli}.mp4
    ln -s "$checkpoint" run/alias.safetensors
    gate lifecycle "${api[@]}" lifecycle "$PWD/run/alias.safetensors"
    ;;
  *) exit 2 ;;
esac
