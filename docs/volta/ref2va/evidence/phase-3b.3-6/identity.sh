#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for dir in "$HOME/tela-phase2c-1cat" "$HOME/tela-phase2c-cutlass"; do
  git -C "$dir" rev-parse HEAD
  test -z "$(git -C "$dir" status --porcelain)"
done
g++-14 --version | head -1
nvcc --version
cmake --version | head -1
sha256sum {base,build-sm70}/{tela,libtela.so,libtela_volta_text.a,libtela_volta_pipeline.a,libtela_volta_dit.a,libtela_volta_codecs.a,libtela_volta.a,libtela_volta_nn.a,test_volta_ref2va_request}
for target in libtela_volta_pipeline.a libtela_volta_dit.a libtela_volta_codecs.a libtela_volta.a libtela_volta_nn.a test_volta_ref2va_request; do
  cmp "base/$target" "$b/$target"
done
sha256sum probe decode native-request "$b"/test_volta_{vision,vision_tokens,text,component} run/{B,D}.safetensors
sha256sum "$HOME"/tela-phase3b3-3/t2va-latents/{video,audio}.safetensors
sha256sum "$f"/{short,full}-request.safetensors "$HOME"/tela-phase3b3-3/reference-native-1/result/{video,audio}.safetensors
git -C "$HOME/ComfyUI" rev-parse HEAD
sha256sum "$HOME"/ComfyUI/comfy/text_encoders/{minimax,qwen35}.py
for name in vision_f32 vision_weights f32; do
  sha256sum "$b/CMakeFiles/tela_volta_text.dir/src/models/qwen3vl/$name.cpp.o"
done
if nm -C "$b/libtela_volta_text.a" | grep -E 'Tf32|tf32_linear|forward_lm_layer_nvfp4'; then exit 1; fi
echo "downstream byte comparison passed"
