export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
e=source/docs/volta/ref2va/evidence/phase-3b.3-6
py=$HOME/venvs/comfy-v100/bin/python
models=$HOME/ComfyUI/models
q=$models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
checkpoint=$models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
f=$HOME/tela-phase3b3-3/fixture
old=$HOME/tela-phase3b3-5
b=build-sm70
probe=(./probe "$q" source/native/assets/qwen2-tokenizer "$f" "$old/reference/rgb.u8" "$old/traced/rgb/latent.f32" run)
