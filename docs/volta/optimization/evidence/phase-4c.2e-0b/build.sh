#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
test "$PWD" != "$D"
export H3=$HOME/tela-phase2c-1cat/flash-attention-v100/kernel/h3
(cd "$D"; sha256sum -c - <<'EOF'
54d992bddce89e775839737f718a39cdef38c3ac9be719506552b072d4347bca  l0
a5e6eedbaa1f9034c9ad7e4f809d79c2143716a7ce653074f4364c64e5ca6ac9  l0.cu
599fae79241189a8483e31145f73fe7aaccc6870c288506aebaea928a1765cc4  generate.cuh
d571f2ebf6d2b1b9db6483af170d124abc1df29527fcaff2f534e3e26439ed3f  dense.cu
c9798a3bff8e5dace063c29db1b4787fb946111f928509f81865ffd2b788e71b  build.sh
cde0379c1a83f45608b125f7fd61d08ff7773d6ae8617fdb966ad9a6ecc9b159  gpu.sh
EOF
)
cp "$D"/{l0.cu,generate.cuh,env.sh} .
cp "$D/l0" k0
# Run the existing revision/clean-tree and adapter checks up to compilation.
sed '/^ccache nvcc/,$d' "$D/build.sh" >tmp/pins.sh
bash tmp/pins.sh "$C/source"
echo '8561e76fad8875914ad6cc44fd25efeba9c1904485803102a5e367447a6bebde  shared.inc' | sha256sum -c -
python3 -B derive.py
sha256sum fmha.h default_fmha.h pv.cuh shared.inc scaled.cuh merge.cuh dense.cu
bash "$D/dense.sh"
compile() {
  local variant=$1 k=${1#k}
  if [[ $variant = fp32 ]]; then k=-1; fi
  ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
    --ftz=false --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v -lineinfo \
    -DPV_K="$k" -include pv.cuh -I. -I"$E/phase-4c.2b" -I"$E/phase-4c.2a" \
    -I"$C/source/native/src" -I"$H3" -I"$HOME/tela-phase2c-cutlass/include" \
    -I"$HOME/tela-phase2c-cutlass/examples/41_fused_multi_head_attention" \
    l0.cu -o "$variant" >"$variant.build" 2>&1 || { head -45 "$variant.build"; return 1; }
  sha256sum "$variant"
}
export -f compile
printf '%s\n' fp32 k15 k14 k8 k12 | xargs -n1 -P3 bash -ec 'compile "$1"' _
