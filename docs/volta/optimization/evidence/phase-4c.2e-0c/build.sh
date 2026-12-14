#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
test "$(id -u)" != 0
test "$(stat -c %a .)" = 700
test "$PWD" != "$B"
mkdir -p export
for item in 1cat:d02a050666497ba88c9c048f656f46ae544fc170 cutlass:da5e086dab31d63815acafdac9a9c5893b1c69e2; do
  repo=$HOME/tela-phase2c-${item%:*}
  test "$(git -C "$repo" rev-parse HEAD)" = "${item#*:}"
  test -z "$(git -C "$repo" status --porcelain)"
  echo "$item clean"
done
nvcc --version | grep release
g++-14 -dumpfullversion
python3 -B connect.py >tmp/parents
diff -u parents.sha256 tmp/parents
(cd "$B"; sha256sum -c - <<'EOF'
54d992bddce89e775839737f718a39cdef38c3ac9be719506552b072d4347bca  k0
46407a7ccc276f9f15d66944609646f5f0a7ab5eaef30fdc723555a75ed6a9f3  k15
83e785c7a86c3fbfdcf948bf77e823c5341ea8f2bc735edbbb4d7cefedbb7894  fp32
EOF
)
cp "$B"/{k0,k15,fp32,dense,cases.json} .
compile() {
  ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
    --ftz=false --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v -lineinfo \
    -DPV_K=15 -include pv.cuh -I. -I"$E/phase-4c.2b" -I"$E/phase-4c.2a" \
    -I"$C/source/native/src" -I"$HOME/tela-phase2c-1cat/flash-attention-v100/kernel/h3" \
    -I"$HOME/tela-phase2c-cutlass/include" \
    -I"$HOME/tela-phase2c-cutlass/examples/41_fused_multi_head_attention" \
    l0.cu -o "$1" >"$1.build" 2>&1 || { head -50 "$1.build"; return 1; }
  sha256sum "$1"
}
compile repair
if [[ -f observe.py ]]; then
  python3 -B observe.py
  compile observe
fi
