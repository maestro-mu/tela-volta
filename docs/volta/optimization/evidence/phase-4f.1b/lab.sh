set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PATH=/usr/local/cuda-12.9/bin:$PATH
lab=$PWD/source/docs/volta/optimization/evidence/phase-4f.1b
prior=$lab/../phase-4f.1a
export PYTHONPATH=$prior
locked() { python3 source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py "$@"; }
compile() {
  ccache g++-14 -std=c++20 -O3 -DNDEBUG -DTELA_VOLTA_DENSE=1 -fPIC \
    -Isource/native/src -Isource/native/include -Isource/native/tests -Isource/native/third_party \
    -I/usr/local/cuda-12.9/include "$@" -Lbuild -Wl,--start-group -ltela_h3_dit -ltela_common \
    -ltela_gpu -ltela_vram -ltela_nn -ltela_plan -ltela_kernels -ltela_core -Wl,--end-group \
    -L/usr/local/cuda-12.9/lib64 -lcudart -lcublas -lcublasLt -lpthread -ldl -Wl,-z,defs
}
