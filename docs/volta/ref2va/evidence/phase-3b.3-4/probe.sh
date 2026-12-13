#!/usr/bin/env bash
set -euo pipefail
export TMPDIR="$PWD/tmp" PATH="/usr/local/cuda-12.9/bin:$PATH"
e="$PWD/docs/volta/ref2va/evidence/phase-3b.3-3"
src="$PWD/source/native"
# Link the existing short decode harness to each freshly built set of archives.
for build in pre-build build-sm70; do
  ccache g++-14 -std=c++20 -O2 -DTELA_VOLTA_DENSE=1 -Wall -Wextra -Werror \
    -Wno-missing-field-initializers -Wno-dangling-reference -I "$src/tests" -I "$src/src" \
    -I "$src/include" -I /usr/local/cuda-12.9/include "$e/decode.cpp" -L "$build" \
    -Wl,--start-group -ltela_volta_pipeline -ltela_volta_text -ltela_volta_codecs -ltela_volta_dit \
    -ltela_volta_nn -ltela_volta -ltela_core -Wl,--end-group -L /usr/local/cuda-12.9/lib64 \
    -lcudart -lcublasLt -pthread -ldl -lrt -o "$build/decode"
done
cmp pre-build/decode build-sm70/decode
sha256sum pre-build/decode build-sm70/decode
# Remove one partial's storage on a tail. The host test must fail before any GPU launch.
cd build-sm70
sed 's/div_up(rows, chunk_rows)/rows \/ chunk_rows/' "$src/src/kernels/conv/prepare.cu" > ../tmp/short_stats.cu
ccache nvcc -ccbin=/usr/bin/g++-14 -std=c++20 -O3 -DNDEBUG -arch=sm_70 -Wno-deprecated-gpu-targets \
  -I "$src/src" -I "$src/include" -c ../tmp/short_stats.cu -o ../tmp/short_stats.o
python3 - <<'PY'
from pathlib import Path
import shlex
import subprocess

command = Path('CMakeFiles/test_volta_video_plan.dir/link.txt').read_text()
args = [a for a in shlex.split(command) if not a.startswith('-Wl,--dependency-file=')]
args[args.index('libtela_volta_encoder_check.a')] = '../tmp/short_stats.o'
args[args.index('-o')+1] = '../tmp/short_stats'
subprocess.run(args, check=True)
test = subprocess.run(['../tmp/short_stats'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print('expected rejection', test.returncode, test.stdout)
assert test.returncode == 1 and "last partial owns a slot" in test.stdout
PY
./test_volta_video_plan
