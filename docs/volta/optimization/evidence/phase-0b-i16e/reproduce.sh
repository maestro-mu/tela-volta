#!/usr/bin/env bash
# Fresh, disk-backed private directory on sweet. Never restart this script in a completed job.
set -euo pipefail
umask 077
for dir in repo read build out source assets logs tmp observer; do test ! -e "$dir" && test ! -L "$dir" || exit 1; done
df -B1 .
free -b
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=process_name,used_memory --format=csv
for artifact in base.tgz scripts.tgz i16e-changes.diff; do test -f "$artifact"; done
mkdir repo read tmp out logs
tar xzf base.tgz -C repo
set -euo pipefail
umask 077
job=$PWD
repo=$job/repo
e=$repo/docs/volta/optimization/evidence
lab=$repo/scripts/volta/eros
py=$HOME/venvs/comfy-v100/bin/python
lock=$repo/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
export TMPDIR=$job/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=$e/phase-4f.1a:$e/phase-4f.1b
export CHECKPOINT=$HOME/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
export FIXTURE=$HOME/tela-phase3b3-3/fixture
export MODELS=$HOME/ComfyUI/models PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONPATH=$lab:$PYTHONPATH
ln -s repo source
ln -s "$HOME/tela-phase4f1c/source/native/assets" assets
ln -s ../assets read/assets
ln -s ../out read/out
ln -s "$HOME/tela-phase4f1c/private" read/private
ln -s "$e/phase-4f.1c" read/public
ln -s "$HOME/tela-phase0b.Xp4EBwjs/work" read/prior
tar xzf scripts.tgz -C repo
python3 -B "$e/phase-0a/verify.py"
python3 -B "$e/phase-0a-nvfp4/verify.py"
"$py" -B "$lab/test_w4_quality.py"
"$py" -B "$lab/test_w4_nvfp4_quality.py"
python3 -B "$e/phase-0a-i16e-i32/verify.py"
python3 -B "$e/phase-0b/verify.py"
"$py" -B "$lab/test_w4_i16e_i32_quality.py"
(cd read; "$py" -B "$lab/i16e_inputs.py" before)
cmake -S repo/native -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" | tee logs/config.log
cmake --build build --parallel 4 --target tela-cli test_volta_w4a16 >logs/baseline.log 2>&1
cd read
test -f "$job/out/before.json"; test -x "$job/build/test_volta_w4a16"
(cd "$job"; source "$e/phase-4f.1b/lab.sh"; compile -shared "$lab/probe.cpp" -o read/baseprobe.so; sha256sum build/tela read/baseprobe.so >logs/base.sha256)
for n in 2 8; do
  df -B1 .
  python3 -B "$lock" "$py" -B "$lab/i16e_convert.py" "$n" 2>&1 | tee ../logs/prefix$n.log
done
cd "$job"
git -C repo apply --check ../i16e-changes.diff
git -C repo apply ../i16e-changes.diff
cmake --build build --parallel 4 --target test_volta_w4a16 test_volta_contract tela-cli >logs/i16e-build.log 2>&1
python3 -B "$lab/i16e_probe.py"
(
  source "$e/phase-4f.1b/lab.sh"
  compile -shared "$lab/probe.cpp" -o read/strictprobe.so
  compile -shared read/probe.cpp -o read/probe.so
  compile "$lab/inspect.cpp" -o read/inspect
  compile "$repo/scripts/volta/eros/i16e_ring.cpp" -o read/ring
)
./build/test_volta_contract
python3 -B "$lock" build/test_volta_w4a16
cd read
sha256sum ../build/CMakeFiles/tela_kernels.dir/src/kernels/linear/compat/w4.cu.o *.so inspect ../build/test_volta_w4a16 >../logs/pilot_binaries.sha256
python3 -B "$lock" env LD_PRELOAD=/usr/local/cuda-12.9/lib64/libcudart.so.12 OPENBLAS_NUM_THREADS=8 "$py" -B "$lab/i16e_linear.py" pilots
df -B1 .
python3 -B "$lock" "$py" -B "$lab/i16e_convert.py" 200
"$py" -B "$lab/i16e_inputs.py" after
df -B1 .
python3 -B "$lock" "$py" -B "$lab/i16e_convert.py" 200 --finish "$job/read/inspect"
cd "$job"
python3 -B "$lab/i16e_observe.py"
ln -s read/probe.so probe.so
python3 -B "$e/phase-4f.1b/compare_sass.py" >logs/sass.log
cd "$job"
cmake --build build --parallel 4 >logs/tests-build.log 2>&1 || { tail -25 logs/tests-build.log; exit 1; }
ctest --test-dir build --output-on-failure -L cpu --no-tests=error >logs/cpu.log 2>&1 || { tail -35 logs/cpu.log; exit 1; }
tail -7 logs/cpu.log
python3 -B repo/scripts/check_spills.py build --strict-hot --jobs 2 --json logs/spills.json >logs/spills.log 2>&1
tail -n 5 logs/spills.log
python3 -B "$lock" ctest --test-dir build --output-on-failure -L volta --no-tests=error >logs/gpu.log 2>&1 || { tail -40 logs/gpu.log; exit 1; }
tail -10 logs/gpu.log
(cd repo; python3 scripts/style_scan.py . --include-tests --strict >../logs/style_final.log; python3 scripts/perf_lint.py --strict >../logs/lint.log)
cd read
"$py" -B "$lab/i16e_compare.py" previous
model=$job/read/work/eros-v1-orthfix-i16e-r32.safetensors
A=private/eros-v1-orthfix-w4-r32.safetensors
B=prior/eros-v1-orthfix-w4-r32-phase0b.safetensors
function locked { python3 -B "$lock" "$@"; }
{
locked ./inspect w8 "$CHECKPOINT"
locked ./inspect w4 "$A"
locked ./inspect w4 "$B"
locked ./inspect ring "$model"
for pair in "w8 $model" "w4 $CHECKPOINT"; do
  if locked ./inspect $pair; then exit 3; fi
done
} >../logs/loaders.log 2>&1
grep "payload=" ../logs/loaders.log
test "$(grep -c "checkpoint does not match requested DiT path" ../logs/loaders.log)" = 2
locked python3 "$repo/scripts/profile_mem.py" --repeat 2 --ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom --forbid-orphans --timeout-s 300 --json ../logs/memory.json -- "$job/read/ring" "$model" >../logs/profile.log 2>&1 || { tail -18 ../logs/profile.log; exit 1; }
tail -8 ../logs/profile.log
for t in memcheck initcheck synccheck racecheck; do
  locked compute-sanitizer --tool "$t" --error-exitcode 86 ../build/test_volta_w4a16 --linear >../logs/"$t".log 2>&1 || { tail -20 ../logs/"$t".log; exit 1; }
  tail -3 ../logs/"$t".log
done
locked compute-sanitizer --tool memcheck --error-exitcode 86 ../build/test_volta_w4a16 --block >../logs/blockcheck.log 2>&1
locked compute-sanitizer --tool memcheck --error-exitcode 86 ./ring "$model" >../logs/ringcheck.log 2>&1
locked env LD_PRELOAD=/usr/local/cuda-12.9/lib64/libcudart.so.12 OPENBLAS_NUM_THREADS=8 "$py" -B "$lab/i16e_linear.py" bench >../logs/bench.log 2>&1 || { tail -18 ../logs/bench.log; exit 1; }
tail -5 ../logs/bench.log
"$py" -B "$lab/i16e_evidence.py"
export PYTHONPATH=$PYTHONPATH:$repo/scripts
df -B1 .
python3 -B "$lock" "$py" -B "$lab/i16e_short.py" 2>&1 | tee ../logs/render.log
df -B1 .
"$py" -B "$lab/i16e_compare.py" compare 2>&1 | tee ../logs/compare.log
"$py" -B "$lab/i16e_media.py" 2>&1 | tee ../logs/media.log
OPENBLAS_NUM_THREADS=8 "$py" -B "$lab/i16e_compare.py" column 2>&1 | tee ../logs/column.log
LD_PRELOAD=/usr/local/cuda-12.9/lib64/libcudart.so.12 OPENBLAS_NUM_THREADS=8 "$py" -B "$lab/i16e_compare.py" block 2>&1 | tee ../logs/block.log
