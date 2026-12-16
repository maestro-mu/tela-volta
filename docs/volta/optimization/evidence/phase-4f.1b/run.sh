#!/usr/bin/env bash
# Run once from a fresh, disk-backed directory containing source/ and build/.
source source/docs/volta/optimization/evidence/phase-4f.1b/lab.sh
: "${CHECKPOINT:?}" "${SAFETY:?}" "${FIXTURE:?}" "${MODELS:?}" "${FP64_PYTHON:?}"
test ! -e trial.safetensors
mkdir -p tmp
sha256sum "$CHECKPOINT" "$SAFETY/inputs.safetensors" "$FIXTURE/short-request.safetensors" >inputs.sha256
diff -u <(cut -c1-64 "$lab/inputs.sha256") <(cut -c1-64 inputs.sha256)
compile "$lab/inspect.cpp" -o inspect
compile -shared "$lab/probe.cpp" -o probe.so
bash "$lab/observe.sh"
compile "$lab/routes.cpp" source/native/src/models/h3/request.cpp -o routes >routes-build.log 2>&1
compile "$lab/api.cpp" -o api -Lbuild -ltela -Wl,-rpath,"$PWD/build" >api-build.log 2>&1

# First test the full schema and placement. Only block zero is populated later.
python3 "$lab/schema.py" >schema.log 2>&1
{ locked ./inspect w8 "$CHECKPOINT"; locked ./inspect w4 trial.safetensors; locked ./inspect ring trial.safetensors; } >layout.log 2>&1
locked python3 "$prior/experiment.py" small >small.log 2>&1
locked python3 "$prior/experiment.py" bench >bench.log 2>&1
OPENBLAS_NUM_THREADS=12 locked "$FP64_PYTHON" "$prior/exhaustive.py" >all.log 2>&1
{ locked ./observe w8 "$CHECKPOINT" "$SAFETY"; locked ./observe w8 "$CHECKPOINT" "$FIXTURE/short-request.safetensors"; } >w8.log 2>&1
export OPENBLAS_NUM_THREADS=12
locked "$FP64_PYTHON" "$lab/eros.py" convert >convert.log 2>&1
{ locked ./observe w4 trial.safetensors "$SAFETY"; locked ./observe w4 trial.safetensors "$FIXTURE/short-request.safetensors"; } >w4.log 2>&1
"$FP64_PYTHON" "$lab/eros.py" compare >compare.log 2>&1
export OPENBLAS_NUM_THREADS=1
python3 "$lab/summarize.py" >estimate.json

ctest --test-dir build -L cpu --no-tests=error --output-on-failure >cpu.log 2>&1
locked ctest --test-dir build -L "^l[01]$" --no-tests=error --output-on-failure >gpu.log 2>&1
locked ./routes trial.safetensors "$FIXTURE/short-request.safetensors" >routes.log 2>&1
locked ./api "$PWD/trial.safetensors" "$CHECKPOINT" "$MODELS" "$FIXTURE/short-request.safetensors" >api.log 2>&1
locked build/test_volta_trajectory_api trial.safetensors "$SAFETY" life-w4 w4a16 >life-w4.log 2>&1
locked build/test_volta_trajectory_api "$CHECKPOINT" "$SAFETY" life-w8 >life-w8.log 2>&1
args=(render --models "$MODELS" --checkpoint "$PWD/trial.safetensors" --quant dit=w4a16 --quant text=int8 --spark off --reuse off --cfg 1 --shift 12/3 --cuda-graph off --request "$FIXTURE/short-request.safetensors" -o measured.safetensors)
locked python3 source/scripts/profile_mem.py --repeat 2 --ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom --forbid-orphans --timeout-s 600 --json memory.json -- "$PWD/build/tela" "${args[@]}" >profile.log 2>&1
locked build/test_volta_pipeline "$CHECKPOINT" "$MODELS" "$FIXTURE/prompt.txt" c8 "$SAFETY/inputs.safetensors" --request-only >c8.log 2>&1
locked build/test_volta_pipeline "$PWD/trial.safetensors" "$MODELS" "$FIXTURE/prompt.txt" c4 "$SAFETY/inputs.safetensors" --w4-request-only >c4.log 2>&1
args=(render --models "$MODELS" --checkpoint "$CHECKPOINT" --quant dit=int8 --quant text=int8 --spark off --reuse off --cfg 1 --shift 12/3 --cuda-graph off --request "$FIXTURE/short-request.safetensors" -o measured-w8.safetensors)
locked python3 source/scripts/profile_mem.py --repeat 2 --ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 10 --forbid-nonzero --forbid-oom --forbid-orphans --timeout-s 600 --json memory-w8.json -- "$PWD/build/tela" "${args[@]}" >profile-w8.log 2>&1
for t in memcheck initcheck synccheck racecheck; do
  locked compute-sanitizer --tool "$t" --error-exitcode 86 build/test_volta_w4a16 --linear >"$t.log" 2>&1
done
locked compute-sanitizer --tool memcheck --error-exitcode 86 build/test_volta_w4a16 --block >block-memcheck.log 2>&1
locked compute-sanitizer --tool memcheck --error-exitcode 86 ./inspect ring trial.safetensors >ring-memcheck.log 2>&1
python3 source/scripts/check_spills.py build --strict-hot --jobs 2 --json spills.json >spills.log 2>&1
python3 source/scripts/check_spills.py build/CMakeFiles/tela_kernels.dir/src/kernels/linear/compat/w4.cu.o --strict-hot --all --jobs 1 >w4-spills.log 2>&1
(cd source
python3 scripts/style_scan.py . --include-tests --strict >../style.log 2>&1
python3 scripts/perf_lint.py --strict >../lint.log 2>&1)
compile "$lab/admission.cpp" -o admission
./admission "$CHECKPOINT" trial.safetensors >admission.log
sha256sum build/tela build/libtela.so build/test_volta_w4a16 ./probe.so ./observe ./inspect ./api ./routes >binaries.sha256
sha256sum -c inputs.sha256 >verified.log
python3 "$lab/compare_sass.py" >sass.log
python3 "$lab/export.py"
