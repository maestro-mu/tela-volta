source source/docs/volta/ref2va/evidence/phase-3b.3-7/env.sh
e=source/docs/volta/ref2va/evidence/phase-3b.3-7.1
prior=$HOME/tela-phase3b3-7/run
comfy=$HOME/tela-mug-sampler-20261213
res=("${common[@]/lcm/res_multistep}")
api=("$b/test_volta_ref2va_api" "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
