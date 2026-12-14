set -euo pipefail
umask 077
export C=${C:?pass retained 4C.2C directory}
export PREV=${PREV:?pass retained 4C.2B directory}
export E=$C/source/docs/volta/optimization/evidence
export PYTHONPATH=$C:$E/phase-4c.1:$E/phase-4c.2b
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp data
