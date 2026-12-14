#!/usr/bin/env bash
# Explicit allowlist. Nothing in data/, tmp/ or the capture tree is exported.
source env.sh
grep -E 'Test +#|100% tests|Passed|Test command|Test timeout|^before|^end |^after |MiB|no experiment process' \
  regression.log | cut -c1-240 >focused.log
mkdir -p export
files=(l0.cu generate.cuh dense.cu ids.cu
       env.sh build.sh dense.sh ids.sh gpu.sh profile_inputs.sh counters.sh collect.sh
       inputs.py compare_gpu.py changed.py policy.py extract.py regression.py verify.py limits.py
       limits.csv limits-check.csv limits.log
       bench.memory manifest.json spills.json id-spills.json synthetic.sha256
       {build,dense-build,ids-build,provenance,inputs,oracle,summary,focused,cpu,lint,guard,old,check}.log
       {bench,numeric,real,dense,invalid,legacy,repeat,repeat-check,ids,sanitize,sass,final,counters}.log
       {bench,numeric,real,dense,invalid,legacy,repeat,ids,changed,probability,regression,counters}.csv
       {real,synth}-{coverage,stats,anchor,selection,attention}.csv real-{loss,quality}.csv
       old/{faults,policy}.csv)
cp -- "${files[@]}" export/
(
  cd export
  python3 - <<'PY'
from pathlib import Path
for path in Path(".").glob("*.log"):
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()).rstrip()+"\n")
PY
  export LC_ALL=C
  sha256sum -- *.cu *.cuh *.py *.sh *.log *.csv *.memory manifest.json spills.json id-spills.json synthetic.sha256 >../tmp/digest
)
cp tmp/digest export/evidence.sha256
