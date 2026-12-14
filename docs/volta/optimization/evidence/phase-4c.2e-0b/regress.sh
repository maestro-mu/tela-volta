#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
cp "$D/cases.json" .
export PYTHONPATH="$PWD:$A:$PYTHONPATH"
python3 -B "$A/boundaries.py" >tmp/boundaries.json
cmp tmp/boundaries.json "$A/boundaries.json"
echo "45 boundaries identical"
python3 -B "$E/phase-4c.1/test_oracle.py"
python3 -B "$E/phase-4c.2b/test_summary.py"
ctest --test-dir "$PREV/tests70" --no-tests=error --output-on-failure -L cpu
cp "$D/sanitize.jobs" sanitize.jobs
echo "fast_summary p20 normal dump D 1" >>sanitize.jobs
echo "scaled_exact p20 normal check D 1" >>sanitize.jobs
# Link only the two input files. Never write to the retained directory.
for name in bad3 nonfinite0 range; do
  mkdir -p "data/$name"
  for file in description fp; do
    ln -sfn "$D/data/$name/$file" "data/$name/$file"
  done
done
