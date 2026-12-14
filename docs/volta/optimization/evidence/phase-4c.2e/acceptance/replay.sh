#!/usr/bin/env bash
# Run only inside a fresh private directory on sweet. Keep the 4C.2D tree read-only.
set -euo pipefail
umask 077
: "${D:?retained phase-4c.2d directory}" "${C:?retained phase-4c.2c directory}" "${PREV:?retained phase-4c.2b directory}"
[[ "$(pwd -P)/" != "$(realpath "$D")/"* ]]
test ! -e replay
mkdir replay
cd replay
export PYTHONDONTWRITEBYTECODE=1
(cd "$D/export" && python3 -B verify.py) > previous.log
cmp previous.log "$D/export/audit.log"
(cd "$D" && sha256sum -c <(grep -E '  (compare_gpu.py|limits.py|gpu.sh|env.sh|manifest.json|limits.csv)$' export/evidence.sha256))
cp "$D"/{cases.json,manifest.json,limits.csv} .
ln -s "$D/data" data
source "$D/env.sh"
for suite in synth real; do
  python3 -B "$D/compare_gpu.py" "$suite" > "$suite.log"
  items=(attention coverage selection stats anchor)
  if [[ "$suite" == real ]]; then items+=(loss quality); fi
  for item in "${items[@]}"; do
    cmp "$suite-$item.csv" "$D/export/$suite-$item.csv"
  done
  echo "$suite ${#items[@]} tables byte-identical"
done
python3 -B "$D/limits.py" check
cmp limits-check.csv "$D/export/limits-check.csv"
echo "limits 1 table byte-identical"
