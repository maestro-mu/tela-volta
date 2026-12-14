#!/usr/bin/env bash
# Keep sanitizer stdout (the same stream as the device-test CSV) for collection.
set -euo pipefail
source "$D/env.sh"
set -- tilecheck
source <(sed '/^case "\$1" in/,$d' "$D/gpu.sh")
for kind in memcheck initcheck racecheck synccheck; do
  echo "tiles $kind"
  compute-sanitizer --tool "$kind" --error-exitcode 3 ./tiles check
done
sleep 2
snapshot "after $1"
