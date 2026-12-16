#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${REVIEW:?}" "${FP64_PYTHON:?}" "${lock:?}"
render() { python3 "$lock" python3 "$here/run.py" "$@"; }
case "$1" in
  short)
    export PYTHONPATH=$here:$PYTHONPATH
    for bits in 8 4; do
      python3 "$lock" python3 -c "from inputs import observe_short; observe_short('boat',$bits); observe_short('mug',$bits)"
    done
    python3 "$here/media.py" short
    python3 "$here/analysis.py" short
    python3 "$here/projections.py" floors
    ;;
  first)
    for n in 1 2 3 4; do
      render mug "$n" first
      file=( "$REVIEW/0${n}_"*.mp4 )
      python3 "$here/media.py" "$(basename "${file[0]}")"
      echo "READY $n"
    done
    ;;
  repeat)
    for group in second third; do
      for n in 1 2 3 4; do render mug "$n" "$group"; done
    done
    ;;
  observed)
    for scene in mug alt boat; do
      for n in 1 2 3 4; do render "$scene" "$n" observed; done
      python3 "$here/analysis.py" "$scene"
      if [ "$scene" != mug ]; then "$FP64_PYTHON" "$here/pairs.py" "$scene" dense spark_cache; fi
    done
    ;;
  pressure)
    for gib in 4 6 8; do
      python3 "$lock" python3 "$here/pressure.py" "$gib" || {
        rc=$?
        if [ "$rc" = 3 ] && [ -f "public/reserve$gib.json" ]; then break; fi
        exit "$rc"
      }
    done
    render mug 2 retry
    render mug 1 rollback
    ;;
  *) exit 2;;
esac
echo "$1 complete"
