#!/usr/bin/env bash
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
phase=${1:?phase}
shift
b=build-sm70
cmake --build "$b" --parallel 4 --target tela-cli tela "$@" >"logs/$phase-build.log" 2>&1 || {
  tail -40 "logs/$phase-build.log"
  exit 1
}
if [[ $phase == b1 ]]; then "$b/test_engine_request"; fi
if [[ $phase == b2 ]]; then "$b/test_volta_contract"; fi
bash "$(dirname "$0")/smoke.sh" "$phase" >"logs/$phase.log" 2>&1 || {
  tail -15 "logs/$phase.log"
  exit 1
}
tail -6 "logs/$phase.log"
