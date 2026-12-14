#!/usr/bin/env bash
set -euo pipefail
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
safety=$HOME/tela-phase3a/build-phase3a/safety-fixture
sha256sum "$safety/inputs.safetensors"
python3 locked.py "$b/test_volta_trajectory_api" "$checkpoint" "$safety" "run/$1-trajectory" run/views-old
