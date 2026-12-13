#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
reject() {
  if python3 locked.py base/tela "${common[@]}" "$@"; then exit 1; fi
}
reject "${ref[@]}" "${short[@]}" -o run/before.mp4
reject --request "$f/not-a-request.safetensors" --ref "$f/reference.png" -o run/before.safetensors
