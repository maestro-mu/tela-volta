#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
sha256sum -c logs/b4.sha256
python3 "$here/boundary.py" --short >logs/check-short.json
for label in lcm-full res toy; do
  echo "start $label $(date -Is)"
  test ! -e "logs/$label-profile.log"
  bash "$here/full.sh" "$label" >"logs/$label-profile.log" 2>&1 || { tail -15 "logs/$label-profile.log"; exit 1; }
  tail -5 "logs/$label-profile.log"
done
for label in lcm-full res toy; do
  echo "observe $label $(date -Is)"
  test ! -e "logs/observed-$label.log"
  bash "$here/full.sh" "$label" observe >"logs/observed-$label.log" 2>&1 || { tail -15 "logs/observed-$label.log"; exit 1; }
  tail -3 "logs/observed-$label.log"
done
python3 "$here/boundary.py" >logs/boundary.json
echo "finish $(date -Is)"
