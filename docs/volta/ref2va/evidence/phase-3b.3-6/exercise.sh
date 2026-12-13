#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for mode in bench lifecycle effects; do
  python3 locked.py "${probe[@]}" "$mode" 2>&1 | tee "logs/$mode.log"
done
python3 locked.py python3 source/scripts/profile_mem.py --ram-cap 50G --repeat 2 --warm-max-write-mb 0 --max-swap-mb 0 --max-vram-leak-mb 0 --forbid-orphans --forbid-nonzero --poll-ms 10 --json logs/memory.json -- "${probe[@]}" bench >logs/memory.log 2>&1
tail -5 logs/memory.log
