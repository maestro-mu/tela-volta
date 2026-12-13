#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for label in res1 res2; do
  test ! -e run/"$label".mp4
  python3 locked.py env OBSERVE=short TRACE_DIR=run/"$label" observed/tela "${res[@]}" "${ref[@]}" "${short[@]}" -o run/"$label".mp4 > logs/"$label".log 2>&1
  tail -5 logs/"$label".log
done
cmp run/res{1,2}.mp4
diff -qr run/res{1,2}
python3 locked.py "$b/tela" "${res[@]}" "${ref[@]}" "${short[@]}" -o run/short.mp4 >logs/short-cli.log 2>&1
cmp run/{res1,short}.mp4
python3 locked.py env OBSERVE=short TRACE_DIR=run/lcm observed/tela "${common[@]}" "${ref[@]}" "${short[@]}" -o run/lcm.mp4 >logs/lcm.log 2>&1
cmp run/lcm.mp4 "$prior/final-cli.mp4"
diff -qr run/lcm "$prior/short-cli"
sha256sum run/{short,res1,res2,lcm}.mp4 "$prior/final-cli.mp4"
