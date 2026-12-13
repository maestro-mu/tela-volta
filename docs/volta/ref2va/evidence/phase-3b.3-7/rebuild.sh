#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p prior
cp "$b"/{tela,libtela.so} prior/
sha256sum prior/* observed/tela observed-api/libtela.so >logs/initial-binaries.log
cmake --build "$b" --parallel 4 --target tela-cli tela test_volta_ref2va_api test_volta_ref2va_request > logs/rebuild.log 2>&1
api=("$b/test_volta_ref2va_api" "$checkpoint" "$models" "$f/reference.png" "$f/prompt.txt" "$knots")
if python3 locked.py env LD_LIBRARY_PATH="$PWD/prior" "${api[@]}" short run/bad-peak.mp4 >logs/peak-before.log 2>&1; then exit 1; fi
grep 'reported peak below resident' logs/peak-before.log
python3 locked.py "${api[@]}" short run/final-api.mp4 >logs/final-api.log 2>&1
python3 locked.py "$b/tela" "${common[@]}" "${ref[@]}" "${short[@]}" -o run/final-cli.mp4 >logs/final-cli.log 2>&1
for name in api cli; do
  cmp "run/final-$name.mp4" ../tela-phase3b3-6/run/D.mp4
  mv "run/short-$name.mp4" "prior/short-$name.mp4"
  mv "run/short-$name" "prior/short-$name"
  mv "logs/short-$name.log" "prior/short-$name.log"
done
mv logs/short.log prior/
python3 "$e/observe.py" >logs/observe.log 2>&1
bash "$e/short.sh" > logs/short.log
sha256sum "$b"/{tela,libtela.so,test_volta_ref2va_api,test_volta_ref2va_request} base/* run/final-{cli,api}.mp4 >logs/identity.log
cmp "$b"/test_volta_ref2va_request base/test_volta_ref2va_request
for path in base "$b"; do
  nm -D --defined-only "$path/libtela.so" | awk '{print $3}' | sort >"logs/$path.exports"
done
cmp logs/{base,build-sm70}.exports
test "$(wc -l <logs/build-sm70.exports)" -eq 21
cat logs/build-sm70.exports >> logs/identity.log
