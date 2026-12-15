#!/usr/bin/env bash
# Stage 4C.2E sources in a new private directory; retain all upstream notices.
set -euo pipefail
umask 077
source "$D/env.sh"
test "$(stat -c %a .)" = 700
test "$PWD" != "$R"
(cd "$R" && sha256sum -c "$OLDPWD/base.sha256")
echo "a5e6eedbaa1f9034c9ad7e4f809d79c2143716a7ce653074f4364c64e5ca6ac9  $B/l0.cu" | sha256sum -c -
target=${1:-guard}
case "$target" in placement|attention|movement|validation|guard) ;; *) exit 2 ;; esac
cp "$R"/{connected.cu,scaled.cuh,shared.inc,fmha.h,merge.cuh,generate.cuh,runner.cuh,partition.cuh,project.cuh,owner.h,samples.inc,default_fmha.h,pv.cuh,cache_test.cu} .
for stage in placement attention movement validation guard; do
  patch --batch --fuzz=0 -p0 <"$stage.patch"
  if [[ $stage == "$target" ]]; then break; fi
done
if [[ $target == validation || $target == guard ]]; then python3 -B fixed_input.py; fi
sha256sum *.cuh *.h connected.cu shared.inc
if [[ $target == validation || $target == guard ]]; then sha256sum fixed.inc; fi
sed -n '1,/^src=/p; /^nv=(/,$p' "$R/build.sh" >compile.sh
bash compile.sh
