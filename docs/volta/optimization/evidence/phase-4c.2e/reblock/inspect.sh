#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
for v in rb cache_test; do
  sha256sum "$v"
  log=rb.build
  if [[ $v == cache_test ]]; then log=test.build; fi
  grep -hE '^ptxas|bytes stack frame|^nvcc warning' "$log" cache.build >"export/$v.ptxas.log"
  cuobjdump --list-elf "$v" | tee "tmp/$v.elf"
  grep -q 'sm_70' "tmp/$v.elf"
  if grep -E 'sm_[0-9]+' "tmp/$v.elf" | grep -v sm_70; then exit 2; fi
  cuobjdump --dump-sass "$v" | awk -v variant="$v" '
    /Function :/ {fn=$3; seen[fn]=1}
    /HMMA\.884/ {h[fn]++}
    / (LDL|STL)[. ]/ {loc[fn]++}
    / (FFMA|FADD|FMUL)[ .]/ {ff[fn]++}
    / (DFMA|DADD|DMUL)[ .]/ {df[fn]++}
    END {for (f in seen) {
      print f, "HMMA.884",h[f]+0,"LDL/STL",loc[f]+0,"FP32",ff[f]+0,"FP64",df[f]+0
      if (h[f]) tc++
      if (loc[f]) bad++
    } if ((!tc && variant=="rb") || bad) exit 1}' | sort >"export/$v.sass.log"
  python3 source/scripts/check_spills.py "./$v" --strict-hot --all --jobs 1 \
    --json "export/$v.spills.json" >"tmp/$v.spills"
done
