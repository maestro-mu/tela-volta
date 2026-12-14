#!/usr/bin/env bash
set -euo pipefail
source "$D/env.sh"
mkdir -p export
ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
  --ftz=false -lineinfo -Xptxas=-v micro.cu -o micro >micro.build 2>&1
ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
  --ftz=false -lineinfo -Xptxas=-v tiles.cu -o tiles >tiles.build 2>&1
for v in micro tiles k0 k8 k12 k14 k15 fp32; do
  sha256sum "$v"
  if [[ $v = k0 ]]; then log=$D/build.log; else log=$v.build; fi
  grep -E '^ptxas|bytes stack frame|^nvcc warning' "$log" >"export/$v.ptxas.log"
  cuobjdump --list-elf "$v" | tee "tmp/$v.elf"
  test "$(awk '/^ELF file/{print $NF}' "tmp/$v.elf" | sort -u)" = sm_70 || \
    { grep -q 'sm_70' "tmp/$v.elf" && ! grep -E 'sm_[0-9]+' "tmp/$v.elf" | grep -v sm_70; }
  cuobjdump --dump-sass "$v" | awk '
    /Function :/ {fn=$3; seen[fn]=1}
    /HMMA\.884/ {h[fn]++; if (!ex[fn]) ex[fn]=$0}
    / (LDL|STL)[. ]/ {loc[fn]++}
    / FFMA[ .]/ {ff[fn]++}
    END {for (f in seen) {
      print f, "HMMA.884",h[f]+0,"LDL/STL",loc[f]+0,"FFMA",ff[f]+0,ex[f]
      if (h[f]) tc++
      if (loc[f]) bad++
    } if (!tc || bad) exit 1}' | sort >"export/$v.sass.log"
  python3 "$C/source/scripts/check_spills.py" "./$v" --strict-hot --all --jobs 1 \
    --json "export/$v.spills.json" >"tmp/$v.spills"
done
