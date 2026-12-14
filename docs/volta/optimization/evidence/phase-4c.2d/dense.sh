#!/usr/bin/env bash
source env.sh
for f in compat.h compat/{component.cpp,prepare.cu,leaf.cu,numeric.cuh,component.h,kernel.cuh}; do
  file=native/src/kernels/attn/$f
  cmp "$C/source/$file" "$PREV/source/$file"
  sha256sum "$C/source/$file"
done
lib=$PREV/tests70
sha256sum "$lib"/libtela_{kernels,core}.a
ccache nvcc -std=c++20 -O3 -ccbin=g++-14 -gencode arch=compute_70,code=sm_70 \
  -I"$C/source/native/src" dense.cu "$lib/libtela_kernels.a" "$lib/libtela_core.a" -ldl -o dense
sha256sum dense
cuobjdump --list-elf dense | awk '{print $NF}' | sort -u
ldd dense
