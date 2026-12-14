#!/usr/bin/env bash
# Isolate the driver's cost on the same device without allocating two model copies.
set -euo pipefail
umask 077
cat > tmp/allocation.cpp <<'CPP'
#include "core/arena.h"
#include "core/check.h"
#include "core/heap.h"

#include <chrono>
#include <cstdio>

int main() {
  using Clock = std::chrono::steady_clock;
  using Ms = std::chrono::duration<double, std::milli>;
  constexpr std::size_t bytes = 20207000320ULL;
  CUDA_CHECK(cudaSetDevice(0));
  for (const int mib : {-1,0,256,1024,4096,4096,1024,256,0,-1}) {
    std::size_t before, after, total;
    CUDA_CHECK(cudaMemGetInfo(&before, &total));
    if (before < bytes + (2ULL<<30)) return 2;
    tela::Heap heap;
    tela::Arena arena;
    const auto start = Clock::now();
    if (mib < 0) arena.resize(bytes);
    else heap.grow(bytes, std::size_t(mib)<<20);
    const auto allocated = Clock::now();
    const auto actual = mib < 0 ? arena.capacity() : heap.mapped();
    heap.release();
    arena.release();
    const auto done = Clock::now();
    CUDA_CHECK(cudaMemGetInfo(&after, &total));
    std::printf("allocator=%s chunk_mib=%d bytes=%zu allocate_ms=%.3f release_ms=%.3f before=%zu after=%zu\n",
        mib < 0 ? "Arena" : "Heap", mib, actual, Ms(allocated-start).count(), Ms(done-allocated).count(), before, after);
    if (before != after) return 1;
  }
}
CPP
(
  cd build-sm70
  args=$(sed -n 's/^CXX_.* = //p' CMakeFiles/tela_volta_dit.dir/flags.make)
  ccache g++-14 $args -c ../tmp/allocation.cpp -o allocation.o
  link=$(sed -E 's@-Wl,--dependency-file=[^ ]+.* -o tela @allocation.o -o allocation @' CMakeFiles/tela-cli.dir/link.txt)
  eval "$link"
)
python3 locked.py build-sm70/allocation
