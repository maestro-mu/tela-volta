#pragma once
#include "core/check.h"
#include <cstdio>

namespace tela::attn::compat {
template<class Func>
void report(const char* variant, const char* kernel, Func func, std::size_t bytes) {
  cudaFuncAttributes a{};
  CUDA_CHECK(cudaFuncGetAttributes(&a, func));
  int blocks = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, func, 128, bytes));
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  std::printf("%s,%s,%d,%zu,%zu,%zu,%d,%d,%d,%zu,%d,%d,%d\n",
      variant, kernel, a.numRegs, a.sharedSizeBytes, bytes, a.localSizeBytes,
      a.preferredShmemCarveout, blocks, p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor,
      p.maxBlocksPerMultiProcessor, p.maxThreadsPerMultiProcessor, p.multiProcessorCount);
}
}
