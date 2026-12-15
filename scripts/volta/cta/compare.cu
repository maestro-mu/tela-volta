#include "core/check.h"

// Compare actual bytes, including signed zeros, NaN payloads and -infinity.
// This kernel never executes inside a timing interval.
namespace {
__global__ void compare(const unsigned* reference, const unsigned* sample, std::size_t words, unsigned* mismatches) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
    if (reference[i] != sample[i]) atomicAdd(mismatches, 1u);
}
}

void compare_words(const void* reference, const void* sample, std::size_t bytes, unsigned* result, cudaStream_t stream) {
  TELA_CHECK(bytes % 4 == 0 && bytes / 4 < UINT32_MAX, "invalid comparison size");
  compare<<<1024, 256, 0, stream>>>(static_cast<const unsigned*>(reference),
      static_cast<const unsigned*>(sample), bytes / 4, result);
  CUDA_CHECK(cudaGetLastError());
}
