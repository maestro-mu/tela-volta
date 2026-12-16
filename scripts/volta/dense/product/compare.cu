#include "core/check.h"

namespace {
__global__ void compare(const unsigned short* reference, const unsigned short* packed, int rows, int heads,
                        std::size_t elements, unsigned* diff) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x) {
    const auto row = i / 128 % rows, group = i / 128 / rows;
    const auto src = ((group / heads * rows + row) * heads + group % heads) * 128 + i % 128;
    if (reference[src] != packed[i]) atomicAdd(diff, 1u);
  }
}
}

void compare_k(const void* a, const void* b, int batches, int rows, int heads, unsigned* diff, cudaStream_t stream) {
  compare<<<1024, 256, 0, stream>>>(static_cast<const unsigned short*>(a), static_cast<const unsigned short*>(b),
      rows, heads, std::size_t(batches) * rows * heads * 128, diff);
  CUDA_CHECK(cudaGetLastError());
}
