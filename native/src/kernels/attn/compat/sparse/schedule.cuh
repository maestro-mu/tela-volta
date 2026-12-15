#pragma once

namespace tela::attn::compat::sparse {
__global__ void cluster(const unsigned* bits, int n, int sparse, int* order) {
  __shared__ int code[512];
  const int q = threadIdx.x, w = (n+31)/32;
  bits += blockIdx.x*n*w;
  if (q < sparse) {
    int best = -1, group = 0;
    for (int a = 0; a < 16; ++a) {
      int common = 0;
      for (int j = 0; j < w; ++j)
        common += __popc(~(bits[q*w+j] | bits[(a*sparse/16)*w+j]));
      if (common > best) best = common, group = a;
    }
    code[q] = (512*group+511-best)*512+q;
  }
  __syncthreads();
  if (q < n) {
    int rank = 0;
    if (q < sparse)
      for (int i = 0; i < sparse; ++i) rank += code[i] < code[q];
    order[blockIdx.x*n+(q < sparse ? rank : q)] = q;
  }
}

struct Schedule {
  const int* order;
  __device__ int2 tile() const {
    return {order[blockIdx.y * gridDim.x + blockIdx.x], int(blockIdx.y)};
  }
};
}
