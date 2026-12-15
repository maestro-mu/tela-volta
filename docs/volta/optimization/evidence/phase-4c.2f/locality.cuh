#pragma once
namespace experiment {
enum Layout { original, overlap, striped, sinks, compact, limited };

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
  Layout layout;
  int sparse;
  const int* order;

  __device__ int2 tile() const {
    const int q = blockIdx.x, h = blockIdx.y, n = gridDim.x, heads = gridDim.y;
    const int i = h*n+q;
    if (layout == overlap) return {order[i], h};
    if (layout == striped) return {i/heads, i%heads};
    if (layout == sinks) {
      const int tail = n-sparse, j = i-heads*tail;
      if (j < 0) return {sparse+i%tail, i/tail};
      return {j%sparse, j/sparse};
    }
    return {q,h};
  }
};
}  // namespace experiment
