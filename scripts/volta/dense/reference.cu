#include "reference.h"
#include "core/check.h"

namespace {
__global__ void gather(Operand a, double* out, int heads, int group, int rows, bool value, bool raw) {
  const auto row = blockIdx.x;
  const auto source = (group / heads * rows + row) * heads + group % heads;
  const auto at = source * 128 + threadIdx.x;
  out[row * 128 + threadIdx.x] = raw ? double(a.raw[at]) :
      ldexp(double(__half2float(a.half[at])), a.exponents[value ? group : source]);
}

template<bool maximum>
__device__ double reduce(double x, double* shared) {
  const int t = threadIdx.x;
  shared[t] = x;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (t < step) shared[t] = maximum ? fmax(shared[t], shared[t + step]) : shared[t] + shared[t + step];
    __syncthreads();
  }
  const double result = shared[0];
  __syncthreads();
  return result;
}

__global__ void normalize(double* p, double* lse, int n) {
  __shared__ double shared[256];
  p += blockIdx.x * n;
  double m = -INFINITY;
  for (int i = threadIdx.x; i < n; i += 256) m = fmax(m, p[i]);
  m = reduce<true>(m, shared);
  double sum = 0;
  for (int i = threadIdx.x; i < n; i += 256) {
    p[i] = exp(p[i] - m);
    sum += p[i];
  }
  sum = reduce<false>(sum, shared);
  if (threadIdx.x == 0) lse[blockIdx.x] = m + log(sum);
  for (int i = threadIdx.x; i < n; i += 256) p[i] /= sum;
}
}

void dense_reference(cublasHandle_t handle, cudaStream_t stream, Operand q, Operand k, Operand v,
                     Reference r, int n, int heads, int group, bool raw) {
  gather<<<n, 128, 0, stream>>>(q, r.q, heads, group, n, false, raw);
  CUDA_CHECK(cudaGetLastError());
  gather<<<n, 128, 0, stream>>>(k, r.k, heads, group, n, false, raw);
  CUDA_CHECK(cudaGetLastError());
  gather<<<n, 128, 0, stream>>>(v, r.v, heads, group, n, true, raw);
  CUDA_CHECK(cudaGetLastError());
  const double scale = 1. / std::sqrt(128.), zero = 0., one = 1.;
  for (int first = 0; first < n; first += chunk) {
    const int size = std::min(chunk, n - first);
    TELA_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, size, 128, &scale,
                           r.k, 128, r.q + first * 128, 128, &zero, r.score, n) == CUBLAS_STATUS_SUCCESS, "qk");
    normalize<<<size, 256, 0, stream>>>(r.score, r.lse + first, n);
    CUDA_CHECK(cudaGetLastError());
    TELA_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 128, size, n, &one,
                           r.v, 128, r.score, n, &zero, r.out + first * 128, 128) == CUBLAS_STATUS_SUCCESS, "pv");
  }
}
