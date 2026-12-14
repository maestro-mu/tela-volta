// Auxiliary conversion cost for a full-width uint16 ID interface, synthetic only.
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int count = 56*484*484;
__global__ void expand(const unsigned short* packed, int* ids) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < count) ids[i] = packed[i];
}

void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Arrays {
  unsigned short* input = nullptr;
  int* out = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  ~Arrays() {
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
    cudaFree(out);
    cudaFree(input);
  }
};
}  // namespace

int main() try {
  Arrays a;
  check(cudaMalloc(&a.input,count*2));
  check(cudaMalloc(&a.out,count*4));
  check(cudaEventCreate(&a.start));
  check(cudaEventCreate(&a.stop));
  std::vector<unsigned short> fixture(count);
  for (int i = 0; i < count; ++i) fixture[i] = i%484;
  check(cudaMemcpy(a.input,fixture.data(),count*2,cudaMemcpyHostToDevice));
  std::cout << "rep,expand_ms\n";
  for (int i = -2; i < 11; ++i) {
    check(cudaEventRecord(a.start));
    expand<<<(count+255)/256,256>>>(a.input,a.out);
    check(cudaGetLastError());
    check(cudaEventRecord(a.stop));
    check(cudaEventSynchronize(a.stop));
    float ms;
    check(cudaEventElapsedTime(&ms,a.start,a.stop));
    if (i >= 0) std::cout << i << ',' << ms << '\n';
  }
  std::vector<int> result(count);
  check(cudaMemcpy(result.data(),a.out,count*4,cudaMemcpyDeviceToHost));
  for (int i = 0; i < count; ++i)
    if (fixture[i] != result[i]) throw std::runtime_error("u16 conversion");
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
