#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace tc = nvcuda::wmma;
struct Result {
  float a;
  float y[256];
};

__global__ void one_product(float p, float b, float c, Result* out) {
  __shared__ __align__(32) __half x[256], v[256];
  __shared__ __align__(32) float result[256];
  for (int i = threadIdx.x; i < 256; i += 32) {
    x[i] = __float2half_rn(i % 16 == 0 ? p : 0.f);
    v[i] = __float2half_rn(i < 16 ? b : 0.f);
  }
  __syncwarp();
  tc::fragment<tc::matrix_a, 16, 16, 16, __half, tc::row_major> a;
  tc::fragment<tc::matrix_b, 16, 16, 16, __half, tc::row_major> w;
  tc::fragment<tc::accumulator, 16, 16, 16, float> y;
  tc::load_matrix_sync(a, x, 16);
  tc::load_matrix_sync(w, v, 16);
  tc::fill_fragment(y, c);
  tc::mma_sync(y, a, w, y);
  tc::store_matrix_sync(result, y, 16, tc::mem_row_major);
  __syncwarp();
  if (!threadIdx.x) out->a = __half2float(x[0]);
  for (int i = threadIdx.x; i < 256; i += 32) out->y[i] = result[i];
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Device {
  Result* ptr = nullptr;
  Device() { check(cudaMalloc(&ptr, sizeof(Result))); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
};

int main() try {
  Device out;
  std::cout << "name,k,p,b,c,cast,hmma,restored\n" << std::setprecision(17);
  auto run = [&](const char* name, int k, float p, float b, float c) {
    one_product<<<1,32>>>(std::ldexp(p,k), b, c, out.ptr);
    check(cudaGetLastError());
    Result r;
    check(cudaMemcpy(&r, out.ptr, sizeof(r), cudaMemcpyDeviceToHost));
    for (float v : r.y) if (!std::isfinite(v) || v != r.y[0]) throw std::runtime_error("inconsistent tile");
    std::cout << name << ',' << k << ',' << p << ',' << b << ',' << c << ','
              << r.a << ',' << r.y[0] << ',' << std::ldexp(r.y[0],-k) << '\n';
  };
  for (int k : {0,8,12,14,15}) {
    const float tie = std::ldexp(1.f,-25-k);
    run("below", k, std::nextafter(tie,0.f), 1, 0);
    run("tie", k, tie, 1, 0);
    run("above", k, std::nextafter(tie,1.f), 1, 0);
    run("exact", k, std::exp(-256./std::sqrt(128.)), 1, 0);
    run("summary", k, 64*std::exp(-256./std::sqrt(128.)), 1, 0);
    run("max", k, 1, 65504, 0);
  }
  run("normal", 0, 0x1p-14f, 1, 0);
  run("two_subnormal", 0, 0x1p-24f, 0x1p-24f, 0);
  for (float sign : {-1.f,1.f}) {
    for (float c : {0.f,0.25f,0.5f,1.f,2.f,1024.f}) run("accumulate", 0, sign*0x1p-24f, 1, c);
    run("round", 0, sign*0x1.8p-23f, 1, 1);
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
