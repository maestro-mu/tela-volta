// Isolated PV control. Identical queries and channels within a 16x16 WMMA tile.
// No model input, QK or routing. This is not an attention performance estimate.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace tc = nvcuda::wmma;
struct Example { float z[192], v[192], shift; };
struct Answer { float y, lse; int extra; };

template<bool maximum = false>
__device__ float reduce(float x) {
#pragma unroll
  for (int n = 16; n > 0; n >>= 1) {
    float b = __shfl_xor_sync(0xffffffff, x, n);
    x = maximum ? fmaxf(x, b) : x + b;
  }
  return x;
}

__device__ float dot(const __half* a, const __half* b, float* tmp) {
  tc::fragment<tc::accumulator,16,16,16,float> c;
  tc::fill_fragment(c, 0.f);
#pragma unroll
  for (int i = 0; i < 64; i += 16) {
    tc::fragment<tc::matrix_a,16,16,16,__half,tc::row_major> p;
    tc::fragment<tc::matrix_b,16,16,16,__half,tc::col_major> v;
    tc::load_matrix_sync(p, a+i, 64);
    tc::load_matrix_sync(v, b+i, 64);
    tc::mma_sync(c, p, v, c);
  }
  tc::store_matrix_sync(tmp, c, 16, tc::mem_row_major);
  __syncwarp();
  const float out = tmp[0];
  __syncwarp();
  return out;
}

enum Method { global15, local0, local15, two_tc, flagged_tc, simt_r, flagged_fp32 };
template<Method method>
__global__ void partial(const Example* inputs, Answer* outputs) {
  __shared__ __align__(32) __half p[1024], v[1024];
  __shared__ __align__(32) float tmp[256];
  const auto& x = inputs[blockIdx.x];
  const int lane = threadIdx.x;
  constexpr bool local = method == local0 || method == local15;
  constexpr float scale = method == local0 ? 1.f : 32768.f;
  float m[3];
  for (int j = 0; j < 3; ++j) {
    const int i = j*64+lane;
    m[j] = reduce<true>(fmaxf(x.z[i], x.z[i+32]));
  }
  const float top = fmaxf(m[0], fmaxf(m[1],m[2]));
  float total = 0, den = 0;
  int count = 0;
  for (int j = 0; j < 3; ++j) {
    const float peak = local ? m[j] : top;
    const float weight = local ? expf(peak-top) : 1.f;
    float sum = 0, rv = 0, bound = 0, peak_r = 0, full = 0;
    float diff[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int k = lane + i*32, id = j*64+k;
      float a = expf(x.z[id]-peak), b = x.v[id];
      __half q = __float2half_rn(a*scale);
      sum += a;
      diff[i] = a-__half2float(q)/scale;
      peak_r = fmaxf(peak_r, fabsf(diff[i]));
      bound += fabsf(diff[i]*b);
      rv = fmaf(diff[i], b, rv);
      full = fmaf(a, b, full);
#pragma unroll
      for (int row = 0; row < 16; ++row) {
        p[row*64+k] = q;
        v[row*64+k] = __float2half_rn(b);
      }
    }
    den = fmaf(weight, reduce(sum), den);
    __syncwarp();
    float y = dot(p, v, tmp)/scale;
    __syncwarp();
    if constexpr (method >= two_tc) {
      const bool hit = method == two_tc || method == simt_r || reduce(bound) > .001f*fabsf(y);
      if (hit) {
        ++count;
        if constexpr (method == simt_r) y += reduce(rv);
        else if constexpr (method == flagged_fp32) y = reduce(full);
        else {
          int power;
          float max_r = reduce<true>(peak_r);
          float frac = frexpf(max_r, &power);
          int shift = max_r ? 15-power+int(frac == .5f) : 0;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            __half r = __float2half_rn(ldexpf(diff[i], shift));
#pragma unroll
            for (int row = 0; row < 16; ++row) p[row*64+lane+32*i] = r;
          }
          __syncwarp();
          y += ldexpf(dot(p, v, tmp), -shift);
          __syncwarp();
        }
      }
    }
    total = fmaf(weight, y, total);
  }
  if (!lane) outputs[blockIdx.x] = {ldexpf(total/den,int(x.shift)),top+logf(den),count};
}

void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Trial {
  Example* x = nullptr;
  Answer* y = nullptr;
  cudaEvent_t a = nullptr, b = nullptr;
  bool single;
  explicit Trial(bool quick) : single(quick) {}
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial() { cudaEventDestroy(a); cudaEventDestroy(b); cudaFree(x); cudaFree(y); }

  template<Method m>
  void run(const char* name, int n) {
    cudaFuncAttributes info{};
    int blocks = 0;
    check(cudaFuncGetAttributes(&info, partial<m>));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, partial<m>, 32, 0));
    for (int i = single ? 10 : -2; i < 11; ++i) {
      check(cudaEventRecord(a));
      for (int k = 0; k < (single ? 1 : 100); ++k) partial<m><<<n,32>>>(x,y);
      check(cudaGetLastError());
      check(cudaEventRecord(b));
      check(cudaEventSynchronize(b));
      float ms;
      check(cudaEventElapsedTime(&ms,a,b));
      if (i >= 0 && !single) std::cerr << name << ',' << n << ',' << i << ',' << ms*10 << ','
                           << info.numRegs << ',' << info.sharedSizeBytes << ',' << blocks << '\n';
    }
    std::vector<Answer> host(n);
    check(cudaMemcpy(host.data(),y,n*sizeof(Answer),cudaMemcpyDeviceToHost));
    int id = 0;
    for (auto v : host) std::cout << name << ',' << id++ << ',' << v.y << ',' << v.lse << ',' << v.extra << '\n';
  }
};

int main(int argc, char**) try {
  std::ifstream f("examples.bin", std::ios::binary | std::ios::ate);
  const auto bytes = f.tellg();
  if (bytes <= 0 || bytes > 10000*sizeof(Example) || bytes%sizeof(Example)) throw std::runtime_error("size");
  const int n = bytes/sizeof(Example);
  std::vector<Example> host(n);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(host.data()),bytes)) throw std::runtime_error("file");
  Trial t(argc == 2);
  check(cudaMalloc(&t.x,bytes));
  check(cudaMalloc(&t.y,n*sizeof(Answer)));
  check(cudaEventCreate(&t.a));
  check(cudaEventCreate(&t.b));
  check(cudaMemcpy(t.x,host.data(),bytes,cudaMemcpyHostToDevice));
  const int examples = t.single ? std::min(6,n) : n;
  std::cout << std::setprecision(10) << "method,id,y,ln,extra\n";
  std::cerr << "method,examples,rep,us,regs,smem,blocks_per_sm\n";
  t.run<global15>("global15",examples);
  t.run<local0>("local0",examples);
  t.run<local15>("local15",examples);
  t.run<two_tc>("two_tc",examples);
  t.run<flagged_tc>("flagged_tc",examples);
  t.run<simt_r>("simt_r",examples);
  t.run<flagged_fp32>("flagged_fp32",examples);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
