// Independent SM70 microbenchmark. Build against the Phase 4A source revision.
#include "kernels/attn/compat/prepare.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>

// The standalone executable only needs error propagation, not Tela's host OOM reporter.
void tela::check(cudaError_t error, const char* expr, const char* file, int line) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s:%d %s: %s\n", file, line, expr, cudaGetErrorString(error));
    throw std::runtime_error("CUDA call failed");
  }
}

namespace tela::attn::compat {
namespace bench {

constexpr int heads = 56, channels = 128, tile_rows = 128;

__global__ void partial_max(Execution e, float* partial) {
  __shared__ float shared[4];
  int h = blockIdx.y, begin = int(blockIdx.x) * tile_rows;
  float peak = 0.f;
  for (int row = begin; row < min(begin + tile_rows, e.keys); ++row) {
    auto i = (size_t(row) * heads + h) * channels + threadIdx.x;
    peak = fmaxf(peak, fabsf(e.memory.v[i]));
  }
  peak = kernels::block_reduce_max<128>(peak, shared);
  if (threadIdx.x == 0) partial[h * gridDim.x + blockIdx.x] = peak;
}

template<bool diagnostics>
__global__ void finish_max(Execution e, const float* partial, int tiles) {
  __shared__ float shared[4];
  int h = blockIdx.x;
  float peak = 0.f;
  for (int i = threadIdx.x; i < tiles; i += blockDim.x)
    peak = fmaxf(peak, partial[h * tiles + i]);
  peak = kernels::block_reduce_max<128>(peak, shared);
  if (threadIdx.x == 0) {
    int shift = exponent(peak);
    e.memory.ve[h] = shift;
    if constexpr (diagnostics) e.memory.v_peak[h] = peak;
    if (shift) atomicOr(scale_summary(e) + 1, 1u);
  }
}

template<bool diagnostics>
__global__ void convert_tile(Execution e) {
  __shared__ double errors[4];
  int h = blockIdx.y, shift = e.memory.ve[h], begin = int(blockIdx.x) * tile_rows;
  double loss = 0;
  for (int row = begin; row < min(begin + tile_rows, e.keys); ++row) {
    auto i = (size_t(row) * heads + h) * channels + threadIdx.x;
    float value = e.memory.v[i];
    auto half = narrow<diagnostics>(value, shift, e);
    e.memory.half_v[i] = half;
    if constexpr (diagnostics)
      loss = fmax(loss, fabs(double(value) - ldexp(double(__half2float(half)), shift)));
  }
  if constexpr (diagnostics)
    if (kernels::block_reduce_max<128>(loss, errors) > .001) quality(e, precision_loss);
}

__global__ void fill(float* v, size_t count, bool invalid) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    int h = (i / channels) % heads;
    float x = float(int((i * 73) % 2053) - 1026) / 1027.f;
    v[i] = ldexpf(x, h % 3 == 0 ? 12 : h % 3 == 1 ? -20 : 0);
    if (invalid && i == 1) v[i] = CUDART_NAN_F;
    if (invalid && i == 257) v[i] = CUDART_INF_F;
  }
}

__global__ void compare(const __half* a, const __half* b, size_t count, unsigned* differences) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    if (__half_as_ushort(a[i]) != __half_as_ushort(b[i])) atomicAdd(differences, 1u);
}

struct Storage {
  std::vector<void*> pointers;
  template<class T> T* get(size_t n) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    pointers.push_back(p);
    return p;
  }
  ~Storage() { for (auto p : pointers) cudaFree(p); }
};

template<class T> std::vector<T> read(const T* p, size_t n) {
  std::vector<T> result(n);
  CUDA_CHECK(cudaMemcpy(result.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return result;
}

template<bool diagnostics>
void run(int rows, NumericPolicy policy, bool invalid) {
  Storage storage;
  const size_t count = size_t(rows) * heads * channels;
  int tiles = (rows + tile_rows - 1) / tile_rows;
  auto v = storage.get<float>(count);
  fill<<<256, 256>>>(v, count, invalid);
  Execution e[2]{};
  for (auto& x : e) {
    x.keys = rows;
    x.shape.batches = 1;
    x.shape.heads = x.shape.kv_heads = heads;
    x.memory.v = v;
    x.memory.half_v = storage.get<__half>(count);
    x.memory.ve = storage.get<int>(heads);
    x.memory.v_peak = storage.get<float>(heads);
    x.memory.scaled = storage.get<unsigned>(heads * 2 + 2);
    x.admission = storage.get<unsigned>(1);
    x.warnings = storage.get<unsigned>(1);
    x.policy = policy;
  }
  auto partial = storage.get<float>(heads * tiles);
  cudaEvent_t start, end;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&end));
  for (int rep = -2; rep < (diagnostics ? 1 : 11); ++rep) {
    float ms[2]{};
    for (int pos = 0; pos < 2; ++pos) {
      int which = ((rep + 2) % 2) ^ pos;
      CUDA_CHECK(cudaEventRecord(start));
      if (which == 0) quantize_values<diagnostics><<<heads, 128>>>(e[0]);
      else {
        partial_max<<<dim3(tiles, heads), 128>>>(e[1], partial);
        finish_max<diagnostics><<<heads, 128>>>(e[1], partial, tiles);
        convert_tile<diagnostics><<<dim3(tiles, heads), 128>>>(e[1]);
      }
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(end));
      CUDA_CHECK(cudaEventSynchronize(end));
      CUDA_CHECK(cudaEventElapsedTime(&ms[which], start, end));
    }
    if (!diagnostics && rep >= 0) std::printf("timing,%d,%d,%.6f,%.6f\n", rows, rep, ms[0], ms[1]);
  }
  auto diff = storage.get<unsigned>(1);
  compare<<<256, 256>>>(e[0].memory.half_v, e[1].memory.half_v, count, diff);
  bool same = read(diff, 1)[0] == 0 && read(e[0].memory.ve, heads) == read(e[1].memory.ve, heads)
      && read(e[0].memory.v_peak, heads) == read(e[1].memory.v_peak, heads)
      && read(e[0].memory.scaled, 2 * heads + 2) == read(e[1].memory.scaled, 2 * heads + 2)
      && read(e[0].admission, 1) == read(e[1].admission, 1) && read(e[0].warnings, 1) == read(e[1].warnings, 1);
  std::printf("parity,%d,%d,%d,%d,%u,%u\n", rows, int(policy), invalid, same,
              read(e[0].admission, 1)[0], read(e[0].warnings, 1)[0]);
  if (!same) throw std::runtime_error("V conversion parity failed");
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(end));
}
}
}

int main() {
  using namespace tela::attn::compat;
  for (int rows : {734, 30950}) {
    bench::run<false>(rows, NumericPolicy::normal, false);
    bench::run<true>(rows, NumericPolicy::diagnostic, false);
    bench::run<true>(rows, NumericPolicy::strict, true);
  }
}
