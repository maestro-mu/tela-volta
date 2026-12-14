// Standalone Phase 4C.1 experiment. No torch, model loader or pipeline.
#include "kernels/attn/compat/kernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Half = cutlass::half_t;
using Sparse = cutlass::gemm::kernel::H3FMHA<Half, cutlass::arch::Sm70, true, 64, 64, 128>::FMHAKernel;
namespace compat = tela::attn::compat;
constexpr int tile = 64, dim = 128;

void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T>
struct Buffer {
  T* ptr = nullptr;
  size_t bytes;
  explicit Buffer(size_t count) : bytes(count * sizeof(T)) { check(cudaMalloc(&ptr, bytes)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(ptr); }
  void upload(const T* src) const { check(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice)); }
  void save(const std::string& path) const {
    std::vector<T> data(bytes / sizeof(T));
    check(cudaMemcpy(data.data(), ptr, bytes, cudaMemcpyDeviceToHost));
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(data.data()), bytes);
    file.close();
  }
};

struct Event {
  cudaEvent_t event;
  Event() { check(cudaEventCreate(&event)); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() { cudaEventDestroy(event); }
  void record() const { check(cudaEventRecord(event)); }
};

__global__ __launch_bounds__(128, 1) void mask_only(Sparse::DirectParams p) {
  extern __shared__ __align__(16) unsigned char storage[];
  Sparse{}.operator()<true>(p, *reinterpret_cast<Sparse::SharedStorage*>(storage));
}

__global__ __launch_bounds__(128, 1) void dense_body(compat::Kernel::DirectParams p, float* lse) {
  extern __shared__ __align__(16) unsigned char storage[];
  compat::full_attention(p, lse, *reinterpret_cast<compat::Kernel::SharedStorage*>(storage));
}

template<class T>
std::vector<T> read_exact(const std::string& path, size_t count) {
  std::vector<T> data(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)) || in.peek() != EOF)
    throw std::runtime_error("bad fixture size " + path);
  return data;
}

struct Map {
  std::string mode;
  std::vector<int> counts, indices;
  int64_t pairs = 0, blocks = 0;

  Map(const std::string& path, std::string name, int heads, const std::vector<int>& sizes)
      : mode(name) {
    if (mode == "dense") return;
    const int n = int(sizes.size());
    const auto mask = read_exact<uint8_t>(path + mode, size_t(heads) * n * n);
    counts.resize(heads * n);
    indices.resize(mask.size(), -1);
    for (int row = 0; row < heads * n; ++row) {
      const size_t offset = size_t(row) * n;
      for (int key = 0; key < n; ++key) {
        if (mask[offset + key] > 1) throw std::runtime_error("invalid mask");
        if (mask[offset + key]) {
          indices[offset + counts[row]++] = key;
          pairs += sizes[row % n] * sizes[key];
          ++blocks;
        }
      }
      if (!counts[row]) throw std::runtime_error("empty mask");
      int next = 0;
      for (int key = 0; key < n; ++key) {
        const bool found = next < counts[row] && indices[offset + next] == key;
        if (found != bool(mask[offset + key])) throw std::runtime_error("packed ID mismatch");
        next += found;
      }
      if (next != counts[row]) throw std::runtime_error("bad count or duplicate ID");
    }
  }
};

void run(const std::string& name, const std::string& probe) {
  const std::string path = "data/" + name + "/";
  int rows, heads;
  std::ifstream desc(path + "description");
  if (!(desc >> rows >> heads) || rows < 1 || rows > 30950 || heads < 1 || heads > 56)
    throw std::runtime_error("bad shape");
  const int n = (rows + tile - 1) / tile, padded = n * tile;
  const size_t size = size_t(padded) * heads * dim, live = size_t(rows) * heads * dim;
  std::vector<int> lengths(n, tile);
  lengths.back() = rows - (n - 1) * tile;
  std::vector<Map> maps;
  if (probe.empty() || probe == "dense") maps.emplace_back(path, "dense", heads, lengths);
  for (std::string m; desc >> m;)
    if (probe.empty() || probe == m) maps.emplace_back(path, m, heads, lengths);
  if (maps.empty()) throw std::runtime_error("unknown mask");

  size_t before, after, total;
  check(cudaMemGetInfo(&before, &total));
  Buffer<Half> input(3 * size), output(size);
  Buffer<float> dense(live), lse(size_t(rows) * heads);
  Buffer<int> ids(size_t(heads) * n * n), count(heads * n), sizes(n);
  check(cudaMemGetInfo(&after, &total));
  input.upload(read_exact<Half>(path + "qkv", 3 * size).data());
  sizes.upload(lengths.data());
  const auto scratch = ids.bytes + count.bytes + sizes.bytes;
  std::cerr << name << " before_free=" << before << " after_free=" << after
            << " requested=" << input.bytes + output.bytes + dense.bytes + lse.bytes + scratch
            << " sparse_workspace=" << scratch << " dense_smem=" << sizeof(compat::Kernel::SharedStorage)
            << " sparse_smem=" << sizeof(Sparse::SharedStorage) << "\n";

  const float scale = 1.f / std::sqrt(float(dim));
  const dim3 grid(n, heads);
  Half *q = input.ptr, *k = q + size, *v = k + size;
  const compat::Kernel::DirectParams a{q, k, v, dense.ptr, rows, rows, heads, scale};
  const Sparse::DirectParams b{q, k, v, output.ptr, padded, padded, heads, scale,
                               ids.ptr, count.ptr, sizes.ptr, n};
  Event start, finish;
  const int last = probe.empty() ? 10 : 0;
  for (int rep = probe.empty() ? -2 : 0; rep <= last; ++rep) {
    // Rotate order across rounds. H2D, output init and download are outside events.
    for (size_t i = 0; i < maps.size(); ++i) {
      const Map& m = maps[(i + rep + 2) % maps.size()];
      const bool is_dense = m.mode == "dense";
      if (!is_dense) {
        ids.upload(m.indices.data());
        count.upload(m.counts.data());
        check(cudaMemset(output.ptr, 0, output.bytes));
      }
      start.record();
      if (is_dense)
        dense_body<<<grid, 128, sizeof(compat::Kernel::SharedStorage)>>>(a, lse.ptr);
      else
        mask_only<<<grid, 128, sizeof(Sparse::SharedStorage)>>>(b);
      finish.record();
      check(cudaGetLastError());
      check(cudaEventSynchronize(finish.event));
      float ms;
      check(cudaEventElapsedTime(&ms, start.event, finish.event));
      if (rep >= 0)
        std::cout << name << ',' << rows << ',' << heads << ',' << m.mode << ',' << rep << ','
                  << ms << ',' << (is_dense ? int64_t(n) * ((rows + 127) / 128) * heads : m.blocks)
                  << ',' << (is_dense ? int64_t(rows) * rows * heads : m.pairs) << '\n';
      if (rep == last && probe.empty()) {
        if (is_dense) {
          dense.save(path + "dense.out");
          lse.save(path + "dense.lse");
        } else {
          output.save(path + m.mode + ".out");
        }
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (p.major != 7 || p.minor != 0) throw std::runtime_error("SM70 only");
  std::cout << "case,rows,heads,mode,rep,ms,blocks,valid_pairs\n";
  if (argc == 3) run(argv[1], argv[2]);
  else if (argc == 1) {
    for (std::string name; std::cin >> name;) run(name, "");
  } else throw std::runtime_error("expected [case mode]");
  check(cudaDeviceSynchronize());
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
