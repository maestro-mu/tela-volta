// Standalone Phase 4C.2A, adapted from 4C.1 experiment. No torch, model loader or pipeline.
#include "mask.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using experiment::FloatSparse;
using experiment::Half;
using experiment::Sparse;
using experiment::mask_float;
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

template<class Kernel>
void resources(const char* name, Kernel fn, size_t dynamic, const cudaDeviceProp& device) {
  cudaFuncAttributes attr{};
  int blocks;
  check(cudaFuncGetAttributes(&attr, fn));
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 128, dynamic));
  std::cerr << name << " regs=" << attr.numRegs << " static=" << attr.sharedSizeBytes
            << " dynamic=" << dynamic << " blocks_per_sm=" << blocks
            << " occupancy=" << double(blocks * 128) / device.maxThreadsPerMultiProcessor << '\n';
}

void run(const std::string& name, const std::string& probe, const std::string& variant) {
  const bool bench = probe.empty();
  const std::string path = "data/" + name + "/";
  int rows, heads;
  std::ifstream desc(path + "description");
  if (!(desc >> rows >> heads) || rows < 1 || rows > 30950 || heads < 1 || heads > 56)
    throw std::runtime_error("bad shape");
  const int n = (rows + tile - 1) / tile, padded = n * tile;
  const size_t size = size_t(padded) * heads * dim;
  std::vector<int> lengths(n, tile);
  lengths.back() = rows - (n - 1) * tile;
  std::vector<Map> maps;
  struct Job { size_t index; std::string kind; };
  std::vector<Job> jobs;
  if (bench || (probe == "dense" && variant == "A")) {
    maps.emplace_back(path, "dense", heads, lengths);
    jobs.push_back({0, "A"});
  }
  for (std::string m; desc >> m;) {
    if (!bench && probe != m) continue;
    maps.emplace_back(path, m, heads, lengths);
    for (std::string kind : {"B", "F", "C"})
      if (bench || variant == kind) jobs.push_back({maps.size() - 1, kind});
  }
  if (jobs.empty() || (!bench && jobs.size() != 1)) throw std::runtime_error("bad selection");

  size_t before, after, total;
  check(cudaMemGetInfo(&before, &total));
  Buffer<Half> input(3 * size), output(size);
  Buffer<float> result(size), lse(size_t(rows) * heads);
  Buffer<int> ids(size_t(heads) * n * n), count(heads * n), sizes(n);
  check(cudaMemGetInfo(&after, &total));
  {
    const auto qkv = read_exact<Half>(path + "qkv", 3 * size);
    for (Half x : qkv)
      if (!(std::abs(float(x)) <= 32.f)) throw std::runtime_error("nonfinite or excessive operand");
    input.upload(qkv.data());
  }
  sizes.upload(lengths.data());
  const auto scratch = ids.bytes + count.bytes + sizes.bytes;
  std::cerr << name << " before_free=" << before << " after_free=" << after
            << " requested=" << input.bytes + output.bytes + result.bytes + lse.bytes + scratch
            << " input=" << input.bytes << " fp16=" << output.bytes << " fp32=" << result.bytes
            << " lse=" << lse.bytes << " scratch=" << scratch << '\n';

  const float scale = 1.f / std::sqrt(float(dim));
  const dim3 grid(n, heads);
  Half *q = input.ptr, *k = q + size, *v = k + size;
  const compat::Kernel::DirectParams a{q, k, v, result.ptr, rows, rows, heads, scale};
  const Sparse::DirectParams b{q, k, v, output.ptr, padded, padded, heads, scale,
                               ids.ptr, count.ptr, sizes.ptr, n};
  const FloatSparse::DirectParams c{q, k, v, result.ptr, padded, padded, heads, scale,
                                    ids.ptr, count.ptr, sizes.ptr, n};
  Event start, finish;
  const int last = bench ? 10 : 0;
  for (int rep = bench ? -2 : 0; rep <= last; ++rep) {
    for (size_t i = 0; i < jobs.size(); ++i) {
      const auto& job = jobs[(i + rep + 2) % jobs.size()];
      const auto& m = maps[job.index];
      const bool dense = job.kind == "A", half = job.kind == "B", plain = job.kind == "F";
      if (!dense) {
        ids.upload(m.indices.data());
        count.upload(m.counts.data());
      }
      if (half) check(cudaMemset(output.ptr, 0xff, output.bytes));
      else check(cudaMemset(result.ptr, 0xff, result.bytes));
      if (!half && !plain) check(cudaMemset(lse.ptr, 0xff, lse.bytes));
      start.record();
      if (dense)
        dense_body<<<grid, 128, sizeof(compat::Kernel::SharedStorage)>>>(a, lse.ptr);
      else if (half)
        mask_only<<<grid, 128, sizeof(Sparse::SharedStorage)>>>(b);
      else if (plain)
        mask_float<false><<<grid, 128, sizeof(FloatSparse::SharedStorage)>>>(c, nullptr, rows);
      else
        mask_float<true><<<grid, 128, sizeof(FloatSparse::SharedStorage)>>>(c, lse.ptr, rows);
      finish.record();
      check(cudaGetLastError());
      check(cudaEventSynchronize(finish.event));
      float ms;
      check(cudaEventElapsedTime(&ms, start.event, finish.event));
      if (rep >= 0)
        std::cout << name << ',' << rows << ',' << heads << ',' << m.mode << ',' << job.kind
                  << ',' << rep << ',' << ms << ','
                  << (dense ? int64_t(n) * ((rows + 127) / 128) * heads : m.blocks)
                  << ',' << (dense ? int64_t(rows) * rows * heads : m.pairs) << '\n';
      if (rep == last && bench) {
        const std::string prefix = path + m.mode + "." + job.kind;
        if (half) output.save(prefix + ".out");
        else result.save(prefix + ".out");
        if (!half && !plain) lse.save(prefix + ".lse");
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (p.major != 7 || p.minor != 0) throw std::runtime_error("SM70 only");
  resources("A", dense_body, sizeof(compat::Kernel::SharedStorage), p);
  resources("B", mask_only, sizeof(Sparse::SharedStorage), p);
  resources("F", mask_float<false>, sizeof(FloatSparse::SharedStorage), p);
  resources("C", mask_float<true>, sizeof(FloatSparse::SharedStorage), p);
  std::cout << "case,rows,heads,mode,variant,rep,ms,blocks,valid_pairs\n";
  if (argc == 4) run(argv[1], argv[2], argv[3]);
  else if (argc == 1) {
    for (std::string name; std::cin >> name;) run(name, "", "");
  } else throw std::runtime_error("expected [case mode variant]");
  check(cudaDeviceSynchronize());
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
