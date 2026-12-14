// Standalone Phase 4C.2B, adapted from 4C.2A experiment. No torch, model loader or pipeline.
#include "mask.cuh"
#include "summary.cuh"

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
using experiment::add_summary;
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
  std::vector<unsigned> skip;
  int64_t summary_pairs = 0, active = 0;
  int64_t pairs = 0, blocks = 0;

  Map(const std::string& path, std::string name, int heads, const std::vector<int>& sizes)
      : mode(name) {
    if (mode == "dense") return;
    const int n = int(sizes.size());
    const auto mask = read_exact<uint8_t>(path + mode, size_t(heads) * n * n);
    const int words = (n + 31) / 32;
    skip = read_exact<unsigned>(path + mode + ".bits", heads * n * words);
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
      if (counts[row] < n) {
        active += (sizes[row % n] + 15) / 16;
        summary_pairs += sizes[row % n] * (n - counts[row]);
      }
      int next = 0;
      for (int key = 0; key < 32 * words; ++key) {
        const bool omitted = (skip[row * words + key / 32] >> (key % 32)) & 1u;
        if (omitted != (key < n && !mask[offset + key])) throw std::runtime_error("bad complement");
        if (key >= n) continue;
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

float elapsed(const Event& a, const Event& b) {
  float ms;
  check(cudaEventElapsedTime(&ms, a.event, b.event));
  return ms;
}

void run(const std::string& name, const std::string& probe, const std::string& variant) {
  const bool bench = probe.empty();
  const std::string path = "data/" + name + "/";
  int rows, heads;
  std::ifstream desc(path + "description");
  if (!(desc >> rows >> heads) || rows < 1 || rows > 30950 || heads < 1 || heads > 56)
    throw std::runtime_error("bad shape");
  const int n = (rows + tile - 1) / tile, padded = n * tile, width = ((n + 15) / 16) * 16;
  if (width > experiment::max_width) throw std::runtime_error("summary too wide");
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
    for (std::string kind : {"M", "S"})
      if (bench || variant == kind) jobs.push_back({maps.size() - 1, kind});
  }
  if (jobs.empty() || (!bench && jobs.size() != 1)) throw std::runtime_error("bad selection");

  size_t before, after, total;
  check(cudaMemGetInfo(&before, &total));
  Buffer<Half> input(3 * size), kv(2 * heads * width * dim);
  Buffer<float> result(size), lse(size_t(rows) * heads), bias(heads * width);
  Buffer<int> ids(size_t(heads) * n * n), count(heads * n), sizes(n);
  Buffer<unsigned> bits(heads * n * ((n + 31) / 32));
  check(cudaMemGetInfo(&after, &total));
  Event start, middle, finish;
  auto upload = [&](const auto& buffer, const auto* data) {
    start.record();
    buffer.upload(data);
    finish.record();
    check(cudaEventSynchronize(finish.event));
    return elapsed(start, finish);
  };
  const auto copy_half = [&](const char* file, const Buffer<Half>& buf) {
    const auto data = read_exact<Half>(path + file, buf.bytes / sizeof(Half));
    for (Half x : data)
      if (!(std::abs(float(x)) <= 32.f)) throw std::runtime_error("nonfinite or excessive operand");
    return upload(buf, data.data());
  };
  const float qkv_ms = copy_half("qkv", input);
  const float sizes_ms = upload(sizes, lengths.data());
  const auto host_bias = read_exact<float>(path + "bias", heads * width);
  for (float x : host_bias)
    if (!std::isfinite(x)) throw std::runtime_error("bad bias");
  const float summary_ms = copy_half("kv", kv) + upload(bias, host_bias.data());
  const auto scratch = ids.bytes + count.bytes + sizes.bytes;
  const auto extra = kv.bytes + bias.bytes + bits.bytes;
  std::cerr << name << " before_free=" << before << " after_free=" << after
            << " requested=" << input.bytes + result.bytes + lse.bytes + scratch + extra
            << " input=" << input.bytes << " fp32=" << result.bytes << " lse=" << lse.bytes
            << " scratch=" << scratch << " extra=" << extra << " kv=" << kv.bytes
            << " bias=" << bias.bytes << " bits=" << bits.bytes << " qkv_ms=" << qkv_ms
            << " sizes_ms=" << sizes_ms << " kv_bias_ms=" << summary_ms << '\n';

  const float scale = 1.f / std::sqrt(float(dim));
  const dim3 grid(n, heads), sub((rows + 15) / 16, heads);
  Half *q = input.ptr, *k = q + size, *v = k + size;
  const compat::Kernel::DirectParams a{q, k, v, result.ptr, rows, rows, heads, scale};
  const FloatSparse::DirectParams c{q, k, v, result.ptr, padded, padded, heads, scale,
                                    ids.ptr, count.ptr, sizes.ptr, n};
  const auto* sk = reinterpret_cast<const __half*>(kv.ptr);
  const experiment::Summary s{sk, sk + heads * width * dim, bias.ptr, bits.ptr, n, width};
  const int last = bench ? 10 : 0;
  for (int rep = bench ? -2 : 0; rep <= last; ++rep) {
    for (size_t i = 0; i < jobs.size(); ++i) {
      const auto& job = jobs[(i + rep + 2) % jobs.size()];
      const auto& m = maps[job.index];
      const bool dense = job.kind == "A", add = job.kind == "S" && m.active > 0;
      float map_ms = 0, bitmap_ms = 0;
      if (!dense) {
        map_ms = upload(ids, m.indices.data()) + upload(count, m.counts.data());
        if (add) bitmap_ms = upload(bits, m.skip.data());
      }
      check(cudaMemset(result.ptr, 0xff, result.bytes));
      check(cudaMemset(lse.ptr, 0xff, lse.bytes));
      start.record();
      if (dense)
        dense_body<<<grid, 128, sizeof(compat::Kernel::SharedStorage)>>>(a, lse.ptr);
      else
        mask_float<true><<<grid, 128, sizeof(FloatSparse::SharedStorage)>>>(c, lse.ptr, rows);
      if (add) {
        middle.record();
        add_summary<<<sub, 128>>>(reinterpret_cast<const __half*>(q), s, count.ptr, result.ptr,
                                  lse.ptr, rows, scale);
      }
      finish.record();
      check(cudaGetLastError());
      check(cudaEventSynchronize(finish.event));
      const float ms = elapsed(start, finish);
      if (rep >= 0)
        std::cout << name << ',' << rows << ',' << heads << ',' << m.mode << ',' << job.kind
                  << ',' << rep << ',' << ms << ',' << (add ? elapsed(start, middle) : ms)
                  << ',' << (add ? elapsed(middle, finish) : 0.f) << ',' << (add ? 2 : 1)
                  << ',' << (dense ? int64_t(n) * ((rows + 127) / 128) * heads : m.blocks)
                  << ',' << (dense ? int64_t(rows) * rows * heads : m.pairs)
                  << ',' << (add ? m.active : 0) << ',' << (add ? m.summary_pairs : 0)
                  << ',' << map_ms << ',' << bitmap_ms << '\n';
      if (rep == last && bench) {
        const std::string prefix = path + m.mode + "." + job.kind;
        result.save(prefix + ".out");
        lse.save(prefix + ".lse");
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
  resources("M", mask_float<true>, sizeof(FloatSparse::SharedStorage), p);
  resources("S-add", add_summary, 0, p);
  std::cout << "case,rows,heads,mode,variant,rep,ms,exact_ms,summary_ms,kernels,blocks,valid_pairs,"
               "summary_ctas,summary_pairs,map_ms,bitmap_ms\n";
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
