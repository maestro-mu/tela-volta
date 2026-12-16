#include "w4.cuh"
#include "core/arena.h"
#include "core/cuda_raii.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace lab {

std::size_t available() {
  std::size_t bytes, total;
  CUDA_CHECK(cudaMemGetInfo(&bytes, &total));
  return bytes;
}

struct Device {
  Arena storage;
  Bump b;
  explicit Device(std::size_t bytes) {
    storage.resize(bytes);
    b = Bump::over(storage.at(0), bytes);
  }
  template<class T>
  T* copy(const void* src, int count) {
    TELA_CHECK(src, "missing input");
    auto* dst = b.alloc<T>(count);
    CUDA_CHECK(cudaMemcpy(dst, src, sizeof(T) * count, cudaMemcpyHostToDevice));
    return dst;
  }
};

void download(void* out, const void* src, std::size_t bytes) {
  CUDA_CHECK(cudaMemcpy(out, src, bytes, cudaMemcpyDeviceToHost));
}

void replay(const auto& run, cudaStream_t stream, float* y, unsigned* status, float* ref, int count) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ScopeGuard release([&] {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  });
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  run(false);
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  CUDA_CHECK(cudaMemsetAsync(y, 0xff, count * sizeof(float), stream));
  CUDA_CHECK(cudaMemsetAsync(status, 0xff, sizeof(unsigned), stream));
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  unsigned result;
  download(&result, status, sizeof(result));
  TELA_CHECK(!result, "Graph numeric status");
  std::vector<float> actual(count);
  download(actual.data(), y, count * sizeof(float));
  TELA_CHECK(!std::memcmp(actual.data(), ref, count * sizeof(float)), "Graph/eager mismatch");
}

// Private ctypes entry for the synthetic fixture only. No Tela ABI or loader dependency.
extern "C" int probe(int m, int n, int k, int bits, int repeats, const void* const* host, float* output,
                     float* ms, std::int64_t* memory, __half* expanded, int* exponents) try {
  TELA_CHECK(m > 0 && m <= 4096 && n > 0 && n <= 28672 && k > 0 && k <= 14336 && k % group == 0 &&
             (bits == 4 || bits == 8) && repeats >= 0 && repeats <= 100 && host && output && memory &&
             (!repeats || ms) && (!expanded || (bits == 4 && exponents)), "invalid experiment");
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  TELA_CHECK(prop.major == 7 && prop.minor == 0, "SM70 required");
  gpu::DeviceGuard device(0);
  const int nk = n * k, mk = m * k, mn = m * n;
  const bool four = bits == 4;
  const a16::Plan plan{{m, n, k, m}};
  const auto resident = four ? nk/2 + 2*(nk/group + k + rank*(k+n)) : nk + 4*n;
  auto layout = Bump::measure();
  if (four) carve(layout, m, n, k);
  const auto scratch = four ? layout.bytes() : a16::weight_bytes(n, k) + a16::scratch_bytes(plan);
  auto io = Bump::measure();
  io.alloc<float>(mk);
  io.alloc<float>(mn);
  io.alloc<unsigned>(1);
  if (host[6]) io.alloc<BF>(n);
  auto source = Bump::measure();
  source.alloc<unsigned char>(four ? nk/2 : nk);
  if (four) {
    source.alloc<__half>(nk/group);
    source.alloc<BF>(k);
    source.alloc<BF>(rank*k);
    source.alloc<BF>(n*rank);
  } else source.alloc<float>(n);
  const std::int64_t free0 = available();
  Device weights(source.bytes());
  const std::int64_t free1 = available();
  Device data(io.bytes()), work(scratch);
  const std::int64_t free2 = available();
  memory[0] = resident;
  memory[1] = source.bytes();
  memory[2] = scratch;
  memory[3] = io.bytes();
  memory[4] = free0 - free1;
  memory[5] = free0 - free2;
  const auto x = data.copy<float>(host[0], mk);
  auto y = data.b.alloc<float>(mn);
  auto status = data.b.alloc<unsigned>(1);
  const auto bias = host[6] ? data.copy<BF>(host[6], n) : nullptr;
  auto codes = weights.copy<unsigned char>(host[1], four ? nk/2 : nk);
  W4 src{};
  Expanded b{};
  linear::Weight w{};
  void *snapshot = nullptr, *temp = nullptr;
  if (four) {
    src = {codes, weights.copy<__half>(host[2], nk/group), weights.copy<BF>(host[3], k),
           weights.copy<BF>(host[4], rank*k), weights.copy<BF>(host[5], n*rank)};
    b = carve(work.b, m, n, k);
  } else {
    w = {codes, weights.copy<float>(host[2], n), bias, n, k};
    snapshot = work.b.alloc(a16::weight_bytes(n, k));
    temp = work.b.alloc(a16::scratch_bytes(plan));
  }
  TELA_CHECK(work.b.bytes() == scratch && weights.b.bytes() == source.bytes() && data.b.bytes() == io.bytes(),
             "placement mismatch");
  auto stream = gpu::Stream::create(false, true);
  const a16::Binding binding{1, 1, 0, stream};
  std::array<gpu::Event, 7> events;
  for (auto& e : events) e = gpu::Event::create(cudaEventDefault);
  const auto run = [&](bool timed) {
    const auto mark = [&](int i) { if (timed) events[i].record(stream); };
    mark(0);
    if (four) {
      project(m, n, k, src, x, bias, y, b, status, stream, mark);
    } else {
      const auto prepared = a16::prepare(w, binding, snapshot, a16::weight_bytes(n, k));
      linear::compat::ChunkEvents chunk{events[2].get(), events[3].get(), events[4].get()};
      linear::compat::Trace trace{};
      if (timed) trace = {events[1].get(), {&chunk, 1}};
      a16::multiply(plan, prepared, binding, x, y, status, temp, a16::scratch_bytes(plan), trace);
    }
  };
  for (int i = 0; i < (repeats ? 5 : 1); ++i) run(false);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  unsigned result;
  download(&result, status, sizeof(result));
  if (result) return int(result);
  memory[6] = free0 - std::int64_t(available());
  for (int i = 0; i < repeats; ++i) {
    run(true);
    const int end = four ? 6 : 4;
    events[end].sync();
    const auto elapsed = [&](int l, int r) {
      float t;
      CUDA_CHECK(cudaEventElapsedTime(&t, events[l].get(), events[r].get()));
      return t;
    };
    ms[i*6] = elapsed(0, 1);
    ms[i*6+1] = elapsed(1, 2);
    ms[i*6+2] = elapsed(2, 3);
    ms[i*6+3] = four ? elapsed(4, 5) : 0;
    ms[i*6+4] = elapsed(3, 4) + (four ? elapsed(5, 6) : 0);
    ms[i*6+5] = elapsed(0, end);
    download(&result, status, sizeof(result));
    TELA_CHECK(!result, "timed numeric status");
  }
  download(output, y, mn * sizeof(float));
  if (expanded) {
    download(expanded, b.w, nk * sizeof(__half));
    download(exponents, b.we, n * sizeof(int));
  }
  if (repeats) replay(run, stream, y, status, output, mn);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "probe failed: %s\n", e.what());
  return -1;
}
}
