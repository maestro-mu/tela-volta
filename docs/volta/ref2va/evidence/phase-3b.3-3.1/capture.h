#pragma once

#include "core/bump.h"
#include "core/check.h"
#include "kernels/attn/compat/component.h"
#include "kernels/linear/compat/a16.h"

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace probe {

inline int block = -1, operation = 0;
inline bool replay = false;
inline std::string stage() { return "b" + std::to_string(block); }

template<class T>
std::vector<T> read(const T* source, std::size_t count, cudaStream_t stream) {
  std::vector<T> data(count);
  CUDA_CHECK(cudaMemcpyAsync(data.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  tela::gpu::sync_download(stream);
  return data;
}

template<class T>
void save(const std::string& name, const T* source, std::size_t count, cudaStream_t stream) {
  auto data = read(source, count, stream);
  std::ofstream f;
  f.exceptions(std::ios::failbit | std::ios::badbit);
  f.open(name, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(count * sizeof(T)));
  f.close();
}

inline void status(const std::string& name, const unsigned* base, cudaStream_t stream) {
  const auto s = read(base, 6, stream);
  std::cout << "state " << name;
  for (auto v : s) std::cout << ' ' << v;
  std::cout << '\n';
}

inline void result(const std::string& name, float* data, std::size_t count, cudaStream_t stream) {
  save(name + ".y", data, count, stream);
  if (!replay) return;
  std::cout << "replace " << name << std::endl;
  std::string answer;
  if (!(std::cin >> answer)) throw std::runtime_error("missing oracle answer");
  if (answer == "keep") return;
  if (answer != "load") throw std::runtime_error("unexpected oracle command");
  std::vector<float> values(count);
  std::ifstream f(name + ".replacement", std::ios::binary);
  f.read(reinterpret_cast<char*>(values.data()), std::streamsize(count * sizeof(float)));
  if (!f || f.peek() != EOF) throw std::runtime_error("oracle size mismatch");
  CUDA_CHECK(cudaMemcpyAsync(data, values.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
  tela::gpu::sync_setup(stream);
}

inline void linear(const float* x, float* y, const tela::linear::compat::a16::Prepared& weight,
                   void* scratch, std::size_t bytes, int rows, unsigned* base, cudaStream_t stream) {
  const auto name = "l" + std::to_string(operation++);
  auto b = tela::Bump::over(scratch, bytes);
  const auto n = std::size_t(rows) * weight.k;
  save(name + ".x", x, n, stream);
  save(name + ".half", b.alloc<__half>(n), n, stream);
  save(name + ".e", b.alloc<int>(rows), rows, stream);
  save(name + ".flags", b.alloc<unsigned>(rows), rows, stream);
  save(name + ".columns", weight.status, weight.n, stream);
  status(name, base, stream);
  result(name, y, std::size_t(rows) * weight.n, stream);
}

inline void prepared(tela::attn::compat::Execution e, cudaStream_t stream) {
  const auto m = e.memory;
  const auto n = std::size_t(e.shape.queries) * e.shape.heads;
  const auto name = stage();
  save(name + ".q", m.q, n * 128, stream);
  save(name + ".k", m.k, n * 128, stream);
  save(name + ".v", m.v, n * 128, stream);
  save(name + ".hq", m.half_q, n * 128, stream);
  save(name + ".hk", m.half_k, n * 128, stream);
  save(name + ".hv", m.half_v, n * 128, stream);
  save(name + ".qe", m.qe, n, stream);
  save(name + ".ke", m.ke, n, stream);
  save(name + ".ve", m.ve, e.shape.heads, stream);
  if (m.q_error) {
    save(name + ".qerr", m.q_error, n, stream);
    save(name + ".kerr", m.k_error, n, stream);
  }
  std::cout << "fast " << name << ' ' << e.fast << '\n';
}

}
