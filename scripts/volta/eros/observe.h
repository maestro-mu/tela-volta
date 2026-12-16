#pragma once
// Only linked into the experiment executable. Never used for CLI timing.
#include "core/sha256.h"
#include "core/cuda_raii.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace record {
using namespace tela;
inline const std::filesystem::path root{std::getenv("CAPTURE")};
inline const bool calibration = std::getenv("CALIBRATION");
inline const bool detailed = std::getenv("DETAIL");
inline int step = -1, block = -1;
inline std::ofstream status, moments, samples, latent, hidden, log;

inline void start() {
  for (auto f : {&status, &moments, &samples, &latent, &hidden, &log})
    f->exceptions(std::ios::badbit | std::ios::failbit);
  status.open(root / "ops.csv");
  status << "step,block,operation,rows,cols,fatal,warning,rms,max_abs,min_nonzero\n";
  log.open(root / "stats.txt");
  if (calibration) moments.open(root / "sums.f64", std::ios::binary);
  if (detailed) {
    samples.open(root / "samples.f32", std::ios::binary);
    hidden.open(root / "hidden.f32", std::ios::binary);
  }
  latent.open(root / "post.f32", std::ios::binary);
}

inline void stage(const char* name) {
  const auto t = std::chrono::steady_clock::now().time_since_epoch();
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(root / "stages.csv", std::ios::app);
  out << std::chrono::duration_cast<std::chrono::nanoseconds>(t).count() << ',' << name << '\n';
}

template<class T>
inline void copy(T* host, const T* device, std::size_t count, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(host, device, count*sizeof(T), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

inline void save(std::ofstream& out, const float* p, std::size_t n, cudaStream_t stream) {
  std::vector<float> host(n);
  copy(host.data(), p, n, stream);
  out.write(reinterpret_cast<const char*>(host.data()), n*sizeof(float));
}

template<class T>
inline void hash(const char* name, const T& a) {
  log << name << ' ' << a.size() << ' ' << Sha256().update(a.data(), a.size()*sizeof(float)).hex() << '\n';
}

inline void op(const unsigned* flags, cudaStream_t stream, const float* x = nullptr, int m = 0, int k = 0, int n = 0) {
  if (!status.is_open()) return;
  unsigned pair[2];
  copy(pair, flags, 2, stream);
  const auto name = !x ? "attention" : k == 7168 ? "out" : k == 14336 ? "fc2" :
                    n == 21504 ? "qkv" : n == 28672 ? "fc1" : "condition";
  status << step << ',' << block << ',' << name << ',' << m << ',' << k << ',' << pair[0] << ',' << pair[1];
  if (x && step >= 0 && (calibration || detailed)) {
    if (m < 8 || m > 4096) throw std::runtime_error("short input expected");
    std::vector<float> data(m*k);
    copy(data.data(), x, data.size(), stream);
    std::vector<double> sums(k);
    double peak = 0, low = INFINITY, total = 0;
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < k; ++col) {
        const double v = std::abs(double(data[row*k+col]));
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite input");
        sums[col] += v*v;
        peak = std::max(peak, v);
        if (v > 0) low = std::min(low, v);
      }
    }
    for (double v : sums) total += v;
    status << ',' << std::sqrt(total/data.size()) << ',' << peak << ',' << low;
    if (calibration) moments.write(reinterpret_cast<const char*>(sums.data()), k*sizeof(double));
    if (detailed)
      for (int j = 0; j < 8; ++j)
        samples.write(reinterpret_cast<const char*>(data.data()+((m-1)*j/7)*k), k*sizeof(float));
  } else status << ",,,";
  status << '\n';
  if (pair[0]) status.flush();
}
} // namespace record
