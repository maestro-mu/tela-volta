#include "core/bump.h"
#include "core/check.h"
#include "kernels/common/launch.cuh"
#include "kernels/conv/conv.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace tela::conv {
namespace {

constexpr int k_chunk_rows = 1024;
constexpr std::size_t k_blas_bytes = std::size_t(4) << 20;

struct Buffers {
  unsigned* status;
  void* blas;
  __half* columns;
  float* sums;
};

Buffers carve(Bump& b, int rows, int inner, int channels, bool direct) {
  TELA_CHECK(rows > 0 && inner > 0 && channels > 0 && inner % 8 == 0 && channels % 8 == 0,
             "convolve: invalid matrix dimensions");
  const auto m = std::size_t(std::min(rows, k_chunk_rows));
  TELA_CHECK(m * inner <= std::numeric_limits<int>::max() && m * channels <= std::numeric_limits<int>::max(),
             "convolve: chunk too large");
  return {b.alloc<unsigned>(1), b.alloc(k_blas_bytes), direct ? nullptr : b.alloc<__half>(m * inner),
          b.alloc<float>(m * channels)};
}

}

std::size_t workspace_bytes(int rows, int inner, int channels, bool direct) {
  auto b = Bump::measure();
  carve(b, rows, inner, channels, direct);
  return b.bytes();
}

void validate_stream(cudaStream_t stream, int device) {
  int current = -1;
  CUDA_CHECK(cudaGetDevice(&current));
  int owner = current;
  if (stream) CUDA_CHECK(cudaStreamGetDevice(stream, &owner));
  TELA_CHECK(device == current && owner == device && kernels::device_cc(device) == 70,
             "convolve: expected an SM70 stream on the current device");
  cudaStreamCaptureStatus capture{};
  CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  TELA_CHECK(capture == cudaStreamCaptureStatusNone, "convolve: graph capture is unsupported");
}

Workspace bind_workspace(void* data, std::size_t bytes, cudaStream_t stream) {
  TELA_CHECK(data && reinterpret_cast<std::uintptr_t>(data) % 256 == 0 && bytes >= 256 + k_blas_bytes &&
             bytes <= std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(data),
             "convolve: invalid workspace");
  int device = -1;
  CUDA_CHECK(cudaGetDevice(&device));
  validate_stream(stream, device);
  gpu::require_device_pointer(data, device);
  CUDA_CHECK(cudaMemsetAsync(data, 0, sizeof(unsigned), stream));
  return {data, bytes, static_cast<unsigned*>(data), stream, device};
}

}
