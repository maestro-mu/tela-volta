#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  const int gib = std::stoi(argv[1]);
  if (gib != 4 && gib != 6 && gib != 8) return 2;
  using namespace tela;
  gpu::DeviceGuard device(0);
  const std::size_t bytes = std::size_t(gib) << 30;
  std::size_t initial, held, after, total;
  CUDA_CHECK(cudaMemGetInfo(&initial, &total));
  if (initial < bytes + (std::size_t(1) << 30)) return 3;
  {
    Arena storage;
    storage.resize(bytes);
    auto stream = gpu::Stream::create(false, true);
    CUDA_CHECK(cudaMemsetAsync(storage.at(0), 0xa5, bytes, stream));
    gpu::sync_setup(stream);
    for (std::size_t pos : {std::size_t(0), bytes/2, bytes-1}) {
      unsigned char value = 0;
      CUDA_CHECK(cudaMemcpy(&value, storage.at(pos), 1, cudaMemcpyDeviceToHost));
      TELA_CHECK(value == 0xa5, "reservation readback");
    }
    CUDA_CHECK(cudaMemGetInfo(&held, &total));
    TELA_CHECK(initial >= held + bytes, "reservation size");
    std::cout << initial << ' ' << held << ' ' << bytes << std::endl;
    std::string release;
    std::getline(std::cin, release);
  }
  CUDA_CHECK(cudaMemGetInfo(&after, &total));
  std::cout << after << std::endl;
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
