// Reference rates, independent of the render. "counter" launches just one production-shape GEMM.
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/compat.h"

#include <cupti.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

using namespace tela;

// Inspect only modules loaded in this standalone calibration process.
// sass.py gives it an empty, temporary working directory, separate from nvprof.
std::atomic<bool> write_failed{false};

void CUPTIAPI module_loaded(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void* data) {
  const auto* resource = static_cast<const CUpti_ResourceData*>(data);
  const auto* module = static_cast<const CUpti_ModuleResourceData*>(resource->resourceDescriptor);
  if (!module || !module->pCubin ||
      std::string_view(module->pCubin, module->cubinSize).find("gemm") == std::string_view::npos) return;
  char path[48];
  std::snprintf(path, sizeof(path), "%u.cubin", module->moduleId);
  auto* f = std::fopen(path, "wbx");
  if (!f) { write_failed = true; return; }
  const auto written = std::fwrite(module->pCubin, 1, module->cubinSize, f);
  if (std::fclose(f) || written != module->cubinSize) write_failed = true;
}

int main(int argc, char** argv) try {
  const bool counter = argc == 2 && std::string_view(argv[1]) == "counter";
  const bool modules = argc == 2 && std::string_view(argv[1]) == "modules";
  if (argc != 1 && !counter && !modules) return 2;
  CUpti_SubscriberHandle subscriber = nullptr;
  ScopeGuard unsubscribe([&] { if (subscriber) cuptiUnsubscribe(subscriber); });
  if (modules && (cuptiSubscribe(&subscriber, module_loaded, nullptr) != CUPTI_SUCCESS ||
                  cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED)
                      != CUPTI_SUCCESS))
    throw std::runtime_error("CUPTI module callback unavailable");
  constexpr std::size_t mib = 1 << 20;
  Arena data;
  data.resize(1024 * mib + linear::compat::workspace_bytes);
  auto stream = gpu::Stream::create(true, true);
  auto start = gpu::Event::create(cudaEventDefault), end = gpu::Event::create(cudaEventDefault);
  // Deterministic, finite, signed normal binary16 values. Every matrix is larger than L2.
  std::vector<std::uint16_t> host(256 * mib);
  std::mt19937 rng(703033);
  for (auto& x : host) x = std::uint16_t((rng() & 0x83ffu) | 0x2800u);
  CUDA_CHECK(cudaMemcpyAsync(data.at(0), host.data(), 512 * mib, cudaMemcpyHostToDevice, stream));
  auto measure = [&](const auto& run, double units) {
    run();
    for (int i = 0; i < 9; ++i) {
      start.record(stream);
      run();
      end.record(stream);
      end.sync();
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), end.get()));
      std::printf(",%.6f", units / ms);
    }
    std::puts("");
  };
  if (!counter && !modules) {
    std::printf("copy_GB_s,0,0,0");
    measure([&] { CUDA_CHECK(cudaMemcpyAsync(data.at(512 * mib), data.at(0), 256 * mib,
                                             cudaMemcpyDeviceToDevice, stream)); }, 512.0 * mib / 1e6);
  }
  for (const int m : {4096, 2278, 180}) {
    if (m == 180 && !modules) break;
    for (const auto [n, k] : std::array<std::array<int, 2>, 5>{{
             {21504, 5376}, {5376, 7168}, {28672, 5376}, {5376, 14336}, {5376, 5120}}}) {
      if (k == 5120 && m != 180) continue;
      const linear::DenseGemm g{.w = data.at(0), .x = data.at(320 * mib), .y = data.at(512 * mib),
                                .m = m, .n = n, .k = k, .ab_type = CUDA_R_16F,
                                .workspace = data.at(1024 * mib), .workspace_bytes = linear::compat::workspace_bytes};
      auto gemm = [&] { linear::dense_gemm(g, stream); };
      if (counter || modules) {
        gemm();
        end.record(stream);
        end.sync();
        if (counter) return 0;
        continue;
      }
      std::printf("gemm_TFLOP_s,%d,%d,%d", m, n, k);
      measure(gemm, 2.0 * m * n * k / 1e9);
    }
  }
  if (write_failed) throw std::runtime_error("failed to record cuBLASLt module");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
