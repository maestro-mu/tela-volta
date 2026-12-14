// Linux-only diagnostic relink of release objects. No extra CUDA calls.
#include "symbols.h"
#include "core/sha256.h"
#include "kernels/linear/blas.h"
#include "models/h3/request.h"
#include "models/h3/trajectory.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <utility>

using namespace tela;
using namespace tela::model::dense;
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

namespace {
struct Capture {
  std::vector<std::array<int, 3>> shapes;
  std::vector<double> finish_us;
  bool mixed_precision = true;
};
thread_local Capture* active = nullptr;

Json status(Status s) {
  return {s.linear, s.attention, s.epilogue, s.warnings};
}

std::string sha(const std::vector<float>& v) {
  return Sha256().update(v.data(), v.size() * sizeof(float)).hex();
}
}  // namespace

// GNU ld --wrap, following the Phase 3B.3-7 observation harness.
#define INTERCEPT(type, name, args) \
  type real_##name args asm("__real_" SYMBOL_##name); \
  type wrap_##name args asm("__wrap_" SYMBOL_##name); \
  type wrap_##name args

INTERCEPT(void, gemm, (const linear::DenseGemm& g, cudaStream_t stream)) {
  if (active) {
    active->shapes.push_back({g.m, g.n, g.k});
    active->mixed_precision &= g.ab_type == CUDA_R_16F && g.cd_type == CUDA_R_32F &&
                               g.compute == CUBLAS_COMPUTE_32F && g.batches == 1;
  }
  real_gemm(g, stream);
}

INTERCEPT(Status, finish, (Workspace* self)) {
  const auto start = Clock::now();
  const Status s = real_finish(self);
  if (active) active->finish_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
  return s;
}

INTERCEPT(model::Result, denoise, (const Path& checkpoint, const model::Request& r, int device, cudaStream_t stream,
                                   TrajectoryStats& stats, TrajectoryOptions opts, const Path& output)) {
  if (opts.graph || opts.trace || !output.empty() || opts.resident != model::block_count ||
      opts.policy != kernels::numeric::Policy::normal || active)
    throw std::runtime_error("unexpected Phase 4A execution mode");
  const int chunk = opts.chunk_rows;
  Capture cap;
  cap.shapes.reserve(16384);
  cap.finish_us.reserve(40);
  auto result = [&] {
    struct Reset { ~Reset() { active = nullptr; } } reset;
    active = &cap;
    return real_denoise(checkpoint, r, device, stream, stats, std::move(opts), output);
  }();

  // All file I/O and hashing follow the last iteration, outside denoise_ms.
  engine::request::write(r, "request.safetensors");
  Json steps = Json::array();
  for (const auto& step : stats.steps)
    steps.push_back({{"wall_ms", step.wall_ms}, {"embed_ms", step.embed_ms}, {"blocks_ms", step.blocks_ms},
                     {"head_ms", step.head_ms}, {"sampler_ms", step.sampler_ms}, {"status", status(step.status)},
                     {"block_ms", step.block_ms}});
  Json data{{"rows", stats.rows}, {"text", stats.text_rows}, {"video", stats.video_rows}, {"audio", stats.audio_rows},
            {"ref", stats.reference_rows}, {"ref_begin", r.layout.ref_video_begin}, {"ref_end", r.layout.ref_video_end},
            {"nfe", stats.forwards}, {"chunk", chunk}, {"ring_bytes", stats.ring_bytes},
            {"weight_transfer_bytes", stats.weight_transfer_bytes}, {"refiner_status", status(stats.refiner_status)},
            {"load_ms", stats.load_ms}, {"plan_ms", stats.plan_ms}, {"refiner_ms", stats.refiner_ms},
            {"refiner_event_ms", stats.refiner_event_ms}, {"denoise_ms", stats.wall_ms}, {"steps", steps},
            {"finish_us", cap.finish_us}, {"fp16_fp32", cap.mixed_precision}, {"audio_scale", r.audio_scale},
            {"video_sha256", sha(result.video)}, {"raw_audio_sha256", sha(result.audio)},
            {"audio_sha256", sha(model::unscale_audio_latent(result.audio, r.audio_scale))}};
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open("stats.json");
  file << data.dump(2) << '\n';
  file.close();
  file.open("shapes.json");
  file << Json(cap.shapes).dump() << '\n';
  file.close();
  return result;
}
