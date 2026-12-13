#include "symbols.h"
#include "core/os.h"
#include "models/h3/request.h"
#include "models/h3/trajectory.h"
#include "models/h3/audio_vae.h"

#include <fstream>
#include <iomanip>
#include <iostream>

using namespace tela;
namespace fs = std::filesystem;
using Floats = std::vector<float>;
const auto root = fs::path(os::env_var("TRACE_DIR"));

void save(const char* name, const Floats& data) {
  std::ofstream file(root / name, std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
}

using Trajectory = model::dense::TrajectoryResult;
using Options = model::dense::TrajectoryOptions;
Trajectory original(const fs::path&, const model::Request&, int, cudaStream_t, Options, const fs::path&)
    asm("__real_" SYMBOL_denoise);
Trajectory capture(const fs::path&, const model::Request&, int, cudaStream_t, Options, const fs::path&)
    asm("__wrap_" SYMBOL_denoise);

Trajectory capture(const fs::path& checkpoint, const model::Request& packed, int device, cudaStream_t stream,
                   Options options, const fs::path& directory) {
  if (!fs::create_directory(root)) throw std::runtime_error("trace directory exists");
  engine::request::write(packed, root / "packed.safetensors");
  const auto input = os::env_var("COMPARE_REQUEST");
  const auto request = input.empty() ? packed : engine::request::read(input);
  engine::request::write(request, root / "request.safetensors");
  auto out = original(checkpoint, request, device, stream, std::move(options), directory);
  if (out.forwards != 8 || out.steps.size() != 8 || request.cond_video.size() != 60 * model::video_in)
    throw std::runtime_error("unexpected trajectory");
  std::cout << std::fixed << "NFE=" << out.forwards << " arena_bytes=" << out.arena_bytes
            << " ref_rows=" << out.reference_rows << " pinned_bytes=" << out.pinned_bytes << '\n';
  for (const auto& step : out.steps) {
    if (!step.status.ok()) throw std::runtime_error("numeric failure");
    std::cout << "wall_ms=" << step.wall_ms << " sampler_ms=" << step.sampler_ms << " warnings=" << step.status.warnings << '\n';
  }
  save("video.f32", out.video);
  save("audio.f32", out.audio);
  return out;
}

Floats original_audio(const audio_vae::DecoderHostModel&, const float*, int, void*, cudaStream_t) asm("__real_" SYMBOL_audio);
Floats pcm(const audio_vae::DecoderHostModel&, const float*, int, void*, cudaStream_t) asm("__wrap_" SYMBOL_audio);
Floats pcm(const audio_vae::DecoderHostModel& model, const float* latent, int steps, void* scratch, cudaStream_t stream) {
  auto result = original_audio(model, latent, steps, scratch, stream);
  save("pcm.f32", result);
  return result;
}
