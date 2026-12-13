#include "core/log.h"
#include "core/perf.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/dit_step.h"

#include <cstring>

namespace tela::model {
namespace {

void stage_step_noise(const Request& request, const Latents& latents, int step, cudaStream_t stream,
                      StepNoiseStage* stage) {
  if (latents.step_noise == nullptr)
    throw std::runtime_error("step_sampler: step noise device buffer is missing");
  if (step < 0 || std::size_t(step) >= request.step_noise_video.size())
    throw std::runtime_error("step_sampler: step " + std::to_string(step) + " has no step noise (the request has " +
                             std::to_string(request.step_noise_video.size()) + ")");
  const std::vector<float>& nv = request.step_noise_video[step];
  if (nv.size() != latents.video_floats)
    throw std::runtime_error("step_sampler: step_noise_video[" + std::to_string(step) + "] size mismatch");
  const std::size_t audio_floats = latents.floats - latents.video_floats;
  if (audio_floats > 0 &&
      (std::size_t(step) >= request.step_noise_audio.size() || request.step_noise_audio[step].size() != audio_floats))
    throw std::runtime_error("step_sampler: step_noise_audio[" + std::to_string(step) + "] size mismatch");
  if (stage && stage->pinned) {
    const int slot = step & 1;
    if (stage->busy[slot]) stage->done[slot].sync();
    float* dst = stage->slots[slot];
    std::memcpy(dst, nv.data(), latents.video_floats * sizeof(float));
    if (audio_floats > 0)
      std::memcpy(dst + latents.video_floats, request.step_noise_audio[step].data(), audio_floats * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(latents.step_noise, dst, latents.floats * sizeof(float), cudaMemcpyHostToDevice, stream));
    stage->done[slot].record(stream);
    stage->busy[slot] = true;
    return;
  }
  CUDA_CHECK(cudaMemcpyAsync(latents.step_noise, nv.data(), nv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (audio_floats > 0) {
    const auto& audio=request.step_noise_audio[step];
    CUDA_CHECK(cudaMemcpyAsync(latents.step_noise + latents.video_floats, audio.data(),
                               audio.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

}

plan::Settings effective_step_attention(const Request& request, const plan::Settings& attention, bool log_disable) {
  plan::Settings out = attention;
  if (request.layout_no_kf.rows > 0) {
    const bool dropped = out.ref_cache != plan::RefCache::off || out.reuse_blocks > 0 || out.step_cache == plan::StepCache::reuse;
    out.ref_cache = plan::RefCache::off;
    out.ref_cache_mask = 0;
    out.reuse_blocks = 0;
    out.reuse_adaptive = false;
    if (out.step_cache == plan::StepCache::reuse) out.step_cache = plan::StepCache::off;
    if (log_disable && dropped)
      log("[tela:perf]", "event=dynamic_layout_cache_disable reason=keyframe_until impact=ref_cache_and_reuse_off");
  }
  if (stage_count(request.sampler) > 1 &&
      (out.step_cache == plan::StepCache::tea || out.step_cache == plan::StepCache::taylor)) {
    out.step_cache = plan::StepCache::off;
    if (log_disable) {
      log("[tela:perf]", "event=multistage_step_cache_disable reason=res_2s impact=tea_taylor_step_cache_off");
      perf::state().note("step_cache_off", "res_2s 2-stage RK disables tea/taylor step-cache");
    }
  }
  return out;
}

void step_sampler(const Request& request, const Latents& latents, int step, const float* denoised,
                         const float* prev, const float* prev2, float* x, cudaStream_t stream,
                         StepNoiseStage* stage) {
  if (!x || !denoised || !latents.floats || latents.video_floats > latents.floats)
    throw std::runtime_error("step_sampler: invalid generated latent buffers");
  const StepCoeffs c = step_coeffs(request.sampler, request.sigmas, step, request.shift_video);
  const float* eps = nullptr;
  if (c.c_eps != 0.f) {
    stage_step_noise(request, latents, step, stream, stage);
    eps = latents.step_noise;
  }
  steps::linear(x, denoised, prev, prev2, eps, latents.floats, c, stream);
}

}
