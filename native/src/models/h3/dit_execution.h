#pragma once

#include "core/duty.h"
#include "models/h3/dit_io.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/kernels/dit_embed.h"

namespace tela::model::detail {

template<class Project, class RunBlock, class Normalize>
void run_refiner(const Weights& w, Project project, RunBlock run_block, Normalize normalize) {
  project(w.condition, w.formats.condition);
  for (int i = 0; i < refiner_block_count; ++i)
    run_block(w.refiner[i], w.formats.refiner[i]);
  normalize(w.refiner_norm);
}

template<class Begin, class Run, class Finish, class Progress>
void run_dit_blocks_eager(const WeightStorage& model, const layout::Layout& layout, int eval_idx, int eval_count,
                          Ring* ring, int first_piece, RingMode mode, cudaStream_t stream,
                          Begin begin, Run run, Finish finish, Progress progress) {
  if (ring && first_piece == 0) ring->prefetch();
  for (int block = 0; block < block_count; ++block) {
    const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
    begin(block);
    if (block < model.resident_blocks) {
      run(at, nullptr, -1);
    } else {
      const int piece = first_piece + block - model.resident_blocks;
      if (mode == RingMode::linear_2slot) {
        run(at, nullptr, piece * 4);
      } else {
        auto guard = ring->lease(piece);
        run(at, guard.ptr, piece);
      }
    }
    finish(at);
    gpu::pace(stream);
    progress(block);
  }
}

inline Modulation modulation_at(const Request& request, const EvalPoint& eval) {
  return assign_modulation(request, eval.sigma, diff_threshold_for_step(request, eval.step));
}

template<class State, class Blocks, class Capture>
void evaluate(const DitModel<State>& model, const Request& request, int eval_idx, int eval_count,
              const EvalPoint& eval, const Modulation& mod, const float* x_in, float* denoised,
              const Capture* capture, cudaStream_t stream, Blocks blocks) {
  const auto& w = model.weights;
  const auto& b = model.buffers;
  constexpr bool rounded = std::is_same_v<State, __nv_bfloat16>;
  const float sigma = eval.sigma;
  if (eval_idx < 0 || eval_idx >= eval_count || eval.step < 0 || std::size_t(eval.step) >= request.sigmas.size())
    throw std::runtime_error("evaluate: step out of range for request.sigmas");
  if (request.audio_t > 0 || !request.cond_audio.empty()) require_audio_stream(w.has_audio);
  if constexpr (!rounded) {
    upload(b.row_mod, mod.row_mod, stream);
    upload(b.curve_t, mod.timesteps, stream);
    embed::sample_curve(w.curve_table, b.curve_t, int(mod.timesteps.size()), b.curve, stream);
  }
  embed_layout_inputs(w.io, InputBuffers{b.h, b.text, b.cond_video, b.cond_audio, b.video_rows, b.audio_rows,
                                        b.latents.video_floats}, request, sigma, x_in, stream);
  blocks();
  const layout::Layout& layout = request.active_layout(sigma);
  const auto video = layout::output_segment(layout, layout::Kind::video);
  const float* curve = rounded ? b.curve + std::size_t(eval_idx) * b.timesteps * curve_dim : b.curve;
  if constexpr (rounded) {
    if (capture != nullptr) {
      const int v_rows = video.end - video.begin;
      const __nv_bfloat16* vh = b.h + std::size_t(video.begin) * hidden;
      if (capture->video_h)
        CUDA_CHECK(cudaMemcpyAsync(capture->video_h, vh, std::size_t(v_rows) * hidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      if (capture->t_emb)
        CUDA_CHECK(cudaMemcpyAsync(capture->t_emb, curve + std::size_t(mod.video_t) * curve_dim,
                                   std::size_t(curve_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
  }
  const auto head = [&](bool audio, float shift) -> HeadView {
    if constexpr (rounded) {
      const StepInterval interval{sigma, eval.sigma_next, request.shift_video, shift};
      return select_head(w.head, audio, interval, b.head_scratch, stream);
    } else {
      return audio ? HeadView{w.head.audio_w, w.head.audio_b} : HeadView{w.head.video_w, w.head.video_b};
    }
  };
  norm::project_adaln(curve, int(mod.timesteps.size()), w.io.head_adaln, w.io.head_adaln_bias, 2 * hidden, b.head_adaln,
                      stream);
  const int v_rows = video.end - video.begin;
  const bool per_row_head = (b.video_head_t != nullptr && b.video_head_stride == v_rows);
  const std::int32_t* head_row_t = per_row_head ? (b.video_head_t + std::size_t(eval_idx) * b.video_head_stride) : nullptr;
  const HeadView vh = head(false, request.shift_video);
  project_output(request, sigma, layout::Kind::video, b.h, w.head_norm, b.head_adaln, mod.video_t, vh,
                  b.head_rows, stream, head_row_t);
  if constexpr (!rounded) capture->projected(layout::Kind::video);
  const float* vel_mask = (!request.diff_diffusion && b.latents.mask != nullptr && !request.mask_video.empty())
                              ? b.latents.mask
                              : nullptr;
  embed::denoise(b.head_rows, request.video_t, request.video_h, request.video_w, x_in, sigma, denoised, stream, vel_mask, rounded);
  if constexpr (!rounded) capture->video_done();
  if (request.audio_t <= 0) return;

  const float* x_audio = x_in + b.latents.video_floats;
  if (is_audio_forced(request)) {
    CUDA_CHECK(cudaMemcpyAsync(denoised + b.latents.video_floats, x_audio,
                               (b.latents.floats - b.latents.video_floats) * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    return;
  }
  const float audio_shift_to = request.audio_scale == 1.f ? request.shift_video : request.shift_audio;
  const HeadView ah = head(true, audio_shift_to);
  project_output(request, sigma, layout::Kind::audio, b.h, w.head_norm, b.head_adaln, mod.audio_t, ah,
                  b.head_rows, stream);
  if constexpr (!rounded) capture->projected(layout::Kind::audio);
  const float sigma_v = rounded ? std::max(sigma, 1e-6f) : sigma;
  const float sigma_a =
      request.audio_scale == 1.f ? sigma_v : shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  embed::denoise_audio(b.head_rows, request.audio_t, x_audio, sigma, sigma_a, request.audio_scale,
                       denoised + b.latents.video_floats, stream, rounded);
}

}
