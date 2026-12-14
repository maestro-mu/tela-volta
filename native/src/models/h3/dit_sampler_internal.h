#pragma once

#include "core/check.h"
#include "core/math.h"
#include "models/h3/dit_sampler.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace tela::model::detail {

void copy_video(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count, int hw);
void copy_audio(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count);
bool same_layout_plan(const layout::Layout& a, const layout::Layout& b);
Request build_window_request(const Request& base, const ContextWindow& win, bool with_pins, bool full_buffers);

enum Phase : int { setup, refiner, inputs, attention_in, attend, attention_out, mlp, head };

struct DitShape {
  int rows = 0, text = 0, ref_rows = 0, max_sparse_rows = 0;
  int steps = 1, timesteps = 4, range_count = 0, step_ranges_cap = 0, hist = 1, video_head_rows = 0;
  std::size_t floats = 0, video_floats = 0, audio_floats = 0, cond_video = 0, cond_audio = 0;
  bool has_mask = false, has_step_noise = false, has_dyn_layout = false, use_row_mod = false, has_cfg = false;
};

template<class State>
void layout_state(Slots& slots, DitBuffers<State>& b, const DitShape& s) {
  b.latents.video_floats = s.video_floats;
  b.latents.floats = s.floats;

  constexpr bool fp32 = std::is_same_v<State, float>;
  if constexpr (!fp32) {
    slots.add(b.latents.noise, s.floats, setup, head);
    slots.add(b.latents.clean, s.floats, setup, head);
    slots.add(b.latents.mask, s.has_mask ? s.floats : 0, setup, head);
  }
  slots.add(b.latents.step_noise, s.has_step_noise ? s.floats : 0, setup, head);
  if constexpr (!fp32) slots.add(b.text_states, std::size_t(s.text) * text_dim, setup, inputs);
  slots.add(b.cond_video, s.cond_video, setup, head);
  slots.add(b.cond_audio, s.cond_audio, setup, head);
  slots.add(b.positions, std::size_t(s.rows) * 3, setup, fp32 || s.has_dyn_layout ? head : setup);
  slots.add(b.curve_t, std::size_t(fp32 ? 1 : s.steps) * s.timesteps, setup, fp32 ? head : setup);
  slots.add(b.x, s.floats, setup, head);
  if constexpr (!fp32) slots.add(b.x_in, s.floats, setup, head);
  slots.add(b.denoised, s.floats, setup, head);
  slots.add(b.res_prev, s.hist >= 1 ? s.floats : 0, setup, head);
  slots.add(b.res_prev2, s.hist >= 2 ? s.floats : 0, setup, head);
  slots.add(b.text, std::size_t(s.text) * hidden, setup, head);
  slots.add(b.rope, std::size_t(s.rows) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.curve, std::size_t(fp32 ? 1 : s.steps) * s.timesteps * curve_dim, setup, head);
}

template<class State>
void layout_hidden(Slots& slots, DitBuffers<State>& b, const DitShape& s, bool has_control) {
  slots.add(b.h, std::size_t(s.rows) * hidden, std::is_same_v<State, float> ? setup : inputs, head);
  slots.add(b.control_latent, has_control ? s.video_floats : 0, setup, head);
  slots.add(b.control_c, has_control ? std::size_t(s.rows) * hidden : 0, inputs, head);
  slots.add(b.video_rows, s.video_floats, inputs, inputs);
  slots.add(b.audio_rows, s.audio_floats, inputs, inputs);
  slots.add(b.adaln, std::size_t(s.timesteps) * modalities * 6 * hidden, attention_in, mlp);
}

template<class State>
void layout_head(Slots& slots, DitBuffers<State>& b, const DitShape& s) {
  slots.add(b.head_adaln, std::size_t(s.timesteps) * 2 * hidden, head, head);
  slots.add(b.head_rows, std::max(s.video_floats, s.audio_floats), head, head);
}

struct RefinerStageLayout {
  std::size_t n1_bytes = 0;
  std::size_t qk_bytes = 0;
  std::size_t norm_bytes = 0;
  std::size_t max_lin_bytes = 0;
  std::size_t max_mlp_pair_bytes = 0;

  std::size_t bytes_for(int text_rows) const noexcept {
    return norm_bytes + (text_rows > mlp_rows ? max_mlp_pair_bytes : max_lin_bytes);
  }
};

inline RefinerStageLayout refiner_stage_layout(const Weights& w) noexcept {
  RefinerStageLayout out;
  out.n1_bytes = round_up(std::size_t(hidden) * sizeof(__nv_bfloat16), std::size_t(256));
  out.qk_bytes = round_up(std::size_t(head_dim) * sizeof(__nv_bfloat16), std::size_t(256));
  out.norm_bytes = 2 * out.n1_bytes + 2 * out.qk_bytes;
  if (w.condition.rows > 0 && w.condition.cols > 0)
    out.max_lin_bytes = linear::stored_bytes(w.formats.condition, w.condition.rows, w.condition.cols);
  for (int i = 0; i < refiner_block_count; ++i) {
    const RefinerBlock& block = w.refiner[i];
    const auto bytes = [&](const linear::Weight& weight) {
      return linear::stored_bytes(w.formats.refiner[i], weight.rows, weight.cols);
    };
    const auto fc1 = round_up(bytes(block.fc1), std::size_t(256));
    const auto fc2 = round_up(bytes(block.fc2), std::size_t(256));
    out.max_mlp_pair_bytes = std::max(out.max_mlp_pair_bytes, fc1 + fc2);
    for (const linear::Weight* lw : {&block.qkv, &block.out, &block.fc1, &block.fc2})
      out.max_lin_bytes = std::max(out.max_lin_bytes, bytes(*lw));
  }
  return out;
}

struct DitScratchBytes {
  std::size_t attn_scratch = 0;
  std::size_t out_scratch = 0;
  std::size_t mlp_scratch = 0;
  std::size_t attn_ws = 0;
  std::size_t refiner_work = 0;
  int swiglu_chunk = mlp_rows;
  bool swiglu_quant = true;
  int qkv_chunk = 0;
  int head_groups = 1;
  bool needs_full_y = false;
};

DitScratchBytes measure_dit_scratch(const Model& model, int rows, int text, int ref_rows,
                                    const plan::Settings& attention, int max_sparse_rows,
                                    const H3Mode& mode = {});

int text_rows(const Request& request);
inline bool is_all(const std::vector<float>& values, float value) {
  return std::all_of(values.begin(), values.end(), [&](float v) { return v == value; });
}

inline bool is_audio_forced(const Request& request) noexcept {
  return !request.mask_audio.empty() && is_all(request.mask_audio, 0.f);
}

inline bool has_partial_audio_mask(const Request& request, std::size_t expected_floats) noexcept {
  return expected_floats > 0 && request.mask_audio.size() >= expected_floats && !is_audio_forced(request);
}

template <class T>
void upload(T* to, std::span<const T> from, cudaStream_t stream) {
  if (from.empty()) return;
  CUDA_CHECK(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <class T>
void upload(T* to, const std::vector<T>& from, cudaStream_t stream) {
  upload(to, std::span<const T>(from), stream);
}

struct StepHistory {
  float* prev = nullptr;
  float* prev2 = nullptr;

  const float* d1(int step) const noexcept { return step >= 1 ? prev : nullptr; }
  const float* d2(int step) const noexcept { return step >= 2 ? prev2 : nullptr; }

  void push(const float* denoised, std::size_t floats, cudaStream_t stream) {
    if (prev == nullptr || floats == 0) return;
    if (prev2 != nullptr) std::swap(prev, prev2);
    CUDA_CHECK(cudaMemcpyAsync(prev, denoised, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
};

template<class State, class Evaluate, class Snapshot, class Step>
void run_denoise_loop(const Request& request, const DitBuffers<State>& b, std::span<const EvalPoint> evals,
                      int run_steps, StepNoiseStage* noise_stage, cudaStream_t stream, Evaluate eval_model,
                      Snapshot snapshot, Step with_step) {
  const int steps = int(request.sigmas.size()) - 1;
  const auto floats = b.latents.floats;
  StepHistory history{b.res_prev, b.res_prev2};
  int eval_idx = 0;
  for (int step = 0; step < run_steps; ++step) {
    const bool sub = has_substep(request.sampler, request.sigmas, step);
    const bool stop_here = request.stop_after_step > 0 && step + 1 == run_steps;
    const int done_eval = eval_idx + int(sub);
    const auto advance = [&] {
      eval_model(eval_idx, evals[eval_idx], b.x, !stop_here && !sub && step + 1 == steps);
      if (sub) {
        CUDA_CHECK(cudaMemcpyAsync(b.res_prev, b.denoised, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        const StepCoeffs sc = substep_coeffs(request.sampler, request.sigmas, step);
        steps::linear(b.denoised, b.x, nullptr, nullptr, nullptr, floats, {sc.w0, sc.c_x, 0.f, 0.f, 0.f}, stream);
        eval_model(done_eval, evals[done_eval], b.denoised, !stop_here && step + 1 == steps);
      }
      if (stop_here) return;
      if (!sub && step + 1 < run_steps) snapshot();
      step_sampler(request, b.latents, step, b.denoised, sub ? b.res_prev : history.d1(step),
                   sub ? nullptr : history.d2(step), b.x, stream, noise_stage);
      if (!sub && step + 1 < run_steps && history_count(request.sampler) > 0)
        history.push(b.denoised, floats, stream);
    };
    with_step(step, done_eval, history, advance);
    eval_idx = done_eval + 1;
  }
}

template<class State, class Sync>
void download_result(Result& result, const DitBuffers<State>& b, const Request& request, cudaStream_t stream, Sync sync) {
  const float* src = request.stop_after_step > 0 ? b.denoised : b.x;
  result.video.resize(b.latents.video_floats);
  result.audio.resize(b.latents.floats - b.latents.video_floats);
  gpu::StreamSyncGuard drain(stream);
  CUDA_CHECK(cudaMemcpyAsync(result.video.data(), src, result.video.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  if (!result.audio.empty())
    CUDA_CHECK(cudaMemcpyAsync(result.audio.data(), src + result.video.size(), result.audio.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  sync();
  gpu::sync_download(stream);
  drain.dismiss();
}

void mask_input_at(const Request& request, const Latents& latents, const EvalPoint& eval, const float* x, float* x_in,
                   cudaStream_t stream);

void init_text_tables(Model& model, int n_text, cudaStream_t stream);
void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}
