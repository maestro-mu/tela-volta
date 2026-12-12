#include "models/h3/dit_io.h"

#include "core/check.h"
#include "models/h3/dit.h"
#include "models/h3/kernels/dit_embed.h"

#include <algorithm>
#include <type_traits>

namespace tela::model {

void require_audio_stream(bool available) {
  if (!available)
    throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
}


template<class State>
void embed_layout_inputs(const HeadIoWeights& w, const InputBuffers<State>& b, const Request& request,
                         float sigma, const float* x, cudaStream_t stream) {
  const auto& layout = request.active_layout(sigma);
  constexpr bool rounded=std::is_same_v<State,__nv_bfloat16>;
  const float sigma_v = rounded ? std::max(sigma, 1e-6f) : sigma;
  const float carry = request.audio_scale == 1.f ? 1.f :
      shift_sigma(sigma_v, request.shift_video, request.shift_audio) / sigma_v;
  embed::patchify(x, request.video_t, request.video_h, request.video_w, b.video_rows, stream, rounded);
  if (request.audio_t > 0)
    embed::pack_audio(x + b.video_floats, request.audio_t, carry, b.audio_rows, stream, rounded);
  int cond_video = request.use_no_kf_layout(sigma) ? request.cond_video_no_kf_rows : 0, cond_audio = 0;
  for (const auto& segment : layout.segments) {
    const int n = segment.end - segment.begin;
    State* to = b.h + std::size_t(layout.engine_row[segment.begin]) * hidden;
    switch (segment.kind) {
      case layout::Kind::text:
        CUDA_CHECK(cudaMemcpyAsync(to, b.text, std::size_t(n) * hidden * sizeof(State), cudaMemcpyDeviceToDevice, stream));
        break;
      case layout::Kind::cond:
      case layout::Kind::ref_img:
        embed::project(b.cond_video + std::size_t(cond_video) * video_in, n, video_in,
                       w.video_patch, w.video_patch_bias, to, stream);
        cond_video += n;
        break;
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio:
        require_audio_stream(w.audio_patch != nullptr);
        embed::project(b.cond_audio + std::size_t(cond_audio) * audio_in, n, audio_in,
                       w.audio_patch, w.audio_patch_bias, to, stream);
        cond_audio += n;
        break;
      case layout::Kind::audio:
        require_audio_stream(w.audio_patch != nullptr);
        embed::project(b.audio_rows, n, audio_in, w.audio_patch, w.audio_patch_bias, to, stream);
        break;
      case layout::Kind::video:
        embed::project(b.video_rows, n, video_in, w.video_patch, w.video_patch_bias, to, stream);
        break;
    }
  }
}

template<class State>
void project_output(const Request& request, float sigma, layout::Kind kind, const State* h,
                    const __nv_bfloat16* norm, const float* modulation, int timestep, HeadView head,
                    float* rows, cudaStream_t stream, const std::int32_t* row_t) {
  const auto segment = layout::output_segment(request.active_layout(sigma), kind);
  const float* shift = row_t ? modulation : modulation + std::size_t(timestep) * 2 * hidden;
  if constexpr (std::is_same_v<State, float>) {
    if (row_t) throw std::runtime_error("FP32 head: per-row timestep is unsupported");
    embed::run_head(h + std::size_t(segment.begin) * hidden, segment.end - segment.begin, norm, eps,
                    shift, shift + hidden, head.weight, head.bias, kind == layout::Kind::video ? video_in : audio_in,
                    rows, stream);
  } else {
    embed::run_head(h + std::size_t(segment.begin) * hidden, segment.end - segment.begin, norm, eps,
                    shift, shift + hidden, head.weight, head.bias, kind == layout::Kind::video ? video_in : audio_in,
                    rows, stream, row_t);
  }
}

template void embed_layout_inputs(const HeadIoWeights&, const InputBuffers<float>&, const Request&, float,
                                  const float*, cudaStream_t);
template void embed_layout_inputs(const HeadIoWeights&, const InputBuffers<__nv_bfloat16>&, const Request&, float,
                                  const float*, cudaStream_t);
template void project_output(const Request&, float, layout::Kind, const float*, const __nv_bfloat16*, const float*,
                             int, HeadView, float*, cudaStream_t, const std::int32_t*);
template void project_output(const Request&, float, layout::Kind, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
                             int, HeadView, float*, cudaStream_t, const std::int32_t*);

}
