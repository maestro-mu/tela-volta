#pragma once

#include "models/h3/layout.h"
#include "models/h3/step_head.h"

namespace tela::model {

struct Request;
struct HeadIoWeights;

void require_audio_stream(bool available);

template<class State>
struct InputBuffers {
  State* h = nullptr;
  const State* text = nullptr;
  const float *cond_video = nullptr, *cond_audio = nullptr;
  float *video_rows = nullptr, *audio_rows = nullptr;
  std::size_t video_floats = 0;
};

template<class State>
void embed_layout_inputs(const HeadIoWeights& weights, const InputBuffers<State>& buffers, const Request& request,
                         float sigma, const float* x, cudaStream_t stream);

template<class State>
void project_output(const Request& request, float sigma, layout::Kind kind, const State* h,
                    const __nv_bfloat16* norm, const float* modulation, int timestep, HeadView head,
                    float* rows, cudaStream_t stream, const std::int32_t* row_t = nullptr);

}
