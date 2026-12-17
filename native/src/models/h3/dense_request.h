#pragma once

#include "models/h3/dit.h"

namespace tela::model::dense {

inline constexpr int k_max_steps = 1000;
void check_schedule(Sampler sampler, std::span<const float> sigmas);
void check_request(const Request& request, Dtype text_dtype = Dtype::f32);

}
