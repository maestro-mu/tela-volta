#pragma once

#include "models/h3/options.h"

namespace tela::models::h3::volta {

model::Options resolve_options(const engine::Options& common);
void check_inputs(const tela_inputs& in, const model::Options& options);
void prepare_request(model::Request& request, const model::Options& options, float cfg_scale);

}
