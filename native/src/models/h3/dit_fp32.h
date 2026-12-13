#pragma once

#include "models/h3/trajectory.h"
#include "models/h3/dit_sampler_internal.h"

namespace tela::model::dense {

std::unique_ptr<DitModel<float>> load(const std::filesystem::path& path, const TrajectoryOptions& options,
                                       Slots slots, int steps, TrajectoryResult& result, cudaStream_t stream,
                                       const detail::DitShape& shape = {});

}
