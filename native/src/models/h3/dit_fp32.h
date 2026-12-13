#pragma once

#include "models/h3/trajectory.h"

namespace tela::model::dense {

std::unique_ptr<WeightStorage> load(const std::filesystem::path& path, const TrajectoryOptions& options,
                                    Slots& slots, int steps, TrajectoryResult& result, cudaStream_t stream);

}
