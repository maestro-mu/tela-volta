#pragma once

#include "models/h3/pipeline/internal.h"
#include "models/h3/trajectory.h"

namespace tela::models::h3::volta {

model::Options resolve_options(const engine::Options& common);
void check_inputs(const tela_inputs& in, const model::Options& options);
void prepare_request(RenderState& s, const model::Options& options);
void run_conditioning_and_pack(const model::Options& opts, std::uint64_t generation, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out,
                               Clock::time_point start);
model::dense::TrajectoryResult run_dit(const model::Options& opts, RenderState& s, cudaStream_t stream,
                                       engine::RenderResult& out);

}
