#pragma once

#include "models/h3/pipeline/internal.h"

namespace tela::models::h3 {

void write_text(const std::string& text);
std::vector<lora::File> effective_loras(const model::Options& options, bool dwd_has_dit);
std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply);
plan::Settings effective_attention(const model::Options& options);
void check_files(const model::Options& opts, bool check_render_inputs = false);
model::Options resolve_options(model::Options options, bool query_gpu = true, bool emit_log = true);
model::W4A4LoadOptions make_w4a4_opts(const model::Options& o, const std::filesystem::path& overlay,
                                      model::CalibrateProgress on_cal = {});
model::CalibrateProgress make_calibrate_cb(tela_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           const char* quant, std::size_t vram_budget, cudaStream_t stream,
                                           std::string fallback_label);
std::unique_ptr<model::RefLora> open_ref_lora(const model::Options& options);
void warn_multistage_sampler_compat(const model::Options& opts, const model::Weights& weights);
void log_head_config(const ConfigurePlan& plan, const model::Options& opts, const model::Weights& weights);
void validate_options(const engine::Options& common);
void quantize_model(const engine::Options& common, const std::filesystem::path& out_path, cudaStream_t stream,
                    tela_progress_fn fn, void* ctx);

}
