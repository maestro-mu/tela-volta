#include "engine/engine_internal.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/h3/codecopsd.h"
#include "models/h3/pipeline.h"
#include "models/h3/refmod.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/relayvsr/pipeline.h"
#include "models/seedvr2/pipeline.h"

#include <stdexcept>

namespace tela::engine {

std::optional<float> parse_refmod_retention(std::string_view text) {
  return refmod::parse_retention_preset(text);
}

namespace detail {

std::span<const Family> builtin_families() {
  static const Family k_families[] = {
      models::h3::family(),
#if !defined(TELA_H3_ONLY)
      models::seedvr2::family(),
      models::relayvsr::family(),
#endif
  };
  return k_families;
}

}

#if defined(TELA_H3_ONLY)
bool codec_gazer_available() { return false; }

RefModSummary build_refmod(const RefModBuild&) {
  throw std::runtime_error("Volta native: RefMod build is not supported");
}

bool detail::try_quantize_encoder(const Options&, const std::filesystem::path&, cudaStream_t, tela_progress_fn, void*) {
  throw std::runtime_error("Volta native: quantization export is not supported");
}
#else
bool codec_gazer_available() {
  return has_codec_gazer();
}

RefModSummary build_refmod(const RefModBuild& req) {
  return refmod::build_bundle(req);
}

bool detail::try_quantize_encoder(const Options& opts, const std::filesystem::path& out_path,
                                  cudaStream_t stream, tela_progress_fn, void*) {
  const Safetensors probe(opts.checkpoint);
  if (!text_encoder::is_qwen3vl_checkpoint(probe)) return false;
  if (opts.quantize_format != linear::Format::int4 && opts.quantize_format != linear::Format::nvfp4)
    throw std::runtime_error("tela quantize: Qwen-VL text encoder supports --format int4 or --format nvfp4");
  if (!opts.loras.empty())
    throw std::runtime_error("tela quantize: --lora is not supported for Qwen-VL text encoders");
  if (opts.quantize_format == linear::Format::nvfp4) {
    const int hadamard = opts.is_nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
    text_encoder::export_nvfp4(opts.checkpoint, out_path, stream, hadamard, true);
  } else {
    text_encoder::W4A8ExportOptions w4a8_opts;
    w4a8_opts.act_scales = opts.act_scales;
    w4a8_opts.hessians_dir = opts.hessians;
    text_encoder::export_w4a8(opts.checkpoint, out_path, stream, w4a8_opts);
  }
  return true;
}
#endif

}
