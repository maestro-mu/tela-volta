#include "models/qwen3vl/qwen3vl.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <stdexcept>

namespace tela::text_encoder::detail {

EmbedMeta read_embed_meta(const Safetensors& checkpoint) {
  const std::string base = checkpoint.has("model.language_model.embed_tokens.weight") ? "model.language_model.embed_tokens"
                                                                                      : "model.embed_tokens";
  const TensorView& tv = checkpoint.at(base + ".weight");
  if ((tv.dtype != Dtype::bf16 && tv.dtype != Dtype::i8) || tv.shape.size() != 2 || tv.shape[1] <= 0 ||
      (tv.shape[1] % 256) != 0) {
    throw std::runtime_error("text encoder: " + base + ".weight must be BF16 or I8 [*, hidden%256==0], got " +
                             std::string(dtype_name(tv.dtype)));
  }
  const ByteSource sl = checkpoint.slice(tv);
  if (!sl.file) throw std::runtime_error("text encoder: " + base + ".weight not backed by checkpoint file");
  EmbedMeta out;
  out.dtype = tv.dtype;
  out.shard_path = sl.file->path();
  out.offset_bytes = sl.offset_bytes;
  out.vocab_rows = static_cast<std::size_t>(tv.shape[0]);
  out.hidden = int(tv.shape[1]);
  if (tv.dtype == Dtype::i8) {
    const std::string cq_key = base + ".comfy_quant";
    if (checkpoint.has(cq_key)) {
      const TensorView& cq = checkpoint.at(cq_key);
      const auto* p = reinterpret_cast<const char*>(cq.data);
      const auto cq_json = nlohmann::json::parse(p, p + cq.bytes, nullptr, false);
      if (cq_json.is_object() && cq_json.value("convrot", false)) {
        throw std::runtime_error(
            "text_encoder: embed_tokens uses unsupported ComfyUI convrot-256 int8 rotation; "
            "use official BF16 or a canonical tela W4A8/NVFP4 checkpoint (see issue #99)");
      }
    }
    const TensorView& sv = checkpoint.at(base + ".weight_scale");
    const bool is_scalar = sv.bytes == sizeof(float) &&
                           (sv.shape.empty() || (sv.shape.size() == 1 && sv.shape[0] == 1) ||
                            (sv.shape.size() == 2 && sv.shape[0] == 1 && sv.shape[1] == 1));
    const bool is_per_row = (sv.shape.size() == 1 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows) ||
                            (sv.shape.size() == 2 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows &&
                             sv.shape[1] == 1);
    if (sv.dtype != Dtype::f32 || (!is_scalar && !is_per_row)) {
      throw std::runtime_error("text encoder: " + base + ".weight_scale must be scalar or per-row F32 [" +
                               std::to_string(out.vocab_rows) + "] / [" + std::to_string(out.vocab_rows) + ", 1]");
    }
    if (is_scalar) {
      float s = 0.0f;
      std::memcpy(&s, sv.data, sizeof(s));
      out.scales.assign(out.vocab_rows, s);
    } else {
      out.scales.resize(out.vocab_rows);
      std::memcpy(out.scales.data(), sv.data, out.vocab_rows * sizeof(float));
    }
  }
  return out;
}

void dequant_embed_int8(const std::int8_t* src, float scale, __nv_bfloat16* dst, int cols) {
  for (int c = 0; c < cols; ++c) dst[c] = f32_to_bf16(static_cast<float>(src[c]) * scale);
}

}
