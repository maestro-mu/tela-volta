#include "models/common/checkpoint.h"

#include "models/common/quantize.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tela::quant {

void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols) {
  constexpr std::size_t k_max_comfy_quant_bytes = 4096;
  constexpr int k_convrot_group_size = 256;
  if (cols <= 0 || (cols % k_convrot_group_size) != 0)
    throw std::runtime_error(std::string(prefix) + ": INT8-ConvRot requires cols > 0 and divisible by 256 (got " +
                             std::to_string(cols) + ")");
  const std::string key = std::string(prefix) + ".comfy_quant";
  if (!st.has(key)) throw std::runtime_error(st.path().string() + ": missing " + key);
  const TensorView& cq = st.at(key);
  if (cq.dtype != Dtype::u8 || cq.shape.size() != 1 || cq.bytes == 0 || cq.bytes > k_max_comfy_quant_bytes)
    throw std::runtime_error(st.path().string() + ": " + key + " must be 1D U8 with 1..4096 bytes");
  std::string raw(cq.bytes, '\0');
  const ByteSource src = st.slice(cq);
  if (src.file) src.file->read_cached(src.offset_bytes, raw.data(), src.bytes);
  else std::memcpy(raw.data(), src.ptr(), src.bytes);

  const nlohmann::json j = nlohmann::json::parse(raw, nullptr, false);
  if (j.is_discarded() || !j.is_object())
    throw std::runtime_error(st.path().string() + ": " + key + " is not a valid JSON object");
  if (!j.contains("format") || !j["format"].is_string())
    throw std::runtime_error(st.path().string() + ": " + key + " missing string 'format'");
  const std::string fmt = j["format"].get<std::string>();
  if (fmt == "asym_w4a8_int8")
    throw std::runtime_error(st.path().string() + ": " + key +
                             " uses unsupported format 'asym_w4a8_int8' (expected 'int8_tensorwise')");
  if (fmt != "int8_tensorwise")
    throw std::runtime_error(st.path().string() + ": " + key + " has unsupported format '" + fmt +
                             "' (expected 'int8_tensorwise')");
  if (!j.contains("convrot") || !j["convrot"].is_boolean() || !j["convrot"].get<bool>())
    throw std::runtime_error(st.path().string() + ": " + key + " requires convrot=true");
  if (!j.contains("convrot_groupsize") || !j["convrot_groupsize"].is_number_integer() ||
      j["convrot_groupsize"].get<std::int64_t>() != k_convrot_group_size)
    throw std::runtime_error(st.path().string() + ": " + key + " requires convrot_groupsize=256");
}

void read_int8_row_scales(const Safetensors& st, std::string_view prefix, int rows, float* dst) {
  if (rows <= 0 || !dst) throw std::invalid_argument("read_int8_row_scales: invalid rows or null dst");
  const std::string key = std::string(prefix) + ".weight_scale";
  if (!st.has(key)) throw std::runtime_error(st.path().string() + ": missing " + key);
  const TensorView& sc = st.at(key);
  if (sc.dtype != Dtype::f32)
    throw std::runtime_error(st.path().string() + ": " + key + " must be F32 (got " + dtype_name(sc.dtype) + ")");

  const bool is_scalar = sc.shape.empty() || (sc.shape.size() == 1 && sc.shape[0] == 1) ||
                         (sc.shape.size() == 2 && sc.shape[0] == 1 && sc.shape[1] == 1);
  const bool is_rowwise = (sc.shape.size() == 1 && sc.shape[0] == rows) ||
                          (sc.shape.size() == 2 && sc.shape[0] == rows && sc.shape[1] == 1);
  if (!is_scalar && !is_rowwise)
    throw std::runtime_error(st.path().string() + ": " + key + " has unsupported shape " + format_shape(sc.shape) +
                             " for rows=" + std::to_string(rows));

  const ByteSource src = st.slice(sc);
  if (is_scalar) {
    float val = 0.0f;
    if (src.file) src.file->read_cached(src.offset_bytes, &val, sizeof(float));
    else std::memcpy(&val, src.ptr(), sizeof(float));
    if (!std::isfinite(val) || val <= 0.0f)
      throw std::runtime_error(st.path().string() + ": " + key + " must be finite and positive");
    std::fill_n(dst, rows, val);
    return;
  }
  if (src.file) src.file->read_cached(src.offset_bytes, dst, std::size_t(rows) * sizeof(float));
  else std::memcpy(dst, src.ptr(), std::size_t(rows) * sizeof(float));
  for (int i = 0; i < rows; ++i) {
    if (!std::isfinite(dst[i]) || dst[i] <= 0.0f)
      throw std::runtime_error(st.path().string() + ": " + key + " contains non-finite or non-positive scale at row " +
                               std::to_string(i));
  }
}

}

namespace tela::checkpoint {

linear::Format linear_format(const Safetensors& file, const std::string& stem, int rows, int cols,
                             Schema policy) {
  const auto& tensor = file.at(stem + ".weight");
  if (is_float_dtype(tensor.dtype)) {
    expect_float(file, stem + ".weight", {rows, cols});
    return linear::Format::bf16;
  }
  expect_tensor(file, stem + ".weight", Dtype::i8, {rows, cols});
  expect_tensor(file, stem + ".weight_scale", Dtype::f32, {rows, 1});
  quant::verify_convrot_256(file, stem, cols);
  if (policy == Schema::convrot) return linear::Format::int8;
  const auto& quant = file.at(stem + ".comfy_quant");
  constexpr std::string_view schema = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
  if (std::string_view(reinterpret_cast<const char*>(quant.data), quant.bytes) != schema)
    throw std::runtime_error("unsupported H3 quantization metadata: " + stem);
  std::vector<float> scales(rows);
  quant::read_int8_row_scales(file, stem, rows, scales.data());
  return linear::Format::int8;
}

}
