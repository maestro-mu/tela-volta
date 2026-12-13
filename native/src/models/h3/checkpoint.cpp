#include "models/h3/checkpoint.h"

#include "models/common/checkpoint.h"

#include <charconv>
#include <stdexcept>

namespace tela::model::checkpoint {

ProjectionFormats stored_formats(const Safetensors& file, const H3Linears& linears) {
  if (!detail::detect_root(file).empty()) throw std::runtime_error("Volta native: expected unprefixed H3 checkpoint");
  for (const auto& name : file.names()) {
    for (const auto& [prefix, limit] : std::array<std::pair<std::string_view, int>, 2>{{
             {"blocks.", block_count}, {"token_refiner.blocks.", refiner_block_count}}}) {
      if (!name.starts_with(prefix)) continue;
      const auto* begin = name.data() + prefix.size();
      const auto* end = name.data() + name.size();
      int index = 0;
      const auto parsed = std::from_chars(begin, end, index);
      if (parsed.ec != std::errc{} || parsed.ptr == end || *parsed.ptr != '.' || index < 0 || index >= limit ||
          *begin == '-' || (*begin == '0' && parsed.ptr != begin + 1))
        throw std::runtime_error("Volta native: extra or invalid checkpoint block: " + name);
    }
    if (name.find("lora_") != std::string::npos || name.find("basis_proj") != std::string::npos ||
        name.starts_with(detail::root) || name.starts_with("diffusion_model."))
      throw std::runtime_error("Volta native: unsupported checkpoint schema: " + name);
  }
  const auto format = [&](const lora::Linear& lin) {
    const auto key = detail::strip_diffusion_prefix(lin.key);
    const auto stored = tela::checkpoint::linear_format(file, key, lin.rows, lin.cols);
    if (file.has(key + ".bias")) expect_float(file, key + ".bias", {lin.rows});
    if (stored == linear::Format::bf16 && (file.has(key + ".weight_scale") || file.has(key + ".comfy_quant")))
      throw std::runtime_error("Volta native: unexpected quantization metadata: " + key);
    return stored;
  };
  const auto uniform = [&](std::span<const lora::Linear> group) {
    const auto stored = format(group.front());
    for (const auto& lin : group.subspan(1))
      if (format(lin) != stored) throw std::runtime_error("Volta native: mixed block projection formats: " + lin.key);
    return stored;
  };
  ProjectionFormats plan;
  plan.blocks = uniform(linears.block_gemms());
  for (int i = 0; i < refiner_block_count; ++i)
    plan.refiner[i] = uniform(linears.refiner_gemms().subspan(std::size_t(i) * 4, 4));
  plan.condition = format(linears.condition());
  return plan;
}

std::vector<float> adaln_bias(const Safetensors& file, const std::string& key, std::int64_t count) {
  expect_float(file, key, {count});
  auto values = read_as<float>(file, key);
  for (auto& value : values) value = __bfloat162float(__float2bfloat16_rn(value));
  return values;
}

}
