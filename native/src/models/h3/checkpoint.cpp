#include "models/h3/checkpoint.h"

#include "core/parse.h"
#include "kernels/linear/compat/w4.h"
#include "models/common/checkpoint.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tela::model::checkpoint {

namespace w4 = linear::compat::w4;

namespace {

bool is_i16e(const Safetensors& file) {
  const auto& meta = file.metadata();
  return meta.contains("format") && meta.at("format") == i16e_format;
}

void check_local_scales(const Safetensors& file, const PackedProjection& p, const std::string& key) {
  constexpr std::size_t k_code_bytes = w4::i16e_group / 2;
  const auto src = file.slice(p.scales);
  std::vector<std::byte> scales(src.bytes);
  file.mapped().read_cached(src.offset_bytes, scales.data(), scales.size());
  for (std::size_t i = 0; i < scales.size(); ++i) {
    if (scales[i] > std::byte{126})
      throw std::runtime_error("I16E: invalid E4M3 scale: " + key);
    if (scales[i] != std::byte{}) continue;
    const auto* group = p.codes.data + i * k_code_bytes;
    if (std::any_of(group, group + k_code_bytes, [](std::byte v) { return v != std::byte{}; }))
      throw std::runtime_error("I16E: nonzero code at zero scale: " + key);
  }
}

}

PackedProjection packed_projection(const Safetensors& file, const lora::Linear& lin) {
  const auto key = detail::strip_diffusion_prefix(lin.key);
  const int n = lin.rows, k = lin.cols;
  if (n <= 0 || k <= 0 || k % w4::group) throw std::runtime_error("W4A16: invalid dimensions: " + key);
  const bool i16e = is_i16e(file);
  const int group = i16e ? w4::i16e_group : w4::group;
  return {expect_tensor(file, key + ".q_weight", Dtype::u8, {n, k / 2}),
          expect_tensor(file, key + ".w_scale", i16e ? Dtype::u8 : Dtype::f16, {n, k / group}),
          expect_tensor(file, key + ".smooth_scale", Dtype::bf16, {k}),
          expect_tensor(file, key + ".lora_down", Dtype::bf16, {w4::rank, k}),
          expect_tensor(file, key + ".lora_up", Dtype::bf16, {n, w4::rank}),
          i16e ? &expect_tensor(file, key + ".global_scale", Dtype::f32, {1}) : nullptr};
}

namespace {

void check_header(const Safetensors& file) {
  const auto& meta = file.metadata();
  if (file.shard_count() != 1 || !file.string_metadata())
    throw std::runtime_error("W4A16: expected one self-contained file with string metadata");
  const bool i16e = is_i16e(file);
  if (i16e && (file.path() != file.mapped().path() || meta.size() != 7 || !meta.contains("walsh_size") ||
               meta.at("walsh_size") != std::to_string(w4::group)))
    throw std::runtime_error("I16E: expected a single file and exact metadata including walsh_size");
  const int group = i16e ? w4::i16e_group : w4::group;
  for (const auto& [key, value] : std::array<std::pair<const char*, std::string>, 6>{{
           {"format", i16e ? std::string(i16e_format) : "tela_w4a4_v1"}, {"self_contained", "true"},
           {"hadamard", "walsh"}, {"symmetric_7", "False"}, {"group_size", std::to_string(group)},
           {"rank", std::to_string(w4::rank)}}})
    if (!meta.contains(key) || meta.at(key) != value)
      throw std::runtime_error(std::string("W4A16: missing or unsupported metadata: ") + key);
  for (const auto& [key, value] : meta) {
    const auto name = parse::ascii_lower(key);
    if (name.find("convrot") != std::string::npos || name.find("basis") != std::string::npos ||
        name.find("lora") != std::string::npos || name == "transform" || name == "rotation")
      throw std::runtime_error("W4A16: incompatible transform: " + key);
  }
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  for (const auto& name : file.names()) {
    const auto src = file.slice(file.at(name));
    spans.emplace_back(src.offset_bytes, src.bytes);
  }
  std::sort(spans.begin(), spans.end());
  std::uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, file.mapped().data(), sizeof(header_bytes));
  auto offset = sizeof(header_bytes) + header_bytes;
  for (auto [begin, bytes] : spans) {
    if (begin != offset) throw std::runtime_error("W4A16: overlapping or discontiguous tensors");
    offset += bytes;
  }
  if (offset != file.mapped().size()) throw std::runtime_error("W4A16: unexpected trailing payload");
}

ProjectionFormats inspect_packed(const Safetensors& file, const H3Linears& linears) {
  check_header(file);
  std::size_t count = 0;
  const auto floating = [&](const std::string& key, std::initializer_list<std::int64_t> shape) {
    expect_float(file, key, shape);
    ++count;
  };
  const auto pair = [&](const lora::Linear& lin) {
    const auto key = detail::strip_diffusion_prefix(lin.key);
    floating(key + ".weight", {lin.rows, lin.cols});
    floating(key + ".bias", {lin.rows});
  };
  floating("adaln_t_table", {curve_rows, curve_dim});
  floating("rope.inv_freq", {rope_freqs});
  floating("final_layer.norm.weight", {hidden});
  floating("token_refiner.final_norm.weight", {hidden});
  for (const auto& lin : linears.head_io()) pair(lin);
  for (const auto& lin : linears.block_adalns()) pair(lin);
  pair(linears.condition());
  for (int i = 0; i < block_count + refiner_block_count; ++i) {
    const auto at = i < block_count ? "blocks." + std::to_string(i) + "." :
                                      "token_refiner.blocks." + std::to_string(i - block_count) + ".";
    floating(at + "norm1.weight", {hidden});
    floating(at + "norm2.weight", {hidden});
    floating(at + "attn.q_norm.weight", {head_dim});
    floating(at + "attn.k_norm.weight", {head_dim});
  }
  for (const auto& lin : linears.refiner_gemms()) {
    const auto key = detail::strip_diffusion_prefix(lin.key);
    if (tela::checkpoint::linear_format(file, key, lin.rows, lin.cols) != linear::Format::int8)
      throw std::runtime_error("W4A16: expected INT8 refiner: " + key);
    count += 3;
  }
  for (const auto& lin : linears.block_gemms()) {
    const auto p = packed_projection(file, lin);
    count += 5;
    if (p.global_scale) {
      check_local_scales(file, p, lin.key);
      ++count;
    } else {
      const auto bias = detail::strip_diffusion_prefix(lin.key) + ".bias";
      if (file.has(bias)) floating(bias, {lin.rows});
    }
  }
  if (count != file.names().size())
    throw std::runtime_error("W4A16: unexpected tensor, LoRA or duplicate transform");
  for (const auto& name : file.names()) {
    if (!is_float_dtype(file.at(name).dtype)) continue;
    const bool positive = name.ends_with("_scale");
    for (float v : read_as<float>(file, name))
      if (!std::isfinite(v) || (positive && v <= 0))
        throw std::runtime_error("W4A16: invalid scale or nonfinite tensor: " + name);
  }
  ProjectionFormats result;
  result.blocks = linear::Format::int4;
  result.refiner.fill(linear::Format::int8);
  result.condition = linear::Format::bf16;
  return result;
}

}

ProjectionFormats stored_formats(const Safetensors& file, const H3Linears& linears) {
  if (!detail::detect_root(file).empty()) throw std::runtime_error("Volta native: expected unprefixed H3 checkpoint");
  const auto& meta = file.metadata();
  if ((meta.contains("format") && meta.at("format").find("w4") != std::string::npos) ||
      std::any_of(file.names().begin(), file.names().end(), [](const auto& key) {
        return key.ends_with(".q_weight") || key.ends_with(".w_scale") || key.ends_with(".smooth_scale") ||
               key.ends_with(".global_scale");
      })) return inspect_packed(file, linears);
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
