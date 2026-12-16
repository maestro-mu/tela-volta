#include "gpu/profile.h"
#include "gpu/capability.h"

#include "core/check.h"
#include "core/parse.h"

#include <stdexcept>
#include <type_traits>

namespace tela::gpu {
namespace {

std::string_view label(linear::Format format) { return parse::name_of(linear::format_names, format); }
std::string_view label(linear::Path path) { return parse::name_of(linear::path_names, path); }
std::string_view label(attn::Path path) { return parse::name_of(attn::path_names, path); }

std::string cc_label(int cc) { return std::to_string(cc / 10) + "." + std::to_string(cc % 10); }

template <class T>
T choose(const char* key, const std::optional<T>& override_, T fallback, const Facts& facts) {
  if (!override_) return fallback;
  if (!supported(*override_, facts)) {
    if constexpr (std::is_same_v<T, linear::Format>) {
      if (*override_ == linear::Format::nvfp4) {
        throw std::runtime_error("dit=nvfp4 requires Blackwell (sm_120 RTX 5090 / RTX PRO 6000 or sm_121 DGX Spark; detected " +
                                 cc_label(facts.cc) + "); use --quant dit=w4a8 for INT4 checkpoints or --quant dit=int8");
      }
    }
    if constexpr (std::is_same_v<T, attn::Path>) {
      if (*override_ == attn::Path::mma_fp4) {
        throw std::runtime_error(std::string(key) + "=fp4 requires Blackwell (sm_120 RTX 5090 / RTX PRO 6000 or sm_121 DGX Spark; detected " +
                                 cc_label(facts.cc) + "); use --quant attn=fp8 or --quant attn=int8");
      }
    }
    throw std::runtime_error(std::string(key) + "=" + std::string(label(*override_)) + " is not supported on compute capability " +
                             cc_label(facts.cc));
  }
  return *override_;
}

}

std::string name(const Precision& p) {
  return std::string(label(p.weights)) + "." + std::string(label(p.linear)) + "." + std::string(label(p.dense)) + "." +
         std::string(label(p.sparse));
}

Facts read(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  Facts facts;
  facts.cc = props.major * 10 + props.minor;
  facts.sms = props.multiProcessorCount;
  facts.l2 = props.l2CacheSize > 0 ? std::size_t(props.l2CacheSize) : 0;
  facts.smem_per_sm = props.sharedMemPerMultiprocessor;
  facts.smem = props.sharedMemPerBlockOptin;
  facts.vram = props.totalGlobalMem;
  facts.has_fp8 = facts.cc >= 89;
  facts.has_fp4 = facts.cc == 120 || facts.cc == 121;
  facts.is_integrated = props.integrated != 0;
  return facts;
}

std::string device_name(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  return parse::clean_gpu_name(props.name);
}

bool has_fp4_device(int device) noexcept {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = prop.major * 10 + prop.minor;
  return cc == 120 || cc == 121;
}

// Discrete GDDR/HBM reports half data rate; integrated sm_121 (GB10) reports full LPDDR5X rate.
double dram_peak_gbps(int mem_clock_khz, int bus_bits, bool is_integrated) noexcept {
  return (is_integrated ? 1.0 : 2.0) * double(mem_clock_khz) * 1e3 * (double(bus_bits) / 8.0) / 1e9;
}

attn::Device device(const Facts& facts) { return {.sms = facts.sms, .smem_per_sm = facts.smem_per_sm, .l2 = facts.l2}; }

Profile pick(const Facts& facts, const Overrides& overrides, Build build) {
  require_model(facts, build);
  if (build.volta_pipeline && capability(facts,build).dit_block) {
    const auto format = overrides.weights.value_or(linear::Format::int8);
    const auto path = overrides.linear.value_or(linear::Path::base);
    pick_block(facts, build, {.storage = format, .path = path});
    if (overrides.dense || overrides.sparse ||
        overrides.residency.value_or(Residency::keep)!=Residency::keep)
      throw std::runtime_error("Volta native requires W4A16/W8A16/W16A16, compatibility Dense attention and residency=keep");
    return {.facts=facts,.support=Support::untested,
            .precision={format,path,attn::Path::mma_int8,attn::Path::mma_int8},
            .residency=overrides.residency.value_or(Residency::keep),.fp32_state=true};
  }
  const bool tested = facts.cc == 86 || facts.cc == 89 || facts.has_fp4;
  Profile profile{.facts = facts, .support = tested ? Support::tested : Support::untested};
  Precision& p = profile.precision;
  p.weights = choose("weights", overrides.weights, linear::Format::int8, facts);
  const linear::Path default_linear = p.weights == linear::Format::int4 ? linear::Path::w4a8 : linear::Path::base;
  p.linear = choose("linear", overrides.linear, default_linear, facts);
  if (!supported(p.weights, p.linear, facts)) {
    if (p.weights == linear::Format::int4 && p.linear == linear::Path::base) {
      throw std::runtime_error("dit=w4a4 is unsupported on compute capability " + cc_label(facts.cc) +
                               " (s4x4 MMA removed on sm_90+); use --quant dit=w4a8 for INT4 checkpoints or --quant dit=int8");
    }
    throw std::runtime_error("dit=" + std::string(label(p.weights)) + " with linear=" + std::string(label(p.linear)) +
                             " is unsupported on compute capability " + cc_label(facts.cc));
  }
  p.dense = choose("attn-dense", overrides.dense, facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8, facts);
  p.sparse = choose("attn-sparse", overrides.sparse, facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8, facts);
  profile.residency = overrides.residency.value_or(Residency::keep);
  return profile;
}

Profile pick(const Facts& facts, const Overrides& overrides) {
  return pick(facts, overrides, compiled_backends());
}

bool supported(linear::Format format, const Facts& facts) {
  if (facts.cc < 80) return false;
  return format != linear::Format::nvfp4 || facts.has_fp4;
}
bool supported(linear::Path path, const Facts& facts) { return path == linear::Path::w4a16 ? facts.cc == 70 : facts.cc >= 80; }
bool supported(linear::Format format, linear::Path path, const Facts& facts) {
  if (path == linear::Path::w4a16) return facts.cc == 70 && format == linear::Format::int4;
  if (facts.cc < 80) return false;
  if (format == linear::Format::nvfp4)
    return (path == linear::Path::base || path == linear::Path::w4a8) && facts.has_fp4;
  return !(format == linear::Format::int4 && path == linear::Path::base && facts.cc >= 90);
}
bool supported(attn::Path path, const Facts& facts) {
  if (facts.cc < 80) return false;
  if (path == attn::Path::mma_fp8) return facts.has_fp8;
  if (path == attn::Path::mma_fp4) return facts.has_fp4;
  return true;
}

}
