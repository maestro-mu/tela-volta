#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tela::linear::compat {

__device__ inline float power_scale(float value, int exponent) {
  if (exponent >= -126 && exponent <= 127)
    return __fmul_rn(value, __uint_as_float(std::uint32_t(exponent + 127) << 23));
  return scalbnf(value, exponent);
}

}
