#pragma once

#include "kernels/attn/compat/component.h"

namespace tela::attn::compat {

__device__ inline unsigned* scale_summary(Execution e) {
  return e.memory.scaled + e.shape.batches * (e.shape.heads + e.shape.kv_heads);
}

__device__ inline bool scaled(Execution e, int batch, int head) {
  const int kv = head / (e.shape.heads / e.shape.kv_heads);
  return e.memory.scaled[batch * e.shape.heads + head] ||
      e.memory.scaled[e.shape.batches * e.shape.heads + batch * e.shape.kv_heads + kv];
}

__device__ inline void quality(Execution e, Admission code) {
  if (e.policy == NumericPolicy::strict) atomicOr(e.admission, unsigned(code));
  else if (e.policy == NumericPolicy::diagnostic) atomicOr(e.warnings, unsigned(code));
}

__device__ inline int exponent(float peak) {
  int e = 0;
  if (isfinite(peak) && (peak > k_operand_peak || (peak > 0.f && peak < 0x1p-10f))) {
    frexpf(peak, &e);
    e -= k_operand_exponent;
  }
  return e;
}

template<bool diagnostics>
__device__ inline void store_value_scale(Execution e, int group, float peak, int shift) {
  e.memory.ve[group] = shift;
  if constexpr (diagnostics) e.memory.v_peak[group] = peak;
  if (shift) atomicOr(scale_summary(e) + 1, 1u);
}

template<bool diagnostics>
__device__ inline __half narrow(float value, int shift, Execution e, bool relative = true) {
  const auto half = __float2half_rn(ldexpf(value, -shift));
  const float restored = ldexpf(__half2float(half), shift);
  if (!isfinite(__half2float(half)) || !isfinite(restored)) atomicOr(e.admission, unsigned(arithmetic_overflow));
  if constexpr (diagnostics)
    if (isfinite(value) && value != 0 &&
        (!isfinite(restored) || (relative && fabs((double(restored) - double(value)) / double(value)) > 0x1p-10)))
      quality(e, conversion_loss);
  return half;
}

}
