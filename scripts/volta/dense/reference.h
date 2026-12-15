#pragma once
#include "kernels/attn/compat/component.h"
#include <cublas_v2.h>

struct Operand {
  const float* raw;
  const __half* half;
  const int* exponents;
};
struct Reference {
  double *q, *k, *v, *score, *out, *lse;
};
inline constexpr int chunk = 1024;
void dense_reference(cublasHandle_t, cudaStream_t, Operand, Operand, Operand, Reference, int, int, int, bool);
