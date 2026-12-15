#pragma once
namespace rb {
using namespace tela::attn::compat;

__global__ void value_peaks(Execution e, float* partial) {
  __shared__ float scratch[4];
  float peak = 0;
  for (int r = blockIdx.x; r < e.keys; r += gridDim.x) {
    const int i = (r*gridDim.y + blockIdx.y)*128+threadIdx.x;
    peak = fmaxf(peak,fabsf(e.memory.v[i]));
  }
  peak = tela::kernels::block_reduce_max<128>(peak,scratch);
  if (!threadIdx.x) partial[blockIdx.y*128+blockIdx.x] = peak;
}

template<bool diagnostics>
__global__ void value_scale(Execution e, const float* partial) {
  __shared__ float scratch[4];
  const int h = blockIdx.x;
  const float peak = tela::kernels::block_reduce_max<128>(partial[h*128+threadIdx.x],scratch);
  if (!threadIdx.x) {
    const int shift = exponent(peak);
    e.memory.ve[h] = shift;
    if constexpr (diagnostics) e.memory.v_peak[h] = peak;
    if (shift) atomicOr(scale_summary(e)+1,1u);
  }
}

template<bool diagnostics>
__global__ void pack_values(Execution e, const int* map) {
  const int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const int from = map ? map[h*e.keys+r] : r;
  const float v = e.memory.v[(from*gridDim.y+h)*128+j];
  const int shift = e.memory.ve[h];
  const auto half = narrow<diagnostics>(v,shift,e);
  e.memory.half_v[(r*gridDim.y+h)*128+j] = half;
  if constexpr (diagnostics) {
    const double restored = ldexp(double(__half2float(half)),shift);
    if (fabs(double(v)-restored) > .001) quality(e,precision_loss);
  }
}

__global__ void restore_scatter(Execution e, const int* inverse, float* y, float* ln, const int* fail) {
  const int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const int base = h*e.keys, from = inverse[base+r];
  if (*fail || from < 0 || from >= e.keys) {
    if (!j) atomicOr(e.admission,unsigned(arithmetic_overflow));
    return;
  }
  const float x = e.memory.out[(from*gridDim.y+h)*128+j];
  const int shift = e.memory.ve[h];
  const float value = shift ? ldexpf(x,shift) : x;
  if (!isfinite(value)) atomicOr(e.admission,unsigned(arithmetic_overflow));
  y[(r*gridDim.y+h)*128+j] = value;
  if (!j) ln[base+r] = e.lse[base+from];
}

__global__ void invalidate(Execution e, float* y, float* ln) {
  if (*e.admission == success) return;
  const int count = e.keys*e.shape.heads;
  for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < count*128; i += gridDim.x*blockDim.x) {
    y[i] = CUDART_NAN_F;
    if (i < count) ln[i] = CUDART_NAN_F;
  }
}

__global__ void unpack(int rows, const int* map, const float* y, const float* ln, float* out, float* lse) {
  const int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const int from = map[h*rows+r];
  out[(r*gridDim.y+h)*128+j] = y[(from*gridDim.y+h)*128+j];
  if (!j) lse[h*rows+r] = ln[h*rows+from];
}
}  // namespace rb
