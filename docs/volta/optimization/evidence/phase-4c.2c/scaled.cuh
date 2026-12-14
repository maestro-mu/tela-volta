#pragma once
#include "mask.cuh"
#include "summary.cuh"
#include "kernels/attn/compat/numeric.cuh"
#include "kernels/common/reduce.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "shared.inc"

namespace spark {
using namespace tela::attn::compat;
using tela::kernels::block_reduce_sum;
using tela::kernels::block_reduce_max;
using experiment::FloatSparse;

struct Representatives {
  const double *kv, *bias;
  __half* converted;
  float* offset;
  int* shifts;
  double4* errors;
  int tiles, width;
};

struct Routing {
  const int *ids, *counts;
  int tiles;
  unsigned* written;  // exact CTA count per head and path
};

// Post-transform FP32 inputs only. Invalid elements are neutralized before MMA.
__global__ void validate(float* fp, int count, unsigned* status) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
    if (!isfinite(fp[i])) {
      atomicOr(status, unsigned(nonfinite_input));
      fp[i] = 0;
    }
  }
}

template<bool diagnostics>
__global__ void convert(Execution e, Representatives s) {
  __shared__ double scratch[4];
  const int id = blockIdx.x, h = id / s.width, col = id % s.width;
  const int at = id * 128 + threadIdx.x, size = e.shape.heads * s.width * 128;
  if (col >= s.tiles) {
    s.converted[at] = s.converted[at + size] = __float2half_rn(0);
    if (!threadIdx.x) { s.shifts[id] = 0; s.offset[id] = 0; }
    return;
  }
  double k = s.kv[at], v = s.kv[at + size], b = s.bias[id];
  if (!isfinite(k) || !isfinite(v) || !isfinite(b)) {
    atomicOr(e.admission, unsigned(nonfinite_input));
    k = v = b = 0;
  }
  if (fabs(k) > FLT_MAX || fabs(v) > FLT_MAX || fabs(b) > FLT_MAX) {
    atomicOr(e.admission, unsigned(arithmetic_overflow));
    k = v = b = 0;
  }
  const double peak = block_reduce_max<128>(fabs(k), scratch);
  int ks = 0;
  if (peak > k_operand_peak || (peak > 0 && peak < 0x1p-10)) {
    frexp(peak, &ks);
    ks -= k_operand_exponent;
  }
  const int vs = e.memory.ve[h];
  const __half kh = __double2half(ldexp(k, -ks)), vh = __double2half(ldexp(v, -vs));
  const double kr = ldexp(double(__half2float(kh)), ks), vr = ldexp(double(__half2float(vh)), vs);
  if (!isfinite(float(kr)) || !isfinite(float(vr))) atomicOr(e.admission, unsigned(arithmetic_overflow));
  s.converted[at] = kh;
  s.converted[at + size] = vh;
  if (!threadIdx.x) {
    s.shifts[id] = ks;
    s.offset[id] = float(b);  // Computed from original FP64 K, no scale on the bias.
  }
  if constexpr (diagnostics) {
    const double norm = sqrt(block_reduce_sum<128>(kr * kr, scratch));
    const double error = sqrt(block_reduce_sum<128>((k-kr)*(k-kr), scratch));
    if (v && fabs((vr-v)/v) > 0x1p-10) quality(e, conversion_loss);
    if (fabs(vr-v) > .001) quality(e, precision_loss);
    if (!threadIdx.x)
      s.errors[id] = {norm + error, error, fabs(b-double(float(b))), fabs(b)};
  }
}

// Same envelope and thresholds as Dense. Include rounding of the additive log bias.
__global__ void summary_budget(Execution e, Representatives s) {
  __shared__ double scratch[4];
  const int h = blockIdx.x;
  double norm = 0, error = 0, bias = 0, magnitude = 0;
  for (int t = threadIdx.x; t < s.tiles; t += 128) {
    const auto x = s.errors[h*s.width+t];
    norm = fmax(norm, x.x);
    error = fmax(error, x.y);
    bias = fmax(bias, x.z);
    magnitude = fmax(magnitude, x.w);
  }
  norm = block_reduce_max<128>(norm, scratch);
  error = block_reduce_max<128>(error, scratch);
  bias = block_reduce_max<128>(bias, scratch);
  magnitude = block_reduce_max<128>(magnitude, scratch);
  for (int r = threadIdx.x; r < e.keys; r += 128) {
    const auto q = e.memory.q_error[r*e.shape.heads+h];
    constexpr double u = 0x1p-24, gamma = 128*u/(1-128*u);
    const double bound = (q.x+q.y)*norm*e.scale+magnitude;
    const double dz = (q.y*norm+q.x*error+(gamma+0x1p-22)*q.x*norm)*e.scale + bias + u*bound;
    if (bound > FLT_MAX && e.policy == NumericPolicy::strict)
      atomicOr(e.admission, unsigned(arithmetic_overflow));
    else if (bound > FLT_MAX || dz > .01 || dz*e.memory.v_peak[h] > .05)
      quality(e, precision_loss);
  }
}

__global__ void verify_shifts(Execution e, Representatives s, const int* expected, bool add) {
  const int count = e.keys*e.shape.heads;
  const int n = 2*count+e.shape.heads;
  for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n+(add ? e.shape.heads*s.width : 0);
       i += gridDim.x*blockDim.x) {
    const int shift = i < count ? e.memory.qe[i] : i < 2*count ? e.memory.ke[i-count] :
                      i < n ? e.memory.ve[i-2*count] : s.shifts[i-n];
    if (expected[i] != shift) atomicOr(e.admission, unsigned(invalid_metadata));
  }
}

__device__ __forceinline__ float restore_score(float dot, float scale, int shift, unsigned* status) {
  int power;
  const float m = frexpf(scale, &power);
  const float z = ldexpf(dot*m, shift+power);
  if (!isfinite(z)) {
    atomicOr(status, unsigned(arithmetic_overflow));
    return 0;
  }
  return z;
}

__global__ __launch_bounds__(128, 1) void fast(FloatSparse::DirectParams p, Execution e, Routing map) {
  if (scaled(e, 0, blockIdx.y)) return;
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<FloatSparse::SharedStorage*>(storage);
  FloatSparse{}.operator()<true>(p, shared);
  const int row = int(blockIdx.x)*64+threadIdx.x;
  if (threadIdx.x < 64 && row < e.keys)
    e.lse[blockIdx.y*e.keys+row] = shared.mi[threadIdx.x]*0.6931471805599453f + logf(shared.s_prime[threadIdx.x]);
  if (!threadIdx.x) atomicAdd(map.written+blockIdx.y, 1u);
}

// Like compat::semantic, the diagnostic shadow of a fast head never writes O/LSE.
template<bool diagnostics>
__global__ __launch_bounds__(128, 1) void selected(Execution e, Routing map, float* relative) {
  const int h = blockIdx.y, heads = e.shape.heads, row0 = blockIdx.x*64;
  const bool owner = scaled(e, 0, h);
  if (!diagnostics && !owner) return;
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<Storage*>(storage);
  __shared__ float probability_error[64];
  const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
  const int stride = heads*128, queries = min(64, e.keys-row0);
  const int start = row0*stride+h*128, id = h*map.tiles+blockIdx.x;
  const cutlass::MatrixCoord tile{warp % QK::Mma::WarpCount::kM, warp / QK::Mma::WarpCount::kM};
  if (tid < 64) { shared.mi[tid] = -CUDART_INF_F; shared.s_prime[tid] = 0; probability_error[tid] = 0; }
  PV::Mma::FragmentC output;
  output.clear();
  for (int j = 0; j < map.counts[id]; ++j) {
    const int first = map.ids[id*map.tiles+j]*64, keys = min(64, e.keys-first);
    const int k0 = first*stride+h*128;
    __syncthreads();
    QK::IteratorA q(QK::IteratorA::Params(QK::MmaCore::LayoutA(stride)),
        reinterpret_cast<cutlass::half_t*>(e.memory.half_q)+start, {queries,128}, tid, {0,0});
    QK::IteratorB k(QK::IteratorB::Params(QK::MmaCore::LayoutB(stride)),
        reinterpret_cast<cutlass::half_t*>(e.memory.half_k)+k0, {128,keys}, tid, {0,0});
    QK::Mma mma(shared.mm0, tid, warp, lane);
    QK::Mma::FragmentC score;
    score.clear();
    mma((128+QK::Mma::Shape::kK-1)/QK::Mma::Shape::kK, score, q, k, score);
    __syncthreads();
    auto offset = QueryIterator::get_lane_offset(lane, warp, tile);
    QueryIterator::iterateRows(offset, [&](int) {}, [&](int r, int col, int i) {
      score[i] = r < queries && col < keys ?
          restore_score(score[i], e.scale, e.memory.qe[(row0+r)*heads+h]+e.memory.ke[(first+col)*heads+h],
                        e.admission) : -CUDART_INF_F;
    }, [&](int) {});
    softmax<diagnostics>(score, output, shared, probability_error, tile);
    QK::B2bGemm::accumToSmem(shared.after_mm0.si, score, lane, tile);
    __syncthreads();
    PV::Mma::IteratorB v(PV::Mma::IteratorB::Params(PV::LayoutB(stride)),
        reinterpret_cast<cutlass::half_t*>(e.memory.half_v)+k0, {keys,128}, tid, {0,0});
    PV::Mma pv(shared.after_mm0.si.accum_ref(), shared.after_mm0.mm1.operand_B_ref(), tid, warp, lane);
    pv.set_prologue_done(false);
    pv((keys+PV::Mma::Shape::kK-1)/PV::Mma::Shape::kK, output, v, output);
    __syncthreads();
  }
  if (owner) {
    if (!tid) atomicAdd(map.written+heads+h, 1u);
    auto offset = ValueIterator::get_lane_offset(lane, warp, tile);
    ValueIterator::iterateRows(offset, [&](int) {}, [&](int r, int col, int i) {
      if (r < queries) e.memory.out[start+r*stride+col] = output[i]/shared.s_prime[r];
    }, [&](int) {});
  }
  if (tid < queries) {
    const int item = h*e.keys+row0+tid;
    const float sum = shared.s_prime[tid];
    if (!(sum > 0) || !isfinite(sum)) atomicOr(e.admission, unsigned(arithmetic_overflow));
    if (owner) e.lse[item] = shared.mi[tid]+logf(sum);
    if constexpr (diagnostics) {
      relative[item] = probability_error[tid]/sum;
      if (double(probability_error[tid])/sum*e.memory.v_peak[h] > .01) quality(e, precision_loss);
    }
  }
}

// Unlike Dense, even semantic heads still hold scaled V at this boundary.
__global__ void restore_values(Execution e) {
  const int h = blockIdx.y, shift = e.memory.ve[h];
  if (!shift) return;
  for (int row = blockIdx.x; row < e.keys; row += gridDim.x) {
    float& x = e.memory.out[(row*e.shape.heads+h)*128+threadIdx.x];
    x = ldexpf(x, shift);
  }
}

__global__ void check_result(Execution e, Routing map) {
  const int entries = e.keys*e.shape.heads;
  for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < entries*128; i += gridDim.x*blockDim.x) {
    if (!isfinite(e.memory.out[i]) || (i < entries && !isfinite(e.lse[i])))
      atomicOr(e.admission, unsigned(arithmetic_overflow));
    if (i < e.shape.heads) {
      const bool qk = scaled(e, 0, i);
      if (map.written[i] != (qk ? 0 : map.tiles) ||
          map.written[i+e.shape.heads] != (qk ? map.tiles : 0))
        atomicOr(e.admission, unsigned(invalid_metadata));
    }
  }
}
}  // namespace spark
