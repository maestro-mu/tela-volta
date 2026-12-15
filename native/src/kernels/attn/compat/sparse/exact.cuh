#pragma once

#include "pv.cuh"
#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <spark/entry.h>
#include "kernels/attn/compat/softmax.cuh"
#include "schedule.cuh"

namespace tela::attn::compat::sparse {
using kernels::block_reduce_sum;
using kernels::block_reduce_max;
using General = cutlass::gemm::kernel::H3SparkFMHA<cutlass::half_t, cutlass::arch::Sm70, true, 64, 64, 128>;
using QK = General::MM0;
using PV = General::MM1;
using Storage = cutlass::gemm::kernel::H3SparkFMHAKernel<QK, PV, cutlass::half_t, float, float, float, true,
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::SharedStorage;
using QueryIterator = QK::AccumLambdaIterator;
using ValueIterator = DefaultMmaAccumLambdaIterator<
    PV::Mma::Operator::IteratorC, float, 32>::Iterator;

using Half = cutlass::half_t;
struct FloatPV : PV {
  using OutputTileIterator = PV::OutputTileIteratorAccum;
};
using FloatSparse = cutlass::gemm::kernel::H3SparkFMHAKernel<QK, FloatPV, Half,
    float, float, float, true, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;
static_assert(std::is_same_v<FloatSparse::ElementO, float> &&
              std::is_same_v<QK::ElementAccumulator, float> &&
              std::is_same_v<FloatPV::ElementAccumulator, float>);

struct Representatives {
  double *kv, *bias;
  __half* converted;
  float* offset;
  int* shifts;
  double4* errors;
  int tiles, width;
};

struct Routing {
  int *ids, *counts;
  int tiles;
  unsigned* written;  // exact CTA count per head and path
};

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

__global__ __launch_bounds__(128, 1) void fast(FloatSparse::DirectParams p, Execution e, Routing map, Schedule plan) {
  const int2 coord = plan.tile();
  if (scaled(e, 0, coord.y)) return;
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<FloatSparse::SharedStorage*>(storage);
  FloatSparse{}.operator()<true>(p, shared, coord);
  const int row = coord.x*64+threadIdx.x;
  if (threadIdx.x < 64 && row < e.keys)
    e.lse[coord.y*e.keys+row] = shared.mi[threadIdx.x]*0.6931471805599453f + logf(shared.s_prime[threadIdx.x]);
  if (!threadIdx.x) atomicAdd(map.written+coord.y, 1u);
}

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
  __shared__ int qexp[64], kexp[64];
  __shared__ int shifted;
  {
    int x = tid < queries ? e.memory.qe[(row0+tid)*heads+h] : 0;
    if (tid < 64) qexp[tid] = x;
    const int any = __syncthreads_or(x != 0);
    if (!tid) shifted = any;
  }
  PV::Mma::FragmentC output;
  output.clear();
  for (int j = 0; j < map.counts[id]; ++j) {
    const int first = map.ids[id*map.tiles+j]*64, keys = min(64, e.keys-first);
    const int k0 = first*stride+h*128;
    __syncthreads();
    bool correction = true;
    {
      const int x = tid < keys ? e.memory.ke[(first+tid)*heads+h] : 0;
      if (tid < 64) kexp[tid] = x;
      correction = __syncthreads_or(x != 0) || shifted;
    }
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
      if (r >= queries || col >= keys) score[i] = -CUDART_INF_F;
      else if (!correction) score[i] *= e.scale;
      else {
        const int shift = qexp[r]+kexp[col];
        score[i] = restore_score(score[i],e.scale,shift,e.admission);
      }
    }, [&](int) {});
    softmax<diagnostics, 15, QK, PV>(score, output, shared, probability_error, tile);
    if constexpr (diagnostics) if (!owner) continue;
    pv::multiply(score, pv::scale);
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
      if (r < queries) e.memory.out[start+r*stride+col] = (output[i]*pv::inverse)/shared.s_prime[r];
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
}
