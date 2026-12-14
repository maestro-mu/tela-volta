#pragma once

#include "kernels/attn/compat/kernel.cuh"
#include <type_traits>

namespace experiment {

using Half = cutlass::half_t;
using Base = cutlass::gemm::kernel::H3FMHA<Half, cutlass::arch::Sm70, true, 64, 64, 128>;
using Sparse = Base::FMHAKernel;
using DenseOutput = tela::attn::compat::TileOutput::OutputTileIterator;

// Keep the K64 shared-memory iterator for P. Only the final store is shared with K128.
struct FloatPV : Base::MM1 {
  using OutputTileIterator = DenseOutput;
};
static_assert(std::is_same_v<DenseOutput, Base::MM1::OutputTileIteratorAccum>);
using FloatSparse = cutlass::gemm::kernel::H3FMHAKernel<Base::MM0, FloatPV, Half,
    float, float, float, true, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;
static_assert(std::is_same_v<FloatSparse::ElementO, float> &&
              std::is_same_v<Base::MM0::ElementAccumulator, float> &&
              std::is_same_v<FloatPV::ElementAccumulator, float>);

template<bool write_lse>
__global__ __launch_bounds__(128, 1) void mask_float(FloatSparse::DirectParams params,
                                                    float* lse, int rows) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<FloatSparse::SharedStorage*>(storage);
  FloatSparse{}.operator()<true>(params, shared);
  if constexpr (write_lse) {
    // The sparse operator ends with a CTA barrier. Its Q stride includes padding.
    const int row = int(blockIdx.x) * 64 + int(threadIdx.x);
    if (threadIdx.x < 64 && row < rows)
      lse[std::int64_t(blockIdx.y) * rows + row] =
          shared.mi[threadIdx.x] * 0.6931471805599453f + logf(shared.s_prime[threadIdx.x]);
  }
}

}  // namespace experiment
