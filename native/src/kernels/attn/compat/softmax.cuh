#pragma once

namespace tela::attn::compat {

template<bool diagnostics, int exponent, class QK, class PV, class Storage>
__device__ void softmax(typename QK::Mma::FragmentC& score, typename PV::Mma::FragmentC& output,
                       Storage& shared, float* probability_error, cutlass::MatrixCoord tile) {
  using QueryIterator = typename QK::AccumLambdaIterator;
  using ValueIterator = typename DefaultMmaAccumLambdaIterator<
      typename PV::Mma::Operator::IteratorC, float, 32>::Iterator;
  constexpr float scale = float(1 << exponent);
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  auto offset = QueryIterator::get_lane_offset(lane, warp, tile);
  float value = 0;
  QueryIterator::iterateRows(offset, [&](int) { value = -CUDART_INF_F; },
      [&](int, int, int i) { value = fmaxf(value, score[i]); }, [&](int row) {
        if (QueryIterator::reduceSameRow(lane, value, [](float a, float b) { return fmaxf(a, b); }))
          shared.addition_storage[row + 64 * tile.column()] = value;
      });
  __syncthreads();
  if (tid < 64) {
    const float old = shared.mi[tid];
    float peak = old;
    for (int i = 0; i < QK::MmaCore::WarpCount::kN; ++i)
      peak = fmaxf(peak, shared.addition_storage[tid + 64 * i]);
    shared.mi[tid] = peak;
    shared.out_rescale[tid] = old == -CUDART_INF_F ? 0.f : expf(old - peak);
    shared.s_prime[tid] *= shared.out_rescale[tid];
    if constexpr (diagnostics) probability_error[tid] *= shared.out_rescale[tid];
  }
  __syncthreads();
  auto output_offset = ValueIterator::get_lane_offset(lane, warp, tile);
  ValueIterator::iterateRows(output_offset, [&](int row) { value = shared.out_rescale[row]; },
      [&](int, int, int i) { output[i] *= value; }, [&](int) {});
  static_assert(QK::Mma::FragmentC::kElements <= 64);
  std::uint64_t nonlinear = 0;
  QueryIterator::iterateRows(offset, [&](int row) { value = shared.mi[row]; },
      [&](int, int, int i) {
        const float delta = score[i] - value;
        score[i] = value == -CUDART_INF_F ? 0.f : expf(delta);
        if constexpr (diagnostics)
          if (isfinite(delta) && delta != 0 && score[i] > 0) nonlinear |= std::uint64_t(1) << i;
      }, [&](int) {});
  QueryIterator::iterateRows(offset, [&](int) { value = 0.f; },
      [&](int, int, int i) { value += score[i]; }, [&](int row) {
        if (QueryIterator::reduceSameRow(lane, value, [](float a, float b) { return a + b; }))
          shared.addition_storage[row + 64 * tile.column()] = value;
      });
  __syncthreads();
  if (tid < 64)
    for (int i = 0; i < QK::MmaCore::WarpCount::kN; ++i)
      shared.s_prime[tid] += shared.addition_storage[tid + 64 * i];
  __syncthreads();
  if constexpr (diagnostics) {
    QueryIterator::iterateRows(offset, [&](int) { value = 0.f; },
        [&](int, int, int i) {
          value += fabsf(score[i] - float(cutlass::half_t(score[i] * scale)) / scale) +
              ((nonlinear & (std::uint64_t(1) << i)) ? score[i] * 0x1p-22f : 0.f);
        }, [&](int row) {
          if (QueryIterator::reduceSameRow(lane, value, [](float a, float b) { return a + b; }))
            shared.addition_storage[row + 64 * tile.column()] = value;
        });
    __syncthreads();
    if (tid < 64)
      for (int i = 0; i < QK::MmaCore::WarpCount::kN; ++i)
        probability_error[tid] += shared.addition_storage[tid + 64 * i];
    __syncthreads();
  }
}

}
