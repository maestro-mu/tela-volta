#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/conv/conv.h"

#include <cutlass/conv/conv3d_problem_size.h>
#include <cutlass/conv/kernel/default_conv3d_fprop.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::conv {

namespace {

template <Format format, bool Fp16Acc = false, bool LegacySm75 = false>
struct Operands;

template <bool LegacySm75>
struct Operands<Format::fp16, false, LegacySm75> {
  using Element = cutlass::half_t;
  using Accumulator = float;
  using Instruction = std::conditional_t<LegacySm75, cutlass::gemm::GemmShape<16, 8, 8>, cutlass::gemm::GemmShape<16, 8, 16>>;
  using Math = cutlass::arch::OpMultiplyAdd;
};

template <bool LegacySm75>
struct Operands<Format::fp16, true, LegacySm75> {
  using Element = cutlass::half_t;
  using Accumulator = cutlass::half_t;
  using Instruction = std::conditional_t<LegacySm75, cutlass::gemm::GemmShape<16, 8, 8>, cutlass::gemm::GemmShape<16, 8, 16>>;
  using Math = cutlass::arch::OpMultiplyAdd;
};

template <bool LegacySm75>
struct Operands<Format::int8, false, LegacySm75> {
  using Element = std::int8_t;
  using Accumulator = std::int32_t;
  using Instruction = std::conditional_t<LegacySm75, cutlass::gemm::GemmShape<8, 8, 16>, cutlass::gemm::GemmShape<16, 8, 32>>;
  using Math = cutlass::arch::OpMultiplyAddSaturate;
};

struct Epilogue {
  const float* x_scale;
  const float* w_scale;
  const float* bias;
  const __half* residual;
  __half* y;
  int rows_per_item, rows_per_frame, rows, k;
};

template <Format format, bool Fp16Acc, int block_m, int block_n, int block_k, int warp_m, int warp_n, int stages,
          bool LegacySm75 = false>
struct Tile {
  using Ops = Operands<format, Fp16Acc, LegacySm75>;
  using Element = typename Ops::Element;
  using Accumulator = typename Ops::Accumulator;
  using Layout = cutlass::layout::TensorNDHWC;
  using Arch = std::conditional_t<LegacySm75, cutlass::arch::Sm75, cutlass::arch::Sm80>;

  using Output = cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, Accumulator, float>;
  using Kernel = typename cutlass::conv::kernel::DefaultConv3dFprop<
      Element, Layout, Element, Layout, cutlass::half_t, Layout, Accumulator, cutlass::arch::OpClassTensorOp,
      Arch, cutlass::gemm::GemmShape<block_m, block_n, block_k>,
      cutlass::gemm::GemmShape<warp_m, warp_n, block_k>, typename Ops::Instruction, Output,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, stages, typename Ops::Math,
      cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;

  static constexpr bool legacy_sm75 = LegacySm75;
  static constexpr int threads = Kernel::kThreadCount;
  static constexpr int alignment = 128 / cutlass::sizeof_bits<Element>::value;
  static_assert(Kernel::WarpCount::kK == 1, "the epilogue reads one K partition per accumulator");
};

// Epilogue reuses freed mainloop smem as 16 x (warp_n + 4) FP32 slices (+4 float pad avoids bank conflicts) for coalesced uint4 FP16 stores.
template <Format format, class Tile>
__global__ void __launch_bounds__(Tile::threads) convolve_kernel(typename Tile::Kernel::Params params, Epilogue epilogue) {
  // Turing tiles and sm_80+ tiles are mutually exclusive per arch: compiling the dead one only inflates the
  // cubin (LegacySm75 tiles spill ~1.9 KB of stack on sm_120, Sm80 tiles spill on sm_75).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  constexpr bool k_arch_legacy = true;
#else
  constexpr bool k_arch_legacy = false;
#endif
  if constexpr (Tile::legacy_sm75 == k_arch_legacy) {
  using Kernel = typename Tile::Kernel;
  using Mma = typename Kernel::Mma;
  constexpr int warp_n = Kernel::WarpShape::kN;
  constexpr int tiles_m = Kernel::WarpShape::kM / 16, tiles_n = warp_n / 8;
  constexpr int smem_stride = warp_n + 4;
  static_assert(warp_n == 32 || warp_n == 64);

  extern __shared__ __align__(128) char shared_memory[];
  auto& shared = *reinterpret_cast<typename Kernel::SharedStorage*>(shared_memory);

  typename Kernel::ThreadblockSwizzle swizzle;
  const cutlass::gemm::GemmCoord block = swizzle.get_tile_offset(params.swizzle_log_tile);
  if (params.grid_tiled_shape.m() <= block.m() || params.grid_tiled_shape.n() <= block.n()) return;

  const int thread = threadIdx.x;
  typename Mma::IteratorA iterator_a(params.iterator_A, params.problem_size, params.ptr_A, thread,
                                     cutlass::MatrixCoord(block.m() * Mma::Shape::kM, 0));
  typename Mma::IteratorB iterator_b(params.iterator_B, params.problem_size, params.ptr_B, thread,
                                     cutlass::MatrixCoord(0, block.n() * Mma::Shape::kN));
  const int warp = cutlass::canonical_warp_idx_sync(), lane = thread % 32;

  Mma mma(shared.main_loop, thread, warp, lane);
  typename Mma::FragmentC accumulators;
  accumulators.clear();
  mma(params.gemm_k_iterations, accumulators, iterator_a, iterator_b, accumulators, params.gemm_k_iterations_per_channel);
  __syncthreads();

  const int warp_row = warp % Mma::WarpCount::kM, warp_column = warp / Mma::WarpCount::kM;
  const int warp_row0 = block.m() * Mma::Shape::kM + warp_row * Kernel::WarpShape::kM;
  const int warp_col0 = block.n() * Mma::Shape::kN + warp_column * warp_n;
  float* warp_smem = reinterpret_cast<float*>(shared_memory) + warp * (16 * smem_stride);

  float w_scale[tiles_n][2];
  float bias[tiles_n][2];
#pragma unroll
  for (int n = 0; n < tiles_n; ++n) {
    const int column = warp_col0 + (lane % 4) * 2 + n * 8;
    if (column < epilogue.k) {
      bias[n][0] = epilogue.bias ? epilogue.bias[column] : 0.f;
      bias[n][1] = epilogue.bias ? epilogue.bias[column + 1] : 0.f;
      if constexpr (format == Format::int8) {
        w_scale[n][0] = epilogue.w_scale[column];
        w_scale[n][1] = epilogue.w_scale[column + 1];
      } else {
        w_scale[n][0] = 1.f;
        w_scale[n][1] = 1.f;
      }
    }
  }

  constexpr int vecs_per_row = warp_n / 8;
  constexpr int rows_per_step = 32 / vecs_per_row;
  const int local_c = (lane % vecs_per_row) * 8;
  const int global_col = warp_col0 + local_c;
  const bool col_valid = global_col < epilogue.k;

#pragma unroll
  for (int m = 0; m < tiles_m; ++m) {
    const int m_row0 = warp_row0 + m * 16;
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      const int local_r = lane / 4 + half_row * 8;
      const int row = m_row0 + local_r;
      float item_scale = 1.f;
      if constexpr (format == Format::int8) {
        if (row < epilogue.rows) item_scale = epilogue.x_scale[row / epilogue.rows_per_item];
      }
#pragma unroll
      for (int n = 0; n < tiles_n; ++n) {
        const auto* acc =
            reinterpret_cast<const typename Tile::Accumulator*>(&accumulators) + (m + n * tiles_m) * 4 + half_row * 2;
        float2 out;
        out.x = fmaf(float(acc[0]), item_scale * w_scale[n][0], bias[n][0]);
        out.y = fmaf(float(acc[1]), item_scale * w_scale[n][1], bias[n][1]);
        *reinterpret_cast<float2*>(&warp_smem[local_r * smem_stride + (lane % 4) * 2 + n * 8]) = out;
      }
    }
    __syncwarp();
    if (col_valid) {
#pragma unroll
      for (int r0 = 0; r0 < 16; r0 += rows_per_step) {
        const int local_r = r0 + lane / vecs_per_row;
        const int row = m_row0 + local_r;
        if (row < epilogue.rows) {
          const float* src = &warp_smem[local_r * smem_stride + local_c];
          float vals[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) vals[i] = src[i];
          const std::size_t at = std::size_t(row) * epilogue.k + global_col;
          if (epilogue.residual) {
            const uint4 rraw = *reinterpret_cast<const uint4*>(epilogue.residual + at);
            const __half2* rh2 = reinterpret_cast<const __half2*>(&rraw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 rf = __half22float2(rh2[i]);
              vals[2 * i] += rf.x;
              vals[2 * i + 1] += rf.y;
            }
          }
          uint4 out_vec;
          __half2* oh2 = reinterpret_cast<__half2*>(&out_vec);
#pragma unroll
          for (int i = 0; i < 4; ++i) oh2[i] = __float22half2_rn({vals[2 * i], vals[2 * i + 1]});
          *reinterpret_cast<uint4*>(epilogue.y + at) = out_vec;
        }
      }
    }
    __syncwarp();
  }
  } else {
    (void)params;
    (void)epilogue;
  }}

template <Format format, class Tile>
void launch(const Input& x, const Weight& w, int stride_t, int stride_hw, const __half* residual, __half* y,
            cudaStream_t stream) {
  using Kernel = typename Tile::Kernel;
  using Element = typename Tile::Element;
  const Shape in = x.shape;
  TELA_CHECK(in.c == w.c && in.c % Tile::alignment == 0 && w.k % 8 == 0,
           "convolve: channels must match, input c a multiple of " + std::to_string(Tile::alignment) +
               ", and k a multiple of 8");
  TELA_CHECK(stride_t > 0 && stride_hw > 0 && in.d >= w.t && in.h >= w.r && in.w >= w.s,
           "convolve: invalid stride or spatial extent smaller than filter");
  TELA_CHECK(reinterpret_cast<std::uintptr_t>(y) % 16 == 0 &&
               (!residual || reinterpret_cast<std::uintptr_t>(residual) % 16 == 0),
           "convolve: y and residual must be 16-byte aligned");
  if constexpr (format == Format::int8) {
    TELA_CHECK(x.scale && w.scale, "convolve: int8 requires x.scale and w.scale");
  }
  const int z = (in.d - w.t) / stride_t + 1, p = (in.h - w.r) / stride_hw + 1, q = (in.w - w.s) / stride_hw + 1;
  if (in.n <= 0 || z <= 0 || p <= 0 || q <= 0 || w.k <= 0) return;

  const cutlass::conv::Conv3dProblemSize problem(
      cutlass::Tensor5DCoord(in.n, in.d, in.h, in.w, in.c), cutlass::Tensor5DCoord(w.k, w.t, w.r, w.s, in.c),
      cutlass::make_Coord(0, 0, 0), cutlass::make_Coord(stride_t, stride_hw, stride_hw), cutlass::make_Coord(1, 1, 1));
  const typename Tile::Layout layout_x = Tile::Layout::packed(cutlass::Tensor5DCoord(in.n, in.d, in.h, in.w, in.c));
  const typename Tile::Layout layout_w = Tile::Layout::packed(cutlass::Tensor5DCoord(w.k, w.t, w.r, w.s, in.c));
  const typename Tile::Layout layout_y = Tile::Layout::packed(cutlass::Tensor5DCoord(in.n, z, p, q, w.k));
  typename Kernel::Arguments arguments(
      problem, {const_cast<Element*>(static_cast<const Element*>(x.codes)), layout_x},
      {const_cast<Element*>(static_cast<const Element*>(w.codes)), layout_w},
      {reinterpret_cast<cutlass::half_t*>(y), layout_y}, {reinterpret_cast<cutlass::half_t*>(y), layout_y},
      typename Kernel::EpilogueOutputOp::Params(1.f, 0.f));
  const typename Kernel::Params params(arguments);

  const Epilogue epilogue{x.scale, w.scale, w.bias, residual, y, z * p * q, p * q, in.n * z * p * q, w.k};
  constexpr int main_smem = int(sizeof(typename Kernel::SharedStorage));
  constexpr int epi_smem = int(Kernel::Mma::WarpCount::kCount) * 16 * (Kernel::WarpShape::kN + 4) * int(sizeof(float));
  constexpr int smem = main_smem > epi_smem ? main_smem : epi_smem;
  typename Kernel::ThreadblockSwizzle swizzle;
  if constexpr (smem > 49152) kernels::configure_smem<convolve_kernel<format, Tile>>(smem);
  convolve_kernel<format, Tile>
      <<<swizzle.get_grid_shape(params.grid_tiled_shape), Tile::threads, smem, stream>>>(params, epilogue);
  CUDA_CHECK(cudaGetLastError());
}

template <Format format, bool Fp16Acc = false>
void dispatch(const Input& x, const Weight& w, int stride_t, int stride_hw, const __half* residual, __half* y,
              cudaStream_t stream) {
  constexpr int bk = format == Format::int8 ? 64 : 32;
  const Shape in = x.shape;
  const int z = (in.d - w.t) / stride_t + 1, p = (in.h - w.r) / stride_hw + 1, q = (in.w - w.s) / stride_hw + 1;
  const std::size_t m = std::size_t(in.n) * z * p * q;
  const int k = w.k, c = in.c;
  const bool wide = kernels::device_sm_count() >= 100;
  const bool legacy_sm75 = kernels::device_cc() < 80;
  auto run = [&]<int bm, int bn, int wm, int wn, int stages>() {
    if (legacy_sm75) {
      launch<format, Tile<format, Fp16Acc, bm, bn, bk, wm, wn, 2, true>>(
          x, w, stride_t, stride_hw, residual, y, stream);
      return;
    }
    launch<format, Tile<format, Fp16Acc, bm, bn, bk, wm, wn, stages, false>>(x, w, stride_t, stride_hw, residual, y, stream);
  };

  if (k < 64 || (m <= 256 && k >= 1024 && wide)) return run.template operator()<32, 64, 32, 32, 3>();
  if (m <= 1024) return run.template operator()<64, 64, 32, 32, 4>();
  if (m <= 1280) {
    if (stride_hw == 1 && ((k <= 512 && (format == Format::int8 || !wide)) || (wide && format == Format::int8)))
      return run.template operator()<64, 64, 32, 32, 4>();
    if (!wide && k >= 1024) return run.template operator()<128, 128, 32, 64, 3>();
    if (wide && k >= 1024 && format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
    return run.template operator()<64, 128, 32, 64, 3>();
  }
  if (m <= 2560) {
    if (wide && format == Format::int8 && k >= 1024) return run.template operator()<64, 64, 32, 32, 4>();
    if (k >= 1024) return run.template operator()<128, 256, 64, 64, 3>();
    if (wide && format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
    if (!wide && format == Format::int8) return run.template operator()<128, 128, 32, 64, 3>();
    return run.template operator()<64, 128, 32, 64, 3>();
  }
  if (m <= 10240) {
    if (k <= 256 || (wide && m >= 10240)) {
      if (wide && format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
      return run.template operator()<128, 128, 32, 64, 3>();
    }
    return run.template operator()<128, 256, 64, 64, 3>();
  }
  if (k <= 128) {
    if (c <= 16) {
      if (wide) return run.template operator()<128, 128, 64, 64, 3>();
      return run.template operator()<64, 128, 32, 64, 3>();
    }
    if (stride_hw > 1) {
      if (wide && format == Format::fp16) return run.template operator()<256, 128, 64, 64, 3>();
      if (wide) return run.template operator()<128, 128, 64, 64, 3>();
      return run.template operator()<64, 128, 32, 64, 3>();
    }
    if ((m >= 1000000 && (!wide || format == Format::int8)) || (wide && m <= 70000 && format == Format::fp16))
      return run.template operator()<256, 128, 64, 64, 3>();
    return run.template operator()<128, 128, 64, 64, 3>();
  }
  if (w.t == 1 && stride_hw == 1 && m > 100000 && c == 128) return run.template operator()<128, 128, 64, 64, 3>();
  if (wide && m <= 40000) {
    if (w.t == 1 && stride_hw == 1 && format == Format::fp16) return run.template operator()<256, 128, 64, 64, 3>();
    if (w.t == 1 && stride_hw == 1 && format == Format::int8) return run.template operator()<128, 256, 64, 64, 3>();
    if (stride_hw == 1) return run.template operator()<128, 128, 32, 64, 3>();
    if (format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
    return run.template operator()<128, 128, 32, 64, 3>();
  }
  if (wide && format == Format::fp16 && c >= 256) return run.template operator()<64, 256, 32, 64, 3>();
  run.template operator()<128, 256, 64, 64, 3>();
}

}

void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, cudaStream_t stream) {
  TELA_CHECK(path == Path::base || path == Path::fast, "convolve: unsupported path " + std::to_string(int(path)));
  if (is_int8_format(format))
    dispatch<Format::int8, false>(x, w, stride_t, stride_hw, residual, y, stream);
  else if (path == Path::fast)
    dispatch<Format::fp16, true>(x, w, stride_t, stride_hw, residual, y, stream);
  else
    dispatch<Format::fp16, false>(x, w, stride_t, stride_hw, residual, y, stream);
}

}
