#pragma once
namespace watch {
struct Stats { double zero, under, alpha, mass, err, den; };
__device__ Stats stats[30950];
__device__ float logits[3][132];

// Fast heads use base 2, selected heads natural units. Save the rounded value
// that actually enters the max reduction. Only the constant-Q sweep reads it.
template<class Query, class Tile, class Fragment>
__device__ void capture(Tile tile, const Fragment& f, int first, int keys, float factor) {
  if (gridDim.x != 3 || blockIdx.x >= 3 || first >= 129) return;
  auto pos = Query::get_lane_offset(threadIdx.x%32, threadIdx.x/32, tile);
  Query::iterateRows(pos, [&](int) {}, [&](int r, int c, int i) {
    if (!r && c < keys && first+c < 129) logits[blockIdx.x][first+c] = __fmul_rn(f[i],factor);
  }, [&](int) {});
}

template<class Query, class Tile, class Fragment, class Row>
__device__ void observe(Tile tile, const Fragment& f, int rows, int keys, int step,
                        const Row& alpha, const Row& den) {
  __shared__ float probabilities[64*64];
  auto pos = Query::get_lane_offset(threadIdx.x%32, threadIdx.x/32, tile);
  Query::iterateRows(pos, [&](int) {}, [&](int r, int c, int i) {
    probabilities[r*64+c] = f[i];
  }, [&](int) {});
  __syncthreads();
  int r = threadIdx.x;
  if (r < rows) {
    auto& x = stats[64*blockIdx.x+r];
    double z = 0, u = 0, m = 0, b = 0;
#pragma unroll 1
    for (int c = 0; c < keys; ++c) {
      float p = probabilities[r*64+c], y = pv::rounded(p);
      z += p && !y;
      u += p == 0;
      m += !y ? p : 0;
      b += fabsf(p-y);
    }
    if (!step) x = {z,u,0,m,b,den[r]};
    else {
      x.zero += z;
      x.under += u;
      x.alpha += alpha[r] == 0;
      x.mass = x.mass*alpha[r]+m;
      x.err = x.err*alpha[r]+b;
      x.den = den[r];
    }
  }
  __syncthreads();
}
}  // namespace watch
