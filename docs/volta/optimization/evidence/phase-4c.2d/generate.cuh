#pragma once
#include "merge.cuh"

namespace generate {
using namespace tela::attn::compat;
using namespace tela::kernels;

// Fixed sparse-first permutation. Padding is never addressed, even by the last CTA.
struct ShapeInfo {
  int rows, heads, tiles, sparse, keep;
  __device__ int length() const { return min(64, rows-64*int(blockIdx.x)); }
  __device__ int base() const { return (64*blockIdx.x*heads+blockIdx.y)*128; }
  __device__ int tile() const { return blockIdx.y*tiles+blockIdx.x; }
};

__device__ double finite_result(double x, unsigned* status) {
  if (isfinite(x)) return x;
  atomicOr(status, unsigned(arithmetic_overflow));
  return 0;
}

__global__ void means(ShapeInfo d, const float* input, double* output, unsigned* status) {
  const int i = threadIdx.x;
  double sum = 0;
#pragma unroll 8
  for (int r = 0; r < d.length(); ++r)
    sum += input[d.base()+i+r*d.heads*128];
  output[d.tile()*128+i] = finite_result(sum/d.length(), status);
}

__global__ void anchor(ShapeInfo d, const double* centroid, double* a, unsigned* status) {
  const int h = blockIdx.x, i = threadIdx.x;
  double sum = 0;
  for (int t = 0; 64*t < d.sparse; ++t)
    sum += min(64,d.sparse-64*t)*centroid[(h*d.tiles+t)*128+i];
  a[h*128+i] = finite_result(d.sparse ? sum/d.sparse : 0, status);
}

// 16 x 16 scores per CTA. No alignment assumptions on the number of tiles.
// Store binary32 bits in the future int32 ID allocation.
template<class T>
__global__ void scores(int n, const double* q, const double* k, int* matrix) {
  __shared__ T a[16][17], b[16][17];
  const int x = threadIdx.x, y = threadIdx.y, h = blockIdx.z;
  const int row = 16*blockIdx.y+y, col = 16*blockIdx.x+x, key = 16*blockIdx.x+y;
  T dot = 0;
  for (int j = 0; j < 128; j += 16) {
    a[y][x] = row < n ? T(q[(h*n+row)*128+j+x]) : 0;
    b[y][x] = key < n ? T(k[(h*n+key)*128+j+x]) : 0;
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 16; ++z) dot += a[y][z]*b[x][z];
    __syncthreads();
  }
  if (row < n && col < n)
    matrix[(h*n+row)*n+col] = __float_as_int(float(dot*T(1.0/sqrt(128.0))));
}

// Number of true lanes with lower key IDs. All 16 warps participate.
__device__ int preceding(bool predicate, int* totals) {
  const int warp = threadIdx.x/32, lane = threadIdx.x%32;
  const unsigned mask = __ballot_sync(0xffffffff, predicate);
  if (!lane) totals[warp] = __popc(mask);
  __syncthreads();
  int n = __popc(mask & ((1u<<lane)-1));
  for (int i = 0; i < warp; ++i) n += totals[i];
  __syncthreads();
  return n;
}

// Adapt select_keys to 4 radix digits. One CTA owns an entire score row.
// Every score has been consumed before the first write of a packed ID.
__global__ void select_keys(ShapeInfo d, int* matrix, int* count, unsigned* status) {
  __shared__ int histogram[256], totals[16], rank;
  __shared__ unsigned prefix;
  const int i = threadIdx.x, sink = d.sparse/64, at = d.tile()*d.tiles;
  const float value = i < d.tiles ? __int_as_float(matrix[at+i]) : 0;
  const bool bad = __syncthreads_or(!isfinite(value));
  const bool all = int(blockIdx.x) >= sink || d.keep == sink;
  bool selected = i < d.tiles;
  if (bad) {
    if (!i) atomicOr(status, unsigned(arithmetic_overflow));
    selected &= all || i < d.keep || i >= sink;
  } else if (!all) {
    const unsigned u = value == 0 ? 0u : __float_as_uint(value);
    const unsigned ordered = u ^ ((u >> 31) ? ~0u : 0x80000000u);
    if (!i) { rank = d.keep; prefix = 0; }
    bool live = i < sink;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (i < 256) histogram[i] = 0;
      __syncthreads();
      const int digit = (ordered >> shift) & 255;
      if (live) atomicAdd(&histogram[digit], 1);
      __syncthreads();
      if (!i) {
        int j = 255, remaining = rank;
        while (j && remaining > histogram[j]) remaining -= histogram[j--];
        prefix |= unsigned(j) << shift;
        rank = remaining;
      }
      __syncthreads();
      live &= digit == int((prefix >> shift) & 255);
    }
    const int ties = preceding(live, totals);
    selected &= i >= sink || ordered > prefix || (live && ties < rank);
  }
  const int slot = preceding(selected, totals);
  if (selected) matrix[at+slot] = i;
  if (!i) count[d.tile()] = all ? d.tiles : d.keep+d.tiles-sink;
}

// Validate the count before any indexed load. Corrupt rows are made safe for
// downstream kernels. Admission invalidates the entire result at finish.
__global__ void complement(ShapeInfo d, int* ids, int* count, unsigned* skip, unsigned* status) {
  __shared__ unsigned used[16];
  const int i = threadIdx.x, row = d.tile(), n = d.tiles, sink = d.sparse/64;
  const int wanted = int(blockIdx.x) < sink ? d.keep+n-sink : n;
  const int at = row*n, words = (n+31)/32;
  if (i < 16) used[i] = 0;
  const bool valid = count[row] == wanted;
  __syncthreads();
  bool bad = !valid;
  if (valid && i < wanted) {
    const int key = ids[at+i];
    bad = key < 0 || key >= n || (i && key <= ids[at+i-1]) ||
          (i >= wanted-(n-sink) && key != n-wanted+i);
    if (!bad) atomicOr(used+key/32, 1u<<(key%32));
  }
  if (__syncthreads_or(bad)) {
    if (!i) { atomicOr(status, unsigned(invalid_metadata)); count[row] = n; }
    if (i < n) ids[at+i] = i;
    if (i < words) skip[row*words+i] = 0;
    return;
  }
  if (i < words) skip[row*words+i] = ~used[i] & (~0u >> max(0,32*(i+1)-n));
}

// One warp per live key in turns. Normalize in double, then re-read original
// K and V by channel. The entropy expression never subtracts two large logits.
__global__ void summarize(ShapeInfo d, const double* a, const float* k, const float* v,
                          int width, double* kv, double* bias, unsigned* status) {
  __shared__ double logits[64], weights[64], tmp[4];
  const int i = threadIdx.x, lane = i%32, h = blockIdx.y, length = d.length();
  const int tile = h*width+blockIdx.x;
  for (int r = i/32; r < length; r += 4) {
    double dot = 0;
#pragma unroll
    for (int c = lane; c < 128; c += 32)
      dot += a[h*128+c]*double(k[d.base()+r*d.heads*128+c]);
    dot = warp_reduce_sum(dot);
    if (!lane) logits[r] = finite_result(dot/sqrt(128.0), status);
  }
  __syncthreads();
  const double z = i < length ? logits[i] : -CUDART_INF;
  const double m = block_reduce_max<128>(z,tmp);
  const double w = i < length ? exp(z-m) : 0;
  const double den = block_reduce_sum<128>(w,tmp);
  const double p = w/den;
  const double entropy = block_reduce_sum<128>(i < length ? p*(m-z) : 0.,tmp);
  if (!i) bias[tile] = finite_result(log(den)+entropy,status);
  if (i < length) weights[i] = p;
  __syncthreads();
  double sk = 0, sv = 0;
#pragma unroll 8
  for (int r = 0; r < length; ++r) {
    const int index = d.base()+r*d.heads*128+i;
    sk += weights[r]*k[index];
    sv += weights[r]*v[index];
  }
  kv[tile*128+i] = finite_result(sk,status);
  kv[(tile+d.heads*width)*128+i] = finite_result(sv,status);
}

enum Stage { input, statistics, selection, summary, q, k, v, qk_budget, conversion,
             ks_budget, exact, merge, result, stages };

__global__ void combine(unsigned* status) {
  for (int i = 0; i < 2*stages; ++i) status[2*stages+i%2] |= status[i];
}

__global__ void corrupt(int* matrix, int* count, int fault) {
  if (fault == 1) matrix[0] = __float_as_int(CUDART_NAN_F);
  if (fault == 2) matrix[0] = __float_as_int(CUDART_INF_F);
  if (fault == 3) matrix[0] = -1;
  if (fault == 4) count[0] = INT_MAX;
  if (fault == 5) matrix[1] = matrix[0];
}
}  // namespace generate
