#pragma once
// Only included by the private D runner. No policy or output format changes.
namespace repair {
using tela::attn::compat::Execution;

// Peak of the converted V, in the pre-restore coordinate. Summary and Exact
// use the same head shift. This is a screening scale, not a certified bound.
__global__ void head_peak(Execution e, unsigned* peaks) {
  const int h = blockIdx.y;
  __shared__ float tmp[4];
  float x = 0;
  for (int r = blockIdx.x; r < e.keys; r += gridDim.x) {
    int at = (r * e.shape.heads + h) * 128 + threadIdx.x;
    x = fmaxf(x, fabsf(__half2float(e.memory.half_v[at])));
  }
  x = tela::kernels::block_reduce_max<128>(x, tmp);
  if (!threadIdx.x) atomicMax(peaks+h, __float_as_uint(x));
}

// One warp per row. The benchmark override is applied *after* screening.
__global__ void detect(Execution e, const unsigned* peaks, unsigned char* mark) {
  int item = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x % 32;
  if (item >= e.keys * e.shape.heads) return;
  int h = item % e.shape.heads;
  float peak = __uint_as_float(peaks[h]);
  float total = 0;
#pragma unroll
  for (int j = 0; j < 128; j += 32) {
    float x = e.memory.out[item*128 + j + lane];
    total = fmaf(x, x, total);
  }
  for (int j = 16; j; j /= 2) total += __shfl_down_sync(0xffffffff, total, j);
  if (!lane) mark[item] = peak > 0 && total <= peak*peak/64.f;
}

__global__ void compact(const unsigned char* mark, int* jobs, int n, int force,
                        const unsigned* invalid) {
  if (*invalid) return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool pick = i < n && (force < 0 ? bool(mark[i]) :
      ((i+1LL)*force/n != 1LL*i*force/n));
  unsigned mask = __ballot_sync(0xffffffff, pick);
  if (!mask) return;
  int lane = threadIdx.x % 32;
  int start = lane ? 0 : atomicAdd(jobs, __popc(mask));
  start = __shfl_sync(0xffffffff, start, 0);
  if (pick) jobs[1 + start + __popc(mask & ((1u << lane)-1))] = i;
}

template<class T>
__device__ __forceinline__ void accumulate(T x, T& sum, T& low) {
  T t = sum + x;
  if constexpr (sizeof(T) == 8)
    low += fabs(sum) >= fabs(x) ? (sum-t)+x : (x-t)+sum;
  sum = t;
}

// One CTA owns a complete query. Only 64 weights are live. The existing
// natural LSE is a common offset. Renormalize over both partitions together.
// Recompute QK from identical half operands, without reusing rounded P.
template<class T>
__global__ void replay(Execution e, spark::Routing map, experiment::Summary s,
                       const int* ks, const int* jobs, float* replacement) {
  __shared__ T p[64];
  const int tid = threadIdx.x, lane = tid % 16, heads = e.shape.heads;
  for (int slot = blockIdx.x; slot < jobs[0]; slot += gridDim.x) {
    int item = jobs[slot+1], h = item%heads, row = item/heads;
    int id = h*map.tiles + row/64, count = map.counts[id];
    const T offset = e.lse[h*e.keys+row];
    T numerator = 0, low = 0, den = 0, correction = 0;
    T q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      q[i] = __half2float(e.memory.half_q[item*128 + 16*i + lane]);
    int groups = count + (count < map.tiles ? (map.tiles+63)/64 : 0);
    for (int g = 0; g < groups; ++g) {
      bool summary = g >= count;
      int first = 64*(summary ? g-count : map.ids[id*map.tiles+g]);
      int valid = min(64, (summary ? map.tiles : e.keys)-first);
      int stride = summary ? 128 : heads*128;
      int base = summary ? (h*s.width + first)*128 : (first*heads+h)*128;
      const __half* key = (summary ? s.key : e.memory.half_k) + base;
      const __half* value = (summary ? s.value : e.memory.half_v) + base;
#pragma unroll 1
      for (int j = 0; j < 64; j += 8) {
        int c = j + tid/16;
        T z = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (c < valid) z += q[i]*T(__half2float(key[c*stride + 16*i + lane]));
#pragma unroll
        for (int i = 8; i; i /= 2) z += __shfl_down_sync(0xffffffff, z, i, 16);
        if (!lane) p[c] = z;
      }
      __syncthreads();
      if (tid < 64) {
        int t = first+tid;
        bool live = tid < valid && (!summary ||
            (s.skip[id*((map.tiles+31)/32)+t/32] & (1u << (t%32))));
        T weight = 0;
        if (live) {
          int k = summary ? h*s.width+t : t*heads+h;
          int shift = e.memory.qe[item] + (summary ? ks[k] : e.memory.ke[k]);
          T bias = summary ? T(s.bias[k]) : T(0);
          if constexpr (sizeof(T) == 8)
            weight = exp(ldexp(p[tid]/sqrt(128.), shift) + bias - offset);
          else
            weight = expf(ldexpf(p[tid]*e.scale, shift) + bias - offset);
        }
        p[tid] = weight;
      }
      __syncthreads();
#pragma unroll 8
      for (int c = 0; c < valid; ++c) {
        T w = p[c];
        accumulate(w, den, correction);
        T x = __half2float(value[c*stride + tid]);
        if constexpr (sizeof(T) == 8) accumulate(w*x, numerator, low);
        else numerator = __fmaf_rn(w, x, numerator);
      }
      __syncthreads();
    }
    T y = (numerator+low)/(den+correction);
    // A wide retry restores before narrowing. Never restore this output twice.
    if constexpr (sizeof(T) == 8) replacement[item*128+tid] = __double2float_rn(ldexp(y,e.memory.ve[h]));
    else replacement[item*128+tid] = ldexpf(y,e.memory.ve[h]);
  }
}

__global__ void install_rows(float* dst, const float* src, const int* jobs) {
  for (int slot = blockIdx.x; slot < jobs[0]; slot += gridDim.x) {
    int i = jobs[slot+1]*128 + threadIdx.x;
    dst[i] = src[i];
  }
}
__global__ void empty_launch() {}
}  // namespace repair
