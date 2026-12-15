#pragma once

namespace tela::attn::compat::rb {
__global__ void sample_q(const float* q, const int* table, const int* sample, int count,
                         double* centered, int* failure) {
  const int j = threadIdx.x, h = blockIdx.y, r = blockIdx.x;
  const double x = q[(table[sample[r]]*3*gridDim.y+h)*128+j];
  if (!isfinite(x)) atomicExch(failure, 1);
  centered[(h*count+r)*128+j] = isfinite(x) ? x : 0.;
}

__global__ void center_q(double* x, int count) {
  const int c = blockIdx.x*32+threadIdx.x%32, row = threadIdx.x/32;
  x += blockIdx.y*count*128+c;
  __shared__ double partial[8][32];
  double sum = 0;
  for (int i = row; i < count; i += 8) sum += x[i*128];
  partial[row][c%32] = sum;
  __syncthreads();
  sum = 0;
  for (int i = 0; i < 8; ++i) sum += partial[i][c%32];
  const double mean = sum/count;
  for (int i = row; i < count; i += 8) x[i*128] -= mean;
}

__global__ void cholesky(const double* gram, double* l, int* failure) {
  const int h = blockIdx.x, t = threadIdx.x;
  gram += h*16384;
  l += h*16384;
  __shared__ double lambda, diagonal;
  if (!t) {
    double trace = 0;
    for (int i = 0; i < 128; ++i) trace += gram[i*129];
    lambda = fmax(1.e-6, .001*trace/128);
  }
  __syncthreads();
  for (int i = t; i < 16384; i += 512)
    l[i] = i/128 < i%128 ? 0. : gram[i]+(i%129 == 0 ? lambda : 0.);
  __syncthreads();
  for (int k = 0; k < 128; ++k) {
    if (!t) {
      double x = l[k*129];
      if (!(x > 0.) || !isfinite(x)) {
        atomicExch(failure, 1);
        x = 1.;
      }
      diagonal = sqrt(x);
      l[k*129] = diagonal;
    }
    __syncthreads();
    if (t > k && t < 128) l[t*128+k] /= diagonal;
    __syncthreads();
    for (int i = (k+1)*128+t; i < 16384; i += 512) {
      int r = i/128, c = i%128;
      if (k < c && c <= r) l[i] -= l[r*128+k]*l[c*128+k];
    }
    __syncthreads();
  }
}

template<class T>
__global__ void pack_k(const float* k, const int* table, T* packed, int* failure) {
  int h = blockIdx.y, r = blockIdx.x, j = threadIdx.x;
  float v = k[(table[r]*3*gridDim.y+h)*128+j];
  if (!isfinite(v)) atomicExch(failure, 1);
  packed[(h*gridDim.x+r)*128+j] = isfinite(v) ? v : 0.f;
}

__global__ void mapping(int rows, int s, const int* table, const int* perm, int* map, int* inverse,
                        int* failure) {
  const int r = blockIdx.x*256+threadIdx.x, h = blockIdx.y;
  if (r >= rows) return;
  int idx = r < s ? perm[h*s+r] : r;
  if (idx < 0 || (r < s && idx >= s)) {
    atomicExch(failure, 1);
    idx = r;
  }
  int e = table[idx];
  map[h*rows+r] = e;
  if (atomicCAS(inverse+h*rows+e, -1, r) != -1) atomicExch(failure, 1);
}

}
