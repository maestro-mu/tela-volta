#pragma once

namespace rb {
template<class T>
__global__ void dual(const Node* nodes, const int* index, const int* ids, const T* p,
                     const double* norm, const double* dir, const double* children,
                     int s, double* scores, double2* next, int* failure) {
  const int r = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
  const int h = blockIdx.y;
  if (r >= s/64*64) return;
  const Node n = nodes[index[r/64]];
  const int i = h*s+ids[h*s+r], start = (h*(s/64)+n.first)*128;
  double x = 0, a = 0, b = 0;
#pragma unroll
  for (int j = lane; j < 128; j += 32) {
    const double v = p[i*128+j];
    x += v*dir[start+j];
    a += v*children[start+j];
    b += v*children[start+n.left*128+j];
  }
  const double length = fmax(1.e-12,norm[i]);
  x = sum32(x)/length;
  a = sum32(a)/length;
  b = sum32(b)/length;
  if (!lane) {
    if (!isfinite(x)) atomicExch(failure,1);
    scores[h*s+r] = isfinite(x) ? x : 0.;
    next[i] = {a,b};
  }
}

__global__ void reuse_scores(const Node* nodes, const int* parent, const int* ids,
                             const double2* next, int s, double* scores, int* failure) {
  const int r = blockIdx.x*256+threadIdx.x, base = blockIdx.y*s;
  if (r >= s/64*64) return;
  const Node n = nodes[parent[r/64]];
  const auto pair = next[base+ids[base+r]];
  const auto x = r/64 < n.first+n.left ? pair.x : pair.y;
  if (!isfinite(x)) atomicExch(failure,1);
  scores[base+r] = isfinite(x) ? x : 0.;
}
}  // namespace rb
