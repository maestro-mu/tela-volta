#pragma once

namespace tela::attn::compat::rb {
struct Node {
  int first, count, root, depth, left;
  bool refresh = false;
};

struct Tree {
  std::vector<Node> flat;
  std::vector<int> lookup, start{0};

  explicit Tree(int leaves) {
    std::vector<Node> layer{{0, leaves, 0, 0, 0}};
    while (int(layer.size()) < leaves) {
      std::vector<Node> next;
      for (auto n : layer) {
        if (!n.depth) {
          n.refresh = true;
          n.root = n.first;
          for (int v = n.count; v > 1 && n.depth < 4; v /= 2) ++n.depth;
        }
        n.left = (n.count+1)/2;
        lookup.insert(lookup.end(), n.count, int(flat.size()));
        flat.push_back(n);
        if (n.count == 1) next.push_back(n);
        else {
          next.push_back({n.first, n.left, n.root, n.depth-1, 0});
          next.push_back({n.first+n.left, n.count-n.left, n.root, n.depth-1, 0});
        }
      }
      start.push_back(int(flat.size()));
      layer.swap(next);
    }
  }
};

__device__ double sum32(double x) {
  for (int k = 16; k; k /= 2) x += __shfl_xor_sync(0xffffffff, x, k);
  return x;
}

template<class T>
__global__ void norms(const T* projected, double* norm, int* ids, int s, int* failure) {
  const int r = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
  if (r >= s) return;
  const int i = blockIdx.y*s + r;
  double sq = 0;
  for (int j = lane; j < 128; j += 32) {
    double v = projected[i*128+j];
    sq += v*v;
  }
  double length = sqrt(sum32(sq));
  if (!lane) {
    if (!isfinite(length)) atomicExch(failure, 1);
    norm[i] = isfinite(length) ? length : 0;
    ids[i] = r;
  }
}

template<int threads, class T>
__global__ void landmarks(const Node* nodes, int s, const int* ids, const T* p, const double* norm,
                          int* slots, int* mass, double* directions) {
  const Node n = nodes[blockIdx.x];
  if (n.count < 2) return;
  const int h = blockIdx.y, t = threadIdx.x, lane = t%32, warp = t/32;
  const int base = h*(s/64);
  int* location = slots+(base+n.root)*32;
  int* child = mass+(base+n.first)*32;
  __shared__ double center[32][128], scale[32], dot[32], best[16], v[2][128], inv[2], dir[128];
  __shared__ int weight[32], take[32], id[32], pair[16];
  if (t < 32) {
    if (n.refresh) {
      const int step = n.count*2;
      location[t] = ids[h*s+n.first*64+t*step+step/2];
      weight[t] = step;
    } else {
      weight[t] = child[t];
    }
    id[t] = h*s+location[t];
    scale[t] = 1./fmax(1.e-12, norm[id[t]]);
  }
  __syncthreads();
  for (int j = t; j < 4096; j += threads) center[j/128][j%128] = p[id[j/128]*128+j%128];
  __syncthreads();
  double far = -1.e30;
  int winner = 1024;
  constexpr int warps = threads/32;
  for (int k = warp; k < 32; k += warps) {
    const int a = threads == 256 || k < 16 ? k : 47-k;
    if (!weight[a]) continue;
    for (int b = a+1; b < 32; ++b) {
      if (!weight[b]) continue;
      double x = 0.;
      for (int j = lane; j < 128; j += 32) x += center[a][j]*center[b][j];
      const double d = 1.-sum32(x)*scale[a]*scale[b];
      if (d > far || (d == far && a*32+b < winner)) far = d, winner = a*32+b;
    }
  }
  if (!lane) best[warp] = far, pair[warp] = winner;
  __syncthreads();
  if (!t) {
    for (int i = 1; i < warps; ++i)
      if (best[i] > best[0] || (best[i] == best[0] && pair[i] < pair[0]))
        best[0] = best[i], pair[0] = pair[i];
    if (pair[0] == 1024) {
      int i = 0;
      while (i < 31 && !weight[i]) ++i;
      pair[0] = i*33;
    }
  }
  __syncthreads();
  const int side = t/128, col = t%128;
  const int capacity = n.left*64;
  for (int it = 0; it < 3; ++it) {
    double val = 0;
    if (t >= 256) val = 0;
    else if (it == 0) val = center[side ? pair[0]%32 : pair[0]/32][col];
    else {
      for (int j = 0; j < 32; ++j) val += (side ? weight[j]-take[j] : take[j])*center[j][col];
      val /= side ? n.count*64-capacity : capacity;
    }
    if (t < 256) v[side][col] = val;
    __syncthreads();
    if (warp < 2) {
      double sq = 0;
      for (int j = lane; j < 128; j += 32) sq += v[warp][j]*v[warp][j];
      const double m = sqrt(sum32(sq));
      if (!lane) inv[warp] = 1./fmax(m, 1.e-12);
    }
    __syncthreads();
    if (!side) dir[col] = v[1][col]*inv[1]-v[0][col]*inv[0];
    __syncthreads();
    if (it == 2) break;
    for (int i = warp; i < 32; i += warps) {
      double x = 0;
      for (int j = lane; j < 128; j += 32) x += center[i][j]*dir[j];
      x = sum32(x)*scale[i];
      if (!lane) dot[i] = x;
    }
    __syncthreads();
    if (t < 32) {
      int prefix = 0;
      for (int i = 0; i < 32; ++i)
        if (dot[i] < dot[t] || (dot[i] == dot[t] && i < t)) prefix += weight[i];
      take[t] = max(0, min(weight[t], capacity-prefix));
    }
    __syncthreads();
  }
  if (t < 32) {
    child[t] = take[t];
    child[32*n.left+t] = weight[t]-take[t];
  }
  if (t < 128) directions[(base+n.first)*128+t] = dir[t];
}

template<class T>
__global__ void row_scores(const Node* nodes, const int* index, const int* ids, const T* p,
                           const double* norm, const double* dir, int s, double* scores, int* failure) {
  int r = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
  const int h = blockIdx.y;
  if (r >= s/64*64) return;
  Node n = nodes[index[r/64]];
  const int i = h*s+ids[h*s+r];
  double dot = 0;
  if (n.count > 1) {
    const double* v = dir+(h*(s/64)+n.first)*128;
    for (int j = lane; j < 128; j += 32) dot += p[i*128+j]*v[j];
    dot = sum32(dot)/fmax(1.e-12, norm[i]);
  }
  if (!lane) {
    if (!isfinite(dot)) atomicExch(failure, 1);
    scores[h*s+r] = isfinite(dot) ? dot : 0.;
  }
}

using Key = unsigned long long;
__device__ Key ordered(double v) {
  const Key bits = __double_as_longlong(v == 0 ? 0. : v);
  return bits >> 63 ? ~bits : bits ^ (1ull<<63);
}

template<bool Tail>
__global__ void route(const Node* layer, int s, const double* scores, const int* in, int* out) {
  const Node n = Tail ? Node{} : layer[blockIdx.x];
  const int t = threadIdx.x, warp = t/32, lane = t%32;
  const int size = Tail ? s : n.count*64, cap = Tail ? s%64 : n.left*64;
  const int start = blockIdx.y*s + n.first*64;
  in += start;
  out += start;
  scores += start;
  if (cap == size || !cap) {
    for (int i = t; i < size; i += 256) out[i] = in[i];
    return;
  }
  __shared__ int hist[256], need, less[8], ties[8], used, equal;
  __shared__ Key prefix;
  if (!t) prefix = 0, need = cap, used = equal = 0;
  __syncthreads();
  Key mask = 0;
  for (int shift = 56; shift >= 0; shift -= 8) {
    hist[t] = 0;
    __syncthreads();
    for (int i = t; i < size; i += 256) {
      const Key k = ordered(Tail ? -scores[i] : scores[i]);
      if ((k & mask) == prefix) atomicAdd(&hist[(k>>shift)&255], 1);
    }
    __syncthreads();
    if (!t) {
      int bin = 0, a = need;
      while (bin < 255 && a > hist[bin]) a -= hist[bin++];
      prefix |= Key(bin)<<shift;
      need = a;
    }
    mask |= Key(255)<<shift;
    __syncthreads();
  }
  for (int j = 0; j < size; j += 256) {
    const int i = j+t;
    const Key k = i < size ? ordered(Tail ? -scores[i] : scores[i]) : ~Key(0);
    const unsigned lt = __ballot_sync(0xffffffff, k < prefix);
    const unsigned eq = __ballot_sync(0xffffffff, k == prefix);
    if (!lane) less[warp] = __popc(lt), ties[warp] = __popc(eq);
    __syncthreads();
    const unsigned lower = (1u<<lane)-1;
    int l = used+__popc(lt & lower), e = equal+__popc(eq & lower);
    for (int m = 0; m < warp; ++m) l += less[m], e += ties[m];
    if (i < size) {
      const bool chosen = k < prefix || (k == prefix && e < need);
      const int before = l+min(e, need);
      out[chosen ? (Tail ? size-cap : 0)+before : (Tail ? 0 : cap)+i-before] = in[i];
    }
    __syncthreads();
    if (!t) {
      for (int m = 0; m < 8; ++m) used += less[m], equal += ties[m];
    }
    __syncthreads();
  }
}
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
}
