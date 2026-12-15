#include "kernels/attn/compat/sparse.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include <cfloat>
#include <math_constants.h>
#include "kernels/attn/compat/numeric.cuh"
#include "kernels/attn/spark/reblock.h"
#include "kernels/common/reduce.cuh"
#include "kernels/common/regions.h"
#include "sparse/partition.cuh"
#include "sparse/projection.cuh"
#include "sparse/route.cuh"
#include "sparse/summary.cuh"
#include "sparse/values.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tela::attn::compat {
namespace {

static_assert(sparse::max_width == k_summary_columns && k_summary_columns <= 512);
constexpr std::size_t k_blas_bytes = 4u << 20;

void blas(cublasStatus_t rc) {
  if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(rc));
}

void validate_shape(SparseShape d) {
  if (d.rows < 1 || d.rows > 64 * k_summary_columns || d.heads < 1 || d.heads > 56 ||
      d.sparse < 1 || d.sparse > d.rows)
    throw std::invalid_argument("SM70 Spark requires 1 <= sparse <= rows <= 31744 and 1..56 heads");
}

struct Tables {
  int *order, *samples, *perm, *lookup, *sizes;
  rb::Node* nodes;
  void* workspace;
};

Tables state(Bump& b, SparseShape d, const rb::Tree& tree) {
  return {b.alloc<int>(d.rows), b.alloc<int>(d.sparse / 64), b.alloc<int>(d.heads * d.sparse),
          b.alloc<int>(tree.lookup.size()), b.alloc<int>((d.rows + 63) / 64),
          b.alloc<rb::Node>(tree.flat.size()), b.alloc(k_blas_bytes)};
}

struct Projection {
  double *packed, *projected, *x, *gram, *factor, *norm, *dir, *score;
  double2* next;
  double* children;
  int *temp, *slots, *weights;
};

struct Work {
  int *fail, *map, *inverse, *order;
  float *partial, *relative, *lse;
  double *means, *pool, *anchor;
  Buffers buffers{};
  sparse::Routing routing;
  sparse::Representatives reps;
  unsigned* bits;
  Projection projection;
};

Work carve(Bump& b, SparseShape d) {
  const int h = d.heads, count = d.sparse / 64, size = d.sparse * h;
  const int n = (d.rows + 63) / 64, tiles = n * h, items = d.rows * h;
  const int width = (n + 15) / 16 * 16, cells = h * width, padded = tiles * 64 * 128;
  const bool diag = d.policy != NumericPolicy::normal;
  Work w{};
  w.fail = b.alloc<int>(1);
  auto rb = b.fork();
  auto& p = w.projection;
  p.projected = rb.alloc<double>(size * 128);
  auto packed = rb.fork();
  p.packed = packed.alloc<double>(size * 128);
  p.x = packed.alloc<double>(h * count * 128);
  p.gram = packed.alloc<double>(h * 16384);
  p.factor = packed.alloc<double>(h * 16384);
  p.next = rb.alloc<double2>(size);
  p.children = rb.alloc<double>(h * count * 128);
  p.norm = rb.alloc<double>(size);
  p.dir = rb.alloc<double>(h * count * 128);
  p.score = rb.alloc<double>(size);
  p.temp = rb.alloc<int>(size);
  p.slots = rb.alloc<int>(h * count * 32);
  p.weights = rb.alloc<int>(h * count * 32);

  w.map = b.alloc<int>(items);
  w.inverse = b.alloc<int>(items);
  w.order = b.alloc<int>(tiles);
  w.partial = b.alloc<float>(h * 128);
  w.relative = diag ? b.alloc<float>(items) : nullptr;
  w.lse = b.alloc<float>(items);
  w.means = b.alloc<double>(tiles * 128);
  w.pool = b.alloc<double>(tiles * 128);
  w.anchor = b.alloc<double>(h * 128);
  w.bits = b.alloc<unsigned>(tiles * ((n + 31) / 32));
  w.routing = {b.alloc<int>(tiles * n), b.alloc<int>(tiles), n, b.alloc<unsigned>(2 * h)};
  w.reps = {b.alloc<double>(2 * cells * 128), b.alloc<double>(cells), b.alloc<__half>(2 * cells * 128),
            b.alloc<float>(cells), b.alloc<int>(cells), diag ? b.alloc<double4>(cells) : nullptr, n, width};
  w.buffers = {nullptr, nullptr, nullptr, b.alloc<__half>(padded), b.alloc<__half>(padded), b.alloc<__half>(padded),
               b.alloc<float>(padded), nullptr, b.alloc<int>(items), b.alloc<int>(items), b.alloc<int>(h),
               b.alloc<unsigned>(2 * h + 2), nullptr, nullptr, diag ? b.alloc<double2>(items) : nullptr,
               diag ? b.alloc<double2>(items) : nullptr, diag ? b.alloc<float>(h) : nullptr};
  b.take_max(packed);
  b.take_max(rb);
  return w;
}

}

std::size_t scratch_bytes(SparseShape shape) {
  validate_shape(shape);
  auto b = Bump::measure();
  carve(b, shape);
  return b.bytes();
}

struct Sparse::Impl {
  SparseShape shape;
  int keep, device;
  cudaStream_t stream;
  rb::Tree tree;
  cublasHandle_t handle{};
  Tables tables{};
  kernels::Region storage{};

  Impl(SparseShape d, float topk, int device, cudaStream_t stream)
      : shape(d), device(device), stream(stream), tree(d.sparse / 64) {
    const int count = d.sparse / 64;
    keep = topk == 1.f ? count : std::clamp(int(std::nearbyint(double(topk) * count)), 1, count - 1);
    blas(cublasCreate(&handle));
  }

  void project(Execution e, Projection p, int* fail);
};

Sparse::Sparse(SparseShape d, float topk, int device, cudaStream_t stream) {
  validate_shape(d);
  if (!(topk > 0 && topk <= 1) || (topk < 1 && d.sparse < 128))
    throw std::invalid_argument("SM70 Spark invalid selection");
  gpu::DeviceGuard guard(device);
  if (stream) {
    int owner = -1;
    CUDA_CHECK(cudaStreamGetDevice(stream, &owner));
    if (owner != device) throw std::invalid_argument("SM70 Spark stream device mismatch");
  }
  impl_ = std::make_unique<Impl>(d, topk, device, stream);
}

Sparse::~Sparse() {
  gpu::NothrowDeviceGuard guard(impl_->device);
  gpu::drain_stream(impl_->stream);
  (void)cublasDestroy(impl_->handle);
}

std::size_t Sparse::state_bytes() const {
  auto measure = Bump::measure();
  state(measure, impl_->shape, impl_->tree);
  return measure.bytes();
}

void Sparse::bind(std::span<const int> order, void* memory, std::size_t bytes) {
  auto& m = *impl_;
  const auto [rows, heads, s, policy] = m.shape;
  if (m.tables.perm || order.size() != std::size_t(rows) || !memory || bytes < state_bytes())
    throw std::invalid_argument("SM70 Spark invalid state or layout");
  std::vector<char> seen(rows);
  for (int r : order) {
    if (r < 0 || r >= rows || seen[r]) throw std::invalid_argument("SM70 Spark non-bijective layout");
    seen[r] = 1;
  }
  gpu::DeviceGuard guard(m.device);
  kernels::aligned(memory, 256);
  gpu::require_device_pointer(memory, m.device);
  auto b = Bump::over(memory, bytes);
  const auto t = state(b, m.shape, m.tree);
  const auto samples = hilbert_samples({1, 1, s});
  std::vector<int> lengths((rows + 63) / 64, 64);
  lengths.back() = 1 + (rows - 1) % 64;
  blas(cublasSetStream(m.handle, m.stream));
  blas(cublasSetWorkspace(m.handle, t.workspace, k_blas_bytes));
  auto upload = [&](auto* dst, const auto& data) {
    if (!data.empty())
      CUDA_CHECK(cudaMemcpyAsync(dst, data.data(), data.size() * sizeof(*dst), cudaMemcpyHostToDevice, m.stream));
  };
  upload(t.order, order);
  upload(t.samples, samples);
  upload(t.sizes, lengths);
  upload(t.lookup, m.tree.lookup);
  upload(t.nodes, m.tree.flat);
  gpu::sync_setup(m.stream);
  m.tables = t;
  m.storage = {memory, bytes};
}

int* Sparse::permutation() const { return impl_->tables.perm; }

void Sparse::Impl::project(Execution e, Projection p, int* fail) {
  const int h = shape.heads, s = shape.sparse, count = s / 64;
  const double scale = 1. / count, one = 1., zero = 0.;
  rb::sample_q<<<dim3(count,h),128,0,stream>>>(e.memory.q,tables.order,tables.samples,count,p.x,fail);
  CUDA_CHECK(cudaGetLastError());
  rb::center_q<<<dim3(4,h),256,0,stream>>>(p.x,count);
  CUDA_CHECK(cudaGetLastError());
  blas(cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_T, 128,128,count,
       &scale,p.x,128,128*count,p.x,128,128*count,&zero,p.gram,128,16384,h));
  rb::cholesky<<<h,512,0,stream>>>(p.gram,p.factor,fail);
  CUDA_CHECK(cudaGetLastError());
  rb::pack_k<<<dim3(s,h),128,0,stream>>>(e.memory.k,tables.order,p.packed,fail);
  CUDA_CHECK(cudaGetLastError());
  blas(cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 128,s,128,
       &one,p.factor,128,16384,p.packed,128,s*128,&zero,p.projected,128,s*128,h));

  const dim3 grid((s + 7) / 8, h);
  int* a = tree.start.size() % 2 ? tables.perm : p.temp;
  int* b = a == tables.perm ? p.temp : tables.perm;
  rb::norms<<<grid,256,0,stream>>>(p.projected,p.norm,b,s,fail);
  CUDA_CHECK(cudaGetLastError());
  rb::route<true><<<dim3(1,h),256,0,stream>>>(nullptr,s,p.norm,b,a);
  CUDA_CHECK(cudaGetLastError());
  if (s % 64 && tree.start.size() > 1)
    CUDA_CHECK(cudaMemcpy2DAsync(b+count*64,s*4,a+count*64,s*4,(s%64)*4,h,cudaMemcpyDeviceToDevice,stream));

  bool ready = false;
  for (int i = 0; i + 1 < int(tree.start.size()); ++i) {
    const dim3 groups(tree.start[i+1] - tree.start[i], h);
    const bool pair = !ready && i + 2 < int(tree.start.size()) &&
        std::all_of(tree.flat.begin() + tree.start[i], tree.flat.begin() + tree.start[i+1],
                    [](const rb::Node& n) { return n.count >= 4 && n.depth >= 2; });
    auto directions = [&](int level, double* dst) {
      const dim3 blocks(tree.start[level+1] - tree.start[level], h);
      rb::landmarks<512><<<blocks,512,0,stream>>>(tables.nodes+tree.start[level],s,a,p.projected,
                                                p.norm,p.slots,p.weights,dst);
      CUDA_CHECK(cudaGetLastError());
    };
    if (!ready) directions(i, p.dir);
    if (pair) directions(i+1, p.children);
    if (ready)
      rb::reuse_scores<<<dim3((s+255)/256,h),256,0,stream>>>(tables.nodes,tables.lookup+(i-1)*count,
                                                            a,p.next,s,p.score,fail);
    else if (pair)
      rb::dual<<<grid,256,0,stream>>>(tables.nodes,tables.lookup+i*count,a,p.projected,p.norm,
                                      p.dir,p.children,s,p.score,p.next,fail);
    else
      rb::row_scores<<<grid,256,0,stream>>>(tables.nodes,tables.lookup+i*count,a,p.projected,p.norm,p.dir,s,p.score,fail);
    CUDA_CHECK(cudaGetLastError());
    ready = pair;
    rb::route<false><<<groups,256,0,stream>>>(tables.nodes+tree.start[i],s,p.score,a,b);
    CUDA_CHECK(cudaGetLastError());
    std::swap(a,b);
  }
}

namespace {

void mark(cudaEvent_t event, cudaStream_t stream) {
  if (event) CUDA_CHECK(cudaEventRecord(event, stream));
}

void prepare(Execution e, Work w, generate::ShapeInfo d, cudaStream_t stream) {
  const int h = d.heads, n = d.tiles, tail = (n * 64 - d.rows) * h * 128;
  if (tail) {
    for (auto* plane : {e.memory.half_q, e.memory.half_k, e.memory.half_v})
      CUDA_CHECK(cudaMemsetAsync(plane + d.rows * h * 128, 0, tail * sizeof(__half), stream));
  }
  CUDA_CHECK(cudaMemsetAsync(e.memory.scaled, 0, (2 * h + 2) * sizeof(unsigned), stream));
  CUDA_CHECK(cudaMemsetAsync(w.routing.written, 0, 2 * h * sizeof(unsigned), stream));
  const dim3 grid(n,h), pairs((n+15)/16,(n+15)/16,h), block(16,16);
  generate::means<<<grid,128,0,stream>>>(d,e.memory.q,w.means,e.admission);
  CUDA_CHECK(cudaGetLastError());
  generate::means<<<grid,128,0,stream>>>(d,e.memory.k,w.pool,e.admission);
  CUDA_CHECK(cudaGetLastError());
  generate::anchor<<<h,128,0,stream>>>(d,w.means,w.anchor,e.admission);
  CUDA_CHECK(cudaGetLastError());
  generate::scores<double><<<pairs,block,0,stream>>>(n,w.means,w.pool,w.routing.ids);
  CUDA_CHECK(cudaGetLastError());
  generate::select_keys<<<grid,512,0,stream>>>(d,w.routing.ids,w.routing.counts,e.admission);
  CUDA_CHECK(cudaGetLastError());
  generate::complement<<<grid,512,0,stream>>>(d,w.routing.ids,w.routing.counts,w.bits,e.admission);
  CUDA_CHECK(cudaGetLastError());
  const auto r = w.reps;
  if (d.keep < d.sparse / 64) {
    generate::summarize<<<grid,128,0,stream>>>(d,w.anchor,e.memory.k,e.memory.v,r.width,r.kv,r.bias,e.admission);
    CUDA_CHECK(cudaGetLastError());
  }
  rb::value_peaks<<<dim3(128,h),128,0,stream>>>(e,w.partial);
  CUDA_CHECK(cudaGetLastError());
  auto pack = [&]<bool diag>() {
    rb::value_scale<diag><<<h,128,0,stream>>>(e,w.partial);
    CUDA_CHECK(cudaGetLastError());
    quantize_interleaved(e, w.map, stream);
    rb::pack_v<diag><<<dim3(d.rows,h),128,0,stream>>>(e,w.map);
    CUDA_CHECK(cudaGetLastError());
    if (d.keep < d.sparse / 64) {
      sparse::convert<diag><<<h*r.width,128,0,stream>>>(e,r);
      CUDA_CHECK(cudaGetLastError());
      if constexpr (diag) {
        sparse::summary_budget<<<h,128,0,stream>>>(e,r);
        CUDA_CHECK(cudaGetLastError());
      }
    }
  };
  if (e.policy == NumericPolicy::normal) pack.template operator()<false>();
  else pack.template operator()<true>();
  sparse::cluster<<<h,512,0,stream>>>(w.bits,n,d.sparse/64,w.order);
  CUDA_CHECK(cudaGetLastError());
}

void apply(Execution e, Work w, const int* sizes, bool summary, cudaStream_t stream) {
  using namespace sparse;
  const int rows = e.keys, h = e.shape.heads, n = w.routing.tiles, padded = n * 64;
  const auto& b = e.memory;
  const auto& r = w.reps;
  const FloatSparse::DirectParams p{reinterpret_cast<Half*>(b.half_q), reinterpret_cast<Half*>(b.half_k),
      reinterpret_cast<Half*>(b.half_v), b.out, padded, padded, h, e.scale, w.routing.ids, w.routing.counts, sizes, n};
  const Summary s{r.converted, r.converted + h*r.width*128, r.offset, w.bits, n, r.width};
  const dim3 grid(n,h), sub((rows+15)/16,h);
  const Schedule plan{w.order};
  const bool fuse = summary && e.policy == NumericPolicy::normal;
  if (fuse)
    fused<<<grid,128,16*max_width*sizeof(float),stream>>>(p,e,w.routing,plan,s,r.shifts);
  else
    fast<<<grid,128,sizeof(FloatSparse::SharedStorage),stream>>>(p,e,w.routing,plan);
  CUDA_CHECK(cudaGetLastError());
  auto run = [&]<bool diag>() {
    selected<diag><<<grid,128,sizeof(Storage),stream>>>(e,w.routing,w.relative);
    CUDA_CHECK(cudaGetLastError());
    if (summary) {
      sparse::apply<diag,false><<<sub,128,16*max_width*6,stream>>>(b.half_q,s,w.routing.counts,b.out,e.lse,
          rows,e.scale,e,r.shifts,w.relative,fuse);
      CUDA_CHECK(cudaGetLastError());
    }
  };
  if (e.policy == NumericPolicy::normal) run.template operator()<false>();
  else run.template operator()<true>();
}

}

void Sparse::attend(const Component& component, float* qkv, void* scratch, std::size_t bytes,
                    bool reuse, SparseTrace trace) {
  auto& m = *impl_;
  if ((!reuse && m.shape.sparse < 64) || !m.tables.perm || !component.binding_) throw std::invalid_argument("SM70 Spark missing plan");
  const auto& binding = *component.binding_;
  const auto& a = binding.request;
  const auto shape = binding.shape;
  const auto [rows,h,s,policy] = m.shape;
  const int width = h * 128;
  const auto* input = std::get_if<Raw<float>>(&a.input);
  const auto* out = std::get_if<View<float>>(&a.output);
  if (binding.device != m.device || binding.stream != m.stream || !binding.fast ||
      shape.queries != rows || shape.keys != rows || shape.batches != 1 || shape.heads != h ||
      shape.dim != 128 || shape.value_dim != 128 || a.policy != policy || !a.lse ||
      !input || !out || out->row_stride != width || out->head_stride != 128 ||
      !qkv || input->q.data != qkv || input->k.data != qkv+width || input->v.data != qkv+2*width ||
      a.scale != 1.f / std::sqrt(128.f))
    throw std::invalid_argument("SM70 Spark requires full unmasked FP32 self-attention with packed QKV");
  for (auto view : {input->q, input->k, input->v})
    if (view.row_stride != 3 * width || view.head_stride != 128)
      throw std::invalid_argument("SM70 Spark requires 3*width row stride");

  // First 3 reads are QKV.
  const kernels::Region packed{qkv, std::size_t(rows) * 3 * width * sizeof(float)};
  for (auto param : std::span(binding.reads).subspan(3))
    kernels::disjoint(packed, {param.data, param.bytes});

  gpu::DeviceGuard guard(m.device);
  auto stream = m.stream;
  cudaStreamCaptureStatus capture{};
  CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) throw std::runtime_error("SM70 Spark requires eager execution");
  kernels::aligned(scratch, 256);
  kernels::disjoint({scratch, bytes}, m.storage);
  for (auto regions : {std::span(binding.reads), std::span(binding.writes)})
    for (auto r : regions) {
      kernels::disjoint({scratch, bytes}, {r.data, r.bytes});
      kernels::disjoint(m.storage, {r.data, r.bytes});
    }
  gpu::require_device_pointer(scratch, m.device);
  auto bump = Bump::over(scratch, bytes);
  auto w = carve(bump, m.shape);
  w.buffers.q = qkv;
  w.buffers.k = qkv + width;
  w.buffers.v = qkv + 2 * width;
  Execution e{shape,w.buffers,w.lse,a.admission,rows,a.scale,true,policy,a.warnings};
  CUDA_CHECK(cudaMemsetAsync(e.admission, 0, sizeof(unsigned), stream));
  if (e.warnings) CUDA_CHECK(cudaMemsetAsync(e.warnings, 0, sizeof(unsigned), stream));
  CUDA_CHECK(cudaMemsetAsync(w.fail, 0, sizeof(int), stream));
  transform_interleaved(*input, e, stream);
  mark(trace.transformed, stream);
  if (!reuse) m.project(e, w.projection, w.fail);
  mark(trace.reblocked, stream);
  CUDA_CHECK(cudaMemsetAsync(w.inverse, 0xff, rows*h*sizeof(int), stream));
  rb::mapping<<<dim3((rows+255)/256,h),256,0,stream>>>(rows,s,m.tables.order,m.tables.perm,w.map,w.inverse,w.fail);
  CUDA_CHECK(cudaGetLastError());
  prepare(e,w,{rows,h,w.routing.tiles,s,m.keep,w.map},stream);
  mark(trace.prepared, stream);
  apply(e,w,m.tables.sizes,m.keep < s/64,stream);
  mark(trace.attended, stream);
  sparse::check_result<<<1024,256,0,stream>>>(e,w.routing);
  CUDA_CHECK(cudaGetLastError());
  rb::restore_scatter<<<dim3(rows,h),128,0,stream>>>(e,w.inverse,out->data,a.lse,w.fail);
  CUDA_CHECK(cudaGetLastError());
  rb::invalidate<<<1024,256,0,stream>>>(e,out->data,a.lse);
  CUDA_CHECK(cudaGetLastError());
  mark(trace.restored, stream);
}

}
