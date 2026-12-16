#include "volta/component_oracle.h"
#include "core/arena.h"
#include "core/cuda_raii.h"

#include <array>
#include <chrono>
#include <cstdlib>

using namespace tela;
using namespace component_test;

namespace {

template<class T> struct Device {
  Arena memory;
  T* data = nullptr;
  std::size_t count = 0;
  explicit Device(std::size_t n) : count(n) {
    memory.resize(std::max<std::size_t>(256, n * sizeof(T)));
    data = reinterpret_cast<T*>(memory.at(0));
  }
  void upload(const std::vector<T>& values, cudaStream_t stream) {
    check::require(values.size() == count, "upload size");
    if (count) CUDA_CHECK(cudaMemcpyAsync(data, values.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
  }
  std::vector<T> download(cudaStream_t stream) const {
    std::vector<T> result(count);
    if (count) CUDA_CHECK(cudaMemcpyAsync(result.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    return result;
  }
};

template<class T> T cast(float value) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(value);
  else return value;
}

struct Spec {
  const char* name;
  dense::Shape shape;
  int layout = 0, range = 0, rope = 0;
  bool norm = false, causal = false, segmented = false, prefix = false, padding = false, weighted = false;
  int offset = 0;
  int pairs = 0;
  bool unweighted = false, distinct_rope = false, zero_weights = false;
  bool zero_prefix_weights = false, raw_half = false;
  float scale = .137f;
};

template<class T, class Out> struct Fixture {
  Spec spec;
  dense::Shape s;
  std::vector<T> input;
  std::array<dense::View<const T>, 3> views;
  std::vector<__nv_bfloat16> norm, matrix, prefix_data;
  std::vector<float2> split;
  std::vector<float> weights, prefix_weights;
  std::vector<std::int32_t> q_lengths, k_lengths, p_lengths;
  std::vector<dense::Segment> segments;
  std::vector<dense::Prefix> prefixes;
  dense::Transform qt, kt;
  dense::Request host;
  gpu::Stream stream = gpu::Stream::create();
  Device<T> device_input;
  Device<Out> output;
  Device<float> lse;
  Device<unsigned> status{1}, warnings{1};
  Device<__nv_bfloat16> device_norm, device_matrix, device_prefix;
  Device<float2> device_split;
  Device<float> device_weights, device_prefix_weights;
  Device<std::int32_t> device_q_lengths, device_k_lengths, device_p_lengths;

  explicit Fixture(Spec value) : spec(value), s(value.shape),
      input(std::size_t(s.batches) * std::max({s.queries, s.keys, 1}) * (s.heads * s.dim + s.kv_heads * (s.dim + s.value_dim)) * 3),
      norm(s.dim), matrix(std::size_t(s.batches) * std::max({s.queries, s.keys, 1}) * s.dim * 4),
      prefix_data(std::size_t(s.batches) * s.kv_heads * 16 * (s.dim + s.value_dim) * 2),
      split(std::size_t(s.batches) * std::max({s.queries, s.keys, 1}) * s.dim),
      weights(std::size_t(s.batches) * s.keys, 1), prefix_weights(std::size_t(s.batches) * 16, 1),
      q_lengths(s.batches, s.queries), k_lengths(s.batches, s.keys), p_lengths(s.batches, 3),
      device_input(input.size()), output(std::size_t(s.batches) * s.queries * s.heads * s.value_dim),
      lse(std::size_t(s.batches) * s.queries * s.heads), device_norm(norm.size()), device_matrix(matrix.size()),
      device_prefix(prefix_data.size()), device_split(split.size()), device_weights(weights.size()),
      device_prefix_weights(prefix_weights.size()), device_q_lengths(q_lengths.size()), device_k_lengths(k_lengths.size()),
      device_p_lengths(p_lengths.size()) {
    initialize();
  }

  void initialize() {
    const int rows = std::max({s.queries, s.keys, 1});
    const auto plane = std::size_t(s.batches) * rows * (s.heads * s.dim + s.kv_heads * (s.dim + s.value_dim));
    for (int i = 0; i < 3; ++i) {
      const int heads = i ? s.kv_heads : s.heads, dim = i == 2 ? s.value_dim : s.dim, n = i ? s.keys : s.queries;
      auto v = layout<const T>(input.data() + i * plane, n, heads, dim, s.batches, spec.layout);
      if (spec.layout == 2) {
        const int row_stride = s.heads * s.dim + s.kv_heads * (s.dim + s.value_dim);
        v = {input.data() + (i == 0 ? 0 : i == 1 ? s.heads * s.dim : (s.heads + s.kv_heads) * s.dim),
            row_stride, dim, std::int64_t(rows) * row_stride};
      }
      views[i] = v;
      for (int b = 0; b < s.batches; ++b) for (int row = 0; row < n; ++row)
        for (int h = 0; h < heads; ++h) for (int d = 0; d < dim; ++d) {
          float x = float((row * 31 + d * 7 + h * 17 + b * 13 + i * 11) % 47 - 23) / 32;
          if (spec.range == 1) x = std::ldexp(x, i == 0 ? 15 + row % 3 : i == 1 ? -15 : 0);
          if (spec.range == 2 && i < 2) x *= row % 2 ? 1e30f : 200000.f;
          if (spec.range == 3) x = i == 2 ? .25f : 0;
          if (spec.range == 4 && i < 2) x *= 1e-38f;
          if (spec.range == 5) x = i < 2 ? 0 : (row % 2 ? -1.f : 1.f);
          if (spec.range == 6) x = i < 2 ? 0 : std::ldexp(x, h % 2 ? -50 : 70);
          if (spec.range == 7 && i < 2) x = 1e30f;
          if (spec.range == 8 && i == 0 && row == 0) x = 1e30f;
          input[v.data - input.data() + at(v, b, row, h, d)] = cast<T>(x);
        }
    }
    for (int d = 0; d < s.dim; ++d) norm[d] = __float2bfloat16_rn(.75f + float(d % 9) / 32);
    const int pairs = spec.pairs ? spec.pairs : s.dim == 128 ? 48 : s.dim == 72 ? 36 : 24;
    for (int table = 0; table < 2; ++table) for (int b = 0; b < s.batches; ++b) for (int row = 0; row < rows; ++row) for (int d = 0; d < pairs; ++d) {
      const float angle = (row + 3 * b + 1 + 7 * table) * (d + 1) * .03125f;
      const auto index = ((std::size_t(table) * s.batches + b) * rows + row) * pairs + d;
      split[index] = {std::cos(angle), std::sin(angle)};
      for (int j = 0; j < 4; ++j)
        matrix[4 * index + j] = __float2bfloat16_rn(j % 3 == 0 ? std::cos(angle) : j == 1 ? -std::sin(angle) : std::sin(angle));
    }
    qt.norm = kt.norm = {spec.norm ? 1e-5f : 0, spec.norm && !spec.unweighted ? norm.data() : nullptr};
    if (spec.rope == 1) qt.rope = kt.rope = dense::SplitRope{split.data(), pairs, pairs, std::int64_t(rows) * pairs};
    if (spec.rope == 2) qt.rope = kt.rope = dense::MatrixRope{matrix.data(), pairs, 4 * pairs, std::int64_t(rows) * 4 * pairs};
    if (spec.distinct_rope) std::visit([&](auto& rope) {
      using R = std::decay_t<decltype(rope)>;
      if constexpr (!std::is_same_v<R, std::monostate>) rope.data += s.batches * rope.batch_stride;
    }, kt.rope);
    if (spec.padding) {
      q_lengths[0] = std::max(0, s.queries - 2);
      k_lengths[0] = std::max(0, s.keys - 3);
      p_lengths[0] = 2;
    }
    if (spec.weighted) for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = i % 5 == 0 ? 0.f : i % 3 == 0 ? .25f : 2.f;
    for (std::size_t i = 0; i < prefix_weights.size(); ++i) prefix_weights[i] = i % 5 == 0 ? 0.f : i % 3 == 0 ? .25f : 2.f;
    if (spec.zero_weights) std::fill(weights.begin(), weights.end(), 0.f);
    if (spec.zero_prefix_weights) std::fill(prefix_weights.begin(), prefix_weights.end(), 0.f);
    if (spec.segmented) segments = {{0, s.queries / 2, 0, s.keys / 2, spec.prefix ? 0 : -1, spec.offset},
        {s.queries / 2, s.queries, s.keys / 2, s.keys, spec.prefix ? 1 : -1, spec.offset}};
    else segments = {{0, s.queries, 0, s.keys, spec.prefix ? 0 : -1, spec.offset}};
    if (spec.range == 8) segments = {{0, 1, 0, 0}, {1, s.queries, 0, s.keys}};
    if (spec.prefix) for (int slot = 0; slot < 2; ++slot) {
      const int n = slot ? 7 : 3, stride = 16;
      auto* data = prefix_data.data() + std::size_t(slot) * s.batches * s.kv_heads * stride * (s.dim + s.value_dim);
      dense::Prefix p{{data, s.dim, stride * s.dim, std::int64_t(s.kv_heads) * stride * s.dim},
          {data + std::size_t(s.batches) * s.kv_heads * stride * s.dim, s.value_dim, stride * s.value_dim,
           std::int64_t(s.kv_heads) * stride * s.value_dim}, n, spec.padding && !slot ? p_lengths.data() : nullptr,
          spec.weighted ? prefix_weights.data() : nullptr};
      for (int b = 0; b < s.batches; ++b) for (int row = 0; row < stride; ++row) for (int h = 0; h < s.kv_heads; ++h) {
        for (int d = 0; d < s.dim; ++d) prefix_data[at(p.k, b, row, h, d) + (data - prefix_data.data())] = __float2bfloat16_rn(float((d + row + slot) % 13 - 6) / 16);
        const auto base = p.v.data - prefix_data.data();
        for (int d = 0; d < s.value_dim; ++d) prefix_data[base + at(p.v, b, row, h, d)] = __float2bfloat16_rn(row < n ? float((d * 3 + row) % 11 - 5) / 16 : 1e30f);
      }
      prefixes.push_back(p);
    }
    for (int b = 0; b < s.batches; ++b) {
      for (int row = 0; row < s.queries; ++row) if (spec.padding && row >= q_lengths[b])
        for (int h = 0; h < s.heads; ++h) for (int d = 0; d < s.dim; ++d)
          input[views[0].data - input.data() + at(views[0], b, row, h, d)] = cast<T>(NAN);
      for (int row = 0; row < s.keys; ++row)
        if ((spec.padding && row >= k_lengths[b]) || (spec.weighted && weights[std::size_t(b) * s.keys + row] == 0))
          for (int i = 1; i < 3; ++i) for (int h = 0; h < s.kv_heads; ++h) for (int d = 0; d < (i == 1 ? s.dim : s.value_dim); ++d)
            input[views[i].data - input.data() + at(views[i], b, row, h, d)] = cast<T>(NAN);
      for (std::size_t slot = 0; slot < prefixes.size(); ++slot) for (int row = 0; row < prefixes[slot].rows; ++row) {
        const auto& p = prefixes[slot];
        const bool ignored = (!spec.segmented && slot == 1) || (p.lengths && row >= p_lengths[b]) ||
            (p.weights && prefix_weights[std::size_t(b) * p.rows + row] == 0);
        if (ignored) for (int h = 0; h < s.kv_heads; ++h) {
          for (int d = 0; d < s.dim; ++d) prefix_data[p.k.data - prefix_data.data() + at(p.k, b, row, h, d)] = __float2bfloat16_rn(NAN);
          for (int d = 0; d < s.value_dim; ++d) prefix_data[p.v.data - prefix_data.data() + at(p.v, b, row, h, d)] = __float2bfloat16_rn(1e30f);
        }
      }
    }
    if constexpr (std::is_same_v<T, __half>) {
      if (spec.raw_half) host.input = dense::Raw<T>{views[0], views[1], views[2], qt, kt};
      else host.input = dense::Prepared{views[0], views[1], views[2]};
    }
    else host.input = dense::Raw<T>{views[0], views[1], views[2], qt, kt};
    host.output = layout<Out>(nullptr, s.queries, s.heads, s.value_dim, s.batches, spec.layout == 1 ? 1 : 0);
    host.scale = spec.scale;
    host.causal = spec.causal;
    host.segments = segments;
    host.prefixes = prefixes;
    host.query_lengths = spec.padding ? q_lengths.data() : nullptr;
    host.key_lengths = spec.padding ? k_lengths.data() : nullptr;
    host.weights = spec.weighted ? weights.data() : nullptr;
    host.policy = dense::NumericPolicy::strict;
  }

  dense::Request upload() {
    device_input.upload(input, stream); device_norm.upload(norm, stream); device_matrix.upload(matrix, stream);
    device_split.upload(split, stream); device_prefix.upload(prefix_data, stream);
    device_weights.upload(weights, stream); device_prefix_weights.upload(prefix_weights, stream);
    device_q_lengths.upload(q_lengths, stream); device_k_lengths.upload(k_lengths, stream); device_p_lengths.upload(p_lengths, stream);
    auto result = host;
    auto upload_raw = [&](auto& raw) {
      for (auto* v : {&raw.q, &raw.k, &raw.v}) v->data = device_input.data + (v->data - input.data());
      if constexpr (!std::is_same_v<std::decay_t<decltype(raw)>, dense::Prepared>) {
        for (auto* transform : {&raw.query, &raw.key}) {
          if (transform->norm.weight) transform->norm.weight = device_norm.data;
          std::visit([&](auto& rope) {
            using R = std::decay_t<decltype(rope)>;
            if constexpr (std::is_same_v<R, dense::SplitRope>) rope.data = device_split.data + (rope.data - split.data());
            else if constexpr (std::is_same_v<R, dense::MatrixRope>) rope.data = device_matrix.data + (rope.data - matrix.data());
          }, transform->rope);
        }
      }
    };
    if constexpr (std::is_same_v<T, __half>) {
      if (spec.raw_half) upload_raw(std::get<dense::Raw<T>>(result.input));
      else upload_raw(std::get<dense::Prepared>(result.input));
    }
    else upload_raw(std::get<dense::Raw<T>>(result.input));
    std::get<dense::View<Out>>(result.output).data = output.data;
    for (auto& p : prefixes) {
      p.k.data = device_prefix.data + (p.k.data - prefix_data.data());
      p.v.data = device_prefix.data + (p.v.data - prefix_data.data());
      if (p.lengths) p.lengths = device_p_lengths.data;
      if (p.weights) p.weights = device_prefix_weights.data;
    }
    result.prefixes = prefixes;
    result.lse = lse.data; result.admission = status.data; result.warnings = warnings.data;
    result.query_lengths = spec.padding ? device_q_lengths.data : nullptr;
    result.key_lengths = spec.padding ? device_k_lengths.data : nullptr;
    result.weights = spec.weighted ? device_weights.data : nullptr;
    return result;
  }
};

struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() noexcept { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};

void snapshot_transform(Graph& graph, cudaEvent_t event, const float* source, float* target, std::size_t count,
                        int kernels = 0) {
  if (!count) return;
  std::size_t size = 0;
  CUDA_CHECK(cudaGraphGetNodes(graph.graph, nullptr, &size));
  std::vector<cudaGraphNode_t> nodes(size);
  CUDA_CHECK(cudaGraphGetNodes(graph.graph, nodes.data(), &size));
  for (auto node : nodes) {
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeEventRecord) continue;
    cudaEvent_t recorded = nullptr;
    CUDA_CHECK(cudaGraphEventRecordNodeGetEvent(node, &recorded));
    if (recorded != event) continue;
    std::size_t successors = 0;
    CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, nullptr, &successors));
    std::vector<cudaGraphNode_t> next(successors);
    CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, next.data(), &successors));
    for (int i = 0; i < kernels; ++i) {
      check::require(next.size() == 1, "prepared event has one kernel successor");
      node = next[0];
      CUDA_CHECK(cudaGraphNodeGetType(node, &type));
      check::require(type == cudaGraphNodeTypeKernel, "snapshot follows kernel");
      CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, nullptr, &successors));
      next.resize(successors);
      CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, next.data(), &successors));
    }
    cudaGraphNode_t copy = nullptr;
    CUDA_CHECK(cudaGraphAddMemcpyNode1D(&copy, graph.graph, &node, 1, target, source, count * sizeof(float), cudaMemcpyDeviceToDevice));
    for (auto after : next) CUDA_CHECK(cudaGraphAddDependencies(graph.graph, &copy, &after, 1));
    return;
  }
  throw std::runtime_error("transformed event missing from oracle graph");
}

void print_errors(Spec spec, const Metrics& raw, const Metrics& prepared) {
  std::printf("component_errors {\"case\":\"%s\",\"queries\":%d,\"keys\":%d,\"heads\":%d,\"kv_heads\":%d,\"dim\":%d,\"value_dim\":%d,\"batches\":%d",
      spec.name, spec.shape.queries, spec.shape.keys, spec.shape.heads, spec.shape.kv_heads,
      spec.shape.dim, spec.shape.value_dim, spec.shape.batches);
  for (const auto& entry : {std::pair{"raw_head_max_abs", &raw.heads}, {"raw_query_max_abs", &raw.rows},
                           {"prepared_head_max_abs", &prepared.heads}, {"prepared_query_max_abs", &prepared.rows}}) {
    std::printf(",\"%s\":[", entry.first);
    for (std::size_t i = 0; i < entry.second->size(); ++i) std::printf("%s%.9g", i ? "," : "", (*entry.second)[i]);
    std::printf("]");
  }
  std::printf("}\n");
}

template<class T, class Out>
void run(Spec spec, bool reuse_q = true, dense::NumericPolicy policy = dense::NumericPolicy::strict) {
  Fixture<T, Out> f(spec);
  Reference raw(f.s, f.host);
  auto request = f.upload();
  request.reuse_staged_q = reuse_q;
  request.policy = policy;
  auto component = dense::plan(f.s, request, 0, f.stream);
  Arena scratch;
  scratch.resize(component.scratch_bytes());
  CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xff, scratch.capacity(), f.stream));
  auto execute = [&] { dense::attend(component, scratch.at(0), scratch.capacity(), f.stream); };
  execute();
  const auto output = f.output.download(f.stream);
  const auto lse = f.lse.download(f.stream);
  const auto admission = f.status.download(f.stream)[0];
  check::require(admission == dense::success, std::string(spec.name) + " admission=" + std::to_string(admission));
  std::vector<int> queries(f.s.queries);
  std::iota(queries.begin(), queries.end(), 0);
  const auto out_layout = std::get<dense::View<Out>>(request.output);
  auto bump = Bump::over(scratch.at(0), scratch.capacity());
  const auto buffers = dense::carve_buffers(bump, f.s, raw.keys, reuse_q, policy != dense::NumericPolicy::normal);
  check::require(bump.bytes() == component.scratch_bytes(), "planned and executed workspace agree");
  check::require(static_cast<void*>(buffers.v_partial) == buffers.half_v, "partial peaks reuse the pending V output");
  check::require((buffers.q == buffers.out) == reuse_q, "plan selects Q/output lifetime reuse");
  Device<float> staged_q(std::size_t(f.s.batches) * f.s.queries * f.s.heads * 128);
  gpu::Event transformed = gpu::Event::create();
  Graph observed;
  CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream,
                {transformed.get(), nullptr, nullptr, nullptr, cudaEventRecordExternal});
  CUDA_CHECK(cudaStreamEndCapture(f.stream, &observed.graph));
  snapshot_transform(observed, transformed, buffers.q, staged_q.data, staged_q.count);
  CUDA_CHECK(cudaGraphInstantiate(&observed.exec, observed.graph, 0));
  CUDA_CHECK(cudaGraphLaunch(observed.exec, f.stream));
  const auto check_transform = [&](const float* data, const std::vector<double>& wanted, int rows, int heads, bool query) {
    std::vector<float> staged(std::size_t(f.s.batches) * rows * heads * 128);
    if (!staged.empty()) CUDA_CHECK(cudaMemcpyAsync(staged.data(), data, staged.size() * sizeof(float), cudaMemcpyDeviceToHost, f.stream));
    gpu::sync_download(f.stream);
    for (int b = 0; b < f.s.batches; ++b) for (int row = 0; row < rows; ++row) {
      bool active = false;
      if (query) for (int key = 0; key < raw.keys && !active; ++key) active = raw.visible(b, row, key) && raw.weight(b, key) > 0;
      if (!query) for (int q = 0; q < f.s.queries && !active; ++q) active = raw.visible(b, q, row) && raw.weight(b, row) > 0;
      for (int h = 0; h < heads; ++h) {
        const auto item = (std::size_t(b) * rows + row) * heads + h;
        double peak = 0;
        if (active) for (int d = 0; d < f.s.dim; ++d) peak = std::max(peak, std::abs(wanted[item * f.s.dim + d]));
        for (int d = 0; d < 128; ++d) {
        const double expected = active && d < f.s.dim ? wanted[item * f.s.dim + d] : 0;
        if (!active || d >= f.s.dim) check::require(staged[item * 128 + d] == 0, "exact masked/padded QK zero");
        check::require(std::abs(staged[item * 128 + d] - expected) <= std::max(1e-44, peak * 5e-6),
            "every transformed Q/K channel versus FP64 (epsilon, RoPE, padding)");
        }
      }
    }
  };
  check_transform(staged_q.data, raw.q, f.s.queries, f.s.heads, true);
  check_transform(buffers.k, raw.k, raw.keys, f.s.kv_heads, false);
  std::vector<float> packed(std::size_t(f.s.batches) * f.s.queries * f.s.heads * 128);
  if (!packed.empty()) CUDA_CHECK(cudaMemcpyAsync(packed.data(), buffers.out, packed.size() * sizeof(float), cudaMemcpyDeviceToHost, f.stream));
  gpu::sync_download(f.stream);
  dense::View<float> packed_layout{packed.data(), f.s.heads * 128, 128, std::int64_t(f.s.queries) * f.s.heads * 128};
  auto raw_error = raw.compare(packed, packed_layout, lse, queries, std::holds_alternative<dense::Prepared>(f.host.input));
  for (int b = 0; b < f.s.batches; ++b) for (int row = 0; row < f.s.queries; ++row) for (int h = 0; h < f.s.heads; ++h)
    for (int d = 0; d < f.s.value_dim; ++d)
      check::require(check::scalar_f64(output[at(out_layout, b, row, h, d)]) ==
          check::scalar_f64(cast<Out>(packed[at(packed_layout, b, row, h, d)])), "exact output adapter RNE");
  Reference prepared = raw;
  auto read_prepared = [&](auto* data, const int* exponents, std::vector<double>& target, int rows, int heads, int dim, bool values) {
    std::vector<__half> half(std::size_t(f.s.batches) * rows * heads * 128);
    std::vector<int> shifts(values ? f.s.batches * heads : std::size_t(f.s.batches) * rows * heads);
    if (!half.empty()) CUDA_CHECK(cudaMemcpyAsync(half.data(), data, half.size() * sizeof(__half), cudaMemcpyDeviceToHost, f.stream));
    if (!shifts.empty()) CUDA_CHECK(cudaMemcpyAsync(shifts.data(), exponents, shifts.size() * sizeof(int), cudaMemcpyDeviceToHost, f.stream));
    gpu::sync_download(f.stream);
    for (int b = 0; b < f.s.batches; ++b) for (int row = 0; row < rows; ++row) for (int h = 0; h < heads; ++h)
      for (int d = 0; d < dim; ++d) {
        const auto item = (std::size_t(b) * rows + row) * heads + h;
        target[item * dim + d] = std::ldexp(check::scalar_f64(half[item * 128 + d]), shifts[values ? b * heads + h : item]);
      }
  };
  read_prepared(buffers.half_q, buffers.qe, prepared.q, f.s.queries, f.s.heads, f.s.dim, false);
  read_prepared(buffers.half_k, buffers.ke, prepared.k, raw.keys, f.s.kv_heads, f.s.dim, false);
  read_prepared(buffers.half_v, buffers.ve, prepared.v, raw.keys, f.s.kv_heads, f.s.value_dim, true);
  auto prepared_error = prepared.compare(packed, packed_layout, lse, queries, true);
  if (spec.range == 4) {
    std::vector<float> transformed(std::size_t(f.s.queries) * f.s.heads * 128);
    CUDA_CHECK(cudaMemcpyAsync(transformed.data(), staged_q.data, transformed.size() * sizeof(float), cudaMemcpyDeviceToHost, f.stream));
    gpu::sync_download(f.stream);
    check::require(std::any_of(transformed.begin(), transformed.end(), [](float x) { return x != 0 && std::isfinite(x); }), "epsilon retains tiny RMS input");
  }
  Graph graph;
  CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
  execute();
  CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph.graph));
  CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
  for (int repeat = 0; repeat < 3; ++repeat) {
    CUDA_CHECK(cudaMemsetAsync(f.output.data, 0xff, f.output.count * sizeof(Out), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.lse.data, 0xff, f.lse.count * sizeof(float), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.status.data, 0xff, sizeof(unsigned), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.warnings.data, 0xff, sizeof(unsigned), f.stream));
    CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xff, scratch.capacity(), f.stream));
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    const auto replay = f.output.download(f.stream);
    const auto replay_lse = f.lse.download(f.stream);
    check::require(f.status.download(f.stream)[0] == 0, "graph resets admission");
    if (policy != dense::NumericPolicy::diagnostic)
      check::require(f.warnings.download(f.stream)[0] == 0, "normal/strict reset unused warnings");
    for (std::size_t i = 0; i < std::size_t(f.s.batches) * f.s.queries * f.s.heads * f.s.value_dim; ++i)
      check::require(check::scalar_f64(replay[i]) == check::scalar_f64(output[i]), "bit-exact output graph");
    check::require(replay_lse == lse, "bit-exact LSE graph");
  }
  check::require(!check::error_of([&] { dense::attend(component, scratch.at(0), component.scratch_bytes() - 1, f.stream); }).empty(), "short scratch rejected");
  std::printf("component %s q=%d k=%d h=%d kv=%d d=%d dv=%d b=%d layout=%d raw_max=%.9g raw_l2=%.9g raw_p99=%.9g near0=%.9g raw_lse=%.9g prepared_max=%.9g prepared_lse=%.9g head_max=%.9g row_max=%.9g scratch=%zu graph_diff=0\n",
      spec.name, f.s.queries, f.s.keys, f.s.heads, f.s.kv_heads, f.s.dim, f.s.value_dim, f.s.batches, spec.layout,
      raw_error.absolute, raw_error.relative(), raw_error.p99(), raw_error.near_zero, raw_error.lse,
      prepared_error.absolute, prepared_error.lse, raw_error.heads.empty() ? 0 : *std::max_element(raw_error.heads.begin(), raw_error.heads.end()),
      raw_error.rows.empty() ? 0 : *std::max_element(raw_error.rows.begin(), raw_error.rows.end()), component.scratch_bytes());
  print_errors(spec, raw_error, prepared_error);
}

void invalid() {
  Fixture<float, float> f({"invalid", {4, 7, 2, 1, 1, 64, 72}, 0, 0, 0, false, true, false, true, true, true});
  auto a = f.upload();
  std::size_t invalid_bindings = 0;
  const auto rejected = [&](dense::Shape shape, dense::Request request) {
    check::require(!check::error_of([&] { auto component = dense::plan(shape, request, 0); }).empty(), "invalid API binding rejected");
    ++invalid_bindings;
  };
  auto shape = f.s; shape.kv_heads = 3; rejected(shape, a);
  shape = f.s; shape.dim = 256; rejected(shape, a);
  shape = f.s; shape.queries = std::numeric_limits<int>::max(); rejected(shape, a);
  auto bad = a; bad.scale = NAN; rejected(f.s, bad);
  bad = a; bad.scale = 0; rejected(f.s, bad);
  bad = a; bad.admission = nullptr; rejected(f.s, bad);
  bad = a; bad.policy = static_cast<dense::NumericPolicy>(-1); rejected(f.s, bad);
  bad = a; bad.policy = dense::NumericPolicy::diagnostic; bad.warnings = nullptr; rejected(f.s, bad);
  bad = a; bad.warnings = bad.admission; rejected(f.s, bad);
  bad = a; bad.warnings = reinterpret_cast<unsigned*>(bad.lse); rejected(f.s, bad);
  bad = a; bad.warnings = reinterpret_cast<unsigned*>(f.device_input.data); rejected(f.s, bad);
  bad = a; unsigned host_warning = 0; bad.warnings = &host_warning; rejected(f.s, bad);
  bad = a; bad.warnings = reinterpret_cast<unsigned*>(f.warnings.memory.at(1)); rejected(f.s, bad);
  bad = a; bad.lse = std::get<dense::View<float>>(a.output).data; rejected(f.s, bad);
  bad = a; std::get<dense::Raw<float>>(bad.input).q.row_stride = 1; rejected(f.s, bad);
  bad = a; std::get<dense::Raw<float>>(bad.input).q.batch_stride = std::numeric_limits<std::int64_t>::max(); rejected(f.s, bad);
  bad = a; std::get<dense::Raw<float>>(bad.input).q.data = f.input.data(); rejected(f.s, bad);
  bad = a; bad.output = dense::View<float>{f.device_input.data, 2 * 72, 72, 4 * 2 * 72}; rejected(f.s, bad);
  std::vector<dense::Segment> malformed{{1, 4, 0, 7}};
  bad = a; bad.segments = malformed; rejected(f.s, bad);
  malformed = {{0, 4, 0, 7, 2}}; rejected(f.s, bad);
  malformed.resize(6); bad.segments = malformed; rejected(f.s, bad);
  bad = a; auto& raw = std::get<dense::Raw<float>>(bad.input); raw.query.norm = {0, f.device_norm.data}; rejected(f.s, bad);
  bad = a; std::get<dense::Raw<float>>(bad.input).key.rope = dense::SplitRope{f.device_split.data, 33, 33, 231}; rejected(f.s, bad);
  bad = a; std::get<dense::Raw<float>>(bad.input).key.rope = dense::SplitRope{f.device_split.data, 16,
      std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::max()}; rejected(f.s, bad);
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  check::require(!check::error_of([&] { dense::attend(component, f.device_input.data, scratch.capacity(), f.stream); }).empty(), "scratch alias rejected");
  check::require(!check::error_of([&] { dense::attend(component, scratch.at(0) + 1, scratch.capacity(), f.stream); }).empty(), "scratch alignment rejected");
  auto other = gpu::Stream::create();
  check::require(!check::error_of([&] { dense::attend(component, scratch.at(0), scratch.capacity(), other); }).empty(), "changed stream binding rejected");
  Graph graph;
  CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
  CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph.graph));
  CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
  for (float weight : {-1.f, 1.f, NAN, 0.f, INFINITY, 1e-30f, 1e30f}) {
    f.weights[1] = weight;
    f.device_weights.upload(f.weights, f.stream);
    CUDA_CHECK(cudaMemsetAsync(f.output.data, 0xff, f.output.count * sizeof(float), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.lse.data, 0xff, f.lse.count * sizeof(float), f.stream));
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    const auto code = f.status.download(f.stream)[0];
    check::require(code == ((!std::isfinite(weight) || weight < 0) ? unsigned(dense::invalid_weight) : 0u), "graph failure-success admission transitions");
    if (code) {
      const auto out = f.output.download(f.stream), log = f.lse.download(f.stream);
      check::require(std::all_of(out.begin(), out.begin() + 4 * 2 * 72, [](float x) { return std::isnan(x); }), "failure poisons every output");
      check::require(std::all_of(log.begin(), log.end(), [](float x) { return std::isnan(x); }), "failure poisons LSE");
    }
  }
  f.weights[1] = 1;
  f.device_weights.upload(f.weights, f.stream);
  for (int length : {-1, 8, 7}) {
    f.k_lengths[0] = length;
    f.device_k_lengths.upload(f.k_lengths, f.stream);
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    check::require(f.status.download(f.stream)[0] == (length == 7 ? 0u : unsigned(dense::invalid_metadata)), "invalid device lengths");
  }
  for (int length : {-1, 4, 2}) {
    f.p_lengths[0] = length;
    f.device_p_lengths.upload(f.p_lengths, f.stream);
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    const auto code = f.status.download(f.stream)[0];
    check::require(length == 2 ? code == 0 : (code & dense::invalid_metadata) != 0, "invalid prefix lengths");
  }
  for (float weight : {-1.f, NAN, 0.f, 2.f}) {
    f.prefix_weights[1] = weight;
    f.device_prefix_weights.upload(f.prefix_weights, f.stream);
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    check::require(f.status.download(f.stream)[0] == ((!std::isfinite(weight) || weight < 0) ? unsigned(dense::invalid_weight) : 0u), "invalid prefix weights");
  }
  for (int length : {-1, 5, 2}) {
    f.q_lengths[0] = length;
    f.device_q_lengths.upload(f.q_lengths, f.stream);
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    const auto code = f.status.download(f.stream)[0];
    check::require(length == 2 ? code == 0 : (code & dense::invalid_metadata) != 0, "invalid query lengths");
  }
  std::printf("component invalid binding_cases=%zu scratch_stream_cases=3 async_weight_cases=7 async_length_cases=3 prefix_length_cases=3 prefix_weight_cases=4 query_length_cases=3 graph_transitions=pass\n", invalid_bindings);
}

Metrics cancellation_error(const Reference& reference, const std::vector<float>& output, const std::vector<float>& lse) {
  const auto s = reference.shape;
  Metrics result;
  result.heads.resize(s.heads); result.rows.resize(s.queries);
  for (int row = 0; row < s.queries; ++row) for (int head = 0; head < s.heads; ++head) {
    double score[2]{};
    for (int key = 0; key < 2; ++key) for (int d = 0; d < s.dim; ++d)
      score[key] += reference.q[(std::size_t(row) * s.heads + head) * s.dim + d] *
          reference.k[(std::size_t(key) * s.kv_heads + head) * s.dim + d] * double(reference.request.scale);
    const double peak = std::max(score[0], score[1]);
    const double a = std::exp(score[0] - peak), b = std::exp(score[1] - peak), sum = a + b;
    result.lse = std::max(result.lse, std::abs(double(lse[std::size_t(head) * s.queries + row]) - (peak + std::log(sum))));
    for (int d = 0; d < s.value_dim; ++d) {
      const double expected = (a * reference.v[head * s.value_dim + d] +
          b * reference.v[(s.kv_heads + head) * s.value_dim + d]) / sum;
      result.add(output[(std::size_t(row) * s.heads + head) * s.value_dim + d], expected, head, row);
    }
  }
  return result;
}

void approximate_cancellation(Fixture<float, float>& f, dense::Request a, unsigned strict_code, int kind) {
  const auto reference = Reference(f.s, f.host);
  std::vector<float> first, first_lse;
  for (auto policy : {dense::NumericPolicy::normal, dense::NumericPolicy::diagnostic}) {
    a.policy = policy;
    auto component = dense::plan(f.s, a, 0, f.stream);
    Arena scratch; scratch.resize(component.scratch_bytes());
    dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
    const auto code = f.status.download(f.stream)[0], warning = f.warnings.download(f.stream)[0];
    check::require(code == 0, "finite adversarial approximation remains executable");
    check::require(warning == (policy == dense::NumericPolicy::diagnostic ? strict_code : 0), "diagnostic retains strict quality bits");
    const auto out = f.output.download(f.stream), lse = f.lse.download(f.stream);
    auto metrics = cancellation_error(reference, out, lse);
    check::require(std::all_of(lse.begin(), lse.end(), [](float x) { return std::isfinite(x); }), "finite adversarial LSE");
    if (policy == dense::NumericPolicy::normal) { first = out; first_lse = lse; }
    else {
      check::require(std::equal(out.begin(), out.begin() + 129 * 2 * 64, first.begin()), "diagnostic output bit-exact with normal");
      check::require(lse == first_lse, "diagnostic LSE bit-exact with normal");
    }
    std::printf("component adversarial kind=%d policy=%d admission=%u warning=%u raw_max=%.9g raw_l2=%.9g raw_p99=%.9g near0=%.9g raw_lse=%.9g\n",
        kind, int(policy), code, warning, metrics.absolute, metrics.relative(), metrics.p99(), metrics.near_zero, metrics.lse);
  }
}

void cancellation_risk() {
  Fixture<float, float> f({"cancellation-risk", {129, 2, 2, 1, 2, 64, 64}});
  for (int kind = 0; kind < 6; ++kind) {
    std::fill(f.input.begin(), f.input.end(), 0.f);
    const auto put = [&](int tensor, int row, int head, int d, float value) {
      f.input[f.views[tensor].data - f.input.data() + at(f.views[tensor], 0, row, head, d)] = value;
    };
    for (int h = 0; h < 2; ++h) {
      for (int row = 0; row < 129; ++row) {
        if (kind == 0) { put(0, row, h, 0, 2048); put(0, row, h, 1, 2049); }
        if (kind == 1) { put(0, row, h, 0, 4096); put(0, row, h, 1, 1); put(0, row, h, 2, 4096); }
        if (kind == 3) put(0, row, h, 0, 1);
        if (kind == 4) put(0, row, h, 0, 0x1p-24f);
        if (kind == 5) for (int d = 0; d < 64; ++d) put(0, row, h, d, d < 32 ? .625f : -.625f);
      }
      if (kind == 0) { put(1, 0, h, 0, 1); put(1, 0, h, 1, -1); put(2, 1, h, 0, 1); }
      if (kind == 1) { put(1, 0, h, 0, 4096); put(1, 0, h, 1, 1); put(1, 0, h, 2, -4096); put(2, 1, h, 0, 1); }
      if (kind == 2) { put(2, 0, h, 0, 0x1p24f); put(2, 1, h, 0, -(0x1p24f + 2)); }
      if (kind == 3) { put(1, 0, h, 0, -30); put(2, 0, h, 0, 0x1p100f); }
      if (kind == 4) { put(1, 0, h, 0, 1); put(2, 0, h, 0, 0x1p24f); put(2, 1, h, 0, -0x1p24f); }
      if (kind == 5) for (int d = 0; d < 64; ++d) {
        put(1, 0, h, d, d < 32 ? 1.f - 0x1p-12f : 1.f + 0x1p-12f);
        put(2, 0, h, d, 31.f); put(2, 1, h, d, -31.f);
      }
    }
    auto a = f.upload(); a.scale = 1;
    f.host.scale = 1;
    auto component = dense::plan(f.s, a, 0, f.stream);
    Arena scratch; scratch.resize(component.scratch_bytes());
    dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
    const auto code = f.status.download(f.stream)[0];
    check::require((code & dense::precision_loss) != 0, "reject QK/PV cancellation, FP32 accumulation or half-P loss: kind=" + std::to_string(kind) + " code=" + std::to_string(code));
    const auto out = f.output.download(f.stream);
    check::require(std::all_of(out.begin(), out.begin() + 129 * 2 * 64, [](float x) { return std::isnan(x); }), "cancellation rejection poisons all CTAs");
    approximate_cancellation(f, a, code, kind);
  }
  std::printf("component cancellation_risk qk_conversion=pass qk_accumulation=pass pv_conversion=pass half_p_underflow=pass half_p_rounding=pass output_amplification=pass\n");
}

void ranges(dense::NumericPolicy policy = dense::NumericPolicy::strict) {
  Fixture<float, float> f({"range-errors", {3, 5, 1, 1, 1, 64, 64}});
  auto a = f.upload();
  a.policy = policy;
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  const auto original = f.input;
  for (unsigned expected : {unsigned(dense::nonfinite_input), unsigned(dense::conversion_loss), unsigned(dense::arithmetic_overflow)}) {
    f.input = original;
    if (expected == dense::nonfinite_input) f.input[0] = INFINITY;
    if (expected == dense::conversion_loss) {
      const auto v = f.views[2];
      for (int row = 0; row < 5; ++row) for (int d = 0; d < 64; ++d) f.input[v.data - f.input.data() + at(v, 0, row, 0, d)] = d ? 1e30f : 1e-30f;
    }
    if (expected == dense::arithmetic_overflow)
      for (int i = 0; i < 2; ++i) for (int row = 0; row < (i ? 5 : 3); ++row) for (int d = 0; d < 64; ++d)
        f.input[f.views[i].data - f.input.data() + at(f.views[i], 0, row, 0, d)] = 1e30f;
    f.device_input.upload(f.input, f.stream);
    dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
    const auto code = f.status.download(f.stream)[0];
    const auto out = f.output.download(f.stream);
    if (expected == dense::conversion_loss && policy != dense::NumericPolicy::strict) {
      check::require(code == 0, "finite mixed-range approximation admitted");
      const auto warning = f.warnings.download(f.stream)[0];
      check::require(policy == dense::NumericPolicy::normal ? warning == 0 : (warning & dense::conversion_loss) != 0,
          "mixed-range loss is diagnostic, not fatal");
      Reference(f.s, f.host).compare(out, std::get<dense::View<float>>(f.host.output), f.lse.download(f.stream), {0, 1, 2}, false);
    } else {
      check::require((code & expected) != 0, "distinct numeric rejection code");
      check::require(std::isnan(out[0]), "unsafe range cannot masquerade as zero success");
    }
  }
  f.input = original;
  f.device_input.upload(f.input, f.stream);
  std::fill(f.norm.begin(), f.norm.end(), __float2bfloat16_rn(3e38f));
  f.device_norm.upload(f.norm, f.stream);
  std::get<dense::Raw<float>>(a.input).query.norm = {1e-5f, f.device_norm.data};
  auto transformed = dense::plan(f.s, a, 0, f.stream);
  dense::attend(transformed, scratch.at(0), scratch.capacity(), f.stream);
  check::require((f.status.download(f.stream)[0] & dense::transform_overflow) != 0, "finite inputs can overflow weighted norm");
  Fixture<float, __nv_bfloat16> rounded({"output-overflow", {1, 1, 1, 1, 1, 64, 64}, 0, 3});
  const auto v = rounded.views[2];
  for (int d = 0; d < 64; ++d) rounded.input[v.data - rounded.input.data() + at(v, 0, 0, 0, d)] = std::ldexp(1.9990234375f, 127);
  auto output_request = rounded.upload();
  output_request.policy = policy;
  auto output_component = dense::plan(rounded.s, output_request, 0, rounded.stream);
  Arena output_scratch; output_scratch.resize(output_component.scratch_bytes());
  dense::attend(output_component, output_scratch.at(0), output_scratch.capacity(), rounded.stream);
  check::require((rounded.status.download(rounded.stream)[0] & dense::arithmetic_overflow) != 0, "BF16 output overflow is an explicit failure");
  check::require(std::isnan(check::scalar_f64(rounded.output.download(rounded.stream)[0])), "BF16 overflow output poisoned");
  std::printf("component range_errors policy=%d nonfinite=pass mixed_range_underflow=pass fp32_overflow=pass transform_overflow=pass bf16_cast_overflow=pass\n", int(policy));
}

void restored_overflow(dense::NumericPolicy policy) {
  Fixture<float, float> f({"restored-overflow", {3, 5, 1, 1, 1, 64, 64}});
  std::fill(f.input.begin(), f.input.end(), 0.f);
  for (int row = 0; row < 3; ++row) f.input[at(f.views[0], 0, row, 0, 0)] = 1;
  f.input[f.views[1].data - f.input.data()] = -128;
  const auto v = f.views[2];
  for (int d = 0; d < 64; ++d) f.input[v.data - f.input.data() + d] = std::numeric_limits<float>::max();
  auto a = f.upload(); a.policy = policy;
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
  check::require((f.status.download(f.stream)[0] & dense::arithmetic_overflow) != 0, "finite source rounded beyond FP32 range remains fatal");
  const auto output = f.output.download(f.stream), lse = f.lse.download(f.stream);
  check::require(std::all_of(output.begin(), output.begin() + 3 * 64, [](float x) { return std::isnan(x); }), "conversion overflow poisons all output");
  check::require(std::all_of(lse.begin(), lse.end(), [](float x) { return std::isnan(x); }), "conversion overflow poisons LSE");
}

void scale_overflow(dense::NumericPolicy policy) {
  Fixture<float, float> f({"scale-overflow", {3, 5, 1, 1, 1, 128, 128}});
  for (int kind = 0; kind < 3; ++kind) {
    std::fill(f.input.begin(), f.input.end(), 0.f);
    for (int tensor = 0; tensor < 2; ++tensor) for (int row = 0; row < (tensor ? 5 : 3); ++row)
      for (int d = 0; d < 128; ++d)
        f.input[f.views[tensor].data - f.input.data() + at(f.views[tensor], 0, row, 0, d)] =
            (tensor && kind ? -1.f : 1.f) * (kind == 2 ? 1e30f : 32.f);
    auto a = f.upload(); a.policy = policy; a.scale = kind == 2 ? .137f : 1e38f;
    auto component = dense::plan(f.s, a, 0, f.stream);
    Arena scratch; scratch.resize(component.scratch_bytes());
    dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
    check::require((f.status.download(f.stream)[0] & dense::arithmetic_overflow) != 0, "positive and negative visible logit overflow are fatal");
    const auto output = f.output.download(f.stream), lse = f.lse.download(f.stream);
    check::require(std::all_of(output.begin(), output.begin() + 3 * 128, [](float x) { return std::isnan(x); }), "logit overflow poisons output");
    check::require(std::all_of(lse.begin(), lse.end(), [](float x) { return std::isnan(x); }), "visible negative overflow cannot become empty LSE=-Inf");
  }
}

void warning_output_overflow(dense::NumericPolicy policy) {
  Fixture<float, __nv_bfloat16> f({"warning-output-overflow", {1, 2, 1, 1, 1, 64, 64}, 0, 3});
  const auto v = f.views[2];
  for (int row = 0; row < 2; ++row) for (int d = 0; d < 64; ++d)
    f.input[v.data - f.input.data() + at(v, 0, row, 0, d)] = d == 1 ? 1e30f : std::ldexp(1.9990234375f, 127);
  auto a = f.upload(); a.policy = policy;
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
  check::require((f.status.download(f.stream)[0] & dense::arithmetic_overflow) != 0, "warning never bypasses BF16 output overflow check");
  const auto warning = f.warnings.download(f.stream)[0];
  check::require(policy == dense::NumericPolicy::normal ? warning == 0 : (warning & dense::conversion_loss) != 0, "conversion warning coexists with hard output failure");
  check::require(std::isnan(check::scalar_f64(f.output.download(f.stream)[0])), "output overflow with warning remains poison");
}

void policy_replay(dense::NumericPolicy policy, int keys) {
  Fixture<float, float> f({"policy-replay", {129, keys, 1, 1, 1, 64, 64}});
  auto a = f.upload(); a.policy = policy;
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  Graph graph;
  CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
  CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph.graph));
  CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
  enum class Contents { clean, rounded, invalid };
  for (auto contents : {Contents::rounded, Contents::invalid, Contents::clean, Contents::rounded, Contents::invalid}) {
    std::fill(f.input.begin(), f.input.end(), 0.f);
    const auto v = f.views[2];
    for (int row = 0; row < keys; ++row) for (int d = 0; d < 64; ++d)
      f.input[v.data - f.input.data() + at(v, 0, row, 0, d)] = contents == Contents::clean ? .25f : 1024.1f;
    if (contents == Contents::invalid) f.input[0] = INFINITY;
    f.device_input.upload(f.input, f.stream);
    CUDA_CHECK(cudaMemsetAsync(f.status.data, 0xff, sizeof(unsigned), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.warnings.data, 0xff, sizeof(unsigned), f.stream));
    CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xff, scratch.capacity(), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.output.data, 0xff, f.output.count * sizeof(float), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.lse.data, 0xff, f.lse.count * sizeof(float), f.stream));
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    const auto code = f.status.download(f.stream)[0], warning = f.warnings.download(f.stream)[0];
    if (policy != dense::NumericPolicy::normal) {
      auto bump = Bump::over(scratch.at(0), scratch.capacity());
      const auto m = dense::carve_buffers(bump, f.s, f.s.keys);
      std::array<unsigned, 2> summary{};
      CUDA_CHECK(cudaMemcpyAsync(summary.data(), m.scaled + f.s.batches * (f.s.heads + f.s.kv_heads),
          sizeof(summary), cudaMemcpyDeviceToHost, f.stream));
      gpu::sync_download(f.stream);
      check::require(summary[0] == 0 && (summary[1] != 0) == (contents != Contents::clean), "legacy diagnostic trigger reset");
    }
    const bool failed = contents == Contents::invalid || (policy == dense::NumericPolicy::strict && contents == Contents::rounded);
    check::require((code != 0) == failed, "replay separates strict approximation from hard failure");
    check::require(warning == (policy == dense::NumericPolicy::diagnostic && contents != Contents::clean ? unsigned(dense::precision_loss) : 0u),
        "replay clears warning and retains warning with fatal status");
    if (contents == Contents::invalid) check::require((code & dense::nonfinite_input) != 0, "fatal input is never a warning");
    if (contents == Contents::rounded && policy == dense::NumericPolicy::strict)
      check::require(code == unsigned(dense::precision_loss), "strict preserves old approximation status");
    const auto output = f.output.download(f.stream), lse = f.lse.download(f.stream);
    if (failed) {
      check::require(std::all_of(output.begin(), output.begin() + 129 * 64, [](float x) { return std::isnan(x); }), "failed replay poisons all CTAs");
      check::require(std::all_of(lse.begin(), lse.end(), [](float x) { return std::isnan(x); }), "failed replay poisons all LSE");
    } else {
      std::vector<int> rows(129); std::iota(rows.begin(), rows.end(), 0);
      Reference(f.s, f.host).compare(output, std::get<dense::View<float>>(f.host.output), lse, rows, false);
    }
  }
  std::printf("component policy_replay policy=%d keys=%d transitions=5 warning_fatal_mix=pass reset=pass oracle=pass\n",
              int(policy), keys);
}

void default_policy() {
  check::require(dense::Request{}.policy == dense::NumericPolicy::normal, "inference defaults to normal policy");
  Fixture<float, float> f({"normal-no-warnings", {3, 5, 1, 1, 1, 64, 64}});
  auto a = f.upload(); a.policy = dense::NumericPolicy::normal; a.warnings = nullptr;
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
  check::require(f.status.download(f.stream)[0] == 0, "normal does not require a diagnostics buffer");
  Reference(f.s, f.host).compare(f.output.download(f.stream), std::get<dense::View<float>>(f.host.output), f.lse.download(f.stream), {0, 1, 2}, false);
}

void head_selection_replay(dense::DenseKernel kernel) {
  Fixture<float, float> f({"head-selection", {129, 257, 4, 2, 4, 128, 128}});
  auto a = f.upload(); a.policy = dense::NumericPolicy::normal; a.reuse_staged_q = false;
  a.kernel = kernel;
  auto component = dense::plan(f.s, a, 0, f.stream);
  Arena scratch; scratch.resize(component.scratch_bytes());
  auto bump = Bump::over(scratch.at(0), scratch.capacity());
  const auto m = dense::carve_buffers(bump, f.s, f.s.keys, false, false);
  Device<float> snapshot(std::size_t(2) * 129 * 4 * 128), log_snapshot(std::size_t(2) * 129 * 4);
  gpu::Event prepared = gpu::Event::create();
  Graph graph;
  CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
  dense::attend(component, scratch.at(0), scratch.capacity(), f.stream,
                {nullptr, prepared.get(), nullptr, nullptr, cudaEventRecordExternal});
  CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph.graph));
  snapshot_transform(graph, prepared, m.out, snapshot.data, snapshot.count, 2);
  snapshot_transform(graph, prepared, f.lse.data, log_snapshot.data, log_snapshot.count, 2);
  CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
  const auto original = f.input;
  for (int mode : {0, 1, 2, 3, 4, 1, 0, 4}) {
    f.input = original;
    for (int tensor = 0; tensor < 3; ++tensor) for (int b = 0; b < 2; ++b)
      for (int row = 0; row < (tensor ? 257 : 129); ++row) for (int h = 0; h < 4; ++h)
        for (int d = 0; d < 128; ++d) {
          const bool both = b == 1 && h == 3 && mode >= 3;
          const bool q = tensor == 0 && row == 128 && ((b == 1 && h == 1 && mode >= 2) || both);
          const bool k = tensor == 1 && row == 256 && ((b == 0 && h == 2 && mode >= 3) || both);
          const auto at_input = f.views[tensor].data - f.input.data() + at(f.views[tensor], b, row, h, d);
          f.input[at_input] = tensor == 2 && mode ? std::ldexp(float(d % 7 - 3), h % 2 ? 10 : -30) :
              std::ldexp(f.input[at_input], q || k ? 7 : 0);
        }
    if (mode == 4) f.input[0] = INFINITY;
    f.device_input.upload(f.input, f.stream);
    CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xff, scratch.capacity(), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.lse.data, 0xff, f.lse.count * sizeof(float), f.stream));
    CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));
    const auto code = f.status.download(f.stream)[0];
    const auto out = f.output.download(f.stream), lse = f.lse.download(f.stream);
    check::require((code != 0) == (mode == 4), "head replay fatal-success-fatal status");
    if (code) {
      check::require(std::all_of(lse.begin(), lse.end(), [](float x) { return std::isnan(x); }), "failed head replay poisons LSE");
      check::require(std::all_of(out.begin(), out.begin() + snapshot.count, [](float x) { return std::isnan(x); }), "failed head replay poisons output");
      continue;
    }
    const auto partial = snapshot.download(f.stream), logs = log_snapshot.download(f.stream);
    std::array<unsigned, 18> flags{};
    CUDA_CHECK(cudaMemcpyAsync(flags.data(), m.scaled, sizeof(flags), cudaMemcpyDeviceToHost, f.stream));
    gpu::sync_download(f.stream);
    for (int i = 0; i < 16; ++i)
      check::require((flags[i] != 0) == ((mode >= 2 && i == 5) || (mode >= 3 && (i == 7 || i == 10 || i == 15))), "independent batch Q/K head flags");
    check::require((flags[16] != 0) == (mode >= 2), "any Q/K summary matches head flags");
    check::require((flags[17] != 0) == (mode != 0), "any V summary matches exponents");
    for (int b = 0; b < 2; ++b) for (int h = 0; h < 4; ++h) for (int row = 0; row < 129; ++row) {
      const bool fast = !((mode >= 2 && b == 1 && h == 1) || (mode >= 3 && ((b == 0 && h == 2) || (b == 1 && h == 3))));
      const auto item = (std::size_t(b) * 129 + row) * 4 + h;
      check::require(std::isfinite(logs[(b * 4 + h) * 129 + row]) == fast, "unique full LSE owner");
      for (int d = 0; d < 128; ++d)
        check::require(std::isfinite(partial[item * 128 + d]) == fast, "unique full output owner");
    }
    std::vector<int> rows(129); std::iota(rows.begin(), rows.end(), 0);
    Reference(f.s, f.host).compare(out, std::get<dense::View<float>>(f.host.output), lse, rows, false);
  }
  std::printf("component head_selection_replay kernel=%d transitions=8 unique_output_lse=pass full_semantic_oracle=pass\n", int(kernel));
}

void value_probability_diagnostic(int kind) {
  Fixture<float, float> f({"value-probability-diagnostic", {129, 2, 2, 1, 2, 128, 128}});
  const auto original = f.input;
  std::fill(f.input.begin(), f.input.end(), 0.f);
  for (int h = 0; h < 2; ++h) {
    for (int row = 0; row < 129; ++row)
      f.input[f.views[0].data - f.input.data() + at(f.views[0], 0, row, h, 0)] = 0x1p-9f;
    f.input[f.views[1].data - f.input.data() + at(f.views[1], 0, 0, h, 0)] = 32.f;
    for (int row = 0; row < 2; ++row)
      f.input[f.views[2].data - f.input.data() + at(f.views[2], 0, row, h, 0)] = row ? -0x1p14f : 0x1p14f;
  }
  if (kind) {
    f.input = original;
    for (int h = 0; h < 2; ++h) for (int row = 0; row < 2; ++row) for (int d = 0; d < 128; ++d)
      f.input[f.views[2].data - f.input.data() + at(f.views[2], 0, row, h, d)] *= 0x1p14f;
  }
  std::vector<float> normal, normal_lse;
  for (auto policy : {dense::NumericPolicy::normal, dense::NumericPolicy::diagnostic, dense::NumericPolicy::strict}) {
    auto a = f.upload(); a.policy = policy; a.scale = 1.f;
    auto component = dense::plan(f.s, a, 0, f.stream);
    Arena scratch; scratch.resize(component.scratch_bytes());
    dense::attend(component, scratch.at(0), scratch.capacity(), f.stream);
    const auto code = f.status.download(f.stream)[0], warning = f.warnings.download(f.stream)[0];
    check::require(code == (policy == dense::NumericPolicy::strict ? unsigned(dense::precision_loss) : 0u), "legacy P-half strict diagnosis");
    check::require(warning == (policy == dense::NumericPolicy::diagnostic ? unsigned(dense::precision_loss) : 0u), "legacy P-half diagnostic warning");
    const auto out = f.output.download(f.stream), lse = f.lse.download(f.stream);
    if (policy == dense::NumericPolicy::normal) { normal = out; normal_lse = lse; }
    if (policy == dense::NumericPolicy::diagnostic) {
      check::require(std::equal(out.begin(), out.begin() + 129 * 2 * 128, normal.begin()), "diagnostic fast output matches normal");
      check::require(lse == normal_lse, "diagnostic fast LSE matches normal");
    }
  }
}

}

void half_output_range() {
  for (const float value : {65504.f,70000.f}) {
    Fixture<float,__half> f({"half-output-range",{3,32,1,1,1,64,64}});
    std::fill(f.input.begin(),f.input.end(),0.f);
    for (int row=0;row<f.s.keys;++row) for (int d=0;d<f.s.value_dim;++d)
      f.input[f.views[2].data-f.input.data()+at(f.views[2],0,row,0,d)]=value;
    auto request=f.upload();
    request.policy=dense::NumericPolicy::normal;
    const auto plan=dense::plan(f.s,request,0,f.stream);
    Arena scratch;
    scratch.resize(plan.scratch_bytes());
    dense::attend(plan,scratch.at(0),scratch.capacity(),f.stream);
    const auto status=f.status.download(f.stream)[0];
    const auto values=f.output.download(f.stream);
    if (value==65504.f) {
      check::require(status==dense::success,"largest finite half output admitted");
      const auto layout=std::get<dense::View<__half>>(request.output);
      for (int row=0;row<f.s.queries;++row) for (int d=0;d<f.s.value_dim;++d)
        check::require(std::isfinite(__half2float(values[at(layout,0,row,0,d)])),"finite half boundary");
    } else {
      check::require((status&dense::arithmetic_overflow)!=0,"half narrowing overflow is fatal");
      check::require(std::isnan(__half2float(values[0])),"failed half output is not published as finite");
    }
  }
}

int main() {
  return check::run("volta_component", [] {
    for (int dim : {64, 72, 128}) {
      run<__half, float>({"prepared-tail", {17, 31, 2, 2, 2, dim, dim}, 2});
      run<float, float>({"raw-causal-gqa", {19, 37, 4, 2, 2, dim, dim}, 1, 0, 1, true, true, false, false, false, false, -2});
      run<__nv_bfloat16, __nv_bfloat16>({"bf16-segments-prefix-padding-weight", {19, 37, 4, 2, 2, dim, dim}, 2, 0, 1, true, true, true, true, true, true, 3});
    }
    Spec vision{.name="vision", .shape={240,240,16,1,16,72,72}, .layout=2, .rope=1,
                .pairs=36, .unweighted=true, .scale=1.f/std::sqrt(72.f)};
    run<float,float>(vision);
    vision.name = "vision-segments";
    vision.shape.queries = vision.shape.keys = 37;
    vision.segmented = true;
    run<float,float>(vision);
    half_output_range();
    Spec half{"raw-half-video-vae", {261,261,2,4,2,64,64},3,0,1,true};
    half.pairs = 24;
    half.unweighted = true;
    half.distinct_rope = true;
    half.raw_half = true;
    run<__half,__half>(half);
    half.name = "raw-half-video-vae-segments";
    half.shape = {19,37,4,2,2,64,64};
    half.segmented = true;
    run<__half,__half>(half);
    for (int rows : {1, 128, 512, 1024}) run<__half, float>({"prepared-size", {rows, rows, 1, 1, 1, 128, 128}});
    run<float, float>({"matrix-partial-rope", {63, 65, 2, 2, 2, 128, 128}, 3, 0, 2, true});
    run<float, float>({"conservative-q-output", {63, 65, 2, 2, 2, 128, 128}, 3, 0, 2, true}, false);
    run<float, float>({"distinct-dv", {17, 31, 4, 1, 2, 72, 64}, 2, 0, 0, false, true});
    run<float, float>({"qk-range-scale", {17, 31, 4, 1, 2, 64, 72}, 0, 1, 0, false, true, false, false, false, true});
    run<float, float>({"pv-range-scale", {17, 32, 4, 1, 2, 64, 72}, 0, 6});
    run<float, float>({"wide-norm", {17, 31, 2, 1, 2, 128, 128}, 0, 2, 2, true});
    run<float, float>({"tiny-rms", {7, 11, 1, 1, 1, 64, 64}, 0, 4, 0, true});
    run<float, float>({"cancellation", {7, 128, 2, 1, 2, 64, 64}, 0, 5});
    run<float, float>({"all-masked-causal", {7, 11, 2, 1, 1, 64, 64}, 0, 0, 0, false, true, false, false, false, false, -99});
    run<float, float>({"zero-constant", {7, 11, 1, 1, 1, 64, 64}, 0, 3, 0, true});
    run<float, float>({"empty-keys", {7, 0, 2, 1, 1, 64, 64}});
    run<float, float>({"empty-queries", {0, 7, 2, 1, 1, 64, 64}});
    run<float, float>({"prefix-only", {7, 0, 2, 1, 1, 64, 64}, 0, 0, 0, false, true, false, true});
    run<float, float>({"zero-weights", {7, 11, 2, 1, 1, 64, 64}, 0, 0, 0, false, false, false, false, false, true, 0, 0, false, false, true});
    run<float, float>({"qwen-full-rope-distinct-positions", {17, 31, 4, 1, 2, 128, 128}, 2, 0, 1, true, true, false, false, false, false, 0, 64, false, true});
    run<float, float>({"image-vae-unweighted-partial-rope", {17, 31, 2, 1, 2, 64, 64}, 3, 0, 1, true, false, false, false, false, false, 0, 16, true, true});
    run<float, float>({"full-segment-prefix-isolation", {19, 37, 4, 2, 2, 128, 128}, 2, 0, 1, true, false, true, true, true, true});
    run<float, float>({"constant-wide-rms", {7, 11, 2, 1, 2, 128, 128}, 0, 7, 0, true});
    Spec empty_prefix{"empty-prefix-before-current", {17, 31, 4, 1, 2, 64, 64}};
    empty_prefix.prefix = empty_prefix.weighted = empty_prefix.zero_prefix_weights = true;
    run<float, float>(empty_prefix);
    run<float, float>({"masked-query-range-isolation", {7, 11, 1, 1, 1, 64, 64}, 0, 8});
    invalid();
    ranges();
    cancellation_risk();
    default_policy();
    for (auto kernel : {dense::DenseKernel::legacy, dense::DenseKernel::demand, dense::DenseKernel::demand_k})
      head_selection_replay(kernel);
    value_probability_diagnostic(0);
    value_probability_diagnostic(1);
    for (auto policy : {dense::NumericPolicy::normal, dense::NumericPolicy::diagnostic}) {
      run<__half, float>({"policy-prepared-full", {17, 31, 2, 1, 2, 128, 128}}, true, policy);
      run<float, float>({"policy-raw-causal-gqa", {19, 37, 4, 2, 2, 72, 64}, 1, 0, 1, true, true}, true, policy);
      run<__nv_bfloat16, __nv_bfloat16>({"policy-bf16-prefix-padding", {19, 37, 4, 2, 2, 64, 72}, 2, 0, 1,
          true, true, true, true, true, true, 3}, true, policy);
      run<float, float>({"policy-qk-scale", {17, 31, 4, 1, 2, 64, 72}, 0, 1, 0, false, true}, true, policy);
      run<float, float>({"policy-v-scale", {17, 32, 4, 1, 2, 64, 72}, 0, 6}, true, policy);
      run<float, float>({"policy-empty-keys", {7, 0, 2, 1, 1, 64, 64}}, true, policy);
      ranges(policy);
      warning_output_overflow(policy);
    }
    for (auto policy : {dense::NumericPolicy::normal, dense::NumericPolicy::strict, dense::NumericPolicy::diagnostic}) {
      restored_overflow(policy);
      scale_overflow(policy);
      policy_replay(policy, 2);
      policy_replay(policy, 257);
    }
  });
}
