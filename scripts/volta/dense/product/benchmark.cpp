#include "core/arena.h"
#include "core/cuda_raii.h"
#include "kernels/attn/compat/component.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace ac = tela::attn::compat;
namespace gpu = tela::gpu;
void compare_words(const void*, const void*, std::size_t, unsigned*, cudaStream_t);
void compare_k(const void*, const void*, int, int, int, unsigned*, cudaStream_t);

namespace {
using Policy = ac::NumericPolicy;
using K = ac::DenseKernel;
using V = ac::ValueKernel;
constexpr const char* names[] = {"legacy", "demand", "demand-k"};
#include "fixture.inc"

ac::Request request(Fixture& f, Policy p) {
  auto a = f.request(p);
  if (f.c.name == "v_mask") a.weights = f.weights.ptr();
  if (f.c.name == "prefix_only") {
    a.segments = {f.segments.data(), 1};
    a.prefixes = {&f.previous, 1};
  }
  return a;
}

struct Run {
  Array<float> out, lse, before, before_lse;
  Array<unsigned> status{2};
  Array<int> trace;
  ac::Component plan;
  tela::Arena scratch;
  ac::Buffers m;
  bool packed;

  Run(Fixture& f, Policy p, K k, bool reuse, cudaStream_t stream, bool graph = false, V values = V::automatic)
      : out(std::size_t(f.s.batches) * f.s.queries * f.s.heads * width), lse(out.size / width), before(graph ? out.size : 0),
        before_lse(graph ? lse.size : 0),
        trace(f.s.batches * (f.s.heads + 2 * f.s.kv_heads)), plan([&] {
          auto a = request(f, p);
          a.output = view(out.ptr(), f.s.queries, f.s.heads);
          a.lse = lse.ptr();
          a.admission = status.ptr();
          a.warnings = status.ptr() + 1;
          a.reuse_staged_q = reuse;
          a.kernel = k;
          a.values = values;
          return ac::plan(f.s, a, 0, stream);
        }()) {
    scratch.resize(plan.scratch_bytes());
    auto bump = tela::Bump::over(scratch.at(0), scratch.capacity());
    m = ac::carve_buffers(bump, f.s, f.keys, reuse, p != Policy::normal);
    TELA_CHECK(bump.bytes() == plan.scratch_bytes(), "runtime and planned workspace");
    TELA_CHECK(static_cast<void*>(m.v_partial) == m.half_v, "partial workspace reuse");
    if (reuse && f.keys == f.s.keys)
      TELA_CHECK(plan.scratch_bytes() == ac::scratch_bytes(f.s, p), "shape and plan workspace");
    const auto a = request(f, p);
    packed = k == K::demand_k && f.s.heads == f.s.kv_heads && f.s.keys && !a.causal &&
        !a.weights && !a.query_lengths && !a.key_lengths && a.prefixes.empty();
  }

  void execute(cudaStream_t stream, ac::Trace events) {
    ac::attend(plan, scratch.at(0), scratch.capacity(), stream, events);
  }

  void numeric(cudaStream_t stream, int fill, bool capture) {
    gpu::Event event = gpu::Event::create();
    Graph graph;
    ac::Trace t{};
    t.scales = {trace.ptr(), trace.size};
    if (capture) {
      t.attended = event;
      t.flags = cudaEventRecordExternal;
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      execute(stream, t);
      CUDA_CHECK(cudaStreamEndCapture(stream, &graph.graph));
      snapshot_transform(graph, event, m.out, before.ptr(), before.size);
      snapshot_transform(graph, event, lse.ptr(), before_lse.ptr(), before_lse.size);
      CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
    }
    for (int i = 0; i < (capture ? 2 : 1); ++i) {
      CUDA_CHECK(cudaMemsetAsync(scratch.at(0), fill + i, scratch.capacity(), stream));
      CUDA_CHECK(cudaMemsetAsync(out.ptr(), fill + i, out.bytes(), stream));
      CUDA_CHECK(cudaMemsetAsync(lse.ptr(), fill + i, lse.bytes(), stream));
      if (capture) CUDA_CHECK(cudaGraphLaunch(graph.exec, stream));
      else execute(stream, t);
    }
    gpu::sync_download(stream);
  }
};

void compare(Fixture& f, Policy p, bool focused, K baseline, V values) {
  const auto& s = f.s;
  gpu::Stream stream(true, true);
  const bool reuse = focused || f.c.name == "reuse";
  Run eager(f, p, baseline, reuse, stream, false, values), graph(f, p, baseline, reuse, stream, true, values);
  Array<unsigned> diff(8);
  gpu::StreamSyncGuard guard(stream);
  eager.numeric(stream, 0xaa, false);
  graph.numeric(stream, 0xbb, true);
  const auto state = eager.status.get();
  const auto scales = eager.trace.get();
  if (f.c.name == "v_range") {
    const std::array<int, 8> shifts{0, 0, 1, -153, -15, 0, 0, 66};
    TELA_CHECK(std::equal(shifts.begin(), shifts.end(), scales.end() - shifts.size()), "V exponent boundaries");
  }
  if (f.c.name == "v_invalid") TELA_CHECK(state[0] & ac::nonfinite_input, "nonfinite V admitted");
  if (f.c.name == "v_mask") TELA_CHECK(!state[0] && !state[1], "masked V affected status");
  int corrected = 0;
  for (int h = 0; h < s.heads * s.batches; ++h)
    corrected += scales[h] || scales[s.heads * s.batches + h / (s.heads / s.kv_heads)];
  if (!f.shifts.empty()) {
    const auto n = s.heads * s.queries;
    std::vector<int> exponents(f.shifts.size());
    CUDA_CHECK(cudaMemcpy(exponents.data(), eager.m.qe, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(exponents.data() + n, eager.m.ke, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(exponents.data() + 2*n, eager.m.ve, s.heads * sizeof(int), cudaMemcpyDeviceToHost));
    TELA_CHECK(exponents == f.shifts, "archived exponents changed");
  }
  auto check = [&](Run& a, Run& b, K k, const char* pair) {
    TELA_CHECK(a.plan.scratch_bytes() == b.plan.scratch_bytes(), "scratch changed");
    CUDA_CHECK(cudaMemsetAsync(diff.ptr(), 0, diff.bytes(), stream));
    auto words = [&](const void* x, const void* y, std::size_t bytes, int at) {
      if (bytes) compare_words(x, y, bytes, diff.ptr() + at, stream);
    };
    words(a.out.ptr(), b.out.ptr(), a.out.bytes(), 0);
    words(a.lse.ptr(), b.lse.ptr(), a.lse.bytes(), 1);
    words(a.status.ptr(), b.status.ptr(), a.status.bytes(), 2);
    words(a.trace.ptr(), b.trace.ptr(), a.trace.bytes(), 3);
    words(a.m.scaled, b.m.scaled, (s.batches * (s.heads + s.kv_heads) + 2) * sizeof(unsigned), 3);
    const auto keys = std::size_t(s.batches) * s.kv_heads * f.keys;
    const auto q = std::size_t(s.batches) * s.heads * s.queries;
    const auto v = std::size_t(s.batches) * s.kv_heads;
    words(a.m.half_q, b.m.half_q, q * 256, 4);
    if (!a.packed && b.packed)
      compare_k(a.m.half_k, b.m.half_k, s.batches, f.keys, s.kv_heads, diff.ptr()+4, stream);
    else words(a.m.half_k, b.m.half_k, keys * 256, 4);
    words(a.m.half_v, b.m.half_v, keys * 256, 4);
    words(a.m.qe, b.m.qe, q * sizeof(int), 5);
    words(a.m.ke, b.m.ke, keys * sizeof(int), 5);
    words(a.m.ve, b.m.ve, v * sizeof(int), 5);
    if (p != Policy::normal) {
      words(a.m.q_error, b.m.q_error, q * sizeof(double2), 5);
      words(a.m.k_error, b.m.k_error, keys * sizeof(double2), 5);
      words(a.m.v_peak, b.m.v_peak, v * sizeof(float), 5);
    }
    const auto pre = !state[0] && a.before.size && b.before.size ? a.before.size : 0;
    words(a.before.ptr(), b.before.ptr(), pre * sizeof(float), 6);
    if (pre) words(a.before_lse.ptr(), b.before_lse.ptr(), a.lse.bytes(), 6);
    if (!state[0]) words(a.m.out, b.m.out, a.out.bytes(), 7);
    gpu::sync_download(stream);
    const auto d = diff.get();
    std::printf("%s,%d,%d,%d,%d,%s,%s,%s,%d,%u,%u,%d,%zu,%zu,%zu,%zu",
        f.c.name.c_str(), s.queries, s.batches, s.heads, s.kv_heads, policies[int(p)], names[int(k)], pair,
        b.packed, state[0], state[1], corrected, a.out.size, a.lse.size, pre, a.plan.scratch_bytes());
    for (auto n : d) std::printf(",%u", n);
    std::puts("");
    TELA_CHECK(std::all_of(d.begin(), d.end(), [](auto n) { return n == 0; }), "bit mismatch");
  };
  if (values == V::serial) {
    Run sample(f, p, baseline, reuse, stream, false, V::tiled);
    Run captured(f, p, baseline, reuse, stream, true, V::tiled);
    sample.numeric(stream, 0x55, false);
    captured.numeric(stream, 0x66, true);
    check(eager, graph, baseline, "serial-replay");
    check(eager, sample, baseline, "eager");
    check(graph, captured, baseline, "graph");
    check(sample, captured, baseline, "tiled-replay");
    return;
  }
  check(eager, graph, K::legacy, "replay");
  for (auto k : {K::demand, K::demand_k}) {
    Run sample(f, p, k, reuse, stream), captured(f, p, k, reuse, stream, true);
    sample.numeric(stream, 0x55, false);
    captured.numeric(stream, 0x66, true);
    check(eager, sample, k, "eager");
    check(graph, captured, k, "graph");
    check(sample, captured, k, "replay");
  }
}

bool test_values = false;
void verify(Fixture& f, Policy p, bool focused) {
  // Fixture uploads on the default stream can race the nonblocking test stream.
  gpu::sync_setup(nullptr);
  if (!test_values) return compare(f, p, focused, K::legacy, V::automatic);
  for (auto k : {K::legacy, K::demand, K::demand_k}) compare(f, p, focused, k, V::serial);
}

#include "cases.inc"

void value_edges() {
  for (int n : {255, 256, 257, 16385}) {
    Fixture f({"tail_" + std::to_string(n), n, 4, 2});
    f.s.queries = 3;
    auto v = f.v.get();
    v.back() = -0x1p24f;
    f.v.set(v);
    for (auto p : {Policy::normal, Policy::strict, Policy::diagnostic}) verify(f, p, false);
  }
  for (auto name : {"v_range", "v_round", "v_invalid", "v_mask", "prefix_only", "no_keys"}) {
    Fixture f({name, 257, 4, 2});
    std::vector<float> v(f.v.size, -0.f);
    Array<__nv_bfloat16> prefix_kv(f.v.size);
    if (f.c.name == "v_range") {
      const float peaks[] = {std::nextafter(32.f, 0.f), 32.f, std::nextafter(32.f, INFINITY), 0x1p-149f,
          std::nextafter(0x1p-10f, 0.f), 0x1p-10f, std::nextafter(0x1p-10f, 1.f), 0x1p70f};
      for (int i = 0; i < 8; ++i) v[((i / 4 * 257 + 256) * 4 + i % 4) * width + 127] = -peaks[i];
    } else if (f.c.name == "v_round") {
      int i = 0;
      for (float x : {1.f + 0x1p-11f, 1.f + 3 * 0x1p-11f, 0x1p-25f, -0x1p-25f})
        for (float y : {std::nextafter(x, -INFINITY), x, std::nextafter(x, INFINITY)}) v[i++] = y;
    } else if (f.c.name == "v_invalid" || f.c.name == "v_mask") {
      v.back() = NAN;
      v[v.size() - width - 1] = INFINITY;
      v[v.size() - 2 * width - 1] = -INFINITY;
      if (f.c.name == "v_mask") {
        std::vector<float> weights(f.weights.size, 1.f);
        weights.back() = 0;
        f.weights.set(weights);
      }
    } else {
      f.s.keys = f.keys = 0;
      if (f.c.name == "prefix_only") {
        f.keys = 257;
        f.segments[0] = {0, f.s.queries, 0, 0, 0};
        const auto view_kv = view<const __nv_bfloat16>(prefix_kv.ptr(), f.keys, f.s.kv_heads);
        f.previous = {view_kv, view_kv, f.keys};
        std::vector<__nv_bfloat16> prefix(prefix_kv.size, __float2bfloat16(.25f));
        prefix.back() = __float2bfloat16(64.f);
        prefix_kv.set(prefix);
      }
    }
    f.v.set(v);
    for (auto p : {Policy::normal, Policy::strict, Policy::diagnostic}) verify(f, p, false);
  }
}

float elapsed(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

void time_values(int rows, int heads) {
  Fixture f({"values", rows, heads});
  gpu::sync_setup(nullptr);
  f.s.queries = 1;
  gpu::Stream stream(true, true);
  Run a(f, Policy::normal, K::legacy, true, stream, false, V::serial);
  Run b(f, Policy::normal, K::legacy, true, stream, false, V::tiled);
  gpu::Event begin(cudaEventDefault), end(cudaEventDefault);
  gpu::StreamSyncGuard guard(stream);
  for (int round = -2; round < 12; ++round) {
    for (int j = 0; j < 2; ++j) {
      const bool tiled = (j + round + 2) % 2;
      auto& run = tiled ? b : a;
      run.execute(stream, {.prepared = end, .values_begin = begin});
      gpu::sync_download(stream);
      const auto state = run.status.get();
      TELA_CHECK(!state[0] && !state[1], "V timing status");
      if (round >= 0) std::printf("%d,%d,%d,%d,%s,%.9g,%zu\n", rows, heads, round, j,
          tiled ? "tiled" : "serial", elapsed(begin, end), run.plan.scratch_bytes());
    }
  }
}

void timing(Case c) {
  Fixture f(c);
  gpu::sync_setup(nullptr);
  gpu::Stream stream(true, true);
  Run a(f, Policy::normal, K::legacy, true, stream);
  Run b(f, Policy::normal, K::demand, true, stream);
  Run d(f, Policy::normal, K::demand_k, true, stream);
  Run* runs[] = {&a, &b, &d};
  gpu::Event start(cudaEventDefault), prepared(cudaEventDefault), end(cudaEventDefault), finish(cudaEventDefault);
  gpu::StreamSyncGuard guard(stream);
  for (int round = -2; round < (c.rows == full ? 12 : 6); ++round) {
    for (int j = 0; j < 3; ++j) {
      const int i = (j + round + 3) % 3;
      start.record(stream);
      runs[i]->execute(stream, {.prepared = prepared, .attended = end, .finished = finish});
      gpu::sync_download(stream);
      const auto state = runs[i]->status.get();
      TELA_CHECK(!state[0] && !state[1], "timing status");
      if (round >= 0) std::printf("%s,%d,%d,%d,%s,%.9g,%.9g,%.9g,%.9g,%zu\n", c.name.c_str(), c.rows,
          round, j, names[i], elapsed(start, prepared), elapsed(prepared, end), elapsed(end, finish),
          elapsed(start, finish), runs[i]->plan.scratch_bytes());
    }
    std::fflush(stdout);
  }
}
}

int main(int argc, char** argv) {
  try {
    std::string action = argc > 1 ? argv[1] : "";
    if (action == "values") {
      std::puts("keys,heads,round,position,method,values_ms,scratch_B");
      for (int heads : {1, 8, 56})
        for (int rows : {1, 32, 64, 127, 128, 129, 192, 256, 257, 384, short_rows, 4096, full})
          time_values(rows, heads);
      return 0;
    }
    test_values = action.starts_with("v-");
    if (test_values) action.erase(0, 2);
    if (action == "timing") {
      std::puts("case,rows,round,position,variant,prepare_ms,attention_ms,finish_ms,total_ms,scratch_B");
      for (int r : {short_rows, 4096, 12288, 24576, full})
        for (bool m : {false, true}) timing(workload(r, m));
      return 0;
    }
    std::puts("case,rows,batches,heads,kv_heads,policy,variant,pair,packed,admission,warnings,corrected_heads,"
              "out_words,lse_words,pre_words,scratch_B,out_diff,lse_diff,status_diff,scale_diff,operand_diff,"
              "exponent_error_diff,pre_diff,post_diff");
    if (action == "edges") {
      if (test_values) value_edges();
      check_case({"gqa", 129, 6, 2, 2});
      for (auto name : {"causal", "weighted"}) check_case({name, 129, 4, 2});
      for (auto name : stress) check_case({name, 129, 1});
    }
    if (test_values && action == "focus") check_case({"tiles", 257, 2, 2, 2, true}, true);
#include "actions.inc"
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
