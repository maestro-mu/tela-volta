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
constexpr const char* names[] = {"legacy", "demand", "demand-k"};
#include "fixture.inc"

struct Run {
  Array<float> out, lse, before;
  Array<unsigned> status{2};
  Array<int> trace;
  ac::Component plan;
  tela::Arena scratch;
  ac::Buffers m;
  bool packed;

  Run(Fixture& f, Policy p, K k, bool reuse, cudaStream_t stream, bool graph = false)
      : out(f.q.size), lse(out.size / width), before(graph ? out.size : 0),
        trace(f.s.batches * (f.s.heads + 2 * f.s.kv_heads)), plan([&] {
          auto a = f.request(p);
          a.output = view(out.ptr(), f.s.queries, f.s.heads);
          a.lse = lse.ptr();
          a.admission = status.ptr();
          a.warnings = status.ptr() + 1;
          a.reuse_staged_q = reuse;
          a.kernel = k;
          return ac::plan(f.s, a, 0, stream);
        }()) {
    scratch.resize(plan.scratch_bytes());
    auto bump = tela::Bump::over(scratch.at(0), scratch.capacity());
    m = ac::carve_buffers(bump, f.s, f.keys, reuse, p != Policy::normal);
    const auto a = f.request(p);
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
      CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
    }
    for (int i = 0; i < (capture ? 2 : 1); ++i) {
      CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0, scratch.capacity(), stream));
      CUDA_CHECK(cudaMemsetAsync(out.ptr(), fill + i, out.bytes(), stream));
      CUDA_CHECK(cudaMemsetAsync(lse.ptr(), fill + i, lse.bytes(), stream));
      if (capture) CUDA_CHECK(cudaGraphLaunch(graph.exec, stream));
      else execute(stream, t);
    }
    gpu::sync_download(stream);
  }
};

void verify(Fixture& f, Policy p, bool focused) {
  const auto& s = f.s;
  gpu::Stream stream(true, true);
  const bool reuse = focused || f.c.name == "reuse";
  Run eager(f, p, K::legacy, reuse, stream), graph(f, p, K::legacy, reuse, stream, true);
  Array<unsigned> diff(8);
  gpu::StreamSyncGuard guard(stream);
  eager.numeric(stream, 0xaa, false);
  graph.numeric(stream, 0xbb, true);
  const auto state = eager.status.get();
  const auto scales = eager.trace.get();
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

#include "cases.inc"

float elapsed(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

void timing(Case c) {
  Fixture f(c);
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
    const std::string action = argc > 1 ? argv[1] : "";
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
      check_case({"gqa", 129, 6, 2, 2});
      for (auto name : {"causal", "weighted"}) check_case({name, 129, 4, 2});
      for (auto name : stress) check_case({name, 129, 1});
    }
#include "actions.inc"
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
