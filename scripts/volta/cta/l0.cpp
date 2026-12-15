// Standalone SM70 L0. Production plan, preparation, policy and finish surround
// a link-time dispatch hook. All data stay on the test host.
#include "kernels/attn/compat/component.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "layout.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace ac = tela::attn::compat;
namespace gpu = tela::gpu;
namespace tela::attn::compat { void configure_mapped(); }
extern int layout_index;
void compare_words(const void*, const void*, std::size_t, unsigned*, cudaStream_t);

namespace {
using Policy = ac::NumericPolicy;
constexpr int count = std::size(layouts);
constexpr int full = 30950;
constexpr int short_rows = 734;
constexpr int width = 128;
constexpr const char* policies[] = {"normal", "strict", "diagnostic"};

template<class T>
struct Array {
  tela::Arena arena;
  std::size_t size;

  explicit Array(std::size_t n) : size(n) { arena.resize(sizeof(T) * std::max(n, std::size_t(1))); }
  T* ptr() const { return reinterpret_cast<T*>(arena.at(0)); }
  std::size_t bytes() const { return sizeof(T) * size; }
  void set(const std::vector<T>& host) const {
    TELA_CHECK(host.size() == size, "upload size");
    if (size) CUDA_CHECK(cudaMemcpy(ptr(), host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> host(size);
    if (size) CUDA_CHECK(cudaMemcpy(host.data(), ptr(), bytes(), cudaMemcpyDeviceToHost));
    return host;
  }
};

template<class T>
ac::View<T> view(T* p, int rows, int heads) {
  return {p, heads * width, width, std::int64_t(std::max(1, rows)) * heads * width};
}

void validate_mapping(unsigned tiles, unsigned groups, int i) {
  if (!tiles) return;
  const auto m = mapping(i, tiles, groups);
  TELA_CHECK(m.grid.y <= 65535 && m.grid.z <= 65535, "grid out of bounds");
  std::vector<unsigned> hits(tiles * groups);
  for (unsigned z = 0; z < m.grid.z; ++z)
    for (unsigned y = 0; y < m.grid.y; ++y)
      for (unsigned x = 0; x < m.grid.x; ++x) {
        const auto coord = m({x, y, z});
        if (coord.x >= tiles) continue;
        TELA_CHECK(coord.y < groups, "invalid group");
        ++hits[coord.y * tiles + coord.x];
      }
  TELA_CHECK(std::all_of(hits.begin(), hits.end(), [](unsigned n) { return n == 1; }), "non-bijective grid");
}

struct Case {
  std::string name;
  int rows, heads, batches = 1, kv = 0;
  bool mixed = false;
  std::string capture;
};

template<class T>
std::vector<T> read_exact(const std::string& path, std::size_t n) {
  std::ifstream file(path, std::ios::binary);
  std::vector<T> out(n);
  TELA_CHECK(file.read(reinterpret_cast<char*>(out.data()), sizeof(T) * n) &&
             file.peek() == std::char_traits<char>::eof(), "bad capture length");
  return out;
}

struct Fixture {
  Case c;
  ac::Shape s;
  Array<float> q, k, v, weights;
  Array<__nv_bfloat16> prefix;
  Array<int> lengths;
  std::array<ac::Segment, 2> segments;
  ac::Prefix previous{};
  int keys;
  std::vector<int> shifts;

  explicit Fixture(Case input)
      : c(input), s{c.rows, c.rows, c.heads, c.batches, c.kv ? c.kv : c.heads, width, width},
        q(std::size_t(s.batches) * s.queries * s.heads * width),
        k(std::size_t(s.batches) * s.keys * s.kv_heads * width), v(k.size),
        weights(s.keys * s.batches), prefix(5 * s.batches * s.kv_heads * width),
        lengths(s.batches), keys(s.keys) {
    if (!c.capture.empty()) {
      load_capture();
      return;
    }
    fill(q, 1, s.heads);
    fill(k, 2, s.kv_heads);
    fill(v, 3, s.kv_heads);
    if (c.name == "prefix" || c.name == "empty_prefix") {
      segments = {{{0, 65, 0, 67, 0, -3}, {65, c.rows, 67, c.rows, 0, 2}}};
      const int n = c.name == "prefix" ? 5 : 0;
      const auto p = view<const __nv_bfloat16>(prefix.ptr(), n, s.kv_heads);
      previous = {p, p, n};
      prefix.set(std::vector<__nv_bfloat16>(prefix.size, __float2bfloat16(.25f)));
      keys += n;
      lengths.set({c.rows, c.rows - 1});
    }
    std::vector<float> w(weights.size);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = c.name == "mask" ? 0.f : float(i % 5) / 4.f;
    if (c.name == "bad_weight") w[0] = -1.f;
    weights.set(w);
  }

  void fill(Array<float>& a, unsigned seed, int heads) {
    // Fixed dyadic values. The mixed masks are from 4C.4 A, step 0, block 49.
    std::vector<float> data(a.size);
    unsigned state = seed;
    for (auto& value : data) {
      state = state * 1664525u + 1013904223u;
      value = float(int(state >> 24) - 128) / 256.f;
    }
    if (c.mixed) {
      for (int b = 0; b < s.batches; ++b)
        for (int h = 0; h < heads; ++h) {
          const auto at = ((std::size_t(b) * c.rows + c.rows / 2) * heads + h) * width;
          const auto mask = seed == 1 ? 0x20800062404e00ULL : 0xa4800062424e0cULL;
          if (seed == 3 && h == 0) data[at] = 64.f;
          if (seed != 3 && (heads == 56 ? (mask >> h) & 1 : (h + b + int(seed)) % 4 == 0))
            data[at] = 64.f;
        }
    }
    if (c.name == "nan" && seed == 1) data[0] = NAN;
    if (c.name == "inf" && seed == 2) data[0] = INFINITY;
    if (c.name == "loss" && seed == 3) data[0] = 80.03f;
    if (c.name == "tiny" && seed == 1) std::fill_n(data.begin(), width, 0x1p-22f);
    a.set(data);
  }

  void load_capture() {
    // Gather the three archived heads of one step/block without changing row order.
    const auto n = full * width;
    std::vector<float> values(3 * n * s.heads);
    shifts.resize(2 * full * s.heads + s.heads);
    int slot = 0;
    for (int h : {0, 27, 55}) {
      const auto path = c.capture + "/" + c.name + "-" + std::to_string(h);
      const auto x = read_exact<float>(path + ".fp32", 3 * n);
      const auto e = read_exact<int>(path + ".i32", 2 * full + 1);
      for (int i = 0; i < 3 * full; ++i)
        std::copy_n(x.data() + i * width, width, values.data() + (i * s.heads + slot) * width);
      for (int i = 0; i <= 2 * full; ++i) shifts[i * s.heads + slot] = e[i];
      ++slot;
    }
    for (auto* a : {&q, &k, &v}) {
      const int plane = a == &q ? 0 : a == &k ? 1 : 2;
      CUDA_CHECK(cudaMemcpy(a->ptr(), values.data() + plane * a->size, a->bytes(), cudaMemcpyHostToDevice));
    }
  }

  ac::Request request(Policy p) {
    ac::Request a{};
    a.input = ac::Raw<float>{view<const float>(q.ptr(), s.queries, s.heads),
        view<const float>(k.ptr(), s.keys, s.kv_heads), view<const float>(v.ptr(), s.keys, s.kv_heads)};
    a.scale = 1.f / std::sqrt(128.f);
    a.policy = p;
    if (c.name == "prefix" || c.name == "empty_prefix") {
      a.segments = segments;
      a.prefixes = {&previous, 1};
      a.query_lengths = lengths.ptr();
      a.key_lengths = lengths.ptr();
      a.causal = true;
      a.weights = weights.ptr();
    }
    if (c.name == "mask" || c.name == "bad_weight" || c.name == "weighted") a.weights = weights.ptr();
    if (c.name == "causal") a.causal = true;
    return a;
  }
};

struct Run {
  Array<float> out, lse;
  Array<unsigned> status{2};
  Array<int> trace;
  ac::Component plan;
  tela::Arena scratch;
  ac::Buffers buffers;

  Run(Fixture& f, Policy p, bool reuse, cudaStream_t stream)
      : out(f.q.size), lse(out.size / width), trace(f.s.batches * (f.s.heads + 2 * f.s.kv_heads)),
        plan([&] {
          auto a = f.request(p);
          a.output = view(out.ptr(), f.s.queries, f.s.heads);
          a.lse = lse.ptr();
          a.admission = status.ptr();
          a.warnings = status.ptr() + 1;
          a.reuse_staged_q = reuse;
          return ac::plan(f.s, a, 0, stream);
        }()) {
    scratch.resize(plan.scratch_bytes());
    auto bump = tela::Bump::over(scratch.at(0), scratch.capacity());
    buffers = ac::carve_buffers(bump, f.s, f.keys, reuse, p != Policy::normal);
  }

  void execute(int index, cudaStream_t stream, ac::Trace events = {}) {
    layout_index = index;
    ac::attend(plan, scratch.at(0), scratch.capacity(), stream, events);
  }

  void numeric(int index, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0, scratch.capacity(), stream));
    CUDA_CHECK(cudaMemsetAsync(out.ptr(), index ? 0x55 : 0xaa, out.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(lse.ptr(), index ? 0x55 : 0xaa, lse.bytes(), stream));
    ac::Trace t{};
    t.scales = {trace.ptr(), trace.size};
    execute(index, stream, t);
    gpu::sync_download(stream);
  }
};

void verify(Fixture& f, Policy policy, bool focused) {
  const auto& s = f.s;
  gpu::Stream stream(true, true);
  const bool reuse = focused || f.c.name == "reuse";
  Run baseline(f, policy, reuse, stream), test(f, policy, reuse, stream);
  Array<unsigned> diff(5);
  gpu::StreamSyncGuard guard(stream);
  baseline.numeric(0, stream);
  const auto state = baseline.status.get();
  const auto scales = baseline.trace.get();
  int corrected = 0;
  for (int h = 0; h < s.heads * s.batches; ++h)
    corrected += scales[h] || scales[s.heads * s.batches + h / (s.heads / s.kv_heads)];
  if (s.heads == 56) {
    TELA_CHECK(corrected == (f.c.mixed ? 15 : 0), "unexpected route");
    if (policy == Policy::normal) TELA_CHECK(!state[0] && !state[1], "normal rejected");
  }
  if (!f.shifts.empty()) {
    const auto n = s.heads * s.queries;
    std::vector<int> exponents(f.shifts.size());
    CUDA_CHECK(cudaMemcpy(exponents.data(), baseline.buffers.qe, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(exponents.data() + n, baseline.buffers.ke, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(exponents.data() + 2 * n, baseline.buffers.ve, s.heads * sizeof(int), cudaMemcpyDeviceToHost));
    TELA_CHECK(exponents == f.shifts, "archived exponents changed");
  }
  for (int i = 1; i < count; ++i) {
    if (focused && i != 3) continue;
    validate_mapping((s.queries + 63) / 64, s.batches * s.heads, i);
    test.numeric(i, stream);
    CUDA_CHECK(cudaMemsetAsync(diff.ptr(), 0, diff.bytes(), stream));
    auto compare = [&](const auto& a, const auto& b, int pos) {
      compare_words(a.ptr(), b.ptr(), a.bytes(), diff.ptr() + pos, stream);
    };
    compare(baseline.out, test.out, 0);
    compare(baseline.lse, test.lse, 1);
    compare(baseline.status, test.status, 2);
    compare(baseline.trace, test.trace, 3);
    // A rejected operation has no defined intermediate output. Exclude only
    // that region, still comparing operands, exponents, flags and diagnostics.
    auto scratch = [&](std::size_t begin, std::size_t end) {
      compare_words(baseline.scratch.at(begin), test.scratch.at(begin), end - begin, diff.ptr() + 4, stream);
    };
    if (state[0]) {
      const auto at = reinterpret_cast<std::byte*>(baseline.buffers.out) - baseline.scratch.at(0);
      scratch(0, at);
      scratch(at + baseline.out.bytes(), baseline.scratch.capacity());
    } else scratch(0, baseline.scratch.capacity());
    gpu::sync_download(stream);
    const auto d = diff.get();
    std::printf("%s,%d,%d,%d,%d,%s,%s,%u,%u,%d,%zu,%zu,%u,%u,%u,%u,%u\n",
        f.c.name.c_str(), s.queries, s.batches, s.heads, s.kv_heads, policies[int(policy)], layouts[i],
        state[0], state[1], corrected, baseline.out.size, baseline.lse.size, d[0], d[1], d[2], d[3], d[4]);
    TELA_CHECK(std::all_of(d.begin(), d.end(), [](unsigned n) { return n == 0; }), "bit mismatch");
  }
}

void check_case(Case c, bool focused = false) {
  Fixture f(c);
  for (auto p : {Policy::normal, Policy::strict, Policy::diagnostic}) verify(f, p, focused);
}

void timing(Case c, int only = -1) {
  Fixture f(c);
  gpu::Stream stream(true, true);
  Run run(f, Policy::normal, true, stream);
  gpu::Event begin(cudaEventDefault), end(cudaEventDefault);
  gpu::StreamSyncGuard guard(stream);
  const int rounds = only < 0 ? 16 : 1;
  for (int round = only < 0 ? -2 : 0; round < rounds; ++round) {
    for (int j = 0; j < (only < 0 ? count : 1); ++j) {
      const int i = only < 0 ? (j + 3 * (round + count)) % count : only;
      run.execute(i, stream, {.prepared = begin, .attended = end});
      gpu::sync_download(stream);
      const auto state = run.status.get();
      TELA_CHECK(!state[0] && !state[1], "timing status");
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
      if (round >= 0) std::printf("%s,%d,%d,%d,%s,%.9g\n", c.name.c_str(), c.rows, round, j, layouts[i], ms);
    }
    std::fflush(stdout);
  }
}

Case workload(int rows, bool mixed) { return {mixed ? "mixed" : "ordinary", rows, 56, 1, 56, mixed}; }

int run(int argc, char** argv) {
  ac::configure_mapped();
  const std::string action = argc > 1 ? argv[1] : "";
  if (action == "timing") {
    std::puts("case,rows,round,position,layout,ms");
    for (int r : {short_rows, full})
      for (bool m : {false, true}) timing(workload(r, m));
    return 0;
  }
  if (action == "profile" && argc == 5) {
    for (int r : {short_rows, full})
      for (bool m : {false, true})
        for (int i = 0; i < count; ++i)
          if (std::to_string(r) == argv[2] && workload(r, m).name == argv[3] && std::string_view(argv[4]) == layouts[i]) {
            timing(workload(r, m), i);
            return 0;
          }
    return 2;
  }
  std::puts("case,rows,batches,heads,kv_heads,policy,layout,admission,warnings,corrected_heads,out_words,lse_words,out_diff,lse_diff,status_diff,scale_diff,scratch_diff");
  if (action == "focus") {
    check_case({"fast", 65, 2}, true);
    check_case({"scaled", 65, 4, 1, 4, true}, true);
  } else if (action == "edges") {
    for (int r : {0, 1, 63, 64, 65, 127, 128, 129}) check_case({"edge", r, 4, 2});
    check_case({"reuse", 321, 4, 2, 4, true});
    for (auto name : {"prefix", "empty_prefix", "causal", "weighted", "mask"})
      check_case({name, 387, 6, 2, 2, true});
    for (auto name : {"bad_weight", "nan", "inf", "loss", "tiny"}) check_case({name, 129, 4});
  } else if (action == "shapes") {
    for (int r : {short_rows, full})
      for (bool m : {false, true}) check_case(workload(r, m));
  } else if (action == "real" && argc == 3) {
    for (int step : {2, 7})
      for (int block : {0, 24, 40, 45, 48, 49})
        check_case({std::to_string(step) + "-" + std::to_string(block), full, 3, 1, 3, false, argv[2]});
  } else return 2;
  return 0;
}
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
