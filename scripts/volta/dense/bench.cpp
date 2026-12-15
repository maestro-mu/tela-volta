#include "kernels/attn/compat/component.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "variants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace ac = tela::attn::compat;
namespace gpu = tela::gpu;
namespace tela::attn::compat { void setup(bool); }
extern int layout_index;
void compare_words(const void*, const void*, std::size_t, unsigned*, cudaStream_t);
void compare_scaled(ac::Shape, const int*, const float*, const float*, const float*, const float*,
                    unsigned*, cudaStream_t);

namespace {
#define NAME(v) #v,
constexpr const char* layouts[] = {"current", VARIANTS(NAME)};
#undef NAME
constexpr const char* stress[] = {"v_only", "round", "vanish", "cancel", "split", "zero", "subnormal", "rnzero"};

template<class Input>
void challenge(const Input& c, unsigned seed, std::vector<float>& data) {
  if (c.name == "v_only" && seed == 3) data[0] = 64.f;
  if (std::find(std::begin(stress) + 1, std::end(stress), c.name) == std::end(stress)) return;
  std::fill(data.begin(), data.end(), 0.f);
  if (seed == 1) {
    for (int r = 0; r < c.rows; ++r) data[128 * r] = 8.f;
  } else if (seed == 2) {
    for (int r = 0; r < c.rows; ++r) data[128 * r] = -32.f;
    data[0] = c.name == "round" ? -17.f : c.name == "vanish" ? -25.5f :
              c.name == "rnzero" ? -8.f : 0.f;
    data[128 * 64] = 0.f;
    if (c.name == "cancel" || c.name == "split") {
      data[128] = -0x1p-10f;
      data[128 * 64] = c.name == "cancel" ? .4921875f : 1.f;
    }
  } else {
    data[0] = c.name == "zero" ? 0.f : c.name == "rnzero" || c.name == "subnormal" ? 0x1p-148f : 1.f;
    if (c.name == "cancel" || c.name == "split") data[128] = -1.f;
  }
}

#include "fixture.inc"
  for (int i = 1; i < count; ++i) {
#ifdef PAIRS
    constexpr bool k64 = false;
#else
    const bool k64 = i == count - 1;
#endif
    const bool fast = s.heads == s.kv_heads && s.keys && f.c.name != "causal" && f.c.name != "weighted" &&
                      f.c.name != "mask" && f.c.name != "bad_weight";
    test.numeric(i, stream);
    CUDA_CHECK(cudaMemsetAsync(diff.ptr(), 0, diff.bytes(), stream));
    auto compare = [&](const auto& a, const auto& b, int pos) {
      compare_words(a.ptr(), b.ptr(), a.bytes(), diff.ptr() + pos, stream);
    };
    compare(baseline.out, test.out, 0);
    compare(baseline.lse, test.lse, 1);
    compare(baseline.status, test.status, 2);
    compare(baseline.trace, test.trace, 3);
    auto scratch = [&](std::size_t begin, std::size_t end) {
      compare_words(baseline.scratch.at(begin), test.scratch.at(begin), end - begin, diff.ptr() + 4, stream);
    };
    const bool rounded = fast && k64 && !state[0];
    if (state[0] || rounded) {
      const auto at = reinterpret_cast<std::byte*>(baseline.buffers.out) - baseline.scratch.at(0);
      scratch(0, at);
      scratch(at + baseline.out.bytes(), baseline.scratch.capacity());
    } else scratch(0, baseline.scratch.capacity());
    if (rounded && corrected)
      compare_scaled(s, baseline.trace.ptr(), baseline.out.ptr(), test.out.ptr(), baseline.lse.ptr(),
                     test.lse.ptr(), diff.ptr() + 5, stream);
    gpu::sync_download(stream);
    const auto d = diff.get();
    std::printf("%s,%d,%d,%d,%d,%s,%s,%u,%u,%d,%zu,%zu,%u,%u,%u,%u,%u,%u\n",
        f.c.name.c_str(), s.queries, s.batches, s.heads, s.kv_heads, policies[int(policy)], layouts[i],
        state[0], state[1], corrected, baseline.out.size, baseline.lse.size, d[0], d[1], d[2], d[3], d[4], d[5]);
    TELA_CHECK(std::all_of(d.begin() + (rounded ? 2 : 0), d.end(), [](unsigned n) { return n == 0; }),
               "unexpected bit mismatch");
  }
}

#include "cases.inc"
#ifdef QUALITY
#include "quality.h"
#endif

void timing(Case c, int only = -1) {
  Fixture f(c);
  gpu::Stream stream(true, true);
  Run run(f, Policy::normal, true, stream);
  gpu::Event start(cudaEventDefault), begin(cudaEventDefault), end(cudaEventDefault), finish(cudaEventDefault);
  gpu::StreamSyncGuard guard(stream);
  const int rounds = only < 0 ? 16 : 1;
  for (int round = only < 0 ? -2 : 0; round < rounds; ++round) {
    for (int j = 0; j < (only < 0 ? count : 1); ++j) {
      const int i = only < 0 ? (j + 3 * (round + count)) % count : only;
      CUDA_CHECK(cudaEventRecord(start, stream));
      run.execute(i, stream, {.prepared = begin, .attended = end, .finished = finish});
      gpu::sync_download(stream);
      const auto state = run.status.get();
      TELA_CHECK(!state[0] && !state[1], "timing status");
      float ms = 0, total = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
      CUDA_CHECK(cudaEventElapsedTime(&total, start, finish));
      if (round >= 0) std::printf("%s,%d,%d,%d,%s,%.9g,%.9g,%zu\n",
          c.name.c_str(), c.rows, round, j, layouts[i], ms, total, run.plan.scratch_bytes());
    }
    std::fflush(stdout);
  }
}

int run(int argc, char** argv) {
  const std::string action = argc > 1 ? argv[1] : "";
  if (action == "resources") {
    std::puts("variant,kernel,regs,static_B,dynamic_B,local_B,carveout_pct,ctas,sm_regs,sm_bytes,max_blocks,max_threads,sms");
    ac::setup(true);
    return 0;
  }
  ac::setup(false);
#ifdef QUALITY
  if (action == "quality" && argc == 3) return quality(argv[2]);
#endif
  if (action == "timing") {
    std::puts("case,rows,round,position,variant,ms,total_ms,scratch_B");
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
  std::puts("case,rows,batches,heads,kv_heads,policy,variant,admission,warnings,corrected_heads,out_words,lse_words,out_diff,lse_diff,status_diff,scale_diff,scratch_diff,semantic_diff");
  if (action == "edges")
    for (auto name : stress) check_case({name, 129, 1});
#include "actions.inc"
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
