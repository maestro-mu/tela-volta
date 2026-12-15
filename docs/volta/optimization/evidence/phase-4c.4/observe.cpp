// GNU ld diagnostic wrappers for the full 30950-row fixture only.
// No Q/K/V, hidden states, predictions or permutations are copied.
#include "symbols.h"
#include "core/sha256.h"
#include "kernels/attn/compat/component.h"
#include "models/h3/trajectory.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

using namespace tela;
using namespace tela::model::dense;
using Json = nlohmann::json;
using Path = std::filesystem::path;

namespace {
constexpr int H = 56, N = 484, S = 472, K = 94, Blocks = 400;
constexpr int Stride = 44, Samples = N / Stride;
static_assert(N % Stride == 0 && Stride * (Samples - 1) + 31 < S);
extern char dense_check asm(SYM_dense_check);
extern char spark_check asm(SYM_spark_check);
extern char select_keys asm(SYM_select_keys);
extern char complement asm(SYM_complement);

void require(bool ok) {
  if (!ok) throw std::runtime_error("4C.4 diagnostic shape, order or copy failed");
}

template<class T>
T arg(void* p) {
  T value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

template<class T>
struct Host {
  T* ptr = nullptr;
  std::size_t bytes = 0;
  explicit Host(std::size_t n) : bytes(n * sizeof(T)) {
    if (n) require(cudaMallocHost(reinterpret_cast<void**>(&ptr), bytes) == cudaSuccess);
  }
  ~Host() { if (ptr) (void)cudaFreeHost(ptr); }
  Host(const Host&) = delete;
  Host& operator=(const Host&) = delete;

  void save(const char* name) const {
    if (!ptr) return;
    std::ofstream f;
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.open(name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(ptr), bytes);
    f.close();
  }
};

template<class T>
void copy(T* dst, const T* src, std::size_t n, cudaStream_t stream) {
  require(cudaMemcpyAsync(dst, src, sizeof(T) * n, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
}

struct Observation {
  int block = -1, checked = 0, selections = 0, counts = 0, finite = 0;
  const bool spark;
  const std::size_t floats;
  Host<float> post, scores;
  Host<int> ids, lengths;
  Host<unsigned> flags{Blocks * (2 * H + 2)};

  Observation(bool enabled, std::size_t n)
      : spark(enabled), floats(n), post(8 * n), scores(enabled ? 300 * H * Samples * S : 0),
        ids(enabled ? 300 * H * Samples * K : 0), lengths(enabled ? 300 * H * N : 0) {}

  void inspect(const void* fn, void** args, cudaStream_t stream) {
    const int i = block - 100;
    if (fn == &select_keys || fn == &complement) {
      // Before select_keys, ids still contains the FP32 routing scores.
      // Before complement, it contains ascending key IDs, followed by unused slots.
      const auto shape = arg<std::array<int, 5>>(args[0]);
      require(spark && i >= 0 && i < 300 && shape == std::array<int, 5>{30950, H, N, 30240, K});
      const int* src = arg<int*>(args[1]) + (i % 32) * N;
      const bool before = fn == &select_keys;
      const int width = before ? S : K;
      const int offset = i * H * Samples * width;
      void* dst = before ? static_cast<void*>(scores.ptr + offset) : static_cast<void*>(ids.ptr + offset);
      require(cudaMemcpy2DAsync(dst, width * 4, src, Stride * N * 4, width * 4, H * Samples,
                                cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      if (before) {
        require(selections++ == i);
      } else {
        require(counts++ == i);
        copy(lengths.ptr + i * H * N, arg<int*>(args[2]), H * N, stream);
      }
    }
    if (fn == &dense_check || fn == &spark_check) {
      const auto e = arg<attn::compat::Execution>(args[0]);
      require(e.keys == 30950 && e.shape.heads == H && block == checked++ && block < Blocks);
      require((fn == &spark_check) == (spark && i >= 0));
      copy(flags.ptr + block * (2 * H + 2), e.memory.scaled, 2 * H + 2, stream);
    }
  }
};
thread_local Observation* obs = nullptr;

template<class Range>
std::string digest(const Range& values) {
  return Sha256().update(values.data(), values.size() * sizeof(float)).hex();
}

std::string stacked(const std::vector<std::vector<float>>& values) {
  Sha256 hash;
  for (const auto& v : values) hash.update(v.data(), v.size() * sizeof(float));
  return hash.hex();
}

Json status(Status s) { return {s.linear, s.attention, s.epilogue, s.warnings}; }
}  // namespace

extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* fn, dim3 grid, dim3 threads, void** args,
                                              size_t smem, cudaStream_t stream) {
  if (obs && obs->block >= 0) obs->inspect(fn, args, stream);
  return __real_cudaLaunchKernel(fn, grid, threads, args, smem, stream);
}

// Only application cudaHostRegister calls. The observer uses separate cudaMallocHost storage.
extern "C" cudaError_t __real_cudaHostRegister(void*, size_t, unsigned);
extern "C" cudaError_t __wrap_cudaHostRegister(void* p, size_t n, unsigned flags) {
  auto rc = __real_cudaHostRegister(p, n, flags);
  std::fprintf(stderr, "pin register %p %zu %d\n", p, n, int(rc));
  return rc;
}
extern "C" cudaError_t __real_cudaHostUnregister(void*);
extern "C" cudaError_t __wrap_cudaHostUnregister(void* p) {
  auto rc = __real_cudaHostUnregister(p);
  std::fprintf(stderr, "pin unregister %p 0 %d\n", p, int(rc));
  return rc;
}

#define INTERCEPT(type, name, args) \
  type real_##name args asm("__real_" SYM_##name); \
  type wrap_##name args asm("__wrap_" SYM_##name); \
  type wrap_##name args

INTERCEPT(void, finite, (const float* values, std::size_t n, unsigned* bits, cudaStream_t stream)) {
  real_finite(values, n, bits, stream);
  // dit_render_fp32 checks prediction first, then the post-scheduler latent x.
  if (obs && n == obs->floats && ++obs->finite % 2 == 0) {
    require(obs->finite <= 16 && obs->block + 1 == 50 * (obs->finite / 2));
    copy(obs->post.ptr + (obs->finite / 2 - 1) * n, values, n, stream);
  }
}

INTERCEPT(model::Result, denoise, (const Path& checkpoint, const model::Request& r, int device, cudaStream_t stream,
                                   TrajectoryStats& stats, TrajectoryOptions opts, const Path& output)) {
  require(!obs && !opts.trace && !opts.graph && output.empty() && opts.resident == 50 &&
          opts.policy == kernels::numeric::Policy::normal && r.layout.rows == 30950 &&
          r.video.size() == 30240 * 96 && r.audio.size() == 470 * 32);
  Observation o(opts.attention.variant == plan::Variant::spark, r.video.size() + r.audio.size());
  opts.on_block = [&, prior = opts.on_block](int step, int block) {
    if (prior) prior(step, block);
    o.block = step * 50 + block;
  };
  auto result = [&] {
    struct Reset { ~Reset() { obs = nullptr; } } reset;
    obs = &o;
    return real_denoise(checkpoint, r, device, stream, stats, std::move(opts), output);
  }();
  require(o.finite == 16 && o.checked == Blocks && o.selections == o.counts &&
          o.counts == (o.spark ? 300 : 0));
  const auto last = o.post.ptr + 7 * o.floats;
  require(std::memcmp(last, result.video.data(), result.video.size() * 4) == 0 &&
          std::memcmp(last + result.video.size(), result.audio.data(), result.audio.size() * 4) == 0);
  o.post.save("post.f32");
  o.scores.save("scores.f32");
  o.ids.save("ids.i32");
  o.lengths.save("counts.i32");
  o.flags.save("flags.u32");
  Json steps = Json::array();
  for (const auto& step : stats.steps)
    steps.push_back({{"wall_ms", step.wall_ms}, {"embed_ms", step.embed_ms}, {"blocks_ms", step.blocks_ms},
                     {"head_ms", step.head_ms}, {"sampler_ms", step.sampler_ms}, {"status", status(step.status)},
                     {"block_ms", step.block_ms}});
  Json inputs{{"text", digest(r.text.fp32())}, {"cond_video", digest(r.cond_video)},
              {"video", digest(r.video)}, {"audio", digest(r.audio)}, {"sigmas", digest(r.sigmas)},
              {"noise_video", digest(r.noise_video)}, {"noise_audio", digest(r.noise_audio)},
              {"step_noise_video", stacked(r.step_noise_video)}, {"step_noise_audio", stacked(r.step_noise_audio)}};
  Json data{{"inputs", inputs}, {"rows", stats.rows}, {"text", stats.text_rows}, {"video", stats.video_rows},
            {"audio", stats.audio_rows}, {"ref", stats.reference_rows}, {"nfe", stats.forwards},
            {"ring_bytes", stats.ring_bytes}, {"weight_transfer_bytes", stats.weight_transfer_bytes},
            {"weight_bytes", stats.weight_bytes}, {"arena_bytes", stats.arena_bytes},
            {"scratch_bytes", stats.scratch_bytes}, {"pinned_bytes", stats.pinned_bytes},
            {"observer_host_bytes", o.post.bytes + o.scores.bytes + o.ids.bytes + o.lengths.bytes + o.flags.bytes},
            {"spark_hits", stats.spark_hits}, {"spark_misses", stats.spark_misses},
            {"refiner_status", status(stats.refiner_status)}, {"load_ms", stats.load_ms},
            {"upload_ms", stats.weight_upload_ms}, {"refiner_ms", stats.refiner_ms},
            {"denoise_ms", stats.wall_ms}, {"steps", steps}, {"audio_scale", r.audio_scale},
            {"video_sha256", digest(result.video)}, {"raw_audio_sha256", digest(result.audio)},
            {"audio_sha256", digest(model::unscale_audio_latent(result.audio, r.audio_scale))}};
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open("stats.json");
  file << data.dump(2) << '\n';
  file.close();
  return result;
}
