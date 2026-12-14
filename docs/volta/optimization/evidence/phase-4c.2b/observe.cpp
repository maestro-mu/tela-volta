// Diagnostic link only. See phase-4a/observe.cpp and native/tests/volta/ref2va_request.cpp.
#include "core/cuda_raii.h"
#include "core/sha256.h"
#include "kernels/attn/compat/component.h"
#include "models/h3/request.h"
#include "models/h3/trajectory.h"
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <set>

using namespace tela;
namespace ac = tela::attn::compat;
using Json = nlohmann::json;

namespace {
constexpr int rows = 30950, heads = 56, dim = 128;
thread_local int step = -1, block = -1;
thread_local std::set<std::pair<int, int>> seen;
thread_local Json records = Json::array();

void capture(ac::Execution e, int head, cudaStream_t stream) {
  const auto& m = e.memory;
  const auto prefix = "private/" + std::to_string(step) + "-" + std::to_string(block) + "-" + std::to_string(head);
  std::vector<float> x(3 * rows * dim);
  std::vector<int> shifts(2 * rows + 1);
  unsigned admission = 0, warnings = 0;
  gpu::StreamSyncGuard drain(stream);
  auto gather = [=](auto* dst, const auto* src, int width) {
    const auto bytes = width * sizeof(*dst);
    CUDA_CHECK(cudaMemcpy2DAsync(dst, bytes, src + head * width, bytes * heads, bytes, rows,
                                 cudaMemcpyDeviceToHost, stream));
  };
  gather(x.data(), m.q, dim);
  gather(x.data() + rows * dim, m.k, dim);
  gather(x.data() + 2 * rows * dim, m.v, dim);
  gather(shifts.data(), m.qe, 1);
  gather(shifts.data() + rows, m.ke, 1);
  CUDA_CHECK(cudaMemcpyAsync(&shifts.back(), m.ve + head, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&admission, e.admission, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
  if (e.warnings)
    CUDA_CHECK(cudaMemcpyAsync(&warnings, e.warnings, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
  gpu::sync_diagnostic(stream);
  drain.dismiss();
  TELA_CHECK(!admission, "attention rejected input");
  const auto save = [&](const char* ext, const auto& data) {
    std::ofstream f;
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.open(prefix + ext, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), sizeof(data[0]) * data.size());
    f.close();
  };
  save(".fp32", x);
  save(".i32", shifts);
  records.push_back({{"step", step}, {"block", block}, {"head", head}, {"admission", admission},
                     {"warnings", e.warnings ? Json(warnings) : Json(nullptr)}});
}

Json status(model::dense::Status s) {
  return {s.linear, s.attention, s.epilogue, s.warnings};
}
}  // namespace

using Dispatch = decltype(ac::dispatch);
extern Dispatch original asm("__real_" SYMBOL);
extern Dispatch observed asm("__wrap_" SYMBOL);

void observed(ac::Execution e, ac::Segment s, int prefix, int length, bool causal, cudaStream_t stream) {
  if ((step == 2 || step == 7) &&
      (block == 0 || block == 24 || block == 40 || block == 45 || block == 48 || block == 49)) {
    const auto& a = e.shape;
    TELA_CHECK(e.fast && !causal && !prefix && !length && !s.query_begin && !s.key_begin &&
               s.query_end == rows && s.key_end == rows && a.queries == rows && a.keys == rows &&
               e.keys == rows && a.batches == 1 && a.heads == heads && a.kv_heads == heads &&
               a.dim == dim && a.value_dim == dim && stream, "unexpected dense layout");
    TELA_CHECK(seen.emplace(step, block).second, "duplicate dispatch");
    // prepare wrote separate half_* buffers. The next call may overwrite the staged FP32 Q.
    for (int head : {0, 27, 55}) capture(e, head, stream);
    std::cerr << "captured step " << step << " block " << block << '\n';
  }
  original(e, s, prefix, length, causal, stream);
}

int main(int argc, char** argv) try {
  TELA_CHECK(argc == 3 && std::filesystem::create_directory("private"), "require fresh capture directory");
  const auto request = engine::request::read(argv[2], true);
  TELA_CHECK(request.sampler == model::Sampler::lcm && request.sigmas.size() == 9 &&
             request.layout.rows == rows && request.layout.ref_video_begin == 30890 &&
             request.layout.ref_video_end == rows, "unexpected Ref2VA fixture");
  gpu::Stream stream(true, true);
  model::dense::TrajectoryOptions options;
  options.on_block = [](int i, int j) { step = i; block = j; };
  options.on_block_done = [](int, int) { step = block = -1; };
  model::dense::TrajectoryStats stats;
  const auto result = model::dense::denoise(argv[1], request, 0, stream, stats, std::move(options));
  TELA_CHECK(stats.forwards == 8 && records.size() == 36 && stats.steps.size() == 8, "incomplete capture");
  const auto sha = [](const auto& t) { return Sha256().update(t.data(), t.size() * sizeof(float)).hex(); };
  Json data{{"shape", {3, rows, dim}}, {"order", "QKV,engine,channel"}, {"captures", records},
            {"video_sha256", sha(result.video)}, {"raw_audio_sha256", sha(result.audio)},
            {"refiner_status", status(stats.refiner_status)}};
  for (const auto& s : stats.steps) data["step_status"].push_back(status(s.status));
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open("capture.json");
  out << data.dump(2) << '\n';
  out.close();
  return 0;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}
