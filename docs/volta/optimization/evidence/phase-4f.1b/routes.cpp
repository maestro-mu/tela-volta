#include "check.h"
#include "models/h3/trajectory.h"
#include "models/h3/request.h"
#include <iostream>

using namespace tela;
namespace dense = model::dense;

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  return check::run("W4 routes", [&] {
    auto stream = gpu::Stream::create(true, true);
    auto r = engine::request::read(argv[2], true);
    dense::TrajectoryOptions opts;
    opts.path = linear::Path::w4a16;
    opts.expected_storage = linear::Format::int4;
    const auto run = [&](const char* label) {
      dense::TrajectoryStats stats;
      auto result = dense::denoise(argv[1], r, 0, stream, stats, opts);
      std::cout << label << " steps=" << stats.forwards << " rows=" << stats.rows
                << " hits=" << stats.spark_hits << " misses=" << stats.spark_misses
                << " load_ms=" << stats.load_ms << " upload_ms=" << stats.weight_upload_ms
                << " scratch=" << stats.scratch_bytes << " mapped=" << stats.weight_bytes
                << " ring=" << stats.ring_bytes << " pins=" << Pinned::total_pinned_bytes() << std::endl;
      if (opts.attention.variant == plan::Variant::spark)
        check::require(stats.spark_hits == (opts.attention.reblock_reuse ? 50 : 0) &&
                       stats.spark_hits + stats.spark_misses == 100, "unexpected reblock history");
      return result;
    };
    const auto same = [](const auto& a, const auto& b) {
      check::require(a.video == b.video && a.audio == b.audio, "latent mismatch");
    };
    const auto original = run("ref2va");
    opts.resident = 0;
    same(original, run("all-streamed"));
    opts.resident = 50;
    opts.graph = true;
    check::require(check::error_of([&] { run("illegal"); }).find("reference CUDA Graph") != std::string::npos,
                   "Ref2VA graph must fail");
    opts.graph = false;
    r.video_t = 19;
    const int text = r.text.rows(), audio = r.audio_t * 2, video = r.video_t * 6 * 10;
    const int end = text + audio + video;
    r.cond_video.clear();
    r.layout = layout::regroup(std::vector<layout::Segment>{{0,text,layout::Kind::text},
        {text,text+audio,layout::Kind::audio},{text+audio,end,layout::Kind::video,19,6,10}},
        std::vector<double>(end*3), std::vector<std::uint8_t>(text,1));
    r.video.resize(video * model::video_in);
    r.noise_video = r.video;
    r.clean_video.assign(r.video.size(), 0.f);
    for (auto& v : r.step_noise_video) v.resize(r.video.size());
    opts.steps = 3;
    const auto baseline = run("dense");
    opts.graph = true;
    same(baseline, run("graph"));
    opts.graph = false;
    opts.attention.variant = plan::Variant::spark;
    opts.attention.min_rows = 0;
    opts.attention.warmup = .1f;
    const auto cached = run("cold");
    opts.on_block = [](int s, int i) { if (s == 2 && i == 5) throw std::runtime_error("injected cancel"); };
    check::require(check::error_of([&] { run("cancel"); }) == "injected cancel", "cancel after cache hits");
    opts.on_block = {};
    same(cached, run("retry"));
    opts.attention.reblock_reuse = false;
    run("reuse-off");
    opts.attention.variant = plan::Variant::dense;
    same(baseline, run("back-to-dense"));
  });
}
