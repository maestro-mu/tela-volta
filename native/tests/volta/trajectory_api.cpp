#include "check.h"
#include "models/h3/trajectory.h"
#include "models/h3/dit_weights_internal.h"
#include "core/safetensors.h"

#include <iostream>

using namespace tela;
namespace dense = model::dense;

static void check_staged_host_block() {
  model::WeightStorage owner;
  owner.resident_blocks = model::block_count - 1;
  const auto index = owner.resident_blocks;
  auto& heap = owner.heap;
  heap.alloc(256);
  heap.align_granularity();
  const auto offset = heap.used();
  heap.reserve_host(offset + heap.granularity());
  heap.alloc_unmapped(1024);
  owner.weights.block_offset[index] = offset;
  owner.weights.block_bytes[index] = 1024;
  owner.weights.block_span[index].header_bytes = 256;
  model::detail::stream_pieces(owner, true);
  const auto& batch = owner.stream_pieces.copies.at(0);
  check::require(batch.size() == 2 && batch[0].bytes == 256 && batch[1].offset == 256 &&
                 batch[1].bytes == 768 && batch[1].host == batch[0].host + 256,
                 "contiguous host block bypasses requested Ring staging");
}

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 2;
  return check::run("volta_trajectory_api", [&] {
    const std::filesystem::path checkpoint = argv[1], fixture = argv[2], root = argv[3];
    check_staged_host_block();
    dense::TrajectoryOptions options;
    const bool packed = argc == 5 && std::string_view(argv[4]) == "w4a16";
    if (packed) {
      options.path = linear::Path::w4a16;
      options.expected_storage = linear::Format::int4;
    }
    options.margin_bytes = std::size_t(1) << 30;
    const auto run = [&](const std::string& name) {
      const auto result = dense::denoise(checkpoint, fixture, root / name, options);
      std::size_t free = 0, total = 0; CUDA_CHECK(cudaMemGetInfo(&free, &total));
      std::cout << name << " free=" << free << " weights=" << result.weight_bytes
                << " upload=" << result.weight_transfer_bytes << " arena=" << result.arena_bytes
                << " scratch=" << result.scratch_bytes << " ring=" << result.ring_bytes << " pins=" << Pinned::total_pinned_bytes() << std::endl;
      return result;
    };
    const auto baseline = run("baseline");
    check::require(!check::error_of([&] { run("baseline"); }).empty(), "success destination cannot be reused by a failed attempt");
    check::require(baseline.forwards == 2 && baseline.total_steps == 2, "all 50 blocks execute both safety-fixture steps");
    const auto video = read_as<float>(Safetensors(root / "baseline/video.safetensors"), "latent");
    const auto audio = read_as<float>(Safetensors(root / "baseline/audio.safetensors"), "latent");
    if (argc == 5 && !packed) {
      const std::filesystem::path expected = argv[4];
      check::require(video == read_as<float>(Safetensors(expected / "video.safetensors"), "latent") &&
                     audio == read_as<float>(Safetensors(expected / "audio.safetensors"), "latent"),
                     "full caller detects changed blocks, sigma, update, projection or modality semantics");
    }
    const auto compare = [&](const std::string& name) {
      check::require(read_as<float>(Safetensors(root / name / "video.safetensors"), "latent") == video &&
                     read_as<float>(Safetensors(root / name / "audio.safetensors"), "latent") == audio,
                     "resident/streaming/graph video and audio are bit exact");
    };
    options.graph = true; run("warm-graph"); compare("warm-graph");
    options.graph = false; options.resident = 47; run("warm-stream"); compare("warm-stream");
    options.resident = 50;
    std::size_t before = 0, after = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&before, &total));
    const auto pins = Pinned::total_pinned_bytes();
    options.on_block = [](int step, int block) { if (step == 0 && block == 2) throw std::runtime_error("injected cancellation after queued work"); };
    check::require(!check::error_of([&] { run("cancel"); }).empty(), "queued-work cancellation propagates");
    check::require(!std::filesystem::exists(root / "cancel/video.safetensors"), "cancelled trajectory has no final latent");
    options.on_block = {};
    options.cap_bytes = 1;
    check::require(!check::error_of([&] { run("budget"); }).empty(), "budget cap refuses full live set before allocation");
    options.cap_bytes = 0;
    run("retry"); compare("retry");
    options.graph = true;
    run("graph"); compare("graph");
    options.graph = false; options.resident = 47;
    run("stream"); compare("stream");
    options.on_block = [](int step, int block) { if (step == 0 && block == 48) throw std::runtime_error("injected streaming cancellation"); };
    check::require(!check::error_of([&] { run("stream-cancel"); }).empty(), "streaming cancellation drains Ring consumer and feeder");
    options.on_block = {};
    run("stream-retry"); compare("stream-retry");
    options.resident = 49;
    options.slots = 1;
    options.source = dense::WeightSource::pageable;
    const auto single = run("pageable"); compare("pageable");
    options.source = dense::WeightSource::pinned;
    {
      check::EnvGuard limit("H3_HOST_PIN_LIMIT_MB", "0");
      check::require(check::error_of([&] { run("no-pin"); }).find("pin") != std::string::npos,
                     "explicit pin failure must not silently choose pageable memory");
    }
    options.slots = 2;
    const auto pinned = run("pinned"); compare("pinned");
    check::require(pinned.ring_bytes == 2 * single.ring_bytes && single.ring_bytes > 0 &&
                   pinned.weight_transfer_bytes == single.weight_transfer_bytes, "slot count and transfer budget");
    options.resident = model::block_count;
    options.stage_refiner = true;
    options.on_block = [pins](int step, int block) {
      if (!step && !block)
        check::require(Pinned::total_pinned_bytes() == pins, "release temporary Refiner pins before the main blocks");
    };
    const auto staged = run("refiner"); compare("refiner");
    options.on_block = {};
    check::require(staged.weight_transfer_bytes == baseline.weight_transfer_bytes &&
                   staged.weight_bytes < baseline.weight_bytes && staged.pinned_bytes > pins,
                   "staged refiner format, size and peak pin accounting");
    options.stage_refiner = false;
    options.graph = true;
    options.chunk_rows /= 2;
    run("replanned"); compare("replanned");
    CUDA_CHECK(cudaMemGetInfo(&after, &total));
    std::cout << "memory before=" << before << " after=" << after << " pins_before=" << pins << " pins_after=" << Pinned::total_pinned_bytes() << '\n';
    check::require(before == after && Pinned::total_pinned_bytes() == pins, "full runner releases arenas, graph and pinned staging after failure/retry");
    std::cout << "resident/stream/graph/cancel/retry/VRAM/pin gates passed\n";
  });
}
