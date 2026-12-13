#include "core/ring.h"
#include "models/common/fit.h"
#include "models/h3/video_vae.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <thread>
#include <tuple>

namespace {

using namespace tela;
using check::require;
using vae::Encoder;
using vae::EncodeTap;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <class T>
std::vector<T> read_pixels(const fs::path& path) {
  std::vector<T> values(192 * 320 * 3);
  const auto bytes = values.size() * sizeof(T);
  std::ifstream input(path, std::ios::binary);
  require(fs::file_size(path) == bytes && input.read(reinterpret_cast<char*>(values.data()), bytes), "invalid pixels");
  return values;
}

template <class T>
void save(const fs::path& path, const std::vector<T>& values) {
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
  output.close();
  require(output.good(), "cannot save " + path.string());
}

template <class T>
void same(const std::vector<T>& a, const std::vector<T>& b, const std::string& name) {
  require(!a.empty() && a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)), name);
}

struct Output {
  std::vector<float> latent;
  std::vector<EncodeTap> taps;
};

void compare(const Output& first, const Output& next) {
  same(first.latent, next.latent, "latent mismatch");
  require(next.taps.size() == first.taps.size(), "tap count mismatch");
  for (std::size_t i = 0; i < first.taps.size(); ++i) {
    const auto& a = first.taps[i];
    const auto& b = next.taps[i];
    require(a.tile == b.tile && a.name == b.name && a.c == b.c && a.t == b.t && a.h == b.h && a.w == b.w,
            "tap descriptor mismatch");
    same(a.values, b.values, "activation mismatch: " + a.name);
  }
}

using Scratch = test_gpu::DeviceBuf<std::byte>;

template <class T>
Output trace(const Encoder& enc, const T* pixels, const Scratch& scratch, cudaStream_t stream) {
  Output result;
  result.latent = enc.encode(pixels, 1, 192, 320, scratch.ptr, scratch.bytes(), stream, &result.taps);
  require(result.latent.size() == 5760 && result.taps.size() == 70, "expected 2 tiles of 34 layers and input");
  std::sort(result.taps.begin(), result.taps.end(), [](const auto& a, const auto& b) {
    return std::tie(a.tile, a.name) < std::tie(b.tile, b.name);
  });
  return result;
}

template <class T>
void repeat(const fs::path& checkpoint, const std::vector<T>& input, const fs::path& folder, cudaStream_t stream) {
  auto enc = Encoder::load(checkpoint);
  const auto full = enc->scratch_bytes(1, 192, 320);
  Scratch scratch(full);
  const auto first = trace(*enc, input.data(), scratch, stream);
  fs::create_directories(folder);
  save(folder / "latent.f32", first.latent);
  for (const auto& t : first.taps)
    save(folder / ("tile" + std::to_string(t.tile) + "." + t.name + ".f16"), t.values);
  for (int i = 0; i < 2; ++i) compare(first, trace(*enc, input.data(), scratch, stream));
  enc->set_vram_budget(full - 1);
  const auto single = enc->scratch_bytes(1, 192, 320);
  require(single < full, "expected B=1");
  {
    Scratch limited(single);
    compare(first, trace(*enc, input.data(), limited, stream));
    require(!check::error_of([&] {
      enc->encode(input.data(), 1, 192, 320, limited.ptr, single - 1, stream);
    }).empty(), "short workspace accepted");
    compare(first, trace(*enc, input.data(), limited, stream));
  }
  enc->set_vram_budget(0);
  for (int side : {32, 256}) {
    const auto size = enc->scratch_bytes(1, side, side);
    Scratch other(size);
    std::vector<T> square(3 * side * side, T{});
    const auto latent = enc->encode(square.data(), 1, side, side, other.ptr, size, stream);
    require(latent.size() == 24 * std::size_t(side / 16) * (side / 16), "square latent shape");
    compare(first, trace(*enc, input.data(), scratch, stream));
  }
  enc.reset();
  enc = Encoder::load(checkpoint);
  compare(first, trace(*enc, input.data(), scratch, stream));
  same(first.latent, enc->encode(input.data(), 1, 192, 320, scratch.ptr, full, stream), "untapped latent");
  std::printf("%s B2=%zu B1=%zu input+34 layers x 2 tiles and 5760 latent values exact: 3 repeats, budget, retry, 32/256, reload, untapped\n",
              folder.filename().string().c_str(), full, single);
}

void lifecycle(const fs::path& checkpoint, std::vector<__half> input, cudaStream_t stream) {
  require(!check::error_of([&] { Encoder::load(checkpoint, vae::EncodePrecision::int8_levels01); }).empty(),
          "int8 encoder accepted");
  const auto enc = Encoder::load(checkpoint);
  for (int side : {0, 16, 33, std::numeric_limits<int>::max() - 15})
    require(!check::error_of([&] { enc->scratch_bytes(1, side, 320); }).empty(), "bad dimension accepted");
  require(!check::error_of([&] { enc->scratch_bytes(2, 192, 320); }).empty(), "video accepted");
  const auto bytes = enc->scratch_bytes(1, 192, 320);
  Scratch scratch(bytes);
  std::atomic<bool> cancel{false};
  const auto run = [&] { return enc->encode(input.data(), 1, 192, 320, scratch.ptr, bytes, stream, nullptr, &cancel); };
  const auto expected = run();
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  const auto error = check::error_of(run);
  std::printf("capture probe: %s\n", error.c_str());
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  if (graph) CUDA_CHECK(cudaGraphDestroy(graph));
  require(error.find("graph capture") != std::string::npos, "graph capture not rejected");
  enc->set_vram_budget(1);
  require(!check::error_of(run).empty(), "impossible budget accepted");
  enc->set_vram_budget(0);
  const auto old = input[0];
  input[0] = __float2half_rn(std::numeric_limits<float>::infinity());
  require(check::error_of(run).find("non-finite") != std::string::npos, "Inf input accepted");
  input[0] = old;
  same(expected, run(), "numerical retry");
  for (cudaStream_t current : {stream, cudaStream_t{}}) {
    stream = current;
    {
      std::atomic<bool> listening{false};
      std::jthread request([&](std::stop_token stop) {
        listening.store(true);
        while (!stop.stop_requested()) {
          if (cudaStreamQuery(stream) == cudaErrorNotReady) {
            cancel.store(true);
            return;
          }
          std::this_thread::yield();
        }
      });
      while (!listening.load()) std::this_thread::yield();
      require(check::error_of(run) == "cancelled", "expected in-flight cancellation");
    }
    require(cudaStreamQuery(stream) == cudaSuccess, "stream still busy after cancellation");
    cancel.store(false);
    same(expected, run(), "cancel retry");
  }
  std::puts("invalid shapes, video, int8, graph, budget, numerical failure and in-flight cancellation checked, retry exact");
}

void tile_boundaries(const fs::path& checkpoint, cudaStream_t stream) {
  const auto enc = Encoder::load(checkpoint);
  std::mt19937 rng(703035);
  const int sizes[][3] = {{272, 192, 2}, {272, 272, 4}, {656, 848, 20}, {48, 80, 1}};
  for (const auto& [h, w, count] : sizes) {
    const auto tiles = vae::split_tiles(h, 64).start.size() * vae::split_tiles(w, 64).start.size();
    require(tiles == std::size_t(count), "tile count");
    std::vector<std::uint8_t> rgb(3 * h * w);
    for (auto& value : rgb) value = std::uint8_t(rng() >> 24);
    enc->set_vram_budget(0);
    const auto full = enc->scratch_bytes(1, h, w);
    const auto run = [&](std::size_t bytes) {
      Scratch scratch(bytes);
      return enc->encode(rgb.data(), 1, h, w, scratch.ptr, bytes, stream);
    };
    const auto first = run(full);
    require(first.size() == std::size_t(24 * (h / 16) * (w / 16)), "tile canvas shape");
    enc->set_vram_budget(1);
    const auto single = enc->scratch_bytes(1, h, w);
    require(count == 1 || single < full, "expected smaller tile plan");
    enc->set_vram_budget(single);
    same(first, run(single), "tile batch changed latent");
    std::printf("%dx%d tiles=%d full=%zu single=%zu exact\n", h, w, count, full, single);
  }
}

void bench(const fs::path& checkpoint, const std::vector<std::uint8_t>& rgb, cudaStream_t stream, int iterations) {
  const auto start = Clock::now();
  const auto enc = Encoder::load(checkpoint);
  const auto load_ms = elapsed(start);
  const auto bytes = enc->scratch_bytes(1, 192, 320);
  Scratch scratch(bytes);
  std::printf("load_ms=%.6f weights_pin_bytes=%zu scratch_bytes=%zu\n", load_ms, Pinned::total_pinned_bytes(), bytes);
  std::vector<float> first;
  for (int i = 0; i < iterations; ++i) {
    const auto t = Clock::now();
    auto y = enc->encode(rgb.data(), 1, 192, 320, scratch.ptr, bytes, stream);
    const double ms = elapsed(t);
    if (!i) first = y;
    else same(first, y, "benchmark drift");
    std::printf("run=%d encode_ms=%.6f pinned_bytes=%zu\n", i, ms, Pinned::total_pinned_bytes());
  }
}

}

int main(int argc, char** argv) {
  return test_gpu::run("volta_video_encoder", [&] {
    require(argc == 4, "expected CHECKPOINT FIXTURE OUTPUT_DIR|bench|profile|lifecycle|tiles");
    const fs::path checkpoint = argv[1], fixture = argv[2], output = argv[3];
    gpu::Stream stream(true, true);
    const auto rgb = read_pixels<std::uint8_t>(fixture / "rgb.u8");
    const auto model = read_pixels<__half>(fixture / "model.f16");
    const auto pinned = Pinned::total_pinned_bytes();
    if (output == "bench" || output == "profile") {
      bench(checkpoint, rgb, stream, output == "bench" ? 11 : 2);
    } else if (output == "lifecycle") {
      lifecycle(checkpoint, model, stream);
    } else if (output == "tiles") {
      tile_boundaries(checkpoint, stream);
    } else {
      repeat(checkpoint, rgb, output / "rgb", stream);
      repeat(checkpoint, model, output / "model", stream);
    }
    require(Pinned::total_pinned_bytes() == pinned, "pinned memory leak");
    std::printf("pinned_after_bytes=%zu\n", pinned);
  });
}
