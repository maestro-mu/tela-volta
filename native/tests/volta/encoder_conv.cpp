#include "encoder_conv_oracle.h"
#include "kernels/conv/conv.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>

namespace {

using namespace tela;
using check::require;
using conv::Format;
using conv::Path;
using encoder_oracle::Case;
using encoder_oracle::Data;
using encoder_oracle::Residual;
using test_gpu::DeviceBuf;

constexpr auto fp16 = Format::fp16;
constexpr auto base = Path::base;

// Check every prepared value independently of the sizes and offsets returned
// by the packer. The expected source order is K,C,T,R,S (no channel padding).
void check_weight(const Case& c, const Data& d, const conv::Weight& w, int begin) {
  const int cp = (c.channels + 7) / 8 * 8;
  require(w.c == cp && w.k == c.filters && w.t == c.time - begin && w.r == c.side && w.s == c.side &&
              !w.scale && w.bias, c.name + ": prepared weight descriptor");
  const auto count = std::size_t(w.k) * w.t * w.r * w.s * cp;
  const auto packed = test_gpu::download_vec<__half>(w.codes, count);
  const auto bias = test_gpu::download_vec<float>(w.bias, w.k);
  std::size_t dst = 0;
  for (int k = 0; k < w.k; ++k) {
    require(bias[k] == (d.bias.empty() ? 0.f : __half2float(d.bias[k])), c.name + ": FP32 bias");
    for (int t = begin; t < c.time; ++t) {
      for (int tap = 0; tap < c.side * c.side; ++tap) {
        for (int ch = 0; ch < cp; ++ch) {
          const auto src = ((std::size_t(k) * c.channels + ch) * c.time + t) * c.side * c.side + tap;
          const auto expected = ch < c.channels ? d.kctrs[src] : __float2half_rn(0.f);
          if (std::memcmp(&packed[dst], &expected, sizeof(expected)) != 0)
            throw std::runtime_error(c.name + ": packed weight at " + std::to_string(dst));
          ++dst;
        }
      }
    }
  }
}

conv::Weight pack(const Case& c, const Data& d, int begin, DeviceBuf<std::byte>& block, cudaStream_t stream) {
  const int cp = (c.channels + 7) / 8 * 8, kept = c.time - begin;
  const std::size_t codes = std::size_t(c.filters) * kept * c.side * c.side * cp * sizeof(__half);
  const std::size_t bytes = conv::weight_bytes(fp16, c.filters, kept, c.side, c.side, cp);
  require(bytes == codes + (std::size_t(c.filters) * sizeof(float) + 15) / 16 * 16, c.name + ": weight bytes");
  block = DeviceBuf<std::byte>(bytes);
  block.fill_byte(0xff);
  const auto w = conv::weight_at(fp16, block.ptr, c.filters, kept, c.side, c.side, cp);
  require(w.codes == block.ptr && static_cast<void*>(w.bias) == block.ptr + codes &&
              std::uintptr_t(w.codes) % 256 == 0 && std::uintptr_t(w.bias) % 16 == 0, c.name + ": weight layout");
  const DeviceBuf<__half> raw(d.kctrs), bias(d.bias);
  conv::prepare_weight(fp16, raw.ptr, bias.ptr, c.filters, c.channels, c.time, c.side, c.side, begin, w, stream);
  gpu::sync_download(stream);
  check_weight(c, d, w, begin);
  return w;
}

conv::Input prepare(const Case& c, const DeviceBuf<__half>& x, DeviceBuf<std::byte>& block, cudaStream_t stream) {
  const conv::Shape shape{c.batch, 1, c.height, c.width, c.channels};
  const int cp = (c.channels + 7) / 8 * 8;
  if (c.side == 1 && cp == c.channels) return {x.ptr, nullptr, shape};
  const conv::Pad pad{0, c.before(), c.after(), c.before(), c.after()};
  block = DeviceBuf<std::byte>(conv::prepared_bytes(fp16, shape, pad, cp));
  block.fill_byte(0xff);
  const auto in = conv::prepare(base, fp16, x.ptr, shape, nullptr, nullptr, nullptr, 32, pad, cp, block.ptr, stream);
  const auto& s = in.shape;
  require(in.codes == block.ptr && !in.scale && s.n == c.batch && s.d == 1 && s.c == cp &&
              s.h == c.height + pad.top + pad.bottom && s.w == c.width + pad.left + pad.right,
          c.name + ": prepared activation descriptor");
  return in;
}

void report(const Case& c, const conv::Input& in, const std::vector<int>& rows, const encoder_oracle::Error& e,
            std::size_t bytes, std::array<float, 3> times, unsigned status) {
  std::sort(times.begin(), times.end());
  const auto& s = in.shape;
  const double diff = std::sqrt(e.vs_fma_half2 / (e.fma_half_norm2 > 0 ? e.fma_half_norm2 : 1.));
  const nlohmann::json result{
      {"layer", c.name}, {"input", {s.n, 1, c.height, c.width, c.channels}},
      {"ndhwc", {s.n, s.d, s.h, s.w, s.c}}, {"output", {s.n, 1, c.out_h(), c.out_w(), c.filters}},
      {"mnk_per_tile", {c.pixels(), c.filters, c.side * c.side * s.c}},
      {"kctrs", {c.filters, c.channels, c.time, c.side, c.side}}, {"t_begin", c.time - 1},
      {"weight", "fp16 K1RSCpad"}, {"bias", c.bias}, {"stride", {c.stride_t, c.stride_hw, c.stride_hw}},
      {"pad", {0, c.before(), c.after(), c.before(), c.after()}}, {"aligned16", true},
      {"residual", c.residual == Residual::none ? "none" : c.residual == Residual::in_place ? "in-place" : "separate"},
      {"workspace_bytes", bytes}, {"rows", rows.size() * c.filters == c.outputs() ? nlohmann::json("all") : nlohmann::json(rows)},
      {"outputs_checked", rows.size() * c.filters},
      {"rel_l2_vs_fp64", e.relative(e.actual2)}, {"floor", e.relative(e.floor2)},
      {"upstream_floor", e.relative(e.upstream_floor2)}, {"fp32_vs_fp64", e.relative(e.fma2)},
      {"rounded_fp32_vs_fp64", e.relative(e.fma_half2)}, {"rel_l2_vs_rounded_fp32", diff},
      {"max_abs", e.max_abs}, {"worst_row_channel", {e.worst_row, e.worst_channel}},
      {"abs_products_at_worst", e.max_abs_products}, {"status", status},
      {"conv_ms_sorted", times}, {"deterministic_runs", times.size()}, {"accepted", e.accepted() && status == 0}};
  std::printf("%s\n", result.dump().c_str());
}

std::vector<__half> run(const Case& c, const Data& d, bool exhaustive = true) {
  const auto rows = encoder_oracle::positions(c, exhaustive);
  gpu::Stream stream(false, true);
  DeviceBuf<std::byte> weights, prepared;
  const auto w = pack(c, d, c.time - 1, weights, stream);
  const DeviceBuf<__half> x(d.x), skip(d.residual);
  constexpr int guard = 128;
  DeviceBuf<__half> output(c.outputs() + 2 * guard);
  __half* y = output.ptr + guard;
  const auto bytes = conv::workspace_bytes(c.pixels(), w.r * w.s * w.c, w.k, c.side == 1 && c.stride_hw == 1);
  DeviceBuf<std::byte> scratch(bytes);
  gpu::Event start(cudaEventDefault), end(cudaEventDefault);
  gpu::StreamSyncGuard drain(stream);
  auto in = prepare(c, x, prepared, stream);
  in.workspace = conv::bind_workspace(scratch.ptr, bytes, stream);
  const auto* residual = c.residual == Residual::in_place ? y : skip.ptr;
  require(std::uintptr_t(y) % 16 == 0 && std::uintptr_t(in.codes) % 16 == 0 && std::uintptr_t(residual) % 16 == 0,
          c.name + ": alignment");
  std::array<float, 3> times{};
  std::vector<__half> first;
  for (float& ms : times) {
    output.fill_byte(0xff, stream);
    if (residual == y) gpu::copy_d2d(y, skip.ptr, skip.bytes(), stream);
    start.record(stream);
    conv::convolve(base, fp16, in, w, c.stride_t, c.stride_hw, residual, y, stream);
    end.record(stream);
    end.sync();
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
    const auto all = output.download();
    for (int i = 0; i < guard; ++i)
      require(__half_as_ushort(all[i]) == 0xffff && __half_as_ushort(all[all.size() - 1 - i]) == 0xffff,
              c.name + ": output overwritten outside view");
    if (first.empty()) first.assign(all.begin() + guard, all.end() - guard);
    else require(std::memcmp(first.data(), all.data() + guard, first.size() * sizeof(__half)) == 0,
                 c.name + ": non-deterministic output");
  }
  drain.dismiss();
  const auto status = test_gpu::download_vec<unsigned>(in.workspace.status, 1).front();
  const auto error = encoder_oracle::compare(c, d, rows, first);
  for (const auto v : first)
    if (!std::isfinite(__half2float(v))) throw std::runtime_error(c.name + ": non-finite output");
  report(c, in, rows, error, bytes, times, status);
  require(status == 0 && error.accepted(), c.name + ": status or FP64 rounding floor");
  return first;
}

void production() {
  std::ifstream file(check::repo("docs/volta/ref2va/evidence/phase-3b.3-4/shapes.json"));
  const auto manifest = nlohmann::json::parse(file);
  const auto& layers = manifest.at("per_conv");
  require(layers.size() == 34, "expected 34 production layers");
  int index = 0, aliases = 0, shortcuts = 0;
  for (const auto& [name, spec] : layers.items()) {
    const auto [k, c, t, r, s] = spec.at("kctrs").get<std::array<int, 5>>();
    const int m = spec.at("m_per_tile").get<int>();
    int h = 192, w = 256;
    while (h * w > m && h > 12) {
      h /= 2;
      w /= 2;
    }
    const int sh = name.ends_with(".downsample.conv") ? 2 : 1;
    const int st = name == "encoder.down.1.downsample.conv" || name == "encoder.down.2.downsample.conv" ? 2 : 1;
    Residual residual = Residual::none;
    if (name.ends_with(".conv2")) {
      if (layers.contains(name.substr(0, name.size() - 5) + "nin_shortcut")) {
        residual = Residual::separate;
        ++shortcuts;
      } else {
        residual = Residual::in_place;
        ++aliases;
      }
    }
    const Case layer{name, 2, h * sh, w * sh, c, k, t, r, st, sh, residual};
    require(c > 0 && c <= 1024 && k > 0 && k <= 1024 && (t == 1 || t == 3) && (r == 1 || r == 3) && s == r &&
                layer.pixels() == m && spec.at("inner") == (c + 7) / 8 * 8 * r * s &&
                spec.at("single_t_begin") == t - 1, name + ": fixture mismatch");
    run(layer, encoder_oracle::synthetic(layer, 703035 + index), false);
    ++index;
  }
  require(aliases == 9 && shortcuts == 3, "production residual coverage");
}

void temporal() {
  Case c{"rgb", 2, 5, 7, 3, 8, 3, 3, 1, 1};
  auto d = encoder_oracle::synthetic(c, 91);
  // Check retention of every time plane as well as the single-image slice.
  DeviceBuf<std::byte> block;
  for (int begin : {0, 1, 2}) pack(c, d, begin, block, nullptr);
  const conv::Shape shape{2, 1, 5, 7, 3};
  const conv::Pad pad{2, 1, 1, 1, 1};
  const DeviceBuf<__half> x(d.x);
  DeviceBuf<std::byte> prepared(conv::prepared_bytes(fp16, shape, pad, 8));
  prepared.fill_byte(0xff);
  const auto in = conv::prepare(base, fp16, x.ptr, shape, nullptr, nullptr, nullptr, 32, pad, 8, prepared.ptr, nullptr);
  const auto actual = test_gpu::download_vec<__half>(in.codes, 2 * 3 * 7 * 9 * 8);
  for (int b = 0; b < 2; ++b)
    for (int t = 0; t < 3; ++t)
      for (int y = 0; y < 7; ++y)
        for (int x0 = 0; x0 < 9; ++x0)
          for (int ch = 0; ch < 8; ++ch) {
            const int iy = y == 0 ? 1 : y == 6 ? 3 : y - 1, ix = x0 == 0 ? 1 : x0 == 8 ? 5 : x0 - 1;
            const auto expected = t == 2 && ch < 3 ? d.x[((b * 5 + iy) * 7 + ix) * 3 + ch] : __float2half_rn(0.f);
            const auto v = actual[(((b * 3 + t) * 7 + y) * 9 + x0) * 8 + ch];
            require(__half_as_ushort(v) == __half_as_ushort(expected), "causal zero, reflect or RGB channel padding");
          }
  const auto baseline = run(c, d);
  for (std::size_t i = 0; i < d.kctrs.size(); ++i)
    if ((i / 9) % 3 < 2) d.kctrs[i] = __float2half_rn(65504.f);
  c.name = "rgb-change-past";
  const auto earlier = run(c, d);
  require(std::memcmp(earlier.data(), baseline.data(), baseline.size() * sizeof(__half)) == 0, "earlier planes used");
  d.kctrs[18] = __float2half_rn(1.f);
  c.name = "rgb-change-last";
  const auto last = run(c, d);
  require(std::memcmp(last.data(), baseline.data(), baseline.size() * sizeof(__half)) != 0, "last plane ignored");
}

void exact_cases() {
  Case c{"cancellation", 1, 1, 1, 8, 8, 1, 1, 1, 1, Residual::in_place};
  const auto zero = __float2half_rn(0.f);
  Data d{std::vector<__half>(8, zero), std::vector<__half>(64, zero),
         std::vector<__half>(8, zero), std::vector<__half>(8, zero)};
  d.x[0] = d.x[1] = __float2half_rn(65504.f);
  d.kctrs[0] = __float2half_rn(1.f);
  d.kctrs[1] = __float2half_rn(-1.f);
  run(c, d);
  // An early half store would overflow channel 1 and erase channel 3.
  // Adding the residual before the bias would erase channel 2.
  d.kctrs[8] = __float2half_rn(2.f);
  d.kctrs[16] = __float2half_rn(1.f);
  d.bias[1] = d.bias[2] = __float2half_rn(-65504.f);
  d.residual[2] = __float2half_rn(0x1p-12f);
  d.kctrs[24 + 2] = d.x[2] = __float2half_rn(1.f + 0x1p-10f);
  d.bias[3] = __float2half_rn(-1.f - 0x1p-9f);
  d.x[3] = __float2half_rn(0x1p-24f);
  d.kctrs[32 + 3] = __float2half_rn(1.f);
  c.name = "wide";
  run(c, d);
  d.x[4] = d.kctrs[40 + 4] = d.kctrs[48 + 2] = __float2half_rn(1.f);
  d.bias[5] = d.bias[6] = __float2half_rn(0x1p-11f);
  c.name = "ties";
  const auto out = run(c, d);
  require(__half2float(out[5]) == 1.f && __half2float(out[6]) == 1.f + 0x1p-9f, "half ties must round to even");
}

void invalid_bindings(conv::Input in, conv::Weight w, __half* y, cudaStream_t stream) {
  auto reject = [&](const char* label, conv::Input x, conv::Weight weight, __half* out,
                    const __half* residual = nullptr, Path path = base, Format format = fp16, int stride = 1) {
    const auto error = check::error_of([&] { conv::convolve(path, format, x, weight, 1, stride, residual, out, stream); });
    require(!error.empty(), std::string("accepted ") + label);
  };
  reject("fast path", in, w, y, nullptr, Path::fast);
  reject("unknown path", in, w, y, nullptr, static_cast<Path>(255));
  for (auto fmt : {Format::int8, Format::int8_rot, static_cast<Format>(255)})
    reject("unsupported format", in, w, y, nullptr, base, fmt);
  for (int stride : {-1, 0}) reject("invalid stride", in, w, y, nullptr, base, fp16, stride);
  reject("null output", in, w, nullptr);
  reject("misaligned output", in, w, y + 1);
  reject("misaligned residual", in, w, y, y + 1);
  reject("partial residual alias", in, w, y, y + 8);
  reject("weight/output alias", in, w, static_cast<__half*>(w.codes));
  reject("workspace/output alias", in, w, static_cast<__half*>(in.workspace.data));
  auto x = in;
  x.codes = y;
  reject("activation/output alias", x, w, y);
  x.codes = nullptr;
  reject("missing activation", x, w, y);
  x.codes = static_cast<const __half*>(in.codes) + 1;
  reject("misaligned activation", x, w, y);
  x = in;
  x.shape.d = 2;
  reject("video", x, w, y);
  x.shape = {1, 1, 1, 3, 16};
  reject("channel mismatch", x, w, y);
  for (int size : {-1, 0, std::numeric_limits<int>::max()}) {
    x.shape = {1, 1, size, 3, 8};
    reject("invalid height", x, w, y);
  }
  x = in;
  x.workspace = {};
  reject("missing workspace", x, w, y);
  x = in;
  --x.workspace.bytes;
  reject("short workspace", x, w, y);
  x = in;
  x.workspace.status = nullptr;
  reject("missing status", x, w, y);
  x = in;
  ++x.workspace.device;
  reject("wrong device", x, w, y);
  x = in;
  x.workspace.stream = nullptr;
  reject("wrong stream", x, w, y);
  require(!check::error_of([&] {
    conv::bind_workspace(static_cast<std::byte*>(in.workspace.data) + 1, in.workspace.bytes - 1, stream);
  }).empty(), "misaligned workspace");
  require(!check::error_of([&] {
    conv::prepare_weight(fp16, static_cast<const __half*>(in.codes), nullptr, 8, 8, 1, 1, 1, 1, w, stream);
  }).empty(), "out-of-range t_begin");
  std::puts("invalid shapes, bindings, partial aliases and unsupported modes rejected");
}

void faults() {
  gpu::Stream stream(false, true);
  DeviceBuf<__half> x(24), codes(64), residual(24), y(32);
  DeviceBuf<float> bias(8);
  const auto bytes = conv::workspace_bytes(3, 8, 8, true);
  DeviceBuf<std::byte> scratch(bytes);
  gpu::StreamSyncGuard drain(stream);
  const conv::Weight w{codes.ptr, nullptr, bias.ptr, 8, 1, 1, 1, 8};
  conv::Input in{x.ptr, nullptr, {1, 1, 1, 3, 8}, conv::bind_workspace(scratch.ptr, bytes, stream)};
  invalid_bindings(in, w, y.ptr, stream);

  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  auto probe = [&](const char* name, float a, float weight, float b, float r, bool fatal) {
    x.zero();
    codes.zero();
    bias.zero();
    residual.zero();
    const __half av = __float2half_rn(a), wv = __float2half_rn(weight), rv = __float2half_rn(r);
    x.upload(&av, 1);
    codes.upload(&wv, 1);
    bias.upload(&b, 1);
    residual.upload(&rv, 1);
    in.workspace = conv::bind_workspace(scratch.ptr, bytes, stream);
    conv::convolve(base, fp16, in, w, 1, 1, residual.ptr, y.ptr, stream);
    const auto status = test_gpu::download_vec<unsigned>(in.workspace.status, 1, stream).front();
    std::printf("numeric probe %s status=%u\n", name, status);
    require((status != 0) == fatal, std::string(name) + ": unexpected numeric status");
    if (!fatal) require(__half2float(y.download(1, stream)[0]) == 10.f, "valid retry after numerical failure");
  };
  probe("NaN input", nan, 1, 0, 0, true);
  probe("Inf weight", 1, inf, 0, 0, true);
  probe("NaN bias", 1, 1, nan, 0, true);
  probe("-Inf residual", 1, 1, 0, -inf, true);
  probe("half overflow", 65504, 2, 0, 0, true);
  probe("retry", 2, 3, 1, 3, false);
  drain.dismiss();
}

}

int main(int argc, char** argv) {
  return test_gpu::run("volta_encoder_conv", [&] {
    require(argc == 1 || (argc == 2 && std::string_view(argv[1]) == "small"), "expected [small]");
    temporal();
    exact_cases();
    const Case down{"down", 2, 9, 11, 8, 16, 3, 3, 2, 2, Residual::separate, false};
    const Case tail{"tail", 2, 25, 41, 8, 8, 3, 3, 1, 1, Residual::in_place};
    const Case direct{"direct", 2, 3, 11, 8, 24, 1, 1, 1, 1, Residual::none, false};
    run(down, encoder_oracle::synthetic(down, 92));
    run(tail, encoder_oracle::synthetic(tail, 93));
    run(direct, encoder_oracle::synthetic(direct, 94));
    faults();
    if (argc == 1) production();
  });
}
