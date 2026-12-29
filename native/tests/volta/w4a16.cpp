#include "check.h"
#include "int8_oracle.h"
#include "kernels/linear/compat/w4.h"
#include "models/h3/dense.h"

#include <cmath>
#include <limits>

using namespace tela;
namespace dense = model::dense;
namespace w4 = linear::compat::w4;
namespace a16 = linear::compat::a16;
using Policy = kernels::numeric::Policy;

namespace {

using BF = __nv_bfloat16;

struct Packed {
  oracle::Buffer<std::uint8_t> codes;
  oracle::Buffer<__half> scale;
  oracle::Buffer<std::uint8_t> local;
  oracle::Buffer<float> global;
  oracle::Buffer<BF> smooth, down, up;
  linear::Weight weight;

  explicit Packed(int n, int k = 256, bool i16e = false)
      : codes(std::vector<std::uint8_t>(n * k / 2, 0x11)),
        scale(std::vector<__half>(n * k / 256, __float2half(1.f / 4096))),
        local(std::vector<std::uint8_t>(n * k / 16, 56)),
        global(std::vector<float>{1.f / 4096}),
        smooth(std::vector<BF>(k, __float2bfloat16(1.f))),
        down(std::vector<BF>(32 * k, __float2bfloat16(0.f))),
        up(std::vector<BF>(32 * n, __float2bfloat16(1.f / 32))),
        weight{.codes = codes.pointer, .rows = n, .cols = k, .w_scale = scale.pointer, .lora_up = up.pointer,
               .lora_down = down.pointer, .smooth_scale = smooth.pointer, .rank = 32, .group_size = 256,
               .hadamard = w4::walsh, .scale_stride = k / 256} {
    const auto value = __float2bfloat16(.125f);
    CUDA_CHECK(cudaMemcpy(down.pointer + 1, &value, sizeof(value), cudaMemcpyHostToDevice));
    if (i16e) {
      weight.w_scale = nullptr;
      weight.scale = global.pointer;
      weight.block_scale = local.pointer;
      weight.group_size = w4::i16e_group;
      weight.scale_stride = k / weight.group_size;
    }
  }
};

void projection(bool oom, bool i16e) {
  constexpr int m = 17, k = 512, n = 31;
  Packed packed(n, k, i16e);
  auto& w = packed.weight;
  nn::f32::Linear layer{w, linear::Format::int4, 7};
  std::vector<float> input(m * k, 0.f);
  input[0] = 1.f;
  input[1] = 2.f;
  oracle::Buffer<float> x(input), y(m * n);
  oracle::Buffer<unsigned> flags(4);
  auto stream = gpu::Stream::create(false, true);
  nn::f32::Execution e{{3, 7, 0, stream}, Policy::normal, flags.pointer, flags.pointer + 1,
                       flags.pointer + 2, flags.pointer + 3};
  auto measure = nn::Ctx::measure();
  const auto call = [&](nn::Ctx& c) {
    layer.forward(c, nn::Tensor<const float>{x.pointer, m, k}, {y.pointer, m, n}, e);
  };
  call(measure);
  Arena arena;
  arena.resize(measure.total_bytes());
  auto c = nn::Ctx::over(arena.at(0), measure.total_bytes(), stream);
  const auto run = [&] {
    CUDA_CHECK(cudaMemsetAsync(flags.pointer, 0, 4 * sizeof(unsigned), stream));
    CUDA_CHECK(cudaMemcpyAsync(x.pointer, input.data(), x.count * sizeof(float), cudaMemcpyHostToDevice, stream));
    call(c);
    gpu::sync_download(stream);
    return flags.download();
  };
  check::require(!run()[0] && y.download()[0] == 3.f / 256 && c.total_bytes() == measure.total_bytes(),
                 "packed main + smooth residual and exact workspace");
  const auto golden = y.download();
  if (i16e) {
    oracle::Buffer<BF> bias(std::vector<BF>(n, __float2bfloat16(.5f)));
    layer.weight.bias = bias.pointer;
    check::require(!run()[0] && y.download()[0] == .5f + 3.f / 256, "global scales only the main product");
    layer.weight = w;
    for (auto bad : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
      CUDA_CHECK(cudaMemcpy(w.scale, &bad, sizeof(float), cudaMemcpyHostToDevice));
      check::require(run()[0] & a16::invalid_scale, "invalid global");
    }
    const float g = 1.f / 4096;
    CUDA_CHECK(cudaMemcpy(w.scale, &g, sizeof(float), cudaMemcpyHostToDevice));
    for (int bad : {0, 127, 128, 255}) {
      CUDA_CHECK(cudaMemset(packed.local.pointer, bad, 1));
      check::require(run()[0] & a16::invalid_scale, "invalid scale/code");
    }
    CUDA_CHECK(cudaMemset(packed.local.pointer, 56, 1));
    layer.weight.w_scale = packed.scale.pointer;
    check::require(!check::error_of([&] { call(c); }).empty(), "mixed scale formats");
    layer.weight = w;
    layer.weight.block_scale = packed.codes.pointer;
    check::require(!check::error_of([&] { call(c); }).empty(), "local/code overlap");
    layer.weight = w;
    input[0] = std::numeric_limits<float>::quiet_NaN();
    check::require(run()[0] & a16::nonfinite, "I16E NaN");
    input[0] = 1.f;
    check::require(!run()[0] && y.download() == golden, "I16E recovery");
  }
  if (oom) {
    Arena impossible;
    std::size_t available = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    check::require(!impossible.try_resize(total + 256) && !impossible.capacity(), "device OOM leaves no allocation");
    check::require(!run()[0] && y.download() == golden, "same binding after device OOM");
  }
  e.fatal = e.operation;
  check::require(!check::error_of([&] { call(c); }).empty(), "operation cannot erase sticky status");
  e.fatal = flags.pointer;
  auto small = nn::Ctx::over(arena.at(0), measure.total_bytes() - 1, stream);
  check::require(!check::error_of([&] { call(small); }).empty(), "bounded projection");
  for (int i = 0; i < 6; ++i) {
    layer.weight = w;
    if (i == 0) layer.weight.rank = 16;
    if (i == 1) layer.weight.group_size = 128;
    if (i == 2) layer.weight.scale = y.pointer;
    if (i == 3) layer.weight.lora_up = w.lora_down;
    if (i == 4) layer.weight.codes = x.pointer;
    if (i == 5) layer.weight.scale_stride = n;
    check::require(!check::error_of([&] { call(c); }).empty(), "malformed or overlapping packed views");
  }
  layer.weight = w;
  for (auto policy : {Policy::normal, Policy::diagnostic, Policy::strict}) {
    e.policy = policy;
    input[256] = 0x1p-60f;
    const auto approximate = run();
    check::require(approximate[0] == (policy == Policy::strict ? unsigned(a16::range_loss) : 0u) &&
                   approximate[1] == (policy == Policy::diagnostic ? unsigned(a16::range_loss) : 0u),
                   "half range loss policy across chunks");
    input[256] = 0x1p-140f;
    check::require(run()[0] & a16::range_loss, "low-rank product floor is fatal for every policy");
    input[256] = std::numeric_limits<float>::infinity();
    check::require(run()[0] & a16::nonfinite, "first chunk poison");
    input[256] = 0;
    check::require(run() == std::vector<unsigned>(4) && y.download() == golden, "same-binding recovery");
  }
  CUDA_CHECK(cudaMemset(packed.codes.pointer, 0, n * k / 2));
  std::vector<BF> up(n * 32, __float2bfloat16(0x1p80f));
  CUDA_CHECK(cudaMemcpy(packed.up.pointer, up.data(), up.size() * sizeof(BF), cudaMemcpyHostToDevice));
  input[1] = 0;
  for (auto policy : {Policy::normal, Policy::diagnostic, Policy::strict}) {
    e.policy = policy;
    for (int shift : {20, 27, 35, 100}) {
      const BF small = __float2bfloat16(std::ldexp(1.f, -shift));
      CUDA_CHECK(cudaMemcpy(packed.down.pointer + 2, &small, sizeof(BF), cudaMemcpyHostToDevice));
      for (int power : {-116, -124, -130}) {
        input[2] = std::ldexp(1.f, power);
        const auto result = run();
        if (shift == 100) {
          check::require(result[0] & a16::range_loss, "unrepresentable rank product stays fatal");
        } else {
          check::require(result == std::vector<unsigned>(4) && y.download()[0] == std::ldexp(1.f, power - shift + 80),
                         "preserve the small term through both low-rank products");
        }
      }
    }
  }
}

void block(bool i16e) {
  constexpr int m = 17;
  const dense::Shape shape{.rows = m, .hidden = 256, .heads = 2, .ffn = 256, .chunk_rows = 7,
                           .path = linear::Path::w4a16};
  auto stream = gpu::Stream::create(true, true);
  Packed qkv(768, 256, i16e), out(256, 256, i16e), fc1(512, 256, i16e), fc2(256, 256, i16e);
  std::vector<float> h(m * 256), table(6 * 256);
  for (std::size_t i = 0; i < h.size(); ++i) h[i] = float(int(i % 31) - 15) / 16;
  for (int i = 0; i < 256; ++i) table[512 + i] = table[1280 + i] = .25f;
  const std::vector<BF> unit(256, __float2bfloat16(1.f)), qk(128, __float2bfloat16(1.f));
  oracle::Buffer<BF> norm(unit), qnorm(qk);
  oracle::Buffer<float> state(h), ada(table);
  model::Block w;
  w.qkv = qkv.weight; w.out = out.weight; w.fc1 = fc1.weight; w.fc2 = fc2.weight;
  w.norm1 = w.norm2 = norm.pointer;
  w.q_norm = w.k_norm = qnorm.pointer;
  const dense::Input input{state.pointer, ada.pointer, {nullptr, nullptr, 0, 1, 1536}, nullptr, 7, 2, 3};
  const gpu::BlockPolicy backend{.storage = linear::Format::int4, .path = shape.path};
  dense::Block b(shape, w, backend, Policy::normal, input, 0, stream);
  const auto restore = [&] {
    CUDA_CHECK(cudaMemcpyAsync(state.pointer, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  };
  b.run(7, 2, 3);
  check::require(b.finish().ok(), "packed block eager");
  const auto eager = state.download();
  check::require(eager != h, "packed block changes hidden state");
  for (auto expected : {model::GraphReplay::captured, model::GraphReplay::hit}) {
    restore(); b.reset();
    check::require(b.run(7, 2, 3, true) == expected && b.finish().ok() && state.download() == eager,
                   "packed block graph matches eager");
  }
  check::require(!check::error_of([&] { b.run(7, 3, 3, true); }).empty() &&
                 !check::error_of([&] { b.run(7, 2, 4); }).empty(), "stale graph and workspace");
  if (i16e) CUDA_CHECK(cudaMemsetAsync(qkv.global.pointer, 0, sizeof(float), stream));
  else CUDA_CHECK(cudaMemsetAsync(qkv.scale.pointer, 0, sizeof(__half), stream));
  restore(); b.reset(); b.run(7, 2, 3, true);
  check::require(b.finish().linear & a16::invalid_scale, "poisoned scale survives later projections");
  const auto one = __float2half(1.f / 4096);
  const float g = 1.f / 4096;
  if (i16e) CUDA_CHECK(cudaMemcpyAsync(qkv.global.pointer, &g, sizeof(g), cudaMemcpyHostToDevice, stream));
  else CUDA_CHECK(cudaMemcpyAsync(qkv.scale.pointer, &one, sizeof(one), cudaMemcpyHostToDevice, stream));
  restore(); b.run(7, 2, 3);
  check::require(!b.finish().ok(), "sticky status until explicit reset");
  restore(); b.reset(); b.run(7, 2, 3, true);
  check::require(b.finish().ok() && state.download() == eager, "same graph binding recovery");
}

}

int main(int argc, char** argv) {
  return check::run("volta_w4a16", [&] {
    for (bool i16e : {false, true}) {
      projection(argc == 1, i16e);
      if (argc != 2 || std::string_view(argv[1]) != "--linear") block(i16e);
    }
  });
}
