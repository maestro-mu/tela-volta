#include "check.h"
#include "core/ring.h"
#include "int8_oracle.h"
#include "models/h3/dense.h"
#include "models/h3/dit.h"
#include "nn/f32/norm.h"
#include "volta/integration_oracle.h"

#include <bit>
#include <limits>
#include <string_view>

using namespace tela;
namespace dense = model::dense;

namespace {

__nv_bfloat16 bf(float x) { return std::bit_cast<__nv_bfloat16>(std::uint16_t(std::bit_cast<unsigned>(x) >> 16)); }

std::vector<__nv_bfloat16> matrix(int n, int k) {
  std::vector<__nv_bfloat16> out(std::size_t(n) * k);
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf(float(int((i * 17 + i / k) % 31) - 15) / 1024);
  return out;
}

void primitives() {
  constexpr int rows = 17, cols = 256, stride = 6 * cols;
  std::vector<float> x(rows * cols), table(2 * stride), y(rows * cols, .25f);
  std::vector<std::int32_t> mods(rows);
  std::vector<__nv_bfloat16> weights(cols, bf(1));
  for (int r = 0; r < rows; ++r) {
    mods[r] = r % 2;
    for (int c = 0; c < cols; ++c) x[r * cols + c] = float((r * 7 + c) % 19 - 9) / 16;
  }
  for (int m = 0; m < 2; ++m) for (int c = 0; c < cols; ++c) {
    table[m * stride + c] = float(m + 1) / 16;
    table[m * stride + cols + c] = float(m) / 8;
    table[m * stride + 2 * cols + c] = float(m + 1) / 4;
  }
  oracle::Buffer<float> dx(x), dt(table), dy(y), out(x.size());
  oracle::Buffer<std::int32_t> dm(mods);
  oracle::Buffer<__nv_bfloat16> dw(weights);
  oracle::Buffer<unsigned> status(std::vector<unsigned>{0});
  Arena arena; arena.resize(256);
  auto c = nn::Ctx::over(arena.at(0), 256, nullptr);
  const norm::f32::Rows map{nullptr, dm.pointer, 0, 2, stride};
  nn::f32::AdaNorm n{dw.pointer, dt.pointer, dt.pointer + cols, map, 1e-5f};
  n.forward(c, {dx.pointer, rows, cols}, {out.pointer, rows, cols}, 0, status.pointer);
  auto got = out.download();
  for (int r = 0; r < rows; ++r) {
    double sum = 0;
    for (int j = 0; j < cols; ++j) sum += double(x[r * cols + j]) * x[r * cols + j];
    for (int j = 0; j < cols; ++j) {
      const double want = x[r * cols + j] / std::sqrt(sum / cols + 1e-5f) * (1 + float(mods[r]) / 8) + float(mods[r] + 1) / 16;
      check::require(std::abs(got[r * cols + j] - want) < 1e-6, "FP64 row_mod AdaNorm oracle");
    }
  }
  nn::f32::Gate{dt.pointer + 2 * cols, map}.add_to(c, {out.pointer, rows, cols}, {dy.pointer, rows, cols}, 0, status.pointer);
  const auto gated = out.download();
  for (int r = 0; r < rows; ++r) for (int j = 0; j < cols; ++j)
    check::require(gated[r * cols + j] == std::fma(.25f, float(mods[r] + 1) / 4, got[r * cols + j]), "row_mod gate order");
  check::require(status.download()[0] == 0, "primitive status clean");
  mods[0] = 2;
  CUDA_CHECK(cudaMemcpy(dm.pointer, mods.data(), mods.size() * sizeof(int), cudaMemcpyHostToDevice));
  n.forward(c, {dx.pointer, rows, cols}, {out.pointer, rows, cols}, 0, status.pointer);
  check::require(status.download()[0] & 1, "invalid row_mod detected without OOB");
}

void blocks(int rows, bool reference=false) {
  const dense::Shape shape{rows, 256, 2, 256, 7, 1024 * 1024};
  gpu::Stream stream = gpu::Stream::create(true, true);
  oracle::Buffer<__nv_bfloat16> qkv(matrix(768, 256)), out(matrix(256, 256));
  oracle::Buffer<__nv_bfloat16> fc1(matrix(512, 256)), fc2(matrix(256, 256));
  oracle::Buffer<__nv_bfloat16> norm(std::vector<__nv_bfloat16>(256, bf(1)));
  std::vector<__nv_bfloat16> qk_weight(128), rope(std::size_t(rows) * 192);
  for (int j = 0; j < 128; ++j) qk_weight[j] = bf(1.f + float(j % 5) / 8);
  for (int r = 0; r < rows; ++r) for (int pair = 0; pair < 48; ++pair) {
    const auto at = (std::size_t(r) * 48 + pair) * 4;
    const float angle = float((r + pair) % 13) / 16;
    rope[at] = rope[at + 3] = bf(std::cos(angle));
    rope[at + 1] = bf(-std::sin(angle)); rope[at + 2] = bf(std::sin(angle));
  }
  oracle::Buffer<__nv_bfloat16> qk_norm(qk_weight), rotations(rope);
  model::Request request;
  request.video_t=1; request.video_h=2; request.video_w=2*(rows-5); request.audio_t=1;
  request.shift_video=model::shift_video; request.shift_audio=model::shift_audio; request.visual_aug=0.999f;
  const std::vector<layout::Segment> segments{{0,1,layout::Kind::text},{1,3,layout::Kind::ref_img,1,1,2},
      {3,5,layout::Kind::audio},{5,rows,layout::Kind::video,1,1,rows-5}};
  request.layout=layout::regroup(segments,std::vector<double>(std::size_t(rows)*3),std::vector<std::uint8_t>{0});
  const auto mod=model::assign_modulation(request,0.5f);
  const int mod_count=reference ? int(mod.timesteps.size())*model::modalities : 2;
  std::vector<float> hidden(std::size_t(rows) * 256), table(mod_count * 6 * 256, 0);
  auto mods=mod.row_mod;
  if (!reference) for (int i=0;i<rows;++i) mods[i]=i%2;
  for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = float(int(i * 13 % 127) - 63) / 64;
  for (int m = 0; m < mod_count; ++m) for (int i = 0; i < 256; ++i) {
    table[m * 1536 + 2 * 256 + i] = float(m + 1) / 4;
    table[m * 1536 + 5 * 256 + i] = .25f;
  }
  oracle::Buffer<float> h(hidden), modulation(table);
  oracle::Buffer<std::int32_t> row_mod(mods);
  model::Block weights;
  weights.qkv = {qkv.pointer, nullptr, nullptr, 768, 256};
  weights.out = {out.pointer, nullptr, nullptr, 256, 256};
  weights.fc1 = {fc1.pointer, nullptr, nullptr, 512, 256};
  weights.fc2 = {fc2.pointer, nullptr, nullptr, 256, 256};
  weights.norm1 = weights.norm2 = norm.pointer;
  weights.q_norm = weights.k_norm = qk_norm.pointer;
  const gpu::BlockPolicy policy{gpu::BlockBackend::a16_fp32, linear::Format::bf16};
  const dense::Input input{h.pointer, modulation.pointer, {nullptr, row_mod.pointer, 0, mod_count, 1536}, rotations.pointer, 1, 2, 3};
  std::vector<double> expected_attention;
  const auto expected = block_oracle::run(std::vector<double>(hidden.begin(), hidden.end()), table, mods,
      {matrix(768, 256), matrix(256, 256), matrix(512, 256), matrix(256, 256)},
      std::vector<__nv_bfloat16>(256, bf(1)), qk_weight, rope, &expected_attention);
  oracle::Buffer<float> attention_output(hidden.size());
  for (auto numeric : {kernels::numeric::Policy::normal, kernels::numeric::Policy::strict, kernels::numeric::Policy::diagnostic}) {
    dense::Block block(shape, weights, policy, numeric, input, 0, stream);
    const auto restore = [&] { CUDA_CHECK(cudaMemcpyAsync(h.pointer, hidden.data(), hidden.size() * 4, cudaMemcpyHostToDevice, stream)); };
    dense::Trace trace;
    trace.values[2] = {attention_output.pointer, attention_output.count * sizeof(float)};
    restore(); block.reset(); block.run(1, 2, 3, false, trace);
    check::require(block.finish().ok(), "eager integrated block clean");
    const auto eager = h.download();
    block_oracle::compare(eager, expected);
    block_oracle::compare(attention_output.download(), expected_attention, .004);
    check::require(eager != hidden, "nonzero attention/MLP gates execute");
    if (reference && numeric == kernels::numeric::Policy::normal) {
      const auto original=hidden;
      const int first=request.layout.engine_row[1];
      for (int row=first;row<first+2;++row)
        for (int c=0;c<256;++c) hidden[std::size_t(row)*256+c]*=-2.f;
      restore(); block.reset(); block.run(1,2,3,false,trace);
      check::require(block.finish().ok(),"reference perturbation completes with clean status");
      const auto changed=h.download();
      const auto expected_changed=block_oracle::run(std::vector<double>(hidden.begin(),hidden.end()),table,mods,
          {matrix(768,256),matrix(256,256),matrix(512,256),matrix(256,256)},
          std::vector<__nv_bfloat16>(256,bf(1)),qk_weight,rope);
      block_oracle::compare(changed,expected_changed);
      const int generated=layout::output_segment(request.layout,layout::Kind::video).begin;
      check::require(!std::equal(changed.begin()+std::size_t(generated)*256,
          changed.begin()+std::size_t(generated+rows-5)*256,eager.begin()+std::size_t(generated)*256),
          "reference rows affect generated rows through Dense Attention");
      check::require(!std::equal(changed.begin()+std::size_t(first)*256,changed.begin()+std::size_t(first+2)*256,
                                hidden.begin()+std::size_t(first)*256),
                     "reference hidden states evolve inside the transformer block");
      hidden=original;
      restore(); block.reset();
    }
    auto bad_trace = trace;
    bad_trace.values[0] = {h.pointer, hidden.size() * sizeof(float)};
    check::require(!check::error_of([&] { block.run(1, 2, 3, false, bad_trace); }).empty(), "trace cannot alias residual input");
    bad_trace = trace; --bad_trace.values[2].bytes;
    check::require(!check::error_of([&] { block.run(1, 2, 3, false, bad_trace); }).empty(), "undersized trace output rejected before launch");
    bad_trace = trace; bad_trace.values[0] = trace.values[2];
    check::require(!check::error_of([&] { block.run(1, 2, 3, false, bad_trace); }).empty(), "trace output spans cannot overlap");
    for (int replay = 0; replay < 3; ++replay) {
      restore(); block.reset();
      const auto result = block.run(1, 2, 3, true);
      check::require(result == (replay ? model::GraphReplay::hit : model::GraphReplay::captured), "capture/replay lifecycle");
      check::require(block.finish().ok() && h.download() == eager, "eager/capture/replay bit exact");
    }
    check::require(!check::error_of([&] { block.run(1, 3, 3, true); }).empty(), "stale same-address source version rejected");
    check::require(!check::error_of([&] { block.run(9, 2, 3, true); }).empty(), "stale source identity rejected");
    check::require(!check::error_of([&] { block.run(1, 2, 4); }).empty(), "stale allocation generation rejected");
    hidden[0] = std::numeric_limits<float>::infinity();
    restore(); block.reset(); block.run(1, 2, 3, true);
    const auto poisoned = block.finish();
    check::require(!poisoned.ok(), "poison graph failure propagates");
    hidden[0] = -.984375f;
    restore(); block.run(1, 2, 3);
    const auto retained = block.finish();
    check::require(!retained.ok() && (retained.linear & poisoned.linear) == poisoned.linear &&
                   (retained.attention & poisoned.attention) == poisoned.attention &&
                   (retained.epilogue & poisoned.epilogue) == poisoned.epilogue,
                   "later successful block cannot erase any earlier fatal status channel");
    restore(); block.reset(); block.run(1, 2, 3, true);
    check::require(block.finish().ok(), "graph reset recovers clean replay");
    restore(); block.reset(); block.run(1, 2, 3); block.run(1, 2, 3);
    const auto sequence = block.finish();
    const auto sequence_output = h.download();
    if (numeric != kernels::numeric::Policy::strict) check::require(sequence.ok(), "short continuous block sequence");
    restore(); block.reset(); block.run(1, 2, 3, true); block.run(1, 2, 3, true);
    check::require(block.finish() == sequence, "strict/normal sequence graph preserves all failure flags");
    const auto replay_output = h.download();
    check::require(std::memcmp(sequence_output.data(), replay_output.data(), replay_output.size() * sizeof(float)) == 0,
                   "two-block sequence eager/replay bit exact including strict poison");
  }
  {
    auto memory = std::make_shared<dense::Workspace>(shape, kernels::numeric::Policy::normal, 0, stream);
    auto second_values = matrix(256, 256);
    for (auto& value : second_values) value = __float2bfloat16_rn(-2.f * __bfloat162float(value));
    oracle::Buffer<__nv_bfloat16> second_out(second_values);
    auto second_weights = weights; second_weights.out.codes = second_out.pointer;
    dense::Block first(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream, memory);
    dense::Block second(shape, second_weights, policy, kernels::numeric::Policy::normal, input, 0, stream, memory);
    const auto restore = [&] { CUDA_CHECK(cudaMemcpyAsync(h.pointer, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice, stream)); };
    restore(); memory->reset(); first.run(1, 2, 3); second.run(1, 2, 3);
    check::require(memory->finish().ok(), "shared arena distinct sequential blocks clean");
    const auto shared_result = h.download();
    restore(); memory->reset(); second.run(1, 2, 3); first.run(1, 2, 3);
    check::require(memory->finish().ok() && h.download() != shared_result, "distinct block order affects production output");
    {
      dense::Block own_first(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream);
      dense::Block own_second(shape, second_weights, policy, kernels::numeric::Policy::normal, input, 0, stream);
      restore(); own_first.run(1, 2, 3); own_second.run(1, 2, 3);
      check::require(own_second.finish().ok() && h.download() == shared_result, "shared scratch matches independent owners bit exactly");
    }
    restore(); memory->reset(); first.run(1, 2, 3, true); second.run(1, 2, 3, true);
    check::require(memory->finish().ok() && h.download() == shared_result, "shared scratch graph preserves two distinct block bindings");
    hidden[0] = std::numeric_limits<float>::infinity();
    restore(); memory->reset(); first.run(1, 2, 3);
    hidden[0] = -.984375f; restore(); second.run(1, 2, 3);
    dense::Block after_fault(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream, memory);
    check::require(!memory->finish().ok(), "constructing a descriptor cannot reset earlier fatal");
    check::require(!memory->finish().ok(), "second descriptor cannot reset first descriptor fatal");
    restore(); memory->reset(); first.run(1, 2, 3); second.run(1, 2, 3);
    check::require(memory->finish().ok() && h.download() == shared_result, "shared owner reset recovers original sequence");
    auto alias = input;
    auto context = memory->context(); alias.hidden = static_cast<float*>(static_cast<void*>(context.scratch.base));
    check::require(!check::error_of([&] { dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, alias, 0, stream, memory); }).empty(),
                   "shared scratch cannot alias live residual");
    oracle::Buffer<int> exponent_trace(9 * shape.heads);
    dense::Trace traced; traced.scales = {exponent_trace.pointer, std::size_t(9 * shape.heads)};
    restore(); memory->reset(); first.run(1, 2, 3, false, traced);
    check::require(memory->finish().ok(), "bounded scale trace preserves status");
    const auto exponents = exponent_trace.download();
    for (int head = 0; head < shape.heads; ++head) {
      check::require(exponents[head] == 0 && exponents[shape.heads + head] == 0, "known unscaled Q/K head flags");
      for (int sample = 0; sample < 6; ++sample)
        check::require(exponents[(3 + sample) * shape.heads + head] == 0, "actual first/middle/last row exponent trace");
    }
    dense::Trace corrupt_trace;
    corrupt_trace.scales = {reinterpret_cast<int*>(memory->status()), 6};
    check::require(!check::error_of([&] { first.run(1, 2, 3, false, corrupt_trace); }).empty(),
                   "scale trace cannot overwrite sticky shared status");
    corrupt_trace.scales = {reinterpret_cast<int*>(context.scratch.base + context.scratch.limit - 6 * sizeof(int)), 6};
    check::require(!check::error_of([&] { first.run(1, 2, 3, false, corrupt_trace); }).empty(),
                   "scale trace cannot alias any reused Linear scratch span");
    gpu::Stream wrong_stream = gpu::Stream::create(true, true);
    check::require(!check::error_of([&] { dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, wrong_stream, memory); }).empty(),
                   "workspace lease rejects different stream");
    check::require(!check::error_of([&] { dense::Block b(shape, weights, policy, kernels::numeric::Policy::strict, input, 0, stream, memory); }).empty(),
                   "workspace lease rejects different numerical policy");
    auto larger = shape; larger.rows = 10000;
    check::require(!check::error_of([&] { dense::Block b(larger, weights, policy, kernels::numeric::Policy::normal, input, 0, stream, memory); }).empty(),
                   "workspace lease rejects capacity overflow before reading bindings");
  }
  check::require(!check::error_of([&] { dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream, 1); }).empty(),
                 "budget cap rejects before execution");
  const auto reject = [&] {
    check::require(!check::error_of([&] { dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream); }).empty(),
                   "unsupported metadata or aliased mandatory norm rejected before execution");
  };
  weights.fc1.rank = 1; reject(); weights.fc1.rank = 0;
  weights.fc1.lora_up = norm.pointer; reject(); weights.fc1.lora_up = nullptr;
  weights.fc1.hadamard = 256; reject(); weights.fc1.hadamard = 0;
  weights.q_norm = nullptr; reject(); weights.q_norm = qk_norm.pointer;
  weights.k_norm = reinterpret_cast<__nv_bfloat16*>(h.pointer); reject(); weights.k_norm = qk_norm.pointer;
  auto aliased = input; aliased.modulation = h.pointer;
  check::require(!check::error_of([&] { dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, aliased, 0, stream); }).empty(),
                 "modulation/hidden alias rejected before allocation");
  auto wrong = policy; wrong.backend = static_cast<gpu::BlockBackend>(1);
  check::require(!check::error_of([&] { dense::Block b(shape, weights, wrong, kernels::numeric::Policy::normal, input, 0, stream); }).empty(),
                 "wrong backend rejected before allocation");
  const auto valid = [&] {
    CUDA_CHECK(cudaMemcpyAsync(h.pointer, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream);
    b.run(1, 2, 3); b.run(1, 2, 3, true);
    check::require(b.finish().ok(), "integrated retry succeeds after constructor/cancellation failure");
  };
  valid();
  gpu::sync_setup(stream);
  std::size_t before = 0, after = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&before, &total));
  {
    std::vector<Arena> fragments(12);
    for (std::size_t i = 0; i < fragments.size(); ++i) fragments[i].resize((i + 1) * 65536);
    for (std::size_t i = 0; i < fragments.size(); i += 2) fragments[i].release();
    for (int repeat = 0; repeat < 2; ++repeat) {
      check::require(!check::error_of([&] {
        dense::Block b(shape, weights, policy, static_cast<kernels::numeric::Policy>(127), input, 0, stream);
      }).empty(), "post-allocation invalid-policy constructor unwind");
      valid();
      bool caught = false;
      try {
        dense::Block b(shape, weights, policy, kernels::numeric::Policy::normal, input, 0, stream);
        b.run(1, 2, 3);
        throw std::bad_alloc();
      } catch (const std::bad_alloc&) { caught = true; }
      check::require(caught, "allocation-boundary exception injected after queued integrated work");
      valid();
    }
  }
  gpu::sync_setup(stream);
  CUDA_CHECK(cudaMemGetInfo(&after, &total));
  check::require(before == after, "zero integrated arena/graph leak after fragmentation, failures and retries");
}

void ring_lifetime() {
  constexpr int count = 9, bytes = 4096;
  Pinned host(count * bytes);
  for (int p = 0; p < count; ++p) std::memset(host.data() + p * bytes, p + 1, bytes);
  const auto pieces = Pieces::uniform(host.data(), bytes, count);
  gpu::Stream stream = gpu::Stream::create(true, true);
  Arena slots, output, consumer; slots.resize(2 * bytes); output.resize(count * bytes); consumer.resize(64 * 1024 * 1024);
  {
    Ring ring(pieces, 2, slots.at(0), stream);
    ring.prefetch();
    for (int p = 0; p < count; ++p) {
      auto lease = ring.lease(p);
      CUDA_CHECK(cudaMemsetAsync(consumer.at(0), p, consumer.capacity(), stream));
      CUDA_CHECK(cudaMemcpyAsync(output.at(p * bytes), lease.ptr, bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }
  std::vector<std::byte> got(count * bytes);
  gpu::sync_download(stream);
  CUDA_CHECK(cudaMemcpy(got.data(), output.at(0), got.size(), cudaMemcpyDeviceToHost));
  check::require(std::memcmp(got.data(), host.data(), got.size()) == 0, "Ring wrap retains every consumer input");
  {
    Ring ring(pieces, 2, slots.at(0), stream);
    check::require(!check::error_of([&] {
      auto pair = ring.lease_pair(0, 1);
      throw std::runtime_error("injected cancellation");
    }).empty(), "dual lease exception unwind");
    auto lease = ring.lease(2);
    CUDA_CHECK(cudaMemcpyAsync(output.at(0), lease.ptr, bytes, cudaMemcpyDeviceToDevice, stream));
    gpu::sync_download(stream);
    CUDA_CHECK(cudaMemcpy(got.data(), output.at(0), bytes, cudaMemcpyDeviceToHost));
    check::require(std::memcmp(got.data(), host.data() + 2 * bytes, bytes) == 0, "same Ring FIFO reuse after cancellation");
  }
}

}

int main(int argc,char** argv) {
  const bool focused=argc==2 && std::string_view(argv[1])=="--reference-only";
  if (argc!=1 && !focused) return 2;
  return check::run("volta_integration", [focused] {
    check::require(gpu::read(0).cc == 70, "required V100 hardware");
    if (focused) { blocks(17,true); return; }
    primitives();
    for (int rows : {17, 129, 17}) blocks(rows);
    for (int rows:{17,129}) blocks(rows,true);
    ring_lifetime();
  });
}
