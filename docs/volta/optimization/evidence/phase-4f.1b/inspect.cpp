#include "models/h3/dit_fp32.h"
#include "models/h3/checkpoint.h"
#include "kernels/linear/compat/w4.h"
#include <iostream>

using namespace tela;
namespace dense = model::dense;

int main(int argc, char** argv) try {
  if (argc != 3) return 2;
  const std::string mode = argv[1];
  if (mode == "schema") {
    const auto f = model::checkpoint::stored_formats(Safetensors(argv[2]), model::linears_for());
    TELA_CHECK(f.blocks == linear::Format::int4 && f.refiner[0] == linear::Format::int8 &&
               f.refiner[1] == linear::Format::int8 && f.condition == linear::Format::bf16, "format mismatch");
    return 0;
  }
  auto stream = gpu::Stream::create(false, true);
  dense::TrajectoryOptions opts;
  const bool packed = mode != "w8";
  if (packed) {
    opts.path = linear::Path::w4a16;
    opts.expected_storage = linear::Format::int4;
  }
  if (mode == "ring") opts.resident = 47;
  dense::TrajectoryStats stats;
  const auto owner = dense::load(argv[2], opts, {}, 1, stats, stream);
  const auto& weights = owner->weights;
  std::size_t payload = 0;
  for (int i = 0; i < model::block_count; ++i) {
    const auto& b = weights.blocks[i];
    const auto base = owner->heap.base_address() + weights.block_offset[i];
    for (const auto& w : {b.qkv, b.out, b.fc1, b.fc2}) {
      if (packed) for (auto r : linear::compat::w4::regions(w)) {
        kernels::aligned(r.pointer, 256);
        TELA_CHECK(std::uintptr_t(r.pointer) >= base && kernels::end(r) <= base + weights.block_bytes[i], "extent");
        payload += r.bytes;
      }
      else payload += linear::stored_bytes(linear::Format::int8, w.rows, w.cols);
    }
  }
  std::cout << mode << " payload=" << payload << " mapped=" << stats.weight_bytes
            << " ring=" << stats.ring_bytes << " transfer=" << stats.weight_transfer_bytes;
  for (int rows : {102, 734, 30950})
    std::cout << " workspace_" << rows << "=" << 256 + dense::scratch_bytes({.rows=rows, .path=opts.path}, opts.policy);
  std::cout << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
