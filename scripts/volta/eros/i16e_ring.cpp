#include "core/pinned_uploader.h"
#include "kernels/linear/compat/w4.h"
#include "models/h3/checkpoint.h"
#include "models/h3/dit_fp32.h"

#include <cstring>
#include <iostream>

using namespace tela;
namespace dense = model::dense;

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  const Safetensors file(argv[1]);
  const auto lines = model::linears_for();
  auto stream = gpu::Stream::create(false, true);
  dense::TrajectoryOptions options;
  options.path = linear::Path::w4a16;
  options.expected_storage = linear::Format::int4;
  options.resident = 47;
  dense::TrajectoryStats stats;
  const auto owner = dense::load(argv[1], options, {}, 2, stats, stream);
  const auto& w = owner->weights;
  const auto& pieces = owner->stream_pieces;
  Arena storage;
  storage.resize(stats.ring_bytes);
  PinnedUploader uploader;
  Ring ring(pieces, options.slots, storage.at(0), stream, &uploader);
  std::vector<std::byte> host;
  std::size_t count = 0, bytes = 0;
  for (int piece = 0; piece < 6; ++piece) {
    auto lease = ring.lease(piece);
    const int i = options.resident + piece % 3;
    const auto base = reinterpret_cast<std::uintptr_t>(lease.ptr);
    const auto b = model::rebase_block(w.blocks[i], owner->heap.base_address() + w.block_offset[i], base);
    int index = 4 * i;
    for (const auto& projection : {b.qkv, b.out, b.fc1, b.fc2}) {
      const auto p = model::checkpoint::packed_projection(file, lines.block_gemms()[index++]);
      const std::array expected{&p.codes, &p.scales, &p.smooth, &p.down, &p.up, p.global_scale};
      std::size_t j = 0;
      for (auto region : linear::compat::w4::regions(projection)) {
        const auto* ref = expected.at(j++);
        kernels::aligned(region.pointer, 256);
        TELA_CHECK(ref && ref->bytes == region.bytes && std::uintptr_t(region.pointer) >= base &&
                   kernels::end(region) <= base + pieces.slot_bytes, "rebased extent");
        host.resize(region.bytes);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), region.pointer, region.bytes, cudaMemcpyDeviceToHost, stream));
        gpu::sync_download(stream);
        TELA_CHECK(!std::memcmp(host.data(), ref->data, region.bytes), "ring bytes differ");
        ++count;
        bytes += region.bytes;
      }
    }
    lease.release();
  }
  TELA_CHECK(count == 144, "missing weight region");
  std::cout << "verified=" << count << " bytes=" << bytes << " ring=" << stats.ring_bytes
            << " mapped=" << stats.weight_bytes << " transfer=" << stats.weight_transfer_bytes << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
