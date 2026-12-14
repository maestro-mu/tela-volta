#include "models/h3/dit_fp32.h"
#include <fstream>

int main(int argc, char** argv) {
  using namespace tela;
  using namespace tela::model;
  if (argc < 2) return 2;
  gpu::DeviceGuard device(0);
  auto stream = gpu::Stream::create(true, true);
  dense::TrajectoryOptions options;
  options.stage_refiner = std::getenv("STAGE_REFINER") != nullptr;
  dense::TrajectoryResult result;
  Slots slots;
  if (const char* dir = std::getenv("INVALID_CASES")) {
    std::ifstream cases(std::filesystem::path(dir) / "cases");
    std::string name, reason;
    int seen = 0;
    while (cases >> name && std::getline(cases, reason)) {
      auto test = options;
      test.cap_bytes = name == "late" ? 0 : 1;
      const auto pins = Pinned::total_pinned_bytes();
      std::size_t before, after, total;
      CUDA_CHECK(cudaMemGetInfo(&before, &total));
      dense::TrajectoryResult attempt;
      try {
        dense::load(std::filesystem::path(dir) / name, test, slots, 2, attempt, stream);
        throw std::logic_error("unexpected acceptance: " + name);
      } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(reason.substr(1)) == std::string_view::npos) throw;
        std::cout << "reject " << name << " " << error.what() << std::endl;
      }
      CUDA_CHECK(cudaMemGetInfo(&after, &total));
      if (pins != Pinned::total_pinned_bytes() || before != after) throw std::runtime_error("retained storage");
      ++seen;
    }
    if (seen != 20) return 1;
    std::cout << "all 20 rejected, VRAM and pins recovered, retry" << std::endl;
  }
  auto model = dense::load(argv[1], options, slots, 2, result, stream);
  const auto& w = model->weights;
  std::cout << "mapped=" << model->heap.mapped() << " fixed=" << w.non_block_bytes << " stage="
            << model->arena.capacity() << " transfer=" << result.weight_transfer_bytes << '\n';
  if (result.weight_transfer_bytes != 20206999648 || w.formats.blocks != linear::Format::int8 ||
      w.formats.condition != linear::Format::bf16) return 1;
  probe::fixed(w);
  for (int i = 0; i < refiner_block_count; ++i) {
    if (w.formats.refiner[i] != linear::Format::int8) return 1;
    probe::block("token_refiner.blocks." + std::to_string(i) + ".", w.refiner[i]);
  }
  for (int i = 0; i < block_count; ++i) probe::main_block(i, w.blocks[i]);
}
