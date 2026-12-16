#include "models/h3/trajectory.h"
#include "models/h3/request.h"
#include <iostream>

using namespace tela;
namespace dense = model::dense;

int main(int argc, char** argv) try {
  if (argc != 4) return 2;
  dense::TrajectoryOptions options;
  options.policy = kernels::numeric::Policy::diagnostic;
  if (std::string_view(argv[1]) == "w4") {
    options.path = linear::Path::w4a16;
    options.expected_storage = linear::Format::int4;
  }
  if (std::filesystem::is_directory(argv[3])) {
    dense::denoise(argv[2], argv[3], std::string(argv[1]) + "-safety", options);
  } else {
    auto request = engine::request::read(argv[3], true);
    auto stream = gpu::Stream::create(true, true);
    dense::TrajectoryStats stats;
    dense::denoise(argv[2], request, 0, stream, stats, options);
  }
  return 2;
} catch (const std::exception& e) {
  if (std::string_view(e.what()) == "end-of-observation") return 0;
  std::cerr << e.what() << '\n';
  return 1;
}
