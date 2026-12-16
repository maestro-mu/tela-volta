#include "models/h3/checkpoint.h"

#include <chrono>
#include <iostream>

using namespace tela;

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  using Clock = std::chrono::steady_clock;
  for (int i = -1; i < 5; ++i) {
    for (int j : {1, 2}) {
      const auto start = Clock::now();
      const Safetensors file(argv[j]);
      const auto format = model::checkpoint::stored_formats(file, model::linears_for());
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      if (format.blocks != (j == 1 ? linear::Format::int8 : linear::Format::int4)) return 1;
      if (i >= 0) std::cout << (j == 1 ? "W8 " : "W4 ") << ms << '\n';
    }
  }
}
