#include "int8_oracle.h"
#include "volta/component_oracle.h"

#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

namespace attn = tela::attn::compat;
using component_test::layout;

template<class T>
std::vector<T> read(const std::string& name, std::size_t n) {
  std::ifstream f(name, std::ios::binary);
  std::vector<T> out(n);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * sizeof(T)));
  check::require(f && f.peek() == EOF, name);
  return out;
}

void verify(const std::string& prefix, int rows, bool prepared) {
  const std::size_t count = std::size_t(rows) * 56 * 128;
  auto source = [&](std::string part) {
    if (!prepared) return read<float>(prefix + "." + part, count);
    const auto values = read<__half>(prefix + ".h" + part, count);
    const auto shifts = read<int>(prefix + "." + part + "e", part == "v" ? 56 : rows * 56);
    std::vector<float> result(count);
    for (std::size_t i = 0; i < count; ++i)
      result[i] = std::ldexp(float(values[i]), shifts[(i / 128) % shifts.size()]);
    return result;
  };
  const auto q = source("q"), k = source("k"), v = source("v");
  const auto view = [rows](const auto& x) { return layout(x.data(), rows, 56, 128, 1, 0); };
  attn::Request request;
  request.scale = 1.f / std::sqrt(128.f);
  request.input = attn::Raw<float>{view(q), view(k), view(v), {}, {}};
  const component_test::Reference reference({rows, rows, 56, 1, 56, 128, 128}, request);
  auto y = read<float>(prefix + ".y", count);
  const auto lse = read<float>(prefix + ".lse", std::size_t(rows) * 56);
  std::vector<int> queries(rows);
  std::iota(queries.begin(), queries.end(), 0);
  const auto m = reference.compare(y, layout(y.data(), rows, 56, 128, 1, 0), lse, queries, prepared);
  std::cout << prefix << ' ' << (prepared ? "prepared" : "raw") << ' ' << m.relative() << ' '
            << m.absolute << ' ' << m.lse << '\n';
}

}

int main() {
  try {
    std::cout << std::setprecision(17);
    for (const std::string key : {"A", "B"}) {
      const int rows = key == "A" ? 91 : 180;
      const auto root = key + "/diagnostic/";
      for (const std::string block : {"b0", "b1"})
        for (bool prepared : {false, true}) verify(root + block, rows, prepared);
      const auto x = read<float>(root + "l8.x", std::size_t(rows) * 14336);
      const auto flags = read<unsigned>(root + "l8.flags", rows);
      std::ofstream f(root + "rotation", std::ios::binary);
      f.exceptions(std::ios::failbit | std::ios::badbit);
      for (int r = 0; r < rows; ++r) {
        if (!flags[r] && r != 0) continue;
        const auto first = x.begin() + r * 14336;
        const auto z = oracle::rotate(std::vector<double>(first, first + 14336));
        f.write(reinterpret_cast<const char*>(z.data()), std::streamsize(z.size() * sizeof(double)));
      }
      f.close();
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
