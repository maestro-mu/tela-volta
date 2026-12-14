// Direct comparison against the retained, unmodified SM70 component.
#include "kernels/attn/compat.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace c = tela::attn::compat;
void checked(cudaError_t rc) {
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Device {
  T* data = nullptr;
  explicit Device(size_t count) { checked(cudaMalloc(&data,count*sizeof(T))); }
  ~Device() { cudaFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

void run(const std::string& name) {
  const std::string path = "data/"+name+"/";
  constexpr int rows = 30950, size = rows*128;
  std::vector<float> buffer(3*size);
  std::ifstream file(path+"fp",std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(buffer.data()),buffer.size()*4) || file.peek()!=EOF)
    throw std::runtime_error("invalid capture");
  Device<float> input(3*size), out(size), lse(rows);
  Device<unsigned> status(2);
  checked(cudaMemcpy(input.data,buffer.data(),buffer.size()*4,cudaMemcpyHostToDevice));
  c::Request req{};
  req.input = c::Raw<float>{{input.data,128,128,size},{input.data+size,128,128,size},
                            {input.data+2*size,128,128,size},{},{}};
  req.output = c::View<float>{out.data,128,128,size};
  req.lse = lse.data;
  req.admission = status.data;
  req.warnings = status.data+1;
  req.scale = 1.f/std::sqrt(128.f);
  for (std::string policy : {"normal","diagnostic","strict"}) {
    req.policy = policy == "normal" ? c::NumericPolicy::normal :
                 policy == "strict" ? c::NumericPolicy::strict : c::NumericPolicy::diagnostic;
    auto plan = c::plan({rows,rows,1,1,1,128,128},req,0);
    const auto bytes = plan.scratch_bytes();
    Device<unsigned char> work(bytes);
    c::attend(plan,work.data,bytes,nullptr);
    unsigned bits[2];
    checked(cudaMemcpy(bits,status.data,sizeof(bits),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(buffer.data(),out.data,size*4,cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(buffer.data()+size,lse.data,rows*4,cudaMemcpyDeviceToHost));
    for (int i = 0; i < rows+size; ++i)
      if (bits[0] ? !std::isnan(buffer[i]) : !std::isfinite(buffer[i])) throw std::runtime_error("Dense result");
    if (policy == "normal") {
      std::ofstream save(path+"dense",std::ios::binary);
      if (!save.write(reinterpret_cast<char*>(buffer.data()),(rows+size)*4)) throw std::runtime_error("write");
    }
    std::cout << name << ',' << policy << ',' << bits[0] << ',' << bits[1] << ',' << bytes << std::endl;
  }
}
}  // namespace

int main() try {
  std::cout << "case,policy,admission,warnings,scratch\n";
  std::string name;
  while (std::cin >> name) run(name);
  checked(cudaDeviceSynchronize());
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
