// Corrupt the partition boundary, not the original FP32 input. Never profiled.
#include "merge.cuh"
#include <limits>

int main() try {
  using Policy = compat::NumericPolicy;
  cudaDeviceProp device{};
  check(cudaGetDeviceProperties(&device, 0));
  if (device.major != 7 || device.minor != 0) throw std::runtime_error("SM70 only");
  constexpr int rows = 65, width = 16;
  Buffer<__half> q(128*128), kv(2*width*128);
  Buffer<float> out(rows*128), lse(rows), bias(width), peak(1), relative(rows);
  Buffer<unsigned> codes(2), flags(4), owners(2), skip(2);
  Buffer<int> shifts(rows), ks(width), count(2);
  auto clear = [](const auto& x) { check(cudaMemset(x.ptr,0,x.bytes)); };
  clear(q); clear(bias); clear(peak); clear(relative); clear(flags); clear(shifts); clear(ks);
  const unsigned complement[]{2,2}, writers[]{2,0};
  const int counts[]{1,1};
  skip.upload(complement);
  count.upload(counts);
  owners.upload(writers);
  compat::Buffers b{};
  b.out = out.ptr;
  b.qe = shifts.ptr;
  b.scaled = flags.ptr;
  b.v_peak = peak.ptr;
  const experiment::Summary s{kv.ptr,kv.ptr+width*128,bias.ptr,skip.ptr,2,width};
  const spark::Routing map{nullptr,count.ptr,2,owners.ptr};
  std::cout << "policy,fault,merge_status,final_status,warnings\n";
  for (auto policy : {Policy::normal,Policy::diagnostic,Policy::strict}) {
    const char* mode = policy == Policy::normal ? "normal" : policy == Policy::strict ? "strict" : "diagnostic";
    compat::Execution e{{rows,rows,1,1,1,128,128},b,lse.ptr,codes.ptr,rows,1.f/std::sqrt(128.f),
                        true,policy,codes.ptr+1};
    for (int fault : {1,2,0}) {
      clear(codes); clear(kv); clear(out); clear(lse);
      if (fault == 1) {
        const float infinite = std::numeric_limits<float>::infinity();
        check(cudaMemcpy(lse.ptr,&infinite,sizeof(float),cudaMemcpyHostToDevice));
      } else if (fault == 2) {
        const __half infinite = __float2half(std::numeric_limits<float>::infinity());
        check(cudaMemcpy(kv.ptr+(width+1)*128,&infinite,sizeof(infinite),cudaMemcpyHostToDevice));
      }
      if (policy == Policy::normal)
        experiment::merge_scaled<false><<<dim3(5,1),128>>>(q.ptr,s,count.ptr,out.ptr,lse.ptr,rows,e.scale,e,ks.ptr,nullptr);
      else
        experiment::merge_scaled<true><<<dim3(5,1),128>>>(q.ptr,s,count.ptr,out.ptr,lse.ptr,rows,e.scale,e,ks.ptr,relative.ptr);
      check(cudaGetLastError());
      unsigned merge, result[2];
      check(cudaMemcpy(&merge,codes.ptr,sizeof(merge),cudaMemcpyDeviceToHost));
      spark::check_result<<<8,256>>>(e,map);
      check(cudaGetLastError());
      check(cudaMemcpy(result,codes.ptr,sizeof(result),cudaMemcpyDeviceToHost));
      std::cout << mode << ',' << (fault==1 ? "denominator" : fault==2 ? "PV" : "retry")
                << ',' << merge << ',' << result[0] << ',' << result[1] << '\n';
      if (merge != (fault==1 ? 32 : 0) || result[0] != (fault ? 32 : 0) || result[1])
        throw std::runtime_error("fault status");
      if (!fault) {
        std::vector<float> values(rows*128), logs(rows);
        check(cudaMemcpy(values.data(),out.ptr,out.bytes,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(logs.data(),lse.ptr,lse.bytes,cudaMemcpyDeviceToHost));
        for (auto v : values) if (v != 0) throw std::runtime_error("retry value");
        for (auto l : logs) if (!(std::abs(l-std::log(2.f)) < 1.e-6f)) throw std::runtime_error("retry mass");
      }
    }
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
