// Standalone SM70 Spark experiment. No loader, product dispatch, or device routing.
#include "merge.cuh"
#include <array>
#include <sstream>

namespace {
using Policy = compat::NumericPolicy;

template<class T>
std::vector<T> download(const Buffer<T>& src) {
  std::vector<T> data(src.bytes/sizeof(T));
  check(cudaMemcpy(data.data(), src.ptr, src.bytes, cudaMemcpyDeviceToHost));
  return data;
}

struct Job {
  std::string name, mode, policy, action;
  int repeats;
};

// Controlled post-stage injections are test-only. Never used by the profiler.
__global__ void inject(compat::Execution e, int fault) {
  if (fault == 1) e.memory.out[0] = FLT_MAX;
  if (fault == 2) e.memory.out[0] = CUDART_NAN_F;
  if (fault == 3) e.lse[0] = -CUDART_INF_F;
  if (fault == 4) e.lse[0] = CUDART_NAN_F;
}

void run(const Job& job) {
  const std::string path = "data/"+job.name+"/";
  int rows, heads;
  std::ifstream desc(path+"description");
  if (!(desc >> rows >> heads) || rows < 1 || rows > 30950 || heads < 1 || heads > 56)
    throw std::runtime_error("bad shape");
  if (job.repeats < 1 || job.repeats > 100 || job.mode == "dense") throw std::runtime_error("bad job");
  const int n = (rows+63)/64, padded = n*64, width = (n+15)/16*16;
  const int items = rows*heads, size = padded*heads*128, valid = items*128;
  const Policy policy = job.policy == "normal" ? Policy::normal :
                        job.policy == "strict" ? Policy::strict :
                        job.policy == "diagnostic" ? Policy::diagnostic : throw std::runtime_error("bad policy");
  const bool diag = policy != Policy::normal;
  std::vector<int> lengths(n, 64);
  lengths.back() = rows-(n-1)*64;
  Map m(path, job.mode, heads, lengths);
  const bool add = m.active > 0;
  const int cells = add ? heads*width : 0;
  const int shifts = 2*items+heads;
  const auto expected = read_exact<int>(path+"expected", shifts+heads*width);
  const auto nonzero = [&](int left, int right) {
    return std::any_of(expected.begin()+left, expected.begin()+right, [](int i) { return i != 0; });
  };
  // Host hints control optional launches. Actual exponents are computed on device and verified.
  const bool qk = nonzero(0, 2*items), v = nonzero(2*items, shifts);
  const bool adjust = add && (nonzero(0,items) || nonzero(shifts, shifts+cells));
  size_t before, after, total;
  check(cudaMemGetInfo(&before, &total));
  Buffer<float> fp(3*valid), out(size), lse(items), stage(size);
  Buffer<__half> half(3*size);
  Buffer<int> exponent(shifts), hints(shifts+cells);
  Buffer<unsigned> flags(2*heads+2), written(2*heads), status(2);
  Buffer<int> ids(heads*n*n), count(heads*n), sizes(n);
  Buffer<unsigned> bits(add ? m.skip.size() : 1);
  Buffer<double> source(add ? 2*cells*128 : 1), bias(add ? cells : 1);
  Buffer<__half> kv(add ? 2*cells*128 : 1);
  Buffer<float> bias32(add ? cells : 1), peak(diag ? heads : 1), relative(diag ? items : 1);
  Buffer<int> ks(add ? cells : 1);
  Buffer<double2> errors(diag ? items*2 : 1);
  Buffer<double4> extra(diag && add ? cells : 1);
  check(cudaMemGetInfo(&after, &total));
  const auto routing = ids.bytes+count.bytes+sizes.bytes;
  const auto summary = bits.bytes+kv.bytes+bias32.bytes+ks.bytes;
  const auto diagnostics = errors.bytes+extra.bytes+peak.bytes+relative.bytes;
  const auto scratch = stage.bytes+routing+summary+diagnostics+half.bytes+exponent.bytes+flags.bytes+written.bytes;
  const auto bytes = scratch+fp.bytes+out.bytes+lse.bytes+hints.bytes+source.bytes+bias.bytes+status.bytes;
  std::cerr << job.name << " " << job.mode << " " << job.policy << " requested=" << bytes
            << " free_before=" << before << " free_during=" << after << " scratch=" << scratch
            << " routing=" << routing << " summary=" << summary << " diagnostics=" << diagnostics << '\n';
  fp.upload(read_exact<float>(path+"fp", 3*valid).data());
  hints.upload(expected.data());
  ids.upload(m.indices.data());
  count.upload(m.counts.data());
  sizes.upload(lengths.data());
  if (add) {
    bits.upload(m.skip.data());
    source.upload(read_exact<double>(path+"kv64", 2*cells*128).data());
    bias.upload(read_exact<double>(path+"bias64", cells).data());
  }
  for (int i = 0; i < 3; ++i)
    check(cudaMemset(half.ptr+i*size+valid, 0, (size-valid)*sizeof(__half)));
  // Repeated launches preserve staged Q. Count a separate FP32 output stage in scratch.
  compat::Buffers b{fp.ptr, fp.ptr+valid, fp.ptr+2*valid, half.ptr, half.ptr+size, half.ptr+2*size,
                    stage.ptr, nullptr, exponent.ptr, exponent.ptr+items, exponent.ptr+2*items, flags.ptr,
                    nullptr, nullptr, errors.ptr, diag ? errors.ptr+items : nullptr, peak.ptr};
  const float scale = 1.f/std::sqrt(float(dim));
  compat::Execution e{{rows,rows,heads,1,heads,128,128}, b, lse.ptr, status.ptr, rows, scale,
                      true, policy, status.ptr+1};
  spark::Representatives reps{source.ptr,bias.ptr,kv.ptr,bias32.ptr,ks.ptr,extra.ptr,n,width};
  spark::Routing map{ids.ptr,count.ptr,n,written.ptr};
  const dim3 grid(n, heads), sub((rows+15)/16, heads);
  const FloatSparse::DirectParams p{reinterpret_cast<Half*>(b.half_q), reinterpret_cast<Half*>(b.half_k),
      reinterpret_cast<Half*>(b.half_v), b.out, padded, padded, heads, scale, ids.ptr, count.ptr, sizes.ptr, n};
  const experiment::Summary s{kv.ptr, kv.ptr+cells*128, bias32.ptr, bits.ptr, n, width};
  std::array<Event, 7> times;
  const bool retry = job.action == "retry";
  const int warm = job.repeats > 1 ? 2 : 0;
  for (int run = -warm; run < job.repeats+int(retry); ++run) {
    if (retry && run == job.repeats) {
      fp.upload(read_exact<float>(path+"retry", 3*valid).data());
      hints.upload(read_exact<int>(path+"retry_exp", shifts+heads*width).data());
    }
    check(cudaMemset(out.ptr, 0xff, out.bytes));
    check(cudaMemset(lse.ptr, 0xff, lse.bytes));
    check(cudaMemset(stage.ptr, 0xff, stage.bytes));
    times[0].record();
    check(cudaMemsetAsync(status.ptr, 0, status.bytes));
    check(cudaMemsetAsync(flags.ptr, 0, flags.bytes));
    check(cudaMemsetAsync(written.ptr, 0, written.bytes));
    spark::validate<<<1024,256>>>(fp.ptr, 3*valid, e.admission);
    auto prepare = [&]<bool diagnostics>() {
      compat::quantize_rows<diagnostics><<<items,128>>>(e, true);
      compat::quantize_rows<diagnostics><<<items,128>>>(e, false);
      compat::quantize_values<diagnostics><<<heads,128>>>(e);
      if (add) spark::convert<diagnostics><<<cells,128>>>(e, reps);
      if constexpr (diagnostics) {
        compat::error_budget<<<heads,128>>>(e);
        if (add) spark::summary_budget<<<heads,128>>>(e, reps);
      }
    };
    if (diag) prepare.template operator()<true>();
    else prepare.template operator()<false>();
    spark::verify_shifts<<<512,256>>>(e, reps, hints.ptr, add);
    times[1].record();
    spark::fast<<<grid,128,sizeof(FloatSparse::SharedStorage)>>>(p, e, map);
    if (diag) spark::selected<true><<<grid,128,sizeof(compat::Storage)>>>(e, map, relative.ptr);
    else if (qk) spark::selected<false><<<grid,128,sizeof(compat::Storage)>>>(e, map, nullptr);
    times[2].record();
    if (add) {
      if (diag) experiment::merge_scaled<true><<<sub,128>>>(b.half_q,s,count.ptr,b.out,e.lse,rows,
                                                            scale,e,ks.ptr,relative.ptr);
      else if (adjust) experiment::merge_scaled<false><<<sub,128>>>(b.half_q,s,count.ptr,b.out,e.lse,
                                                                   rows,scale,e,ks.ptr,nullptr);
      else add_summary<<<sub,128>>>(b.half_q,s,count.ptr,b.out,e.lse,rows,scale);
    }
    times[3].record();
    const int fault = job.action == "restore" ? 1 : job.action == "pv" ? 2 :
                      job.action == "lse" ? 3 : job.action == "nanlse" ? 4 : 0;
    if (fault) inject<<<1,1>>>(e, fault);
    if (v) spark::restore_values<<<dim3(std::min(rows,1024),heads),128>>>(e);
    times[4].record();
    spark::check_result<<<1024,256>>>(e, map);
    times[5].record();
    compat::finish<float><<<1024,256>>>(e, {out.ptr,heads*128,128,valid});
    times[6].record();
    check(cudaGetLastError());
    check(cudaEventSynchronize(times.back().event));
    if (run < 0) continue;
    const auto codes = download(status), writers = download(written);
    int semantic = 0, fast_heads = 0;
    for (int h = 0; h < heads; ++h) {
      if (writers[h]+writers[h+heads] != unsigned(n)) throw std::runtime_error("owner count");
      semantic += writers[h+heads] == unsigned(n);
      fast_heads += writers[h] == unsigned(n);
    }
    const int kernels = 5+add+diag*(1+add)+1+(diag || qk)+add+v+2+(fault != 0);
    std::cout << job.name << ',' << job.mode << ',' << job.policy << ',' << run << ',' << codes[0]
              << ',' << codes[1] << ',' << fast_heads << ',' << semantic << ",0," << kernels;
    for (int i = 0; i < 6; ++i)
      std::cout << ',' << (i == 2 && !add ? 0.f : i == 3 && !v ? 0.f : elapsed(times[i],times[i+1]));
    std::cout << ',' << elapsed(times[1],times[3]) << ',' << elapsed(times[0],times[6]) << '\n';
    if (job.action == "profile" || run+1 < job.repeats) continue;
    const auto prefix = path+job.mode+"."+job.policy+(run ? ".repeat" : "");
    out.save(prefix+".out");
    lse.save(prefix+".lse");
    if (job.action == "dump") {
      half.save(path+"actual");
      exponent.save(path+"shifts");
      written.save(path+"owners");
      if (add) {
        kv.save(path+"kv");
        ks.save(path+"ks");
        bias32.save(path+"bias");
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  cudaDeviceProp device{};
  check(cudaGetDeviceProperties(&device, 0));
  if (device.major != 7 || device.minor != 0) throw std::runtime_error("SM70 only");
  resources("fast", spark::fast, sizeof(FloatSparse::SharedStorage), device);
  resources("selected", spark::selected<false>, sizeof(compat::Storage), device);
  resources("selected_diag", spark::selected<true>, sizeof(compat::Storage), device);
  resources("add", add_summary, 0, device);
  resources("merge", experiment::merge_scaled<false>, 0, device);
  resources("merge_diag", experiment::merge_scaled<true>, 0, device);
  std::cout << "case,mode,policy,rep,admission,warnings,fast,semantic,fallback,kernels,"
               "prepare_ms,exact_ms,summary_ms,restore_ms,check_ms,finish_ms,body_ms,total_ms\n";
  if (argc == 2) {
    const std::string name(argv[1]);
    if (name != "full" && name != "v" && name != "qk" && name != "mixed" && name != "forced")
      throw std::runtime_error("unknown profiler input");
    run({name,"p20","normal","profile",1});
  } else if (argc == 1) {
    Job job{};
    while (std::cin >> job.name >> job.mode >> job.policy >> job.action >> job.repeats) run(job);
    if (!std::cin.eof()) throw std::runtime_error("malformed job");
  } else throw std::runtime_error("bad arguments");
  check(cudaDeviceSynchronize());
  return 0;
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
