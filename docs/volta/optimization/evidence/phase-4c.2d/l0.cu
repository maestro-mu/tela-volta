// Standalone fixed-permutation experiment. Inputs are already staged in FP32.
#include "generate.cuh"
#include <array>
#include <chrono>
#include <memory>


namespace {
using Policy = compat::NumericPolicy;

template<class T>
std::vector<T> download(const Buffer<T>& src) {
  std::vector<T> data(src.bytes/sizeof(T));
  check(cudaMemcpy(data.data(), src.ptr, src.bytes, cudaMemcpyDeviceToHost));
  return data;
}

struct Job {
  std::string name, mode, policy, action, path;
  int repeats;
};


using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

void run(const Job& job) {
  if (job.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos ||
      job.mode.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos)
    throw std::runtime_error("bad fixture");
  const std::string path = "data/"+job.name+"/";
  int rows, heads, sparse;
  std::ifstream desc(path+"description");
  if (!(desc >> rows >> heads >> sparse) || sparse < 0 || sparse > rows || rows < 1 || rows > 30950 || heads < 1 || heads > 56)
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

  const bool route = job.path == "B" || job.path == "D";
  const bool make = job.path == "C" || job.path == "D";
  const bool dump = job.action == "dump", stats = job.action == "stats";
  const bool rank_only = job.action == "rank";
  const bool injection = job.action.size() == 6 && job.action.starts_with("fault") &&
                         job.action[5] >= '1' && job.action[5] <= '5';
  const int fault = injection ? job.action[5]-'0' : 0;
  const bool timed = job.action == "time";
  if ((!injection && !dump && !stats && !rank_only && !timed &&
       job.action != "check" && job.action != "profile") ||
      (job.action != "check" && job.path != "D") ||
      (injection && (job.mode != "p20" || sparse < 128)) ||
      (!timed && job.repeats != 1))
    throw std::runtime_error("bad action or shape");
  const int sink = sparse/64;
  const float fraction = job.mode == "p10" ? .1f : job.mode == "p20" ? .2f : .5f;
  const int keep = job.mode == "all" ? sink :
      std::max(0,std::min(sink-1,std::max(1,int(std::nearbyint(double(fraction)*sink)))));
  if (route && (job.mode != "all" && (sink < 2 ||
      (job.mode != "p10" && job.mode != "p20" && job.mode != "p50"))))
    throw std::runtime_error("invalid sparse job");
  const auto cpu = Clock::now();
  std::unique_ptr<Map> fixed;
  if (!route) fixed = std::make_unique<Map>(path,job.mode,heads,lengths);
  const bool add = route ? keep < sink : fixed->active > 0;
  const bool represent = (add || (dump && make) || stats) && !rank_only;
  const int cells = represent ? heads*width : 1;
  const int shifts = 2*items+heads, tiles = heads*n, words = (n+31)/32;
  const generate::ShapeInfo d{rows,heads,n,sparse,keep};
  const auto input = read_exact<float>(path+"fp", 3*valid);
  std::vector<double> raw, offset;
  if (!make && add) {
    raw = read_exact<double>(path+"kv64",2*cells*128);
    offset = read_exact<double>(path+"bias64",cells);
  }
  const double cpu_ms = milliseconds(cpu);
  const auto allocate = Clock::now();
  size_t before, after, total;
  check(cudaMemGetInfo(&before, &total));
  Buffer<float> fp(3*valid), out(size), lse(items), stage(size);
  Buffer<__half> half(3*size);
  Buffer<int> exponent(shifts);
  Buffer<unsigned> flags(2*heads+2), written(2*heads), status(2*(generate::stages+1));
  Buffer<int> ids(heads*n*n), count(heads*n), sizes(n);
  Buffer<unsigned> bits(tiles*words);
  Buffer<double> source(represent ? 2*cells*128 : 1), bias(represent ? cells : 1);
  Buffer<__half> kv(represent ? 2*cells*128 : 1);
  Buffer<float> bias32(represent ? cells : 1), peak(diag ? heads : 1), relative(diag ? items : 1);
  Buffer<int> ks(represent ? cells : 1);
  Buffer<double2> errors(diag ? items*2 : 1);
  Buffer<double4> extra(diag && represent ? cells : 1);


  Buffer<double> means((make || route) ? tiles*128 : 1), pool(route ? tiles*128 : 1);
  Buffer<double> anchor(make ? heads*128 : 1);
  Buffer<int> saved(route && (dump || rank_only) ? tiles*n : 1);
  check(cudaMemGetInfo(&after, &total));
  const double allocation_ms = milliseconds(allocate);
  const auto routing = ids.bytes+count.bytes+sizes.bytes+bits.bytes+means.bytes+pool.bytes+anchor.bytes;
  const auto summary = kv.bytes+bias32.bytes+ks.bytes+source.bytes+bias.bytes;
  const auto diagnostics = errors.bytes+extra.bytes+peak.bytes+relative.bytes;
  const auto scratch = stage.bytes+routing+summary+diagnostics+half.bytes+exponent.bytes+flags.bytes+written.bytes;
  const auto bytes = scratch+fp.bytes+out.bytes+lse.bytes+status.bytes+saved.bytes;
  std::cerr << job.name << " " << job.path << " " << job.policy << " requested=" << bytes
            << " free_before=" << before << " free_during=" << after << " scratch=" << scratch
            << " routing=" << routing << " summary=" << summary << " diagnostics=" << diagnostics << '\n';
  const auto copy = Clock::now();
  fp.upload(input.data());
  if (!route) {
    ids.upload(fixed->indices.data());
    count.upload(fixed->counts.data());
    bits.upload(fixed->skip.data());
  }
  sizes.upload(lengths.data());
  if (!make && add) { source.upload(raw.data()); bias.upload(offset.data()); }
  if (make && represent) {
    check(cudaMemset(source.ptr,0,source.bytes));
    check(cudaMemset(bias.ptr,0,bias.bytes));
  }
  for (int i = 0; i < 3; ++i)
    check(cudaMemset(half.ptr+i*size+valid, 0, (size-valid)*sizeof(__half)));
  // Repeated launches preserve staged Q. Count a separate FP32 output stage in scratch.
  compat::Buffers b{fp.ptr, fp.ptr+valid, fp.ptr+2*valid, half.ptr, half.ptr+size, half.ptr+2*size,
                    stage.ptr, nullptr, exponent.ptr, exponent.ptr+items, exponent.ptr+2*items, flags.ptr,
                    nullptr, nullptr, errors.ptr, diag ? errors.ptr+items : nullptr, peak.ptr};
  const float scale = 1.f/std::sqrt(float(dim));
  compat::Execution e{{rows,rows,heads,1,heads,128,128}, b, lse.ptr, status.ptr+2*generate::stages, rows, scale,
                      true, policy, status.ptr+2*generate::stages+1};
  spark::Representatives reps{source.ptr,bias.ptr,kv.ptr,bias32.ptr,ks.ptr,extra.ptr,n,width};
  spark::Routing map{ids.ptr,count.ptr,n,written.ptr};
  const dim3 grid(n, heads), sub((rows+15)/16, heads);
  const FloatSparse::DirectParams p{reinterpret_cast<Half*>(b.half_q), reinterpret_cast<Half*>(b.half_k),
      reinterpret_cast<Half*>(b.half_v), b.out, padded, padded, heads, scale, ids.ptr, count.ptr, sizes.ptr, n};
  const experiment::Summary s{kv.ptr, represent ? kv.ptr+cells*128 : nullptr, bias32.ptr, bits.ptr, n, width};

  check(cudaDeviceSynchronize());
  const double upload_ms = milliseconds(copy);
  auto at = [&](generate::Stage index) {
    auto x = e;
    x.admission = status.ptr+2*index;
    x.warnings = x.admission+1;
    return x;
  };
  const dim3 pairs((n+15)/16,(n+15)/16,heads), block(16,16);
  const auto prefix = path+job.path+"."+job.mode+"."+job.policy+".";
  const int warm = job.repeats > 1 ? 2 : 0;
  std::array<Event,17> times;
  for (int run = -warm; run < job.repeats; ++run) {
    check(cudaMemset(out.ptr,0xff,out.bytes));
    check(cudaMemset(lse.ptr,0xff,lse.bytes));
    check(cudaMemset(stage.ptr,0xff,stage.bytes));
    times[0].record();
    check(cudaMemsetAsync(status.ptr,0,status.bytes));
    check(cudaMemsetAsync(flags.ptr,0,flags.bytes));
    check(cudaMemsetAsync(written.ptr,0,written.bytes));
    spark::validate<<<1024,256>>>(fp.ptr,3*valid,at(generate::input).admission);
    times[1].record();
    auto failure = at(generate::statistics).admission;
    if (route || make) generate::means<<<grid,128>>>(d,b.q,means.ptr,failure);
    times[2].record();
    if (route) generate::means<<<grid,128>>>(d,b.k,pool.ptr,failure);
    times[3].record();
    if (make) generate::anchor<<<heads,128>>>(d,means.ptr,anchor.ptr,failure);
    times[4].record();
    if (route) generate::scores<double><<<pairs,block>>>(n,means.ptr,pool.ptr,ids.ptr);
    times[5].record();
    if (route) {
      if (dump || rank_only)
        check(cudaMemcpyAsync(saved.ptr,ids.ptr,ids.bytes,cudaMemcpyDeviceToDevice));
      if (fault == 1 || fault == 2) generate::corrupt<<<1,1>>>(ids.ptr,count.ptr,fault);
      generate::select_keys<<<grid,512>>>(d,ids.ptr,count.ptr,at(generate::selection).admission);
    }
    times[6].record();
    if (route) {
      if (fault >= 3) generate::corrupt<<<1,1>>>(ids.ptr,count.ptr,fault);
      generate::complement<<<grid,512>>>(d,ids.ptr,count.ptr,bits.ptr,at(generate::selection).admission);
    }
    times[7].record();
    if (make && represent)
      generate::summarize<<<grid,128>>>(d,anchor.ptr,b.k,b.v,width,source.ptr,bias.ptr,
                                         at(generate::summary).admission);
    times[8].record();
    if (!stats && !rank_only) {
      auto prepare = [&]<bool diagnostics>() {
        compat::quantize_rows<diagnostics><<<items,128>>>(at(generate::q),true);
        compat::quantize_rows<diagnostics><<<items,128>>>(at(generate::k),false);
        compat::quantize_values<diagnostics><<<heads,128>>>(at(generate::v));
        if constexpr (diagnostics) compat::error_budget<<<heads,128>>>(at(generate::qk_budget));
        times[9].record();
        if (represent) {
          spark::convert<diagnostics><<<cells,128>>>(at(generate::conversion),reps);
          if constexpr (diagnostics) spark::summary_budget<<<heads,128>>>(at(generate::ks_budget),reps);
        }
      };
      if (diag) prepare.template operator()<true>();
      else prepare.template operator()<false>();
      times[10].record();
      // Both entry points read device flags. The diagnostic shadow never owns O or LSE.
      auto exact = at(generate::exact);
      spark::fast<<<grid,128,sizeof(FloatSparse::SharedStorage)>>>(p,exact,map);
      if (diag) spark::selected<true><<<grid,128,sizeof(compat::Storage)>>>(exact,map,relative.ptr);
      else spark::selected<false><<<grid,128,sizeof(compat::Storage)>>>(exact,map,nullptr);
      times[11].record();
      if (add) {
        auto combine = [&]<bool diagnostics>() {
          experiment::merge_scaled<diagnostics><<<sub,128>>>(b.half_q,s,count.ptr,b.out,e.lse,rows,
              scale,at(generate::merge),ks.ptr,relative.ptr);
        };
        if (diag) combine.template operator()<true>();
        else combine.template operator()<false>();
      }
      times[12].record();
      spark::restore_values<<<dim3(std::min(rows,1024),heads),128>>>(e);
      times[13].record();
      spark::check_result<<<1024,256>>>(at(generate::result),map);
      times[14].record();
    } else {
      for (int j = 9; j <= 14; ++j) times[j].record();
    }
    generate::combine<<<1,1>>>(status.ptr);
    if (!stats && !rank_only) compat::finish<float><<<1024,256>>>(e,{out.ptr,heads*128,128,valid});
    times[15].record();
    check(cudaGetLastError());
    const auto sync = Clock::now();
    check(cudaEventSynchronize(times[15].event));
    const double wait = milliseconds(sync);
    const auto readback = Clock::now();
    const auto codes = download(status), writers = download(written);
    const double download_ms = milliseconds(readback);
    if (route && (dump || rank_only)) {
      saved.save(prefix+"scores");
      ids.save(prefix+"ids");
      bits.save(prefix+"bits");
      count.save(prefix+"count");
    }
    // Optional alternative after the connected measurement and all ID reads.
    Event start;
    start.record();
    if (route && (dump || job.action == "time"))
      generate::scores<float><<<pairs,block>>>(n,means.ptr,pool.ptr,ids.ptr);
    times[16].record();
    check(cudaEventSynchronize(times[16].event));
    if (run < 0) continue;
    int semantic = 0, fast_heads = 0;
    for (int h = 0; h < heads; ++h) {
      semantic += writers[h+heads] == unsigned(n);
      fast_heads += writers[h] == unsigned(n);
    }
    const int end = 2*generate::stages;
    std::cout << job.name << ',' << job.path << ',' << job.mode << ',' << job.policy << ',' << run
              << ',' << codes[end] << ',' << codes[end+1] << ',' << fast_heads << ',' << semantic;
    for (int j = 0; j < end; j += 2) std::cout << ',' << (codes[j]|codes[j+1]);
    for (int j = 0; j < 15; ++j) std::cout << ',' << elapsed(times[j],times[j+1]);
    std::cout << ',' << elapsed(times[1],times[7]) << ',' << elapsed(times[1],times[8])
              << ',' << elapsed(times[10],times[12]) << ',' << elapsed(times[0],times[15])
              << ',' << elapsed(start,times[16]) << ',' << cpu_ms << ',' << allocation_ms
              << ',' << upload_ms << ',' << wait << ',' << download_ms << std::endl;
    if (job.action == "profile" || job.action == "time" || rank_only) continue;
    if (dump || stats) {
      means.save(prefix+"means");
      pool.save(prefix+"pool");
      anchor.save(prefix+"anchor");
      source.save(prefix+"raw");
      bias.save(prefix+"offset");
      if (stats) continue;
      ids.save(prefix+"float");
      half.save(prefix+"actual");
      exponent.save(prefix+"shifts");
      written.save(prefix+"owners");
      kv.save(prefix+"kv");
      ks.save(prefix+"ks");
      bias32.save(prefix+"bias");
    }
    out.save(prefix+"out");
    lse.save(prefix+"lse");
  }
}
}  // namespace

int main(int argc, char** argv) try {
  cudaDeviceProp device{};
  check(cudaGetDeviceProperties(&device,0));
  if (device.major != 7 || device.minor != 0) throw std::runtime_error("SM70 only");
  std::cout << "case,path,mode,policy,rep,admission,warnings,fast,semantic,"
               "input,statistics,selection,summary,q,k,v,qk_budget,conversion,ks_budget,exact,merge,result,"
               "init_ms,centroid_ms,pool_ms,anchor_ms,score_ms,select_ms,bitmap_ms,summary_ms,qkv_ms,"
               "convert_ms,exact_ms,merge_ms,restore_ms,check_ms,finish_ms,route_ms,generate_ms,body_ms,"
               "total_ms,float_ms,cpu_load_ms,alloc_ms,h2d_ms,wait_ms,status_ms\n";
  if (argc == 2) {
    const std::string name(argv[1]);
    if (name != "full" && name != "forced") throw std::runtime_error("unknown profiler input");
    run({name,"p20","normal","profile","D",1});
  } else if (argc == 1) {
    Job j{};
    while (std::cin >> j.name >> j.mode >> j.policy >> j.action >> j.path >> j.repeats) {
      if (j.path.size() != 1 || j.path[0] < 'A' || j.path[0] > 'D') throw std::runtime_error("bad path");
      run(j);
    }
    if (!std::cin.eof()) throw std::runtime_error("bad job");
  } else throw std::runtime_error("bad arguments");
  check(cudaDeviceSynchronize());
  return 0;
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
