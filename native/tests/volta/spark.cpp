#include "models/h3/dense.h"
#include "core/bump.h"
#include "kernels/attn/compat/component.h"
#include <cstring>
#include "core/cuda_raii.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>

namespace {
using namespace tela;
using namespace attn::compat;
namespace dense = model::dense;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

template<class F> void rejects(F fn) {
  try { fn(); } catch (const std::exception&) { return; }
  throw std::runtime_error("accepted invalid Spark plan");
}

template<class T> void read(const fs::path& p, std::vector<T>& data) {
  std::ifstream f(p, std::ios::binary);
  const auto bytes = data.size() * sizeof(T);
  require(fs::file_size(p) == bytes && f.read(reinterpret_cast<char*>(data.data()), bytes), "fixture extent");
}

struct Fixture {
  SparseShape d;
  int width = 128*d.heads, items = d.rows*d.heads;
  gpu::Stream stream = gpu::Stream::create(true);
  Arena arena, parameters;
  float *qkv{}, *out{}, *lse{};
  unsigned* status{};
  void *scratch{}, *state{};
  std::size_t bytes = scratch_bytes(d);
  Request request{};
  std::vector<float> host;
  std::array<unsigned,2> result{};

  Fixture(SparseShape shape, std::size_t persistent, bool shared = false) : d(shape), host(std::size_t(items)*3*128) {
    if (shared) bytes = std::max(bytes, scratch_bytes({d.rows,d.rows,d.heads,1,d.heads,128,128},d.policy));
    Slots slots;
    slots.add(qkv,host.size(),0,1);
    slots.add(out,items*128,0,1);
    slots.add(lse,items,0,1);
    slots.add(status,2,0,1);
    slots.add(scratch,bytes,0,1);
    slots.add(state,persistent,0,1);
    slots.place_into(arena,0);
    auto raw = [&](int i) { return View<const float>{qkv+i*width,3*width,128,3LL*width*d.rows}; };
    request.input = Raw<float>{raw(0),raw(1),raw(2),{},{}};
    request.output = View<float>{out,width,128,128LL*items};
    request.lse = lse;
    request.admission = status;
    request.warnings = status+1;
    request.policy = d.policy;
    request.scale = 1.f/std::sqrt(128.f);
  }

  void transforms() {
    constexpr int pairs = 3 * model::rope_freqs;
    std::vector<__nv_bfloat16> host_params(128 + d.rows*4*pairs);
    for (int i = 0; i < 128; ++i) host_params[i] = __float2bfloat16(.8f + .003f*i);
    for (int i = 0; i < d.rows*pairs; ++i) {
      const float a = .01f*(i%97);
      auto* pair = host_params.data()+128+4*i;
      pair[0] = pair[3] = __float2bfloat16(std::cos(a));
      pair[1] = __float2bfloat16(-std::sin(a));
      pair[2] = __float2bfloat16(std::sin(a));
    }
    parameters.resize(host_params.size()*sizeof(__nv_bfloat16));
    auto* base = reinterpret_cast<__nv_bfloat16*>(parameters.at(0));
    CUDA_CHECK(cudaMemcpyAsync(base,host_params.data(),host_params.size()*sizeof(*base),cudaMemcpyHostToDevice,stream));
    gpu::sync_setup(stream);
    auto& in = std::get<Raw<float>>(request.input);
    in.query = in.key = Transform{{model::eps,base},MatrixRope{base+128,pairs,4*pairs,4LL*pairs*d.rows}};
  }

  Component component() {
    return attn::compat::plan({d.rows,d.rows,d.heads,1,d.heads,128,128}, request, 0, stream);
  }

  void upload() {
    CUDA_CHECK(cudaMemcpyAsync(qkv,host.data(),host.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
  }

  template<class T> std::vector<T> download(const T* p, std::size_t n) {
    std::vector<T> data(n);
    CUDA_CHECK(cudaMemcpyAsync(data.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,stream));
    gpu::sync_download(stream);
    return data;
  }

  void finish() {
    CUDA_CHECK(cudaMemcpyAsync(result.data(),status,sizeof(result),cudaMemcpyDeviceToHost,stream));
    gpu::sync_download(stream);
  }
};

plan::Layout layout_for(SparseShape d) {
  plan::Layout l;
  l.rows = d.rows;
  l.segments.push_back({0,d.sparse,true});
  if (d.rows > d.sparse) l.segments.push_back({d.sparse,d.rows,false});
  l.engine_row.resize(d.rows);
  std::iota(l.engine_row.begin(), l.engine_row.end(), 0);
  return l;
}

void boundaries() {
  plan::Settings s;
  auto layout = [](int rows, int v) {
    const std::array<layout::Segment,2> parts{{{0,rows-v,layout::Kind::text},
        {rows-v,rows,layout::Kind::video,1,1,v}}};
    return layout::regroup(parts,std::vector<double>(3*rows),std::vector<std::uint8_t>(rows-v));
  };
  const auto full = layout(30950,30240);
  const auto over = layout(31745,30240);
  const auto expect = [&](const layout::Layout& l, int steps, int sparse, std::string_view reason) {
    const auto selected = dense::spark_plan(s,l,steps);
    require(selected.sparse_rows == sparse && selected.reason == reason, "wrong Spark plan or reason");
  };
  expect(full,8,0,"off");
  expect(over,8,0,"off");
  s.variant = plan::Variant::spark;
  require(plan::warmup_steps(s,8) == 2, "warmup");
  expect(full,8,30240,"active");
  expect(layout(12287,12286),8,0,"min_rows");
  expect(layout(12288,1087),8,0,"sparse_rows");
  expect(layout(12288,1088),8,1088,"active");
  expect(layout(31743,30240),8,30240,"active");
  expect(layout(31744,30240),8,30240,"active");
  expect(over,8,0,"sm70_row_limit");
  expect(full,8,30240,"active");
  expect(over,1,0,"warmup");
  const auto saved = s;
  s.warmup = 0;
  expect(over,1,0,"sm70_row_limit");
  expect(layout(34606,33840),1,0,"sm70_row_limit");
  expect(layout(31745,1087),1,0,"sparse_rows");
  s.min_rows = 40000;
  expect(over,1,0,"min_rows");
  s = saved;
  s.step_cache = plan::StepCache::reuse;
  rejects([&]{ dense::spark_plan(s,over,8); });
  s = saved;
  auto stale = over;
  stale.plan.engine_row[0] = 1;
  rejects([&]{ dense::spark_plan(s,stale,8); });
  stale = full;
  stale.plan.segments[0].is_sparse = true;
  rejects([&]{ dense::spark_plan(s,stale,8); });
  for (auto mode : {plan::CudaGraph::on, plan::CudaGraph::auto_}) {
    s.cuda_graph = mode;
    rejects([&]{ dense::spark_plan(s,over,8); });
  }
  s.cuda_graph = plan::CudaGraph::off;
  s.tau = 2;
  rejects([&]{ dense::spark_plan(s,over,8); });
}

void pin_limit() {
  const SparseShape d{30950,56,30240,NumericPolicy::normal};
  auto l = layout_for(d);
  plan::Settings s{.variant = plan::Variant::spark};
  gpu::Stream stream = gpu::Stream::create(true);
  rejects([&]{ dense::Spark run(s,l,8,50,d.heads,d.policy,0,stream); });
  s.reblock_reuse = false;
  dense::Spark cold(s,l,8,50,d.heads,d.policy,0,stream);
  std::cout << "insufficient host pin budget rejected, independent disable ok\n";
}

void transforms() {
  constexpr SparseShape d{1140,2,1121,NumericPolicy::normal};
  auto l = layout_for(d);
  std::rotate(l.engine_row.begin(),l.engine_row.begin()+73,l.engine_row.end());
  plan::Settings s{.variant=plan::Variant::spark,.warmup=0,.min_rows=0};
  gpu::Stream stream = gpu::Stream::create(true);
  Sparse probe(d,.2f,0,stream);
  Fixture f(d,probe.state_bytes());
  for (int i = 0; i < int(f.host.size()); ++i) f.host[i] = std::sin(.026f*i);
  f.transforms();
  f.request.reuse_staged_q = false;
  auto component = f.component();
  f.upload();
  Arena staged;
  staged.resize(component.scratch_bytes());
  attend(component,staged.at(0),staged.capacity(),f.stream);
  f.finish();
  require(!f.result[0],"Dense transform");
  auto bump = Bump::over(staged.at(0),staged.capacity());
  auto buffers = carve_buffers(bump,{d.rows,d.rows,d.heads,1,d.heads,128,128},d.rows,false,false);
  dense::Spark run(s,l,1,1,d.heads,d.policy,0,f.stream);
  run.bind(f.state,run.state_bytes());
  run.attend({0,1,0,1,&l},component,f.qkv,f.scratch,f.bytes);
  f.finish();
  require(!f.result[0],"Spark transform");
  auto result = f.download(f.qkv,f.host.size());
  int i = 0;
  for (auto* p : {buffers.q,buffers.k,buffers.v}) {
    auto expected = f.download(p,f.items*128);
    for (int r = 0; r < d.rows; ++r)
      require(!std::memcmp(result.data()+(3*r+i)*f.width,expected.data()+r*f.width,f.width*sizeof(float)),
              "RMS/RoPE or interleaved V differs");
    ++i;
  }
  std::cout << "interleaved Q/K RMS and matrix RoPE, V bitwise ok\n";
}

void cache_slots() {
  gpu::Stream stream = gpu::Stream::create(true);
  plan::ReblockCache cache;
  Arena arena;
  constexpr int rows = 1121, heads = 2;
  std::array<int,rows*heads> input{}, output{};
  arena.resize(sizeof(input));
  auto* p = reinterpret_cast<int*>(arena.at(0));
  for (int round = 0; round < 2; ++round) {
    cache.prepare(2,rows,heads,false);
    require(cache.pinned() && !cache.can_reuse(0,0,rows,heads) &&
            !cache.can_reuse(0,3,rows,heads),"cold cache");
    for (int block : {0,1}) {
      cache.wait_d2h(stream);
      for (int i = 0; i < rows*heads; ++i) input[i] = (i+block+2*round)%rows;
      CUDA_CHECK(cudaMemcpyAsync(p,input.data(),sizeof(input),cudaMemcpyHostToDevice,stream));
      cache.store_async(block,2,p,stream);
      gpu::sync_setup(stream);
    }
    cache.wait_d2h(stream);
    for (int block : {1,0}) {
      require(cache.can_reuse(block,3,rows,heads) && !cache.can_reuse(block,3,rows-1,heads) &&
              !cache.can_reuse(block,3,rows,heads+1),"cache dimensions");
      CUDA_CHECK(cudaMemsetAsync(p,0xff,sizeof(output),stream));
      cache.load_async(block,3,p,stream);
      CUDA_CHECK(cudaMemcpyAsync(output.data(),p,sizeof(output),cudaMemcpyDeviceToHost,stream));
      gpu::sync_download(stream);
      for (int i = 0; i < rows*heads; ++i)
        require(output[i]==(i+block+2*round)%rows,"permutation slot");
      require(!cache.can_reuse(block,4,rows,heads),"hit refreshed step");
    }
  }
  cache.invalidate(stream);
  require(!cache.can_reuse(0,3,rows,heads),"invalidation");
  std::cout << "direct permutation slots, dimensions, replan and invalidation ok\n";
}

void small(bool quick) {
  constexpr SparseShape d{1140,2,1121,NumericPolicy::normal};
  auto l = layout_for(d);
  std::rotate(l.engine_row.begin(), l.engine_row.begin()+17, l.engine_row.end());
  plan::Settings s{.variant = plan::Variant::spark, .min_rows = 0};
  const int steps = quick ? 3 : 8, blocks = quick ? 1 : 50;
  gpu::Stream stream = gpu::Stream::create(true);
  Sparse probe(d,.2f,0,stream);
  Fixture f(d,probe.state_bytes(),true);
  f.request.kernel = DenseKernel::demand_k;
  const auto component = f.component();
  const auto at = [&](int step,int block) { return plan::Position{step,steps,block,blocks,&l}; };
  for (int r = 0; r < d.rows; ++r) for (int j = 0; j < f.width; ++j) {
    f.host[(3*r+1)*f.width+j] = float((r + j) % 17) / 32;
    f.host[(3*r+2)*f.width+j] = float(1+(j%7));
  }
  f.upload();
  {
    dense::Spark run(s,l,steps,blocks,d.heads,d.policy,0,f.stream);
    run.bind(f.state,run.state_bytes());
    int dense_count = 0;
    for (int i = 0; i < steps; ++i) for (int b = 0; b < blocks; ++b) {
      if (!run.active(at(i,b))) {
        ++dense_count;
        attend(component,f.scratch,f.bytes,f.stream);
      } else {
        if (run.misses() == 0) f.upload();
        run.attend(at(i,b),component,f.qkv,f.scratch,f.bytes);
      }
      f.finish();
      require(!f.result[0] && !f.result[1],"zero logits");
    }
    require(run.hits()==(quick?1:150) && run.misses()==run.hits() && dense_count==(quick?1:100),"cache history");
    std::cout << "dense=" << dense_count << " miss=" << run.misses() << " hit=" << run.hits() << '\n';
    auto y = f.download(f.out,f.items*128);
    for (int i=0; i<int(y.size()); ++i)
      require(std::abs(y[i] - float(1+i%f.width%7)) < .01f,"constant value");
    for (float x : f.download(f.lse,f.items)) require(std::abs(x-std::log(double(d.rows))) < .01,"natural LSE");
    auto stale = l;
    rejects([&]{ run.active({1,steps,0,blocks,&stale}); });
  }
  s.warmup = 0;
  for (bool reuse : {true,false}) {
    s.reblock_reuse = reuse;
    dense::Spark retry(s,l,steps,blocks,d.heads,d.policy,0,f.stream);
    retry.bind(f.state,retry.state_bytes());
    rejects([&]{ retry.attend(at(0,0),component,f.qkv,f.scratch,256); });
    f.request.causal = true;
    auto masked = f.component();
    rejects([&]{ retry.attend(at(0,0),masked,f.qkv,f.scratch,f.bytes); });
    f.request.causal = false;
    auto& in = std::get<Raw<float>>(f.request.input);
    in.key.norm = {model::eps,reinterpret_cast<__nv_bfloat16*>(f.qkv)};
    auto alias = f.component();
    rejects([&]{ retry.attend(at(0,0),alias,f.qkv,f.scratch,f.bytes); });
    in.key.norm = {};
    for (int i : {0,1}) retry.attend(at(i,0),component,f.qkv,f.scratch,f.bytes);
    require(retry.hits()==int(reuse) && retry.misses()==2-int(reuse),"retry/cold hit");
    // Destruction with queued transfers models cancellation.
  }
  for (int plane : {0,1,2}) {
    f.host[plane*f.width] = NAN;
    f.upload();
    dense::Spark run(s,l,steps,blocks,d.heads,d.policy,0,f.stream);
    run.bind(f.state,run.state_bytes());
    run.attend(at(0,0),component,f.qkv,f.scratch,f.bytes);
    f.finish();
    require(f.result[0]&nonfinite_input,"NaN not rejected");
    for (float x : f.download(f.out,f.items*128)) require(std::isnan(x),"invalid O");
    for (float x : f.download(f.lse,f.items)) require(std::isnan(x),"invalid LSE");
    f.host[plane*f.width] = 0;
  }
  dense::Shape shape{.rows=d.rows,.heads=d.heads,.sparse_rows=d.sparse};
  rejects([&]{dense::Workspace ws(shape,d.policy,0,f.stream,256);});
  std::cout << "budget, warmup=0, no reuse, stale layout, mask, alias, cancellation, NaN ok\n";
}

template<class T> void write(const fs::path& p, const std::vector<T>& data) {
  std::ofstream f(p, std::ios::binary);
  require(bool(f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T))),"write fixture");
}

void replay(const fs::path& path, const std::string& mode, const std::string& policy, const std::string& dst) {
  SparseShape d{};
  std::ifstream description(path/"description");
  require(bool(description >> d.rows >> d.heads >> d.sparse), "description");
  d.policy = policy == "normal" ? NumericPolicy::normal : policy == "diagnostic" ?
      NumericPolicy::diagnostic : policy == "strict" ? NumericPolicy::strict : throw std::invalid_argument("policy");
  const bool benchmark = mode == "bench" || mode == "rms";
  const bool fixed = mode == "all" || mode == "p20" || mode == "dense";
  require(fixed || mode == "project" || benchmark,"fixture mode");
  const float topk = mode=="all" ? 1.f : .2f;
  gpu::Stream stream = gpu::Stream::create(true);
  Sparse size(d,topk,0,stream);
  if (benchmark) for (int sparse_rows : {0,d.sparse}) {
    const auto begin = Clock::now();
    dense::Workspace ws({.rows=d.rows,.heads=d.heads,.sparse_rows=sparse_rows},d.policy,0,stream);
    const double allocated = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    std::cerr << mode << " sparse_rows=" << sparse_rows << " block_workspace=" << ws.allocated_bytes()
              << " allocation_ms=" << allocated << '\n';
  }
  Fixture f(d,size.state_bytes());
  auto l = layout_for(d);
  if (!fixed) read(path/"table",l.engine_row);
  std::vector<float> raw(f.host.size());
  read(path/"fp",raw);
  for (int r = 0; r < d.rows; ++r) for (int i = 0; i < 3; ++i)
    std::copy_n(raw.data()+(i*d.rows+r)*f.width,f.width,f.host.data()+(3*r+i)*f.width);
  if (mode=="rms") f.transforms();
  auto component = f.component();
  f.upload();
  if (benchmark) {
    plan::Settings options{.variant=plan::Variant::spark};
    dense::Spark spark(options,l,8,2,d.heads,d.policy,0,f.stream);
    spark.bind(f.state,spark.state_bytes());
    std::array<gpu::Event,8> events;
    for (auto& e : events) e = gpu::Event::create(cudaEventDefault);
    std::cerr << mode << " workspace=" << f.bytes << " state=" << spark.state_bytes()
              << " io_arena=" << f.arena.capacity() << '\n';
    for (int i = 0; i < 48; ++i) {
      if (mode=="rms") f.upload();
      gpu::sync_setup(f.stream);
      events[0].record(f.stream);
      const int step = 2 + (i/2)%6;
      const auto start = Clock::now();
      spark.attend({step,8,i%2,2,&l},component,f.qkv,f.scratch,f.bytes,
                   {events[1].get(),events[2].get(),events[3].get(),events[4].get(),events[5].get(),events[6].get()});
      events[7].record(f.stream);
      events[7].sync();
      const auto stop = Clock::now();
      f.finish();
      const double status_ms = std::chrono::duration<double,std::milli>(Clock::now()-stop).count();
      require(!f.result[0],"benchmark admission");
      auto ms = [&](int a, int b) {
        float t = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t,events[a].get(),events[b].get()));
        return t;
      };
      if (i < 4) continue;
      std::cout << mode << ',' << i-4 << ',' << step%2;
      for (int j = 0; j < 7; ++j) std::cout << ',' << ms(j,j+1);
      std::cout << ',' << ms(0,7) << ',' << std::chrono::duration<double,std::milli>(stop-start).count()
                << ',' << status_ms << '\n';
    }
    require(spark.hits()==24 && spark.misses()==24,"benchmark cache");
    return;
  }

  if (mode=="dense") {
    Arena workspace;
    workspace.resize(component.scratch_bytes());
    attend(component,workspace.at(0),workspace.capacity(),f.stream);
    f.finish();
    write(dst+".out",f.download(f.out,f.items*128));
    write(dst+".lse",f.download(f.lse,f.items));
    std::cout << dst << ',' << f.result[0] << ',' << f.result[1] << std::endl;
    return;
  }

  Sparse kernel(d,topk,0,f.stream);
  kernel.bind(l.engine_row,f.state,kernel.state_bytes());
  std::vector<int> perm(d.heads*d.sparse);
  if (fixed) {
    for (int i = 0; i < int(perm.size()); ++i) perm[i] = i%d.sparse;
    CUDA_CHECK(cudaMemcpyAsync(kernel.permutation(),perm.data(),perm.size()*sizeof(int),cudaMemcpyHostToDevice,f.stream));
  }
  kernel.attend(component,f.qkv,f.scratch,f.bytes,fixed);
  f.finish();
  write(dst+".out",f.download(f.out,f.items*128));
  write(dst+".lse",f.download(f.lse,f.items));
  if (!fixed) write(dst+".perm",f.download(kernel.permutation(),perm.size()));
  std::cout << dst << ',' << f.result[0] << ',' << f.result[1] << std::endl;
}
}

int main(int argc, char** argv) {
  try {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode=="--replay") {
      std::string path, kind, policy, output;
      while (std::cin >> path >> kind >> policy >> output) replay(path,kind,policy,output);
    } else {
      if (mode=="--pin-limit") { pin_limit(); return 0; }
      boundaries();
      if (mode=="--boundaries") return 0;
      cache_slots();
      if (mode!="--quick") transforms();
      small(mode=="--quick");
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
