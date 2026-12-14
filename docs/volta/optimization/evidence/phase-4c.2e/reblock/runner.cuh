#pragma once
#include "project.cuh"
#include "owner.h"

namespace rb {
const char* option(const char* name, const char* fallback) {
  auto x = std::getenv(name);
  return x ? x : fallback;
}

void validate(std::vector<int> a) {
  std::sort(a.begin(), a.end());
  for (int i = 0; i < int(a.size()); ++i)
    if (a[i] != i) throw std::invalid_argument("invalid static mapping");
}

int checked_sparse(int sparse) {
  if (sparse < 64 || sparse > 30950) throw std::invalid_argument("unsupported sparse shape");
  return sparse;
}

bool use_fp32() {
  const std::string value = option("PROJECTION","64");
  if (value != "32" && value != "64") throw std::invalid_argument("projection precision");
  return value == "32";
}

struct Runner {
  int rows, h, s, count, items, size;
  bool fp32 = use_fp32();
  std::string mode = option("CACHE","off");
  bool fixed = mode == "fixed";
  Tree tree;
  Handle handle;
  Owner owner;
  Buffer<int> table, samples, perm, temp, map, inverse, fail, lookup, slots, weights;
  Buffer<Node> nodes;
  Buffer<float> engine, rounded, output, ln;
  Buffer<double> x, g, l, ridge, projected, norm, dir, score;
  std::array<Event, 40> time;
  std::unique_ptr<SlotCache> cache;
  int end = 0;
  bool hit = false;
  int block = 0;

  Runner(int n, int heads, int sparse, const std::string& path, const float* input, bool dump)
      : rows(n), h(heads), s(checked_sparse(sparse)), count(s/64), items(h*rows), size(h*s),
        tree(count), owner{0,1,1,1,1,1,fp32?32:64,h,s,2,{}},
        table(n), samples(std::max(count,1)), perm(size), temp(size), map(items), inverse(items),
        fail(1), lookup(tree.lookup.size()+1), slots(h*count*32), weights(h*count*32),
        nodes(tree.flat.size()+1), engine(3*items*128), rounded(fp32 ? h*16384 : 1),
        output(items*128), ln(items), x(h*count*128), g(h*16384), l(h*16384), ridge(h),
        projected(size*128/(fp32 ? 2 : 1)), norm(size), dir(h*count*128),
        score(size*(dump ? tree.start.size() : 1)) {
    if (tree.start.size() > 10) throw std::runtime_error("unsupported depth");
    if (dump) check(cudaMemset(score.ptr,0,score.bytes));
    engine.upload(input);
    owner.engine = read_exact<int>(path+"table", rows);
    validate(owner.engine);
    table.upload(owner.engine.data());
    samples.upload(hilbert_samples({1,1,s}).data());
    tree.lookup.push_back(0);
    tree.flat.push_back({});
    lookup.upload(tree.lookup.data());
    nodes.upload(tree.flat.data());
    if (fixed) {
      auto a = read_exact<int>(path+"fixed", size);
      for (int i = 0; i < h; ++i) validate({a.begin()+i*s, a.begin()+(i+1)*s});
      perm.upload(a.data());
    } else if (mode != "off") {
      if (mode != "direct" && mode != "stage") throw std::runtime_error("cache mode");
      cache = std::make_unique<SlotCache>(owner, mode == "stage");
      if (!cache->bytes()) throw std::runtime_error("cache disabled");
    }
    size_t free, total;
    check(cudaMemGetInfo(&free,&total));
    std::cerr << "reblock free=" << free << " pinned=" << (cache ? cache->bytes() : 0)
              << " projection=" << projected.bytes << " scratch="
              << (x.bytes+g.bytes+l.bytes+ridge.bytes+projected.bytes+norm.bytes+slots.bytes+weights.bytes+
                  lookup.bytes+nodes.bytes+dir.bytes+score.bytes+temp.bytes+rounded.bytes)
              << " map=" << map.bytes+inverse.bytes+perm.bytes+samples.bytes+table.bytes+fail.bytes
              << " engine_io=" << engine.bytes+output.bytes+ln.bytes << '\n';
  }

  template<class T>
  void compute(T* k, T* p, bool dump) {
    const double scale = 1./count, zero = 0.;
    time[1].record();
    sample_q<<<dim3(count,h),128>>>(engine.ptr,table.ptr,samples.ptr,count,x.ptr,fail.ptr);
    check(cudaGetLastError());
    time[2].record();
    center_q<<<dim3(4,h),256>>>(x.ptr,count);
    check(cudaGetLastError());
    blas(cublasDgemmStridedBatched(handle.value,CUBLAS_OP_N,CUBLAS_OP_T,128,128,count,
         &scale,x.ptr,128,128*count,x.ptr,128,128*count,&zero,g.ptr,128,16384,h));
    time[3].record();
    cholesky<<<h,512>>>(g.ptr,l.ptr,ridge.ptr,fail.ptr);
    check(cudaGetLastError());
    time[4].record();
    pack_k<<<dim3(s,h),128>>>(engine.ptr+items*128,table.ptr,k,fail.ptr);
    check(cudaGetLastError());
    time[5].record();
    project(handle.value,s,h,l.ptr,rounded.ptr,k,p);
    time[6].record();
    const dim3 grid((s+7)/8,h);
    // Choose parity so that the last child scatter writes directly to perm.
    int* a = tree.start.size()%2 ? perm.ptr : temp.ptr;
    int* b = a == perm.ptr ? temp.ptr : perm.ptr;
    norms<<<grid,256>>>(p,norm.ptr,b,s,fail.ptr);
    check(cudaGetLastError());
    time[7].record();
    route<true><<<dim3(1,h),256>>>(nullptr,s,norm.ptr,b,a);
    check(cudaGetLastError());
    if (s%64 && tree.start.size() > 1) {
      check(cudaMemcpy2DAsync(b+count*64,s*4,a+count*64,s*4,(s%64)*4,h,cudaMemcpyDeviceToDevice));
    }
    time[8].record();
    int clock = 8;
    for (int i = 0; i+1 < int(tree.start.size()); ++i) {
      dim3 groups(tree.start[i+1]-tree.start[i],h);
      const Node* layer = nodes.ptr+tree.start[i];
      double* keys = score.ptr+(dump ? i*size : 0);
      landmarks<<<groups,256>>>(layer,s,a,p,norm.ptr,slots.ptr,weights.ptr,dir.ptr);
      check(cudaGetLastError());
      time[++clock].record();
      row_scores<<<grid,256>>>(nodes.ptr,lookup.ptr+i*count,a,p,norm.ptr,dir.ptr,s,keys,fail.ptr);
      check(cudaGetLastError());
      time[++clock].record();
      route<false><<<groups,256>>>(layer,s,keys,a,b);
      check(cudaGetLastError());
      time[++clock].record();
      std::swap(a,b);
    }
    end = clock;
    if (a != perm.ptr) throw std::logic_error("tree parity");
  }

  void begin(float* fp, int iteration, bool dump) {
    time[0].record();
    check(cudaMemsetAsync(fail.ptr,0,fail.bytes));
    block = iteration%2;
    const int step = 2+(iteration/2)%6;
    hit = cache && cache->get(owner,block,step,8,2,perm.ptr);
    if (!hit && !fixed) {
      // The packed FP32 input is dead until gather. Borrow it for the K matrix.
      if (fp32) compute(fp,reinterpret_cast<float*>(projected.ptr),dump);
      else compute(reinterpret_cast<double*>(fp),projected.ptr,dump);
      if (cache) cache->put(owner,block,step,8,2,perm.ptr);
    }
    time[36].record();
    check(cudaMemsetAsync(inverse.ptr,0xff,inverse.bytes));
    mapping<<<dim3((rows+255)/256,h),256>>>(rows,s,table.ptr,perm.ptr,map.ptr,inverse.ptr,fail.ptr);
    check(cudaGetLastError());
    time[37].record();
    gather<<<dim3(rows,h),128>>>(engine.ptr,map.ptr,fp);
    check(cudaGetLastError());
    time[38].record();
  }

  void finish(float* y, float* lse, unsigned* admission) {
    scatter<<<dim3(rows,h),128>>>(inverse.ptr,y,lse,output.ptr,ln.ptr,fail.ptr,admission);
    check(cudaGetLastError());
    time[39].record();
  }

  void report(int run, const std::string& path, bool dump, const Event& done) {
    int error = 0;
    check(cudaMemcpy(&error,fail.ptr,sizeof(int),cudaMemcpyDeviceToHost));
    if (error) {
      if (cache) cache->cancel();
      throw std::runtime_error("invalid Reblock arithmetic or mapping");
    }
    if (dump) {
      samples.save(path+"sample");
      map.save(path+"map");
      inverse.save(path+"inverse");
      perm.save(path+"perm");
      output.save(path+"engine_y");
      ln.save(path+"engine_lse");
      if (!hit && !fixed) {
        g.save(path+"gram");
        ridge.save(path+"ridge");
        l.save(path+"factor");
        projected.save(path+"projected");
        norm.save(path+"norm");
        score.save(path+"score");
      }
    }
    if (run < 0) return;
    auto ms = [&](int a, int b) { return elapsed(time[a],time[b]); };
    std::cerr << "timing," << mode << ',' << (fp32 ? 32 : 64) << ',' << run << ',' << block << ','
              << hit << ',' << ms(0,36) << ',' << ms(36,37) << ',' << ms(37,38)
              << ',' << elapsed(done,time[39]) << ',' << ms(0,39);
    for (int i = 1; i < 35; ++i)
      std::cerr << ',' << ((!hit && !fixed && i < end) ? ms(i,i+1) : 0.f);
    std::cerr << '\n';
  }
};
}  // namespace rb
