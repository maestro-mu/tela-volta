#include "owner.h"
#include <cstdio>
#include <cstring>
#include <numeric>

namespace {
std::size_t inject = 0;
int injected = 0;
void require(bool ok) {
  if (!ok) throw std::runtime_error("cache invariant");
}
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Storage {
  int* ptr{};
  explicit Storage(int elements) { check(cudaMalloc(&ptr, elements*sizeof(int))); }
  ~Storage() { cudaFree(ptr); }
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;
};

struct Stamp {
  cudaEvent_t event{};
  Stamp() { check(cudaEventCreate(&event)); }
  ~Stamp() { cudaEventDestroy(event); }
  Stamp(const Stamp&) = delete;
  Stamp& operator=(const Stamp&) = delete;
  void mark() { check(cudaEventRecord(event)); }
  float since(const Stamp& a) const {
    float result = 0;
    check(cudaEventSynchronize(event));
    check(cudaEventElapsedTime(&result,a.event,event));
    return result;
  }
};

__global__ void pattern(int* values, int rows, int step, int block, bool verify, int* errors) {
  const int i = blockIdx.x*256+threadIdx.x, h = blockIdx.y;
  if (i >= rows) return;
  const int v = (i+17*h+29*block+step)%rows;
  if (!verify) values[h*rows+i] = v;
  else if (values[h*rows+i] != v) atomicAdd(errors, 1);
}

void sequence(const rb::Owner& o, bool stage, int* perm, int* errors, bool fallback) {
  const int n = o.sparse;
  Stamp a,b;
  rb::SlotCache cache(o,stage);
  require(cache.bytes() >= std::size_t(o.blocks)*n*o.heads*4);
  const dim3 grid((n+255)/256,o.heads);
  int hits = 0, stores = 0;
  for (int step = 2; step < 8; ++step) {
    for (int block = 0; block < o.blocks; ++block) {
      check(cudaMemsetAsync(perm,0xff,n*o.heads*4));
      a.mark();
      bool hit = cache.get(o,block,step,8,2,perm);
      b.mark();
      require(hit == (step%2 == 1));
      if (hit) {
        pattern<<<grid,256>>>(perm,n,step-1,block,true,errors);
        ++hits;
      } else {
        pattern<<<grid,256>>>(perm,n,step,block,false,errors);
        a.mark();
        cache.put(o,block,step,8,2,perm);
        // Isolate D2H on the compute timeline. Do not drain the next prefetch.
        require(!cache.get(o,block,step,8,2,perm));
        b.mark();
        ++stores;
      }
      const auto ms = b.since(a);
      std::printf("%s,%d,%d,%d,%zu,%.7f\n",fallback ? "fallback" : stage ? "stage" : "direct",
                  step,block,hit,cache.bytes(),ms);
    }
  }
  require(hits == 3*o.blocks && stores == hits);
  cache.drain();
  int bad = -1;
  check(cudaMemcpy(&bad,errors,sizeof(int),cudaMemcpyDeviceToHost));
  require(bad == 0);
  std::fprintf(stderr,"cache sequence blocks=%d stores=%d hits=%d mismatches=%d\n",o.blocks,stores,hits,bad);
}

void lifecycle(rb::Owner key, int* perm) {
  for (int i = 0; i < 11; ++i) {
    rb::SlotCache cache(key,true);
    auto other = key;
    switch (i) {
      case 0: ++other.device; break;
      case 1: ++other.request; break;
      case 2: ++other.model; break;
      case 3: ++other.weights; break;
      case 4: ++other.attempt; break;
      case 5: ++other.layout; break;
      case 6: ++other.method; break;
      case 7: ++other.heads; break;
      case 8: ++other.sparse; break;
      case 9: ++other.blocks; break;
      case 10: std::swap(other.engine[0],other.engine[1]); break;
    }
    require(!cache.get(key,0,0,8,0,perm) && !cache.get(key,0,2,8,2,perm));
    cache.put(key,0,2,8,2,perm);
    require(!cache.get(key,1,3,8,2,perm) && !cache.get(key,0,4,8,2,perm));
    if (i%2) cache.put(other,0,2,8,2,perm);
    require(!cache.get(other,0,3,8,2,perm) && !cache.get(key,0,3,8,2,perm));
    require(cache.bytes() == 0);
  }
  for (int attempt = 0; attempt < 3; ++attempt) {
    ++key.attempt;
    rb::SlotCache cache(key,true);
    require(!cache.get(key,0,3,8,2,perm));
    cache.put(key,0,2,8,2,perm);
    cache.put(key,1,2,8,2,perm);
    if (attempt) require(cache.get(key,0,3,8,2,perm));
    cache.cancel();
    require(!cache.get(key,0,3,8,2,perm));
  }
  std::fprintf(stderr,"ownership changes=11 cancel/retry/replan=3 PASS\n");
}
}  // namespace

extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
  if (inject && inject == bytes) {
    inject = 0;
    ++injected;
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return __real_cudaMalloc(ptr,bytes);
}

int main(int argc, char** argv) try {
  rb::Owner full{0,1,1,1,1,1,64,56,30240,50,{}};
  full.engine.resize(30950);
  std::iota(full.engine.begin(),full.engine.end(),0);
  rb::Owner small{0,1,1,1,1,1,64,2,133,2,{0,1}};
  auto base = tela::Pinned::total_pinned_bytes();
  if (argc == 2 && std::strcmp(argv[1],"limited") == 0) {
    rb::SlotCache cache(full,true);
    require(!cache.bytes() && !cache.get(full,0,3,8,2,nullptr));
    std::fprintf(stderr,"pinned limit disabled PASS\n");
    return 0;
  }
  const auto& o = argc == 2 ? small : full;
  Storage values(o.heads*o.sparse), errors(1);
  check(cudaMemset(errors.ptr,0,sizeof(int)));
  std::puts("mode,step,block,hit,pinned,ms");
  sequence(o,false,values.ptr,errors.ptr,false);
  sequence(o,true,values.ptr,errors.ptr,false);
  lifecycle(small,values.ptr);
  inject = small.sparse*small.heads*sizeof(int);
  sequence(small,true,values.ptr,errors.ptr,true);
  require(injected == 1 && tela::Pinned::total_pinned_bytes() == base);
  std::fprintf(stderr,"stage allocation failure -> direct PASS, pinned restored\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr,"%s\n",e.what());
  return 1;
}
