// Link this only to the independent one-GEMM test. The helper header stays in the installed CUDA SDK.
#include "symbols.h"
#include "kernels/linear/blas.h"
#include <range_profiling.h>

using Gemm = tela::linear::DenseGemm;
void product(const Gemm&, cudaStream_t) asm("__real_" SYMBOL_gemm);
void measure(const Gemm&, cudaStream_t) asm("__wrap_" SYMBOL_gemm);

void measure(const Gemm& g, cudaStream_t stream) {
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) throw std::runtime_error("missing CUDA context");
  std::vector<const char*> metrics{"sm__ctas_launched.sum"};
  std::cout << "QKV " << g.m << ' ' << g.n << ' ' << g.k << " metric=" << metrics.front() << std::endl;
  RangeProfilerConfig config{4, 1, 1};
  RangeProfilerTarget target(context, config);
  CuptiProfilerHost host;
  std::string chip;
  std::vector<std::uint8_t> available, image, data;
  CUPTI_API_CALL(target.GetChipName(0, chip));
  CUPTI_API_CALL(target.GetCounterAvailabilityImage(context, available));
  host.SetUp(chip, available);
  CUPTI_API_CALL(host.CreateConfigImage(metrics, image));
  CUPTI_API_CALL(target.EnableRangeProfiler());
  CUPTI_API_CALL(target.CreateCounterDataImage(metrics, data));
  CUPTI_API_CALL(target.SetConfig(CUPTI_AutoRange, CUPTI_KernelReplay, image, data));
  CUPTI_API_CALL(target.StartRangeProfiler());
  product(g, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("GEMM synchronization failed");
  CUPTI_API_CALL(target.StopRangeProfiler());
  CUPTI_API_CALL(target.DecodeCounterData());
  size_t count = 0;
  CUPTI_API_CALL(host.GetNumOfRanges(data, count));
  if (!target.IsAllPassSubmitted() || count != 1) throw std::runtime_error("incomplete CUPTI measurement");
  CUPTI_API_CALL(host.EvaluateCounterData(0, metrics, data));
  host.PrintProfilerRanges();
  CUPTI_API_CALL(target.DisableRangeProfiler());
  host.TearDown();
}
