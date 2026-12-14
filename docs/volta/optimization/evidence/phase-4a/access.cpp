// Distinguish a driver counter restriction from a failure of legacy nvprof metrics.
#include <cuda.h>
#include <cupti.h>
#include <cupti_profiler_target.h>
#include <cupti_range_profiler.h>
#include <cstdio>

int main() {
  CUcontext context = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&context, 0) != CUDA_SUCCESS) return 1;
  if (cuCtxSetCurrent(context) != CUDA_SUCCESS) return 1;
  CUpti_Profiler_Initialize_Params init{CUpti_Profiler_Initialize_Params_STRUCT_SIZE, nullptr};
  const auto initialized = cuptiProfilerInitialize(&init);
  std::printf("cuptiProfilerInitialize: %d\n", int(initialized));
  CUpti_Profiler_GetCounterAvailability_Params params{CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE,
                                                     nullptr, context, 0, nullptr};
  const auto available = cuptiProfilerGetCounterAvailability(&params);
  const char* detail = nullptr;
  cuptiGetResultString(available, &detail);
  std::printf("cuptiProfilerGetCounterAvailability: %d %s\n", int(available), detail ? detail : "unknown");
  CUpti_RangeProfiler_Enable_Params enable{CUpti_RangeProfiler_Enable_Params_STRUCT_SIZE, nullptr, context, nullptr};
  const auto result = cuptiRangeProfilerEnable(&enable);
  const char* message = nullptr;
  cuptiGetResultString(result, &message);
  std::printf("cuptiRangeProfilerEnable: %d %s\n", int(result), message ? message : "unknown");
  bool valid = result == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES;
  if (result == CUPTI_SUCCESS) {
    CUpti_RangeProfiler_Disable_Params disable{CUpti_RangeProfiler_Disable_Params_STRUCT_SIZE, nullptr,
                                              enable.pRangeProfilerObject};
    valid = cuptiRangeProfilerDisable(&disable) == CUPTI_SUCCESS;
  }
  CUpti_Profiler_DeInitialize_Params end{CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE, nullptr};
  if (initialized == CUPTI_SUCCESS) cuptiProfilerDeInitialize(&end);
  return cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS && valid ? 0 : 1;
}
