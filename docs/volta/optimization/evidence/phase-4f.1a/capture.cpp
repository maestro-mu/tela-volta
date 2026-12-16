#include <cupti.h>

#include <atomic>

extern void CUPTIAPI module_loaded(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*);
extern std::atomic<bool> write_failed;

extern "C" int capture(int enable) {
  static CUpti_SubscriberHandle subscriber = nullptr;
  if (!enable) return cuptiUnsubscribe(subscriber) != CUPTI_SUCCESS || write_failed.load();
  if (cuptiSubscribe(&subscriber, module_loaded, nullptr) != CUPTI_SUCCESS) return 1;
  return cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED)
         != CUPTI_SUCCESS;
}
