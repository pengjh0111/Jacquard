#pragma once
#include "jq/l0/caps.cuh"
#include <cstdint>
namespace jq::l0 {
#ifdef JQ_CAP_REMOTE_ARRIVE
__device__ __forceinline__ void remote_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(addr)
               : "memory");
}
__device__ __forceinline__ bool cluster_try_wait(uint64_t *bar, unsigned phase) {
  unsigned ready;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
               "p,[%1],%2; selp.u32 %0,1,0,p; }"
               : "=r"(ready)
               : "r"(unsigned(__cvta_generic_to_shared(bar))), "r"(phase)
               : "memory");
  return ready;
}
#endif
} // namespace jq::l0
