#pragma once
#include <cstdint>
namespace jq::l0 {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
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
