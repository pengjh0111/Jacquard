#pragma once
#include <cuda_runtime.h>
namespace jq::l0 {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ void st_async(unsigned addr, uint4 v, unsigned bar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
               "[%0],{%1,%2,%3,%4},[%5];" ::"r"(addr),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void red_async_inc(unsigned addr, unsigned limit, unsigned bar) {
  asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.inc.u32 "
               "[%0],%1,[%2];" ::"r"(addr),
               "r"(limit), "r"(bar)
               : "memory");
}
#endif
} // namespace jq::l0
