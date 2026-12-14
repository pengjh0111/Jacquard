#pragma once
#include "jq/l0/caps.cuh"
#include <cstdint>
#include <cuda_runtime.h>
namespace jq::l0 {
#ifdef JQ_CAP_BULK
__device__ __forceinline__ void bulk_in(void *dst, const void *src, unsigned n, uint64_t *bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(
          unsigned(__cvta_generic_to_shared(dst))),
      "l"(src), "r"(n), "r"(unsigned(__cvta_generic_to_shared(bar)))
      : "memory");
}
__device__ __forceinline__ void bulk_peer(unsigned dst, const void *src, unsigned n, unsigned bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::
          "r"(dst),
      "r"(unsigned(__cvta_generic_to_shared(src))), "r"(n), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void bulk_out(void *dst, const void *src, unsigned n) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0],[%1],%2;" ::"l"(dst),
               "r"(unsigned(__cvta_generic_to_shared(src))), "r"(n)
               : "memory");
}
__device__ __forceinline__ void bulk_add(float *dst, const float *src, unsigned n) {
  asm volatile(
      "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0],[%1],%2;" ::"l"(dst),
      "r"(unsigned(__cvta_generic_to_shared(src))), "r"(n)
      : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ void bulk_wait() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void prefetch_l2(const void *src, unsigned n) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(src), "r"(n) : "memory");
}
#if defined(JQ_CAP_CACHE_HINT) && defined(JQ_CAP_BULK_PREFETCH)
__device__ __forceinline__ void prefetch_l2_hint(const void *src, unsigned n, uint64_t policy) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0],%1,%2;" ::"l"(src), "r"(n),
               "l"(policy)
               : "memory");
}
#endif
__device__ __forceinline__ unsigned ld_cg(const unsigned *p) {
  unsigned v;
  asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_global(const void *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void st_global(void *p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0],{%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 ld_shared(const void *p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(unsigned(__cvta_generic_to_shared(p)))
               : "memory");
  return v;
}
__device__ __forceinline__ void st_shared(void *p, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};" ::"r"(unsigned(__cvta_generic_to_shared(p))),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
#endif
} // namespace jq::l0
