#pragma once
#include <cuda_runtime.h>
namespace jq::l0 {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ void red_cluster(unsigned addr, float f) {
  asm volatile("red.relaxed.cluster.shared::cluster.add.f32 [%0],%1;" ::"r"(addr), "f"(f)
               : "memory");
}
__device__ __forceinline__ void red_vector(float *ptr, float4 f) {
  asm volatile("red.global.add.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(ptr), "f"(f.x), "f"(f.y), "f"(f.z),
               "f"(f.w)
               : "memory");
}
__device__ __forceinline__ void st_release_gpu(unsigned *flag, unsigned value) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(flag), "r"(value) : "memory");
}
__device__ __forceinline__ unsigned atom_add_relaxed_gpu(unsigned *ptr, unsigned value) {
  unsigned old;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0,[%1],%2;"
               : "=r"(old)
               : "l"(ptr), "r"(value)
               : "memory");
  return old;
}
#endif
} // namespace jq::l0
