#pragma once
namespace jq::l0 {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ void launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void wait_dependency() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ bool elect(unsigned mask) {
  unsigned chosen;
  asm volatile("{.reg .pred p; elect.sync _|p,%1; selp.u32 %0,1,0,p;}" : "=r"(chosen) : "r"(mask));
  return chosen;
}
#endif
} // namespace jq::l0
