#pragma once

#include <cstdint>

namespace jq::l0 {
// A load the compiler neither hoists nor merges.
__device__ __forceinline__ float ld_f32(const float *address) {
  float result;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(result) : "l"(address));
  return result;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *address) {
  uint32_t result;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(result) : "l"(address) : "memory");
  return result;
}

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t *address) {
  uint32_t result;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(result) : "l"(address) : "memory");
  return result;
}

__device__ __forceinline__ void st_relaxed_sys(uint32_t *address, uint32_t value) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void red_add_relaxed_gpu(uint32_t *address, uint32_t value) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *address, uint32_t value) {
  uint32_t previous;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(previous)
               : "l"(address), "r"(value)
               : "memory");
  return previous;
}
} // namespace jq::l0
