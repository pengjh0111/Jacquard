#pragma once

#include <cstdint>

namespace jq::l0 {
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *address) {
  uint32_t result;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(result) : "l"(address) : "memory");
  return result;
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
