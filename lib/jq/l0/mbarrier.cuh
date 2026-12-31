#pragma once

#include <cstdint>

namespace jq::l0 {
__device__ __forceinline__ void mbar_init(uint64_t *barrier, uint32_t count) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(address), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t *barrier) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(address) : "memory");
}

template <unsigned Count> __device__ __forceinline__ void mbar_arrive_count(uint64_t *barrier) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(address), "n"(Count)
               : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t *barrier, uint32_t bytes) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;"
               :
               : "r"(address), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *barrier, uint32_t bytes) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(address), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ bool mbar_test_wait_parity(uint64_t *barrier, uint32_t phase) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  uint32_t ready;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; "
               "selp.u32 %0, 1, 0, p; }"
               : "=r"(ready)
               : "r"(address), "r"(phase)
               : "memory");
  return ready != 0;
}

__device__ __forceinline__ bool mbar_try_wait_parity(uint64_t *barrier, uint32_t phase) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  uint32_t ready;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
               "selp.u32 %0, 1, 0, p; }"
               : "=r"(ready)
               : "r"(address), "r"(phase)
               : "memory");
  return ready != 0;
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t *barrier, uint32_t phase) {
  while (!mbar_try_wait_parity(barrier, phase)) {
  }
}

__device__ __forceinline__ void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
} // namespace jq::l0
