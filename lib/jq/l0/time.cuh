#pragma once

#include <cstdint>

namespace jq::l0 {
__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t time;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
  return time;
}
} // namespace jq::l0
