#pragma once
#include "jq/l0/time.cuh"

namespace jq::timing {
// The first nine words per CTA retain the production timestamp ABI.
// Each warp leader owns one disjoint stream. A count beyond capacity
// invalidates the sample, even though the buffer remains bounded.
constexpr unsigned capacity = 65536;
struct Record {
  uint64_t ns;
  unsigned code, value;
};
struct Stream {
  Record *records;
  unsigned count;
};
__device__ __forceinline__ Stream &stream() {
  __shared__ Stream streams[32];
  return streams[threadIdx.x / warpSize];
}
__device__ __forceinline__ void init(uint64_t *base) {
  if (!(threadIdx.x % warpSize)) {
    auto i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    auto ptr = reinterpret_cast<Record *>(base + 9 * gridDim.x) + i * (capacity + 1);
    stream() = {ptr, 0};
    ptr->code = 0;
  }
}
__device__ __forceinline__ void mark(unsigned code, unsigned value = 0, uint64_t ns = 0) {
  if (!(threadIdx.x % warpSize)) {
    auto &s = stream();
    auto slot = ++s.count;
    auto time = ns ? ns : l0::globaltimer_ns();
    if (slot <= capacity)
      s.records[slot] = {time, code, value};
    s.records->code = slot;
  }
}
__device__ __forceinline__ void cta(unsigned code, unsigned value = 0) {
  if (!threadIdx.x)
    mark(code, value);
}
} // namespace jq::timing
