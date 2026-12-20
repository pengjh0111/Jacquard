#pragma once
#include "jq/l0/fence.cuh"
#include "jq/l1/rows.cuh"

namespace jq::l2::mem {
// Each CTA copies a strided range of vectors within one expert's list.
template <class T>
__device__ __forceinline__ void pack_rows(T *out, const T *x, CsrTokens list, unsigned count,
                                          unsigned ld, unsigned rank, unsigned participants) {
  unsigned chunks = ld * sizeof(T) / sizeof(uint4);
  auto *dest = reinterpret_cast<uint4 *>(out);
  auto *src = reinterpret_cast<const uint4 *>(x);
  for (unsigned i = rank * blockDim.x + threadIdx.x; i < count * chunks;
       i += participants * blockDim.x)
    dest[i] = src[list.row(i / chunks) * chunks + i % chunks];
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
} // namespace jq::l2::mem
