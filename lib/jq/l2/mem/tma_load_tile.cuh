#pragma once

#include "jq/l0/tma.cuh"

namespace jq::l2::mem {
template <class T, int BM, int BK> struct TmaLoadTile {
  __device__ __forceinline__ static void issue(void *slot, const CUtensorMap *map,
                                               uint64_t *barrier, int row0, int kb) {
    l0::tma_load_2d(slot, map, barrier, kb * BK, row0);
  }
};
} // namespace jq::l2::mem
