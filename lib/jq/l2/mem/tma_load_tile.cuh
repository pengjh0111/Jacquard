#pragma once

#include "jq/l0/tma.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mem {
template <class T, int BM, int BK> struct TmaLoadTile {
  static constexpr reg::OpTraits kTraits{
      .name = "tma_load_tile",
      .cls = "mem",
      .role = "memory",
      .header = "jq/l2/mem/tma_load_tile.cuh",
      .cpp = "jq::l2::mem::TmaLoadTile",
      .requirements = R"json({"copy.tma":true})json",
      .params = R"json({"T":["bf16","f16"],"BM":[64,128,192,256],"BK_bytes":[128]})json",
      .stream = "weights",
      .implements = "jq_tile.load_w",
      .templ = "T,BM,BK",
      .fill = "tma"};

  __device__ __forceinline__ static void issue(void *slot, const CUtensorMap *map,
                                               uint64_t *barrier, int row0, int kb) {
    l0::tma_load_2d(slot, map, barrier, kb * BK, row0);
  }
};
} // namespace jq::l2::mem
