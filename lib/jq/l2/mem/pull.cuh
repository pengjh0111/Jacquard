#pragma once
#include "jq/l0/bulk.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l1/program.cuh"
namespace jq::l2::mem {
// Rank in the upper bits, pair number in the lower ones.
inline constexpr int originBits = 26;

// One block of routed rows, data and scales together. A warp keeps several rows on the way so that
// one round trip over the link pays for all of them. Rows of an expert are ordered by source rank
// and start with this rank, which keeps the ranks from all reading the same peer.
template <class C, class Map, int Split> struct Pull {
  template <class X, class Table, class Counts, class Y, class Origin>
  __device__ __forceinline__ static void run(Context<C> &c, X x, Table, Counts, Y y,
                                             Origin origin) {
    static_assert(X::stride == Y::stride && C::limit * C::top <= 1ll << originBits);
    constexpr int bytes = X::stride, slot = (bytes + 127) / 128 * 128;
    const int warps = c.workers / warpSize, warp = c.worker / warpSize, lane = c.worker % warpSize;
    const int depth = C::slots / warps;
    auto *barrier = reinterpret_cast<uint64_t *>(c.transit()) + warp;
    auto *stage = c.transit() + 128 + (warp * depth + lane) * slot;
    if (lane == 0) {
      l0::mbar_init(barrier, 1);
      l0::fence_mbar_init();
    }
    __syncwarp();
    unsigned phase = 0;
    for (int first = warp; first < c.len; first += depth * warps, phase ^= 1) {
      const int n = first + lane * warps;
      const bool mine = lane < depth && n < c.len;
      if (mine) {
        const uint32_t *counts = c.counts() + c.expert * C::ranks;
        int i = c.block * C::rows + n, from = c.rank;
        while (i >= int(counts[from])) {
          i -= counts[from];
          from = from + 1 == C::ranks ? 0 : from + 1;
        }
        const uint32_t pair = c.table(c.window, c.expert, from)[i];
        origin.template ptr<uint32_t>()[c.first() + n] = uint32_t(from) << originBits | pair;
        const auto *source = X::peer ? c.windows[from] + X::offset : x.data;
        l0::bulk_in(stage, source + int64_t(pair / C::top) * bytes, bytes, barrier);
      }
      if (lane == 0)
        l0::mbar_arrive_expect_tx(barrier, bytes * min(depth, (c.len - first + warps - 1) / warps));
      __syncwarp();
      l0::mbar_wait_parity(barrier, phase);
      if (mine) {
        l0::bulk_out(y.data + int64_t(c.first() + n) * bytes, stage, bytes);
        l0::bulk_commit();
        l0::bulk_wait();
      }
      __syncwarp();
    }
  }
};
} // namespace jq::l2::mem
