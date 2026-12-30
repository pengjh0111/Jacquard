#pragma once
#include "jq/l1/program.cuh"
namespace jq::l2::xform {
template <class C, class Map, int Split> struct Finish {
  template <class State, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, State &state, Y y) {
    int lane = threadIdx.x % warpSize;
    int row0 =
        (C::by_rows ? c.group * 64 : 0) + (c.local / warpSize % warpsPerGroup) * 16 + lane / 4;
    int col0 = (y.col + (C::by_rows ? 0 : c.group * C::slice)) / Split + lane % 4 * 2;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      int row = row0 + r * 8;
      if (row >= c.len)
        continue;
      int dst = Y::returning ? c.pairs().row(row) : c.first() + row;
      auto *out = reinterpret_cast<BF16 *>(y.data + int64_t(dst) * Y::stride);
#pragma unroll
      for (int j = 0; j < C::slice / (8 * Split); j++) {
#pragma unroll
        for (int t = 0; t < 2; t++) {
          int i = j * 4 * Split + r * 2 + t;
          float val;
          if constexpr (Split == 2)
            val = Map{}(state.acc[0][i], state.acc[0][i + 4]);
          else
            val = Map{}(state.acc[0][i]);
          out[col0 + j * 8 + t] = BF16(val);
        }
      }
    }
  }
  template <class State, class Table, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, State &state, Table, Y y) {
    run(c, state, y);
  }
};
} // namespace jq::l2::xform
