#pragma once

#include <cstdint>

namespace jq {
// Logical panel ends and physical bases come from the verified view.
// Shared and packed matrices use their own identity layout.
template <int... Segments> struct ColumnMap {
  bool active = false;
  __device__ __forceinline__ int operator()(int col) const {
    if constexpr (sizeof...(Segments)) {
      constexpr int ranges[] = {Segments...};
      int start = 0;
#pragma unroll
      for (int i = 0; i < int(sizeof...(Segments)); i += 2) {
        if (col < ranges[i])
          return active ? col - start + ranges[i + 1] : col;
        start = ranges[i];
      }
    }
    return col;
  }
};

struct Dense {
  int start;
  __device__ __forceinline__ int row(int n) const { return start + n; }
};

struct CsrPairs {
  int slot0;
  const uint32_t *pairs;
  int k;
  __device__ __forceinline__ int row(int n) const { return pairs[slot0 + n]; }
  __device__ __forceinline__ int token(int n) const { return row(n) / k; }
};

struct CsrTokens {
  CsrPairs pairs;
  __device__ __forceinline__ int row(int n) const { return pairs.token(n); }
  __device__ __forceinline__ int token(int n) const { return row(n); }
};

} // namespace jq
