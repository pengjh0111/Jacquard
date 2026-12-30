#pragma once
#include <cstdint>
namespace jq::l1 {
// Preserve the remainder across iteration groups. Padded blocks share a dense index.
template <int Experts, int Height> struct Tiles {
  int index, expert = 0, block = 0, col = 0, len = 0, start = 0;
  __device__ __forceinline__ explicit Tiles(int first) : index(first) {}
  template <int Columns, int Ranks = 1, bool Routed = true>
  __device__ __forceinline__ bool next(const uint32_t *counts, int stride, int tokens = 0) {
    while (expert < (Routed ? Experts : 1)) {
      int n = tokens;
      if constexpr (Routed) {
        n = 0;
#pragma unroll
        for (int r = 0; r < Ranks; r++)
          n += counts[expert * Ranks + r];
      }
      int size = (n + Height - 1) / Height;
      if (index < size * Columns) {
        block = index / Columns;
        col = index % Columns;
        len = min(Height, n - block * Height);
        index += stride;
        return true;
      }
      index -= size * Columns;
      start += size;
      ++expert;
    }
    expert = start = 0;
    return false;
  }
  __device__ __forceinline__ int first() const { return (start + block) * Height; }
};
} // namespace jq::l1
