#pragma once

namespace jq {
inline constexpr int copyChunkBytes = 16;
inline constexpr int swizzleSpanBytes = 128;
inline constexpr int swizzleRows = 8;

__host__ __device__ constexpr int sw128_offset(int row, int chunk16) {
  return row * swizzleSpanBytes + ((chunk16 ^ (row & (swizzleRows - 1))) * copyChunkBytes);
}
} // namespace jq
