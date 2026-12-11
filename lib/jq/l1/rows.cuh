#pragma once

#include <cstdint>

namespace jq {
struct Dense {
  int start;
  __device__ __forceinline__ int row(int n) const { return start + n; }
};

struct CsrSlots {
  int slot0;
  __device__ __forceinline__ int row(int n) const { return slot0 + n; }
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

struct SharedRows {
  int base, start;
  __device__ __forceinline__ int row(int n) const { return base + start + n; }
};
} // namespace jq
