#pragma once
#include "jq/l1/counters.cuh"
#include "jq/l1/rows.cuh"
namespace jq::l1 {
// Each consumer group owns consecutive output columns across all map inputs.
template <int Slice, int Split> struct PackedRows {
  int start, part;
  __device__ __forceinline__ int row(int n) const {
    return start + (n / Slice * Split + part) * Slice + n % Slice;
  }
};

template <int Experts, int Height> struct Tiles {
  int index, expert, block, col, len;
  __device__ __forceinline__ explicit Tiles(int first) : index(first), expert(0) {}
  // Keep the remainder on crossing a projection boundary.
  template <int Columns> __device__ __forceinline__ bool next(const uint32_t *counts, int stride) {
    while (expert < Experts) {
      int n = counts[expert], size = ((n + Height - 1) / Height) * Columns;
      if (index < size) {
        block = index / Columns;
        col = index % Columns;
        len = min(Height, n - block * Height);
        index += stride;
        return true;
      }
      index -= size;
      ++expert;
    }
    expert = 0;
    return false;
  }
  __device__ __forceinline__ CsrPairs pairs(const uint32_t *table, int capacity, int k) const {
    return {expert * capacity + block * Height, table, k};
  }
  __device__ __forceinline__ int event(int blocks, int columns, int c) const {
    return (expert * blocks + block) * columns + c;
  }
};
__device__ __forceinline__ void phaseBarrier(uint32_t *counter) {
  __syncthreads();
  if (!threadIdx.x) {
    Counters c{counter};
    c.arrive_last(0, 1, gridDim.x);
    while (!c.ready(0, gridDim.x)) {
    }
  }
  __syncthreads();
}
} // namespace jq::l1
