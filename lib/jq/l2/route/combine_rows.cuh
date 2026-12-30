#pragma once
#include <cstdint>
namespace jq::l2::route {
template <class T, int Hidden, int K> struct CombineRows {
  __device__ __forceinline__ static void run(const float *slots, const float *weights, T *out,
                                             int tokens, int worker, int workers) {
    for (int i = blockIdx.x * workers + worker; i < tokens * Hidden; i += gridDim.x * workers) {
      int base = i / Hidden * K;
      float value = 0;
      for (int j = 0; j < K; ++j)
        value += weights[base + j] * slots[int64_t(base + j) * Hidden + i % Hidden];
      out[i] = T(value);
    }
  }
};
} // namespace jq::l2::route
