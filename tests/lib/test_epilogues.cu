#include "harness.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include <array>
#include <cmath>

namespace {
constexpr int bm = 64, validM = 57;
using T = cutlass::bfloat16_t;
struct Activate {
  __device__ float operator()(float x, float y) const { return x / (1 + expf(-x)) * y; }
};

__host__ __device__ float accumulator(int row, int token) { return (row - 2 * token - 16) / 32.0f; }

template <int n> __global__ void store(T *swiglu, float *identity) {
  constexpr int validTokens = n - 3;
  auto lane = jq::l2::xform::AccumulatorLane::get();
  float acc[2][n / 2];
  for (int j = 0; j < n / 8; ++j)
    for (int t = 0; t < 2; ++t) {
      for (int s = 0; s < 2; ++s)
        acc[s][4 * j + t] = accumulator(s * bm + lane.row, 8 * j + lane.token + t);
      for (int s = 0; s < 2; ++s)
        acc[s][4 * j + t + 2] = accumulator(s * bm + lane.row + 8, 8 * j + lane.token + t);
    }
  jq::l2::xform::EpiSwiGLUStore<T, bm, n, Activate>::finish(acc, swiglu, bm, jq::Dense{0},
                                                            validTokens, 0);
  jq::l2::xform::EpiStoreF32<bm, n>::run(acc[0], 0, identity, bm, jq::Dense{0}, validTokens, 0,
                                         validM);
}
} // namespace

template <int n> bool test() {
  constexpr int validTokens = n - 3;
  std::array<T, n * bm> swiglu{};
  std::array<float, n * bm> identity{};
  T *dSwiglu;
  float *dIdentity;
  check(cudaMalloc(&dSwiglu, sizeof(swiglu)));
  check(cudaMalloc(&dIdentity, sizeof(identity)));
  check(cudaMemset(dSwiglu, 0, sizeof(swiglu)));
  check(cudaMemset(dIdentity, 0, sizeof(identity)));
  store<n><<<1, jq::threadsPerGroup>>>(dSwiglu, dIdentity);
  check(cudaGetLastError());
  check(cudaMemcpy(swiglu.data(), dSwiglu, sizeof(swiglu), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(identity.data(), dIdentity, sizeof(identity), cudaMemcpyDeviceToHost));
  check(cudaFree(dSwiglu));
  check(cudaFree(dIdentity));
  for (int t = 0; t < n; ++t) {
    for (int m = 0; m < bm; ++m) {
      float expected = t < validTokens && m < validM ? accumulator(m, t) : 0;
      if (identity[t * bm + m] != expected)
        return false;
    }
    for (int m = 0; m < bm; ++m) {
      int gateRow = m / 8 * 16 + m % 8;
      float gate = accumulator(gateRow, t);
      T expected(t < validTokens ? (gate / (1.0f + std::exp(-gate))) * accumulator(gateRow + 8, t)
                                 : 0);
      if (static_cast<float>(swiglu[t * bm + m]) != static_cast<float>(expected))
        return false;
    }
  }
  return true;
}

int main() {
  selectDevice();
  return []<int... N>(std::integer_sequence<int, N...>) { return (test<N>() && ...); }(Templates{})
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
