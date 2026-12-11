#include "harness.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include <array>
#include <cmath>

namespace {
constexpr int bm = 64, n = 8, validTokens = 5, validM = 57;
using T = cutlass::bfloat16_t;

__host__ __device__ float accumulator(int row, int token) { return (row - 2 * token - 16) / 32.0f; }

__global__ void store(T *swiglu, float *identity) {
  auto lane = jq::l2::xform::AccumulatorLane::get();
  float acc[n / 2];
  for (int t = 0; t < 2; ++t) {
    acc[t] = accumulator(lane.row, lane.token + t);
    acc[t + 2] = accumulator(lane.row + 8, lane.token + t);
  }
  jq::l2::xform::EpiSwiGLUStore<T, bm, n>::run(acc, 0, swiglu, bm / 2, jq::Dense{0}, validTokens,
                                               0);
  jq::l2::xform::EpiStoreF32<bm, n>::run(acc, 0, identity, bm, jq::Dense{0}, validTokens, 0,
                                         validM);
}
} // namespace

int main() {
  selectDevice();
  std::array<T, n * bm / 2> swiglu{};
  std::array<float, n * bm> identity{};
  T *dSwiglu;
  float *dIdentity;
  check(cudaMalloc(&dSwiglu, sizeof(swiglu)));
  check(cudaMalloc(&dIdentity, sizeof(identity)));
  check(cudaMemset(dSwiglu, 0, sizeof(swiglu)));
  check(cudaMemset(dIdentity, 0, sizeof(identity)));
  store<<<1, jq::threadsPerGroup>>>(dSwiglu, dIdentity);
  check(cudaGetLastError());
  check(cudaMemcpy(swiglu.data(), dSwiglu, sizeof(swiglu), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(identity.data(), dIdentity, sizeof(identity), cudaMemcpyDeviceToHost));
  check(cudaFree(dSwiglu));
  check(cudaFree(dIdentity));
  for (int t = 0; t < n; ++t) {
    for (int m = 0; m < bm; ++m) {
      float expected = t < validTokens && m < validM ? accumulator(m, t) : 0;
      if (identity[t * bm + m] != expected)
        return EXIT_FAILURE;
    }
    for (int m = 0; m < bm / 2; ++m) {
      int gateRow = m / 8 * 16 + m % 8;
      float gate = accumulator(gateRow, t);
      T expected(t < validTokens ? (gate / (1.0f + std::exp(-gate))) * accumulator(gateRow + 8, t)
                                 : 0);
      if (static_cast<float>(swiglu[t * (bm / 2) + m]) != static_cast<float>(expected))
        return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}
