#include "harness.cuh"
#include "jq/l2/route/combine_rows.cuh"
#include <array>
#include <cmath>

namespace {
using T = cutlass::bfloat16_t;
constexpr int bucket = 4, valid = 3, hidden = 64, k = 3, sharedBase = bucket * k;

__global__ void combine(const float *staging, const int32_t *ids, const float *weights,
                        uint32_t *counters, T *out, bool shared) {
  jq::l2::route::CombineRows<T>::run(staging, ids, weights, out, threadIdx.x / jq::warpSize, bucket,
                                     valid, hidden, k, 1, shared ? sharedBase : -1,
                                     jq::l1::Counters{counters}, 0);
}
} // namespace

int main() {
  selectDevice();
  std::array<float, (sharedBase + bucket) * hidden> staging;
  std::array<float, bucket * k> weights;
  std::array<int32_t, bucket * k> ids;
  std::array<uint32_t, bucket> counters;
  std::array<T, bucket * hidden> output;
  for (int i = 0; i < static_cast<int>(staging.size()); ++i)
    staging[i] = (i * 7 % 43 - 21) / 16.0f;
  for (int i = 0; i < bucket * k; ++i) {
    weights[i] = i * 0.13f;
    ids[i] = i % 5 == 0 ? -1 : i % k;
  }
  counters.fill(k + 1);
  float *dStaging, *dWeights;
  int32_t *dIds;
  uint32_t *dCounters;
  T *out;
  check(cudaMalloc(&dStaging, sizeof(staging)));
  check(cudaMalloc(&dWeights, sizeof(weights)));
  check(cudaMalloc(&dIds, sizeof(ids)));
  check(cudaMalloc(&dCounters, sizeof(counters)));
  check(cudaMalloc(&out, sizeof(output)));
  check(cudaMemcpy(dStaging, staging.data(), sizeof(staging), cudaMemcpyHostToDevice));
  check(cudaMemcpy(dWeights, weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
  check(cudaMemcpy(dIds, ids.data(), sizeof(ids), cudaMemcpyHostToDevice));
  check(cudaMemcpy(dCounters, counters.data(), sizeof(counters), cudaMemcpyHostToDevice));
  for (bool shared : {false, true}) {
    combine<<<1, bucket * jq::warpSize>>>(dStaging, dIds, dWeights, dCounters, out, shared);
    check(cudaGetLastError());
    check(cudaMemcpy(output.data(), out, sizeof(output), cudaMemcpyDeviceToHost));
    for (int b = 0; b < bucket; ++b) {
      for (int h = 0; h < hidden; ++h) {
        float expected = 0;
        if (b < valid) {
          for (int j = 0; j < k; ++j) {
            int p = b * k + j;
            if (ids[p] >= 0)
              expected = std::fma(weights[p], staging[p * hidden + h], expected);
          }
          if (shared)
            expected += staging[(sharedBase + b) * hidden + h];
        }
        if (static_cast<float>(output[b * hidden + h]) != static_cast<float>(T(expected))) {
          std::fprintf(stderr, "test_combine_rows: token=%d feature=%d shared=%d\n", b, h, shared);
          return EXIT_FAILURE;
        }
      }
    }
  }
  check(cudaFree(out));
  check(cudaFree(dCounters));
  check(cudaFree(dIds));
  check(cudaFree(dWeights));
  check(cudaFree(dStaging));
  return EXIT_SUCCESS;
}
