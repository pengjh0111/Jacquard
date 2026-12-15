#include "harness.cuh"
#include "jq/l2/route/topk_select.cuh"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
constexpr int bucket = 4, valid = 3, splits = 3;

template <class T>
__global__ void topk(const float *partials, int32_t *ids, float *weights, int e, int k,
                     bool renorm) {
  using Select = jq::l2::route::TopkSelect<16, 32>;
  __shared__ int32_t localIds[bucket * 32];
  __shared__ float localWeights[bucket * 32];
  if (renorm)
    Select::unit<T, true, splits>(partials, ids, weights, localIds, localWeights, true, 0, bucket,
                                  bucket, valid, bucket, e, k, renorm);
  else
    Select::unit<T, false, splits>(partials, ids, weights, nullptr, nullptr, false, 0, bucket,
                                   bucket, valid, bucket, e, k, renorm);
}

template <class T> bool test(int experts, int k, bool renorm) {
  std::vector<float> partials(splits * bucket * experts), weights(bucket * k);
  std::vector<int32_t> ids(bucket * k);
  for (int s = 0; s < splits; ++s)
    for (int t = 0; t < bucket; ++t)
      for (int e = 0; e < experts; ++e)
        partials[(s * bucket + t) * experts + e] = ((e + t * 3 + s * 7) % 17 - 8) * 0.0237f;
  // A tie broken by expert ID depends on adding splits in index order.
  for (int i : {0, 1}) {
    partials[i] = 0x1p26f;
    partials[bucket * experts + i] = -0x1p26f;
    partials[2 * bucket * experts + i] = 1.0f;
  }
  float *dPartials, *dWeights;
  int32_t *dIds;
  check(cudaMalloc(&dPartials, partials.size() * sizeof(float)));
  check(cudaMalloc(&dWeights, weights.size() * sizeof(float)));
  check(cudaMalloc(&dIds, ids.size() * sizeof(int32_t)));
  check(cudaMemcpy(dPartials, partials.data(), partials.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
  topk<T><<<1, bucket * jq::warpSize>>>(dPartials, dIds, dWeights, experts, k, renorm);
  check(cudaGetLastError());
  check(cudaMemcpy(ids.data(), dIds, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  check(
      cudaMemcpy(weights.data(), dWeights, weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaFree(dPartials));
  check(cudaFree(dIds));
  check(cudaFree(dWeights));
  for (int t = 0; t < bucket; ++t) {
    std::vector<float> logits(experts);
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    for (int e = 0; e < experts; ++e) {
      float value = 0;
      for (int s = 0; s < splits; ++s)
        value += partials[(s * bucket + t) * experts + e];
      logits[e] = static_cast<float>(T(value));
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return logits[i] > logits[j]; });
    double denom = 0;
    for (int j = 0; j < (renorm ? k : experts); ++j)
      denom += std::exp(static_cast<double>(logits[order[j]]));
    for (int j = 0; j < k; ++j) {
      int expectedId = t < valid ? order[j] : -1;
      double expectedWeight =
          t < valid ? std::exp(static_cast<double>(logits[order[j]])) / denom : 0;
      if (ids[t * k + j] != expectedId || std::abs(weights[t * k + j] - expectedWeight) > 1e-6) {
        std::fprintf(stderr, "test_topk_select: E=%d K=%d renorm=%d token=%d choice=%d\n", experts,
                     k, renorm, t, j);
        return false;
      }
    }
  }
  return true;
}
} // namespace

int main() {
  selectDevice();
  for (int experts : {23, 24, 128, 256})
    for (int k : {4, 8})
      for (bool renorm : {false, true})
        if (!test<float>(experts, k, renorm) || !test<cutlass::bfloat16_t>(experts, k, renorm))
          return EXIT_FAILURE;
  return EXIT_SUCCESS;
}
