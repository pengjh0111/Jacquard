#include "harness.cuh"
#include "jq/l2/ctrl/plan_moe.cuh"
#include <array>
#include <random>
#include <vector>

namespace {
constexpr int bucket = 33, experts = 41, k = 6;

__global__ void plan(const int *ids, int valid, uint32_t *result) {
  __shared__ uint32_t counts[experts], offsets[experts + 1], pairs[bucket * k];
  jq::l2::ctrl::PlanMoE::run(ids, valid, experts, k, counts, offsets, pairs);
  for (int i = threadIdx.x; i <= experts; i += jq::warpSize)
    result[i] = offsets[i];
  for (int i = threadIdx.x; i < offsets[experts]; i += jq::warpSize)
    result[experts + 1 + i] = pairs[i];
}
} // namespace

int main() {
  selectDevice();
  std::mt19937 random(92);
  std::array<int, bucket * k> ids;
  std::array<uint32_t, experts + 1 + bucket * k> result;
  int *deviceIds;
  uint32_t *deviceResult;
  check(cudaMalloc(&deviceIds, sizeof(ids)));
  check(cudaMalloc(&deviceResult, sizeof(result)));
  for (int valid : {0, 7, 31, bucket}) {
    for (bool skew : {false, true}) {
      std::array<std::vector<uint32_t>, experts> routed;
      for (int p = 0; p < bucket * k; ++p) {
        ids[p] = p % 7 == 0 ? -1 : static_cast<int>(random() % (skew ? 4 : experts));
        if (p < valid * k && ids[p] >= 0)
          routed[ids[p]].push_back(p);
      }
      check(cudaMemcpy(deviceIds, ids.data(), sizeof(ids), cudaMemcpyHostToDevice));
      plan<<<1, jq::warpSize>>>(deviceIds, valid, deviceResult);
      check(cudaGetLastError());
      check(cudaMemcpy(result.data(), deviceResult, sizeof(result), cudaMemcpyDeviceToHost));
      size_t offset = 0;
      for (int e = 0; e < experts; ++e) {
        if (result[e] != offset || !std::equal(routed[e].begin(), routed[e].end(),
                                               result.begin() + experts + 1 + offset)) {
          std::fprintf(stderr, "test_plan_moe: CSR mismatch for expert %d, valid=%d\n", e, valid);
          return EXIT_FAILURE;
        }
        offset += routed[e].size();
      }
      if (result[experts] != offset)
        return EXIT_FAILURE;
    }
  }
  check(cudaFree(deviceIds));
  check(cudaFree(deviceResult));
  return EXIT_SUCCESS;
}
