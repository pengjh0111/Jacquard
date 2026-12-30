#include "harness.cuh"
#include "jq/common/types.cuh"
#include "jq/l1/counters.cuh"
#include <array>

namespace {
constexpr unsigned grid = 4;

__global__ void relay(uint32_t *counters, int *result) {
  jq::l1::Counters events{counters};
  if (threadIdx.x == 0) {
    unsigned block = blockIdx.x;
    if (block != 0)
      while (!events.ready(block - 1, 1)) {
      }
    result[block] = block == 0 ? 1 : result[block - 1] + 1;
    events.notify(block);
    if (events.arrive_last(grid, 2, grid * 2))
      atomicAdd(result + grid, 1);
  }
}
} // namespace

int main() {
  selectDevice();
  uint32_t *counters;
  int *device;
  std::array<int, grid + 1> host;
  check(cudaMalloc(&counters, (grid + 1) * sizeof(uint32_t)));
  check(cudaMalloc(&device, sizeof(host)));
  check(cudaMemset(counters, 0, (grid + 1) * sizeof(uint32_t)));
  check(cudaMemset(device, 0, sizeof(host)));
  void *args[]{&counters, &device};
  check(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(relay), grid, jq::warpSize, args));
  check(cudaMemcpy(host.data(), device, sizeof(host), cudaMemcpyDeviceToHost));
  for (unsigned i = 0; i <= grid; ++i) {
    if (host[i] != (i == grid ? 1 : static_cast<int>(i + 1))) {
      std::fprintf(stderr, "test_counters: invalid relay or arrival at index %u\n", i);
      return EXIT_FAILURE;
    }
  }
  check(cudaFree(device));
  check(cudaFree(counters));
  return EXIT_SUCCESS;
}
