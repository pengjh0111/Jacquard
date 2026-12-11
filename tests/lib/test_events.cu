#include "harness.cuh"
#include "jq/common/types.cuh"
#include "jq/l1/events.cuh"
#include <array>

namespace {
constexpr unsigned grid = 4;

__global__ void relay(uint32_t *counters, int *result) {
  jq::Events events{counters};
  if (threadIdx.x == 0) {
    unsigned block = blockIdx.x;
    if (block != 0)
      events.wait(block - 1, 1);
    result[block] = block == 0 ? 1 : result[block - 1] + 1;
    events.notify(block);
  }
  events.resetLastCTA(grid, grid);
}
} // namespace

int main() {
  selectDevice();
  uint32_t *counters;
  int *device;
  std::array<uint32_t, grid + 1> hostCounters;
  std::array<int, grid> host;
  check(cudaMalloc(&counters, sizeof(hostCounters)));
  check(cudaMalloc(&device, sizeof(host)));
  check(cudaMemset(counters, 0, sizeof(hostCounters)));
  void *args[]{&counters, &device};
  for (int run = 0; run < 2; ++run) {
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(relay), grid, jq::warpSize, args));
    check(cudaMemcpy(host.data(), device, sizeof(host), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(hostCounters.data(), counters, sizeof(hostCounters), cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i <= grid; ++i) {
      if (hostCounters[i] != 0 || (i < grid && host[i] != static_cast<int>(i + 1))) {
        std::fprintf(stderr, "test_events: invalid relay or counter at index %u\n", i);
        return EXIT_FAILURE;
      }
    }
  }
  check(cudaFree(device));
  check(cudaFree(counters));
  return EXIT_SUCCESS;
}
