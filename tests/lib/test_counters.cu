#include "harness.cuh"
#include "jq/common/types.cuh"
#include "jq/l1/counters.cuh"
#include <array>

namespace {
constexpr unsigned grid = 4;

__global__ void relay(uint32_t *counters, int *result) {
  auto *generation = counters + 2 * (grid + 2);
  auto events = jq::l1::Counters::active(counters, grid + 1, generation);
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
  events.depart(grid + 1, generation, nullptr, 0);
}
} // namespace

int main() {
  selectDevice();
  uint32_t *counters;
  int *device;
  std::array<uint32_t, 2 * (grid + 2) + 2> hostCounters;
  std::array<int, grid + 1> host;
  check(cudaMalloc(&counters, sizeof(hostCounters)));
  check(cudaMalloc(&device, sizeof(host)));
  check(cudaMemset(counters, 0, sizeof(hostCounters)));
  void *args[]{&counters, &device};
  for (int run = 0; run < 7; ++run) {
    check(cudaMemset(device, 0, sizeof(host)));
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(relay), grid, jq::warpSize, args));
    check(cudaMemcpy(host.data(), device, sizeof(host), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(hostCounters.data(), counters, sizeof(hostCounters), cudaMemcpyDeviceToHost));
    if (host[grid] != 1)
      return EXIT_FAILURE;
    for (unsigned i = 0; i <= grid + 1; ++i) {
      if (hostCounters[(grid + 2) * ((run + 1) % 2) + i] != 0 ||
          (i < grid && host[i] != static_cast<int>(i + 1))) {
        std::fprintf(stderr, "test_counters: invalid relay or counter at index %u\n", i);
        return EXIT_FAILURE;
      }
    }
  }
  check(cudaFree(device));
  check(cudaFree(counters));
  return EXIT_SUCCESS;
}
