#include "harness.cuh"
#include "jq/common/types.cuh"
#include "jq/l1/task_ring.cuh"
#include <array>

namespace {
constexpr int slots = 3;
constexpr int tasks = 97;
constexpr int consumers = 2;

__global__ void transfer(int *results) {
  __shared__ jq::TaskDesc data[slots];
  __shared__ uint64_t full[slots], empty[slots];
  jq::TaskRing<slots> ring{{reinterpret_cast<uint8_t *>(data), sizeof(jq::TaskDesc), full, empty},
                           {}};
  if (threadIdx.x == 0) {
    ring.channel.init(consumers);
    jq::l0::fence_mbar_init();
  }
  __syncthreads();
  int warp = threadIdx.x / jq::warpSize;
  int lane = threadIdx.x % jq::warpSize;
  if (warp == 0) {
    if (lane == 0)
      for (int i = 0; i < tasks; ++i) {
        jq::TaskDesc task{};
        task.a[0] = i;
        task.a[11] = i * 17;
        ring.put(task);
      }
  } else {
    for (int i = 0; i < tasks; ++i) {
      auto task = ring.get(lane);
      if (lane == 0)
        results[(warp - 1) * tasks + i] = task.a[0] + task.a[11];
    }
  }
}
} // namespace

int main() {
  selectDevice();
  std::array<int, consumers * tasks> host;
  int *device;
  check(cudaMalloc(&device, sizeof(host)));
  transfer<<<1, (consumers + 1) * jq::warpSize>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(host.data(), device, sizeof(host), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
  for (int i = 0; i < static_cast<int>(host.size()); ++i) {
    if (host[i] != (i % tasks) * 18) {
      std::fprintf(stderr, "test_aref: entry %d has value %d\n", i, host[i]);
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}
