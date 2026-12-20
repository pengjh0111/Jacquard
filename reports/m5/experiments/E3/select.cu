#include "jq/l2/ctrl/worker.cuh"
#include <cstdio>
#include <stdexcept>

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned repetitions = 1024;
enum class Trial { queue, chain, independent };
template <Trial trial> __global__ void sample(unsigned *durations) {
  __shared__ WorkQueues<2> work;
  __shared__ Selection group, mail[jq::warpsPerGroup];
  if (!threadIdx.x)
    work.init();
  __syncthreads();
  auto available = [](const Item &, Ticket &) { return true; };
  for (unsigned i = 0; i < repetitions; ++i) {
    auto start = clock64();
    if constexpr (trial == Trial::queue) {
      if (!threadIdx.x) {
        Item item{};
        item.kind = WorkKind::chain;
        work.publish(item);
        work.select(capability(WorkKind::chain), 2, available);
      }
    } else {
      auto job = broadcast<jq::threadsPerGroup>(group, 1, [&]() {
        return work.select(capability(WorkKind::chain), 2, available);
      });
      if constexpr (trial == Trial::independent) {
        if (!job.found) {
          auto &slot = mail[threadIdx.x / jq::warpSize];
          broadcast<jq::warpSize>(slot, 1, [&]() {
            return work.select(capability(WorkKind::wload) |
                                   capability(WorkKind::aload) |
                                   capability(WorkKind::permute) |
                                   capability(WorkKind::combine) |
                                   capability(WorkKind::control),
                               2, available);
          });
          jq::l0::named_bar_sync(1, jq::threadsPerGroup);
        }
      }
    }
    if (!threadIdx.x)
      durations[i] = clock64() - start;
    __syncthreads();
  }
}
void check(cudaError_t rc) {
  if (rc != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(rc));
}
template <Trial trial> void collect(const char *key, unsigned *durations) {
  sample<trial><<<1, jq::threadsPerGroup>>>(durations);
  check(cudaDeviceSynchronize());
  std::printf("\"%s\":[", key);
  for (unsigned i = 0; i < repetitions; ++i)
    std::printf("%s%u", i ? "," : "", durations[i]);
  std::printf("]");
}
} // namespace
int main() {
  unsigned *durations;
  check(cudaMallocManaged(&durations, repetitions * sizeof(unsigned)));
  std::printf("{");
  collect<Trial::queue>("queue", durations);
  std::printf(",");
  collect<Trial::chain>("chain_miss", durations);
  std::printf(",");
  collect<Trial::independent>("chain_miss_and_warp_scans", durations);
  std::printf("}\n");
  check(cudaFree(durations));
}
