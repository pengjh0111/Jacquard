// Separate contention on the actual Ready lock from unrelated worker protocols.
#include "jq/l1/ready.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

template <bool Rendezvous> __global__ void exercise(unsigned *result) {
  __shared__ jq::l1::Ready<2> queue;
  if (threadIdx.x == 0)
    queue.init();
  __syncthreads();
  for (unsigned i = 0; i != 16; ++i) {
    if (threadIdx.x == 0) {
      jq::l1::Item next{};
      next.key = i + 1;
      next.lease = i + 11;
      while (!queue.push(next)) {
      }
    }
    if constexpr (Rendezvous)
      __syncthreads();
    if (threadIdx.x == warpSize) {
      jq::l1::Item current{};
      while (!queue.take(1, [](jq::l1::Item) { return true; }, current)) {
      }
      result[i] = current.key == i + 1 && current.lease == i + 11;
    }
    if constexpr (Rendezvous)
      __syncthreads();
  }
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  unsigned *device, host[16]{};
  if (cudaMalloc(&device, sizeof(host)) || cudaMemset(device, 0, sizeof(host)))
    return 3;
  switch (std::atoi(argv[1])) {
  case 0:
    exercise<false><<<1, 64>>>(device);
    break;
  case 1:
    exercise<true><<<1, 64>>>(device);
    break;
  default:
    return 4;
  }
  if (cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost) || cudaFree(device))
    return 5;
  for (auto value : host)
    if (value != 1)
      return 6;
  std::puts("queue payload verified");
}
