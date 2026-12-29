// Keep the arrival instruction and the initialization pattern independent.
// No Jacquard queue, MMA, token grouping or inter-warp communication.
#include "jq/l0/cp_async.cuh"
#include "jq/l0/mbarrier.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

template <int Slots, bool Parallel, bool Async> __global__ void example(uint4 *data) {
  __shared__ uint64_t bars[Slots];
  __shared__ uint4 buffer[32];
  unsigned lane = threadIdx.x;
  if constexpr (Parallel) {
    if (lane < Slots)
      jq::l0::mbar_init(bars + lane, 32);
  } else if (!lane) {
#pragma unroll
    for (int i = 0; i < Slots; ++i)
      jq::l0::mbar_init(bars + i, 32);
  }
  jq::l0::fence_mbar_init();
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Slots; ++i) {
    auto *src = data + 32 * i + lane;
    if constexpr (Async) {
      jq::l0::cp_async_16_zfill(buffer + lane, src, 16);
      jq::l0::cp_async_arrive(bars + i);
    } else {
      buffer[lane] = *src;
      jq::l0::mbar_arrive(bars + i);
    }
    jq::l0::mbar_wait_parity(bars + i, 0);
    *src = buffer[31 - lane];
    __syncthreads();
  }
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  int mode = std::atoi(argv[1]);
  uint4 *device, host[64];
  for (unsigned i = 0; i < 64; ++i)
    host[i] = make_uint4(i, 2 * i, 3 * i, 4 * i);
  if (cudaMalloc(&device, sizeof(host)) ||
      cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice))
    return 3;
  switch (mode) {
  case 0:
    example<1, false, true><<<1, 32>>>(device);
    break;
  case 1:
    example<2, false, true><<<1, 32>>>(device);
    break;
  case 2:
    example<2, true, true><<<1, 32>>>(device);
    break;
  case 3:
    example<2, false, false><<<1, 32>>>(device);
    break;
  case 4:
    example<2, true, false><<<1, 32>>>(device);
    break;
  default:
    return 4;
  }
  if (cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost) || cudaFree(device))
    return 5;
  for (unsigned i = 0; i < 64; ++i) {
    unsigned j = (i >= 32 && mode == 0) ? i : (i ^ 31);
    if (host[i].x != j || host[i].y != 2 * j || host[i].z != 3 * j || host[i].w != 4 * j)
      return 6;
  }
  printf("mode %d payload verified\n", mode);
}
