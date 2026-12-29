// Isolate one publication and the corresponding last read on two warps.
// No worker, allocation, compiler-generated code or producer numbering.
#include "jq/l0/cp_async.cuh"
#include "jq/l0/mbarrier.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace {
constexpr unsigned rounds = 65;
enum class Protocol { Atomic, Arrive, Copy, Block };

template <Protocol protocol> __global__ void exchange(const uint4 *src, uint4 *dst) {
  __shared__ unsigned elected, turn;
  __shared__ uint4 page[32];
  __shared__ uint64_t full, empty;
  if (!threadIdx.x) {
    elected = turn = 0;
    if constexpr (protocol == Protocol::Arrive || protocol == Protocol::Copy) {
      jq::l0::mbar_init(&full, 32);
      jq::l0::mbar_init(&empty, 32);
      jq::l0::fence_mbar_init();
    }
  }
  __syncthreads();
  unsigned lane = threadIdx.x % warpSize;
  unsigned owner = 0;
  if (!lane)
    owner = atomicAdd(&elected, 1);
  bool producer = __shfl_sync(0xffffffff, owner, 0) == 0;
  for (unsigned i = 0; i < rounds; ++i) {
    auto *input = src + i * warpSize + lane;
    auto *output = dst + i * warpSize + lane;
    if constexpr (protocol == Protocol::Atomic) {
      using Flag = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
      if (!lane) {
        unsigned next = 2 * i + !producer;
        while (Flag(turn).load(cuda::memory_order_acquire) != next) {
        }
        // Both participants access the same payload. Acknowledging this
        // generation orders the read before the producer's next write.
        if (producer)
          page[0] = *input;
        else
          *output = page[0];
        Flag(turn).store(next + 1, cuda::memory_order_release);
      }
    } else if constexpr (protocol == Protocol::Block) {
      if (producer)
        page[lane] = *input;
      __syncthreads();
      if (!producer)
        *output = page[31 - lane];
      __syncthreads();
    } else if (producer) {
      if (i)
        jq::l0::mbar_wait_parity(&empty, (i - 1) & 1);
      if constexpr (protocol == Protocol::Copy) {
        jq::l0::cp_async_16_zfill(page + lane, input, 16);
        jq::l0::cp_async_arrive(&full);
      } else {
        page[lane] = *input;
        jq::l0::mbar_arrive(&full);
      }
    } else {
      jq::l0::mbar_wait_parity(&full, i & 1);
      *output = page[31 - lane];
      jq::l0::mbar_arrive(&empty);
    }
  }
  if constexpr (protocol == Protocol::Arrive || protocol == Protocol::Copy) {
    if (producer)
      jq::l0::mbar_wait_parity(&empty, (rounds - 1) & 1);
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  int mode = std::atoi(argv[1]);
  uint4 *src, *dst, host[rounds * 32];
  for (unsigned i = 0; i < rounds * 32; ++i)
    host[i] = make_uint4(i + 1, i ^ 371, i + 11, ~i);
  if (cudaMalloc(&src, sizeof(host)) || cudaMalloc(&dst, sizeof(host)) ||
      cudaMemcpy(src, host, sizeof(host), cudaMemcpyHostToDevice) ||
      cudaMemset(dst, 0, sizeof(host)))
    return 3;
  switch (mode) {
  case 0:
    exchange<Protocol::Atomic><<<1, 64>>>(src, dst);
    break;
  case 1:
    exchange<Protocol::Arrive><<<1, 64>>>(src, dst);
    break;
  case 2:
    exchange<Protocol::Copy><<<1, 64>>>(src, dst);
    break;
  case 3:
    exchange<Protocol::Block><<<1, 64>>>(src, dst);
    break;
  default:
    return 4;
  }
  if (cudaMemcpy(host, dst, sizeof(host), cudaMemcpyDeviceToHost) || cudaFree(dst) || cudaFree(src))
    return 5;
  for (unsigned i = 0; i < rounds * 32; ++i) {
    auto v = host[i];
    if (mode == 0 && i % 32) {
      if (v.x || v.y || v.z || v.w)
        return 6;
      continue;
    }
    unsigned j = mode == 0 ? i : (i ^ 31);
    if (v.x != j + 1 || v.y != (j ^ 371) || v.z != j + 11 || v.w != ~j)
      return 7;
  }
  std::printf("exchange %d verified %u generations\n", mode, rounds);
}
