#include "harness.cuh"
#include "jq/l1/page_pool.cuh"

namespace {
__global__ void contend() {
  __shared__ jq::l1::PagePool<18> pool;
  __shared__ unsigned used;
  pool.init();
  if (!threadIdx.x)
    used = 0;
  __syncthreads();
  if (!threadIdx.x) {
    auto ordinary = pool.acquire<3>(3, 6, false);
    auto before = pool.freeUnits;
    if (!ordinary || ordinary.base < 6 || pool.acquire<3>(2, 6, false) || before != pool.freeUnits)
      __trap();
    auto first = pool.acquire<3>(2, 6, true);
    if (!first || first.base)
      __trap();
    pool.release<3>(ordinary, 0);
    pool.release<3>(first, 0);
  }
  __syncthreads();
  if (!(threadIdx.x % jq::warpSize)) {
    unsigned id = threadIdx.x / jq::warpSize;
    for (unsigned r = 0; r < 100; ++r) {
      unsigned stride = 1 + ((id + r) & 1);
      auto w = pool.acquire<3>(stride, 6, id == r % 12);
      while (!w)
        w = pool.acquire<3>(stride, 6, id == r % 12);
      unsigned bits = ((1u << (3 * stride)) - 1) << w.base;
      if ((atomicOr(&used, bits) & bits) || (id != r % 12 && w.base < 6))
        __trap();
      __nanosleep(clock() % 333);
      if ((atomicAnd(&used, ~bits) & bits) != bits)
        __trap();
      pool.release<3>(w, 0);
    }
  }
  __syncthreads();
  if (used || pool.freeUnits != pool.mask(18))
    __trap();
}
} // namespace
int main() {
  selectDevice();
  contend<<<1, 12 * jq::warpSize>>>();
  check(cudaDeviceSynchronize());
}
