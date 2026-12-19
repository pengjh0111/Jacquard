#include "harness.cuh"
#include "jq/l1/ready.cuh"
using namespace jq::l1;
__global__ void checkReady() {
  __shared__ Ready<16> queue;
  __shared__ unsigned seen;
  if (!threadIdx.x) {
    queue.init();
    seen = 0;
  }
  __syncthreads();
  unsigned key = 12 - threadIdx.x / 32;
  if (threadIdx.x % 32 == 0)
    while (!queue.push(Item{key})) {
    }
  __syncthreads();
  Item got;
  if (!threadIdx.x) {
    auto even = [](Item i) { return !(i.key & 1); };
    if (queue.take(1, even, got) || !queue.take(2, even, got) || got.key != 2)
      __trap();
    if (!queue.push(got))
      __trap();
  }
  __syncthreads();
  if (threadIdx.x % 32 == 0) {
    while (!queue.take(16, [](Item) { return true; }, got)) {
    }
    atomicOr(&seen, 1u << (got.key - 1));
  }
  __syncthreads();
  if (seen != 4095 || queue.count)
    __trap();
}
int main() {
  selectDevice();
  checkReady<<<1, 384>>>();
  check(cudaDeviceSynchronize());
}
