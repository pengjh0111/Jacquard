#include "harness.cuh"
#include "jq/l1/ring.cuh"
__global__ void test() {
  __shared__ jq::l1::Ring<2> ring;
  __shared__ int values[2];
  if (!threadIdx.x)
    ring.init(1, 1);
  __syncthreads();
  for (unsigned i = 0; i < 13; i++) {
    if (threadIdx.x == 0) {
      auto *bar = ring.reserve(i);
      values[i % 2] = i;
      jq::l0::mbar_arrive(bar);
    } else if (threadIdx.x == 32) {
      ring.wait(i);
      if (values[i % 2] != i)
        __trap();
      ring.release(i);
    }
  }
}
int main() {
  selectDevice();
  test<<<1, 64>>>();
  check(cudaDeviceSynchronize());
}
