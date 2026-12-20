#include "harness.cuh"
#include "jq/l1/leases.cuh"

__global__ void exchange(uint32_t *words) {
  jq::l1::Inbox box{words, 4, words + 4, words + 5};
  if (!threadIdx.x) {
    for (unsigned i = 0; i < 4; ++i)
      if (!box.publish(i))
        __trap();
    if (box.publish(4))
      __trap();
    unsigned received;
    for (unsigned i = 0; i < 4; ++i)
      if (!box.receive(received) || received != i)
        __trap();
    if (box.receive(received))
      __trap();
  }
  __syncthreads();
  if (!threadIdx.x) {
    for (unsigned i = 0; i < 256; ++i)
      while (!box.publish(i + 1)) {
      }
  } else if (threadIdx.x == 32) {
    for (unsigned i = 0; i < 256; ++i) {
      unsigned x;
      while (!box.receive(x)) {
      }
      if (x != i + 1)
        __trap();
    }
  }
}
int main() {
  selectDevice();
  uint32_t *words;
  check(cudaMalloc(&words, 6 * sizeof(uint32_t)));
  check(cudaMemset(words, 0, 6 * sizeof(uint32_t)));
  exchange<<<1, 64>>>(words);
  check(cudaDeviceSynchronize());
  check(cudaFree(words));
}
