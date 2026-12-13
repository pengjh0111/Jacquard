#include "cluster.cuh"
#include "jq/l0/policy.cuh"
using namespace jq::l0;
__global__ void policies(uint64_t *out) {
  out[0] = evict_first();
  out[1] = evict_last();
}
int main() {
  selectDevice();
  Managed<uint64_t> out(2);
  policies<<<1, 1>>>(out.ptr);
  check(cudaDeviceSynchronize());
  return !out.ptr[0] || !out.ptr[1] || out.ptr[0] == out.ptr[1];
}
