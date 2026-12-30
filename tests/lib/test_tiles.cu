#include "harness.cuh"
#include "jq/l1/tiles.cuh"
__global__ void test() {
  const uint32_t counts[] = {0, 65, 2};
  jq::l1::Tiles<3, 64> t(3);
  if (!t.next<2>(counts, 4) || t.expert != 1 || t.block != 1 || t.col != 1 || t.len != 1)
    __trap();
  if (t.next<2>(counts, 4))
    __trap();
  if (!t.next<1>(counts, 4) || t.expert != 1 || t.block != 1 || t.col != 0)
    __trap();
}
int main() {
  selectDevice();
  test<<<1, 1>>>();
  check(cudaDeviceSynchronize());
}
