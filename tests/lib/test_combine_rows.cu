#include "harness.cuh"
#include "jq/l2/route/combine_rows.cuh"
__global__ void test() {
  const float x[] = {1, 3, 7, -1, 2, 2, 6, 6}, w[] = {0.5, 0.5, 0.75, 0.25};
  float y[4];
  jq::l2::route::CombineRows<float, 2, 2>::run(x, w, y, 2, 0, 1);
  if (y[0] != 4 || y[1] != 1 || y[2] != 3 || y[3] != 3)
    __trap();
}
int main() {
  selectDevice();
  test<<<1, 1>>>();
  check(cudaDeviceSynchronize());
}
