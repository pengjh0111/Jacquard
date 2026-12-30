#include "harness.cuh"
#include "jq/l2/route/rows_by_expert.cuh"
__global__ void test() {
  __shared__ uint32_t rows[6], counts[2];
  const int ids[] = {1, 0, 1};
  if (threadIdx.x < 2)
    counts[threadIdx.x] = 0;
  __syncthreads();
  jq::l2::route::RowsByExpert<2>::run(ids, 3, rows, counts, threadIdx.x, blockDim.x);
  __syncthreads();
  if (counts[0] != 1 || counts[1] != 2 || rows[0] != 1 || rows[3] + rows[4] != 2 ||
      rows[3] == rows[4])
    __trap();
}
int main() {
  selectDevice();
  test<<<1, 32>>>();
  check(cudaDeviceSynchronize());
}
