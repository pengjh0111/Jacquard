#include "cluster.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/tma_ext.cuh"
using namespace jq::l0;
__global__ void readRows(const __grid_constant__ CUtensorMap map, unsigned *out) {
  __shared__ uint64_t bar;
  __shared__ __align__(128) uint4 tile;
  if (!threadIdx.x) {
    mbar_init(&bar, 1);
    fence_mbar_init();
    mbar_arrive_expect_tx(&bar, 16);
  }
  cluster_arrive();
  cluster_wait();
  if (!threadIdx.x) {
    if (!cluster_rank())
      tma_multicast(&tile, &map, &bar, 0, 1, 3);
    mbar_wait_parity(&bar, 0);
    out[cluster_rank()] = tile.y;
    mbar_arrive_expect_tx(&bar, 16);
    tma_hint(&tile, &map, &bar, 0, 0, 0);
    mbar_wait_parity(&bar, 1);
    out[cluster_rank() + 2] = tile.w;
  }
  cluster_arrive();
  cluster_wait();
}
int main() {
  selectDevice();
  Managed<unsigned> in(8), out(4);
  in.ptr[5] = 71;
  in.ptr[3] = 23;
  alignas(64) CUtensorMap map;
  cuuint64_t dims[] = {4, 2}, stride[] = {16};
  cuuint32_t box[] = {4, 1}, step[] = {1, 1};
  if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, in.ptr, dims, stride, box,
                             step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 1;
  launchPair(readRows, map, out.ptr);
  return out.ptr[0] != 71 || out.ptr[1] != 71 || out.ptr[2] != 23 || out.ptr[3] != 23;
}
