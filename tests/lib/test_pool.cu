#include "harness.cuh"
#include "jq/common/types.cuh"
#include "jq/l1/pool.cuh"
#include "jq/l2/mem/tma_page.cuh"

namespace {
constexpr int width = 64, capacity = 4, reserve = 2;
using T = cutlass::bfloat16_t;
using Page = jq::l2::mem::TmaPage<T, 64, width>;
__global__ void exercise(const CUtensorMap *map) {
  __shared__ __align__(1024) uint16_t tiles[capacity][64 * width];
  __shared__ jq::l1::Pool<capacity> pool;
  if (!threadIdx.x)
    pool.init(capacity);
  __syncthreads();
  if (threadIdx.x % 32)
    return;
  int id = threadIdx.x / 32;
  for (int round = 0; round < 48; ++round) {
    bool oldest = (id == round % 12);
    auto t = pool.acquire(reserve, oldest);
    while (!t)
      t = pool.acquire(reserve, oldest);
    int row = (id + round) % 12;
    auto full = pool.expect(t, sizeof(tiles[t.slot]));
    Page::issue(tiles[t.slot], map, full, row * 64, 0);
    pool.wait(t);
    if (!pool.ready(t))
      __trap();
    for (int i = 0; i < 64 * width; ++i)
      if (tiles[t.slot][i] != row + 1)
        __trap();
    pool.release(t);
  }
}

__global__ void limits() {
  __shared__ jq::l1::Pool<capacity> pool;
  pool.init(capacity);
  for (int i = 0; i < capacity; ++i) {
    if (i >= capacity - reserve && pool.acquire(reserve, false))
      __trap();
    if (!pool.acquire(reserve, i >= capacity - reserve))
      __trap();
  }
  if (pool.acquire(0, true))
    __trap();
}
} // namespace
int main() {
  selectDevice();
  limits<<<1, 1>>>();
  check(cudaDeviceSynchronize());
  uint16_t host[12 * 64 * width];
  for (int i = 0; i < 12 * 64 * width; ++i)
    host[i] = 1 + i / (64 * width);
  uint16_t *in;
  check(cudaMalloc(&in, sizeof(host)));
  check(cudaMemcpy(in, host, sizeof(host), cudaMemcpyHostToDevice));
  alignas(64) CUtensorMap map;
  cuuint64_t dim[]{width, 12 * 64}, stride[]{width * sizeof(T)};
  cuuint32_t box[]{width, 64}, elem[]{1, 1};
  if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, in, dim, stride, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 1;
  CUtensorMap *desc;
  check(cudaMalloc(&desc, sizeof(map)));
  check(cudaMemcpy(desc, &map, sizeof(map), cudaMemcpyHostToDevice));
  exercise<<<1, 384>>>(desc);
  check(cudaDeviceSynchronize());
  check(cudaFree(in));
  check(cudaFree(desc));
}
