#include "harness.cuh"
#include "jq/common/types.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/policy.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include <vector>

namespace {
using T = cutlass::bfloat16_t;
constexpr int bk = 128;

template <int bm> __global__ void load(const CUtensorMap *desc, uint16_t *output) {
  __shared__ __align__(1024) uint16_t tile[bm * bk];
  __shared__ uint64_t full;
  if (threadIdx.x == 0) {
    jq::l0::mbar_init(&full, 1);
    jq::l0::fence_mbar_init();
    jq::l0::mbar_arrive_expect_tx(&full, sizeof(tile));
    jq::l2::mem::TmaPage<T, bm, bk>::template issue<64>(tile, desc, &full, 0, 0,
                                                        jq::l0::evict_last());
  }
  __syncthreads();
  jq::l0::mbar_wait_parity(&full, 0);
  for (int i = threadIdx.x; i < bm * bk; i += blockDim.x)
    output[i] = tile[i];
}
} // namespace

template <int bm> int run() {
  constexpr int rows = bm - 7;
  std::vector<uint16_t> input(rows * bk), output(bm * bk);
  for (int i = 0; i < rows * bk; ++i)
    input[i] = 0x3f80 + i % 128;
  uint16_t *in, *out;
  CUtensorMap *deviceMap;
  check(cudaMalloc(&in, input.size() * sizeof(uint16_t)));
  check(cudaMalloc(&out, output.size() * sizeof(uint16_t)));
  check(cudaMalloc(&deviceMap, sizeof(CUtensorMap)));
  check(cudaMemcpy(in, input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  alignas(64) CUtensorMap map;
  cuuint64_t dimensions[]{bk, rows}, strides[]{bk * sizeof(T)};
  cuuint32_t box[]{64, 64}, elements[]{1, 1};
  auto result = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, in, dimensions, strides, box, elements,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (result != CUDA_SUCCESS) {
    std::fprintf(stderr, "test_tma_page: cuTensorMapEncodeTiled returned %d\n", result);
    return EXIT_FAILURE;
  }
  check(cudaMemcpy(deviceMap, &map, sizeof(map), cudaMemcpyHostToDevice));
  load<bm><<<1, 128>>>(deviceMap, out);
  check(cudaGetLastError());
  check(cudaMemcpy(output.data(), out, output.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  check(cudaFree(deviceMap));
  check(cudaFree(in));
  check(cudaFree(out));
  for (int m = 0; m < bm; ++m) {
    for (int k = 0; k < bk; ++k) {
      int physical = (k / 64) * 64 * bm + m * 64 + ((k % 64 / 8) ^ (m % 8)) * 8 + (k % 8);
      uint16_t expected = m < rows ? input[m * bk + k] : 0;
      if (output[physical] != expected) {
        std::fprintf(stderr, "test_tma_page: row %d col %d got %u, expected %u\n", m, k,
                     output[physical], expected);
        return EXIT_FAILURE;
      }
    }
  }
  return EXIT_SUCCESS;
}

int main() {
  selectDevice();
  return run<64>() || run<128>();
}
