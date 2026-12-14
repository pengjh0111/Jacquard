#include "harness.cuh"
#include "jq/l2/mem/tma_rows.cuh"
#include <vector>
namespace {
using T = cutlass::bfloat16_t;
constexpr int columns = 128;
template <int N>
__global__ void readTile(const __grid_constant__ CUtensorMap map, uint16_t *out, int len) {
  extern __shared__ __align__(1024) uint16_t data[];
  __shared__ uint64_t bar;
  if (threadIdx.x == 0) {
    jq::l0::mbar_init(&bar, jq::warpSize);
    jq::l0::fence_mbar_init();
  }
  __syncwarp();
  jq::l2::mem::TmaRows<T, N, columns>::issue(reinterpret_cast<uint8_t *>(data), &map, &bar, 1, 0,
                                             len);
  jq::l0::mbar_wait_parity(&bar, 0);
  for (int i = threadIdx.x; i < N * columns; i += blockDim.x)
    out[i] = data[i];
}

template <int N> bool test() {
  std::vector<uint16_t> host(N * columns), out(host.size());
  for (int i = 0; i < N * columns; ++i)
    host[i] = i + 1;
  constexpr int bytes = N * columns * sizeof(T);
  uint16_t *input, *output;
  check(cudaMalloc(&input, bytes));
  check(cudaMalloc(&output, bytes));
  check(cudaMemcpy(input, host.data(), bytes, cudaMemcpyHostToDevice));
  check(cudaFuncSetAttribute(readTile<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  for (int len : {N, N - 3}) {
    alignas(64) CUtensorMap map;
    cuuint64_t dims[]{columns, N}, pitch[]{columns * sizeof(T)};
    cuuint32_t box[]{64, static_cast<unsigned>(len)}, unit[]{1, 1};
    if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, input, dims, pitch, box,
                               unit, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return false;
    readTile<N><<<1, jq::warpSize, bytes>>>(map, output, len);
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), output, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i)
      for (int k = 0; k < columns; ++k) {
        auto expected = i < len && i + 1 < N ? host[(i + 1) * columns + k] : 0;
        int pos = (k / 64 * N + i) * 64 + (k % 64 ^ ((i % 8) * 8));
        if (expected != out[pos]) {
          std::fprintf(stderr, "test_tma_rows: N %d len %d row %d col %d got %u expected %d\n", N,
                       len, i, k, out[pos], expected);
          return false;
        }
      }
  }
  check(cudaFree(input));
  check(cudaFree(output));
  return true;
}
} // namespace
int main() {
  selectDevice();
  return []<int... I>(std::integer_sequence<int, I...>) {
    return (test<(I + 1) * 8>() && ...);
  }(std::make_integer_sequence<int, 32>{})
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
