#include "harness.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include <random>
#include <vector>

namespace {
using T = cutlass::half_t;
constexpr int bk = 64, rows = 73, panels = 2, rounds = 6, ld = rounds * panels * bk;
struct RowList {
  const int *indices;
  __device__ int row(int i) const { return indices[i]; }
};

template <int n> __global__ void gather(const T *input, const int *indices, uint16_t *output) {
  constexpr int len = n - 3;
  constexpr int count = n * panels * bk;
  extern __shared__ __align__(1024) uint16_t buffer[];
  __shared__ uint64_t full[2];
  if (threadIdx.x < 2)
    jq::l0::mbar_init(full + threadIdx.x, jq::warpSize);
  jq::l0::fence_mbar_init();
  __syncwarp();
  for (int i = 0; i < rounds; i += 2) {
    unsigned parity = (i / 2) & 1;
    for (int j = 0; j < 2; ++j) {
      if (jq::l0::mbar_test_wait_parity(full + j, parity))
        __trap();
      jq::l2::mem::GatherRows<T, n, bk>::template issue<panels>(
          reinterpret_cast<uint8_t *>(buffer + j * count), input, ld, RowList{indices}, len, i + j,
          full + j);
    }
    for (int j = 0; j < 2; ++j) {
      jq::l0::mbar_wait_parity(full + j, parity);
      for (int k = threadIdx.x; k < count; k += blockDim.x)
        output[(i + j) * count + k] = buffer[j * count + k];
    }
    __syncwarp();
  }
}
} // namespace

template <int n> bool test() {
  constexpr int len = n - 3;
  std::mt19937 generator(123);
  std::vector<uint16_t> input(rows * ld), output(n * ld);
  std::vector<int> indices(len);
  for (auto &x : input)
    x = generator();
  for (auto &i : indices)
    i = generator() % rows;
  T *in;
  int *deviceIndices;
  uint16_t *out;
  check(cudaMalloc(&in, input.size() * sizeof(uint16_t)));
  check(cudaMalloc(&deviceIndices, indices.size() * sizeof(int)));
  check(cudaMalloc(&out, output.size() * sizeof(uint16_t)));
  check(cudaMemcpy(in, input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  check(cudaMemcpy(deviceIndices, indices.data(), indices.size() * sizeof(int),
                   cudaMemcpyHostToDevice));
  constexpr int bytes = 2 * n * panels * bk * sizeof(T);
  check(cudaFuncSetAttribute(gather<n>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  gather<n><<<1, jq::warpSize, bytes>>>(in, deviceIndices, out);
  check(cudaGetLastError());
  check(cudaMemcpy(output.data(), out, output.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  check(cudaFree(in));
  check(cudaFree(deviceIndices));
  check(cudaFree(out));
  for (int row = 0; row < n; ++row) {
    for (int k = 0; k < ld; ++k) {
      int physical = ((k / bk) * n + row) * bk + ((k % bk / 8) ^ (row % 8)) * 8 + (k % 8);
      uint16_t expected = row < len ? input[indices[row] * ld + k] : 0;
      if (output[physical] != expected) {
        std::fprintf(stderr, "test_gather_rows: row %d col %d got %u, expected %u\n", row, k,
                     output[physical], expected);
        return false;
      }
    }
  }
  return true;
}

int main() {
  selectDevice();
  return []<int... N>(std::integer_sequence<int, N...>) { return (test<N>() && ...); }(Templates{})
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
