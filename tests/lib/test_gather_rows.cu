#include "harness.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include <random>
#include <vector>

namespace {
using T = cutlass::half_t;
constexpr int bk = 64, rows = 73, ld = 2 * bk;
struct RowList {
  const int *indices;
  __device__ int row(int i) const { return indices[i]; }
};

template <int n> __global__ void gather(const T *input, const int *indices, uint16_t *output) {
  constexpr int len = n - 3;
  __shared__ __align__(1024) uint16_t buffer[n * bk];
  jq::l2::mem::GatherRows<T, n, bk>::issue(reinterpret_cast<uint8_t *>(buffer), input, ld,
                                           RowList{indices}, len, 1);
  jq::l0::cp_async_commit();
  jq::l0::cp_async_wait<0>();
  __syncwarp();
  for (int i = threadIdx.x; i < n * bk; i += blockDim.x)
    output[i] = buffer[i];
}
} // namespace

template <int n> bool test() {
  constexpr int len = n - 3;
  std::mt19937 generator(123);
  std::vector<uint16_t> input(rows * ld), output(n * bk);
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
  gather<n><<<1, jq::warpSize>>>(in, deviceIndices, out);
  check(cudaGetLastError());
  check(cudaMemcpy(output.data(), out, output.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  check(cudaFree(in));
  check(cudaFree(deviceIndices));
  check(cudaFree(out));
  for (int row = 0; row < n; ++row) {
    for (int k = 0; k < bk; ++k) {
      int physical = row * bk + ((k / 8) ^ (row % 8)) * 8 + (k % 8);
      uint16_t expected = row < len ? input[indices[row] * ld + bk + k] : 0;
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
