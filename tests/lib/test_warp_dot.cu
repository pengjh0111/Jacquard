#include "harness.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/mma/warp_dot.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"
#include <vector>

namespace {
using Dot = jq::l2::mma::WarpDot;
using T = Dot::T;
constexpr int rows = 64, span = 64;
__host__ __device__ float value(int row, int column) {
  return float(((row + 3) * (column + 7) + row * 13 + column * 5) % 29 - 14) * 0.125f;
}

template <unsigned Panels> __global__ void multiply(float *out, unsigned pages) {
  __shared__ __align__(128) uint8_t storage[(rows + 8) * jq::swizzleSpanBytes * Panels];
  auto x = storage + rows * jq::swizzleSpanBytes * Panels;
  float sums[1][4]{};
  for (unsigned page = 0; page < pages; ++page) {
    for (unsigned i = threadIdx.x; i < (rows + 8) * span * Panels; i += blockDim.x) {
      unsigned r = i / span, k = i % span;
      bool weight = r < rows * Panels;
      unsigned local = weight ? r : r - rows * Panels;
      unsigned row = weight ? local % rows : rows + local % 8;
      unsigned panel = weight ? local / rows : local / 8;
      auto ptr = (weight ? storage : x) + jq::sw128_offset(local, k / 8);
      reinterpret_cast<T *>(ptr)[k % 8] = T(value(row, (page * Panels + panel) * span + k));
    }
    __syncthreads();
    Dot::step<Panels>(sums, storage, x);
    __syncthreads();
  }
  Dot::drain(sums);
  jq::l2::xform::EpiStoreF32<rows, 8>::run(sums[0], 0, out + 1, rows, jq::Dense{0}, 1, 0, rows);
}

template <unsigned Panels> bool verify(unsigned pages) {
  std::vector<float> actual(rows + 2, -4096.f);
  float *out;
  auto bytes = actual.size() * sizeof(float);
  check(cudaMalloc(&out, bytes));
  check(cudaMemcpy(out, actual.data(), bytes, cudaMemcpyHostToDevice));
  multiply<Panels><<<1, jq::threadsPerGroup>>>(out, pages);
  check(cudaGetLastError());
  check(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(out));
  for (int row = 0; row < rows; ++row) {
    float expected = 0;
    for (unsigned k = 0; k < pages * Panels * span; ++k)
      expected += value(row, k) * value(rows, k);
    if (actual[row + 1] != expected) {
      std::fprintf(stderr, "warp_dot: panels=%u pages=%u row=%d got %g expected %g\n", Panels,
                   pages, row, actual[row + 1], expected);
      return false;
    }
  }
  return actual.front() == -4096.f && actual.back() == -4096.f;
}
} // namespace

int main() {
  selectDevice();
  return verify<1>(1) && verify<1>(13) && verify<2>(7) ? EXIT_SUCCESS : EXIT_FAILURE;
}
