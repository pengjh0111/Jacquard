#include "harness.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/mma/mma_chain_ss.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"
#include <vector>

namespace {
constexpr int m = 64, bk = 64, kb = 4;

template <class T, int M> __host__ __device__ T sample(int row, int k, int salt) {
  return T(static_cast<float>((row * 3 + k * 5 + salt + (row * k) % 13) % M - M / 2) / 8.0f);
}

template <class T, int N> __global__ void multiply(float *output) {
  __shared__ __align__(1024) T w[m * bk], a[N * bk];
  jq::l2::mma::MmaChainSS<T, m, N> chain;
  for (int block = 0; block < kb; ++block) {
    for (int i = threadIdx.x; i < m * bk; i += blockDim.x) {
      int row = i / bk, k = i % bk;
      w[jq::sw128_offset(row, k / 8) / sizeof(T) + k % 8] = sample<T, 29>(row, block * bk + k, 5);
    }
    for (int i = threadIdx.x; i < N * bk; i += blockDim.x) {
      int row = i / bk, k = i % bk;
      a[jq::sw128_offset(row, k / 8) / sizeof(T) + k % 8] = sample<T, 31>(row, block * bk + k, 7);
    }
    jq::l0::fence_proxy_async_shared();
    __syncthreads();
    chain.step(w, a, block == 0);
    jq::l0::wgmma_wait<0>();
    chain.fence_accumulator();
    __syncthreads();
  }
  jq::l2::xform::EpiStoreF32<m, N>::run(chain.acc, 0, output, m, jq::Dense{0}, N, 0, m);
}

template <class T, int N> bool test() {
  float *device;
  std::vector<float> got(m * N);
  check(cudaMalloc(&device, got.size() * sizeof(float)));
  multiply<T, N><<<1, jq::threadsPerGroup>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(got.data(), device, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
  for (int n = 0; n < N; ++n) {
    for (int row = 0; row < m; ++row) {
      float expected = 0;
      for (int k = 0; k < kb * bk; ++k)
        expected += static_cast<float>(sample<T, 29>(row, k, 5)) *
                    static_cast<float>(sample<T, 31>(n, k, 7));
      if (got[n * m + row] != expected) {
        std::fprintf(stderr, "test_mma_chain_ss: N=%d token=%d row=%d got %g, expected %g\n", N, n,
                     row, got[n * m + row], expected);
        return false;
      }
    }
  }
  return true;
}

template <class T, int... N> bool testTemplates(std::integer_sequence<int, N...>) {
  return (test<T, N>() && ...);
}
} // namespace

int main() {
  selectDevice();
  using Templates = std::integer_sequence<int, 8, 16, 32, 64, 128, 256>;
  return testTemplates<cutlass::bfloat16_t>(Templates{}) &&
                 testTemplates<cutlass::half_t>(Templates{})
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
