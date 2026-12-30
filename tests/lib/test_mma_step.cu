#include "harness.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/mma/mma_step.cuh"

#include <vector>

namespace {
constexpr int m = 64, bk = 64, kb = 4;

template <class T, int M> __host__ __device__ T sample(int row, int k, int salt) {
  return T(static_cast<float>((row * 3 + k * 5 + salt + (row * k) % 13) % M - M / 2) / 8.0f);
}

template <class T, int S, int N, int K> __global__ void multiply(float *output) {
  extern __shared__ __align__(1024) unsigned char storage[];
  constexpr int stride = (m * S + N) * bk;
  jq::l2::mma::MmaStep<T, m, S, N> chain;
  chain.zero();
  for (int block = 0; block < kb; ++block) {
    T *w = reinterpret_cast<T *>(storage) + block * stride, *a = w + m * S * bk;
    for (int i = threadIdx.x; i < S * m * bk; i += blockDim.x) {
      int row = i / bk, k = i % bk;
      w[jq::sw128_offset(row, k / 8) / sizeof(T) + k % 8] = sample<T, 29>(row, block * bk + k, 5);
    }
    for (int i = threadIdx.x; i < N * bk; i += blockDim.x) {
      int row = i / bk, k = i % bk;
      a[jq::sw128_offset(row, k / 8) / sizeof(T) + k % 8] = sample<T, 31>(row, block * bk + k, 7);
    }
  }
  jq::l0::fence_proxy_async_shared();
  __syncthreads();
#pragma unroll 1
  for (int block = 0; block < kb; ++block) {
    T *w = reinterpret_cast<T *>(storage) + block * stride, *a = w + m * S * bk;
    chain.step(w, a);
    jq::l0::wgmma_wait<K>();
    chain.fence();
  }
  jq::l0::wgmma_wait<0>();
  chain.fence();
#pragma unroll
  for (int i = 0; i < S; ++i)
    for (int j = 0; j < N / 8; ++j)
      for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 2; ++k) {
          int row = i * m + threadIdx.x / 32 * 16 + threadIdx.x % 32 / 4 + 8 * r;
          int col = j * 8 + threadIdx.x % 4 * 2 + k;
          output[col * S * m + row] = chain.acc[i][j * 4 + r * 2 + k];
        }
}

template <class T, int S, int N, int K> bool test() {
  float *device;
  std::vector<float> got(S * m * N);
  check(cudaMalloc(&device, got.size() * sizeof(float)));
  constexpr unsigned bytes = (S * m + N) * bk * kb * sizeof(T);
  check(cudaFuncSetAttribute(multiply<T, S, N, K>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes));
  multiply<T, S, N, K><<<1, jq::threadsPerGroup, bytes>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(got.data(), device, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
  for (int n = 0; n < N; ++n) {
    for (int row = 0; row < S * m; ++row) {
      float expected = 0;
      for (int k = 0; k < kb * bk; ++k)
        expected += static_cast<float>(sample<T, 29>(row, k, 5)) *
                    static_cast<float>(sample<T, 31>(n, k, 7));
      if (got[n * S * m + row] != expected) {
        std::fprintf(stderr, "test_mma_step: N=%d token=%d row=%d got %g, expected %g\n", N, n, row,
                     got[n * S * m + row], expected);
        return false;
      }
    }
  }
  return true;
}

template <class T, int... N> bool testTemplates(std::integer_sequence<int, N...>) {
  return ((test<T, 1, N, 1>() && test<T, 2, N, 1>() && test<T, 1, N, 2>() && test<T, 2, N, 2>()) &&
          ...);
}
} // namespace

int main() {
  selectDevice();
  using Ns = std::integer_sequence<int, 8, 16, 24, 32, 64, 128, 256>;
  return testTemplates<cutlass::bfloat16_t>(Ns{}) && testTemplates<cutlass::half_t>(Ns{})
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
