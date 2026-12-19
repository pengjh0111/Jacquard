#include "harness.cuh"
#include "jq/l2/route/router_mma.cuh"

namespace {
using T = cutlass::bfloat16_t;
constexpr int experts = 73, tokens = 13, hidden = 320, splits = 2;
__global__ void multiply(T *x, T *w, float *out) {
  __shared__ jq::l2::route::RouterMma<T> panels;
  panels.run(x, w, out, hidden, experts, tokens, tokens, blockIdx.x, splits, 0, 1, 1);
}
} // namespace
int main() {
  selectDevice();
  T *x, *w;
  float *out;
  check(cudaMallocManaged(&x, tokens * hidden * sizeof(T)));
  check(cudaMallocManaged(&w, experts * hidden * sizeof(T)));
  check(cudaMallocManaged(&out, tokens * experts * splits * sizeof(float)));
  for (int i = 0; i < tokens * hidden; ++i)
    x[i] = T(float(i % 17 - 9));
  for (int i = 0; i < experts * hidden; ++i)
    w[i] = T(float(i % 13 - 4));
  multiply<<<splits, jq::threadsPerGroup>>>(x, w, out);
  check(cudaDeviceSynchronize());
  for (int i = 0; i < tokens; ++i)
    for (int j = 0; j < experts; ++j) {
      float sum = 0;
      for (int k = 0; k < hidden; ++k)
        sum += float(x[i * hidden + k]) * float(w[j * hidden + k]);
      for (int p = 0; p < splits; ++p)
        sum -= out[(p * tokens + i) * experts + j];
      if (sum != 0)
        return 1;
    }
  check(cudaFree(x));
  check(cudaFree(w));
  check(cudaFree(out));
}
