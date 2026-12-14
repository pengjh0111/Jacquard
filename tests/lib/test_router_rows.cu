#include "harness.cuh"
#include "jq/l2/route/router_rows.cuh"

namespace {
constexpr int hidden = 96, experts = 7, tokens = 3;
using T = cutlass::bfloat16_t;
__global__ void rows(const T *x, const T *w, float *out) {
  jq::l2::route::RouterRows<T>::run(x, w, out, hidden, experts, tokens, 1, experts - 1,
                                    threadIdx.x / jq::warpSize, jq::warpsPerGroup);
}
} // namespace
int main() {
  selectDevice();
  T *x, *w;
  float *out;
  check(cudaMallocManaged(&x, tokens * hidden * sizeof(T)));
  check(cudaMallocManaged(&w, experts * hidden * sizeof(T)));
  check(cudaMallocManaged(&out, tokens * experts * sizeof(float)));
  for (int i = 0; i < tokens * hidden; i++)
    x[i] = T((i % 13 - 5) * .125f);
  for (int i = 0; i < experts * hidden; i++)
    w[i] = T((i % 17 - 7) * .25f);
  check(cudaMemset(out, 0, experts * tokens * sizeof(float)));
  rows<<<1, jq::threadsPerGroup>>>(x, w, out);
  check(cudaDeviceSynchronize());
  for (int i = 0; i < tokens; i++)
    for (int j = 0; j < experts; j++) {
      float expected = 0;
      if (j)
        for (int h = 0; h < hidden; ++h)
          expected += float(x[i * hidden + h]) * float(w[j * hidden + h]);
      if (out[i * experts + j] != expected)
        return EXIT_FAILURE;
    }
  check(cudaFree(x));
  check(cudaFree(w));
  check(cudaFree(out));
}
