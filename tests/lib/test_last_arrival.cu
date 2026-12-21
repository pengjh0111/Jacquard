#include "harness.cuh"
#include "jq/l2/xform/partial.cuh"
#include <algorithm>
#include <numeric>
#include <random>

namespace {
constexpr int n = 8, lanes = jq::threadsPerGroup, states = 2, fragments = 4;
constexpr int stride = lanes * states * fragments;
struct Input {
  unsigned order[n];
  float values[n];
};
__global__ void compete(Input input, float *slots, uint32_t *events, float *out) {
  __shared__ uint32_t winner;
  auto part = input.order[blockIdx.x];
  float acc[states][fragments];
  for (int i = 0; i < states; ++i)
    for (int j = 0; j < fragments; ++j)
      acc[i][j] = input.values[part] + float(threadIdx.x + i + j);
  __nanosleep((part * 71 + input.order[0] * 89) % 401);
  jq::l2::xform::LastArrival reduction{slots, {events}, 0, 1, &winner};
  if (reduction.merge(part, n, acc, 2 * fragments)) {
    if (!threadIdx.x)
      atomicAdd(events + 1, 1);
    for (int i = 0; i < states; ++i)
      for (int j = 0; j < fragments; ++j)
        out[(i * fragments + j) * lanes + threadIdx.x] = acc[i][j];
  }
}
} // namespace
int main() {
  selectDevice();
  float *slots, *out;
  uint32_t *events;
  check(cudaMalloc(&slots, n * stride * sizeof(float)));
  check(cudaMalloc(&out, stride * sizeof(float)));
  check(cudaMalloc(&events, 2 * sizeof(uint32_t)));
  Input input{{}, {1e10f, 2, -1e10f, 5, -1, 9, 2, 7}};
  std::iota(input.order, input.order + n, 0);
  std::mt19937 gen(45);
  for (int rep = 0; rep < 64; ++rep) {
    std::shuffle(input.order, input.order + n, gen);
    check(cudaMemset(events, 0, 2 * sizeof(uint32_t)));
    compete<<<n, lanes>>>(input, slots, events, out);
    float got[stride];
    uint32_t counts[2];
    check(cudaMemcpy(got, out, sizeof(got), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(counts, events, sizeof(counts), cudaMemcpyDeviceToHost));
    if (counts[0] != n || counts[1] != 1)
      return 1;
    for (int i = 0; i < stride; ++i) {
      float expected = 0;
      for (float x : input.values)
        expected += x + float(i % lanes + i / (lanes * fragments) + i / lanes % fragments);
      if (got[i] != expected)
        return 1;
    }
  }
  check(cudaFree(events));
  check(cudaFree(out));
  check(cudaFree(slots));
}
