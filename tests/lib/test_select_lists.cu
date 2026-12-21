#include "harness.cuh"
#include "jq/l2/route/topk_select.cuh"
#include <array>

namespace {
constexpr int tokens = 97, k = 4, experts = 8, units = 32;
struct Data {
  unsigned events[1], counts[experts], pairs[experts * tokens];
  int ids[tokens * k];
  float weights[tokens * k];
  alignas(16) float scores[tokens * experts];
};
template <bool Internal> __global__ void selectLists(Data *d) {
  int unit = threadIdx.x / 32;
  jq::l2::route::TokenLists lists{d->counts, d->pairs, tokens, {d->events}, 0};
  jq::l2::route::TopkSelect<16, 32>::select<float, Internal>(
      1, d->scores, d->ids, d->weights, unit * tokens / units, (unit + 1) * tokens / units, tokens,
      tokens, experts, k, true, lists);
}
template <bool Internal> bool checkLists(Data *device) {
  Data input{};
  for (int t = 0; t < tokens; ++t) {
    for (int i = 0; i < k; ++i) {
      auto e = (t + i) % experts;
      input.scores[t * experts + e] = 1;
      input.ids[t * k + i] = Internal ? -1 : e;
      input.weights[t * k + i] = Internal ? 0 : 0.25f;
    }
  }
  check(cudaMemcpy(device, &input, sizeof(input), cudaMemcpyHostToDevice));
  selectLists<Internal><<<1, units * 32>>>(device);
  Data got;
  check(cudaMemcpy(&got, device, sizeof(got), cudaMemcpyDeviceToHost));
  if (got.events[0] != units)
    return false;
  std::array<unsigned, tokens * k> seen{};
  for (int e = 0; e < experts; ++e) {
    if (got.counts[e] > tokens)
      return false;
    for (unsigned i = 0; i < got.counts[e]; ++i) {
      unsigned p = got.pairs[e * tokens + i];
      if (p >= tokens * k || seen[p]++ || got.ids[p] != e ||
          input.scores[p / k * experts + e] != 1 || fabsf(got.weights[p] - 0.25f) > 1e-6f)
        return false;
    }
  }
  for (auto x : seen)
    if (x != 1)
      return false;
  return true;
}
} // namespace
int main() {
  selectDevice();
  Data *d;
  check(cudaMalloc(&d, sizeof(Data)));
  bool ok = checkLists<true>(d) && checkLists<false>(d);
  check(cudaFree(d));
  return ok ? 0 : 1;
}
