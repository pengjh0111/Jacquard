#include "common/probe.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l2/mma/mma_step.cuh"

using namespace probe;
namespace {
constexpr int repeats = 64;
template <int S, int N> __global__ void resident(Tick *elapsed, float *result) {
  extern __shared__ __align__(1024) unsigned char data[];
  for (int j = threadIdx.x; j < (64 * S + N) * 128; j += blockDim.x)
    data[j] = 0;
  fence_proxy_async_shared();
  __syncthreads();
  jq::l2::mma::MmaStep<cutlass::bfloat16_t, 64, S, N> state;
  state.zero();
  auto begin = globaltimer_ns();
#pragma unroll 1
  for (int i = 0; i < repeats; ++i) {
    state.step(data, data + S * 64 * 128);
    wgmma_wait<0>();
    state.fence();
  }
  auto end = globaltimer_ns();
  if (!threadIdx.x)
    *elapsed = end - begin;
  result[threadIdx.x] = state.acc[S - 1][0];
}

template <int S, int N = 8> Json point(Device &d, int n) {
  if (n != N) {
    if constexpr (N < 256)
      return point<S, N * 2>(d, n);
    throw std::runtime_error("invalid step n=" + std::to_string(n));
  }
  Buffer<Tick> elapsed(1);
  Buffer<float> result(jq::threadsPerGroup);
  int bytes = (64 * S + N) * 128;
  opt_in(resident<S, N>, bytes);
  Launch launch(1, jq::threadsPerGroup, bytes);
  Samples ns;
  d.measure([&] { check(launch.launch(resident<S, N>, elapsed.p, result.p)); }, [] {},
            [&](int) { ns.push_back(double(elapsed.read()[0]) / repeats); });
  return Json().add("page_ns", stats(ns));
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    handle([&](Args &a) {
      int s = a.num("s"), n = a.num("n");
      if (s == 1)
        return point<1>(d, n);
      if (s == 2)
        return point<2>(d, n);
      throw std::runtime_error("invalid step s=" + std::to_string(s));
    });
  });
}
