#include "common/probe.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l2/mma/mma_step.cuh"

using namespace probe;
namespace {
template <int S, int N, int K> __global__ void resident(int pages, Tick *elapsed, float *result) {
  extern __shared__ __align__(1024) unsigned char data[];
  for (int j = threadIdx.x; j < (64 * S + N) * 128; j += blockDim.x)
    data[j] = 0;
  fence_proxy_async_shared();
  __syncthreads();
  jq::l2::mma::MmaStep<cutlass::bfloat16_t, 64, S, N> state;
  auto begin = globaltimer_ns();
  state.zero();
#pragma unroll 1
  for (int i = 0; i < pages; ++i) {
    state.step(data, data + S * 64 * 128);
    wgmma_wait<K>();
    state.fence();
  }
  wgmma_wait<0>();
  state.fence();
  auto end = globaltimer_ns();
  if (!threadIdx.x)
    *elapsed = end - begin;
  result[threadIdx.x] = state.acc[S - 1][0];
}

template <int S, int K, int N = 8> Json point(Device &d, int n) {
  if (n != N) {
    if constexpr (N < 256)
      return point<S, K, N * 2>(d, n);
    throw std::runtime_error("invalid step n=" + std::to_string(n));
  }
  Buffer<Tick> elapsed(1);
  Buffer<float> result(jq::threadsPerGroup);
  int bytes = (64 * S + N) * 128;
  opt_in(resident<S, N, K>, bytes);
  Launch launch(1, jq::threadsPerGroup, bytes);
  auto time = [&](int pages) {
    Samples ns;
    d.measure([&] { check(launch.launch(resident<S, N, K>, pages, elapsed.p, result.p)); }, [] {},
              [&](int) { ns.push_back(elapsed.read()[0]); });
    return ns;
  };
  constexpr int shortRun = 8, longRun = 64;
  auto a = time(shortRun), b = time(longRun);
  Samples slopes, intercepts;
  for (size_t i = 0; i < a.size(); ++i) {
    double slope = (b[i] - a[i]) / (longRun - shortRun);
    slopes.push_back(slope);
    intercepts.push_back(a[i] - slope * shortRun);
  }
  return Json()
      .add("short_pages", shortRun)
      .add("long_pages", longRun)
      .add("short_ns", stats(a))
      .add("long_ns", stats(b))
      .add("page_ns", stats(slopes))
      .add("command_ns", stats(intercepts));
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    handle([&](Args &a) {
      int s = a.num("s"), n = a.num("n"), k = a.num("inflight");
      if (k != 1 && k != 2)
        throw std::runtime_error("invalid step inflight=" + std::to_string(k));
      if (s == 1)
        return k == 1 ? point<1, 1>(d, n) : point<1, 2>(d, n);
      if (s == 2)
        return k == 1 ? point<2, 1>(d, n) : point<2, 2>(d, n);
      throw std::runtime_error("invalid step s=" + std::to_string(s));
    });
  });
}
