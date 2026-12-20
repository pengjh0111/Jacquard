#include "common/probe.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l2/mma/fragment.cuh"

using namespace probe;
namespace {
template <int S, int N, int K, int PageK>
__global__ void resident(int pages, Tick *elapsed, float *result) {
  extern __shared__ __align__(1024) unsigned char data[];
  for (int j = threadIdx.x; j < (64 * S + N) * PageK * 2; j += blockDim.x)
    data[j] = 0;
  fence_proxy_async_shared();
  __syncthreads();
  using Shape = jq::l2::mma::Tile<cutlass::bfloat16_t, N, S, PageK, (N >= 128)>;
  typename Shape::Math state;
  auto begin = globaltimer_ns();
  state.zero();
  state.fence();
  wgmma_fence();
#pragma unroll 1
  for (int i = 0; i < pages; ++i) {
    Shape::step(state, data, data + Shape::weightBytes, 0);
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

template <int S, int K, int PageK, int N = 8> Json point(Device &d, int n) {
  if (n != N) {
    if constexpr (N < 64 || (N < 256 && S == 1))
      return point<S, K, PageK, (N < 128 ? N * 2 : N + 64)>(d, n);
    throw std::runtime_error("invalid step n=" + std::to_string(n));
  }
  Buffer<Tick> elapsed(1);
  Buffer<float> result(jq::threadsPerGroup);
  int bytes = (64 * S + N) * PageK * 2;
  opt_in(resident<S, N, K, PageK>, bytes);
  Launch launch(1, jq::threadsPerGroup, bytes);
  auto time = [&](int pages) {
    Samples ns;
    d.measure([&] { check(launch.launch(resident<S, N, K, PageK>, pages, elapsed.p, result.p)); },
              [] {}, [&](int) { ns.push_back(elapsed.read()[0]); });
    return ns;
  };
  constexpr int shortRun = 8, longRun = 64;
  auto a = time(shortRun), b = time(longRun), mid = time((shortRun + longRun) / 2);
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
      .add("samples_short", a)
      .add("samples_mid", mid)
      .add("samples_long", b)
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
      auto invoke = [&]<int PageK>() {
        if (s == 1)
          return k == 1 ? point<1, 1, PageK>(d, n) : point<1, 2, PageK>(d, n);
        if (s == 2)
          return k == 1 ? point<2, 1, PageK>(d, n) : point<2, 2, PageK>(d, n);
        throw std::runtime_error("invalid step s=" + std::to_string(s));
      };
      switch (a.num("page", 64)) {
      case 64:
        return invoke.template operator()<64>();
      case 128:
        return invoke.template operator()<128>();
      case 256:
        return invoke.template operator()<256>();
      default:
        throw std::runtime_error("invalid step page");
      }
    });
  });
}
