#include "common/probe.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l1/commands.cuh"
#include "jq/l2/mma/mma_step.cuh"

using namespace probe;
namespace {
constexpr int commands = 256;
template <int I> __device__ __forceinline__ float handler(const unsigned char *data) {
  jq::l2::mma::MmaStep<cutlass::bfloat16_t, 64, 1, 8 * (I + 1)> state;
  state.zero();
  state.step(data, data + 64 * 128);
  wgmma_wait<0>();
  state.fence();
  return state.acc[0][0];
}
template <int I, int K>
__device__ __forceinline__ float direct(const unsigned char *data, int run) {
  float x = 0;
#pragma unroll 1
  for (int i = 0; i < run; ++i)
    x += handler<I>(data);
  if constexpr (I + 1 < K)
    x += direct<I + 1, K>(data, run);
  return x;
}

template <int K, bool queued> __global__ void dispatch(int run, Tick *elapsed, float *result) {
  __shared__ __align__(1024) unsigned char data[(64 + 128) * 128];
  __shared__ jq::l1::Command items[commands];
  __shared__ uint32_t tail;
  jq::l1::CommandQueue q{{items, &tail}};
  for (int i = threadIdx.x; i < sizeof(data); i += blockDim.x)
    data[i] = 0;
  if constexpr (queued) {
    if (!threadIdx.x)
      for (int i = 0; i < commands; ++i) {
        jq::l1::Command cmd{};
        cmd.variant = (i / run) % K;
        q.publish(i, cmd);
      }
  }
  fence_proxy_async_shared();
  __syncthreads();
  float sink = 0;
  auto start = clock64();
  if constexpr (queued) {
#pragma unroll 1
    for (int i = 0; i < commands; ++i) {
      switch (q.get(i).variant) {
      case 0:
        if constexpr (K > 0)
          sink += handler<0>(data);
        break;
      case 1:
        if constexpr (K > 1)
          sink += handler<1>(data);
        break;
      case 2:
        if constexpr (K > 2)
          sink += handler<2>(data);
        break;
      case 3:
        if constexpr (K > 3)
          sink += handler<3>(data);
        break;
      case 4:
        if constexpr (K > 4)
          sink += handler<4>(data);
        break;
      case 5:
        if constexpr (K > 5)
          sink += handler<5>(data);
        break;
      case 6:
        if constexpr (K > 6)
          sink += handler<6>(data);
        break;
      case 7:
        if constexpr (K > 7)
          sink += handler<7>(data);
        break;
      case 8:
        if constexpr (K > 8)
          sink += handler<8>(data);
        break;
      case 9:
        if constexpr (K > 9)
          sink += handler<9>(data);
        break;
      case 10:
        if constexpr (K > 10)
          sink += handler<10>(data);
        break;
      case 11:
        if constexpr (K > 11)
          sink += handler<11>(data);
        break;
      case 12:
        if constexpr (K > 12)
          sink += handler<12>(data);
        break;
      case 13:
        if constexpr (K > 13)
          sink += handler<13>(data);
        break;
      case 14:
        if constexpr (K > 14)
          sink += handler<14>(data);
        break;
      case 15:
        if constexpr (K > 15)
          sink += handler<15>(data);
        break;
      }
    }
  } else {
#pragma unroll 1
    for (int i = 0; i < commands; i += K * run)
      sink += direct<0, K>(data, run);
  }
  auto end = clock64();
  if (!threadIdx.x)
    *elapsed = end - start;
  result[threadIdx.x] = sink;
}
template <int K = 1> Json point(Device &d, int handlers, int run) {
  if (handlers != K) {
    if constexpr (K < 16)
      return point<K * 2>(d, handlers, run);
    throw std::runtime_error("invalid handlers=" + std::to_string(handlers));
  }
  if (run <= 0 || commands % (K * run))
    throw std::runtime_error("invalid group length");
  Buffer<Tick> cycles(2);
  Buffer<float> result(jq::threadsPerGroup);
  Samples base, queued, delta;
  Launch launch(1, jq::threadsPerGroup);
  d.measure(
      [&] {
        check(launch.launch(dispatch<K, false>, run, cycles.p, result.p));
        check(launch.launch(dispatch<K, true>, run, cycles.p + 1, result.p));
      },
      [] {},
      [&](int) {
        auto v = cycles.read();
        base.push_back(double(v[0]) / commands);
        queued.push_back(double(v[1]) / commands);
        delta.push_back(queued.back() - base.back());
      });
  return Json().add("direct", stats(base)).add("queued", stats(queued)).add("cycles", stats(delta));
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    handle([&](Args &a) { return point(d, a.num("handlers"), a.num("run")); });
  });
}
