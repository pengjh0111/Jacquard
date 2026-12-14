#include "common/probe.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include <random>
using namespace probe;
namespace {
constexpr int slots = 16, commands = 1024;
struct Command {
  unsigned kind, payload[7];
};
static_assert(sizeof(Command) == 32);
struct Ring {
  Command data[slots];
  uint64_t full[slots], empty[slots];
};
struct Timing {
  unsigned sm;
  Tick cycles;
  float sink;
};
using Handler = float (*)(float, unsigned char *);
template <int S, int H> __device__ __noinline__ float handler(float seed, unsigned char *data) {
  if constexpr (S) {
#pragma unroll
    for (int i = 0; i < S; i++)
      seed = fmaf(seed, 0.99999f, (H + 1) * 0.0001f);
    return seed;
  } else {
    constexpr int n = 8 * (1 + H / 2);
    jq::l2::mma::MmaStep<cutlass::bfloat16_t, 64, 1, n> chain;
    if constexpr (H % 2) {
#pragma unroll
      for (auto &f : chain.acc[0])
        f = seed;
    } else
      chain.zero();
    chain.step(data, data + 8192);
    wgmma_wait<0>();
    chain.fence();
    return chain.acc[0][0];
  }
}

template <int S> struct Table {
  Handler entries[64];
};
template <int S, size_t... I> constexpr Table<S> table(std::index_sequence<I...>) {
  return {{handler<S, I>...}};
}
template <int S> __device__ Table<S> targets = table<S>(std::make_index_sequence<64>{});

#define FOUR(X, B) X(B) X(B + 1) X(B + 2) X(B + 3)
#define SIXTEEN(X, B) FOUR(X, B) FOUR(X, B + 4) FOUR(X, B + 8) FOUR(X, B + 12)
#define ALL(X) SIXTEEN(X, 0) SIXTEEN(X, 16) SIXTEEN(X, 32) SIXTEEN(X, 48)
template <int S>
__device__ __noinline__ float dispatch(unsigned id, float value, unsigned char *data) {
  switch (id) {
#define CALL(I)                                                                                    \
  case I:                                                                                          \
    return handler<S, I>(value, data);
    ALL(CALL)
#undef CALL
  default:
    return value;
  }
}

template <int S, int Direct>
__device__ __noinline__ void interpret(Ring *ring, unsigned char *data, int method, Timing *result,
                                       Watch watch) {
  float value = 0;
  auto start = clock64();
#pragma unroll 1
  for (int i = 0; i < commands; i++) {
    int slot = i % slots;
    if (!watch.wait(ring->full + slot, (i / slots) & 1))
      return;
    auto cmd = ring->data[slot];
    __syncwarp();
    if (threadIdx.x % 32 == 0)
      mbar_arrive(ring->empty + slot);
    value += __uint_as_float(cmd.payload[0]);
    if constexpr (Direct >= 0)
      value = handler<S, Direct>(value, data);
    else if (method == 1)
      value = dispatch<S>(cmd.kind, value, data);
    else
      value = targets<S>.entries[cmd.kind](value, data);
  }
  named_bar_sync(1, 128);
  auto cycles = clock64() - start;
  if (!threadIdx.x)
    *result = {sm_id(), Tick(cycles), value};
}

template <int S>
__global__ void decode(Command *stream, int method, int fixed, Timing *result, Watch watch) {
  __shared__ __align__(1024) unsigned char pages[8192 + 256 * 128];
  __shared__ Ring ring;
  int t = threadIdx.x;
  for (int i = t; i < sizeof(pages) / 4; i += blockDim.x)
    reinterpret_cast<unsigned *>(pages)[i] = 0x3c003c00;
  if (t < slots) {
    mbar_init(ring.full + t, 1);
    mbar_init(ring.empty + t, 4);
    fence_mbar_init();
  }
  fence_proxy_async_shared();
  __syncthreads();
  if (t >= 128) {
    for (int i = 0; i < commands; i++) {
      int slot = i % slots;
      if (!watch.wait(ring.empty + slot, 1 - ((i / slots) & 1)))
        return;
      if (t < 136)
        reinterpret_cast<unsigned *>(ring.data + slot)[t - 128] =
            reinterpret_cast<unsigned *>(stream + i)[t - 128];
      __syncwarp();
      if (t == 128)
        mbar_arrive(ring.full + slot);
    }
  } else if (method)
    interpret<S, -1>(&ring, pages, method, result, watch);
  else
    switch (fixed) {
#define RUN(I)                                                                                     \
  case I:                                                                                          \
    interpret<S, I>(&ring, pages, method, result, watch);                                          \
    break;
      ALL(RUN)
#undef RUN
    }
}
#undef ALL
#undef SIXTEEN
#undef FOUR
template <int S> Json run(Device &d, Args &a) {
  int method = a.num("method"), fixed = a.num("fixed"), k = a.num("k", 1), r = a.num("run");
  std::mt19937 rng(7);
  vector<Command> host(commands);
  for (int i = 0; i < commands; i++) {
    host[i].kind = method ? (r ? (i / r) % k : i % k) : fixed;
    host[i].payload[0] = 0x3c800000;
  }
  if (!r)
    std::shuffle(host.begin(), host.end(), rng);
  Buffer<Command> stream(commands);
  stream.put(host);
  Buffer<Timing> result(1);
  Samples cycles, ns;
  auto times = d.measure(
      [&]() {
        check(Launch(1, 160).launch(decode<S>, stream.p, method, fixed, result.p, d.watch));
      },
      []() {},
      [&](int) {
        auto v = result.read()[0];
        cycles.push_back(double(v.cycles) / commands);
        ns.push_back(cycles.back() / d.frequency[v.sm]);
      });
  return Json()
      .add("cycles_command", stats(cycles))
      .add("ns_command", stats(ns))
      .add("event_us", stats(times));
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    handle([&](Args &a) {
      switch (a.num("instructions")) {
      case 0:
        return run<0>(d, a);
      case 32:
        return run<32>(d, a);
      case 128:
        return run<128>(d, a);
      case 512:
        return run<512>(d, a);
      default:
        throw std::runtime_error("invalid handler size");
      }
    });
  });
}
