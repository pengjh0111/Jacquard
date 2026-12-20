#include "common/streamer.cuh"
#include "jq/l1/pool.cuh"
#include "jq/l2/ctrl/controller.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/pack_rows.cuh"
#include "jq/l2/mem/tma_rows.cuh"
#include "jq/l2/xform/partial.cuh"

using namespace probe;
namespace {
using namespace jq::l2::ctrl;
using T = cutlass::bfloat16_t;
using namespace jq::l1;
constexpr unsigned iterations = 64;
struct Trial {
  uint64_t ns[5];
  unsigned events[4 * 256], ids[iterations], mail[2 * 256], pairs[64];
  uint64_t words[iterations * 2];
  Credit index[2 * 256];
  Progress progress;
  Variant variants[2];
  unsigned loads[2 * 256], count;
};
__global__ void costs(Trial *t) {
  __shared__ Pool<8> pool;
  if (!threadIdx.x) {
    pool.init(8);
    auto begin = globaltimer_ns();
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
      auto token = pool.acquire(1, false);
      if (!token)
        __trap();
      pool.release(token);
    }
    t->ns[0] = globaltimer_ns() - begin;
    LeaseTable table{t->words, 1};
    begin = globaltimer_ns();
    for (int i = 0; i < iterations; ++i)
      if (!table.issue(i, table.grant(0), 0))
        __trap();
    t->ns[1] = globaltimer_ns() - begin;
    Inbox box{t->mail, iterations, t->events, t->events + 1};
    begin = globaltimer_ns();
    for (unsigned i = 0; i < iterations; ++i) {
      unsigned value;
      if (!box.publish(i) || !box.receive(value) || value != i)
        __trap();
    }
    t->ns[2] = globaltimer_ns() - begin;
    begin = globaltimer_ns();
    for (unsigned i = 0; i < iterations; ++i)
      t->progress.publish(i, i, i, false);
    t->ns[3] = globaltimer_ns() - begin;
  }
  __syncwarp();
  LeaseTable table{t->words + iterations, 1};
  auto begin = globaltimer_ns();
  if (threadIdx.x < 2) {
    for (unsigned i = 0; i < iterations; ++i) {
      auto grant = table.grant(0);
      if (threadIdx.x)
        table.migrate(i, grant, 0, 1);
      else
        table.issue(i, grant, 0);
      __syncwarp(3);
    }
  }
  if (!threadIdx.x)
    t->ns[4] = globaltimer_ns() - begin;
}
struct Transfer {
  Trial *t;
  __device__ unsigned transfer(unsigned id, unsigned from, unsigned to, float, float, bool,
                               uint64_t when) {
    t->ns[1] = when;
    return 0;
  }
};
template <unsigned W> __global__ void roundTrip(Trial *t) {
  __shared__ Controller<W> controller;
  __shared__ PhaseStorage<1, W, 256> storage;
  Mailboxes mail{t->mail, t->events, 1, t->index, 1};
  LeaseTable table{t->words, 1};
  if (blockIdx.x) {
    if (!threadIdx.x) {
      unsigned id;
      while (!mail.at(0, 1).receive(id) && !mail.at(0, 0).receive(id)) {
      }
      if (!table.issue(id, table.grant(W - 1), 0))
        __trap();
      t->ns[2] = globaltimer_ns() - t->ns[1];
    }
    return;
  }
  Bootstrap b(storage, {t->variants, t->loads, {{16, 16}, {1, 1}}, 1, W, 1, 1, 1, 0, 0});
  b.build(b.params, &t->count);
  controller.init(b);
  auto i = threadIdx.x;
  ControlParams p{1, 1u << 15, 1, 0, 1, 0, 1u << 16, 1};
  if (i < W)
    controller.workers[i].speed = 1;
  __syncthreads();
  auto start = globaltimer_ns();
  if (i < W)
    controller.workers[i].update(t->progress.sample(), p);
  __syncthreads();
  auto moved = controller.decide(b, table, mail, p, 0, Transfer{t});
  if (!i) {
    if (moved != 1)
      __trap();
    t->ns[0] = globaltimer_ns() - start;
  }
}
struct Phases {
  Trial *t;
  __device__ void operator()(int phase) const {
    if (!threadIdx.x)
      t->ns[phase] = globaltimer_ns();
  }
};
template <int N> __global__ void reduceParts(Trial *t, float *slots, int parts) {
  __shared__ unsigned winner;
  float acc[1][N / 2];
  for (auto &v : acc[0])
    v = float(threadIdx.x + 1);
  jq::l2::xform::LastArrival merge{slots, {t->events}, 0, 1, &winner};
  Phases stamp{t};
  for (int p = 0; p < parts; ++p) {
    stamp(0);
    if (merge.merge(p, parts, acc, stamp)) {
      slots[threadIdx.x] = acc[0][0];
      stamp(3);
    }
    __syncthreads();
  }
  if (!threadIdx.x)
    for (int i = 0; i < 3; ++i)
      t->ns[i] = t->ns[i + 1] - t->ns[i];
}

template <int N, int H>
__global__ void activate(Trial *t, T *src, T *packed, const CUtensorMap *map) {
  __shared__ __align__(1024) uint8_t tile[N * 128];
  __shared__ uint64_t bar;
  if (!threadIdx.x) {
    mbar_init(&bar, jq::warpSize);
    fence_mbar_init();
  }
  for (unsigned i = threadIdx.x; i < N; i += blockDim.x)
    t->pairs[i] = N - i - 1;
  __syncwarp();
  jq::CsrTokens rows{{0, t->pairs, 1}};
  auto start = globaltimer_ns();
  for (int i = 0; i < iterations; ++i) {
    jq::l2::mem::GatherRows<T, N, 64>::template issue<1>(tile, src, H, rows, N, i % (H / 64), &bar);
    mbar_wait_parity(&bar, i % 2);
  }
  auto gathered = globaltimer_ns();
  jq::l2::mem::pack_rows(packed, src, rows, N, H, 0, 1);
  __syncwarp();
  auto permuted = globaltimer_ns();
  for (int i = 0; i < iterations; ++i) {
    jq::l2::mem::TmaRows<T, N, 64>::issue(tile, map, &bar, i % (H / 64) * N, 0, N);
    mbar_wait_parity(&bar, i % 2);
  }
  auto end = globaltimer_ns();
  if (!threadIdx.x) {
    t->ns[0] = (gathered - start) / iterations;
    t->ns[1] = permuted - gathered;
    t->ns[2] = (end - permuted) / iterations;
  }
}
template <class Run>
Json sample(Device &d, Trial &init, Run run, vector<string> keys, int divisor = 1) {
  Buffer<Trial> dev(1);
  vector<Samples> series(keys.size());
  d.measure([&] { run(dev.p); }, [&] { dev.put({init}); },
            [&](int) {
              auto row = dev.read()[0];
              for (unsigned i = 0; i < series.size(); ++i)
                series[i].push_back(double(row.ns[i]) / divisor);
            });
  Json out;
  for (unsigned i = 0; i < keys.size(); ++i)
    out.add(keys[i], series[i]);
  return out;
}
template <int N = 8> Json point(Device &d, Trial &init, string kind, int n, int h, int parts) {
  if (n != N) {
    if constexpr (N < 64)
      return point<N * 2>(d, init, kind, n, h, parts);
    throw std::runtime_error("unsupported probe width");
  }
  if (kind == "reduce") {
    Buffer<float> slots(parts * 64 * N);
    return sample(d, init,
                  [&](Trial *t) {
                    check(Launch(1, jq::threadsPerGroup).launch(reduceParts<N>, t, slots.p, parts));
                  },
                  {"write", "release", "sum"});
  }
  if (kind != "strategy")
    throw std::runtime_error("unknown worker measurement");
  Pages packed(N * h * sizeof(T));
  Buffer<T> src(N * h);
  src.zero();
  auto map = packed.encode(N);
  return sample(
      d, init,
      [&](Trial *t) {
        auto measure = [&]<int H>() {
          check(Launch(1, jq::warpSize)
                    .launch(activate<N, H>, t, src.p, reinterpret_cast<T *>(packed.src.p), map));
        };
        if (h == 1024)
          measure.template operator()<1024>();
        else if (h == 4096)
          measure.template operator()<4096>();
        else
          throw std::runtime_error("invalid strategy depth");
      },
      {"gather", "permute", "tma"});
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    handle([&](Args &a) {
      Trial init{};
      string kind = a.get("kind");
      if (kind == "lease")
        return sample(
            d, init, [](Trial *t) { check(Launch(1, jq::warpSize).launch(costs, t)); },
            {"pool", "cas", "mail", "progress", "race"}, iterations);
      if (kind == "control") {
        auto run = [&]<unsigned W>() {
          init.variants[1] = {8, 1, Strategy::stream, {1, 1}, {0, 0}};
          init.count = 1;
          std::fill_n(init.loads, 2 * (W - 1), 100);
          return sample(d, init,
                        [](Trial *t) { check(Launch(2, 256, 0, 0, true).launch(roundTrip<W>, t)); },
                        {"round", "stamp", "transfer"});
        };
        switch (a.num("w")) {
        case 4:
          return run.template operator()<4>();
        case 16:
          return run.template operator()<16>();
        case 64:
          return run.template operator()<64>();
        case 128:
          return run.template operator()<128>();
        case 256:
          return run.template operator()<256>();
        default:
          throw std::runtime_error("unsupported worker count");
        }
      }
      auto parts = a.num("parts", 2);
      if (parts < 2 || parts > 8)
        throw std::runtime_error("invalid partial count");
      return point(d, init, kind, a.num("n"), a.num("h", 1024), parts);
    });
  });
}
