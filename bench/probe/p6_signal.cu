#include "common/background.cuh"
#include "jq/l0/async.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/reduce.cuh"
#include "jq/l1/counters.cuh"
using namespace probe;
namespace {
constexpr int rounds = 1000;
struct Sample {
  Tick begin, end, cycles;
  unsigned sink;
};
__device__ bool poll(unsigned *ptr, unsigned target, int delay, Watch w) {
  auto t = globaltimer_ns();
  unsigned v;
  while ((v = ld_acquire_gpu(ptr)) < target) {
    if (w.expired(t, 2, target, v))
      return false;
    if (delay) {
      __nanosleep(delay);
      delay = min(delay * 2, 1024);
    }
  }
  return true;
}
__global__ void ping(int *roles, unsigned *flags, int sleep, Sample *sample, Watch w) {
  int r = roles[sm_id()];
  if (r < 0)
    return;
  if (threadIdx.x == 32 && sleep < 0) {
    // The device poll has no cancellation point. Bound the entire exchange from a
    // second warp and unblock both endpoints if either one stops advancing.
    if (!w.flag(flags + 64 + r, 1, 4096)) {
      st_release_gpu(flags, rounds);
      st_release_gpu(flags + 32, rounds);
    }
    return;
  }
  if (threadIdx.x)
    return;
  jq::l1::Counters events{flags};
  unsigned mine = 32 * r, peer = 32 * (1 - r);
  auto t = globaltimer_ns();
  for (unsigned i = 1; i <= rounds; ++i) {
    if (r) {
      if (sleep < 0)
        while (!events.ready(mine, i)) {
        }
      else if (!poll(flags + mine, i, sleep, w))
        return;
    }
    if (sleep < 0)
      events.notify(peer);
    else
      st_release_gpu(flags + peer, i);
    if (!r) {
      if (sleep < 0)
        while (!events.ready(mine, i)) {
        }
      else if (!poll(flags + mine, i, sleep, w))
        return;
    }
  }
  if (!r) {
    sample->begin = t;
    sample->end = globaltimer_ns();
  }
  if (sleep < 0)
    st_release_gpu(flags + 64 + r, 1);
}
__global__ void signal(int mode, Sample *log, Watch w) {
  __shared__ uint64_t bar;
  __shared__ unsigned count;
  auto r = cluster_rank();
  if (!threadIdx.x) {
    count = 0;
    fence_proxy_async_shared();
    mbar_init(&bar, 1);
    fence_mbar_init();
  }
  cluster_arrive();
  cluster_wait();
  auto start = globaltimer_ns();
  auto c = clock64();
  if (!mode) {
    for (int i = 0; i < rounds; i++) {
      cluster_arrive();
      cluster_wait();
    }
  } else if (!threadIdx.x) {
    auto addr = mapa(&bar, 1 - r);
    for (int i = 0; i < rounds; i++) {
      if (mode == 2)
        mbar_arrive_expect_tx(&bar, 4);
      if (r && !w.wait(&bar, i % 2))
        break;
      if (mode == 2)
        red_async_inc(mapa(&count, 1 - r), ~0u, addr);
      else
        remote_arrive(addr);
      if (!r && !w.wait(&bar, i % 2))
        break;
    }
  }
  if (!threadIdx.x && !r) {
    log->cycles = clock64() - c;
    log->begin = start;
    log->end = globaltimer_ns();
  }
  cluster_arrive();
  cluster_wait();
}
__global__ void interference(int *roles, int k, int sleep, unsigned *flag, Sample *log,
                             Traffic bg) {
  extern __shared__ __align__(1024) unsigned char ring[];
  int role = roles[sm_id()];
  if (role < 0) {
    bg.stream(ring);
    return;
  }
  if (role == k) {
    if (threadIdx.x < 32)
      bg.stream(ring);
    if (threadIdx.x == 32 && bg.ready() && (sleep < 0 || bg.watch.flag(flag + 32, k))) {
      delay_ns(50000);
      auto t = globaltimer_ns();
      st_release_gpu(flag, 1);
      log[k].begin = t;
      if (sleep < 0)
        atom_add_acq_rel_gpu(bg.control + 1, k);
    }
  } else if (!threadIdx.x && sleep >= 0) {
    atom_add_acq_rel_gpu(flag + 32, 1);
    if (poll(flag, 1, sleep, bg.watch))
      log[role].end = globaltimer_ns();
    bg.done();
  }
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    opt_in(ping, d.one);
    opt_in(signal, d.one);
    opt_in(interference, d.one);
    Streamer bg(d);
    Buffer<unsigned> flags(2 * 32 + 2);
    Buffer<Sample> log(d.sms);
    handle([&](Args &args) {
      int test = args.num("q"), delay = args.num("sleep");
      Roles map(d);
      Samples ns, cycles, bw;
      Json result;
      if (test == 1 || test == 2) {
        int cs = args.num("cs"), mode = args.num("mode");
        if (test == 1) {
          map.assign(args.num("a", d.ids.front()), 0);
          map.assign(args.num("b", d.ids.back()), 1);
        }
        auto *ptr = map.upload();
        auto time = d.measure(
            [&]() {
              if (test == 1)
                check(Launch(d.sms, 64, d.one, 0, true)
                          .launch(ping, ptr, flags.p, delay, log.p, d.watch));
              else
                check(Launch(cs, 32, d.one, cs, true).launch(signal, mode, log.p, d.watch));
            },
            [&]() { flags.zero(); },
            [&](int) {
              auto s = log.read(1)[0];
              auto divisor = double(rounds) * (test == 1 || mode ? 2 : 1);
              ns.push_back((s.end - s.begin) / divisor);
              cycles.push_back(s.cycles / divisor);
            },
            true);
        result.add("ns", stats(ns)).add("event_us", stats(time));
        if (test == 2)
          result.add("cycles", stats(cycles));
      } else if (test == 4) {
        int k = args.num("k");
        for (int i = 0; i <= k; i++)
          map.assign(d.ids[i], i);
        auto *roles = map.upload();
        auto traffic = bg.setup(d, k, d.sms - k);
        auto time = d.measure(
            [&]() {
              check(Launch(d.sms, 64, d.one, 0, true)
                        .launch(interference, roles, k, delay, flags.p, log.p, traffic));
            },
            [&]() {
              flags.zero();
              bg.reset();
            },
            [&](int) {
              auto v = log.read(k + 1);
              if (delay >= 0)
                for (int i = 0; i < k; ++i)
                  ns.push_back(double(v[i].end) - v[k].begin);
              bw.push_back(bg.bandwidth());
            },
            true);
        result.add("bg_GBs", quantile(bw)).add("event_us", stats(time));
        if (delay >= 0)
          result.add("wake_ns", stats(ns));
      } else
        throw std::runtime_error("invalid q");
      return result;
    });
  });
}
