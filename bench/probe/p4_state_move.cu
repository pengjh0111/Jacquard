#include "common/background.cuh"
#include "common/streamer.cuh"
#include "jq/l0/async.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/reduce.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l2/mma/mma_chain_ss.cuh"
using namespace probe;
namespace {
enum Path { Direct, S1a, S1b, S2a, S2b, S3a, S3b };
struct Sample {
  Tick start, send, cycles, delivered, finish, localStart, localSend, localReady, localEnd;
  int target;
  unsigned sm;
};
struct Transfer {
  int path;
  bool full, chain;
  int *peer;
  uint4 *slots;
  unsigned *flags;
  Sample *logs;
  Traffic stream;
};
constexpr int matrix = 24 * KiB;
template <int N> __global__ void handoff(Transfer x) {
  extern __shared__ __align__(1024) unsigned char mem[];
  constexpr int bytes = 64 * N * 4, vec = N / 8;
  int sm = sm_id(), wg = threadIdx.x / 128, t = threadIdx.x % 128;
  bool cluster = x.path == S2a || x.path == S2b, global = x.path >= S3a;
  int peer = x.peer[sm], rank = cluster_rank();
  if (cluster && !x.full && cluster_id() != 0 || !cluster && peer < 0) {
    x.stream.stream(mem);
    return;
  }
  bool send = x.full || (!wg && (cluster ? !rank : !global || sm < peer));
  bool take = x.full || (x.path == S1b ? wg == 1 : !wg && (cluster ? rank : !global || sm > peer));
  int id = 2 * blockIdx.x + wg;
  auto *bars = reinterpret_cast<uint64_t *>(mem + matrix + 4 * bytes);
  auto *recv = reinterpret_cast<uint4 *>(mem + matrix + bytes * wg);
  auto *scratch = recv + 2 * bytes / 16;
  auto *bar = bars + wg;
  if (!t) {
    mbar_init(bar, 1);
    fence_mbar_init();
    if (take && (cluster || x.path == S3b))
      mbar_arrive_expect_tx(bar, bytes);
  }
  for (int i = threadIdx.x; i < matrix / 4; i += blockDim.x)
    reinterpret_cast<unsigned *>(mem)[i] = 0x3f803f80;
  fence_proxy_async_shared();
  __syncthreads();
  if (cluster) {
    cluster_arrive();
    cluster_wait();
  }
  if (x.stream.ready() && (send || take)) {
    jq::l2::mma::MmaChainSS<cutlass::bfloat16_t, 64, N> state;
    auto &f = state.acc;
#pragma unroll
    for (int i = 0; i < N / 2; i++)
      f[i] = float(t + i);
    int target = x.path == S1b ? id ^ 1 : cluster ? id ^ 2 : global ? peer * 2 + wg : id;
    int index = 2 * sm + wg;
    auto &log = x.logs[global ? index : id];
    auto sync = [&]() { named_bar_sync(1 + wg, 128); };
    auto pack = [&](int i) {
      return make_uint4(__float_as_uint(f[i * 4]), __float_as_uint(f[i * 4 + 1]),
                        __float_as_uint(f[i * 4 + 2]), __float_as_uint(f[i * 4 + 3]));
    };
    sync();
    auto start = globaltimer_ns();
    auto localStart = clock64();
    if (send && x.chain) {
      state.step(mem, mem + 8192, true);
      if (x.path != Direct) {
        wgmma_wait<0>();
        state.fence_accumulator();
      }
    }
    auto tx = globaltimer_ns();
    auto c = clock64();
    if (send && x.path != Direct) {
      int other = 1 - rank;
      auto *local = x.path == S1a   ? recv
                    : x.path == S1b ? reinterpret_cast<uint4 *>(mem + matrix + bytes * (1 - wg))
                                    : scratch;
#pragma unroll
      for (int j = 0; j < vec; j++) {
        int i = t + 128 * j;
        auto v = pack(j);
        if (x.path == S2a)
          st_async(mapa(recv + i, other), v, mapa(bar, other));
        else if (x.path == S3a)
          st_global(x.slots + target * bytes / 16 + i, v);
        else
          st_shared(local + i, v);
      }
      if (x.path == S2b || x.path == S3b)
        fence_proxy_async_shared();
      sync();
      if (!t) {
        if (x.path == S1b)
          mbar_arrive(bars + 1 - wg);
        if (x.path == S2b)
          bulk_peer(mapa(recv, other), scratch, bytes, mapa(bar, other));
        if (x.path == S3b) {
          bulk_out(x.slots + target * bytes / 16, scratch, bytes);
          bulk_commit();
          bulk_wait();
        }
        if (global)
          st_release_gpu(x.flags + target, 1);
      }
    }
    Tick cost = clock64() - c;
    if (take && x.path != Direct) {
      if (!t && global) {
        x.stream.watch.flag(x.flags + index, 1);
        if (x.path == S3b)
          bulk_in(recv, x.slots + index * bytes / 16, bytes, bar);
      }
      if (!t && x.path != S1a && x.path != S3a)
        x.stream.watch.wait(bar, 0);
      sync();
#pragma unroll
      for (int j = 0; j < vec; j++) {
        int i = t + 128 * j;
        auto v = x.path == S3a ? ld_global(x.slots + index * bytes / 16 + i) : ld_shared(recv + i);
        f[j * 4] = __uint_as_float(v.x);
        f[j * 4 + 1] = __uint_as_float(v.y);
        f[j * 4 + 2] = __uint_as_float(v.z);
        f[j * 4 + 3] = __uint_as_float(v.w);
      }
      state.fence_accumulator();
      sync();
    }
    auto localReady = clock64();
    auto ready = globaltimer_ns();
    if (take && x.chain) {
      state.step(mem, mem + 8192, false);
      wgmma_wait<0>();
      state.fence_accumulator();
      sync();
    }
    auto localEnd = clock64();
    auto finish = globaltimer_ns();
    if (take) {
      auto *sink = reinterpret_cast<volatile float *>(mem + matrix + wg * bytes);
#pragma unroll
      for (int i = 0; i < N / 2; i++)
        sink[t + 128 * i] = f[i];
    }
    if (!t) {
      if (send) {
        log.localStart = localStart;
        log.localSend = c;
        log.start = start;
        log.send = tx;
        log.target = target;
        log.cycles = cost;
        log.sm = sm;
      }
      if (take) {
        log.localReady = localReady;
        log.localEnd = localEnd;
        log.delivered = ready;
        log.finish = finish;
        x.stream.done();
      }
    }
  }
  if (cluster) {
    cluster_arrive();
    cluster_wait();
  }
}
template <int N> Json run(Device &d, Streamer &stream, Args &a) {
  int path = a.num("path");
  bool full = a.num("full"), bg = a.num("bg"), chain = a.num("chain");
  int left = a.num("a", d.ids[0]), right = a.num("b", d.ids[1]);
  bool cluster = path == S2a || path == S2b;
  int participants = full ? d.sms : cluster || path >= S3a ? 2 : 1;
  Roles peer(d);
  if (full) {
    for (int i = 0; i < d.sms; i++)
      peer.assign(d.ids[i], d.ids[i ^ 1]);
  } else {
    peer.assign(left, right);
    if (path >= S3a)
      peer.assign(right, left);
  }
  int bytes = 64 * N * 4;
  int smem = std::max(d.one, matrix + 4 * bytes + 16);
  opt_in(handoff<N>, smem);
  Buffer<unsigned> flags(2 * d.limit);
  Buffer<uint4> slots(2 * d.limit * bytes / 16);
  Buffer<Sample> logs(2 * d.limit);
  Transfer x{path,    full,
             chain,   peer.upload(),
             slots.p, flags.p,
             logs.p,  stream.setup(d, full ? 2 * d.sms : 1, bg ? d.sms - participants : 0)};
  Samples elapsed, send, traffic, rate, chainTime;
  auto times = d.measure(
      [&]() { check(Launch(d.sms, 256, smem, cluster ? 2 : 0, true).launch(handoff<N>, x)); },
      [&]() {
        flags.zero();
        logs.zero();
        stream.reset();
      },
      [&](int) {
        auto v = logs.read();
        Tick first = ~Tick(0), last = 0;
        int count = 0;
        for (auto l : v)
          if (l.start) {
            auto &r = v.at(l.target);
            first = std::min(first, l.send);
            last = std::max(last, r.delivered);
            elapsed.push_back(path <= S1b ? double(r.localReady - l.localSend) / d.frequency[l.sm]
                                          : double(r.delivered) - l.send);
            send.push_back(l.cycles);
            chainTime.push_back(path <= S1b ? double(r.localEnd - l.localStart) / d.frequency[l.sm]
                                            : double(r.finish) - l.start);
            count++;
          }
        if (!full && path <= S1b && elapsed.back() > 0)
          rate.push_back(bytes / elapsed.back());
        else if (last > first)
          rate.push_back(double(count) * bytes / (last - first));
        traffic.push_back(stream.bandwidth());
      },
      true);
  Json out;
  if (path != Direct)
    out.add("latency_ns", stats(elapsed))
        .add("sender_cycles", stats(send))
        .add("total_GBs", stats(rate));
  if (chain)
    out.add("chain_ns", stats(chainTime));
  background_result(out, d, stream, x.stream.background, traffic);
  return out.add("event_us", stats(times));
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Streamer bg(d);
    handle([&](Args &a) {
      switch (a.num("n")) {
      case 8:
        return run<8>(d, bg, a);
      case 16:
        return run<16>(d, bg, a);
      case 32:
        return run<32>(d, bg, a);
      case 64:
        return run<64>(d, bg, a);
      case 128:
        return run<128>(d, bg, a);
      default:
        throw std::runtime_error("invalid N");
      }
    });
  });
}
