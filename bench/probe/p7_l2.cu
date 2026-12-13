#include "common/roles.cuh"
#include "common/streamer.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/reduce.cuh"
#include <random>
using namespace probe;
namespace {
constexpr int lines = 4096;
__global__ void chase(const unsigned *links, unsigned head, unsigned words, unsigned *latency) {
  if (threadIdx.x)
    return;
  unsigned p = head;
  for (int i = 0; i < lines; i++)
    p = ld_cg(links + p);
  auto *row = latency + sm_id() * lines;
  for (int i = 0; i < lines; i++) {
    auto t = clock64();
    p = ld_cg(links + p);
    if (p >= words)
      return;
    row[i] = clock64() - t;
  }
}
Json partition(Device &d) {
  Buffer<unsigned> links(64 * MiB / 4), times(d.limit * lines);
  vector<unsigned> order(links.n / 32), host(links.n);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937(7));
  for (int i = 0; i < lines; ++i)
    host[32 * order[i]] = 32 * order[(i + 1) % lines];
  links.put(host);
  times.zero();
  opt_in(chase, d.one);
  auto sample = d.measure(
      [&]() {
        check(Launch(d.sms, 32, d.one, 0, true)
                  .launch(chase, links.p, 32 * order[0], unsigned(links.n), times.p));
      },
      []() {}, [](int) {}, true);
  auto raw = times.read();
  vector<vector<unsigned>> rows;
  for (auto sm : d.ids)
    rows.emplace_back(raw.begin() + sm * lines, raw.begin() + (sm + 1) * lines);
  return Json().add("cycles", rows).add("event_us", stats(sample));
}
enum Mode { Cold, Hot, Timed };
struct Window {
  int *roles;
  const CUtensorMap *desc;
  const unsigned char *source;
  unsigned *flag;
  unsigned *latency;
  int pages, delay, policy, mode;
  Traffic bg;
};
__global__ void retain(Window w) {
  extern __shared__ __align__(1024) unsigned char ring[];
  auto *bar = reinterpret_cast<uint64_t *>(ring + pageBytes);
  int role = w.roles[sm_id()];
  if (role < 0) {
    w.bg.stream(ring, (w.policy & 2) != 0);
    return;
  }
  if (threadIdx.x)
    return;
  mbar_init(bar, 1);
  fence_mbar_init();
  if (!w.bg.ready())
    return;
  if (!role) {
    if (w.mode == Timed) {
      auto hint = (w.policy & 1) ? evict_last() : 0;
      for (int i = 0; i < w.pages; i++) {
        if (w.policy == 4)
          prefetch_l2(w.source + pageBytes * i, pageBytes);
        else {
          mbar_arrive_expect_tx(bar, pageBytes);
          if (hint)
            tma_hint(ring, w.desc, bar, 0, i * 128, hint);
          else
            tma_load_2d(ring, w.desc, bar, 0, i * 128);
          if (!w.bg.watch.wait(bar, i % 2))
            return;
        }
      }
      delay_ns(w.delay);
    }
    st_release_gpu(w.flag, 1);
  } else {
    if (!w.bg.watch.flag(w.flag, 1))
      return;
    int phase = 0;
    for (int i = 0; i < w.pages; i++) {
      for (int j = 0; j < 1 + (w.mode == Hot); ++j) {
        mbar_arrive_expect_tx(bar, pageBytes);
        auto t = clock64();
        tma_load_2d(ring, w.desc, bar, 0, i * 128);
        if (!w.bg.watch.wait(bar, phase))
          return;
        w.latency[i] = clock64() - t;
        phase ^= 1;
      }
    }
    w.bg.done();
  }
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Streamer bg(d);
    Pages x(4 * MiB);
    auto desc = x.encode(128);
    Buffer<unsigned> flag(1), latency(4 * MiB / pageBytes);
    opt_in(retain, d.one);
    handle([&](Args &a) {
      auto test = a.get("test");
      if (test == "L3")
        return partition(d);
      int sender = a.num("a"), receiver = a.num("b"), pages = a.num("kb") * KiB / pageBytes;
      int mode = a.num("mode"), policy = a.num("policy"), delay = a.num("us") * 1000;
      bool stream = a.num("bg");
      Roles roles(d);
      roles.assign(sender, 0);
      roles.assign(receiver, 1);
      Window w{roles.upload(),
               desc,
               reinterpret_cast<unsigned char *>(x.src.p),
               flag.p,
               latency.p,
               pages,
               delay,
               policy,
               mode,
               bg.setup(d, 1, stream ? d.sms - 2 : 0)};
      Samples bandwidth, ns;
      auto times = d.measure([&]() { check(Launch(d.sms, 32, d.one, 0, true).launch(retain, w)); },
                             [&]() {
                               flag.zero();
                               bg.reset();
                             },
                             [&](int) {
                               for (auto c : latency.read(pages))
                                 ns.push_back(c / d.frequency[receiver]);
                               bandwidth.push_back(bg.bandwidth());
                             },
                             true, true);
      return Json()
          .add("event_us", stats(times))
          .add("latency_ns", stats(ns))
          .add("samples", ns)
          .add("bg_GBs", quantile(bandwidth));
    });
  });
}
