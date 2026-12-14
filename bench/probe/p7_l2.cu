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
  Tick *issued, *observed;
  bool reverse;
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
        w.issued[i] = globaltimer_ns();
        if (w.policy == 5)
          prefetch_l2_hint(w.source + pageBytes * i, pageBytes, hint);
        else if (w.policy == 4)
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
      w.issued[w.pages] = globaltimer_ns();
      delay_ns(w.delay);
    }
    st_release_gpu(w.flag, 1);
  } else {
    if (!w.bg.watch.flag(w.flag, 1))
      return;
    int phase = 0;
    for (int pos = 0; pos < w.pages; ++pos) {
      int i = w.reverse ? w.pages - 1 - pos : pos;
      w.observed[i] = globaltimer_ns();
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
    Pages x(16 * MiB);
    auto desc = x.encode(128);
    Buffer<unsigned> flag(1), latency(x.src.n * sizeof(unsigned) / pageBytes);
    Buffer<Tick> issued(latency.n + 1), observed(latency.n);
    opt_in(retain, d.one);
    handle([&](Args &a) {
      auto test = a.get("test");
      if (test == "L3")
        return partition(d);
      int sender = a.num("a", d.ids.front()), receiver = a.num("b", d.ids.back()),
          pages = a.num("kb") * KiB / pageBytes;
      int mode = a.num("mode"), policy = a.num("policy"), delay = a.num("us") * 1000;
      if (pages <= 0 || pages > latency.n)
        throw std::runtime_error("P7: invalid page count");
      bool reverse = a.num("reverse");
      bool stream = a.num("bg");
      Roles roles(d);
      roles.assign(sender, 0);
      roles.assign(receiver, 1);
      Window w{roles.upload(),
               desc,
               reinterpret_cast<unsigned char *>(x.src.p),
               flag.p,
               latency.p,
               issued.p,
               observed.p,
               reverse,
               pages,
               delay,
               policy,
               mode,
               bg.setup(d, 1, stream ? d.sms - 2 : 0)};
      Samples bandwidth, ns, ages, spans;
      auto times = d.measure([&]() { check(Launch(d.sms, 32, d.one, 0, true).launch(retain, w)); },
                             [&]() {
                               flag.zero();
                               bg.reset();
                             },
                             [&](int) {
                               for (auto c : latency.read(pages))
                                 ns.push_back(c / d.frequency[receiver]);
                               if (mode == Timed) {
                                 auto start = issued.read(pages + 1), end = observed.read(pages);
                                 spans.push_back(start.back() - start.front());
                                 for (int i = 0; i < pages; ++i)
                                   ages.push_back(end[i] - start[i]);
                               }
                               bandwidth.push_back(bg.bandwidth());
                             },
                             true, true);
      Json row;
      if (mode == Timed) {
        row.add("reader_span_ns", stats(spans)).add("age_ns", stats(ages));
        if (reverse)
          row.add("ages", ages);
      }
      return row.add("event_us", stats(times))
          .add("latency_ns", stats(ns))
          .add("samples", ns)
          .add("bg_GBs", quantile(bandwidth));
    });
  });
}
