#include "common/probe.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/control.cuh"
using namespace probe;
namespace {
struct Point {
  Tick begin, trigger, end;
  unsigned sm, cluster, rank;
};
__global__ void arrival(Point *p, unsigned *count, Watch w) {
  auto t = globaltimer_ns();
  if (!threadIdx.x) {
    p[blockIdx.x] = {t, 0, 0, sm_id(), cluster_id(), cluster_rank()};
    atom_add_acq_rel_gpu(count, 1);
    if (!w.flag(count, gridDim.x))
      return;
    p[blockIdx.x].end = globaltimer_ns();
  }
}
__global__ void empty(Point *p) {
  auto begin = globaltimer_ns();
  if (!threadIdx.x) {
    p[blockIdx.x].begin = begin;
    p[blockIdx.x].end = globaltimer_ns();
  }
}
__global__ void primary(Point *p, int ns, int percent) {
  auto t = globaltimer_ns();
  Tick trigger = 0;
  if (percent) {
    while (globaltimer_ns() - t < ns * percent / 100) {
    }
    trigger = globaltimer_ns();
    launch_dependents();
  }
  while (globaltimer_ns() - t < ns) {
  }
  if (!threadIdx.x)
    p[blockIdx.x] = {t, trigger, globaltimer_ns()};
}
__global__ void secondary(Point *p, const unsigned *src, int bytes, bool prefetch, unsigned *sink) {
  auto t = globaltimer_ns();
  if (prefetch && !threadIdx.x) {
    for (int i = blockIdx.x * 4096; i < bytes; i += gridDim.x * 4096)
      prefetch_l2(src + i / 4, 4096);
  }
  wait_dependency();
  auto ready = globaltimer_ns();
  unsigned sum = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 4; i += blockDim.x * gridDim.x)
    sum += ld_cg(src + i);
  sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
  __syncthreads();
  if (!threadIdx.x)
    p[blockIdx.x] = {t, ready, globaltimer_ns()};
}
struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~Graph() {
    if (exec)
      cudaGraphExecDestroy(exec);
    if (graph)
      cudaGraphDestroy(graph);
  }
  template <class F> void capture(cudaStream_t s, F issue) {
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    auto result = issue();
    auto finish = cudaStreamEndCapture(s, &graph);
    check(result);
    check(finish);
    check(cudaGraphInstantiate(&exec, graph, 0));
  }
};
Tick first(const vector<Point> &v) {
  return std::min_element(v.begin(), v.end(), [](Point a, Point b) { return a.begin < b.begin; })
      ->begin;
}
Tick last(const vector<Point> &v) {
  Tick t = 0;
  for (auto a : v)
    t = std::max(t, a.end);
  return t;
}
Tick skew(const vector<Point> &v) {
  Tick t = 0;
  for (auto a : v)
    t = std::max(t, a.begin);
  return t - first(v);
}
double diff(Tick a, Tick b) { return double(a) - double(b); }
Json coverage(Device &d, int bytes, int cs, int policy) {
  check(cudaFuncSetAttribute(arrival, cudaFuncAttributeNonPortableClusterSizeAllowed, cs > 8));
  opt_in(arrival, bytes);
  Launch cfg(d.sms * cs * d.prop.maxBlocksPerMultiProcessor, 384, bytes, cs, false, policy);
  int maxSize = 0, active = 0;
  auto potential = cudaOccupancyMaxPotentialClusterSize(&maxSize, arrival, &cfg.cfg);
  auto capacity = cudaOccupancyMaxActiveClusters(&active, arrival, &cfg.cfg);
  Json record;
  record.add("bytes", bytes).add("max_size", maxSize).add("max_active", active);
  if (potential != cudaSuccess)
    record.add("size_error", error(potential));
  if (capacity != cudaSuccess || !active) {
    record.add("capacity_error", error(capacity));
    throw Failure{record.add("status", "unsupported")};
  }
  int grid = active * cs;
  Buffer<Point> p(grid + cs);
  Buffer<unsigned> counter(1);
  auto run = [&](int blocks, bool coop) {
    d.timeout.zero();
    counter.zero();
    check(Launch(blocks, 384, bytes, cs, coop, policy).launch(arrival, p.p, counter.p, d.watch));
    auto v = p.read(blocks);
    return v;
  };
  int runs = cs == 2 ? 20 : 1;
  vector<vector<unsigned>> partners;
  for (int j = 0; j < runs; ++j) {
    try {
      auto v = run(grid, true);
      d.validate();
      vector<unsigned> sm, cluster, rank, peer(d.limit, d.limit);
      vector<Tick> begin;
      for (auto a : v) {
        sm.push_back(a.sm);
        cluster.push_back(a.cluster);
        rank.push_back(a.rank);
        begin.push_back(a.begin);
        if (cs == 2)
          peer[a.sm] = v[a.cluster * cs + 1 - a.rank].sm;
      }
      if (!j)
        record.add("sm", sm).add("cluster", cluster).add("rank", rank).add("begin_ns", begin);
      if (cs == 2 && std::find(partners.begin(), partners.end(), peer) == partners.end())
        partners.push_back(peer);
    } catch (Failure &f) {
      record.add("resident", f.record);
      break;
    }
  }
  if (cs == 2)
    record.add("runs", runs).add("partner_maps", partners);
  for (bool coop : {true, false}) {
    Json extra;
    try {
      auto v = run(grid + cs, coop);
      extra.add("skew_ns", skew(v));
      d.validate();
      extra.add("status", "ok");
    } catch (Failure &f) {
      extra.add("failure", f.record);
    }
    record.add(coop ? "over_coop" : "over_normal", extra);
  }
  d.timeout.zero();
  return record;
}
Json capability(Device &d) {
  auto &p = d.prop;
  int cl, coop;
  char pci[32];
  check(cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, d.id));
  check(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, d.id));
  check(cudaDeviceGetPCIBusId(pci, sizeof(pci), d.id));
  cudaFuncAttributes f;
  check(cudaFuncGetAttributes(&f, arrival));
  return Json()
      .add("cluster_launch", cl)
      .add("cooperative", coop)
      .add("regs_sm", p.regsPerMultiprocessor)
      .add("persisting_l2", p.persistingL2CacheMaxSize)
      .add("policy_window", p.accessPolicyMaxWindowSize)
      .add("max_ctas", p.maxBlocksPerMultiProcessor)
      .add("memory_bus_bits", p.memoryBusWidth)
      .add("pci", pci)
      .add("registers", f.numRegs)
      .add("local_bytes", f.localSizeBytes);
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Buffer<Point> a(d.sms), b(d.sms);
    Buffer<unsigned> count(1), source(32 * MiB / 4), sink(d.sms * 384);
    flush<<<d.sms, 256>>>(reinterpret_cast<uint4 *>(source.p), source.n / 4);
    check(cudaDeviceSynchronize());
    handle([&](Args &args) {
      auto test = args.get("test", "info");
      int kb = args.num("kb", 200), cs = args.num("cs"), policy = args.num("policy");
      int bytes = kb ? kb * KiB : d.prop.sharedMemPerBlockOptin;
      if (test == "info")
        return capability(d);
      if (test == "coverage")
        return coverage(d, bytes, cs, policy);
      bool graph = args.num("graph"), coop = args.num("coop");
      int grid = d.sms;
      if (cs) {
        Launch occ(d.sms * cs, 384, bytes, cs);
        int active;
        opt_in(arrival, bytes);
        check(cudaOccupancyMaxActiveClusters(&active, arrival, &occ.cfg));
        grid = active * cs;
      }
      Launch cfg(grid, 384, bytes, cs, coop, 0, test == "pdl", s);
      Graph g;
      Json out;
      if (test == "capture") {
        opt_in(arrival, bytes);
        g.capture(s, [&]() { return cfg.launch(arrival, a.p, count.p, d.watch); });
        vector<Tick> dispersion;
        auto time =
            d.measure([&]() { check(cudaGraphLaunch(g.exec, s)); },
                      [&]() { check(cudaMemsetAsync(count.p, 0, 4, s)); },
                      [&](int) { dispersion.push_back(skew(a.read(grid))); }, true, false, s);
        return out.add("skew_ns", dispersion).add("replay_us", time);
      }
      if (test == "launch") {
        opt_in(empty, bytes);
        Graph h;
        if (graph) {
          g.capture(s, [&]() { return cfg.launch(empty, a.p); });
          h.capture(s, [&]() { return cfg.launch(empty, b.p); });
        }
        Samples host, gap;
        auto time = d.measure(
            [&]() {
              auto t = std::chrono::steady_clock::now();
              auto x = graph ? cudaGraphLaunch(g.exec, s) : cfg.launch(empty, a.p);
              auto t2 = std::chrono::steady_clock::now();
              auto y = graph ? cudaGraphLaunch(h.exec, s) : cfg.launch(empty, b.p);
              check(x);
              check(y);
              host.push_back(std::chrono::duration<double, std::nano>(t2 - t).count());
            },
            []() {}, [&](int) { gap.push_back(diff(first(b.read(grid)), last(a.read(grid)))); },
            true, false, s);
        host.erase(host.begin(), host.begin() + d.warm);
        return out.add("host_ns", stats(host))
            .add("gap_ns", stats(gap))
            .add("pair_us", stats(time));
      }
      if (test != "pdl")
        throw std::runtime_error("unknown test " + test);
      int us = args.num("us"), pct = args.num("pct"), size = args.num("mib") * MiB,
          prior = args.num("prior_kb") * KiB;
      bool prefetch = args.num("prefetch");
      opt_in(primary, prior);
      opt_in(secondary, bytes);
      Launch prev(d.sms, 384, prior, 0, false, 0, false, s);
      auto issue = [&]() {
        auto code = prev.launch(primary, a.p, us * 1000, pct);
        if (code != cudaSuccess)
          return code;
        return cfg.launch(secondary, b.p, source.p, size, prefetch, sink.p);
      };
      if (graph)
        g.capture(s, issue);
      Samples trigger, offset, wait, read;
      auto times = d.measure([&]() { check(graph ? cudaGraphLaunch(g.exec, s) : issue()); },
                             [&]() {
                               d.l2_flush();
                               check(cudaDeviceSynchronize());
                             },
                             [&](int) {
                               auto prev = a.read(), next = b.read(grid);
                               Tick fired = 0, ready = ~Tick(0);
                               for (auto v : prev)
                                 fired = std::max(fired, v.trigger);
                               for (auto v : next)
                                 ready = std::min(ready, v.trigger);
                               if (pct)
                                 trigger.push_back(diff(first(next), fired));
                               offset.push_back(diff(first(next), last(prev)));
                               wait.push_back(diff(ready, last(prev)));
                               read.push_back(diff(last(next), ready));
                             },
                             false, false, s);
      if (pct)
        out.add("start_trigger_ns", stats(trigger));
      return out.add("start_end_ns", stats(offset))
          .add("wait_end_ns", stats(wait))
          .add("read_ns", stats(read))
          .add("pair_us", stats(times));
    });
    check(cudaStreamDestroy(s));
  });
}
