#include "common/probe.cuh"
#include "jq/l0/sync.cuh"
#include <random>
using namespace probe;
namespace {
constexpr int page = 16384;
struct Span {
  unsigned begin, end;
};
struct Command {
  unsigned expert, projection, offset, count, pairBegin, pairs, firstByte, lastByte;
};
static_assert(sizeof(Command) == 32);
struct Result {
  unsigned sm, cycles;
  Tick seen;
  unsigned sink;
};
struct Plan {
  int hidden, width, experts, pairs, threads;
  int *ids;
  unsigned *flag;
  Watch watch;
};
__device__ int locate(const unsigned *prefix, int n, unsigned value) {
  int lo = 0, hi = n;
  while (lo + 1 < hi) {
    int mid = (lo + hi) / 2;
    if (prefix[mid] <= value)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}
__global__ void build(Plan x, Result *output) {
  extern __shared__ unsigned count[];
  int t = threadIdx.x, nt = x.threads, e = x.experts;
  if (t >= nt)
    return;
  auto *offset = count + e;
  auto *rank = offset + e;
  auto *active = rank + e;
  auto *prefix = active + e;
  auto *commands = reinterpret_cast<volatile Command *>(prefix + 2 * e + 1);
  auto sync = [&]() { named_bar_sync(1, nt); };
  if (!t)
    atom_add_acq_rel_gpu(x.flag, 1);
  if (!x.watch.flag(x.flag, gridDim.x))
    return;
  auto seen = globaltimer_ns();
  auto clockStart = clock64();
  for (int i = t; i < e; i += nt)
    count[i] = 0;
  sync();
  for (int i = t; i < x.pairs; i += nt)
    atomicAdd(count + x.ids[i], 1u);
  sync();
  // Scan pairs and nonempty experts together, then compact in expert order.
  for (int i = t; i < e; i += nt) {
    offset[i] = count[i];
    rank[i] = count[i] != 0;
  }
  sync();
  for (int delta = 1; delta < e; delta *= 2) {
    unsigned pairs[8], live[8];
    for (int i = t; i < e; i += nt) {
      pairs[i / nt] = i >= delta ? offset[i - delta] : 0;
      live[i / nt] = i >= delta ? rank[i - delta] : 0;
    }
    sync();
    for (int i = t; i < e; i += nt) {
      offset[i] += pairs[i / nt];
      rank[i] += live[i / nt];
    }
    sync();
  }
  unsigned w2 = (unsigned(x.hidden) * x.width * 2 + page - 1) / page,
           w13 = (unsigned(x.hidden) * x.width * 4 + page - 1) / page;
  for (int i = t; i < e; i += nt)
    if (count[i]) {
      int j = rank[i] - 1;
      active[j] = i;
      prefix[2 * j] = j * (w13 + w2) * page;
      prefix[2 * j + 1] = prefix[2 * j] + w13 * page;
    }
  int n = 2 * rank[e - 1];
  if (!t)
    prefix[n] = (n / 2) * (w13 + w2) * page;
  sync();
  unsigned bytes = prefix[n];
  Span slice{unsigned(Tick(bytes) * blockIdx.x / gridDim.x),
             unsigned(Tick(bytes) * (blockIdx.x + 1) / gridDim.x)};
  int first = locate(prefix, n, slice.begin), last = locate(prefix, n, slice.end - 1);
  for (int j = t; j <= last - first && j < 64; j += nt) {
    int i = first + j, expert = active[i / 2];
    unsigned start = max(slice.begin, prefix[i]) - prefix[i],
             end = min(slice.end, prefix[i + 1]) - prefix[i];
    auto &cmd = commands[j];
    cmd.expert = expert;
    cmd.projection = i % 2;
    cmd.offset = start / page;
    cmd.count = (end + page - 1) / page - start / page;
    cmd.pairBegin = offset[expert] - count[expert];
    cmd.pairs = count[expert];
    cmd.firstByte = start;
    cmd.lastByte = end;
  }
  sync();
  unsigned cycles = clock64() - clockStart;
  if (!t)
    output[blockIdx.x] = {sm_id(), cycles, seen, commands[0].expert};
}
vector<int> routing(int e, int pairs, string mode) {
  std::mt19937 rng(17);
  vector<double> weights(e, 1.);
  if (mode == "zipf")
    for (int i = 0; i < e; i++)
      weights[i] = std::pow(i + 1, -1.2);
  if (mode == "hot")
    weights[0] = 0;
  std::discrete_distribution<int> choose(weights.begin(), weights.end());
  vector<int> ids(pairs);
  for (int i = 0; i < pairs; i++)
    ids[i] = mode == "hot" && i < pairs / 2 ? 0 : choose(rng);
  std::shuffle(ids.begin(), ids.end(), rng);
  return ids;
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    opt_in(build, d.one);
    Buffer<Result> result(d.sms);
    Buffer<unsigned> flag(1);
    handle([&](Args &a) {
      int e = a.num("e"), pairs = a.num("b") * a.num("k"), nt = a.num("threads");
      if (e < 1 || e > 256 || nt < 32 || nt % 32 || nt > 384)
        throw std::runtime_error("planner shape outside scan domain");
      Buffer<int> ids(pairs);
      ids.put(routing(e, pairs, a.get("dist")));
      Plan x{a.num("h"), a.num("i"), e, pairs, nt, ids.p, flag.p, d.watch};
      Samples maxCycles, maxNs, skew, cycles, ns;
      vector<Samples> per(d.limit);
      auto time =
          d.measure([&]() { check(Launch(d.sms, 384, d.one, 0, true).launch(build, x, result.p)); },
                    [&]() { flag.zero(); },
                    [&](int) {
                      Tick first = ~Tick(0), last = 0;
                      double slow = 0;
                      unsigned peak = 0;
                      for (auto r : result.read()) {
                        double elapsed = r.cycles / d.frequency[r.sm];
                        per[r.sm].push_back(r.cycles);
                        peak = std::max(peak, r.cycles);
                        slow = std::max(slow, elapsed);
                        first = std::min(first, r.seen);
                        last = std::max(last, r.seen);
                      }
                      maxCycles.push_back(peak);
                      maxNs.push_back(slow);
                      skew.push_back(last - first);
                    },
                    true);
      for (auto sm : d.ids) {
        double c = quantile(per[sm]);
        cycles.push_back(c);
        ns.push_back(c / d.frequency[sm]);
      }
      return Json()
          .add("cta_cycles", cycles)
          .add("cta_ns", ns)
          .add("max_cycles", stats(maxCycles))
          .add("max_ns", stats(maxNs))
          .add("skew_ns", stats(skew))
          .add("event_us", stats(time));
    });
  });
}
