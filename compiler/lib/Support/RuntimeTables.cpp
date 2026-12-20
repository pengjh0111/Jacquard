#include "jq/Support/RuntimeTables.h"
#include "llvm/Support/FormatVariadic.h"
#include <algorithm>
#include <cmath>
#include <numeric>

using namespace llvm;
namespace jq {
namespace {
using json::Array;
using json::Object;
struct Candidate {
  int64_t width, states;
  StringRef strategy;
  double cost, once;
  double forTokens(int64_t n) const {
    if (strategy == "resident" && n > width)
      return std::numeric_limits<double>::infinity();
    return ((n + width - 1) / width) * cost + once * n;
  }
};
struct Choice {
  std::vector<Candidate> candidates;
  int64_t last, resident = 0, outer = 0;
  const Candidate &best(int64_t n) const {
    return *std::min_element(
        candidates.begin(), candidates.end(),
        [&](const auto &a, const auto &b) { return a.forTokens(n) < b.forTokens(n); });
  }
};
} // namespace
// Expected selections only. This model has no worker ownership, cut or migration state.
std::vector<double> RuntimeTables::demand(StringRef route, int64_t experts, int64_t k) {
  std::vector<double> weights(experts);
  for (int64_t i = 0; i < experts; ++i)
    weights[i] = route == "uniform" ? 1.
                 : route == "hot:8" ? double(i < std::max<int64_t>(k, 8))
                                    : std::pow(i + 1., -1.2);
  // A distinct top-k list includes each expert at most once.
  double left = k;
  std::vector<double> mass(experts);
  while (left > 0) {
    auto total = std::accumulate(weights.begin(), weights.end(), 0.);
    if (total == 0)
      break;
    double scale = left / total;
    bool clipped = false;
    for (int64_t i = 0; i < experts; ++i)
      if (weights[i] * scale > 1) {
        mass[i] = 1;
        weights[i] = 0;
        --left;
        clipped = true;
      }
    if (!clipped) {
      for (int64_t i = 0; i < experts; ++i)
        mass[i] += scale * weights[i];
      break;
    }
  }
  return mass;
}
Error RuntimeTables::build(const CostModel &model, Pricing p, const Array &entries,
                           const Array &variants, std::optional<bool> routeOverride) {
  std::string error;
  auto value = [&](Expected<double> result) {
    if (result)
      return *result;
    auto message = toString(result.takeError());
    if (error.empty())
      error = message;
    return 0.;
  };
  auto get = [&](StringRef key, ArrayRef<double> coords = {}) {
    return value(model.query(key, coords));
  };
  auto integer = [&](double v) {
    if (!std::isfinite(v) || v > INT32_MAX || v < -INT32_MAX) {
      if (error.empty())
        error = "cost estimate exceeds integer table range";
      return int64_t(0);
    }
    return int64_t(std::llround(v));
  };
  const double bytes = 64 * 64 * 2;
  // Keep arithmetic boundaries independent of the number of controller CTAs.
  auto bandwidth = [&](double active) {
    return get("stream.rate", {bytes, std::clamp(bytes * p.slots, 4 * bytes, 24 * bytes),
                               std::clamp(active, 0.25, 1.)});
  };
  auto speed = bandwidth(1.);
  auto peak = get("pool.peak_depth");
  auto capacity = get("pool.rate", {std::min(double(p.slots), peak)});
  if (!(speed > 0 && capacity > 0))
    return createStringError("%s", error.empty() ? "expected positive stream and pool rates"
                                                 : error.c_str());
  speed = std::min(speed, capacity);
  double occupancy = get("retention.default",
                         {std::clamp(bytes * p.slots * p.sms, 512. * 1024, 16384. * 1024), 0.});
  double miss = std::lerp(get("stream.first_hbm"), get("stream.first_l2"), occupancy);
  double acquire = get("pool.pair"), issue = get("lease.cas") + get("lease.progress");
  double handoff = get("lease.mail") + get("lease.race") +
                   get("control.transfer", {double(std::max<int64_t>(4, p.workers))});
  double round = get("control.round", {double(std::max<int64_t>(4, p.workers))});
  double sync = get("sync.gpu");
  double start = get("launch.gap") + miss;
  switchCost = integer(std::max(get("reconf.a_to_b_ns") + get("reconf.drain_a_to_b_ns"),
                                get("reconf.b_to_a_ns") + get("reconf.drain_b_to_a_ns")));
  rate = 1 << 16; // one nanosecond of predicted service per nanosecond
  spin = integer(sync);
  auto unit = [&](StringRef projection, int n, int states, StringRef strategy, StringRef mode,
                  StringRef field) {
    if (strategy == "packed")
      strategy = "permute";
    return get(formatv("unit.{0}_{1}_{2}_{3}_{4}_{5}", projection, n, states, strategy, mode, field)
                   .str());
  };
  auto gain = [&](int n, int states, StringRef strategy) {
    auto time = [&](StringRef mode) {
      return p.h / 64 * unit("w13", n, states, strategy, mode, "page") +
             unit("w13", n, states, strategy, mode, "fixed");
    };
    return time("compute") - time("stream");
  };
  for (auto &v : variants) {
    int n = *v.getAsObject()->getInteger("N"), s = *v.getAsObject()->getInteger("S");
    mode.push_back(p.dual && v.getAsObject()->getString("family") != "token"
                       ? integer(gain(n, s, s == 2 ? "outer" : "stream"))
                       : 0);
  }
  std::vector<Choice> choices;
  for (auto &e : entries) {
    auto *entry = e.getAsObject();
    Choice choice;
    choice.last = *entry->getInteger("end");
    auto &widths = *entry->getArray("widths");
    int count = widths.size();
    for (auto &w : widths)
      count += *w.getAsInteger() <= p.outer;
    auto dispatch = value(model.dispatchCycles(count)) * 1e6 / p.clock;
    for (auto &w : widths) {
      auto n = *w.getAsInteger();
      if (n <= p.outer)
        choice.outer = n;
      if (n <= p.resident)
        choice.resident = n;
      for (StringRef kind : {"stream", "outer", "resident", "packed"}) {
        if ((kind == "outer" && n > p.outer) || (kind == "resident" && n > p.resident))
          continue;
        int states = kind == "outer" ? 2 : 1;
        double width = n, depth = std::clamp(double(p.h), 1024., 4096.);
        auto gather = get("strategy.gather", {width, depth});
        auto packed = get("strategy.tma", {width, depth});
        double once = kind == "packed" ? get("strategy.permute", {width, depth}) / n : 0;
        double work = 0;
        for (unsigned proj = 0; proj < 2; ++proj) {
          auto matrix = proj ? "w2" : "w13";
          auto act = proj ? StringRef("tma") : kind;
          int s = proj ? 1 : states;
          auto blocks = proj ? p.h / 64 : 2 * p.inner / (64 * s);
          auto pages = proj ? p.inner / 64 : p.h / 64;
          auto smem = proj || kind == "packed" ? packed
                      : kind == "resident"     ? gather / blocks
                                               : gather;
          auto compute = get(p.inflight == 2 ? "step.ss_k2" : "step.ss", {double(s), width});
          auto load = std::max(s * bytes / speed, smem);
          auto best = std::numeric_limits<double>::infinity();
          for (StringRef m : {"compute", "stream"}) {
            if (!p.dual && m == "stream")
              continue;
            auto measured = unit(matrix, n, s, act, m, "page");
            auto fixedNs =
                std::max(unit(matrix, n, s, act, m, "fixed"),
                         get(p.inflight == 2 ? "step.fixed_k2" : "step.fixed", {double(s), width}));
            auto pageNs = std::max({load, compute, measured, acquire + dispatch});
            best = std::min(best, pageNs * pages + fixedNs + issue);
            // Charge intrinsic service per 64-row panel. Production
            // intervals include idle time and are not phase prices.
            page[proj] = std::max(page[proj], integer(std::max(bytes / bandwidth(1.), compute)));
            fixed[proj] = std::max(
                fixed[proj], integer(issue + get(p.inflight == 2 ? "step.fixed_k2" : "step.fixed",
                                                 {double(s), width})));
          }
          double mergeNs = 0;
          for (StringRef component : {"write", "release", "sum"})
            mergeNs += get(("reduce." + component).str(), {2., width * s * 64 * 4});
          merge[proj] = std::max(merge[proj], integer(mergeNs / blocks));
          work += blocks * best + mergeNs;
        }
        choice.candidates.push_back({n, states, kind, work, once});
      }
    }
    const Candidate *prev = nullptr;
    for (int64_t i = 1; i <= p.maxTokens; ++i) {
      auto &best = choice.best(i);
      if (&best == prev)
        (*strategy.back().getAsObject())["end"] = i;
      else
        strategy.push_back(Object{{"end", i},
                                  {"width", best.width},
                                  {"kind", best.strategy},
                                  {"outer_width", choice.outer},
                                  {"resident_width", choice.resident},
                                  {"S", best.states}});
      prev = &best;
    }
    choices.push_back(std::move(choice));
  }
  if (!error.empty())
    return createStringError("%s", error.c_str());
  auto row = std::max(p.h / 64 * page[0] + fixed[0] + merge[0],
                      p.inner / 64 * page[1] + fixed[1] + merge[1]);
  threshold = integer(std::max(double(row), handoff));
  std::vector<int64_t> grid;
  for (auto i : {1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024})
    if (i < p.maxTokens)
      grid.push_back(i);
  grid.push_back(p.maxTokens);
  double gemv = 0, mma = 0;
  for (auto b : grid) {
    gemv += value(model.opening(p.h, p.experts, p.k, p.internal, false, b));
    if (p.internal)
      mma += value(model.opening(p.h, p.experts, p.k, true, true, b));
  }
  mmaRoute = p.internal && routeOverride.value_or(mma < gemv);
  for (auto b : grid) {
    auto &choice = *llvm::find_if(choices, [&](auto &c) { return c.last >= b; });
    double opening = value(model.opening(p.h, p.experts, p.k, p.internal, mmaRoute, b));
    double cost = 0;
    for (StringRef route : {"uniform", "zipf:1.2", "hot:8"}) {
      double work = 0, largest = 0;
      for (auto prob : demand(route, p.experts, p.k)) {
        double mean = b * prob;
        double active = 1 - std::pow(1 - prob, b);
        if (!active)
          continue;
        auto n = std::clamp<int64_t>(integer(mean / active), 1, b);
        double term = choice.best(n).forTokens(n);
        work += active * term;
        largest = std::max(largest, term);
      }
      if (p.shared)
        work += choice.best(b).forTokens(b) * p.shared / p.inner;
      double parallel = work / p.workers;
      double tail = std::min(double(row), largest) * speed / bandwidth(1. / p.workers);
      double time = start + opening + parallel + tail + sync;
      cost += work / (3 * p.sms);
      predictions.push_back(Object{{"tokens", b},
                                   {"route", route},
                                   {"ns", integer(time)},
                                   {"opening_ns", integer(opening)},
                                   {"work_ns", integer(parallel)},
                                   {"tail_ns", integer(tail)}});
    }
    auto target = std::max(p.minRows * row, integer(cost / p.leaseWaves));
    targets.push_back(Object{{"end", b}, {"cost", target}});
    hysteresis.push_back(Object{{"end", b}, {"ns", integer(handoff + std::min(round, cost))}});
  }
  if (!error.empty())
    return createStringError("%s", error.c_str());
  return Error::success();
}
} // namespace jq
