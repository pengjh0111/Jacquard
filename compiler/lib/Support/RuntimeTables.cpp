#include "jq/Support/RuntimeTables.h"
#include "jq/Support/Capabilities.h"
#include "llvm/Support/FormatVariadic.h"
#include <algorithm>
#include <cmath>
#include <numeric>

using namespace llvm;
namespace jq {
namespace {
using json::Array;
using json::Object;
struct Service {
  double page, fixed, merge, bytes;
};
struct Candidate {
  int64_t width, states;
  StringRef strategy;
  std::array<double, 2> work, traffic, unit;
  double once;
  std::array<double, 129> panels{};
  double combine(int64_t n) const { return (n / width) * panels[width] + panels[n % width]; }
  int64_t tokenRows = 0;
  StringRef sharing;
  double forTokens(int64_t n) const {
    if (strategy == "resident" && n > width)
      return std::numeric_limits<double>::infinity();
    return ((n + width - 1) / width) * (work[0] + work[1]) + once * n + combine(n);
  }
};
struct Choice {
  std::vector<Candidate> candidates;
  std::vector<size_t> selection;
  size_t shared = 0;
  int64_t last, resident = 0, outer = 0;
  const Candidate &best(int64_t n) const {
    if (!selection.empty())
      return candidates[selection[n - 1]];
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
                           const Array &variants, const Array *forced) {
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
  // The same cuts must result with or without the controller. Only
  // the prediction below uses the actual worker count.
  auto bandwidth = [&](int64_t k, double fraction) {
    return get(formatv("stream.rate_{0}", k).str(), {double(64 * 2 * k * p.slots), fraction});
  };
  auto issue = get("lease.cas") + get("lease.progress");
  double handoff = get("lease.mail") + get("lease.race") + get("lease.insert") +
                   get("lease.repeat") +
                   get("control.transfer", {double(std::max<int64_t>(4, p.workers))});
  double round = get("control.round", {double(std::max<int64_t>(4, p.workers))});
  double pickup = get("feed.pickup"), sync = get("sync.gpu"), launch = get("launch.gap");
  // One 64-column panel has a contribution from each selected expert and
  // the optional shared expert. Only the last arrival also writes output.
  std::array<double, 65> panel{};
  for (unsigned n = 1; n < panel.size(); ++n) {
    double dims[] = {double(p.sms), double(n), double(p.k), 64.};
    auto arrive = get("tail.arrival", dims);
    auto winner = get("tail.final", dims);
    panel[n] = arrive + std::max(0., winner - arrive) / (p.k + bool(p.shared));
  }
  const auto pairs = p.maxTokens * p.k;
  const auto counters = 2 * p.experts + 5 + (p.workers < p.sms ? 4 * p.workers : 0) +
                        pairs * (1 + (2 * p.inner + p.h) / 64) + (p.shared ? p.maxTokens : 0) +
                        p.maxTokens * (p.h / 64);
  auto exit = get("exit.departure", {double(p.sms), double(std::max<int64_t>(256, counters))});
  switchCost = integer(std::max(get("reconf.a_to_b_ns") + get("reconf.drain_a_to_b_ns"),
                                get("reconf.b_to_a_ns") + get("reconf.drain_b_to_a_ns")));
  rate = 1 << 16;
  spin = std::max<int64_t>(1, integer(sync));
  std::string missing;
  auto service = [&](unsigned v, unsigned phase, int64_t source,
                     bool delegate) -> std::optional<Service> {
    auto &o = *variants[v].getAsObject();
    auto family = *o.getString("family");
    auto n = *o.getInteger("N"), s = *o.getInteger("S");
    bool token = family == "token";
    int pair = family == "share_weight" ? 1 : family == "share_activation" ? 2 : 0;
    auto k = phase ? p.downK : p.upK;
    CostModel::FragmentKey key{
        k, p.depth, source == 2 ? 0 : p.prime, n, s, token, pair, source, delegate, 1};
    auto cell = model.fragments.find(key);
    if (cell == model.fragments.end() || p.record) {
      missing.clear();
      for (auto axis : key)
        missing += (missing.empty() ? "" : "_") + std::to_string(axis);
      if (cell == model.fragments.end())
        return std::nullopt;
    }
    auto step = [&](StringRef field) {
      return get(formatv("step.{0}_{1}", token ? "token" : "row", field).str(),
                 {double(s), double(n), double(k), double(p.inflight)});
    };
    double bytes = (token ? n : 64 * s * (1 + (pair == 2))) * k * 2;
    double compute = step("page");
    double fixed = std::max(0., step("fixed")) + issue + (delegate ? pickup : 0.);
    double mergeNs = 0;
    for (StringRef component : {"write", "release", "sum"})
      mergeNs +=
          get(("reduce." + component).str(), {2., double(std::min<int64_t>(64, n * s) * 64 * 4)});
    auto blocks = phase ? p.h / 64 : 2 * p.inner / (64 * s);
    double ns = std::max({cell->second, bytes / bandwidth(k, 1.), compute});
    if (p.record)
      lookups.push_back(Object{{"variant", v},
                               {"phase", phase},
                               {"key", missing},
                               {"input", cell->second},
                               {"page", ns},
                               {"fixed", fixed},
                               {"merge", mergeNs / blocks}});
    return Service{ns, fixed, mergeNs / blocks, bytes};
  };
  double row = 0;
  std::vector<int> sources(variants.size(), 0);
  if (p.selected)
    for (auto &item : *p.selected) {
      auto &r = *item.getAsObject();
      auto kind = p.activation == "auto" ? *r.getString("kind") : p.activation;
      if (kind != "packed" && kind != "resident")
        continue;
      auto token = r.getInteger("token_rows").value_or(0);
      auto n =
          token ? token : *r.getInteger(p.activation == "resident" ? "resident_width" : "width");
      for (auto [i, v] : enumerate(variants)) {
        auto &o = *v.getAsObject();
        if (o.getInteger("N") == n && o.getInteger("S") == 1 &&
            o.getString("family") == (token ? "token" : "row"))
          sources[i] = kind == "packed" ? 1 : 2;
      }
    }
  for (unsigned v = 0; v < variants.size(); ++v) {
    auto &o = *variants[v].getAsObject();
    bool delegate = v < p.delegated.size() && p.delegated[v];
    double gain = 0;
    if (p.compareSupply && o.getString("family") != "share_weight" &&
        o.getString("family") != "share_activation") {
      double best = std::numeric_limits<double>::infinity();
      for (bool feed : {false, true}) {
        auto up = service(v, 0, sources[v], feed);
        auto down = service(v, 1, 1, feed);
        if (!up || !down || !service(v, 0, 0, feed))
          continue;
        double ns = (p.h / p.upK * up->page + up->fixed) * 2 * p.inner / *o.getInteger("S");
        if (o.getInteger("S") == 1)
          ns += (p.inner / p.downK * down->page + down->fixed) * p.h;
        if (ns < best) {
          delegate = feed;
          best = ns;
        }
      }
      p.delegated[v] = delegate;
    }
    providers.push_back(delegate);
    // Extra Up sources use UpK even when dense Down uses another K.
    // A missing service has no valid price and cannot be selected.
    for (int64_t source : {1, 2}) {
      auto extra = service(v, 0, source, delegate);
      if (!extra && sources[v] == source)
        return createStringError("cost model: missing fragment service %s for Up variant %u",
                                 missing.c_str(), v);
      upSource.push_back(extra ? std::max<int64_t>(1, integer(extra->page)) : 0);
    }
    for (unsigned phase : {0, 1}) {
      const int64_t input = phase ? 1 : 0;
      auto s = service(v, phase, input, delegate);
      if (!s)
        return createStringError("cost model: missing fragment service %s for variant %u, phase %u",
                                 missing.c_str(), v, phase);
      auto pages = phase ? p.inner / p.downK : p.h / p.upK;
      auto cost = pages * s->page + s->fixed + s->merge;
      row = std::max(row, cost);
      page.push_back(std::max<int64_t>(1, integer(s->page)));
      fixed.push_back(integer(s->fixed));
      merge.push_back(integer(s->merge));
      if (p.dual && o.getString("family") == "row") {
        auto actual = phase ? input : sources[v];
        auto current = service(v, phase, actual, delegate);
        auto other = service(v, phase, actual, !delegate);
        if (other && current && (!phase || o.getInteger("S") == 1))
          gain += (delegate ? 1 : -1) *
                  ((other->page - current->page) * pages + other->fixed - current->fixed);
      }
    }
    mode.push_back(integer(gain));
  }
  std::vector<Choice> choices;
  size_t range = 0;
  for (auto &e : entries) {
    auto *entry = e.getAsObject();
    Choice choice;
    choice.last = *entry->getInteger("end");
    auto &widths = *entry->getArray("widths");
    for (auto &w : widths) {
      auto n = *w.getAsInteger();
      if (n <= p.outer)
        choice.outer = n;
      if (n <= p.resident)
        choice.resident = n;
    }
    for (auto [v, item] : llvm::enumerate(variants)) {
      auto &o = *item.getAsObject();
      auto family = *o.getString("family");
      auto n = *o.getInteger("N");
      bool token = family == "token", weights = family == "share_weight",
           activation = family == "share_activation";
      auto width = token ? 64 : weights ? 2 * n : n;
      auto states = activation ? 2 : *o.getInteger("S");
      if (!token && !llvm::any_of(widths, [&](auto &w) { return w.getAsInteger() == width; }))
        continue;
      auto down = v;
      if (states == 2) {
        auto d = llvm::find_if(variants, [&](auto &x) {
          auto &t = *x.getAsObject();
          return t.getString("family") == "row" && t.getInteger("S") == 1 &&
                 t.getInteger("N") == width;
        });
        if (d == variants.end())
          return createStringError("missing row down projection for variant %u", unsigned(v));
        down = d - variants.begin();
      }
      for (StringRef kind : {"stream", "outer", "resident", "packed"}) {
        if ((kind == "outer") != (states == 2) || (weights && kind != "stream") ||
            (kind == "resident" && (token || width > p.resident)))
          continue;
        Candidate a{width,
                    states,
                    kind,
                    {},
                    {},
                    {},
                    0,
                    {},
                    token ? n : 0,
                    weights      ? StringRef("weight")
                    : activation ? StringRef("activation")
                                 : StringRef{}};
        for (int64_t i = 1; i <= width; ++i) {
          auto perGroup = weights ? n : width;
          a.panels[i] = (p.h / 64) *
                        (panel[std::min(i, perGroup)] + panel[std::max<int64_t>(0, i - perGroup)]);
        }
        bool complete = true;
        for (unsigned phase : {0, 1}) {
          auto index = phase ? down : v;
          auto source = phase || kind == "packed" ? 1 : kind == "resident" ? 2 : 0;
          auto t = service(index, phase, source, p.delegated[index]);
          if (!t) {
            complete = false;
            break;
          }
          auto blocks = (phase ? p.h : 2 * p.inner) / (token ? n : phase ? 64 : 64 * a.states);
          auto pages = phase ? p.inner / p.downK : p.h / p.upK;
          a.unit[phase] = pages * t->page + t->fixed + t->merge;
          a.work[phase] = blocks * a.unit[phase];
          if (token && n == 128 && source == 1 && !p.delegated[index] && p.depth == 2 &&
              p.inflight == 1 && (phase ? p.downK : p.upK) == 128 && p.frames <= 2) {
            // Joint service is already normalized by the number of frames.
            // Undo that normalization before the common per-SM division.
            auto joint = get("concurrency.joint", {double(p.workers) / p.sms, double(p.frames)});
            a.work[phase] = blocks * (pages * joint * p.frames + t->fixed + t->merge);
          }
          a.traffic[phase] = blocks * pages * t->bytes;
          if (!phase && source == 2)
            a.work[phase] += pages * get("gather.gather", {double(width), double(p.upK)});
          if (!phase && source == 1) {
            a.once = get("strategy.pack", {double(width)}) * p.h / 4096.;
            a.work[phase] += get("strategy.tma", {double(width)});
          }
        }
        if (complete)
          choice.candidates.push_back(a);
      }
    }
    if (choice.candidates.empty())
      return createStringError("cost model: no complete fragment candidate for entry");
    if (p.shared) {
      auto shared = llvm::find_if(choice.candidates, [&](const auto &a) {
        return a.width == *widths.back().getAsInteger() && a.strategy == "stream" && !a.tokenRows &&
               a.sharing.empty();
      });
      if (shared == choice.candidates.end())
        return createStringError("cost model: missing shared stream row");
      choice.shared = shared - choice.candidates.begin();
    }
    const Candidate *prev = nullptr;
    for (int64_t i = 1; i <= p.maxTokens; ++i) {
      if (p.selected) {
        if (range >= p.selected->size())
          return createStringError("cost model: missing selected range");
        auto &r = *(*p.selected)[range].getAsObject();
        auto kind = p.activation == "auto" ? *r.getString("kind") : p.activation;
        auto n = *r.getInteger(p.activation == "resident" ? "resident_width"
                               : p.activation == "outer"  ? "outer_width"
                                                          : "width");
        auto found = llvm::find_if(choice.candidates, [&](const auto &a) {
          return a.strategy == kind && a.width == n &&
                 a.tokenRows == r.getInteger("token_rows").value_or(0) &&
                 a.sharing == r.getString("sharing").value_or("");
        });
        if (found == choice.candidates.end())
          return createStringError("cost model: missing selected %s service at width %lld",
                                   kind.str().c_str(), (long long)n);
        choice.selection.push_back(found - choice.candidates.begin());
        if (r.getInteger("end") == i)
          ++range;
      }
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
      if (best.tokenRows)
        (*strategy.back().getAsObject())["token_rows"] = best.tokenRows;
      if (!best.sharing.empty())
        (*strategy.back().getAsObject())["sharing"] = best.sharing;
      prev = &best;
    }
    choices.push_back(std::move(choice));
  }
  if (!error.empty())
    return createStringError("%s", error.c_str());
  threshold = integer(std::max(row, handoff));
  if (!(issue > 0 && handoff > 0 && sync > 0))
    return createStringError("cost model: lease, handoff and sync costs must be positive");
  // Balance the last indivisible row divided across m leases
  // against the issue work for those m leases.
  minimum = std::max<int64_t>(1, integer(std::sqrt(row / issue)));
  moveLimit = std::max<int64_t>(1, integer(round / handoff));
  double firstDown = std::numeric_limits<double>::infinity();
  for (unsigned i = 1; i < page.size(); i += 2)
    firstDown = std::min(firstDown, double(*page[i].getAsInteger()));
  future = std::clamp<int64_t>(integer(std::ceil(sync / firstDown)), 1,
                               std::min(p.depth, p.inner / p.downK));
  std::vector<int64_t> grid;
  for (auto i : {1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024})
    if (i < p.maxTokens)
      grid.push_back(i);
  grid.push_back(p.maxTokens);
  std::vector<double> opening;
  if (!p.sampleOpening) {
    // Search only the pricing grid for a trial layout. Materialize the
    // complete device decision for the winning layout, including every
    // integer batch between the independent calibration samples.
    auto choose = [&](int64_t b) {
      double fastest = std::numeric_limits<double>::infinity();
      int splits = 0;
      bool mmaRoute = false;
      const Object *override = nullptr;
      if (forced)
        for (auto &v : *forced) {
          auto *r = v.getAsObject();
          if (*r->getInteger("end") >= b) {
            override = r;
            break;
          }
        }
      for (bool mma : {false, true})
        for (int split : {1, 2, 4, 8}) {
          if ((!p.internal && (mma || split != 1)) || split > p.h / p.upK ||
              (override && (override->getString("form") != (mma ? "mma" : "gemv") ||
                            override->getInteger("splits") != split)))
            continue;
          auto ns = value(model.opening(p.h, p.experts, p.k, p.internal, mma, split, b));
          if (ns < fastest) {
            fastest = ns;
            splits = split;
            mmaRoute = mma;
          }
        }
      if (p.materializeRoutes) {
        StringRef form = mmaRoute ? "mma" : "gemv";
        auto *last = routes.empty() ? nullptr : routes.back().getAsObject();
        if (last && last->getString("form") == form && last->getInteger("splits") == splits)
          (*last)["end"] = b;
        else
          routes.push_back(Object{{"end", b}, {"form", form}, {"splits", splits}});
      }
      return fastest;
    };
    if (p.materializeRoutes) {
      for (int64_t b = 1; b <= p.maxTokens; ++b) {
        auto ns = choose(b);
        if (grid[opening.size()] == b)
          opening.push_back(ns);
      }
    } else
      for (auto b : grid)
        opening.push_back(choose(b));
    if (!error.empty())
      return createStringError("%s", error.c_str());
  }
  for (auto [index, b] : enumerate(grid)) {
    auto &choice = *llvm::find_if(choices, [&](auto &c) { return c.last >= b; });
    double cost = 0;
    for (StringRef route : {"uniform", "zipf:1.2", "hot:8"}) {
      double work[2]{}, traffic[2]{}, tail[2]{}, variance = 0, pack = 0, combine = 0;
      auto add = [&](int64_t n, double live, double scale) {
        auto &a = choice.best(n);
        auto blocks = (n + a.width - 1) / a.width;
        for (unsigned phase : {0, 1}) {
          work[phase] += live * scale * blocks * a.work[phase];
          traffic[phase] += live * scale * blocks * a.traffic[phase];
          tail[phase] = std::max(tail[phase], a.unit[phase]);
        }
        variance += live * (1 - live) * std::pow(blocks * a.work[0] * scale, 2);
        pack += live * a.once * n;
        combine += live * a.combine(n);
      };
      for (auto prob : demand(route, p.experts, p.k)) {
        double live = 1 - std::pow(1 - prob, b);
        if (live > 0)
          add(std::clamp<int64_t>(integer(b * prob / live), 1, b), live, 1.);
      }
      if (p.shared) {
        auto &a = choice.candidates[choice.shared];
        auto blocks = (b + a.width - 1) / a.width;
        auto v = llvm::find_if(variants,
                               [&](auto &x) {
                                 auto &o = *x.getAsObject();
                                 return o.getString("family") == "row" &&
                                        o.getInteger("N") == a.width && o.getInteger("S") == 1;
                               }) -
                 variants.begin();
        for (unsigned phase : {0, 1}) {
          auto pages = phase ? p.shared / p.downK : p.h / p.upK;
          auto units = blocks * ((phase ? p.h : 2 * p.shared) / 64);
          auto index = 2 * v + phase;
          double ns = pages * *page[index].getAsInteger() + *fixed[index].getAsInteger();
          work[phase] += units * ns;
          traffic[phase] += units * pages * 64 * (phase ? p.downK : p.upK) * 2;
          tail[phase] = std::max(tail[phase], ns);
        }
        combine += a.combine(b);
      }
      double phaseNs[2];
      for (unsigned phase : {0, 1}) {
        double stream = bandwidth(phase ? p.downK : p.upK, double(p.workers) / p.sms);
        // Different chains can overlap, but share the measured SM stream.
        // The serial dependency and final unit still pay full chain service.
        phaseNs[phase] = std::max(work[phase] / p.frames, traffic[phase] / stream) / p.workers;
      }
      // Estimate the exposed wait using one unbalanced upstream
      // unit and the dispersion of the active expert set.
      auto dependency =
          sync + std::min(phaseNs[0], std::hypot(tail[0], std::sqrt(variance) / p.workers));
      auto reduce = combine / p.workers;
      auto residue = tail[1];
      double parallel = phaseNs[0] + phaseNs[1];
      cost += (work[0] + work[1]) / (3 * p.sms);
      if (p.sampleOpening)
        continue;
      double time =
          launch + opening[index] + parallel + dependency + pack + reduce + residue + exit;
      predictions.push_back(Object{{"tokens", b},
                                   {"route", route},
                                   {"ns", integer(time)},
                                   {"launch_ns", integer(launch)},
                                   {"opening_ns", integer(opening[index])},
                                   {"w13_ns", integer(phaseNs[0])},
                                   {"w2_ns", integer(phaseNs[1])},
                                   {"work_ns", integer(parallel)},
                                   {"dependency_ns", integer(dependency)},
                                   {"packing_ns", integer(pack)},
                                   {"combine_ns", integer(reduce)},
                                   {"exit_ns", integer(exit)},
                                   {"tail_ns", integer(residue)}});
    }
    auto target = std::max(integer(row), integer(cost / minimum));
    targets.push_back(Object{{"end", b}, {"cost", target}});
    hysteresis.push_back(Object{{"end", b}, {"ns", integer(handoff + std::min(round, cost))}});
  }
  if (!error.empty())
    return createStringError("%s", error.c_str());
  return Error::success();
}
Error RuntimeTables::resolve(Capabilities &cfg, bool verify) {
  auto &doc = cfg.document;
  auto source = doc.getObject("pricing");
  if (!source || !source->getString("services") || !source->getBoolean("internal") ||
      !source->getBoolean("sampling"))
    return createStringError(
        "pricing: missing authorized services or entry boundary, recompile artifact");
  auto model = CostModel::parse(*source->getString("services"));
  if (!model)
    return model.takeError();
  auto &limits = *doc.getObject("limits");
  auto &compiled = *doc.getObject("compile");
  auto &runtime = *doc.getObject("runtime");
  auto &tables = *runtime.getObject("tables");
  auto dim = [&](StringRef name) { return *limits.getInteger(name); };
  Pricing params{dim("hidden"),
                 dim("intermediate"),
                 dim("shared_intermediate"),
                 dim("experts"),
                 dim("top_k"),
                 cfg.maxTokens,
                 cfg.workers,
                 dim("workers"),
                 cfg.inflight,
                 cfg.slots,
                 cfg.depth,
                 *runtime.getObject("pool")->getObject("preissue")->getInteger("depth"),
                 cfg.pageK,
                 cfg.downK,
                 cfg.outerWidths.back(),
                 cfg.residentBytes / (2 * dim("hidden")),
                 *source->getBoolean("internal"),
                 !cfg.streamCaps.empty(),
                 {}};
  params.frames = cfg.active;
  params.sampleOpening = *source->getBoolean("sampling");
  params.selected = tables.getArray("strategy");
  params.activation = *runtime.getObject("ablation")->getString("strategy");
  params.record = true;
  for (auto &feed : *tables.getArray("feed"))
    params.delegated.push_back(feed.getAsString() == "delegate");
  if (auto err = build(*model, params, *compiled.getArray("entries"),
                       *compiled.getArray("variants"), compiled.getArray("route")))
    return err;
  Object derived{{"page_cost", std::move(page)},
                 {"up_source_cost", std::move(upSource)},
                 {"chain_fixed", std::move(fixed)},
                 {"merge_cost", std::move(merge)},
                 {"mode", std::move(mode)}};
  for (auto &[key, value] : derived) {
    auto declared = cfg.declaredPrices.get(key);
    if ((verify && *tables.get(key) != value) || (declared && *declared != value))
      return createStringError("runtime.tables.%s: stale derived prices, recompile artifact",
                               key.str().c_str());
    tables[key] = std::move(value);
  }
  if (cfg.reprice && !verify) {
    if (!cfg.requested.target)
      tables["lease_target"] = std::move(targets);
    if (!cfg.requested.minimum)
      (*runtime.getObject("lease"))["min_per_worker"] = minimum;
    if (!cfg.requested.threshold)
      (*runtime.getObject("control"))["pool_threshold"] = threshold;
    if (!cfg.requested.hysteresis)
      (*runtime.getObject("control"))["hysteresis"] = std::move(hysteresis);
    if (!cfg.requested.future)
      (*runtime.getObject("prefetch"))["w2_pages"] = future;
    cfg.reprice = false;
  }
  return cfg.validate();
}
} // namespace jq
