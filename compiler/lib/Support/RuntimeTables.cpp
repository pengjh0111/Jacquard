#include "jq/Support/RuntimeTables.h"
#include "jq/Support/CostModel.h"
#include <cmath>

namespace jq {
using namespace llvm;
using namespace llvm::json;

// M5 replaces the active count and the projection of measured shapes.
Error estimateCosts(Schedule &g, tile::Layer layer, const CostModel &model) {
  auto mode = graph::stringifyMode(layer.getMode());
  auto prologue = model.prologueTime(g.batch, mode, g.gemv ? "gemv" : "mma", g.splits,
                                     g.replica ? "replicated" : "distributed");
  if (!prologue)
    return prologue.takeError();
  auto active =
      std::min(integer(layer.getDims(), schema::E), g.batch * integer(layer.getDims(), schema::K));
  for (auto rule : {"equal_pages", "cost"})
    for (auto order : {"phase", "merged"}) {
      auto time = model.planTime(g.batch, active, rule, order, g.claims);
      if (!time)
        return time.takeError();
      g.readyNs.push_back(std::llround(*prologue + *time));
    }
  for (auto scope : {"barrier", "cluster", "gpu"}) {
    auto t = model.hop(scope);
    if (!t)
      return t.takeError();
    g.chargesNs.push_back(std::llround(*t));
  }
  g.chargesNs.resize(5);
  for (int l = 0; l < 2; l++) {
    double fixed = 0;
    for (auto width : g.widths) {
      double tail = 0;
      for (bool first : {false, true}) {
        auto sample = model.sample({l ? "w2" : "w13", width, g.states, g.pageK,
                                    (l ? g.residentDown : g.residentUp) ? "resident" : "stream",
                                    g.pair, first});
        if (!sample)
          return sample.takeError();
        auto page = model.unitCost(*sample);
        if (!page)
          return page.takeError();
        auto finish = model.finishCost(*sample);
        if (!finish)
          return finish.takeError();
        auto command = model.commandOverhead(*sample);
        if (!command)
          return command.takeError();
        double rows = double(g.states) / sample->states;
        g.chargesNs.push_back(
            std::max<int64_t>(1, std::llround(*page * rows * g.pageK / sample->pageK)));
        fixed += *command;
        tail += *finish * rows * width / sample->width;
      }
      g.chargesNs.push_back(std::llround(tail / 2));
    }
    g.chargesNs[3 + l] = std::llround(fixed / (2 * g.widths.size()));
  }
  return Error::success();
}

Error resolveCosts(Object &entry) {
  auto *d = entry.getObject("derived");
  auto *r = entry.getObject("runtime");
  auto *p = r ? r->getObject("partition") : nullptr;
  auto *ns = d ? d->getArray("charges_ns") : nullptr;
  auto *work = d ? d->getArray("static_work") : nullptr;
  auto *limits = d ? d->getArray("domain_bounds") : nullptr;
  auto *ready = d ? d->getArray("ready_ns") : nullptr;
  if (!p || !work || !ns || ns->size() < 11 || !ready || ready->size() != 4 || !limits ||
      limits->size() != 4)
    return createStringError("runtime.partition: missing derived cost estimates");
  bool cost = p->getString("rule") == "cost";
  auto time = *(*ready)[2 * int(cost) + int(r->getString("order") == "merged")].getAsInteger();
  // Bound both lines together, including a second dispatch and cut per row.
  int64_t peak = time;
  for (auto &v : *work)
    peak = std::max(peak, *v.getAsInteger());
  int64_t maxCharge = 0;
  for (auto &v : *ns)
    maxCharge = std::max(maxCharge, *v.getAsInteger());
  double bound = peak;
  for (int l = 0; l < 2; ++l)
    bound += double(*(*limits)[l * 2].getAsInteger()) *
             (4. + *(*limits)[l * 2 + 1].getAsInteger()) * maxCharge;
  int64_t scale = std::max<int64_t>(1, std::ceil(bound / (UINT32_MAX / 2)));
  auto encode = [&](int64_t v) { return llvm::divideCeil(v, scale); };
  Array prices, loads;
  if (auto *a = p->getArray("costs"))
    prices = *a;
  else
    for (auto [i, v] : llvm::enumerate(*ns))
      prices.push_back(cost ? int64_t(encode(*v.getAsInteger()))
                            : int64_t(i >= 5 && (i - 5) % 3 != 2));
  if (auto *a = p->getArray("static_load"))
    loads = *a;
  else
    for (auto &v : *work)
      loads.push_back(int64_t(encode(std::max(time, *v.getAsInteger()))));
  (*d)["cost_unit_ns"] = scale;
  (*d)["costs"] = std::move(prices);
  (*d)["static_load"] = std::move(loads);
  return Error::success();
}
} // namespace jq
