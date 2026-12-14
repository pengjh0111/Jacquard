#include "jq/Support/CostModel.h"
#include "jq/Support/Calibration.h"
#include "jq/Support/DeviceInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include <cmath>
#include <limits>

using namespace llvm;

namespace jq {
Expected<std::string> loadCalibration(StringRef path, const DeviceInfo &device,
                                      ArrayRef<StringRef> groups) {
  auto key = device.key();
  std::string command = "PYTHONPATH=bench python -m jqcalibrate --device 0 --groups ";
  for (auto [i, name] : enumerate(groups)) {
    if (i)
      command += ",";
    command += name.str();
  }
  command += " --out calibration/" + key + ".json";
  auto data = MemoryBuffer::getFile(path);
  if (!data)
    return createStringError("calibration '%s' unavailable for %s. Run %s", path.str().c_str(),
                             key.c_str(), command.c_str());
  auto doc = json::parse((*data)->getBuffer());
  if (!doc)
    return createStringError("calibration %s: %s", path.str().c_str(),
                             toString(doc.takeError()).c_str());
  auto *object = doc->getAsObject();
  if (!object || object->getInteger("schema") != 1)
    return createStringError("calibration %s: expected schema 1", path.str().c_str());
  auto *info = object->getObject("device");
  if (!info || !info->getString("key"))
    return createStringError("calibration %s: missing device.key", path.str().c_str());
  auto actual = *info->getString("key");
  if (actual != key)
    return createStringError("calibration %s: device.key %s does not match %s", path.str().c_str(),
                             actual.str().c_str(), key.c_str());
  auto *values = object->getObject("groups");
  for (auto group : groups)
    if (!values || !values->getObject(group) || values->getObject(group)->empty())
      return createStringError("calibration %s: missing group %s. Run %s", path.str().c_str(),
                               group.str().c_str(), command.c_str());
  // The raw samples and stamp have no effect on selection.
  return formatv("{0}", json::Value(std::move(*values))).str();
}
} // namespace jq

namespace jq {
Expected<CostModel> CostModel::parse(StringRef groups) {
  auto doc = json::parse(groups);
  if (!doc)
    return doc.takeError();
  CostModel model;
  auto *root = doc->getAsObject();
  if (!root)
    return createStringError("cost model: expected calibration groups");
  for (auto &[group, object] : *root) {
    auto *fields = object.getAsObject();
    if (!fields)
      return createStringError("cost model: invalid group %s", group.str().c_str());
    for (auto &[name, data] : *fields) {
      auto key = (Twine(StringRef(group)) + "." + StringRef(name)).str();
      auto &t = model.tables[key];
      auto invalid = [&] {
        return createStringError("cost model: invalid grid or values for %s", key.c_str());
      };
      if (auto number = data.getAsNumber()) {
        if (!std::isfinite(*number))
          return invalid();
        t.values.push_back(*number);
        continue;
      }
      auto *grid = data.getAsObject();
      if (!grid || !grid->getArray("axes") || !grid->getArray("values"))
        return invalid();
      size_t count = 1;
      for (auto &a : *grid->getArray("axes")) {
        auto *coords = a.getAsArray();
        if (!coords || coords->empty() ||
            count > std::numeric_limits<size_t>::max() / coords->size())
          return invalid();
        auto &axis = t.axes.emplace_back();
        for (auto &c : *coords) {
          auto v = c.getAsNumber();
          if (!v || !std::isfinite(*v) || (!axis.empty() && axis.back() >= *v))
            return invalid();
          axis.push_back(*v);
        }
        count *= axis.size();
      }
      for (auto &v : *grid->getArray("values")) {
        auto n = v.getAsNumber();
        if (!n || !std::isfinite(*n))
          return invalid();
        t.values.push_back(*n);
      }
      if (count != t.values.size())
        return invalid();
    }
  }
  return model;
}

Expected<double> CostModel::query(StringRef key, ArrayRef<double> point) const {
  auto found = tables.find(key.str());
  if (found == tables.end())
    return createStringError("cost model: missing %s", key.str().c_str());
  auto &t = found->second;
  if (t.axes.size() != point.size())
    return createStringError("cost model: wrong rank for %s", key.str().c_str());
  struct Bracket {
    size_t lo, hi;
    double alpha;
  };
  SmallVector<Bracket> indices;
  for (auto [i, x] : enumerate(point)) {
    auto &a = t.axes[i];
    if (!(x >= a.front() && x <= a.back()))
      return createStringError("cost model: %s axis %zu value %g outside [%g, %g]",
                               key.str().c_str(), i, x, a.front(), a.back());
    size_t hi = std::lower_bound(a.begin(), a.end(), x) - a.begin();
    size_t lo = hi - (a[hi] != x);
    indices.push_back({lo, hi, lo == hi ? 0.0 : (x - a[lo]) / (a[hi] - a[lo])});
  }
  auto interpolate = [&](auto &self, size_t i, size_t offset) -> double {
    if (i == indices.size())
      return t.values[offset];
    auto [lo, hi, alpha] = indices[i];
    size_t base = offset * t.axes[i].size();
    double a = self(self, i + 1, base + lo);
    return lo == hi ? a : std::lerp(a, self(self, i + 1, base + hi), alpha);
  };
  return interpolate(interpolate, 0, 0);
}

Expected<double> CostModel::streamRate(double page, double inflight, double fraction) const {
  return query("stream.rate", {page, inflight, fraction});
}
Expected<double> CostModel::firstPage(StringRef level) const {
  return query(("stream.first_" + level).str());
}
Expected<double> CostModel::stepTime(StringRef projection, double s, double n,
                                     StringRef source) const {
  // P10 measures the same resident contraction before either projection's epilogue.
  if (!is_contained(ArrayRef<StringRef>{"w13", "w2", "router"}, projection))
    return createStringError("cost model: unknown projection %s", projection.str().c_str());
  return query(("step." + source).str(), {s, n});
}
Expected<double> CostModel::dispatchOverhead() const { return query("dispatch.cycles"); }
Expected<double> CostModel::handlerBudgetBytes() const { return query("dispatch.budget_bytes"); }
Expected<double> CostModel::hop(StringRef scope) const { return query(("sync." + scope).str()); }
Expected<double> CostModel::claim(bool contended) const {
  return query(contended ? "sync.contended" : "sync.claim");
}

Expected<double> CostModel::move(StringRef path, double bytes) const {
  return query(("move." + path).str(), {bytes});
}
Expected<double> CostModel::reduce(StringRef mechanism, double p, double bytes) const {
  return query(("reduce." + mechanism).str(), {p, bytes});
}
Expected<double> CostModel::retention(StringRef policy, double setBytes, double ageNs) const {
  return query(("retention." + policy).str(), {setBytes, ageNs});
}
Expected<double> CostModel::shareRatio(double consumers, double paceNs, StringRef placement) const {
  return query(("share." + placement).str(), {consumers, paceNs});
}
Expected<double> CostModel::launchGap() const { return query("launch.gap"); }
Expected<double> CostModel::pdlOffset() const { return query("launch.pdl"); }

Expected<RingChoice> CostModel::selectRing(ArrayRef<RingCandidate> candidates, int64_t groups,
                                           int64_t minDepth) const {
  auto table = tables.find("stream.rate");
  if (table == tables.end() || table->second.axes.size() != 3)
    return createStringError("selectRing: missing stream.rate grid");
  auto &inflight = table->second.axes[1];
  RingChoice best{};
  for (auto c : candidates) {
    auto &pages = table->second.axes.front();
    if (c.bytesPerPage < pages.front() || c.bytesPerPage > pages.back())
      continue;
    for (int64_t d = minDepth; d <= c.maxDepth; ++d) {
      auto bytes = d * c.bytesPerPage * groups;
      if (bytes < inflight.front() || bytes > inflight.back())
        continue;
      auto rate = streamRate(c.bytesPerPage, bytes, 1.0);
      if (!rate)
        return rate.takeError();
      const int64_t shared = c.fixedBytes + bytes + d * groups * 16;
      if (*rate > best.rate || (*rate == best.rate && shared < best.shared))
        best = {c.pageK, d, bytes, *rate, c.actDepth, shared};
    }
  }
  if (!best.depth)
    return createStringError(
        "selectRing: no calibrated candidate fits the shared memory budget at depth >= %lld",
        (long long)minDepth);
  return best;
}

Expected<Variants> CostModel::selectVariants(int64_t batch, int64_t maxN,
                                             int64_t projections) const {
  auto budget = handlerBudgetBytes();
  if (!budget)
    return budget.takeError();
  auto bytes = query("dispatch.handler_bytes");
  if (!bytes)
    return bytes.takeError();
  if (*bytes <= 0 || *budget <= 0 || batch < 1 || maxN < 8 || projections < 1)
    return createStringError("selectVariants: invalid handler size, budget or extent");
  int64_t cap = std::min<int64_t>(maxN, std::max<uint64_t>(8, PowerOf2Ceil(batch)));
  Variants out{};
  for (int64_t n = 8; n <= cap; n *= 2)
    out.compiled.push_back(n);
  auto estimate = [&]() { return int64_t(std::ceil(*bytes * projections * out.compiled.size())); };
  while (out.compiled.size() > 1 && estimate() > *budget) {
    auto victim = out.compiled.begin() + (out.compiled.size() - 1) / 2;
    out.removed.push_back(*victim);
    out.compiled.erase(victim);
  }
  out.estimatedBytes = estimate();
  if (out.estimatedBytes > *budget)
    return createStringError("selectVariants: required handlers need %lld bytes, budget %g",
                             (long long)out.estimatedBytes, *budget);
  return out;
}
} // namespace jq
