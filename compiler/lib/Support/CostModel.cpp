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
  if (!object || object->getInteger("schema") != 3)
    return createStringError("calibration %s: expected schema 3", path.str().c_str());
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
static std::string unitKey(UnitShape s, StringRef field) {
  return formatv("unit.{0}_{1}_{2}_{3}_{4}_{5}_{6}_{7}", s.line, s.width, s.states, s.pageK, s.mode,
                 s.pair, int(s.first), field)
      .str();
}
// M5 replaces nearest-sample selection. Never mix the two projections or first flags.
Expected<UnitShape> CostModel::sample(UnitShape s) const {
  if (tables.contains(unitKey(s, "command")))
    return s;
  double best = std::numeric_limits<double>::infinity();
  UnitShape result{};
  auto prefix = ("unit." + s.line + "_").str();
  for (const auto &[name, t] : tables) {
    StringRef key(name);
    if (!key.consume_front(prefix) || !key.consume_back(s.first ? "_1_command" : "_0_command"))
      continue;
    SmallVector<StringRef> fields;
    key.split(fields, '_');
    UnitShape v = s;
    if (fields.size() != 5 || fields[0].getAsInteger(10, v.width) ||
        fields[1].getAsInteger(10, v.states) || fields[2].getAsInteger(10, v.pageK) ||
        fields[4].getAsInteger(10, v.pair) || v.width <= 0 || v.pageK <= 0)
      continue;
    v.mode = fields[3];
    double distance = std::abs(std::log2(double(v.width) / s.width)) +
                      std::abs(std::log2(double(v.pageK) / s.pageK)) + (s.states != v.states) +
                      (s.mode != v.mode) + (s.pair != v.pair);
    if (distance < best) {
      best = distance;
      result = v;
    }
  }
  if (!std::isfinite(best))
    return createStringError("cost model: missing %s", unitKey(s, "command").c_str());
  return result;
}

Expected<double> CostModel::unitCost(UnitShape s) const { return query(unitKey(s, "page")); }
Expected<double> CostModel::commandOverhead(UnitShape s) const {
  return query(unitKey(s, "command"));
}
Expected<double> CostModel::finishCost(UnitShape s) const { return query(unitKey(s, "finish")); }
Expected<double> CostModel::prologueTime(double batch, StringRef mode, StringRef form,
                                         int64_t splits, StringRef placement) const {
  return query(formatv("prologue.{0}_{1}_{2}_{3}_ids_visible", mode, form, splits, placement).str(),
               {batch});
}
Expected<double> CostModel::planTime(double batch, double active, StringRef rule, StringRef order,
                                     bool claims) const {
  auto k = query("plan.top_k");
  if (!k)
    return k.takeError();
  auto e = query("plan.experts");
  if (!e)
    return e.takeError();
  if (*k <= 0 || *e < *k || active < 0)
    return createStringError("cost model: invalid plan extent");
  auto span = std::min(*e, batch * *k) - *k;
  double fraction = span > 0 ? std::clamp((active - *k) / span, 0., 1.) : 0.;
  return query(formatv("plan.{0}_{1}_{2}", rule, order, int(claims)).str(), {batch, fraction});
}
Expected<double> CostModel::dispatchBytes(double count) const {
  return query("dispatch.sass", {count});
}
Expected<double> CostModel::dispatchPenalty(double count, double codeBytes) const {
  auto cycles = query("dispatch.entry", {count});
  if (!cycles)
    return cycles.takeError();
  auto bytes = dispatchBytes(count);
  if (!bytes)
    return bytes.takeError();
  if (!(*bytes > 0 && codeBytes > 0))
    return createStringError("cost model: expected positive dispatch code size");
  // Scale the observed dispatch interval by the relative instruction footprint.
  return *cycles * codeBytes / *bytes;
}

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

} // namespace jq
