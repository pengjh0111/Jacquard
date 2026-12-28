#include "jq/Support/CostModel.h"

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
Expected<CostModel> CostModel::read(StringRef path, const DeviceInfo &device, bool sampleOpening) {
  constexpr StringRef groups[] = {"stream",    "fragment", "sync",       "step",     "dispatch",
                                  "retention", "reduce",   "launch",     "gather",   "prologue",
                                  "feed",      "lease",    "control",    "strategy", "reconf",
                                  "tail",      "exit",     "concurrency"};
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
  if (!object || object->getInteger("schema") != 6)
    return createStringError("calibration %s: expected schema 6", path.str().c_str());
  auto *info = object->getObject("device");
  if (!info || !info->getString("key"))
    return createStringError("calibration %s: missing device.key", path.str().c_str());
  auto actual = *info->getString("key");
  if (actual != key)
    return createStringError("calibration %s: device.key %s does not match %s", path.str().c_str(),
                             actual.str().c_str(), key.c_str());
  auto *values = object->getObject("groups");
  for (auto group : groups) {
    if (sampleOpening && (group == "dispatch" || group == "prologue"))
      continue;
    if (!values || !values->getObject(group) || values->getObject(group)->empty())
      return createStringError("calibration %s: missing group %s. Run %s", path.str().c_str(),
                               group.str().c_str(), command.c_str());
  }
  // The raw samples and stamp have no effect on selection.
  return parse(formatv("{0}", json::Value(std::move(*values))).str());
}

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
      if (group == "fragment") {
        SmallVector<StringRef> fields;
        StringRef(name).split(fields, '_');
        FragmentKey dimensions{};
        auto value = data.getAsNumber();
        if (fields.size() != dimensions.size() || !value || !std::isfinite(*value) || *value <= 0)
          return createStringError("cost model: invalid fragment service %s", key.c_str());
        for (auto [i, s] : llvm::enumerate(fields))
          if (s.getAsInteger(10, dimensions[i]) || dimensions[i] < 0)
            return createStringError("cost model: invalid fragment axis %s", key.c_str());
        model.fragments.emplace(dimensions, *value);
        continue;
      }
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

std::string CostModel::services(int64_t upK, int64_t downK, int64_t depth) const {
  // Keep measured coordinates, not a path to mutable calibration files.
  json::Object groups;
  auto put = [&](StringRef group, StringRef field, json::Value value) {
    if (!groups.getObject(group))
      groups[group.str()] = json::Object{};
    (*groups.getObject(group))[field.str()] = std::move(value);
  };
  for (auto &[key, price] : fragments) {
    if ((key[0] != upK && key[0] != downK) || key[1] != depth || key[9] != 1)
      continue;
    std::string name;
    for (auto axis : key)
      name += (name.empty() ? "" : "_") + std::to_string(axis);
    put("fragment", name, price);
  }
  for (auto &[key, t] : tables) {
    auto [group, field] = StringRef(key).split('.');
    if (group == "retention" || group == "dispatch")
      continue;
    if (t.axes.empty())
      put(group, field, t.values.front());
    else {
      json::Array axes;
      for (auto &a : t.axes)
        axes.push_back(json::Array(a));
      put(group, field, json::Object{{"axes", std::move(axes)}, {"values", json::Array(t.values)}});
    }
  }
  return formatv("{0}", json::Value(std::move(groups))).str();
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

Expected<double> CostModel::dispatchBytes(double count) const {
  // An isolated S=1 entry can be smaller than the first measured pair.
  // Charge it the full first sample. Never extrapolate above the menu.
  return query("dispatch.sass", {std::max(count, 2.)});
}
Expected<double> CostModel::dispatchEntry(double count) const {
  return query("dispatch.entry_ns", {std::max(count, 2.)});
}

Expected<double> CostModel::opening(unsigned hidden, unsigned experts, unsigned k, bool internal,
                                    bool mma, unsigned splits, double batch) const {
  auto suffix = formatv("_{0}_{1}_{2}_total", internal ? "internal" : "external",
                        mma ? "mma" : "gemv", splits)
                    .str();
  double total = 0, weight = 0;
  for (auto &[key, t] : tables) {
    StringRef name = key;
    if (!name.consume_front("prologue.") || !name.consume_back(suffix))
      continue;
    unsigned h, e, top;
    auto [a, rest] = name.split('_');
    auto [b, c] = rest.split('_');
    if (a.getAsInteger(10, h) || b.getAsInteger(10, e) || c.getAsInteger(10, top) || !h || !e ||
        !top)
      return createStringError("cost model: invalid prologue key %s", key.c_str());
    double distance = std::abs(std::log(double(hidden) / h)) +
                      std::abs(std::log(double(experts) / e)) + std::abs(std::log(double(k) / top));
    auto ns = query(key, {batch});
    if (!ns)
      return ns.takeError();
    if (!distance)
      return *ns;
    total += *ns / distance;
    weight += 1 / distance;
  }
  if (!weight)
    return createStringError("cost model: missing prologue.*%s", suffix.c_str());
  return total / weight;
}
} // namespace jq
