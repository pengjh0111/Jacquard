#include "jq/Support/ScheduleFile.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/DeviceInfo.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
using namespace mlir;
namespace jq {
namespace {
namespace json = llvm::json;
using Object = json::Object;
using Value = json::Value;
using Array = json::Array;

llvm::Error invalid(const llvm::Twine &path, const llvm::Twine &reason) {
  return llvm::createStringError("%s", (path + ": " + reason).str().c_str());
}

struct Field {
  StringRef path, type, domain, reader;
};
constexpr Field fields[] = {
    {"compile.kernel.cluster", "integer", "resident cluster size", "launch"},
    {"compile.kernel.groups", "integer", "2 or 3", "roles"},
    {"compile.kernel.states", "integer", "1 or 2", "step"},
    {"compile.kernel.registers.producer", "integer", "setmaxnreg", "roles"},
    {"compile.kernel.registers.compute", "integer", "setmaxnreg", "roles"},
    {"compile.kernel.pair", "integer", "1 or 2", "activation"},
    {"compile.kernel.page_k", "integer", "panel multiple", "ring"},
    {"compile.kernel.depth", "integer", "greater than mma_inflight", "ring"},
    {"compile.kernel.widths", "array", "increasing multiples of 8 through 256", "dispatch"},
    {"compile.kernel.mma_inflight", "integer", "1 or 2", "step"},
    {"compile.kernel.act.mode.w13", "enum", "stream|resident", "activation"},
    {"compile.kernel.act.mode.w2", "enum", "stream|resident", "activation"},
    {"compile.kernel.act.depth", "integer", "greater than mma_inflight", "ring"},
    {"compile.kernel.act.warps", "integer", "1 or 2", "roles"},
    {"compile.kernel.pdl", "boolean", "supported by target", "launch"},
    {"compile.prologue.router.form", "enum", "gemv|mma", "router"},
    {"compile.prologue.router.splits", "integer", "divisor of pages", "router"},
    {"compile.prologue.select.placement", "enum", "distributed|replicated", "select"},
    {"compile.prologue.select.tokens_per_unit", "integer", "positive", "select"},
    {"compile.combine.tokens", "integer", "positive", "combine"},
    {"compile.prefix.form", "enum", "none|l2|ring", "prefix"},
    {"compile.prefix.pages", "integer", "nonnegative", "prefix"},
    {"compile.cuts.receive_slots", "integer", "0 or 1", "handoff"},
    {"runtime.snap.cta", "number", "[0,1]", "division"},
    {"runtime.snap.cluster", "number", "[0,1]", "division"},
    {"runtime.snap.global", "number", "[0,1]", "division"},
    {"runtime.cuts.push_max_bytes", "integer", "nonnegative", "handoff"},
    {"runtime.traversal", "enum", "spatial|temporal", "plan"},
    {"runtime.blocks", "enum", "uniform|fit", "plan"},
};
Object encode(const Schedule &g) {
  Array widths;
  for (auto n : g.widths)
    widths.push_back(n);
  Object kernel{{"cluster", g.cluster},
                {"groups", g.groups},
                {"states", g.states},
                {"registers", Object{{"producer", g.producerRegs}, {"compute", g.computeRegs}}},
                {"pair", g.pair},
                {"page_k", g.pageK},
                {"depth", g.depth},
                {"widths", std::move(widths)},
                {"mma_inflight", g.inflight},
                {"act", Object{{"mode", Object{{"w13", g.residentUp ? "resident" : "stream"},
                                               {"w2", g.residentDown ? "resident" : "stream"}}},
                               {"depth", g.actDepth},
                               {"warps", g.actWarps}}},
                {"pdl", g.pdl}};
  Object prologue{{"router", Object{{"form", g.gemv ? "gemv" : "mma"}, {"splits", g.splits}}},
                  {"select", Object{{"placement", g.replica ? "replicated" : "distributed"},
                                    {"tokens_per_unit", g.selectTokens}}}};
  Object compile{{"kernel", std::move(kernel)},
                 {"prologue", std::move(prologue)},
                 {"combine", Object{{"tokens", g.combineTokens}}},
                 {"prefix", Object{{"form", g.seed     ? "ring"
                                            : g.prefix ? "l2"
                                                       : "none"},
                                   {"pages", g.prefix}}},
                 {"cuts", Object{{"receive_slots", int(g.receive)}}}};
  Object runtime{{"snap", Object{{"cta", g.snapCta / 65536.0},
                                 {"cluster", g.snapCluster / 65536.0},
                                 {"global", g.snapGlobal / 65536.0}}},
                 {"cuts", Object{{"push_max_bytes", g.pushMax}}},
                 {"traversal", g.temporal ? "temporal" : "spatial"},
                 {"blocks", g.fit ? "fit" : "uniform"}};
  return Object{{"compile", std::move(compile)}, {"runtime", std::move(runtime)}};
}

llvm::Error merge(Object &dst, const Object &src, StringRef prefix, StringRef scope) {
  for (const auto &[key, v] : src) {
    auto path = (prefix + "." + StringRef(key)).str();
    auto name = (scope.empty() ? StringRef(key).str() : (scope + "." + StringRef(key)).str());
    if (key == "derived" && scope.empty() && prefix != "all")
      continue;
    auto *slot = dst.get(key);
    if (!slot)
      return invalid(path, "unknown field");
    if (auto *o = slot->getAsObject()) {
      if (!v.getAsObject())
        return invalid(path, "expected object");
      if (auto err = merge(*o, *v.getAsObject(), path, name))
        return err;
      continue;
    }
    auto f = llvm::find_if(fields, [&](auto &field) { return field.path == name; });
    if (f == std::end(fields))
      return invalid(path, "unknown field");
    bool valid = false;
    if (f->type == "enum") {
      SmallVector<StringRef> values;
      f->domain.split(values, '|');
      valid = v.getAsString() && llvm::is_contained(values, *v.getAsString());
    } else if (f->type == "integer") {
      auto n = v.getAsInteger();
      valid = n && *n >= 0 && *n <= INT32_MAX;
    } else if (f->type == "number") {
      auto n = v.getAsNumber();
      valid = n && *n >= 0 && *n <= 1;
    } else if (f->type == "array") {
      auto a = v.getAsArray();
      valid = a && !a->empty() &&
              llvm::all_of(*a, [](auto &n) { return n.getAsInteger().has_value(); });
    } else if (f->type == "boolean")
      valid = v.getAsBoolean().has_value();
    if (!valid)
      return invalid(path, "expected " + f->type + " (" + f->domain + ")");
    *slot = v;
  }
  return llvm::Error::success();
}

Object ranges(DictionaryAttr d) {
  Object out;
  for (auto attr : d) {
    Array a;
    for (auto n : cast<DenseI64ArrayAttr>(attr.getValue()).asArrayRef())
      a.push_back(n);
    out[attr.getName().getValue()] = std::move(a);
  }
  return out;
}
} // namespace
std::string scheduleSchema() {
  Array defs;
  for (auto &f : fields)
    defs.push_back(Object{{"name", f.path},
                          {"scope", f.path.split('.').first},
                          {"type", f.type},
                          {"values", f.domain},
                          {"reader", f.reader}});
  return llvm::formatv("{0:2}\n", Value(Object{{"schema", 1}, {"fields", std::move(defs)}})).str();
}

llvm::Expected<ScheduleFile> ScheduleFile::load(StringRef path, tile::Layer layer,
                                                const DeviceInfo &device) {
  ScheduleFile result;
  result.device = device.key();
  llvm::raw_string_ostream identity(result.spec);
  identity << layer.getDims() << "-" << layer.getDtype() << "-"
           << graph::stringifyMode(layer.getMode());
  for (auto s : layer.getOps<tile::Select>())
    identity << "-" << s.getLogitsDtype() << "-" << s.getRenorm() << "-"
             << graph::stringifyScore(s.getScore());
  if (path.empty())
    return result;
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file)
    return llvm::createFileError(path, file.getError());
  auto parsed = json::parse((*file)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto obj = parsed->getAsObject();
  if (!obj)
    return invalid(path, "expected schedule object");
  for (auto &[k, v] : *obj) {
    if (k == "schema") {
      if (v.getAsInteger() != 1)
        return invalid("schema", "expected version 1");
    } else if (k == "device" || k == "spec") {
      if (v.getAsString() != (k == "device" ? result.device : result.spec))
        return invalid(StringRef(k), "does not match compilation");
    } else if (k == "all" || k == "buckets") {
      if (!v.getAsObject())
        return invalid(StringRef(k), "expected object");
      if (k == "buckets")
        for (auto &[b, entry] : *v.getAsObject()) {
          auto key = StringRef(b);
          if (!llvm::any_of(layer.getBuckets(), [&](auto n) { return std::to_string(n) == key; }))
            return invalid("buckets." + key, "unknown bucket");
          if (!entry.getAsObject())
            return invalid("buckets." + key, "expected object");
        }
    } else
      return invalid(StringRef(k), "unknown field");
  }
  result.input = std::move(*obj);
  return result;
}

llvm::Error ScheduleFile::apply(Schedule &g) const {
  auto data = encode(g);
  auto id = std::to_string(g.batch);
  if (auto *all = input.getObject("all"))
    if (auto err = merge(data, *all, "all", {}))
      return err;
  if (auto *b = input.getObject("buckets"))
    if (auto *obj = b->getObject(id))
      if (auto err = merge(data, *obj, "buckets." + id, {}))
        return err;
  auto &c = *data.getObject("compile");
  auto &kernel = *c.getObject("kernel");
  auto &r = *data.getObject("runtime");
  auto &act = *kernel.getObject("act");
  auto &router = *c.getObject("prologue")->getObject("router");
  auto &select = *c.getObject("prologue")->getObject("select");
  auto &prefix = *c.getObject("prefix");
  auto &snap = *r.getObject("snap");
  g.groups = *kernel.getInteger("groups");
  g.cluster = *kernel.getInteger("cluster");
  g.states = *kernel.getInteger("states");
  g.producerRegs = *kernel.getObject("registers")->getInteger("producer");
  g.computeRegs = *kernel.getObject("registers")->getInteger("compute");
  g.pair = *kernel.getInteger("pair");
  g.pageK = *kernel.getInteger("page_k");
  g.depth = *kernel.getInteger("depth");
  g.inflight = *kernel.getInteger("mma_inflight");
  g.pdl = *kernel.getBoolean("pdl");
  g.widths.clear();
  for (auto &x : *kernel.getArray("widths"))
    g.widths.push_back(*x.getAsInteger());
  g.width = g.widths.back();
  g.actDepth = *act.getInteger("depth");
  g.actWarps = *act.getInteger("warps");
  g.residentUp = act.getObject("mode")->getString("w13") == "resident";
  g.residentDown = act.getObject("mode")->getString("w2") == "resident";
  g.gemv = router.getString("form") == "gemv";
  g.splits = *router.getInteger("splits");
  g.replica = select.getString("placement") == "replicated";
  g.selectTokens = *select.getInteger("tokens_per_unit");
  g.combineTokens = *c.getObject("combine")->getInteger("tokens");
  g.seed = prefix.getString("form") == "ring";
  g.prefix = *prefix.getInteger("pages");
  if ((prefix.getString("form") == "none") != (g.prefix == 0))
    return invalid("buckets." + id + ".compile.prefix.pages", "must be zero exactly for none");
  auto slots = *c.getObject("cuts")->getInteger("receive_slots");
  if (slots > 1)
    return invalid("buckets." + id + ".compile.cuts.receive_slots", "expected 0 or 1");
  g.receive = slots;
  g.temporal = r.getString("traversal") == "temporal";
  g.fit = r.getString("blocks") == "fit";
  g.snapCta = std::llround(*snap.getNumber("cta") * 65536);
  g.snapCluster = std::llround(*snap.getNumber("cluster") * 65536);
  g.snapGlobal = std::llround(*snap.getNumber("global") * 65536);
  g.pushMax = *r.getObject("cuts")->getInteger("push_max_bytes");
  return llvm::Error::success();
}
llvm::Expected<std::string> ScheduleFile::dump(tile::Layer layer) const {
  Object buckets;
  for (auto kernel : layer.getOps<sched::Kernel>()) {
    auto config = layer.lookupSymbol<warp::Config>(kernel.getConfig());
    auto g = Schedule::read(config.getChoicesAttr());
    auto id = std::to_string(g.batch);
    Object entry = encode(g);
    Array widths;
    for (int n = 1; n <= g.width; ++n)
      widths.push_back(*std::lower_bound(g.widths.begin(), g.widths.end(), n));
    Object derived{{"grid", g.grid},
                   {"capacity", g.capacity},
                   {"smem_bytes", kernel.getSmemBytes()},
                   {"smem", ranges((*kernel.getOps<sched::Smem>().begin()).getRanges())},
                   {"workspace", ranges((*kernel.getOps<sched::Workspace>().begin()).getRanges())},
                   {"width_lookup", std::move(widths)}};
    if (auto *b = input.getObject("buckets"))
      if (auto *o = b->getObject(id))
        if (auto *v = o->get("derived"); v && (!v->getAsObject() || *v->getAsObject() != derived))
          return invalid("buckets." + id + ".derived", "stale layout");
    entry["derived"] = std::move(derived);
    buckets[id] = std::move(entry);
  }
  return llvm::formatv("{0:2}\n", Value(Object{{"schema", 1},
                                               {"device", device},
                                               {"spec", spec},
                                               {"buckets", std::move(buckets)}}))
      .str();
}
} // namespace jq
