#include "jq/Support/ScheduleFile.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/RuntimeTables.h"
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
constexpr StringRef projections[] = {"router", "shared_w13", "shared_w2", "w13", "w2"};
constexpr StringRef hints[] = {"normal", "first", "last", "reuse"};
constexpr Field fields[] = {
    {"runtime.cache.router.weight", "enum", "normal|first|last|reuse", "fill"},
    {"runtime.cache.router.act", "enum", "normal|first|last", "fill"},
    {"runtime.cache.shared_w13.weight", "enum", "normal|first|last|reuse", "fill"},
    {"runtime.cache.shared_w13.act", "enum", "normal|first|last", "fill"},
    {"runtime.cache.shared_w2.weight", "enum", "normal|first|last|reuse", "fill"},
    {"runtime.cache.shared_w2.act", "enum", "normal|first|last", "fill"},
    {"runtime.cache.w13.weight", "enum", "normal|first|last|reuse", "fill"},
    {"runtime.cache.w13.act", "enum", "normal|first|last", "fill"},
    {"runtime.cache.w2.weight", "enum", "normal|first|last|reuse", "fill"},
    {"runtime.cache.w2.act", "enum", "normal|first|last", "fill"},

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
    {"compile.static.placement", "enum", "round_robin|packed|lpt|explicit", "static"},
    {"compile.static.workers", "integer", "worker count", "static"},
    {"compile.static.explicit", "array", "static owners", "static"},
    {"compile.prefix.assignment", "assignment", "modulo or expert owners", "prefix"},
    {"compile.prefix.form", "enum", "none|l2|ring", "prefix"},
    {"compile.prefix.pages", "integer", "nonnegative", "prefix"},
    {"compile.cuts.receive_slots", "integer", "0 or 1", "handoff"},
    {"runtime.partition.rule", "enum", "equal_pages|cost", "plan"},
    {"runtime.partition.costs", "costs", "3 cuts, 2 commands, triples per line and width", "plan"},
    {"runtime.partition.static_load", "costs", "one initial load per worker", "plan"},
    {"runtime.cuts.channels.cta", "boolean", "enabled", "division"},
    {"runtime.cuts.channels.cluster", "boolean", "enabled", "division"},
    {"runtime.cuts.channels.global", "boolean", "enabled", "division"},
    {"runtime.snap.cta", "number", "[0,1]", "division"},
    {"runtime.snap.cluster", "number", "[0,1]", "division"},
    {"runtime.snap.global", "number", "[0,1]", "division"},
    {"runtime.cuts.push_max_bytes", "integer", "nonnegative", "handoff"},
    {"runtime.traversal", "enum", "spatial|temporal", "plan"},
    {"compile.claims.enabled", "boolean", "independent workers", "claim"},
    {"runtime.claims.phi.w13", "number", "[0,1)", "claim"},
    {"runtime.claims.phi.w2", "number", "[0,1)", "claim"},
    {"runtime.claims.lookahead", "integer", "0 or 1", "claim"},
    {"runtime.order", "enum", "phase|merged", "plan"},
    {"runtime.expert_order", "enum", "id|count_desc", "plan"},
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
  Array owners, seeds;
  for (auto w : g.owners)
    owners.push_back(w);
  for (auto w : g.prefixOwners)
    seeds.push_back(w);
  Object compile{
      {"static",
       Object{{"placement", g.placement}, {"workers", g.workers}, {"explicit", std::move(owners)}}},
      {"claims", Object{{"enabled", g.claims}}},
      {"kernel", std::move(kernel)},
      {"prologue", std::move(prologue)},
      {"combine", Object{{"tokens", g.combineTokens}}},
      {"prefix", Object{{"assignment", seeds.empty() ? Value("modulo") : Value(std::move(seeds))},
                        {"form", g.seed     ? "ring"
                                 : g.prefix ? "l2"
                                            : "none"},
                        {"pages", g.prefix}}},
      {"cuts", Object{{"receive_slots", int(g.receive)}}}};
  Array prices, loads;
  for (auto x : g.prices)
    prices.push_back(x);
  for (auto x : g.loads)
    loads.push_back(x);
  Object partition{{"rule", g.costRule ? "cost" : "equal_pages"},
                   {"costs", prices.empty() ? Value("derived") : Value(std::move(prices))},
                   {"static_load", loads.empty() ? Value("derived") : Value(std::move(loads))}};
  Object channels{{"cta", bool(g.channels & 1)},
                  {"cluster", bool(g.channels & 2)},
                  {"global", bool(g.channels & 4)}};
  Object cache;
  for (auto [i, line] : llvm::enumerate(projections))
    cache[line] = Object{{"weight", hints[g.cache[2 * i]]}, {"act", hints[g.cache[2 * i + 1]]}};
  Object runtime{
      {"cache", std::move(cache)},
      {"claims", Object{{"phi", Object{{"w13", g.phiUp / 65536.0}, {"w2", g.phiDown / 65536.0}}},
                        {"lookahead", g.lookahead}}},
      {"partition", std::move(partition)},
      {"snap", Object{{"cta", g.snapCta / 65536.0},
                      {"cluster", g.snapCluster / 65536.0},
                      {"global", g.snapGlobal / 65536.0}}},
      {"cuts", Object{{"channels", std::move(channels)}, {"push_max_bytes", g.pushMax}}},
      {"traversal", g.temporal ? "temporal" : "spatial"},
      {"order", g.merged ? "merged" : "phase"},
      {"expert_order", g.countDesc ? "count_desc" : "id"},
      {"blocks", g.fit ? "fit" : "uniform"}};
  return Object{{"compile", std::move(compile)}, {"runtime", std::move(runtime)}};
}

int32_t encodeFraction(const Object &snap, StringRef channel) {
  return std::llround(*snap.getNumber(channel) * 65536);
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
    } else if (f->type == "assignment") {
      auto *a = v.getAsArray();
      valid = v.getAsString() == "modulo" || (a && !a->empty() && llvm::all_of(*a, [](auto &x) {
                                                return x.getAsInteger().has_value();
                                              }));
    } else if (f->type == "costs" && v.getAsString() == "derived") {
      valid = true;
    } else if (f->type == "array" || f->type == "costs") {
      auto a = v.getAsArray();
      valid = a && (!a->empty() || name == "compile.static.explicit") &&
              llvm::all_of(*a, [](auto &n) { return n.getAsInteger().has_value(); });
    } else if (f->type == "boolean")
      valid = v.getAsBoolean().has_value();
    if (!valid)
      return invalid(path, "expected " + f->type + " (" + f->domain + ")");
    if (f->type == "number") {
      *slot = encodeFraction(src, key) / 65536.0;
    } else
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
  auto *placement = c.getObject("static");
  g.placement = placement->getString("placement")->str();
  g.workers = *placement->getInteger("workers");
  for (auto &w : *placement->getArray("explicit"))
    g.owners.push_back(*w.getAsInteger());
  if (auto *a = prefix.getArray("assignment"))
    for (auto &w : *a)
      g.prefixOwners.push_back(*w.getAsInteger());
  g.seed = prefix.getString("form") == "ring";
  g.prefix = *prefix.getInteger("pages");
  if ((prefix.getString("form") == "none") != (g.prefix == 0))
    return invalid("buckets." + id + ".compile.prefix.pages", "must be zero exactly for none");
  auto slots = *c.getObject("cuts")->getInteger("receive_slots");
  if (slots > 1)
    return invalid("buckets." + id + ".compile.cuts.receive_slots", "expected 0 or 1");
  g.receive = slots;
  int hint = 0;
  for (auto line : projections)
    for (auto operand : {"weight", "act"}) {
      auto v = r.getObject("cache")->getObject(line)->getString(operand);
      g.cache[hint++] = llvm::find(hints, *v) - hints;
    }
  g.claims = *c.getObject("claims")->getBoolean("enabled");
  auto *claims = r.getObject("claims");
  auto *fraction = claims->getObject("phi");
  g.phiUp = encodeFraction(*fraction, "w13");
  g.phiDown = encodeFraction(*fraction, "w2");
  g.lookahead = *claims->getInteger("lookahead");
  auto &partition = *r.getObject("partition");
  g.costRule = partition.getString("rule") == "cost";
  if (auto *a = partition.getArray("costs"))
    for (auto &v : *a)
      g.prices.push_back(*v.getAsInteger());
  if (auto *a = partition.getArray("static_load"))
    for (auto &v : *a)
      g.loads.push_back(*v.getAsInteger());
  auto &channels = *r.getObject("cuts")->getObject("channels");
  g.channels = *channels.getBoolean("cta") + 2 * *channels.getBoolean("cluster") +
               4 * *channels.getBoolean("global");
  g.temporal = r.getString("traversal") == "temporal";
  g.merged = r.getString("order") == "merged";
  g.countDesc = r.getString("expert_order") == "count_desc";
  g.fit = r.getString("blocks") == "fit";
  g.snapCta = encodeFraction(snap, "cta");
  g.snapCluster = encodeFraction(snap, "cluster");
  g.snapGlobal = encodeFraction(snap, "global");
  g.pushMax = *r.getObject("cuts")->getInteger("push_max_bytes");
  return llvm::Error::success();
}
llvm::Expected<std::string> ScheduleFile::dump(tile::Layer layer) const {
  Object buckets;
  int64_t byteOffset = 0;
  for (auto kernel : layer.getOps<sched::Kernel>()) {
    auto config = layer.lookupSymbol<warp::Config>(kernel.getConfig());
    auto g = Schedule::read(config.getChoicesAttr());
    auto id = std::to_string(g.batch);
    Object entry = encode(g);
    Array widths;
    for (int n = 1; n <= g.width; ++n)
      widths.push_back(*std::lower_bound(g.widths.begin(), g.widths.end(), n));
    Object runtime{{"offset", byteOffset},
                   {"bytes", g.runtimeBytes()},
                   {"partition.rule", 4 * Schedule::CostRule},
                   {"partition.costs", 4 * Schedule::CutCosts},
                   {"partition.static_load", 4 * Schedule::StaticLoad},
                   {"cuts.channels", 4 * Schedule::Channels},
                   {"snap.cta", 4 * Schedule::CtaSnap},
                   {"snap.cluster", 4 * Schedule::ClusterSnap},
                   {"snap.global", 4 * Schedule::GlobalSnap},
                   {"cuts.push_max_bytes", 4 * Schedule::PushLimit},
                   {"traversal", 4 * Schedule::Temporal},
                   {"claims.phi.w13", 4 * Schedule::PhiUp},
                   {"claims.phi.w2", 4 * Schedule::PhiDown},
                   {"claims.lookahead", 4 * Schedule::Lookahead},
                   {"order", 4 * Schedule::Merged},
                   {"expert_order", 4 * Schedule::CountDesc},
                   {"blocks", 4 * Schedule::Fit}};
    for (auto [i, line] : llvm::enumerate(projections)) {
      runtime[("cache." + line + ".weight").str()] = 4 * (Schedule::Cache + 2 * i);
      runtime[("cache." + line + ".act").str()] = 4 * (Schedule::Cache + 2 * i + 1);
    }
    byteOffset += g.runtimeBytes();
    Array limits;
    auto pairs = g.batch * integer(layer.getDims(), schema::K);
    auto blocks = std::min(pairs, integer(layer.getDims(), schema::E) + pairs / g.width);
    for (auto finish : {tile::Finish::swiglu, tile::Finish::weighted_slot})
      for (auto c : layer.getOps<tile::Contract>())
        if (c.getExperts() == tile::Experts::routed && c.getEpilogue() == finish) {
          limits.push_back(llvm::divideCeil(c.getRows(), g.rows() * g.pair) * blocks);
          limits.push_back(c.getDepth() / g.pageK);
        }
    auto table = *kernel.getOps<sched::Table>().begin();
    Array assigned, work;
    for (auto w : table->getAttrOfType<DenseI64ArrayAttr>("assigned").asArrayRef())
      assigned.push_back(w);
    for (auto w : table->getAttrOfType<DenseI64ArrayAttr>("work").asArrayRef())
      work.push_back(w);
    Array charges, ready;
    for (auto v : g.chargesNs)
      charges.push_back(v);
    for (auto v : g.readyNs)
      ready.push_back(v);
    Object derived{{"charges_ns", std::move(charges)},
                   {"ready_ns", std::move(ready)},
                   {"static_owners", std::move(assigned)},
                   {"static_work", std::move(work)},
                   {"runtime", std::move(runtime)},
                   {"domain_bounds", std::move(limits)},
                   {"grid", g.grid},
                   {"capacity", g.capacity},
                   {"smem_bytes", kernel.getSmemBytes()},
                   {"smem", ranges((*kernel.getOps<sched::Smem>().begin()).getRanges())},
                   {"workspace", ranges((*kernel.getOps<sched::Workspace>().begin()).getRanges())},
                   {"width_lookup", std::move(widths)}};
    entry["derived"] = std::move(derived);
    if (auto err = resolveCosts(entry))
      return err;
    if (auto *b = input.getObject("buckets"))
      if (auto *o = b->getObject(id))
        if (auto *v = o->get("derived");
            v && (!v->getAsObject() || *v->getAsObject() != *entry.getObject("derived")))
          return invalid("buckets." + id + ".derived", "stale layout");
    buckets[id] = std::move(entry);
  }
  return llvm::formatv("{0:2}\n", Value(Object{{"schema", 1},
                                               {"device", device},
                                               {"spec", spec},
                                               {"buckets", std::move(buckets)}}))
      .str();
}
llvm::Expected<std::string> runtimeTable(StringRef schedule) {
  auto data = json::parse(schedule);
  if (!data)
    return data.takeError();
  auto *root = data->getAsObject();
  auto *buckets = root ? root->getObject("buckets") : nullptr;
  if (!buckets)
    return invalid("buckets", "missing resolved schedule");
  std::string bytes;
  uint64_t size = 0;
  for (auto &[id, item] : *buckets) {
    auto *entry = item.getAsObject();
    auto *derived = entry ? entry->getObject("derived") : nullptr;
    auto *layout = derived ? derived->getObject("runtime") : nullptr;
    auto offset = layout ? layout->getInteger("offset") : std::nullopt;
    auto length = layout ? layout->getInteger("bytes") : std::nullopt;
    if (!offset || !length || *offset < 0 || *offset % 4 || *length <= 4 * Schedule::StaticLoad ||
        *length % 4 || *length > INT32_MAX || *offset > INT32_MAX - *length)
      return invalid("buckets." + StringRef(id) + ".derived.runtime", "invalid offset");
    auto *r = entry->getObject("runtime");
    auto *snap = r ? r->getObject("snap") : nullptr;
    auto *cuts = r ? r->getObject("cuts") : nullptr;
    if (!cuts || !snap || !snap->getNumber("cta") || !snap->getNumber("cluster") ||
        !snap->getNumber("global") || !cuts->getInteger("push_max_bytes") ||
        !r->getString("traversal") || !r->getString("blocks") || !r->getString("expert_order"))
      return invalid("runtime", "incomplete table");
    std::vector<uint32_t> words(*length / 4);
    words[Schedule::CtaSnap] = encodeFraction(*snap, "cta");
    words[Schedule::ClusterSnap] = encodeFraction(*snap, "cluster");
    words[Schedule::GlobalSnap] = encodeFraction(*snap, "global");
    words[Schedule::PushLimit] = *cuts->getInteger("push_max_bytes");
    words[Schedule::Temporal] = r->getString("traversal") == "temporal";
    auto *cache = r->getObject("cache");
    int hint = 0;
    for (auto line : projections)
      for (auto operand : {"weight", "act"}) {
        auto *item = cache ? cache->getObject(line) : nullptr;
        auto v = item ? item->getString(operand) : std::nullopt;
        if (!v || !llvm::is_contained(hints, *v))
          return invalid("runtime.cache." + line + "." + operand, "missing or unknown priority");
        words[Schedule::Cache + hint++] = llvm::find(hints, *v) - hints;
      }
    words[Schedule::Merged] = r->getString("order") == "merged";
    words[Schedule::CountDesc] = r->getString("expert_order") == "count_desc";
    words[Schedule::Fit] = r->getString("blocks") == "fit";
    auto *c = entry->getObject("compile");
    if (!c || !c->getObject("cuts") || !c->getObject("kernel"))
      return invalid("compile", "missing geometry");
    auto *claims = r->getObject("claims");
    auto *fraction = claims ? claims->getObject("phi") : nullptr;
    if (!fraction || !fraction->getNumber("w13") || !fraction->getNumber("w2") ||
        !claims->getInteger("lookahead") || !c->getObject("claims"))
      return invalid("runtime.claims", "incomplete table");
    words[Schedule::PhiUp] = encodeFraction(*fraction, "w13");
    words[Schedule::PhiDown] = encodeFraction(*fraction, "w2");
    words[Schedule::Lookahead] = *claims->getInteger("lookahead");
    auto claimPath = ("buckets." + StringRef(id) + ".runtime.claims.").str();
    if (words[Schedule::Lookahead] > 1)
      return invalid(claimPath + "lookahead", "expected 0 or 1");
    for (auto index : {Schedule::PhiUp, Schedule::PhiDown})
      if (words[index] >= 65536 ||
          (words[index] && !c->getObject("claims")->getBoolean("enabled").value_or(false)))
        return invalid(claimPath + (index == Schedule::PhiUp ? "phi.w13" : "phi.w2"),
                       "expected Q16 below one and enabled pool for positive fraction");
    auto *channels = cuts->getObject("channels");
    auto *part = r->getObject("partition");
    auto *widths = c->getObject("kernel")->getArray("widths");
    auto *limits = derived->getArray("domain_bounds");
    auto path = ("buckets." + StringRef(id) + ".runtime.partition.").str();
    if (!part || !channels || !widths || !limits || limits->size() != 4)
      return invalid(path, "incomplete layout");
    words[Schedule::CostRule] = part->getString("rule") == "cost";
    int bit = 1;
    for (auto name : {"cta", "cluster", "global"}) {
      if (channels->getBoolean(name).value_or(false))
        words[Schedule::Channels] |= bit;
      bit *= 2;
    }
    auto *prices = derived->getArray("costs");
    auto *loads = derived->getArray("static_load");
    auto valid = [](const Array *a, size_t count) {
      return a && a->size() == count && llvm::all_of(*a, [](const Value &v) {
               auto x = v.getAsInteger();
               return x && *x >= 0 && *x <= UINT32_MAX;
             });
    };
    if (!valid(prices, 5 + 6 * widths->size()))
      return invalid(path + "costs", "expected 5 + 6 per width unsigned entries");
    if (!valid(loads, words.size() - Schedule::StaticLoad))
      return invalid(path + "static_load", "expected one unsigned entry per worker");
    uint64_t peak = 0;
    for (auto [i, v] : llvm::enumerate(*loads)) {
      words[Schedule::StaticLoad + i] = *v.getAsInteger();
      peak = std::max<uint64_t>(peak, *v.getAsInteger());
    }
    uint64_t cut = 0;
    for (int i = 0; i < 5; ++i) {
      words[Schedule::CutCosts + i] = *(*prices)[i].getAsInteger();
      if (i < 3)
        cut = std::max<uint64_t>(cut, words[Schedule::CutCosts + i]);
    }
    for (int l = 0; l < 2; ++l) {
      uint64_t maxPage = 0, maxFinish = 0;
      for (auto [i, v] : llvm::enumerate(*widths)) {
        int at = (l ? Schedule::DownPrices : Schedule::UpPrices) + 3 * (*v.getAsInteger() / 8 - 1);
        for (int j = 0; j < 3; ++j) {
          auto x = *(*prices)[5 + 3 * (l * widths->size() + i) + j].getAsInteger();
          if (j < 2 && !x)
            return invalid(path + "costs", "page cost must be positive");
          words[at + j] = x;
          auto &m = j == 2 ? maxFinish : maxPage;
          m = std::max<uint64_t>(m, x);
        }
      }
      uint64_t rows = *(*limits)[l * 2].getAsInteger(),
               pages = *(*limits)[l * 2 + 1].getAsInteger();
      auto row = maxPage * pages + maxFinish + 2ull * words[Schedule::UpCommand + l] + cut;
      if (row > UINT32_MAX || peak + row * rows > UINT32_MAX)
        return invalid(path + "costs", "worst-case finish exceeds uint32");
      peak += row * rows;
    }
    if (!c->getObject("cuts")->getInteger("receive_slots").value_or(0) &&
        ((words[Schedule::Channels] & 1 && words[Schedule::CtaSnap] < 32768) ||
         (words[Schedule::Channels] & 2 &&
          c->getObject("kernel")->getInteger("cluster").value_or(0) > 1 &&
          words[Schedule::ClusterSnap] < 32768 && words[Schedule::PushLimit])))
      return invalid("buckets." + StringRef(id) + ".compile.cuts.receive_slots",
                     "local transfers require one slot");
    size += *length;
    if (bytes.size() < uint64_t(*offset + *length))
      bytes.resize(*offset + *length);
    std::memcpy(bytes.data() + *offset, words.data(), *length);
  }
  if (bytes.size() != size)
    return invalid("derived.runtime", "invalid table extent");
  return bytes;
}

llvm::Error updateRuntime(StringRef directory, StringRef overrides) {
  auto read = [](StringRef name) -> llvm::Expected<Object> {
    auto file = llvm::MemoryBuffer::getFile(name);
    if (!file)
      return llvm::createFileError(name, file.getError());
    auto parsed = json::parse((*file)->getBuffer());
    if (!parsed)
      return parsed.takeError();
    if (!parsed->getAsObject())
      return invalid(name, "expected object");
    return std::move(*parsed->getAsObject());
  };
  auto base = read((directory + "/schedule.json").str());
  if (!base)
    return base.takeError();
  auto change = read(overrides);
  if (!change)
    return change.takeError();
  auto *buckets = base->getObject("buckets");
  if (!buckets)
    return invalid("buckets", "missing compiled buckets");
  for (auto &[key, v] : *change) {
    auto name = StringRef(key);
    if (name == "all" || name == "buckets") {
      if (!v.getAsObject())
        return invalid(name, "expected object");
      if (name == "buckets")
        for (auto &[k, row] : *v.getAsObject())
          if (!buckets->get(k) || !row.getAsObject())
            return invalid("buckets." + StringRef(k), "unknown or malformed bucket");
    } else if ((name != "device" && name != "spec" && name != "schema") || !base->get(key) ||
               *base->get(key) != v)
      return invalid(name, "unknown or mismatched field");
  }
  for (auto &[id, value] : *buckets) {
    auto path = ("buckets." + StringRef(id)).str();
    auto *entry = value.getAsObject();
    if (!entry || !entry->getObject("compile"))
      return invalid(path, "missing compile fields");
    Object original = *entry->getObject("compile");
    if (auto *all = change->getObject("all"))
      if (auto err = merge(*entry, *all, "all", {}))
        return err;
    if (auto *updates = change->getObject("buckets"))
      if (auto *patch = updates->getObject(id)) {
        if (auto *v = patch->get("derived");
            v && (!entry->get("derived") || *entry->get("derived") != *v))
          return invalid(path + ".derived", "stale layout");
        if (auto err = merge(*entry, *patch, path, {}))
          return err;
      }
    if (*entry->getObject("compile") != original)
      return invalid(path + ".compile", "differs from compiled artifact");
    if (auto err = resolveCosts(*entry))
      return err;
  }
  auto text = llvm::formatv("{0:2}\n", Value(std::move(*base))).str();
  auto bytes = runtimeTable(text);
  if (!bytes)
    return bytes.takeError();
  return writeArtifacts(directory,
                        {{"schedule.json", std::move(text)}, {"runtime.bin", std::move(*bytes)}});
}
} // namespace jq
