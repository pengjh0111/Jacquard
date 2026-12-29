#include "jq/Support/Capabilities.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Derived.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Support/TargetSpec.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include <bit>

namespace jq {
namespace {
using namespace llvm;
namespace j = llvm::json;
Error invalid(const Twine &field, const Twine &why) {
  return createStringError("schedule v9 %s: %s", field.str().c_str(), why.str().c_str());
}
Error merge(j::Object &base, const j::Object &patch, StringRef prefix) {
  for (auto &[name, value] : patch) {
    StringRef key = name;
    auto path = (prefix + key).str();
    auto *old = base.get(key);
    if (!old)
      return invalid(path, "unknown field");
    if (auto *obj = old->getAsObject()) {
      if (!value.getAsObject())
        return invalid(path, "expected object");
      if (auto err = merge(*obj, *value.getAsObject(), path + "."))
        return err;
    } else {
      if (old->kind() != value.kind())
        return invalid(path, "field type differs from schema");
      *old = value;
    }
  }
  return Error::success();
}
struct Reader {
  const j::Object *obj;
  std::string path;
  std::string &message;
  void fail(StringRef key, const Twine &why) const {
    if (message.empty())
      message = (path + key + ": " + why).str();
  }
  Reader child(StringRef key) const {
    auto *entry = obj ? obj->getObject(key) : nullptr;
    if (!entry)
      fail(key, "expected object");
    return {entry, (path + key + ".").str(), message};
  }
  int64_t number(StringRef key, int64_t low = 0, int64_t high = INT32_MAX) const {
    auto v = obj ? obj->getInteger(key) : std::nullopt;
    if (!v || *v < low || *v > high) {
      fail(key, Twine("expected integer in [") + Twine(low) + "," + Twine(high) + "], got " +
                    (v ? std::to_string(*v) : "missing or non-integer"));
      return low;
    }
    return *v;
  }
  const j::Array &array(StringRef key, size_t count = 0) const {
    static const j::Array empty{};
    auto *a = obj ? obj->getArray(key) : nullptr;
    if (!a || a->empty() || (count && a->size() != count)) {
      fail(key, count ? Twine("expected array length ") + Twine(count)
                      : Twine("expected nonempty array"));
      return empty;
    }
    return *a;
  }
  Reader at(StringRef key, unsigned i, size_t fields) const {
    auto &a = array(key);
    auto *o = i < a.size() ? a[i].getAsObject() : nullptr;
    if (!o || o->size() != fields)
      fail(key, Twine("unexpected fields at index ") + Twine(i));
    return {o, (path + key + "[" + Twine(i) + "].").str(), message};
  }
  std::vector<int64_t> numbers(StringRef key, size_t size, int64_t low, int64_t high) const {
    std::vector<int64_t> out;
    for (auto &v : array(key, size)) {
      auto n = v.getAsInteger();
      if (!n || *n < low || *n > high) {
        fail(key, Twine("invalid entry at ") + Twine(out.size()));
        break;
      }
      out.push_back(*n);
    }
    return out;
  }
  void literal(StringRef key, StringRef expected) const {
    if (!obj || obj->getString(key) != expected)
      fail(key, Twine("expected ") + expected);
  }
};
} // namespace

std::string Capabilities::dump() const {
  return llvm::formatv("{0:2}\n", j::Value(j::Object(document))).str();
}
std::string Capabilities::binary() const {
  return std::string(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t));
}
llvm::Error Capabilities::patch(StringRef file, bool runtimeOnly) {
  if (file.empty())
    return validate();
  auto bytes = MemoryBuffer::getFile(file);
  if (!bytes)
    return createFileError(file, bytes.getError());
  auto parsed = j::parse((*bytes)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto *patch = parsed->getAsObject();
  if (!patch)
    return invalid(file, "expected an object");
  if (patch->get("schema") && patch->getInteger("schema") != 9) {
    StringRef first = "schema";
    size_t pos = StringRef::npos;
    std::string field;
    auto findUnknown = [&](auto &self, const j::Object &before, const j::Object &after,
                           Twine path) -> void {
      for (auto &[name, v] : before) {
        StringRef key = name;
        auto *known = after.get(key);
        if (known) {
          if (known->getAsObject() && v.getAsObject())
            self(self, *v.getAsObject(), *known->getAsObject(), path + key + ".");
          continue;
        }
        auto at = (*bytes)->getBuffer().find(("\"" + key + "\"").str());
        if (at < pos) {
          pos = at;
          field = (path + key).str();
        }
      }
    };
    findUnknown(findUnknown, *patch, document, "");
    if (!field.empty())
      first = field;
    return invalid("schema",
                   "unknown schema value, expected version 9, first unknown field " + first);
  }
  for (auto &[name, v] : *patch) {
    StringRef key = name;
    if (key == "runtime" || (!runtimeOnly && key == "compile"))
      continue;
    if (!document.get(key))
      return invalid(key, "unknown field");
    if (*document.get(key) != v)
      return invalid(key, "differs from compiled artifact");
  }
  auto prior = *document.getObject("runtime");
  auto &before = *prior.getObject("tables");
  if (auto err = merge(document, *patch, ""))
    return err;
  if (auto error = validate())
    return error;
  auto &runtime = *document.getObject("runtime");
  auto &tables = *runtime.getObject("tables");
  // Patch membership carries intent even if a control equals the active value.
  auto supplied = [&](StringRef section, StringRef key) {
    auto *changes = patch->getObject("runtime");
    auto *fields = changes ? changes->getObject(section) : nullptr;
    return fields && fields->get(key);
  };
  requested = {supplied("tables", "lease_target"), supplied("lease", "min_per_worker"),
               supplied("control", "pool_threshold"), supplied("control", "hysteresis"),
               supplied("prefetch", "w2_pages")};
  auto prime = [](const auto &r) {
    return r.getObject("pool")->getObject("preissue")->getInteger("depth");
  };
  reprice = prime(prior) != prime(runtime) || *before.get("feed") != *tables.get("feed") ||
            *before.get("strategy") != *tables.get("strategy") ||
            prior.getObject("ablation")->getString("strategy") !=
                runtime.getObject("ablation")->getString("strategy");
  declaredPrices.clear();
  for (StringRef key : {"page_cost", "up_source_cost", "chain_fixed", "merge_cost", "mode"}) {
    if (supplied("tables", key))
      declaredPrices[key] = *tables.get(key);
  }
  return Error::success();
}
llvm::Expected<Capabilities> Capabilities::from(mlir::ModuleOp module) {
  auto doc = module->getAttrOfType<mlir::StringAttr>("jq.capabilities");
  if (!doc)
    return invalid("jq.capabilities", "missing jq-choose-capabilities");
  return read(doc.getValue());
}
llvm::Expected<Capabilities> Capabilities::read(StringRef text) {
  auto value = j::parse(text);
  if (!value)
    return value.takeError();
  if (!value->getAsObject())
    return invalid("root", "expected object");
  Capabilities cfg{};
  cfg.document = std::move(*value->getAsObject());
  if (auto err = cfg.validate())
    return std::move(err);
  return cfg;
}

int64_t Capabilities::metadataBytes(int64_t experts, int64_t workers, int64_t threads,
                                    int64_t active, int64_t depth, int64_t slots, int64_t actSlots,
                                    int64_t units) {
  return llvm::alignTo(32 * experts + 8 * workers + 64 * (threads / warpSize) +
                           active * (512 + 8 * depth) + 32 * (slots + actSlots) + 20 * units + 4096,
                       1024);
}
llvm::Error Capabilities::bindWorkers(heddle::warp::Config config, bool finalize) {
  using namespace heddle::warp;
  auto layer = config->getParentOfType<heddle::tileview::Layer>();
  auto &body = config.getBody().front();
  singleRowPhases = 0;
  auto probe = config->getAttrOfType<mlir::IntegerAttr>("probe_single_row");
  if (config->hasAttr("probe_single_row") && (!probe || probe.getInt() < 1 || probe.getInt() > 3))
    return invalid("warp.config.probe_single_row", "expected a two-bit nonempty phase set");
  if (probe) {
    for (auto &e : entries)
      if (!llvm::is_contained(e.widths, 8))
        return invalid("warp.config.probe_single_row", "entry has no row8 template");
  }
  auto &feeds = *document.getObject("runtime")->getObject("tables")->getArray("feed");
  auto &tiles = *document.getObject("compile")->getArray("variants");
  auto &eligible = *document.getObject("compile")->getArray("combine_groups");
  auto &modes = *document.getObject("compile")->getArray("modes");
  auto count = std::distance(body.getOps<WorkType>().begin(), body.getOps<WorkType>().end());
  if (count != int64_t(tiles.size() + 3))
    return invalid("warp.worktype", "expected a chain per variant and feed, combine, control");
  llvm::SmallDenseSet<uint64_t> indices;
  llvm::SmallDenseSet<WorkKind> independent;
  std::string dtype;
  llvm::raw_string_ostream os(dtype);
  layer.getDtype().print(os);
  for (auto code : body.getOps<Opcode>()) {
    auto i = code.getCode();
    auto work = config.lookupSymbol<WorkType>(code.getWorktype());
    if (!work || i >= uint64_t(count) || !indices.insert(i).second)
      return invalid("warp.opcode", Twine("unknown or duplicate code ") + Twine(i));
    auto params = work.getParams();
    auto kind = work.getKind();
    if (params.get("single_row_impl") && (!probe || kind != WorkKind::chain))
      return invalid("warp.single_row_impl", "binding outside diagnostic chain");
    if (kind == WorkKind::chain || kind == WorkKind::combine) {
      auto type = params.getAs<mlir::StringAttr>("T");
      if (!type || type.getValue() != dtype)
        return invalid("warp.worktype.T", Twine("expected ") + dtype + " at opcode " + Twine(i));
    }
    if (kind != WorkKind::chain) {
      if (i < tiles.size() || !independent.insert(kind).second)
        return invalid("warp.opcode", Twine("conflicting independent work at ") + Twine(i));
      continue;
    }
    auto supply = stringifySupply(params.getAs<SupplyAttr>("supply").getValue());
    auto width = params.getAs<mlir::IntegerAttr>("N"),
         states = params.getAs<mlir::IntegerAttr>("S");
    if (i >= tiles.size() || !width || !states ||
        tiles[i].getAsObject()->getString("family") !=
            stringifyChainShape(params.getAs<ChainShapeAttr>("shape").getValue()) ||
        tiles[i].getAsObject()->getInteger("N") != width.getInt() ||
        tiles[i].getAsObject()->getInteger("S") != states.getInt())
      return invalid("warp.opcode", Twine("inconsistent chain binding at index ") + Twine(i));
    if (probe && width.getInt() == 8 && states.getInt() == 1 &&
        params.getAs<ChainShapeAttr>("shape").getValue() == ChainShape::row) {
      auto module = layer->getParentOfType<mlir::ModuleOp>();
      auto attr = module->getAttrOfType<mlir::DictionaryAttr>("jq.target");
      auto target = TargetSpec::read(attr, "jq.target");
      if (!target)
        return target.takeError();
      OpRegistry registry(module->getAttrOfType<mlir::ArrayAttr>("jq.ops"), attr, *target);
      llvm::SmallVector<mlir::NamedAttribute> axes;
      for (auto name : {"T", "M", "N", "S"}) {
        if (!params.get(name))
          return invalid("warp.single_row_impl", Twine("missing ") + name);
        axes.emplace_back(mlir::StringAttr::get(module.getContext(), name), params.get(name));
      }
      auto impl = registry.select("warp.single_row", axes, {}, 0, 0);
      if (!impl)
        return impl.takeError();
      auto ref = params.getAs<mlir::FlatSymbolRefAttr>("single_row_impl");
      if (!ref || ref.getValue() != impl->getAs<mlir::StringAttr>("name").getValue() ||
          singleRowPhases)
        return invalid("warp.single_row_impl", "missing, conflicting or duplicate binding");
      singleRowPhases = probe.getInt();
    } else if (params.get("single_row_impl"))
      return invalid("warp.single_row_impl", "requires row8 S1");
    if (finalize) {
      reprice |= feeds[i].getAsString() != supply;
      feeds[i] = supply.str();
    } else if (feeds[i].getAsString() != supply)
      return invalid("warp.supply", Twine("stale feed table at index ") + Twine(i));
  }
  if (probe && !singleRowPhases)
    return invalid("warp.single_row_impl", "probe has no executable candidate");
  for (auto work : body.getOps<WorkType>())
    if (!indices.contains(work.getCostIndex()))
      return invalid("warp.opcode", Twine("unbound ") + stringifyWorkKind(work.getKind()) +
                                        " worktype " + work.getSymName());
  if (indices.size() != size_t(count) || independent.size() != 3)
    return invalid("warp.opcode", "missing independent work type or variant binding");
  unsigned index = 0;
  for (auto mode : body.getOps<Mode>()) {
    if (index >= modes.size() || mode.getCaps().size() != size_t(groups))
      return invalid("warp.mode", "unexpected mode or group count");
    auto &alloc = *modes[index].getAsObject()->getArray("caps");
    auto &executors = *modes[index].getAsObject()->getArray("executors");
    for (auto [g, list] : llvm::enumerate(mode.getAllowed())) {
      if (alloc[g].getAsInteger() != mode.getCaps()[g])
        return invalid("warp.mode.caps", Twine("register class mismatch for group ") + Twine(g));
      auto allowed = llvm::cast<mlir::ArrayAttr>(list);
      llvm::SmallDenseSet<mlir::Attribute> ids;
      for (auto ref : allowed)
        if (!ids.insert(ref).second)
          return invalid("warp.mode.allowed", "duplicate permission");
      bool pairedMode = executors[g].getAsString() == "pair";
      for (auto work : body.getOps<WorkType>()) {
        auto ref = mlir::FlatSymbolRefAttr::get(work.getSymNameAttr());
        bool present = ids.contains(ref);
        if (work.getKind() == WorkKind::combine) {
          if (finalize && index == 0)
            eligible[g] = int64_t(present);
          else if (eligible[g].getAsInteger() != int64_t(present))
            return invalid("warp.mode.allowed", "inconsistent combine permission across modes");
          continue;
        }
        bool required = work.getKind() == WorkKind::chain
                            ? (pairedMode ? work.getExecutor() == Executor::pair
                                          : (work.getExecutor() == Executor::warpgroup &&
                                             mode.getCaps()[g] >= registers))
                            : (work.getKind() == WorkKind::control || !pairedMode);
        if (present != required)
          return invalid("warp.mode.allowed", Twine("inconsistent eligibility for ") +
                                                  work.getSymName() + " in group " + Twine(g));
      }
    }
    ++index;
  }
  if (index != modes.size())
    return invalid("warp.mode", "missing register mode");
  for (auto line : body.getOps<LeaseLine>())
    if (line.getSplitIndex() != uint64_t(targetOffset()) || line.getSnapIndex() != Sigma)
      return invalid("warp.lease_line", Twine("split or snap pointer disagrees with schedule at ") +
                                            line.getSymName());
  auto ctrl = *body.getOps<Controller>().begin();
  if (ctrl.getTableIndex() != uint64_t(controlOffset()) ||
      ctrl.getCount() != uint64_t(controllers) || ctrl.getPhi() != words[Phi])
    return invalid("warp.controller", "count, table index or phi disagrees with schedule");
  return Error::success();
}

llvm::Error Capabilities::validate() {
  std::string message;
  Reader root{&document, "", message};
  root.number("schema", 9, 9);
  auto limits = root.child("limits"), compile = root.child("compile"),
       runtime = root.child("runtime");
  auto kernel = compile.child("kernel"), pool = compile.child("pool"),
       ready = compile.child("fragments");
  auto tables = runtime.child("tables");
  traceRecords = compile.number("trace_records", 1, 1 << 20);
  auto grid = limits.number("workers", 1);
  controllers = compile.number("controllers", 0, std::min<int64_t>(1, grid - 1));
  workers = grid - controllers;
  inbox = compile.child("inbox").number("capacity", 1, INT32_MAX / grid);
  maxTokens = limits.number("max_tokens", 1, UINT16_MAX);
  recordStride =
      limits.number("record_stride", maxTokens, maxTokens * limits.number("top_k", 1, 32));
  auto coverage = compile.obj ? compile.obj->getString("hidden") : std::nullopt;
  if (!coverage || (*coverage != "slice" && *coverage != "full"))
    return invalid("compile.hidden",
                   "expected slice or full, got " + coverage.value_or("<missing>").str());
  sliced = *coverage == "slice";
  auto inner = limits.number("intermediate", 1);
  auto hidden = limits.number("hidden", 1);
  auto shared = limits.number("shared_intermediate", 0, INT32_MAX);
  auto experts = limits.number("experts", 1, UINT16_MAX);
  auto smemLimit = limits.number("smem", 1);
  auto regPool = limits.number("registers", 1);
  auto step = limits.number("reg_step", 1);
  auto minCap = limits.number("reg_min", 1);
  auto maxCap = limits.number("reg_max", minCap);
  auto maxThreads = limits.number("threads", threadsPerGroup);
  groups = kernel.number("warpgroups", 2, std::min<int64_t>(maxThreads / threadsPerGroup, 15));
  threads = kernel.number("threads", groups * threadsPerGroup, groups * threadsPerGroup);
  registers = regPool / threads / step * step;
  maxParts = kernel.number("max_parts", 2, 8);
  auto pages = pool.numbers("page_k", 2, panelBytes / 2, 4 * panelBytes / 2);
  if (!message.empty())
    return invalid("validation", message);
  pageK = pages[0];
  downK = pages[1];
  if (!std::has_single_bit(uint64_t(pageK)) || !std::has_single_bit(uint64_t(downK)) ||
      hidden % pageK || inner % downK || shared % downK)
    return invalid(
        "compile.pool.page_k",
        "expected [w13,w2] in 64,128,256 dividing the corresponding reduction dimensions");
  auto largest = std::max(pageK, downK);

  compile.number("cluster", 1, 1);
  routeMma = routeRows = false;
  splits = 0;
  int64_t routeEnd = 0;
  for (unsigned j = 0; j < compile.array("route").size(); ++j) {
    auto row = compile.at("route", j, 3);
    routeEnd = row.number("end", routeEnd + 1, maxTokens);
    auto form = row.obj ? row.obj->getString("form") : std::nullopt;
    if (!form || (*form != "gemv" && *form != "mma"))
      return invalid("compile.route.form", "expected gemv or mma");
    auto parts = row.number("splits", 1, std::min<int64_t>(8, hidden / pageK));
    if (!std::has_single_bit(uint64_t(parts)))
      return invalid("compile.route.splits", "expected a calibrated power of two");
    splits = std::max(splits, parts);
    routeMma |= *form == "mma";
    routeRows |= *form == "gemv";
  }
  if (!message.empty())
    return invalid("validation", message);
  if (routeEnd != maxTokens)
    return invalid("compile.route", "missing coverage through max_tokens");
  compile.child("static").literal("placement", "round_robin");
  prefix = compile.child("prefix").number("pages", 0, hidden / pageK);
  auto flag = compile.obj ? compile.obj->getBoolean("pdl") : std::nullopt;
  if (!flag || (*flag && !limits.number("pdl", 0, 1)))
    compile.fail("pdl", "expected supported boolean");
  pdl = flag.value_or(false);
  auto &variants = compile.array("variants");
  widths.clear();
  outerWidths.clear();
  tokenRows.clear();
  weightPairs.clear();
  activationPairs.clear();
  for (unsigned i = 0; i < variants.size(); ++i) {
    auto variant = compile.at("variants", i, 3);
    if (!message.empty())
      return invalid("validation", message);
    auto n = variant.number("N", limits.number("n_min", 1), limits.number("n_max", 1));
    auto states = variant.number("S", 1, 2);
    auto family = variant.obj->getString("family");
    if (family == "share_weight" || family == "share_activation") {
      auto &list = family == "share_weight" ? weightPairs : activationPairs;
      if (states != 1 || n % 8 || n / 2 >= registers || llvm::is_contained(list, n))
        variant.fail("N", Twine("illegal paired width ") + Twine(n));
      list.push_back(n);
      continue;
    }
    if (family == "token") {
      if (n < 128 || n > 256 || n % 64 || n / 2 >= registers || states != 1 || hidden % n ||
          (2 * inner) % n || llvm::is_contained(tokenRows, n))
        variant.fail("N", Twine("illegal token_m weight rows ") + Twine(n));
      tokenRows.push_back(n);
      continue;
    }
    if (family != "row")
      variant.fail("family", "expected row, token, share_weight or share_activation");
    if (!std::has_single_bit(uint64_t(n)) || n * states / 2 >= registers)
      variant.fail("N", "illegal accumulator width");
    if (states == 1) {
      if (!widths.empty() && widths.back() >= n)
        variant.fail("N", "expected increasing powers of two");
      widths.push_back(n);
    } else {
      if (widths.empty() || widths.back() != n || (!outerWidths.empty() && outerWidths.back() == n))
        variant.fail("S", "S=2 requires a preceding S=1 variant of the same width");
      outerWidths.push_back(n);
    }
  }
  if (widths.empty() || outerWidths.empty())
    return invalid("compile.variants", "missing stream or outer variant");
  for (auto n : weightPairs)
    if (!llvm::is_contained(widths, 2 * n))
      return invalid("compile.variants",
                     Twine("share_weight requires a row variant at width ") + Twine(2 * n));
  for (auto n : activationPairs)
    if (!llvm::is_contained(outerWidths, n))
      return invalid("compile.variants",
                     Twine("share_activation requires outer width ") + Twine(n));
  auto &strategies = compile.array("strategies", 4);
  if (!message.empty())
    return invalid("validation", message);
  constexpr StringLiteral names[] = {"stream", "outer", "resident", "packed"};
  for (unsigned i = 0; i < strategies.size(); ++i)
    if (strategies[i].getAsString() != names[i])
      compile.fail("strategies", "expected stream, outer, resident, packed");
  auto ablation = runtime.child("ablation");
  auto forced = ablation.obj ? ablation.obj->getString("strategy") : std::nullopt;
  if (!forced || (*forced != "auto" && !llvm::is_contained(names, *forced)))
    ablation.fail("strategy", "expected auto, stream, resident, outer or packed");
  entries.clear();
  std::vector<int64_t> covered;
  int64_t begin = 1;
  for (unsigned i = 0; i < compile.array("entries").size(); ++i) {
    auto entry = compile.at("entries", i, 2);
    auto end = entry.number("end", begin, maxTokens);
    auto subset = entry.numbers("widths", 0, 1, INT32_MAX);
    covered.insert(covered.end(), subset.begin(), subset.end());
    entries.push_back({begin, end, std::move(subset)});
    begin = end + 1;
  }
  if (covered != widths || begin != maxTokens + 1)
    return invalid("compile.entries", "must partition compiled widths and cover all token counts");
  auto &modeSet = compile.array("modes");
  if (paired() && (groups != 2 || modeSet.size() != 2))
    return invalid("compile.modes", "paired variants require a two-group pair mode");
  if (modeSet.size() > 2)
    return invalid("compile.modes", "expected compute and optional stream mode");
  auto mode = compile.at("modes", 0, 8);
  caps = mode.numbers("caps", groups, minCap, maxCap);
  for (auto cap : caps)
    if (cap % step || cap != registers)
      mode.fail("caps", Twine("compute cap must equal launch allocation ") + Twine(registers));
  for (auto &shape : mode.array("executors", groups))
    if (shape.getAsString() != "mma")
      mode.fail("executors", "launch cap requires mma");
  inflight = mode.number("mma_inflight", 1, 2);
  depth = pool.number("window", inflight + 1, 32);
  reserve = mode.number("reserved_slots", depth, depth);
  reserveAct = mode.number("reserved_activation", depth, depth);
  slots = mode.number("slots", reserve + 1, 64);
  active = ready.number("capacity", 1, 64);
  streamCaps.clear();
  lowCap = highCap = registers;
  if (modeSet.size() == 2) {
    auto other = compile.at("modes", 1, 8);
    streamCaps = other.numbers("caps", groups, minCap, maxCap);
    if (!message.empty())
      return invalid("validation", message);
    for (auto &[key, value] : *mode.obj)
      if (StringRef(key) != "caps" && StringRef(key) != "executors" &&
          (!other.obj->get(key) || *other.obj->get(key) != value))
        return invalid("compile.modes", "shared layouts must match");
    auto &shapes = other.array("executors", groups);
    if (!message.empty())
      return invalid("validation", message);
    if (paired()) {
      if (caps != streamCaps ||
          !llvm::all_of(shapes, [](auto &v) { return v.getAsString() == "pair"; }))
        return invalid("compile.modes[1].executors",
                       "pair members must share the launch caps and shape");
      streamCaps.clear();
    } else {
      int64_t total = 0;
      for (int g = 0; g < groups; ++g) {
        auto cap = streamCaps[g];
        bool mma = cap > registers;
        auto &expected = mma ? highCap : lowCap;
        if (cap % step || cap == registers || (expected != registers && expected != cap))
          return invalid("compile.modes[1].caps", "inconsistent register class");
        if (shapes[g].getAsString() != (mma ? "mma" : "warp"))
          return invalid("compile.modes[1].executors",
                         Twine("inconsistent shape at cap ") + Twine(cap));
        expected = cap;
        total += cap;
      }
      if (total != groups * registers)
        return invalid("compile.modes[1].caps", "unbalanced register redistribution");
    }
  }
  auto scanMax = ready.number("scan_limit", 1, std::min<int64_t>(32, active));
  if (!message.empty())
    return invalid("validation", message);
  maxWidth = std::max<int64_t>(widths.back(), tokenRows.empty() ? 0 : 64);
  if (maxWidth / 2 >= registers)
    return invalid("compile.variants", "accumulator exceeds mode cap");
  auto maxRows = tokenRows.empty() ? 128 : *std::max_element(tokenRows.begin(), tokenRows.end());
  slotBytes = pool.number("slot_bytes", maxRows * largest * 2, maxRows * largest * 2);
  actBytes = maxWidth * largest * 2;
  unitBytes = pool.number("unit_bytes", 1024, slotBytes + actBytes);
  if (!message.empty())
    return invalid("validation", message);
  if (unitBytes % 1024 || (slotBytes + actBytes) % unitBytes ||
      active * depth * ((slotBytes + actBytes) / unitBytes) > 64)
    return invalid("compile.pool.unit_bytes",
                   "expected KiB units dividing a complete page and at most 64 allocation units");
  auto area = mode.number("activation_bytes", (reserveAct + 1) * actBytes, 64 * actBytes);
  actSlots = area / actBytes;
  if (area % actBytes || (active > 1 && (slots < active * depth || actSlots < active * depth)))
    mode.fail("slots", "insufficient page or activation reservation for all live windows");
  // Shared metadata includes both prefix lines, water levels, mailboxes,
  // queue entries, pool barriers and fragment state. The generated TU
  // also asserts that the C++ storage fits this layout.
  auto fixed = metadataBytes(experts, workers, threads, active, depth, slots, actSlots,
                             active * depth * ((slotBytes + actBytes) / unitBytes));
  residentBytes = mode.number("resident_bytes", 0, smemLimit);
  if (residentBytes && residentBytes < widths.front() * hidden * 2)
    mode.fail("resident_bytes", "reservation smaller than the minimum resident width");
  if (residentBytes % 1024)
    mode.fail("resident_bytes", "expected a multiple of 1024");
  auto opening = routeMma ? groups * 2 * (64 + 8) * panelBytes : 0;
  smem = fixed + slots * slotBytes + area + residentBytes + opening;
  if (smem > smemLimit)
    mode.fail("activation_bytes",
              Twine("total shared bytes ") + Twine(smem) + " exceed " + Twine(smemLimit));
  auto mask = runtime.child("ablation").numbers("capability_masks", threads / warpSize, 0, 255);
  auto combineGroups = compile.numbers("combine_groups", groups, 0, 1);
  auto spin = runtime.child("worker").number("spin", 0);
  auto scan = runtime.child("fragments").number("scan_limit", 1, scanMax);
  timeout = runtime.child("debug").number("timeout_ms", 1);
  auto sigma = tables.number("sigma", 0, 1 << 16);
  auto phi = runtime.number("phi", 0, controllers ? 1 << 16 : 0);
  auto control = runtime.child("control");
  auto migrate = ablation.obj ? ablation.obj->getBoolean("migrate") : std::nullopt;
  if (!migrate)
    return invalid("runtime.ablation.migrate", "expected boolean");
  auto maxBlocks = std::min(maxTokens * limits.number("top_k", 1, 32),
                            maxTokens * limits.number("top_k", 1, 32) / widths.front() + experts);
  auto bound = maxBlocks * ((hidden + 2 * inner) / 64) * maxParts;
  if ((bound * phi >> 16) > inbox * workers)
    return invalid("compile.inbox.capacity", "insufficient space for unassigned leases");
  auto load = tables.numbers("static_load", 2 * grid, 0, INT32_MAX);
  auto prices = tables.numbers("page_cost", 2 * variants.size(), 1, INT32_MAX);
  auto extra = tables.numbers("up_source_cost", 2 * variants.size(), 0, INT32_MAX);
  auto merge = tables.numbers("merge_cost", 2 * variants.size(), 0, INT32_MAX);
  auto fixedCosts = tables.numbers("chain_fixed", 2 * variants.size(), 0, INT32_MAX);
  if (!message.empty())
    return invalid("validation", message);
  auto bit = [](heddle::warp::WorkKind kind) { return 1u << unsigned(kind); };
  bool safeFeed = true;
  for (const auto &allocation : {caps, streamCaps}) {
    if (allocation.empty())
      continue;
    unsigned allowed = 0, feedGroups = 0;
    bool chain = false, independentFeed = false;
    for (int g = 0; g < groups; ++g) {
      unsigned all = ~0u, any = 0;
      for (int w = 0; w < warpsPerGroup; ++w) {
        auto &bits = mask[g * warpsPerGroup + w];
        if (!combineGroups[g])
          bits &= ~bit(heddle::warp::WorkKind::combine);
        all &= bits;
        any |= bits;
      }
      bool mma = allocation[g] >= registers;
      auto bits = mma ? all : any;
      allowed |= bits;
      bool takesChain = mma && (all & bit(heddle::warp::WorkKind::chain));
      chain |= takesChain;
      if (bits & bit(heddle::warp::WorkKind::feed)) {
        ++feedGroups;
        independentFeed |= !takesChain;
      }
    }
    auto required = bit(heddle::warp::WorkKind::combine) | bit(heddle::warp::WorkKind::control);
    if (!chain || (allowed & required) != required)
      return invalid("runtime.ablation.capability_masks",
                     "missing complete chain group or combine/control executor");
    // A started consumer can occupy at most one executor per frame.
    safeFeed &= independentFeed || feedGroups > active;
  }
  if (paired()) {
    auto required = bit(heddle::warp::WorkKind::chain) | bit(heddle::warp::WorkKind::control) |
                    bit(heddle::warp::WorkKind::combine);
    for (auto bits : mask)
      if ((bits & required) != required)
        return invalid("runtime.ablation.capability_masks",
                       "pair needs collective chain, control and combine");
  }
  auto gains = tables.numbers("mode", variants.size(), -INT32_MAX, INT32_MAX);
  auto cost = tables.number("reconf");
  auto factor = runtime.number("mode_hysteresis");
  auto lookahead = runtime.number("mode_lookahead", 1, active);
  auto modeName = ablation.obj ? ablation.obj->getString("mode") : std::nullopt;
  if (!modeName || (*modeName != "auto" && *modeName != "compute" && *modeName != "stream"))
    return invalid("runtime.ablation.mode", "expected auto, compute or stream");
  if (paired() && *modeName != "auto")
    return invalid("runtime.ablation.mode", "pair menu requires automatic shape changes");
  if (streamCaps.empty() &&
      (*modeName == "stream" || llvm::any_of(gains, [](auto v) { return v > 0; })))
    return invalid("runtime.tables.mode", "stream mode unavailable");
  if (!message.empty())
    return invalid("validation", message);
  words.clear();
  for (auto n :
       {spin, scan, timeout, sigma, phi, runtime.child("debug").number("delay_ns", 0, 1000000)})
    words.push_back(n);
  words.push_back(runtime.child("lease").number("min_per_worker", 1, INT32_MAX / grid));
  words.push_back(runtime.child("worker").number("poll", 1, INT32_MAX));
  words.push_back(runtime.child("prefetch").number("w2_pages", 0, inner / downK));
  auto preissue = runtime.child("pool").child("preissue");
  words.push_back(preissue.number("depth", 0, depth));
  words.push_back(preissue.number("fragments", 1, active));
  auto borrow = ablation.obj->getBoolean("borrow");
  if (!borrow)
    return invalid("runtime.ablation.borrow", "expected boolean");
  auto dispatch = compile.obj->getString("dispatch");
  if (!dispatch || (*dispatch != "direct" && *dispatch != "queue"))
    return invalid("compile.dispatch",
                   "expected direct or queue, got " + dispatch.value_or("<missing>").str());
  direct = *dispatch == "direct";
  if (direct) {
    if (*migrate || *borrow || *modeName != "compute")
      return invalid("compile.dispatch=direct",
                     "requires runtime.ablation migrate=false, borrow=false and mode=compute");
    if (phi || scan != 1)
      return invalid("compile.dispatch=direct",
                     "requires runtime.phi=0 and fragments.scan_limit=1");
  }
  words.push_back(*borrow);
  words.insert(words.end(), mask.begin(), mask.end());
  words.insert(words.end(), load.begin(), load.begin() + 2 * workers);
  size_t segment = 0;
  auto expand = [&](Reader parent, StringRef field, auto append) {
    auto &array = parent.array(field);
    int64_t previous = 0;
    for (unsigned i = 0; i < array.size(); ++i) {
      if (field == "strategy" && previous == maxTokens) {
        previous = 0;
        if (++segment >= entries.size()) {
          parent.fail(field, "too many entry tables");
          break;
        }
      }
      bool transposed = field == "strategy" && array[i].getAsObject() &&
                        array[i].getAsObject()->get("token_rows");
      bool together =
          field == "strategy" && array[i].getAsObject() && array[i].getAsObject()->get("sharing");
      auto range = parent.at(field, i, field == "strategy" ? 6 + transposed + together : 2);
      auto end = range.number("end", previous + 1, maxTokens);
      if (!message.empty())
        break;
      auto extend = field == "strategy" && end == maxTokens ? recordStride - maxTokens : 0;
      append(range, end - previous + (previous == 0) + extend);
      previous = end;
    }
    if (previous != maxTokens || (field == "strategy" && segment + 1 != entries.size()))
      parent.fail(field, "missing coverage through max_tokens");
  };
  // Amortized merge surcharge per row. Folding it into the fixed term
  // preserves the exact integer cost coordinates used by bootstrap.

  for (size_t j = 0; j < prices.size(); ++j) {
    unsigned p = j % 2;
    fixedCosts[j] += merge[j];
    auto cost = (p ? inner / downK : hidden / pageK) * prices[j] + fixedCosts[j];
    if (cost > INT32_MAX)
      return invalid("runtime.tables.chain_fixed", "row cost overflows the lease target");
    // Even a variant omitted from this strategy table must support
    // one complete token block when selected by a runtime override.
    const auto &v = *variants[j / 2].getAsObject();
    int64_t span =
        v.getString("family") == "token" ? *v.getInteger("N") / 64 : (p ? 1 : *v.getInteger("S"));
    if (cost > (UINT32_MAX - grid) / std::max<int64_t>(1, (p ? hidden : 2 * inner) / 64 / span))
      return invalid("runtime.tables.page_cost",
                     Twine("32-bit phase price overflow at projection ") + Twine(p));
  }
  expand(tables, "lease_target", [&](Reader range, int64_t length) {
    auto cost = range.number("cost", 1, INT32_MAX);
    words.insert(words.end(), length, uint32_t(cost));
  });
  expand(tables, "strategy", [&](Reader range, int64_t length) {
    auto n = range.number("width", 1, maxWidth);
    auto &subset = entries[segment].widths;
    int64_t transposed = range.obj->get("token_rows") ? range.number("token_rows", 128, 256) : 0;
    if (transposed && (n != 64 || !llvm::is_contained(tokenRows, transposed)))
      range.fail("token_rows", "requires width 64 and a matching token_m variant");
    if (!transposed && !llvm::is_contained(subset, n))
      range.fail("width", Twine("uncompiled width ") + Twine(n));
    auto type = range.obj->getString("kind");
    if (!type || !llvm::is_contained(names, *type)) {
      range.fail("kind", "expected stream, outer, resident or packed");
      return;
    }
    auto states = range.number("S", 1, 2);
    if (states != (*type == "outer" ? 2 : 1))
      range.fail("S", "only outer uses S=2");
    if (*type == "resident" && n * hidden * 2 > residentBytes)
      range.fail("width", "resident tile exceeds resident_bytes");
    if (*type == "outer" && !llvm::is_contained(outerWidths, n))
      range.fail("width", "no S=2 variant");
    auto resident = range.number("resident_width", 0, maxWidth);
    auto outer = range.number("outer_width", 0, maxWidth);
    if (resident &&
        (!llvm::is_contained(subset, resident) || resident * hidden * 2 > residentBytes))
      range.fail("resident_width", "not compiled or exceeds resident_bytes");
    if (outer && (!llvm::is_contained(subset, outer) || !llvm::is_contained(outerWidths, outer)))
      range.fail("outer_width", "not compiled for S=2");
    if (*forced != "auto") {
      type = *forced;
      states = *type == "outer" ? 2 : 1;
      if (*type == "resident")
        n = resident;
      if (*type == "outer")
        n = outer;
      if (!n)
        range.fail("kind", "forced strategy unavailable in entry");
    }
    auto maxCount = range.number("end") == maxTokens ? recordStride : range.number("end");
    if (*type == "resident" &&
        std::min(maxCount, entries[segment].last * (recordStride / maxTokens)) > n)
      range.fail("width", "resident activation requires a single token block");
    if (transposed && (*type == "resident" || *type == "outer"))
      range.fail("kind", "token_m requires gather or dense input");
    auto strategy = std::distance(std::begin(names), llvm::find(names, *type));
    if (range.obj->get("sharing")) {
      auto sharing = range.obj->getString("sharing");
      if (transposed || *forced != "auto")
        range.fail("sharing", "requires a row tile and no forced activation override");
      if (sharing == "weight" && *type == "stream" && n % 2 == 0 &&
          llvm::is_contained(weightPairs, n / 2))
        strategy = 4;
      else if (sharing == "activation" && *type == "outer" &&
               llvm::is_contained(activationPairs, n))
        strategy = 5;
      else
        range.fail("sharing", "missing matching paired variant and strategy");
    }
    auto index = [&](bool down) {
      StringRef family = transposed               ? "token"
                         : strategy == 4          ? "share_weight"
                         : strategy == 5 && !down ? "share_activation"
                                                  : "row";
      auto width = transposed ? transposed : strategy == 4 ? n / 2 : n;
      auto size = down || strategy == 5 ? 1 : states;
      for (size_t v = 0; v < variants.size(); ++v) {
        auto &tile = *variants[v].getAsObject();
        if (tile.getString("family") == family && tile.getInteger("N") == width &&
            tile.getInteger("S") == size)
          return 2 * v + down;
      }
      range.fail("width", "missing price for selected variant");
      return size_t(0);
    };
    auto up = index(false), down = index(true);
    auto upPrice = *type == "packed" ? extra[up] : *type == "resident" ? extra[up + 1] : prices[up];
    if (!upPrice || upPrice * (hidden / pageK) + fixedCosts[up] > INT32_MAX) {
      range.fail("kind", Twine("missing or overflowing Up service for ") + *type + " variant " +
                             Twine(up / 2));
      return;
    }
    for (int64_t i = 0; i < length; ++i)
      for (auto value : {n | (states << 16) | (strategy << 24), upPrice, prices[down],
                         fixedCosts[up], fixedCosts[down], transposed})
        words.push_back(value);
  });
  if (!message.empty())
    return invalid("validation", message);
  // Slot zero is never used for a routed expert. A static lease uses the
  // entry's widest row S=1 implementation with gather Up and dense Down.
  // No split is possible, so no merge surcharge belongs to this slot.
  if (shared) {
    for (unsigned i = 0; i < entries.size(); ++i) {
      int64_t width = entries[i].widths.back();
      auto row = llvm::find_if(variants, [&](const auto &item) {
        auto &v = *item.getAsObject();
        return v.getString("family") == "row" && v.getInteger("N") == width &&
               v.getInteger("S") == 1;
      });
      if (row == variants.end())
        return invalid("compile.entries", Twine("missing shared row at width ") + Twine(width));
      size_t j = 2 * std::distance(variants.begin(), row);
      auto slot = variantOffset() + i * (recordStride + 1) * 6;
      words[slot] = width | (1u << 16);
      for (unsigned p = 0; p < 2; ++p) {
        words[slot + 1 + p] = prices[j + p];
        words[slot + 3 + p] = fixedCosts[j + p] - merge[j + p];
      }
      words[slot + 5] = 0;
    }
  }
  // For any non-negative slope a, F(n) <= a*n + max_i(F(i)-a*i).
  // Use the actual variant for each count. Bounding independent maxima
  // of price and block count rejects safe wide menus at long lengths.
  auto pairs = maxTokens * limits.number("top_k", 1, 32);
  for (unsigned i = 0; i < entries.size(); ++i) {
    auto first = variantOffset() + i * (recordStride + 1) * 6;
    for (unsigned p = 0; p < 2; ++p) {
      auto rows = (p ? hidden : 2 * inner) / 64;
      auto pages = p ? inner / downK : hidden / pageK;
      auto failure = [&] {
        return invalid("runtime.tables.page_cost",
                       Twine("32-bit phase price overflow at projection ") + Twine(p));
      };
      std::vector<int64_t> services(recordStride + 1);
      int64_t hi = 0;
      for (int64_t n = 1; n <= recordStride; ++n) {
        auto v = &words[first + 6 * n];
        auto width = v[0] & 0xffffu;
        auto span = v[5] ? v[5] / 64 : (p ? 1u : ((v[0] >> 16) & 255u));
        int64_t units = rows / span * ((n + width - 1) / width);
        int64_t price = pages * v[1 + p] + v[3 + p];
        if (!units || price > (UINT32_MAX - grid) / units)
          return failure();
        services[n] = price * units;
        hi = std::max(hi, (services[n] + n - 1) / n);
      }
      auto bound = [&](int64_t a) {
        int64_t bias = 0;
        for (int64_t n = 1; n <= recordStride; ++n)
          bias = std::max(bias, services[n] - a * n);
        return pairs * a + experts * bias;
      };
      // A maximum of affine functions is convex.
      int64_t lo = 0;
      while (lo < hi) {
        auto mid = lo + (hi - lo) / 2;
        if (bound(mid) <= bound(mid + 1))
          hi = mid;
        else
          lo = mid + 1;
      }
      if (bound(lo) > UINT32_MAX - grid)
        return failure();
      if (shared) {
        auto width = entries[i].widths.back();
        auto units = (maxTokens + width - 1) / width * ((p ? hidden : 2 * shared) / 64);
        auto staticCost = (p ? shared / downK : hidden / pageK) * int64_t(words[first + 1 + p]) +
                          words[first + 3 + p];
        if (staticCost > (UINT32_MAX - *std::max_element(load.begin(), load.end())) /
                             ((units + workers - 1) / workers))
          return invalid("runtime.tables.static_load", "32-bit shared price overflow");
      }
    }
  }
  words.push_back(paired() ? 1 : *modeName == "auto" ? 0 : *modeName == "compute" ? 1 : 2);
  words.push_back(lookahead);
  words.push_back(cost);
  words.push_back(factor);
  auto base = words.size();
  words.resize(base + 256);
  auto code = [](const j::Object &variant) {
    auto n = *variant.getInteger("N");
    if (variant.getString("family") == "share_weight")
      return 160 + n / 8;
    if (variant.getString("family") == "share_activation")
      return 192 + n / 8;
    return variant.getString("family") == "token" ? 128 + n / 64
                                                  : n / 8 + 64 * (*variant.getInteger("S") - 1);
  };
  for (unsigned i = 0; i < variants.size(); ++i) {
    auto *v = variants[i].getAsObject();
    words[base + code(*v)] = gains[i];
  }
  auto &feeds = tables.array("feed", variants.size());
  if (!message.empty())
    return invalid("validation", message);
  words.resize(feedOffset() + 256);
  for (unsigned i = 0; i < variants.size(); ++i) {
    auto v = variants[i].getAsObject();
    auto source = feeds[i].getAsString();
    if (!source || (*source != "self" && *source != "delegate"))
      return invalid("runtime.tables.feed",
                     Twine("expected self or delegate at index ") + Twine(i));
    if (*source == "delegate" &&
        (v->getString("family") == "share_weight" || v->getString("family") == "share_activation"))
      return invalid("runtime.tables.feed", "a two-group pair requires self supply");
    if (*source == "delegate" && !safeFeed)
      return invalid("runtime.ablation.capability_masks",
                     "missing feed executor for delegated variant");
    words[feedOffset() + code(*v)] = *source == "delegate";
  }
  words.push_back(*migrate);
  words.push_back(control.number("alpha", 1, 1 << 16));
  words.push_back(control.number("move_limit", 0, INT32_MAX));
  words.push_back(control.number("horizon"));
  words.push_back(control.number("pool_threshold", 1));
  words.push_back(control.number("spin"));
  words.push_back(control.number("initial_rate", 1));
  words.push_back(control.number("min_time", 1));
  expand(control, "hysteresis", [&](Reader range, int64_t length) {
    words.insert(words.end(), length, range.number("ns"));
  });
  if (!message.empty())
    return invalid("validation", message);
  return Error::success();
}
} // namespace jq
