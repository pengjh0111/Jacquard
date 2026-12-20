#include "jq/Support/Capabilities.h"
#include "jq/Support/CostModel.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/RuntimeTables.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;
namespace jq {
#define GEN_PASS_DEF_CHOOSECAPABILITIES
#include "jq/Transforms/Passes.h.inc"

namespace {
namespace j = llvm::json;
using Object = j::Object;
using Array = j::Array;
// Keep hardware legality separate from measured service prices.
struct ProbeMenu {
  Array legal;
  llvm::Error load(ModuleOp module) {
    auto path = module->getAttrOfType<StringAttr>("jq.probes");
    if (!path)
      return llvm::createStringError("missing ptxas probes");
    auto buf = llvm::MemoryBuffer::getFile(path.getValue());
    if (!buf)
      return llvm::createFileError(path.getValue(), buf.getError());
    auto json = j::parse((*buf)->getBuffer());
    if (!json)
      return json.takeError();
    auto *rows = json->getAsArray();
    if (!rows)
      return llvm::createStringError("expected an array of ptxas probes");
    for (auto &entry : *rows) {
      auto *o = entry.getAsObject();
      if (!o || !o->getString("kind") || !o->getString("share") || !o->getBoolean("token") ||
          !o->getInteger("n") || !o->getInteger("s") || !o->getInteger("cap") ||
          !o->getInteger("launch") || !o->getInteger("threads") || !o->getArray("codes"))
        return llvm::createStringError("malformed ptxas probe record");
      if (o->getBoolean("legal") != true || !o->getArray("codes")->empty() ||
          o->getInteger("stack_bytes") != 0 || o->getInteger("spill_load_bytes") != 0 ||
          o->getInteger("spill_store_bytes") != 0 || o->getInteger("registers").value_or(0) <= 0 ||
          *o->getInteger("registers") > std::max(*o->getInteger("cap"), *o->getInteger("launch")))
        continue;
      legal.push_back(std::move(entry));
    }
    return llvm::Error::success();
  }
  bool supports(int64_t threads, int64_t launch, int64_t cap, StringRef kind,
                StringRef family = "row", int64_t n = 0, int64_t s = 0) const {
    StringRef share = family == "share_weight"       ? "weight"
                      : family == "share_activation" ? "activation"
                                                     : "none";
    return llvm::any_of(legal, [&](const j::Value &entry) {
      auto &v = *entry.getAsObject();
      return v.getInteger("threads") == threads && v.getInteger("launch") == launch &&
             v.getInteger("cap") == cap && v.getString("kind") == kind &&
             (!n ||
              (v.getInteger("n") == n && v.getInteger("s") == s &&
               v.getBoolean("token") == (family == "token") && v.getString("share") == share));
    });
  }
  llvm::Error validate(Capabilities &cfg) const {
    auto &c = *cfg.document.getObject("compile");
    for (auto &m : *c.getArray("modes")) {
      auto &caps = *m.getAsObject()->getArray("caps");
      auto &shapes = *m.getAsObject()->getArray("executors");
      for (unsigned i = 0; i < caps.size(); ++i) {
        int64_t cap = *caps[i].getAsInteger();
        auto executor = *shapes[i].getAsString();
        for (StringRef k : {"control", "combine", "feed"})
          if ((k != "feed" || executor != "pair") && !supports(cfg.threads, cfg.registers, cap, k))
            return llvm::createStringError("missing legal ptxas probe for %s at cap %lld",
                                           k.str().c_str(), (long long)cap);
        if (executor == "warp")
          continue;
        for (auto &v : *c.getArray("variants")) {
          auto &tile = *v.getAsObject();
          auto family = *tile.getString("family");
          if ((executor == "pair") != family.starts_with("share_"))
            continue;
          auto n = *tile.getInteger("N"), s = *tile.getInteger("S");
          if (!supports(cfg.threads, cfg.registers, cap, "chain", family, n, s))
            return llvm::createStringError(
                "missing legal ptxas probe for %s N=%lld S=%lld at cap %lld", family.str().c_str(),
                (long long)n, (long long)s, (long long)cap);
        }
      }
    }
    return llvm::Error::success();
  }
};
struct ChooseCapabilities : impl::ChooseCapabilitiesBase<ChooseCapabilities> {
  using Base::Base;
  void runOnOperation() override {
    if (auto err = choose()) {
      getOperation().emitError("jq-choose-capabilities: ") << llvm::toString(std::move(err));
      signalPassFailure();
    }
  }
  llvm::Error choose() {
    auto module = getOperation();
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device)
      return device.takeError();
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!target)
      return target.takeError();
    if (target->mma.family != "warpgroup_async")
      return llvm::createStringError("missing WGMMA, target mma.family=%s",
                                     target->mma.family.c_str());
    if (!target->regs.realloc)
      return llvm::createStringError("target lacks regs.realloc");
    auto root = module->getAttrOfType<DictionaryAttr>("jq.policy");
    auto policy = root ? root.getAs<DictionaryAttr>("capabilities") : DictionaryAttr{};
    if (!policy)
      return llvm::createStringError("missing policy.capabilities");
    std::string problem;
    auto num = [&](DictionaryAttr dict, StringRef key, int64_t low = 1, int64_t high = INT32_MAX) {
      auto v = dict ? dict.getAs<IntegerAttr>(key) : IntegerAttr{};
      if (!v || v.getInt() < low || v.getInt() > high) {
        if (problem.empty())
          problem = "invalid policy field " + key.str();
        return low;
      }
      return v.getInt();
    };
    auto array = [&](StringRef key, int64_t lower) {
      std::vector<int64_t> result;
      if (auto a = policy.getAs<ArrayAttr>(key))
        for (auto v : a) {
          auto n = dyn_cast<IntegerAttr>(v);
          if (!n || n.getInt() < lower || n.getInt() > INT32_MAX) {
            problem = "invalid policy." + key.str();
            break;
          }
          result.push_back(n.getInt());
        }
      if (result.empty())
        problem = "missing policy." + key.str();
      return result;
    };
    auto widths = array("widths", 1);
    auto groups = num(policy, "groups", 2, 15), mma = num(policy, "mma_groups", 1, groups - 1);
    auto inflight = num(policy, "inflight", 1, 7), active = num(policy, "active", 1, 64);
    auto maxParts = num(policy, "max_parts", 2, 8), pageK = num(policy, "page_k", 1, UINT16_MAX);
    auto targetRows = num(policy, "target_rows", 1, UINT16_MAX),
         sigma = num(policy, "sigma", 0, 1 << 16);
    auto spin = num(policy, "spin", 0), prefix = num(policy, "prefix_pages", 0);
    auto residentWidth = num(policy, "resident_width");
    auto outerWidth = num(policy, "outer_width");
    auto timeout = num(root.getAs<DictionaryAttr>("debug"), "timeout_ms");
    auto pdl = policy.getAs<BoolAttr>("pdl");
    if (!problem.empty())
      return llvm::createStringError("%s", problem.c_str());
    if (!pdl)
      return llvm::createStringError("missing pdl boolean");
    auto layers = module.getOps<tile::Layer>();
    if (!llvm::hasSingleElement(layers))
      return llvm::createStringError("expected one layer");
    auto layer = *layers.begin();
    auto dim = [&](StringRef k) { return integer(layer.getDims(), k); };
    auto h = dim(schema::H), i = dim(schema::I), b = dim(schema::Bmax);
    if (!layer.getDtype().isBF16())
      return llvm::createStringError("capability set requires bf16");
    for (auto c : layer.getOps<tile::Contract>())
      if (!c.getMenuAttr() || c.getMenuAttr().empty())
        return llvm::createStringError("missing jq-tile-decompose menu for %s",
                                       c.getSymName().str().c_str());
    auto workers = device->numSms;
    auto threads = groups * threadsPerGroup;
    auto regs = std::min(device->regsPerSm, target->regs.filePerSm);
    auto range = *target->regs.realloc;
    auto cap = regs / threads / range.step * range.step;
    auto depth = inflight + 1, slots = active == 1 ? depth + 1 : active * depth;
    auto mask = ((1LL << mma) - 1) << (groups - mma);
    auto uniform = [](int64_t n, int64_t x) {
      Array a;
      for (int64_t k = 0; k < n; ++k)
        a.push_back(x);
      return a;
    };
    auto calibration = module->getAttrOfType<StringAttr>("jq.calibration_path");
    if (!calibration)
      return llvm::createStringError("missing dispatch calibration");
    auto model = CostModel::read(calibration.getValue(), *device);
    if (!model)
      return model.takeError();
    ProbeMenu probes;
    if (auto err = probes.load(module))
      return err;
    auto budget = num(policy, "code_budget");
    Array variants, entries;
    int64_t first = 0;
    auto flush = [&](unsigned stop) {
      Array compiled;
      for (unsigned j = first; j < stop; ++j)
        compiled.push_back(widths[j]);
      entries.push_back(Object{{"end", stop == widths.size() ? b : widths[stop - 1]},
                               {"widths", std::move(compiled)}});
      first = stop;
    };
    int64_t count = 0;
    for (unsigned j = 0; j < widths.size(); ++j) {
      auto n = widths[j];
      auto added = n <= outerWidth ? 2 : 1;
      for (int states = 1; states <= added; ++states) {
        for (auto c : layer.getOps<tile::Contract>()) {
          if (c.getExperts() != tile::Experts::routed ||
              (states > 1 && c.getEpilogue() != tile::Finish::swiglu))
            continue;
          if (!llvm::any_of(c.getMenuAttr().getAsRange<tile::OptionAttr>(), [&](auto opt) {
                return opt.getForm() == tile::Form::line && opt.getMaxN() == n &&
                       opt.getStates() == states && opt.getActGroup() == 1;
              }))
            return llvm::createStringError("no legal menu entry for N=%lld S=%d", (long long)n,
                                           states);
          if (c.getEpilogue() == tile::Finish::swiglu) {
            auto available = c->getAttrOfType<ArrayAttr>("strategies");
            if (!available || available.size() != 4)
              return llvm::createStringError("incomplete activation menu");
          }
        }
        variants.push_back(Object{{"family", "row"}, {"N", n}, {"S", states}});
      }
      auto size = model->dispatchBytes(count + added);
      if (!size)
        return size.takeError();
      if (*size > budget) {
        auto minimum = model->dispatchBytes(added);
        if (!minimum)
          return minimum.takeError();
        if (!count || *minimum > budget || widths[j - 1] >= b)
          return llvm::createStringError("code_budget cannot cover the variant set");
        flush(j);
        count = 0;
      }
      count += added;
    }
    flush(widths.size());
    auto shared = layer.getDims().getAs<IntegerAttr>(schema::Is);
    Object limits{{"workers", workers},
                  {"max_tokens", b},
                  {"experts", dim(schema::E)},
                  {"top_k", dim(schema::K)},
                  {"hidden", h},
                  {"intermediate", i},
                  {"shared_intermediate", shared ? shared.getInt() : 0},
                  {"smem", std::min(target->smemPerCtaMax, device->smemPerBlockOptin)},
                  {"registers", regs},
                  {"reg_step", range.step},
                  {"reg_min", range.min},
                  {"reg_max", range.max},
                  {"n_min", target->mma.n.min},
                  {"n_max", target->mma.n.max},
                  {"threads", target->threadsPerCtaMax},
                  {"pdl", int(target->has({"launch.pdl"}))}};
    Object mode{{"caps", uniform(groups, cap)},
                {"executors", Array()},
                {"slots", slots},
                {"activation_bytes", slots * widths.back() * pageK * 2},
                {"resident_bytes", residentWidth * h * 2},
                {"reserved_slots", depth},
                {"reserved_activation", depth},
                {"mma_inflight", inflight}};
    for (int g = 0; g < groups; ++g)
      mode.getArray("executors")->push_back("mma");
    Array modes{Object(mode)};
    auto delta = num(policy, "mode_delta_steps", 1, range.max / range.step) * range.step;
    auto low = cap - delta * mma, high = cap + delta * (groups - mma);
    bool dual = low >= range.min && high <= range.max;
    if (dual) {
      Array caps;
      for (int g = 0; g < groups; ++g) {
        auto limit = mask & (1LL << g) ? high : low;
        caps.push_back(limit);
        (*mode.getArray("executors"))[g] = limit >= cap ? "mma" : "warp";
      }
      mode["caps"] = std::move(caps);
      modes.push_back(std::move(mode));
    }
    auto controllers = num(policy, "controllers", 0, std::min<int64_t>(1, workers - 1));
    RuntimeTables estimates;
    auto pricing = Pricing{h,
                           i,
                           shared ? shared.getInt() : 0,
                           dim(schema::E),
                           dim(schema::K),
                           b,
                           workers - controllers,
                           workers,
                           inflight,
                           slots,
                           device->smClockKHz,
                           targetRows,
                           num(policy, "lease_waves"),
                           outerWidth,
                           residentWidth,
                           layer.getMode() == graph::Mode::internal,
                           dual};
    if (auto err = estimates.build(*model, pricing, entries, variants))
      return err;
    auto lookahead = num(policy, "mode_lookahead", 1, active);
    auto cost = estimates.switchCost;
    auto factor = num(policy, "mode_hysteresis", 0);
    Object control{{"alpha", num(policy, "control_alpha")},
                   {"move_limit", num(policy, "control_move_limit")},
                   {"horizon", num(policy, "control_horizon", 0)},
                   {"pool_threshold", estimates.threshold},
                   {"spin", estimates.spin},
                   {"initial_rate", estimates.rate},
                   {"min_time", num(policy, "control_min_time")},
                   {"hysteresis", std::move(estimates.hysteresis)}};
    auto bytes = pageK * (2 * target->mma.m + widths.back()) * 2;
    auto unitBytes = llvm::alignTo((bytes * active * depth + 63) / 64, 1024);
    while (unitBytes < bytes && bytes % unitBytes)
      unitBytes += 1024;
    Object compile{
        {"trace_records", num(policy, "trace_records", 1, 1 << 20)},
        {"kernel", Object{{"warpgroups", groups}, {"threads", threads}, {"max_parts", maxParts}}},
        {"modes", std::move(modes)},
        {"variants", std::move(variants)},
        {"strategies", Array{"stream", "outer", "resident", "packed"}},
        {"entries", std::move(entries)},
        {"pool", Object{{"page_k", Array{pageK, pageK}},
                        {"window", depth},
                        {"unit_bytes", unitBytes},
                        {"slot_bytes", target->mma.m * pageK * 4}}},
        {"fragments", Object{{"capacity", active}, {"scan_limit", active}}},
        {"controllers", controllers},
        {"inbox", Object{{"capacity", num(policy, "inbox_capacity")}}},
        {"cluster", 1},
        {"pdl", pdl.getValue()},
        {"route", Object{{"form", estimates.mmaRoute ? "mma" : "gemv"}, {"splits", 1}}},
        {"static", Object{{"placement", "round_robin"}}},
        {"prefix", Object{{"pages", prefix}}}};
    if (!problem.empty())
      return llvm::createStringError("%s", problem.c_str());
    Array feed;
    for (size_t v = 0; v < compile.getArray("variants")->size(); ++v)
      feed.push_back("delegate");
    auto phasePrices = [&](auto &values) {
      Array costs;
      for (size_t v = 0; v < compile.getArray("variants")->size(); ++v)
        for (auto p : {0, 1})
          costs.push_back(values[p]);
      return costs;
    };
    Object tables{{"feed", std::move(feed)},
                  {"mode", std::move(estimates.mode)},
                  {"reconf", cost},
                  {"page_cost", phasePrices(estimates.page)},
                  {"chain_fixed", phasePrices(estimates.fixed)},
                  {"merge_cost", phasePrices(estimates.merge)},
                  {"strategy", std::move(estimates.strategy)},
                  {"lease_target", std::move(estimates.targets)},
                  {"static_load", uniform(2 * workers, 0)},
                  {"sigma", sigma}};
    Object runtime{
        {"tables", std::move(tables)},
        {"phi", 0},
        {"control", std::move(control)},
        {"mode_hysteresis", factor},
        {"mode_lookahead", lookahead},
        {"worker", Object{{"spin", spin}, {"poll", std::max<int64_t>(1, estimates.spin)}}},
        {"lease", Object{{"min_per_worker", pricing.leaseWaves}}},
        {"pool",
         Object{{"preissue", Object{{"depth", depth}, {"fragments", std::min(active, mma)}}}}},
        {"prefetch", Object{{"w2_pages", std::min(depth, i / pageK)}}},
        {"debug", Object{{"timeout_ms", timeout},
                         {"delay_ns", num(root.getAs<DictionaryAttr>("debug"), "delay_ns", 0)}}},
        {"fragments", Object{{"scan_limit", active}}},
        {"ablation", Object{{"strategy", "auto"},
                            {"migrate", true},
                            {"mode", "auto"},
                            {"capability_masks", uniform(threads / warpSize, 255)}}}};
    Capabilities cfg{};
    cfg.document = Object{{"schema", 3},
                          {"device", device->key()},
                          {"limits", std::move(limits)},
                          {"compile", std::move(compile)},
                          {"runtime", std::move(runtime)}};
    auto input = module->getAttrOfType<StringAttr>("jq.schedule_file");
    if (auto err = cfg.patch(input ? input.getValue() : StringRef(schedule.getValue()), false))
      return err;
    if (auto err = probes.validate(cfg))
      return err;
    for (auto n : cfg.tokenRows) {
      for (auto c : layer.getOps<tile::Contract>())
        if (c.getExperts() == tile::Experts::routed &&
            !llvm::any_of(c.getMenuAttr().getAsRange<tile::OptionAttr>(), [&](auto opt) {
              return opt.getForm() == tile::Form::token_m && opt.getMaxN() == n;
            }))
          return llvm::createStringError("missing token_m candidate at N=%lld", (long long)n);
    }
    auto *compiled = cfg.document.getObject("compile");
    // A schedule import can change the entry partition independently
    // of the local budget. Report the resolved menu on both round trips.
    if (input || !schedule.getValue().empty()) {
      pricing.workers = cfg.workers;
      pricing.slots = cfg.slots;
      pricing.inflight = cfg.inflight;
      pricing.outer = cfg.outerWidths.back();
      pricing.resident = cfg.residentBytes / (2 * h);
      pricing.dual = !cfg.streamCaps.empty();
      RuntimeTables resolved;
      if (auto err = resolved.build(*model, pricing, *compiled->getArray("entries"),
                                    *compiled->getArray("variants"), cfg.routeMma))
        return err;
      estimates.predictions = std::move(resolved.predictions);
    }
    Array report;
    for (auto &entry : cfg.entries) {
      int64_t count = entry.widths.size() + cfg.tokenRows.size() + cfg.weightPairs.size() +
                      cfg.activationPairs.size();
      for (auto n : entry.widths)
        count += llvm::is_contained(cfg.outerWidths, n);
      auto bytes = model->dispatchBytes(count);
      if (!bytes)
        return bytes.takeError();
      auto cycles = model->dispatchCycles(count);
      if (!cycles)
        return cycles.takeError();
      report.push_back(Object{{"first", entry.first},
                              {"last", entry.last},
                              {"variants", count},
                              {"sass_bytes", *bytes},
                              {"dispatch_cycles", *cycles}});
    }
    Object summary{{"legal_menu", std::move(probes.legal)},
                   {"entries", std::move(report)},
                   {"predictions", std::move(estimates.predictions)},
                   {"variants", *compiled->get("variants")},
                   {"modes", *compiled->get("modes")},
                   {"tables", *cfg.document.getObject("runtime")->get("tables")}};
    module->setAttr("jq.compile_report",
                    StringAttr::get(&getContext(),
                                    llvm::formatv("{0:2}\n", j::Value(std::move(summary))).str()));
    module->setAttr("jq.capabilities", StringAttr::get(&getContext(), cfg.dump()));
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
