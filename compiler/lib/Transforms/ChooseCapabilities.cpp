#include "jq/Support/Capabilities.h"
#include "jq/Support/CostModel.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/RuntimeTables.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include <bit>
#include <cmath>
#include <set>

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
struct Search {
  const ProbeMenu &probes;
  const CostModel &model;
  const TargetSpec &target;
  const DeviceInfo &device;
  int64_t h, inner, experts, k, maxTokens, shared, window, requestedUp, requestedDown,
      residentBytes;
  std::array<int64_t, 3> weights;
  int64_t codeBudget;
  std::optional<bool> tokenMenu;
  bool sampleOpening;
  struct Layout {
    int64_t groups = 0, active = 0, page = 0, down = 0, depth = 0, prime = 0, unit = 0;
    double score = std::numeric_limits<double>::infinity();
    int64_t tokenRows = 0;
    std::vector<bool> supply;
    Array report;
  };
  llvm::Expected<Layout> run(const std::vector<int64_t> &widths, int64_t outer, int64_t groupFilter,
                             int64_t frameFilter, int64_t inflight, bool mmaRoute) const {
    Array menu, axis;
    for (auto n : widths) {
      axis.push_back(n);
      for (int states = 1; states <= (n <= outer ? 2 : 1); ++states)
        menu.push_back(Object{{"family", "row"}, {"N", n}, {"S", states}});
    }
    Array entries{Object{{"end", maxTokens}, {"widths", std::move(axis)}}};
    auto pickup = model.query("feed.pickup");
    if (!pickup)
      return pickup.takeError();
    Layout best;
    std::set<std::tuple<int64_t, int64_t, int64_t>> windows;
    for (auto &[axis, time] : model.fragments)
      if (axis[1] > inflight && axis[1] <= 32 && axis[2] > 0 && axis[2] <= axis[1] &&
          (axis[0] == 64 || axis[0] == 128 || axis[0] == 256))
        windows.emplace(axis[0], axis[1], axis[2]);
    auto regs = std::min(device.regsPerSm, target.regs.filePerSm);
    auto range = *target.regs.realloc;
    for (int64_t groups = 2; groups * threadsPerGroup <= target.threadsPerCtaMax; ++groups) {
      if (groupFilter && groupFilter != groups)
        continue;
      auto threads = groups * threadsPerGroup;
      auto cap = regs / threads / range.step * range.step;
      if (cap > range.max || cap < range.min)
        continue;
      auto high = cap + range.step, low = cap - (groups - 1) * range.step;
      auto legal = [&](int64_t limit, bool mma) {
        for (StringRef kind : {"control", "combine", "feed"})
          if (!probes.supports(threads, cap, limit, kind))
            return false;
        if (mma)
          for (auto n : widths)
            for (int s = 1; s <= (n <= outer ? 2 : 1); ++s)
              if (!probes.supports(threads, cap, limit, "chain", "row", n, s))
                return false;
        return true;
      };
      if (!legal(cap, true))
        continue;
      // Prefer a menu that covers both independently schedulable
      // suppliers and all-MMA operation. An explicit smaller launch
      // can constrain the search to the compute-only mode.
      bool mixed = low >= range.min && high <= range.max && legal(low, false) && legal(high, true);
      std::set<int64_t> shapes;
      if (!tokenMenu.value_or(false))
        shapes.insert(0);
      if (tokenMenu.value_or(true)) {
        auto size = model.dispatchBytes(menu.size() + 1);
        if (!size)
          return size.takeError();
        if (*size <= codeBudget)
          for (auto &[axis, time] : model.fragments) {
            auto n = axis[3];
            if (axis[5] && !axis[6] && !(h % n) && !((2 * inner) % n) && n == 2 * target.mma.m &&
                probes.supports(threads, cap, cap, "chain", "token", n, 1) &&
                (!mixed || probes.supports(threads, cap, high, "chain", "token", n, 1)))
              shapes.insert(n);
          }
      }
      // A stream region has one independent supplier. A uniform
      // all-MMA region can fill every group if each chain feeds itself.
      for (int64_t active = 1; active <= groups - int(mixed); ++active) {
        if (frameFilter && frameFilter != active)
          continue;
        for (auto tokenRows : shapes)
          for (auto [page, depth, prime] : windows) {
            if (h % page || (window && depth != window) || (requestedUp && requestedUp != page))
              continue;
            for (auto [down, d, pre] : windows) {
              if (d != depth || pre != prime || inner % down || shared % down ||
                  (requestedDown && requestedDown != down))
                continue;
              auto slots = active == 1 ? depth + 1 : depth * active;
              auto width = tokenRows ? target.mma.m : widths.back();
              int64_t bytes = std::max(page, down) * (2 * target.mma.m + width) * 2;
              auto unit = llvm::alignTo((bytes * active * depth + 63) / 64, 1024);
              while (unit < bytes && bytes % unit)
                unit += 1024;
              auto fixed =
                  Capabilities::metadataBytes(experts, device.numSms, threads, active, depth, slots,
                                              slots, active * depth * bytes / unit);
              auto opening =
                  mmaRoute ? groups * 2 * (target.mma.m + target.mma.n.min) * panelBytes : 0;
              if (fixed + slots * bytes + residentBytes + opening >
                  std::min(target.smemPerCtaMax, device.smemPerBlockOptin))
                continue;
              auto options = Array(menu);
              if (tokenRows)
                options.push_back(Object{{"family", "token"}, {"N", tokenRows}, {"S", 1}});
              std::vector<bool> supply;
              for (auto &tile : options) {
                auto &o = *tile.getAsObject();
                auto n = *o.getInteger("N"), s = *o.getInteger("S");
                bool token = o.getString("family") == "token";
                double bestTime = std::numeric_limits<double>::infinity();
                bool delegate = false;
                for (int64_t feed = 0; feed <= int(active < groups); ++feed) {
                  auto up = model.fragments.find({page, depth, prime, n, s, token, 0, 0, feed, 1});
                  auto tail =
                      model.fragments.find({down, depth, prime, n, 1, token, 0, 1, feed, 1});
                  if (up == model.fragments.end() || tail == model.fragments.end() ||
                      !model.fragments.count({down, depth, prime, n, s, token, 0, 1, feed, 1}))
                    continue;
                  auto rows = token ? n : target.mma.m;
                  double time =
                      (double(h / page) * up->second + feed * *pickup) * (2 * inner / (rows * s));
                  // S=2 uses the matching S=1 handler on w2.
                  if (s == 1)
                    time += (double(inner / down) * tail->second + feed * *pickup) * (h / rows);
                  if (time < bestTime) {
                    bestTime = time;
                    delegate = feed;
                  }
                }
                if (!std::isfinite(bestTime))
                  break;
                supply.push_back(delegate);
              }
              if (supply.size() != options.size())
                continue;
              // A calibration run has a single fixed layout. There is no
              // entry-time or code-size estimate until its cubin is measured.
              if (sampleOpening && prime != depth)
                continue;
              double score = 0;
              if (!sampleOpening) {
                Pricing params{h,        inner,     shared,        experts,
                               k,        maxTokens, device.numSms, device.numSms,
                               inflight, slots,     depth,         prime,
                               page,     down,      outer,         residentBytes / (2 * h),
                               mmaRoute, mixed,     supply};
                params.frames = active;
                RuntimeTables trial;
                if (auto err = trial.build(model, params, entries, options))
                  return std::move(err);

                if (active < groups) {
                  // The layout may choose packed or resident Up. Quote the
                  // providers again with the selected source and actual K.
                  params.selected = &trial.strategy;
                  params.compareSupply = true;
                  RuntimeTables priced;
                  if (auto err = priced.build(model, params, entries, options))
                    return std::move(err);
                  supply = priced.providers;
                  trial = std::move(priced);
                }
                for (auto [index, pred] : llvm::enumerate(trial.predictions))
                  score += double(weights[index % weights.size()]) *
                           *pred.getAsObject()->getInteger("ns");
                best.report.push_back(Object{{"groups", groups},
                                             {"frames", active},
                                             {"window", depth},
                                             {"preissue", prime},
                                             {"page_k", Array{page, down}},
                                             {"token_rows", tokenRows},
                                             {"weighted_latency_ns", score}});
              }
              if (sampleOpening || score < best.score) {
                best.groups = groups;
                best.tokenRows = tokenRows;
                best.active = active;
                best.page = page;
                best.down = down;
                best.depth = depth;
                best.prime = prime;
                best.unit = unit;
                best.supply = supply;
                best.score = score;
              }
            }
          }
      }
    }
    if (!best.groups)
      return llvm::createStringError("no legal ptxas probe and calibrated fragment layout for "
                                     "compile.pool.window and page_k for groups=%lld frames=%lld",
                                     (long long)groupFilter, (long long)frameFilter);
    return best;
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
    auto timeout = num(root.getAs<DictionaryAttr>("debug"), "timeout_ms");
    auto input = module->getAttrOfType<StringAttr>("jq.schedule_file");
    auto path = input ? input.getValue() : StringRef(schedule.getValue());
    Object requested;
    if (!path.empty()) {
      auto data = llvm::MemoryBuffer::getFile(path);
      if (!data)
        return llvm::createFileError(path, data.getError());
      auto json = j::parse((*data)->getBuffer());
      if (!json)
        return json.takeError();
      if (auto *top = json->getAsObject())
        if (auto *c = top->getObject("compile"))
          requested = std::move(*c);
    }
    auto constraint = [&](StringRef section, StringRef field) -> int64_t {
      auto *obj = requested.getObject(section);
      return obj ? obj->getInteger(field).value_or(0) : 0;
    };
    int64_t groupFilter = constraint("kernel", "warpgroups"),
            frameFilter = constraint("fragments", "capacity");
    auto pdl = target->has({"launch.pdl"});
    auto layers = module.getOps<heddle::tileview::Layer>();
    if (!llvm::hasSingleElement(layers))
      return llvm::createStringError("expected one layer");
    auto layer = *layers.begin();
    auto dim = [&](StringRef k) { return integer(layer.getDims(), k); };
    auto h = dim(schema::H), i = dim(schema::I), b = dim(schema::Bmax);
    if (!layer.getDtype().isBF16())
      return llvm::createStringError("capability set requires bf16");
    for (auto c : layer.getOps<heddle::tileview::Contract>())
      if (!c.getMenuAttr() || c.getMenuAttr().empty())
        return llvm::createStringError("missing jq-tile-decompose menu for %s",
                                       c.getSymName().str().c_str());
    auto workers = device->numSms;
    auto regs = std::min(device->regsPerSm, target->regs.filePerSm);
    auto range = *target->regs.realloc;
    auto uniform = [](int64_t n, int64_t x) {
      Array a;
      for (int64_t k = 0; k < n; ++k)
        a.push_back(x);
      return a;
    };
    auto calibration = module->getAttrOfType<StringAttr>("jq.calibration_path");
    if (!calibration)
      return llvm::createStringError("missing dispatch calibration");
    bool sampleOpening = module->hasAttr("jq.sample_opening");
    auto model = CostModel::read(calibration.getValue(), *device, sampleOpening);
    if (!model)
      return model.takeError();
    ProbeMenu probes;
    if (auto err = probes.load(module))
      return err;
    auto budget = num(policy, "code_budget");
    auto variantBudget = num(policy, "variant_budget", 2);
    std::vector<int64_t> widths;
    int64_t outerWidth = 0;
    std::optional<bool> tokenMenu;
    if (auto *menu = requested.getArray("variants")) {
      tokenMenu = llvm::any_of(*menu, [](auto &x) {
        auto *o = x.getAsObject();
        return o && o->getString("family") == "token";
      });
      for (auto &entry : *menu) {
        auto *o = entry.getAsObject();
        if (!o || o->getString("family") != "row")
          continue;
        auto n = o->getInteger("N").value_or(0);
        if (o->getInteger("S") == 1)
          widths.push_back(n);
        else
          outerWidth = std::max(outerWidth, n);
      }
    } else {
      for (int64_t n = target->mma.n.min;
           n <= target->mma.n.max && int64_t(widths.size()) + 1 < variantBudget; n *= 2) {
        if (!llvm::any_of(model->fragments, [&](auto &item) {
              auto &a = item.first;
              return a[3] == n && a[4] == 1 && !a[5] && !a[6];
            }))
          continue;
        widths.push_back(n);
      }
      if (!widths.empty())
        outerWidth = widths.front();
    }
    if (widths.empty() || !outerWidth)
      return llvm::createStringError("missing calibrated row and outer variants");
    int64_t inflight = 1;
    int64_t residentBytes = widths.front() * h * 2;
    if (auto *m = requested.getArray("modes"); m && !m->empty() && m->front().getAsObject()) {
      auto &mode = *m->front().getAsObject();
      inflight = mode.getInteger("mma_inflight").value_or(1);
      if (auto bytes = mode.getInteger("resident_bytes")) {
        if (*bytes < 0 || *bytes % 1024 ||
            *bytes > std::min(target->smemPerCtaMax, device->smemPerBlockOptin) ||
            (*bytes && *bytes < widths.front() * h * 2))
          return llvm::createStringError(
              "compile.modes[0].resident_bytes: unsupported reservation %lld", (long long)*bytes);
        residentBytes = *bytes;
      }
    }
    int64_t forceUp = 0, forceDown = 0;
    if (auto *pool = requested.getObject("pool")) {
      if (auto *pages = pool->getArray("page_k")) {
        if (pages->size() != 2)
          return llvm::createStringError("compile.pool.page_k: expected two page dimensions");
        forceUp = pages->front().getAsInteger().value_or(0);
        forceDown = pages->back().getAsInteger().value_or(0);
        for (auto page : {forceUp, forceDown})
          if (page != 64 && page != 128 && page != 256)
            return llvm::createStringError("compile.pool.page_k: illegal page dimension %lld",
                                           (long long)page);
      }
    }
    auto *route = requested.getArray("route");
    if (sampleOpening &&
        (!groupFilter || !frameFilter || !constraint("pool", "window") || !forceUp || !forceDown ||
         tokenMenu.value_or(true) || !route || route->size() != 1))
      return llvm::createStringError(
          "jq-calibrate requires fixed groups, frames, window, page K, row menu and route");
    auto plan = Search{probes,
                       *model,
                       *target,
                       *device,
                       h,
                       i,
                       dim(schema::E),
                       dim(schema::K),
                       b,
                       layer.getDims().get(schema::Is) ? dim(schema::Is) : 0,
                       constraint("pool", "window"),
                       forceUp,
                       forceDown,
                       residentBytes,
                       {num(policy, "uniform_weight"), num(policy, "zipf_weight"),
                        num(policy, "hot_weight")},
                       budget,
                       tokenMenu,
                       sampleOpening}
                    .run(widths, outerWidth, groupFilter, frameFilter, inflight,
                         layer.getMode() == heddle::dynamic_graph::Mode::internal);
    if (!plan)
      return plan.takeError();
    auto groups = plan->groups, active = plan->active, pageK = plan->page, downK = plan->down;
    auto threads = groups * threadsPerGroup;
    auto cap = regs / threads / range.step * range.step;
    int64_t mma = groups - 1, depth = plan->depth, slots = active == 1 ? depth + 1 : active * depth;
    auto largest = std::max(pageK, downK);
    auto mask = ((1LL << mma) - 1) << (groups - mma);
    auto maxParts = std::max<int64_t>(2, std::min<int64_t>(8, active));
    int64_t sigma = 0, prefix = 0;
    if (!problem.empty())
      return llvm::createStringError("%s", problem.c_str());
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
        for (auto c : layer.getOps<heddle::tileview::Contract>()) {
          if (c.getExperts() != heddle::tileview::Experts::routed ||
              (states > 1 && c.getEpilogue() != heddle::tileview::Finish::swiglu))
            continue;
          if (!llvm::any_of(
                  c.getMenuAttr().getAsRange<heddle::tileview::OptionAttr>(), [&](auto opt) {
                    return opt.getForm() == heddle::tileview::Form::line && opt.getMaxN() == n &&
                           opt.getStates() == states && opt.getActGroup() == 1;
                  }))
            return llvm::createStringError("no legal menu entry for N=%lld S=%d", (long long)n,
                                           states);
          if (c.getEpilogue() == heddle::tileview::Finish::swiglu) {
            auto available = c->getAttrOfType<ArrayAttr>("strategies");
            if (!available || available.size() != 4)
              return llvm::createStringError("incomplete activation menu");
          }
        }
        variants.push_back(Object{{"family", "row"}, {"N", n}, {"S", states}});
      }
      if (sampleOpening)
        continue;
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
    if (plan->tokenRows)
      variants.push_back(Object{{"family", "token"}, {"N", plan->tokenRows}, {"S", 1}});
    if (auto menu = requested.getArray("variants"))
      for (auto &v : *menu) {
        auto o = v.getAsObject();
        if (!o || (o->getString("family") != "share_weight" &&
                   o->getString("family") != "share_activation"))
          continue;
        if (!o->getInteger("N") || o->getInteger("N").value_or(0) < target->mma.n.min ||
            o->getInteger("N").value_or(0) > target->mma.n.max || o->getInteger("S") != 1)
          return llvm::createStringError("compile.variants: invalid pair dimensions");
        variants.push_back(v);
        plan->supply.push_back(false);
      }
    auto shared = layer.getDims().getAs<IntegerAttr>(schema::Is);
    auto records = layer.getOps<heddle::tileview::Plan>();
    if (!llvm::hasSingleElement(records))
      return llvm::createStringError("tileview: expected one grouped record source");
    Object limits{{"workers", workers},
                  {"record_stride", (*records.begin()).getRecordStrideAttr().getInt()},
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
                {"activation_bytes",
                 slots * (plan->tokenRows ? target->mma.m : widths.back()) * largest * 2},
                {"resident_bytes", residentBytes},
                {"reserved_slots", depth},
                {"reserved_activation", depth},
                {"mma_inflight", inflight}};
    for (int g = 0; g < groups; ++g)
      mode.getArray("executors")->push_back("mma");
    Array modes{Object(mode)};
    auto delta = range.step;
    auto low = cap - delta * mma, high = cap + delta * (groups - mma);
    bool dual = low >= range.min && high <= range.max &&
                probes.supports(threads, cap, low, "control") &&
                probes.supports(threads, cap, high, "control");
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
    auto controllers = requested.getInteger("controllers").value_or(workers > 1);
    if (controllers < 0 || controllers > 1 || controllers >= workers)
      return llvm::createStringError("compile.controllers: invalid count %lld",
                                     (long long)controllers);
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
                           depth,
                           plan->prime,
                           pageK,
                           downK,
                           outerWidth,
                           residentBytes / (2 * h),
                           layer.getMode() == heddle::dynamic_graph::Mode::internal,
                           dual,
                           plan->supply};
    pricing.frames = active;
    pricing.sampleOpening = sampleOpening;
    pricing.materializeRoutes = !sampleOpening;
    if (sampleOpening)
      estimates.routes = *route;
    if (auto err = estimates.build(*model, pricing, entries, variants))
      return err;
    auto lookahead = std::min(active, plan->prime);
    auto cost = estimates.switchCost;
    int64_t factor = 1 << 16;
    Object control{{"alpha", (1 << 16) / (1 + lookahead)},
                   {"move_limit", estimates.moveLimit},
                   {"horizon", lookahead},
                   {"pool_threshold", estimates.threshold},
                   {"spin", estimates.spin},
                   {"initial_rate", estimates.rate},
                   {"min_time", std::max<int64_t>(1, estimates.spin)},
                   {"hysteresis", std::move(estimates.hysteresis)}};
    auto unitBytes = plan->unit;
    bool direct = requested.getString("dispatch").value_or("direct") == "direct";
    Object compile{
        {"combine_groups", uniform(groups, 1)},
        {"hidden", "slice"},
        {"dispatch", direct ? "direct" : "queue"},
        {"trace_records", num(policy, "trace_records", 1, 1 << 20)},
        {"kernel", Object{{"warpgroups", groups}, {"threads", threads}, {"max_parts", maxParts}}},
        {"modes", std::move(modes)},
        {"variants", std::move(variants)},
        {"strategies", Array{"stream", "outer", "resident", "packed"}},
        {"entries", std::move(entries)},
        {"pool", Object{{"page_k", Array{pageK, downK}},
                        {"window", depth},
                        {"unit_bytes", unitBytes},
                        {"slot_bytes", target->mma.m * largest * 4}}},
        {"fragments", Object{{"capacity", active}, {"scan_limit", active}}},
        {"controllers", controllers},
        {"inbox", Object{{"capacity", std::max<int64_t>(dim(schema::E) * active, depth * active)}}},
        {"cluster", 1},
        {"pdl", pdl},
        {"route", std::move(estimates.routes)},
        {"static", Object{{"placement", "round_robin"}}},
        {"prefix", Object{{"pages", prefix}}}};
    if (!problem.empty())
      return llvm::createStringError("%s", problem.c_str());
    Array feed;
    for (size_t v = 0; v < compile.getArray("variants")->size(); ++v)
      feed.push_back(plan->supply[v] ? "delegate" : "self");
    Object tables{{"feed", std::move(feed)},
                  {"mode", std::move(estimates.mode)},
                  {"reconf", cost},
                  {"page_cost", std::move(estimates.page)},
                  {"up_source_cost", std::move(estimates.upSource)},
                  {"chain_fixed", std::move(estimates.fixed)},
                  {"merge_cost", std::move(estimates.merge)},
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
        {"worker",
         Object{{"spin", estimates.spin}, {"poll", std::max<int64_t>(1, estimates.spin)}}},
        {"lease", Object{{"min_per_worker", estimates.minimum}}},
        {"pool", Object{{"preissue", Object{{"depth", plan->prime}, {"fragments", active}}}}},
        {"prefetch", Object{{"w2_pages", estimates.future}}},
        {"debug", Object{{"timeout_ms", timeout},
                         {"delay_ns", num(root.getAs<DictionaryAttr>("debug"), "delay_ns", 0)}}},
        {"fragments", Object{{"scan_limit", direct ? 1 : active}}},
        {"ablation", Object{{"strategy", "auto"},
                            {"migrate", !direct},
                            {"borrow", !direct},
                            {"mode", direct ? "compute" : "auto"},
                            {"capability_masks", uniform(threads / warpSize, 255)}}}};
    Capabilities cfg{};
    cfg.document = Object{{"schema", 9},
                          {"device", device->key()},
                          {"pricing", Object{{"internal", pricing.internal},
                                             {"sampling", sampleOpening},
                                             {"services", model->services(pageK, downK, depth)}}},
                          {"limits", std::move(limits)},
                          {"compile", std::move(compile)},
                          {"runtime", std::move(runtime)}};
    if (auto err = cfg.patch(path, false))
      return err;
    if (auto err = probes.validate(cfg))
      return err;
    for (auto n : cfg.tokenRows) {
      for (auto c : layer.getOps<heddle::tileview::Contract>())
        if (c.getExperts() == heddle::tileview::Experts::routed &&
            !llvm::any_of(
                c.getMenuAttr().getAsRange<heddle::tileview::OptionAttr>(), [&](auto opt) {
                  return opt.getForm() == heddle::tileview::Form::token_m && opt.getMaxN() == n;
                }))
          return llvm::createStringError("missing token_m candidate at N=%lld", (long long)n);
    }
    auto *compiled = cfg.document.getObject("compile");
    RuntimeTables resolved;
    if (auto err = resolved.resolve(cfg))
      return err;
    Array report;
    if (!sampleOpening)
      for (auto &entry : cfg.entries) {
        int64_t count = entry.widths.size() + cfg.tokenRows.size() + cfg.weightPairs.size() +
                        cfg.activationPairs.size();
        for (auto n : entry.widths)
          count += llvm::is_contained(cfg.outerWidths, n);
        auto bytes = model->dispatchBytes(count);
        if (!bytes)
          return bytes.takeError();
        auto entryNs = model->dispatchEntry(count);
        if (!entryNs)
          return entryNs.takeError();
        report.push_back(Object{{"first", entry.first},
                                {"last", entry.last},
                                {"variants", count},
                                {"sass_bytes", *bytes},
                                {"entry_ns", *entryNs}});
      }
    Object summary{{"layout_search", std::move(plan->report)},
                   {"legal_menu", std::move(probes.legal)},
                   {"entries", std::move(report)},
                   {"predictions", std::move(resolved.predictions)},
                   {"services", std::move(resolved.lookups)},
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
