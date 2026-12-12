#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/IR.h"
#include "jq/Support/Policy.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_WARPTOSCHED
#include "jq/Transforms/Passes.h.inc"

namespace {
class Layout {
public:
  explicit Layout(Builder &builder) : b(builder) {}

  void add(llvm::StringRef name, int64_t size, int64_t align = 1) {
    end = llvm::alignTo(end, align);
    regions.append(name, b.getDenseI64ArrayAttr({end, size}));
    end += size;
  }

  DictionaryAttr attr() { return regions.getDictionary(b.getContext()); }
  int64_t bytes() const { return end; }

private:
  Builder &b;
  NamedAttrList regions;
  int64_t end = 0;
};

class ScheduleBuilder {
public:
  ScheduleBuilder(tile::Layer layer, const TargetSpec &target, const DeviceInfo &device,
                  const Policy &policy, bool trace)
      : layer(layer), target(target), device(device), policy(policy), trace(trace),
        b(layer.getContext()), loc(layer.getLoc()) {}

  llvm::Error build() {
    auto &body = layer.getBody().front();
    auto configs = body.getOps<warp::Config>();
    auto plans = body.getOps<tile::RoutePlan>();
    if (!llvm::hasSingleElement(configs) || !llvm::hasSingleElement(plans))
      return llvm::createStringError("expected exactly one warp configuration and route plan");
    auto config = *configs.begin();
    auto plan = *plans.begin();
    auto specs = layer.getDims();
    auto nMax = integer(specs, schema::Nmax), bMax = integer(specs, schema::Bmax);
    auto experts = integer(specs, schema::E), pairs = bMax * integer(specs, schema::K);
    auto tokenBlocks = llvm::divideCeil(bMax, nMax);
    auto ordered = schedule(body, plan);
    if (!ordered)
      return ordered.takeError();

    Layout events(b), workspace(b), smem(b);
    for (auto counter : body.getOps<tile::Event>()) {
      int64_t count = 1;
      auto indices = counter.getIndices();
      if (!indices.empty()) {
        if (auto i = llvm::dyn_cast<IntegerAttr>(indices[0]))
          count = i.getInt();
        else if (auto symbol = llvm::dyn_cast<tile::EventSpaceAttr>(indices[0]);
                 symbol && symbol.getValue() == tile::EventSpace::token_blocks)
          count = tokenBlocks;
        else if (symbol && symbol.getValue() == tile::EventSpace::tokens)
          count = bMax;
        else
          return llvm::createStringError("invalid index space for @%s",
                                         counter.getSymName().str().c_str());
      }
      events.add(counter.getSymName(), count);
    }
    events.add(schema::cta_done, 1);
    for (auto buffer : body.getOps<tile::Buffer>()) {
      if (buffer.getKind() != tile::BufferKind::workspace)
        continue;
      int64_t extent = buffer.getDtype().getIntOrFloatBitWidth() / 8;
      for (auto dim : buffer.getDims()) {
        if (auto i = llvm::dyn_cast<IntegerAttr>(dim))
          extent *= i.getInt();
        else {
          auto name = llvm::cast<tile::SymDimAttr>(dim).getValue();
          extent *= name == tile::SymDim::tokens  ? bMax
                    : name == tile::SymDim::pairs ? pairs
                                                  : pairs + bMax;
        }
      }
      workspace.add(buffer.getSymName(), extent, policy.align.workspace);
    }
    workspace.add(schema::events, events.bytes() * 4, policy.align.workspace);
    if (trace)
      workspace.add(schema::trace,
                    (policy.recordsPerWarp + 1) * config.getWarps() * device.numSms * 40,
                    policy.align.workspace);

    int64_t barriers = 0;
    for (auto ch : body.getOps<warp::Channel>()) {
      int64_t align = ch.getFill() == warp::Fill::st_shared ? 16 : policy.align.smem;
      smem.add(ch.getSymName(), llvm::alignTo(ch.getSlotBytes(), align) * ch.getStages(), align);
      barriers += 2 * ch.getStages();
    }
    smem.add(schema::plan_counts, experts * 4, 4);
    smem.add(schema::plan_offsets, (experts + 1) * 4, 4);
    smem.add(schema::plan_pairs, pairs * 4, 4);
    smem.add(schema::barriers, barriers * 8, 8);
    int64_t limit = std::min(target.smemPerCtaMax, device.smemPerBlockOptin);
    if (smem.bytes() > limit) {
      std::string info;
      llvm::raw_string_ostream out(info);
      out << "shared memory " << smem.bytes() << " exceeds limit " << limit << " bytes (";
      llvm::interleaveComma(smem.attr(), out, [&](NamedAttribute attr) {
        out << attr.getName().strref() << '=' << llvm::cast<DenseI64ArrayAttr>(attr.getValue())[1];
      });
      return llvm::createStringError("%s)", info.c_str());
    }

    b.setInsertionPointToEnd(&body);
    auto kernel = createOp<sched::Kernel>(
        b, loc,
        {text("sym_name", "jq_moe_layer"), ref("config", config.getSymName()),
         text("target_name", target.name), text("nvcc_arch", target.nvccArch),
         attr("compute_capability", b.getDenseI64ArrayAttr(device.capability)),
         num("grid", device.numSms), num("threads", config.getWarps() * 32),
         num("smem_bytes", smem.bytes()), attr("buckets", layer.getBucketsAttr()),
         attr("static_placement", sched::StaticPlacementAttr::get(
                                      b.getContext(), sched::StaticPlacement::round_robin))},
        {}, {}, true);
    b.setInsertionPointToEnd(&kernel.getBody().front());
    for (Operation *operation : *ordered) {
      if (operation == plan.getOperation()) {
        auto registry = plan->getAttrOfType<DictionaryAttr>("registry");
        if (!registry)
          return llvm::createStringError("route plan is missing its registered op");
        NamedAttrList args({text("sym_name", plan.getSymName()), ref("buffer", plan.getBuffer()),
                            ref("callee", string(registry, "name")), attr("registry", registry)});
        if (auto after = plan.getAfterAttr()) {
          args.append(attr("event", after));
          args.append(attr("target", plan.getTargetAttr()));
        }
        createOp<sched::Plan>(b, loc, args.getAttrs());
        continue;
      }
      auto family = llvm::cast<warp::Family>(operation);
      bool dynamic = isDynamic(family);
      if (dynamic) {
        unsigned coordinates = 0;
        for (auto var : family.getDomain().getAsRange<tile::VarAttr>())
          if (var.getKind() == tile::ExtentKind::static_) {
            if (++coordinates > 2 || *var.getValue() >= 65536)
              return llvm::createStringError("@%s: tile_rr requires at most two static extents "
                                             "below 65536, got coordinate %u with extent %lld",
                                             family.getFamilyName().str().c_str(), coordinates,
                                             (long long)*var.getValue());
          }
      }
      NamedAttrList args(
          {text("sym_name", family.getFamilyName()), ref("family", family.getFamilyName()),
           attr("placement",
                sched::PlacementAttr::get(b.getContext(), dynamic ? sched::Placement::tile_rr
                                                                  : sched::Placement::static_))});
      createOp<sched::Phase>(b, loc, args.getAttrs());
    }
    createOp<sched::Events>(b, loc, {attr("ranges", events.attr())});
    auto space = createOp<sched::Workspace>(b, loc, {attr("ranges", workspace.attr())});
    space->setAttr("bytes", b.getI64IntegerAttr(workspace.bytes()));
    createOp<sched::Smem>(b, loc, {attr("ranges", smem.attr())});
    plan.erase();
    return llvm::Error::success();
  }

private:
  static bool isDynamic(warp::Family family) {
    return llvm::any_of(family.getDomain().getAsRange<tile::VarAttr>(),
                        [](auto v) { return v.getKind() == tile::ExtentKind::chains; });
  }

  llvm::Expected<llvm::SmallVector<Operation *>> schedule(Block &body, tile::RoutePlan plan) {
    llvm::SmallVector<Operation *> nodes;
    bool inserted = false;
    for (auto family : body.getOps<warp::Family>()) {
      if (!inserted && isDynamic(family)) {
        nodes.push_back(plan);
        inserted = true;
      }
      nodes.push_back(family);
    }
    if (!inserted)
      return llvm::createStringError("route plan requires a dynamic task family");
    llvm::StringMap<llvm::SmallVector<unsigned>> writers;
    for (auto [i, op] : llvm::enumerate(nodes))
      op->walk([&](warp::Notify notify) { writers[notify.getEvent()].push_back(i); });
    llvm::SmallVector<llvm::SmallSet<unsigned, 4>> prerequisites(nodes.size());
    llvm::SmallVector<std::tuple<unsigned, unsigned, llvm::StringRef>> waits;
    auto planIndex = llvm::find(nodes, plan.getOperation()) - nodes.begin();
    for (auto [i, op] : llvm::enumerate(nodes)) {
      auto add = [&](llvm::StringRef event) {
        if (event.empty())
          return;
        for (unsigned writer : writers[event]) {
          prerequisites[i].insert(writer);
          waits.emplace_back(i, writer, event);
        }
      };
      if (op == plan.getOperation()) {
        if (auto wait = plan.getAfterAttr())
          add(wait.getValue());
      } else {
        if (isDynamic(llvm::cast<warp::Family>(op)))
          prerequisites[i].insert(planIndex);
        op->walk([&](warp::WaitEvent wait) { add(wait.getEvent()); });
      }
    }
    llvm::SmallVector<Operation *> ordered;
    llvm::SmallVector<bool> emitted(nodes.size(), false);
    while (ordered.size() < nodes.size()) {
      unsigned i = 0;
      while (i < nodes.size() && (emitted[i] || !prerequisites[i].empty()))
        ++i;
      if (i == nodes.size()) {
        for (auto [consumer, producer, event] : waits) {
          if (!emitted[consumer] && !emitted[producer]) {
            auto name = [&](unsigned id) {
              if (auto family = llvm::dyn_cast<warp::Family>(nodes[id]))
                return family.getFamilyName();
              return plan.getSymName();
            };
            return llvm::createStringError(
                "@%s waited in @%s is produced by @%s in a later or equal phase",
                event.str().c_str(), name(consumer).str().c_str(), name(producer).str().c_str());
          }
        }
        return llvm::createStringError("cyclic route plan ordering");
      }
      emitted[i] = true;
      ordered.push_back(nodes[i]);
      for (auto &needs : prerequisites)
        needs.erase(i);
    }
    return ordered;
  }

  NamedAttribute attr(llvm::StringRef key, Attribute value) { return b.getNamedAttr(key, value); }
  NamedAttribute num(llvm::StringRef key, int64_t value) {
    return attr(key, b.getI64IntegerAttr(value));
  }
  NamedAttribute text(llvm::StringRef key, llvm::StringRef value) {
    return attr(key, b.getStringAttr(value));
  }
  NamedAttribute ref(llvm::StringRef key, llvm::StringRef value) {
    return attr(key, FlatSymbolRefAttr::get(b.getContext(), value));
  }

  tile::Layer layer;
  const TargetSpec &target;
  const DeviceInfo &device;
  const Policy &policy;
  bool trace;
  OpBuilder b;
  Location loc;
};

class WarpToSched : public impl::WarpToSchedBase<WarpToSched> {
public:
  using impl::WarpToSchedBase<WarpToSched>::WarpToSchedBase;

  void runOnOperation() override {
    if (auto error = run()) {
      getOperation().emitError() << "jq-warp-to-sched: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }

private:
  llvm::Error run() {
    auto module = getOperation();
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!target)
      return target.takeError();
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device)
      return device.takeError();
    auto policy = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!policy)
      return policy.takeError();
    for (auto layer : module.getOps<tile::Layer>())
      if (auto error = ScheduleBuilder(layer, *target, *device, *policy, trace).build())
        return error;
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
