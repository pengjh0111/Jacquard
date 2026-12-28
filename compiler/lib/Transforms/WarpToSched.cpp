#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/Derived.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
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

struct WarpToSched : impl::WarpToSchedBase<WarpToSched> {
  using Base::Base;
  void runOnOperation() override {
    auto module = getOperation();
    auto cfg = Capabilities::from(module);
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!cfg || !target) {
      if (!cfg)
        module.emitError() << llvm::toString(cfg.takeError());
      if (!target)
        module.emitError() << llvm::toString(target.takeError());
      return signalPassFailure();
    }
    auto &c = *cfg;
    for (auto layer : module.getOps<heddle::tileview::Layer>()) {
      auto configs = layer.getOps<heddle::warp::Config>();
      if (!llvm::hasSingleElement(configs)) {
        layer.emitError("jq-warp-to-sched requires one worker config");
        return signalPassFailure();
      }
      auto config = *configs.begin();
      if (config.getBody().front().getOps<heddle::warp::Opcode>().empty()) {
        config.emitError("missing jq-warp-workers dispatch table");
        return signalPassFailure();
      }
      // Opcode IDs are stable under renaming and declaration reordering.
      // Bind the requested providers, then validate every reachable mode.
      using namespace heddle::warp;
      auto &feeds = *c.document.getObject("runtime")->getObject("tables")->getArray("feed");
      auto &tiles = *c.document.getObject("compile")->getArray("variants");
      SmallVector<bool> bound(feeds.size(), false);
      for (auto code : config.getBody().front().getOps<Opcode>()) {
        auto work = config.lookupSymbol<WorkType>(code.getWorktype());
        if (work.getKind() != WorkKind::chain)
          continue;
        auto i = code.getCode();
        auto params = work.getParams();
        if (i >= feeds.size() || bound[i] ||
            tiles[i].getAsObject()->getString("family") !=
                stringifyChainShape(params.getAs<ChainShapeAttr>("shape").getValue()) ||
            tiles[i].getAsObject()->getInteger("N") != integer(params, "N") ||
            tiles[i].getAsObject()->getInteger("S") != integer(params, "S")) {
          code.emitOpError("duplicate or inconsistent chain binding at index ") << i;
          return signalPassFailure();
        }
        bound[i] = true;
        feeds[i] = stringifySupply(params.getAs<SupplyAttr>("supply").getValue()).str();
      }
      if (!llvm::all_of(bound, [](bool v) { return v; })) {
        config.emitOpError("unbound chain supply");
        return signalPassFailure();
      }
      auto validated = Capabilities::read(c.dump());
      if (!validated) {
        config.emitOpError() << llvm::toString(validated.takeError());
        return signalPassFailure();
      }
      module->setAttr("jq.capabilities", StringAttr::get(&getContext(), validated->dump()));
      int64_t bands = -1, stride = -1, readParts = 0;
      for (auto line : config.getBody().front().getOps<heddle::warp::LeaseLine>()) {
        if (line.getIsStatic())
          continue;
        if (!line.getRecordStride() || *line.getRecordStride() != uint64_t(c.recordStride)) {
          line.emitOpError("invalid grouped record stride");
          return signalPassFailure();
        }
        stride = *line.getRecordStride();
        if (line.getProjection() == heddle::warp::Projection::w2 && line.getBands())
          bands = *line.getBands();
        if (auto ranges = line.getReadRanges())
          readParts = ranges->size() / 2;
      }
      if (bands != (c.sliced ? 2 * integer(layer.getDims(), schema::I) / target->mma.m : 0)) {
        config.emitOpError("missing or inconsistent routed band count");
        return signalPassFailure();
      }
      OpBuilder b(&getContext());
      b.setInsertionPointToEnd(&layer.getBody().front());
      auto loc = layer.getLoc();
      auto attr = [&](StringRef k, Attribute v) { return b.getNamedAttr(k, v); };
      auto n = [&](StringRef k, int64_t v) { return attr(k, b.getI64IntegerAttr(v)); };
      auto text = [&](StringRef k, StringRef v) { return attr(k, b.getStringAttr(v)); };
      for (auto [idx, entry] : llvm::enumerate(c.entries)) {
        b.setInsertionPointToEnd(&layer.getBody().front());
        auto name = idx ? "jq_moe_" + std::to_string(idx) : "jq_moe";
        auto kernel = createOp<heddle::execplan::Kernel>(
            b, loc,
            {text("sym_name", name), n("feed_offset", c.feedOffset()), n("record_stride", stride),
             n("bands", bands), n("read_parts", readParts),
             attr("config", FlatSymbolRefAttr::get(config.getSymNameAttr())),
             n("grid", c.workers + c.controllers), n("threads", c.threads), n("smem_bytes", c.smem),
             attr("interval", b.getDenseI64ArrayAttr({entry.first, entry.last})),
             attr("dispatch", heddle::execplan::DispatchAttr::get(
                                  &getContext(), c.direct ? heddle::execplan::Dispatch::direct
                                                          : heddle::execplan::Dispatch::queue)),
             attr("static_placement",
                  heddle::execplan::StaticPlacementAttr::get(
                      &getContext(), heddle::execplan::StaticPlacement::round_robin)),
             text("target_name", target->name), text("nvcc_arch", target->nvccArch),
             attr("compute_capability", b.getDenseI64ArrayAttr(target->capability))},
            {}, {}, true);
        b.setInsertionPointToEnd(&kernel.getBody().front());
        auto dim = [&](StringRef k) {
          auto v = layer.getDims().getAs<IntegerAttr>(k);
          return v ? v.getInt() : 0;
        };
        auto h = dim(schema::H), i = dim(schema::I), e = dim(schema::E), k = dim(schema::K),
             batch = c.maxTokens, pairs = k * batch;
        auto rows = (2 * i + h) / target->mma.m;
        if (h > UINT16_MAX || i > UINT16_MAX || e > UINT16_MAX || k > 32 || batch > UINT16_MAX ||
            pairs * rows * c.maxParts > INT32_MAX || pairs > UINT16_MAX * 8LL ||
            stride * e > INT32_MAX) {
          layer.emitError("dimensions exceed worker descriptor or lease index range");
          return signalPassFailure();
        }
        Layout events(b), workspace(b), smem(b);
        events.add("counts", e);
        events.add("logits_done", 1);
        events.add("select_done", 1);
        events.add("global_done", 1);
        events.add("workers_ready", 1);
        if (c.controllers) {
          events.add("mail", 4 * c.workers);
          workspace.add("inboxes", 16 * c.workers * c.inbox, 16);
          workspace.add("credits", 16 * c.workers * (c.inbox + c.active + 2), 16);
        }
        events.add("pack_done", e);
        events.add("h", (pairs + (dim(schema::Is) ? batch : 0)) *
                            std::max<int64_t>(1, (bands + 31) / 32));
        events.add("cut", pairs * rows);
        events.add("combine", batch * h / target->mma.m);
        events.add("departure", 1);
        auto leaseCount = pairs * rows * c.maxParts +
                          (dim(schema::Is) ? batch * (2 * dim(schema::Is) + h) / 64 : 0);
        workspace.add("generation", 8);
        workspace.add("leases", 8 * leaseCount, 8);
        workspace.add("progress", 64 * c.workers, 64);
        workspace.add("pairs", 4 * stride * e, 16);
        workspace.add("targets", 4 * batch);
        if (layer.getMode() == heddle::dynamic_graph::Mode::internal)
          workspace.add("logits", 4 * batch * e * c.splits, 16);
        workspace.add("packed", 2 * pairs * h, 128);
        workspace.add("hidden", 2 * pairs * i + heddle::tileview::routedHiddenOffsetBytes(layer),
                      128);
        if (dim(schema::Is)) {
          workspace.add("shared_h", 2 * batch * dim(schema::Is), 128);
          workspace.add("shared_out", 2 * batch * h, 128);
        }
        workspace.add("slots", 2 * pairs * h, 16);
        workspace.add("partials", 4 * pairs * (2 * i + h) * c.maxParts, 128);
        workspace.add(schema::events, 8 * events.bytes(), 16);
        if (trace)
          workspace.add(
              schema::trace,
              64 * (1 + c.traceRecords) * (c.workers + c.controllers) * (c.threads / warpSize), 64);
        smem.add("metadata",
                 c.smem - c.slots * c.slotBytes - c.actSlots * c.actBytes - c.residentBytes);
        smem.add("pages", c.slots * c.slotBytes);
        smem.add("activation", c.actSlots * c.actBytes + c.residentBytes);
        createOp<heddle::execplan::Events>(b, loc, {attr("ranges", events.attr())});
        createOp<heddle::execplan::Workspace>(
            b, loc, {attr("ranges", workspace.attr()), n("bytes", workspace.bytes())});
        createOp<heddle::execplan::Smem>(b, loc, {attr("ranges", smem.attr())});
      }
    }
  }
};
} // namespace
} // namespace jq
