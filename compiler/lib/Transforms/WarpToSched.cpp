#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/Derived.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/IR.h"
#include "jq/Support/RuntimeTables.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_WARPTOSCHED
#include "jq/Transforms/Passes.h.inc"

namespace {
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
      if (auto error = c.bindWorkers(config, true)) {
        config.emitOpError() << llvm::toString(std::move(error));
        return signalPassFailure();
      }
      RuntimeTables resolved;
      if (auto err = resolved.resolve(c)) {
        config.emitOpError() << llvm::toString(std::move(err));
        return signalPassFailure();
      }
      auto report = module->getAttrOfType<StringAttr>("jq.compile_report");
      auto json = llvm::json::parse(report ? report.getValue() : StringRef{});
      if (!json || !json->getAsObject()) {
        if (!json)
          llvm::consumeError(json.takeError());
        config.emitOpError("missing compile report");
        return signalPassFailure();
      }
      auto &summary = *json->getAsObject();
      summary["tables"] = *c.document.getObject("runtime")->get("tables");
      summary["predictions"] = std::move(resolved.predictions);
      summary["services"] = std::move(resolved.lookups);
      module->setAttr("jq.compile_report",
                      StringAttr::get(&getContext(), llvm::formatv("{0:2}\n", *json).str()));
      auto validated = Capabilities::read(c.dump());
      if (!validated) {
        config.emitOpError() << llvm::toString(validated.takeError());
        return signalPassFailure();
      }
      module->setAttr("jq.capabilities", StringAttr::get(&getContext(), validated->dump()));
      auto bindings = heddle::execplan::bindLines(config, c, *target);
      if (failed(bindings))
        return signalPassFailure();
      auto [bands, stride, readParts] = *bindings;
      OpBuilder b(&getContext());
      b.setInsertionPointToEnd(&layer.getBody().front());
      auto loc = layer.getLoc();
      auto attr = [&](StringRef k, Attribute v) { return b.getNamedAttr(k, v); };
      auto n = [&](StringRef k, int64_t v) { return attr(k, b.getI64IntegerAttr(v)); };
      auto text = [&](StringRef k, StringRef v) { return attr(k, b.getStringAttr(v)); };
      auto storage = heddle::execplan::deriveStorage(layer, c, *target, bands, trace);
      if (failed(storage))
        return signalPassFailure();
      for (auto [idx, entry] : llvm::enumerate(c.entries)) {
        b.setInsertionPointToEnd(&layer.getBody().front());
        auto name = idx ? "jq_moe_" + std::to_string(idx) : "jq_moe";
        auto kernel = createOp<heddle::execplan::Kernel>(
            b, loc,
            {text("sym_name", name), n("feed_offset", c.feedOffset()), n("record_stride", stride),
             attr("trace", b.getBoolAttr(trace)), n("bands", bands), n("read_parts", readParts),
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
        createOp<heddle::execplan::Events>(b, loc, {attr("ranges", storage->events)});
        createOp<heddle::execplan::Workspace>(
            b, loc, {attr("ranges", storage->workspace), n("bytes", storage->bytes)});
        createOp<heddle::execplan::Smem>(b, loc, {attr("ranges", storage->smem)});
      }
    }
  }
};
} // namespace
} // namespace jq
