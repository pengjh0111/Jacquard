#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/Derived.h"
#include "jq/Transforms/Passes.h"
#include "llvm/Support/Process.h"
#include <bit>

using namespace mlir;
namespace jq {
#define GEN_PASS_DEF_TILEDECOMPOSE
#include "jq/Transforms/Passes.h.inc"

namespace {
class TileDecompose : public impl::TileDecomposeBase<TileDecompose> {
  void runOnOperation() override {
    if (auto error = run()) {
      getOperation().emitError("jq-tile-decompose: ") << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }
  llvm::Error run() {
    using namespace heddle::tileview;
    auto module = getOperation();
    auto t = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!t)
      return t.takeError();
    auto d = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!d)
      return d.takeError();
    bool debug = llvm::sys::Process::GetEnv("JQ_DEBUG") == std::string("1");
    for (auto layer : module.getOps<Layer>()) {
      for (auto c : layer.getOps<Contract>()) {
        SmallVector<Attribute> menu;
        bool router = c.getEpilogue() == Finish::logits;
        bool routed = c.getExperts() == Experts::routed;
        auto add = [&](Form form, int states, int64_t width, int group) {
          menu.push_back(OptionAttr::get(&getContext(), form, states, width, group, Cut::row_tile));
        };
        if (routed) {
          auto *ctx = &getContext();
          c.setOrdersAttr(ArrayAttr::get(
              ctx, {OrderAttr::get(ctx, Order::spatial), OrderAttr::get(ctx, Order::temporal)}));
          if (c.getEpilogue() == Finish::swiglu) {
            SmallVector<Attribute> strategies;
            auto strategy = [&](StringRef name) {
              strategies.push_back(StringAttr::get(ctx, name));
            };
            if (t->has({"copy.cp_async"})) {
              strategy("stream");
              if (c.getRows() % (2 * t->mma.m) == 0)
                strategy("outer");
              if (t->mma.n.min * c.getDepth() * 2 <=
                  std::min(t->smemPerCtaMax, d->smemPerBlockOptin))
                strategy("resident");
            }
            if (t->has({"copy.tma"}))
              strategy("packed");
            c->setAttr("strategies", ArrayAttr::get(ctx, strategies));
            SmallVector<Attribute> modes{PrefixAttr::get(ctx, Prefix::none)};
            if (t->has({"copy.bulk_prefetch_l2"}) && t->has({"copy.cache_hint"}))
              modes.push_back(PrefixAttr::get(ctx, Prefix::l2));
            int64_t lower = t->mma.m * panelBytes;
            if (t->has({"copy.tma"}) && lower <= std::min(t->smemPerCtaMax, d->smemPerBlockOptin))
              modes.push_back(PrefixAttr::get(ctx, Prefix::ring));
            else if (debug)
              llvm::errs() << "jq-tile-decompose: excluded ring prefix: requires TMA and " << lower
                           << " shared bytes\n";
            c.setPrefixesAttr(ArrayAttr::get(ctx, modes));
          }
          SmallVector<Attribute> channels;
          auto addScope = [&](Transfer scope) {
            channels.push_back(TransferAttr::get(&getContext(), scope));
          };
          addScope(Transfer::cta);
          if (t->has({"cluster.max_portable"}) && t->has({"cluster.dsmem"}) &&
              t->has({"copy.st_async"}) && t->has({"sync.remote_arrive"}))
            addScope(Transfer::cluster);
          else if (debug)
            llvm::errs() << "jq-tile-decompose: @" << c.getSymName()
                         << " excluded cluster channel: cluster, DSMEM, remote_arrive or st_async "
                            "unavailable or unverified\n";
          addScope(Transfer::global);
          c.setChannelsAttr(ArrayAttr::get(&getContext(), channels));
        }
        if (router)
          add(Form::rows_gemv, 1, 1, 1);
        for (int states : {1, 2})
          for (int group : {1, 2}) {
            auto skip = [&](StringRef reason) {
              if (debug)
                llvm::errs() << "jq-tile-decompose: @" << c.getSymName() << " S=" << states
                             << " group=" << group << " excluded: " << reason << "\n";
            };
            if (!t->has({"copy.tma"}) || !t->has({"copy.cp_async"})) {
              skip("TMA or cp.async unavailable or unverified");
              continue;
            }
            auto width = std::bit_floor(uint64_t(std::min(
                t->mma.n.max, (t->regs.maxPerThread - 1) * threadsPerGroup / (states * t->mma.m))));
            if (!t->mma.n.contains(width)) {
              skip("accumulator register budget");
              continue;
            }
            auto tile = t->mma.m * states;
            if (c.getEpilogue() == Finish::swiglu && c.getRows() % tile) {
              skip("SwiGLU requires complete row tiles");
              continue;
            }
            if (group > 1 && routed && llvm::divideCeil(c.getRows(), tile) % group) {
              skip("requires a pair of adjacent rows on two compute groups");
              continue;
            }
            if (tile * panelBytes > std::min(d->smemPerBlockOptin, t->smemPerCtaMax)) {
              skip("one panel exceeds shared memory");
              continue;
            }
            for (int64_t n = width; n >= t->mma.n.min; n /= 2) {
              add(router   ? Form::mma_splitk
                  : routed ? Form::line
                           : Form::static_,
                  states, n, group);
              if (routed)
                menu.push_back(
                    OptionAttr::get(&getContext(), Form::line, states, n, group, Cut::page));
            }
          }
        if (routed && t->has({"copy.tma"}) && t->has({"copy.cp_async"})) {
          for (int64_t n = 128; n <= 256; n += t->mma.m)
            if (t->mma.n.contains(n) && !(c.getRows() % n) && n / 2 < t->regs.maxPerThread) {
              add(Form::token_m, 1, n, 1);
              menu.push_back(OptionAttr::get(&getContext(), Form::token_m, 1, n, 1, Cut::page));
            }
        }
        if (menu.empty())
          return llvm::createStringError("no legal decomposition for @%s",
                                         c.getSymName().str().c_str());
        c.setMenuAttr(ArrayAttr::get(&getContext(), menu));
      }
      // A producer band is one or more complete interleaved MMA rows.
      // The device scales this base quantum by the selected variant span.
      for (auto dep : layer.getOps<Dep>())
        if (dep.getGoal() == Goal::expert_rows) {
          auto up = layer.lookupSymbol<Contract>(dep.getSource());
          auto down = layer.lookupSymbol<Contract>(dep.getSink());
          if (!up || !down || up.getRecords() != down.getRecords() ||
              up.getDest() != dep.getBuffer() || down.getActs() != dep.getBuffer() ||
              up.getOutputView().getVersion() != down.getInputView().getVersion() ||
              up.getRows() != 2 * down.getDepth() ||
              down.getInputView().getMap() != RowMap::grouped)
            return llvm::createStringError("tileview.dep: mismatched hidden coverage or records");
          dep.setBandChannelsAttr(
              IntegerAttr::get(IntegerType::get(&getContext(), 64), t->mma.m / 2));
        }
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
