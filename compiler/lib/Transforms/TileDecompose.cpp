#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/Derived.h"
#include "jq/Transforms/Passes.h"
#include "llvm/Support/Process.h"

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
    using namespace tile;
    auto module = getOperation();
    auto t = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!t)
      return t.takeError();
    auto p = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!p)
      return p.takeError();
    auto d = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!d)
      return d.takeError();
    auto regs = RegisterBudget::get(*t, *p);
    if (!regs)
      return regs.takeError();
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
            SmallVector<Attribute> modes{PrefixAttr::get(ctx, Prefix::none)};
            if (t->has({"copy.bulk_prefetch_l2"}) && t->has({"copy.cache_hint"}))
              modes.push_back(PrefixAttr::get(ctx, Prefix::l2));
            int64_t lower = std::max<int64_t>(1, p->prefixPages) * t->mma.m * p->tile.bkBytes;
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
            auto width = regs->width(*t, *p, states);
            if (!t->mma.n.contains(width)) {
              skip("accumulator register budget");
              continue;
            }
            auto tile = t->mma.m * states;
            if (c.getEpilogue() == Finish::swiglu && c.getRows() % tile) {
              skip("SwiGLU requires complete row tiles");
              continue;
            }
            if (group > 1 && (p->warps.computeWgs != group ||
                              (routed && llvm::divideCeil(c.getRows(), tile) % group))) {
              skip("requires a pair of adjacent rows on two compute groups");
              continue;
            }
            if (tile * p->tile.bkBytes > std::min(d->smemPerBlockOptin, t->smemPerCtaMax)) {
              skip("one panel exceeds shared memory");
              continue;
            }
            add(router   ? Form::mma_splitk
                : routed ? Form::line
                         : Form::static_,
                states, width, group);
            if (routed && group == 1)
              menu.push_back(
                  OptionAttr::get(&getContext(), Form::line, states, width, group, Cut::page));
          }
        if (menu.empty())
          return llvm::createStringError("no legal decomposition for @%s",
                                         c.getSymName().str().c_str());
        c.setMenuAttr(ArrayAttr::get(&getContext(), menu));
      }
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
