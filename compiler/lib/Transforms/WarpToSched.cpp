#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schedule.h"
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

class ScheduleBuilder {
public:
  ScheduleBuilder(tile::Layer layer, const TargetSpec &target, const DeviceInfo &device, bool trace)
      : layer(layer), target(target), device(device), trace(trace), b(layer.getContext()),
        loc(layer.getLoc()) {}

  llvm::Error build() {
    auto dims = layer.getDims();
    int64_t bMax = integer(dims, schema::Bmax), h = integer(dims, schema::H);
    auto pairs = bMax * integer(dims, schema::K);
    auto configs = layer.getOps<warp::Config>();
    if (std::distance(configs.begin(), configs.end()) != int64_t(layer.getBuckets().size()))
      return llvm::createStringError("expected a configuration per bucket");
    bool anySeed = false, anyClaim = false;
    int64_t splits = 1, maxWorkers = 0, minCombine = bMax, maxWarps = 0;
    for (auto config : configs) {
      if (!config.getChoicesAttr().get("batch"))
        return llvm::createStringError("missing budgeted geometry from jq-warp-roles");
      auto cfg = Schedule::read(config.getChoicesAttr());
      anySeed |= cfg.seed;
      anyClaim |= cfg.claims;
      maxWorkers = std::max(maxWorkers, cfg.grid * cfg.groups);
      minCombine = std::min(minCombine, cfg.combineTokens);
      maxWarps = std::max<int64_t>(maxWarps, config.getWarps());
      splits = std::max(splits, cfg.splits);
    }
    for (auto config : configs) {
      auto g = Schedule::read(config.getChoicesAttr());
      Layout events(b), workspace(b);
      // Reserve a uniform region across buckets, even when a replica only
      // synchronizes within its own CTA and needs no IDs counter.
      int64_t unused = 0;
      for (auto event : layer.getOps<tile::Event>()) {
        if (g.replica && llvm::any_of(layer.getOps<tile::Dep>(), [&](auto dep) {
              return dep.getGoal() == tile::Goal::valid_tasks &&
                     dep.getEvent() == event.getSymName();
            })) {
          ++unused;
          continue;
        }
        int64_t n = 1;
        switch (event.getGranularity()) {
        case tile::Granularity::global:
          break;
        case tile::Granularity::expert:
          n = integer(dims, schema::E);
          break;
        case tile::Granularity::token_row:
          n = llvm::divideCeil(bMax, minCombine) * llvm::divideCeil(h, g.m);
          break;
        case tile::Granularity::local:
          continue;
        }
        events.add(event.getSymName(), n);
      }
      int64_t partials = 2 * maxWorkers;
      if (g.cuts)
        events.add(schema::partials, partials + (g.seed ? g.pair * integer(dims, schema::E) : 0));
      else if (anySeed)
        unused += partials;
      if (anySeed)
        unused += (2 - (g.seed ? g.pair : 0)) * integer(dims, schema::E);
      if (anyClaim)
        events.add("claim_counter", 1);
      events.add(schema::cta_done, 1);
      workspace.add(schema::events, (events.bytes() + unused) * 4);
      for (auto buf : layer.getOps<tile::Buffer>()) {
        using Kind = tile::BufferKind;
        switch (buf.getKind()) {
        case Kind::partials:
        case Kind::logits:
        case Kind::slots:
        case Kind::h:
        case Kind::shared_out:
          break;
        default:
          continue;
        }
        int64_t bytes = buf.getDtype().getIntOrFloatBitWidth() / 8;
        for (auto d : buf.getDims())
          if (auto i = dyn_cast<IntegerAttr>(d))
            bytes *= i.getInt();
          else
            bytes *= cast<tile::SymDimAttr>(d).getValue() == tile::SymDim::tokens ? bMax : pairs;
        if (buf.getKind() == Kind::logits)
          bytes *= splits;
        workspace.add(buf.getSymName(), bytes, g.workspaceAlign);
      }
      if (trace)
        workspace.add(schema::trace, (g.recordsPerWarp + 1) * maxWarps * device.numSms * 72,
                      g.workspaceAlign);
      // Queue slices come last so maps and trace offsets are shared by all buckets.
      workspace.add("commands", 32 * g.capacity * g.groups * g.grid, g.workspaceAlign);
      if (trace)
        workspace.add("estimates", 4 * g.capacity * g.groups * g.grid, g.workspaceAlign);
      workspace.add("weight_fills", 8 * g.capacity * g.groups * g.grid, g.workspaceAlign);
      workspace.add("act_fills", 8 * g.capacity * g.actRings() * g.grid, g.workspaceAlign);
      if (g.claims)
        workspace.add("tickets", 4 * g.capacity * g.grid * g.groups, g.workspaceAlign);
      if (workspace.bytes() > INT32_MAX)
        return llvm::createStringError(
            "compile.kernel.widths: workspace exceeds signed byte offsets");
      NamedAttrList regions;
      auto smem = g.shared(dims, g.smemAlign, [&](StringRef name, int64_t offset, int64_t size) {
        regions.append(name, b.getDenseI64ArrayAttr({offset, size}));
      });
      if (smem > std::min(target.smemPerCtaMax, device.smemPerBlockOptin))
        return llvm::createStringError("shared memory %lld exceeds hardware budget",
                                       (long long)smem);
      b.setInsertionPointToEnd(&layer.getBody().front());
      auto kernel = createOp<sched::Kernel>(
          b, loc,
          {text("sym_name", "jq_moe_b" + std::to_string(g.batch)),
           ref("config", config.getSymName()), text("target_name", target.name),
           text("nvcc_arch", target.nvccArch),
           attr("compute_capability", b.getDenseI64ArrayAttr(device.capability)),
           num("grid", g.grid), num("threads", config.getWarps() * 32), num("smem_bytes", smem),
           attr("buckets", b.getDenseI64ArrayAttr({g.batch})),
           attr("static_placement",
                sched::StaticPlacementAttr::get(
                    b.getContext(), *sched::symbolizeStaticPlacement(
                                        g.placement == "explicit" ? "explicit_" : g.placement)))},
          {}, {}, true);
      b.setInsertionPointToEnd(&kernel.getBody().front());
      createOp<sched::Events>(b, loc, {attr("ranges", events.attr())});
      auto space = createOp<sched::Workspace>(b, loc, {attr("ranges", workspace.attr())});
      space->setAttr("bytes", b.getI64IntegerAttr(workspace.bytes()));
      createOp<sched::Smem>(b, loc, {attr("ranges", regions.getDictionary(b.getContext()))});
      auto event = [&](tile::Goal goal) -> int64_t {
        for (auto dep : layer.getOps<tile::Dep>())
          if (dep.getGoal() == goal && dep.getEventAttr())
            return events.attr().getAs<DenseI64ArrayAttr>(dep.getEventAttr().getValue())[0];
        return UINT32_MAX;
      };
      int64_t mask = 0, dot = 0, run = 0, choose = 0;
      for (auto op : config.getOps<warp::Opcode>()) {
        if (op.getAction() == warp::Action::step) {
          run = op.getCode();
          if (auto variants = op.getVariantsAttr())
            for (auto n : variants.asArrayRef())
              mask |= 1LL << (n / 8 - 1);
        } else if (op.getAction() == warp::Action::router)
          dot = op.getCode();
        else if (op.getAction() == warp::Action::select)
          choose = op.getCode();
      }
      if (!mask)
        return llvm::createStringError("missing variants from jq-warp-roles");
      int64_t sharedUnits = 0, routerUnits = 0;
      SmallVector<int64_t> owners, seeds;
      std::vector<SmallVector<int64_t>> records(g.grid);
      struct Unit {
        int64_t owner, charge;
        SmallVector<int64_t> data;
      };
      SmallVector<Unit> units;
      auto add = [&](int64_t owner, int64_t charge) -> SmallVector<int64_t> & {
        units.push_back({owner, charge, {}});
        return units.back().data;
      };
      // Use the largest compiled width for static commands. M5 replaces
      // the GEMV and SELECT proxies with task-specific predictions.
      auto charge = [&](bool down, int64_t pages, bool first) {
        auto i = 5 + 3 * ((1 + int(down)) * g.widths.size() - 1);
        return g.chargesNs[3 + int(down)] + pages * g.chargesNs[i + first] + g.chargesNs[i + 2];
      };
      // Each row starts with the destination WG, then the 14 command fields.
      // A zero-length partner drains a paired activation without storing a row.
      auto programs = llvm::to_vector(config.getOps<warp::StaticProgram>());
      // Never enqueue a SELECT wait in front of any router work.
      auto order = [&](auto program) {
        auto c = layer.lookupSymbol<tile::Contract>(program.getSource());
        if (!c)
          return 1;
        return c.getEpilogue() == tile::Finish::logits ? 0 : 2;
      };
      llvm::stable_sort(programs, [&](auto a, auto b) { return order(a) < order(b); });
      for (auto program : programs) {
        auto source = layer.lookupSymbol(program.getSource());
        if (isa<tile::Select>(source)) {
          for (int64_t t = 0; t < g.batch; t += g.selectTokens) {
            int64_t len = std::min(g.batch - t, g.selectTokens);
            // A negative owner denotes one selection on every CTA.
            add(g.replica ? -1 : (t / g.selectTokens % g.grid) * g.actRings(),
                charge(false, len * g.splits, true))
                .append({0, choose, 0, 0, 0, 0, 0, 0, 0, 0, len, t, event(tile::Goal::router_units),
                         routerUnits, UINT32_MAX});
          }
          continue;
        }
        auto c = cast<tile::Contract>(source);
        if (c.getExperts() == tile::Experts::routed) {
          auto count = g.seedCount(integer(dims, schema::E));
          seeds.assign(count * g.grid, -1);
          SmallVector<int64_t> next(g.grid, 0);
          for (int64_t e = 0; e < integer(dims, schema::E); ++e) {
            auto rank = g.prefixOwners.empty() ? e % g.grid : g.prefixOwners[e] / g.actRings();
            seeds[rank * count + next[rank]++] = e;
          }
          continue;
        }
        int64_t line = std::distance(layer.getBody().front().begin(), c->getIterator());
        bool router = c.getEpilogue() == tile::Finish::logits;
        bool down = c.getEpilogue() == tile::Finish::store_f32;
        int64_t signal =
            down ? UINT32_MAX : event(router ? tile::Goal::router_units : tile::Goal::shared_rows);
        if (router && g.gemv) {
          routerUnits = std::min<int64_t>(c.getRows(), g.grid);
          for (int rank = 0; rank < routerUnits; ++rank) {
            int64_t begin = c.getRows() * rank / routerUnits,
                    end = c.getRows() * (rank + 1) / routerUnits;
            add(rank * g.actRings(), charge(false, (end - begin) * c.getDepth() / g.pageK, true))
                .append(
                    {0, dot, 3, line, 0, 0, 0, 0, 0, 0, end - begin, begin, UINT32_MAX, 0, signal});
          }
          continue;
        }
        int64_t pages = c.getDepth() / g.pageK;
        int64_t span = router ? pages / g.splits : pages;
        int64_t rows = llvm::divideCeil(c.getRows(), g.rows());
        for (int64_t page = 0; page < pages; page += span)
          for (int64_t row = 0; row < rows; row += g.pair)
            for (int64_t first = 0; first < g.batch; first += g.width) {
              auto unit = ((first / g.width) * (pages / span) + page / span) *
                              llvm::divideCeil(rows, g.pair) +
                          row / g.pair;
              auto &data = add(unit % g.grid * g.actRings() + unit / g.grid % g.actRings(),
                               charge(down, span, first == 0));
              for (int64_t partner = 0; partner < g.pair; ++partner) {
                bool live = row + partner < rows;
                int64_t len = live ? std::min(g.width, g.batch - first) : 0;
                data.append({partner, run, 3, line, g.width / 8, page / span, first / g.width,
                             live ? row + partner : row, page, span, len, first,
                             down ? event(tile::Goal::shared_rows) : UINT32_MAX,
                             down ? sharedUnits : 0, live ? signal : UINT32_MAX});
                if (live && !down)
                  ++(router ? routerUnits : sharedUnits);
              }
            }
      }
      SmallVector<Unit *> distributed;
      int64_t total = 0;
      for (auto &u : units)
        if (u.owner >= 0) {
          distributed.push_back(&u);
          total += u.charge;
        }
      if (g.placement == "explicit" && distributed.size() != g.owners.size())
        return llvm::createStringError(
            "buckets.%lld.compile.static.explicit: expected %zu distributed owners",
            (long long)g.batch, distributed.size());
      if (g.placement == "lpt")
        llvm::stable_sort(distributed, [](auto a, auto b) { return a->charge > b->charge; });
      SmallVector<int64_t> loads(g.grid * g.actRings(), 0);
      int64_t packed = 0;
      for (auto [i, u] : llvm::enumerate(distributed)) {
        if (g.placement == "explicit")
          u->owner = g.owners[i];
        else if (g.placement == "packed") {
          u->owner = packed;
          if (loads[packed] + u->charge >= llvm::divideCeil(total, g.workers) &&
              packed + 1 < g.workers)
            ++packed;
        } else if (g.placement == "lpt") {
          u->owner = std::min_element(loads.begin(), loads.begin() + g.workers) - loads.begin();
        } else if (g.workers != int64_t(loads.size()))
          u->owner = i % g.workers;
        loads[u->owner] += u->charge;
      }
      SmallVector<int64_t> assigned;
      for (auto &u : units) {
        bool replica = u.owner < 0;
        auto owner = replica ? 0 : u.owner / g.actRings();
        if (!replica)
          assigned.push_back(u.owner);
        if (u.data[1] == choose)
          owners.push_back(owner);
        for (int64_t rank = owner; rank < (replica ? g.grid : owner + 1); ++rank) {
          if (replica)
            loads[rank * g.actRings()] += u.charge;
          auto &r = records[rank];
          auto begin = r.size();
          r.append(u.data);
          if (!replica)
            for (size_t j = begin; j < r.size(); j += 15)
              r[j] += u.owner % g.actRings() * g.pair;
        }
      }
      SmallVector<int64_t> commands, offsets{0};
      for (auto &r : records) {
        commands.append(r);
        offsets.push_back(commands.size() / 15);
      }
      auto table = createOp<sched::Table>(b, loc,
                                          {attr("offsets", b.getDenseI64ArrayAttr(offsets)),
                                           attr("commands", b.getDenseI64ArrayAttr(commands))});
      table->setAttr("assigned", b.getDenseI64ArrayAttr(assigned));
      table->setAttr("work", b.getDenseI64ArrayAttr(loads));
      if (!seeds.empty())
        table.setPrefixTableAttr(b.getDenseI64ArrayAttr(seeds));
      createOp<sched::Planning>(b, loc,
                                {num("variants", mask), num("router_units", routerUnits),
                                 num("shared_units", sharedUnits),
                                 attr("select_owners", b.getDenseI64ArrayAttr(owners))});
    }
    return llvm::Error::success();
  }

private:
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
    for (auto layer : module.getOps<tile::Layer>())
      if (auto error = ScheduleBuilder(layer, *target, *device, trace).build())
        return error;
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
