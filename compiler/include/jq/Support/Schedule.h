#pragma once

#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "llvm/Support/MathExtras.h"

namespace jq {
// This is the resource contract between selection and scheduling. Coordinates
// count elements. All region sizes and offsets count bytes.
struct Schedule {
  enum RuntimeIndex {
    CtaSnap,
    ClusterSnap,
    GlobalSnap,
    PushLimit,
    Temporal,
    Fit,
    CountDesc,
    Cache,
    PhiUp = Cache + 10,
    PhiDown,
    Lookahead,
    Merged,
    CostRule,
    Channels,
    CutCosts,
    UpCommand = CutCosts + 3,
    DownCommand,
    UpPrices,
    DownPrices = UpPrices + 3 * 32,
    StaticLoad = DownPrices + 3 * 32
  };
  int64_t runtimeBytes() const { return (StaticLoad + grid * actRings()) * sizeof(uint32_t); }
  int64_t batch, groups, grid, cluster, m, states, width, pair, pageK, depth, actDepth, inflight,
      capacity;
  int64_t splits, selectTokens, combineTokens, panel, elementBytes;
  bool gemv, replica, pdl, cuts;
  bool temporal, seed, residentUp, residentDown;
  int64_t actWarps;
  int64_t prefix;
  int64_t snapCta, snapCluster, snapGlobal, pushMax;

  bool fit, receive, countDesc;
  std::vector<int64_t> widths;
  int64_t producerRegs, computeRegs, threads;
  bool realloc;
  int64_t smemAlign, workspaceAlign, recordsPerWarp, timeoutMs;
  bool costRule, merged, claims;
  int64_t phiUp, phiDown, lookahead;
  std::vector<int64_t> cache;
  int64_t channels;
  std::vector<int64_t> prices, loads;
  std::string placement;
  int64_t workers;
  std::vector<int64_t> owners, prefixOwners;
  std::vector<int64_t> chargesNs, readyNs;
  int64_t seedCount(int64_t experts) const {
    if (prefixOwners.empty())
      return llvm::divideCeil(experts, grid);
    std::vector<int64_t> counts(grid);
    for (auto w : prefixOwners)
      ++counts[w / actRings()];
    return *std::max_element(counts.begin(), counts.end());
  }
  tile::OptionAttr option(tile::Contract c) const;
  int64_t rows() const { return m * states; }
  int64_t weightBytes() const { return rows() * pageK * elementBytes; }
  int64_t actBytes() const { return width * pageK * elementBytes; }
  int64_t actRings() const { return groups / pair; }
  template <class Add> int64_t shared(mlir::DictionaryAttr dims, int64_t alignment, Add add) const {
    int64_t bytes = 0;
    auto take = [&](llvm::StringRef key, int64_t n, int64_t align = 16) {
      bytes = llvm::alignTo(bytes, align);
      add(key, bytes, n);
      bytes += n;
    };
    int64_t experts = integer(dims, schema::E), k = integer(dims, schema::K);
    take("weight_slots", groups * depth * weightBytes(), alignment);
    take("act_slots", actRings() * actDepth * actBytes(), alignment);
    auto resident = [&](llvm::StringRef key, int64_t kdim) {
      take(key, actRings() * (width * kdim * elementBytes + 16), alignment);
    };
    if (residentUp)
      resident("resident_up", integer(dims, schema::H));
    if (residentDown)
      resident("resident_down", integer(dims, schema::I));
    if (seed) {
      int64_t slots = pair * prefix * seedCount(experts);
      take("seeds", slots * weightBytes(), alignment);
      take("seed_bars", slots * 16);
      take("ends", 4 * (experts + 1));
    }
    take(schema::barriers, 16 * (groups * depth + actRings() * actDepth));
    take("tails", 4 * (groups * 2 + actRings() + 2));
    take(schema::plan_counts, 4 * (4 * experts + 6));
    take(schema::plan_offsets, 4 * (experts + 1));
    take(schema::plan_pairs, llvm::alignTo(4 * batch * k, 16));
    take("runtime", runtimeBytes());
    take("resume", 8 * (groups + actRings()));
    if (claims)
      take("pool", 4 * (3 + 2 * experts + 3 * groups));
    take("cost_prefix", 4 * (experts + 1));
    take("prediction", 4 * (4 + 4 * grid * actRings()));
    take("positions", 4 * (1 + grid * actRings()));
    take("reduction", 4 * 8);
    take("targets", 4 * llvm::divideCeil(batch, combineTokens));
    if (cuts) {
      if (receive) {
        take("partial_slots", groups * rows() * width * 4);
        take("signals", (2 * groups + (seed ? pair * experts : 0)) * 3 * 8);
      }
      take("boundaries", 8 * (grid * (groups / pair) + 1));
    }
    if (replica) {
      take("replica_ids", 4 * batch * k);
      take("replica_weights", 4 * batch * k);
    }
    return llvm::alignTo(bytes, 16);
  }
  mlir::DictionaryAttr attr(mlir::Builder &b) const;
  static Schedule read(mlir::DictionaryAttr d);
};
} // namespace jq
