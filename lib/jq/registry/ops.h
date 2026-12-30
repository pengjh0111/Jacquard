#pragma once
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/route/combine_rows.cuh"
#include "jq/l2/route/rows_by_expert.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include "jq/l2/xform/epi_weighted_slot.cuh"

namespace jq::reg {
struct Leaf {
  std::string_view action, input, output, from, to, header, cpp;
  int regs, split;
  std::string_view copy = {};
  bool shared = false;
};
using T = cutlass::bfloat16_t;
using Load = l2::mem::GatherRows<T, 64, 64>;
using Multiply = l2::mma::MmaStep<T, 64, 1, 64>;
using MapStore = l2::xform::EpiSwiGLUStore<T, 64, 64, void>;
using Slot = l2::xform::EpiWeightedSlot<64, 1, 64>;
inline constexpr Leaf ops[] = {
    {"count", "i32", "i32", "self", "self", "jq/l2/route/rows_by_expert.cuh",
     "jq::l2::route::RowsByExpert", 32, 1},
    {"copy", "bf16", "bf16", "self", "smem", Load::kTraits.header, Load::kTraits.cpp, 72, 1,
     Load::kTraits.fill},
    {"mma", "bf16", "f32", "smem", "acc", Multiply::kTraits.header, Multiply::kTraits.cpp, 128, 1},
    {"finish", "f32", "bf16", "acc", "self", MapStore::kTraits.header, MapStore::kTraits.cpp, 128,
     2},
    {"finish", "f32", "f32", "acc", "self", Slot::kTraits.header, Slot::kTraits.cpp, 128, 1},
    {"combine", "f32", "bf16", "self", "self", "jq/l2/route/combine_rows.cuh",
     "jq::l2::route::CombineRows", 48, 1}};
} // namespace jq::reg
