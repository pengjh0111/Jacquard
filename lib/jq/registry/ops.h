#pragma once

#include "jq/l1/commands.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l1/ring.cuh"
#include "jq/l2/ctrl/plan_lines.cuh"
#include "jq/l2/ctrl/plan_moe.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_load_tile.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include "jq/l2/mma/mma_chain_ss.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/route/combine_rows.cuh"
#include "jq/l2/route/router_rows.cuh"
#include "jq/l2/route/topk_select.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include "jq/l2/xform/epi_weighted_slot.cuh"
#include <array>

namespace jq::reg {
template <class... Operations> struct OpList {
  static constexpr std::array<OpTraits, sizeof...(Operations)> traits{Operations::kTraits...};
};

using Operations =
    OpList<l2::mma::MmaStep<cutlass::bfloat16_t, 64, 1, 8>,
           l2::mem::TmaPage<cutlass::bfloat16_t, 64, 64>,
           l2::mem::TmaLoadTile<cutlass::bfloat16_t, 128, 64>,
           l2::mem::GatherRows<cutlass::bfloat16_t, 8, 64>,
           l2::mma::MmaChainSS<cutlass::bfloat16_t, 64, 8>,
           l2::xform::EpiSwiGLUStore<cutlass::bfloat16_t, 64, 8>, l2::xform::EpiStoreF32<64, 8>,
           l2::route::RouterRows<cutlass::bfloat16_t>, l2::route::TopkSelect<16, 32>,
           l2::xform::EpiWeightedSlot<64, 1, 8>, l2::route::CombineUnit<cutlass::bfloat16_t>,
           l2::route::CombineRows<cutlass::bfloat16_t>, l2::ctrl::PlanMoE, l2::ctrl::PlanLines,
           l1::WgRing<2>, l1::CommandQueue, l1::FillQueue, l1::Counters>;
} // namespace jq::reg
