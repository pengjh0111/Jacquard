#pragma once
#include "jq/l1/counters.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include "jq/l2/mem/tma_rows.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/route/combine_unit.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include "jq/l2/xform/epi_weighted_slot.cuh"
#include <array>

namespace jq::reg {
template <class... Operations> struct OpList {
  static constexpr std::array<OpTraits, sizeof...(Operations)> traits{Operations::kTraits...};
};

using Operations = OpList<
    l2::mma::MmaStep<cutlass::bfloat16_t, 64, 1, 8>, l2::mem::TmaPage<cutlass::bfloat16_t, 64, 64>,
    l2::mem::GatherRows<cutlass::bfloat16_t, 8, 64>, l2::mem::TmaRows<cutlass::bfloat16_t, 8, 64>,
    l2::xform::EpiSwiGLUStore<cutlass::bfloat16_t, 64, 8>, l2::xform::EpiStoreF32<64, 8>,
    l2::xform::EpiWeightedSlot<64, 1, 8>, l2::route::CombineUnit<cutlass::bfloat16_t>,
    l1::Counters>;
} // namespace jq::reg
