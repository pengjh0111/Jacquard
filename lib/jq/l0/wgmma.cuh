#pragma once

#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include <cute/arch/mma_sm90.hpp>
#include <utility>

namespace jq::l0 {
__device__ __forceinline__ void wgmma_fence() { cute::warpgroup_arrive(); }

__device__ __forceinline__ void wgmma_commit() { cute::warpgroup_commit_batch(); }

template <int Groups> __device__ __forceinline__ void wgmma_wait() {
  cute::warpgroup_wait<Groups>();
}

__device__ __forceinline__ cute::GmmaDescriptor desc_sw128_kmajor(const void *ptr) {
  cute::GmmaDescriptor descriptor;
  descriptor.bitfield.start_address_ = static_cast<uint32_t>(__cvta_generic_to_shared(ptr)) >> 4;
  descriptor.bitfield.leading_byte_offset_ = 1;
  descriptor.bitfield.stride_byte_offset_ = 1024 >> 4;
  descriptor.bitfield.layout_type_ = 1;
  return descriptor;
}

template <typename T, int N, size_t... I>
__device__ __forceinline__ void wgmma_ss(uint64_t a, uint64_t b, float (&acc)[N / 2],
                                         bool accumulate, std::index_sequence<I...>) {
  using namespace cute::SM90::GMMA;
  using Inst = decltype(ss_op_selector<T, T, float,
                                       cute::Shape<cute::Int<64>, cute::Int<N>, cute::Int<16>>>());
  Inst::fma(a, b, acc[I]..., accumulate ? ScaleOut::One : ScaleOut::Zero);
}

template <typename T, int N>
__device__ __forceinline__ void wgmma_ss(cute::GmmaDescriptor a, cute::GmmaDescriptor b,
                                         float (&acc)[N / 2], bool accumulate) {
  wgmma_ss<T, N>(a.desc_, b.desc_, acc, accumulate, std::make_index_sequence<N / 2>{});
}

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <typename T, int N>
__device__ __forceinline__ void wgmma_rs(uint4 a, cute::GmmaDescriptor b, float (&acc)[N / 2],
                                         bool accumulate) {
  using namespace cute::SM90::GMMA;
  using Inst = decltype(rs_op_selector<T, T, float,
                                       cute::Shape<cute::Int<64>, cute::Int<N>, cute::Int<16>>>());
  [&]<size_t... I>(std::index_sequence<I...>) {
    Inst::fma(a.x, a.y, a.z, a.w, b.desc_, acc[I]..., accumulate ? ScaleOut::One : ScaleOut::Zero);
  }(std::make_index_sequence<N / 2>{});
}
#endif
} // namespace jq::l0
