#pragma once
#include "jq/l0/caps.cuh"

#include <cutlass/arch/reg_reconfig.h>

namespace jq::l0 {
#ifdef JQ_CAP_SETMAXNREG
template <int Registers> __device__ __forceinline__ void regs_inc() {
  cutlass::arch::warpgroup_reg_alloc<Registers>();
}

template <int Registers> __device__ __forceinline__ void regs_dec() {
  cutlass::arch::warpgroup_reg_dealloc<Registers>();
}
#endif
} // namespace jq::l0
