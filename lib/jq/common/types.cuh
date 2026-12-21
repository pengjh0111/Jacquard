#pragma once

#include <cstdint>
#include <cutlass/bfloat16.h>
#include <cutlass/half.h>

namespace jq {
inline constexpr int warpSize = 32;
inline constexpr int warpsPerGroup = 4;
inline constexpr int threadsPerGroup = warpSize * warpsPerGroup;
inline constexpr uint32_t fullWarpMask = 0xffffffff;
} // namespace jq
#ifdef JQ_KERNEL_TIMING
#include "jq/common/timing.cuh"
#endif
