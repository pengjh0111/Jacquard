#pragma once

#include <cstdint>
#include <cutlass/bfloat16.h>
#include <cutlass/half.h>
#include <cutlass/numeric_types.h>

namespace jq {
inline constexpr int warpSize = 32;
inline constexpr int warpsPerGroup = 4;
inline constexpr int threadsPerGroup = warpSize * warpsPerGroup;
inline constexpr uint32_t fullWarpMask = 0xffffffff;
} // namespace jq
