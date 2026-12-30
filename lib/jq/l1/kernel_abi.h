#pragma once
#include <cstdint>
namespace jq {
struct KernelArgs {
  const void *x;
  const int32_t *ids;
  const float *weights;
  const void *first, *second;
  void *y;
  uint8_t **windows;
  int tokens;
};
} // namespace jq
