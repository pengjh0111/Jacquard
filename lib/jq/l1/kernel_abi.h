#pragma once

#include <cstdint>
#include <cuda.h>

namespace jq {
inline constexpr uint32_t kNoEvent = 0xffffffff;
inline constexpr uint16_t kEnd = 1;

struct alignas(16) TaskDesc {
  uint16_t kind, flags;
  uint32_t wait_event, wait_target, notify_event;
  int32_t a[12];
};
static_assert(sizeof(TaskDesc) == 64);

enum class FailureKind : uint32_t { barrier = 1, event, routeId, validTokens };

struct DebugRecord {
  uint32_t magic, kind, sm, warp, task_kind, task_seq, index, target, observed, pad;
  uint64_t time_ns;
};

struct KernelParams {
  const void *x;
  void *out;
  int32_t *topk_ids;
  float *topk_weights;
  const int32_t *valid_tokens;
  uint8_t *workspace;
  const CUtensorMap *tmaps;
  DebugRecord *debug;
  int32_t layer;
  int32_t bucket;
  const void *const *weights = nullptr;
};
} // namespace jq
