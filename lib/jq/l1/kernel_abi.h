#pragma once

#include <cstdint>
#include <cuda.h>

namespace jq {
inline constexpr uint32_t kNoEvent = 0xffffffff;
enum class FailureKind : uint32_t { barrier = 1, event, routeId, validTokens };

struct DebugRecord {
  uint32_t magic, kind, sm, warp, task_kind, task_seq, index, target, observed, pad;
  uint64_t time_ns;
  uint64_t weights, activation;
  uint32_t head, tail, next, end, issued, completed;
};

inline constexpr unsigned timestampCount = 9;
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
  int32_t tokens;
  const void *const *weights = nullptr;
  const int32_t *schedule = nullptr;
  uint8_t *plan = nullptr;
  uint64_t *timestamps = nullptr;
};
} // namespace jq
