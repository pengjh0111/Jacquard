#pragma once
#include "jq/l0/time.cuh"
#include "jq/l1/ready.cuh"

#ifdef JQ_KERNEL_TRACE
namespace jq {
struct TraceRecord {
  uint64_t begin, end;
  uint32_t lease, cycles, dispatch, pageWait, firstWait, event, idle;
  uint16_t sm, warp, kind;
  uint8_t variant, phase;
  uint16_t expert, block, row, page, pages, executors;
};
static_assert(sizeof(TraceRecord) == 64);

struct TraceWriter {
  TraceRecord *shard;
  unsigned capacity;
  uint32_t pageWait = 0, firstWait = 0, event = 0, idle = 0, dispatch = 0;
  uint64_t begin = 0, cycle = 0;
  uint8_t phase = 0, delegated = 0;

  __device__ void start() {
    begin = l0::globaltimer_ns();
    cycle = clock64();
    pageWait = firstWait = dispatch = 0;
    phase = delegated = 0;
  }
  __device__ void emit(unsigned kind, l1::Item item = {}, unsigned executors = 1) {
    auto now = l0::globaltimer_ns();
    unsigned cycles = clock64() - cycle;
    auto count = reinterpret_cast<unsigned *>(shard);
    if (*count >= capacity)
      *count |= 0x80000000u;
    else {
      shard[1 + *count] = {begin,
                           now,
                           item.lease,
                           cycles,
                           dispatch,
                           pageWait,
                           firstWait,
                           event,
                           idle,
                           uint16_t(blockIdx.x),
                           uint16_t(threadIdx.x / 32),
                           uint16_t(kind),
                           item.variant,
                           uint8_t(phase | (delegated << 1)),
                           item.expert,
                           item.block,
                           item.row,
                           item.page,
                           item.pages,
                           uint16_t(executors)};
      ++*count;
    }
    event = idle = 0;
  }
  __device__ void mark(unsigned kind) {
    if (!threadIdx.x) {
      start();
      emit(kind);
    }
  }
};
} // namespace jq
#endif
