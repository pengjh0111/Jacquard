#pragma once

#include "jq/registry/traits.h"
#include <cstdint>
#include <cuda/atomic>

namespace jq::l1 {
enum CommandFlag : uint8_t {
  First = 1,
  Last = 2,
  Prefix = 4,
  Head = 8,
  Reuse = 16,
  ActReuse = 32,
  ActRelease = 64,
  ActPhase = 128
};
struct alignas(16) Command {
  uint8_t opcode, flags, line, variant;
  uint16_t expert, block, row, page, pages, len;
  uint32_t offset, wait, target, notify;
};
static_assert(sizeof(Command) == 32);

// A fill references the immutable coordinates and event of one RUN. One entry
// covers all pages in its range. The queue determines the operand and ring.
struct Fill {
  uint16_t command;
  uint8_t ring, policy;
};

template <class Entry> struct Publication {
  Entry *entries;
  uint32_t *tail;
  using Tail = cuda::atomic_ref<uint32_t, cuda::thread_scope_block>;
  __device__ __forceinline__ uint32_t next() const {
    return Tail(*tail).load(cuda::memory_order_relaxed);
  }
  __device__ __forceinline__ void publish(uint32_t index, Entry value) const {
    entries[index] = value;
    Tail(*tail).store(index + 1, cuda::memory_order_release);
  }
  __device__ __forceinline__ bool ready(uint32_t index) const {
    return Tail(*tail).load(cuda::memory_order_acquire) > index;
  }
  __device__ __forceinline__ Entry get(uint32_t index) const {
    while (!ready(index)) {
    }
    return entries[index];
  }
};
struct CommandQueue : Publication<Command> {
  static constexpr reg::OpTraits kTraits{.name = "command_queue",
                                         .cls = "ctrl",
                                         .role = "control",
                                         .header = "jq/l1/commands.cuh",
                                         .cpp = "jq::l1::CommandQueue",
                                         .implements = "jq_warp.queue.command",
                                         .templ = ""};
};
struct FillQueue : Publication<Fill> {
  static constexpr reg::OpTraits kTraits{.name = "fill_queue",
                                         .cls = "ctrl",
                                         .role = "control",
                                         .header = "jq/l1/commands.cuh",
                                         .cpp = "jq::l1::FillQueue",
                                         .implements = "jq_warp.queue.fill",
                                         .templ = ""};
};
} // namespace jq::l1
