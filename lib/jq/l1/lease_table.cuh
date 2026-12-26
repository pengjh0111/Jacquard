#pragma once
#include <cstdint>
#include <cuda/atomic>

namespace jq::l1 {
enum class LeaseStatus : uint32_t { unassigned, granted, issued, complete };
struct LeaseTable {
  using Word = uint64_t;
  using State = cuda::atomic_ref<Word, cuda::thread_scope_device>;
  Word *words;
  uint32_t generation;

  static constexpr uint32_t ownerMask = (1u << 30) - 1;
  __host__ __device__ static constexpr Word encode(uint32_t epoch, LeaseStatus status,
                                                   uint32_t owner) {
    return (Word(epoch) << 32) | (Word(status) << 30) | owner;
  }

  __device__ Word read(unsigned id, Word initial) const {
    auto v = State(words[id]).load(cuda::memory_order_acquire);
    return v >> 32 == generation ? v : initial;
  }
  __device__ bool transition(unsigned id, Word initial, Word expected, Word next) const {
    State ref(words[id]);
    auto raw = ref.load(cuda::memory_order_acquire);
    if ((raw >> 32 == generation ? raw : initial) != expected)
      return false;
    return ref.compare_exchange_strong(raw, next, cuda::memory_order_acq_rel,
                                       cuda::memory_order_acquire);
  }
  __device__ Word grant(uint32_t owner) const {
    return encode(generation, LeaseStatus::granted, owner);
  }
  __device__ Word unassigned() const { return encode(generation, LeaseStatus::unassigned, 0); }
  // A fixed disjoint interval has no other writer, including the controller.
  __device__ void issueOwned(unsigned id, unsigned owner) const {
    State(words[id]).store(encode(generation, LeaseStatus::issued, owner),
                           cuda::memory_order_release);
  }
  __device__ bool issue(unsigned id, Word initial, unsigned owner) const {
    return transition(id, initial, grant(owner), encode(generation, LeaseStatus::issued, owner));
  }
  __device__ bool migrate(unsigned id, Word initial, unsigned from, unsigned to) const {
    return transition(id, initial, grant(from), grant(to));
  }
  __device__ bool assign(unsigned id, unsigned to) const {
    return transition(id, unassigned(), unassigned(), grant(to));
  }
  __device__ bool complete(unsigned id, unsigned owner) const {
    auto issued = encode(generation, LeaseStatus::issued, owner);
    return transition(id, unassigned(), issued, encode(generation, LeaseStatus::complete, owner));
  }
};
} // namespace jq::l1
