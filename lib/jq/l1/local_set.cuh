#pragma once
#include <climits>
#include <cstdint>
namespace jq::l1 {
struct PendingRange {
  unsigned first, end, stride, taken, prepared;
  __device__ unsigned at(unsigned i) const {
    if (i >= 32 || (taken & (1u << i)))
      return UINT_MAX;
    unsigned id = first + i * stride;
    return id < end ? id : UINT_MAX;
  }
  __device__ void remove(unsigned i) {
    taken |= 1u << i;
    while (taken & 1u) {
      first += stride;
      taken >>= 1;
      prepared >>= 1;
    }
  }
};
struct PendingLease {
  unsigned id, source, index;
};
template <unsigned Capacity> struct LocalSet {
  PendingRange ranges[4];
  unsigned keys[Capacity], prefetched[Capacity], count;
  __device__ bool insert(unsigned id) {
    for (auto &r : ranges) {
      if (id < r.first || id >= r.end || (id - r.first) % r.stride)
        continue;
      unsigned index = (id - r.first) / r.stride;
      if (index >= 32 || !(r.taken & (1u << index)))
        return true;
    }
    unsigned i = 0;
    while (i < count && keys[i] < id)
      ++i;
    if (i < count && keys[i] == id)
      return true;
    if (count == Capacity)
      return false;
    for (unsigned j = count; j > i; --j) {
      keys[j] = keys[j - 1];
      prefetched[j] = prefetched[j - 1];
    }
    keys[i] = id;
    prefetched[i] = 0;
    ++count;
    return true;
  }
  __device__ void remove(PendingLease value) {
    if (value.source < 4) {
      ranges[value.source].remove(value.index);
      return;
    }
    --count;
    for (unsigned j = value.index; j < count; ++j) {
      keys[j] = keys[j + 1];
      prefetched[j] = prefetched[j + 1];
    }
  }
  __device__ bool empty() const {
    if (count)
      return false;
    for (auto &r : ranges)
      if (r.first < r.end)
        return false;
    return true;
  }
  // Implicit intervals never overlap each other. Merge one incoming
  // stream with them. A hole is retired only after winning or losing CAS.
  template <class Ready, class Prefetch>
  __device__ PendingLease select(unsigned limit, Ready ready, Prefetch prepare) {
    unsigned source = 0, i = 0, j = 0;
    for (unsigned n = 0; n < limit; ++n) {
      while (source < 4) {
        auto &r = ranges[source];
        while (i < 32 && (r.taken & (1u << i)))
          ++i;
        if (i == 32 || r.at(i) != UINT_MAX)
          break;
        ++source;
        i = 0;
      }
      unsigned head = source < 4 ? ranges[source].at(i) : UINT_MAX;
      unsigned incoming = j < count ? keys[j] : UINT_MAX;
      if (head == UINT_MAX && incoming == UINT_MAX)
        break;
      bool migrant = incoming < head;
      PendingLease v = migrant ? PendingLease{incoming, 4, j} : PendingLease{head, source, i};
      if (ready(v.id))
        return v;
      if (migrant) {
        if (!prefetched[j])
          prepare(v.id);
        prefetched[j++] = 1;
      } else {
        unsigned bit = 1u << i++;
        if (!(ranges[source].prepared & bit))
          prepare(v.id);
        ranges[source].prepared |= bit;
      }
    }
    return {UINT_MAX, 0, 0};
  }
};
} // namespace jq::l1
