#pragma once

// Both arms use the same cubin. The private word after the immutable
// schedule permutes part one. Shared lines retain their normal order.
namespace jq::probe {
struct Cyclic {
  template <class Range, class Config>
  __device__ static void open(Range &range, unsigned owner, unsigned base, unsigned count,
                              const Config &cfg) {
    unsigned parts = cfg.sigma ? 1 : 2;
    // Direct never uses the queue's taken bitmap.
    range = {owner * parts, count, base, cfg.loads[JQ_DIAG_CYCLIC]};
  }
  template <class Range> __device__ static unsigned lease(const Range &range, unsigned workers) {
    unsigned index = range.first;
    if (range.taken && (index & 1)) {
      // Wrapped and unwrapped distances must both be nonzero modulo
      // the number of workers. The driver requires at least three units.
      unsigned step = range.end / 2 % workers == 1 ? 2 : 1;
      index += 2 * step;
      if (index >= range.end)
        index -= range.end;
    }
    return range.stride + index;
  }
  template <class Range>
  __device__ static void advance(Range &range, unsigned workers, unsigned sigma) {
    range.first += sigma ? workers : (range.first & 1) ? 2 * workers - 1 : 1;
  }
};
} // namespace jq::probe
