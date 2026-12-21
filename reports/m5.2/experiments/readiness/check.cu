#include "jq/l2/ctrl/issue.cuh"
using namespace jq::l2::ctrl;

// One instance replays a shuffled stream of completions, publishing one per step.
__global__ void check(unsigned *counters, const unsigned *cases, const unsigned *events,
                      const unsigned *ranges, unsigned *observed, unsigned steps) {
  unsigned row = blockIdx.x;
  unsigned lane = threadIdx.x;
  auto *args = cases + row * 4;
  auto blocks = args[0], width = args[1], target = args[2], limit = args[3];
  auto *base = counters + row * (32 * 128 + 3);
  jq::l1::Counters counts{base};
  jq::l1::LocalSet<8> pending{};
  pending.ranges[0] = {0, 16, 2};
  if (lane == 0)
    for (unsigned i = 1; i < 16; i += 2)
      if (!pending.insert(i))
        __trap();
  Lease l{};
  l.projection = 1;
  l.blocks = blocks;
  l.variant.width = width;
  auto *span = ranges + (row * 16 + lane % 16) * 2;
  l.begin = span[0];
  l.end = span[1];
  for (unsigned j = 0; j <= blocks * target; ++j) {
    if (lane == 0 && j)
      counts.notify(3 + width * events[row * steps + j - 1]);
    __syncthreads();
    unsigned ready = __ballot_sync(0xffffffff, lane < 16 && HiddenReady{counts, 1}(l, 2, target));
    if (lane == 0) {
      auto k =
          pending.select(limit, [&](unsigned i) { return (ready >> i) & 1u; }, [](unsigned) {});
      observed[row * (steps + 1) + j] = ready | ((k.id + 1) << 16);
      if (k.id != UINT_MAX)
        pending.remove(k);
    }
    __syncthreads();
  }
}

extern "C" int run(unsigned n, unsigned steps, unsigned *counts, unsigned *cases,
                   unsigned *steps_by_block, unsigned *ranges, unsigned *out) {
  check<<<n, 32>>>(counts, cases, steps_by_block, ranges, out, steps);
  return cudaDeviceSynchronize();
}
