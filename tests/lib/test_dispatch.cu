#include "harness.cuh"
#include "jq/l2/ctrl/dispatch.cuh"
#include <memory>

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned workers = 4, experts = 5, rows = 9, pages = 13, blocks = 3, depth = 3;
constexpr unsigned capacity = 4, slots = capacity * depth + depth;
constexpr unsigned extent = 2 * experts * blocks * rows * pages;
struct State {
  Variant variants[8 * blocks + 1];
  unsigned load[workers], counts[experts], masks[8];
  unsigned seen[2][experts][blocks][rows][pages];
  uint64_t words[extent];
  unsigned began[extent], ended[extent];
  jq::l1::Progress progress[workers];
  unsigned done, total;
};
struct Log {
  State *state;
  __device__ void start(Lease l) { atomicAdd(state->began + l.id, 1u); }
  __device__ void complete(Lease l, jq::l1::Progress *) { atomicAdd(state->ended + l.id, 1u); }
};
__global__ void run(State *s, unsigned target) {
  __shared__ Dispatch<capacity, depth> dispatch;
  __shared__ jq::l1::Pool<slots> w, a;
  __shared__ LinePrefix lines[2 * experts];
  __shared__ Cost limits[workers], scratch[8];
  Bootstrap boot{
      {s->variants, s->load, {{rows, rows}, {pages, pages}}, experts, workers, target, 0, 0},
      s->counts,
      lines,
      limits,
      scratch};
  boot.build();
  auto count = boot.assigned();
  DispatchContext c{boot, {s->words, 1}, s->progress + blockIdx.x, {&s->done}, 0, blockIdx.x};
  if (!threadIdx.x) {
    if (!blockIdx.x)
      s->total = count;
    w.init(slots);
    a.init(slots);
    dispatch.init(c);
  }
  __syncthreads();
  if (threadIdx.x % jq::warpSize)
    return;
  unsigned mask = s->masks[threadIdx.x / jq::warpSize];
  while (!c.counters.ready(0, count)) {
    auto selection = dispatch.select(mask, capacity, w, a, depth, depth, [](Item) { return true; });
    if (!selection.found)
      continue;
    auto item = selection.item;
    auto &f = dispatch.fragment(item);
    auto &op = dispatch.pages(item);
    switch (item.kind) {
    case WorkKind::control:
      dispatch.control(c, item, Log{s});
      break;
    case WorkKind::wload:
      jq::l0::mbar_arrive(w.full + selection.ticket.slot);
      break;
    case WorkKind::aload:
      jq::l0::mbar_arrive(a.full + selection.ticket.slot);
      break;
    case WorkKind::chain: {
      if (f.lease.id != item.lease || f.row != item.row || f.lease.owner != blockIdx.x)
        __trap();
      __nanosleep(unsigned(item.key * 47 + 17) % 800);
      for (unsigned i = item.page; i < item.page + item.pages; ++i) {
        op.weights.wait(w, i);
        op.activations.wait(a, i);
        atomicAdd(&s->seen[f.lease.projection][item.expert][item.block][item.row][i], 1u);
        op.weights.retire(w, i);
        op.activations.retire(a, i);
      }
      f.finish();
      break;
    }
    default:
      __trap();
    }
  }
}
} // namespace
int main() {
  selectDevice();
  State *device;
  check(cudaMalloc(&device, sizeof(State)));
  for (unsigned target : {3, 13, 21, 200}) {
    auto state = std::make_unique<State>();
    for (auto &v : state->variants)
      v = {8, 1, Strategy::stream, {1, 1}, {0, 0}};
    for (unsigned i = 0; i < experts; ++i)
      state->counts[i] = i * 6;
    unsigned transfer =
        capability(WorkKind::wload) | capability(WorkKind::aload) | capability(WorkKind::control);
    for (unsigned i = 0; i < 8; ++i)
      state->masks[i] = ((i + target) % 3) ? transfer : capability(WorkKind::chain);
    check(cudaMemcpy(device, state.get(), sizeof(State), cudaMemcpyHostToDevice));
    run<<<workers, 256>>>(device, target);
    check(cudaGetLastError());
    check(cudaMemcpy(state.get(), device, sizeof(State), cudaMemcpyDeviceToHost));
    if (!state->total || state->total != state->done)
      return 1;
    for (unsigned i = 0; i < state->total; ++i)
      if (state->began[i] != 1 || state->ended[i] != 1)
        return 1;
    unsigned completed = 0;
    for (auto &p : state->progress) {
      if (p.issued != p.completed || !p.idle)
        return 1;
      completed += p.completed;
    }
    if (completed != state->total)
      return 1;
    for (auto &projection : state->seen)
      for (unsigned e = 0; e < experts; ++e)
        for (unsigned b = 0; b < blocks; ++b)
          for (auto &row : projection[e][b])
            for (auto seen : row)
              if (seen != unsigned(b * 8 < state->counts[e]))
                return 1;
  }
  check(cudaFree(device));
}
