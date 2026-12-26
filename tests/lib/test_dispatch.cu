#include "harness.cuh"
#include "jq/l2/ctrl/dispatch.cuh"
#include <memory>

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned workers = 4, experts = 5, rows = 9, pages = 13, blocks = 3, depth = 3;
constexpr unsigned capacity = 4;
constexpr unsigned extent = 2 * experts * blocks * rows * pages;
struct State {
  Variant variants[8 * blocks + 1];
  unsigned load[workers * 2], counts[experts], masks[8];
  unsigned seen[2][experts][blocks][rows][pages];
  uint64_t words[extent];
  unsigned began[extent], ended[extent];
  jq::l1::Progress progress[workers];
  unsigned events[1 + experts * blocks * 8], total;
};
struct Log {
  State *state;
  __device__ void start(Lease l) { atomicAdd(state->began + l.id, 1u); }
  __device__ void complete(unsigned id, jq::l1::Progress *) { atomicAdd(state->ended + id, 1u); }
};
template <bool Direct> __global__ void run(State *s, unsigned target) {
  __shared__ Dispatch<capacity, depth, capacity * depth, (64 + 8) * 64 * 2, 64, 64, Direct>
      dispatch;

  __shared__ PhaseStorage<experts, workers, 256> storage;
  Bootstrap boot(storage, {s->variants,
                           s->load,
                           {{rows, rows}, {pages, pages}},
                           experts,
                           workers,
                           target,
                           1,
                           pages,
                           0,
                           0});
  dispatch.pool.init();
  boot.build(boot.params, s->counts);
  auto count = boot.total();
  DispatchContext c{boot, {s->words, 1}, s->progress + blockIdx.x, {s->events}, 0, blockIdx.x};
  c.hBase = 1;
  if (!threadIdx.x) {
    if (!blockIdx.x)
      s->total = count;

    dispatch.reset(c);
    for (unsigned p = 0; p < 2; ++p)
      dispatch.attach(c, p);
    dispatch.activate(c);
  }
  __syncthreads();
  if (threadIdx.x % jq::warpSize)
    return;
  unsigned mask = s->masks[threadIdx.x / jq::warpSize];
  while (!c.counters.ready(0, count)) {
    auto selection = dispatch.queues.select(mask, capacity, [](Item) { return true; });
    if (!selection.found)
      continue;
    auto item = selection.item;
    auto &f = dispatch.fragment(item);

    switch (item.kind) {
    case WorkKind::control: {
      Log log{s};
      dispatch.retire(c, log);
      if (dispatch.expand(c, log))
        dispatch.publish(c, dispatch.tail - 1);
      dispatch.enqueue(item);
    } break;
    case WorkKind::chain: {
      if (f.lease.id != item.lease || f.row != item.row || f.lease.owner != blockIdx.x)
        __trap();
      __nanosleep(unsigned(item.key * 47 + 17) % 800);
      for (unsigned i = item.page; i < item.page + item.pages; ++i) {

        atomicAdd(&s->seen[f.lease.projection][item.expert][item.block][item.row][i], 1u);
      }
      if (!f.lease.projection && !f.part.index)
        c.counters.notify(1 + item.event);
      f.pages = 0;
      if (f.lease.projection) {
        item.kind = WorkKind::combine;
        item.event = f.lease.id;
        dispatch.enqueue(item);
        f.finish();
      } else
        dispatch.finish(item.key);
      break;
    }
    case WorkKind::combine: {
      __nanosleep((item.key % 3) * 1000);
      if (s->ended[item.event] || dispatch.records[item.key % dispatch.tickets].id != item.event)
        __trap();
      dispatch.finishSum(item.key);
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
  for (bool direct : {true, false})
    for (unsigned target : {3, 13, 21, 200}) {
      auto state = std::make_unique<State>();
      for (auto &v : state->variants)
        v = {8, 1, Strategy::stream, {1, 1}, {0, 0}};
      for (unsigned i = 0; i < experts; ++i)
        state->counts[i] = i * 6;
      unsigned transfer = capability(WorkKind::control);
      for (unsigned i = 0; i < 8; ++i)
        state->masks[i] = ((i + target) % 3)
                              ? transfer
                              : (capability(WorkKind::chain) | capability(WorkKind::combine));
      check(cudaMemcpy(device, state.get(), sizeof(State), cudaMemcpyHostToDevice));
      if (direct)
        run<true><<<workers, 256>>>(device, target);
      else
        run<false><<<workers, 256>>>(device, target);
      check(cudaGetLastError());
      check(cudaMemcpy(state.get(), device, sizeof(State), cudaMemcpyDeviceToHost));
      if (!state->total || state->total != state->events[0])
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
