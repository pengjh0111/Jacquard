#define JQ_DIAG_RETAIN_HEAD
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
struct RetryLog {
  unsigned key, hits = 0, waits = 0;
  __device__ void blocked(unsigned id) {
    if (id != key)
      __trap();
    ++waits;
  }
  __device__ void reused(unsigned id) {
    if (id != key)
      __trap();
    ++hits;
  }
  __device__ void start(Lease l) {
    if (l.id != key)
      __trap();
  }
};

// Hold every page and delay one publication. Both failures must leave the
// pending head intact. Neither readiness nor the grant can be memoized.
__global__ void retry(State *s) {
  __shared__ Dispatch<capacity, depth, capacity * depth, (64 + 8) * 64 * 2, 64, 64, true> d;
  __shared__ PhaseStorage<experts, workers, 256> storage;
  Bootstrap boot(
      storage,
      {s->variants, s->load, {{rows, rows}, {pages, pages}}, experts, workers, 13, 1, pages, 0, 0});
  d.pool.init();
  boot.build(boot.params, s->counts);
  if (threadIdx.x)
    return;
  DispatchContext c{boot, {s->words, 1}, s->progress, {s->events}, 0, 0};
  c.hBase = 1;
  d.reset(c);
  unsigned id = boot.routed(boot.params, 1);
  d.local.ranges[3] = {id, id + 1, 1};
  RetryLog log{id};
  auto held = d.pool.acquire<depth>(capacity, 0, true);
  if (!held || d.start(c, log) || log.hits || log.waits != 1 || d.current.id != id ||
      !d.current.projection)
    __trap();
  auto &l = d.current;
  unsigned event = c.hBase + boot.hOffset(l.expert);
  auto target = boot.hTarget(l.expert);
  for (unsigned i = 0; i < l.blocks; ++i)
    c.counters.notify(event + i * l.variant.width, target - unsigned(i == l.block));
  if (d.start(c, log) || log.hits != 1 || log.waits != 2 || d.issued)
    __trap();
  c.counters.notify(event + l.block * l.variant.width);
  if (d.start(c, log) || log.hits != 2 || log.waits != 2 || d.issued || d.local.empty())
    __trap();
  d.pool.release<depth>(held, 0);
  if (!d.start(c, log) || log.hits != 3 || log.waits != 2 || d.issued != 1 || !d.local.empty() ||
      !d.reserved || d.cursor != l.begin || l.id != id)
    __trap();
}

// Exercise the control cursor and the numerical ticket independently.
// Non-final units have no lease publication. The pool barrier protocol
// itself is covered in test_page_pool, so these frames own unused pages.
template <unsigned D, bool Direct> __global__ void retirement() {
  using Control = Dispatch<2, D, 48, 1024, 64, 64, Direct>;
  __shared__ Control d;
  __shared__ PhaseStorage<1, 1, 32> storage;
  d.pool.init();
  __syncthreads();
  if (threadIdx.x)
    return;
  DispatchContext c{Bootstrap(storage, {})};
  Log log{nullptr};
  constexpr unsigned span = Control::reserveUnits;
  constexpr unsigned stride = span / D;
  static_assert(D * stride == span);
  d.head = d.tail = d.retired = 0;
  auto begin = [&](unsigned width, unsigned base) {
    auto grant = d.pool.template acquire<D>(width, span, d.firstRequest());
    if (!grant || grant.base != base)
      __trap();
    d.windows[d.tail % 2] = grant;
    d.frames[d.tail % 2] = {};
    d.records[d.tail % Control::tickets] = {};
    ++d.tail;
  };
  begin(stride, 0);
  begin(stride, span);
  if (blockIdx.x) {
    // B is finished. A still has an outstanding producer even after
    // the chain releases it. B cannot release or advance past A.
    d.finish(1);
    d.retire(c, log);
    if (d.head || d.retired || d.pool.freeUnits || d.firstRequest())
      __trap();
    Fragment::Ref(d.frames[0].started).store(1, cuda::memory_order_release);
    d.finish(0);
    d.retire(c, log);
    if (d.head || d.retired || d.pool.freeUnits)
      __trap();
    Fragment::Ref(d.frames[0].started).store(2, cuda::memory_order_release);
    d.retire(c, log);
    if (d.head != 2 || d.retired != 2 || d.pool.freeUnits != d.pool.mask(48))
      __trap();
    return;
  }
  // A releases its frame while the sum is pending. C may reuse the
  // low run, but neither the outstanding ticket nor B's window.
  d.frames[0].finish();
  d.retire(c, log);
  if (d.head != 1 || d.retired || !d.firstRequest() || d.pool.freeUnits != d.pool.mask(span))
    __trap();
  auto cancelled = d.pool.template acquire<D>(stride - 1, span, d.firstRequest());
  if (!cancelled || cancelled.base)
    __trap();
  d.pool.template release<D>(cancelled, 0);
  begin(stride, 0);
  d.finish(1);
  d.retire(c, log);
  if (d.head != 2 || d.retired || d.firstRequest() ||
      d.pool.freeUnits != (d.pool.mask(span) << span))
    __trap();
  d.finishSum(0);
  d.retire(c, log);
  if (d.retired != 2)
    __trap();
  d.finish(2);
  d.retire(c, log);
  if (d.head != 3 || d.retired != 3 || d.pool.freeUnits != d.pool.mask(48))
    __trap();
}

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
  retirement<2, true><<<2, 32>>>();
  retirement<2, false><<<2, 32>>>();
  retirement<3, true><<<2, 32>>>();
  retirement<3, false><<<2, 32>>>();
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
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
      if (direct && target == 13) {
        retry<<<1, 256>>>(device);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(device, state.get(), sizeof(State), cudaMemcpyHostToDevice));
      }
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
