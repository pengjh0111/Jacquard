#include "harness.cuh"
#include "jq/l2/ctrl/issue.cuh"

using namespace jq::l2::ctrl;

__global__ void grants(uint64_t *states, unsigned *h) {
  __shared__ jq::l1::PagePool<6> pool;
  pool.init();
  __syncthreads();
  if (threadIdx.x)
    return;
  jq::l1::LeaseTable table{states, 1};
  jq::l1::LocalSet<2> local{{{1, 3, 1}}};
  Lease lease{};
  lease.projection = 1;
  lease.variant.width = 8;
  lease.blocks = 3;
  lease.begin = 2;
  lease.end = 4;
  HiddenReady ready{{h}, 0};
  h[16] = 2;
  if (ready(lease, 0, 2))
    __trap();
  h[0] = 2;
  if (!ready(lease, 0, 2))
    __trap();
  // The second half may consume six late bands before the first
  // half. The same number of arrivals at different keys cannot satisfy it.
  Lease cut{};
  cut.projection = 1;
  cut.pages = 12;
  cut.stop = 6;
  for (unsigned i = 12; i > 6; --i)
    ready.publish(1, i - 1, 12, 1, true);
  if (ready.covers(cut, 1, 12, 1))
    __trap();
  cut.page = 6;
  cut.stop = 12;
  if (!ready.covers(cut, 1, 12, 1))
    __trap();
  cut.page = 0;
  if (ready.covers(cut, 1, 12, 1))
    __trap();
  for (unsigned i = 0; i < 6; ++i)
    ready.publish(1, i, 12, 1, true);
  if (!ready.covers(cut, 1, 12, 1))
    __trap();
  // 65 bands / 7 pages. The middle page crosses a word boundary.
  cut.pages = 7;
  cut.page = 3;
  cut.stop = 4;
  for (unsigned i = 27; i < 37; ++i)
    ready.publish(2, i, 65, 3, true);
  if (ready.covers(cut, 2, 65, 3))
    __trap();
  ready.publish(2, 37, 65, 3, true);
  if (!ready.covers(cut, 2, 65, 3))
    __trap();
  auto test = [&] {
    auto key = local.select(2, [](unsigned) { return true; }, [](unsigned) {});
    return issue<3>(pool, local, key, table, 0, 0, 2, 1, 3, false);
  };
  auto other = pool.acquire<3>(1, 3, false);
  if (test() || local.ranges[0].first != 1 || states[1])
    __trap();
  pool.release<3>(other, 0);
  if (!table.migrate(1, table.grant(0), 0, 1))
    __trap();
  if (test() || local.ranges[0].first != 2 || pool.freeUnits != 63)
    __trap();
  auto w = test();
  if (!w || !local.empty() || !table.complete(2, 0))
    __trap();
  pool.release<3>(w, 0);
  if (!table.migrate(1, table.grant(0), 1, 0) || !local.insert(1))
    __trap();
  w = test();
  if (!w || !local.empty() || !table.complete(1, 0))
    __trap();
}
int main() {
  selectDevice();
  uint64_t *states;
  unsigned *events;
  check(cudaMalloc(&states, 3 * sizeof(uint64_t)));
  check(cudaMalloc(&events, 24 * sizeof(unsigned)));
  check(cudaMemset(states, 0, 3 * sizeof(uint64_t)));
  check(cudaMemset(events, 0, 24 * sizeof(unsigned)));
  grants<<<1, 32>>>(states, events);
  check(cudaDeviceSynchronize());
  check(cudaFree(states));
  check(cudaFree(events));
}
