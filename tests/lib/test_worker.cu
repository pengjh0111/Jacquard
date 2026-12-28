#include "harness.cuh"
#include "jq/l2/ctrl/worker.cuh"
namespace {
using namespace jq::l2::ctrl;
__global__ void claims() {
  __shared__ Selection mail;
  for (unsigned key = 0; key < 4; ++key) {
    auto claim = broadcast<128>(mail, 1, [&]() {
      Selection s{};
      s.item.key = key;
      s.item.kind = WorkKind::control;
      s.found = true;
      return s;
    });
    if (claim.owns(threadIdx.x / warpSize) != (threadIdx.x / warpSize == key) ||
        claim.loanMask(~0u) != capability(WorkKind::combine) || claim.loanMask(0))
      __trap();
    claim.item.kind = WorkKind::feed;
    if (claim.loanMask(~0u) != (capability(WorkKind::combine) | capability(WorkKind::control)))
      __trap();
  }
}
__global__ void priority() {
  __shared__ WorkQueues<4> queues;
  queues.init();
  Item item{};
  item.kind = WorkKind::control;
  queues.publish(item);
  item.kind = WorkKind::chain;
  queues.publish(item);
  item.key = 1;
  queues.publish(item);
  item.kind = WorkKind::combine;
  queues.publish(item);
  auto ready = [](Item i) { return i.kind != WorkKind::chain || i.key; };
  item.kind = WorkKind::feed;
  queues.publish(item);
  if (queues.select(~0u, 2, ready).item.kind != WorkKind::feed)
    __trap();
  auto result = queues.select(~0u, 2, ready);
  if (!result.found || result.item.kind != WorkKind::chain || result.item.key != 1)
    __trap();
  if (queues.select(capability(WorkKind::control), 2, ready).item.kind != WorkKind::control)
    __trap();
  if (queues.select(~0u, 2, ready).item.kind != WorkKind::combine ||
      queues.select(~0u, 2, ready).found)
    __trap();
  queues.init();
  item.kind = WorkKind::chain;
  item.lease = 7;
  item.key = 1;
  queues.publish(item);
  item.lease = 2;
  item.key = 2;
  queues.publish(item);
  if (queues.select(~0u, 1, ready).item.lease != 2)
    __trap();
  // An unstarted consumer cannot hide a running chain's supplier.
  item.kind = WorkKind::feed;
  queues.publish(item);
  item.lease = 7;
  item.key = 1;
  queues.publish(item);
  auto started = [](Item i) { return i.lease == 7; };
  auto feed = queues.select(~0u, 1, started);
  if (!feed.found || feed.item.kind != WorkKind::feed || feed.item.lease != 7)
    __trap();
}

} // namespace
int main() {
  selectDevice();
  claims<<<1, 128>>>();
  priority<<<1, 1>>>();
  check(cudaDeviceSynchronize());
}
