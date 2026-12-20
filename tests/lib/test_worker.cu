#include "harness.cuh"
#include "jq/l2/ctrl/worker.cuh"
namespace {
using namespace jq::l2::ctrl;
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
}

} // namespace
int main() {
  selectDevice();
  priority<<<1, 1>>>();
  check(cudaDeviceSynchronize());
}
