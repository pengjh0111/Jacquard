#include "harness.cuh"
#include "jq/l1/local_set.cuh"
namespace {
__global__ void test() {
  jq::l1::LocalSet<3> pending{{{2, 12, 4}, {14, 60, 1}, {70, 90, 4}, {120, 142, 1}}};
  if (!pending.insert(76) || !pending.insert(1) || !pending.insert(13) || pending.insert(90))
    __trap();
  if (!pending.insert(2) || !pending.insert(52) || pending.count != 3)
    __trap();
  unsigned visits = 0;
  auto prepare = [&](unsigned id) {
    if (id != 1 && id != 2 && id != 14)
      __trap();
    ++visits;
  };
  auto take = [&](unsigned expected, unsigned limit) {
    auto v =
        pending.select(limit, [](unsigned id) { return id != 1 && id != 2 && id != 14; }, prepare);
    if (v.id != expected)
      __trap();
    if (v.id != UINT_MAX)
      pending.remove(v);
  };
  take(UINT_MAX, 2);
  take(6, 4);
  take(10, 4);
  take(13, 4);
  take(15, 5);
  if (visits != 3)
    __trap();
  auto retire = [&](unsigned expected) {
    auto v = pending.select(8, [](unsigned) { return true; }, prepare);
    if (v.id != expected)
      __trap();
    pending.remove(v);
  };
  retire(1);
  if (!pending.insert(0))
    __trap();
  retire(0);
  retire(2);
  retire(14);
  for (unsigned id = 16; id < 60; ++id)
    retire(id);
  retire(70);
  retire(74);
  retire(76);
  retire(78);
  retire(82);
  retire(86);
  for (unsigned id = 120; id < 142; ++id)
    retire(id);
  if (!pending.empty())
    __trap();
}
} // namespace
int main() {
  selectDevice();
  test<<<1, 1>>>();
  check(cudaDeviceSynchronize());
}
