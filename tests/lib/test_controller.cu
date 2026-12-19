#include "harness.cuh"
#include "jq/l2/ctrl/controller.cuh"

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned workers = 4, capacity = 8;
struct State {
  unsigned load[workers], count, indices[workers * 2], inbox[workers * capacity];
  Variant variant[2];
  uint64_t words[64];
  unsigned moved, grants, initialPool, issued;
};
struct Log {
  State *s;
  __device__ void transfer(unsigned id, unsigned from, unsigned to, double late, double early,
                           bool pool) {
    if (pool) {
      if (id != s->initialPool || from != workers)
        __trap();
      ++s->grants;
    } else if (from != workers - 1 || to == from || !(late > early) || id >= s->initialPool ||
               id == s->issued)
      __trap();
  }
};
__global__ void run(State *s, ControlParams p, unsigned hysteresis, bool slow) {
  __shared__ Controller<workers> ctrl;
  __shared__ LinePrefix lines[2];
  __shared__ Cost limits[workers], scratch[1];
  Bootstrap b{{s->variant, s->load, {{16, 16}, {1, 1}}, 1, workers, 1, 0, 1 << 14},
              &s->count,
              lines,
              limits,
              scratch};
  b.build();
  ctrl.init(b, capacity);
  if (threadIdx.x)
    return;
  jq::l1::LeaseTable table{s->words, 1};
  Mailboxes mail{s->inbox, s->indices, capacity};
  for (auto &w : ctrl.workers)
    w.speed = slow ? 0.001 : 1;
  auto &donor = ctrl.workers[workers - 1];
  donor.speed = 1;
  donor.update({1, donor.stamp + 1, 1, 2, 0}, p);
  // A stale sample cannot roll back the issue horizon.
  donor.update({0, 0, 0, 0, 1}, p);
  if (donor.issued != 2 || donor.done != 1)
    __trap();
  s->initialPool = ctrl.pool;
  s->issued = donor.end - 1;
  if (!table.issue(s->issued, table.grant(workers - 1), workers - 1))
    __trap();
  s->moved = ctrl.decide(b, table, mail, p, hysteresis, lines[1].leases, Log{s});
  for (unsigned i = 0; i < workers; ++i) {
    unsigned id, prev = 0;
    while (mail.at(i).receive(id)) {
      if (id < prev || table.read(id, table.unassigned()) != table.grant(i))
        __trap();
      prev = id + 1;
    }
  }
}
} // namespace
int main() {
  selectDevice();
  State *d;
  check(cudaMalloc(&d, sizeof(State)));
  for (unsigned test = 0; test < 6; ++test) {
    State s{};
    s.count = 1;
    s.variant[1] = {8, 1, Strategy::stream, {1, 1}, {0, 0}};
    for (unsigned i = 0; i + 1 < workers; ++i)
      s.load[i] = 100;
    ControlParams p{test != 1,           1u << 15, 2,        test == 2 ? 64u : 0u,
                    test == 3 ? 0u : 1u, 0,        1u << 16, 1};
    check(cudaMemcpy(d, &s, sizeof(s), cudaMemcpyHostToDevice));
    run<<<1, 32>>>(d, p, test == 4 ? 100 : 0, test == 5);
    check(cudaGetLastError());
    check(cudaMemcpy(&s, d, sizeof(s), cudaMemcpyDeviceToHost));
    if (s.moved != ((test == 0 || test == 3) ? p.limit : 0) || s.grants != unsigned(test != 3))
      return 1;
    unsigned received = 0;
    for (unsigned i = 0; i < workers; ++i)
      received += s.indices[2 * i + 1];
    if (received != s.moved + s.grants)
      return 1;
  }
  check(cudaFree(d));
}
