#include "harness.cuh"
#include "jq/l2/ctrl/controller.cuh"

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned workers = 4, capacity = 8;
struct State {
  unsigned load[2 * workers], count, indices[workers * 4], inbox[workers * 2 * capacity];
  Variant variant[2];
  uint64_t words[64];
  unsigned moved, grants, initialPool, issued;
};
struct Log {
  State *s;
  __device__ void transfer(unsigned id, unsigned from, unsigned to, float late, float early,
                           bool pool) {
    if (pool) {
      if (id != s->initialPool || from != workers)
        __trap();
      ++s->grants;
    } else if (from != workers - 1 || to == from || !(late > early) || id >= s->initialPool + 16 ||
               id == s->issued)
      __trap();
  }
};
__global__ void run(State *s, ControlParams p, unsigned hysteresis, bool slow) {
  __shared__ Controller<workers> ctrl;
  __shared__ PhaseStorage<1, workers, 32> storage;
  Bootstrap b(storage, {s->variant, s->load, {{16, 16}, {1, 1}}, 1, workers, 1, 1, 1, 0, 1 << 14});
  b.build(b.params, &s->count);
  ctrl.init(b, capacity);
  jq::l1::LeaseTable table{s->words, 1};
  Mailboxes mail{s->inbox, s->indices, capacity};
  if (!threadIdx.x) {
    for (auto &w : ctrl.workers)
      w.speed = slow ? 0.001 : 1;
    auto &donor = ctrl.workers[workers - 1];
    donor.speed = 1;
    donor.update({1, donor.stamp + 1, 1, 2, 0}, p);
    // A stale sample cannot roll back the issue horizon.
    donor.update({0, 0, 0, 0, 1}, p);
    if (donor.issued != 2 || donor.done != 1)
      __trap();
    s->initialPool = ctrl.pool[0];
    s->issued = donor.range[1].end - 1;
    if (!table.issue(s->issued, table.grant(workers - 1), workers - 1))
      __trap();
  }
  __syncthreads();
  auto moves = ctrl.decide(b, table, mail, p, hysteresis, Log{s});
  if (threadIdx.x)
    return;
  s->moved = moves;
  for (unsigned i = 0; i < workers; ++i) {
    unsigned id;
    for (unsigned phase = 0; phase < 2; ++phase)
      while (mail.at(i, phase).receive(id)) {
        if (table.read(id, table.unassigned()) != table.grant(i))
          __trap();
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
      s.load[2 * i] = s.load[2 * i + 1] = 100;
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
      received += s.indices[4 * i + 1] + s.indices[4 * i + 3];
    if (received != s.moved + s.grants)
      return 1;
  }
  check(cudaFree(d));
}
