#include "harness.cuh"
#include "jq/l2/ctrl/controller.cuh"

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned workers = 4, capacity = 8;
struct State {
  unsigned load[2 * workers], count, indices[workers * 4], inbox[workers * 2 * capacity];
  Credit index[2 * workers * capacity];
  Variant variant[2];
  uint64_t words[64];
  unsigned moved, grants, initialPool, issued, transfers;
  unsigned history[3][3];
};
struct Log {
  State *s;
  __device__ unsigned transfer(unsigned id, unsigned from, unsigned to, float late, float early,
                               bool pool, uint64_t) {
    if (pool) {
      if (id != s->initialPool || from != workers)
        __trap();
      ++s->grants;
    } else {
      if (to == from || !(late > early) || id >= s->initialPool + 16 || id == s->issued ||
          s->transfers >= 3)
        __trap();
      auto row = s->history[s->transfers++];
      row[0] = id;
      row[1] = from;
      row[2] = to;
    }
    return 0;
  }
};
__global__ void run(State *s, ControlParams p, unsigned hysteresis, unsigned test) {
  __shared__ Controller<workers> ctrl;
  __shared__ PhaseStorage<1, workers, 32> storage;
  Bootstrap b(storage, {s->variant, s->load, {{16, 16}, {1, 1}}, 1, workers, 1, 1, 1, 0, 1 << 14});
  b.build(b.params, &s->count);
  ctrl.init(b);
  jq::l1::LeaseTable table{s->words, 1};
  Mailboxes mail{s->inbox, s->indices, capacity, s->index, capacity};
  if (test >= 8)
    mail.bound = 1;
  if (!threadIdx.x) {
    for (auto &w : ctrl.workers)
      w.speed = test == 5 ? 0.001f : 1;
    auto &donor = ctrl.workers[workers - 1];
    donor.speed = 1;
    donor.update({1, donor.stamp + 1, 1, 2, 0}, p);
    // A stale sample cannot roll back the issue horizon.
    donor.update({0, 0, 0, 0, 1}, p);
    if (donor.issued != 2 || donor.done != 1)
      __trap();
    if (test == 6)
      for (unsigned i = 0; i < workers - 1; ++i)
        for (unsigned phase = 0; phase < 2; ++phase)
          *mail.at(i, phase).tail = capacity;
    // The ring can be entirely empty while every credit is live.
    if (test >= 8)
      for (unsigned i = 0; i < workers - 1; ++i)
        for (unsigned phase = 0; phase < 2; ++phase) {
          unsigned id = 40 + 2 * i + phase;
          if (!table.assign(id, i))
            __trap();
          mail.incoming(i, phase, ctrl.workers[i].received[phase]).insert(id, 1);
        }
    s->initialPool = ctrl.pool[0];
    s->issued = donor.range[1].end - 1;
    if (!table.issue(s->issued, table.grant(workers - 1), workers - 1))
      __trap();
  }
  __syncthreads();
  auto moves = ctrl.decide(b, table, mail, p, hysteresis, Log{s});
  if (test == 6) {
    if (moves || s->transfers || s->grants)
      __trap();
    return;
  }
  if (test >= 8) {
    if (moves || s->grants || s->transfers || ctrl.pool[0] != s->initialPool)
      __trap();
    // Issue frees one credit in each phase. Only one migration in
    // the two-key suffix fits. Pool assignment needs a credit too.
    if (!threadIdx.x)
      for (unsigned id : {40u, 41u})
        if (!table.issue(id, table.grant(0), 0))
          __trap();
    __syncthreads();
    moves = ctrl.decide(b, table, mail, p, hysteresis, Log{s});
    if (test == 8 &&
        table.read(s->issued - 2, table.grant(workers - 1)) != table.grant(workers - 1))
      __trap();
  }
  if (test == 7) {
    // Make the receiver of the two highest eligible keys the next
    // donor. Protect its smaller key, then accept the larger one back.
    if (!threadIdx.x) {
      if (moves != 2 || s->history[0][2] != 0 || s->history[1][2] != 0 ||
          s->history[0][0] != s->issued - 1 || s->history[1][0] != s->issued - 2)
        __trap();
      unsigned id;
      while (mail.at(0, 1).receive(id)) {
      }
      ctrl.workers[0].speed = 0.01f;
      for (unsigned i = 1; i < workers - 1; ++i)
        ctrl.workers[i].total = 50;
    }
    __syncthreads();
    p.horizon = 1;
    moves += ctrl.decide(b, table, mail, p, 0, Log{s});
    if (!threadIdx.x && (moves != 3 || s->history[2][0] != s->history[0][0] ||
                         s->history[2][1] != 0 || s->history[2][2] != workers - 1 ||
                         table.read(s->history[1][0], table.unassigned()) != table.grant(0)))
      __trap();
  }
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
  for (unsigned test = 0; test < 10; ++test) {
    State s{};
    s.count = 1;
    s.variant[1] = {8, 1, Strategy::stream, {1, 1}, {0, 0}};
    for (unsigned i = 0; i + 1 < workers; ++i)
      s.load[2 * i] = s.load[2 * i + 1] = 100;
    ControlParams p{test != 1, 1u << 15, 2, test == 2 ? 64u : 0u, test == 3 || test >= 6 ? 0u : 1u,
                    0,         1u << 16, 1};
    if (test == 9) {
      p.migrate = 0;
      p.threshold = 1;
    }
    check(cudaMemcpy(d, &s, sizeof(s), cudaMemcpyHostToDevice));
    run<<<1, 32>>>(d, p, test == 4 ? 100 : 0, test);
    check(cudaGetLastError());
    check(cudaMemcpy(&s, d, sizeof(s), cudaMemcpyDeviceToHost));
    if (test == 6)
      continue;
    if (s.moved != (test == 8                  ? 1u
                    : test == 7                ? 3u
                    : (test == 0 || test == 3) ? p.limit
                                               : 0) ||
        s.grants != p.threshold || s.transfers != s.moved)
      return 1;
    unsigned received = 0;
    for (unsigned i = 0; i < workers; ++i)
      received += s.indices[4 * i + 1] + s.indices[4 * i + 3];
    if (received != s.moved + s.grants)
      return 1;
  }
  check(cudaFree(d));
}
