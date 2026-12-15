#include "harness.cuh"
#include "jq/l2/ctrl/plan_lines.cuh"
#include <tuple>

using namespace jq::l2::ctrl;
using jq::l1::Command;
namespace {
constexpr int count = 3 * 2 + 5 * 3;
struct Result {
  unsigned counter;
  Command cmds[count];
  int seen[count];
};
__global__ void run(Result *out, bool merged, int ahead) {
  if (threadIdx.x % jq::threadsPerGroup)
    return;
  unsigned pool[] = {3, 2, 1, 0, 1, 2, 1, 2, 4};
  unsigned offsets[] = {0, 4, 11, 27};
  Line up{0, 3, 5, 8, 1, 2, 1, 1, 2, 3, 10};
  Line down{1, 5, 7, 8, 1, 2, 1, 1, 2, 3, 10};
  unsigned ticket = jq::l0::atom_add_acq_rel_gpu(&out->counter, 1);
  while (ticket < count) {
    unsigned next = ahead ? jq::l0::atom_add_acq_rel_gpu(&out->counter, 1) : 0;
    out->cmds[ticket] = PlanLines::claim(pool, 3, offsets, up, down, merged, ticket, 3);
    atomicAdd(out->seen + ticket, 1);
    ticket = ahead ? next : jq::l0::atom_add_acq_rel_gpu(&out->counter, 1);
  }
}
} // namespace
int main() {
  selectDevice();
  Result *out;
  check(cudaMallocManaged(&out, sizeof(Result)));
  for (bool merged : {false, true})
    for (int ahead : {0, 1}) {
      check(cudaMemset(out, 0, sizeof(Result)));
      run<<<1, 2 * jq::threadsPerGroup>>>(out, merged, ahead);
      check(cudaDeviceSynchronize());
      std::tuple<int, int, int, int> prior{-1, 0, 0, 0};
      for (int i = 0; i < count; ++i) {
        auto c = out->cmds[i];
        std::tuple<int, int, int, int> key{merged ? c.expert : c.line, merged ? c.line : c.expert,
                                           c.block, c.row};
        if (out->seen[i] != 1 || key <= prior || c.page || c.pages != (c.line ? 7 : 5) ||
            c.expert < (c.line ? 1 : 2) || c.expert > 2 || c.row >= (c.line ? 5 : 3) ||
            c.block >= (c.expert == 2 ? 2 : 1))
          return EXIT_FAILURE;
        prior = key;
      }
    }
  check(cudaFree(out));
}
