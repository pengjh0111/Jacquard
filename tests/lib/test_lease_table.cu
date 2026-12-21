#include "harness.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l1/lease_table.cuh"

namespace {
using namespace jq::l1;
constexpr int n = 128;
__global__ void race(uint64_t *state, uint32_t *epoch, uint32_t *events) {
  auto id = threadIdx.x % n;
  auto call = *epoch;
  LeaseTable table{state, call};
  auto initial = table.grant(0);
  if (table.read(id, initial) != initial)
    __trap();
  __syncthreads();
  bool owner = threadIdx.x < n;
  bool won = owner ? table.issue(id, initial, 0) : table.migrate(id, initial, 0, 1);
  __shared__ bool results[2 * n];
  results[threadIdx.x] = won;
  __syncthreads();
  if (results[id] == results[n + id])
    __trap();
  if (won) {
    unsigned worker = owner ? 0 : 1;
    if (!owner && !table.issue(id, initial, 1))
      __trap();
    if (table.migrate(id, initial, worker, 2) || !table.complete(id, worker) ||
        table.complete(id, worker))
      __trap();
  }
  if (threadIdx.x == 0) {
    if (table.issue(n, table.unassigned(), 2) || !table.assign(n, 2) ||
        !table.issue(n, table.unassigned(), 2) || !table.complete(n, 2))
      __trap();
    if (call == 1 && state[n + 1] != 0)
      __trap();
  }
  Counters::active(events, 0, epoch).depart(0, epoch, state, n + 2);
}
} // namespace
int main() {
  selectDevice();
  uint64_t *state;
  uint32_t *epoch, *events;
  check(cudaMalloc(&state, (n + 2) * sizeof(uint64_t)));
  check(cudaMalloc(&epoch, 2 * sizeof(uint32_t)));
  check(cudaMalloc(&events, 2 * sizeof(uint32_t)));
  check(cudaMemset(events, 0, 2 * sizeof(uint32_t)));
  check(cudaMemset(state, 0, (n + 2) * sizeof(uint64_t)));
  uint64_t stale = LeaseTable::encode(1, LeaseStatus::complete, 7);
  check(cudaMemcpy(state + n + 1, &stale, sizeof(stale), cudaMemcpyHostToDevice));
  uint32_t start[]{UINT32_MAX - 2, 0};
  check(cudaMemcpy(epoch, &start, sizeof(start), cudaMemcpyHostToDevice));
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  check(cudaStreamCreate(&stream));
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  race<<<1, 2 * n, 0, stream>>>(state, epoch, events);
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 1000; ++i)
    check(cudaGraphLaunch(exec, stream));
  check(cudaStreamSynchronize(stream));
  uint32_t last;
  check(cudaMemcpy(&last, epoch, sizeof(last), cudaMemcpyDeviceToHost));
  check(cudaGraphExecDestroy(exec));
  check(cudaGraphDestroy(graph));
  check(cudaStreamDestroy(stream));
  check(cudaFree(state));
  check(cudaFree(epoch));
  check(cudaFree(events));
  return last == 998 ? EXIT_SUCCESS : EXIT_FAILURE;
}
