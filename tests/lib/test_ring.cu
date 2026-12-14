#include "harness.cuh"
#include "jq/l1/ring.cuh"

constexpr int rounds = 73;
__global__ void run(int *result) {
  __shared__ int data[2][2];
  __shared__ uint64_t full[2][2], empty[2][2];
  jq::l1::WgRing<2> ring[2];
  for (int i = 0; i < 2; ++i) {
    ring[i] = {reinterpret_cast<uint8_t *>(data[i]), sizeof(int), full[i], empty[i]};
    if (!threadIdx.x)
      ring[i].init(i + 1);
  }
  jq::l0::fence_mbar_init();
  __syncthreads();
  int wg = threadIdx.x / 128;
  if (!threadIdx.x) {
    jq::PipeState<2> states[2];
    int next[2] = {};
    while (next[0] + next[1] < rounds * 2)
      for (int i = 0; i < 2; ++i)
        if (next[i] < rounds && ring[i].try_put(states[i])) {
          data[i][states[i].index] = next[i]++ + i * rounds;
          ring[i].put_exit(states[i]);
          states[i].advance();
        }
  }
  // The second WG drains ring one first. Blocking on a full ring zero would
  // deadlock the producer before the final item of ring one.
  if (wg && threadIdx.x % 128 == 0) {
    for (int i = 1; i >= wg - 1; --i) {
      jq::PipeState<2> s, oldest;
      auto retire = [&](int k) {
        result[(wg - 1 + i) * rounds + k] = data[i][oldest.index];
        ring[i].get_exit(oldest);
        oldest.advance();
      };
      for (int k = 0; k < rounds; ++k) {
        ring[i].get_enter(s);
        s.advance();
        if (k)
          retire(k - 1);
      }
      retire(rounds - 1);
    }
  }
}
int main() {
  selectDevice();
  int *data, host[rounds * 3];
  check(cudaMalloc(&data, sizeof(host)));
  run<<<1, 384>>>(data);
  check(cudaMemcpy(host, data, sizeof(host), cudaMemcpyDeviceToHost));
  check(cudaFree(data));
  for (int i = 0; i < 3 * rounds; ++i)
    if (host[i] != i % rounds + (i >= rounds ? rounds : 0))
      return EXIT_FAILURE;
}
