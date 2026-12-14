#include "harness.cuh"
#include "jq/l1/commands.cuh"
using namespace jq::l1;

__global__ void run(unsigned *out) {
  __shared__ Command commands[2];
  __shared__ Fill fills[2];
  __shared__ unsigned tail[2], ack;
  if (!threadIdx.x)
    tail[0] = tail[1] = ack = 0;
  __syncthreads();
  CommandQueue q{{commands, tail}};
  FillQueue f{{fills, tail + 1}};
  CommandQueue::Tail done(ack);
  if (!threadIdx.x) {
    for (unsigned i = 0; i < 2; ++i) {
      while (done.load(cuda::memory_order_acquire) != i) {
      }
      Command cmd{};
      cmd.opcode = i + 1;
      cmd.notify = 10 * i;
      q.publish(q.next(), cmd);
      f.publish(f.next(), {uint16_t(i), 1, 2});
    }
  } else if (threadIdx.x == 32) {
    for (unsigned i = 0; i < 2; ++i) {
      auto item = f.get(i);
      auto cmd = q.get(item.command);
      out[i] = cmd.notify + cmd.opcode + item.policy;
      done.store(i + 1, cuda::memory_order_release);
    }
  }
}
int main() {
  selectDevice();
  unsigned *data, host[2];
  check(cudaMalloc(&data, sizeof(host)));
  run<<<1, 64>>>(data);
  check(cudaMemcpy(host, data, sizeof(host), cudaMemcpyDeviceToHost));
  check(cudaFree(data));
  return host[0] != 3 || host[1] != 14;
}
