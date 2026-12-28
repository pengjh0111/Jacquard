#include <cstdio>
#include <cuda/atomic>
__global__ void transfer(unsigned *out) {
  __shared__ unsigned flag, payload;
  using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
  if (threadIdx.x == 0)
    flag = 0;
  __syncthreads();
  if (threadIdx.x == 0) {
    payload = 3947;
    Ref(flag).store(1, cuda::memory_order_release);
  }
  if (threadIdx.x == warpSize) {
    while (!Ref(flag).load(cuda::memory_order_acquire)) {
    }
    *out = payload;
  }
}
int main() {
  unsigned *device, out = 0;
  if (cudaMalloc(&device, sizeof(unsigned)))
    return 2;
  transfer<<<1, 64>>>(device);
  if (cudaMemcpy(&out, device, sizeof(unsigned), cudaMemcpyDeviceToHost))
    return 3;
  cudaFree(device);
  printf("read %u\n", out);
  return out != 3947;
}
