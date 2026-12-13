#include "cluster.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/wgmma.cuh"
#include "jq/l1/swizzle.cuh"

using namespace jq::l0;
using T = cutlass::bfloat16_t;
__device__ unsigned pair(int r, int k) {
  union {
    T v[2];
    unsigned bits;
  } p{{T(r + k), T(r + k + 1)}};
  return p.bits;
}
__global__ void product(float4 *out) {
  __shared__ __align__(1024) unsigned char b[1024];
  __shared__ float4 state[128];
  int t = threadIdx.x;
  for (int i = t; i < 8 * 16; i += 128) {
    int k = i % 16;
    reinterpret_cast<T *>(b + jq::sw128_offset(i / 16, k / 8))[k % 8] = T(k + 1);
  }
  fence_proxy_async_shared();
  __syncthreads();
  int r = (t / 32) * 16 + (t % 32) / 4, k = t % 4 * 2;
  auto a = make_uint4(pair(r, k), pair(r + 8, k), pair(r, k + 8), pair(r + 8, k + 8));
  float acc[4];
  for (int i = 0; i < 2; i++) {
    wgmma_fence();
    wgmma_rs<T, 8>(a, desc_sw128_kmajor(b), acc, i != 0);
    wgmma_commit();
    wgmma_wait<0>();
    for (float &f : acc)
      cute::warpgroup_fence_operand(f);
    state[t] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    auto v = state[t ^ 1];
    acc[0] = v.x;
    acc[1] = v.y;
    acc[2] = v.z;
    acc[3] = v.w;
    __syncthreads();
  }
  out[t] = state[t];
}
int main() {
  selectDevice();
  Managed<float4> out(128);
  product<<<1, 128>>>(out.ptr);
  check(cudaDeviceSynchronize());
  for (int t = 0; t < 128; t++)
    for (int j = 0; j < 4; j++) {
      int r = t / 32 * 16 + t % 32 / 4 + j / 2 * 8;
      float expected = 0;
      for (int k = 0; k < 16; k++)
        expected += 2 * (r + k) * (k + 1);
      if (reinterpret_cast<float *>(out.ptr)[4 * t + j] != expected)
        return 1;
    }
}
