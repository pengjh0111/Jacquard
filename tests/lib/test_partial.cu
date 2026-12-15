#include "cluster.cuh"
#include "jq/l2/xform/partial.cuh"
using namespace jq;
__global__ void sum(float *slots, uint32_t *done, float *out) {
  __shared__ l1::Signals gates[3];
  __shared__ __align__(16) float tmp[3 * threadsPerGroup * 4];
  int wg = threadIdx.x / threadsPerGroup;
  if (threadIdx.x % threadsPerGroup == 0)
    gates[wg].init();
  l0::fence_mbar_init();
  __syncthreads();
  l2::ctrl::Division d{{0, 1, 3, 8, 8, 3, 1, 0, 0, 0, 0, 1, 0}, 1, 1};
  __shared__ int bounds[4];
  if (threadIdx.x < 4)
    bounds[threadIdx.x] = threadIdx.x;
  __syncthreads();
  d.boundaries = bounds;
  l1::Command cmd{};
  cmd.flags = wg == 0 ? l1::First : wg == 2 ? l1::Last : 0;
  cmd.page = wg;
  cmd.pages = 1;
  float acc[1][4];
  for (auto &v : acc[0])
    v = wg == 0 ? -1e20f : wg == 1 ? 1.f : 1e20f;
  l2::xform::Partial part{slots, tmp, gates, {done}, 0, 4 * threadsPerGroup, 0, wg};
  if (part.merge(d, 0, cmd, acc))
    for (int i = 0; i < 4; ++i)
      out[(threadIdx.x % threadsPerGroup) * 4 + i] = acc[0][i];
}
int main() {
  selectDevice();
  Managed<float> out(4 * threadsPerGroup);
  for (int trial = 0; trial < 5; ++trial) {
    check(cudaMemset(out.ptr, 0, sizeof(float) * 4 * threadsPerGroup));
    sum<<<1, 3 * threadsPerGroup>>>(nullptr, nullptr, out.ptr);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 4 * threadsPerGroup; ++i)
      if (out.ptr[i] != 1.f)
        return EXIT_FAILURE;
  }
}
