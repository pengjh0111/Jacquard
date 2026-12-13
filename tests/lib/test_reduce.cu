#include "cluster.cuh"
#include "jq/l0/reduce.cuh"
using namespace jq::l0;
__global__ void sum(float *out, unsigned *flags) {
  __shared__ float scalar;
  if (!threadIdx.x)
    scalar = 0;
  cluster_arrive();
  cluster_wait();
  red_cluster(mapa(&scalar, 0), 1.25f);
  red_vector(out, make_float4(1, 2, 3, 4));
  auto old = atom_add_relaxed_gpu(flags, 1);
  st_release_gpu(flags + 1 + old, old + 5);
  cluster_arrive();
  cluster_wait();
  if (!threadIdx.x && !cluster_rank())
    out[4] = scalar;
}
int main() {
  selectDevice();
  Managed<float> out(5);
  Managed<unsigned> flags(65);
  launchPair(sum, out.ptr, flags.ptr);
  for (int i = 0; i < 64; ++i)
    if (flags.ptr[i + 1] != i + 5)
      return 1;
  for (int i = 0; i < 4; ++i)
    if (out.ptr[i] != 64 * (i + 1))
      return 1;
  return flags.ptr[0] != 64 || out.ptr[4] != 80;
}
