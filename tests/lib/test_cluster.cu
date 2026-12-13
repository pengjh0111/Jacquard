#include "cluster.cuh"
using namespace jq::l0;
__global__ void exchange(unsigned *out) {
  __shared__ uint4 slot;
  unsigned rank = cluster_rank();
  if (!threadIdx.x)
    slot = make_uint4(rank, sm_id(), sm_id_limit(), cluster_id());
  cluster_arrive();
  cluster_wait();
  auto v = ld_cluster(mapa(&slot, 1 - rank));
  if (!threadIdx.x)
    out[blockIdx.x] = rank == blockIdx.x && v.x == 1 - rank && v.y != sm_id() && v.y < v.z && !v.w;
  cluster_arrive();
  cluster_wait();
}
int main() {
  selectDevice();
  Managed<unsigned> out(2);
  launchPair(exchange, out.ptr);
  return !(out.ptr[0] && out.ptr[1]);
}
