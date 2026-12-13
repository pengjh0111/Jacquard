#include "cluster.cuh"
#include "jq/l0/async.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/mbarrier.cuh"
using namespace jq::l0;
__global__ void send(unsigned *out) {
  __shared__ uint64_t bar;
  __shared__ uint4 data;
  __shared__ unsigned count;
  auto peer = 1 - cluster_rank();
  if (!threadIdx.x) {
    count = 3;
    fence_proxy_async_shared();
    mbar_init(&bar, 1);
    fence_mbar_init();
    mbar_arrive_expect_tx(&bar, 20);
  }
  cluster_arrive();
  cluster_wait();
  if (!threadIdx.x) {
    auto addr = mapa(&bar, peer);
    st_async(mapa(&data, peer), make_uint4(1, 2, 3, cluster_rank()), addr);
    red_async_inc(mapa(&count, peer), 10, addr);
    mbar_wait_parity(&bar, 0);
    out[cluster_rank()] = count == 4 && data.x == 1 && data.y == 2 && data.z == 3 && data.w == peer;
  }
  cluster_arrive();
  cluster_wait();
}
int main() {
  selectDevice();
  Managed<unsigned> out(2);
  launchPair(send, out.ptr);
  return !(out.ptr[0] && out.ptr[1]);
}
