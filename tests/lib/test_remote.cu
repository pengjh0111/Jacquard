#include "cluster.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/remote.cuh"
using namespace jq::l0;
__global__ void signal(unsigned *out) {
  __shared__ uint64_t bar;
  if (!threadIdx.x) {
    mbar_init(&bar, 1);
    fence_mbar_init();
  }
  cluster_arrive();
  cluster_wait();
  for (unsigned i = 0; i < 16; i++) {
    if (!threadIdx.x) {
      remote_arrive(mapa(&bar, 1 - cluster_rank()));
      while (!cluster_try_wait(&bar, i % 2)) {
      }
      out[cluster_rank()]++;
    }
    cluster_arrive();
    cluster_wait();
  }
  cluster_arrive();
  cluster_wait();
}
int main() {
  selectDevice();
  Managed<unsigned> out(2);
  launchPair(signal, out.ptr);
  return out.ptr[0] != 16 || out.ptr[1] != 16;
}
