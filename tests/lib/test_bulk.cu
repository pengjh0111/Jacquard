#include "cluster.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/policy.cuh"
using namespace jq::l0;
__global__ void move(float *in, float *out) {
  __shared__ uint64_t bar;
  __shared__ uint4 a, b;
  unsigned r = cluster_rank();
  if (!threadIdx.x) {
    mbar_init(&bar, 1);
    fence_mbar_init();
    mbar_arrive_expect_tx(&bar, 16);
    prefetch_l2(in + 4 * r, 16);
    prefetch_l2_hint(in + 4 * r, 16, evict_last());
    bulk_in(&a, in + 4 * r, 16, &bar);
    mbar_wait_parity(&bar, 0);
    mbar_arrive_expect_tx(&bar, 16);
  }
  cluster_arrive();
  cluster_wait();
  if (!threadIdx.x) {
    bulk_peer(mapa(&b, 1 - r), &a, 16, mapa(&bar, 1 - r));
    mbar_wait_parity(&bar, 1);
    st_shared(&a, ld_shared(&b));
    fence_proxy_async_shared();
    float *dst = out + 8 * r;
    bulk_out(dst, &a, 16);
    bulk_commit();
    bulk_wait();
    bulk_add(dst, (float *)&a, 16);
    bulk_commit();
    bulk_wait();
    st_global(dst + 4, ld_global(dst));
    if (ld_cg((unsigned *)(dst + 4)) != __float_as_uint(*dst))
      *dst = 0;
  }
  cluster_arrive();
  cluster_wait();
}
int main() {
  selectDevice();
  Managed<float> in(8), out(16);
  for (int i = 0; i < 8; ++i)
    in.ptr[i] = i + 1;
  launchPair(move, in.ptr, out.ptr);
  for (int i = 0; i < 16; i++)
    if (out.ptr[i] != 2 * in.ptr[4 * (1 - i / 8) + i % 4])
      return 1;
}
