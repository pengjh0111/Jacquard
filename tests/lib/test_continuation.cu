#include "cluster.cuh"
#include "jq/l0/async.cuh"
#include "jq/l0/atomic.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/reduce.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include <cstring>
using namespace jq::l0;
namespace {
enum Route { Direct, Restore, HandOff, Push, Copy, Global, Bulk };
__global__ void continuation(int route, uint4 *slot, unsigned *flag, float4 *out) {
  __shared__ __align__(1024) unsigned char matrix[8192];
  __shared__ uint4 data[128], local[128];
  __shared__ uint64_t full;
  int r = cluster_rank(), wg = threadIdx.x / 128, t = threadIdx.x % 128;
  bool producer = !r && !wg;
  bool receiver = r == (route >= Push) && wg == (route == HandOff);
  if (!threadIdx.x) {
    mbar_init(&full, 1);
    fence_mbar_init();
    if (route == Push || route == Copy || route == Bulk)
      mbar_arrive_expect_tx(&full, sizeof(data));
  }
  for (int i = threadIdx.x; i < sizeof(matrix) / 4; i += blockDim.x)
    reinterpret_cast<unsigned *>(matrix)[i] = 0x3d803d80u + i;
  fence_proxy_async_shared();
  cluster_arrive();
  cluster_wait();
  jq::l2::mma::MmaStep<cutlass::bfloat16_t, 64, 1, 8> state;
  if (producer) {
    {
      state.zero();
      state.step(matrix, matrix);
    }
    if (route != Direct) {
      wgmma_wait<0>();
      state.fence();
      auto &a = state.acc[0];
      auto v = make_uint4(__float_as_uint(a[0]), __float_as_uint(a[1]), __float_as_uint(a[2]),
                          __float_as_uint(a[3]));
      if (route == Push)
        st_async(mapa(data + t, 1), v, mapa(&full, 1));
      else if (route == Global)
        st_global(slot + t, v);
      else
        st_shared((route == Copy || route == Bulk ? local : data) + t, v);
      fence_proxy_async_shared();
      named_bar_sync(1, 128);
      if (!t) {
        if (route == HandOff)
          mbar_arrive(&full);
        if (route == Copy)
          bulk_peer(mapa(data, 1), local, sizeof(data), mapa(&full, 1));
        if (route == Bulk) {
          bulk_out(slot, local, sizeof(data));
          bulk_commit();
          bulk_wait();
        }
        if (route == Global || route == Bulk)
          st_release_gpu(flag, 1);
      }
    }
  }
  if (receiver) {
    if (route != Direct) {
      if (!t) {
        if (route == Global || route == Bulk)
          while (!ld_acquire_gpu(flag)) {
          }
        if (route == Bulk)
          bulk_in(data, slot, sizeof(data), &full);
        if (route != Global && route != Restore)
          mbar_wait_parity(&full, 0);
      }
      named_bar_sync(2, 128);
      auto v = route == Global ? ld_global(slot + t) : ld_shared(data + t);
      state.acc[0][0] = __uint_as_float(v.x);
      state.acc[0][1] = __uint_as_float(v.y);
      state.acc[0][2] = __uint_as_float(v.z);
      state.acc[0][3] = __uint_as_float(v.w);
    }
    state.step(matrix, matrix);
    wgmma_wait<0>();
    state.fence();
    out[t] = make_float4(state.acc[0][0], state.acc[0][1], state.acc[0][2], state.acc[0][3]);
  }
  cluster_arrive();
  cluster_wait();
}
} // namespace
int main() {
  selectDevice();
  Managed<uint4> slot(128);
  Managed<float4> reference(128), resumed(128);
  for (int route = Direct; route <= Bulk; route++) {
    Managed<unsigned> flag(1);
    launchPair<256>(continuation, route, slot.ptr, flag.ptr,
                    route == Direct ? reference.ptr : resumed.ptr);
    if (route != Direct && std::memcmp(reference.ptr, resumed.ptr, 128 * sizeof(float4))) {
      std::fprintf(stderr, "continuation mismatch on route %d\n", route);
      return 1;
    }
  }
}
