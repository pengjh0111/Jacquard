#include "cluster.cuh"
#include "jq/l1/state_transfer.cuh"
#include <bit>

using namespace jq::l1;
constexpr int states = 2, fragment = 8, group = jq::threadsPerGroup;
constexpr int count = states * fragment * group;
template <Channel C> __global__ void exchange(float *slot, float *result, unsigned *counter) {
  __shared__ __align__(16) float shared[count];
  __shared__ Signals gates[2];
  int rank = jq::l0::cluster_rank(), wg = threadIdx.x / group, tid = threadIdx.x % group;
  if (!tid)
    gates[wg].init();
  jq::l0::fence_mbar_init();
  jq::l0::fence_proxy_async_shared();
  jq::l0::cluster_arrive();
  jq::l0::cluster_wait();
  bool send = !rank && !wg;
  bool recv = rank == (C == Channel::cta ? 0 : 1) && wg == 1;
  if (send || recv) {
    using Move = StateTransfer<C>;
    Transfer t{
        C == Channel::global ? slot : shared, gates, gates + 1, {counter}, 0, 1 - rank, wg + 1};
    float values[states][fragment]{};
    if (send) {
      for (int s = 0; s < states; ++s)
        for (int i = 0; i < fragment; ++i)
          values[s][i] = float((s * fragment + i) * group + tid) - 301.25f;
      Move::send(t, values);
    } else {
      Move::recv_add(t, values, 0);
      Move::release(t);
      for (int s = 0; s < states; ++s)
        for (int i = 0; i < fragment; ++i)
          result[(s * fragment + i) * group + tid] = values[s][i];
    }
  }
  jq::l0::cluster_arrive();
  jq::l0::cluster_wait();
}
int main() {
  selectDevice();
  Managed<float> slot(count), result(count);
  Managed<unsigned> counter(1);
  for (int i = 0; i < 3; ++i)
    for (auto fn :
         {exchange<Channel::cta>, exchange<Channel::cluster>, exchange<Channel::global>}) {
      check(cudaMemset(result.ptr, 0, count * sizeof(float)));
      check(cudaMemset(counter.ptr, 0, sizeof(unsigned)));
      launchPair<2 * group>(fn, slot.ptr, result.ptr, counter.ptr);
      for (int j = 0; j < count; ++j)
        if (std::bit_cast<unsigned>(result.ptr[j]) != std::bit_cast<unsigned>(float(j) - 301.25f))
          return EXIT_FAILURE;
    }
}
