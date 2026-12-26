#include "harness.cuh"
#include "jq/l1/page_pool.cuh"

namespace {
__global__ void contend() {
  __shared__ jq::l1::PagePool<18> pool;
  __shared__ unsigned used;
  pool.init();
  if (!threadIdx.x)
    used = 0;
  __syncthreads();
  if (!threadIdx.x) {
    auto ordinary = pool.acquire<3>(3, 6, false);
    auto before = pool.freeUnits;
    if (!ordinary || ordinary.base < 6 || pool.acquire<3>(2, 6, false) || before != pool.freeUnits)
      __trap();
    auto first = pool.acquire<3>(2, 6, true);
    if (!first || first.base)
      __trap();
    pool.release<3>(ordinary, 0);
    pool.release<3>(first, 0);
  }
  __syncthreads();
  if (!(threadIdx.x % jq::warpSize)) {
    unsigned id = threadIdx.x / jq::warpSize;
    for (unsigned r = 0; r < 100; ++r) {
      unsigned stride = 1 + ((id + r) & 1);
      auto w = pool.acquire<3>(stride, 6, id == r % 12);
      while (!w)
        w = pool.acquire<3>(stride, 6, id == r % 12);
      unsigned bits = ((1u << (3 * stride)) - 1) << w.base;
      if ((atomicOr(&used, bits) & bits) || (id != r % 12 && w.base < 6))
        __trap();
      __nanosleep(clock() % 333);
      if ((atomicAnd(&used, ~bits) & bits) != bits)
        __trap();
      pool.release<3>(w, 0);
    }
  }
  __syncthreads();
  if (used || pool.freeUnits != pool.mask(18))
    __trap();
}
// Rotate a complete two-frame pool. One application thread models the
// unique control owner. The barriers themselves advance on the GPU.
template <unsigned D, unsigned Stride> __global__ void rotate() {
  __shared__ jq::l1::PagePool<48> pool;
  pool.init();
  __syncthreads();
  if (threadIdx.x)
    return;
  constexpr unsigned span = 24;
  static_assert(D * Stride == span);
  auto a = pool.acquire<D>(Stride, span, true);
  auto b = pool.acquire<D>(Stride, span, false);
  if (!a || a.base || !b || b.base != span || pool.freeUnits)
    __trap();
  // Finishing B first cannot move a ticket past A. With neither window
  // physically returned the allocator must reject even the oldest request.
  if (pool.acquire<D>(Stride, span, true))
    __trap();
  for (unsigned gen = 0; gen < 257; ++gen) {
    auto old = (gen & 1) ? b : a;
    unsigned pages = 1 + gen % (D * 3);
    for (unsigned page = 0; page < pages; ++page) {
      auto j = old.slot(page % D);
      jq::l0::mbar_arrive_count<jq::warpSize + 1>(pool.full + j);
      jq::l0::mbar_wait_parity(pool.full + j, old.template phase<D>(page));
      jq::l0::mbar_arrive_count<2 * jq::warpsPerGroup>(pool.empty + j);
      jq::l0::mbar_wait_parity(pool.empty + j, old.template phase<D>(page));
    }
    pool.release<D>(old, pages);
    if (!(gen & 1) && pool.acquire<D>(Stride, span, false))
      __trap();
    auto cancelled = pool.acquire<D>(Stride, span, true);
    if (!cancelled || cancelled.base != old.base)
      __trap();
    pool.release<D>(cancelled, 0);
    auto next = pool.acquire<D>(Stride, span, true);
    if (!next || next.base != old.base || next.phases != cancelled.phases)
      __trap();
    for (unsigned j = 0; j < D; ++j) {
      unsigned uses = (pages + D - 1 - j) / D;
      if (next.template phase<D>(j) != (old.template phase<D>(j) ^ (uses & 1)))
        __trap();
    }
    ((gen & 1) ? b : a) = next;
  }
  pool.release<D>(a, 0);
  pool.release<D>(b, 0);
  if (pool.freeUnits != pool.mask(48))
    __trap();
}
} // namespace
int main() {
  selectDevice();
  rotate<3, 8><<<1, 32>>>();
  rotate<2, 12><<<1, 32>>>();
  contend<<<1, 12 * jq::warpSize>>>();
  check(cudaDeviceSynchronize());
}
