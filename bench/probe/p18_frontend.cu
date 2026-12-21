#include "common/probe.cuh"
#include "jq/common/types.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include <cuda/atomic>

namespace {
using namespace probe;
constexpr unsigned bytes = 32 * KiB;
// A volatile dependency chain prevents the assembler from deleting or
// folding the operations. Both visits use the same code addresses.
template <int N> __device__ __noinline__ unsigned linear(unsigned x, unsigned factor) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("mad.lo.u32 %0,%0,%1,1;" : "+r"(x) : "r"(factor));
  return x;
}
template <int N>
__global__ void frontend(const uint8_t *pages, unsigned blocks, unsigned *target, Tick *samples,
                         int op, int loaded) {
  extern __shared__ __align__(1024) uint8_t sm[];
  if (loaded && threadIdx.x == 0) {
    auto *bar = reinterpret_cast<Tick *>(sm + 4 * bytes);
    for (int i = 0; i < 4; ++i)
      mbar_init(bar + i, 1);
    fence_mbar_init();
    for (unsigned i = 0;; ++i) {
      auto j = i % 4;
      if (i >= 4)
        mbar_wait_parity(bar + j, (i / 4 - 1) & 1);
      if (i % 32 == 0 && ld_acquire_gpu(target + 1)) {
        for (int k = 1; k <= 3; ++k)
          if (i >= 4)
            mbar_wait_parity(bar + k, (i / 4 - 1) & 1);
        break;
      }
      mbar_arrive_expect_tx(bar + j, bytes);
      bulk_in(sm + j * bytes, pages + size_t(blockIdx.x * blocks + i % blocks) * bytes, bytes,
              bar + j);
    }
  }
  if (blockIdx.x || threadIdx.x < jq::warpSize)
    return;
  delay_ns(8000);
  unsigned x = threadIdx.x;
  if constexpr (N) {
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
      auto start = globaltimer_ns();
      x = linear<N>(x, blocks);
      asm volatile("" ::"r"(x) : "memory");
      auto end = globaltimer_ns();
      if (threadIdx.x == jq::warpSize)
        samples[j] = end - start;
    }
  } else if (threadIdx.x == jq::warpSize) {
    x = 0;
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ref(*target);
    auto start = globaltimer_ns();
#pragma unroll 1
    for (int i = 0; i < 128; i++) {
      switch (op) {
      case 0:
        x = ld_acquire_gpu(target + (x & 2));
        break;
      case 1:
        ref.compare_exchange_strong(x, x, cuda::memory_order_acq_rel);
        break;
      case 2:
        red_add_relaxed_gpu(target, 1);
        break;
      case 3:
        fence_acq_rel_gpu();
        break;
      case 4:
        red_add_relaxed_gpu(target, 1);
        fence_acq_rel_gpu();
        break;
      }
    }
    asm volatile("" ::"r"(x) : "memory");
    samples[0] = globaltimer_ns() - start;
  }
  if (threadIdx.x == jq::warpSize) {
    target[2] = x;
    atomicExch(target + 1, 1u);
  }
}
template <int N> void run(Device &d, uint8_t *data, unsigned blocks, int load, int op) {
  Buffer<Tick> sample(2);
  Buffer<unsigned> state(3);
  int alloc = std::max(d.one, int(4 * bytes + 1024));
  opt_in(frontend<N>, alloc);
  Samples first, second, delta;
  for (int i = -3; i < d.reps; ++i) {
    state.zero();
    sample.zero();
    d.l2_flush();
    check(Launch(load ? d.sms : 1, 64, alloc, 0, true)
              .launch(frontend<N>, data, blocks, state.p, sample.p, op, load));
    auto a = sample.read();
    if (i < 0)
      continue;
    first.push_back(double(a[0]) / (N ? 1 : 128));
    second.push_back(a[1]);
    delta.push_back(double(a[0]) - double(a[1]));
  }
  Json()
      .add("kib", N * 16 / KiB)
      .add("load", load)
      .add("op", op)
      .add("first", first)
      .add("second", second)
      .add("delta", stats(delta))
      .print();
}
} // namespace
int main(int argc, char **argv) {
  Args a("reps=50");
  Device d(0, a);
  unsigned blocks = 128;
  Buffer<uint8_t> memory(size_t(d.sms) * bytes * blocks);
  flush<<<4 * d.sms, 256>>>(reinterpret_cast<uint4 *>(memory.p), memory.n / 16);
  for (int load : {0, 1}) {
    if (argc > 1 && string(argv[1]) == "operations") {
      for (int op = 0; op < 5; ++op)
        run<0>(d, memory.p, blocks, load, op);
    } else {
      run<256>(d, memory.p, blocks, load, -1);
      run<1024>(d, memory.p, blocks, load, -1);
      run<4096>(d, memory.p, blocks, load, -1);
      run<16384>(d, memory.p, blocks, load, -1);
    }
  }
}
