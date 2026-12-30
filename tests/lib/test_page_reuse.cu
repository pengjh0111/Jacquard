#include "harness.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l2/mma/fragment.cuh"
#include <vector>

namespace {
using namespace jq;
constexpr unsigned rows = 8, columns = 64, elements = rows * columns;
constexpr unsigned pages = 257, first = 3, pitch = (pages + first) * columns;

__host__ __device__ uint16_t value(unsigned row, unsigned k) {
  return 1 + (row * 179 + k * 73) % 65535;
}

// Two independent issuers model a preissued prefix and a delegated refill.
// One consumer warp reads after every other warp has returned its credit.
// Rotate this last reader, including across the two halves of a paired item.
template <unsigned Depth, unsigned Groups>
__global__ void reuse(const uint16_t *input, unsigned preissued, unsigned count, unsigned *errors) {
  constexpr unsigned readers = Groups * threadsPerGroup;
  constexpr unsigned warps = readers / jq::warpSize;
  __shared__ l1::PagePool<Depth> pool;
  __shared__ l1::PageWindow window;
  __shared__ __align__(128) uint8_t storage[Depth * elements * sizeof(uint16_t)];
  pool.init();
  __syncthreads();
  if (!threadIdx.x)
    window = pool.template acquire<Depth>(1, Depth, true);
  __syncthreads();
  l2::mma::Pipe<Depth> pipe{window, pool.full, pool.empty, storage, elements * sizeof(uint16_t),
                            first,  count};
  auto supply = [&](uint8_t *dst, uint64_t *full, unsigned page) {
    // Replace the weight transfer by its single arrival. All activation
    // copies, zero fills and asynchronous completion arrivals are real.
    if (!(threadIdx.x % jq::warpSize))
      l0::mbar_arrive(full);
    l2::mem::GatherRows<uint16_t, rows, columns>::template issue<1>(dst, input, pitch, Dense{0},
                                                                    1 + page % rows, page, full);
  };
  unsigned warp = threadIdx.x / jq::warpSize;
  if (warp == warps)
    pipe.prime(supply, 0, preissued);
  else if (warp == warps + 1)
    pipe.feed(supply, preissued);
  else {
    unsigned lane = threadIdx.x % jq::warpSize;
    for (unsigned i = 0; i < count; ++i) {
      auto phase = window.template phase<Depth>(i);
      l0::mbar_wait_parity(pool.full + pipe.slot(i), phase);
      auto consume = [&] {
        unsigned page = first + i;
        for (unsigned j = lane; j < elements; j += jq::warpSize) {
          unsigned r = j / columns, k = j % columns;
          auto offset = r * 128 + ((k / 8) ^ r) * 16 + (k % 8) * sizeof(uint16_t);
          auto got = *reinterpret_cast<const uint16_t *>(pipe.address(i) + offset);
          auto expected = r <= page % rows ? value(r, page * columns + k) : 0;
          if (got != expected)
            atomicAdd(errors, 1u);
        }
        __syncwarp();
        pipe.template retire<Groups>(i);
      };
      bool last = warp == i % warps;
      if (!last)
        consume();
      l0::named_bar_sync(1, readers);
      if (last) {
        if (!lane && l0::mbar_test_wait_parity(pool.empty + pipe.slot(i), phase))
          atomicAdd(errors + 1, 1u);
        __syncwarp();
        consume();
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    pool.template release<Depth>(window, count);
    auto next = pool.template acquire<Depth>(1, Depth, true);
    if (!next)
      __trap();
    for (unsigned i = 0; i < Depth; ++i) {
      unsigned uses = (count + Depth - 1 - i) / Depth;
      if (next.template phase<Depth>(i) != (uses & 1u))
        atomicAdd(errors + 2, 1u);
    }
    pool.template release<Depth>(next, 0);
  }
}

template <unsigned Depth, unsigned Groups> void exercise(const uint16_t *input, unsigned *errors) {
  for (auto count : {1u, pages})
    for (auto pre : {0u, 1u, Depth}) {
      unsigned host[3]{};
      check(cudaMemset(errors, 0, sizeof(host)));
      reuse<Depth, Groups>
          <<<1, Groups * threadsPerGroup + 2 * jq::warpSize>>>(input, pre, count, errors);
      check(cudaGetLastError());
      check(cudaMemcpy(host, errors, sizeof(host), cudaMemcpyDeviceToHost));
      if (host[0] || host[1] || host[2]) {
        std::fprintf(stderr,
                     "page reuse depth=%u groups=%u pre=%u pages=%u payload=%u early=%u phase=%u\n",
                     Depth, Groups, pre, count, host[0], host[1], host[2]);
        std::exit(EXIT_FAILURE);
      }
    }
}
} // namespace

int main() {
  selectDevice();
  std::vector<uint16_t> host(rows * pitch);
  for (unsigned row = 0; row < rows; ++row)
    for (unsigned k = 0; k < pitch; ++k)
      host[row * pitch + k] = value(row, k);
  uint16_t *input;
  unsigned *errors;
  auto bytes = host.size() * sizeof(uint16_t);
  check(cudaMalloc(&input, bytes));
  check(cudaMalloc(&errors, 3 * sizeof(unsigned)));
  check(cudaMemcpy(input, host.data(), bytes, cudaMemcpyHostToDevice));
  exercise<2, 1>(input, errors);
  exercise<2, 2>(input, errors);
  exercise<3, 1>(input, errors);
  exercise<3, 2>(input, errors);
  check(cudaFree(errors));
  check(cudaFree(input));
}
