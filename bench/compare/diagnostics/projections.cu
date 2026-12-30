// Isolated projection diagnostics. All levels use the installed tile and page protocol.
#include "jq/l2/ctrl/expert.cuh"
#include <cstring>
#include <cuda/atomic>

namespace {
using T = cutlass::bfloat16_t;
using namespace jq::l2;
using Counter = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
constexpr unsigned depth = 3, frames = 2;
struct Problem {
  const CUtensorMap *maps;
  T *hidden, *slots;
  const float *scores;
  unsigned *completion;
  unsigned m, h, i, operation;
};

struct Storage {
  jq::l1::PagePool<frames * depth> pool;
  jq::l1::PageWindow window[frames];
};
template <unsigned N> using Shape = mma::Tile<T, N, 1, 64, N == 128>;

template <unsigned N, bool Up, bool Dot> struct Projection {
  using Tile = Shape<N>;
  static constexpr unsigned live = Dot ? 1 : Tile::tokens;
  Problem d;
  unsigned tiles, tasks, k;
  __host__ __device__ Projection(Problem d)
      : d(d), tiles((Up ? 2 * d.i : d.h) / Tile::rows), tasks(tiles * ((d.m + live - 1) / live)),
        k(Up ? d.h : d.i) {}
  __device__ auto source(unsigned task) const {
    unsigned first = task / tiles * live, len = min(live, d.m - first);
    return typename Tile::template Supply<mma::Input::dense, jq::Dense>{
        d.maps + unsigned(!Up),
        nullptr,
        d.maps + 2 + 2 * unsigned(!Up) + unsigned(len != Tile::tokens),
        jq::Dense{int(first)},
        task % tiles * Tile::rows,
        first,
        len,
        k};
  }
  __device__ __forceinline__ void finish(typename Tile::Math &math, unsigned task) const {
    unsigned first = task / tiles * live, len = min(live, d.m - first);
    jq::Dense rows{int(first)};
    if constexpr (N == 128) {
      if constexpr (Up)
        xform::TokenM<T, N>::finish(math.acc[0], d.hidden, d.i, rows, len, task % tiles);
      else
        xform::TokenM<T, N>::store(math.acc[0], d.slots, d.h, rows, len, task % tiles, d.scores);
    } else {
      if constexpr (Up)
        xform::EpiSwiGLUStore<T, 64, N>::finish(math.acc, d.hidden, d.i, rows, len, task % tiles);
      else
        xform::EpiWeightedSlot<64, 1, N>::run(math.acc, rows, len, task % tiles, d.scores, d.slots,
                                              d.h);
    }
  }
  // Both launch shapes run exactly this full reduction and epilogue.
  __device__ __forceinline__ void run(const mma::Pipe<depth> &pipe, unsigned task,
                                      bool primed) const {
    typename Tile::Math math;
    pipe.template run<Tile, 1, false, false, Dot>(math, source(task), unsigned(primed));
    finish(math, task);
  }
};

template <unsigned N, bool Up, bool Dot>
__device__ __forceinline__ void execute(Problem d, Storage &state, uint8_t *pages) {
  using Tile = Shape<N>;
  Projection<N, Up, Dot> p(d);
  bool connected = d.operation == 2;
  unsigned it = 0;
  bool pending = false;
  auto reserve = [&](unsigned slot) {
    if (!threadIdx.x) {
      state.window[slot] = state.pool.template acquire<depth>(1, 0, true);
      if (!state.window[slot])
        __trap();
    }
    __syncthreads();
  };
  auto pipe = [&](unsigned slot) {
    return mma::Pipe<depth>{
        state.window[slot], state.pool.full, state.pool.empty, pages, Tile::pageBytes, 0, p.k / 64};
  };
  for (unsigned task = blockIdx.x; task < p.tasks; task += gridDim.x, ++it) {
    unsigned band = task / p.tiles;
    auto produced = Counter(d.completion[2 * band]);
    if constexpr (!Up) {
      // A producer has no dependency on any consumer. All CTAs finish their own
      // Up work before waiting here, and the cooperative grid fits concurrently.
      if (connected) {
        if (!threadIdx.x)
          while (produced.load(cuda::memory_order_acquire) != 2 * d.i / Tile::rows) {
          }
        __syncthreads();
      }
    }
    unsigned slot = it % frames;
    if (!pending)
      reserve(slot);
    bool prime = (d.operation == 3 || d.operation == 4) && task + gridDim.x < p.tasks;
    if (prime) {
      unsigned next = (it + 1) % frames;
      reserve(next);
      if (threadIdx.x < jq::warpSize)
        pipe(next).prime(p.source(task + gridDim.x), 0, 1);
    }
    p.run(pipe(slot), task, pending);
    if constexpr (Up) {
      if (connected)
        asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    __syncthreads();
    if (!threadIdx.x) {
      state.pool.template release<depth>(state.window[slot], p.k / 64);
      if (connected) {
        if constexpr (Up)
          produced.fetch_add(1, cuda::memory_order_acq_rel);
        else {
          auto consumed = Counter(d.completion[2 * band + 1]);
          if (consumed.fetch_add(1, cuda::memory_order_acq_rel) + 1 == p.tiles) {
            produced.store(0, cuda::memory_order_release);
            consumed.store(0, cuda::memory_order_release);
          }
        }
      }
    }
    __syncthreads();
    pending = prime;
  }
}

template <unsigned N, bool Dot> __global__ void project(Problem d) {
  __shared__ Storage state;
  extern __shared__ __align__(1024) uint8_t pages[];
  state.pool.init();
  __syncthreads();
  if (d.operation == 0 || d.operation == 2 || d.operation == 3)
    execute<N, true, Dot>(d, state, pages);
  if (d.operation == 1 || d.operation == 2 || d.operation == 4)
    execute<N, false, Dot>(d, state, pages);
}

// One CTA per task. No cursor, frame allocation or lookahead. A second
// launch of the very same image reserves the ring's two-frame budget.
template <unsigned N, bool Dot> __global__ void standalone(Problem d) {
  __shared__ jq::l1::PagePool<depth> pool;
  extern __shared__ __align__(1024) uint8_t pages[];
  pool.init();
  __syncthreads();
  auto once = [&]<bool Up>() {
    Projection<N, Up, Dot> p(d);
    mma::Pipe<depth> pipe{{0, 1, 0},           pool.full, pool.empty, pages,
                          Shape<N>::pageBytes, 0,         p.k / 64};
    p.run(pipe, blockIdx.x, false);
  };
  if (d.operation == 0)
    once.template operator()<true>();
  else
    once.template operator()<false>();
}

template <unsigned N, bool Dot = false>
int configure(Problem &d, unsigned grid, int *info, cudaStream_t stream) {
  constexpr auto window = depth * Shape<N>::pageBytes;
  const bool single = d.operation >= 5;
  unsigned bytes = (single && d.operation < 7 ? 1 : frames) * window;
  auto func = single ? standalone<N, Dot> : project<N, Dot>;
  if (single)
    d.operation = (d.operation - 5) % 2;
  if (info) {
    int active;
    auto status =
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, frames * window);
    if (status != cudaSuccess)
      return status;
    status =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, func, jq::threadsPerGroup, bytes);
    if (status != cudaSuccess)
      return status;
    cudaFuncAttributes attr;
    status = cudaFuncGetAttributes(&attr, func);
    if (status != cudaSuccess)
      return status;
    info[0] = active;
    info[1] = attr.numRegs;
    info[2] = attr.sharedSizeBytes;
    info[3] = bytes;
    info[4] = attr.localSizeBytes;
    return active > 0 ? 0 : -2;
  }
  if (!grid)
    return -3;
  if (single) {
    unsigned tasks =
        d.operation ? Projection<N, false, Dot>(d).tasks : Projection<N, true, Dot>(d).tasks;
    if (grid != tasks)
      return -5;
    standalone<N, Dot><<<grid, jq::threadsPerGroup, bytes, stream>>>(d);
    return cudaGetLastError();
  }
  if (d.operation == 2) {
    void *args[] = {&d};
    return cudaLaunchCooperativeKernel((void *)func, grid, jq::threadsPerGroup, args, bytes,
                                       stream);
  }
  project<N, Dot><<<grid, jq::threadsPerGroup, bytes, stream>>>(d);
  return cudaGetLastError();
}
} // namespace

extern "C" int encode_host(void *ptr, unsigned char *maps, unsigned index, unsigned rows,
                           unsigned k, unsigned height) {
  alignas(64) CUtensorMap map;
  cuuint64_t dimensions[]{k, rows}, strides[]{k * sizeof(T)};
  cuuint32_t box[]{64, height}, step[]{1, 1};
  auto code =
      cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dimensions, strides,
                             box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (code != CUDA_SUCCESS)
    return int(code);
  static_assert(sizeof(map) == 128);
  std::memcpy(maps + index * sizeof(map), &map, sizeof(map));
  return 0;
}

extern "C" int launch(const CUtensorMap *maps, T *hidden, T *slots, const float *scores,
                      unsigned *completion, cudaStream_t stream, unsigned m, unsigned h, unsigned i,
                      unsigned op, unsigned width, unsigned grid, int *info) {
  if (!m || !h || !i || h % 128 || i % 64 || op > 8)
    return -1;
  Problem d{maps, hidden, slots, scores, completion, m, h, i, op};
  switch (width) {
  case 1:
    return configure<8, true>(d, grid, info, stream);
  case 8:
    return configure<8>(d, grid, info, stream);
  case 16:
    return configure<16>(d, grid, info, stream);
  case 32:
    return configure<32>(d, grid, info, stream);
  case 128:
    return configure<128>(d, grid, info, stream);
  default:
    return -4;
  }
}
