#include "common/probe.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l1/reconfigure.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"

using namespace probe;
namespace {
using T = cutlass::bfloat16_t;
constexpr int groups = 3, threads = groups * jq::threadsPerGroup;
constexpr int rows = 64, panel = jq::swizzleSpanBytes / sizeof(T), wide = 256, narrow = 128;
constexpr int low = JQ_LOW, medium = JQ_MEDIUM, high = JQ_HIGH;
struct Mode {
  int caps[groups];
};

template <int N> __device__ __forceinline__ void chain(T *tile, float *result, int pages) {
  jq::l2::mma::MmaStep<T, rows, 1, N> state;
  state.zero();
#pragma unroll 1
  for (int i = 0; i < pages; ++i) {
    state.step(tile, tile + rows * panel);
    wgmma_wait<1>();
    state.fence();
  }
  wgmma_wait<0>();
  state.fence();
  jq::l2::xform::EpiStoreF32<rows, N>::run(state.acc[0], 0, result, rows, jq::Dense{0}, N, 0, rows);
}

constexpr int barrier = 1;
constexpr int warps = groups * jq::warpsPerGroup;
struct Interval {
  Tick begin, end;
};
template <int Cap>
__device__ __forceinline__ void stream(T *tile, float *out, int pages, Interval *times) {
  auto begin = globaltimer_ns();
  jq::l1::reconfigure<medium, Cap, barrier, threads>();
  auto end = globaltimer_ns();
  if (threadIdx.x % warpSize == 0)
    times[0] = {begin, end};
  if constexpr (Cap == high)
    chain<wide>(tile, out, pages);
  begin = globaltimer_ns();
  jq::l1::reconfigure<Cap, medium, barrier, threads>();
  end = globaltimer_ns();
  if (threadIdx.x % warpSize == 0)
    times[warps] = {begin, end};
}

extern "C" __global__ __launch_bounds__(threads, 1) void alternate(Mode a, int rounds, int pages,
                                                                   Interval *samples,
                                                                   float *outputs) {
  extern __shared__ __align__(1024) T tile[];
  for (int j = threadIdx.x; j < (rows + wide) * panel; j += threads)
    tile[j] = T(float(1 + j / panel % 7));
  fence_proxy_async_shared();
  __syncthreads();
  int group = threadIdx.x / jq::threadsPerGroup;
#pragma unroll 1
  for (int round = 0; round < rounds; round += 2) {
    float *out = outputs + (round * groups + group) * rows * wide;
    auto *times = samples + round * warps + threadIdx.x / warpSize;
    if (a.caps[group] == low)
      stream<low>(tile, out, pages, times);
    else
      stream<high>(tile, out, pages, times);
    chain<narrow>(tile, out + groups * rows * wide, pages);
  }
}

Json probeModes(Device &d, int rounds, int pages) {
  if (rounds < 4 || rounds > 256 || rounds % 2 || pages < 2 || pages > 128)
    throw std::runtime_error("expected even rounds in [4,256] and pages in [2,128]");
  Mode a{{low, high, high}};
  constexpr int bytes = (rows + wide) * panel * sizeof(T);
  if (medium * threads > d.prop.regsPerMultiprocessor || low + 2 * high > 3 * medium)
    throw std::runtime_error("register allocation exceeds launch pool");
  Buffer<Interval> samples(rounds * warps);
  Buffer<float> result(rounds * groups * rows * wide);
  opt_in(alternate, bytes);
  Launch launch(1, threads, bytes);
  Samples ab, ba, drainAB, drainBA;
  int mismatches = 0;
  d.measure([&] { check(launch.launch(alternate, a, rounds, pages, samples.p, result.p)); },
            [&] { result.zero(); },
            [&](int) {
              auto ns = samples.read();
              auto output = result.read();
              for (int r = 0; r < rounds; ++r) {
                Tick first = ~Tick(0), last = 0, end = 0;
                for (int w = 0; w < warps; ++w) {
                  auto interval = ns[r * warps + w];
                  first = std::min(first, interval.begin);
                  last = std::max(last, interval.begin);
                  end = std::max(end, interval.end);
                }
                (r & 1 ? ab : ba).push_back(end - last);
                (r & 1 ? drainAB : drainBA).push_back(last - first);
                for (int g = 0; g < groups; ++g) {
                  int n = r & 1 ? narrow : (a.caps[g] == high ? wide : 0);
                  for (int col = 0; col < wide; ++col)
                    for (int row = 0; row < rows; ++row) {
                      int expect =
                          col < n ? (1 + row % 7) * (1 + (rows + col) % 7) * panel * pages : 0;
                      mismatches += output[((r * groups + g) * wide + col) * rows + row] != expect;
                    }
                }
              }
            });
  return Json()
      .add("rounds", rounds)
      .add("pages", pages)
      .add("mismatches", mismatches)
      .add("a_to_b_ns", ab)
      .add("b_to_a_ns", ba)
      .add("drain_a_to_b_ns", drainAB)
      .add("drain_b_to_a_ns", drainBA);
}
} // namespace

int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    handle([&](Args &args) { return probeModes(d, args.num("rounds", 32), args.num("pages", 8)); });
  });
}
