#include "common/probe.cuh"
#include "jq/l2/mma/fragment.cuh"

using namespace probe;
namespace {
using namespace jq::l2::mma;
using T = cutlass::bfloat16_t;
constexpr unsigned segment = 8;
struct Sample {
  Tick start, end;
};
struct Experiment {
  const CUtensorMap *w, *x;
  const T *activation;
  const unsigned *pairs;
  Sample *log;
  float *sink;
  unsigned pages, pre, delegate, source;
  unsigned chainMask, feedMask, preMask;
};
template <class Shape, unsigned Depth, unsigned K>
__global__ void fragment(const __grid_constant__ Experiment p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ jq::l1::PagePool<2 * Depth> pool;
  __shared__ jq::l1::PageWindow window[2];
  __shared__ uint64_t residentFull;
  pool.init();
  if (!threadIdx.x)
    jq::l0::mbar_init(&residentFull, jq::warpSize * segment);
  jq::l0::fence_mbar_init();
  __syncthreads();
  if (!threadIdx.x) {
    window[0] = pool.template acquire<Depth>(1, Depth, true);
    window[1] = pool.template acquire<Depth>(1, Depth, false);
  }
  __syncthreads();
  unsigned g = threadIdx.x / jq::threadsPerGroup;
  unsigned bit = 1u << g;
  unsigned half = __popc(p.chainMask & (bit - 1));
  bool supplier = p.delegate && (p.feedMask & bit);
  bool leader = threadIdx.x % jq::threadsPerGroup < jq::warpSize;
  unsigned row = blockIdx.x * Shape::rows;
  auto supply = [&](uint8_t *dst, uint64_t *bar, unsigned page) {
    auto emit = [&]<Input I>() {
      typename Shape::template Supply<I, jq::CsrTokens> src{
          p.w, p.activation, p.x, {{0, p.pairs, 1}}, row, 0, Shape::tokens, p.pages * K};
      src(dst, bar, page);
    };
    if (p.source == 1)
      emit.template operator()<Input::dense>();
    else if (p.source == 2)
      emit.template operator()<Input::resident>();
    else
      emit.template operator()<Input::gather>();
  };
  auto *resident = sm + 2 * Depth * Shape::pageBytes;
  if (p.source == 2) {
    if (threadIdx.x < jq::warpSize) {
      for (unsigned i = 0; i < segment; ++i)
        jq::l2::mem::GatherRows<T, Shape::tokens, 64>::template issue<Shape::panels>(
            resident + i * Shape::actBytes, p.activation, p.pages * K,
            jq::CsrTokens{{0, p.pairs, 1}}, Shape::tokens, i, &residentFull);
    }
    jq::l0::mbar_wait_parity(&residentFull, 0);
  }
  __syncthreads();
  Tick start = globaltimer_ns();
  for (unsigned i = 0; i < p.pages; i += segment) {
    Pipe<Depth> pipe{window[(i / segment) % 2], pool.full, pool.empty, sm,
                     Shape::pageBytes,          i,         segment};
    if (!i && leader && (p.chainMask & bit) && !half)
      pipe.prime(supply, 0, p.pre);
    auto *held = p.source == 2 ? resident : nullptr;
    __syncthreads();
    if (p.pre && i + segment < p.pages && (p.preMask & bit) && leader) {
      Pipe<Depth> next{window[(i / segment + 1) % 2],
                       pool.full,
                       pool.empty,
                       sm,
                       Shape::pageBytes,
                       i + segment,
                       segment};
      next.prime(supply, 0, p.pre);
    }
    if (supplier) {
      if (leader)
        pipe.feed(supply, p.pre);
    } else if (p.chainMask & bit) {
      typename Shape::Math math;
      if (p.delegate)
        pipe.template run<Shape, 1, true>(math, supply, p.pre, half, held);
      else
        pipe.template run<Shape, 1, false>(math, supply, p.pre, half, held);
      float sum = 0;
#pragma unroll
      for (auto &a : math.acc)
#pragma unroll
        for (float v : a)
          sum += v;
      p.sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
    }
    __syncthreads();
    if (!threadIdx.x) {
      pool.template release<Depth>(pipe.window, segment);
      window[(i / segment) % 2] = pool.template acquire<Depth>(1, Depth, true);
    }
    __syncthreads();
  }
  if (!threadIdx.x)
    p.log[blockIdx.x] = {start, globaltimer_ns()};
}

void encode(CUtensorMap *desc, T *base, unsigned ld, unsigned rows, unsigned height) {
  alignas(64) CUtensorMap map;
  cuuint64_t dim[]{ld, rows}, stride[]{ld * sizeof(T)};
  cuuint32_t box[]{64, height}, elem[]{1, 1};
  if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dim, stride, box,
                             elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    throw std::runtime_error("p14 descriptor");
  check(cudaMemcpy(desc, &map, sizeof(map), cudaMemcpyHostToDevice));
}

struct Grid {
  Device &d;
  static constexpr unsigned limit = segment * 16;
  Buffer<T> weights, x;
  Buffer<CUtensorMap> maps{2};
  Buffer<unsigned> indices{256};
  Buffer<float> sink;
  Buffer<Sample> log;
  Grid(Device &d)
      : d(d), weights(size_t(d.sms) * limit * 256 * 64), x(256 * limit * 256), sink(d.sms * 512),
        log(d.sms) {
    flush<<<d.sms * 4, 256>>>(reinterpret_cast<uint4 *>(weights.p), weights.n / 8);
    flush<<<d.sms * 4, 256>>>(reinterpret_cast<uint4 *>(x.p), x.n / 8);
    vector<unsigned> ids(indices.n);
    for (unsigned i = 0; i < ids.size(); ++i)
      ids[i] = i * 73 % ids.size();
    indices.put(ids);
  }
  template <class Shape, unsigned Depth, unsigned K>
  Json run(unsigned active, unsigned source, unsigned pre, unsigned delegate) {
    unsigned bytes = 2 * Depth * Shape::pageBytes + (source == 2 ? segment * Shape::actBytes : 0);
    auto fn = fragment<Shape, Depth, K>;
    cudaFuncAttributes attrs;
    check(cudaFuncGetAttributes(&attrs, fn));
    if (bytes + attrs.sharedSizeBytes > d.prop.sharedMemPerBlockOptin)
      throw Failure{Json().add("status", "infeasible").add("smem", bytes + attrs.sharedSizeBytes)};
    unsigned pages = source == 2 ? segment : std::min(limit, limit * 64 * 256 / (K * Shape::rows));
    pages -= pages % segment;
    encode(maps.p, weights.p, pages * K, active * Shape::rows, 64);
    encode(maps.p + 1, x.p, pages * K, 256, Shape::tokens);
    Experiment p{maps.p,
                 maps.p + 1,
                 x.p,
                 indices.p,
                 log.p,
                 sink.p,
                 pages,
                 pre,
                 delegate,
                 source,
                 (1u << Shape::groups) - 1,
                 1u << Shape::groups,
                 2u << Shape::groups};
    unsigned allocated = std::max(bytes, unsigned(d.one - attrs.sharedSizeBytes));
    opt_in(fn, allocated);
    unsigned threads = (Shape::groups + 2) * jq::threadsPerGroup;
    if (threads * attrs.numRegs > unsigned(d.prop.regsPerBlock))
      throw Failure{Json().add("status", "register_budget").add("registers", attrs.numRegs)};
    Launch launch(active, threads, allocated, 0, true);
    Samples times;
    auto us = d.measure([&]() { check(launch.launch(fn, p)); }, []() {},
                        [&](int) {
                          auto spans = log.read(active);
                          auto first = spans[0].start, last = spans[0].end;
                          for (auto &s : spans) {
                            first = std::min(first, s.start);
                            last = std::max(last, s.end);
                          }
                          times.push_back(double(last - first) / pages);
                        },
                        false, true);
    return Json()
        .add("ns", times)
        .add("rate", Shape::weightBytes / quantile(times))
        .add("pages", pages)
        .add("registers", attrs.numRegs)
        .add("smem", bytes + attrs.sharedSizeBytes)
        .add("event_us", quantile(us));
  }
};
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Grid grid(d);
    handle([&](Args &args) {
      unsigned n = args.num("n"), s = args.num("s", 1), k = args.num("k"),
               depth = args.num("depth");
      unsigned active = args.num("active", d.sms), pre = args.num("pre"),
               delegate = args.num("delegate");
      unsigned source = args.num("source"), pair = args.num("pair"), token = args.num("token");
      if (!active || active > d.sms || pre > depth || delegate > 1 || source > 2)
        throw std::runtime_error("p14 invalid grid");
#define CASE(N, S, K, D, TOKEN, PAIR)                                                              \
  if (n == N && s == S && k == K && depth == D && token == TOKEN && pair == PAIR)                  \
    return grid.run<Tile<T, N, S, K, TOKEN, Share(PAIR)>, D, K>(active, source, pre, delegate);
#include "fragment_grid.inc"
#undef CASE
      throw std::runtime_error("p14 unsupported shape");
    });
  });
}
