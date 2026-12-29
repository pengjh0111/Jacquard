#include "harness.cuh"
#include "jq/l2/ctrl/expert.cuh"
#include "jq/l2/route/topk_select.cuh"
#include <memory>

namespace {
using namespace jq::l2::ctrl;
using T = cutlass::bfloat16_t;
constexpr unsigned B = 17, K = 2, E = 5, H = 256, I = 128, W = 4, N = 8;
struct Config {
  using HiddenColumns = jq::ColumnMap<>;
  static constexpr int singleRowPhases = 0;
  static constexpr bool direct = false;
  static constexpr unsigned fullArrivals = 33, emptyArrivals = 8, initialPhase = 0;
  using Element = T;
  // Synthetic two-class test allocation. The compiled layer derives caps from its device.
  static constexpr int paired = 0, dual = 1, initialCap = 168, lowCap = 152, highCap = 176,
                       switchBarrier = 15;
  static constexpr int capacity = 2, depth = 2, reserve = 2, reserveAct = 2, inflight = 1,
                       slots = 6, actSlots = 6;
  static constexpr int topK = K, hidden = H, intermediate = I, hiddenPitch = intermediate,
                       maxTokens = B, maxWidth = N, maxParts = 4, sharedIntermediate = 0;
  static constexpr int threads = 384, pageK = 64, residentBytes = N * H * 2,
                       weightBytes = 128 * pageK * 2, actBytes = N * pageK * 2;
  static constexpr int downK = pageK, unitBytes = weightBytes + actBytes;
  static constexpr int pairStride = maxTokens, bandWords = 0, logStride = 1;
  static constexpr int upRows = 2 * I / 64, downRows = H / 64;
  template <class F> __device__ static void visit(unsigned code, F call) {
    if (code == 64 + N / 8) {
      call.template operator()<N, 2>();
      return;
    }
    if (code != N / 8)
      __trap();
    call.template operator()<N, 1>();
  }
};
constexpr unsigned hBase = E + 2, cutBase = hBase + B * K,
                   combineBase = cutBase + B * K * (Config::upRows + Config::downRows),
                   packBase = combineBase + B * Config::downRows, departure = packBase + E;
struct State {
  alignas(128) T up[E][2 * I][H], down[E][H][I], x[B][H], h[B * K][I], y[B][H];
  alignas(128) T packed[B * K][H];
  CUtensorMap maps[2 + 2 * N];
  float partials[(B * K) * (Config::upRows + Config::downRows) * 64 * Config::maxParts];
  T slots[B * K][H];
  float weights[B * K];
  int ids[B * K];
  unsigned counters[2 * (departure + 1)], pairs[E * B], targets[B], load[W * 2], generation[2];
  uint64_t leases[B * K * (Config::upRows + Config::downRows) * Config::maxParts];
  unsigned mode[132], changes;
  Variant variants[B + 1];
  jq::l1::Progress progress[W];
};
struct Log {
  unsigned *changes;
  __device__ void transition(const Lease &, unsigned) { atomicAdd(changes, 1u); }
  __device__ void chain(const Fragment &) {}
  __device__ void publish(const Lease &, unsigned, unsigned) {}
  __device__ void start(const Lease &) {}
  __device__ void complete(unsigned, jq::l1::Progress *) {}
};
__global__ __launch_bounds__(Config::threads, 1) void launch(State *s, unsigned target,
                                                             unsigned groupMask) {
  extern __shared__ __align__(1024) unsigned char mem[];
  auto &store = *reinterpret_cast<ExpertStorage<Config> *>(mem);
  __shared__ PhaseStorage<E, W, Config::threads> storage;
  auto counters = jq::l1::Counters::active(s->counters, departure, s->generation);
  jq::l2::route::TokenLists lists{counters.base, s->pairs, B, counters, E};
  auto warp = threadIdx.x / jq::warpSize;
  for (unsigned b = blockIdx.x + W * warp; b < B; b += W * (Config::threads / jq::warpSize)) {
    jq::l2::route::TopkSelect<16, 32>::select<float, false>(1, nullptr, s->ids, s->weights, b,
                                                            b + 1, B, B, E, K, false, lists);
  }
  while (!counters.ready(E, B)) {
  }
  Bootstrap boot(storage, {s->variants,
                           s->load,
                           {{Config::upRows, Config::downRows}, {H / 64, I / 64}},
                           E,
                           W,
                           target,
                           1,
                           Config::maxParts,
                           0,
                           0});
  boot.build(boot.params, counters.base);
  packSelected(boot, s->x[0], s->packed[0], s->pairs, B, K, H, counters, packBase);
  DispatchContext context{boot,
                          {s->leases, s->generation[0]},
                          s->progress + blockIdx.x,
                          counters,
                          E + 1,
                          blockIdx.x,
                          {s->mode}};
  context.hBase = hBase;
  context.packBase = packBase;
  context.preissue = Config::depth;
  context.successors = Config::capacity;
  jq::l2::route::CombineUnit<T> combine{
      s->ids, s->slots[0], nullptr, s->y[0], s->targets, counters, combineBase, H, K, B, B, 1, 64};
  ExpertData<T> data{s->x[0], s->h[0],     s->pairs,    s->weights, s->slots[0], s->partials,
                     s->maps, s->maps + 1, s->maps + 2, combine,    hBase,       cutBase};
  data.packedMap = s->maps + 2 + N;
  Expert<Config> executor{data, context, store, Config::capacity};
  executor.begin(Log{&s->changes});
  executor.launch(Log{&s->changes});
  unsigned seed = clock64() ^ (warp * 0x9e3779b9u);
  __nanosleep(__shfl_sync(0xffffffff, seed, 0) & 1023);
  unsigned cap =
      groupMask & (1u << (threadIdx.x / jq::threadsPerGroup)) ? Config::highCap : Config::lowCap;
  executor.execute(cap, ~0u, ~0u, 16, Log{&s->changes});
  counters.depart(departure, s->generation, s->leases, std::size(s->leases));
}
void encode(CUtensorMap &map, T *base, unsigned rows, unsigned cols, unsigned n) {
  cuuint64_t dim[]{cols, rows}, stride[]{cols * sizeof(T)};
  cuuint32_t box[]{64, n}, elem[]{1, 1};
  if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dim, stride, box,
                             elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    std::exit(1);
}
} // namespace
int main() {
  selectDevice();
  State *d;
  check(cudaMalloc(&d, sizeof(State)));
  auto s = std::make_unique<State>();
  encode(s->maps[0], d->up[0][0], 2 * I * E, H, 64);
  encode(s->maps[1], d->down[0][0], H * E, I, 64);
  for (int i = 1; i <= N; ++i)
    encode(s->maps[1 + i], d->h[0], B * K, I, i);
  for (int i = 1; i <= N; ++i)
    encode(s->maps[1 + N + i], d->packed[0], B * K, H, i);
  s->mode[1] = 1;
  s->mode[4 + N / 8] = unsigned(-1);
  s->mode[4 + N / 8 + 64] = 1;
  for (unsigned i = 1; i < W; ++i)
    s->load[i * 2] = s->load[i * 2 + 1] = 100000;
  s->generation[0] = 1;
  for (auto &v : s->variants)
    v = {N, 1, Strategy::stream, {1, 1}, {0, 0}};
  for (int e = 0; e < E; ++e) {
    for (int r = 0; r < 2 * I; ++r)
      for (int k = 0; k < H; ++k)
        s->up[e][r][k] = T(float((e + 1) * (1 + (r / 8) % 2)) / H);
    for (int r = 0; r < H; ++r)
      for (int k = 0; k < I; ++k)
        s->down[e][r][k] = T(float(1 + r % 2) / I);
  }
  for (int b = 0; b < B; ++b) {
    s->targets[b] = K;
    for (int k = 0; k < H; ++k)
      s->x[b][k] = T(float(b + 1) / 16);
    for (int j = 0; j < K; ++j) {
      s->ids[b * K + j] = (b + j) % E;
      s->weights[b * K + j] = j ? 0.25f : 0.75f;
    }
  }
  check(cudaMemcpy(d, s.get(), sizeof(State), cudaMemcpyHostToDevice));
  constexpr unsigned bytes = sizeof(ExpertStorage<Config>);
  check(cudaFuncSetAttribute(launch, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  for (auto strategy : {Strategy::stream, Strategy::outer, Strategy::resident, Strategy::packed}) {
    for (auto &v : s->variants) {
      v.strategy = strategy;
      v.states = strategy == Strategy::outer ? 2 : 1;
    }
    check(cudaMemcpy(d->variants, s->variants, sizeof(s->variants), cudaMemcpyHostToDevice));
    for (unsigned target : {1, 7, 64}) {
      for (unsigned modes : {0b110u, 0b101u}) {
        check(cudaMemset(d->y, 0xff, sizeof(d->y)));
        void *args[]{&d, &target, &modes};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(launch), W, Config::threads,
                                          args, bytes));
        check(cudaMemcpy(s.get(), d, sizeof(State), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b)
          for (int r = 0; r < H; ++r) {
            float sum = 0;
            for (int j = 0; j < K; ++j) {
              float gate = (s->ids[b * K + j] + 1) * float(b + 1) / 16;
              T h = T(gate / (1 + expf(-gate)) * 2 * gate);
              sum += float(T(s->weights[b * K + j] * float(h) * (1 + r % 2)));
            }
            if (s->y[b][r].raw() != T(sum).raw()) {
              fprintf(stderr, "B=%d row=%d target=%u got=%g expected=%g\n", b, r, target,
                      float(s->y[b][r]), float(T(sum)));
              return 1;
            }
          }
      }
    }
  }
  if (!s->changes)
    return EXIT_FAILURE;
  check(cudaFree(d));
}
