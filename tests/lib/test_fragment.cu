#include "harness.cuh"
#include "jq/l2/mma/fragment.cuh"
#include "jq/l2/xform/token_m.cuh"
#include <memory>
#include <vector>

namespace {
using namespace jq::l2::mma;
using T = cutlass::bfloat16_t;
constexpr unsigned length = 1536;
constexpr unsigned maxRows = 256, maxTokens = 64;
struct alignas(128) Data {
  T w[maxRows][length];
  T x[maxTokens][length];
  T slots[maxTokens][maxRows], hidden[maxTokens][maxRows / 2];
  float y[maxTokens][maxRows];
  float weights[maxTokens];
  unsigned pairs[maxTokens];
  CUtensorMap map, act;
};

template <unsigned N, unsigned S, unsigned K, bool Token, Share Pair, Input Source, bool Delegate,
          unsigned Pending>
__global__ void exercise(Data *data, unsigned feedGroup) {
  using Shape = Tile<T, N, S, K, Token, Pair>;
  constexpr unsigned depth = 3;
  extern __shared__ __align__(1024) uint8_t bytes[];
  __shared__ jq::l1::PagePool<depth> pool;
  __shared__ jq::l1::PageWindow window;
  pool.init();
  __syncthreads();
  unsigned group = threadIdx.x / jq::threadsPerGroup;
  unsigned half = group - unsigned(group > feedGroup);
  jq::CsrPairs pairs{0, data->pairs, 1};
  typename Shape::template Supply<Source, jq::CsrTokens> source{
      &data->map, data->x[0], &data->act, {pairs}, 0, 0, Shape::tokens, length};
  for (unsigned pre = 0; pre <= depth; ++pre) {
    if (!threadIdx.x)
      window = pool.acquire<depth>(1, depth, true);
    __syncthreads();
    Pipe<depth> pipe{window, pool.full, pool.empty, bytes, Shape::pageBytes, 1, length / K - 1};
    if (threadIdx.x < jq::warpSize)
      pipe.prime(source, 0, pre);
    __syncthreads();
    __nanosleep(__shfl_sync(jq::fullWarpMask, clock() % 500, 0));
    if (Delegate && group == feedGroup) {
      if (threadIdx.x % jq::threadsPerGroup < jq::warpSize)
        pipe.feed(source, pre);
    } else {
      typename Shape::Math math;
      pipe.template run<Shape, Pending, Delegate>(math, source, pre, half);
      if constexpr (Token) {
        jq::l2::xform::TokenM<T, N>::store(math.acc[0], data->slots[0], maxRows, pairs,
                                           Shape::tokens, 0, data->weights);
        jq::l2::xform::TokenM<T, N>::finish(math.acc[0], data->hidden[0], maxRows / 2, pairs,
                                            Shape::tokens, 0);
        auto lane = jq::l2::xform::AccumulatorLane::get();
        for (unsigned r = 0; r < 2; ++r)
          for (unsigned f = 0; f < N / 8; ++f)
            for (unsigned j = 0; j < 2; ++j)
              data->y[pairs.row(lane.row + 8 * r)][f * 8 + lane.token + j] =
                  math.acc[0][f * 4 + r * 2 + j];
      } else {
        for (unsigned s = 0; s < S; ++s) {
          int row = Pair == Share::activation ? half * Shape::height : 0;
          int token = Pair == Share::weight ? half * N : 0;
          jq::l2::xform::EpiStoreF32<64, N>::run(math.acc[s], s, data->y[0], maxRows,
                                                 jq::Dense{token}, N, row, maxRows);
        }
      }
    }
    __syncthreads();
    if (!threadIdx.x)
      pool.release<depth>(window, pipe.pages);
    __syncthreads();
  }
}

void encode(CUtensorMap *desc, T *base, unsigned rows, unsigned height) {
  cuuint64_t dim[]{length, rows}, stride[]{length * sizeof(T)};
  cuuint32_t box[]{64, height}, elem[]{1, 1};
  if (cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dim, stride, box,
                             elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    std::exit(2);
}

template <unsigned N, unsigned S, unsigned K, bool Token = false, Share Pair = Share::none,
          Input Source = Input::gather, unsigned Pending = 1>
void verify(Data *d, Data &host) {
  using Shape = Tile<T, N, S, K, Token, Pair>;
  encode(&host.act, d->x[0], maxTokens, Shape::tokens);
  std::vector<T> invariant;
  for (unsigned shift : {0u, 17u, 63u}) {
    if (!Token && shift)
      break;
    for (unsigned i = 0; i < Shape::tokens; ++i) {
      host.pairs[i] = (i + shift) % Shape::tokens;
      host.weights[i] = float(i + 1) / 64;
    }
    if (shift)
      for (unsigned i = 1; i < Shape::tokens; ++i)
        for (unsigned k = 0; k < length; ++k)
          host.x[i][k] = T(float((i + shift + k) % 13 - 6.f) / 32);
    auto test = [&]<bool Delegate>(unsigned feedGroup) {
      auto kernel = exercise<N, S, K, Token, Pair, Source, Delegate, Pending>;
      constexpr int bytes = Shape::pageBytes * 3;
      check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      check(cudaMemcpy(d, &host, sizeof(host), cudaMemcpyHostToDevice));
      check(cudaMemset(d->y, 0xff, sizeof(host.y)));
      check(cudaMemset(d->hidden, 0xff, sizeof(host.hidden)));
      check(cudaMemset(d->slots, 0xff, sizeof(host.slots)));
      kernel<<<1, (Shape::groups + Delegate) * jq::threadsPerGroup, bytes>>>(d, feedGroup);
      check(cudaGetLastError());
      check(cudaMemcpy(&host, d, sizeof(host), cudaMemcpyDeviceToHost));
      for (unsigned t = 0; t < Shape::tokens; ++t) {
        for (unsigned r = 0; r < Shape::rows; ++r) {
          float expected = 0;
          for (unsigned k = K; k < length; ++k)
            expected += float(host.w[r][k]) * float(host.x[t][k]);
          if (host.y[t][r] != expected) {
            std::fprintf(stderr, "N=%u K=%u t=%u r=%u got=%f expected=%f\n", N, K, t, r,
                         host.y[t][r], expected);
            std::exit(1);
          }
          if (Token && host.slots[t][r].raw() != T(expected * host.weights[t]).raw())
            std::exit(3);
        }
        if (Token) {
          for (unsigned r = 0; r < N / 2; ++r) {
            unsigned j = (r / 8) * 16 + r % 8;
            float gate = host.y[t][j];
            T ref(gate / (1.f + std::exp(-gate)) * host.y[t][j + 8]);
            if (host.hidden[t][r].raw() != ref.raw())
              std::exit(4);
          }
        }
      }
      if (Token) {
        if (invariant.empty())
          invariant.assign(host.hidden[0], host.hidden[0] + N / 2);
        if (std::memcmp(invariant.data(), host.hidden[0], N / 2 * sizeof(T)))
          std::exit(5);
      }
    };
    test.template operator()<false>(Shape::groups);
    test.template operator()<true>(0);
    test.template operator()<true>(Shape::groups);
  }
}
} // namespace
int main() {
  selectDevice();
  Data *d;
  check(cudaMalloc(&d, sizeof(Data)));
  auto host = std::make_unique<Data>();
  encode(&host->map, d->w[0], maxRows, 64);
  for (unsigned i = 0; i < maxRows; ++i)
    for (unsigned j = 0; j < length; ++j)
      host->w[i][j] = T(float((i * 11 + j * 7 + i * j % 19) % 11 - 5.f) / 32);
  for (unsigned i = 0; i < maxTokens; ++i)
    for (unsigned j = 0; j < length; ++j)
      host->x[i][j] = T(float((i * 5 + j * 3 + i * j % 17) % 13 - 6.f) / 32);
  verify<8, 1, 64>(d, *host);
  verify<8, 1, 64, false, Share::none, Input::gather, 0>(d, *host);
  verify<16, 1, 128, false, Share::weight, Input::gather, 2>(d, *host);
  verify<16, 1, 128, false, Share::weight>(d, *host);
  verify<16, 1, 128, false, Share::activation>(d, *host);
  verify<8, 2, 64>(d, *host);
  verify<32, 1, 256, false, Share::none, Input::dense>(d, *host);
  verify<128, 1, 64, true>(d, *host);
  verify<256, 1, 64, true>(d, *host);
  check(cudaFree(d));
}
