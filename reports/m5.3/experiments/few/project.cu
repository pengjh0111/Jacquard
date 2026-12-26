// A complete isolated expert projection. Logical W13 has groups of eight.
#include "jq/l2/ctrl/expert.cuh"

namespace {
using T = cutlass::bfloat16_t;
using namespace jq::l2;
struct Data {
  const T *x, *w;
  T *y;
  const float *score;
  unsigned m, n, k;
  const CUtensorMap *map;
};
struct alignas(16) Vector {
  T elem[8];
};
template <bool Up> __global__ void gemv(Data d) {
  unsigned lane = threadIdx.x % 32;
  unsigned j = blockIdx.x * 8 + threadIdx.x / 32;
  unsigned i = blockIdx.y;
  if (j >= d.n)
    return;
  unsigned row = Up ? (j / 8 * 16 + j % 8) : j;
  float a = 0, b = 0;
  for (unsigned k = lane * 8; k < d.k; k += 256) {
    auto x = *reinterpret_cast<const Vector *>(d.x + i * d.k + k);
    auto g = *reinterpret_cast<const Vector *>(d.w + row * d.k + k);
    Vector u;
    if constexpr (Up)
      u = *reinterpret_cast<const Vector *>(d.w + (row + 8) * d.k + k);
#pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
      a = fmaf(float(x.elem[t]), float(g.elem[t]), a);
      if constexpr (Up)
        b = fmaf(float(x.elem[t]), float(u.elem[t]), b);
    }
  }
#pragma unroll
  for (unsigned step = 16; step; step /= 2) {
    a += __shfl_down_sync(0xffffffff, a, step);
    if constexpr (Up)
      b += __shfl_down_sync(0xffffffff, b, step);
  }
  if (!lane)
    d.y[i * d.n + j] = T(Up ? a / (1.f + expf(-a)) * b : a * d.score[i]);
}
template <unsigned N, bool Up> __global__ void mmaProjection(Data d) {
  constexpr bool token = N == 128;
  using Shape = mma::Tile<T, N, 1, 64, token>;
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ jq::l1::PagePool<3> pool;
  pool.init();
  __syncthreads();
  unsigned i = blockIdx.y * Shape::tokens, len = min(Shape::tokens, d.m - i);
  jq::Dense rows{int(i)};
  typename Shape::template Supply<mma::Input::gather, jq::Dense> supply{
      d.map, d.x, nullptr, rows, blockIdx.x * Shape::rows, i, len, d.k};
  mma::Pipe<3> pipe{{0, 1, 0}, pool.full, pool.empty, sm, Shape::pageBytes, 0, d.k / 64};
  typename Shape::Math math;
  pipe.run<Shape, 1, false>(math, supply, 0);
  if constexpr (token) {
    if constexpr (Up)
      xform::TokenM<T, N>::finish(math.acc[0], d.y, d.n, rows, len, blockIdx.x);
    else
      xform::TokenM<T, N>::store(math.acc[0], d.y, d.n, rows, len, blockIdx.x, d.score);
  } else {
    if constexpr (Up)
      xform::EpiSwiGLUStore<T, 64, N>::finish(math.acc, d.y, d.n, rows, len, blockIdx.x);
    else
      xform::EpiWeightedSlot<64, 1, N>::run(math.acc, rows, len, blockIdx.x, d.score, d.y, d.n);
  }
}
template <unsigned N, bool Up> void launch(Data d, cudaStream_t stream) {
  if constexpr (N == 0)
    gemv<Up><<<dim3((d.n + 7) / 8, d.m), 256, 0, stream>>>(d);
  else {
    using Shape = mma::Tile<T, N, 1, 64, N == 128>;
    unsigned bytes = Shape::pageBytes * 3;
    cudaFuncSetAttribute(mmaProjection<N, Up>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    dim3 grid(d.n * (Up ? 2 : 1) / Shape::rows, (d.m + Shape::tokens - 1) / Shape::tokens);
    mmaProjection<N, Up><<<grid, 128, bytes, stream>>>(d);
  }
}
} // namespace
extern "C" int descriptor(T *w, CUtensorMap *map, unsigned rows, unsigned k) {
  alignas(64) CUtensorMap h;
  cuuint64_t dims[]{k, rows}, pitch[]{k * 2};
  cuuint32_t tile[]{64, 64}, step[]{1, 1};
  auto r =
      cuTensorMapEncodeTiled(&h, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w, dims, pitch, tile, step,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS)
    return int(r);
  return int(cudaMemcpy(map, &h, sizeof(h), cudaMemcpyHostToDevice));
}
extern "C" int project(const T *x, const T *w, T *y, const float *score, CUtensorMap *map,
                       cudaStream_t stream, unsigned m, unsigned n, unsigned k, unsigned op,
                       unsigned N) {
  if (!m || n % 128 || k % 64 || op > 1)
    return -1;
  Data d{x, w, y, score, m, n, k, map};
  auto run = [&]<unsigned Width>() {
    if (op)
      launch<Width, true>(d, stream);
    else
      launch<Width, false>(d, stream);
  };
  switch (N) {
  case 0:
    run.operator()<0>();
    break;
  case 8:
    run.operator()<8>();
    break;
  case 16:
    run.operator()<16>();
    break;
  case 32:
    run.operator()<32>();
    break;
  case 128:
    run.operator()<128>();
    break;
  default:
    return -2;
  }
  return int(cudaGetLastError());
}
