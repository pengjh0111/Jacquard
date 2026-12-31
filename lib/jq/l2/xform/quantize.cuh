#pragma once
#include "jq/l1/program.cuh"
#include "jq/l2/xform/finish.cuh"
namespace jq::l2::xform {
// bf16 rows to e4m3 rows. A warp takes one 128-channel page and leaves its scale behind the data.
template <class C, class Map, int Split> struct Quantize {
  template <class X, class Y> __device__ __forceinline__ static void run(Context<C> &c, X x, Y y) {
    const int lane = c.worker % warpSize;
    const auto *in = x.template ptr<uint2>() + int64_t(c.token) * X::columns / 4;
    auto *out = y.data + int64_t(c.token) * Y::stride;
    for (int page = c.worker / warpSize; page < X::columns / C::page;
         page += c.workers / warpSize) {
      const uint2 raw = in[page * warpSize + lane];
      float v[4], peak = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = __uint_as_float((i < 2 ? raw.x : raw.y) >> i % 2 * 16 << 16);
        peak = fmaxf(peak, fabsf(v[i]));
      }
#pragma unroll
      for (int m = 1; m < warpSize; m *= 2)
        peak = fmaxf(peak, __shfl_xor_sync(fullWarpMask, peak, m));
      // Correctly rounded whatever the division flags say. Input rows hold many exact ties, and one
      // unit in the inverse would send them all the other way.
      const float scale = __fdiv_rn(fmaxf(peak, 1e-10f), e4m3Max), inverse = __frcp_rn(scale);
      __nv_fp8x4_e4m3 q(
          make_float4(v[0] * inverse, v[1] * inverse, v[2] * inverse, v[3] * inverse));
      reinterpret_cast<uint32_t *>(out)[page * warpSize + lane] = q.__x;
      if (lane == 0)
        reinterpret_cast<float *>(out + Y::columns)[page] = scale;
    }
  }
};
} // namespace jq::l2::xform
