#pragma once
#include "jq/l0/atomic.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/program.cuh"
#include "jq/l2/mem/pull.cuh"
namespace jq::l2::xform {
struct None {
  static constexpr int scale_cols = 0, stride = 0;
};
// Largest magnitude e4m3 holds.
inline constexpr float e4m3Max = 448;

// Row scales of the weights, scalar map, output encoding, rows to memory. The group's 64 rows are
// staged in shared memory and leave 16 bytes at a time. bf16 rows go in several passes so that the
// staging area stays as small as an e4m3 tile. After DeepGEMM sm90_fp8_mega_moe (MIT).
template <class C, class Map, int Split> struct Finish {
  static constexpr int height = 64, outputs = C::slice / Split, chunks = outputs / 8;

  template <class State, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, State &state, Y y) {
    finish(c, state.acc[0], None{}, None{}, y);
  }
  // The second operand is the origin of a returned slot or the weights.
  template <class State, class T, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, State &state, T t, Y y) {
    if constexpr (T::rows == Rows::range)
      finish(c, state.acc[0], None{}, t, y);
    else
      finish(c, state.acc[0], t, None{}, y);
  }
  template <class State, class Origin, class W, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, State &state, Origin o, W w, Y y) {
    finish(c, state.acc[0], o, w, y);
  }

private:
  __device__ __forceinline__ static int row(const Context<C> &c) {
    return c.local / warpSize % warpsPerGroup * 16 + threadIdx.x % warpSize / 4;
  }
  __device__ __forceinline__ static int base(const Context<C> &c) {
    return C::by_rows ? c.group * height : 0;
  }
  // Four values of one 8-channel chunk: two rows, two neighbouring channels.
  __device__ __forceinline__ static float value(const float *acc, int chunk, int i) {
    if constexpr (Split == 2)
      return Map{}(acc[chunk * 8 + i], acc[chunk * 8 + 4 + i]);
    else
      return Map{}(acc[chunk * 4 + i]);
  }
  template <class O, class W, class Y>
  __device__ __forceinline__ static void finish(Context<C> &c, float *acc, O origin, W w, Y y) {
    scale_rows(c, acc, w);
    const int col = (y.col + (C::by_rows ? 0 : c.group * C::slice)) / Split;
    if constexpr (Y::bits == 8) {
      float h[chunks * 4], peak[2] = {};
#pragma unroll
      for (int j = 0; j < chunks; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[j * 4 + i] = value(acc, j, i);
          peak[i / 2] = fmaxf(peak[i / 2], fabsf(h[j * 4 + i]));
        }
      row_peak(c, peak);
      float inverse[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float scale = fmaxf(peak[r], 1e-10f) / e4m3Max;
        inverse[r] = 1 / scale;
        const int n = base(c) + row(c) + r * 8;
        if (n < c.len && threadIdx.x % 4 == 0 && col % C::page == 0)
          reinterpret_cast<float *>(target(c, origin, y, n) + Y::columns)[col / C::page] = scale;
      }
      store<chunks>(c, origin, y, col, 0, [&](int j, int r) {
        __nv_fp8x2_e4m3 v(
            make_float2(h[j * 4 + r * 2] * inverse[r], h[j * 4 + r * 2 + 1] * inverse[r]));
        return uint16_t(v.__x);
      });
    } else {
      constexpr int room = C::scratch / (C::groups * height * Y::bits);
      constexpr int step = chunks < room ? chunks : room;
#pragma unroll
      for (int first = 0; first < chunks; first += step)
        store<step>(c, origin, y, col, first, [&](int j, int r) {
          return uint32_t(BF16(value(acc, first + j, r * 2)).storage) |
                 uint32_t(BF16(value(acc, first + j, r * 2 + 1)).storage) << 16;
        });
    }
  }
  // A weight scale that spans the whole row belongs to one output channel. Limiting the batch keeps
  // the loads from piling up on top of the accumulators.
  template <class W>
  __device__ __forceinline__ static void scale_rows(Context<C> &c, float *acc, W w) {
    if constexpr (W::scale_cols > C::page) {
      const auto *scale =
          reinterpret_cast<const float *>(w.scale) + (W::expert ? c.expert * W::height : 0);
      const int first = w.col + (C::by_rows ? 0 : c.group * C::slice) + threadIdx.x % 4 * 2;
      constexpr int batch = 8;
#pragma unroll
      for (int q = 0; q < C::slice / 8; q += batch) {
        float s[batch * 2];
#pragma unroll
        for (int i = 0; i < batch; ++i) {
          const int t = q + i;
          const int n = W::pack ? (first + t * 8) / 16 * 8 + first % 8 + t % 2 * (W::height / 2)
                                : first + t * 8;
          s[i * 2] = l0::ld_f32(scale + n);
          s[i * 2 + 1] = l0::ld_f32(scale + n + 1);
        }
#pragma unroll
        for (int i = 0; i < batch; ++i) {
          float *a = acc + (q + i) * 4;
          a[0] *= s[i * 2], a[1] *= s[i * 2 + 1], a[2] *= s[i * 2], a[3] *= s[i * 2 + 1];
        }
      }
    }
  }
  // Four lanes hold a row of a group. Groups that split the columns share the page and its scale.
  __device__ __forceinline__ static void row_peak(Context<C> &c, float (&peak)[2]) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int m = 1; m <= 2; m *= 2)
        peak[r] = fmaxf(peak[r], __shfl_xor_sync(fullWarpMask, peak[r], m));
    if constexpr (!C::by_rows) {
      constexpr int threads = C::groups * C::group_size;
      auto *all = reinterpret_cast<unsigned *>(c.scratch());
      if (c.local < C::rows)
        all[c.local] = 0;
      l0::named_bar_sync(C::barrier, threads);
      if (threadIdx.x % 4 == 0) {
        atomicMax(all + row(c), __float_as_uint(peak[0]));
        atomicMax(all + row(c) + 8, __float_as_uint(peak[1]));
      }
      l0::named_bar_sync(C::barrier, threads);
      peak[0] = __uint_as_float(all[row(c)]);
      peak[1] = __uint_as_float(all[row(c) + 8]);
      l0::named_bar_sync(C::barrier, threads);
    }
  }
  template <class O, class Y>
  __device__ __forceinline__ static uint8_t *target(const Context<C> &c, O origin, Y y, int n) {
    if constexpr (O::stride == sizeof(uint32_t)) {
      const uint32_t from = origin.template ptr<uint32_t>()[c.first() + n];
      return c.windows[from >> mem::originBits] + Y::offset +
             int64_t(from & ((1u << mem::originBits) - 1)) * Y::stride;
    } else {
      return y.data + int64_t(Y::returning ? c.pairs().row(n) : c.first() + n) * Y::stride;
    }
  }
  // `Step` chunks of 8 channels: every thread stages two channels of two rows per chunk.
  template <int Step, class O, class Y, class Value>
  __device__ __forceinline__ static void store(Context<C> &c, O origin, Y y, int col, int first,
                                               Value value) {
    constexpr int span = Step * Y::bits, cells = span / copyChunkBytes;
    static_assert(span % copyChunkBytes == 0 && height * span * C::groups <= C::scratch);
    auto *stage = c.scratch() + c.group * height * span;
#pragma unroll
    for (int j = 0; j < Step; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const auto v = value(j, r);
        const int at = (row(c) + r * 8) * span + (j * 8 + threadIdx.x % 4 * 2) * Y::bits / 8;
        *reinterpret_cast<std::remove_const_t<decltype(v)> *>(stage + at) = v;
      }
    l0::named_bar_sync(1 + c.group, C::group_size);
#pragma unroll 4
    for (int i = c.local % C::group_size; i < height * cells; i += C::group_size) {
      const int n = base(c) + i / cells;
      if (n < c.len)
        reinterpret_cast<uint4 *>(target(c, origin, y, n) +
                                  (col + first * 8) * Y::bits / 8)[i % cells] =
            reinterpret_cast<const uint4 *>(stage)[i];
    }
    l0::named_bar_sync(1 + c.group, C::group_size);
  }
};
} // namespace jq::l2::xform
