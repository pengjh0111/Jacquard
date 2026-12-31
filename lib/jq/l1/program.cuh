#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/cp_async.cuh"
#include "jq/l0/regs.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l1/ring.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l1/tiles.cuh"
#include <cuda.h>
#include <cutlass/float8.h>
namespace jq {
using BF16 = cutlass::bfloat16_t;
using E4M3 = cutlass::float_e4m3_t;
enum class Rows { token, routed, range };
struct Identity {
  __device__ __forceinline__ float operator()(float x) const { return x; }
};
template <class C, int Columns, int Height, int Stride, int Bits, int SR, int SC, int Pack,
          bool Expert, bool Peer, bool Returning, int Width, int64_t Offset, Rows Domain,
          Rows Storage>
struct Page {
  static constexpr int columns = Columns, height = Height, stride = Stride, bits = Bits,
                       scale_rows = SR, scale_cols = SC, pack = Pack, width = Width;
  static constexpr int64_t offset = Offset;
  static constexpr bool expert = Expert, peer = Peer, returning = Returning;
  static constexpr Rows rows = Domain, storage = Storage;
  uint8_t *data, *scale;
  const CUtensorMap *map;
  int col;
  template <class T> __device__ __forceinline__ T *ptr() const {
    return reinterpret_cast<T *>(data);
  }
};
template <class C> struct Context : l1::Tiles<C::local_experts, C::rows> {
  using Cursor = l1::Tiles<C::local_experts, C::rows>;
  uint8_t *smem, *workspace, **windows;
  int tokens, rank;
  unsigned round, seq = 0;
  int local, group, worker, workers, token, k;
  __device__ __forceinline__ Context(uint8_t *s, uint8_t *w, uint8_t **v, int t, int r,
                                     unsigned epoch)
      : Cursor(blockIdx.x), smem(s), workspace(w), windows(v), tokens(t), rank(r), round(epoch) {}
  __device__ __forceinline__ void setRole(int start, int size) {
    local = threadIdx.x - start;
    group = local / C::group_size;
    workers = size;
  }
  __device__ __forceinline__ float *scaleA() const {
    return reinterpret_cast<float*>(smemBase()+(C::rows+C::cols)*C::page);
  }
  __device__ __forceinline__ float *scaleB()const{return scaleA()+C::rows;}
  __device__ __forceinline__ uint8_t *localBase() const { return workspace; }
  __device__ __forceinline__ uint8_t *windowBase() const { return windows[rank]; }
  __device__ __forceinline__ uint8_t *smemBase() const {
    return smem + (seq % C::stages) * (C::ring_bytes / C::stages);
  }
  __device__ __forceinline__ auto &ring() const {
    return *reinterpret_cast<l1::Ring<C::stages> *>(smem + C::ring_bytes + C::scratch);
  }
  __device__ __forceinline__ bool producer() const {
    return (seq % C::stages) % (workers / C::lanes) == local / C::lanes;
  }
  __device__ __forceinline__ uint64_t *full() const { return ring().full + seq % C::stages; }
  __device__ __forceinline__ void release() const { ring().release(seq); }
  __device__ __forceinline__ void publish() const { l0::cp_async_arrive(full()); }
  __device__ __forceinline__ const uint32_t *counts() const {
    return reinterpret_cast<uint32_t *>(windowBase() + C::counts);
  }
  __device__ __forceinline__ CsrPairs pairs() const {
    return {int(this->expert * C::limit + this->block * C::rows),
            reinterpret_cast<uint32_t *>(windowBase() + C::table), C::top};
  }
  template <int Columns, bool Routed, bool Blocks> __device__ __forceinline__ bool next() {
    auto active=Cursor::template next<Columns, C::ranks, Routed>(counts(), gridDim.x, tokens);
    if constexpr(Blocks)if(!active)this->index=blockIdx.x;
    return active;
  }
  __device__ __forceinline__ l1::Counters counters(int64_t off) const {
    return {reinterpret_cast<uint32_t *>(workspace + off)};
  }
  template <int Ranks> __device__ __forceinline__ void arriveAll(int off) const {
    static_assert(Ranks == 1);
    if (!worker)
      counters(off).arrive_last(0, 1, gridDim.x);
  }
  template <int Ranks> __device__ __forceinline__ void waitAll(int off) const {
    static_assert(Ranks == 1);
    while (!counters(off).ready(0, gridDim.x)) {
    }
  }
  __device__ __forceinline__ void signalPage(int off, int columns, int col) const {
    if (local % C::group_size == 0)
      counters(off).notify((this->start + this->block) * columns + col);
  }
  __device__ __forceinline__ void waitPage(int off, int columns, int col, int count) const {
    while (!counters(off).ready((this->start + this->block) * columns + col, count)) {
    }
  }
};
} // namespace jq
