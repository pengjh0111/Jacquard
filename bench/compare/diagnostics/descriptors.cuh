#pragma once
// Included only by the benchmark compiler. The two specializations use
// the exact generated entry and its ordinary direct worker.
#include "jq/l1/kernel_abi.h"
#include "jq/l2/ctrl/bootstrap.cuh"

namespace jq::l2::ctrl {
template <class C> struct Description {
  Prefix prefix[C::experts + 1];
  PhasePair limits[C::workers], goal;
  unsigned counts[C::experts];
  PhaseRange regions[C::workers][2];
};

struct Described : Bootstrap {
  using Bootstrap::Bootstrap;
#ifdef JQ_READ_DESCRIPTORS
  const PhaseRange *regions;
  const Lease *work;
  __device__ PhaseRange interval(const PhaseConfig &, unsigned p, unsigned worker) const {
    return regions[2 * worker + p];
  }
  template <bool> __device__ Lease create(unsigned id, unsigned) const { return work[id]; }
#endif
  template <class C>
  __device__ void prepare(const KernelParams &p, const unsigned *rt, const PhaseConfig &cfg,
                          const unsigned *countsIn) {
    using Record = Description<C>;
    static_assert(C::direct && alignof(Record) == 4 && alignof(Lease) == 4 && sizeof(Lease) <= 128);
    unsigned i = threadIdx.x;
#ifdef JQ_READ_DESCRIPTORS
    auto in = reinterpret_cast<const Record *>(rt + rt[JQ_TABLE_WORDS + p.layer]);
    for (unsigned j = i; j <= E; j += blockDim.x) {
      prefix[j] = in->prefix[j];
      if (j < E)
        counts[j] = in->counts[j];
    }
    for (unsigned j = i; j < W; j += blockDim.x)
      limits[j] = in->limits[j];
    if (!i) {
      *goalPtr = in->goal;
      regions = &in->regions[0][0];
      work = reinterpret_cast<const Lease *>(in + 1);
    }
    __syncthreads();
#else
    build(cfg, countsIn);
    if (!p.timestamps)
      return;
    auto header = reinterpret_cast<unsigned *>(p.timestamps + gridDim.x * timestampCount);
    auto out = reinterpret_cast<Record *>(header + 2);
    if (!blockIdx.x) {
      if (!i) {
        header[0] = sizeof(Record) + total() * sizeof(Lease);
        header[1] = total();
        out->goal = *goalPtr;
      }
      for (unsigned j = i; j <= E; j += blockDim.x) {
        out->prefix[j] = prefix[j];
        if (j < E)
          out->counts[j] = counts[j];
      }
      for (unsigned j = i; j < W; j += blockDim.x) {
        out->limits[j] = limits[j];
        for (unsigned phase = 0; phase < 2; ++phase)
          out->regions[j][phase] = interval(cfg, phase, j);
      }
    }
    auto list = reinterpret_cast<Lease *>(out + 1);
    for (unsigned j = blockIdx.x * blockDim.x + i; j < total(); j += blockDim.x * gridDim.x)
      list[j] = create(j);
#endif
  }
};
} // namespace jq::l2::ctrl
// Specialize the bootstrap type before declaring DispatchContext. The
// generated call gets the original schedule pointer and current layer.
#define Bootstrap Described
#include "jq/l2/ctrl/controller.cuh"
#include "jq/l2/ctrl/opening.cuh"
#define build(cfg, counts) prepare<C>(p, rt, cfg, counts)
