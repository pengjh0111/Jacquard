"""Restricted external token-major controls, compiled from the measured entry."""

import re


def vary(dest, case):
    src = dest / "kernel.cu"
    code = src.read_text()

    def constant(k):
        return int(re.search(r"static constexpr int " + k + r"=(\d+);", code)[1])

    assert constant("internal") == 0 and constant("pageK") == 64
    if case == "epoch":
        header = dest / "lib/jq/l1/counters.cuh"
        s = header.read_text()
        first = constant("cut")
        done = constant("departure")
        assert 0 < first < done and constant("events") % 8 == 0
        s = s.replace(
            "  uint32_t *base;",
            f"""  uint32_t *base;
  static constexpr unsigned first={first};
  static constexpr unsigned last={done};
  static constexpr unsigned epochDistance={(constant("events") - constant("generation")) // 4};""",
        )
        s = s.replace(
            "    return l0::atom_add_acq_rel_gpu(base + index, count) + count == target;",
            """
    if(index>=first && index<last) {
      // Packed FP32 part and output-panel counters have only RMW consumers.
      auto epoch=base[-int(epochDistance)];
      uint64_t tag=uint64_t(epoch?epoch:1)<<32;
      auto *ptr=reinterpret_cast<unsigned long long *>(base+first+2)+index-first;
      cuda::atomic_ref<unsigned long long,cuda::thread_scope_device> word(*ptr);
      auto seen=word.load(cuda::memory_order_acquire);
      do {
        unsigned old=(seen>>32)==(tag>>32)?unsigned(seen):0u;
        if(word.compare_exchange_strong(seen,tag|(old+count),cuda::memory_order_acq_rel,
                                        cuda::memory_order_acquire))
          return old+count==target;
      } while(true);
    }
    return l0::atom_add_acq_rel_gpu(base+(index==last?first:index), count)+count==target;""",
        )
        s = (
            s[: s.index("  // The selector")]
            + """
  __device__ static Counters active(unsigned* storage,unsigned,const unsigned*) {
    return {storage};
  }
  __device__ __forceinline__ void depart(unsigned done,unsigned* generation,
                                         uint64_t* leases,unsigned capacity) const {
    __syncthreads();
    bool lastCTA=!threadIdx.x && arrive_last(done,1,gridDim.x);
    if(__syncthreads_or(lastCTA)) {
      unsigned epoch=*generation;
      unsigned limit=epoch==UINT_MAX?2*(last+1):first+1;
      for(unsigned i=threadIdx.x;i<limit;i+=blockDim.x)
        base[i]=0;
      if(epoch==UINT_MAX)
        for(unsigned i=threadIdx.x;i<capacity;i+=blockDim.x)
          leases[i]=0;
      __syncthreads();
      if(!threadIdx.x)
        *generation=epoch==UINT_MAX?1:(epoch?epoch:1)+1;
    }
  }
};
} // namespace jq::l1
"""
        )
        assert first % 2 == 0
        header.write_text("#include <cuda/atomic>\n" + s)
        return
    width = 128 if "wide" in case else 64
    tokens = 2 if "block" in case else 1
    assert constant("hidden") % width == 0
    code = code.replace("p.tokens,valid,1,64};", f"p.tokens,valid,{tokens},{width}}};")
    assert f"valid,{tokens},{width}}};" in code
    src.write_text(code)
    opening = dest / "lib/jq/l2/ctrl/opening.cuh"
    s = opening.read_text()
    a = s.index("      if (!lane)\n        targets[token]")
    z = s.index("      route::TopkSelect", a)
    s = (
        s[:a]
        + f"""
      // External lists are immutable. One producer counts every valid choice
      // in the common block before selectDone, including shared subpanels.
      if (!(token%{tokens})) {{
        unsigned target=0;
        for(unsigned row=token;row<min(unsigned(valid),token+{tokens}u);++row) {{
          bool live=lane<C::topK && ids[row*C::topK+lane]>=0;
          target+=__popc(__ballot_sync(fullWarpMask,live))+
                  unsigned(C::sharedIntermediate>0)*{width // 64};
        }}
        if(!lane) targets[token/{tokens}]=target;
        if(!target)
          for(unsigned row=token;row<min(unsigned(p.tokens),token+{tokens}u);++row)
            for(unsigned h=lane;h<C::hidden;h+=warpSize)
              static_cast<T*>(p.out)[row*C::hidden+h]=T(0.f);
      }}
"""
        + s[z:]
    )
    opening.write_text(s)
    if width == 128:
        expert = dest / "lib/jq/l2/ctrl/expert.cuh"
        s = expert.read_text().replace(
            "data.combine.arrive(Dense{int(item.event)}, count, item.row);",
            "data.combine.arrive(Dense{int(item.event)}, count, item.row/2);",
        )
        s = s.replace("    unsigned panels = item.target >> 16;", "    unsigned panels = 1;")
        expert.write_text(s)
