"""Two on-device descriptor experiments on the final external schedules."""


def instrument(ctrl, case):
    source = ctrl / "dispatch.cuh"
    dispatch = source.read_text()
    if case == "cache":
        dispatch = dispatch.replace("  Lease current;", "  Lease current, recent[2];")
        dispatch = dispatch.replace(
            "    current.end = 0;", "    current.end = 0;\n    recent[0].id=recent[1].id=UINT_MAX;"
        )
        dispatch = dispatch.replace(
            "      current = b.create(id);",
            """      auto &entry=recent[id%2];
      if(entry.id!=id)
        entry=b.create(id);
      current=entry;""",
        )
    else:
        # Enumerate without touching source holes or consuming incoming work.
        # Completion, collect, preview and regular expand execute in one elected warp.
        local = ctrl.parents[1] / "l1/local_set.cuh"
        text = local.read_text().replace(
            "Ready ready, Prefetch prepare) {",
            "Ready ready, Prefetch prepare, unsigned *peek=nullptr) {",
        )
        text = text.replace(
            "      if (ready(v.id))",
            """      if (peek) {
        peek[n]=v.id;
        if (migrant) ++j;
        else ++i;
        continue;
      }
      if (ready(v.id))""",
        )
        local.write_text(text)
        dispatch = dispatch.replace(
            "  Lease current;",
            """  Lease current, staged[2];
  unsigned ids[2],readyMask;
  __device__ void preview(const DispatchContext &c) {
    unsigned lane=threadIdx.x%warpSize;
    if(!lane) {
      ids[0]=ids[1]=UINT_MAX;
      if (cursor==current.end && tail-head<Capacity && tail-retired<tickets)
        local.select(min(2u,c.scan),[](unsigned){return false;},[](unsigned){},ids);
    }
    __syncwarp();
    if(ids[0]==UINT_MAX)
      return;
    auto &b=c.bootstrap;
    if(lane<2 && ids[lane]!=UINT_MAX)
      staged[lane]=b.create(ids[lane]);
    __syncwarp();
    unsigned column=lane%2;
    bool blocked=false;
    if(ids[column]!=UINT_MAX) {
      auto &l=staged[column];
      if(l.projection) {
        unsigned count=min(l.end-l.begin,l.blocks);
        for(unsigned i=lane/2;i<count;i+=warpSize/2) {
          unsigned block=(l.begin+i)%l.blocks;
          blocked |= !c.counters.ready(c.hBase+b.hOffset(l.expert)+block*l.variant.width,
                                       b.hTarget(l.expert));
        }
      } else if (lane<2 && l.variant.strategy==Strategy::packed)
        blocked=!c.counters.ready(c.packBase+l.expert,b.counts[l.expert]);
    }
    auto failed=__ballot_sync(fullWarpMask,blocked);
    if (!lane) readyMask=!(failed&0x55555555) | (unsigned(!(failed&0xaaaaaaaa))<<1);
    __syncwarp();
  }""",
        )
        dispatch = dispatch.replace(
            "    current.end = 0;", "    current.end = 0;\n    ids[0]=ids[1]=UINT_MAX;"
        )
        dispatch = dispatch.replace(
            "      current = b.create(id);",
            """      if(id==ids[0] || id==ids[1]) {
        unsigned pos=id!=ids[0];
        current=staged[pos];
        return bool(readyMask & (1u<<pos));
      }
      current = b.create(id);""",
        )
        expert = ctrl / "expert.cuh"
        text = expert.read_text()
        pos = text.index("    bool progress = false;", text.index("__device__ bool control("))
        text = text[:pos] + text[pos:].replace(
            "    bool progress = false;", "    bool progress = false;\n    unsigned before=0;", 1
        )
        text = text.replace("      auto before = d.head;", "      before = d.head;")
        text = text.replace(
            "      if (d.expand(context, log))",
            """    }
    __syncwarp();
    d.preview(context);
    if (!(threadIdx.x%warpSize)) {
      if (d.expand(context, log))""",
            1,
        )
        expert.write_text(text)
    source.write_text(dispatch)
