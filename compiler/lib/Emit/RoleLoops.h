#pragma once
#include "llvm/ADT/StringRef.h"

namespace jq::emit {
// The generated program binds each type here to a selected registry entry.
// Each producer walks its own set of rings without blocking on other groups.
inline constexpr llvm::StringLiteral context = R"cuda(
struct Context {
  KernelParams p;
  uint8_t *s;
  int rank, warp, lane, valid;
  Counter events;
#ifdef JQ_KERNEL_DEBUG
  DebugState debug;
#endif
#ifdef JQ_KERNEL_TRACE
  TraceWriter trace;
#endif
  template<class V> JQ_DEVICE V *sm(int offset) const { return reinterpret_cast<V*>(s+offset); }
  template<class V> JQ_DEVICE V *ws(int offset) const {
    return offset<0?nullptr:reinterpret_cast<V*>(p.workspace+offset);
  }
  JQ_DEVICE int *runtime() const { return sm<int>(sh_runtime); }
#ifdef JQ_KERNEL_TRACE
  JQ_DEVICE unsigned *estimates(int wg) const {
    return ws<unsigned>(Estimates)+(rank*Groups+wg)*Capacity;
  }
#endif
  JQ_DEVICE int hint(int line,bool activation,bool reuse=false) const {
    int index=line==Router?0:line==SharedUp?1:line==SharedDown?2:line==Up?3:4;
    int value=runtime()[RtCache+2*index+activation];
    return value==3?(reuse?2:1):value;
  }
  JQ_DEVICE l2::ctrl::Line line(l2::ctrl::Line l) const {
    auto *r=runtime();
    l.ctaSnap=(r[RtChannels]&1)?r[RtCta]:65536;
    l.clusterSnap=(r[RtChannels]&2)?r[RtCluster]:65536;
    l.globalSnap=(r[RtChannels]&4)?r[RtGlobal]:65536;
    l.temporal=r[RtTemporal];
    l.fit=r[RtFit];
    l.owners=seedMap();
    return l;
  }
  JQ_DEVICE uint32_t *tails() const {return sm<uint32_t>(sh_tails);}
  JQ_DEVICE int32_t *ids() const {
    return Replica?sm<int32_t>(ReplicaIds):p.topk_ids;
  }
  JQ_DEVICE float *weights() const {
    return Replica?sm<float>(ReplicaWeights):p.topk_weights;
  }
  JQ_DEVICE Commands queue(int group) const {
    return {{ws<l1::Command>(CommandBase)+(rank*Groups+group)*Capacity,tails()+group}};
  }
  template<bool A> JQ_DEVICE Fills fills(int ring) const {
    return {{ws<l1::Fill>(A?ActFillBase:WeightFillBase)+(rank*(A?ActRings:Groups)+ring)*Capacity,
             tails()+(A?2*Groups:Groups)+ring}};
  }
  template<bool A> JQ_DEVICE auto ring(int index) {
    constexpr int stages=A?ActDepth:Depth;
    constexpr int bytes=A?ActBytes:WeightBytes;
    auto *base=sm<uint64_t>(sh_barriers)+2*((A?Groups*Depth:0)+index*stages);
    Ring<stages> r{s+(A?sh_act_slots:sh_weight_slots)+index*stages*bytes,bytes,base,base+stages};
#ifdef JQ_KERNEL_DEBUG
    r.debug=&debug;
#endif
#ifdef JQ_KERNEL_TRACE
    r.waitCycles=A?&trace.waitAct:&trace.waitWeight;
#endif
    return r;
  }
  JQ_DEVICE static bool cached(int line){
    return (ResidentUp>=0 && line==Up)||(ResidentDown>=0 && line==Down);
  }
  JQ_DEVICE auto resident(int line,int index){
    bool up=line==Up;
    int bytes=Width*(up?H:I)*sizeof(T);
    auto *base=s+(up?ResidentUp:ResidentDown);
    auto *bar=reinterpret_cast<uint64_t*>(base+ActRings*bytes)+2*index;
    Ring<1> r{base+index*bytes,bytes,bar,bar+1};
#ifdef JQ_KERNEL_DEBUG
    r.debug=&debug;
#endif
#ifdef JQ_KERNEL_TRACE
    r.waitCycles=&trace.waitAct;
#endif
    return r;
  }
  JQ_DEVICE auto seeds(){
    auto *bar=sm<uint64_t>(SeedBars);
    Ring<SeedDepth> r{s+SeedBase,WeightBytes,bar,bar+SeedDepth};
#ifdef JQ_KERNEL_TRACE
    r.waitCycles=&trace.waitWeight;
#endif
    return r;
  }
  JQ_DEVICE void start(int code,int seq) {
#ifdef JQ_KERNEL_DEBUG
    debug.task=code;debug.seq=seq;
#endif
#ifdef JQ_KERNEL_TRACE
    trace.start();
#endif
  }
  JQ_DEVICE void finish(int code,int variant,int seq,int line=0,int len=0,l1::Command cmd={}) {
#ifdef JQ_KERNEL_TRACE
    if(!lane)trace.emit(warp,code,variant,p.bucket,seq,line,len,cmd.expert,cmd.row,cmd.block,cmd.page,cmd.pages,cmd.flags);
#endif
  }
  JQ_DEVICE void mark(int index,int expert=0,int group=0) {
#ifdef JQ_KERNEL_TRACE
    if(!lane){ auto m=trace; m.start(); m.emit(warp,Marker+index,0,p.bucket,expert,group); }
#endif
  }
  JQ_DEVICE auto combine() const {
    return Combine{ids(),ws<float>(Slots),ws<float>(SharedOut),static_cast<T*>(p.out),
                   sm<uint32_t>(sh_targets),events,CombineBase,H,K,B,valid,CombineTokens,Rows};
  }
  using Tail = l1::Publication<l1::Command>::Tail;
  JQ_DEVICE void signal(int i) { Tail(tails()[Groups*2+ActRings+i]).store(1,cuda::memory_order_release); }
  JQ_DEVICE void await(int i) { while(!Tail(tails()[Groups*2+ActRings+i]).load(cuda::memory_order_acquire)){} }
};

struct Publish {
  Context &c;
  JQ_DEVICE void batch(int wg,l1::Command cmd,bool live,unsigned participants=fullWarpMask) {
    if constexpr(Pool>=0){
      if(live && cmd.opcode==Claim){
        auto *saved=c.sm<unsigned>(Pool)+3+2*E;
        saved[wg]=c.queue(wg).next()+1;
        saved[Groups+wg]=c.fills<false>(wg).next();
        saved[2*Groups+wg]=c.fills<true>(wg).next();
      }
    }
    unsigned cost=0;
    unsigned *prices=nullptr;
#ifdef JQ_KERNEL_TRACE
    prices=c.estimates(wg);
    if(live && cmd.opcode==Step && (cmd.line==Up || cmd.line==Down)){
      bool down=cmd.line==Down;
      auto *rt=c.sm<unsigned>(sh_runtime);
      l2::ctrl::Prices p{rt+(down?RtDown:RtUp),rt[RtCommands+int(down)]};
      cost=cmd.pages*p.page(cmd.variant,cmd.block==0)+p.command;
      if(cmd.flags&l1::Last)cost+=p.finish(cmd.variant);
    }
#endif
    auto index=c.queue(wg).append(cmd,live,participants,prices,cost);
    if constexpr(Pool>=0)if(__any_sync(participants,live&&cmd.opcode==Claim))return;
    bool fill=live && (cmd.opcode==Step || cmd.opcode==End);
    bool keep=(cmd.flags&l1::Reuse)||(PrefixPages && cmd.line==Up && !cmd.row);
    c.fills<false>(wg).append({index,uint8_t(wg),uint8_t(c.hint(cmd.line,false,keep))},
                              fill && !(cmd.flags&l1::Prefix),participants);
    if(!(wg%Pair))
      c.fills<true>(wg/Pair).append({index,uint8_t(wg/Pair),uint8_t(c.hint(cmd.line,true))},
                                   fill && !(cmd.flags&l1::ActReuse),participants);
  }
  JQ_DEVICE void operator()(int wg,l1::Command cmd){batch(wg,cmd,true,1u);}
};
JQ_DEVICE void control(Context &c){
  Publish push{c};
  if(c.warp==ControlWarp)c.start(Plan,0);
  if constexpr (Internal){
    if constexpr (Replica)c.await(0);
    else c.events.wait(uint32_t(IdsReady),(c.valid+SelectTokens-1)/SelectTokens);
    if(c.warp==ControlWarp)c.mark(2);
  }
  if(c.warp==ControlWarp)c.mark(11);
  Planner planner{c.sm<uint32_t>(sh_plan_counts),c.sm<uint32_t>(sh_plan_offsets),
                  c.sm<uint32_t>(sh_plan_pairs),c.sm<uint32_t>(sh_targets)};
#ifdef JQ_KERNEL_DEBUG
  for (int i=threadIdx.x;i<c.valid*K;i+=threadsPerGroup) {
    int e=c.ids()[i];
    if(e < -1 || e>=E)c.debug.fail(FailureKind::routeId,i,E,e,l0::globaltimer_ns());
  }
#endif
  planner.build<Replica>(c.ids(),E,K,B,c.valid,Width,CombineTokens,Shared);
  if(c.runtime()[RtCountDesc])planner.sortExperts(E,Width);
  if constexpr(Seeded)planner.ends=c.sm<int>(Ends);
  if(!threadIdx.x){
    if constexpr(Seeded){
      planner.compact(upLine);
      for(int i=0;i<Assignments;++i){
        int e=seedExperts[c.rank*Assignments+i];
        if(e>=0 && planner.offsets[e]==planner.offsets[e+1])for(int j=0;j<Pair;++j)push(Pair==1?(seedMap()?seedMap()[e]%Groups:i%Groups):j,planner.seed(upLine,e));
      }
    }
    c.signal(1);
  }
  Planner::sync();
  auto *rt=c.sm<unsigned>(sh_runtime);
  auto *forecast=c.sm<unsigned>(sh_prediction);
  l2::ctrl::Waterfill f{rt[RtCost]?rt+RtLoad:nullptr,rt+RtCut,c.sm<unsigned>(sh_cost_prefix),
     forecast+4,c.sm<unsigned>(sh_positions),forecast,c.sm<unsigned long long>(sh_reduction)};
  l2::ctrl::Prices a{rt+RtUp,rt[RtCommands]},b{rt+RtDown,rt[RtCommands+1]};
  auto up=c.line(upLine),down=c.line(downLine);
  auto *pool=Pool>=0?c.sm<unsigned>(Pool):nullptr;
  if constexpr(Pool>=0){
    planner.pool(up,down,a,b,f,rt+RtPhi,pool,E);
    up.finish=Claim;
  }
  planner.emit(up,down,c.rank,Grid,c.sm<int>(sh_boundaries),push,f,a,b,rt[RtMerged],pool);
  Planner::sync();
#if defined(JQ_KERNEL_DEBUG) || defined(JQ_KERNEL_TRACE)
  if(c.p.plan){
    // Snapshot only the immutable plan regions. The compute groups may
    // still be using the receive slots and their phase counters.
    auto *dst=c.p.plan+c.rank*PlanStride;
    auto copy=[&](int start,int size){
      for(int i=threadIdx.x*4;i<size;i+=threadsPerGroup*4)
        *reinterpret_cast<uint32_t*>(dst+start+i)=*c.sm<uint32_t>(start+i);
    };
    if(rt[RtCost])copy(sh_prediction,16*(1+Grid*ActRings));
    if constexpr(Pool>=0){
      copy(Pool,4*(3+2*E));
      for(int i=threadIdx.x;i<Groups*3;i+=threadsPerGroup)
        reinterpret_cast<unsigned*>(dst+sh_tails)[i]=pool[3+2*E+i];
    }else copy(sh_tails,4*(Groups*2+ActRings));
    copy(sh_plan_offsets,4*(E+1));
    copy(sh_boundaries,8*(Grid*ActRings+1));
  }
#endif
  if(c.warp!=ControlWarp)return;
  c.finish(Plan,0,0);
  c.mark(3);
#ifdef JQ_KERNEL_TRACE
  if(!c.lane && rt[RtCost]){
    constexpr int n=Grid*ActRings;
    for(int i=0;i<(rt[RtMerged]?1:2);++i)for(int j=0;j<ActRings;++j){
      int w=c.rank*ActRings+j;
      auto m=c.trace;
      m.start();
      m.base=forecast[4+2*n*i+w];
      m.prediction=forecast[4+2*n*i+n+w];
      m.level=forecast[2*i];
      m.emit(c.warp,Marker+14,0,c.p.bucket,w,i);
    }
  }
#endif
  auto unit=c.combine();
  for(int tb=c.rank;tb*CombineTokens<B;tb+=Grid)
    if(!planner.targets[tb])
      for(int tile=0;tile*Rows<H;++tile)unit.sum(tb,tile);
}
)cuda";

inline constexpr llvm::StringLiteral select = R"cuda(
      case Choose:{
        if(leader)c.events.wait(cmd.wait,cmd.target);
        l0::named_bar_sync(barrier,threadsPerGroup);
        c.mark(1);
        ChooseOp::unit<Logit,Replica,Splits>(c.ws<float>(Logits),c.p.topk_ids,c.p.topk_weights,
          c.ids(),c.weights(),c.rank==0,cmd.offset,cmd.offset+cmd.len,B,c.valid,BMax,E,K,Renorm);
        l0::named_bar_sync(barrier,threadsPerGroup);
        if(leader){
          if constexpr(Replica){
            if(cmd.offset+cmd.len==B)c.signal(0);
          }else if(cmd.offset<c.valid)c.events.notify(IdsReady);
        }
        break;
      }
)cuda";

inline constexpr llvm::StringLiteral producer = R"cuda(
template<int N>
JQ_DEVICE void gather(Context &c,l1::Command cmd,uint8_t *slot,int page,uint64_t *barrier,uint64_t policy){
  CsrPairs pairs{int(cmd.offset),c.sm<uint32_t>(sh_plan_pairs),K};
  if(cmd.line==Down || (Shared && cmd.line==SharedDown)){
    const auto *map=c.p.tmaps+(cmd.line==Down?0:MapHeights)+cmd.len-1;
    TmaRows<N>::issue(slot,map,barrier,cmd.offset,page*PageK,cmd.len,policy);
  }else if(cmd.line==Up)
    Gather<N>::template issue<PageK/BK>(slot,static_cast<const T*>(c.p.x),H,CsrTokens{pairs},cmd.len,page,barrier,policy);
  else
    Gather<N>::template issue<PageK/BK>(slot,static_cast<const T*>(c.p.x),H,Dense{int(cmd.offset)},cmd.len,page,barrier,policy);
}
template<bool A,bool pass>
JQ_DEVICE void producer(Context &c){
  constexpr int nr=A?ActRings:Groups;
  PipeState<A?ActDepth:Depth> states[nr]{};
  int cursor[nr]{},pos[nr]{};
  int live=0;
#pragma unroll
  for(int r=0;r<nr;++r)
    if(!A || r%ActWarps==c.warp-ActWarp)live|=1<<r;
#ifdef JQ_KERNEL_TRACE
  bool sawWeight=false,sawDown=false;
  unsigned emptyPoll[nr]{},eventPoll[nr]{};
#endif
  // Router fills finish whole commands before planning. Only the next
  // command and the modulo-two ring position survive the handoff.
  auto *saved=c.sm<int>(sh_resume);
  if constexpr(pass && Internal && RouterUnits){
#pragma unroll
    for(int r=0;r<nr;++r){
      int j=A?Groups+r:r;
      cursor[r]=saved[2*j];
      int pages=saved[2*j+1];
      constexpr int stages=A?ActDepth:Depth;
      states[r]={pages%stages,unsigned(pages/stages)&1};
#ifdef JQ_KERNEL_TRACE
      sawWeight|=cursor[r]!=0;
#endif
    }
  }
  while(live){
#pragma unroll
    for(int r=0;r<nr;++r){
      if(!(live&(1<<r)))continue;
      auto queue=c.fills<A>(r);
      int ready=!c.lane && queue.ready(cursor[r]);
      if(!__shfl_sync(fullWarpMask,ready,0)){
        if(!pass)live&=~(1<<r);
        continue;
      }
      if(c.lane)Context::Tail(*queue.tail).load(cuda::memory_order_acquire);
      auto item=queue.entries[cursor[r]];
      int wg=A?r*Pair:r;
      auto cmd=c.queue(wg).entries[item.command];
      if(!pass && cmd.line!=Router){live&=~(1<<r);continue;}
      if(cmd.opcode==End){live &= ~(1<<r);continue;}
      auto pipe=c.ring<A>(r);
      auto &state=states[r];
      bool hold=A && c.cached(cmd.line);
      PipeState<1> rs{0,uint32_t(bool(cmd.flags&l1::ActPhase))};
#ifdef JQ_KERNEL_TRACE
      unsigned poll=clock();
#endif
      ready=!c.lane && (hold?(pos[r] || c.resident(cmd.line,r).try_put(rs)):pipe.try_put(state));
#ifdef JQ_KERNEL_TRACE
      bool slot=ready;
#endif
      if constexpr (A){
        if(ready && cmd.wait!=kNoEvent)
          ready=l0::ld_acquire_gpu(c.events.base+cmd.wait)>=cmd.target;
      }
#ifdef JQ_KERNEL_TRACE
      if(!c.lane && !ready)(slot?eventPoll[r]:emptyPoll[r])+=clock()-poll;
#endif
      if(!__shfl_sync(fullWarpMask,ready,0))continue;
      int page=(hold?0:cmd.page)+pos[r];
      int count=hold?(cmd.line==Up?H:I)/PageK:cmd.pages;
      int code=A?((cmd.line==Down || (Shared && cmd.line==SharedDown))?Contiguous:Act):Load;
      c.start(code,cursor[r]);
#ifdef JQ_KERNEL_TRACE
      c.trace.empty=emptyPoll[r];c.trace.event=eventPoll[r];
      emptyPoll[r]=eventPoll[r]=0;
#endif
      if constexpr (A){
        __syncwarp();
        auto *dst=hold?c.resident(cmd.line,r).data+pos[r]*ActBytes:pipe.slot(state);
        auto *bar=hold?c.resident(cmd.line,r).full:pipe.full+state.index;
        switch(cmd.variant){
)cuda";
inline constexpr llvm::StringLiteral afterGather = R"cuda(
        }
      }else if(!c.lane){
        int idx=weightIndex(cmd.line);
        auto *map=c.p.tmaps+WeightBase+c.p.layer*NumWeights+idx;
        int row=cmd.row*Rows;
        if(cmd.line==Up)row+=cmd.expert*2*I;
        if(cmd.line==Down)row+=cmd.expert*H;
        WeightPage::issue<M>(pipe.slot(state),map,pipe.full+state.index,row,page*PageK,
                              l0::priority(item.policy));
        pipe.put_exit_tx(state,WeightBytes);
#ifdef JQ_KERNEL_TRACE
        if(!sawWeight || (!sawDown && cmd.line==Down)){
          pipe.get_enter(state);
          if(!sawWeight)c.mark(4);
          sawWeight=true;
          if(cmd.line==Down){sawDown=true;c.mark(7,cmd.expert,wg);}
        }
#endif
      }
      cmd.page=page;
      c.finish(code,cmd.variant,cursor[r],cmd.line,cmd.len,cmd);
      if(!hold)state.advance();
      if(++pos[r]==count){++cursor[r];pos[r]=0;}
    }
    }
  if constexpr(!pass){
#pragma unroll
    for(int r=0;r<nr;++r)if(!c.lane && (!A || r%ActWarps==c.warp-ActWarp)){
      int j=A?Groups+r:r;
      saved[2*j]=cursor[r];
      saved[2*j+1]=states[r].index+states[r].phase*(A?ActDepth:Depth);
    }
  }
}
)cuda";
inline constexpr llvm::StringLiteral compute = R"cuda(
template<int N>
JQ_DEVICE void execute(Context &c,int wg,l1::Command cmd,PipeState<Depth> &ws,
                       PipeState<ActDepth> &as){
#ifdef JQ_KERNEL_TRACE
  c.trace.dispatch=clock64()-c.trace.beginCycle;
#endif
  auto w=c.ring<false>(wg);
  auto a=c.ring<true>(wg/Pair);
  int barrier=wg+1;
  bool leader=threadIdx.x%threadsPerGroup==0;
  Math<N> mma;
  mma.zero();
  static_assert(Depth>Inflight && ActDepth>Inflight);
  bool seeded=Seeded && (cmd.flags&l1::Prefix);
  PipeState<SeedDepth> sw{(seedSlot(cmd.expert)*Pair+wg%Pair)*PrefixPages};
  auto oldWeight=ws;
  auto oldAct=as;
  bool hold=c.cached(cmd.line);
  PipeState<1> rs{0,uint32_t(bool(cmd.flags&l1::ActPhase))};
  if(hold && !(cmd.flags&l1::ActReuse))c.resident(cmd.line,wg/Pair).get_enter(rs);
  auto oldSeed=sw;
  auto release=[&](){
    if(leader){
      if(seeded){ c.seeds().get_exit(oldSeed);oldSeed.advance(); }
      else { w.get_exit(oldWeight);oldWeight.advance(); }
      if(!hold){a.get_exit(oldAct);oldAct.advance();}
    }
  };
#pragma unroll 1
  for(int i=0;i<cmd.pages;++i){
    uint8_t *weight;
    if(seeded){
      auto seed=c.seeds();
      seed.get_enter(sw);
      weight=seed.slot(sw);
      sw.advance();
    }else{
      w.get_enter(ws);
      weight=w.slot(ws);
      ws.advance();
    }
    if(!hold)a.get_enter(as);
    l0::fence_proxy_async_shared();
    auto *act=hold?c.resident(cmd.line,wg/Pair).data+(cmd.page+i)*ActBytes:a.slot(as);
    mma.template step<PageK/BK>(weight,act);
    if(!hold)as.advance();
    l0::wgmma_wait<Inflight>();
    mma.fence();
    if(i>=Inflight)release();
  }
  l0::wgmma_wait<0>();
  mma.fence();
#pragma unroll
  for(int i=0;i<Inflight;++i)
    if(i<cmd.pages)release();
  if(leader && (cmd.flags&l1::ActRelease))c.resident(cmd.line,wg/Pair).get_exit(rs);
)cuda";
inline constexpr llvm::StringLiteral merge = R"cuda(
  if((cmd.line==Up || cmd.line==Down) && (cmd.flags & (l1::First|l1::Last))!=(l1::First|l1::Last)){
    Fixup fix{c.ws<float>(PartialBytes),ReceiveSlots?c.sm<float>(ReceiveData):nullptr,
              ReceiveSlots?c.sm<l1::Signals>(ReceiveSignals):nullptr,c.events,PartialReady,Rows*Width,c.runtime()[RtPush],c.rank*Groups+wg
#ifdef JQ_KERNEL_TRACE
              ,c.trace,MoveLocal,MoveRemote,MoveGlobal,c.p.bucket
#endif
              };
    bool down=cmd.line==Down;
    auto *bounds=c.sm<int>(sh_boundaries)+int(down)*(Grid*(Groups/Pair)+1);
    auto shape=down?l2::ctrl::Line(downLine):l2::ctrl::Line(upLine);
    shape.owners=seedMap();
    if(!fix.merge({shape,0,Grid,nullptr,0,bounds},down,cmd,mma.acc))return;
  }
)cuda";
inline constexpr llvm::StringLiteral finish = R"cuda(
#ifdef JQ_KERNEL_TRACE
  c.trace.finishStart=clock64()-c.trace.beginCycle;
#endif
  if(cmd.len){
    CsrPairs pairs{int(cmd.offset),c.sm<uint32_t>(sh_plan_pairs),K};
    Dense dense{int(cmd.offset)};
    if(cmd.line==Up){
      Gate<N>::finish(mma.acc,c.ws<T>(Hidden),I,dense,cmd.len,cmd.row);
      c.mark(5);
    }else if(cmd.line==Down){
      int done=Slot<N>::run(mma.acc,pairs,cmd.len,cmd.row,c.weights(),c.ws<float>(Slots),
                            c.combine(),barrier,[&](){c.mark(8);});
      if(done)c.mark(9);
    }
)cuda";
inline constexpr llvm::StringLiteral staticFinish = R"cuda(
    else if(cmd.line==SharedUp){
      Gate<N>::finish(mma.acc,c.ws<T>(SharedHidden),Is,dense,cmd.len,cmd.row);
    }else if(cmd.line==SharedDown){
#pragma unroll
      for(int s=0;s<S;++s)
        Store<N>::run(mma.acc[s],s,c.ws<float>(SharedOut),H,dense,cmd.len,cmd.row*Rows,H);
      c.await(1);
      if(c.combine().arrive(dense,min(int(cmd.len),max(0,c.valid-dense.start)),cmd.row,barrier))
        c.mark(9);
    }
)cuda";
inline constexpr llvm::StringLiteral logitsFinish = R"cuda(
    else if(cmd.line==Router){
#pragma unroll
      for(int s=0;s<S;++s)
        Store<N>::run(mma.acc[s],s,c.ws<float>(Logits)+cmd.expert*BMax*E,E,dense,cmd.len,
                      cmd.row*Rows,E);
    }
)cuda";
inline constexpr llvm::StringLiteral interpreter = R"cuda(
  }
}
JQ_DEVICE void compute(Context &c,int wg){
  auto commands=c.queue(wg);
  PipeState<Depth> ws;
  PipeState<ActDepth> as;
  int barrier=wg+1;
  bool leader=threadIdx.x%threadsPerGroup==0;
  bool claiming=false;
  auto issue=[&](){
    if constexpr(Pool>=0){
      auto ticket=l0::atom_add_acq_rel_gpu(c.events.base+ClaimCounter,1);
      auto next=Planner::claim(c.sm<unsigned>(Pool),E,c.sm<unsigned>(sh_plan_offsets),
        c.line(upLine),c.line(downLine),c.runtime()[RtMerged],ticket,End);
#ifdef JQ_KERNEL_TRACE
      if(next.opcode!=End){
        auto m=c.trace;m.start();m.ticket=ticket;m.emit(c.warp,Marker+13,0,c.p.bucket,0,wg);
      }
#endif
#if defined(JQ_KERNEL_DEBUG) || defined(JQ_KERNEL_TRACE)
      if(c.p.plan && next.opcode!=End){
        auto *dst=reinterpret_cast<unsigned*>(c.p.plan+c.rank*PlanStride+Pool);
        dst[3+2*E+wg]=c.queue(wg).next()+1;
        auto *tickets=c.ws<unsigned>(Tickets);
        tickets[(c.rank*Groups+wg)*Capacity+c.queue(wg).next()]=ticket;
      }
#endif
      Publish{c}(wg,next);
    }
  };
  for(int seq=0;;++seq){
    if constexpr(Pool>=0){
      if(claiming && leader && commands.next()==unsigned(seq)){
        issue();
      }
    }
    l1::Command cmd=commands.get(seq);
    if constexpr(Pool>=0){
      if(claiming && cmd.opcode==Step){
        if(leader && c.runtime()[RtLookahead] && commands.next()==unsigned(seq+1)){
        issue();
        }
        if(leader && cmd.wait!=kNoEvent)c.events.wait(cmd.wait,cmd.target);
        l0::named_bar_sync(barrier,threadsPerGroup);
      }
    }
    c.start(cmd.opcode,seq);
#ifdef JQ_KERNEL_TRACE
    if(!c.lane && cmd.opcode==Step)c.trace.prediction=c.estimates(wg)[seq];
#endif
    switch(cmd.opcode){
      case End:
        c.finish(End,0,seq);
        return;
      case Wait:
        if(leader)c.events.wait(cmd.wait,cmd.target);
        l0::named_bar_sync(barrier,threadsPerGroup);
        c.mark(6,cmd.expert,wg);
        break;
      case Step:
        switch(cmd.variant){
)cuda";
inline constexpr llvm::StringLiteral claim = R"cuda(
      case Claim:
        if(leader)c.mark(12,0,wg);
        claiming=true;
        continue;
)cuda";
inline constexpr llvm::StringLiteral dot = R"cuda(
      case Dot:
        Dots::run(static_cast<const T*>(c.p.x),
                  static_cast<const T*>(c.p.weights[c.p.layer*NumWeights+weightIndex(cmd.line)]),
                  c.ws<float>(Logits),H,E,c.valid,cmd.offset,cmd.len,
                  c.warp%warpsPerGroup,warpsPerGroup);
        break;
)cuda";
inline constexpr llvm::StringLiteral afterDispatch = R"cuda(
    }
    l0::named_bar_sync(barrier,threadsPerGroup);
    if(leader && cmd.notify!=kNoEvent)c.events.notify(cmd.notify);
    c.finish(cmd.opcode,cmd.variant,seq,cmd.line,cmd.len,cmd);
  }
}
JQ_DEVICE void run(KernelParams p,uint8_t *storage){
  Context c{p,storage,int(l0::cluster_id())*ClusterSize+int(l0::cluster_rank()),int(threadIdx.x)/warpSize,int(threadIdx.x)%warpSize,0,
            {reinterpret_cast<uint32_t*>(p.workspace+Events)}};
#ifdef JQ_KERNEL_DEBUG
  c.debug={p.debug,Timeout};
  c.events.debug=&c.debug;
#endif
#ifdef JQ_KERNEL_TRACE
  c.trace={c.ws<TraceRecord>(Trace)+(c.rank*Warps+c.warp)*(TraceCapacity+1),TraceCapacity};
  if(!c.lane)c.trace.reset();
  c.events.waitCycles=&c.trace.waitEvent;
  if(c.warp==ControlWarp)c.mark(10);
#endif
  if(c.warp==ControlWarp)
    for(int i=c.lane;i<RuntimeWords;i+=warpSize)
      c.runtime()[i]=p.schedule[RuntimeStart+i];
  if(threadIdx.x==0){
    for(int i=0;i<Groups;++i)c.ring<false>(i).init(1);
    for(int i=0;i<ActRings;++i){
      c.ring<true>(i).init(Pair,jq::warpSize);
      if constexpr(ResidentUp>=0)c.resident(Up,i).init(Pair,jq::warpSize*(H/PageK));
      if constexpr(ResidentDown>=0)c.resident(Down,i).init(Pair,jq::warpSize*(I/PageK));
    }
    for(int i=0;i<Groups*2+ActRings+2;++i)c.tails()[i]=0;
)cuda";
inline constexpr llvm::StringLiteral initialized = R"cuda(
    l0::fence_mbar_init();
    l0::fence_proxy_async_shared();
  }
)cuda";
inline constexpr llvm::StringLiteral drop = R"cuda(
  case Drop:{
    auto r=c.seeds();
    for(int i=0;i<PrefixPages;++i){
      PipeState<SeedDepth> st{(seedSlot(cmd.expert)*Pair+wg%Pair)*PrefixPages+i};
      r.get_enter(st);
      if(leader)r.get_exit(st);
    }
    break;
  }
)cuda";
inline constexpr llvm::StringLiteral seed = R"cuda(
  if(c.warp==WeightWarp){
    auto r=c.seeds();
    for(int i=0;i<Assignments;++i){
      int e=seedExperts[c.rank*Assignments+i];
      if(e<0)continue;
      int index=p.layer*NumWeights+weightIndex(Up);
      if constexpr(Seeded){
        if(!c.lane)for(int partner=0;partner<Pair;++partner)for(int j=0;j<PrefixPages;++j){
          PipeState<SeedDepth> st{(i*Pair+partner)*PrefixPages+j};
          WeightPage::issue<M>(r.slot(st),p.tmaps+WeightBase+index,r.full+st.index,e*2*I+partner*Rows,j*PageK,l0::priority(c.hint(Up,false,true)));
          r.put_exit_tx(st,WeightBytes);
        }
      }else{
        for(int row=c.lane;row<Rows;row+=warpSize)
          l0::prefetch_l2_hint(static_cast<const T*>(p.weights[index])+(size_t(e)*2*I+row)*H,
                               PrefixPages*PageK*sizeof(T),l0::priority(c.hint(Up,false,true)));
      }
    }
  }
)cuda";
inline constexpr llvm::StringLiteral afterPrefetch = R"cuda(
  __syncthreads();
  c.valid=*p.valid_tokens;
#ifdef JQ_KERNEL_DEBUG
  if(c.valid<0 || c.valid>B)
    c.debug.fail(FailureKind::validTokens,0,B,c.valid,l0::globaltimer_ns());
#endif
)cuda";
inline constexpr llvm::StringLiteral nonCompute = R"cuda(
  if(c.warp==ControlWarp){
    c.mark(0);
    if(!Internal)c.mark(2);
    if(!c.lane) {
      Publish push{c};
      for(int i=offsets[c.rank];i<offsets[c.rank+1];++i)
        push(table[i].wg,table[i].cmd);
    }
  }
  Planner::sync();
  if constexpr(Internal && RouterUnits){
    if(c.warp==WeightWarp)producer<false,false>(c);
    else if(c.warp>=ActWarp && c.warp<ActWarp+ActWarps)producer<true,false>(c);
  }
  control(c);
  if(c.warp==WeightWarp)producer<false,true>(c);
  else if(c.warp>=ActWarp && c.warp<ActWarp+ActWarps)producer<true,true>(c);
)cuda";
} // namespace jq::emit
