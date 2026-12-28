#pragma once
#include "llvm/ADT/StringRef.h"
namespace jq {
inline constexpr llvm::StringLiteral workerLoop = R"cuda(
struct LeaseLog {
  uint64_t *words;
  const unsigned *desired;
  unsigned count=0, generation=0;
#ifdef JQ_KERNEL_TRACE
  TraceWriter *writer=nullptr;
#endif
  __device__ unsigned transfer(unsigned id,unsigned from,unsigned to,float late,float early,bool pool,uint64_t when){
#ifdef JQ_KERNEL_TRACE
    if(writer){
      writer->start();
      l1::Item item{};
      item.lease=id;
      item.row=from;
      item.page=to;
      writer->emit(pool?16:15,item);
    }
#endif
    if(!words)return 0;
    // One controller writer. The final header word counts attempts
    // even on overflow, so decoding cannot accept a truncated history.
    auto i=words[-1]++;
    if(i>=Config::leaseCount)return 0;
    auto row=words+uint64_t(Config::logWords)*count+Config::transferWords*i;
    row[0]=id;
    row[1]=when;
    row[2]=from;
    row[3]=to;
    row[4]=pool?0:when+uint64_t(late);
    row[5]=when+uint64_t(early);
    row[6]=pool?2:1;
    return unsigned(i);
  }
  __device__ void transition(const Lease &l,unsigned target){
    if(words)words[Config::logWords*l.id+23]=l0::globaltimer_ns();
  }
  __device__ void chain(const Fragment &f){
    if (!words)return;
    auto &l=f.lease;
    auto row=words+Config::logWords*l.id;
    if(f.unit==l.begin){
      row[16]=l0::globaltimer_ns();
      row[17]=f.part.target;
    }
    if(f.last)row[18]=f.part.target;
  }
  __device__ void publish(const Lease &l,unsigned block,unsigned band){
    if(!words)return;
    auto t=l0::globaltimer_ns();
    atomicMax(reinterpret_cast<unsigned long long*>(words+Config::logWords*l.id+19),t);
    auto *hidden=words-Config::headerWords+2+2*Config::workers+Config::experts;
    bool shared=l.expert==Config::experts;
    unsigned event=block*Config::logStride+(shared||Config::logStride==1?0:band);
    atomicMax(reinterpret_cast<unsigned long long*>(hidden+event),t);
    unsigned index=shared?Config::maxTokens*Config::topK*Config::upRows+l.offset*(Config::sharedIntermediate/32)
                         :block*Config::upRows;
    auto *mark=words-1-2*Config::markCount+2*(index+band);
    auto *time=reinterpret_cast<unsigned long long*>(mark);
    if(atomicCAS(time,0ull,t))atomicExch(time,~0ull);
    else mark[1]=(uint64_t(generation)<<32)|l.id;
  }
  uint64_t decision=0;
  __device__ void selecting(){if(words)decision=l0::globaltimer_ns();}
  __device__ void blocked(unsigned id){
    if(words)atomicMax(reinterpret_cast<unsigned long long*>(words+Config::logWords*id+34),l0::globaltimer_ns());
  }
  __device__ void receive(unsigned ticket){
    if(!words)return;
    auto *row=words+uint64_t(Config::logWords)*count+uint64_t(Config::transferWords)*ticket;
    row[7]=l0::globaltimer_ns();
  }
  __device__ void start(const Lease &l){
    if(!words)return;
    auto row=words+Config::logWords*l.id;
    row[0]=l.id;
    atomicAdd(reinterpret_cast<unsigned long long*>(row+20),1ull);
    row[21]=l.variant.states;
    row[22]=unsigned(l.variant.strategy);
    row[24]=*desired;
    row[1]=l.owner;
    row[2]=blockIdx.x;
    row[3]=l.projection;
    row[4]=l.expert;
    row[5]=l.block;
    row[6]=l.begin;
    row[7]=l.end;
    row[8]=l.rows;
    row[9]=l.pages;
    row[10]=l.count;
    row[11]=l.offset;
    row[12]=l.cost;
    row[13]=l.variant.width;
    row[14]=l0::globaltimer_ns();
    row[29]=l.page;
    row[30]=l.stop;
    row[31]=l.blocks;
    row[32]=l.part.index;
    row[33]=decision;
    row[35]=l.variant.tokenRows;
  }
  __device__ void complete(unsigned id,l1::Progress *progress){
    if(!words)return;
    auto sample=progress->sample();
    auto row=words+Config::logWords*id;
    row[15]=sample.time;
    row[25]=sample.cost;
    row[26]=sample.completed;
    row[27]=sample.issued;
    row[28]=sample.idle;
  }
};
struct Storage {
  PhaseStorage<Config::experts,Config::workers,Config::threads> phases;
  Opening<Config> opening;
  DispatchContext context;
  ExpertData<T> data;
  union {
    Controller<Config::workers> controller;
    ExpertStorage<Config> experts;
  };
};
static_assert(sizeof(Storage)<=Config::smem);
using C=Config;
template<class U> __device__ U *address(const KernelParams &p,uint64_t offset){
  return reinterpret_cast<U*>(p.workspace+offset);
}
extern "C" __global__ __launch_bounds__(C::threads,1) void )cuda";
inline constexpr llvm::StringLiteral workerBody = R"cuda((const __grid_constant__ KernelParams p){
  extern __shared__ __align__(1024) unsigned char storage[];
  auto &sm=*reinterpret_cast<Storage*>(storage);
#ifdef JQ_KERNEL_TRACE
  auto entered=l0::globaltimer_ns();
#endif
  stamp(p,0);
#ifdef JQ_KERNEL_TIMING
  timing::init(p.timestamps);
#endif

  if(p.timestamps&&!threadIdx.x)
    for(unsigned i=5;i<8;++i)p.timestamps[blockIdx.x*timestampCount+i]=0;
  Opening<C>::prefetch(p);
  if constexpr(C::pdl)l0::wait_dependency();
  stamp(p,1);
  auto *rt=reinterpret_cast<const unsigned*>(p.schedule);
#ifdef JQ_KERNEL_TRACE
  TraceWriter trace{address<TraceRecord>(p,C::trace)+(blockIdx.x*C::threads+threadIdx.x)/warpSize*(C::traceRecords+1),C::traceRecords};
  if(threadIdx.x%warpSize==0)*reinterpret_cast<unsigned*>(trace.shard)=0;
  if(!threadIdx.x){trace.begin=entered;trace.cycle=clock64();trace.emit(8);}
  trace.mark(9);
#endif
  auto *generation=address<unsigned>(p,C::generation);
  auto epoch=*generation;
  auto mask=rt[C::masks+threadIdx.x/warpSize];
  auto scan=rt[C::scan];
  int valid=*p.valid_tokens;
  auto *pairs=address<unsigned>(p,C::pairs);
  auto *targets=address<unsigned>(p,C::targets);
  auto events=l1::Counters::active(address<unsigned>(p,C::events),C::departure,generation);
#ifdef JQ_KERNEL_DEBUG
  DebugState debug{p.debug,uint64_t(rt[C::timeout])*1000000};
#endif
  if(valid<0||valid>p.tokens){
#ifdef JQ_KERNEL_DEBUG
    debug.fail(FailureKind::validTokens,0,p.tokens,valid,l0::globaltimer_ns());
#else
    __trap();
#endif
  }
#ifdef JQ_KERNEL_TIMING
  timing::cta(84,epoch?epoch:1);
  timing::cta(85,p.layer);
  timing::cta(86,valid);
#endif
  auto *plan=reinterpret_cast<uint64_t*>(p.plan);
  auto *leases=address<uint64_t>(p,C::leases);
  auto *progress=address<l1::Progress>(p,C::progress);
  l1::LeaseTable table{leases,epoch?epoch:1};
  Mailboxes mail{address<unsigned>(p,C::inboxes),events.base+C::mail,C::inboxCapacity,
    address<Credit>(p,C::credits),C::inboxCapacity+C::capacity+2,
    plan?address<unsigned>(p,C::inboxes)+2*C::workers*C::inboxCapacity:nullptr};
  auto &context=sm.context;
  auto &data=sm.data;
  if(!threadIdx.x){
  Bootstrap boot(sm.phases,{reinterpret_cast<const Variant*>(rt+C::variants),rt+C::loads,
    {{C::upRows,C::downRows},{C::hidden/C::pageK,C::intermediate/C::downK}},
    C::experts,C::workers,rt[C::leaseTarget+valid],rt[C::minimum],C::maxParts,rt[C::sigma],rt[C::phi],
    2*C::sharedIntermediate/64,C::sharedIntermediate/C::downK,C::sharedWidth,unsigned(valid),gridDim.x,C::readParts});
  context=DispatchContext{boot,table,progress+blockIdx.x,events,C::globalDone,blockIdx.x,{rt+C::modeTable}};
  if constexpr(C::controllers)if(blockIdx.x<C::workers)for(unsigned i=0;i<2;++i)context.inbox[i]=mail.at(blockIdx.x,i);
  context.hBase=C::hDone;
  context.packBase=C::packDone;
  context.scan=scan;
  context.poll=rt[C::poll];
  context.future=rt[C::future];
  context.down={static_cast<const char*>(p.weights[p.layer*C::numWeights+C::down]),
                nullptr,C::downK*sizeof(T),C::hidden,C::intermediate,C::sharedIntermediate};
  if constexpr(C::sharedIntermediate)
    context.down.shared=static_cast<const char*>(p.weights[p.layer*C::numWeights+C::sharedDown]);
  context.feed=rt+C::feed;
  context.preissue=rt[C::preissue];
  context.successors=rt[C::successors];
  auto *slots=address<T>(p,C::slotsBase);
  auto *shared=C::sharedIntermediate?address<T>(p,C::sharedOut):nullptr;
  route::CombineUnit<T> combine{p.topk_ids,slots,shared,static_cast<T*>(p.out),targets,events,
     C::combine,C::hidden,C::topK,p.tokens,valid,1,64};
  auto *maps=p.tmaps+C::maxWidth*(2+(C::sharedIntermediate>0))+C::numWeights*p.layer;
  data=ExpertData<T>{static_cast<const T*>(p.x),address<T>(p,C::h),pairs,p.topk_weights,slots,
     address<float>(p,C::partials),maps+C::up,maps+C::down,p.tmaps,combine,C::hDone,C::cut};
  if constexpr(C::sharedIntermediate){
    data.sharedH=address<T>(p,C::sharedH);
    data.sharedOut=shared;
    data.sharedUp=maps+C::sharedUp;
    data.sharedDown=maps+C::sharedDown;
    data.sharedHidden=p.tmaps+C::maxWidth;
  }
  data.packedMap=p.tmaps+C::maxWidth*(1+(C::sharedIntermediate>0));
#ifndef JQ_KERNEL_TIMING
  data.times=p.timestamps?p.timestamps+blockIdx.x*timestampCount:nullptr;
#endif
  }
  __syncthreads();
  auto &boot=context.bootstrap;
  Executor executor{data,context,sm.experts,scan};
  executor.borrow=rt[C::borrow]?mask:0;
  LeaseLog log{plan?plan+C::headerWords:nullptr,&sm.experts.dispatch.mode.desired,0,table.generation};
#ifdef JQ_KERNEL_TRACE
  executor.trace=&trace;
#endif
#ifdef JQ_KERNEL_DEBUG
  executor.debug=debug;
  executor.delay=rt[C::delay];
#endif
  if(blockIdx.x<C::workers)executor.begin(log);
  sm.opening.run(p,events,address<float>(p,C::logits),pairs,targets,valid
#ifdef JQ_KERNEL_TRACE
    ,trace
#endif
    );

#ifdef JQ_KERNEL_TIMING
  timing::cta(1);
#endif
  boot.build(boot.params,events.base+C::counts);
  stamp(p,4);
#ifdef JQ_KERNEL_TIMING
  timing::cta(13);
#ifdef JQ_REPEAT_BOOTSTRAP
  boot.build(boot.params,events.base+C::counts);
  timing::cta(14);
#endif
  timing::cta(15);
#endif

  log.count=boot.total();
#ifdef JQ_KERNEL_TRACE
  trace.mark(12);
#endif
  packSelected(boot,static_cast<const T*>(p.x),address<T>(p,C::packed),pairs,C::pairStride,C::topK,C::hidden,events,C::packDone,plan?plan+2+2*C::workers:nullptr);

#ifdef JQ_KERNEL_TIMING
  timing::cta(16);
#endif
  if(plan && !blockIdx.x)for(unsigned worker=threadIdx.x;worker<C::workers;worker+=blockDim.x){
    auto start=l0::globaltimer_ns();
    auto offset=2+worker*2;
    plan[offset]=start;
    plan[offset+1]=start+boot.forecast(worker);
    if(!worker){
      plan[0]=boot.total();
      plan[1]=epoch?epoch:1;
    }
  }
  if constexpr(C::controllers){
    if(blockIdx.x>=C::workers){
      auto *control=rt+C::controlParams;
      LeaseLog transfers{plan?plan+C::headerWords:nullptr,nullptr,boot.total()};
#ifdef JQ_KERNEL_TRACE
      transfers.writer=&trace;
#endif
      sm.controller.execute<C::internal>(boot,table,mail,progress,events,C::workersReady,C::globalDone,
        reinterpret_cast<const ControlParams*>(control),control[8+valid],transfers);
#ifdef JQ_KERNEL_TRACE
      trace.mark(13);
#endif

#ifdef JQ_KERNEL_TIMING
      timing::cta(18);
#endif
      events.depart(C::departure,generation,leases,C::leaseCount);

#ifdef JQ_KERNEL_TIMING
      timing::cta(19);
#endif
      stamp(p,8);
  if constexpr(C::pdl)l0::launch_dependents();
      return;
    }
  }

#ifdef JQ_KERNEL_TIMING
  timing::cta(17);
#endif
  executor.launch(log);
  if constexpr(C::controllers)if(!threadIdx.x)events.notify(C::workersReady);
  auto group=threadIdx.x/threadsPerGroup;
  unsigned groupMask=mask;
  for(unsigned w=0;w<warpsPerGroup;++w)
    groupMask&=rt[C::masks+group*warpsPerGroup+w];
  executor.execute(streamCaps[group],groupMask,mask,rt[C::spin],log);
  if(data.times){
    __syncthreads();
    if(!threadIdx.x && sm.experts.lastFragment){
      data.times[5]=sm.experts.firstPage;
      data.times[6]=sm.experts.firstChain;
      data.times[7]=sm.experts.lastFragment;
    }
  }

#ifdef JQ_KERNEL_TIMING
  timing::cta(18);
#endif
  events.depart(C::departure,generation,leases,C::leaseCount);

#ifdef JQ_KERNEL_TIMING
  timing::cta(19);
#endif
  stamp(p,8);
  if constexpr(C::pdl)l0::launch_dependents();
}
} // namespace jq::generated
)cuda";
} // namespace jq
