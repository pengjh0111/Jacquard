#pragma once
#include "jq/l1/program.cuh"
namespace jq::l2::xform {
template<class C,class Map,int Split> struct Encode {
 template<class X,class Y> __device__ __forceinline__ static void run(Context<C>& c,X x,Y y){
  const int lane=c.worker%warpSize;
  auto *dst=y.data+int64_t(c.token)*Y::stride;
  for(int p=c.worker/warpSize;p<X::columns/C::page;p+=c.workers/warpSize){
    float v[C::page/warpSize];
    float peak=0;
#pragma unroll
    for(int i=0;i<C::page/warpSize;i++){
      v[i]=float(x.template ptr<BF16>()[int64_t(c.token)*X::columns+p*C::page+i*warpSize+lane]);
      peak=fmaxf(peak,fabsf(v[i]));
    }
#pragma unroll
    for(int d=warpSize/2;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(fullWarpMask,peak,d));
    float scale=peak/448.f;
    if(!lane)reinterpret_cast<float*>(dst+Y::columns)[p]=scale;
#pragma unroll
    for(int i=0;i<C::page/warpSize;i++)
      reinterpret_cast<E4M3*>(dst)[p*C::page+i*warpSize+lane]=E4M3(scale?v[i]/scale:0.f);
  }
 }
};
}
