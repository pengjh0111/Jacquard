#pragma once
#include "jq/l1/program.cuh"
namespace jq::l2::mem {
template<class C,class Map,int Split> struct Pull{
 template<class X,class Table,class Counts,class Y>
 __device__ __forceinline__ static void run(Context<C>& c,X x,Table,Counts,Y y){
   int lane=c.local%warpSize;
   for(int first=(c.local/warpSize)*4;first<c.len;first+=4*c.workers/warpSize){
     const uint4 *src[4];
#pragma unroll
     for(int j=0;j<4;j++){
       int row=min(first+j,c.len-1);
       src[j]=reinterpret_cast<const uint4*>(x.data+int64_t(c.pairs().token(row))*X::stride);
     }
     for(int i=lane;i<X::stride/16;i+=warpSize){
       uint4 values[4];
#pragma unroll
       for(int j=0;j<4;j++)values[j]=src[j][i];
#pragma unroll
       for(int j=0;j<4;j++)if(first+j<c.len)
         reinterpret_cast<uint4*>(y.data+int64_t(c.first()+first+j)*Y::stride)[i]=values[j];
     }
   }
 }
};
}
