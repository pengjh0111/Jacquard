#pragma once
#include "jq/l1/program.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
namespace jq::l2::mem {
template<class C,class X,class Index>
__device__ __forceinline__ void factors(Context<C>&c,X x, Index rows){
 if constexpr(X::scale_rows){
   int lane=threadIdx.x%warpSize;
   if constexpr(X::rows==Rows::range){
     if constexpr(X::scale_rows>1){
       int row=c.col*C::cols+lane*8;
       if constexpr(X::pack)row=(row/16)*8+(row%16/8)*X::height/2;
       int matrix=X::expert?c.expert*X::height:0;
       c.scaleB()[lane]=reinterpret_cast<float*>(x.scale)[(matrix+row)/X::scale_rows*(X::columns/X::scale_cols)+x.col/X::scale_cols];
     }
   }else{
#pragma unroll
     for(int i=lane;i<C::rows;i+=warpSize){
       float val=0;
       if(i<c.len){
         auto addr=x.data+int64_t(rows.row(i))*X::stride+X::columns;
         val=reinterpret_cast<float*>(addr)[x.col/X::scale_cols];
       }
       c.scaleA()[i]=val;
     }
   }
 }
}
template<class C,class Map,int Split> struct Gather {
 template<class X,class Table,class Counts,class Y>
 __device__ __forceinline__ static void run(Context<C>&c,X x,Table,Counts,Y y){
   using T=std::conditional_t<X::bits==8,E4M3,BF16>;
   CsrTokens tokens{c.pairs()};
   GatherRows<T,C::rows,128/sizeof(T)>::template issue<sizeof(T)>(y.data,x.template ptr<T>()+x.col,X::stride/sizeof(T),tokens,c.len,0,nullptr);
   factors(c,x,tokens);
 }
};
template<class C,class Map,int Split> struct Load {
 template<class X,class Y>
 __device__ __forceinline__ static void run(Context<C>&c,X x,Y y){
   using T=std::conditional_t<X::bits==8,E4M3,BF16>;
   constexpr bool weight=X::rows==Rows::range;
   constexpr int height=weight?C::cols:C::rows;
   if(threadIdx.x%warpSize==0){
     int row=weight?int((X::expert?c.expert*X::height:0)+c.col*C::cols):c.first();
     auto address=uint32_t(__cvta_generic_to_shared(c.full()));
     asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;"::"r"(address),"n"(height*C::page*sizeof(T)):"memory");
     TmaPage<T,height,C::page>::issue(y.data,x.map,c.full(),row,x.col);
   }
   factors(c,x,Dense{c.first()});
 }
 template<class X,class Table,class Counts,class Y>
 __device__ __forceinline__ static void run(Context<C>&c,X x,Table,Counts,Y y){run(c,x,y);}
};
}
