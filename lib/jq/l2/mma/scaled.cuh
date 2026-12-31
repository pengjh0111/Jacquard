// Adapted from DeepGEMM sm90_fp8_mega_moe.cuh (5d677cb).
// MIT License
//
// Copyright (c) 2025 DeepSeek
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once
#include "jq/l2/mma/mma_step.cuh"
namespace jq::l2::mma {
template<class C,class Map,int Split> struct Scaled {
 using State=MmaStep<E4M3,64,1,C::slice>;
 template<size_t... I>
 __device__ __forceinline__ static void issue(uint64_t a,uint64_t b,float (&tmp)[32],bool accumulate,std::index_sequence<I...>){
  using namespace cute::SM90::GMMA;
  MMA_64x64x32_F32E4M3E4M3_SS_TN<>::fma(a,b,tmp[I]...,accumulate?ScaleOut::One:ScaleOut::Zero);
 }
 template<class X,class W>
 __device__ __forceinline__ static void run(Context<C>& c,X x,W w,State& state){
   int m=C::by_rows?c.group*64:0;
   int n=C::by_rows?0:c.group*C::slice;
   int row=m+(c.local/warpSize%warpsPerGroup)*16+(c.local%warpSize)/4;
   float a0=c.scaleA()[row],a1=c.scaleA()[row+8];
#pragma unroll
   for(int chunk=0;chunk<C::slice;chunk+=128){
     // Reuse a 64-column fragment twice within each 128-channel scale block.
#pragma unroll
     for(int half=0;half<128;half+=64){
     float partial[32];
     auto a=l0::desc_sw128_kmajor(x.data+m*C::page);
     auto b=l0::desc_sw128_kmajor(w.data+(n+chunk+half)*C::page);
#pragma unroll
     for(float &v:partial){v=0;cute::warpgroup_fence_operand(v);}
     l0::wgmma_fence();
#pragma unroll
     for(int k=0;k<C::page;k+=32){
       issue(a,b,partial,k!=0,std::make_index_sequence<32>{});
       a.bitfield.start_address_+=2;
       b.bitfield.start_address_+=2;
     }
     l0::wgmma_commit();l0::wgmma_wait<0>();
#pragma unroll
     for(float &v:partial)cute::warpgroup_fence_operand(v);
#pragma unroll
     for(int j=0;j<8;j++){
       float factor=1;
       if constexpr(W::scale_rows>1)factor=c.scaleB()[(n+chunk)/8+(W::pack?(j&1):0)];
#pragma unroll
       for(int i=0;i<4;i++)state.acc[0][(chunk+half)/2+j*4+i]+=(i<2?a0:a1)*factor*partial[j*4+i];
     }
     }
   }
 }
};
}
