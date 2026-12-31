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
#include "jq/l1/program.cuh"
namespace jq::l2::xform {
template<class C,class Map,int Split> struct Finish {
 static constexpr int N=C::slice;
 __device__ __forceinline__ static void sync(){l0::named_bar_sync(C::leaf_barrier,C::groups*C::group_size);}
 template<class State,class Y>
 __device__ __forceinline__ static void store(Context<C>&c,State& state,Y y){
   int lane=c.local%warpSize;
   int baseRow=C::by_rows?c.group*64:0;
   int row0=baseRow+(c.local/warpSize%warpsPerGroup)*16+lane/4;
   int baseCol=y.col+(C::by_rows?0:c.group*N);
   int col0=baseCol/Split+lane%4*2;
   auto *scratch=c.smem+C::ring_bytes;
   if constexpr(Y::bits==8){
     constexpr int fragments=N/(8*Split);
     constexpr int span=fragments<16?fragments:16;
#pragma unroll
     for(int r=0;r<2;r++){
       int row=row0+r*8;
#pragma unroll
       for(int first=0;first<fragments;first+=span){
         float values[span*2];
         float peak=0;
#pragma unroll
         for(int j=0;j<span;j++){
#pragma unroll
           for(int t=0;t<2;t++){
             int i=(first+j)*4*Split+r*2+t;
             float v;
             if constexpr(Split==2)v=Map{}(state.acc[0][i],state.acc[0][i+4]);
             else v=Map{}(state.acc[0][i]);
             values[j*2+t]=v;peak=fmaxf(peak,fabsf(v));
           }
         }
         peak=fmaxf(peak,__shfl_xor_sync(fullWarpMask,peak,1));
         peak=fmaxf(peak,__shfl_xor_sync(fullWarpMask,peak,2));
         if constexpr(fragments<16){
           auto *maxima=reinterpret_cast<float*>(scratch);
           if(lane%4==0)maxima[c.group*64+row]=peak;
           sync();
           peak=fmaxf(peak,maxima[(1-c.group)*64+row]);
           sync();
         }
         if(row<c.len){
           auto *dst=y.data+int64_t(c.first()+row)*Y::stride;
           float scale=peak/448.f;
           int col=col0+first*8;
           if(lane%4==0&&col%C::page==0)reinterpret_cast<float*>(dst+Y::columns)[col/C::page]=scale;
#pragma unroll
           for(int j=0;j<span;j++){
             E4M3 pair[2]={E4M3(scale?values[j*2]/scale:0.f),E4M3(scale?values[j*2+1]/scale:0.f)};
             reinterpret_cast<uint16_t*>(dst+col+j*8)[0]=*reinterpret_cast<uint16_t*>(pair);
           }
         }
       }
     }
   }else if constexpr(C::scratch&&Split==1){
     constexpr int width=N/4;
     auto *tile=reinterpret_cast<BF16*>(scratch)+c.group*64*width;
#pragma unroll
     for(int band=0;band<4;band++){
#pragma unroll
       for(int j=0;j<width/8;j++){
#pragma unroll
         for(int r=0;r<2;r++){
           int row=row0-baseRow+r*8;
           int i=(band*(width/8)+j)*4+r*2;
           int col=j*8+lane%4*2;
           tile[row*width+col]=BF16(Map{}(state.acc[0][i]));
           tile[row*width+col+1]=BF16(Map{}(state.acc[0][i+1]));
         }
       }
       sync();
#pragma unroll
       for(int part=0;part<64*width/8;part+=C::group_size){
         int index=part+c.local%C::group_size;
         int row=baseRow+index/(width/8);
         if(row<c.len){
           int dst=Y::returning?c.pairs().row(row):c.first()+row;
           int col=baseCol+band*width+index%(width/8)*8;
           *reinterpret_cast<uint4*>(y.data+int64_t(dst)*Y::stride+col*2)=reinterpret_cast<uint4*>(tile)[index];
         }
       }
       sync();
     }
   }else{
#pragma unroll
     for(int r=0;r<2;r++){
       int row=row0+r*8;
       if(row>=c.len)continue;
       int dst=Y::returning?c.pairs().row(row):c.first()+row;
       auto *out=reinterpret_cast<BF16*>(y.data+int64_t(dst)*Y::stride);
#pragma unroll
       for(int j=0;j<N/(8*Split);j++){
#pragma unroll
         for(int t=0;t<2;t++){
           int i=j*4*Split+r*2+t;
           float val;
           if constexpr(Split==2)val=Map{}(state.acc[0][i],state.acc[0][i+4]);
           else val=Map{}(state.acc[0][i]);
           out[col0+j*8+t]=BF16(val);
         }
       }
     }
   }
 }
 template<class State,class W> __device__ __forceinline__ static void rescale(Context<C>& c,State& state,W w){
   if constexpr(W::scale_rows==1){
     int start=w.col+(C::by_rows?0:c.group*N);
#pragma unroll
     for(int j=0;j<N/8;j++){
#pragma unroll
       for(int t=0;t<2;t++){
         int row=start+j*8+c.local%4*2+t;
         if constexpr(W::pack)row=(row/16)*8+row%8+(row%16/8)*W::height/2;
         float scale=reinterpret_cast<float*>(w.scale)[(W::expert?c.expert*W::height:0)+row];
         state.acc[0][j*4+t]*=scale;
         state.acc[0][j*4+2+t]*=scale;
       }
     }
   }
 }
 template<class State,class Y> __device__ __forceinline__ static void run(Context<C>&c,State& state,Y y){store(c,state,y);}
 template<class State,class X,class Y> __device__ __forceinline__ static void run(Context<C>&c,State& state,X x,Y y){rescale(c,state,x);store(c,state,y);}
 template<class State,class W,class Table,class Y> __device__ __forceinline__ static void run(Context<C>&c,State& state,W w,Table,Y y){rescale(c,state,w);store(c,state,y);}
};
}
