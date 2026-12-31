#pragma once
#include <string_view>
#include <array>
namespace jq::reg {
struct Leaf {
  std::string_view action, input, output, from, to, header, cpp;
  int registers;
  int rows = 64, cols = 128;
  std::string_view transport = "", read = "generic", write = "generic";
  int scratch = 0, barriers = 0, arrivals = 0;
  std::string_view arch = "sm_90a";
};
inline constexpr Leaf base[] = {
    {"count", "i32", "i32", "self", "self", "jq/l2/route/rows_by_expert.cuh",
     "jq::l2::route::Count", 40},
    {"copy", "bf16", "bf16", "self", "smem", "jq/l2/mem/load.cuh", "jq::l2::mem::Gather", 64, 64,
     128, "cp_async", "generic", "generic", 0, 0, 32},
    {"copy", "bf16", "bf16", "self", "smem", "jq/l2/mem/load.cuh", "jq::l2::mem::Load", 48, 64, 128,
     "tma", "async", "async", 0, 0, 32},
    {"mma", "bf16", "f32", "smem", "acc", "jq/l2/mma/mma_step.cuh", "jq::l2::mma::Multiply", 128,
     64, 128, "", "async"},
    {"finish", "f32", "bf16", "acc", "self", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish",
     128},
    {"combine", "bf16", "bf16", "self", "self", "jq/l2/route/combine_rows.cuh",
     "jq::l2::route::Combine", 48}};
template<int M> constexpr auto fp8() {
 constexpr int N=256;
 constexpr int scratch=M*N*2/4;
 return std::array{
   Leaf{"encode","bf16","e4m3","self","self","jq/l2/xform/encode.cuh","jq::l2::xform::Encode",48,M,N},
   Leaf{"count","i32","i32","self","self","jq/l2/route/rows_by_expert.cuh","jq::l2::route::Count",40,M,N},
   Leaf{"copy","e4m3","e4m3","self","self","jq/l2/mem/pull.cuh","jq::l2::mem::Pull",40,M,N},
   Leaf{"copy","e4m3","e4m3","self","smem","jq/l2/mem/load.cuh","jq::l2::mem::Gather",40,M,N,"cp_async","generic","generic",0,0,32},
   Leaf{"copy","e4m3","e4m3","self","smem","jq/l2/mem/load.cuh","jq::l2::mem::Load",40,M,N,"tma","async","async",0,0,32},
   Leaf{"mma","e4m3","f32","smem","acc","jq/l2/mma/scaled.cuh","jq::l2::mma::Scaled",M==64?160:224,M,N,"","async"},
   Leaf{"finish","f32","e4m3","acc","self","jq/l2/xform/finish.cuh","jq::l2::xform::Finish",160,M,N,"","generic","generic",scratch,1},
   Leaf{"finish","f32","bf16","acc","self","jq/l2/xform/finish.cuh","jq::l2::xform::Finish",160,M,N,"","generic","generic",scratch,1},
   Leaf{"combine","bf16","bf16","self","self","jq/l2/route/combine_rows.cuh","jq::l2::route::Combine",40,M,N}
 };
}
inline constexpr auto ops=[]{
 std::array<Leaf,std::size(base)+fp8<64>().size()+fp8<128>().size()> result{};
 int i=0;
 for(auto d:base)result[i++]=d;
 for(auto d:fp8<64>())result[i++]=d;
 for(auto d:fp8<128>())result[i++]=d;
 return result;
}();
} // namespace jq::reg
