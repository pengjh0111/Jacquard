#pragma once
#include <string_view>
namespace jq::reg {
struct Leaf {
  std::string_view action, input, output, from, to, header, cpp;
  int registers;
  int rows = 64, cols = 128;
  std::string_view transport = "", read = "generic", write = "generic";
  int scratch = 0, barriers = 0, arrivals = 0;
  std::string_view arch = "sm_90a";
};
inline constexpr Leaf ops[] = {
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
} // namespace jq::reg
